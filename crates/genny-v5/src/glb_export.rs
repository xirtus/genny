// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

//! Zero-dependency pure-Rust binary glTF 2.0 (`.glb`) exporter and strict
//! structural validator for rigged, morph-targeted, PBR-textured `genny-v5`
//! humans.
//!
//! Exports:
//! - Full 21-bone [`HumanSkeleton`](crate::HumanSkeleton) node hierarchy with
//!   exact column-major `MAT4` inverse bind matrices.
//! - Body mesh (`POSITION`, `NORMAL`, `TEXCOORD_0`, `JOINTS_0`, normalized
//!   `WEIGHTS_0`, `indices`).
//! - 8 sparse FACS morph targets (`smile`, `big_smile`, `smirk`, `wink`,
//!   `surprised`, `angry`, `sad`, `jaw_open`) with exact `min`/`max` and
//!   `mesh.extras.targetNames`.
//! - Seated procedural [`EyePair`](crate::EyePair) mesh with glossy material.
//! - Arbitrary named [`ExtraSubmesh`] meshes (teeth, tongue, hair, etc.).
//! - Pure-Rust PNG-encoded MatSynth PBR textures (`baseColorTexture`,
//!   `normalTexture`, `metallicRoughnessTexture`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use bevy_math::{Vec3, vec3};
use foreplay_motion::face_instinct::FaceMuscleState;
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::cage::{
    BONE_COUNT, BaseCage, BuildOptions, GrownHuman, PelvicAnatomyKind, SkinChartRegion,
    compute_smooth_normals, measure_crotch_y, measure_height,
};
use crate::face_muscles::{DEFAULT_IRIS_RGB, FacialMuscleRig, MUSCLE_COUNT, PosedFace, ch};
use crate::fast_subd::FastSubdStencil;
use crate::pelvic_micro_rig::{MICRO_JOINT_COUNT, PelvicMicroRig};
use crate::presets::{Archetype, GennyV5Basis};
use crate::skin_synth::{MatsynthSkinSpec, MatsynthSkinTextures, SkinSwatch};

const GLB_MAGIC: u32 = 0x4654_6C67; // b"glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // b"JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // b"BIN\0"

const TARGET_ARRAY_BUFFER: u32 = 34_962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34_963;

const COMP_UNSIGNED_BYTE: u32 = 5_121;
const COMP_UNSIGNED_SHORT: u32 = 5_123;
const COMP_UNSIGNED_INT: u32 = 5_125;
const COMP_FLOAT: u32 = 5_126;

const FILTER_LINEAR: u32 = 9_729;
const FILTER_LINEAR_MIPMAP_LINEAR: u32 = 9_987;
const WRAP_REPEAT: u32 = 10_497;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

const BONE_NAMES: [&str; BONE_COUNT] = [
    "Pelvis",
    "Lumbar",
    "Thoracic",
    "Neck",
    "Head",
    "ClavicleL",
    "UpperArmL",
    "ForearmL",
    "HandL",
    "ClavicleR",
    "UpperArmR",
    "ForearmR",
    "HandR",
    "ThighL",
    "ShinL",
    "FootL",
    "ThighR",
    "ShinR",
    "FootR",
    "BreastL",
    "BreastR",
];

const PELVIC_SECONDARY_JOINT_COUNT: usize = 4;
const PELVIC_SECONDARY_JOINT_NAMES: [&str; PELVIC_SECONDARY_JOINT_COUNT] = [
    "PelvisFloor",
    "ShaftBase",
    "ShaftTip",
    "Scrotum",
];

const MORPH_TARGET_NAMES: [&str; 8] = [
    "smile",
    "big_smile",
    "smirk",
    "wink",
    "surprised",
    "angry",
    "sad",
    "jaw_open",
];

const SPARSE_DELTA_EPS_SQ: f32 = 1e-12; // 1e-6 m threshold
const MAX_JSON_DEPTH: usize = 64;

/// Configuration for [`export_rigged_glb`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlbExportOptions {
    pub include_eyeballs: bool,
    pub include_morph_targets: bool,
    /// When `true` and [`Self::pelvic_morph_targets`] is non-empty, appends those
    /// sparse pelvic physiology morph targets (`pelvis_engorgement`,
    /// `pelvis_floor_tone`, etc.) to the Body primitive.
    pub include_pelvic_morphs: bool,
    /// When `true`, appends 4 optional pelvic secondary joints parented to
    /// `Pelvis` (`PelvisFloor`, `ShaftBase`, `ShaftTip`, `Scrotum`) with exact
    /// inverse bind matrices and smooth local vertex skin weights (`25` joints
    /// total). Defaults to `false` for backward compatibility.
    pub include_pelvic_secondary_joints: bool,
    /// When `true`, exports the 10 sex-specific articulated [`PelvicMicroRig`]
    /// joints (`21 + 10 = 31` total joints) parented cleanly under `Pelvis`
    /// with exact inverse bind matrices and smooth local vertex skin weights.
    /// Defaults to `false` for full backward compatibility with 21- and 25-joint exports.
    pub include_pelvic_micro_rig: bool,
    pub embed_matsynth_textures: bool,
    pub texture_size: u32,
    pub iris_rgb: [f32; 3],
    pub seed: u64,
    /// Optional sparse pelvic physiology morph target deltas `(name, per_vertex_delta)`
    /// matching `human.positions.len()` (see [`compute_pelvic_morph_targets`]).
    pub pelvic_morph_targets: Vec<(String, Vec<Vec3>)>,
}

impl Default for GlbExportOptions {
    fn default() -> Self {
        Self {
            include_eyeballs: true,
            include_morph_targets: true,
            include_pelvic_morphs: true,
            include_pelvic_secondary_joints: false,
            include_pelvic_micro_rig: false,
            embed_matsynth_textures: true,
            texture_size: 256,
            iris_rgb: DEFAULT_IRIS_RGB,
            seed: 0x51A7_0001,
            pelvic_morph_targets: Vec::new(),
        }
    }
}

/// Optional auxiliary watertight mesh (teeth, tongue, oral hood, hair, etc.).
#[derive(Clone, Copy, Debug)]
pub struct ExtraSubmesh<'a> {
    pub name: &'a str,
    pub positions: &'a [Vec3],
    pub normals: &'a [Vec3],
    pub colors: &'a [[f32; 3]],
    pub indices: &'a [u32],
    pub metallic: f32,
    pub roughness: f32,
}

/// Summary returned by [`validate_glb_bytes`] after strict structural checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlbSummary {
    pub total_bytes: usize,
    pub json_bytes: usize,
    pub bin_bytes: usize,
    pub node_count: usize,
    pub joint_count: usize,
    pub mesh_count: usize,
    pub morph_target_count: usize,
    pub embedded_image_count: usize,
    pub body_vertex_count: usize,
    pub body_triangle_count: usize,
}

// ============================================================================
// Pure-Rust minimal JSON writer (zero serde)
// ============================================================================

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f32(out: &mut String, v: f32) -> Result<(), String> {
    if !v.is_finite() {
        return Err(format!("non-finite float in GLB JSON: {v}"));
    }
    let clean = if v == 0.0 { 0.0 } else { v };
    let _ = write!(out, "{clean}");
    Ok(())
}

fn push_json_vec3(out: &mut String, v: [f32; 3]) -> Result<(), String> {
    out.push('[');
    push_json_f32(out, v[0])?;
    out.push(',');
    push_json_f32(out, v[1])?;
    out.push(',');
    push_json_f32(out, v[2])?;
    out.push(']');
    Ok(())
}

// ============================================================================
// Pure-Rust binary buffer builder
// ============================================================================

struct BufferViewMeta {
    byte_offset: usize,
    byte_length: usize,
    target: Option<u32>,
}

struct AccessorSparseMeta {
    count: usize,
    indices_bv: usize,
    values_bv: usize,
}

struct AccessorMeta {
    buffer_view: Option<usize>,
    component_type: u32,
    count: usize,
    acc_type: &'static str,
    min: Option<[f32; 3]>,
    max: Option<[f32; 3]>,
    sparse: Option<AccessorSparseMeta>,
}

struct BinBuilder {
    bytes: Vec<u8>,
    views: Vec<BufferViewMeta>,
    accessors: Vec<AccessorMeta>,
}

impl BinBuilder {
    fn new(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            views: Vec::with_capacity(48),
            accessors: Vec::with_capacity(48),
        }
    }

    fn align4(&mut self) {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
    }

    fn push_view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let byte_offset = self.bytes.len();
        self.bytes.extend_from_slice(data);
        let idx = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset,
            byte_length: data.len(),
            target,
        });
        idx
    }

    fn push_vec3_f32(
        &mut self,
        vecs: &[Vec3],
        with_minmax: bool,
        target: Option<u32>,
    ) -> Result<usize, String> {
        self.align4();
        let byte_offset = self.bytes.len();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        self.bytes.reserve(vecs.len().saturating_mul(12));
        for &v in vecs {
            if !v.is_finite() {
                return Err(format!("non-finite VEC3 in GLB export: {v:?}"));
            }
            for k in 0..3 {
                let c = if v[k] == 0.0 { 0.0 } else { v[k] };
                if c < lo[k] {
                    lo[k] = c;
                }
                if c > hi[k] {
                    hi[k] = c;
                }
                self.bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bv = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset,
            byte_length: vecs.len() * 12,
            target,
        });
        let acc = self.accessors.len();
        let (min, max) = if with_minmax && !vecs.is_empty() {
            (Some(lo), Some(hi))
        } else {
            (None, None)
        };
        self.accessors.push(AccessorMeta {
            buffer_view: Some(bv),
            component_type: COMP_FLOAT,
            count: vecs.len(),
            acc_type: "VEC3",
            min,
            max,
            sparse: None,
        });
        Ok(acc)
    }

    fn push_rgb_f32(&mut self, colors: &[[f32; 3]], target: Option<u32>) -> Result<usize, String> {
        self.align4();
        let byte_offset = self.bytes.len();
        self.bytes.reserve(colors.len().saturating_mul(12));
        for &rgb in colors {
            for c in rgb {
                let clean = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
                self.bytes.extend_from_slice(&clean.to_le_bytes());
            }
        }
        let bv = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset,
            byte_length: colors.len() * 12,
            target,
        });
        let acc = self.accessors.len();
        self.accessors.push(AccessorMeta {
            buffer_view: Some(bv),
            component_type: COMP_FLOAT,
            count: colors.len(),
            acc_type: "VEC3",
            min: None,
            max: None,
            sparse: None,
        });
        Ok(acc)
    }

    fn push_vec2_f32(&mut self, uvs: &[[f32; 2]], target: Option<u32>) -> usize {
        self.align4();
        let byte_offset = self.bytes.len();
        self.bytes.reserve(uvs.len().saturating_mul(8));
        for &uv in uvs {
            let u = if uv[0].is_finite() { uv[0] } else { 0.0 };
            let v = if uv[1].is_finite() { uv[1] } else { 0.0 };
            self.bytes.extend_from_slice(&u.to_le_bytes());
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset,
            byte_length: uvs.len() * 8,
            target,
        });
        let acc = self.accessors.len();
        self.accessors.push(AccessorMeta {
            buffer_view: Some(bv),
            component_type: COMP_FLOAT,
            count: uvs.len(),
            acc_type: "VEC2",
            min: None,
            max: None,
            sparse: None,
        });
        acc
    }

    fn push_joints_u8_and_weights_f32(
        &mut self,
        raw_bones: &[[u8; 4]],
        raw_weights: &[[f32; 4]],
        nv: usize,
        joint_count: usize,
    ) -> (usize, usize) {
        self.align4();
        let joints_offset = self.bytes.len();
        let mut weights_buf = Vec::with_capacity(nv.saturating_mul(16));
        self.bytes.reserve(nv.saturating_mul(4));

        for i in 0..nv {
            let mut j = raw_bones.get(i).copied().unwrap_or([0, 0, 0, 0]);
            let mut w = raw_weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let mut sum = 0.0f32;
            for k in 0..4 {
                if usize::from(j[k]) >= joint_count {
                    j[k] = 0;
                    w[k] = 0.0;
                } else if !w[k].is_finite() || w[k] < 0.0 {
                    w[k] = 0.0;
                }
                sum += w[k];
            }
            if sum <= 1e-8 {
                j = [0, 0, 0, 0];
                w = [1.0, 0.0, 0.0, 0.0];
            } else {
                let inv = 1.0 / sum;
                for wk in &mut w {
                    *wk *= inv;
                }
            }
            self.bytes.extend_from_slice(&j);
            for wk in w {
                let clean = if wk == 0.0 { 0.0 } else { wk };
                weights_buf.extend_from_slice(&clean.to_le_bytes());
            }
        }

        let joints_bv = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset: joints_offset,
            byte_length: nv * 4,
            target: Some(TARGET_ARRAY_BUFFER),
        });
        let joints_acc = self.accessors.len();
        self.accessors.push(AccessorMeta {
            buffer_view: Some(joints_bv),
            component_type: COMP_UNSIGNED_BYTE,
            count: nv,
            acc_type: "VEC4",
            min: None,
            max: None,
            sparse: None,
        });

        let weights_bv = self.push_view(&weights_buf, Some(TARGET_ARRAY_BUFFER));
        let weights_acc = self.accessors.len();
        self.accessors.push(AccessorMeta {
            buffer_view: Some(weights_bv),
            component_type: COMP_FLOAT,
            count: nv,
            acc_type: "VEC4",
            min: None,
            max: None,
            sparse: None,
        });
        (joints_acc, weights_acc)
    }

    fn push_indices_u32(&mut self, indices: &[u32], max_vert: usize) -> Result<usize, String> {
        if !indices.len().is_multiple_of(3) {
            return Err(format!("index buffer length {} is not a multiple of 3", indices.len()));
        }
        self.align4();
        let byte_offset = self.bytes.len();
        self.bytes.reserve(indices.len().saturating_mul(4));
        for &idx in indices {
            if idx as usize >= max_vert {
                return Err(format!(
                    "triangle index {idx} out of bounds for {max_vert} vertices"
                ));
            }
            self.bytes.extend_from_slice(&idx.to_le_bytes());
        }
        let bv = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset,
            byte_length: indices.len() * 4,
            target: Some(TARGET_ELEMENT_ARRAY_BUFFER),
        });
        let acc = self.accessors.len();
        self.accessors.push(AccessorMeta {
            buffer_view: Some(bv),
            component_type: COMP_UNSIGNED_INT,
            count: indices.len(),
            acc_type: "SCALAR",
            min: None,
            max: None,
            sparse: None,
        });
        Ok(acc)
    }

    fn push_ibms(&mut self, rest_heads: &[Vec3]) -> Result<usize, String> {
        self.align4();
        let byte_offset = self.bytes.len();
        let joint_count = rest_heads.len();
        self.bytes.reserve(joint_count * 64);
        for &h in rest_heads {
            if !h.is_finite() {
                return Err(format!("non-finite bone rest head: {h:?}"));
            }
            // Column-major MAT4 translation(-h): indices 12, 13, 14 are -h.xyz.
            let mat: [f32; 16] = [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                -h.x, -h.y, -h.z, 1.0,
            ];
            for v in mat {
                let clean = if v == 0.0 { 0.0 } else { v };
                self.bytes.extend_from_slice(&clean.to_le_bytes());
            }
        }
        let bv = self.views.len();
        self.views.push(BufferViewMeta {
            byte_offset,
            byte_length: joint_count * 64,
            target: None,
        });
        let acc = self.accessors.len();
        self.accessors.push(AccessorMeta {
            buffer_view: Some(bv),
            component_type: COMP_FLOAT,
            count: joint_count,
            acc_type: "MAT4",
            min: None,
            max: None,
            sparse: None,
        });
        Ok(acc)
    }

    fn push_sparse_morph_delta(
        &mut self,
        rest: &[Vec3],
        posed: &[Vec3],
    ) -> Result<usize, String> {
        let nv = rest.len();
        if posed.len() != nv {
            return Err("morph target vertex count mismatch".to_string());
        }
        let deltas: Vec<Vec3> = rest
            .iter()
            .zip(posed)
            .map(|(&r, &p)| p - r)
            .collect();
        self.push_sparse_morph_deltas(&deltas)
    }

    fn push_sparse_morph_deltas(&mut self, deltas: &[Vec3]) -> Result<usize, String> {
        let nv = deltas.len();
        let mut idx_bytes = Vec::new();
        let mut val_bytes = Vec::new();
        let mut sparse_count = 0usize;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];

        for (i, &d) in deltas.iter().enumerate() {
            if !d.is_finite() {
                return Err(format!("non-finite morph delta at vertex {i}: {d:?}"));
            }
            if d.length_squared() > SPARSE_DELTA_EPS_SQ {
                sparse_count += 1;
                idx_bytes.extend_from_slice(&(i as u32).to_le_bytes());
                for k in 0..3 {
                    let c = if d[k] == 0.0 { 0.0 } else { d[k] };
                    if c < lo[k] {
                        lo[k] = c;
                    }
                    if c > hi[k] {
                        hi[k] = c;
                    }
                    val_bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
        }

        let acc = self.accessors.len();
        if sparse_count == 0 {
            self.accessors.push(AccessorMeta {
                buffer_view: None,
                component_type: COMP_FLOAT,
                count: nv,
                acc_type: "VEC3",
                min: Some([0.0, 0.0, 0.0]),
                max: Some([0.0, 0.0, 0.0]),
                sparse: None,
            });
            return Ok(acc);
        }

        if sparse_count < nv {
            for k in 0..3 {
                lo[k] = lo[k].min(0.0);
                hi[k] = hi[k].max(0.0);
            }
        }

        let indices_bv = self.push_view(&idx_bytes, None);
        let values_bv = self.push_view(&val_bytes, None);
        self.accessors.push(AccessorMeta {
            buffer_view: None,
            component_type: COMP_FLOAT,
            count: nv,
            acc_type: "VEC3",
            min: Some(lo),
            max: Some(hi),
            sparse: Some(AccessorSparseMeta {
                count: sparse_count,
                indices_bv,
                values_bv,
            }),
        });
        Ok(acc)
    }
}

// ============================================================================
// Pure-Rust zero-dependency PNG encoder (stored DEFLATE + zlib + CRC32)
// ============================================================================

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for part in parts {
        for &b in *part {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5_552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32(&[chunk_type, data]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "PNG dimensions overflow".to_string())?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err("invalid RGB buffer dimensions for PNG encoding".to_string());
    }

    let row_bytes = width as usize * 3;
    let raw_len = height as usize * (1 + row_bytes);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..height as usize {
        raw.push(0); // filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    let block_count = raw.len().div_ceil(65_535).max(1);
    let mut zlib = Vec::with_capacity(6 + raw.len() + block_count * 5);
    zlib.push(0x78); // CMF: DEFLATE, 32 KiB window
    zlib.push(0x01); // FLG: no dict, FCHECK passes mod 31
    if raw.is_empty() {
        zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let mut off = 0usize;
        while off < raw.len() {
            let chunk_len = (raw.len() - off).min(65_535);
            let is_final = off + chunk_len == raw.len();
            zlib.push(if is_final { 0x01 } else { 0x00 });
            let len_u16 = chunk_len as u16;
            zlib.extend_from_slice(&len_u16.to_le_bytes());
            zlib.extend_from_slice(&(!len_u16).to_le_bytes());
            zlib.extend_from_slice(&raw[off..off + chunk_len]);
            off += chunk_len;
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(8 + 25 + 12 + zlib.len() + 12);
    png.extend_from_slice(PNG_MAGIC);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn infer_skin_swatch(human: &GrownHuman) -> SkinSwatch {
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    if human.skin_masks.len() == human.colors.len() {
        for (rgb, mask) in human.colors.iter().zip(&human.skin_masks) {
            if mask.chart == SkinChartRegion::Body
                && rgb[0].is_finite()
                && rgb[1].is_finite()
                && rgb[2].is_finite()
            {
                sum[0] += f64::from(rgb[0]);
                sum[1] += f64::from(rgb[1]);
                sum[2] += f64::from(rgb[2]);
                count += 1;
            }
        }
    }
    if count == 0 {
        for rgb in &human.colors {
            if rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite() {
                sum[0] += f64::from(rgb[0]);
                sum[1] += f64::from(rgb[1]);
                sum[2] += f64::from(rgb[2]);
                count += 1;
            }
        }
    }
    if count == 0 {
        SkinSwatch::default()
    } else {
        let inv = 1.0 / count as f64;
        SkinSwatch::from_linear_rgb([
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ])
    }
}

fn encode_matsynth_pngs(
    human: &GrownHuman,
    opts: &GlbExportOptions,
) -> Result<[Vec<u8>; 3], String> {
    let size = opts.texture_size.clamp(16, 1024);
    let seed = (opts.seed ^ (opts.seed >> 32)) as u32;
    let tex = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: size as usize,
        physical_size_m: 0.06,
        region: SkinChartRegion::Body,
        seed,
        swatch: infer_skin_swatch(human),
    });
    let n = tex.size * tex.size;
    let mut albedo_rgb = Vec::with_capacity(n * 3);
    let mut normal_rgb = Vec::with_capacity(n * 3);
    let mut mr_rgb = Vec::with_capacity(n * 3);

    for i in 0..n {
        let a = tex.albedo_rgb[i];
        albedo_rgb.push(linear_to_srgb_u8(a[0]));
        albedo_rgb.push(linear_to_srgb_u8(a[1]));
        albedo_rgb.push(linear_to_srgb_u8(a[2]));

        let nr = tex.normal_xyz[i];
        normal_rgb.push(((nr[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
        normal_rgb.push(((nr[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
        normal_rgb.push(((nr[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);

        let r = tex.roughness[i];
        let g = (if r.is_finite() { r.clamp(0.0, 1.0) } else { 0.5 } * 255.0).round() as u8;
        // R = 1.0 (AO placeholder), G = roughness, B = 0.0 (metallic).
        mr_rgb.push(255);
        mr_rgb.push(g);
        mr_rgb.push(0);
    }

    Ok([
        encode_rgb_png(size, size, &albedo_rgb)?,
        encode_rgb_png(size, size, &normal_rgb)?,
        encode_rgb_png(size, size, &mr_rgb)?,
    ])
}

// ============================================================================
// FACS preset lookup
// ============================================================================

fn morph_preset_muscles(name: &str) -> [f32; MUSCLE_COUNT] {
    if name == "jaw_open" {
        let mut v = [0.0f32; MUSCLE_COUNT];
        v[ch::JAW_OPEN] = 1.0;
        return v;
    }
    FaceMuscleState::from_preset_name(name)
        .unwrap_or_else(FaceMuscleState::neutral)
        .values
}

// ============================================================================
// Public exporter API
// ============================================================================

struct MeshPrimMeta {
    pos_acc: usize,
    norm_acc: usize,
    uv_acc: Option<usize>,
    color_acc: Option<usize>,
    joints_acc: Option<usize>,
    weights_acc: Option<usize>,
    indices_acc: usize,
    material_idx: usize,
    morph_pos_accs: Vec<usize>,
}

struct MeshMeta {
    name: String,
    prim: MeshPrimMeta,
    target_names: Vec<String>,
}

/// Computes per-vertex linear `COLOR_0` attributes for the Body primitive so
/// `PelvicMucosa`, `Lips`, and `Areola` coloration is preserved on `.glb` export.
///
/// When `embed_matsynth_textures` is enabled, `baseColorTexture` already carries
/// the base body skin albedo, so `COLOR_0` encodes the glTF 2.0 relative linear
/// tint (`Body ≈ [1, 1, 1]`, rosy/melanin regions cleanly modulated without
/// double-darkening). When untextured, `COLOR_0` carries direct linear vertex RGB.
fn build_body_vertex_colors(human: &GrownHuman, nv: usize, embed_matsynth_textures: bool) -> Vec<[f32; 3]> {
    let swatch = infer_skin_swatch(human);
    let body_mean = [
        swatch.base_linear_rgb[0].clamp(0.05, 1.0),
        swatch.base_linear_rgb[1].clamp(0.05, 1.0),
        swatch.base_linear_rgb[2].clamp(0.05, 1.0),
    ];

    let mut out = Vec::with_capacity(nv);
    for i in 0..nv {
        let mut rgb = human.colors.get(i).copied().unwrap_or(body_mean);
        for c in &mut rgb {
            *c = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.5 };
        }

        if let Some(mask) = human.skin_masks.get(i) {
            let l1_diff = (rgb[0] - body_mean[0]).abs()
                + (rgb[1] - body_mean[1]).abs()
                + (rgb[2] - body_mean[2]).abs();
            let already_tinted = l1_diff > 0.015;
            if !already_tinted {
                match mask.chart {
                    SkinChartRegion::Lips => {
                        let f = mask.flush.clamp(0.25, 1.0);
                        rgb = [
                            (rgb[0] * (1.0 - 0.05 * f) + 0.10 * f).clamp(0.0, 1.0),
                            (rgb[1] * (1.0 - 0.36 * f)).clamp(0.0, 1.0),
                            (rgb[2] * (1.0 - 0.28 * f)).clamp(0.0, 1.0),
                        ];
                    }
                    SkinChartRegion::Areola => {
                        let m = mask.melanin.clamp(0.20, 1.0);
                        let f = mask.flush.clamp(0.15, 1.0);
                        rgb = [
                            (rgb[0] * (1.0 - 0.24 * m) + 0.03 * f).clamp(0.0, 1.0),
                            (rgb[1] * (1.0 - 0.42 * m - 0.14 * f)).clamp(0.0, 1.0),
                            (rgb[2] * (1.0 - 0.44 * m - 0.10 * f)).clamp(0.0, 1.0),
                        ];
                    }
                    SkinChartRegion::PelvicMucosa => {
                        let f = mask.flush.clamp(0.30, 1.0);
                        rgb = [
                            (rgb[0] * (1.0 - 0.05 * f) + 0.09 * f).clamp(0.0, 1.0),
                            (rgb[1] * (1.0 - 0.34 * f)).clamp(0.0, 1.0),
                            (rgb[2] * (1.0 - 0.26 * f)).clamp(0.0, 1.0),
                        ];
                    }
                    SkinChartRegion::Body | SkinChartRegion::Face | SkinChartRegion::Nails => {}
                }
            }
        }

        if embed_matsynth_textures {
            rgb = [
                (rgb[0] / body_mean[0]).clamp(0.0, 1.0),
                (rgb[1] / body_mean[1]).clamp(0.0, 1.0),
                (rgb[2] / body_mean[2]).clamp(0.0, 1.0),
            ];
        }
        out.push(rgb);
    }
    out
}

#[inline]
fn sorted_edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Recovers the exact pass-by-pass Red-Green midpoint parent edges `(u, v)` for
/// every refined vertex `m >= n_cc` (immune to `HashSet` vertex insertion order).
///
/// Returns `(pass_of, parent_of, pass_order)` where:
/// - `pass_of[i] == 0` for canonical Catmull-Clark vertices `0..n_cc`
/// - `parent_of[m] == Some((u, v))` (`u < v`) for every resolved refined vertex
/// - `pass_order` lists resolved vertices in strictly ascending pass order.
fn recover_red_green_parents(
    positions: &[Vec3],
    indices: &[u32],
    n_cc: usize,
) -> (Vec<u8>, Vec<Option<(usize, usize)>>, Vec<usize>) {
    let nv = positions.len();
    let mut pass_of = vec![u8::MAX; nv];
    for p in pass_of.iter_mut().take(n_cc.min(nv)) {
        *p = 0;
    }
    let mut parent_of: Vec<Option<(usize, usize)>> = vec![None; nv];
    let mut pass_order = Vec::with_capacity(nv.saturating_sub(n_cc));
    if nv <= n_cc {
        return (pass_of, parent_of, pass_order);
    }

    // Build adjacency and refined edge lookup.
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut refined_edges: HashSet<(usize, usize)> = HashSet::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        let vs = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        for k in 0..3 {
            let u = vs[k];
            let v = vs[(k + 1) % 3];
            refined_edges.insert(sorted_edge_key(u, v));
            if u >= n_cc && !nbrs[u].contains(&v) {
                nbrs[u].push(v);
            }
            if v >= n_cc && !nbrs[v].contains(&u) {
                nbrs[v].push(u);
            }
        }
    }

    // Resolve refined vertices pass-by-pass (Pass 1, Pass 2, ...).
    // A midpoint of edge (u, v) has BOTH endpoints in earlier passes and u, v are
    // NOT directly connected in the refined mesh (their edge was split by m).
    for cur_pass in 1u8..=4u8 {
        let mut newly_resolved: Vec<(usize, (usize, usize))> = Vec::new();
        for m in n_cc..nv {
            if pass_of[m] != u8::MAX {
                continue;
            }
            let pm = positions[m];
            let adj = &nbrs[m];
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_err = f32::INFINITY;
            for a in 0..adj.len() {
                let u = adj[a];
                if pass_of[u] >= cur_pass {
                    continue;
                }
                let pu = positions[u];
                for &v in &adj[a + 1..] {
                    if pass_of[v] >= cur_pass {
                        continue;
                    }
                    // In Red-Green refinement, the split endpoints (u, v) are never
                    // directly connected after the split.
                    if refined_edges.contains(&sorted_edge_key(u, v)) {
                        continue;
                    }
                    let mid = (pu + positions[v]) * 0.5;
                    let err = mid.distance_squared(pm);
                    if err < best_err {
                        best_err = err;
                        best_pair = Some(sorted_edge_key(u, v));
                    }
                }
            }
            if let Some(pair) = best_pair {
                newly_resolved.push((m, pair));
            }
        }
        if newly_resolved.is_empty() {
            break;
        }
        for (m, pair) in newly_resolved {
            pass_of[m] = cur_pass;
            parent_of[m] = Some(pair);
            pass_order.push(m);
        }
    }
    (pass_of, parent_of, pass_order)
}

/// Computes exact per-vertex morph deltas `target - rest` across Catmull-Clark
/// vertices `0..n_cc` (aligning any cyclically rotated extruded ring vertices via
/// their engorgement-invariant `(u, v)` coordinates) AND topologically matched
/// Red-Green refined vertices `n_cc..nv` (completely immune to `HashSet` vertex
/// ordering).
fn compute_topologically_matched_deltas(
    rest_human: &GrownHuman,
    target_human: &GrownHuman,
    n_cc: usize,
) -> (Vec<Vec3>, usize) {
    let nv = rest_human.rest_positions.len();
    let nv_t = target_human.rest_positions.len();
    let base_n = n_cc.min(nv).min(nv_t);
    let mut deltas = vec![Vec3::ZERO; nv];

    // Step 1: Exact 1:1 bijection on `0..base_n`, repairing any cyclic ring
    // rotation in extruded male shaft/scrotum rings using invariant UVs.
    let mut rest_to_target: Vec<Option<usize>> = vec![None; nv];
    let mut unmatched_rest = Vec::new();
    let mut unmatched_target = Vec::new();
    for i in 0..base_n {
        let ru = rest_human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let tu = target_human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        if (ru[0] - tu[0]).abs() < 1e-5 && (ru[1] - tu[1]).abs() < 1e-5 {
            rest_to_target[i] = Some(i);
            deltas[i] = target_human.rest_positions[i] - rest_human.rest_positions[i];
        } else {
            unmatched_rest.push(i);
            unmatched_target.push(i);
        }
    }
    let unmatched_base_count = unmatched_rest.len();
    if !unmatched_rest.is_empty() {
        let mut target_used = vec![false; unmatched_target.len()];
        for &ri in &unmatched_rest {
            let ru = rest_human.uvs[ri];
            let mut best_k: Option<usize> = None;
            let mut best_d2 = f32::INFINITY;
            for (k, &ti) in unmatched_target.iter().enumerate() {
                if target_used[k] {
                    continue;
                }
                let tu = target_human.uvs[ti];
                let d2 = (ru[0] - tu[0]).powi(2) + (ru[1] - tu[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_k = Some(k);
                    if d2 < 1e-10 {
                        // First ascending-order exact UV match preserves shaft-before-scrotum order.
                        break;
                    }
                }
            }
            if let Some(k) = best_k {
                if best_d2 < 1e-6 {
                    target_used[k] = true;
                    let ti = unmatched_target[k];
                    rest_to_target[ri] = Some(ti);
                    deltas[ri] = target_human.rest_positions[ti] - rest_human.rest_positions[ri];
                    continue;
                }
            }
            // Fallback to identity index if UV match is unavailable.
            rest_to_target[ri] = Some(ri);
            deltas[ri] = target_human.rest_positions[ri] - rest_human.rest_positions[ri];
        }
    }
    if nv <= base_n {
        return (deltas, unmatched_base_count);
    }

    // Step 2: Propagate exact bijective vertex map across Red-Green refined vertices.
    let (_, rest_parents, rest_order) =
        recover_red_green_parents(&rest_human.rest_positions, &rest_human.indices, base_n);
    let (_, target_parents, target_order) =
        recover_red_green_parents(&target_human.rest_positions, &target_human.indices, base_n);

    // Index target refined vertices by their canonical parent edge `(u_t, v_t)`.
    let mut target_by_edge: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(target_order.len());
    for &mt in &target_order {
        if let Some(edge) = target_parents[mt] {
            target_by_edge.insert(edge, mt);
        }
    }

    for &m in &rest_order {
        if let Some((u, v)) = rest_parents[m] {
            if let (Some(ut), Some(vt)) = (rest_to_target[u], rest_to_target[v]) {
                if let Some(&mt) = target_by_edge.get(&sorted_edge_key(ut, vt)) {
                    rest_to_target[m] = Some(mt);
                    deltas[m] = target_human.rest_positions[mt] - rest_human.rest_positions[m];
                    continue;
                }
            }
            // Clean midpoint interpolation fallback if a triangle entered/left the
            // Red-Green spatial box (e.g. extruded male shaft under full engorgement).
            deltas[m] = (deltas[u] + deltas[v]) * 0.5;
        }
    }
    (deltas, unmatched_base_count)
}

/// Computes the anatomically calibrated levator-ani / perineal-body pelvic-floor
/// contraction delta (`pelvic_floor_tone = 1.0`) directly on `rest_human`.
fn compute_levator_tone_deltas(rest_human: &GrownHuman) -> Vec<Vec3> {
    let nv = rest_human.rest_positions.len();
    let h = measure_height(&rest_human.rest_positions).unwrap_or(1.72).max(1.2);
    let sc = h / 1.72;
    let crotch_y = measure_crotch_y(&rest_human.rest_positions, h).unwrap_or(0.46 * h);

    // Locate pelvic floor center (midline around crotch_y).
    let mut z_sum = 0.0f32;
    let mut z_cnt = 0usize;
    for p in &rest_human.rest_positions {
        if p.x.abs() < 0.02 * sc && (p.y - crotch_y).abs() < 0.03 * sc {
            z_sum += p.z;
            z_cnt += 1;
        }
    }
    let pf_z = if z_cnt > 0 { z_sum / z_cnt as f32 } else { 0.0 } + 0.010 * sc;
    let pf = vec3(0.0, crotch_y, pf_z);
    let g2 = |u: f32, s: f32| (-(u * u) / (2.0 * s * s).max(1e-6)).exp();

    let mut deltas = vec![Vec3::ZERO; nv];
    for (i, &p) in rest_human.rest_positions.iter().enumerate() {
        let rel = p - pf;
        let ax = rel.x.abs() / sc;
        let ly = rel.y / sc;
        let lz = rel.z / sc;
        if ax > 0.068 || ly.abs() > 0.085 || lz < -0.090 || lz > 0.110 {
            continue;
        }
        let env = g2(ax, 0.024) * g2(ly, 0.032) * g2(lz + 0.008, 0.038);
        if env < 1e-4 {
            continue;
        }
        let mucosa_boost = rest_human
            .skin_masks
            .get(i)
            .filter(|m| m.chart == SkinChartRegion::PelvicMucosa)
            .map_or(1.0, |_| 1.25);
        let w = (env * mucosa_boost).min(1.0);
        // Levator ani / pubococcygeus contraction: superior (+Y) elevation,
        // subtle anterior (+Z) draw, and gentle medial (-sign(x)) tightening.
        let sign_x = if rel.x >= 0.0 { 1.0 } else { -1.0 };
        let lat = (ax / 0.024).clamp(0.0, 1.0);
        deltas[i] = vec3(
            -sign_x * 0.0022 * lat * w,
            0.0048 * w,
            0.0018 * w,
        ) * sc;
    }
    deltas
}

/// Computes sparse pelvic physiology morph targets (`pelvis_engorgement` and
/// `pelvis_floor_tone`) for `arch` with exact vertex alignment to
/// `basis.build_archetype(cage, arch, true, &PelvicTissueDrive::default(), build_opts)`.
/// Computes sparse pelvic physiology morph targets (`pelvis_engorgement` and
/// `pelvis_floor_tone`) for `arch` aligned directly to `rest_human`'s exact
/// vertex ordering (immune to Red-Green refinement vertex ordering).
#[must_use]
pub fn compute_pelvic_morph_targets_for_human(
    rest_human: &GrownHuman,
    cage: &BaseCage,
    basis: &GennyV5Basis,
    arch: Archetype,
    build_opts: &BuildOptions,
) -> Vec<(String, Vec<Vec3>)> {
    let n_cc = if build_opts.subd_levels == 1 {
        match arch.default_pelvic_kind() {
            PelvicAnatomyKind::Male => FastSubdStencil::builtin_male().out_verts,
            PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => {
                FastSubdStencil::builtin().out_verts
            }
        }
    } else {
        rest_human.rest_positions.len()
    };

    let eng_drive = PelvicTissueDrive {
        perfusion: 0.95,
        engorgement: 1.0,
        compliance_scale: 0.72,
        moisture: 0.90,
        temp_delta_c: 0.8,
        color_shift: 0.92,
        pelvic_floor_tone: 0.0,
    };
    let eng_human = basis.build_archetype(cage, arch, true, &eng_drive, build_opts);
    let (eng_deltas, _) = compute_topologically_matched_deltas(rest_human, &eng_human, n_cc);

    let pf_drive = PelvicTissueDrive {
        pelvic_floor_tone: 1.0,
        ..PelvicTissueDrive::default()
    };
    let pf_human = basis.build_archetype(cage, arch, true, &pf_drive, build_opts);
    let (mut pf_deltas, pf_uv_unmatched) =
        compute_topologically_matched_deltas(rest_human, &pf_human, n_cc);
    let max_pf_sq = pf_deltas
        .iter()
        .map(|d| d.length_squared())
        .fold(0.0f32, f32::max);
    if pf_uv_unmatched > 0 || max_pf_sq <= 2.5e-7 {
        pf_deltas = compute_levator_tone_deltas(rest_human);
    }

    vec![
        ("pelvis_engorgement".to_string(), eng_deltas),
        ("pelvis_floor_tone".to_string(), pf_deltas),
    ]
}

/// Computes sparse pelvic physiology morph targets (`pelvis_engorgement` and
/// `pelvis_floor_tone`) for `arch` with exact topological alignment to
/// `basis.build_archetype(cage, arch, true, &PelvicTissueDrive::default(), build_opts)`.
#[must_use]
pub fn compute_pelvic_morph_targets(
    cage: &BaseCage,
    basis: &GennyV5Basis,
    arch: Archetype,
    build_opts: &BuildOptions,
) -> Vec<(String, Vec<Vec3>)> {
    let rest_drive = PelvicTissueDrive::default();
    let rest_human = basis.build_archetype(cage, arch, true, &rest_drive, build_opts);
    compute_pelvic_morph_targets_for_human(&rest_human, cage, basis, arch, build_opts)
}

struct MaterialMeta {
    name: String,
    metallic: f32,
    roughness: f32,
    has_textures: bool,
}

struct NodeMeta {
    name: String,
    translation: Option<[f32; 3]>,
    children: Vec<usize>,
    mesh: Option<usize>,
    skin: Option<usize>,
}

#[inline]
fn glb_smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn glb_gauss3(d: Vec3, s: Vec3) -> f32 {
    let nx = d.x / s.x.max(1e-5);
    let ny = d.y / s.y.max(1e-5);
    let nz = d.z / s.z.max(1e-5);
    (-0.5 * (nx * nx + ny * ny + nz * nz)).exp()
}

/// Computes the 4 optional pelvic secondary joint rest heads (`PelvisFloor`,
/// `ShaftBase`, `ShaftTip`, `Scrotum`) parented to `Pelvis` (joint 0) and
/// smoothly transfers local pelvic vertex skin weights from `Pelvis` to those
/// secondary joints without disturbing hip/thigh or upper-body skinning.
fn build_pelvic_secondary_rig(
    human: &GrownHuman,
    base_pos: &[Vec3],
) -> ([Vec3; PELVIC_SECONDARY_JOINT_COUNT], Vec<[u8; 4]>, Vec<[f32; 4]>) {
    let nv = base_pos.len();
    let pelvis_head = human.rest_heads[0];
    let h = measure_height(base_pos).unwrap_or(1.72).max(1.2);
    let sc = h / 1.72;
    // Derive anatomical pelvic-floor crotch height from Pelvis bone head (immune
    // to hanging male scrotum shifting `measure_crotch_y` downward).
    let measured_crotch = measure_crotch_y(base_pos, h).unwrap_or(0.46 * h);
    let crotch_y = if pelvis_head.y.is_finite() && pelvis_head.y > 0.4 * h {
        (pelvis_head.y - 0.095 * sc).clamp(0.40 * h, 0.55 * h)
    } else {
        measured_crotch
    };

    // Midline anteroposterior center at pelvic-floor crotch level.
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for &p in base_pos {
        if p.x.abs() < 0.018 * sc && (p.y - crotch_y).abs() < 0.028 * sc {
            z_min = z_min.min(p.z);
            z_max = z_max.max(p.z);
        }
    }
    let pelvis_z = if z_max > z_min { 0.5 * (z_min + z_max) } else { 0.0 };

    // Probe anterior protrusion (male shaft) and inferior hanging sac (scrotum).
    let mut max_z_pt = vec3(0.0, crotch_y + 0.015 * sc, pelvis_z + 0.045 * sc);
    let mut min_y_scrotum = vec3(0.0, crotch_y, pelvis_z + 0.025 * sc);
    for &p in base_pos {
        if p.x.abs() < 0.036 * sc && p.y > crotch_y - 0.16 * sc && p.y < pelvis_head.y {
            if p.z > max_z_pt.z {
                max_z_pt = p;
            }
            if p.z > pelvis_z - 0.015 * sc && p.y < min_y_scrotum.y {
                min_y_scrotum = p;
            }
        }
    }

    let head_pf = vec3(0.0, crotch_y + 0.006 * sc, pelvis_z + 0.008 * sc);
    let has_male_shaft = max_z_pt.z > pelvis_z + 0.085 * sc;
    let head_sb = if has_male_shaft {
        vec3(0.0, crotch_y + 0.024 * sc, pelvis_z + 0.056 * sc)
    } else {
        vec3(0.0, crotch_y + 0.020 * sc, pelvis_z + 0.044 * sc)
    };
    let head_st = if has_male_shaft && max_z_pt.z > head_sb.z + 0.020 * sc {
        vec3(0.0, max_z_pt.y, max_z_pt.z - 0.008 * sc)
    } else {
        head_sb + vec3(0.0, -0.018 * sc, 0.030 * sc)
    };
    let has_scrotum = min_y_scrotum.y < crotch_y - 0.018 * sc;
    let head_sc = if has_scrotum {
        vec3(
            0.0,
            (0.45 * crotch_y + 0.55 * min_y_scrotum.y).min(crotch_y - 0.018 * sc),
            min_y_scrotum.z.max(pelvis_z + 0.022 * sc),
        )
    } else {
        vec3(0.0, crotch_y - 0.020 * sc, pelvis_z + 0.024 * sc)
    };

    let sec_heads = [head_pf, head_sb, head_st, head_sc];
    let shaft_seg = head_st - head_sb;
    let shaft_len_sq = shaft_seg.length_squared().max(1e-6);

    let mut out_bones = Vec::with_capacity(nv);
    let mut out_weights = Vec::with_capacity(nv);

    for i in 0..nv {
        let j_orig = human.bones.get(i).copied().unwrap_or([0, 0, 0, 0]);
        let w_orig = human.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let p = base_pos[i];

        // Only consider vertices in the compact pelvic volume with Pelvis ownership.
        let mut pel_w = 0.0f32;
        for k in 0..4 {
            if j_orig[k] == 0 {
                pel_w += w_orig[k].max(0.0);
            }
        }
        let in_box = pel_w > 0.12
            && p.x.abs() < 0.070 * sc
            && p.y > crotch_y - 0.16 * sc
            && p.y < pelvis_head.y + 0.03 * sc
            && p.z > pelvis_z - 0.095 * sc
            && p.z < pelvis_z + 0.30 * sc;

        if !in_box {
            out_bones.push(j_orig);
            out_weights.push(w_orig);
            continue;
        }

        let mucosa_boost = human
            .skin_masks
            .get(i)
            .filter(|m| m.chart == SkinChartRegion::PelvicMucosa)
            .map_or(1.0f32, |_| 1.25);

        let w_pf = (0.68 * mucosa_boost * glb_gauss3(p - head_pf, vec3(0.028, 0.030, 0.040) * sc))
            .clamp(0.0, 0.85);

        let rel_sb = p - head_sb;
        let t_shaft = (rel_sb.dot(shaft_seg) / shaft_len_sq).clamp(0.0, 1.0);
        let closest_shaft = head_sb + shaft_seg * t_shaft;
        let r_perp = p.distance(closest_shaft);
        let ant_gate = glb_smoothstep(pelvis_z + 0.032 * sc, pelvis_z + 0.058 * sc, p.z);
        let shaft_env = (-0.5 * (r_perp / (0.032 * sc)).powi(2)).exp() * ant_gate;
        let (w_sb, w_st) = if has_male_shaft {
            (0.75 * shaft_env * (1.0 - t_shaft), 0.82 * shaft_env * t_shaft)
        } else {
            // Subtle anterior pubic/vestibular secondary influence on female/neutral.
            (0.22 * shaft_env * (1.0 - t_shaft), 0.14 * shaft_env * t_shaft)
        };

        let sc_gate = glb_smoothstep(crotch_y + 0.010 * sc, crotch_y - 0.016 * sc, p.y);
        let w_sc = if has_scrotum {
            0.78 * glb_gauss3(p - head_sc, vec3(0.034, 0.034, 0.036) * sc) * sc_gate
        } else {
            0.12 * glb_gauss3(p - head_sc, vec3(0.024, 0.022, 0.024) * sc) * sc_gate
        };

        let sec_raw = [w_pf, w_sb, w_st, w_sc];
        let sec_sum: f32 = sec_raw.iter().sum();
        if sec_sum <= 0.015 {
            out_bones.push(j_orig);
            out_weights.push(w_orig);
            continue;
        }

        // Smoothly transfer a bounded fraction of Pelvis weight to local secondary joints.
        let transfer_frac = sec_sum.clamp(0.0, 0.85);
        let transfer_w = pel_w * transfer_frac;
        let remain_pel_w = pel_w - transfer_w;

        let mut pairs: Vec<(u8, f32)> = Vec::with_capacity(8);
        for k in 0..4 {
            let b = j_orig[k];
            let w = if b == 0 { remain_pel_w } else { w_orig[k] };
            if w > 1e-5 {
                if let Some(existing) = pairs.iter_mut().find(|(eb, _)| *eb == b) {
                    existing.1 += w;
                } else {
                    pairs.push((b, w));
                }
            }
        }
        for (si, &sw) in sec_raw.iter().enumerate() {
            let scaled = transfer_w * (sw / sec_sum);
            if scaled > 1e-4 {
                pairs.push(((BONE_COUNT + si) as u8, scaled));
            }
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(4);

        let mut j_new = [0u8; 4];
        let mut w_new = [0.0f32; 4];
        let mut norm_sum = 0.0f32;
        for (k, &(b, w)) in pairs.iter().enumerate() {
            j_new[k] = b;
            w_new[k] = w;
            norm_sum += w;
        }
        if norm_sum > 1e-8 {
            let inv = 1.0 / norm_sum;
            for wk in &mut w_new {
                *wk *= inv;
            }
        } else {
            j_new = [0, 0, 0, 0];
            w_new = [1.0, 0.0, 0.0, 0.0];
        }
        out_bones.push(j_new);
        out_weights.push(w_new);
    }

    (sec_heads, out_bones, out_weights)
}

/// Exports a watertight, 21-bone (or 25-bone with optional pelvic secondary
/// joints) rigged [`GrownHuman`] with optional 8 FACS + pelvic morph targets,
/// procedural eyeballs, extra submeshes, and embedded MatSynth PBR PNG textures
/// into a self-contained binary glTF 2.0 (`.glb`) buffer.
pub fn export_rigged_glb(
    human: &GrownHuman,
    rig: Option<&FacialMuscleRig>,
    extras: &[ExtraSubmesh<'_>],
    opts: &GlbExportOptions,
) -> Result<Vec<u8>, String> {
    let base_pos = if human.rest_positions.len() == human.positions.len()
        && !human.rest_positions.is_empty()
    {
        &human.rest_positions
    } else {
        &human.positions
    };
    let nv = base_pos.len();
    if nv == 0 {
        return Err("cannot export empty GrownHuman mesh".to_string());
    }
    if human.indices.is_empty() {
        return Err("cannot export GrownHuman mesh with zero triangles".to_string());
    }

    // Validate skeleton parent links.
    let mut bone_children: [Vec<usize>; BONE_COUNT] = core::array::from_fn(|_| Vec::new());
    let mut root_bones = Vec::new();
    for i in 0..BONE_COUNT {
        match human.parents[i] {
            Some(p) => {
                let pi = usize::from(p);
                if pi >= BONE_COUNT || pi == i {
                    return Err(format!("invalid parent bone index {p} for bone {i}"));
                }
                bone_children[pi].push(i);
            }
            None => root_bones.push(i),
        }
    }
    if root_bones.is_empty() {
        return Err("skeleton has no root bone".to_string());
    }

    let joint_count = if opts.include_pelvic_micro_rig {
        BONE_COUNT + MICRO_JOINT_COUNT
    } else if opts.include_pelvic_secondary_joints {
        BONE_COUNT + PELVIC_SECONDARY_JOINT_COUNT
    } else {
        BONE_COUNT
    };
    let mut all_rest_heads = Vec::with_capacity(joint_count);
    all_rest_heads.extend_from_slice(&human.rest_heads);

    let micro_rig_export = if opts.include_pelvic_micro_rig {
        let kind = PelvicMicroRig::infer_anatomy_kind(human);
        let micro = PelvicMicroRig::build(human, kind);
        let micro_heads = *micro.rest_joint_heads();
        let micro_names = micro.joint_names();
        let micro_parents = micro.joint_parents();
        let (micro_bones, micro_weights) = micro.export_31_joint_weights(human);
        all_rest_heads.extend_from_slice(&micro_heads);
        let mut micro_children: [Vec<usize>; MICRO_JOINT_COUNT] =
            core::array::from_fn(|_| Vec::new());
        for mi in 0..MICRO_JOINT_COUNT {
            match micro_parents[mi] {
                None => bone_children[0].push(BONE_COUNT + mi),
                Some(par) => micro_children[usize::from(par)].push(BONE_COUNT + mi),
            }
        }
        Some((
            micro_heads,
            micro_names,
            micro_parents,
            micro_children,
            micro_bones,
            micro_weights,
        ))
    } else {
        None
    };

    let secondary_rig = if !opts.include_pelvic_micro_rig && opts.include_pelvic_secondary_joints {
        let (sec_heads, sec_bones, sec_weights) = build_pelvic_secondary_rig(human, base_pos);
        all_rest_heads.extend_from_slice(&sec_heads);
        for si in 0..PELVIC_SECONDARY_JOINT_COUNT {
            bone_children[0].push(BONE_COUNT + si);
        }
        Some((sec_heads, sec_bones, sec_weights))
    } else {
        None
    };

    let mut bin = BinBuilder::new(nv * 96 + if opts.embed_matsynth_textures { 768_000 } else { 0 });

    // Body mesh normals (matching rest_positions).
    let computed_normals;
    let body_normals: &[Vec3] = if human.normals.len() == nv
        && human.normals.iter().all(|n| n.is_finite())
        && base_pos.as_ptr() == human.positions.as_ptr()
    {
        &human.normals
    } else {
        computed_normals = compute_smooth_normals(base_pos, &human.indices);
        &computed_normals
    };

    // Body attributes.
    let pos_acc = bin.push_vec3_f32(base_pos, true, Some(TARGET_ARRAY_BUFFER))?;
    let norm_acc = bin.push_vec3_f32(body_normals, false, Some(TARGET_ARRAY_BUFFER))?;
    let uv_fallback;
    let uvs: &[[f32; 2]] = if human.uvs.len() == nv {
        &human.uvs
    } else {
        uv_fallback = vec![[0.0, 0.0]; nv];
        &uv_fallback
    };
    let uv_acc = bin.push_vec2_f32(uvs, Some(TARGET_ARRAY_BUFFER));
    let body_colors = build_body_vertex_colors(human, nv, opts.embed_matsynth_textures);
    let body_color_acc = bin.push_rgb_f32(&body_colors, Some(TARGET_ARRAY_BUFFER))?;
    let (joints_acc, weights_acc) =
        if let Some((_, _, _, _, ref micro_bones, ref micro_weights)) = micro_rig_export {
            bin.push_joints_u8_and_weights_f32(micro_bones, micro_weights, nv, joint_count)
        } else if let Some((_, ref sec_bones, ref sec_weights)) = secondary_rig {
            bin.push_joints_u8_and_weights_f32(sec_bones, sec_weights, nv, joint_count)
        } else {
            bin.push_joints_u8_and_weights_f32(&human.bones, &human.weights, nv, joint_count)
        };
    let body_indices_acc = bin.push_indices_u32(&human.indices, nv)?;

    // 8 FACS sparse morph targets + optional sparse pelvic physiology morph targets.
    let mut morph_pos_accs = Vec::new();
    let mut morph_names: Vec<String> = Vec::new();
    if opts.include_morph_targets {
        if let Some(rig_ref) = rig {
            let mut posed = PosedFace::for_rig(human, rig_ref);
            morph_pos_accs.reserve(MORPH_TARGET_NAMES.len());
            morph_names.reserve(MORPH_TARGET_NAMES.len());
            for &name in &MORPH_TARGET_NAMES {
                let muscles = morph_preset_muscles(name);
                rig_ref.apply_into(human, &muscles, opts.iris_rgb, &mut posed);
                let delta_acc = bin.push_sparse_morph_delta(base_pos, &posed.positions)?;
                morph_pos_accs.push(delta_acc);
                morph_names.push(name.to_string());
            }
        }
    }
    if opts.include_pelvic_morphs && !opts.pelvic_morph_targets.is_empty() {
        morph_pos_accs.reserve(opts.pelvic_morph_targets.len());
        morph_names.reserve(opts.pelvic_morph_targets.len());
        for (name, deltas) in &opts.pelvic_morph_targets {
            if deltas.len() != nv {
                return Err(format!(
                    "pelvic morph target '{name}' length {} does not match body vertex count {nv}",
                    deltas.len()
                ));
            }
            let delta_acc = bin.push_sparse_morph_deltas(deltas)?;
            morph_pos_accs.push(delta_acc);
            morph_names.push(name.clone());
        }
    }

    // Skeleton IBMs.
    let ibm_acc = bin.push_ibms(&all_rest_heads)?;

    // Materials & optional embedded MatSynth PNGs.
    let mut materials = Vec::with_capacity(2 + extras.len());
    let mut image_bvs = Vec::new();
    let body_has_textures = opts.embed_matsynth_textures;
    if body_has_textures {
        let pngs = encode_matsynth_pngs(human, opts)?;
        for png in &pngs {
            image_bvs.push(bin.push_view(png, None));
        }
    }
    materials.push(MaterialMeta {
        name: "SkinMaterial".to_string(),
        metallic: 0.0,
        roughness: if body_has_textures { 1.0 } else { 0.56 },
        has_textures: body_has_textures,
    });

    // Nodes & meshes.
    let mut nodes = Vec::with_capacity(joint_count + 2 + extras.len());
    for i in 0..BONE_COUNT {
        let t = match human.parents[i] {
            Some(p) => human.rest_heads[i] - human.rest_heads[usize::from(p)],
            None => human.rest_heads[i],
        };
        if !t.is_finite() {
            return Err(format!("non-finite bone translation for bone {i}: {t:?}"));
        }
        nodes.push(NodeMeta {
            name: BONE_NAMES[i].to_string(),
            translation: Some([t.x, t.y, t.z]),
            children: bone_children[i].clone(),
            mesh: None,
            skin: None,
        });
    }
    if let Some((micro_heads, micro_names, micro_parents, micro_children, _, _)) = &micro_rig_export {
        let pelvis_head = human.rest_heads[0];
        for mi in 0..MICRO_JOINT_COUNT {
            let parent_head = match micro_parents[mi] {
                None => pelvis_head,
                Some(par) => micro_heads[usize::from(par)],
            };
            let t = micro_heads[mi] - parent_head;
            if !t.is_finite() {
                return Err(format!(
                    "non-finite translation for pelvic micro-rig joint '{}': {t:?}",
                    micro_names[mi]
                ));
            }
            nodes.push(NodeMeta {
                name: micro_names[mi].to_string(),
                translation: Some([t.x, t.y, t.z]),
                children: micro_children[mi].clone(),
                mesh: None,
                skin: None,
            });
        }
    } else if let Some((sec_heads, _, _)) = &secondary_rig {
        let pelvis_head = human.rest_heads[0];
        for (si, &sh) in sec_heads.iter().enumerate() {
            let t = sh - pelvis_head;
            if !t.is_finite() {
                return Err(format!(
                    "non-finite translation for pelvic secondary joint '{}': {t:?}",
                    PELVIC_SECONDARY_JOINT_NAMES[si]
                ));
            }
            nodes.push(NodeMeta {
                name: PELVIC_SECONDARY_JOINT_NAMES[si].to_string(),
                translation: Some([t.x, t.y, t.z]),
                children: Vec::new(),
                mesh: None,
                skin: None,
            });
        }
    }

    let mut scene_nodes = root_bones;

    let mut meshes = Vec::with_capacity(2 + extras.len());
    meshes.push(MeshMeta {
        name: "Body".to_string(),
        prim: MeshPrimMeta {
            pos_acc,
            norm_acc,
            uv_acc: Some(uv_acc),
            color_acc: Some(body_color_acc),
            joints_acc: Some(joints_acc),
            weights_acc: Some(weights_acc),
            indices_acc: body_indices_acc,
            material_idx: 0,
            morph_pos_accs,
        },
        target_names: morph_names,
    });
    let body_node_idx = nodes.len();
    nodes.push(NodeMeta {
        name: "Body".to_string(),
        translation: None,
        children: Vec::new(),
        mesh: Some(0),
        skin: Some(0),
    });
    scene_nodes.push(body_node_idx);

    // Optional procedural eyeballs.
    if opts.include_eyeballs {
        if let Some(rig_ref) = rig {
            let (eye_pos, eye_norm, eye_colors) =
                rig_ref.eyes.pose(0.0, 0.0, 0.0, 0.0, opts.iris_rgb);
            let eye_nv = eye_pos.len();
            let eye_pos_acc = bin.push_vec3_f32(&eye_pos, true, Some(TARGET_ARRAY_BUFFER))?;
            let eye_norm_acc = bin.push_vec3_f32(&eye_norm, false, Some(TARGET_ARRAY_BUFFER))?;
            let eye_col_acc = bin.push_rgb_f32(&eye_colors, Some(TARGET_ARRAY_BUFFER))?;
            let eye_idx_acc = bin.push_indices_u32(&rig_ref.eyes.indices, eye_nv)?;

            let mat_idx = materials.len();
            materials.push(MaterialMeta {
                name: "EyeMaterial".to_string(),
                metallic: 0.0,
                roughness: 0.08,
                has_textures: false,
            });
            let mesh_idx = meshes.len();
            meshes.push(MeshMeta {
                name: "Eyes".to_string(),
                prim: MeshPrimMeta {
                    pos_acc: eye_pos_acc,
                    norm_acc: eye_norm_acc,
                    uv_acc: None,
                    color_acc: Some(eye_col_acc),
                    joints_acc: None,
                    weights_acc: None,
                    indices_acc: eye_idx_acc,
                    material_idx: mat_idx,
                    morph_pos_accs: Vec::new(),
                },
                target_names: Vec::new(),
            });
            let node_idx = nodes.len();
            nodes.push(NodeMeta {
                name: "Eyes".to_string(),
                translation: None,
                children: Vec::new(),
                mesh: Some(mesh_idx),
                skin: None,
            });
            scene_nodes.push(node_idx);
        }
    }

    // Extra submeshes (teeth, tongue, oral hood, hair, etc.).
    for ex in extras {
        let ex_nv = ex.positions.len();
        if ex_nv == 0 {
            return Err(format!("extra submesh '{}' has zero vertices", ex.name));
        }
        if ex.normals.len() != ex_nv || ex.colors.len() != ex_nv {
            return Err(format!(
                "extra submesh '{}' attribute length mismatch (pos={ex_nv}, norm={}, col={})",
                ex.name,
                ex.normals.len(),
                ex.colors.len()
            ));
        }
        let ex_pos_acc = bin.push_vec3_f32(ex.positions, true, Some(TARGET_ARRAY_BUFFER))?;
        let ex_norm_acc = bin.push_vec3_f32(ex.normals, false, Some(TARGET_ARRAY_BUFFER))?;
        let ex_col_acc = bin.push_rgb_f32(ex.colors, Some(TARGET_ARRAY_BUFFER))?;
        let ex_idx_acc = bin.push_indices_u32(ex.indices, ex_nv)?;

        let metallic = if ex.metallic.is_finite() {
            ex.metallic.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let roughness = if ex.roughness.is_finite() {
            ex.roughness.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let mat_idx = materials.len();
        materials.push(MaterialMeta {
            name: format!("{}Material", ex.name),
            metallic,
            roughness,
            has_textures: false,
        });
        let mesh_idx = meshes.len();
        meshes.push(MeshMeta {
            name: ex.name.to_string(),
            prim: MeshPrimMeta {
                pos_acc: ex_pos_acc,
                norm_acc: ex_norm_acc,
                uv_acc: None,
                color_acc: Some(ex_col_acc),
                joints_acc: None,
                weights_acc: None,
                indices_acc: ex_idx_acc,
                material_idx: mat_idx,
                morph_pos_accs: Vec::new(),
            },
            target_names: Vec::new(),
        });
        let node_idx = nodes.len();
        nodes.push(NodeMeta {
            name: ex.name.to_string(),
            translation: None,
            children: Vec::new(),
            mesh: Some(mesh_idx),
            skin: None,
        });
        scene_nodes.push(node_idx);
    }

    // Pad BIN chunk to 4-byte boundary.
    bin.align4();

    // Serialize glTF 2.0 JSON.
    let mut json = String::with_capacity(8_192);
    json.push_str(r#"{"asset":{"version":"2.0","generator":"genny-v5 glb_export"},"scene":0,"scenes":[{"nodes":["#);
    for (i, &n) in scene_nodes.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(json, "{n}");
    }
    json.push_str(r#"]}],"nodes":["#);
    for (i, node) in nodes.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(r#"{"name":"#);
        push_json_str(&mut json, &node.name);
        if let Some(t) = node.translation {
            json.push_str(r#","translation":"#);
            push_json_vec3(&mut json, t)?;
        }
        if !node.children.is_empty() {
            json.push_str(r#","children":["#);
            for (ci, &c) in node.children.iter().enumerate() {
                if ci > 0 {
                    json.push(',');
                }
                let _ = write!(json, "{c}");
            }
            json.push(']');
        }
        if let Some(m) = node.mesh {
            let _ = write!(json, r#","mesh":{m}"#);
        }
        if let Some(s) = node.skin {
            let _ = write!(json, r#","skin":{s}"#);
        }
        json.push('}');
    }
    json.push_str(r#"],"skins":[{"name":"HumanSkeleton","inverseBindMatrices":"#);
    let _ = write!(json, "{ibm_acc}");
    let _ = write!(json, r#","skeleton":{},"joints":["#, scene_nodes[0]);
    for ji in 0..joint_count {
        if ji > 0 {
            json.push(',');
        }
        let _ = write!(json, "{ji}");
    }
    json.push_str(r#"]}],"materials":["#);
    for (i, mat) in materials.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(r#"{"name":"#);
        push_json_str(&mut json, &mat.name);
        json.push_str(r#","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"metallicFactor":"#);
        push_json_f32(&mut json, mat.metallic)?;
        json.push_str(r#","roughnessFactor":"#);
        push_json_f32(&mut json, mat.roughness)?;
        if mat.has_textures {
            json.push_str(r#","baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":2}"#);
        }
        json.push('}');
        if mat.has_textures {
            json.push_str(r#","normalTexture":{"index":1}"#);
        }
        json.push('}');
    }
    json.push(']');

    if body_has_textures {
        let img_names = ["skin_baseColor", "skin_normal", "skin_metallicRoughness"];
        json.push_str(r#","samplers":[{"magFilter":"#);
        let _ = write!(
            json,
            r#"{FILTER_LINEAR},"minFilter":{FILTER_LINEAR_MIPMAP_LINEAR},"wrapS":{WRAP_REPEAT},"wrapT":{WRAP_REPEAT}}}]"#
        );
        json.push_str(r#","images":["#);
        for (i, &bv) in image_bvs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(r#"{"name":"#);
            push_json_str(&mut json, img_names[i]);
            let _ = write!(json, r#","bufferView":{bv},"mimeType":"image/png"}}"#);
        }
        json.push_str(r#"],"textures":[{"sampler":0,"source":0},{"sampler":0,"source":1},{"sampler":0,"source":2}]"#);
    }

    json.push_str(r#","meshes":["#);
    for (i, mesh) in meshes.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let p = &mesh.prim;
        json.push_str(r#"{"name":"#);
        push_json_str(&mut json, &mesh.name);
        json.push_str(r#","primitives":[{"attributes":{"POSITION":"#);
        let _ = write!(json, r#"{},"NORMAL":{}"#, p.pos_acc, p.norm_acc);
        if let Some(uv) = p.uv_acc {
            let _ = write!(json, r#","TEXCOORD_0":{uv}"#);
        }
        if let Some(c) = p.color_acc {
            let _ = write!(json, r#","COLOR_0":{c}"#);
        }
        if let Some(j) = p.joints_acc {
            let _ = write!(json, r#","JOINTS_0":{j}"#);
        }
        if let Some(w) = p.weights_acc {
            let _ = write!(json, r#","WEIGHTS_0":{w}"#);
        }
        let _ = write!(
            json,
            r#"}},"indices":{},"material":{}"#,
            p.indices_acc, p.material_idx
        );
        if !p.morph_pos_accs.is_empty() {
            json.push_str(r#","targets":["#);
            for (ti, &t_acc) in p.morph_pos_accs.iter().enumerate() {
                if ti > 0 {
                    json.push(',');
                }
                let _ = write!(json, r#"{{"POSITION":{t_acc}}}"#);
            }
            json.push(']');
        }
        json.push_str("}]");
        if !mesh.target_names.is_empty() {
            json.push_str(r#","extras":{"targetNames":["#);
            for (ti, tname) in mesh.target_names.iter().enumerate() {
                if ti > 0 {
                    json.push(',');
                }
                push_json_str(&mut json, tname);
            }
            json.push_str("]}");
        }
        json.push('}');
    }
    json.push(']');

    json.push_str(r#","buffers":[{"byteLength":"#);
    let _ = write!(json, "{}", bin.bytes.len());
    json.push_str(r#"}],"bufferViews":["#);
    for (i, bv) in bin.views.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}"#,
            bv.byte_offset, bv.byte_length
        );
        if let Some(target) = bv.target {
            let _ = write!(json, r#","target":{target}"#);
        }
        json.push('}');
    }
    json.push_str(r#"],"accessors":["#);
    for (i, acc) in bin.accessors.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push('{');
        if let Some(bv) = acc.buffer_view {
            let _ = write!(json, r#""bufferView":{bv},"#);
        }
        let _ = write!(
            json,
            r#""componentType":{},"count":{},"type":""#,
            acc.component_type, acc.count
        );
        json.push_str(acc.acc_type);
        json.push('"');
        if let Some(lo) = acc.min {
            json.push_str(r#","min":"#);
            push_json_vec3(&mut json, lo)?;
        }
        if let Some(hi) = acc.max {
            json.push_str(r#","max":"#);
            push_json_vec3(&mut json, hi)?;
        }
        if let Some(sp) = &acc.sparse {
            let _ = write!(
                json,
                r#","sparse":{{"count":{},"indices":{{"bufferView":{},"byteOffset":0,"componentType":{COMP_UNSIGNED_INT}}},"values":{{"bufferView":{},"byteOffset":0}}}}"#,
                sp.count, sp.indices_bv, sp.values_bv
            );
        }
        json.push('}');
    }
    json.push_str("]}");

    // Pad JSON chunk with ASCII spaces (0x20) to 4-byte boundary.
    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(0x20);
    }

    let total_len = 12usize
        .checked_add(8)
        .and_then(|n| n.checked_add(json_bytes.len()))
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(bin.bytes.len()))
        .ok_or_else(|| "GLB size overflow".to_string())?;
    let total_u32 =
        u32::try_from(total_len).map_err(|_| "GLB exceeds 4 GiB u32 header limit".to_string())?;
    let json_len_u32 =
        u32::try_from(json_bytes.len()).map_err(|_| "JSON chunk exceeds 4 GiB".to_string())?;
    let bin_len_u32 =
        u32::try_from(bin.bytes.len()).map_err(|_| "BIN chunk exceeds 4 GiB".to_string())?;

    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
    glb.extend_from_slice(&total_u32.to_le_bytes());
    glb.extend_from_slice(&json_len_u32.to_le_bytes());
    glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&bin_len_u32.to_le_bytes());
    glb.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    glb.extend_from_slice(&bin.bytes);
    Ok(glb)
}

// ============================================================================
// Pure-Rust strict JSON parser & GLB validator (zero serde, zero panics)
// ============================================================================

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Num(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => {
                if *n > usize::MAX as f64 {
                    None
                } else {
                    Some(*n as usize)
                }
            }
            _ => None,
        }
    }
    fn as_u32(&self) -> Option<u32> {
        self.as_usize().and_then(|v| u32::try_from(v).ok())
    }
    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?.get(key)
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.src.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8, String> {
        let b = self
            .src
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unexpected end of JSON".to_string())?;
        self.pos += 1;
        Ok(b)
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        let b = self.next()?;
        if b != expected {
            return Err(format!(
                "expected '{}' at byte {}, got 0x{b:02x}",
                expected as char,
                self.pos.saturating_sub(1)
            ));
        }
        Ok(())
    }

    fn parse(mut self) -> Result<JsonVal, String> {
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(format!("trailing bytes in JSON at offset {}", self.pos));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        let res = match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.parse_lit(b"true", JsonVal::Bool),
            Some(b'f') => self.parse_lit(b"false", JsonVal::Bool),
            Some(b'n') => self.parse_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(format!("unexpected JSON byte 0x{b:02x} at {}", self.pos)),
            None => Err("unexpected EOF in JSON value".to_string()),
        };
        self.depth -= 1;
        res
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        let end = self
            .pos
            .checked_add(lit.len())
            .ok_or_else(|| "JSON offset overflow".to_string())?;
        let slice = self
            .src
            .get(self.pos..end)
            .ok_or_else(|| "truncated JSON literal".to_string())?;
        if slice != lit {
            return Err("invalid JSON literal".to_string());
        }
        self.pos = end;
        Ok(val)
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut v = 0u16;
        for _ in 0..4 {
            let b = self.next()?;
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err("invalid hex digit in \\u escape".to_string()),
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = Vec::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => {
                    return String::from_utf8(out)
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string());
                }
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                self.expect_byte(b'\\')?;
                                self.expect_byte(b'u')?;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid UTF-16 surrogate pair".to_string());
                                }
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(cp)
                                    .ok_or_else(|| "invalid Unicode scalar value".to_string())?
                            } else {
                                char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid \\u code point".to_string())?
                            };
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err("invalid JSON escape sequence".to_string()),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in JSON string".to_string()),
                _ => out.push(b),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON number".to_string()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let fstart = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == fstart {
                return Err("invalid JSON fractional number".to_string());
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let estart = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == estart {
                return Err("invalid JSON exponent".to_string());
            }
        }
        let s = self
            .src
            .get(start..self.pos)
            .and_then(|b| std::str::from_utf8(b).ok())
            .ok_or_else(|| "invalid UTF-8 in JSON number".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number '{s}'"))?;
        if !n.is_finite() {
            return Err(format!("non-finite JSON number '{s}'"));
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(out));
        }
        loop {
            out.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(out));
                }
                _ => return Err("expected ',' or ']' in JSON array".to_string()),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}' in JSON object".to_string()),
            }
        }
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let s = bytes.get(off..end)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(read_u32_le(bytes, off)?))
}

fn component_size(comp: u32) -> Option<usize> {
    match comp {
        5_120 | COMP_UNSIGNED_BYTE => Some(1),
        5_122 | COMP_UNSIGNED_SHORT => Some(2),
        COMP_UNSIGNED_INT | COMP_FLOAT => Some(4),
        _ => None,
    }
}

fn type_components(ty: &str) -> Option<usize> {
    match ty {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" | "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

struct ParsedView<'a> {
    slice: &'a [u8],
}

fn check_accessor_slice<'a, 'b>(
    acc: &'b JsonVal,
    views: &[ParsedView<'a>],
) -> Result<(u32, &'b str, usize, Option<&'a [u8]>), String> {
    let comp = acc
        .get("componentType")
        .and_then(JsonVal::as_u32)
        .ok_or_else(|| "accessor missing componentType".to_string())?;
    let csize = component_size(comp).ok_or_else(|| format!("unknown componentType {comp}"))?;
    let ty = acc
        .get("type")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "accessor missing type".to_string())?;
    let comps = type_components(ty).ok_or_else(|| format!("unknown accessor type '{ty}'"))?;
    let count = acc
        .get("count")
        .and_then(JsonVal::as_usize)
        .ok_or_else(|| "accessor missing count".to_string())?;
    let elem_bytes = csize
        .checked_mul(comps)
        .ok_or_else(|| "accessor element size overflow".to_string())?;
    let total_bytes = elem_bytes
        .checked_mul(count)
        .ok_or_else(|| "accessor total size overflow".to_string())?;

    let slice = if let Some(bv_val) = acc.get("bufferView") {
        let bv_idx = bv_val
            .as_usize()
            .ok_or_else(|| "invalid accessor bufferView index".to_string())?;
        let bv = views
            .get(bv_idx)
            .ok_or_else(|| format!("accessor bufferView {bv_idx} out of bounds"))?;
        let off = acc
            .get("byteOffset")
            .and_then(JsonVal::as_usize)
            .unwrap_or(0);
        let end = off
            .checked_add(total_bytes)
            .ok_or_else(|| "accessor byte range overflow".to_string())?;
        Some(
            bv.slice
                .get(off..end)
                .ok_or_else(|| "accessor exceeds bufferView bounds".to_string())?,
        )
    } else {
        None
    };

    if let Some(sp) = acc.get("sparse") {
        let sp_count = sp
            .get("count")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| "sparse accessor missing count".to_string())?;
        if sp_count == 0 || sp_count > count {
            return Err(format!(
                "sparse count {sp_count} invalid for accessor count {count}"
            ));
        }
        let sp_idx = sp
            .get("indices")
            .ok_or_else(|| "sparse accessor missing indices".to_string())?;
        let idx_bv_i = sp_idx
            .get("bufferView")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| "sparse indices missing bufferView".to_string())?;
        let idx_bv = views
            .get(idx_bv_i)
            .ok_or_else(|| "sparse indices bufferView out of bounds".to_string())?;
        let idx_comp = sp_idx
            .get("componentType")
            .and_then(JsonVal::as_u32)
            .ok_or_else(|| "sparse indices missing componentType".to_string())?;
        let idx_csize = component_size(idx_comp)
            .ok_or_else(|| "sparse indices invalid componentType".to_string())?;
        let idx_off = sp_idx
            .get("byteOffset")
            .and_then(JsonVal::as_usize)
            .unwrap_or(0);
        let idx_end = idx_off
            .checked_add(
                idx_csize
                    .checked_mul(sp_count)
                    .ok_or_else(|| "sparse indices size overflow".to_string())?,
            )
            .ok_or_else(|| "sparse indices range overflow".to_string())?;
        let idx_slice = idx_bv
            .slice
            .get(idx_off..idx_end)
            .ok_or_else(|| "sparse indices exceed bufferView bounds".to_string())?;
        for k in 0..sp_count {
            let v_idx = match idx_comp {
                COMP_UNSIGNED_BYTE => usize::from(*idx_slice.get(k).unwrap_or(&0)),
                COMP_UNSIGNED_SHORT => {
                    let base = k * 2;
                    let b0 = *idx_slice.get(base).unwrap_or(&0);
                    let b1 = *idx_slice.get(base + 1).unwrap_or(&0);
                    usize::from(u16::from_le_bytes([b0, b1]))
                }
                COMP_UNSIGNED_INT => read_u32_le(idx_slice, k * 4)
                    .ok_or_else(|| "truncated sparse index".to_string())?
                    as usize,
                _ => return Err("unsupported sparse index componentType".to_string()),
            };
            if v_idx >= count {
                return Err(format!(
                    "sparse index {v_idx} out of bounds for accessor count {count}"
                ));
            }
        }

        let sp_val = sp
            .get("values")
            .ok_or_else(|| "sparse accessor missing values".to_string())?;
        let val_bv_i = sp_val
            .get("bufferView")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| "sparse values missing bufferView".to_string())?;
        let val_bv = views
            .get(val_bv_i)
            .ok_or_else(|| "sparse values bufferView out of bounds".to_string())?;
        let val_off = sp_val
            .get("byteOffset")
            .and_then(JsonVal::as_usize)
            .unwrap_or(0);
        let val_end = val_off
            .checked_add(
                elem_bytes
                    .checked_mul(sp_count)
                    .ok_or_else(|| "sparse values size overflow".to_string())?,
            )
            .ok_or_else(|| "sparse values range overflow".to_string())?;
        let val_slice = val_bv
            .slice
            .get(val_off..val_end)
            .ok_or_else(|| "sparse values exceed bufferView bounds".to_string())?;
        if comp == COMP_FLOAT {
            let nfloats = sp_count.saturating_mul(comps);
            for k in 0..nfloats {
                let f = read_f32_le(val_slice, k * 4)
                    .ok_or_else(|| "truncated sparse float".to_string())?;
                if !f.is_finite() {
                    return Err("non-finite float in sparse morph target".to_string());
                }
            }
        }
    }

    Ok((comp, ty, count, slice))
}

fn check_all_finite_f32(slice: &[u8], label: &str) -> Result<(), String> {
    if !slice.len().is_multiple_of(4) {
        return Err(format!("{label} byte length not multiple of 4"));
    }
    let mut off = 0usize;
    while off < slice.len() {
        let f = read_f32_le(slice, off).ok_or_else(|| format!("truncated {label}"))?;
        if !f.is_finite() {
            return Err(format!("non-finite float in {label} at byte {off}"));
        }
        off += 4;
    }
    Ok(())
}

/// Strictly validates a binary glTF 2.0 (`.glb`) buffer without panicking on
/// arbitrary truncated or corrupted input.
pub fn validate_glb_bytes(bytes: &[u8]) -> Result<GlbSummary, String> {
    if bytes.len() < 12 {
        return Err("GLB shorter than 12-byte header".to_string());
    }
    let magic = read_u32_le(bytes, 0).ok_or_else(|| "truncated GLB magic".to_string())?;
    if magic != GLB_MAGIC {
        return Err(format!("invalid GLB magic: 0x{magic:08x}"));
    }
    let version = read_u32_le(bytes, 4).ok_or_else(|| "truncated GLB version".to_string())?;
    if version != GLB_VERSION {
        return Err(format!("unsupported GLB version: {version}"));
    }
    let total_len =
        read_u32_le(bytes, 8).ok_or_else(|| "truncated GLB length".to_string())? as usize;
    if total_len != bytes.len() {
        return Err(format!(
            "GLB header length {total_len} does not match actual size {}",
            bytes.len()
        ));
    }

    // Chunk 0: JSON.
    let json_len =
        read_u32_le(bytes, 12).ok_or_else(|| "truncated JSON chunk header".to_string())? as usize;
    let json_type =
        read_u32_le(bytes, 16).ok_or_else(|| "truncated JSON chunk type".to_string())?;
    if json_type != CHUNK_JSON {
        return Err(format!("chunk 0 type is not JSON: 0x{json_type:08x}"));
    }
    if !json_len.is_multiple_of(4) {
        return Err("JSON chunk length not 4-byte aligned".to_string());
    }
    let json_end = 20usize
        .checked_add(json_len)
        .ok_or_else(|| "JSON chunk length overflow".to_string())?;
    let json_slice = bytes
        .get(20..json_end)
        .ok_or_else(|| "JSON chunk exceeds GLB bounds".to_string())?;

    // Chunk 1: BIN.
    let bin_len = read_u32_le(bytes, json_end)
        .ok_or_else(|| "truncated BIN chunk header".to_string())? as usize;
    let bin_type = read_u32_le(bytes, json_end.checked_add(4).ok_or("offset overflow")?)
        .ok_or_else(|| "truncated BIN chunk type".to_string())?;
    if bin_type != CHUNK_BIN {
        return Err(format!("chunk 1 type is not BIN: 0x{bin_type:08x}"));
    }
    if !bin_len.is_multiple_of(4) {
        return Err("BIN chunk length not 4-byte aligned".to_string());
    }
    let bin_start = json_end
        .checked_add(8)
        .ok_or_else(|| "BIN chunk header overflow".to_string())?;
    let bin_end = bin_start
        .checked_add(bin_len)
        .ok_or_else(|| "BIN chunk length overflow".to_string())?;
    let bin_slice = bytes
        .get(bin_start..bin_end)
        .ok_or_else(|| "BIN chunk exceeds GLB bounds".to_string())?;
    if bin_end != bytes.len() {
        return Err("unexpected trailing bytes after BIN chunk".to_string());
    }

    // Parse JSON (trimming trailing ASCII space padding).
    let trimmed_json = json_slice
        .iter()
        .rposition(|&b| b != 0x20)
        .map_or(&[][..], |idx| json_slice.get(..=idx).unwrap_or(&[]));
    let root = JsonParser::new(trimmed_json).parse()?;

    let asset_ver = root
        .get("asset")
        .and_then(|a| a.get("version"))
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing asset.version".to_string())?;
    if asset_ver != "2.0" {
        return Err(format!("unsupported glTF asset.version '{asset_ver}'"));
    }

    // Buffers.
    let buffers = root
        .get("buffers")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing buffers array".to_string())?;
    let buf0_len = buffers
        .first()
        .and_then(|b| b.get("byteLength"))
        .and_then(JsonVal::as_usize)
        .ok_or_else(|| "buffers[0] missing byteLength".to_string())?;
    if buf0_len > bin_slice.len() {
        return Err(format!(
            "buffers[0].byteLength ({buf0_len}) exceeds BIN chunk ({})",
            bin_slice.len()
        ));
    }

    // BufferViews.
    let views_arr = root
        .get("bufferViews")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing bufferViews array".to_string())?;
    let mut views = Vec::with_capacity(views_arr.len());
    for (i, v) in views_arr.iter().enumerate() {
        let buf_idx = v
            .get("buffer")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| format!("bufferViews[{i}] missing buffer"))?;
        if buf_idx != 0 {
            return Err(format!("bufferViews[{i}] references invalid buffer {buf_idx}"));
        }
        let off = v.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
        let len = v
            .get("byteLength")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| format!("bufferViews[{i}] missing byteLength"))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| format!("bufferViews[{i}] offset+length overflow"))?;
        let slice = bin_slice
            .get(off..end)
            .ok_or_else(|| format!("bufferViews[{i}] exceeds BIN chunk"))?;
        views.push(ParsedView { slice });
    }

    // Accessors.
    let accessors = root
        .get("accessors")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing accessors array".to_string())?;
    for (i, acc) in accessors.iter().enumerate() {
        check_accessor_slice(acc, &views)
            .map_err(|e| format!("accessors[{i}]: {e}"))?;
    }

    let nodes = root
        .get("nodes")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing nodes array".to_string())?;
    let meshes = root
        .get("meshes")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing meshes array".to_string())?;

    // Skin & IBM checks.
    let mut joint_count = 0usize;
    if let Some(skins) = root.get("skins").and_then(JsonVal::as_arr) {
        if let Some(skin0) = skins.first() {
            let joints = skin0
                .get("joints")
                .and_then(JsonVal::as_arr)
                .ok_or_else(|| "skins[0] missing joints".to_string())?;
            joint_count = joints.len();
            for (ji, jv) in joints.iter().enumerate() {
                let ni = jv
                    .as_usize()
                    .ok_or_else(|| format!("skins[0].joints[{ji}] not an integer"))?;
                if ni >= nodes.len() {
                    return Err(format!("skins[0].joints[{ji}] node {ni} out of bounds"));
                }
            }
            let ibm_idx = skin0
                .get("inverseBindMatrices")
                .and_then(JsonVal::as_usize)
                .ok_or_else(|| "skins[0] missing inverseBindMatrices".to_string())?;
            let ibm_acc = accessors
                .get(ibm_idx)
                .ok_or_else(|| "skins[0].inverseBindMatrices out of bounds".to_string())?;
            let (comp, ty, count, slice) = check_accessor_slice(ibm_acc, &views)?;
            if comp != COMP_FLOAT || ty != "MAT4" || count != joint_count {
                return Err("skins[0].inverseBindMatrices must be MAT4 FLOAT matching joint count".to_string());
            }
            let ibm_bytes = slice.ok_or_else(|| "skins[0].inverseBindMatrices missing bufferView".to_string())?;
            check_all_finite_f32(ibm_bytes, "inverseBindMatrices")?;
        }
    }

    // Body mesh checks.
    let mesh0 = meshes
        .first()
        .ok_or_else(|| "missing meshes[0]".to_string())?;
    let prim0 = mesh0
        .get("primitives")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .ok_or_else(|| "missing meshes[0].primitives[0]".to_string())?;
    let attrs = prim0
        .get("attributes")
        .ok_or_else(|| "meshes[0].primitives[0] missing attributes".to_string())?;

    let pos_idx = attrs
        .get("POSITION")
        .and_then(JsonVal::as_usize)
        .ok_or_else(|| "body primitive missing POSITION".to_string())?;
    let pos_acc = accessors
        .get(pos_idx)
        .ok_or_else(|| "body POSITION accessor out of bounds".to_string())?;
    let (pos_comp, pos_ty, body_vertex_count, pos_slice) = check_accessor_slice(pos_acc, &views)?;
    if pos_comp != COMP_FLOAT || pos_ty != "VEC3" {
        return Err("body POSITION must be VEC3 FLOAT".to_string());
    }
    check_all_finite_f32(
        pos_slice.ok_or_else(|| "body POSITION missing bufferView".to_string())?,
        "POSITION",
    )?;

    let mut body_triangle_count = 0usize;
    if let Some(ind_idx) = prim0.get("indices").and_then(JsonVal::as_usize) {
        let ind_acc = accessors
            .get(ind_idx)
            .ok_or_else(|| "body indices accessor out of bounds".to_string())?;
        let (icomp, ity, icount, islice) = check_accessor_slice(ind_acc, &views)?;
        if ity != "SCALAR" || !icount.is_multiple_of(3) {
            return Err("body indices must be SCALAR multiple of 3".to_string());
        }
        let ibytes = islice.ok_or_else(|| "body indices missing bufferView".to_string())?;
        for k in 0..icount {
            let vi = match icomp {
                COMP_UNSIGNED_INT => read_u32_le(ibytes, k * 4)
                    .ok_or_else(|| "truncated body index".to_string())?
                    as usize,
                COMP_UNSIGNED_SHORT => {
                    let b0 = *ibytes.get(k * 2).unwrap_or(&0);
                    let b1 = *ibytes.get(k * 2 + 1).unwrap_or(&0);
                    usize::from(u16::from_le_bytes([b0, b1]))
                }
                _ => return Err("unsupported body index componentType".to_string()),
            };
            if vi >= body_vertex_count {
                return Err(format!(
                    "body index {vi} out of bounds for {body_vertex_count} vertices"
                ));
            }
        }
        body_triangle_count = icount / 3;
    }

    // Validate optional COLOR_0 on Body primitive.
    if let Some(c_idx) = attrs.get("COLOR_0").and_then(JsonVal::as_usize) {
        let c_acc = accessors
            .get(c_idx)
            .ok_or_else(|| "COLOR_0 accessor out of bounds".to_string())?;
        let (ccomp, cty, ccount, cslice) = check_accessor_slice(c_acc, &views)?;
        if ccomp != COMP_FLOAT || (cty != "VEC3" && cty != "VEC4") || ccount != body_vertex_count {
            return Err("COLOR_0 must be VEC3/VEC4 FLOAT matching body vertex count".to_string());
        }
        let cbytes = cslice.ok_or_else(|| "COLOR_0 missing bufferView".to_string())?;
        check_all_finite_f32(cbytes, "COLOR_0")?;
        let nfloats = cbytes.len() / 4;
        for k in 0..nfloats {
            let v = read_f32_le(cbytes, k * 4).ok_or_else(|| "truncated COLOR_0".to_string())?;
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("COLOR_0 component {v} outside [0, 1] at float {k}"));
            }
        }
    }

    // Validate JOINTS_0 bounds.
    if let Some(j_idx) = attrs.get("JOINTS_0").and_then(JsonVal::as_usize) {
        let j_acc = accessors
            .get(j_idx)
            .ok_or_else(|| "JOINTS_0 accessor out of bounds".to_string())?;
        let (jcomp, jty, jcount, jslice) = check_accessor_slice(j_acc, &views)?;
        if jty != "VEC4" || jcount != body_vertex_count {
            return Err("JOINTS_0 must be VEC4 matching body vertex count".to_string());
        }
        let jbytes = jslice.ok_or_else(|| "JOINTS_0 missing bufferView".to_string())?;
        if joint_count > 0 && jcomp == COMP_UNSIGNED_BYTE {
            for &b in jbytes {
                if usize::from(b) >= joint_count {
                    return Err(format!("JOINTS_0 index {b} >= joint_count {joint_count}"));
                }
            }
        }
    }

    // Validate WEIGHTS_0 normalization.
    if let Some(w_idx) = attrs.get("WEIGHTS_0").and_then(JsonVal::as_usize) {
        let w_acc = accessors
            .get(w_idx)
            .ok_or_else(|| "WEIGHTS_0 accessor out of bounds".to_string())?;
        let (wcomp, wty, wcount, wslice) = check_accessor_slice(w_acc, &views)?;
        if wcomp != COMP_FLOAT || wty != "VEC4" || wcount != body_vertex_count {
            return Err("WEIGHTS_0 must be VEC4 FLOAT matching body vertex count".to_string());
        }
        let wbytes = wslice.ok_or_else(|| "WEIGHTS_0 missing bufferView".to_string())?;
        for vi in 0..wcount {
            let mut sum = 0.0f32;
            for k in 0..4 {
                let w = read_f32_le(wbytes, (vi * 4 + k) * 4)
                    .ok_or_else(|| "truncated WEIGHTS_0 float".to_string())?;
                if !w.is_finite() || w < -1e-6 {
                    return Err(format!("invalid weight {w} at vertex {vi}"));
                }
                sum += w;
            }
            if (sum - 1.0).abs() > 1e-3 {
                return Err(format!("unnormalized skin weights sum={sum} at vertex {vi}"));
            }
        }
    }

    // Validate morph targets.
    let mut morph_target_count = 0usize;
    if let Some(targets) = prim0.get("targets").and_then(JsonVal::as_arr) {
        morph_target_count = targets.len();
        for (ti, t) in targets.iter().enumerate() {
            let tpos_idx = t
                .get("POSITION")
                .and_then(JsonVal::as_usize)
                .ok_or_else(|| format!("targets[{ti}] missing POSITION"))?;
            let tpos_acc = accessors
                .get(tpos_idx)
                .ok_or_else(|| format!("targets[{ti}].POSITION out of bounds"))?;
            let (tc, tt, tcount, tslice) = check_accessor_slice(tpos_acc, &views)?;
            if tc != COMP_FLOAT || tt != "VEC3" || tcount != body_vertex_count {
                return Err(format!(
                    "targets[{ti}].POSITION must be VEC3 FLOAT matching body vertex count"
                ));
            }
            if let Some(s) = tslice {
                check_all_finite_f32(s, "morph POSITION")?;
            }
        }
    }

    // Validate embedded PNG images.
    let mut embedded_image_count = 0usize;
    if let Some(images) = root.get("images").and_then(JsonVal::as_arr) {
        embedded_image_count = images.len();
        for (ii, img) in images.iter().enumerate() {
            let bv_idx = img
                .get("bufferView")
                .and_then(JsonVal::as_usize)
                .ok_or_else(|| format!("images[{ii}] missing bufferView"))?;
            let bv = views
                .get(bv_idx)
                .ok_or_else(|| format!("images[{ii}] bufferView out of bounds"))?;
            let mime = img.get("mimeType").and_then(JsonVal::as_str).unwrap_or("");
            if mime == "image/png" {
                let hdr = bv
                    .slice
                    .get(..8)
                    .ok_or_else(|| format!("images[{ii}] truncated PNG header"))?;
                if hdr != PNG_MAGIC {
                    return Err(format!("images[{ii}] invalid PNG magic bytes"));
                }
            }
        }
    }

    Ok(GlbSummary {
        total_bytes: bytes.len(),
        json_bytes: json_slice.len(),
        bin_bytes: bin_slice.len(),
        node_count: nodes.len(),
        joint_count,
        mesh_count: meshes.len(),
        morph_target_count,
        embedded_image_count,
        body_vertex_count,
        body_triangle_count,
    })
}
