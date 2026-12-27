// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Generalized articulated-rig instinct (`FPINST02`) with strict OSC/MIDI-style
//! [`RigClass`] and namespace bus isolation.
//!
//! While [`crate::instinct::Instinct`] (`FPINST01`) specializes in the fixed
//! 18-input → 22-joint humanoid mapping (`/rig/biped/core`), [`RigInstinct`]
//! works for **any** articulated skeleton or isolated secondary rig bus:
//! - `/rig/biped/anatomy` ([`RigClass::BipedAnatomy`]): pelvic, chest, soft-tissue,
//!   and anatomical extra bones on a biped.
//! - `/rig/biped/face` ([`RigClass::BipedFace`]): 65-channel scalar FACS facial
//!   muscle controller (`FPFACE01`, including jaw, eyes, lips, brows; strictly
//!   excluded from `BipedAnatomy`).
//! - `/rig/biped/aux` ([`RigClass::BipedAux`]): fingers, ears, hair, cloth, and
//!   non-anatomy, non-face extra bones on a biped.
//! - `/rig/quadruped` ([`RigClass::Quadruped`]): horses, dogs, wolves, deer, etc.
//! - `/rig/arachnid` ([`RigClass::Arachnid`]): 8-legged spiders and similar rigs.
//! - `/rig/avian` ([`RigClass::Avian`]): birds and winged creatures.
//! - `/rig/custom/<slug>` ([`RigClass::Custom`]): any other articulated topology.
//!
//! Every [`RigInstinct`] enforces checked routing via [`RigInstinct::predict_checked`]
//! and [`RigInstinct::apply_checked`] (and multi-bus routing via [`InstinctBus`]):
//! signals from one `RigClass` or schema **never** mutate a different rig class.

use crate::instinct::{dot_f32_unrolled4, matvec_f32_rows4, silu, turn};
use crate::skeleton::Skeleton;
use bevy_math::{Quat, Vec3};
use std::fmt;

/// Stack scratch width for zero-alloc forward passes.
const STACK_SCRATCH: usize = 256;

#[inline(always)]
fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        f32::NAN.to_bits()
    } else if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Binary magic header for generalized rig instinct payloads.
pub const RIG_INSTINCT_MAGIC: &[u8; 8] = b"FPINST02";
const MAX_NAME_BYTES: usize = 4096;
const MAX_TIPS: usize = 512;
const MAX_CHANNELS: usize = 4096;
const MAX_LAYER_WIDTH: usize = 8192;

/// Strict rig-class isolation tag, modeled after OSC/MIDI bus channels.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RigClass {
    BipedCore,
    BipedAnatomy,
    BipedAux,
    BipedFace,
    Quadruped,
    Arachnid,
    Avian,
    Custom(String),
}

impl RigClass {
    /// Canonical OSC-style namespace for this rig class.
    #[must_use]
    pub fn namespace(&self) -> String {
        match self {
            Self::BipedCore => "/rig/biped/core".into(),
            Self::BipedAnatomy => "/rig/biped/anatomy".into(),
            Self::BipedAux => "/rig/biped/aux".into(),
            Self::BipedFace => "/rig/biped/face".into(),
            Self::Quadruped => "/rig/quadruped".into(),
            Self::Arachnid => "/rig/arachnid".into(),
            Self::Avian => "/rig/avian".into(),
            Self::Custom(s) => format!("/rig/custom/{}", slugify_segment(s)),
        }
    }

    /// Compact static label for built-in rig classes (zero allocations).
    #[must_use]
    pub const fn as_static_label(&self) -> Option<&'static str> {
        match self {
            Self::BipedCore => Some("biped_core"),
            Self::BipedAnatomy => Some("biped_anatomy"),
            Self::BipedAux => Some("biped_aux"),
            Self::BipedFace => Some("biped_face"),
            Self::Quadruped => Some("quadruped"),
            Self::Arachnid => Some("arachnid"),
            Self::Avian => Some("avian"),
            Self::Custom(_) => None,
        }
    }

    /// Compact static OSC namespace for built-in rig classes (zero allocations).
    #[must_use]
    pub const fn as_static_namespace(&self) -> Option<&'static str> {
        match self {
            Self::BipedCore => Some("/rig/biped/core"),
            Self::BipedAnatomy => Some("/rig/biped/anatomy"),
            Self::BipedAux => Some("/rig/biped/aux"),
            Self::BipedFace => Some("/rig/biped/face"),
            Self::Quadruped => Some("/rig/quadruped"),
            Self::Arachnid => Some("/rig/arachnid"),
            Self::Avian => Some("/rig/avian"),
            Self::Custom(_) => None,
        }
    }

    /// Zero-alloc feed of this class's canonical label bytes into a streaming hasher.
    fn feed_label_hash(&self, mut mix: impl FnMut(&[u8])) {
        if let Some(lbl) = self.as_static_label() {
            mix(&(lbl.len() as u32).to_le_bytes());
            mix(lbl.as_bytes());
            return;
        }
        let Self::Custom(raw) = self else { return };
        // Compute slugified byte length without allocating.
        let mut slug_len = 0u32;
        let mut prev_dash = false;
        let mut saw_any = false;
        let mut pending_dash = false;
        for b in raw.bytes() {
            if b.is_ascii_alphanumeric() {
                if pending_dash {
                    slug_len += 1;
                    pending_dash = false;
                }
                slug_len += 1;
                prev_dash = false;
                saw_any = true;
            } else if !prev_dash && saw_any {
                pending_dash = true;
                prev_dash = true;
            }
        }
        let total_len = if slug_len == 0 {
            "custom:rig".len() as u32
        } else {
            "custom:".len() as u32 + slug_len
        };
        mix(&total_len.to_le_bytes());
        mix(b"custom:");
        if slug_len == 0 {
            mix(b"rig");
            return;
        }
        let mut prev_dash = false;
        let mut saw_any = false;
        let mut pending_dash = false;
        for b in raw.bytes() {
            if b.is_ascii_alphanumeric() {
                if pending_dash {
                    mix(b"-");
                    pending_dash = false;
                }
                let lo = b.to_ascii_lowercase();
                mix(std::slice::from_ref(&lo));
                prev_dash = false;
                saw_any = true;
            } else if !prev_dash && saw_any {
                pending_dash = true;
                prev_dash = true;
            }
        }
    }

    /// Compact stable label stored in binary headers and JSON manifests.
    #[must_use]
    pub fn as_label(&self) -> String {
        if let Some(lbl) = self.as_static_label() {
            lbl.into()
        } else if let Self::Custom(s) = self {
            format!("custom:{}", slugify_segment(s))
        } else {
            String::new()
        }
    }

    /// Parses either a label (`"biped_anatomy"`, `"biped_face"`, `"quadruped"`, `"custom:dragon"`)
    /// or an OSC namespace (`"/rig/biped/anatomy"`, `"/rig/biped/face"`, `"/rig/quadruped"`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "biped_core" | "bipedcore" | "/rig/biped/core" => Some(Self::BipedCore),
            "biped_anatomy" | "bipedanatomy" | "/rig/biped/anatomy" => Some(Self::BipedAnatomy),
            "biped_aux" | "bipedaux" | "/rig/biped/aux" => Some(Self::BipedAux),
            "biped_face" | "bipedface" | "/rig/biped/face" => Some(Self::BipedFace),
            "quadruped" | "/rig/quadruped" => Some(Self::Quadruped),
            "arachnid" | "/rig/arachnid" => Some(Self::Arachnid),
            "avian" | "/rig/avian" => Some(Self::Avian),
            _ => {
                if let Some(rest) = t.strip_prefix("custom:") {
                    Some(Self::Custom(slugify_segment(rest)))
                } else if let Some(rest) = t.strip_prefix("/rig/custom/") {
                    Some(Self::Custom(slugify_segment(rest)))
                } else {
                    None
                }
            }
        }
    }

    /// Full OSC-style channel address for `bone_name` under this rig class.
    #[must_use]
    pub fn address_for(&self, bone_name: &str) -> String {
        format!("{}/{}", self.namespace(), bone_name.trim())
    }
}

impl fmt::Display for RigClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_label())
    }
}

fn slugify_segment(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "rig".into()
    } else {
        out
    }
}

/// Classifies a facial muscle/expression bone into [`RigClass::BipedFace`]
/// (`/rig/biped/face`) so facial channels never misroute into pelvic anatomy
/// or body core buses.
#[must_use]
pub fn is_biped_face_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("butt_cheek") || n.contains("glute") {
        return false;
    }
    const FACE_TOKENS: &[&str] = &[
        "brow", "frontalis", "corrugator", "eyelid", "blink", "oculi", "cheek",
        "zygomatic", "nasolabial", "nostril", "lip", "mouth", "jaw", "chin",
        "mentalis", "risorius", "buccinator", "tongue", "eye_", "eyeball",
        "smile", "frown", "facs",
    ];
    FACE_TOKENS.iter().any(|tok| n.contains(tok))
}

/// Classifies an extra (non-core) humanoid bone into [`RigClass::BipedAnatomy`]
/// versus [`RigClass::BipedAux`] / [`RigClass::BipedFace`] so anatomical
/// soft-tissue buses stay strictly isolated from facial cheeks, fingers, hair,
/// and clothing accessories.
#[must_use]
pub fn is_biped_anatomy_bone(name: &str) -> bool {
    if is_biped_face_bone(name) {
        return false;
    }
    let n = name.to_ascii_lowercase();
    const ANATOMY_TOKENS: &[&str] = &[
        "vulva", "labia", "clit", "vagina", "anus", "rectum", "pelvic", "perine",
        "penis", "shaft", "glans", "testis", "testicle", "scrot", "dick", "cock",
        "breast", "boob", "nipple", "areola", "glute", "butt", "butt_cheek", "pubic",
        "pectoral", "groin", "jiggle", "ball_", "balls",
    ];
    ANATOMY_TOKENS.iter().any(|tok| n.contains(tok))
}

/// Errors produced by checked cross-rig routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RigError {
    ClassMismatch { expected: RigClass, got: RigClass },
    NamespaceMismatch { expected: String, got: String },
    SchemaMismatch { expected: u64, got: u64 },
    BusNotFound(String),
    BusMuted(String),
    BufferTooSmall { needed: usize, got: usize },
    InvalidNetwork,
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClassMismatch { expected, got } => {
                write!(f, "rig class mismatch: bus expects {expected}, target is {got}")
            }
            Self::NamespaceMismatch { expected, got } => {
                write!(f, "rig namespace mismatch: bus expects {expected}, target is {got}")
            }
            Self::SchemaMismatch { expected, got } => {
                write!(f, "rig schema hash mismatch: expected {expected:016x}, got {got:016x}")
            }
            Self::BusNotFound(ns) => write!(f, "rig bus not found: {ns}"),
            Self::BusMuted(ns) => write!(f, "rig bus is muted: {ns}"),
            Self::BufferTooSmall { needed, got } => {
                write!(f, "output buffer too small: need {needed} floats, got {got}")
            }
            Self::InvalidNetwork => write!(f, "rig instinct network topology is invalid"),
        }
    }
}

impl std::error::Error for RigError {}

/// Describes a single animated bone channel predicted by a [`RigInstinct`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigChannel {
    /// Full OSC-style channel address (e.g. `"/rig/biped/anatomy/Vulva"`).
    pub address: String,
    /// Exact bone name in the skeleton (never stripped of suffixes like `.001` or `.L`).
    pub name: String,
    /// Exact parent bone name in the skeleton.
    pub parent: String,
    /// Whether this channel also predicts parent-relative local position offset.
    pub predict_pos: bool,
    /// Rest parent-relative local position in metres (or skeleton units).
    pub rest_local_pos: [f32; 3],
    /// Rest parent-relative local rotation quaternion `[x, y, z, w]`.
    pub rest_local_rot: [f32; 4],
}

impl RigChannel {
    /// Constructs a channel with its canonical OSC-style address derived from `rig_class`.
    #[must_use]
    pub fn new(
        rig_class: &RigClass,
        name: String,
        parent: String,
        predict_pos: bool,
        rest_local_pos: [f32; 3],
        rest_local_rot: [f32; 4],
    ) -> Self {
        let address = rig_class.address_for(&name);
        Self {
            address,
            name,
            parent,
            predict_pos,
            rest_local_pos,
            rest_local_rot,
        }
    }

    /// Number of scalar network outputs occupied by this channel.
    #[must_use]
    pub const fn output_width(&self) -> usize {
        if self.predict_pos { 9 } else { 6 }
    }

    #[must_use]
    pub fn rest_pos(&self) -> Vec3 {
        Vec3::from_array(self.rest_local_pos)
    }

    #[must_use]
    pub fn rest_rot(&self) -> Quat {
        let q = Quat::from_array(self.rest_local_rot);
        if q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    }
}

/// Structural contract describing rig class, OSC namespace, root, scale, tip
/// inputs, and output channels.
#[derive(Clone, Debug, PartialEq)]
pub struct RigSchema {
    pub rig_class: RigClass,
    pub namespace: String,
    pub root: String,
    pub scale_m: f32,
    pub tips: Vec<String>,
    pub channels: Vec<RigChannel>,
}

impl RigSchema {
    /// Constructs a schema with its canonical OSC namespace populated from `rig_class`.
    #[must_use]
    pub fn new(
        rig_class: RigClass,
        root: String,
        scale_m: f32,
        tips: Vec<String>,
        channels: Vec<RigChannel>,
    ) -> Self {
        let namespace = rig_class.namespace();
        Self {
            rig_class,
            namespace,
            root,
            scale_m,
            tips,
            channels,
        }
    }

    /// Deterministic FNV-1a 64-bit hash identifying this exact rig contract
    /// `(rig_class, namespace, root, scale_m, tips, channels + rest poses)`.
    ///
    /// Zero allocations; normalizes `-0.0` to `+0.0` before mixing float bits.
    #[must_use]
    pub fn schema_hash(&self) -> u64 {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0100_0000_01b3;
        let mut h = OFFSET;
        let mix = |hash: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *hash ^= u64::from(b);
                *hash = hash.wrapping_mul(PRIME);
            }
        };
        let mix_str = |hash: &mut u64, s: &str| {
            mix(hash, &(s.len() as u32).to_le_bytes());
            mix(hash, s.as_bytes());
        };
        self.rig_class.feed_label_hash(|bytes| mix(&mut h, bytes));
        mix_str(&mut h, &self.namespace);
        mix_str(&mut h, &self.root);
        mix(&mut h, &canonical_f32_bits(self.scale_m).to_le_bytes());
        mix(&mut h, &(self.tips.len() as u32).to_le_bytes());
        for t in &self.tips {
            mix_str(&mut h, t);
        }
        mix(&mut h, &(self.channels.len() as u32).to_le_bytes());
        for ch in &self.channels {
            mix_str(&mut h, &ch.address);
            mix_str(&mut h, &ch.name);
            mix_str(&mut h, &ch.parent);
            mix(&mut h, &[u8::from(ch.predict_pos)]);
            for &v in &ch.rest_local_pos {
                mix(&mut h, &canonical_f32_bits(v).to_le_bytes());
            }
            for &v in &ch.rest_local_rot {
                mix(&mut h, &canonical_f32_bits(v).to_le_bytes());
            }
        }
        h
    }

    /// Input feature dimension: `tips.len() * 3 + 3`.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.tips.len() * 3 + 3
    }

    /// Output vector dimension across all channels.
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.channels.iter().map(RigChannel::output_width).sum()
    }

    /// Starting index inside the flat output vector for each channel.
    #[must_use]
    pub fn channel_offsets(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.channels.len());
        let mut off = 0;
        for ch in &self.channels {
            out.push(off);
            off += ch.output_width();
        }
        out
    }

    /// Checks structural invariants, OSC namespace agreement, and finiteness.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let ns_ok = match self.rig_class.as_static_namespace() {
            Some(expected) => self.namespace == expected,
            None => self.namespace == self.rig_class.namespace(),
        };
        if !ns_ok
            || self.root.is_empty()
            || !self.scale_m.is_finite()
            || self.scale_m <= 0.0
            || self.tips.is_empty()
            || self.tips.len() > MAX_TIPS
            || self.channels.is_empty()
            || self.channels.len() > MAX_CHANNELS
        {
            return false;
        }
        if self.tips.iter().any(|t| t.is_empty() || t.len() > MAX_NAME_BYTES) {
            return false;
        }
        let ns_len = self.namespace.len();
        for ch in &self.channels {
            if ch.name.is_empty()
                || ch.name.len() > MAX_NAME_BYTES
                || ch.parent.len() > MAX_NAME_BYTES
                || !ch.address.starts_with(self.namespace.as_str())
                || ch.address.as_bytes().get(ns_len) != Some(&b'/')
                || !ch.rest_local_pos.iter().all(|v| v.is_finite())
                || !ch.rest_local_rot.iter().all(|v| v.is_finite())
            {
                return false;
            }
        }
        true
    }

    /// Encodes a pose query into the flat input vector expected by [`RigInstinct`].
    #[must_use]
    pub fn encode_query(&self, root: (Vec3, Quat), tips: &[Vec3]) -> Vec<f32> {
        let inv_scale = 1.0 / self.scale_m.max(1e-5);
        let back = root.1.inverse();
        let mut x = vec![0.0f32; self.input_dim()];
        for k in 0..self.tips.len() {
            if let Some(&t) = tips.get(k) {
                let rel = (back * (t - root.0)) * inv_scale;
                x[k * 3..k * 3 + 3].copy_from_slice(&rel.to_array());
            }
        }
        let up = (back * Vec3::Y).to_array();
        let base = self.tips.len() * 3;
        x[base..base + 3].copy_from_slice(&up);
        x
    }
}

/// Arbitrary-width MLP predicting parent-relative transforms for one strictly
/// isolated rig bus (`FPINST02`).
#[derive(Clone, Debug, PartialEq)]
pub struct RigInstinct {
    pub schema: RigSchema,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    /// Layer widths from `schema.input_dim()` to `schema.output_dim()`.
    pub sizes: Vec<usize>,
    /// Per layer `(weights_row_major, biases)`.
    pub layers: Vec<(Vec<f32>, Vec<f32>)>,
    /// Provenance lines written by the trainer.
    pub sources: String,
}

fn predict_into_stack<const N: usize>(
    rig: &RigInstinct,
    root: (Vec3, Quat),
    tips: &[Vec3],
    out: &mut [f32],
) -> Result<usize, RigError> {
    let last = rig.layers.len() - 1;
    let in_dim = rig.schema.input_dim();
    let out_dim = rig.schema.output_dim();
    let mut buf_a = [0.0f32; N];
    let mut buf_b = [0.0f32; N];

    let inv_scale = 1.0 / rig.schema.scale_m.max(1e-5);
    let back = root.1.inverse();
    let tip_count = rig.schema.tips.len();
    for k in 0..tip_count {
        let base = k * 3;
        let raw = if let Some(&t) = tips.get(k) {
            ((back * (t - root.0)) * inv_scale).to_array()
        } else {
            [0.0, 0.0, 0.0]
        };
        buf_a[base] = (raw[0] - rig.mean[base]) * rig.scale[base];
        buf_a[base + 1] = (raw[1] - rig.mean[base + 1]) * rig.scale[base + 1];
        buf_a[base + 2] = (raw[2] - rig.mean[base + 2]) * rig.scale[base + 2];
    }
    let up = (back * Vec3::Y).to_array();
    let up_base = tip_count * 3;
    buf_a[up_base] = (up[0] - rig.mean[up_base]) * rig.scale[up_base];
    buf_a[up_base + 1] = (up[1] - rig.mean[up_base + 1]) * rig.scale[up_base + 1];
    buf_a[up_base + 2] = (up[2] - rig.mean[up_base + 2]) * rig.scale[up_base + 2];

    let mut cur_len = in_dim;
    let mut a_is_src = true;
    for (l, (w, b)) in rig.layers.iter().enumerate() {
        let l_out = b.len();
        if cur_len == 0 || l_out == 0 || w.len() < cur_len.saturating_mul(l_out) {
            return Err(RigError::InvalidNetwork);
        }
        if l == last {
            if l_out < out_dim {
                return Err(RigError::InvalidNetwork);
            }
            let src = if a_is_src {
                &buf_a[..cur_len]
            } else {
                &buf_b[..cur_len]
            };
            matvec_f32_rows4(w, b, src, &mut out[..out_dim], false);
            return Ok(out_dim);
        }
        if a_is_src {
            matvec_f32_rows4(w, b, &buf_a[..cur_len], &mut buf_b[..l_out], true);
        } else {
            matvec_f32_rows4(w, b, &buf_b[..cur_len], &mut buf_a[..l_out], true);
        }
        cur_len = l_out;
        a_is_src = !a_is_src;
    }
    Err(RigError::InvalidNetwork)
}

#[cold]
fn predict_into_heap(
    rig: &RigInstinct,
    root: (Vec3, Quat),
    tips: &[Vec3],
    out: &mut [f32],
) -> Result<usize, RigError> {
    let Some(last) = rig.layers.len().checked_sub(1) else {
        return Err(RigError::InvalidNetwork);
    };
    let in_dim = rig.mean.len().min(rig.scale.len());
    let out_dim = rig.schema.output_dim();
    if in_dim == 0 || out_dim == 0 {
        return Err(RigError::InvalidNetwork);
    }
    if out.len() < out_dim {
        return Err(RigError::BufferTooSmall {
            needed: out_dim,
            got: out.len(),
        });
    }
    let q = rig.schema.encode_query(root, tips);
    let mut cur: Vec<f32> = (0..in_dim)
        .map(|i| (q.get(i).copied().unwrap_or(0.0) - rig.mean[i]) * rig.scale[i])
        .collect();
    let mut next = Vec::new();
    for (l, (w, b)) in rig.layers.iter().enumerate() {
        let cur_len = cur.len();
        let l_out = b.len();
        if cur_len == 0 || l_out == 0 || w.len() < cur_len.saturating_mul(l_out) {
            return Err(RigError::InvalidNetwork);
        }
        if l == last {
            if l_out < out_dim {
                return Err(RigError::InvalidNetwork);
            }
            for (o, &bias) in b[..out_dim].iter().enumerate() {
                let row = &w[o * cur_len..(o + 1) * cur_len];
                out[o] = dot_f32_unrolled4(row, &cur) + bias;
            }
            return Ok(out_dim);
        }
        next.resize(l_out, 0.0);
        for (o, (&bias, dst)) in b.iter().zip(next.iter_mut()).enumerate() {
            let row = &w[o * cur_len..(o + 1) * cur_len];
            *dst = silu(dot_f32_unrolled4(row, &cur) + bias);
        }
        std::mem::swap(&mut cur, &mut next);
    }
    Err(RigError::InvalidNetwork)
}

struct Fpinst02Reader<'a>(&'a [u8]);

impl<'a> Fpinst02Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn read_u32(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }
    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn read_f32(&mut self) -> Option<f32> {
        let v = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
        v.is_finite().then_some(v)
    }
    fn read_str(&mut self, max: usize) -> Option<String> {
        let len = self.read_u32()?;
        if len > max {
            return None;
        }
        String::from_utf8(self.take(len)?.to_vec()).ok()
    }
    fn read_f32_vec(&mut self, n: usize) -> Option<Vec<f32>> {
        let bytes = self.take(n.checked_mul(4)?)?;
        let mut v = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().ok()?;
            let x = f32::from_le_bytes(arr);
            if !x.is_finite() {
                return None;
            }
            v.push(x);
        }
        Some(v)
    }
}

fn read_fpinst02_schema(r: &mut Fpinst02Reader<'_>) -> Option<RigSchema> {
    let rig_class = RigClass::parse(&r.read_str(MAX_NAME_BYTES)?)?;
    let namespace = r.read_str(MAX_NAME_BYTES)?;
    let root = r.read_str(MAX_NAME_BYTES)?;
    let scale_m = r.read_f32()?;
    let tip_count = r.read_u32()?;
    if tip_count == 0 || tip_count > MAX_TIPS {
        return None;
    }
    let mut tips = Vec::with_capacity(tip_count);
    for _ in 0..tip_count {
        tips.push(r.read_str(MAX_NAME_BYTES)?);
    }
    let channel_count = r.read_u32()?;
    if channel_count == 0 || channel_count > MAX_CHANNELS {
        return None;
    }
    let mut channels = Vec::with_capacity(channel_count);
    for _ in 0..channel_count {
        let address = r.read_str(MAX_NAME_BYTES)?;
        let name = r.read_str(MAX_NAME_BYTES)?;
        let parent = r.read_str(MAX_NAME_BYTES)?;
        let pred_flag = r.read_u8()?;
        if pred_flag > 1 {
            return None;
        }
        let rest_local_pos = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let rest_local_rot = [r.read_f32()?, r.read_f32()?, r.read_f32()?, r.read_f32()?];
        channels.push(RigChannel {
            address,
            name,
            parent,
            predict_pos: pred_flag == 1,
            rest_local_pos,
            rest_local_rot,
        });
    }
    let schema = RigSchema {
        rig_class,
        namespace,
        root,
        scale_m,
        tips,
        channels,
    };
    schema.is_valid().then_some(schema)
}

impl RigInstinct {
    /// Inspects only the `FPINST02` header schema without decoding weights.
    pub(crate) fn inspect_schema_header(bytes: &[u8]) -> Option<(String, u64)> {
        let mut r = Fpinst02Reader(bytes.strip_prefix(RIG_INSTINCT_MAGIC)?);
        let schema = read_fpinst02_schema(&mut r)?;
        let hash = schema.schema_hash();
        Some((schema.namespace, hash))
    }

    #[must_use]
    pub fn rig_class(&self) -> &RigClass {
        &self.schema.rig_class
    }

    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.schema.namespace
    }

    #[must_use]
    pub fn schema_hash(&self) -> u64 {
        self.schema.schema_hash()
    }

    /// Validates route using a precomputed schema hash (used by [`InstinctBus`]).
    #[inline]
    pub fn check_route_with_cached_hash(
        &self,
        cached_hash: u64,
        target_class: &RigClass,
        target_namespace: Option<&str>,
        expected_hash: Option<u64>,
    ) -> Result<(), RigError> {
        if &self.schema.rig_class != target_class {
            return Err(RigError::ClassMismatch {
                expected: self.schema.rig_class.clone(),
                got: target_class.clone(),
            });
        }
        if let Some(ns) = target_namespace {
            if self.schema.namespace != ns {
                return Err(RigError::NamespaceMismatch {
                    expected: self.schema.namespace.clone(),
                    got: ns.to_string(),
                });
            }
        }
        if let Some(h) = expected_hash {
            if cached_hash != h {
                return Err(RigError::SchemaMismatch {
                    expected: cached_hash,
                    got: h,
                });
            }
        }
        Ok(())
    }

    /// Validates that a caller's target rig class (and optional namespace /
    /// schema hash) strictly matches this bus.
    pub fn check_route(
        &self,
        target_class: &RigClass,
        target_namespace: Option<&str>,
        expected_hash: Option<u64>,
    ) -> Result<(), RigError> {
        let actual = if expected_hash.is_some() {
            self.schema.schema_hash()
        } else {
            0
        };
        self.check_route_with_cached_hash(actual, target_class, target_namespace, expected_hash)
    }

    /// Builds the normalized pose query vector for `(root, tips)`.
    #[must_use]
    pub fn ask(&self, root: (Vec3, Quat), tips: &[Vec3]) -> Vec<f32> {
        self.schema.encode_query(root, tips)
    }

    /// Runs the MLP forward pass on a query vector produced by [`Self::ask`].
    #[must_use]
    pub fn answer(&self, x: &[f32]) -> Vec<f32> {
        let Some(last) = self.layers.len().checked_sub(1) else {
            return Vec::new();
        };
        let in_dim = self.mean.len().min(self.scale.len());
        if in_dim == 0 {
            return Vec::new();
        }
        let mut cur: Vec<f32> = (0..in_dim)
            .map(|i| (x.get(i).copied().unwrap_or(0.0) - self.mean[i]) * self.scale[i])
            .collect();
        let mut next = Vec::new();
        for (l, (w, b)) in self.layers.iter().enumerate() {
            let cur_len = cur.len();
            let out_len = b.len();
            if cur_len == 0 || out_len == 0 || w.len() < cur_len.saturating_mul(out_len) {
                return Vec::new();
            }
            next.resize(out_len, 0.0);
            if l == last {
                for (o, (&bias, dst)) in b.iter().zip(next.iter_mut()).enumerate() {
                    let row = &w[o * cur_len..(o + 1) * cur_len];
                    *dst = dot_f32_unrolled4(row, &cur) + bias;
                }
            } else {
                for (o, (&bias, dst)) in b.iter().zip(next.iter_mut()).enumerate() {
                    let row = &w[o * cur_len..(o + 1) * cur_len];
                    *dst = silu(dot_f32_unrolled4(row, &cur) + bias);
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }

    /// Zero-alloc raw output prediction into `out`.
    ///
    /// Uses stack `[f32; 256]` ping-pong scratch when `input_dim` and all hidden
    /// layer widths are `<= 256` (falling back to heap only for wider networks).
    pub fn predict_into(
        &self,
        root: (Vec3, Quat),
        tips: &[Vec3],
        out: &mut [f32],
    ) -> Result<usize, RigError> {
        let Some(last) = self.layers.len().checked_sub(1) else {
            return Err(RigError::InvalidNetwork);
        };
        let in_dim = self.schema.input_dim();
        let out_dim = self.schema.output_dim();
        if in_dim == 0
            || out_dim == 0
            || self.mean.len() < in_dim
            || self.scale.len() < in_dim
        {
            return Err(RigError::InvalidNetwork);
        }
        if out.len() < out_dim {
            return Err(RigError::BufferTooSmall {
                needed: out_dim,
                got: out.len(),
            });
        }
        let max_w = self.layers[..last]
            .iter()
            .map(|(_, b)| b.len())
            .fold(in_dim, usize::max);
        if max_w <= 64 {
            predict_into_stack::<64>(self, root, tips, out)
        } else if max_w <= 128 {
            predict_into_stack::<128>(self, root, tips, out)
        } else if max_w <= STACK_SCRATCH {
            predict_into_stack::<STACK_SCRATCH>(self, root, tips, out)
        } else {
            predict_into_heap(self, root, tips, out)
        }
    }

    /// Class-checked zero-alloc raw prediction into `out`.
    pub fn predict_checked_into(
        &self,
        target_class: &RigClass,
        root: (Vec3, Quat),
        tips: &[Vec3],
        out: &mut [f32],
    ) -> Result<usize, RigError> {
        self.check_route(target_class, None, None)?;
        self.predict_into(root, tips, out)
    }

    /// Predicts parent-relative `(local_rot, optional_local_pos)` for every
    /// channel in `self.schema.channels`. Gracefully falls back to rest poses
    /// if the network is empty or produces a short vector.
    #[must_use]
    pub fn predict(&self, root: (Vec3, Quat), tips: &[Vec3]) -> Vec<(Quat, Option<Vec3>)> {
        let out_dim = self.schema.output_dim();
        let mut stack_buf = [0.0f32; STACK_SCRATCH];
        let mut heap_buf = Vec::new();
        let raw_slice: &[f32] = if out_dim <= STACK_SCRATCH {
            if self.predict_into(root, tips, &mut stack_buf[..out_dim]).is_ok() {
                &stack_buf[..out_dim]
            } else {
                &[]
            }
        } else {
            heap_buf.resize(out_dim, 0.0);
            if self.predict_into(root, tips, &mut heap_buf).is_ok() {
                &heap_buf[..]
            } else {
                &[]
            }
        };
        let mut out = Vec::with_capacity(self.schema.channels.len());
        let mut off = 0usize;
        for ch in &self.schema.channels {
            let w = ch.output_width();
            if let Some(seg) = raw_slice.get(off..off + w) {
                let q = turn(&seg[..6]);
                let pos = if ch.predict_pos {
                    let d = Vec3::new(seg[6], seg[7], seg[8]) * self.schema.scale_m;
                    Some(ch.rest_pos() + d)
                } else {
                    None
                };
                out.push((q, pos));
            } else {
                out.push((ch.rest_rot(), ch.predict_pos.then(|| ch.rest_pos())));
            }
            off += w;
        }
        out
    }

    /// Class-checked prediction: refuses to cross rig boundaries.
    pub fn predict_checked(
        &self,
        target_class: &RigClass,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Vec<(Quat, Option<Vec3>)>, RigError> {
        self.check_route(target_class, None, None)?;
        Ok(self.predict(root, tips))
    }

    /// Resolves each channel's skeleton joint index once (exact match preferred,
    /// ASCII case-insensitive fallback in a single scan per channel).
    #[must_use]
    pub fn channel_indices_for(&self, sk: &Skeleton) -> Vec<Option<usize>> {
        self.schema
            .channels
            .iter()
            .map(|ch| find_joint_single_pass(&sk.names, &ch.name))
            .collect()
    }

    /// Zero-alloc application using pre-resolved `channel_indices` from
    /// [`Self::channel_indices_for`].
    pub fn apply_to_skeleton_indexed(
        &self,
        channel_indices: &[Option<usize>],
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        mut local_pos: Option<&mut [Vec3]>,
    ) {
        let out_dim = self.schema.output_dim();
        let mut stack_buf = [0.0f32; STACK_SCRATCH];
        let mut heap_buf = Vec::new();
        let raw_slice: &[f32] = if out_dim <= STACK_SCRATCH {
            if self.predict_into(root, tips, &mut stack_buf[..out_dim]).is_err() {
                return;
            }
            &stack_buf[..out_dim]
        } else {
            heap_buf.resize(out_dim, 0.0);
            if self.predict_into(root, tips, &mut heap_buf).is_err() {
                return;
            }
            &heap_buf[..]
        };

        let mut off = 0usize;
        for (ch, idx_opt) in self.schema.channels.iter().zip(channel_indices.iter()) {
            let w = ch.output_width();
            if let (Some(j), Some(seg)) = (*idx_opt, raw_slice.get(off..off + w)) {
                if let Some(slot) = rot.get_mut(j) {
                    *slot = turn(&seg[..6]);
                }
                if ch.predict_pos {
                    if let Some(pos_slice) = local_pos.as_deref_mut() {
                        if let Some(slot) = pos_slice.get_mut(j) {
                            let d = Vec3::new(seg[6], seg[7], seg[8]) * self.schema.scale_m;
                            *slot = ch.rest_pos() + d;
                        }
                    }
                }
            }
            off += w;
        }
    }

    /// Applies predicted parent-relative transforms onto matching joints of `sk`.
    pub fn apply_to_skeleton(
        &self,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        mut local_pos: Option<&mut [Vec3]>,
    ) {
        let out_dim = self.schema.output_dim();
        let mut stack_buf = [0.0f32; STACK_SCRATCH];
        let mut heap_buf = Vec::new();
        let raw_slice: &[f32] = if out_dim <= STACK_SCRATCH {
            if self.predict_into(root, tips, &mut stack_buf[..out_dim]).is_err() {
                return;
            }
            &stack_buf[..out_dim]
        } else {
            heap_buf.resize(out_dim, 0.0);
            if self.predict_into(root, tips, &mut heap_buf).is_err() {
                return;
            }
            &heap_buf[..]
        };

        let mut off = 0usize;
        for ch in &self.schema.channels {
            let w = ch.output_width();
            if let (Some(j), Some(seg)) = (find_joint_single_pass(&sk.names, &ch.name), raw_slice.get(off..off + w)) {
                if let Some(slot) = rot.get_mut(j) {
                    *slot = turn(&seg[..6]);
                }
                if ch.predict_pos {
                    if let Some(pos_slice) = local_pos.as_deref_mut() {
                        if let Some(slot) = pos_slice.get_mut(j) {
                            let d = Vec3::new(seg[6], seg[7], seg[8]) * self.schema.scale_m;
                            *slot = ch.rest_pos() + d;
                        }
                    }
                }
            }
            off += w;
        }
    }

    /// Class-checked application: returns [`RigError::ClassMismatch`] with
    /// **zero bone mutation** if `target_class` does not match this bus.
    pub fn apply_checked(
        &self,
        target_class: &RigClass,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        local_pos: Option<&mut [Vec3]>,
    ) -> Result<(), RigError> {
        self.check_route(target_class, None, None)?;
        self.apply_to_skeleton(sk, root, tips, rot, local_pos);
        Ok(())
    }

    /// Encodes this `RigInstinct` to the `FPINST02` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = RIG_INSTINCT_MAGIC.to_vec();
        let write_u32 = |o: &mut Vec<u8>, v: usize| o.extend_from_slice(&(v as u32).to_le_bytes());
        let write_str = |o: &mut Vec<u8>, s: &str| {
            write_u32(o, s.len());
            o.extend_from_slice(s.as_bytes());
        };
        let write_f32 = |o: &mut Vec<u8>, v: f32| o.extend_from_slice(&v.to_le_bytes());

        // Rig isolation header + schema
        write_str(&mut out, &self.schema.rig_class.as_label());
        write_str(&mut out, &self.schema.namespace);
        write_str(&mut out, &self.schema.root);
        write_f32(&mut out, self.schema.scale_m);
        write_u32(&mut out, self.schema.tips.len());
        for tip in &self.schema.tips {
            write_str(&mut out, tip);
        }
        write_u32(&mut out, self.schema.channels.len());
        for ch in &self.schema.channels {
            write_str(&mut out, &ch.address);
            write_str(&mut out, &ch.name);
            write_str(&mut out, &ch.parent);
            out.push(u8::from(ch.predict_pos));
            for &v in &ch.rest_local_pos {
                write_f32(&mut out, v);
            }
            for &v in &ch.rest_local_rot {
                write_f32(&mut out, v);
            }
        }

        // Network topology & provenance
        write_u32(&mut out, self.sizes.len());
        for &s in &self.sizes {
            write_u32(&mut out, s);
        }
        write_str(&mut out, &self.sources);

        // Weights & normalization
        for &v in self
            .mean
            .iter()
            .chain(&self.scale)
            .chain(self.layers.iter().flat_map(|(w, b)| w.iter().chain(b.iter())))
        {
            write_f32(&mut out, v);
        }
        out
    }

    /// Decodes and validates an `FPINST02` byte slice.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut r = Fpinst02Reader(bytes.strip_prefix(RIG_INSTINCT_MAGIC)?);
        let schema = read_fpinst02_schema(&mut r)?;

        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let layer_nodes = r.read_u32()?;
        if !(2..=9).contains(&layer_nodes) {
            return None;
        }
        let mut sizes = Vec::with_capacity(layer_nodes);
        for _ in 0..layer_nodes {
            let s = r.read_u32()?;
            if s == 0 || s > MAX_LAYER_WIDTH {
                return None;
            }
            sizes.push(s);
        }
        if sizes[0] != in_dim || sizes[layer_nodes - 1] != out_dim {
            return None;
        }
        let sources = r.read_str(1024 * 1024)?;

        let mean = r.read_f32_vec(in_dim)?;
        let scale = r.read_f32_vec(in_dim)?;
        let mut layers = Vec::with_capacity(layer_nodes - 1);
        for win in sizes.windows(2) {
            let w_count = win[0].checked_mul(win[1])?;
            let w = r.read_f32_vec(w_count)?;
            let b = r.read_f32_vec(win[1])?;
            layers.push((w, b));
        }
        r.0.is_empty().then_some(Self {
            schema,
            mean,
            scale,
            sizes,
            layers,
            sources,
        })
    }
}

#[inline]
fn find_joint_single_pass(names: &[String], target: &str) -> Option<usize> {
    let mut ci_match = None;
    for (i, n) in names.iter().enumerate() {
        if n == target {
            return Some(i);
        }
        if ci_match.is_none() && n.eq_ignore_ascii_case(target) {
            ci_match = Some(i);
        }
    }
    ci_match
}

/// Multi-bus OSC/MIDI-style router guaranteeing zero cross-class signal bleed.
///
/// Each bus owns its own namespace, [`RigClass`], cached schema hash, and mute
/// state (`u64` bitmask for the first 64 buses, fallback `Vec<String>` beyond).
#[derive(Clone, Debug, Default)]
pub struct InstinctBus {
    buses: Vec<RigInstinct>,
    cached_hashes: Vec<u64>,
    muted_mask: u64,
    muted_overflow: Vec<String>,
}

impl InstinctBus {
    #[must_use]
    pub fn new(buses: Vec<RigInstinct>) -> Self {
        let cached_hashes = buses.iter().map(RigInstinct::schema_hash).collect();
        Self {
            buses,
            cached_hashes,
            muted_mask: 0,
            muted_overflow: Vec::new(),
        }
    }

    #[inline]
    fn is_index_muted(&self, idx: usize, namespace: &str) -> bool {
        if idx < 64 {
            (self.muted_mask & (1u64 << idx)) != 0
        } else {
            self.muted_overflow.iter().any(|s| s == namespace)
        }
    }

    /// Mutes or unmutes a bus by its OSC namespace (e.g. `"/rig/biped/anatomy"`).
    pub fn set_muted(&mut self, namespace: &str, muted: bool) {
        let mut matched_any = false;
        let mut needs_overflow = false;
        for (idx, bus) in self.buses.iter().enumerate() {
            if bus.namespace() == namespace {
                matched_any = true;
                if idx < 64 {
                    if muted {
                        self.muted_mask |= 1u64 << idx;
                    } else {
                        self.muted_mask &= !(1u64 << idx);
                    }
                } else {
                    needs_overflow = true;
                }
            }
        }
        if !matched_any || needs_overflow {
            if muted {
                if !self.muted_overflow.iter().any(|s| s == namespace) {
                    self.muted_overflow.push(namespace.to_string());
                }
            } else {
                self.muted_overflow.retain(|s| s != namespace);
            }
        }
    }

    #[must_use]
    pub fn is_muted(&self, namespace: &str) -> bool {
        for (idx, bus) in self.buses.iter().enumerate() {
            if bus.namespace() == namespace {
                return self.is_index_muted(idx, namespace);
            }
        }
        self.muted_overflow.iter().any(|s| s == namespace)
    }

    #[must_use]
    pub fn cached_schema_hash(&self, idx: usize) -> Option<u64> {
        self.cached_hashes.get(idx).copied()
    }

    #[must_use]
    pub fn namespaces(&self) -> Vec<&str> {
        self.buses.iter().map(RigInstinct::namespace).collect()
    }

    #[must_use]
    pub fn buses(&self) -> &[RigInstinct] {
        &self.buses
    }

    #[must_use]
    pub fn get(&self, namespace: &str) -> Option<&RigInstinct> {
        self.buses.iter().find(|b| b.namespace() == namespace)
    }

    /// Resolves an unmuted bus by OSC namespace and verifies target class +
    /// optional schema hash using the cached hash table (0 allocations on happy path).
    #[inline]
    pub fn route_checked(
        &self,
        namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
    ) -> Result<&RigInstinct, RigError> {
        let mut found = None;
        for (idx, bus) in self.buses.iter().enumerate() {
            if bus.schema.namespace == namespace {
                found = Some((idx, bus));
                break;
            }
        }
        let Some((idx, bus)) = found else {
            return Err(RigError::BusNotFound(namespace.to_string()));
        };
        if self.is_index_muted(idx, namespace) {
            return Err(RigError::BusMuted(namespace.to_string()));
        }
        let cached_hash = self.cached_hashes.get(idx).copied().unwrap_or(0);
        bus.check_route_with_cached_hash(cached_hash, target_class, None, expected_hash)?;
        Ok(bus)
    }

    /// Zero-alloc checked route + forward prediction into `out`.
    pub fn route_and_predict_into(
        &self,
        namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
        root: (Vec3, Quat),
        tips: &[Vec3],
        out: &mut [f32],
    ) -> Result<usize, RigError> {
        let bus = self.route_checked(namespace, target_class, expected_hash)?;
        bus.predict_into(root, tips, out)
    }

    /// Applies one named bus after verifying mute state, [`RigClass`], namespace,
    /// and optional schema hash. Leaves the skeleton completely untouched on error.
    pub fn apply_checked(
        &self,
        namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        local_pos: Option<&mut [Vec3]>,
    ) -> Result<(), RigError> {
        let bus = self.route_checked(namespace, target_class, expected_hash)?;
        bus.apply_to_skeleton(sk, root, tips, rot, local_pos);
        Ok(())
    }

    /// Applies every unmuted bus matching `target_class` (ignoring all other classes).
    /// Returns the number of buses applied.
    pub fn apply_for_class(
        &self,
        target_class: &RigClass,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        mut local_pos: Option<&mut [Vec3]>,
    ) -> usize {
        let mut applied = 0usize;
        for (idx, bus) in self.buses.iter().enumerate() {
            if bus.rig_class() != target_class || self.is_index_muted(idx, bus.namespace()) {
                continue;
            }
            bus.apply_to_skeleton(sk, root, tips, rot, local_pos.as_deref_mut());
            applied += 1;
        }
        applied
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instinct::axes;

    fn make_bus(class: RigClass, root: &str, tip: &str, ch_name: &str, rot_q: Quat) -> RigInstinct {
        let ch = RigChannel::new(
            &class,
            ch_name.into(),
            root.into(),
            true,
            [0.02, -0.05, -0.08],
            [0.0, 0.0, 0.0, 1.0],
        );
        let schema = RigSchema::new(class, root.into(), 0.85, vec![tip.into()], vec![ch]);
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let mut bias = axes(rot_q).to_vec();
        bias.extend([0.05, -0.02, 0.01]);
        RigInstinct {
            schema,
            mean: vec![0.0; in_dim],
            scale: vec![1.0; in_dim],
            sizes: vec![in_dim, out_dim],
            layers: vec![(vec![0.0; in_dim * out_dim], bias)],
            sources: "open test".into(),
        }
    }

    #[test]
    fn fpinst02_round_trips_with_namespace_and_schema_hash() {
        let net = make_bus(
            RigClass::BipedAnatomy,
            "pelvis",
            "LeftHand",
            "Anus.L.001",
            Quat::from_rotation_x(0.3),
        );
        assert_eq!(net.namespace(), "/rig/biped/anatomy");
        assert_eq!(net.schema.channels[0].address, "/rig/biped/anatomy/Anus.L.001");
        let h1 = net.schema_hash();
        let bytes = net.to_bytes();
        assert_eq!(&bytes[..8], RIG_INSTINCT_MAGIC);
        let decoded = RigInstinct::from_bytes(&bytes).expect("decode FPINST02");
        assert_eq!(decoded, net);
        assert_eq!(decoded.schema_hash(), h1);
        assert!(RigInstinct::from_bytes(&bytes[..bytes.len() - 1]).is_none());
        assert!(RigInstinct::from_bytes(b"FPINST01garbage").is_none());
    }

    #[test]
    fn cross_talk_between_rig_classes_is_strictly_rejected_without_mutation() {
        let q_anat = Quat::from_rotation_z(0.5);
        let q_quad = Quat::from_rotation_x(0.7);
        let q_arach = Quat::from_rotation_y(-0.6);

        let anat = make_bus(RigClass::BipedAnatomy, "pelvis", "LeftHand", "Vulva", q_anat);
        let quad = make_bus(RigClass::Quadruped, "HorsePelvis", "FL_Hoof", "Vulva", q_quad);
        let arach = make_bus(RigClass::Arachnid, "Thorax", "Leg1_Tip", "Vulva", q_arach);

        // Deliberately reuse the same bone name "Vulva" to prove RigClass alone stops bleed!
        let sk = Skeleton {
            names: vec!["Root".into(), "Vulva".into()],
            parents: vec![None, Some(0)],
            offsets: vec![Vec3::ZERO, Vec3::Y * 0.1],
        };
        let orig_rot = vec![Quat::IDENTITY, Quat::from_rotation_x(0.11)];
        let orig_pos = vec![Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)];
        let mut rot = orig_rot.clone();
        let mut pos = orig_pos.clone();
        let tip = [Vec3::new(0.0, 1.0, 0.0)];

        // BipedAnatomy -> Quadruped MUST fail with zero mutation.
        let err = anat
            .apply_checked(&RigClass::Quadruped, &sk, (Vec3::ZERO, Quat::IDENTITY), &tip, &mut rot, Some(&mut pos))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: RigClass::Quadruped,
            }
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);

        // Quadruped -> Arachnid MUST fail with zero mutation.
        let err = quad
            .apply_checked(&RigClass::Arachnid, &sk, (Vec3::ZERO, Quat::IDENTITY), &tip, &mut rot, Some(&mut pos))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Arachnid,
            }
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);

        // Arachnid -> BipedCore MUST fail with zero mutation.
        let err = arach
            .apply_checked(&RigClass::BipedCore, &sk, (Vec3::ZERO, Quat::IDENTITY), &tip, &mut rot, Some(&mut pos))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::Arachnid,
                got: RigClass::BipedCore,
            }
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);

        // predict_checked also rejects mismatched class.
        assert!(matches!(
            anat.predict_checked(&RigClass::Quadruped, (Vec3::ZERO, Quat::IDENTITY), &tip),
            Err(RigError::ClassMismatch { .. })
        ));

        // InstinctBus routes ONLY matching unmuted namespace and supports muting.
        let mut router = InstinctBus::new(vec![anat.clone(), quad.clone(), arach.clone()]);
        assert_eq!(
            router
                .apply_checked(
                    "/rig/quadruped",
                    &RigClass::Arachnid,
                    None,
                    &sk,
                    (Vec3::ZERO, Quat::IDENTITY),
                    &tip,
                    &mut rot,
                    Some(&mut pos)
                )
                .unwrap_err(),
            RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Arachnid,
            }
        );
        assert_eq!(rot, orig_rot);

        // Mute anatomy bus: routing returns BusMuted without mutation.
        router.set_muted("/rig/biped/anatomy", true);
        assert_eq!(
            router
                .apply_checked(
                    "/rig/biped/anatomy",
                    &RigClass::BipedAnatomy,
                    None,
                    &sk,
                    (Vec3::ZERO, Quat::IDENTITY),
                    &tip,
                    &mut rot,
                    Some(&mut pos)
                )
                .unwrap_err(),
            RigError::BusMuted("/rig/biped/anatomy".into())
        );
        assert_eq!(rot, orig_rot);

        // Unmute and apply matching class succeeds.
        router.set_muted("/rig/biped/anatomy", false);
        router
            .apply_checked(
                "/rig/biped/anatomy",
                &RigClass::BipedAnatomy,
                Some(anat.schema_hash()),
                &sk,
                (Vec3::ZERO, Quat::IDENTITY),
                &tip,
                &mut rot,
                Some(&mut pos),
            )
            .expect("matching route applies");
        assert!(rot[1].angle_between(q_anat) < 1e-3);
    }

    #[test]
    fn face_bone_classification_isolates_cheeks_from_anatomy() {
        assert!(is_biped_face_bone("cheek_raiser.L"));
        assert!(!is_biped_anatomy_bone("cheek_raiser.L"));
        assert!(is_biped_anatomy_bone("butt_cheek.L"));
    }

    #[test]
    fn schema_hash_catches_scale_and_rest_mismatch_and_predict_into_guards_short_buf() {
        let a = make_bus(
            RigClass::BipedAnatomy,
            "pelvis",
            "LeftHand",
            "Vulva",
            Quat::from_rotation_x(0.25),
        );
        let mut b = a.clone();
        b.schema.scale_m = 0.86;
        assert_ne!(a.schema_hash(), b.schema_hash());

        let mut c = a.clone();
        c.schema.channels[0].rest_local_pos[0] = 0.03;
        assert_ne!(a.schema_hash(), c.schema_hash());

        let mut d = a.clone();
        d.schema.channels[0].rest_local_rot = [0.1, 0.0, 0.0, 0.99498744];
        assert_ne!(a.schema_hash(), d.schema_hash());

        // -0.0 normalizes identically to +0.0.
        let mut z_neg = a.clone();
        z_neg.schema.channels[0].rest_local_rot[0] = -0.0;
        assert_eq!(a.schema_hash(), z_neg.schema_hash());

        // predict_into rejects short buffer cleanly.
        let mut short = [0.0f32; 4];
        assert_eq!(
            a.predict_into((Vec3::ZERO, Quat::IDENTITY), &[Vec3::Y], &mut short)
                .unwrap_err(),
            RigError::BufferTooSmall { needed: 9, got: 4 }
        );

        // Empty-layer RigInstinct never panics in predict/answer.
        let mut empty = a.clone();
        empty.layers.clear();
        assert!(empty.answer(&[0.0; 6]).is_empty());
        let preds = empty.predict((Vec3::ZERO, Quat::IDENTITY), &[Vec3::Y]);
        assert_eq!(preds.len(), 1);
        assert_eq!(
            empty
                .predict_into((Vec3::ZERO, Quat::IDENTITY), &[Vec3::Y], &mut [0.0; 9])
                .unwrap_err(),
            RigError::InvalidNetwork
        );

        // Over-64 buses mute overflow fallback works cleanly.
        let many: Vec<RigInstinct> = (0..70)
            .map(|i| {
                make_bus(
                    RigClass::Custom(format!("species-{i}")),
                    "Root",
                    "Tip",
                    "Bone",
                    Quat::IDENTITY,
                )
            })
            .collect();
        let mut router = InstinctBus::new(many);
        router.set_muted("/rig/custom/species-68", true);
        assert!(router.is_muted("/rig/custom/species-68"));
        assert!(!router.is_muted("/rig/custom/species-67"));
        assert_eq!(
            router
                .route_checked(
                    "/rig/custom/species-68",
                    &RigClass::Custom("species-68".into()),
                    None,
                )
                .unwrap_err(),
            RigError::BusMuted("/rig/custom/species-68".into())
        );
        router.set_muted("/rig/custom/species-68", false);
        assert!(!router.is_muted("/rig/custom/species-68"));
        assert!(
            router
                .route_checked(
                    "/rig/custom/species-68",
                    &RigClass::Custom("species-68".into()),
                    None,
                )
                .is_ok()
        );
    }
}
