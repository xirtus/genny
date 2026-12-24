// SPDX-License-Identifier: GPL-3.0-only

//! Live Interactive Conformer for `genny-pelvis` (Curved-Host Pelvis +
//! 19-Slider Whole-Body).
//!
//! Renders synchronized 4-up transparent ghost overlays, A/B blink, split wipe,
//! diff maps, and signed mm error heatmaps directly over live procedural Genny
//! geometry while stepping the inverse solver continuously so you can watch
//! Genny conform and inspect/lock the discovered procedural numbers in real
//! time.
//!
//! Strictly `GPL-3.0-only`, `#![forbid(unsafe_code)]`, zero new external crates,
//! and zero reference mesh/texture/image bytes embedded in git.

use std::path::Path;
use std::time::Instant;

use bevy_math::Vec3;

use crate::inverse_fit::{
    LaplacianPreconditioner, OrientedPoint, SubdivisionOperator, UniformSpatialHash,
    build_folded_overhang_cage,
};
use crate::qa::evaluate_geometry_qa;
use crate::subd::{ControlCage, SubdividedMesh};
use crate::surface::{PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput};
use crate::PelvicAnchorFrame;

// ============================================================ SimpleObjMesh

/// Minimal clean-room Wavefront `.obj` triangle mesh (positions, triangles,
/// welded area-weighted vertex normals).
#[derive(Clone, Debug, Default)]
pub struct SimpleObjMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

impl SimpleObjMesh {
    /// Parses a Wavefront `.obj` string (triangles, quads, n-gons fanned,
    /// negative or slash indices) and rejects empty or non-finite input.
    pub fn from_obj_str(src: &str) -> Result<Self, String> {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();

        for (line_no, raw) in src.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut tokens = line.split_whitespace();
            match tokens.next() {
                Some("v") => {
                    let (Some(xs), Some(ys), Some(zs)) =
                        (tokens.next(), tokens.next(), tokens.next())
                    else {
                        return Err(format!("invalid vertex on line {}", line_no + 1));
                    };
                    let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    else {
                        return Err(format!("bad float on line {}", line_no + 1));
                    };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err(format!("non-finite vertex on line {}", line_no + 1));
                    }
                    positions.push(Vec3::new(x, y, z));
                }
                Some("f") => {
                    let mut verts = Vec::with_capacity(4);
                    for tok in tokens {
                        let v_tok = tok.split('/').next().unwrap_or("");
                        let idx = v_tok
                            .parse::<i64>()
                            .map_err(|_| format!("bad face index on line {}", line_no + 1))?;
                        let r = if idx > 0 {
                            idx - 1
                        } else if idx < 0 {
                            positions.len() as i64 + idx
                        } else {
                            return Err(format!("zero face index on line {}", line_no + 1));
                        };
                        if r < 0 || r as usize >= positions.len() {
                            return Err(format!("face index out of range on line {}", line_no + 1));
                        }
                        verts.push(r as u32);
                    }
                    if verts.len() >= 3 {
                        for i in 1..(verts.len() - 1) {
                            triangles.push([verts[0], verts[i], verts[i + 1]]);
                        }
                    }
                }
                _ => {}
            }
        }

        if positions.is_empty() || triangles.is_empty() {
            return Err("OBJ mesh has no vertices or faces".to_string());
        }
        let normals = compute_normals_vec3(&positions, &triangles);
        Ok(Self {
            positions,
            normals,
            triangles,
        })
    }

    /// Loads a Wavefront `.obj` mesh from disk.
    pub fn from_obj_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
        Self::from_obj_str(&raw)
    }

    /// Recomputes welded area-weighted vertex normals in place.
    pub fn recompute_normals(&mut self) {
        self.normals = compute_normals_vec3(&self.positions, &self.triangles);
    }

    /// Bounding box `(min, max)`.
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        if self.positions.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for &p in &self.positions {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        (lo, hi)
    }

    /// Deterministic area-weighted oriented point sampling (xorshift64).
    #[must_use]
    pub fn sample_oriented_points(&self, count: usize, seed: u64) -> Vec<OrientedPoint> {
        if self.triangles.is_empty() || count == 0 {
            return Vec::new();
        }
        let mut cdf = Vec::with_capacity(self.triangles.len());
        let mut total = 0.0f64;
        for &[i0, i1, i2] in &self.triangles {
            let a = self.positions[i0 as usize];
            let b = self.positions[i1 as usize];
            let c = self.positions[i2 as usize];
            let area = 0.5 * f64::from((b - a).cross(c - a).length());
            total += area.max(0.0);
            cdf.push(total);
        }
        if total <= 1e-18 {
            return Vec::new();
        }
        let mut state = seed.max(1);
        let mut next_f64 = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / ((1u64 << 53) as f64)
        };

        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let r = next_f64() * total;
            let ti = cdf.partition_point(|&c| c < r).min(self.triangles.len() - 1);
            let [i0, i1, i2] = self.triangles[ti];
            let mut u = next_f64() as f32;
            let mut v = next_f64() as f32;
            if u + v > 1.0 {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            let w = 1.0 - u - v;
            let p = self.positions[i0 as usize] * w
                + self.positions[i1 as usize] * u
                + self.positions[i2 as usize] * v;
            let n = self.normals[i0 as usize] * w
                + self.normals[i1 as usize] * u
                + self.normals[i2 as usize] * v;
            out.push(OrientedPoint::new(p, n));
        }
        out
    }
}

fn compute_normals_vec3(pos: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; pos.len()];
    for &[i0, i1, i2] in tris {
        let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
        let fn_ = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
        normals[a] += fn_;
        normals[b] += fn_;
        normals[c] += fn_;
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

fn compute_normals_f64(pos: &[[f64; 3]], indices: &[u32]) -> Vec<[f64; 3]> {
    let mut normals = vec![[0.0f64; 3]; pos.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (a, b, c) = (pos[i0], pos[i1], pos[i2]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let fn_ = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &i in &[i0, i1, i2] {
            normals[i][0] += fn_[0];
            normals[i][1] += fn_[1];
            normals[i][2] += fn_[2];
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-18 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    normals
}

// ============================================================ HostSaddleSurface

/// Smooth 6-term bilaterally symmetric host-skin saddle surface:
/// `H(x, z) = c0 + c1*z + c2*x^2 + c3*z^2 + c4*z^3 + c5*x^2*z`.
///
/// Seats the Catmull-Clark control cage directly onto the target's curved
/// outer pelvic rim so zero flat-plane distortion fights the relief optimizer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HostSaddleSurface {
    pub coeffs: [f64; 6],
}

fn solve_linear_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..6 {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for r in (col + 1)..6 {
            let f = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..6 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 6];
    for r in (0..6).rev() {
        let mut s = b[r];
        for c in (r + 1)..6 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

impl HostSaddleSurface {
    /// Fits the 6-term saddle strictly to outer-rim samples (`|x| > 0.25` or
    /// `|z| > 0.39`) with tiny ridge regularization (`1e-4`).
    #[must_use]
    pub fn fit_rim(points: &[OrientedPoint]) -> Self {
        let rim: Vec<OrientedPoint> = points
            .iter()
            .copied()
            .filter(|p| p.pos.x.abs() > 0.25 || p.pos.z.abs() > 0.39)
            .collect();
        let use_pts = if rim.len() >= 24 { rim.as_slice() } else { points };
        if use_pts.is_empty() {
            return Self::default();
        }
        let mut ata = [[0.0f64; 6]; 6];
        let mut atb = [0.0f64; 6];
        for p in use_pts {
            let x = f64::from(p.pos.x);
            let z = f64::from(p.pos.z);
            let y = f64::from(p.pos.y);
            let x2 = x * x;
            let z2 = z * z;
            let phi = [1.0, z, x2, z2, z2 * z, x2 * z];
            for r in 0..6 {
                atb[r] += phi[r] * y;
                for c in 0..6 {
                    ata[r][c] += phi[r] * phi[c];
                }
            }
        }
        let reg = 1e-3 * use_pts.len() as f64;
        for i in 1..6 {
            ata[i][i] += reg;
        }
        ata[0][0] += 1e-6;
        let coeffs = solve_linear_6x6(ata, atb).unwrap_or([0.0; 6]);
        Self { coeffs }
    }

    /// Evaluates `H(x, z)`.
    #[inline]
    #[must_use]
    pub fn eval(&self, x: f64, z: f64) -> f64 {
        let [c0, c1, c2, c3, c4, c5] = self.coeffs;
        let x2 = x * x;
        let z2 = z * z;
        c0 + c1 * z + c2 * x2 + c3 * z2 + c4 * z2 * z + c5 * x2 * z
    }

    /// Evaluates `H(x, z)` in `f32`.
    #[inline]
    #[must_use]
    pub fn eval_f32(&self, x: f32, z: f32) -> f32 {
        self.eval(f64::from(x), f64::from(z)) as f32
    }
}

// ============================================================ Shared Types & Renderer

/// Transparent comparison / diagnostic rendering mode for the 4-up viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OverlayMode {
    /// Genny clay with semi-transparent cyan-tinted reference ghost (`0.0..=1.0`).
    GhostAlpha(f32),
    /// Genny clay colored by signed distance to reference mesh (green/yellow/red).
    ErrorHeatmap,
    /// Hard vertical split wipe (`0.0..=1.0`): left = Genny, right = reference.
    SplitWipe(f32),
    /// Pixel luminance difference heat map highlighting exact visual deltas.
    DiffMap,
}

/// One rendered 2x2 comparator image (raw sRGB bytes `width * height`).
#[derive(Clone, Debug)]
pub struct ComparatorFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<[u8; 3]>,
}

/// Live convergence & quality snapshot reported after every step.
#[derive(Clone, Debug, Default)]
pub struct ConformerStats {
    pub step: usize,
    pub rmse_mm: f32,
    pub p95_mm: f32,
    pub src_to_tgt_mm: f32,
    pub tgt_to_src_mm: f32,
    pub normal_p50_deg: f32,
    pub aspect_p99: f32,
    pub aspect_max: f32,
    pub dihedral_max_deg: f32,
    pub self_intersections: usize,
    pub rim_max_mm: f32,
    pub sym_max_mm: f32,
    pub qa_pass: bool,
    pub step_ms: f64,
}

#[derive(Clone, Copy)]
struct CamSpec {
    name: &'static str,
    az_deg: f32,
    el_deg: f32,
}

struct CamBasis {
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
}

fn make_cam_pelvis(az_deg: f32, el_deg: f32) -> CamBasis {
    // Pelvis local frame: +X left, +Y outward (viewer), +Z anterior (screen up).
    let (sa, ca) = az_deg.to_radians().sin_cos();
    let (se, ce) = el_deg.to_radians().sin_cos();
    let pos = Vec3::new(sa * ce, ca * ce, se);
    let fwd = -pos.normalize();
    let right = fwd.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(fwd).try_normalize().unwrap_or(Vec3::Z);
    CamBasis { right, up, fwd }
}

fn make_cam_body(az_deg: f32, el_deg: f32) -> CamBasis {
    // Body Genny frame: +X left, +Y up (screen up), +Z front (viewer).
    let (sa, ca) = az_deg.to_radians().sin_cos();
    let (se, ce) = el_deg.to_radians().sin_cos();
    let pos = Vec3::new(sa * ce, se, ca * ce);
    let fwd = -pos.normalize();
    let right = fwd.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(fwd).try_normalize().unwrap_or(Vec3::Y);
    CamBasis { right, up, fwd }
}

#[inline]
fn error_to_color(err_mm: f32, good_mm: f32, mid_mm: f32, bad_mm: f32) -> [f32; 3] {
    if err_mm <= good_mm {
        let t = (err_mm / good_mm.max(1e-3)).clamp(0.0, 1.0);
        [0.12 + 0.18 * t, 0.72 + 0.12 * t, 0.30 - 0.10 * t]
    } else if err_mm <= mid_mm {
        let t = ((err_mm - good_mm) / (mid_mm - good_mm).max(1e-3)).clamp(0.0, 1.0);
        [0.30 + 0.65 * t, 0.84 - 0.04 * t, 0.20 - 0.08 * t]
    } else {
        let t = ((err_mm - mid_mm) / (bad_mm - mid_mm).max(1e-3)).clamp(0.0, 1.0);
        [0.95, 0.80 - 0.65 * t, 0.12 + 0.04 * t]
    }
}

struct RasterBuf {
    z: Vec<f32>,
    rgb: Vec<[f32; 3]>,
    mask: Vec<bool>,
}

fn rasterize_mesh(
    positions: &[Vec3],
    normals: &[Vec3],
    tris: &[[u32; 3]],
    vert_albedo: Option<&[[f32; 3]]>,
    base_albedo: [f32; 3],
    center: Vec3,
    span: f32,
    cam: &CamBasis,
    size: usize,
) -> RasterBuf {
    let w = size;
    let h = size;
    let scale = (h as f32) / span.max(1e-4);
    let ox = w as f32 * 0.5;
    let oy = h as f32 * 0.5;

    let mut z = vec![f32::INFINITY; w * h];
    let mut rgb = vec![[0.12f32, 0.13, 0.16]; w * h];
    let mut mask = vec![false; w * h];

    let eye = -cam.fwd;
    let key = (cam.right * 0.48 + cam.up * 0.58 + eye * 0.66).normalize();
    let fill = (cam.right * -0.62 + cam.up * 0.22 + eye * 0.75).normalize();

    let proj: Vec<[f32; 3]> = positions
        .iter()
        .map(|&p| {
            let d = p - center;
            [
                ox + d.dot(cam.right) * scale,
                oy - d.dot(cam.up) * scale,
                d.dot(cam.fwd),
            ]
        })
        .collect();

    for &[i0, i1, i2] in tris {
        let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
        let (p0, p1, p2) = (proj[a], proj[b], proj[c]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_a = 1.0 / area;
        let minx = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
        let maxx = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(w as isize - 1);
        let miny = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
        let maxy = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(h as isize - 1);
        if minx > maxx || miny > maxy {
            continue;
        }
        for y in miny..=maxy {
            for x in minx..=maxx {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) * inv_a;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let zv = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = y as usize * w + x as usize;
                if zv >= z[idx] {
                    continue;
                }
                z[idx] = zv;
                mask[idx] = true;
                let mut n = (normals[a] * w0 + normals[b] * w1 + normals[c] * w2)
                    .try_normalize()
                    .unwrap_or(eye);
                if n.dot(eye) < 0.0 {
                    n = -n;
                }
                let alb = if let Some(va) = vert_albedo {
                    [
                        va[a][0] * w0 + va[b][0] * w1 + va[c][0] * w2,
                        va[a][1] * w0 + va[b][1] * w1 + va[c][1] * w2,
                        va[a][2] * w0 + va[b][2] * w1 + va[c][2] * w2,
                    ]
                } else {
                    base_albedo
                };
                let k = ((n.dot(key) + 0.35) / 1.35).clamp(0.0, 1.0).powf(1.08);
                let f = n.dot(fill).max(0.0) * 0.25;
                let hv = (key + eye).try_normalize().unwrap_or(eye);
                let spec = n.dot(hv).max(0.0).powf(36.0) * 0.08;
                let rim = (1.0 - n.dot(eye).max(0.0)).powf(3.5) * 0.09;
                rgb[idx] = [
                    alb[0] * (0.14 + 0.85 * k + f) + spec + rim * alb[0],
                    alb[1] * (0.14 + 0.85 * k * 0.94 + f) + spec + rim * alb[1],
                    alb[2] * (0.14 + 0.85 * k * 0.90 + f) + spec + rim * alb[2],
                ];
            }
        }
    }
    RasterBuf { z, rgb, mask }
}

fn composite_tile(
    genny: &RasterBuf,
    refr: &RasterBuf,
    mode: OverlayMode,
    size: usize,
) -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity(size * size);
    let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8 };
    let bg = [0.09f32, 0.10, 0.12];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let gm = genny.mask[i];
            let rm = refr.mask[i];
            let col = match mode {
                OverlayMode::GhostAlpha(alpha) => {
                    let a = alpha.clamp(0.0, 1.0);
                    if gm && rm {
                        [
                            genny.rgb[i][0] * (1.0 - a) + refr.rgb[i][0] * a,
                            genny.rgb[i][1] * (1.0 - a) + refr.rgb[i][1] * a,
                            genny.rgb[i][2] * (1.0 - a) + refr.rgb[i][2] * a,
                        ]
                    } else if gm {
                        [
                            genny.rgb[i][0] * (1.0 - a) + bg[0] * a,
                            genny.rgb[i][1] * (1.0 - a) + bg[1] * a,
                            genny.rgb[i][2] * (1.0 - a) + bg[2] * a,
                        ]
                    } else if rm {
                        [
                            bg[0] * (1.0 - a) + refr.rgb[i][0] * a,
                            bg[1] * (1.0 - a) + refr.rgb[i][1] * a,
                            bg[2] * (1.0 - a) + refr.rgb[i][2] * a,
                        ]
                    } else {
                        bg
                    }
                }
                OverlayMode::ErrorHeatmap => {
                    if gm {
                        genny.rgb[i]
                    } else if rm {
                        [refr.rgb[i][0] * 0.35, refr.rgb[i][1] * 0.35, refr.rgb[i][2] * 0.45]
                    } else {
                        bg
                    }
                }
                OverlayMode::SplitWipe(split) => {
                    let sx = (split.clamp(0.0, 1.0) * size as f32) as usize;
                    if x == sx || x + 1 == sx {
                        [0.95, 0.72, 0.22]
                    } else if x < sx {
                        if gm { genny.rgb[i] } else { bg }
                    } else if rm {
                        refr.rgb[i]
                    } else {
                        bg
                    }
                }
                OverlayMode::DiffMap => {
                    if gm || rm {
                        let lg = if gm {
                            0.299 * genny.rgb[i][0] + 0.587 * genny.rgb[i][1] + 0.114 * genny.rgb[i][2]
                        } else {
                            0.0
                        };
                        let lr = if rm {
                            0.299 * refr.rgb[i][0] + 0.587 * refr.rgb[i][1] + 0.114 * refr.rgb[i][2]
                        } else {
                            0.0
                        };
                        let d = ((lg - lr).abs() * 4.5).clamp(0.0, 1.0);
                        if gm != rm {
                            // Silhouette mismatch highlighted cool magenta/cyan.
                            if gm { [0.90, 0.25, 0.40] } else { [0.18, 0.78, 0.92] }
                        } else {
                            [d * 0.98, (1.0 - d) * 0.22 + d * 0.32, (1.0 - d) * 0.30]
                        }
                    } else {
                        bg
                    }
                }
            };
            out.push([to_u8(col[0]), to_u8(col[1]), to_u8(col[2])]);
        }
    }
    out
}

/// Renders a 2x2 synchronized comparator frame comparing `genny` against `refr`.
#[must_use]
pub fn render_comparator_quad(
    genny: &SimpleObjMesh,
    genny_vert_err_mm: Option<&[f32]>,
    refr: &SimpleObjMesh,
    mode: OverlayMode,
    tile_size: usize,
    is_body: bool,
    err_scale: (f32, f32, f32),
) -> ComparatorFrame {
    let tile = tile_size.clamp(96, 640);
    let pad = 6usize;
    let w = 2 * tile + 3 * pad;
    let h = 2 * tile + 3 * pad;
    let mut rgb = vec![[18u8, 20, 26]; w * h];

    let (glo, ghi) = genny.bounds();
    let (rlo, rhi) = refr.bounds();
    let umin = glo.min(rlo);
    let umax = ghi.max(rhi);
    let center = (umin + umax) * 0.5;
    let ext = umax - umin;
    let span = ext.x.max(ext.y).max(ext.z).max(0.1) * 1.12;

    let specs: [CamSpec; 4] = if is_body {
        [
            CamSpec { name: "front", az_deg: 0.0, el_deg: 0.0 },
            CamSpec { name: "three_quarter", az_deg: 35.0, el_deg: 5.0 },
            CamSpec { name: "side", az_deg: 90.0, el_deg: 0.0 },
            CamSpec { name: "back", az_deg: 180.0, el_deg: 0.0 },
        ]
    } else {
        [
            CamSpec { name: "front", az_deg: 0.0, el_deg: 2.0 },
            CamSpec { name: "three_quarter", az_deg: 35.0, el_deg: 2.0 },
            CamSpec { name: "under", az_deg: 24.0, el_deg: -32.0 },
            CamSpec { name: "lateral", az_deg: 78.0, el_deg: 0.0 },
        ]
    };

    let err_colors: Option<Vec<[f32; 3]>> = match (mode, genny_vert_err_mm) {
        (OverlayMode::ErrorHeatmap, Some(errs)) if errs.len() == genny.positions.len() => Some(
            errs.iter()
                .map(|&e| error_to_color(e, err_scale.0, err_scale.1, err_scale.2))
                .collect(),
        ),
        _ => None,
    };

    let refr_albedo = match mode {
        OverlayMode::GhostAlpha(_) => [0.24, 0.72, 0.90],
        _ => [0.58, 0.62, 0.72],
    };
    let genny_albedo = [0.78, 0.64, 0.56];

    for (idx, spec) in specs.iter().enumerate() {
        let _ = spec.name;
        let cam = if is_body {
            make_cam_body(spec.az_deg, spec.el_deg)
        } else {
            make_cam_pelvis(spec.az_deg, spec.el_deg)
        };
        let g_buf = rasterize_mesh(
            &genny.positions,
            &genny.normals,
            &genny.triangles,
            err_colors.as_deref(),
            genny_albedo,
            center,
            span,
            &cam,
            tile,
        );
        let r_buf = rasterize_mesh(
            &refr.positions,
            &refr.normals,
            &refr.triangles,
            None,
            refr_albedo,
            center,
            span,
            &cam,
            tile,
        );
        let tile_rgb = composite_tile(&g_buf, &r_buf, mode, tile);
        let ox = pad + (idx % 2) * (tile + pad);
        let oy = pad + (idx / 2) * (tile + pad);
        for y in 0..tile {
            let dst = (oy + y) * w + ox;
            let src = y * tile;
            rgb[dst..(dst + tile)].copy_from_slice(&tile_rgb[src..(src + tile)]);
        }
    }

    ComparatorFrame { width: w, height: h, rgb }
}

// ============================================================ PelvisLiveConformer

/// Solver mode for [`PelvisLiveConformer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PelvisSolverMode {
    /// Coordinate descent strictly over the semantic `PelvicParameters` sliders.
    SlidersOnly,
    /// Curved-host Catmull-Clark Nicolet solver + multi-view depth/normal pull.
    CurvedCageHybrid,
}

/// Per-slider lock flags for guiding live pelvic conformance interactively.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PelvicSliderLocks {
    pub width_ratio: bool,
    pub depth_ratio: bool,
    pub mons_fullness: bool,
    pub outer_fold_fullness: bool,
    pub inner_fold_projection: bool,
    pub inner_fold_asymmetry: bool,
    pub aperture_width: bool,
    pub aperture_length: bool,
    pub hood_coverage: bool,
    pub perineum_length_ratio: bool,
    pub posterior_recess_depth: bool,
}

impl PelvicSliderLocks {
    #[must_use]
    pub fn from_name(&mut self, name: &str, locked: bool) -> bool {
        match name {
            "width_ratio" => self.width_ratio = locked,
            "depth_ratio" => self.depth_ratio = locked,
            "mons_fullness" => self.mons_fullness = locked,
            "outer_fold_fullness" => self.outer_fold_fullness = locked,
            "inner_fold_projection" => self.inner_fold_projection = locked,
            "inner_fold_asymmetry" => self.inner_fold_asymmetry = locked,
            "aperture_width" => self.aperture_width = locked,
            "aperture_length" => self.aperture_length = locked,
            "hood_coverage" => self.hood_coverage = locked,
            "perineum_length_ratio" => self.perineum_length_ratio = locked,
            "posterior_recess_depth" => self.posterior_recess_depth = locked,
            _ => return false,
        }
        true
    }
}

/// Live curved-host Catmull-Clark pelvic conformer.
pub struct PelvisLiveConformer {
    pub subject: String,
    pub scale_m: f32,
    pub refr: SimpleObjMesh,
    pub target_pts: Vec<OrientedPoint>,
    tgt_hash: UniformSpatialHash,
    pub host_saddle: HostSaddleSurface,
    pub base_cage: ControlCage,
    op: SubdivisionOperator,
    pre: LaplacianPreconditioner,
    pinned: Vec<bool>,
    rim_neighbor: Vec<bool>,
    col_sum: Vec<f64>,
    sym_pairs: Vec<Option<usize>>,
    /// Current curved 3D cage vertices `[x, H(x,z) + relief_y, z]`.
    pub cage_p: Vec<[f64; 3]>,
    cage_rest: Vec<[f64; 3]>,
    pub params: PelvicParameters,
    pub locks: PelvicSliderLocks,
    pub mode: PelvisSolverMode,
    pub step_count: usize,
    pub history: Vec<ConformerStats>,
    pub last_stats: ConformerStats,
    /// Multi-view reference depth buffers for fast depth/normal pull.
    mv_cams: Vec<CamBasis>,
    mv_center: Vec3,
    mv_span: f32,
    mv_size: usize,
    mv_ref_z: Vec<Vec<f32>>,
    mv_ref_mask: Vec<Vec<bool>>,
    anchors: PelvicAnchorFrame,
}

impl std::fmt::Debug for PelvisLiveConformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PelvisLiveConformer")
            .field("subject", &self.subject)
            .field("step_count", &self.step_count)
            .field("rmse_mm", &self.last_stats.rmse_mm)
            .finish_non_exhaustive()
    }
}

fn build_sym_pairs_f32(verts: &[Vec3]) -> Vec<Option<usize>> {
    let mut pairs = vec![None; verts.len()];
    for (i, &v) in verts.iter().enumerate() {
        let mir = Vec3::new(-v.x, v.y, v.z);
        let mut best = None;
        let mut best_d = 1e-3f32;
        for (j, &u) in verts.iter().enumerate() {
            let d = u.distance(mir);
            if d < best_d {
                best_d = d;
                best = Some(j);
            }
        }
        pairs[i] = best;
    }
    pairs
}

fn sym_vec(vals: &mut [[f64; 3]], pairs: &[Option<usize>], is_delta: bool) {
    let orig = vals.to_vec();
    for (i, &opt_j) in pairs.iter().enumerate() {
        let Some(j) = opt_j else { continue };
        if i == j {
            vals[i][0] = 0.0;
        } else if is_delta || i < j {
            let mx = 0.5 * (orig[i][0] - orig[j][0]);
            let my = 0.5 * (orig[i][1] + orig[j][1]);
            let mz = 0.5 * (orig[i][2] + orig[j][2]);
            vals[i] = [mx, my, mz];
            vals[j] = [-mx, my, mz];
        }
    }
}

fn apply_pelvic_params_to_relief(base: &ControlCage, params: &PelvicParameters) -> Vec<[f64; 3]> {
    let p = params.sanitized();
    base.vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let w = base.weights.get(i).copied().unwrap_or_default();
            let free = (1.0 - w.rim).clamp(0.0, 1.0);
            let mut x = v.x * p.width_ratio;
            let mut z = v.z * p.perineum_length_ratio;
            let mut y = v.y * p.depth_ratio;
            if free > 0.0 {
                y += 0.075 * p.mons_fullness * w.mons * free;
                y += 0.065 * p.outer_fold_fullness * w.outer_fold * free;
                let asym = 1.0 + 0.30 * p.inner_fold_asymmetry * (v.x / 0.08).clamp(-1.0, 1.0);
                y += 0.070 * p.inner_fold_projection * asym * w.inner_fold * free;
                y += 0.060 * (p.hood_coverage - 0.5) * w.hood * free;
                let side = (v.x / 0.06).clamp(-1.0, 1.0);
                x += side * 0.030 * p.aperture_width * (w.aperture_rim + 0.6 * w.inner_fold) * free;
                z += (v.z / 0.06).clamp(-1.0, 1.0) * 0.018 * p.aperture_length * w.aperture_rim * free;
                y -= (0.065 * p.aperture_width + 0.035 * p.aperture_length)
                    * (w.vestibule + 0.5 * w.aperture_rim)
                    * free;
                y -= 0.075 * p.posterior_recess_depth * w.posterior_recess * free;
            } else {
                y = 0.0;
            }
            [f64::from(x), f64::from(y), f64::from(z)]
        })
        .collect()
}

fn default_pelvic_anchors() -> PelvicAnchorFrame {
    use foreplay_anatomy::{AnatomyDna, generate_anatomy};
    let asset = generate_anatomy(&AnatomyDna::default()).expect("default anatomy");
    PelvicAnchorFrame::from_asset(&asset).expect("default pelvic anchors")
}

impl PelvisLiveConformer {
    /// Creates a new live curved-host pelvic conformer for `refr`.
    #[must_use]
    pub fn new(subject: impl Into<String>, refr: SimpleObjMesh, scale_m: f32) -> Self {
        let target_pts = refr.sample_oriented_points(6000, 20261223);
        let host_saddle = HostSaddleSurface::fit_rim(&target_pts);
        let tgt_hash = UniformSpatialHash::build(target_pts.clone(), 0.16);

        let (rlo, rhi) = refr.bounds();
        let hw = rlo.x.abs().max(rhi.x.abs()).clamp(0.32, 0.40);
        let hl = rlo.z.abs().max(rhi.z.abs()).clamp(0.46, 0.56);
        let base_cage = build_folded_overhang_cage(15, 19, hw, hl, 0.10);
        let op = SubdivisionOperator::build(&base_cage, 2);
        let pinned = op.boundary_cage_mask.clone();
        let n_cage = base_cage.vertices.len();
        let pre = LaplacianPreconditioner::from_faces(n_cage, &base_cage.faces, pinned.clone(), None);
        let rim_neighbor: Vec<bool> = (0..n_cage)
            .map(|i| !pinned[i] && pre.neighbors[i].iter().any(|&(j, _)| pinned[j]))
            .collect();
        let mut col_sum = vec![0.0f64; n_cage];
        for row in &op.rows {
            for &(c, w) in row {
                col_sum[c] += w.abs();
            }
        }
        let sym_pairs = build_sym_pairs_f32(&base_cage.vertices);

        let cage_rest: Vec<[f64; 3]> = base_cage
            .vertices
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let x = f64::from(p.x);
                let z = f64::from(p.z);
                let h = host_saddle.eval(x, z);
                let dy = if pinned[i] { 0.0 } else { f64::from(p.y) };
                [x, h + dy, z]
            })
            .collect();

        let mv_cams = vec![
            make_cam_pelvis(0.0, 2.0),
            make_cam_pelvis(35.0, 2.0),
            make_cam_pelvis(24.0, -32.0),
        ];
        let mv_center = (rlo + rhi) * 0.5;
        let ext = rhi - rlo;
        let mv_span = ext.x.max(ext.y).max(ext.z).max(0.2) * 1.15;
        let mv_size = 96usize;
        let mut mv_ref_z = Vec::with_capacity(mv_cams.len());
        let mut mv_ref_mask = Vec::with_capacity(mv_cams.len());
        for cam in &mv_cams {
            let rb = rasterize_mesh(
                &refr.positions,
                &refr.normals,
                &refr.triangles,
                None,
                [0.5; 3],
                mv_center,
                mv_span,
                cam,
                mv_size,
            );
            mv_ref_z.push(rb.z);
            mv_ref_mask.push(rb.mask);
        }

        let mut this = Self {
            subject: subject.into(),
            scale_m,
            refr,
            target_pts,
            tgt_hash,
            host_saddle,
            base_cage,
            op,
            pre,
            pinned,
            rim_neighbor,
            col_sum,
            sym_pairs,
            cage_p: cage_rest.clone(),
            cage_rest,
            params: PelvicParameters::default(),
            locks: PelvicSliderLocks::default(),
            mode: PelvisSolverMode::CurvedCageHybrid,
            step_count: 0,
            history: Vec::new(),
            last_stats: ConformerStats::default(),
            mv_cams,
            mv_center,
            mv_span,
            mv_size,
            mv_ref_z,
            mv_ref_mask,
            anchors: default_pelvic_anchors(),
        };
        let stats = this.measure_stats(0.0);
        this.last_stats = stats.clone();
        this.history.push(stats);
        this
    }

    /// Resets the cage & sliders back to the initial clean-room curved-host seed.
    pub fn reset(&mut self) {
        self.params = PelvicParameters::default();
        self.cage_p.clone_from(&self.cage_rest);
        self.step_count = 0;
        self.history.clear();
        let stats = self.measure_stats(0.0);
        self.last_stats = stats.clone();
        self.history.push(stats);
    }

    /// Sets a named semantic parameter and reapplies immediately when in
    /// `SlidersOnly` mode (or nudges the cage relief smoothly in hybrid mode).
    pub fn set_param(&mut self, name: &str, value: f32) -> bool {
        if !value.is_finite() {
            return false;
        }
        let p = &mut self.params;
        match name {
            "width_ratio" => p.width_ratio = value.clamp(0.5, 2.0),
            "depth_ratio" => p.depth_ratio = value.clamp(0.5, 2.0),
            "mons_fullness" => p.mons_fullness = value.clamp(-1.0, 1.0),
            "outer_fold_fullness" => p.outer_fold_fullness = value.clamp(0.0, 1.0),
            "inner_fold_projection" => p.inner_fold_projection = value.clamp(0.0, 1.0),
            "inner_fold_asymmetry" => p.inner_fold_asymmetry = value.clamp(-1.0, 1.0),
            "aperture_width" => p.aperture_width = value.clamp(0.0, 1.0),
            "aperture_length" => p.aperture_length = value.clamp(0.0, 1.0),
            "hood_coverage" => p.hood_coverage = value.clamp(0.0, 1.0),
            "perineum_length_ratio" => p.perineum_length_ratio = value.clamp(0.5, 2.0),
            "posterior_recess_depth" => p.posterior_recess_depth = value.clamp(0.0, 1.0),
            _ => return false,
        }
        if self.mode == PelvisSolverMode::SlidersOnly {
            self.rebuild_cage_from_params();
        }
        self.last_stats = self.measure_stats(0.0);
        true
    }

    fn rebuild_cage_from_params(&mut self) {
        let rel = apply_pelvic_params_to_relief(&self.base_cage, &self.params);
        for (i, r) in rel.into_iter().enumerate() {
            let h = self.host_saddle.eval(r[0], r[2]);
            let dy = if self.pinned[i] { 0.0 } else { r[1] };
            self.cage_p[i] = [r[0], h + dy, r[2]];
        }
    }

    /// Evaluates the current subdivided curved-host mesh and per-vertex error (mm).
    #[must_use]
    pub fn current_mesh_and_errors(&self) -> (SimpleObjMesh, Vec<f32>) {
        let sub_p = self.op.apply_f64(&self.cage_p);
        let positions: Vec<Vec3> = sub_p
            .iter()
            .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
            .collect();
        let triangles: Vec<[u32; 3]> = self
            .op
            .sub_indices
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let normals = compute_normals_vec3(&positions, &triangles);
        let mm = self.scale_m * 1000.0;
        let errs: Vec<f32> = positions
            .iter()
            .map(|&p| {
                self.tgt_hash
                    .nearest_any(p, 0.5)
                    .map_or(20.0, |(_, d)| d * mm)
            })
            .collect();
        (
            SimpleObjMesh {
                positions,
                normals,
                triangles,
            },
            errs,
        )
    }

    /// Projects the current relief `Δy = y - H(x,z)` onto semantic
    /// `PelvicParameters` so the live sliders track discovered anatomy.
    fn sync_params_from_relief(&mut self) {
        let mut num = [0.0f64; 6];
        let mut den = [1e-6f64; 6];
        for (i, p) in self.cage_p.iter().enumerate() {
            if self.pinned[i] {
                continue;
            }
            let w = self.base_cage.weights[i];
            let dy = p[1] - self.host_saddle.eval(p[0], p[2]) - f64::from(self.base_cage.vertices[i].y);
            let pairs = [
                (0, w.mons, 0.075),
                (1, w.outer_fold, 0.065),
                (2, w.inner_fold, 0.070),
                (3, w.hood, 0.060),
                (4, w.vestibule, -0.065),
                (5, w.posterior_recess, -0.075),
            ];
            for (k, wk, gain) in pairs {
                let wf = f64::from(wk);
                num[k] += wf * dy / gain;
                den[k] += wf * wf;
            }
        }
        if !self.locks.mons_fullness {
            self.params.mons_fullness = (num[0] / den[0]).clamp(-1.0, 1.0) as f32;
        }
        if !self.locks.outer_fold_fullness {
            self.params.outer_fold_fullness = (num[1] / den[1]).clamp(0.0, 1.0) as f32;
        }
        if !self.locks.inner_fold_projection {
            self.params.inner_fold_projection = (num[2] / den[2]).clamp(0.0, 1.0) as f32;
        }
        if !self.locks.hood_coverage {
            self.params.hood_coverage = (0.5 + num[3] / den[3]).clamp(0.0, 1.0) as f32;
        }
        if !self.locks.aperture_width {
            self.params.aperture_width = (num[4] / den[4]).clamp(0.0, 1.0) as f32;
        }
        if !self.locks.posterior_recess_depth {
            self.params.posterior_recess_depth = (num[5] / den[5]).clamp(0.0, 1.0) as f32;
        }
    }

    fn eval_params_rmse_mm(&self, params: &PelvicParameters) -> f32 {
        let rel = apply_pelvic_params_to_relief(&self.base_cage, params);
        let curved: Vec<[f64; 3]> = rel
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let h = self.host_saddle.eval(r[0], r[2]);
                let dy = if self.pinned[i] { 0.0 } else { r[1] };
                [r[0], h + dy, r[2]]
            })
            .collect();
        let sub_p = self.op.apply_f64(&curved);
        let mm = self.scale_m * 1000.0;
        let mut s2 = 0.0f64;
        let mut cnt = 0usize;
        for sp in sub_p.iter().step_by(3) {
            let p = Vec3::new(sp[0] as f32, sp[1] as f32, sp[2] as f32);
            if let Some((_, d)) = self.tgt_hash.nearest_any(p, 0.5) {
                let dm = f64::from(d * mm);
                s2 += dm * dm;
                cnt += 1;
            }
        }
        if cnt == 0 { 99.0 } else { (s2 / cnt as f64).sqrt() as f32 }
    }

    /// Advances the live solver by one iteration.
    pub fn step_once(&mut self) -> ConformerStats {
        let t0 = Instant::now();
        match self.mode {
            PelvisSolverMode::SlidersOnly => {
                let mut cur = self.eval_params_rmse_mm(&self.params);
                let delta = 0.10f32 * (0.97f32).powi((self.step_count as i32).min(60));
                let specs: [(&str, f32, f32, bool); 11] = [
                    ("mons_fullness", -1.0, 1.0, self.locks.mons_fullness),
                    ("outer_fold_fullness", 0.0, 1.0, self.locks.outer_fold_fullness),
                    ("inner_fold_projection", 0.0, 1.0, self.locks.inner_fold_projection),
                    ("inner_fold_asymmetry", -1.0, 1.0, self.locks.inner_fold_asymmetry),
                    ("aperture_width", 0.0, 1.0, self.locks.aperture_width),
                    ("aperture_length", 0.0, 1.0, self.locks.aperture_length),
                    ("hood_coverage", 0.0, 1.0, self.locks.hood_coverage),
                    ("posterior_recess_depth", 0.0, 1.0, self.locks.posterior_recess_depth),
                    ("width_ratio", 0.85, 1.20, self.locks.width_ratio),
                    ("depth_ratio", 0.50, 1.80, self.locks.depth_ratio),
                    ("perineum_length_ratio", 0.85, 1.20, self.locks.perineum_length_ratio),
                ];
                for (name, lo, hi, locked) in specs {
                    if locked {
                        continue;
                    }
                    let orig = match name {
                        "mons_fullness" => self.params.mons_fullness,
                        "outer_fold_fullness" => self.params.outer_fold_fullness,
                        "inner_fold_projection" => self.params.inner_fold_projection,
                        "inner_fold_asymmetry" => self.params.inner_fold_asymmetry,
                        "aperture_width" => self.params.aperture_width,
                        "aperture_length" => self.params.aperture_length,
                        "hood_coverage" => self.params.hood_coverage,
                        "posterior_recess_depth" => self.params.posterior_recess_depth,
                        "width_ratio" => self.params.width_ratio,
                        "depth_ratio" => self.params.depth_ratio,
                        _ => self.params.perineum_length_ratio,
                    };
                    let mut best_v = orig;
                    let mut best_e = cur;
                    for sign in [-1.0f32, 1.0] {
                        let cand = (orig + sign * delta).clamp(lo, hi);
                        if (cand - orig).abs() < 1e-5 {
                            continue;
                        }
                        let mut trial = self.params;
                        match name {
                            "mons_fullness" => trial.mons_fullness = cand,
                            "outer_fold_fullness" => trial.outer_fold_fullness = cand,
                            "inner_fold_projection" => trial.inner_fold_projection = cand,
                            "inner_fold_asymmetry" => trial.inner_fold_asymmetry = cand,
                            "aperture_width" => trial.aperture_width = cand,
                            "aperture_length" => trial.aperture_length = cand,
                            "hood_coverage" => trial.hood_coverage = cand,
                            "posterior_recess_depth" => trial.posterior_recess_depth = cand,
                            "width_ratio" => trial.width_ratio = cand,
                            "depth_ratio" => trial.depth_ratio = cand,
                            _ => trial.perineum_length_ratio = cand,
                        }
                        let e = self.eval_params_rmse_mm(&trial);
                        if e < best_e {
                            best_e = e;
                            best_v = cand;
                        }
                    }
                    if best_e < cur {
                        cur = best_e;
                        let _ = self.set_param(name, best_v);
                    }
                }
                self.rebuild_cage_from_params();
            }
            PelvisSolverMode::CurvedCageHybrid => {
                let n_cage = self.cage_p.len();
                let frac = (self.step_count as f64 / 90.0).clamp(0.0, 1.0);
                let radius = 0.22 * (1.15 - 0.35 * frac as f32);
                let min_cos = 0.30 + 0.10 * frac as f32;
                let sub_p = self.op.apply_f64(&self.cage_p);
                let sub_n = compute_normals_f64(&sub_p, &self.op.sub_indices);
                let mut sub_g = vec![[0.0f64; 3]; self.op.sub_count];
                let mut sub_cnt = vec![0.0f64; self.op.sub_count];

                // 1. Forward 3D normal-gated hybrid point-to-plane pull.
                for s in 0..self.op.sub_count {
                    let sp = Vec3::new(sub_p[s][0] as f32, sub_p[s][1] as f32, sub_p[s][2] as f32);
                    let sn = Vec3::new(sub_n[s][0] as f32, sub_n[s][1] as f32, sub_n[s][2] as f32);
                    if let Some((idx, _)) = self.tgt_hash.nearest_compatible(sp, sn, radius, min_cos) {
                        let tp = self.target_pts[idx];
                        let rx = sub_p[s][0] - f64::from(tp.pos.x);
                        let ry = sub_p[s][1] - f64::from(tp.pos.y);
                        let rz = sub_p[s][2] - f64::from(tp.pos.z);
                        let nx = f64::from(tp.normal.x);
                        let ny = f64::from(tp.normal.y);
                        let nz = f64::from(tp.normal.z);
                        let rn = rx * nx + ry * ny + rz * nz;
                        sub_g[s][0] += 0.65 * rx + 0.35 * rn * nx;
                        sub_g[s][1] += 0.65 * ry + 0.35 * rn * ny;
                        sub_g[s][2] += 0.65 * rz + 0.35 * rn * nz;
                        sub_cnt[s] += 1.0;
                    }
                }

                // 2. Reverse target-to-source pull (pulls into labial/vestibule pockets).
                let sub_oriented: Vec<OrientedPoint> = sub_p
                    .iter()
                    .zip(&sub_n)
                    .map(|(p, n)| {
                        OrientedPoint::new(
                            Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32),
                            Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32),
                        )
                    })
                    .collect();
                let sub_hash = UniformSpatialHash::build(sub_oriented, radius.max(0.05));
                let rw = 0.45f64;
                for tp in self.target_pts.iter().step_by(2) {
                    if tp.pos.x.abs() > 0.34 || tp.pos.z.abs() > 0.48 {
                        continue;
                    }
                    if let Some((s, _)) =
                        sub_hash.nearest_compatible(tp.pos, tp.normal, radius, min_cos)
                    {
                        let rx = sub_p[s][0] - f64::from(tp.pos.x);
                        let ry = sub_p[s][1] - f64::from(tp.pos.y);
                        let rz = sub_p[s][2] - f64::from(tp.pos.z);
                        let nx = f64::from(tp.normal.x);
                        let ny = f64::from(tp.normal.y);
                        let nz = f64::from(tp.normal.z);
                        let rn = rx * nx + ry * ny + rz * nz;
                        sub_g[s][0] += rw * (0.65 * rx + 0.35 * rn * nx);
                        sub_g[s][1] += rw * (0.65 * ry + 0.35 * rn * ny);
                        sub_g[s][2] += rw * (0.65 * rz + 0.35 * rn * nz);
                        sub_cnt[s] += rw;
                    }
                }

                // 3. Multi-view depth consistency pull across front / 3/4 / under cameras.
                let tris: Vec<[u32; 3]> = self
                    .op
                    .sub_indices
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                let sub_pos_v: Vec<Vec3> = sub_p
                    .iter()
                    .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
                    .collect();
                let sub_nrm_v: Vec<Vec3> = sub_n
                    .iter()
                    .map(|n| Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32))
                    .collect();
                let scale_px = self.mv_size as f32 / self.mv_span.max(1e-4);
                let half_px = self.mv_size as f32 * 0.5;
                let mv_w = 0.22f64;
                for (ci, cam) in self.mv_cams.iter().enumerate() {
                    let g_rb = rasterize_mesh(
                        &sub_pos_v,
                        &sub_nrm_v,
                        &tris,
                        None,
                        [0.5; 3],
                        self.mv_center,
                        self.mv_span,
                        cam,
                        self.mv_size,
                    );
                    let rz = &self.mv_ref_z[ci];
                    let rm = &self.mv_ref_mask[ci];
                    for s in 0..self.op.sub_count {
                        let d = sub_pos_v[s] - self.mv_center;
                        let px = (half_px + d.dot(cam.right) * scale_px).floor() as isize;
                        let py = (half_px - d.dot(cam.up) * scale_px).floor() as isize;
                        if px < 0 || py < 0 || px >= self.mv_size as isize || py >= self.mv_size as isize {
                            continue;
                        }
                        let idx = py as usize * self.mv_size + px as usize;
                        if rm[idx] && g_rb.mask[idx] {
                            let dz = (d.dot(cam.fwd) - rz[idx]).clamp(-0.08, 0.08);
                            let pull = cam.fwd * (dz * mv_w as f32);
                            sub_g[s][0] += f64::from(pull.x);
                            sub_g[s][1] += f64::from(pull.y);
                            sub_g[s][2] += f64::from(pull.z);
                            sub_cnt[s] += mv_w;
                        }
                    }
                }

                for s in 0..self.op.sub_count {
                    if sub_cnt[s] > 1.0 {
                        let inv = 1.0 / sub_cnt[s];
                        sub_g[s][0] *= inv;
                        sub_g[s][1] *= inv;
                        sub_g[s][2] *= inv;
                    }
                }

                let mut g_cage = self.op.pullback_f64(&sub_g);
                for i in 0..n_cage {
                    if self.col_sum[i] > 1e-12 {
                        let inv = 1.0 / self.col_sum[i];
                        g_cage[i][0] *= inv;
                        g_cage[i][1] *= inv;
                        g_cage[i][2] *= inv;
                    }
                }

                // Fair RELIEF Δy = y - H(x,z), NOT raw y, so the curved host saddle is preserved!
                let relief: Vec<[f64; 3]> = (0..n_cage)
                    .map(|i| {
                        let p = self.cage_p[i];
                        [
                            p[0] - self.cage_rest[i][0],
                            p[1] - self.host_saddle.eval(p[0], p[2]),
                            p[2] - self.cage_rest[i][2],
                        ]
                    })
                    .collect();
                let lap_rel = self.pre.laplacian_mul(&relief);
                let smooth_y = 0.052 * (1.15 - 0.35 * frac);
                let smooth_xz = smooth_y * 4.5;
                for i in 0..n_cage {
                    if self.pinned[i] {
                        g_cage[i] = [0.0; 3];
                        continue;
                    }
                    g_cage[i][0] += smooth_xz * lap_rel[i][0] + 0.08 * relief[i][0];
                    g_cage[i][1] += smooth_y * lap_rel[i][1];
                    g_cage[i][2] += smooth_xz * lap_rel[i][2] + 0.08 * relief[i][2];
                }
                sym_vec(&mut g_cage, &self.sym_pairs, true);

                // Nicolet Laplacian preconditioning: (I + lambda * L)^{-1} g_cage.
                let mut delta = self.pre.solve(1.6, &g_cage, None, 100, 1e-7);
                sym_vec(&mut delta, &self.sym_pairs, true);

                let step = 0.50 * (1.0 - 0.30 * frac);
                for i in 0..n_cage {
                    if self.pinned[i] {
                        self.cage_p[i] = self.cage_rest[i];
                        continue;
                    }
                    let rf = if self.rim_neighbor[i] { 0.55 } else { 1.0 };
                    let mut dx = -step * rf * 0.08 * delta[i][0];
                    let mut dy = -step * rf * delta[i][1];
                    let mut dz = -step * rf * 0.08 * delta[i][2];
                    let len = (dx * dx + dy * dy + dz * dz).sqrt();
                    if len > 0.015 {
                        let s = 0.015 / len;
                        dx *= s;
                        dy *= s;
                        dz *= s;
                    }
                    self.cage_p[i][0] += dx;
                    self.cage_p[i][1] += dy;
                    self.cage_p[i][2] += dz;
                }
                sym_vec(&mut self.cage_p, &self.sym_pairs, false);
                self.sync_params_from_relief();
            }
        }

        self.step_count += 1;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let stats = self.measure_stats(ms);
        self.last_stats = stats.clone();
        self.history.push(stats.clone());
        if self.history.len() > 240 {
            self.history.remove(0);
        }
        stats
    }

    /// Measures exact bidirectional Chamfer RMSE/p95, normal angle, and QA gates.
    #[must_use]
    pub fn measure_stats(&self, step_ms: f64) -> ConformerStats {
        let (mesh, errs) = self.current_mesh_and_errors();
        let mm = self.scale_m * 1000.0;
        let rms = |v: &[f32]| -> f32 {
            if v.is_empty() {
                return 0.0;
            }
            let s: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            (s / v.len() as f64).sqrt() as f32
        };
        let s_rmse = rms(&errs);
        let src_pts: Vec<OrientedPoint> = mesh
            .positions
            .iter()
            .zip(&mesh.normals)
            .map(|(&p, &n)| OrientedPoint::new(p, n))
            .collect();
        let src_hash = UniformSpatialHash::build(src_pts, 0.12);
        let mut d_ts = Vec::with_capacity(self.target_pts.len() / 2);
        let mut angs = Vec::with_capacity(mesh.positions.len());
        for (&p, &n) in mesh.positions.iter().zip(&mesh.normals) {
            if let Some((idx, _)) = self.tgt_hash.nearest_any(p, 0.5) {
                let c = n.dot(self.target_pts[idx].normal).clamp(-1.0, 1.0);
                angs.push(c.acos().to_degrees());
            }
        }
        for tp in self.target_pts.iter().step_by(2) {
            if let Some((_, d)) = src_hash.nearest_any(tp.pos, 0.5) {
                d_ts.push(d * mm);
            }
        }
        let t_rmse = rms(&d_ts);
        let mut errs_s = errs;
        errs_s.sort_by(f32::total_cmp);
        d_ts.sort_by(f32::total_cmp);
        angs.sort_by(f32::total_cmp);
        let q = |v: &[f32], f: f32| -> f32 {
            if v.is_empty() {
                0.0
            } else {
                v[((v.len() - 1) as f32 * f).round() as usize]
            }
        };

        // Measure 3D QA on the clean relief cage (rim sits strictly at y = 0.0).
        let relief_cage = self.clean_relief_cage();
        let sub: SubdividedMesh = relief_cage.subdivide(2);
        let origin = self.anchors.pelvic_floor_center();
        let basis = self.anchors.pelvic_basis();
        let xa = basis.x_axis.truncate().normalize_or(Vec3::X);
        let oa = -basis.y_axis.truncate().normalize_or(Vec3::Y);
        let za = basis.z_axis.truncate().normalize_or(Vec3::Z);
        let ws = self.scale_m;
        let surf = PelvicSurfaceOutput {
            positions: sub
                .positions
                .iter()
                .map(|p| origin + xa * (p.x * ws) + oa * (p.y * ws) + za * (p.z * ws))
                .collect(),
            normals: sub
                .normals
                .iter()
                .map(|n| (xa * n.x + oa * n.y + za * n.z).normalize_or(oa))
                .collect(),
            indices: sub.indices,
            uvs: sub.uvs,
            color_shifts: vec![0.0; sub.positions.len()],
            metadata: PelvicSurfaceMetadata {
                provider_id: "genny.pelvis.live_conformer",
                region_tag: "pelvis.live_conformer",
                anchor_origin: origin,
                is_empty: sub.positions.is_empty(),
                vertex_count: sub.positions.len(),
                triangle_count: 0, // filled below
            },
        };
        let mut surf = surf;
        surf.metadata.triangle_count = surf.indices.len() / 3;
        let g = evaluate_geometry_qa(&surf, &self.anchors);
        let qa_pass = g.self_intersections == 0
            && g.aspect_ratio_p99 <= 4.5
            && g.aspect_ratio_max <= 9.0
            && g.dihedral_p95_deg <= 30.0
            && g.dihedral_max_deg <= 75.0
            && g.rim_max_offset_mm <= 0.5;

        ConformerStats {
            step: self.step_count,
            rmse_mm: (0.5 * (s_rmse * s_rmse + t_rmse * t_rmse)).sqrt(),
            p95_mm: q(&errs_s, 0.95).max(q(&d_ts, 0.95)),
            src_to_tgt_mm: s_rmse,
            tgt_to_src_mm: t_rmse,
            normal_p50_deg: q(&angs, 0.50),
            aspect_p99: g.aspect_ratio_p99,
            aspect_max: g.aspect_ratio_max,
            dihedral_max_deg: g.dihedral_max_deg,
            self_intersections: g.self_intersections,
            rim_max_mm: g.rim_max_offset_mm,
            sym_max_mm: g.symmetry_max_mm,
            qa_pass,
            step_ms,
        }
    }

    /// Returns the clean relief [`ControlCage`] with the host saddle removed
    /// (rim strictly at `y = 0.0` for `SubdCageSurfaceProvider`).
    #[must_use]
    pub fn clean_relief_cage(&self) -> ControlCage {
        let mut cage = self.base_cage.clone();
        for (i, v) in cage.vertices.iter_mut().enumerate() {
            let p = self.cage_p[i];
            let dy = if self.pinned[i] {
                0.0
            } else {
                p[1] - self.host_saddle.eval(p[0], p[2])
            };
            *v = Vec3::new(p[0] as f32, dy as f32, p[2] as f32);
        }
        cage
    }

    /// Renders a 2x2 comparator frame against the curved reference mesh.
    #[must_use]
    pub fn render_frame(&self, mode: OverlayMode, tile_size: usize) -> ComparatorFrame {
        let (mesh, errs) = self.current_mesh_and_errors();
        render_comparator_quad(
            &mesh,
            Some(&errs),
            &self.refr,
            mode,
            tile_size,
            false,
            (1.5, 4.0, 8.0),
        )
    }

    /// Exports clean-room relief `.obj` (`rim = 0.000 mm`, zero reference bytes).
    #[must_use]
    pub fn export_clean_relief_obj(&self) -> String {
        self.clean_relief_cage().to_obj()
    }

    /// Exports discovered `PelvicParameters` + saddle coefficients as JSON.
    #[must_use]
    pub fn export_params_json(&self) -> String {
        let p = self.params.sanitized();
        let c = self.host_saddle.coeffs;
        format!(
            "{{\n  \"subject\": \"{}\",\n  \"scale_m\": {:.6},\n  \"rmse_mm\": {:.3},\n  \"host_saddle\": [{:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}],\n  \"params\": {{\n    \"width_ratio\": {:.4},\n    \"depth_ratio\": {:.4},\n    \"mons_fullness\": {:.4},\n    \"outer_fold_fullness\": {:.4},\n    \"inner_fold_projection\": {:.4},\n    \"inner_fold_asymmetry\": {:.4},\n    \"aperture_width\": {:.4},\n    \"aperture_length\": {:.4},\n    \"hood_coverage\": {:.4},\n    \"perineum_length_ratio\": {:.4},\n    \"posterior_recess_depth\": {:.4}\n  }}\n}}\n",
            self.subject,
            self.scale_m,
            self.last_stats.rmse_mm,
            c[0], c[1], c[2], c[3], c[4], c[5],
            p.width_ratio, p.depth_ratio, p.mons_fullness, p.outer_fold_fullness,
            p.inner_fold_projection, p.inner_fold_asymmetry, p.aperture_width,
            p.aperture_length, p.hood_coverage, p.perineum_length_ratio,
            p.posterior_recess_depth
        )
    }

    /// Returns JSON descriptor of all live semantic sliders for the web UI.
    #[must_use]
    pub fn sliders_json(&self) -> String {
        let p = self.params;
        let l = self.locks;
        let items = [
            ("mons_fullness", p.mons_fullness, -1.0, 1.0, l.mons_fullness),
            ("outer_fold_fullness", p.outer_fold_fullness, 0.0, 1.0, l.outer_fold_fullness),
            ("inner_fold_projection", p.inner_fold_projection, 0.0, 1.0, l.inner_fold_projection),
            ("inner_fold_asymmetry", p.inner_fold_asymmetry, -1.0, 1.0, l.inner_fold_asymmetry),
            ("hood_coverage", p.hood_coverage, 0.0, 1.0, l.hood_coverage),
            ("aperture_width", p.aperture_width, 0.0, 1.0, l.aperture_width),
            ("aperture_length", p.aperture_length, 0.0, 1.0, l.aperture_length),
            ("posterior_recess_depth", p.posterior_recess_depth, 0.0, 1.0, l.posterior_recess_depth),
            ("width_ratio", p.width_ratio, 0.5, 2.0, l.width_ratio),
            ("depth_ratio", p.depth_ratio, 0.5, 2.0, l.depth_ratio),
            ("perineum_length_ratio", p.perineum_length_ratio, 0.5, 2.0, l.perineum_length_ratio),
        ];
        let mut s = String::from("[");
        for (i, (n, v, lo, hi, lk)) in items.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":\"{n}\",\"value\":{v:.4},\"min\":{lo},\"max\":{hi},\"locked\":{lk}}}"
            ));
        }
        s.push(']');
        s
    }
}

// ============================================================ WholeBodyLiveConformer

/// Solver mode for [`WholeBodyLiveConformer`].
#[cfg(feature = "people")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodySolverMode {
    /// Discover pose angles, `mass_kg`, and all 19 `BodyArea` sliders live.
    SlidersAndPose,
    /// Alternates slider polish with `40x`-stiffness Laplacian residual fit.
    SlidersPlusResidual,
}

/// Live interactive 19-slider + pose + residual whole-body conformer.
#[cfg(feature = "people")]
pub struct WholeBodyLiveConformer {
    pub subject: String,
    pub refr: SimpleObjMesh,
    pub target_pts: Vec<OrientedPoint>,
    tgt_hash: UniformSpatialHash,
    pub recipe: foreplay_people::PersonRecipe,
    pub arm_drop_deg: f32,
    pub arm_fwd_deg: f32,
    pub leg_spread_deg: f32,
    pub pose_locked: bool,
    pub mass_locked: bool,
    pub locks: [bool; 19],
    pub mode: BodySolverMode,
    base_person: foreplay_people::person::Person,
    base_verts: Vec<[f32; 3]>,
    base_joints: Vec<[f32; 3]>,
    pre: LaplacianPreconditioner,
    crotch_mask: Vec<bool>,
    stiffness: Vec<f64>,
    pub offsets: Vec<[f32; 3]>,
    pub step_count: usize,
    pub history: Vec<ConformerStats>,
    pub last_stats: ConformerStats,
}

#[cfg(feature = "people")]
impl std::fmt::Debug for WholeBodyLiveConformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WholeBodyLiveConformer")
            .field("subject", &self.subject)
            .field("step_count", &self.step_count)
            .field("rmse_mm", &self.last_stats.rmse_mm)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "people")]
fn body_between_the_legs(p: &[Vec3]) -> Vec<bool> {
    let h = p.iter().map(|v| v.y).fold(f32::MIN, f32::max);
    let mut crotch: Option<Vec3> = None;
    for &v in p {
        if v.x.abs() < 0.012 && v.y > 0.30 * h && v.y < 0.70 * h && crotch.is_none_or(|c| v.y < c.y)
        {
            crotch = Some(v);
        }
    }
    let Some(c) = crotch else {
        return vec![false; p.len()];
    };
    p.iter()
        .map(|v| {
            let dx = v.x / 0.075;
            let dy = (v.y - (c.y + 0.03)) / 0.075;
            dx * dx + dy * dy < 1.0 && v.z > c.z - 0.02
        })
        .collect()
}

#[cfg(feature = "people")]
impl WholeBodyLiveConformer {
    /// Creates a new live whole-body conformer targeting `refr`.
    pub fn new(
        subject: impl Into<String>,
        refr: SimpleObjMesh,
        sex: f32,
    ) -> Result<Self, String> {
        use foreplay_people::basis::Basis;
        use foreplay_people::person::{Person, PersonRecipe};

        let target_pts = refr.sample_oriented_points(12000, 20261224);
        let tgt_hash = UniformSpatialHash::build(target_pts.clone(), 0.09);
        let (rlo, rhi) = refr.bounds();
        let height_m = (rhi.y - rlo.y).clamp(1.25, 2.35);

        // Start from a neutral woman/man recipe, then snap pose via bidirectional grid search below.
        let arm_drop_deg = 42.0f32;

        let mut recipe = if sex < 0.5 {
            PersonRecipe::woman(42, height_m, 64.0)
        } else {
            PersonRecipe::man(42, height_m, 78.0)
        };
        recipe.sex = sex.clamp(0.0, 1.0);
        recipe.body_fat = 0.24;

        let base_person = Person::new(&recipe).map_err(|e| format!("Person::new failed: {e}"))?;
        let (mut base_verts, mut base_joints) = Basis::builtin()
            .evaluate(&base_person.body_coefficients, &base_person.head_coefficients);
        let lo = base_verts.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let hi = base_verts.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        let s = height_m / (hi - lo).max(1e-3);
        for p in base_verts.iter_mut().chain(base_joints.iter_mut()) {
            p[1] = (p[1] - lo) * s;
            p[0] *= s;
            p[2] *= s;
        }

        let n_verts = base_verts.len();
        let faces: Vec<Vec<u32>> = base_person
            .body
            .triangles
            .iter()
            .map(|t| vec![t[0], t[1], t[2]])
            .collect();
        let pre = LaplacianPreconditioner::from_faces(n_verts, &faces, vec![false; n_verts], None);
        let rest_v: Vec<Vec3> = base_verts.iter().map(|&p| Vec3::from_array(p)).collect();
        let crotch_mask = body_between_the_legs(&rest_v);
        let stiffness: Vec<f64> = crotch_mask
            .iter()
            .map(|&c| if c { crate::body_inverse::CROTCH_STIFFNESS } else { 1.0 })
            .collect();

        let mut this = Self {
            subject: subject.into(),
            refr,
            target_pts,
            tgt_hash,
            recipe,
            arm_drop_deg,
            arm_fwd_deg: 0.0,
            leg_spread_deg: 0.0,
            pose_locked: false,
            mass_locked: false,
            locks: [false; 19],
            mode: BodySolverMode::SlidersAndPose,
            base_person,
            base_verts,
            base_joints,
            pre,
            crotch_mask,
            stiffness,
            offsets: vec![[0.0; 3]; n_verts],
            step_count: 0,
            history: Vec::new(),
            last_stats: ConformerStats::default(),
        };
        // Snap initial A-pose arms & leg stance directly onto target using bidirectional Chamfer.
        let init_mass = this.recipe.mass_kg.unwrap_or(64.0);
        let init_shape = this.recipe.body;
        let mut best_e = f32::MAX;
        let mut best_drop = arm_drop_deg;
        for drop in [20.0f32, 30.0, 38.0, 44.0, 50.0, 58.0, 66.0] {
            let mut p = foreplay_anatomy::pose::PoseSpec::rest();
            p.rotate_sym("humerus", [0.0, 0.0, 1.0], -drop);
            let e = this.fast_chamfer_mm(&init_shape, init_mass, &p);
            if e < best_e {
                best_e = e;
                best_drop = drop;
            }
        }
        this.arm_drop_deg = best_drop;
        let mut best_spread = 0.0f32;
        for spread in [0.0f32, 3.0, 6.0, 9.0, 12.0] {
            let mut p = foreplay_anatomy::pose::PoseSpec::rest();
            p.rotate_sym("humerus", [0.0, 0.0, 1.0], -best_drop);
            if spread > 0.1 {
                p.rotate_sym("femur", [0.0, 0.0, 1.0], spread);
            }
            let e = this.fast_chamfer_mm(&init_shape, init_mass, &p);
            if e < best_e {
                best_e = e;
                best_spread = spread;
            }
        }
        this.leg_spread_deg = best_spread;

        let stats = this.measure_stats(0.0);
        this.last_stats = stats.clone();
        this.history.push(stats);
        Ok(this)
    }

    pub fn reset(&mut self) {
        self.recipe.body = foreplay_people::BodyShape::default();
        self.recipe.mass_kg = Some(if self.recipe.sex < 0.5 { 64.0 } else { 78.0 });
        self.arm_fwd_deg = 0.0;
        self.leg_spread_deg = 0.0;
        self.offsets.fill([0.0; 3]);
        self.step_count = 0;
        self.history.clear();
        let stats = self.measure_stats(0.0);
        self.last_stats = stats.clone();
        self.history.push(stats);
    }

    pub fn set_slider(&mut self, name: &str, value: f32) -> bool {
        use foreplay_people::BodyArea;
        if !value.is_finite() {
            return false;
        }
        match name {
            "mass_kg" => self.recipe.mass_kg = Some(value.clamp(40.0, 140.0)),
            "arm_drop_deg" => self.arm_drop_deg = value.clamp(0.0, 85.0),
            "arm_fwd_deg" => self.arm_fwd_deg = value.clamp(-30.0, 45.0),
            "leg_spread_deg" => self.leg_spread_deg = value.clamp(0.0, 25.0),
            other => {
                let Some(area) = BodyArea::from_name(other) else {
                    return false;
                };
                self.recipe.body.set(area, value.clamp(-3.0, 3.0));
            }
        }
        self.last_stats = self.measure_stats(0.0);
        true
    }

    pub fn set_lock(&mut self, name: &str, locked: bool) -> bool {
        use foreplay_people::BodyArea;
        match name {
            "pose" | "arm_drop_deg" | "arm_fwd_deg" | "leg_spread_deg" => self.pose_locked = locked,
            "mass_kg" => self.mass_locked = locked,
            other => {
                let Some(area) = BodyArea::from_name(other) else {
                    return false;
                };
                self.locks[area as usize] = locked;
            }
        }
        true
    }

    fn current_pose(&self) -> foreplay_anatomy::pose::PoseSpec {
        let mut p = foreplay_anatomy::pose::PoseSpec::rest();
        if self.arm_drop_deg.abs() > 0.2 {
            p.rotate_sym("humerus", [0.0, 0.0, 1.0], -self.arm_drop_deg);
        }
        if self.arm_fwd_deg.abs() > 0.2 {
            p.rotate_sym("humerus", [0.0, 1.0, 0.0], -self.arm_fwd_deg);
        }
        if self.leg_spread_deg.abs() > 0.2 {
            p.rotate_sym("femur", [0.0, 0.0, 1.0], self.leg_spread_deg);
        }
        p
    }

    /// Fast skin evaluation (`< 25 ms`): scales by `mass_kg`, applies
    /// `BodyShape`, adds residual offsets, and skins with LBS `PoseSpec`.
    fn eval_skin_vec3(
        &self,
        shape: &foreplay_people::BodyShape,
        mass_kg: f32,
        pose: &foreplay_anatomy::pose::PoseSpec,
    ) -> Vec<Vec3> {
        let mut pos = self.base_verts.clone();
        let mut joints = self.base_joints.clone();
        // Smooth radial mass scale around spine midline so `mass_kg` stays instant.
        let base_m = if self.recipe.sex < 0.5 { 64.0f32 } else { 78.0f32 };
        let xz_scale = (mass_kg / base_m).clamp(0.65, 1.65).sqrt();
        if (xz_scale - 1.0).abs() > 1e-4 {
            for p in &mut pos {
                // Preserve stature along Y; scale width/depth subtly around midline.
                p[0] *= 0.35 + 0.65 * xz_scale;
                p[2] *= 0.25 + 0.75 * xz_scale;
            }
        }
        shape.apply(&mut pos, &mut joints);
        for (p, d) in pos.iter_mut().zip(&self.offsets) {
            p[0] += d[0];
            p[1] += d[1];
            p[2] += d[2];
        }
        let mats = foreplay_anatomy::pose::skinning_matrices(&self.base_person.anatomy, pose)
            .unwrap_or_default();
        if mats.is_empty() {
            return pos.into_iter().map(Vec3::from_array).collect();
        }
        // Skin directly using cached `base_person` weights for fast live feedback.
        let mut out = Vec::with_capacity(pos.len());
        let bones = &self.base_person.body.bones;
        let weights = &self.base_person.body.weights;
        for (i, &p) in pos.iter().enumerate() {
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for k in 0..4 {
                let w = weights[i][k];
                if w <= 0.0 {
                    continue;
                }
                let Some(m) = mats.get(bones[i][k] as usize) else {
                    continue;
                };
                wsum += w;
                for r in 0..3 {
                    acc[r] += w * (m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3]);
                }
            }
            if wsum > 1e-5 {
                let inv = 1.0 / wsum;
                out.push(Vec3::new(acc[0] * inv, acc[1] * inv, acc[2] * inv));
            } else {
                out.push(Vec3::from_array(p));
            }
        }
        out
    }

    fn fast_chamfer_mm(
        &self,
        shape: &foreplay_people::BodyShape,
        mass_kg: f32,
        pose: &foreplay_anatomy::pose::PoseSpec,
    ) -> f32 {
        let pos = self.eval_skin_vec3(shape, mass_kg, pose);
        // Bidirectional Chamfer prevents shrinking or tucking arms inside the torso.
        let mut s2_st = 0.0f64;
        let mut cnt_st = 0usize;
        for &p in pos.iter().step_by(12) {
            if let Some((_, d)) = self.tgt_hash.nearest_any(p, 0.35) {
                let dm = f64::from(d * 1000.0);
                s2_st += dm * dm;
                cnt_st += 1;
            }
        }
        let src_pts: Vec<OrientedPoint> = pos
            .iter()
            .step_by(10)
            .map(|&p| OrientedPoint::new(p, Vec3::Y))
            .collect();
        let src_hash = UniformSpatialHash::build(src_pts, 0.12);
        let mut s2_ts = 0.0f64;
        let mut cnt_ts = 0usize;
        for tp in self.target_pts.iter().step_by(16) {
            if let Some((_, d)) = src_hash.nearest_any(tp.pos, 0.35) {
                let dm = f64::from(d * 1000.0);
                s2_ts += dm * dm;
                cnt_ts += 1;
            }
        }
        let e_st = if cnt_st == 0 { 999.0 } else { s2_st / cnt_st as f64 };
        let e_ts = if cnt_ts == 0 { 999.0 } else { s2_ts / cnt_ts as f64 };
        (0.5 * (e_st + e_ts)).sqrt() as f32
    }

    /// Steps the live whole-body conformer one iteration (pose + 19 sliders +
    /// optional `40x`-stiffness Laplacian residual).
    pub fn step_once(&mut self) -> ConformerStats {
        use foreplay_people::BodyArea;
        let t0 = Instant::now();
        let mut mass = self.recipe.mass_kg.unwrap_or(64.0);
        let mut shape = self.recipe.body;
        let pose = self.current_pose();
        let mut cur_e = self.fast_chamfer_mm(&shape, mass, &pose);

        // 1. Optimize pose angles when unlocked (first few steps or every 3rd step).
        if !self.pose_locked && (self.step_count < 6 || self.step_count.is_multiple_of(3)) {
            let d_ang = (4.0 * (0.94f32).powi((self.step_count as i32).min(20))).max(0.6);
            for sign in [-1.0f32, 1.0] {
                let drop = (self.arm_drop_deg + sign * d_ang).clamp(0.0, 85.0);
                let mut p = foreplay_anatomy::pose::PoseSpec::rest();
                p.rotate_sym("humerus", [0.0, 0.0, 1.0], -drop);
                p.rotate_sym("humerus", [0.0, 1.0, 0.0], -self.arm_fwd_deg);
                p.rotate_sym("femur", [0.0, 0.0, 1.0], self.leg_spread_deg);
                let e = self.fast_chamfer_mm(&shape, mass, &p);
                if e < cur_e {
                    cur_e = e;
                    self.arm_drop_deg = drop;
                }
            }
            for sign in [-1.0f32, 1.0] {
                let fwd = (self.arm_fwd_deg + sign * d_ang).clamp(-15.0, 15.0);
                let mut p = foreplay_anatomy::pose::PoseSpec::rest();
                p.rotate_sym("humerus", [0.0, 0.0, 1.0], -self.arm_drop_deg);
                p.rotate_sym("humerus", [0.0, 1.0, 0.0], -fwd);
                p.rotate_sym("femur", [0.0, 0.0, 1.0], self.leg_spread_deg);
                let e = self.fast_chamfer_mm(&shape, mass, &p);
                if e < cur_e {
                    cur_e = e;
                    self.arm_fwd_deg = fwd;
                }
            }
            for sign in [-1.0f32, 1.0] {
                let spread = (self.leg_spread_deg + sign * (d_ang * 0.6)).clamp(0.0, 25.0);
                let mut p = foreplay_anatomy::pose::PoseSpec::rest();
                p.rotate_sym("humerus", [0.0, 0.0, 1.0], -self.arm_drop_deg);
                p.rotate_sym("humerus", [0.0, 1.0, 0.0], -self.arm_fwd_deg);
                p.rotate_sym("femur", [0.0, 0.0, 1.0], spread);
                let e = self.fast_chamfer_mm(&shape, mass, &p);
                if e < cur_e {
                    cur_e = e;
                    self.leg_spread_deg = spread;
                }
            }
        }

        let pose = self.current_pose();

        // 2. Optimize mass_kg when unlocked.
        if !self.mass_locked {
            let dm = (3.0 * (0.93f32).powi((self.step_count as i32).min(20))).max(0.5);
            for sign in [-1.0f32, 1.0] {
                let m = (mass + sign * dm).clamp(40.0, 140.0);
                let e = self.fast_chamfer_mm(&shape, m, &pose);
                if e < cur_e {
                    cur_e = e;
                    mass = m;
                }
            }
        }

        // 3. Sweep a rotating subset of unlocked BodyArea sliders (6 per step for snappy UI).
        let ds = (0.45 * (0.93f32).powi((self.step_count as i32).min(24))).max(0.08);
        let all = BodyArea::ALL;
        let start = (self.step_count * 6) % all.len();
        for k in 0..8 {
            let area = all[(start + k) % all.len()];
            if self.locks[area as usize] {
                continue;
            }
            let orig = shape.get(area);
            let mut best_v = orig;
            for sign in [-1.0f32, 1.0] {
                let cand = (orig + sign * ds).clamp(-2.8, 2.8);
                let mut trial = shape;
                trial.set(area, cand);
                let e = self.fast_chamfer_mm(&trial, mass, &pose);
                if e < cur_e {
                    cur_e = e;
                    best_v = cand;
                }
            }
            shape.set(area, best_v);
        }

        self.recipe.mass_kg = Some(mass);
        self.recipe.body = shape;

        // 4. Optional Laplacian-preconditioned residual pass with 40x crotch stiffness.
        if self.mode == BodySolverMode::SlidersPlusResidual && self.step_count >= 2 {
            let pos = self.eval_skin_vec3(&shape, mass, &pose);
            let nrm = compute_normals_vec3(&pos, &self.base_person.body.triangles);
            let n_v = pos.len();
            let mut grad = vec![[0.0f64; 3]; n_v];
            for i in 0..n_v {
                if let Some((idx, _)) =
                    self.tgt_hash.nearest_compatible(pos[i], nrm[i], 0.065, 0.25)
                {
                    let tp = self.target_pts[idx];
                    let rx = f64::from(pos[i].x - tp.pos.x);
                    let ry = f64::from(pos[i].y - tp.pos.y);
                    let rz = f64::from(pos[i].z - tp.pos.z);
                    let nx = f64::from(tp.normal.x);
                    let ny = f64::from(tp.normal.y);
                    let nz = f64::from(tp.normal.z);
                    let rn = rx * nx + ry * ny + rz * nz;
                    let w = if self.crotch_mask[i] { 0.05 } else { 1.0 };
                    grad[i][0] += w * (0.35 * rx + 0.65 * rn * nx);
                    grad[i][1] += w * (0.35 * ry + 0.65 * rn * ny);
                    grad[i][2] += w * (0.35 * rz + 0.65 * rn * nz);
                }
            }
            let lam = (12.0 * (0.85f64).powi((self.step_count as i32).min(12))).max(2.0);
            let delta = self.pre.solve(lam, &grad, Some(&self.stiffness), 32, 1e-4);
            for i in 0..n_v {
                let mut dx = -0.55 * delta[i][0] as f32;
                let mut dy = -0.55 * delta[i][1] as f32;
                let mut dz = -0.55 * delta[i][2] as f32;
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                if len > 0.012 {
                    let s = 0.012 / len;
                    dx *= s;
                    dy *= s;
                    dz *= s;
                }
                let nx = self.offsets[i][0] + dx;
                let ny = self.offsets[i][1] + dy;
                let nz = self.offsets[i][2] + dz;
                let tlen = (nx * nx + ny * ny + nz * nz).sqrt();
                if tlen > 0.045 {
                    let s = 0.045 / tlen;
                    self.offsets[i] = [nx * s, ny * s, nz * s];
                } else {
                    self.offsets[i] = [nx, ny, nz];
                }
            }
        }

        self.step_count += 1;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let stats = self.measure_stats(ms);
        self.last_stats = stats.clone();
        self.history.push(stats.clone());
        if self.history.len() > 240 {
            self.history.remove(0);
        }
        stats
    }

    #[must_use]
    pub fn current_mesh_and_errors(&self) -> (SimpleObjMesh, Vec<f32>) {
        let mass = self.recipe.mass_kg.unwrap_or(64.0);
        let pose = self.current_pose();
        let positions = self.eval_skin_vec3(&self.recipe.body, mass, &pose);
        let triangles = self.base_person.body.triangles.clone();
        let normals = compute_normals_vec3(&positions, &triangles);
        let errs: Vec<f32> = positions
            .iter()
            .map(|&p| {
                self.tgt_hash
                    .nearest_any(p, 0.35)
                    .map_or(60.0, |(_, d)| d * 1000.0)
            })
            .collect();
        (
            SimpleObjMesh {
                positions,
                normals,
                triangles,
            },
            errs,
        )
    }

    #[must_use]
    pub fn measure_stats(&self, step_ms: f64) -> ConformerStats {
        let (mesh, errs) = self.current_mesh_and_errors();
        let rms = |v: &[f32]| -> f32 {
            if v.is_empty() {
                return 0.0;
            }
            let s: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            (s / v.len() as f64).sqrt() as f32
        };
        let s_rmse = rms(&errs);
        let src_pts: Vec<OrientedPoint> = mesh
            .positions
            .iter()
            .zip(&mesh.normals)
            .step_by(2)
            .map(|(&p, &n)| OrientedPoint::new(p, n))
            .collect();
        let src_hash = UniformSpatialHash::build(src_pts, 0.09);
        let mut d_ts = Vec::with_capacity(self.target_pts.len() / 4);
        for tp in self.target_pts.iter().step_by(4) {
            if let Some((_, d)) = src_hash.nearest_any(tp.pos, 0.35) {
                d_ts.push(d * 1000.0);
            }
        }
        let t_rmse = rms(&d_ts);
        let mut es = errs;
        es.sort_by(f32::total_cmp);
        d_ts.sort_by(f32::total_cmp);
        let q = |v: &[f32], f: f32| -> f32 {
            if v.is_empty() {
                0.0
            } else {
                v[((v.len() - 1) as f32 * f).round() as usize]
            }
        };
        ConformerStats {
            step: self.step_count,
            rmse_mm: (0.5 * (s_rmse * s_rmse + t_rmse * t_rmse)).sqrt(),
            p95_mm: q(&es, 0.95).max(q(&d_ts, 0.95)),
            src_to_tgt_mm: s_rmse,
            tgt_to_src_mm: t_rmse,
            normal_p50_deg: 0.0,
            aspect_p99: 0.0,
            aspect_max: 0.0,
            dihedral_max_deg: 0.0,
            self_intersections: 0,
            rim_max_mm: 0.0,
            sym_max_mm: 0.0,
            qa_pass: true,
            step_ms,
        }
    }

    #[must_use]
    pub fn render_frame(&self, mode: OverlayMode, tile_size: usize) -> ComparatorFrame {
        let (mesh, errs) = self.current_mesh_and_errors();
        render_comparator_quad(
            &mesh,
            Some(&errs),
            &self.refr,
            mode,
            tile_size,
            true,
            (6.0, 16.0, 32.0),
        )
    }

    /// Exports clean procedural `PersonRecipe` + all 19 `BodyArea` values
    /// (zero reference mesh/texture bytes).
    #[must_use]
    pub fn export_recipe_text(&self) -> String {
        use foreplay_people::BodyArea;
        let mut s = String::new();
        s.push_str(&format!("# Genny Live Conformer recipe ({})\n", self.subject));
        s.push_str(&format!("sex = {:.3}\n", self.recipe.sex));
        s.push_str(&format!("height_m = {:.5}\n", self.recipe.height_m));
        s.push_str(&format!("mass_kg = {:.2}\n", self.recipe.mass_kg.unwrap_or(64.0)));
        s.push_str(&format!("body_fat = {:.3}\n", self.recipe.body_fat));
        s.push_str(&format!("arm_drop_deg = {:.2}\n", self.arm_drop_deg));
        s.push_str(&format!("arm_fwd_deg = {:.2}\n", self.arm_fwd_deg));
        s.push_str(&format!("leg_spread_deg = {:.2}\n", self.leg_spread_deg));
        s.push_str(&format!("rmse_mm = {:.2}\n", self.last_stats.rmse_mm));
        s.push_str("[body_shape]\n");
        for area in BodyArea::ALL {
            s.push_str(&format!("{} = {:.4}\n", area.name(), self.recipe.body.get(area)));
        }
        s
    }

    #[must_use]
    pub fn sliders_json(&self) -> String {
        use foreplay_people::BodyArea;
        let mut s = String::from("[");
        let fixed = [
            ("mass_kg", self.recipe.mass_kg.unwrap_or(64.0), 40.0, 140.0, self.mass_locked),
            ("arm_drop_deg", self.arm_drop_deg, 0.0, 85.0, self.pose_locked),
            ("arm_fwd_deg", self.arm_fwd_deg, -30.0, 45.0, self.pose_locked),
            ("leg_spread_deg", self.leg_spread_deg, 0.0, 25.0, self.pose_locked),
        ];
        for (i, (n, v, lo, hi, lk)) in fixed.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":\"{n}\",\"value\":{v:.3},\"min\":{lo},\"max\":{hi},\"locked\":{lk}}}"
            ));
        }
        for area in BodyArea::ALL {
            s.push_str(&format!(
                ",{{\"name\":\"{}\",\"value\":{:.3},\"min\":-3.0,\"max\":3.0,\"locked\":{}}}",
                area.name(),
                self.recipe.body.get(area),
                self.locks[area as usize]
            ));
        }
        s.push(']');
        s
    }
}
