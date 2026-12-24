// SPDX-License-Identifier: GPL-3.0-only

//! Wave 2 (`living-face-physics-2036`) tissue physics:
//! 1. **3D Regularized Kelvinlets** (de Goes & James, 2017) for volume-preserving
//!    elastic Grab / Scale / Pinch sculpting and cheek compression bulges.
//! 2. **2D Cauchy-Green surface strain tensor** (`C = F^T F`) solver over a
//!    sparse facial ROI for analytical principal compression/stretch,
//!    perpendicular wrinkle ridge directions, and subtle micro-buckling emboss.
//! 3. **Viscoelastic cheek / jowl secondary dynamics** with unconditionally
//!    stable substepped damped harmonic oscillators and Kelvinlet coupling.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

use bevy_math::{Vec3, vec3};

use crate::FacialLandmarks;

/// Minimum allowed regularization radius (meters).
const MIN_EPS: f32 = 1e-4;
/// Minimum allowed shear modulus (Pa).
const MIN_SHEAR_MODULUS: f32 = 1.0;
/// Maximum allowed Poisson ratio (clamped strictly below the 0.5 incompressible pole).
const MAX_POISSON: f32 = 0.49;
/// Minimum squared doubled triangle area (`(2 * area)^2 >= 4e-24`).
const MIN_DET_G: f32 = 4e-24;
/// Maximum substep duration (seconds) for viscoelastic secondary dynamics.
const MAX_DYNAMICS_SUBSTEP_S: f32 = 1.0 / 120.0;
/// Maximum total `dt_s` processed in a single `step` call to guard against stalls.
const MAX_STEP_DT_S: f32 = 0.5;
/// Exact peak of `r / (r^2 + eps^2)^(3/2)` normalized by `1 / eps^2` (at `r = eps / sqrt(2)`).
const SCALE_PEAK_FACTOR: f32 = 0.384_900_18;

#[inline]
fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

// ============================================================================
// 1. 3D Regularized Kelvinlets
// ============================================================================

/// Fundamental regularized elastic brush kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KelvinletKind {
    /// Regularized Kelvin point-load solution driven by `force`.
    Grab { force: Vec3 },
    /// Smooth radially symmetric inward dipole contraction (decays as `1 / r^4`).
    Pinch { strength: f32 },
    /// Smooth radially symmetric isotropic dilation / bulge (decays as `1 / r^2`).
    Scale { strength: f32 },
}

/// Parameters for a single 3D regularized Kelvinlet elastic brush.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KelvinletBrush {
    /// World/local center of the brush (meters).
    pub center: Vec3,
    /// Regularization radius `epsilon` (meters); clamped to `>= 1e-4`.
    pub radius: f32,
    /// Elastic shear modulus `mu` (Pa); clamped to `>= 1.0`.
    pub shear_modulus: f32,
    /// Poisson's ratio `nu`; clamped to `0.0..=0.49`.
    pub poisson: f32,
    /// Deformation kernel and load parameters.
    pub kind: KelvinletKind,
}

#[derive(Clone, Copy, Debug)]
struct PreparedKelvinlet {
    center: Vec3,
    eps2: f32,
    a: f32,
    b: f32,
    kind: KelvinletKind,
    valid: bool,
}

impl PreparedKelvinlet {
    #[inline]
    fn from_brush(brush: &KelvinletBrush) -> Self {
        if !brush.center.is_finite() {
            return Self {
                center: Vec3::ZERO,
                eps2: MIN_EPS * MIN_EPS,
                a: 0.0,
                b: 0.0,
                kind: KelvinletKind::Scale { strength: 0.0 },
                valid: false,
            };
        }

        let eps = sanitize_f32(brush.radius, MIN_EPS).max(MIN_EPS);
        let mu = sanitize_f32(brush.shear_modulus, MIN_SHEAR_MODULUS).max(MIN_SHEAR_MODULUS);
        let nu = sanitize_f32(brush.poisson, 0.45).clamp(0.0, MAX_POISSON);

        let a = 1.0 / (4.0 * PI * mu);
        let b = a / (4.0 * (1.0 - nu));
        let kind = match brush.kind {
            KelvinletKind::Grab { force } => {
                if !force.is_finite() {
                    return Self {
                        center: Vec3::ZERO,
                        eps2: eps * eps,
                        a: 0.0,
                        b: 0.0,
                        kind: KelvinletKind::Grab { force: Vec3::ZERO },
                        valid: false,
                    };
                }
                KelvinletKind::Grab { force }
            }
            KelvinletKind::Pinch { strength } => {
                if !strength.is_finite() {
                    return Self {
                        center: Vec3::ZERO,
                        eps2: eps * eps,
                        a: 0.0,
                        b: 0.0,
                        kind: KelvinletKind::Pinch { strength: 0.0 },
                        valid: false,
                    };
                }
                KelvinletKind::Pinch { strength }
            }
            KelvinletKind::Scale { strength } => {
                if !strength.is_finite() {
                    return Self {
                        center: Vec3::ZERO,
                        eps2: eps * eps,
                        a: 0.0,
                        b: 0.0,
                        kind: KelvinletKind::Scale { strength: 0.0 },
                        valid: false,
                    };
                }
                KelvinletKind::Scale { strength }
            }
        };

        Self {
            center: brush.center,
            eps2: eps * eps,
            a,
            b,
            kind,
            valid: true,
        }
    }

    #[inline]
    fn eval(&self, p: Vec3) -> Vec3 {
        if !self.valid || !p.is_finite() {
            return Vec3::ZERO;
        }

        let r = p - self.center;
        let r_eps2 = r.length_squared() + self.eps2;
        if !r_eps2.is_finite() || r_eps2 <= 0.0 {
            return Vec3::ZERO;
        }
        let inv_r_eps = 1.0 / r_eps2.sqrt();
        let inv_r_eps2 = 1.0 / r_eps2;
        let inv_r_eps3 = inv_r_eps * inv_r_eps2;

        let disp = match self.kind {
            KelvinletKind::Grab { force } => {
                // Exact regularized Kelvin fundamental solution (de Goes & James, 2017):
                // u(r) = ((a - b) / r_eps) * f + (b / r_eps^3) * r * (r . f)
                //      + ((a / 2) * eps^2 / r_eps^3) * f
                let f_coeff = (self.a - self.b) * inv_r_eps + 0.5 * self.a * self.eps2 * inv_r_eps3;
                let r_coeff = self.b * r.dot(force) * inv_r_eps3;
                force * f_coeff + r * r_coeff
            }
            KelvinletKind::Scale { strength } => {
                // Regularized radial isotropic dilation:
                // finite and zero at r = 0, decays as 1 / r^2 as r -> infinity.
                let coeff = (self.a - self.b) * strength * inv_r_eps3;
                r * coeff
            }
            KelvinletKind::Pinch { strength } => {
                // Regularized radially symmetric inward dipole contraction:
                // finite and zero at r = 0, pulls inward for strength > 0, decays as 1 / r^4.
                let coeff = -(self.a - self.b) * strength * (3.0 * self.eps2) * inv_r_eps3 * inv_r_eps2;
                r * coeff
            }
        };

        sanitize_vec3(disp)
    }
}

/// Evaluates the 3D displacement produced by a single regularized Kelvinlet at `p`.
///
/// Non-finite inputs return `Vec3::ZERO`.
#[must_use]
#[inline]
pub fn eval_kelvinlet(brush: &KelvinletBrush, p: Vec3) -> Vec3 {
    PreparedKelvinlet::from_brush(brush).eval(p)
}

/// Applies the superposition of `brushes` to `rest_positions`, writing the
/// displaced positions into `out_positions`.
///
/// Performs **zero heap allocations**, handles mismatched slice lengths safely,
/// and copies rest positions verbatim when `brushes` is empty.
pub fn apply_kelvinlets_into(
    brushes: &[KelvinletBrush],
    rest_positions: &[Vec3],
    out_positions: &mut [Vec3],
) {
    let n = rest_positions.len().min(out_positions.len());
    out_positions[..n].copy_from_slice(&rest_positions[..n]);
    if brushes.is_empty() || n == 0 {
        return;
    }

    for brush in brushes {
        let prep = PreparedKelvinlet::from_brush(brush);
        if !prep.valid {
            continue;
        }
        for i in 0..n {
            out_positions[i] += prep.eval(rest_positions[i]);
        }
    }
}

/// Returns bilateral zygomatic cheek volume-preservation bulge Kelvinlets
/// scaled by `lm.scale` for left/right smile activations (`0.0..=1.0`).
#[must_use]
pub fn cheek_compression_bulge(lm: &FacialLandmarks, smile_l: f32, smile_r: f32) -> [KelvinletBrush; 2] {
    let s = sanitize_f32(lm.scale, 1.0).max(0.3);
    let mu = 10_000.0;
    let nu = 0.45;
    let a = 1.0 / (4.0 * PI * mu);
    let b = a / (4.0 * (1.0 - nu));
    let radius = 0.032 * s;
    let eps2 = radius * radius;
    let strength_per_meter = eps2 / (SCALE_PEAK_FACTOR * (a - b));
    let max_bulge_m = 0.0032 * s;

    let sl = sanitize_f32(smile_l, 0.0).clamp(0.0, 1.0);
    let sr = sanitize_f32(smile_r, 0.0).clamp(0.0, 1.0);

    let center_l = vec3(
        0.55 * lm.eye_center_l.x + 0.45 * lm.mouth_corner_l.x + 0.012 * s,
        0.48 * lm.eye_center_l.y + 0.52 * lm.mouth_corner_l.y + 0.002 * s,
        0.55 * lm.nose_tip.z + 0.45 * lm.mouth_corner_l.z - 0.016 * s,
    );
    let center_r = vec3(
        0.55 * lm.eye_center_r.x + 0.45 * lm.mouth_corner_r.x - 0.012 * s,
        0.48 * lm.eye_center_r.y + 0.52 * lm.mouth_corner_r.y + 0.002 * s,
        0.55 * lm.nose_tip.z + 0.45 * lm.mouth_corner_r.z - 0.016 * s,
    );

    [
        KelvinletBrush {
            center: sanitize_vec3(center_l),
            radius,
            shear_modulus: mu,
            poisson: nu,
            kind: KelvinletKind::Scale {
                strength: max_bulge_m * sl * strength_per_meter,
            },
        },
        KelvinletBrush {
            center: sanitize_vec3(center_r),
            radius,
            shear_modulus: mu,
            poisson: nu,
            kind: KelvinletKind::Scale {
                strength: max_bulge_m * sr * strength_per_meter,
            },
        },
    ]
}

// ============================================================================
// 2. 2D Cauchy-Green Surface Strain Tensor (C = F^T F) Micro-Buckling Solver
// ============================================================================

/// Per-vertex principal surface strain and wrinkle ridge direction.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct StrainSample {
    /// Principal compression magnitude `(1 - sqrt(lambda_min))` clamped to `0..=1`.
    pub compression: f32,
    /// Principal stretch magnitude `(sqrt(lambda_max) - 1)` clamped to `0..=1`.
    pub stretch: f32,
    /// Unit posed 3D direction along which wrinkle ridges run (orthogonal to max compression).
    pub ridge_dir: Vec3,
    /// Smaller eigenvalue of `C = F^T F`.
    pub lambda_min: f32,
    /// Larger eigenvalue of `C = F^T F`.
    pub lambda_max: f32,
}

#[derive(Clone, Copy, Debug)]
struct RestTriangle {
    i0: u32,
    i1: u32,
    i2: u32,
    /// Local ROI indices for corners (`u32::MAX` if corner lies outside ROI).
    l0: u32,
    l1: u32,
    l2: u32,
    /// Entries of upper-triangular inverse rest edge matrix `Dm^-1`.
    /// (`dm_inv10` is identically `0.0` because `e1` is aligned with `p1 - p0`.)
    dm_inv00: f32,
    dm_inv01: f32,
    dm_inv11: f32,
    /// Precomputed normalized area weights `area / sum_area(corner)` for each corner.
    w0: f32,
    w1: f32,
    w2: f32,
}

/// Sparse ROI 2D Cauchy-Green surface strain tensor solver.
#[derive(Clone, Debug, Default)]
pub struct SurfaceStrainSolver {
    roi_vertices: Vec<u32>,
    vert_inv_area: Vec<f32>,
    vert_tri_offsets: Vec<u32>,
    vert_tri_indices: Vec<u32>,
    /// Compact hot-loop triangle records (40 bytes each; cold rest tangent bases live separately).
    tris: Vec<RestTriangle>,
    rest_bases: Vec<(Vec3, Vec3)>,
    /// Required minimum `posed_positions.len()` for the fast bounds-check-free loop.
    min_posed_len: usize,
}

impl SurfaceStrainSolver {
    /// Builds a sparse strain solver over all non-degenerate triangles touching `roi_vertices`.
    ///
    /// Returns an empty solver gracefully if inputs are empty or invalid.
    /// Triangles with rest area `< 1e-12` or non-finite vertices are ignored.
    #[must_use]
    pub fn build(rest_positions: &[Vec3], indices: &[u32], roi_vertices: &[u32]) -> Self {
        let num_verts = rest_positions.len();
        if num_verts == 0 || indices.len() < 3 || roi_vertices.is_empty() {
            return Self::default();
        }

        let mut roi: Vec<u32> = roi_vertices
            .iter()
            .copied()
            .filter(|&v| (v as usize) < num_verts)
            .collect();
        if roi.is_empty() {
            return Self::default();
        }
        roi.sort_unstable();
        roi.dedup();

        let mut global_to_local = vec![u32::MAX; num_verts];
        for (local_idx, &global_v) in roi.iter().enumerate() {
            global_to_local[global_v as usize] = local_idx as u32;
        }

        let num_roi = roi.len();
        let mut tris = Vec::new();
        let mut rest_bases = Vec::new();
        let mut min_posed_len = 0_usize;
        let mut vert_area_sum = vec![0.0_f32; num_roi];
        let mut vert_counts = vec![0_u32; num_roi];

        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= num_verts || u1 >= num_verts || u2 >= num_verts {
                continue;
            }
            let l0 = global_to_local[u0];
            let l1 = global_to_local[u1];
            let l2 = global_to_local[u2];
            if l0 == u32::MAX && l1 == u32::MAX && l2 == u32::MAX {
                continue;
            }

            let p0 = rest_positions[u0];
            let p1 = rest_positions[u1];
            let p2 = rest_positions[u2];
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }

            let d1 = p1 - p0;
            let d2 = p2 - p0;
            let n_rest = d1.cross(d2);
            let area2 = n_rest.length();
            if !area2.is_finite() || area2 < 2e-12 {
                continue;
            }

            let d1_len = d1.length();
            if !d1_len.is_finite() || d1_len <= 0.0 {
                continue;
            }
            let e1 = d1 / d1_len;
            let n_hat = n_rest / area2;
            let e2 = n_hat.cross(e1);

            let dm00 = d1_len;
            let dm01 = d2.dot(e1);
            let dm11 = d2.dot(e2);
            let det = dm00 * dm11;
            if !det.is_finite() || det.abs() < 2e-12 {
                continue;
            }

            let dm_inv00 = 1.0 / dm00;
            let dm_inv01 = -dm01 / det;
            let dm_inv11 = 1.0 / dm11;
            if !dm_inv00.is_finite() || !dm_inv01.is_finite() || !dm_inv11.is_finite() {
                continue;
            }

            let area = 0.5 * area2;
            min_posed_len = min_posed_len.max(u0.max(u1).max(u2) + 1);
            tris.push(RestTriangle {
                i0,
                i1,
                i2,
                l0,
                l1,
                l2,
                dm_inv00,
                dm_inv01,
                dm_inv11,
                w0: area,
                w1: area,
                w2: area,
            });
            rest_bases.push((e1, e2));

            for local in [l0, l1, l2] {
                if local != u32::MAX {
                    let idx = local as usize;
                    vert_area_sum[idx] += area;
                    vert_counts[idx] += 1;
                }
            }
        }

        // Build compact vertex-to-triangle CSR adjacency.
        let mut vert_tri_offsets = Vec::with_capacity(num_roi + 1);
        let mut cursor = 0_u32;
        for &count in &vert_counts {
            vert_tri_offsets.push(cursor);
            cursor += count;
        }
        vert_tri_offsets.push(cursor);

        let mut vert_tri_indices = vec![0_u32; cursor as usize];
        let mut write_heads = vert_tri_offsets[..num_roi].to_vec();
        for (tri_idx, rt) in tris.iter().enumerate() {
            for local in [rt.l0, rt.l1, rt.l2] {
                if local != u32::MAX {
                    let idx = local as usize;
                    let slot = write_heads[idx] as usize;
                    vert_tri_indices[slot] = tri_idx as u32;
                    write_heads[idx] += 1;
                }
            }
        }

        let vert_inv_area: Vec<f32> = vert_area_sum
            .into_iter()
            .map(|a| if a > 0.0 && a.is_finite() { 1.0 / a } else { 0.0 })
            .collect();

        // Bake normalized corner weights directly into RestTriangle to avoid
        // per-corner gathers from vert_inv_area in the solve_into hot loop.
        for rt in &mut tris {
            if let Some(&inv) = vert_inv_area.get(rt.l0 as usize) {
                rt.w0 *= inv;
            } else {
                rt.w0 = 0.0;
            }
            if let Some(&inv) = vert_inv_area.get(rt.l1 as usize) {
                rt.w1 *= inv;
            } else {
                rt.w1 = 0.0;
            }
            if let Some(&inv) = vert_inv_area.get(rt.l2 as usize) {
                rt.w2 *= inv;
            } else {
                rt.w2 = 0.0;
            }
        }

        Self {
            roi_vertices: roi,
            vert_inv_area,
            vert_tri_offsets,
            vert_tri_indices,
            tris,
            rest_bases,
            min_posed_len,
        }
    }

    /// Number of unique valid vertices tracked in the ROI.
    #[must_use]
    #[inline]
    pub fn roi_vertex_count(&self) -> usize {
        self.roi_vertices.len()
    }

    /// Number of non-degenerate triangles in the ROI.
    #[must_use]
    #[inline]
    pub fn roi_triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Sorted global mesh vertex indices in the ROI.
    #[must_use]
    #[inline]
    pub fn roi_vertices(&self) -> &[u32] {
        &self.roi_vertices
    }

    /// Compact CSR list of ROI triangle indices incident to `local_idx`.
    #[must_use]
    #[inline]
    pub fn incident_triangles(&self, local_idx: usize) -> &[u32] {
        if local_idx + 1 >= self.vert_tri_offsets.len() {
            return &[];
        }
        let start = self.vert_tri_offsets[local_idx] as usize;
        let end = self.vert_tri_offsets[local_idx + 1] as usize;
        &self.vert_tri_indices[start..end]
    }

    /// Rest orthonormal tangent basis `(e1, e2)` for ROI triangle `tri_idx`.
    #[must_use]
    #[inline]
    pub fn roi_triangle_rest_basis(&self, tri_idx: usize) -> Option<(Vec3, Vec3)> {
        self.rest_bases.get(tri_idx).copied()
    }

    /// Computes per-vertex 2D Cauchy-Green surface strain into `out_samples`.
    ///
    /// Performs **zero heap allocations**. Safely clamps output length when
    /// `out_samples.len() < self.roi_vertex_count()`.
    pub fn solve_into(&self, posed_positions: &[Vec3], out_samples: &mut [StrainSample]) {
        let n_roi = self.roi_vertices.len();
        let n_out = out_samples.len().min(n_roi);
        if n_out == 0 {
            return;
        }
        let out = &mut out_samples[..n_out];
        let inv_areas = &self.vert_inv_area[..n_out];

        for i in 0..n_out {
            out[i] = if inv_areas[i] == 0.0 {
                StrainSample {
                    compression: 0.0,
                    stretch: 0.0,
                    ridge_dir: Vec3::ZERO,
                    lambda_min: 1.0,
                    lambda_max: 1.0,
                }
            } else {
                StrainSample::default()
            };
        }

        let fast_pos = posed_positions.len() >= self.min_posed_len;
        let fast_out = n_out == n_roi;
        if fast_pos && fast_out {
            let pos = &posed_positions[..self.min_posed_len];
            for rt in &self.tris {
                let (comp, stretch, ridge, lmin, lmax) = eval_triangle_strain(
                    rt,
                    pos[rt.i0 as usize],
                    pos[rt.i1 as usize],
                    pos[rt.i2 as usize],
                );
                let ridge_w = comp + 1e-4;
                if let Some(dst) = out.get_mut(rt.l0 as usize) {
                    accumulate_strain(dst, rt.w0, comp, stretch, ridge, ridge_w, lmin, lmax);
                }
                if let Some(dst) = out.get_mut(rt.l1 as usize) {
                    accumulate_strain(dst, rt.w1, comp, stretch, ridge, ridge_w, lmin, lmax);
                }
                if let Some(dst) = out.get_mut(rt.l2 as usize) {
                    accumulate_strain(dst, rt.w2, comp, stretch, ridge, ridge_w, lmin, lmax);
                }
            }
        } else {
            let num_verts = posed_positions.len();
            for rt in &self.tris {
                let (u0, u1, u2) = (rt.i0 as usize, rt.i1 as usize, rt.i2 as usize);
                let (comp, stretch, ridge, lmin, lmax) =
                    if u0 < num_verts && u1 < num_verts && u2 < num_verts {
                        eval_triangle_strain(
                            rt,
                            posed_positions[u0],
                            posed_positions[u1],
                            posed_positions[u2],
                        )
                    } else {
                        (0.0, 0.0, Vec3::ZERO, 1.0, 1.0)
                    };

                let ridge_w = comp + 1e-4;
                for (local, w) in [(rt.l0, rt.w0), (rt.l1, rt.w1), (rt.l2, rt.w2)] {
                    if let Some(dst) = out.get_mut(local as usize) {
                        accumulate_strain(dst, w, comp, stretch, ridge, ridge_w, lmin, lmax);
                    }
                }
            }
        }

        for dst in out {
            dst.compression = sanitize_f32(dst.compression, 0.0).clamp(0.0, 1.0);
            dst.stretch = sanitize_f32(dst.stretch, 0.0).clamp(0.0, 1.0);
            dst.lambda_min = sanitize_f32(dst.lambda_min, 1.0).max(0.0);
            dst.lambda_max = sanitize_f32(dst.lambda_max, 1.0).max(dst.lambda_min);
            let r2 = dst.ridge_dir.length_squared();
            dst.ridge_dir = if r2 > 1e-24 && r2.is_finite() {
                dst.ridge_dir * (1.0 / r2.sqrt())
            } else {
                Vec3::ZERO
            };
        }
    }

    /// Embosses subtle geometric wrinkle ridges along vertex normals in the ROI.
    ///
    /// Weighted by `((sample.compression - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)^2`.
    pub fn apply_micro_buckling_into(
        &self,
        samples: &[StrainSample],
        positions: &mut [Vec3],
        normals: &[Vec3],
        amplitude_m: f32,
        frequency_rad_m: f32,
        threshold: f32,
    ) {
        let amp = sanitize_f32(amplitude_m, 0.0);
        let freq = sanitize_f32(frequency_rad_m, 0.0);
        let thresh = sanitize_f32(threshold, 0.0).clamp(0.0, 0.9999);
        if amp == 0.0 || freq == 0.0 {
            return;
        }
        let inv_span = 1.0 / (1.0 - thresh);
        let n_roi = self.roi_vertices.len().min(samples.len());
        let n_pos = positions.len();
        let n_nrm = normals.len();

        for i in 0..n_roi {
            let s = samples[i];
            if !s.compression.is_finite() || !s.ridge_dir.is_finite() {
                continue;
            }
            let t = ((s.compression - thresh) * inv_span).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            let v = self.roi_vertices[i] as usize;
            if v >= n_pos || v >= n_nrm {
                continue;
            }
            let p = positions[v];
            if !p.is_finite() {
                continue;
            }
            let n = normals[v].try_normalize().unwrap_or(Vec3::Y);
            // Oscillate perpendicular to the ridge direction in the local tangent plane.
            let wave_dir = n.cross(s.ridge_dir).try_normalize().unwrap_or(Vec3::X);
            let w = t * t;
            let disp = amp * w * (p.dot(wave_dir) * freq).sin();
            if disp.is_finite() {
                positions[v] = p + n * disp;
            }
        }
    }
}

#[inline(always)]
fn accumulate_strain(
    dst: &mut StrainSample,
    w: f32,
    comp: f32,
    stretch: f32,
    ridge: Vec3,
    ridge_w: f32,
    lmin: f32,
    lmax: f32,
) {
    dst.compression += w * comp;
    dst.stretch += w * stretch;
    dst.lambda_min += w * lmin;
    dst.lambda_max += w * lmax;
    let s = w * ridge_w;
    let rw = if dst.ridge_dir.dot(ridge) < 0.0 { -s } else { s };
    dst.ridge_dir += ridge * rw;
}

/// Computes exact 2D Cauchy-Green tensor `C = (Dm^-1)^T * G_posed * Dm^-1`
/// directly from the posed 3D first fundamental form `G_posed = [s1, s2]^T [s1, s2]`,
/// avoiding tangent-frame construction and cross products in the hot loop.
#[inline(always)]
fn eval_triangle_strain(rt: &RestTriangle, q0: Vec3, q1: Vec3, q2: Vec3) -> (f32, f32, Vec3, f32, f32) {
    let s1 = q1 - q0;
    let s2 = q2 - q0;

    let g00 = s1.dot(s1);
    let g01 = s1.dot(s2);
    let g11 = s2.dot(s2);
    let det_g = g00 * g11 - g01 * g01;
    if !det_g.is_finite() || det_g < MIN_DET_G {
        return (0.0, 0.0, Vec3::ZERO, 1.0, 1.0);
    }

    let m00 = rt.dm_inv00;
    let m01 = rt.dm_inv01;
    let m11 = rt.dm_inv11;

    // A = G_posed * Dm^-1
    let a00 = g00 * m00;
    let a01 = g00 * m01 + g01 * m11;
    let a11 = g01 * m01 + g11 * m11;

    // Symmetric right Cauchy-Green tensor C = (Dm^-1)^T * A
    let c00 = m00 * a00;
    let c01 = m00 * a01;
    let c11 = m01 * a01 + m11 * a11;

    let half_trace = 0.5 * (c00 + c11);
    let half_diff = 0.5 * (c00 - c11);
    let radius = (half_diff * half_diff + c01 * c01).sqrt();
    let lambda_max = (half_trace + radius).max(0.0);
    let lambda_min = (half_trace - radius).max(0.0);

    let sigma_min = lambda_min.sqrt();
    let sigma_max = lambda_max.sqrt();
    let compression = (1.0 - sigma_min).clamp(0.0, 1.0);
    let stretch = (sigma_max - 1.0).clamp(0.0, 1.0);

    // Rest-frame max-stretch eigenvector (vx, vy) of C, pushed forward directly
    // into posed 3D space via F_3d = [s1, s2] * Dm^-1.
    let (vx, vy) = if c01.abs() > 1e-12 {
        if c00 >= c11 {
            (lambda_max - c11, c01)
        } else {
            (c01, lambda_max - c00)
        }
    } else if c00 >= c11 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };

    let wx = m00 * vx + m01 * vy;
    let wy = m11 * vy;
    let ridge_raw = s1 * wx + s2 * wy;
    let r2 = ridge_raw.length_squared();
    let ridge_dir = if r2 > 1e-24 && r2.is_finite() {
        ridge_raw * (1.0 / r2.sqrt())
    } else {
        Vec3::ZERO
    };
    (compression, stretch, ridge_dir, lambda_min, lambda_max)
}

// ============================================================================
// 3. Viscoelastic Cheek / Jowl Secondary Dynamics
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct Osc3 {
    pos: Vec3,
    vel: Vec3,
}

impl Osc3 {
    #[inline]
    fn reset(&mut self) {
        self.pos = Vec3::ZERO;
        self.vel = Vec3::ZERO;
    }

    #[inline]
    fn step_implicit(&mut self, h: f32, freq_hz: f32, damping_ratio: f32, accel_ext: Vec3, max_disp: f32) {
        let omega = TAU * freq_hz.max(0.1);
        let k = omega * omega;
        let c = 2.0 * damping_ratio.max(0.0) * omega;
        // Unconditionally stable backward Euler for linear damped harmonic oscillator.
        let denom = 1.0 + c * h + k * h * h;
        let next_vel = (self.vel + (accel_ext - self.pos * k) * h) / denom;
        let next_pos = self.pos + next_vel * h;

        if !next_pos.is_finite() || !next_vel.is_finite() {
            self.reset();
            return;
        }

        self.pos = next_pos;
        self.vel = next_vel;

        let max_d = max_disp.max(0.0);
        if max_d == 0.0 {
            self.reset();
            return;
        }
        let d2 = self.pos.length_squared();
        if d2 > max_d * max_d {
            let d = d2.sqrt();
            let dir = self.pos / d;
            self.pos = dir * max_d;
            let vr = self.vel.dot(dir);
            if vr > 0.0 {
                self.vel -= dir * vr;
            }
        }
    }
}

/// Secondary viscoelastic soft-tissue dynamics for left/right cheeks and submental jowl.
#[derive(Clone, Debug)]
pub struct CheekJiggleDynamics {
    /// Natural undamped frequency in Hz (default `7.5` Hz soft facial tissue).
    pub stiffness_hz: f32,
    /// Damping ratio `zeta` (default `0.48` underdamped viscoelastic recoil).
    pub damping_ratio: f32,
    /// Maximum displacement magnitude clamp in meters (default `0.008 * scale`).
    pub max_disp_m: f32,
    /// Character anatomical scale factor.
    pub scale: f32,
    cheek_l: Osc3,
    cheek_r: Osc3,
    jowl: Osc3,
}

impl CheekJiggleDynamics {
    /// Creates a new viscoelastic cheek/jowl oscillator rig at anatomical `scale`.
    #[must_use]
    pub fn new(scale: f32) -> Self {
        let s = sanitize_f32(scale, 1.0).clamp(0.3, 3.0);
        Self {
            stiffness_hz: 7.5,
            damping_ratio: 0.48,
            max_disp_m: 0.008 * s,
            scale: s,
            cheek_l: Osc3::default(),
            cheek_r: Osc3::default(),
            jowl: Osc3::default(),
        }
    }

    /// Resets all oscillator displacements and velocities to zero.
    pub fn reset(&mut self) {
        self.cheek_l.reset();
        self.cheek_r.reset();
        self.jowl.reset();
    }

    /// Advances all three damped harmonic oscillators by `dt_s`.
    ///
    /// Automatically substeps when `dt_s > 1 / 120` s and safely handles non-finite inputs.
    pub fn step(&mut self, dt_s: f32, head_accel: Vec3, jaw_vel: f32, smile_vel_lr: [f32; 2]) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let dt = dt_s.min(MAX_STEP_DT_S);
        let head_a = sanitize_vec3(head_accel);
        let j_vel = sanitize_f32(jaw_vel, 0.0);
        let sl_vel = sanitize_f32(smile_vel_lr[0], 0.0);
        let sr_vel = sanitize_f32(smile_vel_lr[1], 0.0);

        let freq = sanitize_f32(self.stiffness_hz, 7.5).clamp(0.5, 60.0);
        let zeta = sanitize_f32(self.damping_ratio, 0.48).clamp(0.0, 5.0);
        let max_d = sanitize_f32(self.max_disp_m, 0.008 * self.scale).clamp(0.0, 0.05 * self.scale);
        let s = sanitize_f32(self.scale, 1.0).clamp(0.3, 3.0);

        let steps = (dt / MAX_DYNAMICS_SUBSTEP_S).ceil().clamp(1.0, 64.0) as usize;
        let h = dt / (steps as f32);

        // Inertial lag opposes skull acceleration; muscle velocities inject directional impulses.
        let accel_l = -head_a + vec3(0.08, 0.16, 0.06) * (sl_vel * s);
        let accel_r = -head_a + vec3(-0.08, 0.16, 0.06) * (sr_vel * s);
        let accel_jowl = -head_a * 1.15 + vec3(0.0, -0.22, -0.07) * (j_vel * s);

        let jowl_freq = (freq * 0.82).max(0.5);
        let jowl_zeta = (zeta * 0.92).max(0.0);

        for _ in 0..steps {
            self.cheek_l.step_implicit(h, freq, zeta, accel_l, max_d);
            self.cheek_r.step_implicit(h, freq, zeta, accel_r, max_d);
            self.jowl.step_implicit(h, jowl_freq, jowl_zeta, accel_jowl, max_d);
        }
    }

    /// Returns current 3D displacements as `(cheek_l, cheek_r, jowl)`.
    #[must_use]
    #[inline]
    pub fn offsets(&self) -> (Vec3, Vec3, Vec3) {
        (self.cheek_l.pos, self.cheek_r.pos, self.jowl.pos)
    }

    /// Converts current secondary offsets into three regularized `Grab` Kelvinlets
    /// calibrated so that `eval_kelvinlet(&brush, brush.center) == offset`.
    #[must_use]
    pub fn to_kelvinlets(&self, lm: &FacialLandmarks) -> [KelvinletBrush; 3] {
        let s = sanitize_f32(lm.scale, self.scale).max(0.3);
        let mu = 10_000.0;
        let nu = 0.45;
        let a = 1.0 / (4.0 * PI * mu);
        let b = a / (4.0 * (1.0 - nu));
        let center_gain_base = 1.5 * a - b;

        let make_grab = |center: Vec3, radius: f32, offset: Vec3| {
            let eps = radius.max(MIN_EPS);
            let force = sanitize_vec3(offset) * (eps / center_gain_base);
            KelvinletBrush {
                center: sanitize_vec3(center),
                radius: eps,
                shear_modulus: mu,
                poisson: nu,
                kind: KelvinletKind::Grab { force },
            }
        };

        let cheek_l_center = vec3(
            0.55 * lm.eye_center_l.x + 0.45 * lm.mouth_corner_l.x + 0.014 * s,
            0.40 * lm.eye_center_l.y + 0.60 * lm.mouth_corner_l.y,
            0.55 * lm.nose_tip.z + 0.45 * lm.mouth_corner_l.z - 0.018 * s,
        );
        let cheek_r_center = vec3(
            0.55 * lm.eye_center_r.x + 0.45 * lm.mouth_corner_r.x - 0.014 * s,
            0.40 * lm.eye_center_r.y + 0.60 * lm.mouth_corner_r.y,
            0.55 * lm.nose_tip.z + 0.45 * lm.mouth_corner_r.z - 0.018 * s,
        );
        let jowl_center = vec3(
            0.5 * (lm.mouth_corner_l.x + lm.mouth_corner_r.x),
            lm.chin_y + 0.008 * s,
            0.5 * (lm.mouth_corner_l.z + lm.mouth_corner_r.z) - 0.022 * s,
        );

        let (dl, dr, dj) = self.offsets();
        [
            make_grab(cheek_l_center, 0.036 * s, dl),
            make_grab(cheek_r_center, 0.036 * s, dr),
            make_grab(jowl_center, 0.032 * s, dj),
        ]
    }
}
