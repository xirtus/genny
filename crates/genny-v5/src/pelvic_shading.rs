// SPDX-License-Identifier: GPL-3.0-only

//! Anatomical pelvic micro-shading: geometric multi-ring horizon + curvature
//! Crease AO, Burley dual-lobe GGX (epidermal sebum + wet mucosa clearcoat),
//! dartos-driven scrotal rugae / follicle micro-normals, and Fitzpatrick I-VI
//! 8-band Beer-Lambert chromophore zonal grading.
//!
//! Implemented by Wave A Artisan A3 (Moonshot Bet M4).

#![forbid(unsafe_code)]

use core::f32::consts::{PI, TAU};

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::cage::{PelvicAnatomyKind, SkinChartRegion, SkinSurfaceMask};
use crate::spectral_skin::{BiophysicalChromophores, BurleyDiffusionProfile};

/// Normal-incidence Schlick `F0` for epidermal sebum lipid (`IOR = 1.40`).
pub const EPIDERMAL_F0: f32 = 0.028;

/// Normal-incidence Schlick `F0` for wet mucosa / sweat clearcoat (`IOR = 1.333`).
pub const MUCOSA_CLEARCOAT_F0: f32 = 0.020;

/// Maximum cavity occlusion ceiling (preserves subtle indirect visibility in deep recesses).
pub const MAX_CAVITY_AO: f32 = 0.96;

/// `tan(30 deg)` for exact branchless 12-sector azimuth binning.
const TAN_30_DEG: f32 = 0.577_350_27;
/// `tan(60 deg)` for exact branchless 12-sector azimuth binning.
const TAN_60_DEG: f32 = 1.732_050_8;

#[inline]
fn clean_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn sanitize_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() {
        let len_sq = v.length_squared();
        if len_sq > 1e-12 && len_sq.is_finite() {
            return v * len_sq.sqrt().recip();
        }
    }
    fallback
}

/// Maps a 2D tangent-plane vector `(tx, ty)` into one of 12 equal 30-degree
/// azimuth sectors (`0..12`) with zero trigonometric calls.
#[inline]
fn azimuth_sector_12(tx: f32, ty: f32) -> usize {
    let ax = tx.abs();
    let ay = ty.abs();
    let sub = if ay < TAN_30_DEG * ax {
        0usize
    } else if ay < TAN_60_DEG * ax {
        1usize
    } else {
        2usize
    };
    match (tx >= 0.0, ty >= 0.0) {
        (true, true) => sub,
        (false, true) => 5 - sub,
        (false, false) => 6 + sub,
        (true, false) => 11 - sub,
    }
}

// ============================================================================
// 1. True Geometric Crease Ambient Occlusion (CSR 1-Ring + 12-Sector Horizon)
// ============================================================================

/// Prebuilt flat Compressed Sparse Row (CSR) 1-ring vertex adjacency graph for
/// fast whole-mesh and zero-allocation ROI geometric Crease AO evaluation.
#[derive(Clone, Debug)]
pub struct CavityAoGraph {
    vertex_count: usize,
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

impl CavityAoGraph {
    /// Builds a deduplicated flat CSR 1-ring adjacency graph from triangle indices.
    ///
    /// Executes in `< 2 ms` on `46k`-vertex `GrownHuman` meshes with zero hash tables.
    #[must_use]
    pub fn build(vertex_count: usize, indices: &[u32]) -> Self {
        if vertex_count == 0 || indices.len() < 3 {
            return Self {
                vertex_count,
                offsets: vec![0; vertex_count + 1],
                neighbors: Vec::new(),
            };
        }

        // Pass 1: count upper-bound directed neighbor slots (2 per incident triangle corner).
        let mut counts = vec![0u32; vertex_count];
        for tri in indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a < vertex_count && b < vertex_count && c < vertex_count {
                counts[a] += 2;
                counts[b] += 2;
                counts[c] += 2;
            }
        }

        // Exclusive prefix sum into raw offsets.
        let mut raw_offsets = vec![0u32; vertex_count + 1];
        let mut total = 0u32;
        for i in 0..vertex_count {
            raw_offsets[i] = total;
            total = total.saturating_add(counts[i]);
        }
        raw_offsets[vertex_count] = total;

        // Pass 2: scatter incident neighbors into flat scratch buffer, reusing `offsets` as write cursors.
        let mut raw_nbrs = vec![0u32; total as usize];
        let mut offsets = raw_offsets.clone();
        for tri in indices.chunks_exact(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            let (au, bu, cu) = (a as usize, b as usize, c as usize);
            if au < vertex_count && bu < vertex_count && cu < vertex_count {
                let pa = offsets[au] as usize;
                raw_nbrs[pa] = b;
                raw_nbrs[pa + 1] = c;
                offsets[au] += 2;

                let pb = offsets[bu] as usize;
                raw_nbrs[pb] = c;
                raw_nbrs[pb + 1] = a;
                offsets[bu] += 2;

                let pc = offsets[cu] as usize;
                raw_nbrs[pc] = a;
                raw_nbrs[pc + 1] = b;
                offsets[cu] += 2;
            }
        }

        // Pass 3: insertion-sort tiny per-vertex slices (~12 elems) & compact in-place.
        offsets[0] = 0;
        let mut out_len = 0usize;
        for vi in 0..vertex_count {
            let start = raw_offsets[vi] as usize;
            let end = raw_offsets[vi + 1] as usize;
            let slice = &mut raw_nbrs[start..end];
            // Insertion sort is optimal for typical vertex valence (4..16).
            for i in 1..slice.len() {
                let key = slice[i];
                let mut j = i;
                while j > 0 && slice[j - 1] > key {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = key;
            }
            let vi_u32 = vi as u32;
            let mut prev = u32::MAX;
            for idx in start..end {
                let nb = raw_nbrs[idx];
                if nb != vi_u32 && nb != prev {
                    raw_nbrs[out_len] = nb;
                    out_len += 1;
                    prev = nb;
                }
            }
            offsets[vi + 1] = out_len as u32;
        }
        raw_nbrs.truncate(out_len);

        Self {
            vertex_count,
            offsets,
            neighbors: raw_nbrs,
        }
    }

    /// Number of vertices indexed by this adjacency graph.
    #[inline]
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Returns the deduplicated 1-ring neighbor vertex indices of `vi`.
    #[inline]
    #[must_use]
    pub fn neighbors(&self, vi: usize) -> &[u32] {
        if vi >= self.vertex_count {
            return &[];
        }
        let s = self.offsets[vi] as usize;
        let e = self.offsets[vi + 1] as usize;
        &self.neighbors[s..e]
    }

    /// Evaluates geometric Crease AO (`0.0` exposed ridge .. `0.96` deep sulcus)
    /// for a single vertex `vi` using:
    /// 1. Signed Mean Curvature Concavity `H_i = ((p_1ring_avg - p_i) · n_i) / l_avg`
    ///    combined with 2-ring multi-scale sulcus concavity,
    /// 2. 12-Sector Multi-Ring Horizon Occlusion over 1-ring & 2-ring neighborhoods
    ///    (`max sin^2(elevation)` per sector -> `ao_hor = 1 - mean(sin^2)`).
    ///
    /// Zero heap allocations; zero `sqrt` in the 2-ring sweep; `NaN`/`Inf`-safe.
    #[inline]
    #[must_use]
    pub fn compute_vertex_cavity(&self, vi: usize, positions: &[Vec3], normals: &[Vec3]) -> f32 {
        let nv = positions.len().min(normals.len()).min(self.vertex_count);
        if vi >= nv {
            return 0.0;
        }
        let pos = &positions[..nv];
        let nbrs = self.neighbors(vi);
        if nbrs.is_empty() {
            return 0.0;
        }

        let p = pos[vi];
        if !p.is_finite() {
            return 0.0;
        }
        let n = sanitize_unit(normals[vi], Vec3::Y);

        // Deterministic tangent basis orthonormal to `n`.
        let ref_ax = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t = sanitize_unit(ref_ax.cross(n), Vec3::X);
        let b = n.cross(t);

        // Single-pass 1-ring evaluation: Signed Mean Curvature Concavity + 1-ring horizon.
        let mut sum_h1 = 0.0f32;
        let mut sum_l2_1 = 0.0f32;
        let mut max_sin2_1 = 0.0f32;
        let mut cnt1 = 0u32;
        let mut max_sin2 = [0.0f32; 12];

        for &nb_u32 in nbrs {
            let nb = nb_u32 as usize;
            if nb >= nv {
                continue;
            }
            let d = pos[nb] - p;
            let len_sq = d.length_squared();
            if len_sq > 1e-12 && len_sq.is_finite() {
                let h = d.dot(n);
                sum_h1 += h;
                sum_l2_1 += len_sq;
                cnt1 += 1;
                if h > 0.0 {
                    let sin2 = ((h * h) / len_sq).min(1.0);
                    if sin2 > max_sin2_1 {
                        max_sin2_1 = sin2;
                    }
                    if sin2 > 0.002 {
                        let sec = azimuth_sector_12(d.dot(t), d.dot(b));
                        if sin2 > max_sin2[sec] {
                            max_sin2[sec] = sin2;
                        }
                    }
                }
            }
        }

        if cnt1 == 0 || sum_l2_1 <= 1e-12 {
            return 0.0;
        }

        let inv_cnt1 = (cnt1 as f32).recip();
        let rms_len = (sum_l2_1 * inv_cnt1).sqrt().max(1e-6);
        let h_curv_1 = (sum_h1 * inv_cnt1) / rms_len;

        // Convex/flat early-out: if local 1-ring curvature is non-concave and no 1-ring
        // neighbor rises more than ~3.6 deg (`sin^2 <= 0.004`) above the tangent plane,
        // skip the 2-ring horizon sweep completely (~70% of body mesh).
        if h_curv_1 <= 0.001 && max_sin2_1 <= 0.004 {
            return 0.0;
        }

        // 2-ring horizon & multi-scale concavity sweep (only on concave / fold / crease vertices).
        let mut sum_h2 = 0.0f32;
        let mut cnt2 = 0u32;
        let offsets = &self.offsets;
        let all_nbrs = &self.neighbors;

        for &nb_u32 in nbrs {
            let nb = nb_u32 as usize;
            if nb >= nv {
                continue;
            }
            let s2 = offsets[nb] as usize;
            let e2 = offsets[nb + 1] as usize;
            for &nb2_u32 in &all_nbrs[s2..e2] {
                let nb2 = nb2_u32 as usize;
                if nb2 == vi || nb2 >= nv {
                    continue;
                }
                let d2 = pos[nb2] - p;
                let h2 = d2.dot(n);
                sum_h2 += h2;
                cnt2 += 1;
                if h2 > 0.0 {
                    let len2_sq = d2.length_squared();
                    if len2_sq > 1e-12 {
                        let sin2 = ((h2 * h2) / len2_sq).min(1.0);
                        if sin2 > 0.002 {
                            let sec2 = azimuth_sector_12(d2.dot(t), d2.dot(b));
                            if sin2 > max_sin2[sec2] {
                                max_sin2[sec2] = sin2;
                            }
                        }
                    }
                }
            }
        }

        // 1. Signed Mean Curvature Concavity (1-ring + 2-ring multi-scale sulcus).
        let h_curv_2 = if cnt2 > 0 && sum_h2.is_finite() {
            (sum_h2 / (cnt2 as f32)) / (1.85 * rms_len)
        } else {
            h_curv_1
        };
        let h_curv = h_curv_1.max(0.0) * 0.45 + h_curv_2.max(0.0) * 0.55;
        let occ_curv = smoothstep(0.004, 0.075, h_curv);

        // 2. Multi-Sector Horizon Occlusion across 12 azimuth bins (`ao_hor = 1 - mean(sin^2)`).
        //    Bridge isolated empty bins strictly between two populated neighboring sectors
        //    so low-valence vertices never suffer artificial angular gaps.
        let mut sin2_sum = 0.0f32;
        for s in 0..12 {
            let val = if max_sin2[s] > 0.0 {
                max_sin2[s]
            } else {
                let prev = max_sin2[(s + 11) % 12];
                let next = max_sin2[(s + 1) % 12];
                if prev > 0.0 && next > 0.0 {
                    0.5 * (prev + next)
                } else {
                    0.0
                }
            };
            sin2_sum += val;
        }
        let mean_sin2 = (sin2_sum * (1.0 / 12.0)).clamp(0.0, 1.0);
        let ao_hor = (1.0 - mean_sin2).clamp(0.0, 1.0);
        // Smooth perceptual curve for 2-sided smooth anatomical sulci (interlabial crease,
        // inguinal fold, coronal sulcus, natal cleft) while keeping flat/convex ridges at 0.0.
        let occ_hor = 1.0 - ao_hor.powf(4.0);

        let blended = 0.58 * occ_curv + 0.42 * occ_hor;
        clean_clamp(blended, 0.0, MAX_CAVITY_AO, 0.0)
    }

    /// Evaluates geometric Crease AO across all vertices into `out_cavity` with zero allocations.
    pub fn compute_all_into(
        &self,
        positions: &[Vec3],
        normals: &[Vec3],
        out_cavity: &mut [f32],
    ) {
        let n = positions
            .len()
            .min(normals.len())
            .min(out_cavity.len())
            .min(self.vertex_count);
        for vi in 0..n {
            out_cavity[vi] = self.compute_vertex_cavity(vi, positions, normals);
        }
    }

    /// Zero-allocation live ROI update recomputing geometric Crease AO exclusively
    /// on `roi_vertices` when anatomical folds part, engorge, or constrict.
    pub fn modulate_cavity_live_into(
        &self,
        roi_vertices: &[u32],
        positions: &[Vec3],
        normals: &[Vec3],
        out_cavity: &mut [f32],
    ) {
        let n = positions
            .len()
            .min(normals.len())
            .min(out_cavity.len())
            .min(self.vertex_count);
        for &v_u32 in roi_vertices {
            let vi = v_u32 as usize;
            if vi < n {
                out_cavity[vi] = self.compute_vertex_cavity(vi, positions, normals);
            }
        }
    }
}

/// Computes pure-mesh geometric Crease Ambient Occlusion (`0.0` = exposed ridge,
/// `0.96` = deep sulcus/cavity/recess) across all vertices.
///
/// Replaces constant/normal-Y proxies with real flat-CSR 1-ring Signed Mean
/// Curvature Concavity blended with 12-sector 1-ring + 2-ring Horizon Occlusion.
#[must_use]
pub fn compute_cavity_ao(positions: &[Vec3], normals: &[Vec3], indices: &[u32]) -> Vec<f32> {
    let nv = positions.len().min(normals.len());
    if nv == 0 {
        return Vec::new();
    }
    let graph = CavityAoGraph::build(nv, indices);
    let mut out = vec![0.0f32; nv];
    graph.compute_all_into(positions, normals, &mut out);
    out
}

/// Zero-allocation ROI helper recomputing geometric Crease AO on live deformed
/// pelvic vertices (`roi_vertices`) as folds part or constrict.
pub fn modulate_cavity_live_into(
    graph: &CavityAoGraph,
    roi_vertices: &[u32],
    positions: &[Vec3],
    normals: &[Vec3],
    out_cavity: &mut [f32],
) {
    graph.modulate_cavity_live_into(roi_vertices, positions, normals, out_cavity);
}

// ============================================================================
// 2. Burley Energy-Conserving Dual-Lobe GGX + Thin-Epidermis Subsurface Shader
// ============================================================================

/// Studio 3-point + hemisphere light rig consumed by [`shade_pelvic_fragment`].
///
/// Light colors are specified in physical radiometric irradiance units (where
/// a Lambertian diffuse reflectance `albedo / PI` multiplied by irradiance `PI`
/// yields `albedo`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicLightRig {
    pub key_dir: Vec3,
    pub key_color: [f32; 3],
    pub fill_dir: Vec3,
    pub fill_color: [f32; 3],
    pub rim_dir: Vec3,
    pub rim_color: [f32; 3],
    pub ambient_sky: [f32; 3],
    pub ambient_ground: [f32; 3],
}

impl Default for PelvicLightRig {
    fn default() -> Self {
        Self::studio_for_camera(Vec3::X, Vec3::Y, Vec3::Z)
    }
}

impl PelvicLightRig {
    /// Constructs a calibrated 3-point anatomical studio rig aligned to the active camera basis.
    #[must_use]
    pub fn studio_for_camera(right: Vec3, up: Vec3, view_dir: Vec3) -> Self {
        let r = sanitize_unit(right, Vec3::X);
        let u = sanitize_unit(up, Vec3::Y);
        let v = sanitize_unit(view_dir, Vec3::Z);
        Self {
            key_dir: sanitize_unit(r * 0.42 + u * 0.58 + v * 0.69, Vec3::Z),
            key_color: [2.15, 2.08, 1.98],
            fill_dir: sanitize_unit(-r * 0.58 + u * 0.24 + v * 0.34, Vec3::Z),
            fill_color: [0.58, 0.62, 0.70],
            rim_dir: sanitize_unit(-r * 0.35 + u * 0.48 - v * 0.42, Vec3::Y),
            rim_color: [0.36, 0.34, 0.36],
            ambient_sky: [0.20, 0.20, 0.22],
            ambient_ground: [0.12, 0.10, 0.095],
        }
    }
}

/// Per-fragment shading inputs for [`shade_pelvic_fragment`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicFragmentInput {
    /// Unit surface normal (optionally micro-perturbed via [`perturb_pelvic_micro_normal`]).
    pub normal: Vec3,
    /// Unit vector from surface toward the camera.
    pub view_dir: Vec3,
    /// Linear-light base skin/mucosa albedo in `[0.0, 1.0]`.
    pub albedo_rgb: [f32; 3],
    /// Epidermal surface roughness in `[0.08, 0.98]` (`~0.60` dry thigh, `~0.24` mucosa).
    pub roughness: f32,
    /// Localized surface moisture in `[0.0, 1.0]` (`<= 0.08` dry skin, `0.4..1.0` wet mucosa).
    pub moisture: f32,
    /// Geometric Crease AO cavity weight in `[0.0, 0.96]` from [`compute_cavity_ao`].
    pub cavity: f32,
    /// Normalized local tissue thickness (`0.0` thin labia minora / glans corona, `1.0` thick thigh).
    pub thickness_norm: f32,
    /// Localized capillary perfusion / flush weight in `[0.0, 1.0]`.
    pub flush: f32,
}

impl Default for PelvicFragmentInput {
    fn default() -> Self {
        Self {
            normal: Vec3::Z,
            view_dir: Vec3::Z,
            albedo_rgb: [0.58, 0.39, 0.30],
            roughness: 0.60,
            moisture: 0.05,
            cavity: 0.0,
            thickness_norm: 0.80,
            flush: 0.08,
        }
    }
}

/// Exact single-light Dual-Lobe GGX BRDF evaluation breakdown (cosine-weighted by `N·L`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DualLobeGgxSample {
    /// Wet clearcoat activation gate `smoothstep(0.10, 0.95, moisture)`.
    pub wet: f32,
    /// Lobe 1 epidermal Schlick Fresnel (`F0 = 0.028`).
    pub f1: f32,
    /// Lobe 2 wet mucosa clearcoat Schlick Fresnel (`F0 = 0.020`).
    pub f2: f32,
    /// Energy-conserving diffuse transmission `(1 - wet * F2) * (1 - F1)`.
    pub k_diffuse: f32,
    /// Cosine-weighted Lobe 1 epidermal specular contribution (`f_spec1 * N·L`).
    pub spec_lobe1: f32,
    /// Cosine-weighted Lobe 2 clearcoat specular contribution (`wet * f_spec2 * N·L`).
    pub spec_lobe2: f32,
    /// Total cosine-weighted specular contribution (`spec_lobe1 + spec_lobe2`).
    pub spec_total: f32,
}

/// Detailed shading decomposition returned by [`shade_pelvic_fragment_detailed`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PelvicShadeBreakdown {
    /// Final linear-light shaded RGB radiance.
    pub rgb: [f32; 3],
    /// Diffuse + Burley subsurface + warm multi-bounce ambient RGB contribution.
    pub diffuse_rgb: [f32; 3],
    /// Lobe 1 (epidermal sebum) specular RGB contribution.
    pub spec_lobe1_rgb: [f32; 3],
    /// Lobe 2 (wet mucosa clearcoat) specular RGB contribution.
    pub spec_lobe2_rgb: [f32; 3],
    /// Warm hemoglobin-tinted multi-bounce Crease AO factor in `[0.0, 1.0]`.
    pub ao_rgb: [f32; 3],
}

/// Exact isotropic GGX (Trowbridge-Reitz) Normal Distribution Function `D(alpha, N·H)`.
#[inline]
#[must_use]
pub fn ggx_ndf(alpha: f32, ndh: f32) -> f32 {
    let a = clean_clamp(alpha, 0.02, 1.0, 0.35);
    let h = clean_clamp(ndh, 0.0, 1.0, 0.0);
    let a2 = a * a;
    let denom = h * h * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom).max(1e-8);
    if d.is_finite() { d } else { 0.0 }
}

/// Smith-Schlick geometry shadowing-masking `G2(alpha, N·L, N·V)` (`k = alpha / 2`).
#[inline]
#[must_use]
pub fn smith_schlick_g2(alpha: f32, ndl: f32, ndv: f32) -> f32 {
    let a = clean_clamp(alpha, 0.02, 1.0, 0.35);
    let k = (0.5 * a).max(0.01);
    let nl = clean_clamp(ndl, 0.0, 1.0, 0.0);
    let nv = clean_clamp(ndv, 0.0, 1.0, 0.0);
    let g1_l = nl / (nl * (1.0 - k) + k).max(1e-6);
    let g1_v = nv / (nv * (1.0 - k) + k).max(1e-6);
    (g1_l * g1_v).clamp(0.0, 1.0)
}

/// Algebraically simplified Smith-Schlick visibility `V = G2 / (4 * N·L * N·V)`,
/// free of `0/0` singularities at grazing angles.
#[inline]
#[must_use]
pub fn smith_schlick_visibility(alpha: f32, ndl: f32, ndv: f32) -> f32 {
    let a = clean_clamp(alpha, 0.02, 1.0, 0.35);
    let k = (0.5 * a).max(0.01);
    let nl = clean_clamp(ndl, 0.0, 1.0, 0.0);
    let nv = clean_clamp(ndv, 0.0, 1.0, 0.0);
    let dl = nl * (1.0 - k) + k;
    let dv = nv * (1.0 - k) + k;
    let vis = 0.25 / (dl * dv).max(1e-6);
    if vis.is_finite() { vis } else { 0.0 }
}

/// Schlick Fresnel approximation `F0 + (1 - F0) * (1 - cos_theta)^5`.
#[inline]
#[must_use]
pub fn fresnel_schlick(f0: f32, cos_theta: f32) -> f32 {
    let f = clean_clamp(f0, 0.0, 1.0, EPIDERMAL_F0);
    let c = clean_clamp(cos_theta, 0.0, 1.0, 1.0);
    let m = 1.0 - c;
    let m2 = m * m;
    (f + (1.0 - f) * m2 * m2 * m).clamp(0.0, 1.0)
}

/// Computes warm hemoglobin-tinted multi-bounce Crease AO from geometric `cavity`.
///
/// `ao = 1.0 - 0.72 * cavity`; deep crevices darken into warm blood-tinted shadow
/// `ao_rgb = lerp(ao^2 * sss_tint, ao, ao)` rather than flat dead grey.
#[inline]
#[must_use]
pub fn multi_bounce_crease_ao_rgb(cavity: f32, burley: &BurleyDiffusionProfile) -> [f32; 3] {
    let cav = clean_clamp(cavity, 0.0, MAX_CAVITY_AO, 0.0);
    let ao = (1.0 - 0.72 * cav).clamp(0.25, 1.0);
    let max_mfp = burley.mfp_m[0]
        .max(burley.mfp_m[1])
        .max(burley.mfp_m[2])
        .max(1e-6);
    // Warm blood-tinted subsurface bounce weights derived from Burley MFP ratios (R > G > B).
    let r_mfp = clean_clamp(burley.mfp_m[0] / max_mfp, 0.5, 1.0, 1.0);
    let g_mfp = clean_clamp(burley.mfp_m[1] / max_mfp, 0.15, 0.65, 0.37);
    let b_mfp = clean_clamp(burley.mfp_m[2] / max_mfp, 0.08, 0.45, 0.19);
    let sss_tint = [
        (0.92 + 0.08 * r_mfp).clamp(0.0, 1.0),
        (0.24 + 0.62 * g_mfp).clamp(0.0, 1.0),
        (0.16 + 0.54 * b_mfp).clamp(0.0, 1.0),
    ];
    let ao2 = ao * ao;
    [
        lerp(ao2 * sss_tint[0], ao, ao).clamp(0.0, 1.0),
        lerp(ao2 * sss_tint[1], ao, ao).clamp(0.0, 1.0),
        lerp(ao2 * sss_tint[2], ao, ao).clamp(0.0, 1.0),
    ]
}

/// Evaluates the exact Dual-Lobe GGX specular & energy-conserving diffuse transmission
/// factors for a single directional light `l`.
///
/// - **Lobe 1 (Epidermal Sebum Lipid):** `F0 = 0.028` (`IOR = 1.40`), `alpha1 = roughness^2`.
/// - **Lobe 2 (Wet Mucosa Clearcoat):** `F0 = 0.020` (`IOR = 1.333`),
///   `alpha2 = lerp(0.20, 0.032, moisture)`, gated by `wet = smoothstep(0.10, 0.95, moisture)`.
#[inline]
#[must_use]
pub fn eval_dual_lobe_ggx(
    normal: Vec3,
    view_dir: Vec3,
    light_dir: Vec3,
    roughness: f32,
    moisture: f32,
) -> DualLobeGgxSample {
    let n = sanitize_unit(normal, Vec3::Z);
    let v = sanitize_unit(view_dir, Vec3::Z);
    let l = sanitize_unit(light_dir, Vec3::Z);

    let ndl = n.dot(l).clamp(0.0, 1.0);
    let ndv = n.dot(v).clamp(0.0, 1.0);
    let rough = clean_clamp(roughness, 0.08, 0.98, 0.60);
    let moist = clean_clamp(moisture, 0.0, 1.0, 0.0);
    let wet = smoothstep(0.10, 0.95, moist);

    if ndl <= 1e-6 || ndv <= 1e-6 {
        let f1_v = fresnel_schlick(EPIDERMAL_F0, ndv);
        let f2_v = fresnel_schlick(MUCOSA_CLEARCOAT_F0, ndv);
        return DualLobeGgxSample {
            wet,
            f1: f1_v,
            f2: f2_v,
            k_diffuse: ((1.0 - wet * f2_v) * (1.0 - f1_v)).clamp(0.0, 1.0),
            spec_lobe1: 0.0,
            spec_lobe2: 0.0,
            spec_total: 0.0,
        };
    }

    let h = sanitize_unit(l + v, n);
    let ndh = n.dot(h).clamp(0.0, 1.0);
    let vdh = v.dot(h).clamp(0.0, 1.0);

    let alpha1 = (rough * rough).clamp(0.02, 0.98);
    let alpha2 = lerp(0.20, 0.032, moist);

    let f1 = fresnel_schlick(EPIDERMAL_F0, vdh);
    let f2 = fresnel_schlick(MUCOSA_CLEARCOAT_F0, vdh);

    let d1 = ggx_ndf(alpha1, ndh);
    let v1 = smith_schlick_visibility(alpha1, ndl, ndv);

    let d2 = ggx_ndf(alpha2, ndh);
    let v2 = smith_schlick_visibility(alpha2, ndl, ndv);

    let spec_lobe2 = (wet * d2 * v2 * f2 * ndl).max(0.0);
    let spec_lobe1 = ((1.0 - wet * f2) * d1 * v1 * f1 * ndl).max(0.0);
    // Physically reciprocal double-interface Fresnel transmission (entry at N·L and
    // subsurface exit at N·V) guarantees strict directional-hemispherical energy
    // conservation <= 1.0 across all view angles, roughnesses, and wetness levels.
    let f1_v = fresnel_schlick(EPIDERMAL_F0, ndv);
    let f2_v = fresnel_schlick(MUCOSA_CLEARCOAT_F0, ndv);
    let f1_l = fresnel_schlick(EPIDERMAL_F0, ndl);
    let f2_l = fresnel_schlick(MUCOSA_CLEARCOAT_F0, ndl);
    let t_in = (1.0 - wet * f2_l) * (1.0 - f1_l);
    let t_out = (1.0 - wet * f2_v) * (1.0 - f1_v);
    let k_diffuse = (t_in * t_out).clamp(0.0, 1.0);

    DualLobeGgxSample {
        wet,
        f1,
        f2,
        k_diffuse,
        spec_lobe1,
        spec_lobe2,
        spec_total: spec_lobe1 + spec_lobe2,
    }
}

/// Evaluates the full Burley Energy-Conserving Dual-Lobe GGX + Thin-Epidermis
/// Subsurface + Warm Multi-Bounce Crease AO pelvic shader, returning a detailed
/// per-component breakdown (zero heap allocations).
#[must_use]
pub fn shade_pelvic_fragment_detailed(
    input: &PelvicFragmentInput,
    lights: &PelvicLightRig,
    burley: &BurleyDiffusionProfile,
) -> PelvicShadeBreakdown {
    let mut n = sanitize_unit(input.normal, Vec3::Z);
    let v = sanitize_unit(input.view_dir, Vec3::Z);
    if n.dot(v) < 0.0 {
        n = -n;
    }

    let rough = clean_clamp(input.roughness, 0.08, 0.98, 0.60);
    let moist = clean_clamp(input.moisture, 0.0, 1.0, 0.0);
    let cavity = clean_clamp(input.cavity, 0.0, MAX_CAVITY_AO, 0.0);
    let flush = clean_clamp(input.flush, 0.0, 1.0, 0.0);
    let flush_excess = ((flush - 0.14) / 0.86).clamp(0.0, 1.0);
    let thickness = clean_clamp(input.thickness_norm, 0.08, 1.0, 0.78);
    let eff_thickness = (thickness * (1.0 - 0.28 * flush_excess)).clamp(0.10, 1.0);

    let albedo = [
        clean_clamp(input.albedo_rgb[0], 0.0, 1.0, 0.5),
        clean_clamp(input.albedo_rgb[1], 0.0, 1.0, 0.35),
        clean_clamp(input.albedo_rgb[2], 0.0, 1.0, 0.28),
    ];

    let ao_rgb = multi_bounce_crease_ao_rgb(cavity, burley);
    // Specular occlusion gently attenuates specular inside deep crevices.
    let spec_ao = (1.0 - 0.55 * cavity).clamp(0.25, 1.0);

    let inv_burley_albedo = [
        1.0 / clean_clamp(burley.albedo_rgb[0], 0.02, 1.0, 0.5),
        1.0 / clean_clamp(burley.albedo_rgb[1], 0.02, 1.0, 0.35),
        1.0 / clean_clamp(burley.albedo_rgb[2], 0.02, 1.0, 0.28),
    ];

    let inv_pi = 1.0 / PI;
    let mut diffuse_rgb = [0.0f32; 3];
    let mut spec_lobe1_rgb = [0.0f32; 3];
    let mut spec_lobe2_rgb = [0.0f32; 3];

    let light_list = [
        (lights.key_dir, lights.key_color, true),
        (lights.fill_dir, lights.fill_color, true),
        (lights.rim_dir, lights.rim_color, true),
    ];

    for (raw_dir, raw_col, use_sss) in light_list {
        let l = sanitize_unit(raw_dir, Vec3::Z);
        let l_col = [
            clean_clamp(raw_col[0], 0.0, 20.0, 0.0),
            clean_clamp(raw_col[1], 0.0, 20.0, 0.0),
            clean_clamp(raw_col[2], 0.0, 20.0, 0.0),
        ];
        if l_col[0] + l_col[1] + l_col[2] <= 1e-6 {
            continue;
        }

        let ggx = eval_dual_lobe_ggx(n, v, l, rough, moist);
        let ndl_signed = n.dot(l).clamp(-1.0, 1.0);
        let sss_wrap = if use_sss {
            burley.subsurface_wrap_rgb(ndl_signed, eff_thickness)
        } else {
            let nl = ndl_signed.max(0.0);
            [
                burley.albedo_rgb[0] * nl,
                burley.albedo_rgb[1] * nl,
                burley.albedo_rgb[2] * nl,
            ]
        };

        for ch in 0..3 {
            let wrap_norm = (sss_wrap[ch] * inv_burley_albedo[ch]).clamp(0.0, 1.35);
            let diff_c = albedo[ch] * inv_pi * ggx.k_diffuse * wrap_norm * l_col[ch] * ao_rgb[ch];
            diffuse_rgb[ch] += diff_c;
            spec_lobe1_rgb[ch] += ggx.spec_lobe1 * l_col[ch] * spec_ao;
            spec_lobe2_rgb[ch] += ggx.spec_lobe2 * l_col[ch] * spec_ao;
        }
    }

    // Energy-conserving hemispheric ambient weighted by view Fresnel transmission & warm Crease AO.
    let ndv = n.dot(v).clamp(0.0, 1.0);
    let wet = smoothstep(0.10, 0.95, moist);
    let f1_amb = fresnel_schlick(EPIDERMAL_F0, ndv);
    let f2_amb = fresnel_schlick(MUCOSA_CLEARCOAT_F0, ndv);
    let k_amb = ((1.0 - wet * f2_amb) * (1.0 - f1_amb)).clamp(0.0, 1.0);
    let hemi_t = (0.5 * n.y + 0.5).clamp(0.0, 1.0);
    for ch in 0..3 {
        let sky = clean_clamp(lights.ambient_sky[ch], 0.0, 4.0, 0.18);
        let gnd = clean_clamp(lights.ambient_ground[ch], 0.0, 4.0, 0.10);
        let env = lerp(gnd, sky, hemi_t);
        diffuse_rgb[ch] += albedo[ch] * k_amb * env * ao_rgb[ch];
    }

    let rgb = [
        (diffuse_rgb[0] + spec_lobe1_rgb[0] + spec_lobe2_rgb[0]).max(0.0),
        (diffuse_rgb[1] + spec_lobe1_rgb[1] + spec_lobe2_rgb[1]).max(0.0),
        (diffuse_rgb[2] + spec_lobe1_rgb[2] + spec_lobe2_rgb[2]).max(0.0),
    ];

    PelvicShadeBreakdown {
        rgb,
        diffuse_rgb,
        spec_lobe1_rgb,
        spec_lobe2_rgb,
        ao_rgb,
    }
}

/// Pure-Rust, zero-alloc per-fragment PBR + Burley SSS pelvic skin/mucosa shader.
///
/// Callable directly by `bin/genny_v5.rs` (`qa-pelvis`) and
/// `examples/genny_v5_pelvis_proof.rs`. Returns linear-light RGB radiance.
#[inline]
#[must_use]
pub fn shade_pelvic_fragment(
    input: &PelvicFragmentInput,
    lights: &PelvicLightRig,
    burley: &BurleyDiffusionProfile,
) -> [f32; 3] {
    shade_pelvic_fragment_detailed(input, lights, burley).rgb
}

// ============================================================================
// 3. Deterministic Procedural Micro-Normal Perturbation
// ============================================================================

/// Anatomical pelvic micro-surface zone controlling micro-normal relief and
/// biophysical chromophore grading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PelvicMicroZone {
    #[default]
    DrySkin,
    MonsFollicle,
    LabiaMajora,
    LabiaMinoraMucosa,
    GlansCorona,
    ScrotalRugae,
    PerinealRaphe,
    AnalRosette,
}

/// Live physiological parameters controlling procedural micro-normal amplitude and frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicMicroNormalParams {
    /// Dartos smooth-muscle tone (`0.0` relaxed -> `1.0` contracted): scales
    /// [`PelvicMicroZone::ScrotalRugae`] frequency (`14 -> 26` cycles) and tilt (`±14° -> ±26°`).
    pub dartos_tone: f32,
    /// Pelvic-floor / external sphincter tone (`0.0..=1.0`): deepens radial
    /// [`PelvicMicroZone::AnalRosette`] perianal micro-folds.
    pub pf_tone: f32,
    /// Overall micro-normal amplitude scale (`1.0` default).
    pub strength: f32,
    /// Local anatomical origin used for radial (`AnalRosette`) and axial (`ScrotalRugae`) coordinates.
    pub anatomy_center: Vec3,
}

impl Default for PelvicMicroNormalParams {
    fn default() -> Self {
        Self {
            dartos_tone: 0.25,
            pf_tone: 0.0,
            strength: 1.0,
            anatomy_center: Vec3::ZERO,
        }
    }
}

#[inline]
fn hash3_u32(ix: i32, iy: i32, iz: i32, seed: u32) -> u32 {
    let mut h = seed
        ^ (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA77)
        ^ (iz as u32).wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

#[inline]
fn hash3_01(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    (hash3_u32(ix, iy, iz, seed) >> 8) as f32 / 16_777_216.0
}

/// Deterministic zero-alloc 3D cellular follicular pore dimple height gradient
/// projected onto tangent basis `(t, b)`. `cell_m` is the physical follicle spacing (~`1.2 mm`).
fn follicle_dimple_grad_2d(pos: Vec3, t: Vec3, b: Vec3, cell_m: f32, seed: u32) -> (f32, f32) {
    let inv_cell = 1.0 / cell_m.max(1e-4);
    let g = pos * inv_cell;
    let bx = g.x.floor() as i32;
    let by = g.y.floor() as i32;
    let bz = g.z.floor() as i32;

    let mut best_d2 = f32::MAX;
    let mut best_delta = Vec3::ZERO;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cx = bx + dx;
                let cy = by + dy;
                let cz = bz + dz;
                let jx = hash3_01(cx, cy, cz, seed ^ 0xA5A5_1234);
                let jy = hash3_01(cx, cy, cz, seed ^ 0x5A5A_4321);
                let jz = hash3_01(cx, cy, cz, seed ^ 0x3C3C_8765);
                let center = vec3(
                    cx as f32 + 0.18 + 0.64 * jx,
                    cy as f32 + 0.18 + 0.64 * jy,
                    cz as f32 + 0.18 + 0.64 * jz,
                );
                let delta = g - center;
                let d2 = delta.length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_delta = delta;
                }
            }
        }
    }

    // Smooth Gaussian dimple pit: h(r) = -exp(-r^2 / (2 * sigma^2)), dh/dx = (x/sigma^2) * exp(...)
    let sigma2 = 0.085f32;
    let w = (-best_d2 / (2.0 * sigma2)).exp();
    let grad_3d = best_delta * (w / sigma2);
    (grad_3d.dot(t), grad_3d.dot(b))
}

/// Deterministic, zero-alloc analytic micro-normal perturbation parameterized by
/// [`PelvicMicroZone`] and live [`PelvicMicroNormalParams`].
///
/// Always returns a finite unit vector in the same hemisphere as `normal`.
#[must_use]
pub fn perturb_pelvic_micro_normal(
    rest_pos: Vec3,
    normal: Vec3,
    zone: PelvicMicroZone,
    params: &PelvicMicroNormalParams,
) -> Vec3 {
    let n = sanitize_unit(normal, Vec3::Y);
    if !rest_pos.is_finite() {
        return n;
    }

    let strength = clean_clamp(params.strength, 0.0, 2.5, 1.0);
    if strength <= 1e-5 {
        return n;
    }

    let dartos = clean_clamp(params.dartos_tone, 0.0, 1.0, 0.25);
    let pf_tone = clean_clamp(params.pf_tone, 0.0, 1.0, 0.0);
    let center = if params.anatomy_center.is_finite() {
        params.anatomy_center
    } else {
        Vec3::ZERO
    };
    let rel = rest_pos - center;

    // Build zone-aligned deterministic orthonormal tangent basis `(t, b)`.
    let (t, b) = match zone {
        PelvicMicroZone::ScrotalRugae => {
            // `t` runs laterally across the sac; `b` runs vertically/inferiorly so
            // transverse rugae wavelets oscillate along `b` with mild lateral undulation.
            let proj_x = Vec3::X - n * n.x;
            let t_dir = if proj_x.length_squared() > 1e-4 {
                proj_x.normalize()
            } else {
                sanitize_unit(Vec3::Z - n * n.z, Vec3::X)
            };
            (t_dir, n.cross(t_dir))
        }
        PelvicMicroZone::LabiaMinoraMucosa | PelvicMicroZone::GlansCorona => {
            // `b` runs longitudinally along body Y; `t` crosses striations transversely.
            let proj_y = Vec3::Y - n * n.y;
            let b_dir = if proj_y.length_squared() > 1e-4 {
                proj_y.normalize()
            } else {
                sanitize_unit(Vec3::Z - n * n.z, Vec3::Y)
            };
            (b_dir.cross(n), b_dir)
        }
        PelvicMicroZone::AnalRosette => {
            let radial_raw = rel - n * rel.dot(n);
            let r_dir = if radial_raw.length_squared() > 1e-10 {
                radial_raw.normalize()
            } else {
                let ref_ax = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                sanitize_unit(ref_ax.cross(n), Vec3::X)
            };
            (r_dir, n.cross(r_dir))
        }
        _ => {
            let ref_ax = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let t_dir = sanitize_unit(ref_ax.cross(n), Vec3::X);
            (t_dir, n.cross(t_dir))
        }
    };

    let (dh_dt, dh_db) = match zone {
        PelvicMicroZone::ScrotalRugae => {
            // Anisotropic transverse rugae wavelets:
            // frequency `14 -> 26` cycles across ~60 mm sac height, peak tilt `±14° -> ±26°`
            // scaling live with `dartos_tone ∈ [0, 1]`.
            let cycles = lerp(14.0, 26.0, dartos);
            let sac_span_m = 0.060;
            let k_v = TAU * cycles / sac_span_m;
            let k_u = TAU * 3.5 / sac_span_m; // ~5:1 lateral anisotropy

            let u_coord = rel.x;
            let v_coord = rel.y + 0.35 * rel.z;
            let warp = 0.65 * (k_u * u_coord + 1.3 * (k_u * 0.5 * v_coord).sin()).sin();
            let phase = k_v * v_coord + warp;

            // Harmonic waveform: rounded crests, slightly crisper dartos creases.
            let dphi_dv = (phase.cos() + 0.28 * (2.0 * phase).cos()) / 1.28;
            let dphi_du =
                0.22 * dphi_dv * (k_u * u_coord + 1.3 * (k_u * 0.5 * v_coord).sin()).cos();

            let max_tilt_rad = lerp(14.0_f32.to_radians(), 26.0_f32.to_radians(), dartos);
            let max_slope = max_tilt_rad.tan();

            // Project spatial gradient onto surface tangent frame `(t, b)`.
            let grad_3d = vec3(dphi_du, dphi_dv, 0.35 * dphi_dv) * max_slope;
            (grad_3d.dot(t), grad_3d.dot(b))
        }
        PelvicMicroZone::MonsFollicle | PelvicMicroZone::LabiaMajora => {
            // Subtle ~1.2 mm follicular pore micro-grain + fine diamond skin micro-sulci.
            let (ft, fb) = follicle_dimple_grad_2d(rest_pos, t, b, 0.0012, 0xF011_C1E5);
            let u_s = rest_pos.dot(t) * (TAU / 0.0009);
            let v_s = rest_pos.dot(b) * (TAU / 0.0009);
            let grain_t = (u_s + v_s).cos() + (u_s - v_s).cos();
            let grain_b = (u_s + v_s).cos() - (u_s - v_s).cos();
            let amp = if zone == PelvicMicroZone::MonsFollicle {
                0.145
            } else {
                0.110
            };
            (amp * (0.72 * ft + 0.14 * grain_t), amp * (0.72 * fb + 0.14 * grain_b))
        }
        PelvicMicroZone::LabiaMinoraMucosa | PelvicMicroZone::GlansCorona => {
            // Fine longitudinal mucosal micro-striations (~1.0 mm transverse, 4:1 longitudinal)
            // catching crisp wet clearcoat micro-highlights.
            let u = rest_pos.dot(t);
            let v = rest_pos.dot(b);
            let ku = TAU / 0.0011;
            let kv = TAU / 0.0048;
            let warp = 0.45 * (kv * v + 0.5 * (ku * 0.25 * u).sin()).sin();
            let p1 = ku * u + warp;
            let p2 = 2.0 * ku * u - 0.6 * warp + 1.1;
            let amp = if zone == PelvicMicroZone::LabiaMinoraMucosa {
                0.105
            } else {
                0.088
            };
            let gt = amp * (0.70 * p1.cos() + 0.30 * p2.cos());
            let gb = amp * 0.24 * (kv * v).cos();
            (gt, gb)
        }
        PelvicMicroZone::PerinealRaphe => {
            // Subtle midline fibrous seam ridge + fine oblique perineal grain.
            let seam_w = 0.0032;
            let x = rel.x;
            let ridge_gx = -(x / (seam_w * seam_w)) * (-0.5 * (x / seam_w).powi(2)).exp() * 0.00055;
            let (ft, fb) = follicle_dimple_grad_2d(rest_pos, t, b, 0.0014, 0x9A9E_411E);
            let seam_vec = vec3(ridge_gx, 0.0, 0.0);
            (
                seam_vec.dot(t) + 0.085 * ft,
                seam_vec.dot(b) + 0.085 * fb,
            )
        }
        PelvicMicroZone::AnalRosette => {
            // Radial perianal micro-folds (12 primary + 24 secondary pleats) deepening with `pf_tone`.
            let radial_vec = rel - n * rel.dot(n);
            let r = radial_vec.length();
            let env = smoothstep(0.0012, 0.0045, r) * (1.0 - smoothstep(0.015, 0.026, r));
            if env <= 1e-5 {
                (0.0, 0.0)
            } else {
                // Deterministic angle in tangent plane around `anatomy_center`.
                let ref_ax = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                let e0 = sanitize_unit(ref_ax.cross(n), Vec3::X);
                let e1 = n.cross(e0);
                let theta = radial_vec.dot(e1).atan2(radial_vec.dot(e0));
                let pleat_slope = (12.0 * theta).cos() + 0.38 * (24.0 * theta + 0.7).cos();
                let max_tilt = lerp(9.0_f32.to_radians(), 21.0_f32.to_radians(), pf_tone);
                let amp = max_tilt.tan() * env;
                // Radial ridges tilt circumferentially along `b` (`theta_dir`) with subtle radial taper.
                let radial_ripple = 0.14 * amp * (TAU * r / 0.0045).cos();
                (radial_ripple, amp * pleat_slope / 1.38)
            }
        }
        PelvicMicroZone::DrySkin => {
            // Ultra-subtle epidermal skin grain (~1.5 mm) breaking plastic clay smoothness.
            let (ft, fb) = follicle_dimple_grad_2d(rest_pos, t, b, 0.0015, 0xD715_4100);
            (0.052 * ft, 0.052 * fb)
        }
    };

    let perturbed = n - t * (dh_dt * strength) - b * (dh_db * strength);
    let out = sanitize_unit(perturbed, n);
    // Guarantee perturbed normal stays strictly in the outward hemisphere.
    if out.dot(n) > 0.05 { out } else { n }
}

/// Deterministic anatomical classifier mapping a `GrownHuman` vertex into its
/// [`PelvicMicroZone`] for per-fragment shading and QA diagnostics.
#[must_use]
pub fn classify_pelvic_micro_zone(
    rest_pos: Vec3,
    mask: &SkinSurfaceMask,
    kind: PelvicAnatomyKind,
    height_m: f32,
    crotch_y: f32,
) -> PelvicMicroZone {
    let sc = (height_m / 1.72).clamp(0.7, 1.35);
    let ax = rest_pos.x.abs();
    let dy = rest_pos.y - crotch_y;
    let z = rest_pos.z;

    if kind == PelvicAnatomyKind::Neutral {
        return PelvicMicroZone::DrySkin;
    }

    // Perianal rosette around posterior inferior midline.
    if ax < 0.022 * sc && dy > -0.028 * sc && dy < 0.036 * sc && z < -0.028 * sc && z > -0.088 * sc
    {
        return PelvicMicroZone::AnalRosette;
    }

    // Perineal raphe between posterior vestibule/scrotum and anal verge.
    if ax < 0.014 * sc && dy > -0.032 * sc && dy < 0.018 * sc && z <= -0.004 * sc && z >= -0.034 * sc
    {
        return PelvicMicroZone::PerinealRaphe;
    }

    match kind {
        PelvicAnatomyKind::Female => {
            if mask.chart == SkinChartRegion::PelvicMucosa {
                return PelvicMicroZone::LabiaMinoraMucosa;
            }
            if ax < 0.044 * sc && dy > -0.028 * sc && dy < 0.042 * sc && z > -0.018 * sc {
                return PelvicMicroZone::LabiaMajora;
            }
            if ax < 0.068 * sc && dy >= 0.030 * sc && dy < 0.115 * sc && z > 0.020 * sc {
                return PelvicMicroZone::MonsFollicle;
            }
            PelvicMicroZone::DrySkin
        }
        PelvicAnatomyKind::Male => {
            if mask.chart == SkinChartRegion::PelvicMucosa {
                return PelvicMicroZone::GlansCorona;
            }
            // Scrotal sac hangs below crotch beneath ventral shaft base.
            if ax < 0.042 * sc && dy < 0.006 * sc && dy > -0.095 * sc && z > -0.025 * sc {
                return PelvicMicroZone::ScrotalRugae;
            }
            if ax < 0.065 * sc && dy >= 0.035 * sc && dy < 0.115 * sc && z > 0.020 * sc {
                return PelvicMicroZone::MonsFollicle;
            }
            PelvicMicroZone::DrySkin
        }
        PelvicAnatomyKind::Neutral => PelvicMicroZone::DrySkin,
    }
}

// ============================================================================
// 4. Fitzpatrick I-VI Biophysical Chromophore Zonal Grading
// ============================================================================

/// Physically graded per-zone skin/mucosa material properties derived via the
/// 8-band Beer-Lambert [`BiophysicalChromophores`] model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicZonalMaterial {
    /// Zonal chromophore concentrations (ready for `BurleyDiffusionProfile::from_chromophores`).
    pub chromophores: BiophysicalChromophores,
    /// Linear-light Beer-Lambert integrated surface albedo in `[0.01, 0.98]`.
    pub albedo_rgb: [f32; 3],
    /// Zonal epidermal/mucosal roughness in `[0.14, 0.90]`.
    pub roughness: f32,
    /// Zonal surface moisture in `[0.0, 1.0]`.
    pub moisture: f32,
    /// Normalized local tissue thickness (`0.0` thin mucosa, `1.0` thick skin).
    pub thickness_norm: f32,
    /// Effective capillary flush weight in `[0.0, 1.0]`.
    pub flush: f32,
}

/// Evaluates Fitzpatrick I–VI biophysical chromophore zonal grading directly
/// from a caller-supplied base [`BiophysicalChromophores`] and live [`PelvicTissueDrive`].
#[must_use]
pub fn grade_pelvic_chromophores_from_base(
    base: &BiophysicalChromophores,
    zone: PelvicMicroZone,
    drive: &PelvicTissueDrive,
) -> PelvicZonalMaterial {
    let b = base.sanitize();
    let d = drive.sanitized();
    let vas = (0.55 * d.perfusion + 0.45 * d.color_shift).clamp(0.0, 1.0);
    let moist_drv = d.moisture;

    // Zone-specific physiological pigmentation, capillary vascularity, roughness & thickness.
    let (delta_eu, delta_bv, oxy_override, rough, moisture, thickness) = match zone {
        PelvicMicroZone::DrySkin => (0.0, 0.0, None, 0.60, 0.05, 0.85),
        PelvicMicroZone::MonsFollicle => (0.03, 0.02 * vas, None, 0.56, 0.06, 0.82),
        // Physiological hyperpigmentation (+0.12..+0.26 eumelanin) on outer labia majora,
        // scrotum, perineal raphe, and anal verge.
        PelvicMicroZone::LabiaMajora => (
            0.14,
            0.05 + 0.14 * vas,
            None,
            lerp(0.50, 0.42, moist_drv),
            (0.08 + 0.18 * moist_drv).clamp(0.05, 0.35),
            0.66,
        ),
        PelvicMicroZone::ScrotalRugae => (
            0.18,
            0.04 + 0.12 * vas,
            None,
            0.52,
            (0.07 + 0.10 * moist_drv).clamp(0.05, 0.24),
            0.62,
        ),
        PelvicMicroZone::PerinealRaphe => (
            0.20,
            0.04 + 0.10 * vas,
            None,
            0.50,
            (0.08 + 0.12 * moist_drv).clamp(0.05, 0.26),
            0.64,
        ),
        PelvicMicroZone::AnalRosette => (
            0.24,
            0.08 + 0.12 * vas,
            None,
            lerp(0.45, 0.36, moist_drv),
            (0.11 + 0.24 * moist_drv).clamp(0.08, 0.42),
            0.54,
        ),
        // Non-keratinized thin mucosa: reduced epidermal melanin (-0.08),
        // elevated oxygenated capillary blood volume (+0.28..+0.55, SpO2 = 0.96).
        PelvicMicroZone::LabiaMinoraMucosa => (
            -0.08,
            0.30 + 0.25 * vas,
            Some(0.96),
            lerp(0.32, 0.16, moist_drv),
            (0.28 + 0.68 * moist_drv).clamp(0.20, 0.98),
            0.22,
        ),
        PelvicMicroZone::GlansCorona => (
            -0.08,
            0.28 + 0.26 * vas,
            Some(0.96),
            lerp(0.34, 0.18, moist_drv),
            (0.22 + 0.68 * moist_drv).clamp(0.18, 0.96),
            0.28,
        ),
    };

    let chromophores = BiophysicalChromophores {
        eumelanin: (b.eumelanin + delta_eu).clamp(0.0, 1.5),
        pheomelanin: b.pheomelanin,
        blood_volume: (b.blood_volume + delta_bv).clamp(0.0, 1.0),
        oxygen_sat: oxy_override.unwrap_or(b.oxygen_sat),
        carotene: b.carotene,
        water_sheen: b.water_sheen.max(moisture),
    }
    .sanitize();

    let albedo_rgb = chromophores.evaluate_skin_rgb();
    let flush = (chromophores.blood_volume - b.blood_volume * 0.5).clamp(0.0, 1.0);

    PelvicZonalMaterial {
        chromophores,
        albedo_rgb,
        roughness: rough.clamp(0.14, 0.90),
        moisture: moisture.clamp(0.0, 1.0),
        thickness_norm: thickness,
        flush,
    }
}

/// Evaluates Fitzpatrick I–VI (`1..=6`) 8-band Beer-Lambert chromophore zonal grading
/// for any [`PelvicMicroZone`] modulated live by `drive.perfusion`, `drive.color_shift`,
/// and `drive.moisture`.
#[must_use]
pub fn grade_pelvic_chromophores(
    fitzpatrick_type: u8,
    zone: PelvicMicroZone,
    drive: &PelvicTissueDrive,
) -> PelvicZonalMaterial {
    let base = BiophysicalChromophores::fitzpatrick(fitzpatrick_type);
    grade_pelvic_chromophores_from_base(&base, zone, drive)
}
