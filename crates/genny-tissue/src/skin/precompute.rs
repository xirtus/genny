// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Offline (asset-time) precomputation for skin transfer.
//!
//! Everything in this file runs **once per skin asset** (or when the mesh
//! topology changes), never per frame.  The per-frame work is in the WGSL
//! files and the CPU mirrors in [`super::reference`].
//!
//! The two non-trivial precomputations are:
//!
//! 1. [`precompute_delta_mush`] — rest Laplacian smoothing, smoothed rest
//!    frames and the local rest "delta" (Delta Mush: Mancewicz et al. 2014;
//!    direct form: Le & Lewis 2019).
//! 2. [`precompute_direct_delta_mush`] — the precomputed `Omega` operator of
//!    Direct Delta Mush (Le & Lewis 2019, variant-0 style 4×4 accumulators).
//!    This crate uses a simple explicit Jacobi smoothing of the per-joint
//!    moment tables (see the module docs in `docs/genny/04-skin.md` for the
//!    exact operator and its difference from the paper's implicit solve).
//!
//! All functions are deterministic and do not touch any global state.

use std::collections::BTreeMap;
use std::fmt;

use super::types::{DdmOmega, DdmParams, SkinDmVertex, SkinStrainRest, Vec2t, Vec3m};

// ============================================================================
// Errors and CSR Laplacian
// ============================================================================

/// Error type for the skin-transfer module (precompute + CPU reference).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkinPrecomputeError {
    /// A triangle references a vertex outside `0..vertex_count`.
    IndexOutOfRange {
        triangle: usize,
        corner: usize,
        vertex: u32,
        vertex_count: usize,
    },
    /// Empty vertex array or an invalid parameter combination.
    InvalidInput(String),
    /// A finite check failed in an input array.
    NonFinite { array: &'static str, index: usize },
}

impl fmt::Display for SkinPrecomputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SkinPrecomputeError::IndexOutOfRange {
                triangle,
                corner,
                vertex,
                vertex_count,
            } => write!(
                f,
                "triangle {triangle} corner {corner} references vertex {vertex}, \
                 but the mesh has {vertex_count} vertices"
            ),
            SkinPrecomputeError::InvalidInput(message) => write!(f, "invalid skin input: {message}"),
            SkinPrecomputeError::NonFinite { array, index } => {
                write!(f, "{array}[{index}] is not finite")
            }
        }
    }
}

impl std::error::Error for SkinPrecomputeError {}

/// Row-normalised rest Laplacian in compressed sparse row form.
///
/// For every vertex `i` with at least one neighbour, the outgoing weights
/// `w_ij` are non-negative and sum to `1.0`; the diagonal entry of the
/// operator is implicit (`1 - Σ_j w_ij`) and the smoothing step is
/// `x_i' = (1 - λ) x_i + λ Σ_j w_ij x_j`.  Isolated vertices keep an empty
/// row and are left unchanged by every pass.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct LaplacianCsr {
    /// `vertex_count + 1` offsets into `neighbors` / `weights`.
    pub offsets: Vec<u32>,
    /// Neighbour vertex indices, length `M = 2 * undirected_edge_count`.
    pub neighbors: Vec<u32>,
    /// Row-normalised weights, same length as `neighbors`.
    pub weights: Vec<f32>,
}

impl LaplacianCsr {
    /// Number of vertices described by this topology.
    pub fn vertex_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Number of stored directed neighbour entries (`2E`).
    pub fn directed_edge_count(&self) -> usize {
        self.neighbors.len()
    }

    /// Check structural invariants (monotone offsets, in-range neighbours,
    /// non-negative row sums equal to one for non-empty rows).
    pub fn validate(&self) -> Result<(), SkinPrecomputeError> {
        if self.offsets.is_empty() {
            return Err(SkinPrecomputeError::InvalidInput(
                "Laplacian offsets must contain at least one entry".to_owned(),
            ));
        }
        if self.offsets[0] != 0 {
            return Err(SkinPrecomputeError::InvalidInput(
                "Laplacian offsets[0] must be 0".to_owned(),
            ));
        }
        let n = self.vertex_count();
        if *self.offsets.last().unwrap() as usize != self.neighbors.len() {
            return Err(SkinPrecomputeError::InvalidInput(
                "Laplacian offsets[-1] must equal neighbors.len()".to_owned(),
            ));
        }
        if self.neighbors.len() != self.weights.len() {
            return Err(SkinPrecomputeError::InvalidInput(
                "Laplacian neighbors and weights lengths differ".to_owned(),
            ));
        }
        for i in 0..n {
            let a = self.offsets[i] as usize;
            let b = self.offsets[i + 1] as usize;
            if b < a || b > self.neighbors.len() {
                return Err(SkinPrecomputeError::InvalidInput(format!(
                    "Laplacian row {i} has invalid offset range {a}..{b}"
                )));
            }
            let mut sum = 0.0_f64;
            for k in a..b {
                let j = self.neighbors[k] as usize;
                if j >= n || j == i {
                    return Err(SkinPrecomputeError::InvalidInput(format!(
                        "Laplacian row {i} contains invalid neighbour {j}"
                    )));
                }
                let w = self.weights[k];
                if !w.is_finite() || w < 0.0 {
                    return Err(SkinPrecomputeError::InvalidInput(format!(
                        "Laplacian row {i} has invalid weight {w}"
                    )));
                }
                sum += w as f64;
            }
            if b > a && (sum - 1.0).abs() > 1.0e-4 {
                return Err(SkinPrecomputeError::InvalidInput(format!(
                    "Laplacian row {i} sums to {sum}, expected 1.0"
                )));
            }
        }
        Ok(())
    }
}

/// Rest Laplacian weight strategy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LaplacianWeights {
    /// Every edge has weight 1 before row normalisation.  Most predictable
    /// on irregular or non-manifold CC0 meshes and the recommended default.
    Uniform,
    /// Clamped cotangent weights: each edge gets
    /// `0.5 * (max(cot α, 0) + max(cot β, 0))` (positive part only), clamped
    /// to `max_cot`, then row-normalised.  A row whose accumulated weight is
    /// zero falls back to uniform.
    ClampedCotangent { max_cot: f32 },
}

fn check_positions(positions: &[Vec3m], array: &'static str) -> Result<(), SkinPrecomputeError> {
    if positions.is_empty() {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "{array} must not be empty"
        )));
    }
    for (i, p) in positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(SkinPrecomputeError::NonFinite { array, index: i });
        }
    }
    Ok(())
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Build the row-normalised rest Laplacian CSR from triangles.
///
/// The edges come from the triangle connectivity.  Degenerate triangles
/// (repeated indices or zero area) are skipped for weight *accumulation* but
/// their edge incidence is still recorded when indices are distinct.  That
/// keeps connectivity stable even if a triangle has no cotangent contribution.
pub fn build_rest_laplacian(
    positions: &[Vec3m],
    triangles: &[[u32; 3]],
    mode: LaplacianWeights,
) -> Result<LaplacianCsr, SkinPrecomputeError> {
    check_positions(positions, "positions")?;
    let n = positions.len();
    let max_cot = match mode {
        LaplacianWeights::ClampedCotangent { max_cot } => max_cot.max(0.0),
        LaplacianWeights::Uniform => 0.0,
    };

    // Edge (min,max) -> accumulated cotangent weight (f64 for stable sums).
    let mut edges: BTreeMap<(u32, u32), f64> = BTreeMap::new();

    for (ti, tri) in triangles.iter().enumerate() {
        for corner in 0..3 {
            let v = tri[corner] as usize;
            if v >= n {
                return Err(SkinPrecomputeError::IndexOutOfRange {
                    triangle: ti,
                    corner,
                    vertex: tri[corner],
                    vertex_count: n,
                });
            }
        }
        let [ia, ib, ic] = *tri;
        if ia == ib || ib == ic || ic == ia {
            continue;
        }
        let a = positions[ia as usize];
        let b = positions[ib as usize];
        let c = positions[ic as usize];
        let e_ab = edge_key(ia, ib);
        let e_bc = edge_key(ib, ic);
        let e_ca = edge_key(ic, ia);

        // Make sure every connectivity edge exists even in uniform mode.
        edges.entry(e_ab).or_insert(0.0);
        edges.entry(e_bc).or_insert(0.0);
        edges.entry(e_ca).or_insert(0.0);

        if let LaplacianWeights::ClampedCotangent { .. } = mode {
            let ab = sub(b, a);
            let ac = sub(c, a);
            let cross_area = cross3(ab, ac);
            let double_area = norm(cross_area);
            if !double_area.is_finite() || double_area < 1.0e-20 {
                continue;
            }
            // cot(angle at opposite vertex) = dot(edge1, edge2) / |cross|
            let cot_ab = clamp_cot(dot3(sub(a, c), sub(b, c)) / double_area, max_cot);
            let cot_bc = clamp_cot(dot3(sub(b, a), sub(c, a)) / double_area, max_cot);
            let cot_ca = clamp_cot(dot3(sub(c, b), sub(a, b)) / double_area, max_cot);
            *edges.entry(e_ab).or_insert(0.0) += 0.5 * cot_ab as f64;
            *edges.entry(e_bc).or_insert(0.0) += 0.5 * cot_bc as f64;
            *edges.entry(e_ca).or_insert(0.0) += 0.5 * cot_ca as f64;
        } else {
            for e in [e_ab, e_bc, e_ca] {
                *edges.entry(e).or_insert(0.0) += 1.0;
            }
        }
    }

    // Adjacency lists (neighbour, weight) for each vertex.
    let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    for (&(a, b), &w) in &edges {
        let w = w.max(0.0);
        rows[a as usize].push((b, w));
        rows[b as usize].push((a, w));
    }

    let mut offsets = Vec::with_capacity(n + 1);
    let mut neighbors = Vec::with_capacity(edges.len() * 2);
    let mut weights = Vec::with_capacity(edges.len() * 2);
    offsets.push(0u32);
    for row in &mut rows {
        row.sort_unstable_by_key(|&(j, _)| j);
        row.dedup_by_key(|e| e.0);
        // If cotangent accumulation produced no usable weight, fall back to
        // uniform over the same connectivity so the row is still a proper
        // averaging operator.
        let total: f64 = row.iter().map(|&(_, w)| w).sum();
        let use_uniform = total <= 1.0e-12;
        if use_uniform {
            for entry in row.iter_mut() {
                entry.1 = 1.0;
            }
        }
        let total = if use_uniform {
            row.len() as f64
        } else {
            total
        };
        for &(j, w) in row.iter() {
            if total <= 0.0 {
                break;
            }
            let normalized = (w / total) as f32;
            if normalized > 0.0 {
                neighbors.push(j);
                weights.push(normalized);
            }
        }
        offsets.push(neighbors.len() as u32);
    }

    let csr = LaplacianCsr {
        offsets,
        neighbors,
        weights,
    };
    csr.validate()?;
    Ok(csr)
}

#[inline]
fn sub(a: Vec3m, b: Vec3m) -> Vec3m {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: Vec3m, b: Vec3m) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: Vec3m, b: Vec3m) -> Vec3m {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: Vec3m) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: Vec3m) -> Option<Vec3m> {
    let l = norm(a);
    if l.is_finite() && l > 1.0e-20 {
        Some([a[0] / l, a[1] / l, a[2] / l])
    } else {
        None
    }
}

#[inline]
fn clamp_cot(c: f32, max_cot: f32) -> f32 {
    if c.is_finite() {
        c.max(0.0).min(max_cot)
    } else {
        0.0
    }
}

// ============================================================================
// Iterative Laplacian smoothing (CPU mirror of cs_skin_lap_smooth)
// ============================================================================

/// One Jacobi smoothing step over `src` (CPU mirror of `cs_skin_lap_smooth`).
pub fn smooth_positions_once(src: &[Vec3m], csr: &LaplacianCsr, lambda: f32) -> Vec<Vec3m> {
    let n = csr.vertex_count();
    debug_assert_eq!(src.len(), n);
    let lambda = lambda.clamp(0.0, 1.0);
    let mut out = vec![[0.0_f32; 3]; n];
    for i in 0..n {
        let a = csr.offsets[i] as usize;
        let b = csr.offsets[i + 1] as usize;
        let mut sum = [0.0_f32; 3];
        let mut wsum = 0.0_f32;
        for k in a..b {
            let j = csr.neighbors[k] as usize;
            let w = csr.weights[k];
            for c in 0..3 {
                sum[c] += w * src[j][c];
            }
            wsum += w;
        }
        let target = if wsum > 1.0e-8 {
            [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
        } else {
            src[i]
        };
        for c in 0..3 {
            out[i][c] = src[i][c] + lambda * (target[c] - src[i][c]);
        }
    }
    out
}

/// `K` Jacobi smoothing steps (returns the final positions).
pub fn smooth_positions(
    src: &[Vec3m],
    csr: &LaplacianCsr,
    lambda: f32,
    iterations: u32,
) -> Vec<Vec3m> {
    let mut cur = src.to_vec();
    for _ in 0..iterations {
        cur = smooth_positions_once(&cur, csr, lambda);
    }
    cur
}

// ============================================================================
// Delta Mush precompute
// ============================================================================

/// Precompute parameters for the iterative Delta Mush path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaMushPrecomputeParams {
    /// Number of Laplacian smoothing steps `K` (classic Delta Mush uses ~10).
    pub smoothing_iterations: u32,
    /// Per-step blend `λ` in `[0,1]` (classic default 0.5).
    pub smoothing_lambda: f32,
    /// Default correction mask when no explicit per-vertex mask is supplied.
    pub default_correction_mask: f32,
}

impl Default for DeltaMushPrecomputeParams {
    fn default() -> Self {
        Self {
            smoothing_iterations: 10,
            smoothing_lambda: 0.5,
            default_correction_mask: 1.0,
        }
    }
}

/// Output of [`precompute_delta_mush`].
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaMushPrecomputed {
    /// One [`SkinDmVertex`] per skinned vertex, in vertex order.
    pub vertices: Vec<SkinDmVertex>,
    /// The smoothed rest ("mush") positions, object space, metres.
    pub rest_smoothed: Vec<Vec3m>,
    pub smoothing_iterations: u32,
    pub smoothing_lambda: f32,
}

/// Precompute rest smoothing, rest frames and local detail deltas.
///
/// `triangles` are only used to compute area-weighted vertex normals of the
/// **smoothed** rest surface for the frame construction; pass an empty slice
/// to fall back to a deterministic orthonormal frame per vertex (not
/// recommended for production skin).
pub fn precompute_delta_mush(
    rest_positions: &[Vec3m],
    triangles: &[[u32; 3]],
    csr: &LaplacianCsr,
    params: DeltaMushPrecomputeParams,
    correction_masks: Option<&[f32]>,
) -> Result<DeltaMushPrecomputed, SkinPrecomputeError> {
    check_positions(rest_positions, "rest_positions")?;
    csr.validate()?;
    let n = rest_positions.len();
    if csr.vertex_count() != n {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "Laplacian has {} vertices, positions have {n}",
            csr.vertex_count()
        )));
    }
    if let Some(masks) = correction_masks {
        if masks.len() != n {
            return Err(SkinPrecomputeError::InvalidInput(format!(
                "correction mask count {} != vertex count {n}",
                masks.len()
            )));
        }
    }
    for &ci in triangles.iter().flat_map(|t| t.iter()) {
        if ci as usize >= n {
            return Err(SkinPrecomputeError::IndexOutOfRange {
                triangle: 0,
                corner: 0,
                vertex: ci,
                vertex_count: n,
            });
        }
    }

    let rest_smoothed = smooth_positions(
        rest_positions,
        csr,
        params.smoothing_lambda,
        params.smoothing_iterations,
    );

    // Area-weighted normals of the smoothed rest surface.
    let mut smooth_normals = vec![[0.0_f32; 3]; n];
    for tri in triangles {
        let [ia, ib, ic] = *tri;
        if ia == ib || ib == ic || ic == ia {
            continue;
        }
        let a = rest_smoothed[ia as usize];
        let b = rest_smoothed[ib as usize];
        let c = rest_smoothed[ic as usize];
        let fnorm = cross3(sub(b, a), sub(c, a));
        for idx in [ia, ib, ic] {
            let acc = &mut smooth_normals[idx as usize];
            acc[0] += fnorm[0];
            acc[1] += fnorm[1];
            acc[2] += fnorm[2];
        }
    }

    let mut vertices = Vec::with_capacity(n);
    for i in 0..n {
        let n_i = normalize3(smooth_normals[i]).unwrap_or([0.0, 1.0, 0.0]);

        // Tangent: longest usable neighbour edge projected into the tangent
        // plane.  This mirrors the frame construction of the Delta Mush
        // reference pseudocode but picks the longest edge for stability.
        let a = csr.offsets[i] as usize;
        let b = csr.offsets[i + 1] as usize;
        let mut best_len = -1.0_f32;
        let mut best_dr = [0.0_f32; 3];
        for k in a..b {
            let j = csr.neighbors[k] as usize;
            let dr = sub(rest_smoothed[j], rest_smoothed[i]);
            let l = dot3(dr, dr);
            if l > best_len {
                best_len = l;
                best_dr = dr;
            }
        }
        let proj = sub(best_dr, scale3(n_i, dot3(best_dr, n_i)));
        let t_i = normalize3(proj).unwrap_or_else(|| fallback_tangent(n_i));
        let b_i = cross3(n_i, t_i);

        let d = sub(rest_positions[i], rest_smoothed[i]);
        let delta_local = [dot3(d, t_i), dot3(d, b_i), dot3(d, n_i)];
        let mask = correction_masks
            .map(|m| m[i])
            .unwrap_or(params.default_correction_mask)
            .clamp(0.0, 1.0);

        vertices.push(SkinDmVertex {
            rest_smoothed_mask: [
                rest_smoothed[i][0],
                rest_smoothed[i][1],
                rest_smoothed[i][2],
                mask,
            ],
            delta_local: [delta_local[0], delta_local[1], delta_local[2], 0.0],
            frame_t: [t_i[0], t_i[1], t_i[2], 0.0],
            frame_b: [b_i[0], b_i[1], b_i[2], 0.0],
        });
    }

    Ok(DeltaMushPrecomputed {
        vertices,
        rest_smoothed,
        smoothing_iterations: params.smoothing_iterations,
        smoothing_lambda: params.smoothing_lambda,
    })
}

#[inline]
fn scale3(a: Vec3m, s: f32) -> Vec3m {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Deterministic unit tangent orthogonal to `n`.
fn fallback_tangent(n: Vec3m) -> Vec3m {
    let helper = if n[0].abs() < 0.9 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    normalize3(cross3(n, helper)).unwrap_or([1.0, 0.0, 0.0])
}

// ============================================================================
// Direct Delta Mush precompute (operator Omega)
// ============================================================================

/// Precompute parameters for the direct Delta Mush operator.
///
/// The paper writes the smoothing as `(I + κ L)^-p`; this implementation
/// applies `p` explicit Jacobi steps of the row-normalised umbrella operator
/// (`x ← (1 - w) x + w * mean_neighbors(x)`), which is the same family of
/// smoothing filters and is what the GPU's smoothing pass can also run.
/// Keep `rotation_lambda` / `translation_kappa` inside `(0,1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DdmPrecomputeParams {
    /// Number of smoothing iterations `p` (libigl's tutorial uses 20).
    pub iterations: u32,
    /// Smoothing weight for the blended weights `W'` (rotation part).
    pub rotation_lambda: f32,
    /// Smoothing weight for the per-joint homogeneous moment tables `Ψ`.
    ///
    /// **Default 0.0 (off).**  The paper's implicit solve keeps the rest-pose
    /// identity; this module's explicit Jacobi approximation of that operator
    /// (`(I - κL)^p` instead of `(I + κL)^-p`) drifts at rest for κ > 0
    /// (measured 0.156 m max on a 7×10 sphere with κ=0.25).  κ=0 is the
    /// validated mode (rest and rigid motion reproduce, plus `p` smoothing of
    /// `W'` only).  See docs/genny/04-skin.md "DDM support status".
    pub translation_kappa: f32,
    /// Convex blend between the smoothed moment operator and the weight ×
    /// `outer(p_i, 1)` translation term; `0.8` matches the published default.
    pub translation_alpha: f32,
}

impl Default for DdmPrecomputeParams {
    fn default() -> Self {
        Self {
            iterations: 20,
            rotation_lambda: 0.5,
            translation_kappa: 0.0,
            translation_alpha: 0.8,
        }
    }
}

const OMEGA_MOMENTS: usize = 10;

/// Homogeneous second-moment upper triangle of `[x, y, z, 1]`.
#[inline]
fn homogeneous_moments(p: Vec3m) -> [f64; OMEGA_MOMENTS] {
    let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
    [
        x * x,
        x * y,
        x * z,
        x,
        y * y,
        y * z,
        y,
        z * z,
        z,
        1.0,
    ]
}

/// Precompute the per-(vertex, joint) `Omega` operator for Direct Delta Mush.
///
/// `joint_weights` is row-major `N × joint_count` skinning weights (they do
/// not have to be normalised, but are expected to be a partition of unity).
/// Returns `N * joint_count` rows in vertex-major order:
/// `omega[vertex * joint_count + joint]`.
///
/// **Memory** `N * J * 48` bytes.  For a 60k-vertex, 64-joint character this
/// is ≈ 184 MB — the known cost of the direct variant.  Prefer the iterative
/// path for dense meshes unless the precomputed operator is shared/persisted.
pub fn precompute_direct_delta_mush(
    rest_positions: &[Vec3m],
    csr: &LaplacianCsr,
    joint_weights: &[f32],
    joint_count: usize,
    params: DdmPrecomputeParams,
) -> Result<Vec<DdmOmega>, SkinPrecomputeError> {
    check_positions(rest_positions, "rest_positions")?;
    csr.validate()?;
    let n = rest_positions.len();
    if csr.vertex_count() != n {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "Laplacian has {} vertices, positions have {n}",
            csr.vertex_count()
        )));
    }
    if joint_count == 0 {
        return Err(SkinPrecomputeError::InvalidInput(
            "joint_count must be at least 1".to_owned(),
        ));
    }
    if joint_weights.len() != n * joint_count {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "joint_weights length {} != {n} * {joint_count}",
            joint_weights.len()
        )));
    }
    for (i, &w) in joint_weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(SkinPrecomputeError::InvalidInput(format!(
                "joint_weights[{i}] is invalid ({w})"
            )));
        }
    }
    if !(0.0..1.0).contains(&params.translation_alpha) {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "translation_alpha {} must be in [0,1)",
            params.translation_alpha
        )));
    }

    let kappa = params.translation_kappa.clamp(0.0, 0.999) as f64;
    let lambda = params.rotation_lambda.clamp(0.0, 0.999) as f64;
    let alpha = params.translation_alpha as f64;

    // Per-vertex homogeneous moments.
    let mut moments = vec![[0.0_f64; OMEGA_MOMENTS]; n];
    for i in 0..n {
        moments[i] = homogeneous_moments(rest_positions[i]);
    }

    // Psi[i * J + j] starts as w_ij * moments_i.
    let mut psi = vec![[0.0_f64; OMEGA_MOMENTS]; n * joint_count];
    let mut w_smooth = vec![0.0_f64; n * joint_count];
    for i in 0..n {
        for j in 0..joint_count {
            let w = joint_weights[i * joint_count + j] as f64;
            let dst = i * joint_count + j;
            w_smooth[dst] = w;
            for k in 0..OMEGA_MOMENTS {
                psi[dst][k] = w * moments[i][k];
            }
        }
    }

    // Explicit Jacobi smoothing of both tables (row-normalised Laplacian).
    let mut psi_next = psi.clone();
    let mut w_next = w_smooth.clone();
    for _ in 0..params.iterations {
        for i in 0..n {
            let a = csr.offsets[i] as usize;
            let b = csr.offsets[i + 1] as usize;
            if b == a {
                for j in 0..joint_count {
                    psi_next[i * joint_count + j] = psi[i * joint_count + j];
                    w_next[i * joint_count + j] = w_smooth[i * joint_count + j];
                }
                continue;
            }
            for j in 0..joint_count {
                let dst = i * joint_count + j;
                let base_psi = psi[dst];
                let base_w = w_smooth[dst];
                let mut accum_psi = [0.0_f64; OMEGA_MOMENTS];
                let mut accum_w = 0.0_f64;
                let mut wsum = 0.0_f64;
                for k in a..b {
                    let nb = csr.neighbors[k] as usize;
                    let w = csr.weights[k] as f64;
                    let src = nb * joint_count + j;
                    for c in 0..OMEGA_MOMENTS {
                        accum_psi[c] += w * psi[src][c];
                    }
                    accum_w += w * w_smooth[src];
                    wsum += w;
                }
                if wsum <= 1.0e-12 {
                    psi_next[dst] = base_psi;
                    w_next[dst] = base_w;
                } else {
                    for c in 0..OMEGA_MOMENTS {
                        psi_next[dst][c] =
                            (1.0 - kappa) * base_psi[c] + kappa * (accum_psi[c] / wsum);
                    }
                    w_next[dst] = (1.0 - lambda) * base_w + lambda * (accum_w / wsum);
                }
            }
        }
        std::mem::swap(&mut psi, &mut psi_next);
        std::mem::swap(&mut w_smooth, &mut w_next);
    }

    // Per-vertex normalised translation p_i (top-right column / bottom-right).
    let mut p_vec = vec![[0.0_f64; 3]; n];
    for i in 0..n {
        let mut top = [0.0_f64; 3];
        let mut bottom = 0.0_f64;
        for j in 0..joint_count {
            let row = &psi[i * joint_count + j];
            top[0] += row[3];
            top[1] += row[6];
            top[2] += row[8];
            bottom += row[9];
        }
        if bottom.abs() > 1.0e-12 {
            p_vec[i] = [top[0] / bottom, top[1] / bottom, top[2] / bottom];
        } else {
            // Degenerate fallback: use the rest position (rest reproduces).
            p_vec[i] = [
                rest_positions[i][0] as f64,
                rest_positions[i][1] as f64,
                rest_positions[i][2] as f64,
            ];
        }
    }

    let mut omega = Vec::with_capacity(n * joint_count);
    for i in 0..n {
        let p = [
            p_vec[i][0] as f32,
            p_vec[i][1] as f32,
            p_vec[i][2] as f32,
        ];
        let p_moments = homogeneous_moments(p);
        for j in 0..joint_count {
            let row = &psi[i * joint_count + j];
            let wj = w_smooth[i * joint_count + j];
            let mut o = [0.0_f32; OMEGA_MOMENTS];
            for c in 0..OMEGA_MOMENTS {
                o[c] = ((1.0 - alpha) * row[c] + alpha * wj * p_moments[c] as f64) as f32;
            }
            omega.push(omega_from_upper(&o));
        }
    }
    Ok(omega)
}

fn omega_from_upper(o: &[f32; OMEGA_MOMENTS]) -> DdmOmega {
    DdmOmega {
        a: [o[0], o[1], o[2], o[3]],
        b: [o[4], o[5], o[6], o[7]],
        c: [o[8], o[9], 0.0, 0.0],
    }
}

/// Number of floats in one [`DdmOmega`] row that carry data.
pub const DDM_OMEGA_VALUE_COUNT: usize = OMEGA_MOMENTS;

// ============================================================================
// Strain-rest precompute
// ============================================================================

/// Precompute the inverse rest tangent metric and default detail directions
/// for [`super::types::SkinStrainRest`].
///
/// `restline_dirs` optionally supplies a unit rest-frame tangent direction per
/// vertex (defaults to `[1,0]`, the rest tangent `t_i` axis).  The gain fields
/// are clamped to `[0,1]`.
pub fn precompute_strain_rest(
    rest_positions: &[Vec3m],
    csr: &LaplacianCsr,
    dm_vertices: &[SkinDmVertex],
    restline_dirs: Option<&[Vec2t]>,
    restline_gain: f32,
    pore_gain: f32,
) -> Result<Vec<SkinStrainRest>, SkinPrecomputeError> {
    check_positions(rest_positions, "rest_positions")?;
    let n = rest_positions.len();
    if csr.vertex_count() != n || dm_vertices.len() != n {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "precompute_strain_rest length mismatch: n={n}, csr={}, dm={}",
            csr.vertex_count(),
            dm_vertices.len()
        )));
    }
    if let Some(dirs) = restline_dirs {
        if dirs.len() != n {
            return Err(SkinPrecomputeError::InvalidInput(format!(
                "restline_dirs length {} != {n}",
                dirs.len()
            )));
        }
        for (i, d) in dirs.iter().enumerate() {
            if !d[0].is_finite() || !d[1].is_finite() {
                return Err(SkinPrecomputeError::NonFinite {
                    array: "restline_dirs",
                    index: i,
                });
            }
        }
    }
    let gain_rest = restline_gain.clamp(0.0, 1.0);
    let gain_pore = pore_gain.clamp(0.0, 1.0);

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = [dm_vertices[i].frame_t[0], dm_vertices[i].frame_t[1], dm_vertices[i].frame_t[2]];
        let b = [dm_vertices[i].frame_b[0], dm_vertices[i].frame_b[1], dm_vertices[i].frame_b[2]];
        let ri = rest_positions[i];
        let mut h00 = 0.0_f64;
        let mut h01 = 0.0_f64;
        let mut h11 = 0.0_f64;
        let a = csr.offsets[i] as usize;
        let bb = csr.offsets[i + 1] as usize;
        for k in a..bb {
            let j = csr.neighbors[k] as usize;
            let w = csr.weights[k] as f64;
            let dr = sub(rest_positions[j], ri);
            let du = dot3(dr, t) as f64;
            let dv = dot3(dr, b) as f64;
            h00 += w * du * du;
            h01 += w * du * dv;
            h11 += w * dv * dv;
        }
        let det = h00 * h11 - h01 * h01;
        let inv_metric = if det > 1.0e-14 && det.is_finite() {
            [
                (h11 / det) as f32,
                (-h01 / det) as f32,
                (h00 / det) as f32,
                det as f32,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        let dir = match restline_dirs {
            Some(dirs) => {
                let l = (dirs[i][0] * dirs[i][0] + dirs[i][1] * dirs[i][1]).sqrt();
                if l > 1.0e-8 {
                    [dirs[i][0] / l, dirs[i][1] / l]
                } else {
                    [1.0, 0.0]
                }
            }
            None => [1.0, 0.0],
        };
        out.push(SkinStrainRest {
            inv_metric,
            detail: [dir[0], dir[1], gain_rest, gain_pore],
        });
    }
    Ok(out)
}

// ============================================================================
// Slide helpers (bind-time)
// ============================================================================

/// Rest normal offset of a skin vertex from its substrate anchor.
///
/// The anchor must be chosen so the rest tangential difference is zero (i.e.
/// the substrate anchor is the normal projection of the rest skin vertex).
/// The CPU precompute does not solve for that anchor: the anatomy asset
/// builder owns the barycentric/tet binding and should pass the projected
/// anchor.  See `docs/genny/04-skin.md` for the binding contract.
pub fn rest_slide_offset(rest_skin: Vec3m, rest_substrate: Vec3m, rest_normal: Vec3m) -> f32 {
    let n = normalize3(rest_normal).unwrap_or([0.0, 1.0, 0.0]);
    dot3(sub(rest_skin, rest_substrate), n)
}

/// Build the uniform block from an existing parameter set after filling the
/// vertex / joint counts.
pub fn make_ddm_params(vertex_count: u32, joint_count: u32) -> DdmParams {
    DdmParams {
        vertex_count,
        joint_count,
        flags: 0,
        _pad: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_grid() -> (Vec<Vec3m>, Vec<[u32; 3]>) {
        // 4x4 planar grid in the XY plane, spacing 1.0 m.
        let mut pos = Vec::new();
        for y in 0..4u32 {
            for x in 0..4u32 {
                pos.push([x as f32, y as f32, 0.0]);
            }
        }
        let idx = |x: u32, y: u32| y * 4 + x;
        let mut tris = Vec::new();
        for y in 0..3u32 {
            for x in 0..3u32 {
                let a = idx(x, y);
                let b = idx(x + 1, y);
                let c = idx(x, y + 1);
                let d = idx(x + 1, y + 1);
                tris.push([a, b, c]);
                tris.push([b, d, c]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn laplacian_rows_are_normalized_for_both_modes() {
        let (pos, tris) = quad_grid();
        for mode in [
            LaplacianWeights::Uniform,
            LaplacianWeights::ClampedCotangent { max_cot: 1.0e4 },
        ] {
            let csr = build_rest_laplacian(&pos, &tris, mode).unwrap();
            csr.validate().unwrap();
            assert_eq!(csr.vertex_count(), 16);
            // Uniform keeps every connectivity edge (vertex 5 has 6
            // neighbours); clamped cotangent may prune zero/negative-cot
            // edges, which is why validate()'s row-sum check matters.
            let corner = (csr.offsets[0 + 1] - csr.offsets[0]) as usize;
            assert_eq!(corner, 2);
            let interior = (csr.offsets[5 + 1] - csr.offsets[5]) as usize;
            if matches!(mode, LaplacianWeights::Uniform) {
                assert_eq!(interior, 6);
            } else {
                assert!((2..=6).contains(&interior), "interior {interior}");
            }
        }
    }

    #[test]
    fn smoothing_preserves_rigid_motion_and_constants() {
        let (mut pos, tris) = quad_grid();
        let csr = build_rest_laplacian(&pos, &tris, LaplacianWeights::Uniform).unwrap();
        // Constant field is a fixed point.
        let c = smooth_positions(&pos, &csr, 0.5, 4);
        for i in 0..pos.len() {
            assert!((c[i][2]).abs() < 1e-6);
        }
        // Rigid translation + rotation (about z) commutes with smoothing.
        let angle = 0.7_f32;
        let (cs, sn) = (angle.cos(), angle.sin());
        let moved: Vec<Vec3m> = pos
            .iter()
            .map(|p| [cs * p[0] - sn * p[1] + 3.0, sn * p[0] + cs * p[1] - 2.0, p[2] + 1.0])
            .collect();
        let sm = smooth_positions(&moved, &csr, 0.5, 4);
        for i in 0..pos.len() {
            let expect = [cs * c[i][0] - sn * c[i][1] + 3.0, sn * c[i][0] + cs * c[i][1] - 2.0, c[i][2] + 1.0];
            for k in 0..3 {
                assert!((sm[i][k] - expect[k]).abs() < 2e-5, "{i}:{k}");
            }
        }
        pos.clear();
    }

    #[test]
    fn delta_mush_rest_precompute_has_zero_reconstruction_error() {
        // Use a curved surface (sphere-ish shell) so the covariance is full rank.
        let mut pos = Vec::new();
        let rings = 7u32;
        let segs = 10u32;
        for r in 0..rings {
            let v = r as f32 / (rings - 1) as f32;
            let theta = v * std::f32::consts::PI;
            for s in 0..segs {
                let phi = s as f32 / segs as f32 * std::f32::consts::TAU;
                pos.push([
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ]);
            }
        }
        let mut tris = Vec::new();
        for r in 0..rings - 1 {
            for s in 0..segs {
                let a = r * segs + s;
                let b = r * segs + (s + 1) % segs;
                let c = (r + 1) * segs + s;
                let d = (r + 1) * segs + (s + 1) % segs;
                tris.push([a, b, c]);
                tris.push([b, d, c]);
            }
        }
        let csr = build_rest_laplacian(&pos, &tris, LaplacianWeights::Uniform).unwrap();
        let pre = precompute_delta_mush(
            &pos,
            &tris,
            &csr,
            DeltaMushPrecomputeParams::default(),
            None,
        )
        .unwrap();
        assert_eq!(pre.vertices.len(), pos.len());
        for (i, v) in pre.vertices.iter().enumerate() {
            assert!((v.correction_mask() - 1.0).abs() < f32::EPSILON);
            // frame orthonormality and right-handedness
            let t = [v.frame_t[0], v.frame_t[1], v.frame_t[2]];
            let b = [v.frame_b[0], v.frame_b[1], v.frame_b[2]];
            assert!((dot3(t, t) - 1.0).abs() < 1e-4, "{i}");
            assert!((dot3(b, b) - 1.0).abs() < 1e-4, "{i}");
            assert!(dot3(t, b).abs() < 1e-4, "{i}");
            // delta in world = rest - smoothed
            let n = cross3(t, b);
            let d_local = &v.delta_local;
            let world = [
                t[0] * d_local[0] + b[0] * d_local[1] + n[0] * d_local[2],
                t[1] * d_local[0] + b[1] * d_local[1] + n[1] * d_local[2],
                t[2] * d_local[0] + b[2] * d_local[1] + n[2] * d_local[2],
            ];
            for c in 0..3 {
                let expect = pos[i][c] - pre.rest_smoothed[i][c];
                assert!((world[c] - expect).abs() < 2e-4, "{i}:{c}");
            }
        }
    }

    fn closed_sphere(rings: u32, segs: u32) -> (Vec<Vec3m>, Vec<[u32; 3]>) {
        let mut pos = Vec::new();
        for r in 0..rings {
            let v = r as f32 / (rings - 1) as f32;
            let theta = v * std::f32::consts::PI;
            for s in 0..segs {
                let phi = s as f32 / segs as f32 * std::f32::consts::TAU;
                pos.push([
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ]);
            }
        }
        let mut tris = Vec::new();
        for r in 0..rings - 1 {
            for s in 0..segs {
                let a = r * segs + s;
                let b = r * segs + (s + 1) % segs;
                let c = (r + 1) * segs + s;
                let d = (r + 1) * segs + (s + 1) % segs;
                tris.push([a, b, c]);
                tris.push([b, d, c]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn ddm_omega_rest_pose_reproduces_rest_on_closed_mesh() {
        // Closed manifold: the smoothed moment operator keeps a positive
        // definite rotation covariance.  Open boundary vertices can lose
        // positivity (documented limitation; prefer the iterative path there).
        let (pos, tris) = closed_sphere(7, 10);
        let csr = build_rest_laplacian(&pos, &tris, LaplacianWeights::Uniform).unwrap();
        let n = pos.len();
        let j = 3usize;
        let mut weights = vec![0.0_f32; n * j];
        for i in 0..n {
            let t = i as f32 / n as f32;
            weights[i * j] = (1.0 - t) * (1.0 - t);
            weights[i * j + 1] = 2.0 * t * (1.0 - t);
            weights[i * j + 2] = t * t;
        }
        let omega = precompute_direct_delta_mush(
            &pos,
            &csr,
            &weights,
            j,
            DdmPrecomputeParams::default(),
        )
        .unwrap();
        assert_eq!(omega.len(), n * j);
        let out = super::super::reference::evaluate_direct_delta_mush_reference(
            &pos,
            &omega,
            j,
            &[mat4_identity(), mat4_identity(), mat4_identity()],
        )
        .unwrap();
        let mut max_err = 0.0_f32;
        for i in 0..n {
            for c in 0..3 {
                max_err = max_err.max((out[i][c] - pos[i][c]).abs());
            }
        }
        assert!(max_err < 1e-3, "rest reproduction error {max_err}");
    }

    #[test]
    fn ddm_omega_follows_a_rigid_joint_transform() {
        let (pos, tris) = closed_sphere(7, 10);
        let csr = build_rest_laplacian(&pos, &tris, LaplacianWeights::Uniform).unwrap();
        let n = pos.len();
        let j = 1usize;
        let weights = vec![1.0_f32; n];
        let omega = precompute_direct_delta_mush(
            &pos,
            &csr,
            &weights,
            j,
            DdmPrecomputeParams::default(),
        )
        .unwrap();
        let q = super::super::reference::quat_from_mat3(super::super::reference::polar_rotation_from_covariance([
            [0.36, 0.48, 0.8],
            [0.8, 0.6, -0.0],
            [-0.48, 0.64, 0.6],
        ]).unwrap());
        let m = super::super::reference::mat4_from_quat_translation(q, [0.75, -0.25, 1.5]);
        let out = super::super::reference::evaluate_direct_delta_mush_reference(
            &pos,
            &omega,
            j,
            &[m],
        )
        .unwrap();
        let rot = super::super::reference::polar_rotation_from_covariance([
            [0.36, 0.48, 0.8],
            [0.8, 0.6, -0.0],
            [-0.48, 0.64, 0.6],
        ])
        .unwrap();
        let mut max_err = 0.0_f32;
        for i in 0..n {
            let expect = super::super::reference::add3(
                super::super::reference::mat3_vec(rot, pos[i]),
                [0.75, -0.25, 1.5],
            );
            for c in 0..3 {
                max_err = max_err.max((out[i][c] - expect[c]).abs());
            }
        }
        assert!(max_err < 2e-3, "rigid motion error {max_err}");
    }

    fn mat4_identity() -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
}
