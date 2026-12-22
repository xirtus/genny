// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! CPU reference mirrors of the WGSL compute passes.
//!
//! The functions here are deliberately written in the same arithmetic order as
//! the shader code so they can be used as an oracle in tests, for tiny
//! readback checks, and for tools that need the same answers without a GPU.
//! They are **not** the runtime path: a production frame dispatches the WGSL
//! entry points in `skin_transfer.wgsl`, `skin_slide.wgsl` and
//! `skin_surface.wgsl`.
//!
//! Matrices use the WGSL convention: `m[col][row]` (column-major).

use super::precompute::{
    LaplacianCsr, SkinPrecomputeError, smooth_positions_once,
};
use super::types::{
    DdmOmega, SKIN_DM_FLAG_USE_MASK, SKIN_SLIDE_FLAG_PROJECT_LANDMARKS,
    SKIN_SLIDE_FLAG_SMOOTH_SLIP, SKIN_SLIDE_MAX_PROJECTION_ITERATIONS, SkinDmParams, SkinDmVertex,
    SkinLandmark, SkinSlideParams, SkinSlideVertex, SkinStrainParams, SkinStrainRest,
    SkinStrainTensor, Vec3m,
};

/// Column-major 3×3 matrix (`m[col][row]`).
pub type Mat3 = [[f32; 3]; 3];
/// Column-major 4×4 matrix (`m[col][row]`, matching WGSL `mat4x4<f32>`).
pub type Mat4 = [[f32; 4]; 4];

// ============================================================================
// Small vector helpers mirroring WGSL std
// ============================================================================

#[inline]
pub fn dot3(a: Vec3m, b: Vec3m) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: Vec3m, b: Vec3m) -> Vec3m {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn scale3(a: Vec3m, s: f32) -> Vec3m {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn sub3(a: Vec3m, b: Vec3m) -> Vec3m {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: Vec3m, b: Vec3m) -> Vec3m {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn length3(a: Vec3m) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn normalize3(a: Vec3m) -> Option<Vec3m> {
    let l = length3(a);
    if l.is_finite() && l > 1.0e-12 {
        Some(scale3(a, 1.0 / l))
    } else {
        None
    }
}

#[inline]
pub fn tangent_project(v: Vec3m, n: Vec3m) -> Vec3m {
    sub3(v, scale3(n, dot3(v, n)))
}

#[inline]
pub fn clamp_len(v: Vec3m, limit: f32) -> Vec3m {
    let l = length3(v);
    if l > limit && l > 1.0e-12 && limit >= 0.0 {
        scale3(v, limit / l)
    } else {
        v
    }
}

#[inline]
pub fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ============================================================================
// Column-major 3×3 linear algebra + symmetric eigendecomposition
// ============================================================================

pub fn mat3_identity() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

pub fn mat3_zero() -> Mat3 {
    [[0.0; 3]; 3]
}

/// `(a * b)[col][row] = Σ_k a[k][row] * b[col][k]`.
pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0_f32; 3]; 3];
    for col in 0..3 {
        for row in 0..3 {
            let mut s = 0.0_f32;
            for k in 0..3 {
                s += a[k][row] * b[col][k];
            }
            out[col][row] = s;
        }
    }
    out
}

pub fn mat3_transpose(a: Mat3) -> Mat3 {
    let mut out = [[0.0_f32; 3]; 3];
    for col in 0..3 {
        for row in 0..3 {
            out[col][row] = a[row][col];
        }
    }
    out
}

pub fn mat3_vec(a: Mat3, v: Vec3m) -> Vec3m {
    [
        a[0][0] * v[0] + a[1][0] * v[1] + a[2][0] * v[2],
        a[0][1] * v[0] + a[1][1] * v[1] + a[2][1] * v[2],
        a[0][2] * v[0] + a[1][2] * v[1] + a[2][2] * v[2],
    ]
}

pub fn mat3_det(a: Mat3) -> f32 {
    a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2])
        - a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2])
        + a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2])
}

/// Eigen-decomposition of a symmetric 3×3 matrix (column-major) via cyclic
/// Jacobi sweeps.  Returns `(vectors, values)` where `vectors[col]` is the
/// unit eigenvector for `values[col]`.  Ordering is unspecified — callers sort.
///
/// This is a direct scalar mirror of `jacobi_sym3` in `skin_transfer.wgsl`.
pub fn jacobi_eigen_symmetric3(m_in: Mat3) -> (Mat3, [f32; 3]) {
    let mut a = m_in;
    // Symmetrise defensively (the shader receives C^T C which is symmetric).
    for col in 0..3 {
        for row in col + 1..3 {
            let s = 0.5 * (a[col][row] + a[row][col]);
            a[col][row] = s;
            a[row][col] = s;
        }
    }
    let mut v = mat3_identity();
    for _sweep in 0..12 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_abs = a[0][1].abs();
        if a[0][2].abs() > max_abs {
            p = 0;
            q = 2;
            max_abs = a[0][2].abs();
        }
        if a[1][2].abs() > max_abs {
            p = 1;
            q = 2;
            max_abs = a[1][2].abs();
        }
        let diag_scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if max_abs <= 1.0e-9 * diag_scale.max(1.0e-20) {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let theta = (aqq - app) / (2.0 * apq);
        let sgn = if theta >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let t = sgn / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        // V' = V * M : mix the p/q eigenvector COLUMNS (outer index), for
        // every row component k.  (Mixing rows instead would leave V^T M V
        // non-diagonal - the original bug caught by the PSD identity test.)
        for k in 0..3 {
            let x = v[p][k];
            let y = v[q][k];
            v[p][k] = c * x - s * y;
            v[q][k] = s * x + c * y;
        }
    }
    (v, [a[0][0], a[1][1], a[2][2]])
}

fn orthonormal_complement(u: Vec3m) -> Vec3m {
    let helper = if u[0].abs() < 0.9 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    normalize3(cross3(u, helper)).unwrap_or([0.0, 1.0, 0.0])
}

/// Nearest proper rotation to `c` (polar decomposition `c = R S`), i.e. the
/// orthogonal Procrustes solution `R = U V^T` of `c = U Σ V^T` with
/// `det(R) = +1`.
///
/// Mirrors `polar_rotation` in `skin_transfer.wgsl`.  Returns `None` when the
/// covariance is numerically rank-zero.
pub fn polar_rotation_from_covariance(c: Mat3) -> Option<Mat3> {
    let m = mat3_mul(mat3_transpose(c), c);
    let (mut vecs, mut vals) = jacobi_eigen_symmetric3(m);
    // Sort descending by eigenvalue (column 0 = largest singular value).
    if vals[1] > vals[0] {
        vals.swap(0, 1);
        vecs.swap(0, 1);
    }
    if vals[2] > vals[1] {
        vals.swap(1, 2);
        vecs.swap(1, 2);
    }
    if vals[1] > vals[0] {
        vals.swap(0, 1);
        vecs.swap(0, 1);
    }
    let s0 = vals[0].max(0.0).sqrt();
    let s1 = vals[1].max(0.0).sqrt();
    let s2 = vals[2].max(0.0).sqrt();
    let tol = (s0 * 1.0e-5).max(1.0e-12);
    if s0 <= tol {
        return None;
    }
    let u0 = normalize3(mat3_vec(c, vecs[0]))?;
    let u1;
    if s1 > tol {
        let w = mat3_vec(c, vecs[1]);
        u1 = normalize3(sub3(w, scale3(u0, dot3(u0, w))))?;
    } else {
        u1 = orthonormal_complement(u0);
    }
    let u2;
    if s2 > tol {
        let w = mat3_vec(c, vecs[2]);
        let w = sub3(sub3(w, scale3(u0, dot3(u0, w))), scale3(u1, dot3(u1, w)));
        u2 = normalize3(w)?;
    } else {
        u2 = cross3(u0, u1);
    }
    let mut u = [u0, u1, u2];
    let mut r = mat3_mul(u, mat3_transpose(vecs));
    if mat3_det(r) < 0.0 {
        u[2] = scale3(u[2], -1.0);
        r = mat3_mul(u, mat3_transpose(vecs));
    }
    Some(r)
}

// ============================================================================
// Quaternions (x, y, z, w)
// ============================================================================

/// Convert a rotation matrix (column-major) to a unit quaternion.
/// Mirrors `quat_from_mat3` in `skin_transfer.wgsl`.
pub fn quat_from_mat3(m: Mat3) -> [f32; 4] {
    let m00 = m[0][0];
    let m11 = m[1][1];
    let m22 = m[2][2];
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (m[1][2] - m[2][1]) / s,
            (m[2][0] - m[0][2]) / s,
            (m[0][1] - m[1][0]) / s,
            0.25 * s,
        ]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).max(1.0e-12).sqrt() * 2.0;
        [
            0.25 * s,
            (m[1][0] + m[0][1]) / s,
            (m[2][0] + m[0][2]) / s,
            (m[1][2] - m[2][1]) / s,
        ]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).max(1.0e-12).sqrt() * 2.0;
        [
            (m[1][0] + m[0][1]) / s,
            0.25 * s,
            (m[2][1] + m[1][2]) / s,
            (m[2][0] - m[0][2]) / s,
        ]
    } else {
        let s = (1.0 + m22 - m00 - m11).max(1.0e-12).sqrt() * 2.0;
        [
            (m[2][0] + m[0][2]) / s,
            (m[2][1] + m[1][2]) / s,
            0.25 * s,
            (m[0][1] - m[1][0]) / s,
        ]
    };
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 0.0 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Rotate `v` by unit quaternion `q = (x,y,z,w)`.  Mirrors `quat_rotate`.
pub fn quat_rotate(q: [f32; 4], v: Vec3m) -> Vec3m {
    let qv = [q[0], q[1], q[2]];
    let t = scale3(cross3(qv, v), 2.0);
    add3(v, add3(scale3(t, q[3]), cross3(qv, t)))
}

/// Conjugate (inverse for unit quaternions).
pub fn quat_conjugate(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Quaternion product `a * b` (apply `b` first, then `a`).
pub fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

// ============================================================================
// Delta Mush reference (mirrors cs_skin_dm_apply)
// ============================================================================

/// Apply the Delta Mush correction from the final smoothed deformed positions.
///
/// Returns `(positions, rotations)` where `rotations[i]` is the unit
/// quaternion of the local rotation estimate (identity when degenerate).
pub fn apply_delta_mush_reference(
    raw: &[Vec3m],
    smoothed_final: &[Vec3m],
    dm_vertices: &[SkinDmVertex],
    csr: &LaplacianCsr,
    params: SkinDmParams,
) -> Result<(Vec<Vec3m>, Vec<[f32; 4]>), SkinPrecomputeError> {
    let n = raw.len();
    if smoothed_final.len() != n || dm_vertices.len() != n || csr.vertex_count() != n {
        return Err(SkinPrecomputeError::InvalidInput(
            "Delta Mush reference: length mismatch".to_owned(),
        ));
    }
    let mut out = vec![[0.0_f32; 3]; n];
    let mut rotations = vec![[0.0_f32, 0.0, 0.0, 1.0]; n];
    let use_mask = (params.flags & SKIN_DM_FLAG_USE_MASK) != 0;
    for i in 0..n {
        let s_i = smoothed_final[i];
        let dv = dm_vertices[i];
        let rest_i = [dv.rest_smoothed_mask[0], dv.rest_smoothed_mask[1], dv.rest_smoothed_mask[2]];
        let mut cov = mat3_zero();
        let mut wsum = 0.0_f32;
        let a = csr.offsets[i] as usize;
        let b = csr.offsets[i + 1] as usize;
        for k in a..b {
            let j = csr.neighbors[k] as usize;
            let w = csr.weights[k];
            let ds = sub3(smoothed_final[j], s_i);
            let d = &dm_vertices[j].rest_smoothed_mask;
            let dr = [d[0] - rest_i[0], d[1] - rest_i[1], d[2] - rest_i[2]];
            for col in 0..3 {
                // cov[col][row] += w * ds[row] * dr[col]
                cov[col][0] += w * ds[0] * dr[col];
                cov[col][1] += w * ds[1] * dr[col];
                cov[col][2] += w * ds[2] * dr[col];
            }
            wsum += w;
        }
        let raw_i = raw[i];
        out[i] = raw_i;
        let cov_norm = (dot3(cov[0], cov[0]) + dot3(cov[1], cov[1]) + dot3(cov[2], cov[2])).sqrt();
        let valid = wsum > 1.0e-8 && cov_norm > params.covariance_eps;
        if !valid {
            continue;
        }
        let rot = match polar_rotation_from_covariance(cov) {
            Some(r) => r,
            None => continue,
        };
        let q = quat_from_mat3(rot);
        rotations[i] = q;
        let t = [dv.frame_t[0], dv.frame_t[1], dv.frame_t[2]];
        let bvec = [dv.frame_b[0], dv.frame_b[1], dv.frame_b[2]];
        let nvec = cross3(t, bvec);
        let delta_world = add3(
            add3(scale3(t, dv.delta_local[0]), scale3(bvec, dv.delta_local[1])),
            scale3(nvec, dv.delta_local[2]),
        );
        let mut dm_pos = add3(s_i, quat_rotate(q, delta_world));
        if params.delta_clamp_m > 1.0e-6 {
            let correction = sub3(dm_pos, raw_i);
            let clen = length3(correction);
            if clen > params.delta_clamp_m && clen > 1.0e-12 {
                dm_pos = add3(raw_i, scale3(correction, params.delta_clamp_m / clen));
            }
        }
        let mask = if use_mask {
            dv.rest_smoothed_mask[3].clamp(0.0, 1.0)
        } else {
            1.0
        };
        for c in 0..3 {
            out[i][c] = raw_i[c] + mask * (dm_pos[c] - raw_i[c]);
        }
    }
    Ok((out, rotations))
}

/// Full reference frame: `K` smoothing steps then Delta Mush apply.
pub fn delta_mush_reference(
    raw: &[Vec3m],
    csr: &LaplacianCsr,
    dm_vertices: &[SkinDmVertex],
    iterations: u32,
    lambda: f32,
    params: SkinDmParams,
) -> Result<(Vec<Vec3m>, Vec<Vec3m>, Vec<[f32; 4]>), SkinPrecomputeError> {
    let mut smoothed = raw.to_vec();
    for _ in 0..iterations {
        smoothed = smooth_positions_once(&smoothed, csr, lambda);
    }
    let (out, rotations) = apply_delta_mush_reference(raw, &smoothed, dm_vertices, csr, params)?;
    Ok((out, smoothed, rotations))
}

// ============================================================================
// Direct Delta Mush reference (mirrors cs_skin_ddm_eval)
// ============================================================================

/// Reference evaluation of the Direct Delta Mush operator.
///
/// `joint_matrices` are column-major model-space rest→pose matrices
/// (`m[col][row]`, translation in column 3), one per joint.
pub fn evaluate_direct_delta_mush_reference(
    rest_positions: &[Vec3m],
    omega: &[DdmOmega],
    joint_count: usize,
    joint_matrices: &[Mat4],
) -> Result<Vec<Vec3m>, SkinPrecomputeError> {
    let n = rest_positions.len();
    if joint_count == 0
        || omega.len() != n * joint_count
        || joint_matrices.len() != joint_count
    {
        return Err(SkinPrecomputeError::InvalidInput(format!(
            "DDM reference length mismatch: n={n}, joints={joint_count}, omega={}, matrices={}",
            omega.len(),
            joint_matrices.len()
        )));
    }
    let mut out = vec![[0.0_f32; 3]; n];
    for i in 0..n {
        let mut qmat = [[0.0_f32; 4]; 4]; // column-major 4x4
        for j in 0..joint_count {
            let o = omega[i * joint_count + j];
            let om = [
                [o.a[0], o.a[1], o.a[2], o.a[3]],
                [o.a[1], o.b[0], o.b[1], o.b[2]],
                [o.a[2], o.b[1], o.b[3], o.c[0]],
                [o.a[3], o.b[2], o.c[0], o.c[1]],
            ];
            let m = joint_matrices[j];
            for col in 0..4 {
                for row in 0..4 {
                    let mut s = 0.0_f32;
                    for k in 0..4 {
                        s += m[k][row] * om[col][k];
                    }
                    qmat[col][row] += s;
                }
            }
        }
        let denom = qmat[3][3];
        if denom.abs() < 1.0e-12 || !denom.is_finite() {
            return Err(SkinPrecomputeError::InvalidInput(format!(
                "DDM refererence vertex {i} has degenerate homogeneous denominator {denom}"
            )));
        }
        let inv_d = 1.0 / denom;
        let q_rot = [qmat[3][0] * inv_d, qmat[3][1] * inv_d, qmat[3][2] * inv_d];
        let p_row = [qmat[0][3] * inv_d, qmat[1][3] * inv_d, qmat[2][3] * inv_d];
        let mut q3 = mat3_zero();
        for col in 0..3 {
            for row in 0..3 {
                q3[col][row] = qmat[col][row] * inv_d;
            }
        }
        let mut s_mat = q3;
        for col in 0..3 {
            for row in 0..3 {
                s_mat[col][row] -= q_rot[row] * p_row[col];
            }
        }
        let rot = polar_rotation_from_covariance(s_mat).unwrap_or_else(mat3_identity);
        let t = sub3(q_rot, mat3_vec(rot, p_row));
        out[i] = add3(mat3_vec(rot, rest_positions[i]), t);
    }
    Ok(out)
}

// ============================================================================
// Skin slide reference (mirrors cs_skin_slide)
// ============================================================================

/// Capsule push-out loop over all landmarks (mirrors `project_landmarks`).
pub fn project_landmarks_reference(
    p_in: Vec3m,
    clearance: f32,
    fallback_dir: Vec3m,
    landmarks: &[SkinLandmark],
) -> Vec3m {
    let mut p = p_in;
    let clearance = clearance.max(0.0);
    for lm in landmarks {
        let a = [lm.a_radius[0], lm.a_radius[1], lm.a_radius[2]];
        let b = [lm.b_radius[0], lm.b_radius[1], lm.b_radius[2]];
        let ab = sub3(b, a);
        let denom = dot3(ab, ab).max(1.0e-12);
        let t = (dot3(sub3(p, a), ab) / denom).clamp(0.0, 1.0);
        let c = add3(a, scale3(ab, t));
        let r = lm.a_radius[3] + (lm.b_radius[3] - lm.a_radius[3]) * t + clearance;
        let v = sub3(p, c);
        let dist = length3(v);
        if dist < r {
            let dir = if dist > 1.0e-8 {
                scale3(v, 1.0 / dist)
            } else {
                fallback_dir
            };
            p = add3(c, scale3(dir, r));
        }
    }
    p
}

/// One frame of the Lagrangian-on-Lagrangian skin slide compute pass.
///
/// `state_in[i]` is the previous world-space tangential slip vector (xyz),
/// written back by the previous frame in `state_out[i]`; `.w` carries the
/// mask.  Returns `(skin_out, state_out)`.
///
/// Mirrors `cs_skin_slide` in `skin_slide.wgsl` (no hidden state beyond the
/// buffers passed in).
#[allow(clippy::too_many_arguments)]
pub fn slide_step_reference(
    skin_in: &[Vec3m],
    substrate_pos: &[Vec3m],
    substrate_normal: &[Vec3m],
    slide_vertex: &[SkinSlideVertex],
    state_in: &[Vec3m],
    landmarks: &[SkinLandmark],
    csr: &LaplacianCsr,
    params: SkinSlideParams,
) -> Result<(Vec<Vec3m>, Vec<Vec3m>), SkinPrecomputeError> {
    let n = skin_in.len();
    if substrate_pos.len() != n
        || substrate_normal.len() != n
        || slide_vertex.len() != n
        || state_in.len() != n
        || csr.vertex_count() != n
    {
        return Err(SkinPrecomputeError::InvalidInput(
            "slide reference length mismatch".to_owned(),
        ));
    }
    let landmark_count = (params.landmark_count as usize).min(landmarks.len());
    let lms = &landmarks[..landmark_count];
    let mut skin_out = vec![[0.0_f32; 3]; n];
    let mut state_out = vec![[0.0_f32; 3]; n];
    let dt = params.dt_s.max(0.0);
    let rate_cap = params.max_slip_rate_m_per_s.max(0.0) * dt;
    let iters = params.projection_iterations.min(SKIN_SLIDE_MAX_PROJECTION_ITERATIONS);

    for i in 0..n {
        let sv = slide_vertex[i];
        let n_i = normalize3(substrate_normal[i]).unwrap_or([0.0, 1.0, 0.0]);
        let base = add3(substrate_pos[i], scale3(n_i, sv.offset_m));
        let x_in = skin_in[i];
        let mask = sv.mask.clamp(0.0, 1.0);
        let u_want = tangent_project(sub3(x_in, base), n_i);
        let u_prev = tangent_project(state_in[i], n_i);
        let friction = sv.friction.clamp(0.0, 0.9995);
        let mut d = add3(u_prev, scale3(sub3(u_want, u_prev), 1.0 - friction));
        d = add3(u_prev, clamp_len(sub3(d, u_prev), rate_cap));
        let limit = sv.limit_m.max(0.0) * mask;
        d = clamp_len(tangent_project(d, n_i), limit);

        if (params.flags & SKIN_SLIDE_FLAG_SMOOTH_SLIP) != 0 && sv.smoothness > 1.0e-4 {
            let a = csr.offsets[i] as usize;
            let b = csr.offsets[i + 1] as usize;
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for k in a..b {
                let w = csr.weights[k];
                let nb = tangent_project(state_in[csr.neighbors[k] as usize], n_i);
                acc[0] += w * nb[0];
                acc[1] += w * nb[1];
                acc[2] += w * nb[2];
                wsum += w;
            }
            if wsum > 1.0e-6 {
                let avg = scale3(acc, 1.0 / wsum);
                let sm = sv.smoothness.clamp(0.0, 1.0);
                d = clamp_len(
                    tangent_project(add3(d, scale3(sub3(avg, d), sm)), n_i),
                    limit,
                );
            }
        }

        let mut x = add3(base, d);
        for _ in 0..iters {
            if (params.flags & SKIN_SLIDE_FLAG_PROJECT_LANDMARKS) != 0 {
                x = project_landmarks_reference(x, sv.clearance_m, n_i, lms);
            }
            d = clamp_len(tangent_project(sub3(x, base), n_i), limit);
            x = add3(base, d);
        }
        if (params.flags & SKIN_SLIDE_FLAG_PROJECT_LANDMARKS) != 0 {
            x = project_landmarks_reference(x, sv.clearance_m, n_i, lms);
        }
        let result = add3(x_in, scale3(sub3(x, x_in), mask));
        skin_out[i] = result;
        state_out[i] = tangent_project(sub3(x, base), n_i);
    }
    Ok((skin_out, state_out))
}

/// Reset the slide state and pass the input skin through unchanged.
/// Mirrors `cs_skin_slide_reset`.
pub fn slide_reset_reference(skin_in: &[Vec3m]) -> (Vec<Vec3m>, Vec<Vec3m>) {
    (skin_in.to_vec(), vec![[0.0_f32; 3]; skin_in.len()])
}

// ============================================================================
// Strain tensor reference (mirrors cs_skin_strain)
// ============================================================================

/// Reference implementation of `cs_skin_strain`.
///
/// `positions` — post-slide skin positions (world/object, metres).
/// `rest_positions` — bind positions.
/// `rotations` — unit quaternions written by `cs_skin_dm_apply` /
/// `cs_skin_ddm_eval` (the local rotation from smoothed rest to deformed).
/// `strain_rest` — precomputed rest helpers.
#[allow(clippy::too_many_arguments)]
pub fn compute_strain_tensor_reference(
    positions: &[Vec3m],
    rest_positions: &[Vec3m],
    dm_vertices: &[SkinDmVertex],
    rotations: &[[f32; 4]],
    csr: &LaplacianCsr,
    strain_rest: &[SkinStrainRest],
    params: SkinStrainParams,
) -> Result<Vec<SkinStrainTensor>, SkinPrecomputeError> {
    let n = positions.len();
    if rest_positions.len() != n
        || dm_vertices.len() != n
        || rotations.len() != n
        || strain_rest.len() != n
        || csr.vertex_count() != n
    {
        return Err(SkinPrecomputeError::InvalidInput(
            "strain reference length mismatch".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let dm = dm_vertices[i];
        let rest = strain_rest[i];
        let t = [dm.frame_t[0], dm.frame_t[1], dm.frame_t[2]];
        let b = [dm.frame_b[0], dm.frame_b[1], dm.frame_b[2]];
        let r_i = rest_positions[i];
        let p_i = positions[i];
        let mut q = rotations[i];
        let ql = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if ql < 1.0e-6 {
            q = [0.0, 0.0, 0.0, 1.0];
        } else {
            q = [q[0] / ql, q[1] / ql, q[2] / ql, q[3] / ql];
        }
        // B = Σ w * outer(dx2, dr2)  (2x2, column-major columns stored separately)
        let mut b0 = [0.0_f32; 2]; // column 0
        let mut b1 = [0.0_f32; 2]; // column 1
        let a = csr.offsets[i] as usize;
        let bb = csr.offsets[i + 1] as usize;
        for k in a..bb {
            let j = csr.neighbors[k] as usize;
            let w = csr.weights[k];
            let dr_world = sub3(rest_positions[j], r_i);
            let dr2 = [dot3(dr_world, t), dot3(dr_world, b)];
            let dx_world = sub3(positions[j], p_i);
            let dx_local = quat_rotate(quat_conjugate(q), dx_world);
            let dx2 = [dx_local[0], dx_local[1]];
            b0[0] += w * dx2[0] * dr2[0];
            b0[1] += w * dx2[1] * dr2[0];
            b1[0] += w * dx2[0] * dr2[1];
            b1[1] += w * dx2[1] * dr2[1];
        }
        let inv = rest.inv_metric;
        // F = B * H^-1, identity fallback if the rest metric was degenerate.
        let mut f0 = [1.0_f32, 0.0]; // column 0 of F
        let mut f1 = [0.0_f32, 1.0]; // column 1 of F
        if inv[3] > 0.0 {
            let h0 = [inv[0], inv[1]];
            let h1 = [inv[1], inv[2]];
            f0 = [
                b0[0] * h0[0] + b1[0] * h0[1],
                b0[1] * h0[0] + b1[1] * h0[1],
            ];
            f1 = [
                b0[0] * h1[0] + b1[0] * h1[1],
                b0[1] * h1[0] + b1[1] * h1[1],
            ];
        }
        // C2 = F^T F
        let c00 = f0[0] * f0[0] + f0[1] * f0[1];
        let c01 = f0[0] * f1[0] + f0[1] * f1[1];
        let c11 = f1[0] * f1[0] + f1[1] * f1[1];
        let tr = c00 + c11;
        let disc = ((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01).max(0.0).sqrt();
        let l1 = 0.5 * (tr + disc);
        let l2 = 0.5 * (tr - disc);
        let s1 = l1.max(0.0).sqrt();
        let s2 = l2.max(0.0).sqrt();
        let mut axis2 = [1.0_f32, 0.0];
        if c01.abs() > 1.0e-12 {
            if let Some(v) = normalize3([c01, l1 - c00, 0.0]) {
                axis2 = [v[0], v[1]];
            }
        } else if c11 > c00 {
            axis2 = [0.0, 1.0];
        }
        let theta = axis2[1].atan2(axis2[0]);
        let shear = 0.5 * (f1[0] - f0[1]).abs();
        let tension = (s1 - 1.0).max(0.0);
        let compression = (1.0 - s2).max(0.0);
        let span_t = (params.tension_full - params.tension_onset).max(1.0e-5);
        let span_c = (params.compression_full - params.compression_onset).max(1.0e-5);
        let w_t = smoothstep01((tension - params.tension_onset) / span_t);
        let w_c = smoothstep01((compression - params.compression_onset) / span_c).sqrt();
        let w_rest = (0.5 * (w_t + w_c)).clamp(0.0, 1.0) * rest.detail[2].clamp(0.0, 1.0);
        let pore_open = (1.0 + params.pore_scale_gain * (0.5 * (s1 + s2) - 1.0)).clamp(0.25, 2.0);
        out.push(SkinStrainTensor {
            f_tangent: [f0[0], f0[1], f1[0], f1[1]],
            principal: [s1, s2, theta, shear],
            blend: [w_c, w_t, w_rest, pore_open],
            restline: [rest.detail[0], rest.detail[1], rest.detail[2], rest.detail[3]],
        });
    }
    Ok(out)
}

/// Default identity 4×4 matrix (column-major).
pub fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Build a column-major rigid transform from a unit quaternion and translation.
pub fn mat4_from_quat_translation(q: [f32; 4], t: Vec3m) -> Mat4 {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0],
        [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0],
        [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::precompute::{
        build_rest_laplacian, precompute_delta_mush, precompute_strain_rest,
        DeltaMushPrecomputeParams, LaplacianWeights,
    };

    fn cube() -> (Vec<Vec3m>, Vec<[u32; 3]>) {
        let pos = vec![
            [-1.0_f32, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ];
        (pos, tris)
    }

    fn grid() -> (Vec<Vec3m>, Vec<[u32; 3]>) {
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
                tris.push([idx(x, y), idx(x + 1, y), idx(x, y + 1)]);
                tris.push([idx(x + 1, y), idx(x + 1, y + 1), idx(x, y + 1)]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn polar_rotation_recovers_a_known_rotation() {
        let q = [0.0_f32, 0.0, 0.258819, 0.9659258]; // 30 degrees about z
        let r = [
            [0.8660254, 0.5, 0.0],
            [-0.5, 0.8660254, 0.0],
            [0.0, 0.0, 1.0],
        ];
        // R * diag(1.2, 0.8, 0.5)
        let c = [
            [0.8660254 * 1.2, 0.5 * 1.2, 0.0],
            [-0.5 * 0.8, 0.8660254 * 0.8, 0.0],
            [0.0, 0.0, 0.5],
        ];
        let got = polar_rotation_from_covariance(c).unwrap();
        for col in 0..3 {
            for row in 0..3 {
                assert!((got[col][row] - r[col][row]).abs() < 1e-5, "{col}:{row}");
            }
        }
        assert!((mat3_det(got) - 1.0).abs() < 1e-5);
        let qq = quat_from_mat3(got);
        let v = [0.3, -0.7, 0.2];
        let a = quat_rotate(qq, v);
        let b = mat3_vec(r, v);
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-5);
        }
        let _ = q;
    }

    #[test]
    fn delta_mush_reproduces_rest_and_follows_rigid_motion() {
        // A cube has a full-rank 3D neighbour covariance at every vertex, so
        // the rotation estimate is unambiguous (a UV sphere's duplicated pole
        // vertices have rank-2 covariances - documented limitation).
        let (pos, tris) = cube();
        let csr = build_rest_laplacian(&pos, &tris, LaplacianWeights::Uniform).unwrap();
        let pre = precompute_delta_mush(&pos, &tris, &csr, DeltaMushPrecomputeParams::default(), None)
            .unwrap();
        let params = SkinDmParams::default();
        let (out, smoothed, _rot) =
            delta_mush_reference(&pos, &csr, &pre.vertices, 10, 0.5, params).unwrap();
        // Rest-pose fixed point.
        let mut max_err = 0.0_f32;
        for i in 0..pos.len() {
            for c in 0..3 {
                max_err = max_err.max((out[i][c] - pos[i][c]).abs());
                max_err = max_err.max((smoothed[i][c] - pre.rest_smoothed[i][c]).abs());
            }
        }
        assert!(max_err < 2e-3, "rest DM error {max_err}");

        // Rigid motion commutes through the estimated rotations and deltas.
        let angle = 0.6_f32;
        // Unit quaternion for rotation about X by `angle`.
        let q = [(angle * 0.5).sin(), 0.0, 0.0, (angle * 0.5).cos()];
        let t = [0.4_f32, -0.2, 0.9];
        let moved: Vec<Vec3m> = pos
            .iter()
            .map(|p| add3(quat_rotate(q, *p), t))
            .collect();
        let moved_smoothed: Vec<Vec3m> = pre
            .rest_smoothed
            .iter()
            .map(|p| add3(quat_rotate(q, *p), t))
            .collect();
        let _ = q;
        let (o2, _r2) =
            apply_delta_mush_reference(&moved, &moved_smoothed, &pre.vertices, &csr, params).unwrap();
        let mut max_err2 = 0.0_f32;
        for i in 0..pos.len() {
            let expect = add3(quat_rotate(q, pos[i]), t);
            for c in 0..3 {
                max_err2 = max_err2.max((o2[i][c] - expect[c]).abs());
            }
        }
        assert!(max_err2 < 3e-3, "rigid DM error {max_err2}");
    }

    #[test]
    fn strain_reports_tension_compression_and_pore_opening() {
        let (pos, tris) = grid();
        let csr = build_rest_laplacian(&pos, &tris, LaplacianWeights::Uniform).unwrap();
        let pre = precompute_delta_mush(&pos, &tris, &csr, DeltaMushPrecomputeParams::default(), None)
            .unwrap();
        let rest_helpers = precompute_strain_rest(&pos, &csr, &pre.vertices, None, 0.5, 0.7).unwrap();
        let params = SkinStrainParams::default();

        // Rest pose: identity, no wrinkle weights.
        let ids = vec![[0.0_f32, 0.0, 0.0, 1.0]; pos.len()];
        let t_rest = compute_strain_tensor_reference(
            &pos, &pos, &pre.vertices, &ids, &csr, &rest_helpers, params,
        )
        .unwrap();
        for t in &t_rest {
            assert!((t.principal[0] - 1.0).abs() < 1e-4);
            assert!((t.principal[1] - 1.0).abs() < 1e-4);
            assert_eq!(t.blend[0], 0.0);
            assert_eq!(t.blend[1], 0.0);
            assert!((t.blend[3] - 1.0).abs() < 1e-6);
        }

        // Stretch 1.15 in X, compress 0.90 in Y (in-plane).
        let stretched: Vec<Vec3m> = pos.iter().map(|p| [p[0] * 1.15, p[1] * 0.90, p[2]]).collect();
        let t_st = compute_strain_tensor_reference(
            &stretched, &pos, &pre.vertices, &ids, &csr, &rest_helpers, params,
        )
        .unwrap();
        let interior = 5usize;
        let s1 = t_st[interior].principal[0];
        let s2 = t_st[interior].principal[1];
        assert!((s1 - 1.15).abs() < 2e-3, "s1 {s1}");
        assert!((s2 - 0.90).abs() < 2e-3, "s2 {s2}");
        assert!(t_st[interior].blend[1] > 0.5, "tension weight {}", t_st[interior].blend[1]);
        assert!(t_st[interior].blend[0] > 0.5, "compression weight {}", t_st[interior].blend[0]);
        assert!((t_st[interior].blend[3] - 1.015).abs() < 2e-3);
    }

    #[test]
    fn slide_limit_mask_and_landmark_projection() {
        let n = 1usize;
        let csr = LaplacianCsr {
            offsets: vec![0, 0],
            neighbors: vec![],
            weights: vec![],
        };
        assert_eq!(csr.vertex_count(), n);
        let skin_in = [[0.02_f32, 0.0, 0.01]];
        let substrate = [[0.0_f32, 0.0, 0.0]];
        let normal = [[0.0_f32, 0.0, 1.0]];
        let mut sv = SkinSlideVertex {
            limit_m: 0.01,
            offset_m: 0.01,
            mask: 1.0,
            friction: 0.0,
            ..Default::default()
        };
        let mut params = SkinSlideParams {
            vertex_count: 1,
            flags: 0,
            max_slip_rate_m_per_s: 100.0,
            ..Default::default()
        };
        let state0 = [[0.0_f32; 3]];
        let (out, st) = slide_step_reference(
            &skin_in, &substrate, &normal, &[sv], &state0, &[], &csr, params,
        )
        .unwrap();
        assert!((out[0][0] - 0.01).abs() < 1e-5, "limit clamp {:?}", out[0]);
        assert!((out[0][2] - 0.01).abs() < 1e-5);
        assert!((st[0][0] - 0.01).abs() < 1e-5);

        // Falloff mask scales both limit and contribution.
        sv.mask = 0.5;
        let (out_m, st_m) = slide_step_reference(
            &skin_in, &substrate, &normal, &[sv], &state0, &[], &csr, params,
        )
        .unwrap();
        assert!((out_m[0][0] - 0.0125).abs() < 1e-5, "masked out {:?}", out_m[0]);
        assert!((st_m[0][0] - 0.005).abs() < 1e-5);

        // Landmark non-penetration: start inside a sphere; the final hard
        // projection must leave the vertex at radius >= r + clearance.
        let mut sv2 = sv;
        sv2.limit_m = 0.0;
        sv2.mask = 1.0;
        sv2.offset_m = 0.05;
        sv2.clearance_m = 0.01;
        let skin_inside = [[0.0_f32, 0.0, 0.05]];
        let landmarks = [SkinLandmark::sphere([0.0, 0.0, 0.0], 0.2)];
        params.flags = SKIN_SLIDE_FLAG_PROJECT_LANDMARKS;
        params.landmark_count = 1;
        let (out_l, _) = slide_step_reference(
            &skin_inside, &substrate, &normal, &[sv2], &state0, &landmarks, &csr, params,
        )
        .unwrap();
        let radius = length3(out_l[0]);
        assert!(radius >= 0.2099, "landmark push radius {radius}");

        // Reset clears the state.
        let (r_out, r_state) = slide_reset_reference(&skin_in);
        assert_eq!(r_out, skin_in.to_vec());
        assert_eq!(r_state[0], [0.0, 0.0, 0.0]);
    }
}
