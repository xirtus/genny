// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! CPU math oracle for the anatomy compute core.
//!
//! These functions mirror the WGSL formulas one-to-one (same operation
//! order, same guards) and are used by the finite-difference tests in
//! `tests.rs`.  They are also useful to an importer that wants to bake
//! inverse rest shapes / masses / capsule outputs without touching the GPU.
//!
//! # Conventions
//!
//! * `Mat3 = [[f32; 3]; 3]` is **column-major**: `m[col][row]`, exactly like
//!   WGSL `mat3x3<f32>` indexing.
//! * `F = Ds * Dm^-1`, `Ds = [x1-x0, x2-x0, x3-x0]`, `Ds = Dm` at rest.
//! * `P = dPsi/dF`, `grad_k = dPsi/dx_k = P * d_k`, with the shape-gradient
//!   vectors `d_k = dF/dx_k` collected by [`shape_grads`].
//! * The VBD block Hessian returned by [`tet_oracle`] is the **diagonal**
//!   `d^2 Psi / dx_k^2` block only (3x3), as VBD requires.
//!
//! # Elastic model (stable Neo-Hookean, Smith/de Goes/Kim 2018, Eq. 14)
//!
//! ```text
//! Psi(F) = mu/2 (I_C - 3) + lambda/2 (J - alpha)^2 - mu/2 ln(I_C + 1)
//! alpha  = 1 + mu/lambda - mu/(4 lambda)
//! P(F)   = mu (1 - 1/(I_C+1)) F + lambda (J - alpha) cof(F)
//! I_C    = tr(F^T F),  J = det(F),  cof(F) = [f1 x f2, f2 x f0, f0 x f1] (columns)
//! ```
//!
//! The Hessian needs no `log J`, so the energy is finite even for an
//! inverted tet (J <= 0): that is the whole point of the stable model.  The
//! `I_C + 1` origin barrier keeps the energy coercive as any singular value
//! goes to zero.
//!
//! # Fiber (Hill-type, anisotropic)
//!
//! With reference unit fiber `a`, fiber stretch `lam = |F a|` and unit
//! current fiber `ac = F a / lam`:
//!
//! ```text
//! Psi_f = tau * lam + k_p/2 * max(lam - 1, 0)^2
//! tau   = T_act + k_p max(lam - 1, 0)                    (nominal stress, Pa)
//! T_act = sigma_max * act * gain * f_L(lam) * f_V(lam_dot)
//! f_L   = exp(-((lam - 1)/w)^2)                          (Thelen 2003)
//! f_V   = n0 (1 - s)/(s + n0),  s = -lam_dot/v_max, s >= 0  (Hill, shortening)
//!       = min(1 + (ecc - 1) * lam_dot/v_max, ecc), lam_dot > 0 (eccentric cap)
//! ```
//!
//! `T_act` is evaluated once per substep in the tension pass and then held
//! constant during the VBD sweeps ("lagged tension").  The force and block
//! Hessian that the sweeps see are therefore exactly the gradient / diagonal
//! Hessian of `tau * lam` with frozen `tau`:
//!
//! ```text
//! d(tau lam)/dF      = tau ac (x) a
//! block Hessian (k) = tau/lam * (a . d_k)^2 * (I - ac ac^T)   (PSD for tau >= 0)
//! ```

use super::contract::{GroupState, TetInvRest, group_flags};

/// 3-component vector.
pub type Vec3 = [f32; 3];
/// 3x3 matrix, column-major: `m[col][row]`.
pub type Mat3 = [[f32; 3]; 3];

/// Identity matrix.
pub const IDENTITY3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Default floor applied to the fiber stretch when evaluating `ac = F a / |F a|`.
pub const FIBER_LAMBDA_FLOOR: f32 = 1e-4;

#[inline]
pub fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale3(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn len3(a: Vec3) -> f32 {
    dot3(a, a).sqrt()
}
#[inline]
pub fn normalize3(a: Vec3) -> Option<Vec3> {
    let l = len3(a);
    if l > 1e-20 && l.is_finite() { Some(scale3(a, 1.0 / l)) } else { None }
}

/// Build a column-major matrix from three columns.
#[inline]
pub fn mat3_from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Mat3 {
    [c0, c1, c2]
}

/// `a * b` (column-major).
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2];
        }
    }
    out
}

/// `m * v`.
#[inline]
pub fn mat3_vec(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Transpose.
pub fn mat3_transpose(m: &Mat3) -> Mat3 {
    let mut out = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = m[r][c];
        }
    }
    out
}

/// Determinant via the first column triple product.
#[inline]
pub fn mat3_det(m: &Mat3) -> f32 {
    dot3(m[0], cross3(m[1], m[2]))
}

/// Cofactor matrix `cof(F)` (columns `f1 x f2, f2 x f0, f0 x f1`).
#[inline]
pub fn mat3_cofactor(m: &Mat3) -> Mat3 {
    [cross3(m[1], m[2]), cross3(m[2], m[0]), cross3(m[0], m[1])]
}

/// Inverse; `None` if singular.
pub fn mat3_inv(m: &Mat3) -> Option<Mat3> {
    let det = mat3_det(m);
    if !det.is_finite() || det.abs() < 1e-20 {
        return None;
    }
    let cof = mat3_cofactor(m);
    let t = mat3_transpose(&cof);
    let inv = 1.0 / det;
    Some([
        scale3(t[0], inv),
        scale3(t[1], inv),
        scale3(t[2], inv),
    ])
}

/// Outer product `v v^T` as a column-major matrix.
pub fn outer3(v: Vec3) -> Mat3 {
    [
        [v[0] * v[0], v[0] * v[1], v[0] * v[2]],
        [v[1] * v[0], v[1] * v[1], v[1] * v[2]],
        [v[2] * v[0], v[2] * v[1], v[2] * v[2]],
    ]
}

/// `dst += s * src`.
pub fn mat3_add_scaled(dst: &mut Mat3, src: &Mat3, s: f32) {
    for c in 0..3 {
        for r in 0..3 {
            dst[c][r] += s * src[c][r];
        }
    }
}

/// `dst += s * I`.
pub fn mat3_add_identity_scaled(dst: &mut Mat3, s: f32) {
    dst[0][0] += s;
    dst[1][1] += s;
    dst[2][2] += s;
}

/// Convert a padded WGSL-style `mat3x3<f32>` (48 B) into a compact `Mat3`.
pub fn tet_inv_rest_to_mat3(t: &TetInvRest) -> Mat3 {
    [
        [t[0][0], t[0][1], t[0][2]],
        [t[1][0], t[1][1], t[1][2]],
        [t[2][0], t[2][1], t[2][2]],
    ]
}

/// Convert a compact `Mat3` into the padded 48-byte GPU form.
pub fn mat3_to_tet_inv_rest(m: &Mat3) -> TetInvRest {
    [
        [m[0][0], m[0][1], m[0][2], 0.0],
        [m[1][0], m[1][1], m[1][2], 0.0],
        [m[2][0], m[2][1], m[2][2], 0.0],
    ]
}

/// Compute `Dm^-1` and `|det Dm| / 6` for one tet from bind-pose positions.
///
/// `Dm`'s columns are `X_b-X_a, X_c-X_a, X_d-X_a`.  Returns `None` for a
/// degenerate tet.
pub fn rest_inverse_shape(rest: &[Vec3], tet: [u32; 4]) -> Option<(TetInvRest, f32)> {
    let x0 = *rest.get(tet[0] as usize)?;
    let x1 = *rest.get(tet[1] as usize)?;
    let x2 = *rest.get(tet[2] as usize)?;
    let x3 = *rest.get(tet[3] as usize)?;
    let dm = mat3_from_cols(sub3(x1, x0), sub3(x2, x0), sub3(x3, x0));
    let det = mat3_det(&dm);
    if !det.is_finite() || det.abs() < 1e-20 {
        return None;
    }
    let inv = mat3_inv(&dm)?;
    Some((mat3_to_tet_inv_rest(&inv), det.abs() / 6.0))
}

/// Deformation gradient `F = Ds * Dm^-1` from current positions.
pub fn deformation_gradient(pos: &[Vec3], tet: [u32; 4], inv_rest: &Mat3) -> Mat3 {
    let x0 = pos[tet[0] as usize];
    let x1 = pos[tet[1] as usize];
    let x2 = pos[tet[2] as usize];
    let x3 = pos[tet[3] as usize];
    let ds = mat3_from_cols(sub3(x1, x0), sub3(x2, x0), sub3(x3, x0));
    mat3_mul(&ds, inv_rest)
}

/// Shape-gradient vectors `d_k = dF/dx_k`, for `k = 0..4`.
///
/// `d_1,d_2,d_3` are the rows of `Dm^-1` (`inv_rest[row][k-1]` in column-major
/// storage) and `d_0 = -(d_1 + d_2 + d_3)`.
pub fn shape_grads(inv_rest: &Mat3) -> [Vec3; 4] {
    // `F = sum_k (x_{k+1} - x0) (x) row_k(B)`, so `d_{k+1}` is row `k` of
    // `Dm^-1` = WGSL column `k` (`inv_rest[k][*]`).
    let d1 = [inv_rest[0][0], inv_rest[1][0], inv_rest[2][0]];
    let d2 = [inv_rest[0][1], inv_rest[1][1], inv_rest[2][1]];
    let d3 = [inv_rest[0][2], inv_rest[1][2], inv_rest[2][2]];
    let d0 = scale3(add3(add3(d1, d2), d3), -1.0);
    [d0, d1, d2, d3]
}

/// Shape-gradient vector for one vertex; mirrors `shape_grad` in the WGSL.
pub fn shape_grad(inv_rest: &Mat3, k: usize) -> Vec3 {
    let g = shape_grads(inv_rest);
    g[k]
}

// ---------------------------------------------------------------------------
// Stable Neo-Hookean
// ---------------------------------------------------------------------------

/// Rest-stability offset `alpha = 1 + mu/lambda - mu/(4 lambda)`.
#[inline]
pub fn neo_hookean_alpha(mu: f32, lambda: f32) -> f32 {
    1.0 + mu / lambda - mu / (4.0 * lambda)
}

/// Stable Neo-Hookean energy density `Psi(F)` (Smith et al. 2018 Eq. 14).
#[inline]
pub fn neo_hookean_energy_density(f: &Mat3, mu: f32, lambda: f32) -> f32 {
    let ic = dot3(f[0], f[0]) + dot3(f[1], f[1]) + dot3(f[2], f[2]);
    let j = mat3_det(f);
    let alpha = neo_hookean_alpha(mu, lambda);
    0.5 * mu * (ic - 3.0) + 0.5 * lambda * (j - alpha) * (j - alpha) - 0.5 * mu * (ic + 1.0).ln()
}

/// First Piola-Kirchhoff stress `P = dPsi/dF`.
#[inline]
pub fn neo_hookean_pk1(f: &Mat3, mu: f32, lambda: f32) -> Mat3 {
    let ic = dot3(f[0], f[0]) + dot3(f[1], f[1]) + dot3(f[2], f[2]);
    let icp1 = ic + 1.0;
    let j = mat3_det(f);
    let alpha = neo_hookean_alpha(mu, lambda);
    let cf = mat3_cofactor(f);
    let a = mu * (1.0 - 1.0 / icp1);
    let b = lambda * (j - alpha);
    let mut p = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            p[c][r] = a * f[c][r] + b * cf[c][r];
        }
    }
    p
}

/// Diagonal 3x3 VBD block `d^2 Psi / dx_k^2` for one vertex of a tet.
///
/// Derivation from Eq. 41/22 of Smith et al. (the only non-zero terms on a
/// diagonal vertex block are the Tikhonov, Mu and volume-gradient terms; the
/// `lambda (J-alpha) d^2J/dF^2` term is identically zero on a diagonal vertex
/// block because `J` is affine in each vertex position):
///
/// ```text
/// H_k = mu (1 - 1/(I_C+1)) |d_k|^2 I
///     + 2 mu/(I_C+1)^2 (F d_k)(F d_k)^T
///     + lambda (cof F d_k)(cof F d_k)^T
/// ```
#[inline]
pub fn neo_hookean_block_hessian(f: &Mat3, d: Vec3, mu: f32, lambda: f32) -> Mat3 {
    let ic = dot3(f[0], f[0]) + dot3(f[1], f[1]) + dot3(f[2], f[2]);
    let icp1 = ic + 1.0;
    let cf = mat3_cofactor(f);
    let fd = mat3_vec(f, d);
    let cd = mat3_vec(&cf, d);
    let dd = dot3(d, d);
    let mut h = [[0.0f32; 3]; 3];
    mat3_add_identity_scaled(&mut h, mu * (1.0 - 1.0 / icp1) * dd);
    mat3_add_scaled(&mut h, &outer3(fd), 2.0 * mu / (icp1 * icp1));
    mat3_add_scaled(&mut h, &outer3(cd), lambda);
    h
}

// ---------------------------------------------------------------------------
// Hill-type fiber activation
// ---------------------------------------------------------------------------

/// Gaussian (Thelen 2003) active force-length factor, peak 1 at `lambda = 1`.
#[inline]
pub fn hill_force_length(lambda: f32, width: f32) -> f32 {
    let w = width.max(1e-3);
    let x = (lambda - 1.0) / w;
    (-x * x).exp()
}

/// Normalized Hill force-velocity factor.
///
/// * shortening (`lambda_dot < 0`, `s = -lambda_dot / v_max` in `0..1`):
///   `n0 (1 - s) / (s + n0)`, which is 1 at `s = 0` and 0 at `s = 1`.
/// * lengthening (`lambda_dot >= 0`): linear rise `1 + (ecc - 1) v/v_max`
///   capped at `ecc` (the eccentric plateau).  Hill's hyperbola is singular
///   for lengthening, hence the cap.
#[inline]
pub fn hill_force_velocity(lambda_dot: f32, v_max: f32, vmax_ratio: f32, eccentric: f32) -> f32 {
    let vmax = v_max.max(1e-4);
    let vn = lambda_dot / vmax;
    if vn < 0.0 {
        let s = -vn;
        let n0 = vmax_ratio.clamp(0.01, 1.0);
        (n0 * (1.0 - s) / (s + n0)).max(0.0)
    } else {
        let cap = eccentric.max(1.0);
        (1.0 + (cap - 1.0) * vn).min(cap)
    }
}

/// One exact-exponential activation step (`da/dt = (u - a)/tau(u)`).
///
/// On the rising side `tau = tau_act`, on the falling side `tau = tau_deact`;
/// the exact solution of the first-order ODE over `h` is used instead of an
/// Euler step so the state stays in `[0, 1]` for any step size.
#[inline]
pub fn activation_step(a: f32, target: f32, h: f32, tau_act: f32, tau_deact: f32) -> f32 {
    let a = a.clamp(0.0, 1.0);
    let u = target.clamp(0.0, 1.0);
    let tau = if u > a { tau_act } else { tau_deact }.max(1e-4);
    let e = (-h.max(0.0) / tau).exp();
    (u + (a - u) * e).clamp(0.0, 1.0)
}

/// Total nominal fiber tension `tau = T_act + k_p max(lambda-1, 0)` and the
/// active part.  Mirrors the WGSL `tension` entry point.
///
/// The per-tet gain is applied by the caller before calling (the WGSL folds
/// `fiber_gain.w * group.activation_gain` into `act`).
pub fn fiber_tension(group: &GroupState, lambda: f32, lambda_dot: f32, activation: f32, gain: f32) -> (f32, f32) {
    let mut active = 0.0f32;
    if group.flags & group_flags::ACTIVE_FIBER != 0 {
        let fl = hill_force_length(lambda, group.f_l_width);
        let fv = hill_force_velocity(lambda_dot, group.v_max, group.vmax_ratio, group.eccentric);
        active = (group.sigma_max * activation.clamp(0.0, 1.0) * gain * fl * fv).max(0.0);
    }
    let mut passive = 0.0f32;
    if group.flags & group_flags::PASSIVE_FIBER != 0 {
        passive = group.passive_fiber_k * (lambda - 1.0).max(0.0);
    }
    (active + passive, active)
}

/// Complete per-tet oracle: energy density, PK1 and, for every vertex, the
/// gradient `dPsi/dx_k` and diagonal VBD block Hessian `d^2Psi/dx_k^2`.
///
/// `tension` is the frozen *total* nominal fiber tension from the tension
/// pass, `active_tension` its active part (used for the diagnostic energy).
#[derive(Clone, Copy, Debug)]
pub struct TetOracle {
    pub energy_density: f32,
    pub pk1: Mat3,
    pub grads: [Vec3; 4],
    pub hessians: [Mat3; 4],
    pub lambda_f: f32,
    pub active_tension: f32,
    pub tension: f32,
}

/// Evaluate the full tet oracle (see module docs for the equations).
pub fn tet_oracle(
    f: &Mat3,
    inv_rest: &Mat3,
    group: &GroupState,
    fiber: Vec3,
    tension: f32,
    active_tension: f32,
) -> TetOracle {
    let mu = group.mu;
    let lambda = group.lambda;
    let ic = dot3(f[0], f[0]) + dot3(f[1], f[1]) + dot3(f[2], f[2]);
    let icp1 = ic + 1.0;
    let j = mat3_det(f);
    let alpha = neo_hookean_alpha(mu, lambda);
    let cf = mat3_cofactor(f);
    let a = mu * (1.0 - 1.0 / icp1);
    let b = lambda * (j - alpha);
    let mut pk1 = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            pk1[c][r] = a * f[c][r] + b * cf[c][r];
        }
    }
    let mut energy_density =
        0.5 * mu * (ic - 3.0) + 0.5 * lambda * (j - alpha) * (j - alpha) - 0.5 * mu * icp1.ln();

    let ds = shape_grads(inv_rest);
    let mut grads = [[0.0f32; 3]; 4];
    let mut hessians = [[[0.0f32; 3]; 3]; 4];
    for k in 0..4 {
        let d = ds[k];
        grads[k] = mat3_vec(&pk1, d);
        let fd = mat3_vec(f, d);
        let cd = mat3_vec(&cf, d);
        let dd = dot3(d, d);
        let mut h = [[0.0f32; 3]; 3];
        mat3_add_identity_scaled(&mut h, a * dd);
        mat3_add_scaled(&mut h, &outer3(fd), 2.0 * mu / (icp1 * icp1));
        mat3_add_scaled(&mut h, &outer3(cd), lambda);
        hessians[k] = h;
    }

    let fiber_enabled = group.flags & (group_flags::ACTIVE_FIBER | group_flags::PASSIVE_FIBER) != 0;
    let mut lambda_f = 1.0f32;
    if fiber_enabled {
        let fa = mat3_vec(f, fiber);
        let lam_raw = len3(fa);
        lambda_f = lam_raw.max(FIBER_LAMBDA_FLOOR);
        let ac = scale3(fa, 1.0 / lambda_f);
        let ac_outer = outer3(ac);
        let mut minus = [[0.0f32; 3]; 3];
        for c in 0..3 {
            for r in 0..3 {
                minus[c][r] = (if c == r { 1.0 } else { 0.0 }) - ac_outer[c][r];
            }
        }
        for k in 0..4 {
            let d = ds[k];
            let ad = dot3(fiber, d);
            let g = scale3(ac, tension * ad);
            grads[k] = add3(grads[k], g);
            let scale = tension / lambda_f * ad * ad;
            mat3_add_scaled(&mut hessians[k], &minus, scale);
        }
        if group.flags & group_flags::ACTIVE_FIBER != 0 {
            energy_density += active_tension * lambda_f;
        }
        if group.flags & group_flags::PASSIVE_FIBER != 0 {
            let excess = (lambda_f - 1.0).max(0.0);
            energy_density += 0.5 * group.passive_fiber_k * excess * excess;
        }
    }

    TetOracle {
        energy_density,
        pk1,
        grads,
        hessians,
        lambda_f,
        active_tension,
        tension,
    }
}

// ---------------------------------------------------------------------------
// Small linear solve used by the CPU oracle / tests
// ---------------------------------------------------------------------------

/// Solve `H x = b` for a 3x3 column-major `H`; `None` if near singular.
pub fn solve3(h: &Mat3, b: Vec3) -> Option<Vec3> {
    let det = mat3_det(h);
    if !det.is_finite() || det.abs() <= 1e-20 {
        return None;
    }
    let inv = mat3_inv(h)?;
    Some(mat3_vec(&inv, b))
}

/// True when a symmetric 3x3 matrix is positive semi-definite within `tol`
/// (Sylvester principal-minor test, in exact arithmetic).
pub fn is_psd3(m: &Mat3, tol: f32) -> bool {
    // Symmetry (relative tolerance).
    let scale = m.iter().flatten().fold(0.0f32, |a, &b| a.max(b.abs())).max(1.0);
    for c in 0..3 {
        for r in 0..3 {
            if (m[c][r] - m[r][c]).abs() > tol * scale {
                return false;
            }
        }
    }
    let m00 = m[0][0];
    let m11 = m[1][1];
    let m22 = m[2][2];
    if m00 < -tol * scale || m11 < -tol * scale || m22 < -tol * scale {
        return false;
    }
    let minor01 = m00 * m11 - m[1][0] * m[0][1];
    let minor02 = m00 * m22 - m[2][0] * m[0][2];
    let minor12 = m11 * m22 - m[2][1] * m[1][2];
    if minor01 < -tol * scale * scale
        || minor02 < -tol * scale * scale
        || minor12 < -tol * scale * scale
    {
        return false;
    }
    let det = mat3_det(m);
    det >= -tol * scale * scale * scale
}

// ---------------------------------------------------------------------------
// Masses / capsules
// ---------------------------------------------------------------------------

/// Lump each tet's mass (`tet_volume * density`) evenly over its four vertices.
pub fn lumped_vertex_mass(
    vertex_count: usize,
    tets: &[[u32; 4]],
    tet_volume: &[f32],
    tet_density: &[f32],
) -> Result<Vec<f32>, String> {
    if tets.len() != tet_volume.len() || tets.len() != tet_density.len() {
        return Err("lumped_vertex_mass: per-tet array length mismatch".into());
    }
    let mut mass = vec![0.0f32; vertex_count];
    for (i, tet) in tets.iter().enumerate() {
        if tet.iter().any(|&v| v as usize >= vertex_count) {
            return Err(format!("lumped_vertex_mass: tet {i} has an out-of-range vertex"));
        }
        let share = 0.25 * tet_volume[i] * tet_density[i];
        for &v in tet {
            mass[v as usize] += share;
        }
    }
    Ok(mass)
}

/// Solve the crowd capsule's scalar active equilibrium
/// `mu (lam - lam^-2) + sigma_max act f_L(lam) = 0` with the same damped
/// Newton iteration the crowd WGSL uses (`iterations` steps).
///
/// The capsule is modelled as a homogeneous incompressible uniaxial block with
/// fiber along its axis: `F = diag(lam, lam^-1/2, lam^-1/2)`.  This is a render
/// LOD proxy only.  Returns `lambda_eq` in `[min_stretch, 1]`.
pub fn capsule_equilibrium_stretch(
    mu: f32,
    sigma_max: f32,
    activation: f32,
    f_l_width: f32,
    iterations: u32,
    min_stretch: f32,
) -> f32 {
    let mu = mu.max(1e-6);
    let w = f_l_width.max(1e-3);
    let act = activation.clamp(0.0, 1.0);
    let lam_min = min_stretch.clamp(0.05, 0.9);
    let mut lam = 1.0f32;
    for _ in 0..iterations.max(1) {
        let dl = lam - 1.0;
        let fl = (-(dl * dl) / (w * w)).exp();
        let tension = (sigma_max * act * fl).max(0.0);
        let dfl = -2.0 * dl / (w * w) * fl;
        let f = mu * (lam - 1.0 / (lam * lam)) + tension;
        let df = mu * (1.0 + 2.0 / (lam * lam * lam)) + sigma_max * act * dfl;
        let next = (lam - f / df.max(1e-4)).clamp(lam_min, 1.0);
        lam = next;
    }
    lam
}

/// Analytical capsule output (mirrors the crowd WGSL kernel).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleOracle {
    pub lambda_eq: f32,
    pub tension: f32,
    pub radius: f32,
    pub bulge: f32,
    pub stretch_posed: f32,
}

/// Evaluate the capsule oracle: posed endpoints -> deformed radius / bulge.
///
/// `rest_len` and `posed_len` are the bind-pose and skinned axis lengths,
/// `rest_radius` the bind-pose radius.  The radius is
/// `rest_radius * lambda_eq^(-0.5 * radial_gain)`; the endpoint positions are
/// left to the caller (they follow the bones unless the SHORTEN_DISTAL flag
/// is set).
pub fn capsule_oracle(
    mu: f32,
    sigma_max: f32,
    activation: f32,
    f_l_width: f32,
    iterations: u32,
    min_stretch: f32,
    radial_gain: f32,
    rest_radius: f32,
    rest_len: f32,
    posed_len: f32,
) -> CapsuleOracle {
    let lambda_eq = capsule_equilibrium_stretch(mu, sigma_max, activation, f_l_width, iterations, min_stretch);
    let act = activation.clamp(0.0, 1.0);
    let w = f_l_width.max(1e-3);
    let dl = lambda_eq - 1.0;
    let tension = (sigma_max * act * (-(dl * dl) / (w * w)).exp()).max(0.0);
    let bulge = lambda_eq.powf(-0.5 * radial_gain.max(0.0));
    CapsuleOracle {
        lambda_eq,
        tension,
        radius: rest_radius * bulge,
        bulge,
        stretch_posed: posed_len / rest_len.max(1e-6),
    }
}

/// The point/target a pin drives a vertex to: bind-pose position transformed
/// by the bone matrix, or the rest position for `NO_PIN` / world anchors.
pub fn pin_target(rest_position: Vec3, bone: Option<&super::contract::BoneAffine>) -> Vec3 {
    match bone {
        Some(b) => b.transform_point(rest_position),
        None => rest_position,
    }
}
