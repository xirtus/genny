// SPDX-License-Identifier: GPL-3.0-only
// Foreplay skin transfer (1/2): Delta Mush + Direct Delta Mush on the GPU.
//
// Original WGSL implementation following the published algorithms:
//   * Delta Mush: Mancewicz, Derksen, Rijpkema & Wilson, DigiPro 2014.
//   * Direct Delta Mush: Le & Lewis, ACM TOG 38(4), article 113, 2019.
// The numerical rotation extraction here uses a cyclic Jacobi polar
// decomposition, inspired by the polar/SVD discussion in "Enhanced Direct
// Delta Mush" (Kalentchouk et al., SIGGRAPH Asia 2020 posters).  No upstream
// shader code was copied; see docs/genny/04-skin.md for citations.
//
// Per-vertex data (metres, object space, bind pose == identity):
//   group 0 : iterative path   cs_skin_lap_smooth + cs_skin_dm_apply
//   group 1 : direct path      cs_skin_ddm_eval
// All compute entry points: @workgroup_size(64), one invocation per vertex.
// Layouts mirror crates/foreplay-render/src/anatomy/skin/types.rs exactly.

const SKIN_PI: f32 = 3.141592653589793;

struct SkinDmVertex {
    rest_smoothed_mask: vec4<f32>, // xyz: smoothed rest (m); w: correction mask [0,1]
    delta_local: vec4<f32>,        // xyz: rest detail delta in rest frame (t,b,n); w reserved
    frame_t: vec4<f32>,            // xyz: unit rest tangent; w reserved
    frame_b: vec4<f32>,            // xyz: unit rest bitangent; w reserved
};

struct SkinDmParams {
    vertex_count: u32,
    flags: u32,            // bit0: apply correction mask (SKIN_DM_FLAG_USE_MASK)
    covariance_eps: f32,   // m^2: min covariance Frobenius norm to trust a rotation
    delta_clamp_m: f32,    // 0 = off; else clamp |dm_pos - raw_pos| (m)
    smoothing_lambda: f32, // Jacobi step in [0,1]
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct DdmOmega {
    a: vec4<f32>, // [O00,O01,O02,O03]
    b: vec4<f32>, // [O11,O12,O13,O22]
    c: vec4<f32>, // [O23,O33,0,0]
};

struct DdmParams {
    vertex_count: u32,
    joint_count: u32,
    flags: u32,
    _pad: u32,
};

// ---- group 0: iterative Delta Mush ----------------------------------------
@group(0) @binding(0) var<uniform> dm_params: SkinDmParams;
@group(0) @binding(1) var<storage, read> lap_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> lap_neighbors: array<u32>;
@group(0) @binding(3) var<storage, read> lap_weights: array<f32>;
@group(0) @binding(4) var<storage, read> dm_vertices: array<SkinDmVertex>;
// Smoothing: dm_src -> dm_dst (ping-pong).  Apply: dm_src is the final
// smoothed position array; dm_dst is unused by cs_skin_dm_apply.
@group(0) @binding(5) var<storage, read> dm_src: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dm_dst: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> dm_raw: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> dm_out: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> dm_rotations: array<vec4<f32>>;

// ---- group 1: direct Delta Mush -------------------------------------------
@group(1) @binding(0) var<uniform> ddm_params: DdmParams;
@group(1) @binding(1) var<storage, read> ddm_rest: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> ddm_omega: array<DdmOmega>;
@group(1) @binding(3) var<storage, read> ddm_joints: array<mat4x4<f32>>;
@group(1) @binding(4) var<storage, read_write> ddm_out: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> ddm_rotations: array<vec4<f32>>;

// ---------------------------------------------------------------------------
// Quaternion helpers
// ---------------------------------------------------------------------------

fn quat_from_mat3(m: mat3x3<f32>) -> vec4<f32> {
    let m00 = m[0][0];
    let m11 = m[1][1];
    let m22 = m[2][2];
    let tr = m00 + m11 + m22;
    var q: vec4<f32>;
    if (tr > 0.0) {
        let s = sqrt(tr + 1.0) * 2.0;
        q = vec4<f32>(
            (m[1][2] - m[2][1]) / s,
            (m[2][0] - m[0][2]) / s,
            (m[0][1] - m[1][0]) / s,
            0.25 * s,
        );
    } else if (m00 > m11 && m00 > m22) {
        let s = sqrt(max(1.0 + m00 - m11 - m22, 1e-12)) * 2.0;
        q = vec4<f32>(
            0.25 * s,
            (m[1][0] + m[0][1]) / s,
            (m[2][0] + m[0][2]) / s,
            (m[1][2] - m[2][1]) / s,
        );
    } else if (m11 > m22) {
        let s = sqrt(max(1.0 + m11 - m00 - m22, 1e-12)) * 2.0;
        q = vec4<f32>(
            (m[1][0] + m[0][1]) / s,
            0.25 * s,
            (m[2][1] + m[1][2]) / s,
            (m[2][0] - m[0][2]) / s,
        );
    } else {
        let s = sqrt(max(1.0 + m22 - m00 - m11, 1e-12)) * 2.0;
        q = vec4<f32>(
            (m[2][0] + m[0][2]) / s,
            (m[2][1] + m[1][2]) / s,
            0.25 * s,
            (m[0][1] - m[1][0]) / s,
        );
    }
    let l = length(q);
    if (l > 0.0) {
        return q / l;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = q.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

fn quat_conjugate(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

// ---------------------------------------------------------------------------
// Symmetric 3x3 eigen-decomposition (cyclic Jacobi sweeps).
//
// `m` is column-major: m[col][row].  Returns columns `vectors` (unit
// eigenvectors) and matching eigenvalues `values` (unsorted).  This mirrors
// `jacobi_eigen_symmetric3` in reference.rs.
// ---------------------------------------------------------------------------

struct Sym3Eigen {
    vectors: mat3x3<f32>,
    values: vec3<f32>,
};

fn jacobi_sym3(m_in: mat3x3<f32>) -> Sym3Eigen {
    // Symmetrise defensively (C^T C is already symmetric).
    var a = m_in;
    let s01 = 0.5 * (a[0][1] + a[1][0]);
    a[0][1] = s01;
    a[1][0] = s01;
    let s02 = 0.5 * (a[0][2] + a[2][0]);
    a[0][2] = s02;
    a[2][0] = s02;
    let s12 = 0.5 * (a[1][2] + a[2][1]);
    a[1][2] = s12;
    a[2][1] = s12;

    var v = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    for (var sweep = 0u; sweep < 12u; sweep = sweep + 1u) {
        var p = 0u;
        var q = 1u;
        var max_abs = abs(a[0][1]);
        if (abs(a[0][2]) > max_abs) {
            p = 0u;
            q = 2u;
            max_abs = abs(a[0][2]);
        }
        if (abs(a[1][2]) > max_abs) {
            p = 1u;
            q = 2u;
            max_abs = abs(a[1][2]);
        }
        let diag_scale = abs(a[0][0]) + abs(a[1][1]) + abs(a[2][2]);
        if (max_abs <= 1e-9 * max(diag_scale, 1e-20)) {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let theta = (aqq - app) / (2.0 * apq);
        let sgn = select(-1.0, 1.0, theta >= 0.0);
        let t = sgn / (abs(theta) + sqrt(theta * theta + 1.0));
        let c = inverseSqrt(1.0 + t * t);
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3u - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        // V' = V * M: mix eigenvector COLUMNS p/q (outer index) for every
        // row component k.  (Doing this on the inner index leaves V^T M V
        // non-diagonal; caught by the CPU PSD-identity test.)
        for (var k = 0u; k < 3u; k = k + 1u) {
            let x = v[p][k];
            let y = v[q][k];
            v[p][k] = c * x - s * y;
            v[q][k] = s * x + c * y;
        }
    }
    return Sym3Eigen(v, vec3<f32>(a[0][0], a[1][1], a[2][2]));
}

fn orthonormal_complement(u: vec3<f32>) -> vec3<f32> {
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(u.x) >= 0.9);
    return normalize(cross(u, helper));
}

// Nearest proper rotation to `c` (orthogonal Procrustes / polar factor):
// C = U S V^T  ->  R = U diag(1,1,det(U V^T)) V^T.  Singular values come from
// the symmetric eigen-decomposition of C^T C.  Falls back to identity for a
// numerically rank-zero covariance.
fn polar_rotation(c: mat3x3<f32>) -> mat3x3<f32> {
    var e = jacobi_sym3(transpose(c) * c);
    // Sort eigenvalues (and matching columns) descending: 3 compare-swaps.
    if (e.values.y > e.values.x) {
        let tv = e.values.x;
        e.values.x = e.values.y;
        e.values.y = tv;
        let tc = e.vectors[0];
        e.vectors[0] = e.vectors[1];
        e.vectors[1] = tc;
    }
    if (e.values.z > e.values.y) {
        let tv = e.values.y;
        e.values.y = e.values.z;
        e.values.z = tv;
        let tc = e.vectors[1];
        e.vectors[1] = e.vectors[2];
        e.vectors[2] = tc;
    }
    if (e.values.y > e.values.x) {
        let tv = e.values.x;
        e.values.x = e.values.y;
        e.values.y = tv;
        let tc = e.vectors[0];
        e.vectors[0] = e.vectors[1];
        e.vectors[1] = tc;
    }
    let s0 = sqrt(max(e.values.x, 0.0));
    let s1 = sqrt(max(e.values.y, 0.0));
    let s2 = sqrt(max(e.values.z, 0.0));
    let tol = max(s0 * 1e-5, 1e-12);
    if (s0 <= tol) {
        return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    let u0 = normalize(c * e.vectors[0]);
    var u1: vec3<f32>;
    if (s1 > tol) {
        let w = c * e.vectors[1];
        u1 = normalize(w - u0 * dot(u0, w));
    } else {
        u1 = orthonormal_complement(u0);
    }
    var u2: vec3<f32>;
    if (s2 > tol) {
        let w = c * e.vectors[2];
        let w2 = w - u0 * dot(u0, w) - u1 * dot(u1, w);
        u2 = normalize(w2);
    } else {
        u2 = cross(u0, u1);
    }
    var u = mat3x3<f32>(u0, u1, u2);
    var r = u * transpose(e.vectors);
    if (determinant(r) < 0.0) {
        u[2] = -u[2];
        r = u * transpose(e.vectors);
    }
    return r;
}

// ---------------------------------------------------------------------------
// Entry point 1: one Jacobi Laplacian smoothing step (call K times,
// ping-ponging dm_src/dm_dst).  Mirrors smooth_positions_once.
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn cs_skin_lap_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dm_params.vertex_count) {
        return;
    }
    let start = lap_offsets[i];
    let end = lap_offsets[i + 1u];
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var k = start; k < end; k = k + 1u) {
        let j = lap_neighbors[k];
        let w = lap_weights[k];
        sum = sum + w * dm_src[j].xyz;
        wsum = wsum + w;
    }
    let avg_pos = select(dm_src[i].xyz, sum / max(wsum, 1e-8), wsum > 1e-8);
    let lambda = clamp(dm_params.smoothing_lambda, 0.0, 1.0);
    dm_dst[i] = vec4<f32>(mix(dm_src[i].xyz, avg_pos, lambda), dm_src[i].w);
}

// ---------------------------------------------------------------------------
// Entry point 2: Delta Mush rotation estimate + local detail re-application.
// Inputs: dm_src = final smoothed deformed positions, dm_raw = coarse result.
// Outputs: dm_out (xyz + w=1), dm_rotations (unit quaternion xyzw; identity
// when the covariance is degenerate).  Mirrors apply_delta_mush_reference.
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn cs_skin_dm_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dm_params.vertex_count) {
        return;
    }
    let dv = dm_vertices[i];
    let s_i = dm_src[i].xyz;
    let rest_i = dv.rest_smoothed_mask.xyz;
    var cov = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var wsum = 0.0;
    let start = lap_offsets[i];
    let end = lap_offsets[i + 1u];
    for (var k = start; k < end; k = k + 1u) {
        let j = lap_neighbors[k];
        let w = lap_weights[k];
        let ds = dm_src[j].xyz - s_i;
        let dr = dm_vertices[j].rest_smoothed_mask.xyz - rest_i;
        // C = Σ w * ds * dr^T : column c is Σ w * ds * dr[c]
        cov[0] = cov[0] + w * ds * dr.x;
        cov[1] = cov[1] + w * ds * dr.y;
        cov[2] = cov[2] + w * ds * dr.z;
        wsum = wsum + w;
    }
    let raw_i = dm_raw[i].xyz;
    var out_pos = raw_i;
    var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let cov_norm = sqrt(dot(cov[0], cov[0]) + dot(cov[1], cov[1]) + dot(cov[2], cov[2]));
    if (wsum > 1e-8 && cov_norm > dm_params.covariance_eps) {
        let rot = polar_rotation(cov);
        q = quat_from_mat3(rot);
        let n_frame = cross(dv.frame_t.xyz, dv.frame_b.xyz);
        let delta_world = dv.frame_t.xyz * dv.delta_local.x
            + dv.frame_b.xyz * dv.delta_local.y
            + n_frame * dv.delta_local.z;
        var dm_pos = s_i + quat_rotate(q, delta_world);
        if (dm_params.delta_clamp_m > 1e-6) {
            let correction = dm_pos - raw_i;
            let clen = length(correction);
            if (clen > dm_params.delta_clamp_m && clen > 1e-12) {
                dm_pos = raw_i + correction * (dm_params.delta_clamp_m / clen);
            }
        }
        var m = 1.0;
        if ((dm_params.flags & 1u) != 0u) {
            m = clamp(dv.rest_smoothed_mask.w, 0.0, 1.0);
        }
        out_pos = mix(raw_i, dm_pos, m);
    }
    dm_out[i] = vec4<f32>(out_pos, 1.0);
    dm_rotations[i] = q;
}

// ---------------------------------------------------------------------------
// Entry point 3: Direct Delta Mush (operator Omega accumulation).
//
//   Q_i = Σ_j M_j * Omega_ij            (4x4, symmetric Omega packed as 10 f32)
//   Q_i /= Q_i[3][3]
//   q_i = column 3 (top 3), p_i = row 3 (first 3), Q3 = top-left 3x3
//   S_i = Q3 - q_i p_i^T ; R_i = polar(S_i) ; t_i = q_i - R_i p_i
//   out_i = R_i * rest_i + t_i
//
// `ddm_joints[j]` is the column-major rest->pose joint matrix (translation
// in column 3).  Mirrors evaluate_direct_delta_mush_reference.
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn cs_skin_ddm_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ddm_params.vertex_count) {
        return;
    }
    let m = ddm_params.joint_count;
    var qmat = mat4x4<f32>(
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
    );
    for (var j = 0u; j < m; j = j + 1u) {
        let o = ddm_omega[i * m + j];
        // Reconstruct symmetric Omega, column-major columns.
        let om = mat4x4<f32>(
            vec4<f32>(o.a.x, o.a.y, o.a.z, o.a.w),
            vec4<f32>(o.a.y, o.b.x, o.b.y, o.b.z),
            vec4<f32>(o.a.z, o.b.y, o.b.w, o.c.x),
            vec4<f32>(o.a.w, o.b.z, o.c.x, o.c.y),
        );
        qmat = qmat + ddm_joints[j] * om;
    }
    let denom = qmat[3][3];
    let rest_i = ddm_rest[i].xyz;
    if (abs(denom) < 1e-12 || !(denom == denom)) {
        ddm_out[i] = vec4<f32>(rest_i, 1.0);
        ddm_rotations[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let inv_d = 1.0 / denom;
    let q_rot = vec3<f32>(qmat[3].x, qmat[3].y, qmat[3].z) * inv_d;
    let p_row = vec3<f32>(qmat[0].w, qmat[1].w, qmat[2].w) * inv_d;
    let q3 = mat3x3<f32>(
        vec3<f32>(qmat[0].x, qmat[0].y, qmat[0].z) * inv_d,
        vec3<f32>(qmat[1].x, qmat[1].y, qmat[1].z) * inv_d,
        vec3<f32>(qmat[2].x, qmat[2].y, qmat[2].z) * inv_d,
    );
    let s_mat = q3 - mat3x3<f32>(q_rot * p_row.x, q_rot * p_row.y, q_rot * p_row.z);
    let r = polar_rotation(s_mat);
    let t = q_rot - r * p_row;
    let out_pos = r * rest_i + t;
    ddm_out[i] = vec4<f32>(out_pos, 1.0);
    ddm_rotations[i] = quat_from_mat3(r);
}
