// SPDX-License-Identifier: GPL-3.0-only
// Foreplay skin surface: per-vertex 2D stretch/compression tensor.
//
// For each skin vertex i, after the Delta Mush local rotation R_i has removed
// the rigid part, the tangential deformation gradient is solved in the rest
// tangent frame (t_i, b_i):
//
//   dr2_j = ( dot(r_j - r_i, t_i), dot(r_j - r_i, b_i) )
//   dx2_j = (R_i^T (x_j - x_i)).xy
//   B_i   = Σ_j w_ij dx2_j ⊗ dr2_j ,   H_i = Σ_j w_ij dr2_j ⊗ dr2_j
//   F2_i  = B_i * H_i^-1
//   C2_i  = F2_i^T F2_i ;  s1 >= s2 >= 0 = sqrt(eig(C2_i))
//
// Outputs per vertex (SkinStrainTensor, 64 B):
//   f_tangent : [F00, F10, F01, F11]  (column 0 then column 1)
//   principal : [s1, s2, theta, 0.5*|F01-F10|]
//   blend     : [w_compression, w_tension, w_restline, pore_open]
//   restline  : [cos(phi_r), sin(phi_r), restline_gain, pore_gain]
//
// w_compression is sqrt(smoothstep(...)) (buckling ridges grow ~sqrt of the
// shortening); w_tension is the smooth tension-line ramp; pore_open is the
// mean-area-stretch response in [0.25, 2.0].  `fs_skin_surface_detail` in
// skin_surface_detail.wgsl consumes the interpolated tensor to blend three
// wrinkle normal-map layers and pore parallax detail.
//
// Layouts mirror crates/foreplay-render/src/anatomy/skin/types.rs.
// Requires `skin_rotations` (unit quaternion xyzw, identity fallback) written
// by cs_skin_dm_apply or cs_skin_ddm_eval.  Workgroup size: 64.

struct SkinDmVertex {
    rest_smoothed_mask: vec4<f32>,
    delta_local: vec4<f32>,
    frame_t: vec4<f32>,
    frame_b: vec4<f32>,
};

struct SkinStrainRest {
    inv_metric: vec4<f32>, // [i00, i01, i11, det]; det <= 0 -> degenerate
    detail: vec4<f32>,     // xy restline dir in rest tangent frame; z gain; w pore gain
};

struct SkinStrainTensor {
    f_tangent: vec4<f32>,
    principal: vec4<f32>,
    blend: vec4<f32>,
    restline: vec4<f32>,
};

struct SkinStrainParams {
    vertex_count: u32,
    flags: u32, // reserved
    tension_onset: f32,
    tension_full: f32,
    compression_onset: f32,
    compression_full: f32,
    pore_scale_gain: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> sp: SkinStrainParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rest_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dm_vertices: array<SkinDmVertex>;
@group(0) @binding(4) var<storage, read> rotations: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> lap_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> lap_neighbors: array<u32>;
@group(0) @binding(7) var<storage, read> lap_weights: array<f32>;
@group(0) @binding(8) var<storage, read> strain_rest: array<SkinStrainRest>;
@group(0) @binding(9) var<storage, read_write> strain_out: array<SkinStrainTensor>;

fn quat_conjugate(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = q.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

fn smooth01(x: f32) -> f32 {
    let t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@compute @workgroup_size(64)
fn cs_skin_strain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.vertex_count) {
        return;
    }
    let dm = dm_vertices[i];
    let rest = strain_rest[i];
    let t = dm.frame_t.xyz;
    let b = dm.frame_b.xyz;
    let r_i = rest_positions[i].xyz;
    let p_i = positions[i].xyz;

    var q = rotations[i];
    let ql = length(q);
    if (ql < 1e-6) {
        q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    } else {
        q = q / ql;
    }
    let q_inv = quat_conjugate(q);

    // B = Σ w * dx2 ⊗ dr2  (columns b0, b1).
    var b0 = vec2<f32>(0.0, 0.0);
    var b1 = vec2<f32>(0.0, 0.0);
    let start = lap_offsets[i];
    let end = lap_offsets[i + 1u];
    for (var k = start; k < end; k = k + 1u) {
        let j = lap_neighbors[k];
        let w = lap_weights[k];
        let dr_world = rest_positions[j].xyz - r_i;
        let dr2 = vec2<f32>(dot(dr_world, t), dot(dr_world, b));
        let dx_world = positions[j].xyz - p_i;
        let dx_local = quat_rotate(q_inv, dx_world);
        let dx2 = dx_local.xy;
        b0 = b0 + w * dx2 * dr2.x;
        b1 = b1 + w * dx2 * dr2.y;
    }

    // F = B * H^-1, identity fallback for under-constrained vertices.
    var f0 = vec2<f32>(1.0, 0.0);
    var f1 = vec2<f32>(0.0, 1.0);
    let inv = rest.inv_metric;
    if (inv.w > 0.0) {
        let h0 = vec2<f32>(inv.x, inv.y);
        let h1 = vec2<f32>(inv.y, inv.z);
        f0 = vec2<f32>(b0.x * h0.x + b1.x * h0.y, b0.y * h0.x + b1.y * h0.y);
        f1 = vec2<f32>(b0.x * h1.x + b1.x * h1.y, b0.y * h1.x + b1.y * h1.y);
    }

    // C2 = F^T F, closed-form 2x2 eigen-decomposition.
    let c00 = dot(f0, f0);
    let c01 = dot(f0, f1);
    let c11 = dot(f1, f1);
    let tr = c00 + c11;
    let disc = sqrt(max((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01, 0.0));
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);
    let s1 = sqrt(max(l1, 0.0));
    let s2 = sqrt(max(l2, 0.0));
    var axis2 = vec2<f32>(1.0, 0.0);
    if (abs(c01) > 1e-12) {
        axis2 = normalize(vec2<f32>(c01, l1 - c00));
    } else if (c11 > c00) {
        axis2 = vec2<f32>(0.0, 1.0);
    }
    let theta = atan2(axis2.y, axis2.x);
    let shear = 0.5 * abs(f1.x - f0.y);

    let tension = max(s1 - 1.0, 0.0);
    let compression = max(1.0 - s2, 0.0);
    let span_t = max(sp.tension_full - sp.tension_onset, 1e-5);
    let span_c = max(sp.compression_full - sp.compression_onset, 1e-5);
    let w_t = smooth01((tension - sp.tension_onset) / span_t);
    let w_c = sqrt(smooth01((compression - sp.compression_onset) / span_c));
    let w_rest = clamp(0.5 * (w_t + w_c), 0.0, 1.0) * clamp(rest.detail.z, 0.0, 1.0);
    let pore_open = clamp(1.0 + sp.pore_scale_gain * (0.5 * (s1 + s2) - 1.0), 0.25, 2.0);

    strain_out[i] = SkinStrainTensor(
        vec4<f32>(f0.x, f0.y, f1.x, f1.y),
        vec4<f32>(s1, s2, theta, shear),
        vec4<f32>(w_c, w_t, w_rest, pore_open),
        vec4<f32>(rest.detail.x, rest.detail.y, rest.detail.z, rest.detail.w),
    );
}
