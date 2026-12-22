// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.
//
// Foreplay anatomy compute core — crowd analytical capsule LOD.
// ANATOMY CONTRACT VERSION 1 (crates/foreplay-render/src/anatomy/contract.rs).
//
// Each capsule is a homogeneous incompressible uniaxial block with fiber
// along its axis: F = diag(lam, lam^-1/2, lam^-1/2).  The scalar equilibrium
//
//     mu (lam - lam^-2) + sigma_max * act * f_L(lam) = 0
//
// is solved with damped Newton, giving the active shortening stretch
// lam_eq <= 1 and the radial bulge lam_eq^(-1/2 * radial_gain).  Endpoint
// positions follow the skinned bone frames unless the capsule requests
// SHORTEN_DISTAL, which pulls the distal endpoint analytically along the
// bone-driven axis.  This is a render LOD proxy, not a contact constraint.
//
// Bind group 0:
//   0 uniform  SolverParams
//   1 storage  groups (read_write, 64 B)
//   2 storage  bones (read, 48 B)
//   3 storage  crowd_in (read, 64 B)
//   4 storage  crowd_out (read_write, 48 B)

struct SolverParams {
    gravity_and_dt: vec4<f32>,
    timing: vec4<f32>,
    counts: vec4<u32>,
    counts2: vec4<u32>,
    misc: vec4<f32>,
    runtime: vec4<u32>,
};

struct GroupState {
    mu: f32,
    lambda: f32,
    sigma_max: f32,
    v_max: f32,
    f_l_width: f32,
    vmax_ratio: f32,
    eccentric: f32,
    passive_fiber_k: f32,
    tau_act: f32,
    tau_deact: f32,
    activation_gain: f32,
    flags: u32,
    active_strain: f32,
    activation_target: f32,
    pad0: u32,
    pad1: u32,
};

struct BoneAffine {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
};

struct CrowdCapsule {
    p0: vec4<f32>,     // xyz rest proximal endpoint; w rest radius (m)
    p1: vec4<f32>,     // xyz rest distal endpoint; w activation gain
    bones: vec4<u32>,  // proximal bone, distal bone, group, flags
    extras: vec4<f32>, // radial bulge gain, min stretch (<=0 -> 0.25), reserved, reserved
};

struct CrowdCapsuleOut {
    p0: vec4<f32>,   // xyz deformed proximal endpoint; w deformed radius
    p1: vec4<f32>,   // xyz deformed distal endpoint; w geometric stretch
    info: vec4<f32>, // activation, active tension, lambda_eq, bulge factor
};

@group(0) @binding(0) var<uniform> P: SolverParams;
@group(0) @binding(1) var<storage, read_write> groups: array<GroupState>;
@group(0) @binding(2) var<storage, read> bones: array<BoneAffine>;
@group(0) @binding(3) var<storage, read> crowd_in: array<CrowdCapsule>;
@group(0) @binding(4) var<storage, read_write> crowd_out: array<CrowdCapsuleOut>;

fn bone_point(b: BoneAffine, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(b.r0.xyz, p) + b.r0.w,
        dot(b.r1.xyz, p) + b.r1.w,
        dot(b.r2.xyz, p) + b.r2.w,
    );
}

@compute @workgroup_size(64)
fn activate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gi = gid.x;
    if (gi >= P.counts.z) { return; }
    var gs = groups[gi];
    let a = clamp(gs.active_strain, 0.0, 1.0);
    let u = clamp(gs.activation_target, 0.0, 1.0);
    var next = a;
    if ((gs.flags & 1u) != 0u) {
        let tau = select(gs.tau_deact, gs.tau_act, u > a);
        let e = exp(-P.timing.x / max(tau, 1e-4));
        next = clamp(u + (a - u) * e, 0.0, 1.0);
    }
    gs.active_strain = next;
    groups[gi] = gs;
}

@compute @workgroup_size(64)
fn crowd_capsules(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    if (ci >= P.runtime.x) { return; }
    let c = crowd_in[ci];
    let gs = groups[c.bones.z];

    let q0 = bone_point(bones[c.bones.x], c.p0.xyz);
    let q1 = bone_point(bones[c.bones.y], c.p1.xyz);
    let axis = q1 - q0;
    let lpose = length(axis);
    let rest_len = max(length(c.p1.xyz - c.p0.xyz), 1e-5);
    let lam_pose = lpose / rest_len;

    let act = clamp(gs.active_strain, 0.0, 1.0) * clamp(c.p1.w, 0.0, 1.0) * gs.activation_gain;
    let mu = max(gs.mu, 1e-6);
    let w = max(gs.f_l_width, 1e-3);
    let lam_min = clamp(select(0.25, c.extras.y, c.extras.y > 0.0), 0.05, 0.9);
    let iters = max(P.runtime.y, 1u);

    var lam = 1.0;
    for (var it = 0u; it < iters; it += 1u) {
        let dl = lam - 1.0;
        let fl = exp(-(dl * dl) / (w * w));
        let tension = max(gs.sigma_max * act * fl, 0.0);
        let dfl = -2.0 * dl / (w * w) * fl;
        let f = mu * (lam - 1.0 / (lam * lam)) + tension;
        let df = mu * (1.0 + 2.0 / (lam * lam * lam)) + gs.sigma_max * act * dfl;
        lam = clamp(lam - f / max(df, 1e-4), lam_min, 1.0);
    }

    let dl = lam - 1.0;
    let tension = max(gs.sigma_max * act * exp(-(dl * dl) / (w * w)), 0.0);
    let radial_gain = max(c.extras.x, 0.0);
    let bulge = pow(lam, -0.5 * radial_gain);

    var o1 = q1;
    if ((c.bones.w & 1u) != 0u) {
        let dir = axis / max(lpose, 1e-6);
        o1 = q0 + dir * (rest_len * lam);
    }

    var out: CrowdCapsuleOut;
    out.p0 = vec4<f32>(q0, c.p0.w * bulge);
    out.p1 = vec4<f32>(o1, lam_pose);
    out.info = vec4<f32>(act, tension, lam, bulge);
    crowd_out[ci] = out;
}
