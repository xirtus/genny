// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.
//
// Foreplay anatomy compute core — VBD hero solver.
// ANATOMY CONTRACT VERSION 1 (crates/foreplay-render/src/anatomy/contract.rs).
// Layouts here are byte-for-byte verified against the Rust Pod structs by
// `anatomy::tests::wgsl_struct_layouts_match_rust` (naga layouter).
//
// Equations: stable Neo-Hookean (Smith, de Goes, Kim 2018, Eq. 14/18) plus
// anisotropic Hill-type fiber tension; VBD vertex-block Gauss-Seidel
// (Chen, Liu, Yang, Yuksel, SIGGRAPH 2024).  No extensions required.
//
// Bind group 0 (8 storage buffers max, WebGPU default budget):
//   0 uniform  SolverParams
//   1 storage  vertices                     (read_write, 96 B each)
//   2 storage  tets                         (read,      96 B each)
//   3 storage  tet_scratch                  (read_write, 16 B each)
//   4 storage  indices                      (read, flat u32 regions, see below)
//   5 storage  groups                       (read_write, 64 B each)
//   6 storage  bones                        (read,      48 B each)
//   7 storage  output_written_positions     (read_write, 16 B each)
//
// indices: [0, V+1) vertex_tet_offsets | [V+1, V+1+4T) vertex_tets |
//          [..,+C+1) color_offsets | [..,+V) color_vertices |
//          [..,+2P) pin words (bone, f32::to_bits(weight)) * P
//
// Dynamic uniform offset: the uniform binding has `has_dynamic_offset: true`.
// Slot 0 holds the base params; slot (1 + color) holds a copy with
// `runtime.z = color`, used by `vbd_block`.

const NO_PIN: u32 = 0xffffffffu;

struct SolverParams {
    gravity_and_dt: vec4<f32>,   // xyz gravity (m/s^2); w frame dt
    timing: vec4<f32>,           // h, 1/h, pin_stiffness, velocity_damping
    counts: vec4<u32>,           // vertex_count, tet_count, group_count, color_count
    counts2: vec4<u32>,          // pin_count, sweeps, substeps, frame flags
    misc: vec4<f32>,             // det_guard, relaxation omega, fiber lambda floor, unused
    runtime: vec4<u32>,          // capsule_count, capsule_iterations, color_index, unused
};

struct VertexState {
    pos: vec4<f32>,
    predicted: vec4<f32>,
    previous: vec4<f32>,
    velocity: vec4<f32>,
    rest_position: vec4<f32>,
    mass: f32,
    pin: u32,
    flags: u32,
    pad: u32,
};

struct TetData {
    verts: vec4<u32>,
    inv_rest: mat3x3<f32>,
    fiber_gain: vec4<f32>,
    group: u32,
    volume: f32,
    pad0: u32,
    pad1: u32,
};

struct TetScratch {
    tension: f32,
    active_tension: f32,
    lambda: f32,
    energy: f32,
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

@group(0) @binding(0) var<uniform> P: SolverParams;
@group(0) @binding(1) var<storage, read_write> vertices: array<VertexState>;
@group(0) @binding(2) var<storage, read> tets: array<TetData>;
@group(0) @binding(3) var<storage, read_write> tet_scratch: array<TetScratch>;
@group(0) @binding(4) var<storage, read> indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> groups: array<GroupState>;
@group(0) @binding(6) var<storage, read> bones: array<BoneAffine>;
@group(0) @binding(7) var<storage, read_write> output_written_positions: array<vec4<f32>>;

// ---------------------------------------------------------------------------
// index regions (must match contract::IndexLayout)
// ---------------------------------------------------------------------------
fn off_vertex_tets() -> u32 { return P.counts.x + 1u; }
fn off_color_offsets() -> u32 { return P.counts.x + 1u + 4u * P.counts.y; }
fn off_color_vertices() -> u32 { return off_color_offsets() + P.counts.w + 1u; }
fn off_pins() -> u32 { return off_color_vertices() + P.counts.x; }

// ---------------------------------------------------------------------------
// small 3x3 helpers (column-major like WGSL)
// ---------------------------------------------------------------------------
fn identity3() -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
}

fn outer3(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(v * v.x, v * v.y, v * v.z);
}

fn cofactor3(f: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = f[0];
    let c1 = f[1];
    let c2 = f[2];
    return mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
}

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = m[0];
    let c1 = m[1];
    let c2 = m[2];
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let inv_det = 1.0 / dot(c0, r0);
    return mat3x3<f32>(
        vec3<f32>(r0.x, r1.x, r2.x) * inv_det,
        vec3<f32>(r0.y, r1.y, r2.y) * inv_det,
        vec3<f32>(r0.z, r1.z, r2.z) * inv_det,
    );
}

// dF/dx_k: rows of Dm^-1; vertex 1 -> column 0 of the column-major matrix...
fn shape_grad(inv_rest: mat3x3<f32>, k: u32) -> vec3<f32> {
    let d1 = vec3<f32>(inv_rest[0][0], inv_rest[1][0], inv_rest[2][0]);
    let d2 = vec3<f32>(inv_rest[0][1], inv_rest[1][1], inv_rest[2][1]);
    let d3 = vec3<f32>(inv_rest[0][2], inv_rest[1][2], inv_rest[2][2]);
    if (k == 1u) { return d1; }
    if (k == 2u) { return d2; }
    if (k == 3u) { return d3; }
    return -(d1 + d2 + d3);
}

fn neo_alpha(mu: f32, lambda: f32) -> f32 {
    return 1.0 + mu / lambda - mu / (4.0 * lambda);
}

// ---------------------------------------------------------------------------
// Hill-type fiber activation
// ---------------------------------------------------------------------------
fn hill_force_length(lam: f32, width: f32) -> f32 {
    let w = max(width, 1e-3);
    let x = (lam - 1.0) / w;
    return exp(-x * x);
}

fn hill_force_velocity(lam_dot: f32, v_max: f32, vmax_ratio: f32, eccentric: f32) -> f32 {
    let vmax = max(v_max, 1e-4);
    let vn = lam_dot / vmax;
    if (vn < 0.0) {
        let s = -vn;
        let n0 = clamp(vmax_ratio, 0.01, 1.0);
        return max(n0 * (1.0 - s) / (s + n0), 0.0);
    }
    let cap = max(eccentric, 1.0);
    return min(1.0 + (cap - 1.0) * vn, cap);
}

fn bone_point(b: BoneAffine, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(b.r0.xyz, p) + b.r0.w,
        dot(b.r1.xyz, p) + b.r1.w,
        dot(b.r2.xyz, p) + b.r2.w,
    );
}

fn pin_target(rest_pos: vec3<f32>, bone_index: u32) -> vec3<f32> {
    if (bone_index == NO_PIN) { return rest_pos; }
    return bone_point(bones[bone_index], rest_pos);
}

// ---------------------------------------------------------------------------
// local tet force / diagonal block Hessian
// ---------------------------------------------------------------------------
struct LocalForce {
    grad: vec3<f32>,
    hess: mat3x3<f32>,
};

fn tet_local_force(g: GroupState, f: mat3x3<f32>, inv_rest: mat3x3<f32>, k: u32, fiber: vec3<f32>, tau: f32) -> LocalForce {
    let ic = dot(f[0], f[0]) + dot(f[1], f[1]) + dot(f[2], f[2]);
    let icp1 = ic + 1.0;
    let j = determinant(f);
    let cf = cofactor3(f);
    let alpha = neo_alpha(g.mu, g.lambda);
    let a = g.mu * (1.0 - 1.0 / icp1);
    let b = g.lambda * (j - alpha);
    let p = a * f + b * cf;
    let d = shape_grad(inv_rest, k);
    let dd = dot(d, d);
    let fd = f * d;
    let cd = cf * d;

    var out: LocalForce;
    out.grad = p * d;
    out.hess = a * dd * identity3()
        + (2.0 * g.mu / (icp1 * icp1)) * outer3(fd)
        + g.lambda * outer3(cd);

    // Anisotropic fiber (active + passive tension is frozen for the substep).
    if ((g.flags & 6u) != 0u) {
        let fa = f * fiber;
        let lam = max(length(fa), P.misc.z);
        let ac = fa / lam;
        let ad = dot(fiber, d);
        out.grad += tau * ad * ac;
        out.hess += (tau / lam) * ad * ad * (identity3() - outer3(ac));
    }
    return out;
}

// ---------------------------------------------------------------------------
// predict: x~ = x + h v + h^2 g ; hard pins snap to their bone-driven target
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vi = gid.x;
    if (vi >= P.counts.x) { return; }
    var vs = vertices[vi];
    let h = P.timing.x;
    let x = vs.pos.xyz;
    let v = vs.velocity.xyz;
    var pred = x + h * v + h * h * P.gravity_and_dt.xyz;

    var pin_w = 0.0;
    if (vs.pin != NO_PIN) {
        pin_w = bitcast<f32>(indices[off_pins() + 2u * vs.pin + 1u]);
        if (pin_w >= 1.0) {
            let bk = indices[off_pins() + 2u * vs.pin];
            pred = pin_target(vs.rest_position.xyz, bk);
        }
    }
    vs.previous = vec4<f32>(x, 0.0);
    vs.predicted = vec4<f32>(pred, 0.0);
    vs.pos = vec4<f32>(pred, 0.0);
    vertices[vi] = vs;
}

// ---------------------------------------------------------------------------
// activate: exact exponential Hill/Zajac activation state update per group
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// tension: once per substep, freeze Hill tension for each tet
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn tension(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ti = gid.x;
    if (ti >= P.counts.y) { return; }
    let td = tets[ti];
    let gs = groups[td.group];
    let x0 = vertices[td.verts.x].pos.xyz;
    let x1 = vertices[td.verts.y].pos.xyz;
    let x2 = vertices[td.verts.z].pos.xyz;
    let x3 = vertices[td.verts.w].pos.xyz;
    let p0 = vertices[td.verts.x].previous.xyz;
    let p1 = vertices[td.verts.y].previous.xyz;
    let p2 = vertices[td.verts.z].previous.xyz;
    let p3 = vertices[td.verts.w].previous.xyz;
    let f = mat3x3<f32>(x1 - x0, x2 - x0, x3 - x0) * td.inv_rest;
    let fp = mat3x3<f32>(p1 - p0, p2 - p0, p3 - p0) * td.inv_rest;
    let fiber = td.fiber_gain.xyz;
    let lam = length(f * fiber);
    let lam_prev = length(fp * fiber);
    let lam_dot = (lam - lam_prev) / P.timing.x;
    let gain = td.fiber_gain.w * gs.activation_gain;
    let act = clamp(gs.active_strain, 0.0, 1.0);

    var t_active = 0.0;
    if ((gs.flags & 2u) != 0u) {
        let fl = hill_force_length(lam, gs.f_l_width);
        let fv = hill_force_velocity(lam_dot, gs.v_max, gs.vmax_ratio, gs.eccentric);
        t_active = max(gs.sigma_max * act * gain * fl * fv, 0.0);
    }
    var passive = 0.0;
    if ((gs.flags & 4u) != 0u) {
        passive = gs.passive_fiber_k * max(lam - 1.0, 0.0);
    }
    var ts: TetScratch;
    ts.tension = t_active + passive;
    ts.active_tension = t_active;
    ts.lambda = lam;
    ts.energy = 0.0;
    tet_scratch[ti] = ts;
}

// ---------------------------------------------------------------------------
// vbd_block: one vertex block (3 DOF) of one graph colour
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn vbd_block(@builtin(global_invocation_id) gid: vec3<u32>) {
    let color = P.runtime.z;
    let cstart = indices[off_color_offsets() + color];
    let cend = indices[off_color_offsets() + color + 1u];
    let local_index = gid.x;
    if (local_index >= cend - cstart) { return; }
    let vi = indices[off_color_vertices() + cstart + local_index];
    var vs = vertices[vi];

    var pin_bone = NO_PIN;
    var pin_w = 0.0;
    if (vs.pin != NO_PIN) {
        let po = off_pins() + 2u * vs.pin;
        pin_bone = indices[po];
        pin_w = bitcast<f32>(indices[po + 1u]);
        if (pin_w >= 1.0) {
            // Hard attachment: predict() placed us at the bone-driven target.
            return;
        }
    }

    let h = P.timing.x;
    let inv_h2 = P.timing.y * P.timing.y;
    let x = vs.pos.xyz;
    let mass_term = max(vs.mass, 0.0) * inv_h2;

    var hess = mass_term * identity3();
    var grad = mass_term * (x - vs.predicted.xyz);

    let e0 = indices[vi];
    let e1 = indices[vi + 1u];
    let tbase = off_vertex_tets();
    for (var e = e0; e < e1; e += 1u) {
        let ti = indices[tbase + e];
        let td = tets[ti];
        let gs = groups[td.group];
        let x0 = vertices[td.verts.x].pos.xyz;
        let x1 = vertices[td.verts.y].pos.xyz;
        let x2 = vertices[td.verts.z].pos.xyz;
        let x3 = vertices[td.verts.w].pos.xyz;
        let f = mat3x3<f32>(x1 - x0, x2 - x0, x3 - x0) * td.inv_rest;

        var k = 0u;
        if (td.verts.y == vi) { k = 1u; } else if (td.verts.z == vi) { k = 2u; } else if (td.verts.w == vi) { k = 3u; }
        let lf = tet_local_force(gs, f, td.inv_rest, k, td.fiber_gain.xyz, tet_scratch[ti].tension);
        hess += td.volume * lf.hess;
        grad += td.volume * lf.grad;
    }

    if (vs.pin != NO_PIN && pin_w > 0.0) {
        let pin_goal = pin_target(vs.rest_position.xyz, pin_bone);
        let kpin = P.timing.z * pin_w;
        grad += kpin * (x - pin_goal);
        hess += kpin * identity3();
    }

    let det = determinant(hess);
    if (abs(det) <= P.misc.x) { return; }
    let delta = -(inverse3(hess) * grad);
    let omega = clamp(P.misc.y, 0.0, 1.0);
    vs.pos = vec4<f32>(x + omega * delta, vs.pos.w);
    vertices[vi] = vs;
}

// ---------------------------------------------------------------------------
// finalize: v = (x - x_n)/h (damped), publish output_written_positions
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vi = gid.x;
    if (vi >= P.counts.x) { return; }
    var vs = vertices[vi];
    let h = P.timing.x;
    var v = (vs.pos.xyz - vs.previous.xyz) / h;
    let damp = P.timing.w;
    if (damp > 0.0) { v *= exp(-damp * h); }
    vs.velocity = vec4<f32>(v, 0.0);
    vertices[vi] = vs;
    output_written_positions[vi] = vec4<f32>(vs.pos.xyz, 1.0);
}

// ---------------------------------------------------------------------------
// energy (optional diagnostic, one dispatch at frame end)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn energy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ti = gid.x;
    if (ti >= P.counts.y) { return; }
    let td = tets[ti];
    let gs = groups[td.group];
    let x0 = vertices[td.verts.x].pos.xyz;
    let x1 = vertices[td.verts.y].pos.xyz;
    let x2 = vertices[td.verts.z].pos.xyz;
    let x3 = vertices[td.verts.w].pos.xyz;
    let f = mat3x3<f32>(x1 - x0, x2 - x0, x3 - x0) * td.inv_rest;
    let ic = dot(f[0], f[0]) + dot(f[1], f[1]) + dot(f[2], f[2]);
    let icp1 = ic + 1.0;
    let j = determinant(f);
    let alpha = neo_alpha(gs.mu, gs.lambda);

    var rho = gs.mu * 0.5 * (ic - 3.0)
        + gs.lambda * 0.5 * (j - alpha) * (j - alpha)
        - gs.mu * 0.5 * log(icp1);
    let lam = length(f * td.fiber_gain.xyz);
    let ts = tet_scratch[ti];
    if ((gs.flags & 2u) != 0u) { rho += ts.active_tension * lam; }
    if ((gs.flags & 4u) != 0u) {
        let excess = max(lam - 1.0, 0.0);
        rho += 0.5 * gs.passive_fiber_k * excess * excess;
    }
    var out = ts;
    out.lambda = lam;
    out.energy = td.volume * rho;
    tet_scratch[ti] = out;
}
