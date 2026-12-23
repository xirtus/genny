// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skin hull: multi-component closed ring-loft surfaces (torso, head+jaw,
//! neck, arms, hands+fingers, legs, feet+toes) with normals, proxy UVs and
//! per-vertex binding metadata (4-bone linear blend weights + barycentric
//! embedding into the coarse tet mesh from `fascia`).
//!
//! The skin is *not* a single watertight manifold: components overlap at
//! joints (as do the tissue cells). UVs are simple cylindrical/loft proxies;
//! UV seams are not duplicated. Both limitations are documented in the README.

use crate::AnatomyError;
use crate::fascia::TissueBuild;
use crate::math::*;
use crate::skeleton::{Metrics, SkeletonBuild, hand_layout, foot_layout, side_sign};
use crate::soa::{SIDE_LEFT, SIDE_RIGHT, SkinBinding};

struct Ring {
    center: V3,
    u: V3,
    v: V3,
    ru: f32,
    rv: f32,
    power: f32,
}

struct Comp {
    verts: Vec<V3>,
    tris: Vec<[u32; 3]>,
    uvs: Vec<[f32; 2]>,
}

fn se(angle: f32, r: f32, p: f32) -> (f32, f32) {
    let c = angle.cos();
    let s = angle.sin();
    let sc = if c < 0.0 { -1.0 } else { 1.0 };
    let ss = if s < 0.0 { -1.0 } else { 1.0 };
    (r * sc * c.abs().powf(p), r * ss * s.abs().powf(p))
}

/// Closed ring loft with UVs. Returns a component whose triangle winding is
/// already outward (positive signed volume).
fn loft(rings: &[Ring], segments: usize, cap_start: V3, cap_end: V3) -> Comp {
    assert!(rings.len() >= 2);
    let mut verts = Vec::new();
    let mut uvs = Vec::new();
    let nr = rings.len();
    for (i, ring) in rings.iter().enumerate() {
        for k in 0..segments {
            let theta = core::f32::consts::TAU * k as f32 / segments as f32;
            let (x, y) = se(theta, 1.0, ring.power);
            let p = add(ring.center, add(mul(ring.u, x * ring.ru), mul(ring.v, y * ring.rv)));
            verts.push(p);
            uvs.push([k as f32 / segments as f32, i as f32 / (nr - 1) as f32]);
        }
    }
    let c0 = verts.len() as u32;
    verts.push(cap_start);
    uvs.push([0.5, 0.0]);
    let c1 = verts.len() as u32;
    verts.push(cap_end);
    uvs.push([0.5, 1.0]);
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let idx = |i: usize, k: usize| -> u32 { (i * segments + (k % segments)) as u32 };
    for i in 0..nr - 1 {
        for k in 0..segments {
            let a = idx(i, k);
            let b = idx(i, k + 1);
            let c = idx(i + 1, k + 1);
            let d = idx(i + 1, k);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    for k in 0..segments {
        tris.push([c0, idx(0, k + 1), idx(0, k)]);
        tris.push([c1, idx(nr - 1, k), idx(nr - 1, k + 1)]);
    }
    let mut comp = Comp { verts, tris, uvs };
    if signed_volume(&comp.verts, &comp.tris) < 0.0 {
        for t in &mut comp.tris {
            t.swap(1, 2);
        }
    }
    comp
}

fn signed_volume(verts: &[V3], tris: &[[u32; 3]]) -> f64 {
    let mut v = 0.0f64;
    for t in tris {
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        v += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
            / 6.0;
    }
    v
}

fn ellipsoid(center: V3, radii: V3, lats_deg: &[f32], segments: usize) -> Comp {
    let mut rings = Vec::new();
    for lat in lats_deg {
        let l = lat.to_radians();
        rings.push(Ring {
            center: [center[0], center[1] + radii[1] * l.sin(), center[2]],
            u: [1.0, 0.0, 0.0],
            v: [0.0, 0.0, 1.0],
            ru: radii[0] * l.cos(),
            rv: radii[2] * l.cos(),
            power: 1.0,
        });
    }
    let bottom = [center[0], center[1] - radii[1], center[2]];
    let top = [center[0], center[1] + radii[1], center[2]];
    loft(&rings, segments, bottom, top)
}

fn ring_torso(m: &Metrics, y_frac: f32) -> Ring {
    let (rx, rz) = m.torso_profile(y_frac);
    Ring {
        center: m.spine_point(y_frac),
        u: [1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        ru: rx,
        rv: rz,
        power: 0.85,
    }
}

fn ring_y(center: V3, rx: f32, rz: f32, power: f32) -> Ring {
    Ring { center, u: [1.0, 0.0, 0.0], v: [0.0, 0.0, 1.0], ru: rx, rv: rz, power }
}
fn ring_x(center: V3, ry: f32, rz: f32, power: f32) -> Ring {
    Ring { center, u: [0.0, 1.0, 0.0], v: [0.0, 0.0, 1.0], ru: ry, rv: rz, power }
}
fn ring_z(center: V3, rx: f32, ry: f32, power: f32) -> Ring {
    Ring { center, u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], ru: rx, rv: ry, power }
}

pub(crate) struct SkinBuild {
    pub rest_positions: Vec<[f32; 4]>,
    pub rest_normals: Vec<[f32; 4]>,
    pub rest_uv: Vec<[f32; 2]>,
    pub skin_triangles: Vec<[u32; 3]>,
    pub skin_bindings: Vec<SkinBinding>,
}

fn add_comp(all: &mut Vec<Comp>, c: Comp) {
    all.push(c);
}

pub(crate) fn build_skin(
    m: &Metrics,
    skel: &SkeletonBuild,
    tissue: &TissueBuild,
) -> Result<SkinBuild, AnatomyError> {
    let h = m.h;
    let g = m.limb_scale();
    let mut comps: Vec<Comp> = Vec::new();

    // Torso.
    {
        let yfs = [0.468f32, 0.505, 0.545, 0.585, 0.615, 0.655, 0.700, 0.745, 0.785, 0.812];
        let rings: Vec<Ring> = yfs.iter().map(|&y| ring_torso(m, y)).collect();
        let cb = [0.0, yfs[0] * h - 0.004 * h, rings[0].center[2]];
        let ct = [0.0, yfs[9] * h, rings[9].center[2]];
        add_comp(&mut comps, loft(&rings, 16, cb, ct));
    }
    // Head, jaw, neck.
    add_comp(
        &mut comps,
        ellipsoid(m.skull_center, m.skull_radii, &[-60.0, -35.0, -10.0, 15.0, 40.0, 65.0], 14),
    );
    add_comp(&mut comps, ellipsoid(m.jaw_center, m.jaw_radii, &[-55.0, 0.0, 55.0], 12));
    {
        let mut rings = Vec::new();
        for yf in [0.798f32, 0.830, 0.860, 0.888] {
            let y = yf * h;
            rings.push(ring_y(
                [0.0, y, m.spine_z(yf) + 0.012 * h],
                0.038 * h * g,
                0.040 * h * g,
                1.0,
            ));
        }
        let cb = rings[0].center;
        let ct = rings[3].center;
        add_comp(&mut comps, loft(&rings, 12, cb, ct));
    }

    // Limbs.
    for side in [SIDE_LEFT, SIDE_RIGHT] {
        let s = side_sign(side);

        // Arm (shoulder → wrist).
        {
            let u: [f32; 8] = [0.0, 0.10, 0.22, 0.45, 0.62, 0.72, 0.86, 1.0];
            let ry: [f32; 8] = [0.040, 0.041, 0.035, 0.028, 0.025, 0.028, 0.021, 0.016];
            let rz: [f32; 8] = [0.046, 0.047, 0.039, 0.032, 0.028, 0.031, 0.025, 0.022];
            let base = m.shoulder_joint(s);
            let wrist = m.wrist_center(s);
            let mut rings = Vec::new();
            for j in 0..8 {
                let cx = base[0] + (wrist[0] - base[0]) * u[j];
                rings.push(ring_x(
                    [cx, m.shoulder_y, m.arm_z()],
                    ry[j] * h * g,
                    rz[j] * h * g,
                    1.0,
                ));
            }
            let cb = rings[0].center;
            let ct = rings[7].center;
            add_comp(&mut comps, loft(&rings, 12, cb, ct));
        }

        // Hand palm + digits.
        {
            let hand = hand_layout(m, side);
            let wrist = hand.wrist;
            let ts = [0.0f32, 0.25, 0.50];
            let ry = [0.011f32, 0.012, 0.010];
            let rz = [0.030f32, 0.035, 0.031];
            let mut rings = Vec::new();
            for j in 0..3 {
                let c = add(wrist, [s * ts[j] * m.hand_len, 0.0, 0.0]);
                rings.push(ring_x(c, ry[j] * h * g, rz[j] * h * g, 0.9));
            }
            let cb = rings[0].center;
            let ct = rings[2].center;
            add_comp(&mut comps, loft(&rings, 8, cb, ct));

            for d in 0..5usize {
                let mcp = hand.digit_joints[d][0];
                let tip = hand.digit_joints[d][hand.digit_joint_count[d] - 1];
                let r = hand.digit_radius[d] * g;
                let mut rings = Vec::new();
                for t in [0.0f32, 0.45, 0.85, 1.0] {
                    let c = lerp(mcp, tip, t);
                    let rr = r * (1.0 - 0.22 * t);
                    rings.push(ring_x(c, rr, rr, 1.0));
                }
                let cb = rings[0].center;
                let ct = rings[3].center;
                add_comp(&mut comps, loft(&rings, 6, cb, ct));
            }
        }

        // Leg (hip → knee → ankle), with a single loft.
        {
            let y = [m.hip_y + 0.008 * h, m.hip_y - 0.035 * h, m.knee_y + 0.095 * h,
                     m.knee_y + 0.020 * h, m.knee_y, m.knee_y - 0.060 * h,
                     m.knee_y - 0.160 * h, m.ankle_y + 0.050 * h, m.ankle_y - 0.002 * h];
            let rx = [0.055f32, 0.055, 0.047, 0.039, 0.035, 0.036, 0.028, 0.020, 0.017];
            let rz = [0.062f32, 0.062, 0.054, 0.044, 0.038, 0.042, 0.033, 0.024, 0.022];
            let t = |yy: f32| -> f32 { ((m.hip_y - yy) / (m.hip_y - m.ankle_y)).clamp(0.0, 1.0) };
            let mut rings = Vec::new();
            for j in 0..9 {
                let cx = s * lerp_f(m.hip_x, m.ankle_x, t(y[j]));
                rings.push(ring_y([cx, y[j], 0.0], rx[j] * h * g, rz[j] * h * g, 1.0));
            }
            let cb = rings[0].center;
            let ct = rings[8].center;
            add_comp(&mut comps, loft(&rings, 12, cb, ct));
        }

        // Foot bulk + toes.
        {
            let zs = [-0.045f32, -0.020, 0.020, 0.060, 0.098];
            let cy = [0.030f32, 0.034, 0.034, 0.027, 0.018];
            let rx = [0.022f32, 0.028, 0.030, 0.034, 0.034];
            let ry = [0.026f32, 0.030, 0.028, 0.020, 0.014];
            let mut rings = Vec::new();
            for j in 0..5 {
                rings.push(ring_z(
                    [s * m.ankle_x, cy[j] * h, zs[j] * h],
                    rx[j] * h * g,
                    ry[j] * h * g,
                    0.85,
                ));
            }
            let cb = rings[0].center;
            let ct = rings[4].center;
            add_comp(&mut comps, loft(&rings, 10, cb, ct));

            let foot = foot_layout(m, side);
            for d in 0..5usize {
                let mtp = foot.toe_joints[d][0];
                let tip = foot.toe_joints[d][foot.toe_joint_count[d] - 1];
                let r = foot.toe_radius[d] * g;
                let mut rings = Vec::new();
                for t in [0.0f32, 0.55, 1.0] {
                    let c = lerp(mtp, tip, t);
                    let rr = r * (1.0 - 0.20 * t);
                    rings.push(ring_z(c, rr, rr, 1.0));
                }
                let cb = rings[0].center;
                let ct = rings[2].center;
                add_comp(&mut comps, loft(&rings, 6, cb, ct));
            }
        }
    }

    // Concatenate and build normals + triangles.
    let total_v: usize = comps.iter().map(|c| c.verts.len()).sum();
    let mut positions: Vec<V3> = Vec::with_capacity(total_v);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(total_v);
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for c in &comps {
        let base = positions.len() as u32;
        positions.extend_from_slice(&c.verts);
        uvs.extend_from_slice(&c.uvs);
        for t in &c.tris {
            tris.push([base + t[0], base + t[1], base + t[2]]);
        }
    }
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for t in &tris {
        let a = positions[t[0] as usize];
        let b = positions[t[1] as usize];
        let c = positions[t[2] as usize];
        let n = cross(sub(b, a), sub(c, a));
        for &i in t {
            normals[i as usize] = add(normals[i as usize], n);
        }
    }
    for n in &mut normals {
        *n = normalize_or(*n, [0.0, 1.0, 0.0]);
    }

    // --- Binding: 4 bone weights + barycentric tet embedding ---------------
    let bone_count = skel.bones.len();
    let bone_a: Vec<V3> = skel.bones.iter().map(|b| from4(b.head)).collect();
    let bone_b: Vec<V3> = skel.bones.iter().map(|b| from4(b.tail)).collect();
    let tet_count = tissue.tetrahedra.len();
    let eps = 0.02 * h;
    let mut bindings: Vec<SkinBinding> = Vec::with_capacity(positions.len());
    for p in &positions {
        // Closest 4 bones.
        let mut best: [(f32, u32); 4] = [(f32::INFINITY, 0); 4];
        for bi in 0..bone_count {
            let a = bone_a[bi];
            let b = bone_b[bi];
            let ab = sub(b, a);
            let l2 = len_sq(ab).max(1e-12);
            let t = (dot(sub(*p, a), ab) / l2).clamp(0.0, 1.0);
            let c = add(a, mul(ab, t));
            let d = dist(*p, c);
            let mut worst = 0usize;
            for k in 0..4 {
                if best[k].0 > best[worst].0 {
                    worst = k;
                }
            }
            if d < best[worst].0 {
                best[worst] = (d, bi as u32);
            }
        }
        best.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
        let mut weights = [0.0f32; 4];
        let mut bones = [0u32; 4];
        let mut sum = 0.0f32;
        for k in 0..4 {
            bones[k] = best[k].1;
            let w = 1.0 / (best[k].0 + eps).powi(3);
            weights[k] = w;
            sum += w;
        }
        for w in &mut weights {
            *w /= sum;
        }
        // adjust the largest weight so the f32 lanes sum to exactly 1.
        let ssum: f32 = weights.iter().sum();
        weights[0] += 1.0 - ssum;

        // Best tet (maximise the minimum barycentric coordinate).
        let mut best_tet = 0u32;
        let mut best_min = f32::NEG_INFINITY;
        let mut best_bary = [0.0f32; 4];
        for ti in 0..tet_count {
            let t = tissue.tetrahedra[ti];
            let inv = &tissue.tet_inv_rest[ti];
            let l1 = inv[0] * p[0] + inv[1] * p[1] + inv[2] * p[2] + inv[3];
            let l2 = inv[4] * p[0] + inv[5] * p[1] + inv[6] * p[2] + inv[7];
            let l3 = inv[8] * p[0] + inv[9] * p[1] + inv[10] * p[2] + inv[11];
            let l0 = 1.0 - l1 - l2 - l3;
            let m = l0.min(l1).min(l2).min(l3);
            if m > best_min {
                best_min = m;
                best_tet = ti as u32;
                best_bary = [l0, l1, l2, l3];
                let _ = t;
            }
        }
        // Best-tet bary is the affine inverse; renormalise tiny f32 drift.
        let bsum: f32 = best_bary.iter().sum();
        if bsum.abs() > 0.0 {
            for v in &mut best_bary {
                *v /= bsum;
            }
        }
        bindings.push(SkinBinding {
            bones,
            weights,
            tet: best_tet,
            _reserved: [0; 3],
            bary: best_bary,
        });
    }

    Ok(SkinBuild {
        rest_positions: positions.iter().map(|p| to4(*p)).collect(),
        rest_normals: normals.iter().map(|n| [n[0], n[1], n[2], 0.0]).collect(),
        rest_uv: uvs,
        skin_triangles: tris,
        skin_bindings: bindings,
    })
}

/// Utility used by validation/tests: fraction of skin vertices whose chosen
/// tet barycentric weights are all non-negative.
pub fn skin_containment_fraction(asset: &crate::AnatomyAsset) -> f32 {
    let b = asset.skin_bindings();
    if b.is_empty() {
        return 0.0;
    }
    let inside = b.iter().filter(|s| s.bary.iter().all(|w| *w >= -1e-5)).count();
    inside as f32 / b.len() as f32
}
