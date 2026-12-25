// SPDX-License-Identifier: GPL-3.0-only

//! Geometric & kinematic QA checks for the watertight `genny-v5` pelvic ROI.
//!
//! Computes exact spatial-hashed triangle-triangle self-intersections,
//! deformed-vs-rest triangle normal inversions (against the bone-rotated local
//! frame), maximum adjacent-triangle dihedral angles, and 2D Cauchy-Green
//! principal stretch bounds inside the pelvic region of interest.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy_math::{Quat, Vec3, vec3};

use crate::cage::{BONE_COUNT, GrownHuman, HumanPose, measure_height};
use crate::tissue_physics::{StrainSample, SurfaceStrainSolver};

/// Quantitative geometric quality metrics for a posed or rest pelvic ROI.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PelvicQaReport {
    pub roi_vertices: usize,
    pub roi_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub inverted_triangles: usize,
    pub self_intersections: usize,
    pub max_dihedral_deg: f32,
    pub min_stretch: f32,
    pub max_stretch: f32,
    pub min_signed_normal_dot: f32,
}

impl PelvicQaReport {
    /// Strict production gate for rest/posed pelvic deformation quality.
    #[must_use]
    pub fn passes_strict_gate(&self, max_dihedral_limit: f32, min_stretch_limit: f32, max_stretch_limit: f32) -> bool {
        self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.inverted_triangles == 0
            && self.self_intersections == 0
            && self.max_dihedral_deg <= max_dihedral_limit
            && self.min_stretch >= min_stretch_limit
            && self.max_stretch <= max_stretch_limit
    }
}

/// Evaluates full pelvic ROI geometry QA for `human` under `pose` (or rest if `pose` is `None`).
#[must_use]
pub fn evaluate_pelvis_qa(human: &GrownHuman, pose: Option<&HumanPose>) -> PelvicQaReport {
    let topo = human.topology_stats();
    let h_m = measure_height(&human.rest_positions).unwrap_or(1.72);
    let sc = h_m / 1.72;

    // Pelvic ROI spans upper thighs, groin, vulva/shaft/scrotum, perineum & gluteal fold.
    let in_roi: Vec<bool> = human
        .rest_positions
        .iter()
        .map(|p| p.x.abs() < 0.145 * sc && p.y > 0.37 * h_m && p.y < 0.57 * h_m)
        .collect();
    let roi_verts: Vec<u32> = in_roi
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i as u32))
        .collect();

    let (posed_pos, world_q) = if let Some(p) = pose {
        let (pp, _) = human.posed(p);
        (pp, compute_world_quats(human, p))
    } else {
        (human.positions.clone(), [Quat::IDENTITY; BONE_COUNT])
    };

    // Collect ROI triangles (any triangle with all 3 vertices in ROI).
    let mut roi_tris: Vec<[u32; 3]> = Vec::new();
    for tri in human.indices.chunks_exact(3) {
        if in_roi[tri[0] as usize] && in_roi[tri[1] as usize] && in_roi[tri[2] as usize] {
            roi_tris.push([tri[0], tri[1], tri[2]]);
        }
    }

    // 1. Deformed-vs-rest triangle normal inversion relative to bone-rotated rest frame.
    let mut inverted_triangles = 0usize;
    let mut min_signed_normal_dot = 1.0f32;
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(roi_tris.len());
    for &[a, b, c] in &roi_tris {
        let ra = human.rest_positions[a as usize];
        let rb = human.rest_positions[b as usize];
        let rc = human.rest_positions[c as usize];
        let rn = (rb - ra).cross(rc - ra);
        let rn_len = rn.length();

        let pa = posed_pos[a as usize];
        let pb = posed_pos[b as usize];
        let pc = posed_pos[c as usize];
        let pn = (pb - pa).cross(pc - pa);
        let pn_len = pn.length();

        let pn_unit = if pn_len > 1e-12 { pn / pn_len } else { Vec3::ZERO };
        tri_normals.push(pn_unit);

        if rn_len > 1e-12 {
            let rn_unit = rn / rn_len;
            // Average dominant bone rotation across the 3 vertices to compute expected outward normal.
            let mut expected = Vec3::ZERO;
            for vi in [a as usize, b as usize, c as usize] {
                let ids = human.bones[vi];
                let ws = human.weights[vi];
                for k in 0..4 {
                    if ws[k] > 0.0 {
                        expected += (world_q[ids[k] as usize] * rn_unit) * ws[k];
                    }
                }
            }
            let expected_unit = expected.try_normalize().unwrap_or(rn_unit);
            let d = if pn_len > 1e-12 {
                pn_unit.dot(expected_unit)
            } else {
                -1.0
            };
            min_signed_normal_dot = min_signed_normal_dot.min(d);
            if d <= 0.0 {
                inverted_triangles += 1;
            }
        }
    }

    // 2. Maximum dihedral angle across adjacent triangles in ROI.
    let mut edge_to_tri: HashMap<(u32, u32), usize> = HashMap::with_capacity(roi_tris.len() * 2);
    let mut max_dihedral_deg = 0.0f32;
    for (ti, &[a, b, c]) in roi_tris.iter().enumerate() {
        let edges = [(a, b), (b, c), (c, a)];
        for (u, v) in edges {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&other) = edge_to_tri.get(&key) {
                let n0 = tri_normals[ti];
                let n1 = tri_normals[other];
                if n0.length_squared() > 0.5 && n1.length_squared() > 0.5 {
                    let ang = n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
                    if ang > max_dihedral_deg {
                        max_dihedral_deg = ang;
                    }
                }
            } else {
                edge_to_tri.insert(key, ti);
            }
        }
    }

    // 3. Exact spatial-hashed non-adjacent triangle-triangle self-intersections in ROI.
    let self_intersections = count_self_intersections(&posed_pos, &roi_tris, 0.012 * sc);

    // 4. 2D Cauchy-Green principal stretch bounds (true linear stretch sigma = sqrt(lambda)).
    let solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi_verts);
    let mut samples = vec![StrainSample::default(); solver.roi_vertex_count()];
    solver.solve_into(&posed_pos, &mut samples);
    let mut min_stretch = f32::MAX;
    let mut max_stretch = 0.0f32;
    for s in &samples {
        if s.lambda_min.is_finite() && s.lambda_min > 0.0 {
            min_stretch = min_stretch.min(s.lambda_min.sqrt());
        }
        if s.lambda_max.is_finite() {
            max_stretch = max_stretch.max(s.lambda_max.max(0.0).sqrt());
        }
    }
    if min_stretch == f32::MAX {
        min_stretch = 1.0;
    }

    PelvicQaReport {
        roi_vertices: roi_verts.len(),
        roi_triangles: roi_tris.len(),
        boundary_edges: topo.boundary_edges,
        non_manifold_edges: topo.non_manifold_edges,
        inverted_triangles,
        self_intersections,
        max_dihedral_deg,
        min_stretch,
        max_stretch,
        min_signed_normal_dot,
    }
}

fn compute_world_quats(human: &GrownHuman, pose: &HumanPose) -> [Quat; BONE_COUNT] {
    let mut world_q = [Quat::IDENTITY; BONE_COUNT];
    for i in 0..BONE_COUNT {
        if let Some(par) = human.parents[i] {
            world_q[i] = (world_q[par as usize] * pose.local_rot[i]).normalize();
        } else {
            world_q[i] = pose.local_rot[i].normalize();
        }
    }
    world_q
}

fn count_self_intersections(pos: &[Vec3], tris: &[[u32; 3]], cell: f32) -> usize {
    let inv = 1.0 / cell.max(1e-4);
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(tris.len());
    let mut aabbs: Vec<(Vec3, Vec3)> = Vec::with_capacity(tris.len());

    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let pa = pos[a as usize];
        let pb = pos[b as usize];
        let pc = pos[c as usize];
        let mn = pa.min(pb).min(pc);
        let mx = pa.max(pb).max(pc);
        aabbs.push((mn, mx));
        let lo = (
            (mn.x * inv).floor() as i32,
            (mn.y * inv).floor() as i32,
            (mn.z * inv).floor() as i32,
        );
        let hi = (
            (mx.x * inv).floor() as i32,
            (mx.y * inv).floor() as i32,
            (mx.z * inv).floor() as i32,
        );
        // Guard against pathological huge triangles blowing up grid insertion.
        if (hi.0 - lo.0) > 16 || (hi.1 - lo.1) > 16 || (hi.2 - lo.2) > 16 {
            continue;
        }
        for z in lo.2..=hi.2 {
            for y in lo.1..=hi.1 {
                for x in lo.0..=hi.0 {
                    grid.entry((x, y, z)).or_default().push(ti);
                }
            }
        }
    }

    let mut tested: HashMap<(usize, usize), ()> = HashMap::new();
    let mut hits = 0usize;
    for bucket in grid.values() {
        for idx_i in 0..bucket.len() {
            let i = bucket[idx_i];
            let t0 = tris[i];
            let (mn0, mx0) = aabbs[i];
            for &j in &bucket[idx_i + 1..] {
                let pair = if i < j { (i, j) } else { (j, i) };
                let t1 = tris[j];
                // Skip triangles sharing any vertex.
                if t0[0] == t1[0]
                    || t0[0] == t1[1]
                    || t0[0] == t1[2]
                    || t0[1] == t1[0]
                    || t0[1] == t1[1]
                    || t0[1] == t1[2]
                    || t0[2] == t1[0]
                    || t0[2] == t1[1]
                    || t0[2] == t1[2]
                {
                    continue;
                }
                let (mn1, mx1) = aabbs[j];
                if mx0.x < mn1.x
                    || mx1.x < mn0.x
                    || mx0.y < mn1.y
                    || mx1.y < mn0.y
                    || mx0.z < mn1.z
                    || mx1.z < mn0.z
                {
                    continue;
                }
                if tested.insert(pair, ()).is_some() {
                    continue;
                }
                if tri_tri_intersect(
                    pos[t0[0] as usize],
                    pos[t0[1] as usize],
                    pos[t0[2] as usize],
                    pos[t1[0] as usize],
                    pos[t1[1] as usize],
                    pos[t1[2] as usize],
                ) {
                    hits += 1;
                }
            }
        }
    }
    hits
}

/// Exact non-coplanar triangle-triangle intersection test (segment-vs-triangle both ways).
fn tri_tri_intersect(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> bool {
    let edges_a = [(a0, a1), (a1, a2), (a2, a0)];
    for (p, q) in edges_a {
        if seg_tri_intersect(p, q, b0, b1, b2) {
            return true;
        }
    }
    let edges_b = [(b0, b1), (b1, b2), (b2, b0)];
    for (p, q) in edges_b {
        if seg_tri_intersect(p, q, a0, a1, a2) {
            return true;
        }
    }
    false
}

fn seg_tri_intersect(p0: Vec3, p1: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> bool {
    let d = p1 - p0;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = d.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-10 {
        return false;
    }
    let f = 1.0 / a;
    let s = p0 - v0;
    let u = f * s.dot(h);
    if !(1e-5..=1.0 - 1e-5).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = f * d.dot(q);
    if v < 1e-5 || u + v > 1.0 - 1e-5 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 1e-5 && t < 1.0 - 1e-5
}

/// Standard 6-pose extreme pelvic stress suite used by QA & visual proof harnesses.
#[must_use]
pub fn standard_pelvis_stress_poses() -> Vec<(&'static str, HumanPose)> {
    use crate::cage::{HumanBone, MotionKind, pose_for_motion};

    let idle = pose_for_motion(MotionKind::Idle, 0.0);
    let walk = pose_for_motion(MotionKind::Walk, 0.25);
    let run = pose_for_motion(MotionKind::Run, 0.35);

    let mut deep_squat = HumanPose::default();
    deep_squat.root_offset = vec3(0.0, -0.34, -0.06);
    deep_squat.local_rot[HumanBone::Pelvis as usize] = Quat::from_rotation_x(0.24);
    deep_squat.local_rot[HumanBone::Lumbar as usize] = Quat::from_rotation_x(0.18);
    deep_squat.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_x(-1.35);
    deep_squat.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_x(-1.35);
    deep_squat.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(1.65);
    deep_squat.local_rot[HumanBone::ShinR as usize] = Quat::from_rotation_x(1.65);

    let mut wide_abduct = HumanPose::default();
    wide_abduct.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(0.72);
    wide_abduct.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-0.72);

    let mut high_leg_lift = HumanPose::default();
    high_leg_lift.local_rot[HumanBone::ThighL as usize] =
        Quat::from_rotation_x(-1.18) * Quat::from_rotation_z(0.26);
    high_leg_lift.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(0.35);
    high_leg_lift.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_x(0.12);

    vec![
        ("Idle", idle),
        ("Walk", walk),
        ("Run", run),
        ("DeepSquat", deep_squat),
        ("WideAbduction", wide_abduct),
        ("HighLegLift", high_leg_lift),
    ]
}
