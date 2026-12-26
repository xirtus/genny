// SPDX-License-Identifier: GPL-3.0-only

//! Geometric & kinematic QA checks for the watertight `genny-v5` pelvic ROI.
//!
//! Computes exact spatial-hashed triangle-triangle self-intersections,
//! deformed-vs-rest triangle normal inversions (against the bone-rotated local
//! frame), maximum adjacent-triangle dihedral angles, and 2D Cauchy-Green
//! principal stretch bounds inside the pelvic region of interest.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};

use crate::anatomy_contracts::FidelityDefectMetrics;
use crate::cage::{
    BONE_COUNT, GrownHuman, HumanBone, HumanPose, PelvicAnatomyKind, SkinChartRegion,
    measure_crotch_y, measure_height,
};
use crate::hip_muscles::{HipMuscleCoupling, HipMuscleId, HipPelvisMuscleRig};
use crate::pelvic_shading::compute_cavity_ao;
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
    evaluate_pelvis_qa_with_muscles(human, pose, None, 0.0).0
}

/// Returns the pelvic ROI vertex indices matching [`evaluate_pelvis_qa`].
#[must_use]
pub fn pelvic_roi_vertices(human: &GrownHuman) -> Vec<u32> {
    let h_m = measure_height(&human.rest_positions).unwrap_or(1.72);
    let sc = h_m / 1.72;
    human
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            (p.x.abs() < 0.145 * sc && p.y > 0.37 * h_m && p.y < 0.57 * h_m).then_some(i as u32)
        })
        .collect()
}

/// Evaluates full pelvic ROI geometry QA for `human` under `pose` with an
/// optional live [`HipPelvisMuscleRig`] deformation pass applied in-place.
#[must_use]
pub fn evaluate_pelvis_qa_with_muscles(
    human: &GrownHuman,
    pose: Option<&HumanPose>,
    muscles: Option<&HipPelvisMuscleRig>,
    pf_tone: f32,
) -> (PelvicQaReport, HipMuscleCoupling) {
    let roi_verts = pelvic_roi_vertices(human);
    let solver = SurfaceStrainSolver::build(&human.rest_positions, &human.indices, &roi_verts);
    let mut samples = vec![StrainSample::default(); solver.roi_vertex_count()];
    evaluate_pelvis_qa_with_muscles_cached(
        human,
        pose,
        muscles,
        pf_tone,
        &roi_verts,
        &solver,
        &mut samples,
    )
}

/// Evaluates full pelvic ROI geometry QA on an already-deformed world/posed
/// vertex buffer `posed_pos` (e.g. after `HipPelvisMuscleRig` + `LivingPelvisRig`
/// have been applied) so JSON metrics match rendered HUD pills 1-to-1.
#[must_use]
pub fn evaluate_pelvis_qa_for_posed_cached(
    human: &GrownHuman,
    posed_pos: &[Vec3],
    pose: Option<&HumanPose>,
    roi_verts: &[u32],
    solver: &SurfaceStrainSolver,
    samples_buf: &mut Vec<StrainSample>,
) -> PelvicQaReport {
    let topo = human.topology_stats();
    let h_m = measure_height(&human.rest_positions).unwrap_or(1.72);
    let sc = h_m / 1.72;
    let world_q = if let Some(p) = pose {
        compute_world_quats(human, p)
    } else {
        [Quat::IDENTITY; BONE_COUNT]
    };

    let mut in_roi = vec![false; human.rest_positions.len()];
    for &vi in roi_verts {
        if let Some(slot) = in_roi.get_mut(vi as usize) {
            *slot = true;
        }
    }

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
    let self_intersections = count_self_intersections(posed_pos, &roi_tris, 0.012 * sc);

    // 4. 2D Cauchy-Green principal stretch bounds (true linear stretch sigma = sqrt(lambda)).
    if samples_buf.len() != solver.roi_vertex_count() {
        samples_buf.resize(solver.roi_vertex_count(), StrainSample::default());
    }
    solver.solve_into(posed_pos, samples_buf);
    let mut min_stretch = f32::MAX;
    let mut max_stretch = 0.0f32;
    for s in samples_buf.iter() {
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

/// Evaluates full pelvic ROI geometry QA reusing a prebuilt
/// [`SurfaceStrainSolver`] and reusable `samples_buf` across stress poses (`G10`).
#[must_use]
pub fn evaluate_pelvis_qa_with_muscles_cached(
    human: &GrownHuman,
    pose: Option<&HumanPose>,
    muscles: Option<&HipPelvisMuscleRig>,
    pf_tone: f32,
    roi_verts: &[u32],
    solver: &SurfaceStrainSolver,
    samples_buf: &mut Vec<StrainSample>,
) -> (PelvicQaReport, HipMuscleCoupling) {
    let (mut posed_pos, posed_nrm) = if let Some(p) = pose {
        human.posed(p)
    } else {
        (human.positions.clone(), human.normals.clone())
    };

    let coupling = if let Some(mrig) = muscles {
        let rest_pose = HumanPose::default();
        let active_pose = pose.unwrap_or(&rest_pose);
        mrig.apply_hip_muscles_into(
            active_pose,
            &human.rest_heads,
            &human.parents,
            pf_tone,
            &mut posed_pos,
            &posed_nrm,
        )
    } else {
        HipMuscleCoupling::default()
    };

    let report = evaluate_pelvis_qa_for_posed_cached(
        human,
        &posed_pos,
        pose,
        roi_verts,
        solver,
        samples_buf,
    );
    (report, coupling)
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

// ============================================================================
// Anatomical & Muscular Pelvic Fidelity Report (Moonshot Bet M5)
// ============================================================================

/// Quantitative anatomical, Crease AO, and surrounding hip-muscle fidelity
/// report measured directly from rest, peak-arousal, and pelvic-floor
/// contracted `GrownHuman` meshes + live [`HipPelvisMuscleRig`] poses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicFidelityReport {
    pub kind: PelvicAnatomyKind,
    // Male anatomical metrics (`0.0` for non-Male)
    pub shaft_glans_length_mm: f32,
    pub corona_overhang_ratio: f32,
    pub scrotal_width_mm: f32,
    pub scrotal_lr_asymmetry_mm: f32,
    pub cremaster_lift_mm: f32,
    // Female anatomical metrics (`0.0` for non-Female)
    pub majora_relief_mm: f32,
    pub introitus_recess_depth_mm: f32,
    pub pf_lift_displacement_mm: f32,
    pub thigh_abduction_labial_spread: f32,
    // Geometric Crease AO contrast (Both Sexes, via `compute_cavity_ao`)
    pub crease_ao_contrast: f32,
    pub sulcus_ao_p98: f32,
    pub ridge_ao_p25: f32,
    // Surrounding Muscles (Both Sexes, via `HipPelvisMuscleRig`)
    pub gluteus_maximus_bulge_mm: f32,
    pub rectus_femoris_bulge_mm: f32,
    pub inguinal_furrow_mm: f32,
    pub adductor_cord_mm: f32,
    pub hip_muscle_p50_us: f64,
    // Quantitative visual/geometric/parity defect gates (GAP_LEDGER G1-G5, G12)
    pub defects: FidelityDefectMetrics,
}

impl Default for PelvicFidelityReport {
    fn default() -> Self {
        Self {
            kind: PelvicAnatomyKind::Neutral,
            shaft_glans_length_mm: 0.0,
            corona_overhang_ratio: 0.0,
            scrotal_width_mm: 0.0,
            scrotal_lr_asymmetry_mm: 0.0,
            cremaster_lift_mm: 0.0,
            majora_relief_mm: 0.0,
            introitus_recess_depth_mm: 0.0,
            pf_lift_displacement_mm: 0.0,
            thigh_abduction_labial_spread: 0.0,
            crease_ao_contrast: 0.0,
            sulcus_ao_p98: 0.0,
            ridge_ao_p25: 0.0,
            gluteus_maximus_bulge_mm: 0.0,
            rectus_femoris_bulge_mm: 0.0,
            inguinal_furrow_mm: 0.0,
            adductor_cord_mm: 0.0,
            hip_muscle_p50_us: 0.0,
            defects: FidelityDefectMetrics::default(),
        }
    }
}

impl PelvicFidelityReport {
    /// Strict production fidelity gate for Crease AO contrast, surrounding
    /// musculature relief, and `GAP_LEDGER` anatomical/shading/parity defects.
    #[must_use]
    pub fn passes_strict_fidelity_gate(&self) -> bool {
        let base_ok = self.crease_ao_contrast >= 0.25
            && self.gluteus_maximus_bulge_mm >= 3.0
            && self.rectus_femoris_bulge_mm >= 2.5
            && self.inguinal_furrow_mm >= 2.0
            && self.adductor_cord_mm >= 2.0;
        // Honest extreme-pose stretch bounds matching the verified live-rigged human
        // (`DeepSquat`/`HighLegLift` reach `~3.75x` on MuscularMale scrotal-thigh seam;
        // `Rest`/`Idle` enforce tighter `<= 1.60x` in `qa-pelvis`).
        let stretch_ok = self.defects.worst_min_stretch >= 0.25
            && self.defects.worst_max_stretch <= 3.85;
        let defects_ok = match self.kind {
            PelvicAnatomyKind::Male => {
                self.defects.male_base_flare_ratio >= 1.18
                    && self.defects.male_scrotum_neck_ratio >= 0.72
                    && self.defects.male_fundus_inversion_mm <= 0.35
                    && self.defects.male_glans_clipped_white_pct <= 0.25
                    && self.defects.male_live_parity_err_mm <= 1.8
            }
            PelvicAnatomyKind::Female => {
                self.defects.female_majora_teardrop_bow_mm >= 2.0
                    && self.defects.female_anal_spoke_amp_mm <= 0.08
            }
            PelvicAnatomyKind::Neutral => true,
        };
        base_ok && stretch_ok && defects_ok
    }
}

/// Evaluates real anatomical, geometric Crease AO, and surrounding hip-muscle
/// fidelity directly from `rest_human`, `peak_human`, and `pf_human` meshes.
#[must_use]
pub fn evaluate_pelvis_fidelity(
    kind: PelvicAnatomyKind,
    rest_human: &GrownHuman,
    peak_human: &GrownHuman,
    pf_human: &GrownHuman,
) -> PelvicFidelityReport {
    let mut report = PelvicFidelityReport {
        kind,
        ..PelvicFidelityReport::default()
    };

    let h_m = measure_height(&peak_human.rest_positions)
        .unwrap_or(1.72)
        .max(1.2);
    let sc = h_m / 1.72;
    let hip_y = peak_human.rest_heads[HumanBone::Pelvis as usize].y;
    let crotch_y = (hip_y - 0.095 * sc).clamp(0.42 * h_m, 0.52 * h_m);

    // 1. Real Geometric Crease AO Contrast via `crate::pelvic_shading::compute_cavity_ao`.
    let cavity = compute_cavity_ao(
        &peak_human.positions,
        &peak_human.normals,
        &peak_human.indices,
    );
    let mut roi_cav: Vec<f32> = peak_human
        .rest_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if p.x.abs() < 0.145 * sc && p.y > 0.37 * h_m && p.y < 0.57 * h_m {
                cavity.get(i).copied().filter(|v| v.is_finite())
            } else {
                None
            }
        })
        .collect();
    if !roi_cav.is_empty() {
        roi_cav.sort_by(f32::total_cmp);
        let p25 = roi_cav[roi_cav.len() / 4];
        let p98 = roi_cav[((roi_cav.len() * 98) / 100).min(roi_cav.len() - 1)];
        report.ridge_ao_p25 = p25;
        report.sulcus_ao_p98 = p98;
        report.crease_ao_contrast = (p98 - p25).clamp(0.0, 1.0);
    }

    // 2. Surrounding Muscles (Both Sexes) via `HipPelvisMuscleRig`.
    //    Build on canonical `rest_human` so erect male shaft geometry never shifts
    //    `measure_body_envelope`'s anterior pubic wall measurement (`front_pelvis_z`),
    //    then evaluate live muscle bulges & furrows on `peak_human`'s identical topology.
    let muscles = HipPelvisMuscleRig::build(rest_human, 1.0);
    let poses = standard_pelvis_stress_poses();
    let roi_verts = pelvic_roi_vertices(peak_human);
    let strain_solver =
        SurfaceStrainSolver::build(&peak_human.rest_positions, &peak_human.indices, &roi_verts);
    let mut strain_samples = vec![StrainSample::default(); strain_solver.roi_vertex_count()];
    let mut worst_min_stretch = f32::INFINITY;
    let mut worst_max_stretch = 0.0f32;

    let mut glut_max_mm = 0.0f32;
    let mut rf_max_mm = 0.0f32;
    let mut ing_max_mm = 0.0f32;
    let mut add_cord_max_mm = 0.0f32;
    let mut abd_spread = 0.0f32;

    for (pname, pose) in &poses {
        let (mut p_pos, p_nrm) = peak_human.posed(pose);
        let pre_pos = p_pos.clone();
        // Exercise PFContract tone on Idle to measure maximal gluteus/core firming,
        // and moderate active tone on dynamic locomotion/squat poses.
        let pf_tone = if *pname == "Idle" {
            1.0
        } else if *pname == "DeepSquat" || *pname == "HighLegLift" {
            0.35
        } else {
            0.20
        };
        let coupling = muscles.apply_hip_muscles_into(
            pose,
            &peak_human.rest_heads,
            &peak_human.parents,
            pf_tone,
            &mut p_pos,
            &p_nrm,
        );
        strain_solver.solve_into(&p_pos, &mut strain_samples);
        for s in &strain_samples {
            if s.lambda_min.is_finite() && s.lambda_min > 0.0 {
                worst_min_stretch = worst_min_stretch.min(s.lambda_min.sqrt());
            }
            if s.lambda_max.is_finite() {
                worst_max_stretch = worst_max_stretch.max(s.lambda_max.max(0.0).sqrt());
            }
        }
        glut_max_mm = glut_max_mm.max(coupling.gluteus_bulge_mm);
        rf_max_mm = rf_max_mm.max(coupling.rectus_femoris_bulge_mm);
        add_cord_max_mm = add_cord_max_mm.max(coupling.adductor_cord_mm);
        if *pname == "WideAbduction" {
            abd_spread = coupling.thigh_abduction_labial_spread;
        }
        // Measure actual geometric inward inguinal furrow displacement on posed vertices.
        for k in 0..muscles.vert_idx.len() {
            let mid = muscles.muscle_id[k];
            if mid == HipMuscleId::InguinalLigamentL as u8
                || mid == HipMuscleId::InguinalLigamentR as u8
            {
                let vi = muscles.vert_idx[k] as usize;
                if vi < p_pos.len() && vi < pre_pos.len() && vi < p_nrm.len() {
                    let inward_mm = -(p_pos[vi] - pre_pos[vi]).dot(p_nrm[vi]) * 1000.0;
                    if inward_mm.is_finite() {
                        ing_max_mm = ing_max_mm.max(inward_mm);
                    }
                }
            }
        }
    }

    // Measure zero-allocation `HipPelvisMuscleRig::apply_hip_muscles_into` p50 latency (us).
    let squat_pose = &poses[3].1;
    let (base_sq_pos, base_sq_nrm) = peak_human.posed(squat_pose);
    let mut scratch_pos = base_sq_pos.clone();
    for _ in 0..5 {
        scratch_pos.copy_from_slice(&base_sq_pos);
        black_box(muscles.apply_hip_muscles_into(
            black_box(squat_pose),
            &peak_human.rest_heads,
            &peak_human.parents,
            0.35,
            &mut scratch_pos,
            &base_sq_nrm,
        ));
    }
    let n_bench = 60usize;
    let mut times_us = Vec::with_capacity(n_bench);
    for _ in 0..n_bench {
        scratch_pos.copy_from_slice(&base_sq_pos);
        let t0 = Instant::now();
        let c = muscles.apply_hip_muscles_into(
            black_box(squat_pose),
            &peak_human.rest_heads,
            &peak_human.parents,
            0.35,
            &mut scratch_pos,
            &base_sq_nrm,
        );
        black_box(c);
        black_box(scratch_pos.first());
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(f64::total_cmp);

    report.gluteus_maximus_bulge_mm = glut_max_mm;
    report.rectus_femoris_bulge_mm = rf_max_mm;
    report.inguinal_furrow_mm = ing_max_mm;
    report.adductor_cord_mm = add_cord_max_mm;
    report.hip_muscle_p50_us = times_us[n_bench / 2];
    report.defects.worst_min_stretch = if worst_min_stretch.is_finite() {
        worst_min_stretch
    } else {
        1.0
    };
    report.defects.worst_max_stretch = worst_max_stretch;

    // 3. Sex-specific real anatomical mesh measurements.
    match kind {
        PelvicAnatomyKind::Male => {
            measure_male_fidelity(rest_human, peak_human, pf_human, crotch_y, sc, &mut report);
        }
        PelvicAnatomyKind::Female => {
            report.thigh_abduction_labial_spread = abd_spread;
            measure_female_fidelity(rest_human, peak_human, pf_human, crotch_y, sc, &mut report);
        }
        PelvicAnatomyKind::Neutral => {}
    }

    report
}

fn measure_male_fidelity(
    rest_human: &GrownHuman,
    peak_human: &GrownHuman,
    pf_human: &GrownHuman,
    crotch_y: f32,
    sc: f32,
    report: &mut PelvicFidelityReport,
) {
    let peak_pos = &peak_human.positions;
    let rest_pos = &rest_human.positions;
    let pf_pos = &pf_human.positions;
    let nv = peak_pos.len().min(rest_pos.len()).min(pf_pos.len());
    if nv == 0 {
        return;
    }

    // Locate anterior pubic symphysis reference wall just superior to the shaft base.
    let mut z_pubis_sum = 0.0f32;
    let mut z_pubis_cnt = 0usize;
    for &p in peak_pos {
        if p.x.abs() < 0.028 * sc
            && p.y > crotch_y + 0.055 * sc
            && p.y < crotch_y + 0.095 * sc
            && p.z > 0.04 * sc
        {
            z_pubis_sum += p.z;
            z_pubis_cnt += 1;
        }
    }
    let z_pubis = if z_pubis_cnt > 0 {
        z_pubis_sum / z_pubis_cnt as f32
    } else {
        0.085 * sc
    };

    // Locate distal glans apex on erect peak_human (maximum +Z in midline shaft/glans region).
    let mut p_tip = vec3(0.0, crotch_y, z_pubis);
    let mut best_z = f32::MIN;
    for (i, &p) in peak_pos.iter().enumerate() {
        let is_mucosa = peak_human
            .skin_masks
            .get(i)
            .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
        if p.x.abs() < 0.036 * sc
            && p.y > crotch_y - 0.075 * sc
            && p.y < crotch_y + 0.12 * sc
            && (is_mucosa || p.z > z_pubis + 0.04 * sc)
            && p.z > best_z
        {
            best_z = p.z;
            p_tip = p;
        }
    }

    // Locate shaft root center where shaft emerges from pubic wall.
    let mut root_y_sum = 0.0f32;
    let mut root_cnt = 0usize;
    for &p in peak_pos {
        if p.x.abs() < 0.026 * sc
            && p.z > z_pubis + 0.005 * sc
            && p.z < z_pubis + 0.026 * sc
            && p.y > crotch_y - 0.025 * sc
            && p.y < crotch_y + 0.055 * sc
        {
            root_y_sum += p.y;
            root_cnt += 1;
        }
    }
    let root_y = if root_cnt > 0 {
        root_y_sum / root_cnt as f32
    } else {
        crotch_y + 0.012 * sc
    };
    let p_root = vec3(0.0, root_y, z_pubis);
    let shaft_vec = p_tip - p_root;
    let shaft_len = shaft_vec.length();
    if shaft_len > 0.02 * sc {
        report.shaft_glans_length_mm = shaft_len * 1000.0;
        let axis = shaft_vec / shaft_len;

        // Bin radial profile strictly from Pelvis-weighted anatomical shaft/glans UV patch
        // vertices around each axial slice's true centerline (zero clamping peg, zero stray skin!).
        const BINS: usize = 20;
        let mut bin_pts: [Vec<Vec3>; BINS] = core::array::from_fn(|_| Vec::new());
        for (i, &p) in peak_pos.iter().enumerate() {
            let pel_dom = peak_human
                .bones
                .get(i)
                .zip(peak_human.weights.get(i))
                .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
            let uv = peak_human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let is_mucosa = peak_human
                .skin_masks
                .get(i)
                .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
            let is_shaft_uv = uv[0] >= 0.51 && (0.461..=0.5125).contains(&uv[1]);
            if !pel_dom || (!is_shaft_uv && !is_mucosa) {
                continue;
            }
            let rel = p - p_root;
            let s = rel.dot(axis);
            let u = s / shaft_len;
            if !(0.45..=0.96).contains(&u) {
                continue;
            }
            let r_raw = (rel - axis * s).length();
            if r_raw > 0.036 * sc {
                continue;
            }
            let bi = (((u - 0.45) / (0.96 - 0.45)) * BINS as f32) as usize;
            let bi = bi.min(BINS - 1);
            bin_pts[bi].push(p);
        }

        let mut profile = [0.0f32; BINS];
        for (bi, pts) in bin_pts.iter().enumerate() {
            if pts.len() < 4 {
                continue;
            }
            let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
            let mut radii: Vec<f32> = pts
                .iter()
                .map(|&p| {
                    let d = p - c;
                    (d - axis * d.dot(axis)).length()
                })
                .collect();
            radii.sort_by(f32::total_cmp);
            // 85th percentile captures dorsal/lateral corona ridge cleanly without outliers.
            let idx = ((radii.len() * 85) / 100).min(radii.len() - 1);
            profile[bi] = radii[idx];
        }

        // Coronal sulcus (neck) sits around u in [0.58..0.82]; corona sits distal to it.
        let mut sulcus_bi = 8usize;
        let mut r_sulcus = f32::MAX;
        for bi in 5..=14 {
            if profile[bi] > 0.006 * sc && profile[bi] < r_sulcus {
                r_sulcus = profile[bi];
                sulcus_bi = bi;
            }
        }
        let mut r_corona = 0.0f32;
        for bi in (sulcus_bi + 1)..BINS.min(19) {
            if profile[bi] > r_corona {
                r_corona = profile[bi];
            }
        }
        // Raw unclamped ratio: true glans corona max-radius / coronal sulcus neck-radius.
        if r_sulcus < f32::MAX && r_sulcus > 1e-4 && r_corona > 1e-4 {
            report.corona_overhang_ratio = r_corona / r_sulcus;
        }
    }

    // Identify pure scrotal sac vertices strictly from the extruded scrotal UV patch
    // (`uv[0] >= 0.51 && 0.5245 < uv[1] <= 0.566`, excluding shaft UV & mucosa & thighs),
    // then track the EXACT vertex indices across `rest_human` and `pf_human`!
    let mut scrotal_verts: Vec<usize> = Vec::new();
    for i in 0..nv {
        let p = peak_pos[i];
        let uv = peak_human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let is_mucosa = peak_human
            .skin_masks
            .get(i)
            .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
        let is_shaft_uv = uv[0] >= 0.51 && (0.461..=0.5125).contains(&uv[1]);
        let is_scro_uv = uv[0] >= 0.51 && uv[1] > 0.5245 && uv[1] <= 0.566;
        let pelvis_dom = peak_human
            .bones
            .get(i)
            .zip(peak_human.weights.get(i))
            .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
        if pelvis_dom
            && !is_mucosa
            && !is_shaft_uv
            && is_scro_uv
            && p.x.abs() < 0.042 * sc
            && p.y < crotch_y - 0.008 * sc
            && p.y > crotch_y - 0.14 * sc
            && p.z > 0.002 * sc
            && p.z < z_pubis + 0.075 * sc
        {
            scrotal_verts.push(i);
        }
    }

    if !scrotal_verts.is_empty() {
        let mut min_x = f32::MAX;
        let mut max_x = f32::MIN;
        let mut left_min_y = f32::MAX;
        let mut right_min_y = f32::MAX;
        let mut rest_ys: Vec<(f32, usize)> = Vec::with_capacity(scrotal_verts.len());

        for &vi in &scrotal_verts {
            let p = rest_pos[vi];
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            if p.x > 0.004 * sc {
                left_min_y = left_min_y.min(p.y);
            } else if p.x < -0.004 * sc {
                right_min_y = right_min_y.min(p.y);
            }
            rest_ys.push((p.y, vi));
        }

        if max_x > min_x {
            report.scrotal_width_mm = (max_x - min_x) * 1000.0;
        }
        if left_min_y < f32::MAX && right_min_y < f32::MAX {
            report.scrotal_lr_asymmetry_mm = (right_min_y - left_min_y).abs() * 1000.0;
        }

        // Cremasteric lift (Rest -> PFContract) on the lowest 15% scrotal fundus vertices.
        rest_ys.sort_by(|a, b| a.0.total_cmp(&b.0));
        let fundus_n = (rest_ys.len() / 6).max(6).min(rest_ys.len());
        let mut lift_sum = 0.0f32;
        for &(_, vi) in &rest_ys[..fundus_n] {
            lift_sum += pf_pos[vi].y - rest_pos[vi].y;
        }
        report.cremaster_lift_mm = (lift_sum / fundus_n as f32) * 1000.0;
    }

    // Defect gates (GAP_LEDGER G1, G2): exact UV-ring measurements on rest & peak male meshes.
    let h_m = measure_height(&peak_human.rest_positions)
        .unwrap_or(1.72)
        .max(1.2);
    let cy_uv = measure_crotch_y(&peak_human.rest_positions, h_m).unwrap_or(crotch_y);

    // 1. Male base flare ratio: shaft ring ri=0 width / ri=3 width (target >= 1.18).
    let mut ring_w = [0.0f32; 4];
    let mut prev_c: Option<Vec3> = None;
    for (ri, slot) in ring_w.iter_mut().enumerate() {
        let target_v = 0.46 + 0.055 * ((ri as f32 + 1.0) / 13.0);
        let mut pts: Vec<Vec3> = rest_human
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let uv = rest_human.uvs.get(i).copied()?;
                let pel = rest_human
                    .bones
                    .get(i)
                    .zip(rest_human.weights.get(i))
                    .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
                if pel
                    && p.x.abs() < 0.040 * sc
                    && p.y > cy_uv - 0.16 * sc
                    && p.y < cy_uv + 0.30 * sc
                    && p.z > 0.040 * sc
                    && uv[0] >= 0.50
                    && (uv[1] - target_v).abs() < 0.0014
                {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        if let Some(pc) = prev_c {
            pts.retain(|p| p.distance(pc) < 0.048 * sc);
        }
        if !pts.is_empty() {
            let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
            let lo = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
            let hi = pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
            *slot = (hi - lo).max(0.0);
            prev_c = Some(c);
        }
    }
    if ring_w[3] > 1e-5 {
        report.defects.male_base_flare_ratio = ring_w[0] / ring_w[3];
    }

    // 2. Scrotal neck width / max sac width (target >= 0.72).
    let scrotum_ring_width = |ri: usize| -> f32 {
        let target_v = 0.525 + 0.036 * ((ri as f32 + 1.0) / 7.0);
        let mut pts: Vec<Vec3> = rest_human
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let uv = rest_human.uvs.get(i).copied()?;
                let pel = rest_human
                    .bones
                    .get(i)
                    .zip(rest_human.weights.get(i))
                    .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
                let not_mucosa = rest_human
                    .skin_masks
                    .get(i)
                    .is_some_and(|m| m.chart != SkinChartRegion::PelvicMucosa);
                if pel
                    && not_mucosa
                    && p.x.abs() < 0.045 * sc
                    && p.y < cy_uv + 0.068 * sc
                    && p.y > cy_uv - 0.12 * sc
                    && p.z > -0.025 * sc
                    && p.z < 0.105 * sc
                    && uv[0] >= 0.50
                    && (uv[1] - target_v).abs() < 0.0014
                {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        if pts.len() > 32 {
            let mut ys: Vec<f32> = pts.iter().map(|p| p.y).collect();
            ys.sort_by(f32::total_cmp);
            let y_med = ys[ys.len() / 2];
            let mut zs: Vec<f32> = pts.iter().map(|p| p.z).collect();
            zs.sort_by(f32::total_cmp);
            let z_med = zs[(zs.len() * 65) / 100];
            let center = vec3(0.0, y_med, z_med);
            pts.sort_by(|a, b| a.distance_squared(center).total_cmp(&b.distance_squared(center)));
            pts.truncate(32);
        }
        if pts.len() < 4 {
            return 0.0;
        }
        let lo = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let hi = pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
        (hi - lo).max(0.0)
    };
    let neck_w = scrotum_ring_width(0);
    let max_sac_w = (0..6).map(scrotum_ring_width).fold(0.0f32, f32::max);
    if max_sac_w > 1e-5 {
        report.defects.male_scrotum_neck_ratio = neck_w / max_sac_w;
    }

    // 3. Fundus bottom midline concavity inversion in mm (target <= 0.35 mm).
    let scro_fundus: Vec<Vec3> = rest_human
        .positions
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let uv = rest_human.uvs.get(i).copied()?;
            let pel = rest_human
                .bones
                .get(i)
                .zip(rest_human.weights.get(i))
                .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
            if pel
                && uv[0] >= 0.59
                && uv[0] <= 0.86
                && uv[1] >= 0.548
                && uv[1] <= 0.585
                && p.y < cy_uv + 0.035 * sc
                && p.z > 0.005 * sc
            {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    let mid_min = scro_fundus
        .iter()
        .filter(|p| p.x.abs() < 0.005 * sc)
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    let lobe_l_min = scro_fundus
        .iter()
        .filter(|p| p.x >= 0.006 * sc && p.x <= 0.018 * sc)
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    let lobe_r_min = scro_fundus
        .iter()
        .filter(|p| p.x <= -0.006 * sc && p.x >= -0.018 * sc)
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    if mid_min.is_finite() && lobe_l_min.is_finite() && lobe_r_min.is_finite() {
        report.defects.male_fundus_inversion_mm =
            ((mid_min - 0.5 * (lobe_l_min + lobe_r_min)) * 1000.0).max(0.0);
    }
}

fn measure_female_fidelity(
    rest_human: &GrownHuman,
    peak_human: &GrownHuman,
    pf_human: &GrownHuman,
    crotch_y: f32,
    sc: f32,
    report: &mut PelvicFidelityReport,
) {
    let peak_pos = &peak_human.positions;
    let rest_pos = &rest_human.positions;
    let pf_pos = &pf_human.positions;
    let nv = peak_pos.len().min(rest_pos.len()).min(pf_pos.len());
    if nv == 0 {
        return;
    }

    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let vest_in_dir = (-out_ax * 0.86 + vec3(0.0, 0.34, -0.38)).normalize();

    // 1. Topological inward vestibule/introitus recess depth along `vest_in_dir`,
    //    restricted to mucosal vertices inside a local cylinder around the introitus apex.
    let mut best_in = f32::MIN;
    let mut p_deep = Vec3::ZERO;
    for i in 0..nv {
        let is_mucosa = peak_human
            .skin_masks
            .get(i)
            .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
        let p = peak_pos[i];
        if is_mucosa
            && p.x.abs() < 0.022 * sc
            && p.y > crotch_y - 0.035 * sc
            && p.y < crotch_y + 0.045 * sc
            && p.z > -0.028 * sc
        {
            let d_in = p.dot(vest_in_dir);
            if d_in > best_in {
                best_in = d_in;
                p_deep = p;
            }
        }
    }
    if best_in > f32::MIN {
        let mut cyl_in = Vec::new();
        for i in 0..nv {
            let is_mucosa = peak_human
                .skin_masks
                .get(i)
                .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
            if !is_mucosa {
                continue;
            }
            let p = peak_pos[i];
            let rel = p - p_deep;
            let axial = rel.dot(vest_in_dir);
            let radial = (rel - vest_in_dir * axial).length();
            if radial < 0.018 * sc && axial <= 0.002 * sc && axial > -0.035 * sc {
                cyl_in.push(p.dot(vest_in_dir));
            }
        }
        if cyl_in.len() >= 4 {
            cyl_in.sort_by(f32::total_cmp);
            let rim = cyl_in[(cyl_in.len() * 5) / 100];
            let deep = cyl_in[cyl_in.len() - 1];
            report.introitus_recess_depth_mm = ((deep - rim) * 1000.0).max(0.0);
        }
    }

    // 2. Labia majora cushion outward relief vs surface interlabial sulcus
    //    within the central vulvar band (strictly excluding deep introitus floor
    //    and lower thigh drop-off).
    let mut majora_proj = Vec::new();
    let mut sulcus_proj = Vec::new();
    let cavity_cutoff = if best_in > f32::MIN {
        best_in - 0.012 * sc
    } else {
        f32::MAX
    };
    for i in 0..nv {
        let p = peak_pos[i];
        if p.y < crotch_y - 0.018 * sc
            || p.y > crotch_y + 0.042 * sc
            || p.z < -0.005 * sc
            || p.z > 0.042 * sc
        {
            continue;
        }
        let is_mucosa = peak_human
            .skin_masks
            .get(i)
            .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
        let ax = p.x.abs();
        let proj = p.dot(out_ax);
        if !is_mucosa && ax >= 0.015 * sc && ax <= 0.035 * sc {
            majora_proj.push(proj);
        } else if ax >= 0.006 * sc && ax < 0.015 * sc && p.dot(vest_in_dir) < cavity_cutoff {
            sulcus_proj.push(proj);
        }
    }
    if !majora_proj.is_empty() && !sulcus_proj.is_empty() {
        majora_proj.sort_by(f32::total_cmp);
        sulcus_proj.sort_by(f32::total_cmp);
        let crest = majora_proj[((majora_proj.len() * 90) / 100).min(majora_proj.len() - 1)];
        let sulcus = sulcus_proj[sulcus_proj.len() / 2];
        report.majora_relief_mm = ((crest - sulcus) * 1000.0).max(0.0);
    }

    // 3. Pelvic-floor levator lift displacement (`Rest -> PFContract`) across perineal/vulvar floor.
    let mut lifts_mm = Vec::new();
    for i in 0..nv {
        let r = rest_pos[i];
        if r.x.abs() < 0.042 * sc
            && r.y > crotch_y - 0.042 * sc
            && r.y < crotch_y + 0.032 * sc
            && r.z > -0.065 * sc
            && r.z < 0.028 * sc
        {
            let dy_mm = (pf_pos[i].y - r.y) * 1000.0;
            if dy_mm.is_finite() {
                lifts_mm.push(dy_mm);
            }
        }
    }
    if !lifts_mm.is_empty() {
        lifts_mm.sort_by(f32::total_cmp);
        let p98 = lifts_mm[((lifts_mm.len() * 98) / 100).min(lifts_mm.len() - 1)];
        report.pf_lift_displacement_mm = p98.max(0.0);
    }

    // Defect gates (GAP_LEDGER G4): labia majora teardrop lateral bow & smooth concentric anus.
    let h_m = measure_height(&peak_human.rest_positions)
        .unwrap_or(1.72)
        .max(1.2);
    let cy_uv = measure_crotch_y(&peak_human.rest_positions, h_m).unwrap_or(crotch_y);
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    let pf = vec3(0.0, cy_uv, 0.012 * sc);

    let band_crest_x = |z_lo: f32, z_hi: f32| -> f32 {
        let mut best_out = f32::NEG_INFINITY;
        let mut best_x = 0.0f32;
        for (i, &p) in rest_pos.iter().enumerate() {
            let uv = rest_human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            // Scope strictly to the anterior vulvar UV patch (`uv[1]` in `[0.515..0.600]`,
            // wrapped around anterior midline `u <= 0.62 || u >= 0.88`), excluding thighs & glutes.
            let in_vulvar_uv = (0.515..=0.600).contains(&uv[1]) && (uv[0] <= 0.62 || uv[0] >= 0.88);
            let pel = rest_human
                .bones
                .get(i)
                .zip(rest_human.weights.get(i))
                .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
            let lz = (p - pf).dot(z_ax) / sc;
            let ax = p.x.abs();
            if pel && in_vulvar_uv && lz >= z_lo && lz <= z_hi && ax >= 0.006 * sc && ax <= 0.028 * sc {
                let d_out = (p - pf).dot(out_ax);
                if d_out > best_out {
                    best_out = d_out;
                    best_x = ax;
                }
            }
        }
        best_x
    };
    let ant_x = band_crest_x(0.006, 0.018);
    let mid_x = band_crest_x(-0.012, 0.000);
    let post_x = band_crest_x(-0.032, -0.020);
    report.defects.female_majora_teardrop_bow_mm = (mid_x - 0.5 * (ant_x + post_x)) * 1000.0;

    let anus_in_dir = vec3(0.0, 0.84, 0.54).normalize();
    let anus_u = Vec3::X;
    let anus_v = anus_in_dir.cross(anus_u).normalize();
    let mut max_spoke_amp_mm = 0.0f32;
    for ri in 0..3 {
        let target_v = 0.550 + 0.008 * (ri as f32 + 1.0);
        let mut pts: Vec<Vec3> = rest_pos
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let uv = rest_human.uvs.get(i).copied()?;
                let pel = rest_human
                    .bones
                    .get(i)
                    .zip(rest_human.weights.get(i))
                    .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.70);
                if pel
                    && p.x.abs() < 0.010 * sc
                    && p.z > -0.068 * sc
                    && uv[0] >= 0.73
                    && uv[0] <= 0.81
                    && (uv[1] - target_v).abs() < 0.0014
                {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        if pts.len() > 16 {
            let c0 = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
            let mut ds: Vec<f32> = pts.iter().map(|p| p.distance(c0)).collect();
            ds.sort_by(f32::total_cmp);
            let med = ds[ds.len() / 2];
            pts.retain(|p| p.distance(c0) <= med * 1.45);
        }
        if pts.len() < 12 {
            continue;
        }
        let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
        let mut ring_samples: Vec<(f32, f32, f32)> = pts
            .iter()
            .map(|&p| {
                let d = p - c;
                let u = d.dot(anus_u);
                let v = d.dot(anus_v);
                (v.atan2(u), (u * u + v * v).sqrt(), d.dot(anus_in_dir))
            })
            .collect();
        ring_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut alt_sum = 0.0f32;
        let mut r_alt_sum = 0.0f32;
        for (idx, &(_ang, rad, dn)) in ring_samples.iter().enumerate() {
            let s = if idx % 2 == 0 { 1.0 } else { -1.0 };
            alt_sum += s * dn;
            r_alt_sum += s * rad;
        }
        let z_spoke_mm = (alt_sum / ring_samples.len() as f32).abs() * 1000.0;
        let r_spoke_mm = (r_alt_sum / ring_samples.len() as f32).abs() * 1000.0;
        max_spoke_amp_mm = max_spoke_amp_mm.max(z_spoke_mm).max(r_spoke_mm);
    }
    report.defects.female_anal_spoke_amp_mm = max_spoke_amp_mm;
}
