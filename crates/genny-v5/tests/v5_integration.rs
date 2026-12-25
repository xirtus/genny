// SPDX-License-Identifier: GPL-3.0-only

use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, BaseCage, BuildOptions, GennyV5Basis, HumanBone, MatsynthSkinSpec,
    MatsynthSkinTextures, MotionKind, PelvicAnatomyParams, SkinChartRegion, SkinSwatch,
    measure_crotch_y, measure_height, pose_for_motion,
};

#[test]
fn base_cage_is_cc0_watertight_and_symmetric() {
    let cage = BaseCage::builtin();
    assert_eq!(cage.rest_positions.len(), 10_582);
    assert_eq!(cage.polys.len(), 10_590);
    let opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    };
    let grown = cage.build_human(
        &cage.rest_positions,
        1.0,
        [0.64, 0.45, 0.36],
        genny_v5::PelvicAnatomyKind::Neutral,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let stats = grown.topology_stats();
    assert!(stats.is_watertight(), "base cage must be watertight: {stats:?}");
    assert_eq!(stats.boundary_edges, 0);
    assert_eq!(stats.non_manifold_edges, 0);
}

#[test]
fn all_five_archetypes_build_watertight_with_and_without_pelvis() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    assert_eq!(basis.entries.len(), 5);
    assert_eq!(basis.nv, cage.rest_positions.len());

    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    for arch in Archetype::ALL {
        let neutral = basis.build_archetype(&cage, arch, false, &drive, &opts);
        let s_n = neutral.topology_stats();
        assert!(s_n.is_watertight(), "{arch:?} neutral not watertight: {s_n:?}");
        assert!(neutral.positions.iter().all(|p| p.is_finite()));
        assert!(neutral.normals.iter().all(|n| n.is_finite()));

        let anat = basis.build_archetype(&cage, arch, true, &drive, &opts);
        let s_a = anat.topology_stats();
        assert!(s_a.is_watertight(), "{arch:?} anatomy not watertight: {s_a:?}");
        assert!(anat.positions.iter().all(|p| p.is_finite()));
        assert!(anat.normals.iter().all(|n| n.is_finite()));
        assert!(s_a.vertices > s_n.vertices, "{arch:?} should refine pelvis locally");
    }
}

#[test]
fn blending_and_physiology_drive_and_animation_are_watertight() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions::default();

    let rest_drive = PelvicTissueDrive::default();
    let aroused = PelvicTissueDrive {
        engorgement: 0.85,
        perfusion: 0.75,
        moisture: 0.6,
        ..PelvicTissueDrive::default()
    };

    // Neutral mode ignores PelvicTissueDrive completely.
    let n0 = basis.build_blend(
        &cage,
        &[(Archetype::SlimAthleticFemale, 0.5), (Archetype::CurvyFemale, 0.5)],
        false,
        &rest_drive,
        &opts,
    );
    let n1 = basis.build_blend(
        &cage,
        &[(Archetype::SlimAthleticFemale, 0.5), (Archetype::CurvyFemale, 0.5)],
        false,
        &aroused,
        &opts,
    );
    assert!(n0.topology_stats().is_watertight());
    assert_eq!(n0.positions, n1.positions);

    // Native Female & Male modes respond smoothly to PelvicTissueDrive while staying watertight.
    let f0 = basis.build_archetype(&cage, Archetype::HourglassFemale, true, &rest_drive, &opts);
    let f1 = basis.build_archetype(&cage, Archetype::HourglassFemale, true, &aroused, &opts);
    assert!(f1.topology_stats().is_watertight());
    let f_max_d = f0
        .positions
        .iter()
        .zip(&f1.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(f_max_d > 0.001, "expected female pelvic response, got {f_max_d}");

    let m0 = basis.build_archetype(&cage, Archetype::MuscularMale, true, &rest_drive, &opts);
    let m1 = basis.build_archetype(&cage, Archetype::MuscularMale, true, &aroused, &opts);
    assert!(m1.topology_stats().is_watertight());
    let m_max_d = m0
        .positions
        .iter()
        .zip(&m1.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(m_max_d > 0.01, "expected male pelvic response, got {m_max_d}");

    // Animation preserves finite positions & normals across Idle, Walk, Run.
    for (kind, phase) in [
        (MotionKind::Idle, 0.25f32),
        (MotionKind::Walk, 0.25),
        (MotionKind::Run, 0.35),
    ] {
        let (pp, pn) = f1.posed(&pose_for_motion(kind, phase));
        assert_eq!(pp.len(), f1.positions.len());
        assert!(pp.iter().all(|p| p.is_finite()));
        assert!(pn.iter().all(|n| n.is_finite()));
    }
}

#[test]
fn both_male_archetypes_extrude_shaft_and_scrotum_and_respect_anatomy_params() {
    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let drive = PelvicTissueDrive::default();
    let no_refine_opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    };

    // Without Red-Green refinement, shaft (9 rings) + scrotum (4 rings) add the exact same
    // deterministic vertex/triangle delta on BOTH MuscularMale and LeanMale.
    let base_stats = basis
        .build_archetype(&cage, Archetype::MuscularMale, false, &drive, &no_refine_opts)
        .topology_stats();
    let musc_stats = basis
        .build_archetype(&cage, Archetype::MuscularMale, true, &drive, &no_refine_opts)
        .topology_stats();
    let lean_stats = basis
        .build_archetype(&cage, Archetype::LeanMale, true, &drive, &no_refine_opts)
        .topology_stats();

    assert!(musc_stats.is_watertight(), "MuscularMale not watertight: {musc_stats:?}");
    assert!(lean_stats.is_watertight(), "LeanMale not watertight: {lean_stats:?}");
    assert_eq!(
        musc_stats.vertices, lean_stats.vertices,
        "MuscularMale and LeanMale must extrude identical canonical shaft + scrotum topology"
    );
    assert_eq!(musc_stats.triangles, lean_stats.triangles);
    assert!(
        musc_stats.vertices > base_stats.vertices + 70,
        "expected both shaft (9 rings + cap) and scrotum (4 rings + cap) extrusion, got {} vs {}",
        musc_stats.vertices,
        base_stats.vertices
    );

    // Custom PelvicAnatomyParams scales produce measurable, watertight deltas over default 1.0.
    let scaled_no_refine_opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
        anatomy_params: PelvicAnatomyParams {
            length_scale: 1.25,
            girth_scale: 1.20,
            scrotum_scale: 1.20,
            hang_drop: 1.0,
            ..PelvicAnatomyParams::default()
        },
    };
    let m_def = basis.build_archetype(&cage, Archetype::LeanMale, true, &drive, &no_refine_opts);
    let m_big =
        basis.build_archetype(&cage, Archetype::LeanMale, true, &drive, &scaled_no_refine_opts);
    assert!(m_big.topology_stats().is_watertight());
    assert_eq!(m_def.positions.len(), m_big.positions.len());
    let max_delta = m_def
        .positions
        .iter()
        .zip(&m_big.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(
        max_delta > 0.015,
        "expected PelvicAnatomyParams scaling to shift anatomy by >15 mm, got {max_delta:.4} m"
    );

    // Foreskin option (0.0 exposed vs 1.0 intact) shifts vertices & mucosa tint while watertight.
    let intact_opts = BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
        anatomy_params: PelvicAnatomyParams {
            foreskin: 1.0,
            ..PelvicAnatomyParams::default()
        },
    };
    let m_cut = basis.build_archetype(&cage, Archetype::MuscularMale, true, &drive, &no_refine_opts);
    let m_intact = basis.build_archetype(&cage, Archetype::MuscularMale, true, &drive, &intact_opts);
    assert!(m_intact.topology_stats().is_watertight());
    let fs_max_pos = m_cut
        .positions
        .iter()
        .zip(&m_intact.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    let fs_max_col = m_cut
        .colors
        .iter()
        .zip(&m_intact.colors)
        .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
        .fold(0.0f32, f32::max);
    assert!(fs_max_pos > 0.004, "expected foreskin=1.0 geometry shift, got {fs_max_pos:.4} m");
    assert!(fs_max_col > 0.05, "expected foreskin=1.0 mucosa color change, got {fs_max_col:.4}");

    // Default subdivision + local refine with scaled params must remain watertight.
    let scaled_default_opts = BuildOptions {
        anatomy_params: scaled_no_refine_opts.anatomy_params,
        ..BuildOptions::default()
    };
    let m_big_subd =
        basis.build_archetype(&cage, Archetype::LeanMale, true, &drive, &scaled_default_opts);
    assert!(m_big_subd.topology_stats().is_watertight());

    // Conformed SlimAthleticFemale pelvis/crotch height sits near benchmark (~0.50*h, not ~0.46*h).
    let sf = basis.build_archetype(&cage, Archetype::SlimAthleticFemale, false, &drive, &no_refine_opts);
    let sf_h = measure_height(&sf.positions).expect("non-empty mesh");
    let sf_crotch = measure_crotch_y(&sf.positions, sf_h).expect("midline crotch vertices");
    assert!(
        sf_crotch / sf_h > 0.49,
        "expected SlimAthleticFemale crotch height > 0.49*h, got {:.4} ({sf_crotch:.4}/{sf_h:.4})",
        sf_crotch / sf_h
    );
}

#[test]
fn uvs_region_masks_obj_export_and_matsynth_textures_are_valid() {
    use std::collections::HashSet;

    let cage = BaseCage::builtin();
    let basis = GennyV5Basis::builtin();
    let drive = PelvicTissueDrive::default();
    let opts = BuildOptions::default();

    for arch in Archetype::ALL {
        let g = basis.build_archetype(&cage, arch, true, &drive, &opts);
        assert_eq!(g.uvs.len(), g.positions.len());
        assert_eq!(g.rest_positions.len(), g.positions.len());
        assert_eq!(g.skin_masks.len(), g.positions.len());
        assert!(
            g.uvs
                .iter()
                .all(|uv| uv[0].is_finite() && uv[1].is_finite() && (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1])),
            "{arch:?} has invalid UVs"
        );
        let living: HashSet<_> = g.living_skin_regions().into_iter().collect();
        assert!(
            living.len() >= 12,
            "{arch:?} expected broad 17-region foreplay-skin coverage, got {}",
            living.len()
        );
        let charts: HashSet<_> = g.skin_masks.iter().map(|m| m.chart).collect();
        assert!(charts.contains(&SkinChartRegion::Face));
        assert!(charts.contains(&SkinChartRegion::Body));
        assert!(charts.contains(&SkinChartRegion::PelvicMucosa));
    }

    let g0 = basis.build_archetype(&cage, Archetype::MuscularMale, true, &drive, &BuildOptions {
        subd_levels: 0,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    });
    let obj = g0.to_obj_with_uv(None);
    assert!(obj.contains("\nv "));
    assert!(obj.contains("\nvt "));
    assert!(obj.contains("\nvn "));
    assert!(obj.contains("\nf 1/1/1 ") || obj.lines().any(|l| l.starts_with("f ") && l.contains('/')));

    // Verify MatSynth PBR tile synthesis across Body, Face, and PelvicMucosa.
    let swatch = SkinSwatch::from_linear_rgb([0.64, 0.45, 0.35]);
    let body = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 64,
        physical_size_m: 0.08,
        region: SkinChartRegion::Body,
        seed: 1,
        swatch,
    });
    let face = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 64,
        physical_size_m: 0.055,
        region: SkinChartRegion::Face,
        seed: 2,
        swatch,
    });
    let mucosa = MatsynthSkinTextures::synthesize(MatsynthSkinSpec {
        size: 64,
        physical_size_m: 0.045,
        region: SkinChartRegion::PelvicMucosa,
        seed: 3,
        swatch,
    });
    for t in [&body, &face, &mucosa] {
        assert_eq!(t.albedo_rgb.len(), 64 * 64);
        assert!(t.normal_xyz.iter().all(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            l.is_finite() && (l - 1.0).abs() < 1e-3
        }));
        assert!(t.roughness.iter().all(|&r| r.is_finite() && (0.0..=1.0).contains(&r)));
        let (lo, hi) = t
            .height_m
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &h| (a.min(h), b.max(h)));
        assert!(hi - lo > 1e-5, "expected non-flat pore micro-relief for {:?}", t.region);
        assert!(t.manifest_json().contains("opengl_plus_y_up"));
    }
    let mean_r = |t: &MatsynthSkinTextures| t.roughness.iter().sum::<f32>() / t.roughness.len() as f32;
    assert!(
        mean_r(&mucosa) < mean_r(&face) && mean_r(&face) < mean_r(&body),
        "expected mucosa ({:.3}) < face ({:.3}) < body ({:.3}) roughness",
        mean_r(&mucosa),
        mean_r(&face),
        mean_r(&body)
    );
}

#[test]
fn kintsugi_crotch_height_and_warped_hip_pivots_are_never_clamped() {
    assert_eq!(measure_height(&[]), None);
    assert_eq!(measure_crotch_y(&[], 1.7), None);

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    assert_eq!(cage.rest_positions.len(), 10_582);
    assert_eq!(basis.entries.len(), 5);
    assert!(core::ptr::eq(cage, BaseCage::builtin_ref()));
    assert!(core::ptr::eq(basis, GennyV5Basis::builtin_ref()));

    let drive = PelvicTissueDrive::default();
    let sf = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &drive, &BuildOptions::default());

    let h = measure_height(&sf.positions).expect("non-empty mesh");
    let crotch_y = measure_crotch_y(&sf.positions, h).expect("midline crotch vertices");
    assert!(
        crotch_y > 0.490 * h,
        "expected SlimAthleticFemale crotch > 0.490*h, got {crotch_y:.4} / {h:.4} ({:.4}h)",
        crotch_y / h
    );

    let scale = basis.entries[Archetype::SlimAthleticFemale.index()].scale;
    let unwarped_pelvis_y = cage.scaled_heads(scale)[HumanBone::Pelvis as usize].y;
    let actual_pelvis_y = sf.rest_heads[HumanBone::Pelvis as usize].y;
    assert!(
        actual_pelvis_y > unwarped_pelvis_y + 0.03,
        "expected warped Pelvis pivot inside build_human: actual={actual_pelvis_y:.4} unwarped={unwarped_pelvis_y:.4}"
    );

    let refined_near_crotch = sf
        .positions
        .iter()
        .filter(|p| p.x.abs() < 0.07 && (p.y - crotch_y).abs() < 0.04)
        .count();
    assert!(
        refined_near_crotch > 500,
        "expected >500 refined pelvic vertices around real crotch {crotch_y:.4}, got {refined_near_crotch}"
    );
}

#[test]
fn pelvis_physiology_plugin_drives_watertight_female_and_male_across_extreme_poses() {
    use bevy_math::{Quat, vec3};
    use foreplay_physiology::{Activity, Physiology, Subject};
    use genny_pelvis::{PelvisPhysiologyPlugin, PelvisStimulus};
    use genny_v5::{HumanPose, StrainSample, SurfaceStrainSolver};

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let mut phys = Physiology::new(Subject::default());
    phys.advance(10.0 * 60.0, &Activity::rest());
    let mut plugin = PelvisPhysiologyPlugin::new();

    let rest_drive = phys
        .advance_with_plugins(30.0, &Activity::rest(), &mut [&mut plugin])
        .expect("rest drive");
    plugin.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.4,
        thermal_delta_c: 0.4,
    });
    let peak_drive = phys
        .advance_with_plugins(180.0, &Activity::rest(), &mut [&mut plugin])
        .expect("peak drive");
    assert_eq!(phys.blood.lost_l, 0.0);
    assert!(peak_drive.engorgement > 0.65);

    let mut abduct = HumanPose::default();
    abduct.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(0.72);
    abduct.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-0.72);

    let mut squat = HumanPose::default();
    squat.root_offset = vec3(0.0, -0.34, -0.06);
    squat.local_rot[HumanBone::Pelvis as usize] = Quat::from_rotation_x(0.24);
    squat.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_x(-1.35);
    squat.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_x(-1.35);
    squat.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(1.65);
    squat.local_rot[HumanBone::ShinR as usize] = Quat::from_rotation_x(1.65);

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let h_rest = basis.build_archetype(cage, arch, true, &rest_drive, &opts);
        let h_peak = basis.build_archetype(cage, arch, true, &peak_drive, &opts);
        assert!(h_rest.topology_stats().is_watertight());
        assert!(h_peak.topology_stats().is_watertight());

        let max_phys_disp = h_rest
            .positions
            .iter()
            .zip(&h_peak.positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        assert!(
            max_phys_disp > 0.001,
            "{arch:?}: expected measurable PelvisPhysiologyPlugin geometry response, got {max_phys_disp}"
        );

        let h_m = measure_height(&h_peak.rest_positions).unwrap_or(1.72);
        let roi: Vec<u32> = h_peak
            .rest_positions
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                (p.x.abs() < 0.14 && p.y > 0.36 * h_m && p.y < 0.58 * h_m).then_some(i as u32)
            })
            .collect();
        let solver = SurfaceStrainSolver::build(&h_peak.rest_positions, &h_peak.indices, &roi);
        let mut samples = vec![StrainSample::default(); solver.roi_vertex_count()];

        for pose in [
            pose_for_motion(MotionKind::Walk, 0.25),
            pose_for_motion(MotionKind::Run, 0.35),
            abduct.clone(),
            squat.clone(),
        ] {
            let (pp, pn) = h_peak.posed(&pose);
            assert!(pp.iter().all(|p| p.is_finite()));
            assert!(pn.iter().all(|n| n.is_finite()));
            solver.solve_into(&pp, &mut samples);
            assert!(
                samples
                    .iter()
                    .all(|s| s.lambda_min.is_finite() && s.lambda_max.is_finite() && s.lambda_max > 0.0)
            );
        }
    }
}

#[test]
fn pelvis_rigging_zero_inverted_tris_and_fast_zero_alloc_pose_into() {
    use genny_v5::pelvis_qa::{evaluate_pelvis_qa, standard_pelvis_stress_poses};
    use std::hint::black_box;
    use std::time::Instant;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    let poses = standard_pelvis_stress_poses();

    // Verify Female has ZERO inverted triangles & ZERO self-intersections across ALL 6 extreme poses!
    let female = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &drive, &opts);
    for (name, pose) in &poses {
        let qa = evaluate_pelvis_qa(&female, Some(pose));
        eprintln!(
            "[QA-S2] Female {name:<13}: inv={:<3} self_ix={:<3} max_dih={:<5.1} stretch=[{:.3}..{:.3}]",
            qa.inverted_triangles, qa.self_intersections, qa.max_dihedral_deg, qa.min_stretch, qa.max_stretch
        );
        assert_eq!(
            qa.inverted_triangles, 0,
            "Female {name}: expected 0 inverted tris, got {}",
            qa.inverted_triangles
        );
        assert_eq!(
            qa.self_intersections, 0,
            "Female {name}: expected 0 self-intersections, got {}",
            qa.self_intersections
        );
        if *name == "Idle" {
            assert!(
                (qa.min_stretch - 1.0).abs() < 1e-3 && (qa.max_stretch - 1.0).abs() < 1e-3,
                "Female Idle must have zero arm-swing pelvis stretch, got [{:.4}..{:.4}]",
                qa.min_stretch,
                qa.max_stretch
            );
        }
    }

    // Verify Male has ZERO inverted triangles & ZERO self-intersections across ALL 6 extreme poses!
    let male = basis.build_archetype(cage, Archetype::MuscularMale, true, &drive, &opts);
    for (name, pose) in &poses {
        let qa = evaluate_pelvis_qa(&male, Some(pose));
        eprintln!(
            "[QA-S2] Male   {name:<13}: inv={:<3} self_ix={:<3} max_dih={:<5.1} stretch=[{:.3}..{:.3}]",
            qa.inverted_triangles, qa.self_intersections, qa.max_dihedral_deg, qa.min_stretch, qa.max_stretch
        );
        assert_eq!(
            qa.inverted_triangles, 0,
            "Male {name}: expected 0 inverted tris, got {}",
            qa.inverted_triangles
        );
        assert_eq!(
            qa.self_intersections, 0,
            "Male {name}: expected 0 self-intersections, got {}",
            qa.self_intersections
        );
        if *name == "Idle" {
            assert!(
                (qa.min_stretch - 1.0).abs() < 1e-3 && (qa.max_stretch - 1.0).abs() < 1e-3,
                "Male Idle must have zero arm-swing pelvis stretch, got [{:.4}..{:.4}]",
                qa.min_stretch,
                qa.max_stretch
            );
        }
    }

    // Zero-alloc `pose_into` micro-benchmark (warmup + 40 iters, black_box).
    let mut out_pos = Vec::with_capacity(female.positions.len());
    let mut out_nrm = Vec::with_capacity(female.normals.len());
    let squat = &poses[3].1;
    for _ in 0..5 {
        female.pose_into(black_box(squat), &mut out_pos, &mut out_nrm);
    }
    let cap_pos = out_pos.capacity();
    let cap_nrm = out_nrm.capacity();
    let mut times_ms = Vec::with_capacity(40);
    for _ in 0..40 {
        let t0 = Instant::now();
        female.pose_into(black_box(squat), &mut out_pos, &mut out_nrm);
        black_box(&out_pos);
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    assert_eq!(out_pos.capacity(), cap_pos, "pose_into must not reallocate out_pos");
    assert_eq!(out_nrm.capacity(), cap_nrm, "pose_into must not reallocate out_nrm");
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let min_ms = times_ms[0];
    let p50_ms = times_ms[times_ms.len() / 2];
    let p99_ms = times_ms[(times_ms.len() * 99) / 100];
    eprintln!(
        "[BENCH-S2] GrownHuman::pose_into ({}v, DQS+PSD, 0 alloc): min={min_ms:.3} ms | p50={p50_ms:.3} ms | p99={p99_ms:.3} ms",
        female.positions.len()
    );
}

#[test]
fn build_archetype_is_bit_exact_deterministic_and_crate_root_exports_pelvic_live() {
    // Verify P1-1 crate-root re-exports compile cleanly.
    let _bus = genny_v5::PelvicBusTargets::default();
    let _: fn(
        &BaseCage,
        &GennyV5Basis,
        Archetype,
        &BuildOptions,
    ) -> (genny_v5::GrownHuman, genny_v5::PelvicLiveDriver) =
        genny_v5::PelvicLiveDriver::for_archetype;
    let _: fn(
        &BaseCage,
        &GennyV5Basis,
        Archetype,
        &BuildOptions,
    ) -> (genny_v5::GrownHuman, genny_v5::LivingPelvisRig) =
        genny_v5::LivingPelvisRig::for_archetype;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();

    // Verify P1-2: Red-Green refined builds are 100% bit-exact deterministic across invocations.
    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let a = basis.build_archetype(cage, arch, true, &drive, &opts);
        let b = basis.build_archetype(cage, arch, true, &drive, &opts);
        assert_eq!(
            a.positions.len(),
            b.positions.len(),
            "{arch:?}: vertex count mismatch across repeated builds"
        );
        assert_eq!(
            a.indices, b.indices,
            "{arch:?}: triangle indices diverged across repeated builds"
        );
        assert_eq!(
            a.positions, b.positions,
            "{arch:?}: vertex positions diverged across repeated builds"
        );
    }
}

#[test]
fn pelvis_fidelity_crease_ao_hip_muscles_and_zero_inversions_across_all_poses() {
    use foreplay_physiology::{Activity, Physiology, Subject};
    use genny_pelvis::{PelvisPhysiologyPlugin, PelvisStimulus};
    use genny_v5::hip_muscles::HipPelvisMuscleRig;
    use genny_v5::pelvis_qa::{
        evaluate_pelvis_fidelity, evaluate_pelvis_qa_with_muscles, standard_pelvis_stress_poses,
    };
    use genny_v5::PelvicAnatomyKind;

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let mut phys = Physiology::new(Subject::default());
    phys.advance(10.0 * 60.0, &Activity::rest());
    let mut plugin = PelvisPhysiologyPlugin::new();
    let d_rest = phys
        .advance_with_plugins(30.0, &Activity::rest(), &mut [&mut plugin])
        .expect("rest drive");
    plugin.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.15,
        thermal_delta_c: 0.4,
    });
    let d_peak = phys
        .advance_with_plugins(180.0, &Activity::rest(), &mut [&mut plugin])
        .expect("peak drive");
    plugin.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 1.0,
        thermal_delta_c: 0.4,
    });
    let d_pf = phys
        .advance_with_plugins(12.0, &Activity::rest(), &mut [&mut plugin])
        .expect("pf drive");

    let poses = standard_pelvis_stress_poses();

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let kind = arch.default_pelvic_kind();
        let h_rest = basis.build_archetype(cage, arch, true, &d_rest, &opts);
        let h_peak = basis.build_archetype(cage, arch, true, &d_peak, &opts);
        let h_pf = basis.build_archetype(cage, arch, true, &d_pf, &opts);

        let fid = evaluate_pelvis_fidelity(kind, &h_rest, &h_peak, &h_pf);
        eprintln!(
            "[M5-FIDELITY] {arch:?}: ao={:.3} glut={:.2}mm rf={:.2}mm ing={:.2}mm add={:.2}mm p50={:.2}us",
            fid.crease_ao_contrast,
            fid.gluteus_maximus_bulge_mm,
            fid.rectus_femoris_bulge_mm,
            fid.inguinal_furrow_mm,
            fid.adductor_cord_mm,
            fid.hip_muscle_p50_us,
        );
        assert!(
            fid.crease_ao_contrast >= 0.25,
            "{arch:?}: expected crease_ao_contrast >= 0.25, got {:.4}",
            fid.crease_ao_contrast
        );
        assert!(
            fid.gluteus_maximus_bulge_mm >= 3.0,
            "{arch:?}: expected gluteus_maximus_bulge_mm >= 3.0, got {:.2}",
            fid.gluteus_maximus_bulge_mm
        );
        assert!(
            fid.rectus_femoris_bulge_mm >= 2.5,
            "{arch:?}: expected rectus_femoris_bulge_mm >= 2.5, got {:.2}",
            fid.rectus_femoris_bulge_mm
        );
        assert!(
            fid.inguinal_furrow_mm >= 2.0,
            "{arch:?}: expected inguinal_furrow_mm >= 2.0, got {:.2}",
            fid.inguinal_furrow_mm
        );
        assert!(
            fid.adductor_cord_mm >= 2.0,
            "{arch:?}: expected adductor_cord_mm >= 2.0, got {:.2}",
            fid.adductor_cord_mm
        );
        assert!(
            fid.passes_strict_fidelity_gate(),
            "{arch:?}: expected strict fidelity gate pass, got {fid:?}"
        );
        assert!(
            fid.hip_muscle_p50_us > 0.0 && fid.hip_muscle_p50_us < 1000.0,
            "{arch:?}: expected sub-ms hip_muscle_p50_us, got {:.2}us",
            fid.hip_muscle_p50_us
        );

        match kind {
            PelvicAnatomyKind::Male => {
                eprintln!(
                    "[M5-MALE] shaft={:.1}mm corona={:.2}x scrotum_w={:.1}mm lr_asym={:.1}mm cremaster={:.1}mm",
                    fid.shaft_glans_length_mm,
                    fid.corona_overhang_ratio,
                    fid.scrotal_width_mm,
                    fid.scrotal_lr_asymmetry_mm,
                    fid.cremaster_lift_mm,
                );
                assert!(fid.shaft_glans_length_mm > 65.0, "male shaft length too short: {:.1}", fid.shaft_glans_length_mm);
                assert!(fid.corona_overhang_ratio > 1.0, "male corona must overhang sulcus: {:.3}", fid.corona_overhang_ratio);
                assert!(fid.scrotal_width_mm > 25.0, "male scrotal width too small: {:.1}", fid.scrotal_width_mm);
                assert!(fid.scrotal_lr_asymmetry_mm > 0.5, "male scrotal L/R asymmetry missing: {:.2}", fid.scrotal_lr_asymmetry_mm);
                assert!(fid.cremaster_lift_mm > 1.0, "male cremaster lift missing: {:.2}", fid.cremaster_lift_mm);
            }
            PelvicAnatomyKind::Female => {
                eprintln!(
                    "[M5-FEMALE] majora={:.1}mm introitus={:.1}mm pf_lift={:.1}mm abd_spread={:.3}",
                    fid.majora_relief_mm,
                    fid.introitus_recess_depth_mm,
                    fid.pf_lift_displacement_mm,
                    fid.thigh_abduction_labial_spread,
                );
                assert!(fid.majora_relief_mm > 1.0, "female majora relief too low: {:.2}", fid.majora_relief_mm);
                assert!(fid.introitus_recess_depth_mm > 10.0, "female introitus depth too shallow: {:.2}", fid.introitus_recess_depth_mm);
                assert!(fid.pf_lift_displacement_mm > 1.0, "female pf lift missing: {:.2}", fid.pf_lift_displacement_mm);
                assert!(fid.thigh_abduction_labial_spread > 0.10, "female abduction labial spread missing: {:.3}", fid.thigh_abduction_labial_spread);
            }
            PelvicAnatomyKind::Neutral => unreachable!(),
        }

        // Verify zero inverted triangles & zero self-intersections across all 6 stress poses
        // WITH HipPelvisMuscleRig active!
        let muscles = HipPelvisMuscleRig::build(&h_rest, 1.0);
        for (pname, pose) in &poses {
            let pf_tone = if *pname == "Idle" {
                0.85
            } else if *pname == "DeepSquat" || *pname == "HighLegLift" {
                0.35
            } else {
                0.20
            };
            let (qa, _) = evaluate_pelvis_qa_with_muscles(&h_peak, Some(pose), Some(&muscles), pf_tone);
            assert_eq!(qa.boundary_edges, 0, "{arch:?} {pname}: boundary_edges != 0");
            assert_eq!(qa.non_manifold_edges, 0, "{arch:?} {pname}: non_manifold_edges != 0");
            assert_eq!(
                qa.inverted_triangles, 0,
                "{arch:?} {pname} (with HipPelvisMuscleRig): expected 0 inverted tris, got {}",
                qa.inverted_triangles
            );
            assert_eq!(
                qa.self_intersections, 0,
                "{arch:?} {pname} (with HipPelvisMuscleRig): expected 0 self-intersections, got {}",
                qa.self_intersections
            );
            assert!(
                qa.max_dihedral_deg <= 78.0,
                "{arch:?} {pname} (with HipPelvisMuscleRig): expected max_dih <= 78.0, got {:.2}",
                qa.max_dihedral_deg
            );
        }
    }
}
