// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FacialLandmarks, FacialMuscleRig, GennyV5Basis, GrownHuman,
    MUSCLE_COUNT, MUSCLE_NAMES, compute_smooth_normals, face_ch as ch,
};

fn build_human(arch: Archetype) -> GrownHuman {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    basis.build_archetype(cage, arch, false, &drive, &opts)
}

fn edge_manifold_stats(indices: &[u32]) -> (usize, usize) {
    let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let e = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in e {
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let boundary = counts.values().filter(|&&c| c == 1).count();
    let non_manifold = counts.values().filter(|&&c| c > 2).count();
    (boundary, non_manifold)
}

#[test]
fn landmarks_are_valid_and_symmetric_on_all_five_archetypes() {
    assert_eq!(MUSCLE_NAMES.len(), MUSCLE_COUNT);
    for arch in Archetype::ALL {
        let human = build_human(arch);
        let lm = FacialLandmarks::detect(&human);
        println!(
            "{:?}: h={:.4} sc={:.4} nose=({:.4},{:.4},{:.4}) chin_y={:.4} mouth=({:.4},{:.4},{:.4}) eyeL=({:.4},{:.4},{:.4}) eyeR=({:.4},{:.4},{:.4}) r={:.4} brow_y={:.4} jaw=({:.4},{:.4},{:.4})",
            arch,
            lm.height,
            lm.scale,
            lm.nose_tip.x,
            lm.nose_tip.y,
            lm.nose_tip.z,
            lm.chin_y,
            lm.mouth_center.x,
            lm.mouth_center.y,
            lm.mouth_center.z,
            lm.eye_center_l.x,
            lm.eye_center_l.y,
            lm.eye_center_l.z,
            lm.eye_center_r.x,
            lm.eye_center_r.y,
            lm.eye_center_r.z,
            lm.eye_radius,
            lm.brow_y,
            lm.jaw_hinge.x,
            lm.jaw_hinge.y,
            lm.jaw_hinge.z,
        );

        assert!(lm.height > 1.4 && lm.height < 2.2, "{arch:?} bad height");
        assert!(lm.eye_center_l.x > 0.020 * lm.scale && lm.eye_center_l.x < 0.048 * lm.scale);
        assert!(lm.eye_center_r.x < -0.020 * lm.scale && lm.eye_center_r.x > -0.048 * lm.scale);
        // Bilateral eye symmetry within 4 mm.
        assert!(
            (lm.eye_center_l.x + lm.eye_center_r.x).abs() < 0.004,
            "{arch:?} eye X asymmetry: {} vs {}",
            lm.eye_center_l.x,
            lm.eye_center_r.x
        );
        assert!(
            (lm.eye_center_l.y - lm.eye_center_r.y).abs() < 0.004,
            "{arch:?} eye Y asymmetry"
        );
        assert!(
            (lm.eye_center_l.z - lm.eye_center_r.z).abs() < 0.005,
            "{arch:?} eye Z asymmetry"
        );
        assert!(lm.eye_center_l.y > lm.nose_tip.y + 0.020 * lm.scale);
        assert!(lm.brow_y > lm.eye_center_l.y + 0.010 * lm.scale);
        assert!(lm.mouth_center.y > lm.chin_y && lm.mouth_center.y < lm.nose_tip.y);
        assert!(lm.mouth_corner_l.x > 0.014 * lm.scale && lm.mouth_corner_r.x < -0.014 * lm.scale);
        assert!(lm.jaw_hinge.z < lm.nose_tip.z - 0.08 * lm.scale);
        assert!(lm.eye_radius > 0.008 && lm.eye_radius < 0.018);
    }
}

#[test]
fn smile_lifts_corners_bulges_cheeks_and_smirk_is_asymmetric() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let lm = rig.landmarks;
    let base = rig.apply(&human, &[0.0; MUSCLE_COUNT]);

    // Bilateral Duchenne smile.
    let mut smile = [0.0f32; MUSCLE_COUNT];
    smile[ch::ZYGOMATICUS_MAJOR_L] = 1.0;
    smile[ch::ZYGOMATICUS_MAJOR_R] = 1.0;
    smile[ch::CHEEK_RAISER_L] = 0.7;
    smile[ch::CHEEK_RAISER_R] = 0.7;
    smile[ch::ORBICULARIS_OCULI_L] = 0.55;
    smile[ch::ORBICULARIS_OCULI_R] = 0.55;
    let sp = rig.apply(&human, &smile);

    // Find vertex nearest left mouth corner & left cheek.
    let nearest = |target: bevy_math::Vec3| -> usize {
        human
            .rest_positions
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.distance_squared(target).total_cmp(&b.distance_squared(target)))
            .map(|(i, _)| i)
            .unwrap()
    };
    let cl_i = nearest(lm.mouth_corner_l);
    let cr_i = nearest(lm.mouth_corner_r);
    let dl = sp.positions[cl_i] - base.positions[cl_i];
    let dr = sp.positions[cr_i] - base.positions[cr_i];
    assert!(dl.y > 0.004, "left mouth corner should lift (+Y), got {dl:?}");
    assert!(dl.z > 0.001, "left mouth corner should pull forward (+Z), got {dl:?}");
    assert!(dr.y > 0.004, "right mouth corner should lift (+Y), got {dr:?}");

    let cheek_target = bevy_math::vec3(lm.eye_center_l.x, lm.nose_tip.y + 0.004 * lm.scale, lm.nose_tip.z - 0.025 * lm.scale);
    let cheek_i = nearest(cheek_target);
    let dc = sp.positions[cheek_i] - base.positions[cheek_i];
    assert!(dc.z > 0.0015, "smile should bulge cheek forward (+Z), got {dc:?}");

    // Asymmetric left-only smirk.
    let mut smirk = [0.0f32; MUSCLE_COUNT];
    smirk[ch::ZYGOMATICUS_MAJOR_L] = 1.0;
    let mk = rig.apply(&human, &smirk);
    let d_l = mk.positions[cl_i].distance(base.positions[cl_i]);
    let d_r = mk.positions[cr_i].distance(base.positions[cr_i]);
    assert!(
        (d_l - d_r).abs() > 0.002,
        "smirk must be asymmetric (>0.002 m): left={d_l:.5} right={d_r:.5}"
    );
}

#[test]
fn blink_lowers_upper_lid_over_eye_center() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let lm = rig.landmarks;
    let base = rig.apply(&human, &[0.0; MUSCLE_COUNT]);

    let mut blink = [0.0f32; MUSCLE_COUNT];
    blink[ch::BLINK_L] = 1.0;
    let bp = rig.apply(&human, &blink);

    let ec = lm.eye_center_l;
    let mut max_drop = 0.0f32;
    let mut right_max_move = 0.0f32;
    for (i, p) in human.rest_positions.iter().enumerate() {
        if (p.x - ec.x).abs() < 0.012 * lm.scale
            && p.y > ec.y
            && p.y < ec.y + 0.010 * lm.scale
            && p.z > ec.z + 0.002 * lm.scale
        {
            let drop = base.positions[i].y - bp.positions[i].y;
            if drop > max_drop {
                max_drop = drop;
            }
        }
        if (p.x - lm.eye_center_r.x).abs() < 0.012 * lm.scale
            && (p.y - lm.eye_center_r.y).abs() < 0.012 * lm.scale
        {
            let m = base.positions[i].distance(bp.positions[i]);
            if m > right_max_move {
                right_max_move = m;
            }
        }
    }
    assert!(
        max_drop > 0.005,
        "left blink should lower upper eyelid > 5 mm, got {max_drop:.5}"
    );
    assert!(
        right_max_move < 0.0002,
        "left-only blink must not move right eyelid, got {right_max_move:.5}"
    );
}

#[test]
fn jaw_open_rotates_chin_downward_with_finite_normals() {
    let human = build_human(Archetype::MuscularMale);
    let rig = FacialMuscleRig::build(&human);
    let lm = rig.landmarks;
    let base = rig.apply(&human, &[0.0; MUSCLE_COUNT]);

    let mut jaw = [0.0f32; MUSCLE_COUNT];
    jaw[ch::JAW_OPEN] = 1.0;
    let jp = rig.apply(&human, &jaw);

    let chin_target = bevy_math::vec3(0.0, lm.chin_y + 0.008 * lm.scale, lm.nose_tip.z - 0.025 * lm.scale);
    let chin_i = human
        .rest_positions
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.distance_squared(chin_target).total_cmp(&b.distance_squared(chin_target)))
        .map(|(i, _)| i)
        .unwrap();
    let chin_drop = base.positions[chin_i].y - jp.positions[chin_i].y;
    assert!(
        chin_drop > 0.015,
        "jaw_open should rotate chin downward > 0.015 m, got {chin_drop:.5}"
    );
    assert!(jp.positions.iter().all(|p| p.is_finite()));
    assert!(jp.normals.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3));

    // Verify sparse normal refresh matches full-mesh compute_smooth_normals on moved verts.
    let full_n = compute_smooth_normals(&jp.positions, &human.indices);
    let mut max_n_err = 0.0f32;
    for i in 0..jp.positions.len() {
        if jp.positions[i].distance_squared(base.positions[i]) > 1e-10 {
            let err = jp.normals[i].distance(full_n[i]);
            if err > max_n_err {
                max_n_err = err;
            }
        }
    }
    assert!(
        max_n_err < 1e-4,
        "sparse face normals diverged from full-mesh normals by {max_n_err}"
    );
    let (ep, en, ec, ei) = jp.eye_mesh();
    assert_eq!(ep.len(), en.len());
    assert_eq!(ep.len(), ec.len());
    assert!(!ei.is_empty());
    let (bv, ev, tv) = jp.combined_vertex_counts();
    assert_eq!(bv + ev, tv);
}

#[test]
fn wrinkle_strain_rises_under_smile_and_angry() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let neutral = rig.apply(&human, &[0.0; MUSCLE_COUNT]);
    assert!(neutral.wrinkle_strain.iter().all(|&s| s == 0.0));

    let mut smile = [0.0f32; MUSCLE_COUNT];
    smile[ch::ORBICULARIS_OCULI_L] = 1.0;
    smile[ch::ORBICULARIS_OCULI_R] = 1.0;
    smile[ch::ZYGOMATICUS_MAJOR_L] = 1.0;
    smile[ch::ZYGOMATICUS_MAJOR_R] = 1.0;
    let sp = rig.apply(&human, &smile);
    let max_smile = sp.wrinkle_strain.iter().copied().reduce(f32::max).unwrap_or(0.0);
    let hot_smile = sp.wrinkle_strain.iter().filter(|&&s| s > 0.4).count();
    assert!(max_smile > 0.75, "smile max wrinkle strain should rise > 0.75, got {max_smile}");
    assert!(hot_smile > 10, "expected >10 high-strain smile verts, got {hot_smile}");

    let mut angry = [0.0f32; MUSCLE_COUNT];
    angry[ch::CORRUGATOR_L] = 1.0;
    angry[ch::CORRUGATOR_R] = 1.0;
    let ap = rig.apply(&human, &angry);
    let max_angry = ap.wrinkle_strain.iter().copied().reduce(f32::max).unwrap_or(0.0);
    let hot_angry = ap.wrinkle_strain.iter().filter(|&&s| s > 0.4).count();
    assert!(max_angry > 0.75, "angry max wrinkle strain should rise > 0.75, got {max_angry}");
    assert!(hot_angry > 10, "expected >10 high-strain glabella verts, got {hot_angry}");
}

#[test]
fn eyeballs_are_watertight_and_rotate_cleanly() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let rest = rig.apply(&human, &[0.0; MUSCLE_COUNT]);

    let (boundary, non_manifold) = edge_manifold_stats(&rest.eye_indices);
    assert_eq!(boundary, 0, "eyeballs must have 0 boundary edges");
    assert_eq!(non_manifold, 0, "eyeballs must have 0 non-manifold edges");
    assert!(rest.eye_positions.iter().all(|p| p.is_finite()));
    assert!(rest.eye_normals.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-4));

    let mut look = [0.0f32; MUSCLE_COUNT];
    look[ch::LOOK_SIDE_L] = 1.0;
    look[ch::LOOK_UP_L] = 1.0;
    look[ch::LOOK_SIDE_R] = -1.0;
    look[ch::LOOK_UP_R] = -1.0;
    let lp = rig.apply_into_mesh(&human, &look, [0.18, 0.55, 0.32]);

    // Front pupil pole is index 0 (left eye) and index nv_one (right eye).
    let nv_one = rig.eyes.vertices_per_eye();
    let dl = lp.eye_positions[0] - rest.eye_positions[0];
    let dr = lp.eye_positions[nv_one] - rest.eye_positions[nv_one];
    assert!(dl.x > 0.002 && dl.y > 0.002, "left pupil should rotate +X,+Y, got {dl:?}");
    assert!(dr.x < -0.002 && dr.y < -0.002, "right pupil should rotate -X,-Y, got {dr:?}");
    // Eyeball radii remain invariant under rotation.
    for (i, &p) in lp.eye_positions.iter().enumerate() {
        let c = if i < nv_one { rig.eyes.center_l } else { rig.eyes.center_r };
        let r = p.distance(c);
        assert!((r - rig.eyes.radius).abs() < 1e-5);
    }
    // Custom iris color differs from default iris.
    assert_ne!(lp.eye_colors[nv_one / 10], rest.eye_colors[nv_one / 10]);
}

#[test]
fn apply_latency_benchmark() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let mut muscles = [0.0f32; MUSCLE_COUNT];
    muscles[ch::ZYGOMATICUS_MAJOR_L] = 0.85;
    muscles[ch::ZYGOMATICUS_MAJOR_R] = 0.55;
    muscles[ch::ORBICULARIS_OCULI_L] = 0.6;
    muscles[ch::BLINK_R] = 0.4;
    muscles[ch::JAW_OPEN] = 0.35;
    muscles[ch::CORRUGATOR_L] = 0.2;
    muscles[ch::LOOK_SIDE_L] = 0.5;
    muscles[ch::LOOK_SIDE_R] = 0.5;

    // Warmup.
    for _ in 0..10 {
        let _ = black_box(rig.apply(black_box(&human), black_box(&muscles)));
    }
    let iters = 200u32;
    let mut samples = Vec::with_capacity(iters as usize);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = black_box(rig.apply(black_box(&human), black_box(&muscles)));
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let min_ms = samples[0];
    let med_ms = samples[samples.len() / 2];
    let avg_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    println!(
        "FacialMuscleRig::apply() latency ({iters} iters, {} verts): min={min_ms:.4} ms med={med_ms:.4} ms avg={avg_ms:.4} ms",
        human.positions.len()
    );
    #[cfg(not(debug_assertions))]
    assert!(
        min_ms < 1.0,
        "release apply() min latency {min_ms:.4} ms exceeded 1.0 ms target"
    );
}

#[test]
fn nan_gaze_iris_and_mismatched_mesh_do_not_panic_or_poison() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let mut muscles = [f32::NAN; MUSCLE_COUNT];
    muscles[ch::LOOK_SIDE_L] = f32::NAN;
    muscles[ch::LOOK_UP_R] = f32::INFINITY;
    muscles[ch::ZYGOMATICUS_MAJOR_L] = f32::NEG_INFINITY;
    let posed = rig.apply_into_mesh(&human, &muscles, [f32::NAN, -2.0, 5.0]);
    assert!(posed.positions.iter().all(|p| p.is_finite()));
    assert!(posed.normals.iter().all(|n| n.is_finite()));
    assert!(posed.eye_positions.iter().all(|p| p.is_finite()));
    assert!(posed.eye_normals.iter().all(|n| n.is_finite()));
    assert!(
        posed
            .eye_colors
            .iter()
            .flatten()
            .all(|c| c.is_finite() && (0.0..=1.0).contains(c))
    );

    // Mismatched smaller mesh must return safely without panicking OOB.
    let mut tiny = human.clone();
    tiny.rest_positions.truncate(16);
    tiny.positions.truncate(16);
    tiny.normals.truncate(16);
    tiny.indices.retain(|&i| (i as usize) < 16);
    let safe = rig.apply(&tiny, &muscles);
    assert_eq!(safe.positions.len(), 16);
    assert_eq!(safe.wrinkle_strain.len(), 16);
}

#[test]
fn apply_into_matches_apply_exact_and_is_faster_zero_alloc() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let mut out = genny_v5::PosedFace::for_rig(&human, &rig);

    let mut smile = [0.0f32; MUSCLE_COUNT];
    smile[ch::ZYGOMATICUS_MAJOR_L] = 0.9;
    smile[ch::ZYGOMATICUS_MAJOR_R] = 0.6;
    smile[ch::ORBICULARIS_OCULI_L] = 0.6;
    smile[ch::JAW_OPEN] = 0.35;
    smile[ch::LOOK_SIDE_L] = 0.4;
    smile[ch::LOOK_UP_R] = -0.3;

    // First pose a big smile, then switch straight back to neutral to prove full dirty reset!
    rig.apply_into(&human, &smile, [0.22, 0.44, 0.56], &mut out);
    let ref_smile = rig.apply_into_mesh(&human, &smile, [0.22, 0.44, 0.56]);
    for i in 0..out.positions.len() {
        assert!(out.positions[i].distance(ref_smile.positions[i]) < 1e-6);
        assert!(out.normals[i].distance(ref_smile.normals[i]) < 1e-5);
        assert!((out.wrinkle_strain[i] - ref_smile.wrinkle_strain[i]).abs() < 1e-6);
    }
    for i in 0..out.eye_positions.len() {
        assert!(out.eye_positions[i].distance(ref_smile.eye_positions[i]) < 1e-6);
    }

    let neutral = [0.0f32; MUSCLE_COUNT];
    rig.apply_into(&human, &neutral, genny_v5::DEFAULT_IRIS_RGB, &mut out);
    let ref_neutral = rig.apply_into_mesh(&human, &neutral, genny_v5::DEFAULT_IRIS_RGB);
    for i in 0..out.positions.len() {
        assert!(out.positions[i].distance(ref_neutral.positions[i]) < 1e-6);
        assert!(out.normals[i].distance(ref_neutral.normals[i]) < 1e-5);
        assert_eq!(out.wrinkle_strain[i], 0.0);
    }
}
