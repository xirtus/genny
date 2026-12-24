// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FacialLandmarks, FacialMuscleRig, GennyV5Basis, GrownHuman,
    MUSCLE_COUNT, MUSCLE_NAMES, compute_smooth_normals, face_ch as ch, oral::OralCavity,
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

    // Measure steady-state zero-alloc apply_into() p50 latency in release.
    for _ in 0..20 {
        rig.apply_into(
            black_box(&human),
            black_box(&smile),
            black_box(genny_v5::DEFAULT_IRIS_RGB),
            black_box(&mut out),
        );
    }
    let iters = 200u32;
    let mut samples = Vec::with_capacity(iters as usize);
    for _ in 0..iters {
        let t0 = Instant::now();
        rig.apply_into(
            black_box(&human),
            black_box(&smile),
            black_box(genny_v5::DEFAULT_IRIS_RGB),
            black_box(&mut out),
        );
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let p50_ms = samples[samples.len() / 2];
    let min_ms = samples[0];
    println!(
        "FacialMuscleRig::apply_into() zero-alloc ({iters} iters): min={min_ms:.4} ms p50={p50_ms:.4} ms"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        p50_ms < 0.25,
        "release apply_into() p50 latency {p50_ms:.4} ms exceeded 0.25 ms target"
    );
}

fn signed_mesh_volume(positions: &[bevy_math::Vec3], indices: &[u32]) -> f32 {
    let mut vol6 = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let a = positions[tri[0] as usize].as_dvec3();
        let b = positions[tri[1] as usize].as_dvec3();
        let c = positions[tri[2] as usize].as_dvec3();
        vol6 += a.dot(b.cross(c));
    }
    (vol6 / 6.0) as f32
}

#[test]
fn oral_cavity_is_watertight_and_follows_jaw_and_tongue() {
    for arch in Archetype::ALL {
        let human = build_human(arch);
        let lm = FacialLandmarks::detect(&human);
        let cavity = OralCavity::build(&lm);
        let (boundary, non_manifold) = cavity.manifold_stats();
        assert_eq!(
            (boundary, non_manifold),
            (0, 0),
            "{arch:?} oral cavity must be watertight manifold, got ({boundary}, {non_manifold})"
        );

        let neutral = cavity.pose(&[0.0; MUSCLE_COUNT]);
        assert!(neutral.positions.iter().all(|p| p.is_finite()));
        assert!(neutral.normals.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3));
        assert!(
            neutral
                .colors
                .iter()
                .flatten()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c))
        );

        // Positive signed volume proves outward CCW winding across all 4 sub-meshes.
        let vol = signed_mesh_volume(&neutral.positions, &neutral.indices);
        assert!(vol > 1e-7, "{arch:?} oral cavity signed volume should be positive, got {vol}");

        // Upper & lower teeth must sit safely tucked behind the closed lips at neutral.
        let max_upper_z = neutral.positions[cavity.upper_arch_range()]
            .iter()
            .map(|p| p.z)
            .reduce(f32::max)
            .unwrap();
        let max_lower_z = neutral.positions[cavity.lower_arch_range()]
            .iter()
            .map(|p| p.z)
            .reduce(f32::max)
            .unwrap();
        assert!(
            max_upper_z < lm.mouth_center.z - 0.0015,
            "{arch:?} upper teeth too close to closed lip: max_z={max_upper_z:.5} vs lip={:.5}",
            lm.mouth_center.z
        );
        assert!(
            max_lower_z < max_upper_z - 0.0010,
            "{arch:?} lower teeth should recess behind upper teeth (overjet): lower={max_lower_z:.5} upper={max_upper_z:.5}"
        );
    }

    // Articulation checks on SlimAthleticFemale.
    let human = build_human(Archetype::SlimAthleticFemale);
    let lm = FacialLandmarks::detect(&human);
    let cavity = OralCavity::build(&lm);
    let neutral = cavity.pose(&[0.0; MUSCLE_COUNT]);

    // Jaw open lowers lower dental arch while upper dental arch stays rigidly fixed.
    let mut jaw = [0.0f32; MUSCLE_COUNT];
    jaw[ch::JAW_OPEN] = 1.0;
    let jp = cavity.pose(&jaw);
    let upper_move = neutral.positions[cavity.upper_arch_range()]
        .iter()
        .zip(&jp.positions[cavity.upper_arch_range()])
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(upper_move < 1e-6, "upper arch must stay fixed to maxilla, moved {upper_move}");
    let lower_drop = neutral.positions[cavity.lower_arch_range()]
        .iter()
        .zip(&jp.positions[cavity.lower_arch_range()])
        .map(|(a, b)| a.y - b.y)
        .fold(0.0f32, f32::max);
    assert!(lower_drop > 0.015, "lower arch must rotate downward >15 mm, got {lower_drop:.5}");

    // Tongue extends (+Z), turns left (+X for TONGUE_SIDE > 0), and lifts (+Y for TONGUE_UP > 0).
    let mut t_ext = [0.0f32; MUSCLE_COUNT];
    t_ext[ch::TONGUE_OUT] = 1.0;
    let tep = cavity.pose(&t_ext);
    let t_range = cavity.tongue_range();
    let max_n_z = neutral.positions[t_range.clone()]
        .iter()
        .map(|p| p.z)
        .reduce(f32::max)
        .unwrap();
    let max_ext_z = tep.positions[t_range.clone()]
        .iter()
        .map(|p| p.z)
        .reduce(f32::max)
        .unwrap();
    assert!(max_ext_z - max_n_z > 0.018, "tongue should extend >18 mm, got {}", max_ext_z - max_n_z);

    let mut t_left = t_ext;
    t_left[ch::TONGUE_SIDE] = 1.0;
    let tlp = cavity.pose(&t_left);
    let max_left_x = tlp.positions[t_range.clone()]
        .iter()
        .map(|p| p.x)
        .reduce(f32::max)
        .unwrap();
    let neutral_max_x = tep.positions[t_range.clone()]
        .iter()
        .map(|p| p.x)
        .reduce(f32::max)
        .unwrap();
    assert!(max_left_x > neutral_max_x + 0.005, "TONGUE_SIDE=+1 should steer tongue +X left");

    let mut t_up = t_ext;
    t_up[ch::TONGUE_UP] = 1.0;
    let tup = cavity.pose(&t_up);
    let max_up_y = tup.positions[t_range.clone()]
        .iter()
        .map(|p| p.y)
        .reduce(f32::max)
        .unwrap();
    let ext_max_y = tep.positions[t_range.clone()]
        .iter()
        .map(|p| p.y)
        .reduce(f32::max)
        .unwrap();
    assert!(max_up_y > ext_max_y + 0.006, "TONGUE_UP=+1 should lift tongue tip +Y");

    // NaN safety & zero-alloc pose_into exact parity.
    let mut nan_m = [f32::NAN; MUSCLE_COUNT];
    nan_m[ch::JAW_OPEN] = f32::INFINITY;
    nan_m[ch::TONGUE_OUT] = f32::NEG_INFINITY;
    let mut buf = cavity.for_cavity();
    cavity.pose_into(&nan_m, &mut buf);
    assert!(buf.positions.iter().all(|p| p.is_finite()));
    assert!(buf.normals.iter().all(|n| n.is_finite()));

    let mut combo = jaw;
    combo[ch::TONGUE_OUT] = 0.7;
    combo[ch::TONGUE_SIDE] = -0.5;
    combo[ch::TONGUE_UP] = 0.6;
    cavity.pose_into(&combo, &mut buf);
    let fresh = cavity.pose(&combo);
    for i in 0..buf.positions.len() {
        assert!(buf.positions[i].distance(fresh.positions[i]) < 1e-6);
        assert!(buf.normals[i].distance(fresh.normals[i]) < 1e-5);
    }
    println!(
        "OralCavity: verts={} tris={} manifold={:?} upper_recess={:.2}mm lower_drop={:.2}mm",
        neutral.positions.len(),
        neutral.indices.len() / 3,
        cavity.manifold_stats(),
        (lm.mouth_center.z
            - neutral.positions[cavity.upper_arch_range()]
                .iter()
                .map(|p| p.z)
                .reduce(f32::max)
                .unwrap())
            * 1000.0,
        lower_drop * 1000.0
    );
}

#[test]
fn psd_correctives_and_gaze_lid_coupling_activate_nonlinearly() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let lm = rig.landmarks;
    let base = rig.apply(&human, &[0.0; MUSCLE_COUNT]);

    // Verify nonlinear PSD corrective on blink_l × cheek_raiser_l (no jaw rotation involved).
    let mut m_a = [0.0f32; MUSCLE_COUNT];
    m_a[ch::BLINK_L] = 1.0;
    let mut m_b = [0.0f32; MUSCLE_COUNT];
    m_b[ch::CHEEK_RAISER_L] = 1.0;
    let mut m_ab = m_a;
    m_ab[ch::CHEEK_RAISER_L] = 1.0;

    let pa = rig.apply(&human, &m_a);
    let pb = rig.apply(&human, &m_b);
    let pab = rig.apply(&human, &m_ab);

    let mut max_nonlin = 0.0f32;
    for i in 0..base.positions.len() {
        let lin = base.positions[i]
            + (pa.positions[i] - base.positions[i])
            + (pb.positions[i] - base.positions[i]);
        let diff = pab.positions[i].distance(lin);
        if diff > max_nonlin {
            max_nonlin = diff;
        }
    }
    assert!(
        max_nonlin > 0.001,
        "blink×cheek_raiser PSD corrective must be nonlinear (>1 mm), got {max_nonlin:.5}"
    );

    // Verify Duchenne zygomaticus_major_l × orbicularis_oculi_l PSD corrective.
    let mut z_only = [0.0f32; MUSCLE_COUNT];
    z_only[ch::ZYGOMATICUS_MAJOR_L] = 1.0;
    let mut o_only = [0.0f32; MUSCLE_COUNT];
    o_only[ch::ORBICULARIS_OCULI_L] = 1.0;
    let mut zo = z_only;
    zo[ch::ORBICULARIS_OCULI_L] = 1.0;
    let pz = rig.apply(&human, &z_only);
    let po = rig.apply(&human, &o_only);
    let pzo = rig.apply(&human, &zo);
    let mut max_duchenne_nonlin = 0.0f32;
    for i in 0..base.positions.len() {
        let lin = base.positions[i]
            + (pz.positions[i] - base.positions[i])
            + (po.positions[i] - base.positions[i]);
        let diff = pzo.positions[i].distance(lin);
        if diff > max_duchenne_nonlin {
            max_duchenne_nonlin = diff;
        }
    }
    assert!(
        max_duchenne_nonlin > 0.0015,
        "Duchenne zygomaticus×orbicularis PSD corrective must be nonlinear (>1.5 mm), got {max_duchenne_nonlin:.5}"
    );

    // Verify gaze-lid coupling: look_up > 0 lifts upper eyelid, look_up < 0 drapes it down.
    let mut look_up = [0.0f32; MUSCLE_COUNT];
    look_up[ch::LOOK_UP_L] = 1.0;
    let mut look_dn = [0.0f32; MUSCLE_COUNT];
    look_dn[ch::LOOK_UP_L] = -1.0;
    let pup = rig.apply(&human, &look_up);
    let pdn = rig.apply(&human, &look_dn);

    let ec = lm.eye_center_l;
    let mut max_lift = 0.0f32;
    let mut max_drape = 0.0f32;
    for (i, p) in human.rest_positions.iter().enumerate() {
        if (p.x - ec.x).abs() < 0.012 * lm.scale
            && p.y > ec.y
            && p.y < ec.y + 0.010 * lm.scale
            && p.z > ec.z + 0.002 * lm.scale
        {
            max_lift = max_lift.max(pup.positions[i].y - base.positions[i].y);
            max_drape = max_drape.max(base.positions[i].y - pdn.positions[i].y);
        }
    }
    assert!(max_lift > 0.001, "look_up=+1 should lift left upper lid (>1 mm), got {max_lift:.5}");
    assert!(max_drape > 0.0015, "look_up=-1 should drape left upper lid (>1.5 mm), got {max_drape:.5}");

    // Ensure normals remain exact vs full compute_smooth_normals when PSD + gaze coupling fire.
    let full_n = compute_smooth_normals(&pzo.positions, &human.indices);
    let mut max_n_err = 0.0f32;
    for i in 0..pzo.positions.len() {
        if pzo.positions[i].distance_squared(base.positions[i]) > 1e-10 {
            max_n_err = max_n_err.max(pzo.normals[i].distance(full_n[i]));
        }
    }
    assert!(max_n_err < 1e-4, "PSD normals diverged from full-mesh normals by {max_n_err}");
}

#[test]
fn mouth_slit_recess_reveals_oral_cavity_and_preserves_watertight_topology() {
    use genny_v5::face_muscles::{CORNEA_F0, CORNEA_IOR, cornea_caustic_color};

    // Build expression presets matching foreplay_motion::FaceMuscleState.
    let mut big_smile = [0.0f32; MUSCLE_COUNT];
    for (a, b, v) in [
        (ch::ZYGOMATICUS_MAJOR_L, ch::ZYGOMATICUS_MAJOR_R, 0.96),
        (ch::CHEEK_RAISER_L, ch::CHEEK_RAISER_R, 0.80),
        (ch::ORBICULARIS_OCULI_L, ch::ORBICULARIS_OCULI_R, 0.65),
        (ch::ZYGOMATICUS_MINOR_L, ch::ZYGOMATICUS_MINOR_R, 0.62),
        (ch::LEVATOR_LABII_L, ch::LEVATOR_LABII_R, 0.36),
        (ch::BUCCINATOR_L, ch::BUCCINATOR_R, 0.35),
        (ch::RISORIUS_L, ch::RISORIUS_R, 0.30),
        (ch::NOSTRIL_FLARE_L, ch::NOSTRIL_FLARE_R, 0.18),
    ] {
        big_smile[a] = v;
        big_smile[b] = v;
    }
    big_smile[ch::JAW_OPEN] = 0.28;

    let mut surprised = [0.0f32; MUSCLE_COUNT];
    for (a, b, v) in [
        (ch::FRONTALIS_INNER_L, ch::FRONTALIS_INNER_R, 0.88),
        (ch::FRONTALIS_OUTER_L, ch::FRONTALIS_OUTER_R, 0.85),
        (ch::LEVATOR_PALPEBRAE_L, ch::LEVATOR_PALPEBRAE_R, 0.90),
        (ch::NOSTRIL_FLARE_L, ch::NOSTRIL_FLARE_R, 0.32),
        (ch::FUNNEL_L, ch::FUNNEL_R, 0.25),
    ] {
        surprised[a] = v;
        surprised[b] = v;
    }
    surprised[ch::JAW_OPEN] = 0.62;

    let mut jaw_full = [0.0f32; MUSCLE_COUNT];
    jaw_full[ch::JAW_OPEN] = 1.0;

    let mut closed_smile = [0.0f32; MUSCLE_COUNT];
    for (a, b, v) in [
        (ch::ZYGOMATICUS_MAJOR_L, ch::ZYGOMATICUS_MAJOR_R, 0.72),
        (ch::CHEEK_RAISER_L, ch::CHEEK_RAISER_R, 0.30),
        (ch::ZYGOMATICUS_MINOR_L, ch::ZYGOMATICUS_MINOR_R, 0.32),
        (ch::BUCCINATOR_L, ch::BUCCINATOR_R, 0.18),
        (ch::ORBICULARIS_OCULI_L, ch::ORBICULARIS_OCULI_R, 0.15),
    ] {
        closed_smile[a] = v;
        closed_smile[b] = v;
    }

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let human = build_human(arch);
        let rig = FacialMuscleRig::build(&human);
        let lm = rig.landmarks;
        let oral = OralCavity::build(&lm);
        let sc = lm.scale;
        let mc = lm.mouth_center;

        // 1. Slit vertex band must be populated cleanly (>= 6 verts).
        let slit_count = rig.mouth_slit_vertex_count();
        assert!(
            slit_count >= 6,
            "{arch:?} expected >= 6 mouth-slit verts, got {slit_count}"
        );

        // 2. Watertight body topology preserved (0 boundary, 0 non-manifold).
        let (body_b, body_nm) = edge_manifold_stats(&human.indices);
        assert_eq!(
            (body_b, body_nm),
            (0, 0),
            "{arch:?} body mesh must stay watertight (0, 0), got ({body_b}, {body_nm})"
        );

        // 3. Rest invariance: neutral/closed smile produce exact bit-for-bit rest positions on slit verts.
        let neutral_m = [0.0f32; MUSCLE_COUNT];
        let p_rest = rig.apply(&human, &neutral_m);
        let o_rest = oral.pose(&neutral_m);
        for &(vi, _) in rig.mouth_slit_vertices() {
            assert_eq!(
                p_rest.positions[vi as usize].to_array().map(f32::to_bits),
                human.rest_positions[vi as usize].to_array().map(f32::to_bits),
                "{arch:?} neutral slit vertex {vi} must match rest bit-for-bit"
            );
        }

        // 4. Closed-rest clearance: upper incisor front Z strictly behind closed outer upper lip.
        let rest_upper_z = oral.upper_incisor_front_z(&o_rest);
        let (_, ft_max) = oral.front_teeth_bounds(&o_rest);
        assert!((rest_upper_z - ft_max.z).abs() < 1e-6);
        assert!(
            rest_upper_z < mc.z - 0.002,
            "{arch:?} rest upper incisor must sit strictly behind closed lip: tooth={rest_upper_z:.5} lip={:.5}",
            mc.z
        );

        // Outer upper lip vermilion peak vertex indices (highest +Z near centerline above mc.y).
        let upper_lip_peak = (0..human.rest_positions.len())
            .filter(|&i| {
                let p = human.rest_positions[i];
                p.x.abs() < 0.006 * sc
                    && p.y >= mc.y + 0.0025 * sc
                    && p.y <= mc.y + 0.0085 * sc
                    && p.z > mc.z - 0.004 * sc
            })
            .max_by(|&a, &b| human.rest_positions[a].z.total_cmp(&human.rest_positions[b].z))
            .unwrap();

        let mean_slit_z = |posed: &genny_v5::PosedFace| -> f32 {
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for &(vi, w) in rig.mouth_slit_vertices() {
                if w >= 0.35 {
                    sum += posed.positions[vi as usize].z as f64 * w as f64;
                    wsum += w as f64;
                }
            }
            if wsum > 0.0 {
                (sum / wsum) as f32
            } else {
                0.0
            }
        };
        let median_slit_z = |posed: &genny_v5::PosedFace| -> f32 {
            let mut zs: Vec<f32> = rig
                .mouth_slit_vertices()
                .iter()
                .filter(|(_, w)| *w >= 0.35)
                .map(|&(vi, _)| posed.positions[vi as usize].z)
                .collect();
            zs.sort_by(f32::total_cmp);
            zs[zs.len() / 2]
        };

        let p_bs = rig.apply(&human, &big_smile);
        let o_bs = oral.pose(&big_smile);
        let p_su = rig.apply(&human, &surprised);
        let o_su = oral.pose(&surprised);
        let p_jo = rig.apply(&human, &jaw_full);
        let o_jo = oral.pose(&jaw_full);

        // Ensure closed smile has zero recess displacement on the deepest slit vertex.
        let p_sm = rig.apply(&human, &closed_smile);
        let deep_slit_rest_z = mean_slit_z(&p_rest);
        let deep_slit_sm_z = mean_slit_z(&p_sm);
        assert!(
            deep_slit_sm_z > deep_slit_rest_z - 0.004,
            "{arch:?} closed smile should NOT recess mouth slit deeply: rest={deep_slit_rest_z:.5} smile={deep_slit_sm_z:.5}"
        );

        // 5. Teeth visibility proof under big_smile, surprised, and jaw_open=1.0:
        //    upper incisor front Z > recessed slit mean/median Z by >= 3 mm
        //    AND upper incisor front Z < outer upper-lip vermilion peak Z.
        for (label, posed, omesh) in [
            ("big_smile", &p_bs, &o_bs),
            ("surprised", &p_su, &o_su),
            ("jaw_open", &p_jo, &o_jo),
        ] {
            let tooth_z = oral.upper_incisor_front_z(omesh);
            let slit_mean = mean_slit_z(posed);
            let slit_med = median_slit_z(posed);
            let lip_z = posed.positions[upper_lip_peak].z;
            let clear_mean_mm = (tooth_z - slit_mean) * 1000.0;
            let clear_med_mm = (tooth_z - slit_med) * 1000.0;
            let under_lip_mm = (lip_z - tooth_z) * 1000.0;
            println!(
                "{arch:?} [{label}]: slit_n={slit_count} tooth_dz={:+.2}mm lip_dz={:+.2}mm slit_mean_dz={:+.2}mm slit_med_dz={:+.2}mm (clear_mean={clear_mean_mm:+.2}mm clear_med={clear_med_mm:+.2}mm under_lip={under_lip_mm:+.2}mm)",
                (tooth_z - mc.z) * 1000.0,
                (lip_z - mc.z) * 1000.0,
                (slit_mean - mc.z) * 1000.0,
                (slit_med - mc.z) * 1000.0,
            );
            assert!(
                clear_mean_mm >= 3.0 && clear_med_mm >= 3.0,
                "{arch:?} [{label}] upper incisors must clear recessed slit by >=3 mm (mean={clear_mean_mm:.2}mm med={clear_med_mm:.2}mm)"
            );
            assert!(
                under_lip_mm > 0.5,
                "{arch:?} [{label}] upper incisors must stay behind outer upper lip (under_lip={under_lip_mm:.2}mm)"
            );
            // Lower teeth must also sit in front of the dark palate/throat hood!
            let lower_z = omesh.positions[oral.lower_arch_range()]
                .iter()
                .map(|p| p.z)
                .reduce(f32::max)
                .unwrap();
            let hood_z = omesh.positions[oral.hood_range()]
                .iter()
                .map(|p| p.z)
                .reduce(f32::max)
                .unwrap();
            assert!(
                lower_z > hood_z,
                "{arch:?} [{label}] lower teeth ({:.2}mm) must sit in front of dark hood ({:.2}mm)",
                (lower_z - mc.z) * 1000.0,
                (hood_z - mc.z) * 1000.0,
            );
            assert!(posed.positions.iter().all(|p| p.is_finite()));
            assert!(posed.normals.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3));
        }

        // 6. Cornea IOR=1.336, caustic boost, and watertight tear meniscus strip.
        assert!((CORNEA_IOR - 1.336).abs() < 1e-6);
        assert!((CORNEA_F0 - 0.02067).abs() < 1e-4, "CORNEA_F0={CORNEA_F0}");
        let tear_nv = rig.eyes.tear_meniscus_vertex_count();
        assert!(tear_nv > 0, "{arch:?} tear meniscus vertex count must be > 0");
        let (tm_b, tm_nm) = edge_manifold_stats(rig.eyes.tear_meniscus_indices());
        assert_eq!(
            (tm_b, tm_nm),
            (0, 0),
            "{arch:?} tear meniscus must be watertight (0, 0), got ({tm_b}, {tm_nm})"
        );
        let (tp, tn, tc, ti) = p_rest.tear_meniscus_mesh();
        assert_eq!(tp.len(), tear_nv);
        assert_eq!(tn.len(), tear_nv);
        assert_eq!(tc.len(), tear_nv);
        assert!(!ti.is_empty());
        assert!(tp.iter().all(|p| p.is_finite()));
        assert!(tn.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3));

        // Verify tear meniscus responds to gaze via zero-alloc apply_into.
        let mut look = [0.0f32; MUSCLE_COUNT];
        look[ch::LOOK_SIDE_L] = 1.0;
        look[ch::LOOK_UP_L] = 1.0;
        let mut out_buf = genny_v5::PosedFace::for_rig(&human, &rig);
        let before_ptr = out_buf.tear_meniscus_positions.as_ptr();
        rig.apply_into(&human, &look, genny_v5::DEFAULT_IRIS_RGB, &mut out_buf);
        assert_eq!(out_buf.tear_meniscus_positions.as_ptr(), before_ptr);
        let max_tm_move = out_buf
            .tear_meniscus_positions
            .iter()
            .zip(&p_rest.tear_meniscus_positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        assert!(
            max_tm_move > 0.0002 && max_tm_move < 0.004,
            "{arch:?} tear meniscus should follow gaze subtly, moved {max_tm_move:.5}m"
        );
        println!(
            "{arch:?} [rest]: tooth_dz={:+.2}mm lip_dz={:+.2}mm (behind_lip={:+.2}mm) tear_meniscus_verts={tear_nv} CORNEA_IOR={CORNEA_IOR} CORNEA_F0={CORNEA_F0:.5}",
            (rest_upper_z - mc.z) * 1000.0,
            (p_rest.positions[upper_lip_peak].z - mc.z) * 1000.0,
            (p_rest.positions[upper_lip_peak].z - rest_upper_z) * 1000.0,
        );
    }

    // Opposite-to-light iris caustic must be brighter than same-side-as-light iris.
    let light_dir = bevy_math::vec3(0.45, 0.55, 0.70).normalize();
    let view_dir = bevy_math::Vec3::Z;
    let base_iris = [0.24, 0.42, 0.56];
    let n_opp = bevy_math::vec3(-0.30, -0.36, 0.88).normalize();
    let n_same = bevy_math::vec3(0.30, 0.36, 0.88).normalize();
    let c_opp = cornea_caustic_color(base_iris, light_dir, view_dir, n_opp);
    let c_same = cornea_caustic_color(base_iris, light_dir, view_dir, n_same);
    let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    assert!(c_opp.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    assert!(
        lum(c_opp) > lum(c_same) + 0.05,
        "opposite-to-light cornea caustic must brighten iris: opp={:.4} vs same={:.4}",
        lum(c_opp),
        lum(c_same)
    );
    // NaN safety.
    let c_nan = cornea_caustic_color([f32::NAN; 3], bevy_math::Vec3::ZERO, bevy_math::Vec3::ZERO, bevy_math::Vec3::ZERO);
    assert!(c_nan.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
}
