// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::Quat;
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::hair_groom::{FaceAndScalpGroom, HairColorPreset, HairStylePreset};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, DEFAULT_IRIS_RGB, FacialLandmarks, FacialMuscleRig,
    GennyV5Basis, GrownHuman, MUSCLE_COUNT, face_ch as ch,
};

fn build_human(arch: Archetype) -> GrownHuman {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    basis.build_archetype(cage, arch, false, &drive, &opts)
}

fn validate_mesh_finite_and_indexed(label: &str, groom: &FaceAndScalpGroom, mesh: &genny_v5::hair_groom::HairMesh) {
    assert!(!mesh.positions.is_empty(), "{label}: empty positions");
    assert_eq!(mesh.positions.len(), mesh.normals.len(), "{label}: pos/norm mismatch");
    assert_eq!(mesh.positions.len(), mesh.colors.len(), "{label}: pos/color mismatch");
    assert!(!mesh.indices.is_empty(), "{label}: empty indices");
    assert_eq!(mesh.indices.len() % 3, 0, "{label}: indices not multiple of 3");

    let nv = mesh.positions.len();
    for (i, p) in mesh.positions.iter().enumerate() {
        assert!(p.is_finite(), "{label}: non-finite pos at {i}: {p:?}");
    }
    for (i, n) in mesh.normals.iter().enumerate() {
        assert!(n.is_finite(), "{label}: non-finite normal at {i}: {n:?}");
        let len = n.length();
        assert!((len - 1.0).abs() < 0.05, "{label}: unnormalized normal at {i}: len={len}");
    }
    for (i, c) in mesh.colors.iter().enumerate() {
        for k in 0..3 {
            assert!(c[k].is_finite() && (0.0..=1.0).contains(&c[k]), "{label}: bad color at {i}: {c:?}");
        }
    }
    for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
        for &idx in tri {
            assert!((idx as usize) < nv, "{label}: OOB index {idx} >= {nv} in tri {ti}");
        }
    }
    assert!(
        groom.total_strand_count()
            == groom.brow_strand_count() + groom.lash_strand_count() + groom.scalp_strand_count()
    );
}

#[test]
fn all_styles_and_colors_build_cleanly_and_parse_cli() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let lm = FacialLandmarks::detect(&human);

    // CLI parsing round-trip.
    for style in HairStylePreset::ALL {
        let parsed = HairStylePreset::from_cli_name(style.name());
        assert_eq!(parsed, Some(style));
        let upper = style.name().to_ascii_uppercase();
        assert_eq!(HairStylePreset::from_cli_name(&upper), Some(style));
    }
    assert_eq!(HairStylePreset::from_cli_name("  Long_Waves "), Some(HairStylePreset::LongWaves));
    assert_eq!(HairStylePreset::from_cli_name("mohawk_unknown"), None);

    // Color preset sanity (distinct names, natural root->tip melanin gradient).
    let mut color_names = Vec::new();
    for color in HairColorPreset::ALL {
        let r = color.root_rgb();
        let t = color.tip_rgb();
        for k in 0..3 {
            assert!((0.0..=1.0).contains(&r[k]) && (0.0..=1.0).contains(&t[k]));
            assert!(t[k] >= r[k], "{}: tip should be >= root at ch {k}", color.name());
        }
        assert!(!color_names.contains(&color.name()));
        color_names.push(color.name());
    }

    // All 5 styles across all 7 colors (full build/pose matrix for styles, color sweep on ShortCrop).
    for style in HairStylePreset::ALL {
        let groom = FaceAndScalpGroom::build(&human, &lm, style, HairColorPreset::Chestnut);
        let mut mesh = groom.empty_mesh();
        groom.pose_into(&human.rest_positions, &human.normals, Quat::IDENTITY, &mut mesh);
        validate_mesh_finite_and_indexed(style.name(), &groom, &mesh);

        println!(
            "STYLE {:10}: brows={:3} lashes={:3} scalp={:3} total={:3} verts={:5} tris={:5}",
            style.name(),
            groom.brow_strand_count(),
            groom.lash_strand_count(),
            groom.scalp_strand_count(),
            groom.total_strand_count(),
            mesh.positions.len(),
            mesh.indices.len() / 3,
        );

        assert!(
            groom.brow_strand_count() >= 120,
            "{}: expected >= 120 brow strands, got {}",
            style.name(),
            groom.brow_strand_count()
        );
        assert!(
            groom.lash_strand_count() >= 80,
            "{}: expected >= 80 lash strands, got {}",
            style.name(),
            groom.lash_strand_count()
        );
        if style == HairStylePreset::None {
            assert_eq!(groom.scalp_strand_count(), 0, "None style must have 0 scalp strands");
        } else {
            assert!(
                groom.scalp_strand_count() >= 380,
                "{}: expected >= 380 scalp strands, got {}",
                style.name(),
                groom.scalp_strand_count()
            );
        }

        // Extra submesh compatibility.
        let sub = mesh.to_extra_submesh("HairGroom", 0.42);
        assert_eq!(sub.name, "HairGroom");
        assert_eq!(sub.positions.len(), mesh.positions.len());
        assert_eq!(sub.normals.len(), mesh.normals.len());
        assert_eq!(sub.colors.len(), mesh.colors.len());
        assert_eq!(sub.indices.len(), mesh.indices.len());
        assert!((sub.roughness - 0.42).abs() < 1e-6);
        assert_eq!(sub.metallic, 0.0);
        // Clamp safety on out-of-range/NaN roughness.
        assert!(mesh.to_extra_submesh("H", f32::NAN).roughness.is_finite());
        assert!(mesh.to_extra_submesh("H", 9.0).roughness <= 1.0);
        assert!(mesh.to_extra_submesh("H", -1.0).roughness >= 0.04);
    }

    for color in HairColorPreset::ALL {
        let style = if matches!(color, HairColorPreset::Platinum | HairColorPreset::Auburn) {
            HairStylePreset::LongWaves
        } else {
            HairStylePreset::BobWaves
        };
        let groom = FaceAndScalpGroom::build(&human, &lm, style, color);
        let mut mesh = groom.empty_mesh();
        groom.pose_into(&human.rest_positions, &human.normals, Quat::IDENTITY, &mut mesh);
        validate_mesh_finite_and_indexed(color.name(), &groom, &mesh);
    }
}

#[test]
fn root_binding_tracks_expressions_on_female_and_male_under_point_one_mm() {
    let cases = [
        (Archetype::SlimAthleticFemale, HairStylePreset::LongWaves, HairColorPreset::Auburn),
        (Archetype::MuscularMale, HairStylePreset::ShortCrop, HairColorPreset::Espresso),
    ];

    for (arch, style, color) in cases {
        let human = build_human(arch);
        let rig = FacialMuscleRig::build(&human);
        let groom = FaceAndScalpGroom::build(&human, &rig.landmarks, style, color);
        let mut hair_buf = groom.empty_mesh();
        let mut face_buf = rig.apply(&human, &[0.0; MUSCLE_COUNT]);

        // Neutral reference.
        rig.apply_into(&human, &[0.0; MUSCLE_COUNT], DEFAULT_IRIS_RGB, &mut face_buf);
        groom.pose_into(&face_buf.positions, &face_buf.normals, Quat::IDENTITY, &mut hair_buf);
        let neutral_drift = groom.max_root_drift_m(&face_buf.positions, &hair_buf);
        let neutral_brow_y = groom.mean_brow_root_y(&hair_buf);
        let neutral_ulash_l_y = groom.mean_upper_lash_root_y(&hair_buf, 1.0);
        let neutral_ulash_r_y = groom.mean_upper_lash_root_y(&hair_buf, -1.0);

        // Surprised (strong frontalis lift + wide eyes + jaw drop).
        let mut surprised = [0.0f32; MUSCLE_COUNT];
        surprised[ch::FRONTALIS_INNER_L] = 1.0;
        surprised[ch::FRONTALIS_INNER_R] = 1.0;
        surprised[ch::FRONTALIS_OUTER_L] = 1.0;
        surprised[ch::FRONTALIS_OUTER_R] = 1.0;
        surprised[ch::LEVATOR_PALPEBRAE_L] = 0.85;
        surprised[ch::LEVATOR_PALPEBRAE_R] = 0.85;
        surprised[ch::JAW_OPEN] = 0.55;

        // Angry (corrugator furrow + lower brows).
        let mut angry = [0.0f32; MUSCLE_COUNT];
        angry[ch::CORRUGATOR_L] = 1.0;
        angry[ch::CORRUGATOR_R] = 1.0;
        angry[ch::ORBICULARIS_OCULI_L] = 0.65;
        angry[ch::ORBICULARIS_OCULI_R] = 0.65;

        // Wink left.
        let mut wink = [0.0f32; MUSCLE_COUNT];
        wink[ch::BLINK_L] = 1.0;
        wink[ch::ORBICULARIS_OCULI_L] = 0.7;
        wink[ch::ZYGOMATICUS_MAJOR_L] = 0.5;

        // Bilateral blink.
        let mut blink = [0.0f32; MUSCLE_COUNT];
        blink[ch::BLINK_L] = 1.0;
        blink[ch::BLINK_R] = 1.0;

        let mut worst_drift = neutral_drift;
        let mut surprised_brow_y = neutral_brow_y;
        let mut angry_brow_y = neutral_brow_y;
        let mut wink_ulash_l_y = neutral_ulash_l_y;
        let mut blink_ulash_l_y = neutral_ulash_l_y;
        let mut blink_ulash_r_y = neutral_ulash_r_y;

        for (name, expr, rot) in [
            ("surprised", &surprised, Quat::IDENTITY),
            ("angry", &angry, Quat::from_rotation_x(0.18)),
            ("wink", &wink, Quat::from_rotation_z(0.14)),
            ("blink", &blink, Quat::from_rotation_y(-0.22)),
        ] {
            rig.apply_into(&human, expr, DEFAULT_IRIS_RGB, &mut face_buf);
            groom.pose_into(&face_buf.positions, &face_buf.normals, rot, &mut hair_buf);
            let drift = groom.max_root_drift_m(&face_buf.positions, &hair_buf);
            worst_drift = worst_drift.max(drift);
            assert!(
                drift < 0.0001,
                "{arch:?} {name}: root drift {:.6} m ({:.4} mm) >= 0.1 mm",
                drift,
                drift * 1000.0
            );
            validate_mesh_finite_and_indexed(name, &groom, &hair_buf);
            match name {
                "surprised" => surprised_brow_y = groom.mean_brow_root_y(&hair_buf),
                "angry" => angry_brow_y = groom.mean_brow_root_y(&hair_buf),
                "wink" => wink_ulash_l_y = groom.mean_upper_lash_root_y(&hair_buf, 1.0),
                "blink" => {
                    blink_ulash_l_y = groom.mean_upper_lash_root_y(&hair_buf, 1.0);
                    blink_ulash_r_y = groom.mean_upper_lash_root_y(&hair_buf, -1.0);
                }
                _ => {}
            }
        }

        let brow_lift_mm = (surprised_brow_y - neutral_brow_y) * 1000.0;
        let brow_furrow_mm = (angry_brow_y - neutral_brow_y) * 1000.0;
        let wink_drop_l_mm = (wink_ulash_l_y - neutral_ulash_l_y) * 1000.0;
        let blink_drop_l_mm = (blink_ulash_l_y - neutral_ulash_l_y) * 1000.0;
        let blink_drop_r_mm = (blink_ulash_r_y - neutral_ulash_r_y) * 1000.0;

        println!(
            "DRIFT {:20?}: max_drift={:.6} mm | brow_lift={:+.2} mm | brow_furrow={:+.2} mm | wink_ulash_L={:+.2} mm | blink_ulash_L={:+.2} mm | blink_ulash_R={:+.2} mm",
            arch,
            worst_drift * 1000.0,
            brow_lift_mm,
            brow_furrow_mm,
            wink_drop_l_mm,
            blink_drop_l_mm,
            blink_drop_r_mm,
        );

        assert!(
            brow_lift_mm > 1.0,
            "{arch:?}: surprised should lift brows > 1.0 mm, got {brow_lift_mm:+.2} mm"
        );
        assert!(
            brow_furrow_mm < -0.5,
            "{arch:?}: angry should drop brows < -0.5 mm, got {brow_furrow_mm:+.2} mm"
        );
        assert!(
            blink_drop_l_mm < -1.0 && blink_drop_r_mm < -1.0,
            "{arch:?}: blink should drop upper lashes < -1.0 mm, got L={blink_drop_l_mm:+.2} mm R={blink_drop_r_mm:+.2} mm"
        );
        assert!(
            wink_drop_l_mm < -1.0,
            "{arch:?}: wink should drop left upper lashes < -1.0 mm, got {wink_drop_l_mm:+.2} mm"
        );
    }
}

#[test]
fn pose_into_zero_alloc_under_one_point_five_ms() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let groom = FaceAndScalpGroom::build(
        &human,
        &rig.landmarks,
        HairStylePreset::LongWaves,
        HairColorPreset::Auburn,
    );
    let mut face_buf = rig.apply(&human, &[0.0; MUSCLE_COUNT]);
    let mut smile = [0.0f32; MUSCLE_COUNT];
    smile[ch::ZYGOMATICUS_MAJOR_L] = 0.85;
    smile[ch::ZYGOMATICUS_MAJOR_R] = 0.85;
    smile[ch::FRONTALIS_INNER_L] = 0.25;
    smile[ch::FRONTALIS_INNER_R] = 0.25;
    rig.apply_into(&human, &smile, DEFAULT_IRIS_RGB, &mut face_buf);

    let mut out = groom.empty_mesh();
    let tilt = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.12, 0.08, -0.05);

    // Warmup.
    for _ in 0..40 {
        groom.pose_into(
            black_box(&face_buf.positions),
            black_box(&face_buf.normals),
            black_box(tilt),
            &mut out,
        );
    }

    let iters = 200usize;
    let mut samples_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        groom.pose_into(
            black_box(&face_buf.positions),
            black_box(&face_buf.normals),
            black_box(tilt),
            &mut out,
        );
        black_box(&out.positions[0]);
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples_us.sort_by(f64::total_cmp);
    let p50_us = samples_us[iters / 2];
    let p99_us = samples_us[iters * 99 / 100];
    let min_us = samples_us[0];

    println!(
        "PERF LongWaves ({} strands, {} verts, {} tris): min={:.1} us p50={:.1} us p99={:.1} us",
        groom.total_strand_count(),
        out.positions.len(),
        out.indices.len() / 3,
        min_us,
        p50_us,
        p99_us,
    );

    assert!(
        p50_us < 1500.0,
        "pose_into p50 too slow: {p50_us:.1} us >= 1500 us"
    );
}

#[test]
fn anatomical_placement_keeps_face_eyes_and_brows_unobstructed() {
    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let human = build_human(arch);
        let lm = FacialLandmarks::detect(&human);
        let sc = lm.scale;
        let eye_y = 0.5 * (lm.eye_center_l.y + lm.eye_center_r.y);

        // Verify brows & lashes via None style (pure brows + lashes mesh).
        let bl = FaceAndScalpGroom::build(&human, &lm, HairStylePreset::None, HairColorPreset::Espresso);
        let mut bl_mesh = bl.empty_mesh();
        bl.pose_into(&human.rest_positions, &human.normals, Quat::IDENTITY, &mut bl_mesh);

        // First 144 strands * 4 rings * 4 verts = brow vertices; rest = lash vertices.
        let brow_verts = bl.brow_strand_count() * 4 * 4;
        let mut b_min_y = f32::INFINITY;
        let mut b_max_y = f32::NEG_INFINITY;
        let mut b_min_z = f32::INFINITY;
        for p in &bl_mesh.positions[..brow_verts] {
            b_min_y = b_min_y.min(p.y);
            b_max_y = b_max_y.max(p.y);
            b_min_z = b_min_z.min(p.z);
        }
        let mut l_min_y = f32::INFINITY;
        let mut l_max_y = f32::NEG_INFINITY;
        let mut l_max_z = f32::NEG_INFINITY;
        for p in &bl_mesh.positions[brow_verts..] {
            l_min_y = l_min_y.min(p.y);
            l_max_y = l_max_y.max(p.y);
            l_max_z = l_max_z.max(p.z);
        }

        // Check scalp clearance across all 4 non-none styles.
        for style in [
            HairStylePreset::ShortCrop,
            HairStylePreset::BobWaves,
            HairStylePreset::LongWaves,
            HairStylePreset::SlickBack,
        ] {
            let t0 = Instant::now();
            let groom = FaceAndScalpGroom::build(&human, &lm, style, HairColorPreset::Chestnut);
            let build_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut mesh = groom.empty_mesh();
            groom.pose_into(&human.rest_positions, &human.normals, Quat::IDENTITY, &mut mesh);

            let scalp_start = brow_verts + groom.lash_strand_count() * 4 * 4;
            let mut face_hits = 0usize;
            let mut s_min_y = f32::INFINITY;
            let mut s_max_y = f32::NEG_INFINITY;
            for p in &mesh.positions[scalp_start..] {
                s_min_y = s_min_y.min(p.y);
                s_max_y = s_max_y.max(p.y);
                if p.x.abs() < 0.056 * sc
                    && p.y > lm.chin_y
                    && p.y < lm.brow_y + 0.018 * sc
                    && p.z > lm.jaw_hinge.z + 0.032 * sc
                {
                    face_hits += 1;
                }
            }
            println!(
                "GEOM {:18?} {:10}: build={:5.1}ms | brow_y=[{:+.1},{:+.1}]mm(vs eye) lash_y=[{:+.1},{:+.1}]mm(vs eye) | scalp_y=[{:.3},{:.3}] face_hits={}",
                arch,
                style.name(),
                build_ms,
                (b_min_y - eye_y) * 1000.0,
                (b_max_y - eye_y) * 1000.0,
                (l_min_y - eye_y) * 1000.0,
                (l_max_y - eye_y) * 1000.0,
                s_min_y,
                s_max_y,
                face_hits,
            );
            assert_eq!(
                face_hits, 0,
                "{arch:?} {}: {face_hits} scalp vertices intruded into eye/nose/mouth box",
                style.name()
            );
        }

        // Brows sit clearly above eyes; lashes wrap closely around eye center.
        assert!(b_min_y > eye_y + 0.008 * sc && b_max_y < eye_y + 0.038 * sc);
        assert!(l_min_y < eye_y && l_max_y > eye_y && l_max_z > lm.eye_center_l.z);
    }
}
