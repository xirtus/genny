// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_skin::{Drive, Physique, SkinRegion, Surroundings};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, FastSubdStencil, GennyV5Basis, LivingHuman,
    PelvicAnatomyKind,
};

fn archetype_rest_positions(cage: &BaseCage, basis: &GennyV5Basis, arch: Archetype) -> (Vec<Vec3>, f32, [f32; 3]) {
    let e = &basis.entries[arch.index()];
    let rest = cage
        .rest_positions
        .iter()
        .zip(&e.deltas)
        .map(|(&p, &d)| p * e.scale + d)
        .collect();
    (rest, e.scale, e.skin_rgb)
}

#[test]
fn fast_subd_matches_build_human_exact_vertex_parity() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let stencil = FastSubdStencil::builtin();
    let opts = BuildOptions {
        subd_levels: 1,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    };
    let rest_drive = PelvicTissueDrive::default();

    let mut out_pos = Vec::with_capacity(stencil.out_verts);
    let mut out_uv = Vec::with_capacity(stencil.out_verts);

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let (in_pos, scale, skin_rgb) = archetype_rest_positions(cage, basis, arch);
        // Compare against cloned BaseCage so `build_human` executes the legacy `subdivide_catmull_clark` path.
        let cloned_cage = cage.clone();
        let baseline = cloned_cage.build_human(
            &in_pos,
            scale,
            skin_rgb,
            PelvicAnatomyKind::Neutral,
            &rest_drive,
            &opts,
        );
        let fast_human = cage.build_human(
            &in_pos,
            scale,
            skin_rgb,
            PelvicAnatomyKind::Neutral,
            &rest_drive,
            &opts,
        );
        assert_eq!(stencil.bones.len(), baseline.bones.len());
        assert_eq!(stencil.skin_weights.len(), baseline.weights.len());
        assert_eq!(stencil.bones, baseline.bones);
        for (&wa, &wb) in stencil.skin_weights.iter().zip(&baseline.weights) {
            for k in 0..4 {
                assert!((wa[k] - wb[k]).abs() < 1e-6);
            }
        }
        assert_eq!(fast_human.positions.len(), baseline.positions.len());
        assert_eq!(fast_human.bones, baseline.bones);
        assert_eq!(fast_human.indices, baseline.indices);

        stencil.apply_positions(&in_pos, &mut out_pos);
        assert_eq!(
            out_pos.len(),
            baseline.positions.len(),
            "{}: vertex count mismatch",
            arch.label()
        );
        assert_eq!(
            stencil.triangles.len(),
            baseline.indices.len(),
            "{}: triangle index count mismatch",
            arch.label()
        );
        assert_eq!(
            stencil.polys.len(),
            cage.polys.iter().map(Vec::len).sum::<usize>(),
            "{}: subdivided polygon count mismatch",
            arch.label()
        );
        assert!(
            stencil.polys.iter().all(|p| p.len() == 4),
            "{}: expected all-quad level-1 output",
            arch.label()
        );

        let mut max_err = 0.0f32;
        for (i, (&a, &b)) in out_pos.iter().zip(&baseline.positions).enumerate() {
            let err = a.distance(b);
            assert!(
                err.is_finite(),
                "{}: non-finite error at vertex {i}",
                arch.label()
            );
            if err > max_err {
                max_err = err;
            }
        }
        println!(
            "[M2 parity] {} in={} out={} tris={} max_err={max_err:.3e} m",
            arch.label(),
            stencil.in_verts,
            stencil.out_verts,
            stencil.triangles.len() / 3
        );
        assert!(
            max_err < 1e-5,
            "{}: max vertex error {max_err:.3e} m >= 1e-5 m",
            arch.label()
        );

        // Sanity-check UV stencil parity (zero allocations on reuse).
        let in_uv: Vec<[f32; 2]> = in_pos
            .iter()
            .map(|p| [(p.x * 2.0 + 0.5).clamp(0.0, 1.0), (p.y * 0.5).clamp(0.0, 1.0)])
            .collect();
        stencil.apply_uvs(&in_uv, &mut out_uv);
        assert_eq!(out_uv.len(), stencil.out_verts);
        assert_eq!(&out_uv[..stencil.in_verts], in_uv.as_slice());
        assert!(out_uv.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()));
    }
    // Checked API must reject wrong-length slices without panicking (GAP-08).
    assert!(stencil.try_apply_positions(&[], &mut out_pos).is_err());
    assert!(stencil.try_apply_uvs(&[], &mut out_uv).is_err());
    assert!(stencil.in_faces() > 0);
}

#[test]
fn fast_subd_m2_release_micro_bench() {
    let cage = BaseCage::builtin_ref();
    let cloned_cage = cage.clone();
    let basis = GennyV5Basis::builtin_ref();
    let stencil = FastSubdStencil::builtin();
    let (in_pos, scale, skin_rgb) =
        archetype_rest_positions(cage, basis, Archetype::SlimAthleticFemale);
    let opts = BuildOptions {
        subd_levels: 1,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    };
    let rest_drive = PelvicTissueDrive::default();

    // Warmup both build paths + stencil-only path.
    let mut out_pos = Vec::with_capacity(stencil.out_verts);
    for _ in 0..5 {
        stencil.apply_positions(&in_pos, &mut out_pos);
    }
    let _ = black_box(cloned_cage.build_human(
        &in_pos,
        scale,
        skin_rgb,
        PelvicAnatomyKind::Neutral,
        &rest_drive,
        &opts,
    ));
    let _ = black_box(cage.build_human(
        &in_pos,
        scale,
        skin_rgb,
        PelvicAnatomyKind::Neutral,
        &rest_drive,
        &opts,
    ));

    const BUILD_ITERS: usize = 15;
    let mut legacy_build_ms = Vec::with_capacity(BUILD_ITERS);
    let mut fast_build_ms = Vec::with_capacity(BUILD_ITERS);
    for _ in 0..BUILD_ITERS {
        let t0 = Instant::now();
        let h = cloned_cage.build_human(
            black_box(&in_pos),
            scale,
            skin_rgb,
            PelvicAnatomyKind::Neutral,
            &rest_drive,
            &opts,
        );
        black_box(h.positions.len());
        legacy_build_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let hf = cage.build_human(
            black_box(&in_pos),
            scale,
            skin_rgb,
            PelvicAnatomyKind::Neutral,
            &rest_drive,
            &opts,
        );
        black_box(hf.positions.len());
        fast_build_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
    }

    const ITERS: usize = 100;
    let p99_idx = ((ITERS * 99 + 99) / 100).saturating_sub(1).min(ITERS - 1);
    let mut fast_ms = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t0 = Instant::now();
        stencil.apply_positions(black_box(&in_pos), &mut out_pos);
        black_box(out_pos[0]);
        fast_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    legacy_build_ms.sort_by(f64::total_cmp);
    fast_build_ms.sort_by(f64::total_cmp);
    fast_ms.sort_by(f64::total_cmp);

    let leg_p50 = legacy_build_ms[BUILD_ITERS / 2];
    let fb_p50 = fast_build_ms[BUILD_ITERS / 2];
    let fast_min = fast_ms[0];
    let fast_p50 = fast_ms[ITERS / 2];
    let fast_p99 = fast_ms[p99_idx];
    let build_speedup = leg_p50 / fb_p50.max(1e-9);
    let status = if fast_p50 < 5.0 { "PASS" } else { "FAIL" };

    println!(
        "[M2 e2e] legacy build_human p50={leg_p50:.3}ms | fast_subd-wired build_human p50={fb_p50:.3}ms | e2e speedup={build_speedup:.2}x"
    );
    println!(
        "[M2 stencil-only] min={fast_min:.3}ms p50={fast_p50:.3}ms p99={fast_p99:.3}ms (iters={ITERS}) | M2(p50<5ms)={status}"
    );
    assert!(fast_p50.is_finite() && fb_p50.is_finite() && leg_p50.is_finite());
}

#[test]
fn living_human_exercise_monotonic_and_skin_masks() {
    let physique = Physique::default();
    let air = Surroundings::at(26.0);
    let mut living = LivingHuman::new(physique, air);

    // Default pelvic drive is neutral resting.
    assert_eq!(living.pelvic_drive(), PelvicTissueDrive::default());

    let rest_drive = living.step(0.0, &Drive::REST, [0.0; 8], [0.1, -0.2], [0.3, 0.4]);
    let rest_arr = rest_drive.to_array();
    assert_eq!(rest_arr.len(), 16);
    assert_eq!(rest_arr[12], 0.1);
    assert_eq!(rest_arr[13], -0.2);
    assert_eq!(rest_arr[14], 0.3);
    assert_eq!(rest_arr[15], 0.4);

    let rest_hr = living.heart_bpm();
    let rest_sweat = living.mean_sweat_g_m2();
    let rest_flush = living.face_flush();
    let rest_effort = rest_drive.effort;
    let rest_heart_norm = rest_drive.heart_norm;

    // Non-finite and negative dt must not panic or poison state.
    for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
        let f = living.step(bad_dt, &Drive::REST, [0.0; 8], [0.0; 2], [0.0; 2]);
        assert!(f.to_array().iter().all(|v| v.is_finite()));
    }
    assert_eq!(living.heart_bpm(), rest_hr);

    // 90s run at 3.5 m/s in 0.25s steps.
    let run = Drive::run(3.5);
    let mut last_face = rest_drive;
    for _ in 0..360 {
        last_face = living.step(0.25, &run, [0.0; 8], [0.0; 2], [0.0; 2]);
    }

    assert!(living.heart_bpm() > rest_hr, "hr did not rise");
    assert!(living.mean_sweat_g_m2() > rest_sweat, "sweat did not rise");
    assert!(living.face_flush() > rest_flush, "face_flush did not rise");
    assert!(last_face.effort > rest_effort, "effort did not rise");
    assert!(last_face.heart_norm > rest_heart_norm, "heart_norm did not rise");
    assert_eq!(last_face, living.face_drive());

    // Exact heart_norm formula check.
    let expected_hn = ((living.heart_bpm() - 60.0) / 130.0).clamp(0.0, 1.0);
    assert!((last_face.heart_norm - expected_hn).abs() < 1e-6);

    // Opt-in pelvic drive sanitization check.
    living.set_pelvic_drive(PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: 2.0,
        compliance_scale: -1.0,
        moisture: 0.5,
        temp_delta_c: 0.0,
        color_shift: 0.2,
        pelvic_floor_tone: 0.3,
    });
    let pd = living.pelvic_drive();
    assert_eq!(pd.perfusion, 0.0);
    assert_eq!(pd.engorgement, 1.0);
    assert!(pd.compliance_scale > 0.0);

    // Build a human mesh and verify modulate_skin_masks raises flush & moisture
    // and lowers roughness on sweaty Forehead/Chest vertices while staying bounded.
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions {
        subd_levels: 1,
        pelvis_refine_levels: 0,
        ..BuildOptions::default()
    };
    let mut human = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        false,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let before = human.skin_masks.clone();
    living.modulate_skin_masks(&mut human);

    let mut checked_forehead = 0usize;
    let mut checked_chest = 0usize;
    for (b, a) in before.iter().zip(&human.skin_masks) {
        assert!(a.melanin.is_finite() && (0.0..=1.0).contains(&a.melanin));
        assert!(a.flush.is_finite() && (0.0..=1.0).contains(&a.flush));
        assert!(a.moisture.is_finite() && (0.0..=1.0).contains(&a.moisture));
        assert!(a.roughness.is_finite() && (0.12..=0.95).contains(&a.roughness));
        if a.living_region == SkinRegion::Forehead {
            checked_forehead += 1;
            assert!(a.flush > b.flush, "forehead flush did not rise");
            assert!(a.moisture > b.moisture, "forehead moisture did not rise");
            assert!(a.roughness < b.roughness, "forehead roughness did not fall");
        } else if a.living_region == SkinRegion::Chest {
            checked_chest += 1;
            assert!(a.flush > b.flush, "chest flush did not rise");
            assert!(a.moisture > b.moisture, "chest moisture did not rise");
            assert!(a.roughness < b.roughness, "chest roughness did not fall");
        }
    }
    assert!(checked_forehead > 0 && checked_chest > 0);
}
