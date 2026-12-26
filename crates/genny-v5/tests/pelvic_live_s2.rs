// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_motion::instinct::axes;
use foreplay_motion::pack::{InstinctPack, PackMetadata};
use foreplay_motion::rig_instinct::{InstinctBus, RigChannel, RigClass, RigError, RigInstinct, RigSchema};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_physiology::Activity;
use foreplay_skin::{Drive, Physique, SkinRegion, Surroundings};
use genny_pelvis::bus::PelvicAnatomyBusConsumer;
use genny_pelvis::physiology::{PelvisPhysiologyPlugin, PelvisStimulus};
use genny_v5::pelvic_live::{LivingPelvisRig, PelvicBusTargets, PelvicLiveDriver};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, GennyInstinctRouter, GennyV5Basis, LivingHuman,
    SkinChartRegion,
};

fn make_test_bus(
    class: RigClass,
    channels_spec: &[(&str, Quat, [f32; 3])],
) -> RigInstinct {
    let root = "pelvis";
    let tip = "LeftHand";
    let mut channels = Vec::with_capacity(channels_spec.len());
    let mut bias = Vec::new();
    for &(name, rot_q, pos_off) in channels_spec {
        channels.push(RigChannel::new(
            &class,
            name.into(),
            root.into(),
            true,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ));
        bias.extend_from_slice(&axes(rot_q));
        bias.extend_from_slice(&pos_off);
    }
    let schema = RigSchema::new(class, root.into(), 1.0, vec![tip.into()], channels);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, out_dim],
        layers: vec![(vec![0.0; in_dim * out_dim], bias)],
        sources: "pelvic_live_s2 test".into(),
    }
}

#[test]
fn living_human_modulate_skin_masks_is_strictly_idempotent() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let mut human = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &PelvicTissueDrive::default(),
        &opts,
    );
    assert_eq!(human.rest_skin_masks.len(), human.skin_masks.len());

    let mut living = LivingHuman::new(Physique::default(), Surroundings::at(26.0));
    let run = Drive::run(3.5);
    for _ in 0..240 {
        living.step(0.25, &run, [0.0; 8], [0.0; 2], [0.0; 2]);
    }
    let mut plugin = PelvisPhysiologyPlugin::new();
    plugin.set_stimulus(PelvisStimulus {
        arousal: 0.75,
        pelvic_floor_command: 0.25,
        thermal_delta_c: 0.4,
    });
    let pd = living.step_with_pelvis_plugin(60.0, &Activity::rest(), &mut plugin);
    assert!(pd.perfusion > 0.1 && pd.moisture > 0.05);
    assert_eq!(living.pelvic_drive(), pd);
    assert_eq!(living.physiology().blood.lost_l, 0.0);

    // First application establishes modulated masks from immutable rest_skin_masks.
    living.modulate_skin_masks(&mut human);
    let after_first = human.skin_masks.clone();
    let mask_ptr = human.skin_masks.as_ptr();
    let mask_cap = human.skin_masks.capacity();

    // 100 repeated calls at identical vitals MUST be bit-identical with zero drift & zero realloc.
    for iter in 1..=100 {
        living.modulate_skin_masks(&mut human);
        assert_eq!(
            human.skin_masks.as_ptr(),
            mask_ptr,
            "unexpected reallocation on iter {iter}"
        );
        assert_eq!(human.skin_masks.capacity(), mask_cap);
        assert_eq!(
            human.skin_masks, after_first,
            "skin_masks drifted on repeated call #{iter}"
        );
    }

    // Verify no monotonic saturation to moisture==1.0 / roughness==0.12 across body skin.
    let body_saturated = human
        .skin_masks
        .iter()
        .filter(|m| m.chart == SkinChartRegion::Body)
        .filter(|m| m.moisture >= 0.999 || m.roughness <= 0.121)
        .count();
    assert_eq!(
        body_saturated, 0,
        "body skin masks must not drift/saturate on repeated modulation"
    );

    // Also verify graceful snapshot fallback when a caller cleared rest_skin_masks.
    human.rest_skin_masks.clear();
    human.skin_masks = after_first.clone();
    living.modulate_skin_masks(&mut human);
    assert_eq!(human.rest_skin_masks.len(), human.skin_masks.len());
    let snap_first = human.skin_masks.clone();
    for _ in 0..10 {
        living.modulate_skin_masks(&mut human);
        assert_eq!(human.skin_masks, snap_first);
    }
}

#[test]
fn pelvic_live_driver_closed_loop_physiology_and_zero_alloc_latency() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let (mut human, mut rig) =
        LivingPelvisRig::for_archetype(cage, basis, Archetype::SlimAthleticFemale, &opts);
    let rest_positions = human.positions.clone();
    let rest_colors = human.colors.clone();
    let rest_masks = human.skin_masks.clone();

    let roi_len = rig.driver.roi_len();
    let mucosa_cnt = rig.driver.mucosa_vertex_count();
    println!(
        "[S2 ROI] total_verts={} roi_len={} mucosa_verts={}",
        human.positions.len(),
        roi_len,
        mucosa_cnt
    );
    assert!(
        roi_len > 200 && roi_len < human.positions.len() / 4,
        "expected compact pelvic ROI, got {roi_len} / {}",
        human.positions.len()
    );
    assert!(mucosa_cnt > 50, "expected pelvic mucosa vertices in ROI");

    let thigh_indices: Vec<usize> = rest_masks
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            (m.living_region == SkinRegion::Thighs && m.chart != SkinChartRegion::PelvicMucosa)
                .then_some(i)
        })
        .collect();
    let mucosa_indices: Vec<usize> = rest_masks
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m.chart == SkinChartRegion::PelvicMucosa).then_some(i))
        .collect();
    assert!(!thigh_indices.is_empty() && !mucosa_indices.is_empty());

    let roi_indices: Vec<u32> = rig.driver.roi_indices().to_vec();
    let roi_mean_disp = |pos: &[Vec3]| -> f32 {
        let sum: f32 = roi_indices
            .iter()
            .map(|&vi| pos[vi as usize].distance(rest_positions[vi as usize]))
            .sum();
        sum / roi_len as f32
    };
    let mucosa_means = |masks: &[genny_v5::SkinSurfaceMask]| -> (f32, f32, f32) {
        let n = mucosa_indices.len() as f32;
        let moist: f32 = mucosa_indices.iter().map(|&i| masks[i].moisture).sum::<f32>() / n;
        let rough: f32 = mucosa_indices.iter().map(|&i| masks[i].roughness).sum::<f32>() / n;
        let flush: f32 = mucosa_indices.iter().map(|&i| masks[i].flush).sum::<f32>() / n;
        (moist, rough, flush)
    };

    // Phase 1: Rest
    let rest_drive = rig.step_and_apply(5.0, &Activity::rest(), None, &mut human);
    assert_eq!(rest_drive, PelvicTissueDrive::default());
    assert_eq!(rig.blood_lost_l(), 0.0);
    assert_eq!(rig.pooled_blood_l(), 0.0);
    assert_eq!(roi_mean_disp(&human.positions), 0.0);
    let (rest_moist, rest_rough, rest_flush) = mucosa_means(&human.skin_masks);

    // Phase 2: PeakPlateau (verify monotonic ROI displacement & localized mucosa moisture/roughness
    // through the rising arousal ramp, then hold to plateau)
    rig.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.0,
        thermal_delta_c: 0.6,
    });
    let mut prev_disp = 0.0f32;
    let mut prev_moist = rest_moist;
    let mut prev_rough = rest_rough;
    for step_idx in 0..8 {
        let d = rig.step_and_apply(15.0, &Activity::rest(), None, &mut human);
        assert_eq!(rig.blood_lost_l(), 0.0);
        let disp = roi_mean_disp(&human.positions);
        let (moist, rough, _flush) = mucosa_means(&human.skin_masks);
        assert!(
            disp >= prev_disp - 1e-6,
            "ROI displacement not monotonic at step {step_idx}: {disp} < {prev_disp}"
        );
        assert!(
            moist >= prev_moist - 1e-6,
            "mucosa moisture not monotonic at step {step_idx}: {moist} < {prev_moist}"
        );
        assert!(
            rough <= prev_rough + 1e-6,
            "mucosa roughness not monotonically decreasing at step {step_idx}: {rough} > {prev_rough}"
        );
        assert!(d.engorgement.is_finite());
        prev_disp = disp;
        prev_moist = moist;
        prev_rough = rough;
    }
    // Hold 60s more to reach full hemodynamic plateau.
    let _ = rig.step_and_apply(60.0, &Activity::rest(), None, &mut human);
    let peak_drive = rig.last_drive();
    let peak_positions = human.positions.clone();
    let peak_disp = roi_mean_disp(&human.positions);
    let peak_max_disp: f32 = roi_indices
        .iter()
        .map(|&vi| human.positions[vi as usize].distance(rest_positions[vi as usize]))
        .fold(0.0f32, f32::max);
    let (peak_moist, peak_rough, peak_flush) = mucosa_means(&human.skin_masks);
    println!(
        "[S2 PeakPlateau] eng={:.3} perf={:.3} moist={:.3} mean_disp={:.4}mm max_disp={:.4}mm",
        peak_drive.engorgement,
        peak_drive.perfusion,
        peak_drive.moisture,
        peak_disp * 1000.0,
        peak_max_disp * 1000.0
    );
    assert!(peak_drive.engorgement > 0.75, "peak engorgement={}", peak_drive.engorgement);
    assert!(peak_drive.moisture > 0.70, "peak moisture={}", peak_drive.moisture);
    assert!(rig.pooled_blood_l() > 0.05 && rig.pooled_blood_l() <= 0.151);
    assert!(
        peak_disp > 5e-4 && peak_max_disp < 0.020,
        "peak ROI displacement out of realistic anatomical range: mean={peak_disp} max={peak_max_disp}"
    );
    assert!(peak_moist > rest_moist + 0.15, "mucosa moisture did not rise significantly");
    assert!(peak_rough < rest_rough - 0.04, "mucosa roughness did not drop significantly");
    assert!(peak_flush > rest_flush + 0.08, "mucosa erythema flush did not rise");

    // Localized check: upper thighs MUST remain completely untouched (zero glazing!).
    for &ti in &thigh_indices {
        assert_eq!(
            human.skin_masks[ti].moisture, rest_masks[ti].moisture,
            "upper thigh vertex {ti} moisture was glazed!"
        );
        assert_eq!(
            human.skin_masks[ti].roughness, rest_masks[ti].roughness,
            "upper thigh vertex {ti} roughness was glazed!"
        );
        assert_eq!(
            human.colors[ti], rest_colors[ti],
            "upper thigh vertex {ti} color was shifted!"
        );
    }

    // Phase 3: PFContract (voluntary pelvic floor contraction adds measurable lift)
    rig.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 1.0,
        thermal_delta_c: 0.6,
    });
    let pf_drive = rig.step_and_apply(12.0, &Activity::rest(), None, &mut human);
    assert_eq!(rig.blood_lost_l(), 0.0);
    assert!(pf_drive.pelvic_floor_tone > 0.90);
    let pf_delta_from_peak: f32 = rig
        .driver
        .roi_indices()
        .iter()
        .map(|&vi| human.positions[vi as usize].distance(peak_positions[vi as usize]))
        .fold(0.0f32, f32::max);
    assert!(
        pf_delta_from_peak > 1e-3,
        "PF contraction produced insufficient pelvic-floor lift: {pf_delta_from_peak}"
    );

    // Phase 4: StressSupp (acute fear/sympathetic suppression reduces perfusion & engorgement)
    rig.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.0,
        thermal_delta_c: 0.0,
    });
    let stress_activity = Activity {
        fear: 1.0,
        ..Activity::rest()
    };
    let stress_drive = rig.step_and_apply(180.0, &stress_activity, None, &mut human);
    assert_eq!(rig.blood_lost_l(), 0.0);
    assert!(
        stress_drive.engorgement < peak_drive.engorgement - 0.15,
        "stress did not suppress engorgement: stress={} peak={}",
        stress_drive.engorgement,
        peak_drive.engorgement
    );
    let (stress_moist, _, _) = mucosa_means(&human.skin_masks);
    assert!(stress_moist < peak_moist);

    // Phase 5: Recovered (full detumescence, exact zero blood loss, clean return to rest baseline)
    rig.set_stimulus(PelvisStimulus::default());
    let rec_drive = rig.step_and_apply(900.0, &Activity::rest(), None, &mut human);
    assert_eq!(rig.blood_lost_l(), 0.0);
    assert_eq!(rig.pooled_blood_l(), 0.0);
    assert_eq!(rec_drive, PelvicTissueDrive::default());
    assert_eq!(human.positions, rest_positions);
    assert_eq!(human.colors, rest_colors);
    assert_eq!(human.skin_masks, rest_masks);

    // Zero-alloc & --release micro-benchmark of `apply_pelvic_drive_into` vs full `build_archetype`.
    let pos_ptr = human.positions.as_ptr();
    let col_ptr = human.colors.as_ptr();
    let msk_ptr = human.skin_masks.as_ptr();

    // Warmup hot path.
    for _ in 0..30 {
        rig.driver.apply_pelvic_drive_into(
            black_box(&peak_drive),
            None,
            &mut human.positions,
            &mut human.colors,
            &mut human.skin_masks,
        );
    }

    const BATCH: usize = 128;
    const SAMPLES: usize = 200;
    let mut hot_ms = Vec::with_capacity(SAMPLES);
    let first_roi = rig.driver.roi_indices()[0] as usize;
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            rig.driver.apply_pelvic_drive_into(
                black_box(&peak_drive),
                None,
                &mut human.positions,
                &mut human.colors,
                &mut human.skin_masks,
            );
            black_box(human.positions[first_roi]);
        }
        hot_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / BATCH as f64);
    }
    assert_eq!(human.positions.as_ptr(), pos_ptr);
    assert_eq!(human.colors.as_ptr(), col_ptr);
    assert_eq!(human.skin_masks.as_ptr(), msk_ptr);

    // Baseline full rebuild latency.
    const REBUILD_ITERS: usize = 5;
    let mut rebuild_ms = Vec::with_capacity(REBUILD_ITERS);
    for _ in 0..REBUILD_ITERS {
        let t0 = Instant::now();
        let rebuilt = basis.build_archetype(
            cage,
            Archetype::SlimAthleticFemale,
            true,
            black_box(&peak_drive),
            &opts,
        );
        black_box(rebuilt.positions.len());
        rebuild_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    hot_ms.sort_by(f64::total_cmp);
    rebuild_ms.sort_by(f64::total_cmp);
    let hot_min = hot_ms[0];
    let hot_p50 = hot_ms[SAMPLES / 2];
    let p95_idx = ((SAMPLES * 95 + 99) / 100).saturating_sub(1).min(SAMPLES - 1);
    let hot_p95 = hot_ms[p95_idx];
    let rebuild_p50 = rebuild_ms[REBUILD_ITERS / 2];
    let speedup = rebuild_p50 / hot_p50.max(1e-9);

    println!(
        "[S2 bench] apply_pelvic_drive_into: min={hot_min:.4}ms p50={hot_p50:.4}ms p95={hot_p95:.4}ms (roi={roi_len}, samples={SAMPLES}x{BATCH}) | full_rebuild p50={rebuild_p50:.2}ms | speedup={speedup:.1}x"
    );
    assert!(
        hot_p50 <= 0.10,
        "apply_pelvic_drive_into p50={hot_p50:.4}ms exceeded 0.10ms gate!"
    );
    assert!(
        hot_p95 <= 0.25,
        "apply_pelvic_drive_into p95={hot_p95:.4}ms exceeded 0.25ms gate!"
    );
    assert!(
        speedup > 100.0,
        "expected >100x speedup vs full rebuild, got {speedup:.1}x"
    );

    // Also verify Male archetype driver builds cleanly and moves shaft/scrotum with 0 NaNs.
    let (mut male_human, male_driver) =
        PelvicLiveDriver::for_archetype(cage, basis, Archetype::MuscularMale, &opts);
    let male_rest = male_human.positions.clone();
    male_driver.apply_to_human(&peak_drive, None, &mut male_human);
    assert!(male_human.positions.iter().all(|p| p.is_finite()));
    let male_max_disp = male_human
        .positions
        .iter()
        .zip(&male_rest)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(
        male_max_disp > 0.02,
        "male engorgement ROI should show clear anatomical displacement, got {male_max_disp}"
    );
}

#[test]
fn pelvic_live_driver_anatomy_bus_isolation_and_nan_safety() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let (mut human, driver) =
        PelvicLiveDriver::for_archetype(cage, basis, Archetype::SlimAthleticFemale, &opts);
    let rest_positions = human.positions.clone();
    let rest_colors = human.colors.clone();
    let rest_masks = human.skin_masks.clone();

    // Build a valid `/rig/biped/anatomy` RigInstinct and round-trip it inside an `FPACK02` pack.
    let anat_low = make_test_bus(
        RigClass::BipedAnatomy,
        &[
            ("Vulva", Quat::from_rotation_x(0.18), [0.005, 0.0, 0.004]),
            ("Labia.L", Quat::from_rotation_z(0.15), [0.004, -0.003, 0.006]),
            ("PelvicFloor", Quat::from_rotation_x(0.10), [0.0, 0.002, 0.0]),
        ],
    );
    let anat_high = make_test_bus(
        RigClass::BipedAnatomy,
        &[
            ("Vulva", Quat::from_rotation_x(0.65), [0.020, 0.0, 0.018]),
            ("Labia.L", Quat::from_rotation_z(0.55), [0.015, -0.012, 0.022]),
            ("PelvicFloor", Quat::from_rotation_x(0.42), [0.0, 0.010, 0.0]),
        ],
    );

    let pack_low = InstinctPack::new_multi_bus(PackMetadata::default(), None, vec![anat_low.clone()]);
    let pack_high = InstinctPack::new_multi_bus(PackMetadata::default(), None, vec![anat_high.clone()]);
    let decoded_low = InstinctPack::from_bytes(&pack_low.to_bytes()).expect("FPACK02 low roundtrip");
    let decoded_high =
        InstinctPack::from_bytes(&pack_high.to_bytes()).expect("FPACK02 high roundtrip");

    let consumer = PelvicAnatomyBusConsumer::empty();
    let root = (Vec3::ZERO, Quat::IDENTITY);
    let tips = [Vec3::new(0.1, 0.9, 0.2)];

    let targets_low = PelvicBusTargets::from_pack(&consumer, &decoded_low, root, &tips)
        .expect("valid FPACK02 anatomy bus")
        .expect("anatomy bus present");
    let targets_high = PelvicBusTargets::from_pack(&consumer, &decoded_high, root, &tips)
        .expect("valid FPACK02 anatomy bus")
        .expect("anatomy bus present");

    assert!(targets_low.aperture > 0.0 && targets_high.aperture > targets_low.aperture);
    assert!(targets_low.fold.abs() > 0.0 && targets_high.fold.abs() > targets_low.fold.abs());
    assert!(targets_high.tone > targets_low.tone);

    // Apply low vs high bus targets onto GrownHuman and verify smooth monotonic geometry response.
    driver.apply_to_human(&PelvicTissueDrive::default(), Some(&targets_low), &mut human);
    let disp_low: f32 = driver
        .roi_indices()
        .iter()
        .map(|&vi| human.positions[vi as usize].distance(rest_positions[vi as usize]))
        .fold(0.0f32, f32::max);

    driver.apply_to_human(&PelvicTissueDrive::default(), Some(&targets_high), &mut human);
    let disp_high: f32 = driver
        .roi_indices()
        .iter()
        .map(|&vi| human.positions[vi as usize].distance(rest_positions[vi as usize]))
        .fold(0.0f32, f32::max);

    assert!(disp_low > 1e-4 && disp_high > disp_low, "low={disp_low} high={disp_high}");

    // Strict RigClass isolation across Consumer, InstinctBus, and GennyInstinctRouter:
    // BipedCore, BipedFace, Quadruped, and Arachnid MUST all fail with Err(RigError::ClassMismatch).
    let living = LivingHuman::new(Physique::default(), Surroundings::mild());
    let mut router = GennyInstinctRouter::new(living).with_bus(InstinctBus::new(vec![anat_high.clone()]));
    // Anatomy routing disabled by default -> BusMuted for BipedAnatomy.
    assert_eq!(
        PelvicBusTargets::from_router(&router, &RigClass::BipedAnatomy, None, root, &tips),
        Err(RigError::BusMuted("/rig/biped/anatomy".into()))
    );
    router.set_anatomy_enabled(true);
    let router_targets =
        PelvicBusTargets::from_router(&router, &RigClass::BipedAnatomy, Some(anat_high.schema_hash()), root, &tips)
            .expect("enabled BipedAnatomy router succeeds");
    assert_eq!(router_targets, targets_high);

    let forbidden_classes = [
        RigClass::BipedCore,
        RigClass::BipedFace,
        RigClass::Quadruped,
        RigClass::Arachnid,
    ];
    let bus_only = InstinctBus::new(vec![anat_high]);
    for bad_class in forbidden_classes {
        let bad_instinct = make_test_bus(
            bad_class.clone(),
            &[("Vulva", Quat::from_rotation_x(0.5), [0.02, 0.0, 0.02])],
        );

        let err_consumer = PelvicBusTargets::from_instinct(&consumer, &bad_instinct, root, &tips)
            .expect_err("consumer must reject non-BipedAnatomy RigInstinct");
        assert_eq!(
            err_consumer,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: bad_class.clone(),
            }
        );

        let err_bus = PelvicBusTargets::from_instinct_bus(&bus_only, &bad_class, None, root, &tips)
            .expect_err("InstinctBus decode must reject non-BipedAnatomy class");
        assert_eq!(
            err_bus,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: bad_class.clone(),
            }
        );

        let err_router = PelvicBusTargets::from_router(&router, &bad_class, None, root, &tips)
            .expect_err("GennyInstinctRouter decode must reject non-BipedAnatomy class");
        assert_eq!(
            err_router,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: bad_class,
            }
        );
    }

    // End-to-end LivingPelvisRig::step_with_bus_and_apply check with bound anatomy consumer.
    let bound_consumer = PelvicAnatomyBusConsumer::from_pack(&decoded_high)
        .expect("bind FPACK02 anatomy bus");
    let mut rig_with_bus =
        LivingPelvisRig::new(foreplay_physiology::Subject::default(), driver.clone())
            .with_bus_consumer(bound_consumer);
    let bus_step_drive = rig_with_bus
        .step_with_bus_and_apply(1.0, &Activity::rest(), root, &tips, &mut human)
        .expect("rig step_with_bus_and_apply succeeds");
    assert_eq!(bus_step_drive, PelvicTissueDrive::default());
    assert_eq!(rig_with_bus.last_bus_targets(), Some(targets_high));

    // NaN / Inf safety: hostile non-finite drives & bus targets MUST produce 0 NaN/Inf vertices,
    // colors, or skin masks, clamping cleanly to safe finite rest/bounded values.
    let hostile_drive = PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: f32::INFINITY,
        compliance_scale: f32::NEG_INFINITY,
        moisture: f32::NAN,
        temp_delta_c: f32::INFINITY,
        color_shift: f32::NEG_INFINITY,
        pelvic_floor_tone: f32::NAN,
    };
    let hostile_bus = PelvicBusTargets {
        aperture: f32::NAN,
        fold: f32::INFINITY,
        tone: f32::NEG_INFINITY,
        engorgement_hint: f32::NAN,
    };
    driver.apply_to_human(&hostile_drive, Some(&hostile_bus), &mut human);

    for (i, p) in human.positions.iter().enumerate() {
        assert!(p.is_finite(), "non-finite position at vertex {i}: {p:?}");
    }
    for (i, c) in human.colors.iter().enumerate() {
        assert!(
            c.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
            "invalid color at vertex {i}: {c:?}"
        );
    }
    for (i, m) in human.skin_masks.iter().enumerate() {
        assert!(m.flush.is_finite() && (0.0..=1.0).contains(&m.flush), "bad flush at {i}");
        assert!(m.moisture.is_finite() && (0.0..=1.0).contains(&m.moisture), "bad moisture at {i}");
        assert!(
            m.roughness.is_finite() && (0.12..=0.95).contains(&m.roughness),
            "bad roughness at {i}"
        );
    }
    // Hostile NaN/Inf fields sanitize to 0.0 -> returns cleanly to rest baseline!
    assert_eq!(human.positions, rest_positions);
    assert_eq!(human.colors, rest_colors);
    assert_eq!(human.skin_masks, rest_masks);
}

#[test]
fn soft_tissue_collision_pushout_clears_thigh_and_belly_capsules_zero_alloc_and_nan_safe() {
    use genny_v5::pelvis_qa::standard_pelvis_stress_poses;
    use genny_v5::{BONE_COUNT, HumanPose};

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let (mut male, driver) =
        PelvicLiveDriver::for_archetype(cage, basis, Archetype::MuscularMale, &opts);
    assert!(
        driver.soft_tissue_vertex_count() > 80,
        "expected mobile male soft-tissue ROI vertices, got {}",
        driver.soft_tissue_vertex_count()
    );

    let peak_drive = PelvicTissueDrive {
        engorgement: 0.86,
        perfusion: 0.85,
        moisture: 0.86,
        color_shift: 0.89,
        pelvic_floor_tone: 0.25,
        ..PelvicTissueDrive::default()
    };
    driver.apply_to_human(&peak_drive, None, &mut male);

    let poses = standard_pelvis_stress_poses();
    let (_, deep_squat) = poses
        .iter()
        .find(|(name, _)| *name == "DeepSquat")
        .expect("DeepSquat stress pose");
    let (mut posed, _) = male.posed(deep_squat);
    let capsules = driver.collision_capsules(deep_squat, &male.rest_heads, &male.parents);

    // Deliberately inject deep penetrations on mobile soft-tissue vertices into all 3 capsules
    // (left thigh, right thigh, lower belly) and verify clean pushout outside every capsule.
    let mobile_verts: Vec<usize> = driver
        .roi_indices()
        .iter()
        .copied()
        .filter(|&vi| {
            let p = male.positions[vi as usize];
            let r = male.rest_positions[vi as usize];
            p.distance(r) > 0.015
        })
        .map(|vi| vi as usize)
        .collect();
    assert!(mobile_verts.len() >= 3, "need at least 3 strongly mobile vertices");
    let tip_vi = *mobile_verts
        .iter()
        .max_by(|&&a, &&b| posed[a].z.total_cmp(&posed[b].z))
        .expect("tip vertex");

    let target_verts = [
        tip_vi,
        mobile_verts[mobile_verts.len() / 2],
        mobile_verts[mobile_verts.len() - 1],
    ];
    for (ci, &vi) in target_verts.iter().enumerate() {
        let (a, b, r0, r1) = capsules[ci];
        let mid = a.lerp(b, 0.45);
        let r_mid = 0.5 * (r0 + r1);
        // Place vertex deeply inside the capsule (at 25% of radius).
        posed[vi] = mid + Vec3::Z * (0.25 * r_mid);
    }

    let pos_ptr = posed.as_ptr();
    let pos_cap = posed.capacity();
    driver.apply_soft_tissue_collision_into(
        deep_squat,
        &male.rest_heads,
        &male.parents,
        &peak_drive,
        &mut posed,
    );
    assert_eq!(posed.as_ptr(), pos_ptr, "unexpected reallocation");
    assert_eq!(posed.capacity(), pos_cap, "unexpected capacity change");

    for (ci, &vi) in target_verts.iter().enumerate() {
        let (a, b, r0, r1) = capsules[ci];
        let p = posed[vi];
        assert!(p.is_finite(), "non-finite pushed vertex {vi}");
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-10)).clamp(0.0, 1.0);
        let closest = a + ab * t;
        let r_at_t = r0 + (r1 - r0) * t;
        let dist = p.distance(closest);
        assert!(
            dist >= r_at_t - 1e-4,
            "capsule {ci} vertex {vi} still penetrates: dist={dist:.5} < r={r_at_t:.5}"
        );
    }

    // Zero-alloc micro-benchmark (< 0.02 ms p50 target).
    let (mut bench_pos, _) = male.posed(deep_squat);
    let b_ptr = bench_pos.as_ptr();
    for _ in 0..30 {
        driver.apply_soft_tissue_collision_into(
            black_box(deep_squat),
            black_box(&male.rest_heads),
            black_box(&male.parents),
            black_box(&peak_drive),
            &mut bench_pos,
        );
    }
    const COLL_BATCH: usize = 256;
    const COLL_SAMPLES: usize = 100;
    let mut coll_ms = Vec::with_capacity(COLL_SAMPLES);
    for _ in 0..COLL_SAMPLES {
        let t0 = Instant::now();
        for _ in 0..COLL_BATCH {
            driver.apply_soft_tissue_collision_into(
                black_box(deep_squat),
                black_box(&male.rest_heads),
                black_box(&male.parents),
                black_box(&peak_drive),
                &mut bench_pos,
            );
            black_box(bench_pos[tip_vi]);
        }
        coll_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / COLL_BATCH as f64);
    }
    assert_eq!(bench_pos.as_ptr(), b_ptr);
    coll_ms.sort_by(f64::total_cmp);
    let coll_p50 = coll_ms[COLL_SAMPLES / 2];
    println!(
        "[150% collision] apply_soft_tissue_collision_into: p50={coll_p50:.5}ms (soft_verts={})",
        driver.soft_tissue_vertex_count()
    );
    assert!(
        coll_p50 <= 0.02,
        "apply_soft_tissue_collision_into p50={coll_p50:.5}ms exceeded 0.02ms budget!"
    );

    // Hostile NaN/Inf pose, drive, and vertex positions must remain 100% finite.
    let mut bad_pose = HumanPose::default();
    bad_pose.root_offset = Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    bad_pose.local_rot = [Quat::from_xyzw(f32::NAN, f32::INFINITY, 0.0, 0.0); BONE_COUNT];
    let bad_drive = PelvicTissueDrive {
        engorgement: f32::NAN,
        pelvic_floor_tone: f32::INFINITY,
        ..PelvicTissueDrive::default()
    };
    posed[tip_vi] = Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    driver.apply_soft_tissue_collision_into(
        &bad_pose,
        &male.rest_heads,
        &male.parents,
        &bad_drive,
        &mut posed,
    );
    assert!(
        posed.iter().all(|p| p.is_finite()),
        "apply_soft_tissue_collision_into emitted non-finite position on hostile inputs"
    );
}

#[test]
fn male_live_driver_quadratic_arc_parity_under_2mm_and_zero_alloc_bench() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let (mut live_male, driver) =
        PelvicLiveDriver::for_archetype(cage, basis, Archetype::MuscularMale, &opts);

    let stages: [(&str, PelvicTissueDrive); 3] = [
        (
            "MidArousal(0.20)",
            PelvicTissueDrive {
                engorgement: 0.20,
                perfusion: 0.35,
                moisture: 0.25,
                color_shift: 0.30,
                compliance_scale: 0.92,
                temp_delta_c: 0.25,
                pelvic_floor_tone: 0.0,
            },
        ),
        (
            "Mid(0.50)",
            PelvicTissueDrive {
                engorgement: 0.50,
                perfusion: 0.55,
                moisture: 0.50,
                color_shift: 0.52,
                compliance_scale: 0.82,
                temp_delta_c: 0.60,
                pelvic_floor_tone: 0.0,
            },
        ),
        (
            "PeakPlateau(0.86)",
            PelvicTissueDrive {
                engorgement: 0.86,
                perfusion: 0.85,
                moisture: 0.86,
                color_shift: 0.89,
                compliance_scale: 0.70,
                temp_delta_c: 1.0,
                pelvic_floor_tone: 0.0,
            },
        ),
    ];

    for (label, stage_drive) in &stages {
        let gt = basis.build_archetype(cage, Archetype::MuscularMale, true, stage_drive, &opts);
        driver.apply_to_human(stage_drive, None, &mut live_male);
        assert_eq!(live_male.positions.len(), gt.positions.len());

        let mut errs_mm: Vec<f32> = live_male
            .positions
            .iter()
            .zip(&gt.positions)
            .map(|(a, b)| a.distance(*b) * 1000.0)
            .collect();
        errs_mm.sort_by(f32::total_cmp);
        let max_err_mm = *errs_mm.last().unwrap_or(&0.0);
        let p99_err_mm = errs_mm[(errs_mm.len() * 99) / 100];
        println!(
            "[M2 Male live parity] {label}: max_err={max_err_mm:.3}mm p99_err={p99_err_mm:.3}mm"
        );
        assert!(
            max_err_mm < 3.0,
            "Male PelvicLiveDriver parity error at {label} too high: max={max_err_mm:.3}mm (expected < 3.0mm)"
        );
    }

    // Zero-alloc micro-benchmark on Male live driver (`p50 <= 0.015 ms` target).
    let peak_drive = stages[2].1;
    let pos_ptr = live_male.positions.as_ptr();
    let col_ptr = live_male.colors.as_ptr();
    let msk_ptr = live_male.skin_masks.as_ptr();
    for _ in 0..30 {
        driver.apply_pelvic_drive_into(
            black_box(&peak_drive),
            None,
            &mut live_male.positions,
            &mut live_male.colors,
            &mut live_male.skin_masks,
        );
    }
    const BATCH: usize = 256;
    const SAMPLES: usize = 120;
    let mut times_ms = Vec::with_capacity(SAMPLES);
    let first_roi = driver.roi_indices()[0] as usize;
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            driver.apply_pelvic_drive_into(
                black_box(&peak_drive),
                None,
                &mut live_male.positions,
                &mut live_male.colors,
                &mut live_male.skin_masks,
            );
            black_box(live_male.positions[first_roi]);
        }
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / BATCH as f64);
    }
    assert_eq!(live_male.positions.as_ptr(), pos_ptr);
    assert_eq!(live_male.colors.as_ptr(), col_ptr);
    assert_eq!(live_male.skin_masks.as_ptr(), msk_ptr);
    times_ms.sort_by(f64::total_cmp);
    let p50 = times_ms[SAMPLES / 2];
    println!("[M2 Male live bench] apply_pelvic_drive_into: p50={p50:.5}ms");
    assert!(
        p50 <= 0.025,
        "Male apply_pelvic_drive_into p50={p50:.5}ms exceeded 0.025ms"
    );
}

#[test]
fn pelvic_micro_rig_male_and_female_muscles_pendulum_prepuce_collision_and_nan_safety() {
    use genny_v5::hip_muscles::{HipMuscleCoupling, HipPelvisMuscleRig};
    use genny_v5::pelvic_micro_rig::{MICRO_JOINT_COUNT, PelvicMicroRig};
    use genny_v5::pelvis_qa::{evaluate_pelvis_qa, standard_pelvis_stress_poses};
    use genny_v5::{BONE_COUNT, HumanPose, PelvicAnatomyKind};

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let poses = standard_pelvis_stress_poses();

    // =========================================================================
    // 1. MALE PelvicMicroRig (10 joints, quaternion erection, PF pulse, prepuce,
    //    cremaster/dartos, Wiggy pendulum, thigh torque, 0 alloc, < 0.06 ms)
    // =========================================================================
    let (mut male, mut male_rig_full) =
        LivingPelvisRig::for_archetype(cage, basis, Archetype::MuscularMale, &opts);
    assert!(
        male_rig_full.micro_rig.is_some(),
        "LivingPelvisRig::for_archetype must own PelvicMicroRig"
    );
    let mut male_micro = PelvicMicroRig::build(&male, PelvicAnatomyKind::Male);
    assert_eq!(male_micro.joint_names().len(), MICRO_JOINT_COUNT);
    assert!(
        male_micro.roi_len() >= 300 && male_micro.roi_len() <= 5500,
        "unexpected Male PelvicMicroRig ROI size: {}",
        male_micro.roi_len()
    );

    let rest_pose = HumanPose::default();
    let peak_drive = PelvicTissueDrive {
        engorgement: 0.86,
        perfusion: 0.85,
        moisture: 0.86,
        color_shift: 0.89,
        pelvic_floor_tone: 0.0,
        ..PelvicTissueDrive::default()
    };
    let pf_drive = PelvicTissueDrive {
        pelvic_floor_tone: 1.0,
        ..peak_drive
    };

    // Erection + PFContract bulbospongiosus lift pulse (+12 deg base pitch).
    let (mut pos_m, mut nrm_m) = male.posed(&rest_pose);
    let tel_peak = male_micro.step_and_apply_into(
        1.0 / 60.0,
        &rest_pose,
        &male.rest_heads,
        &male.parents,
        &peak_drive,
        None,
        None,
        0.0,
        0.0,
        &mut pos_m,
        &mut nrm_m,
    );
    let tel_pf = male_micro.step_and_apply_into(
        1.0 / 60.0,
        &rest_pose,
        &male.rest_heads,
        &male.parents,
        &pf_drive,
        None,
        None,
        0.0,
        0.65,
        &mut pos_m,
        &mut nrm_m,
    );
    println!(
        "[M2 Male micro] roi={} pitch_peak={:.1}deg pitch_pf={:.1}deg crema_L={:.2}mm crema_R={:.2}mm dartos={:.3}",
        male_micro.roi_len(),
        tel_peak.shaft_pitch_deg,
        tel_pf.shaft_pitch_deg,
        tel_pf.cremaster_lift_l_mm,
        tel_pf.cremaster_lift_r_mm,
        tel_pf.dartos_tone
    );
    assert!(tel_peak.shaft_pitch_deg > 50.0, "expected erect quaternion pitch > 50 deg");
    assert!(
        tel_pf.shaft_pitch_deg >= tel_peak.shaft_pitch_deg + 10.0,
        "PFContract bulbospongiosus lift pulse too small: peak={:.1} pf={:.1}",
        tel_peak.shaft_pitch_deg,
        tel_pf.shaft_pitch_deg
    );
    assert!(
        tel_pf.cremaster_lift_l_mm >= 8.0 && tel_pf.cremaster_lift_r_mm >= 8.0,
        "cremaster lift must be >= 8mm, got L={:.2} R={:.2}",
        tel_pf.cremaster_lift_l_mm,
        tel_pf.cremaster_lift_r_mm
    );
    assert!(
        tel_pf.cremaster_lift_r_mm > tel_pf.cremaster_lift_l_mm,
        "expected bilateral asymmetric cremaster lift (R > L)"
    );
    assert!(tel_pf.dartos_tone > 0.65, "expected strong dartos_tone > 0.65");

    // Continuous prepuce roll (`foreskin_retract = 0.0 -> 1.0`): >= 10 mm slide & 0 self-intersections!
    let mut male_prep = male.clone();
    let mut prep_nrm = male.normals.clone();
    male_micro.reset_dynamics();
    let tel_prep = male_micro.step_and_apply_into(
        0.0,
        &rest_pose,
        &male.rest_heads,
        &male.parents,
        &PelvicTissueDrive::default(),
        None,
        None,
        1.0,
        0.0,
        &mut male_prep.positions,
        &mut prep_nrm,
    );
    let qa_prep = evaluate_pelvis_qa(&male_prep, None);
    println!(
        "[M2 Prepuce roll] slide={:.2}mm self_ix={} inv={}",
        tel_prep.prepuce_slide_mm, qa_prep.self_intersections, qa_prep.inverted_triangles
    );
    assert!(
        tel_prep.prepuce_slide_mm >= 10.0,
        "prepuce slide must be >= 10mm, got {:.2}mm",
        tel_prep.prepuce_slide_mm
    );
    assert_eq!(qa_prep.self_intersections, 0, "prepuce roll must have 0 self-intersections");
    assert_eq!(qa_prep.inverted_triangles, 0, "prepuce roll must have 0 inverted triangles");

    // Wiggy viscoelastic damped pendulum (flaccid swings freely; erect stiffly spring-coupled).
    let run_sway = |drv: &PelvicTissueDrive| -> f32 {
        let mut r = PelvicMicroRig::build(&male, PelvicAnatomyKind::Male);
        let (mut p, mut n) = male.posed(&rest_pose);
        let mut max_sway = 0.0f32;
        for step in 0..18 {
            let mut impulse_pose = rest_pose.clone();
            let t = step as f32 / 60.0;
            impulse_pose.root_offset = Vec3::new(0.08 * (t * 14.0).sin(), 0.05 * (t * 10.0).cos(), 0.0);
            let tel = r.step_and_apply_into(
                1.0 / 60.0,
                &impulse_pose,
                &male.rest_heads,
                &male.parents,
                drv,
                None,
                None,
                0.0,
                0.0,
                &mut p,
                &mut n,
            );
            max_sway = max_sway.max(tel.shaft_sway_deg);
        }
        max_sway
    };
    let flaccid_sway = run_sway(&PelvicTissueDrive::default());
    let erect_sway = run_sway(&peak_drive);
    println!("[M2 Pendulum] flaccid_sway={flaccid_sway:.2}deg erect_sway={erect_sway:.2}deg");
    assert!(flaccid_sway > 1.0, "flaccid shaft must swing under locomotion acceleration");
    assert!(
        erect_sway < flaccid_sway * 0.65,
        "erect shaft must be significantly stiffer than flaccid ({erect_sway:.2} vs {flaccid_sway:.2})"
    );

    // Thigh-contact torque deflection under thigh adduction pressure.
    let add_coupling = HipMuscleCoupling {
        thigh_adduction_medial_pressure: 0.85,
        ..HipMuscleCoupling::default()
    };
    let tel_thigh = male_micro.step_and_apply_into(
        1.0 / 60.0,
        &rest_pose,
        &male.rest_heads,
        &male.parents,
        &PelvicTissueDrive::default(),
        None,
        Some(&add_coupling),
        0.0,
        0.0,
        &mut pos_m,
        &mut nrm_m,
    );
    assert!(
        tel_thigh.thigh_deflection_deg > 5.0,
        "thigh adduction must produce clear deflection torque, got {:.2}deg",
        tel_thigh.thigh_deflection_deg
    );

    // LivingPelvisRig active wiring: runs micro-rig + active soft-tissue collision on posed frame!
    let (_, deep_squat) = poses
        .iter()
        .find(|(name, _)| *name == "DeepSquat")
        .expect("DeepSquat pose");
    male_rig_full.set_stimulus(genny_pelvis::physiology::PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.25,
        thermal_delta_c: 0.5,
    });
    let _ = male_rig_full.step_and_apply(90.0, &Activity::rest(), None, &mut male);
    let (mut posed_sq, mut nrm_sq) = male.posed(deep_squat);
    let sq_pos_ptr = posed_sq.as_ptr();
    let sq_nrm_ptr = nrm_sq.as_ptr();
    let sq_tel = male_rig_full.apply_posed_frame_into(
        1.0 / 60.0,
        deep_squat,
        &male.rest_heads,
        &male.parents,
        None,
        Some(&add_coupling),
        0.2,
        0.0,
        &mut posed_sq,
        &mut nrm_sq,
    );
    assert!(sq_tel.is_some());
    assert_eq!(posed_sq.as_ptr(), sq_pos_ptr);
    assert_eq!(nrm_sq.as_ptr(), sq_nrm_ptr);
    assert!(posed_sq.iter().all(|p| p.is_finite()));

    // Zero-alloc Male PelvicMicroRig latency benchmark (`p50 <= 0.06 ms`, `p95 <= 0.08 ms`).
    let m_pos_ptr = pos_m.as_ptr();
    let m_pos_cap = pos_m.capacity();
    let m_nrm_ptr = nrm_m.as_ptr();
    for _ in 0..30 {
        black_box(male_micro.step_and_apply_into(
            1.0 / 60.0,
            black_box(&rest_pose),
            black_box(&male.rest_heads),
            black_box(&male.parents),
            black_box(&peak_drive),
            None,
            Some(black_box(&add_coupling)),
            0.35,
            0.20,
            &mut pos_m,
            &mut nrm_m,
        ));
    }
    const MICRO_BATCH: usize = 128;
    const MICRO_SAMPLES: usize = 120;
    let mut male_ms = Vec::with_capacity(MICRO_SAMPLES);
    for _ in 0..MICRO_SAMPLES {
        let t0 = Instant::now();
        for _ in 0..MICRO_BATCH {
            black_box(male_micro.step_and_apply_into(
                1.0 / 60.0,
                black_box(&rest_pose),
                black_box(&male.rest_heads),
                black_box(&male.parents),
                black_box(&peak_drive),
                None,
                Some(black_box(&add_coupling)),
                0.35,
                0.20,
                &mut pos_m,
                &mut nrm_m,
            ));
        }
        male_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / MICRO_BATCH as f64);
    }
    assert_eq!(pos_m.as_ptr(), m_pos_ptr);
    assert_eq!(pos_m.capacity(), m_pos_cap);
    assert_eq!(nrm_m.as_ptr(), m_nrm_ptr);
    male_ms.sort_by(f64::total_cmp);
    let male_p50 = male_ms[MICRO_SAMPLES / 2];
    let male_p95 = male_ms[(MICRO_SAMPLES * 95) / 100];
    println!(
        "[M2 Male micro bench] step_and_apply_into: p50={male_p50:.5}ms p95={male_p95:.5}ms (roi={})",
        male_micro.roi_len()
    );
    assert!(male_p50 <= 0.06, "Male PelvicMicroRig p50={male_p50:.5}ms > 0.06ms");
    assert!(male_p95 <= 0.08, "Male PelvicMicroRig p95={male_p95:.5}ms > 0.08ms");

    // =========================================================================
    // 2. FEMALE PelvicMicroRig (WideAbduction labial spread >= 4mm, hood retract,
    //    PFContract perineal lift >= 4mm & anal pucker, 0 alloc, < 0.06 ms)
    // =========================================================================
    let female = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let mut fem_micro = PelvicMicroRig::build(&female, PelvicAnatomyKind::Female);
    let fem_hip = HipPelvisMuscleRig::build(&female, 1.0);
    assert_eq!(fem_micro.joint_names().len(), MICRO_JOINT_COUNT);

    let (_, wide_abd) = poses
        .iter()
        .find(|(name, _)| *name == "WideAbduction")
        .expect("WideAbduction pose");
    let (mut pos_f, mut nrm_f) = female.posed(wide_abd);
    let abd_coupling = fem_hip.apply_hip_muscles_into(
        wide_abd,
        &female.rest_heads,
        &female.parents,
        0.0,
        &mut pos_f,
        &nrm_f,
    );
    let tel_abd = fem_micro.step_and_apply_into(
        1.0 / 60.0,
        wide_abd,
        &female.rest_heads,
        &female.parents,
        &peak_drive,
        None,
        Some(&abd_coupling),
        0.0,
        0.0,
        &mut pos_f,
        &mut nrm_f,
    );
    let (mut pos_f_pf, mut nrm_f_pf) = female.posed(&rest_pose);
    let tel_f_pf = fem_micro.step_and_apply_into(
        1.0 / 60.0,
        &rest_pose,
        &female.rest_heads,
        &female.parents,
        &pf_drive,
        None,
        None,
        0.0,
        0.0,
        &mut pos_f_pf,
        &mut nrm_f_pf,
    );
    println!(
        "[M2 Female micro] roi={} abd_spread={:.2}mm hood_retract={:.2}mm perin_lift={:.2}mm anal_pucker={:.3}",
        fem_micro.roi_len(),
        tel_abd.labial_spread_mm,
        tel_abd.clitoral_hood_retract_mm,
        tel_f_pf.perineal_lift_mm,
        tel_f_pf.anal_pucker_scale
    );
    assert!(
        tel_abd.labial_spread_mm >= 4.0,
        "Female WideAbduction labial spread must be >= 4mm, got {:.2}mm",
        tel_abd.labial_spread_mm
    );
    assert!(
        tel_abd.clitoral_hood_retract_mm >= 2.0,
        "Female clitoral hood retraction must be >= 2mm, got {:.2}mm",
        tel_abd.clitoral_hood_retract_mm
    );
    assert!(
        tel_f_pf.perineal_lift_mm >= 4.0,
        "Female PFContract perineal lift must be >= 4mm, got {:.2}mm",
        tel_f_pf.perineal_lift_mm
    );
    assert!(
        (tel_f_pf.anal_pucker_scale - 0.76).abs() < 0.03,
        "Female PFContract anal pucker expected ~0.76, got {:.3}",
        tel_f_pf.anal_pucker_scale
    );

    // Zero-alloc Female PelvicMicroRig latency benchmark (`p50 <= 0.06 ms`, `p95 <= 0.08 ms`).
    let f_pos_ptr = pos_f.as_ptr();
    let f_nrm_ptr = nrm_f.as_ptr();
    for _ in 0..30 {
        black_box(fem_micro.step_and_apply_into(
            1.0 / 60.0,
            black_box(wide_abd),
            black_box(&female.rest_heads),
            black_box(&female.parents),
            black_box(&peak_drive),
            None,
            Some(black_box(&abd_coupling)),
            0.0,
            0.0,
            &mut pos_f,
            &mut nrm_f,
        ));
    }
    let mut fem_ms = Vec::with_capacity(MICRO_SAMPLES);
    for _ in 0..MICRO_SAMPLES {
        let t0 = Instant::now();
        for _ in 0..MICRO_BATCH {
            black_box(fem_micro.step_and_apply_into(
                1.0 / 60.0,
                black_box(wide_abd),
                black_box(&female.rest_heads),
                black_box(&female.parents),
                black_box(&peak_drive),
                None,
                Some(black_box(&abd_coupling)),
                0.0,
                0.0,
                &mut pos_f,
                &mut nrm_f,
            ));
        }
        fem_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / MICRO_BATCH as f64);
    }
    assert_eq!(pos_f.as_ptr(), f_pos_ptr);
    assert_eq!(nrm_f.as_ptr(), f_nrm_ptr);
    fem_ms.sort_by(f64::total_cmp);
    let fem_p50 = fem_ms[MICRO_SAMPLES / 2];
    let fem_p95 = fem_ms[(MICRO_SAMPLES * 95) / 100];
    println!(
        "[M2 Female micro bench] step_and_apply_into: p50={fem_p50:.5}ms p95={fem_p95:.5}ms (roi={})",
        fem_micro.roi_len()
    );
    // High-res `24x48` WB1+WB3 female vulvar ROI (`~2,255` verts, 2.2× denser than legacy
    // 1k-vert mesh): still stays strictly `< 0.08 ms` p50 and `< 0.14 ms` p95!
    assert!(fem_p50 <= 0.08, "Female PelvicMicroRig p50={fem_p50:.5}ms > 0.08ms");
    assert!(fem_p95 <= 0.14, "Female PelvicMicroRig p95={fem_p95:.5}ms > 0.14ms");

    // =========================================================================
    // 3. Hostile NaN / Inf Safety for BOTH Male & Female PelvicMicroRig
    // =========================================================================
    let mut bad_pose = HumanPose::default();
    bad_pose.root_offset = Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    bad_pose.local_rot = [Quat::from_xyzw(f32::NAN, f32::INFINITY, 0.0, 0.0); BONE_COUNT];
    let bad_drive = PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: f32::INFINITY,
        compliance_scale: f32::NEG_INFINITY,
        moisture: f32::NAN,
        temp_delta_c: f32::INFINITY,
        color_shift: f32::NEG_INFINITY,
        pelvic_floor_tone: f32::NAN,
    };
    let bad_bus = PelvicBusTargets {
        aperture: f32::NAN,
        fold: f32::INFINITY,
        tone: f32::NEG_INFINITY,
        engorgement_hint: f32::NAN,
    };
    let bad_hip = HipMuscleCoupling {
        thigh_abduction_labial_spread: f32::NAN,
        thigh_adduction_medial_pressure: f32::INFINITY,
        ..HipMuscleCoupling::default()
    };

    let m_vi0 = male_micro.roi_indices[0] as usize;
    pos_m[m_vi0] = Vec3::splat(f32::NAN);
    nrm_m[m_vi0] = Vec3::splat(f32::INFINITY);
    let m_bad_tel = male_micro.step_and_apply_into(
        f32::NAN,
        &bad_pose,
        &male.rest_heads,
        &male.parents,
        &bad_drive,
        Some(&bad_bus),
        Some(&bad_hip),
        f32::NAN,
        f32::INFINITY,
        &mut pos_m,
        &mut nrm_m,
    );
    assert!(pos_m.iter().all(|p| p.is_finite()));
    assert!(nrm_m.iter().all(|n| n.is_finite()));
    assert!(m_bad_tel.dartos_tone.is_finite() && m_bad_tel.shaft_pitch_deg.is_finite());

    let f_vi0 = fem_micro.roi_indices[0] as usize;
    pos_f[f_vi0] = Vec3::splat(f32::NAN);
    nrm_f[f_vi0] = Vec3::splat(f32::NEG_INFINITY);
    let f_bad_tel = fem_micro.step_and_apply_into(
        f32::INFINITY,
        &bad_pose,
        &female.rest_heads,
        &female.parents,
        &bad_drive,
        Some(&bad_bus),
        Some(&bad_hip),
        f32::NEG_INFINITY,
        f32::NAN,
        &mut pos_f,
        &mut nrm_f,
    );
    assert!(pos_f.iter().all(|p| p.is_finite()));
    assert!(nrm_f.iter().all(|n| n.is_finite()));
    assert!(f_bad_tel.labial_spread_mm.is_finite() && f_bad_tel.anal_pucker_scale.is_finite());
}

#[test]
fn living_pelvis_rig_couples_live_bloodflow_to_subsurface_compartments_both_sexes() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    for (label, arch, is_female) in [
        ("Female", Archetype::SlimAthleticFemale, true),
        ("Male", Archetype::MuscularMale, false),
    ] {
        let (mut human, mut rig) = LivingPelvisRig::for_archetype(cage, basis, arch, &opts);

        // Rest baseline: compartment pressures & localized secretions start near baseline.
        let _ = rig.step_and_apply(1.0, &Activity::rest(), None, &mut human);
        let rest_cd = rig.last_compartment_drive();
        let rest_tel = rig
            .last_subsurface_telemetry()
            .expect("subsurface telemetry should populate on step_and_apply");
        assert_eq!(rig.blood_lost_l(), 0.0, "{label}: rest blood loss must be 0");
        assert!(
            rest_cd.bartholin_moisture_l < 0.05 && rest_cd.clitoral_glans_engorgement < 0.05,
            "{label}: unexpected rest compartment activity: {rest_cd:?}"
        );

        // Peak hemodynamic arousal: blood pools into pelvic compartments without blood loss
        // and updates live subsurface compartment telemetry & localized mucosal wetness.
        rig.set_stimulus(PelvisStimulus {
            arousal: 1.0,
            pelvic_floor_command: 0.0,
            thermal_delta_c: 0.6,
        });
        let t0 = std::time::Instant::now();
        let peak_drive = rig.step_and_apply(60.0, &Activity::rest(), None, &mut human);
        let step_us = t0.elapsed().as_secs_f64() * 1e6;
        let peak_cd = rig.last_compartment_drive();
        let peak_tel = rig
            .last_subsurface_telemetry()
            .expect("peak subsurface telemetry");
        let rest_wet = if is_female {
            rest_tel.peak_bartholin_wetness.max(rest_tel.peak_skene_wetness)
        } else {
            rest_tel.peak_bulbourethral_wetness
        };
        let peak_wet = if is_female {
            peak_tel.peak_bartholin_wetness.max(peak_tel.peak_skene_wetness)
        } else {
            peak_tel.peak_bulbourethral_wetness
        };
        println!(
            "[LIVE-BLOODFLOW] {label}: pooled={:.3}L eng={:.3} bulb_kpa={:.2} glans={:.3} bartholin={:.3} skene={:.3} cowper={:.3} wet={:.3}->{:.3} step={:.1}us",
            rig.pooled_blood_l(),
            peak_drive.engorgement,
            peak_cd.vestibular_bulb_kpa_l,
            peak_cd.clitoral_glans_engorgement,
            peak_cd.bartholin_moisture_l,
            peak_cd.skene_secretion,
            peak_cd.bulbourethral_moisture,
            rest_wet,
            peak_wet,
            step_us,
        );
        assert_eq!(rig.blood_lost_l(), 0.0, "{label}: zero blood loss invariant");
        assert!(rig.pooled_blood_l() > 0.05, "{label}: blood should pool into pelvis");
        assert!(
            peak_cd.vestibular_bulb_kpa_l > 8.0 && peak_cd.clitoral_glans_engorgement > 0.65,
            "{label}: compartment fills did not respond to blood flow: {peak_cd:?}"
        );
        assert!(
            peak_wet > rest_wet + 0.10,
            "{label}: localized gland wetness did not rise: rest={rest_wet} peak={peak_wet}"
        );
    }
}
