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
    let tip_vi = driver
        .roi_indices()
        .iter()
        .copied()
        .max_by(|&a, &b| posed[a as usize].z.total_cmp(&posed[b as usize].z))
        .expect("tip vertex") as usize;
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
