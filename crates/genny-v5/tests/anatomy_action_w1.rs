// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_motion::instinct::axes;
use foreplay_motion::rig_instinct::{RigChannel, RigClass, RigError};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::anatomy_action::{
    ANATOMY_CHANNEL_COUNT, ANATOMY_CHANNEL_NAMES, AnatomyActionController, AnatomyBusChannels,
    AnatomyChannelId, build_default_anatomy_instinct_schema,
};
use genny_v5::pelvis_qa::standard_pelvis_stress_poses;
use genny_v5::{
    AnatomyActionId, AnatomyActionInputs, Archetype, BaseCage, BuildOptions, GennyV5Basis,
    HumanPose, LivingPelvisRig, PelvicAnatomyKind, PelvicLiveDriver, PelvicMicroRig,
};

#[test]
fn anatomy_action_schema_and_rig_class_isolation_zero_mutation() {
    let expected_names = [
        "bulbospongiosus",
        "ischiocavernosus",
        "levator_ani",
        "anal_sphincter",
        "cremaster_l",
        "cremaster_r",
        "dartos_tone",
        "labial_spread",
        "hood_retraction",
        "canal_open",
        "anus_pucker",
        "hydrostatic_fill",
        "moisture",
        "bone_restore",
    ];
    assert_eq!(ANATOMY_CHANNEL_COUNT, expected_names.len());
    assert_eq!(ANATOMY_CHANNEL_NAMES, expected_names);

    let schema = build_default_anatomy_instinct_schema();
    assert!(schema.is_valid(), "default anatomy schema must be valid");
    assert_eq!(schema.rig_class, RigClass::BipedAnatomy);
    assert_eq!(schema.namespace, "/rig/biped/anatomy");
    assert_eq!(schema.channels.len(), ANATOMY_CHANNEL_COUNT);
    for (ch, &name) in schema.channels.iter().zip(expected_names.iter()) {
        assert_eq!(ch.name, name);
        assert_eq!(ch.address, format!("/rig/biped/anatomy/{name}"));
    }

    // Typed channel decode handles exact names and V_and_A / penis_simple aliases.
    let alias_channels = [
        RigChannel::new(
            &RigClass::BipedAnatomy,
            "retract_labia".into(),
            "pelvis".into(),
            false,
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
        ),
        RigChannel::new(
            &RigClass::BipedAnatomy,
            "open_canal".into(),
            "pelvis".into(),
            false,
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
        ),
        RigChannel::new(
            &RigClass::BipedAnatomy,
            "pucker_anus".into(),
            "pelvis".into(),
            false,
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
        ),
    ];
    let preds = vec![
        (Quat::from_rotation_x(0.55), None),
        (Quat::from_rotation_y(0.77), None),
        (Quat::from_rotation_z(0.88), None),
    ];
    let decoded = AnatomyBusChannels::from_prediction(Some(&alias_channels), &preds);
    assert!((decoded.labial_spread - 0.5).abs() < 1e-3);
    assert!((decoded.canal_open - 0.7).abs() < 1e-3);
    assert!((decoded.anus_pucker - 0.8).abs() < 1e-3);
    let legacy = decoded.to_bus_targets();
    assert!(legacy.aperture >= decoded.canal_open - 1e-5);
    assert!(legacy.tone >= decoded.anus_pucker - 1e-5);

    // Ensure axes() helper stays consistent for RigChannel compatibility.
    let _ = axes(Quat::from_rotation_x(0.3));
    assert_eq!(
        AnatomyChannelId::from_name("/rig/biped/anatomy/bulbospongiosus"),
        Some(AnatomyChannelId::Bulbospongiosus)
    );
    assert_eq!(AnatomyChannelId::from_name("retract_labia"), Some(AnatomyChannelId::LabialSpread));
    assert_eq!(AnatomyChannelId::from_name("open_canal"), Some(AnatomyChannelId::CanalOpen));
    assert_eq!(AnatomyChannelId::from_name("pucker_anus"), Some(AnatomyChannelId::AnusPucker));

    // Strict RigError::ClassMismatch & RigError::BusMuted with ZERO state mutation.
    let mut ctrl = AnatomyActionController::new();
    let warm_in = AnatomyActionInputs {
        action: AnatomyActionId::ArousalRamp,
        intensity: 0.85,
        engorgement_target: 0.75,
        ..AnatomyActionInputs::default()
    };
    let _ = ctrl.step(&warm_in, 0.25);
    let snapshot = ctrl;

    let forbidden = [
        RigClass::BipedCore,
        RigClass::BipedFace,
        RigClass::BipedAux,
        RigClass::Quadruped,
        RigClass::Arachnid,
        RigClass::Avian,
        RigClass::Custom("dragon".into()),
    ];
    let kegel_in = AnatomyActionInputs {
        action: AnatomyActionId::PelvicFloorPulse,
        intensity: 1.0,
        engorgement_target: 1.0,
        ..AnatomyActionInputs::default()
    };
    for bad in forbidden {
        let err = ctrl
            .step_checked(&bad, true, &kegel_in, 1.0 / 60.0)
            .expect_err("non-BipedAnatomy class must fail");
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: bad,
            }
        );
        assert_eq!(ctrl, snapshot, "ClassMismatch must perform ZERO state mutation");
    }

    let muted_err = ctrl
        .step_checked(&RigClass::BipedAnatomy, false, &kegel_in, 1.0 / 60.0)
        .expect_err("disabled bus must return BusMuted");
    assert_eq!(muted_err, RigError::BusMuted("/rig/biped/anatomy".into()));
    assert_eq!(ctrl, snapshot, "BusMuted must perform ZERO state mutation");

    let ok = ctrl
        .step_checked(&RigClass::BipedAnatomy, true, &kegel_in, 1.0 / 60.0)
        .expect("enabled BipedAnatomy step must succeed");
    assert_ne!(ctrl, snapshot);
    assert_eq!(ok.blood_lost_l, 0.0);
}

#[test]
fn anatomy_action_six_coupled_life_channels_and_cardiac_pulse() {
    // 1. Cardiac turgor oscillation (>= 1.0 Hz, peak-to-trough 0.12..0.35 kPa).
    let mut ctrl = AnatomyActionController::new();
    let rest_in = AnatomyActionInputs {
        action: AnatomyActionId::AutonomicRest,
        heart_rate_bpm: 72.0,
        breath_rate_bpm: 14.0,
        ..AnatomyActionInputs::default()
    };
    let dt = 1.0 / 120.0;
    let total_s = 5.0;
    let steps = (total_s / dt) as usize;
    let mut prev_delta = 0.0f32;
    let mut rising_crossings = 0u32;
    let mut min_d = f32::INFINITY;
    let mut max_d = f32::NEG_INFINITY;
    for i in 0..steps {
        let out = ctrl.step(&rest_in, dt);
        assert_eq!(out.blood_lost_l, 0.0);
        assert!(out.pooled_blood_l <= 0.5);
        assert!(out.moisture <= 0.02, "resting tissue must stay velvety dry");
        let pd = out.pressures.pulse_delta_kpa;
        min_d = min_d.min(pd);
        max_d = max_d.max(pd);
        if i > 0 && prev_delta <= 0.0 && pd > 0.0 {
            rising_crossings += 1;
        }
        prev_delta = pd;
    }
    let hz_rest = rising_crossings as f32 / total_s;
    let span_rest = max_d - min_d;
    println!(
        "[W1-D cardiac rest] hz={hz_rest:.2} pulse=[{min_d:.4}, {max_d:.4}] span={span_rest:.4}kPa"
    );
    assert!(hz_rest >= 1.0, "cardiac frequency must be >= 1.0 Hz, got {hz_rest:.2}");
    assert!(
        (0.11..=0.14).contains(&span_rest),
        "rest pulse span expected ~0.12 kPa, got {span_rest:.4}"
    );

    // 2. ArousalRamp vascular lag (`P_spo` trails `P_cav`), moisture ramp, aroused pulse span.
    let mut arousal_ctrl = AnatomyActionController::new();
    let base_out = arousal_ctrl.step(&rest_in, 0.0);
    let arousal_in = AnatomyActionInputs {
        action: AnatomyActionId::ArousalRamp,
        intensity: 1.0,
        engorgement_target: 1.0,
        heart_rate_bpm: 96.0,
        ..AnatomyActionInputs::default()
    };
    let mut early_lag_seen = false;
    let mut min_da = f32::INFINITY;
    let mut max_da = f32::NEG_INFINITY;
    let mut peak_out = base_out;
    for i in 0..(6.0 / dt) as usize {
        let out = arousal_ctrl.step(&arousal_in, dt);
        assert_eq!(out.blood_lost_l, 0.0);
        assert!(out.pooled_blood_l <= 0.5);
        assert!(out.pressures.p_cavernosa_kpa >= 1.2 && out.pressures.p_cavernosa_kpa <= 16.0);
        assert!(out.pressures.p_spongiosum_kpa >= 1.0 && out.pressures.p_spongiosum_kpa <= 11.5);
        let t_s = i as f32 * dt;
        if (0.3..=1.2).contains(&t_s) {
            let cav_frac = (out.pressures.p_cavernosa_kpa - 1.35) / 12.8;
            let spo_frac = (out.pressures.p_spongiosum_kpa - 1.10) / 8.6;
            if cav_frac > spo_frac + 0.05 {
                early_lag_seen = true;
            }
        }
        if t_s >= 4.0 {
            min_da = min_da.min(out.pressures.pulse_delta_kpa);
            max_da = max_da.max(out.pressures.pulse_delta_kpa);
        }
        peak_out = out;
    }
    let span_aroused = max_da - min_da;
    println!(
        "[W1-D arousal] p_cav={:.2}kPa p_spo={:.2}kPa moist={:.3} pool={:.3}L pulse_span={:.4}kPa",
        peak_out.pressures.p_cavernosa_kpa,
        peak_out.pressures.p_spongiosum_kpa,
        peak_out.moisture,
        peak_out.pooled_blood_l,
        span_aroused
    );
    assert!(early_lag_seen, "expected P_spongiosum to lag behind P_cavernosa during onset");
    assert!(peak_out.pressures.p_cavernosa_kpa > 12.5);
    assert!(peak_out.pressures.p_spongiosum_kpa > 8.0);
    assert!(peak_out.moisture > 0.75);
    assert!(
        (0.30..=0.36).contains(&span_aroused),
        "aroused pulse span expected ~0.35 kPa, got {span_aroused:.4}"
    );
    assert!(peak_out.pooled_blood_l > 0.08 && peak_out.pooled_blood_l <= 0.5);

    // 3. Thermal asymmetric cremaster/dartos reflex (ColdReflex vs WarmRelax).
    let mut cold_ctrl = AnatomyActionController::new();
    let mut warm_ctrl = AnatomyActionController::new();
    let cold_in = AnatomyActionInputs {
        action: AnatomyActionId::ColdReflex,
        intensity: 1.0,
        skin_temp_c: 16.0,
        ..AnatomyActionInputs::default()
    };
    let warm_in = AnatomyActionInputs {
        action: AnatomyActionId::WarmRelax,
        intensity: 1.0,
        skin_temp_c: 37.0,
        ..AnatomyActionInputs::default()
    };
    let mut cold_out = cold_ctrl.step(&cold_in, 0.0);
    let mut warm_out = warm_ctrl.step(&warm_in, 0.0);
    for _ in 0..180 {
        cold_out = cold_ctrl.step(&cold_in, 1.0 / 60.0);
        warm_out = warm_ctrl.step(&warm_in, 1.0 / 60.0);
        assert_eq!(cold_out.blood_lost_l, 0.0);
        assert_eq!(warm_out.blood_lost_l, 0.0);
    }
    println!(
        "[W1-D thermal] cold dartos={:.3} crema=({:.3}, {:.3}) | warm dartos={:.3} crema=({:.3}, {:.3})",
        cold_out.dartos_tone,
        cold_out.cremaster_l,
        cold_out.cremaster_r,
        warm_out.dartos_tone,
        warm_out.cremaster_l,
        warm_out.cremaster_r
    );
    assert!(cold_out.dartos_tone > warm_out.dartos_tone + 0.45);
    assert!(cold_out.cremaster_r > cold_out.cremaster_l + 0.04);
    assert_ne!(cold_out.cremaster_l, cold_out.cremaster_r);
    assert!(cold_out.cremaster_l > warm_out.cremaster_l + 0.35);

    // 4. AbductionStretch holds pressure & drives labial spread + hood retraction.
    let mut abd_ctrl = AnatomyActionController::new();
    let abd_in = AnatomyActionInputs {
        action: AnatomyActionId::AbductionStretch,
        intensity: 0.9,
        thigh_abduction_rad: 0.85,
        engorgement_target: 0.0,
        ..AnatomyActionInputs::default()
    };
    let mut abd_out = abd_ctrl.step(&abd_in, 0.0);
    for _ in 0..180 {
        abd_out = abd_ctrl.step(&abd_in, 1.0 / 60.0);
        assert_eq!(abd_out.blood_lost_l, 0.0);
    }
    assert!(abd_out.labial_spread > 0.45);
    assert!(abd_out.hood_retraction > 0.25);
    assert!(abd_out.pressures.p_cavernosa_kpa > 2.0);

    // 5. LocomotionSway & ThrustRecoil emit finite impulses & dynamic bone_restore_strength.
    let mut sway_ctrl = AnatomyActionController::new();
    let sway_in = AnatomyActionInputs {
        action: AnatomyActionId::LocomotionSway,
        intensity: 0.9,
        pelvis_accel_mps2: Vec3::new(3.5, 1.2, -2.0),
        bone_restore_strength: 0.5,
        ..AnatomyActionInputs::default()
    };
    let thrust_in = AnatomyActionInputs {
        action: AnatomyActionId::ThrustRecoil,
        intensity: 0.9,
        engorgement_target: 0.8,
        bone_restore_strength: 0.5,
        ..AnatomyActionInputs::default()
    };
    let mut sway_max = 0.0f32;
    let mut sway_br = 0.5f32;
    for _ in 0..60 {
        let o = sway_ctrl.step(&sway_in, 1.0 / 60.0);
        sway_max = sway_max.max(o.inertial_impulse.length());
        sway_br = o.bone_restore_strength;
    }
    let mut thrust_ctrl = AnatomyActionController::new();
    let mut thrust_br = 0.5f32;
    let mut thrust_max = 0.0f32;
    for _ in 0..60 {
        let o = thrust_ctrl.step(&thrust_in, 1.0 / 60.0);
        thrust_max = thrust_max.max(o.inertial_impulse.length());
        thrust_br = o.bone_restore_strength;
    }
    assert!(sway_max > 0.05 && thrust_max > 0.05);
    assert!(thrust_br > sway_br, "ThrustRecoil restore ({thrust_br:.3}) > LocomotionSway ({sway_br:.3})");

    // 6. Hostile NaN/Inf safety.
    let hostile = AnatomyActionInputs {
        action: AnatomyActionId::PelvicFloorPulse,
        intensity: f32::NAN,
        engorgement_target: f32::INFINITY,
        heart_rate_bpm: f32::NEG_INFINITY,
        breath_rate_bpm: f32::NAN,
        skin_temp_c: f32::INFINITY,
        pelvis_accel_mps2: Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        thigh_abduction_rad: f32::NAN,
        thigh_squeeze: f32::INFINITY,
        bone_restore_strength: f32::NAN,
    };
    let bad_out = ctrl.step(&hostile, f32::NAN);
    assert!(bad_out.pressures.p_cavernosa_kpa.is_finite());
    assert!(bad_out.pressures.p_spongiosum_kpa.is_finite());
    assert!(bad_out.inertial_impulse.is_finite());
    assert!(bad_out.pooled_blood_l.is_finite() && bad_out.pooled_blood_l <= 0.5);
    assert_eq!(bad_out.blood_lost_l, 0.0);
}

#[test]
fn pelvic_micro_rig_hydrostatic_area_bone_restore_and_action_wiring() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    // ---- Male: hydrostatic fullness, area conservation >= 0.96, Kegel pulse, Bone Restore ----
    let male = basis.build_archetype(
        cage,
        Archetype::MuscularMale,
        true,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let mut male_micro = PelvicMicroRig::build(&male, PelvicAnatomyKind::Male);
    let rest_pose = HumanPose::default();
    let (mut pos_m, mut nrm_m) = male.posed(&rest_pose);

    let mut ctrl = AnatomyActionController::new();
    let arousal_in = AnatomyActionInputs {
        action: AnatomyActionId::ArousalRamp,
        intensity: 1.0,
        engorgement_target: 1.0,
        bone_restore_strength: 0.0,
        ..AnatomyActionInputs::default()
    };
    let mut peak_act = ctrl.step(&arousal_in, 0.0);
    for _ in 0..240 {
        peak_act = ctrl.step(&arousal_in, 1.0 / 60.0);
    }
    let tel_aroused = male_micro.apply_action_outputs_into(
        1.0 / 60.0,
        &rest_pose,
        &male.rest_heads,
        &male.parents,
        &PelvicTissueDrive::default(),
        &peak_act,
        None,
        None,
        0.0,
        &mut pos_m,
        &mut nrm_m,
    );

    // Trigger Kegel pulse on top of erection and verify pitch pulse & area conservation.
    let kegel_in = AnatomyActionInputs {
        action: AnatomyActionId::PelvicFloorPulse,
        intensity: 1.0,
        engorgement_target: 1.0,
        bone_restore_strength: 0.0,
        ..AnatomyActionInputs::default()
    };
    let mut max_kegel_pitch = tel_aroused.shaft_pitch_deg;
    let mut min_area_ratio = tel_aroused.cross_section_area_ratio;
    for _ in 0..120 {
        let act = ctrl.step(&kegel_in, 1.0 / 60.0);
        let tel = male_micro.apply_action_outputs_into(
            1.0 / 60.0,
            &rest_pose,
            &male.rest_heads,
            &male.parents,
            &PelvicTissueDrive::default(),
            &act,
            None,
            None,
            0.0,
            &mut pos_m,
            &mut nrm_m,
        );
        max_kegel_pitch = max_kegel_pitch.max(tel.shaft_pitch_deg);
        min_area_ratio = min_area_ratio.min(tel.cross_section_area_ratio);
    }
    println!(
        "[W1-D Male hydrostatic] ei_ratio={:.2} min_area_ratio={:.4} pitch_aroused={:.1}deg pitch_kegel={:.1}deg",
        tel_aroused.pressures.bending_stiffness_ratio(),
        min_area_ratio,
        tel_aroused.shaft_pitch_deg,
        max_kegel_pitch
    );
    assert!(
        min_area_ratio >= 0.96,
        "shaft cross-section area collapsed under bend/stretch: A/A_rest={min_area_ratio:.4}"
    );
    assert!(tel_aroused.pressures.bending_stiffness_ratio() >= 7.0);
    assert!(
        max_kegel_pitch >= tel_aroused.shaft_pitch_deg + 8.0,
        "Kegel bulbospongiosus pitch pulse too small: aroused={:.1} kegel={:.1}",
        tel_aroused.shaft_pitch_deg,
        max_kegel_pitch
    );

    // Bone Restore monotonicity sweep (`k = s^3 * 1600 / mass`).
    let strengths = [0.0f32, 0.25, 0.50, 0.75, 1.0];
    let mut peak_sways = Vec::with_capacity(strengths.len());
    for &s in &strengths {
        let mut rig = PelvicMicroRig::build(&male, PelvicAnatomyKind::Male);
        let (mut p, mut n) = male.posed(&rest_pose);
        let mut act = AnatomyActionController::new().step(
            &AnatomyActionInputs {
                action: AnatomyActionId::AutonomicRest,
                bone_restore_strength: s,
                ..AnatomyActionInputs::default()
            },
            0.0,
        );
        act.bone_restore_strength = s;
        let mut max_sway = 0.0f32;
        for step in 0..24 {
            let mut pose = rest_pose.clone();
            let t = step as f32 / 60.0;
            pose.root_offset = Vec3::new(0.09 * (t * 14.0).sin(), 0.05 * (t * 10.0).cos(), 0.0);
            let tel = rig.apply_action_outputs_into(
                1.0 / 60.0,
                &pose,
                &male.rest_heads,
                &male.parents,
                &PelvicTissueDrive::default(),
                &act,
                None,
                None,
                0.0,
                &mut p,
                &mut n,
            );
            assert!(tel.cross_section_area_ratio >= 0.96);
            assert!(p.iter().all(|v| v.is_finite()));
            max_sway = max_sway.max(tel.shaft_sway_deg);
        }
        peak_sways.push(max_sway);
    }
    println!("[W1-D Bone Restore] strengths={strengths:?} peak_sways_deg={peak_sways:.3?}");
    for w in peak_sways.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-3,
            "Bone Restore sway must be monotonically non-increasing: {:.3} > {:.3}",
            w[1],
            w[0]
        );
    }
    assert!(peak_sways[4] < peak_sways[0] * 0.15, "s=1.0 should strongly lock pendulum to rest");

    // ---- Female: Kegel levator lift + explicit V_and_A channels (retract_labia, open_canal, pucker_anus) ----
    let female = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &PelvicTissueDrive::default(),
        &opts,
    );
    let mut fem_micro = PelvicMicroRig::build(&female, PelvicAnatomyKind::Female);
    let (mut pos_f, mut nrm_f) = female.posed(&rest_pose);
    let f_pos_ptr = pos_f.as_ptr();
    let f_nrm_ptr = nrm_f.as_ptr();

    let mut f_ctrl = AnatomyActionController::new();
    let f_kegel_in = AnatomyActionInputs {
        action: AnatomyActionId::PelvicFloorPulse,
        intensity: 1.0,
        engorgement_target: 0.4,
        ..AnatomyActionInputs::default()
    };
    let mut max_lift_mm = 0.0f32;
    let mut last_f_act = f_ctrl.step(&f_kegel_in, 0.0);
    for _ in 0..90 {
        last_f_act = f_ctrl.step(&f_kegel_in, 1.0 / 60.0);
        let tel = fem_micro.apply_action_outputs_into(
            1.0 / 60.0,
            &rest_pose,
            &female.rest_heads,
            &female.parents,
            &PelvicTissueDrive::default(),
            &last_f_act,
            None,
            None,
            0.0,
            &mut pos_f,
            &mut nrm_f,
        );
        max_lift_mm = max_lift_mm.max(tel.perineal_lift_mm);
    }
    assert_eq!(pos_f.as_ptr(), f_pos_ptr, "zero-alloc violation on Female pos buffer");
    assert_eq!(nrm_f.as_ptr(), f_nrm_ptr, "zero-alloc violation on Female nrm buffer");
    assert!(
        max_lift_mm >= 3.0,
        "Female Kegel levator lift must be >= 3.0 mm, got {max_lift_mm:.2} mm"
    );

    let explicit_va = AnatomyBusChannels {
        labial_spread: 0.90,
        canal_open: 0.85,
        anus_pucker: 0.95,
        hydrostatic_fill: 0.92,
        ..AnatomyBusChannels::default()
    };
    let tel_va = fem_micro.apply_action_outputs_into(
        0.0,
        &rest_pose,
        &female.rest_heads,
        &female.parents,
        &PelvicTissueDrive::default(),
        &last_f_act,
        Some(&explicit_va),
        None,
        0.0,
        &mut pos_f,
        &mut nrm_f,
    );
    println!(
        "[W1-D Female V_and_A] levator_lift={max_lift_mm:.2}mm spread={:.2}mm anal_pucker={:.3}",
        tel_va.labial_spread_mm, tel_va.anal_pucker_scale
    );
    assert!(tel_va.labial_spread_mm >= 4.0);
    assert!(tel_va.anal_pucker_scale < 0.88);
}

#[test]
fn male_live_driver_parity_under_1_8mm_and_living_rig_step_action_wiring() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();

    let (mut live_male, driver) =
        PelvicLiveDriver::for_archetype(cage, basis, Archetype::MuscularMale, &opts);

    let stages: [(&str, PelvicTissueDrive); 6] = [
        (
            "MidArousal(0.20,pf=0)",
            PelvicTissueDrive {
                engorgement: 0.20,
                perfusion: 0.20,
                compliance_scale: 0.93,
                moisture: 0.20,
                temp_delta_c: 0.24,
                color_shift: 0.20,
                pelvic_floor_tone: 0.0,
            },
        ),
        (
            "Mid(0.50,pf=0)",
            PelvicTissueDrive {
                engorgement: 0.50,
                perfusion: 0.50,
                compliance_scale: 0.825,
                moisture: 0.50,
                temp_delta_c: 0.60,
                color_shift: 0.50,
                pelvic_floor_tone: 0.0,
            },
        ),
        (
            "PeakPlateau(0.8622,pf=0)",
            PelvicTissueDrive {
                engorgement: 0.8622,
                perfusion: 0.85,
                compliance_scale: 0.698,
                moisture: 0.8554,
                temp_delta_c: 1.03,
                color_shift: 0.8857,
                pelvic_floor_tone: 0.0,
            },
        ),
        (
            "QaPeakPlateau(0.8622,pf=0.15)",
            PelvicTissueDrive {
                engorgement: 0.8622,
                perfusion: 0.85,
                compliance_scale: 0.683,
                moisture: 0.8554,
                temp_delta_c: 1.03,
                color_shift: 0.8857,
                pelvic_floor_tone: 0.15,
            },
        ),
        (
            "PeakKegel(0.8622,pf=1.0)",
            PelvicTissueDrive {
                engorgement: 0.8622,
                perfusion: 0.85,
                compliance_scale: 0.598,
                moisture: 0.8554,
                temp_delta_c: 1.03,
                color_shift: 0.8857,
                pelvic_floor_tone: 1.0,
            },
        ),
        (
            "FullCorner(1.0,pf=1.0)",
            PelvicTissueDrive {
                engorgement: 1.0,
                perfusion: 1.0,
                compliance_scale: 0.55,
                moisture: 1.0,
                temp_delta_c: 1.2,
                color_shift: 1.0,
                pelvic_floor_tone: 1.0,
            },
        ),
    ];

    for (label, stage_drive) in &stages {
        let gt = basis.build_archetype(cage, Archetype::MuscularMale, true, stage_drive, &opts);
        driver.apply_to_human(stage_drive, None, &mut live_male);
        assert_eq!(live_male.positions.len(), gt.positions.len());

        let mut worst_vi = 0usize;
        let mut max_err_mm = 0.0f32;
        let mut errs_mm: Vec<f32> = live_male
            .positions
            .iter()
            .zip(&gt.positions)
            .enumerate()
            .map(|(vi, (a, b))| {
                let d = a.distance(*b) * 1000.0;
                if d > max_err_mm {
                    max_err_mm = d;
                    worst_vi = vi;
                }
                d
            })
            .collect();
        errs_mm.sort_by(f32::total_cmp);
        let p99_err_mm = errs_mm[(errs_mm.len() * 99) / 100];
        println!(
            "[W1-D Male parity] {label}: max_err={max_err_mm:.4}mm p99_err={p99_err_mm:.4}mm worst_vi={worst_vi}"
        );
        assert!(
            max_err_mm <= 1.8,
            "Male parity at {label} exceeded 1.8 mm: max={max_err_mm:.4}mm (worst_vi={worst_vi})"
        );
    }

    // Zero-alloc micro-benchmark on Male live driver.
    let qa_drive = stages[3].1;
    let pos_ptr = live_male.positions.as_ptr();
    let col_ptr = live_male.colors.as_ptr();
    let msk_ptr = live_male.skin_masks.as_ptr();
    for _ in 0..32 {
        driver.apply_pelvic_drive_into(
            black_box(&qa_drive),
            None,
            &mut live_male.positions,
            &mut live_male.colors,
            &mut live_male.skin_masks,
        );
    }
    const BATCH: usize = 256;
    const SAMPLES: usize = 120;
    let mut times_us = Vec::with_capacity(SAMPLES);
    let first_roi = driver.roi_indices()[0] as usize;
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            driver.apply_pelvic_drive_into(
                black_box(&qa_drive),
                None,
                &mut live_male.positions,
                &mut live_male.colors,
                &mut live_male.skin_masks,
            );
            black_box(live_male.positions[first_roi]);
        }
        times_us.push(t0.elapsed().as_secs_f64() * 1e6 / BATCH as f64);
    }
    assert_eq!(live_male.positions.as_ptr(), pos_ptr);
    assert_eq!(live_male.colors.as_ptr(), col_ptr);
    assert_eq!(live_male.skin_masks.as_ptr(), msk_ptr);
    times_us.sort_by(f64::total_cmp);
    println!(
        "[W1-D Male live bench] QaPeakPlateau min={:.3}us p50={:.3}us p95={:.3}us (zero_alloc=true)",
        times_us[0],
        times_us[SAMPLES / 2],
        times_us[(SAMPLES * 95) / 100]
    );

    // End-to-end LivingPelvisRig::step_action_and_apply_into (Male DeepSquat + Female WideAbduction).
    let poses = standard_pelvis_stress_poses();
    let (_, deep_squat) = poses
        .iter()
        .find(|(name, _)| *name == "DeepSquat")
        .expect("DeepSquat pose");
    let (_, wide_abd) = poses
        .iter()
        .find(|(name, _)| *name == "WideAbduction")
        .expect("WideAbduction pose");

    let (mut m_human, mut m_rig) =
        LivingPelvisRig::for_archetype(cage, basis, Archetype::MuscularMale, &opts);
    let mut m_ctrl = AnatomyActionController::new();
    let m_in = AnatomyActionInputs {
        action: AnatomyActionId::ArousalRamp,
        intensity: 1.0,
        engorgement_target: 0.9,
        bone_restore_strength: 0.45,
        ..AnatomyActionInputs::default()
    };
    let mut m_act = m_ctrl.step(&m_in, 0.0);
    for _ in 0..150 {
        m_act = m_ctrl.step(&m_in, 1.0 / 60.0);
    }
    let (mut m_pos, mut m_nrm) = m_human.posed(deep_squat);
    let mp_ptr = m_pos.as_ptr();
    let mn_ptr = m_nrm.as_ptr();
    let m_tel = m_rig
        .step_action_and_apply_into(
            1.0 / 60.0,
            &m_act,
            deep_squat,
            &PelvicTissueDrive::default(),
            None,
            None,
            0.3,
            &mut m_human,
            &mut m_pos,
            &mut m_nrm,
        )
        .expect("Male micro telemetry");
    assert_eq!(m_pos.as_ptr(), mp_ptr);
    assert_eq!(m_nrm.as_ptr(), mn_ptr);
    assert!(m_pos.iter().all(|v| v.is_finite()));
    assert!(m_nrm.iter().all(|v| v.is_finite()));
    assert!(m_tel.cross_section_area_ratio >= 0.96);
    assert!(m_rig.last_drive().engorgement > 0.5);

    let (mut f_human, mut f_rig) =
        LivingPelvisRig::for_archetype(cage, basis, Archetype::SlimAthleticFemale, &opts);
    let mut f_ctrl = AnatomyActionController::new();
    let f_act = f_ctrl.step(
        &AnatomyActionInputs {
            action: AnatomyActionId::AbductionStretch,
            intensity: 0.9,
            thigh_abduction_rad: 0.85,
            engorgement_target: 0.6,
            ..AnatomyActionInputs::default()
        },
        1.0,
    );
    let (mut f_pos, mut f_nrm) = f_human.posed(wide_abd);
    let fp_ptr = f_pos.as_ptr();
    let fn_ptr = f_nrm.as_ptr();
    let f_tel = f_rig
        .step_action_and_apply_into(
            1.0 / 60.0,
            &f_act,
            wide_abd,
            &PelvicTissueDrive::default(),
            None,
            None,
            0.0,
            &mut f_human,
            &mut f_pos,
            &mut f_nrm,
        )
        .expect("Female micro telemetry");
    assert_eq!(f_pos.as_ptr(), fp_ptr);
    assert_eq!(f_nrm.as_ptr(), fn_ptr);
    assert!(f_pos.iter().all(|v| v.is_finite()));
    assert!(f_nrm.iter().all(|v| v.is_finite()));
    assert!(f_tel.labial_spread_mm >= 4.0);
}
