// SPDX-License-Identifier: GPL-3.0-only

//! Wave 1 integration tests for Slice S2: Pelvis Instinct Brain (`/rig/biped/anatomy`)
//! and multi-bus `FPACK02` trainer, holdout validation, strict OSC/MIDI bus
//! isolation, extra-bone auto-partitioning, and hot inference latency.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_motion::instinct::turn;
use foreplay_motion::pack::{PACK_MAGIC, PACK_VERSION, PackError, fnv1a_64};
use foreplay_motion::rig_instinct::{InstinctBus, RIG_INSTINCT_MAGIC, RigClass, RigError, RigInstinct};
use genny_pelvis::bus::ANATOMY_BUS_NAMESPACE;
use genny_v5::pelvic_instinct::{
    PelvisPackOptions, build_shareable_fpack02_with_options, load_animation_clips_from_path,
    train_pelvis_instinct_from_folder,
};
use genny_v5::{
    ANATOMY_CHANNEL_COUNT, ANATOMY_CHANNEL_NAMES, AnatomyBusChannels, AnimationClipInput,
    ClipFrameInput, PELVIS_INSTINCT_INPUT_DIM, PELVIS_INSTINCT_OUTPUT_DIM, PelvisInstinctDataset,
    PelvisInstinctFeatures, PelvisTrainConfig, build_neutral_sibling_bus,
    build_pelvis_instinct_schema, build_shareable_fpack02, classify_extra_rig_bones,
    decode_pelvis_output, ingest_clip_frames, load_fpack02_file,
    load_pelvis_instinct_from_fpack02, predict_pelvis_channels_checked,
    predict_pelvis_channels_direct, save_fpack02_file, train_pelvis_instinct,
};

#[test]
fn training_converges_deterministically_and_beats_baseline_on_unseen_holdout_subjects() {
    let dataset = PelvisInstinctDataset::generate_biomechanical(0xCAFE_BEEF_0001);
    assert!(!dataset.is_empty());

    let train = dataset.train_samples();
    let holdout = dataset.holdout_samples();
    assert!(!train.is_empty());
    assert!(!holdout.is_empty());

    // Strict zero-overlap subject split covering both Female (-1.0) and Male (+1.0).
    assert!(train.iter().all(|s| s.subject_id < 6));
    assert!(holdout.iter().all(|s| s.subject_id >= 6));
    assert!(train.iter().any(|s| s.features.sex_sign < 0.0));
    assert!(train.iter().any(|s| s.features.sex_sign > 0.0));
    assert!(holdout.iter().any(|s| s.features.sex_sign < 0.0));
    assert!(holdout.iter().any(|s| s.features.sex_sign > 0.0));

    let cfg = PelvisTrainConfig::default();
    let trained_a = train_pelvis_instinct(&dataset, &cfg);
    let trained_b = train_pelvis_instinct(&dataset, &cfg);

    // Bit-exact deterministic training weights & schema hash.
    assert_eq!(trained_a.instinct, trained_b.instinct);
    assert_eq!(trained_a.metrics.schema_hash, trained_b.metrics.schema_hash);
    assert_eq!(
        trained_a.metrics.schema_hash,
        build_pelvis_instinct_schema().schema_hash()
    );
    assert_eq!(
        trained_a.instinct.schema.input_dim(),
        PELVIS_INSTINCT_INPUT_DIM
    );
    assert_eq!(
        trained_a.instinct.schema.channels.len(),
        PELVIS_INSTINCT_OUTPUT_DIM
    );
    assert_eq!(trained_a.instinct.namespace(), ANATOMY_BUS_NAMESPACE);
    assert_eq!(trained_a.instinct.rig_class(), &RigClass::BipedAnatomy);

    println!(
        "[S2 TRAIN] train={} holdout={} train_rmse={:.5} holdout_rmse={:.5} baseline_rmse={:.5} improvement={:.2}x infer_p50_us={:.3} schema={:016x}",
        trained_a.metrics.train_samples,
        trained_a.metrics.holdout_samples,
        trained_a.metrics.train_rmse,
        trained_a.metrics.holdout_rmse,
        trained_a.metrics.baseline_rmse,
        trained_a.metrics.improvement_ratio,
        trained_a.metrics.infer_p50_us,
        trained_a.metrics.schema_hash,
    );

    assert!(trained_a.metrics.train_rmse.is_finite());
    assert!(trained_a.metrics.holdout_rmse.is_finite());
    assert!(trained_a.metrics.baseline_rmse.is_finite());
    assert!(
        trained_a.metrics.improvement_ratio >= 2.5,
        "trained Pelvis Instinct must beat baseline by >= 2.5x on unseen holdout subjects, got {:.2}x (holdout={:.5}, baseline={:.5})",
        trained_a.metrics.improvement_ratio,
        trained_a.metrics.holdout_rmse,
        trained_a.metrics.baseline_rmse,
    );
    assert!(
        trained_a.metrics.holdout_rmse < 0.06,
        "holdout RMSE unexpectedly high: {:.5}",
        trained_a.metrics.holdout_rmse
    );

    // Verify fast zero-alloc decoder matches full `RigInstinct::answer` AND
    // `AnatomyBusChannels::from_prediction` parity!
    for sample in holdout.iter().take(24) {
        let fast = predict_pelvis_channels_direct(&trained_a.instinct, &sample.features).to_array();
        let full_raw = trained_a.instinct.answer(&sample.features.to_array());
        let decoded = decode_pelvis_output(&full_raw).to_array();
        let preds: Vec<(Quat, Option<Vec3>)> = trained_a
            .instinct
            .schema
            .channels
            .iter()
            .enumerate()
            .map(|(i, ch)| {
                let off = i * 9;
                let q = turn(&full_raw[off..off + 6]);
                let p = ch.rest_pos()
                    + Vec3::new(full_raw[off + 6], full_raw[off + 7], full_raw[off + 8]);
                (q, Some(p))
            })
            .collect();
        let via_anatomy_action =
            AnatomyBusChannels::from_prediction(Some(&trained_a.instinct.schema.channels), &preds)
                .to_array();
        for c in 0..ANATOMY_CHANNEL_COUNT {
            assert!(
                (fast[c] - decoded[c]).abs() < 1e-6,
                "channel {c} fast vs answer mismatch: {} vs {}",
                fast[c],
                decoded[c]
            );
            // `AnatomyBusChannels::from_prediction` uses unsigned `Vec3::length()`, so tiny
            // negative pre-clamp raw outputs (~-0.002 at dry rest) fold to +0.002 vs 0.0.
            assert!(
                (fast[c] - via_anatomy_action[c]).abs() < 0.02,
                "channel {c} fast vs AnatomyBusChannels::from_prediction mismatch: {} vs {}",
                fast[c],
                via_anatomy_action[c]
            );
        }
    }

    // Verify biomechanical sensitivity: Male ColdReflex vs WarmRelax & Female WideAbduction.
    let male_cold = PelvisInstinctFeatures {
        thermal_delta: -0.95,
        sex_sign: 1.0,
        ..PelvisInstinctFeatures::default()
    };
    let male_warm = PelvisInstinctFeatures {
        thermal_delta: 0.95,
        sex_sign: 1.0,
        ..PelvisInstinctFeatures::default()
    };
    let pred_cold = predict_pelvis_channels_direct(&trained_a.instinct, &male_cold);
    let pred_warm = predict_pelvis_channels_direct(&trained_a.instinct, &male_warm);
    assert!(
        pred_cold.dartos_tone > pred_warm.dartos_tone + 0.30,
        "cold reflex should sharply raise dartos_tone: cold={} warm={}",
        pred_cold.dartos_tone,
        pred_warm.dartos_tone
    );
    assert!(
        pred_cold.cremaster_r > pred_cold.cremaster_l,
        "natural bilateral cremaster asymmetry (R > L): L={} R={}",
        pred_cold.cremaster_l,
        pred_cold.cremaster_r
    );

    let female_rest = PelvisInstinctFeatures {
        sex_sign: -1.0,
        ..PelvisInstinctFeatures::default()
    };
    let female_aroused_abd = PelvisInstinctFeatures {
        hip_l_abd: 1.15,
        hip_r_abd: 1.15,
        arousal_drive: 0.92,
        contact_cue: 0.80,
        heart_rate_norm: 0.65,
        sex_sign: -1.0,
        ..PelvisInstinctFeatures::default()
    };
    let p_rest = predict_pelvis_channels_direct(&trained_a.instinct, &female_rest);
    let p_aroused = predict_pelvis_channels_direct(&trained_a.instinct, &female_aroused_abd);
    assert!(p_aroused.labial_spread > p_rest.labial_spread + 0.35);
    assert!(p_aroused.moisture > p_rest.moisture + 0.35);
    assert!(p_aroused.hydrostatic_fill > p_rest.hydrostatic_fill + 0.20);
}

#[test]
fn fpack02_round_trip_file_and_multi_bus_preserves_hash_metadata_and_exact_parity() {
    let dataset = PelvisInstinctDataset::generate_biomechanical(0x1337_A5A5);
    let trained = train_pelvis_instinct(&dataset, &PelvisTrainConfig::default());

    let quad = build_neutral_sibling_bus(
        RigClass::Quadruped,
        "HorsePelvis",
        &["FL_Hoof", "FR_Hoof", "BL_Hoof", "BR_Hoof"],
        &["FL_Upper", "FR_Upper", "BL_Upper", "BR_Upper"],
        "sibling quadruped",
    );
    let arach = build_neutral_sibling_bus(
        RigClass::Arachnid,
        "Cephalothorax",
        &[
            "Leg1_Tip", "Leg2_Tip", "Leg3_Tip", "Leg4_Tip", "Leg5_Tip", "Leg6_Tip", "Leg7_Tip",
            "Leg8_Tip",
        ],
        &["Leg1_Coxa", "Leg2_Coxa", "Leg3_Coxa", "Leg4_Coxa"],
        "sibling arachnid",
    );

    let pack = build_shareable_fpack02(
        &trained,
        "Genny v5 Pelvis Instinct Multi-Bus",
        "Genny Cleanroom Team",
        vec![quad.clone(), arach.clone()],
    );

    let bytes = pack.to_bytes();
    assert_eq!(&bytes[..7], PACK_MAGIC);
    assert_eq!(bytes[7], PACK_VERSION);
    assert_eq!(&trained.instinct.to_bytes()[..8], RIG_INSTINCT_MAGIC);

    // In-memory byte round-trip.
    let (decoded_pack, decoded_bus) =
        load_pelvis_instinct_from_fpack02(&bytes).expect("decode FPACK02 bytes");
    assert_eq!(decoded_pack, pack);
    assert_eq!(decoded_bus, trained.instinct);
    assert_eq!(decoded_bus.schema_hash(), trained.metrics.schema_hash);
    assert_eq!(decoded_pack.buses().len(), 3);
    assert_eq!(decoded_pack.bus("/rig/quadruped"), Some(&quad));
    assert_eq!(decoded_pack.bus("/rig/arachnid"), Some(&arach));
    assert!(decoded_pack.metadata().shareable);
    assert_eq!(decoded_pack.metadata().license, "open");
    assert_eq!(decoded_pack.metadata().aux_channel_count, ANATOMY_CHANNEL_COUNT);
    assert_eq!(decoded_pack.metadata().aux_channels.len(), ANATOMY_CHANNEL_NAMES.len());

    // Tampered checksum MUST be rejected cleanly.
    let mut corrupted = bytes.clone();
    corrupted[24] ^= 0xFF;
    assert!(matches!(
        load_pelvis_instinct_from_fpack02(&corrupted),
        Err(PackError::ChecksumMismatch { .. })
    ));

    // Disk file save/load round-trip in temp dir (cleaned up immediately).
    let tmp_path = std::env::temp_dir().join(format!(
        "genny_pelvis_instinct_s2_{}.fipack",
        std::process::id()
    ));
    let (written_len, checksum) = save_fpack02_file(&pack, &tmp_path).expect("save .fipack");
    assert_eq!(written_len, bytes.len());
    assert_ne!(checksum, 0);

    let (disk_pack, disk_bus) = load_fpack02_file(&tmp_path).expect("load .fipack");
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(disk_pack.to_bytes(), bytes);
    assert_eq!(disk_bus.schema_hash(), trained.metrics.schema_hash);

    println!(
        "[S2 FPACK02] bytes={} buses={} schema={:016x} checksum={:016x}",
        written_len,
        disk_pack.buses().len(),
        disk_bus.schema_hash(),
        checksum,
    );

    // Exact inference parity (< 1e-5) across holdout samples after reload.
    let orig_router = InstinctBus::new(vec![trained.instinct.clone()]);
    let disk_router = disk_pack.router();
    let expected_hash = Some(trained.metrics.schema_hash);
    for sample in dataset.holdout_samples().iter().take(40) {
        let a = predict_pelvis_channels_checked(
            &orig_router,
            &RigClass::BipedAnatomy,
            &sample.features,
            expected_hash,
        )
        .expect("orig predict")
        .to_array();
        let b = predict_pelvis_channels_checked(
            &disk_router,
            &RigClass::BipedAnatomy,
            &sample.features,
            expected_hash,
        )
        .expect("disk predict")
        .to_array();
        for c in 0..ANATOMY_CHANNEL_COUNT {
            assert!(
                (a[c] - b[c]).abs() < 1e-5,
                "FPACK02 parity drift on ch {c}: {} vs {}",
                a[c],
                b[c]
            );
        }
    }
}

#[test]
fn strict_osc_bus_isolation_rejects_all_foreign_classes_bad_hash_and_muted_bus() {
    let dataset = PelvisInstinctDataset::generate_biomechanical(0x5150);
    let trained = train_pelvis_instinct(
        &dataset,
        &PelvisTrainConfig {
            epochs: 40,
            bench_iters: 64,
            ..PelvisTrainConfig::default()
        },
    );
    let quad = build_neutral_sibling_bus(
        RigClass::Quadruped,
        "HorsePelvis",
        &["FL_Hoof", "FR_Hoof"],
        &["FL_Upper"],
        "quad",
    );
    let arach = build_neutral_sibling_bus(
        RigClass::Arachnid,
        "Thorax",
        &["Leg1_Tip", "Leg2_Tip"],
        &["Leg1_Hip"],
        "arach",
    );

    let mut router = InstinctBus::new(vec![trained.instinct.clone(), quad, arach]);
    let feat = PelvisInstinctFeatures {
        arousal_drive: 0.7,
        pf_command: 0.5,
        sex_sign: -1.0,
        ..PelvisInstinctFeatures::default()
    };
    let good_hash = trained.metrics.schema_hash;

    // Every non-BipedAnatomy RigClass MUST be rejected with RigError::ClassMismatch.
    let foreign_classes = [
        RigClass::BipedCore,
        RigClass::BipedFace,
        RigClass::BipedAux,
        RigClass::Quadruped,
        RigClass::Arachnid,
        RigClass::Avian,
        RigClass::Custom("dragon".into()),
    ];
    for foreign in foreign_classes {
        let err = predict_pelvis_channels_checked(&router, &foreign, &feat, Some(good_hash))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: foreign,
            }
        );
    }

    // Wrong schema hash MUST be rejected with RigError::SchemaMismatch.
    let bad_hash = good_hash ^ 0xDEAD_BEEF;
    let err = predict_pelvis_channels_checked(
        &router,
        &RigClass::BipedAnatomy,
        &feat,
        Some(bad_hash),
    )
    .unwrap_err();
    assert_eq!(
        err,
        RigError::SchemaMismatch {
            expected: good_hash,
            got: bad_hash,
        }
    );

    // Muted bus MUST be rejected with RigError::BusMuted.
    router.set_muted(ANATOMY_BUS_NAMESPACE, true);
    let err = predict_pelvis_channels_checked(
        &router,
        &RigClass::BipedAnatomy,
        &feat,
        Some(good_hash),
    )
    .unwrap_err();
    assert_eq!(err, RigError::BusMuted(ANATOMY_BUS_NAMESPACE.to_string()));

    // Unmuting restores exact checked prediction.
    router.set_muted(ANATOMY_BUS_NAMESPACE, false);
    let ok = predict_pelvis_channels_checked(
        &router,
        &RigClass::BipedAnatomy,
        &feat,
        Some(good_hash),
    )
    .expect("unmuted matching route succeeds");
    assert!(ok.to_array().iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    // Empty router returns BusNotFound.
    let empty_router = InstinctBus::default();
    assert_eq!(
        predict_pelvis_channels_checked(&empty_router, &RigClass::BipedAnatomy, &feat, None)
            .unwrap_err(),
        RigError::BusNotFound(ANATOMY_BUS_NAMESPACE.to_string())
    );
}

#[test]
fn extra_bone_auto_partitioning_and_clip_ingestion_have_zero_crossfire() {
    // 1. Humanoid + Rosebud + Face + Anatomy + Aux skeleton
    let biped_bones = [
        "pelvis",
        "Spine1",
        "Chest",
        "Head",
        "Thigh.L",
        "Thigh.R",
        "cheek_raiser.L",
        "brow_inner_up",
        "jaw_open",
        "Vulva.001",
        "labial_spread",
        "butt_cheek.L",
        "penis_shaft_01",
        "rosebud_ring_01",
        "hair_ponytail_01",
        "index_finger_01.L",
    ];
    let biped_part = classify_extra_rig_bones(&biped_bones);
    assert_eq!(biped_part.primary_class, RigClass::BipedCore);
    assert_eq!(biped_part.total_bones(), biped_bones.len());
    assert!(biped_part.biped_core.contains(&"pelvis".to_string()));
    assert!(biped_part.biped_core.contains(&"Thigh.L".to_string()));
    assert!(biped_part.biped_face.contains(&"cheek_raiser.L".to_string()));
    assert!(biped_part.biped_face.contains(&"jaw_open".to_string()));
    assert!(!biped_part.biped_anatomy.contains(&"cheek_raiser.L".to_string()));
    assert!(biped_part.biped_anatomy.contains(&"butt_cheek.L".to_string()));
    assert!(biped_part.biped_anatomy.contains(&"Vulva.001".to_string()));
    assert!(biped_part.biped_anatomy.contains(&"rosebud_ring_01".to_string()));
    assert!(biped_part.biped_aux.contains(&"hair_ponytail_01".to_string()));
    assert!(biped_part.biped_aux.contains(&"index_finger_01.L".to_string()));
    assert!(biped_part.quadruped.is_empty());
    assert!(biped_part.arachnid.is_empty());

    // 2. Quadruped (horse) skeleton — even with "pelvis"/"jaw", MUST stay 100% Quadruped.
    let horse_bones = [
        "HorsePelvis",
        "FL_Upper",
        "FL_Hoof",
        "FR_Upper",
        "FR_Hoof",
        "BL_Hock",
        "BR_Hock",
        "jaw",
        "Tail_01",
    ];
    let horse_part = classify_extra_rig_bones(&horse_bones);
    assert_eq!(horse_part.primary_class, RigClass::Quadruped);
    assert_eq!(horse_part.quadruped.len(), horse_bones.len());
    assert!(horse_part.biped_anatomy.is_empty());
    assert!(horse_part.biped_face.is_empty());
    assert!(horse_part.biped_core.is_empty());

    // 3. Arachnid (8-legged spider) skeleton — MUST stay 100% Arachnid.
    let spider_bones = [
        "Cephalothorax",
        "Abdomen",
        "Leg1_Coxa",
        "Leg2_Coxa",
        "Leg3_Coxa",
        "Leg4_Coxa",
        "Leg5_Coxa",
        "Leg6_Coxa",
        "Leg7_Coxa",
        "Leg8_Coxa",
    ];
    let spider_part = classify_extra_rig_bones(&spider_bones);
    assert_eq!(spider_part.primary_class, RigClass::Arachnid);
    assert_eq!(spider_part.arachnid.len(), spider_bones.len());
    assert!(spider_part.biped_anatomy.is_empty());
    assert!(spider_part.quadruped.is_empty());

    // 4. Custom non-standard rig (mech turret).
    let mech_bones = ["turret_base", "turret_yaw", "barrel_pitch", "piston_a"];
    let mech_part = classify_extra_rig_bones(&mech_bones);
    assert_eq!(mech_part.primary_class, RigClass::Custom("turret".into()));
    assert_eq!(
        mech_part.bones_for_class(&RigClass::Custom("turret".into())).len(),
        mech_bones.len()
    );

    // 5. Mixed multi-clip ingestion quarantines Quadruped & Arachnid away from Pelvis samples.
    let clips = vec![
        AnimationClipInput {
            clip_name: "rosebud_pelvis_clip".into(),
            subject_id: 2,
            sex_sign: -1.0,
            bone_names: biped_bones.iter().map(|s| (*s).to_string()).collect(),
            frames: vec![
                ClipFrameInput {
                    local_rot: vec![Quat::from_rotation_x(0.45); biped_bones.len()],
                    local_pos: vec![Some(Vec3::new(0.04, 0.0, 0.0)); biped_bones.len()],
                    features: None,
                    channels: None,
                },
                ClipFrameInput {
                    local_rot: vec![Quat::IDENTITY; biped_bones.len()],
                    local_pos: vec![None; biped_bones.len()],
                    features: Some(PelvisInstinctFeatures {
                        arousal_drive: 0.8,
                        sex_sign: -1.0,
                        ..PelvisInstinctFeatures::default()
                    }),
                    channels: Some(AnatomyBusChannels {
                        labial_spread: 0.72,
                        hydrostatic_fill: 0.90,
                        ..AnatomyBusChannels::default()
                    }),
                },
            ],
        },
        AnimationClipInput {
            clip_name: "horse_gallop".into(),
            subject_id: 10,
            sex_sign: 0.0,
            bone_names: horse_bones.iter().map(|s| (*s).to_string()).collect(),
            frames: vec![ClipFrameInput {
                local_rot: vec![Quat::from_rotation_z(0.5); horse_bones.len()],
                local_pos: vec![None; horse_bones.len()],
                features: None,
                channels: None,
            }],
        },
        AnimationClipInput {
            clip_name: "spider_skitter".into(),
            subject_id: 11,
            sex_sign: 0.0,
            bone_names: spider_bones.iter().map(|s| (*s).to_string()).collect(),
            frames: vec![ClipFrameInput {
                local_rot: vec![Quat::from_rotation_y(0.3); spider_bones.len()],
                local_pos: vec![None; spider_bones.len()],
                features: None,
                channels: None,
            }],
        },
    ];

    let bundle = ingest_clip_frames(&clips);
    assert_eq!(bundle.partitions.len(), 3);
    assert_eq!(bundle.pelvis_samples.len(), 2);
    assert_eq!(bundle.quarantined_non_biped_clips, 2);
    assert_eq!(bundle.sibling_bus_frames.len(), 2);
    assert_eq!(bundle.sibling_bus_frames[0].0, RigClass::Quadruped);
    assert_eq!(bundle.sibling_bus_frames[1].0, RigClass::Arachnid);
    assert!(bundle.pelvis_samples.iter().all(|s| s.subject_id == 2));
}

#[test]
fn hot_inference_latency_under_25us_p50_and_nan_inf_proof() {
    let dataset = PelvisInstinctDataset::generate_biomechanical(0x7777);
    let trained = train_pelvis_instinct(&dataset, &PelvisTrainConfig::default());
    let router = InstinctBus::new(vec![trained.instinct.clone()]);
    let hash = Some(trained.metrics.schema_hash);

    // 1. NaN / +Inf / -Inf resilience across every input field.
    let hostile = PelvisInstinctFeatures {
        hip_l_flex: f32::NAN,
        hip_l_abd: f32::INFINITY,
        hip_l_rot: f32::NEG_INFINITY,
        hip_r_flex: f32::NAN,
        hip_r_abd: f32::NEG_INFINITY,
        hip_r_rot: f32::INFINITY,
        pelvis_pitch: f32::NAN,
        pelvis_roll: f32::INFINITY,
        pelvis_yaw: f32::NEG_INFINITY,
        pelvis_accel: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        pelvis_ang_vel: [f32::INFINITY, f32::NAN, f32::NEG_INFINITY],
        gait_phase_sin: f32::NAN,
        gait_phase_cos: f32::INFINITY,
        breath_phase: f32::NEG_INFINITY,
        heart_rate_norm: f32::NAN,
        arousal_drive: f32::INFINITY,
        pf_command: f32::NEG_INFINITY,
        thermal_delta: f32::NAN,
        contact_cue: f32::INFINITY,
        sex_sign: f32::NAN,
    };
    let clean_out = predict_pelvis_channels_checked(&router, &RigClass::BipedAnatomy, &hostile, hash)
        .expect("hostile NaN/Inf features must not fail");
    for (c, v) in clean_out.to_array().iter().enumerate() {
        assert!(
            v.is_finite() && (0.0..=1.0).contains(v),
            "channel {c} non-finite or out of [0,1]: {v}"
        );
    }

    // 2. Real p50 latency measurement with black_box.
    let query = PelvisInstinctFeatures {
        hip_l_flex: 0.42,
        hip_l_abd: 0.55,
        hip_r_flex: -0.18,
        hip_r_abd: 0.48,
        pelvis_pitch: 0.14,
        pelvis_accel: [0.3, 0.7, 1.2],
        pelvis_ang_vel: [0.6, -0.2, 0.3],
        gait_phase_sin: 0.71,
        gait_phase_cos: 0.70,
        breath_phase: 0.25,
        heart_rate_norm: 0.52,
        arousal_drive: 0.78,
        pf_command: 0.44,
        thermal_delta: -0.20,
        contact_cue: 0.65,
        sex_sign: -1.0,
        ..PelvisInstinctFeatures::default()
    };

    // Warmup
    for _ in 0..200 {
        let _ = black_box(
            predict_pelvis_channels_checked(&router, &RigClass::BipedAnatomy, black_box(&query), hash)
                .expect("warmup"),
        );
    }

    let batches = 41usize;
    let per_batch = 200usize;
    let mut timings_us = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..per_batch {
            let out = predict_pelvis_channels_checked(
                &router,
                &RigClass::BipedAnatomy,
                black_box(&query),
                hash,
            )
            .expect("timed infer");
            let _ = black_box(out);
        }
        timings_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0 / per_batch as f64);
    }
    timings_us.sort_by(|a, b| a.total_cmp(b));
    let p50_us = timings_us[timings_us.len() / 2];

    println!(
        "[S2 LATENCY] p50_us={:.3} (trained.metrics.infer_p50_us={:.3})",
        p50_us, trained.metrics.infer_p50_us
    );

    // Correctness & finiteness sanity checks stay active in BOTH debug and release.
    let direct_out = predict_pelvis_channels_direct(&trained.instinct, &query);
    let checked_out =
        predict_pelvis_channels_checked(&router, &RigClass::BipedAnatomy, &query, hash)
            .expect("checked infer");
    assert_eq!(checked_out, direct_out);
    assert!(
        checked_out
            .to_array()
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    assert!(p50_us.is_finite() && p50_us > 0.0);

    // Strict < 25 us wall-clock latency budget applies to optimized release builds only (G2).
    #[cfg(not(debug_assertions))]
    assert!(
        p50_us < 25.0,
        "p50 hot inference latency must be < 25 us in --release, got {:.3} us",
        p50_us
    );
}

#[test]
fn fpack02_is_bit_exact_deterministic_independent_of_wall_clock_latency_and_reports_accurate_clip_count() {
    let dataset = PelvisInstinctDataset::generate_biomechanical(0xD37E_2026);
    let cfg = PelvisTrainConfig {
        epochs: 60,
        bench_iters: 64,
        ..PelvisTrainConfig::default()
    };
    let mut trained_a = train_pelvis_instinct(&dataset, &cfg);
    let mut trained_b = trained_a.clone();

    // Mutate wall-clock latency telemetry to wildly different values (G5 regression).
    trained_a.metrics.infer_p50_us = 1.23;
    trained_b.metrics.infer_p50_us = 987.65;

    let opts = PelvisPackOptions {
        clip_count: Some(7),
        created_utc: "2026-12-26T00:00:00Z".to_string(),
        extra_sources: vec!["source_test:deterministic_g5".to_string()],
    };
    let pack_a = build_shareable_fpack02_with_options(
        &trained_a,
        "Genny Deterministic Pack",
        "Genny Cleanroom Team",
        Vec::new(),
        &opts,
    );
    let pack_b = build_shareable_fpack02_with_options(
        &trained_b,
        "Genny Deterministic Pack",
        "Genny Cleanroom Team",
        Vec::new(),
        &opts,
    );

    let bytes_a = pack_a.to_bytes();
    let bytes_b = pack_b.to_bytes();
    let hash_a = fnv1a_64(&bytes_a);
    let hash_b = fnv1a_64(&bytes_b);

    assert_eq!(bytes_a, bytes_b, "FPACK02 bytes must be bit-exact across wall-clock runs");
    assert_eq!(hash_a, hash_b, "FPACK02 fnv1a_64 checksum must be identical");
    assert!(!pack_a.metadata().description.contains("p50="));
    assert!(pack_a.metadata().description.contains("[0,1]"));
    assert_eq!(pack_a.metadata().clip_count, 7);
    assert!(
        pack_a
            .metadata()
            .sources
            .iter()
            .any(|s| s == "metrics_unit:rmse_normalized_[0,1]")
    );

    // Biomechanical-only `train_pelvis_instinct_from_folder(None, ...)` produces
    // zero fake dummy sibling buses and deterministic bytes across runs.
    let bio_a = train_pelvis_instinct_from_folder(None, &cfg, "Bio Only", "Author")
        .expect("biomechanical train");
    let bio_b = train_pelvis_instinct_from_folder(None, &cfg, "Bio Only", "Author")
        .expect("biomechanical train repeat");
    assert!(bio_a.sibling_buses_trained.is_empty());
    assert_eq!(bio_a.pack.buses().len(), 1);
    assert_eq!(bio_a.pack.metadata().clip_count, 12);
    assert_eq!(bio_a.pack.to_bytes(), bio_b.pack.to_bytes());
    assert_eq!(
        fnv1a_64(&bio_a.pack.to_bytes()),
        fnv1a_64(&bio_b.pack.to_bytes())
    );
}

fn write_biped_anatomy_bvh(
    frames: usize,
    phase_offset: f32,
    amp_scale: f32,
) -> String {
    let mut s = String::from(
        "HIERARCHY\n\
ROOT pelvis\n\
{\n\
  OFFSET 0.0 0.95 0.0\n\
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n\
  JOINT Spine1\n\
  {\n\
    OFFSET 0.0 0.14 0.0\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    JOINT cheek_raiser.L\n\
    {\n\
      OFFSET 0.05 0.45 0.08\n\
      CHANNELS 3 Xrotation Yrotation Zrotation\n\
      End Site\n\
      {\n\
        OFFSET 0.0 0.02 0.0\n\
      }\n\
    }\n\
  }\n\
  JOINT Thigh.L\n\
  {\n\
    OFFSET 0.09 -0.05 0.0\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    End Site\n\
    {\n\
      OFFSET 0.0 -0.42 0.0\n\
    }\n\
  }\n\
  JOINT Thigh.R\n\
  {\n\
    OFFSET -0.09 -0.05 0.0\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    End Site\n\
    {\n\
      OFFSET 0.0 -0.42 0.0\n\
    }\n\
  }\n\
  JOINT labial_spread\n\
  {\n\
    OFFSET 0.0 -0.06 0.02\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    End Site\n\
    {\n\
      OFFSET 0.0 -0.02 0.0\n\
    }\n\
  }\n\
  JOINT bulbospongiosus\n\
  {\n\
    OFFSET 0.0 -0.07 0.01\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    End Site\n\
    {\n\
      OFFSET 0.0 -0.02 0.0\n\
    }\n\
  }\n\
  JOINT levator_ani\n\
  {\n\
    OFFSET 0.0 -0.05 -0.01\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    End Site\n\
    {\n\
      OFFSET 0.0 -0.02 0.0\n\
    }\n\
  }\n\
  JOINT hydrostatic_fill\n\
  {\n\
    OFFSET 0.0 -0.04 0.02\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    End Site\n\
    {\n\
      OFFSET 0.0 -0.02 0.0\n\
    }\n\
  }\n\
}\n\
MOTION\n",
    );
    s.push_str(&format!("Frames: {frames}\nFrame Time: 0.0166667\n"));
    for fi in 0..frames {
        let t = (fi as f32 / frames.max(1) as f32) * core::f32::consts::TAU + phase_offset;
        let pel_pitch = 16.0 * amp_scale * t.sin();
        let pel_roll = 8.0 * amp_scale * t.cos();
        let pel_yaw = 6.0 * (0.5 * t).sin();
        let py = 0.95 + 0.03 * t.cos();
        let pz = 0.04 * t.sin();

        // Thigh flexion & abduction drive pelvic anatomy channels smoothly.
        let hip_l_flex = 28.0 * amp_scale * (0.5 + 0.5 * t.sin());
        let hip_r_flex = 28.0 * amp_scale * (0.5 + 0.5 * (t + 0.3).sin());
        let hip_abd = 42.0 * amp_scale * (0.5 + 0.5 * t.cos());
        let abd_norm = (hip_abd / 55.0).clamp(0.0, 1.0);
        let flex_norm = (0.5 * (hip_l_flex + hip_r_flex) / 40.0).clamp(0.0, 1.0);
        let pitch_norm = ((pel_pitch + 20.0) / 40.0).clamp(0.0, 1.0);

        // Convert normalized [0,1] target to degrees matching `angle_between / 1.1`.
        let to_deg = |v: f32| (v.clamp(0.0, 1.0) * 1.1).to_degrees();
        let lab_deg = to_deg(0.12 + 0.78 * abd_norm);
        let bulb_deg = to_deg(0.15 + 0.72 * flex_norm);
        let lev_deg = to_deg(0.10 + 0.65 * pitch_norm + 0.20 * flex_norm);
        let hydro_deg = to_deg(0.58 + 0.36 * (0.5 * abd_norm + 0.5 * pitch_norm));
        let cheek_deg = 12.0 * (2.0 * t).sin();

        // Joint order: pelvis(6), Spine1(3), cheek_raiser.L(3), Thigh.L(3), Thigh.R(3),
        // labial_spread(3), bulbospongiosus(3), levator_ani(3), hydrostatic_fill(3)
        s.push_str(&format!(
            "0.0 {:.4} {:.4} {:.4} {:.4} {:.4}  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 {:.4}  {:.4} 0.0 {:.4}  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0\n",
            py,
            pz,
            pel_pitch,
            pel_yaw,
            pel_roll,
            pel_pitch * 0.4,
            cheek_deg,
            hip_l_flex,
            hip_abd,
            hip_r_flex,
            -hip_abd,
            lab_deg,
            bulb_deg,
            lev_deg,
            hydro_deg,
        ));
    }
    s
}

fn write_quadruped_bvh(frames: usize) -> String {
    let mut s = String::from(
        "HIERARCHY\n\
ROOT HorsePelvis\n\
{\n\
  OFFSET 0.0 1.25 0.0\n\
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n\
  JOINT FL_Upper\n\
  {\n\
    OFFSET 0.25 -0.15 0.65\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    JOINT FL_Hoof\n\
    {\n\
      OFFSET 0.0 -0.95 0.0\n\
      CHANNELS 3 Xrotation Yrotation Zrotation\n\
      End Site { OFFSET 0.0 -0.1 0.0 }\n\
    }\n\
  }\n\
  JOINT FR_Upper\n\
  {\n\
    OFFSET -0.25 -0.15 0.65\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    JOINT FR_Hoof\n\
    {\n\
      OFFSET 0.0 -0.95 0.0\n\
      CHANNELS 3 Xrotation Yrotation Zrotation\n\
      End Site { OFFSET 0.0 -0.1 0.0 }\n\
    }\n\
  }\n\
  JOINT BL_Hock\n\
  {\n\
    OFFSET 0.24 -0.20 -0.60\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    JOINT BL_Hoof\n\
    {\n\
      OFFSET 0.0 -0.90 0.0\n\
      CHANNELS 3 Xrotation Yrotation Zrotation\n\
      End Site { OFFSET 0.0 -0.1 0.0 }\n\
    }\n\
  }\n\
  JOINT BR_Hock\n\
  {\n\
    OFFSET -0.24 -0.20 -0.60\n\
    CHANNELS 3 Xrotation Yrotation Zrotation\n\
    JOINT BR_Hoof\n\
    {\n\
      OFFSET 0.0 -0.90 0.0\n\
      CHANNELS 3 Xrotation Yrotation Zrotation\n\
      End Site { OFFSET 0.0 -0.1 0.0 }\n\
    }\n\
  }\n\
}\n\
MOTION\n",
    );
    s.push_str(&format!("Frames: {frames}\nFrame Time: 0.0333333\n"));
    for fi in 0..frames {
        let t = (fi as f32 / frames.max(1) as f32) * core::f32::consts::TAU;
        let pitch = 10.0 * t.sin();
        let fl = 32.0 * t.sin();
        let fr = 32.0 * (t + 1.5).sin();
        let bl = 28.0 * (t + 3.1).sin();
        let br = 28.0 * (t + 4.6).sin();
        s.push_str(&format!(
            "0.0 {:.4} {:.4} {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0  {:.4} 0.0 0.0\n",
            1.25 + 0.08 * t.cos(),
            0.2 * fi as f32,
            pitch,
            fl,
            -fl * 0.5,
            fr,
            -fr * 0.5,
            bl,
            -bl * 0.4,
            br,
            -br * 0.4,
        ));
    }
    s
}

fn write_arachnid_bvh(frames: usize) -> String {
    let mut s = String::from(
        "HIERARCHY\n\
ROOT Cephalothorax\n\
{\n\
  OFFSET 0.0 0.30 0.0\n\
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n",
    );
    for leg in 1..=8 {
        let side = if leg <= 4 { 1.0 } else { -1.0 };
        let z = 0.20 - ((leg - 1) % 4) as f32 * 0.12;
        s.push_str(&format!(
            "  JOINT Leg{leg}_Coxa\n  {{\n    OFFSET {:.2} 0.0 {:.2}\n    CHANNELS 3 Xrotation Yrotation Zrotation\n    JOINT Leg{leg}_Tip\n    {{\n      OFFSET {:.2} -0.25 0.0\n      CHANNELS 3 Xrotation Yrotation Zrotation\n      End Site {{ OFFSET 0.0 -0.05 0.0 }}\n    }}\n  }}\n",
            0.18 * side,
            z,
            0.35 * side,
        ));
    }
    s.push_str("}\nMOTION\n");
    s.push_str(&format!("Frames: {frames}\nFrame Time: 0.0333333\n"));
    for fi in 0..frames {
        let t = (fi as f32 / frames.max(1) as f32) * core::f32::consts::TAU;
        s.push_str(&format!("0.0 {:.4} 0.0 {:.4} {:.4} 0.0", 0.30 + 0.02 * t.sin(), 4.0 * t.sin(), 6.0 * t.cos()));
        for leg in 1..=8 {
            let ph = t + leg as f32 * 0.785;
            let coxa = 24.0 * ph.sin();
            let tip = -18.0 * ph.cos();
            s.push_str(&format!("  {:.4} {:.4} 0.0  {:.4} 0.0 0.0", coxa, coxa * 0.3, tip));
        }
        s.push('\n');
    }
    s
}

fn write_biped_anatomy_json(frames: usize, phase_offset: f32) -> String {
    let mut frame_entries = Vec::with_capacity(frames);
    for fi in 0..frames {
        let t = (fi as f32 / frames.max(1) as f32) * core::f32::consts::TAU + phase_offset;
        let pel_pitch = 15.0 * t.sin();
        let hip_l_flex = 26.0 * (0.5 + 0.5 * t.sin());
        let hip_r_flex = 26.0 * (0.5 + 0.5 * (t + 0.25).sin());
        let hip_abd = 40.0 * (0.5 + 0.5 * t.cos());
        let abd_norm = (hip_abd / 55.0).clamp(0.0, 1.0);
        let flex_norm = (0.5 * (hip_l_flex + hip_r_flex) / 40.0).clamp(0.0, 1.0);
        let pitch_norm = ((pel_pitch + 20.0) / 40.0).clamp(0.0, 1.0);

        let to_deg = |v: f32| (v.clamp(0.0, 1.0) * 1.1).to_degrees();
        let lab = to_deg(0.12 + 0.78 * abd_norm);
        let bulb = to_deg(0.15 + 0.72 * flex_norm);
        let lev = to_deg(0.10 + 0.65 * pitch_norm + 0.20 * flex_norm);
        let hydro = to_deg(0.58 + 0.36 * (0.5 * abd_norm + 0.5 * pitch_norm));

        frame_entries.push(format!(
            "{{\"rot\":[[{pel_pitch:.4},0,0],[{hip_l_flex:.4},0,{hip_abd:.4}],[{hip_r_flex:.4},0,{neg_abd:.4}],[{lab:.4},0,0],[{bulb:.4},0,0],[{lev:.4},0,0],[{hydro:.4},0,0]],\"pos\":[[0,{py:.4},0],null,null,null,null,null,null]}}",
            neg_abd = -hip_abd,
            py = 0.95 + 0.02 * t.cos(),
        ));
    }
    format!(
        "{{\"name\":\"biped_json_train\",\"fps\":60,\"sex_sign\":-1.0,\"bones\":[\"pelvis\",\"Thigh.L\",\"Thigh.R\",\"labial_spread\",\"bulbospongiosus\",\"levator_ani\",\"hydrostatic_fill\"],\"frames\":[{}]}}",
        frame_entries.join(",")
    )
}

#[test]
fn batch_animation_folder_trainer_ingests_bvh_and_json_trains_real_siblings_and_round_trips_deterministically() {
    let dir = std::env::temp_dir().join(format!(
        "genny_pelvis_folder_g3_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let sub_creatures = dir.join("creatures");
    std::fs::create_dir_all(&sub_creatures).expect("create temp clip dir");

    // 1. Write biped+pelvic-anatomy BVH train clips + unseen holdout BVH clip + JSON clip.
    std::fs::write(
        dir.join("01_biped_female_train_a.bvh"),
        write_biped_anatomy_bvh(48, 0.0, 0.90),
    )
    .expect("write biped train a");
    std::fs::write(
        dir.join("02_biped_female_train_b.bvh"),
        write_biped_anatomy_bvh(48, 0.7, 1.05),
    )
    .expect("write biped train b");
    std::fs::write(
        dir.join("03_biped_female_train_c.bvh"),
        write_biped_anatomy_bvh(48, 1.4, 0.80),
    )
    .expect("write biped train c");
    std::fs::write(
        dir.join("04_biped_female_train_d.json"),
        write_biped_anatomy_json(40, 0.35),
    )
    .expect("write biped json");
    // Also exercise channel-keyframe JSON format (`{ "name", "fps", "channels": [{ "bone", "keyframes" }] }`).
    std::fs::write(
        dir.join("04b_biped_female_keyframes.json"),
        r#"{
  "name": "biped_keyframe_tracks",
  "fps": 60,
  "sex_sign": -1.0,
  "channels": [
    { "bone": "pelvis", "keyframes": [ { "frame": 0, "rot": [0,0,0] }, { "frame": 15, "rot": [14,0,0] } ] },
    { "bone": "Thigh.L", "keyframes": [ { "frame": 0, "rot": [5,0,5] }, { "frame": 15, "rot": [25,0,38] } ] },
    { "bone": "Thigh.R", "keyframes": [ { "frame": 0, "rot": [5,0,-5] }, { "frame": 15, "rot": [25,0,-38] } ] },
    { "bone": "labial_spread", "keyframes": [ { "frame": 0, "value": 0.18 }, { "frame": 15, "value": 0.66 } ] },
    { "bone": "bulbospongiosus", "keyframes": [ { "frame": 0, "value": 0.24 }, { "frame": 15, "value": 0.60 } ] },
    { "bone": "levator_ani", "keyframes": [ { "frame": 0, "value": 0.45 }, { "frame": 15, "value": 0.78 } ] },
    { "bone": "hydrostatic_fill", "keyframes": [ { "frame": 0, "value": 0.69 }, { "frame": 15, "value": 0.86 } ] }
  ]
}"#,
    )
    .expect("write biped keyframe json");
    // Unseen holdout clip (different phase & amplitude, never seen during training!).
    std::fs::write(
        dir.join("05_biped_female_holdout.bvh"),
        write_biped_anatomy_bvh(40, 2.1, 0.95),
    )
    .expect("write biped holdout");

    // 2. Write creature BVHs in nested subdirectory.
    std::fs::write(
        sub_creatures.join("horse_gallop.bvh"),
        write_quadruped_bvh(36),
    )
    .expect("write quadruped bvh");
    std::fs::write(
        sub_creatures.join("spider_skitter.bvh"),
        write_arachnid_bvh(36),
    )
    .expect("write arachnid bvh");

    // 3. Write malformed & empty files to prove zero-panic resilience + skipped_files logging.
    std::fs::write(dir.join("zz_corrupt.bvh"), "HIERARCHY\nMOTION\nFrames: 10\n")
        .expect("write corrupt bvh");
    std::fs::write(dir.join("zz_bad.json"), "{ invalid json !!!").expect("write bad json");

    // Verify standalone loader first.
    let (loaded_clips, ingest_summary) =
        load_animation_clips_from_path(&dir).expect("load folder clips");
    assert_eq!(loaded_clips.len(), 8);
    assert_eq!(ingest_summary.bvh_clips, 6);
    assert_eq!(ingest_summary.json_clips, 2);
    assert_eq!(ingest_summary.files_scanned, 10);
    assert_eq!(ingest_summary.skipped_files.len(), 2);
    assert_eq!(ingest_summary.total_frames, 48 * 3 + 40 + 16 + 40 + 36 + 36);

    // Verify strict multi-rig bone partitioning with ZERO crossfire!
    let part = &ingest_summary.partition;
    assert!(part.biped_core.contains(&"pelvis".to_string()));
    assert!(part.biped_core.contains(&"Thigh.L".to_string()));
    assert!(part.biped_face.contains(&"cheek_raiser.L".to_string()));
    assert!(part.biped_anatomy.contains(&"labial_spread".to_string()));
    assert!(part.biped_anatomy.contains(&"bulbospongiosus".to_string()));
    assert!(part.quadruped.contains(&"HorsePelvis".to_string()));
    assert!(part.quadruped.contains(&"FL_Hoof".to_string()));
    assert!(part.arachnid.contains(&"Cephalothorax".to_string()));
    assert!(part.arachnid.contains(&"Leg8_Tip".to_string()));

    // Zero cross-contamination checks:
    assert!(!part.biped_anatomy.contains(&"cheek_raiser.L".to_string()));
    assert!(!part.biped_anatomy.contains(&"HorsePelvis".to_string()));
    assert!(!part.biped_anatomy.contains(&"Cephalothorax".to_string()));
    assert!(!part.biped_core.contains(&"HorsePelvis".to_string()));
    assert!(!part.quadruped.contains(&"pelvis".to_string()));
    assert!(!part.arachnid.contains(&"pelvis".to_string()));

    // 4. Train twice end-to-end from the folder to verify quality + real siblings + bit-exact determinism.
    let cfg = PelvisTrainConfig {
        epochs: 160,
        bench_iters: 64,
        ..PelvisTrainConfig::default()
    };
    let res_a = train_pelvis_instinct_from_folder(
        Some(&dir),
        &cfg,
        "Genny Multi-Rig Folder Pack",
        "Genny Cleanroom Team",
    )
    .expect("folder train run A");
    let res_b = train_pelvis_instinct_from_folder(
        Some(&dir),
        &cfg,
        "Genny Multi-Rig Folder Pack",
        "Genny Cleanroom Team",
    )
    .expect("folder train run B");

    let _ = std::fs::remove_dir_all(&dir);

    println!(
        "[G3 FOLDER] bvh={} json={} frames={} skipped={} train={} holdout={} holdout_rmse={:.5} baseline_rmse={:.5} gain={:.2}x siblings={:?}",
        res_a.summary.bvh_clips,
        res_a.summary.json_clips,
        res_a.summary.total_frames,
        res_a.summary.skipped_files.len(),
        res_a.trained_pelvis.metrics.train_samples,
        res_a.trained_pelvis.metrics.holdout_samples,
        res_a.trained_pelvis.metrics.holdout_rmse,
        res_a.trained_pelvis.metrics.baseline_rmse,
        res_a.trained_pelvis.metrics.improvement_ratio,
        res_a.sibling_buses_trained,
    );

    // Holdout validation on unseen biped holdout clip!
    assert_eq!(res_a.trained_pelvis.metrics.holdout_samples, 40);
    assert!(
        res_a.trained_pelvis.metrics.improvement_ratio >= 2.0,
        "unseen folder holdout improvement_ratio must be >= 2.0x, got {:.2}x (holdout={:.5}, baseline={:.5})",
        res_a.trained_pelvis.metrics.improvement_ratio,
        res_a.trained_pelvis.metrics.holdout_rmse,
        res_a.trained_pelvis.metrics.baseline_rmse,
    );

    // Sibling buses trained with REAL non-zero MLP weights (NOT zero-weight dummy stubs!).
    assert_eq!(
        res_a.sibling_buses_trained,
        vec!["/rig/arachnid".to_string(), "/rig/quadruped".to_string()]
    );
    assert_eq!(res_a.pack.buses().len(), 3);
    assert_eq!(res_a.pack.metadata().clip_count, 8);

    let router = res_a.pack.router();
    for (ns, expected_class, foreign_class) in [
        ("/rig/quadruped", RigClass::Quadruped, RigClass::BipedAnatomy),
        ("/rig/arachnid", RigClass::Arachnid, RigClass::Quadruped),
    ] {
        let sib = res_a.pack.bus(ns).expect("sibling bus present in pack");
        assert_eq!(sib.rig_class(), &expected_class);
        assert!(sib.schema.is_valid());
        assert_eq!(sib.layers.len(), 2, "sibling {ns} should be a real 2-layer MLP");

        // Verify REAL trained non-zero finite weights in every layer!
        for (li, (w, b)) in sib.layers.iter().enumerate() {
            assert!(w.iter().all(|v| v.is_finite()), "{ns} layer {li} weights finite");
            assert!(b.iter().all(|v| v.is_finite()), "{ns} layer {li} biases finite");
            let l1_norm: f32 = w.iter().map(|v| v.abs()).sum();
            assert!(
                l1_norm > 1.0,
                "sibling {ns} layer {li} must have real trained non-zero weights, got L1={l1_norm}"
            );
        }

        // Verify binary FPINST02 round-trip.
        let decoded_sib =
            RigInstinct::from_bytes(&sib.to_bytes()).expect("sibling FPINST02 round-trip");
        assert_eq!(&decoded_sib, sib);

        // Verify matching-class prediction works and foreign-class calls are rejected with ClassMismatch!
        let tips = vec![Vec3::new(0.2, -0.8, 0.3); sib.schema.tips.len()];
        let ok_preds = sib
            .predict_checked(&expected_class, (Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY), &tips)
            .expect("matching class prediction succeeds");
        assert_eq!(ok_preds.len(), sib.schema.channels.len());
        assert!(ok_preds.iter().all(|(q, _)| q.is_finite()));

        let err_direct = sib
            .predict_checked(&foreign_class, (Vec3::ZERO, Quat::IDENTITY), &tips)
            .unwrap_err();
        assert_eq!(
            err_direct,
            RigError::ClassMismatch {
                expected: expected_class.clone(),
                got: foreign_class.clone(),
            }
        );

        let err_router = router
            .route_checked(ns, &foreign_class, None)
            .unwrap_err();
        assert_eq!(
            err_router,
            RigError::ClassMismatch {
                expected: expected_class,
                got: foreign_class,
            }
        );
    }

    // Bit-exact deterministic FPACK02 round-trip across two full folder training runs!
    let bytes_a = res_a.pack.to_bytes();
    let bytes_b = res_b.pack.to_bytes();
    let checksum_a = fnv1a_64(&bytes_a);
    let checksum_b = fnv1a_64(&bytes_b);
    assert_eq!(bytes_a, bytes_b, "folder-trained FPACK02 bytes must be bit-exact");
    assert_eq!(checksum_a, checksum_b, "folder-trained FPACK02 fnv1a_64 must match");

    let (reloaded_pack, reloaded_pelvis) =
        load_pelvis_instinct_from_fpack02(&bytes_a).expect("FPACK02 round-trip");
    assert_eq!(reloaded_pack, res_a.pack);
    assert_eq!(reloaded_pelvis, res_a.trained_pelvis.instinct);
    println!(
        "[G3 FPACK02] bytes={} checksum={:016x} bit_exact=true",
        bytes_a.len(),
        checksum_a
    );
}
