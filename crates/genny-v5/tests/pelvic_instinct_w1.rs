// SPDX-License-Identifier: GPL-3.0-only

//! Wave 1 integration tests for Slice S2: Pelvis Instinct Brain (`/rig/biped/anatomy`)
//! and multi-bus `FPACK02` trainer, holdout validation, strict OSC/MIDI bus
//! isolation, extra-bone auto-partitioning, and hot inference latency.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_motion::instinct::turn;
use foreplay_motion::pack::{PACK_MAGIC, PACK_VERSION, PackError};
use foreplay_motion::rig_instinct::{InstinctBus, RIG_INSTINCT_MAGIC, RigClass, RigError};
use genny_pelvis::bus::ANATOMY_BUS_NAMESPACE;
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
    assert!(
        p50_us < 25.0,
        "p50 hot inference latency must be < 25 us in --release, got {:.3} us",
        p50_us
    );
}
