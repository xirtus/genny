// SPDX-License-Identifier: GPL-3.0-only

//! Pelvis Instinct Brain & Multi-Bus `FPACK02` Trainer (`/rig/biped/anatomy`).
//!
//! Trains a cleanroom, strictly class-isolated [`RigInstinct`] (`FPINST02`) MLP
//! predicting the 14 typed [`AnatomyBusChannels`] from the 24-float non-leaked
//! [`PelvisInstinctFeatures`] kinematic + physiology vector, packages it into a
//! shareable checksummed [`InstinctPack`] (`FPACK02`), and provides:
//! - Deterministic coupled biomechanical dataset generation across Male and
//!   Female anatomies with strict unseen-subject holdout splits (`subject_id 6..8`),
//! - One-stop extra-bone auto-partitioning ([`classify_extra_rig_bones`]) and
//!   multi-rig clip ingestion ([`ingest_clip_frames`]) isolating `BipedCore`,
//!   `BipedFace`, `BipedAnatomy`, `BipedAux`, `Quadruped`, `Arachnid`, `Avian`,
//!   and `Custom` rigs with zero cross-contamination,
//! - Pure-Rust Xavier + AdamW training over real [`RigInstinct`] weights with
//!   analytical `H -> 126` (`14 × 9`) channel lifting so every trained model
//!   satisfies `RigInstinct::from_bytes`, `InstinctPack::from_bytes`, and
//!   `AnatomyBusChannels::from_prediction` simultaneously,
//! - Zero-allocation, `NaN`/`Inf`-safe hot inference
//!   ([`predict_pelvis_channels_checked`]) routed strictly through
//!   [`InstinctBus::route_checked`].

#![forbid(unsafe_code)]

use core::f32::consts::TAU;
use std::collections::{BTreeMap, HashSet};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::bvh;
use foreplay_motion::instinct::{axes, bend};
use foreplay_motion::pack::{
    InstinctPack, PackBusInfo, PackError, PackLicense, PackMetadata, fnv1a_64,
};
use foreplay_motion::rig_instinct::{
    InstinctBus, RigChannel, RigClass, RigError, RigInstinct, RigSchema, is_biped_anatomy_bone,
    is_biped_face_bone,
};
use genny_pelvis::bus::ANATOMY_BUS_NAMESPACE;

use crate::anatomy_action::{
    ANATOMY_CHANNEL_COUNT, ANATOMY_CHANNEL_NAMES, AnatomyActionController, AnatomyBusChannels,
    AnatomyChannelId, MAX_POOLED_BLOOD_L, build_default_anatomy_instinct_schema,
};
use crate::anatomy_contracts::{
    AnatomyActionId, AnatomyActionInputs, PELVIS_INSTINCT_INPUT_DIM, PELVIS_INSTINCT_OUTPUT_DIM,
    PelvisInstinctFeatures, PelvisInstinctMetrics,
};

/// Canonical 7 semantic feature-group tips for `/rig/biped/anatomy` so
/// `RigSchema::input_dim() == 7 * 3 + 3 == 24 == PELVIS_INSTINCT_INPUT_DIM`.
pub const PELVIS_INSTINCT_TIPS: [&str; 7] = [
    "HipLeft",
    "HipRight",
    "PelvisEuler",
    "PelvisAccel",
    "PelvisAngVel",
    "RhythmPhase",
    "PhysioContext",
];

/// Position scale (metres) used to encode each `[0, 1]` scalar channel into the
/// `RigChannel` local-position X slot (`0.08 m` matches `AnatomyBusChannels::from_prediction`).
const CHANNEL_POS_SCALE_M: f32 = 0.08;

/// Maximum hidden layer width handled on the zero-allocation stack buffer.
const STACK_MAX_WIDTH: usize = 256;

/// Default total subject count in [`PelvisInstinctDataset::generate_biomechanical`].
pub const DEFAULT_SUBJECT_COUNT: u32 = 8;

/// Default first unseen holdout `subject_id` (`0..6` train, `6..8` holdout).
pub const DEFAULT_HOLDOUT_SUBJECT_START: u32 = 6;

/// Builds the canonical 24-input, 14-channel [`RigSchema`] bound strictly to
/// [`RigClass::BipedAnatomy`] (`/rig/biped/anatomy`).
///
/// Reuses [`build_default_anatomy_instinct_schema`] for root (`"pelvis"`),
/// metric scale (`1.0`), and all 14 typed [`ANATOMY_CHANNEL_NAMES`], and binds
/// [`PELVIS_INSTINCT_TIPS`] so `schema.input_dim() == PELVIS_INSTINCT_INPUT_DIM`
/// (`24`) and `RigInstinct::from_bytes` validates losslessly.
#[must_use]
pub fn build_pelvis_instinct_schema() -> RigSchema {
    let mut schema = build_default_anatomy_instinct_schema();
    schema.tips = PELVIS_INSTINCT_TIPS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    schema
}

/// One labeled biomechanical training or validation sample with subject identity
/// for leak-free holdout splitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvisInstinctSample {
    pub features: PelvisInstinctFeatures,
    pub target: AnatomyBusChannels,
    pub subject_id: u32,
}

/// Dataset of coupled pelvic kinematic/physiology samples with strict
/// subject-level train/holdout separation.
#[derive(Clone, Debug, PartialEq)]
pub struct PelvisInstinctDataset {
    pub samples: Vec<PelvisInstinctSample>,
    /// Subjects with `subject_id < holdout_subject_start` form the training set;
    /// subjects with `subject_id >= holdout_subject_start` form the unseen holdout set.
    pub holdout_subject_start: u32,
    /// Deterministic seed used to generate synthetic samples (if any).
    pub seed: u64,
}

impl PelvisInstinctDataset {
    /// Creates a dataset with explicit samples and holdout subject boundary.
    #[must_use]
    pub fn new(samples: Vec<PelvisInstinctSample>, holdout_subject_start: u32, seed: u64) -> Self {
        Self {
            samples,
            holdout_subject_start,
            seed,
        }
    }

    /// Total number of samples across train and holdout splits.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when the dataset contains zero samples.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns training samples (`subject_id < holdout_subject_start`).
    #[must_use]
    pub fn train_samples(&self) -> Vec<PelvisInstinctSample> {
        self.samples
            .iter()
            .copied()
            .filter(|s| s.subject_id < self.holdout_subject_start)
            .collect()
    }

    /// Returns unseen holdout samples (`subject_id >= holdout_subject_start`).
    #[must_use]
    pub fn holdout_samples(&self) -> Vec<PelvisInstinctSample> {
        self.samples
            .iter()
            .copied()
            .filter(|s| s.subject_id >= self.holdout_subject_start)
            .collect()
    }

    /// Appends extra sanitized samples (for example from [`ingest_clip_frames`]).
    pub fn extend_samples(&mut self, extra: impl IntoIterator<Item = PelvisInstinctSample>) {
        for s in extra {
            self.samples.push(PelvisInstinctSample {
                features: s.features.sanitized(),
                target: s.target.sanitized(),
                subject_id: s.subject_id,
            });
        }
    }

    /// Deterministic coupled biomechanical generator covering both Female
    /// (`sex_sign = -1.0`) and Male (`sex_sign = +1.0`) anatomies across
    /// `subject_id = 0..8` (holding out unseen subjects `6..8`).
    ///
    /// Covers 12 rich biomechanical regimes per subject:
    /// Rest, IdleBreathing, Walk/Run GaitSway, DeepSquat, WideAbduction,
    /// HighLegLift, ArousalRamp (0..1), PelvicFloorPulse (Kegel wave),
    /// ThrustRecoil, ColdReflex, WarmRelax, and Mixed combinations.
    ///
    /// Every sample drives a real [`AnatomyActionController`] strictly from the
    /// non-leaked kinematic/physiology trajectory (zero target leakage).
    #[must_use]
    pub fn generate_biomechanical(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut samples = Vec::with_capacity(DEFAULT_SUBJECT_COUNT as usize * 180);

        for subject_id in 0..DEFAULT_SUBJECT_COUNT {
            // Even subjects: Female (-1.0); odd subjects: Male (+1.0).
            // Train 0..6 => 3 Female + 3 Male; Holdout 6..8 => 1 Female + 1 Male.
            let sex_sign = if subject_id % 2 == 0 { -1.0f32 } else { 1.0f32 };

            // Subtle per-subject physiological individuality (~±3%) so unseen
            // holdout subjects test honest cross-subject generalization.
            let subj_hr_bias = rng.range(-3.5, 3.5);
            let subj_gain = 1.0 + rng.range(-0.028, 0.028);
            let subj_tone_bias = rng.range(-0.015, 0.015);

            // 12 regimes × 15 samples = 180 samples per subject (1,440 total:
            // 1,080 train across subjects 0..6, 360 holdout across subjects 6..8).
            for regime in 0..12u32 {
                let count = 15usize;
                for step in 0..count {
                    let u = (step as f32 + 0.5) / count as f32;
                    let sample = synthesize_regime_sample(
                        subject_id,
                        sex_sign,
                        subj_hr_bias,
                        subj_gain,
                        subj_tone_bias,
                        regime,
                        u,
                        &mut rng,
                    );
                    samples.push(sample);
                }
            }
        }

        Self {
            samples,
            holdout_subject_start: DEFAULT_HOLDOUT_SUBJECT_START,
            seed,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_regime_sample(
    subject_id: u32,
    sex_sign: f32,
    subj_hr_bias: f32,
    subj_gain: f32,
    subj_tone_bias: f32,
    regime: u32,
    u: f32,
    rng: &mut SplitMix64,
) -> PelvisInstinctSample {
    let mut f = PelvisInstinctFeatures {
        sex_sign,
        ..PelvisInstinctFeatures::default()
    };

    let action: AnatomyActionId;
    let intensity: f32;
    let mut base_hr = 68.0f32 + subj_hr_bias;
    let mut breath_rate = 14.0f32;
    let mut skin_temp_c = 32.0f32;
    let mut bone_restore_cmd = 0.35f32;

    match regime {
        // 0: Autonomic Rest
        0 => {
            action = AnatomyActionId::AutonomicRest;
            intensity = rng.range(0.05, 0.30);
            f.breath_phase = (u * TAU + rng.range(-0.2, 0.2)).sin();
            f.pelvis_pitch = rng.range(-0.06, 0.06);
            f.pelvis_roll = rng.range(-0.04, 0.04);
            f.hip_l_flex = rng.range(-0.05, 0.08);
            f.hip_r_flex = rng.range(-0.05, 0.08);
            f.hip_l_abd = rng.range(0.0, 0.12);
            f.hip_r_abd = rng.range(0.0, 0.12);
            f.arousal_drive = rng.range(0.0, 0.08);
            f.pf_command = rng.range(0.0, 0.06);
            f.thermal_delta = rng.range(-0.12, 0.12);
        }
        // 1: Idle Breathing + subtle postural weight shift
        1 => {
            action = AnatomyActionId::AutonomicRest;
            intensity = rng.range(0.15, 0.45);
            let ph = u * TAU;
            f.breath_phase = ph.sin();
            f.pelvis_pitch = 0.10 * ph.sin() + rng.range(-0.05, 0.05);
            f.pelvis_roll = 0.14 * ph.cos() + rng.range(-0.04, 0.04);
            f.pelvis_yaw = 0.08 * (ph * 0.5).sin();
            f.hip_l_flex = 0.08 + 0.06 * ph.sin();
            f.hip_r_flex = 0.08 - 0.06 * ph.sin();
            f.hip_l_abd = rng.range(0.02, 0.18);
            f.hip_r_abd = rng.range(0.02, 0.18);
            f.pelvis_accel = [0.05 * ph.cos(), 0.08 * ph.sin(), 0.03 * ph.sin()];
            f.arousal_drive = rng.range(0.0, 0.18);
            f.pf_command = rng.range(0.02, 0.14);
            f.thermal_delta = rng.range(-0.20, 0.25);
            breath_rate = rng.range(11.0, 18.0);
        }
        // 2: Walk / Run Gait Sway & Hip Swing
        2 => {
            action = AnatomyActionId::LocomotionSway;
            let run_mix = rng.range(0.25, 1.0);
            intensity = run_mix;
            let phi = u * TAU + rng.range(-0.15, 0.15);
            let s = phi.sin();
            let c = phi.cos();
            f.gait_phase_sin = s;
            f.gait_phase_cos = c;
            f.breath_phase = (phi * 0.5).sin();
            let stride = 0.35 + 0.55 * run_mix;
            f.hip_l_flex = stride * s;
            f.hip_r_flex = -stride * s;
            f.hip_l_abd = 0.08 + 0.10 * c.max(0.0);
            f.hip_r_abd = 0.08 + 0.10 * (-c).max(0.0);
            f.hip_l_rot = 0.15 * c;
            f.hip_r_rot = -0.15 * c;
            f.pelvis_pitch = 0.12 * run_mix + 0.08 * (2.0 * phi).sin();
            f.pelvis_roll = 0.22 * run_mix * s;
            f.pelvis_yaw = 0.26 * run_mix * c;
            f.pelvis_accel = [
                0.65 * run_mix * s,
                (0.45 + 0.95 * run_mix) * (2.0 * phi).sin().abs(),
                0.40 * run_mix * c,
            ];
            f.pelvis_ang_vel = [0.35 * run_mix * c, 0.55 * run_mix * s, 0.45 * run_mix * c];
            base_hr = 88.0 + 62.0 * run_mix + subj_hr_bias;
            breath_rate = 18.0 + 16.0 * run_mix;
            f.arousal_drive = rng.range(0.0, 0.20);
            f.pf_command = rng.range(0.05, 0.22);
            f.thermal_delta = rng.range(0.05, 0.45);
        }
        // 3: Deep Squat
        3 => {
            action = AnatomyActionId::AutonomicRest;
            let depth = 0.45 + 0.55 * u;
            intensity = depth;
            f.hip_l_flex = (0.75 + 0.65 * depth + rng.range(-0.05, 0.05)).clamp(-1.5, 1.5);
            f.hip_r_flex = (0.75 + 0.65 * depth + rng.range(-0.05, 0.05)).clamp(-1.5, 1.5);
            f.hip_l_abd = 0.22 + 0.36 * depth;
            f.hip_r_abd = 0.22 + 0.36 * depth;
            f.hip_l_rot = -0.20 * depth;
            f.hip_r_rot = -0.20 * depth;
            f.pelvis_pitch = 0.28 + 0.35 * depth;
            f.pelvis_accel = [0.0, -0.35 * depth, 0.15 * depth];
            f.breath_phase = (u * TAU).sin();
            base_hr = 82.0 + 34.0 * depth + subj_hr_bias;
            f.pf_command = (0.18 + 0.32 * depth + rng.range(-0.04, 0.04)).clamp(0.0, 1.0);
            f.arousal_drive = rng.range(0.0, 0.25);
            f.thermal_delta = rng.range(-0.15, 0.30);
            bone_restore_cmd = 0.45 + 0.20 * depth;
        }
        // 4: Wide Abduction Stretch
        4 => {
            action = AnatomyActionId::AbductionStretch;
            let spread = 0.35 + 0.65 * u;
            intensity = spread;
            f.hip_l_abd = (0.50 + 0.85 * spread + rng.range(-0.04, 0.04)).clamp(-1.0, 1.5);
            f.hip_r_abd = (0.50 + 0.85 * spread + rng.range(-0.04, 0.04)).clamp(-1.0, 1.5);
            f.hip_l_flex = rng.range(0.15, 0.65);
            f.hip_r_flex = rng.range(0.15, 0.65);
            f.hip_l_rot = -0.35 * spread;
            f.hip_r_rot = -0.35 * spread;
            f.pelvis_pitch = -0.15 * spread;
            f.breath_phase = (u * TAU).cos();
            f.arousal_drive = rng.range(0.10, 0.65);
            f.pf_command = rng.range(0.0, 0.15);
            f.contact_cue = rng.range(0.0, 0.35);
            f.thermal_delta = rng.range(-0.10, 0.40);
            base_hr = 76.0 + 28.0 * f.arousal_drive + subj_hr_bias;
        }
        // 5: High Leg Lift (asymmetric single-leg flexion + roll)
        5 => {
            action = AnatomyActionId::AbductionStretch;
            let lift = 0.45 + 0.55 * u;
            intensity = lift;
            let left_up = rng.next_f32() > 0.5;
            if left_up {
                f.hip_l_flex = (0.80 + 0.65 * lift).clamp(-1.5, 1.5);
                f.hip_r_flex = rng.range(-0.15, 0.15);
                f.hip_l_abd = 0.30 + 0.45 * lift;
                f.hip_r_abd = rng.range(-0.10, 0.15);
                f.pelvis_roll = 0.32 * lift;
            } else {
                f.hip_r_flex = (0.80 + 0.65 * lift).clamp(-1.5, 1.5);
                f.hip_l_flex = rng.range(-0.15, 0.15);
                f.hip_r_abd = 0.30 + 0.45 * lift;
                f.hip_l_abd = rng.range(-0.10, 0.15);
                f.pelvis_roll = -0.32 * lift;
            }
            f.pelvis_yaw = rng.range(-0.25, 0.25);
            f.pelvis_ang_vel = [0.25 * lift, 0.15 * lift, 0.30 * lift];
            f.arousal_drive = rng.range(0.05, 0.45);
            f.pf_command = rng.range(0.10, 0.35);
            f.thermal_delta = rng.range(-0.20, 0.25);
            base_hr = 80.0 + 30.0 * lift + subj_hr_bias;
        }
        // 6: Arousal Ramp (0..1)
        6 => {
            action = AnatomyActionId::ArousalRamp;
            let arousal = u.clamp(0.0, 1.0);
            intensity = arousal;
            f.arousal_drive = arousal;
            f.breath_phase = (u * TAU * 1.5).sin();
            f.hip_l_abd = 0.10 + 0.45 * arousal + rng.range(-0.06, 0.06);
            f.hip_r_abd = 0.10 + 0.45 * arousal + rng.range(-0.06, 0.06);
            f.hip_l_flex = rng.range(0.0, 0.40);
            f.hip_r_flex = rng.range(0.0, 0.40);
            f.pelvis_pitch = -0.18 * arousal;
            f.pf_command = (0.05 + 0.25 * arousal + rng.range(-0.03, 0.03)).clamp(0.0, 1.0);
            f.contact_cue = (0.15 + 0.75 * arousal + rng.range(-0.08, 0.08)).clamp(0.0, 1.0);
            f.thermal_delta = (0.10 + 0.35 * arousal).clamp(-1.0, 1.0);
            base_hr = 70.0 + 72.0 * arousal + subj_hr_bias;
            breath_rate = 14.0 + 14.0 * arousal;
        }
        // 7: Pelvic Floor Pulse (Kegel wave)
        7 => {
            action = AnatomyActionId::PelvicFloorPulse;
            let wave = (0.5 - 0.5 * (u * TAU * 2.0).cos()).powf(0.85);
            let pf = (0.12 + 0.88 * wave).clamp(0.0, 1.0);
            intensity = pf;
            f.pf_command = pf;
            f.arousal_drive = rng.range(0.15, 0.85);
            f.hip_l_abd = rng.range(0.05, 0.45);
            f.hip_r_abd = rng.range(0.05, 0.45);
            f.pelvis_pitch = -0.10 * pf;
            f.breath_phase = (u * TAU).sin();
            f.contact_cue = rng.range(0.0, 0.50);
            f.thermal_delta = rng.range(-0.15, 0.35);
            base_hr = 76.0 + 48.0 * f.arousal_drive + 16.0 * pf + subj_hr_bias;
            bone_restore_cmd = 0.42 + 0.25 * pf;
        }
        // 8: Thrust & Recoil (inertial acceleration + angular velocity)
        8 => {
            action = AnatomyActionId::ThrustRecoil;
            let drive = 0.40 + 0.60 * rng.next_f32();
            intensity = drive;
            let phi = u * TAU;
            let s = phi.sin();
            let c = phi.cos();
            f.gait_phase_sin = s;
            f.gait_phase_cos = c;
            f.breath_phase = (phi * 0.5).sin();
            f.pelvis_pitch = 0.38 * drive * s;
            f.pelvis_roll = 0.12 * drive * c;
            f.pelvis_accel = [
                0.28 * drive * s,
                0.85 * drive * c,
                (1.60 + 1.80 * drive) * s,
            ];
            f.pelvis_ang_vel = [
                (1.40 + 1.50 * drive) * c,
                0.35 * drive * s,
                0.45 * drive * c,
            ];
            f.hip_l_flex = 0.35 + 0.35 * drive * s;
            f.hip_r_flex = 0.35 + 0.35 * drive * s;
            f.hip_l_abd = 0.25 + 0.35 * drive;
            f.hip_r_abd = 0.25 + 0.35 * drive;
            f.arousal_drive = (0.45 + 0.55 * drive).clamp(0.0, 1.0);
            f.pf_command = (0.20 + 0.55 * drive * s.max(0.0)).clamp(0.0, 1.0);
            f.contact_cue = (0.55 + 0.45 * drive).clamp(0.0, 1.0);
            f.thermal_delta = rng.range(0.15, 0.55);
            base_hr = 105.0 + 58.0 * drive + subj_hr_bias;
            breath_rate = 22.0 + 14.0 * drive;
            bone_restore_cmd = 0.50 + 0.20 * drive;
        }
        // 9: Cold Thermal Reflex
        9 => {
            action = AnatomyActionId::ColdReflex;
            let cold = 0.35 + 0.65 * u;
            intensity = cold;
            f.thermal_delta = -cold;
            skin_temp_c = 32.0 - 16.0 * cold;
            f.hip_l_abd = rng.range(-0.18, 0.08);
            f.hip_r_abd = rng.range(-0.18, 0.08);
            f.hip_l_flex = rng.range(0.05, 0.30);
            f.hip_r_flex = rng.range(0.05, 0.30);
            f.pelvis_pitch = 0.12 * cold;
            f.arousal_drive = rng.range(0.0, 0.20);
            f.pf_command = (0.12 + 0.25 * cold).clamp(0.0, 1.0);
            f.breath_phase = (u * TAU * 1.3).sin();
            base_hr = 74.0 + 18.0 * cold + subj_hr_bias;
        }
        // 10: Warm Relaxation
        10 => {
            action = AnatomyActionId::WarmRelax;
            let warm = 0.35 + 0.65 * u;
            intensity = warm;
            f.thermal_delta = warm;
            skin_temp_c = 32.0 + 8.5 * warm;
            f.hip_l_abd = rng.range(0.10, 0.50);
            f.hip_r_abd = rng.range(0.10, 0.50);
            f.hip_l_flex = rng.range(-0.05, 0.25);
            f.hip_r_flex = rng.range(-0.05, 0.25);
            f.arousal_drive = rng.range(0.0, 0.40);
            f.pf_command = rng.range(0.0, 0.08);
            f.breath_phase = (u * TAU * 0.7).sin();
            base_hr = 60.0 + 14.0 * f.arousal_drive + subj_hr_bias;
            bone_restore_cmd = 0.22;
        }
        // 11: Mixed Multi-Factor Combinations
        _ => {
            let arousal = rng.range(0.0, 1.0);
            let pf = rng.range(0.0, 1.0);
            let thermal = rng.range(-1.0, 1.0);
            let abd = rng.range(-0.15, 1.25);
            let flex = rng.range(-0.20, 1.25);
            let phi = rng.range(0.0, TAU);
            f.hip_l_flex = flex + rng.range(-0.25, 0.25);
            f.hip_r_flex = flex + rng.range(-0.25, 0.25);
            f.hip_l_abd = abd + rng.range(-0.12, 0.12);
            f.hip_r_abd = abd + rng.range(-0.12, 0.12);
            f.hip_l_rot = rng.range(-0.4, 0.4);
            f.hip_r_rot = rng.range(-0.4, 0.4);
            f.pelvis_pitch = rng.range(-0.45, 0.55);
            f.pelvis_roll = rng.range(-0.35, 0.35);
            f.pelvis_yaw = rng.range(-0.35, 0.35);
            f.pelvis_accel = [
                rng.range(-1.2, 1.2),
                rng.range(-1.2, 1.6),
                rng.range(-2.2, 2.2),
            ];
            f.pelvis_ang_vel = [
                rng.range(-1.8, 1.8),
                rng.range(-0.8, 0.8),
                rng.range(-0.8, 0.8),
            ];
            f.gait_phase_sin = phi.sin();
            f.gait_phase_cos = phi.cos();
            f.breath_phase = rng.range(-1.0, 1.0);
            f.arousal_drive = arousal;
            f.pf_command = pf;
            f.thermal_delta = thermal;
            f.contact_cue = rng.range(0.0, 1.0);
            skin_temp_c = if thermal < 0.0 {
                32.0 + 16.0 * thermal
            } else {
                32.0 + 8.5 * thermal
            };
            base_hr = 66.0 + 68.0 * arousal + 24.0 * pf + subj_hr_bias;
            action = if thermal < -0.45 {
                AnatomyActionId::ColdReflex
            } else if pf > 0.62 {
                AnatomyActionId::PelvicFloorPulse
            } else if arousal > 0.55 {
                AnatomyActionId::ArousalRamp
            } else if abd > 0.65 {
                AnatomyActionId::AbductionStretch
            } else {
                AnatomyActionId::AutonomicRest
            };
            intensity = arousal.max(pf).max(thermal.abs()).clamp(0.1, 1.0);
        }
    }

    f.heart_rate_norm = ((base_hr - 55.0) / 120.0).clamp(0.0, 1.5);
    let f = f.sanitized();

    // Compute physically consistent ground-truth channels using a real
    // AnatomyActionController driven strictly from `f` (zero target leakage).
    let target = evaluate_biomechanical_oracle(
        &f,
        action,
        intensity,
        base_hr,
        breath_rate,
        skin_temp_c,
        bone_restore_cmd,
        subj_gain,
        subj_tone_bias,
    );

    PelvisInstinctSample {
        features: f,
        target,
        subject_id,
    }
}

/// Evaluates the coupled biomechanical oracle using [`AnatomyActionController`]
/// strictly from the non-leaked 24-float kinematic + physiology vector `f`.
#[allow(clippy::too_many_arguments)]
fn evaluate_biomechanical_oracle(
    f: &PelvisInstinctFeatures,
    action: AnatomyActionId,
    intensity: f32,
    heart_rate_bpm: f32,
    breath_rate_bpm: f32,
    skin_temp_c: f32,
    bone_restore_cmd: f32,
    subj_gain: f32,
    subj_tone_bias: f32,
) -> AnatomyBusChannels {
    let mean_abd = (0.5 * (f.hip_l_abd + f.hip_r_abd)).clamp(-1.0, 1.5);
    let abd_pos = mean_abd.max(0.0);
    let thigh_abduction_rad = (abd_pos * 0.82).clamp(0.0, 1.1);
    let thigh_squeeze = ((-mean_abd).max(0.0) * 0.85
        + 0.25 * (0.5 * (f.hip_l_flex.max(0.0) + f.hip_r_flex.max(0.0)) * (1.0 - abd_pos).max(0.0)))
    .clamp(0.0, 1.0);

    let accel_mps2 = vec3(
        f.pelvis_accel[0] * 9.81,
        f.pelvis_accel[1] * 9.81,
        f.pelvis_accel[2] * 9.81,
    );
    let accel_mag = (f.pelvis_accel[0].powi(2)
        + f.pelvis_accel[1].powi(2)
        + f.pelvis_accel[2].powi(2))
    .sqrt()
    .clamp(0.0, 4.5);
    let ang_vel_mag = (f.pelvis_ang_vel[0].powi(2)
        + f.pelvis_ang_vel[1].powi(2)
        + f.pelvis_ang_vel[2].powi(2))
    .sqrt()
    .clamp(0.0, 4.5);

    // Step a fresh AnatomyActionController to quasi-steady physiological equilibrium
    // driven strictly by the observable kinematics/physiology (no unobservable phase leak).
    let ctrl_action = match action {
        AnatomyActionId::PelvicFloorPulse | AnatomyActionId::ThrustRecoil => {
            AnatomyActionId::ArousalRamp
        }
        other => other,
    };
    let inputs = AnatomyActionInputs {
        action: ctrl_action,
        intensity: intensity.clamp(0.0, 1.0),
        engorgement_target: f.arousal_drive,
        heart_rate_bpm: heart_rate_bpm.clamp(45.0, 190.0),
        breath_rate_bpm: breath_rate_bpm.clamp(8.0, 40.0),
        skin_temp_c: skin_temp_c.clamp(10.0, 42.0),
        pelvis_accel_mps2: accel_mps2,
        thigh_abduction_rad,
        thigh_squeeze,
        bone_restore_strength: bone_restore_cmd.clamp(0.0, 1.0),
    };
    let mut ctrl = AnatomyActionController::new();
    let mut out = ctrl.step(&inputs, 0.05);
    for _ in 0..18 {
        out = ctrl.step(&inputs, 0.12);
    }
    debug_assert_eq!(out.blood_lost_l, 0.0);
    debug_assert!(out.pooled_blood_l <= MAX_POOLED_BLOOD_L + 1e-6);

    let base = AnatomyBusChannels::from_outputs(&out);

    // Sex weights: male_w = 1 for sex_sign=+1, female_w = 1 for sex_sign=-1.
    let male_w = ((f.sex_sign + 1.0) * 0.5).clamp(0.0, 1.0);
    let female_w = ((1.0 - f.sex_sign) * 0.5).clamp(0.0, 1.0);

    let cold = (-f.thermal_delta).max(0.0);
    let warm = f.thermal_delta.max(0.0);
    let mean_flex = (0.5 * (f.hip_l_flex + f.hip_r_flex)).max(0.0);
    let asym_hip = (f.hip_l_flex - f.hip_r_flex).abs();
    let inertial = (0.22 * accel_mag + 0.16 * ang_vel_mag).clamp(0.0, 1.0);
    let breath_up = (0.5 + 0.5 * f.breath_phase).clamp(0.0, 1.0);

    // Coupled 14-channel biomechanical targets combining AnatomyActionController
    // hemodynamics with deterministic kinematic, pelvic-floor, thermal & sex coupling.
    let bulbospongiosus = (0.22 * base.bulbospongiosus
        + 0.62 * f.pf_command
        + 0.16 * f.arousal_drive * (0.65 + 0.35 * male_w)
        + 0.10 * inertial * f.contact_cue
        + subj_tone_bias)
        * subj_gain;

    let ischiocavernosus = (0.28 * base.ischiocavernosus
        + 0.44 * f.arousal_drive * (0.70 + 0.30 * male_w)
        + 0.34 * f.pf_command
        + 0.08 * inertial)
        * subj_gain;

    let levator_ani = (0.22 * base.levator_ani
        + 0.58 * f.pf_command
        + 0.14 * mean_flex.min(1.2)
        + 0.10 * thigh_squeeze
        + 0.04 * breath_up
        + 0.06 * cold
        + subj_tone_bias)
        * subj_gain;

    let anal_sphincter = (0.20 * base.anal_sphincter
        + 0.64 * f.pf_command
        + 0.12 * cold
        + 0.08 * thigh_squeeze
        + 0.06 * inertial * (1.0 - warm)
        + subj_tone_bias)
        * subj_gain;

    // Cremaster & dartos are strongly expressed in Male anatomy with natural R > L asymmetry.
    let male_scrotal_scale = 0.14 + 0.86 * male_w;
    let dartos_tone = ((0.35 * base.dartos_tone
        + 0.58 * cold
        - 0.24 * warm
        + 0.14 * f.pf_command
        + 0.10 * f.arousal_drive
        + 0.06 * inertial)
        .clamp(0.02, 1.0)
        * male_scrotal_scale
        * subj_gain)
        .clamp(0.0, 1.0);

    let crema_core = (0.30 * base.cremaster_l
        + 0.56 * cold
        - 0.20 * warm
        + 0.20 * f.pf_command
        + 0.14 * f.contact_cue
        + 0.08 * f.arousal_drive)
        .clamp(0.0, 1.0)
        * male_scrotal_scale
        * subj_gain;
    let cremaster_l = (crema_core * 0.92 + 0.03 * f.pelvis_roll.max(0.0)).clamp(0.0, 0.96);
    let cremaster_r =
        (crema_core * 1.05 + 0.018 * cold * male_w + 0.03 * (-f.pelvis_roll).max(0.0))
            .clamp(0.0, 1.0);

    // Labial spread & canal opening are strongly expressed in Female anatomy.
    let female_vulva_scale = 0.08 + 0.92 * female_w;
    let labial_spread = ((0.28 * base.labial_spread
        + 0.54 * (abd_pos / 1.25).clamp(0.0, 1.0)
        + 0.24 * f.arousal_drive
        + 0.10 * asym_hip.min(1.0)
        - 0.22 * thigh_squeeze
        - 0.15 * f.pf_command)
        .clamp(0.0, 1.0)
        * female_vulva_scale
        * subj_gain)
        .clamp(0.0, 1.0);

    // Hood retraction: clitoral hood (Female) / prepuce glide (Male).
    let hood_retraction = ((0.26 * base.hood_retraction
        + 0.54 * f.arousal_drive
        + 0.18 * f.contact_cue
        + 0.16 * (abd_pos / 1.25).clamp(0.0, 1.0) * female_w
        + 0.10 * inertial * male_w)
        * subj_gain)
        .clamp(0.0, 1.0);

    let canal_open = ((0.30 * base.canal_open
        + 0.48 * labial_spread
        + 0.26 * f.arousal_drive * (1.0 - 0.55 * f.pf_command)
        + 0.14 * f.contact_cue)
        * female_vulva_scale
        * subj_gain)
        .clamp(0.0, 1.0);

    let anus_pucker = (0.85 * anal_sphincter.clamp(0.0, 1.0) + 0.15 * f.pf_command)
        .clamp(0.0, 1.0);

    // Hydrostatic fill keeps resting venous fullness >= 0.58 and rises smoothly with arousal.
    let hydrostatic_fill = (0.55 * base.hydrostatic_fill
        + 0.45
            * (0.60
                + 0.36 * f.arousal_drive.powf(0.80)
                + 0.05 * f.pf_command
                + 0.03 * f.heart_rate_norm.min(1.0)
                - 0.04 * cold)
                .clamp(0.55, 1.0))
        .clamp(0.55, 1.0);

    // Moisture: strictly dry at zero arousal/contact, rises smoothly with arousal + female scale.
    let moisture = ((0.35 * base.moisture
        + 0.55 * f.arousal_drive * (0.55 + 0.45 * female_w)
        + 0.18 * f.contact_cue * f.arousal_drive)
        * (1.0 - 0.28 * cold)
        * subj_gain)
        .clamp(0.0, 1.0);

    // Dynamic GN_Tools Bone Restore: stiffens under thrust/Kegel/high arousal, relaxes when warm.
    let bone_restore = (0.30 * base.bone_restore
        + 0.22
        + 0.24 * f.pf_command
        + 0.20 * inertial
        + 0.14 * f.arousal_drive
        - 0.16 * warm
        + 0.08 * cold)
        .clamp(0.10, 0.98);

    AnatomyBusChannels {
        bulbospongiosus,
        ischiocavernosus,
        levator_ani,
        anal_sphincter,
        cremaster_l,
        cremaster_r,
        dartos_tone,
        labial_spread,
        hood_retraction,
        canal_open,
        anus_pucker,
        hydrostatic_fill,
        moisture,
        bone_restore,
    }
    .sanitized()
}

// ============================================================================
// One-Stop Extra-Bone Auto-Partitioning & Multi-Rig Clip Ingestion
// ============================================================================

/// Result of automatically partitioning an arbitrary skeleton's bone list into
/// strictly isolated [`RigClass`] buckets with zero cross-contamination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RigBonePartition {
    /// Detected skeleton-level primary topology class.
    pub primary_class: RigClass,
    pub biped_core: Vec<String>,
    pub biped_face: Vec<String>,
    pub biped_anatomy: Vec<String>,
    pub biped_aux: Vec<String>,
    pub quadruped: Vec<String>,
    pub arachnid: Vec<String>,
    pub avian: Vec<String>,
    pub custom: Vec<(String, Vec<String>)>,
}

impl RigBonePartition {
    /// Returns the slice of bone names assigned to `class`.
    #[must_use]
    pub fn bones_for_class(&self, class: &RigClass) -> &[String] {
        match class {
            RigClass::BipedCore => &self.biped_core,
            RigClass::BipedFace => &self.biped_face,
            RigClass::BipedAnatomy => &self.biped_anatomy,
            RigClass::BipedAux => &self.biped_aux,
            RigClass::Quadruped => &self.quadruped,
            RigClass::Arachnid => &self.arachnid,
            RigClass::Avian => &self.avian,
            RigClass::Custom(slug) => self
                .custom
                .iter()
                .find(|(s, _)| s == slug)
                .map_or(&[], |(_, v)| v.as_slice()),
        }
    }

    /// Returns all non-empty [`RigClass`] buckets present in this partition.
    #[must_use]
    pub fn classes_present(&self) -> Vec<RigClass> {
        let mut out = Vec::new();
        if !self.biped_core.is_empty() {
            out.push(RigClass::BipedCore);
        }
        if !self.biped_face.is_empty() {
            out.push(RigClass::BipedFace);
        }
        if !self.biped_anatomy.is_empty() {
            out.push(RigClass::BipedAnatomy);
        }
        if !self.biped_aux.is_empty() {
            out.push(RigClass::BipedAux);
        }
        if !self.quadruped.is_empty() {
            out.push(RigClass::Quadruped);
        }
        if !self.arachnid.is_empty() {
            out.push(RigClass::Arachnid);
        }
        if !self.avian.is_empty() {
            out.push(RigClass::Avian);
        }
        for (slug, bones) in &self.custom {
            if !bones.is_empty() {
                out.push(RigClass::Custom(slug.clone()));
            }
        }
        out
    }

    /// Total number of partitioned bones across all buckets.
    #[must_use]
    pub fn total_bones(&self) -> usize {
        self.biped_core.len()
            + self.biped_face.len()
            + self.biped_anatomy.len()
            + self.biped_aux.len()
            + self.quadruped.len()
            + self.arachnid.len()
            + self.avian.len()
            + self.custom.iter().map(|(_, v)| v.len()).sum::<usize>()
    }

    /// Creates an empty partition defaulting to [`RigClass::BipedCore`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            primary_class: RigClass::BipedCore,
            biped_core: Vec::new(),
            biped_face: Vec::new(),
            biped_anatomy: Vec::new(),
            biped_aux: Vec::new(),
            quadruped: Vec::new(),
            arachnid: Vec::new(),
            avian: Vec::new(),
            custom: Vec::new(),
        }
    }

    /// Merges another clip's strictly isolated [`RigBonePartition`] into `self`,
    /// preserving per-class isolation and deterministic deduplicated ordering.
    pub fn merge_from(&mut self, other: &Self) {
        let extend_unique = |dst: &mut Vec<String>, src: &[String]| {
            for name in src {
                if !dst.iter().any(|existing| existing == name) {
                    dst.push(name.clone());
                }
            }
        };
        let was_empty = self.total_bones() == 0;
        extend_unique(&mut self.biped_core, &other.biped_core);
        extend_unique(&mut self.biped_face, &other.biped_face);
        extend_unique(&mut self.biped_anatomy, &other.biped_anatomy);
        extend_unique(&mut self.biped_aux, &other.biped_aux);
        extend_unique(&mut self.quadruped, &other.quadruped);
        extend_unique(&mut self.arachnid, &other.arachnid);
        extend_unique(&mut self.avian, &other.avian);
        for (slug, bones) in &other.custom {
            if let Some((_, dst)) = self.custom.iter_mut().find(|(s, _)| s == slug) {
                extend_unique(dst, bones);
            } else if !bones.is_empty() {
                let mut dedup = Vec::with_capacity(bones.len());
                extend_unique(&mut dedup, bones);
                self.custom.push((slug.clone(), dedup));
            }
        }
        if !self.biped_core.is_empty() || !self.biped_anatomy.is_empty() {
            self.primary_class = RigClass::BipedCore;
        } else if was_empty {
            self.primary_class = other.primary_class.clone();
        }
    }
}

/// Automatically classifies and partitions arbitrary skeleton bone names into
/// strictly isolated [`RigClass`] buckets (`BipedCore`, `BipedFace`,
/// `BipedAnatomy`, `BipedAux`, `Quadruped`, `Arachnid`, `Avian`, `Custom`).
///
/// Uses `foreplay_motion::rig_instinct::{is_biped_anatomy_bone, is_biped_face_bone}`
/// plus limb-count and creature topology heuristics so users can feed mixed
/// animation libraries (humanoid, Rosebud, quadruped, 8-legged arachnid, custom)
/// into one pack trainer with zero signal cross-contamination.
#[must_use]
pub fn classify_extra_rig_bones<S: AsRef<str>>(bone_names: &[S]) -> RigBonePartition {
    let primary_class = detect_primary_rig_class(bone_names);
    let mut part = RigBonePartition {
        primary_class: primary_class.clone(),
        biped_core: Vec::new(),
        biped_face: Vec::new(),
        biped_anatomy: Vec::new(),
        biped_aux: Vec::new(),
        quadruped: Vec::new(),
        arachnid: Vec::new(),
        avian: Vec::new(),
        custom: Vec::new(),
    };

    match &primary_class {
        RigClass::Arachnid => {
            part.arachnid = bone_names.iter().map(|s| s.as_ref().to_string()).collect();
        }
        RigClass::Quadruped => {
            part.quadruped = bone_names.iter().map(|s| s.as_ref().to_string()).collect();
        }
        RigClass::Avian => {
            part.avian = bone_names.iter().map(|s| s.as_ref().to_string()).collect();
        }
        RigClass::Custom(slug) => {
            let bones: Vec<String> = bone_names.iter().map(|s| s.as_ref().to_string()).collect();
            if !bones.is_empty() {
                part.custom.push((slug.clone(), bones));
            }
        }
        RigClass::BipedCore
        | RigClass::BipedAnatomy
        | RigClass::BipedFace
        | RigClass::BipedAux => {
            for raw in bone_names {
                let name = raw.as_ref();
                if is_extended_biped_anatomy_bone(name) {
                    part.biped_anatomy.push(name.to_string());
                } else if is_biped_face_bone(name) {
                    part.biped_face.push(name.to_string());
                } else if is_biped_core_bone(name) {
                    part.biped_core.push(name.to_string());
                } else {
                    part.biped_aux.push(name.to_string());
                }
            }
        }
    }

    part
}

fn detect_primary_rig_class<S: AsRef<str>>(bone_names: &[S]) -> RigClass {
    let mut arachnid_tokens = 0usize;
    let mut quadruped_tokens = 0usize;
    let mut avian_tokens = 0usize;
    let mut biped_tokens = 0usize;
    let mut indexed_legs: HashSet<u32> = HashSet::new();
    let mut quad_corners: HashSet<&'static str> = HashSet::new();

    for raw in bone_names {
        let n = raw.as_ref().to_ascii_lowercase();

        if contains_any(
            &n,
            &[
                "spider",
                "arachnid",
                "pedipalp",
                "chelicera",
                "spinneret",
                "cephalothorax",
                "coxa",
                "tarsus",
                "metatarsus",
            ],
        ) {
            arachnid_tokens += 1;
        }
        if let Some(leg_idx) = extract_numbered_leg_index(&n) {
            indexed_legs.insert(leg_idx);
        }

        if contains_any(
            &n,
            &[
                "quadruped",
                "horse",
                "canine",
                "wolf",
                "dog_",
                "feline",
                "deer",
                "hoof",
                "paw",
                "withers",
                "hock",
                "stifle",
                "fetlock",
                "muzzle",
                "snout",
                "foreleg",
                "hindleg",
                "hind_leg",
                "front_leg",
                "back_leg",
                "rear_leg",
            ],
        ) {
            quadruped_tokens += 1;
        }
        if n.starts_with("fl_") || n.contains("_fl_") || n.contains("front_l") || n.contains("fore_l")
        {
            quad_corners.insert("fl");
        }
        if n.starts_with("fr_") || n.contains("_fr_") || n.contains("front_r") || n.contains("fore_r")
        {
            quad_corners.insert("fr");
        }
        if n.starts_with("bl_")
            || n.starts_with("rl_")
            || n.contains("_bl_")
            || n.contains("hind_l")
            || n.contains("back_l")
            || n.contains("rear_l")
        {
            quad_corners.insert("bl");
        }
        if n.starts_with("br_")
            || n.starts_with("rr_")
            || n.contains("_br_")
            || n.contains("hind_r")
            || n.contains("back_r")
            || n.contains("rear_r")
        {
            quad_corners.insert("br");
        }

        if contains_any(
            &n,
            &[
                "avian",
                "bird",
                "wing",
                "feather",
                "beak",
                "talon",
                "alula",
            ],
        ) {
            avian_tokens += 1;
        }

        if is_biped_core_bone(&n)
            || is_biped_face_bone(&n)
            || is_extended_biped_anatomy_bone(&n)
        {
            biped_tokens += 1;
        }
    }

    if arachnid_tokens > 0 || indexed_legs.len() >= 6 {
        return RigClass::Arachnid;
    }
    if quadruped_tokens > 0 || quad_corners.len() >= 3 {
        return RigClass::Quadruped;
    }
    if avian_tokens >= 2 && biped_tokens <= avian_tokens {
        return RigClass::Avian;
    }
    if biped_tokens > 0 {
        return RigClass::BipedCore;
    }

    // Derive deterministic slug for custom non-standard rigs (e.g. tentacles, mechs).
    let slug = bone_names
        .first()
        .map(|s| {
            let first = s.as_ref();
            let prefix = first
                .split(['_', '.', '-', ':', '/'])
                .next()
                .unwrap_or("custom");
            slugify_custom(prefix)
        })
        .unwrap_or_else(|| "custom".to_string());
    RigClass::Custom(slug)
}

fn extract_numbered_leg_index(name_lc: &str) -> Option<u32> {
    let bytes = name_lc.as_bytes();
    let needle = b"leg";
    let mut i = 0;
    while i + needle.len() < bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut j = i + needle.len();
            while j < bytes.len() && matches!(bytes[j], b'_' | b'.' | b'-') {
                j += 1;
            }
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start {
                if let Ok(num) = name_lc[start..j].parse::<u32>() {
                    // Distinguish left/right numbered legs (e.g. L_Leg1..L_Leg4 vs R_Leg1..R_Leg4).
                    let side_offset = if name_lc.starts_with("r_")
                        || name_lc.contains("_r")
                        || name_lc.ends_with(".r")
                        || name_lc.contains("right")
                    {
                        100
                    } else {
                        0
                    };
                    return Some(side_offset + num);
                }
            }
        }
        i += 1;
    }
    None
}

fn is_extended_biped_anatomy_bone(name: &str) -> bool {
    if is_biped_face_bone(name) {
        return false;
    }
    if is_biped_anatomy_bone(name) || AnatomyChannelId::from_name(name).is_some() {
        return true;
    }
    let n = name.to_ascii_lowercase();
    contains_any(
        &n,
        &[
            "cremaster",
            "dartos",
            "bulbospongiosus",
            "ischiocavernosus",
            "levator_ani",
            "sphincter",
            "mons",
            "prepuce",
            "foreskin",
            "introit",
            "vestibule",
            "clitor",
            "rosebud",
        ],
    )
}

fn is_biped_core_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    // Fingers, hair, cloth, and props belong on BipedAux, never BipedCore.
    if contains_any(
        &n,
        &[
            "thumb", "index", "middle", "ring", "pinky", "finger", "hair", "ponytail", "braid",
            "skirt", "cape", "cloth", "ribbon", "ear_", "prop", "weapon", "twist_aux",
        ],
    ) {
        return false;
    }
    contains_any(
        &n,
        &[
            "pelvis",
            "hips",
            "root",
            "spine",
            "lumbar",
            "thoracic",
            "chest",
            "neck",
            "head",
            "clavicle",
            "shoulder",
            "upperarm",
            "upper_arm",
            "arm",
            "forearm",
            "lowerarm",
            "lower_arm",
            "hand",
            "thigh",
            "upleg",
            "up_leg",
            "shin",
            "calf",
            "lowerleg",
            "lower_leg",
            "leftleg",
            "rightleg",
            "leg.l",
            "leg.r",
            "leg_l",
            "leg_r",
            "foot",
            "toe",
        ],
    )
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|k| haystack.contains(k))
}

fn slugify_custom(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "custom".into()
    } else {
        out
    }
}

/// One animation frame from an external animation clip (BVH, GLB, Rosebud, or creature library).
#[derive(Clone, Debug, PartialEq)]
pub struct ClipFrameInput {
    /// Per-bone local rotations aligned with [`AnimationClipInput::bone_names`].
    pub local_rot: Vec<Quat>,
    /// Optional per-bone local position offsets aligned with `bone_names`.
    pub local_pos: Vec<Option<Vec3>>,
    /// Optional pre-extracted 24-float kinematic+physiology features.
    /// When `None`, derived automatically from core hip/pelvis bone rotations.
    pub features: Option<PelvisInstinctFeatures>,
    /// Optional pre-labeled 14-channel targets.
    /// When `None`, extracted strictly from `BipedAnatomy` bones in the clip.
    pub channels: Option<AnatomyBusChannels>,
}

/// Named animation clip with arbitrary skeleton bone names and per-frame poses.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationClipInput {
    pub clip_name: String,
    pub subject_id: u32,
    /// `-1.0` female, `0.0` neutral, `+1.0` male.
    pub sex_sign: f32,
    pub bone_names: Vec<String>,
    pub frames: Vec<ClipFrameInput>,
}

/// Multi-rig ingestion summary produced by [`ingest_clip_frames`].
#[derive(Clone, Debug, PartialEq)]
pub struct IngestedClipBundle {
    /// Per-clip bone partitioning report (`clip_name`, `RigBonePartition`).
    pub partitions: Vec<(String, RigBonePartition)>,
    /// Clean `/rig/biped/anatomy` training samples extracted ONLY from biped clips.
    pub pelvis_samples: Vec<PelvisInstinctSample>,
    /// Sibling creature/non-biped clips kept strictly separated by [`RigClass`]:
    /// `(rig_class, bone_names, frame_count)`.
    pub sibling_bus_frames: Vec<(RigClass, Vec<String>, usize)>,
    /// Number of non-biped clips automatically quarantined away from `/rig/biped/anatomy`.
    pub quarantined_non_biped_clips: usize,
}

/// Ingests arbitrary user animation clips (humanoid, Rosebud, quadruped,
/// arachnid, avian, custom) and partitions bones + frames strictly by
/// [`RigClass`] with zero signal cross-contamination.
#[must_use]
pub fn ingest_clip_frames(clips: &[AnimationClipInput]) -> IngestedClipBundle {
    let mut partitions = Vec::with_capacity(clips.len());
    let mut pelvis_samples = Vec::new();
    let mut sibling_bus_frames = Vec::new();
    let mut quarantined_non_biped_clips = 0usize;

    for clip in clips {
        let part = classify_extra_rig_bones(&clip.bone_names);

        if part.primary_class != RigClass::BipedCore {
            quarantined_non_biped_clips += 1;
            let class_bones = part.bones_for_class(&part.primary_class).to_vec();
            sibling_bus_frames.push((part.primary_class.clone(), class_bones, clip.frames.len()));
            partitions.push((clip.clip_name.clone(), part));
            continue;
        }

        // Locate core pelvis & hip bone indices for kinematic feature extraction.
        let pelvis_idx = find_bone_idx(&clip.bone_names, &["pelvis", "hips"]);
        let hip_l_idx = find_bone_idx(
            &clip.bone_names,
            &["thigh.l", "thigh_l", "leftupleg", "leftleg", "thighl", "l_thigh"],
        );
        let hip_r_idx = find_bone_idx(
            &clip.bone_names,
            &["thigh.r", "thigh_r", "rightupleg", "rightleg", "thighr", "r_thigh"],
        );

        // Collect strictly BipedAnatomy bone indices (never face, aux, or creature bones!).
        let anat_indices: Vec<(usize, Option<AnatomyChannelId>)> = clip
            .bone_names
            .iter()
            .enumerate()
            .filter(|(_, name)| is_extended_biped_anatomy_bone(name))
            .map(|(i, name)| (i, AnatomyChannelId::from_name(name)))
            .collect();

        let has_anatomy_source = !anat_indices.is_empty();
        for (fi, frame) in clip.frames.iter().enumerate() {
            if !has_anatomy_source && frame.channels.is_none() {
                continue;
            }
            let prev_frame = fi.checked_sub(1).and_then(|i| clip.frames.get(i));
            let next_frame = clip.frames.get(fi + 1);
            let features = frame.features.unwrap_or_else(|| {
                derive_features_from_core_bones(
                    frame,
                    prev_frame,
                    next_frame,
                    pelvis_idx,
                    hip_l_idx,
                    hip_r_idx,
                    clip.sex_sign,
                    fi,
                    clip.frames.len(),
                )
            });

            let target = frame
                .channels
                .unwrap_or_else(|| derive_channels_from_anatomy_bones(frame, &anat_indices));

            pelvis_samples.push(PelvisInstinctSample {
                features: features.sanitized(),
                target: target.sanitized(),
                subject_id: clip.subject_id,
            });
        }

        partitions.push((clip.clip_name.clone(), part));
    }

    IngestedClipBundle {
        partitions,
        pelvis_samples,
        sibling_bus_frames,
        quarantined_non_biped_clips,
    }
}

fn find_bone_idx(bone_names: &[String], patterns: &[&str]) -> Option<usize> {
    bone_names.iter().position(|n| {
        let lc = n.to_ascii_lowercase();
        patterns.iter().any(|p| lc.contains(p))
    })
}

#[allow(clippy::too_many_arguments)]
fn derive_features_from_core_bones(
    frame: &ClipFrameInput,
    prev_frame: Option<&ClipFrameInput>,
    next_frame: Option<&ClipFrameInput>,
    pelvis_idx: Option<usize>,
    hip_l_idx: Option<usize>,
    hip_r_idx: Option<usize>,
    sex_sign: f32,
    frame_idx: usize,
    total_frames: usize,
) -> PelvisInstinctFeatures {
    let rot_quat = |f: &ClipFrameInput, idx: Option<usize>| -> Quat {
        let Some(i) = idx else { return Quat::IDENTITY };
        let Some(&q) = f.local_rot.get(i) else {
            return Quat::IDENTITY;
        };
        if q.is_finite() && q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    };
    let pos_vec = |f: &ClipFrameInput, idx: Option<usize>| -> Option<Vec3> {
        let i = idx?;
        f.local_pos
            .get(i)
            .and_then(|p| *p)
            .filter(|v| v.is_finite())
    };
    let pel_q = rot_quat(frame, pelvis_idx);
    let pel = pel_q.to_scaled_axis();
    let hl = rot_quat(frame, hip_l_idx).to_scaled_axis();
    let hr = rot_quat(frame, hip_r_idx).to_scaled_axis();

    // Finite-difference inertial angular velocity and root acceleration (observable kinematics).
    let pelvis_ang_vel = if let Some(prev) = prev_frame {
        let q_prev = rot_quat(prev, pelvis_idx);
        let dq = (q_prev.inverse() * pel_q).normalize();
        let w = dq.to_scaled_axis() * 12.0;
        [w.x, w.y, w.z]
    } else {
        [0.0; 3]
    };
    let pelvis_accel = match (
        prev_frame.and_then(|f| pos_vec(f, pelvis_idx)),
        pos_vec(frame, pelvis_idx),
        next_frame.and_then(|f| pos_vec(f, pelvis_idx)),
    ) {
        (Some(p0), Some(p1), Some(p2)) => {
            let a = (p2 - 2.0 * p1 + p0) * 60.0;
            [a.x, a.y, a.z]
        }
        _ => [0.0; 3],
    };

    let phase = if total_frames > 0 {
        (frame_idx as f32 / total_frames as f32) * TAU
    } else {
        0.0
    };
    PelvisInstinctFeatures {
        hip_l_flex: hl.x / 1.5,
        hip_l_abd: hl.z,
        hip_l_rot: hl.y,
        hip_r_flex: hr.x / 1.5,
        hip_r_abd: -hr.z,
        hip_r_rot: -hr.y,
        pelvis_pitch: pel.x,
        pelvis_roll: pel.z,
        pelvis_yaw: pel.y,
        pelvis_accel,
        pelvis_ang_vel,
        gait_phase_sin: phase.sin(),
        gait_phase_cos: phase.cos(),
        breath_phase: (phase * 0.5).sin(),
        sex_sign,
        ..PelvisInstinctFeatures::default()
    }
    .sanitized()
}

fn derive_channels_from_anatomy_bones(
    frame: &ClipFrameInput,
    anat_indices: &[(usize, Option<AnatomyChannelId>)],
) -> AnatomyBusChannels {
    let mut ch = AnatomyBusChannels {
        hydrostatic_fill: 0.62,
        bone_restore: 0.35,
        ..AnatomyBusChannels::default()
    };
    for &(idx, id_opt) in anat_indices {
        let ang_norm = frame
            .local_rot
            .get(idx)
            .copied()
            .filter(|q| q.is_finite() && q.length_squared() > 1e-12)
            .map_or(0.0, |q| {
                (q.normalize().angle_between(Quat::IDENTITY) / 1.1).clamp(0.0, 1.0)
            });
        let pos_norm = frame
            .local_pos
            .get(idx)
            .and_then(|p| *p)
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| (v.length() / CHANNEL_POS_SCALE_M).clamp(0.0, 1.0));
        let val = ang_norm.max(pos_norm).clamp(0.0, 1.0);
        if let Some(id) = id_opt {
            ch.set(id, val);
        } else {
            // Generic anatomy extra-bone signal smoothly lifts tone & spread without touching face/core.
            ch.bulbospongiosus = ch.bulbospongiosus.max(val * 0.75);
            ch.labial_spread = ch.labial_spread.max(val * 0.65);
        }
    }
    ch.sanitized()
}

// ============================================================================
// Real `RigInstinct` MLP Training & Holdout Validation
// ============================================================================

/// Hyperparameters for deterministic pure-Rust AdamW training of `/rig/biped/anatomy`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvisTrainConfig {
    /// Two hidden layer widths (`sizes = [24, h0, h1, 126]`).
    pub hidden_widths: [usize; 2],
    /// Number of full training epochs.
    pub epochs: usize,
    /// Mini-batch size for Adam updates.
    pub batch_size: usize,
    /// Peak Adam learning rate (cosine-annealed to `0.08 * lr`).
    pub learning_rate: f32,
    /// Decoupled L2 weight decay coefficient.
    pub weight_decay: f32,
    /// Deterministic PRNG seed for weight init and shuffling.
    pub seed: u64,
    /// Number of timed inference iterations used to measure `infer_p50_us`.
    pub bench_iters: usize,
}

impl Default for PelvisTrainConfig {
    fn default() -> Self {
        Self {
            hidden_widths: [48, 32],
            epochs: 260,
            batch_size: 64,
            learning_rate: 0.008,
            weight_decay: 1.0e-4,
            seed: 0x5045_4C56_4953_0001,
            bench_iters: 1_500,
        }
    }
}

/// Output of [`train_pelvis_instinct`]: a verified `FPINST02` [`RigInstinct`]
/// paired with honest unseen-subject holdout metrics and hot-path latency telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainedPelvisInstinct {
    pub instinct: RigInstinct,
    pub metrics: PelvisInstinctMetrics,
    /// Per-channel training-set mean used as the naive baseline predictor.
    pub baseline_mean: [f32; PELVIS_INSTINCT_OUTPUT_DIM],
}

/// Trains a real [`RigInstinct`] (`FPINST02`) bound strictly to
/// [`RigClass::BipedAnatomy`] (`/rig/biped/anatomy`, FNV-1a schema hash) and
/// validates honestly on unseen holdout subjects.
///
/// The internal `24 -> H0 -> H1 -> 14` SiLU (`bend`) MLP is trained with
/// deterministic Xavier init + mini-batch AdamW + cosine annealing, then
/// analytically lifted to the canonical `14 × 9 = 126` [`RigSchema`] output
/// layout so `RigInstinct::from_bytes`, `InstinctPack::from_bytes`,
/// `AnatomyBusChannels::from_prediction`, and zero-alloc
/// [`predict_pelvis_channels_checked`] all agree identically.
#[must_use]
pub fn train_pelvis_instinct(
    dataset: &PelvisInstinctDataset,
    config: &PelvisTrainConfig,
) -> TrainedPelvisInstinct {
    let schema = build_pelvis_instinct_schema();
    debug_assert_eq!(schema.input_dim(), PELVIS_INSTINCT_INPUT_DIM);
    debug_assert_eq!(schema.channels.len(), PELVIS_INSTINCT_OUTPUT_DIM);
    debug_assert!(schema.is_valid());

    let train = dataset.train_samples();
    let holdout = dataset.holdout_samples();
    let eval_holdout: &[PelvisInstinctSample] = if holdout.is_empty() {
        &train
    } else {
        &holdout
    };

    // 1. Compute input standardization strictly on training split (zero leakage).
    let mut mean = vec![0.0f32; PELVIS_INSTINCT_INPUT_DIM];
    let mut scale = vec![1.0f32; PELVIS_INSTINCT_INPUT_DIM];
    let mut target_mean = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];

    if !train.is_empty() {
        let inv_n = 1.0 / train.len() as f32;
        for s in &train {
            let x = s.features.to_array();
            let y = s.target.to_array();
            for i in 0..PELVIS_INSTINCT_INPUT_DIM {
                mean[i] += x[i] * inv_n;
            }
            for k in 0..PELVIS_INSTINCT_OUTPUT_DIM {
                target_mean[k] += y[k] * inv_n;
            }
        }
        let mut var = [0.0f32; PELVIS_INSTINCT_INPUT_DIM];
        for s in &train {
            let x = s.features.to_array();
            for i in 0..PELVIS_INSTINCT_INPUT_DIM {
                let d = x[i] - mean[i];
                var[i] += d * d * inv_n;
            }
        }
        for i in 0..PELVIS_INSTINCT_INPUT_DIM {
            let std = var[i].sqrt();
            scale[i] = if std > 1e-3 { 1.0 / std } else { 1.0 };
        }
    }

    // Pre-standardize training inputs & targets for fast tight-loop backprop.
    let train_x: Vec<[f32; PELVIS_INSTINCT_INPUT_DIM]> = train
        .iter()
        .map(|s| {
            let raw = s.features.to_array();
            let mut norm = [0.0f32; PELVIS_INSTINCT_INPUT_DIM];
            for i in 0..PELVIS_INSTINCT_INPUT_DIM {
                norm[i] = (raw[i] - mean[i]) * scale[i];
            }
            norm
        })
        .collect();
    let train_y: Vec<[f32; PELVIS_INSTINCT_OUTPUT_DIM]> =
        train.iter().map(|s| s.target.to_array()).collect();

    // 2. Initialize compact 24 -> h0 -> h1 -> 14 MLP with Xavier uniform.
    let h0 = config.hidden_widths[0].clamp(8, STACK_MAX_WIDTH);
    let h1 = config.hidden_widths[1].clamp(8, STACK_MAX_WIDTH);
    let dims = [
        PELVIS_INSTINCT_INPUT_DIM,
        h0,
        h1,
        PELVIS_INSTINCT_OUTPUT_DIM,
    ];
    let mut rng = SplitMix64::new(config.seed ^ 0xA076_1D64_78BD_642F);

    let mut weights: Vec<Vec<f32>> = Vec::with_capacity(3);
    let mut biases: Vec<Vec<f32>> = Vec::with_capacity(3);
    for l in 0..3 {
        let fan_in = dims[l];
        let fan_out = dims[l + 1];
        let limit = (6.0 / (fan_in + fan_out) as f32).sqrt();
        let w: Vec<f32> = (0..fan_out * fan_in)
            .map(|_| rng.range(-limit, limit))
            .collect();
        let b = if l == 2 {
            target_mean.to_vec()
        } else {
            vec![0.0f32; fan_out]
        };
        weights.push(w);
        biases.push(b);
    }

    // Adam moment buffers.
    let mut mw: Vec<Vec<f32>> = weights.iter().map(|w| vec![0.0; w.len()]).collect();
    let mut vw: Vec<Vec<f32>> = weights.iter().map(|w| vec![0.0; w.len()]).collect();
    let mut mb: Vec<Vec<f32>> = biases.iter().map(|b| vec![0.0; b.len()]).collect();
    let mut vb: Vec<Vec<f32>> = biases.iter().map(|b| vec![0.0; b.len()]).collect();

    let mut gw: Vec<Vec<f32>> = weights.iter().map(|w| vec![0.0; w.len()]).collect();
    let mut gb: Vec<Vec<f32>> = biases.iter().map(|b| vec![0.0; b.len()]).collect();

    // Reusable per-sample forward/backward scratch buffers (zero inner-loop allocs).
    let mut a1 = vec![0.0f32; h0];
    let mut d1 = vec![0.0f32; h0];
    let mut a2 = vec![0.0f32; h1];
    let mut d2 = vec![0.0f32; h1];
    let mut y_hat = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
    let mut dy = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
    let mut dh2 = vec![0.0f32; h1];
    let mut dh1 = vec![0.0f32; h0];

    let batch_size = config.batch_size.max(1);
    let epochs = config.epochs.max(1);
    let base_lr = if config.learning_rate.is_finite() && config.learning_rate > 0.0 {
        config.learning_rate
    } else {
        0.008
    };
    let weight_decay = if config.weight_decay.is_finite() && config.weight_decay >= 0.0 {
        config.weight_decay
    } else {
        1.0e-4
    };

    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut step_count = 0u32;
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1.0e-8;

    if !train.is_empty() {
        for epoch in 0..epochs {
            // Deterministic Fisher-Yates shuffle.
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }

            let progress = epoch as f32 / epochs as f32;
            let cosine = 0.5 * (1.0 + (core::f32::consts::PI * progress).cos());
            let lr = base_lr * (0.08 + 0.92 * cosine);

            for batch in order.chunks(batch_size) {
                for g in &mut gw {
                    g.fill(0.0);
                }
                for g in &mut gb {
                    g.fill(0.0);
                }

                let inv_b = 1.0 / (batch.len() * PELVIS_INSTINCT_OUTPUT_DIM) as f32;

                for &idx in batch {
                    let x = &train_x[idx];
                    let target = &train_y[idx];

                    // Forward layer 0: 24 -> h0 (SiLU / bend)
                    let w0 = &weights[0];
                    let b0 = &biases[0];
                    for o in 0..h0 {
                        let row = &w0[o * dims[0]..(o + 1) * dims[0]];
                        let mut s = b0[o];
                        for i in 0..dims[0] {
                            s += row[i] * x[i];
                        }
                        let (act, slope) = bend(s);
                        a1[o] = act;
                        d1[o] = slope;
                    }

                    // Forward layer 1: h0 -> h1 (SiLU / bend)
                    let w1 = &weights[1];
                    let b1 = &biases[1];
                    for o in 0..h1 {
                        let row = &w1[o * h0..(o + 1) * h0];
                        let mut s = b1[o];
                        for i in 0..h0 {
                            s += row[i] * a1[i];
                        }
                        let (act, slope) = bend(s);
                        a2[o] = act;
                        d2[o] = slope;
                    }

                    // Forward layer 2: h1 -> 14 (linear)
                    let w2 = &weights[2];
                    let b2 = &biases[2];
                    for o in 0..PELVIS_INSTINCT_OUTPUT_DIM {
                        let row = &w2[o * h1..(o + 1) * h1];
                        let mut s = b2[o];
                        for i in 0..h1 {
                            s += row[i] * a2[i];
                        }
                        y_hat[o] = s;
                        dy[o] = 2.0 * (s - target[o]) * inv_b;
                    }

                    // Backward layer 2 -> dh2
                    dh2.fill(0.0);
                    let gw2 = &mut gw[2];
                    let gb2 = &mut gb[2];
                    for o in 0..PELVIS_INSTINCT_OUTPUT_DIM {
                        let g = dy[o];
                        gb2[o] += g;
                        let off = o * h1;
                        let w_row = &weights[2][off..off + h1];
                        let g_row = &mut gw2[off..off + h1];
                        for i in 0..h1 {
                            g_row[i] += g * a2[i];
                            dh2[i] += g * w_row[i];
                        }
                    }
                    for i in 0..h1 {
                        dh2[i] *= d2[i];
                    }

                    // Backward layer 1 -> dh1
                    dh1.fill(0.0);
                    let gw1 = &mut gw[1];
                    let gb1 = &mut gb[1];
                    for o in 0..h1 {
                        let g = dh2[o];
                        gb1[o] += g;
                        let off = o * h0;
                        let w_row = &weights[1][off..off + h0];
                        let g_row = &mut gw1[off..off + h0];
                        for i in 0..h0 {
                            g_row[i] += g * a1[i];
                            dh1[i] += g * w_row[i];
                        }
                    }
                    for i in 0..h0 {
                        dh1[i] *= d1[i];
                    }

                    // Backward layer 0
                    let gw0 = &mut gw[0];
                    let gb0 = &mut gb[0];
                    for o in 0..h0 {
                        let g = dh1[o];
                        gb0[o] += g;
                        let off = o * dims[0];
                        let g_row = &mut gw0[off..off + dims[0]];
                        for i in 0..dims[0] {
                            g_row[i] += g * x[i];
                        }
                    }
                }

                // AdamW step with gradient clipping.
                step_count = step_count.saturating_add(1);
                let bc1 = 1.0 - BETA1.powi(step_count as i32);
                let bc2 = 1.0 - BETA2.powi(step_count as i32);
                for l in 0..3 {
                    adamw_update(
                        &mut weights[l],
                        &gw[l],
                        &mut mw[l],
                        &mut vw[l],
                        lr,
                        weight_decay,
                        BETA1,
                        BETA2,
                        EPS,
                        bc1,
                        bc2,
                    );
                    adamw_update(
                        &mut biases[l],
                        &gb[l],
                        &mut mb[l],
                        &mut vb[l],
                        lr,
                        0.0,
                        BETA1,
                        BETA2,
                        EPS,
                        bc1,
                        bc2,
                    );
                }
            }
        }
    }

    // 3. Analytically lift the final `h1 -> 14` layer into `h1 -> 126` (`14 × 9`)
    // matching `RigSchema::output_dim()` (`axes(rot_x) + pos_x = 0.08 * v_c`).
    let out_dim = schema.output_dim();
    debug_assert_eq!(out_dim, PELVIS_INSTINCT_OUTPUT_DIM * 9);
    let mut w_lifted = vec![0.0f32; out_dim * h1];
    let mut b_lifted = vec![0.0f32; out_dim];

    for c in 0..PELVIS_INSTINCT_OUTPUT_DIM {
        let base_row = c * 9;
        let src_w = &weights[2][c * h1..(c + 1) * h1];
        let src_b = biases[2][c];

        // Rotation X-axis column: [1, 0, 0]
        b_lifted[base_row] = 1.0;

        // Rotation Y-axis column: [0, 1 - 0.48*v, 0.88*v] => angle <= 1.04*v <= 1.1*v
        let r4 = (base_row + 4) * h1;
        let r5 = (base_row + 5) * h1;
        for i in 0..h1 {
            w_lifted[r4 + i] = -0.48 * src_w[i];
            w_lifted[r5 + i] = 0.88 * src_w[i];
        }
        b_lifted[base_row + 4] = 1.0 - 0.48 * src_b;
        b_lifted[base_row + 5] = 0.88 * src_b;

        // Local position X offset: 0.08 * v_c (exact linear recovery via `/ 0.08`).
        let r6 = (base_row + 6) * h1;
        for i in 0..h1 {
            w_lifted[r6 + i] = CHANNEL_POS_SCALE_M * src_w[i];
        }
        b_lifted[base_row + 6] = CHANNEL_POS_SCALE_M * src_b;
    }

    let sizes = vec![PELVIS_INSTINCT_INPUT_DIM, h0, h1, out_dim];
    let layers = vec![
        (weights[0].clone(), biases[0].clone()),
        (weights[1].clone(), biases[1].clone()),
        (w_lifted, b_lifted),
    ];

    let mut instinct = RigInstinct {
        schema,
        mean,
        scale,
        sizes,
        layers,
        sources: String::new(),
    };

    // 4. Honest validation on train & unseen holdout subjects using the final RigInstinct!
    let train_rmse = eval_dataset_rmse(&instinct, &train);
    let holdout_rmse = eval_dataset_rmse(&instinct, eval_holdout);
    let baseline_rmse = eval_baseline_rmse(&target_mean, eval_holdout);
    let improvement_ratio = if holdout_rmse > 1e-6 {
        baseline_rmse / holdout_rmse
    } else if baseline_rmse > 1e-6 {
        1_000.0
    } else {
        1.0
    };

    // 5. Measure real hot-path inference latency via InstinctBus::route_checked.
    let bus = InstinctBus::new(vec![instinct.clone()]);
    let sample_feat = eval_holdout
        .first()
        .map_or_else(PelvisInstinctFeatures::default, |s| s.features);
    let schema_hash = instinct.schema_hash();
    let infer_p50_us = measure_infer_p50_us(&bus, &sample_feat, schema_hash, config.bench_iters);

    instinct.sources = format!(
        "genny-v5/pelvic_instinct GPL-3.0-only\nseed={:#x} train={} holdout={} holdout_rmse={:.5} baseline_rmse={:.5} improvement={:.2}x schema={:016x}",
        dataset.seed,
        train.len(),
        eval_holdout.len(),
        holdout_rmse,
        baseline_rmse,
        improvement_ratio,
        schema_hash
    );

    let metrics = PelvisInstinctMetrics {
        train_samples: train.len(),
        holdout_samples: eval_holdout.len(),
        train_rmse,
        holdout_rmse,
        baseline_rmse,
        improvement_ratio,
        schema_hash,
        infer_p50_us,
    };

    TrainedPelvisInstinct {
        instinct,
        metrics,
        baseline_mean: target_mean,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn adamw_update(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    weight_decay: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let omb1 = 1.0 - beta1;
    let omb2 = 1.0 - beta2;
    let decay = 1.0 - lr * weight_decay;
    for i in 0..params.len() {
        let g = grads[i].clamp(-5.0, 5.0);
        m[i] = beta1 * m[i] + omb1 * g;
        v[i] = beta2 * v[i] + omb2 * g * g;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        params[i] = params[i] * decay - lr * m_hat / (v_hat.sqrt() + eps);
    }
}

fn eval_dataset_rmse(instinct: &RigInstinct, samples: &[PelvisInstinctSample]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sq_sum = 0.0f64;
    let count = (samples.len() * PELVIS_INSTINCT_OUTPUT_DIM) as f64;
    for s in samples {
        let pred = predict_pelvis_channels_direct(instinct, &s.features).to_array();
        let target = s.target.to_array();
        for k in 0..PELVIS_INSTINCT_OUTPUT_DIM {
            let d = f64::from(pred[k] - target[k]);
            sq_sum += d * d;
        }
    }
    (sq_sum / count).sqrt() as f32
}

fn eval_baseline_rmse(
    baseline_mean: &[f32; PELVIS_INSTINCT_OUTPUT_DIM],
    samples: &[PelvisInstinctSample],
) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sq_sum = 0.0f64;
    let count = (samples.len() * PELVIS_INSTINCT_OUTPUT_DIM) as f64;
    for s in samples {
        let target = s.target.to_array();
        for k in 0..PELVIS_INSTINCT_OUTPUT_DIM {
            let d = f64::from(baseline_mean[k] - target[k]);
            sq_sum += d * d;
        }
    }
    (sq_sum / count).sqrt() as f32
}

fn measure_infer_p50_us(
    bus: &InstinctBus,
    features: &PelvisInstinctFeatures,
    schema_hash: u64,
    iters: usize,
) -> f64 {
    let n = iters.clamp(16, 20_000);
    // Warm up branch predictor and caches.
    for _ in 0..32 {
        let _ = black_box(predict_pelvis_channels_checked(
            bus,
            &RigClass::BipedAnatomy,
            black_box(features),
            Some(schema_hash),
        ));
    }
    // Sample median across 25 batches to minimize timer quantization noise.
    let batches = 25usize;
    let per_batch = (n / batches).max(8);
    let mut batch_us = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..per_batch {
            let res = predict_pelvis_channels_checked(
                bus,
                &RigClass::BipedAnatomy,
                black_box(features),
                Some(schema_hash),
            );
            let _ = black_box(res);
        }
        let elapsed = t0.elapsed().as_secs_f64() * 1_000_000.0;
        batch_us.push(elapsed / per_batch as f64);
    }
    batch_us.sort_by(|a, b| a.total_cmp(b));
    batch_us[batch_us.len() / 2]
}

// ============================================================================
// Zero-Alloc Checked Hot Inference & FPACK02 Pack Serialization
// ============================================================================

/// Zero-allocation, `NaN`/`Inf`-safe, class- & schema-checked hot evaluation of
/// `/rig/biped/anatomy` via [`InstinctBus::route_checked`].
///
/// Rejects `BipedCore`, `BipedFace`, `BipedAux`, `Quadruped`, `Arachnid`,
/// `Avian`, and `Custom` callers with [`RigError::ClassMismatch`], muted buses
/// with [`RigError::BusMuted`], and mismatched hashes with
/// [`RigError::SchemaMismatch`].
pub fn predict_pelvis_channels_checked(
    bus: &InstinctBus,
    class: &RigClass,
    features: &PelvisInstinctFeatures,
    expected_hash: Option<u64>,
) -> Result<AnatomyBusChannels, RigError> {
    let instinct = bus.route_checked(ANATOMY_BUS_NAMESPACE, class, expected_hash)?;
    Ok(predict_pelvis_channels_direct(instinct, features))
}

/// Zero-allocation forward pass on a verified `/rig/biped/anatomy`
/// [`RigInstinct`] matching `RigInstinct::answer` bit-for-bit on the 14
/// canonical scalar channel slots (`c * 9 + 6`).
#[must_use]
pub fn predict_pelvis_channels_direct(
    instinct: &RigInstinct,
    features: &PelvisInstinctFeatures,
) -> AnatomyBusChannels {
    let x = features.to_array();
    let in_dim = instinct.mean.len().min(instinct.scale.len());
    if in_dim == 0 || instinct.layers.is_empty() {
        return AnatomyBusChannels::default();
    }

    // Fast zero-allocation stack path when all hidden layers fit in STACK_MAX_WIDTH.
    let fits_stack = in_dim <= STACK_MAX_WIDTH
        && instinct
            .sizes
            .iter()
            .take(instinct.sizes.len().saturating_sub(1))
            .all(|&w| w <= STACK_MAX_WIDTH);

    if fits_stack {
        let mut buf_a = [0.0f32; STACK_MAX_WIDTH];
        let mut buf_b = [0.0f32; STACK_MAX_WIDTH];
        for i in 0..in_dim {
            let v = if i < PELVIS_INSTINCT_INPUT_DIM { x[i] } else { 0.0 };
            buf_a[i] = (v - instinct.mean[i]) * instinct.scale[i];
        }
        let mut cur_len = in_dim;
        let last_idx = instinct.layers.len() - 1;

        for (l, (w, b)) in instinct.layers.iter().enumerate() {
            let out_len = b.len();
            if l < last_idx {
                if out_len > STACK_MAX_WIDTH || w.len() != out_len * cur_len {
                    return decode_pelvis_output(&instinct.answer(&x));
                }
                for o in 0..out_len {
                    let row = &w[o * cur_len..(o + 1) * cur_len];
                    let mut sum = b[o];
                    for i in 0..cur_len {
                        sum += row[i] * buf_a[i];
                    }
                    buf_b[o] = bend(sum).0;
                }
                buf_a[..out_len].copy_from_slice(&buf_b[..out_len]);
                cur_len = out_len;
            } else {
                // Final layer: evaluate only the 14 canonical position-X slots (c * 9 + 6)
                // when output_dim == 126 (matches `decode_pelvis_output(&instinct.answer(&x))`
                // identically with 9x fewer MACs and zero heap allocation!).
                if out_len == PELVIS_INSTINCT_OUTPUT_DIM * 9 && w.len() == out_len * cur_len {
                    let inv_pos = 1.0 / CHANNEL_POS_SCALE_M;
                    let mut raw_out = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
                    for c in 0..PELVIS_INSTINCT_OUTPUT_DIM {
                        let o = c * 9 + 6;
                        let row = &w[o * cur_len..(o + 1) * cur_len];
                        let mut sum = b[o];
                        for i in 0..cur_len {
                            sum += row[i] * buf_a[i];
                        }
                        raw_out[c] = sum * inv_pos;
                    }
                    return AnatomyBusChannels::from_array(raw_out);
                }
                return decode_pelvis_output(&instinct.answer(&x));
            }
        }
    }

    decode_pelvis_output(&instinct.answer(&x))
}

/// Decodes a flat `RigInstinct::answer` vector (`14 × 9 = 126` floats or
/// `14` floats) into sanitized `[0.0, 1.0]` [`AnatomyBusChannels`].
#[must_use]
pub fn decode_pelvis_output(raw: &[f32]) -> AnatomyBusChannels {
    let mut vals = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
    if raw.len() == PELVIS_INSTINCT_OUTPUT_DIM * 9 {
        let inv_pos = 1.0 / CHANNEL_POS_SCALE_M;
        for c in 0..PELVIS_INSTINCT_OUTPUT_DIM {
            vals[c] = raw[c * 9 + 6] * inv_pos;
        }
    } else {
        for (c, slot) in vals.iter_mut().enumerate() {
            *slot = raw.get(c).copied().unwrap_or(0.0);
        }
    }
    AnatomyBusChannels::from_array(vals)
}

/// Builds a lightweight neutral [`RigInstinct`] (`FPINST02`) for a sibling
/// non-biped bus (e.g. `/rig/quadruped` or `/rig/arachnid`) so multi-bus
/// `FPACK02` containers can carry isolated creature buses alongside
/// `/rig/biped/anatomy` with zero cross-contamination.
#[must_use]
pub fn build_neutral_sibling_bus(
    class: RigClass,
    root: &str,
    tips: &[&str],
    channel_names: &[&str],
    sources: &str,
) -> RigInstinct {
    let clean_root = if root.trim().is_empty() { "Root" } else { root };
    let tip_vec: Vec<String> = if tips.is_empty() {
        vec!["Tip0".to_string()]
    } else {
        tips.iter().map(|s| (*s).to_string()).collect()
    };
    let ch_vec: Vec<RigChannel> = if channel_names.is_empty() {
        vec![RigChannel::new(
            &class,
            "Joint0".to_string(),
            clean_root.to_string(),
            false,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )]
    } else {
        channel_names
            .iter()
            .map(|n| {
                RigChannel::new(
                    &class,
                    (*n).to_string(),
                    clean_root.to_string(),
                    false,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
            })
            .collect()
    };
    let schema = RigSchema::new(class, clean_root.to_string(), 1.0, tip_vec, ch_vec);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    // Neutral identity rotation bias `[1,0,0, 0,1,0]` per 6D channel.
    let mut bias = vec![0.0f32; out_dim];
    for c in 0..schema.channels.len() {
        bias[c * 6] = 1.0;
        bias[c * 6 + 4] = 1.0;
    }
    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, out_dim],
        layers: vec![(vec![0.0; in_dim * out_dim], bias)],
        sources: sources.to_string(),
    }
}

/// Deterministic packaging options for [`build_shareable_fpack02_with_options`].
///
/// Guarantees bit-exact `FPACK02` serialization and identical FNV-1a checksums
/// across repeated builds from identical weights (zero wall-clock telemetry
/// enters the serialized header or payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PelvisPackOptions {
    /// Accurate number of animation clips (or biomechanical regimes) represented
    /// in the pack. When `None`, defaults deterministically to `12` (the 12
    /// biomechanical regimes in [`PelvisInstinctDataset::generate_biomechanical`]).
    pub clip_count: Option<usize>,
    /// Deterministic RFC-3339 UTC timestamp stored in `PackMetadata::created_utc`.
    pub created_utc: String,
    /// Optional extra deterministic provenance strings appended to `metadata.sources`.
    pub extra_sources: Vec<String>,
}

impl Default for PelvisPackOptions {
    fn default() -> Self {
        Self {
            clip_count: None,
            created_utc: "2026-12-26T00:00:00Z".to_string(),
            extra_sources: Vec::new(),
        }
    }
}

/// Packages a trained `/rig/biped/anatomy` [`TrainedPelvisInstinct`] (and any
/// optional sibling buses such as `/rig/quadruped` or `/rig/arachnid`) into a
/// deterministic, shareable checksummed `FPACK02` [`InstinctPack`].
///
/// Wall-clock latency measurements (`trained.metrics.infer_p50_us`) are
/// intentionally excluded from the container metadata so identical weights
/// always serialize to bit-exact `pack.to_bytes()` and identical `fnv1a_64`
/// checksums.
#[must_use]
pub fn build_shareable_fpack02(
    trained: &TrainedPelvisInstinct,
    pack_name: &str,
    author: &str,
    sibling_buses: Vec<RigInstinct>,
) -> InstinctPack {
    build_shareable_fpack02_with_options(
        trained,
        pack_name,
        author,
        sibling_buses,
        &PelvisPackOptions::default(),
    )
}

/// Packages a trained `/rig/biped/anatomy` [`TrainedPelvisInstinct`] and
/// sibling buses into a deterministic `FPACK02` [`InstinctPack`] with explicit
/// [`PelvisPackOptions`] (`clip_count`, `created_utc`, extra provenance).
#[must_use]
pub fn build_shareable_fpack02_with_options(
    trained: &TrainedPelvisInstinct,
    pack_name: &str,
    author: &str,
    sibling_buses: Vec<RigInstinct>,
    options: &PelvisPackOptions,
) -> InstinctPack {
    let mut all_buses = Vec::with_capacity(1 + sibling_buses.len());
    all_buses.push(trained.instinct.clone());
    for sib in sibling_buses {
        if sib.namespace() != ANATOMY_BUS_NAMESPACE {
            all_buses.push(sib);
        }
    }

    // `holdout_rmse` is normalized scalar channel RMSE in `[0, 1]` (stored in
    // `PackMetadata::holdout_err_deg` / `aux_holdout_err_deg` for FPACK02 schema compatibility).
    let holdout_err_4dp = (trained.metrics.holdout_rmse * 10_000.0).round() / 10_000.0;
    let bus_infos: Vec<PackBusInfo> = all_buses
        .iter()
        .map(|b| {
            let is_anat = b.namespace() == ANATOMY_BUS_NAMESPACE;
            PackBusInfo {
                rig_class: b.rig_class().as_label(),
                namespace: b.namespace().to_string(),
                schema_hash: b.schema_hash(),
                root: b.schema.root.clone(),
                tip_count: b.schema.tips.len(),
                channel_count: b.schema.channels.len(),
                holdout_err_deg: if is_anat { holdout_err_4dp } else { 0.0 },
                tips: b.schema.tips.clone(),
                channels: b.schema.channels.iter().map(|c| c.name.clone()).collect(),
            }
        })
        .collect();

    let total_samples = trained.metrics.train_samples + trained.metrics.holdout_samples;
    let hidden_width = trained.instinct.sizes.get(1).copied().unwrap_or(0);
    let clip_count = options.clip_count.unwrap_or(12);
    let description = format!(
        "Cleanroom /rig/biped/anatomy Pelvis Instinct (GPL-3.0-only); train={}, holdout={}, holdout_rmse={:.4} [0,1], baseline_rmse={:.4} [0,1], gain={:.2}x",
        trained.metrics.train_samples,
        trained.metrics.holdout_samples,
        trained.metrics.holdout_rmse,
        trained.metrics.baseline_rmse,
        trained.metrics.improvement_ratio,
    );

    let mut sources = vec![
        "license:GPL-3.0-only".to_string(),
        format!("schema_hash:{:016x}", trained.metrics.schema_hash),
        format!(
            "samples:train={},holdout={}",
            trained.metrics.train_samples, trained.metrics.holdout_samples
        ),
        "metrics_unit:rmse_normalized_[0,1]".to_string(),
        format!(
            "metrics:holdout_rmse={:.5},baseline_rmse={:.5},improvement={:.2}x",
            trained.metrics.holdout_rmse,
            trained.metrics.baseline_rmse,
            trained.metrics.improvement_ratio
        ),
    ];
    sources.extend(options.extra_sources.iter().cloned());

    let metadata = PackMetadata {
        name: pack_name.to_string(),
        author: author.to_string(),
        version: "1.0.0".to_string(),
        description,
        created_utc: options.created_utc.clone(),
        // `PackLicense::Open` is the canonical open-shareable FPACK02 header value;
        // exact SPDX `GPL-3.0-only` provenance is recorded in description & sources.
        license: PackLicense::Open.as_str().to_string(),
        shareable: true,
        clip_count,
        frame_count: total_samples,
        holdout_err_deg: holdout_err_4dp,
        hidden_width,
        rig_mode: "multi-bus".to_string(),
        aux_channel_count: ANATOMY_CHANNEL_COUNT,
        aux_holdout_err_deg: holdout_err_4dp,
        aux_channels: ANATOMY_CHANNEL_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        buses: bus_infos,
        sources,
        ..PackMetadata::default()
    };

    InstinctPack::new_multi_bus(metadata, None, all_buses)
}

/// Decodes and validates an `FPACK02` byte buffer, verifying its FNV-1a
/// checksum and extracting the isolated `/rig/biped/anatomy` [`RigInstinct`].
pub fn load_pelvis_instinct_from_fpack02(
    bytes: &[u8],
) -> Result<(InstinctPack, RigInstinct), PackError> {
    let pack = InstinctPack::from_bytes(bytes)?;
    let Some(bus) = pack.bus(ANATOMY_BUS_NAMESPACE) else {
        return Err(PackError::InvalidInstinct);
    };
    if bus.rig_class() != &RigClass::BipedAnatomy
        || bus.schema.input_dim() != PELVIS_INSTINCT_INPUT_DIM
        || bus.schema.channels.len() != ANATOMY_CHANNEL_COUNT
    {
        return Err(PackError::InvalidInstinct);
    }
    for (ch, &expected_name) in bus.schema.channels.iter().zip(ANATOMY_CHANNEL_NAMES.iter()) {
        if ch.name != expected_name {
            return Err(PackError::InvalidInstinct);
        }
    }
    let cloned = bus.clone();
    Ok((pack, cloned))
}

/// Saves a shareable `FPACK02` [`InstinctPack`] to disk and returns the exact
/// serialized byte length and FNV-1a 64-bit checksum of the written file.
pub fn save_fpack02_file(
    pack: &InstinctPack,
    path: impl AsRef<Path>,
) -> Result<(usize, u64), PackError> {
    let bytes = pack.to_bytes();
    let checksum = fnv1a_64(&bytes);
    std::fs::write(path, &bytes).map_err(|e| PackError::Io(e.to_string()))?;
    Ok((bytes.len(), checksum))
}

/// Loads, checksum-verifies, and extracts the `/rig/biped/anatomy` bus from a
/// `.fipack` (`FPACK02`) file on disk.
pub fn load_fpack02_file(
    path: impl AsRef<Path>,
) -> Result<(InstinctPack, RigInstinct), PackError> {
    let bytes = std::fs::read(path).map_err(|e| PackError::Io(e.to_string()))?;
    load_pelvis_instinct_from_fpack02(&bytes)
}

// ============================================================================
// Batch Animation Folder Loader (.bvh + .json) & Multi-Rig Folder Trainer (G3)
// ============================================================================

/// Hard size cap for a single `.bvh` or `.json` animation file (64 MiB).
const MAX_CLIP_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Hard cap on frames per clip to prevent OOM on adversarial/corrupt files.
const MAX_CLIP_FRAMES: usize = 250_000;
/// Hard recursion depth limit for cleanroom JSON parsing.
const MAX_JSON_DEPTH: usize = 64;

/// Summary of recursively scanning and ingesting a batch animation folder or
/// single clip file (`.bvh` / `.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderIngestSummary {
    pub files_scanned: usize,
    pub bvh_clips: usize,
    pub json_clips: usize,
    pub total_frames: usize,
    pub partition: RigBonePartition,
    pub skipped_files: Vec<String>,
}

impl FolderIngestSummary {
    /// Empty summary for biomechanical-only runs (`clips_path = None`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            files_scanned: 0,
            bvh_clips: 0,
            json_clips: 0,
            total_frames: 0,
            partition: RigBonePartition::empty(),
            skipped_files: Vec::new(),
        }
    }
}

/// Output of [`train_pelvis_instinct_from_folder`]: the trained
/// `/rig/biped/anatomy` brain, deterministic multi-bus `FPACK02` container,
/// folder ingest summary, and exact list of non-biped sibling bus namespaces
/// trained with real weights.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainedFolderPack {
    pub trained_pelvis: TrainedPelvisInstinct,
    pub pack: InstinctPack,
    pub summary: FolderIngestSummary,
    pub sibling_buses_trained: Vec<String>,
}

/// Recursively loads `.bvh` (via `foreplay_motion::bvh::parse`) and `.json`
/// animation clips from a directory or single file in deterministic sorted path
/// order, partitioning all discovered bones strictly by [`RigClass`] with zero
/// cross-contamination.
///
/// Never panics on corrupt, truncated, or empty files: during directory scans,
/// malformed or unsupported files are recorded in `summary.skipped_files`; for
/// a nonexistent path or malformed single file, returns a clean `Err(String)`.
pub fn load_animation_clips_from_path(
    path: &Path,
) -> Result<(Vec<AnimationClipInput>, FolderIngestSummary), String> {
    if !path.exists() {
        return Err(format!(
            "animation clip path does not exist: {}",
            path.display()
        ));
    }

    let is_single_file = path.is_file();
    let mut skipped_files = Vec::new();
    let files = if is_single_file {
        vec![path.to_path_buf()]
    } else if path.is_dir() {
        let mut collected = Vec::new();
        collect_sorted_files(path, &mut collected, &mut skipped_files);
        collected
    } else {
        return Err(format!(
            "animation clip path is neither a file nor directory: {}",
            path.display()
        ));
    };

    let mut summary = FolderIngestSummary {
        files_scanned: 0,
        bvh_clips: 0,
        json_clips: 0,
        total_frames: 0,
        partition: RigBonePartition::empty(),
        skipped_files,
    };
    let mut clips = Vec::new();
    let mut next_train_subject: u32 = 0;
    let mut next_holdout_subject: u32 = DEFAULT_HOLDOUT_SUBJECT_START;

    for file_path in &files {
        summary.files_scanned += 1;
        let rel_label = relative_clip_label(path, file_path);
        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        if ext != "bvh" && ext != "json" {
            let msg = format!("{rel_label}: unsupported extension '.{ext}'");
            if is_single_file {
                return Err(msg);
            }
            summary.skipped_files.push(msg);
            continue;
        }

        match std::fs::metadata(file_path) {
            Ok(meta) if meta.len() > MAX_CLIP_FILE_BYTES => {
                let msg = format!(
                    "{rel_label}: file size {} exceeds limit {} bytes",
                    meta.len(),
                    MAX_CLIP_FILE_BYTES
                );
                if is_single_file {
                    return Err(msg);
                }
                summary.skipped_files.push(msg);
                continue;
            }
            Ok(meta) if meta.len() == 0 => {
                let msg = format!("{rel_label}: empty file");
                if is_single_file {
                    return Err(msg);
                }
                summary.skipped_files.push(msg);
                continue;
            }
            Err(e) => {
                let msg = format!("{rel_label}: metadata error: {e}");
                if is_single_file {
                    return Err(msg);
                }
                summary.skipped_files.push(msg);
                continue;
            }
            Ok(_) => {}
        }

        let text = match std::fs::read_to_string(file_path) {
            Ok(t) => t,
            Err(e) => {
                let msg = format!("{rel_label}: UTF-8 read error: {e}");
                if is_single_file {
                    return Err(msg);
                }
                summary.skipped_files.push(msg);
                continue;
            }
        };

        let clip_name = clip_name_from_label(&rel_label);
        let default_subject_id = if is_holdout_clip_name(&clip_name) {
            let id = next_holdout_subject;
            next_holdout_subject = next_holdout_subject.saturating_add(1);
            id
        } else {
            let id = next_train_subject % DEFAULT_HOLDOUT_SUBJECT_START;
            next_train_subject = next_train_subject.saturating_add(1);
            id
        };

        let parsed = if ext == "bvh" {
            load_bvh_clip(&text, &clip_name, default_subject_id)
        } else {
            load_json_clip(&text, &clip_name, default_subject_id)
        };

        match parsed {
            Ok(clip) => {
                if ext == "bvh" {
                    summary.bvh_clips += 1;
                } else {
                    summary.json_clips += 1;
                }
                summary.total_frames += clip.frames.len();
                let part = classify_extra_rig_bones(&clip.bone_names);
                summary.partition.merge_from(&part);
                clips.push(clip);
            }
            Err(reason) => {
                let msg = format!("{rel_label}: {reason}");
                if is_single_file {
                    return Err(msg);
                }
                summary.skipped_files.push(msg);
            }
        }
    }

    Ok((clips, summary))
}

/// One-stop multi-rig pack trainer: ingests an optional folder (or single file)
/// of `.bvh` / `.json` animation clips, partitions every skeleton strictly by
/// [`RigClass`] with zero crossfire, trains `/rig/biped/anatomy` with unseen
/// holdout validation, trains real non-zero sibling [`RigInstinct`] MLP weights
/// for every non-biped rig class actually present (`Quadruped`, `Arachnid`,
/// `Avian`, `Custom`), and builds a bit-exact deterministic `FPACK02` container.
///
/// When `clips_path` is `None`, trains clean biomechanical `/rig/biped/anatomy`
/// with zero fake dummy sibling buses.
pub fn train_pelvis_instinct_from_folder(
    clips_path: Option<&Path>,
    cfg: &PelvisTrainConfig,
    pack_name: &str,
    author: &str,
) -> Result<TrainedFolderPack, String> {
    let Some(path) = clips_path else {
        let dataset = PelvisInstinctDataset::generate_biomechanical(cfg.seed);
        let trained_pelvis = train_pelvis_instinct(&dataset, cfg);
        let opts = PelvisPackOptions {
            clip_count: Some(12),
            extra_sources: vec!["source_mode:biomechanical_only".to_string()],
            ..PelvisPackOptions::default()
        };
        let pack = build_shareable_fpack02_with_options(
            &trained_pelvis,
            pack_name,
            author,
            Vec::new(),
            &opts,
        );
        return Ok(TrainedFolderPack {
            trained_pelvis,
            pack,
            summary: FolderIngestSummary::empty(),
            sibling_buses_trained: Vec::new(),
        });
    };

    let (clips, summary) = load_animation_clips_from_path(path)?;
    let bundle = ingest_clip_frames(&clips);

    // 1. Collect per-clip real biped anatomy samples so holdout splits stay
    // strictly clip-isolated (zero frame leakage between train and holdout!).
    let mut biped_clip_groups: Vec<(String, Vec<PelvisInstinctSample>)> = Vec::new();
    let mut sibling_clip_groups: BTreeMap<String, (RigClass, Vec<&AnimationClipInput>)> =
        BTreeMap::new();

    for (clip, (_, part)) in clips.iter().zip(bundle.partitions.iter()) {
        if part.primary_class == RigClass::BipedCore {
            let single = ingest_clip_frames(std::slice::from_ref(clip));
            if !single.pelvis_samples.is_empty() {
                biped_clip_groups.push((clip.clip_name.clone(), single.pelvis_samples));
            }
        } else {
            let ns = part.primary_class.namespace();
            sibling_clip_groups
                .entry(ns)
                .or_insert_with(|| (part.primary_class.clone(), Vec::new()))
                .1
                .push(clip);
        }
    }

    // 2. Build clean train / unseen-holdout dataset for `/rig/biped/anatomy`.
    let dataset = build_folder_pelvis_dataset(&biped_clip_groups, cfg.seed);
    let trained_pelvis = train_pelvis_instinct(&dataset, cfg);

    // 3. Train REAL non-zero sibling RigInstinct MLPs for every non-biped class
    // actually present in the folder (sorted deterministically by OSC namespace).
    let mut sibling_buses = Vec::with_capacity(sibling_clip_groups.len());
    let mut sibling_buses_trained = Vec::with_capacity(sibling_clip_groups.len());
    for (ns, (class, class_clips)) in sibling_clip_groups {
        if let Some(bus) = train_sibling_rig_instinct(class, &class_clips, cfg) {
            sibling_buses_trained.push(ns);
            sibling_buses.push(bus);
        }
    }

    let loaded_clips = summary.bvh_clips + summary.json_clips;
    let opts = PelvisPackOptions {
        clip_count: Some(if loaded_clips > 0 { loaded_clips } else { 12 }),
        extra_sources: vec![format!(
            "folder_ingest:bvh={},json={},frames={},siblings={}",
            summary.bvh_clips,
            summary.json_clips,
            summary.total_frames,
            sibling_buses_trained.len()
        )],
        ..PelvisPackOptions::default()
    };

    let pack = build_shareable_fpack02_with_options(
        &trained_pelvis,
        pack_name,
        author,
        sibling_buses,
        &opts,
    );

    Ok(TrainedFolderPack {
        trained_pelvis,
        pack,
        summary,
        sibling_buses_trained,
    })
}

fn build_folder_pelvis_dataset(
    biped_clip_groups: &[(String, Vec<PelvisInstinctSample>)],
    seed: u64,
) -> PelvisInstinctDataset {
    if biped_clip_groups.is_empty() {
        return PelvisInstinctDataset::generate_biomechanical(seed);
    }

    // Check if clips already carry an explicit holdout split (`subject_id >= 6` and `< 6`).
    let has_train = biped_clip_groups.iter().any(|(_, samples)| {
        samples
            .iter()
            .any(|s| s.subject_id < DEFAULT_HOLDOUT_SUBJECT_START)
    });
    let has_holdout = biped_clip_groups.iter().any(|(_, samples)| {
        samples
            .iter()
            .any(|s| s.subject_id >= DEFAULT_HOLDOUT_SUBJECT_START)
    });

    let mut real_train = Vec::new();
    let mut real_holdout = Vec::new();

    if has_train && has_holdout {
        for (_, samples) in biped_clip_groups {
            for &s in samples {
                if s.subject_id >= DEFAULT_HOLDOUT_SUBJECT_START {
                    real_holdout.push(s);
                } else {
                    real_train.push(s);
                }
            }
        }
    } else if biped_clip_groups.len() >= 2 {
        // Hold out the last max(1, N/4) unseen clips cleanly by clip identity.
        let holdout_clip_count = (biped_clip_groups.len() / 4).max(1);
        let split_at = biped_clip_groups.len() - holdout_clip_count;
        for (ci, (_, samples)) in biped_clip_groups.iter().enumerate() {
            let subj = if ci >= split_at {
                DEFAULT_HOLDOUT_SUBJECT_START + (ci - split_at) as u32
            } else {
                (ci as u32) % DEFAULT_HOLDOUT_SUBJECT_START
            };
            for &s in samples {
                let mut item = s;
                item.subject_id = subj;
                if ci >= split_at {
                    real_holdout.push(item);
                } else {
                    real_train.push(item);
                }
            }
        }
    } else {
        // Single biped clip: hold out contiguous tail 25% if enough frames exist.
        let (_, samples) = &biped_clip_groups[0];
        if samples.len() >= 8 {
            let hold_n = (samples.len() / 4).max(2);
            let split_at = samples.len() - hold_n;
            for (i, &s) in samples.iter().enumerate() {
                let mut item = s;
                if i >= split_at {
                    item.subject_id = DEFAULT_HOLDOUT_SUBJECT_START;
                    real_holdout.push(item);
                } else {
                    item.subject_id = 0;
                    real_train.push(item);
                }
            }
        } else {
            for &s in samples {
                let mut item = s;
                item.subject_id = 0;
                real_train.push(item);
            }
        }
    }

    // If real clip count is small, blend lightweight deterministic biomechanical
    // regularization into the training split (and supply holdout if real holdout
    // was empty) without drowning out real user clip dynamics.
    let mut combined = Vec::with_capacity(real_train.len() + real_holdout.len() + 64);
    combined.extend_from_slice(&real_train);
    combined.extend_from_slice(&real_holdout);

    if real_holdout.is_empty() {
        let bio = PelvisInstinctDataset::generate_biomechanical(seed);
        combined.extend(bio.samples);
    } else if real_train.len() < 48 {
        let bio = PelvisInstinctDataset::generate_biomechanical(seed);
        let bio_train = bio.train_samples();
        let reg_budget = (48 - real_train.len()).min(24);
        if !bio_train.is_empty() && reg_budget > 0 {
            let stride = (bio_train.len() / reg_budget).max(1);
            for (k, s) in bio_train.into_iter().step_by(stride).take(reg_budget).enumerate() {
                let mut item = s;
                item.subject_id = (k as u32) % DEFAULT_HOLDOUT_SUBJECT_START;
                combined.push(item);
            }
        }
    }

    PelvisInstinctDataset::new(combined, DEFAULT_HOLDOUT_SUBJECT_START, seed)
}

/// Trains a real 2-layer SiLU (`bend`) [`RigInstinct`] (`FPINST02`) for a
/// non-biped creature class (`Quadruped`, `Arachnid`, `Avian`, `Custom`)
/// directly from its isolated clips using Xavier init + AdamW over 6D bone
/// rotations (`foreplay_motion::instinct::axes`).
fn train_sibling_rig_instinct(
    class: RigClass,
    clips: &[&AnimationClipInput],
    cfg: &PelvisTrainConfig,
) -> Option<RigInstinct> {
    // 1. Collect deduplicated bone roster across all clips of this RigClass.
    let mut all_bones: Vec<String> = Vec::new();
    for clip in clips {
        for name in &clip.bone_names {
            if !name.trim().is_empty() && !all_bones.iter().any(|b| b == name) {
                all_bones.push(name.clone());
            }
        }
    }
    if all_bones.is_empty() {
        return None;
    }

    let root = all_bones[0].clone();

    // Select effector/tip bones deterministically.
    let mut tips: Vec<String> = all_bones
        .iter()
        .skip(1)
        .filter(|name| {
            let lc = name.to_ascii_lowercase();
            contains_any(
                &lc,
                &[
                    "hoof", "paw", "foot", "tip", "tarsus", "end", "claw", "hand", "head",
                    "tail", "wing", "barrel", "effector",
                ],
            )
        })
        .take(8)
        .cloned()
        .collect();
    if tips.is_empty() {
        tips = all_bones.iter().skip(1).take(4).cloned().collect();
    }
    if tips.is_empty() {
        tips.push("Tip0".to_string());
    }

    // Output channels: non-root bones (up to 64 for compact, fast sibling packs).
    let channel_names: Vec<String> = if all_bones.len() > 1 {
        all_bones.iter().skip(1).take(64).cloned().collect()
    } else {
        vec![root.clone()]
    };
    let channels: Vec<RigChannel> = channel_names
        .iter()
        .map(|name| {
            RigChannel::new(
                &class,
                name.clone(),
                root.clone(),
                false,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )
        })
        .collect();

    let schema = RigSchema::new(class, root.clone(), 1.0, tips.clone(), channels);
    if !schema.is_valid() {
        return None;
    }

    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();

    // 2. Build `(x, y)` pairs from real clip frames.
    let mut xs: Vec<Vec<f32>> = Vec::new();
    let mut ys: Vec<Vec<f32>> = Vec::new();
    for clip in clips {
        let bone_idx = |target: &str| -> Option<usize> {
            clip.bone_names.iter().position(|n| n == target)
        };
        let root_idx = bone_idx(&root);
        let tip_indices: Vec<Option<usize>> = tips.iter().map(|t| bone_idx(t)).collect();
        let ch_indices: Vec<Option<usize>> =
            channel_names.iter().map(|c| bone_idx(c)).collect();

        for (fi, frame) in clip.frames.iter().enumerate() {
            let root_rot = root_idx
                .and_then(|i| frame.local_rot.get(i).copied())
                .filter(|q| q.is_finite() && q.length_squared() > 1e-12)
                .map_or(Quat::IDENTITY, Quat::normalize);
            let root_pos = root_idx
                .and_then(|i| frame.local_pos.get(i).and_then(|p| *p))
                .filter(|v| v.is_finite())
                .unwrap_or(Vec3::ZERO);
            let inv_root = root_rot.inverse();

            let mut x = vec![0.0f32; in_dim];
            for (k, &t_idx) in tip_indices.iter().enumerate() {
                let rel = if let Some(p) = t_idx
                    .and_then(|i| frame.local_pos.get(i).and_then(|p| *p))
                    .filter(|v| v.is_finite())
                {
                    inv_root * (p - root_pos)
                } else if let Some(q) = t_idx
                    .and_then(|i| frame.local_rot.get(i).copied())
                    .filter(|q| q.is_finite() && q.length_squared() > 1e-12)
                {
                    let qn = q.normalize();
                    qn * Vec3::Y + qn.to_scaled_axis() * 0.5
                } else {
                    let ph = (fi as f32 / clip.frames.len().max(1) as f32) * TAU + k as f32;
                    vec3(ph.sin() * 0.25, 1.0, ph.cos() * 0.25)
                };
                x[k * 3..k * 3 + 3].copy_from_slice(&rel.to_array());
            }
            let up = (inv_root * Vec3::Y).to_array();
            let base = tips.len() * 3;
            x[base..base + 3].copy_from_slice(&up);

            let mut y = vec![0.0f32; out_dim];
            for (c, &c_idx) in ch_indices.iter().enumerate() {
                let q = c_idx
                    .and_then(|i| frame.local_rot.get(i).copied())
                    .filter(|q| q.is_finite() && q.length_squared() > 1e-12)
                    .map_or(Quat::IDENTITY, Quat::normalize);
                y[c * 6..c * 6 + 6].copy_from_slice(&axes(q));
            }
            xs.push(x);
            ys.push(y);
        }
    }

    if xs.is_empty() {
        return None;
    }

    // 3. Input standardization & target mean.
    let n = xs.len();
    let inv_n = 1.0 / n as f32;
    let mut mean = vec![0.0f32; in_dim];
    let mut scale = vec![1.0f32; in_dim];
    let mut y_mean = vec![0.0f32; out_dim];
    for i in 0..n {
        for j in 0..in_dim {
            mean[j] += xs[i][j] * inv_n;
        }
        for k in 0..out_dim {
            y_mean[k] += ys[i][k] * inv_n;
        }
    }
    let mut var = vec![0.0f32; in_dim];
    for x in &xs {
        for j in 0..in_dim {
            let d = x[j] - mean[j];
            var[j] += d * d * inv_n;
        }
    }
    for j in 0..in_dim {
        let std = var[j].sqrt();
        scale[j] = if std > 1e-3 { 1.0 / std } else { 1.0 };
    }
    let norm_x: Vec<Vec<f32>> = xs
        .iter()
        .map(|x| {
            (0..in_dim)
                .map(|j| (x[j] - mean[j]) * scale[j])
                .collect()
        })
        .collect();

    // 4. Deterministic 2-layer MLP (`in_dim -> hidden -> out_dim`) trained with AdamW.
    let hidden = in_dim.clamp(16, 48);
    let ns_hash = fnv1a_64(schema.namespace.as_bytes());
    let mut rng = SplitMix64::new(cfg.seed ^ ns_hash ^ 0x51B1_1B65_0000_0001);

    let lim0 = (6.0 / (in_dim + hidden) as f32).sqrt();
    let lim1 = (6.0 / (hidden + out_dim) as f32).sqrt();
    let mut w0: Vec<f32> = (0..hidden * in_dim)
        .map(|_| rng.range(-lim0, lim0))
        .collect();
    let mut b0 = vec![0.0f32; hidden];
    let mut w1: Vec<f32> = (0..out_dim * hidden)
        .map(|_| rng.range(-lim1, lim1))
        .collect();
    let mut b1 = y_mean;

    let mut mw0 = vec![0.0f32; w0.len()];
    let mut vw0 = vec![0.0f32; w0.len()];
    let mut mb0 = vec![0.0f32; b0.len()];
    let mut vb0 = vec![0.0f32; b0.len()];
    let mut mw1 = vec![0.0f32; w1.len()];
    let mut vw1 = vec![0.0f32; w1.len()];
    let mut mb1 = vec![0.0f32; b1.len()];
    let mut vb1 = vec![0.0f32; b1.len()];

    let mut gw0 = vec![0.0f32; w0.len()];
    let mut gb0 = vec![0.0f32; b0.len()];
    let mut gw1 = vec![0.0f32; w1.len()];
    let mut gb1 = vec![0.0f32; b1.len()];

    let mut a1 = vec![0.0f32; hidden];
    let mut d1 = vec![0.0f32; hidden];
    let mut dh1 = vec![0.0f32; hidden];

    let epochs = (cfg.epochs / 2).clamp(40, 120);
    let batch_size = cfg.batch_size.clamp(8, 32);
    let base_lr = if cfg.learning_rate.is_finite() && cfg.learning_rate > 0.0 {
        cfg.learning_rate
    } else {
        0.008
    };
    let weight_decay = if cfg.weight_decay.is_finite() && cfg.weight_decay >= 0.0 {
        cfg.weight_decay
    } else {
        1.0e-4
    };

    let mut order: Vec<usize> = (0..n).collect();
    let mut step_count = 0u32;
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1.0e-8;

    for epoch in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let progress = epoch as f32 / epochs as f32;
        let cosine = 0.5 * (1.0 + (core::f32::consts::PI * progress).cos());
        let lr = base_lr * (0.10 + 0.90 * cosine);

        for batch in order.chunks(batch_size) {
            gw0.fill(0.0);
            gb0.fill(0.0);
            gw1.fill(0.0);
            gb1.fill(0.0);
            let inv_b = 1.0 / (batch.len() * out_dim) as f32;

            for &idx in batch {
                let x = &norm_x[idx];
                let target = &ys[idx];

                for o in 0..hidden {
                    let row = &w0[o * in_dim..(o + 1) * in_dim];
                    let mut s = b0[o];
                    for i in 0..in_dim {
                        s += row[i] * x[i];
                    }
                    let (act, slope) = bend(s);
                    a1[o] = act;
                    d1[o] = slope;
                }

                dh1.fill(0.0);
                for o in 0..out_dim {
                    let off = o * hidden;
                    let w_row = &w1[off..off + hidden];
                    let mut s = b1[o];
                    for i in 0..hidden {
                        s += w_row[i] * a1[i];
                    }
                    let g = 2.0 * (s - target[o]) * inv_b;
                    gb1[o] += g;
                    let g_row = &mut gw1[off..off + hidden];
                    for i in 0..hidden {
                        g_row[i] += g * a1[i];
                        dh1[i] += g * w_row[i];
                    }
                }
                for i in 0..hidden {
                    dh1[i] *= d1[i];
                }
                for o in 0..hidden {
                    let g = dh1[o];
                    gb0[o] += g;
                    let off = o * in_dim;
                    let g_row = &mut gw0[off..off + in_dim];
                    for i in 0..in_dim {
                        g_row[i] += g * x[i];
                    }
                }
            }

            step_count = step_count.saturating_add(1);
            let bc1 = 1.0 - BETA1.powi(step_count as i32);
            let bc2 = 1.0 - BETA2.powi(step_count as i32);
            adamw_update(
                &mut w0, &gw0, &mut mw0, &mut vw0, lr, weight_decay, BETA1, BETA2, EPS, bc1, bc2,
            );
            adamw_update(
                &mut b0, &gb0, &mut mb0, &mut vb0, lr, 0.0, BETA1, BETA2, EPS, bc1, bc2,
            );
            adamw_update(
                &mut w1, &gw1, &mut mw1, &mut vw1, lr, weight_decay, BETA1, BETA2, EPS, bc1, bc2,
            );
            adamw_update(
                &mut b1, &gb1, &mut mb1, &mut vb1, lr, 0.0, BETA1, BETA2, EPS, bc1, bc2,
            );
        }
    }

    let mut instinct = RigInstinct {
        schema,
        mean,
        scale,
        sizes: vec![in_dim, hidden, out_dim],
        layers: vec![(w0, b0), (w1, b1)],
        sources: String::new(),
    };

    let mut sq_sum = 0.0f64;
    for (x, y) in xs.iter().zip(ys.iter()) {
        let pred = instinct.answer(x);
        for (p, t) in pred.iter().zip(y.iter()) {
            let d = f64::from(*p - *t);
            sq_sum += d * d;
        }
    }
    let rmse = (sq_sum / (n * out_dim) as f64).sqrt() as f32;

    instinct.sources = format!(
        "genny-v5/pelvic_instinct sibling GPL-3.0-only\nnamespace={} clips={} frames={} rmse_6d={:.5} schema={:016x}",
        instinct.namespace(),
        clips.len(),
        n,
        rmse,
        instinct.schema_hash()
    );
    Some(instinct)
}

fn collect_sorted_files(dir: &Path, out: &mut Vec<PathBuf>, skipped: &mut Vec<String>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            skipped.push(format!("{}: read_dir error: {e}", dir.display()));
            return;
        }
    };
    let mut children: Vec<PathBuf> = Vec::new();
    for entry in entries {
        match entry {
            Ok(e) => children.push(e.path()),
            Err(e) => skipped.push(format!("{}: dir entry error: {e}", dir.display())),
        }
    }
    children.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));

    for child in children {
        let meta = match std::fs::symlink_metadata(&child) {
            Ok(m) => m,
            Err(e) => {
                skipped.push(format!("{}: stat error: {e}", child.display()));
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            skipped.push(format!("{}: skipped symlink", child.display()));
            continue;
        }
        if meta.is_dir() {
            collect_sorted_files(&child, out, skipped);
        } else if meta.is_file() {
            out.push(child);
        }
    }
}

fn relative_clip_label(base: &Path, file: &Path) -> String {
    let rel = if base.is_dir() {
        file.strip_prefix(base).unwrap_or(file)
    } else {
        file.file_name().map(Path::new).unwrap_or(file)
    };
    rel.to_string_lossy().replace('\\', "/")
}

fn clip_name_from_label(rel_label: &str) -> String {
    let stripped = match rel_label.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => rel_label,
    };
    stripped.to_string()
}

fn is_holdout_clip_name(name: &str) -> bool {
    let lc = name.to_ascii_lowercase();
    contains_any(&lc, &["holdout", "heldout", "_val", "/val", "validation", "_test", "/test"])
}

fn infer_sex_sign(clip_name: &str, bone_names: &[String]) -> f32 {
    let lc = clip_name.to_ascii_lowercase();
    if contains_any(&lc, &["female", "woman", "vulva", "labia", "rosebud"]) {
        return -1.0;
    }
    if contains_any(&lc, &["male", "man_", "_man", "penis", "scrot", "cremaster"]) {
        return 1.0;
    }
    let mut female_hits = 0usize;
    let mut male_hits = 0usize;
    for b in bone_names {
        let bl = b.to_ascii_lowercase();
        if contains_any(&bl, &["vulva", "labia", "clit", "vagina", "canal_open", "vestibule"]) {
            female_hits += 1;
        }
        if contains_any(&bl, &["penis", "shaft", "glans", "scrot", "testis", "cremaster", "dartos"])
        {
            male_hits += 1;
        }
    }
    if female_hits > male_hits {
        -1.0
    } else if male_hits > female_hits {
        1.0
    } else {
        0.0
    }
}

/// Panic-proof pre-validation before invoking `foreplay_motion::bvh::parse`.
fn prevalidate_bvh_text(text: &str) -> Result<(), String> {
    let mut tok = text.split_whitespace();
    let mut saw_root = false;
    let mut saw_motion = false;

    while let Some(t) = tok.next() {
        match t {
            "ROOT" => {
                saw_root = true;
                if tok.next().is_none() {
                    return Err("bvh: missing ROOT joint name".into());
                }
            }
            "CHANNELS" => {
                let count_s = tok
                    .next()
                    .ok_or_else(|| "bvh: missing CHANNELS count".to_string())?;
                let count = count_s
                    .parse::<f32>()
                    .map_err(|_| format!("bvh: invalid CHANNELS count '{count_s}'"))?;
                if !count.is_finite() || !(0.0..=12.0).contains(&count) {
                    return Err(format!("bvh: CHANNELS count out of bounds: {count}"));
                }
            }
            "MOTION" => {
                saw_motion = true;
                break;
            }
            _ => {}
        }
    }

    if !saw_root {
        return Err("bvh: missing ROOT joint before MOTION".into());
    }
    if !saw_motion {
        return Err("bvh: missing MOTION section".into());
    }
    if tok.next() != Some("Frames:") {
        return Err("bvh: expected 'Frames:'".into());
    }
    let frames_s = tok
        .next()
        .ok_or_else(|| "bvh: missing frame count".to_string())?;
    let frames_f = frames_s
        .parse::<f32>()
        .map_err(|_| format!("bvh: invalid frame count '{frames_s}'"))?;
    if !frames_f.is_finite() || frames_f < 1.0 || frames_f > MAX_CLIP_FRAMES as f32 {
        return Err(format!("bvh: frame count out of bounds: {frames_f}"));
    }
    if (tok.next(), tok.next()) != (Some("Frame"), Some("Time:")) {
        return Err("bvh: expected 'Frame Time:'".into());
    }
    let dt_s = tok
        .next()
        .ok_or_else(|| "bvh: missing frame time".to_string())?;
    let dt = dt_s
        .parse::<f32>()
        .map_err(|_| format!("bvh: invalid frame time '{dt_s}'"))?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("bvh: non-positive frame time {dt}"));
    }
    Ok(())
}

fn load_bvh_clip(
    text: &str,
    clip_name: &str,
    default_subject_id: u32,
) -> Result<AnimationClipInput, String> {
    prevalidate_bvh_text(text)?;
    let (mut skel, mut clip) = bvh::parse(text, 1.0).map_err(|e| e.to_string())?;
    if skel.names.is_empty() || clip.rot.is_empty() {
        return Err("bvh: clip has zero joints or zero frames".into());
    }

    // Normalize cm/mm-authored BVHs into metres while keeping metre-authored BVHs intact.
    let max_offset = skel
        .offsets
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v.length())
        .fold(0.0f32, f32::max);
    if max_offset > 500.0 {
        let reparsed = bvh::parse(text, 0.001).map_err(|e| e.to_string())?;
        skel = reparsed.0;
        clip = reparsed.1;
    } else if max_offset > 5.0 {
        let reparsed = bvh::parse(text, 0.01).map_err(|e| e.to_string())?;
        skel = reparsed.0;
        clip = reparsed.1;
    }

    let n_bones = skel.names.len();
    let sex_sign = infer_sex_sign(clip_name, &skel.names);
    let mut frames = Vec::with_capacity(clip.rot.len());
    for (fi, rots) in clip.rot.into_iter().enumerate() {
        let clean_rot: Vec<Quat> = rots
            .into_iter()
            .map(|q| {
                if q.is_finite() && q.length_squared() > 1e-12 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                }
            })
            .collect();
        let mut local_pos = vec![None; n_bones];
        if let Some(&rp) = clip.root.get(fi) {
            if rp.is_finite() {
                local_pos[0] = Some(rp);
            }
        }
        frames.push(ClipFrameInput {
            local_rot: clean_rot,
            local_pos,
            features: None,
            channels: None,
        });
    }

    Ok(AnimationClipInput {
        clip_name: clip_name.to_string(),
        subject_id: default_subject_id,
        sex_sign,
        bone_names: skel.names,
        frames,
    })
}

// ----------------------------------------------------------------------------
// Cleanroom Zero-Dependency JSON Clip Parser
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            Self::Obj(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Num(n) if n.is_finite() => Some(*n as f32),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Num(n) if n.is_finite() && *n >= 0.0 && *n <= (MAX_CLIP_FRAMES as f64) => {
                Some(n.round() as usize)
            }
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

struct ClipJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ClipJsonParser<'a> {
    fn parse(text: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            bytes: text.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("json: trailing data at byte {}", p.pos));
        }
        Ok(val)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("json: nesting depth exceeded".into());
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("json: unexpected end of input".into());
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.consume_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.consume_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.consume_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonVal::Num),
            other => Err(format!(
                "json: unexpected byte 0x{other:02x} at offset {}",
                self.pos
            )),
        }
    }

    fn consume_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("json: invalid literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("json: expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("json: expected ',' or '}}' at offset {}", self.pos)),
            }
        }
        Ok(JsonVal::Obj(entries))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("json: expected ',' or ']' at offset {}", self.pos)),
            }
        }
        Ok(JsonVal::Arr(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("json: expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err("json: unterminated escape".into());
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "json: short \\u escape".to_string())?;
                            let hex_s = std::str::from_utf8(hex)
                                .map_err(|_| "json: bad \\u escape".to_string())?;
                            let code = u32::from_str_radix(hex_s, 16)
                                .map_err(|_| "json: invalid \\u hex".to_string())?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            } else {
                                out.push('\u{FFFD}');
                            }
                        }
                        _ => return Err("json: unsupported escape".into()),
                    }
                }
                0x00..=0x1F => return Err("json: unescaped control character".into()),
                _ => {
                    // Preserve multi-byte UTF-8 sequences cleanly.
                    let start = self.pos - 1;
                    if b < 0x80 {
                        out.push(b as char);
                    } else {
                        let width = if b & 0xE0 == 0xC0 {
                            2
                        } else if b & 0xF0 == 0xE0 {
                            3
                        } else if b & 0xF8 == 0xF0 {
                            4
                        } else {
                            return Err("json: invalid UTF-8 lead byte".into());
                        };
                        let end = start + width;
                        let slice = self
                            .bytes
                            .get(start..end)
                            .ok_or_else(|| "json: truncated UTF-8".to_string())?;
                        let s = std::str::from_utf8(slice)
                            .map_err(|_| "json: invalid UTF-8".to_string())?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
        }
        Err("json: unterminated string".into())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut digits = 0usize;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
                digits += 1;
            } else {
                break;
            }
        }
        if digits == 0 {
            return Err(format!("json: invalid number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let mut frac = 0usize;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                    frac += 1;
                } else {
                    break;
                }
            }
            if frac == 0 {
                return Err(format!("json: trailing decimal point at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut exp = 0usize;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                    exp += 1;
                } else {
                    break;
                }
            }
            if exp == 0 {
                return Err(format!("json: incomplete exponent at offset {start}"));
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "json: invalid number bytes".to_string())?;
        let val = s
            .parse::<f64>()
            .map_err(|_| format!("json: unparseable number '{s}'"))?;
        if !val.is_finite() {
            return Err(format!("json: non-finite number '{s}'"));
        }
        Ok(val)
    }
}

fn load_json_clip(
    text: &str,
    default_name: &str,
    default_subject_id: u32,
) -> Result<AnimationClipInput, String> {
    let root = ClipJsonParser::parse(text)?;

    // Format B (bare top-level array of channel-keyframe tracks): `[ { "bone": ..., "keyframes": [...] }, ... ]`
    if let Some(arr) = root.as_arr() {
        return parse_json_channel_tracks(arr, default_name, default_subject_id, None);
    }

    if root.as_obj().is_none() {
        return Err("json: top-level value must be an object or channel-keyframe array".into());
    }

    let clip_name = root
        .get("name")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_name)
        .to_string();

    let subject_id = root
        .get("subject_id")
        .and_then(JsonVal::as_usize)
        .map(|v| v as u32)
        .unwrap_or(default_subject_id);

    let explicit_sex = root.get("sex_sign").and_then(JsonVal::as_f32).or_else(|| {
        root.get("sex").and_then(JsonVal::as_str).map(|s| {
            let lc = s.to_ascii_lowercase();
            if lc.starts_with('f') {
                -1.0
            } else if lc.starts_with('m') {
                1.0
            } else {
                0.0
            }
        })
    });

    // Optional fps validation (must be positive if provided).
    if let Some(fps_val) = root.get("fps") {
        let Some(fps) = fps_val.as_f32() else {
            return Err("json: 'fps' must be a finite number".into());
        };
        if fps <= 0.0 {
            return Err("json: 'fps' must be > 0".into());
        }
    }

    // Format B (object with `"channels"` or `"tracks"` array).
    if let Some(tracks) = root
        .get("channels")
        .or_else(|| root.get("tracks"))
        .and_then(JsonVal::as_arr)
    {
        if root.get("frames").is_none() {
            return parse_json_channel_tracks(tracks, &clip_name, subject_id, explicit_sex);
        }
    }

    // Format A (frame-oriented `{ "name", "fps", "bones", "frames" }`).
    let bones_arr = root
        .get("bones")
        .or_else(|| root.get("bone_names"))
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "json: missing 'bones' array (or 'channels'/'tracks' array)".to_string())?;
    let mut bone_names = Vec::with_capacity(bones_arr.len());
    for b in bones_arr {
        let Some(name) = b.as_str() else {
            return Err("json: every entry in 'bones' must be a string".into());
        };
        if name.trim().is_empty() {
            return Err("json: bone name must not be empty".into());
        }
        bone_names.push(name.to_string());
    }
    if bone_names.is_empty() {
        return Err("json: 'bones' array must not be empty".into());
    }

    let frames_arr = root
        .get("frames")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "json: missing 'frames' array".to_string())?;
    if frames_arr.is_empty() {
        return Err("json: 'frames' array must not be empty".into());
    }
    if frames_arr.len() > MAX_CLIP_FRAMES {
        return Err(format!(
            "json: frame count {} exceeds limit {}",
            frames_arr.len(),
            MAX_CLIP_FRAMES
        ));
    }

    let n_bones = bone_names.len();
    let mut frames = Vec::with_capacity(frames_arr.len());
    for fval in frames_arr {
        frames.push(parse_json_frame(fval, n_bones)?);
    }

    let sex_sign = explicit_sex.unwrap_or_else(|| infer_sex_sign(&clip_name, &bone_names));

    Ok(AnimationClipInput {
        clip_name,
        subject_id,
        sex_sign,
        bone_names,
        frames,
    })
}

fn parse_json_frame(fval: &JsonVal, n_bones: usize) -> Result<ClipFrameInput, String> {
    let mut local_rot = vec![Quat::IDENTITY; n_bones];
    let mut local_pos = vec![None; n_bones];
    let mut features = None;
    let mut channels = None;

    if let Some(arr) = fval.as_arr() {
        for (i, item) in arr.iter().take(n_bones).enumerate() {
            local_rot[i] = parse_json_quat(item)?;
        }
        return Ok(ClipFrameInput {
            local_rot,
            local_pos,
            features,
            channels,
        });
    }

    if fval.as_obj().is_none() {
        return Err("json: frame must be an object or array".into());
    }

    if let Some(rot_arr) = fval
        .get("rot")
        .or_else(|| fval.get("local_rot"))
        .or_else(|| fval.get("rotations"))
        .and_then(JsonVal::as_arr)
    {
        for (i, item) in rot_arr.iter().take(n_bones).enumerate() {
            local_rot[i] = parse_json_quat(item)?;
        }
    }

    if let Some(pos_arr) = fval
        .get("pos")
        .or_else(|| fval.get("local_pos"))
        .or_else(|| fval.get("positions"))
        .and_then(JsonVal::as_arr)
    {
        for (i, item) in pos_arr.iter().take(n_bones).enumerate() {
            local_pos[i] = parse_json_opt_vec3(item)?;
        }
    }

    if let Some(feat_val) = fval.get("features") {
        features = Some(parse_json_features(feat_val)?);
    }
    if let Some(ch_val) = fval.get("channels") {
        channels = Some(parse_json_channels(ch_val)?);
    }

    Ok(ClipFrameInput {
        local_rot,
        local_pos,
        features,
        channels,
    })
}

fn parse_json_channel_tracks(
    tracks: &[JsonVal],
    clip_name: &str,
    subject_id: u32,
    explicit_sex: Option<f32>,
) -> Result<AnimationClipInput, String> {
    if tracks.is_empty() {
        return Err("json: channel-keyframe array must not be empty".into());
    }

    struct ParsedTrack {
        bone: String,
        keyframes: Vec<(usize, Quat, Option<Vec3>)>,
    }

    let mut parsed_tracks = Vec::with_capacity(tracks.len());
    let mut max_frame = 0usize;

    for track in tracks {
        let bone = track
            .get("bone")
            .or_else(|| track.get("name"))
            .and_then(JsonVal::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "json: channel track missing 'bone' or 'name'".to_string())?
            .to_string();

        let mut kfs: Vec<(usize, Quat, Option<Vec3>)> = Vec::new();
        if let Some(kf_arr) = track.get("keyframes").and_then(JsonVal::as_arr) {
            for (idx, kf) in kf_arr.iter().enumerate() {
                let frame_idx = kf
                    .get("frame")
                    .or_else(|| kf.get("t"))
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(idx);
                let q = if let Some(rv) = kf.get("rot").or_else(|| kf.get("local_rot")) {
                    parse_json_quat(rv)?
                } else if let Some(sv) = kf.get("value").and_then(JsonVal::as_f32) {
                    Quat::from_rotation_x(sv.clamp(0.0, 1.0) * 1.1)
                } else {
                    Quat::IDENTITY
                };
                let p = match kf.get("pos").or_else(|| kf.get("local_pos")) {
                    Some(pv) => parse_json_opt_vec3(pv)?,
                    None => None,
                };
                max_frame = max_frame.max(frame_idx);
                kfs.push((frame_idx, q, p));
            }
        } else if let Some(vals) = track.get("values").and_then(JsonVal::as_arr) {
            for (idx, v) in vals.iter().enumerate() {
                let q = parse_json_quat(v)?;
                max_frame = max_frame.max(idx);
                kfs.push((idx, q, None));
            }
        } else {
            return Err(format!(
                "json: track '{bone}' missing 'keyframes' or 'values'"
            ));
        }

        if kfs.is_empty() {
            return Err(format!("json: track '{bone}' has zero keyframes"));
        }
        kfs.sort_by_key(|(f, _, _)| *f);
        parsed_tracks.push(ParsedTrack {
            bone,
            keyframes: kfs,
        });
    }

    let n_frames = max_frame + 1;
    if n_frames > MAX_CLIP_FRAMES {
        return Err(format!(
            "json: interpolated frame count {n_frames} exceeds limit {MAX_CLIP_FRAMES}"
        ));
    }

    let n_bones = parsed_tracks.len();
    let bone_names: Vec<String> = parsed_tracks.iter().map(|t| t.bone.clone()).collect();
    let mut frames = Vec::with_capacity(n_frames);
    for fi in 0..n_frames {
        let mut local_rot = vec![Quat::IDENTITY; n_bones];
        let mut local_pos = vec![None; n_bones];
        for (bi, tr) in parsed_tracks.iter().enumerate() {
            let (q, p) = sample_track_keyframe(&tr.keyframes, fi);
            local_rot[bi] = q;
            local_pos[bi] = p;
        }
        frames.push(ClipFrameInput {
            local_rot,
            local_pos,
            features: None,
            channels: None,
        });
    }

    let sex_sign = explicit_sex.unwrap_or_else(|| infer_sex_sign(clip_name, &bone_names));

    Ok(AnimationClipInput {
        clip_name: clip_name.to_string(),
        subject_id,
        sex_sign,
        bone_names,
        frames,
    })
}

fn sample_track_keyframe(
    kfs: &[(usize, Quat, Option<Vec3>)],
    frame: usize,
) -> (Quat, Option<Vec3>) {
    if kfs.len() == 1 || frame <= kfs[0].0 {
        return (kfs[0].1, kfs[0].2);
    }
    let last = kfs.len() - 1;
    if frame >= kfs[last].0 {
        return (kfs[last].1, kfs[last].2);
    }
    for win in kfs.windows(2) {
        let (f0, q0, p0) = win[0];
        let (f1, q1, p1) = win[1];
        if frame >= f0 && frame <= f1 {
            let span = (f1 - f0).max(1) as f32;
            let t = ((frame - f0) as f32 / span).clamp(0.0, 1.0);
            let q = q0.slerp(q1, t).normalize();
            let p = match (p0, p1) {
                (Some(a), Some(b)) => Some(a.lerp(b, t)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            return (q, p);
        }
    }
    (kfs[last].1, kfs[last].2)
}

fn parse_json_quat(val: &JsonVal) -> Result<Quat, String> {
    if matches!(val, JsonVal::Null) {
        return Ok(Quat::IDENTITY);
    }
    if let Some(s) = val.as_f32() {
        return Ok(Quat::from_rotation_x(s.clamp(0.0, 1.0) * 1.1));
    }
    let arr = val
        .as_arr()
        .ok_or_else(|| "json: rotation must be [x,y,z,w], [rx_deg,ry_deg,rz_deg], or scalar".to_string())?;
    match arr.len() {
        4 => {
            let x = arr[0].as_f32().ok_or("json: bad quat x")?;
            let y = arr[1].as_f32().ok_or("json: bad quat y")?;
            let z = arr[2].as_f32().ok_or("json: bad quat z")?;
            let w = arr[3].as_f32().ok_or("json: bad quat w")?;
            let q = Quat::from_xyzw(x, y, z, w);
            Ok(if q.is_finite() && q.length_squared() > 1e-12 {
                q.normalize()
            } else {
                Quat::IDENTITY
            })
        }
        3 => {
            let rx = arr[0].as_f32().ok_or("json: bad euler rx")?;
            let ry = arr[1].as_f32().ok_or("json: bad euler ry")?;
            let rz = arr[2].as_f32().ok_or("json: bad euler rz")?;
            let q = Quat::from_rotation_x(rx.to_radians())
                * Quat::from_rotation_y(ry.to_radians())
                * Quat::from_rotation_z(rz.to_radians());
            Ok(q.normalize())
        }
        _ => Err(format!(
            "json: rotation array must have 3 or 4 floats, got {}",
            arr.len()
        )),
    }
}

fn parse_json_opt_vec3(val: &JsonVal) -> Result<Option<Vec3>, String> {
    if matches!(val, JsonVal::Null) {
        return Ok(None);
    }
    let arr = val
        .as_arr()
        .ok_or_else(|| "json: position must be [x,y,z] or null".to_string())?;
    if arr.len() != 3 {
        return Err(format!(
            "json: position array must have 3 floats, got {}",
            arr.len()
        ));
    }
    let x = arr[0].as_f32().ok_or("json: bad pos x")?;
    let y = arr[1].as_f32().ok_or("json: bad pos y")?;
    let z = arr[2].as_f32().ok_or("json: bad pos z")?;
    Ok(Some(Vec3::new(x, y, z)))
}

fn parse_json_features(val: &JsonVal) -> Result<PelvisInstinctFeatures, String> {
    if let Some(arr) = val.as_arr() {
        let mut raw = [0.0f32; PELVIS_INSTINCT_INPUT_DIM];
        for (i, item) in arr.iter().take(PELVIS_INSTINCT_INPUT_DIM).enumerate() {
            raw[i] = item.as_f32().ok_or("json: non-numeric feature element")?;
        }
        return Ok(PelvisInstinctFeatures::from_slice(&raw));
    }
    if val.as_obj().is_none() {
        return Err("json: 'features' must be a 24-float array or object".into());
    }
    let mut f = PelvisInstinctFeatures::default();
    let get = |k: &str| val.get(k).and_then(JsonVal::as_f32);
    if let Some(v) = get("hip_l_flex") { f.hip_l_flex = v; }
    if let Some(v) = get("hip_l_abd") { f.hip_l_abd = v; }
    if let Some(v) = get("hip_l_rot") { f.hip_l_rot = v; }
    if let Some(v) = get("hip_r_flex") { f.hip_r_flex = v; }
    if let Some(v) = get("hip_r_abd") { f.hip_r_abd = v; }
    if let Some(v) = get("hip_r_rot") { f.hip_r_rot = v; }
    if let Some(v) = get("pelvis_pitch") { f.pelvis_pitch = v; }
    if let Some(v) = get("pelvis_roll") { f.pelvis_roll = v; }
    if let Some(v) = get("pelvis_yaw") { f.pelvis_yaw = v; }
    if let Some(v) = get("gait_phase_sin") { f.gait_phase_sin = v; }
    if let Some(v) = get("gait_phase_cos") { f.gait_phase_cos = v; }
    if let Some(v) = get("breath_phase") { f.breath_phase = v; }
    if let Some(v) = get("heart_rate_norm") { f.heart_rate_norm = v; }
    if let Some(v) = get("arousal_drive") { f.arousal_drive = v; }
    if let Some(v) = get("pf_command") { f.pf_command = v; }
    if let Some(v) = get("thermal_delta") { f.thermal_delta = v; }
    if let Some(v) = get("contact_cue") { f.contact_cue = v; }
    if let Some(v) = get("sex_sign") { f.sex_sign = v; }
    Ok(f.sanitized())
}

fn parse_json_channels(val: &JsonVal) -> Result<AnatomyBusChannels, String> {
    if let Some(arr) = val.as_arr() {
        let mut raw = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
        for (i, item) in arr.iter().take(PELVIS_INSTINCT_OUTPUT_DIM).enumerate() {
            raw[i] = item.as_f32().ok_or("json: non-numeric channel element")?;
        }
        return Ok(AnatomyBusChannels::from_array(raw));
    }
    let Some(entries) = val.as_obj() else {
        return Err("json: 'channels' must be a 14-float array or channel-map object".into());
    };
    let mut ch = AnatomyBusChannels::default();
    for (k, v) in entries {
        if let Some(id) = AnatomyChannelId::from_name(k) {
            let fv = v.as_f32().ok_or("json: non-numeric channel value")?;
            ch.set(id, fv);
        }
    }
    Ok(ch.sanitized())
}

// ============================================================================
// Deterministic SplitMix64 PRNG (zero external dependencies)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1) using top 24 mantissa bits.
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}
