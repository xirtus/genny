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
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::instinct::bend;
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
            let features = frame.features.unwrap_or_else(|| {
                derive_features_from_core_bones(
                    frame,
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

fn derive_features_from_core_bones(
    frame: &ClipFrameInput,
    pelvis_idx: Option<usize>,
    hip_l_idx: Option<usize>,
    hip_r_idx: Option<usize>,
    sex_sign: f32,
    frame_idx: usize,
    total_frames: usize,
) -> PelvisInstinctFeatures {
    let rot_axis = |idx: Option<usize>| -> Vec3 {
        let Some(i) = idx else { return Vec3::ZERO };
        let Some(&q) = frame.local_rot.get(i) else {
            return Vec3::ZERO;
        };
        if q.is_finite() && q.length_squared() > 1e-12 {
            q.normalize().to_scaled_axis()
        } else {
            Vec3::ZERO
        }
    };
    let pel = rot_axis(pelvis_idx);
    let hl = rot_axis(hip_l_idx);
    let hr = rot_axis(hip_r_idx);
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

/// Packages a trained `/rig/biped/anatomy` [`TrainedPelvisInstinct`] (and any
/// optional sibling buses such as `/rig/quadruped` or `/rig/arachnid`) into a
/// shareable checksummed `FPACK02` [`InstinctPack`].
#[must_use]
pub fn build_shareable_fpack02(
    trained: &TrainedPelvisInstinct,
    pack_name: &str,
    author: &str,
    sibling_buses: Vec<RigInstinct>,
) -> InstinctPack {
    let mut all_buses = Vec::with_capacity(1 + sibling_buses.len());
    all_buses.push(trained.instinct.clone());
    for sib in sibling_buses {
        if sib.namespace() != ANATOMY_BUS_NAMESPACE {
            all_buses.push(sib);
        }
    }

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
    let description = format!(
        "Cleanroom /rig/biped/anatomy Pelvis Instinct (GPL-3.0-only); train={}, holdout={}, holdout_rmse={:.4}, baseline_rmse={:.4}, gain={:.2}x, p50={:.2}us",
        trained.metrics.train_samples,
        trained.metrics.holdout_samples,
        trained.metrics.holdout_rmse,
        trained.metrics.baseline_rmse,
        trained.metrics.improvement_ratio,
        trained.metrics.infer_p50_us,
    );

    let metadata = PackMetadata {
        name: pack_name.to_string(),
        author: author.to_string(),
        version: "1.0.0".to_string(),
        description,
        created_utc: "2026-12-26T00:00:00Z".to_string(),
        // `PackLicense::Open` is the canonical open-shareable FPACK02 header value;
        // exact SPDX `GPL-3.0-only` provenance is recorded in description & sources.
        license: PackLicense::Open.as_str().to_string(),
        shareable: true,
        clip_count: all_buses.len() * 12,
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
        sources: vec![
            "license:GPL-3.0-only".to_string(),
            format!("schema_hash:{:016x}", trained.metrics.schema_hash),
            format!(
                "samples:train={},holdout={}",
                trained.metrics.train_samples, trained.metrics.holdout_samples
            ),
            format!(
                "metrics:holdout_rmse={:.5},baseline_rmse={:.5},improvement={:.2}x",
                trained.metrics.holdout_rmse,
                trained.metrics.baseline_rmse,
                trained.metrics.improvement_ratio
            ),
        ],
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
