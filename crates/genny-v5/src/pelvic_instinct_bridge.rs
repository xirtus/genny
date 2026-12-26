// SPDX-License-Identifier: GPL-3.0-only

//! Bidirectional live runtime bridge coupling `BipedCore` kinematics +
//! `foreplay-physiology` vitals ↔ the strictly isolated `/rig/biped/anatomy`
//! Instinct bus ↔ [`LivingPelvisRig`] ([`PelvicLiveDriver`] + 10-joint
//! [`PelvicMicroRig`] + optional [`WiggyXpbdSolver`]).
//!
//! ## Safety & Isolation Rails
//! 1. **Disabled by default (`!router.anatomy_enabled()`):** Checked entry points
//!    return `Err(RigError::BusMuted("/rig/biped/anatomy"))` with **zero mutation**
//!    to [`LivingPelvisRig`], [`GrownHuman`], [`WiggyXpbdSolver`], or scratch
//!    vertex buffers.
//! 2. **Strict `RigClass` & schema isolation:** Any `class != RigClass::BipedAnatomy`
//!    (`BipedCore`, `BipedFace`, `Quadruped`, `Arachnid`, etc.) is rejected with
//!    `Err(RigError::ClassMismatch { .. })` and **zero mutation**.
//! 3. **Hydrostatic & physiological bounds:** Every predicted channel is clamped
//!    via [`AnatomyBusChannels::sanitized`], `pooled_blood_l <= MAX_POOLED_BLOOD_L`,
//!    `blood_lost_l == 0.0`, and non-finite inputs self-heal cleanly.
//! 4. **Zero-allocation hot path:** [`PelvisInstinctBridge`] preallocates all
//!    MLP, pose, and optional XPBD scratch buffers so steady-state frames perform
//!    **0 heap allocations**.

#![forbid(unsafe_code)]

use core::f32::consts::{PI, TAU};

use bevy_math::{EulerRot, Quat, Vec3, vec3};
use foreplay_motion::instinct::turn;
use foreplay_motion::rig_instinct::{RigClass, RigError, RigInstinct};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anatomy_action::{
    ANATOMY_CHANNEL_NAMES, AnatomyBusChannels, AnatomyChannelId, MAX_POOLED_BLOOD_L,
};
use crate::anatomy_contracts::{
    AnatomyActionOutputs, AnatomyTelemetry, HydrostaticPressures, PELVIS_INSTINCT_INPUT_DIM,
    PELVIS_INSTINCT_OUTPUT_DIM, PelvisInstinctFeatures,
};
use crate::cage::{BONE_COUNT, GrownHuman, HumanBone, HumanPose, PelvicAnatomyKind};
use crate::hip_muscles::HipMuscleCoupling;
use crate::pelvic_live::{LivingPelvisRig, PelvicBusTargets};
use crate::pelvic_micro_rig::PelvicMicroTelemetry;
use crate::retarget::{
    ANATOMY_NAMESPACE, CorePose, GennyInstinctRouter, retarget_core_pose_to_human,
};
use crate::wiggy_xpbd::{SoftCollider, WiggyStepInput, WiggyXpbdSolver};

/// Minimum clamped frame delta time (seconds) for finite-difference kinematics.
pub const KINEMATICS_MIN_DT_S: f32 = 1.0e-4;
/// Maximum clamped frame delta time (seconds) for finite-difference kinematics.
pub const KINEMATICS_MAX_DT_S: f32 = 0.1;

const GRAVITY_MPS2: f32 = 9.81;
const ANG_VEL_NORM_RAD_S: f32 = 3.0;
const CHANNEL_POS_SCALE_M: f32 = 0.08;
const STACK_MLP_MAX_WIDTH: usize = 256;
const DEFAULT_MLP_SCRATCH_CAP: usize = 256;

/// Exact SiLU activation matching `foreplay_motion::instinct::bend(x).0`
/// without computing the unused backprop derivative on inference frames.
#[inline(always)]
fn silu(x: f32) -> f32 {
    x * (1.0 / (1.0 + (-x).exp()))
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_range(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0f32.clamp(lo, hi)
    }
}

#[inline]
fn clean_default(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    let l2 = q.length_squared();
    if q.is_finite() && l2.is_finite() && l2 > 1.0e-12 {
        let n = q.normalize();
        if n.is_finite() { n } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

/// Zero-allocation stateful kinematic + physiology feature extractor emitting
/// canonical 24-float [`PelvisInstinctFeatures`] for `/rig/biped/anatomy`.
///
/// Tracks previous pelvis position, velocity, and orientation across frames
/// with safe `dt` clamping (`1e-4..0.1 s`) and automatic `NaN`/`Inf` recovery.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvisKinematicsTracker {
    initialized: bool,
    prev_pelvis_pos: Vec3,
    prev_pelvis_vel: Vec3,
    prev_pelvis_rot: Quat,
    last_local_accel_mps2: Vec3,
    last_local_ang_vel_rad_s: Vec3,
}

impl Default for PelvisKinematicsTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PelvisKinematicsTracker {
    /// Creates an uninitialized resting tracker (first frame emits zero finite
    /// differences with no startup spike).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            initialized: false,
            prev_pelvis_pos: Vec3::ZERO,
            prev_pelvis_vel: Vec3::ZERO,
            prev_pelvis_rot: Quat::IDENTITY,
            last_local_accel_mps2: Vec3::ZERO,
            last_local_ang_vel_rad_s: Vec3::ZERO,
        }
    }

    /// Resets tracked kinematic history cleanly back to uninitialized state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` after at least one frame has initialized kinematic history.
    #[inline]
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Most recent pelvis-local linear acceleration in m/s².
    #[inline]
    #[must_use]
    pub const fn last_local_accel_mps2(&self) -> Vec3 {
        self.last_local_accel_mps2
    }

    /// Most recent pelvis-local angular velocity in rad/s.
    #[inline]
    #[must_use]
    pub const fn last_local_ang_vel_rad_s(&self) -> Vec3 {
        self.last_local_ang_vel_rad_s
    }

    /// Extracts canonical 24-float [`PelvisInstinctFeatures`] from a 21-bone
    /// [`HumanPose`], frame `dt`, cyclic locomotion/respiratory phases, and
    /// `foreplay-physiology` vitals with **0 heap allocations** and full
    /// `NaN`/`Inf` self-healing.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_features(
        &mut self,
        pose: &HumanPose,
        dt: f32,
        gait_phase: f32,
        breath_phase: f32,
        heart_bpm: f32,
        drive: &PelvicTissueDrive,
        thermal_delta: f32,
        contact_cue: f32,
        kind: PelvicAnatomyKind,
    ) -> PelvisInstinctFeatures {
        let pel_pos = sanitize_vec3(pose.root_offset);
        let pel_rot = sanitize_quat(pose.local_rot[HumanBone::Pelvis as usize]);
        let thigh_l = sanitize_quat(pose.local_rot[HumanBone::ThighL as usize]);
        let thigh_r = sanitize_quat(pose.local_rot[HumanBone::ThighR as usize]);

        // Recover gracefully if stored history ever became non-finite.
        if !self.prev_pelvis_pos.is_finite()
            || !self.prev_pelvis_vel.is_finite()
            || !self.prev_pelvis_rot.is_finite()
        {
            self.initialized = false;
        }

        // Finite-difference pelvis linear acceleration (pelvis-local, m/s²) and
        // angular velocity (pelvis-local, rad/s).
        let (local_accel_mps2, local_ang_vel_rad_s) = if !self.initialized {
            self.prev_pelvis_pos = pel_pos;
            self.prev_pelvis_vel = Vec3::ZERO;
            self.prev_pelvis_rot = pel_rot;
            self.initialized = true;
            (Vec3::ZERO, Vec3::ZERO)
        } else if dt.is_finite() && dt > 0.0 {
            let safe_dt = dt.clamp(KINEMATICS_MIN_DT_S, KINEMATICS_MAX_DT_S);
            let inv_dt = 1.0 / safe_dt;
            let vel = sanitize_vec3((pel_pos - self.prev_pelvis_pos) * inv_dt)
                .clamp_length_max(25.0);
            let world_accel = sanitize_vec3((vel - self.prev_pelvis_vel) * inv_dt)
                .clamp_length_max(4.0 * GRAVITY_MPS2);
            let loc_acc = sanitize_vec3(pel_rot.inverse() * world_accel);

            let mut dq = sanitize_quat(self.prev_pelvis_rot.inverse() * pel_rot);
            if dq.w < 0.0 {
                dq = -dq;
            }
            let loc_ang = sanitize_vec3(dq.to_scaled_axis() * inv_dt).clamp_length_max(12.0);

            self.prev_pelvis_pos = pel_pos;
            self.prev_pelvis_vel = vel;
            self.prev_pelvis_rot = pel_rot;
            (loc_acc, loc_ang)
        } else {
            // Non-positive or NaN/Inf dt: zero derivatives without corrupting state.
            (Vec3::ZERO, Vec3::ZERO)
        };

        self.last_local_accel_mps2 = local_accel_mps2;
        self.last_local_ang_vel_rad_s = local_ang_vel_rad_s;

        // Left & right hip flexion, abduction, and internal rotation matching
        // `genny-v5`'s right-handed Y-up / +Z-forward / +X-left convention:
        // - Hip flexion rotates thigh (-Y) forward (+Z) -> negative X rotation.
        // - Left hip abduction rotates thigh (-Y) laterally (+X) -> positive Z rotation.
        // - Right hip abduction rotates thigh (-Y) laterally (-X) -> negative Z rotation.
        // - Internal rotation turns anterior face (+Z) medially (-Y_rot on L, +Y_rot on R).
        let (rx_l, ry_l, rz_l) = thigh_l.to_euler(EulerRot::XYZ);
        let (rx_r, ry_r, rz_r) = thigh_r.to_euler(EulerRot::XYZ);
        let hip_l_flex = -rx_l / 1.5;
        let hip_l_abd = rz_l;
        let hip_l_rot = -ry_l;
        let hip_r_flex = -rx_r / 1.5;
        let hip_r_abd = -rz_r;
        let hip_r_rot = ry_r;

        // Pelvis orientation (yaw-pitch-roll avoids gimbal lock around upright stance).
        let (pelvis_yaw, pelvis_pitch, pelvis_roll) = pel_rot.to_euler(EulerRot::YXZ);

        // Cyclic locomotion and respiratory phases.
        let gp_rad = if gait_phase.is_finite() {
            gait_phase.rem_euclid(1.0) * TAU
        } else {
            0.0
        };
        let bp_rad = if breath_phase.is_finite() {
            breath_phase.rem_euclid(1.0) * TAU
        } else {
            0.0
        };

        // Physiology & autonomic context.
        let d = drive.sanitized();
        let hr = clean_default(heart_bpm, 72.0).clamp(35.0, 235.0);
        let heart_rate_norm = ((hr - 55.0) / 120.0).clamp(0.0, 1.5);
        let arousal_drive = d.engorgement.max(0.85 * d.perfusion).clamp(0.0, 1.0);
        let sex_sign = match kind {
            PelvicAnatomyKind::Female => -1.0,
            PelvicAnatomyKind::Neutral => 0.0,
            PelvicAnatomyKind::Male => 1.0,
        };

        PelvisInstinctFeatures {
            hip_l_flex,
            hip_l_abd,
            hip_l_rot,
            hip_r_flex,
            hip_r_abd,
            hip_r_rot,
            pelvis_pitch,
            pelvis_roll,
            pelvis_yaw,
            pelvis_accel: [
                local_accel_mps2.x / GRAVITY_MPS2,
                local_accel_mps2.y / GRAVITY_MPS2,
                local_accel_mps2.z / GRAVITY_MPS2,
            ],
            pelvis_ang_vel: [
                local_ang_vel_rad_s.x / ANG_VEL_NORM_RAD_S,
                local_ang_vel_rad_s.y / ANG_VEL_NORM_RAD_S,
                local_ang_vel_rad_s.z / ANG_VEL_NORM_RAD_S,
            ],
            gait_phase_sin: gp_rad.sin(),
            gait_phase_cos: gp_rad.cos(),
            breath_phase: bp_rad.sin(),
            heart_rate_norm,
            arousal_drive,
            pf_command: d.pelvic_floor_tone,
            thermal_delta: clean_range(thermal_delta, -1.0, 1.0),
            contact_cue: clean_unit(contact_cue),
            sex_sign,
        }
        .sanitized()
    }

    /// Convenience wrapper retargeting a 22-joint [`CorePose`] before feature
    /// extraction.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_features_from_core(
        &mut self,
        core: &CorePose,
        dt: f32,
        gait_phase: f32,
        breath_phase: f32,
        heart_bpm: f32,
        drive: &PelvicTissueDrive,
        thermal_delta: f32,
        contact_cue: f32,
        kind: PelvicAnatomyKind,
    ) -> PelvisInstinctFeatures {
        let human_pose = retarget_core_pose_to_human(core);
        self.extract_features(
            &human_pose,
            dt,
            gait_phase,
            breath_phase,
            heart_bpm,
            drive,
            thermal_delta,
            contact_cue,
            kind,
        )
    }
}

/// Sex-aware projection from canonical 14-channel [`AnatomyBusChannels`] to
/// legacy [`PelvicBusTargets`], allowing both procedural
/// [`crate::AnatomyActionController`] and trained `FPACK02` `/rig/biped/anatomy`
/// MLPs to drive [`PelvicLiveDriver`] & [`PelvicMicroRig`] identically.
#[must_use]
pub fn anatomy_channels_to_bus_targets(
    channels: &AnatomyBusChannels,
    kind: PelvicAnatomyKind,
) -> PelvicBusTargets {
    let s = channels.sanitized();
    let engorgement_hint = if s.hydrostatic_fill > 0.62 {
        ((s.hydrostatic_fill - 0.62) / 0.38).clamp(0.0, 1.0)
    } else {
        0.0
    };
    match kind {
        PelvicAnatomyKind::Male => {
            let aperture = (0.55 * s.bulbospongiosus + 0.45 * s.ischiocavernosus)
                .max(s.canal_open)
                .clamp(0.0, 1.0);
            let crema_mean = 0.5 * (s.cremaster_l + s.cremaster_r);
            let fold = (0.65 * s.hood_retraction + 0.35 * (crema_mean - 0.40 * s.dartos_tone))
                .clamp(-1.0, 1.0);
            let tone = s
                .bulbospongiosus
                .max(s.ischiocavernosus)
                .max(s.levator_ani)
                .max(s.anal_sphincter)
                .max(s.anus_pucker)
                .clamp(0.0, 1.0);
            PelvicBusTargets {
                aperture,
                fold,
                tone,
                engorgement_hint,
            }
            .sanitized()
        }
        PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => s.to_bus_targets(),
    }
}

/// Converts canonical 14-channel [`AnatomyBusChannels`] plus live
/// [`PelvicTissueDrive`] into physically bounded [`AnatomyActionOutputs`]
/// enforcing `pooled_blood_l <= MAX_POOLED_BLOOD_L` and `blood_lost_l == 0.0`.
#[must_use]
pub fn anatomy_channels_to_action_outputs(
    channels: &AnatomyBusChannels,
    drive: &PelvicTissueDrive,
) -> AnatomyActionOutputs {
    anatomy_channels_to_action_outputs_with_kinematics(channels, drive, 0.0, Vec3::ZERO)
}

/// Internal kinematic-enriched variant coupling continuous arterial cardiac
/// phase and pelvis-local inertial acceleration into [`AnatomyActionOutputs`].
#[must_use]
fn anatomy_channels_to_action_outputs_with_kinematics(
    channels: &AnatomyBusChannels,
    drive: &PelvicTissueDrive,
    cardiac_phase: f32,
    local_accel_mps2: Vec3,
) -> AnatomyActionOutputs {
    let ch = channels.sanitized();
    let d = drive.sanitized();

    let fill_eng = if ch.hydrostatic_fill > 0.62 {
        ((ch.hydrostatic_fill - 0.62) / 0.38).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let eng = d.engorgement.max(fill_eng).clamp(0.0, 1.0);
    let pf_eff = ch
        .bulbospongiosus
        .max(ch.levator_ani)
        .max(ch.ischiocavernosus)
        .max(d.pelvic_floor_tone)
        .clamp(0.0, 1.0);

    let pressures = HydrostaticPressures::from_engorgement(eng, pf_eff, cardiac_phase);
    let pooled_blood_l =
        (0.145 * eng + 0.035 * pressures.tunica_tension).clamp(0.0, MAX_POOLED_BLOOD_L);
    let inertial_impulse = sanitize_vec3(-local_accel_mps2 * 0.085).clamp_length_max(2.5);

    AnatomyActionOutputs {
        pressures,
        bulbospongiosus: ch.bulbospongiosus,
        ischiocavernosus: ch.ischiocavernosus,
        levator_ani: ch.levator_ani,
        anal_sphincter: ch.anal_sphincter.max(ch.anus_pucker).clamp(0.0, 1.0),
        cremaster_l: ch.cremaster_l,
        cremaster_r: ch.cremaster_r,
        dartos_tone: ch.dartos_tone,
        labial_spread: ch.labial_spread,
        hood_retraction: ch.hood_retraction,
        moisture: ch.moisture.max(d.moisture).clamp(0.0, 1.0),
        bone_restore_strength: ch.bone_restore,
        inertial_impulse,
        pooled_blood_l,
        blood_lost_l: 0.0,
    }
}

/// Returns `true` when `net` uses the canonical 14-channel `14 × 9 = 126`
/// `/rig/biped/anatomy` schema (`ANATOMY_CHANNEL_NAMES` in order with
/// `predict_pos == true`) so only the 14 signed local-position X slots
/// (`ch * 9 + 6`) need to be evaluated and decoded.
#[inline]
fn is_canonical_14ch_126dim_schema(net: &RigInstinct) -> bool {
    let channels = &net.schema.channels;
    if channels.len() != PELVIS_INSTINCT_OUTPUT_DIM
        || net.schema.output_dim() != PELVIS_INSTINCT_OUTPUT_DIM * 9
    {
        return false;
    }
    for (ch, &expected_name) in channels.iter().zip(ANATOMY_CHANNEL_NAMES.iter()) {
        if !ch.predict_pos || !ch.name.eq_ignore_ascii_case(expected_name) {
            return false;
        }
    }
    true
}

/// Decodes raw `/rig/biped/anatomy` [`RigInstinct`] MLP output floats into
/// sanitized 14-channel [`AnatomyBusChannels`] with **0 heap allocations**.
///
/// Supports:
/// 1. Direct 14-scalar MLPs (`raw.len() == PELVIS_INSTINCT_OUTPUT_DIM`), reading
///    signed `raw[ch].clamp(0.0, 1.0)` (negative pre-clamp values clamp cleanly
///    to `0.0`),
/// 2. Canonical `14 × 9 = 126` `FPINST02` / `FPACK02` buses, reading the
///    **signed** `RigChannel` local-position X slot
///    `(raw[ch * 9 + 6] * scale_m / 0.08).clamp(0.0, 1.0)` with exact `< 1e-6`
///    parity against [`crate::pelvic_instinct::predict_pelvis_channels_direct`],
/// 3. Non-canonical / custom-named `/rig/biped/anatomy` `RigSchema` buses via
///    channel-name mapping or [`PelvicBusTargets`] fallback.
#[must_use]
pub fn decode_anatomy_bus_output(net: Option<&RigInstinct>, raw: &[f32]) -> AnatomyBusChannels {
    if raw.is_empty() {
        return AnatomyBusChannels::default();
    }

    // Fast path 1: canonical 14-float direct signed scalar channel vector.
    if raw.len() == PELVIS_INSTINCT_OUTPUT_DIM {
        let mut arr = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
        for (dst, &src) in arr.iter_mut().zip(raw.iter()) {
            *dst = clean_unit(src);
        }
        return AnatomyBusChannels::from_array(arr);
    }

    // Fast path 2: canonical 14 × 9 = 126 signed local-position X slot decode.
    if raw.len() == PELVIS_INSTINCT_OUTPUT_DIM * 9
        && net.map_or(true, is_canonical_14ch_126dim_schema)
    {
        let scale_m = net.map_or(1.0, |n| clean_default(n.schema.scale_m, 1.0).max(1.0e-4));
        let inv_pos = scale_m / CHANNEL_POS_SCALE_M;
        let mut arr = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
        for c in 0..PELVIS_INSTINCT_OUTPUT_DIM {
            arr[c] = clean_unit(raw[c * 9 + 6] * inv_pos);
        }
        return AnatomyBusChannels::from_array(arr);
    }

    // Path 3: non-canonical / reordered or custom-named FPINST02 schema output.
    if let Some(instinct) = net {
        let channels = &instinct.schema.channels;
        if !channels.is_empty() && raw.len() == instinct.schema.output_dim() {
            let scale_m = clean_default(instinct.schema.scale_m, 1.0).max(1.0e-4);
            let inv_pos = scale_m / CHANNEL_POS_SCALE_M;
            let mut out = AnatomyBusChannels::default();
            let mut matched_any = false;

            // Zero-alloc fallback accumulators mirroring `PelvicBusTargets::from_prediction`.
            let mut aperture = 0.0f32;
            let mut fold = 0.0f32;
            let mut tone = 0.0f32;
            let mut engorgement_hint = 0.0f32;
            let mut saw_fold_channel = false;

            let mut off = 0usize;
            for ch in channels {
                let width = ch.output_width();
                if off + 6 > raw.len() {
                    break;
                }

                if let Some(id) = AnatomyChannelId::from_name(&ch.name)
                    .or_else(|| AnatomyChannelId::from_name(&ch.address))
                {
                    let val = if ch.predict_pos && off + 9 <= raw.len() {
                        // Signed local-position X slot: negative outputs clamp cleanly to 0.0.
                        clean_unit(raw[off + 6] * inv_pos)
                    } else {
                        let q = sanitize_quat(turn(&raw[off..off + 6]));
                        let angle = clean_range(q.angle_between(Quat::IDENTITY), 0.0, PI);
                        (angle / 1.1).clamp(0.0, 1.0)
                    };
                    out.set(id, val);
                    matched_any = true;
                    off += width;
                    continue;
                }

                let q = sanitize_quat(turn(&raw[off..off + 6]));
                let angle = clean_range(q.angle_between(Quat::IDENTITY), 0.0, PI);
                let ang_norm = (angle / 1.1).clamp(0.0, 1.0);
                let delta = if ch.predict_pos && off + 9 <= raw.len() {
                    sanitize_vec3(vec3(raw[off + 6], raw[off + 7], raw[off + 8]) * scale_m)
                } else {
                    Vec3::ZERO
                };
                let pos_norm = (delta.length() / CHANNEL_POS_SCALE_M).clamp(0.0, 1.0);
                off += width;

                let scaled_axis = sanitize_vec3(q.to_scaled_axis());
                let signed_rot =
                    ((scaled_axis.x + scaled_axis.z + 0.5 * scaled_axis.y) / 0.9)
                        .clamp(-1.0, 1.0);
                let signed_pos =
                    ((delta.z - delta.y + 0.5 * delta.x) / 0.05).clamp(-1.0, 1.0);
                let fold_signal = (0.65 * signed_rot + 0.35 * signed_pos).clamp(-1.0, 1.0);

                let is_ap = contains_any_ascii_ci(
                    &ch.name,
                    &["vulva", "vagina", "introit", "aperture", "anus", "orifice"],
                );
                let is_fd = contains_any_ascii_ci(
                    &ch.name,
                    &[
                        "labia", "fold", "hood", "clit", "perine", "scrot", "shaft", "glans",
                        "penis",
                    ],
                );
                let is_tn = contains_any_ascii_ci(
                    &ch.name,
                    &["pelvic", "floor", "sphincter", "kegel", "tone"],
                );
                let is_eg = contains_any_ascii_ci(
                    &ch.name,
                    &["engorg", "swell", "erect", "shaft", "glans", "clit"],
                );

                if is_ap {
                    aperture = aperture.max((0.72 * ang_norm + 0.48 * pos_norm).clamp(0.0, 1.0));
                }
                if is_fd {
                    saw_fold_channel = true;
                    if fold_signal.abs() > fold.abs() {
                        fold = fold_signal;
                    }
                }
                if is_tn {
                    tone = tone.max((0.65 * ang_norm + 0.35 * pos_norm).clamp(0.0, 1.0));
                }
                if is_eg {
                    engorgement_hint =
                        engorgement_hint.max((0.60 * ang_norm + 0.40 * pos_norm).clamp(0.0, 1.0));
                }
                if !is_ap && !is_fd && !is_tn && !is_eg {
                    aperture = aperture.max((0.65 * ang_norm + 0.45 * pos_norm).clamp(0.0, 1.0));
                    if fold_signal.abs() > fold.abs() {
                        fold = fold_signal;
                    }
                } else if is_ap && !saw_fold_channel && fold_signal.abs() > fold.abs() {
                    fold = (fold_signal * 0.75).clamp(-1.0, 1.0);
                }
            }

            if matched_any {
                return out.sanitized();
            }
            if !saw_fold_channel && fold.abs() < 1.0e-4 && aperture > 1.0e-4 {
                fold = (0.55 * aperture).clamp(-1.0, 1.0);
            }
            let legacy = PelvicBusTargets {
                aperture,
                fold,
                tone,
                engorgement_hint,
            }
            .sanitized();
            return AnatomyBusChannels::from_bus_targets(&legacy);
        }
    }

    // Fallback: clamp up to 14 leading signed scalars.
    let mut arr = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
    let n = raw.len().min(PELVIS_INSTINCT_OUTPUT_DIM);
    for i in 0..n {
        arr[i] = clean_unit(raw[i]);
    }
    AnatomyBusChannels::from_array(arr)
}

#[inline]
fn contains_any_ascii_ci(haystack: &str, needles: &[&str]) -> bool {
    let hb = haystack.as_bytes();
    for needle in needles {
        let nb = needle.as_bytes();
        if nb.is_empty() || nb.len() > hb.len() {
            continue;
        }
        for win in hb.windows(nb.len()) {
            if win.eq_ignore_ascii_case(nb) {
                return true;
            }
        }
    }
    false
}

/// 4-way unrolled dot product with bias so LLVM emits full 128-bit SIMD FMAs
/// without serializing on a single floating-point accumulator chain.
#[inline(always)]
fn dot_bias_4way(row: &[f32], src: &[f32], bias: f32) -> f32 {
    let mut s0 = bias;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let r_chunks = row.chunks_exact(4);
    let x_chunks = src.chunks_exact(4);
    let r_rem = r_chunks.remainder();
    let x_rem = x_chunks.remainder();
    for (rc, xc) in r_chunks.zip(x_chunks) {
        s0 += rc[0] * xc[0];
        s1 += rc[1] * xc[1];
        s2 += rc[2] * xc[2];
        s3 += rc[3] * xc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&a, &x) in r_rem.iter().zip(x_rem.iter()) {
        sum += a * x;
    }
    sum
}

/// Evaluates the final linear layer into canonical 14-channel [`AnatomyBusChannels`],
/// computing ONLY the 14 active signed X-position rows (`ch * 9 + 6`) when
/// `canonical_126` is true (9× fewer MACs, 0 `turn()` calls, 0 string scans).
#[inline]
fn eval_last_layer_fast(
    net: &RigInstinct,
    canonical_126: bool,
    w: &[f32],
    b: &[f32],
    src: &[f32],
) -> Option<AnatomyBusChannels> {
    let prev_len = src.len();
    if prev_len == 0 {
        return Some(AnatomyBusChannels::default());
    }
    let out_len = b.len().min(w.len() / prev_len);

    if canonical_126 && out_len == PELVIS_INSTINCT_OUTPUT_DIM * 9 {
        let scale_m = clean_default(net.schema.scale_m, 1.0).max(1.0e-4);
        let inv_pos = scale_m / CHANNEL_POS_SCALE_M;
        let mut arr = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
        for c in 0..PELVIS_INSTINCT_OUTPUT_DIM {
            let o = c * 9 + 6;
            let row = &w[o * prev_len..(o + 1) * prev_len];
            let sum = dot_bias_4way(row, src, b[o]);
            arr[c] = clean_unit(sum * inv_pos);
        }
        return Some(AnatomyBusChannels::from_array(arr));
    }

    if out_len == PELVIS_INSTINCT_OUTPUT_DIM {
        let mut arr = [0.0f32; PELVIS_INSTINCT_OUTPUT_DIM];
        for c in 0..PELVIS_INSTINCT_OUTPUT_DIM {
            let row = &w[c * prev_len..(c + 1) * prev_len];
            let sum = dot_bias_4way(row, src, b[c]);
            arr[c] = clean_unit(sum);
        }
        return Some(AnatomyBusChannels::from_array(arr));
    }

    None
}

/// Zero-allocation forward pass through a `/rig/biped/anatomy` [`RigInstinct`]
/// MLP with 9×-faster last-layer evaluation on canonical 126-dim (`14 × 9`)
/// `FPACK02` buses and exact `< 1e-6` parity against
/// [`crate::pelvic_instinct::predict_pelvis_channels_direct`].
fn eval_anatomy_channels_into(
    net: &RigInstinct,
    canonical_126: bool,
    input: &[f32; PELVIS_INSTINCT_INPUT_DIM],
    buf_a: &mut Vec<f32>,
    buf_b: &mut Vec<f32>,
) -> AnatomyBusChannels {
    let in_dim = net.mean.len().min(net.scale.len());
    if in_dim == 0 || net.layers.is_empty() {
        return AnatomyBusChannels::default();
    }

    let last = net.layers.len() - 1;
    let fits_stack = in_dim <= STACK_MLP_MAX_WIDTH
        && net.layers[..last]
            .iter()
            .all(|(_, b)| b.len() <= STACK_MLP_MAX_WIDTH);

    if fits_stack {
        let mut stack_a = [0.0f32; STACK_MLP_MAX_WIDTH];
        let mut stack_b = [0.0f32; STACK_MLP_MAX_WIDTH];
        for i in 0..in_dim {
            let raw_v = if i < PELVIS_INSTINCT_INPUT_DIM {
                input[i]
            } else {
                0.0
            };
            let clean_v = if raw_v.is_finite() { raw_v } else { 0.0 };
            let val = (clean_v - net.mean[i]) * net.scale[i];
            stack_a[i] = if val.is_finite() { val } else { 0.0 };
        }

        let mut cur_len = in_dim;
        let mut src_is_a = true;
        for (w, b) in &net.layers[..last] {
            if cur_len == 0 {
                return AnatomyBusChannels::default();
            }
            let out_len = b.len().min(w.len() / cur_len);
            let (src, dst) = if src_is_a {
                (&stack_a[..cur_len], &mut stack_b[..out_len])
            } else {
                (&stack_b[..cur_len], &mut stack_a[..out_len])
            };
            for o in 0..out_len {
                let row = &w[o * cur_len..(o + 1) * cur_len];
                let sum = dot_bias_4way(row, src, b[o]);
                let act = silu(sum);
                dst[o] = if act.is_finite() { act } else { 0.0 };
            }
            cur_len = out_len;
            src_is_a = !src_is_a;
        }

        let src = if src_is_a {
            &stack_a[..cur_len]
        } else {
            &stack_b[..cur_len]
        };
        let (w_last, b_last) = &net.layers[last];
        if let Some(ch) = eval_last_layer_fast(net, canonical_126, w_last, b_last, src) {
            return ch;
        }

        // Non-canonical schema fallback: evaluate all output rows into caller scratch.
        let out_len = b_last.len().min(w_last.len() / cur_len.max(1));
        buf_a.clear();
        if buf_a.capacity() < out_len {
            buf_a.reserve(out_len - buf_a.capacity());
        }
        for (row, &bias) in w_last.chunks_exact(cur_len).zip(b_last.iter()).take(out_len) {
            let mut sum = bias;
            for (&a, &x) in row.iter().zip(src.iter()) {
                sum += a * x;
            }
            buf_a.push(if sum.is_finite() { sum } else { 0.0 });
        }
        return decode_anatomy_bus_output(Some(net), buf_a.as_slice());
    }

    // Wide hidden-layer (> 256) fallback using caller-owned ping-pong scratch Vecs.
    buf_a.clear();
    if buf_a.capacity() < in_dim {
        buf_a.reserve(in_dim - buf_a.capacity());
    }
    for i in 0..in_dim {
        let raw_v = input.get(i).copied().unwrap_or(0.0);
        let clean_v = if raw_v.is_finite() { raw_v } else { 0.0 };
        let val = (clean_v - net.mean[i]) * net.scale[i];
        buf_a.push(if val.is_finite() { val } else { 0.0 });
    }

    let mut src_is_a = true;
    for (w, b) in &net.layers[..last] {
        let (src, dst) = if src_is_a {
            (buf_a.as_slice(), &mut *buf_b)
        } else {
            (buf_b.as_slice(), &mut *buf_a)
        };
        let prev_len = src.len();
        dst.clear();
        if prev_len == 0 {
            return AnatomyBusChannels::default();
        }
        let out_len = b.len().min(w.len() / prev_len);
        if dst.capacity() < out_len {
            dst.reserve(out_len - dst.capacity());
        }
        for (row, &bias) in w.chunks_exact(prev_len).zip(b.iter()).take(out_len) {
            let mut sum = bias;
            for (&a, &x) in row.iter().zip(src.iter()) {
                sum += a * x;
            }
            let act = silu(sum);
            dst.push(if act.is_finite() { act } else { 0.0 });
        }
        src_is_a = !src_is_a;
    }

    let (src, dst) = if src_is_a {
        (buf_a.as_slice(), &mut *buf_b)
    } else {
        (buf_b.as_slice(), &mut *buf_a)
    };
    let (w_last, b_last) = &net.layers[last];
    if let Some(ch) = eval_last_layer_fast(net, canonical_126, w_last, b_last, src) {
        return ch;
    }
    let prev_len = src.len();
    dst.clear();
    if prev_len == 0 {
        return AnatomyBusChannels::default();
    }
    let out_len = b_last.len().min(w_last.len() / prev_len);
    if dst.capacity() < out_len {
        dst.reserve(out_len - dst.capacity());
    }
    for (row, &bias) in w_last.chunks_exact(prev_len).zip(b_last.iter()).take(out_len) {
        let mut sum = bias;
        for (&a, &x) in row.iter().zip(src.iter()) {
            sum += a * x;
        }
        dst.push(if sum.is_finite() { sum } else { 0.0 });
    }
    decode_anatomy_bus_output(Some(net), dst.as_slice())
}

/// Computes stack-only 21-bone world transforms `(world_p, world_q)`.
#[inline]
fn compute_world_fk(
    pose: &HumanPose,
    rest_heads: &[Vec3; BONE_COUNT],
    parents: &[Option<u8>; BONE_COUNT],
) -> ([Vec3; BONE_COUNT], [Quat; BONE_COUNT]) {
    let mut world_q = [Quat::IDENTITY; BONE_COUNT];
    let mut world_p = [Vec3::ZERO; BONE_COUNT];
    let root_off = sanitize_vec3(pose.root_offset);
    for i in 0..BONE_COUNT {
        let lq = sanitize_quat(pose.local_rot[i]);
        let rh_i = sanitize_vec3(rest_heads[i]);
        if let Some(par) = parents[i] {
            let p = par as usize;
            if p < i {
                world_q[i] = sanitize_quat(world_q[p] * lq);
                let rh_p = sanitize_vec3(rest_heads[p]);
                world_p[i] = world_p[p] + world_q[p] * (rh_i - rh_p);
            } else {
                world_q[i] = lq;
                world_p[i] = rh_i + root_off;
            }
        } else {
            world_q[i] = lq;
            world_p[i] = rh_i + root_off;
        }
    }
    (world_p, world_q)
}

/// Zero-allocation LBS posing strictly over a compact ROI vertex index slice.
fn skin_roi_indices_into(
    indices: &[u32],
    human: &GrownHuman,
    world_p: &[Vec3; BONE_COUNT],
    world_q: &[Quat; BONE_COUNT],
    posed_pos: &mut [Vec3],
    posed_nrm: &mut [Vec3],
) {
    let nv = human
        .positions
        .len()
        .min(human.normals.len())
        .min(human.bones.len())
        .min(human.weights.len())
        .min(posed_pos.len())
        .min(posed_nrm.len());

    for &vi_u32 in indices {
        let vi = vi_u32 as usize;
        if vi >= nv {
            continue;
        }
        let rp = sanitize_vec3(human.positions[vi]);
        let rn = sanitize_vec3(human.normals[vi]);
        let bs = human.bones[vi];
        let ws = human.weights[vi];

        let mut p_out = Vec3::ZERO;
        let mut n_out = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for slot in 0..4 {
            let w = ws[slot];
            if w > 0.0 && w.is_finite() {
                let bi = (bs[slot] as usize).min(BONE_COUNT - 1);
                let rh = sanitize_vec3(human.rest_heads[bi]);
                p_out += (world_p[bi] + world_q[bi] * (rp - rh)) * w;
                n_out += (world_q[bi] * rn) * w;
                w_sum += w;
            }
        }
        if w_sum > 1.0e-6 {
            let inv = 1.0 / w_sum;
            p_out *= inv;
            n_out *= inv;
        } else {
            let pel = HumanBone::Pelvis as usize;
            let rh = sanitize_vec3(human.rest_heads[pel]);
            p_out = world_p[pel] + world_q[pel] * (rp - rh);
            n_out = world_q[pel] * rn;
        }
        posed_pos[vi] = if p_out.is_finite() { p_out } else { world_p[0] };
        posed_nrm[vi] = n_out.try_normalize().unwrap_or(Vec3::Y);
    }
}

/// Per-frame kinematic & physiological inputs passed into [`PelvisInstinctBridge`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvisBridgeFrame<'a> {
    pub dt_s: f32,
    pub gait_phase: f32,
    pub breath_phase: f32,
    pub heart_bpm: f32,
    pub drive: PelvicTissueDrive,
    pub thermal_delta: f32,
    pub contact_cue: f32,
    pub foreskin_retract: f32,
    pub hip_coupling: Option<&'a HipMuscleCoupling>,
}

impl Default for PelvisBridgeFrame<'_> {
    fn default() -> Self {
        Self {
            dt_s: 1.0 / 60.0,
            gait_phase: 0.0,
            breath_phase: 0.0,
            heart_bpm: 72.0,
            drive: PelvicTissueDrive::default(),
            thermal_delta: 0.0,
            contact_cue: 0.0,
            foreskin_retract: 0.0,
            hip_coupling: None,
        }
    }
}

/// Output summary returned by [`PelvisInstinctBridge::step_checked`] and
/// [`PelvisInstinctBridge::step_live_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvisBridgeStepOutput {
    pub features: PelvisInstinctFeatures,
    pub channels: AnatomyBusChannels,
    pub bus_targets: PelvicBusTargets,
    pub action_outputs: AnatomyActionOutputs,
    pub micro_telemetry: Option<PelvicMicroTelemetry>,
    pub xpbd_telemetry: Option<AnatomyTelemetry>,
}

/// Coupled zero-allocation live runtime bridge connecting
/// [`GennyInstinctRouter`] (`/rig/biped/anatomy`) → [`PelvisKinematicsTracker`]
/// → [`AnatomyBusChannels`] → [`PelvicBusTargets`] + [`AnatomyActionOutputs`]
/// → [`LivingPelvisRig`] ([`PelvicMicroRig`] + [`PelvicLiveDriver`] + optional
/// [`WiggyXpbdSolver`]).
#[derive(Clone, Debug)]
pub struct PelvisInstinctBridge {
    tracker: PelvisKinematicsTracker,
    cardiac_phase: f32,
    input_buf: [f32; PELVIS_INSTINCT_INPUT_DIM],
    output_buf: [f32; PELVIS_INSTINCT_OUTPUT_DIM],
    mlp_a: Vec<f32>,
    mlp_b: Vec<f32>,
    posed_pos: Vec<Vec3>,
    posed_nrm: Vec<Vec3>,
    union_roi: Vec<u32>,
    union_roi_sig: (usize, usize, usize),
    cached_schema_hash: u64,
    cached_canonical_126: bool,
    xpbd_targets: Vec<Vec3>,
    xpbd_out: Vec<Vec3>,
    xpbd_colliders: [SoftCollider; 3],
    last_features: PelvisInstinctFeatures,
    last_channels: AnatomyBusChannels,
    last_bus_targets: PelvicBusTargets,
    last_action_outputs: AnatomyActionOutputs,
    last_micro_telemetry: Option<PelvicMicroTelemetry>,
    last_xpbd_telemetry: Option<AnatomyTelemetry>,
}

impl Default for PelvisInstinctBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl PelvisInstinctBridge {
    /// Creates a bridge with preallocated MLP scratch buffers (`0` alloc for
    /// networks up to width `256`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            tracker: PelvisKinematicsTracker::new(),
            cardiac_phase: 0.0,
            input_buf: [0.0; PELVIS_INSTINCT_INPUT_DIM],
            output_buf: [0.0; PELVIS_INSTINCT_OUTPUT_DIM],
            mlp_a: Vec::with_capacity(DEFAULT_MLP_SCRATCH_CAP),
            mlp_b: Vec::with_capacity(DEFAULT_MLP_SCRATCH_CAP),
            posed_pos: Vec::new(),
            posed_nrm: Vec::new(),
            union_roi: Vec::new(),
            union_roi_sig: (0, 0, 0),
            cached_schema_hash: 0,
            cached_canonical_126: false,
            xpbd_targets: Vec::new(),
            xpbd_out: Vec::new(),
            xpbd_colliders: [SoftCollider::Sphere {
                center: Vec3::ZERO,
                radius: 0.01,
            }; 3],
            last_features: PelvisInstinctFeatures::default(),
            last_channels: AnatomyBusChannels::default(),
            last_bus_targets: PelvicBusTargets::default(),
            last_action_outputs: anatomy_channels_to_action_outputs(
                &AnatomyBusChannels::default(),
                &PelvicTissueDrive::default(),
            ),
            last_micro_telemetry: None,
            last_xpbd_telemetry: None,
        }
    }

    /// Creates a bridge with all pose scratch buffers preallocated to match
    /// `human` so [`Self::step_checked`] performs **0 heap allocations** from
    /// the very first frame.
    #[must_use]
    pub fn for_human(human: &GrownHuman) -> Self {
        let mut bridge = Self::new();
        bridge.posed_pos = human.positions.clone();
        bridge.posed_nrm = human.normals.clone();
        bridge
    }

    /// Creates a bridge with both whole-body pose buffers and the deduplicated
    /// pelvic [`Self::union_roi`] (`driver.roi_indices() ∪ micro_rig.roi_indices`)
    /// preallocated for `human` and `rig`.
    #[must_use]
    pub fn for_human_and_rig(human: &GrownHuman, rig: &LivingPelvisRig) -> Self {
        Self::for_human(human).with_rig_roi(rig)
    }

    /// Precomputes the sorted, deduplicated union ROI (`driver.roi_indices() ∪
    /// micro_rig.roi_indices`) on this bridge so overlapping vertices are never
    /// double-skinned during ROI-only refreshes.
    #[must_use]
    pub fn with_rig_roi(mut self, rig: &LivingPelvisRig) -> Self {
        self.precompute_union_roi(rig);
        self
    }

    /// Rebuilds the sorted, deduplicated union ROI (`driver.roi_indices() ∪
    /// micro_rig.roi_indices`) in-place if needed.
    pub fn precompute_union_roi(&mut self, rig: &LivingPelvisRig) {
        let drv_roi = rig.driver.roi_indices();
        let mic_roi: &[u32] = rig
            .micro_rig
            .as_ref()
            .map_or(&[], |m| m.roi_indices.as_slice());
        let sig = (drv_roi.len(), mic_roi.len(), rig.driver.total_mesh_verts());
        if self.union_roi_sig == sig && !self.union_roi.is_empty() {
            return;
        }
        self.union_roi.clear();
        self.union_roi.reserve(drv_roi.len() + mic_roi.len());
        self.union_roi.extend_from_slice(drv_roi);
        self.union_roi.extend_from_slice(mic_roi);
        self.union_roi.sort_unstable();
        self.union_roi.dedup();
        self.union_roi_sig = sig;
    }

    /// Precomputed sorted, deduplicated union of `driver.roi_indices()` and
    /// `micro_rig.roi_indices` (populated via [`Self::for_human_and_rig`],
    /// [`Self::with_rig_roi`], or [`Self::precompute_union_roi`]).
    #[inline]
    #[must_use]
    pub fn union_roi(&self) -> &[u32] {
        &self.union_roi
    }

    /// Zero-allocation ROI-only LBS refresh over the deduplicated
    /// [`Self::union_roi`] slice (ensuring vertices shared by `PelvicLiveDriver`
    /// and `PelvicMicroRig` are skinned **exactly once**).
    pub fn skin_union_roi_into(
        &mut self,
        pose: &HumanPose,
        rig: &LivingPelvisRig,
        human: &GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) {
        self.precompute_union_roi(rig);
        let (world_p, world_q) = compute_world_fk(pose, &human.rest_heads, &human.parents);
        skin_roi_indices_into(
            &self.union_roi,
            human,
            &world_p,
            &world_q,
            posed_pos,
            posed_nrm,
        );
    }

    /// Preallocates XPBD gather/scatter scratch buffers for an optional
    /// [`WiggyXpbdSolver`] of `roi_verts` particles so coupled XPBD steps also
    /// perform **0 heap allocations**.
    #[must_use]
    pub fn with_xpbd_capacity(mut self, roi_verts: usize) -> Self {
        self.xpbd_targets = vec![Vec3::ZERO; roi_verts];
        self.xpbd_out = vec![Vec3::ZERO; roi_verts];
        self
    }

    /// Resets kinematic history and cardiac phase while keeping all scratch
    /// allocations intact.
    pub fn reset(&mut self) {
        self.tracker.reset();
        self.cardiac_phase = 0.0;
        self.input_buf = [0.0; PELVIS_INSTINCT_INPUT_DIM];
        self.output_buf = [0.0; PELVIS_INSTINCT_OUTPUT_DIM];
        self.last_micro_telemetry = None;
        self.last_xpbd_telemetry = None;
    }

    /// Validates strict `/rig/biped/anatomy` class, opt-in gate, and optional
    /// schema hash without mutating any state.
    fn validate_route<'r>(
        router: &'r GennyInstinctRouter,
        class: &RigClass,
        expected_hash: Option<u64>,
    ) -> Result<&'r RigInstinct, RigError> {
        if class != &RigClass::BipedAnatomy {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: class.clone(),
            });
        }
        if !router.anatomy_enabled() {
            return Err(RigError::BusMuted(ANATOMY_NAMESPACE.to_string()));
        }
        let Some(bus) = router.bus() else {
            return Err(RigError::BusNotFound(ANATOMY_NAMESPACE.to_string()));
        };
        bus.route_checked(ANATOMY_NAMESPACE, class, expected_hash)
    }

    #[inline]
    fn resolve_canonical_126(&mut self, net: &RigInstinct, expected_hash: Option<u64>) -> bool {
        if let Some(h) = expected_hash {
            if self.cached_schema_hash == h && h != 0 {
                return self.cached_canonical_126;
            }
            let ok = is_canonical_14ch_126dim_schema(net);
            self.cached_schema_hash = h;
            self.cached_canonical_126 = ok;
            ok
        } else {
            is_canonical_14ch_126dim_schema(net)
        }
    }

    /// Ultra-fast zero-allocation **ROI-only overlay** writing directly into
    /// caller-owned posed vertex buffers `(posed_pos, posed_nrm)` and optional
    /// [`WiggyXpbdSolver`].
    ///
    /// **Caller Contract:** `posed_pos` and `posed_nrm` MUST already hold the
    /// whole-body posed mesh for `pose` (e.g. produced by
    /// [`GrownHuman::pose_into`], with optional compact pelvic refresh via
    /// [`Self::skin_union_roi_into`]). This method runs `PelvicLiveDriver`
    /// (`apply_pelvic_drive_into`) **once** with sex-aware [`PelvicBusTargets`]
    /// and layers `PelvicMicroRig` + analytical soft-tissue collision + optional
    /// XPBD directly onto the posed ROI in `< 25 µs` (`--release`).
    ///
    /// Performs **zero mutation** on `self`, `rig`, `human`, `posed_pos`,
    /// `posed_nrm`, or `xpbd` whenever class isolation (`RigClass::BipedAnatomy`),
    /// `router.anatomy_enabled()`, or schema hash verification fails.
    #[allow(clippy::too_many_arguments)]
    pub fn step_live_into(
        &mut self,
        router: &GennyInstinctRouter,
        class: &RigClass,
        expected_hash: Option<u64>,
        pose: &HumanPose,
        frame: &PelvisBridgeFrame<'_>,
        rig: &mut LivingPelvisRig,
        human: &mut GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> Result<PelvisBridgeStepOutput, RigError> {
        let net = Self::validate_route(router, class, expected_hash)?;
        Ok(self.execute_live_overlay_into(
            net,
            expected_hash,
            pose,
            frame,
            rig,
            human,
            posed_pos,
            posed_nrm,
            xpbd,
        ))
    }

    /// Convenience ROI-only overlay accepting a 22-joint [`CorePose`] and
    /// writing into caller-owned `(posed_pos, posed_nrm)` (already posed via
    /// [`GrownHuman::pose_into`]) with zero mutation on error.
    #[allow(clippy::too_many_arguments)]
    pub fn step_core_live_into(
        &mut self,
        router: &GennyInstinctRouter,
        class: &RigClass,
        expected_hash: Option<u64>,
        core: &CorePose,
        frame: &PelvisBridgeFrame<'_>,
        rig: &mut LivingPelvisRig,
        human: &mut GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> Result<PelvisBridgeStepOutput, RigError> {
        let net = Self::validate_route(router, class, expected_hash)?;
        let pose = retarget_core_pose_to_human(core);
        Ok(self.execute_live_overlay_into(
            net,
            expected_hash,
            &pose,
            frame,
            rig,
            human,
            posed_pos,
            posed_nrm,
            xpbd,
        ))
    }

    /// Strict checked **whole-body** step owning and updating the bridge's
    /// internal preallocated `posed_pos` / `posed_nrm` buffers with **0 heap
    /// allocations** (when built via [`Self::for_human`] or
    /// [`Self::for_human_and_rig`]).
    ///
    /// Applies [`PelvicLiveDriver::apply_to_human`] **exactly once** with
    /// sex-aware [`PelvicBusTargets`], then poses the entire watertight body
    /// mesh via [`GrownHuman::pose_into`] (Dual-Quaternion Skinning + hip PSD)
    /// before layering [`crate::PelvicMicroRig`], analytical thigh/belly
    /// soft-tissue collision, and optional [`WiggyXpbdSolver`] — guaranteeing
    /// tear-free whole-body geometry across all locomotion and stress poses.
    ///
    /// Returns `Err(RigError::BusMuted("/rig/biped/anatomy"))` when
    /// `!router.anatomy_enabled()` and `Err(RigError::ClassMismatch { .. })` for
    /// any `class != RigClass::BipedAnatomy` with **bit-exact zero mutation**.
    #[allow(clippy::too_many_arguments)]
    pub fn step_checked(
        &mut self,
        router: &GennyInstinctRouter,
        class: &RigClass,
        expected_hash: Option<u64>,
        pose: &HumanPose,
        frame: &PelvisBridgeFrame<'_>,
        rig: &mut LivingPelvisRig,
        human: &mut GrownHuman,
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> Result<PelvisBridgeStepOutput, RigError> {
        let net = Self::validate_route(router, class, expected_hash)?;
        // Temporarily move preallocated scratch buffers out to satisfy the
        // disjoint borrow checker without allocating (moves ptr/len/cap only).
        let mut posed_pos = core::mem::take(&mut self.posed_pos);
        let mut posed_nrm = core::mem::take(&mut self.posed_nrm);
        let out = self.execute_whole_body_into(
            net,
            expected_hash,
            pose,
            frame,
            rig,
            human,
            &mut posed_pos,
            &mut posed_nrm,
            xpbd,
        );
        self.posed_pos = posed_pos;
        self.posed_nrm = posed_nrm;
        Ok(out)
    }

    /// Strict checked whole-body step accepting a 22-joint [`CorePose`]
    /// directly, retargeting `CorePose -> HumanPose` only after
    /// `/rig/biped/anatomy` routing succeeds.
    #[allow(clippy::too_many_arguments)]
    pub fn step_core_checked(
        &mut self,
        router: &GennyInstinctRouter,
        class: &RigClass,
        expected_hash: Option<u64>,
        core: &CorePose,
        frame: &PelvisBridgeFrame<'_>,
        rig: &mut LivingPelvisRig,
        human: &mut GrownHuman,
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> Result<PelvisBridgeStepOutput, RigError> {
        let _ = Self::validate_route(router, class, expected_hash)?;
        let pose = retarget_core_pose_to_human(core);
        self.step_checked(router, class, expected_hash, &pose, frame, rig, human, xpbd)
    }

    fn eval_frame_outputs(
        &mut self,
        net: &RigInstinct,
        expected_hash: Option<u64>,
        pose: &HumanPose,
        frame: &PelvisBridgeFrame<'_>,
        kind: PelvicAnatomyKind,
    ) -> (
        f32,
        PelvicTissueDrive,
        PelvisInstinctFeatures,
        AnatomyBusChannels,
        PelvicBusTargets,
        AnatomyActionOutputs,
    ) {
        let clean_drive = frame.drive.sanitized();
        let safe_dt = if frame.dt_s.is_finite() && frame.dt_s > 0.0 {
            frame.dt_s.clamp(KINEMATICS_MIN_DT_S, KINEMATICS_MAX_DT_S)
        } else {
            0.0
        };
        let hr_bpm = clean_default(frame.heart_bpm, 72.0).clamp(45.0, 190.0);
        if safe_dt > 0.0 {
            self.cardiac_phase = (self.cardiac_phase + (hr_bpm / 60.0) * safe_dt).rem_euclid(1.0);
        }

        // 1. Extract 24-float kinematic + physiology features (0 alloc, NaN-safe).
        let features = self.tracker.extract_features(
            pose,
            frame.dt_s,
            frame.gait_phase,
            frame.breath_phase,
            hr_bpm,
            &clean_drive,
            frame.thermal_delta,
            frame.contact_cue,
            kind,
        );
        self.input_buf = features.to_array();

        // 2. Zero-alloc 9×-faster MLP evaluation + signed 14-channel decode.
        let canonical_126 = self.resolve_canonical_126(net, expected_hash);
        let channels = eval_anatomy_channels_into(
            net,
            canonical_126,
            &self.input_buf,
            &mut self.mlp_a,
            &mut self.mlp_b,
        )
        .sanitized();
        self.output_buf = channels.to_array();

        // 3. Project onto sex-aware `PelvicBusTargets` and physically bounded `AnatomyActionOutputs`.
        let bus_targets = anatomy_channels_to_bus_targets(&channels, kind);
        let mut action_outputs = anatomy_channels_to_action_outputs_with_kinematics(
            &channels,
            &clean_drive,
            self.cardiac_phase,
            self.tracker.last_local_accel_mps2(),
        );
        action_outputs.pooled_blood_l = action_outputs
            .pooled_blood_l
            .clamp(0.0, MAX_POOLED_BLOOD_L);
        action_outputs.blood_lost_l = 0.0;

        (
            safe_dt,
            clean_drive,
            features,
            channels,
            bus_targets,
            action_outputs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_optional_xpbd(
        &mut self,
        safe_dt: f32,
        pose: &HumanPose,
        action_outputs: &AnatomyActionOutputs,
        rig: &LivingPelvisRig,
        human: &GrownHuman,
        posed_pos: &mut [Vec3],
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> Option<AnatomyTelemetry> {
        xpbd.map(|solver| {
            let roi = &solver.mesh().roi_indices;
            let n = roi.len();
            if self.xpbd_targets.len() != n {
                self.xpbd_targets.resize(n, Vec3::ZERO);
            }
            if self.xpbd_out.len() != n {
                self.xpbd_out.resize(n, Vec3::ZERO);
            }
            for (i, &gidx) in roi.iter().enumerate() {
                let p = posed_pos.get(gidx as usize).copied().unwrap_or(Vec3::ZERO);
                self.xpbd_targets[i] = sanitize_vec3(p);
            }

            let cur_cfg = solver.config();
            if (cur_cfg.bone_restore_strength - action_outputs.bone_restore_strength).abs() > 1.0e-4
            {
                let mut next_cfg = cur_cfg;
                next_cfg.bone_restore_strength = action_outputs.bone_restore_strength;
                solver.set_config(next_cfg);
            }

            let caps = rig
                .driver
                .collision_capsules(pose, &human.rest_heads, &human.parents);
            for (ci, &(a, b, r0, r1)) in caps.iter().enumerate() {
                // `SoftCollider::Capsule` is uniform-radius; use the conservative
                // distal-biased radius (`r1`) so bilateral thighs never bilaterally
                // crush the scrotum at the crotch apex during scissor-stride poses.
                self.xpbd_colliders[ci] = SoftCollider::Capsule {
                    a,
                    b,
                    radius: r0.min(r1) * 0.88,
                };
            }

            let bend_scale = if rig.driver.kind() == PelvicAnatomyKind::Male {
                1.0
            } else {
                action_outputs
                    .pressures
                    .bending_stiffness_ratio()
                    .clamp(1.0, 2.5)
            };
            let step_in = WiggyStepInput {
                dt_s: safe_dt.min(1.0 / 90.0),
                targets: &self.xpbd_targets[..n],
                gravity: Vec3::ZERO,
                external_accel: Vec3::ZERO,
                external_impulse: action_outputs.inertial_impulse,
                colliders: &self.xpbd_colliders,
                bending_stiffness_scale: bend_scale,
            };
            let tel = solver.step_into(step_in, &mut self.xpbd_out[..n]);
            solver.apply_to_host_into(posed_pos);
            tel
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_live_overlay_into(
        &mut self,
        net: &RigInstinct,
        expected_hash: Option<u64>,
        pose: &HumanPose,
        frame: &PelvisBridgeFrame<'_>,
        rig: &mut LivingPelvisRig,
        human: &mut GrownHuman,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> PelvisBridgeStepOutput {
        let kind = rig.driver.kind();
        let (safe_dt, clean_drive, features, channels, bus_targets, action_outputs) =
            self.eval_frame_outputs(net, expected_hash, pose, frame, kind);

        // Single-apply rest-space driver (preserving sex-aware `bus_targets`) +
        // posed-space micro-rig delta + analytical soft-tissue collision.
        // Note: `channels.hood_retraction` is the female clitoral hood channel;
        // on Male, `PelvicLiveDriver` owns erection prepuce retraction so only
        // explicit `frame.foreskin_retract` drives extra manual prepuce slide.
        let effective_retract = match kind {
            PelvicAnatomyKind::Male => clean_unit(frame.foreskin_retract),
            PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => {
                clean_unit(frame.foreskin_retract).max(channels.hood_retraction)
            }
        };
        let micro_telemetry = rig.step_action_with_targets_into(
            safe_dt,
            &action_outputs,
            pose,
            &clean_drive,
            Some(&channels),
            Some(&bus_targets),
            frame.hip_coupling,
            effective_retract,
            human,
            posed_pos,
            posed_nrm,
        );

        let xpbd_telemetry = self.apply_optional_xpbd(
            safe_dt,
            pose,
            &action_outputs,
            rig,
            human,
            posed_pos,
            xpbd,
        );

        self.record_step_output(
            features,
            channels,
            bus_targets,
            action_outputs,
            micro_telemetry,
            xpbd_telemetry,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_whole_body_into(
        &mut self,
        net: &RigInstinct,
        expected_hash: Option<u64>,
        pose: &HumanPose,
        frame: &PelvisBridgeFrame<'_>,
        rig: &mut LivingPelvisRig,
        human: &mut GrownHuman,
        posed_pos: &mut Vec<Vec3>,
        posed_nrm: &mut Vec<Vec3>,
        xpbd: Option<&mut WiggyXpbdSolver>,
    ) -> PelvisBridgeStepOutput {
        let kind = rig.driver.kind();
        let (safe_dt, clean_drive, features, channels, bus_targets, action_outputs) =
            self.eval_frame_outputs(net, expected_hash, pose, frame, kind);

        // 1. Apply rest-space pelvic morphs & mucosal shading ONCE (preserving sex-aware targets).
        let effective_drive =
            rig.apply_action_drive_to_human(&action_outputs, &clean_drive, Some(&bus_targets), human);

        // 2. Skin the ENTIRE watertight body mesh via zero-alloc DQS + analytical hip/groin PSD
        //    so body, thighs, and updated pelvis deform seamlessly with zero boundary tearing.
        human.pose_into(pose, posed_pos, posed_nrm);

        // 3. Layer 10-joint `PelvicMicroRig` deltas + analytical thigh/belly soft-tissue collision
        //    (without re-running `PelvicLiveDriver::apply_to_human`).
        let effective_retract = match kind {
            PelvicAnatomyKind::Male => clean_unit(frame.foreskin_retract),
            PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => {
                clean_unit(frame.foreskin_retract).max(channels.hood_retraction)
            }
        };
        let micro_telemetry = rig.apply_action_posed_only_into(
            safe_dt,
            &action_outputs,
            pose,
            &effective_drive,
            Some(&channels),
            frame.hip_coupling,
            effective_retract,
            human,
            posed_pos.as_mut_slice(),
            posed_nrm.as_mut_slice(),
        );

        // 4. Optional zero-alloc `WiggyXpbdSolver` soft-tissue dynamics pass.
        let xpbd_telemetry = self.apply_optional_xpbd(
            safe_dt,
            pose,
            &action_outputs,
            rig,
            human,
            posed_pos.as_mut_slice(),
            xpbd,
        );

        self.record_step_output(
            features,
            channels,
            bus_targets,
            action_outputs,
            micro_telemetry,
            xpbd_telemetry,
        )
    }

    #[inline]
    fn record_step_output(
        &mut self,
        features: PelvisInstinctFeatures,
        channels: AnatomyBusChannels,
        bus_targets: PelvicBusTargets,
        action_outputs: AnatomyActionOutputs,
        micro_telemetry: Option<PelvicMicroTelemetry>,
        xpbd_telemetry: Option<AnatomyTelemetry>,
    ) -> PelvisBridgeStepOutput {
        self.last_features = features;
        self.last_channels = channels;
        self.last_bus_targets = bus_targets;
        self.last_action_outputs = action_outputs;
        self.last_micro_telemetry = micro_telemetry;
        self.last_xpbd_telemetry = xpbd_telemetry;

        PelvisBridgeStepOutput {
            features,
            channels,
            bus_targets,
            action_outputs,
            micro_telemetry,
            xpbd_telemetry,
        }
    }

    /// Preallocated 24-float input feature scratch buffer from the last step.
    #[inline]
    #[must_use]
    pub const fn input_buf(&self) -> &[f32; PELVIS_INSTINCT_INPUT_DIM] {
        &self.input_buf
    }

    /// Preallocated 14-float decoded channel output buffer from the last step.
    #[inline]
    #[must_use]
    pub const fn output_buf(&self) -> &[f32; PELVIS_INSTINCT_OUTPUT_DIM] {
        &self.output_buf
    }

    /// Internal posed vertex positions updated by [`Self::step_checked`].
    #[inline]
    #[must_use]
    pub fn posed_positions(&self) -> &[Vec3] {
        &self.posed_pos
    }

    /// Internal posed vertex normals updated by [`Self::step_checked`].
    #[inline]
    #[must_use]
    pub fn posed_normals(&self) -> &[Vec3] {
        &self.posed_nrm
    }

    /// Shared reference to the internal [`PelvisKinematicsTracker`].
    #[inline]
    #[must_use]
    pub const fn tracker(&self) -> &PelvisKinematicsTracker {
        &self.tracker
    }

    /// Most recently extracted [`PelvisInstinctFeatures`].
    #[inline]
    #[must_use]
    pub const fn last_features(&self) -> PelvisInstinctFeatures {
        self.last_features
    }

    /// Most recently decoded [`AnatomyBusChannels`].
    #[inline]
    #[must_use]
    pub const fn last_channels(&self) -> AnatomyBusChannels {
        self.last_channels
    }

    /// Most recently derived [`PelvicBusTargets`].
    #[inline]
    #[must_use]
    pub const fn last_bus_targets(&self) -> PelvicBusTargets {
        self.last_bus_targets
    }

    /// Most recently derived [`AnatomyActionOutputs`].
    #[inline]
    #[must_use]
    pub const fn last_action_outputs(&self) -> AnatomyActionOutputs {
        self.last_action_outputs
    }

    /// Most recent [`PelvicMicroTelemetry`], if a [`crate::PelvicMicroRig`] ran.
    #[inline]
    #[must_use]
    pub const fn last_micro_telemetry(&self) -> Option<PelvicMicroTelemetry> {
        self.last_micro_telemetry
    }

    /// Most recent [`AnatomyTelemetry`], if a [`WiggyXpbdSolver`] ran.
    #[inline]
    #[must_use]
    pub const fn last_xpbd_telemetry(&self) -> Option<AnatomyTelemetry> {
        self.last_xpbd_telemetry
    }
}
