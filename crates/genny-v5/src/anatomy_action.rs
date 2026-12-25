// SPDX-License-Identifier: GPL-3.0-only

//! Instinct `/rig/biped/anatomy` procedural action controller (`G6`, `G9`, `M4`).
//!
//! Replaces fragile substring guessing with an explicit 14-channel typed
//! muscle/action contract bound strictly to [`RigClass::BipedAnatomy`]
//! (`/rig/biped/anatomy`), and implements [`AnatomyActionController`] — a
//! zero-allocation, `NaN`/`Inf`-safe state machine composing all 6 coupled
//! procedural life channels:
//! 1. Respiratory rhythm + arterial heartbeat turgor pulse (`>= 1.0 Hz` at rest),
//! 2. Phasic/tonic pelvic-floor Kegel contraction wave,
//! 3. Inertial gait / thrust / recoil sway + dynamic `GN_Tools` Bone Restore,
//! 4. Thermal dartos/cremaster reflex with natural L/R asymmetry,
//! 5. Thigh-contact squeeze & abduction stretch coupling with pressure hold,
//! 6. Lagged vascular arousal filling (`P_cav` leads `P_spo`, `blood_lost_l == 0.0`).

#![forbid(unsafe_code)]

use core::f32::consts::TAU;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::rig_instinct::{RigChannel, RigClass, RigError, RigSchema};
use genny_pelvis::bus::{ANATOMY_BUS_NAMESPACE, AnatomyBusPrediction};

use crate::anatomy_contracts::{
    AnatomyActionId, AnatomyActionInputs, AnatomyActionOutputs, HydrostaticPressures,
};
use crate::pelvic_live::PelvicBusTargets;

/// Fixed count of canonical typed `/rig/biped/anatomy` channels.
pub const ANATOMY_CHANNEL_COUNT: usize = 14;

/// Canonical typed channel names for `/rig/biped/anatomy`.
pub const ANATOMY_CHANNEL_NAMES: [&str; ANATOMY_CHANNEL_COUNT] = [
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

/// Canonical resting default tips for [`build_default_anatomy_instinct_schema`].
const DEFAULT_SCHEMA_TIPS: [&str; 4] = ["LeftHand", "RightHand", "LeftFoot", "RightFoot"];

/// Physiological hard ceiling on reversibly sequestered pelvic blood volume (litres).
pub const MAX_POOLED_BLOOD_L: f32 = 0.5;

/// Typed identifier for every channel in [`ANATOMY_CHANNEL_NAMES`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnatomyChannelId {
    Bulbospongiosus = 0,
    Ischiocavernosus = 1,
    LevatorAni = 2,
    AnalSphincter = 3,
    CremasterL = 4,
    CremasterR = 5,
    DartosTone = 6,
    LabialSpread = 7,
    HoodRetraction = 8,
    CanalOpen = 9,
    AnusPucker = 10,
    HydrostaticFill = 11,
    Moisture = 12,
    BoneRestore = 13,
}

impl AnatomyChannelId {
    /// All 14 canonical channels in index order.
    pub const ALL: [Self; ANATOMY_CHANNEL_COUNT] = [
        Self::Bulbospongiosus,
        Self::Ischiocavernosus,
        Self::LevatorAni,
        Self::AnalSphincter,
        Self::CremasterL,
        Self::CremasterR,
        Self::DartosTone,
        Self::LabialSpread,
        Self::HoodRetraction,
        Self::CanalOpen,
        Self::AnusPucker,
        Self::HydrostaticFill,
        Self::Moisture,
        Self::BoneRestore,
    ];

    /// Zero-based index into [`ANATOMY_CHANNEL_NAMES`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical channel name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        ANATOMY_CHANNEL_NAMES[self as usize]
    }

    /// Canonical OSC address under `/rig/biped/anatomy/`.
    #[must_use]
    pub fn address(self) -> String {
        RigClass::BipedAnatomy.address_for(self.name())
    }

    /// Resolves an exact channel name, OSC address suffix, or explicit `V_and_A` /
    /// `penis_simple` alias (`retract_labia`, `open_canal`, `pucker_anus`).
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        let leaf = raw.rsplit('/').next().unwrap_or(raw).trim();
        if leaf.eq_ignore_ascii_case("bulbospongiosus") {
            Some(Self::Bulbospongiosus)
        } else if leaf.eq_ignore_ascii_case("ischiocavernosus") {
            Some(Self::Ischiocavernosus)
        } else if leaf.eq_ignore_ascii_case("levator_ani") {
            Some(Self::LevatorAni)
        } else if leaf.eq_ignore_ascii_case("anal_sphincter") {
            Some(Self::AnalSphincter)
        } else if leaf.eq_ignore_ascii_case("cremaster_l") {
            Some(Self::CremasterL)
        } else if leaf.eq_ignore_ascii_case("cremaster_r") {
            Some(Self::CremasterR)
        } else if leaf.eq_ignore_ascii_case("dartos_tone") {
            Some(Self::DartosTone)
        } else if leaf.eq_ignore_ascii_case("labial_spread")
            || leaf.eq_ignore_ascii_case("retract_labia")
        {
            Some(Self::LabialSpread)
        } else if leaf.eq_ignore_ascii_case("hood_retraction") {
            Some(Self::HoodRetraction)
        } else if leaf.eq_ignore_ascii_case("canal_open")
            || leaf.eq_ignore_ascii_case("open_canal")
        {
            Some(Self::CanalOpen)
        } else if leaf.eq_ignore_ascii_case("anus_pucker")
            || leaf.eq_ignore_ascii_case("pucker_anus")
        {
            Some(Self::AnusPucker)
        } else if leaf.eq_ignore_ascii_case("hydrostatic_fill") {
            Some(Self::HydrostaticFill)
        } else if leaf.eq_ignore_ascii_case("moisture") {
            Some(Self::Moisture)
        } else if leaf.eq_ignore_ascii_case("bone_restore") {
            Some(Self::BoneRestore)
        } else {
            None
        }
    }
}

/// Builds a validated [`RigSchema`] bound strictly to [`RigClass::BipedAnatomy`]
/// (`/rig/biped/anatomy`) containing all 14 typed [`ANATOMY_CHANNEL_NAMES`].
#[must_use]
pub fn build_anatomy_instinct_schema(
    root: impl Into<String>,
    scale_m: f32,
    tips: Vec<String>,
) -> RigSchema {
    let root_name = root.into();
    let root_clean = if root_name.trim().is_empty() {
        "pelvis".to_string()
    } else {
        root_name
    };
    let clean_scale = if scale_m.is_finite() && scale_m > 0.0 {
        scale_m
    } else {
        1.0
    };
    let clean_tips = if tips.is_empty() {
        DEFAULT_SCHEMA_TIPS
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    } else {
        tips
    };

    let channels = ANATOMY_CHANNEL_NAMES
        .iter()
        .map(|name| {
            RigChannel::new(
                &RigClass::BipedAnatomy,
                (*name).to_string(),
                root_clean.clone(),
                true,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )
        })
        .collect();

    RigSchema::new(
        RigClass::BipedAnatomy,
        root_clean,
        clean_scale,
        clean_tips,
        channels,
    )
}

/// Builds the canonical default `/rig/biped/anatomy` [`RigSchema`] with root
/// `"pelvis"`, unit metric scale `1.0`, and all 14 typed muscle/action channels.
#[must_use]
pub fn build_default_anatomy_instinct_schema() -> RigSchema {
    build_anatomy_instinct_schema(
        "pelvis",
        1.0,
        DEFAULT_SCHEMA_TIPS
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    )
}

/// Deterministic, typed 14-channel payload for `/rig/biped/anatomy` replacing
/// fragile substring guessing while preserving [`PelvicBusTargets`] compatibility.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnatomyBusChannels {
    pub bulbospongiosus: f32,
    pub ischiocavernosus: f32,
    pub levator_ani: f32,
    pub anal_sphincter: f32,
    pub cremaster_l: f32,
    pub cremaster_r: f32,
    pub dartos_tone: f32,
    pub labial_spread: f32,
    pub hood_retraction: f32,
    pub canal_open: f32,
    pub anus_pucker: f32,
    pub hydrostatic_fill: f32,
    pub moisture: f32,
    pub bone_restore: f32,
}

impl AnatomyBusChannels {
    /// Sanitizes every channel into finite `[0.0, 1.0]` bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            bulbospongiosus: clean_unit(self.bulbospongiosus),
            ischiocavernosus: clean_unit(self.ischiocavernosus),
            levator_ani: clean_unit(self.levator_ani),
            anal_sphincter: clean_unit(self.anal_sphincter),
            cremaster_l: clean_unit(self.cremaster_l),
            cremaster_r: clean_unit(self.cremaster_r),
            dartos_tone: clean_unit(self.dartos_tone),
            labial_spread: clean_unit(self.labial_spread),
            hood_retraction: clean_unit(self.hood_retraction),
            canal_open: clean_unit(self.canal_open),
            anus_pucker: clean_unit(self.anus_pucker),
            hydrostatic_fill: clean_unit(self.hydrostatic_fill),
            moisture: clean_unit(self.moisture),
            bone_restore: clean_unit(self.bone_restore),
        }
    }

    /// Packs all 14 channels in canonical [`ANATOMY_CHANNEL_NAMES`] order.
    #[must_use]
    pub fn to_array(&self) -> [f32; ANATOMY_CHANNEL_COUNT] {
        let s = self.sanitized();
        [
            s.bulbospongiosus,
            s.ischiocavernosus,
            s.levator_ani,
            s.anal_sphincter,
            s.cremaster_l,
            s.cremaster_r,
            s.dartos_tone,
            s.labial_spread,
            s.hood_retraction,
            s.canal_open,
            s.anus_pucker,
            s.hydrostatic_fill,
            s.moisture,
            s.bone_restore,
        ]
    }

    /// Unpacks 14 canonical channel scalars in [`ANATOMY_CHANNEL_NAMES`] order.
    #[must_use]
    pub fn from_array(values: [f32; ANATOMY_CHANNEL_COUNT]) -> Self {
        Self {
            bulbospongiosus: values[0],
            ischiocavernosus: values[1],
            levator_ani: values[2],
            anal_sphincter: values[3],
            cremaster_l: values[4],
            cremaster_r: values[5],
            dartos_tone: values[6],
            labial_spread: values[7],
            hood_retraction: values[8],
            canal_open: values[9],
            anus_pucker: values[10],
            hydrostatic_fill: values[11],
            moisture: values[12],
            bone_restore: values[13],
        }
        .sanitized()
    }

    /// Sets one typed channel slot to a sanitized `[0.0, 1.0]` scalar.
    #[inline]
    pub fn set(&mut self, id: AnatomyChannelId, value: f32) {
        let v = clean_unit(value);
        match id {
            AnatomyChannelId::Bulbospongiosus => self.bulbospongiosus = v,
            AnatomyChannelId::Ischiocavernosus => self.ischiocavernosus = v,
            AnatomyChannelId::LevatorAni => self.levator_ani = v,
            AnatomyChannelId::AnalSphincter => self.anal_sphincter = v,
            AnatomyChannelId::CremasterL => self.cremaster_l = v,
            AnatomyChannelId::CremasterR => self.cremaster_r = v,
            AnatomyChannelId::DartosTone => self.dartos_tone = v,
            AnatomyChannelId::LabialSpread => self.labial_spread = v,
            AnatomyChannelId::HoodRetraction => self.hood_retraction = v,
            AnatomyChannelId::CanalOpen => self.canal_open = v,
            AnatomyChannelId::AnusPucker => self.anus_pucker = v,
            AnatomyChannelId::HydrostaticFill => self.hydrostatic_fill = v,
            AnatomyChannelId::Moisture => self.moisture = v,
            AnatomyChannelId::BoneRestore => self.bone_restore = v,
        }
    }

    /// Reads one typed channel slot.
    #[inline]
    #[must_use]
    pub const fn get(&self, id: AnatomyChannelId) -> f32 {
        match id {
            AnatomyChannelId::Bulbospongiosus => self.bulbospongiosus,
            AnatomyChannelId::Ischiocavernosus => self.ischiocavernosus,
            AnatomyChannelId::LevatorAni => self.levator_ani,
            AnatomyChannelId::AnalSphincter => self.anal_sphincter,
            AnatomyChannelId::CremasterL => self.cremaster_l,
            AnatomyChannelId::CremasterR => self.cremaster_r,
            AnatomyChannelId::DartosTone => self.dartos_tone,
            AnatomyChannelId::LabialSpread => self.labial_spread,
            AnatomyChannelId::HoodRetraction => self.hood_retraction,
            AnatomyChannelId::CanalOpen => self.canal_open,
            AnatomyChannelId::AnusPucker => self.anus_pucker,
            AnatomyChannelId::HydrostaticFill => self.hydrostatic_fill,
            AnatomyChannelId::Moisture => self.moisture,
            AnatomyChannelId::BoneRestore => self.bone_restore,
        }
    }

    /// Converts an [`AnatomyActionOutputs`] frame into canonical typed channels.
    #[must_use]
    pub fn from_outputs(outputs: &AnatomyActionOutputs) -> Self {
        let tension = clean_unit(outputs.pressures.tunica_tension);
        let spread = clean_unit(outputs.labial_spread);
        let lev = clean_unit(outputs.levator_ani);
        let anal = clean_unit(outputs.anal_sphincter);
        let canal_open = (0.52 * spread + 0.36 * tension * (1.0 - 0.55 * lev)).clamp(0.0, 1.0);
        Self {
            bulbospongiosus: outputs.bulbospongiosus,
            ischiocavernosus: outputs.ischiocavernosus,
            levator_ani: lev,
            anal_sphincter: anal,
            cremaster_l: outputs.cremaster_l,
            cremaster_r: outputs.cremaster_r,
            dartos_tone: outputs.dartos_tone,
            labial_spread: spread,
            hood_retraction: outputs.hood_retraction,
            canal_open,
            anus_pucker: anal,
            hydrostatic_fill: outputs.pressures.fullness,
            moisture: outputs.moisture,
            bone_restore: outputs.bone_restore_strength,
        }
        .sanitized()
    }

    /// Projects typed channels onto legacy [`PelvicBusTargets`] for backwards compatibility.
    #[must_use]
    pub fn to_bus_targets(&self) -> PelvicBusTargets {
        let s = self.sanitized();
        let engorgement_hint = if s.hydrostatic_fill > 0.62 {
            ((s.hydrostatic_fill - 0.62) / 0.38).clamp(0.0, 1.0)
        } else {
            0.0
        };
        PelvicBusTargets {
            aperture: s.canal_open.max(0.75 * s.labial_spread).clamp(0.0, 1.0),
            fold: (0.65 * s.hood_retraction + 0.35 * s.labial_spread).clamp(-1.0, 1.0),
            tone: s
                .bulbospongiosus
                .max(s.levator_ani)
                .max(s.anal_sphincter)
                .max(s.anus_pucker)
                .clamp(0.0, 1.0),
            engorgement_hint,
        }
        .sanitized()
    }

    /// Lifts legacy [`PelvicBusTargets`] into typed channels.
    #[must_use]
    pub fn from_bus_targets(targets: &PelvicBusTargets) -> Self {
        let t = targets.sanitized();
        let fold_pos = t.fold.max(0.0);
        Self {
            bulbospongiosus: t.tone,
            ischiocavernosus: (0.85 * t.tone).clamp(0.0, 1.0),
            levator_ani: t.tone,
            anal_sphincter: (0.75 * t.tone).clamp(0.0, 1.0),
            cremaster_l: (0.40 * t.tone).clamp(0.0, 1.0),
            cremaster_r: (0.44 * t.tone).clamp(0.0, 1.0),
            dartos_tone: (0.45 * t.tone + 0.20 * t.engorgement_hint).clamp(0.0, 1.0),
            labial_spread: (0.65 * t.aperture + 0.35 * fold_pos).clamp(0.0, 1.0),
            hood_retraction: fold_pos,
            canal_open: t.aperture,
            anus_pucker: (0.75 * t.tone).clamp(0.0, 1.0),
            hydrostatic_fill: (0.62 + 0.38 * t.engorgement_hint).clamp(0.0, 1.0),
            moisture: (0.60 * t.engorgement_hint).clamp(0.0, 1.0),
            bone_restore: (0.35 + 0.25 * t.tone).clamp(0.0, 1.0),
        }
        .sanitized()
    }

    /// Deterministically decodes an [`AnatomyBusPrediction`] using exact typed
    /// channel lookup against [`ANATOMY_CHANNEL_NAMES`] / `V_and_A` aliases,
    /// falling back cleanly to [`PelvicBusTargets::from_prediction`] if no typed
    /// channel names are present.
    #[must_use]
    pub fn from_prediction(
        channels: Option<&[RigChannel]>,
        preds: &AnatomyBusPrediction,
    ) -> Self {
        if preds.is_empty() {
            return Self::default();
        }
        let mut out = Self::default();
        let mut matched_any = false;

        if let Some(cs) = channels {
            for (i, &(raw_q, raw_pos)) in preds.iter().enumerate() {
                let Some(ch) = cs.get(i) else { continue };
                let Some(id) = AnatomyChannelId::from_name(&ch.name)
                    .or_else(|| AnatomyChannelId::from_name(&ch.address))
                else {
                    continue;
                };
                let q = sanitize_quat(raw_q);
                let ang_norm = (clean_range(q.angle_between(Quat::IDENTITY), 0.0, core::f32::consts::PI)
                    / 1.1)
                    .clamp(0.0, 1.0);
                let pos_norm = match raw_pos {
                    Some(p) if p.is_finite() => {
                        (sanitize_vec3(p - ch.rest_pos()).length() / 0.08).clamp(0.0, 1.0)
                    }
                    _ => 0.0,
                };
                let scalar = ang_norm.max(pos_norm).clamp(0.0, 1.0);
                out.set(id, scalar);
                matched_any = true;
            }
        }

        if matched_any {
            out.sanitized()
        } else {
            let legacy = PelvicBusTargets::from_prediction(channels, preds);
            Self::from_bus_targets(&legacy)
        }
    }
}

/// Zero-allocation procedural life state machine for `/rig/biped/anatomy`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyActionController {
    cardiac_phase: f32,
    breath_phase: f32,
    kegel_phase: f32,
    gait_phase: f32,
    thrust_phase: f32,
    engorgement: f32,
    p_cav_state_kpa: f32,
    p_spo_state_kpa: f32,
    moisture: f32,
    bulbospongiosus: f32,
    ischiocavernosus: f32,
    levator_ani: f32,
    anal_sphincter: f32,
    cremaster_l: f32,
    cremaster_r: f32,
    dartos_tone: f32,
    labial_spread: f32,
    hood_retraction: f32,
    bone_restore_strength: f32,
    prev_accel: Vec3,
    sway_impulse: Vec3,
    pooled_blood_l: f32,
    blood_lost_l: f32,
}

impl Default for AnatomyActionController {
    fn default() -> Self {
        let rest = HydrostaticPressures::from_engorgement(0.0, 0.0, 0.0);
        Self {
            cardiac_phase: 0.0,
            breath_phase: 0.0,
            kegel_phase: 0.0,
            gait_phase: 0.0,
            thrust_phase: 0.0,
            engorgement: 0.0,
            p_cav_state_kpa: rest.p_cavernosa_kpa - rest.pulse_delta_kpa,
            p_spo_state_kpa: rest.p_spongiosum_kpa - 0.65 * rest.pulse_delta_kpa,
            moisture: 0.0,
            bulbospongiosus: 0.0,
            ischiocavernosus: 0.0,
            levator_ani: 0.0,
            anal_sphincter: 0.0,
            cremaster_l: 0.0,
            cremaster_r: 0.0,
            dartos_tone: 0.14,
            labial_spread: 0.0,
            hood_retraction: 0.0,
            bone_restore_strength: 0.35,
            prev_accel: Vec3::ZERO,
            sway_impulse: Vec3::ZERO,
            pooled_blood_l: 0.0,
            blood_lost_l: 0.0,
        }
    }
}

impl AnatomyActionController {
    /// Creates a new resting [`AnatomyActionController`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all autonomic phases, vascular pressures, and muscle states to rest.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Current wrapped cardiac phase in `[0.0, 1.0)`.
    #[inline]
    #[must_use]
    pub const fn cardiac_phase(&self) -> f32 {
        self.cardiac_phase
    }

    /// Current wrapped respiratory phase in `[0.0, 1.0)`.
    #[inline]
    #[must_use]
    pub const fn breath_phase(&self) -> f32 {
        self.breath_phase
    }

    /// Strict physiological invariant: cumulative blood loss is always `0.0`.
    #[inline]
    #[must_use]
    pub const fn blood_lost_l(&self) -> f32 {
        self.blood_lost_l
    }

    /// Advances all 6 coupled procedural life channels with **0 heap allocations**
    /// and strict `NaN`/`Inf` sanitization.
    pub fn step(&mut self, inputs: &AnatomyActionInputs, dt_s: f32) -> AnatomyActionOutputs {
        let safe_dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s.min(0.25)
        } else {
            0.0
        };

        let intensity = clean_unit(inputs.intensity);
        let hr_bpm = clean_default_range(inputs.heart_rate_bpm, 72.0, 45.0, 190.0);
        let br_bpm = clean_default_range(inputs.breath_rate_bpm, 14.0, 8.0, 40.0);
        let skin_temp_c = clean_default_range(inputs.skin_temp_c, 32.0, 10.0, 42.0);
        let raw_eng_target = clean_unit(inputs.engorgement_target);
        let raw_abd = clean_range(inputs.thigh_abduction_rad, 0.0, 1.1) / 1.1;
        let sqz = clean_unit(inputs.thigh_squeeze);
        let base_restore = clean_unit(inputs.bone_restore_strength);
        let accel = sanitize_vec3(inputs.pelvis_accel_mps2).clamp_length_max(25.0);

        // 1. Breathing + arterial heartbeat phases (zero drift via rem_euclid).
        self.cardiac_phase = (self.cardiac_phase + (hr_bpm / 60.0) * safe_dt).rem_euclid(1.0);
        self.breath_phase = (self.breath_phase + (br_bpm / 60.0) * safe_dt).rem_euclid(1.0);
        let breath_wave = 0.5 - 0.5 * (self.breath_phase * TAU).cos(); // 0 inhale .. 1 exhale

        // 5. Abduction stretch & thigh squeeze coupling (also holds hydrostatic pressure).
        let abd_eff = match inputs.action {
            AnatomyActionId::AbductionStretch => raw_abd.max(0.55 + 0.45 * intensity),
            _ => raw_abd,
        };
        let eng_hold_floor = match inputs.action {
            AnatomyActionId::AbductionStretch => (0.38 * abd_eff * (0.4 + 0.6 * intensity)).min(0.65),
            _ => 0.12 * sqz * self.engorgement,
        };

        // 6. Vascular arousal filling target & lagged ramp.
        let eng_target = match inputs.action {
            AnatomyActionId::ArousalRamp => raw_eng_target.max(0.25 + 0.75 * intensity),
            AnatomyActionId::ThrustRecoil => raw_eng_target.max(0.45 * intensity),
            AnatomyActionId::AbductionStretch => raw_eng_target.max(eng_hold_floor),
            _ => raw_eng_target.max(eng_hold_floor),
        }
        .clamp(0.0, 1.0);
        let eng_tau = if eng_target >= self.engorgement { 0.65 } else { 1.55 };
        self.engorgement = exp_approach(self.engorgement, eng_target, eng_tau, safe_dt).clamp(0.0, 1.0);

        let moist_target = (self.engorgement * (0.72 + 0.28 * intensity) - 0.04)
            .clamp(0.0, 1.0)
            * if matches!(inputs.action, AnatomyActionId::ColdReflex) {
                0.70
            } else {
                1.0
            };
        let moist_tau = if moist_target >= self.moisture { 1.05 } else { 2.20 };
        self.moisture = exp_approach(self.moisture, moist_target, moist_tau, safe_dt).clamp(0.0, 1.0);

        // 2. Phasic / tonic pelvic-floor Kegel contraction wave.
        let kegel_hz = match inputs.action {
            AnatomyActionId::PelvicFloorPulse => 0.85 + 0.55 * intensity,
            AnatomyActionId::ThrustRecoil => 1.15 + 0.65 * intensity,
            _ => 0.22,
        };
        self.kegel_phase = (self.kegel_phase + kegel_hz * safe_dt).rem_euclid(1.0);

        let (bulbo_t, ischio_t, lev_t, anal_t) = match inputs.action {
            AnatomyActionId::PelvicFloorPulse => {
                let p_b = (self.kegel_phase * TAU).sin().max(0.0).powf(1.3);
                let p_i = ((self.kegel_phase - 0.05).rem_euclid(1.0) * TAU)
                    .sin()
                    .max(0.0)
                    .powf(0.9);
                let p_l = ((self.kegel_phase - 0.11).rem_euclid(1.0) * TAU)
                    .sin()
                    .max(0.0)
                    .powf(1.05);
                let p_a = ((self.kegel_phase - 0.19).rem_euclid(1.0) * TAU)
                    .sin()
                    .max(0.0)
                    .powf(1.2);
                let amp = (0.35 + 0.65 * intensity).clamp(0.0, 1.0);
                (
                    (0.18 * amp + 0.82 * amp * p_b).clamp(0.0, 1.0),
                    (0.24 * amp + 0.72 * amp * p_i).clamp(0.0, 1.0),
                    (0.20 * amp + 0.76 * amp * p_l).clamp(0.0, 1.0),
                    (0.16 * amp + 0.78 * amp * p_a).clamp(0.0, 1.0),
                )
            }
            AnatomyActionId::ThrustRecoil => {
                let p_r = (self.kegel_phase * TAU).sin().max(0.0);
                let amp = 0.28 + 0.42 * intensity;
                (
                    (amp * p_r + 0.12 * self.engorgement).clamp(0.0, 1.0),
                    (0.32 * self.engorgement + 0.45 * amp * p_r).clamp(0.0, 1.0),
                    (0.20 * amp * p_r + 0.05 * breath_wave).clamp(0.0, 1.0),
                    (0.18 * amp * p_r + 0.04 * breath_wave).clamp(0.0, 1.0),
                )
            }
            AnatomyActionId::ArousalRamp => {
                let tonic = 0.12 + 0.24 * self.engorgement;
                (
                    (0.10 + 0.26 * self.engorgement).clamp(0.0, 1.0),
                    (0.18 + 0.45 * self.engorgement).clamp(0.0, 1.0),
                    (tonic + 0.04 * breath_wave).clamp(0.0, 1.0),
                    (0.10 * self.engorgement + 0.04 * breath_wave).clamp(0.0, 1.0),
                )
            }
            AnatomyActionId::ColdReflex => (
                0.08 * intensity,
                0.10 * intensity,
                (0.10 + 0.18 * intensity + 0.04 * breath_wave).clamp(0.0, 1.0),
                (0.12 + 0.20 * intensity).clamp(0.0, 1.0),
            ),
            AnatomyActionId::WarmRelax => (
                0.02,
                0.02,
                (0.03 + 0.03 * breath_wave).clamp(0.0, 1.0),
                0.02,
            ),
            AnatomyActionId::AbductionStretch => (
                0.06,
                (0.14 * self.engorgement + 0.10 * abd_eff).clamp(0.0, 1.0),
                (0.08 + 0.12 * sqz + 0.03 * breath_wave).clamp(0.0, 1.0),
                (0.06 + 0.08 * sqz).clamp(0.0, 1.0),
            ),
            AnatomyActionId::AutonomicRest | AnatomyActionId::LocomotionSway => (
                (0.03 + 0.06 * self.engorgement).clamp(0.0, 1.0),
                (0.04 + 0.16 * self.engorgement).clamp(0.0, 1.0),
                (0.04 + 0.05 * breath_wave + 0.10 * sqz).clamp(0.0, 1.0),
                (0.03 + 0.04 * breath_wave + 0.08 * sqz).clamp(0.0, 1.0),
            ),
        };
        let pf_tau = 0.08;
        self.bulbospongiosus = exp_approach(self.bulbospongiosus, bulbo_t, pf_tau, safe_dt);
        self.ischiocavernosus = exp_approach(self.ischiocavernosus, ischio_t, pf_tau, safe_dt);
        self.levator_ani = exp_approach(self.levator_ani, lev_t, 0.10, safe_dt);
        self.anal_sphincter = exp_approach(self.anal_sphincter, anal_t, 0.11, safe_dt);

        // 4. Thermal dartos / cremaster reflex with natural bilateral asymmetry (R > L).
        let temp_cold = ((34.0 - skin_temp_c) / 14.0).clamp(0.0, 1.0);
        let cold_drive = match inputs.action {
            AnatomyActionId::ColdReflex => temp_cold.max(0.45 + 0.55 * intensity),
            AnatomyActionId::WarmRelax => temp_cold.min(0.12 * (1.0 - 0.72 * intensity)),
            _ => temp_cold,
        };
        let dartos_target =
            (0.10 + 0.72 * cold_drive + 0.18 * self.bulbospongiosus + 0.12 * self.engorgement)
                .clamp(0.0, 1.0);
        let crema_base =
            (0.04 + 0.68 * cold_drive + 0.28 * self.levator_ani + 0.14 * self.engorgement)
                .clamp(0.0, 0.96);
        let crema_l_target = (crema_base * 0.92).clamp(0.0, 0.96);
        let crema_r_target = (crema_base * 1.05 + 0.015 * cold_drive).clamp(0.0, 1.0);
        let dartos_tau = if dartos_target >= self.dartos_tone { 0.32 } else { 0.55 };
        let crema_tau = if crema_base >= self.cremaster_l { 0.24 } else { 0.42 };
        self.dartos_tone = exp_approach(self.dartos_tone, dartos_target, dartos_tau, safe_dt);
        self.cremaster_l = exp_approach(self.cremaster_l, crema_l_target, crema_tau, safe_dt);
        self.cremaster_r = exp_approach(self.cremaster_r, crema_r_target, crema_tau, safe_dt);

        // Labial spread & clitoral hood retraction driven by abduction + engorgement - squeeze.
        let spread_target =
            (0.58 * abd_eff + 0.42 * self.engorgement - 0.28 * sqz - 0.16 * self.levator_ani)
                .clamp(0.0, 1.0);
        let hood_target = (0.72 * self.engorgement + 0.28 * abd_eff).clamp(0.0, 1.0);
        self.labial_spread = exp_approach(self.labial_spread, spread_target, 0.16, safe_dt);
        self.hood_retraction = exp_approach(self.hood_retraction, hood_target, 0.20, safe_dt);

        // 3. Inertial gait / thrust / recoil sway + dynamic Bone Restore strength.
        let gait_hz = 1.65 + 0.85 * intensity;
        self.gait_phase = (self.gait_phase + gait_hz * safe_dt).rem_euclid(1.0);
        let thrust_hz = 1.40 + 1.40 * intensity;
        self.thrust_phase = (self.thrust_phase + thrust_hz * safe_dt).rem_euclid(1.0);

        let action_accel = match inputs.action {
            AnatomyActionId::LocomotionSway => vec3(
                (self.gait_phase * TAU).sin() * 2.4 * intensity,
                (self.gait_phase * TAU * 2.0).sin().abs() * 3.1 * intensity,
                (self.gait_phase * TAU).cos() * 1.1 * intensity,
            ),
            AnatomyActionId::ThrustRecoil => vec3(
                (self.thrust_phase * TAU * 0.5).sin() * 0.7 * intensity,
                (self.thrust_phase * TAU).sin() * 2.2 * intensity,
                (self.thrust_phase * TAU).cos() * 6.8 * intensity,
            ),
            _ => vec3(0.0, (breath_wave - 0.5) * 0.18, 0.0),
        };
        let total_accel = sanitize_vec3(accel + action_accel).clamp_length_max(28.0);
        let jerk = if safe_dt > 1e-6 {
            ((total_accel - self.prev_accel) / safe_dt).clamp_length_max(80.0)
        } else {
            Vec3::ZERO
        };
        self.prev_accel = total_accel;
        let impulse_target = sanitize_vec3(-total_accel * 0.085 - jerk * 0.0025)
            .clamp_length_max(2.5);
        self.sway_impulse = vec3(
            exp_approach(self.sway_impulse.x, impulse_target.x, 0.075, safe_dt),
            exp_approach(self.sway_impulse.y, impulse_target.y, 0.075, safe_dt),
            exp_approach(self.sway_impulse.z, impulse_target.z, 0.075, safe_dt),
        );

        let restore_target = match inputs.action {
            AnatomyActionId::LocomotionSway => {
                (base_restore * 0.72 + 0.18 * self.ischiocavernosus).clamp(0.0, 1.0)
            }
            AnatomyActionId::ThrustRecoil => {
                (base_restore + 0.24 * intensity + 0.18 * self.ischiocavernosus).clamp(0.0, 1.0)
            }
            AnatomyActionId::WarmRelax => {
                (base_restore * 0.65).clamp(0.0, 1.0)
            }
            AnatomyActionId::PelvicFloorPulse => {
                (base_restore + 0.26 * self.bulbospongiosus).clamp(0.0, 1.0)
            }
            _ => (base_restore + 0.16 * self.ischiocavernosus + 0.12 * sqz).clamp(0.0, 1.0),
        };
        self.bone_restore_strength =
            exp_approach(self.bone_restore_strength, restore_target, 0.12, safe_dt).clamp(0.0, 1.0);

        // Compute cardiac-modulated target pressures, then apply lagged vascular filling
        // so `p_spongiosum_kpa` smoothly trails `p_cavernosa_kpa` while preserving exact
        // arterial `pulse_delta_kpa` oscillation (`0.12..0.35 kPa` peak-to-trough).
        let pf_eff = self
            .bulbospongiosus
            .max(0.85 * self.levator_ani)
            .clamp(0.0, 1.0);
        let sqz_hold = (0.06 * sqz * (0.25 + 0.75 * self.engorgement)).clamp(0.0, 0.10);
        let target_p = HydrostaticPressures::from_engorgement(
            (self.engorgement + sqz_hold).clamp(0.0, 1.0),
            pf_eff,
            self.cardiac_phase,
        );
        let cav_mean_target = target_p.p_cavernosa_kpa - target_p.pulse_delta_kpa;
        let spo_mean_target = target_p.p_spongiosum_kpa - 0.65 * target_p.pulse_delta_kpa;
        let cav_tau = if cav_mean_target >= self.p_cav_state_kpa {
            0.35
        } else {
            1.15
        };
        let spo_tau = if spo_mean_target >= self.p_spo_state_kpa {
            0.78
        } else {
            1.50
        };
        self.p_cav_state_kpa = exp_approach(self.p_cav_state_kpa, cav_mean_target, cav_tau, safe_dt);
        self.p_spo_state_kpa = exp_approach(self.p_spo_state_kpa, spo_mean_target, spo_tau, safe_dt);

        let p_cavernosa_kpa = (self.p_cav_state_kpa + target_p.pulse_delta_kpa).clamp(1.2, 16.0);
        let p_spongiosum_kpa =
            (self.p_spo_state_kpa + 0.65 * target_p.pulse_delta_kpa).clamp(1.0, 11.5);
        let tunica_tension = ((p_cavernosa_kpa - 1.2) / 14.8).clamp(0.0, 1.0);
        let fill_norm = ((p_cavernosa_kpa - 1.35) / 12.8).clamp(0.0, 1.0);
        let dorsal_vein_relief = (fill_norm.powf(0.85) * 0.85 + 0.15 * pf_eff).clamp(0.0, 1.0);
        let fullness = (0.62 + 0.38 * fill_norm.powf(0.75) + 0.04 * pf_eff).clamp(0.55, 1.0);
        let pressures = HydrostaticPressures {
            p_cavernosa_kpa,
            p_spongiosum_kpa,
            pulse_delta_kpa: target_p.pulse_delta_kpa,
            tunica_tension,
            dorsal_vein_relief,
            fullness,
        };

        // Reversible vascular blood pooling (strictly <= 0.5 L, blood_lost_l == 0.0).
        self.pooled_blood_l = (0.145 * self.engorgement + 0.035 * tunica_tension)
            .clamp(0.0, MAX_POOLED_BLOOD_L);
        self.blood_lost_l = 0.0;

        AnatomyActionOutputs {
            pressures,
            bulbospongiosus: self.bulbospongiosus,
            ischiocavernosus: self.ischiocavernosus,
            levator_ani: self.levator_ani,
            anal_sphincter: self.anal_sphincter,
            cremaster_l: self.cremaster_l,
            cremaster_r: self.cremaster_r,
            dartos_tone: self.dartos_tone,
            labial_spread: self.labial_spread,
            hood_retraction: self.hood_retraction,
            moisture: self.moisture,
            bone_restore_strength: self.bone_restore_strength,
            inertial_impulse: self.sway_impulse,
            pooled_blood_l: self.pooled_blood_l,
            blood_lost_l: self.blood_lost_l,
        }
    }

    /// Strict class- and mute-checked step enforcing `/rig/biped/anatomy`
    /// isolation with **zero state mutation** on [`RigError::ClassMismatch`] or
    /// [`RigError::BusMuted`].
    pub fn step_checked(
        &mut self,
        bus_class: &RigClass,
        enabled: bool,
        inputs: &AnatomyActionInputs,
        dt_s: f32,
    ) -> Result<AnatomyActionOutputs, RigError> {
        if bus_class != &RigClass::BipedAnatomy {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: bus_class.clone(),
            });
        }
        if !enabled {
            return Err(RigError::BusMuted(ANATOMY_BUS_NAMESPACE.to_string()));
        }
        Ok(self.step(inputs, dt_s))
    }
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
fn clean_default_range(v: f32, default: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v.clamp(lo, hi)
    } else {
        default
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    let l2 = q.length_squared();
    if q.is_finite() && l2.is_finite() && l2 > 1e-12 {
        let n = q.normalize();
        if n.is_finite() { n } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn exp_approach(cur: f32, target: f32, tau_s: f32, dt_s: f32) -> f32 {
    if dt_s <= 0.0 || !cur.is_finite() {
        return if target.is_finite() { target } else { 0.0 };
    }
    let alpha = 1.0 - (-dt_s / tau_s.max(1e-4)).exp();
    cur + (target - cur) * alpha
}
