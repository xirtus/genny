// SPDX-License-Identifier: GPL-3.0-only

//! Shared cleanroom data contracts for Wave 1/2 AAA pelvic anatomy, hydrostatic
//! blood-pressure mechanics, Wiggy/GN_Tools XPBD soft-tissue simulation, and
//! `/rig/biped/anatomy` procedural Instinct action control.

#![forbid(unsafe_code)]

use bevy_math::Vec3;

/// Internal hemodynamic pressures (kPa) across erectile / vascular chambers.
///
/// Even at flaccid rest (`engorgement == 0.0`), venous resting turgor
/// (`p_cavernosa_kpa >= 1.2`, `p_spongiosum_kpa >= 1.0`) keeps cross-sections
/// full and rounded rather than collapsed or "empty of blood".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrostaticPressures {
    /// Twin dorsal corpora cavernosa pressure in kPa (`1.2` rest .. `16.0` Kegel peak).
    pub p_cavernosa_kpa: f32,
    /// Ventral corpus spongiosum & glans pressure in kPa (`1.0` rest .. `11.5` peak).
    pub p_spongiosum_kpa: f32,
    /// Instantaneous arterial microvascular heartbeat pulse offset in kPa (`±0.12..0.35`).
    pub pulse_delta_kpa: f32,
    /// Tunica albuginea normalized hoop tension (`0.0` soft .. `1.0` rigid).
    pub tunica_tension: f32,
    /// Superficial dorsal vein prominence (`0.0..1.0`).
    pub dorsal_vein_relief: f32,
    /// Effective normalized fullness (`0.55` plump rest .. `1.0` peak plateau).
    pub fullness: f32,
}

impl Default for HydrostaticPressures {
    fn default() -> Self {
        Self::from_engorgement(0.0, 0.0, 0.0)
    }
}

impl HydrostaticPressures {
    /// Derives physically consistent cavernosal & spongiosal pressures from
    /// normalized engorgement (`0..1`), pelvic-floor contraction (`0..1`), and
    /// cardiac pulse phase (`0..1`).
    #[must_use]
    pub fn from_engorgement(engorgement: f32, pf_tone: f32, cardiac_phase: f32) -> Self {
        let e = if engorgement.is_finite() {
            engorgement.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pf = if pf_tone.is_finite() {
            pf_tone.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let phase = if cardiac_phase.is_finite() {
            cardiac_phase.rem_euclid(1.0)
        } else {
            0.0
        };
        // Smooth S-curve vascular filling: even mild arousal (0.20) builds
        // noticeable cavernosal turgor while rest stays plump (>= 1.35 kPa).
        let fill = 1.0 - (1.0 - e).powf(1.65);
        // Systolic arterial pulse wave (sharp rise, gentle dicrotic decay).
        let systole = (phase * core::f32::consts::TAU).sin().max(0.0).powf(1.5)
            + 0.25 * ((phase - 0.35).rem_euclid(1.0) * core::f32::consts::TAU)
                .sin()
                .max(0.0);
        let pulse_amp = 0.12 + 0.23 * fill;
        let pulse_delta_kpa = (systole - 0.32) * pulse_amp;
        let pf_spike_cav = pf * (1.2 + 1.4 * fill);
        let pf_spike_spo = pf * (0.6 + 0.8 * fill);

        let p_cavernosa_kpa = (1.35 + 12.8 * fill + pf_spike_cav + pulse_delta_kpa).clamp(1.2, 16.0);
        // Spongiosum stays softer than cavernosa (preserves urethral patency & velvety glans).
        let spo_fill = (fill * 0.92).clamp(0.0, 1.0);
        let p_spongiosum_kpa = (1.10 + 8.6 * spo_fill + pf_spike_spo + 0.65 * pulse_delta_kpa)
            .clamp(1.0, 11.5);
        let tunica_tension = ((p_cavernosa_kpa - 1.2) / 14.8).clamp(0.0, 1.0);
        let dorsal_vein_relief = (fill.powf(0.85) * 0.85 + 0.15 * pf).clamp(0.0, 1.0);
        let fullness = (0.62 + 0.38 * fill.powf(0.75) + 0.04 * pf).clamp(0.55, 1.0);

        Self {
            p_cavernosa_kpa,
            p_spongiosum_kpa,
            pulse_delta_kpa,
            tunica_tension,
            dorsal_vein_relief,
            fullness,
        }
    }

    /// Bending flexural stiffness multiplier `EI(P) / EI_0`.
    #[must_use]
    pub fn bending_stiffness_ratio(&self) -> f32 {
        let norm = ((self.p_cavernosa_kpa - 1.2) / 12.8).max(0.0);
        1.0 + 7.5 * norm.powf(1.5)
    }
}

/// Unified cleanroom configuration for `Wiggy` + `GN_Tools` XPBD soft-tissue
/// physics (`#![forbid(unsafe_code)]`, zero hot-loop heap allocations).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyPhysicsConfig {
    /// XPBD substeps per frame (`1..=8`, default `4`).
    pub substeps: u32,
    /// Constraint solver passes per substep (`2..=16`, default `6`).
    pub solver_passes: u32,
    /// Total particle mass scale in kg (`0.01..=10.0`, default `0.35`).
    pub mass_kg: f32,
    /// Edge stretchiness (`0.0..=1.0`, default `0.08`).
    pub stretchiness: f32,
    /// Local bend compliance (`0.0..=1.0`, default `0.22`).
    pub bendiness: f32,
    /// Rest-relative velocity damping (`0.0..=2.0`, default `0.85`).
    pub damping: f32,
    /// `GN_Tools` Bone Restore target strength (`0.0` free .. `1.0` stiff spring).
    pub bone_restore_strength: f32,
    /// Ideal-gas / hydrostatic open-ended volume preservation pressure (`0.0..=2.0`).
    pub pressure: f32,
    /// `Wiggy Squeeze` outward area-redistribution strength (`0.0..=4.0`).
    pub squeeze_strength: f32,
    /// `Wiggy Return Wave` / `Wave Soft Bodies` surface ripple amplitude (`0.0..=1.0`).
    pub ripple_amp: f32,
    /// Wave decay factor (`0.05..=2.0`, default `0.55`).
    pub wave_decay: f32,
    /// Relaxation time in seconds (`0.05..=5.0`, default `0.85`).
    pub relax_time_s: f32,
    /// Delta-only `Wiggy Corrective Smooth` passes (`0..=8`, default `3`).
    pub smoothing_passes: u32,
    /// Spherical max-distance leash in metres (`0.0` = auto, default `0.045`).
    pub max_distance_m: f32,
    /// Contact restitution bounce damping (`0.0..=1.0`, default `0.25`).
    pub bounce: f32,
    /// Contact friction coefficient (`0.0..=2.0`, default `0.20`).
    pub friction: f32,
    /// Idle bypass velocity threshold in m/s (`<= 1e-4` skips expensive solve).
    pub idle_threshold_mps: f32,
}

impl Default for AnatomyPhysicsConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            solver_passes: 6,
            mass_kg: 0.35,
            stretchiness: 0.08,
            bendiness: 0.22,
            damping: 0.85,
            bone_restore_strength: 0.35,
            pressure: 0.55,
            squeeze_strength: 1.0,
            ripple_amp: 0.35,
            wave_decay: 0.55,
            relax_time_s: 0.85,
            smoothing_passes: 3,
            max_distance_m: 0.045,
            bounce: 0.25,
            friction: 0.20,
            idle_threshold_mps: 1.0e-4,
        }
    }
}

impl AnatomyPhysicsConfig {
    #[must_use]
    pub fn sanitized(self) -> Self {
        let c = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        Self {
            substeps: self.substeps.clamp(1, 8),
            solver_passes: self.solver_passes.clamp(2, 16),
            mass_kg: c(self.mass_kg, 0.35, 0.01, 10.0),
            stretchiness: c(self.stretchiness, 0.08, 0.0, 1.0),
            bendiness: c(self.bendiness, 0.22, 0.0, 1.0),
            damping: c(self.damping, 0.85, 0.0, 2.0),
            bone_restore_strength: c(self.bone_restore_strength, 0.35, 0.0, 1.0),
            pressure: c(self.pressure, 0.55, 0.0, 2.0),
            squeeze_strength: c(self.squeeze_strength, 1.0, 0.0, 4.0),
            ripple_amp: c(self.ripple_amp, 0.35, 0.0, 1.0),
            wave_decay: c(self.wave_decay, 0.55, 0.05, 2.0),
            relax_time_s: c(self.relax_time_s, 0.85, 0.05, 5.0),
            smoothing_passes: self.smoothing_passes.clamp(0, 8),
            max_distance_m: c(self.max_distance_m, 0.045, 0.005, 0.25),
            bounce: c(self.bounce, 0.25, 0.0, 1.0),
            friction: c(self.friction, 0.20, 0.0, 2.0),
            idle_threshold_mps: c(self.idle_threshold_mps, 1.0e-4, 0.0, 0.05),
        }
    }
}

/// High-level procedural anatomy actions routed over `/rig/biped/anatomy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnatomyActionId {
    /// Quiet resting autonomic life (breathing, heartbeat pulse, thermal tone).
    AutonomicRest,
    /// Progressive vascular arousal filling (`P_cav`, `P_spo`, moisture, tenting).
    ArousalRamp,
    /// Phasic pelvic-floor Kegel contraction (bulbospongiosus / levator ani pulse).
    PelvicFloorPulse,
    /// Gait / locomotion inertial sway + thigh-contact cradle compliance.
    LocomotionSway,
    /// Rhythmic thrust / recoil coupling Bone Restore + XPBD wave ripples.
    ThrustRecoil,
    /// Cold thermal reflex (high dartos tone, asymmetric cremaster lift, rugae).
    ColdReflex,
    /// Warm relaxation (low dartos tone, relaxed hang, smooth scrotum).
    WarmRelax,
    /// Thigh abduction / stretch (labial spread + hydrostatic volume hold).
    AbductionStretch,
}

/// Frame inputs for the procedural `/rig/biped/anatomy` Instinct action controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyActionInputs {
    pub action: AnatomyActionId,
    /// Normalized action intensity (`0.0..=1.0`).
    pub intensity: f32,
    /// Target engorgement (`0.0..=1.0`).
    pub engorgement_target: f32,
    /// Heart rate in beats per minute (`45..=190`, default `72`).
    pub heart_rate_bpm: f32,
    /// Respiratory rate in breaths per minute (`8..=40`, default `14`).
    pub breath_rate_bpm: f32,
    /// Ambient / skin temperature in °C (`10..=42`, default `32`).
    pub skin_temp_c: f32,
    /// Pelvic root linear acceleration in m/s² (drives inertial Bone Restore / XPBD).
    pub pelvis_accel_mps2: Vec3,
    /// Thigh abduction angle in radians (`0.0` neutral .. `1.1` wide).
    pub thigh_abduction_rad: f32,
    /// Thigh medial squeeze compression (`0.0..=1.0`).
    pub thigh_squeeze: f32,
    /// Explicit Bone Restore override (`0.0` free physics .. `1.0` stiff pose lock).
    pub bone_restore_strength: f32,
}

impl Default for AnatomyActionInputs {
    fn default() -> Self {
        Self {
            action: AnatomyActionId::AutonomicRest,
            intensity: 0.5,
            engorgement_target: 0.0,
            heart_rate_bpm: 72.0,
            breath_rate_bpm: 14.0,
            skin_temp_c: 32.0,
            pelvis_accel_mps2: Vec3::ZERO,
            thigh_abduction_rad: 0.0,
            thigh_squeeze: 0.0,
            bone_restore_strength: 0.35,
        }
    }
}

/// Named per-muscle & hydrostatic control outputs emitted by the procedural
/// `/rig/biped/anatomy` Instinct action controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyActionOutputs {
    pub pressures: HydrostaticPressures,
    /// Bulbospongiosus activation (`0..1`, drives male pitch pulse & female introital pulse).
    pub bulbospongiosus: f32,
    /// Ischiocavernosus activation (`0..1`, stabilizes erect base & crural flare).
    pub ischiocavernosus: f32,
    /// Levator ani / pubococcygeus activation (`0..1`, drives perineal lift & canal tone).
    pub levator_ani: f32,
    /// External anal sphincter activation (`0..1`, drives anal rosette pucker).
    pub anal_sphincter: f32,
    /// Left/right cremaster lift (`0..1`, naturally asymmetric L/R).
    pub cremaster_l: f32,
    pub cremaster_r: f32,
    /// Dartos tunica contraction (`0..1`, drives scrotal rugae frequency & tightening).
    pub dartos_tone: f32,
    /// Labial spread / aperture opening (`0..1`).
    pub labial_spread: f32,
    /// Clitoral hood / prepuce sliding retraction (`0..1`).
    pub hood_retraction: f32,
    /// Surface moisture (`0..1`, gates mucosal clearcoat — `0` stays velvety dry!).
    pub moisture: f32,
    /// Effective `GN_Tools` Bone Restore strength (`0..1`).
    pub bone_restore_strength: f32,
    /// Inertial impulse vector fed into `Wiggy` XPBD & micro-rig pendulum.
    pub inertial_impulse: Vec3,
    /// Pooled vascular blood volume in litres (`<= 0.5 L`, `blood_lost_l == 0.0`).
    pub pooled_blood_l: f32,
    /// Blood lost in litres (strict physiological invariant: always `0.0`).
    pub blood_lost_l: f32,
}

/// Telemetry emitted per frame for QA gates, benchmarks, and proof HUDs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnatomyTelemetry {
    pub p_cavernosa_kpa: f32,
    pub p_spongiosum_kpa: f32,
    pub cross_section_area_ratio: f32,
    pub wx_hz_ratio: f32,
    pub volume_error_pct: f32,
    pub xpbd_idle_bypassed: bool,
    pub xpbd_max_disp_mm: f32,
    pub bone_restore_strength: f32,
}

/// Quantitative defect gates closing every visual blind spot from `GAP_LEDGER`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FidelityDefectMetrics {
    /// Male shaft base width / mid-shaft width (target `>= 1.18`, kills vacuumed base).
    pub male_base_flare_ratio: f32,
    /// Male scrotal neck width / max sac width (target `>= 0.70`, kills pinched stalk).
    pub male_scrotum_neck_ratio: f32,
    /// Male scrotum bottom center concavity in mm (`<= 0.5 mm`, kills inverted bottom).
    pub male_fundus_inversion_mm: f32,
    /// Percentage of glans pixels clipped to pure white (`<= 0.25%`, kills plastic dots).
    pub male_glans_clipped_white_pct: f32,
    /// Female labia majora teardrop lateral bow in mm (`>= 2.0 mm`, kills straight rails).
    pub female_majora_teardrop_bow_mm: f32,
    /// Female anal ring parity-spoke amplitude in mm (`<= 0.08 mm`, kills spoke anus).
    pub female_anal_spoke_amp_mm: f32,
    /// Worst-case stretch ratio across all stress poses.
    pub worst_min_stretch: f32,
    pub worst_max_stretch: f32,
    /// Male live-driver peak erection parity error in mm (`<= 1.9 mm`).
    pub male_live_parity_err_mm: f32,
}
