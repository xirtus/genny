// SPDX-License-Identifier: GPL-3.0-only

//! Regional pelvic vascular, autonomic, and pelvic-floor physiology plugin.
//!
//! Implements [`foreplay_physiology::plugin::RegionalPlugin`] with smooth,
//! frame-rate-independent first-order dynamics driven by [`PelvisStimulus`]
//! and the whole-body [`PhysiologySnapshot`].
//!
//! ## Safety & conservation properties
//!
//! * Venous pooling is reversible and strictly bounded to
//!   [`MAX_PELVIS_POOLED_BLOOD_L`] (`0.15` L), returning cleanly to `0.0` at
//!   rest with zero permanent blood loss (`Circulation::lost_l == 0.0`).
//! * All outputs pass through finite-checking and clamping matching
//!   `foreplay_physiology::plugin` bounds.
//! * With default resting stimulus (`arousal = 0`, `pelvic_floor_command = 0`,
//!   `thermal_delta_c = 0`), steady-state output is exactly
//!   [`OrganCoupling::default()`] and [`PelvicTissueDrive::default()`].
//!
//! Numerical time constants and gains are model estimates for real-time
//! character simulation, not clinical measurements.

use foreplay_physiology::plugin::{
    MAX_COMPLIANCE_SCALE, MAX_EXTRA_FLOW_L_MIN, MAX_EXTRA_VO2_L_MIN, MAX_POOLED_BLOOD_L,
    MAX_TEMP_DELTA_C, MAX_VENTILATION_DRIVE, MIN_COMPLIANCE_SCALE, OrganCoupling,
    PelvicTissueDrive, PhysiologySnapshot, RegionalPlugin,
};

/// Default upper cap on reversible regional venous pooling, litres.
pub const MAX_PELVIS_POOLED_BLOOD_L: f32 = 0.15;

const REST_SNAP_EPS: f32 = 1.0e-5;

#[inline]
fn sanitize_range(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[inline]
fn approach(current: &mut f32, target: f32, dt: f32, rise_tau_s: f32, fall_tau_s: f32) {
    let tau = if target >= *current {
        rise_tau_s
    } else {
        fall_tau_s
    }
    .max(1.0e-3);
    let alpha = 1.0 - (-dt / tau).exp();
    *current += (target - *current) * alpha;
}

/// External regional input driving [`PelvisPhysiologyPlugin`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PelvisStimulus {
    /// Normalized arousal / vasodilation drive, `0.0..=1.0`.
    pub arousal: f32,
    /// Voluntary pelvic-floor contraction command, `0.0..=1.0`.
    pub pelvic_floor_command: f32,
    /// Local ambient/contact thermal offset relative to baseline, degrees C.
    pub thermal_delta_c: f32,
}

impl PelvisStimulus {
    /// Returns a copy with non-finite values replaced by `0.0` and all fields
    /// clamped to their valid bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            arousal: sanitize_range(self.arousal, 0.0, 1.0, 0.0),
            pelvic_floor_command: sanitize_range(self.pelvic_floor_command, 0.0, 1.0, 0.0),
            thermal_delta_c: sanitize_range(
                self.thermal_delta_c,
                -MAX_TEMP_DELTA_C,
                MAX_TEMP_DELTA_C,
                0.0,
            ),
        }
    }
}

/// Tunable dynamics and physiological ceiling parameters for
/// [`PelvisPhysiologyPlugin`].
///
/// All default constants are conservative model estimates within the bounds
/// enforced by `foreplay_physiology::plugin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvisPhysiologyConfig {
    /// Peak extra arterial flow demand routed into `Bed::Other`, L/min.
    pub max_extra_flow_l_min: f32,
    /// Peak reversible venous blood pooling, litres (`<= 0.15` by default).
    pub max_pooled_blood_l: f32,
    /// Peak extra regional oxygen uptake routed into `Bed::Other`, L/min.
    pub max_extra_vo2_l_min: f32,
    /// Peak sympathetic nerve drive offset contributed at full arousal.
    pub max_sympathetic_delta: f32,
    /// Mild restorative vagal drive offset during detumescence.
    pub max_vagal_delta: f32,
    /// Peak extra respiratory ventilation drive contributed at full arousal.
    pub max_ventilation_drive: f32,
    /// Peak local temperature elevation from peak perfusion, degrees C.
    pub max_perfusion_temp_delta_c: f32,
    /// Maximum reduction in tissue compliance multiplier at full engorgement.
    pub max_compliance_reduction: f32,
    /// Additional compliance reduction from full pelvic-floor tone.
    pub tone_compliance_reduction: f32,
    /// First-order time constants (seconds).
    pub arousal_rise_tau_s: f32,
    pub arousal_fall_tau_s: f32,
    pub perfusion_rise_tau_s: f32,
    pub perfusion_fall_tau_s: f32,
    pub engorgement_rise_tau_s: f32,
    pub engorgement_fall_tau_s: f32,
    pub moisture_rise_tau_s: f32,
    pub moisture_fall_tau_s: f32,
    pub tone_rise_tau_s: f32,
    pub tone_fall_tau_s: f32,
}

impl Default for PelvisPhysiologyConfig {
    fn default() -> Self {
        Self {
            max_extra_flow_l_min: 0.35,
            max_pooled_blood_l: MAX_PELVIS_POOLED_BLOOD_L,
            max_extra_vo2_l_min: 0.06,
            max_sympathetic_delta: 0.18,
            max_vagal_delta: 0.05,
            max_ventilation_drive: 0.40,
            max_perfusion_temp_delta_c: 1.2,
            max_compliance_reduction: 0.35,
            tone_compliance_reduction: 0.10,
            arousal_rise_tau_s: 12.0,
            arousal_fall_tau_s: 28.0,
            perfusion_rise_tau_s: 15.0,
            perfusion_fall_tau_s: 32.0,
            engorgement_rise_tau_s: 22.0,
            engorgement_fall_tau_s: 42.0,
            moisture_rise_tau_s: 25.0,
            moisture_fall_tau_s: 50.0,
            tone_rise_tau_s: 2.0,
            tone_fall_tau_s: 3.5,
        }
    }
}

impl PelvisPhysiologyConfig {
    /// Returns a sanitized copy with every bound constrained safely inside the
    /// `foreplay_physiology::plugin` contract.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            max_extra_flow_l_min: sanitize_range(
                self.max_extra_flow_l_min,
                0.0,
                MAX_EXTRA_FLOW_L_MIN,
                0.35,
            ),
            max_pooled_blood_l: sanitize_range(
                self.max_pooled_blood_l,
                0.0,
                MAX_POOLED_BLOOD_L.min(MAX_PELVIS_POOLED_BLOOD_L),
                MAX_PELVIS_POOLED_BLOOD_L,
            ),
            max_extra_vo2_l_min: sanitize_range(
                self.max_extra_vo2_l_min,
                0.0,
                MAX_EXTRA_VO2_L_MIN,
                0.06,
            ),
            max_sympathetic_delta: sanitize_range(self.max_sympathetic_delta, 0.0, 1.0, 0.18),
            max_vagal_delta: sanitize_range(self.max_vagal_delta, 0.0, 1.0, 0.05),
            max_ventilation_drive: sanitize_range(
                self.max_ventilation_drive,
                0.0,
                MAX_VENTILATION_DRIVE,
                0.40,
            ),
            max_perfusion_temp_delta_c: sanitize_range(
                self.max_perfusion_temp_delta_c,
                0.0,
                MAX_TEMP_DELTA_C,
                1.2,
            ),
            max_compliance_reduction: sanitize_range(self.max_compliance_reduction, 0.0, 0.85, 0.35),
            tone_compliance_reduction: sanitize_range(
                self.tone_compliance_reduction,
                0.0,
                0.50,
                0.10,
            ),
            arousal_rise_tau_s: sanitize_range(self.arousal_rise_tau_s, 0.1, 600.0, 12.0),
            arousal_fall_tau_s: sanitize_range(self.arousal_fall_tau_s, 0.1, 600.0, 28.0),
            perfusion_rise_tau_s: sanitize_range(self.perfusion_rise_tau_s, 0.1, 600.0, 15.0),
            perfusion_fall_tau_s: sanitize_range(self.perfusion_fall_tau_s, 0.1, 600.0, 32.0),
            engorgement_rise_tau_s: sanitize_range(self.engorgement_rise_tau_s, 0.1, 600.0, 22.0),
            engorgement_fall_tau_s: sanitize_range(self.engorgement_fall_tau_s, 0.1, 600.0, 42.0),
            moisture_rise_tau_s: sanitize_range(self.moisture_rise_tau_s, 0.1, 600.0, 25.0),
            moisture_fall_tau_s: sanitize_range(self.moisture_fall_tau_s, 0.1, 600.0, 50.0),
            tone_rise_tau_s: sanitize_range(self.tone_rise_tau_s, 0.05, 60.0, 2.0),
            tone_fall_tau_s: sanitize_range(self.tone_fall_tau_s, 0.05, 60.0, 3.5),
        }
    }
}

/// Regional pelvic physiology plugin coupled into
/// [`foreplay_physiology::Physiology::advance_with_plugins`].
#[derive(Clone, Debug)]
pub struct PelvisPhysiologyPlugin {
    config: PelvisPhysiologyConfig,
    stimulus: PelvisStimulus,
    arousal_state: f32,
    perfusion: f32,
    engorgement: f32,
    moisture: f32,
    pelvic_floor_tone: f32,
    thermal_offset_c: f32,
    last_drive: PelvicTissueDrive,
}

impl Default for PelvisPhysiologyPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl PelvisPhysiologyPlugin {
    /// Creates a new resting plugin with default configuration and stimulus.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(PelvisPhysiologyConfig::default())
    }

    /// Creates a new resting plugin with a sanitized custom configuration.
    #[must_use]
    pub fn with_config(config: PelvisPhysiologyConfig) -> Self {
        Self {
            config: config.sanitized(),
            stimulus: PelvisStimulus::default(),
            arousal_state: 0.0,
            perfusion: 0.0,
            engorgement: 0.0,
            moisture: 0.0,
            pelvic_floor_tone: 0.0,
            thermal_offset_c: 0.0,
            last_drive: PelvicTissueDrive::default(),
        }
    }

    /// Updates the external pelvic stimulus (sanitized immediately).
    pub fn set_stimulus(&mut self, stimulus: PelvisStimulus) {
        self.stimulus = stimulus.sanitized();
    }

    /// Returns the currently latched sanitized stimulus.
    #[must_use]
    pub fn stimulus(&self) -> PelvisStimulus {
        self.stimulus
    }

    /// Returns the plugin configuration.
    #[must_use]
    pub fn config(&self) -> PelvisPhysiologyConfig {
        self.config
    }

    /// Current smoothed arousal state, `0.0..=1.0`.
    #[must_use]
    pub fn arousal(&self) -> f32 {
        self.arousal_state
    }

    /// Current smoothed tissue perfusion, `0.0..=1.0`.
    #[must_use]
    pub fn perfusion(&self) -> f32 {
        self.perfusion
    }

    /// Current smoothed vascular engorgement, `0.0..=1.0`.
    #[must_use]
    pub fn engorgement(&self) -> f32 {
        self.engorgement
    }

    /// Current smoothed surface moisture, `0.0..=1.0`.
    #[must_use]
    pub fn moisture(&self) -> f32 {
        self.moisture
    }

    /// Current smoothed pelvic-floor muscle tone, `0.0..=1.0`.
    #[must_use]
    pub fn pelvic_floor_tone(&self) -> f32 {
        self.pelvic_floor_tone
    }

    /// Resets stimulus and all dynamic states cleanly to neutral baseline.
    pub fn reset(&mut self) {
        self.stimulus = PelvisStimulus::default();
        self.arousal_state = 0.0;
        self.perfusion = 0.0;
        self.engorgement = 0.0;
        self.moisture = 0.0;
        self.pelvic_floor_tone = 0.0;
        self.thermal_offset_c = 0.0;
        self.last_drive = PelvicTissueDrive::default();
    }

    fn compute_drive(&self) -> PelvicTissueDrive {
        let compliance_raw = 1.0
            - self.config.max_compliance_reduction * self.engorgement
            - self.config.tone_compliance_reduction * self.pelvic_floor_tone;
        let temp_delta_c =
            self.config.max_perfusion_temp_delta_c * self.perfusion + self.thermal_offset_c;
        let color_shift = (0.60 * self.perfusion + 0.40 * self.engorgement).clamp(0.0, 1.0);
        PelvicTissueDrive {
            perfusion: self.perfusion,
            engorgement: self.engorgement,
            compliance_scale: sanitize_range(
                compliance_raw,
                MIN_COMPLIANCE_SCALE,
                MAX_COMPLIANCE_SCALE,
                1.0,
            ),
            moisture: self.moisture,
            temp_delta_c: sanitize_range(temp_delta_c, -MAX_TEMP_DELTA_C, MAX_TEMP_DELTA_C, 0.0),
            color_shift,
            pelvic_floor_tone: self.pelvic_floor_tone,
        }
        .sanitized()
    }

    fn compute_coupling(&self) -> OrganCoupling {
        let extra_flow_l_min = self.config.max_extra_flow_l_min * self.perfusion;
        let pooled_blood_l = self.config.max_pooled_blood_l * self.engorgement;
        let extra_vo2_l_min =
            self.config.max_extra_vo2_l_min * (0.65 * self.perfusion + 0.35 * self.pelvic_floor_tone);
        let sympathetic_delta =
            self.config.max_sympathetic_delta * (0.85 * self.arousal_state + 0.15 * self.pelvic_floor_tone);
        // Mild restorative parasympathetic rebound when engorgement persists as arousal drops.
        let vagal_delta =
            self.config.max_vagal_delta * self.engorgement * (1.0 - self.arousal_state);
        let ventilation_drive = self.config.max_ventilation_drive
            * (0.80 * self.arousal_state + 0.20 * self.pelvic_floor_tone);
        let pelvic_floor_effort = self.pelvic_floor_tone;

        OrganCoupling {
            extra_flow_l_min,
            pooled_blood_l,
            extra_vo2_l_min,
            sympathetic_delta,
            vagal_delta,
            ventilation_drive,
            pelvic_floor_effort,
        }
        .sanitized()
    }
}

impl RegionalPlugin for PelvisPhysiologyPlugin {
    fn id(&self) -> &'static str {
        "genny.pelvis"
    }

    fn step(&mut self, dt: f32, snap: &PhysiologySnapshot) -> OrganCoupling {
        if !dt.is_finite() || dt <= 0.0 {
            return self.compute_coupling();
        }

        let stim = self.stimulus.sanitized();
        let map = sanitize_range(snap.map_mmhg, 0.0, 250.0, 92.0);
        let blood_l = sanitize_range(snap.blood_volume_l, 0.0, 12.0, 5.0);
        let vagal = sanitize_range(snap.vagal, 0.0, 1.0, 0.75);
        let sympathetic = sanitize_range(snap.sympathetic, 0.0, 1.0, 0.25);
        let core_c = sanitize_range(snap.core_c, 28.0, 43.0, 36.9);
        let trunk_effort = sanitize_range(snap.trunk_effort, 0.0, 1.0, 0.0);
        let hip_effort = sanitize_range(snap.hip_effort, 0.0, 1.0, 0.0);
        let fear = sanitize_range(snap.fear, 0.0, 1.0, 0.0);

        // First-order arousal state, modestly blunted by acute fear.
        let arousal_target = (stim.arousal * (1.0 - 0.35 * fear)).clamp(0.0, 1.0);
        approach(
            &mut self.arousal_state,
            arousal_target,
            dt,
            self.config.arousal_rise_tau_s,
            self.config.arousal_fall_tau_s,
        );

        // Perfusion responds to arousal, arterial driving pressure, autonomic
        // balance, and mild local/core warmth.
        let pressure_gate = ((map - 40.0) / 52.0).clamp(0.0, 1.15);
        let autonomic_mod = (0.78 + 0.22 * vagal - 0.12 * (sympathetic - 0.4).max(0.0)).clamp(0.4, 1.0);
        let thermal_mod = (1.0 + 0.04 * (core_c - 36.9) + 0.02 * stim.thermal_delta_c).clamp(0.85, 1.15);
        let perfusion_target =
            (self.arousal_state * pressure_gate * autonomic_mod * thermal_mod).clamp(0.0, 1.0);
        approach(
            &mut self.perfusion,
            perfusion_target,
            dt,
            self.config.perfusion_rise_tau_s,
            self.config.perfusion_fall_tau_s,
        );

        // Vascular engorgement lags perfusion and requires adequate central volume
        // and arterial pressure.
        let volume_gate = ((blood_l - 2.0) / 2.5).clamp(0.0, 1.0);
        let engorgement_target =
            (self.perfusion * pressure_gate.min(1.0) * volume_gate).clamp(0.0, 1.0);
        approach(
            &mut self.engorgement,
            engorgement_target,
            dt,
            self.config.engorgement_rise_tau_s,
            self.config.engorgement_fall_tau_s,
        );

        // Moisture tracks engorgement smoothly.
        approach(
            &mut self.moisture,
            self.engorgement,
            dt,
            self.config.moisture_rise_tau_s,
            self.config.moisture_fall_tau_s,
        );

        // Pelvic-floor tone follows voluntary command plus mild co-activation
        // from trunk/hip exertion and reflexive arousal tone.
        let tone_target = (stim.pelvic_floor_command
            + 0.15 * trunk_effort
            + 0.10 * hip_effort
            + 0.12 * self.engorgement)
            .clamp(0.0, 1.0);
        approach(
            &mut self.pelvic_floor_tone,
            tone_target,
            dt,
            self.config.tone_rise_tau_s,
            self.config.tone_fall_tau_s,
        );

        // Local thermal offset follows stimulus smoothly.
        approach(
            &mut self.thermal_offset_c,
            stim.thermal_delta_c,
            dt,
            10.0,
            20.0,
        );

        // Snap vanishing exponential tails cleanly to exact neutral zero so
        // venous pooling returns to 0.0 L with zero residual drift.
        if arousal_target == 0.0 && self.arousal_state < REST_SNAP_EPS {
            self.arousal_state = 0.0;
        }
        if perfusion_target == 0.0 && self.perfusion < REST_SNAP_EPS {
            self.perfusion = 0.0;
        }
        if engorgement_target == 0.0 && self.engorgement < REST_SNAP_EPS {
            self.engorgement = 0.0;
        }
        if self.engorgement == 0.0 && self.moisture < REST_SNAP_EPS {
            self.moisture = 0.0;
        }
        if tone_target == 0.0 && self.pelvic_floor_tone < REST_SNAP_EPS {
            self.pelvic_floor_tone = 0.0;
        }
        if stim.thermal_delta_c == 0.0 && self.thermal_offset_c.abs() < REST_SNAP_EPS {
            self.thermal_offset_c = 0.0;
        }

        self.last_drive = self.compute_drive();
        self.compute_coupling()
    }

    fn tissue_drive(&self) -> Option<PelvicTissueDrive> {
        Some(self.last_drive)
    }
}
