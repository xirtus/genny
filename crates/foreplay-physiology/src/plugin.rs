// SPDX-License-Identifier: GPL-3.0-only

//! Extension contract for external regional physiology and anatomy plugins.
//!
//! This module defines a small, mesh-free, zero-overhead boundary so external
//! GPL-3.0-only regional plugins (for example a pelvis anatomy plugin in a
//! separate crate such as `genny-pelvis`) can couple into [`crate::Physiology`]
//! without editing core organ loops or drifting the published reference tests.
//!
//! Nothing here owns geometry, materials, or poses. Downstream consumers
//! (`genny-tissue`, `foreplay-people::Jiggle`, `foreplay-skin`) read the
//! normalized [`PelvicTissueDrive`] bundle returned alongside each step.

use crate::subject::Subject;

/// Maximum additional regional blood flow demand accepted per step, L/min.
pub const MAX_EXTRA_FLOW_L_MIN: f32 = 2.0;
/// Maximum transient sequestered blood volume accepted per step, litres.
pub const MAX_POOLED_BLOOD_L: f32 = 0.5;
/// Maximum additional regional oxygen consumption accepted per step, L/min.
pub const MAX_EXTRA_VO2_L_MIN: f32 = 2.0;
/// Maximum extra alveolar ventilation drive accepted per step.
pub const MAX_VENTILATION_DRIVE: f32 = 2.0;
/// Minimum positive compliance multiplier allowed in [`PelvicTissueDrive`].
pub const MIN_COMPLIANCE_SCALE: f32 = 0.05;
/// Maximum positive compliance multiplier allowed in [`PelvicTissueDrive`].
pub const MAX_COMPLIANCE_SCALE: f32 = 20.0;
/// Maximum absolute temperature offset allowed in [`PelvicTissueDrive`], C.
pub const MAX_TEMP_DELTA_C: f32 = 10.0;

#[inline]
pub(crate) fn sanitize_range(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Read-only whole-body state passed to each [`RegionalPlugin`] every substep.
///
/// Notes on derived fields:
/// * `blood_volume_l` is the effective central blood volume currently inside
///   the closed loop (after any currently active [`OrganCoupling::pooled_blood_l`]
///   sequestration).
/// * `vagal` is the reciprocal parasympathetic estimate derived from
///   `1.0 - sympathetic`, clamped to `0.0..=1.0`.
/// * `hip_effort` and `hip_capacity` read [`crate::Group::Knee`], because
///   `foreplay-physiology` maps hip/pelvic-girdle muscles (`glutes`,
///   `hip_flexors`, `adductors`) to that endurance joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiologySnapshot {
    pub who: Subject,
    pub map_mmhg: f32,
    pub cvp_mmhg: f32,
    pub heart_bpm: f32,
    pub cardiac_output_l_min: f32,
    pub blood_volume_l: f32,
    pub sympathetic: f32,
    pub vagal: f32,
    pub core_c: f32,
    pub sao2: f32,
    pub paco2_mmhg: f32,
    pub lactate_mmol: f32,
    pub ph: f32,
    pub trunk_effort: f32,
    pub trunk_capacity: f32,
    pub hip_effort: f32,
    pub hip_capacity: f32,
    pub upright: f32,
    pub fear: f32,
}

/// Regional plugin return struct feeding back into the closed circulation,
/// autonomic loop, gas exchange, breathing, and pelvic/trunk effort.
///
/// All fields are sanitized before entering [`crate::Physiology`]: non-finite
/// values become `0.0`, and finite values are clamped to their documented safe
/// bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrganCoupling {
    /// Additional regional blood flow demand routed to [`crate::Bed::Other`],
    /// L/min. Clamped to `0.0..=MAX_EXTRA_FLOW_L_MIN`.
    pub extra_flow_l_min: f32,
    /// Transient blood volume sequestered in a regional vascular/venous plexus,
    /// litres. Clamped to `0.0..=MAX_POOLED_BLOOD_L` (`0.5` L). Central venous
    /// volume drops honestly while pooled and returns cleanly upon detumescence.
    pub pooled_blood_l: f32,
    /// Additional systemic oxygen consumption routed to [`crate::Bed::Other`],
    /// L/min. Clamped to `0.0..=MAX_EXTRA_VO2_L_MIN`.
    pub extra_vo2_l_min: f32,
    /// Sympathetic nerve drive adjustment, clamped to `-1.0..=1.0`.
    pub sympathetic_delta: f32,
    /// Parasympathetic (vagal) drive adjustment, clamped to `-1.0..=1.0`.
    pub vagal_delta: f32,
    /// Extra respiratory ventilation drive, clamped to `0.0..=MAX_VENTILATION_DRIVE`.
    pub ventilation_drive: f32,
    /// Additional pelvic-floor / trunk muscle effort, clamped to `0.0..=1.0`.
    pub pelvic_floor_effort: f32,
}

impl OrganCoupling {
    /// Returns a copy with all non-finite values replaced by `0.0` and all
    /// fields clamped to their safe operating bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            extra_flow_l_min: sanitize_range(self.extra_flow_l_min, 0.0, MAX_EXTRA_FLOW_L_MIN, 0.0),
            pooled_blood_l: sanitize_range(self.pooled_blood_l, 0.0, MAX_POOLED_BLOOD_L, 0.0),
            extra_vo2_l_min: sanitize_range(self.extra_vo2_l_min, 0.0, MAX_EXTRA_VO2_L_MIN, 0.0),
            sympathetic_delta: sanitize_range(self.sympathetic_delta, -1.0, 1.0, 0.0),
            vagal_delta: sanitize_range(self.vagal_delta, -1.0, 1.0, 0.0),
            ventilation_drive: sanitize_range(
                self.ventilation_drive,
                0.0,
                MAX_VENTILATION_DRIVE,
                0.0,
            ),
            pelvic_floor_effort: sanitize_range(self.pelvic_floor_effort, 0.0, 1.0, 0.0),
        }
    }

    /// Combines another plugin's coupling into `self`, sanitizing both the
    /// incoming value and the combined total.
    #[must_use]
    pub fn combine(self, other: Self) -> Self {
        let a = self.sanitized();
        let b = other.sanitized();
        Self {
            extra_flow_l_min: a.extra_flow_l_min + b.extra_flow_l_min,
            pooled_blood_l: a.pooled_blood_l + b.pooled_blood_l,
            extra_vo2_l_min: a.extra_vo2_l_min + b.extra_vo2_l_min,
            sympathetic_delta: a.sympathetic_delta + b.sympathetic_delta,
            vagal_delta: a.vagal_delta + b.vagal_delta,
            ventilation_drive: a.ventilation_drive + b.ventilation_drive,
            pelvic_floor_effort: a.pelvic_floor_effort.max(b.pelvic_floor_effort),
        }
        .sanitized()
    }
}

/// Typed, mesh-free output bundle consumed by soft-tissue solvers and skin
/// shaders (`genny-tissue`, `foreplay-people::Jiggle`, `foreplay-skin`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicTissueDrive {
    /// Regional tissue perfusion, `0.0..=1.0`.
    pub perfusion: f32,
    /// Regional vascular/tissue engorgement, `0.0..=1.0`.
    pub engorgement: f32,
    /// Soft-tissue compliance multiplier (`> 0.0`; `1.0` neutral baseline).
    pub compliance_scale: f32,
    /// Surface moisture drive, `0.0..=1.0`.
    pub moisture: f32,
    /// Temperature delta relative to regional baseline, degrees C.
    pub temp_delta_c: f32,
    /// Perfusion/vasodilation-driven color shift, `0.0..=1.0`.
    pub color_shift: f32,
    /// Pelvic-floor muscle tone, `0.0..=1.0`.
    pub pelvic_floor_tone: f32,
}

impl Default for PelvicTissueDrive {
    fn default() -> Self {
        Self {
            perfusion: 0.0,
            engorgement: 0.0,
            compliance_scale: 1.0,
            moisture: 0.0,
            temp_delta_c: 0.0,
            color_shift: 0.0,
            pelvic_floor_tone: 0.0,
        }
    }
}

impl PelvicTissueDrive {
    /// Returns a copy with all fields finite and clamped to safe bounds
    /// (`compliance_scale` strictly `> 0.0`, defaulting to `1.0` if non-finite).
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            perfusion: sanitize_range(self.perfusion, 0.0, 1.0, 0.0),
            engorgement: sanitize_range(self.engorgement, 0.0, 1.0, 0.0),
            compliance_scale: sanitize_range(
                self.compliance_scale,
                MIN_COMPLIANCE_SCALE,
                MAX_COMPLIANCE_SCALE,
                1.0,
            ),
            moisture: sanitize_range(self.moisture, 0.0, 1.0, 0.0),
            temp_delta_c: sanitize_range(
                self.temp_delta_c,
                -MAX_TEMP_DELTA_C,
                MAX_TEMP_DELTA_C,
                0.0,
            ),
            color_shift: sanitize_range(self.color_shift, 0.0, 1.0, 0.0),
            pelvic_floor_tone: sanitize_range(self.pelvic_floor_tone, 0.0, 1.0, 0.0),
        }
    }
}

/// Trait implemented by external regional physiology plugins coupled into
/// [`crate::Physiology::advance_with_plugins`].
pub trait RegionalPlugin {
    /// Stable identifier for this plugin (for example `"genny.pelvis"`).
    fn id(&self) -> &'static str;

    /// Advance the plugin by `dt` seconds given a read-only body snapshot,
    /// returning its hemodynamic, autonomic, respiratory, and muscle coupling.
    fn step(&mut self, dt: f32, snap: &PhysiologySnapshot) -> OrganCoupling;

    /// Optional tissue drive bundle for downstream soft-tissue and skin
    /// consumers. Returns `None` by default.
    fn tissue_drive(&self) -> Option<PelvicTissueDrive> {
        None
    }
}
