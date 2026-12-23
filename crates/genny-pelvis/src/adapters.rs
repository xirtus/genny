// SPDX-License-Identifier: GPL-3.0-only

//! Pure-math adapters mapping [`PelvicTissueDrive`] to downstream skin shader
//! and soft-tissue mechanics consumers (`foreplay-skin`,
//! `foreplay-people::Jiggle`, `genny-tissue::GennyCharacter`).

use foreplay_physiology::plugin::PelvicTissueDrive;

/// Surface look deltas ready for `foreplay-skin` shader uniforms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinSurfaceAdapter {
    /// Normalized flush / vasodilation tint shift, `0.0..=1.0`.
    pub flush_delta: f32,
    /// Normalized surface moisture sheen, `0.0..=1.0`.
    pub moisture: f32,
    /// Local skin temperature delta relative to baseline, degrees C.
    pub temp_delta_c: f32,
}

/// Mechanical multipliers ready for `foreplay-people::Jiggle` or
/// `genny-tissue::GennyCharacter`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueMechanicsAdapter {
    /// Stiffness/firmness multiplier (`1.0` neutral baseline, rises with
    /// engorgement and pelvic-floor tone).
    pub firmness_mul: f32,
    /// Viscous damping multiplier (`1.0` neutral baseline, rises smoothly with
    /// engorgement and tone).
    pub damping_mul: f32,
    /// Sanitized compliance multiplier (`> 0.0`, `1.0` neutral baseline).
    pub compliance_scale: f32,
}

impl Default for TissueMechanicsAdapter {
    fn default() -> Self {
        Self {
            firmness_mul: 1.0,
            damping_mul: 1.0,
            compliance_scale: 1.0,
        }
    }
}

/// Maps a [`PelvicTissueDrive`] to [`SkinSurfaceAdapter`] shader parameters.
#[must_use]
pub fn to_skin_surface(drive: &PelvicTissueDrive) -> SkinSurfaceAdapter {
    let d = drive.sanitized();
    let flush_delta = (0.65 * d.color_shift + 0.35 * d.perfusion).clamp(0.0, 1.0);
    SkinSurfaceAdapter {
        flush_delta,
        moisture: d.moisture,
        temp_delta_c: d.temp_delta_c,
    }
}

/// Tuple form returning `(flush_delta, moisture, temp_delta_c)`.
#[must_use]
pub fn skin_surface_tuple(drive: &PelvicTissueDrive) -> (f32, f32, f32) {
    let s = to_skin_surface(drive);
    (s.flush_delta, s.moisture, s.temp_delta_c)
}

/// Maps a [`PelvicTissueDrive`] to [`TissueMechanicsAdapter`] soft-tissue
/// solver multipliers.
#[must_use]
pub fn to_tissue_mechanics(drive: &PelvicTissueDrive) -> TissueMechanicsAdapter {
    let d = drive.sanitized();
    let compliance_scale = d.compliance_scale;
    let firmness_mul =
        ((1.0 / compliance_scale).clamp(0.25, 4.0) * (1.0 + 0.35 * d.pelvic_floor_tone))
            .clamp(0.25, 5.4);
    let damping_mul = (1.0 + 0.45 * d.engorgement + 0.20 * d.pelvic_floor_tone).clamp(0.5, 2.5);
    TissueMechanicsAdapter {
        firmness_mul,
        damping_mul,
        compliance_scale,
    }
}

/// Tuple form returning `(firmness_mul, damping_mul, compliance_scale)`.
#[must_use]
pub fn tissue_mechanics_tuple(drive: &PelvicTissueDrive) -> (f32, f32, f32) {
    let m = to_tissue_mechanics(drive);
    (m.firmness_mul, m.damping_mul, m.compliance_scale)
}

/// Pure helper returning a copy of `foreplay_people::JiggleControls` modulated
/// by [`PelvicTissueDrive`] firmness.
#[cfg(feature = "people")]
#[must_use]
pub fn apply_to_jiggle_controls(
    base: foreplay_people::JiggleControls,
    drive: &PelvicTissueDrive,
) -> foreplay_people::JiggleControls {
    let m = to_tissue_mechanics(drive);
    foreplay_people::JiggleControls {
        firmness: (base.firmness * m.firmness_mul).max(0.05),
        ..base
    }
}
