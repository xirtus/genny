// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Subsurface-scattering **parameter contract** for transferred skin.
//!
//! This module deliberately contains **no new scattering solver**.  The live
//! screen-space solver already lives in `crate::subsurface_taa`
//! (`SubsurfaceScattering`, `SssProfile`, `SssProfilePreset::Skin`,
//! `SubsurfaceScatteringConfig`), consumes a per-material `sss_strength`
//! (`0..=1`) plus a `sss_profile_index` through the unified pipeline's
//! G-buffer, and applies an 11-tap separable RGB Gaussian diffusion kernel.
//! This file only specifies which numbers the skin-transfer feature should
//! feed into that existing solver and which units it uses.
//!
//! Unit conventions matched to the existing code:
//!
//! * `sigma_rgb_mm` — per-channel Gaussian standard deviations in
//!   **millimetres**, exactly the argument of
//!   `SssProfile::from_variances(sigma_rgb_mm, max_radius_mm)`.
//! * `max_radius_mm` — normalised kernel extent in millimetres (the 11 tap
//!   offsets are `[-1, -0.75, -0.5, -0.3, -0.15, 0, 0.15, 0.3, 0.5, 0.75, 1]`
//!   multiplied by this value).
//! * `scatter_width_mm` — `SubsurfaceScatteringConfig::scatter_width_mm`
//!   (the config documents a `6.0..=18.0` useful range; its default is 12).
//! * `depth_falloff_per_m` — `SubsurfaceScatteringConfig::depth_falloff`
//!   (already expressed in `m^-1`; default 18.0).
//! * `sss_strength` — the per-material value in the unified G-buffer
//!   (`UnifiedMaterial::sss_strength` / `extras.x`, `0..=1`).
//! * `profile_index` — index into `UnifiedPipelineConfig::sss_profiles`
//!   (`UnifiedMaterial::sss_profile_index`).
//!
//! The screen-space Gaussian kernel is an artist-facing approximation.  The
//! numbers below (including the "skin preset" defaults) are **not** medical
//! measurements and this module makes no accuracy claim.  Any future
//! ray-tracing SSS must be wired as a separate extension to the path-tracer
//! material record (`GpuPathTriangle::material_params` is
//! `[roughness, metallic, ior, pad]` and must not be silently repurposed);
//! [`SkinSssSpec::channel_attenuation`] is a convenience reference for such a
//! path, not a second live solver.

use super::types::Vec3m;

/// Number of taps in the existing separable SSS kernel
/// (`crate::subsurface_taa::SSS_KERNEL_TAPS`).
pub const SKIN_SSS_TAP_COUNT: usize = 11;

/// Normalised tap offsets used by `SssProfile::from_variances`.
pub const SKIN_SSS_TAP_OFFSETS: [f32; SKIN_SSS_TAP_COUNT] = [
    -1.0, -0.75, -0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5, 0.75, 1.0,
];

/// Per-channel Gaussian widths of the built-in `SssProfilePreset::Skin`
/// kernel, millimetres (wide red, medium green, tight blue).
pub const SKIN_SSS_SIGMA_RGB_MM: [f32; 3] = [2.4, 0.95, 0.42];

/// Built-in skin preset maximum kernel radius, millimetres.
pub const SKIN_SSS_MAX_RADIUS_MM: f32 = 6.0;

/// Default `SubsurfaceScatteringConfig::scatter_width_mm`.
pub const SKIN_SSS_SCATTER_WIDTH_MM: f32 = 12.0;

/// Default `SubsurfaceScatteringConfig::depth_falloff` in `m^-1`.
pub const SKIN_SSS_DEPTH_FALLOFF_PER_M: f32 = 18.0;

/// Skin SSS parameter contract (aligned with the existing `foreplay-render`
/// PBR/screen-space conventions; see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinSssSpec {
    /// Per-channel Gaussian kernel widths in millimetres
    /// (`SssProfile::from_variances` argument; values below 0.05 mm are
    /// clamped to 0.05 by that function).
    pub sigma_rgb_mm: [f32; 3],
    /// Kernel extent in millimetres (`>= 0.5`; the existing code clamps to
    /// 0.5 mm minimum).
    pub max_radius_mm: f32,
    /// Screen-space scatter width in millimetres
    /// (`SubsurfaceScatteringConfig::scatter_width_mm`; useful 6..=18 mm).
    pub scatter_width_mm: f32,
    /// Depth-discontinuity rejection steepness in `m^-1`
    /// (`SubsurfaceScatteringConfig::depth_falloff`; 18.0 at default).
    pub depth_falloff_per_m: f32,
    /// Per-material screen-space SSS strength in `[0,1]`.
    pub sss_strength: f32,
    /// Index into `UnifiedPipelineConfig::sss_profiles`.
    pub profile_index: u32,
    /// Artist-facing mean slab thickness for optional thin-slab transmission
    /// estimates, millimetres.  Not a measured anatomical quantity.
    pub thickness_mm: f32,
    /// Optional diffuse wrap fraction in `[0,1]` for future direct-light
    /// skin shading (kept as data; not consumed by the current solver).
    pub wrap: f32,
}

impl Default for SkinSssSpec {
    fn default() -> Self {
        Self {
            sigma_rgb_mm: SKIN_SSS_SIGMA_RGB_MM,
            max_radius_mm: SKIN_SSS_MAX_RADIUS_MM,
            scatter_width_mm: SKIN_SSS_SCATTER_WIDTH_MM,
            depth_falloff_per_m: SKIN_SSS_DEPTH_FALLOFF_PER_M,
            sss_strength: 0.65,
            profile_index: 0,
            thickness_mm: 1.4,
            wrap: 0.35,
        }
    }
}

impl SkinSssSpec {
    /// Clamp every field into the ranges accepted by the existing
    /// `SssProfile` / `SubsurfaceScatteringConfig` constructors.
    ///
    /// Non-finite inputs are replaced by the skin-preset defaults so a bad
    /// material cannot poison the shared screen-space solver.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        let defaults = Self::default();
        for ch in 0..3 {
            if !self.sigma_rgb_mm[ch].is_finite() {
                self.sigma_rgb_mm[ch] = defaults.sigma_rgb_mm[ch];
            }
            self.sigma_rgb_mm[ch] = self.sigma_rgb_mm[ch].clamp(0.05, 10.0);
        }
        if !self.max_radius_mm.is_finite() {
            self.max_radius_mm = defaults.max_radius_mm;
        }
        self.max_radius_mm = self.max_radius_mm.clamp(0.5, 50.0);
        if !self.scatter_width_mm.is_finite() {
            self.scatter_width_mm = defaults.scatter_width_mm;
        }
        self.scatter_width_mm = self.scatter_width_mm.clamp(6.0, 18.0);
        if !self.depth_falloff_per_m.is_finite() {
            self.depth_falloff_per_m = defaults.depth_falloff_per_m;
        }
        self.depth_falloff_per_m = self.depth_falloff_per_m.clamp(0.0, 128.0);
        if !self.sss_strength.is_finite() {
            self.sss_strength = 0.0;
        }
        self.sss_strength = self.sss_strength.clamp(0.0, 1.0);
        if !self.thickness_mm.is_finite() {
            self.thickness_mm = defaults.thickness_mm;
        }
        self.thickness_mm = self.thickness_mm.clamp(0.1, 20.0);
        if !self.wrap.is_finite() {
            self.wrap = defaults.wrap;
        }
        self.wrap = self.wrap.clamp(0.0, 1.0);
        self
    }

    /// Return a validation error message for an out-of-contract field, if any.
    pub fn validate(&self) -> Result<(), String> {
        let finite = self.sigma_rgb_mm.iter().all(|v| v.is_finite())
            && self.max_radius_mm.is_finite()
            && self.scatter_width_mm.is_finite()
            && self.depth_falloff_per_m.is_finite()
            && self.sss_strength.is_finite()
            && self.thickness_mm.is_finite()
            && self.wrap.is_finite();
        if !finite {
            return Err("SkinSssSpec contains a non-finite value".to_owned());
        }
        if self.sigma_rgb_mm.iter().any(|v| !(0.05..=10.0).contains(v)) {
            return Err("sigma_rgb_mm must be in [0.05, 10.0] mm".to_owned());
        }
        if !(0.5..=50.0).contains(&self.max_radius_mm) {
            return Err("max_radius_mm must be in [0.5, 50.0] mm".to_owned());
        }
        if !(6.0..=18.0).contains(&self.scatter_width_mm) {
            return Err("scatter_width_mm must be in [6.0, 18.0] mm".to_owned());
        }
        if !(0.0..=128.0).contains(&self.depth_falloff_per_m) {
            return Err("depth_falloff_per_m must be in [0.0, 128.0] m^-1".to_owned());
        }
        if !(0.0..=1.0).contains(&self.sss_strength) {
            return Err("sss_strength must be in [0.0, 1.0]".to_owned());
        }
        if !(0.1..=20.0).contains(&self.thickness_mm) {
            return Err("thickness_mm must be in [0.1, 20.0] mm".to_owned());
        }
        if !(0.0..=1.0).contains(&self.wrap) {
            return Err("wrap must be in [0.0, 1.0]".to_owned());
        }
        Ok(())
    }

    /// The 11×4 kernel exactly as `SssProfile::from_variances(sigma_rgb_mm,
    /// max_radius_mm)` builds it: rows are
    /// `[r_weight, g_weight, b_weight, offset_mm_normalised]`, RGB weights are
    /// normalised to sum to one per channel.
    ///
    /// Exposed so integration code and tests can compare against the live
    /// solver without adding a second solver to the render path.
    #[must_use]
    pub fn kernel_taps(&self) -> [[f32; 4]; SKIN_SSS_TAP_COUNT] {
        let s = self.sanitized();
        let max_r = s.max_radius_mm.max(0.5);
        let mut raw = [[0.0_f32; 4]; SKIN_SSS_TAP_COUNT];
        let mut sums = [0.0_f32; 3];
        for (i, &on) in SKIN_SSS_TAP_OFFSETS.iter().enumerate() {
            let d = on * max_r;
            raw[i][3] = on;
            for ch in 0..3 {
                let sig = s.sigma_rgb_mm[ch].max(0.05);
                let g = (-0.5 * (d * d) / (sig * sig)).exp();
                raw[i][ch] = g;
                sums[ch] += g;
            }
        }
        for row in &mut raw {
            for ch in 0..3 {
                row[ch] /= sums[ch].max(1.0e-6);
            }
        }
        raw
    }

    /// Per-channel Gaussian widths in metres, for the future ray-tracing
    /// extension only (the screen-space solver consumes millimetres through
    /// `SssProfile::from_variances`).
    #[must_use]
    pub fn sigma_rgb_m(&self) -> Vec3m {
        [
            self.sigma_rgb_mm[0] * 1.0e-3,
            self.sigma_rgb_mm[1] * 1.0e-3,
            self.sigma_rgb_mm[2] * 1.0e-3,
        ]
    }

    /// Reference thin-slab channel attenuation `exp(-d / sigma_c)` for a
    /// path length `distance_mm`, per channel.  This is a convenience formula
    /// for a *future* ray-tracing SSS hook; it is **not** called by the live
    /// screen-space solver and is not physically calibrated.  Values are in
    /// `[0,1]`.
    #[must_use]
    pub fn channel_attenuation(&self, distance_mm: f32) -> Vec3m {
        let d = distance_mm.max(0.0);
        let s = self.sanitized();
        [
            (-d / s.sigma_rgb_mm[0]).exp(),
            (-d / s.sigma_rgb_mm[1]).exp(),
            (-d / s.sigma_rgb_mm[2]).exp(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_spec_is_in_contract() {
        assert!(SkinSssSpec::default().validate().is_ok());
    }

    #[test]
    fn kernel_matches_existing_skin_preset_formula() {
        let spec = SkinSssSpec::default();
        let taps = spec.kernel_taps();
        // Same offsets as SssProfile::from_variances.
        for (i, &on) in SKIN_SSS_TAP_OFFSETS.iter().enumerate() {
            assert!((taps[i][3] - on).abs() < 1e-7);
        }
        // Per-channel weights sum to 1.
        for ch in 0..3 {
            let sum: f32 = taps.iter().map(|t| t[ch]).sum();
            assert!((sum - 1.0).abs() < 1e-5, "channel {ch} sum {sum}");
        }
        // Red channel scatters wider than blue.
        assert!(taps[0][0] > taps[0][2]);
    }

    #[test]
    fn sanitize_clamps_hostile_values() {
        let s = SkinSssSpec {
            sigma_rgb_mm: [f32::NAN, -1.0, 100.0],
            max_radius_mm: 0.0,
            scatter_width_mm: 1000.0,
            depth_falloff_per_m: -2.0,
            sss_strength: 5.0,
            profile_index: 3,
            thickness_mm: 0.0,
            wrap: f32::INFINITY,
        }
        .sanitized();
        assert!(s.validate().is_ok());
        assert_eq!(s.profile_index, 3);
        assert!((s.scatter_width_mm - 18.0).abs() < f32::EPSILON);
    }
}
