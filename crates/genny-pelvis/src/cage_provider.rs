// SPDX-License-Identifier: GPL-3.0-only

//! Opt-in [`PelvicSurfaceProvider`] backed by a Catmull-Clark [`ControlCage`].
//!
//! Deforms the low-poly control cage in normalized pelvic local space from
//! [`PelvicParameters`], [`PelvicTissueDrive`], and optional
//! `/rig/biped/anatomy` [`AnatomyBusPrediction`] **before** subdivision so all
//! morphs and physiological responses stay C2 smooth.
//!
//! Normal builds keep [`crate::EmptySurfaceProvider`] as the default provider.

use std::path::Path;

use bevy_math::Vec3;
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anchors::PelvicAnchorFrame;
use crate::bus::AnatomyBusPrediction;
use crate::subd::{CageParseError, ControlCage};
use crate::surface::{
    PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput, PelvicSurfaceProvider,
};

/// Opt-in Catmull-Clark subdivision-cage surface provider.
#[derive(Clone, Debug, PartialEq)]
pub struct SubdCageSurfaceProvider {
    cage: ControlCage,
    subd_levels: u8,
}

impl SubdCageSurfaceProvider {
    /// Wraps a caller-supplied [`ControlCage`] with `subd_levels` (clamped `0..=4`).
    #[must_use]
    pub fn new(cage: ControlCage, subd_levels: u8) -> Self {
        Self {
            cage,
            subd_levels: subd_levels.min(4),
        }
    }

    /// Creates a provider from [`ControlCage::starter_cage`].
    #[must_use]
    pub fn starter(subd_levels: u8) -> Self {
        Self::new(ControlCage::starter_cage(), subd_levels)
    }

    /// Parses a Wavefront `.obj` string into a [`SubdCageSurfaceProvider`].
    pub fn from_obj(src: &str, subd_levels: u8) -> Result<Self, CageParseError> {
        Ok(Self::new(ControlCage::from_obj(src)?, subd_levels))
    }

    /// Loads a Wavefront `.obj` file from disk into a [`SubdCageSurfaceProvider`].
    pub fn from_obj_file(path: impl AsRef<Path>, subd_levels: u8) -> Result<Self, String> {
        let src = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
        Self::from_obj(&src, subd_levels).map_err(|e| e.to_string())
    }

    /// Returns a reference to the underlying control cage.
    #[must_use]
    pub fn cage(&self) -> &ControlCage {
        &self.cage
    }

    /// Returns the subdivision level (`0..=4`).
    #[must_use]
    pub fn subd_levels(&self) -> u8 {
        self.subd_levels
    }

    /// Builds the pelvic surface anchored to `anchors`, deformed cleanly in
    /// cage space prior to Catmull-Clark subdivision, with optional isolated
    /// `/rig/biped/anatomy` bus modulation.
    #[must_use]
    pub fn build_with_anatomy_bus(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
        bus_prediction: Option<&AnatomyBusPrediction>,
    ) -> PelvicSurfaceOutput {
        let mut p = params.sanitized();
        let d = drive.sanitized();

        // Optional isolated /rig/biped/anatomy bus modulation (finite & clamped).
        let mut bus_offset = Vec3::ZERO;
        if let Some(preds) = bus_prediction
            && let Some(&(q, pos)) = preds.first()
        {
            if q.is_finite() {
                let angle = q.angle_between(foreplay_motion::Quat::IDENTITY);
                if angle.is_finite() {
                    let spread = (angle * 0.25).clamp(0.0, 0.35);
                    p.aperture_width = (p.aperture_width + spread).clamp(0.0, 1.0);
                }
            }
            if let Some(off) = pos
                && off.is_finite()
            {
                let v = Vec3::new(off.x, off.y, off.z);
                let len = v.length();
                if len.is_finite() {
                    let clamped = if len > 0.12 { v * (0.12 / len) } else { v };
                    bus_offset = clamped;
                }
            }
        }

        let engorge = d.engorgement;
        let perf = d.perfusion;
        let tone = d.pelvic_floor_tone;
        let moist = d.moisture;
        let aperture_open = (p.aperture_width * (1.0 - 0.18 * tone) + 0.12 * engorge).clamp(0.0, 1.0);

        // Deform control cage BEFORE subdivision so every morph stays C2 smooth.
        let mut cage = self.cage.clone();
        for (idx, v) in cage.vertices.iter_mut().enumerate() {
            let w = cage.weights.get(idx).copied().unwrap_or_default();
            let free = (1.0 - w.rim).clamp(0.0, 1.0);
            let mut x = v.x * p.width_ratio;
            let mut z = v.z * p.perineum_length_ratio;
            let mut y = v.y * p.depth_ratio;

            if free > 0.0 {
                // Soft-tissue fullness & engorgement.
                y += 0.040 * p.mons_fullness * w.mons * free;
                y += (0.032 * p.outer_fold_fullness + 0.022 * engorge + 0.006 * perf)
                    * w.outer_fold
                    * free;
                let asym = 1.0 + 0.25 * p.inner_fold_asymmetry * if v.x >= 0.0 { 1.0 } else { -1.0 };
                y += (0.036 * p.inner_fold_projection * asym + 0.026 * engorge)
                    * w.inner_fold
                    * free;
                y += (0.032 * (p.hood_coverage - 0.5) + 0.020 * engorge) * w.hood * free;

                // Aperture/vestibule lateral opening and vertical recess.
                // Smooth odd ramp keeps the exact midline (v.x == 0) symmetric.
                let side = (v.x / 0.06).clamp(-1.0, 1.0);
                x += side * 0.038 * aperture_open * (w.aperture_rim + 0.65 * w.inner_fold) * free;
                z += (v.z / 0.06).clamp(-1.0, 1.0) * 0.018 * p.aperture_length * w.aperture_rim * free;
                y -= (0.034 * aperture_open + 0.016 * p.aperture_length)
                    * (w.vestibule + 0.5 * w.aperture_rim)
                    * free;

                // Posterior recess depth.
                y -= 0.030 * p.posterior_recess_depth * w.posterior_recess * free;

                // Apply bounded /rig/biped/anatomy bus nudge smoothly.
                let bus_w = (w.inner_fold + w.hood + w.aperture_rim + w.vestibule).clamp(0.0, 1.0) * free;
                x += bus_offset.x * bus_w;
                y += bus_offset.y * bus_w;
                z += bus_offset.z * bus_w;
            } else {
                // Keep outer rim vertices strictly flush on the anchor plane.
                y = 0.0;
            }

            *v = Vec3::new(x, y, z);
        }

        let sub = cage.subdivide(self.subd_levels);
        let origin = anchors.pelvic_floor_center();
        let basis = anchors.pelvic_basis();
        let x_axis = basis.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
        let y_axis = basis.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
        let z_axis = basis.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
        let out_axis = -y_axis;

        let span = anchors.ischial_span_m();
        let world_scale = if span.is_finite() && span > 0.02 {
            span
        } else {
            0.11
        } * p.scale;

        let mut positions = Vec::with_capacity(sub.positions.len());
        let mut normals = Vec::with_capacity(sub.normals.len());
        let mut color_shifts = Vec::with_capacity(sub.weights.len());

        for ((&lp, &ln), &w) in sub.positions.iter().zip(&sub.normals).zip(&sub.weights) {
            let wp = origin
                + x_axis * (lp.x * world_scale)
                + out_axis * (lp.y * world_scale)
                + z_axis * (lp.z * world_scale);
            let wn = (x_axis * ln.x + out_axis * ln.y + z_axis * ln.z)
                .try_normalize()
                .unwrap_or(out_axis);
            let mucosa = (w.inner_fold + w.vestibule + w.aperture_rim + 0.8 * w.hood).clamp(0.0, 1.0);
            let recess = (0.35 * w.vestibule + 0.55 * w.posterior_recess).clamp(0.0, 0.65);
            let cs = (d.color_shift * (0.20 + 0.80 * mucosa)
                + 0.15 * perf * mucosa
                + 0.10 * moist * w.vestibule
                - 0.20 * recess)
                .clamp(0.0, 1.0);

            positions.push(wp);
            normals.push(wn);
            color_shifts.push(cs);
        }

        let vertex_count = positions.len();
        let triangle_count = sub.indices.len() / 3;
        PelvicSurfaceOutput {
            positions,
            normals,
            indices: sub.indices,
            uvs: sub.uvs,
            color_shifts,
            metadata: PelvicSurfaceMetadata {
                provider_id: self.id(),
                region_tag: "pelvis.subd_cage.opt_in",
                anchor_origin: origin,
                is_empty: vertex_count == 0 && triangle_count == 0,
                vertex_count,
                triangle_count,
            },
        }
    }
}

impl PelvicSurfaceProvider for SubdCageSurfaceProvider {
    fn id(&self) -> &'static str {
        "genny.pelvis.subd_cage"
    }

    fn build(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> PelvicSurfaceOutput {
        self.build_with_anatomy_bus(anchors, params, drive, None)
    }
}
