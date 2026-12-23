// SPDX-License-Identifier: GPL-3.0-only

//! Pure-data pelvic parameter schema and [`PelvicSurfaceProvider`] contract.
//!
//! This module contains **zero mesh vertices and zero embedded genital
//! geometry**. Default builds use [`EmptySurfaceProvider`], allowing external
//! geometry implementations (e.g., once visual QA passes on Lane 3) to plug
//! cleanly into `genny-pelvis` without coupling back into `foreplay-people`.

use bevy_math::{Vec2, Vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anchors::PelvicAnchorFrame;

#[inline]
fn sanitize_range(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Pure-data morphological parameters passed to a [`PelvicSurfaceProvider`].
///
/// Contains only normalized shape, proportion, fold, aperture, hood, and
/// perineum scalar controls — never vertex buffers or assets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicParameters {
    /// Uniform regional scale multiplier (default `1.0`).
    pub scale: f32,
    /// Medio-lateral width multiplier (default `1.0`).
    pub width_ratio: f32,
    /// Antero-posterior depth multiplier (default `1.0`).
    pub depth_ratio: f32,
    /// Anterior cushion / mons fullness offset, `-1.0..=1.0`.
    pub mons_fullness: f32,
    /// Outer fold fullness / projection, `0.0..=1.0`.
    pub outer_fold_fullness: f32,
    /// Inner fold projection, `0.0..=1.0`.
    pub inner_fold_projection: f32,
    /// Left/right inner fold asymmetry, `-1.0..=1.0` (`0.0` symmetric).
    pub inner_fold_asymmetry: f32,
    /// Aperture width control, `0.0..=1.0`.
    pub aperture_width: f32,
    /// Aperture antero-posterior length control, `0.0..=1.0`.
    pub aperture_length: f32,
    /// Superior hood coverage ratio, `0.0..=1.0`.
    pub hood_coverage: f32,
    /// Perineal span multiplier relative to anchor spacing (default `1.0`).
    pub perineum_length_ratio: f32,
    /// Posterior recess depth control, `0.0..=1.0`.
    pub posterior_recess_depth: f32,
}

impl Default for PelvicParameters {
    fn default() -> Self {
        Self {
            scale: 1.0,
            width_ratio: 1.0,
            depth_ratio: 1.0,
            mons_fullness: 0.0,
            outer_fold_fullness: 0.0,
            inner_fold_projection: 0.0,
            inner_fold_asymmetry: 0.0,
            aperture_width: 0.0,
            aperture_length: 0.0,
            hood_coverage: 0.5,
            perineum_length_ratio: 1.0,
            posterior_recess_depth: 0.0,
        }
    }
}

impl PelvicParameters {
    /// Returns a copy with all non-finite values reset and fields clamped to
    /// safe parametric ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            scale: sanitize_range(self.scale, 0.25, 4.0, 1.0),
            width_ratio: sanitize_range(self.width_ratio, 0.5, 2.0, 1.0),
            depth_ratio: sanitize_range(self.depth_ratio, 0.5, 2.0, 1.0),
            mons_fullness: sanitize_range(self.mons_fullness, -1.0, 1.0, 0.0),
            outer_fold_fullness: sanitize_range(self.outer_fold_fullness, 0.0, 1.0, 0.0),
            inner_fold_projection: sanitize_range(self.inner_fold_projection, 0.0, 1.0, 0.0),
            inner_fold_asymmetry: sanitize_range(self.inner_fold_asymmetry, -1.0, 1.0, 0.0),
            aperture_width: sanitize_range(self.aperture_width, 0.0, 1.0, 0.0),
            aperture_length: sanitize_range(self.aperture_length, 0.0, 1.0, 0.0),
            hood_coverage: sanitize_range(self.hood_coverage, 0.0, 1.0, 0.5),
            perineum_length_ratio: sanitize_range(self.perineum_length_ratio, 0.5, 2.0, 1.0),
            posterior_recess_depth: sanitize_range(self.posterior_recess_depth, 0.0, 1.0, 0.0),
        }
    }
}

/// Descriptive metadata accompanying a [`PelvicSurfaceOutput`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PelvicSurfaceMetadata {
    pub provider_id: &'static str,
    pub region_tag: &'static str,
    pub anchor_origin: Vec3,
    pub is_empty: bool,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

/// Generated regional surface buffers returned by a [`PelvicSurfaceProvider`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PelvicSurfaceOutput {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub uvs: Vec<Vec2>,
    pub color_shifts: Vec<f32>,
    pub metadata: PelvicSurfaceMetadata,
}

impl PelvicSurfaceOutput {
    /// Returns an empty output carrying zero vertices and zero triangles.
    #[must_use]
    pub fn empty(provider_id: &'static str, anchor_origin: Vec3) -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            uvs: Vec::new(),
            color_shifts: Vec::new(),
            metadata: PelvicSurfaceMetadata {
                provider_id,
                region_tag: "pelvis.empty",
                anchor_origin,
                is_empty: true,
                vertex_count: 0,
                triangle_count: 0,
            },
        }
    }

    /// Returns `true` if the mesh has zero vertices and zero indices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty() && self.indices.is_empty()
    }

    /// Validates attribute length consistency, finite values, and triangle
    /// index bounds.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let n = self.positions.len();
        if self.normals.len() != n || self.uvs.len() != n || self.color_shifts.len() != n {
            return false;
        }
        if !self.indices.len().is_multiple_of(3) {
            return false;
        }
        if self.indices.iter().any(|&i| i as usize >= n) {
            return false;
        }
        if self.positions.iter().any(|p| !p.is_finite())
            || self.normals.iter().any(|v| !v.is_finite())
            || self.uvs.iter().any(|u| !u.is_finite())
            || self.color_shifts.iter().any(|c| !c.is_finite())
            || !self.metadata.anchor_origin.is_finite()
        {
            return false;
        }
        self.metadata.vertex_count == n
            && self.metadata.triangle_count == self.indices.len() / 3
            && self.metadata.is_empty == self.is_empty()
    }
}

/// Extension trait for plugging an anchored pelvic surface generator into
/// `genny-pelvis`.
///
/// Normal builds use [`EmptySurfaceProvider`], emitting zero genital geometry.
pub trait PelvicSurfaceProvider {
    /// Stable identifier for this provider (for example `"genny.pelvis.empty"`).
    fn id(&self) -> &'static str;

    /// Builds a surface anchored to `anchors`, shaped by `params`, and driven
    /// by the current sanitized `drive` state.
    fn build(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> PelvicSurfaceOutput;
}

/// Default zero-geometry provider ensuring normal builds emit no genital mesh.
#[derive(Clone, Copy, Debug, Default)]
pub struct EmptySurfaceProvider;

impl PelvicSurfaceProvider for EmptySurfaceProvider {
    fn id(&self) -> &'static str {
        "genny.pelvis.empty"
    }

    fn build(
        &self,
        anchors: &PelvicAnchorFrame,
        _params: &PelvicParameters,
        _drive: &PelvicTissueDrive,
    ) -> PelvicSurfaceOutput {
        PelvicSurfaceOutput::empty(self.id(), anchors.pelvic_floor_center())
    }
}
