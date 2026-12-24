// SPDX-License-Identifier: GPL-3.0-only

//! Opt-in pure-math procedural [`PelvicSurfaceProvider`] anchored strictly to
//! [`PelvicAnchorFrame`] and modulated by [`PelvicTissueDrive`].
//!
//! Normal builds use [`crate::EmptySurfaceProvider`] and emit zero genital
//! geometry. Callers that explicitly opt into the `GPL-3.0-only` regional
//! surface layer may construct [`ProceduralPelvicSurfaceProvider`] directly.
//!
//! All coordinates are generated analytically from the resolved pelvic bone
//! frame (`pubis`, `coccyx_tip`, `ischial_tuberosity`, `pelvic_basis`) with
//! zero embedded meshes, zero external assets, and C1/C2 smooth falloffs.

use bevy_math::{Vec2, Vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anchors::PelvicAnchorFrame;
use crate::bus::AnatomyBusPrediction;
use crate::surface::{
    PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput, PelvicSurfaceProvider,
};

/// Lateral grid resolution of [`ProceduralPelvicSurfaceProvider`].
pub const PROCEDURAL_GRID_NX: usize = 33;
/// Longitudinal (posterior-to-anterior) grid resolution of [`ProceduralPelvicSurfaceProvider`].
pub const PROCEDURAL_GRID_NY: usize = 41;

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn c2_bump(u: f32) -> f32 {
    let r2 = u * u;
    if r2 >= 1.0 {
        0.0
    } else {
        let q = 1.0 - r2;
        q * q
    }
}

/// Opt-in C1/C2 continuous procedural pelvic surface generator anchored to
/// [`PelvicAnchorFrame`].
///
/// The default provider in `genny-pelvis` remains [`crate::EmptySurfaceProvider`];
/// nothing emits genital geometry unless a caller explicitly invokes this type.
#[derive(Clone, Copy, Debug)]
pub struct ProceduralPelvicSurfaceProvider {
    nx: usize,
    ny: usize,
}

impl Default for ProceduralPelvicSurfaceProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl ProceduralPelvicSurfaceProvider {
    /// Creates a provider with the default smooth grid (`33 x 41`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nx: PROCEDURAL_GRID_NX,
            ny: PROCEDURAL_GRID_NY,
        }
    }

    /// Creates a provider with custom grid resolution (clamped to `>= 9 x 9`).
    #[must_use]
    pub const fn with_resolution(nx: usize, ny: usize) -> Self {
        Self {
            nx: if nx < 9 { 9 } else { nx },
            ny: if ny < 9 { 9 } else { ny },
        }
    }

    /// Builds a surface anchored to `anchors`, shaped by `params`, modulated by
    /// `drive`, and optionally nudged by a sanitized `/rig/biped/anatomy`
    /// [`AnatomyBusPrediction`].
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
        let mut bus_offset_local = Vec3::ZERO;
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
                    let clamped = if len > 0.015 { v * (0.015 / len) } else { v };
                    bus_offset_local = clamped;
                }
            }
        }

        let origin = anchors.pelvic_floor_center();
        let basis = anchors.pelvic_basis();
        let x_axis = basis.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
        let y_axis = basis.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
        let z_axis = basis.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
        // Outward normal from the pelvic floor outlet points inferiorly (-Y_basis).
        let out_axis = -y_axis;

        let span = anchors.ischial_span_m();
        let base_scale = if span.is_finite() && span > 0.02 {
            span
        } else {
            0.11
        } * p.scale;

        let half_w = 0.34 * base_scale * p.width_ratio;
        let half_l = 0.50 * base_scale * p.perineum_length_ratio;
        let depth_unit = 0.12 * base_scale * p.depth_ratio;

        // Physiology-driven soft-tissue gains (all zero at rest).
        let engorge = d.engorgement;
        let perf = d.perfusion;
        let tone = d.pelvic_floor_tone;
        let moist = d.moisture;
        let tissue_gain = 1.0 + 0.32 * engorge + 0.08 * perf;
        let aperture_open = (p.aperture_width * (1.0 - 0.18 * tone) + 0.12 * engorge).clamp(0.0, 1.0);
        let aperture_len = (p.aperture_length + 0.08 * engorge).clamp(0.0, 1.0);

        let nx = self.nx;
        let ny = self.ny;
        let count = nx * ny;
        let mut positions = Vec::with_capacity(count);
        let mut uvs = Vec::with_capacity(count);
        let mut color_shifts = Vec::with_capacity(count);

        for j in 0..ny {
            let v = j as f32 / (ny - 1) as f32;
            // s in [-1 (posterior/coccyx), +1 (anterior/mons)].
            let s = -1.0 + 2.0 * v;
            let z_loc = s * half_l;
            let wv = smoothstep(0.0, 0.12, v) * (1.0 - smoothstep(0.88, 1.0, v));

            for i in 0..nx {
                let u = i as f32 / (nx - 1) as f32;
                let r = -1.0 + 2.0 * u; // [-1 right, +1 left]
                let x_loc = r * half_w;
                let ar = r.abs();
                let wu = 1.0 - smoothstep(0.86, 1.0, ar);
                let edge_w = wu * wv;

                // Anterior cushion / mons pubis (C2 zero slope well inside v<=0.88).
                let mons = c2_bump(r / 0.72) * c2_bump((s - 0.56) / 0.30);
                let mut h = (0.36 + 0.45 * (0.5 * (p.mons_fullness + 1.0))) * mons;

                // Bilateral outer folds tapering smoothly into anterior commissure & perineum.
                let outer_center = 0.34 + 0.08 * aperture_open;
                let outer_len = c2_bump((s - 0.06) / 0.62);
                let outer_lat = c2_bump((ar - outer_center) / 0.24);
                let outer = (0.38 + 0.52 * p.outer_fold_fullness) * tissue_gain * outer_len * outer_lat;
                h += outer;

                // Bilateral inner folds (with optional left/right asymmetry).
                let asym = 1.0 + 0.22 * p.inner_fold_asymmetry * if r >= 0.0 { 1.0 } else { -1.0 };
                let inner_center = 0.14 + 0.12 * aperture_open;
                let inner_len = c2_bump((s - 0.02) / 0.46);
                let inner_lat = c2_bump((ar - inner_center) / 0.11);
                let inner = (0.20 + 0.50 * p.inner_fold_projection)
                    * tissue_gain
                    * asym
                    * inner_len
                    * inner_lat;
                h += inner;

                // Superior hood dome over anterior midline.
                let hood_span = 0.14 + 0.12 * p.hood_coverage;
                let hood = c2_bump(r / 0.20) * c2_bump((s - (0.30 - 0.05 * p.hood_coverage)) / hood_span);
                h += (0.26 + 0.32 * p.hood_coverage) * tissue_gain * hood;

                // Central vestibule / aperture recess (monotonically responds to aperture controls).
                let ap_rx = 0.055 + 0.11 * aperture_open;
                let ap_ry = 0.16 + 0.12 * aperture_len;
                let vest = c2_bump(r / ap_rx) * c2_bump((s + 0.04) / ap_ry);
                h -= (0.28 + 0.48 * aperture_open + 0.20 * aperture_len) * vest;

                // Perineal raphe (subtle midline ridge between vestibule and posterior recess).
                let raphe = c2_bump(r / 0.07) * c2_bump((s + 0.38) / 0.20);
                h += 0.06 * raphe;

                // Posterior recess funnel (monotonically responds to posterior_recess_depth).
                let post_r = (r / 0.22).hypot((s + 0.62) / 0.18);
                let post = c2_bump(post_r);
                h -= (0.14 + 0.42 * p.posterior_recess_depth) * post;

                // Apply C1/C2 rim feather so the entire perimeter stays flush on the anchor plane.
                let out_disp = h * depth_unit * edge_w;
                let local = Vec3::new(x_loc, 0.0, z_loc) + bus_offset_local * edge_w;
                let world = origin
                    + x_axis * local.x
                    + y_axis * local.y
                    + z_axis * local.z
                    + out_axis * out_disp;

                // Mucosal color shift combines physiology drive with local anatomy mask.
                let mucosa_mask = (inner_len * inner_lat + vest + 0.8 * hood).clamp(0.0, 1.0);
                let recess_shade = (0.35 * vest + 0.55 * post).clamp(0.0, 0.65);
                let color_shift = (d.color_shift * (0.25 + 0.75 * mucosa_mask)
                    + 0.15 * perf * mucosa_mask
                    + 0.10 * moist * vest
                    - 0.20 * recess_shade)
                    .clamp(0.0, 1.0);

                positions.push(world);
                uvs.push(Vec2::new(u, v));
                color_shifts.push(color_shift);
            }
        }

        let mut indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let a = (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d_idx = c + 1;
                // Outward-facing winding aligned with `out_axis` (-Y_basis).
                indices.push(a);
                indices.push(b);
                indices.push(d_idx);
                indices.push(a);
                indices.push(d_idx);
                indices.push(c);
            }
        }

        // Smooth area-weighted vertex normals.
        let mut normals = vec![Vec3::ZERO; count];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let fn_ = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
            normals[i0] += fn_;
            normals[i1] += fn_;
            normals[i2] += fn_;
        }
        for n in &mut normals {
            *n = n.try_normalize().unwrap_or(out_axis);
        }

        let triangle_count = indices.len() / 3;
        PelvicSurfaceOutput {
            positions,
            normals,
            indices,
            uvs,
            color_shifts,
            metadata: PelvicSurfaceMetadata {
                provider_id: self.id(),
                region_tag: "pelvis.procedural.opt_in",
                anchor_origin: origin,
                is_empty: false,
                vertex_count: count,
                triangle_count,
            },
        }
    }
}

impl PelvicSurfaceProvider for ProceduralPelvicSurfaceProvider {
    fn id(&self) -> &'static str {
        "genny.pelvis.procedural"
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
