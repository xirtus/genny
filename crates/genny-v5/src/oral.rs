// SPDX-License-Identifier: GPL-3.0-only

//! Watertight procedural oral cavity (upper & lower dental arches with gum bands
//! and scalloped tooth crowns, dark recessed palate/throat hood, and articulated
//! fleshy tongue) synchronized with [`FacialLandmarks`] and the frozen
//! 65-channel facial muscle layout.

#![forbid(unsafe_code)]

use core::ops::Range;

use bevy_math::{Quat, Vec3, vec3};

use crate::face_muscles::{FacialLandmarks, MUSCLE_COUNT, ch};

/// Jaw hinge pitch at `JAW_OPEN = 1.0` (matches `face_muscles.rs`).
const MAX_JAW_OPEN_RAD: f32 = 0.28;
/// Jaw lateral swing at `JAW_SIDE = ±1.0` (matches `face_muscles.rs`).
const MAX_JAW_SIDE_RAD: f32 = 0.085;
/// Jaw anterior protrusion scale factor at `JAW_FORWARD = 1.0` (matches `face_muscles.rs`).
const JAW_FWD_M: f32 = 0.0085;

/// Max forward extension of the tongue tip at `TONGUE_OUT = 1.0` (scaled by `lm.scale`).
const MAX_TONGUE_OUT_M: f32 = 0.024;
/// Max lateral tongue yaw at `TONGUE_SIDE = ±1.0` (`+X` = character left).
const MAX_TONGUE_SIDE_RAD: f32 = 0.38;
/// Max vertical tongue pitch at `TONGUE_UP = ±1.0` (`+Y` = up).
const MAX_TONGUE_UP_RAD: f32 = 0.42;

/// Dental arch tessellation (segments around horseshoe × vertices per cross-section loop).
const ARCH_SEGS: usize = 36;
const ARCH_SECT: usize = 8;

/// Dark oral interior hood tessellation (segments left-to-right × cross-section loop).
const HOOD_SEGS: usize = 16;
const HOOD_SECT: usize = 10;

/// Articulated tongue tessellation (segments base-to-tip × cross-section loop).
const TONGUE_SEGS: usize = 14;
const TONGUE_SECT: usize = 12;

/// Ivory enamel base color (linear-friendly RGB in `0..=1`).
const ENAMEL_RGB: [f32; 3] = [0.88, 0.85, 0.78];
/// Subtle inter-dental crevice shadow tint.
const ENAMEL_CREVICE_RGB: [f32; 3] = [0.64, 0.58, 0.50];
/// Gingiva (gum) root band color.
const GUM_RGB: [f32; 3] = [0.66, 0.36, 0.34];
/// Deep dark crimson interior shadow for palate/back-wall hood.
const PALATE_DARK_RGB: [f32; 3] = [0.09, 0.03, 0.03];
/// Even deeper posterior throat shadow.
const THROAT_DEEP_RGB: [f32; 3] = [0.05, 0.018, 0.020];
/// Fleshy pink tongue base/body color.
const TONGUE_RGB: [f32; 3] = [0.64, 0.28, 0.29];
/// Darker posterior tongue root shade.
const TONGUE_ROOT_RGB: [f32; 3] = [0.46, 0.17, 0.19];
/// Slightly brighter moist tongue tip tint.
const TONGUE_TIP_RGB: [f32; 3] = [0.70, 0.34, 0.35];

/// Reusable posed oral cavity mesh buffer for zero-allocation per-frame updates.
#[derive(Clone, Debug)]
pub struct OralMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// Precomputed watertight oral cavity composed of four closed manifold sub-meshes:
/// upper dental arch, lower dental arch, dark recessed palate/back-wall hood,
/// and articulated fleshy tongue.
#[derive(Clone, Debug)]
pub struct OralCavity {
    scale: f32,
    jaw_hinge: Vec3,
    tongue_pivot: Vec3,
    rest_positions: Vec<Vec3>,
    rest_normals: Vec<Vec3>,
    colors: Vec<[f32; 3]>,
    indices: Vec<u32>,
    upper_range: Range<usize>,
    lower_range: Range<usize>,
    hood_range: Range<usize>,
    hood_tri_range: Range<usize>,
    hood_jaw_weights: Vec<f32>,
    tongue_range: Range<usize>,
    tongue_tri_range: Range<usize>,
    tongue_out_weights: Vec<f32>,
    tongue_side_weights: Vec<f32>,
    tongue_up_weights: Vec<f32>,
    manifold: (usize, usize),
}

impl OralCavity {
    /// Builds all four watertight closed sub-meshes directly from [`FacialLandmarks`].
    #[must_use]
    pub fn build(lm: &FacialLandmarks) -> Self {
        let sc = if lm.scale.is_finite() {
            lm.scale.max(0.3)
        } else {
            1.0
        };
        let mc = if lm.mouth_center.is_finite() {
            lm.mouth_center
        } else {
            vec3(0.0, 1.56 * sc, 0.09 * sc)
        };
        let cl_x = if lm.mouth_corner_l.x.is_finite() { lm.mouth_corner_l.x.abs() } else { 0.023 * sc };
        let cr_x = if lm.mouth_corner_r.x.is_finite() { lm.mouth_corner_r.x.abs() } else { 0.023 * sc };
        let mouth_hw = (0.5 * (cl_x + cr_x)).clamp(0.016 * sc, 0.032 * sc);

        let mut rest_positions = Vec::with_capacity(900);
        let mut colors = Vec::with_capacity(900);
        let mut indices = Vec::with_capacity(5_200);

        // ── 1. Upper dental arch (fixed to maxilla, tucked 4 mm behind upper lip) ─
        let upper_labial_z = mc.z - 0.0040 * sc;
        let half_thick_u = 0.0018 * sc;
        let crown_bulge_u = 0.0004 * sc;
        let rz_u = 0.0168 * sc;
        let rx_u = (mouth_hw * 0.80).clamp(0.015 * sc, 0.023 * sc);
        let arch_center_z_u = upper_labial_z - rz_u - half_thick_u - crown_bulge_u;
        let half_h_u = 0.0056 * sc;
        let upper_center_y = mc.y + 0.0005 * sc + half_h_u;

        let u_start = rest_positions.len();
        build_dental_arch(
            ArchSpec {
                center_y: upper_center_y,
                center_z: arch_center_z_u,
                rx: rx_u,
                rz: rz_u,
                half_thick: half_thick_u,
                crown_bulge: crown_bulge_u,
                half_h: half_h_u,
                is_upper: true,
                sc,
            },
            &mut rest_positions,
            &mut colors,
            &mut indices,
        );
        let upper_range = u_start..rest_positions.len();

        // ── 2. Lower dental arch (rides jaw_hinge, ~1.6 mm overjet recess) ───────
        let overjet = 0.0016 * sc;
        let lower_labial_z = upper_labial_z - overjet;
        let half_thick_l = 0.0016 * sc;
        let crown_bulge_l = 0.0003 * sc;
        let rz_l = 0.0156 * sc;
        let rx_l = rx_u * 0.91;
        let arch_center_z_l = lower_labial_z - rz_l - half_thick_l - crown_bulge_l;
        let half_h_l = 0.0051 * sc;
        let lower_center_y = mc.y - 0.0015 * sc - half_h_l;

        let l_start = rest_positions.len();
        build_dental_arch(
            ArchSpec {
                center_y: lower_center_y,
                center_z: arch_center_z_l,
                rx: rx_l,
                rz: rz_l,
                half_thick: half_thick_l,
                crown_bulge: crown_bulge_l,
                half_h: half_h_l,
                is_upper: false,
                sc,
            },
            &mut rest_positions,
            &mut colors,
            &mut indices,
        );
        let lower_range = l_start..rest_positions.len();

        // ── 3. Dark recessed palate / back-wall hood (rides upper + lower seam) ──
        // Set behind lower arch swing even at full `jaw_open = 1.0` so the dark
        // crimson hood frames the cavity behind BOTH arches and the tongue.
        let h_start = rest_positions.len();
        let h_tri_start = indices.len();
        let hood_jaw_weights = build_oral_hood(
            mc,
            mouth_hw,
            lower_labial_z - 0.0145 * sc,
            sc,
            &mut rest_positions,
            &mut colors,
            &mut indices,
        );
        let hood_range = h_start..rest_positions.len();
        let hood_tri_range = h_tri_start..indices.len();

        // ── 4. Articulated watertight tongue (rides jaw_hinge + TONGUE_*) ────────
        let tongue_len = 0.028 * sc;
        let tongue_tip_z = lower_labial_z - 0.0030 * sc;
        let tongue_base_z = tongue_tip_z - tongue_len;
        let tongue_base_y = lower_center_y + 0.0016 * sc;
        let tongue_pivot = vec3(0.0, tongue_base_y, tongue_base_z);

        let t_start = rest_positions.len();
        let t_tri_start = indices.len();
        let (tongue_out_weights, tongue_side_weights, tongue_up_weights) = build_tongue(
            tongue_pivot,
            tongue_len,
            sc,
            &mut rest_positions,
            &mut colors,
            &mut indices,
        );
        let tongue_range = t_start..rest_positions.len();
        let tongue_tri_range = t_tri_start..indices.len();

        let mut rest_normals = vec![Vec3::ZERO; rest_positions.len()];
        recompute_normals_range(&rest_positions, &indices, 0..rest_positions.len(), &mut rest_normals);

        let manifold = compute_manifold_stats(&indices);

        Self {
            scale: sc,
            jaw_hinge: lm.jaw_hinge,
            tongue_pivot,
            rest_positions,
            rest_normals,
            colors,
            indices,
            upper_range,
            lower_range,
            hood_range,
            hood_tri_range,
            hood_jaw_weights,
            tongue_range,
            tongue_tri_range,
            tongue_out_weights,
            tongue_side_weights,
            tongue_up_weights,
            manifold,
        }
    }

    /// Pre-allocates a reusable [`OralMesh`] seeded with the rest pose.
    #[must_use]
    pub fn for_cavity(&self) -> OralMesh {
        OralMesh {
            positions: self.rest_positions.clone(),
            normals: self.rest_normals.clone(),
            colors: self.colors.clone(),
            indices: self.indices.clone(),
        }
    }

    /// Writes the posed oral cavity into `out` with zero heap allocations on
    /// steady-state reuse. All muscle inputs are strictly sanitized against NaN/Inf.
    pub fn pose_into(&self, muscles: &[f32; MUSCLE_COUNT], out: &mut OralMesh) {
        let nv = self.rest_positions.len();
        let ni = self.indices.len();
        if out.positions.len() != nv
            || out.normals.len() != nv
            || out.colors.len() != nv
            || out.indices.len() != ni
        {
            *out = self.for_cavity();
        }

        let jaw_open = sanitize_01(muscles[ch::JAW_OPEN]);
        let jaw_side = sanitize_sym(muscles[ch::JAW_SIDE]);
        let jaw_fwd = sanitize_01(muscles[ch::JAW_FORWARD]);
        let t_out = sanitize_01(muscles[ch::TONGUE_OUT]);
        let t_side = sanitize_sym(muscles[ch::TONGUE_SIDE]);
        let t_up = sanitize_sym(muscles[ch::TONGUE_UP]);

        // Upper dental arch is fixed to maxilla (always matches rest).
        out.positions[self.upper_range.clone()]
            .copy_from_slice(&self.rest_positions[self.upper_range.clone()]);
        out.normals[self.upper_range.clone()]
            .copy_from_slice(&self.rest_normals[self.upper_range.clone()]);

        let has_jaw = jaw_open > 1e-5 || jaw_side.abs() > 1e-5 || jaw_fwd > 1e-5;
        let hinge = self.jaw_hinge;
        let q_jaw = if has_jaw {
            Quat::from_rotation_y(jaw_side * MAX_JAW_SIDE_RAD)
                * Quat::from_rotation_x(jaw_open * MAX_JAW_OPEN_RAD)
        } else {
            Quat::IDENTITY
        };
        let fwd_shift = vec3(0.0, 0.0, jaw_fwd * JAW_FWD_M * self.scale);

        // Lower dental arch rides jaw hinge rigidly (exact rotated rest normals).
        if has_jaw {
            for i in self.lower_range.clone() {
                let p = self.rest_positions[i];
                out.positions[i] = hinge + q_jaw * (p - hinge) + fwd_shift;
                out.normals[i] = q_jaw * self.rest_normals[i];
            }
        } else {
            out.positions[self.lower_range.clone()]
                .copy_from_slice(&self.rest_positions[self.lower_range.clone()]);
            out.normals[self.lower_range.clone()]
                .copy_from_slice(&self.rest_normals[self.lower_range.clone()]);
        }

        // Dark recessed oral hood tracks palate (0) to mouth floor (1) smoothly.
        if has_jaw {
            for (local_i, i) in self.hood_range.clone().enumerate() {
                let p = self.rest_positions[i];
                let jw = self.hood_jaw_weights[local_i];
                let target = hinge + q_jaw * (p - hinge) + fwd_shift;
                out.positions[i] = p.lerp(target, jw);
            }
            recompute_normals_subset(
                &out.positions,
                &self.indices[self.hood_tri_range.clone()],
                self.hood_range.clone(),
                &mut out.normals,
            );
        } else {
            out.positions[self.hood_range.clone()]
                .copy_from_slice(&self.rest_positions[self.hood_range.clone()]);
            out.normals[self.hood_range.clone()]
                .copy_from_slice(&self.rest_normals[self.hood_range.clone()]);
        }

        // Articulated tongue applies extension + progressive yaw/pitch inside jaw frame.
        let has_tongue = t_out > 1e-5 || t_side.abs() > 1e-5 || t_up.abs() > 1e-5;
        if has_tongue || has_jaw {
            let pivot = self.tongue_pivot;
            let ext_z = t_out * MAX_TONGUE_OUT_M * self.scale;
            let ext_y = -0.0018 * self.scale * t_out;
            for (local_i, i) in self.tongue_range.clone().enumerate() {
                let p_rest = self.rest_positions[i];
                let p_local = if has_tongue {
                    let ow = self.tongue_out_weights[local_i];
                    let sw = self.tongue_side_weights[local_i];
                    let uw = self.tongue_up_weights[local_i];
                    let shifted = p_rest + vec3(0.0, ext_y * ow, ext_z * ow);
                    let q_t = Quat::from_rotation_y(t_side * MAX_TONGUE_SIDE_RAD * sw)
                        * Quat::from_rotation_x(-t_up * MAX_TONGUE_UP_RAD * uw);
                    pivot + q_t * (shifted - pivot)
                } else {
                    p_rest
                };
                out.positions[i] = if has_jaw {
                    hinge + q_jaw * (p_local - hinge) + fwd_shift
                } else {
                    p_local
                };
            }
            if has_tongue {
                recompute_normals_subset(
                    &out.positions,
                    &self.indices[self.tongue_tri_range.clone()],
                    self.tongue_range.clone(),
                    &mut out.normals,
                );
            } else {
                for i in self.tongue_range.clone() {
                    out.normals[i] = q_jaw * self.rest_normals[i];
                }
            }
        } else {
            out.positions[self.tongue_range.clone()]
                .copy_from_slice(&self.rest_positions[self.tongue_range.clone()]);
            out.normals[self.tongue_range.clone()]
                .copy_from_slice(&self.rest_normals[self.tongue_range.clone()]);
        }
    }

    /// Computes and returns a freshly allocated posed [`OralMesh`].
    #[must_use]
    pub fn pose(&self, muscles: &[f32; MUSCLE_COUNT]) -> OralMesh {
        let mut out = self.for_cavity();
        self.pose_into(muscles, &mut out);
        out
    }

    /// Returns `(boundary_edges, non_manifold_edges)` across all 4 closed sub-meshes.
    /// Always `(0, 0)` for a watertight manifold oral cavity.
    #[inline]
    #[must_use]
    pub fn manifold_stats(&self) -> (usize, usize) {
        self.manifold
    }

    /// Vertex index range of the fixed upper dental arch.
    #[inline]
    #[must_use]
    pub fn upper_arch_range(&self) -> Range<usize> {
        self.upper_range.clone()
    }

    /// Vertex index range of the jaw-driven lower dental arch.
    #[inline]
    #[must_use]
    pub fn lower_arch_range(&self) -> Range<usize> {
        self.lower_range.clone()
    }

    /// Vertex index range of the dark recessed palate/throat hood.
    #[inline]
    #[must_use]
    pub fn hood_range(&self) -> Range<usize> {
        self.hood_range.clone()
    }

    /// Vertex index range of the articulated tongue.
    #[inline]
    #[must_use]
    pub fn tongue_range(&self) -> Range<usize> {
        self.tongue_range.clone()
    }

    /// Returns the front-most (`+Z`) world-space coordinate of the upper dental arch
    /// incisors in the given posed `mesh`.
    #[inline]
    #[must_use]
    pub fn upper_incisor_front_z(&self, mesh: &OralMesh) -> f32 {
        self.front_teeth_bounds(mesh).1.z
    }

    /// Returns `(min_xyz, max_xyz)` bounding box of the upper central/lateral
    /// incisors in the given posed `mesh` (within the front central arch span).
    #[must_use]
    pub fn front_teeth_bounds(&self, mesh: &OralMesh) -> (Vec3, Vec3) {
        let start = self.upper_range.start.min(mesh.positions.len());
        let end = self.upper_range.end.min(mesh.positions.len());
        if start >= end {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let max_z = mesh.positions[start..end]
            .iter()
            .filter(|p| p.is_finite())
            .map(|p| p.z)
            .reduce(f32::max)
            .unwrap_or(0.0);
        let front_cut = max_z - 0.0065 * self.scale;
        let x_cut = 0.012 * self.scale;
        let mut min_v = Vec3::splat(f32::INFINITY);
        let mut max_v = Vec3::splat(f32::NEG_INFINITY);
        let mut found = false;
        for &p in &mesh.positions[start..end] {
            if p.is_finite() && p.z >= front_cut && p.x.abs() <= x_cut {
                min_v = min_v.min(p);
                max_v = max_v.max(p);
                found = true;
            }
        }
        if !found {
            for &p in &mesh.positions[start..end] {
                if p.is_finite() {
                    min_v = min_v.min(p);
                    max_v = max_v.max(p);
                }
            }
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            (min_v, max_v)
        }
    }
}

struct ArchSpec {
    center_y: f32,
    center_z: f32,
    rx: f32,
    rz: f32,
    half_thick: f32,
    crown_bulge: f32,
    half_h: f32,
    is_upper: bool,
    sc: f32,
}

/// Appends one closed, watertight curved dental horseshoe with subtle tooth-crown
/// scalloping and gum-pink root band.
fn build_dental_arch(
    spec: ArchSpec,
    positions: &mut Vec<Vec3>,
    colors: &mut Vec<[f32; 3]>,
    indices: &mut Vec<u32>,
) {
    let base_v = positions.len() as u32;
    let phi_max = 1.48f32;
    // 12 crowns spanning the curved horseshoe (central incisors through molars).
    let teeth_count = 12.0f32;

    let mut ring_centers = [Vec3::ZERO; ARCH_SEGS + 1];

    for i in 0..=ARCH_SEGS {
        let u = i as f32 / ARCH_SEGS as f32;
        let phi = (u * 2.0 - 1.0) * phi_max;
        let sp = phi.sin();
        let cp = phi.cos();

        let center = vec3(spec.rx * sp, spec.center_y, spec.center_z + spec.rz * cp);
        ring_centers[i] = center;

        let tangent = vec3(spec.rx * cp, 0.0, -spec.rz * sp)
            .try_normalize()
            .unwrap_or(Vec3::X);
        // Right-handed (T, U, N_out) with T × U = N_out pointing outward from the arch.
        let n_out = tangent.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::Z);

        // Smooth tooth-crown wave: +1 at crown center, 0 at inter-dental groove.
        let tooth_phase = core::f32::consts::PI * teeth_count * u;
        let crown_wave = tooth_phase.sin().abs();
        let crown_round = crown_wave.powf(0.55);
        // Gently taller central incisors, slightly sharper canines near |u-0.5| ≈ 0.25.
        let front_factor = 1.0 - 0.16 * (phi.abs() / phi_max).powf(1.6);

        // Taper thickness/height cleanly near the rear molars.
        let end_taper = 1.0 - 0.22 * smoothstep(0.78, 1.0, (u * 2.0 - 1.0).abs());

        for j in 0..ARCH_SECT {
            let theta = core::f32::consts::TAU * (j as f32 / ARCH_SECT as f32);
            let ct = theta.cos();
            let st = theta.sin();

            // Determine gum vs enamel side (upper: +Y is gum, -Y is biting edge).
            let gum_axis = if spec.is_upper { st } else { -st };
            let is_gum = smoothstep(0.18, 0.56, gum_axis);
            let is_bite_edge = smoothstep(0.15, 0.90, -gum_axis);
            let is_labial = smoothstep(-0.1, 0.65, ct);

            // Crown scalloping along the biting edge and subtle labial enamel bulge.
            let notch_lift = (1.0 - crown_round) * 0.0010 * spec.sc * is_bite_edge * is_labial;
            let y_sign = if spec.is_upper { 1.0 } else { -1.0 };
            let local_y = st * spec.half_h * front_factor * end_taper + y_sign * notch_lift;

            let bulge = spec.crown_bulge * crown_round * is_labial * (1.0 - 0.4 * is_gum);
            let local_n = ct * (spec.half_thick * end_taper) + bulge * ct.max(0.0);

            positions.push(center + n_out * local_n + Vec3::Y * local_y);

            let tooth_col = lerp3(
                ENAMEL_CREVICE_RGB,
                ENAMEL_RGB,
                0.35 + 0.65 * crown_round,
            );
            // Slightly brighter incisal edge vs warmer neck near gumline.
            let enamel_shaded = lerp3(
                [tooth_col[0] * 0.92, tooth_col[1] * 0.90, tooth_col[2] * 0.88],
                tooth_col,
                1.0 - 0.35 * smoothstep(-0.1, 0.3, gum_axis),
            );
            colors.push(lerp3(enamel_shaded, GUM_RGB, is_gum));
        }
    }

    append_capped_tube_indices(
        base_v,
        ARCH_SEGS,
        ARCH_SECT,
        ring_centers[0],
        ring_centers[ARCH_SEGS],
        GUM_RGB,
        positions,
        colors,
        indices,
    );
}

/// Appends the watertight dark recessed oral palate / back-wall hood behind both arches.
/// Returns per-vertex jaw-follow weights (`0.0` palate roof .. `1.0` mouth floor).
fn build_oral_hood(
    mc: Vec3,
    mouth_hw: f32,
    front_center_z: f32,
    sc: f32,
    positions: &mut Vec<Vec3>,
    colors: &mut Vec<[f32; 3]>,
    indices: &mut Vec<u32>,
) -> Vec<f32> {
    let base_v = positions.len() as u32;
    let half_w = mouth_hw * 0.98;
    let half_h = 0.0155 * sc;
    let center_y = mc.y - 0.0010 * sc;
    let half_depth = 0.0075 * sc;
    let center_z = front_center_z - half_depth;

    let mut jaw_weights = Vec::with_capacity((HOOD_SEGS + 1) * HOOD_SECT + 2);
    let mut ring_centers = [Vec3::ZERO; HOOD_SEGS + 1];

    for i in 0..=HOOD_SEGS {
        let u = i as f32 / HOOD_SEGS as f32;
        let s = u * 2.0 - 1.0; // -1 (right) .. +1 (left)
        let x = s * half_w;
        // Gently wrap backward toward the inner cheeks so corners never poke through skin.
        let z_bow = -0.0105 * sc * s * s;
        let h_taper = 1.0 - 0.30 * s * s;
        let center = vec3(x, center_y, center_z + z_bow);
        ring_centers[i] = center;

        for j in 0..HOOD_SECT {
            let theta = core::f32::consts::TAU * (j as f32 / HOOD_SECT as f32);
            let ct = theta.cos();
            let st = theta.sin();

            // T = +X, U = +Y => N_out = T × U = +Z (front face normals look out through lips!).
            let p = center + Vec3::Z * (ct * half_depth) + Vec3::Y * (st * half_h * h_taper);
            positions.push(p);

            // Darker toward the posterior wall (-Z) and center throat.
            let depth_shade = smoothstep(-0.6, 0.8, -ct);
            let col = lerp3(PALATE_DARK_RGB, THROAT_DEEP_RGB, depth_shade);
            colors.push(col);

            let jw = smoothstep(mc.y + 0.0040 * sc, mc.y - 0.0045 * sc, p.y).max(0.35);
            jaw_weights.push(jw);
        }
    }

    append_capped_tube_indices(
        base_v,
        HOOD_SEGS,
        HOOD_SECT,
        ring_centers[0],
        ring_centers[HOOD_SEGS],
        THROAT_DEEP_RGB,
        positions,
        colors,
        indices,
    );
    // Start and end caps sit at midline corners (`s = ±1`) and follow jaw halfway.
    let cap_jw = smoothstep(mc.y + 0.0055 * sc, mc.y - 0.0075 * sc, center_y);
    jaw_weights.push(cap_jw);
    jaw_weights.push(cap_jw);

    jaw_weights
}

/// Appends the articulated watertight fleshy tongue capsule/spatula.
/// Returns precomputed per-vertex `(out_weights, side_weights, up_weights)`.
fn build_tongue(
    pivot: Vec3,
    length: f32,
    sc: f32,
    positions: &mut Vec<Vec3>,
    colors: &mut Vec<[f32; 3]>,
    indices: &mut Vec<u32>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let base_v = positions.len() as u32;
    let total = (TONGUE_SEGS + 1) * TONGUE_SECT + 2;
    let mut out_w = Vec::with_capacity(total);
    let mut side_w = Vec::with_capacity(total);
    let mut up_w = Vec::with_capacity(total);
    let mut ring_centers = [Vec3::ZERO; TONGUE_SEGS + 1];

    for i in 0..=TONGUE_SEGS {
        let u = i as f32 / TONGUE_SEGS as f32;
        let z = pivot.z + u * length;
        // Slight downward arch near the tip so the tongue clears upper incisors cleanly.
        let y_arch = (u * core::f32::consts::PI).sin() * 0.0012 * sc - u * u * 0.0008 * sc;
        let center = vec3(pivot.x, pivot.y + y_arch, z);
        ring_centers[i] = center;

        // Rounded anatomical spatula profile: narrow root, full blade, softly rounded tip.
        let tip_round = (1.0 - smoothstep(0.76, 1.0, u)).max(0.18).sqrt();
        let root_round = 0.38 + 0.62 * smoothstep(0.0, 0.22, u);
        let half_w = 0.0110 * sc * root_round * (0.90 + 0.16 * (u * core::f32::consts::PI).sin()) * tip_round;
        let half_h = 0.0044 * sc * root_round * (1.0 - 0.34 * u) * tip_round;

        let ow = smoothstep(0.0, 0.32, u);
        let sw = u.powf(1.25);
        let uw = u.powf(1.15);

        for j in 0..TONGUE_SECT {
            let theta = core::f32::consts::TAU * (j as f32 / TONGUE_SECT as f32);
            let ct = theta.cos();
            let st = theta.sin();

            // T = +Z, U = +Y => N_out = T × U = -X (exact outward CCW winding!).
            let dorsal_groove = if st > 0.25 {
                let mid = 1.0 - ct.abs();
                -0.0006 * sc * mid * mid * st * (1.0 - 0.5 * u)
            } else {
                0.0
            };
            let local_x = -ct * half_w;
            let local_y = st * half_h + dorsal_groove;
            positions.push(center + vec3(local_x, local_y, 0.0));

            let col = if u < 0.45 {
                lerp3(TONGUE_ROOT_RGB, TONGUE_RGB, u / 0.45)
            } else {
                lerp3(TONGUE_RGB, TONGUE_TIP_RGB, (u - 0.45) / 0.55)
            };
            colors.push(col);
            out_w.push(ow);
            side_w.push(sw);
            up_w.push(uw);
        }
    }

    append_capped_tube_indices(
        base_v,
        TONGUE_SEGS,
        TONGUE_SECT,
        ring_centers[0],
        ring_centers[TONGUE_SEGS],
        TONGUE_ROOT_RGB,
        positions,
        colors,
        indices,
    );
    // Start cap color matches tongue root; replace end cap color with tip shade.
    if let Some(tip_col) = colors.last_mut() {
        *tip_col = TONGUE_TIP_RGB;
    }
    out_w.push(0.0);
    side_w.push(0.0);
    up_w.push(0.0);
    out_w.push(1.0);
    side_w.push(1.0);
    up_w.push(1.0);

    (out_w, side_w, up_w)
}

/// Closes a lofted ring strip of `(segs + 1) × sect` vertices with outward CCW
/// quad walls and two pole-fan end caps (`boundary_edges == 0 && non_manifold_edges == 0`).
#[allow(clippy::too_many_arguments)]
fn append_capped_tube_indices(
    base_v: u32,
    segs: usize,
    sect: usize,
    cap_start_pos: Vec3,
    cap_end_pos: Vec3,
    cap_color: [f32; 3],
    positions: &mut Vec<Vec3>,
    colors: &mut Vec<[f32; 3]>,
    indices: &mut Vec<u32>,
) {
    let ring_v = |i: usize, j: usize| -> u32 { base_v + (i * sect + (j % sect)) as u32 };

    // Outward CCW side quads (T × U = N_out).
    for i in 0..segs {
        for j in 0..sect {
            let a = ring_v(i, j);
            let b = ring_v(i + 1, j);
            let c = ring_v(i + 1, j + 1);
            let d = ring_v(i, j + 1);
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let cap_start = positions.len() as u32;
    positions.push(cap_start_pos);
    colors.push(cap_color);

    let cap_end = positions.len() as u32;
    positions.push(cap_end_pos);
    colors.push(cap_color);

    // Start cap (normal -T).
    for j in 0..sect {
        indices.extend_from_slice(&[cap_start, ring_v(0, j), ring_v(0, j + 1)]);
    }
    // End cap (normal +T).
    for j in 0..sect {
        indices.extend_from_slice(&[cap_end, ring_v(segs, j + 1), ring_v(segs, j)]);
    }
}

fn recompute_normals_range(
    positions: &[Vec3],
    indices: &[u32],
    vert_range: Range<usize>,
    normals: &mut [Vec3],
) {
    recompute_normals_subset(positions, indices, vert_range, normals);
}

fn recompute_normals_subset(
    positions: &[Vec3],
    indices: &[u32],
    vert_range: Range<usize>,
    normals: &mut [Vec3],
) {
    for n in &mut normals[vert_range.clone()] {
        *n = Vec3::ZERO;
    }
    for tri in indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn_ = (positions[ib] - positions[ia]).cross(positions[ic] - positions[ia]);
        if vert_range.contains(&ia) {
            normals[ia] += fn_;
        }
        if vert_range.contains(&ib) {
            normals[ib] += fn_;
        }
        if vert_range.contains(&ic) {
            normals[ic] += fn_;
        }
    }
    for n in &mut normals[vert_range] {
        *n = n.try_normalize().unwrap_or(Vec3::Z);
    }
}

fn compute_manifold_stats(indices: &[u32]) -> (usize, usize) {
    use std::collections::HashMap;
    let mut counts: HashMap<(u32, u32), usize> = HashMap::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in edges {
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let boundary = counts.values().filter(|&&c| c == 1).count();
    let non_manifold = counts.values().filter(|&&c| c > 2).count();
    (boundary, non_manifold)
}

#[inline]
fn sanitize_01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn sanitize_sym(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let u = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}
