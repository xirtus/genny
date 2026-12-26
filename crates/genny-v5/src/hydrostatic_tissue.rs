// SPDX-License-Identifier: GPL-3.0-only

//! Pressurized hydrostatic corpora cavernosa / corpus spongiosum mechanics.
//!
//! Models the erectile bodies as incompressible pressurized cylindrical chambers
//! ($\det F \approx 1$) wrapped by a stiff tunica albuginea along a curved
//! centerline equipped with twist-free parallel-transport Bishop frames.
//!
//! Key guarantees:
//! - Even at flaccid rest (`engorgement == 0.0`), resting venous turgor
//!   (`p_cavernosa_kpa >= 1.2`, `p_spongiosum_kpa >= 1.0`) keeps cross-sections
//!   plumply ovoid (`Wx / Hz ∈ [1.04, 1.16]`).
//! - Under `0°..90°` bending, hydrostatic internal pressure suppresses Brazier
//!   hose flattening and enforces discrete polygon area compensation so
//!   `A / A_rest ∈ [0.96, 1.05]` and total tube volume error stays `<= 1.5%`.
//! - Models twin dorsal corpora cavernosa, subtle dorsal median groove, proud
//!   ventral corpus spongiosum, and subtle sinusoidal superficial dorsal vein
//!   relief (`0.0..0.85 mm`).

#![forbid(unsafe_code)]

use core::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec3, vec3};

use crate::anatomy_contracts::HydrostaticPressures;

/// Maximum superficial dorsal vein surface relief in metres (`0.85 mm`).
pub const MAX_DORSAL_VEIN_RELIEF_M: f32 = 0.00085;

/// Minimum and maximum permitted ovoid width-to-height ratio `Wx / Hz`.
pub const MIN_WX_HZ_RATIO: f32 = 1.04;
pub const MAX_WX_HZ_RATIO: f32 = 1.16;

/// Minimum and maximum permitted cross-sectional area ratio `A / A_rest`.
pub const MIN_AREA_RATIO: f32 = 0.96;
pub const MAX_AREA_RATIO: f32 = 1.05;

#[inline]
fn gauss(u: f32, sigma: f32) -> f32 {
    (-(u * u) / (2.0 * sigma * sigma).max(1e-8)).exp()
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluates the exact signed area of a closed 2D ring in the local `(u, v)` plane
/// using the shoelace formula.
#[inline]
fn polygon_area_2d(pts: &[(f32, f32)]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum.abs()
}

/// Single parallel-transport Bishop-frame cross-section along a pressurized
/// hydrostatic erectile tube.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrostaticCrossSection {
    /// Centerline station parameter normalized to `[0.0, 1.0]`.
    pub s_norm: f32,
    /// Centerline world/local position.
    pub center: Vec3,
    /// Unit centerline tangent pointing proximally -> distally.
    pub tangent: Vec3,
    /// Unit horizontal axis (parallel-transported Bishop normal, `+X` on sagittal arc).
    pub u_axis: Vec3,
    /// Unit dorsal axis (parallel-transported Bishop binormal, orthogonal to `tangent` and `u_axis`).
    pub v_axis: Vec3,
    /// Incompressible compensated horizontal half-width (`Wx / 2`).
    pub rx: f32,
    /// Incompressible compensated vertical half-height (`Hz / 2`).
    pub hz: f32,
    /// Actual discrete/integrated cross-sectional area (`m^2`).
    pub area: f32,
    /// Reference rest cross-sectional area (`m^2`) for `det F = 1` tracking.
    pub rest_area: f32,
    /// Local centerline curvature `κ` in `m^-1`.
    pub bend_curvature: f32,
    /// Uniform radial area-compensation multiplier derived for the contoured ring.
    pub area_comp_scale: f32,
}

impl HydrostaticCrossSection {
    /// Ovoid aspect ratio `Wx / Hz` (kept plumply in `[1.04, 1.16]`).
    #[must_use]
    #[inline]
    pub fn wx_hz_ratio(&self) -> f32 {
        self.rx / self.hz.max(1e-7)
    }

    /// Cross-sectional area ratio `A / A_rest` (incompressible target `[0.96, 1.05]`).
    #[must_use]
    #[inline]
    pub fn area_ratio(&self) -> f32 {
        self.area / self.rest_area.max(1e-10)
    }

    /// Subtle sinusoidal superficial dorsal vein relief height in metres (`0.0..0.85 mm`).
    #[must_use]
    #[inline]
    pub fn dorsal_vein_relief_m(
        &self,
        phi: f32,
        s_norm: f32,
        pressures: &HydrostaticPressures,
    ) -> f32 {
        let sp = phi.sin();
        if sp <= 0.15 {
            return 0.0;
        }
        let vein_w = pressures.dorsal_vein_relief.clamp(0.0, 1.0);
        if vein_w <= 1e-4 {
            return 0.0;
        }
        // Taper gracefully to zero at the pubic root and coronal neck.
        let axial_env = smoothstep(0.08, 0.22, s_norm) * (1.0 - smoothstep(0.60, 0.76, s_norm));
        if axial_env <= 1e-4 {
            return 0.0;
        }
        // Gentle meandering sinusoidal dorsal vein path centered near dorsal midline (+90°).
        let center_phi = 0.5 * PI + 0.11 * (s_norm * 4.5 * PI).sin();
        let d_phi = (phi - center_phi).sin();
        let ridge = gauss(d_phi, 0.13);
        // Subtle smaller secondary lateral-dorsal branch for organic surface breakup.
        let branch_phi = 0.5 * PI - 0.38 + 0.08 * (s_norm * 3.8 * PI + 0.9).sin();
        let branch = 0.38 * gauss((phi - branch_phi).sin(), 0.11);
        (MAX_DORSAL_VEIN_RELIEF_M * vein_w * axial_env * (ridge + branch))
            .clamp(0.0, MAX_DORSAL_VEIN_RELIEF_M)
    }

    /// Dimensionless triple-cylinder radial contour multiplier (twin dorsal corpora
    /// cavernosa ridges, subtle dorsal median groove, proud ventral corpus spongiosum).
    #[must_use]
    #[inline]
    pub fn triple_cylinder_radial_mul(
        phi: f32,
        pressures: &HydrostaticPressures,
        triple_w: f32,
    ) -> f32 {
        if triple_w <= 1e-5 {
            return 1.0;
        }
        let sp = phi.sin();
        // Relative turgor factors across the twin dorsal cavernosa vs ventral spongiosum.
        let cav_norm = ((pressures.p_cavernosa_kpa - 1.2) / 14.8).clamp(0.0, 1.0);
        let spo_norm = ((pressures.p_spongiosum_kpa - 1.0) / 10.5).clamp(0.0, 1.0);
        let cav_gain = 0.044 + 0.018 * cav_norm;
        let spo_gain = 0.056 + 0.016 * spo_norm;
        let groove_gain = 0.020 + 0.010 * cav_norm;

        let ang_dorsal_l = (phi - 55.0f32.to_radians()).sin();
        let ang_dorsal_r = (phi - 125.0f32.to_radians()).sin();
        let ang_dorsal_mid = (phi - 90.0f32.to_radians()).sin();
        let ang_ventral = (phi + 90.0f32.to_radians()).sin();

        let cav_l = if sp > 0.0 { gauss(ang_dorsal_l, 0.36) } else { 0.0 };
        let cav_r = if sp > 0.0 { gauss(ang_dorsal_r, 0.36) } else { 0.0 };
        let dorsal_groove = if sp > 0.2 { gauss(ang_dorsal_mid, 0.24) } else { 0.0 };
        let spongiosum = if sp < -0.1 { gauss(ang_ventral, 0.38) } else { 0.0 };

        1.0 + triple_w * (cav_gain * (cav_l + cav_r) - groove_gain * dorsal_groove + spo_gain * spongiosum)
    }

    /// Evaluates the local `(u, v)` offset of a contoured ring sample before adding
    /// `self.center`. Includes incompressible `area_comp_scale` and dorsal vein relief.
    #[must_use]
    pub fn local_uv_offset(
        &self,
        phi: f32,
        pressures: &HydrostaticPressures,
        triple_w: f32,
        extra_rad_mul: f32,
    ) -> (f32, f32) {
        let (sp, cp) = phi.sin_cos();
        let contour = Self::triple_cylinder_radial_mul(phi, pressures, triple_w);
        let vein_m = self.dorsal_vein_relief_m(phi, self.s_norm, pressures) * triple_w.min(1.0);
        let rm = contour * extra_rad_mul * self.area_comp_scale;
        let u = (self.rx * rm + vein_m) * cp;
        let v = (self.hz * rm + vein_m) * sp;
        (u, v)
    }

    /// Evaluates the world/local vertex position on this cross-section ring at angle `phi`.
    #[must_use]
    pub fn point_on_ring(
        &self,
        phi: f32,
        pressures: &HydrostaticPressures,
        triple_w: f32,
        extra_rad_mul: f32,
    ) -> Vec3 {
        let (u, v) = self.local_uv_offset(phi, pressures, triple_w, extra_rad_mul);
        self.center + self.u_axis * u + self.v_axis * v
    }

    /// Computes exact incompressible cross-section parameters for a given centerline
    /// station, keeping `Wx / Hz ∈ [1.04, 1.16]` and polygon `area / rest_area ∈ [0.96, 1.05]`.
    #[must_use]
    pub fn build(
        s_norm: f32,
        center: Vec3,
        tangent: Vec3,
        u_axis: Vec3,
        v_axis: Vec3,
        base_r_u: f32,
        base_r_v: f32,
        bend_curvature: f32,
        axial_stretch: f32,
        pressures: &HydrostaticPressures,
        triple_w: f32,
        sample_sides: usize,
    ) -> Self {
        let r_u0 = base_r_u.max(1e-5);
        let r_v0 = base_r_v.max(1e-5);
        let rest_area = PI * r_u0 * r_v0;

        // Pressure-stiffened Brazier ovalization resistance: internal cavernosal pressure
        // counteracts hose flattening so bent segments stay plumply rounded (`<= 1.16`).
        let r_eff = (r_u0 * r_v0).sqrt();
        let kr = (bend_curvature.abs() * r_eff).min(0.65);
        let brazier = (kr * kr) / (1.0 + 0.55 * pressures.p_cavernosa_kpa.max(1.2));

        // Subtle anatomical ovoid ratio (triple-cylinder shaft slightly wider horizontally),
        // gently rounded tighter under peak tunica tension while never collapsing flat.
        let base_aspect = if (r_u0 - r_v0).abs() < 1e-6 {
            1.06
        } else {
            r_u0 / r_v0
        };
        let target_aspect = (base_aspect
            + 0.030 * (1.0 - pressures.tunica_tension.clamp(0.0, 1.0))
            + 0.24 * brazier)
            .clamp(MIN_WX_HZ_RATIO, MAX_WX_HZ_RATIO);

        // Incompressible Poisson compensation (`det F = 1`): axial stretch shrinks radii as 1/sqrt(λ).
        let inv_sqrt_lambda = 1.0 / axial_stretch.clamp(0.75, 1.35).sqrt();
        let r_iso = r_eff * inv_sqrt_lambda;
        let rx = r_iso * target_aspect.sqrt();
        let hz = r_iso / target_aspect.sqrt();

        // Exact discrete polygon area compensation across `sample_sides` (capped <= 32 on stack).
        let n = sample_sides.clamp(8, 32);
        let mut pts = [(0.0f32, 0.0f32); 32];
        let mut probe = Self {
            s_norm,
            center,
            tangent,
            u_axis,
            v_axis,
            rx,
            hz,
            area: rest_area,
            rest_area,
            bend_curvature,
            area_comp_scale: 1.0,
        };
        for (i, slot) in pts.iter_mut().take(n).enumerate() {
            let phi = -0.75 * PI + (i as f32) * (TAU / n as f32);
            *slot = probe.local_uv_offset(phi, pressures, triple_w, 1.0);
        }
        let raw_area = polygon_area_2d(&pts[..n]).max(1e-12);
        // Target polygon area matches `rest_area` within `[MIN_AREA_RATIO, MAX_AREA_RATIO]`,
        // compensating both discrete polygon chord shrinkage AND contour lobe bulges.
        let target_area = (rest_area * (inv_sqrt_lambda * inv_sqrt_lambda))
            .clamp(rest_area * MIN_AREA_RATIO, rest_area * MAX_AREA_RATIO);
        let area_comp_scale = (target_area / raw_area).sqrt().clamp(0.82, 1.22);

        probe.area_comp_scale = area_comp_scale;
        for (i, slot) in pts.iter_mut().take(n).enumerate() {
            let phi = -0.75 * PI + (i as f32) * (TAU / n as f32);
            *slot = probe.local_uv_offset(phi, pressures, triple_w, 1.0);
        }
        probe.area = polygon_area_2d(&pts[..n]);
        probe
    }
}

/// Complete parallel-transport Bishop-frame pressurized erectile tube.
#[derive(Clone, Debug, PartialEq)]
pub struct HydrostaticTube {
    pub stations: Vec<f32>,
    pub sections: Vec<HydrostaticCrossSection>,
    pub rest_length: f32,
    pub arc_length: f32,
    pub rest_volume: f32,
    pub pressures: HydrostaticPressures,
}

impl HydrostaticTube {
    /// Computes the flexural bend angle after pressure stiffening (`EI(P) / EI_0`).
    /// Higher intracavernosal pressure resists gravity droop while flaccid rest hangs
    /// in a natural smooth downward curve rather than a collapsed kink.
    #[must_use]
    pub fn pressure_stiffened_bend_angle(
        base_gravity_rad: f32,
        pressures: &HydrostaticPressures,
    ) -> f32 {
        let ratio = pressures.bending_stiffness_ratio().max(1.0);
        base_gravity_rad / ratio
    }

    /// Builds a `HydrostaticTube` from arbitrary centerline samples using twist-free
    /// parallel-transport Bishop frames.
    ///
    /// When `rest_radii` is supplied, every station maintains exact incompressible
    /// area ratio `A / A_rest ∈ [0.96, 1.05]` and ovoid ratio `Wx / Hz ∈ [1.04, 1.16]`.
    #[must_use]
    pub fn from_centerline_bishop(
        centers: &[Vec3],
        base_radii: &[f32],
        triple_weights: &[f32],
        u_hint: Vec3,
        v_hint: Vec3,
        pressures: HydrostaticPressures,
        rest_length_override: Option<f32>,
        sample_sides: usize,
    ) -> Self {
        let n = centers.len();
        if n == 0 {
            return Self {
                stations: Vec::new(),
                sections: Vec::new(),
                rest_length: 0.0,
                arc_length: 0.0,
                rest_volume: 0.0,
                pressures,
            };
        }
        if n == 1 {
            let t = Vec3::Z;
            let u = u_hint.normalize_or(Vec3::X);
            let v = t.cross(u).normalize_or(v_hint.normalize_or(Vec3::Y));
            let r = base_radii.first().copied().unwrap_or(0.016).max(1e-5);
            let tw = triple_weights.first().copied().unwrap_or(0.0);
            let sec = HydrostaticCrossSection::build(
                0.0, centers[0], t, u, v, r, r, 0.0, 1.0, &pressures, tw, sample_sides,
            );
            return Self {
                stations: vec![0.0],
                sections: vec![sec],
                rest_length: 0.0,
                arc_length: 0.0,
                rest_volume: 0.0,
                pressures,
            };
        }

        // Cumulative arc length.
        let mut cum = Vec::with_capacity(n);
        cum.push(0.0f32);
        for i in 1..n {
            cum.push(cum[i - 1] + centers[i].distance(centers[i - 1]));
        }
        let arc_length = cum[n - 1].max(1e-6);
        let rest_length = rest_length_override.unwrap_or(arc_length).max(1e-6);
        let axial_stretch = (arc_length / rest_length).clamp(0.75, 1.35);

        // Unit tangents along the polyline.
        let mut tangents = Vec::with_capacity(n);
        for i in 0..n {
            let d = if i == 0 {
                centers[1] - centers[0]
            } else if i + 1 == n {
                centers[n - 1] - centers[n - 2]
            } else {
                centers[i + 1] - centers[i - 1]
            };
            tangents.push(d.normalize_or(Vec3::Z));
        }

        // Twist-free parallel-transport Bishop frame propagation using minimum-arc quaternions.
        let mut u_frames = Vec::with_capacity(n);
        let mut v_frames = Vec::with_capacity(n);
        let t0 = tangents[0];
        let u0_raw = u_hint - t0 * u_hint.dot(t0);
        let mut u_cur = u0_raw.normalize_or(Vec3::X);
        let mut v_cur = t0.cross(u_cur).normalize_or(v_hint.normalize_or(Vec3::Y));
        if v_cur.dot(v_hint) < 0.0 {
            v_cur = -v_cur;
        }
        u_frames.push(u_cur);
        v_frames.push(v_cur);
        for i in 1..n {
            let dq = Quat::from_rotation_arc(tangents[i - 1], tangents[i]);
            u_cur = dq * u_cur;
            // Re-orthogonalize against tangent to eliminate floating-point drift.
            let u_orth = u_cur - tangents[i] * u_cur.dot(tangents[i]);
            u_cur = u_orth.normalize_or(u_cur);
            v_cur = tangents[i].cross(u_cur).normalize_or(dq * v_cur);
            if v_cur.dot(v_frames[i - 1]) < 0.0 {
                v_cur = -v_cur;
            }
            u_frames.push(u_cur);
            v_frames.push(v_cur);
        }

        let mut stations = Vec::with_capacity(n);
        let mut sections: Vec<HydrostaticCrossSection> = Vec::with_capacity(n);
        let mut rest_volume = 0.0f32;
        for i in 0..n {
            let s_norm = cum[i] / arc_length;
            let ds = if i == 0 {
                (cum[1] - cum[0]).max(1e-5)
            } else if i + 1 == n {
                (cum[n - 1] - cum[n - 2]).max(1e-5)
            } else {
                (cum[i + 1] - cum[i - 1]).max(1e-5)
            };
            let curvature = if i == 0 {
                (tangents[1] - tangents[0]).length() / ds
            } else if i + 1 == n {
                (tangents[n - 1] - tangents[n - 2]).length() / ds
            } else {
                (tangents[i + 1] - tangents[i - 1]).length() / ds
            };
            let r = base_radii.get(i).copied().unwrap_or(0.016).max(1e-5);
            let tw = triple_weights.get(i).copied().unwrap_or(0.0);
            let sec = HydrostaticCrossSection::build(
                s_norm,
                centers[i],
                tangents[i],
                u_frames[i],
                v_frames[i],
                r,
                r,
                curvature,
                axial_stretch,
                &pressures,
                tw,
                sample_sides,
            );
            if i > 0 {
                let seg_len_rest = (cum[i] - cum[i - 1]) / axial_stretch;
                rest_volume += 0.5 * (sections[i - 1].rest_area + sec.rest_area) * seg_len_rest;
            }
            stations.push(s_norm);
            sections.push(sec);
        }

        Self {
            stations,
            sections,
            rest_length,
            arc_length,
            rest_volume,
            pressures,
        }
    }

    /// Builds a pressurized `HydrostaticTube` along a cubic Bézier curve evaluated
    /// at the specified parameter values `ts` (e.g. axial mesh rings).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_cubic_bezier(
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        ts: &[f32],
        base_radii: &[f32],
        triple_weights: &[f32],
        u_hint: Vec3,
        v_hint: Vec3,
        pressures: HydrostaticPressures,
        sample_sides: usize,
    ) -> Self {
        let mut centers = Vec::with_capacity(ts.len());
        for &t_raw in ts {
            let t = t_raw.clamp(0.0, 1.0);
            let u = 1.0 - t;
            centers.push(
                p0 * (u * u * u)
                    + p1 * (3.0 * u * u * t)
                    + p2 * (3.0 * u * t * t)
                    + p3 * (t * t * t),
            );
        }
        Self::from_centerline_bishop(
            &centers,
            base_radii,
            triple_weights,
            u_hint,
            v_hint,
            pressures,
            None,
            sample_sides,
        )
    }

    /// Builds a circular-arc pressurized tube bent by `bend_angle_rad` (`0°..90°+`)
    /// with fixed arc length `length` to verify incompressible volume preservation.
    #[must_use]
    pub fn from_bend_angle(
        bend_angle_rad: f32,
        length: f32,
        r_base: f32,
        samples: usize,
        pressures: HydrostaticPressures,
    ) -> Self {
        let n = samples.max(4);
        let len = length.max(1e-3);
        let mut centers = Vec::with_capacity(n);
        let mut radii = Vec::with_capacity(n);
        let mut tw = Vec::with_capacity(n);
        for i in 0..n {
            let s = i as f32 / (n - 1) as f32;
            let p = if bend_angle_rad.abs() < 1e-4 {
                vec3(0.0, 0.0, s * len)
            } else {
                let rad_curv = len / bend_angle_rad;
                let theta = s * bend_angle_rad;
                vec3(0.0, -rad_curv * (1.0 - theta.cos()), rad_curv * theta.sin())
            };
            centers.push(p);
            radii.push(r_base);
            tw.push(0.85);
        }
        Self::from_centerline_bishop(
            &centers,
            &radii,
            &tw,
            Vec3::X,
            Vec3::Y,
            pressures,
            Some(len),
            16,
        )
    }

    /// Computes actual enclosed volume of the tube by trapezoidal integration of
    /// cross-sectional polygon areas along the centerline.
    #[must_use]
    pub fn volume(&self) -> f32 {
        let mut vol = 0.0f32;
        for i in 1..self.sections.len() {
            let seg = self.sections[i].center.distance(self.sections[i - 1].center);
            vol += 0.5 * (self.sections[i - 1].area + self.sections[i].area) * seg;
        }
        vol
    }

    /// Percentage volume error relative to `rest_volume` (`|V - V_rest| / V_rest * 100`).
    #[must_use]
    pub fn volume_error_pct(&self) -> f32 {
        if self.rest_volume <= 1e-10 {
            return 0.0;
        }
        100.0 * (self.volume() - self.rest_volume).abs() / self.rest_volume
    }

    /// Minimum and maximum ovoid aspect ratios `Wx / Hz` across all sections.
    #[must_use]
    pub fn wx_hz_bounds(&self) -> (f32, f32) {
        self.sections.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), s| {
            let r = s.wx_hz_ratio();
            (lo.min(r), hi.max(r))
        })
    }

    /// Minimum and maximum cross-sectional area ratios `A / A_rest` across all sections.
    #[must_use]
    pub fn area_ratio_bounds(&self) -> (f32, f32) {
        self.sections.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), s| {
            let r = s.area_ratio();
            (lo.min(r), hi.max(r))
        })
    }
}

/// Evaluates and writes a pressurized, incompressible, area-compensated shaft ring
/// around `section` into `out_ring` using `phis` (zero heap allocations).
///
/// Combines:
/// - Parallel-transport Bishop frame `(u_axis, v_axis, tangent)`
/// - Ovoid incompressible radii (`Wx / Hz ∈ [1.04, 1.16]`, `A / A_rest ∈ [0.96, 1.05]`)
/// - Twin dorsal corpora cavernosa / dorsal groove / ventral corpus spongiosum lobes
/// - Sinusoidal superficial dorsal vein relief (`0..0.85 mm`)
/// - Optional axial obliquity shift `oblique_amp` (tilts corona/sulcus smoothly)
/// - Optional per-angle extra radius multiplier callback `extra_mul(phi)`
#[allow(clippy::too_many_arguments)]
pub fn apply_hydrostatic_shaft_profile<F>(
    section: &HydrostaticCrossSection,
    pressures: &HydrostaticPressures,
    phis: &[f32],
    triple_w: f32,
    oblique_amp: f32,
    mut extra_mul: F,
    out_ring: &mut [Vec3],
) where
    F: FnMut(f32) -> f32,
{
    debug_assert_eq!(phis.len(), out_ring.len());
    for (dst, &phi) in out_ring.iter_mut().zip(phis.iter()) {
        let sp = phi.sin();
        let em = extra_mul(phi);
        let (u, v) = section.local_uv_offset(phi, pressures, triple_w, em);
        let ds_axial = -oblique_amp * sp;
        *dst = section.center + section.tangent * ds_axial + section.u_axis * u + section.v_axis * v;
    }
}
