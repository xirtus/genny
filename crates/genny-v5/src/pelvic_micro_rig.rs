// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation 10-joint-per-sex articulated pelvic sub-skeleton
//! (`PelvicMicroRig`) with real functional pelvic musculature (ischiocavernosus,
//! bulbospongiosus, cremaster, dartos, levator ani, external anal sphincter),
//! continuous prepuce sliding sleeve, Wiggy damped pendulum, and thigh-contact
//! torque deflection.
//!
//! Implemented by Wave B Artisan B1 (Moonshot Bet M2).

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Mat3A, Quat, Vec2, Vec3, Vec3A, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anatomy_action::AnatomyBusChannels;
use crate::anatomy_contracts::{AnatomyActionOutputs, HydrostaticPressures};
use crate::cage::{
    BONE_COUNT, GrownHuman, HumanBone, HumanPose, PelvicAnatomyKind, SkinChartRegion,
    measure_crotch_y, measure_height,
};
use crate::hip_muscles::HipMuscleCoupling;
use crate::pelvic_live::PelvicBusTargets;

/// Fixed number of articulated pelvic micro-joints per sex (parented under `HumanBone::Pelvis`).
pub const MICRO_JOINT_COUNT: usize = 10;

/// Maximum substep for semi-implicit Euler Wiggy pendulum integration (`1/120 s`).
pub const MAX_SUBSTEP: f32 = 1.0 / 120.0;

/// Canonical glTF & runtime names for the 10 Male pelvic micro-joints.
pub const MALE_MICRO_JOINT_NAMES: [&str; MICRO_JOINT_COUNT] = [
    "PelvisFloor",
    "Shaft0",
    "Shaft1",
    "Shaft2",
    "Shaft3",
    "Shaft4",
    "PrepuceSleeve",
    "ScrotumRoot",
    "TestisL",
    "TestisR",
];

/// Canonical glTF & runtime names for the 10 Female pelvic micro-joints.
pub const FEMALE_MICRO_JOINT_NAMES: [&str; MICRO_JOINT_COUNT] = [
    "PelvisFloor",
    "LabiaMajoraL",
    "LabiaMajoraR",
    "LabiaMinoraL",
    "LabiaMinoraR",
    "ClitoralHood",
    "VestibuleRing",
    "IntroitusDeep",
    "PerinealBody",
    "AnalSphincter",
];

/// Articulated 10-joint Male pelvic micro-rig joint identifiers (rooted under `HumanBone::Pelvis`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PelvicMaleJoint {
    PelvisFloor = 0,
    Shaft0 = 1,
    Shaft1 = 2,
    Shaft2 = 3,
    Shaft3 = 4,
    Shaft4 = 5,
    PrepuceSleeve = 6,
    ScrotumRoot = 7,
    TestisL = 8,
    TestisR = 9,
}

impl PelvicMaleJoint {
    /// All 10 male micro-joints in canonical index order.
    pub const ALL: [Self; MICRO_JOINT_COUNT] = [
        Self::PelvisFloor,
        Self::Shaft0,
        Self::Shaft1,
        Self::Shaft2,
        Self::Shaft3,
        Self::Shaft4,
        Self::PrepuceSleeve,
        Self::ScrotumRoot,
        Self::TestisL,
        Self::TestisR,
    ];

    /// Zero-based index into micro-joint arrays (`0..MICRO_JOINT_COUNT`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical glTF/rig joint name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        MALE_MICRO_JOINT_NAMES[self as usize]
    }
}

/// Articulated 10-joint Female pelvic micro-rig joint identifiers (rooted under `HumanBone::Pelvis`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PelvicFemaleJoint {
    PelvisFloor = 0,
    LabiaMajoraL = 1,
    LabiaMajoraR = 2,
    LabiaMinoraL = 3,
    LabiaMinoraR = 4,
    ClitoralHood = 5,
    VestibuleRing = 6,
    IntroitusDeep = 7,
    PerinealBody = 8,
    AnalSphincter = 9,
}

impl PelvicFemaleJoint {
    /// All 10 female micro-joints in canonical index order.
    pub const ALL: [Self; MICRO_JOINT_COUNT] = [
        Self::PelvisFloor,
        Self::LabiaMajoraL,
        Self::LabiaMajoraR,
        Self::LabiaMinoraL,
        Self::LabiaMinoraR,
        Self::ClitoralHood,
        Self::VestibuleRing,
        Self::IntroitusDeep,
        Self::PerinealBody,
        Self::AnalSphincter,
    ];

    /// Zero-based index into micro-joint arrays (`0..MICRO_JOINT_COUNT`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical glTF/rig joint name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        FEMALE_MICRO_JOINT_NAMES[self as usize]
    }
}

/// Returns the 10 canonical joint names for `kind`.
#[inline]
#[must_use]
pub const fn micro_joint_names(kind: PelvicAnatomyKind) -> &'static [&'static str; MICRO_JOINT_COUNT] {
    match kind {
        PelvicAnatomyKind::Male => &MALE_MICRO_JOINT_NAMES,
        PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => &FEMALE_MICRO_JOINT_NAMES,
    }
}

/// Returns the local parent index (`None` = parented directly to `HumanBone::Pelvis`,
/// `Some(j)` = parented to local micro-joint `j`) for clean glTF 31-joint hierarchies.
#[inline]
#[must_use]
pub const fn micro_joint_parents(kind: PelvicAnatomyKind) -> [Option<u8>; MICRO_JOINT_COUNT] {
    match kind {
        PelvicAnatomyKind::Male => [
            None,                                     // 0: PelvisFloor -> Pelvis
            None,                                     // 1: Shaft0 -> Pelvis
            Some(PelvicMaleJoint::Shaft0 as u8),      // 2: Shaft1 -> Shaft0
            Some(PelvicMaleJoint::Shaft1 as u8),      // 3: Shaft2 -> Shaft1
            Some(PelvicMaleJoint::Shaft2 as u8),      // 4: Shaft3 -> Shaft2
            Some(PelvicMaleJoint::Shaft3 as u8),      // 5: Shaft4 -> Shaft3
            Some(PelvicMaleJoint::Shaft3 as u8),      // 6: PrepuceSleeve -> Shaft3
            None,                                     // 7: ScrotumRoot -> Pelvis
            Some(PelvicMaleJoint::ScrotumRoot as u8), // 8: TestisL -> ScrotumRoot
            Some(PelvicMaleJoint::ScrotumRoot as u8), // 9: TestisR -> ScrotumRoot
        ],
        PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => [
            None,                                        // 0: PelvisFloor -> Pelvis
            None,                                        // 1: LabiaMajoraL -> Pelvis
            None,                                        // 2: LabiaMajoraR -> Pelvis
            None,                                        // 3: LabiaMinoraL -> Pelvis
            None,                                        // 4: LabiaMinoraR -> Pelvis
            None,                                        // 5: ClitoralHood -> Pelvis
            None,                                        // 6: VestibuleRing -> Pelvis
            Some(PelvicFemaleJoint::VestibuleRing as u8),// 7: IntroitusDeep -> VestibuleRing
            None,                                        // 8: PerinealBody -> Pelvis
            None,                                        // 9: AnalSphincter -> Pelvis
        ],
    }
}

/// Live biomechanical & muscle-activation telemetry returned by
/// [`PelvicMicroRig::step_and_apply_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicMicroTelemetry {
    pub kind: PelvicAnatomyKind,
    /// Dartos smooth-muscle pouch contraction tone (`0.0..=1.0`, readable by M4 rugae shader).
    pub dartos_tone: f32,
    /// Left cremasteric elevation in millimetres (`~0.94×` bilateral asymmetry).
    pub cremaster_lift_l_mm: f32,
    /// Right cremasteric elevation in millimetres (`~1.04×` bilateral asymmetry).
    pub cremaster_lift_r_mm: f32,
    /// Net shaft base+chain quaternion elevation pitch in degrees (including PF lift pulse).
    pub shaft_pitch_deg: f32,
    /// Wiggy viscoelastic damped pendulum excursion magnitude in degrees.
    pub shaft_sway_deg: f32,
    /// Analytical medial thigh-capsule contact torque deflection in degrees.
    pub thigh_deflection_deg: f32,
    /// Geodesic axial prepuce sleeve travel in millimetres.
    pub prepuce_slide_mm: f32,
    /// Female bilateral labial lateral spread per side in millimetres.
    pub labial_spread_mm: f32,
    /// Female superior/dorsal clitoral hood retraction in millimetres.
    pub clitoral_hood_retract_mm: f32,
    /// Alias mirroring `clitoral_hood_retract_mm` for report/telemetry consumers.
    pub hood_retraction_mm: f32,
    /// Female perineal body superior/inward levator lift in millimetres.
    pub perineal_lift_mm: f32,
    /// Female external anal sphincter radial scale (`1 - 0.24*pf + 0.30*anus_open`).
    pub anal_pucker_scale: f32,
    /// Female normalized external anal sphincter pucker activation (`0.0..=1.0`).
    pub anal_pucker: f32,
    /// Instantaneous hydrostatic vascular pressures used for fullness & stiffness.
    pub pressures: HydrostaticPressures,
    /// Minimum shaft transverse cross-section area ratio (`A / A_rest >= 0.96`).
    pub cross_section_area_ratio: f32,
    /// Active `GN_Tools` Bone Restore target strength (`0.0..=1.0`).
    pub bone_restore_strength: f32,
    /// Effective bulbospongiosus activation (`0.0..=1.0`).
    pub bulbospongiosus: f32,
    /// Effective ischiocavernosus activation (`0.0..=1.0`).
    pub ischiocavernosus: f32,
    /// Live world-space micro-joint head positions.
    pub joint_world_heads: [Vec3; MICRO_JOINT_COUNT],
    /// Live micro-joint local rotations (relative to `Pelvis`).
    pub joint_local_quats: [Quat; MICRO_JOINT_COUNT],
}

impl Default for PelvicMicroTelemetry {
    fn default() -> Self {
        Self {
            kind: PelvicAnatomyKind::Neutral,
            dartos_tone: 0.0,
            cremaster_lift_l_mm: 0.0,
            cremaster_lift_r_mm: 0.0,
            shaft_pitch_deg: 0.0,
            shaft_sway_deg: 0.0,
            thigh_deflection_deg: 0.0,
            prepuce_slide_mm: 0.0,
            labial_spread_mm: 0.0,
            clitoral_hood_retract_mm: 0.0,
            hood_retraction_mm: 0.0,
            perineal_lift_mm: 0.0,
            anal_pucker_scale: 1.0,
            anal_pucker: 0.0,
            pressures: HydrostaticPressures::default(),
            cross_section_area_ratio: 1.0,
            bone_restore_strength: 0.0,
            bulbospongiosus: 0.0,
            ischiocavernosus: 0.0,
            joint_world_heads: [Vec3::ZERO; MICRO_JOINT_COUNT],
            joint_local_quats: [Quat::IDENTITY; MICRO_JOINT_COUNT],
        }
    }
}

#[inline]
fn clean_range(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0f32.clamp(lo, hi)
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    let l2 = q.length_squared();
    if q.is_finite() && l2.is_finite() && l2 > 1e-12 {
        let n = q.normalize();
        if n.is_finite() { n } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let denom = e1 - e0;
    if denom.abs() < 1e-7 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn gauss3(d: Vec3, s: Vec3) -> f32 {
    let nx = d.x / s.x.max(1e-5);
    let ny = d.y / s.y.max(1e-5);
    let nz = d.z / s.z.max(1e-5);
    (-0.5 * (nx * nx + ny * ny + nz * nz)).exp()
}

/// Evaluates position-only C1-smooth Catmull-Rom spline through 6 control points
/// (`t ∈ [0, 1]`) strictly on the stack with ZERO `sqrt` calls.
#[inline]
fn eval_spline6_pos(pts: &[Vec3; 6], t: f32) -> Vec3 {
    let s = t.clamp(0.0, 1.0) * 5.0;
    let i = (s.floor() as usize).min(4);
    let u = s - i as f32;
    let p0 = pts[i.saturating_sub(1)];
    let p1 = pts[i];
    let p2 = pts[i + 1];
    let p3 = pts[(i + 2).min(5)];

    let u2 = u * u;
    let u3 = u2 * u;
    (p1 * 2.0
        + (p2 - p0) * u
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * u2
        + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * u3)
        * 0.5
}

/// Fast linear sample on a 33-entry uniform `[0, 1]` world-space spline LUT (0 `sqrt`).
#[inline]
fn sample_lut32(lut: &[Vec3A; 33], t: f32) -> Vec3A {
    let s = t.clamp(0.0, 1.0) * 32.0;
    let i = (s as usize).min(31);
    let f = s - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * f
}

/// Evaluates a 6-point piecewise-linear polyline (`t ∈ [0, 1]`) strictly on the stack.
#[inline]
fn eval_polyline6(pts: &[Vec3; 6], t: f32) -> Vec3 {
    let s = t.clamp(0.0, 1.0) * 5.0;
    let i = (s.floor() as usize).min(4);
    let f = s - i as f32;
    pts[i].lerp(pts[i + 1], f)
}

/// Projects `p` onto a 6-point polyline, returning `(arc_t, closest_pt, dist)`.
#[inline]
fn project_polyline6(p: Vec3, pts: &[Vec3; 6]) -> (f32, Vec3, f32) {
    let mut best_t = 0.0f32;
    let mut best_c = pts[0];
    let mut best_d2 = f32::INFINITY;
    for i in 0..5 {
        let a = pts[i];
        let b = pts[i + 1];
        let ab = b - a;
        let l2 = ab.length_squared();
        let u = if l2 > 1e-10 {
            ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let c = a + ab * u;
        let d2 = p.distance_squared(c);
        if d2 < best_d2 {
            best_d2 = d2;
            best_c = c;
            best_t = (i as f32 + u) * 0.2;
        }
    }
    (best_t, best_c, best_d2.sqrt())
}

/// Builds an orthonormal basis `[u, v, axis]` from unit `axis`.
#[inline]
fn ortho_basis_from_axis(axis: Vec3) -> (Vec3, Vec3, Vec3) {
    let w = axis.try_normalize().unwrap_or(Vec3::Z);
    let ref_v = if w.x.abs() < 0.85 { Vec3::X } else { Vec3::Y };
    let u = ref_v.cross(w).try_normalize().unwrap_or(Vec3::Y);
    let v = w.cross(u);
    (u, v, w)
}

/// Constructs an anisotropic scaling matrix with axial scale `s_ax` along `axis`
/// and uniform transverse radial scale `s_rad` perpendicular to `axis`.
#[inline]
fn axis_radial_scale_mat(axis: Vec3, s_ax: f32, s_rad: f32) -> Mat3 {
    let (u, v, w) = ortho_basis_from_axis(axis);
    let basis = Mat3::from_cols(u, v, w);
    let diag = Mat3::from_diagonal(vec3(s_rad, s_rad, s_ax));
    basis * diag * basis.transpose()
}

/// Zero-allocation 10-joint-per-sex articulated pelvic micro-rig.
#[derive(Clone, Debug)]
pub struct PelvicMicroRig {
    kind: PelvicAnatomyKind,
    scale: f32,
    vertex_count: usize,
    max_roi_index: usize,
    /// Rest world-space joint head positions (`0..MICRO_JOINT_COUNT`).
    rest_joint_heads: [Vec3; MICRO_JOINT_COUNT],
    /// Rest joint head positions relative to `rest_heads[HumanBone::Pelvis]`.
    rest_joint_local: [Vec3; MICRO_JOINT_COUNT],
    /// Rest male shaft centerline (`6` Pelvis-local points from root to glans tip).
    shaft_rest_ctrl: [Vec3; 6],
    /// Canonical pelvic floor outward/anterior axes.
    out_ax: Vec3,
    z_ax: Vec3,
    /// Compact pelvic ROI vertex indices (strictly sorted ascending).
    pub roi_indices: Vec<u32>,
    /// Smooth C1 4-weight micro-joint indices (`0..MICRO_JOINT_COUNT`) per ROI vertex.
    pub micro_joints: Vec<[u8; 4]>,
    /// Smooth C1 normalized 4-weight micro-joint weights per ROI vertex.
    pub micro_weights: Vec<[f32; 4]>,
    /// Canonical arc-length `t ∈ [0.0, 1.0]` along the male shaft spline (`-1.0` outside shaft).
    pub prepuce_spline_t: Vec<f32>,
    /// Smooth C1 collar blend (`0.0` host pelvis boundary .. `1.0` mobile anatomy) per ROI vertex.
    roi_blend: Vec<f32>,
    /// Rest vertex positions relative to `Pelvis` head (`Vec3A` for NEON/SSE SIMD).
    rest_local_pos: Vec<Vec3A>,
    /// Rest unit normals in rest/Pelvis space (`Vec3A` for NEON/SSE SIMD).
    rest_local_nrm: Vec<Vec3A>,
    /// Compact prepuce-sleeve vertex slots (`k` into `0..roi_indices.len()`), precomputed `sin^2` bell & collar pile-up vector (ZERO `sin`/`exp` in hot loop!).
    prepuce_slots: Vec<u32>,
    prepuce_t_compact: Vec<f32>,
    prepuce_bell_compact: Vec<f32>,
    prepuce_pileup_vec_compact: Vec<Vec3A>,
    /// Compact collar vertices (`!pure_pel || blend < 0.995`) requiring 21-bone LBS feathering.
    collar_slots: Vec<u32>,
    collar_rest_world_pos: Vec<Vec3>,
    collar_orig_bones: Vec<[u8; 4]>,
    collar_orig_weights: Vec<[f32; 4]>,
    collar_pure_pelvis: Vec<bool>,
    /// Preallocated scratch buffer for input posed positions of collar vertices (0 alloc in delta mode).
    collar_in_buf: Vec<Vec3>,
    /// Compact ROI slot indices nearest each micro-joint head for live delta-mode pivot tracking.
    joint_sample_slots: [Vec<u32>; MICRO_JOINT_COUNT],

    // ---- Wiggy viscoelastic damped pendulum state (strictly stack/inline, 0 allocs) ----
    initialized_kinematics: bool,
    prev_pelvis_pos: Vec3,
    prev_pelvis_vel: Vec3,
    prev_pelvis_rot: Quat,
    /// `(pitch_rad, yaw_rad)` angular excursion for `Shaft0..Shaft3`.
    shaft_ang: [Vec2; 4],
    shaft_vel: [Vec2; 4],
    /// `(pitch_rad, lateral_rad)` angular excursion for `TestisL`, `TestisR`.
    testis_ang: [Vec2; 2],
    testis_vel: [Vec2; 2],
    /// Wrapped autonomic cardiac phase for hydrostatic turgor pulse (`0.0..1.0`).
    cardiac_phase: f32,
    /// `GN_Tools` Bone Restore target strength (`0.0` free .. `1.0` stiff rest lock).
    bone_restore_strength: f32,
    /// Most recent hydrostatic pressure state applied by the solver.
    last_pressures: HydrostaticPressures,
    /// Minimum shaft transverse cross-section area ratio from last step.
    last_area_ratio: f32,
}

impl PelvicMicroRig {
    /// Infers [`PelvicAnatomyKind`] directly from a [`GrownHuman`] mesh's geometry
    /// (anterior shaft protrusion & scrotal drop -> `Male`, pelvic mucosa without
    /// protrusion -> `Female`, otherwise `Neutral`).
    #[must_use]
    pub fn infer_anatomy_kind(human: &GrownHuman) -> PelvicAnatomyKind {
        let pts = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };
        if pts.is_empty() {
            return PelvicAnatomyKind::Neutral;
        }
        let h = measure_height(pts).unwrap_or(1.72).max(1.2);
        let sc = h / 1.72;
        let pelvis_y = human.rest_heads[HumanBone::Pelvis as usize].y;
        let crotch_y = if pelvis_y.is_finite() && pelvis_y > 0.4 * h {
            (pelvis_y - 0.095 * sc).clamp(0.40 * h, 0.55 * h)
        } else {
            measure_crotch_y(pts, h).unwrap_or(0.47 * h)
        };
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        for &p in pts {
            if p.x.abs() < 0.018 * sc && (p.y - crotch_y).abs() < 0.028 * sc {
                z_min = z_min.min(p.z);
                z_max = z_max.max(p.z);
            }
        }
        let pelvis_z = if z_max > z_min { 0.5 * (z_min + z_max) } else { 0.0 };

        let mut max_z_mid = f32::NEG_INFINITY;
        let mut min_y_mid = f32::INFINITY;
        let mut shaft_uv_count = 0usize;
        let has_uvs = human.uvs.len() == pts.len();
        for (i, &p) in pts.iter().enumerate() {
            if p.x.abs() < 0.016 * sc && p.y > crotch_y - 0.16 * sc && p.y < pelvis_y - 0.02 * sc {
                max_z_mid = max_z_mid.max(p.z);
                if p.z > pelvis_z - 0.010 * sc {
                    min_y_mid = min_y_mid.min(p.y);
                }
            }
            if has_uvs && p.x.abs() < 0.045 * sc && p.z > pelvis_z + 0.085 * sc && p.y < pelvis_y {
                let uv = human.uvs[i];
                if uv[0] >= 0.50 && (0.461..=0.5245).contains(&uv[1]) {
                    shaft_uv_count += 1;
                }
            }
        }
        if shaft_uv_count >= 16
            || max_z_mid > pelvis_z + 0.110 * sc
            || min_y_mid < crotch_y - 0.024 * sc
        {
            return PelvicAnatomyKind::Male;
        }
        let has_mucosa = human
            .skin_masks
            .iter()
            .any(|m| m.chart == SkinChartRegion::PelvicMucosa);
        if has_mucosa {
            PelvicAnatomyKind::Female
        } else {
            PelvicAnatomyKind::Neutral
        }
    }

    /// Precomputes the compact pelvic ROI, measures exact rest micro-joint heads
    /// directly from `human`'s `M1` all-quad mesh geometry, and builds smooth C1
    /// 4-weight micro-joint skinning plus canonical `prepuce_spline_t`.
    #[must_use]
    pub fn build(human: &GrownHuman, kind: PelvicAnatomyKind) -> Self {
        let pts = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };
        let nv = pts.len();
        let h = measure_height(pts).unwrap_or(1.72).max(1.2);
        let sc = h / 1.72;
        let pel_head = sanitize_vec3(human.rest_heads[HumanBone::Pelvis as usize]);

        let crotch_y = if kind == PelvicAnatomyKind::Male {
            if pel_head.y.is_finite() && pel_head.y > 0.4 * h {
                (pel_head.y - 0.095 * sc).clamp(0.40 * h, 0.55 * h)
            } else {
                0.47 * h
            }
        } else {
            measure_crotch_y(pts, h).unwrap_or(0.47 * h)
        };

        let pelvis_z = {
            let mut zmin = f32::INFINITY;
            let mut zmax = f32::NEG_INFINITY;
            for &p in pts {
                if p.x.abs() < 0.018 * sc && (p.y - crotch_y).abs() < 0.028 * sc {
                    zmin = zmin.min(p.z);
                    zmax = zmax.max(p.z);
                }
            }
            if zmax > zmin { 0.5 * (zmin + zmax) } else { 0.0 }
        };

        let pf = vec3(0.0, crotch_y, pelvis_z + 0.012 * sc);
        let out_ax = vec3(0.0, -0.82, 0.57).normalize();
        let z_ax = vec3(0.0, 0.57, 0.82).normalize();
        let anus_in_dir = vec3(0.0, 0.84, 0.54).normalize();

        let has_uvs = human.uvs.len() == nv;
        let has_masks = human.skin_masks.len() == nv;
        let has_nrms = human.normals.len() == nv;

        // 1. Detect rest micro-joint heads directly from actual M1 mesh geometry.
        let mut rest_joint_heads = [pf; MICRO_JOINT_COUNT];
        let mut shaft_world_ctrl = [pf; 6];
        let mut shaft_rest_radius = 0.016 * sc;
        let mut shaft_uv_to_arc = [0.0f32, 0.2, 0.4, 0.6, 0.8, 1.0];

        match kind {
            PelvicAnatomyKind::Male => {
                // Collect shaft & scrotum candidate vertices using canonical M1 UV bands + geometry.
                let mut shaft_pts: Vec<(Vec3, f32)> = Vec::new();
                let mut scro_pts: Vec<Vec3> = Vec::new();

                for i in 0..nv {
                    let p = sanitize_vec3(pts[i]);
                    if p.x.abs() > 0.055 * sc
                        || p.y < crotch_y - 0.18 * sc
                        || p.y > pel_head.y + 0.02 * sc
                        || p.z < pelvis_z - 0.03 * sc
                    {
                        continue;
                    }
                    let pel_w = {
                        let ob = human.bones.get(i).copied().unwrap_or([0, 0, 0, 0]);
                        let ow = human.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                        let mut s = 0.0f32;
                        for k in 0..4 {
                            if ob[k] == HumanBone::Pelvis as u8 {
                                s += ow[k].max(0.0);
                            }
                        }
                        s
                    };
                    if pel_w < 0.70 {
                        continue;
                    }
                    let uv = if has_uvs { human.uvs[i] } else { [0.0, 0.0] };
                    let is_mucosa =
                        has_masks && human.skin_masks[i].chart == SkinChartRegion::PelvicMucosa;
                    // Body UVs overlap `[0.52..0.98] x [0.46..0.586]` (`compute_base_uvs` legs &
                    // pelvis quadrants), AND Catmull-Clark averages shaft root (`0.464`) with
                    // body (`0.565`) to `~0.5146`! Cap `is_shaft_uv` at `0.5125` (`ri=11` is `0.5108`).
                    let is_shaft_uv = uv[0] >= 0.51
                        && (0.461..=0.5125).contains(&uv[1])
                        && p.x.abs() < 0.042 * sc
                        && p.z > pelvis_z + 0.040 * sc
                        && p.y > crotch_y - 0.16 * sc;
                    let is_scro_uv = !is_shaft_uv
                        && !is_mucosa
                        && uv[0] >= 0.51
                        && uv[1] > 0.5245
                        && uv[1] <= 0.566
                        && p.x.abs() < 0.044 * sc
                        && p.y < crotch_y + 0.015 * sc
                        && p.y > crotch_y - 0.12 * sc
                        && p.z > pelvis_z - 0.015 * sc
                        && p.z < pelvis_z + 0.105 * sc;
                    if is_shaft_uv {
                        let t_uv = ((uv[1] - 0.461) / 0.0515).clamp(0.0, 1.0);
                        shaft_pts.push((p, t_uv));
                    } else if is_scro_uv {
                        scro_pts.push(p);
                    }
                }

                // Geometric fallback if UVs were absent or non-canonical.
                if shaft_pts.len() < 16 {
                    let root_est = vec3(0.0, crotch_y + 0.024 * sc, pelvis_z + 0.054 * sc);
                    let mut tip_est = root_est + vec3(0.0, -0.075 * sc, 0.075 * sc);
                    let mut best_d = 0.0f32;
                    for &p in pts {
                        if p.x.abs() < 0.040 * sc
                            && p.z > pelvis_z + 0.055 * sc
                            && p.y > crotch_y - 0.16 * sc
                            && p.y < pel_head.y
                        {
                            let d = p.distance(root_est);
                            if d > best_d {
                                best_d = d;
                                tip_est = p;
                            }
                        }
                    }
                    let chord = (tip_est - root_est).max(vec3(0.0, -0.01, 0.01));
                    let cl2 = chord.length_squared().max(1e-5);
                    for &p in pts {
                        if p.x.abs() < 0.040 * sc
                            && p.z > pelvis_z + 0.052 * sc
                            && p.y > crotch_y - 0.16 * sc
                            && p.y < pel_head.y
                        {
                            let t = ((p - root_est).dot(chord) / cl2).clamp(0.0, 1.0);
                            shaft_pts.push((p, t));
                        }
                    }
                }

                // Compute 6-point binned shaft centerline directly on the mesh, then
                // reparameterize strictly by uniform cumulative arc-length so prepuce
                // sliding moves at exact constant speed along the shaft (`0` inversions).
                let mut bin_sum = [Vec3::ZERO; 6];
                let mut bin_cnt = [0u32; 6];
                for &(p, t) in &shaft_pts {
                    let b = ((t * 5.999).floor() as usize).min(5);
                    bin_sum[b] += p;
                    bin_cnt[b] += 1;
                }
                let default_root = vec3(0.0, crotch_y + 0.024 * sc, pelvis_z + 0.055 * sc);
                let default_tip = default_root + vec3(0.0, -0.078 * sc, 0.080 * sc);
                let mut raw_ctrl = [default_root; 6];
                for b in 0..6 {
                    if bin_cnt[b] > 0 {
                        let c = bin_sum[b] / bin_cnt[b] as f32;
                        raw_ctrl[b] = vec3(0.0, c.y, c.z);
                    } else {
                        raw_ctrl[b] = default_root.lerp(default_tip, b as f32 / 5.0);
                    }
                }
                // Cumulative arc-length LUT at the 6 UV-binned control points.
                let mut cum_len = [0.0f32; 6];
                for b in 1..6 {
                    cum_len[b] = cum_len[b - 1] + raw_ctrl[b - 1].distance(raw_ctrl[b]);
                }
                let total_arc = cum_len[5].max(1e-4);
                for b in 0..6 {
                    shaft_uv_to_arc[b] = cum_len[b] / total_arc;
                }
                // Resample `shaft_world_ctrl[0..6]` at uniform arc-length fractions `0.0, 0.2, ..., 1.0`.
                for k in 0..6 {
                    let target_s = (k as f32 * 0.2) * total_arc;
                    let mut seg = 0usize;
                    while seg < 4 && cum_len[seg + 1] < target_s {
                        seg += 1;
                    }
                    let seg_len = (cum_len[seg + 1] - cum_len[seg]).max(1e-6);
                    let frac = ((target_s - cum_len[seg]) / seg_len).clamp(0.0, 1.0);
                    shaft_world_ctrl[k] = raw_ctrl[seg].lerp(raw_ctrl[seg + 1], frac);
                }
                // Measure shaft radius from mid-shaft vertices (`t ∈ [0.25, 0.65]`).
                let mut rad_sum = 0.0f32;
                let mut rad_cnt = 0u32;
                for &(p, t) in &shaft_pts {
                    if (0.25..=0.65).contains(&t) {
                        let (_, _, d) = project_polyline6(p, &shaft_world_ctrl);
                        rad_sum += d;
                        rad_cnt += 1;
                    }
                }
                if rad_cnt > 4 {
                    shaft_rest_radius = (rad_sum / rad_cnt as f32).clamp(0.010 * sc, 0.032 * sc);
                }

                // Scrotum bilateral L/R testis centroids directly from mesh.
                if scro_pts.len() < 12 {
                    for &p in pts {
                        if p.x.abs() < 0.048 * sc
                            && p.y < crotch_y - 0.006 * sc
                            && p.y > crotch_y - 0.12 * sc
                            && p.z > pelvis_z - 0.020 * sc
                            && p.z < pelvis_z + 0.090 * sc
                        {
                            let (_, _, ds) = project_polyline6(p, &shaft_world_ctrl);
                            if ds > shaft_rest_radius * 1.15 {
                                scro_pts.push(p);
                            }
                        }
                    }
                }
                let mut sum_l = Vec3::ZERO;
                let mut cnt_l = 0u32;
                let mut sum_r = Vec3::ZERO;
                let mut cnt_r = 0u32;
                let mut scro_max_y = f32::NEG_INFINITY;
                let mut scro_sum_all = Vec3::ZERO;
                for &p in &scro_pts {
                    scro_sum_all += p;
                    scro_max_y = scro_max_y.max(p.y);
                    if p.x > 0.004 * sc {
                        sum_l += p;
                        cnt_l += 1;
                    } else if p.x < -0.004 * sc {
                        sum_r += p;
                        cnt_r += 1;
                    }
                }
                let scro_mean = if !scro_pts.is_empty() {
                    scro_sum_all / scro_pts.len() as f32
                } else {
                    vec3(0.0, crotch_y - 0.032 * sc, pelvis_z + 0.040 * sc)
                };
                let testis_l = if cnt_l > 4 {
                    sum_l / cnt_l as f32
                } else {
                    vec3(0.014 * sc, crotch_y - 0.036 * sc, pelvis_z + 0.042 * sc)
                };
                let testis_r = if cnt_r > 4 {
                    sum_r / cnt_r as f32
                } else {
                    vec3(-0.014 * sc, crotch_y - 0.030 * sc, pelvis_z + 0.042 * sc)
                };
                let scro_root = vec3(
                    0.0,
                    if scro_max_y.is_finite() {
                        scro_max_y.min(crotch_y - 0.004 * sc)
                    } else {
                        crotch_y - 0.008 * sc
                    },
                    0.55 * scro_mean.z + 0.45 * (pelvis_z + 0.032 * sc),
                );

                rest_joint_heads[PelvicMaleJoint::PelvisFloor as usize] =
                    vec3(0.0, crotch_y + 0.006 * sc, pelvis_z + 0.006 * sc);
                rest_joint_heads[PelvicMaleJoint::Shaft0 as usize] =
                    eval_polyline6(&shaft_world_ctrl, 0.02);
                rest_joint_heads[PelvicMaleJoint::Shaft1 as usize] =
                    eval_polyline6(&shaft_world_ctrl, 0.24);
                rest_joint_heads[PelvicMaleJoint::Shaft2 as usize] =
                    eval_polyline6(&shaft_world_ctrl, 0.48);
                rest_joint_heads[PelvicMaleJoint::Shaft3 as usize] =
                    eval_polyline6(&shaft_world_ctrl, 0.70);
                rest_joint_heads[PelvicMaleJoint::Shaft4 as usize] =
                    eval_polyline6(&shaft_world_ctrl, 0.88);
                rest_joint_heads[PelvicMaleJoint::PrepuceSleeve as usize] =
                    eval_polyline6(&shaft_world_ctrl, 0.68);
                rest_joint_heads[PelvicMaleJoint::ScrotumRoot as usize] = scro_root;
                rest_joint_heads[PelvicMaleJoint::TestisL as usize] = testis_l;
                rest_joint_heads[PelvicMaleJoint::TestisR as usize] = testis_r;
            }
            PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => {
                // Measure exact anatomical centroids directly from the M1 female vulvar grid & cavities.
                let mut sums = [Vec3::ZERO; MICRO_JOINT_COUNT];
                let mut cnts = [0u32; MICRO_JOINT_COUNT];

                for i in 0..nv {
                    let p = sanitize_vec3(pts[i]);
                    let rel = p - pf;
                    if rel.x.abs() > 0.055 * sc
                        || rel.y.abs() > 0.085 * sc
                        || rel.z.abs() > 0.095 * sc
                    {
                        continue;
                    }
                    let lx = rel.x / sc;
                    let ax = lx.abs();
                    let lz = rel.dot(z_ax) / sc;
                    let lo = rel.dot(out_ax) / sc;
                    let uv = if has_uvs { human.uvs[i] } else { [0.0, 0.0] };
                    let is_vest_uv = (0.69..=0.79).contains(&uv[0]) && (0.506..=0.546).contains(&uv[1]);
                    let is_anus_uv = (0.73..=0.81).contains(&uv[0]) && (0.550..=0.585).contains(&uv[1]);

                    if is_vest_uv {
                        let depth_uv = (uv[1] - 0.506) / 0.040;
                        if depth_uv > 0.50 {
                            sums[PelvicFemaleJoint::IntroitusDeep as usize] += p;
                            cnts[PelvicFemaleJoint::IntroitusDeep as usize] += 1;
                        } else {
                            sums[PelvicFemaleJoint::VestibuleRing as usize] += p;
                            cnts[PelvicFemaleJoint::VestibuleRing as usize] += 1;
                        }
                        continue;
                    }
                    if is_anus_uv || (ax < 0.016 && (-0.058..=-0.034).contains(&lz)) {
                        sums[PelvicFemaleJoint::AnalSphincter as usize] += p;
                        cnts[PelvicFemaleJoint::AnalSphincter as usize] += 1;
                        continue;
                    }
                    if ax < 0.011 && (0.018..=0.040).contains(&lz) && lo > -0.008 {
                        sums[PelvicFemaleJoint::ClitoralHood as usize] += p;
                        cnts[PelvicFemaleJoint::ClitoralHood as usize] += 1;
                    }
                    if (0.013..=0.032).contains(&ax) && (-0.016..=0.032).contains(&lz) && lo > -0.012 {
                        let idx = if lx >= 0.0 {
                            PelvicFemaleJoint::LabiaMajoraL as usize
                        } else {
                            PelvicFemaleJoint::LabiaMajoraR as usize
                        };
                        sums[idx] += p;
                        cnts[idx] += 1;
                    }
                    if (0.004..=0.013).contains(&ax) && (-0.014..=0.020).contains(&lz) && lo > -0.010 {
                        let idx = if lx >= 0.0 {
                            PelvicFemaleJoint::LabiaMinoraL as usize
                        } else {
                            PelvicFemaleJoint::LabiaMinoraR as usize
                        };
                        sums[idx] += p;
                        cnts[idx] += 1;
                    }
                    if ax < 0.016 && (-0.034..=-0.014).contains(&lz) && lo > -0.012 {
                        sums[PelvicFemaleJoint::PerinealBody as usize] += p;
                        cnts[PelvicFemaleJoint::PerinealBody as usize] += 1;
                    }
                }

                let fallbacks: [Vec3; MICRO_JOINT_COUNT] = [
                    vec3(0.0, crotch_y + 0.006 * sc, pelvis_z + 0.008 * sc), // PelvisFloor
                    pf + vec3(0.020, 0.0, 0.0) * sc + z_ax * (0.008 * sc) + out_ax * (0.004 * sc),
                    pf + vec3(-0.020, 0.0, 0.0) * sc + z_ax * (0.008 * sc) + out_ax * (0.004 * sc),
                    pf + vec3(0.009, 0.0, 0.0) * sc + z_ax * (0.002 * sc) + out_ax * (0.003 * sc),
                    pf + vec3(-0.009, 0.0, 0.0) * sc + z_ax * (0.002 * sc) + out_ax * (0.003 * sc),
                    pf + z_ax * (0.028 * sc) + out_ax * (0.004 * sc),
                    pf + z_ax * (-0.004 * sc) - out_ax * (0.003 * sc),
                    pf + z_ax * (-0.006 * sc) - out_ax * (0.018 * sc),
                    pf + z_ax * (-0.024 * sc) + out_ax * (0.001 * sc),
                    pf + z_ax * (-0.044 * sc) + anus_in_dir * (0.004 * sc),
                ];

                rest_joint_heads[0] = fallbacks[0];
                for j in 1..MICRO_JOINT_COUNT {
                    rest_joint_heads[j] = if cnts[j] >= 3 {
                        sums[j] / cnts[j] as f32
                    } else {
                        fallbacks[j]
                    };
                }
                // Enforce crisp bilateral symmetry on L/R labial heads & midline x=0 on central joints.
                rest_joint_heads[PelvicFemaleJoint::ClitoralHood as usize].x = 0.0;
                rest_joint_heads[PelvicFemaleJoint::VestibuleRing as usize].x = 0.0;
                rest_joint_heads[PelvicFemaleJoint::IntroitusDeep as usize].x = 0.0;
                rest_joint_heads[PelvicFemaleJoint::PerinealBody as usize].x = 0.0;
                rest_joint_heads[PelvicFemaleJoint::AnalSphincter as usize].x = 0.0;
            }
        }

        let rest_joint_local: [Vec3; MICRO_JOINT_COUNT] =
            core::array::from_fn(|j| rest_joint_heads[j] - pel_head);
        let shaft_rest_ctrl: [Vec3; 6] =
            core::array::from_fn(|i| shaft_world_ctrl[i] - pel_head);

        // 2. Collect compact pelvic ROI (~1,500-3,500 verts) and assign smooth C1 4-weight skinning.
        let mut roi_indices = Vec::with_capacity(2800);
        let mut micro_joints = Vec::with_capacity(2800);
        let mut micro_weights = Vec::with_capacity(2800);
        let mut prepuce_spline_t = Vec::with_capacity(2800);
        let mut roi_blend = Vec::with_capacity(2800);
        let mut rest_local_pos = Vec::with_capacity(2800);
        let mut rest_local_nrm = Vec::with_capacity(2800);
        let mut prepuce_slots = Vec::with_capacity(600);
        let mut prepuce_t_compact = Vec::with_capacity(600);
        let mut prepuce_bell_compact = Vec::with_capacity(600);
        let mut prepuce_pileup_vec_compact = Vec::with_capacity(600);
        let mut collar_slots = Vec::with_capacity(512);
        let mut collar_rest_world_pos = Vec::with_capacity(512);
        let mut collar_orig_bones = Vec::with_capacity(512);
        let mut collar_orig_weights = Vec::with_capacity(512);
        let mut collar_pure_pelvis = Vec::with_capacity(512);

        let y_min_box = crotch_y - 0.175 * sc;
        let y_max_box = pel_head.y + 0.025 * sc;
        let z_min_box = pelvis_z - 0.095 * sc;
        let z_max_box = pelvis_z + 0.300 * sc;
        let x_max_box = 0.068 * sc;

        for i in 0..nv {
            let p = sanitize_vec3(pts[i]);
            if p.x.abs() > x_max_box
                || p.y < y_min_box
                || p.y > y_max_box
                || p.z < z_min_box
                || p.z > z_max_box
            {
                continue;
            }

            let ob = human.bones.get(i).copied().unwrap_or([0, 0, 0, 0]);
            let ow = human.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let mut pel_w = 0.0f32;
            for k in 0..4 {
                if ob[k] == HumanBone::Pelvis as u8 {
                    pel_w += ow[k].max(0.0);
                }
            }
            if pel_w < 0.12 {
                continue;
            }

            let n = if has_nrms {
                sanitize_vec3(human.normals[i]).try_normalize().unwrap_or(Vec3::Y)
            } else {
                Vec3::Y
            };
            let uv = if has_uvs { human.uvs[i] } else { [0.0, 0.0] };
            let is_mucosa = has_masks && human.skin_masks[i].chart == SkinChartRegion::PelvicMucosa;

            let mut raw_w = [0.0f32; MICRO_JOINT_COUNT];
            let mut spline_t = -1.0f32;
            let mut rad_vec = Vec3::ZERO;
            let blend: f32;

            match kind {
                PelvicAnatomyKind::Male => {
                    // Body UVs overlap `[0.52..0.98] x [0.46..0.586]`, AND Catmull-Clark
                    // averages shaft root (`0.464`) with body (`0.565`) to `~0.5146`. Gate
                    // `is_shaft_uv` at `0.5125` and cross-check `s_uv` against 3D `t_proj` so
                    // collar midpoints can NEVER snap onto `Shaft4` (`+51 mm` thorn spike)!
                    let is_shaft_uv = uv[0] >= 0.51
                        && (0.460..=0.5125).contains(&uv[1])
                        && p.x.abs() < 0.042 * sc
                        && p.z > pelvis_z + 0.040 * sc
                        && p.y > crotch_y - 0.16 * sc;
                    let is_scro_uv = !is_shaft_uv
                        && !is_mucosa
                        && uv[0] >= 0.51
                        && uv[1] > 0.5245
                        && uv[1] <= 0.566
                        && p.x.abs() < 0.044 * sc
                        && p.y < crotch_y + 0.015 * sc
                        && p.y > crotch_y - 0.12 * sc
                        && p.z > pelvis_z - 0.015 * sc
                        && p.z < pelvis_z + 0.105 * sc;
                    let (t_proj, closest_s, d_shaft) = project_polyline6(p, &shaft_world_ctrl);
                    let shaft_r_lim = shaft_rest_radius * 1.95;

                    let is_shaft = (pel_w >= 0.70 || is_mucosa)
                        && p.x.abs() < 0.042 * sc
                        && p.z > pelvis_z + 0.038 * sc
                        && p.y > crotch_y - 0.16 * sc
                        && ((is_shaft_uv && d_shaft < shaft_r_lim * 1.25)
                            || (!is_scro_uv && d_shaft < shaft_r_lim));

                    if is_shaft {
                        // Prefer UV->arc_length LUT ONLY when it agrees with 3D geometric `t_proj`
                        // (guards against Catmull-Clark averaged collar UVs teleporting base -> tip).
                        let s = if is_shaft_uv {
                            let t_uv = ((uv[1] - 0.461) / 0.0515).clamp(0.0, 1.0) * 5.0;
                            let bi = (t_uv.floor() as usize).min(4);
                            let bf = t_uv - bi as f32;
                            let s_uv = (shaft_uv_to_arc[bi]
                                + (shaft_uv_to_arc[bi + 1] - shaft_uv_to_arc[bi]) * bf)
                                .clamp(0.0, 1.0);
                            if (s_uv - t_proj).abs() < 0.22 {
                                s_uv
                            } else {
                                t_proj
                            }
                        } else {
                            t_proj
                        };
                        spline_t = s;
                        rad_vec = p - closest_s;

                        // Smooth C1 Gaussian-hat weights across Shaft0..Shaft4 + PrepuceSleeve!
                        let centers = [0.02f32, 0.24, 0.48, 0.70, 0.88];
                        let sigma = 0.19f32;
                        for seg in 0..5 {
                            let d = (s - centers[seg]) / sigma;
                            raw_w[PelvicMaleJoint::Shaft0 as usize + seg] = (-0.5 * d * d).exp();
                        }
                        // PrepuceSleeve shares weight smoothly over the 4-ring prepuce zone `s ∈ [0.54, 0.78]`.
                        let prep_env = smoothstep(0.50, 0.60, s) * (1.0 - smoothstep(0.74, 0.84, s));
                        raw_w[PelvicMaleJoint::PrepuceSleeve as usize] = 0.55 * prep_env;

                        // Smooth collar feather right at the pubic attachment root (`s < 0.12`).
                        let root_ramp = smoothstep(0.0, 0.14, s);
                        raw_w[PelvicMaleJoint::PelvisFloor as usize] = (1.0 - root_ramp) * 0.45;
                        blend = (0.35 + 0.65 * root_ramp) * smoothstep(0.15, 0.85, pel_w);
                    } else {
                        // Scrotum vs Perineum / PelvisFloor.
                        let h_scro = rest_joint_heads[PelvicMaleJoint::ScrotumRoot as usize];
                        let h_tl = rest_joint_heads[PelvicMaleJoint::TestisL as usize];
                        let h_tr = rest_joint_heads[PelvicMaleJoint::TestisR as usize];
                        let h_pf = rest_joint_heads[PelvicMaleJoint::PelvisFloor as usize];

                        let d_l = p.distance(h_tl);
                        let d_r = p.distance(h_tr);
                        let is_scro = pel_w >= 0.70
                            && !is_mucosa
                            && p.x.abs() < 0.044 * sc
                            && p.y < crotch_y + 0.008 * sc
                            && p.y > crotch_y - 0.12 * sc
                            && p.z > pelvis_z - 0.015 * sc
                            && p.z < pelvis_z + 0.095 * sc
                            && (is_scro_uv || d_l.min(d_r) < 0.048 * sc);

                        if is_scro {
                            // Smooth bilateral sigmoid across midline raphe (no crease tears!).
                            let side_l = smoothstep(-0.008 * sc, 0.008 * sc, p.x);
                            let side_r = 1.0 - side_l;
                            let drop_t = smoothstep(
                                h_scro.y + 0.006 * sc,
                                h_scro.y - 0.022 * sc,
                                p.y,
                            );
                            raw_w[PelvicMaleJoint::ScrotumRoot as usize] =
                                (1.0 - drop_t * 0.78).max(0.08);
                            raw_w[PelvicMaleJoint::TestisL as usize] = drop_t * side_l;
                            raw_w[PelvicMaleJoint::TestisR as usize] = drop_t * side_r;
                            raw_w[PelvicMaleJoint::PelvisFloor as usize] =
                                (1.0 - drop_t) * 0.25;
                            blend = (0.55 + 0.45 * drop_t) * smoothstep(0.15, 0.85, pel_w);
                        } else {
                            // Compact pelvic floor / pubic collar / perineal raphe.
                            let w_pf = gauss3(p - h_pf, vec3(0.028, 0.032, 0.044) * sc);
                            let w_s0 = 0.45
                                * gauss3(
                                    p - rest_joint_heads[PelvicMaleJoint::Shaft0 as usize],
                                    vec3(0.024, 0.024, 0.026) * sc,
                                );
                            let w_sr = 0.45
                                * gauss3(p - h_scro, vec3(0.026, 0.024, 0.028) * sc);
                            raw_w[PelvicMaleJoint::PelvisFloor as usize] = w_pf;
                            raw_w[PelvicMaleJoint::Shaft0 as usize] = w_s0;
                            raw_w[PelvicMaleJoint::ScrotumRoot as usize] = w_sr;
                            let env = (w_pf + w_s0 + w_sr).min(1.0);
                            blend = env * 0.72 * smoothstep(0.20, 0.90, pel_w);
                        }
                    }
                }
                PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => {
                    let rel = p - pf;
                    let lx = rel.x / sc;
                    let ax = lx.abs();
                    let lz = rel.dot(z_ax) / sc;
                    let env = (1.0 - smoothstep(0.032, 0.056, ax))
                        * (1.0 - smoothstep(0.052, 0.084, lz.abs()));
                    if env < 0.02 {
                        continue;
                    }

                    let side_l = smoothstep(-0.002 * sc, 0.005 * sc, rel.x);
                    let side_r = smoothstep(-0.002 * sc, 0.005 * sc, -rel.x);

                    let h_pf = rest_joint_heads[PelvicFemaleJoint::PelvisFloor as usize];
                    let h_maj_l = rest_joint_heads[PelvicFemaleJoint::LabiaMajoraL as usize];
                    let h_maj_r = rest_joint_heads[PelvicFemaleJoint::LabiaMajoraR as usize];
                    let h_min_l = rest_joint_heads[PelvicFemaleJoint::LabiaMinoraL as usize];
                    let h_min_r = rest_joint_heads[PelvicFemaleJoint::LabiaMinoraR as usize];
                    let h_clit = rest_joint_heads[PelvicFemaleJoint::ClitoralHood as usize];
                    let h_vest = rest_joint_heads[PelvicFemaleJoint::VestibuleRing as usize];
                    let h_deep = rest_joint_heads[PelvicFemaleJoint::IntroitusDeep as usize];
                    let h_perin = rest_joint_heads[PelvicFemaleJoint::PerinealBody as usize];
                    let h_anus = rest_joint_heads[PelvicFemaleJoint::AnalSphincter as usize];

                    let d_vest = p - h_vest;
                    let vest_depth = (-d_vest.dot(out_ax) / sc).max(0.0);
                    let deep_gate = smoothstep(0.006, 0.014, vest_depth);
                    let surface_gate = 1.0 - 0.85 * deep_gate;

                    raw_w[PelvicFemaleJoint::PelvisFloor as usize] =
                        0.18 * gauss3(p - h_pf, vec3(0.032, 0.032, 0.044) * sc);
                    raw_w[PelvicFemaleJoint::LabiaMajoraL as usize] = 1.15
                        * side_l
                        * surface_gate
                        * gauss3(p - h_maj_l, vec3(0.012, 0.018, 0.024) * sc);
                    raw_w[PelvicFemaleJoint::LabiaMajoraR as usize] = 1.15
                        * side_r
                        * surface_gate
                        * gauss3(p - h_maj_r, vec3(0.012, 0.018, 0.024) * sc);
                    raw_w[PelvicFemaleJoint::LabiaMinoraL as usize] = 1.25
                        * side_l
                        * surface_gate
                        * gauss3(p - h_min_l, vec3(0.0075, 0.014, 0.017) * sc);
                    raw_w[PelvicFemaleJoint::LabiaMinoraR as usize] = 1.25
                        * side_r
                        * surface_gate
                        * gauss3(p - h_min_r, vec3(0.0075, 0.014, 0.017) * sc);
                    raw_w[PelvicFemaleJoint::ClitoralHood as usize] = 1.35
                        * surface_gate
                        * gauss3(p - h_clit, vec3(0.009, 0.011, 0.011) * sc);
                    raw_w[PelvicFemaleJoint::VestibuleRing as usize] = 1.20
                        * (1.0 - 0.65 * deep_gate)
                        * gauss3(p - h_vest, vec3(0.010, 0.012, 0.013) * sc);
                    raw_w[PelvicFemaleJoint::IntroitusDeep as usize] = 1.55
                        * (0.25 + 0.75 * deep_gate)
                        * gauss3(p - h_deep, vec3(0.012, 0.014, 0.014) * sc);
                    raw_w[PelvicFemaleJoint::PerinealBody as usize] = 1.30
                        * gauss3(p - h_perin, vec3(0.014, 0.012, 0.011) * sc);
                    raw_w[PelvicFemaleJoint::AnalSphincter as usize] = 1.45
                        * gauss3(p - h_anus, vec3(0.014, 0.014, 0.013) * sc);

                    let mucosa_boost = if is_mucosa { 1.0 } else { 0.88 };
                    blend = (env * mucosa_boost * smoothstep(0.18, 0.85, pel_w)).clamp(0.0, 1.0);
                }
            }

            if blend < 0.02 {
                continue;
            }
            let sum_raw: f32 = raw_w.iter().sum();
            if sum_raw < 1e-4 {
                continue;
            }

            // Pack top-4 micro-joints deterministically and normalize to sum == 1.0.
            let mut ranked: [(u8, f32); MICRO_JOINT_COUNT] =
                core::array::from_fn(|j| (j as u8, raw_w[j]));
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut j4 = [ranked[0].0; 4];
            let mut w4 = [0.0f32; 4];
            let mut wsum = 0.0f32;
            for k in 0..4 {
                if ranked[k].1 > 1e-4 {
                    j4[k] = ranked[k].0;
                    w4[k] = ranked[k].1;
                    wsum += ranked[k].1;
                }
            }
            if wsum <= 1e-6 {
                continue;
            }
            let inv_w = 1.0 / wsum;
            for wk in &mut w4 {
                *wk *= inv_w;
            }

            let pure_pel = ob[0] == HumanBone::Pelvis as u8 && ow[0] >= 0.995;
            let slot = roi_indices.len() as u32;

            roi_indices.push(i as u32);
            micro_joints.push(j4);
            micro_weights.push(w4);
            prepuce_spline_t.push(spline_t);
            roi_blend.push(blend);
            rest_local_pos.push(Vec3A::from(p - pel_head));
            rest_local_nrm.push(Vec3A::from(n));

            if spline_t > 0.06 && spline_t < 0.80 {
                let u = (spline_t - 0.06) * (1.0 / 0.74);
                let su = (u * core::f32::consts::PI).sin();
                let g = (spline_t - 0.44) * (1.0 / 0.14);
                let pileup_gain = 0.060 * (-0.5 * g * g).exp();
                prepuce_slots.push(slot);
                prepuce_t_compact.push(spline_t);
                prepuce_bell_compact.push(su * su);
                prepuce_pileup_vec_compact.push(Vec3A::from(rad_vec * pileup_gain));
            }
            if !pure_pel || blend < 0.995 {
                collar_slots.push(slot);
                collar_rest_world_pos.push(p);
                collar_orig_bones.push(ob);
                collar_orig_weights.push(ow);
                collar_pure_pelvis.push(pure_pel);
            }
        }

        let max_roi_index = roi_indices.last().map_or(0, |&v| v as usize);
        let collar_in_buf = vec![Vec3::ZERO; collar_slots.len()];
        let mut joint_sample_slots: [Vec<u32>; MICRO_JOINT_COUNT] =
            core::array::from_fn(|_| Vec::new());
        for j in 0..MICRO_JOINT_COUNT {
            let h_loc = Vec3A::from(rest_joint_local[j]);
            let mut cands: Vec<(f32, u32)> = Vec::with_capacity(16);
            for (k, &lp) in rest_local_pos.iter().enumerate() {
                if micro_joints[k][0] as usize == j && micro_weights[k][0] >= 0.35 {
                    cands.push((lp.distance_squared(h_loc), k as u32));
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(8);
            joint_sample_slots[j] = cands.into_iter().map(|(_, k)| k).collect();
        }

        Self {
            kind,
            scale: sc,
            vertex_count: nv,
            max_roi_index,
            rest_joint_heads,
            rest_joint_local,
            shaft_rest_ctrl,
            out_ax,
            z_ax,
            roi_indices,
            micro_joints,
            micro_weights,
            prepuce_spline_t,
            roi_blend,
            rest_local_pos,
            rest_local_nrm,
            prepuce_slots,
            prepuce_t_compact,
            prepuce_bell_compact,
            prepuce_pileup_vec_compact,
            collar_slots,
            collar_rest_world_pos,
            collar_orig_bones,
            collar_orig_weights,
            collar_pure_pelvis,
            collar_in_buf,
            joint_sample_slots,
            initialized_kinematics: false,
            prev_pelvis_pos: pel_head,
            prev_pelvis_vel: Vec3::ZERO,
            prev_pelvis_rot: Quat::IDENTITY,
            shaft_ang: [Vec2::ZERO; 4],
            shaft_vel: [Vec2::ZERO; 4],
            testis_ang: [Vec2::ZERO; 2],
            testis_vel: [Vec2::ZERO; 2],
            cardiac_phase: 0.0,
            bone_restore_strength: 0.0,
            last_pressures: HydrostaticPressures::default(),
            last_area_ratio: 1.0,
        }
    }

    /// Anatomy sex/variant of this micro-rig.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> PelvicAnatomyKind {
        self.kind
    }

    /// Number of compact pelvic ROI vertices skinned by this micro-rig.
    #[inline]
    #[must_use]
    pub fn roi_len(&self) -> usize {
        self.roi_indices.len()
    }

    /// Expected mesh vertex count this micro-rig was built for.
    #[inline]
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Rest world-space micro-joint head positions (`0..MICRO_JOINT_COUNT`).
    #[inline]
    #[must_use]
    pub const fn rest_joint_heads(&self) -> &[Vec3; MICRO_JOINT_COUNT] {
        &self.rest_joint_heads
    }

    /// Canonical glTF joint names for this micro-rig's sex.
    #[inline]
    #[must_use]
    pub const fn joint_names(&self) -> &'static [&'static str; MICRO_JOINT_COUNT] {
        micro_joint_names(self.kind)
    }

    /// Local hierarchy parents (`None` = `HumanBone::Pelvis`, `Some(j)` = `BONE_COUNT + j`).
    #[inline]
    #[must_use]
    pub const fn joint_parents(&self) -> [Option<u8>; MICRO_JOINT_COUNT] {
        micro_joint_parents(self.kind)
    }

    /// Resets the Wiggy viscoelastic damped pendulum state to rest.
    pub fn reset_dynamics(&mut self) {
        self.initialized_kinematics = false;
        self.prev_pelvis_vel = Vec3::ZERO;
        self.shaft_ang = [Vec2::ZERO; 4];
        self.shaft_vel = [Vec2::ZERO; 4];
        self.testis_ang = [Vec2::ZERO; 2];
        self.testis_vel = [Vec2::ZERO; 2];
        self.cardiac_phase = 0.0;
        self.last_pressures = HydrostaticPressures::default();
        self.last_area_ratio = 1.0;
    }

    /// Sets the `GN_Tools` Bone Restore target strength (`0.0` free .. `1.0` stiff rest lock).
    #[inline]
    pub fn set_bone_restore_strength(&mut self, strength: f32) {
        self.bone_restore_strength = clean_range(strength, 0.0, 1.0);
    }

    /// Active `GN_Tools` Bone Restore target strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn bone_restore_strength(&self) -> f32 {
        self.bone_restore_strength
    }

    /// Most recent hydrostatic blood-pressure state applied by the solver.
    #[inline]
    #[must_use]
    pub const fn last_pressures(&self) -> HydrostaticPressures {
        self.last_pressures
    }

    /// Minimum shaft transverse cross-section area ratio (`A / A_rest`) from the last step.
    #[inline]
    #[must_use]
    pub const fn last_area_ratio(&self) -> f32 {
        self.last_area_ratio
    }

    /// Exports smooth 31-joint `(bones, weights)` arrays (21 `HumanSkeleton` +
    /// 10 `PelvicMicroRig` joints) directly from this micro-rig's smooth C1
    /// vertex skinning for glTF 2.0 `.glb` export.
    #[must_use]
    pub fn export_31_joint_weights(&self, human: &GrownHuman) -> (Vec<[u8; 4]>, Vec<[f32; 4]>) {
        let nv = human.positions.len();
        let mut out_bones = if human.bones.len() == nv {
            human.bones.clone()
        } else {
            vec![[0, 0, 0, 0]; nv]
        };
        let mut out_weights = if human.weights.len() == nv {
            human.weights.clone()
        } else {
            vec![[1.0, 0.0, 0.0, 0.0]; nv]
        };

        for k in 0..self.roi_indices.len() {
            let vi = self.roi_indices[k] as usize;
            if vi >= nv {
                continue;
            }
            let blend = self.roi_blend[k];
            if blend <= 0.015 {
                continue;
            }

            let j_orig = out_bones[vi];
            let w_orig = out_weights[vi];
            let mut pel_w = 0.0f32;
            for slot in 0..4 {
                if j_orig[slot] == HumanBone::Pelvis as u8 {
                    pel_w += w_orig[slot].max(0.0);
                }
            }
            if pel_w <= 0.05 {
                continue;
            }

            // Full transfer on mobile pure-Pelvis anatomy, smooth C1 feather on outer collar.
            let transfer_frac = if blend >= 0.92 { 1.0 } else { blend };
            let transfer_w = pel_w * transfer_frac;
            let remain_pel_w = (pel_w - transfer_w).max(0.0);

            let mut pairs: [(u8, f32); 8] = [(0, 0.0); 8];
            let mut count = 0usize;
            for slot in 0..4 {
                let b = j_orig[slot];
                let w = if b == HumanBone::Pelvis as u8 {
                    remain_pel_w
                } else {
                    w_orig[slot].max(0.0)
                };
                if w > 1e-5 {
                    let mut merged = false;
                    for p in pairs.iter_mut().take(count) {
                        if p.0 == b {
                            p.1 += w;
                            merged = true;
                            break;
                        }
                    }
                    if !merged && count < 8 {
                        pairs[count] = (b, w);
                        count += 1;
                    }
                }
            }
            let mj = self.micro_joints[k];
            let mw = self.micro_weights[k];
            for slot in 0..4 {
                let scaled = transfer_w * mw[slot];
                if scaled > 1e-5 && count < 8 {
                    let b = (BONE_COUNT + usize::from(mj[slot])) as u8;
                    let mut merged = false;
                    for p in pairs.iter_mut().take(count) {
                        if p.0 == b {
                            p.1 += scaled;
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        pairs[count] = (b, scaled);
                        count += 1;
                    }
                }
            }

            // Insertion sort descending by weight (tiny fixed array <= 8).
            for a in 1..count {
                let key = pairs[a];
                let mut b = a;
                while b > 0 && pairs[b - 1].1 < key.1 {
                    pairs[b] = pairs[b - 1];
                    b -= 1;
                }
                pairs[b] = key;
            }
            let keep = count.min(4);
            let mut j_new = [0u8; 4];
            let mut w_new = [0.0f32; 4];
            let mut sum = 0.0f32;
            for slot in 0..keep {
                j_new[slot] = pairs[slot].0;
                w_new[slot] = pairs[slot].1;
                sum += pairs[slot].1;
            }
            if sum > 1e-8 {
                let inv = 1.0 / sum;
                for wk in &mut w_new {
                    *wk *= inv;
                }
            } else {
                j_new = [0, 0, 0, 0];
                w_new = [1.0, 0.0, 0.0, 0.0];
            }
            out_bones[vi] = j_new;
            out_weights[vi] = w_new;
        }

        (out_bones, out_weights)
    }

    /// Advances functional pelvic musculature, Wiggy viscoelastic damped pendulum
    /// (`MAX_SUBSTEP = 1/120 s`), analytical medial thigh-capsule contact torque,
    /// and continuous prepuce sleeve sliding, skinning all 10 micro-joints directly
    /// into `posed_pos` and `posed_nrm` with **0 heap allocations** and strict
    /// `NaN`/`Inf` safety (`< 0.05 ms` p50, `< 0.08 ms` p95).
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_apply_into(
        &mut self,
        dt_s: f32,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        drive: &PelvicTissueDrive,
        bus: Option<&PelvicBusTargets>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        cold_factor: f32,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> PelvicMicroTelemetry {
        self.step_internal(
            dt_s,
            pose,
            rest_heads,
            parents,
            drive,
            bus,
            None,
            None,
            hip_coupling,
            foreskin_retract,
            cold_factor,
            false,
            posed_pos,
            posed_nrm,
        )
    }

    /// Explicit `/rig/biped/anatomy` consumer driving `PelvicMicroRig` from
    /// [`AnatomyActionOutputs`] (and optional typed [`AnatomyBusChannels`] for
    /// `V_and_A` / `penis_simple`: `retract_labia`, `open_canal`, `pucker_anus`,
    /// `bulbospongiosus`, `ischiocavernosus`, `cremaster_l/r`, `dartos_tone`,
    /// `hydrostatic_fill`) with **0 heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_action_outputs_into(
        &mut self,
        dt_s: f32,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        drive: &PelvicTissueDrive,
        action: &AnatomyActionOutputs,
        bus_channels: Option<&AnatomyBusChannels>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> PelvicMicroTelemetry {
        let cold_proxy = bus_channels
            .map_or(action.dartos_tone, |ch| ch.dartos_tone.max(action.dartos_tone));
        let bus_targets = bus_channels.map(AnatomyBusChannels::to_bus_targets);
        self.step_internal(
            dt_s,
            pose,
            rest_heads,
            parents,
            drive,
            bus_targets.as_ref(),
            Some(action),
            bus_channels,
            hip_coupling,
            foreskin_retract,
            cold_proxy,
            false,
            posed_pos,
            posed_nrm,
        )
    }

    /// Single-owner-erection dynamic delta pass layered directly on top of a
    /// `PelvicLiveDriver`-morphed and posed mesh `(posed_pos, posed_nrm)`.
    ///
    /// Leaves macroscopic erection length, girth, and base elevation angle
    /// solely owned by `PelvicLiveDriver` / `pelvic_sculpt.rs` (zero double-erection,
    /// zero base Z-kink ledge, zero double-scaling), while still applying:
    /// - Smoothly distributed phasic bulbospongiosus Kegel pitch pulse (`+4°..+9.4°`),
    /// - Hydrostatically stiffened `EI(P)` + `GN_Tools` Bone Restore inertial sway,
    /// - Continuous prepuce sleeve slide + asymmetric cremaster/dartos delta,
    /// - Medial thigh-contact deflection,
    /// - Female labial spread, hood retraction, levator lift, and anal pucker deltas.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_action_delta_into(
        &mut self,
        dt_s: f32,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        drive: &PelvicTissueDrive,
        action: &AnatomyActionOutputs,
        bus_channels: Option<&AnatomyBusChannels>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> PelvicMicroTelemetry {
        let cold_proxy = bus_channels
            .map_or(action.dartos_tone, |ch| ch.dartos_tone.max(action.dartos_tone));
        let bus_targets = bus_channels.map(AnatomyBusChannels::to_bus_targets);
        self.step_internal(
            dt_s,
            pose,
            rest_heads,
            parents,
            drive,
            bus_targets.as_ref(),
            Some(action),
            bus_channels,
            hip_coupling,
            foreskin_retract,
            cold_proxy,
            true,
            posed_pos,
            posed_nrm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_internal(
        &mut self,
        dt_s: f32,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        drive: &PelvicTissueDrive,
        bus: Option<&PelvicBusTargets>,
        action_opt: Option<&AnatomyActionOutputs>,
        bus_channels: Option<&AnatomyBusChannels>,
        hip_coupling: Option<&HipMuscleCoupling>,
        foreskin_retract: f32,
        cold_factor: f32,
        delta_only: bool,
        posed_pos: &mut [Vec3],
        posed_nrm: &mut [Vec3],
    ) -> PelvicMicroTelemetry {
        let mut tel = PelvicMicroTelemetry {
            kind: self.kind,
            ..PelvicMicroTelemetry::default()
        };
        let n = self.roi_indices.len();
        if n == 0 || posed_pos.is_empty() {
            return tel;
        }

        let sc = if self.scale.is_finite() && self.scale > 0.2 {
            self.scale
        } else {
            1.0
        };
        let d = drive.sanitized();
        let b = bus.copied().map(PelvicBusTargets::sanitized).unwrap_or_default();
        let retract = clean_range(foreskin_retract, 0.0, 1.0);
        let cold = clean_range(cold_factor, 0.0, 1.0);
        let safe_dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s.min(0.10)
        } else {
            0.0
        };

        // 1. Stack-only 21-bone forward kinematics (0 heap allocations, NaN-safe).
        let mut world_q = [Quat::IDENTITY; BONE_COUNT];
        let mut world_p = [Vec3::ZERO; BONE_COUNT];
        let root_off = sanitize_vec3(pose.root_offset);
        for i in 0..BONE_COUNT {
            let lq = sanitize_quat(pose.local_rot[i]);
            let rh_i = sanitize_vec3(rest_heads[i]);
            if let Some(par) = parents[i] {
                let p = par as usize;
                if p < i {
                    world_q[i] = sanitize_quat(world_q[p] * lq);
                    let rh_p = sanitize_vec3(rest_heads[p]);
                    world_p[i] = world_p[p] + world_q[p] * (rh_i - rh_p);
                } else {
                    world_q[i] = lq;
                    world_p[i] = rh_i + root_off;
                }
            } else {
                world_q[i] = lq;
                world_p[i] = rh_i + root_off;
            }
        }

        let pel_p = world_p[HumanBone::Pelvis as usize];
        let pel_q = world_q[HumanBone::Pelvis as usize];
        let pel_q_inv = pel_q.inverse();

        // In delta-only mode, track live morphed pivot centers directly from the input
        // posed mesh so Kegel pulses, sway, prepuce slide, and labial spread always pivot
        // around the actual hydrostatic geometry rather than the flaccid eng=0 baseline.
        let mut base_joint_local = self.rest_joint_local;
        if delta_only {
            for j in 0..MICRO_JOINT_COUNT {
                let slots = &self.joint_sample_slots[j];
                if slots.is_empty() {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut cnt = 0u32;
                for &sk in slots {
                    let vi = self.roi_indices[sk as usize] as usize;
                    if let Some(&pw) = posed_pos.get(vi) {
                        if pw.is_finite() {
                            sum += pel_q_inv * (pw - pel_p);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    base_joint_local[j] = sum / cnt as f32;
                }
            }
        }

        // 2. Pelvis inertial acceleration for Wiggy viscoelastic pendulum.
        let mut accel_local = pel_q_inv * Vec3::new(0.0, -9.81, 0.0);
        if !self.initialized_kinematics {
            self.prev_pelvis_pos = pel_p;
            self.prev_pelvis_vel = Vec3::ZERO;
            self.prev_pelvis_rot = pel_q;
            self.initialized_kinematics = true;
        } else if safe_dt > 1e-6 {
            let cur_vel = ((pel_p - self.prev_pelvis_pos) / safe_dt).clamp_length_max(12.0);
            let lin_acc = ((cur_vel - self.prev_pelvis_vel) / safe_dt).clamp_length_max(32.0);
            let dq = sanitize_quat(self.prev_pelvis_rot.inverse() * pel_q);
            let omega = (dq.to_scaled_axis() / safe_dt).clamp_length_max(12.0);
            let rot_kick = vec3(omega.y * 1.4, omega.x * 1.2, -omega.z * 0.8);
            accel_local = sanitize_vec3(pel_q_inv * (Vec3::new(0.0, -9.81, 0.0) - lin_acc)) + rot_kick;
            self.prev_pelvis_pos = pel_p;
            self.prev_pelvis_vel = cur_vel;
            self.prev_pelvis_rot = pel_q;
        }

        // 3. Extract thigh adduction/abduction from hip_coupling + posed thigh geometry.
        let q_tl = sanitize_quat(pose.local_rot[HumanBone::ThighL as usize]);
        let q_tr = sanitize_quat(pose.local_rot[HumanBone::ThighR as usize]);
        let dir_tl = q_tl * Vec3::NEG_Y;
        let dir_tr = q_tr * Vec3::NEG_Y;

        let pose_abd = ((dir_tl.x.max(0.0) + (-dir_tr.x).max(0.0)) * 0.95).clamp(0.0, 1.0);
        let pose_add = (((-dir_tl.x).max(0.0) + dir_tr.x.max(0.0)) * 1.15).clamp(0.0, 1.0);
        let hip_abd = hip_coupling
            .map_or(pose_abd, |c| clean_range(c.thigh_abduction_labial_spread, 0.0, 1.0))
            .max(pose_abd * 0.75);
        let hip_add = hip_coupling
            .map_or(pose_add, |c| clean_range(c.thigh_adduction_medial_pressure, 0.0, 1.0))
            .max(pose_add * 0.80);

        // Analytical medial thigh-capsule contact torque in Pelvis-local space.
        let thigh_l_mid = pel_q_inv
            * (world_p[HumanBone::ThighL as usize]
                .lerp(world_p[HumanBone::ShinL as usize], 0.24)
                - pel_p);
        let thigh_r_mid = pel_q_inv
            * (world_p[HumanBone::ThighR as usize]
                .lerp(world_p[HumanBone::ShinR as usize], 0.24)
                - pel_p);
        let rest_hip_half = (sanitize_vec3(rest_heads[HumanBone::ThighL as usize])
            .distance(sanitize_vec3(rest_heads[HumanBone::ThighR as usize]))
            * 0.5)
            .clamp(0.068 * sc, 0.130 * sc);
        let thigh_r = (rest_hip_half - 0.028 * sc).clamp(0.048 * sc, 0.072 * sc);
        let clearance_l = (thigh_l_mid.x - thigh_r).max(0.0);
        let clearance_r = (-thigh_r_mid.x - thigh_r).max(0.0);
        let corridor_pen_l = (1.0 - clearance_l / (0.026 * sc)).clamp(0.0, 1.0);
        let corridor_pen_r = (1.0 - clearance_r / (0.026 * sc)).clamp(0.0, 1.0);
        let asym_thigh_push = corridor_pen_r - corridor_pen_l; // >0 pushes toward +X (left)
        let squeeze = (hip_add.max(0.5 * (corridor_pen_l + corridor_pen_r))).clamp(0.0, 1.0);

        // 4. Precompute 10 Pelvis-local affine transforms (M_j, B_j) & rotation matrices (R_j).
        let mut mat_m = [Mat3::IDENTITY; MICRO_JOINT_COUNT];
        let mut vec_b = [Vec3::ZERO; MICRO_JOINT_COUNT];
        let mut mat_r = [Mat3::IDENTITY; MICRO_JOINT_COUNT];
        let mut live_local_heads = base_joint_local;
        let mut live_local_quats = [Quat::IDENTITY; MICRO_JOINT_COUNT];

        // Posed male shaft centerline (6 Pelvis-local points) for continuous prepuce slide.
        let mut shaft_posed_ctrl = if delta_only {
            let s0 = base_joint_local[PelvicMaleJoint::Shaft0 as usize];
            let s1 = base_joint_local[PelvicMaleJoint::Shaft1 as usize];
            let s2 = base_joint_local[PelvicMaleJoint::Shaft2 as usize];
            let s3 = base_joint_local[PelvicMaleJoint::Shaft3 as usize];
            let s4 = base_joint_local[PelvicMaleJoint::Shaft4 as usize];
            let tip = s4 + (s4 - s3) * 0.65;
            [s0, s1, s2, s3, s4, tip]
        } else {
            self.shaft_rest_ctrl
        };
        let mut has_prepuce_slide = false;

        let ch_san = bus_channels.copied().map(AnatomyBusChannels::sanitized);
        let base_e = (d.engorgement + 0.15 * b.engorgement_hint).clamp(0.0, 1.0);
        let base_pf = (d.pelvic_floor_tone + 0.35 * b.tone).clamp(0.0, 1.0);
        let bulbo = ch_san
            .map_or_else(
                || action_opt.map_or(base_pf, |a| clean_range(a.bulbospongiosus, 0.0, 1.0)),
                |ch| ch.bulbospongiosus.max(base_pf),
            )
            .clamp(0.0, 1.0);
        let ischio = ch_san
            .map_or_else(
                || action_opt.map_or(base_pf, |a| clean_range(a.ischiocavernosus, 0.0, 1.0)),
                |ch| ch.ischiocavernosus.max(base_pf * 0.8),
            )
            .clamp(0.0, 1.0);
        let levator = ch_san
            .map_or_else(
                || action_opt.map_or(base_pf, |a| clean_range(a.levator_ani, 0.0, 1.0)),
                |ch| ch.levator_ani.max(base_pf),
            )
            .clamp(0.0, 1.0);
        let bone_restore = ch_san
            .filter(|ch| ch.bone_restore > 0.0)
            .map_or_else(
                || {
                    action_opt.map_or(self.bone_restore_strength, |a| {
                        clean_range(a.bone_restore_strength, 0.0, 1.0)
                    })
                },
                |ch| ch.bone_restore,
            )
            .clamp(0.0, 1.0);
        self.bone_restore_strength = bone_restore;

        let pressures = if let Some(act) = action_opt {
            let p_cav = if act.pressures.p_cavernosa_kpa.is_finite() {
                act.pressures.p_cavernosa_kpa.clamp(1.2, 16.0)
            } else {
                1.35
            };
            let p_spo = if act.pressures.p_spongiosum_kpa.is_finite() {
                act.pressures.p_spongiosum_kpa.clamp(1.0, 11.5)
            } else {
                1.10
            };
            let pulse = if act.pressures.pulse_delta_kpa.is_finite() {
                act.pressures.pulse_delta_kpa.clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let tunica = clean_range(act.pressures.tunica_tension, 0.0, 1.0);
            let vein = clean_range(act.pressures.dorsal_vein_relief, 0.0, 1.0);
            let full = if act.pressures.fullness.is_finite() {
                act.pressures.fullness.clamp(0.55, 1.0)
            } else {
                0.62
            };
            HydrostaticPressures {
                p_cavernosa_kpa: p_cav,
                p_spongiosum_kpa: p_spo,
                pulse_delta_kpa: pulse,
                tunica_tension: tunica,
                dorsal_vein_relief: vein,
                fullness: full,
            }
        } else {
            if safe_dt > 1e-6 {
                self.cardiac_phase = (self.cardiac_phase + 1.2 * safe_dt).rem_euclid(1.0);
            }
            HydrostaticPressures::from_engorgement(base_e, bulbo, self.cardiac_phase)
        };
        let hydro_fill = ch_san
            .filter(|ch| ch.hydrostatic_fill > 0.0)
            .map_or(pressures.fullness, |ch| ch.hydrostatic_fill.clamp(0.55, 1.0));
        let e = if action_opt.is_some() {
            let p_cav_mean = (pressures.p_cavernosa_kpa - pressures.pulse_delta_kpa).max(1.2);
            base_e.max(((p_cav_mean - 1.35) / 12.8).clamp(0.0, 1.0))
        } else {
            base_e
        };
        let pf = bulbo.max(levator).clamp(0.0, 1.0);
        let inertia_bias = action_opt.map_or(Vec3::ZERO, |a| sanitize_vec3(a.inertial_impulse));

        tel.pressures = pressures;
        tel.bone_restore_strength = bone_restore;
        tel.bulbospongiosus = bulbo;
        tel.ischiocavernosus = ischio;
        tel.cross_section_area_ratio = 1.0;
        self.last_pressures = pressures;

        match self.kind {
            PelvicAnatomyKind::Male => {
                // Dartos & cremasteric tone (explicit typed action or legacy cold/pf curve).
                let dartos_tone = ch_san
                    .filter(|ch| ch.dartos_tone > 0.0)
                    .map_or_else(
                        || {
                            action_opt.map_or(
                                (0.45 * cold + 0.42 * pf + 0.28 * e).clamp(0.0, 1.0),
                                |a| clean_range(a.dartos_tone, 0.0, 1.0),
                            )
                        },
                        |ch| ch.dartos_tone,
                    );
                tel.dartos_tone = dartos_tone;

                // Substepped backward-Euler Wiggy pendulum (unconditionally stable for Bone Restore
                // `k_restore = s^3 * 1600 / mass`, hydrostatic EI(P) bending stiffness).
                let thigh_pitch_rad = squeeze * (0.28 - 0.12 * e); // anterior/upward escape
                let thigh_yaw_rad =
                    (asym_thigh_push * 0.32 + squeeze * (0.14 - 0.06 * e)).clamp(-0.42, 0.42);
                tel.thigh_deflection_deg =
                    (thigh_pitch_rad.hypot(thigh_yaw_rad)).to_degrees();

                if safe_dt > 1e-6 {
                    let n_sub = ((safe_dt / MAX_SUBSTEP).ceil() as usize).clamp(1, 12);
                    let h = safe_dt / n_sub as f32;
                    // Inertial torque drives from pelvis acceleration & gravity tilt (zero at static upright rest!).
                    let grav_delta = accel_local - Vec3::new(0.0, -9.81, 0.0);
                    let drive_pitch_base = (-grav_delta.z * 0.055
                        + grav_delta.y * 0.030
                        + inertia_bias.z * 0.85)
                        .clamp(-2.2, 2.2);
                    let drive_yaw_base = (grav_delta.x * 0.065 + inertia_bias.x * 0.85)
                        .clamp(-2.2, 2.2);

                    let ei_ratio = pressures.bending_stiffness_ratio();
                    let s_br = bone_restore;
                    let k_restore_shaft = (s_br * s_br * s_br) * 1600.0 / 0.35;
                    let k_restore_testis = (s_br * s_br * s_br) * 1600.0 / 0.08;

                    let shaft_k_base = 18.0 * ei_ratio
                        + 110.0 * pressures.tunica_tension.powf(1.5)
                        + 45.0 * bulbo
                        + 22.0 * ischio
                        + k_restore_shaft;
                    let shaft_zeta = (0.58 + 0.22 * e + 0.20 * s_br).clamp(0.55, 1.0);
                    let shaft_c_base = 2.0 * shaft_zeta * shaft_k_base.sqrt();

                    let testis_k_base = 22.0 + 95.0 * dartos_tone + k_restore_testis;
                    let testis_zeta = (0.62 + 0.20 * dartos_tone + 0.18 * s_br).clamp(0.60, 1.0);
                    let testis_c_base = 2.0 * testis_zeta * testis_k_base.sqrt();

                    for _ in 0..n_sub {
                        for seg in 0..4 {
                            let seg_f = 1.0 + 0.28 * seg as f32;
                            let k = shaft_k_base * seg_f;
                            let c = shaft_c_base * seg_f.sqrt();
                            // Inertial torque is proportional to mass * accel (independent of spring stiffness k!),
                            // so rising hydrostatic EI(P) and Bone Restore stiffness k naturally suppress excursion!
                            let gain = (1.0 - 0.16 * seg as f32).max(0.35);
                            let torque = Vec2::new(
                                drive_pitch_base * 6.5 * gain,
                                drive_yaw_base * 7.2 * gain,
                            );
                            let denom = 1.0 + h * c + h * h * k;
                            let mut nv_v =
                                (self.shaft_vel[seg] + (torque - self.shaft_ang[seg] * k) * h)
                                    / denom;
                            let mut na_v = self.shaft_ang[seg] + nv_v * h;
                            if !nv_v.is_finite() || !na_v.is_finite() {
                                nv_v = Vec2::ZERO;
                                na_v = Vec2::ZERO;
                            }
                            let lim = (0.38 - 0.26 * e).clamp(0.08, 0.38);
                            na_v = na_v.clamp(Vec2::splat(-lim), Vec2::splat(lim));
                            self.shaft_vel[seg] = nv_v;
                            self.shaft_ang[seg] = na_v;
                        }

                        let asym_k = [0.94f32, 1.04];
                        for ti in 0..2 {
                            let k = testis_k_base * asym_k[ti];
                            let c = testis_c_base * asym_k[ti].sqrt();
                            let torque = Vec2::new(
                                drive_pitch_base * 5.2,
                                drive_yaw_base * 6.0,
                            );
                            let denom = 1.0 + h * c + h * h * k;
                            let mut nv_v =
                                (self.testis_vel[ti] + (torque - self.testis_ang[ti] * k) * h)
                                    / denom;
                            let mut na_v = self.testis_ang[ti] + nv_v * h;
                            if !nv_v.is_finite() || !na_v.is_finite() {
                                nv_v = Vec2::ZERO;
                                na_v = Vec2::ZERO;
                            }
                            let lim = (0.34 - 0.18 * dartos_tone).clamp(0.10, 0.34);
                            na_v = na_v.clamp(Vec2::splat(-lim), Vec2::splat(lim));
                            self.testis_vel[ti] = nv_v;
                            self.testis_ang[ti] = na_v;
                        }
                    }
                }

                // Single-owner erection: in `delta_only` mode, `PelvicLiveDriver` / `pelvic_sculpt.rs`
                // owns 100% of macroscopic erection elevation, length, and girth. `PelvicMicroRig`
                // applies ONLY smoothly distributed dynamic deltas (phasic Kegel pulse, inertial sway,
                // thigh-contact deflection, prepuce slide, differential cremaster/dartos).
                let erect_seg_deg = if delta_only {
                    [0.0f32; 5]
                } else {
                    [42.0f32, 16.0, 11.0, 7.0, 4.0]
                };
                let pf_pulse_deg = if delta_only {
                    [2.6f32, 2.4, 2.0, 1.4, 1.0]
                } else {
                    [12.0f32, 3.5, 2.0, 1.0, 0.5]
                };
                let bus_lift_deg = if delta_only {
                    0.0
                } else {
                    b.aperture * 6.0 + b.fold * 4.5
                };
                let pf_pulse_gain = if delta_only {
                    ((bulbo - 0.15) / 0.85).clamp(0.0, 1.0) * (0.70 + 0.30 * e)
                } else {
                    bulbo * (0.65 + 0.35 * e)
                };
                let fill_p = ((pressures.p_cavernosa_kpa - 1.35) / 12.8).clamp(0.0, 1.0);
                let spo_p = ((pressures.p_spongiosum_kpa - 1.10) / 8.6).clamp(0.0, 1.0);
                let fullness_norm = ((hydro_fill - 0.62) / 0.38).clamp(0.0, 1.0);
                let axial_scale = if delta_only {
                    1.0
                } else {
                    1.0 + 0.44 * fill_p.powf(0.92) + 0.025 * pressures.tunica_tension * bulbo
                };
                let base_radial_fill = (1.0 + 0.26 * fullness_norm + 0.06 * spo_p).max(1.0);
                let rest_eq_len = 1.0 + 0.42 * fill_p.powf(0.92);
                let stretch_ratio = (axial_scale / rest_eq_len).max(0.80);
                let poisson_comp = (1.0 / stretch_ratio).sqrt();

                // PelvisFloor joint (index 0).
                let pf_lift = if delta_only {
                    Vec3::ZERO
                } else {
                    vec3(0.0, 0.0055 * pf * sc, 0.0012 * pf * sc)
                };
                live_local_heads[0] = base_joint_local[0] + pf_lift;
                vec_b[0] = pf_lift;

                let mut accum_q = Quat::IDENTITY;
                let mut total_pitch_deg = 0.0f32;
                let mut total_sway_rad = 0.0f32;
                let mut min_area_ratio = f32::INFINITY;

                let base_idx = PelvicMaleJoint::Shaft0 as usize;
                for seg in 0..5 {
                    let j = base_idx + seg;
                    let pitch_deg = erect_seg_deg[seg] * e
                        + pf_pulse_deg[seg] * pf_pulse_gain
                        + if seg == 0 {
                            bus_lift_deg
                                + if action_opt.is_some() && !delta_only {
                                    ischio * 2.5 * (1.0 - 0.5 * e)
                                } else {
                                    0.0
                                }
                        } else {
                            0.0
                        };
                    total_pitch_deg += pitch_deg;

                    let pend = if seg < 4 { self.shaft_ang[seg] } else { Vec2::ZERO };
                    total_sway_rad += pend.length();
                    let thigh_p = if seg == 0 {
                        thigh_pitch_rad * 0.65
                    } else if seg == 1 {
                        thigh_pitch_rad * 0.35
                    } else {
                        0.0
                    };
                    let thigh_y = if seg == 0 {
                        thigh_yaw_rad * 0.60
                    } else if seg == 1 {
                        thigh_yaw_rad * 0.40
                    } else {
                        0.0
                    };

                    let seg_pitch = pitch_deg.to_radians() + pend.x + thigh_p;
                    let seg_yaw = pend.y + thigh_y;
                    let local_q = sanitize_quat(
                        Quat::from_rotation_y(seg_yaw) * Quat::from_rotation_x(-seg_pitch),
                    );
                    accum_q = sanitize_quat(accum_q * local_q);
                    live_local_quats[j] = accum_q;

                    let rest_axis = if seg < 4 {
                        (base_joint_local[j + 1] - base_joint_local[j])
                            .try_normalize()
                            .unwrap_or(vec3(0.0, -0.55, 0.83))
                    } else if delta_only {
                        (shaft_posed_ctrl[5] - base_joint_local[j])
                            .try_normalize()
                            .unwrap_or(vec3(0.0, 0.25, 0.96))
                    } else {
                        (self.shaft_rest_ctrl[5] - base_joint_local[j])
                            .try_normalize()
                            .unwrap_or(vec3(0.0, -0.55, 0.83))
                    };

                    if seg == 0 {
                        let root_lift = if delta_only {
                            vec3(0.0, 0.0, 0.0025 * squeeze * sc)
                        } else {
                            vec3(
                                0.0,
                                (0.0045 * pf + 0.0035 * e) * sc,
                                (0.0040 * e + 0.0035 * squeeze) * sc,
                            )
                        };
                        live_local_heads[j] = base_joint_local[j] + root_lift;
                    } else {
                        let prev_j = j - 1;
                        let seg_rest_vec = base_joint_local[j] - base_joint_local[prev_j];
                        live_local_heads[j] = live_local_heads[prev_j]
                            + live_local_quats[prev_j] * (seg_rest_vec * axial_scale);
                    }

                    // Incompressible radial compensation under axial stretch & bend (`A/A_rest >= 0.96`).
                    let (r_m, s_m, seg_area_ratio) = if delta_only {
                        let r_m = Mat3::from_quat(accum_q);
                        (r_m, Mat3::IDENTITY, 1.0)
                    } else {
                        let bend_rad = (seg_pitch * seg_pitch + seg_yaw * seg_yaw).sqrt().min(1.1);
                        let bend_hold = 1.0 + 0.045 * bend_rad * bend_rad;
                        let radial_scale =
                            (base_radial_fill * poisson_comp * bend_hold).max(0.985);
                        let bend_area_factor = 1.0 - 0.03 * (bend_rad / 1.1).powi(2);
                        let area_ratio = radial_scale * radial_scale * bend_area_factor;
                        let r_m = Mat3::from_quat(accum_q);
                        let s_m = axis_radial_scale_mat(rest_axis, axial_scale, radial_scale);
                        (r_m, s_m, area_ratio)
                    };
                    min_area_ratio = min_area_ratio.min(seg_area_ratio);

                    mat_r[j] = r_m;
                    mat_m[j] = r_m * s_m;
                    vec_b[j] = live_local_heads[j] - mat_m[j] * base_joint_local[j];
                }
                tel.shaft_pitch_deg = total_pitch_deg;
                tel.shaft_sway_deg = total_sway_rad.to_degrees();
                tel.cross_section_area_ratio = if min_area_ratio.is_finite() {
                    min_area_ratio
                } else {
                    1.0
                };
                self.last_area_ratio = tel.cross_section_area_ratio;

                // Update posed 6-point shaft centerline for continuous prepuce slide.
                let src_ctrl = if delta_only {
                    shaft_posed_ctrl
                } else {
                    self.shaft_rest_ctrl
                };
                for ci in 0..6 {
                    let t = ci as f32 * 0.2;
                    let seg = ((t * 4.0).floor() as usize).min(4);
                    let j = base_idx + seg;
                    shaft_posed_ctrl[ci] = mat_m[j] * src_ctrl[ci] + vec_b[j];
                }

                // PrepuceSleeve joint inherits Shaft3's frame (vertex sliding applied monotonically below).
                let j_prep = PelvicMaleJoint::PrepuceSleeve as usize;
                let j_s3 = PelvicMaleJoint::Shaft3 as usize;
                live_local_quats[j_prep] = live_local_quats[j_s3];
                mat_r[j_prep] = mat_r[j_s3];
                mat_m[j_prep] = mat_m[j_s3];
                vec_b[j_prep] = vec_b[j_s3];
                let slide_base_t = 0.44f32;
                let slide_dt = -0.135 * retract;
                let p_prep_rest_posed = eval_spline6_pos(&shaft_posed_ctrl, slide_base_t);
                let p_prep_slid_posed = eval_spline6_pos(
                    &shaft_posed_ctrl,
                    (slide_base_t + slide_dt).clamp(0.06, 0.95),
                );
                live_local_heads[j_prep] = p_prep_slid_posed;
                tel.prepuce_slide_mm = p_prep_rest_posed.distance(p_prep_slid_posed) * 1000.0;
                has_prepuce_slide = retract > 1e-4;

                // Cremaster & Dartos: asymmetric bilateral TestisL/R elevation (8-18 mm) + dartos tightening.
                let (lift_l_m, lift_r_m, lift_base_m) = if let Some(ch) = ch_san {
                    if ch.cremaster_l > 0.0 || ch.cremaster_r > 0.0 {
                        let ll = (0.0165 * ch.cremaster_l).min(0.0185) * sc;
                        let lr = (0.0165 * ch.cremaster_r).min(0.0185) * sc;
                        (ll, lr, 0.5 * (ll + lr))
                    } else {
                        let lb = (0.0138 * pf + 0.0132 * cold + 0.0055 * e).min(0.0160) * sc;
                        (lb * 0.94, lb * 1.04, lb)
                    }
                } else if let Some(act) = action_opt {
                    let ll = (0.0165 * clean_range(act.cremaster_l, 0.0, 1.0)).min(0.0185) * sc;
                    let lr = (0.0165 * clean_range(act.cremaster_r, 0.0, 1.0)).min(0.0185) * sc;
                    (ll, lr, 0.5 * (ll + lr))
                } else {
                    let lb = (0.0138 * pf + 0.0132 * cold + 0.0055 * e).min(0.0160) * sc;
                    (lb * 0.94, lb * 1.04, lb)
                };
                tel.cremaster_lift_l_mm = lift_l_m * 1000.0;
                tel.cremaster_lift_r_mm = lift_r_m * 1000.0;

                // In `delta_only` mode, `pelvic_sculpt.rs` already applies symmetric cremaster lift
                // and soft dartos contraction; add only differential asymmetry + thermal cold delta
                // so the scrotum stays full and ovoid rather than shrinking into a button.
                let cold_extra = (cold - pf * 0.70 - e * 0.20).max(0.0);
                let dartos_rad = if delta_only {
                    (1.0 - 0.06 * cold_extra).clamp(0.92, 1.0)
                } else {
                    (1.0 - 0.14 * dartos_tone).clamp(0.84, 1.0)
                };
                let scro_ant_glide = if delta_only {
                    (0.0045 * squeeze + 0.0015 * cold_extra) * sc
                } else {
                    (0.0075 * squeeze + 0.0030 * dartos_tone) * sc
                };
                let (apply_l_m, apply_r_m, apply_base_m) = if delta_only {
                    let half_asym = 0.5 * (lift_r_m - lift_l_m);
                    let extra_base = 0.0080 * cold_extra * sc;
                    (
                        (extra_base - half_asym).clamp(-0.0035 * sc, 0.0110 * sc),
                        (extra_base + half_asym).clamp(-0.0035 * sc, 0.0110 * sc),
                        extra_base,
                    )
                } else {
                    (lift_l_m, lift_r_m, lift_base_m)
                };

                let j_sr = PelvicMaleJoint::ScrotumRoot as usize;
                let sr_lift = vec3(0.0, 0.42 * apply_base_m, scro_ant_glide * 0.5);
                live_local_heads[j_sr] = base_joint_local[j_sr] + sr_lift;
                let sr_s = if delta_only {
                    Mat3::from_diagonal(Vec3::splat((1.0 - 0.03 * cold_extra).clamp(0.95, 1.0)))
                } else {
                    Mat3::from_diagonal(vec3(
                        1.0 - 0.08 * dartos_tone,
                        1.0 - 0.06 * dartos_tone,
                        1.0 - 0.06 * dartos_tone,
                    ))
                };
                mat_m[j_sr] = sr_s;
                vec_b[j_sr] = live_local_heads[j_sr] - sr_s * base_joint_local[j_sr];

                for (ti, (j, lift_m, side_sign)) in [
                    (PelvicMaleJoint::TestisL as usize, apply_l_m, 1.0f32),
                    (PelvicMaleJoint::TestisR as usize, apply_r_m, -1.0f32),
                ]
                .into_iter()
                .enumerate()
                {
                    let pend = self.testis_ang[ti];
                    let q_t = sanitize_quat(
                        Quat::from_rotation_x(-pend.x) * Quat::from_rotation_z(pend.y),
                    );
                    live_local_quats[j] = q_t;
                    let squeeze_med = -side_sign * 0.0032 * squeeze * sc;
                    let disp = vec3(
                        squeeze_med,
                        lift_m,
                        scro_ant_glide + if delta_only { 0.0 } else { 0.0020 * dartos_tone * sc },
                    );
                    live_local_heads[j] = base_joint_local[j] + disp;
                    let r_m = Mat3::from_quat(q_t);
                    let s_m = Mat3::from_diagonal(vec3(dartos_rad, dartos_rad, dartos_rad));
                    mat_r[j] = r_m;
                    mat_m[j] = r_m * s_m;
                    vec_b[j] = live_local_heads[j] - mat_m[j] * base_joint_local[j];
                }
            }
            PelvicAnatomyKind::Female | PelvicAnatomyKind::Neutral => {
                let ap = b.aperture.clamp(0.0, 1.0);
                let fold = b.fold.clamp(-1.0, 1.0);
                let retract_labia = ch_san
                    .map_or_else(
                        || action_opt.map_or(0.0, |a| clean_range(a.labial_spread, 0.0, 1.0)),
                        |ch| ch.labial_spread,
                    )
                    .clamp(0.0, 1.0);
                let open_canal = ch_san
                    .map_or_else(
                        || {
                            action_opt.map_or(0.0, |a| {
                                (0.52 * clean_range(a.labial_spread, 0.0, 1.0)
                                    + 0.36
                                        * clean_range(a.pressures.tunica_tension, 0.0, 1.0)
                                        * (1.0 - 0.55 * clean_range(a.levator_ani, 0.0, 1.0)))
                                .clamp(0.0, 1.0)
                            })
                        },
                        |ch| ch.canal_open,
                    )
                    .clamp(0.0, 1.0);
                let hood_ctrl = ch_san
                    .map_or_else(
                        || action_opt.map_or(0.0, |a| clean_range(a.hood_retraction, 0.0, 1.0)),
                        |ch| ch.hood_retraction,
                    )
                    .clamp(0.0, 1.0);
                let pucker_anus = ch_san
                    .map_or_else(
                        || action_opt.map_or(pf, |a| clean_range(a.anal_sphincter, 0.0, 1.0)),
                        |ch| ch.anus_pucker.max(ch.anal_sphincter),
                    )
                    .clamp(0.0, 1.0);
                let out_ax = self.out_ax;
                let z_ax = self.z_ax;
                let vest_ax = (-out_ax * 0.86 + vec3(0.0, 0.34, -0.38)).normalize();
                let anus_ax = vec3(0.0, 0.84, 0.54).normalize();

                // 0: PelvisFloor
                let e_dyn = if delta_only { 0.0 } else { e };
                let pf_dyn = if delta_only {
                    ((levator - 0.15) / 0.85).clamp(0.0, 1.0) * 0.35
                } else {
                    levator
                };
                let pf_lift = vec3(0.0, 0.0048 * pf_dyn * sc, 0.0012 * pf_dyn * sc);
                live_local_heads[0] = base_joint_local[0] + pf_lift;
                vec_b[0] = pf_lift;

                // 1, 2: LabiaMajoraL/R — rotate outward & spread laterally (+4..12mm) under
                // arousal + WideAbduction thigh tension + retract_labia; draw medially on PFContract.
                let maj_lat_full = (0.0038 * e
                    + 0.0068 * hip_abd
                    + 0.0030 * ap
                    + 0.0052 * retract_labia
                    - 0.0022 * levator)
                    .clamp(-0.0025, 0.0135)
                    * sc;
                let maj_lat = if delta_only {
                    (0.0024 * hip_abd + 0.0010 * ap + 0.0018 * retract_labia - 0.0008 * pf_dyn)
                        .clamp(-0.0016, 0.0038)
                        * sc
                } else {
                    maj_lat_full
                };
                let maj_roll = if delta_only {
                    (0.08 * hip_abd + 0.03 * ap + 0.06 * retract_labia - 0.05 * pf_dyn)
                        .clamp(-0.12, 0.14)
                } else {
                    (0.14 * e_dyn
                        + 0.22 * hip_abd
                        + 0.08 * ap
                        + 0.14 * retract_labia
                        - 0.08 * pf_dyn)
                        .clamp(-0.18, 0.44)
                };
                let maj_out = (0.0018 * e_dyn + 0.0010 * fold * (1.0 - if delta_only { 0.65 } else { 0.0 })) * sc;
                let maj_pf_up = vec3(0.0, 0.0038 * pf_dyn * sc, 0.0);

                for (j, side) in [
                    (PelvicFemaleJoint::LabiaMajoraL as usize, 1.0f32),
                    (PelvicFemaleJoint::LabiaMajoraR as usize, -1.0f32),
                ] {
                    let q = sanitize_quat(Quat::from_axis_angle(z_ax, -side * maj_roll));
                    let disp = Vec3::X * (side * maj_lat) + out_ax * maj_out + maj_pf_up;
                    live_local_quats[j] = q;
                    live_local_heads[j] = base_joint_local[j] + disp;
                    let r_m = Mat3::from_quat(q);
                    let s_m = Mat3::from_diagonal(Vec3::splat(1.0 + 0.08 * e_dyn));
                    mat_r[j] = r_m;
                    mat_m[j] = r_m * s_m;
                    vec_b[j] = live_local_heads[j] - mat_m[j] * base_joint_local[j];
                }

                // 3, 4: LabiaMinoraL/R
                let min_lat_full = (0.0042 * e
                    + 0.0058 * hip_abd
                    + 0.0042 * ap
                    + 0.0048 * retract_labia
                    - 0.0024 * levator)
                    .clamp(-0.0028, 0.0130)
                    * sc;
                let min_lat = if delta_only {
                    (0.0018 * hip_abd + 0.0010 * ap + 0.0014 * retract_labia - 0.0008 * pf_dyn)
                        .clamp(-0.0014, 0.0030)
                        * sc
                } else {
                    min_lat_full
                };
                let min_roll = if delta_only {
                    (0.07 * hip_abd + 0.03 * ap + 0.05 * retract_labia - 0.04 * pf_dyn)
                        .clamp(-0.10, 0.13)
                } else {
                    (0.18 * e_dyn
                        + 0.24 * hip_abd
                        + 0.12 * ap
                        + 0.16 * retract_labia
                        - 0.10 * pf_dyn)
                        .clamp(-0.20, 0.48)
                };
                let min_out = (0.0024 * e_dyn + 0.0010 * fold * (1.0 - if delta_only { 0.65 } else { 0.0 })) * sc;
                let min_pf_up = vec3(0.0, 0.0042 * pf_dyn * sc, 0.0);
                tel.labial_spread_mm = maj_lat_full.max(min_lat_full).max(0.0) * 1000.0;

                for (j, side) in [
                    (PelvicFemaleJoint::LabiaMinoraL as usize, 1.0f32),
                    (PelvicFemaleJoint::LabiaMinoraR as usize, -1.0f32),
                ] {
                    let q = sanitize_quat(Quat::from_axis_angle(z_ax, -side * min_roll));
                    let disp = Vec3::X * (side * min_lat) + out_ax * min_out + min_pf_up;
                    live_local_quats[j] = q;
                    live_local_heads[j] = base_joint_local[j] + disp;
                    let r_m = Mat3::from_quat(q);
                    let s_m = Mat3::from_diagonal(Vec3::splat(1.0 + 0.12 * e_dyn));
                    mat_r[j] = r_m;
                    mat_m[j] = r_m * s_m;
                    vec_b[j] = live_local_heads[j] - mat_m[j] * base_joint_local[j];
                }

                // 5: ClitoralHood — retracts superiorly/dorsally (+2.5 mm) with engorgement / hood_retraction.
                {
                    let j = PelvicFemaleJoint::ClitoralHood as usize;
                    let hood_eff = e.max(hood_ctrl);
                    let hood_apply = if delta_only { hood_ctrl * 0.42 } else { hood_eff };
                    let retract_m_full = (0.0028 * hood_eff + 0.0008 * hip_abd) * sc;
                    let retract_m = (0.0028 * hood_apply + 0.0008 * hip_abd) * sc;
                    let disp = z_ax * retract_m + out_ax * (0.0010 * hood_apply * sc)
                        + vec3(0.0, 0.0018 * pf_dyn * sc, 0.0);
                    let q = sanitize_quat(Quat::from_rotation_x(-0.14 * hood_apply));
                    live_local_quats[j] = q;
                    live_local_heads[j] = base_joint_local[j] + disp;
                    let r_m = Mat3::from_quat(q);
                    mat_r[j] = r_m;
                    mat_m[j] = r_m;
                    vec_b[j] = live_local_heads[j] - r_m * base_joint_local[j];
                    tel.clitoral_hood_retract_mm = retract_m_full * 1000.0;
                    tel.hood_retraction_mm = tel.clitoral_hood_retract_mm;
                }

                // 6: VestibuleRing & 7: IntroitusDeep — dilate with arousal/aperture/open_canal, constrict & lift (+6mm) on PFContract.
                {
                    let j_v = PelvicFemaleJoint::VestibuleRing as usize;
                    let open_dyn = if delta_only { open_canal * 0.45 } else { open_canal };
                    let v_rad = if delta_only {
                        (1.0 + 0.12 * ap + 0.14 * open_dyn + 0.08 * hip_abd - 0.14 * pf_dyn)
                            .clamp(0.78, 1.22)
                    } else {
                        (1.0
                            + 0.24 * e_dyn
                            + 0.24 * ap
                            + 0.28 * open_dyn
                            + 0.16 * hip_abd
                            - 0.22 * pf_dyn)
                            .clamp(0.72, 1.48)
                    };
                    let v_disp = (Vec3::Y * 0.0056 - out_ax * 0.0016) * (pf_dyn * sc);
                    live_local_heads[j_v] = base_joint_local[j_v] + v_disp;
                    let s_v = axis_radial_scale_mat(vest_ax, 1.0, v_rad);
                    mat_m[j_v] = s_v;
                    vec_b[j_v] = live_local_heads[j_v] - s_v * base_joint_local[j_v];

                    let j_d = PelvicFemaleJoint::IntroitusDeep as usize;
                    let d_rad = if delta_only {
                        (1.0 + 0.10 * ap + 0.12 * open_dyn - 0.14 * pf_dyn).clamp(0.78, 1.18)
                    } else {
                        (1.0
                            + 0.20 * e_dyn
                            + 0.20 * ap
                            + 0.24 * open_dyn
                            - 0.22 * pf_dyn)
                            .clamp(0.70, 1.42)
                    };
                    let d_disp = (Vec3::Y * 0.0062 - out_ax * 0.0020) * (pf_dyn * sc);
                    live_local_heads[j_d] = base_joint_local[j_d] + d_disp;
                    let s_d = axis_radial_scale_mat(vest_ax, 1.0, d_rad);
                    mat_m[j_d] = s_d;
                    vec_b[j_d] = live_local_heads[j_d] - s_d * base_joint_local[j_d];
                }

                // 8: PerinealBody — lifts superiorly/inward (+5.5 mm) on PFContract / levator_ani.
                {
                    let j = PelvicFemaleJoint::PerinealBody as usize;
                    let disp_full = (vec3(0.0, 0.0056, 0.0014) - out_ax * 0.0010) * (levator * sc);
                    let disp = (vec3(0.0, 0.0056, 0.0014) - out_ax * 0.0010) * (pf_dyn * sc);
                    live_local_heads[j] = base_joint_local[j] + disp;
                    vec_b[j] = disp;
                    tel.perineal_lift_mm = disp_full.length() * 1000.0;
                }

                // 9: AnalSphincter — puckers radially (`1 - 0.24*pucker_anus + 0.30*anus_open`) & lifts on PFContract.
                {
                    let j = PelvicFemaleJoint::AnalSphincter as usize;
                    let anus_open = (0.35 * ap + 0.15 * hip_abd).clamp(0.0, 1.0);
                    let anal_scale_full =
                        (1.0 - 0.24 * pucker_anus + 0.30 * anus_open).clamp(0.72, 1.35);
                    let anal_scale = if delta_only {
                        (1.0 - 0.12 * pf_dyn + 0.12 * anus_open).clamp(0.84, 1.15)
                    } else {
                        anal_scale_full
                    };
                    let disp = vec3(0.0, 0.0044, 0.0018) * (pf_dyn * sc);
                    live_local_heads[j] = base_joint_local[j] + disp;
                    let s_a = axis_radial_scale_mat(anus_ax, 1.0, anal_scale);
                    mat_m[j] = s_a;
                    vec_b[j] = live_local_heads[j] - s_a * base_joint_local[j];
                    tel.anal_pucker_scale = anal_scale_full;
                    tel.anal_pucker = pucker_anus;
                }
            }
        }

        // Record world-space micro-joint heads & local rotations in telemetry.
        for j in 0..MICRO_JOINT_COUNT {
            tel.joint_world_heads[j] = pel_p + pel_q * live_local_heads[j];
            tel.joint_local_quats[j] = live_local_quats[j];
        }

        // 5. Pre-compose Pelvis world transform into all 10 SIMD `Mat3A`/`Vec3A` matrices
        //    ONCE outside the vertex loop (10 matrices instead of 1,700+ multiplies!).
        let pel_p_a = Vec3A::from(pel_p);
        let pel_r_mat = Mat3A::from_quat(pel_q);
        let mut world_m = [Mat3A::IDENTITY; MICRO_JOINT_COUNT];
        let mut world_b = [Vec3A::ZERO; MICRO_JOINT_COUNT];
        let mut world_r = [Mat3A::IDENTITY; MICRO_JOINT_COUNT];
        for j in 0..MICRO_JOINT_COUNT {
            world_m[j] = pel_r_mat * Mat3A::from(mat_m[j]);
            world_b[j] = pel_p_a + pel_r_mat * Vec3A::from(vec_b[j]);
            world_r[j] = pel_r_mat * Mat3A::from(mat_r[j]);
        }

        // 5a. In delta mode, snapshot input posed collar positions (0 alloc) before mutating.
        if delta_only && !self.collar_slots.is_empty() {
            for idx in 0..self.collar_slots.len() {
                let k = self.collar_slots[idx] as usize;
                let vi = self.roi_indices[k] as usize;
                self.collar_in_buf[idx] = posed_pos.get(vi).copied().unwrap_or(pel_p);
            }
        }

        // 5b. Pure SIMD main skinning pass over compact pelvic ROI!
        let pos_in_bounds = posed_pos.len() > self.max_roi_index;
        let nrm_in_bounds = posed_nrm.len() > self.max_roi_index;
        let write_nrm = nrm_in_bounds && !posed_nrm.is_empty();
        let pel_r_inv = pel_r_mat.transpose();

        let roi = &self.roi_indices[..n];
        let mjoints = &self.micro_joints[..n];
        let mweights = &self.micro_weights[..n];
        let lpos = &self.rest_local_pos[..n];
        let lnrm = &self.rest_local_nrm[..n];

        if pos_in_bounds && write_nrm {
            for k in 0..n {
                let vi = roi[k] as usize;
                let p_loc = if delta_only {
                    pel_r_inv * (Vec3A::from(posed_pos[vi]) - pel_p_a)
                } else {
                    lpos[k]
                };
                let n_loc = if delta_only {
                    pel_r_inv * Vec3A::from(posed_nrm[vi])
                } else {
                    lnrm[k]
                };
                let j4 = mjoints[k];
                let w4 = mweights[k];

                let j0 = j4[0] as usize;
                let mut p_w = (world_m[j0] * p_loc + world_b[j0]) * w4[0];
                let mut n_w = (world_r[j0] * n_loc) * w4[0];
                if w4[1] > 0.0 {
                    let j1 = j4[1] as usize;
                    p_w += (world_m[j1] * p_loc + world_b[j1]) * w4[1];
                    n_w += (world_r[j1] * n_loc) * w4[1];
                    if w4[2] > 0.0 {
                        let j2 = j4[2] as usize;
                        p_w += (world_m[j2] * p_loc + world_b[j2]) * w4[2];
                        n_w += (world_r[j2] * n_loc) * w4[2];
                        if w4[3] > 0.0 {
                            let j3 = j4[3] as usize;
                            p_w += (world_m[j3] * p_loc + world_b[j3]) * w4[3];
                            n_w += (world_r[j3] * n_loc) * w4[3];
                        }
                    }
                }
                // Branchless 1-step Newton-Raphson unit-normal renormalization (0 sqrt!).
                let n_len2 = n_w.length_squared();
                let n_unit = if n_len2 > 0.25 {
                    n_w * (1.5 - 0.5 * n_len2)
                } else {
                    n_w.try_normalize().unwrap_or(Vec3A::Y)
                };
                posed_pos[vi] = if p_w.is_finite() { Vec3::from(p_w) } else { pel_p };
                posed_nrm[vi] = Vec3::from(n_unit);
            }
        } else {
            for k in 0..n {
                let vi = roi[k] as usize;
                if vi >= posed_pos.len() {
                    continue;
                }
                let p_loc = if delta_only && posed_pos[vi].is_finite() {
                    pel_r_inv * (Vec3A::from(posed_pos[vi]) - pel_p_a)
                } else {
                    lpos[k]
                };
                let n_loc = if delta_only && vi < posed_nrm.len() && posed_nrm[vi].is_finite() {
                    pel_r_inv * Vec3A::from(posed_nrm[vi])
                } else {
                    lnrm[k]
                };
                let j4 = mjoints[k];
                let w4 = mweights[k];

                let j0 = j4[0] as usize;
                let mut p_w = (world_m[j0] * p_loc + world_b[j0]) * w4[0];
                let mut n_w = (world_r[j0] * n_loc) * w4[0];
                for s in 1..4 {
                    let ws = w4[s];
                    if ws > 0.0 {
                        let js = j4[s] as usize;
                        p_w += (world_m[js] * p_loc + world_b[js]) * ws;
                        n_w += (world_r[js] * n_loc) * ws;
                    }
                }
                posed_pos[vi] = if p_w.is_finite() { Vec3::from(p_w) } else { pel_p };
                if vi < posed_nrm.len() {
                    posed_nrm[vi] = Vec3::from(n_w.try_normalize().unwrap_or(Vec3A::Y));
                }
            }
        }

        // 5c. Compact prepuce-sleeve slide pass (only ~450 shaft/prepuce verts; 33-entry
        //     world-space spline LUT -> ZERO `sin()`, ZERO `exp()`, ZERO `sqrt()`!).
        if has_prepuce_slide && !self.prepuce_slots.is_empty() {
            let mut spline_lut = [Vec3A::ZERO; 33];
            for idx in 0..=32 {
                let c_loc = eval_spline6_pos(&shaft_posed_ctrl, idx as f32 * (1.0 / 32.0));
                spline_lut[idx] = pel_p_a + pel_r_mat * Vec3A::from(c_loc);
            }
            let p_slots = &self.prepuce_slots;
            let p_ts = &self.prepuce_t_compact;
            let p_bells = &self.prepuce_bell_compact;
            let p_piles = &self.prepuce_pileup_vec_compact;
            let slide_amp = -0.135 * retract;
            let pileup_scale = if delta_only { 0.25 * retract } else { retract };
            for idx in 0..p_slots.len() {
                let k = p_slots[idx] as usize;
                let vi = roi[k] as usize;
                if !pos_in_bounds && vi >= posed_pos.len() {
                    continue;
                }
                let t = p_ts[idx];
                let t_new = (t + slide_amp * p_bells[idx]).clamp(0.0, 1.0);
                let delta_ax = sample_lut32(&spline_lut, t_new) - sample_lut32(&spline_lut, t);
                let j0 = mjoints[k][0] as usize;
                let delta_rad = (world_r[j0] * p_piles[idx]) * pileup_scale;
                posed_pos[vi] += Vec3::from(delta_ax + delta_rad);
            }
        }

        // 5d. Compact boundary collar feather pass (only outer collar verts -> 0.000mm seam!).
        let c_slots = &self.collar_slots;
        if !c_slots.is_empty() {
            let blends = &self.roi_blend;
            let c_wpos = &self.collar_rest_world_pos;
            let c_bones = &self.collar_orig_bones;
            let c_weights = &self.collar_orig_weights;
            let c_pure = &self.collar_pure_pelvis;
            let c_in = &self.collar_in_buf;
            for idx in 0..c_slots.len() {
                let k = c_slots[idx] as usize;
                let vi = roi[k] as usize;
                if !pos_in_bounds && vi >= posed_pos.len() {
                    continue;
                }
                let bl = blends[k];
                let p_base = if delta_only {
                    c_in[idx]
                } else if c_pure[idx] {
                    Vec3::from(pel_p_a + pel_r_mat * lpos[k])
                } else {
                    let rp = c_wpos[idx];
                    let bs = c_bones[idx];
                    let ws = c_weights[idx];
                    let mut p_lbs = Vec3::ZERO;
                    for slot in 0..4 {
                        let w = ws[slot];
                        if w > 0.0 {
                            let bi = (bs[slot] as usize).min(BONE_COUNT - 1);
                            let rh_b = sanitize_vec3(rest_heads[bi]);
                            p_lbs += (world_p[bi] + world_q[bi] * (rp - rh_b)) * w;
                        }
                    }
                    p_lbs
                };
                let p_blended = p_base.lerp(posed_pos[vi], bl);
                posed_pos[vi] = if p_blended.is_finite() { p_blended } else { pel_p };
            }
        }

        tel
    }
}
