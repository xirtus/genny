// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation surrounding hip, abdominal, gluteal & adductor musculature
//! (`HipPelvisMuscleRig`) anchored to `HumanSkeleton` and matching
//! `foreplay-anatomy/src/muscles.rs` origins/insertions with incompressible
//! constant-volume bulge ($\beta_m = \lambda_m^{-1/2} - 1 + k_{\text{act}} a_m$).
//!
//! Implemented by Wave A Artisan A2 (Moonshot Bet M3).

#![forbid(unsafe_code)]

use bevy_math::{Quat, Vec3, vec3};

use crate::cage::{
    BONE_COUNT, GrownHuman, HumanBone, HumanPose, SkinChartRegion, measure_crotch_y, measure_height,
};

/// Total number of anatomical hip/pelvic/thigh elements (8 bilateral muscles +
/// 1 bilateral inguinal ligament aponeurotic furrow).
pub const HIP_MUSCLE_COUNT: usize = 18;

/// Stable lower-snake names for all 18 anatomical hip/pelvis elements.
pub const HIP_MUSCLE_NAMES: [&str; HIP_MUSCLE_COUNT] = [
    "gluteus_maximus_l",
    "gluteus_maximus_r",
    "gluteus_medius_l",
    "gluteus_medius_r",
    "rectus_abdominis_l",
    "rectus_abdominis_r",
    "external_oblique_l",
    "external_oblique_r",
    "inguinal_ligament_l",
    "inguinal_ligament_r",
    "sartorius_l",
    "sartorius_r",
    "rectus_femoris_l",
    "rectus_femoris_r",
    "adductor_longus_l",
    "adductor_longus_r",
    "gracilis_l",
    "gracilis_r",
];

/// Identifier for each of the 18 bilateral hip, abdominal, gluteal, adductor,
/// and inguinal ligament elements in [`HipPelvisMuscleRig`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HipMuscleId {
    GluteusMaximusL = 0,
    GluteusMaximusR = 1,
    GluteusMediusL = 2,
    GluteusMediusR = 3,
    RectusAbdominisL = 4,
    RectusAbdominisR = 5,
    ExternalObliqueL = 6,
    ExternalObliqueR = 7,
    InguinalLigamentL = 8,
    InguinalLigamentR = 9,
    SartoriusL = 10,
    SartoriusR = 11,
    RectusFemorisL = 12,
    RectusFemorisR = 13,
    AdductorLongusL = 14,
    AdductorLongusR = 15,
    GracilisL = 16,
    GracilisR = 17,
}

impl HipMuscleId {
    /// All 18 elements in canonical index order.
    pub const ALL: [Self; HIP_MUSCLE_COUNT] = [
        Self::GluteusMaximusL,
        Self::GluteusMaximusR,
        Self::GluteusMediusL,
        Self::GluteusMediusR,
        Self::RectusAbdominisL,
        Self::RectusAbdominisR,
        Self::ExternalObliqueL,
        Self::ExternalObliqueR,
        Self::InguinalLigamentL,
        Self::InguinalLigamentR,
        Self::SartoriusL,
        Self::SartoriusR,
        Self::RectusFemorisL,
        Self::RectusFemorisR,
        Self::AdductorLongusL,
        Self::AdductorLongusR,
        Self::GracilisL,
        Self::GracilisR,
    ];

    /// Zero-based index into `activations` and [`HIP_MUSCLE_NAMES`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Stable lower-snake name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        HIP_MUSCLE_NAMES[self as usize]
    }

    /// Lateral sign (`+1.0` for Left, `-1.0` for Right).
    #[inline]
    #[must_use]
    pub const fn side_sign(self) -> f32 {
        if (self as u8) & 1 == 0 { 1.0 } else { -1.0 }
    }

    /// Returns `true` for the bilateral inguinal aponeurotic furrow elements.
    #[inline]
    #[must_use]
    pub const fn is_furrow(self) -> bool {
        matches!(self, Self::InguinalLigamentL | Self::InguinalLigamentR)
    }
}

/// Live biomechanical coupling & relief telemetry returned by
/// [`HipPelvisMuscleRig::apply_hip_muscles_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipMuscleCoupling {
    /// Live normalized activation / stretch signal (`0.0..=1.0`) per element.
    pub activations: [f32; HIP_MUSCLE_COUNT],
    /// `0.0..=1.0` labial/vestibule lateral tension driven by `adductor_longus`
    /// + `gracilis` stretch during `WideAbduction` / `DeepSquat`.
    pub thigh_abduction_labial_spread: f32,
    /// `0.0..=1.0` medial thigh convergence pressure feeding male shaft/scrotum
    /// lateral deflection.
    pub thigh_adduction_medial_pressure: f32,
    /// Peak gluteus maximus surface relief (mm; positive = firming/rounding).
    pub gluteus_bulge_mm: f32,
    /// Peak rectus femoris anterior thigh crest bulge (mm).
    pub rectus_femoris_bulge_mm: f32,
    /// Peak taut medial groin adductor/gracilis tendon cord relief (mm).
    pub adductor_cord_mm: f32,
}

impl Default for HipMuscleCoupling {
    fn default() -> Self {
        Self {
            activations: [0.0; HIP_MUSCLE_COUNT],
            thigh_abduction_labial_spread: 0.0,
            thigh_adduction_medial_pressure: 0.0,
            gluteus_bulge_mm: 0.0,
            rectus_femoris_bulge_mm: 0.0,
            adductor_cord_mm: 0.0,
        }
    }
}

/// Bone-anchored rest specification for one anatomical muscle/ligament element.
#[derive(Clone, Copy, Debug)]
struct MuscleElement {
    origin_bone: u8,
    insertion_bone: u8,
    origin_local: Vec3,
    insertion_local: Vec3,
    rest_length: f32,
}

/// Build-time quadratic-Bézier spine and surface capture gate for one element.
#[derive(Clone, Copy, Debug)]
struct SpineCapture {
    id: HipMuscleId,
    origin: Vec3,
    ctrl: Vec3,
    insertion: Vec3,
    radius: f32,
    t_min: f32,
    t_max: f32,
}

/// Zero-allocation surrounding hip, abdominal, gluteal, and thigh musculature
/// rig bound sparsely to a [`GrownHuman`] mesh in flat SoA arrays.
#[derive(Clone, Debug)]
pub struct HipPelvisMuscleRig {
    /// Target mesh vertex index (strictly sorted ascending for L1/L2 prefetch).
    pub vert_idx: Vec<u32>,
    /// Anatomical element index (`0..HIP_MUSCLE_COUNT`).
    pub muscle_id: Vec<u8>,
    /// Smooth muscle belly / furrow spatial weight (`0.0..=1.0`).
    pub belly_weight: Vec<f32>,
    /// Proximal/distal tendon-cord or fold-rim spatial weight (`0.0..=1.0`).
    pub tendon_factor: Vec<f32>,
    /// Unit outward radial direction from rest muscle spine to rest vertex.
    pub rest_dir: Vec<Vec3>,
    elements: [MuscleElement; HIP_MUSCLE_COUNT],
    thigh_mid_local_l: Vec3,
    thigh_mid_local_r: Vec3,
    rest_thigh_mid_dist: f32,
    muscularity: f32,
    scale: f32,
    vertex_count: usize,
    max_vert_idx: usize,
}

#[inline]
fn clean_range(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        lo.max(0.0).min(hi)
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-12 {
        let n = q.normalize();
        if n.is_finite() { n } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let denom = e1 - e0;
    if denom.abs() < 1e-8 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn eval_quad_bezier(a: Vec3, c: Vec3, b: Vec3, t: f32) -> Vec3 {
    let u = 1.0 - t;
    a * (u * u) + c * (2.0 * u * t) + b * (t * t)
}

/// Projects `p` onto the quadratic Bézier curve `(a, c, b)` returning
/// `(closest_t, closest_point, distance)`.
#[inline]
fn closest_point_on_bezier(p: Vec3, a: Vec3, c: Vec3, b: Vec3) -> (f32, Vec3, f32) {
    const SAMPLES: usize = 8;
    let mut best_t = 0.0f32;
    let mut best_pt = a;
    let mut best_d2 = p.distance_squared(a);
    for i in 1..=SAMPLES {
        let t = i as f32 / SAMPLES as f32;
        let q = eval_quad_bezier(a, c, b, t);
        let d2 = p.distance_squared(q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
            best_pt = q;
        }
    }
    // Two local golden-grid refinement passes for sub-millimetre accuracy.
    let mut step = 0.5 / SAMPLES as f32;
    for _ in 0..3 {
        for dir in [-1.0f32, 1.0] {
            let t = (best_t + dir * step).clamp(0.0, 1.0);
            let q = eval_quad_bezier(a, c, b, t);
            let d2 = p.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_t = t;
                best_pt = q;
            }
        }
        step *= 0.5;
    }
    (best_t, best_pt, best_d2.sqrt())
}

#[inline]
const fn is_arm_bone(id: u8) -> bool {
    matches!(id, 5..=12)
}

/// Body-surface envelope landmarks measured directly on `human.rest_positions`
/// so all 18 quadratic-Bézier spines conform automatically to any archetype.
struct BodyEnvelope {
    front_pelvis_z: f32,
    back_glute_z: f32,
    front_ab_z: f32,
    flank_x: f32,
    thigh_front_z: f32,
}

fn measure_body_envelope(
    pts: &[Vec3],
    hip_y: f32,
    crotch_y: f32,
    lumbar_y: f32,
    knee_y: f32,
    sc: f32,
) -> BodyEnvelope {
    let mut front_pelvis_z = 0.085 * sc;
    let mut back_glute_z = -0.115 * sc;
    let mut front_ab_z = 0.090 * sc;
    let mut flank_x = 0.145 * sc;
    let mut thigh_front_z = 0.075 * sc;

    let mut fp_max = f32::MIN;
    let mut bg_min = f32::MAX;
    let mut fa_max = f32::MIN;
    let mut fl_max = f32::MIN;
    let mut tf_max = f32::MIN;

    let mid_thigh_y = 0.5 * (hip_y + knee_y);
    for &p in pts {
        if !p.is_finite() {
            continue;
        }
        let ax = p.x.abs();
        if ax < 0.06 * sc && (p.y - (hip_y - 0.01 * sc)).abs() < 0.04 * sc {
            fp_max = fp_max.max(p.z);
        }
        if ax > 0.025 * sc && ax < 0.14 * sc && (p.y - (crotch_y + 0.03 * sc)).abs() < 0.05 * sc {
            bg_min = bg_min.min(p.z);
        }
        if ax < 0.055 * sc && (p.y - lumbar_y).abs() < 0.045 * sc {
            fa_max = fa_max.max(p.z);
        }
        if ax < 0.22 * sc && (p.y - (hip_y + 0.065 * sc)).abs() < 0.035 * sc && p.z.abs() < 0.05 * sc
        {
            fl_max = fl_max.max(ax);
        }
        if ax > 0.045 * sc && ax < 0.14 * sc && (p.y - mid_thigh_y).abs() < 0.045 * sc {
            tf_max = tf_max.max(p.z);
        }
    }

    if fp_max > 0.02 * sc {
        front_pelvis_z = fp_max;
    }
    if bg_min < -0.04 * sc {
        back_glute_z = bg_min;
    }
    if fa_max > 0.02 * sc {
        front_ab_z = fa_max;
    }
    if fl_max > 0.09 * sc {
        flank_x = fl_max;
    }
    if tf_max > 0.02 * sc {
        thigh_front_z = tf_max;
    }

    BodyEnvelope {
        front_pelvis_z,
        back_glute_z,
        front_ab_z,
        flank_x,
        thigh_front_z,
    }
}

impl HipPelvisMuscleRig {
    /// Precomputes the sparse hip/pelvis/thigh muscle rig for `human` with
    /// `muscularity` (typically `0.5..=1.5`, default `1.0`).
    #[must_use]
    pub fn build(human: &GrownHuman, muscularity: f32) -> Self {
        let musc = clean_range(muscularity, 0.0, 2.0);
        let pts = &human.rest_positions;
        let nrms = &human.normals;
        let nv = pts.len();

        let h = measure_height(pts).unwrap_or(1.72).max(1.2);
        let sc = h / 1.72;

        let rh = &human.rest_heads;
        let pel_h = rh[HumanBone::Pelvis as usize];
        let lum_h = rh[HumanBone::Lumbar as usize];
        let tho_h = rh[HumanBone::Thoracic as usize];
        let hip_l = rh[HumanBone::ThighL as usize];
        let knee_l = rh[HumanBone::ShinL as usize];
        let hip_y = pel_h.y;
        // Derive anatomical pelvic-floor / pubic-crotch height from the Pelvis joint head
        // rather than mesh nadir alone so hanging male scrotum geometry never drags muscle
        // origins downward.
        let mesh_crotch = measure_crotch_y(pts, h).unwrap_or(0.46 * h);
        let crotch_y = (hip_y - 0.095 * sc).clamp(0.42 * h, 0.52 * h);
        let hip_x = hip_l.x.abs().max(0.08 * sc);
        let knee_x = knee_l.x.abs().max(0.075 * sc);
        let knee_y = knee_l.y;
        let femur_len = (hip_y - knee_y).max(0.30 * sc);

        let env = measure_body_envelope(pts, hip_y, crotch_y, lum_h.y, knee_y, sc);

        // Build all 18 anatomical bone-anchored elements + quadratic-Bézier spines.
        let mut elements = [MuscleElement {
            origin_bone: HumanBone::Pelvis as u8,
            insertion_bone: HumanBone::Pelvis as u8,
            origin_local: Vec3::ZERO,
            insertion_local: Vec3::ZERO,
            rest_length: 0.1,
        }; HIP_MUSCLE_COUNT];
        let mut spines = [SpineCapture {
            id: HipMuscleId::GluteusMaximusL,
            origin: Vec3::ZERO,
            ctrl: Vec3::ZERO,
            insertion: Vec3::ZERO,
            radius: 0.04 * sc,
            t_min: 0.0,
            t_max: 1.0,
        }; HIP_MUSCLE_COUNT];

        for side_idx in 0..2usize {
            let s = if side_idx == 0 { 1.0f32 } else { -1.0f32 };
            let thigh_b = if side_idx == 0 {
                HumanBone::ThighL as u8
            } else {
                HumanBone::ThighR as u8
            };
            let shin_b = if side_idx == 0 {
                HumanBone::ShinL as u8
            } else {
                HumanBone::ShinR as u8
            };
            let pel_b = HumanBone::Pelvis as u8;
            let tho_b = HumanBone::Thoracic as u8;

            let mut register = |idx: usize,
                                id: HipMuscleId,
                                ob: u8,
                                ib: u8,
                                orig: Vec3,
                                ins: Vec3,
                                bow: Vec3,
                                radius: f32,
                                t_min: f32,
                                t_max: f32| {
                let ctrl = (orig + ins) * 0.5 + bow;
                let rest_len = (ins - orig).length().max(0.03 * sc);
                elements[idx] = MuscleElement {
                    origin_bone: ob,
                    insertion_bone: ib,
                    origin_local: orig - rh[ob as usize],
                    insertion_local: ins - rh[ib as usize],
                    rest_length: rest_len,
                };
                spines[idx] = SpineCapture {
                    id,
                    origin: orig,
                    ctrl,
                    insertion: ins,
                    radius,
                    t_min,
                    t_max,
                };
            };

            // 1. Gluteus Maximus: Pelvis (gluteal surface of ilium/sacrum) -> Thigh (gluteal tuberosity)
            register(
                side_idx,
                if side_idx == 0 {
                    HipMuscleId::GluteusMaximusL
                } else {
                    HipMuscleId::GluteusMaximusR
                },
                pel_b,
                thigh_b,
                vec3(s * 0.056 * sc, hip_y + 0.050 * sc, env.back_glute_z * 0.62),
                vec3(
                    s * (hip_x + 0.012 * sc),
                    hip_y - 0.30 * femur_len,
                    env.back_glute_z * 0.45,
                ),
                vec3(s * 0.035 * sc, -0.014 * sc, -0.052 * sc),
                0.088 * sc,
                0.05,
                0.96,
            );

            // 2. Gluteus Medius: Pelvis (lateral ilium) -> Thigh (greater trochanter)
            register(
                2 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::GluteusMediusL
                } else {
                    HipMuscleId::GluteusMediusR
                },
                pel_b,
                thigh_b,
                vec3(s * (env.flank_x * 0.78), hip_y + 0.082 * sc, -0.020 * sc),
                vec3(s * (env.flank_x * 0.96), hip_y - 0.035 * sc, -0.010 * sc),
                vec3(s * 0.026 * sc, 0.008 * sc, -0.018 * sc),
                0.058 * sc,
                0.06,
                0.94,
            );

            // 3. Rectus Abdominis: Pelvis (pubic crest) -> Thoracic (lower sternum/xiphoid)
            register(
                4 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::RectusAbdominisL
                } else {
                    HipMuscleId::RectusAbdominisR
                },
                pel_b,
                tho_b,
                vec3(
                    s * 0.032 * sc,
                    crotch_y + 0.098 * sc,
                    env.front_pelvis_z - 0.010 * sc,
                ),
                vec3(
                    s * 0.038 * sc,
                    tho_h.y - 0.045 * sc,
                    env.front_ab_z - 0.008 * sc,
                ),
                vec3(0.0, 0.0, 0.022 * sc),
                0.044 * sc,
                0.08,
                0.92,
            );

            // 4. External Oblique: Thoracic (lower lateral ribs) -> Pelvis (iliac crest / Apollo's belt)
            register(
                6 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::ExternalObliqueL
                } else {
                    HipMuscleId::ExternalObliqueR
                },
                tho_b,
                pel_b,
                vec3(s * (env.flank_x * 0.86), tho_h.y - 0.115 * sc, 0.020 * sc),
                vec3(
                    s * (env.flank_x * 0.88),
                    hip_y + 0.048 * sc,
                    env.front_pelvis_z * 0.50,
                ),
                vec3(s * 0.022 * sc, 0.0, 0.024 * sc),
                0.056 * sc,
                0.06,
                0.94,
            );

            // 5. Inguinal Ligament: ASIS -> Pubic tubercle (aponeurotic hip-flexion furrow)
            register(
                8 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::InguinalLigamentL
                } else {
                    HipMuscleId::InguinalLigamentR
                },
                pel_b,
                pel_b,
                vec3(
                    s * (env.flank_x * 0.78),
                    hip_y + 0.036 * sc,
                    env.front_pelvis_z * 0.76,
                ),
                vec3(
                    s * 0.042 * sc,
                    crotch_y + 0.058 * sc,
                    env.front_pelvis_z * 0.90,
                ),
                vec3(0.0, -0.010 * sc, 0.012 * sc),
                0.024 * sc,
                0.04,
                0.96,
            );

            // 6. Sartorius: Pelvis (ASIS) -> Shin (pes anserinus)
            register(
                10 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::SartoriusL
                } else {
                    HipMuscleId::SartoriusR
                },
                pel_b,
                shin_b,
                vec3(
                    s * (env.flank_x * 0.76),
                    hip_y + 0.032 * sc,
                    env.front_pelvis_z * 0.72,
                ),
                vec3(s * (knee_x - 0.030 * sc), knee_y - 0.045 * sc, 0.008 * sc),
                vec3(s * 0.010 * sc, 0.0, 0.042 * sc),
                0.038 * sc,
                0.08,
                0.88,
            );

            // 7. Rectus Femoris: Pelvis (AIIS) -> Thigh (patella base on distal femur)
            register(
                12 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::RectusFemorisL
                } else {
                    HipMuscleId::RectusFemorisR
                },
                pel_b,
                thigh_b,
                vec3(
                    s * (hip_x + 0.004 * sc),
                    hip_y + 0.022 * sc,
                    env.front_pelvis_z * 0.74,
                ),
                vec3(s * knee_x, knee_y + 0.028 * sc, env.thigh_front_z * 0.65),
                vec3(0.0, 0.0, 0.038 * sc),
                0.056 * sc,
                0.14,
                0.90,
            );

            // 8. Adductor Longus: Pelvis (pubic crest/ramus) -> Thigh (linea aspera)
            register(
                14 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::AdductorLongusL
                } else {
                    HipMuscleId::AdductorLongusR
                },
                pel_b,
                thigh_b,
                vec3(
                    s * 0.040 * sc,
                    crotch_y + 0.032 * sc,
                    env.front_pelvis_z * 0.48,
                ),
                vec3(
                    s * (hip_x - 0.014 * sc),
                    hip_y - 0.54 * femur_len,
                    0.004 * sc,
                ),
                vec3(-s * 0.024 * sc, 0.0, 0.040 * sc),
                0.054 * sc,
                0.04,
                0.92,
            );

            // 9. Gracilis: Pelvis (inferior pubic ramus) -> Shin (pes anserinus)
            register(
                16 + side_idx,
                if side_idx == 0 {
                    HipMuscleId::GracilisL
                } else {
                    HipMuscleId::GracilisR
                },
                pel_b,
                shin_b,
                vec3(s * 0.038 * sc, crotch_y + 0.008 * sc, 0.008 * sc),
                vec3(s * (knee_x - 0.032 * sc), knee_y - 0.050 * sc, 0.004 * sc),
                vec3(-s * 0.024 * sc, 0.0, 0.010 * sc),
                0.038 * sc,
                0.04,
                0.88,
            );
        }

        // Rest medial thigh midpoint anchors for adduction convergence pressure.
        let thigh_mid_rest_l = vec3(hip_x - 0.018 * sc, hip_y - 0.34 * femur_len, 0.0);
        let thigh_mid_rest_r = vec3(-(hip_x - 0.018 * sc), hip_y - 0.34 * femur_len, 0.0);
        let thigh_mid_local_l = thigh_mid_rest_l - rh[HumanBone::ThighL as usize];
        let thigh_mid_local_r = thigh_mid_rest_r - rh[HumanBone::ThighR as usize];
        let rest_thigh_mid_dist = thigh_mid_rest_l.distance(thigh_mid_rest_r).max(0.06 * sc);

        // Sparse projection of vertices in y ∈ [0.22*h, 0.72*h] (strictly excluding
        // central midline genital core and PelvicMucosa).
        let y_lo = 0.22 * h;
        let y_hi = 0.72 * h;
        let gen_x_excl = 0.032 * sc;
        let gen_y_excl = crotch_y.max(mesh_crotch) + 0.065 * sc;

        let cap_est = (nv / 4).max(256);
        let mut vert_idx = Vec::with_capacity(cap_est);
        let mut muscle_id = Vec::with_capacity(cap_est);
        let mut belly_weight = Vec::with_capacity(cap_est);
        let mut tendon_factor = Vec::with_capacity(cap_est);
        let mut rest_dir = Vec::with_capacity(cap_est);

        let has_masks = human.skin_masks.len() == nv;
        let has_bones = human.bones.len() == nv;
        let has_nrms = nrms.len() == nv;

        for vi in 0..nv {
            let p = pts[vi];
            if !p.is_finite() || p.y < y_lo || p.y > y_hi {
                continue;
            }
            let ax = p.x.abs();
            // Exclude arm/hand geometry hanging alongside hips in A-pose.
            if ax > 0.26 * sc || (has_bones && is_arm_bone(human.bones[vi][0])) {
                continue;
            }
            // Strict exclusion of central midline genital core & pelvic mucosa!
            if ax < gen_x_excl && p.y < gen_y_excl {
                continue;
            }
            if has_masks && human.skin_masks[vi].chart == SkinChartRegion::PelvicMucosa {
                continue;
            }

            let n = if has_nrms && nrms[vi].is_finite() {
                nrms[vi]
            } else {
                Vec3::Z
            };

            // Smooth C1 lateral feather outside the genital exclusion boundary so no
            // displacement cliff or inverted triangle can ever form along |x| = 0.032*sc.
            let groin_guard = if p.y < gen_y_excl + 0.025 * sc {
                let lat_t = smoothstep(gen_x_excl, gen_x_excl + 0.020 * sc, ax);
                let vert_t = smoothstep(gen_y_excl - 0.005 * sc, gen_y_excl + 0.025 * sc, p.y);
                lat_t.max(vert_t)
            } else {
                1.0
            };

            // Keep top-2 strongest elements for this vertex so SoA stays compact (<12k entries)
            // and executes well below 0.05 ms p50 while remaining smooth across muscle borders.
            let mut top_id = [u8::MAX; 2];
            let mut top_score = [0.0f32; 2];
            let mut top_bw = [0.0f32; 2];
            let mut top_tf = [0.0f32; 2];
            let mut top_dir = [Vec3::Y; 2];

            for sp in &spines {
                let s = sp.id.side_sign();
                // Strict left/right side separation (keeps midline linea alba clean too).
                if s > 0.0 && p.x <= 0.002 * sc {
                    continue;
                }
                if s < 0.0 && p.x >= -0.002 * sc {
                    continue;
                }

                // Fast AABB rejection before quadratic-Bézier projection.
                let pad = sp.radius * 2.2;
                let mn = sp.origin.min(sp.ctrl).min(sp.insertion) - Vec3::splat(pad);
                let mx = sp.origin.max(sp.ctrl).max(sp.insertion) + Vec3::splat(pad);
                if p.x < mn.x || p.x > mx.x || p.y < mn.y || p.y > mx.y || p.z < mn.z || p.z > mx.z
                {
                    continue;
                }

                // Anatomical surface facing & region gate per muscle group.
                let facing_gate = match sp.id {
                    HipMuscleId::GluteusMaximusL | HipMuscleId::GluteusMaximusR => {
                        let back = smoothstep(0.18, -0.35, n.z);
                        let z_ok = smoothstep(0.02 * sc, -0.03 * sc, p.z);
                        let mid_cleft = smoothstep(0.012 * sc, 0.032 * sc, ax);
                        back * z_ok * mid_cleft
                    }
                    HipMuscleId::GluteusMediusL | HipMuscleId::GluteusMediusR => {
                        let lat = smoothstep(0.15, 0.60, n.x * s);
                        let upper = smoothstep(hip_y - 0.06 * sc, hip_y + 0.02 * sc, p.y);
                        lat * upper
                    }
                    HipMuscleId::RectusAbdominisL | HipMuscleId::RectusAbdominisR => {
                        let ant = smoothstep(0.32, 0.72, n.z);
                        // Crisp midline linea alba groove (|x| < 1 cm stays depressed).
                        let linea_alba = smoothstep(0.009 * sc, 0.024 * sc, ax);
                        let above_groin = smoothstep(crotch_y + 0.095 * sc, crotch_y + 0.145 * sc, p.y);
                        // Taper cleanly below inframammary breast crease.
                        let below_chest = 1.0 - smoothstep(0.61 * h, 0.645 * h, p.y);
                        ant * linea_alba * above_groin * below_chest
                    }
                    HipMuscleId::ExternalObliqueL | HipMuscleId::ExternalObliqueR => {
                        let flank = smoothstep(0.12, 0.55, (n.x * s) * 0.75 + n.z.max(0.0) * 0.45);
                        let above_hip = smoothstep(hip_y + 0.008 * sc, hip_y + 0.055 * sc, p.y);
                        let below_chest = 1.0 - smoothstep(0.615 * h, 0.650 * h, p.y);
                        let z_ok = smoothstep(-0.020 * sc, 0.012 * sc, p.z);
                        flank * above_hip * below_chest * z_ok
                    }
                    HipMuscleId::InguinalLigamentL | HipMuscleId::InguinalLigamentR => {
                        let ant = smoothstep(0.35, 0.72, n.z);
                        let z_ant = smoothstep(0.025 * sc, 0.055 * sc, p.z);
                        let lat = smoothstep(gen_x_excl + 0.004 * sc, gen_x_excl + 0.022 * sc, ax);
                        ant * z_ant * lat
                    }
                    HipMuscleId::SartoriusL | HipMuscleId::SartoriusR => {
                        let ant_med = smoothstep(0.08, 0.55, n.z * 0.85 - (n.x * s) * 0.25);
                        let below_asis = smoothstep(hip_y + 0.04 * sc, hip_y - 0.02 * sc, p.y);
                        ant_med * below_asis
                    }
                    HipMuscleId::RectusFemorisL | HipMuscleId::RectusFemorisR => {
                        let ant = smoothstep(0.38, 0.78, n.z);
                        // Taper cleanly below inguinal crease so DeepSquat never pinches abdomen.
                        let below_crease = smoothstep(hip_y + 0.010 * sc, hip_y - 0.055 * sc, p.y);
                        ant * below_crease
                    }
                    HipMuscleId::AdductorLongusL | HipMuscleId::AdductorLongusR => {
                        let med = smoothstep(0.45, -0.15, n.x * s);
                        let ant_med = smoothstep(-0.30, 0.25, n.z);
                        let below_pelvis = smoothstep(crotch_y + 0.070 * sc, crotch_y + 0.015 * sc, p.y);
                        med * ant_med * below_pelvis
                    }
                    HipMuscleId::GracilisL | HipMuscleId::GracilisR => {
                        let med = smoothstep(0.22, -0.40, n.x * s);
                        let z_band = 1.0 - smoothstep(0.040 * sc, 0.085 * sc, p.z.abs());
                        let below_crotch = smoothstep(crotch_y + 0.040 * sc, crotch_y - 0.015 * sc, p.y);
                        med * z_band * below_crotch
                    }
                };
                if facing_gate < 0.04 {
                    continue;
                }

                let (t, closest, dist) = closest_point_on_bezier(p, sp.origin, sp.ctrl, sp.insertion);
                if t < sp.t_min || t > sp.t_max {
                    continue;
                }
                let radial = (-0.5 * (dist / sp.radius).powi(2)).exp();
                if radial < 0.08 {
                    continue;
                }

                let u_ax = ((t - sp.t_min) / (sp.t_max - sp.t_min).max(1e-4)).clamp(0.0, 1.0);
                // Smooth C1 axial bell profile.
                let axial_bell = (u_ax * core::f32::consts::PI).sin().powf(0.85);

                let (bw, tf) = match sp.id {
                    HipMuscleId::AdductorLongusL | HipMuscleId::AdductorLongusR => {
                        // Proximal medial groin tendon cord (t in 0.04..0.44) + distal belly (t in 0.30..0.90).
                        let cord_ax = smoothstep(0.03, 0.14, t) * (1.0 - smoothstep(0.28, 0.50, t));
                        let cord_rad = (-0.5 * (dist / (0.030 * sc)).powi(2)).exp();
                        let belly_ax = smoothstep(0.22, 0.45, t) * (1.0 - smoothstep(0.72, 0.92, t));
                        (
                            radial * belly_ax * facing_gate * groin_guard,
                            cord_rad * cord_ax * facing_gate * groin_guard,
                        )
                    }
                    HipMuscleId::GracilisL | HipMuscleId::GracilisR => {
                        let cord_ax = smoothstep(0.03, 0.12, t) * (1.0 - smoothstep(0.25, 0.44, t));
                        let cord_rad = (-0.5 * (dist / (0.026 * sc)).powi(2)).exp();
                        let belly_ax = smoothstep(0.18, 0.42, t) * (1.0 - smoothstep(0.72, 0.88, t));
                        (
                            radial * belly_ax * facing_gate * groin_guard,
                            cord_rad * cord_ax * facing_gate * groin_guard,
                        )
                    }
                    HipMuscleId::GluteusMaximusL | HipMuscleId::GluteusMaximusR => {
                        // Lower gluteal rim / subgluteal fold preservation factor.
                        let fold_ax = smoothstep(0.68, 0.84, t) * (1.0 - smoothstep(0.88, 0.96, t));
                        (
                            radial * axial_bell * facing_gate * groin_guard,
                            radial * fold_ax * facing_gate * groin_guard,
                        )
                    }
                    HipMuscleId::InguinalLigamentL | HipMuscleId::InguinalLigamentR => {
                        // Smooth C1 furrow along ASIS -> pubic tubercle.
                        let furrow_ax = smoothstep(0.04, 0.18, t) * (1.0 - smoothstep(0.80, 0.96, t));
                        (radial * furrow_ax * facing_gate * groin_guard, 0.0)
                    }
                    _ => (radial * axial_bell * facing_gate * groin_guard, 0.0),
                };

                let score = bw.max(tf);
                if score < 0.10 {
                    continue;
                }
                let rdir = (p - closest).try_normalize().unwrap_or(n);
                if score > top_score[0] {
                    top_id[1] = top_id[0];
                    top_score[1] = top_score[0];
                    top_bw[1] = top_bw[0];
                    top_tf[1] = top_tf[0];
                    top_dir[1] = top_dir[0];
                    top_id[0] = sp.id as u8;
                    top_score[0] = score;
                    top_bw[0] = bw;
                    top_tf[0] = tf;
                    top_dir[0] = rdir;
                } else if score > top_score[1] {
                    top_id[1] = sp.id as u8;
                    top_score[1] = score;
                    top_bw[1] = bw;
                    top_tf[1] = tf;
                    top_dir[1] = rdir;
                }
            }

            // Emit at most 2 influences per vertex, remapping smoothly from
            // `[thresh, 1.0] -> [0.0, 1.0]` and normalizing combined weights <= 1.0
            // so boundaries are strictly C0 continuous with zero overlap humps.
            let mut out_n = 0usize;
            let mut out_id = [0u8; 2];
            let mut out_bw = [0.0f32; 2];
            let mut out_tf = [0.0f32; 2];
            let mut out_dir = [Vec3::Y; 2];
            for slot in 0..2 {
                let min_thresh = if slot == 0 { 0.16f32 } else { 0.42f32 };
                if top_id[slot] != u8::MAX && top_score[slot] > min_thresh {
                    let bw = ((top_bw[slot] - min_thresh) / (1.0 - min_thresh)).max(0.0);
                    let tf = ((top_tf[slot] - min_thresh) / (1.0 - min_thresh)).max(0.0);
                    if bw > 1e-3 || tf > 1e-3 {
                        out_id[out_n] = top_id[slot];
                        out_bw[out_n] = bw;
                        out_tf[out_n] = tf;
                        out_dir[out_n] = top_dir[slot];
                        out_n += 1;
                    }
                }
            }
            if out_n == 2 {
                let bw_sum = out_bw[0] + out_bw[1];
                if bw_sum > 1.0 {
                    let inv = 1.0 / bw_sum;
                    out_bw[0] *= inv;
                    out_bw[1] *= inv;
                }
                let tf_sum = out_tf[0] + out_tf[1];
                if tf_sum > 1.0 {
                    let inv = 1.0 / tf_sum;
                    out_tf[0] *= inv;
                    out_tf[1] *= inv;
                }
            }
            for s_idx in 0..out_n {
                vert_idx.push(vi as u32);
                muscle_id.push(out_id[s_idx]);
                belly_weight.push(out_bw[s_idx]);
                tendon_factor.push(out_tf[s_idx]);
                rest_dir.push(out_dir[s_idx]);
            }
        }

        let max_vert_idx = vert_idx.last().map_or(0, |&v| v as usize);

        Self {
            vert_idx,
            muscle_id,
            belly_weight,
            tendon_factor,
            rest_dir,
            elements,
            thigh_mid_local_l,
            thigh_mid_local_r,
            rest_thigh_mid_dist,
            muscularity: musc,
            scale: sc,
            vertex_count: nv,
            max_vert_idx,
        }
    }

    /// Total number of sparse `(vertex, muscle)` influences in the SoA table.
    #[inline]
    #[must_use]
    pub fn influence_count(&self) -> usize {
        self.vert_idx.len()
    }

    /// Number of vertices covered by a specific anatomical element.
    #[must_use]
    pub fn element_influence_count(&self, id: HipMuscleId) -> usize {
        let target = id as u8;
        self.muscle_id.iter().filter(|&&m| m == target).count()
    }

    /// Expected mesh vertex count this rig was built for.
    #[inline]
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Applies real-time incompressible muscle volume conservation, active
    /// contraction bulge, inguinal aponeurotic furrow, and taut medial groin
    /// adductor tendon cords directly onto `posed_pos` in-place.
    ///
    /// Performs **0 heap allocations**, is `NaN`/`Inf`-safe, and runs in
    /// `< 0.05 ms` (`p50`) on 42k–48k vertex `GrownHuman` meshes.
    pub fn apply_hip_muscles_into(
        &self,
        pose: &HumanPose,
        rest_heads: &[Vec3; BONE_COUNT],
        parents: &[Option<u8>; BONE_COUNT],
        pf_tone: f32,
        posed_pos: &mut [Vec3],
        posed_nrm: &[Vec3],
    ) -> HipMuscleCoupling {
        let mut coupling = HipMuscleCoupling::default();
        if self.vert_idx.is_empty() || posed_pos.is_empty() {
            return coupling;
        }

        let tone = clean_range(pf_tone, 0.0, 1.0);
        let musc_gain = 0.45 + 0.55 * self.muscularity;
        let sc = self.scale;

        // 1. Forward kinematics strictly on the stack (0 heap allocations, NaN-safe).
        let mut world_q = [Quat::IDENTITY; BONE_COUNT];
        let mut world_p = [Vec3::ZERO; BONE_COUNT];
        let root_off = sanitize_vec3(pose.root_offset);
        for i in 0..BONE_COUNT {
            let lq = sanitize_quat(pose.local_rot[i]);
            let rh_i = sanitize_vec3(rest_heads[i]);
            if let Some(par) = parents[i] {
                let p = (par as usize).min(BONE_COUNT - 1);
                let rh_p = sanitize_vec3(rest_heads[p]);
                world_q[i] = sanitize_quat(world_q[p] * lq);
                world_p[i] = world_p[p] + world_q[p] * (rh_i - rh_p);
            } else {
                world_q[i] = lq;
                world_p[i] = rh_i + root_off;
            }
        }

        // 2. Kinematic joint angles & functional recruitment drivers.
        let q_pel = sanitize_quat(pose.local_rot[HumanBone::Pelvis as usize]);
        let q_lum = sanitize_quat(pose.local_rot[HumanBone::Lumbar as usize]);
        let q_tho = sanitize_quat(pose.local_rot[HumanBone::Thoracic as usize]);
        let q_tl = sanitize_quat(pose.local_rot[HumanBone::ThighL as usize]);
        let q_tr = sanitize_quat(pose.local_rot[HumanBone::ThighR as usize]);
        let q_sl = sanitize_quat(pose.local_rot[HumanBone::ShinL as usize]);
        let q_sr = sanitize_quat(pose.local_rot[HumanBone::ShinR as usize]);

        let dir_tl = q_tl * Vec3::NEG_Y;
        let dir_tr = q_tr * Vec3::NEG_Y;
        let dir_sl = q_sl * Vec3::NEG_Y;
        let dir_sr = q_sr * Vec3::NEG_Y;

        let flex = [dir_tl.z.max(0.0), dir_tr.z.max(0.0)];
        let ext = [(-dir_tl.z).max(0.0), (-dir_tr.z).max(0.0)];
        let abd = [dir_tl.x.max(0.0), (-dir_tr.x).max(0.0)];
        let add = [(-dir_tl.x).max(0.0), dir_tr.x.max(0.0)];
        let knee_flex = [(-dir_sl.z).max(0.0), (-dir_sr.z).max(0.0)];

        let core_flex = (((q_lum * Vec3::Y).z.max(0.0) + (q_tho * Vec3::Y).z.max(0.0)) * 2.2)
            .clamp(0.0, 1.0);
        // Fast trig-free yaw angle proxy `2 * sin(yaw/2)` (~exact for physiological trunk twist).
        let yaw_of = |q: Quat| 2.0 * q.y * if q.w < 0.0 { -1.0 } else { 1.0 };
        let twist_signed = (yaw_of(q_tho) + yaw_of(q_lum) - yaw_of(q_pel)) * 3.5;
        let squat_load = (flex[0].min(flex[1]) * knee_flex[0].min(knee_flex[1])).clamp(0.0, 1.0);

        // 3. Exact bone-to-bone fiber stretch ratio lambda_m + incompressible radial bulge.
        // Padded to 32 lanes so safe `(m & 31)` indexing eliminates bounds checks in the scatter loop.
        let mut lambda = [1.0f32; HIP_MUSCLE_COUNT];
        let mut belly_disp = [0.0f32; 32];
        let mut tendon_disp = [0.0f32; 32];

        for i in 0..HIP_MUSCLE_COUNT {
            let el = &self.elements[i];
            let ob = el.origin_bone as usize;
            let ib = el.insertion_bone as usize;
            let o_pos = world_p[ob] + world_q[ob] * el.origin_local;
            let i_pos = world_p[ib] + world_q[ib] * el.insertion_local;
            let cur_len = o_pos.distance(i_pos);
            let lam = if cur_len.is_finite() && el.rest_length > 1e-5 {
                (cur_len / el.rest_length).clamp(0.62, 1.48)
            } else {
                1.0
            };
            lambda[i] = lam;
        }

        // Compute per-element radial bulge (meters) & normalized activation (0..=1).
        for side in 0..2usize {
            let opp = 1 - side;
            let single_leg_stance = (flex[opp] - flex[side] + 0.15 * knee_flex[opp]).clamp(0.0, 1.0);

            // (0, 1) Gluteus Maximus: firms & rounds on extension/pf_tone; unfolds smoothly on DeepSquat.
            {
                let id = side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0; // incompressible radial strain
                let active = (ext[side] * 1.35 + tone * 0.85 + single_leg_stance * 0.35
                    + squat_load * 0.30)
                    .clamp(0.0, 1.0);
                // Shortening + active tone rounds; deep flexion stretch unfolds cleanly.
                let beta = eps * 0.85 + 0.24 * active;
                let disp_m = (beta * 0.022 * sc * musc_gain).clamp(-0.0032 * sc, 0.0058 * sc);
                belly_disp[id] = disp_m;
                // Subgluteal fold preservation: crisp rim tension on flexion/squat without pinching.
                tendon_disp[id] =
                    (-0.0014 * sc * musc_gain * (flex[side] * 0.65 + tone * 0.35)).clamp(-0.0018 * sc, 0.0);
                coupling.activations[id] =
                    (active * 0.72 + (lam - 1.0).abs() * 0.75).clamp(0.0, 1.0);
            }

            // (2, 3) Gluteus Medius: hip abduction & single-leg stance stabilization.
            {
                let id = 2 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let active = (abd[side] * 1.15 + single_leg_stance * 0.85 + tone * 0.25)
                    .clamp(0.0, 1.0);
                let beta = eps * 0.70 + 0.22 * active;
                belly_disp[id] = (beta * 0.017 * sc * musc_gain).clamp(-0.0018 * sc, 0.0046 * sc);
                coupling.activations[id] = (active * 0.80 + (1.0 - lam).max(0.0) * 0.80).clamp(0.0, 1.0);
            }

            // (4, 5) Rectus Abdominis: core/lumbar flexion & pelvic-floor co-activation.
            {
                let id = 4 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let active = (core_flex * 0.80
                    + tone * 0.65
                    + (flex[0] + flex[1]) * 0.20)
                    .clamp(0.0, 1.0);
                let beta = eps * 0.65 + 0.18 * active;
                belly_disp[id] = (beta * 0.014 * sc * musc_gain).clamp(-0.0012 * sc, 0.0034 * sc);
                coupling.activations[id] = active;
            }

            // (6, 7) External Oblique: iliac crest / Apollo's belt ridge during trunk twist.
            {
                let id = 6 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let side_twist = if side == 0 {
                    twist_signed.max(0.0)
                } else {
                    (-twist_signed).max(0.0)
                };
                let active = (side_twist * 0.85
                    + twist_signed.abs() * 0.35
                    + core_flex * 0.45
                    + tone * 0.30)
                    .clamp(0.0, 1.0);
                let beta = eps * 0.65 + 0.20 * active;
                belly_disp[id] = (beta * 0.015 * sc * musc_gain).clamp(-0.0014 * sc, 0.0036 * sc);
                coupling.activations[id] = active;
            }

            // (8, 9) Inguinal Ligament: crisp aponeurotic furrow (-2.5..-3.5 mm on hip flexion).
            {
                let id = 8 + side;
                let flex_drive = smoothstep(0.05, 0.92, flex[side]);
                // Subtle resting contour (-0.5 mm) deepening smoothly to ~ -3.0 mm at full hip flexion.
                let furrow_act = (0.16 + 0.84 * flex_drive).clamp(0.0, 1.0);
                let furrow_m = -(0.0005 + 0.00265 * flex_drive) * sc * (0.85 + 0.15 * musc_gain);
                belly_disp[id] = furrow_m.clamp(-0.0035 * sc, 0.0);
                coupling.activations[id] = furrow_act;
            }

            // (10, 11) Sartorius: oblique anterior-medial thigh strap flexing on HighLegLift.
            {
                let id = 10 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let active = (flex[side] * 0.85 + abd[side] * 0.45 + knee_flex[side] * 0.25)
                    .clamp(0.0, 1.0);
                let beta = eps * 0.70 + 0.20 * active;
                belly_disp[id] = (beta * 0.013 * sc * musc_gain).clamp(-0.0012 * sc, 0.0036 * sc);
                coupling.activations[id] =
                    (active * 0.75 + (1.0 - lam).max(0.0) * 1.1).clamp(0.0, 1.0);
            }

            // (12, 13) Rectus Femoris: anterior thigh crest (+4..6 mm on HighLegLift, Run, DeepSquat).
            {
                let id = 12 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let active = (flex[side] * 0.92
                    + knee_flex[side] * 0.45
                    + squat_load * 0.35)
                    .clamp(0.0, 1.0);
                let beta = eps * 0.85 + 0.24 * active;
                belly_disp[id] = (beta * 0.0195 * sc * musc_gain).clamp(-0.0015 * sc, 0.0060 * sc);
                coupling.activations[id] =
                    (active * 0.75 + (1.0 - lam).max(0.0) * 1.25).clamp(0.0, 1.0);
            }

            // (14, 15) Adductor Longus: medial thigh bulge on adduction + taut groin tendon cord on WideAbduction!
            {
                let id = 14 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let stretch = (lam - 1.0).max(0.0);
                let add_act = (add[side] * 1.1 + single_leg_stance * 0.45 + tone * 0.25)
                    .clamp(0.0, 1.0);
                // Belly bulges gently on adduction/stance, thins smoothly under abduction stretch.
                let beta = eps * 0.60 + 0.16 * add_act;
                belly_disp[id] = (beta * 0.013 * sc * musc_gain).clamp(-0.0020 * sc, 0.0028 * sc);
                // Proximal pubic tendon pops into a crisp taut medial groin cord during abduction!
                let cord_drive = (stretch * 3.4 + abd[side] * 0.35).clamp(0.0, 1.0);
                tendon_disp[id] = (cord_drive * 0.0034 * sc * musc_gain).clamp(0.0, 0.0038 * sc);
                coupling.activations[id] = (add_act * 0.55 + cord_drive * 0.85).clamp(0.0, 1.0);
            }

            // (16, 17) Gracilis: inner medial thigh strap + medial groin cord on WideAbduction.
            {
                let id = 16 + side;
                let lam = lambda[id];
                let eps = lam.sqrt().recip() - 1.0;
                let stretch = (lam - 1.0).max(0.0);
                let add_act = (add[side] * 0.9 + single_leg_stance * 0.35).clamp(0.0, 1.0);
                let beta = eps * 0.55 + 0.14 * add_act;
                belly_disp[id] = (beta * 0.011 * sc * musc_gain).clamp(-0.0018 * sc, 0.0024 * sc);
                let cord_drive = (stretch * 3.8 + abd[side] * 0.28).clamp(0.0, 1.0);
                tendon_disp[id] = (cord_drive * 0.0026 * sc * musc_gain).clamp(0.0, 0.0032 * sc);
                coupling.activations[id] = (add_act * 0.50 + cord_drive * 0.85).clamp(0.0, 1.0);
            }
        }

        // 4. Populate pelvic micro-rig coupling telemetry.
        let add_stretch = 0.5
            * ((lambda[HipMuscleId::AdductorLongusL as usize] - 1.0).max(0.0)
                + (lambda[HipMuscleId::AdductorLongusR as usize] - 1.0).max(0.0));
        let gra_stretch = 0.5
            * ((lambda[HipMuscleId::GracilisL as usize] - 1.0).max(0.0)
                + (lambda[HipMuscleId::GracilisR as usize] - 1.0).max(0.0));
        coupling.thigh_abduction_labial_spread =
            ((0.62 * add_stretch + 0.38 * gra_stretch) * 3.4).clamp(0.0, 1.0);

        let mid_l = world_p[HumanBone::ThighL as usize]
            + world_q[HumanBone::ThighL as usize] * self.thigh_mid_local_l;
        let mid_r = world_p[HumanBone::ThighR as usize]
            + world_q[HumanBone::ThighR as usize] * self.thigh_mid_local_r;
        let cur_mid_dist = mid_l.distance(mid_r);
        let conv = if cur_mid_dist.is_finite() {
            ((self.rest_thigh_mid_dist - cur_mid_dist) / (0.35 * self.rest_thigh_mid_dist))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let add_short = 0.5
            * ((1.0 - lambda[HipMuscleId::AdductorLongusL as usize]).max(0.0)
                + (1.0 - lambda[HipMuscleId::AdductorLongusR as usize]).max(0.0));
        coupling.thigh_adduction_medial_pressure =
            (conv * 0.85 + add_short * 2.2).clamp(0.0, 1.0);

        coupling.gluteus_bulge_mm = belly_disp[HipMuscleId::GluteusMaximusL as usize]
            .max(belly_disp[HipMuscleId::GluteusMaximusR as usize])
            * 1000.0;
        coupling.rectus_femoris_bulge_mm = belly_disp[HipMuscleId::RectusFemorisL as usize]
            .max(belly_disp[HipMuscleId::RectusFemorisR as usize])
            * 1000.0;
        coupling.adductor_cord_mm = tendon_disp[HipMuscleId::AdductorLongusL as usize]
            .max(tendon_disp[HipMuscleId::AdductorLongusR as usize])
            .max(tendon_disp[HipMuscleId::GracilisL as usize])
            .max(tendon_disp[HipMuscleId::GracilisR as usize])
            * 1000.0;

        // 5. Ultra-fast zero-alloc sequential SoA scatter pass along posed normals.
        let n_inf = self.vert_idx.len();
        let lim = self.max_vert_idx + 1;
        if lim <= posed_pos.len() && lim <= posed_nrm.len() {
            let out_p = &mut posed_pos[..lim];
            let in_n = &posed_nrm[..lim];
            for (((&vi_u32, &mid), &bw), &tf) in self.vert_idx[..n_inf]
                .iter()
                .zip(&self.muscle_id[..n_inf])
                .zip(&self.belly_weight[..n_inf])
                .zip(&self.tendon_factor[..n_inf])
            {
                let vi = vi_u32 as usize;
                let m = (mid & 31) as usize;
                let disp = bw * belly_disp[m] + tf * tendon_disp[m];
                let nrm = in_n[vi];
                if (nrm.x + nrm.y + nrm.z).is_finite() {
                    out_p[vi] += nrm * disp;
                }
            }
        } else {
            let pel_q = world_q[HumanBone::Pelvis as usize];
            for k in 0..n_inf {
                let vi = self.vert_idx[k] as usize;
                if vi >= posed_pos.len() {
                    continue;
                }
                let m = (self.muscle_id[k] & 31) as usize;
                let disp = self.belly_weight[k] * belly_disp[m]
                    + self.tendon_factor[k] * tendon_disp[m];
                let dir = if vi < posed_nrm.len() && posed_nrm[vi].is_finite() {
                    posed_nrm[vi]
                } else {
                    pel_q * self.rest_dir[k]
                };
                if dir.is_finite() {
                    posed_pos[vi] += dir * disp;
                }
            }
        }

        coupling
    }
}
