// SPDX-License-Identifier: GPL-3.0-only

//! Procedural 65-channel asymmetric FACS facial muscle rig, auto-detected
//! [`FacialLandmarks`], watertight procedural [`EyePair`], sparse wrinkle-strain
//! maps, and `< 1.0 ms` runtime deformation on any conformed [`GrownHuman`].
//!
//! Accepts raw `&[f32; 65]` muscle activations matching the frozen 65-channel
//! Genny / Foreplay facial muscle layout (decoupled from `foreplay-motion`).

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Quat, Vec3, Vec3A, vec3};

use crate::{
    GrownHuman, compute_smooth_normals, measure_chin_y, measure_height, measure_mouth_seam_y,
    measure_nose_tip,
};

/// Total number of frozen facial muscle channels.
pub const MUSCLE_COUNT: usize = 65;

/// Default warm hazel-blue iris color (linear-friendly RGB in `0..=1`).
pub const DEFAULT_IRIS_RGB: [f32; 3] = [0.24, 0.42, 0.56];

/// Refractive index of the human cornea and aqueous humor (single source of truth).
pub const CORNEA_IOR: f32 = 1.336;

/// Schlick Fresnel base reflectance at normal incidence for [`CORNEA_IOR`]:
/// `((1.336 - 1.0) / (1.336 + 1.0))^2 ≈ 0.02069`.
pub const CORNEA_F0: f32 = ((CORNEA_IOR - 1.0) / (CORNEA_IOR + 1.0))
    * ((CORNEA_IOR - 1.0) / (CORNEA_IOR + 1.0));

/// Computes physically grounded cornea-refracted iris color (`IOR = 1.336`),
/// combining Schlick Fresnel rim darkening/reflection with opposite-to-light
/// internal refraction caustic brightening across the lower iris bowl.
#[must_use]
pub fn cornea_caustic_color(
    base_iris_rgb: [f32; 3],
    light_dir: Vec3,
    view_dir: Vec3,
    normal: Vec3,
) -> [f32; 3] {
    let base = [
        sanitize_01(base_iris_rgb[0]),
        sanitize_01(base_iris_rgb[1]),
        sanitize_01(base_iris_rgb[2]),
    ];
    let n = normal.try_normalize().unwrap_or(Vec3::Z);
    let l = light_dir.try_normalize().unwrap_or(vec3(0.35, 0.55, 0.75).normalize_or(Vec3::Z));
    let v = view_dir.try_normalize().unwrap_or(Vec3::Z);

    let ndv = n.dot(v).clamp(0.0, 1.0);
    let om = 1.0 - ndv;
    let om2 = om * om;
    let fresnel = (CORNEA_F0 + (1.0 - CORNEA_F0) * om2 * om2 * om).clamp(0.0, 1.0);

    // Opposite-to-light refraction focus: light entering one side of the curved
    // cornea (Snell: sin_t = sin_i / CORNEA_IOR) concentrates onto the opposite
    // lower iris quadrant.
    let l_tan = vec3(l.x, l.y, 0.0);
    let n_tan = vec3(n.x, n.y, 0.0);
    let l_len = l_tan.length();
    let n_len = n_tan.length();
    let opp = if l_len > 1e-4 && n_len > 1e-4 {
        (-l_tan / l_len).dot(n_tan / n_len).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ndl = n.dot(l).clamp(-1.0, 1.0);
    let sin_i2 = (1.0 - ndl * ndl).clamp(0.0, 1.0);
    let cos_t = (1.0 - sin_i2 / (CORNEA_IOR * CORNEA_IOR)).max(0.0).sqrt();
    let iris_band = smoothstep(0.05, 0.55, n_len) * (1.0 - smoothstep(0.65, 0.98, n_len));
    let caustic = opp.powf(1.35) * cos_t * iris_band * (0.45 + 0.55 * l.z.max(0.0));

    // Rim darkening from total internal refraction near the limbal border +
    // delicate glassy sky sheen from Schlick Fresnel.
    let rim_dark = 1.0 - 0.38 * smoothstep(0.18, 0.85, fresnel);
    let sky_sheen = fresnel * 0.24;
    let boost = 1.0 + caustic * 0.72;
    [
        (base[0] * rim_dark * boost * (1.0 + 0.08 * caustic) + sky_sheen * 0.92).clamp(0.0, 1.0),
        (base[1] * rim_dark * boost * (1.0 + 0.04 * caustic) + sky_sheen * 0.96).clamp(0.0, 1.0),
        (base[2] * rim_dark * boost * (1.0 - 0.02 * caustic) + sky_sheen).clamp(0.0, 1.0),
    ]
}

/// Frozen 65-channel facial muscle indices.
pub mod ch {
    pub const FRONTALIS_INNER_L: usize = 0;
    pub const FRONTALIS_INNER_R: usize = 1;
    pub const FRONTALIS_OUTER_L: usize = 2;
    pub const FRONTALIS_OUTER_R: usize = 3;
    pub const CORRUGATOR_L: usize = 4;
    pub const CORRUGATOR_R: usize = 5;
    pub const LEVATOR_PALPEBRAE_L: usize = 6;
    pub const LEVATOR_PALPEBRAE_R: usize = 7;
    pub const ORBICULARIS_OCULI_L: usize = 8;
    pub const ORBICULARIS_OCULI_R: usize = 9;
    pub const BLINK_L: usize = 10;
    pub const BLINK_R: usize = 11;
    pub const LEVATOR_LABII_ALAEQUE_NASI_L: usize = 12;
    pub const LEVATOR_LABII_ALAEQUE_NASI_R: usize = 13;
    pub const LEVATOR_LABII_L: usize = 14;
    pub const LEVATOR_LABII_R: usize = 15;
    pub const ZYGOMATICUS_MAJOR_L: usize = 16;
    pub const ZYGOMATICUS_MAJOR_R: usize = 17;
    pub const BUCCINATOR_L: usize = 18;
    pub const BUCCINATOR_R: usize = 19;
    pub const DEPRESSOR_ANGULI_ORIS_L: usize = 20;
    pub const DEPRESSOR_ANGULI_ORIS_R: usize = 21;
    pub const DEPRESSOR_LABII_L: usize = 22;
    pub const DEPRESSOR_LABII_R: usize = 23;
    pub const RISORIUS_L: usize = 24;
    pub const RISORIUS_R: usize = 25;
    pub const ORBICULARIS_ORIS_L: usize = 26;
    pub const ORBICULARIS_ORIS_R: usize = 27;
    pub const CHEEK_RAISER_L: usize = 28;
    pub const CHEEK_RAISER_R: usize = 29;
    pub const CHEEK_PUFF_L: usize = 30;
    pub const CHEEK_PUFF_R: usize = 31;
    pub const CHEEK_SUCK_L: usize = 32;
    pub const CHEEK_SUCK_R: usize = 33;
    pub const FUNNEL_L: usize = 34;
    pub const FUNNEL_R: usize = 35;
    pub const ROLL_UPPER_LIP_L: usize = 36;
    pub const ROLL_UPPER_LIP_R: usize = 37;
    pub const ROLL_LOWER_LIP_L: usize = 38;
    pub const ROLL_LOWER_LIP_R: usize = 39;
    pub const LIP_PRESS_L: usize = 40;
    pub const LIP_PRESS_R: usize = 41;
    pub const LIP_TIGHTEN_L: usize = 42;
    pub const LIP_TIGHTEN_R: usize = 43;
    pub const LIPS_TOGETHER_L: usize = 44;
    pub const LIPS_TOGETHER_R: usize = 45;
    pub const ZYGOMATICUS_MINOR_L: usize = 46;
    pub const ZYGOMATICUS_MINOR_R: usize = 47;
    pub const NOSTRIL_FLARE_L: usize = 48;
    pub const NOSTRIL_FLARE_R: usize = 49;
    pub const NOSTRIL_PRESS_L: usize = 50;
    pub const NOSTRIL_PRESS_R: usize = 51;
    pub const LOOK_SIDE_L: usize = 52;
    pub const LOOK_SIDE_R: usize = 53;
    pub const LOOK_UP_L: usize = 54;
    pub const LOOK_UP_R: usize = 55;
    pub const MENTALIS: usize = 56;
    pub const JAW_OPEN: usize = 57;
    pub const UPPER_LIP_SHRUG: usize = 58;
    pub const JAW_SIDE: usize = 59;
    pub const JAW_FORWARD: usize = 60;
    pub const MOUTH_SIDE: usize = 61;
    pub const TONGUE_OUT: usize = 62;
    pub const TONGUE_SIDE: usize = 63;
    pub const TONGUE_UP: usize = 64;
}

/// Stable lower-snake names for the frozen 65 facial muscle channels.
pub const MUSCLE_NAMES: [&str; MUSCLE_COUNT] = [
    "frontalis_inner_l",
    "frontalis_inner_r",
    "frontalis_outer_l",
    "frontalis_outer_r",
    "corrugator_l",
    "corrugator_r",
    "levator_palpebrae_l",
    "levator_palpebrae_r",
    "orbicularis_oculi_l",
    "orbicularis_oculi_r",
    "blink_l",
    "blink_r",
    "levator_labii_alaeque_nasi_l",
    "levator_labii_alaeque_nasi_r",
    "levator_labii_l",
    "levator_labii_r",
    "zygomaticus_major_l",
    "zygomaticus_major_r",
    "buccinator_l",
    "buccinator_r",
    "depressor_anguli_oris_l",
    "depressor_anguli_oris_r",
    "depressor_labii_l",
    "depressor_labii_r",
    "risorius_l",
    "risorius_r",
    "orbicularis_oris_l",
    "orbicularis_oris_r",
    "cheek_raiser_l",
    "cheek_raiser_r",
    "cheek_puff_l",
    "cheek_puff_r",
    "cheek_suck_l",
    "cheek_suck_r",
    "funnel_l",
    "funnel_r",
    "roll_upper_lip_l",
    "roll_upper_lip_r",
    "roll_lower_lip_l",
    "roll_lower_lip_r",
    "lip_press_l",
    "lip_press_r",
    "lip_tighten_l",
    "lip_tighten_r",
    "lips_together_l",
    "lips_together_r",
    "zygomaticus_minor_l",
    "zygomaticus_minor_r",
    "nostril_flare_l",
    "nostril_flare_r",
    "nostril_press_l",
    "nostril_press_r",
    "look_side_l",
    "look_side_r",
    "look_up_l",
    "look_up_r",
    "mentalis",
    "jaw_open",
    "upper_lip_shrug",
    "jaw_side",
    "jaw_forward",
    "mouth_side",
    "tongue_out",
    "tongue_side",
    "tongue_up",
];

/// Max yaw angle (radians) for `look_side_{l,r}`.
const MAX_EYE_YAW_RAD: f32 = 0.42;
/// Max pitch angle (radians) for `look_up_{l,r}`.
const MAX_EYE_PITCH_RAD: f32 = 0.32;
/// Max jaw hinge pitch (radians) for `jaw_open = 1.0`.
const MAX_JAW_OPEN_RAD: f32 = 0.28;
/// Max jaw lateral swing (radians) for `jaw_side = ±1.0`.
const MAX_JAW_SIDE_RAD: f32 = 0.085;

/// UV sphere latitude / longitude tessellation per eyeball.
const EYE_LAT: usize = 16;
const EYE_LON: usize = 24;

/// Auto-detected anatomical landmarks on a conformed [`GrownHuman`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacialLandmarks {
    pub height: f32,
    pub scale: f32,
    pub nose_tip: Vec3,
    pub chin_y: f32,
    pub mouth_center: Vec3,
    pub mouth_corner_l: Vec3,
    pub mouth_corner_r: Vec3,
    pub eye_center_l: Vec3,
    pub eye_center_r: Vec3,
    pub eye_radius: f32,
    pub brow_y: f32,
    pub jaw_hinge: Vec3,
}

impl FacialLandmarks {
    /// Detects facial landmarks directly from mesh geometry without hard-coded
    /// vertex indices so it works across all 5 archetypes and any subdivision level.
    #[must_use]
    pub fn detect(human: &GrownHuman) -> Self {
        let pos = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };

        let height = measure_height(pos).unwrap_or(1.64).max(0.5);
        // All 5 CC0-conformed archetypes maintain h / scale ≈ 1.639.
        let scale = (height / 1.6393).max(0.3);

        let nose_tip =
            measure_nose_tip(pos, height, scale).unwrap_or(vec3(0.0, 0.916 * height, 0.115 * scale));
        let chin_y = measure_chin_y(pos, nose_tip, height, scale)
            .unwrap_or(nose_tip.y - 0.072 * scale);

        let normals_owned;
        let normals: &[Vec3] = if human.normals.len() == pos.len() {
            &human.normals
        } else {
            normals_owned = compute_smooth_normals(pos, &human.indices);
            &normals_owned
        };

        let eye_radius = (0.0098 * scale).max(0.006);
        let eye_center_l = detect_eye_center(pos, normals, nose_tip, scale, 1.0, eye_radius);
        let eye_center_r = detect_eye_center(pos, normals, nose_tip, scale, -1.0, eye_radius);

        let (mouth_center, mouth_corner_l, mouth_corner_r) =
            detect_mouth(pos, normals, nose_tip, chin_y, scale);

        let eye_y = 0.5 * (eye_center_l.y + eye_center_r.y);
        let brow_y = eye_y + 0.0165 * scale;
        let jaw_hinge = vec3(0.0, eye_y - 0.012 * scale, nose_tip.z - 0.105 * scale);

        Self {
            height,
            scale,
            nose_tip,
            chin_y,
            mouth_center,
            mouth_corner_l,
            mouth_corner_r,
            eye_center_l,
            eye_center_r,
            eye_radius,
            brow_y,
            jaw_hinge,
        }
    }
}

/// Detects the center of one eyeball directly from the CC0 eye socket concavity.
///
/// Blender Studio's CC0 `GEO-body_female_realistic` topology folds each eyelid
/// inward around an almond aperture into a recessed socket with inward-facing
/// lining vertices (`n.z < -0.45`). Using the horizontal midpoint of that inner
/// aperture avoids outer-corner vertex-density bias while placing the cornea
/// right behind the eyelid rim so it sits cleanly inside the socket across both
/// female and male brow depths.
fn detect_eye_center(
    pos: &[Vec3],
    normals: &[Vec3],
    nose: Vec3,
    sc: f32,
    sign: f32,
    eye_radius: f32,
) -> Vec3 {
    let mut inner_pts: Vec<Vec3> = Vec::with_capacity(128);
    let min_x = 0.016 * sc;
    let max_x = 0.046 * sc;
    let min_y = nose.y + 0.019 * sc;
    let max_y = nose.y + 0.054 * sc;
    let min_z = nose.z - 0.075 * sc;

    for (p, n) in pos.iter().zip(normals.iter()) {
        if !p.is_finite() || !n.is_finite() {
            continue;
        }
        let ax = p.x * sign;
        if ax >= min_x
            && ax <= max_x
            && p.y >= min_y
            && p.y <= max_y
            && p.z >= min_z
            && n.z < -0.50
        {
            inner_pts.push(*p);
        }
    }

    if inner_pts.is_empty() {
        return vec3(
            sign * 0.0315 * sc,
            nose.y + 0.0325 * sc,
            nose.z - 0.036 * sc - eye_radius * 0.65,
        );
    }

    // Use robust X midpoint (blend of trimmed bounds and centroid) to resist
    // outer-canthus vertex clustering.
    let mut xs: Vec<f32> = inner_pts.iter().map(|p| p.x * sign).collect();
    let mut ys: Vec<f32> = inner_pts.iter().map(|p| p.y).collect();
    let mut zs: Vec<f32> = inner_pts.iter().map(|p| p.z).collect();
    xs.sort_unstable_by(f32::total_cmp);
    ys.sort_unstable_by(f32::total_cmp);
    zs.sort_unstable_by(f32::total_cmp);

    let lo = (xs.len() / 10).min(xs.len() - 1);
    let hi = (xs.len() * 9 / 10).min(xs.len() - 1);
    let x_mean = xs.iter().sum::<f32>() / xs.len() as f32;
    let x_mid = 0.5 * (xs[lo] + xs[hi]);
    let cx = sign * (0.65 * x_mid + 0.35 * x_mean).clamp(0.0275 * sc, 0.0320 * sc);

    let y_lo = (ys.len() / 8).min(ys.len() - 1);
    let y_hi = (ys.len() * 7 / 8).min(ys.len() - 1);
    let y_mean = ys.iter().sum::<f32>() / ys.len() as f32;
    let cy = 0.5 * (0.5 * (ys[y_lo] + ys[y_hi]) + y_mean);

    // 74th percentile Z places the cornea cleanly in front of the closed concave
    // socket bowl across all 5 archetypes while keeping the tighter 0.0098*scale
    // lateral sclera tucked inside the almond canthi.
    let z_idx = (zs.len() * 74 / 100).min(zs.len() - 1);
    let lid_z = zs[z_idx];

    let cz = lid_z - eye_radius * 0.72;
    vec3(cx, cy, cz)
}

fn detect_mouth(
    pos: &[Vec3],
    normals: &[Vec3],
    nose: Vec3,
    chin_y: f32,
    sc: f32,
) -> (Vec3, Vec3, Vec3) {
    let min_y = chin_y + 0.020 * sc;
    let max_y = nose.y - 0.011 * sc;
    let max_ax = 0.036 * sc;
    let min_z = nose.z - 0.042 * sc;

    let mut seam_ys: Vec<f32> = Vec::with_capacity(64);
    let mut corner_l = 0.0f32;
    let mut corner_r = 0.0f32;
    let mut has_l = false;
    let mut has_r = false;
    let mut seam_z_sum = 0.0f32;
    let mut seam_z_n = 0usize;

    for (p, n) in pos.iter().zip(normals.iter()) {
        if !p.is_finite() || !n.is_finite() {
            continue;
        }
        if p.x.abs() <= max_ax && p.y >= min_y && p.y <= max_y && p.z >= min_z && n.z < -0.35 {
            seam_ys.push(p.y);
            seam_z_sum += p.z;
            seam_z_n += 1;
            if p.x > 0.0 && (!has_l || p.x > corner_l) {
                corner_l = p.x;
                has_l = true;
            }
            if p.x < 0.0 && (!has_r || p.x < corner_r) {
                corner_r = p.x;
                has_r = true;
            }
        }
    }

    let mouth_y = measure_mouth_seam_y(pos, normals, nose, chin_y, sc)
        .unwrap_or(chin_y + 0.57 * (nose.y - chin_y));

    let lip_front_z = pos
        .iter()
        .zip(normals.iter())
        .filter(|(p, n)| {
            p.is_finite()
                && n.is_finite()
                && p.x.abs() < 0.010 * sc
                && (p.y - mouth_y).abs() < 0.008 * sc
                && p.z > nose.z - 0.036 * sc
                && n.z > 0.25
        })
        .map(|(p, _)| p.z)
        .reduce(f32::max)
        .unwrap_or_else(|| {
            if seam_z_n > 0 {
                seam_z_sum / seam_z_n as f32 + 0.006 * sc
            } else {
                nose.z - 0.015 * sc
            }
        });

    let half_w_l = if has_l {
        corner_l.clamp(0.016 * sc, 0.032 * sc)
    } else {
        0.023 * sc
    };
    let half_w_r = if has_r {
        (-corner_r).clamp(0.016 * sc, 0.032 * sc)
    } else {
        0.023 * sc
    };

    let corner_z = |sign: f32, hw: f32| -> f32 {
        pos.iter()
            .filter(|p| {
                p.is_finite()
                    && (p.x - sign * hw).abs() < 0.006 * sc
                    && (p.y - mouth_y).abs() < 0.006 * sc
                    && p.z > nose.z - 0.045 * sc
            })
            .map(|p| p.z)
            .reduce(f32::max)
            .unwrap_or(lip_front_z - 0.008 * sc)
    };

    let mc = vec3(0.0, mouth_y, lip_front_z);
    let cl = vec3(half_w_l, mouth_y, corner_z(1.0, half_w_l));
    let cr = vec3(-half_w_r, mouth_y, corner_z(-1.0, half_w_r));
    (mc, cl, cr)
}

/// Watertight procedural left/right eyeball pair stored in eye-local unit space
/// (scaled by `eye_radius` and rotated/translated per frame into head space).
///
/// Also stores a sub-millimeter watertight wet tear meniscus strip tucked along
/// each lower inner eyelid margin (exposed via [`EyePair::tear_meniscus_vertex_count`]
/// and [`EyePair::pose_tear_meniscus_into`]) so pure-sphere eyeball invariants remain intact.
#[derive(Clone, Debug)]
pub struct EyePair {
    pub center_l: Vec3,
    pub center_r: Vec3,
    pub radius: f32,
    /// Unit outward directions for one watertight UV sphere (`2 + (EYE_LAT - 1) * EYE_LON`).
    pub unit_dirs: Vec<Vec3>,
    /// Triangle indices for both eyes combined (left = `0..nv_one`, right = `nv_one..2*nv_one`).
    pub indices: Vec<u32>,
    /// Cached base vertex colors matching `last_iris_rgb` (recomputed if iris changes).
    pub base_colors: Vec<[f32; 3]>,
    pub iris_rgb: [f32; 3],
    /// Local positions (scaled to `radius`) and rest normals for one eye's wet tear meniscus strip.
    tear_local_pos: Vec<Vec3>,
    tear_local_norm: Vec<Vec3>,
    tear_colors: Vec<[f32; 3]>,
    tear_indices: Vec<u32>,
}

/// Tear meniscus ribbon tessellation (segments across lower lid × cross-section ring).
const TEAR_SEGS: usize = 10;
const TEAR_SECT: usize = 4;

impl EyePair {
    /// Builds a watertight, pole-clean bilateral eyeball pair centered at
    /// `center_l` / `center_r` with radius `radius` and iris color `iris_rgb`.
    #[must_use]
    pub fn build(center_l: Vec3, center_r: Vec3, radius: f32, iris_rgb: [f32; 3]) -> Self {
        let mut unit_dirs = Vec::with_capacity(2 + (EYE_LAT - 1) * EYE_LON);
        // Front pole (+Z, center of pupil) = index 0.
        unit_dirs.push(Vec3::Z);
        // Intermediate latitude rings from front (+Z) toward back (-Z).
        for lat in 1..EYE_LAT {
            let phi = core::f32::consts::PI * (lat as f32 / EYE_LAT as f32);
            let sp = phi.sin();
            let cp = phi.cos();
            for lon in 0..EYE_LON {
                let theta = core::f32::consts::TAU * (lon as f32 / EYE_LON as f32);
                unit_dirs.push(vec3(sp * theta.cos(), sp * theta.sin(), cp));
            }
        }
        // Back pole (-Z) = last index.
        let back_pole = unit_dirs.len() as u32;
        unit_dirs.push(-Vec3::Z);

        let nv_one = unit_dirs.len() as u32;
        let ring_idx = |lat_r: usize, lon: usize| -> u32 {
            1 + (lat_r * EYE_LON + (lon % EYE_LON)) as u32
        };

        // Outward CCW winding when viewed from outside (+Z looking toward -Z).
        let mut indices_one = Vec::with_capacity(EYE_LON * 6 + (EYE_LAT - 2) * EYE_LON * 6);
        // Front cap (+Z pole -> ring 0).
        for lon in 0..EYE_LON {
            let a = ring_idx(0, lon);
            let b = ring_idx(0, lon + 1);
            indices_one.extend_from_slice(&[0, a, b]);
        }
        // Middle quad strips.
        for r in 0..(EYE_LAT - 2) {
            for lon in 0..EYE_LON {
                let a = ring_idx(r, lon);
                let b = ring_idx(r + 1, lon);
                let c = ring_idx(r + 1, lon + 1);
                let d = ring_idx(r, lon + 1);
                indices_one.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        // Back cap (last ring -> -Z pole).
        let last_r = EYE_LAT - 2;
        for lon in 0..EYE_LON {
            let a = ring_idx(last_r, lon);
            let b = ring_idx(last_r, lon + 1);
            indices_one.extend_from_slice(&[back_pole, b, a]);
        }

        let mut indices = Vec::with_capacity(indices_one.len() * 2);
        indices.extend_from_slice(&indices_one);
        indices.extend(indices_one.iter().map(|&i| i + nv_one));

        let base_colors = compute_eye_colors(&unit_dirs, iris_rgb);
        let (tear_local_pos, tear_local_norm, tear_colors, tear_indices) =
            build_tear_meniscus_pair(radius);

        Self {
            center_l,
            center_r,
            radius,
            unit_dirs,
            indices,
            base_colors,
            iris_rgb,
            tear_local_pos,
            tear_local_norm,
            tear_colors,
            tear_indices,
        }
    }

    /// Number of vertices per single eyeball.
    #[inline]
    #[must_use]
    pub fn vertices_per_eye(&self) -> usize {
        self.unit_dirs.len()
    }

    /// Total number of vertices across both eyes' glossy wet tear meniscus strips.
    #[inline]
    #[must_use]
    pub fn tear_meniscus_vertex_count(&self) -> usize {
        self.tear_local_pos.len() * 2
    }

    /// Triangle indices for both eyes' watertight wet tear meniscus strips.
    #[inline]
    #[must_use]
    pub fn tear_meniscus_indices(&self) -> &[u32] {
        &self.tear_indices
    }

    /// Base glossy wet tear meniscus vertex colors for both eyes.
    #[inline]
    #[must_use]
    pub fn tear_meniscus_colors(&self) -> &[[f32; 3]] {
        &self.tear_colors
    }

    /// Poses both eyes' sub-millimeter wet tear meniscus strips into caller-owned
    /// buffers with zero heap allocations on steady-state reuse.
    ///
    /// Tracks eye rotation subtly (lower-lid follow) so the meniscus stays hugged
    /// tightly against the lower inner eyelid margin across all gaze angles.
    pub fn pose_tear_meniscus_into(
        &self,
        look_side_l: f32,
        look_up_l: f32,
        look_side_r: f32,
        look_up_r: f32,
        out_pos: &mut Vec<Vec3>,
        out_norm: &mut Vec<Vec3>,
    ) {
        let nv_one = self.tear_local_pos.len();
        let total = nv_one * 2;
        if out_pos.len() != total {
            out_pos.resize(total, Vec3::ZERO);
        }
        if out_norm.len() != total {
            out_norm.resize(total, Vec3::Z);
        }
        let m_l = Mat3::from_quat(eye_gaze_quat(look_side_l * 0.22, look_up_l * 0.28));
        let m_r = Mat3::from_quat(eye_gaze_quat(look_side_r * 0.22, look_up_r * 0.28));
        for i in 0..nv_one {
            out_pos[i] = self.center_l + m_l * self.tear_local_pos[i];
            out_norm[i] = m_l * self.tear_local_norm[i];
        }
        for i in 0..nv_one {
            out_pos[nv_one + i] = self.center_r + m_r * self.tear_local_pos[i];
            out_norm[nv_one + i] = m_r * self.tear_local_norm[i];
        }
    }

    /// Writes posed world-space eye vertices, outward normals, and colors into
    /// caller-owned buffers with zero heap allocations on steady-state reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn pose_into(
        &self,
        look_side_l: f32,
        look_up_l: f32,
        look_side_r: f32,
        look_up_r: f32,
        iris_rgb: [f32; 3],
        last_iris_rgb: &mut [f32; 3],
        out_pos: &mut Vec<Vec3>,
        out_norm: &mut Vec<Vec3>,
        out_colors: &mut Vec<[f32; 3]>,
    ) {
        let nv_one = self.unit_dirs.len();
        let total = nv_one * 2;
        out_pos.resize(total, Vec3::ZERO);
        out_norm.resize(total, Vec3::Z);

        let m_l = Mat3::from_quat(eye_gaze_quat(look_side_l, look_up_l));
        let m_r = Mat3::from_quat(eye_gaze_quat(look_side_r, look_up_r));

        for (i, &d) in self.unit_dirs.iter().enumerate() {
            let n = m_l * d;
            out_norm[i] = n;
            out_pos[i] = self.center_l + n * self.radius;
        }
        for (i, &d) in self.unit_dirs.iter().enumerate() {
            let n = m_r * d;
            out_norm[nv_one + i] = n;
            out_pos[nv_one + i] = self.center_r + n * self.radius;
        }

        let clean_iris = [
            sanitize_01(iris_rgb[0]),
            sanitize_01(iris_rgb[1]),
            sanitize_01(iris_rgb[2]),
        ];
        let cache_hit = out_colors.len() == total
            && (clean_iris[0] - last_iris_rgb[0]).abs() < 1e-4
            && (clean_iris[1] - last_iris_rgb[1]).abs() < 1e-4
            && (clean_iris[2] - last_iris_rgb[2]).abs() < 1e-4;
        if !cache_hit {
            if (clean_iris[0] - self.iris_rgb[0]).abs() < 1e-4
                && (clean_iris[1] - self.iris_rgb[1]).abs() < 1e-4
                && (clean_iris[2] - self.iris_rgb[2]).abs() < 1e-4
            {
                out_colors.clear();
                out_colors.extend_from_slice(&self.base_colors);
            } else {
                *out_colors = compute_eye_colors(&self.unit_dirs, clean_iris);
            }
            *last_iris_rgb = clean_iris;
        }
    }

    /// Computes posed world-space eye vertices, outward normals, and colors.
    #[must_use]
    pub fn pose(
        &self,
        look_side_l: f32,
        look_up_l: f32,
        look_side_r: f32,
        look_up_r: f32,
        iris_rgb: [f32; 3],
    ) -> (Vec<Vec3>, Vec<Vec3>, Vec<[f32; 3]>) {
        let mut positions = Vec::with_capacity(self.unit_dirs.len() * 2);
        let mut normals = Vec::with_capacity(self.unit_dirs.len() * 2);
        let mut colors = Vec::new();
        let mut last_iris = [f32::NAN; 3];
        self.pose_into(
            look_side_l,
            look_up_l,
            look_side_r,
            look_up_r,
            iris_rgb,
            &mut last_iris,
            &mut positions,
            &mut normals,
            &mut colors,
        );
        (positions, normals, colors)
    }
}

#[inline]
fn eye_gaze_quat(look_side: f32, look_up: f32) -> Quat {
    let yaw = sanitize_sym(look_side) * MAX_EYE_YAW_RAD;
    let pitch = -sanitize_sym(look_up) * MAX_EYE_PITCH_RAD;
    Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch)
}

fn build_tear_meniscus_pair(radius: f32) -> (Vec<Vec3>, Vec<Vec3>, Vec<[f32; 3]>, Vec<u32>) {
    let r_safe = if radius.is_finite() { radius.max(0.005) } else { 0.010 };
    // Sub-millimeter meniscus film (≈0.32 mm thick at 10 mm eye radius) resting
    // slightly proud of the lower corneal/scleral margin.
    let tube_r = (0.032 * r_safe).clamp(0.00018, 0.00060);
    let shell_r = r_safe + tube_r * 0.48;
    let az_max = 0.50f32; // ±28.6° spanning lower almond aperture.
    let el_base = -0.34f32; // ~19.5° below horizontal gaze axis.

    let mut local_pos = Vec::with_capacity((TEAR_SEGS + 1) * TEAR_SECT + 2);
    let mut local_norm = Vec::with_capacity((TEAR_SEGS + 1) * TEAR_SECT + 2);
    let mut single_colors = Vec::with_capacity((TEAR_SEGS + 1) * TEAR_SECT + 2);
    let mut ring_centers = [Vec3::ZERO; TEAR_SEGS + 1];

    for i in 0..=TEAR_SEGS {
        let u = i as f32 / TEAR_SEGS as f32;
        let s = u * 2.0 - 1.0; // -1 .. +1
        let az = s * az_max;
        // Gently curves upward at medial/lateral canthi to match lower eyelid rim.
        let el = el_base + 0.14 * s * s;
        let ce = el.cos();
        let se = el.sin();
        let dir = vec3(az.sin() * ce, se, az.cos() * ce).normalize_or(Vec3::Z);
        let center = dir * shell_r;
        ring_centers[i] = center;

        let taper = (1.0 - 0.58 * s * s).max(0.28);
        let tr = tube_r * taper;
        let tangent = vec3(az.cos(), 0.0, -az.sin()).normalize_or(Vec3::X);
        let binorm = tangent.cross(dir).normalize_or(Vec3::Y);

        for j in 0..TEAR_SECT {
            let theta = core::f32::consts::TAU * (j as f32 / TEAR_SECT as f32);
            let ct = theta.cos();
            let st = theta.sin();
            let n = (dir * ct + binorm * st).normalize_or(dir);
            local_pos.push(center + n * tr);
            local_norm.push(n);
            // Bright glossy wet tear film catching specular sky/cornea sheen.
            let sheen = 0.82 + 0.16 * n.z.max(0.0) * (1.0 - 0.25 * s * s);
            single_colors.push([
                (sheen * 0.94).clamp(0.0, 1.0),
                (sheen * 0.97).clamp(0.0, 1.0),
                sheen.clamp(0.0, 1.0),
            ]);
        }
    }

    let cap_start_i = local_pos.len() as u32;
    let cap_start_n = -Vec3::X;
    local_pos.push(ring_centers[0]);
    local_norm.push(cap_start_n);
    single_colors.push([0.80, 0.86, 0.90]);

    let cap_end_i = local_pos.len() as u32;
    let cap_end_n = Vec3::X;
    local_pos.push(ring_centers[TEAR_SEGS]);
    local_norm.push(cap_end_n);
    single_colors.push([0.80, 0.86, 0.90]);

    let ring_v = |i: usize, j: usize| -> u32 { (i * TEAR_SECT + (j % TEAR_SECT)) as u32 };
    let mut indices_one = Vec::with_capacity(TEAR_SEGS * TEAR_SECT * 6 + TEAR_SECT * 6);
    for i in 0..TEAR_SEGS {
        for j in 0..TEAR_SECT {
            let a = ring_v(i, j);
            let b = ring_v(i + 1, j);
            let c = ring_v(i + 1, j + 1);
            let d = ring_v(i, j + 1);
            indices_one.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    for j in 0..TEAR_SECT {
        indices_one.extend_from_slice(&[cap_start_i, ring_v(0, j), ring_v(0, j + 1)]);
    }
    for j in 0..TEAR_SECT {
        indices_one.extend_from_slice(&[cap_end_i, ring_v(TEAR_SEGS, j + 1), ring_v(TEAR_SEGS, j)]);
    }

    let nv_one = local_pos.len() as u32;
    let mut indices = Vec::with_capacity(indices_one.len() * 2);
    indices.extend_from_slice(&indices_one);
    indices.extend(indices_one.iter().map(|&i| i + nv_one));

    let mut both_colors = Vec::with_capacity(single_colors.len() * 2);
    both_colors.extend_from_slice(&single_colors);
    both_colors.extend_from_slice(&single_colors);

    (local_pos, local_norm, both_colors, indices)
}

fn compute_eye_colors(unit_dirs: &[Vec3], iris_rgb: [f32; 3]) -> Vec<[f32; 3]> {
    let iris_rgb = [
        sanitize_01(iris_rgb[0]),
        sanitize_01(iris_rgb[1]),
        sanitize_01(iris_rgb[2]),
    ];
    let key_l = vec3(0.38, 0.56, 0.74).normalize_or(Vec3::Z);
    let view_d = Vec3::Z;
    let mut single = Vec::with_capacity(unit_dirs.len());
    for &d in unit_dirs {
        let ang = d.z.clamp(-1.0, 1.0).acos();
        let theta = d.y.atan2(d.x);
        // Subtle radial iris fibers.
        let fiber = 0.88 + 0.12 * (theta * 19.0).sin() * (theta * 7.0 + 0.9).cos();
        let c = if ang < 0.21 {
            // Crisp black pupil with soft antialiased boundary.
            let t = smoothstep(0.17, 0.21, ang);
            lerp3([0.02, 0.02, 0.03], [iris_rgb[0] * 0.55, iris_rgb[1] * 0.55, iris_rgb[2] * 0.55], t)
        } else if ang < 0.50 {
            // Rich iris gradient: warm inner collarette -> saturated mid-iris -> dark limbal ring,
            // modulated by cornea IOR=1.336 refraction caustic & Fresnel rim darkening.
            let u = ((ang - 0.21) / 0.29).clamp(0.0, 1.0);
            let inner = [
                (iris_rgb[0] * 1.18 + 0.08).min(1.0),
                (iris_rgb[1] * 1.05 + 0.05).min(1.0),
                (iris_rgb[2] * 0.82).min(1.0),
            ];
            let mid = [iris_rgb[0] * fiber, iris_rgb[1] * fiber, iris_rgb[2] * fiber];
            let base = if u < 0.35 {
                lerp3(inner, mid, u / 0.35)
            } else {
                let limbal = smoothstep(0.68, 1.0, u);
                lerp3(mid, [iris_rgb[0] * 0.18, iris_rgb[1] * 0.20, iris_rgb[2] * 0.24], limbal)
            };
            let refracted = cornea_caustic_color(base, key_l, view_d, d);
            // Blend into crisp limbal border.
            let border = smoothstep(0.45, 0.50, ang);
            lerp3(refracted, [0.09, 0.10, 0.13], border)
        } else {
            // Warm off-white sclera with delicate limbal feather and posterior rose tint.
            let edge_blend = smoothstep(0.50, 0.56, ang);
            let sclera_front = [0.94, 0.92, 0.89];
            let sclera_back = [0.84, 0.72, 0.70];
            let shade = smoothstep(0.95, 2.2, ang);
            let sclera = lerp3(sclera_front, sclera_back, shade);
            lerp3([0.13, 0.14, 0.17], sclera, edge_blend)
        };
        single.push(c);
    }

    let mut both = Vec::with_capacity(single.len() * 2);
    both.extend_from_slice(&single);
    both.extend_from_slice(&single);
    both
}

/// Output of applying the 65-channel muscle rig onto a [`GrownHuman`].
#[derive(Clone, Debug)]
pub struct PosedFace {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Per-vertex dynamic wrinkle strain (`0.0..=1.0`) for micro-normal / AO shaders.
    pub wrinkle_strain: Vec<f32>,
    pub eye_positions: Vec<Vec3>,
    pub eye_normals: Vec<Vec3>,
    pub eye_colors: Vec<[f32; 3]>,
    pub eye_indices: Vec<u32>,
    pub tear_meniscus_positions: Vec<Vec3>,
    pub tear_meniscus_normals: Vec<Vec3>,
    pub tear_meniscus_colors: Vec<[f32; 3]>,
    pub tear_meniscus_indices: Vec<u32>,
    eye_iris_rgb: [f32; 3],
    /// Private SIMD-aligned scratch buffers for L2-local zero-alloc normal recomputation.
    local_pos: Vec<Vec3A>,
    local_norm: Vec<Vec3A>,
}

impl PosedFace {
    /// Pre-allocates a reusable [`PosedFace`] seeded from `human` and `rig` for
    /// zero-allocation per-frame evaluation via [`FacialMuscleRig::apply_into`].
    #[must_use]
    pub fn for_rig(human: &GrownHuman, rig: &FacialMuscleRig) -> Self {
        let base_pos = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };
        let normals = if human.normals.len() == base_pos.len() {
            human.normals.clone()
        } else {
            compute_smooth_normals(base_pos, &human.indices)
        };
        let (eye_positions, eye_normals, eye_colors) =
            rig.eyes.pose(0.0, 0.0, 0.0, 0.0, rig.eyes.iris_rgb);
        let tear_nv = rig.eyes.tear_meniscus_vertex_count();
        let mut tear_meniscus_positions = vec![Vec3::ZERO; tear_nv];
        let mut tear_meniscus_normals = vec![Vec3::Z; tear_nv];
        rig.eyes.pose_tear_meniscus_into(
            0.0,
            0.0,
            0.0,
            0.0,
            &mut tear_meniscus_positions,
            &mut tear_meniscus_normals,
        );
        let dv = rig.dirty_verts.len();
        Self {
            positions: base_pos.to_vec(),
            normals,
            wrinkle_strain: vec![0.0; base_pos.len()],
            eye_positions,
            eye_normals,
            eye_colors,
            eye_indices: rig.eyes.indices.clone(),
            tear_meniscus_positions,
            tear_meniscus_normals,
            tear_meniscus_colors: rig.eyes.tear_meniscus_colors().to_vec(),
            tear_meniscus_indices: rig.eyes.tear_meniscus_indices().to_vec(),
            eye_iris_rgb: rig.eyes.iris_rgb,
            local_pos: vec![Vec3A::ZERO; dv],
            local_norm: vec![Vec3A::ZERO; dv],
        }
    }
    /// Returns a convenient read-only view of the eyeball mesh buffers for rendering.
    #[inline]
    #[must_use]
    pub fn eye_mesh(&self) -> (&[Vec3], &[Vec3], &[[f32; 3]], &[u32]) {
        (
            &self.eye_positions,
            &self.eye_normals,
            &self.eye_colors,
            &self.eye_indices,
        )
    }

    /// Returns a read-only view of the wet tear meniscus strip buffers for rendering.
    #[inline]
    #[must_use]
    pub fn tear_meniscus_mesh(&self) -> (&[Vec3], &[Vec3], &[[f32; 3]], &[u32]) {
        (
            &self.tear_meniscus_positions,
            &self.tear_meniscus_normals,
            &self.tear_meniscus_colors,
            &self.tear_meniscus_indices,
        )
    }

    /// Returns vertex counts `(body_verts, eye_verts, total_verts)`.
    #[inline]
    #[must_use]
    pub fn combined_vertex_counts(&self) -> (usize, usize, usize) {
        let b = self.positions.len();
        let e = self.eye_positions.len();
        (b, e, b + e)
    }
}

/// Precomputed sparse RigLogic-inspired PSD (Pose-Space Deformation) corrective
/// driven by the nonlinear product `w_a * w_b` of two muscle activations.
#[derive(Clone, Debug)]
struct PsdCorrective {
    ch_a: usize,
    ch_b: usize,
    deltas: Vec<(u32, Vec3)>,
}

/// Number of bilateral RigLogic-inspired PSD corrective combos (6 pairs × L/R).
const PSD_COUNT: usize = 12;

/// Eyelid-follows-gaze coupling gain lifting upper lid on `look_up > 0`.
const GAZE_LEVATOR_GAIN: f32 = 0.38;
/// Eyelid-follows-gaze coupling gain draping upper lid on `look_up < 0`.
const GAZE_BLINK_GAIN: f32 = 0.32;

/// Precomputed sparse facial muscle rig targeting `< 1.0 ms` per-frame `apply()`.
#[derive(Clone, Debug)]
pub struct FacialMuscleRig {
    pub landmarks: FacialLandmarks,
    pub eyes: EyePair,
    pub vertex_count: usize,
    /// Sparse `(vertex_idx, displacement)` pull table for each of the 65 channels.
    /// Non-linear channels (gaze, jaw hinge) leave their slot empty and are handled directly.
    muscle_deltas: Vec<Vec<(u32, Vec3)>>,
    /// 12 sparse nonlinear muscle-pair PSD corrective delta tables (`w_a * w_b`).
    psd_correctives: Vec<PsdCorrective>,
    /// Sparse `(vertex_idx, jaw_weight)` for smooth jaw hinge rotation and shifts.
    jaw_weights: Vec<(u32, f32)>,
    /// Sparse `(vertex_idx, slit_weight)` for the inner mouth-slit membrane recess
    /// that opens cleanly when `jaw_open` / lip-parting activates, revealing `OralCavity`
    /// while preserving watertight `(0, 0)` topology and crisp outer vermilion borders.
    mouth_slit_verts: Vec<(u32, f32)>,
    /// Sparse wrinkle-zone weights: `[crows_feet, nasolabial, glabella, forehead]`.
    wrinkle_zones: [Vec<(u32, f32)>; 4],
    /// Sparse set of all face vertices whose positions can change.
    dirty_verts: Vec<u32>,
    /// Interior face triangles mapped into compact `0..dirty_verts.len()` `u16` indices
    /// (6 B/tri vs 12 B/tri, branch-free L2-local normal accumulation).
    interior_local_tris: Vec<[u16; 3]>,
    /// Rim face triangles touching 1 or 2 dirty corners (or overflow if `dv > 65535`).
    border_dirty_tris: Vec<([u32; 3], u8)>,
}

impl FacialMuscleRig {
    /// Precomputes landmarks, watertight procedural eyeballs, sparse FACS muscle
    /// pull tables, wrinkle-strain zones, and dirty-triangle normal lists.
    #[must_use]
    pub fn build(human: &GrownHuman) -> Self {
        let pos = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };
        let normals_owned;
        let normals: &[Vec3] = if human.normals.len() == pos.len() {
            &human.normals
        } else {
            normals_owned = compute_smooth_normals(pos, &human.indices);
            &normals_owned
        };

        let lm = FacialLandmarks::detect(human);
        let sc = lm.scale;
        let eyes = EyePair::build(lm.eye_center_l, lm.eye_center_r, lm.eye_radius, DEFAULT_IRIS_RGB);

        let nv = pos.len();
        let mut muscle_deltas: Vec<Vec<(u32, Vec3)>> = (0..MUSCLE_COUNT).map(|_| Vec::new()).collect();
        let mut psd_correctives: Vec<PsdCorrective> = vec![
            // 0, 1: jaw_open × zygomaticus_major_l/r (de-pinch lip corner & soften cheek fold)
            PsdCorrective { ch_a: ch::JAW_OPEN, ch_b: ch::ZYGOMATICUS_MAJOR_L, deltas: Vec::new() },
            PsdCorrective { ch_a: ch::JAW_OPEN, ch_b: ch::ZYGOMATICUS_MAJOR_R, deltas: Vec::new() },
            // 2, 3: blink_l/r × cheek_raiser_l/r (eyelid-cheek volume clearance)
            PsdCorrective { ch_a: ch::BLINK_L, ch_b: ch::CHEEK_RAISER_L, deltas: Vec::new() },
            PsdCorrective { ch_a: ch::BLINK_R, ch_b: ch::CHEEK_RAISER_R, deltas: Vec::new() },
            // 4, 5: corrugator_l/r × orbicularis_oculi_l/r (glabella/brow anti-overlap)
            PsdCorrective { ch_a: ch::CORRUGATOR_L, ch_b: ch::ORBICULARIS_OCULI_L, deltas: Vec::new() },
            PsdCorrective { ch_a: ch::CORRUGATOR_R, ch_b: ch::ORBICULARIS_OCULI_R, deltas: Vec::new() },
            // 6, 7: jaw_open × orbicularis_oris_l/r (preserve lip arch thickness when open)
            PsdCorrective { ch_a: ch::JAW_OPEN, ch_b: ch::ORBICULARIS_ORIS_L, deltas: Vec::new() },
            PsdCorrective { ch_a: ch::JAW_OPEN, ch_b: ch::ORBICULARIS_ORIS_R, deltas: Vec::new() },
            // 8, 9: zygomaticus_major_l/r × orbicularis_oculi_l/r (Duchenne malar lift)
            PsdCorrective { ch_a: ch::ZYGOMATICUS_MAJOR_L, ch_b: ch::ORBICULARIS_OCULI_L, deltas: Vec::new() },
            PsdCorrective { ch_a: ch::ZYGOMATICUS_MAJOR_R, ch_b: ch::ORBICULARIS_OCULI_R, deltas: Vec::new() },
            // 10, 11: depressor_anguli_oris_l/r × mentalis (clean chin-dimple contour)
            PsdCorrective { ch_a: ch::DEPRESSOR_ANGULI_ORIS_L, ch_b: ch::MENTALIS, deltas: Vec::new() },
            PsdCorrective { ch_a: ch::DEPRESSOR_ANGULI_ORIS_R, ch_b: ch::MENTALIS, deltas: Vec::new() },
        ];
        debug_assert_eq!(psd_correctives.len(), PSD_COUNT);
        let mut jaw_weights: Vec<(u32, f32)> = Vec::new();
        let mut mouth_slit_verts: Vec<(u32, f32)> = Vec::new();
        let mut wrinkle_zones: [Vec<(u32, f32)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut movable = vec![false; nv];

        let eye_y = 0.5 * (lm.eye_center_l.y + lm.eye_center_r.y);
        let nose = lm.nose_tip;
        let mc = lm.mouth_center;
        let mouth_hw = 0.5 * (lm.mouth_corner_l.x.abs() + lm.mouth_corner_r.x.abs());

        // Broad front-face bounding filter so we touch zero body vertices.
        let face_y_min = lm.chin_y - 0.032 * sc;
        let face_y_max = lm.brow_y + 0.068 * sc;
        let face_x_max = 0.098 * sc;
        let face_z_min = lm.jaw_hinge.z - 0.015 * sc;

        for vi in 0..nv {
            let p = pos[vi];
            if !p.is_finite()
                || p.y < face_y_min
                || p.y > face_y_max
                || p.x.abs() > face_x_max
                || p.z < face_z_min
            {
                continue;
            }
            let n = normals[vi];
            let mut moved = false;
            let mut push_delta = |chan: usize, vi: usize, delta: Vec3| {
                // Filter sub-20 µm Gaussian tails to keep dirty_verts/dirty_tris compact.
                if delta.length_squared() > 4e-10 && delta.is_finite() {
                    muscle_deltas[chan].push((vi as u32, delta));
                    moved = true;
                }
            };
            let front_mask = smoothstep(-0.020 * sc, 0.012 * sc, p.z - lm.jaw_hinge.z);

            // Side weights (smoothly cross midline at 0 for natural asymmetry).
            let side_l = smoothstep(-0.004 * sc, 0.008 * sc, p.x);
            let side_r = smoothstep(-0.004 * sc, 0.008 * sc, -p.x);
            let ax = p.x.abs();

            // Upper / lower lip separation relative to mouth parting plane.
            let upper_lip_side = smoothstep(-0.0022 * sc, 0.0028 * sc, p.y - mc.y);
            let lower_lip_side = smoothstep(-0.0022 * sc, 0.0028 * sc, mc.y - p.y);
            let mouth_front = smoothstep(nose.z - 0.048 * sc, nose.z - 0.026 * sc, p.z);

            // ── 1. Brows & forehead ──────────────────────────────────────────
            let inner_brow_l = gauss(p.x - 0.014 * sc, 0.016 * sc)
                * gauss(p.y - lm.brow_y, 0.018 * sc)
                * front_mask;
            let inner_brow_r = gauss(p.x + 0.014 * sc, 0.016 * sc)
                * gauss(p.y - lm.brow_y, 0.018 * sc)
                * front_mask;
            let outer_brow_l = gauss(p.x - 0.042 * sc, 0.020 * sc)
                * gauss(p.y - (lm.brow_y + 0.002 * sc), 0.020 * sc)
                * front_mask;
            let outer_brow_r = gauss(p.x + 0.042 * sc, 0.020 * sc)
                * gauss(p.y - (lm.brow_y + 0.002 * sc), 0.020 * sc)
                * front_mask;

            // Keep brow pulls mostly above the eyeball opening.
            let above_eye = smoothstep(eye_y + 0.004 * sc, eye_y + 0.011 * sc, p.y);

            push_delta(
                ch::FRONTALIS_INNER_L,
                vi,
                vec3(0.0, 0.0056 * sc, 0.0010 * sc) * inner_brow_l * above_eye,
            );
            push_delta(
                ch::FRONTALIS_INNER_R,
                vi,
                vec3(0.0, 0.0056 * sc, 0.0010 * sc) * inner_brow_r * above_eye,
            );
            push_delta(
                ch::FRONTALIS_OUTER_L,
                vi,
                vec3(0.0006 * sc, 0.0050 * sc, 0.0007 * sc) * outer_brow_l * above_eye,
            );
            push_delta(
                ch::FRONTALIS_OUTER_R,
                vi,
                vec3(-0.0006 * sc, 0.0050 * sc, 0.0007 * sc) * outer_brow_r * above_eye,
            );

            // Corrugator: pulls brows inward & downward with frown compression.
            let corr_l = gauss(p.x - 0.019 * sc, 0.017 * sc)
                * gauss(p.y - (lm.brow_y - 0.002 * sc), 0.013 * sc)
                * front_mask;
            let corr_r = gauss(p.x + 0.019 * sc, 0.017 * sc)
                * gauss(p.y - (lm.brow_y - 0.002 * sc), 0.013 * sc)
                * front_mask;
            push_delta(
                ch::CORRUGATOR_L,
                vi,
                vec3(-0.0040 * sc, -0.0042 * sc, 0.0010 * sc) * corr_l * above_eye,
            );
            push_delta(
                ch::CORRUGATOR_R,
                vi,
                vec3(0.0040 * sc, -0.0042 * sc, 0.0010 * sc) * corr_r * above_eye,
            );

            // ── 2. Eyes & eyelids (blink, levator, orbicularis oculi) ────────
            for (side_idx, (ec, sign)) in
                [(lm.eye_center_l, 1.0f32), (lm.eye_center_r, -1.0f32)].into_iter().enumerate()
            {
                let dx = p.x - ec.x;
                let dy = p.y - ec.y;
                let dz = p.z - ec.z;
                // Only affect eyelid region in front of eyeball equator.
                let lid_depth = smoothstep(-0.004 * sc, 0.005 * sc, dz);
                if lid_depth > 0.001 {
                    let lid_x = gauss(dx, 0.0105 * sc);
                    let upper_band = gauss(dy - 0.0045 * sc, 0.0052 * sc)
                        * smoothstep(-0.0012 * sc, 0.0020 * sc, dy);
                    let lower_band = gauss(dy + 0.0045 * sc, 0.0048 * sc)
                        * smoothstep(-0.0012 * sc, 0.0020 * sc, -dy);

                    // Blink: upper lid sweeps cleanly DOWN and slightly forward over cornea,
                    // lower lid rises slightly to meet it.
                    let w_up = lid_x * upper_band * lid_depth;
                    let w_lo = lid_x * lower_band * lid_depth;
                    let blink_d = vec3(0.0, -0.0102 * sc, 0.0036 * sc) * w_up
                        + vec3(0.0, 0.0032 * sc, 0.0014 * sc) * w_lo;
                    push_delta(ch::BLINK_L + side_idx, vi, blink_d);

                    // Levator palpebrae: widens eye by lifting upper eyelid.
                    push_delta(
                        ch::LEVATOR_PALPEBRAE_L + side_idx,
                        vi,
                        vec3(0.0, 0.0046 * sc, 0.0006 * sc) * w_up,
                    );

                    // Orbicularis oculi: Duchenne squint lifting lower lid & crinkling outer corner.
                    let outer_corner = gauss(dx - sign * 0.014 * sc, 0.011 * sc)
                        * gauss(dy, 0.011 * sc)
                        * lid_depth;
                    let sq_lo = gauss(dx, 0.014 * sc)
                        * gauss(dy + 0.0075 * sc, 0.0075 * sc)
                        * lid_depth;
                    let ooc_d = vec3(-sign * 0.0022 * sc, 0.0048 * sc, 0.0012 * sc) * sq_lo
                        + vec3(-sign * 0.0032 * sc, 0.0018 * sc, 0.0008 * sc) * outer_corner;
                    push_delta(ch::ORBICULARIS_OCULI_L + side_idx, vi, ooc_d);

                    // Crow's feet wrinkle zone.
                    let cf_w = gauss(dx - sign * 0.017 * sc, 0.011 * sc)
                        * gauss(dy + 0.001 * sc, 0.010 * sc)
                        * lid_depth;
                    if cf_w > 0.06 {
                        wrinkle_zones[0].push((vi as u32, cf_w.min(1.0)));
                    }
                }
            }

            // ── 3. Nose & nostrils ───────────────────────────────────────────
            for (side_idx, sign) in [1.0f32, -1.0f32].into_iter().enumerate() {
                let wing = gauss(p.x - sign * 0.0135 * sc, 0.0085 * sc)
                    * gauss(p.y - (nose.y - 0.003 * sc), 0.0085 * sc)
                    * smoothstep(nose.z - 0.032 * sc, nose.z - 0.012 * sc, p.z);
                push_delta(
                    ch::NOSTRIL_FLARE_L + side_idx,
                    vi,
                    vec3(sign * 0.0032 * sc, 0.0014 * sc, 0.0016 * sc) * wing,
                );
                push_delta(
                    ch::NOSTRIL_PRESS_L + side_idx,
                    vi,
                    vec3(-sign * 0.0026 * sc, -0.0008 * sc, -0.0008 * sc) * wing,
                );

                // Levator labii alaeque nasi: nose-wing & medial upper lip sneer.
                let llan = gauss(p.x - sign * 0.012 * sc, 0.0095 * sc)
                    * gauss(p.y - (nose.y - 0.009 * sc), 0.012 * sc)
                    * mouth_front;
                push_delta(
                    ch::LEVATOR_LABII_ALAEQUE_NASI_L + side_idx,
                    vi,
                    vec3(sign * 0.0012 * sc, 0.0046 * sc, 0.0016 * sc) * llan,
                );
            }

            // ── 4. Mouth, smile, smirk, cheeks & lips ────────────────────────
            let cheek_front = smoothstep(nose.z - 0.068 * sc, nose.z - 0.032 * sc, p.z);
            let below_nose_base = smoothstep(nose.y - 0.005 * sc, nose.y - 0.016 * sc, p.y);
            for (side_idx, (corner, sign)) in
                [(lm.mouth_corner_l, 1.0f32), (lm.mouth_corner_r, -1.0f32)].into_iter().enumerate()
            {
                let cw = gauss(p.x - corner.x, 0.0135 * sc)
                    * gauss(p.y - corner.y, 0.0115 * sc)
                    * mouth_front;
                let ec = if side_idx == 0 {
                    lm.eye_center_l
                } else {
                    lm.eye_center_r
                };
                // Coupled upper-cheek volume bulge during Duchenne smile.
                let cheek_w = gauss(p.x - (ec.x + sign * 0.006 * sc), 0.022 * sc)
                    * gauss(p.y - (nose.y + 0.003 * sc), 0.018 * sc)
                    * cheek_front;

                // Zygomaticus major: lifts & widens mouth corners + bulges cheeks (+Z)!
                push_delta(
                    ch::ZYGOMATICUS_MAJOR_L + side_idx,
                    vi,
                    vec3(sign * 0.0068 * sc, 0.0066 * sc, 0.0020 * sc) * cw
                        + vec3(sign * 0.0014 * sc, 0.0028 * sc, 0.0030 * sc) * cheek_w,
                );

                // Zygomaticus minor: lifts lateral upper lip (gated below nose base).
                let zmin_w = gauss(p.x - sign * mouth_hw * 0.68, 0.012 * sc)
                    * gauss(p.y - (mc.y + 0.007 * sc), 0.010 * sc)
                    * upper_lip_side
                    * below_nose_base
                    * mouth_front;
                push_delta(
                    ch::ZYGOMATICUS_MINOR_L + side_idx,
                    vi,
                    vec3(sign * 0.0014 * sc, 0.0026 * sc, 0.0010 * sc) * zmin_w,
                );

                // Levator labii: lifts central-lateral upper lip (gated below nose base).
                let ll_w = gauss(p.x - sign * mouth_hw * 0.42, 0.012 * sc)
                    * gauss(p.y - (mc.y + 0.008 * sc), 0.010 * sc)
                    * upper_lip_side
                    * below_nose_base
                    * mouth_front;
                push_delta(
                    ch::LEVATOR_LABII_L + side_idx,
                    vi,
                    vec3(0.0, 0.0030 * sc, 0.0012 * sc) * ll_w,
                );

                // Depressor anguli oris: pulls mouth corner downward.
                push_delta(
                    ch::DEPRESSOR_ANGULI_ORIS_L + side_idx,
                    vi,
                    vec3(sign * 0.0010 * sc, -0.0072 * sc, -0.0004 * sc) * cw,
                );

                // Depressor labii: pulls lower lip down & slightly out.
                let dl_w = gauss(p.x - sign * mouth_hw * 0.40, 0.013 * sc)
                    * gauss(p.y - (mc.y - 0.008 * sc), 0.010 * sc)
                    * lower_lip_side
                    * mouth_front;
                push_delta(
                    ch::DEPRESSOR_LABII_L + side_idx,
                    vi,
                    vec3(sign * 0.0008 * sc, -0.0058 * sc, 0.0014 * sc) * dl_w,
                );

                // Risorius: pulls mouth corner straight laterally.
                push_delta(
                    ch::RISORIUS_L + side_idx,
                    vi,
                    vec3(sign * 0.0068 * sc, 0.0006 * sc, -0.0012 * sc) * cw,
                );

                // Buccinator: draws cheek corner inward & back.
                let buc_w = gauss(p.x - sign * (mouth_hw + 0.018 * sc), 0.019 * sc)
                    * gauss(p.y - (mc.y + 0.006 * sc), 0.018 * sc)
                    * cheek_front;
                push_delta(
                    ch::BUCCINATOR_L + side_idx,
                    vi,
                    vec3(-sign * 0.0046 * sc, 0.0004 * sc, -0.0036 * sc) * buc_w,
                );

                // Cheek raiser (volume-preserving upward + outward malar bulge).
                push_delta(
                    ch::CHEEK_RAISER_L + side_idx,
                    vi,
                    vec3(sign * 0.0016 * sc, 0.0048 * sc, 0.0042 * sc) * cheek_w,
                );

                // Cheek puff / suck along outward face normal.
                let puff_w = gauss(p.x - sign * (mouth_hw + 0.022 * sc), 0.024 * sc)
                    * gauss(p.y - (mc.y + 0.008 * sc), 0.024 * sc)
                    * cheek_front;
                let out_n = vec3(n.x, n.y * 0.2, n.z.max(0.15)).try_normalize().unwrap_or(vec3(sign, 0.0, 0.4));
                push_delta(ch::CHEEK_PUFF_L + side_idx, vi, out_n * (0.0088 * sc * puff_w));
                push_delta(ch::CHEEK_SUCK_L + side_idx, vi, -out_n * (0.0074 * sc * puff_w));

                // Orbicularis oris & lip pucker / funnel / press / tighten / rolls.
                let lip_band = gauss(p.x, mouth_hw * 1.15)
                    * gauss(p.y - mc.y, 0.0115 * sc)
                    * mouth_front;
                let s_w = if side_idx == 0 { side_l } else { side_r };
                let lw = lip_band * s_w;
                let to_center_x = (-p.x).clamp(-mouth_hw, mouth_hw);
                push_delta(
                    ch::ORBICULARIS_ORIS_L + side_idx,
                    vi,
                    vec3(to_center_x * 0.28, (mc.y - p.y) * 0.14, 0.0046 * sc) * lw,
                );
                push_delta(
                    ch::FUNNEL_L + side_idx,
                    vi,
                    vec3(to_center_x * 0.18, (p.y - mc.y) * 0.26, 0.0062 * sc) * lw,
                );
                push_delta(
                    ch::ROLL_UPPER_LIP_L + side_idx,
                    vi,
                    vec3(0.0, -0.0022 * sc, -0.0030 * sc) * lw * upper_lip_side,
                );
                push_delta(
                    ch::ROLL_LOWER_LIP_L + side_idx,
                    vi,
                    vec3(0.0, 0.0022 * sc, -0.0030 * sc) * lw * lower_lip_side,
                );
                push_delta(
                    ch::LIP_PRESS_L + side_idx,
                    vi,
                    vec3(0.0, (mc.y - p.y) * 0.35, -0.0022 * sc) * lw,
                );
                push_delta(
                    ch::LIP_TIGHTEN_L + side_idx,
                    vi,
                    vec3(sign * 0.0018 * sc, (mc.y - p.y) * 0.28, -0.0026 * sc) * lw,
                );
                push_delta(
                    ch::LIPS_TOGETHER_L + side_idx,
                    vi,
                    vec3(0.0, (mc.y - p.y) * 0.42, 0.0006 * sc) * lw,
                );

                // Nasolabial fold wrinkle zone.
                let nl_w = gauss(
                    p.x - sign * (0.015 * sc + (nose.y - p.y).max(0.0) * 0.35),
                    0.0095 * sc,
                ) * smoothstep(mc.y - 0.006 * sc, mc.y + 0.006 * sc, p.y)
                    * smoothstep(nose.y + 0.004 * sc, nose.y - 0.008 * sc, p.y)
                    * mouth_front;
                if nl_w > 0.06 {
                    wrinkle_zones[1].push((vi as u32, nl_w.min(1.0)));
                }
            }

            // ── 5. Midline muscles (mentalis, shrug, mouth_side) ─────────────
            let chin_w = gauss(p.x, 0.018 * sc)
                * gauss(p.y - (lm.chin_y + 0.014 * sc), 0.014 * sc)
                * mouth_front;
            push_delta(
                ch::MENTALIS,
                vi,
                vec3(0.0, 0.0052 * sc, 0.0022 * sc) * chin_w,
            );

            let shrug_w = gauss(p.x, 0.022 * sc)
                * gauss(p.y - (mc.y + 0.006 * sc), 0.010 * sc)
                * upper_lip_side
                * mouth_front;
            push_delta(
                ch::UPPER_LIP_SHRUG,
                vi,
                vec3(0.0, 0.0044 * sc, 0.0014 * sc) * shrug_w,
            );

            let mouth_side_w = gauss(p.x, mouth_hw * 1.45)
                * gauss(p.y - mc.y, 0.018 * sc)
                * mouth_front;
            push_delta(
                ch::MOUTH_SIDE,
                vi,
                vec3(0.0072 * sc, 0.0, 0.0) * mouth_side_w,
            );

            // Minimal oral-floor response for tongue channels (CC0 mesh has no separate tongue).
            let tongue_w = gauss(p.x, 0.012 * sc)
                * gauss(p.y - (mc.y - 0.006 * sc), 0.008 * sc)
                * smoothstep(nose.z - 0.055 * sc, nose.z - 0.030 * sc, p.z)
                * smoothstep(nose.z - 0.016 * sc, nose.z - 0.026 * sc, p.z);
            push_delta(ch::TONGUE_OUT, vi, vec3(0.0, -0.0010 * sc, 0.0024 * sc) * tongue_w);
            push_delta(ch::TONGUE_SIDE, vi, vec3(0.0016 * sc, 0.0, 0.0) * tongue_w);
            push_delta(ch::TONGUE_UP, vi, vec3(0.0, 0.0016 * sc, 0.0) * tongue_w);

            // ── 6. Jaw hinge weight (chin + lower lip + mandible) ────────────
            // Smoothly respect the CC0 folded inner-lip seam: vertices tucked
            // inside the lip band facing downward (`n.y < 0`) belong to the upper
            // lip underside (anchored to maxilla), while upward-facing inner lip
            // vertices (`n.y > 0`) belong to the lower lip (ride the mandible).
            let dy_mc = p.y - mc.y;
            let dz_mc = p.z - mc.z;
            let u_lip = (ax / (mouth_hw * 0.96)).clamp(0.0, 1.0);
            let dz_curved = dz_mc + 0.0060 * sc * u_lip * u_lip;
            let base_j_below = smoothstep(-0.0025 * sc, 0.0045 * sc, mc.y - p.y);
            let in_inner_lip = ax < mouth_hw * 1.12
                && dy_mc.abs() < 0.0048 * sc
                && dz_curved < -0.0006 * sc
                && dz_mc > -0.0115 * sc;
            let j_below = if in_inner_lip {
                let lip_side = smoothstep(-0.40, 0.40, n.y);
                let inner_blend = smoothstep(-0.0006 * sc, -0.0034 * sc, dz_curved);
                base_j_below * (1.0 - inner_blend) + lip_side * inner_blend
            } else {
                base_j_below
            };
            let j_neck = smoothstep(lm.chin_y - 0.028 * sc, lm.chin_y - 0.004 * sc, p.y);
            let j_width = smoothstep(0.088 * sc, 0.038 * sc, ax);
            let j_depth = smoothstep(lm.jaw_hinge.z - 0.008 * sc, lm.jaw_hinge.z + 0.045 * sc, p.z);
            let jw = j_below * j_neck * j_width * j_depth;
            drop(push_delta);
            if jw > 0.015 {
                jaw_weights.push((vi as u32, jw));
                moved = true;
            }

            // ── 6a. Inner mouth-slit membrane band (reveals OralCavity when open) ─
            // Measure recess depth relative to the curved horseshoe lip plane
            // (`lip_z(u) = mc.z - 0.0060*sc*u^2`) so the central upper lip arches
            // cleanly over the incisors instead of dipping relative to the sides.
            if ax < mouth_hw * 0.96 && dz_curved < -0.0006 * sc && dz_mc > -0.0110 * sc {
                let arch = (1.0 - u_lip * u_lip).max(0.0);
                let wx = arch.powf(0.55);
                let depth_in = smoothstep(-0.0006 * sc, -0.0032 * sc, dz_curved);
                let half_h = (0.0046 * (0.45 + 0.55 * arch.sqrt())) * sc;
                let wy = gauss(dy_mc, half_h * 0.72)
                    * smoothstep(half_h * 1.35, half_h * 0.65, dy_mc.abs());
                let slit_w = (wx * wy * depth_in).clamp(0.0, 1.0);
                if slit_w > 0.14 {
                    mouth_slit_verts.push((vi as u32, slit_w));
                    moved = true;
                }
            }

            // ── 6b. 12 RigLogic-inspired nonlinear PSD corrective combos ─────
            let mut push_psd = |slot: usize, delta: Vec3| {
                // Skip sub-0.03 mm tail noise to keep dirty_verts/dirty_tris lean.
                if delta.length_squared() > 1e-9 && delta.is_finite() {
                    psd_correctives[slot].deltas.push((vi as u32, delta));
                    moved = true;
                }
            };
            for (side_idx, ((corner, ec), sign)) in [
                ((lm.mouth_corner_l, lm.eye_center_l), 1.0f32),
                ((lm.mouth_corner_r, lm.eye_center_r), -1.0f32),
            ]
            .into_iter()
            .enumerate()
            {
                let s_w = if side_idx == 0 { side_l } else { side_r };

                // Pair 0/1: jaw_open × zygomaticus_major — de-pinch corner & soften fold.
                let corner_psd = gauss(p.x - corner.x, 0.015 * sc)
                    * gauss(p.y - corner.y, 0.013 * sc)
                    * mouth_front;
                push_psd(
                    side_idx,
                    vec3(-sign * 0.0014 * sc, -0.0018 * sc, 0.0018 * sc) * corner_psd,
                );

                // Pair 2/3: blink × cheek_raiser — eyelid-cheek volume clearance.
                let infraorb = gauss(p.x - ec.x, 0.014 * sc)
                    * gauss(p.y - (ec.y - 0.0065 * sc), 0.0075 * sc)
                    * smoothstep(-0.003 * sc, 0.005 * sc, p.z - ec.z);
                push_psd(
                    2 + side_idx,
                    vec3(0.0, -0.0019 * sc, 0.0018 * sc) * infraorb,
                );

                // Pair 4/5: corrugator × orbicularis_oculi — glabella/brow anti-overlap.
                let brow_psd = gauss(p.x - sign * 0.015 * sc, 0.016 * sc)
                    * gauss(p.y - (lm.brow_y - 0.002 * sc), 0.012 * sc)
                    * front_mask;
                push_psd(
                    4 + side_idx,
                    vec3(-sign * 0.0006 * sc, 0.0015 * sc, 0.0017 * sc) * brow_psd,
                );

                // Pair 6/7: jaw_open × orbicularis_oris — preserve lip arch fullness.
                let lip_arch = gauss(p.x, mouth_hw * 1.12)
                    * gauss(p.y - mc.y, 0.011 * sc)
                    * mouth_front
                    * s_w;
                let part_y = if p.y >= mc.y { 0.0010 * sc } else { -0.0010 * sc };
                push_psd(
                    6 + side_idx,
                    vec3(0.0, part_y, 0.0022 * sc) * lip_arch,
                );

                // Pair 8/9: zygomaticus_major × orbicularis_oculi — Duchenne malar lift.
                let malar = gauss(p.x - (ec.x + sign * 0.009 * sc), 0.020 * sc)
                    * gauss(p.y - (nose.y + 0.008 * sc), 0.016 * sc)
                    * cheek_front;
                push_psd(
                    8 + side_idx,
                    vec3(sign * 0.0009 * sc, 0.0025 * sc, 0.0024 * sc) * malar,
                );

                // Pair 10/11: depressor_anguli_oris × mentalis — clean chin-dimple contour.
                let chin_psd = gauss(p.x - sign * 0.014 * sc, 0.016 * sc)
                    * gauss(p.y - (lm.chin_y + 0.018 * sc), 0.012 * sc)
                    * mouth_front;
                push_psd(
                    10 + side_idx,
                    vec3(sign * 0.0006 * sc, -0.0013 * sc, 0.0016 * sc) * chin_psd,
                );
            }
            drop(push_psd);

            if moved {
                movable[vi] = true;
            }

            // ── 7. Glabella & forehead wrinkle zones ─────────────────────────
            let glab_w = gauss(p.x, 0.013 * sc)
                * gauss(p.y - (lm.brow_y + 0.001 * sc), 0.012 * sc)
                * front_mask;
            if glab_w > 0.06 {
                wrinkle_zones[2].push((vi as u32, glab_w.min(1.0)));
            }
            let fh_w = gauss(p.x, 0.036 * sc)
                * gauss(p.y - (lm.brow_y + 0.026 * sc), 0.018 * sc)
                * front_mask;
            if fh_w > 0.06 {
                wrinkle_zones[3].push((vi as u32, fh_w.min(1.0)));
            }
        }

        let movable_verts: Vec<u32> = movable
            .iter()
            .enumerate()
            .filter_map(|(vi, &m)| m.then_some(vi as u32))
            .collect();
        let use_local_u16 = movable_verts.len() <= u16::MAX as usize;
        let mut global_to_local = if use_local_u16 {
            vec![u16::MAX; nv]
        } else {
            Vec::new()
        };
        if use_local_u16 {
            for (li, &vi) in movable_verts.iter().enumerate() {
                global_to_local[vi as usize] = li as u16;
            }
        }

        // Split dirty triangles into compact L2-local interior tris (`flags == 7`)
        // and thin border ring (`flags != 7`).
        let mut interior_local_tris = Vec::with_capacity(6_000);
        let mut border_dirty_tris = Vec::with_capacity(512);
        for tri in human.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let flags = (movable[a] as u8) | ((movable[b] as u8) << 1) | ((movable[c] as u8) << 2);
            if flags == 7 && use_local_u16 {
                interior_local_tris.push([
                    global_to_local[a],
                    global_to_local[b],
                    global_to_local[c],
                ]);
            } else if flags != 0 {
                border_dirty_tris.push(([tri[0], tri[1], tri[2]], flags));
            }
        }

        Self {
            landmarks: lm,
            eyes,
            vertex_count: nv,
            muscle_deltas,
            psd_correctives,
            jaw_weights,
            mouth_slit_verts,
            wrinkle_zones,
            dirty_verts: movable_verts,
            interior_local_tris,
            border_dirty_tris,
        }
    }

    /// Number of inner mouth-slit membrane vertices that recess backward when
    /// the mouth opens so [`OralCavity`](crate::OralCavity) teeth and tongue
    /// are unobstructed while preserving watertight `(0, 0)` body topology.
    #[inline]
    #[must_use]
    pub fn mouth_slit_vertex_count(&self) -> usize {
        self.mouth_slit_verts.len()
    }

    /// Sparse `(vertex_index, slit_weight)` entries for the inner mouth-slit membrane.
    #[inline]
    #[must_use]
    pub fn mouth_slit_vertices(&self) -> &[(u32, f32)] {
        &self.mouth_slit_verts
    }

    /// Applies the 65-channel muscle vector with the default iris color (`DEFAULT_IRIS_RGB`).
    #[must_use]
    pub fn apply(&self, human: &GrownHuman, muscles: &[f32; MUSCLE_COUNT]) -> PosedFace {
        self.apply_into_mesh(human, muscles, DEFAULT_IRIS_RGB)
    }

    /// Applies the 65-channel muscle vector and custom iris RGB onto `human`,
    /// returning posed body positions/normals, dynamic wrinkle strain, and posed eyeballs.
    #[must_use]
    pub fn apply_into_mesh(
        &self,
        human: &GrownHuman,
        muscles: &[f32; MUSCLE_COUNT],
        iris_rgb: [f32; 3],
    ) -> PosedFace {
        let base_pos = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };
        if base_pos.len() != self.vertex_count {
            // Return unmodified neutral pose safely instead of panicking or indexing OOB.
            let normals = if human.normals.len() == base_pos.len() {
                human.normals.clone()
            } else {
                compute_smooth_normals(base_pos, &human.indices)
            };
            let (eye_positions, eye_normals, eye_colors) =
                self.eyes.pose(0.0, 0.0, 0.0, 0.0, iris_rgb);
            let tear_nv = self.eyes.tear_meniscus_vertex_count();
            let mut tear_meniscus_positions = vec![Vec3::ZERO; tear_nv];
            let mut tear_meniscus_normals = vec![Vec3::Z; tear_nv];
            self.eyes.pose_tear_meniscus_into(
                0.0,
                0.0,
                0.0,
                0.0,
                &mut tear_meniscus_positions,
                &mut tear_meniscus_normals,
            );
            return PosedFace {
                positions: base_pos.to_vec(),
                normals,
                wrinkle_strain: vec![0.0; base_pos.len()],
                eye_positions,
                eye_normals,
                eye_colors,
                eye_indices: self.eyes.indices.clone(),
                tear_meniscus_positions,
                tear_meniscus_normals,
                tear_meniscus_colors: self.eyes.tear_meniscus_colors().to_vec(),
                tear_meniscus_indices: self.eyes.tear_meniscus_indices().to_vec(),
                eye_iris_rgb: [
                    sanitize_01(iris_rgb[0]),
                    sanitize_01(iris_rgb[1]),
                    sanitize_01(iris_rgb[2]),
                ],
                local_pos: Vec::new(),
                local_norm: Vec::new(),
            };
        }

        let mut out = PosedFace::for_rig(human, self);
        self.apply_into(human, muscles, iris_rgb, &mut out);
        out
    }

    /// Zero-allocation per-frame evaluation into a reusable [`PosedFace`]
    /// created with [`PosedFace::for_rig`].
    ///
    /// Resets only `dirty_verts` and `wrinkle_zones` (never copying untouched
    /// body vertices or cloning `eye_indices`). Falls back safely without panic
    /// if `human` or `out` vertex counts do not match `self.vertex_count`.
    pub fn apply_into(
        &self,
        human: &GrownHuman,
        muscles: &[f32; MUSCLE_COUNT],
        iris_rgb: [f32; 3],
        out: &mut PosedFace,
    ) {
        let base_pos = if human.rest_positions.len() == human.positions.len()
            && !human.rest_positions.is_empty()
        {
            &human.rest_positions
        } else {
            &human.positions
        };
        if base_pos.len() != self.vertex_count {
            *out = self.apply_into_mesh(human, muscles, iris_rgb);
            return;
        }
        let dv = self.dirty_verts.len();
        let tear_nv = self.eyes.tear_meniscus_vertex_count();
        if out.positions.len() != self.vertex_count
            || out.normals.len() != self.vertex_count
            || out.wrinkle_strain.len() != self.vertex_count
            || out.eye_indices.len() != self.eyes.indices.len()
            || out.tear_meniscus_positions.len() != tear_nv
            || out.tear_meniscus_normals.len() != tear_nv
            || out.local_pos.len() != dv
            || out.local_norm.len() != dv
        {
            *out = PosedFace::for_rig(human, self);
        }

        // Reset ONLY movable face vertices back to rest (zero full-body copy!).
        for &vi in &self.dirty_verts {
            out.positions[vi as usize] = base_pos[vi as usize];
        }
        for zone in &self.wrinkle_zones {
            for &(vi, _) in zone {
                out.wrinkle_strain[vi as usize] = 0.0;
            }
        }

        // 1. Apply sparse linear FACS muscle pull tables (with blink-gated eyelid-follows-gaze coupling).
        let look_up_l = sanitize_sym(muscles[ch::LOOK_UP_L]);
        let look_up_r = sanitize_sym(muscles[ch::LOOK_UP_R]);
        let blink_open_l = 1.0 - sanitize_01(muscles[ch::BLINK_L]);
        let blink_open_r = 1.0 - sanitize_01(muscles[ch::BLINK_R]);
        for (ci, table) in self.muscle_deltas.iter().enumerate() {
            if table.is_empty() {
                continue;
            }
            let w = match ci {
                // Idempotent `max` avoids double-counting when FaceMicroLife already applied gaze-lid coupling.
                ch::LEVATOR_PALPEBRAE_L => sanitize_01(muscles[ci])
                    .max(GAZE_LEVATOR_GAIN * look_up_l.max(0.0) * blink_open_l)
                    .clamp(0.0, 1.0),
                ch::LEVATOR_PALPEBRAE_R => sanitize_01(muscles[ci])
                    .max(GAZE_LEVATOR_GAIN * look_up_r.max(0.0) * blink_open_r)
                    .clamp(0.0, 1.0),
                ch::BLINK_L => sanitize_01(muscles[ci])
                    .max(GAZE_BLINK_GAIN * (-look_up_l).max(0.0))
                    .clamp(0.0, 1.0),
                ch::BLINK_R => sanitize_01(muscles[ci])
                    .max(GAZE_BLINK_GAIN * (-look_up_r).max(0.0))
                    .clamp(0.0, 1.0),
                ch::MOUTH_SIDE | ch::TONGUE_SIDE | ch::TONGUE_UP => sanitize_sym(muscles[ci]),
                _ => sanitize_01(muscles[ci]),
            };
            if w.abs() <= 1e-5 {
                continue;
            }
            for &(vi, delta) in table {
                out.positions[vi as usize] += delta * w;
            }
        }

        // 1b. Apply 12 sparse nonlinear PSD corrective combos (a * b product weights).
        for psd in &self.psd_correctives {
            let wa = sanitize_01(muscles[psd.ch_a]);
            let wb = sanitize_01(muscles[psd.ch_b]);
            let wp = wa * wb;
            if wp <= 1e-4 {
                continue;
            }
            for &(vi, delta) in &psd.deltas {
                out.positions[vi as usize] += delta * wp;
            }
        }

        // 2. Apply smooth jaw hinge rotation + lateral swing + protrusion.
        let jaw_open = sanitize_01(muscles[ch::JAW_OPEN]);
        let jaw_side = sanitize_sym(muscles[ch::JAW_SIDE]);
        let jaw_fwd = sanitize_01(muscles[ch::JAW_FORWARD]);
        if jaw_open > 1e-4 || jaw_side.abs() > 1e-4 || jaw_fwd > 1e-4 {
            let hinge = self.landmarks.jaw_hinge;
            let m_jaw = Mat3::from_quat(
                Quat::from_rotation_y(jaw_side * MAX_JAW_SIDE_RAD)
                    * Quat::from_rotation_x(jaw_open * MAX_JAW_OPEN_RAD),
            );
            let fwd_shift = vec3(0.0, 0.0, jaw_fwd * 0.0085 * self.landmarks.scale);
            let offset = hinge - m_jaw * hinge + fwd_shift;
            for &(vi, jw) in &self.jaw_weights {
                let idx = vi as usize;
                let p = out.positions[idx];
                out.positions[idx] = p + (m_jaw * p + offset - p) * jw;
            }
        }

        // 2b. Inner mouth-slit membrane recess: when mouth opens past rest
        // threshold (`open > 0.04`), smoothly tuck the sealed inner lip seam
        // backward along `-Z` behind OralCavity teeth, tongue, and hood while
        // keeping neutral/closed smiles bit-for-bit identical (`recess == 0.0`).
        let lev_l = sanitize_01(muscles[ch::LEVATOR_LABII_L]);
        let lev_r = sanitize_01(muscles[ch::LEVATOR_LABII_R]);
        let shrug = sanitize_01(muscles[ch::UPPER_LIP_SHRUG]);
        let depl_l = sanitize_01(muscles[ch::DEPRESSOR_LABII_L]);
        let depl_r = sanitize_01(muscles[ch::DEPRESSOR_LABII_R]);
        let funnel_l = sanitize_01(muscles[ch::FUNNEL_L]);
        let funnel_r = sanitize_01(muscles[ch::FUNNEL_R]);
        let lp_l = sanitize_01(muscles[ch::LIP_PRESS_L]);
        let lp_r = sanitize_01(muscles[ch::LIP_PRESS_R]);
        let ltog_l = sanitize_01(muscles[ch::LIPS_TOGETHER_L]);
        let ltog_r = sanitize_01(muscles[ch::LIPS_TOGETHER_R]);
        let upper_lip_lift = (0.5 * (lev_l + lev_r) + shrug).clamp(0.0, 1.0);
        let lower_lip_depress = 0.5 * (depl_l + depl_r);
        let funneler_part = 0.5 * (funnel_l + funnel_r);
        let lip_seal = (0.5 * (lp_l + lp_r)).max(0.5 * (ltog_l + ltog_r));
        let mentalis = sanitize_01(muscles[ch::MENTALIS]);
        let mouth_open = (jaw_open
            + 0.35 * (upper_lip_lift + lower_lip_depress)
            + 0.25 * funneler_part
            - (0.45 * lip_seal + 0.38 * mentalis) * (1.0 - jaw_open))
            .clamp(0.0, 1.0);
        if mouth_open > 0.04 {
            let recess_z = -0.025 * self.landmarks.scale * smoothstep(0.04, 0.22, mouth_open);
            for &(vi, sw) in &self.mouth_slit_verts {
                out.positions[vi as usize].z += recess_z * sw;
            }
        }

        // 3. Recompute exact smooth normals on the movable face vertices only.
        // Gather into compact SIMD-aligned `Vec3A` L2-local buffers so
        // `interior_local_tris` (`[u16; 3]`, 6 B/tri) runs branch-free with NEON.
        if !self.interior_local_tris.is_empty() {
            let lpos = &mut out.local_pos[..dv];
            let lnorm = &mut out.local_norm[..dv];
            for (li, &vi) in self.dirty_verts.iter().enumerate() {
                lpos[li] = Vec3A::from(out.positions[vi as usize]);
            }
            lnorm.fill(Vec3A::ZERO);
            for &[a, b, c] in &self.interior_local_tris {
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                let pa = lpos[ia];
                let fn_ = (lpos[ib] - pa).cross(lpos[ic] - pa);
                lnorm[ia] += fn_;
                lnorm[ib] += fn_;
                lnorm[ic] += fn_;
            }
            for (li, &vi) in self.dirty_verts.iter().enumerate() {
                out.normals[vi as usize] = Vec3::from(lnorm[li]);
            }
        } else {
            for &vi in &self.dirty_verts {
                out.normals[vi as usize] = Vec3::ZERO;
            }
        }
        for &([a, b, c], flags) in &self.border_dirty_tris {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let pa = out.positions[ia];
            let fn_ = (out.positions[ib] - pa).cross(out.positions[ic] - pa);
            if (flags & 1) != 0 {
                out.normals[ia] += fn_;
            }
            if (flags & 2) != 0 {
                out.normals[ib] += fn_;
            }
            if (flags & 4) != 0 {
                out.normals[ic] += fn_;
            }
        }
        for &vi in &self.dirty_verts {
            let n = &mut out.normals[vi as usize];
            *n = n.try_normalize().unwrap_or(Vec3::Y);
        }

        // 4. Compute sparse dynamic wrinkle strain (0..=1).
        let ooc_l = sanitize_01(muscles[ch::ORBICULARIS_OCULI_L]);
        let ooc_r = sanitize_01(muscles[ch::ORBICULARIS_OCULI_R]);
        let zyg_l = sanitize_01(muscles[ch::ZYGOMATICUS_MAJOR_L]);
        let zyg_r = sanitize_01(muscles[ch::ZYGOMATICUS_MAJOR_R]);
        let zmn_l = sanitize_01(muscles[ch::ZYGOMATICUS_MINOR_L]);
        let zmn_r = sanitize_01(muscles[ch::ZYGOMATICUS_MINOR_R]);
        let chk_l = sanitize_01(muscles[ch::CHEEK_RAISER_L]);
        let chk_r = sanitize_01(muscles[ch::CHEEK_RAISER_R]);
        let lev_l = sanitize_01(muscles[ch::LEVATOR_LABII_L]);
        let lev_r = sanitize_01(muscles[ch::LEVATOR_LABII_R]);
        let llan_l = sanitize_01(muscles[ch::LEVATOR_LABII_ALAEQUE_NASI_L]);
        let llan_r = sanitize_01(muscles[ch::LEVATOR_LABII_ALAEQUE_NASI_R]);
        let corr_l = sanitize_01(muscles[ch::CORRUGATOR_L]);
        let corr_r = sanitize_01(muscles[ch::CORRUGATOR_R]);
        let np_l = sanitize_01(muscles[ch::NOSTRIL_PRESS_L]);
        let np_r = sanitize_01(muscles[ch::NOSTRIL_PRESS_R]);
        let fr_in = 0.5
            * (sanitize_01(muscles[ch::FRONTALIS_INNER_L])
                + sanitize_01(muscles[ch::FRONTALIS_INNER_R]));
        let fr_out = 0.5
            * (sanitize_01(muscles[ch::FRONTALIS_OUTER_L])
                + sanitize_01(muscles[ch::FRONTALIS_OUTER_R]));

        let crows_drive_l = (ooc_l + 0.55 * zyg_l + 0.45 * chk_l).clamp(0.0, 1.0);
        let crows_drive_r = (ooc_r + 0.55 * zyg_r + 0.45 * chk_r).clamp(0.0, 1.0);
        let naso_drive_l = (zyg_l + 0.7 * zmn_l + 0.6 * lev_l + 0.5 * llan_l).clamp(0.0, 1.0);
        let naso_drive_r = (zyg_r + 0.7 * zmn_r + 0.6 * lev_r + 0.5 * llan_r).clamp(0.0, 1.0);
        let glab_drive =
            (0.5 * (corr_l + corr_r) + 0.5 * corr_l.max(corr_r) + 0.25 * 0.5 * (np_l + np_r))
                .clamp(0.0, 1.0);
        let fh_drive = (0.7 * fr_in + 0.7 * fr_out).clamp(0.0, 1.0);

        if crows_drive_l > 1e-4 || crows_drive_r > 1e-4 {
            for &(vi, w) in &self.wrinkle_zones[0] {
                let d = if out.positions[vi as usize].x >= 0.0 {
                    crows_drive_l
                } else {
                    crows_drive_r
                };
                let s = &mut out.wrinkle_strain[vi as usize];
                *s = (*s).max((d * w).clamp(0.0, 1.0));
            }
        }
        if naso_drive_l > 1e-4 || naso_drive_r > 1e-4 {
            for &(vi, w) in &self.wrinkle_zones[1] {
                let d = if out.positions[vi as usize].x >= 0.0 {
                    naso_drive_l
                } else {
                    naso_drive_r
                };
                let s = &mut out.wrinkle_strain[vi as usize];
                *s = (*s).max((d * w).clamp(0.0, 1.0));
            }
        }
        if glab_drive > 1e-4 {
            for &(vi, w) in &self.wrinkle_zones[2] {
                let s = &mut out.wrinkle_strain[vi as usize];
                *s = (*s).max((glab_drive * w).clamp(0.0, 1.0));
            }
        }
        if fh_drive > 1e-4 {
            for &(vi, w) in &self.wrinkle_zones[3] {
                let s = &mut out.wrinkle_strain[vi as usize];
                *s = (*s).max((fh_drive * w).clamp(0.0, 1.0));
            }
        }

        // 5. Pose procedural watertight eyeballs & wet tear meniscus into existing buffers.
        self.eyes.pose_into(
            muscles[ch::LOOK_SIDE_L],
            muscles[ch::LOOK_UP_L],
            muscles[ch::LOOK_SIDE_R],
            muscles[ch::LOOK_UP_R],
            iris_rgb,
            &mut out.eye_iris_rgb,
            &mut out.eye_positions,
            &mut out.eye_normals,
            &mut out.eye_colors,
        );
        self.eyes.pose_tear_meniscus_into(
            muscles[ch::LOOK_SIDE_L],
            muscles[ch::LOOK_UP_L],
            muscles[ch::LOOK_SIDE_R],
            muscles[ch::LOOK_UP_R],
            &mut out.tear_meniscus_positions,
            &mut out.tear_meniscus_normals,
        );
    }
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
fn gauss(d: f32, sigma: f32) -> f32 {
    let s2 = (2.0 * sigma * sigma).max(1e-10);
    (-(d * d) / s2).exp()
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
