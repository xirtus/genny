// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Small biomechanically motivated kinematic helpers that operate on a
//! generated [`AnatomyAsset`]:
//!
//! * **Scapulothoracic sliding** — the shoulder blade glides over the thorax
//!   (elevation/depression, protraction/retraction) and rotates upward around
//!   its glenoid pivot. The returned 4x4 delta pre-multiplies the `scapula`
//!   bone's rest matrix (children follow by normal forward kinematics).
//! * **Shoulder rhythm** — a 2:1 glenohumeral : scapulothoracic abduction
//!   split with a 1/6 clavicular elevation contribution (the classic
//!   "scapulohumeral rhythm" approximation; 120° GH + 60° ST at 180°).
//! * **Forearm pronation / supination** — the radius (and the hand, which is
//!   parented to the radius) rotates around the ulna's long axis through the
//!   proximal and distal radioulnar joints. `angle = 0` is the rest, palms-down
//!   T-pose; positive angles rotate toward supination (palms up at +π).
//!
//! These are *kinematic proxy helpers*, not a validated biomechanical solver.
//! They never mutate the asset.

use crate::AnatomyAsset;
use crate::math::*;
use crate::soa::{SIDE_LEFT, SIDE_RIGHT, fixed_name_str};

/// Result of [`shoulder_rhythm`] for a requested arm abduction angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShoulderRhythm {
    pub total_abduction_deg: f32,
    pub glenohumeral_abduction_deg: f32,
    pub scapulothoracic_upward_rotation_deg: f32,
    pub clavicular_elevation_deg: f32,
    /// Suggested anterior glide of the scapula (millimetres), heuristic.
    pub scapular_protraction_mm: f32,
}

/// 2:1 glenohumeral : scapulothoracic rhythm, with clavicle elevation θ/6.
/// Input is clamped to 0..=180 degrees (beyond that this linear model is not
/// meaningful).
pub fn shoulder_rhythm(abduction_deg: f32) -> ShoulderRhythm {
    let a = abduction_deg.clamp(0.0, 180.0);
    let st = a / 3.0;
    ShoulderRhythm {
        total_abduction_deg: a,
        glenohumeral_abduction_deg: a - st,
        scapulothoracic_upward_rotation_deg: st,
        clavicular_elevation_deg: a / 6.0,
        scapular_protraction_mm: 0.10 * st,
    }
}

/// Desired scapula sliding / rotation, all in degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScapulaMotion {
    /// Upward sliding of the whole shoulder blade on the rib cage.
    pub elevation_deg: f32,
    /// Anterior gliding around the convex thorax (protraction).
    pub protraction_deg: f32,
    /// Upward rotation about the glenoid pivot (AC/ST joint contribution).
    pub upward_rotation_deg: f32,
}

fn bone_index(asset: &AnatomyAsset, name: &str) -> Option<usize> {
    asset
        .bone_names()
        .iter()
        .position(|n| fixed_name_str(n) == Some(name))
}

fn bone_head(asset: &AnatomyAsset, name: &str) -> Option<V3> {
    let i = bone_index(asset, name)?;
    let b = asset.bones()[i];
    Some([b.head[0], b.head[1], b.head[2]])
}
fn bone_tail(asset: &AnatomyAsset, name: &str) -> Option<V3> {
    let i = bone_index(asset, name)?;
    let b = asset.bones()[i];
    Some([b.tail[0], b.tail[1], b.tail[2]])
}

fn side_suffix(side: u32) -> Option<&'static str> {
    match side {
        SIDE_LEFT => Some("L"),
        SIDE_RIGHT => Some("R"),
        _ => None,
    }
}

/// Rigid delta (row-major 4x4) for a scapula sliding motion. Pre-multiply the
/// scapula bone's rest matrix with it; all children (humerus, radius, hand…)
/// inherit the motion under FK. Returns `None` for an invalid side or an asset
/// without the expected bone.
pub fn scapula_pose(asset: &AnatomyAsset, side: u32, motion: ScapulaMotion) -> Option<[f32; 16]> {
    let sfx = side_suffix(side)?;
    let s = if side == SIDE_LEFT { 1.0f32 } else { -1.0f32 };
    let glenoid = bone_head(asset, &format!("scapula.{sfx}"))?;
    let inferior_angle = bone_tail(asset, &format!("scapula.{sfx}"))?;
    // Rotation axis sits mid-scapula (near the root of the scapular spine), so
    // upward rotation lifts the glenoid head, as in the shoulder rhythm.
    let pivot = mul(add(glenoid, inferior_angle), 0.5);
    let h = asset.dna()[0].stature_m;

    let elev = motion.elevation_deg.to_radians();
    let prot = motion.protraction_deg.to_radians();
    let up = motion.upward_rotation_deg.to_radians();
    let _ = elev;

    // Sliding (translation) on the thorax surface: up, forward and slightly
    // medial for protraction. Kept small: ~mm per degree.
    let slide = [
        -s * 0.00030 * h * motion.protraction_deg,
        0.00040 * h * motion.elevation_deg,
        0.00040 * h * motion.protraction_deg,
    ];
    // Upward rotation about anterior-posterior (Z) axis through the glenoid;
    // protraction/retraction about the vertical (Y) axis through the same pivot.
    let rz = mat4_rotation_about(pivot, [0.0, 0.0, 1.0], s * up);
    let ry = mat4_rotation_about(pivot, [0.0, 1.0, 0.0], -s * prot);
    let delta = mat4_mul(&mat4_translation(slide), &mat4_mul(&rz, &ry));
    Some(delta)
}

/// Rigid delta (row-major 4x4) that rotates the radius (and its hand children)
/// around the ulna long axis. `angle_rad = 0` is the rest pose (palms down in
/// our T-pose); positive angles go toward supination, negative to pronation.
/// The pivot axis is the ulna's elbow→wrist axis, so the radial head and the
/// distal radius swing around the fixed ulna.
pub fn forearm_supination_transform(
    asset: &AnatomyAsset,
    side: u32,
    angle_rad: f32,
) -> Option<[f32; 16]> {
    let sfx = side_suffix(side)?;
    let ulna_head = bone_head(asset, &format!("ulna.{sfx}"))?;
    let ulna_tail = bone_tail(asset, &format!("ulna.{sfx}"))?;
    let axis = normalize_or(sub(ulna_tail, ulna_head), [1.0, 0.0, 0.0]);
    Some(mat4_rotation_about(ulna_head, axis, angle_rad))
}

/// Convenience wrapper: pronation angle in radians (negative supination).
pub fn forearm_pronation_transform(
    asset: &AnatomyAsset,
    side: u32,
    angle_rad: f32,
) -> Option<[f32; 16]> {
    forearm_supination_transform(asset, side, -angle_rad)
}

/// Applies a delta to a rest-space point (helper for callers/tests).
pub fn apply_delta(delta: &[f32; 16], point: [f32; 3]) -> [f32; 3] {
    mat4_point(delta, point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_anatomy;

    #[test]
    fn rhythm_splits_abduction_2_to_1() {
        for angle in [0.0f32, 30.0, 90.0, 180.0] {
            let r = shoulder_rhythm(angle);
            assert!((r.glenohumeral_abduction_deg + r.scapulothoracic_upward_rotation_deg - angle).abs() < 1e-4);
            assert!((r.glenohumeral_abduction_deg - 2.0 * r.scapulothoracic_upward_rotation_deg).abs() < 1e-4);
            assert!((r.clavicular_elevation_deg - angle / 6.0).abs() < 1e-4);
        }
        assert_eq!(shoulder_rhythm(-10.0).total_abduction_deg, 0.0);
        assert_eq!(shoulder_rhythm(500.0).total_abduction_deg, 180.0);
    }

    #[test]
    fn scapula_zero_motion_is_identity_and_rotation_lifts_glenoid() {
        let a = generate_anatomy(&crate::AnatomyDna::default()).unwrap();
        let id = scapula_pose(&a, SIDE_LEFT, ScapulaMotion::default()).unwrap();
        for (i, v) in id.iter().enumerate() {
            let e = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!((v - e).abs() < 1e-5);
        }
        let glenoid = bone_head(&a, "scapula.L").unwrap();
        let delta = scapula_pose(&a, SIDE_LEFT, ScapulaMotion { upward_rotation_deg: 40.0, ..Default::default() }).unwrap();
        let moved = mat4_point(&delta, glenoid);
        assert!(moved[1] > glenoid[1], "glenoid portion should move upward");
        let pivot = glenoid;
        assert!(scapula_pose(&a, 7, ScapulaMotion::default()).is_none());
        // sliding translation must change the pivot too
        let slide = scapula_pose(&a, SIDE_LEFT, ScapulaMotion { elevation_deg: 20.0, ..Default::default() }).unwrap();
        let moved_pivot = mat4_point(&slide, pivot);
        assert!(moved_pivot[1] > pivot[1] + 1e-4);
    }

    #[test]
    fn forearm_rotation_preserves_ulna_axis_distance() {
        let a = generate_anatomy(&crate::AnatomyDna::default()).unwrap();
        let radius_tail = bone_tail(&a, "radius.L").unwrap();
        let ulna_h = bone_head(&a, "ulna.L").unwrap();
        let ulna_t = bone_tail(&a, "ulna.L").unwrap();
        let axis = normalize_or(sub(ulna_t, ulna_h), [1.0, 0.0, 0.0]);
        let rel = sub(radius_tail, ulna_h);
        let along = dot(rel, axis);
        let perp = sub(rel, mul(axis, along));
        let delta = forearm_supination_transform(&a, SIDE_LEFT, core::f32::consts::PI).unwrap();
        let moved = mat4_point(&delta, radius_tail);
        let rel2 = sub(moved, ulna_h);
        let perp2 = sub(rel2, mul(axis, dot(rel2, axis)));
        assert!((len(perp) - len(perp2)).abs() < 1e-4);
        // half a turn flips the perpendicular component.
        assert!(len(add(perp, perp2)) < 1e-3);
        let zero = forearm_supination_transform(&a, SIDE_LEFT, 0.0).unwrap();
        for (i, v) in zero.iter().enumerate() {
            let e = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!((v - e).abs() < 1e-5);
        }
        assert!(forearm_supination_transform(&a, 2, 1.0).is_none());
    }
}
