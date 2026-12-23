// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Posing a generated body: forward kinematics, the reference pose suite and
//! muscle activation that follows the pose.
//!
//! Every joint rotation is written in the **rest (T-pose) world axes**
//! (+X = character left, +Y = up, +Z = front) and pivots on the bone's rest
//! head. A bone's skinning matrix is its parent's skinning matrix times its
//! own local pivot rotation, so children follow their parents. The result
//! (`world-from-bind`, 3x4 rows) is exactly what the anatomy solver's
//! `BoneAffine` expects and what [`lbs_skin`] uses for plain skinning.
//!
//! The pose suite is the one in `docs/genny/visual-ground-truth-protocol.md`
//! (T-pose, biceps curl ramp and hold, squat hold, 16-frame in-place run) so
//! that Genny and any reference capture are driven by the same joint numbers.
//! [`PoseSpec::to_json`] writes those numbers out for other tools.
//!
//! These are kinematic poses for a character tool, not a biomechanical
//! motion model.

use crate::AnatomyAsset;
use crate::soa::{NO_PARENT, fixed_name_str};
use crate::TISSUE_GROUP_NAMES;

/// Row-major 3x4 affine: `[m00 m01 m02 tx; m10 m11 m12 ty; m20 m21 m22 tz]`.
pub type Affine = [[f32; 4]; 3];

/// Identity affine.
pub const AFFINE_IDENTITY: Affine = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// One joint rotation, in rest world axes, about the named bone's rest head.
#[derive(Clone, Debug, PartialEq)]
pub struct JointRotation {
    pub bone: String,
    /// Unit axis in rest world space.
    pub axis: [f32; 3],
    /// Right-handed angle about `axis`, degrees.
    pub degrees: f32,
}

/// A whole-body pose: root translation plus joint rotations.
///
/// Several rotations on one bone apply in list order (later ones outermost).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoseSpec {
    /// Translation applied to the root, metres.
    pub root_translation: [f32; 3],
    pub joints: Vec<JointRotation>,
}

impl PoseSpec {
    /// The rest T-pose.
    pub fn rest() -> Self {
        Self::default()
    }

    /// Add a rotation; mirrored poses use [`PoseSpec::rotate_sym`].
    pub fn rotate(&mut self, bone: &str, axis: [f32; 3], degrees: f32) -> &mut Self {
        if degrees != 0.0 {
            self.joints.push(JointRotation { bone: bone.to_string(), axis, degrees });
        }
        self
    }

    /// Rotate `<stem>.L` by `degrees` about `axis` and `<stem>.R` by the
    /// mirror image (axis reflected through the X = 0 plane, which flips the
    /// sign of a rotation about Y or Z and keeps a rotation about X).
    pub fn rotate_sym(&mut self, stem: &str, axis: [f32; 3], degrees: f32) -> &mut Self {
        self.rotate_side(stem, Side::Left, axis, degrees);
        self.rotate_side(stem, Side::Right, axis, degrees);
        self
    }

    /// Rotate one side of a bilateral bone, given the motion as described
    /// for the **left** side; the right side gets the mirror image.
    pub fn rotate_side(&mut self, stem: &str, side: Side, axis: [f32; 3], degrees: f32) -> &mut Self {
        let (name, axis, deg) = match side {
            Side::Left => (format!("{stem}.L"), axis, degrees),
            // Mirror through X = 0: an axial vector maps (x, y, z) -> (x, -y, -z).
            Side::Right => (format!("{stem}.R"), [axis[0], -axis[1], -axis[2]], degrees),
        };
        self.rotate(&name, axis, deg)
    }

    /// The same pose with every angle and the root translation scaled by
    /// `s` (0 = rest, 1 = this pose): a simple blend in from the T-pose.
    pub fn scaled(&self, s: f32) -> Self {
        Self {
            root_translation: self.root_translation.map(|v| v * s),
            joints: self
                .joints
                .iter()
                .map(|j| JointRotation { degrees: j.degrees * s, ..j.clone() })
                .collect(),
        }
    }

    /// Stable JSON for other tools (e.g. a Houdini reference script). Angles
    /// are degrees, axes are rest world axes (+X left, +Y up, +Z front).
    pub fn to_json(&self) -> String {
        let mut s = String::from("{\"axes\":\"rest-world +X left +Y up +Z front, degrees, pivot = bone rest head\",");
        s.push_str(&format!(
            "\"root_translation_m\":[{:.6},{:.6},{:.6}],\"joints\":[",
            self.root_translation[0], self.root_translation[1], self.root_translation[2]
        ));
        for (i, j) in self.joints.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"bone\":\"{}\",\"axis\":[{:.6},{:.6},{:.6}],\"degrees\":{:.4}}}",
                j.bone, j.axis[0], j.axis[1], j.axis[2], j.degrees
            ));
        }
        s.push_str("]}");
        s
    }
}

/// Character side of a bilateral bone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// The reference pose suite (24 fps source frames).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProtocolPose {
    /// Rest T-pose.
    TPose,
    /// Biceps curl: frames 0..=24 ramp (arms lower to the sides, then both
    /// elbows flex to 90 deg), held through frame 36.
    BicepCurl { frame: f32 },
    /// Squat: frames 0..=24 descend to 90 deg hip and knee flexion, arms
    /// forward at shoulder height; held through frame 36.
    Squat { frame: f32 },
    /// In-place run, 16-frame loop; phase 0 = left foot contact.
    Run { phase: f32 },
}

impl ProtocolPose {
    /// Name used in file paths (`tpose`, `bicep_curl`, `squat`, `run_cycle`).
    pub fn suite_name(self) -> &'static str {
        match self {
            ProtocolPose::TPose => "tpose",
            ProtocolPose::BicepCurl { .. } => "bicep_curl",
            ProtocolPose::Squat { .. } => "squat",
            ProtocolPose::Run { .. } => "run_cycle",
        }
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// Arms from horizontal down to the sides (left arm: about +Z, negative).
const ARMS_DOWN_DEG: f32 = 78.0;

/// Joint numbers for a protocol pose. `asset` supplies segment lengths for
/// the squat's pelvis drop and the run's bounce.
pub fn protocol_pose(asset: &AnatomyAsset, pose: ProtocolPose) -> PoseSpec {
    let mut p = PoseSpec::rest();
    match pose {
        ProtocolPose::TPose => {}
        ProtocolPose::BicepCurl { frame } => {
            // 0..12 lower the arms, 12..24 flex the elbows; hold after 24.
            let lower = smooth(frame / 12.0);
            let flex = smooth((frame - 12.0) / 12.0);
            p.rotate_sym("humerus", Z, -ARMS_DOWN_DEG * lower);
            // In rest axes the forearm lies along +X (left); flexion swings it
            // to +Z (front): rotation about -Y.
            for b in ["ulna", "radius"] {
                p.rotate_sym(b, Y, -90.0 * flex);
            }
        }
        ProtocolPose::Squat { frame } => {
            let t = smooth(frame / 24.0);
            let thigh = segment_length(asset, "femur.L").unwrap_or(0.41);
            p.root_translation = [0.0, -thigh * t, 0.0];
            // Hip flexion: thigh from -Y to +Z (about -X); knee flexion back
            // (about +X); feet stay flat because the two cancel.
            p.rotate_sym("femur", X, -90.0 * t);
            p.rotate_sym("tibia", X, 90.0 * t);
            // Arms forward at shoulder height: +X -> +Z, about -Y.
            p.rotate_sym("humerus", Y, -90.0 * t);
        }
        ProtocolPose::Run { phase } => {
            let w = std::f32::consts::TAU * (phase.rem_euclid(16.0) / 16.0);
            // Bounce: lowest at mid-stance (phases 2 and 10), highest in flight.
            let thigh = segment_length(asset, "femur.L").unwrap_or(0.41);
            let bounce = 0.035 * (thigh / 0.41) * (-(2.0 * w - std::f32::consts::FRAC_PI_2).cos());
            p.root_translation = [0.0, bounce - 0.03, 0.0];
            p.rotate("lumbar_1", X, 8.0); // slight forward lean (about +X tips head forward)
            for (side, off) in [(Side::Left, 0.0f32), (Side::Right, std::f32::consts::PI)] {
                let a = w + off;
                // Hip: +28 flexed at contact, -22 at push-off.
                let hip = 3.0 + 25.0 * (a + 0.0).cos() + 8.0 * (2.0 * a).sin().max(0.0) * 0.0;
                // Knee: small in stance, deep fold in swing (peaks ~ phase 7).
                let swing = (0.5 - 0.5 * (a - 2.6).cos()).powf(2.0);
                let knee = 18.0 + 85.0 * swing;
                let ankle = 10.0 * (a + 1.2).sin();
                p.rotate_side("femur", side, X, -hip);
                p.rotate_side("tibia", side, X, knee);
                p.rotate_side("talus", side, X, -ankle);
                // Arms swing opposite the same-side leg, elbows ~90 deg.
                p.rotate_side("humerus", side, Z, -ARMS_DOWN_DEG);
                p.rotate_side("humerus", side, X, 30.0 * a.cos());
                for b in ["ulna", "radius"] {
                    p.rotate_side(b, side, Y, -90.0);
                }
            }
        }
    }
    p
}

/// Muscle activation per tissue group (`TISSUE_GROUP_NAMES` order) that
/// follows a protocol pose: working muscles fire, others stay relaxed.
pub fn protocol_activation(pose: ProtocolPose) -> [f32; 17] {
    let mut a = [0.0f32; 17];
    let mut set = |name: &str, v: f32| {
        if let Some(i) = TISSUE_GROUP_NAMES.iter().position(|n| *n == name) {
            a[i] = a[i].max(v.clamp(0.0, 1.0));
        }
    };
    match pose {
        ProtocolPose::TPose => {}
        ProtocolPose::BicepCurl { frame } => {
            let flex = smooth((frame - 12.0) / 12.0);
            for s in ["L", "R"] {
                set(&format!("upper_arm.{s}"), flex);
                set(&format!("forearm.{s}"), 0.35 * flex);
            }
        }
        ProtocolPose::Squat { frame } => {
            let t = smooth(frame / 24.0);
            for s in ["L", "R"] {
                set(&format!("thigh.{s}"), 0.85 * t);
                set(&format!("shin.{s}"), 0.45 * t);
                set(&format!("upper_arm.{s}"), 0.25 * t);
            }
            set("pelvis", 0.6 * t);
            set("abdomen", 0.35 * t);
            set("thorax", 0.2 * t);
        }
        ProtocolPose::Run { phase } => {
            let w = std::f32::consts::TAU * (phase.rem_euclid(16.0) / 16.0);
            for (s, off) in [("L", 0.0f32), ("R", std::f32::consts::PI)] {
                // Stance (contact .. push-off) is the first ~40 % of each half.
                let stance = (0.5 + 0.5 * (w + off - 0.8).cos()).powf(3.0);
                set(&format!("thigh.{s}"), 0.25 + 0.65 * stance);
                set(&format!("shin.{s}"), 0.2 + 0.75 * stance);
                set(&format!("upper_arm.{s}"), 0.3);
                set(&format!("forearm.{s}"), 0.2);
            }
            set("pelvis", 0.45);
            set("abdomen", 0.35);
        }
    }
    a
}

/// Rest length of a bone (head to tail), metres.
pub fn segment_length(asset: &AnatomyAsset, bone: &str) -> Option<f32> {
    let i = bone_index(asset, bone)?;
    Some(asset.bones()[i].length_m)
}

/// Index of a bone by name.
pub fn bone_index(asset: &AnatomyAsset, name: &str) -> Option<usize> {
    asset.bone_names().iter().position(|n| fixed_name_str(n) == Some(name))
}

fn rotation(axis: [f32; 3], degrees: f32) -> [[f32; 3]; 3] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = if l > 0.0 { (axis[0] / l, axis[1] / l, axis[2] / l) } else { (1.0, 0.0, 0.0) };
    let (s, c) = degrees.to_radians().sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// `a * b` for affines.
pub fn affine_mul(a: &Affine, b: &Affine) -> Affine {
    let mut r = [[0.0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            let mut v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            if j == 3 {
                v += a[i][3];
            }
            r[i][j] = v;
        }
    }
    r
}

/// Apply an affine to a point.
pub fn affine_point(m: &Affine, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Error for a pose that names a bone the asset does not have.
#[derive(Clone, Debug, PartialEq)]
pub struct UnknownBone(pub String);

impl core::fmt::Display for UnknownBone {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "pose names unknown bone `{}`", self.0)
    }
}

/// World-from-bind skinning affine for every bone (asset bone order).
pub fn skinning_matrices(asset: &AnatomyAsset, pose: &PoseSpec) -> Result<Vec<Affine>, UnknownBone> {
    let bones = asset.bones();
    let n = bones.len();
    // Local pivot rotation per bone.
    let mut local = vec![AFFINE_IDENTITY; n];
    for j in &pose.joints {
        let i = bone_index(asset, &j.bone).ok_or_else(|| UnknownBone(j.bone.clone()))?;
        let r = rotation(j.axis, j.degrees);
        let h = [bones[i].head[0], bones[i].head[1], bones[i].head[2]];
        // T(h) R T(-h)
        let mut m: Affine = [[0.0; 4]; 3];
        for row in 0..3 {
            for col in 0..3 {
                m[row][col] = r[row][col];
            }
            m[row][3] = h[row] - (r[row][0] * h[0] + r[row][1] * h[1] + r[row][2] * h[2]);
        }
        local[i] = affine_mul(&m, &local[i]);
    }
    let mut out = vec![AFFINE_IDENTITY; n];
    let mut done = vec![false; n];
    // Parents may in principle come after children; resolve by walking up.
    fn resolve(i: usize, bones: &[crate::soa::Bone], local: &[Affine], out: &mut [Affine], done: &mut [bool], root: &Affine) {
        if done[i] {
            return;
        }
        let parent = bones[i].parent;
        let pm = if parent == NO_PARENT || parent as usize >= bones.len() {
            *root
        } else {
            resolve(parent as usize, bones, local, out, done, root);
            out[parent as usize]
        };
        out[i] = affine_mul(&pm, &local[i]);
        done[i] = true;
    }
    let t = pose.root_translation;
    let root: Affine = [[1.0, 0.0, 0.0, t[0]], [0.0, 1.0, 0.0, t[1]], [0.0, 0.0, 1.0, t[2]]];
    for i in 0..n {
        resolve(i, bones, &local, &mut out, &mut done, &root);
    }
    Ok(out)
}

/// Plain linear-blend skinning of the skin hull (no tissue solve): the
/// kinematic baseline every solved result is compared with.
pub fn lbs_skin(asset: &AnatomyAsset, mats: &[Affine]) -> Vec<[f32; 3]> {
    asset
        .rest_positions()
        .iter()
        .zip(asset.skin_bindings())
        .map(|(p, b)| {
            let p3 = [p[0], p[1], p[2]];
            let mut acc = [0.0f32; 3];
            for k in 0..4 {
                let w = b.weights[k];
                if w == 0.0 {
                    continue;
                }
                let q = affine_point(&mats[b.bones[k] as usize], p3);
                for c in 0..3 {
                    acc[c] += w * q[c];
                }
            }
            acc
        })
        .collect()
}

/// Skin positions carried by tet-mesh positions through the skin bindings'
/// barycentric embedding (the solved-tissue skin before smoothing).
pub fn embed_skin(asset: &AnatomyAsset, tet_positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let tets = asset.tetrahedra();
    asset
        .skin_bindings()
        .iter()
        .map(|b| {
            let t = tets[b.tet as usize];
            let mut acc = [0.0f32; 3];
            for k in 0..4 {
                let q = tet_positions[t[k] as usize];
                for c in 0..3 {
                    acc[c] += b.bary[k] * q[c];
                }
            }
            acc
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnatomyDna, generate_anatomy};

    fn asset() -> AnatomyAsset {
        generate_anatomy(&AnatomyDna::default()).unwrap()
    }

    #[test]
    fn rest_pose_is_identity() {
        let a = asset();
        let m = skinning_matrices(&a, &PoseSpec::rest()).unwrap();
        assert!(m.iter().all(|x| *x == AFFINE_IDENTITY));
        let s = lbs_skin(&a, &m);
        for (p, q) in a.rest_positions().iter().zip(&s) {
            for c in 0..3 {
                assert!((p[c] - q[c]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn curl_hold_points_forearms_forward_and_down_arms() {
        let a = asset();
        let p = protocol_pose(&a, ProtocolPose::BicepCurl { frame: 36.0 });
        let m = skinning_matrices(&a, &p).unwrap();
        for side in ["L", "R"] {
            let ui = bone_index(&a, &format!("ulna.{side}")).unwrap();
            let hi = bone_index(&a, &format!("humerus.{side}")).unwrap();
            let b = a.bones()[ui];
            let head = affine_point(&m[ui], [b.head[0], b.head[1], b.head[2]]);
            let tail = affine_point(&m[ui], [b.tail[0], b.tail[1], b.tail[2]]);
            let d = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!(d[2] / l > 0.95, "{side} forearm points forward: {d:?}");
            let hb = a.bones()[hi];
            let ht = affine_point(&m[hi], [hb.tail[0], hb.tail[1], hb.tail[2]]);
            assert!(ht[1] < hb.head[1] - 0.2, "{side} elbow below shoulder");
            // Elbow joint stays connected: ulna head follows humerus.
            let eh = affine_point(&m[hi], [b.head[0], b.head[1], b.head[2]]);
            for c in 0..3 {
                assert!((eh[c] - head[c]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn squat_keeps_feet_on_the_floor_and_thighs_level() {
        let a = asset();
        let p = protocol_pose(&a, ProtocolPose::Squat { frame: 36.0 });
        let m = skinning_matrices(&a, &p).unwrap();
        for side in ["L", "R"] {
            let ti = bone_index(&a, &format!("talus.{side}")).unwrap();
            let t = a.bones()[ti];
            let q = affine_point(&m[ti], [t.head[0], t.head[1], t.head[2]]);
            assert!((q[1] - t.head[1]).abs() < 0.03, "{side} ankle height {} vs {}", q[1], t.head[1]);
            let fi = bone_index(&a, &format!("femur.{side}")).unwrap();
            let f = a.bones()[fi];
            let h = affine_point(&m[fi], [f.head[0], f.head[1], f.head[2]]);
            let k = affine_point(&m[fi], [f.tail[0], f.tail[1], f.tail[2]]);
            assert!((h[1] - k[1]).abs() < 0.03, "{side} thigh level");
            assert!(k[2] > h[2] + 0.3, "{side} knee forward");
        }
    }

    #[test]
    fn run_cycle_loops_and_stays_finite() {
        let a = asset();
        let m0 = skinning_matrices(&a, &protocol_pose(&a, ProtocolPose::Run { phase: 0.0 })).unwrap();
        let m16 = skinning_matrices(&a, &protocol_pose(&a, ProtocolPose::Run { phase: 16.0 })).unwrap();
        for (x, y) in m0.iter().zip(&m16) {
            for r in 0..3 {
                for c in 0..4 {
                    assert!(x[r][c].is_finite());
                    assert!((x[r][c] - y[r][c]).abs() < 1e-4);
                }
            }
        }
        let act = protocol_activation(ProtocolPose::Run { phase: 0.0 });
        assert!(act.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn pose_json_names_every_joint() {
        let a = asset();
        let p = protocol_pose(&a, ProtocolPose::Squat { frame: 24.0 });
        let j = p.to_json();
        assert!(j.contains("\"femur.L\"") && j.contains("\"femur.R\"") && j.contains("root_translation_m"));
    }
}
