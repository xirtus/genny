// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Putting a real body (a Persona / MHR mesh) on Genny's anatomy.
//!
//! 1. [`RiggedMesh`] holds any skinned body: vertices, triangles, joints with
//!    rest positions and up to 8 joint weights per vertex. `.grig` files come
//!    from `scripts/genny/mhr_to_grig.py` (Meta's MHR, Apache-2.0).
//! 2. [`fit_dna`] picks Genny DNA (stature, leg length, shoulder and pelvis
//!    width, arm length) so the generated skeleton matches the body's joints.
//! 3. [`GennyBody::from_rigged`] maps the body into Genny's rest T-pose space
//!    segment by segment (thigh onto femur, upper arm onto humerus, ...,
//!    which also lifts an A-pose to Genny's T-pose) and converts its skin
//!    weights onto Genny bones. The result is skinned by Genny's skeleton and
//!    receives Genny's tissue correction through the cage embedding.
//!
//! The segment map is written for MHR's joint names ([`mhr_joint_to_genny`]);
//! another rig needs its own table. Guesses are named: the hand and foot keep
//! their own shape (uniform scale), the torso, neck and head are mapped by a
//! uniform stature scale.

use crate::skinning::{Arm, blend};
use crate::pose::{Affine, affine_mul, bone_index};
use crate::{AnatomyAsset, AnatomyDna, AnatomyError, generate_anatomy};

/// One joint of a [`RiggedMesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigJoint {
    pub name: String,
    /// Parent joint index, or -1 for a root.
    pub parent: i32,
    /// Rest world position, metres.
    pub rest: [f32; 3],
}

/// A skinned body mesh in its own rest pose (+Y up, +Z front, +X left).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RiggedMesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub joints: Vec<RigJoint>,
    pub skin_joints: Vec<[u16; 8]>,
    pub skin_weights: Vec<[f32; 8]>,
}

fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32, AnatomyError> {
    let s = b.get(*o..*o + 4).ok_or_else(|| AnatomyError::InvalidBlob("grig truncated".into()))?;
    *o += 4;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}
fn rd_f32(b: &[u8], o: &mut usize) -> Result<f32, AnatomyError> {
    Ok(f32::from_bits(rd_u32(b, o)?))
}

impl RiggedMesh {
    /// Parse a `.grig` file (see `scripts/genny/mhr_to_grig.py`).
    pub fn from_grig_bytes(b: &[u8]) -> Result<Self, AnatomyError> {
        if b.get(..8) != Some(b"GRIG0001") {
            return Err(AnatomyError::InvalidBlob("not a GRIG0001 file".into()));
        }
        let mut o = 8;
        let nv = rd_u32(b, &mut o)? as usize;
        let nt = rd_u32(b, &mut o)? as usize;
        let nj = rd_u32(b, &mut o)? as usize;
        let inf = rd_u32(b, &mut o)? as usize;
        if inf != 8 || nv == 0 || nt == 0 || nj == 0 || nv > 10_000_000 || nt > 20_000_000 || nj > 65_535 {
            return Err(AnatomyError::InvalidBlob("grig header out of range".into()));
        }
        let mut m = RiggedMesh::default();
        for _ in 0..nv {
            m.positions.push([rd_f32(b, &mut o)?, rd_f32(b, &mut o)?, rd_f32(b, &mut o)?]);
        }
        for _ in 0..nt {
            let t = [rd_u32(b, &mut o)?, rd_u32(b, &mut o)?, rd_u32(b, &mut o)?];
            if t.iter().any(|&i| i as usize >= nv) {
                return Err(AnatomyError::InvalidBlob("grig triangle index out of range".into()));
            }
            m.triangles.push(t);
        }
        for _ in 0..nj {
            let parent = rd_u32(b, &mut o)? as i32;
            let rest = [rd_f32(b, &mut o)?, rd_f32(b, &mut o)?, rd_f32(b, &mut o)?];
            let raw = b.get(o..o + 32).ok_or_else(|| AnatomyError::InvalidBlob("grig truncated".into()))?;
            o += 32;
            let end = raw.iter().position(|&c| c == 0).unwrap_or(32);
            let name = String::from_utf8_lossy(&raw[..end]).into_owned();
            m.joints.push(RigJoint { name, parent, rest });
        }
        for _ in 0..nv {
            let mut j = [0u16; 8];
            for v in j.iter_mut() {
                let s = b.get(o..o + 2).ok_or_else(|| AnatomyError::InvalidBlob("grig truncated".into()))?;
                o += 2;
                *v = u16::from_le_bytes([s[0], s[1]]);
                if *v as usize >= nj {
                    return Err(AnatomyError::InvalidBlob("grig joint index out of range".into()));
                }
            }
            m.skin_joints.push(j);
        }
        for _ in 0..nv {
            let mut w = [0f32; 8];
            for v in w.iter_mut() {
                *v = rd_f32(b, &mut o)?;
            }
            m.skin_weights.push(w);
        }
        if m.positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(AnatomyError::InvalidBlob("grig has non-finite positions".into()));
        }
        Ok(m)
    }

    /// Joint index by name.
    pub fn joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    fn joint_pos(&self, name: &str) -> Result<[f32; 3], AnatomyError> {
        self.joint(name)
            .map(|i| self.joints[i].rest)
            .ok_or_else(|| AnatomyError::InvalidBlob(format!("rig has no joint `{name}`")))
    }

    /// Floor-to-top height of the mesh.
    pub fn stature(&self) -> f32 {
        let (lo, hi) = self.positions.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
        hi - lo
    }
}

/// Which body segment an MHR joint belongs to, for the segment map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Segment {
    Torso,
    Clavicle(bool),
    UpperArm(bool),
    Forearm(bool),
    Hand(bool),
    Thigh(bool),
    Shin(bool),
    Foot(bool),
}

/// MHR joint name -> (Genny bone, segment). `None` for unknown names.
pub fn mhr_joint_to_genny(name: &str) -> Option<(String, Segment)> {
    let (left, rest) = if let Some(r) = name.strip_prefix("l_") {
        (Some(true), r)
    } else if let Some(r) = name.strip_prefix("r_") {
        (Some(false), r)
    } else {
        (None, name)
    };
    let sfx = |l: bool| if l { "L" } else { "R" };
    if let Some(l) = left {
        let s = sfx(l);
        let first = rest.split('_').next().unwrap_or("");
        let (bone, seg) = match first {
            "upleg" => ("femur", Segment::Thigh(l)),
            "lowleg" => ("tibia", Segment::Shin(l)),
            "foot" | "talocrural" | "subtalar" | "transversetarsal" => ("talus", Segment::Foot(l)),
            // The toes bend on their own, so a heel can lift off a planted foot.
            "ball" => ("toe_phalanx_proximal_3", Segment::Foot(l)),
            "clavicle" => ("clavicle", Segment::Clavicle(l)),
            "uparm" => ("humerus", Segment::UpperArm(l)),
            "lowarm" => ("radius", Segment::Forearm(l)),
            "wrist" if rest.starts_with("wrist_twist") => ("radius", Segment::Forearm(l)),
            "wrist" => ("carpal_proximal", Segment::Hand(l)),
            "thumb0" | "thumb1" => ("metacarpal_1", Segment::Hand(l)),
            "thumb2" => ("finger_proximal_1", Segment::Hand(l)),
            "thumb3" | "thumb" => ("finger_distal_1", Segment::Hand(l)),
            "index1" => ("finger_proximal_2", Segment::Hand(l)),
            "index2" => ("finger_middle_2", Segment::Hand(l)),
            "index3" | "index" => ("finger_distal_2", Segment::Hand(l)),
            "middle1" => ("finger_proximal_3", Segment::Hand(l)),
            "middle2" => ("finger_middle_3", Segment::Hand(l)),
            "middle3" | "middle" => ("finger_distal_3", Segment::Hand(l)),
            "ring1" => ("finger_proximal_4", Segment::Hand(l)),
            "ring2" => ("finger_middle_4", Segment::Hand(l)),
            "ring3" | "ring" => ("finger_distal_4", Segment::Hand(l)),
            "pinky0" => ("metacarpal_5", Segment::Hand(l)),
            "pinky1" => ("finger_proximal_5", Segment::Hand(l)),
            "pinky2" => ("finger_middle_5", Segment::Hand(l)),
            "pinky3" | "pinky" => ("finger_distal_5", Segment::Hand(l)),
            "eye" => return Some(("skull".into(), Segment::Torso)),
            _ => return None,
        };
        return Some((format!("{bone}.{s}"), seg));
    }
    let bone = match rest {
        "body_world" | "root" => "sacrum",
        "c_spine0" => "lumbar_5",
        "c_spine1" => "lumbar_2",
        "c_spine2" => "thoracic_10",
        "c_spine3" => "thoracic_4",
        n if n.starts_with("c_neck") => "cervical_5",
        n if n.starts_with("c_jaw") || n.starts_with("c_teeth") || n.starts_with("c_tongue") => "mandible",
        n if n.starts_with("c_head") => "skull",
        _ => return None,
    };
    Some((bone.into(), Segment::Torso))
}

/// Similarity-like map of one segment: `A + R (k_axial * axial + k_radial * radial)`.
#[derive(Clone, Copy, Debug)]
struct SegMap {
    a: [f32; 3],
    big_a: [f32; 3],
    axis: [f32; 3],
    rot: [[f32; 3]; 3],
    k_axial: f32,
    k_radial: f32,
}

impl SegMap {
    fn apply(&self, p: [f32; 3]) -> [f32; 3] {
        let d = sub(p, self.a);
        let ax = dot(d, self.axis);
        let along = scale(self.axis, ax);
        let radial = sub(d, along);
        let local = add(scale(along, self.k_axial), scale(radial, self.k_radial));
        add(self.big_a, mat_vec(&self.rot, local))
    }

    /// The inverse as (matrix rows, offset).
    fn inverse(&self) -> ([[f32; 3]; 3], [f32; 3]) {
        // q -> a + (radial/k_radial + axial/k_axial) of R^T (q - A)
        let (r, u) = (&self.rot, self.axis);
        let kr = 1.0 / self.k_radial;
        let ka = 1.0 / self.k_axial - kr;
        let mut m = [[0.0f32; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, o) in row.iter_mut().enumerate() {
                let ut = u[0] * r[j][0] + u[1] * r[j][1] + u[2] * r[j][2];
                *o = kr * r[j][i] + ka * u[i] * ut;
            }
        }
        (m, sub(self.a, mat_vec(&m, self.big_a)))
    }
}

/// Solves `m x = v`; `None` if the matrix is close to singular.
fn solve3(m: &[[f32; 3]; 3], v: [f32; 3]) -> Option<[f32; 3]> {
    let col = |c: usize| [m[0][c], m[1][c], m[2][c]];
    let (a, b, c) = (col(0), col(1), col(2));
    let det = dot(a, cross(b, c));
    (det.abs() > 0.2).then(|| {
        [dot(v, cross(b, c)) / det, dot(a, cross(v, c)) / det, dot(a, cross(b, v)) / det]
    })
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    scale(a, 1.0 / len(a).max(1e-12))
}
fn mat_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// Minimal rotation taking unit `u` onto unit `v`.
fn rotation_between(u: [f32; 3], v: [f32; 3]) -> [[f32; 3]; 3] {
    let c = dot(u, v).clamp(-1.0, 1.0);
    let axis = cross(u, v);
    let s = len(axis);
    if s < 1e-7 {
        return if c > 0.0 { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] } else { [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]] };
    }
    let k = scale(axis, 1.0 / s);
    let t = 1.0 - c;
    let (x, y, z) = (k[0], k[1], k[2]);
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn bone_head_tail(asset: &AnatomyAsset, name: &str) -> Result<([f32; 3], [f32; 3]), AnatomyError> {
    let i = bone_index(asset, name).ok_or_else(|| AnatomyError::InvalidBlob(format!("genny has no bone `{name}`")))?;
    let b = asset.bones()[i];
    Ok(([b.head[0], b.head[1], b.head[2]], [b.tail[0], b.tail[1], b.tail[2]]))
}

/// Body measurements used to fit DNA, taken from MHR joint names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyLandmarks {
    pub stature: f32,
    pub hip_height: f32,
    pub shoulder_half_width: f32,
    pub hip_half_width: f32,
    pub shoulder_to_wrist: f32,
}

/// Landmarks of an MHR-named rig.
pub fn mhr_landmarks(m: &RiggedMesh) -> Result<BodyLandmarks, AnatomyError> {
    let floor = m.positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let hip = m.joint_pos("l_upleg")?;
    let sh = m.joint_pos("l_uparm")?;
    let wr = m.joint_pos("l_wrist")?;
    Ok(BodyLandmarks {
        stature: m.stature(),
        hip_height: hip[1] - floor,
        shoulder_half_width: sh[0].abs(),
        hip_half_width: hip[0].abs(),
        shoulder_to_wrist: len(sub(wr, sh)),
    })
}

/// Landmarks of a generated Genny asset (same definitions).
pub fn genny_landmarks(a: &AnatomyAsset) -> Result<BodyLandmarks, AnatomyError> {
    let floor = a.rest_positions().iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let top = a.rest_positions().iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    let (hip, _) = bone_head_tail(a, "femur.L")?;
    let (sh, _) = bone_head_tail(a, "humerus.L")?;
    let (_, wr) = bone_head_tail(a, "radius.L")?;
    Ok(BodyLandmarks {
        stature: top - floor,
        hip_height: hip[1] - floor,
        shoulder_half_width: sh[0].abs(),
        hip_half_width: hip[0].abs(),
        shoulder_to_wrist: len(sub(wr, sh)),
    })
}

/// Fit Genny DNA to body landmarks (a few proportional-correction rounds,
/// each regenerates the skeleton and measures it). Starts from `base`, so
/// muscle mass, body fat and girth stay as given.
pub fn fit_dna(target: &BodyLandmarks, base: &AnatomyDna) -> Result<AnatomyDna, AnatomyError> {
    let mut dna = *base;
    let clamp = |v: f32, lo: f32, hi: f32| v.clamp(lo, hi);
    for _ in 0..6 {
        let a = generate_anatomy(&dna)?;
        let g = genny_landmarks(&a)?;
        dna.stature_m = clamp(dna.stature_m * target.stature / g.stature, 1.40, 2.15);
        dna.leg_ratio = clamp(dna.leg_ratio * (target.hip_height / target.stature) / (g.hip_height / g.stature), 0.45, 0.57);
        dna.shoulder_width_ratio = clamp(dna.shoulder_width_ratio * target.shoulder_half_width / g.shoulder_half_width, 0.19, 0.29);
        dna.pelvis_width_ratio = clamp(dna.pelvis_width_ratio * target.hip_half_width / g.hip_half_width, 0.14, 0.24);
        dna.arm_span_ratio = clamp(dna.arm_span_ratio * target.shoulder_to_wrist / g.shoulder_to_wrist, 0.88, 1.12);
    }
    Ok(dna)
}

/// A body mapped into Genny's rest space and rigged to Genny bones.
#[derive(Clone, Debug, Default)]
pub struct GennyBody {
    /// Vertices in Genny's rest T-pose space.
    pub rest_positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Up to 4 Genny bones per vertex.
    pub bones: Vec<[u32; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Where this body's own finger joints sit, parents first.
    pub finger_pivots: Vec<FingerPivot>,
    /// How the skin changes as an arm rises, left then right.
    pub arm_raise: [ArmRaise; 2],
}

/// The rest skin gives the scan back with half-lowered arms. Raised arms
/// would shear it into lumps at the shoulder and a bag under the arm, so on
/// the way up it goes over to a skin that is smooth in the T-pose. Hanging
/// arms would shrink the chest and back beside the armpit, because blending
/// from the T-pose adds up over the whole quarter turn; on the way down it
/// goes over to the skin that a blend from the scan's own pose gives.
#[derive(Clone, Debug, Default)]
pub struct ArmRaise {
    /// The upper arm, and the bone of the rib cage it is judged against.
    pub humerus: u32,
    /// The forearm bone that carries the skin.
    pub radius: u32,
    pub chest: u32,
    /// +1 for the left arm (along +X at rest), -1 for the right.
    pub side: f32,
    /// How high the scan held the arm: the sine of its angle to level.
    pub from: f32,
    /// Vertex and move (Genny rest space) with the arm level or higher.
    pub moves: Vec<(u32, [f32; 3])>,
    /// The same with the arm hanging straight down.
    pub lowers: Vec<(u32, [f32; 3])>,
}

impl ArmRaise {
    /// 0 with the arm as low as in the scan or lower, 1 from level upwards.
    pub fn share(&self, mats: &[Affine]) -> f32 {
        let t = ((self.lift(mats) - self.from) / (-self.from).max(1e-3)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// 0 with the arm as high as in the scan or higher, 1 straight down.
    pub fn lowered(&self, mats: &[Affine]) -> f32 {
        let angle = |sine: f32| sine.clamp(-1.0, 1.0).asin();
        let from = angle(self.from);
        ((from - angle(self.lift(mats))) / (from + std::f32::consts::FRAC_PI_2).max(1e-3)).clamp(0.0, 1.0)
    }

    /// The arm's direction against the chest's own up: -1 down, 1 up.
    fn lift(&self, mats: &[Affine]) -> f32 {
        let (Some(arm), Some(chest)) = (mats.get(self.humerus as usize), mats.get(self.chest as usize)) else {
            return self.from;
        };
        (0..3).map(|r| self.side * arm[r][0] * chest[r][1]).sum()
    }
}

/// How much the deltoid, short and full with the arm level, rounds up the top
/// of the shoulder; blending alone leaves a dip there. `d` runs from the head
/// of the humerus, metres. GUESS: 2 cm on an adult.
fn shoulder_cap(d: [f32; 3], scale: f32) -> f32 {
    let along = (d[0].abs() / scale - 0.01) / 0.06;
    let across = d[2] / scale / 0.055;
    let above = (d[1] / scale / 0.04).clamp(0.0, 1.0);
    0.02 * scale * above * (-along * along - across * across).exp()
}

/// A finger bone turning about the scanned hand's joint. Genny's generated
/// hand has other finger lengths, so its own bone heads would shear the skin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FingerPivot {
    pub bone: u32,
    pub parent: u32,
    /// The joint in Genny's rest space.
    pub at: [f32; 3],
}

/// MHR finger joints that carry a Genny bone, parents first.
const FINGER_JOINTS: [&str; 16] = [
    "thumb1", "thumb2", "thumb3", "index1", "index2", "index3", "middle1", "middle2", "middle3", "ring1", "ring2",
    "ring3", "pinky0", "pinky1", "pinky2", "pinky3",
];

impl GennyBody {
    /// Move the finger matrices from
    /// [`skinning_matrices`](crate::pose::skinning_matrices) onto this body's
    /// own finger joints. Call it before skinning a pose that bends fingers.
    pub fn seat_fingers(&self, mats: &mut [Affine]) {
        let raw = mats.to_vec();
        for f in &self.finger_pivots {
            let (parent, bone) = (&raw[f.parent as usize], &raw[f.bone as usize]);
            // The bone's own rotation: parent^T * bone.
            let mut local: Affine = [[0.0; 4]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    local[i][j] = (0..3).map(|k| parent[k][i] * bone[k][j]).sum();
                }
                local[i][3] = f.at[i] - (0..3).map(|j| local[i][j] * f.at[j]).sum::<f32>();
            }
            mats[f.bone as usize] = affine_mul(&mats[f.parent as usize], &local);
        }
    }

    /// Map an MHR-named rigged mesh onto `asset` (which should come from
    /// [`fit_dna`] of the same body).
    pub fn from_rigged(asset: &AnatomyAsset, m: &RiggedMesh) -> Result<Self, AnatomyError> {
        let g_l = genny_landmarks(asset)?;
        let b_l = mhr_landmarks(m)?;
        let k_h = g_l.stature / b_l.stature;
        // Torso: uniform scale about the floor centre, lined up at the hips.
        let hip_b = scale(add(m.joint_pos("l_upleg")?, m.joint_pos("r_upleg")?), 0.5);
        let (hip_gl, _) = bone_head_tail(asset, "femur.L")?;
        let (hip_gr, _) = bone_head_tail(asset, "femur.R")?;
        let hip_g = scale(add(hip_gl, hip_gr), 0.5);
        let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let torso = SegMap { a: hip_b, big_a: hip_g, axis: [0.0, 1.0, 0.0], rot: ident, k_axial: k_h, k_radial: k_h };
        let seg = |from: [f32; 3], to: [f32; 3], g_from: [f32; 3], g_to: [f32; 3]| {
            let u = norm(sub(to, from));
            let v = norm(sub(g_to, g_from));
            SegMap {
                a: from,
                big_a: g_from,
                axis: u,
                rot: rotation_between(u, v),
                k_axial: len(sub(g_to, g_from)) / len(sub(to, from)).max(1e-6),
                k_radial: k_h,
            }
        };
        let mut maps = std::collections::HashMap::new();
        maps.insert(Segment::Torso, torso);
        for (l, p, s) in [(true, "l_", "L"), (false, "r_", "R")] {
            let j = |n: &str| m.joint_pos(&format!("{p}{n}"));
            let gb = |n: &str| bone_head_tail(asset, &format!("{n}.{s}"));
            let (fh, ft) = gb("femur")?;
            let (th, tt) = gb("tibia")?;
            let (ch, _) = gb("clavicle")?;
            let (hh, ht) = gb("humerus")?;
            // Skin turns about the middle of the wrist, so it has to sit
            // around that joint and not around the end of the radius.
            let (wrist, _) = gb("carpal_proximal")?;
            let (knuckle, _) = gb("finger_proximal_3")?;
            let (ah, _) = gb("talus")?;
            maps.insert(Segment::Thigh(l), seg(j("upleg")?, j("lowleg")?, fh, ft));
            maps.insert(Segment::Shin(l), seg(j("lowleg")?, j("foot")?, th, tt));
            maps.insert(Segment::Clavicle(l), seg(j("clavicle")?, j("uparm")?, ch, hh));
            maps.insert(Segment::UpperArm(l), seg(j("uparm")?, j("lowarm")?, hh, ht));
            let fore = seg(j("lowarm")?, j("wrist")?, ht, wrist);
            maps.insert(Segment::Forearm(l), fore);
            // The hand keeps its shape. Scans hold it cocked toward the
            // thumb; here its middle knuckle lies the way Genny's does, so
            // it follows the hand bones in every pose.
            let to = norm(sub(j("middle1").or_else(|_| j("wrist_twist"))?, j("wrist")?));
            let turned = mat_vec(&fore.rot, to);
            let straight = rotation_between(turned, norm(sub(knuckle, wrist)));
            let rot = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| straight[r][k] * fore.rot[k][c]).sum()));
            maps.insert(Segment::Hand(l), SegMap { a: j("wrist")?, big_a: wrist, axis: fore.axis, rot, k_axial: k_h, k_radial: k_h });
            // Guess: the foot keeps its shape and orientation.
            maps.insert(Segment::Foot(l), SegMap { a: j("foot")?, big_a: ah, axis: [0.0, 0.0, 1.0], rot: ident, k_axial: k_h, k_radial: k_h });
        }
        let joint_info: Vec<Option<(u32, SegMap)>> = m
            .joints
            .iter()
            .map(|jt| {
                let (bone, seg) = mhr_joint_to_genny(&jt.name)?;
                let bi = bone_index(asset, &bone)? as u32;
                Some((bi, *maps.get(&seg)?))
            })
            .collect();
        let mut finger_pivots = Vec::new();
        for side in ["l_", "r_"] {
            for name in FINGER_JOINTS {
                let Some(j) = m.joint(&format!("{side}{name}")) else { continue };
                let Some((bone, map)) = joint_info[j] else { continue };
                finger_pivots.push(FingerPivot { bone, parent: asset.bones()[bone as usize].parent, at: map.apply(m.joints[j].rest) });
            }
        }
        let mut out = GennyBody { triangles: m.triangles.clone(), finger_pivots, ..Default::default() };
        for (k, (p, s)) in [("l_", "L"), ("r_", "R")].into_iter().enumerate() {
            let along = norm(sub(m.joint_pos(&format!("{p}lowarm"))?, m.joint_pos(&format!("{p}uparm"))?));
            let bone = |n: &str| bone_index(asset, &format!("{n}.{s}")).unwrap_or(0) as u32;
            out.arm_raise[k] = ArmRaise {
                humerus: bone("humerus"),
                radius: bone("radius"),
                chest: asset.bones()[bone("clavicle") as usize].parent,
                side: if k == 0 { 1.0 } else { -1.0 },
                from: along[1],
                moves: Vec::new(),
                lowers: Vec::new(),
            };
        }
        let heads = [bone_head_tail(asset, "humerus.L")?.0, bone_head_tail(asset, "humerus.R")?.0];
        // The scan stands with its arms half lowered. The rest skin is the one
        // whose blend in that pose gives the scan back, so shoulders and
        // armpits keep their real shape near the poses people stand in
        // (blending into the T-pose instead makes lowered shoulders slump).
        let back: Vec<_> = joint_info.iter().map(|j| j.map(|(_, map)| map.inverse())).collect();
        // An arm along X turned a quarter down, left or right.
        let quarter = |left: bool| {
            let s = if left { 1.0 } else { -1.0 };
            [[0.0, s, 0.0], [-s, 0.0, 0.0], [0.0, 0.0, 1.0]]
        };
        for (vi, p) in m.positions.iter().enumerate() {
            let mut q = [0.0f32; 3];
            let mut blend = [[0.0f32; 3]; 3];
            let mut offset = [0.0f32; 3];
            let mut wsum = 0.0;
            // Both again with the arm turned straight down.
            let (mut hang, mut hang_blend, mut hang_offset) = ([0.0f32; 3], [[0.0f32; 3]; 3], [0.0f32; 3]);
            // Weight held above the elbow, and the arm it belongs to.
            let (mut upper, mut arm) = (0.0f32, [0.0f32; 2]);
            let mut per_bone: Vec<(u32, f32)> = Vec::with_capacity(8);
            for k in 0..8 {
                let w = m.skin_weights[vi][k];
                if w <= 0.0 {
                    continue;
                }
                let ji = m.skin_joints[vi][k] as usize;
                let Some((bi, map)) = joint_info[ji] else { continue };
                if let Some((inv, o)) = &back[ji] {
                    for r in 0..3 {
                        blend[r] = add(blend[r], scale(inv[r], w));
                    }
                    offset = add(offset, scale(*o, w));
                }
                let at = map.apply(*p);
                q = add(q, scale(at, w));
                let (turn, pivot) = match mhr_joint_to_genny(&m.joints[ji].name).map(|x| x.1) {
                    Some(Segment::UpperArm(l) | Segment::Forearm(l) | Segment::Hand(l)) => (quarter(l), heads[usize::from(!l)]),
                    _ => (ident, [0.0; 3]),
                };
                let shift = sub(pivot, mat_vec(&turn, pivot));
                hang = add(hang, scale(add(mat_vec(&turn, at), shift), w));
                for r in 0..3 {
                    hang_blend[r] = add(hang_blend[r], scale(turn[r], w));
                }
                hang_offset = add(hang_offset, scale(shift, w));
                wsum += w;
                match mhr_joint_to_genny(&m.joints[ji].name).map(|x| x.1) {
                    Some(Segment::Forearm(_) | Segment::Hand(_)) => {}
                    Some(Segment::UpperArm(l) | Segment::Clavicle(l)) => {
                        upper += w;
                        arm[usize::from(!l)] += w;
                    }
                    _ => upper += w,
                }
                if let Some(e) = per_bone.iter_mut().find(|e| e.0 == bi) {
                    e.1 += w;
                } else {
                    per_bone.push((bi, w));
                }
            }
            if wsum <= 1e-6 {
                q = torso.apply(*p);
                per_bone = vec![(bone_index(asset, "sacrum").unwrap_or(0) as u32, 1.0)];
            } else {
                q = scale(q, 1.0 / wsum);
                let target = sub(scale(*p, wsum), offset);
                // Scales are near 1 / k_h; bring the matrix near 1 to judge it.
                let near = blend.map(|r| scale(r, k_h / wsum));
                if let Some(x) = solve3(&near, scale(target, k_h / wsum)) {
                    let side = usize::from(arm[1] > arm[0]);
                    let mut to = scale(sub(q, x), upper / wsum);
                    to[1] += shoulder_cap(sub(q, heads[side]), k_h);
                    if arm[side] > 0.0 && dot(to, to) > 1e-10 {
                        out.arm_raise[side].moves.push((vi as u32, to));
                    }
                    if arm[side] > 0.0
                        && let Some(low) = solve3(&hang_blend, sub(hang, hang_offset))
                    {
                        let to = sub(low, x);
                        if dot(to, to) > 1e-10 {
                            out.arm_raise[side].lowers.push((vi as u32, to));
                        }
                    }
                    q = x;
                }
            }
            per_bone.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            per_bone.truncate(4);
            let s: f32 = per_bone.iter().map(|e| e.1).sum();
            let mut bones = [0u32; 4];
            let mut weights = [0f32; 4];
            for (k, (b, w)) in per_bone.into_iter().enumerate() {
                bones[k] = b;
                weights[k] = w / s;
            }
            out.rest_positions.push(q);
            out.bones.push(bones);
            out.weights.push(weights);
        }
        Ok(out)
    }

    /// Fits a rest skin to how high `mats` hold the arms; call before blending.
    pub fn raise_arms(&self, rest: &mut [[f32; 3]], mats: &[Affine]) {
        for arm in &self.arm_raise {
            for (t, moves) in [(arm.share(mats), &arm.moves), (arm.lowered(mats), &arm.lowers)] {
                if t > 0.0 {
                    for (v, d) in moves {
                        let p = &mut rest[*v as usize];
                        *p = add(*p, scale(*d, t));
                    }
                }
            }
        }
    }

    /// Skin positions for Genny bone matrices.
    pub fn skin(&self, mats: &[Affine]) -> Vec<[f32; 3]> {
        self.skin_from(self.rest_positions.clone(), mats)
    }

    /// As [`skin`](Self::skin), from this rest skin (a face pulled, say).
    pub fn skin_from(&self, mut rest: Vec<[f32; 3]>, mats: &[Affine]) -> Vec<[f32; 3]> {
        self.raise_arms(&mut rest, mats);
        let arms = [0, 1].map(|s| Arm { humerus: self.arm_raise[s].humerus, forearm: self.arm_raise[s].radius });
        blend(&rest, &self.bones, &self.weights, mats, arms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mhr_names_map_to_existing_genny_bones() {
        let a = generate_anatomy(&AnatomyDna::default()).unwrap();
        for n in [
            "root", "c_spine0", "c_spine3", "c_neck", "c_head", "c_jaw", "l_upleg", "l_upleg_twist2_proc", "r_lowleg",
            "l_ball", "r_clavicle", "l_uparm", "l_uparm_twist3_proc", "r_lowarm", "l_wrist_twist", "l_wrist", "r_index2",
            "l_thumb0", "l_pinky0", "r_eye",
        ] {
            let (bone, _) = mhr_joint_to_genny(n).unwrap_or_else(|| panic!("{n} unmapped"));
            assert!(bone_index(&a, &bone).is_some(), "{n} -> {bone} missing");
        }
        assert_eq!(mhr_joint_to_genny("l_wrist_twist").unwrap().1, Segment::Forearm(true));
    }

    #[test]
    fn segment_map_sends_endpoints_to_endpoints() {
        let from = [0.2, 1.4, 0.0];
        let to = [0.4, 1.2, 0.05];
        let gf = [0.18, 1.39, -0.01];
        let gt = [0.48, 1.39, -0.01];
        let u = norm(sub(to, from));
        let v = norm(sub(gt, gf));
        let m = SegMap { a: from, big_a: gf, axis: u, rot: rotation_between(u, v), k_axial: len(sub(gt, gf)) / len(sub(to, from)), k_radial: 1.0 };
        let p = m.apply(to);
        for c in 0..3 {
            assert!((p[c] - gt[c]).abs() < 1e-5);
        }
    }

    #[test]
    fn grig_rejects_garbage() {
        assert!(RiggedMesh::from_grig_bytes(b"nope").is_err());
        let mut b = b"GRIG0001".to_vec();
        b.extend_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 8, 0, 0, 0]);
        assert!(RiggedMesh::from_grig_bytes(&b).is_err());
    }
}
