// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Parametric adult T-pose skeleton: proportions, 220+ bones, bones' rest
//! frames, and our original landmark samples.
//!
//! All dimensions derive from [`AnatomyDna`] via [`Metrics`]. The skeleton is
//! deliberately an *anatomically grounded proxy* (bone capsules + landmarks),
//! not a medical reconstruction.

use std::collections::HashMap;

use crate::AnatomyError;
use crate::dna::AnatomyDna;
use crate::landmarks::{LANDMARK_KIND_COUNT, LandmarkId};
use crate::math::*;
use crate::soa::{
    BONE_FLAG_APPENDICULAR, BONE_FLAG_AXIAL, BONE_FLAG_LEFT, BONE_FLAG_RIGHT,
    BONE_FLAG_SESAMOID, Bone, LandmarkPoint, NO_PARENT, SIDE_CENTER, SIDE_LEFT, SIDE_RIGHT,
    fixed_name_str, pack_fixed_name,
};

#[inline]
pub(crate) fn side_sign(side: u32) -> f32 {
    if side == SIDE_LEFT { 1.0 } else { -1.0 }
}

#[inline]
pub(crate) fn side_name(base: &str, side: u32) -> String {
    format!("{base}.{}", if side == SIDE_LEFT { "L" } else { "R" })
}

#[inline]
fn side_flag(side: u32) -> u32 {
    if side == SIDE_LEFT { BONE_FLAG_LEFT } else { BONE_FLAG_RIGHT }
}

// Piece-wise linear sagittal spine curve (y/h, z/h): lumbar lordosis pushes the
// spine anterior (+z) near 0.60, thoracic kyphosis pushes it posterior near
// 0.72, and the cervical lordosis returns anterior near 0.855.
const SPINE_Z_TABLE: [(f32, f32); 12] = [
    (0.470, -0.004),
    (0.520, -0.004),
    (0.560, -0.004),
    (0.600, 0.004),
    (0.630, 0.002),
    (0.660, -0.016),
    (0.700, -0.040),
    (0.740, -0.042),
    (0.780, -0.020),
    (0.805, -0.006),
    (0.855, 0.018),
    (0.900, 0.010),
];

// Torso skin/tissue profile in stature fractions: (y/h, rx/h, rz/h), before
// applying shoulder/pelvis width ratios, muscle mass and body-fat modifiers.
const TORSO_PROFILE: [(f32, f32, f32); 10] = [
    (0.468, 0.060, 0.050),
    (0.505, 0.081, 0.057),
    (0.545, 0.092, 0.062),
    (0.585, 0.081, 0.054),
    (0.615, 0.082, 0.052),
    (0.655, 0.091, 0.058),
    (0.700, 0.099, 0.065),
    (0.745, 0.103, 0.066),
    (0.785, 0.102, 0.059),
    (0.812, 0.050, 0.040),
];

/// All derived proportions (metres) for one DNA record.
#[derive(Clone, Debug)]
pub(crate) struct Metrics {
    pub dna: AnatomyDna,
    pub h: f32,
    pub shoulder_y: f32,
    pub acromion_y: f32,
    pub shoulder_half: f32,
    pub glenohumeral_x: f32,
    pub acromion_x: f32,
    pub humerus_len: f32,
    pub forearm_len: f32,
    pub hand_len: f32,
    pub elbow_x: f32,
    pub wrist_x: f32,
    pub hip_x: f32,
    pub hip_y: f32,
    pub knee_x: f32,
    pub knee_y: f32,
    pub ankle_x: f32,
    pub ankle_y: f32,
    pub femur_len: f32,
    pub tibia_len: f32,
    pub skull_center: V3,
    pub skull_radii: V3,
    pub jaw_center: V3,
    pub jaw_radii: V3,
}

impl Metrics {
    pub fn new(dna: &AnatomyDna) -> Self {
        let h = dna.stature_m;
        let shoulder_y = 0.795 * h;
        let acromion_y = 0.815 * h;
        let shoulder_half = 0.5 * dna.shoulder_width_ratio * h;
        let glenohumeral_x = 0.43 * dna.shoulder_width_ratio * h;
        let chain = (0.5 * dna.arm_span_ratio * h - glenohumeral_x).max(0.30 * h);
        let humerus_len = 0.44 * chain;
        let forearm_len = 0.34 * chain;
        let hand_len = 0.22 * chain;
        let elbow_x = glenohumeral_x + humerus_len;
        let wrist_x = elbow_x + forearm_len;

        let hip_x = 0.30 * dna.pelvis_width_ratio * h;
        let hip_y = dna.leg_ratio * h;
        let ankle_y = 0.045 * h;
        let leg = hip_y - ankle_y;
        let femur_len = 0.49 * leg;
        let tibia_len = leg - femur_len;
        let knee_y = hip_y - femur_len;
        let knee_x = 0.285 * dna.pelvis_width_ratio * h;
        let ankle_x = 0.27 * dna.pelvis_width_ratio * h;

        let hs = dna.head_scale * h;
        let skull_center = [0.0, h - 0.085 * hs, 0.0];
        let skull_radii = [0.072 * hs, 0.085 * hs, 0.092 * hs];
        let jaw_center = [0.0, h - 0.120 * hs, 0.028 * hs];
        let jaw_radii = [0.047 * hs, 0.036 * hs, 0.043 * hs];

        Self {
            dna: *dna,
            h,
            shoulder_y,
            acromion_y,
            shoulder_half,
            glenohumeral_x,
            acromion_x: shoulder_half,
            humerus_len,
            forearm_len,
            hand_len,
            elbow_x,
            wrist_x,
            hip_x,
            hip_y,
            knee_x,
            knee_y,
            ankle_x,
            ankle_y,
            femur_len,
            tibia_len,
            skull_center,
            skull_radii,
            jaw_center,
            jaw_radii,
        }
    }

    /// Sagittal (z) position of the spine curve at height fraction `y_frac`, metres.
    pub fn spine_z(&self, y_frac: f32) -> f32 {
        interp_table(
            &SPINE_Z_TABLE.map(|(y, z)| (y, z)),
            y_frac,
        ) * self.h
    }

    /// Spine point `[0, y, z]` at height fraction `y_frac`.
    pub fn spine_point(&self, y_frac: f32) -> V3 {
        [0.0, y_frac * self.h, self.spine_z(y_frac)]
    }

    /// Torso cross-section radii `(rx, rz)` in metres at height fraction `y_frac`
    /// (after shoulder/pelvis ratio, muscle-mass and fat modifiers).
    pub fn torso_profile(&self, y_frac: f32) -> (f32, f32) {
        let table: [(f32, f32); 10] = core::array::from_fn(|i| (TORSO_PROFILE[i].0, TORSO_PROFILE[i].1));
        let rx_frac = interp_table(&table, y_frac);
        let table_z: [(f32, f32); 10] = core::array::from_fn(|i| (TORSO_PROFILE[i].0, TORSO_PROFILE[i].2));
        let rz_frac = interp_table(&table_z, y_frac);
        let w_sh = self.dna.shoulder_width_ratio / 0.236;
        let w_pel = self.dna.pelvis_width_ratio / 0.176;
        let t = smoothstep(0.56, 0.76, y_frac);
        let width_scale = lerp_f(w_pel, w_sh, t);
        let fat = self.dna.body_fat - 0.18;
        let mass = self.dna.muscle_mass - 1.0;
        let rx = rx_frac * self.h * width_scale * (1.0 + fat * 0.35) * (1.0 + mass * 0.10);
        let rz = rz_frac * self.h * (1.0 + fat * 0.55) * (1.0 + mass * 0.14);
        (rx.max(0.01), rz.max(0.01))
    }

    pub fn torso_front_z(&self, y_frac: f32) -> f32 {
        self.spine_z(y_frac) + self.torso_profile(y_frac).1
    }
    pub fn torso_back_z(&self, y_frac: f32) -> f32 {
        self.spine_z(y_frac) - self.torso_profile(y_frac).1
    }
    pub fn torso_side_x(&self, y_frac: f32) -> f32 {
        self.torso_profile(y_frac).0
    }

    /// Soft-tissue girth multiplier for limb skin/tissue radii.
    pub fn limb_scale(&self) -> f32 {
        self.dna.limb_girth
            * (1.0 + (self.dna.body_fat - 0.18) * 0.32)
            * (1.0 + (self.dna.muscle_mass - 1.0) * 0.14)
    }

    /// Muscle belly radius multiplier.
    pub fn muscle_scale(&self) -> f32 {
        0.5 + 0.5 * self.dna.muscle_mass
    }

    // Height fractions of the spine boundaries.
    pub fn c1_y(&self) -> f32 { 0.892 * self.h }
    pub fn c7_y(&self) -> f32 { 0.805 * self.h }
    pub fn t12_y(&self) -> f32 { 0.635 * self.h }
    pub fn l5_y(&self) -> f32 { 0.560 * self.h }
    pub fn sacrum_tip_y(&self) -> f32 { 0.520 * self.h }
    pub fn coccyx_tip_y(&self) -> f32 { 0.492 * self.h }

    /// Cervical boundaries 0..=7 (boundary 0 = C1 head, 7 = C7 tail), in metres.
    pub fn c_boundary_y(&self, i: usize) -> f32 {
        lerp_f(self.c1_y(), self.c7_y(), i as f32 / 7.0)
    }
    /// Thoracic boundaries 0..=12 (boundary 0 = T1 head).
    pub fn t_boundary_y(&self, j: usize) -> f32 {
        lerp_f(self.c7_y(), self.t12_y(), j as f32 / 12.0)
    }
    /// Lumbar boundaries 0..=5 (boundary 0 = L1 head).
    pub fn l_boundary_y(&self, k: usize) -> f32 {
        lerp_f(self.t12_y(), self.l5_y(), k as f32 / 5.0)
    }

    pub fn spine_at_y(&self, y_m: f32) -> V3 {
        [0.0, y_m, self.spine_z(y_m / self.h)]
    }

    /// The standard arm axilla/axis z offset (slightly posterior to spine plane).
    pub fn arm_z(&self) -> f32 { -0.008 * self.h }

    pub fn shoulder_joint(&self, s: f32) -> V3 {
        [s * self.glenohumeral_x, self.shoulder_y, self.arm_z()]
    }
    pub fn elbow_center(&self, s: f32) -> V3 {
        [s * self.elbow_x, self.shoulder_y, self.arm_z()]
    }
    pub fn wrist_center(&self, s: f32) -> V3 {
        [s * self.wrist_x, self.shoulder_y, self.arm_z()]
    }
    pub fn hip_joint(&self, s: f32) -> V3 {
        [s * self.hip_x, self.hip_y, 0.0]
    }
    pub fn knee_center(&self, s: f32) -> V3 {
        [s * self.knee_x, self.knee_y, 0.0]
    }
    pub fn ankle_center(&self, s: f32) -> V3 {
        [s * self.ankle_x, self.ankle_y, -0.002 * self.h]
    }

    pub fn radius_head(&self, s: f32) -> V3 {
        add(self.elbow_center(s), [0.0, 0.004 * self.h, 0.008 * self.h])
    }
    pub fn radius_tail(&self, s: f32) -> V3 {
        add(self.wrist_center(s), [0.0, 0.004 * self.h, 0.020 * self.h])
    }
    pub fn ulna_head(&self, s: f32) -> V3 {
        add(self.elbow_center(s), [0.0, -0.008 * self.h, -0.008 * self.h])
    }
    pub fn ulna_tail(&self, s: f32) -> V3 {
        add(self.wrist_center(s), [0.0, -0.008 * self.h, -0.011 * self.h])
    }
    pub fn tibia_tail(&self, s: f32) -> V3 {
        [s * (self.ankle_x - 0.016 * self.h), self.ankle_y, -0.004 * self.h]
    }
    pub fn fibula_head(&self, s: f32) -> V3 {
        [s * (self.knee_x + 0.022 * self.h), self.knee_y - 0.010 * self.h, -0.012 * self.h]
    }
    pub fn fibula_tail(&self, s: f32) -> V3 {
        [s * (self.ankle_x + 0.016 * self.h), self.ankle_y, -0.012 * self.h]
    }
}

/// Hand joint layout (shared by skeleton bones, landmarks, skin and muscles).
#[derive(Clone, Debug)]
pub(crate) struct HandLayout {
    pub wrist: V3,
    pub carpal_proximal_tail: V3,
    pub carpal_distal_tail: V3,
    pub metacarpal_base: [V3; 5],
    pub metacarpal_head: [V3; 5],
    /// Digit order: 0 thumb, 1 index, 2 middle, 3 ring, 4 little.
    /// Thumb uses joints [MCP, IP, TIP, TIP] (joint_count 3); the rest
    /// [MCP, PIP, DIP, TIP] (joint_count 4).
    pub digit_joints: [[V3; 4]; 5],
    pub digit_joint_count: [usize; 5],
    pub digit_radius: [f32; 5],
}

pub(crate) fn hand_layout(m: &Metrics, side: u32) -> HandLayout {
    let s = side_sign(side);
    let h = m.h;
    let hl = m.hand_len;
    let wrist = m.wrist_center(s);
    let y = m.shoulder_y;
    let z = m.arm_z();
    let carpal_proximal_tail = add(wrist, [s * 0.11 * hl, 0.0, 0.0]);
    let carpal_distal_tail = add(wrist, [s * 0.22 * hl, 0.0, 0.0]);
    let z_off = [0.042, 0.026, 0.009, -0.008, -0.025];
    let mut metacarpal_base = [[0.0f32; 3]; 5];
    let mut metacarpal_head = [[0.0f32; 3]; 5];
    let mut digit_joints = [[[0.0f32; 3]; 4]; 5];
    let mut digit_joint_count = [4usize; 5];
    let mut digit_radius = [0.0f32; 5];

    // Thumb (digit 0).
    let thumb_base = [wrist[0] + s * 0.14 * hl, y, z + 0.016 * h];
    let thumb_mcp = [wrist[0] + s * 0.30 * hl, y, z + z_off[0] * h];
    let thumb_ip = add(thumb_mcp, [s * 0.19 * hl, 0.0, 0.014 * h]);
    let thumb_tip = add(thumb_ip, [s * 0.17 * hl, 0.0, 0.012 * h]);
    metacarpal_base[0] = thumb_base;
    metacarpal_head[0] = thumb_mcp;
    digit_joints[0] = [thumb_mcp, thumb_ip, thumb_tip, thumb_tip];
    digit_joint_count[0] = 3;
    digit_radius[0] = 0.0080 * h;

    let finger_len = [0.0, 0.46, 0.52, 0.47, 0.37];
    let finger_radius = [0.0, 0.0074, 0.0078, 0.0074, 0.0068];
    for i in 1..5 {
        let mcp = [wrist[0] + s * 0.48 * hl, y, z + z_off[i] * h];
        let base = [wrist[0] + s * 0.22 * hl, y, z + z_off[i] * 0.80 * h];
        let l = finger_len[i] * hl;
        let pip = add(mcp, [s * 0.45 * l, 0.0, 0.0]);
        let dip = add(mcp, [s * 0.75 * l, 0.0, 0.0]);
        let tip = add(mcp, [s * l, 0.0, 0.0]);
        metacarpal_base[i] = base;
        metacarpal_head[i] = mcp;
        digit_joints[i] = [mcp, pip, dip, tip];
        digit_joint_count[i] = 4;
        digit_radius[i] = finger_radius[i] * h;
    }

    HandLayout {
        wrist,
        carpal_proximal_tail,
        carpal_distal_tail,
        metacarpal_base,
        metacarpal_head,
        digit_joints,
        digit_joint_count,
        digit_radius,
    }
}

/// Foot joint layout (toes + metatarsals); tarsal bones are built directly.
#[derive(Clone, Debug)]
pub(crate) struct FootLayout {
    pub ankle: V3,
    pub heel: V3,
    pub metatarsal_base: [V3; 5],
    pub metatarsal_head: [V3; 5],
    /// Toe order: 0 hallux (joint_count 3: MTP, IP, TIP, TIP), 1..4
    /// (joint_count 4: MTP, PIP, DIP, TIP).
    pub toe_joints: [[V3; 4]; 5],
    pub toe_joint_count: [usize; 5],
    pub toe_radius: [f32; 5],
}

pub(crate) fn foot_layout(m: &Metrics, side: u32) -> FootLayout {
    let s = side_sign(side);
    let h = m.h;
    let ax = m.ankle_x;
    let ankle = m.ankle_center(s);
    let heel = [s * ax, 0.018 * h, -0.047 * h];
    let ce = [-0.027, -0.010, 0.004, 0.018, 0.031];
    let toe_len = [0.027, 0.026, 0.022, 0.018, 0.013];
    let toe_radius = [0.0076, 0.0067, 0.0062, 0.0056, 0.0050];
    let mut metatarsal_base = [[0.0f32; 3]; 5];
    let mut metatarsal_head = [[0.0f32; 3]; 5];
    let mut toe_joints = [[[0.0f32; 3]; 4]; 5];
    let mut toe_joint_count = [4usize; 5];
    let mut toe_radius_out = [0.0f32; 5];

    for i in 0..5 {
        let bx = s * (ax + ce[i] * h);
        let hx = s * (ax + ce[i] * 1.10 * h);
        let base = [bx, 0.028 * h, 0.054 * h];
        let head = [hx, 0.016 * h, 0.085 * h];
        metatarsal_base[i] = base;
        metatarsal_head[i] = head;
        let l = toe_len[i] * h;
        let tip = [hx, 0.012 * h, head[2] + l];
        if i == 0 {
            let ip = [hx, 0.014 * h, head[2] + 0.42 * l];
            toe_joints[i] = [head, ip, tip, tip];
            toe_joint_count[i] = 3;
        } else {
            let pip = [hx, 0.015 * h, head[2] + 0.45 * l];
            let dip = [hx, 0.013 * h, head[2] + 0.75 * l];
            toe_joints[i] = [head, pip, dip, tip];
            toe_joint_count[i] = 4;
        }
        toe_radius_out[i] = toe_radius[i] * h;
    }

    FootLayout {
        ankle,
        heel,
        metatarsal_base,
        metatarsal_head,
        toe_joints,
        toe_joint_count,
        toe_radius: toe_radius_out,
    }
}

/// Output of the skeleton stage.
pub(crate) struct SkeletonBuild {
    pub bones: Vec<Bone>,
    pub bone_rest_matrices: Vec<[f32; 16]>,
    pub bone_inverse_bind: Vec<[f32; 16]>,
    pub bone_names: Vec<[u8; 32]>,
    pub landmarks: Vec<LandmarkPoint>,
    /// `landmark_lookup[kind * 3 + side_code] -> landmarks index (u32::MAX = absent)`.
    pub landmark_lookup: Vec<u32>,
}

impl SkeletonBuild {
    pub fn bone_id(&self, name: &str) -> Option<u32> {
        self.bone_names
            .iter()
            .position(|n| fixed_name_str(n) == Some(name))
            .map(|i| i as u32)
    }

    /// Returns the per-asset landmark sample index for `kind` and side.
    /// Midline landmarks ignore `side` and return the center sample.
    pub fn landmark_index(&self, kind: LandmarkId, side: u32) -> Option<u32> {
        let code = if kind.bilateral() { side } else { SIDE_CENTER };
        let idx = self.landmark_lookup[kind as usize * 3 + code as usize];
        if idx == u32::MAX { None } else { Some(idx) }
    }

    pub fn landmark_pos(&self, kind: LandmarkId, side: u32) -> V3 {
        let idx = self.landmark_index(kind, side).unwrap_or_else(|| {
            panic!("landmark {:?} missing for side {side}", kind)
        });
        from4(self.landmarks[idx as usize].position)
    }
}

struct BoneDraft {
    name: String,
    parent: Option<usize>,
    head: V3,
    tail: V3,
    radius: f32,
    flags: u32,
}

fn push_bone(
    drafts: &mut Vec<BoneDraft>,
    names: &mut HashMap<String, usize>,
    name: String,
    parent: Option<usize>,
    head: V3,
    tail: V3,
    radius: f32,
    flags: u32,
) -> usize {
    let idx = drafts.len();
    assert!(name.len() <= 31, "bone name too long: {name}");
    assert!(!names.contains_key(&name), "duplicate bone name: {name}");
    if let Some(p) = parent {
        assert!(p < idx, "parent must be created before child ({name})");
    }
    names.insert(name.clone(), idx);
    drafts.push(BoneDraft { name, parent, head, tail, radius, flags });
    idx
}

struct LandmarkSink<'a> {
    bone_index: &'a HashMap<String, usize>,
    points: &'a mut Vec<LandmarkPoint>,
    lookup: &'a mut [u32],
}

impl LandmarkSink<'_> {
    fn push(&mut self, kind: LandmarkId, side: u32, bone_name: &str, pos: V3) {
        let bone = *self
            .bone_index
            .get(bone_name)
            .unwrap_or_else(|| panic!("landmark {kind:?} references missing bone {bone_name}"));
        let idx = self.points.len() as u32;
        assert!(idx != u32::MAX);
        self.points.push(LandmarkPoint {
            landmark_id: kind as u32,
            bone: bone as u32,
            side,
            flags: u32::from(side == SIDE_CENTER),
            position: to4(pos),
        });
        let slot = kind as usize * 3 + side as usize;
        assert_eq!(self.lookup[slot], u32::MAX, "duplicate landmark {kind:?} side {side}");
        self.lookup[slot] = idx;
    }
}

/// Build the whole skeleton and our landmark samples for `m`.
pub(crate) fn build_skeleton(m: &Metrics) -> Result<SkeletonBuild, AnatomyError> {
    let h = m.h;
    let mut drafts: Vec<BoneDraft> = Vec::new();
    let mut names: HashMap<String, usize> = HashMap::new();

    // --- Axial: root, sacrum, coccyx, spine ---------------------------------
    let root = push_bone(
        &mut drafts, &mut names, "root".into(), None,
        [0.0, m.hip_y, 0.0], [0.0, m.hip_y + 0.04 * h, 0.0], 0.02 * h, BONE_FLAG_AXIAL,
    );
    let sacrum = push_bone(
        &mut drafts, &mut names, "sacrum".into(), Some(root),
        m.spine_at_y(m.l5_y()), m.spine_at_y(m.sacrum_tip_y()), 0.030 * h, BONE_FLAG_AXIAL,
    );
    push_bone(
        &mut drafts, &mut names, "coccyx".into(), Some(sacrum),
        m.spine_at_y(m.sacrum_tip_y()), m.spine_at_y(m.coccyx_tip_y()), 0.012 * h, BONE_FLAG_AXIAL,
    );

    // Lumbar L5→L1 (built caudally so parents exist), then thoracic T12→T1,
    // then cervical C7→C1.
    let mut lumbar_idx = [0usize; 5];
    for k in (0..5).rev() {
        let head = m.spine_at_y(m.l_boundary_y(k));
        let tail = m.spine_at_y(m.l_boundary_y(k + 1));
        let parent = if k == 4 { Some(sacrum) } else { Some(lumbar_idx[k + 1]) };
        lumbar_idx[k] = push_bone(
            &mut drafts, &mut names, format!("lumbar_{}", k + 1), parent, head, tail,
            0.021 * h, BONE_FLAG_AXIAL,
        );
    }
    let mut thoracic_idx = [0usize; 12];
    for i in (0..12).rev() {
        let head = m.spine_at_y(m.t_boundary_y(i));
        let tail = m.spine_at_y(m.t_boundary_y(i + 1));
        let parent = if i == 11 { Some(lumbar_idx[0]) } else { Some(thoracic_idx[i + 1]) };
        thoracic_idx[i] = push_bone(
            &mut drafts, &mut names, format!("thoracic_{}", i + 1), parent, head, tail,
            0.018 * h, BONE_FLAG_AXIAL,
        );
    }
    let mut cervical_idx = [0usize; 7];
    for i in (0..7).rev() {
        let head = m.spine_at_y(m.c_boundary_y(i));
        let tail = m.spine_at_y(m.c_boundary_y(i + 1));
        let parent = if i == 6 { Some(thoracic_idx[0]) } else { Some(cervical_idx[i + 1]) };
        cervical_idx[i] = push_bone(
            &mut drafts, &mut names, format!("cervical_{}", i + 1), parent, head, tail,
            0.014 * h, BONE_FLAG_AXIAL,
        );
    }

    // Skull and mandible.
    push_bone(
        &mut drafts, &mut names, "skull".into(), Some(cervical_idx[0]),
        m.skull_center, [0.0, h, 0.005 * h], 0.066 * h, BONE_FLAG_AXIAL,
    );
    let skull_idx = *names.get("skull").expect("skull was just created");
    push_bone(
        &mut drafts, &mut names, "mandible".into(), Some(skull_idx),
        [0.0, 0.880 * h, -0.004 * h], [0.0, 0.852 * h, 0.050 * h], 0.016 * h, BONE_FLAG_AXIAL,
    );

    // Sternum (manubrium → body → xiphoid).
    let manubrium = push_bone(
        &mut drafts, &mut names, "sternum_manubrium".into(), Some(thoracic_idx[0]),
        [0.0, 0.805 * h, m.torso_front_z(0.805) - 0.004 * h],
        [0.0, 0.760 * h, m.torso_front_z(0.760) - 0.004 * h],
        0.024 * h, BONE_FLAG_AXIAL,
    );
    let sternum_body = push_bone(
        &mut drafts, &mut names, "sternum_body".into(), Some(manubrium),
        [0.0, 0.760 * h, m.torso_front_z(0.760) - 0.004 * h],
        [0.0, 0.680 * h, m.torso_front_z(0.680) - 0.004 * h],
        0.024 * h, BONE_FLAG_AXIAL,
    );
    push_bone(
        &mut drafts, &mut names, "sternum_xiphoid".into(), Some(sternum_body),
        [0.0, 0.680 * h, m.torso_front_z(0.680) - 0.004 * h],
        [0.0, 0.655 * h, m.torso_front_z(0.655) - 0.004 * h],
        0.012 * h, BONE_FLAG_AXIAL,
    );

    // --- Ribs: 12 pairs, each a 3-bone arc from vertebra around to the front --
    for side in [SIDE_LEFT, SIDE_RIGHT] {
        let s = side_sign(side);
        let suffix = if side == SIDE_LEFT { "L" } else { "R" };
        for i in 1..=12usize {
            let y_start = m.t_boundary_y(i - 1).midpoint(m.t_boundary_y(i));
            let y_mid_frac = y_start / h;
            let rib_scale = m.dna.shoulder_width_ratio / 0.236;
            let widths = [0.052, 0.080, 0.100, 0.114, 0.124, 0.132, 0.137, 0.132, 0.124, 0.115, 0.100, 0.084];
            let w = widths[i - 1] * h * rib_scale;
            let depth = 0.94 * m.torso_profile(y_mid_frac).1;
            let z_center = m.spine_z(y_mid_frac);
            let phi_start = -70.0f32.to_radians();
            let phi_end_deg: f32 = if i <= 7 { 74.0 } else if i <= 10 { 64.0 } else { 28.0 };
            let phi_end = phi_end_deg.to_radians();
            let drop = (0.012 + 0.004 * i as f32).min(0.055) * h;
            let mut pts = [V3::default(); 4];
            for (j, pt) in pts.iter_mut().enumerate() {
                let t = j as f32 / 3.0;
                let phi = lerp_f(phi_start, phi_end, t);
                let x = s * (0.018 * h + w * phi.cos());
                let z = z_center + depth * phi.sin();
                let y = y_start - drop * t.powf(1.15);
                *pt = [x, y, z];
            }
            let mut parent = thoracic_idx[i - 1];
            for seg in 0..3 {
                let name = format!("rib_{i:02}_{}.{suffix}", seg + 1);
                let idx = push_bone(
                    &mut drafts, &mut names, name, Some(parent), pts[seg], pts[seg + 1],
                    0.007 * h, BONE_FLAG_AXIAL | side_flag(side),
                );
                parent = idx;
            }
        }
    }

    // --- Pelvic girdle + limbs (both sides) ---------------------------------
    let mut hand_layouts = Vec::new();
    let mut foot_layouts = Vec::new();
    for side in [SIDE_LEFT, SIDE_RIGHT] {
        let s = side_sign(side);
        let suffix = if side == SIDE_LEFT { "L" } else { "R" };
        let limb_flags = BONE_FLAG_APPENDICULAR | side_flag(side);

        // Pelvis.
        let ilium = push_bone(
            &mut drafts, &mut names, format!("ilium.{suffix}"), Some(sacrum),
            [s * 0.040 * h, 0.555 * h, -0.020 * h], [s * m.hip_x, m.hip_y + 0.012 * h, 0.0],
            0.034 * h, BONE_FLAG_AXIAL | side_flag(side),
        );
        let ischium = push_bone(
            &mut drafts, &mut names, format!("ischium.{suffix}"), Some(ilium),
            [s * m.hip_x, m.hip_y - 0.020 * h, 0.0], [s * 0.052 * h, 0.493 * h, -0.030 * h],
            0.028 * h, BONE_FLAG_AXIAL | side_flag(side),
        );
        push_bone(
            &mut drafts, &mut names, format!("pubis.{suffix}"), Some(ilium),
            [s * 0.030 * h, 0.510 * h, 0.030 * h], [s * 0.008 * h, 0.505 * h, 0.043 * h],
            0.020 * h, BONE_FLAG_AXIAL | side_flag(side),
        );
        let _ = ischium;

        // Shoulder girdle + arm.
        let clavicle = push_bone(
            &mut drafts, &mut names, format!("clavicle.{suffix}"), Some(manubrium),
            [s * 0.010 * h, m.shoulder_y + 0.040 * h, 0.044 * h],
            [s * m.shoulder_half, m.acromion_y, -0.006 * h],
            0.012 * h, limb_flags,
        );
        let scapula = push_bone(
            &mut drafts, &mut names, format!("scapula.{suffix}"), Some(clavicle),
            m.shoulder_joint(s),
            [s * 0.065 * h, 0.700 * h, m.torso_back_z(0.700) + 0.012 * h],
            0.028 * h, limb_flags,
        );
        let humerus = push_bone(
            &mut drafts, &mut names, format!("humerus.{suffix}"), Some(scapula),
            m.shoulder_joint(s), m.elbow_center(s), 0.021 * h, limb_flags,
        );
        let ulna = push_bone(
            &mut drafts, &mut names, format!("ulna.{suffix}"), Some(humerus),
            m.ulna_head(s), m.ulna_tail(s), 0.012 * h, limb_flags,
        );
        let radius = push_bone(
            &mut drafts, &mut names, format!("radius.{suffix}"), Some(humerus),
            m.radius_head(s), m.radius_tail(s), 0.011 * h, limb_flags,
        );
        let _ = ulna;

        // Hand.
        let hand = hand_layout(m, side);
        let carpal_prox = push_bone(
            &mut drafts, &mut names, format!("carpal_proximal.{suffix}"), Some(radius),
            hand.wrist, hand.carpal_proximal_tail, 0.016 * h, limb_flags,
        );
        let carpal_dist = push_bone(
            &mut drafts, &mut names, format!("carpal_distal.{suffix}"), Some(carpal_prox),
            hand.carpal_proximal_tail, hand.carpal_distal_tail, 0.015 * h, limb_flags,
        );
        for d in 0..5usize {
            let mc = push_bone(
                &mut drafts, &mut names, format!("metacarpal_{}.{suffix}", d + 1), Some(carpal_dist),
                hand.metacarpal_base[d], hand.metacarpal_head[d],
                if d == 0 { 0.008 * h } else { 0.0065 * h }, limb_flags,
            );
            let mut parent = mc;
            let seg_names: [&str; 3] = if d == 0 {
                ["proximal", "distal", "distal"]
            } else {
                ["proximal", "middle", "distal"]
            };
            for j in 0..(hand.digit_joint_count[d] - 1) {
                let name = format!("finger_{}_{}.{suffix}", seg_names[j], d + 1);
                parent = push_bone(
                    &mut drafts, &mut names, name, Some(parent),
                    hand.digit_joints[d][j], hand.digit_joints[d][j + 1],
                    0.0048 * h, limb_flags,
                );
            }
        }
        hand_layouts.push(hand);

        // Leg.
        let femur = push_bone(
            &mut drafts, &mut names, format!("femur.{suffix}"), Some(ilium),
            m.hip_joint(s), m.knee_center(s), 0.024 * h, limb_flags,
        );
        let patella = push_bone(
            &mut drafts, &mut names, format!("patella.{suffix}"), Some(femur),
            [s * m.knee_x, m.knee_y + 0.018 * h, 0.032 * h],
            [s * m.knee_x, m.knee_y - 0.004 * h, 0.034 * h],
            0.016 * h, limb_flags | BONE_FLAG_SESAMOID,
        );
        let _ = patella;
        let tibia = push_bone(
            &mut drafts, &mut names, format!("tibia.{suffix}"), Some(femur),
            m.knee_center(s), m.tibia_tail(s), 0.019 * h, limb_flags,
        );
        let fibula = push_bone(
            &mut drafts, &mut names, format!("fibula.{suffix}"), Some(tibia),
            m.fibula_head(s), m.fibula_tail(s), 0.010 * h, limb_flags,
        );
        let _ = fibula;

        // Tarsals.
        let talus = push_bone(
            &mut drafts, &mut names, format!("talus.{suffix}"), Some(tibia),
            m.ankle_center(s), [s * m.ankle_x, 0.048 * h, 0.018 * h], 0.016 * h, limb_flags,
        );
        let calcaneus = push_bone(
            &mut drafts, &mut names, format!("calcaneus.{suffix}"), Some(talus),
            [s * m.ankle_x, 0.040 * h, -0.020 * h], [s * m.ankle_x, 0.018 * h, -0.047 * h],
            0.019 * h, limb_flags,
        );
        let navicular = push_bone(
            &mut drafts, &mut names, format!("navicular.{suffix}"), Some(talus),
            [s * m.ankle_x, 0.042 * h, 0.022 * h], [s * m.ankle_x, 0.032 * h, 0.038 * h],
            0.014 * h, limb_flags,
        );
        let cuboid = push_bone(
            &mut drafts, &mut names, format!("cuboid.{suffix}"), Some(calcaneus),
            [s * (m.ankle_x + 0.017 * h), 0.032 * h, 0.030 * h],
            [s * (m.ankle_x + 0.017 * h), 0.026 * h, 0.050 * h],
            0.014 * h, limb_flags,
        );
        let cuneiform_off = [-0.018, 0.0, 0.018];
        let cuneiform_names = ["cuneiform_medial", "cuneiform_intermediate", "cuneiform_lateral"];
        let mut cuneiform_idx = [0usize; 3];
        for c in 0..3 {
            cuneiform_idx[c] = push_bone(
                &mut drafts, &mut names, format!("{}.{suffix}", cuneiform_names[c]), Some(navicular),
                [s * (m.ankle_x + cuneiform_off[c] * h), 0.030 * h, 0.040 * h],
                [s * (m.ankle_x + cuneiform_off[c] * h), 0.026 * h, 0.054 * h],
                0.012 * h, limb_flags,
            );
        }
        let foot = foot_layout(m, side);
        for d in 0..5usize {
            let parent = match d {
                0 => cuneiform_idx[0],
                1 => cuneiform_idx[1],
                2 => cuneiform_idx[2],
                _ => cuboid,
            };
            let mt = push_bone(
                &mut drafts, &mut names, format!("metatarsal_{}.{suffix}", d + 1), Some(parent),
                foot.metatarsal_base[d], foot.metatarsal_head[d], 0.008 * h, limb_flags,
            );
            let mut p = mt;
            let seg_names: [&str; 3] = if d == 0 {
                ["proximal", "distal", "distal"]
            } else {
                ["proximal", "middle", "distal"]
            };
            for j in 0..(foot.toe_joint_count[d] - 1) {
                let name = format!("toe_phalanx_{}_{}.{suffix}", seg_names[j], d + 1);
                p = push_bone(
                    &mut drafts, &mut names, name, Some(p),
                    foot.toe_joints[d][j], foot.toe_joints[d][j + 1], 0.0055 * h, limb_flags,
                );
            }
        }
        foot_layouts.push(foot);
    }

    // --- Finalize bones & matrices ------------------------------------------
    let n = drafts.len();
    let mut bones = Vec::with_capacity(n);
    let mut bone_names = Vec::with_capacity(n);
    let mut rest = Vec::with_capacity(n);
    let mut inv = Vec::with_capacity(n);
    for (i, d) in drafts.iter().enumerate() {
        let length = dist(d.head, d.tail);
        let frame = bone_rest_frame(d.head, d.tail);
        bones.push(Bone {
            parent: d.parent.map(|p| p as u32).unwrap_or(NO_PARENT),
            name_id: i as u32,
            flags: d.flags,
            _reserved: 0,
            head: to4(d.head),
            tail: to4(d.tail),
            radius_m: d.radius,
            length_m: length,
            _reserved2: [0; 2],
        });
        bone_names.push(pack_fixed_name(&d.name));
        rest.push(frame);
        inv.push(mat4_rigid_inverse(&frame));
    }

    // --- Landmark samples ----------------------------------------------------
    let mut landmarks: Vec<LandmarkPoint> = Vec::with_capacity(160);
    let mut lookup = vec![u32::MAX; LANDMARK_KIND_COUNT * 3];
    {
        let mut sink = LandmarkSink {
            bone_index: &names,
            points: &mut landmarks,
            lookup: &mut lookup,
        };

        macro_rules! bilateral {
            ($kind:ident, $bone:literal, |$s:ident| $pos:expr) => {
                for side in [SIDE_LEFT, SIDE_RIGHT] {
                    let $s: f32 = side_sign(side);
                    let p = $pos;
                    let bone_name = side_name($bone, side);
                    sink.push(LandmarkId::$kind, side, &bone_name, p);
                }
            };
        }
        macro_rules! bilateral_axial {
            ($kind:ident, $bone:literal, |$s:ident| $pos:expr) => {
                for side in [SIDE_LEFT, SIDE_RIGHT] {
                    let $s: f32 = side_sign(side);
                    let p = $pos;
                    sink.push(LandmarkId::$kind, side, $bone, p);
                }
            };
        }
        macro_rules! centre {
            ($kind:ident, $bone:literal, $pos:expr) => {
                sink.push(LandmarkId::$kind, SIDE_CENTER, $bone, $pos);
            };
        }

        // Some frequently used local point functions.
        let hum_pt = |s: f32, t: f32| lerp(m.shoulder_joint(s), m.elbow_center(s), t);
        let rad_pt = |s: f32, t: f32| lerp(m.radius_head(s), m.radius_tail(s), t);
        let uln_pt = |s: f32, t: f32| lerp(m.ulna_head(s), m.ulna_tail(s), t);
        let fem_pt = |s: f32, t: f32| lerp(m.hip_joint(s), m.knee_center(s), t);
        let tib_pt = |s: f32, t: f32| lerp(m.knee_center(s), m.tibia_tail(s), t);
        let fib_pt = |s: f32, t: f32| lerp(m.fibula_head(s), m.fibula_tail(s), t);

        // Head / neck.
        bilateral_axial!(MastoidProcess, "skull", |s| [s * 0.056 * h, 0.888 * h, -0.030 * h]);
        bilateral_axial!(NuchalLine, "skull", |s| [s * 0.020 * h, 0.900 * h, -0.068 * h]);
        bilateral_axial!(MandibleAngle, "mandible", |s| [s * 0.048 * h, 0.852 * h, 0.012 * h]);
        bilateral_axial!(ZygomaticArch, "skull", |s| [s * 0.058 * h, 0.905 * h, 0.040 * h]);
        bilateral_axial!(TemporalLine, "skull", |s| [s * 0.058 * h, 0.935 * h, 0.0]);

        // Midline thorax / pelvis.
        centre!(ManubriumTop, "sternum_manubrium", [0.0, 0.805 * h, m.torso_front_z(0.805) - 0.004 * h]);
        centre!(SternumBody, "sternum_body", [0.0, 0.735 * h, m.torso_front_z(0.735) - 0.004 * h]);
        centre!(XiphoidProcess, "sternum_xiphoid", [0.0, 0.668 * h, m.torso_front_z(0.668) - 0.004 * h]);
        centre!(SacrumDorsum, "sacrum", [0.0, 0.538 * h, m.spine_z(0.538) - 0.022 * h]);
        centre!(Coccyx, "coccyx", [0.0, 0.496 * h, m.spine_z(0.496) - 0.012 * h]);

        // Clavicle: same line as the clavicle bone.
        bilateral!(ClavicleMedial, "clavicle", |s| [s * 0.010 * h, m.shoulder_y + 0.040 * h, 0.044 * h]);
        bilateral!(ClavicleMid, "clavicle", |s| lerp(
            [s * 0.010 * h, m.shoulder_y + 0.040 * h, 0.044 * h],
            [s * m.shoulder_half, m.acromion_y, -0.006 * h], 0.5));
        bilateral!(ClavicleLateralThird, "clavicle", |s| lerp(
            [s * 0.010 * h, m.shoulder_y + 0.040 * h, 0.044 * h],
            [s * m.shoulder_half, m.acromion_y, -0.006 * h], 0.78));
        bilateral!(Acromion, "scapula", |s| [s * m.shoulder_half, m.acromion_y, -0.006 * h]);
        bilateral!(ScapulaSuperiorAngle, "scapula", |s| [s * 0.050 * h, 0.792 * h, m.torso_back_z(0.792) + 0.012 * h]);
        bilateral!(ScapulaSpine, "scapula", |s| [s * 0.060 * h, 0.778 * h, m.torso_back_z(0.778) + 0.011 * h]);
        bilateral!(ScapulaMedialBorder, "scapula", |s| [s * 0.058 * h, 0.752 * h, m.torso_back_z(0.752) + 0.010 * h]);
        bilateral!(ScapulaInferiorAngle, "scapula", |s| [s * 0.065 * h, 0.700 * h, m.torso_back_z(0.700) + 0.010 * h]);
        bilateral!(Glenohumeral, "scapula", |s| m.shoulder_joint(s));
        bilateral!(CoracoidProcess, "scapula", |s| [s * (m.glenohumeral_x - 0.030 * h), m.shoulder_y + 0.022 * h, 0.032 * h]);
        bilateral!(RibsAnteriorUpper, "rib_05_3", |s| [s * 0.045 * h, 0.745 * h, m.torso_front_z(0.745) - 0.014 * h]);
        bilateral!(RibsLateral, "rib_05_2", |s| [s * (m.torso_side_x(0.70) - 0.012 * h), 0.705 * h, m.spine_z(0.70) + 0.012 * h]);
        bilateral!(RibsLowerLateral, "rib_08_2", |s| [s * (m.torso_side_x(0.65) - 0.010 * h), 0.650 * h, m.spine_z(0.65) + 0.016 * h]);
        bilateral!(CostalMargin, "rib_08_3", |s| [s * 0.050 * h, 0.642 * h, m.torso_front_z(0.642) - 0.012 * h]);
        bilateral_axial!(ThoracicSpineUpper, "thoracic_4", |s| {
            let yf = 0.772;
            [s * 0.008 * h, yf * h, m.spine_z(yf) - 0.018 * h]
        });
        bilateral_axial!(ThoracicSpineLower, "thoracic_9", |s| {
            let yf = 0.675;
            [s * 0.008 * h, yf * h, m.spine_z(yf) - 0.020 * h]
        });
        bilateral_axial!(LumbarSpine, "lumbar_3", |s| {
            let yf = 0.598;
            [s * 0.008 * h, yf * h, m.spine_z(yf) - 0.020 * h]
        });
        bilateral!(IliacCrest, "ilium", |s| [s * 0.100 * h, 0.560 * h, 0.0]);
        bilateral!(AnteriorSuperiorIliacSpine, "ilium", |s| [s * 0.085 * h, 0.560 * h, 0.050 * h]);
        bilateral!(PosteriorSuperiorIliacSpine, "ilium", |s| [s * 0.045 * h, 0.555 * h, -0.050 * h]);
        bilateral!(PubicCrest, "pubis", |s| [s * 0.018 * h, 0.505 * h, m.torso_front_z(0.515) - 0.008 * h]);
        bilateral!(IschialTuberosity, "ischium", |s| [s * 0.052 * h, 0.493 * h, -0.022 * h]);

        // Upper limb.
        bilateral!(HumerusAnteriorShaft, "humerus", |s| add(hum_pt(s, 0.45), [0.0, 0.0, 0.020 * h]));
        bilateral!(HumerusPosteriorShaft, "humerus", |s| add(hum_pt(s, 0.45), [0.0, 0.0, -0.022 * h]));
        bilateral!(HumerusPectoralCrest, "humerus", |s| add(hum_pt(s, 0.20), [0.0, 0.0, 0.022 * h]));
        bilateral!(HumerusMedialLip, "humerus", |s| add(hum_pt(s, 0.22), [0.0, -0.022 * h, 0.010 * h]));
        bilateral!(GreaterTubercleHumerus, "humerus", |s| add(hum_pt(s, 0.08), [0.0, 0.010 * h, -0.018 * h]));
        bilateral!(DeltoidTuberosity, "humerus", |s| add(hum_pt(s, 0.52), [0.0, 0.021 * h, 0.0]));
        bilateral!(LateralEpicondyle, "humerus", |s| add(m.elbow_center(s), [0.0, 0.012 * h, 0.006 * h]));
        bilateral!(MedialEpicondyle, "humerus", |s| add(m.elbow_center(s), [0.0, -0.012 * h, -0.004 * h]));
        bilateral!(Olecranon, "ulna", |s| add(m.elbow_center(s), [-s * 0.010 * h, 0.0, -0.024 * h]));
        bilateral!(RadialTuberosity, "radius", |s| add(rad_pt(s, 0.18), [0.0, 0.0, 0.010 * h]));
        bilateral!(UlnarTuberosity, "ulna", |s| add(uln_pt(s, 0.22), [0.0, 0.0, 0.010 * h]));
        bilateral!(RadiusMidShaft, "radius", |s| add(rad_pt(s, 0.50), [0.0, 0.0, 0.010 * h]));
        bilateral!(RadialStyloid, "radius", |s| add(m.radius_tail(s), [s * 0.002 * h, 0.004 * h, 0.004 * h]));
        bilateral!(WristDorsal, "radius", |s| add(m.wrist_center(s), [0.0, 0.014 * h, 0.0]));
        bilateral!(HandDorsalMid, "carpal_distal", |s| [s * (m.wrist_x + 0.40 * m.hand_len), m.shoulder_y + 0.013 * h, m.arm_z()]);
        bilateral!(Metacarpal2Base, "metacarpal_2", |s| [s * (m.wrist_x + 0.24 * m.hand_len), m.shoulder_y - 0.012 * h, m.arm_z() + 0.020 * h]);
        bilateral!(Metacarpal3DorsalBase, "metacarpal_3", |s| [s * (m.wrist_x + 0.30 * m.hand_len), m.shoulder_y + 0.011 * h, m.arm_z() + 0.008 * h]);

        // Lower limb.
        bilateral!(AnteriorInferiorIliacSpine, "ilium", |s| [s * 0.078 * h, 0.548 * h, 0.048 * h]);
        bilateral!(GreaterTrochanter, "femur", |s| [s * 0.55 * m.dna.pelvis_width_ratio * h, m.hip_y - 0.004 * h, -0.004 * h]);
        bilateral!(GlutealSurfaceIlium, "ilium", |s| [s * 0.072 * h, 0.545 * h, -0.048 * h]);
        bilateral!(LineaAspera, "femur", |s| add(fem_pt(s, 0.60), [0.0, 0.0, -0.018 * h]));
        bilateral!(FemurAnteriorShaft, "femur", |s| add(fem_pt(s, 0.50), [0.0, 0.0, 0.022 * h]));
        bilateral!(FemurLateralShaft, "femur", |s| add(fem_pt(s, 0.55), [s * 0.022 * h, 0.0, -0.004 * h]));
        bilateral!(FemurMedialShaft, "femur", |s| add(fem_pt(s, 0.55), [-s * 0.020 * h, 0.0, -0.004 * h]));
        bilateral!(FemurGlutealTuberosity, "femur", |s| add(fem_pt(s, 0.12), [s * 0.006 * h, 0.0, -0.018 * h]));
        bilateral!(ProximalPosteriorFemur, "femur", |s| add(fem_pt(s, 0.10), [0.0, 0.0, -0.020 * h]));
        bilateral!(FemurMedialCondyle, "femur", |s| add(m.knee_center(s), [-s * 0.020 * h, 0.004 * h, -0.020 * h]));
        bilateral!(FemurLateralCondyle, "femur", |s| add(m.knee_center(s), [s * 0.020 * h, 0.004 * h, -0.020 * h]));
        bilateral!(PatellaBase, "patella", |s| [s * m.knee_x, m.knee_y + 0.022 * h, 0.032 * h]);
        bilateral!(PatellaApex, "patella", |s| [s * m.knee_x, m.knee_y - 0.010 * h, 0.033 * h]);
        bilateral!(TibialTuberosity, "tibia", |s| [s * m.knee_x, m.knee_y - 0.040 * h, 0.030 * h]);
        bilateral!(PesAnserinus, "tibia", |s| [s * (m.knee_x - 0.022 * h), m.knee_y - 0.060 * h, 0.008 * h]);
        bilateral!(MedialTibialCondyle, "tibia", |s| [s * (m.knee_x - 0.024 * h), m.knee_y - 0.004 * h, -0.022 * h]);
        bilateral!(LateralTibialCondyle, "tibia", |s| [s * (m.knee_x + 0.024 * h), m.knee_y - 0.012 * h, 0.016 * h]);
        bilateral!(TibiaLateralShaft, "tibia", |s| add(tib_pt(s, 0.35), [s * 0.012 * h, 0.0, 0.012 * h]));
        bilateral!(TibiaPosteriorProximal, "tibia", |s| [s * m.knee_x, m.knee_y - 0.060 * h, -0.022 * h]);
        bilateral!(FibularHead, "fibula", |s| m.fibula_head(s));
        bilateral!(FibulaLateralShaft, "fibula", |s| add(fib_pt(s, 0.35), [s * 0.006 * h, 0.0, 0.0]));
        bilateral!(FibulaDistalShaft, "fibula", |s| add(fib_pt(s, 0.78), [s * 0.004 * h, 0.0, 0.0]));
        bilateral!(MedialMalleolus, "tibia", |s| m.tibia_tail(s));
        bilateral!(LateralMalleolus, "fibula", |s| m.fibula_tail(s));
        bilateral!(CalcanealTuberosity, "calcaneus", |s| [s * m.ankle_x, 0.036 * h, -0.050 * h]);
        bilateral!(MedialCuneiform, "cuneiform_medial", |s| [s * (m.ankle_x - 0.018 * h), 0.030 * h, 0.050 * h]);
        bilateral!(FirstMetatarsalBase, "metatarsal_1", |s| [s * (m.ankle_x - 0.027 * h), 0.028 * h, 0.054 * h]);
        bilateral!(FifthMetatarsalBase, "metatarsal_5", |s| [s * (m.ankle_x + 0.031 * h), 0.028 * h, 0.054 * h]);
        bilateral!(ToesDistalDorsal, "toe_phalanx_distal_2", |s| [s * m.ankle_x, 0.022 * h, 0.100 * h]);
        bilateral!(FootDorsalMid, "cuneiform_intermediate", |s| [s * m.ankle_x, 0.036 * h, 0.060 * h]);
    }

    // All 79 kinds must be present for every side that should exist.
    for (i, def) in crate::landmarks::LANDMARK_DEFS.iter().enumerate() {
        let ok = if def.bilateral {
            lookup[i * 3] != u32::MAX && lookup[i * 3 + 1] != u32::MAX
        } else {
            lookup[i * 3 + 2] != u32::MAX
        };
        if !ok {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: landmark kind {:?} was not generated",
                def.id
            )));
        }
    }

    Ok(SkeletonBuild {
        bones,
        bone_rest_matrices: rest,
        bone_inverse_bind: inv,
        bone_names,
        landmarks,
        landmark_lookup: lookup,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids() -> Vec<&'static str> {
        vec!["root", "humerus.L", "radius.R", "femur.L", "skull", "patella.L"]
    }

    #[test]
    fn default_skeleton_is_complete_and_landmarks_unique() {
        let dna = AnatomyDna::default();
        let m = Metrics::new(&dna);
        let sk = build_skeleton(&m).unwrap();
        assert!(sk.bones.len() > 200, "bone count {}", sk.bones.len());
        assert_eq!(sk.landmarks.len(), 153);
        assert_eq!(sk.landmark_lookup.len(), 79 * 3);
        for name in ids() {
            assert!(sk.bone_id(name).is_some(), "missing {name}");
        }
        let mut owner = vec![usize::MAX; sk.bones.len()];
        for (i, b) in sk.bones.iter().enumerate() {
            assert!(b.length_m > 0.0 && b.radius_m > 0.0);
            if b.parent != NO_PARENT {
                let p = b.parent as usize;
                assert!(p < i, "parents must come before children");
                // no cycles: parents always earlier by construction
                let mut cursor = p;
                let mut hops = 0;
                while sk.bones[cursor].parent != NO_PARENT {
                    cursor = sk.bones[cursor].parent as usize;
                    hops += 1;
                    assert!(hops <= i + 1);
                }
                owner[i] = p;
            }
        }
        let roots = sk.bones.iter().filter(|b| b.parent == NO_PARENT).count();
        assert_eq!(roots, 1);
    }

    #[test]
    fn frames_are_orthonormal_and_inverse_binds_match() {
        let dna = AnatomyDna::default();
        let m = Metrics::new(&dna);
        let sk = build_skeleton(&m).unwrap();
        for (i, r) in sk.bone_rest_matrices.iter().enumerate() {
            let inv = &sk.bone_inverse_bind[i];
            let prod = mat4_mul(r, inv);
            for (k, v) in prod.iter().enumerate() {
                let expect = if k % 5 == 0 { 1.0 } else { 0.0 };
                assert!((v - expect).abs() < 2e-5, "bone {i} rest*inv[{k}] = {v}");
            }
            // translation of rest frame equals bone head
            let b = &sk.bones[i];
            for c in 0..3 {
                assert!((r[c * 4 + 3] - b.head[c]).abs() < 1e-6);
                assert!((sk.bones[i].length_m - dist(from4(b.head), from4(b.tail))).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn limb_lengths_follow_dna() {
        let mut dna = AnatomyDna::default();
        dna.stature_m = 1.90;
        dna.arm_span_ratio = 1.05;
        let m = Metrics::new(&dna);
        // fingertips reach ~ half the total span from the midline
        let tip = m.wrist_x + m.hand_len;
        assert!((tip - 0.5 * dna.arm_span_ratio * dna.stature_m).abs() < 1e-4);
        assert!((m.hip_y - dna.leg_ratio * dna.stature_m).abs() < 1e-4);
        assert!((m.elbow_x - (m.glenohumeral_x + m.humerus_len)).abs() < 1e-5);
    }
}
