// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What a body is made of, one part at a time: single muscles (left and right
//! apart), muscle tone, pads of fat and bones.
//!
//! [`BodyShape`](crate::BodyShape) asks for a measurement and lets everything
//! under it share the work. [`BodyLayers`] is the other way round: it grows
//! one muscle, thickens one pad or lengthens one bone, and the measurements
//! follow. Layers go on after the sliders: bones first, then fat; muscles are
//! grown by Persona (`foreplay_persona::people_bridge`), which knows where
//! each one lies.

use crate::basis::Basis;
use crate::body_shape::{b_normal, dot, ease, limb_joints, mound, normals, plateau, scale_of, sub};
use std::sync::OnceLock;

/// How many muscle groups there are.
pub const MUSCLES: usize = 17;
/// How many fat pads there are.
pub const FAT_PADS: usize = 13;
/// How many bone controls there are.
pub const BONES: usize = 15;

macro_rules! parts {
    ($(#[$doc:meta])* $name:ident, $count:ident, $($(#[$d:meta])* $v:ident = $text:literal),+ $(,)?) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(usize)]
        pub enum $name { $($(#[$d])* $v),+ }

        impl $name {
            /// All of them, in slider order.
            pub const ALL: [$name; $count] = [$($name::$v),+];

            /// Name for menus and files.
            #[must_use]
            pub fn name(self) -> &'static str {
                [$($text),+][self as usize]
            }

            /// The one with this name.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.into_iter().find(|p| p.name() == name)
            }
        }
    };
}

parts! {
    /// A muscle group that can grow or flex by itself.
    Muscle, MUSCLES,
    /// Chest.
    Pecs = "pecs",
    /// Shoulder caps.
    Delts = "delts",
    /// Neck to shoulder and between the shoulder blades.
    Traps = "traps",
    /// Shoulder blade muscles.
    RearShoulder = "rear_shoulder",
    /// The wings of the back.
    Lats = "lats",
    /// Columns along the spine.
    LowerBack = "lower_back",
    /// The six-pack.
    Abs = "abs",
    /// Sides of the waist.
    Obliques = "obliques",
    /// Fingers on the ribs.
    Serratus = "serratus",
    /// Buttocks.
    Glutes = "glutes",
    /// Front of the upper arm.
    Biceps = "biceps",
    /// Back of the upper arm.
    Triceps = "triceps",
    /// Forearm.
    Forearms = "forearm_muscles",
    /// Front of the thigh.
    Quads = "quads",
    /// Inside of the thigh.
    Adductors = "adductors",
    /// Back of the thigh.
    Hamstrings = "hamstrings",
    /// Calf and shin.
    Calves = "calf_muscles",
}

parts! {
    /// A pad of fat under the skin.
    FatPad, FAT_PADS,
    /// Under the chin.
    Chin = "chin_fat",
    /// Back and underside of the upper arm.
    UpperArm = "upper_arm_fat",
    /// Over the chest muscle and into the armpit.
    Chest = "chest_fat",
    /// Upper back, under the shoulder blades.
    Back = "back_fat",
    /// Sides of the waist, over the hip bone.
    Flanks = "flank_fat",
    /// Belly above the navel.
    UpperBelly = "upper_belly_fat",
    /// Belly under the navel.
    LowerBelly = "lower_belly_fat",
    /// Outer hip, over the top of the thigh bone.
    Hips = "hip_fat",
    /// Buttocks.
    Buttocks = "buttock_fat",
    /// Inside of the thigh.
    InnerThigh = "inner_thigh_fat",
    /// Outside of the thigh.
    OuterThigh = "outer_thigh_fat",
    /// Around the knee.
    Knee = "knee_fat",
    /// Calf.
    Calf = "calf_fat",
}

parts! {
    /// A bone, or a set of them, that can be longer, wider or thicker.
    Bone, BONES,
    /// Collarbones: the width of the shoulders.
    Collarbones = "collarbones",
    /// Depth of the ribcage, front to back.
    RibcageDepth = "ribcage_depth",
    /// Width of the ribcage.
    RibcageWidth = "ribcage_width",
    /// Width of the pelvis; the legs move with it.
    Pelvis = "pelvis",
    /// Length of the neck.
    NeckLength = "neck_length",
    /// Upper arm, at the same whole arm (the forearm gives way).
    UpperArm = "upper_arm_bone",
    /// Thigh bone, at the same whole leg (the shin gives way).
    Thigh = "thigh_bone",
    /// Size of the hands.
    Hands = "hands",
    /// Size of the feet.
    Feet = "feet",
    /// Thickness of the elbow.
    Elbows = "elbows",
    /// Thickness of the wrist.
    Wrists = "wrists",
    /// Thickness of the knee.
    Knees = "knees",
    /// Thickness of the ankle.
    Ankles = "ankles",
    /// Collarbones and shoulder joints higher or lower.
    ShoulderHeight = "shoulder_height",
    /// How far forward the hips are carried under the ribs.
    PelvisForward = "pelvis_forward",
}

/// One muscle, fat or bone setting per part, on top of the rest of the
/// recipe. All zero (and tone 1) changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyLayers {
    muscles: [[f32; 2]; MUSCLES],
    fat: [f32; FAT_PADS],
    pub(crate) bones: [f32; BONES],
    /// How firmly muscles show through the skin at rest: 0 = smooth,
    /// 1 = natural for the body fat, 2 = carved.
    pub tone: f32,
    /// Muscle all over, apart from weight: -1 = hardly any, 1 = a
    /// bodybuilder's. The body keeps the mass asked for.
    pub brawn: f32,
    /// Flesh all over, on bones that stay: -1 = skin and bone, 1 = heavy.
    pub flesh: f32,
}

impl Default for BodyLayers {
    fn default() -> Self {
        Self::NONE
    }
}

fn held(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { 0.0 }
}

impl BodyLayers {
    /// Nothing changed.
    pub const NONE: BodyLayers = BodyLayers {
        muscles: [[0.0; 2]; MUSCLES],
        fat: [0.0; FAT_PADS],
        bones: [0.0; BONES],
        tone: 1.0,
        brawn: 0.0,
        flesh: 0.0,
    };

    /// Nothing is changed.
    #[must_use]
    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }

    /// Size of a muscle, left and right: 0 = as the body has it, 1 = clearly
    /// trained, 3 = competition size, -1 = wasted.
    #[must_use]
    pub fn muscle(&self, m: Muscle) -> [f32; 2] {
        self.muscles[m as usize]
    }

    /// Sets a muscle on both sides (-2 to 4).
    pub fn set_muscle(&mut self, m: Muscle, size: f32) {
        self.muscles[m as usize] = [held(size, -2.0, 4.0); 2];
    }

    /// Sets a muscle on one side: 0 = left, 1 = right.
    pub fn set_muscle_side(&mut self, m: Muscle, side: usize, size: f32) {
        self.muscles[m as usize][side.min(1)] = held(size, -2.0, 4.0);
    }

    /// Extra thickness of a fat pad, centimetres.
    #[must_use]
    pub fn fat(&self, pad: FatPad) -> f32 {
        self.fat[pad as usize]
    }

    /// Sets a fat pad's extra thickness, centimetres (-2 to 8).
    pub fn set_fat(&mut self, pad: FatPad, cm: f32) {
        self.fat[pad as usize] = held(cm, -2.0, 8.0);
    }

    /// A bone's setting, in standard deviations.
    #[must_use]
    pub fn bone(&self, b: Bone) -> f32 {
        self.bones[b as usize]
    }

    /// Sets a bone, in standard deviations (-4 to 4).
    pub fn set_bone(&mut self, b: Bone, sd: f32) {
        self.bones[b as usize] = held(sd, -4.0, 4.0);
    }

    /// Sets any part by its name, or `tone`, `brawn` or `flesh`. `false` if there is none.
    pub fn set(&mut self, name: &str, value: f32) -> bool {
        if name == "tone" {
            self.tone = held(value, 0.0, 3.0);
        } else if name == "brawn" {
            self.brawn = held(value, -1.2, 1.5);
        } else if name == "flesh" {
            self.flesh = held(value, -1.2, 1.5);
        } else if let Some(m) = Muscle::from_name(name) {
            self.set_muscle(m, value);
        } else if let Some(p) = FatPad::from_name(name) {
            self.set_fat(p, value);
        } else if let Some(b) = Bone::from_name(name) {
            self.set_bone(b, value);
        } else {
            return false;
        }
        true
    }

    /// These layers plus `t` times the difference `other` makes.
    #[must_use]
    pub fn plus(mut self, other: &BodyLayers, t: f32) -> Self {
        for m in Muscle::ALL {
            for s in 0..2 {
                let v = self.muscles[m as usize][s] + t * other.muscles[m as usize][s];
                self.set_muscle_side(m, s, v);
            }
        }
        for p in FatPad::ALL {
            self.set_fat(p, self.fat(p) + t * other.fat(p));
        }
        for b in Bone::ALL {
            self.set_bone(b, self.bone(b) + t * other.bone(b));
        }
        self.tone = held(self.tone + t * (other.tone - 1.0), 0.0, 3.0);
        self.brawn = held(self.brawn + t * other.brawn, -1.2, 1.5);
        self.flesh = held(self.flesh + t * other.flesh, -1.2, 1.5);
        self
    }

    /// Layers for a named build: muscle sizes (both sides), then fat pads.
    pub(crate) const fn of(muscles: &[(Muscle, f32)], fat: &[(FatPad, f32)], tone: f32) -> Self {
        let mut l = Self::NONE;
        let mut i = 0;
        while i < muscles.len() {
            l.muscles[muscles[i].0 as usize] = [muscles[i].1; 2];
            i += 1;
        }
        i = 0;
        while i < fat.len() {
            l.fat[fat[i].0 as usize] = fat[i].1;
            i += 1;
        }
        l.tone = tone;
        l
    }

    /// Changes the bones, then the fat, of a body in the basis rest pose.
    /// Height stays as it was.
    pub fn apply(&self, skin: &mut [[f32; 3]], joints: &mut [[f32; 3]]) {
        if self.bones.iter().any(|&b| b != 0.0) {
            self.apply_bones(skin, joints);
        }
        if self.fat.iter().any(|&f| f != 0.0) {
            self.apply_fat(skin);
        }
    }

    fn apply_fat(&self, skin: &mut [[f32; 3]]) {
        let n = normals(skin, &Basis::builtin().triangles);
        let k = scale_of(skin);
        let pads = fat_pads();
        for ((p, n), w) in skin.iter_mut().zip(&n).zip(pads) {
            let cm: f32 = w.iter().zip(&self.fat).map(|(w, f)| w * f).sum();
            // Heavy pads hang: they grow down as well as out.
            let hang = 0.12 * cm.max(0.0);
            for a in 0..3 {
                p[a] += 0.01 * k * cm * n[a];
            }
            p[1] -= 0.01 * k * hang;
        }
    }

    fn apply_bones(&self, skin: &mut [[f32; 3]], joints: &mut [[f32; 3]]) {
        let b = Basis::builtin();
        let k = scale_of(skin);
        let limbs = limb_joints();
        let rest = &b.joint_rest;
        let here = joints.to_vec();
        let v = |x: Bone| self.bone(x);
        // Metres (or shares) per standard deviation. GUESS: near the spread
        // of adults of one sex.
        let collar = 0.008 * k * v(Bone::Collarbones);
        let lift = 0.007 * k * v(Bone::ShoulderHeight);
        let pelvis = 0.008 * k * v(Bone::Pelvis);
        let forward = 0.01 * k * v(Bone::PelvisForward);
        let neck = 0.009 * k * v(Bone::NeckLength);
        let (rib_w, rib_d) = (0.035 * v(Bone::RibcageWidth), 0.04 * v(Bone::RibcageDepth));
        let (elbow, knee) = (0.03 * v(Bone::UpperArm), 0.03 * v(Bone::Thigh));
        let (hand, foot) = (0.045 * v(Bone::Hands), 0.04 * v(Bone::Feet));
        let thick = [
            (Bone::Elbows, true, 1),
            (Bone::Wrists, true, 2),
            (Bone::Knees, false, 1),
            (Bone::Ankles, false, 2),
        ]
        .map(|(b, arm, at)| (0.05 * v(b), arm, at));
        let rib_z = 0.5 * (here[limbs.spine][2] + here[limbs.spine][2] + 0.06 * k);
        // `c` = place on the mean body, `p` = here, `arm`, `hand` = shares
        // of arm and hand bones.
        let moved = |c: [f32; 3], p: [f32; 3], arm: f32, hand_w: f32, is_skin: bool| {
            let mut d = [0.0_f32; 3];
            let (ax, s) = (c[0].abs(), if c[0] < 0.0 { -1.0 } else { 1.0 });
            let side = usize::from(c[0] < 0.0);
            let y = c[1];
            let shoulder = arm + (1.0 - arm) * ease(0.03, 0.17, ax) * ease(1.22, 1.40, y);
            d[0] += s * collar * shoulder;
            d[1] += lift * (arm + (1.0 - arm) * ease(0.04, 0.16, ax) * ease(1.28, 1.42, y));
            // The pelvis widens and takes the legs along.
            let legs = (1.0 - arm) * (1.0 - ease(0.93, 1.10, y));
            d[0] += s * pelvis * legs * ease(0.0, 0.07, ax);
            // Carried forward, the hips lean the thighs and the waist.
            d[2] += forward * (1.0 - arm) * ease(0.48, 0.92, y) * (1.0 - ease(0.98, 1.20, y));
            d[1] += neck * (1.0 - arm) * ease(1.44, 1.53, y) * (1.0 - ease(0.12, 0.17, ax));
            let ribs = plateau(1.06, 1.18, 1.32, 1.44, y) * (1.0 - ease(0.0, 0.7, arm));
            d[0] += p[0] * rib_w * ribs;
            d[2] += (p[2] - rib_z) * rib_d * ribs;
            // Elbow and knee slide along their limb.
            let tent = |bones: [usize; 3], share: f32| {
                let (a, m, e) = (rest[bones[0]], rest[bones[1]], rest[bones[2]]);
                let along = |a: [f32; 3], b: [f32; 3]| {
                    let x = sub(b, a);
                    dot(sub(c, a), x) / dot(x, x)
                };
                let t = along(a, m)
                    .clamp(0.0, 1.0)
                    .min(1.0 - along(m, e).clamp(0.0, 1.0));
                let axis = sub(here[bones[2]], here[bones[0]]);
                axis.map(|x| x * share * t)
            };
            if arm > 0.0 {
                let t = tent(limbs.arms[side], elbow);
                (0..3).for_each(|a| d[a] += t[a] * arm);
            }
            let leg = (1.0 - ease(0.05, 0.3, arm)) * (1.0 - ease(0.80, 0.95, y));
            if leg > 0.0 {
                let t = tent(limbs.legs[side], knee);
                (0..3).for_each(|a| d[a] += t[a] * leg);
            }
            // Hands and feet grow about their joint; feet stay on the floor.
            if hand_w > 0.0 {
                let at = here[limbs.arms[side][2]];
                (0..3).for_each(|a| d[a] += (p[a] - at[a]) * hand * hand_w);
            }
            let foot_w = 1.0 - ease(0.05, 0.12, y);
            if foot_w > 0.0 {
                let at = here[limbs.legs[side][2]];
                d[0] += (p[0] - at[0]) * foot * foot_w;
                d[2] += (p[2] - at[2]) * foot * foot_w;
            }
            // Thicker joints (skin only: the joint centre stays).
            if is_skin {
                for (grow, is_arm, at) in thick {
                    let bones = if is_arm {
                        limbs.arms[side]
                    } else {
                        limbs.legs[side]
                    };
                    let w = if is_arm { ease(0.4, 0.9, arm) } else { leg };
                    if grow == 0.0 || w == 0.0 {
                        continue;
                    }
                    let (c0, axis) = (rest[bones[at]], sub(rest[bones[at]], rest[bones[at - 1]]));
                    let len = dot(axis, axis).sqrt();
                    let q = dot(sub(c, c0), axis) / len / 0.065;
                    let r = sub(p, here[bones[at]]);
                    let real = sub(here[bones[at]], here[bones[at - 1]]);
                    let h = dot(r, real) / dot(real, real);
                    let w = w * mound(q * q) * grow;
                    (0..3).for_each(|a| d[a] += (r[a] - real[a] * h) * w);
                }
            }
            d
        };
        let old = skin.iter().fold(f32::MIN, |m, p| m.max(p[1]));
        for (i, p) in skin.iter_mut().enumerate() {
            let d = moved(b.base[i], *p, limbs.arm[i], limbs.hand[i], true);
            (0..3).for_each(|a| p[a] += d[a]);
        }
        for (i, p) in joints.iter_mut().enumerate() {
            let arm = limbs.arm_joint[i].abs();
            let hand = if arm > 0.0 { limbs.hand_joint[i] } else { 0.0 };
            let d = moved(rest[i], *p, arm, hand, false);
            (0..3).for_each(|a| p[a] += d[a]);
        }
        // A longer neck must not make a taller person.
        let new = skin.iter().fold(f32::MIN, |m, p| m.max(p[1]));
        let s = old / new.max(1e-3);
        for p in skin.iter_mut().chain(joints.iter_mut()) {
            *p = p.map(|x| x * s);
        }
    }
}

/// Weight of every fat pad at every vertex, drawn once on the mean body.
pub(crate) fn fat_pads() -> &'static [[f32; FAT_PADS]] {
    static W: OnceLock<Vec<[f32; FAT_PADS]>> = OnceLock::new();
    W.get_or_init(|| {
        let b = Basis::builtin();
        let limbs = limb_joints();
        (0..b.vertex_count())
            .map(|i| {
                let [x, y, z] = b.base[i];
                let n = b_normal(i);
                let (ax, side) = (x.abs(), usize::from(x < 0.0));
                let out = n[0] * if x < 0.0 { -1.0 } else { 1.0 };
                let arm = limbs.arm[i];
                let body = 1.0 - ease(0.0, 0.5, arm);
                let front = ease(-0.15, 0.4, n[2]) * body;
                let rear = ease(-0.15, 0.4, -n[2]) * body;
                let at = |cx: f32, cy: f32, rx: f32, ry: f32| {
                    mound(((ax - cx) / rx).powi(2) + ((y - cy) / ry).powi(2))
                };
                let share = |bones: [usize; 3], from: usize| {
                    let (a, e) = (b.joint_rest[bones[from]], b.joint_rest[bones[from + 1]]);
                    let axis = sub(e, a);
                    dot(sub(b.base[i], a), axis) / dot(axis, axis)
                };
                let is_arm = ease(0.4, 0.9, arm);
                let leg = body * (1.0 - ease(0.80, 0.93, y));
                let thigh = share(limbs.legs[side], 0);
                let shin = share(limbs.legs[side], 1);
                let mut w = [0.0; FAT_PADS];
                let mut put = |p: FatPad, v: f32| w[p as usize] = v;
                put(
                    FatPad::Chin,
                    // The hollow behind the chin, not the chin itself.
                    0.8 * mound((ax / 0.065).powi(2) + ((z - 0.085) / 0.055).powi(2))
                        * plateau(1.44, 1.505, 1.53, 1.555, y)
                        * ease(0.35, -0.35, n[1]),
                );
                put(
                    FatPad::UpperArm,
                    is_arm
                        * plateau(0.0, 0.35, 0.60, 0.98, share(limbs.arms[side], 0))
                        * (0.35 + 0.65 * ease(0.3, -0.5, n[1])),
                );
                put(FatPad::Chest, at(0.095, 1.275, 0.10, 0.09) * front);
                put(FatPad::Back, at(0.09, 1.22, 0.10, 0.11) * rear);
                put(
                    FatPad::Flanks,
                    plateau(0.95, 1.02, 1.06, 1.17, y)
                        * ease(0.05, 0.13, ax)
                        * (0.6 + 0.4 * ease(0.0, 0.7, out))
                        * body,
                );
                put(FatPad::UpperBelly, at(0.0, 1.125, 0.16, 0.10) * front);
                put(FatPad::LowerBelly, at(0.0, 0.985, 0.17, 0.085) * front);
                put(
                    FatPad::Hips,
                    plateau(0.74, 0.85, 0.89, 0.99, y) * ease(0.15, 0.75, out) * body,
                );
                put(
                    FatPad::Buttocks,
                    at(0.078, 0.875, 0.105, 0.115) * rear * (0.3 + 0.7 * ease(0.0, 0.03, ax)),
                );
                put(
                    FatPad::InnerThigh,
                    leg * plateau(0.10, 0.24, 0.42, 0.80, thigh) * ease(-0.05, -0.65, out),
                );
                put(
                    FatPad::OuterThigh,
                    leg * plateau(0.02, 0.25, 0.45, 0.92, thigh) * ease(0.05, 0.65, out),
                );
                put(
                    FatPad::Knee,
                    // Thin places: a step here is well under a centimetre.
                    0.4 * leg
                        * mound(((thigh - 0.94) / 0.24).powi(2))
                        * (0.4 + 0.6 * ease(0.2, -0.5, out)),
                );
                put(
                    FatPad::Calf,
                    0.6 * leg
                        * plateau(0.02, 0.22, 0.42, 0.90, shin)
                        * (0.4 + 0.6 * ease(0.3, -0.4, n[2])),
                );
                w
            })
            .collect()
    })
}
