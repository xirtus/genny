// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Puts the motion skeleton's pose on another body, every frame.
//!
//! The motion clips have their own skeleton; a game person has theirs, with
//! other bone lengths, more vertebrae and real feet. [`BodyDriver`] copies
//! how far each source joint turned from its T-pose, places the hips by leg
//! length, and solves each leg so that the ankle stands exactly where the
//! motion's (already locked) foot stands and no sole goes under the floor.
//! Last come the limits of [`crate::joints`]: an ankle that would bend too far
//! tips the foot over its ball instead.
//!
//! This is the live, per-frame path. Whole-clip retargeting with a report
//! lives in Polymour (`foreplay-polyamour::kinefx_retarget`).
//!
//! Both skeletons must rest in a T-pose, face +Z, with +Y up and +X the
//! character's left.

use crate::comfort::Body;
use crate::joints::{Ankle, FOLDED, hold_arm, hold_foot, hold_leg, hold_toes};
use crate::skeleton::{Globals, Leg, Rig, Skeleton};
use bevy_math::{Quat, Vec3};

/// One bone of the body being driven, at rest.
#[derive(Clone, Debug)]
pub struct BodyBone {
    pub name: String,
    pub parent: Option<usize>,
    /// Joint position at rest, metres, floor at y = 0.
    pub head: Vec3,
    pub tail: Vec3,
}

/// How one body bone follows the source skeleton.
#[derive(Clone, Copy, Debug)]
struct Link {
    /// Source joints and the blend between them (vertebrae sit in between).
    a: usize,
    b: usize,
    t: f32,
    /// Turns the body bone's rest direction onto the source bone's.
    align: Quat,
}

#[derive(Clone, Copy, Debug)]
struct BodyLeg {
    thigh: usize,
    shin: usize,
    foot: usize,
    toes: Option<usize>,
    /// Points on the sole at rest (y = 0): heel, ball, toe tip.
    sole: [Vec3; 3],
}

/// Upper arm, forearm (both bones) and wrist, with the source's wrist joint.
#[derive(Clone, Copy, Debug)]
struct BodyArm {
    upper: usize,
    fore: usize,
    twin: Option<usize>,
    hand: usize,
    src_hand: usize,
}

/// Bone names of the driven body.
pub struct BodyNames<'a> {
    /// (body bone, source joints to blend, blend 0..1).
    pub spine: &'a [(&'a str, &'a str, &'a str, f32)],
    /// (body bone stem, source joint stem, source child stem), per side.
    /// The child gives the source bone's rest direction; empty = keep.
    pub limbs: &'a [(&'a str, &'a str, &'a str)],
    /// Thigh, shin, foot, toes, heel bone: body stems.
    pub leg: [&'a str; 5],
    /// Upper arm, forearm, the forearm's second bone, hand: body stems.
    pub arm: [&'a str; 4],
    /// The middle finger's first bone: a hand in line with its forearm points
    /// there from the wrist. Empty = the hand rests in line already.
    pub knuckle: &'a str,
    /// Side suffixes of the body: left, right.
    pub sides: [&'a str; 2],
}

/// Genny's anatomy skeleton (`foreplay-anatomy`), driven by Motifect / SOMA
/// style joint names.
pub const GENNY: BodyNames<'static> = BodyNames {
    spine: &[
        ("sacrum", "Hips", "Hips", 0.0),
        ("lumbar_5", "Hips", "Spine1", 0.4),
        ("lumbar_4", "Hips", "Spine1", 0.8),
        ("lumbar_3", "Spine1", "Spine2", 0.2),
        ("lumbar_2", "Spine1", "Spine2", 0.5),
        ("lumbar_1", "Spine1", "Spine2", 0.8),
        ("thoracic_12", "Spine2", "Chest", 0.2),
        ("thoracic_11", "Spine2", "Chest", 0.4),
        ("thoracic_10", "Spine2", "Chest", 0.7),
        ("thoracic_9", "Chest", "Chest", 0.0),
        ("cervical_7", "Chest", "Neck1", 0.5),
        ("cervical_5", "Neck1", "Neck2", 0.5),
        ("cervical_3", "Neck2", "Head", 0.5),
        ("skull", "Head", "Head", 0.0),
    ],
    limbs: &[
        ("clavicle", "Shoulder", ""),
        ("humerus", "Arm", "ForeArm"),
        ("ulna", "ForeArm", "Hand"),
        ("radius", "ForeArm", "Hand"),
        ("carpal_proximal", "Hand", ""),
        ("femur", "Leg", "Shin"),
        ("tibia", "Shin", "Foot"),
        ("talus", "Foot", ""),
        ("toe_phalanx_proximal_3", "ToeBase", ""),
    ],
    leg: ["femur", "tibia", "talus", "toe_phalanx_proximal_3", "calcaneus"],
    arm: ["humerus", "ulna", "radius", "carpal_proximal"],
    knuckle: "finger_proximal_3",
    sides: [".L", ".R"],
};

/// A pose for the driven body.
#[derive(Clone, Debug, Default)]
pub struct BodyPose {
    /// Translation of the whole body from rest, metres.
    pub root: Vec3,
    /// Turn of each bone about its rest joint, in rest world axes, on top
    /// of its parent's (Genny's `PoseSpec` convention).
    pub local: Vec<Quat>,
    /// World turn from rest of each bone.
    pub world: Vec<Quat>,
    /// World joint positions.
    pub pos: Vec<Vec3>,
}

impl BodyPose {
    /// `(bone index, unit axis, degrees)` for every bone that turns.
    pub fn turns(&self) -> impl Iterator<Item = (usize, Vec3, f32)> + '_ {
        self.local.iter().enumerate().filter_map(|(i, q)| {
            let q = if q.w < 0.0 { -*q } else { *q };
            let (axis, angle) = q.to_axis_angle();
            (angle > 1e-5).then_some((i, axis, angle.to_degrees()))
        })
    }
}

/// Drives one body from the motion skeleton.
pub struct BodyDriver {
    pub bones: Vec<BodyBone>,
    links: Vec<Option<Link>>,
    legs: [BodyLeg; 2],
    arms: Vec<BodyArm>,
    /// The source's arms: what they hang on, then shoulder, elbow and wrist.
    src_arms: [Option<(usize, [usize; 3])>; 2],
    /// The source's joints with what they do in comfort, and who helps whom.
    comfort: Body,
    helpers: Vec<Helper>,
    src: Rig,
    /// Source ankle to the ball of the foot, about which it rolls, at rest.
    src_ball: [Vec3; 2],
    /// Body leg length / source leg length. Scale the motion database by
    /// this (see [`Skeleton::scaled`]) so strides fit the body.
    pub leg_ratio: f32,
    src_ankle: f32,
    /// Smoothed sole correction per foot, metres.
    sole_fix: [f32; 2],
    /// Heels raised for reach, radians.
    heel_up: [f32; 2],
    hips_drop: f32,
    order: Vec<usize>,
}

/// The foot's turn that raises the heel by `angle` over the ball, which lies
/// at `ball` from the ankle.
pub fn heel_turn(ball: Vec3, angle: f32) -> Quat {
    let ahead = Vec3::new(ball.x, 0.0, ball.z).normalize_or(Vec3::Z);
    Quat::from_axis_angle(Vec3::Y.cross(ahead), angle)
}

/// How far (radians) the heel of a planted foot must come up over the ball for
/// a leg of length `reach` from `hip` to get to it: 0 when it does already or
/// when raising the heel does not help, as for a foot out in front.
pub fn heel_up(hip: Vec3, ankle: Vec3, ball: Vec3, reach: f32) -> f32 {
    const MOST: f32 = 0.7;
    let far = |angle: f32| (ankle + ball - heel_turn(ball, angle) * ball).distance(hip) - reach;
    if far(0.0) <= 0.0 || far(0.05) >= far(0.0) {
        return 0.0;
    }
    if far(MOST) > 0.0 {
        return MOST;
    }
    let (mut low, mut high) = (0.0, MOST);
    for _ in 0..12 {
        let mid = 0.5 * (low + high);
        if far(mid) > 0.0 { low = mid } else { high = mid }
    }
    high
}

/// A limb and who shares its work.
#[derive(Clone, Debug)]
struct Helper {
    /// The joints that may hurt, and all that turn for them, top first.
    limb: Vec<usize>,
    chain: Vec<usize>,
    /// Hand or foot, which stays in its place.
    tip: usize,
    /// Joints that keep their own turn whatever carries them.
    keep: Vec<usize>,
    /// The joints of the back that level the chest again when the pelvis has
    /// tilted for a leg.
    back: Vec<usize>,
}

/// How much of a pelvis' tilt the back takes out again; with the rest the
/// chest leans away from a high leg, as it does for balance.
const UPRIGHT: f32 = 0.7;

/// Arms are helped by the collar bone, the back and the pelvis over standing
/// feet, legs by the pelvis.
fn helpers(src: &Skeleton, comfort: &Body, rig: &Rig) -> Vec<Helper> {
    let f = |n: &str| src.find(&[n]);
    let head = f("Head");
    let chest = f("LeftShoulder").and_then(|s| src.parents[s]);
    let back: Vec<usize> = chest.map_or(vec![], |c| comfort.chain(rig.hips, c).into_iter().skip(1).chain([c]).collect());
    let mut out = vec![];
    for (w, leg) in ["Left", "Right"].into_iter().zip(&rig.legs) {
        let j = |n: &str| f(&format!("{w}{n}"));
        if let (Some(head), Some(arm), Some(fore), Some(hand)) = (head, j("Arm"), j("ForeArm"), j("Hand")) {
            out.push(Helper { limb: vec![arm, fore], chain: comfort.chain(rig.hips, hand), tip: hand, keep: vec![head, hand, rig.legs[0].ankle, rig.legs[1].ankle], back: vec![] });
        }
        let Some(head) = head else { continue };
        let keep = vec![head, leg.ankle];
        out.push(Helper { limb: vec![leg.hip], chain: vec![rig.hips, leg.hip, leg.knee], tip: leg.ankle, keep, back: back.clone() });
    }
    out
}

impl BodyDriver {
    /// `None` when either skeleton misses a needed joint.
    pub fn new(src: &Skeleton, names: &BodyNames, bones: Vec<BodyBone>) -> Option<Self> {
        let rig = Rig::detect(src)?;
        let find = |n: &str| bones.iter().position(|b| b.name == n);
        let sf = |n: &str| src.find(&[n]);
        let mut links = vec![None; bones.len()];
        for (bone, a, b, t) in names.spine {
            if let (Some(i), Some(a), Some(b)) = (find(bone), sf(a), sf(b)) {
                links[i] = Some(Link { a, b, t: *t, align: Quat::IDENTITY });
            }
        }
        let mut legs = Vec::new();
        let mut arms = Vec::new();
        for (side, word) in names.sides.iter().zip(["Left", "Right"]) {
            let part = |stem: &str| find(&format!("{stem}{side}"));
            for (stem, joint, child) in names.limbs {
                let (Some(i), Some(j)) = (part(stem), sf(&format!("{word}{joint}"))) else { continue };
                let align = match sf(&format!("{word}{child}")) {
                    Some(c) if !child.is_empty() => {
                        Quat::from_rotation_arc((bones[i].tail - bones[i].head).normalize(), src.offsets[c].normalize())
                    }
                    _ => Quat::IDENTITY,
                };
                links[i] = Some(Link { a: j, b: j, t: 0.0, align });
            }
            let [upper, fore, twin, hand] = names.arm;
            if let (Some(upper), Some(fore), Some(hand), Some(src_hand)) = (part(upper), part(fore), part(hand), sf(&format!("{word}Hand"))) {
                // Both forearm bones follow the line from elbow to wrist.
                let line = (bones[hand].head - bones[upper].tail).normalize_or(Vec3::X);
                for i in [Some(fore), part(twin)].into_iter().flatten() {
                    if let Some(l) = links[i].as_mut() {
                        l.align = Quat::from_rotation_arc(line, src.offsets[src_hand].normalize());
                    }
                }
                // Bodies are scanned with the hand cocked toward the thumb;
                // in line with the forearm is where a wrist rests.
                if let (Some(l), Some(k)) = (links[hand].as_mut(), part(names.knuckle)) {
                    let palm = (bones[k].head - bones[hand].head).normalize_or(line);
                    l.align = Quat::from_rotation_arc(palm, src.offsets[src_hand].normalize());
                }
                arms.push(BodyArm { upper, fore, twin: part(twin), hand, src_hand });
            }
            let [thigh, shin, foot, toes, heel] = names.leg;
            let (thigh, shin, foot, toes, heel) = (part(thigh)?, part(shin)?, part(foot)?, part(toes), part(heel)?);
            let flat = |p: Vec3| Vec3::new(p.x, 0.0, p.z);
            let ball = toes.map_or(bones[foot].head + Vec3::Z * 0.13, |t| bones[t].head);
            // The shin's line runs knee to ankle joint, wherever its tail is.
            let shin_dir = (bones[foot].head - bones[shin].head).normalize();
            if let (Some(l), Some(c)) = (links[shin].as_mut(), sf(&format!("{word}Foot"))) {
                l.align = Quat::from_rotation_arc(shin_dir, src.offsets[c].normalize());
            }
            legs.push(BodyLeg {
                thigh,
                shin,
                foot,
                toes,
                sole: [flat(bones[heel].tail), flat(ball), flat(ball) + Vec3::Z * 0.04],
            });
        }
        let legs: [BodyLeg; 2] = legs.try_into().ok()?;
        let body_leg = |l: &BodyLeg| (bones[l.shin].head - bones[l.thigh].head).length() + (bones[l.foot].head - bones[l.shin].head).length();
        let src_leg = src.offsets[rig.legs[0].knee].length() + src.offsets[rig.legs[0].ankle].length();
        // Parents first.
        let mut order: Vec<usize> = Vec::with_capacity(bones.len());
        let mut placed = vec![false; bones.len()];
        while order.len() < bones.len() {
            let before = order.len();
            for i in 0..bones.len() {
                if !placed[i] && bones[i].parent.is_none_or(|p| placed[p]) {
                    placed[i] = true;
                    order.push(i);
                }
            }
            if order.len() == before {
                return None;
            }
        }
        // Rest ankle height of the source: ankle to toe end, plus skin.
        let src_ankle = {
            let l = rig.legs[0];
            let end = src.parents.iter().position(|p| *p == Some(l.toe)).map_or(0.0, |e| src.offsets[e].y);
            -(src.offsets[l.toe].y + end)
        };
        let comfort = Body::human(src);
        Some(Self {
            leg_ratio: body_leg(&legs[0]) / src_leg,
            src_ankle,
            src_ball: rig.legs.map(|l| src.offsets[l.toe]),
            src_arms: ["Left", "Right"].map(|w| {
                let [arm, fore, hand] = ["Arm", "ForeArm", "Hand"].map(|j| sf(&format!("{w}{j}")));
                Some((src.parents[arm?]?, [arm?, fore?, hand?]))
            }),
            helpers: helpers(src, &comfort, &rig),
            comfort,
            arms,
            bones,
            links,
            legs,
            src: rig,
            sole_fix: [0.0; 2],
            hips_drop: 0.0,
            heel_up: [0.0; 2],
            order,
        })
    }

    /// The same driver without the rest of the body helping a limb that
    /// hurts, to compare with.
    #[must_use]
    pub fn alone(mut self) -> Self {
        self.helpers.clear();
        self
    }

    /// The driven body's legs, as bone indices.
    pub fn legs(&self) -> [Leg; 2] {
        self.legs.map(|l| Leg { hip: l.thigh, knee: l.shin, ankle: l.foot, toe: l.toes.unwrap_or(l.foot) })
    }

    fn fk(&self, pose: &mut BodyPose) {
        for &i in &self.order {
            let b = &self.bones[i];
            pose.pos[i] = match b.parent {
                Some(p) => pose.pos[p] + pose.world[p] * (b.head - self.bones[p].head),
                None => pose.root + b.head,
            };
        }
    }

    /// Follow the source pose `g`. `floor` is the source's floor height,
    /// `contact` which feet stand, `dt` the frame time.
    pub fn drive(&mut self, g: &Globals, contact: [bool; 2], floor: f32, dt: f32, pose: &mut BodyPose) {
        let eased = self.copy_turns(g, pose);
        // Hips: the middle of the hip joints, height by leg length.
        let mid = (eased.pos[self.src.legs[0].hip] + eased.pos[self.src.legs[1].hip]) * 0.5;
        let ankle_rest = self.bones[self.legs[0].foot].head.y;
        let want = Vec3::new(mid.x, ankle_rest + (mid.y - floor - self.src_ankle) * self.leg_ratio.min(1.0) , mid.z);
        pose.root = Vec3::ZERO;
        self.fk(pose);
        let have = (pose.pos[self.legs[0].thigh] + pose.pos[self.legs[1].thigh]) * 0.5;
        pose.root = want - have;
        self.fk(pose);

        // Where each ankle must be, with the sole on or above the floor.
        let mut targets = [Vec3::ZERO; 2];
        let blend = 1.0 - (-dt * std::f32::consts::LN_2 / 0.03).exp();
        for k in 0..2 {
            let (leg, src) = (self.legs[k], self.src.legs[k]);
            let a = g.pos[src.ankle];
            let mut t = Vec3::new(a.x, ankle_rest + (a.y - floor - self.src_ankle), a.z);
            let foot = self.bones[leg.foot].head;
            let (qf, qt) = (pose.world[leg.foot], leg.toes.map_or(pose.world[leg.foot], |i| pose.world[i]));
            let ball = qf * (leg.sole[1] - foot);
            let low = [qf * (leg.sole[0] - foot), ball, ball + qt * (leg.sole[2] - leg.sole[1])].iter().map(|p| t.y + p.y).fold(f32::INFINITY, f32::min);
            let goal = if contact[k] { -low } else { (-low).max(0.0) };
            self.sole_fix[k] += (goal - self.sole_fix[k]) * blend;
            // Never under the floor, even while the correction is easing.
            t.y += self.sole_fix[k].max(-low);
            targets[k] = t;
        }
        // A standing foot left behind out of reach comes up on its ball.
        for k in 0..2 {
            let leg = self.legs[k];
            let (l1, l2) = self.lengths(leg);
            let ball = pose.world[leg.foot] * (leg.sole[1] - self.bones[leg.foot].head);
            let heel_up = if contact[k] { heel_up(pose.pos[leg.thigh], targets[k], ball, (l1 + l2) * 0.985) } else { 0.0 };
            // Quick, but no faster than a push-off.
            let was = self.heel_up[k];
            self.heel_up[k] = heel_up.max(was * (1.0 - blend)).min(was + 6.0 * dt);
            let turn = heel_turn(ball, self.heel_up[k]);
            targets[k] += ball - turn * ball;
            pose.world[leg.foot] = (turn * pose.world[leg.foot]).normalize();
        }
        // Lower the hips when a standing leg still cannot reach.
        let mut drop: f32 = 0.0;
        for k in 0..2 {
            let leg = self.legs[k];
            let (l1, l2) = self.lengths(leg);
            let reach = (l1 + l2) * 0.998;
            let d = targets[k] - pose.pos[leg.thigh];
            let flat = Vec3::new(d.x, 0.0, d.z).length();
            if contact[k] && d.length() > reach && flat < reach {
                drop = drop.max(-d.y - (reach * reach - flat * flat).sqrt());
            }
        }
        self.hips_drop += (drop.min(0.15) - self.hips_drop) * blend;
        pose.root.y -= self.hips_drop;
        self.fk(pose);
        for k in 0..2 {
            self.solve_leg(self.legs[k], targets[k], pose);
        }
        self.finish(pose);
    }

    /// Follow the source pose `g` exactly where it is: no floor, so it also
    /// fits slopes, water, walls and the air. The balls of the feet go where
    /// the source has them; so do the wrists with `hands` at 1 (holding on to
    /// something), at 0 the arms only turn the same way. Legs should be as
    /// long as the source's (`leg_ratio` near 1).
    pub fn copy(&self, g: &Globals, hands: f32, pose: &mut BodyPose) {
        let eased = self.copy_turns(g, pose);
        let mid = (eased.pos[self.src.legs[0].hip] + eased.pos[self.src.legs[1].hip]) * 0.5;
        let lift = self.bones[self.legs[0].foot].head.y - self.src_ankle;
        pose.root = Vec3::ZERO;
        self.fk(pose);
        let have = (pose.pos[self.legs[0].thigh] + pose.pos[self.legs[1].thigh]) * 0.5;
        pose.root = mid + eased.rot[self.src.hips] * Vec3::Y * lift - have;
        self.fk(pose);
        for k in 0..2 {
            let leg = self.legs[k];
            let ankle = self.src.legs[k].ankle;
            let ball = g.pos[ankle] + g.rot[ankle] * self.src_ball[k];
            // The same height over the sole, so both roll alike.
            let over = Vec3::Y * (self.src_ankle + self.src_ball[k].y);
            let target = ball - pose.world[leg.foot] * (leg.sole[1] + over - self.bones[leg.foot].head);
            self.solve_leg(leg, target, pose);
        }
        self.fk(pose);
        for arm in self.arms.iter().filter(|_| hands > 0.0) {
            self.solve_arm(*arm, pose.pos[arm.hand].lerp(g.pos[arm.src_hand], hands), pose);
        }
        self.finish(pose);
    }

    /// `pose` seen from a frame that stands at `at`, turned by `turn`.
    pub fn seen_from(&self, at: Vec3, turn: Quat, pose: &mut BodyPose) {
        let back = turn.inverse();
        for &i in &self.order {
            pose.world[i] = (back * pose.world[i]).normalize();
            if self.bones[i].parent.is_none() {
                pose.root = back * (pose.pos[i] - at) - self.bones[i].head;
            }
        }
        self.finish(pose);
    }

    /// Part of the way (`0..1`) from `pose` to another pose of the same body.
    pub fn mix(&self, to: &BodyPose, share: f32, pose: &mut BodyPose) {
        pose.root = pose.root.lerp(to.root, share);
        for (a, b) in pose.world.iter_mut().zip(&to.world) {
            *a = a.slerp(*b, share);
        }
        self.finish(pose);
    }

    /// Turns every bone the way its source joints turned, as far as a
    /// person's joints go. Returns the source pose with the pain taken out:
    /// what a shoulder or a hip cannot do in comfort, collar bone, back and
    /// pelvis do with it, and the hand or foot stays where it was asked.
    fn copy_turns(&self, g: &Globals, pose: &mut BodyPose) -> Globals {
        let n = self.bones.len();
        pose.local.resize(n, Quat::IDENTITY);
        pose.world.resize(n, Quat::IDENTITY);
        pose.pos.resize(n, Vec3::ZERO);
        let mut eased = g.clone();
        for h in &self.helpers {
            // A limb in comfort is left exactly as it is.
            if h.limb.iter().any(|j| self.comfort.pain(g, *j) > 0.0) {
                let was = eased.rot[self.src.hips];
                self.comfort.reach(&mut eased, &h.chain, h.tip, g.pos[h.tip], &h.keep);
                // The back bends over a tilted pelvis, a little in each joint,
                // and the chest stays nearly upright.
                let level = was * eased.rot[self.src.hips].inverse();
                for j in &h.back {
                    let part = Quat::IDENTITY.slerp(level, UPRIGHT / h.back.len() as f32);
                    self.comfort.spin(&mut eased, *j, part);
                }
                // The eyes stay on what they looked at.
                if let Some(head) = h.keep.first().filter(|_| !h.back.is_empty()) {
                    let q = Quat::IDENTITY.slerp(g.rot[*head] * eased.rot[*head].inverse(), 0.8);
                    self.comfort.spin(&mut eased, *head, q);
                }
            }
        }
        let rot = &mut eased.rot;
        for (k, left) in [(0, true), (1, false)] {
            if let Some((parent, arm)) = self.src_arms[k] {
                hold_arm(rot, parent, arm, left);
            }
            hold_leg(rot, self.src.hips, [self.src.legs[k].hip, self.src.legs[k].knee], left);
        }
        for &i in &self.order {
            pose.world[i] = match (self.links[i], self.bones[i].parent) {
                (Some(l), _) => rot[l.a].slerp(rot[l.b], l.t) * l.align,
                (None, Some(p)) => pose.world[p],
                // An unlinked root turns with the hips.
                (None, None) => rot[self.src.hips],
            };
        }
        eased
    }

    /// Joint positions and local turns from the world turns.
    fn finish(&self, pose: &mut BodyPose) {
        self.fk(pose);
        for &i in &self.order {
            pose.local[i] = match self.bones[i].parent {
                Some(p) => (pose.world[p].inverse() * pose.world[i]).normalize(),
                None => pose.world[i],
            };
        }
    }

    fn lengths(&self, l: BodyLeg) -> (f32, f32) {
        let (h, k, a) = (self.bones[l.thigh].head, self.bones[l.shin].head, self.bones[l.foot].head);
        ((k - h).length(), (a - k).length())
    }

    /// Thigh and shin reach `target`; the knee keeps bending the way the
    /// motion bends it.
    fn solve_leg(&self, l: BodyLeg, target: Vec3, pose: &mut BodyPose) {
        let at = |i: usize| self.bones[i].head;
        let rest = [at(l.shin) - at(l.thigh), at(l.foot) - at(l.shin)];
        let aim = |to: Vec3, pose: &mut BodyPose| {
            self.solve_limb([l.thigh, l.shin], rest, Vec3::Z, to, FOLDED, pose);
            self.upright(l, pose)
        };
        let shin = aim(target, pose);
        let asked = pose.world[l.foot];
        if let Some(foot) = hold_foot(target, asked, l.sole[1] - at(l.foot), shin, |to| aim(to, pose)) {
            pose.world[l.foot] = foot;
            // The toes stay where they stood.
            if let Some(toes) = l.toes {
                pose.world[toes] = hold_toes(foot, pose.world[toes]);
            }
        }
        self.carry(pose);
    }

    /// The shin's turn from upright: bodies rest with their shins a little
    /// aslant.
    fn upright(&self, l: BodyLeg, pose: &BodyPose) -> Quat {
        let slant = self.links[l.shin].map_or(Quat::IDENTITY, |link| link.align);
        pose.world[l.shin] * slant.inverse()
    }

    /// How far both ankles of a pose are bent, in the order of
    /// [`Self::legs`].
    #[must_use]
    pub fn ankles(&self, pose: &BodyPose) -> [Ankle; 2] {
        self.legs.map(|l| Ankle::of(self.upright(l, pose).inverse() * pose.world[l.foot]))
    }

    /// Upper arm and forearm reach `target`, elbow where the motion has it.
    fn solve_arm(&self, a: BodyArm, target: Vec3, pose: &mut BodyPose) {
        let elbow = self.bones[a.upper].tail;
        let (first, second) = (elbow - self.bones[a.upper].head, self.bones[a.hand].head - elbow);
        // The forearm bones hinge a little beside the elbow's middle, so aim
        // again at what is left.
        let mut aim = target;
        for _ in 0..4 {
            let turn = self.solve_limb([a.upper, a.fore], [first, second], Vec3::NEG_Z, aim, 0.0, pose);
            if let Some(twin) = a.twin {
                pose.world[twin] = (turn * pose.world[twin]).normalize();
            }
            self.carry(pose);
            self.fk(pose);
            aim += target - pose.pos[a.hand];
        }
    }

    /// The bone index of a hand (0 left, 1 right).
    #[must_use]
    pub fn hand(&self, side: usize) -> usize {
        self.arms[side].hand
    }

    /// Where the shoulder joint of an arm (0 left, 1 right) is.
    #[must_use]
    pub fn shoulder(&self, side: usize, pose: &BodyPose) -> Vec3 {
        pose.pos[self.arms[side].upper]
    }

    /// Puts the wrist of an arm (0 left, 1 right) at `wrist` with the hand
    /// turned `hand` from rest. The elbow stays on the side it is on.
    pub fn reach(&self, side: usize, wrist: Vec3, hand: Quat, pose: &mut BodyPose) {
        let arm = self.arms[side];
        pose.world[arm.hand] = hand;
        self.solve_arm(arm, wrist, pose);
        self.finish(pose);
    }

    /// Two bones reach `target`, bending to the side the motion bends them;
    /// `front` is that side at rest, `first` and `second` the bones at rest,
    /// `folded` the angle left between them at the most.
    /// Returns the lower bone's extra turn.
    fn solve_limb(&self, [upper, lower]: [usize; 2], [first, second]: [Vec3; 2], front: Vec3, target: Vec3, folded: f32, pose: &mut BodyPose) -> Quat {
        let (l1, l2) = (first.length(), second.length());
        let hip = pose.pos[upper];
        let d = target - hip;
        let dist = d.length().clamp((l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * folded.cos()).sqrt().max(1e-3), (l1 + l2) * 0.9995);
        let dir = d.normalize_or(Vec3::NEG_Y);
        // Bend side: where the motion's knee is, plus the bone's own front so
        // that a straight limb still has a side.
        let upper_now = pose.world[upper] * first;
        let front = pose.world[upper] * front;
        let side = |v: Vec3| v - dir * v.dot(dir);
        let pole = (side(upper_now) + side(front) * (0.25 * l1)).normalize_or(side(Vec3::Z).normalize_or(Vec3::X));
        let along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist);
        let out = (l1 * l1 - along * along).max(0.0).sqrt();
        let knee = hip + dir * along + pole * out;
        let tip = hip + dir * dist;
        let lower_now = pose.world[lower] * second;
        let turn = |from: Vec3, to: Vec3| Quat::from_rotation_arc(from.normalize(), to.normalize());
        pose.world[upper] = (turn(upper_now, knee - hip) * pose.world[upper]).normalize();
        let lower_turn = turn(lower_now, tip - knee);
        pose.world[lower] = (lower_turn * pose.world[lower]).normalize();
        lower_turn
    }

    /// Unlinked bones (kneecap, small foot and hand bones) turn with their
    /// parent.
    fn carry(&self, pose: &mut BodyPose) {
        for &i in &self.order {
            if self.links[i].is_none() {
                if let Some(p) = self.bones[i].parent {
                    pose.world[i] = pose.world[p];
                }
            }
        }
    }
}
