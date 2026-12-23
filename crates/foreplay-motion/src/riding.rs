// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sitting astride something with bars: motorcycles, scooters, bicycles.
//!
//! Nothing here is a clip. The bike says where the seat, the grips and the
//! pegs or pedals are ([`Perch`]), and the body follows from its own size:
//! the back leans until the hands reach with easy elbows, the pelvis rolls
//! with it, the knees go over the toes and the head stays up and looks where
//! the ride goes. A short rider folds further over a long tank than a tall
//! one, as in life. What the ride does to that body from moment to moment is
//! [`crate::balance`]'s work and comes in as [`Perch::sway`].

use crate::balance::Sway;
use crate::ik::limb;
use crate::joints::{Ankle, Joint, limit, soft_limit};
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};

/// Hip joints above the lowest point of the seated body (m, on the motion
/// skeleton's own size).
const SIT: f32 = 0.085;
/// From the wrist to the middle of what a closed fist holds: along the hand,
/// under the palm, and towards the thumb.
const FIST: Vec3 = Vec3::new(0.080, 0.030, 0.0);
/// Hands reach this share of the arm's length when nothing else asks.
const EASY: f32 = 0.88;
/// The back leans no further than this from upright when seated (rad), nor less.
const FLAT: f32 = 1.12;
const BACK: f32 = -0.16;

/// Where the bike holds the body, in the bike's frame: +Z ahead, +Y up out of
/// the saddle, +X left. Pairs are left, right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Perch {
    /// Lowest point of the body on the seat.
    pub seat: Vec3,
    /// Middle of each grip, and the way it points outwards.
    pub grips: [Vec3; 2],
    pub outward: [Vec3; 2],
    /// Soles under the balls of the feet, and how far the toes point down
    /// (rad).
    pub feet: [Vec3; 2],
    pub toes_down: [f32; 2],
    /// Where each foot would stand on the ground, and how much it does, 0..1.
    pub ground: [Vec3; 2],
    pub on_ground: [f32; 2],
    /// 0 sitting to 1 standing on the pegs or pedals.
    pub standing: f32,
    /// 0 easy to 1 folded up over a bump or before a jump.
    pub crouch: f32,
    /// Chest down out of the wind, 0..1.
    pub tuck: f32,
    /// How far the bike leans, and where the eyes go beside straight ahead
    /// (rad, right positive).
    pub lean: f32,
    pub look: f32,
    /// Thickness of the soles worn (m).
    pub sole: f32,
    /// How the ride moves the body ([`crate::balance::Balance`]).
    pub sway: Sway,
}

impl Default for Perch {
    fn default() -> Self {
        Self {
            seat: Vec3::new(0.0, 0.80, 0.0),
            grips: [Vec3::new(0.35, 1.0, 0.45), Vec3::new(-0.35, 1.0, 0.45)],
            outward: [Vec3::X, Vec3::NEG_X],
            feet: [Vec3::new(0.2, 0.3, 0.1), Vec3::new(-0.2, 0.3, 0.1)],
            toes_down: [0.0; 2],
            ground: [Vec3::new(0.3, 0.0, 0.1), Vec3::new(-0.3, 0.0, 0.1)],
            on_ground: [0.0; 2],
            standing: 0.0,
            crouch: 0.0,
            tuck: 0.0,
            lean: 0.0,
            look: 0.0,
            sole: 0.0,
            sway: Sway::default(),
        }
    }
}

/// The motion skeleton's joints by role.
#[derive(Clone, Copy, Debug)]
struct Joints {
    spine: [usize; 3],
    neck: [usize; 2],
    head: usize,
    crown: usize,
    shoulder: [usize; 2],
    arm: [[usize; 3]; 2],
    leg: [[usize; 3]; 2],
    toe: [usize; 2],
}

/// One body size on two wheels.
#[derive(Clone, Debug)]
pub struct Astride {
    skeleton: Skeleton,
    joints: Joints,
    scale: f32,
    fist: Vec3,
}

/// The trunk before arms and legs reach.
struct Trunk {
    hips: Vec3,
    pelvis: Quat,
    chest: Quat,
}

impl Astride {
    /// For a body whose legs are `scale` times those of
    /// [`own::skeleton`](crate::own::skeleton).
    #[must_use]
    pub fn new(scale: f32) -> Self {
        let skeleton = crate::own::skeleton().scaled(scale);
        let at = |n: &str| skeleton.names.iter().position(|m| m == n).expect("the motion skeleton has this joint");
        let sides = ["Left", "Right"];
        let limbs = |stems: [&str; 3]| sides.map(|s| stems.map(|j| at(&format!("{s}{j}"))));
        let joints = Joints {
            spine: ["Spine1", "Spine2", "Chest"].map(at),
            neck: ["Neck1", "Neck2"].map(at),
            head: at("Head"),
            crown: at("HeadEnd"),
            shoulder: sides.map(|s| at(&format!("{s}Shoulder"))),
            arm: limbs(["Arm", "ForeArm", "Hand"]),
            leg: limbs(["Leg", "Shin", "Foot"]),
            toe: sides.map(|s| at(&format!("{s}ToeBase"))),
        };
        Self { skeleton, joints, scale, fist: FIST * scale }
    }

    /// With this body's own hands: from the wrist to the middle of what a
    /// closed fist holds, along the hand, under the palm, towards the thumb (m).
    #[must_use]
    pub fn with_fist(mut self, fist: Vec3) -> Self {
        self.fist = fist;
        self
    }

    /// The skeleton the pose is for, to build a [`BodyDriver`](crate::body::BodyDriver) on.
    #[must_use]
    pub fn skeleton(&self) -> &Skeleton {
        &self.skeleton
    }

    fn arm_length(&self) -> f32 {
        let [_, fore, hand] = self.joints.arm[0];
        self.skeleton.offsets[fore].length() + self.skeleton.offsets[hand].length()
    }

    fn leg_length(&self) -> f32 {
        let [_, shin, foot] = self.joints.leg[0];
        self.skeleton.offsets[shin].length() + self.skeleton.offsets[foot].length()
    }

    /// Hips and back with the chest `fold` from upright.
    fn trunk(&self, p: &Perch, fold: f32) -> Trunk {
        let k = self.scale;
        // The pelvis rolls with the back, less so on an armchair of a seat.
        let roll = if fold > 0.0 { 0.52 * fold } else { 0.75 * fold };
        // Shoulders stay a little more level than the bike.
        let level = soft_limit(p.lean, 0.10, 0.10) * (0.35 + 0.65 * p.standing);
        let turn = Quat::from_rotation_y(-0.20 * soft_limit(p.look, 0.5, 0.3));
        let pelvis = Sway::turn(p.sway.pelvis) * Quat::from_rotation_z(-0.3 * level) * Quat::from_rotation_x(roll);
        let chest = Sway::turn(p.sway.chest.with_x(0.0)) * Quat::from_rotation_z(-level) * turn * Quat::from_rotation_x(fold);
        let legs = Vec3::Y * self.skeleton.offsets[self.joints.leg[0][0]].y;

        // Seated: the weight moves to the inside of a bend, and to a foot
        // that is down.
        let slip = -0.10 * k * soft_limit(p.lean, 0.5, 0.4) + 0.035 * k * (p.on_ground[0] - p.on_ground[1]);
        let seated = p.seat + Vec3::Y * (SIT * k) + Vec3::new(slip, 0.0, 0.0);
        // Standing: over the feet, knees bent, further down and back when
        // folded up.
        let under = 0.5 * (p.feet[0] + p.feet[1]);
        let tall = self.leg_length() * (0.93 - 0.30 * p.crouch) + 0.08 * k;
        let above = Vec3::new(slip, tall.max(p.seat.y + (SIT + 0.05) * k - under.y), -(0.10 + 0.22 * p.crouch) * k);
        let mut joint = seated.lerp(under + above, p.standing) + p.sway.hips * k;
        // Nobody is thrown further up than the legs are long.
        for foot in p.feet {
            let over = joint.distance(foot + Vec3::Y * (0.09 * k)) - 0.97 * self.leg_length();
            joint.y -= over.max(0.0) * p.standing;
        }
        Trunk { hips: joint - pelvis * legs, pelvis, chest }
    }

    /// The shoulder joints of a trunk.
    fn shoulders(&self, t: &Trunk) -> [Vec3; 2] {
        let sk = &self.skeleton;
        let mut at = t.hips;
        let mut turn = t.pelvis;
        for (j, share) in self.joints.spine.into_iter().zip([0.33, 0.66, 1.0]) {
            at += turn * sk.offsets[j];
            turn = t.pelvis.slerp(t.chest, share);
        }
        [0, 1].map(|i| at + turn * (sk.offsets[self.joints.shoulder[i]] + sk.offsets[self.joints.arm[i][0]]))
    }

    /// The wrist that closes a fist on grip `i`, and the hand's turn, for a
    /// forearm coming from `elbow`.
    fn fist(&self, p: &Perch, i: usize, elbow: Vec3) -> (Vec3, Quat) {
        let out = p.outward[i].normalize_or(if i == 0 { Vec3::X } else { Vec3::NEG_X });
        // Knuckles ahead, square to the grip, in line with the forearm.
        let way = p.grips[i] - elbow;
        let way = (way - out * way.dot(out)).normalize_or(Vec3::Z);
        let side = if i == 0 { 1.0 } else { -1.0 };
        let turn = Quat::from_mat3(&Mat3::from_cols(way * side, (-out).cross(way * side), -out)).normalize();
        (p.grips[i] - turn * self.held(side), turn)
    }

    /// [`Self::fist`] in the frame of a hand on this side.
    fn held(&self, side: f32) -> Vec3 {
        Vec3::new(side * self.fist.x, -self.fist.y, self.fist.z)
    }

    /// How far the back leans for the hands to reach.
    fn fold(&self, p: &Perch) -> f32 {
        let ease = EASY - 0.10 * p.crouch - 0.10 * p.tuck - 0.06 * p.standing;
        let reach = ease * self.arm_length();
        let short = |fold: f32| {
            let s = self.shoulders(&self.trunk(p, fold));
            0.5 * (0..2).map(|i| s[i].distance(self.fist(p, i, s[i] - Vec3::Y * 0.2).0)).sum::<f32>() > reach
        };
        let least = BACK + (0.34 - BACK) * p.standing + 0.35 * p.crouch;
        let least = least.max(0.0) + least.min(0.0) * (1.0 - p.tuck);
        let (mut from, mut to) = (least, FLAT + 0.45 * p.standing);
        if !short(from) {
            return from;
        }
        for _ in 0..14 {
            let mid = 0.5 * (from + to);
            if short(mid) { from = mid } else { to = mid }
        }
        to
    }

    /// The whole body, in the bike's frame.
    #[must_use]
    pub fn pose(&self, p: &Perch) -> Globals {
        let (sk, j) = (&self.skeleton, &self.joints);
        // The hands are reached for calmly; what tips the chest beyond that
        // the elbows take.
        let mut t = self.trunk(p, self.fold(p) + p.sway.chest.x);
        // Too short even so: the hips slide up to the bars.
        let at = self.shoulders(&t);
        let far = [0, 1].map(|i| self.fist(p, i, at[i] - Vec3::Y * 0.2).0 - at[i]);
        for d in far {
            let over = d.length() - 0.97 * self.arm_length();
            t.hips += d.normalize_or_zero() * (0.5 * over.max(0.0) * 1.1);
        }
        let mut g = Globals { pos: vec![Vec3::ZERO; sk.len()], rot: vec![Quat::IDENTITY; sk.len()] };
        g.pos[0] = t.hips;
        g.rot[0] = t.pelvis;
        let set = |g: &mut Globals, i: usize, turn: Quat| {
            let from = sk.parents[i].expect("only the hips have no parent");
            g.pos[i] = g.pos[from] + g.rot[from] * sk.offsets[i];
            g.rot[i] = turn;
        };
        for (i, share) in j.spine.into_iter().zip([0.33, 0.66, 1.0]) {
            set(&mut g, i, t.pelvis.slerp(t.chest, share));
        }

        // Eyes on the road, upright against the lean, as far as a neck goes.
        let level = Quat::from_rotation_z(0.65 * p.lean.clamp(-0.9, 0.9));
        let gaze = level.inverse() * Sway::turn(p.sway.head) * Quat::from_rotation_y(-p.look) * Quat::from_rotation_x(0.08);
        let head = (t.chest * limit(Joint::Neck, true, t.chest.inverse() * gaze)).normalize();
        for (i, share) in [(j.neck[0], 0.35), (j.neck[1], 0.7), (j.head, 1.0), (j.crown, 1.0)] {
            set(&mut g, i, t.chest.slerp(head, share));
        }

        for i in 0..2 {
            let side = if i == 0 { 1.0 } else { -1.0 };
            let [arm, fore, hand] = j.arm[i];
            set(&mut g, j.shoulder[i], t.chest);
            set(&mut g, arm, t.chest);
            // Elbows hang down and out, further out over wide bars.
            let wide = ((p.grips[i].x * side - 0.24 * self.scale) / 0.12).clamp(0.0, 1.0);
            let out = 0.35 + 0.35 * wide + 0.5 * p.standing + 0.3 * p.crouch;
            let pole = t.chest * Vec3::new(side * out, -0.75, -0.45);
            let mut elbow = g.pos[arm] - Vec3::Y * 0.2;
            for _ in 0..4 {
                let (wrist, turn) = self.fist(p, i, elbow);
                limb(sk, &mut g, [arm, fore, hand], wrist, pole);
                g.rot[hand] = turn;
                elbow = g.pos[fore];
            }
            hang(sk, &mut g, hand);
        }

        for i in 0..2 {
            let side = if i == 0 { 1.0 } else { -1.0 };
            let [thigh, shin, foot] = j.leg[i];
            set(&mut g, thigh, t.pelvis);
            let down = p.on_ground[i].clamp(0.0, 1.0);
            // The way to the ground goes round the peg.
            let way = Vec3::new(side * 0.10, 0.03, 0.0) * (4.0 * down * (1.0 - down));
            let ball = p.feet[i].lerp(p.ground[i], down) + way + Vec3::Y * (p.sole + self.sole());
            let tip = p.toes_down[i] * (1.0 - down);
            let splay = Quat::from_rotation_y(side * (0.10 + 0.12 * down));
            let to_ball = sk.offsets[j.toe[i]];
            let ankle_for = |tip: f32| {
                let turn = splay * Quat::from_rotation_x(tip);
                (ball - turn * to_ball, turn)
            };
            // On tiptoe when the leg is too short.
            let most = 0.985 * self.leg_length();
            let short = |tip: f32| ankle_for(tip).0.distance(g.pos[thigh]) > most;
            let mut tip = tip;
            if short(tip) {
                let (mut from, mut to) = (tip, tip.max(0.75));
                for _ in 0..10 {
                    let mid = 0.5 * (from + to);
                    if short(mid) { from = mid } else { to = mid }
                }
                tip = to;
            }
            // Knees over the toes: in along a tank, out on the ground.
            let knee = Vec3::new(side * (0.10 + 0.25 * down + 0.12 * p.standing + 0.55 * p.sway.knees[i]), 0.35, 1.0);
            let mut turn = Quat::IDENTITY;
            for _ in 0..4 {
                let (ankle, now) = ankle_for(tip);
                turn = now;
                limb(sk, &mut g, [thigh, shin, foot], ankle, knee);
                // The heel comes up before the ankle is bent hard.
                let bent = Ankle::of(g.rot[shin].inverse() * turn).up;
                tip += 0.7 * (bent - soft_limit(bent, 0.22, 0.20)).max(0.0);
            }
            g.rot[foot] = turn;
            hang(sk, &mut g, foot);
        }
        g
    }

    /// The ball joint above the sole.
    fn sole(&self) -> f32 {
        0.025 * self.scale
    }
}

/// Puts what hangs on joint `from` where its turn takes it.
fn hang(sk: &Skeleton, g: &mut Globals, from: usize) {
    for i in from + 1..sk.len() {
        let mut up = sk.parents[i];
        while let Some(q) = up.filter(|q| *q > from) {
            up = sk.parents[q];
        }
        if let (Some(p), true) = (sk.parents[i], up == Some(from)) {
            g.pos[i] = g.pos[p] + g.rot[p] * sk.offsets[i];
            g.rot[i] = g.rot[p];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes() -> [Astride; 3] {
        [0.92, 1.0, 1.10].map(Astride::new)
    }

    /// A racer, a long chopper, a dirt bike, a child's-size BMX: hands on the
    /// grips and feet on the pegs for a short, a middling and a tall person.
    #[test]
    fn hands_and_feet_reach_whatever_the_bike() {
        for (name, seat, grip, peg) in [
            ("racer", [0.85, -0.68], [0.27, 0.89, -0.06], [0.205, 0.43, -0.72]),
            ("chopper", [0.67, -0.66], [0.35, 1.31, -0.23], [0.235, 0.30, 0.015]),
            ("dirt", [0.96, -0.40], [0.34, 1.20, 0.03], [0.205, 0.415, -0.42]),
            ("bmx", [0.71, -0.30], [0.31, 0.99, 0.24], [0.128, 0.32, 0.03]),
        ] {
            let both = |v: [f32; 3]| [Vec3::from(v), Vec3::new(-v[0], v[1], v[2])];
            for body in sizes() {
                for standing in [0.0, 0.5, 1.0] {
                    let p = Perch { seat: Vec3::new(0.0, seat[0], seat[1]), grips: both(grip), feet: both(peg), standing, ..Perch::default() };
                    let g = body.pose(&p);
                    for i in 0..2 {
                        let hand = body.joints.arm[i][2];
                        let side = if i == 0 { 1.0 } else { -1.0 };
                        let fist = g.pos[hand] + g.rot[hand] * body.held(side);
                        let gap = fist.distance(p.grips[i]);
                        assert!(gap < 0.02, "{name} {} standing {standing}: hand {gap} m off", body.scale);
                        let ball = g.pos[body.joints.toe[i]] - Vec3::Y * body.sole();
                        let gap = ball.distance(p.feet[i]);
                        assert!(gap < 0.02, "{name} {} standing {standing}: foot {gap} m off", body.scale);
                    }
                }
            }
        }
    }

    /// Going from the saddle to the pedals, into a bend and onto one foot
    /// never makes a joint jump.
    #[test]
    fn nothing_snaps() {
        let body = Astride::new(1.0);
        let at = |t: f32| {
            let s = |a: f32| 0.5 - 0.5 * (t * a).cos();
            let p = Perch { standing: s(3.0), crouch: s(5.0), lean: 0.8 * (t * 2.0).sin(), look: 0.5 * (t * 2.0).sin(), on_ground: [s(1.0), 0.0], ..Perch::default() };
            body.pose(&p)
        };
        let mut was = at(0.0);
        for n in 1..1200 {
            let now = at(n as f32 / 200.0);
            for (j, (a, b)) in was.pos.iter().zip(&now.pos).enumerate() {
                assert!(a.distance(*b) < 0.03, "{} jumps {} m at step {n}", body.skeleton.names[j], a.distance(*b));
            }
            was = now;
        }
    }

    /// Low bars bring the chest down, high ones let it sit up.
    #[test]
    fn the_bars_set_the_back() {
        let body = Astride::new(1.0);
        let lean = |y: f32, z: f32| {
            let p = Perch { grips: [Vec3::new(0.3, y, z), Vec3::new(-0.3, y, z)], ..Perch::default() };
            body.fold(&p)
        };
        assert!(lean(0.88, 0.68) > 0.65, "clip-ons: {}", lean(0.88, 0.68));
        assert!(lean(1.25, 0.42) < 0.15, "tall bars: {}", lean(1.25, 0.42));
    }
}
