// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hands that hold things: swords, shovels, handlebars, rails, anything with
//! a handle.
//!
//! The person's own hand is measured once ([`Hand::new`]). For a handle of
//! some thickness, [`Hand::hold`] then lays it in the palm and closes every
//! finger joint by joint until its skin touches. The answer says where the
//! handle runs in the hand, so a tool can be hung there, or the hand moved to
//! a handle that stays where it is ([`Hold::wrist_at`]). Neither way leaves a
//! gap.
//!
//! Answers are in the hand's rest axes: the T-pose, palm down, fingers out
//! sideways, thumb to +Z. Scanned hands lie a good deal askew in those, so
//! the sums are done in axes laid along the hand's own knuckles.

use crate::person::Person;
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_anatomy::pose::{PoseSpec, Side};
use foreplay_motion::duo::Palm;
use foreplay_motion::body::{BodyDriver, BodyPose};
use std::collections::HashMap;

/// The skin gives this much where it is pressed, metres.
const SOFT: f32 = 0.0015;
/// Furthest bend of the knuckle, middle and end joint of a finger, degrees.
const BEND: [f32; 3] = [95.0, 105.0, 75.0];
/// The same for the thumb's last two joints.
const THUMB_BEND: [f32; 2] = [55.0, 75.0];

/// Furthest lean of a handle across the palm, radians.
const MOST_LEAN: f32 = 0.5;

/// A finger: three joints and the skin on each of its three bones.
#[derive(Clone, Debug, Default)]
struct Finger {
    bones: [String; 3],
    joints: [Vec3; 3],
    skin: [Vec<Vec3>; 3],
}

/// One hand of a person, measured from the wrist joint in its own axes: X
/// along the fingers, Z along the knuckles to the thumb.
#[derive(Clone, Debug)]
pub struct Hand {
    /// +1 for the left hand, whose fingers point to +X, -1 for the right.
    s: f32,
    /// From the hand's own axes to the rest axes.
    own: Quat,
    /// Skin of the palm and the back of the hand.
    palm: Vec<Vec3>,
    /// Index to little finger.
    fingers: [Finger; 4],
    thumb: Finger,
}

/// How a hand holds a handle.
#[derive(Clone, Debug)]
pub struct Hold {
    /// A point on the handle's middle line, from the wrist joint: the middle
    /// of the palm.
    pub at: Vec3,
    /// Along the handle, out by the thumb.
    pub along: Vec3,
    /// Turn of each finger bone against the one before it.
    turns: Vec<(String, Quat)>,
}

/// Distance of `p` from the line through `at` along `dir` (unit).
fn off_line(p: Vec3, at: Vec3, dir: Vec3) -> f32 {
    (p - at).reject_from_normalized(dir).length()
}

/// The turn that takes Z to `z` and Y as near `y` as it goes.
fn axes(z: Vec3, y: Vec3) -> Quat {
    let z = z.normalize();
    let y = y.reject_from_normalized(z).normalize_or(z.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z))
}

/// Keeps one point of every 2.5 mm.
fn thin(skin: &mut Vec<Vec3>) {
    let mut seen = std::collections::HashSet::new();
    skin.retain(|p| seen.insert((*p * 400.0).round().as_ivec3()));
}

impl Finger {
    /// Each bone's turn and where its joint is for these joint turns.
    fn chain(&self, turns: [Quat; 3]) -> [(Quat, Vec3); 3] {
        let mut out = [(turns[0], self.joints[0]); 3];
        for k in 1..3 {
            let (q, p) = out[k - 1];
            out[k] = (q * turns[k], p + q * (self.joints[k] - self.joints[k - 1]));
        }
        out
    }

    /// The least of `f` over the skin of the bones from `first` on.
    fn least(&self, turns: [Quat; 3], first: usize, f: impl Fn(Vec3) -> f32) -> f32 {
        let chain = self.chain(turns);
        (first..3)
            .flat_map(|k| self.skin[k].iter().map(move |p| (k, *p)))
            .map(|(k, p)| f(chain[k].1 + chain[k].0 * (p - self.joints[k])))
            .fold(f32::INFINITY, f32::min)
    }

    /// Bends joint `k` by `turn(degrees)` up to `most` until the skin past
    /// it touches: `f` is the room left. Gives the turns back.
    fn close(&self, turns: &mut [Quat; 3], k: usize, most: f32, turn: impl Fn(f32) -> Quat, f: impl Fn(Vec3) -> f32) {
        const STEP: f32 = 5.0;
        let from = turns[k];
        let room = |deg: f32, turns: &mut [Quat; 3]| {
            turns[k] = from * turn(deg);
            self.least(*turns, k, &f)
        };
        let (mut free, mut hit) = (0.0, most + STEP);
        while free < most {
            let next = (free + STEP).min(most);
            if room(next, turns) < 0.0 {
                hit = next;
                break;
            }
            free = next;
        }
        if hit <= most {
            for _ in 0..5 {
                let mid = 0.5 * (free + hit);
                if room(mid, turns) < 0.0 { hit = mid } else { free = mid }
            }
        }
        turns[k] = from * turn(free);
    }
}

impl Hand {
    /// Measures a hand, with the skin that is drawn. `None` when the body
    /// has no finger joints.
    #[must_use]
    pub fn new(person: &Person, side: Side) -> Option<Self> {
        let (s, letter) = match side {
            Side::Left => (1.0, "L"),
            Side::Right => (-1.0, "R"),
        };
        let asset = &person.anatomy;
        let bone = |n: &str| (0..asset.bones().len()).find(|&i| asset.bone_name(i).is_some_and(|b| b == n));
        let wrist_bone = bone(&format!("carpal_proximal.{letter}"))?;
        let head = asset.bones()[wrist_bone].head;
        let wrist = Vec3::new(head[0], head[1], head[2]);
        let joint = |n: &str| {
            let b = bone(n)? as u32;
            let at = person.body.finger_pivots.iter().find(|p| p.bone == b)?.at;
            Some((b, Vec3::from(at) - wrist))
        };
        let mut owner = std::collections::HashMap::new();
        let mut finger = |names: [&str; 3], f: usize| {
            let mut out = Finger { bones: names.map(|n| format!("{n}.{letter}")), ..Finger::default() };
            for k in 0..3 {
                let (b, at) = joint(&out.bones[k])?;
                out.joints[k] = at;
                owner.insert(b, (f, k));
            }
            Some(out)
        };
        let mut fingers = [
            finger(["finger_proximal_2", "finger_middle_2", "finger_distal_2"], 0)?,
            finger(["finger_proximal_3", "finger_middle_3", "finger_distal_3"], 1)?,
            finger(["finger_proximal_4", "finger_middle_4", "finger_distal_4"], 2)?,
            finger(["finger_proximal_5", "finger_middle_5", "finger_distal_5"], 3)?,
        ];
        let mut thumb = finger(["metacarpal_1", "finger_proximal_1", "finger_distal_1"], 4)?;
        let mut palm = Vec::new();
        let mesh = person.mesh(&person.body.rest_positions);
        let used: std::collections::HashSet<u32> = mesh.indices.iter().copied().collect();
        for (i, p) in mesh.positions.iter().enumerate() {
            let p = Vec3::from(*p) - wrist;
            // Past the wrist and not of the other hand.
            if p.x * s < 0.012 || !used.contains(&(i as u32)) {
                continue;
            }
            let v = mesh.source[i] as usize;
            match owner.get(&person.body.bones[v][0]) {
                Some(&(4, k)) => thumb.skin[k].push(p),
                Some(&(f, k)) => fingers[f].skin[k].push(p),
                None => palm.push(p),
            }
        }
        // The roots of the fingers are part of the palm a handle lies on.
        for f in &fingers {
            let reach = 0.4 * (f.joints[1] - f.joints[0]).length();
            palm.extend(f.skin[0].iter().filter(|p| (p.x - f.joints[0].x) * s < reach));
        }
        // The palm lies flat between the fingers and the row of knuckles.
        let out = fingers.iter().map(|f| f.joints[2] - f.joints[0]).sum::<Vec3>() * s;
        let row = fingers[0].joints[0] - fingers[3].joints[0];
        let own = axes(row.reject_from(out), out.cross(row) * -1.0);
        let back = own.inverse();
        for part in fingers.iter_mut().chain([&mut thumb]).flat_map(|f| &mut f.skin).chain([&mut palm]) {
            thin(part);
            part.iter_mut().for_each(|p| *p = back * *p);
        }
        for j in fingers.iter_mut().chain([&mut thumb]).flat_map(|f| &mut f.joints) {
            *j = back * *j;
        }
        Some(Self { s, own, palm, fingers, thumb })
    }

    /// The flat of the hand in the rest axes: for a hand laid on something.
    #[must_use]
    pub fn flat(&self) -> Palm {
        let mut at = 0.7 * self.knuckles();
        let near = self.palm.iter().filter(|p| p.y < at.y && (p.x - at.x).hypot(p.z - at.z) < 0.015);
        let (sum, n) = near.fold((0.0, 0.0), |(sum, n), p| (sum + p.y, n + 1.0));
        at.y = if n > 0.0 { sum / n } else { at.y - 0.015 };
        Palm { at: self.own * at, faces: self.own * Vec3::NEG_Y, fingers: self.own * Vec3::X * self.s }
    }

    /// The lean of a handle that runs `along`, as [`Self::hold`] has it. Past
    /// the furthest that fingers still close on, the wrist has to give.
    fn lean(&self, along: Vec3) -> f32 {
        let v = self.own.inverse() * along;
        (v.x * self.s).atan2(v.z.max(0.05)).clamp(-0.25, MOST_LEAN)
    }

    /// The middle of the four knuckles.
    fn knuckles(&self) -> Vec3 {
        self.fingers.iter().map(|f| f.joints[0]).sum::<Vec3>() * 0.25
    }

    /// Holds a round handle `radius` thick. `tilt` is how far it leans from
    /// square across the palm towards the fingertips on the thumb's side,
    /// radians: 0 for a bar or a ladder, about 0.5 for a sword or a hammer.
    #[must_use]
    pub fn hold(&self, radius: f32, tilt: f32) -> Hold {
        let along = Vec3::new(tilt.sin() * self.s, 0.0, tilt.cos());
        let mut best: Option<(f32, Vec3, [[Quat; 3]; 4])> = None;
        // How far back from the knuckles the handle lies is what the fingers
        // decide: wherever they close furthest round it and still touch.
        for back in [0.0, 0.008, 0.016, 0.024, 0.032, 0.040] {
            let at = self.laid(self.knuckles() - Vec3::X * self.s * back, along, radius);
            let turns = [0, 1, 2, 3].map(|f| self.wrapped(&self.fingers[f], at, along, radius));
            let mut open = 0.0;
            for (f, t) in self.fingers.iter().zip(&turns) {
                let chain = f.chain(*t);
                for k in 0..3 {
                    let gap = f.skin[k]
                        .iter()
                        .map(|p| off_line(chain[k].1 + chain[k].0 * (*p - f.joints[k]), at, along) - radius)
                        .fold(f32::INFINITY, f32::min);
                    // Skin in the handle is worse than a finger off it.
                    open += if gap < -2.0 * SOFT { -3.0 * gap } else { gap.max(0.0) };
                }
            }
            open -= 0.004 * turns.iter().map(|t| t[0].angle_between(Quat::IDENTITY) + t[1].angle_between(Quat::IDENTITY)).sum::<f32>();
            if best.as_ref().is_none_or(|b| open < b.0) {
                best = Some((open, at, turns));
            }
        }
        let (_, at, turns) = best.expect("six places were tried");
        let thumb = self.thumb_round(at, along, radius, &turns);
        let mut out = Vec::with_capacity(15);
        for (f, t) in self.fingers.iter().zip(&turns).chain([(&self.thumb, &thumb)]) {
            out.extend(f.bones.iter().cloned().zip(t.map(|q| self.own * q * self.own.inverse())));
        }
        Hold { at: self.own * at, along: self.own * along, turns: out }
    }

    /// The handle's line lowered from `at` until it rests on the palm.
    fn laid(&self, at: Vec3, along: Vec3, radius: f32) -> Vec3 {
        let (mut inside, mut clear) = (0.0, 0.12);
        for _ in 0..12 {
            let mid = 0.5 * (inside + clear);
            let line = at - Vec3::Y * mid;
            let room = self.palm.iter().map(|p| off_line(*p, line, along)).fold(f32::INFINITY, f32::min);
            if room < radius - SOFT { inside = mid } else { clear = mid }
        }
        at - Vec3::Y * clear
    }

    fn wrapped(&self, f: &Finger, at: Vec3, along: Vec3, radius: f32) -> [Quat; 3] {
        let mut turns = [Quat::IDENTITY; 3];
        let bend = |deg: f32| Quat::from_rotation_z(-deg.to_radians() * self.s);
        for (k, most) in BEND.into_iter().enumerate() {
            f.close(&mut turns, k, most, bend, |p| off_line(p, at, along) - radius + SOFT);
        }
        turns
    }

    /// The thumb swings under the palm and closes from the other side, over
    /// the handle or over the fingers.
    fn thumb_round(&self, at: Vec3, along: Vec3, radius: f32, fingers: &[[Quat; 3]; 4]) -> [Quat; 3] {
        // The bent fingers as rods, so that the thumb lies on them.
        let mut rods = Vec::new();
        for (f, t) in self.fingers.iter().zip(fingers).take(2) {
            let c = f.chain(*t);
            let thick = 0.5 * (f.joints[1] - f.joints[0]).length() * 0.42;
            let end = c[2].1 + c[2].0 * (f.joints[2] - f.joints[1]) * 0.6;
            rods.extend([(c[0].1, c[1].1, thick), (c[1].1, c[2].1, thick), (c[2].1, end, thick * 0.9)]);
        }
        let room = |p: Vec3| {
            let handle = off_line(p, at, along) - radius + SOFT;
            rods.iter().fold(handle, |m, (a, b, r)| {
                let ab = *b - *a;
                let t = ((p - *a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
                m.min((p - *a - ab * t).length() - r)
            })
        };
        let bend = |deg: f32| Quat::from_rotation_y(deg.to_radians() * self.s);
        let mut best = (f32::INFINITY, [Quat::IDENTITY; 3]);
        for under in [-20.0f32, -10.0, 0.0, 12.0, 24.0, 36.0, 48.0] {
            for across in [-25.0f32, -10.0, 5.0, 20.0, 35.0] {
                let mut turns = [Quat::from_rotation_x(under.to_radians()) * bend(across), Quat::IDENTITY, Quat::IDENTITY];
                if self.thumb.least(turns, 0, room) < -0.002 {
                    continue;
                }
                for (k, most) in THUMB_BEND.into_iter().enumerate() {
                    self.thumb.close(&mut turns, k + 1, most, bend, room);
                }
                let left = self.thumb.least(turns, 2, |p| off_line(p, at, along) - radius).max(0.0);
                let mid = self.thumb.least(turns, 1, |p| off_line(p, at, along) - radius).max(0.0);
                // Near the handle and on its far side, with no more effort
                // than it takes.
                let chain = self.thumb.chain(turns);
                let pad = self.thumb.skin[2].iter().copied().sum::<Vec3>() / self.thumb.skin[2].len().max(1) as f32;
                let short = (chain[2].1 + chain[2].0 * (pad - self.thumb.joints[2]) - at).y.max(-0.5 * radius) + 0.5 * radius;
                let cost = left + 0.5 * mid + 0.4 * short + 0.00004 * (under.abs() + across.abs());
                if cost < best.0 {
                    best = (cost, turns);
                }
            }
        }
        best.1
    }
}

impl Hold {
    fn toward(&self, other: &Self, share: f32) -> Self {
        Self {
            at: self.at.lerp(other.at, share),
            along: self.along.lerp(other.along, share).normalize(),
            turns: self.turns.iter().zip(&other.turns).map(|((n, a), (_, b))| (n.clone(), a.slerp(*b, share))).collect(),
        }
    }

    /// Closes the fingers in a pose: `share` 0 leaves them, 1 holds.
    pub fn close(&self, pose: &mut PoseSpec, share: f32) {
        for (bone, turn) in &self.turns {
            let (axis, angle) = Quat::IDENTITY.slerp(*turn, share).to_axis_angle();
            pose.rotate(bone, axis.to_array(), angle.to_degrees());
        }
    }

    /// Where the handle is with the wrist at `wrist` and the hand turned
    /// `hand` from rest: a point on it and the way it runs.
    #[must_use]
    pub fn handle(&self, wrist: Vec3, hand: Quat) -> (Vec3, Vec3) {
        (wrist + hand * self.at, hand * self.along)
    }

    /// The least turn to add to `hand` so that it takes a handle running
    /// `along`, and the wrist that puts the palm on the handle at `point`.
    #[must_use]
    pub fn wrist_at(&self, point: Vec3, along: Vec3, hand: Quat) -> (Vec3, Quat) {
        let hand = (Quat::from_rotation_arc((hand * self.along).normalize(), along.normalize()) * hand).normalize();
        (point - hand * self.at, hand)
    }
}

/// A part of a thing to hold it by, in the thing's own axes.
#[derive(Clone, Copy, Debug)]
pub struct Handle {
    /// Where the middle of the palm goes.
    pub at: Vec3,
    /// Along the handle, the way the thumb is.
    pub along: Vec3,
    pub radius: f32,
    /// The way the palm faces when that matters (a pistol, a wheel); on a
    /// round stick the hand takes the nearest way.
    pub palm: Option<Vec3>,
    /// How far the hand may lie from `at` along the handle.
    pub slide: f32,
}

impl Handle {
    /// A round stick.
    #[must_use]
    pub fn stick(at: Vec3, along: Vec3, radius: f32) -> Self {
        Self { at, along: along.normalize(), radius, palm: None, slide: 0.0 }
    }

    #[must_use]
    pub fn facing(self, palm: Vec3) -> Self {
        Self { palm: Some(palm), ..self }
    }

    #[must_use]
    pub fn sliding(self, slide: f32) -> Self {
        Self { slide, ..self }
    }
}

/// How a thing is held: the handle for each hand, left and right.
pub type Handles = [Option<Handle>; 2];

/// What decides where the thing is.
#[derive(Clone, Copy, Debug)]
pub enum Place {
    /// The right hand carries it, turned this way in the hand's axes.
    InHand(Quat),
    /// It is there already (a gun at the shoulder, a handlebar, a rail) and
    /// the hands come to it.
    At(Vec3, Quat),
}

/// Both hands of a person and the ways they have held things so far.
#[derive(Clone, Debug)]
pub struct Hands {
    hands: [Hand; 2],
    known: HashMap<(usize, i32, i32), Hold>,
}

/// Hands on a thing.
#[derive(Clone, Debug)]
pub struct Grasp {
    /// Where the thing is.
    pub at: Vec3,
    pub turn: Quat,
    pub holds: [Option<Hold>; 2],
}

impl Hands {
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        Some(Self { hands: [Hand::new(person, Side::Left)?, Hand::new(person, Side::Right)?], known: HashMap::new() })
    }

    /// The flats of both hands, [`Hand::flat`].
    #[must_use]
    pub fn flat(&self) -> [Palm; 2] {
        [self.hands[0].flat(), self.hands[1].flat()]
    }

    /// [`Hand::hold`], worked out once for every half millimetre and every
    /// few degrees and eased in between.
    fn hold(&mut self, side: usize, radius: f32, tilt: f32) -> Hold {
        const STEP: f32 = 0.15;
        let size = (radius * 2000.0).round() as i32;
        let at = (tilt) / STEP;
        let mut get = |k: i32| {
            let hand = &self.hands[side];
            self.known.entry((side, size, k)).or_insert_with(|| hand.hold(size as f32 / 2000.0, k as f32 * STEP)).clone()
        };
        let k = at.floor();
        get(k as i32).toward(&get(k as i32 + 1), at - k)
    }

    /// Takes hold of a separate thing carried in one hand (`0` left, `1`
    /// right), oriented by `turn` in that hand's axes.
    pub fn take_in_hand(&mut self, driver: &BodyDriver, pose: &mut BodyPose, side: usize, handle: Handle, turn: Quat) -> Grasp {
        let mut out = Grasp { at: Vec3::ZERO, turn: Quat::IDENTITY, holds: [None, None] };
        let hand_bone = driver.hand(side);
        let (wrist, q) = (pose.pos[hand_bone], pose.world[hand_bone]);
        let asked = (turn * handle.along).normalize();
        let hold = self.hold(side, handle.radius, self.hands[side].lean(asked));
        let hand = (q * Quat::from_rotation_arc(hold.along, asked)).normalize();
        driver.reach(side, wrist, hand, pose);
        out.turn = (q * turn).normalize();
        out.at = wrist + hand * hold.at - out.turn * handle.at;
        out.holds[side] = Some(hold);
        out
    }

    /// Takes hold of a thing: moves the arms in `pose` so that both palms lie
    /// on their handles, and says where the thing is then. `pose` must come
    /// from `driver`; close the fingers with [`Grasp::close`].
    pub fn take(&mut self, driver: &BodyDriver, pose: &mut BodyPose, handles: &Handles, place: Place) -> Grasp {
        let mut out = Grasp { at: Vec3::ZERO, turn: Quat::IDENTITY, holds: [None, None] };
        match place {
            Place::At(at, turn) => (out.at, out.turn) = (at, turn),
            Place::InHand(turn) => {
                let hand = driver.hand(1);
                let (wrist, q) = (pose.pos[hand], pose.world[hand]);
                let Some(h) = handles[1] else {
                    return out;
                };
                // The thing stays turned as asked; the hand closes on it.
                let asked = (turn * h.along).normalize();
                let hold = self.hold(1, h.radius, self.hands[1].lean(asked));
                let hand = (q * Quat::from_rotation_arc(hold.along, asked)).normalize();
                driver.reach(1, wrist, hand, pose);
                out.turn = (q * turn).normalize();
                out.at = wrist + hand * hold.at - out.turn * h.at;
                out.holds[1] = Some(hold);
            }
        }
        for side in 0..2 {
            let (Some(h), None) = (handles[side], &out.holds[side]) else { continue };
            let bone = driver.hand(side);
            let along = out.turn * h.along;
            let mut hand = pose.world[bone];
            let hold;
            if let Some(palm) = h.palm {
                hold = self.hold(side, h.radius, 0.25);
                hand = axes(along, -(out.turn * palm)) * axes(hold.along, self.hands[side].own * Vec3::Y).inverse();
            } else {
                hold = self.hold(side, h.radius, self.hands[side].lean(hand.inverse() * along));
            }
            let middle = out.at + out.turn * h.at;
            let near = |p: Vec3| middle + along * (p - middle).dot(along).clamp(-h.slide, h.slide);
            let (wrist, turn) = hold.wrist_at(near(pose.pos[bone] + hand * hold.at), along, hand);
            driver.reach(side, wrist, turn, pose);
            if h.slide > 0.0 && pose.pos[bone].distance(wrist) > 0.003 {
                // Out of reach there: further in along the handle.
                let (wrist, turn) = hold.wrist_at(near(driver.shoulder(side, pose)), along, hand);
                driver.reach(side, wrist, turn, pose);
            }
            out.holds[side] = Some(hold);
        }
        out
    }
}

impl Grasp {
    /// Closes the fingers of the hands that hold.
    pub fn close(&self, pose: &mut PoseSpec) {
        for h in self.holds.iter().flatten() {
            h.close(pose, 1.0);
        }
    }
}
