// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How far human joints go.
//!
//! Whatever asks for a pose (a clip, a foot lock, a skateboard, a slope), the
//! [`BodyDriver`](crate::body::BodyDriver) runs the feet through these limits
//! last, so no person ever shows a foot bent past what an ankle can take.
//! Limits are soft: free over the everyday range, then stiffer up to the end.

use bevy_math::{Quat, Vec3};

/// The smallest angle left between thigh and shin in a fully folded leg (`rad`).
pub const FOLDED: f32 = 0.50;

/// `v` unchanged up to `free`, then easing towards `free + more`, which it
/// never passes.
#[must_use]
pub fn soft_limit(v: f32, free: f32, more: f32) -> f32 {
    let over = v.abs() - free;
    if over <= 0.0 {
        return v;
    }
    (free + more * (1.0 - (-over / more).exp())).copysign(v)
}

/// An ankle's bend from a foot square to its shin (`rad`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ankle {
    /// Toes towards the shin; negative points them.
    pub up: f32,
    /// The sole tipped sideways, positive about the toes.
    pub roll: f32,
    /// Toes turned about the shin.
    pub twist: f32,
}

impl Ankle {
    /// Furthest a person's ankle goes: up, down, to the side, round.
    pub const MOST: [f32; 4] = [0.80, 0.90, 0.58, 0.66];

    /// From the foot's turn seen from the shin; both rest upright, toes +Z.
    #[must_use]
    pub fn of(turn: Quat) -> Self {
        let toes = turn * Vec3::Z;
        let twist = toes.x.atan2(toes.z);
        let up = toes.y.clamp(-1.0, 1.0).asin();
        let flat = Quat::from_rotation_y(twist) * Quat::from_rotation_x(-up);
        let x = flat.inverse() * turn * Vec3::X;
        Self { up, roll: x.y.atan2(x.x), twist }
    }

    /// The same bend held inside what an ankle can do.
    #[must_use]
    pub fn eased(self) -> Self {
        let [up, down, side, round] = Self::MOST;
        Self {
            up: if self.up > 0.0 { soft_limit(self.up, 0.50, up - 0.50) } else { soft_limit(self.up, 0.60, down - 0.60) },
            roll: soft_limit(self.roll, 0.33, side - 0.33),
            twist: soft_limit(self.twist, 0.40, round - 0.40),
        }
    }

    /// The foot's turn seen from the shin.
    #[must_use]
    pub fn turn(self) -> Quat {
        Quat::from_rotation_y(self.twist) * Quat::from_rotation_x(-self.up) * Quat::from_rotation_z(self.roll)
    }

    /// Whether no part of the bend is past [`Self::MOST`].
    #[must_use]
    pub fn is_human(self) -> bool {
        let [up, down, side, round] = Self::MOST;
        let near = 1e-3;
        self.up < up + near && self.up > -down - near && self.roll.abs() < side + near && self.twist.abs() < round + near
    }
}

/// Holds a foot inside its ankle's limits without letting it slide: past them
/// it tips about its ball, so the heel comes up and the ball stays.
///
/// `ankle` and `foot` are what was asked for, `ball` lies that far from the
/// ankle at rest, `shin` is the shin's turn now. `aim` moves the leg to a new
/// ankle place and returns the shin's turn there. `None` when nothing had to
/// change, else the foot's new turn.
pub fn hold_foot(ankle: Vec3, foot: Quat, ball: Vec3, shin: Quat, mut aim: impl FnMut(Vec3) -> Quat) -> Option<Quat> {
    let held = |shin: Quat| {
        let asked = Ankle::of(shin.inverse() * foot);
        let eased = asked.eased();
        (eased != asked).then(|| (shin * eased.turn()).normalize())
    };
    let mut turn = held(shin)?;
    let stands = ankle + foot * ball;
    // Moving the ankle turns the shin, which changes the bend a little.
    for _ in 0..4 {
        let shin = aim(stands - turn * ball);
        turn = held(shin).unwrap_or(foot);
    }
    Some(turn)
}

/// The toes' turn when `foot` stands and the toes would like to lie as
/// `asked`: they bend up a long way and down only a little.
#[must_use]
pub fn hold_toes(foot: Quat, asked: Quat) -> Quat {
    let up = Ankle::of(foot.inverse() * asked).up;
    let up = if up > 0.0 { soft_limit(up, 0.75, 0.35) } else { soft_limit(up, 0.25, 0.25) };
    foot * Quat::from_rotation_x(-up)
}

/// Joints [`limit`] knows. Each turns relative to its parent bone, from a
/// T-pose that faces +Z with +Y up and +X the character's left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Joint {
    /// The whole neck: the head's turn seen from the chest.
    Neck,
    /// The upper arm seen from the shoulder blade.
    Shoulder,
    Elbow,
    Wrist,
    Hip,
    Knee,
    Ankle,
    Toes,
}

/// How far a bone folds (towards `fold` and away from it), leans sideways (to
/// `fold` × bone and away from it) and spins about itself (`rad`). `opens` is
/// how much wider the leans get per radian of fold.
struct Range {
    bone: Vec3,
    fold: Vec3,
    folds: [f32; 2],
    leans: [f32; 2],
    spin: f32,
    opens: f32,
}

/// `v` held in `-low..high`, free over most of the way.
fn within(v: f32, [low, high]: [f32; 2]) -> f32 {
    let most = if v > 0.0 { high } else { low };
    soft_limit(v, 0.85 * most, 0.15 * most)
}

/// A joint's turn held inside what a person can do: rotation in, rotation out.
///
/// Turns inside the everyday range come back as they were. Run it once, last,
/// on the pose that is shown; then reach for targets with what is left.
#[must_use]
pub fn limit(joint: Joint, left: bool, turn: Quat) -> Quat {
    let out = if left { Vec3::X } else { Vec3::NEG_X };
    let range = |bone, fold, folds, leans, spin| Range { bone, fold, folds, leans, spin, opens: if joint == Joint::Hip { 0.30 } else { 0.0 } };
    // Leans count towards the outside of the body first.
    let r = match joint {
        Joint::Ankle => return if Ankle::of(turn).eased() == Ankle::of(turn) { turn } else { Ankle::of(turn).eased().turn() },
        Joint::Toes => return hold_toes(Quat::IDENTITY, turn),
        Joint::Neck => range(Vec3::Y, Vec3::Z, [1.05, 0.95], [0.75, 0.75], 1.35),
        Joint::Shoulder => range(out, Vec3::Z, [0.0; 2], [0.0; 2], 1.50),
        Joint::Elbow => range(out, Vec3::Z, [0.08, 2.60], [0.18, 0.18], 1.50),
        Joint::Wrist => range(out, Vec3::NEG_Y, [1.20, 1.35], [0.50, 0.50], 0.35),
        Joint::Hip => range(Vec3::NEG_Y, Vec3::Z, [0.52, 2.15], [0.60, 0.95], 0.85),
        Joint::Knee => range(Vec3::NEG_Y, Vec3::NEG_Z, [0.06, 2.62], [0.12, 0.12], 0.45),
    };
    let turn = if turn.w < 0.0 { -turn } else { turn };
    let way = turn * r.bone;
    let spin = spin(turn, r.bone);
    // An arm held out in front hangs its elbow, a quarter turn from the T-pose's
    // way: the middle of its range moves there with it.
    let mid = if joint == Joint::Shoulder { -0.87 * way.z.max(0.0) * out.x } else { 0.0 };
    let held_spin = mid + soft_limit(spin - mid, 0.85 * r.spin, 0.15 * r.spin);
    let held_way = if joint == Joint::Shoulder {
        shoulder(way, out)
    } else {
        // Sideways is always the outside for hips, whichever leg.
        let side = if joint == Joint::Hip { out } else { r.fold.cross(r.bone) };
        // Fold and lean are one arc away from the bone's rest, split over two
        // axes: no pose but the exact opposite of rest makes them jump.
        let (x, y) = (way.dot(r.fold), way.dot(side));
        let flat = x.hypot(y);
        let arc = flat.atan2(way.dot(r.bone));
        let per = if flat > 1e-6 { arc / flat } else { 1.0 };
        let (fold, lean) = (x * per, y * per);
        // A folded joint opens further to the side.
        let open = 1.0 + r.opens * fold.max(0.0);
        let (f, l) = (within(fold, r.folds), within(lean, r.leans.map(|m| m * open)));
        if f == fold && l == lean {
            way
        } else {
            let arc = f.hypot(l);
            let per = if arc > 1e-6 { arc.sin() / arc } else { 1.0 };
            r.bone * arc.cos() + (r.fold * f + side * l) * per
        }
    };
    if held_way == way && (held_spin - spin).abs() < 1e-6 {
        return turn;
    }
    (Quat::from_rotation_arc(r.bone, held_way) * Quat::from_axis_angle(r.bone, held_spin)).normalize()
}

/// Holds an arm (shoulder, elbow, wrist joints of `rot`, world turns) inside
/// what its joints can do, whatever asked for the pose. The further a joint
/// is pushed the wrong way, the harder it pushes back, and what hangs on it
/// comes along. A hand turned further round than a wrist goes turns its
/// forearm instead, as a real one does.
pub fn hold_arm(rot: &mut [Quat], parent: usize, [upper, fore, hand]: [usize; 3], left: bool) {
    let bends = [(parent, upper), (upper, fore), (fore, hand)].map(|(a, b)| (rot[a].inverse() * rot[b]).normalize());
    let mut elbow = bends[1];
    let mut wrist = bends[2];
    let bone = if left { Vec3::X } else { Vec3::NEG_X };
    let round = spin(wrist, bone);
    let over = round - soft_limit(round, 0.20, 0.15);
    if over != 0.0 {
        let q = Quat::from_axis_angle(bone, over);
        (elbow, wrist) = (elbow * q, q.inverse() * wrist);
    }
    rot[upper] = (rot[parent] * limit(Joint::Shoulder, left, bends[0])).normalize();
    rot[fore] = (rot[upper] * limit(Joint::Elbow, left, elbow)).normalize();
    rot[hand] = (rot[fore] * limit(Joint::Wrist, left, wrist)).normalize();
}

/// The same for a leg down to the shin. The foot stays as asked, it has to
/// fit the ground.
pub fn hold_leg(rot: &mut [Quat], hips: usize, [thigh, shin]: [usize; 2], left: bool) {
    let bends = [(hips, thigh), (thigh, shin)].map(|(a, b)| (rot[a].inverse() * rot[b]).normalize());
    rot[thigh] = (rot[hips] * limit(Joint::Hip, left, bends[0])).normalize();
    rot[shin] = (rot[thigh] * limit(Joint::Knee, left, bends[1])).normalize();
}

/// How far `turn` goes round `bone` itself, once it points where it does.
fn spin(turn: Quat, bone: Vec3) -> f32 {
    use std::f32::consts::{PI, TAU};
    let spun = Quat::from_rotation_arc(bone, turn * bone).inverse() * turn;
    let v = 2.0 * Vec3::new(spun.x, spun.y, spun.z).dot(bone).atan2(spun.w);
    (v + PI).rem_euclid(TAU) - PI
}

/// An upper arm goes up and down freely, back about 55° and across the chest
/// about 50° past straight ahead. The nearer it is to straight up or down, the
/// less its heading matters.
fn shoulder(way: Vec3, out: Vec3) -> Vec3 {
    const MIDDLE: f32 = 0.74;
    const EACH: f32 = 1.70;
    let (x, z) = (way.dot(out), way.z);
    let flat = x.hypot(z);
    let most = EACH / flat.max(1e-3);
    if most >= std::f32::consts::PI {
        return way;
    }
    let heading = (z.atan2(x) - MIDDLE + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    let held = soft_limit(heading, 0.85 * most, 0.15 * most);
    if held == heading {
        return way;
    }
    let (s, c) = (held + MIDDLE).sin_cos();
    out * (flat * c) + Vec3::Y * way.y + Vec3::Z * (flat * s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pushed further and further the wrong way, a limb follows less and less
    /// and never passes the end of its range; its easy range is left alone.
    #[test]
    fn joints_push_back_like_springs() {
        let way = Vec3::new(0.4, 0.2, -1.0).normalize();
        for (joint, axis) in [(Joint::Shoulder, Vec3::Y), (Joint::Shoulder, way), (Joint::Elbow, Vec3::Y), (Joint::Wrist, Vec3::Z), (Joint::Hip, Vec3::Z), (Joint::Hip, Vec3::Y), (Joint::Knee, Vec3::X)] {
            let mut last: Option<f32> = None;
            for deg in (0..130).step_by(2) {
                for s in [1.0f32, -1.0] {
                    let asked = Quat::from_axis_angle(axis, s * (deg as f32).to_radians());
                    let got = limit(joint, true, asked);
                    // Held once, it is inside: holding it again moves it little.
                    let more = got.angle_between(limit(joint, true, got)).to_degrees();
                    assert!(more < 9.0, "{joint:?} {axis} {deg}: {more}");
                    if deg <= 2 {
                        assert!(got.angle_between(asked) < 0.02, "{joint:?} at rest");
                    }
                    if s > 0.0 {
                        let gone = got.angle_between(Quat::IDENTITY).to_degrees();
                        assert!(last.is_none_or(|l| gone - l < 2.5), "{joint:?} {axis} jumps at {deg}");
                        last = Some(gone);
                    }
                }
            }
        }
    }

    #[test]
    fn a_hand_turned_too_far_takes_its_forearm_along() {
        let q = Quat::from_rotation_x(1.2);
        let mut rot = [Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY, q];
        hold_arm(&mut rot, 0, [1, 2, 3], true);
        assert!(rot[3].angle_between(q) < 0.02, "the hand stays: {}", rot[3].angle_between(q));
        assert!(rot[2].angle_between(rot[3]) < 0.36);
    }
}
