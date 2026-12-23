// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Why awkward poses do not happen: they hurt.
//!
//! Each joint of any skeleton carries a [`Rule`]: the bend it likes, how far
//! it goes in comfort, where it ends, and how unwilling it is to move at all.
//! Inside the comfort zone nothing pushes, so good motion stays as it is.
//! Outside, [`Rule::pain`] climbs faster and faster up to the end of the range.
//!
//! [`Body::reach`] keeps a hand, foot, hoof or saddle where it was asked to be
//! while every joint between it and the root shares the work: whoever hurts
//! less, or is easier to move, takes more. A hand pulled far behind the back
//! turns the collar bone and the chest along; one held out too far leans the
//! whole body. It starts from the pose that was asked for and keeps no memory,
//! so the same pose in gives the same pose out and nothing jitters.

use crate::joints::soft_limit;
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};

/// Low and high end of one way to bend (`rad`).
pub type Span = [f32; 2];

/// How one joint may turn against its parent.
///
/// A turn is three numbers: `fold` and `lean`, which move the bone away from
/// `home` towards two directions, and `twist` about the bone itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// The bone at rest, seen from its parent.
    pub bone: Vec3,
    /// Where the bone points in the middle of its range.
    pub home: Vec3,
    /// The way a positive fold and a positive lean move it.
    pub fold: Vec3,
    pub lean: Vec3,
    /// Fold, lean and twist without any pain.
    pub comfort: [Span; 3],
    /// Fold, lean and twist that are never passed.
    pub most: [Span; 3],
    /// One span that is wider in some poses.
    pub opens: Option<Opens>,
    /// How unwilling it is to move, 1 for a shoulder; a spine is stiffer.
    pub stiff: f32,
}

/// One end of a span moves out while another number is out of its middle: a
/// folded hip opens further to the side, a hanging arm swings further back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opens {
    /// Which of fold, lean and twist gets wider, and its low (0) or high (1) end.
    pub axis: usize,
    pub end: usize,
    /// The number it goes with, and how much it gives per radian of it; a
    /// negative one goes with negative numbers.
    pub with: usize,
    pub per: f32,
}

impl Rule {
    /// A joint that turns every way: `swing` to all sides and `twist`, free
    /// over the first two thirds.
    #[must_use]
    pub fn ball(bone: Vec3, front: Vec3, swing: f32, twist: f32, stiff: f32) -> Self {
        let bone = bone.normalize_or(Vec3::Y);
        let fold = (front - bone * front.dot(bone)).normalize_or(bone.any_orthonormal_vector());
        let most = [[-swing, swing], [-swing, swing], [-twist, twist]];
        Self { bone, home: bone, fold, lean: fold.cross(bone), comfort: most.map(|s| s.map(|v| v * 0.66)), most, opens: None, stiff }
    }

    /// A joint that folds one way, like a knee: `range` towards `fold`.
    #[must_use]
    pub fn hinge(bone: Vec3, fold: Vec3, range: Span, stiff: f32) -> Self {
        let [low, high] = range;
        let mut r = Self::ball(bone, fold, 0.12, 0.25, stiff);
        r.most[0] = range;
        // Full reach is where a hinge locks: it tightens well before.
        r.comfort[0] = [low + (0.10 * (high - low)).min(0.22), high - 0.12 * (high - low)];
        r
    }

    /// Fold, lean and twist spans, comfort first.
    #[must_use]
    pub fn spans(mut self, comfort: [Span; 3], most: [Span; 3]) -> Self {
        (self.comfort, self.most) = (comfort, most);
        self
    }

    #[must_use]
    pub fn opening(mut self, axis: usize, end: usize, with: usize, per: f32) -> Self {
        self.opens = Some(Opens { axis, end, with, per });
        self
    }

    /// Comfort and end of each number, bent as `v`.
    fn at(&self, v: [f32; 3]) -> [(Span, Span); 3] {
        let mut s: [(Span, Span); 3] = std::array::from_fn(|i| (self.comfort[i], self.most[i]));
        if let Some(o) = self.opens {
            let more = (v[o.with] * o.per).max(0.0) * if o.end == 1 { 1.0 } else { -1.0 };
            s[o.axis].0[o.end] += more;
            s[o.axis].1[o.end] += more;
        }
        s
    }

    /// The same joint on the other side of a body that is even about x = 0.
    #[must_use]
    pub fn mirrored(mut self) -> Self {
        for v in [&mut self.bone, &mut self.home, &mut self.fold, &mut self.lean] {
            v.x = -v.x;
        }
        for s in [&mut self.comfort, &mut self.most] {
            s[2] = [-s[2][1], -s[2][0]];
        }
        self
    }

    /// Fold, lean and twist of a turn seen from the parent.
    #[must_use]
    pub fn read(&self, turn: Quat) -> [f32; 3] {
        let way = turn * self.bone;
        let (x, y) = (way.dot(self.fold), way.dot(self.lean));
        let flat = x.hypot(y);
        let arc = flat.atan2(way.dot(self.home));
        let per = if flat > 1e-6 { arc / flat } else { 1.0 };
        let spun = self.point(way).inverse() * turn;
        let twist = 2.0 * Vec3::new(spun.x, spun.y, spun.z).dot(self.bone).atan2(spun.w);
        [x * per, y * per, wrap(twist)]
    }

    /// The turn that has this fold, lean and twist.
    #[must_use]
    pub fn write(&self, [f, l, t]: [f32; 3]) -> Quat {
        let arc = f.hypot(l);
        let per = if arc > 1e-6 { arc.sin() / arc } else { 1.0 };
        let way = self.home * arc.cos() + (self.fold * f + self.lean * l) * per;
        (self.point(way) * Quat::from_axis_angle(self.bone, t)).normalize()
    }

    fn point(&self, way: Vec3) -> Quat {
        Quat::from_rotation_arc(self.home, way.normalize_or(self.home)) * Quat::from_rotation_arc(self.bone, self.home)
    }

    /// How far into the strain zone each of the three is: 0 in comfort, 1 at
    /// the end of the range, more if it is asked past it. Signed.
    #[must_use]
    pub fn strain(&self, turn: Quat) -> [f32; 3] {
        self.strain_at(self.read(turn))
    }

    fn strain_at(&self, v: [f32; 3]) -> [f32; 3] {
        let spans = self.at(v);
        std::array::from_fn(|i| over(v[i], spans[i].0, spans[i].1))
    }

    /// What a turn costs: nothing in comfort, 1 at the end of the range and
    /// steeply more past it.
    #[must_use]
    pub fn pain(&self, turn: Quat) -> f32 {
        self.strain(turn).iter().map(|s| hurt(*s).powi(2)).sum::<f32>().sqrt()
    }

    /// The turn a joint really makes when `turn` is asked: the same in
    /// comfort, then less and less, and never past the end.
    #[must_use]
    pub fn ease(&self, turn: Quat) -> Quat {
        let v = self.read(turn);
        let spans = self.at(v);
        let held: [f32; 3] = std::array::from_fn(|i| {
            let ([a, b], [low, high]) = spans[i];
            let mid = 0.5 * (a + b);
            let (free, end) = if v[i] > mid { (b - mid, high - mid) } else { (mid - a, mid - low) };
            mid + soft_limit(v[i] - mid, free, (end - free).max(1e-3))
        });
        if held == v { turn } else { self.write(held) }
    }
}

/// Past comfort as a share of the strain zone, signed.
fn over(v: f32, [a, b]: Span, [low, high]: Span) -> f32 {
    if v > b {
        (v - b) / (high - b).max(1e-3)
    } else if v < a {
        (v - a) / (a - low).max(1e-3)
    } else {
        0.0
    }
}

/// Tendons tighten faster than they stretch: 0 at 0, 1 at 1, exponential.
fn hurt(s: f32) -> f32 {
    const RAMP: f32 = 2.0;
    // Past the end it goes on as steep as it is there, so that however far
    // off a pose starts, there is a way back.
    let (a, k) = (s.abs(), RAMP.exp_m1());
    (if a < 1.0 { (RAMP * a).exp_m1() / k } else { 1.0 + (a - 1.0) * RAMP * (k + 1.0) / k }).copysign(s)
}

fn wrap(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

/// A skeleton whose joints have rules. Joints without one never move.
#[derive(Clone, Debug)]
pub struct Body {
    pub parents: Vec<Option<usize>>,
    pub offsets: Vec<Vec3>,
    pub rules: Vec<Option<Rule>>,
}

impl Body {
    /// Any skeleton; `rule` says what each joint can do, by index and name.
    pub fn new(sk: &Skeleton, mut rule: impl FnMut(usize, &str) -> Option<Rule>) -> Self {
        let rules = sk.names.iter().enumerate().map(|(i, n)| rule(i, n)).collect();
        Self { parents: sk.parents.clone(), offsets: sk.offsets.clone(), rules }
    }

    /// A person in a T-pose facing +Z ([`human`]).
    #[must_use]
    pub fn human(sk: &Skeleton) -> Self {
        Self::new(sk, |_, n| human(n))
    }

    /// The joints from `tip`'s parent up to and with `top`, top first.
    #[must_use]
    pub fn chain(&self, top: usize, tip: usize) -> Vec<usize> {
        let mut out = vec![];
        let mut j = self.parents[tip];
        while let Some(i) = j {
            out.push(i);
            if i == top {
                break;
            }
            j = self.parents[i];
        }
        out.reverse();
        out
    }

    fn turn(&self, g: &Globals, j: usize) -> Quat {
        self.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]).normalize()
    }

    /// How much joint `j` hurts in this pose.
    #[must_use]
    pub fn pain(&self, g: &Globals, j: usize) -> f32 {
        self.rules[j].map_or(0.0, |r| r.pain(self.turn(g, j)))
    }

    /// Brings joint `tip` to `target` (world) by turning the joints of
    /// `chain` (top first), and takes the pain out of them on the way.
    /// `keep` hold their own world turn, whatever carries them: a head that
    /// looks somewhere, a hand on a grip. Everything else hanging on the chain
    /// comes along. Returns the distance left.
    ///
    /// With `target` where `tip` already is, it only shares out pain.
    pub fn reach(&self, g: &mut Globals, chain: &[usize], tip: usize, target: Vec3, keep: &[usize]) -> f32 {
        let kept: Vec<Quat> = keep.iter().map(|j| g.rot[*j]).collect();
        let hurts = chain.iter().any(|j| self.pain(g, *j) > 0.0);
        if !hurts && g.pos[tip].distance(target) < 1e-4 {
            return 0.0;
        }
        let asked: Vec<Quat> = chain.iter().map(|j| self.turn(g, *j)).collect();
        // What each joint has turned so far from what was asked (its parent's
        // frame), so that its unwillingness counts from there.
        for _ in 0..ROUNDS {
            let ways: Vec<Way> = chain.iter().zip(&asked).filter_map(|(j, a)| self.way(g, *j, *a, tip)).collect();
            // The least costly turns that close the gap: damped Gauss-Newton.
            let mut m = Mat3::from_diagonal(Vec3::splat(DAMP));
            let mut e = target - g.pos[tip];
            for w in &ways {
                m += w.lever * w.soft * w.lever.transpose();
                e += w.lever * (w.soft * w.push);
            }
            let pull = m.inverse() * e;
            let turns: Vec<(usize, Vec3)> = ways.iter().map(|w| (w.joint, w.soft * (w.lever.transpose() * pull - w.push))).collect();
            let far = turns.iter().map(|(_, t)| t.length()).fold(0.0, f32::max);
            let share = (MOST_TURN / far.max(1e-6)).min(1.0);
            for (j, t) in turns {
                self.spin(g, j, Quat::from_scaled_axis(t * share));
            }
            if far < 1e-4 {
                break;
            }
        }
        for (j, q) in keep.iter().zip(kept) {
            let back = q * g.rot[*j].inverse();
            self.spin(g, *j, back);
        }
        g.pos[tip].distance(target)
    }

    /// Turns joint `j` and all that hangs on it.
    pub fn spin(&self, g: &mut Globals, j: usize, q: Quat) {
        let at = g.pos[j];
        let mut on = vec![false; self.parents.len()];
        on[j] = true;
        g.rot[j] = (q * g.rot[j]).normalize();
        // A pose may leave out the ends of toes and fingers.
        for i in j + 1..self.parents.len().min(g.rot.len()) {
            if self.parents[i].is_some_and(|p| on[p]) {
                on[i] = true;
                g.rot[i] = (q * g.rot[i]).normalize();
                g.pos[i] = at + q * (g.pos[i] - at);
            }
        }
    }

    /// What a small world turn of joint `j` does and costs.
    fn way(&self, g: &Globals, j: usize, asked: Quat, tip: usize) -> Option<Way> {
        let r = self.rules[j]?;
        let base = self.parents[j].map_or(Quat::IDENTITY, |p| g.rot[p]);
        let now = self.turn(g, j);
        let arm = g.pos[tip] - g.pos[j];
        let lever = Mat3::from_cols(Vec3::X.cross(arm), Vec3::Y.cross(arm), Vec3::Z.cross(arm));
        // Pain and how it changes with a turn about each world axis.
        const E: f32 = 1e-2;
        let bent = r.read(now);
        let v = Vec3::from(r.strain_at(bent).map(hurt));
        // Half a turn away the numbers jump from one end to the other. That
        // jump is no slope: count from where the joint is, by a small step.
        let hurts = |q: Quat| {
            let next = r.read(q);
            Vec3::from(r.strain_at(std::array::from_fn(|i| bent[i] + wrap(next[i] - bent[i]).clamp(-4.0 * E, 4.0 * E))).map(hurt))
        };
        let slope = Mat3::from_cols_array_2d(&[Vec3::X, Vec3::Y, Vec3::Z].map(|a| {
            let a = base.inverse() * a;
            let [up, down] = [E, -E].map(|e| hurts(Quat::from_axis_angle(a, e) * now));
            ((up - down) / (2.0 * E)).to_array()
        }));
        let gone = base * (now * asked.inverse()).to_scaled_axis();
        // Pain can outweigh ease a hundred million times, too much for f32.
        let cost = Mat3::from_diagonal(Vec3::splat(r.stiff)) + slope.transpose() * slope * PAIN;
        let push = gone * r.stiff + slope.transpose() * v * PAIN;
        Some(Way { joint: j, lever, soft: cost.as_dmat3().inverse().as_mat3(), push })
    }
}

/// How much pain weighs against staying as asked.
const PAIN: f32 = 16.0;
/// Keeps the sums sound at full reach (`m^2`): the tip gives way a little
/// instead of the limb snapping straight.
const DAMP: f32 = 4e-4;
const ROUNDS: usize = 8;
/// Most one round turns a joint (`rad`).
const MOST_TURN: f32 = 0.35;

struct Way {
    joint: usize,
    lever: Mat3,
    soft: Mat3,
    push: Vec3,
}

/// What a person's joints do, by the names BVH files and our own motion use.
/// `None` for joints that take no part (fingers, eyes, ends).
#[must_use]
pub fn human(name: &str) -> Option<Rule> {
    let (left, part) = if let Some(p) = name.strip_prefix("Left") {
        (true, p)
    } else if let Some(p) = name.strip_prefix("Right") {
        (false, p)
    } else {
        (true, name)
    };
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    let r = match part {
        // The whole body may lie or hang any way; it is only heavy to turn.
        "Hips" => Rule::ball(y, z, 1.2, 1.2, 6.0).spans([[-8.0, 8.0]; 3], [[-9.0, 9.0]; 3]),
        // Low back folds and leans, hardly twists; the chest twists.
        "Spine" => Rule::ball(y, z, 0.4, 0.2, 5.0).spans([[-0.20, 0.45], [-0.20, 0.20], [-0.14, 0.14]], [[-0.42, 0.85], [-0.42, 0.42], [-0.30, 0.30]]),
        "Spine1" | "Spine2" | "Chest" => Rule::ball(y, z, 0.4, 0.4, 2.6).spans([[-0.16, 0.30], [-0.18, 0.18], [-0.32, 0.32]], [[-0.36, 0.62], [-0.38, 0.38], [-0.62, 0.62]]),
        "Neck" | "Neck1" | "Neck2" | "Head" => Rule::ball(y, z, 0.5, 0.8, 4.0).spans([[-0.40, 0.40], [-0.30, 0.30], [-0.60, 0.60]], [[-0.75, 0.80], [-0.60, 0.60], [-1.10, 1.10]]),
        // The collar bone goes up and forwards, a little back and down.
        "Shoulder" => Rule::ball(x, z, 0.4, 0.4, 1.2).spans([[-0.14, 0.24], [-0.06, 0.24], [-0.20, 0.20]], [[-0.36, 0.52], [-0.16, 0.62], [-0.45, 0.45]]),
        // The upper arm lives in front and to the side; behind it locks.
        "Arm" => {
            let home = Vec3::new(0.739, 0.0, 0.674);
            let mut r = Rule::ball(x, z, 1.7, 1.5, 1.0).spans([[-1.00, 1.10], [-1.60, 1.10], [-1.60, 0.62]], [[-1.55, 1.66], [-1.90, 1.80], [-2.05, 1.00]]).opening(0, 0, 1, -0.75);
            (r.home, r.fold, r.lean) = (home, Vec3::new(-0.674, 0.0, 0.739), y);
            r
        }
        "ForeArm" => Rule::hinge(x, z, [-0.06, 2.60], 0.9).spans([[0.10, 2.25], [-0.10, 0.10], [-1.25, 1.25]], [[-0.06, 2.60], [-0.20, 0.20], [-1.60, 1.60]]),
        "Hand" => Rule::ball(x, Vec3::NEG_Y, 1.0, 0.3, 0.8).spans([[-0.70, 0.75], [-0.25, 0.25], [-0.15, 0.15]], [[-1.20, 1.35], [-0.50, 0.50], [-0.35, 0.35]]),
        "Leg" | "UpLeg" | "Thigh" => Rule::ball(-y, z, 1.0, 0.8, 1.6).spans([[-0.66, 1.95], [-0.52, 0.75], [-0.50, 0.50]], [[-0.95, 2.35], [-0.70, 1.05], [-0.90, 0.90]]).opening(1, 1, 0, 0.25),
        // A straight knee carries weight without effort.
        "Shin" | "Knee" | "Calf" => Rule::hinge(-y, -z, [-0.05, 2.62], 1.2).spans([[0.0, 2.56], [-0.08, 0.08], [-0.25, 0.25]], [[-0.05, 2.75], [-0.14, 0.14], [-0.50, 0.50]]),
        _ => return None,
    };
    // Leans of legs count outwards, which on the left is +X.
    let r = if matches!(part, "Leg" | "UpLeg" | "Thigh") { Rule { lean: x, ..r } } else { r };
    Some(if left { r } else { r.mirrored() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However wrongly a limb is turned when it starts, it finds a way and
    /// nothing blows up. Half a turn off is the worst case.
    #[test]
    fn a_limb_turned_right_round_still_finds_its_way() {
        let sk = crate::own::skeleton();
        let body = Body::human(&sk);
        let j = |n: &str| sk.find(&[n]).unwrap();
        let mut s = 7u64;
        let mut dice = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        for i in 0..20_000 {
            let (top, tip) = [("LeftLeg", "LeftFoot"), ("LeftShoulder", "LeftHand"), ("RightShoulder", "RightHand")][i % 3];
            let (chain, tip) = (body.chain(j(top), j(tip)), j(tip));
            let mut rot = vec![Quat::IDENTITY; sk.len()];
            for k in &chain {
                let way = Vec3::new(dice(), dice(), dice()).normalize_or(Vec3::Y);
                let far = if i % 2 == 0 { std::f32::consts::PI + 1e-3 * dice() } else { 3.2 * dice() };
                rot[*k] = Quat::from_axis_angle(if i % 4 == 0 { way.round().normalize_or(Vec3::Y) } else { way }, far);
            }
            let mut g = Globals::default();
            sk.fk(Vec3::Y, &rot, &mut g);
            let to = g.pos[chain[0]] + Vec3::new(dice(), dice(), dice()) * 0.6;
            body.reach(&mut g, &chain, tip, to, &[]);
            assert!(g.pos.iter().all(|p| p.is_finite()), "{i} {tip} {rot:?}");
        }
    }

    fn all() -> Vec<(String, Rule)> {
        ["Spine", "Chest", "Neck"].map(String::from).into_iter()
            .chain(["Left", "Right"].into_iter().flat_map(|s| ["Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Shin"].map(|j| format!("{s}{j}"))))
            .map(|n| (n.clone(), human(&n).unwrap())).collect()
    }

    #[test]
    fn a_turn_reads_back_as_it_was_written() {
        for (n, r) in all() {
            for v in [[0.3, 0.1, 0.2], [-0.2, 0.05, -0.1], [0.0, 0.0, 0.0], [1.2, -0.3, 0.4]] {
                let got = r.read(r.write(v));
                assert!(got.iter().zip(v).all(|(a, b)| (a - b).abs() < 1e-3), "{n} {v:?} {got:?}");
            }
        }
    }

    /// Free in comfort, then dearer and dearer; what is shown never passes
    /// the end and never steps.
    #[test]
    fn pain_climbs_and_the_joint_gives_less_and_less() {
        for (n, r) in all() {
            for axis in 0..3 {
                for side in [0, 1] {
                    let (free, end) = (r.comfort[axis][side], r.most[axis][side]);
                    if r.opens.is_some_and(|o| o.axis == axis && o.end == side) { continue }
                    let at = |s: f32| { let mut v = [0.5 * (r.comfort[0][0] + r.comfort[0][1]), 0.0, 0.0]; v[2] = 0.5 * (r.comfort[2][0] + r.comfort[2][1]); v[axis] = free + (end - free) * s; r.write(v) };
                    assert!(r.pain(at(-0.05)) < 1e-3, "{n} {axis} hurts in comfort");
                    let p = [0.25, 0.5, 0.75, 1.0].map(|s| r.pain(at(s)));
                    assert!((p[3] - 1.0).abs() < 0.02, "{n} {axis}: {p:?}");
                    assert!(p[3] - p[2] > p[2] - p[1] && p[2] - p[1] > p[1] - p[0], "{n}: a straight ramp {p:?}");
                    let mut last = r.read(r.ease(at(0.0)))[axis];
                    for i in 1..30 {
                        let now = r.read(r.ease(at(i as f32 * 0.05)))[axis];
                        let step = ((now - last) / (end - free)).abs();
                        assert!(step < 0.06, "{n} {axis} jumps {step}");
                        assert!(over(now, r.comfort[axis], r.most[axis]).abs() < 1.0, "{n} past its end");
                        last = now;
                    }
                }
            }
        }
    }

    fn stand() -> (Skeleton, Globals, Body) {
        let sk = crate::own::skeleton();
        let mut g = Globals::default();
        sk.fk(Vec3::Y, &vec![Quat::IDENTITY; sk.len()], &mut g);
        let body = Body::human(&sk);
        // Arms hang, elbows a little bent.
        for (s, w) in [(1.0, "Left"), (-1.0, "Right")] {
            let j = |n: &str| sk.find(&[&format!("{w}{n}")]).unwrap();
            body.spin(&mut g, j("Arm"), Quat::from_rotation_z(-1.2 * s));
            let arm = g.rot[j("Arm")];
            body.spin(&mut g, j("ForeArm"), arm * Quat::from_rotation_y(-0.5 * s) * arm.inverse());
        }
        (sk, g, body)
    }

    /// A hand led along a path far out of an arm's reach, and round behind the
    /// back: chest and collar bone come along, the shoulder is spared, and
    /// nothing jumps from one frame to the next.
    #[test]
    fn the_rest_of_the_body_helps_a_hand() {
        let (sk, rest, body) = stand();
        let j = |n: &str| sk.find(&[n]).unwrap();
        let (hand, head) = (j("LeftHand"), j("Head"));
        let chain = body.chain(0, hand);
        let arm = body.chain(j("LeftArm"), hand);
        let from = rest.pos[j("LeftArm")];
        let mut last: Option<Globals> = None;
        for i in 0..=240 {
            let a = i as f32 / 240.0;
            // From straight ahead, out to the side, to behind the back.
            let round = -0.5 + 3.3 * a;
            let target = from + Vec3::new(round.sin(), -0.15, round.cos()) * (0.45 + 0.17 * (a * 9.0).sin());
            let (mut g, mut alone) = (rest.clone(), rest.clone());
            let left = body.reach(&mut g, &chain, hand, target, &[head]);
            body.reach(&mut alone, &arm, hand, target, &[]);
            let sh = j("LeftArm");
            assert!(left < 0.06, "{a}: {left} m short");
            assert!(body.pain(&g, sh) <= body.pain(&alone, sh) + 0.05, "{a}: the shoulder hurts more with help");
            for k in &chain {
                assert!(body.pain(&g, *k) < 1.05, "{a}: {} hurts {}", sk.names[*k], body.pain(&g, *k));
            }
            assert!(g.rot[head].angle_between(rest.rot[head]) < 1e-3);
            if let Some(l) = &last {
                for k in 0..sk.len() {
                    let d = g.pos[k].distance(l.pos[k]);
                    assert!(d < 0.05, "{a}: {} jumps {d} m", sk.names[k]);
                }
            }
            if i % 24 == 0 {
                let twist = (g.rot[j("Chest")] * Vec3::Z).x.asin().to_degrees();
                println!("{:>4.0} deg: left {:.3}, shoulder pain {:.2} alone {:.2}, elbow {:.2} alone {:.2}, chest turns {twist:.0}", round.to_degrees(), left, body.pain(&g, sh), body.pain(&alone, sh), body.pain(&g, j("LeftForeArm")), body.pain(&alone, j("LeftForeArm")));
            }
            last = Some(g);
        }
    }

    /// In comfort nothing is touched: good motion stays as it is.
    #[test]
    fn an_easy_pose_stays_as_it_is() {
        let (sk, rest, body) = stand();
        let j = |n: &str| sk.find(&[n]).unwrap();
        for name in &sk.names {
            let k = j(name);
            assert!(body.pain(&rest, k) < 0.02, "{name} hurts standing: {}", body.pain(&rest, k));
        }
        let mut g = rest.clone();
        let hand = j("RightHand");
        let at = rest.pos[hand];
        body.reach(&mut g, &body.chain(j("Spine1"), hand), hand, at, &[]);
        assert!(g.pos.iter().zip(&rest.pos).all(|(a, b)| a.distance(*b) < 1e-4));
    }

    /// Our own standing, walking and running hurts nobody.
    #[test]
    fn everyday_motion_is_easy() {
        let sk = crate::own::skeleton();
        let body = Body::human(&sk);
        let db = crate::own::database(&crate::own::Style::default());
        let mut hurts = vec![0usize; sk.len()];
        let mut g = Globals::default();
        for f in &db.frames {
            sk.fk(Vec3::ZERO, &f.rot, &mut g);
            for k in 1..sk.len() {
                let p = body.pain(&g, k);
                hurts[k] += usize::from(p > 0.0);
                // Sprinting round a corner or spinning on the spot is not everyday.
                let name = &db.names[f.clip];
                let hard = ["turn", "fast", "sprint_"].iter().any(|h| name.contains(h));
                assert!(p < 0.05 || hard, "{} hurts {p:.2} in {name}", sk.names[k]);
            }
        }
        // Over everything, turns and sprints too, a joint is rarely past its ease.
        for (n, c) in sk.names.iter().zip(&hurts) {
            let share = *c as f32 / db.frames.len() as f32;
            assert!(share < 0.05, "{n} is strained in {:.1} % of the frames", 100.0 * share);
        }
    }
}
