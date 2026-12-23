// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Swimming, made for each moment from what the water asks of the hands and
//! feet: front crawl, breaststroke on and under the surface, treading water
//! and a flutter kick. No clips.
//!
//! A stroke is a loop. Its hands follow a path seen from the shoulder, its
//! feet one seen from the hip; the trunk rolls, bends and breathes with them.
//! Loop times, reach and roll are those swimmers have.

use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stroke {
    /// Fast, on the surface.
    Crawl,
    /// Easy, on the surface.
    Breast,
    /// Under water: the arms pull all the way to the thighs.
    Under,
    /// Upright and staying put.
    Tread,
    /// Arms ahead, only the legs work.
    Flutter,
}

pub const ALL: [Stroke; 5] = [Stroke::Crawl, Stroke::Breast, Stroke::Under, Stroke::Tread, Stroke::Flutter];

/// One moment of a stroke on [`crate::own::skeleton`]. The water's surface is
/// at height 0 and the swimmer heads for +Z.
#[derive(Clone, Debug, Default)]
pub struct Moment {
    pub root: Vec3,
    pub rot: Vec<Quat>,
    pub globals: Globals,
    /// How hard the water is pushed right now, 0..1: splashes, breath, effort.
    pub push: f32,
}

/// Values at times of a loop (0..1), joined without corners.
struct Ring<const N: usize>(Vec<(f32, [f32; N])>);

impl<const N: usize> Ring<N> {
    fn at(&self, t: f32) -> [f32; N] {
        let k = &self.0;
        let n = k.len();
        let t = t.rem_euclid(1.0);
        let i = (0..n).rfind(|i| k[*i].0 <= t).unwrap_or(n - 1);
        let key = |j: isize| { let q = j.rem_euclid(n as isize) as usize; (k[q].0 + j.div_euclid(n as isize) as f32, k[q].1) };
        let i = if k[0].0 > t { -1 } else { i as isize };
        let (a, b, c, d) = (key(i - 1), key(i), key(i + 1), key(i + 2));
        let h = c.0 - b.0;
        let u = (t - b.0) / h;
        std::array::from_fn(|q| {
            // Slopes that never overshoot a key: a hand stops where it stops.
            let slope = |x: (f32, [f32; N]), y: (f32, [f32; N]), z: (f32, [f32; N])| {
                let (l, r) = ((y.1[q] - x.1[q]) / (y.0 - x.0), (z.1[q] - y.1[q]) / (z.0 - y.0));
                if l * r <= 0.0 { 0.0 } else { let (hl, hr) = (y.0 - x.0, z.0 - y.0); (l * hr + r * hl) / (hl + hr) * (3.0 * l.abs().min(r.abs()) / (l.abs().max(r.abs()))).min(1.0) }
            };
            let (m0, m1) = (slope(a, b, c) * h, slope(b, c, d) * h);
            let (p0, p1) = (b.1[q], c.1[q]);
            let (u2, u3) = (u * u, u * u * u);
            p0 * (2.0 * u3 - 3.0 * u2 + 1.0) + m0 * (u3 - 2.0 * u2 + u) + p1 * (3.0 * u2 - 2.0 * u3) + m1 * (u3 - u2)
        })
    }
}

/// Seen from the shoulder in the chest's frame, for an arm of length one:
/// towards the head, away from the chest, outwards; then where the elbow
/// points (same three) and where the palm faces (same three).
type Arm = Ring<9>;
/// Seen from the hip in the pelvis' frame, for a leg of length one: towards
/// the feet, away from the belly side, outwards; turned out, and pointed toes.
type Leg = Ring<5>;

struct Plan {
    seconds: f32,
    arm: Arm,
    leg: Leg,
    /// Left arm and leg this much of a loop later than the right ones.
    apart: f32,
    legs_apart: f32,
}

/// Seconds for one loop at an easy pace.
#[must_use]
pub fn seconds(s: Stroke) -> f32 {
    match s { Stroke::Crawl => 1.35, Stroke::Breast => 1.65, Stroke::Under => 2.0, Stroke::Tread => 1.55, Stroke::Flutter => 0.62 }
}

/// Metres made in one loop: what the game divides its speed by.
#[must_use]
pub fn metres(s: Stroke) -> f32 {
    match s { Stroke::Crawl => 2.2, Stroke::Breast => 1.7, Stroke::Under => 2.0, Stroke::Tread => 0.0, Stroke::Flutter => 0.6 }
}

fn plan(s: Stroke) -> Plan {
    let kick = |deep: f32| Ring(vec![(0.0, [1.0, -0.5 * deep, 0.06, 0.1, 1.0]), (0.28, [0.94, -1.05 * deep, 0.07, 0.1, 1.0]), (0.62, [1.0, deep, 0.06, 0.1, 0.9]), (0.80, [1.0, 0.45 * deep, 0.06, 0.1, 1.0])]);
    let (arm, leg, apart, legs_apart) = match s {
        Stroke::Crawl => (
            Ring(vec![
                // In ahead of the shoulder, long, then down and back past it.
                (0.00, [0.93, 0.10, 0.02, 0.1, -0.5, 0.9, -0.3, 0.9, 0.0]),
                (0.14, [0.985, 0.15, -0.02, 0.1, -0.4, 0.9, -0.2, 0.95, 0.0]),
                (0.28, [0.78, 0.47, 0.06, 0.4, -0.3, 0.9, -0.85, 0.5, 0.0]),
                (0.42, [0.18, 0.74, 0.02, 0.5, 0.0, 0.9, -1.0, 0.0, 0.0]),
                (0.54, [-0.45, 0.66, 0.02, 0.1, -0.2, 1.0, -1.0, 0.1, 0.0]),
                (0.63, [-0.90, 0.22, 0.12, -0.2, -0.7, 0.8, -0.6, 0.0, -0.7]),
                // Out by the thigh, elbow first, over the water.
                (0.74, [-0.52, 0.02, 0.42, 0.0, -0.80, 0.7, -0.5, 0.2, -0.8]),
                (0.86, [0.24, 0.10, 0.50, 0.2, -0.72, 0.8, -0.2, 0.9, -0.3]),
                (0.94, [0.70, 0.00, 0.24, 0.2, -0.65, 0.8, -0.2, 0.95, -0.1]),
            ]),
            kick(0.17), 0.5, 0.5),
        Stroke::Breast => (
            Ring(vec![
                // Long ahead, out, down and in under the chin, ahead again.
                (0.00, [0.97, 0.12, -0.10, 0.0, -0.2, 1.0, -0.1, 1.0, 0.1]),
                (0.16, [0.97, 0.12, -0.10, 0.0, -0.2, 1.0, -0.1, 1.0, 0.2]),
                (0.32, [0.82, 0.22, 0.38, 0.1, -0.3, 1.0, -0.5, 0.6, 0.6]),
                (0.45, [0.42, 0.52, 0.42, 0.4, -0.1, 0.9, -0.8, 0.3, -0.4]),
                (0.56, [0.16, 0.46, -0.06, -0.5, 0.4, 0.8, -0.2, 0.4, -0.9]),
                (0.68, [0.48, 0.32, -0.16, -0.5, 0.5, 0.7, -0.1, 0.8, -0.6]),
                (0.82, [0.93, 0.14, -0.11, 0.0, 0.1, 1.0, -0.1, 1.0, 0.0]),
            ]),
            Ring(vec![
                (0.00, [1.0, 0.02, 0.03, 0.1, 1.0]),
                (0.38, [1.0, 0.02, 0.03, 0.1, 1.0]),
                // Heels up to the seat, turned out, round and together.
                (0.62, [0.56, -0.24, 0.20, 0.5, 0.2]),
                (0.70, [0.58, -0.18, 0.36, 1.0, -0.6]),
                (0.80, [0.86, -0.02, 0.38, 0.8, -0.2]),
                (0.90, [0.985, 0.02, 0.10, 0.3, 0.8]),
            ]), 0.0, 0.0),
        Stroke::Under => (
            Ring(vec![
                (0.00, [0.98, 0.08, -0.12, 0.0, -0.2, 1.0, -0.1, 1.0, 0.1]),
                (0.12, [0.98, 0.08, -0.12, 0.0, -0.2, 1.0, -0.1, 1.0, 0.2]),
                (0.26, [0.78, 0.22, 0.44, 0.2, -0.3, 1.0, -0.6, 0.6, 0.5]),
                (0.37, [0.10, 0.60, 0.42, 0.4, 0.0, 1.0, -1.0, 0.1, 0.0]),
                (0.50, [-0.93, 0.18, 0.06, -0.1, -0.3, 1.0, -0.4, 0.1, -0.9]),
                (0.64, [-0.93, 0.16, 0.04, -0.1, -0.3, 1.0, -0.2, 0.1, -1.0]),
                // Back ahead close to the body, where the water minds least.
                (0.77, [0.02, 0.36, -0.10, -0.8, 0.0, 0.7, 0.0, -0.3, -0.9]),
                (0.89, [0.80, 0.22, -0.12, -0.2, 0.1, 1.0, -0.1, 1.0, -0.2]),
            ]),
            Ring(vec![
                (0.00, [1.0, 0.02, 0.03, 0.1, 1.0]),
                (0.62, [1.0, 0.0, 0.03, 0.1, 1.0]),
                (0.78, [0.60, -0.20, 0.18, 0.5, 0.2]),
                (0.84, [0.60, -0.16, 0.34, 1.0, -0.6]),
                (0.92, [0.88, -0.02, 0.34, 0.8, 0.0]),
            ]), 0.0, 0.0),
        Stroke::Tread => (
            Ring(vec![
                // Flat eights in front of the chest.
                (0.00, [-0.20, 0.62, 0.05, -0.8, -0.3, 0.6, -1.0, 0.0, 0.35]),
                (0.25, [-0.14, 0.58, 0.34, -0.8, -0.3, 0.6, -1.0, 0.0, 0.15]),
                (0.50, [-0.20, 0.52, 0.58, -0.8, -0.3, 0.6, -1.0, 0.0, -0.35]),
                (0.75, [-0.26, 0.58, 0.34, -0.8, -0.3, 0.6, -1.0, 0.0, -0.15]),
            ]),
            Ring(vec![
                // Each shin sweeps a circle below a raised thigh.
                (0.00, [0.80, 0.24, 0.14, 0.3, 0.7]),
                (0.25, [0.70, 0.02, 0.16, 0.6, 0.2]),
                (0.50, [0.64, 0.10, 0.36, 0.9, -0.3]),
                (0.75, [0.76, 0.28, 0.32, 0.6, 0.2]),
            ]), 0.0, 0.5),
        Stroke::Flutter => (
            Ring(vec![(0.0, [0.985, 0.10, -0.12, 0.0, -0.2, 1.0, 0.0, 1.0, 0.0]), (0.5, [0.98, 0.12, -0.12, 0.0, -0.2, 1.0, 0.0, 1.0, 0.0])]),
            kick(0.20), 0.0, 0.5),
    };
    Plan { seconds: seconds(s), arm, leg, apart, legs_apart }
}

fn bump(x: f32, at: f32, wide: f32) -> f32 {
    let d = (x - at + 0.5).rem_euclid(1.0) - 0.5;
    let u = (1.0 - (d / wide).powi(2)).max(0.0);
    u * u
}

/// A swimmer's body, ready to be asked for any moment.
pub struct Swimmer {
    pub sk: Skeleton,
    plans: Vec<Plan>,
    joints: [usize; 7],
    /// Shoulder, arm, forearm, hand; leg, shin, foot, toes.
    arms: [[usize; 4]; 2],
    legs: [[usize; 4]; 2],
}

impl Default for Swimmer {
    fn default() -> Self {
        let sk = crate::own::skeleton();
        let j = |n: &str| sk.names.iter().position(|m| m == n).expect("our own skeleton");
        let side = |names: [&str; 4]| ["Left", "Right"].map(|s| names.map(|n| j(&format!("{s}{n}"))));
        Self { joints: ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"].map(j), arms: side(["Shoulder", "Arm", "ForeArm", "Hand"]), legs: side(["Leg", "Shin", "Foot", "ToeBase"]), plans: ALL.map(plan).into(), sk }
    }
}

impl Swimmer {
    /// `phase` counts loops. `ease` is 0 for a sprint and 1 for an easy pace
    /// (longer glides roll less). `climb` tips the body up or down, radians.
    pub fn at(&self, s: Stroke, phase: f32, climb: f32, out: &mut Moment) {
        let p = &self.plans[ALL.iter().position(|a| *a == s).unwrap_or(0)];
        let sk = &self.sk;
        let x = phase.rem_euclid(1.0);
        out.rot.clear();
        out.rot.resize(sk.len(), Quat::IDENTITY);
        // Right arm leads the loop; the body rolls towards the arm that reaches.
        let wave = |lag: f32| (TAU * (x - lag)).cos();
        // How far the trunk is tipped ahead, roll of hips and chest (positive:
        // left side down), arch of the back, and hips under the surface.
        let (tip, hips_roll, chest_roll, arch, depth) = match s {
            Stroke::Crawl => (FRAC_PI_2 - 0.07, -0.42 * wave(0.13), -0.70 * wave(0.12), 0.09, 0.11),
            Stroke::Breast => {
                // The chest comes up to breathe while the arms sweep in.
                let up = bump(x, 0.57, 0.26);
                (FRAC_PI_2 - 0.05 - 0.22 * up, 0.0, 0.0, 0.05 + 0.26 * up, 0.15 + 0.09 * up)
            }
            Stroke::Under => (FRAC_PI_2 - 0.02 + 0.05 * wave(0.4), 0.0, 0.0, 0.06 + 0.05 * wave(0.9), 0.0),
            Stroke::Tread => (0.20 + 0.03 * wave(0.2), 0.05 * wave(0.3), 0.0, 0.0, 0.60 + 0.012 * (2.0 * TAU * x).cos()),
            Stroke::Flutter => (FRAC_PI_2 - 0.06, 0.05 * wave(0.0), -0.04 * wave(0.0), 0.05, 0.0),
        };
        let [hips, s1, s2, chest, n1, n2, head] = self.joints;
        out.rot[hips] = Quat::from_rotation_x(tip - climb) * Quat::from_rotation_y(-hips_roll);
        for j in [s1, s2, chest] {
            out.rot[j] = Quat::from_rotation_y(-(chest_roll - hips_roll) / 3.0) * Quat::from_rotation_x(-arch / 3.0);
        }
        // Eyes: ahead and down. A crawler keeps the head still while the body
        // rolls and turns it along to breathe on the right.
        let (nod, turn) = match s {
            Stroke::Crawl => (-0.40 * (1.0 - 0.4 * bump(x, 0.70, 0.24)), chest_roll * 0.9 * (1.0 - bump(x, 0.70, 0.24)) - 0.75 * bump(x, 0.70, 0.24)),
            Stroke::Breast => (-0.42 + 0.10 * bump(x, 0.57, 0.26), 0.0),
            Stroke::Under | Stroke::Flutter => (-0.55, 0.0),
            Stroke::Tread => (-0.14, 0.0),
        };
        for (j, k) in [(n1, 0.35), (n2, 0.35), (head, 0.30)] {
            out.rot[j] = Quat::from_rotation_y(turn * k) * Quat::from_rotation_x(nod * k);
        }
        out.root = Vec3::new(0.0, -depth, 0.0);
        sk.fk(out.root, &out.rot, &mut out.globals);

        out.push = 0.0;
        for k in 0..2 {
            let side = if k == 0 { 1.0 } else { -1.0 };
            // Arms.
            let t = x + if k == 0 { p.apart } else { 0.0 };
            let v = p.arm.at(t);
            let next = p.arm.at(t + 0.01);
            let [clav, arm, fore, hand] = self.arms[k];
            // The collar bone lifts with a hand that reaches past the head.
            let (ahead, front) = (v[0].max(0.0).powi(2), (v[1] - 0.3).max(0.0));
            out.rot[clav] = Quat::from_rotation_z(side * 0.42 * ahead) * Quat::from_rotation_y(-side * 0.28 * front);
            sk.fk(out.root, &out.rot, &mut out.globals);
            let frame = out.globals.rot[chest];
            let seen = |a: f32, b: f32, c: f32| frame * Vec3::new(c * side, a, b);
            let long = sk.offsets[fore].length() + sk.offsets[hand].length();
            let target = out.globals.pos[arm] + seen(v[0], v[1], v[2]) * long;
            self.limb([arm, fore, hand], target, seen(v[3], v[4], v[5]), Vec3::X * side, Vec3::NEG_Z, out);
            // The palm turns about the forearm; the wrist gives the rest.
            let g = &out.globals;
            let palm = seen(v[6], v[7], v[8]).normalize_or(Vec3::NEG_Y);
            let along = g.rot[fore] * Vec3::X * side;
            let flat = (palm - along * palm.dot(along)).normalize_or(g.rot[fore] * Vec3::NEG_Y);
            let want = basis(Vec3::X * side, Vec3::NEG_Y, along, flat);
            let twist = turn_about(g.rot[fore].inverse() * want, Vec3::X * side).clamp(-1.35, 1.35);
            out.rot[fore] = (out.rot[fore] * Quat::from_axis_angle(Vec3::X * side, twist)).normalize();
            // Fingers trail behind a hand that pulls, a little.
            let bent = (palm.dot(along) * 0.9).clamp(-0.55, 0.55);
            out.rot[hand] = Quat::from_axis_angle(Vec3::Z * side, bent);
            // Pushing: moving to the feet, under the body.
            let speed = (v[0] - next[0]).max(0.0) / 0.01 / p.seconds;
            out.push = out.push.max((speed * 0.35 * (v[1] * 2.0).clamp(0.0, 1.0)).min(1.0));

            // Legs. A crawler's feet beat three times for each arm.
            let beats = if s == Stroke::Crawl { 3.0 } else { 1.0 };
            let t = x * beats + if k == 0 { p.legs_apart } else { 0.0 };
            let v = p.leg.at(t);
            let [leg, shin, foot, toe] = self.legs[k];
            let frame = out.globals.rot[hips];
            let long = sk.offsets[shin].length() + sk.offsets[foot].length();
            let target = out.globals.pos[leg] + frame * Vec3::new(v[2] * side, -v[0], v[1]) * long;
            // Knees point to the belly side and outwards as they open.
            let knee = frame * Vec3::new(side * (0.10 + 0.75 * v[3]), 0.0, 1.0);
            self.limb([leg, shin, foot], target, knee, Vec3::NEG_Y, Vec3::Z, out);
            out.rot[foot] = Quat::from_rotation_y(side * 0.55 * v[3].clamp(0.0, 1.0)) * Quat::from_rotation_x(0.80 * v[4]);
            out.rot[toe] = Quat::from_rotation_x(0.18 * v[4]);
            if beats == 1.0 && s != Stroke::Flutter {
                let n = p.leg.at(t + 0.01);
                out.push = out.push.max(((n[0] - v[0]).max(0.0) / 0.01 / p.seconds * 0.35).min(1.0));
            }
        }
        sk.fk(out.root, &out.rot, &mut out.globals);
    }

    /// Two bones to `target`, the middle joint towards `pole`. `bone` is the
    /// way they point at rest and `out_way` the side the middle joint is on.
    /// The last bit of reach is eased into, so nothing snaps straight.
    fn limb(&self, [a, b, c]: [usize; 3], target: Vec3, pole: Vec3, bone: Vec3, out_way: Vec3, m: &mut Moment) {
        let sk = &self.sk;
        let (la, lb) = (sk.offsets[b].length(), sk.offsets[c].length());
        let from = m.globals.pos[a];
        let to = target - from;
        let d = to.length().max(1e-3);
        let (soft, rest) = ((la + lb) * 0.97, (la + lb) * 0.028);
        let long = if d > soft { soft + rest * (1.0 - (-(d - soft) / rest).exp()) } else { d.max((la - lb).abs() + 0.05) };
        let dir = to / d;
        let side = (pole - dir * pole.dot(dir)).normalize_or(dir.any_orthonormal_vector());
        let cos = ((la * la + long * long - lb * lb) / (2.0 * la * long)).clamp(-1.0, 1.0);
        let mid = dir * (la * cos) + side * (la * (1.0 - cos * cos).sqrt());
        let end = dir * long;
        // Both bones fold in the plane of the limb.
        let (up, low) = (mid.normalize(), (end - mid).normalize());
        let away = |d: Vec3| (side - d * side.dot(d)).normalize_or(d.any_orthonormal_vector());
        let upper = basis(bone, out_way, up, away(up));
        let lower = basis(bone, out_way, low, away(low));
        let parent = sk.parents[a].map_or(Quat::IDENTITY, |p| m.globals.rot[p]);
        m.rot[a] = (parent.inverse() * upper).normalize();
        m.rot[b] = (upper.inverse() * lower).normalize();
        sk.fk(m.root, &m.rot, &mut m.globals);
    }
}

/// The turn that takes two directions at right angles to two others.
fn basis(a: Vec3, b: Vec3, to_a: Vec3, to_b: Vec3) -> Quat {
    let m = Mat3::from_cols(a, b, a.cross(b));
    Quat::from_mat3(&(Mat3::from_cols(to_a, to_b, to_a.cross(to_b)) * m.transpose())).normalize()
}

/// How far a turn goes about one axis.
fn turn_about(q: Quat, axis: Vec3) -> f32 {
    let a = 2.0 * q.xyz().dot(axis).atan2(q.w);
    crate::skeleton::wrap_pi(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comfort::Body;

    fn each(mut f: impl FnMut(Stroke, usize, &Moment, &Swimmer)) {
        let s = Swimmer::default();
        let mut m = Moment::default();
        for k in ALL {
            for i in 0..=120 {
                s.at(k, i as f32 / 120.0, 0.0, &mut m);
                f(k, i, &m, &s);
            }
        }
    }

    /// Hands and feet never jump and the loop closes.
    #[test]
    fn strokes_flow() {
        let mut last: Option<(Stroke, Globals)> = None;
        let mut first: Option<Globals> = None;
        each(|k, i, m, s| {
            let step = seconds(k) / 120.0;
            if let Some((q, g)) = &last && *q == k {
                for j in 0..s.sk.len() {
                    let v = m.globals.pos[j].distance(g.pos[j]) / step;
                    assert!(v < 9.0, "{k:?} {i} {} {v:.1} m/s", s.sk.names[j]);
                }
            }
            if i == 0 { first = Some(m.globals.clone()) }
            if i == 120 {
                for (a, b) in m.globals.pos.iter().zip(&first.as_ref().unwrap().pos) { assert!(a.distance(*b) < 1e-3) }
            }
            last = Some((k, m.globals.clone()));
        });
    }

    #[test]
    fn strokes_are_easy_on_the_joints() {
        let body = Body::human(&crate::own::skeleton());
        let mut worst: std::collections::BTreeMap<String, (f32, usize, [f32; 3])> = Default::default();
        each(|k, i, m, s| {
            for j in 1..s.sk.len() {
                let p = body.pain(&m.globals, j);
                let e = worst.entry(format!("{k:?} {}", s.sk.names[j])).or_default();
                if p > e.0 { *e = (p, i, body.rules[j].unwrap().read(m.rot[j])) }
            }
        });
        let bad: Vec<_> = worst.iter().filter(|x| x.1.0 > 1.0).collect();
        assert!(bad.is_empty(), "{bad:#.2?}");
    }

    /// (A swimmer's head makes a hollow in the water a few centimetres deep.)
    /// The face is under water while the crawl pulls and out of it to breathe,
    /// and an arm that comes back does so over the water.
    #[test]
    fn a_crawler_breathes_and_recovers_over_the_water() {
        let s = Swimmer::default();
        let mut m = Moment::default();
        let head = s.sk.find(&["Head"]).unwrap();
        let mouth = |m: &Moment| m.globals.pos[head] + m.globals.rot[head] * Vec3::new(0.0, 0.03, 0.10);
        s.at(Stroke::Crawl, 0.20, 0.0, &mut m);
        assert!(mouth(&m).y < -0.04, "{}", mouth(&m));
        s.at(Stroke::Crawl, 0.70, 0.0, &mut m);
        assert!(mouth(&m).y > -0.03, "{}", mouth(&m));
        s.at(Stroke::Crawl, 0.82, 0.0, &mut m);
        let hand = s.sk.find(&["RightHand"]).unwrap();
        assert!(m.globals.pos[hand].y > 0.0, "{}", m.globals.pos[hand]);
    }
}
