// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Going down in a storm and digging oneself out again: thrown to the knees,
//! curled up with the arms over the head, heaving against the load, digging
//! upwards hand over hand, and climbing out over the rim. No clips.
//!
//! Every move is a few moments that say where hips, hands and feet are; the
//! limbs follow, and each joint keeps to what [`crate::comfort`] allows.

use crate::ik::limb;
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// From standing to curled up on the knees.
    Fall,
    /// Curled up, shoving against what lies on top. A loop.
    Heave,
    /// On the knees, hand over hand upwards. A loop.
    Dig,
    /// Hands on the rim, a foot up, and out.
    Climb,
    /// Leaning into a gale, an arm before the face.
    Brace,
    /// Off the ground: arms and legs reach for something to hold. A loop.
    Swept,
    /// Up from the belly: onto hands and knees, a foot forward, and standing.
    Rise,
    /// Up from the back: sitting, a crouch over the feet, and standing. The body goes ahead by [`gone_ahead`].
    Sit,
}

pub const ALL: [Act; 8] = [Act::Fall, Act::Heave, Act::Dig, Act::Climb, Act::Brace, Act::Swept, Act::Rise, Act::Sit];

/// Seconds an act takes, once round for the loops.
pub fn seconds(a: Act) -> f32 {
    match a {
        Act::Fall => 1.7,
        Act::Heave => 1.3,
        Act::Dig => 1.2,
        Act::Climb => 2.4,
        Act::Brace => 1.6,
        Act::Swept => 1.5,
        Act::Rise => 2.6,
        Act::Sit => 2.8,
    }
}

/// How high the rim is that they climb out over, and how far ahead they stand
/// afterwards, metres for a body of 1.75 m.
pub const RIM: [f32; 2] = [0.30, 0.46];

/// Share of [`RIM`] that a climber has behind them. The pose leaves it out, so
/// whoever shows it moves the body along by as much.
pub fn climbed(t: f32) -> f32 {
    let x = ((t - 0.40) / 0.55).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How far someone who sits up and stands ([`Act::Sit`]) has come ahead of where their hips lay,
/// metres for a body of 1.75 m. The pose leaves it out.
pub fn gone_ahead(t: f32) -> f32 {
    let x = ((t - 0.42) / 0.45).clamp(0.0, 1.0);
    0.40 * x * x * (3.0 - 2.0 * x)
}

/// Hips forward and up; trunk tipped ahead, back curled, head nodded, chest
/// turned; left hand, right hand (outward, up, ahead); left ankle, right ankle
/// (ahead, up) and how far the toes point down.
type Key = [f32; 18];

const STAND: Key = [0.0, 0.92, 0.04, 0.0, 0.0, 0.0, 0.25, 0.84, 0.08, 0.25, 0.84, 0.08, 0.0, 0.08, 0.0, 0.0, 0.08, 0.0];
const CURL: Key = [-0.24, 0.37, 0.98, 0.62, 0.30, 0.0, 0.08, 0.27, 0.47, 0.10, 0.24, 0.49, -0.28, 0.13, 1.40, -0.28, 0.13, 1.40];
const SHOVE: Key = [-0.13, 0.44, 0.92, 0.22, 0.15, 0.10, 0.23, 0.78, 0.68, 0.24, 0.72, 0.70, -0.28, 0.13, 1.40, -0.28, 0.13, 1.40];
const KNEEL: Key = [0.05, 0.53, 0.28, 0.12, -0.15, 0.0, 0.22, 1.36, 0.42, 0.40, 0.98, 0.46, -0.28, 0.13, 1.40, -0.28, 0.13, 1.40];

/// Moments on the way, joined without corners.
fn along(keys: &[(f32, Key)], t: f32) -> Key {
    let n = keys.len();
    let t = t.clamp(keys[0].0, keys[n - 1].0);
    let i = (0..n - 1).rfind(|i| keys[*i].0 <= t).unwrap_or(0);
    let (b, c) = (&keys[i], &keys[i + 1]);
    let h = c.0 - b.0;
    let u = (t - b.0) / h;
    std::array::from_fn(|q| {
        // no overshoot: a hand that stops, stops
        let slope = |i: usize| {
            if i == 0 || i + 1 >= n {
                return 0.0;
            }
            let (x, y, z) = (&keys[i - 1], &keys[i], &keys[i + 1]);
            let (l, r) = ((y.1[q] - x.1[q]) / (y.0 - x.0), (z.1[q] - y.1[q]) / (z.0 - y.0));
            if l * r <= 0.0 { 0.0 } else { 2.0 * l * r / (l + r) }
        };
        let (p, r, m, k) = (b.1[q], c.1[q], slope(i) * h, slope(i + 1) * h);
        let (u2, u3) = (u * u, u * u * u);
        p * (2.0 * u3 - 3.0 * u2 + 1.0) + m * (u3 - 2.0 * u2 + u) + r * (3.0 * u2 - 2.0 * u3) + k * (u3 - u2)
    })
}

fn mix(a: &Key, b: &Key, t: f32) -> Key {
    std::array::from_fn(|q| a[q] + (b[q] - a[q]) * t)
}

/// `t` from 0 to 1.
fn moment(a: Act, t: f32) -> Key {
    match a {
        Act::Fall => {
            // an arm before the face, a leg gives way, down on the knees, the hands catch it
            let brace: Key = [-0.03, 0.85, 0.32, 0.25, 0.30, 0.15, 0.04, 1.36, 0.36, 0.22, 1.20, 0.40, 0.22, 0.08, 0.0, -0.22, 0.17, 0.60];
            let buckle: Key = [-0.02, 0.64, 0.50, 0.30, 0.25, 0.20, 0.24, 0.74, 0.56, 0.30, 0.62, 0.58, 0.20, 0.08, 0.0, -0.28, 0.175, 1.35];
            let hands: Key = [-0.04, 0.50, 0.92, 0.25, -0.05, 0.05, 0.24, 0.17, 0.62, 0.24, 0.15, 0.60, -0.26, 0.14, 1.35, -0.28, 0.13, 1.40];
            along(&[(0.0, STAND), (0.22, brace), (0.48, buckle), (0.70, hands), (1.0, CURL)], t)
        }
        Act::Heave => {
            // slowly under the load, one hard shove, and down again
            let w = (TAU * (t - 0.12 * (TAU * t).sin())).cos();
            let mut k = mix(&CURL, &SHOVE, 0.5 - 0.5 * w);
            k[5] += 0.12 * (TAU * t).sin();
            k
        }
        Act::Dig => {
            // one hand reaches up while the other pulls the sand down and aside
            let s = (TAU * t).sin();
            let mut k = KNEEL;
            for (h, p) in [(6, 0.0), (9, 0.5)] {
                let a = TAU * (t + p);
                k[h] = 0.27 + 0.13 * (a + 1.0).sin().max(-0.6);
                k[h + 1] = 1.16 + 0.24 * a.cos();
                k[h + 2] = 0.46 + 0.08 * a.sin();
            }
            k[1] += 0.015 * (2.0 * TAU * t).cos();
            k[5] = 0.22 * s;
            k
        }
        Act::Brace => {
            let mut k: Key = [-0.04, 0.80, 0.34, 0.28, 0.22, 0.12, 0.06, 1.30, 0.38, 0.30, 0.92, 0.30, 0.20, 0.08, 0.0, -0.30, 0.13, 0.45];
            let s = (TAU * t).sin();
            k[1] += 0.015 * s;
            k[2] += 0.05 * s;
            k[7] += 0.03 * (TAU * t + 1.0).sin();
            k[10] += 0.06 * (TAU * t + 2.0).sin();
            k
        }
        Act::Swept => {
            // arms go round, one behind the other, and the legs run on nothing
            let mut k: Key = [0.0, 1.02, 0.10, -0.18, -0.12, 0.0, 0.50, 1.22, 0.20, 0.50, 1.22, 0.20, 0.0, 0.36, 0.35, 0.0, 0.36, 0.35];
            for (h, l, p) in [(6, 12, 0.0), (9, 15, 0.42)] {
                let a = TAU * (t + p);
                k[h] += 0.07 * (a * 2.0).sin();
                k[h + 1] += 0.20 * a.cos();
                k[h + 2] += 0.12 * a.sin();
                k[l] = 0.04 + 0.26 * (a + 0.8).sin();
                k[l + 1] = 0.36 + 0.10 * (a + 2.2).sin();
                k[l + 2] += 0.25 * (a + 2.2).sin();
            }
            k[5] = 0.18 * (TAU * t).sin();
            k
        }
        Act::Rise => {
            let flat: Key = [0.0, 0.195, 1.42, -0.22, -0.35, 0.0, 0.34, 0.10, 0.62, 0.34, 0.10, 0.62, -0.87, 0.13, 1.45, -0.87, 0.13, 1.45];
            let press: Key = [-0.06, 0.46, 1.12, -0.05, -0.30, 0.0, 0.27, 0.17, 0.46, 0.27, 0.17, 0.46, -0.64, 0.15, 1.42, -0.64, 0.15, 1.42];
            let fours: Key = [-0.18, 0.50, 1.15, 0.05, -0.30, 0.0, 0.24, 0.185, 0.36, 0.24, 0.185, 0.36, -0.48, 0.13, 1.40, -0.48, 0.13, 1.40];
            let foot: Key = [-0.06, 0.56, 0.62, 0.20, -0.20, -0.08, 0.20, 0.58, 0.38, 0.26, 0.42, 0.40, 0.26, 0.08, 0.0, -0.38, 0.14, 1.30];
            let push: Key = [0.06, 0.78, 0.46, 0.16, -0.12, -0.04, 0.20, 0.72, 0.36, 0.25, 0.70, 0.36, 0.20, 0.08, 0.0, -0.16, 0.16, 0.80];
            along(&[(0.0, flat), (0.22, press), (0.42, fours), (0.66, foot), (0.84, push), (1.0, STAND)], t)
        }
        Act::Sit => {
            let back: Key = [0.0, 0.17, -1.40, 0.05, 0.14, 0.0, 0.62, 0.12, -0.36, 0.62, 0.12, -0.36, 0.80, 0.11, -1.0, 0.80, 0.11, -1.0];
            let half: Key = [0.0, 0.16, -0.72, 0.30, 0.30, 0.0, 0.50, 0.17, -0.10, 0.50, 0.17, -0.10, 0.66, 0.10, -0.5, 0.62, 0.10, -0.5];
            let sat: Key = [0.0, 0.17, -0.30, 0.50, 0.05, 0.0, 0.28, 0.42, 0.34, 0.28, 0.44, 0.38, 0.46, 0.08, 0.0, 0.42, 0.08, 0.0];
            let crouch: Key = [0.21, 0.50, 0.24, 0.60, -0.20, 0.0, 0.30, 0.30, 0.66, 0.24, 0.36, 0.74, 0.44, 0.08, 0.0, 0.40, 0.08, 0.10];
            let push: Key = [0.36, 0.72, 0.62, 0.22, -0.15, 0.0, 0.20, 0.62, 0.66, 0.20, 0.62, 0.66, 0.42, 0.08, 0.0, 0.40, 0.08, 0.0];
            let mut up = STAND;
            for q in [0, 8, 11, 12, 15] {
                up[q] += 0.40;
            }
            let mut k = along(&[(0.0, back), (0.18, half), (0.38, sat), (0.62, crouch), (0.80, push), (1.0, up)], t);
            for q in [0, 8, 11, 12, 15] {
                k[q] -= gone_ahead(t);
            }
            k
        }
        Act::Climb => {
            let rim: Key = [0.08, 0.55, 0.70, 0.12, -0.35, 0.0, 0.30, 0.52, 0.62, 0.30, 0.52, 0.60, -0.28, 0.13, 1.40, -0.28, 0.13, 1.40];
            let foot: Key = [0.10, 0.75, 0.62, 0.22, -0.40, -0.08, 0.32, 0.50, 0.64, 0.30, 0.50, 0.66, 0.40, 0.38, 0.0, -0.26, 0.14, 1.20];
            let over: Key = [0.34, 0.96, 0.68, 0.20, -0.30, -0.05, 0.16, 0.86, 0.52, 0.30, 0.70, 0.66, 0.44, 0.38, 0.0, 0.02, 0.44, 0.70];
            let mut up = STAND;
            for q in [0, 8, 11, 12, 15] {
                up[q] += RIM[1];
            }
            for q in [1, 7, 10, 13, 16] {
                up[q] += RIM[0];
            }
            let mut k = along(&[(0.0, moment(Act::Dig, 0.0)), (0.20, rim), (0.45, foot), (0.70, over), (1.0, up)], t);
            let gone = climbed(t);
            for q in [0, 8, 11, 12, 15] {
                k[q] -= RIM[1] * gone;
            }
            for q in [1, 7, 10, 13, 16] {
                k[q] -= RIM[0] * gone;
            }
            k
        }
    }
}

/// A body to ask for any moment. The ground they kneel on is at height 0, they
/// face +Z, on [`crate::own::skeleton`].
#[derive(Clone, Debug)]
pub struct Digger {
    pub sk: Skeleton,
    pub(crate) scale: f32,
    pub(crate) trunk: [usize; 7],
    pub(crate) arms: [[usize; 5]; 2],
    pub(crate) legs: [[usize; 5]; 2],
}

impl Default for Digger {
    fn default() -> Self {
        Self::sized(1.0)
    }
}

impl Digger {
    /// For a body whose legs are `scale` times those of [`crate::own::skeleton`].
    pub fn sized(scale: f32) -> Self {
        let sk = crate::own::skeleton().scaled(scale);
        let j = |n: &str| sk.names.iter().position(|m| m == n).unwrap_or(0);
        let side = |names: [&str; 5]| ["Left", "Right"].map(|s| names.map(|n| j(&format!("{s}{n}"))));
        Self { trunk: ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"].map(j), arms: side(["Shoulder", "Arm", "ForeArm", "Hand", "HandEnd"]), legs: side(["Leg", "Shin", "Foot", "ToeBase", "ToeEnd"]), sk, scale }
    }

    /// `t` runs from 0 to 1; loops go on past it.
    pub fn at(&self, act: Act, t: f32, out: &mut Globals) {
        let t = if matches!(act, Act::Heave | Act::Dig | Act::Brace | Act::Swept) { t.rem_euclid(1.0) } else { t.clamp(0.0, 1.0) };
        self.show(&moment(act, t), out);
    }

    /// From digging low to digging high: `up` 0 is [`Act::Heave`], 1 is [`Act::Dig`].
    pub fn between(&self, up: f32, t: f32, out: &mut Globals) {
        self.show(&mix(&moment(Act::Heave, t.rem_euclid(1.0)), &moment(Act::Dig, t.rem_euclid(1.0)), up.clamp(0.0, 1.0)), out);
    }

    fn show(&self, k: &Key, g: &mut Globals) {
        let sk = &self.sk;
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let [hips, s1, s2, chest, n1, n2, head] = self.trunk;
        rot[hips] = Quat::from_rotation_y(k[5] * 0.3) * Quat::from_rotation_x(k[2]);
        for j in [s1, s2, chest] {
            rot[j] = Quat::from_rotation_y(k[5] * 0.25) * Quat::from_rotation_x(k[3] / 3.0);
        }
        for j in [n1, n2, head] {
            rot[j] = Quat::from_rotation_y(-k[5] * 0.2) * Quat::from_rotation_x(k[4] / 3.0);
        }
        let hand = |s: usize| Vec3::new(k[6 + 3 * s] * if s == 0 { 1.0 } else { -1.0 }, k[7 + 3 * s], k[8 + 3 * s]) * self.scale;
        // the collar bones go up with the arms
        let root = Vec3::new(0.0, k[1], k[0]) * self.scale;
        sk.fk(root, &rot, g);
        for s in 0..2 {
            let side = if s == 0 { 1.0 } else { -1.0 };
            let [clav, arm, ..] = self.arms[s];
            let to = g.rot[chest].inverse() * (hand(s) - g.pos[arm]);
            rot[clav] = Quat::from_rotation_z(side * (to.y * 0.75).clamp(-0.08, 0.40)) * Quat::from_rotation_y(-side * (to.z * 0.6).clamp(0.0, 0.26));
        }
        sk.fk(root, &rot, g);
        for s in 0..2 {
            let side = if s == 0 { 1.0 } else { -1.0 };
            let [_, arm, fore, wrist, _] = self.arms[s];
            let goal = hand(s);
            // elbows hang out and down, and spread when the hands are high
            let high = ((g.rot[chest].inverse() * (goal - g.pos[arm])).y / 0.45).clamp(0.0, 1.0);
            let out = g.rot[chest] * Vec3::new(side * (0.75 + 0.35 * high), -0.65 + 0.35 * high, -0.25 + 0.35 * high);
            limb(sk, g, [arm, fore, wrist], goal, out);
            g.rot[wrist] = g.rot[fore];
            let [leg, shin, foot, toe, end] = self.legs[s];
            let [z, y, down] = [k[12 + 3 * s], k[13 + 3 * s], k[14 + 3 * s]];
            let x = side * (0.10 + 0.03 * down.min(1.0));
            // toes stay on the ground when the heel is up, and the heel makes room for them
            let bent = Quat::from_rotation_x(down - (down * 0.8).clamp(0.0, 0.85));
            let tip = Quat::from_rotation_x(down) * sk.offsets[toe] + bent * sk.offsets[end];
            let ankle = Vec3::new(x, y, z) * self.scale;
            limb(sk, g, [leg, shin, foot], ankle.with_y(ankle.y.max(-tip.y - 0.015)), {
                // flat on the belly the knees point down, sitting they point up
                let back = -(ankle - g.pos[leg]).normalize_or_zero().z;
                let ahead = (-back - 0.60).max(0.0);
                Vec3::new(side * 0.16, -0.05 - 4.0 * (back - 0.72).max(0.0) + 5.0 * ahead, 1.0 - 2.5 * (back - 0.72).max(0.0) - 2.0 * ahead)
            });
            g.rot[foot] = Quat::from_rotation_x(down);
            g.rot[toe] = bent;
        }
        for (j, r) in rot.iter_mut().enumerate().take(sk.len()) {
            let limb = self.arms.iter().chain(&self.legs).any(|l| l.contains(&j));
            if limb && let Some(p) = sk.parents[j] {
                *r = (g.rot[p].inverse() * g.rot[j]).normalize();
            }
        }
        // ends of hands and toes go with what they sit on
        for l in self.arms.iter().chain(&self.legs) {
            rot[l[4]] = Quat::IDENTITY;
        }
        sk.fk(root, &rot, g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comfort::Body;

    fn each(mut f: impl FnMut(Act, usize, &Globals, &Digger)) {
        let d = Digger::default();
        let mut g = Globals::default();
        for a in ALL {
            for i in 0..=100 {
                d.at(a, i as f32 / 100.0, &mut g);
                f(a, i, &g, &d);
            }
        }
    }

    #[test]
    fn nothing_jumps_and_each_act_begins_where_the_last_one_ended() {
        let mut last: Option<(Act, Globals)> = None;
        each(|a, i, g, d| {
            let step = seconds(a) / 100.0;
            if let Some((b, l)) = &last && *b == a {
                for j in 0..d.sk.len() {
                    let v = g.pos[j].distance(l.pos[j]) / step;
                    assert!(v < 7.5, "{a:?} {i} {} {v:.1} m/s", d.sk.names[j]);
                }
            }
            last = Some((a, g.clone()));
        });
        let d = Digger::default();
        let at = |a, t| { let mut g = Globals::default(); d.at(a, t, &mut g); g };
        for (a, b) in [(at(Act::Fall, 1.0), at(Act::Heave, 0.0)), (at(Act::Dig, 0.0), at(Act::Climb, 0.0))] {
            for (p, q) in a.pos.iter().zip(&b.pos) {
                assert!(p.distance(*q) < 1e-3);
            }
        }
    }

    /// Nothing goes through the ground: soft sand gives a few centimetres.
    #[test]
    fn they_stay_above_what_they_kneel_on() {
        each(|a, i, g, d| {
            for j in 0..d.sk.len() {
                let n = &d.sk.names[j];
                let thick = if n.contains("Head") { 0.06 } else if n.contains("HandEnd") { 0.0 } else if n.contains("Toe") { -0.02 } else { 0.02 };
                assert!(g.pos[j].y > thick, "{a:?} {i} {n} at {:.2}", g.pos[j]);
            }
        });
    }

    #[test]
    fn it_is_hard_work_but_does_not_hurt() {
        let body = Body::human(&crate::own::skeleton());
        let mut worst: std::collections::BTreeMap<String, (f32, usize, [f32; 3])> = Default::default();
        each(|a, i, g, d| {
            for j in 1..d.sk.len() {
                let p = body.pain(g, j);
                let e = worst.entry(format!("{a:?} {}", d.sk.names[j])).or_default();
                if p > e.0 {
                    let turn = d.sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]);
                    *e = (p, i, body.rules[j].map_or([0.0; 3], |r| r.read(turn)));
                }
            }
        });
        let bad: Vec<_> = worst.iter().filter(|x| x.1.0 > 1.0).collect();
        assert!(bad.is_empty(), "{bad:#.2?}");
    }
}
