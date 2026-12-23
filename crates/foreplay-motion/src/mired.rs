// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Stuck in quicksand: upright with the legs held fast, fighting it, leaning
//! back until the sand carries the trunk and the legs come up one after the
//! other, or hauling oneself out on the belly by a rope. No clips.
//!
//! One number says how somebody lies in it: 0 upright, 1 flat on the back,
//! -1 flat on the belly. Whoever works out the forces turns that number, and
//! the body shows it. The hips stand at a fixed height over the soles, as if
//! the sand were not there, so the body can be put down as deep as it is.

use crate::buried::Digger;
use crate::ik::limb;
use crate::skeleton::Globals;
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

/// What they do about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    /// Quite still, the arms out on the sand.
    Rest,
    /// Kicking and beating about. A loop of about 0.9 s.
    Thrash,
    /// Slow small stirs of legs and hands, one side after the other. A loop of about 2.2 s.
    Wriggle,
    /// Hand over hand along a rope or over a plank. A loop of about 1.7 s.
    Haul,
}

pub const ALL: [Work; 4] = [Work::Rest, Work::Thrash, Work::Wriggle, Work::Haul];

/// Seconds once round.
pub fn seconds(w: Work) -> f32 {
    match w {
        Work::Rest => 3.4,
        Work::Thrash => 0.9,
        Work::Wriggle => 2.2,
        Work::Haul => 1.7,
    }
}

/// Height of the hips over the soles, metres for a body of 1.75 m.
pub const HIPS: f32 = 0.92;

/// Lean of the trunk ahead, curl of the back, nod, twist; left hand and right
/// hand out, up and ahead of the hips in the axes of the leaning trunk; then
/// for each leg how far the foot swings ahead, how long the leg is (1 is
/// stretched) and how far the toes point.
type Key = [f32; 16];

const UPRIGHT: Key = [0.10, 0.10, 0.10, 0.0, 0.46, 0.34, 0.20, 0.46, 0.34, 0.20, 0.02, 0.99, 0.0, 0.06, 0.98, 0.0];
const HALF_BACK: Key = [-0.55, 0.10, 0.36, 0.0, 0.62, 0.36, 0.05, 0.62, 0.36, 0.05, 0.52, 0.86, 0.10, 0.60, 0.84, 0.10];
const BACK: Key = [-1.36, 0.05, 0.14, 0.0, 0.66, 0.40, 0.03, 0.66, 0.40, 0.03, 1.42, 0.97, 0.35, 1.47, 0.95, 0.35];
const HALF_BELLY: Key = [0.72, 0.02, -0.42, 0.0, 0.34, 0.52, 0.38, 0.34, 0.52, 0.38, -0.22, 0.95, 0.35, -0.16, 0.95, 0.35];
const BELLY: Key = [1.34, -0.14, -0.55, 0.0, 0.32, 0.74, 0.20, 0.32, 0.74, 0.20, -1.50, 0.98, 1.20, -1.46, 0.98, 1.20];

fn soft(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lies(lie: f32) -> Key {
    let l = lie.clamp(-1.0, 1.0);
    let (half, full) = if l < 0.0 { (&HALF_BELLY, &BELLY) } else { (&HALF_BACK, &BACK) };
    // without a corner in the middle: both halves pass it at the same pace
    let u = l.abs();
    std::array::from_fn(|q| {
        let (a, b, c) = (UPRIGHT[q], half[q], full[q]);
        let m = (c - a) * 0.5;
        let h = |p: f32, r: f32, m0: f32, m1: f32, t: f32| {
            let (t2, t3) = (t * t, t * t * t);
            p * (2.0 * t3 - 3.0 * t2 + 1.0) + m0 * (t3 - 2.0 * t2 + t) + r * (3.0 * t2 - 2.0 * t3) + m1 * (t3 - t2)
        };
        if u < 0.5 { h(a, b, b - a, m, u * 2.0) } else { h(b, c, m, c - b, u * 2.0 - 1.0) }
    })
}

fn moment(lie: f32, work: Work, t: f32) -> Key {
    let mut k = lies(lie);
    let (l, a) = (lie.clamp(-1.0, 1.0), TAU * t);
    match work {
        Work::Rest => {
            // breath
            k[1] += 0.02 * a.sin();
            k[5] += 0.012 * a.sin();
            k[8] += 0.012 * a.sin();
        }
        Work::Thrash => {
            // arms go up and come down on the sand by turns, the trunk wrings, the legs pump
            for (h, p, side) in [(4, 0.0, 1.0), (7, 0.5, -1.0)] {
                let b = TAU * (t + p);
                k[h] += 0.08 * (b + 0.6).sin();
                k[h + 1] += (0.24 + 0.30 * b.cos()) * (1.0 - 0.75 * l.max(0.0));
                k[h + 2] += (0.10 + 0.14 * b.sin()) * (1.0 - l.max(0.0)) + 0.22 * l.max(0.0);
                k[3] += side * 0.16 * b.sin();
            }
            for (f, p) in [(10, 0.25), (13, 0.75)] {
                let b = TAU * (t + p);
                k[f] += 0.20 * b.sin() * if l < 0.0 { -1.0 } else { 1.0 };
                k[f + 1] -= 0.09 + 0.09 * b.cos();
            }
            k[0] += 0.10 * (2.0 * a).sin();
            k[2] -= 0.18 + 0.08 * (2.0 * a + 1.0).sin();
        }
        Work::Wriggle => {
            // one leg draws up a little and turns, then the other; the hands scull
            for (f, p) in [(10, 0.0), (13, 0.5)] {
                let b = TAU * (t + p);
                k[f] += 0.10 * soft(b.sin()) * if l < 0.0 { -1.0 } else { 1.0 };
                k[f + 1] -= 0.10 * soft(0.5 + 0.5 * b.sin());
            }
            for (h, p) in [(4, 0.1), (7, 0.6)] {
                let b = TAU * (t + p);
                k[h] -= 0.05 + 0.05 * b.sin();
                k[h + 1] += 0.07 * b.cos();
            }
            k[3] += 0.10 * a.sin();
        }
        Work::Haul => {
            let flat = (-l).clamp(0.0, 1.0);
            for (h, p, side) in [(4, 0.0, 1.0), (7, 0.5, -1.0)] {
                let s = (t + p).fract();
                // reach out quickly, then pull slowly to the chest
                let r = if s < 0.36 { soft(s / 0.36) } else { 1.0 - soft((s - 0.36) / 0.64) };
                let lift = if s < 0.36 { (s / 0.36 * std::f32::consts::PI).sin() } else { 0.0 };
                let from = [0.24, 0.36 + 0.02 * flat, 0.32];
                let to = [0.16, 0.56 + 0.40 * flat, 0.62 - 0.38 * flat];
                for q in 0..3 {
                    k[h + q] = from[q] + (to[q] - from[q]) * r;
                }
                k[h + 2] -= 0.05 * lift * flat;
                k[h + 1] += 0.03 * lift;
                k[3] += side * 0.15 * (r - 0.5);
            }
            for (f, p) in [(10, 0.5), (13, 0.0)] {
                k[f] -= 0.07 * (TAU * (t + p)).sin();
                k[f + 1] -= 0.05 * soft(0.5 + 0.5 * (TAU * (t + p)).sin());
            }
        }
    }
    k
}

/// Bodies in this module are asked of a [`Digger`]: the same bones.
impl Digger {
    /// Somebody who lies `lie` and does `work`, `t` from 0 to 1 and on. They face +Z.
    pub fn mired(&self, lie: f32, work: Work, t: f32, g: &mut Globals) {
        let k = moment(lie, work, t.rem_euclid(1.0));
        let sk = &self.sk;
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let [hips, s1, s2, chest, n1, n2, head] = self.trunk;
        let lean = Quat::from_rotation_x(k[0]);
        rot[hips] = lean * Quat::from_rotation_y(k[3] * 0.3);
        for j in [s1, s2, chest] {
            rot[j] = Quat::from_rotation_y(k[3] * 0.25) * Quat::from_rotation_x(k[1] / 3.0);
        }
        for j in [n1, n2, head] {
            rot[j] = Quat::from_rotation_y(-k[3] * 0.2) * Quat::from_rotation_x(k[2] / 3.0);
        }
        let root = Vec3::Y * HIPS * self.scale;
        sk.fk(root, &rot, g);
        let hand = |s: usize| root + lean * Vec3::new(k[4 + 3 * s] * if s == 0 { 1.0 } else { -1.0 }, k[5 + 3 * s], k[6 + 3 * s]) * self.scale;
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
            let high = ((g.rot[chest].inverse() * (goal - g.pos[arm])).y / 0.45).clamp(0.0, 1.0);
            let out = g.rot[chest] * Vec3::new(side * (0.75 + 0.35 * high), -0.65 + 0.35 * high, -0.25 + 0.35 * high);
            limb(sk, g, [arm, fore, wrist], goal, out);
            g.rot[wrist] = g.rot[fore];
            let [leg, shin, foot, toe, _] = self.legs[s];
            let [ahead, long, point] = [k[10 + 3 * s], k[11 + 3 * s], k[12 + 3 * s]];
            let full = sk.offsets[shin].length() + sk.offsets[foot].length();
            let swing = Quat::from_rotation_x(-ahead);
            let ankle = g.pos[leg] + swing * Vec3::new(side * 0.05, -full * long.min(0.995), 0.0);
            limb(sk, g, [leg, shin, foot], ankle, swing * Vec3::new(side * 0.16, -0.05, 1.0));
            // the foot follows the shin, the toes point along it
            g.rot[foot] = g.rot[shin] * Quat::from_rotation_x(point);
            g.rot[toe] = g.rot[foot];
        }
        for (j, r) in rot.iter_mut().enumerate() {
            if self.arms.iter().chain(&self.legs).any(|l| l.contains(&j)) && let Some(p) = sk.parents[j] {
                *r = (g.rot[p].inverse() * g.rot[j]).normalize();
            }
        }
        for l in self.arms.iter().chain(&self.legs) {
            rot[l[4]] = Quat::IDENTITY;
        }
        sk.fk(root, &rot, g);
    }

    /// The body as the sand feels it: round bars with their two ends, radius and share of the weight.
    /// Trunk and head first (3), then arms, thighs and shins with feet, left before right.
    pub fn bars(&self, g: &Globals) -> [(Vec3, Vec3, f32, f32); 11] {
        let k = self.scale;
        let [hips, _, _, chest, n1, _, head] = self.trunk;
        let bar = |a: usize, b: usize, r: f32, w: f32| (g.pos[a], g.pos[b], r * k, w);
        let [la, ra] = self.arms;
        let [ll, rl] = self.legs;
        let up = g.rot[head] * Vec3::Y * 0.13 * k;
        [
            bar(hips, chest, 0.120, 0.30),
            bar(chest, n1, 0.126, 0.197),
            (g.pos[head], g.pos[head] + up, 0.088 * k, 0.081),
            bar(la[1], la[2], 0.041, 0.028),
            bar(la[2], la[4], 0.031, 0.022),
            bar(ra[1], ra[2], 0.041, 0.028),
            bar(ra[2], ra[4], 0.031, 0.022),
            bar(ll[0], ll[1], 0.070, 0.10),
            bar(ll[1], ll[2], 0.047, 0.061),
            bar(rl[0], rl[1], 0.070, 0.10),
            bar(rl[1], rl[2], 0.047, 0.061),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comfort::Body;

    fn each(mut f: impl FnMut(f32, Work, f32, &Globals, &Digger)) {
        let d = Digger::default();
        let mut g = Globals::default();
        for w in ALL {
            for l in 0..=20 {
                let lie = l as f32 / 10.0 - 1.0;
                // nobody hauls on their back
                if w == Work::Haul && lie > 0.0 {
                    continue;
                }
                for i in 0..24 {
                    let t = i as f32 / 24.0;
                    d.mired(lie, w, t, &mut g);
                    f(lie, w, t, &g, &d);
                }
            }
        }
    }

    #[test]
    fn it_is_hard_work_but_does_not_hurt() {
        let body = Body::human(&crate::own::skeleton());
        let mut worst: std::collections::BTreeMap<String, (f32, f32, f32, [f32; 3])> = Default::default();
        each(|lie, w, t, g, d| {
            for j in 1..d.sk.len() {
                let p = body.pain(g, j);
                let e = worst.entry(format!("{w:?} {}", d.sk.names[j])).or_default();
                if p > e.0 {
                    let turn = d.sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]);
                    *e = (p, lie, t, body.rules[j].map_or([0.0; 3], |r| r.read(turn)));
                }
            }
        });
        let bad: Vec<_> = worst.iter().filter(|x| x.1.0 > 1.0).collect();
        assert!(bad.is_empty(), "{bad:#.2?}");
    }

    #[test]
    fn nothing_jumps() {
        let d = Digger::default();
        let (mut a, mut b) = (Globals::default(), Globals::default());
        for w in ALL {
            for lie in [-1.0, -0.5, 0.0, 0.5, 1.0f32] {
                if w == Work::Haul && lie > 0.0 {
                    continue;
                }
                for i in 0..60 {
                    d.mired(lie, w, i as f32 / 60.0, &mut a);
                    d.mired(lie, w, (i + 1) as f32 / 60.0, &mut b);
                    for j in 0..d.sk.len() {
                        let v = a.pos[j].distance(b.pos[j]) / (seconds(w) / 60.0);
                        assert!(v < 6.5, "{w:?} {lie} {i} {} {v:.1} m/s", d.sk.names[j]);
                    }
                }
            }
        }
        for i in 0..200 {
            d.mired(i as f32 / 100.0 - 1.0, Work::Rest, 0.0, &mut a);
            d.mired((i + 1) as f32 / 100.0 - 1.0, Work::Rest, 0.0, &mut b);
            for j in 0..d.sk.len() {
                assert!(a.pos[j].distance(b.pos[j]) < 0.06, "{i} {}", d.sk.names[j]);
            }
        }
    }

    /// Flat means flat: trunk, legs and head within a hand of one height.
    #[test]
    fn on_back_and_belly_the_body_is_level() {
        let d = Digger::default();
        let mut g = Globals::default();
        for lie in [-1.0, 1.0] {
            d.mired(lie, Work::Rest, 0.0, &mut g);
            let ys: Vec<f32> = [d.trunk[0], d.trunk[3], d.trunk[6], d.legs[0][1], d.legs[0][2], d.legs[1][2]].map(|j| g.pos[j].y).to_vec();
            let (lo, hi) = ys.iter().fold((9.0f32, 0.0f32), |(l, h), y| (l.min(*y), h.max(*y)));
            assert!(hi - lo < 0.45, "{lie}: {ys:.2?}");
        }
    }

    #[test]
    fn the_bars_make_a_whole_body() {
        let d = Digger::default();
        let mut g = Globals::default();
        d.mired(0.0, Work::Rest, 0.0, &mut g);
        let bars = d.bars(&g);
        let weight: f32 = bars.iter().map(|b| b.3).sum();
        assert!((weight - 1.0).abs() < 1e-3, "{weight}");
        let room: f32 = bars.iter().map(|(a, b, r, _)| std::f32::consts::PI * r * r * (a.distance(*b) + 4.0 / 3.0 * r)).sum();
        assert!((0.060..0.090).contains(&room), "{room} m3");
    }

    #[test]
    fn every_way_of_lying_has_a_pose() {
        for legs in [1.0, 0.962] {
            let d = Digger::sized(legs);
            let mut g = Globals::default();
            for w in [Work::Rest, Work::Thrash, Work::Wriggle, Work::Haul] {
                for k in 0..=4000 {
                    let lie = k as f32 / 2000.0 - 1.0;
                    d.mired(lie, w, (k as f32 * 0.37).fract(), &mut g);
                    assert!(g.pos.iter().all(|p| p.is_finite()) && g.rot.iter().all(|q| q.is_finite()), "{legs} {w:?} {lie}");
                }
            }
        }
    }
}
