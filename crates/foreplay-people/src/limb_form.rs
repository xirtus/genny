// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Calves and arms, on top of the scans and the sculpted form.
//!
//! The calf's own shape: averaged scans blur it into a tube; a real one
//! swells high at the back, inner head lower and fuller than the outer, and
//! narrows to the heel tendon.

use crate::basis::Basis;
use crate::body_layers::{BodyLayers, Muscle};
use crate::body_shape::{dot, ease, limb_joints, plateau, sub};
use crate::person::PersonRecipe;

/// Bulge at the back of an ordinary calf, as a share of its radius.
/// GUESS: set by eye against standing adults seen from the side.
const BULGE: f32 = 0.24;

/// How much calf muscle shows, left and right: 1 = an ordinary adult.
pub(crate) fn calf_strength(recipe: &PersonRecipe) -> [f32; 2] {
    let l: &BodyLayers = &recipe.layers;
    let covered = 1.0 - 0.5 * ease(0.28, 0.48, recipe.body_fat);
    l.muscle(Muscle::Calves).map(|m| {
        // Strong bodies already have the girth; less muscle all over
        // means a flatter calf.
        let own = 1.0 + 0.2 * m + 0.2 * l.brawn.min(0.0) + 0.4 * (recipe.muscle - 1.0).min(0.0);
        own.clamp(0.3, 1.3) * covered
    })
}

/// Moves flesh of both lower legs to where the muscle sits. The girth stays
/// close to what it was: what the back gains, the front and sides give.
pub(crate) fn shape_calves(skin: &mut [[f32; 3]], joints: &[[f32; 3]], strength: [f32; 2]) {
    let basis = Basis::builtin();
    let limbs = limb_joints();
    let mut moves = Vec::new();
    for (side, &amount) in strength.iter().enumerate() {
        let [_, knee, ankle] = limbs.legs[side];
        let (k, a) = (joints[knee], joints[ankle]);
        let axis = sub(a, k);
        let len2 = dot(axis, axis);
        // Away from the body's middle.
        let out = if basis.joint_rest[knee][0] < 0.0 {
            -1.0
        } else {
            1.0
        };
        let own = |i: usize| limbs.arm[i] < 0.05 && basis.base[i][0] * out > 0.0;
        let around = |p: [f32; 3]| {
            let d = sub(p, k);
            let t = dot(d, axis) / len2;
            (
                t,
                [d[0] - axis[0] * t, d[1] - axis[1] * t, d[2] - axis[2] * t],
            )
        };
        // The middle of the flesh and its radius, at the thickest place.
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for (i, &p) in skin.iter().enumerate() {
            let (t, r) = around(p);
            if own(i) && (0.24..0.34).contains(&t) {
                for (q, x) in [r[0], r[2]].into_iter().enumerate() {
                    lo[q] = lo[q].min(x);
                    hi[q] = hi[q].max(x);
                }
            }
        }
        if lo[0] > hi[0] {
            continue;
        }
        let mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
        let radius = 0.25 * (hi[0] - lo[0] + hi[1] - lo[1]);
        let size = BULGE * amount * radius;
        for (i, &p) in skin.iter().enumerate() {
            let (t, r) = around(p);
            if !own(i) || !(-0.05..1.0).contains(&t) {
                continue;
            }
            let (x, z) = ((r[0] - mid[0]) * out, r[2] - mid[1]);
            let angle = x.atan2(-z); // 0 = back, positive = outside
            let lobe = |at: f32| (-((angle - at) / 0.75).powi(2)).exp();
            // The two heads, then the hollow over the tendon.
            let inner = lobe(-0.45) * plateau(0.0, 0.27, 0.32, 0.62, t);
            let outer = lobe(0.5) * plateau(-0.02, 0.23, 0.28, 0.54, t);
            let tendon = lobe(0.0) * plateau(0.46, 0.68, 0.76, 0.98, t);
            let rest = plateau(0.0, 0.25, 0.30, 0.60, t);
            let push = size * (0.8 * inner + 0.7 * outer - 0.35 * tendon - 0.22 * rest);
            if push != 0.0 {
                let n = x.hypot(z).max(1e-4);
                moves.push((i, [out * x / n * push, z / n * push]));
            }
        }
    }
    for (i, d) in moves {
        skin[i][0] += d[0];
        skin[i][2] += d[1];
    }
}

/// Brings the arms' flesh back around their bones. The sculpted form was
/// posed by hand and its arms lie up to 2 cm beside the joints, a different
/// way above and below the elbow, which shows as bends that no arm has.
/// Her hands also start 2 cm above the wrist joint, as a step in width.
/// `amount` = 1 puts every cross-section where the scans have it, and lets
/// the wrist widen into the hand where theirs does.
pub(crate) fn centre_arms(skin: &mut [[f32; 3]], joints: &[[f32; 3]], amount: f32) {
    if amount <= 0.0 {
        return;
    }
    let basis = Basis::builtin();
    let limbs = limb_joints();
    for arm in limbs.arms {
        let out = basis.joint_rest[arm[1]][0].signum();
        let own: Vec<usize> = (0..skin.len())
            .filter(|&i| limbs.arm[i] > 0.5 && basis.base[i][0] * out > 0.0)
            .collect();
        let now = ArmLine::new(joints, arm);
        let mean = ArmLine::new(&basis.joint_rest, arm);
        let here = now.sections(own.iter().map(|&i| skin[i]));
        let there = mean.sections(own.iter().map(|&i| basis.base[i]));
        let size = now.length / mean.length;
        // How much slimmer or stronger than the scans this forearm is.
        let [a, b] = [sample(&here, 1.5), sample(&there, 1.5)];
        let girth = [2, 3].map(|q| a[q] / (b[q] * size).max(1e-4));
        let frame = now.frame();
        for &i in &own {
            let (s, d) = now.along(skin[i]);
            // The shoulder and the hand keep their place.
            let centre = amount * plateau(0.3, 0.6, 1.9, 2.15, s);
            let width = amount * plateau(1.45, 1.6, 1.95, 2.15, s);
            if centre <= 0.0 {
                continue;
            }
            let (a, b) = (sample(&here, s), sample(&there, s));
            for q in 0..2 {
                // Halfway to the hand, half of the difference is gone.
                let keep = girth[q] + (1.0 - girth[q]) * ease(1.5, 2.15, s);
                let grow = b[2 + q] * size * keep / a[2 + q].max(1e-4) - 1.0;
                let from = dot(d, frame[q]) - a[q];
                let push = centre * (b[q] * size - a[q]) + width * grow * from;
                (0..3).for_each(|r| skin[i][r] += frame[q][r] * push);
            }
        }
    }
}

const STATIONS: usize = 47;
/// Past the wrist, into the palm.
const END: f32 = 2.3;
/// Middle and half width of a cross-section, along both of its directions.
type Section = [f32; 4];

fn sample(sections: &[Section; STATIONS], s: f32) -> Section {
    let x = (s / END).clamp(0.0, 1.0) * (STATIONS - 1) as f32;
    let k = (x as usize).min(STATIONS - 2);
    let t = x - k as f32;
    std::array::from_fn(|q| sections[k][q] * (1.0 - t) + sections[k + 1][q] * t)
}

/// An arm from shoulder (0) over the elbow (1) to the wrist (2).
struct ArmLine {
    at: [[f32; 3]; 3],
    length: f32,
}

impl ArmLine {
    fn new(joints: &[[f32; 3]], arm: [usize; 3]) -> Self {
        let at = arm.map(|j| joints[j]);
        let long = |a: [f32; 3], b: [f32; 3]| dot(sub(b, a), sub(b, a)).sqrt();
        let length = long(at[0], at[1]) + long(at[1], at[2]);
        Self { at, length }
    }

    /// How far along `p` lies, and from which point of the bones to it.
    /// Measured square to the line from shoulder to wrist, so nothing jumps
    /// at the elbow.
    fn along(&self, p: [f32; 3]) -> (f32, [f32; 3]) {
        let line = sub(self.at[2], self.at[0]);
        let share = |x: [f32; 3]| dot(sub(x, self.at[0]), line) / dot(line, line);
        let (t, elbow) = (share(p), share(self.at[1]));
        let s = if t < elbow {
            t / elbow
        } else {
            1.0 + (t - elbow) / (1.0 - elbow)
        };
        let k = usize::from(s > 1.0);
        let (from, axis) = (self.at[k], sub(self.at[k + 1], self.at[k]));
        let d = std::array::from_fn(|q| p[q] - from[q] - axis[q] * (s - k as f32));
        (s, d)
    }

    /// Two directions across the arm: toward the body's front, and the third.
    fn frame(&self) -> [[f32; 3]; 2] {
        let unit = |v: [f32; 3]| {
            let n = dot(v, v).sqrt().max(1e-6);
            v.map(|x| x / n)
        };
        let u = unit(sub(self.at[2], self.at[0]));
        let front = unit([-u[2] * u[0], -u[2] * u[1], 1.0 - u[2] * u[2]]);
        [front, cross(u, front)]
    }

    /// Cross-sections of the flesh, evenly spaced and smoothed a little.
    fn sections(&self, skin: impl Iterator<Item = [f32; 3]>) -> [Section; STATIONS] {
        const REACH: f32 = 0.045;
        let near: Vec<(f32, [f32; 3])> = skin.map(|p| self.along(p)).collect();
        let frame = self.frame();
        let raw: [Section; STATIONS] = std::array::from_fn(|k| {
            let s = END * k as f32 / (STATIONS - 1) as f32;
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
            for (_, d) in near.iter().filter(|n| (n.0 - s).abs() < REACH) {
                for q in 0..2 {
                    let x = dot(*d, frame[q]);
                    lo[q] = lo[q].min(x);
                    hi[q] = hi[q].max(x);
                }
            }
            if lo[0] > hi[0] {
                return [0.0; 4];
            }
            let half = |a: f32, b: f32| 0.5 * (a + b);
            [
                half(lo[0], hi[0]),
                half(lo[1], hi[1]),
                half(hi[0], -lo[0]),
                half(hi[1], -lo[1]),
            ]
        });
        std::array::from_fn(|k| {
            let ends = k.saturating_sub(1)..(k + 2).min(STATIONS);
            let n = ends.len() as f32;
            std::array::from_fn(|q| raw[ends.clone()].iter().map(|m| m[q]).sum::<f32>() / n)
        })
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
