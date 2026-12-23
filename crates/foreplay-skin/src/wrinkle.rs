// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wrinkles and folds where skin is squeezed.
//!
//! Skin that is pushed together keeps its length, so it buckles into waves
//! that run across the squeeze. The height follows from that: a wave of
//! length `L` that hides a share `s` of the skin is about `L / pi * sqrt(s)`
//! high. Each vertex carries a piece of the wave (its height, direction and
//! phase); neighbours pull each other's phases together, so the pieces join
//! into long unbroken folds, and last frame's phases carry over, so folds
//! deepen in place instead of swimming.

use crate::look::sized_noise;
use crate::slide::{SkinMesh, Strain, add, dot, len, mul, sub};
use std::f32::consts::{PI, TAU};

type V3 = [f32; 3];

/// Deep squeezing merges small folds into broad ones.
fn broad(hidden: f32) -> f32 {
    1.0 + 1.6 * (hidden / 0.35).clamp(0.0, 1.0)
}

/// A piece of fold at one vertex.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Fold {
    /// Trough-to-crest height, metres.
    pub height: f32,
    /// Rest-space wave vector, radians per metre: across the folds.
    pub wave: V3,
    /// Phase at the vertex; troughs lie at odd multiples of pi.
    pub phase: f32,
}

/// Folds at one point of the skin.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Relief {
    /// Metres: 0 at the crest, negative in the troughs.
    pub height: f32,
    /// 1 at the bottom of a deep crease, where light hardly reaches.
    pub crease: f32,
}

/// The folds of a whole skin, kept from frame to frame.
#[derive(Clone, Debug)]
pub struct Wrinkles {
    pub folds: Vec<Fold>,
    /// Squeeze that shows no wrinkle yet: skin is under tension at rest.
    pub ease: f32,
    /// Height against what the lost length gives (skin also thickens).
    pub depth: f32,
    /// Each spot's own fold width, against `spacing`; made on first use.
    own: Vec<f32>,
}

impl Wrinkles {
    /// Smooth skin.
    #[must_use]
    pub fn new(mesh: &SkinMesh) -> Self {
        Self {
            folds: vec![Fold::default(); mesh.rest.len()],
            ease: 0.10,
            depth: 0.55,
            own: Vec::new(),
        }
    }

    /// Follows the skin's strain. `spacing` is the distance between folds per
    /// vertex, metres; `age` 0 young .. 1 old makes folds come sooner.
    pub fn update(&mut self, mesh: &SkinMesh, strain: &[Strain], spacing: &[f32], age: f32, passes: usize) {
        let n = mesh.rest.len();
        if self.own.len() != n {
            // No two folds are the same width.
            self.own = (0..n)
                .map(|i| 0.65 + 0.8 * sized_noise(mesh.rest[i], 2.2 * spacing[i], 0xF01D))
                .collect();
        }
        // Directions first: averaged with the neighbours as lines (a fold has
        // no front), strong squeezes counting most.
        let ease = self.ease * (1.0 - 0.5 * age);
        let hide = |s: &Strain| (1.0 - s.least - ease).max(0.0);
        let mut dirs: Vec<V3> = strain.iter().map(|s| mul(s.across, hide(s) + 1e-4)).collect();
        for _ in 0..3 {
            dirs = (0..n)
                .map(|i| {
                    let me = dirs[i];
                    mesh.neighbours(i).iter().fold(me, |sum, &(j, _)| {
                        let d = dirs[j as usize];
                        add(sum, mul(d, 0.5 * dot(d, me).signum()))
                    })
                })
                .map(|d| mul(d, 0.25))
                .collect();
        }
        let mut height: Vec<f32> = (0..n)
            .map(|i| {
                let s = hide(&strain[i]).min(0.45);
                self.depth * spacing[i] * broad(s) / PI * s.sqrt() * (s / (s + 0.10)) * 2.0
            })
            .collect();
        mesh.soften(&mut height, 1);
        for i in 0..n {
            let f = &mut self.folds[i];
            let l = len(dirs[i]);
            let mut wave = if l > 1e-9 {
                mul(dirs[i], TAU / (spacing[i] * self.own[i] * broad(hide(&strain[i]))) / l)
            } else {
                f.wave
            };
            // Keep facing the way it did, so the phase stays meaningful.
            if dot(wave, f.wave) < 0.0 {
                wave = mul(wave, -1.0);
            }
            if f.wave == [0.0; 3] {
                f.phase = 0.0;
            }
            f.wave = wave;
            f.height = height[i];
        }
        // Phases: each vertex moves to what its neighbours' waves say it
        // should be. Gauss-Seidel, a few passes a frame, only where there are
        // folds.
        let folded: Vec<usize> = (0..n).filter(|&i| height[i] > 1e-6).collect();
        for _ in 0..passes {
            for &i in &folded {
                let me = self.folds[i];
                let (mut re, mut im) = (0.35 * me.phase.cos(), 0.35 * me.phase.sin());
                for &(j, _) in mesh.neighbours(i) {
                    let f = self.folds[j as usize];
                    let step = sub(mesh.rest[i], mesh.rest[j as usize]);
                    let sign = if dot(f.wave, me.wave) < 0.0 { -1.0 } else { 1.0 };
                    let wave = mul(add(mul(f.wave, sign), me.wave), 0.5);
                    let a = sign * f.phase + dot(wave, step);
                    let w = 0.05 + f.height * 1000.0;
                    re += w * a.cos();
                    im += w * a.sin();
                }
                self.folds[i].phase = im.atan2(re);
            }
        }
    }

    /// The folds at a point of a triangle. `b` are the point's weights, `p` its rest place.
    #[must_use]
    pub fn relief(&self, mesh: &SkinMesh, corners: [u32; 3], b: [f32; 3], p: V3) -> Relief {
        let first = self.folds[corners[0] as usize].wave;
        let (mut re, mut im, mut height) = (0.0, 0.0, 0.0);
        for k in 0..3 {
            let v = corners[k] as usize;
            let f = self.folds[v];
            let sign = if dot(f.wave, first) < 0.0 { -1.0 } else { 1.0 };
            let a = sign * (f.phase + dot(f.wave, sub(p, mesh.rest[v])));
            re += b[k] * a.cos();
            im += b[k] * a.sin();
            height += b[k] * f.height;
        }
        if height < 1e-7 {
            return Relief::default();
        }
        // Along and across its run a fold deepens and dies away again.
        let l: f32 = (0..3).map(|k| b[k] * TAU / len(self.folds[corners[k] as usize].wave).max(1.0)).sum();
        let l = l.clamp(0.001, 0.08);
        let n = sized_noise(p, 1.7 * l, 0x5EA1) + 0.35 * (sized_noise(p, 0.5 * l, 0x5EA2) - 0.5);
        let height = height * (3.4 * (n - 0.30)).clamp(0.04, 1.6);
        let sure = (re * re + im * im).sqrt().min(1.0);
        // Round ridges with sharp creases between them, as real folds have.
        let ridge = (0.5 * im.atan2(re)).cos().abs();
        Relief {
            height: -height * sure * (1.0 - ridge),
            crease: sure * (1.0 - ridge).powi(3) * (height / 0.002).min(1.0),
        }
    }
}
