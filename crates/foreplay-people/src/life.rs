// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sliders that change a whole person at once: [`Hormones`] (estrogen and
//! testosterone, separate) and [`Life`] (age, fitness and weight).
//!
//! They write their effects into the recipe's own numbers (build, fat,
//! muscle, body sliders, layers), so those always say what the person is.
//! Setting one again first takes its old effect away. Adults only.
//!
//! The directions follow what is known of adult bodies (testosterone widens
//! the shoulders and grows muscle, most of it in the upper body; estrogen
//! puts fat on breasts, hips and thighs; muscle goes and the middle fills out
//! with age). The amounts are our GUESS, set by eye.

use crate::body_layers::{BodyLayers, Bone, FatPad, Muscle};
use crate::body_shape::{BodyArea as A, BodyShape};
use crate::{PersonRecipe, PoseSpec};

/// Hormone levels, each 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hormones {
    /// Rounder: breasts, hips, thighs, a softer layer of fat.
    pub estrogen: f32,
    /// Broader: shoulders, ribcage, neck, muscle, less fat.
    pub testosterone: f32,
}

/// Change in hormones between a typical woman and a typical man.
const WOMAN: [f32; 2] = [0.80, 0.15];
const TO_MAN: [f32; 2] = [-0.60, 0.65];

impl Hormones {
    /// Typical adult levels for a build (0 = female, 1 = male).
    #[must_use]
    pub fn typical(sex: f32) -> Self {
        let s = sex.clamp(0.0, 1.0);
        Self {
            estrogen: WOMAN[0] + TO_MAN[0] * s,
            testosterone: WOMAN[1] + TO_MAN[1] * s,
        }
    }

    fn held(self) -> Self {
        let f = |x: f32| {
            if x.is_finite() {
                x.clamp(0.0, 1.0)
            } else {
                0.5
            }
        };
        Self {
            estrogen: f(self.estrogen),
            testosterone: f(self.testosterone),
        }
    }

    /// The build these levels give (0 = female, 1 = male).
    #[must_use]
    pub fn sex(&self) -> f32 {
        let (e, t) = (self.estrogen - WOMAN[0], self.testosterone - WOMAN[1]);
        let l2 = TO_MAN[0] * TO_MAN[0] + TO_MAN[1] * TO_MAN[1];
        ((e * TO_MAN[0] + t * TO_MAN[1]) / l2).clamp(0.0, 1.0)
    }

    /// What the levels do beyond the build.
    fn effect(&self) -> Effect {
        let usual = Self::typical(self.sex());
        let e = self.estrogen - usual.estrogen;
        let t = self.testosterone - usual.testosterone;
        let mut body = BodyShape::SCAN;
        for (a, by_e, by_t) in [
            (A::Bust, 2.6, -0.6),
            (A::Hips, 1.8, -0.4),
            (A::Buttocks, 1.6, 0.3),
            (A::Thighs, 1.2, 0.5),
            (A::Waist, -0.4, 0.2),
            (A::Belly, 0.3, -0.3),
            (A::ShoulderWidth, -0.3, 1.8),
            (A::Back, 0.0, 2.2),
            (A::Ribcage, -0.2, 0.9),
            (A::Chest, 0.0, 1.8),
            (A::Neck, -0.4, 1.8),
            (A::ShoulderSlope, 0.0, 1.8),
            (A::UpperArms, 0.2, 1.8),
            (A::Forearms, -0.2, 1.4),
            (A::Calves, 0.2, 0.8),
        ] {
            body.set(a, by_e * e + by_t * t);
        }
        Effect {
            fat: 0.12 * e - 0.12 * t,
            muscle: (0.65 * t - 0.12 * e).exp(),
            mass: (0.10 * e + 0.16 * t).exp(),
            body,
            layers: BodyLayers::NONE,
        }
    }
}

/// Where someone is in adult life.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Life {
    /// 18 to 95.
    pub age_years: f32,
    /// 0 = never moves, 0.5 = ordinary, 1 = trains hard.
    pub fitness: f32,
    /// -1 = very thin, 0 = ordinary, 1 = very heavy.
    pub weight: f32,
}

impl Default for Life {
    fn default() -> Self {
        Self {
            age_years: 30.0,
            fitness: 0.5,
            weight: 0.0,
        }
    }
}

/// 0 below `a`, 1 above `b`, straight between.
fn ramp(a: f32, b: f32, x: f32) -> f32 {
    ((x - a) / (b - a)).clamp(0.0, 1.0)
}

impl Life {
    fn held(self) -> Self {
        let f = |x: f32, lo: f32, hi: f32, or: f32| {
            if x.is_finite() { x.clamp(lo, hi) } else { or }
        };
        Self {
            age_years: f(self.age_years, 18.0, 95.0, 30.0),
            fitness: f(self.fitness, 0.0, 1.0, 0.5),
            weight: f(self.weight, -1.0, 1.0, 0.0),
        }
    }

    /// One slider for a whole adult life: 0 = 18 years, 1 = 90, with the
    /// weight and fitness people often have on the way.
    #[must_use]
    pub fn at(t: f32) -> Self {
        let age_years = 18.0 + 72.0 * t.clamp(0.0, 1.0);
        Self {
            age_years,
            fitness: 0.58 - 0.33 * ramp(25.0, 80.0, age_years),
            // Heaviest in the late fifties, then lighter again.
            weight: 0.34 * ramp(22.0, 56.0, age_years) - 0.42 * ramp(64.0, 90.0, age_years) - 0.06,
        }
    }

    fn effect(&self, sex: f32) -> Effect {
        let (woman, man) = (1.0 - sex, sex);
        let w = self.weight;
        let fit = 2.0 * self.fitness - 1.0;
        let mid = ramp(30.0, 60.0, self.age_years);
        let old = ramp(50.0, 85.0, self.age_years);
        let mut body = BodyShape::SCAN;
        for (a, v) in [
            (A::Waist, 0.7 * mid + 0.3 * old - 0.7 * fit),
            (A::Belly, 0.8 * mid + 0.7 * old - 0.9 * fit),
            (
                A::BustLift,
                woman * (-0.9 * mid - 1.8 * old - 0.4 * w.max(0.0)),
            ),
            (A::Chest, man * (0.7 * fit - 0.7 * old)),
            (A::Back, 0.6 * fit - 0.4 * old),
            (A::ShoulderWidth, 0.3 * fit - 0.8 * old),
            (A::Buttocks, 0.4 * fit - 1.3 * old),
            (A::ButtockLift, 0.6 * fit - 0.6 * mid - 1.4 * old),
            (A::Thighs, 0.2 * fit - 1.1 * old),
            (A::Calves, 0.2 * fit - 0.9 * old),
            (A::UpperArms, 0.4 * fit - 0.5 * old),
            (A::Neck, 0.3 * man * mid - 0.5 * old),
        ] {
            body.set(a, v);
        }
        let mut layers = BodyLayers::NONE;
        layers.set_fat(FatPad::Chin, 0.5 * mid + 0.7 * w.max(0.0));
        layers.set_fat(FatPad::UpperArm, woman * (0.3 * mid + 0.3 * old));
        layers.set_fat(FatPad::Flanks, 0.5 * mid * (1.0 - 0.6 * self.fitness));
        // Skin and fat hang lower: under the navel, and off the seat.
        layers.set_fat(FatPad::LowerBelly, 0.9 * old);
        layers.set_fat(FatPad::Buttocks, -0.6 * old);
        // Muscle goes from the whole body, and most from the limbs.
        layers.brawn = -0.7 * old;
        for (m, v) in [
            (Muscle::Glutes, 0.5 * fit - 0.5 * old),
            (Muscle::Quads, 0.5 * fit - 0.7 * old),
            (Muscle::Delts, 0.6 * fit - 0.6 * old),
        ] {
            layers.set_muscle(m, v);
        }
        layers.set_bone(Bone::Knees, 0.6 * old);
        layers.set_bone(Bone::NeckLength, -0.6 * old);
        layers.tone = (1.0 + 0.6 * fit - 0.35 * mid).max(0.0);
        Effect {
            fat: 0.055 * mid + 0.02 * old - 0.075 * fit + 0.13 * w,
            muscle: (0.18 * fit - 0.05 * mid - 0.22 * old).exp(),
            mass: (0.42 * w + 0.03 * fit).exp(),
            body,
            layers,
        }
    }

    /// Gives a standing or walking pose the posture of age: the upper back
    /// rounds, the lower back leans against it so the head stays over the
    /// feet, and the knees are not quite straight.
    pub fn stoop(&self, pose: &mut PoseSpec) {
        const X: [f32; 3] = [1.0, 0.0, 0.0];
        let s = 1.5 * ramp(50.0, 90.0, self.age_years) * (1.25 - 0.5 * self.fitness);
        if s <= 0.0 {
            return;
        }
        for (bone, deg) in [
            ("lumbar_3", -4.0),
            ("thoracic_10", -1.0),
            ("thoracic_7", 5.0),
            ("thoracic_4", 7.0),
            ("cervical_7", 5.0),
            ("cervical_2", -12.0),
        ] {
            pose.rotate(bone, X, deg * s);
        }
        pose.rotate_sym("femur", X, -3.0 * s);
        pose.rotate_sym("tibia", X, 5.0 * s);
        pose.rotate_sym("talus", X, -2.0 * s);
        // The arms keep hanging straight down from the rounded back.
        pose.rotate_sym("humerus", X, -4.0 * s);
    }
}

/// What a whole-person slider does to a recipe.
struct Effect {
    /// Added body fat share.
    fat: f32,
    /// Muscle and mass factors.
    muscle: f32,
    mass: f32,
    body: BodyShape,
    layers: BodyLayers,
}

impl Effect {
    /// Puts the effect on (`way` 1) or takes it off (-1).
    fn put(&self, r: &mut PersonRecipe, way: f32) {
        r.body_fat += way * self.fat;
        r.muscle *= self.muscle.powf(way);
        r.mass_kg = r.mass_kg.map(|m| m * self.mass.powf(way));
        r.body = r.body.plus(&self.body, way);
        r.layers = r.layers.plus(&self.layers, way);
    }
}

impl PersonRecipe {
    /// Hormone levels: as set, or typical for the build.
    #[must_use]
    pub fn hormones(&self) -> Hormones {
        self.hormones.unwrap_or(Hormones::typical(self.sex))
    }

    /// Sets both hormone levels and changes the build, fat, muscle, mass and
    /// body sliders to match. Typical levels change nothing.
    pub fn set_hormones(&mut self, h: Hormones) {
        self.change(Some(h.held()), self.life);
    }

    /// Age, fitness and weight: as set, or an ordinary 30-year-old's.
    #[must_use]
    pub fn life(&self) -> Life {
        self.life.unwrap_or_default()
    }

    /// Sets age, fitness and weight and changes the body to match. The
    /// default [`Life`] changes nothing. Pass poses through [`Life::stoop`]
    /// for the posture that goes with it.
    pub fn set_life(&mut self, l: Life) {
        self.change(self.hormones, Some(l.held()));
    }

    fn change(&mut self, hormones: Option<Hormones>, life: Option<Life>) {
        if let Some(l) = self.life {
            l.effect(self.sex).put(self, -1.0);
        }
        if let Some(h) = self.hormones {
            h.effect().put(self, -1.0);
        }
        (self.hormones, self.life) = (hormones, life);
        if let Some(h) = hormones {
            self.sex = h.sex();
            h.effect().put(self, 1.0);
        }
        if let Some(l) = life {
            l.effect(self.sex).put(self, 1.0);
        }
    }
}
