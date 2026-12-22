// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Named adult builds to start from. Each is a [`PersonRecipe`] without a
//! face: height, mass, fat, muscle and [`BodyShape`] sliders.
//! The values are ours, set by eye and tape on our own bodies.

use crate::body_shape::{BodyArea as A, BodyShape};
use crate::person::PersonRecipe;

/// A named build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyType {
    pub name: &'static str,
    /// 0 woman .. 1 man.
    pub sex: f32,
    pub height_m: f32,
    /// Mass before the sliders, kg.
    pub mass_kg: f32,
    pub body_fat: f32,
    pub muscle: f32,
    pub shape: BodyShape,
}

const fn build(
    name: &'static str,
    sex: f32,
    [height_m, mass_kg, body_fat, muscle]: [f32; 4],
    shape: &[(A, f32)],
) -> BodyType {
    BodyType {
        name,
        sex,
        height_m,
        mass_kg,
        body_fat,
        muscle,
        shape: BodyShape::of(shape),
    }
}

/// Women first, then men; slim to heavy.
pub const BODY_TYPES: [BodyType; 16] = [
    build(
        "Willow",
        0.0,
        [1.74, 55.0, 0.19, 0.85],
        &[
            (A::Waist, 0.0),
            (A::Belly, -1.2),
            (A::Ribcage, 1.6),
            (A::Hips, -1.2),
            (A::Thighs, -0.5),
            (A::Bust, -0.1),
            (A::LegLength, 0.8),
            (A::ShoulderWidth, -0.6),
            (A::ShoulderSlope, -1.6),
            (A::Neck, -0.8),
            (A::UpperArms, -1.0),
            (A::Forearms, -0.8),
            (A::Calves, -0.4),
        ],
    ),
    build(
        "Runner",
        0.0,
        [1.68, 57.0, 0.17, 1.1],
        &[
            (A::Waist, -0.6),
            (A::Belly, -1.5),
            (A::Hips, -1.0),
            (A::Thighs, -0.3),
            (A::Bust, -0.3),
            (A::Buttocks, 0.6),
            (A::ButtockLift, 0.7),
            (A::ShoulderWidth, -0.3),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -0.7),
            (A::UpperArms, -0.7),
            (A::Forearms, -0.6),
            (A::Calves, 0.1),
            (A::Ribcage, 1.4),
        ],
    ),
    build(
        "Classic",
        0.0,
        [1.70, 62.0, 0.24, 1.0],
        &[
            (A::Waist, -1.3),
            (A::Belly, -1.4),
            (A::Bust, 1.3),
            (A::BustLift, 0.4),
            (A::Hips, -0.2),
            (A::Thighs, -0.1),
            (A::Buttocks, 0.7),
            (A::ShoulderWidth, -0.5),
            (A::ShoulderSlope, -1.5),
            (A::Neck, -0.9),
            (A::UpperArms, -0.9),
            (A::Forearms, -0.8),
            (A::Calves, -0.2),
            (A::LegLength, 0.4),
            (A::Ribcage, 1.0),
        ],
    ),
    build(
        "Straight",
        0.0,
        [1.66, 60.0, 0.25, 1.0],
        &[
            (A::Waist, -0.4),
            (A::Belly, -0.9),
            (A::Hips, -1.5),
            (A::Thighs, -0.5),
            (A::Bust, -0.3),
            (A::ShoulderWidth, -0.2),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -0.6),
            (A::UpperArms, -0.7),
            (A::Forearms, -0.6),
            (A::Ribcage, 1.0),
        ],
    ),
    build(
        "Pear",
        0.0,
        [1.64, 68.0, 0.31, 1.0],
        &[
            (A::Waist, -1.9),
            (A::Belly, -0.9),
            (A::Hips, 0.6),
            (A::Thighs, 0.6),
            (A::Buttocks, 0.6),
            (A::Bust, -0.1),
            (A::ShoulderWidth, -0.9),
            (A::ShoulderSlope, -1.5),
            (A::Neck, -0.9),
            (A::UpperArms, -0.9),
            (A::Forearms, -0.9),
        ],
    ),
    build(
        "Lifter",
        0.0,
        [1.70, 70.0, 0.17, 1.35],
        &[
            (A::Waist, -1.7),
            (A::Belly, -1.7),
            (A::Hips, -0.8),
            (A::Back, 0.6),
            (A::ShoulderWidth, 0.4),
            (A::ShoulderSlope, -0.3),
            (A::Neck, -0.4),
            (A::UpperArms, -0.1),
            (A::Forearms, -0.4),
            (A::Thighs, 0.2),
            (A::Calves, 0.2),
            (A::Buttocks, 0.9),
            (A::ButtockLift, 0.8),
            (A::Ribcage, 1.0),
        ],
    ),
    build(
        "Curvy",
        0.0,
        [1.67, 80.0, 0.36, 1.0],
        &[
            (A::Waist, -2.9),
            (A::Belly, -0.8),
            (A::Bust, 1.6),
            (A::BustLift, -0.4),
            (A::Hips, 0.5),
            (A::Buttocks, 0.9),
            (A::ShoulderWidth, -0.7),
            (A::ShoulderSlope, -1.4),
            (A::Neck, -1.0),
            (A::UpperArms, -0.8),
            (A::Forearms, -0.9),
        ],
    ),
    build(
        "Full",
        0.0,
        [1.65, 102.0, 0.45, 1.0],
        &[
            (A::Waist, -1.7),
            (A::Bust, 0.8),
            (A::BustLift, -0.9),
            (A::ShoulderWidth, -0.5),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -1.0),
            (A::UpperArms, -0.4),
            (A::Forearms, -0.6),
            (A::Hips, 0.8),
            (A::Ribcage, 0.4),
        ],
    ),
    build(
        "Lean",
        1.0,
        [1.82, 66.0, 0.10, 0.9],
        &[
            (A::Waist, 0.3),
            (A::Belly, -1.2),
            (A::ShoulderSlope, -1.4),
            (A::ShoulderWidth, 0.2),
            (A::LegLength, 0.4),
            (A::Chest, 0.4),
            (A::UpperArms, -0.6),
            (A::Forearms, -0.6),
            (A::Neck, -0.6),
            (A::Hips, 0.2),
            (A::Ribcage, 0.6),
            (A::Back, 0.2),
        ],
    ),
    build(
        "Everyman",
        1.0,
        [1.77, 76.0, 0.19, 1.0],
        &[
            (A::Waist, -1.5),
            (A::Belly, -1.2),
            (A::ShoulderSlope, -1.2),
            (A::ShoulderWidth, 0.8),
            (A::Chest, 1.2),
            (A::Forearms, -0.6),
            (A::UpperArms, -0.4),
            (A::Neck, -0.5),
            (A::Hips, -0.4),
            (A::Back, 0.8),
            (A::Ribcage, -0.39028248587570624),
        ],
    ),
    build(
        "Swimmer",
        1.0,
        [1.86, 80.0, 0.10, 1.15],
        &[
            (A::Waist, -0.7),
            (A::Belly, -1.8),
            (A::ShoulderSlope, -0.7),
            (A::ShoulderWidth, 1.3),
            (A::Back, 1.6),
            (A::Chest, 1.5),
            (A::ArmLength, 0.6),
            (A::Forearms, -0.5),
            (A::Neck, -0.3),
            (A::Hips, 0.2),
            (A::Ribcage, 1.2),
        ],
    ),
    build(
        "Statue",
        1.0,
        [1.83, 84.0, 0.09, 1.3],
        &[
            (A::Waist, -1.1),
            (A::Belly, -2.0),
            (A::ShoulderWidth, 1.3),
            (A::ShoulderSlope, -0.4),
            (A::Back, 1.9),
            (A::Chest, 2.4),
            (A::UpperArms, 0.6),
            (A::Forearms, -0.3),
            (A::Thighs, 0.9),
            (A::Calves, 0.9),
            (A::Buttocks, 0.6),
            (A::ButtockLift, 0.6),
            (A::Hips, 0.2),
            (A::Ribcage, 1.0),
        ],
    ),
    build(
        "Titan",
        1.0,
        [1.84, 104.0, 0.09, 1.6],
        &[
            (A::Waist, -2.1),
            (A::Belly, -2.5),
            (A::ShoulderWidth, 2.0),
            (A::ShoulderSlope, 0.6),
            (A::Neck, 0.5),
            (A::Back, 2.6),
            (A::Chest, 2.8),
            (A::UpperArms, 1.8),
            (A::Forearms, 0.4),
            (A::Thighs, 1.2),
            (A::Calves, 1.0),
            (A::Buttocks, 0.8),
            (A::ButtockLift, 0.6),
            (A::Hips, 0.2),
            (A::Ribcage, 1.0),
        ],
    ),
    build(
        "Stocky",
        1.0,
        [1.68, 84.0, 0.23, 1.2],
        &[
            (A::Waist, -0.8),
            (A::Belly, -1.0),
            (A::ShoulderWidth, 0.8),
            (A::Chest, 0.6),
            (A::LegLength, -0.8),
            (A::ShoulderSlope, -0.5),
            (A::Forearms, -0.4),
            (A::Neck, -0.5),
        ],
    ),
    build(
        "Dad",
        1.0,
        [1.78, 92.0, 0.28, 1.0],
        &[
            (A::Belly, 0.5),
            (A::ShoulderSlope, -1.1),
            (A::ShoulderWidth, 0.3),
            (A::Waist, -0.3),
            (A::Forearms, -0.5),
            (A::Neck, -0.6),
        ],
    ),
    build(
        "Giant",
        1.0,
        [1.90, 140.0, 0.38, 1.2],
        &[
            (A::Belly, 0.4),
            (A::ShoulderWidth, 1.0),
            (A::ShoulderSlope, -1.1),
            (A::Neck, -0.9),
            (A::Forearms, -0.5),
        ],
    ),
];

/// The build with this name.
#[must_use]
pub fn body_type(name: &str) -> Option<&'static BodyType> {
    BODY_TYPES
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case(name))
}

impl BodyType {
    /// A recipe with this build; set the seed and face on it as you like.
    #[must_use]
    pub fn recipe(&self, seed: u64) -> PersonRecipe {
        PersonRecipe {
            seed,
            variety: 0.0,
            ..PersonRecipe::default()
        }
        .with_build(self)
    }
}

impl PersonRecipe {
    /// This person with the build of `b`: same face and seed, new body.
    #[must_use]
    pub fn with_build(self, b: &BodyType) -> Self {
        Self {
            sex: b.sex,
            height_m: b.height_m,
            mass_kg: Some(b.mass_kg),
            body_fat: b.body_fat,
            muscle: b.muscle,
            body: b.shape,
            ..self
        }
    }
}
