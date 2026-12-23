// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Named adult builds to start from. Each is a [`PersonRecipe`] without a
//! face: height, mass, fat, muscle and [`BodyShape`] sliders.
//! The values are ours, set by eye and tape on our own bodies.

use crate::body_layers::{BodyLayers, Bone as B, FatPad as F, Muscle as M};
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
    /// More sliders, for the sculpted form only.
    pub on_form: BodyShape,
    /// Single muscles and fat pads, and how firmly the muscles show.
    pub layers: BodyLayers,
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
        on_form: BodyShape::SCAN,
        layers: BodyLayers::NONE,
    }
}

/// More or less muscle and flesh all over (see [`BodyLayers::brawn`]).
const fn bulk(b: BodyType, brawn: f32, flesh: f32) -> BodyType {
    let mut layers = b.layers;
    layers.brawn = brawn;
    layers.flesh = flesh;
    BodyType { layers, ..b }
}

const fn flesh(b: BodyType, muscles: &[(M, f32)], fat: &[(F, f32)], tone: f32) -> BodyType {
    BodyType {
        layers: BodyLayers::of(muscles, fat, tone),
        ..b
    }
}

/// Hips carried further forward under the ribs, centimetres.
const fn hips_forward(b: BodyType, cm: f32) -> BodyType {
    let mut layers = b.layers;
    layers.bones[B::PelvisForward as usize] = cm;
    BodyType { layers, ..b }
}

/// Sliders the sculpted form gets on top of the build's own.
const fn formed(b: BodyType, shape: &[(A, f32)]) -> BodyType {
    BodyType {
        on_form: BodyShape::of(shape),
        ..b
    }
}

/// Women first, then men; roughly slim to heavy. For old and young adults put
/// any of them through [`PersonRecipe::set_life`](crate::PersonRecipe::set_life).
pub const BODY_TYPES: [BodyType; 33] = [
    build(
        "Petite",
        0.0,
        [1.50, 44.0, 0.23, 1.0],
        &[
            (A::Waist, -1.2),
            (A::Belly, -1.0),
            (A::Bust, 0.5),
            (A::BustLift, 0.6),
            (A::Hips, -0.1),
            (A::Thighs, 0.5),
            (A::Buttocks, 0.7),
            (A::Calves, 0.6),
            (A::LegLength, 0.7),
            (A::ShoulderWidth, -1.3),
            (A::ShoulderSlope, -1.3),
            (A::Neck, -1.0),
            (A::UpperArms, -1.0),
            (A::Forearms, -0.8),
        ],
    ),
    build(
        "Wisp",
        0.0,
        [1.57, 45.0, 0.18, 0.8],
        &[
            (A::Waist, 0.3),
            (A::Ribcage, 0.2),
            (A::Belly, -1.2),
            (A::Hips, -1.3),
            (A::Thighs, -0.4),
            (A::Buttocks, 0.1),
            (A::Bust, -0.6),
            (A::BustLift, 0.6),
            (A::Calves, 0.1),
            (A::LegLength, 0.9),
            (A::ShoulderWidth, -1.6),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -1.0),
            (A::UpperArms, -1.1),
            (A::Forearms, -0.9),
        ],
    ),
    build(
        "Reed",
        0.0,
        [1.70, 43.0, 0.10, 0.65],
        &[
            (A::Waist, 2.6),
            (A::Ribcage, 2.9),
            (A::Hips, -1.0),
            (A::ShoulderWidth, -1.0),
            (A::LegLength, 0.6),
            (A::Buttocks, -0.5),
            (A::Bust, -0.3),
        ],
    ),
    hips_forward(
        bulk(
            formed(
                build(
                    "Runway",
                    0.0,
                    [1.72, 51.0, 0.19, 0.85],
                    &[
                        (A::Waist, -0.9),
                        (A::Belly, -1.2),
                        (A::Ribcage, 0.1),
                        (A::Hips, -0.9),
                        (A::Thighs, 0.1),
                        (A::Bust, 0.2),
                        (A::LegLength, 1.4),
                        (A::ShoulderWidth, -1.3),
                        (A::ShoulderSlope, -1.6),
                        (A::Neck, -0.8),
                        (A::UpperArms, -1.0),
                        (A::Forearms, -0.8),
                        (A::Calves, 0.5),
                        (A::BustLift, 1.0),
                    ],
                ),
                &[
                    (A::Belly, -0.2),
                    (A::Ribcage, -0.4),
                    (A::Back, -0.5),
                    (A::Hips, 1.0),
                    (A::Thighs, 1.2),
                    (A::Buttocks, -0.2),
                    (A::Calves, -0.2),
                    (A::LegLength, 0.2),
                ],
            ),
            0.3,
            0.2,
        ),
        2.0,
    ),
    hips_forward(
        bulk(
            flesh(
                build(
                    "Runway, second cut",
                    0.0,
                    [1.75, 43.0, 0.13, 0.9],
                    &[
                        (A::Waist, -0.5),
                        (A::Belly, -1.2),
                        (A::Ribcage, 0.3),
                        (A::Hips, 0.9),
                        (A::Thighs, 1.5),
                        (A::Bust, -0.4),
                        (A::LegLength, 1.4),
                        (A::ShoulderWidth, -1.1),
                        (A::ShoulderSlope, -1.6),
                        (A::Neck, -0.8),
                        (A::UpperArms, 0.6),
                        (A::Forearms, -0.8),
                        (A::Calves, 0.5),
                        (A::Buttocks, 1.6),
                        (A::BustLift, 1.0),
                    ],
                ),
                &[(M::Calves, 1.6)],
                &[],
                0.4,
            ),
            -0.4,
            -0.8,
        ),
        3.5,
    ),
    bulk(
        flesh(
            build(
                "Runway, first cut",
                0.0,
                [1.75, 43.0, 0.13, 0.9],
                &[
                    (A::Waist, -0.5),
                    (A::Belly, -1.2),
                    (A::Ribcage, 0.3),
                    (A::Hips, -0.7),
                    (A::Thighs, 0.1),
                    (A::Bust, -0.4),
                    (A::LegLength, 1.4),
                    (A::ShoulderWidth, -1.1),
                    (A::ShoulderSlope, -1.6),
                    (A::Neck, -0.8),
                    (A::UpperArms, 0.6),
                    (A::Forearms, -0.8),
                    (A::Calves, 0.5),
                    (A::Buttocks, 0.4),
                    (A::BustLift, 1.0),
                ],
            ),
            &[],
            &[],
            0.4,
        ),
        -0.4,
        -0.8,
    ),
    build(
        "Willow",
        0.0,
        [1.74, 55.0, 0.19, 0.85],
        &[
            (A::Waist, -0.9),
            (A::Belly, -1.2),
            (A::Ribcage, 0.1),
            (A::Hips, -0.9),
            (A::Thighs, 0.1),
            (A::Bust, 0.5),
            (A::LegLength, 1.4),
            (A::ShoulderWidth, -1.1),
            (A::ShoulderSlope, -1.6),
            (A::Neck, -0.8),
            (A::UpperArms, -1.0),
            (A::Forearms, -0.8),
            (A::Calves, 0.5),
            (A::Buttocks, 0.4),
            (A::BustLift, 1.2),
        ],
    ),
    build(
        "Runner",
        0.0,
        [1.68, 57.0, 0.17, 1.1],
        &[
            (A::Waist, -1.2),
            (A::Belly, -1.5),
            (A::Hips, -0.1),
            (A::Thighs, 0.5),
            (A::Bust, 0.6),
            (A::Buttocks, 1.2),
            (A::ButtockLift, 0.7),
            (A::ShoulderWidth, -0.8),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -0.7),
            (A::UpperArms, -0.7),
            (A::Forearms, -0.6),
            (A::Calves, 1.0),
            (A::Ribcage, 0.5),
            (A::LegLength, 0.9),
            (A::BustLift, 0.7),
        ],
    ),
    build(
        "Classic",
        0.0,
        [1.70, 62.0, 0.24, 1.0],
        &[
            (A::Waist, -1.7),
            (A::Belly, -1.3),
            (A::Bust, 1.6),
            (A::BustLift, 0.7),
            (A::Hips, 0.8),
            (A::Thighs, 1.0),
            (A::Buttocks, 2.1),
            (A::Ribcage, 0.6),
            (A::Calves, 1.2),
            (A::LegLength, 1.2),
            (A::ShoulderWidth, -1.1),
            (A::ShoulderSlope, -1.3),
            (A::Neck, -1.0),
            (A::UpperArms, -1.2),
            (A::Forearms, -0.9),
            (A::Back, 0.4),
        ],
    ),
    build(
        "Classic slim",
        0.0,
        [1.70, 60.0, 0.23, 1.0],
        &[
            (A::Waist, -1.3),
            (A::Belly, -1.2),
            (A::Bust, 1.1),
            (A::BustLift, 0.7),
            (A::Hips, 0.2),
            (A::Thighs, 1.0),
            (A::Buttocks, 0.9),
            (A::Ribcage, 0.1),
            (A::Calves, 1.2),
            (A::LegLength, 1.2),
            (A::ShoulderWidth, -1.1),
            (A::ShoulderSlope, -1.3),
            (A::Neck, -1.0),
            (A::UpperArms, -1.2),
            (A::Forearms, -0.9),
        ],
    ),
    build(
        "Hourglass",
        0.0,
        [1.68, 65.0, 0.27, 1.0],
        &[
            (A::Waist, -2.8),
            (A::Belly, -1.3),
            (A::Bust, 2.4),
            (A::BustLift, 0.7),
            (A::Hips, 1.2),
            (A::Thighs, 1.0),
            (A::Buttocks, 1.8),
            (A::Ribcage, 0.1),
            (A::Calves, 1.2),
            (A::LegLength, 0.9),
            (A::ShoulderWidth, -1.1),
            (A::ShoulderSlope, -1.3),
            (A::Neck, -1.0),
            (A::UpperArms, -1.2),
            (A::Forearms, -0.9),
        ],
    ),
    build(
        "Classic, first cut",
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
            (A::Thighs, 0.1),
            (A::Bust, -0.3),
            (A::ShoulderWidth, -0.7),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -0.6),
            (A::UpperArms, -0.7),
            (A::Forearms, -0.6),
            (A::Ribcage, 1.0),
            (A::Calves, 0.4),
            (A::LegLength, 0.5),
        ],
    ),
    build(
        "Pear",
        0.0,
        [1.64, 68.0, 0.31, 1.0],
        &[
            (A::Waist, -2.5),
            (A::Belly, -0.9),
            (A::Hips, 1.1),
            (A::Thighs, 0.8),
            (A::Buttocks, 1.1),
            (A::Bust, 0.3),
            (A::ShoulderWidth, -1.1),
            (A::ShoulderSlope, -1.5),
            (A::Neck, -0.9),
            (A::UpperArms, -0.9),
            (A::Forearms, -0.9),
            (A::Calves, 0.8),
            (A::LegLength, 0.5),
        ],
    ),
    build(
        "Lifter",
        0.0,
        [1.70, 70.0, 0.17, 1.35],
        &[
            (A::Waist, -2.0),
            (A::Belly, -1.4),
            (A::Hips, 0.0),
            (A::Back, 0.6),
            (A::ShoulderWidth, -0.2),
            (A::ShoulderSlope, -0.3),
            (A::Neck, -0.4),
            (A::UpperArms, -0.1),
            (A::Forearms, -0.4),
            (A::Thighs, 1.1),
            (A::Calves, 1.1),
            (A::Buttocks, 1.7),
            (A::ButtockLift, 0.8),
            (A::Ribcage, 0.2),
            (A::LegLength, 0.8),
            (A::Bust, 1.2),
        ],
    ),
    build(
        "Curvy",
        0.0,
        [1.67, 80.0, 0.36, 1.0],
        &[
            (A::Waist, -1.9),
            (A::Belly, -1.2),
            (A::Bust, 1.5),
            (A::BustLift, -0.4),
            (A::Hips, 0.9),
            (A::Buttocks, 1.6),
            (A::ShoulderWidth, -1.0),
            (A::ShoulderSlope, -1.4),
            (A::Neck, -1.0),
            (A::UpperArms, -0.8),
            (A::Forearms, -0.9),
            (A::LegLength, 0.6),
            (A::Calves, 0.8),
        ],
    ),
    build(
        "Full",
        0.0,
        [1.65, 102.0, 0.45, 1.0],
        &[
            (A::Waist, -0.8),
            (A::Bust, 1.2),
            (A::BustLift, -0.9),
            (A::ShoulderWidth, -0.8),
            (A::ShoulderSlope, -1.2),
            (A::Neck, -1.0),
            (A::UpperArms, -0.4),
            (A::Forearms, -0.6),
            (A::Hips, 1.0),
            (A::Ribcage, 0.4),
            (A::LegLength, 0.3),
            (A::Calves, 0.4),
            (A::Buttocks, 0.8),
        ],
    ),
    build(
        "Grand",
        0.0,
        [1.68, 140.0, 0.55, 1.0],
        &[
            (A::ShoulderSlope, -0.8),
            (A::Neck, -0.6),
            (A::Forearms, -0.4),
        ],
    ),
    // Thin three ways: bones, small muscles and nothing else...
    flesh(
        build(
            "Rail",
            1.0,
            [1.80, 58.0, 0.08, 0.7],
            &[(A::Neck, -0.4), (A::Waist, 0.4)],
        ),
        &[(M::Pecs, -1.0), (M::Delts, -0.6), (M::Glutes, -0.8)],
        &[],
        0.8,
    ),
    // ... thin with worked muscles...
    flesh(
        build(
            "Wiry",
            1.0,
            [1.77, 63.0, 0.07, 1.1],
            &[(A::ShoulderWidth, 0.4), (A::Back, 0.7), (A::Neck, -0.2)],
        ),
        &[
            (M::Delts, 1.4),
            (M::Pecs, 0.5),
            (M::Biceps, 1.5),
            (M::Triceps, 1.4),
            (M::Forearms, 0.4),
            (M::Lats, 0.8),
            (M::Quads, 0.8),
            (M::Calves, 0.8),
        ],
        &[],
        1.3,
    ),
    // ... and thin arms with a soft middle.
    flesh(
        build(
            "Slack",
            1.0,
            [1.78, 66.0, 0.25, 0.7],
            &[
                (A::ShoulderWidth, -0.5),
                (A::ShoulderSlope, -0.6),
                (A::Neck, -0.5),
            ],
        ),
        &[
            (M::Delts, -1.4),
            (M::Pecs, -1.5),
            (M::Biceps, -1.0),
            (M::Triceps, -1.0),
            (M::Quads, -0.8),
            (M::Glutes, -1.2),
        ],
        &[
            (F::Chest, 0.8),
            (F::LowerBelly, 1.8),
            (F::UpperBelly, 0.9),
            (F::Flanks, 1.2),
        ],
        0.3,
    ),
    build(
        "Compact",
        1.0,
        [1.55, 60.0, 0.16, 1.1],
        &[
            (A::Waist, -0.9),
            (A::Belly, -1.0),
            (A::Chest, 0.7),
            (A::ShoulderWidth, 0.5),
            (A::Back, 0.5),
        ],
    ),
    formed(
        bulk(
            flesh(
                build(
                    "Lean",
                    1.0,
                    [1.82, 66.0, 0.10, 0.9],
                    &[
                        (A::Waist, 0.3),
                        (A::Belly, -0.4),
                        (A::ShoulderSlope, -1.4),
                        (A::ShoulderWidth, 0.2),
                        (A::LegLength, 0.4),
                        (A::Chest, 0.1),
                        (A::UpperArms, -0.6),
                        (A::Forearms, -0.6),
                        (A::Neck, -0.6),
                        (A::Hips, 0.2),
                        (A::Ribcage, 0.6),
                        (A::Back, 0.2),
                    ],
                ),
                &[
                    (M::Delts, 0.7),
                    (M::Biceps, 0.6),
                    (M::Triceps, 0.7),
                    (M::Forearms, 0.5),
                    (M::Pecs, 0.2),
                    (M::Quads, 0.4),
                    (M::Calves, 0.4),
                ],
                &[],
                1.25,
            ),
            0.3,
            0.0,
        ),
        &[(A::Waist, 0.8), (A::Belly, 1.2)],
    ),
    flesh(
        build(
            "Everyman",
            1.0,
            [1.77, 76.0, 0.19, 1.0],
            &[
                (A::Waist, -0.3),
                (A::Belly, -0.6),
                (A::ShoulderSlope, -1.2),
                (A::ShoulderWidth, 0.8),
                (A::Chest, 0.4),
                (A::Forearms, -0.6),
                (A::UpperArms, -0.4),
                (A::Neck, -0.5),
                (A::Hips, -0.4),
                (A::Back, 0.5),
                (A::Ribcage, -0.4),
            ],
        ),
        &[
            (M::Delts, 0.6),
            (M::Biceps, 0.5),
            (M::Triceps, 0.6),
            (M::Forearms, 0.5),
            (M::Pecs, 0.1),
            (M::Quads, 0.3),
            (M::Calves, 0.3),
        ],
        &[],
        1.2,
    ),
    formed(
        bulk(
            flesh(
                build(
                    "Swimmer",
                    1.0,
                    [1.86, 80.0, 0.10, 1.15],
                    &[
                        (A::Waist, -0.7),
                        (A::Belly, -1.0),
                        (A::ShoulderSlope, -0.7),
                        (A::ShoulderWidth, 1.3),
                        (A::Back, 1.6),
                        (A::Chest, 0.6),
                        (A::ArmLength, 0.6),
                        (A::Forearms, -0.5),
                        (A::Neck, -0.3),
                        (A::Hips, 0.2),
                        (A::Ribcage, 0.6),
                    ],
                ),
                &[
                    (M::Delts, 1.0),
                    (M::Biceps, 0.8),
                    (M::Triceps, 1.0),
                    (M::Forearms, 0.7),
                    (M::Pecs, 0.2),
                    (M::Quads, 0.6),
                    (M::Calves, 0.6),
                ],
                &[],
                1.3,
            ),
            0.5,
            0.0,
        ),
        &[(A::Waist, 0.3), (A::Belly, 1.0)],
    ),
    formed(
        bulk(
            flesh(
                build(
                    "Statue",
                    1.0,
                    [1.83, 84.0, 0.09, 1.3],
                    &[
                        (A::Waist, -0.7),
                        (A::Belly, -0.4),
                        (A::ShoulderWidth, 1.3),
                        (A::ShoulderSlope, -0.4),
                        (A::Back, 0.7),
                        (A::Chest, 0.2),
                        (A::UpperArms, 0.6),
                        (A::Forearms, -0.3),
                        (A::Thighs, 0.9),
                        (A::Calves, 0.9),
                        (A::Buttocks, 0.6),
                        (A::ButtockLift, 0.6),
                        (A::Hips, 0.2),
                        (A::Ribcage, 0.1),
                    ],
                ),
                &[
                    (M::Delts, 0.4),
                    (M::Biceps, 0.2),
                    (M::Triceps, 0.4),
                    (M::Forearms, 0.5),
                    (M::Pecs, 0.2),
                    (M::Quads, 0.8),
                    (M::Calves, 0.8),
                ],
                &[],
                1.0,
            ),
            0.6,
            0.0,
        ),
        &[(A::Waist, -0.8), (A::Hips, -0.6), (A::ShoulderWidth, 0.4)],
    ),
    formed(
        bulk(
            flesh(
                build(
                    "Bodybuilder",
                    1.0,
                    [1.76, 81.0, 0.07, 1.6],
                    &[
                        (A::Waist, -1.0),
                        (A::Belly, -0.4),
                        (A::ShoulderWidth, 1.6),
                        (A::ShoulderSlope, 0.6),
                        (A::Neck, 0.5),
                        (A::Back, 0.9),
                        (A::Chest, 0.2),
                        (A::UpperArms, 1.0),
                        (A::Forearms, 0.4),
                        (A::Thighs, 1.2),
                        (A::Calves, 1.0),
                        (A::Buttocks, 0.8),
                        (A::ButtockLift, 0.6),
                        (A::Hips, 0.2),
                        (A::Ribcage, 0.1),
                    ],
                ),
                &[
                    (M::Delts, 0.4),
                    (M::Biceps, 0.3),
                    (M::Triceps, 0.5),
                    (M::Forearms, 0.5),
                    (M::Pecs, 0.2),
                    (M::Lats, 1.4),
                    (M::Abs, 0.5),
                    (M::Quads, 0.9),
                    (M::Calves, 0.8),
                ],
                &[],
                1.0,
            ),
            0.9,
            0.0,
        ),
        &[(A::Waist, -1.25), (A::Hips, -0.9), (A::ShoulderWidth, 0.7)],
    ),
    build(
        "Titan",
        1.0,
        [1.84, 104.0, 0.09, 1.6],
        &[
            (A::Waist, -0.4),
            (A::Belly, -0.4),
            (A::ShoulderWidth, 1.6),
            (A::ShoulderSlope, 0.6),
            (A::Neck, 0.5),
            (A::Back, 0.9),
            (A::Chest, 0.3),
            (A::UpperArms, 1.8),
            (A::Forearms, 0.4),
            (A::Thighs, 1.2),
            (A::Calves, 1.0),
            (A::Buttocks, 0.8),
            (A::ButtockLift, 0.6),
            (A::Hips, 0.2),
            (A::Ribcage, 0.0),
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
    formed(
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
        &[(A::Waist, -0.8), (A::ShoulderWidth, 0.9)],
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
    build(
        "Tower",
        1.0,
        [2.08, 108.0, 0.13, 1.1],
        &[
            (A::Waist, -0.6),
            (A::Belly, -0.8),
            (A::Chest, 0.6),
            (A::ShoulderWidth, 0.6),
            (A::Back, 0.4),
        ],
    ),
    build(
        "Colossus",
        1.0,
        [1.88, 195.0, 0.50, 1.0],
        &[(A::ShoulderWidth, 0.6)],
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
    /// The sliders for the sculpted form. They were tuned on the plain scan,
    /// where part of each one only made up for its flat chest and seat and
    /// its straight waist; the form has those already.
    /// GUESS: the shares, by eye.
    fn on_sculpt(&self) -> BodyShape {
        let man = self.sex.clamp(0.0, 1.0);
        let mut shape = self.shape;
        for (area, woman, men) in [
            (A::Ribcage, 0.0, 0.0),
            (A::Back, 0.5, 0.5),
            (A::Chest, 0.5, 0.0),
            (A::Bust, 0.4, 0.0),
            (A::BustLift, 0.4, 0.0),
            (A::Waist, 0.6, 0.0),
            (A::Belly, 0.5, 0.2),
            (A::Buttocks, 0.35, 0.5),
        ] {
            shape.set(area, shape.get(area) * (woman + (men - woman) * man));
        }
        // Wide ribs held the plain scan's thinnest women open.
        if self.shape.get(A::Ribcage) > 2.0 {
            shape.set(A::Waist, 0.0);
        }
        shape.plus(&self.on_form, 1.0)
    }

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
            measured: 0.0,
            sculpt: 1.0,
            body: b.on_sculpt(),
            layers: b.layers,
            ..self
        }
    }

    /// This person with the build of `b` as it was first made, before the
    /// sculpted form: the shapes of the first presets, kept as they were.
    #[must_use]
    pub fn with_first_build(self, b: &BodyType) -> Self {
        Self {
            sculpt: 0.0,
            body: b.shape,
            ..self.with_build(b)
        }
    }
}
