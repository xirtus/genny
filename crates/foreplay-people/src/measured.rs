// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What real adults of one height and weight measure.
//!
//! These slider amounts bring the average body with the sculpted form to the
//! average of the 1,986 women and 4,082 men of the 2012 US Army survey
//! (ANSUR II, public domain) of the same height and weight: tape sizes,
//! breadths and depths of trunk and limbs. Soldiers are fitter than most, so
//! the waist aims 1.5 cm wider than theirs and strong corrections are held
//! back. The survey has nobody as thin as the first column: there the belly is
//! hollow, by eye.

use crate::body_shape::{BodyArea as A, BodyShape};

/// Body mass index of each column below. GUESS: the whole first column.
const INDEX: [f32; 7] = [14.5, 19.0, 22.0, 25.0, 28.0, 32.0, 36.0];

type Row = (A, [f32; 7]);

const WOMEN: [Row; 13] = [
    (A::ShoulderWidth, [-0.9, -0.9, -0.7, 0.0, 0.9, 2.0, 3.2]),
    (A::Neck, [0.0, 0.0, 0.0, 0.4, 1.0, 1.6, 2.1]),
    (A::Ribcage, [-0.2, -0.2, -0.4, -0.7, -0.9, -1.1, -1.3]),
    (A::Back, [0.0, 0.0, -0.1, -0.1, -0.1, -0.2, -0.2]),
    (A::Waist, [-0.3, 0.0, -0.1, -0.3, -0.5, -0.7, -0.8]),
    (A::Belly, [-0.7, 0.0, -0.1, -0.3, -0.5, -0.8, -1.0]),
    (A::Hips, [-0.4, -0.4, -0.4, -0.3, -0.2, -0.3, -0.5]),
    (A::Buttocks, [0.1, 0.1, 0.1, 0.1, 0.2, 0.0, -0.2]),
    (A::Thighs, [0.2, 0.2, 0.3, 0.3, 0.6, 0.9, 1.1]),
    (A::Calves, [0.4, 0.4, 0.4, 0.4, 0.5, 0.4, 0.4]),
    (A::UpperArms, [0.1, 0.1, 0.1, 0.3, 0.7, 1.1, 1.5]),
    (A::Forearms, [0.5, 0.5, 0.6, 0.7, 0.7, 0.6, 0.5]),
    (A::LegLength, [0.0, 0.0, -0.1, -0.2, -0.3, -0.4, -0.6]),
];

const MEN: [Row; 13] = [
    (A::ShoulderWidth, [-1.7, -1.5, -1.3, -0.9, -0.4, 0.5, 1.7]),
    (A::Neck, [-1.0, -1.0, -0.6, -0.2, 0.3, 1.0, 1.7]),
    (A::Ribcage, [-0.3, -0.3, -0.2, -0.2, -0.3, -0.6, -0.9]),
    (A::Back, [-0.2, -0.2, 0.0, 0.1, 0.0, -0.1, -0.1]),
    (A::Waist, [-0.4, 0.9, 0.7, 0.4, 0.2, 0.0, -0.1]),
    (A::Belly, [-1.0, 0.6, 0.6, 0.4, 0.2, 0.0, -0.1]),
    (A::Hips, [0.2, 0.8, 0.6, 0.6, 0.4, 0.1, -0.1]),
    (A::Buttocks, [0.2, 0.2, 0.3, 0.3, 0.2, -0.1, -0.4]),
    (A::Thighs, [0.6, 0.8, 0.3, -0.3, -0.6, -0.3, 0.5]),
    (A::Calves, [0.3, 0.5, 0.4, 0.4, 0.3, 0.4, 0.4]),
    (A::UpperArms, [0.1, 0.1, -0.4, -0.7, -0.8, -0.7, -0.7]),
    (A::Forearms, [0.1, 0.1, 0.0, 0.1, 0.2, 0.2, 0.3]),
    (A::LegLength, [0.2, 0.2, 0.3, 0.1, 0.0, 0.2, 0.4]),
];

fn read(row: &[f32; 7], index: f32) -> f32 {
    let i = INDEX[1..6].iter().filter(|&&x| index >= x).count();
    let t = ((index - INDEX[i]) / (INDEX[i + 1] - INDEX[i])).clamp(0.0, 1.0);
    row[i] + (row[i + 1] - row[i]) * t
}

/// The amounts for this sex (0 woman to 1 man), height (metres) and mass
/// (kg).
pub(crate) fn correction(sex: f32, height_m: f32, mass_kg: f32) -> BodyShape {
    let index = mass_kg / height_m.powi(2);
    let sex = sex.clamp(0.0, 1.0);
    let mut shape = BodyShape::SCAN;
    for (rows, share) in [(&WOMEN, 1.0 - sex), (&MEN, sex)] {
        for (area, row) in rows {
            let amount = share * read(row, index);
            shape.set(*area, shape.get(*area) + amount);
        }
    }
    shape
}
