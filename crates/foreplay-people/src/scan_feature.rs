// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sliders for scanned faces: change one measurement of a face, such as the
//! jaw's width, the way it varies among real people, while the other
//! measurements stay where they are ([`ScanFaces::shape`]).

use crate::scan_face::{IDENTITY, ScanFaces};
use std::sync::OnceLock;

/// A measurement of the face. More of it is wider, longer, taller, fuller
/// or further forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ScanFeature {
    /// Across the cheekbones.
    FaceWidth,
    /// Across the corners of the jaw.
    JawWidth,
    ChinWidth,
    /// Bridge of the nose to under the chin.
    FaceLength,
    /// How open the eyes are.
    EyeHeight,
    EyeWidth,
    EyeSpacing,
    /// Outer corners above the inner ones.
    EyeTilt,
    NoseWidth,
    NoseLength,
    /// How far the tip stands out from the nostrils.
    NoseTip,
    /// How far the bridge stands out from the inner eye corners.
    NoseBridge,
    MouthWidth,
    LipFullness,
    /// How far the chin stands out from the mouth.
    ChinForward,
    /// How far the brow stands out over the eyes.
    BrowRidge,
}

const FEATURES: usize = 16;
/// The right twin of a left vertex on the people mesh.
const RIGHT: usize = 2886;

/// Vertex, axis and weight. Off the midline only the left side is listed.
type Term = (usize, usize, f32);

const NASION: usize = 2781;
const SUBNASALE: usize = 2759;
const EYE_IN: usize = 1334;
const EYE_OUT: usize = 1548;
const ALAR_BASE: usize = 1807;
const LIP_LOW: usize = 2736;

const TERMS: [&[Term]; FEATURES] = [
    &[(1037, 0, 1.0)],
    &[(2269, 0, 1.0)],
    &[(926, 0, 1.0)],
    &[(NASION, 1, 1.0), (2834, 1, -1.0)],
    &[(1734, 1, 1.0), (1915, 1, -1.0)],
    &[(EYE_OUT, 0, 1.0), (EYE_IN, 0, -1.0)],
    &[(EYE_IN, 0, 1.0)],
    &[(EYE_OUT, 1, 1.0), (EYE_IN, 1, -1.0)],
    &[(780, 0, 1.0)],
    &[(NASION, 1, 1.0), (SUBNASALE, 1, -1.0)],
    &[(2767, 2, 1.0), (ALAR_BASE, 2, -1.0)],
    &[(NASION, 2, 1.0), (EYE_IN, 2, -1.0)],
    &[(1006, 0, 1.0)],
    &[(2751, 1, 1.0), (LIP_LOW, 1, -1.0)],
    &[(2830, 2, 1.0), (LIP_LOW, 2, -1.0)],
    &[(964, 2, 1.0), (EYE_OUT, 2, -1.0)],
];

impl ScanFeature {
    /// Every feature.
    pub const ALL: [ScanFeature; FEATURES] = [
        ScanFeature::FaceWidth,
        ScanFeature::JawWidth,
        ScanFeature::ChinWidth,
        ScanFeature::FaceLength,
        ScanFeature::EyeHeight,
        ScanFeature::EyeWidth,
        ScanFeature::EyeSpacing,
        ScanFeature::EyeTilt,
        ScanFeature::NoseWidth,
        ScanFeature::NoseLength,
        ScanFeature::NoseTip,
        ScanFeature::NoseBridge,
        ScanFeature::MouthWidth,
        ScanFeature::LipFullness,
        ScanFeature::ChinForward,
        ScanFeature::BrowRidge,
    ];

    /// The measurement on a set of people-mesh vertices, in metres. Widths
    /// are from the middle of the face to one side.
    #[must_use]
    pub fn measure(self, vertices: &[[f32; 3]]) -> f32 {
        terms(self).map(|(v, axis, w)| w * vertices[v][axis]).sum()
    }
}

/// Both sides of a feature's terms, averaged.
fn terms(f: ScanFeature) -> impl Iterator<Item = Term> {
    TERMS[f as usize].iter().flat_map(|&(v, axis, w)| {
        let (twin, sign) = match v {
            0..RIGHT if !(2720..=2850).contains(&v) => {
                (v + RIGHT, if axis == 0 { -1.0 } else { 1.0 })
            }
            _ => (v, 1.0),
        };
        [(v, axis, 0.5 * w), (twin, axis, 0.5 * w * sign)]
    })
}

/// For each feature, the face change that moves it by one standard deviation
/// and leaves the others alone.
fn directions(faces: &ScanFaces) -> Vec<Vec<f32>> {
    // How much each identity number moves each feature, over people's spread
    // and in standard deviations of the feature.
    let at = |v: usize| faces.identity.index.iter().position(|&i| i as usize == v);
    let rows: Vec<Vec<f32>> = ScanFeature::ALL
        .iter()
        .map(|&f| {
            let places: Vec<_> = terms(f)
                .filter_map(|(v, a, w)| Some((at(v)?, a, w)))
                .collect();
            let mut row: Vec<f32> = (0..IDENTITY)
                .map(|k| {
                    let shape = &faces.identity.shapes[k];
                    let d: f32 = places.iter().map(|&(i, a, w)| w * shape[i][a]).sum();
                    d * faces.spread[k]
                })
                .collect();
            let sd = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            row.iter_mut().for_each(|x| *x /= sd);
            row
        })
        .collect();
    // The likeliest change that does it: spread * R^T (R R^T)^-1. The small
    // ridge keeps closely tied features from needing huge changes.
    let mut a = vec![[0.0f32; 2 * FEATURES]; FEATURES];
    for i in 0..FEATURES {
        for j in 0..FEATURES {
            a[i][j] = rows[i].iter().zip(&rows[j]).map(|(x, y)| x * y).sum();
        }
        a[i][i] += 0.02;
        a[i][FEATURES + i] = 1.0;
    }
    for i in 0..FEATURES {
        // Symmetric and positive definite: no pivoting needed.
        let p = a[i][i];
        a[i].iter_mut().for_each(|x| *x /= p);
        let pivot = a[i];
        for (j, row) in a.iter_mut().enumerate() {
            if j != i {
                let f = row[i];
                row.iter_mut().zip(pivot).for_each(|(x, p)| *x -= f * p);
            }
        }
    }
    (0..FEATURES)
        .map(|f| {
            (0..IDENTITY)
                .map(|k| {
                    let sum: f32 = (0..FEATURES).map(|j| a[j][FEATURES + f] * rows[j][k]).sum();
                    sum * faces.spread[k]
                })
                .collect()
        })
        .collect()
}

impl ScanFaces {
    /// Changes measurements of the face `c`, each by a number of standard
    /// deviations among real people: -2..2 is the everyday range. The rest of
    /// the face follows the way it does in real people. Made for the
    /// [built-in faces](ScanFaces::builtin).
    pub fn shape(&self, c: &mut [f32], changes: &[(ScanFeature, f32)]) {
        static D: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
        let d = D.get_or_init(|| directions(ScanFaces::builtin()));
        for &(f, amount) in changes {
            for (o, x) in c.iter_mut().zip(&d[f as usize]) {
                *o += amount * x;
            }
        }
    }
}
