// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Faces and expressions learned from real head scans: Google's GNM Head
//! (Apache-2.0), carried onto the people mesh by
//! `scripts/people/cook_gnm_face.py` into `data/gnm_face.fpgf`.
//!
//! A face is [`IDENTITY`] numbers, each about -3..3 with 0 the average scan.
//! Set [`PersonRecipe::scan_face`](crate::PersonRecipe::scan_face) to give a
//! person a random one from their seed, or pass your own to
//! [`Person::with_scan_face`](crate::Person::with_scan_face).

use crate::basis::{BasisError, Rd, SparseBlock};
use crate::person::Rng;
use std::sync::OnceLock;

/// Cooked data shipped inside the crate (Apache-2.0, see `data/README.md`).
pub static BUILTIN_SCAN_FACES: &[u8] = include_bytes!("../data/gnm_face.fpgf");

/// Numbers that make one face.
pub const IDENTITY: usize = 170;
/// Scanned expressions, see [`ScanExpression`].
pub const SCAN_EXPRESSIONS: usize = 21;
/// Average faces in the data: two sexes by four regional groups.
const GROUPS: usize = 4;

/// Whole expressions averaged from scans of real people. Unlike a mix of
/// single muscles, each one moves the brows, eyes, cheeks and mouth together.
/// Left and right are the person's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ScanExpression {
    Surprise,
    Disgust,
    Suck,
    CompressFace,
    StretchFace,
    Happy,
    Squint,
    Platysma,
    Blow,
    Funneler,
    SmileWide,
    CornersDown,
    Pucker,
    WinkLeft,
    WinkRight,
    MouthLeft,
    MouthRight,
    LipsRollIn,
    Snarl,
    TongueCenter,
    /// `Happy` with the lips closed: the everyday smile.
    Smile,
}

impl ScanExpression {
    /// Every expression, in data order.
    pub const ALL: [ScanExpression; SCAN_EXPRESSIONS] = [
        ScanExpression::Surprise,
        ScanExpression::Disgust,
        ScanExpression::Suck,
        ScanExpression::CompressFace,
        ScanExpression::StretchFace,
        ScanExpression::Happy,
        ScanExpression::Squint,
        ScanExpression::Platysma,
        ScanExpression::Blow,
        ScanExpression::Funneler,
        ScanExpression::SmileWide,
        ScanExpression::CornersDown,
        ScanExpression::Pucker,
        ScanExpression::WinkLeft,
        ScanExpression::WinkRight,
        ScanExpression::MouthLeft,
        ScanExpression::MouthRight,
        ScanExpression::LipsRollIn,
        ScanExpression::Snarl,
        ScanExpression::TongueCenter,
        ScanExpression::Smile,
    ];
}

/// The scanned face shapes on the people mesh.
#[derive(Clone, Debug)]
pub struct ScanFaces {
    /// Metres per unit coefficient, in basis space.
    pub identity: SparseBlock,
    /// Metres at full strength, in basis space.
    pub expressions: SparseBlock,
    /// Coefficients of the people mesh's own mean head.
    pub origin: Vec<f32>,
    /// Average face per sex (female first) and group.
    pub averages: Vec<Vec<f32>>,
    /// How far each coefficient spreads among real people.
    pub spread: Vec<f32>,
    /// What one point of body mass index (kg/m^2) adds to a face.
    pub weight: Vec<f32>,
    /// Body mass index of the average scan.
    pub average_bmi: f32,
}

impl ScanFaces {
    /// Reads the `FPGF0002` format.
    ///
    /// # Errors
    /// On a bad header, unexpected sizes or short data.
    pub fn from_bytes(b: &[u8]) -> Result<Self, BasisError> {
        let mut r = Rd { b, o: 0 };
        if r.take(8)? != b"FPGF0002" {
            return Err(BasisError("not an FPGF0002 scan face file".into()));
        }
        let n = r.u32()? as usize;
        let sizes = [r.u32()? as usize, r.u32()? as usize, r.u32()? as usize];
        if sizes != [IDENTITY, 2 * GROUPS, SCAN_EXPRESSIONS] || n > b.len() {
            return Err(BasisError("unexpected scan face sizes".into()));
        }
        let index = r.u32s(n)?;
        let vertices = crate::basis::Basis::builtin().vertex_count();
        if index.iter().any(|&i| i as usize >= vertices) {
            return Err(BasisError("scan face vertex out of range".into()));
        }
        let origin = r.f32s(IDENTITY)?;
        let averages = (0..2 * GROUPS)
            .map(|_| r.f32s(IDENTITY))
            .collect::<Result<_, _>>()?;
        let spread = r.f32s(IDENTITY)?;
        let weight = r.f32s(IDENTITY)?;
        let average_bmi = r.f32s(1)?[0];
        let identity = r.shapes(IDENTITY, n)?;
        let expressions = r.shapes(SCAN_EXPRESSIONS, n)?;
        if r.o != b.len() {
            return Err(BasisError("scan face file has the wrong size".into()));
        }
        Ok(Self {
            identity: SparseBlock {
                index: index.clone(),
                shapes: identity,
            },
            expressions: SparseBlock {
                index,
                shapes: expressions,
            },
            origin,
            averages,
            spread,
            weight,
            average_bmi,
        })
    }

    /// The built-in faces (parsed once).
    ///
    /// # Panics
    /// Never for the shipped data (checked by tests).
    #[must_use]
    pub fn builtin() -> &'static ScanFaces {
        static S: OnceLock<ScanFaces> = OnceLock::new();
        S.get_or_init(|| ScanFaces::from_bytes(BUILTIN_SCAN_FACES).expect("built-in scan faces"))
    }

    /// Average face for a `sex` (0 female .. 1 male) and group weights
    /// (Middle Eastern, Asian, white, black: the labels GNM was trained
    /// with; any mix, scaled to sum to one).
    #[must_use]
    pub fn average(&self, sex: f32, groups: [f32; GROUPS]) -> Vec<f32> {
        let m = sex.clamp(0.0, 1.0);
        let total = groups.iter().map(|g| g.max(0.0)).sum::<f32>().max(1e-6);
        let mut out = vec![0.0; IDENTITY];
        for (i, face) in self.averages.iter().enumerate() {
            let s = if i < GROUPS { 1.0 - m } else { m };
            let w = s * groups[i % GROUPS].max(0.0) / total;
            for (o, f) in out.iter_mut().zip(face) {
                *o += w * f;
            }
        }
        out
    }

    /// A random face: an average for `sex` and a random mix of groups, plus
    /// `variety` times the spread of real people. Same seed, same face.
    #[must_use]
    pub fn random(&self, seed: u64, sex: f32, variety: f32) -> Vec<f32> {
        let mut r = Rng::new(seed ^ 0x6A09_E667_F3BC_C908);
        // Cubed, so most people lean clearly toward one or two groups.
        let groups = std::array::from_fn(|_| r.uniform().powi(3) + 1e-3);
        let mut c = self.average(sex, groups);
        for (o, s) in c.iter_mut().zip(&self.spread) {
            *o += variety * s * r.normal().clamp(-2.5, 2.5);
        }
        c
    }

    /// Makes the face `c` as full or as lean as an average body of this mass
    /// index has it (18.5 is lean, 30 heavy; kept within 16 to 45).
    pub fn set_weight(&self, c: &mut [f32], bmi: f32) {
        let points = bmi.clamp(16.0, 45.0) - self.average_bmi;
        for (o, w) in c.iter_mut().zip(&self.weight) {
            *o += points * w;
        }
    }

    /// Adds `amount` of the way from the mean head to the face `c`
    /// (missing numbers count as the mean head's own).
    pub fn add_into(&self, out: &mut [[f32; 3]], c: &[f32], amount: f32) {
        let d: Vec<f32> = c.iter().zip(&self.origin).map(|(c, o)| c - o).collect();
        self.identity.add_into(out, &d, amount);
    }
}
