// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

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
/// Stream of each person's own shade.
const OWN: u64 = 0x78DD_E6E5_FD29_F054;
/// Average faces in the data: two sexes by four regional groups.
const GROUPS: usize = 4;

/// The regional groups GNM's scans are labelled with. They are broad: each
/// covers many peoples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ScanGroup {
    MiddleEastern,
    Asian,
    White,
    Black,
}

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

    /// A face for `sex` that is `strength` of the way from the average of all
    /// groups to the average of `group`. Averages wash out what sets faces
    /// apart, so 1 looks mild and 1.5 to 2 looks like a person of the group.
    #[must_use]
    pub fn leaning(&self, sex: f32, group: ScanGroup, strength: f32) -> Vec<f32> {
        let mut one = [0.0; GROUPS];
        one[group as usize] = 1.0;
        let mut face = self.average(sex, [1.0; GROUPS]);
        for (o, g) in face.iter_mut().zip(self.average(sex, one)) {
            *o += strength * (g - *o);
        }
        face
    }

    /// Moves the face `c` away from where it is by `variety` times the
    /// spread of real people. Same seed, same change.
    pub fn vary(&self, c: &mut [f32], seed: u64, variety: f32) {
        self.vary_with(c, &mut Rng::new(seed), variety);
    }

    fn vary_with(&self, c: &mut [f32], r: &mut Rng, variety: f32) {
        for (o, s) in c.iter_mut().zip(&self.spread) {
            *o += variety * s * r.normal().clamp(-2.5, 2.5);
        }
    }

    /// The mix of groups (see [`ScanFaces::average`]) behind a seed's face.
    #[must_use]
    pub fn groups(seed: u64) -> [f32; GROUPS] {
        Self::draw(seed).0
    }

    /// A seed's groups, and its random numbers from there on.
    fn draw(seed: u64) -> ([f32; GROUPS], Rng) {
        let mut r = Rng::new(seed ^ 0x6A09_E667_F3BC_C908);
        // Cubed, so most people lean clearly toward one or two groups.
        (std::array::from_fn(|_| r.uniform().powi(3) + 1e-3), r)
    }

    /// A skin tone (0 very fair .. 1 very deep) that goes with a seed's face.
    ///
    /// GNM has no skin colours, so the middle tone for each group is our own
    /// choice, and people vary around it. Deep tones only come with a clear
    /// share of the group they are common in; other mixes run fair to tan.
    #[must_use]
    pub fn skin_tone(seed: u64) -> f32 {
        const OTHERS: [f32; 3] = [0.48, 0.30, 0.16];
        const DEEP: f32 = 0.85;
        let g = Self::groups(seed);
        let rest = g[0] + g[1] + g[2];
        let light: f32 = OTHERS.iter().zip(&g).map(|(t, w)| t * w / rest).sum();
        // Rises early: a third of a person's mix already shows.
        let deep = (g[3] / (rest + g[3])).powf(0.6);
        let own = Rng::new(seed ^ OWN).normal().clamp(-2.0, 2.0);
        (light + (DEEP - light) * deep + 0.06 * own).clamp(0.02, 0.95)
    }

    /// A random face: an average for `sex` and a random mix of groups, plus
    /// `variety` times the spread of real people. Same seed, same face.
    #[must_use]
    pub fn random(&self, seed: u64, sex: f32, variety: f32) -> Vec<f32> {
        let (groups, mut r) = Self::draw(seed);
        let mut c = self.average(sex, groups);
        self.vary_with(&mut c, &mut r, variety);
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
