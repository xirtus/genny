// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Named people with scanned faces ([`SCAN_CAST`]). They are invented: each
//! face is an average of many scans plus random numbers, nobody's likeness.
//! An entry never changes once it is in the list, so games can rely on it.

use crate::body_fit::BodyPreset;
use crate::body_shape::BodyShape;
use crate::face_fit::Likeness;
use crate::person::{Person, PersonError, PersonRecipe};
use crate::scan_face::{ScanFaces, ScanGroup};
use crate::scan_feature::ScanFeature::{self, *};

/// Someone from [`SCAN_CAST`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanPerson {
    pub name: &'static str,
    /// One line on how they look.
    pub look: &'static str,
    /// Picks the body and everything else [`PersonRecipe::random`] does.
    pub seed: u64,
    /// 0 = very fair .. 1 = very deep.
    pub skin_tone: f32,
    /// A face made for a group. `None` is the seed's own mix of groups.
    pub face: Option<GroupFace>,
    /// What makes their face their own.
    pub shape: Shape,
    /// Years. Drives the skin (lines, spots) in Persona's renderers.
    pub age: f32,
}

/// A face that leans clearly toward one group of the scans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupFace {
    pub group: ScanGroup,
    /// 1 is the group's average, which is soft because it is an average;
    /// more brings out what sets the group apart (see [`ScanFaces::leaning`]).
    pub strength: f32,
    /// Which person of the group.
    pub seed: u64,
    /// How far they are from the average (1 = as real people are).
    pub variety: f32,
    /// Body mass index the face is made for.
    pub bmi: f32,
}

/// Changes to a face, see [`ScanFaces::shape`].
type Shape = &'static [(ScanFeature, f32)];

/// The named scanned people.
pub const SCAN_CAST: &[ScanPerson] = &[
    ScanPerson {
        name: "Paloma",
        look: "pale, with a round face and heavy lids",
        seed: 1,
        skin_tone: 0.012,
        face: None,
        shape: &[],
        age: 28.0,
    },
    ScanPerson {
        name: "Freya",
        look: "fair, heart-shaped face, pointed chin, short nose",
        seed: 2,
        skin_tone: 0.30,
        face: None,
        shape: &[
            (JawWidth, -3.4),
            (FaceWidth, -1.6),
            (ChinWidth, -3.4),
            (EyeHeight, 3.8),
            (EyeWidth, 3.4),
            (NoseWidth, -2.6),
            (NoseLength, -1.6),
            (NoseTip, -0.6),
            (MouthWidth, -0.8),
            (BrowRidge, -2.0),
        ],
        age: 21.0,
    },
    ScanPerson {
        name: "Marisol",
        look: "tan, long oval face, straight nose, full lips",
        seed: 3,
        skin_tone: 0.45,
        face: None,
        shape: &[
            (JawWidth, -2.8),
            (FaceWidth, -2.2),
            (ChinWidth, -1.6),
            (FaceLength, 0.6),
            (EyeHeight, 1.8),
            (EyeWidth, 3.4),
            (NoseWidth, -1.6),
            (NoseBridge, 1.0),
            (LipFullness, 1.2),
            (BrowRidge, -1.4),
        ],
        age: 34.0,
    },
    ScanPerson {
        name: "Imani",
        look: "deep brown skin, high cheekbones, full lips",
        seed: 5,
        skin_tone: 0.67,
        face: None,
        shape: &[
            (JawWidth, -3.2),
            (ChinWidth, -2.6),
            (FaceWidth, -0.6),
            (EyeHeight, 2.2),
            (EyeWidth, 3.2),
            (EyeTilt, 1.4),
            (EyeSpacing, 0.6),
            (LipFullness, 1.8),
            (BrowRidge, -1.8),
        ],
        age: 27.0,
    },
    asian(
        "Mina",
        "East Asian woman, slim oval face, small mouth",
        37,
        0.18,
        6,
        23.0,
        &[
            (JawWidth, -3.6),
            (FaceWidth, -2.0),
            (ChinWidth, -3.0),
            (EyeHeight, 2.0),
            (EyeWidth, 3.2),
            (EyeTilt, 1.4),
            (NoseWidth, -2.2),
            (MouthWidth, -1.4),
            (LipFullness, 0.8),
            (BrowRidge, -1.5),
        ],
    ),
    asian(
        "Yuna",
        "East Asian woman, short round face, fine high brows",
        32,
        0.27,
        4,
        45.0,
        &[
            (JawWidth, -0.6),
            (FaceWidth, 1.0),
            (ChinWidth, -1.0),
            (FaceLength, -2.0),
            (EyeHeight, 0.6),
            (EyeWidth, 2.0),
            (EyeSpacing, 0.8),
            (NoseWidth, 1.2),
            (NoseBridge, -1.2),
            (LipFullness, -0.8),
            (BrowRidge, -1.4),
        ],
    ),
    asian(
        "Kenji",
        "East Asian man, long lean face, strong nose",
        20,
        0.30,
        5,
        42.0,
        &[
            (JawWidth, -2.2),
            (FaceWidth, -2.0),
            (FaceLength, 2.4),
            (EyeWidth, 1.4),
            (EyeHeight, 0.4),
            (NoseLength, 1.6),
            (NoseBridge, 2.0),
            (NoseTip, 1.2),
            (LipFullness, -1.0),
            (ChinForward, 1.0),
        ],
    ),
    asian(
        "Ren",
        "East Asian man, young, broad cheekbones, soft chin",
        27,
        0.20,
        8,
        22.0,
        &[
            (JawWidth, -1.6),
            (FaceWidth, 0.8),
            (FaceLength, -1.4),
            (ChinWidth, -2.4),
            (EyeHeight, 2.0),
            (EyeWidth, 3.0),
            (NoseWidth, 0.8),
            (NoseLength, -0.8),
            (LipFullness, 2.0),
            (BrowRidge, -1.6),
        ],
    ),
];

const fn asian(
    name: &'static str,
    look: &'static str,
    seed: u64,
    skin_tone: f32,
    face: u64,
    age: f32,
    shape: Shape,
) -> ScanPerson {
    ScanPerson {
        name,
        look,
        seed,
        skin_tone,
        face: Some(GroupFace {
            group: ScanGroup::Asian,
            strength: 1.8,
            seed: face,
            variety: 0.45,
            bmi: 21.5,
        }),
        shape,
        age,
    }
}
/// Finds someone in [`SCAN_CAST`] by name, in any letter case.
#[must_use]
pub fn scan_person(name: &str) -> Option<&'static ScanPerson> {
    SCAN_CAST.iter().find(|p| p.name.eq_ignore_ascii_case(name))
}

impl ScanPerson {
    /// Their recipe. It does not hold their face's own changes, so build them with [`ScanPerson::person`].
    #[must_use]
    pub fn recipe(&self) -> PersonRecipe {
        PersonRecipe {
            skin_tone: self.skin_tone,
            ..PersonRecipe::random_scanned(self.seed)
        }
    }

    /// Their face, as numbers for [`ScanFaces`] (to mix it with others, see [`crate::face_mix`]).
    #[must_use]
    pub fn face_numbers(&self) -> Vec<f32> {
        let recipe = self.recipe();
        let faces = ScanFaces::builtin();
        let mut face;
        if let Some(f) = self.face {
            face = faces.leaning(recipe.sex, f.group, f.strength);
            faces.vary(&mut face, f.seed, f.variety);
            faces.set_weight(&mut face, f.bmi);
        } else {
            face = faces.random(recipe.seed, recipe.sex, recipe.face_variety);
            if let Some(kg) = recipe.mass_kg {
                faces.set_weight(&mut face, kg / recipe.height_m.powi(2));
            }
        }
        faces.shape(&mut face, self.shape);
        face
    }

    /// The same person as numbers only, to mix with others ([`crate::face_mix::mix_people`]).
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn likeness(&self) -> Result<Likeness, PersonError> {
        let (p, r) = (self.person()?, self.recipe());
        // what the survey's measurements add to a body of their mass
        let real = r.mass_kg.map_or(BodyShape::SCAN, |kg| BodyShape::SCAN.plus(&crate::measured::correction(r.sex, r.height_m, kg), r.measured.min(1.0)));
        Ok(Likeness {
            body: BodyPreset {
                name: self.name.into(),
                sex: r.sex,
                height_m: r.height_m,
                mass_kg: p.mass_kg,
                body_fat: r.body_fat,
                scan: Some(p.body_coefficients),
                shape: real,
                head_size: r.head_size,
                sculpt: r.sculpt,
                measured: r.measured,
                wrap: None,
            },
            face: self.face_numbers(),
            skin_tone: Some(self.skin_tone),
        })
    }

    /// Builds them.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn person(&self) -> Result<Person, PersonError> {
        Person::with_scan_face(&self.recipe(), &self.face_numbers())
    }
}
