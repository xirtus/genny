// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Named people with scanned faces ([`SCAN_CAST`]). They are invented: each
//! face is an average of many scans plus random numbers, nobody's likeness.
//! An entry never changes once it is in the list, so games can rely on it.

use crate::person::{Person, PersonError, PersonRecipe};
use crate::scan_face::{ScanFaces, ScanGroup};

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

/// The named scanned people.
pub const SCAN_CAST: &[ScanPerson] = &[
    ScanPerson {
        name: "Paloma",
        look: "pale, with a round face and heavy lids",
        seed: 1,
        skin_tone: 0.012,
        face: None,
    },
    ScanPerson {
        name: "Freya",
        look: "fair, with a broad soft face",
        seed: 2,
        skin_tone: 0.30,
        face: None,
    },
    ScanPerson {
        name: "Marisol",
        look: "tan, with a long oval face",
        seed: 3,
        skin_tone: 0.45,
        face: None,
    },
    ScanPerson {
        name: "Imani",
        look: "deep brown skin and full lips",
        seed: 5,
        skin_tone: 0.67,
        face: None,
    },
    asian("Mina", "East Asian woman, oval face, black hair", 37, 0.22, 6),
    asian("Yuna", "East Asian woman, round soft face", 32, 0.22, 4),
    asian("Kenji", "East Asian man, long face, stubble", 20, 0.28, 5),
    asian("Ren", "East Asian man, broad cheekbones", 27, 0.22, 8),
];

const fn asian(
    name: &'static str,
    look: &'static str,
    seed: u64,
    skin_tone: f32,
    face: u64,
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
    }
}

/// Finds someone in [`SCAN_CAST`] by name, in any letter case.
#[must_use]
pub fn scan_person(name: &str) -> Option<&'static ScanPerson> {
    SCAN_CAST.iter().find(|p| p.name.eq_ignore_ascii_case(name))
}

impl ScanPerson {
    /// Their recipe. For someone with a [`GroupFace`] it does not hold the
    /// face, so build them with [`ScanPerson::person`].
    #[must_use]
    pub fn recipe(&self) -> PersonRecipe {
        PersonRecipe {
            skin_tone: self.skin_tone,
            ..PersonRecipe::random_scanned(self.seed)
        }
    }

    /// Builds them.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn person(&self) -> Result<Person, PersonError> {
        let recipe = self.recipe();
        let Some(f) = self.face else {
            return Person::new(&recipe);
        };
        let faces = ScanFaces::builtin();
        let mut face = faces.leaning(recipe.sex, f.group, f.strength);
        faces.vary(&mut face, f.seed, f.variety);
        faces.set_weight(&mut face, f.bmi);
        Person::with_scan_face(&recipe, &face)
    }
}
