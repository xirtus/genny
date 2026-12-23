// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # foreplay-people: realistic people in one call
//!
//! ```no_run
//! use foreplay_people::{Expression, Motion, Person, PersonRecipe};
//!
//! // A crowd of 12 different everyday adults (same seed, same crowd).
//! let crowd = Person::crowd(12, 7).unwrap();
//!
//! // Or exactly who you want.
//! let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0)).unwrap();
//! hero.set_face(&Expression::Smile.muscles());
//!
//! // Each frame: skin positions for a looping motion, then a render mesh.
//! let skin = hero.animate(Motion::Walk, 0.25).unwrap();
//! let mesh = hero.mesh(&skin); // positions, normals, uvs, indices
//! # let _ = (crowd, mesh);
//! ```
//!
//! * **Bodies** come from Meta's MHR scan space (Apache-2.0, cooked into
//!   `data/mhr_people.fpb`): 20 body and 20 face-shape components learned
//!   from real people, matched to the height and mass you ask for.
//! * **Body sliders**: [`PersonRecipe::body`] changes one [`BodyArea`] at a
//!   time (waist, hips, chest, thighs...), and [`BODY_TYPES`] holds named
//!   builds to start from, slim to heavy to very muscular.
//! * **Whole-person sliders**: estrogen and testosterone
//!   ([`PersonRecipe::set_hormones`]) and age, fitness and weight
//!   ([`PersonRecipe::set_life`]).
//! * **Layers**: [`PersonRecipe::layers`] grows one [`Muscle`], thickens one
//!   [`FatPad`] or changes one [`Bone`].
//! * **Skeleton** is Genny's anatomy ([`foreplay_anatomy`]): bones, 86
//!   muscles and a tissue cage fitted to each body, so
//!   `foreplay_render::anatomy::GennyCharacter` can add muscle and fat
//!   motion on top (`Person::anatomy`).
//! * **Faces** are driven by named facial muscles ([`FaceMuscles`], FACS
//!   action units) or ready [`Expression`]s.
//! * **Scanned faces and expressions**: [`PersonRecipe::scan_face`] gives
//!   faces from Google's GNM Head (Apache-2.0), learned from real
//!   head scans, and [`Person::set_scan_expression`] whole smiles, winks and
//!   frowns from the same scans ([`scan_face`]).
//! * **Clothes**: [`Outfit`] paints everyday clothes and hair onto the skin
//!   (vertex colours in [`PersonMesh::colors`]) so crowds read as dressed.
//! * **Motion**: [`Motion::Idle`], [`Motion::Walk`], [`Motion::Run`], or any
//!   [`foreplay_anatomy::pose::PoseSpec`].
//!
//! Space: metres, +Y up, the person faces +Z, +X is their left.

#![forbid(unsafe_code)]

pub mod astride;
pub mod basis;
mod body_build;
pub mod body_fit;
mod body_form;
mod body_frame;
pub mod body_layers;
pub mod body_shape;
pub mod body_wrap;
pub mod body_types;
mod breast;
pub mod extremities;
pub mod face;
pub mod face_fit;
pub mod face_mix;
pub mod grip;
pub mod inner_body;
pub mod inner_rig;
pub mod jiggle;
pub mod life;
mod limb_form;
pub mod living;
pub mod loose;
pub mod choices;
pub mod closet;
pub mod fitted;
pub mod wardrobe;
mod measured;
pub mod motion;
pub mod muscles;
pub mod skin_veins;
pub mod vessels;
pub mod mover;
pub mod outfit;
pub mod person;
pub mod ready;
pub mod resting;
pub mod together;
pub mod scan_cast;
pub mod scan_face;
pub mod scan_feature;

pub use body_layers::{BodyLayers, Bone, FatPad, Muscle};
pub use body_shape::{BodyArea, BodyDetail, BodyShape, BodyTape};
pub use body_types::{BODY_TYPES, BodyType, body_type};
pub use face::{Expression, FaceMuscles};
pub use foreplay_anatomy::pose::{PoseSpec, Side};
pub use foreplay_motion::own::Style;
pub use inner_body::{
    BodyScan, CREDIT as BODY_SCAN_CREDIT, Fibre, InnerBody, Part, Tissue, landmarks,
};
pub use jiggle::{Jiggle, JiggleControls, JiggleDrive, breath_field, breathe};
pub use life::{Hormones, Life};
pub use motion::Motion;
pub use living::{LivingSkin, SkinControls};
pub use loose::{LooseGarment, Piece};
pub use wardrobe::{Cut, Dressed, Worn, measure};
pub use together::Partner;
pub use vessels::{Vessel, surface_veins, vessels as limb_vessels};
pub use muscles::{Bulge, Flex, Load, MUSCLE_GROUPS, MuscleRig, MuscleState};
pub use inner_rig::{InnerRig, fit_stance};
pub use mover::{MotionLibrary, Mover};
pub use outfit::{Hair, Legs, Outfit, Region, Sleeves};
pub use person::{Person, PersonError, PersonMesh, PersonRecipe};
pub use ready::{Ready, ReadyCloth};
pub use resting::RestingFace;
pub use scan_cast::{GroupFace, SCAN_CAST, ScanPerson, scan_person};
pub use scan_face::{ScanExpression, ScanFaces, ScanGroup};
pub use scan_feature::ScanFeature;
