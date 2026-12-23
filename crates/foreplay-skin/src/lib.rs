// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # foreplay-skin: living skin for any character mesh
//!
//! * [`Vitals`] is a body that reacts: run and it pants, flushes, sweats and
//!   shows its veins, then recovers; cool it and it pales, gets goosebumps and
//!   shivers.
//! * [`SkinSlide`] lets skin glide over the posed body instead of being glued
//!   to it, and [`strain`] measures where it is stretched or squeezed.
//! * [`Wrinkles`] turns squeezed skin into folds that keep their place.
//! * [`look`] has the close-up relief: sweat beads, goosebumps, veins.
//!
//! Nothing here knows a body format. `foreplay_people::LivingSkin` wires it to
//! the game people.
//!
//! ```
//! use foreplay_skin::{Drive, Physique, SkinRegion, Surroundings, Vitals};
//!
//! let mut body = Vitals::new(Physique::default());
//! let day = Surroundings::at(26.0);
//! body.advance(15.0 * 60.0, &Drive::run(3.0), &day); // a quarter hour's run
//! assert!(body.heart_bpm > 130.0);
//! assert!(body.skin.water[SkinRegion::Forehead] > 20.0); // dripping
//! body.advance(20.0 * 60.0, &Drive::REST, &day);
//! assert!(body.heart_bpm < 100.0);
//! ```

#![forbid(unsafe_code)]

pub mod look;
pub mod region;
pub mod slide;
pub mod vitals;
pub mod wrinkle;

pub use look::{Beads, Vein, VeinHere, VeinMap};
pub use region::{PerRegion, REGIONS, RegionTraits, SkinRegion};
pub use slide::{SkinMesh, SkinSlide, SlideTuning, Strain, strain};
pub use vitals::{BodyMotion, Drive, Physique, SkinState, Surroundings, Vitals};
pub use wrinkle::{Fold, Wrinkles};
