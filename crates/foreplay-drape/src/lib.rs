// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clothes cut from flat patterns, sewn together and worn.
//!
//! 1. [`Panel`]: the outline of a flat piece of cloth, in metres. Every part of
//!    the outline is a seam or an open edge (neck, hem, cuff).
//! 2. [`sew`]: a front and a back become one garment, puffed up round the body.
//! 3. [`Cloth`]: warp, weft, bias and bending of a real [`Fabric`], pulled down
//!    by its weight, resting and rubbing on a moving [`Body`] and on itself.
//!
//! **Folds never pass through each other.** Before every small step each point
//! learns how far it is from every other part of the cloth, and may then move
//! less than half of that. Two parts that each move less than half the gap
//! between them cannot meet, however hard they are pushed. The idea is that of
//! Offset Geometric Contact (Chen, Hsu, Liu, Macklin, Yang, Yuksel 2025) and of
//! penetration-free projective dynamics (Lan et al. 2022); the code is our own.
//! All clothes in one [`Cloth`] keep out of each other the same way, so a shirt
//! can hang over trousers.
//!
//! [`Cloth::crumple`] gives cloth the creases of washing and wear.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

pub mod near;
mod design;
mod pattern;
mod solver;
pub mod shoe;
mod tailor;
pub mod trim;

pub use design::{Arms, Design, Elastic, Line, Lower, Top};
pub use pattern::{Panel, Sewn, sew, sew_all};
pub use solver::{Body, Cloth, Fabric};
pub use tailor::{Measures, Style, shirt, trousers, dress};
