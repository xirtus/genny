// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Graceful character locomotion that learns its moves from example motion.
//!
//! Stage 1 of the learned-animation plan (`docs/LEARNED_ANIMATION.md`):
//!
//! * [`bvh`]: read BVH motion (any skeleton) into [`skeleton::Skeleton`] +
//!   [`skeleton::Clip`].
//! * [`database`]: every frame of every clip becomes a feature row (feet,
//!   hips speed, where the body goes in the next second), normalised so each
//!   group counts as much as its weight says.
//! * [`control`]: the game's wish (stick, AI) becomes a predicted path with
//!   critically damped springs, the same way the database rows describe the
//!   future.
//! * [`runtime::Matcher`]: every 0.1 s it picks the frame whose future best
//!   fits the wish and whose feet best fit the current pose, then plays on
//!   from there; jumps are hidden by [`inertia::Inertializer`] (offsets that
//!   decay, no cross-fade), and [`ik`] pins planted feet so nothing skates.
//! * [`runtime::LoopBaseline`]: the "before": a looping walk / idle clip
//!   moved and turned by the game, cross-faded, like how our people move today.
//! * [`metrics`]: foot skate, pops and turn behaviour as numbers.
//!
//! Units: metres, seconds, Y up, characters face +Z in their own frame.

pub mod body;
pub mod bvh;
pub mod control;
pub mod database;
pub mod grow;
pub mod ik;
pub mod inertia;
pub mod metrics;
pub mod own;
pub mod runtime;
pub mod skeleton;

pub use bevy_math::{Quat, Vec3};

#[cfg(test)]
mod tests;
