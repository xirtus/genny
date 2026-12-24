// SPDX-License-Identifier: GPL-3.0-only

//! # `genny-pelvis`
//!
//! External **`GPL-3.0-only`** regional pelvic plugin crate for Genny.
//!
//! This crate keeps pelvic physiology, anatomical landmark anchoring, surface
//! provider interfaces, and skin/soft-tissue adapters strictly outside the
//! permissive `MPL-2.0` `foreplay-*` crates (`foreplay-people`,
//! `foreplay-anatomy`, `foreplay-skin`) and ships **zero genital geometry**
//! by default ([`EmptySurfaceProvider`]).
//!
//! ## Modules
//!
//! * [`physiology`] — [`PelvisStimulus`], [`PelvisPhysiologyConfig`], and
//!   [`PelvisPhysiologyPlugin`] implementing
//!   [`foreplay_physiology::plugin::RegionalPlugin`].
//! * [`anchors`] — [`PelvicAnchorFrame`] resolving exact pelvic bone transforms
//!   and landmark coordinates directly from [`foreplay_anatomy::AnatomyAsset`].
//! * [`bus`] — Optional [`PelvicAnatomyBusConsumer`] binding strictly to
//!   [`foreplay_motion::RigClass::BipedAnatomy`] (`/rig/biped/anatomy`) with
//!   zero cross-talk against `BipedCore` or non-anatomy rig buses.
//! * [`surface`] — Pure-data [`PelvicParameters`], [`PelvicSurfaceOutput`],
//!   [`PelvicSurfaceProvider`] trait, and the default zero-geometry
//!   [`EmptySurfaceProvider`].
//! * [`procedural`] — Opt-in C1/C2 continuous
//!   [`ProceduralPelvicSurfaceProvider`] anchored strictly to
//!   [`PelvicAnchorFrame`] and modulated by [`PelvicTissueDrive`] and optional
//!   `/rig/biped/anatomy` bus predictions (not used by default).
//! * [`adapters`] — Pure-math adapters converting [`PelvicTissueDrive`] into
//!   `foreplay-skin` shader deltas and `foreplay-people::Jiggle` /
//!   `genny-tissue::GennyCharacter` mechanical multipliers.

#![forbid(unsafe_code)]

pub mod adapters;
pub mod anchors;
pub mod bus;
pub mod physiology;
pub mod procedural;
pub mod surface;

#[cfg(feature = "people")]
pub use adapters::apply_to_jiggle_controls;
pub use adapters::{
    SkinSurfaceAdapter, TissueMechanicsAdapter, skin_surface_tuple, tissue_mechanics_tuple,
    to_skin_surface, to_tissue_mechanics,
};
pub use anchors::{
    Bilateral, BoneAnchor, LandmarkAnchor, PELVIC_BONE_NAMES, PELVIC_LANDMARK_IDS,
    PelvicAnchorError, PelvicAnchorFrame,
};
pub use bus::{
    ANATOMY_BUS_NAMESPACE, AnatomyBusPrediction, PelvicAnatomyBusConsumer, check_anatomy_bus,
};
pub use foreplay_physiology::plugin::{
    OrganCoupling, PelvicTissueDrive, PhysiologySnapshot, RegionalPlugin,
};
pub use physiology::{
    MAX_PELVIS_POOLED_BLOOD_L, PelvisPhysiologyConfig, PelvisPhysiologyPlugin, PelvisStimulus,
};
pub use procedural::{
    PROCEDURAL_GRID_NX, PROCEDURAL_GRID_NY, ProceduralPelvicSurfaceProvider,
};
pub use surface::{
    EmptySurfaceProvider, PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput,
    PelvicSurfaceProvider,
};
