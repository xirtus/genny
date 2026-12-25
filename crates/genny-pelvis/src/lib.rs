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
//! * [`subd`] — Pure-Rust Catmull-Clark [`ControlCage`] subdivision,
//!   [`RegionWeights`], and Wavefront `.obj` import/export.
//! * [`cage_provider`] — Opt-in [`SubdCageSurfaceProvider`] deforming a
//!   sculpted control cage from parameters, physiology, and optional
//!   `/rig/biped/anatomy` bus predictions prior to subdivision.
//! * [`skin_frame`] — Reusable sacrum-isolated Horn quaternion `SO(3)`
//!   [`PelvicSkinBinder`] eliminating cross-bone seam jumps.
//! * [`inverse_fit`] — Pure-Rust exact linear Catmull-Clark operator,
//!   Laplacian-preconditioned Nicolet inverse fitter, and multiresolution LSPIA.
//! * [`shape_space`] — Low-dimensional PCA/SVD morphable pelvic cage space and
//!   opt-in [`PelvisMorphableProvider`].
//! * [`body_inverse`] — Optional `#[cfg(feature = "people")]` two-stage
//!   whole-body inverse fitter with `40x` crotch stiffness.
//! * [`body_compose`] — Optional `#[cfg(feature = "people")]` animated body +
//!   pelvis composer using sacrum-isolated Horn `SO(3)` [`PelvicSkinBinder`].
//! * [`live_conformer`] — Live interactive transparent-overlay conformer for
//!   both curved-host pelvis and 19-slider whole-body fitting.
//! * [`qa`] — Automated 3D topology, anti-fin/anti-cliff, self-intersection,
//!   and 6-angle clay-render QA suite.
//! * [`adapters`] — Pure-math adapters converting [`PelvicTissueDrive`] into
//!   `foreplay-skin` shader deltas and `foreplay-people::Jiggle` /
//!   `genny-tissue::GennyCharacter` mechanical multipliers.

#![forbid(unsafe_code)]

pub mod adapters;
pub mod anchors;
#[cfg(feature = "people")]
pub mod body_compose;
#[cfg(feature = "people")]
pub mod body_inverse;
pub mod bus;
pub mod cage_provider;
pub mod inverse_fit;
pub mod live_conformer;
pub mod physiology;
pub mod procedural;
pub mod qa;
pub mod shape_space;
pub mod skin_frame;
pub mod subd;
pub mod surface;

#[cfg(feature = "people")]
pub use adapters::apply_to_jiggle_controls;
#[cfg(feature = "people")]
pub use body_compose::{ComposedBodyMesh, PelvicBodyComposer, PelvicPoseMetrics};
#[cfg(feature = "people")]
pub use body_inverse::{
    CROTCH_STIFFNESS, WholeBodyFitConfig, WholeBodyFitReport, WholeBodyFitResult,
    fit_whole_body_inverse,
};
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
pub use cage_provider::SubdCageSurfaceProvider;
pub use foreplay_physiology::plugin::{
    OrganCoupling, PelvicTissueDrive, PhysiologySnapshot, RegionalPlugin,
};
pub use inverse_fit::{
    FitErrorMetrics, InverseFitConfig, InverseFitResult, LaplacianPreconditioner, OrientedPoint,
    SubdivisionOperator, UniformSpatialHash, build_folded_overhang_cage, build_regular_grid_cage,
    evaluate_fit_metrics, fit_multires_lspia, fit_nicolet, load_oriented_csv, refine_cage_linear,
};
#[cfg(feature = "people")]
pub use live_conformer::{BodySolverMode, WholeBodyLiveConformer};
pub use live_conformer::{
    ComparatorFrame, ConformerStats, HostSaddleSurface, OverlayMode, PelvicSliderLocks,
    PelvisLiveConformer, PelvisSolverMode, SimpleObjMesh, render_comparator_quad,
};
pub use physiology::{
    MAX_PELVIS_POOLED_BLOOD_L, PelvisPhysiologyConfig, PelvisPhysiologyPlugin, PelvisStimulus,
};
pub use procedural::{
    PROCEDURAL_GRID_NX, PROCEDURAL_GRID_NY, ProceduralPelvicSurfaceProvider,
};
pub use qa::{
    GeometryQaReport, MultiAngleQaReport, QaThresholds, QaVerdict, RenderedView, ViewQaMetrics,
    evaluate_full_qa, evaluate_geometry_qa, render_multi_angle_qa,
};
pub use shape_space::{PelvisMorphableProvider, PelvisPreset, PelvisShapeSpace};
pub use skin_frame::{PelvicSkinBinder, horn_so3_cloud, horn_so3_from_cov, horn_so3_ring};
pub use subd::{CageParseError, ControlCage, RegionWeights, SubdividedMesh};
pub use surface::{
    EmptySurfaceProvider, PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput,
    PelvicSurfaceProvider,
};
