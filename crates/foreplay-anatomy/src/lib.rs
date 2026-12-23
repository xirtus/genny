// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `foreplay-anatomy` — asset-free procedural internal anatomy for Foreplay.
//!
//! ENGINE R&D. Given a 64-byte [`AnatomyDna`] this crate deterministically
//! synthesizes a complete, original, stylized-but-anatomically-grounded human
//! anatomy proxy: an adult T-pose skeleton, bilateral superficial muscle
//! lofts with tendon-weighted ends and internal fibre polylines, a closed
//! fascia / tissue cage with coarse tetrahedra, a skin hull with normals, UVs
//! and binding metadata, and optional crowd capsule primitives.
//!
//! Nothing is loaded from disk and no third-party mesh, texture or Houdini
//! asset/code is used: all geometry comes from the procedural tables in this
//! crate. See `README.md`, `docs/genny/03-anatomy.md` and
//! `docs/genny/agents/03-report.md` for provenance, gates and limitations.
//!
//! # Quick start
//!
//! ```no_run
//! use foreplay_anatomy::{AnatomyAsset, AnatomyDna, generate_anatomy};
//!
//! let dna = AnatomyDna::default();                     // Balanced, 1.75 m
//! let asset: AnatomyAsset = generate_anatomy(&dna).unwrap();
//! let bytes: Vec<u8> = asset.serialize();               // canonical blob
//! let copy = AnatomyAsset::from_bytes(&bytes).unwrap(); // validated re-import
//! assert_eq!(bytes, copy.serialize());                  // bit-exact round-trip
//!
//! // zero-copy typed views straight out of the aligned blob
//! let _positions = copy.rest_positions();
//! let _bones = copy.bones();
//! let _tets = copy.tetrahedra();
//!
//! // wgpu: one storage buffer can hold the whole blob.
//! // queue.write_buffer(&buffer, 0, copy.as_wgpu_bytes());
//! ```
//!
//! # Feature gates (what is and is not certified)
//!
//! * **Hard-validated** (rejected by [`AnatomyAsset::validate`]): layout,
//!   indices, finite values, positive tet volumes, positive muscle loft
//!   volumes, closed fascia cell shells (the `FASCIA_CELL_CONVEX` flag is
//!   only set when the generator's convexity test passes — default data has
//!   1/17 convex cells, so do not market it as a convex-cell set),
//!   pin/anchor equality, barycentric reconstruction error, bone-weight
//!   normalisation, DNA ranges.
//! * **Proxy-level only**: anatomy is *stylized*, not a medical or regulatory
//!   model, not a regulatory device, and not a biomechanical validation of
//!   real tissue. No claim of watertight single-manifold skin is made (skin is
//!   a union of overlapping closed loft components); skin-to-tet barycentric
//!   coordinates may extrapolate slightly (see [`soa::SkinBinding`]).
//! * **Not present in this pass**: collision/cloth, uv seam correction,
//!   material textures, facial muscles, organ viscera, contact-driven
//!   sliding, per-vertex attachment maps at a resolution finer than landmarks.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]
#![allow(dead_code)]

use core::fmt;

pub mod dna;
pub mod kinematics;
pub mod landmarks;
pub mod pose;
pub mod rigged;
pub mod skinning;
pub mod soa;
mod skeleton;
mod skin;
mod muscles;
mod fascia;
mod math;
mod validate;

pub use dna::{AnatomyDna, MorphPreset};
pub use landmarks::{LANDMARK_DEFS, LandmarkDef, LandmarkId, landmark_name};
pub use soa::{AnatomyAsset, AnatomyArrays, AnatomyHeader, ArrayRole};
/// Shared data-contract name requested by the integration brief.  `AnatomyAsset`
/// is an owning aligned blob handle (not itself `#[repr(C)]`); its fixed
/// records live in `soa` and every array in the blob is `#[repr(C)]` + Pod +
/// Zeroable, addressed by the versioned header/directory.
pub type AnatomyAssetSoA = AnatomyAsset;
pub use fascia::TISSUE_GROUP_NAMES;
pub use skin::skin_containment_fraction;

/// Version of the generator algorithm (independent of the blob ABI version).
pub const GENERATOR_VERSION: u32 = 1;

/// Feature gates that callers may query instead of trusting prose.
///
/// `TET_MESH_VALIDATED` and `FASCIA_CLOSURE_VALIDATED` are enforced by
/// [`AnatomyAsset::validate`]. `SKIN_BINDING_IS_AFFINE_EXTRAPOLATION_ALLOWED`
/// is true: skin vertices are embedded into the coarse tet mesh with affine
/// barycentric coordinates recovered from [`soa::TetInvRest`]; due to f32
/// rounding and a coarse cage that sits just inside the skin a few weights can
/// be tiny negatives. This is deterministic and conservative-safe for
/// evaluation but *not* a certificate that every skin vertex lies inside a
/// tet. There is no medical/regulatory validation (always false).
pub struct Gates;

impl Gates {
    pub const TET_MESH_VALIDATED: bool = true;
    pub const FASCIA_CLOSURE_VALIDATED: bool = true;
    pub const FIBER_PINS_VALIDATED: bool = true;
    pub const SKIN_BINDING_IS_AFFINE_EXTRAPOLATION_ALLOWED: bool = true;
    pub const REGULATORY_OR_MEDICAL_CERTIFIED: bool = false;
}

/// Errors returned while validating DNA or an anatomy blob.
#[derive(Clone, Debug, PartialEq)]
pub enum AnatomyError {
    /// A DNA floating-point field is outside its accepted range.
    DnaOutOfRange {
        field: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
    /// A DNA field is not finite, violates a reserved invariant or its enum id.
    DnaInvalid {
        field: &'static str,
        reason: &'static str,
    },
    /// Input blob is shorter than the header.
    BlobTooShort { len: usize, need: usize },
    /// The 8-byte magic does not equal [`soa::ANATOMY_MAGIC`].
    BadMagic,
    /// A version other than [`soa::ANATOMY_VERSION`] was supplied.
    UnsupportedVersion { found: u16, supported: u16 },
    /// Any structural or semantic invariant violation.
    InvalidBlob(String),
}

impl fmt::Display for AnatomyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AnatomyError::DnaOutOfRange {
                field,
                value,
                min,
                max,
            } => write!(f, "DNA field {field}={value} outside [{min}, {max}]"),
            AnatomyError::DnaInvalid { field, reason } => {
                write!(f, "DNA field {field} invalid: {reason}")
            }
            AnatomyError::BlobTooShort { len, need } => {
                write!(f, "anatomy blob too short: {len} bytes, need at least {need}")
            }
            AnatomyError::BadMagic => write!(f, "not a foreplay-anatomy blob (bad magic)"),
            AnatomyError::UnsupportedVersion { found, supported } => write!(
                f,
                "unsupported anatomy blob version {found} (supported {supported})"
            ),
            AnatomyError::InvalidBlob(message) => write!(f, "invalid anatomy blob: {message}"),
        }
    }
}

impl std::error::Error for AnatomyError {}

/// Generate the complete anatomy for `dna`.
///
/// The result is a validated, 16-byte aligned, single contiguous blob plus
/// zero-copy typed slice accessors; generation is deterministic for identical
/// DNA bytes and contains no time, thread or host-state inputs.
pub fn generate_anatomy(dna: &AnatomyDna) -> Result<AnatomyAsset, AnatomyError> {
    dna.validate()?;
    let metrics = skeleton::Metrics::new(dna);
    let skel = skeleton::build_skeleton(&metrics)?;
    let tissue = fascia::build_tissue(&metrics, &skel, dna)?;
    let skin_arrays = skin::build_skin(&metrics, &skel, &tissue)?;
    let muscle_arrays = muscles::build_muscles(&metrics, &skel, dna)?;

    let arrays = AnatomyArrays {
        rest_positions: skin_arrays.rest_positions,
        rest_normals: skin_arrays.rest_normals,
        rest_uv: skin_arrays.rest_uv,
        skin_triangles: skin_arrays.skin_triangles,
        skin_bindings: skin_arrays.skin_bindings,
        bones: skel.bones,
        bone_rest_matrices: skel.bone_rest_matrices,
        bone_inverse_bind: skel.bone_inverse_bind,
        bone_names: skel.bone_names,
        muscle_pair_names: muscle_arrays.muscle_pair_names,
        muscle_groups: muscle_arrays.muscle_groups,
        muscle_vertices: muscle_arrays.muscle_vertices,
        muscle_triangles: muscle_arrays.muscle_triangles,
        muscle_fibers: muscle_arrays.muscle_fibers,
        fiber_points: muscle_arrays.fiber_points,
        fiber_directions: muscle_arrays.fiber_directions,
        tet_positions: tissue.tet_positions,
        tetrahedra: tissue.tetrahedra,
        tet_inv_rest: tissue.tet_inv_rest,
        tet_groups: tissue.tet_groups,
        tissue_group_names: tissue.tissue_group_names,
        landmarks: skel.landmarks,
        attachments: muscle_arrays.attachments,
        pins: muscle_arrays.pins,
        fascia_vertices: tissue.fascia_vertices,
        fascia_triangles: tissue.fascia_triangles,
        fascia_cells: tissue.fascia_cells,
        fascia_regions: tissue.fascia_regions,
        capsules: tissue.capsules,
        dna: vec![*dna],
    };

    AnatomyAsset::from_arrays(arrays)
}
