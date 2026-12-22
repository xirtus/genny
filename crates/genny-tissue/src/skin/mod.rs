// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! # High-resolution skin transfer (`anatomy::skin`)
//!
//! Coarse muscle / fascia deformation → Delta Mush detail transfer →
//! Lagrangian-on-Lagrangian tangential skin sliding → strain-driven wrinkle
//! and pore shading.  The math, pass order, layouts, gates and limitations
//! live in `docs/genny/04-skin.md`; this module is the code side.
//!
//! ## Module map
//!
//! | file | contents |
//! |---|---|
//! | [`types`] | `#[repr(C)] Pod + Zeroable` GPU records + constants (all 16-byte lanes) |
//! | [`precompute`] | asset-time CSR Laplacian, Delta Mush rest data, DDM `Omega` operator, strain-rest metric |
//! | [`reference`] | CPU mirrors of the compute passes (test oracle, tiny readback, tools) |
//! | [`sss`] | parameter contract for the **existing** screen-space SSS solver (no new solver) |
//! | `skin_transfer.wgsl` | `cs_skin_lap_smooth`, `cs_skin_dm_apply`, `cs_skin_ddm_eval` |
//! | `skin_slide.wgsl` | `cs_skin_slide`, `cs_skin_slide_reset` |
//! | `skin_surface.wgsl` | `cs_skin_strain` |
//! | `skin_surface_detail.wgsl` | `fs_skin_surface_detail` (3 normal-map layers + pore parallax) |
//!
//! ## PASS ORDER (per frame)
//!
//! ```text
//!  coarse stage (owned elsewhere):  LBS / KAN-fascia / tet solve
//!        │  skin_raw[]   (vec4 xyz + w, vertex order == bind order)
//!        ▼
//!  1. cs_skin_lap_smooth  × K   (ping-pong `smooth_a` ↔ `smooth_b`, λ=0.5, K≈10)
//!        │  skin_smooth_final[]
//!        ▼
//!  2. cs_skin_dm_apply          raw + smooth_final + SkinDmVertex
//!        │  skin_dm_pos[], skin_rotations[] (quat xyzw)
//!        │  — OR the direct path: cs_skin_ddm_eval (joint mats + DdmOmega) —
//!        ▼
//!  3. cs_skin_slide             skin_dm_pos / substrate / landmarks
//!        │  skin_final_pos[], slide_state_out[]  (swap state_in/out)
//!        ▼
//!  4. cs_skin_strain            skin_final_pos + skin_rotations + rest metric
//!        │  SkinStrainTensor[] (per vertex: F_tangent, principal, blend, restline)
//!        ▼
//!  5. fs_skin_surface_detail    interpolated strain + 3 wrinkle normal maps +
//!                               pore height/normal maps → detail TBN normal
//! ```
//!
//! Steps 1–2 are skippable if the coarse stage already produces the deformed
//! skin; step 3 is skippable; step 4 depends on a rotation quaternion buffer
//! from step 2 (or a pipeline that writes equivalent rotations).  Step 5 is a
//! drop-in fragment helper to call from the existing unified material shader —
//! it is NOT a complete material shader.
//!
//! ## Bind / contract expectations
//!
//! The canonical `AnatomyAssetSoA` blob (header + offsets, owned by the
//! anatomy asset builder) should expose, per skin mesh:
//!
//! * `skin_rest_positions` — `N × vec3` bind positions (metres, object space),
//! * `skin_triangles` — `T × [u32;3]` indices,
//! * `skin_rest_normals` / `skin_rest_tangents` / `skin_uvs` — for the render
//!   vertex stage (the compute passes only need positions + CSR + precomputed
//!   [`types::SkinDmVertex`] / [`types::SkinStrainRest`]),
//! * skin-vertex → muscle/fascia/bone bindings (owned by the anatomy asset;
//!   the slide pass consumes the *evaluated* per-skin-vertex
//!   `substrate_pos` / `substrate_normal` arrays).
//!
//! The module is **not** wired into `anatomy/mod.rs` or `lib.rs` in this pass;
//! the lead owns integration.  Add `pub mod skin;` under the anatomy module
//! and the four `include_str!` constants below become available.
//!
//! ## Buffer snapshots: what this module owns
//!
//! * **Precomputed (static)** — [`types::SkinDmVertex`] (64 B/vertex),
//!   CSR Laplacian (u32 offsets, u32 neighbours, f32 weights), optional
//!   [`types::DdmOmega`] (48 B per vertex × joint), [`types::SkinStrainRest`]
//!   (32 B/vertex), [`types::SkinSlideVertex`] (32 B/vertex),
//!   per-vertex landmarks (32 B each, rigid rest→pose transforms supplied by
//!   the caller each frame).
//! * **Per-frame inputs** — `skin_raw` (vec4), per-skin-vertex
//!   `substrate_pos` / `substrate_normal` (vec4), live landmark capsules,
//!   joint matrices, `slide_state_in`.
//! * **Per-frame outputs** — `skin_dm_pos` (vec4), `skin_rotations` (quat),
//!   `skin_final_pos` (vec4), `slide_state_out` (vec4), `SkinStrainTensor`
//!   (64 B/vertex), and the fragment detail normal.
//! * **Not handled here** — LBS weight evaluation, muscle/fascia/tet
//!   solvers, rigid landmark transform updates, UV seam/duplicate-vertex
//!   welding, self-collision, volume preservation, and any medical or
//!   anatomical accuracy claim.

pub mod precompute;
pub mod reference;
pub mod sss;
pub mod types;

pub use precompute::{
    DdmPrecomputeParams, DeltaMushPrecomputeParams, DeltaMushPrecomputed, LaplacianCsr,
    LaplacianWeights, SkinPrecomputeError, build_rest_laplacian, precompute_delta_mush,
    precompute_direct_delta_mush, precompute_strain_rest, rest_slide_offset, smooth_positions,
    smooth_positions_once,
};
pub use reference::{
    Mat3, Mat4, apply_delta_mush_reference, compute_strain_tensor_reference, delta_mush_reference,
    evaluate_direct_delta_mush_reference, polar_rotation_from_covariance,
    project_landmarks_reference, slide_reset_reference, slide_step_reference,
};
pub use sss::{SkinSssSpec, SKIN_SSS_SIGMA_RGB_MM, SKIN_SSS_MAX_RADIUS_MM};
pub use types::{
    DdmOmega, DdmParams, SKIN_DM_FLAG_USE_MASK, SKIN_SLIDE_FLAG_PROJECT_LANDMARKS,
    SKIN_SLIDE_FLAG_SMOOTH_SLIP, SKIN_SLIDE_MAX_PROJECTION_ITERATIONS, SKIN_WORKGROUP_SIZE,
    SkinBindVertex, SkinDetailLayer, SkinDetailUniforms, SkinDmParams, SkinDmVertex, SkinLandmark,
    SkinSlideBinding, SkinSlideParams, SkinSlideVertex, SkinStrainParams, SkinStrainRest,
    SkinStrainTensor, Vec2t, Vec3m,
};

/// WGSL module: iterative Laplacian smoothing, Delta Mush apply, Direct Delta
/// Mush operator evaluation.  (group 0 = iterative path, group 1 = direct path)
pub const SKIN_TRANSFER_WGSL: &str = include_str!("skin_transfer.wgsl");
/// WGSL module: Lagrangian-on-Lagrangian skin slide / landmark projection.
pub const SKIN_SLIDE_WGSL: &str = include_str!("skin_slide.wgsl");
/// WGSL module: per-vertex stretch / compression tensor (`cs_skin_strain`).
pub const SKIN_SURFACE_WGSL: &str = include_str!("skin_surface.wgsl");
/// WGSL module: fragment-level wrinkle normal-map blend + pore parallax
/// (`fs_skin_surface_detail`).
pub const SKIN_SURFACE_DETAIL_WGSL: &str = include_str!("skin_surface_detail.wgsl");

/// All four shader sources, in pass order, for a validation/test sweep.
pub const SKIN_WGSL_MODULES: [(&str, &str); 4] = [
    ("skin_transfer.wgsl", SKIN_TRANSFER_WGSL),
    ("skin_slide.wgsl", SKIN_SLIDE_WGSL),
    ("skin_surface.wgsl", SKIN_SURFACE_WGSL),
    ("skin_surface_detail.wgsl", SKIN_SURFACE_DETAIL_WGSL),
];

/// Per-frame dispatch plan (entry point, workgroup count for `N` vertices).
/// Every compute entry point uses `@workgroup_size(64)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinDispatchStep {
    /// `cs_skin_lap_smooth` — one dispatch per smoothing iteration.
    LapSmooth,
    /// `cs_skin_dm_apply`.
    DeltaMushApply,
    /// `cs_skin_ddm_eval` (alternative to smoothing + apply).
    DirectDeltaMush,
    /// `cs_skin_slide`.
    SkinSlide,
    /// `cs_skin_strain`.
    SkinStrain,
}

impl SkinDispatchStep {
    /// WGSL entry point name.
    pub fn entry_point(self) -> &'static str {
        match self {
            SkinDispatchStep::LapSmooth => "cs_skin_lap_smooth",
            SkinDispatchStep::DeltaMushApply => "cs_skin_dm_apply",
            SkinDispatchStep::DirectDeltaMush => "cs_skin_ddm_eval",
            SkinDispatchStep::SkinSlide => "cs_skin_slide",
            SkinDispatchStep::SkinStrain => "cs_skin_strain",
        }
    }

    /// Number of workgroups for `vertex_count` vertices.
    pub fn workgroups(self, vertex_count: u32) -> u32 {
        vertex_count.div_ceil(SKIN_WORKGROUP_SIZE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn gpu_record_sizes_match_wgsl_lanes() {
        assert_eq!(size_of::<SkinBindVertex>(), 48);
        assert_eq!(size_of::<SkinDmVertex>(), 64);
        assert_eq!(size_of::<SkinDmParams>(), 32);
        assert_eq!(size_of::<DdmOmega>(), 48);
        assert_eq!(size_of::<DdmParams>(), 16);
        assert_eq!(size_of::<SkinSlideVertex>(), 32);
        assert_eq!(size_of::<SkinSlideParams>(), 32);
        assert_eq!(size_of::<SkinLandmark>(), 32);
        assert_eq!(size_of::<SkinStrainRest>(), 32);
        assert_eq!(size_of::<SkinStrainTensor>(), 64);
        assert_eq!(size_of::<SkinStrainParams>(), 32);
        assert_eq!(size_of::<SkinDetailUniforms>(), 64);
        assert_eq!(std::mem::align_of::<SkinDmVertex>(), 4);
    }

    #[test]
    fn shader_sources_are_present_and_non_empty() {
        for (name, src) in SKIN_WGSL_MODULES {
            assert!(src.len() > 500, "{name} unexpectedly small");
            assert!(src.contains("@compute") || src.contains("@fragment"), "{name}");
        }
    }

    #[test]
    fn dispatch_step_names_are_unique() {
        let names = [
            SkinDispatchStep::LapSmooth.entry_point(),
            SkinDispatchStep::DeltaMushApply.entry_point(),
            SkinDispatchStep::DirectDeltaMush.entry_point(),
            SkinDispatchStep::SkinSlide.entry_point(),
            SkinDispatchStep::SkinStrain.entry_point(),
        ];
        for (i, a) in names.iter().enumerate() {
            for b in &names[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(SkinDispatchStep::SkinSlide.workgroups(64), 1);
        assert_eq!(SkinDispatchStep::SkinSlide.workgroups(65), 2);
    }
}
