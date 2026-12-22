// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! **Foreplay anatomy compute core** — GPU anatomy solver (ENGINE R&D).
//!
//! Data-oriented `wgpu 30` / WGSL compute for character soft-tissue proxies:
//!
//! * **Hero** — Vertex Block Descent (VBD; Chen et al., SIGGRAPH 2024) on a
//!   tetrahedral mesh with **stable Neo-Hookean** elasticity (Smith, de
//!   Goes & Kim, 2018) and **anisotropic Hill-type fiber activation**
//!   (Zajac 1989 / Thelen 2003; Hill 1938 force-velocity).  Local 3-DOF
//!   vertex blocks are updated in graph-coloured Gauss-Seidel order.
//! * **Crowd** — analytical capsule LOD: a homogeneous incompressible
//!   uniaxial fiber block solved with damped Newton, yielding an active
//!   shortening stretch and a volume-preserving radial bulge.
//!
//! This is a **real-time character deformation proxy**, not a medical or
//! clinical simulator: material constants are art-directable, units are SI
//! but the parameters are not calibrated to any individual.
//!
//! # Files
//!
//! | file | purpose |
//! |---|---|
//! | [`contract`] | versioned `#[repr(C)]` Pod / WGSL-aligned records + [`AnatomyMesh`] |
//! | [`math`] | CPU oracle: stable Neo-Hookean, fiber stress, Hill curves, capsule |
//! | [`color`] | CSR adjacency, greedy graph colouring, index packing, LOD schedules |
//! | [`solver`] | `AnatomySolver` (hero) and `CrowdCapsuleSolver` wgpu integration |
//! | `wgsl/anatomy_vbd.wgsl` | predict / activate / tension / vbd_block / finalize / energy |
//! | `wgsl/anatomy_crowd.wgsl` | activate / crowd_capsules |
//!
//! # Quick start
//!
//! ```text
//! # use genny_tissue::*; // once the lead wires `pub mod anatomy;`
//! # fn demo(device: &wgpu::Device, queue: &wgpu::Queue) {
//! let mesh: AnatomyMesh = build_mesh();          // from the anatomy asset SoA
//! let solver = AnatomySolver::new(device, &mesh, &AnatomySolverConfig::default()).unwrap();
//! let mut encoder = device.create_command_encoder(&Default::default());
//! solver.write_activation_targets(queue, &[0.8]).unwrap();
//! solver.encode_frame(&mut encoder, queue, &AnatomyFrame::new(1.0 / 60.0));
//! queue.submit(Some(encoder.finish()));
//! // renderer reads solver.output_positions_buffer()
//! # }
//! # fn build_mesh() -> AnatomyMesh { AnatomyMesh::default() }
//! ```
//!
//! Design/math reference: `docs/genny/02-solver.md`.  Integration report:
//! `docs/genny/agents/02-report.md`.

#![forbid(unsafe_code)]

pub mod color;
pub mod contract;
pub mod math;
pub mod asset_bridge;
pub mod character;
pub mod skin;
pub mod solver;

pub use asset_bridge::{
    AnatomyBridge, AnatomyBridgeConfig, AnatomyBridgeSummary, BRIDGE_DEFAULT_DENSITY_KG_M3,
    BRIDGE_DEFAULT_LAMBDA_PA, BRIDGE_DEFAULT_MU_PA, BRIDGE_DEFAULT_PASSIVE_FIBER_PA,
    BRIDGE_DEFAULT_PIN_SNAP_M, BRIDGE_DEFAULT_SIGMA_MAX_PA, build_anatomy_bridge,
};
pub use character::{GennyCharacter, GennyConfig, MeshSmoother, SkinEmbedding};
pub use color::{
    AnatomyLod, AnatomySchedule, ColorPlan, greedy_color_vertices, pack_index_words,
    validate_coloring, vertex_tet_csr,
};
pub use foreplay_anatomy::{AnatomyAsset, AnatomyAssetSoA};
pub use contract::*;
pub use solver::{
    AnatomyCounts, AnatomyFrame, AnatomySolver, AnatomySolverConfig, CrowdCapsuleSolver,
    CrowdSolverConfig,
};

/// WGSL source of the hero VBD pipeline (contract v1).  Parsed and validated
/// by the unit test suite with the workspace's own naga 30.0.2.
pub const ANATOMY_WGSL_VBD: &str = include_str!("wgsl/anatomy_vbd.wgsl");
/// WGSL source of the crowd analytical capsule pipeline (contract v1).
pub const ANATOMY_WGSL_CROWD: &str = include_str!("wgsl/anatomy_crowd.wgsl");

/// Error type for the anatomy compute core (no external error crate).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnatomyError {
    /// Structural input problem caught before touching the GPU.
    Invalid(String),
    /// wgpu device / submission error (stringified because the crate keeps
    /// this module independent of the render backend error enum).
    Gpu(String),
    /// Buffer map / readback failure.
    Readback(String),
}

impl core::fmt::Display for AnatomyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            AnatomyError::Invalid(m) => write!(f, "anatomy invalid input: {m}"),
            AnatomyError::Gpu(m) => write!(f, "anatomy gpu error: {m}"),
            AnatomyError::Readback(m) => write!(f, "anatomy readback error: {m}"),
        }
    }
}

impl std::error::Error for AnatomyError {}

#[cfg(test)]
mod tests;
