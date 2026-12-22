// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Versioned, zero-copy GPU data contract for the anatomy compute core.
//!
//! Everything here is `#[repr(C)]` + `bytemuck::{Pod, Zeroable}` and is laid
//! out to match the WGSL declarations byte-for-byte (`wgsl/anatomy_vbd.wgsl`
//! and `wgsl/anatomy_crowd.wgsl`, both tagged **contract v1**).  The unit test
//! module checks every size and the important offsets against naga's own
//! WGSL layouter, so a comment can never silently drift from the shaders.
//!
//! # Two layers
//!
//! * [`AnatomyMesh`] is the CPU-side, authoring-friendly description (the
//!   "canonical SoA" that an importer / the anatomy asset crate produces).
//!   Buffers are derived from it once by `AnatomySolver::new`.
//! * The `Gpu*`/`VertexState`/... records below are the packed, uploaded form.
//!   They are *structured SoA*: one record type per semantic array, every
//!   array contiguous, no string keys, no attribute maps.
//!
//! # Coordinate + index conventions
//!
//! * Positions are world-space metres, `xyz` in a `vec4` with the `w` lane
//!   reserved (`0.0` for solver state, `1.0` for the output position array).
//! * Matrices are **column-major** like WGSL: `m[col][row]`.
//! * `TetData.inv_rest` is a WGSL `mat3x3<f32>` (48 B: three 16-byte columns);
//!   in Rust it is `[[f32; 4]; 3]` (column `c` uses lanes `0..3`, lane 3 = 0).
//! * `TetData.verts = (a, b, c, d)`; the rest shape matrix is
//!   `Dm = [X_b - X_a, X_c - X_a, X_d - X_a]` and `F = Ds * Dm^-1`.
//! * `indices` is a single `array<u32>` with five back-to-back regions, see
//!   [`IndexLayout`].  This keeps the whole hero solver inside the WebGPU
//!   default budget of **8 storage buffers per shader stage**.

use bytemuck::{Pod, Zeroable};

/// Bump whenever a byte layout in this file or an entry point signature in the
/// WGSL changes.  Mirrored as a comment banner in both WGSL sources.
pub const ANATOMY_CONTRACT_VERSION: u32 = 1;

/// Workgroup size for every anatomy compute entry point.
pub const ANATOMY_WORKGROUP_SIZE: u32 = 64;

/// Packed "no pin" / "no bone" sentinel used in `u32` lanes.
pub const NO_PIN: u32 = u32::MAX;

/// A pin is treated as a hard (Dirichlet) attachment at and above this weight.
pub const HARD_PIN_WEIGHT: f32 = 1.0;

/// Component aliases.  All are `f32`, little-endian, tightly contiguous.
pub type Vec4f = [f32; 4];
pub type Vec4u = [u32; 4];
/// A 3x3 matrix in column-major order with every column padded to 16 bytes.
/// This is exactly how a WGSL `mat3x3<f32>` is laid out in a storage array.
pub type TetInvRest = [[f32; 4]; 3];

/// Per-group flag bits (`GroupState.flags`).
pub mod group_flags {
    /// Integrate `active_strain` towards `activation_target` with the
    /// first-order Hill/Zajac activation dynamics (exact exponential step).
    /// When clear, the host owns `active_strain` (manual drive).
    pub const ACTIVATION_DRIVEN: u32 = 1 << 0;
    /// Apply the anisotropic active fiber stress (Hill force-length-velocity).
    pub const ACTIVE_FIBER: u32 = 1 << 1;
    /// Apply the tension-only passive fiber spring.
    pub const PASSIVE_FIBER: u32 = 1 << 2;
}

/// Per-frame flag bits (`SolverParams.counts2.w`).
pub mod frame_flags {
    /// Dispatch the diagnostic per-tet energy entry point once after the
    /// final substep.  It writes `TetScratch.energy` (energy, joules, for the
    /// whole tet: `volume * energy_density`).
    pub const ENERGY_DIAGNOSTIC: u32 = 1 << 0;
}

/// Per-capsule flag bits (`CrowdCapsule.bones.w`).
pub mod capsule_flags {
    /// Let the distal endpoint shorten analytically along the bone-driven
    /// axis.  Clear: both endpoints follow their bones and only the capsule
    /// radius bulges.  (Crowd capsules are a render LOD proxy, never a
    /// collision/contact constraint.)
    pub const SHORTEN_DISTAL: u32 = 1 << 0;
}

// ---------------------------------------------------------------------------
// GPU records — sizes and field order must mirror the WGSL exactly.
// ---------------------------------------------------------------------------

/// Per-vertex persistent state, **96 bytes**.
///
/// `pos` is the live deformation variable; `predicted` is the implicit-Euler
/// inertial target `y = x_n + h v_n + h^2 g`; `previous` is `x_n`; `velocity`
/// is the end-of-substep velocity `(x - x_n) / h` (damped).  `pin` indexes the
/// pin table in `indices`, or is [`NO_PIN`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VertexState {
    /// Current position, `xyzw` (w reserved, written as 0.0).
    pub pos: Vec4f,
    /// Inertial prediction `x~`, `xyzw`.
    pub predicted: Vec4f,
    /// Position at the start of the current substep, `x_n`, `xyzw`.
    pub previous: Vec4f,
    /// End-of-substep velocity, `xyzw` (w reserved).
    pub velocity: Vec4f,
    /// Bind-pose position `X`, `xyzw` (also the skinning source for pins).
    pub rest_position: Vec4f,
    /// Lumped vertex mass (kg).  One quarter of every incident tet's mass.
    pub mass: f32,
    /// Index into the pin table, or [`NO_PIN`].
    pub pin: u32,
    /// Reserved for future flags (must be 0 in v1).
    pub flags: u32,
    /// Padding (16-byte tail of the 96-byte record).
    pub pad: u32,
}

/// Static per-tet description, **96 bytes**.
///
/// The `inv_rest` matrix is `Dm^-1`, `Dm = [X_b-X_a, X_c-X_a, X_d-X_a]`.
/// `fiber_gain.xyz` is the unit reference-configuration fiber direction and
/// `fiber_gain.w` a per-tet activation gain in `[0, 1]`.  `volume` is the
/// rest volume in m^3 (`|det Dm| / 6`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TetData {
    /// Four vertex indices `(a, b, c, d)`.
    pub verts: Vec4u,
    /// Inverse rest shape, column-major, columns padded to 16 bytes.
    pub inv_rest: TetInvRest,
    /// `xyz` = reference fiber direction (unit); `w` = activation gain.
    pub fiber_gain: Vec4f,
    /// Index into the group state array.
    pub group: u32,
    /// Rest volume `w0 = |det Dm| / 6` (m^3).
    pub volume: f32,
    /// Padding (two u32 lanes, total record size 96 B).
    pub pad: [u32; 2],
}

/// Per-tet solver scratch / diagnostics, **16 bytes**.
///
/// `tension` = total nominal fiber tension `tau` frozen for the current
/// substep (active + passive), `active_tension` = the active part only,
/// `lambda` = fiber stretch `|F a|`, `energy` = per-tet energy (only written
/// by the optional energy diagnostic pass).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TetScratch {
    pub tension: f32,
    pub active_tension: f32,
    pub lambda: f32,
    pub energy: f32,
}

/// Per-muscle-group runtime record, **64 bytes**.  It merges the static
/// "group_params" (`mu` .. `flags`) with the dynamic "active_strain" /
/// "activation_target" pair that the activation pass integrates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GroupState {
    /// First Lamé parameter / shear modulus (Pa), must be > 0.
    pub mu: f32,
    /// Second Lamé parameter (Pa), must be > 0.  Large values approach
    /// incompressibility; `lambda / mu` around 50-200 gives the radial bulge.
    pub lambda: f32,
    /// Peak isometric active nominal stress (Pa).
    pub sigma_max: f32,
    /// Maximum shortening velocity, in optimal fiber lengths per second.
    pub v_max: f32,
    /// Gaussian force-length half width (dimensionless, ~0.45).
    pub f_l_width: f32,
    /// Hill curvature `a / F0` (0..1, e.g. 0.25).
    pub vmax_ratio: f32,
    /// Eccentric (lengthening) force cap >= 1 (e.g. 1.5).
    pub eccentric: f32,
    /// Tension-only passive fiber spring stiffness (Pa), 0 disables.
    pub passive_fiber_k: f32,
    /// Activation time constant while rising (seconds).
    pub tau_act: f32,
    /// Activation time constant while falling (seconds).
    pub tau_deact: f32,
    /// Group-level activation gain (multiplies per-tet gain and fiber flags).
    pub activation_gain: f32,
    /// See [`group_flags`].
    pub flags: u32,
    /// Dynamic activation state `a` in `[0, 1]` (read/write on GPU).
    pub active_strain: f32,
    /// Neural excitation target `u` in `[0, 1]` (driven by the host).
    pub activation_target: f32,
    /// Padding.
    pub pad0: u32,
    /// Padding.
    pub pad1: u32,
}

impl Default for GroupState {
    /// Neutral, stable placeholder material: soft elastic matrix, no active
    /// or passive fiber, manual activation drive (`flags = 0`).  Callers are
    /// expected to overwrite the elastic parameters from their asset.
    fn default() -> Self {
        Self {
            mu: 1.0,
            lambda: 10.0,
            sigma_max: 0.0,
            v_max: 3.0,
            f_l_width: 0.45,
            vmax_ratio: 0.25,
            eccentric: 1.5,
            passive_fiber_k: 0.0,
            tau_act: 0.02,
            tau_deact: 0.06,
            activation_gain: 1.0,
            flags: 0,
            active_strain: 0.0,
            activation_target: 0.0,
            pad0: 0,
            pad1: 0,
        }
    }
}

/// Affine skinning matrix (world-from-bind) as three rows, **48 bytes**.
/// `p' = (dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BoneAffine {
    pub r0: Vec4f,
    pub r1: Vec4f,
    pub r2: Vec4f,
}

impl BoneAffine {
    /// Identity skinning matrix.
    pub const IDENTITY: Self = Self {
        r0: [1.0, 0.0, 0.0, 0.0],
        r1: [0.0, 1.0, 0.0, 0.0],
        r2: [0.0, 0.0, 1.0, 0.0],
    };

    /// Build from rows `[m00 m01 m02 tx; m10 m11 m12 ty; m20 m21 m22 tz]`.
    pub fn from_rows(rows: [[f32; 4]; 3]) -> Self {
        Self { r0: rows[0], r1: rows[1], r2: rows[2] }
    }

    /// Transform a point.
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        [
            self.r0[0] * p[0] + self.r0[1] * p[1] + self.r0[2] * p[2] + self.r0[3],
            self.r1[0] * p[0] + self.r1[1] * p[1] + self.r1[2] * p[2] + self.r1[3],
            self.r2[0] * p[0] + self.r2[1] * p[1] + self.r2[2] * p[2] + self.r2[3],
        ]
    }
}

/// CPU-side pin request (`PinRecord`, 16 bytes; not uploaded verbatim).
/// The solver packs each record into two `u32` words of the `indices` buffer
/// (`bone_index`, `weight.to_bits()`); `VertexState.pin` holds the record id.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PinRecord {
    /// Vertex index (0..vertex_count).
    pub vertex: u32,
    /// Bone index, or [`NO_PIN`] to pin to the world-space rest position.
    pub bone: u32,
    /// `1.0` = hard (Dirichlet) attachment; `(0, 1)` = soft spring of
    /// stiffness `pin_stiffness * weight`; `0.0` = ignored.
    pub weight: f32,
    /// Padding.
    pub pad: u32,
}

/// Uniform parameter block shared by every entry point, **96 bytes**.
///
/// `runtime.z` is the only per-dispatch varying field: the solver keeps
/// `1 + color_count` copies of this struct in one buffer and selects the
/// color with a dynamic uniform offset (`set_bind_group(.., &[offset])`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SolverParams {
    /// `xyz` = gravity acceleration (m/s^2); `w` = frame dt (informational).
    pub gravity_and_dt: Vec4f,
    /// `x` = substep `h`; `y` = `1/h`; `z` = soft-pin stiffness; `w` = velocity damping (1/s).
    pub timing: Vec4f,
    /// `x` = vertex_count; `y` = tet_count; `z` = group_count; `w` = color_count.
    pub counts: Vec4u,
    /// `x` = pin_count; `y` = sweeps per substep; `z` = substeps; `w` = [`frame_flags`].
    pub counts2: Vec4u,
    /// `x` = determinant guard; `y` = relaxation omega; `z` = fiber lambda floor; `w` = reserved.
    pub misc: Vec4f,
    /// `x` = capsule_count; `y` = capsule Newton iterations; `z` = color index; `w` = reserved.
    pub runtime: Vec4u,
}

/// Crowd (LOD) capsule input, **64 bytes**.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CrowdCapsule {
    /// `xyz` = rest proximal endpoint (bind pose, world metres); `w` = rest radius (m).
    pub p0: Vec4f,
    /// `xyz` = rest distal endpoint; `w` = per-capsule activation gain `[0, 1]`.
    pub p1: Vec4f,
    /// `x` = proximal bone; `y` = distal bone; `z` = group index; `w` = [`capsule_flags`].
    pub bones: Vec4u,
    /// `x` = radial bulge gain (1.0 = incompressible `lambda^-1/2`, 0 = none);
    /// `y` = minimum solved stretch (<= 0 means default 0.25); `z,w` reserved.
    pub extras: Vec4f,
}

impl CrowdCapsule {
    /// Default radial bulge gain: incompressible `lambda^(-1/2)`.
    pub const DEFAULT_RADIAL_GAIN: f32 = 1.0;
    /// Default floor for the analytical stretch solve.
    pub const DEFAULT_MIN_STRETCH: f32 = 0.25;

    /// Build a capsule with default extras.
    pub fn new(p0: [f32; 3], radius: f32, p1: [f32; 3], gain: f32, proximal_bone: u32, distal_bone: u32, group: u32) -> Self {
        Self {
            p0: [p0[0], p0[1], p0[2], radius],
            p1: [p1[0], p1[1], p1[2], gain],
            bones: [proximal_bone, distal_bone, group, 0],
            extras: [Self::DEFAULT_RADIAL_GAIN, Self::DEFAULT_MIN_STRETCH, 0.0, 0.0],
        }
    }
}

/// Crowd capsule analytical output, **48 bytes**.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CrowdCapsuleOut {
    /// `xyz` = deformed proximal endpoint; `w` = deformed radius (m).
    pub p0: Vec4f,
    /// `xyz` = deformed distal endpoint; `w` = geometric stretch `|q1-q0| / |rest|`.
    pub p1: Vec4f,
    /// `x` = activation (group * gain); `y` = active nominal tension (Pa);
    /// `z` = analytical stretch solution `lambda_eq`; `w` = radial bulge factor
    /// `lambda_eq^(-0.5 * radial_gain)`.
    pub info: Vec4f,
}

/// Layout of the single `indices: array<u32>` storage buffer.
///
/// The five regions are packed back-to-back without padding:
///
/// ```text
/// [0, V+1)                     vertex_tet_offsets (CSR offsets; len V+1)
/// [V+1, V+1+4T)                vertex_tets        (CSR tet ids; len 4T)
/// [.., .. + C+1)               color_offsets      (CSR offsets; len C+1)
/// [.., .. + V)                 color_vertices     (vertex ids grouped by color)
/// [.., .. + 2P)                pin words          (bone, weight.to_bits) * P
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexLayout {
    pub vertex_count: u32,
    pub tet_count: u32,
    pub color_count: u32,
    pub pin_count: u32,
}

impl IndexLayout {
    pub const fn vertex_offsets(&self) -> u32 {
        0
    }
    pub const fn vertex_tets(&self) -> u32 {
        self.vertex_count + 1
    }
    pub const fn color_offsets(&self) -> u32 {
        self.vertex_count + 1 + 4 * self.tet_count
    }
    pub const fn color_vertices(&self) -> u32 {
        self.color_offsets() + self.color_count + 1
    }
    pub const fn pins(&self) -> u32 {
        self.color_vertices() + self.vertex_count
    }
    /// Total number of `u32` words.
    pub const fn total_words(&self) -> u32 {
        self.pins() + 2 * self.pin_count
    }
}

// ---------------------------------------------------------------------------
// Compile-time layout pins (checked again against naga in `tests.rs`).
// ---------------------------------------------------------------------------
const _: () = assert!(std::mem::size_of::<VertexState>() == 96);
const _: () = assert!(std::mem::offset_of!(VertexState, rest_position) == 64);
const _: () = assert!(std::mem::offset_of!(VertexState, mass) == 80);
const _: () = assert!(std::mem::offset_of!(VertexState, pin) == 84);
const _: () = assert!(std::mem::size_of::<TetData>() == 96);
const _: () = assert!(std::mem::offset_of!(TetData, inv_rest) == 16);
const _: () = assert!(std::mem::offset_of!(TetData, fiber_gain) == 64);
const _: () = assert!(std::mem::offset_of!(TetData, group) == 80);
const _: () = assert!(std::mem::offset_of!(TetData, volume) == 84);
const _: () = assert!(std::mem::size_of::<TetScratch>() == 16);
const _: () = assert!(std::mem::size_of::<GroupState>() == 64);
const _: () = assert!(std::mem::offset_of!(GroupState, flags) == 44);
const _: () = assert!(std::mem::offset_of!(GroupState, active_strain) == 48);
const _: () = assert!(std::mem::offset_of!(GroupState, activation_target) == 52);
const _: () = assert!(std::mem::size_of::<BoneAffine>() == 48);
const _: () = assert!(std::mem::size_of::<PinRecord>() == 16);
const _: () = assert!(std::mem::size_of::<SolverParams>() == 96);
const _: () = assert!(std::mem::size_of::<CrowdCapsule>() == 64);
const _: () = assert!(std::mem::size_of::<CrowdCapsuleOut>() == 48);
const _: () = assert!(std::mem::offset_of!(SolverParams, runtime) == 80);

// ---------------------------------------------------------------------------
// CPU-side authoring description
// ---------------------------------------------------------------------------

/// CPU-side, authoring-friendly body description from which `AnatomySolver`
/// derives every GPU buffer exactly once.
///
/// All arrays are contiguous and indexed by the names in the fields:
/// `rest_positions` (V), `tets` (T), `tet_inv_rest` (T, `mat3` columns padded),
/// `tet_group` (T), `fibers` (T, xyz + gain), `tet_volume` (T),
/// `vertex_mass` (V), `groups` (G), `pins` (P), `bones` (B).
/// Use [`crate::math`] helpers to derive inverse rest shapes, lumped
/// masses and pin tables from a generated asset.
#[derive(Clone, Debug, Default)]
pub struct AnatomyMesh {
    /// Bind-pose positions `X`, `xyz` used (`w` ignored), length V.
    pub rest_positions: Vec<Vec4f>,
    /// Four vertex indices per tet, length T.
    pub tets: Vec<Vec4u>,
    /// Per-tet inverse rest shape `Dm^-1` with 16-byte padded columns, length T.
    pub tet_inv_rest: Vec<TetInvRest>,
    /// Per-tet muscle group index, length T.
    pub tet_group: Vec<u32>,
    /// Per-tet rest volume (m^3), length T.
    pub tet_volume: Vec<f32>,
    /// Per-tet reference fiber direction (`xyz`, unit) + activation gain (`w`), length T.
    pub fibers: Vec<Vec4f>,
    /// Lumped per-vertex mass (kg), length V.
    pub vertex_mass: Vec<f32>,
    /// Per-group material + activation parameters, length G.
    pub groups: Vec<GroupState>,
    /// Sparse pin table, length P (at most one pin per vertex).
    pub pins: Vec<PinRecord>,
    /// Skinning (bone) matrices, length B.
    pub bones: Vec<BoneAffine>,
}

impl AnatomyMesh {
    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.rest_positions.len()
    }
    /// Number of tets.
    pub fn tet_count(&self) -> usize {
        self.tets.len()
    }
    /// Number of muscle groups.
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Structural validation; called by `AnatomySolver::new` before any buffer
    /// is created.  Returns the first problem found.
    pub fn validate(&self) -> Result<(), String> {
        let v = self.rest_positions.len();
        let t = self.tets.len();
        let g = self.groups.len();
        if v == 0 {
            return Err("anatomy mesh has zero vertices".into());
        }
        if v > u32::MAX as usize - 2 {
            return Err("anatomy mesh exceeds u32 vertex addressing".into());
        }
        if t == 0 {
            return Err("anatomy mesh has zero tets".into());
        }
        if self.tet_inv_rest.len() != t
            || self.tet_group.len() != t
            || self.tet_volume.len() != t
            || self.fibers.len() != t
        {
            return Err(format!(
                "per-tet array length mismatch: tets={t} inv_rest={} group={} volume={} fibers={}",
                self.tet_inv_rest.len(),
                self.tet_group.len(),
                self.tet_volume.len(),
                self.fibers.len()
            ));
        }
        if self.vertex_mass.len() != v {
            return Err(format!("vertex_mass len {} != vertex_count {v}", self.vertex_mass.len()));
        }
        if g == 0 {
            return Err("anatomy mesh has zero groups".into());
        }
        for (i, p) in self.rest_positions.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(format!("rest_positions[{i}] is not finite"));
            }
        }
        for (i, m) in self.vertex_mass.iter().enumerate() {
            if !m.is_finite() || *m < 0.0 {
                return Err(format!("vertex_mass[{i}] is not a finite non-negative number"));
            }
        }
        for (i, tet) in self.tets.iter().enumerate() {
            for &vi in tet {
                if vi as usize >= v {
                    return Err(format!("tets[{i}] references vertex {vi} (vertex_count {v})"));
                }
            }
            if tet[0] == tet[1] || tet[0] == tet[2] || tet[0] == tet[3] || tet[1] == tet[2]
                || tet[1] == tet[3] || tet[2] == tet[3]
            {
                return Err(format!("tets[{i}] has repeated vertex indices"));
            }
            if self.tet_group[i] as usize >= g {
                return Err(format!("tet_group[{i}] = {} out of range (group_count {g})", self.tet_group[i]));
            }
            if !self.tet_volume[i].is_finite() || self.tet_volume[i] <= 0.0 {
                return Err(format!("tet_volume[{i}] must be finite and positive"));
            }
            let det_inv = super::math::mat3_det(&super::math::tet_inv_rest_to_mat3(
                &self.tet_inv_rest[i],
            ));
            if !det_inv.is_finite() || det_inv.abs() < 1e-20 {
                return Err(format!("tet_inv_rest[{i}] is singular or non-finite"));
            }
            let f = self.fibers[i];
            if !f[0].is_finite() || !f[1].is_finite() || !f[2].is_finite() || !f[3].is_finite() {
                return Err(format!("fibers[{i}] is not finite"));
            }
            let len = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            if !(0.5..=2.0).contains(&len) {
                return Err(format!("fibers[{i}].xyz must be (near) unit length, got {len}"));
            }
        }
        for (i, grp) in self.groups.iter().enumerate() {
            if !(grp.mu.is_finite() && grp.mu > 0.0) {
                return Err(format!("groups[{i}].mu must be finite and > 0"));
            }
            if !(grp.lambda.is_finite() && grp.lambda > 0.0) {
                return Err(format!("groups[{i}].lambda must be finite and > 0"));
            }
            for (name, value) in [
                ("sigma_max", grp.sigma_max),
                ("v_max", grp.v_max),
                ("f_l_width", grp.f_l_width),
                ("passive_fiber_k", grp.passive_fiber_k),
                ("tau_act", grp.tau_act),
                ("tau_deact", grp.tau_deact),
                ("activation_gain", grp.activation_gain),
                ("active_strain", grp.active_strain),
                ("activation_target", grp.activation_target),
            ] {
                if !value.is_finite() {
                    return Err(format!("groups[{i}].{name} is not finite"));
                }
            }
            if grp.v_max <= 0.0 {
                return Err(format!("groups[{i}].v_max must be > 0"));
            }
            if grp.f_l_width <= 0.0 {
                return Err(format!("groups[{i}].f_l_width must be > 0"));
            }
            if grp.sigma_max < 0.0 || grp.passive_fiber_k < 0.0 {
                return Err(format!("groups[{i}] has a negative stiffness or strength"));
            }
        }
        for (i, pin) in self.pins.iter().enumerate() {
            if pin.vertex as usize >= v {
                return Err(format!("pins[{i}].vertex = {} out of range", pin.vertex));
            }
            if pin.bone != NO_PIN && pin.bone as usize >= self.bones.len() {
                return Err(format!("pins[{i}].bone = {} out of range (bones {})", pin.bone, self.bones.len()));
            }
            if !pin.weight.is_finite() || pin.weight < 0.0 {
                return Err(format!("pins[{i}].weight must be finite and non-negative"));
            }
        }
        if self.bones.iter().any(|b| b.r0.iter().chain(b.r1.iter()).chain(b.r2.iter()).any(|x| !x.is_finite())) {
            return Err("bones contains a non-finite matrix element".into());
        }
        for i in 0..self.pins.len() {
            for j in (i + 1)..self.pins.len() {
                if self.pins[i].vertex == self.pins[j].vertex {
                    return Err(format!(
                        "pins[{i}] and pins[{j}] both target vertex {} (at most one pin per vertex)",
                        self.pins[i].vertex
                    ));
                }
            }
        }
        Ok(())
    }
}
