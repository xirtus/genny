// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Byte-exact CPU/GPU record layouts for the skin-transfer compute passes.
//!
//! Every `#[repr(C)]` record in this file has a twin `struct` with the same
//! name and field order in the WGSL files next to it.  All records are built
//! from 16-byte lanes so that the Rust `size_of` and the WGSL `array` stride
//! agree without a host-side repack.  `size_of` / `offset_of` assertions live
//! in the unit tests at the bottom of [`crate::skin`] (run them when
//! the module is wired into the render crate).
//!
//! Units: metres (`_m`), millimetres (`_mm`), seconds (`_s`), radians.  All
//! positions/normals are in the **rest-model object space** of the skinned
//! character at bind time (the bind pose is expected to be identity — no
//! scene-graph transform is baked into any buffer).

use bytemuck::{Pod, Zeroable};

/// Workgroup size shared by every compute entry point (one invocation per
/// skin vertex; `ceil(vertex_count / 64)` workgroups).
pub const SKIN_WORKGROUP_SIZE: u32 = 64;

/// Largest projection loop iteration count the slide shader will execute.
/// Higher values in [`SkinSlideParams::projection_iterations`] are clamped.
pub const SKIN_SLIDE_MAX_PROJECTION_ITERATIONS: u32 = 8;

/// `SkinDmParams::flags` bit: apply the per-vertex correction mask stored in
/// [`SkinDmVertex::rest_smoothed_mask`]`.w` (otherwise the Delta Mush output
/// is applied at full strength everywhere).
pub const SKIN_DM_FLAG_USE_MASK: u32 = 1 << 0;

/// `SkinSlideParams::flags` bit: run the landmark capsule projection loop.
pub const SKIN_SLIDE_FLAG_PROJECT_LANDMARKS: u32 = 1 << 0;

/// `SkinSlideParams::flags` bit: diffuse the slip field one Jacobi step over
/// the CSR Laplacian before constraint projection.
pub const SKIN_SLIDE_FLAG_SMOOTH_SLIP: u32 = 1 << 1;

// ============================================================================
// Bind-pose input record (static, uploaded once per skin asset)
// ============================================================================

/// Static bind vertex used by the optional LBS/coarse stage and by tooling.
///
/// `12 + 12 + 16 + 8 = 48` bytes — a vertex-buffer format, *not* used as a
/// WGSL storage-array element.  It is kept here so the skin asset adapter has
/// one canonical description of the attributes the transfer passes assume
/// (the compute passes themselves only read [`SkinDmVertex`],
/// [`SkinStrainRest`] and separate position arrays).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinBindVertex {
    /// Bind-pose position, object space, metres.
    pub rest_position: [f32; 3],
    /// Bind-pose unit normal (used by the coarse stage, not by this module).
    pub rest_normal: [f32; 3],
    /// Bind-pose unit tangent `xyz`; `w` is the MikkTSpace handedness sign
    /// (`+1` or `-1`) such that `bitangent = cross(normal, tangent) * w`.
    pub rest_tangent: [f32; 4],
    /// First UV channel.
    pub uv: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<SkinBindVertex>() == 48);

// ============================================================================
// 1) Delta Mush (iterative smoothing form) — precomputed per-vertex data
// ============================================================================

/// Precomputed rest data consumed by `cs_skin_dm_apply` (64 bytes).
///
/// * `rest_smoothed_mask.xyz` — rest position after `K` Laplacian smoothing
///   steps (the "mush" of the bind pose), object space, metres.
/// * `rest_smoothed_mask.w` — artist correction mask in `[0,1]`
///   (`0` keeps the raw skinning result, `1` applies the full Delta Mush
///   correction).
/// * `delta_local.xyz` — `F_rest^T * (rest - rest_smoothed)` expressed in the
///   right-handed rest frame `(frame_t, frame_b, n)` with
///   `n = cross(frame_t, frame_b)`; `w` is reserved and must be `0`.
/// * `frame_t.xyz`, `frame_b.xyz` — orthonormal tangents of the **smoothed**
///   rest surface; `w` reserved (`0`).
///
/// The WGSL twin is `SkinDmVertex` in `skin_transfer.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinDmVertex {
    pub rest_smoothed_mask: [f32; 4],
    pub delta_local: [f32; 4],
    pub frame_t: [f32; 4],
    pub frame_b: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SkinDmVertex>() == 64);

impl SkinDmVertex {
    /// Mutable access to the per-vertex correction mask (the `w` lane of
    /// `rest_smoothed_mask`), clamped to `[0,1]` on write.
    pub fn set_correction_mask(&mut self, mask: f32) {
        self.rest_smoothed_mask[3] = if mask.is_finite() {
            mask.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Read back the correction mask.
    pub fn correction_mask(&self) -> f32 {
        self.rest_smoothed_mask[3]
    }
}

/// Uniform block for both `cs_skin_lap_smooth` and `cs_skin_dm_apply`
/// (32 bytes, 16-byte aligned).
///
/// The smoothing entry point uses `vertex_count` and `smoothing_lambda`; the
/// apply entry point uses `vertex_count`, `flags`, `covariance_eps` and
/// `delta_clamp_m`.  Keep both entry points on one bind group layout so the
/// same buffer can be re-bound without rewriting it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinDmParams {
    pub vertex_count: u32,
    /// See [`SKIN_DM_FLAG_USE_MASK`].
    pub flags: u32,
    /// Covariance Frobenius-norm threshold (m²) below which the local rotation
    /// estimate is considered degenerate and the raw position is kept.
    pub covariance_eps: f32,
    /// If `> 0`, the correction displacement `|dm_pos - raw_pos|` is clamped to
    /// this many metres.  `0` disables the clamp.  Typical safety value: 0.05.
    pub delta_clamp_m: f32,
    /// Jacobi smoothing step in `[0,1]`.  Delta Mush commonly uses `0.5`.
    pub smoothing_lambda: f32,
    pub _pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<SkinDmParams>() == 32);

impl Default for SkinDmParams {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            flags: SKIN_DM_FLAG_USE_MASK,
            covariance_eps: 1.0e-10,
            delta_clamp_m: 0.0,
            smoothing_lambda: 0.5,
            _pad: [0; 3],
        }
    }
}

// ============================================================================
// 2) Direct Delta Mush (Le & Lewis 2019, variant 0 style operator)
// ============================================================================

/// One row of the precomputed `Omega` operator for a (vertex, joint) pair
/// (48 bytes; 10 used values + 2 padding lanes).
///
/// A symmetric 4×4 matrix is stored as its ten upper-triangle entries:
///
/// ```text
/// a = [O00, O01, O02, O03]
/// b = [O11, O12, O13, O22]
/// c = [O23, O33, 0,   0  ]
/// ```
///
/// Runtime: `Q_i = Σ_j M_j * Omega_ij` (4×4), normalised by `Q_i[3][3]`.
/// See `skin_transfer.wgsl::cs_skin_ddm_eval` and the math in
/// `docs/genny/04-skin.md`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DdmOmega {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DdmOmega>() == 48);

/// Uniform block for `cs_skin_ddm_eval` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DdmParams {
    pub vertex_count: u32,
    pub joint_count: u32,
    /// Reserved, must be 0.
    pub flags: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<DdmParams>() == 16);

// ============================================================================
// 3) Lagrangian-on-Lagrangian skin sliding
// ============================================================================

/// Per-vertex sliding controls (32 bytes).
///
/// * `limit_m` — maximum tangential slip magnitude in metres (before the
///   `mask` falloff scales it).  Typical 0.004–0.020 m at knee/elbow/scapula.
/// * `offset_m` — normal separation of the rest skin from the substrate anchor
///   `dot(rest_skin - rest_substrate, rest_normal)`, metres.  Defined so that
///   at rest `substrate_pos + n * offset_m == rest_skin` with zero slip.
/// * `mask` — smooth falloff in `[0,1]`.  `0` pins the vertex to the
///   Delta-Mush result exactly; `1` enables the full sliding/projection path.
/// * `smoothness` — `[0,1]` weight of the one-step neighbour slip average.
/// * `friction` — adhesion/retention coefficient in `[0,1)`: the slip update
///   is `d = prev + (1 - friction) * (want - prev)`, so `0` re-targets the
///   Delta-Mush surface every frame and values approaching `1` retain the
///   previous slip state.  It is an artist-facing parameter, not a physical
///   Coulomb coefficient.
/// * `clearance_m` — extra non-penetration margin added to landmark radii.
/// * `flags` — reserved per-vertex flags, must be 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinSlideVertex {
    pub limit_m: f32,
    pub offset_m: f32,
    pub mask: f32,
    pub smoothness: f32,
    pub friction: f32,
    pub clearance_m: f32,
    pub flags: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<SkinSlideVertex>() == 32);

impl Default for SkinSlideVertex {
    fn default() -> Self {
        Self {
            limit_m: 0.0,
            offset_m: 0.0,
            mask: 0.0,
            smoothness: 0.0,
            friction: 0.5,
            clearance_m: 0.0,
            flags: 0,
            _pad: 0,
        }
    }
}

/// Uniform block for `cs_skin_slide` / `cs_skin_slide_reset` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinSlideParams {
    pub vertex_count: u32,
    pub landmark_count: u32,
    /// Clamped to [`SKIN_SLIDE_MAX_PROJECTION_ITERATIONS`] by the shader.
    pub projection_iterations: u32,
    /// See [`SKIN_SLIDE_FLAG_PROJECT_LANDMARKS`] and
    /// [`SKIN_SLIDE_FLAG_SMOOTH_SLIP`].
    pub flags: u32,
    /// Frame delta time, seconds (only used for the slip-rate clamp).
    pub dt_s: f32,
    /// Global cap on how fast the slip vector may change per second (metres
    /// per second).  `0` freezes the slip state.
    pub max_slip_rate_m_per_s: f32,
    pub _pad: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<SkinSlideParams>() == 32);

impl Default for SkinSlideParams {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            landmark_count: 0,
            projection_iterations: 3,
            flags: SKIN_SLIDE_FLAG_PROJECT_LANDMARKS | SKIN_SLIDE_FLAG_SMOOTH_SLIP,
            dt_s: 1.0 / 60.0,
            max_slip_rate_m_per_s: 0.08,
            _pad: [0.0; 2],
        }
    }
}

/// A tapered capsule proxy for a bony landmark (32 bytes).
///
/// `a_radius.xyz` / `b_radius.xyz` are the deformed capsule endpoints in
/// object space, metres; `.w` are the radii in metres at those endpoints.
/// Knees (patella), elbows (olecranon) and the scapular ridge are represented
/// by one or more such capsules.  They are artistically placed proxies, not
/// anatomical measurements.  The shader projects vertices out of the capsule
/// plus [`SkinSlideVertex::clearance_m`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinLandmark {
    pub a_radius: [f32; 4],
    pub b_radius: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SkinLandmark>() == 32);

impl SkinLandmark {
    /// Sphere landmark (segment endpoints coincide).
    pub fn sphere(center_m: [f32; 3], radius_m: f32) -> Self {
        Self {
            a_radius: [center_m[0], center_m[1], center_m[2], radius_m.max(0.0)],
            b_radius: [center_m[0], center_m[1], center_m[2], radius_m.max(0.0)],
        }
    }

    /// Tapered capsule landmark.
    pub fn capsule(a_m: [f32; 3], radius_a_m: f32, b_m: [f32; 3], radius_b_m: f32) -> Self {
        Self {
            a_radius: [a_m[0], a_m[1], a_m[2], radius_a_m.max(0.0)],
            b_radius: [b_m[0], b_m[1], b_m[2], radius_b_m.max(0.0)],
        }
    }
}

// ============================================================================
// 4) Per-vertex strain tensor and surface-detail inputs
// ============================================================================

/// Static per-vertex helper for `cs_skin_strain` (32 bytes).
///
/// * `inv_metric = [i00, i01, i11, det]` — inverse of the symmetric 2×2 rest
///   tangent scatter matrix
///   `H_i = Σ_j w_ij [du_j; dv_j][du_j dv_j]` in the rest tangent frame
///   (`du = dot(r_j - r_i, frame_t)`, `dv = dot(r_j - r_i, frame_b)`).
///   `det <= 0` marks an under-constrained (degenerate) vertex: the shader
///   then uses identity deformation and emits zero wrinkle weights.
/// * `detail.xy` — unit "rest-line" direction in the rest tangent frame
///   (the fixed anisotropic wrinkle layer direction; UV tangent `x` by
///   default).
/// * `detail.z` — rest-line layer gain in `[0,1]`.
/// * `detail.w` — pore gain in `[0,1]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinStrainRest {
    pub inv_metric: [f32; 4],
    pub detail: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SkinStrainRest>() == 32);

/// Per-vertex 2D stretch/compression tensor written by `cs_skin_strain`
/// (64 bytes).
///
/// * `f_tangent` — 2×2 tangential deformation gradient in **column-major**
///   order `[F00, F10, F01, F11]` (i.e. the two WGSL `mat2x2` columns packed
///   as a `vec4`).  Computed after removing the Delta Mush local rotation, so
///   pure rigid motion gives the identity.
/// * `principal` — `[s1, s2, theta, shear]`: principal stretch ratios
///   `s1 >= s2 >= 0`, angle of the major principal axis in the rest tangent
///   frame (radians, `atan2(y, x)`), and `0.5*|F01 - F10|`.
/// * `blend` — `[w_compression, w_tension, w_restline, pore_open]`:
///   compression-ridge weight (sqrt-shaped buckling response), tension-line
///   weight, rest-line weight (includes `detail.z`), and pore opening scale
///   (1 at zero strain, clamped to `[0.25, 2.0]`).
/// * `restline` — `[cos(phi_r), sin(phi_r), restline_gain, pore_gain]` copied
///   from [`SkinStrainRest::detail`].
///
/// The fragment shader `fs_skin_surface_detail` consumes `principal`,
/// `blend`, and `restline` as interpolated attributes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinStrainTensor {
    pub f_tangent: [f32; 4],
    pub principal: [f32; 4],
    pub blend: [f32; 4],
    pub restline: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SkinStrainTensor>() == 64);

impl Default for SkinStrainTensor {
    /// Identity deformation: no wrinkle weights, pore opening 1.
    fn default() -> Self {
        Self {
            f_tangent: [1.0, 0.0, 0.0, 1.0],
            principal: [1.0, 1.0, 0.0, 0.0],
            blend: [0.0, 0.0, 0.0, 1.0],
            restline: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Uniform block for `cs_skin_strain` (32 bytes).
///
/// The two onset/full pairs are stretch *ratios* (`s - 1`), not percentages.
/// The normalized weights use `smoothstep`-shaped ramps from onset to full.
/// `pore_scale_gain` scales the pore-opening response to mean area stretch
/// (`pore_open = clamp(1 + gain*(0.5*(s1+s2)-1), 0.25, 2.0)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinStrainParams {
    pub vertex_count: u32,
    /// Reserved, must be 0.
    pub flags: u32,
    pub tension_onset: f32,
    pub tension_full: f32,
    pub compression_onset: f32,
    pub compression_full: f32,
    pub pore_scale_gain: f32,
    pub _pad: f32,
}

const _: () = assert!(std::mem::size_of::<SkinStrainParams>() == 32);

impl Default for SkinStrainParams {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            flags: 0,
            tension_onset: 0.015,
            tension_full: 0.12,
            compression_onset: 0.015,
            compression_full: 0.12,
            pore_scale_gain: 0.6,
            _pad: 0.0,
        }
    }
}

// ============================================================================
// 5) Fragment-level wrinkle / pore detail blend
// ============================================================================

/// Uniform block for `fs_skin_surface_detail` (64 bytes).
///
/// * `tile_tension_compression.xy` — UV tile multiplier for the tension-line
///   normal map; `.zw` — UV tile for the compression-ridge normal map.
/// * `tile_rest_pore.xy` — UV tile for the fixed rest-line normal map;
///   `.zw` — UV tile for the pore normal + height maps.
/// * `strengths` — normal blend strengths `[tension, compression, restline,
///   pore]`, each `[0,1]`.
/// * `pore_params.x` — parallax depth in UV units per unit height
///   (e.g. `0.0015`); `.y` — height contrast scale around the 0.5 midpoint;
///   `.z` — minimum tangent-space view `z` clamp (limits grazing stretch,
///   e.g. `0.35`); `.w` reserved.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinDetailUniforms {
    pub tile_tension_compression: [f32; 4],
    pub tile_rest_pore: [f32; 4],
    pub strengths: [f32; 4],
    pub pore_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SkinDetailUniforms>() == 64);

impl Default for SkinDetailUniforms {
    fn default() -> Self {
        Self {
            tile_tension_compression: [4.0, 4.0, 3.0, 3.0],
            tile_rest_pore: [6.0, 6.0, 64.0, 64.0],
            strengths: [0.55, 0.75, 0.35, 0.6],
            pore_params: [0.0020, 0.5, 0.35, 0.0],
        }
    }
}

// ============================================================================
// Plain CPU-side values (not GPU records)
// ============================================================================

/// A rest-space position: three metres.
pub type Vec3m = [f32; 3];

/// A rest-space 2-vector in the local tangent frame.
pub type Vec2t = [f32; 2];

/// Per-vertex binding for the coarse-to-skin slide stage (CPU-side planning
/// record; the GPU consumes the split buffers described in `mod.rs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinSlideBinding {
    /// Monotone vertex index of the skin mesh.
    pub skin_vertex: u32,
    /// Index of the substrate anchor whose barycentric/tet mapping the coarse
    /// solver evaluates to produce `substrate_pos` / `substrate_normal`.
    pub substrate_anchor: u32,
    /// Barycentric weights (up to four) on the substrate anchor element.
    pub anchor_weights: [f32; 4],
    /// Rest normal separation computed by
    /// [`crate::skin::precompute::rest_slide_offset`].
    pub offset_m: f32,
}

/// Candidate placement of the three wrinkle normal-map layers plus pores.
///
/// `Tension` lines run **along** the major principal stretch axis; the
/// `Compression` ridges run along the minor principal axis (perpendicular to
/// the shortening direction); `RestLine` is fixed in the rest tangent frame
/// ([`SkinStrainRest::detail`]).  `Pore` is procedural parallax/normal detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkinDetailLayer {
    Tension,
    Compression,
    RestLine,
    Pore,
}

impl SkinDetailLayer {
    /// Canonical order used by [`SkinDetailUniforms`] and the fragment shader.
    pub const ALL: [SkinDetailLayer; 4] = [
        SkinDetailLayer::Tension,
        SkinDetailLayer::Compression,
        SkinDetailLayer::RestLine,
        SkinDetailLayer::Pore,
    ];
}
