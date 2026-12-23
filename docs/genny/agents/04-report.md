# 04 — Skin transfer subagent report

**Subagent:** skin-transfer (Subagent 4) · **Mode:** ENGINE R&D · **Do not commit.**
**Requested:** high-resolution skin transfer: Direct/Delta Mush (Le & Lewis 2019), Lagrangian-on-Lagrangian
skin sliding, per-vertex stretch/compression tensor → dynamic wrinkle normal-map blend + pore
micro-displacement, SSS parameter spec aligned with existing foreplay-render conventions.

## Result

A compiling, naga-valid WGSL + Rust vertical slice landed in **NEW** paths only. No root
manifest, `Cargo.lock`, `anatomy/mod.rs`, `foreplay-render/src/lib.rs`, or existing module was
touched. Not wired into the main crate yet (lead owns that). No commits.

### Files added (all new)

```
crates/foreplay-render/src/anatomy/skin/
  mod.rs                    module docs, pass order, re-exports, shader include_str constants,
                            SkinDispatchStep enum, 3 layout tests
  types.rs                  bytemuck Pod+Zeroable CPU/GPU records + flags (506 lines)
  precompute.rs             CSR Laplacian (uniform / positive-clamped cotangent), Delta Mush rest
                            precompute, DDM Omega precompute, strain-rest precompute, slide offset
                            helpers (1204 lines)
  reference.rs              CPU mirrors of all compute passes + column-major math, Jacobi polar,
                            quaternions (1065 lines)
  sss.rs                    SkinSssSpec parameter contract + kernel_taps()/sanitize/validate (291)
  skin_transfer.wgsl        cs_skin_lap_smooth, cs_skin_dm_apply, cs_skin_ddm_eval (422 lines)
  skin_slide.wgsl           cs_skin_slide, cs_skin_slide_reset (193 lines)
  skin_surface.wgsl         cs_skin_strain (170 lines)
  skin_surface_detail.wgsl  fs_skin_surface_detail (120 lines)
docs/genny/04-skin.md       full spec: math, pass order, layouts, falloff/limits, wrinkle tensor,
                            SSS, proposed gates (unmeasured), limitations, citations
docs/genny/agents/04-report.md  this file
```

### API summary

```rust
// types (repr(C), Pod, Zeroable; WGSL twins same names/field order):
SkinBindVertex(48) SkinDmVertex(64) SkinDmParams(32) DdmOmega(48) DdmParams(16)
SkinSlideVertex(32) SkinSlideParams(32) SkinLandmark(32) SkinStrainRest(32)
SkinStrainTensor(64) SkinStrainParams(32) SkinDetailUniforms(64)
// flags/constants: SKIN_WORKGROUP_SIZE=64, SKIN_DM_FLAG_USE_MASK,
// SKIN_SLIDE_FLAG_PROJECT_LANDMARKS, SKIN_SLIDE_FLAG_SMOOTH_SLIP,
// SKIN_SLIDE_MAX_PROJECTION_ITERATIONS=8

// precompute.rs:
LaplacianWeights::{Uniform, ClampedCotangent{max_cot}}
build_rest_laplacian(&[Vec3m], &[[u32;3]], mode) -> Result<LaplacianCsr, SkinPrecomputeError>
smooth_positions / smooth_positions_once
DeltaMushPrecomputeParams { smoothing_iterations: 10, smoothing_lambda: 0.5, default_correction_mask: 1 }
precompute_delta_mush(rest, tris, csr, params, masks: Option<&[f32]>) -> DeltaMushPrecomputed
DdmPrecomputeParams { iterations: 20, rotation_lambda: 0.5, translation_kappa: 0.0, translation_alpha: 0.8 }
precompute_direct_delta_mush(rest, csr, weights_row_major, joint_count, params) -> Vec<DdmOmega>
precompute_strain_rest(rest, csr, dm_vertices, restline_dirs, restline_gain, pore_gain) -> Vec<SkinStrainRest>
rest_slide_offset(rest_skin, rest_substrate, rest_normal) -> f32

// reference.rs:
polar_rotation_from_covariance(Mat3) -> Option<Mat3>; jacobi_eigen_symmetric3
quat_from_mat3 / quat_rotate / quat_conjugate / quat_mul; mat3_* helpers; mat4_from_quat_translation
apply_delta_mush_reference(raw, smoothed_final, dm, csr, SkinDmParams) -> (pos, rotations)
delta_mush_reference(raw, csr, dm, iterations, lambda, params) -> (pos, smoothed, rotations)
evaluate_direct_delta_mush_reference(rest, omega, joint_count, joint_mats) -> Vec<Vec3m>
slide_step_reference(skin_in, substrate_pos, substrate_normal, slide_vertex, state_in,
                     landmarks, csr, params) -> (skin_out, state_out)
slide_reset_reference / project_landmarks_reference
compute_strain_tensor_reference(positions, rest_positions, dm, rotations, csr, strain_rest, params)

// sss.rs:
SkinSssSpec { sigma_rgb_mm, max_radius_mm, scatter_width_mm, depth_falloff_per_m,
              sss_strength, profile_index, thickness_mm, wrap }
  ::default() (skin preset sigma [2.4,0.95,0.42], max 6.0, scatter 12, falloff 18, strength .65)
  ::sanitized() ::validate() ::kernel_taps() ::sigma_rgb_m() ::channel_attenuation(d)
SKIN_SSS_SIGMA_RGB_MM, SKIN_SSS_MAX_RADIUS_MM, SKIN_SSS_TAP_OFFSETS, ...

// shader source constants (mod.rs):
SKIN_TRANSFER_WGSL SKIN_SLIDE_WGSL SKIN_SURFACE_WGSL SKIN_SURFACE_DETAIL_WGSL
SKIN_WGSL_MODULES [("skin_transfer.wgsl", ..), ...]
SkinDispatchStep::{LapSmooth, DeltaMushApply, DirectDeltaMush, SkinSlide, SkinStrain}
  ::entry_point() / ::workgroups(vertex_count)
```

## Validation (executed)

No root manifest was modified. A temporary standalone crate in `/tmp/skin_validate` re-used
the registry-cached `bytemuck 1.25.2` and `naga 30.0.2` (same version as Cargo.lock) and
`#[path]`-included `crates/foreplay-render/src/anatomy/skin/mod.rs` (single-module harness with
`Cargo.toml` dependencies `bytemuck = {version="1.25.2", features=["derive"]}`, `naga =
{version="30.0.2", features=["wgsl-in"]}`).

### 1. WGSL parse + validate (naga 30.0.2)

Harness: for each source string in `skin::SKIN_WGSL_MODULES`:
`naga::front::wgsl::parse_str(src)` then
`naga::valid::Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)`.

Result (exact lines):

```
NAGA OK skin_transfer.wgsl (15762 bytes)
NAGA OK skin_slide.wgsl (7987 bytes)
NAGA OK skin_surface.wgsl (6189 bytes)
NAGA OK skin_surface_detail.wgsl (5810 bytes)
```

(`cargo run --quiet --bin skin_validate`; all four parse and validate, exit 0.)
No wgpu pipeline/device dispatch was created or run; this is naga-level validation only.

### 2. Rust unit tests

`cargo test --quiet` in the temp harness: **15 passed; 0 failed** (plus the duplicated
harness copies which also pass).

Coverage:
* `types` size assertions for every GPU record; shader source presence; dispatch names/ceil.
* CSR: row normalisation for uniform + clamped cotangent; boundary/interior degrees; validate().
* Delta Mush rest precompute: frame orthonormality/right-handedness, delta reconstruction.
* `delta_mush_reproduces_rest_and_follows_rigid_motion` on a cube: rest fixed point < 2 mm,
  rigid motion < 3 mm (thresholds passed).
* `polar_rotation_recovers_a_known_rotation`: polar recovery, det +1, quat/mat agree.
* DDM (closed 7×10 sphere, `translation_kappa=0`): rest error < 1 mm, rigid joint transform
  < 2 mm (thresholds passed). Note: DDM default `translation_kappa` was changed 0.25 → **0.0**
  because the explicit-Jacobi approximation of the paper's implicit `(I+κL)^-p` moments
  operator drifts at rest (measured 0.1557 m with κ=0.25). This is documented in
  `04-skin.md §2.3` and in the `DdmPrecomputeParams` doc comment. Iterative Delta Mush is
  the recommended path. Raising κ again requires implementing the true implicit solve.
* Strain: rest identity / zero weights; `(1.15, 0.90)` in-plane stretch/compression recovers
  s1/s2 within 2e-3, both wrinkle weights > 0.5, `pore_open = 1.015 ± 2e-3`.
* Slide: limit clamp 10 mm; mask 0.5 scales limit/result (state 5 mm, output 12.5 mm blend);
  landmark capsule push radius ≥ 0.2099 m (r=0.2, clearance 0.01); reset zeroes state.
* SSS: default validates, kernel offsets/weights match the existing `SssProfile::from_variances`
  formula (per-channel sums 1, red wider than blue), hostile inputs clamp.

Bug found and fixed during testing: the cyclic-Jacobi eigenvector update was mixing eigenvector
rows instead of columns (`V'` must be `V·M`), which left `V^T M V` non-diagonal and broke polar
rotations for symmetric PSD covariances; fixed in `reference.rs` and `skin_transfer.wgsl`.
Jacobi convergence tolerance also made relative to `trace` (absolute 1e-10 was too coarse for
small covariances). Both CPU+WGSL now pass the tests above.

### 3. Not done / limits

* No main-crate `cargo check` was run (module not included → would require touching
  `anatomy/mod.rs`/lib.rs, out of write scope). The standalone compile exercises the same
  source files against `bytemuck`.
* No GPU dispatch, no GPU timing/benchmarks: §7 gates in `04-skin.md` are **proposed,
  unmeasured**.
* No integration into `UnifiedPipeline`, bind group creation, or material shader.
* DDM `Omega` precompute has no GPU path and is CPU-only; memory `N·J·48 B`.
* Known limitations (boundaries/rank-deficient covariances, twist, partial-mask collision
  dilution, heuristic strain→wrinkle weights, shading-only pore parallax, no SSS solver)
  listed in `04-skin.md §8`.

## Integration notes for the lead

1. Add `pub mod skin;` to `crates/foreplay-render/src/anatomy/mod.rs` (file currently does not
   exist in the tree — another agent is creating `anatomy/`; the module is self-contained and
   only depends on `bytemuck` + `std`). No new Cargo features/dependencies required.
2. The canonical `AnatomyAssetSoA` adapter should expose per skin mesh: `skin_rest_positions`,
   `skin_triangles`, `skin_raw` (coarse positions), and per-frame `substrate_pos` /
   `substrate_normal` for each skin vertex. `SkinBindVertex` is the suggested 48-byte bind
   record; the compute passes only read the precomputed records in `types.rs`.
3. Bind-group layouts: exactly the bindings listed in `04-skin.md §2.4` (Delta Mush group 0
   has 10 entries, group 1 has 6; slide group 0 has 12; strain group 0 has 10; the fragment
   shader has 7). All use `@workgroup_size(64)` except the fragment shader. Ping-pong buffers:
   smoothing `dm_src`/`dm_dst` K times; slide state in/out swapped each frame.
4. Quaternion dependency: `cs_skin_strain` reads `rotations` produced by `cs_skin_dm_apply`
   (or `cs_skin_ddm_eval`). If Delta Mush is disabled, run `cs_skin_dm_apply` with mask flags
   off (or identity) to keep rotations populated.
5. SSS: feed `SkinSssSpec` into the existing `SssProfile::from_variances` +
   `SubsurfaceScatteringConfig` and per-material `sss_strength` / `sss_profile_index`; do not
   add another solver. `sss.rs` imports nothing from the crate.
6. The fragment helper expects inter-stage `principal`, `blend`, `restline`, and
   `view_dir_tangent`; rename/relocate its group(0) bindings if they collide in your material
   shader. Texture maps: RGB UNORM tangent-space normal (+Y up), height map `.r`.
7. Repro validation: recreate the `/tmp/skin_validate` crate with the same `#[path]` include
   and `bytemuck`/`naga 30.0.2` offline deps, or just add `pub mod skin;` and run `cargo
   test -p foreplay-render skin:: --lib` once integrated.

## Key docs pointers

* `docs/genny/04-skin.md` — math, pass order, layouts, falloff/limits, tensor→wrinkle derivation,
  SSS table, performance gates (unmeasured), limitations, citations/URLs.
* Module doc in `crates/foreplay-render/src/anatomy/skin/mod.rs` — module map + pass diagram.
