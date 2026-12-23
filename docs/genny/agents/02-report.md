# 02 — Anatomy GPU compute core: final report (Subagent 2)

Mode: **ENGINE R&D**. Scope: new files only, no commits, no changes to
`lib.rs`, `Cargo.toml`, `Cargo.lock`, or the pre-existing `anatomy/skin/` tree.
Status: **code + WGSL + CPU tests landed and passing; no GPU device run.**

## Files (all new)

| file | lines | contents |
|---|---:|---|
| `crates/foreplay-render/src/anatomy/mod.rs` | 100 | module docs, exports, `ANATOMY_WGSL_*`, `AnatomyError` |
| `crates/foreplay-render/src/anatomy/contract.rs` | 592 | versioned `#[repr(C)] Pod` records + `AnatomyMesh` + `validate()` |
| `crates/foreplay-render/src/anatomy/math.rs` | 652 | CPU oracle: stable Neo-Hookean, fiber, Hill, capsule, mat3 |
| `crates/foreplay-render/src/anatomy/color.rs` | 344 | CSR adjacency, greedy colouring, index packing, LOD schedules |
| `crates/foreplay-render/src/anatomy/solver.rs` | 747 | `AnatomySolver` + `CrowdCapsuleSolver` wgpu 30 integration |
| `crates/foreplay-render/src/anatomy/tests.rs` | 427 | unit tests (naga, layouts, finite differences, colouring, …) |
| `crates/foreplay-render/src/anatomy/wgsl/anatomy_vbd.wgsl` | 445 | `predict, activate, tension, vbd_block, finalize, energy` |
| `crates/foreplay-render/src/anatomy/wgsl/anatomy_crowd.wgsl` | 151 | `activate, crowd_capsules` |
| `docs/genny/02-solver.md` | — | equations, citations, layouts, dispatch plan, TARGET budgets |

`anatomy/skin/` existed before this task (agent 4); **not touched, not declared**
by my `mod.rs` — lead should add `pub mod skin;` there (or merge the two mod
files) when wiring.

## API (contract v1, `ANATOMY_CONTRACT_VERSION = 1`)

* `AnatomyMesh { rest_positions, tets, tet_inv_rest, tet_group, tet_volume, fibers, vertex_mass, groups, pins, bones }`
  + `validate()`.
* `AnatomySolver::new(&device, &mesh, &AnatomySolverConfig::default())`
  → records `AnatomyCounts` (V/T/G/C/P) and builds every buffer/pipeline once.
  * `encode_frame(&mut encoder, &queue, &AnatomyFrame::new(dt))` (Hero default
    = 2 substeps × 2 sweeps; `AnatomyFrame::with_schedule(...)`,
    `with_energy_diagnostic()`).
  * `write_bones`, `write_activation_targets`, `write_active_strains`,
    `reset_to_rest`, `read_positions / read_vertices / read_tet_scratch / read_groups`.
  * buffer accessors: `output_positions_buffer()` (V × `vec4<f32>`),
    `vertices_buffer()`, `tets_buffer()`, `indices_buffer()`.
* `CrowdCapsuleSolver::new(&device, &groups, &bones, &capsules, &CrowdSolverConfig::default())`,
  `encode_frame(...)`, `write_bones`, `write_activation_targets`, `read_outputs`.
* `AnatomySchedule::{HERO, REDUCED, CROWD}`, `AnatomyLod::from_projected_height(fraction)`,
  `greedy_color_vertices`, `vertex_tet_csr`, `pack_index_words`, `validate_coloring`.
* `math::{stable Neo-Hookean / tet_oracle / hill_force_length / hill_force_velocity /
  activation_step / fiber_tension / capsule_equilibrium_stretch / capsule_oracle /
  rest_inverse_shape / lumped_vertex_mass / deformation_gradient}`.
* Flags: `group_flags::{ACTIVATION_DRIVEN=1, ACTIVE_FIBER=2, PASSIVE_FIBER=4}`,
  `frame_flags::ENERGY_DIAGNOSTIC=1`, `capsule_flags::SHORTEN_DISTAL=1`.

### Hero bind group (7 storage + 1 uniform, inside the WebGPU default budget of 8)

0 `SolverParams` uniform (**dynamic offset** = colour slot, 96 B);
1 `vertices` rw; 2 `tets` ro; 3 `tet_scratch` rw; 4 `indices` ro (CSR
vertex→tet, colour CSR, pins); 5 `groups` rw; 6 `bones` ro; 7
`output_written_positions` rw. Uniform buffer has `1 + C` copies at
`align_up(96, min_uniform_buffer_offset_alignment)` stride, `runtime.z = colour`.
Crowd bind group: uniform, groups, bones, crowd_in, crowd_out.

Pass order per substep: **predict → activate → tension → (vbd_block over
colours ascending × sweeps) → finalize**; optional `energy` after the last
substep. Workgroup 64, 1D dispatch, no atomics/subgroups/f16/extensions.
No per-frame buffer allocation (`encode_frame` only writes uniform copies).

### Math (details in 02-solver.md)

* `Psi = mu/2(I_C−3) + lambda/2(J−alpha)^2 − mu/2 ln(I_C+1)`, `alpha = 1 + mu/lambda − mu/(4lambda)`.
* `P = mu(1 − 1/(I_C+1))F + lambda(J−alpha)cof F`.
* Diagonal VBD block `H_k = mu(1−1/(I_C+1))|d_k|² I + 2mu/(I_C+1)²(Fd_k)(Fd_k)^T + lambda(cof F d_k)(cof F d_k)^T`
  (the `d²J/dF²` volume-Hessian term vanishes on a diagonal vertex block).
* Fiber: `T_act = sigma_max·act·gain·f_L(lam)·f_V(lam_dot)` frozen once per
  substep; `grad_f = tau·ac·(a·d_k)`, `H_f = (tau/lam)(a·d_k)²(I − ac acᵀ)`
  (PSD). Near-incompressibility (`lambda ≫ mu`) gives the radial bulge.
* VBD: local 3×3 Newton, `H_i = m_i/h² I + Σ w0 H_k [+ soft pin]`,
  `f_i = −m_i/h²(x−x~) − Σ w0 P d_k [− pin]`; skip if `|det| ≤ guard`;
  relaxation omega; graph-coloured Gauss–Seidel; hard pins Dirichlet via
  bone-matrix snapping in `predict`; soft pins springs.
* Activation: exact exponential step, `tau_act` / `tau_deact`.
* Crowd: incompressible uniaxial `mu(lam−lam^-2) + sigma_max·act·f_L(lam)=0`
  by damped Newton, `radius *= lam^(-0.5·radial_gain)`; optional distal
  shortening; endpoints follow bones. LOD proxy only.

## Validation — exact commands and results

Harness at `/tmp/anatomy_harness` (a private scratch crate, **not in the repo**):
`Cargo.toml` deps `wgpu = "30.0.2"`, `bytemuck = "1.25.2"` (derive); `src/lib.rs`
= `pub mod anatomy;`; `src/anatomy` is a symlink to the real source directory.
(Using the workspace's Cargo.lock version when wired.)

```
cd /tmp/anatomy_harness
cargo check                 -> Finished `dev` profile, 0 warnings, 0 errors
cargo test                  -> lib: 12 passed; 0 failed; 0 ignored (0.04 s)
                               doctest: 0 passed (example is a ```text block)
```

Tests passed (all in `anatomy::tests` / `anatomy::color::unit_checks`):

1. `wgsl_sources_parse_and_validate_with_naga` — both WGSL files parse and pass
   `Validator::new(ValidationFlags::all(), Capabilities::empty())`; entry-point
   lists asserted.
2. `wgsl_struct_layouts_match_rust` — naga `proc::Layouter` sizes/offsets equal
   Rust `size_of` / `offset_of` for VertexState/TetData/TetScratch/GroupState/
   BoneAffine/SolverParams/CrowdCapsule/CrowdCapsuleOut (96/96/16/64/48/96/64/48 B).
3. `tet_oracle_gradient_and_block_hessian_match_finite_differences` — analytic
   gradient & diagonal block Hessian vs central differences (with consistent
   frozen fiber tension).
4. `fiber_block_hessian_and_force_match_oracle`.
5. `vertex_block_hessians_are_psd_under_large_deformation`.
6. `stable_neo_hookean_rest_is_stress_free` (P(I)=0).
7. `rest_inverse_shape_roundtrip` (F=I at rest, volume, Dm·Dm⁻¹=I, degenerate → None).
8. `greedy_coloring_and_csr_are_consistent_on_a_cube` (6-tet cube, ≥4 colours,
   proper colouring, CSR lengths, index-word regions/pin bits).
9. `hill_curves_and_activation_match_documented_values` (f_L(1)=1, f_V(0)=1,
   f_V(−v_max)=0, eccentric cap, exponential activation, flag gating).
10. `capsule_equilibrium_is_a_root_and_zero_activation_is_neutral` (residual
    < 5e-3, lam=1 at act=0, bulge = lam^-1/2).
11. `mesh_validation_rejects_bad_inputs_and_accepts_a_minimal_mesh`.
12. `schedule_sanitize_is_non_zero`.

Failures encountered and fixed (honest log): WGSL `active` is a reserved word
→ renamed `t_active` (`target` → `pin_goal`); finite-difference test initially
had the perturbation direction transposed (e→i⊗d) and inconsistent frozen
tension → fixed test, formula unchanged; PSD / layout / colour / activation
tests passed first or after those fixes. Earlier `cargo check` warnings for
unused buffer fields were cleared by adding buffer accessors. No test failures
remain.

**Not run / not measured:** no real `wgpu::Device` was created in this
environment; pipeline creation, dispatch, readback and multi-frame behaviour
on a GPU are untested. No timestamps or benchmarks were taken. The
`< 1.5 ms` hero and `< 0.15 ms` crowd numbers in the design doc are
**TARGETS, not measurements**. An earlier exploratory attempt to fetch the
Smith et al. supplement via its old URL returned HTML (redirect); the paper
from `tkim.graphics` was used. No GPU device test was attempted and failed —
it simply was not run.

## Integration steps for the lead

1. In `crates/foreplay-render/src/lib.rs`: add `pub mod anatomy;`. In
   `anatomy/mod.rs` add `pub mod skin;` for the other agent's module (or merge
   mods); `skin/` is unchanged by me.
2. `cargo test -p foreplay-render anatomy` (or the whole package) — the same 12
   tests should run in-workspace; the module only depends on `wgpu`, `bytemuck`
   (both already foreplay-render deps). No `unsafe`.
3. Build `AnatomyMesh` from `foreplay-anatomy` ABI v1 (`AnatomyAsset`):
   * `rest_positions`, `tets` (`tetrahedra`), `tet_group` (`tet_groups`),
     `fibers` (xyz unit from `fiber_directions`/`muscle_fibers`, w gain),
     `groups` (17 tissue groups or muscle groups → `GroupState`), `bones`.
     **Pins require the lead's `asset_bridge`:** source pins index muscle
     lofts, not tissue-cage vertices.  The bridge snaps source pins to the
     cage, adds coverage anchors and soft skeletal tethers (default 599 total
     pins: 103 hard + 496 soft).  A direct `PinRecord` copy is invalid.
   * **`tet_inv_rest` conversion (corrected during lead integration)**: asset
     `tet_inv_rest: [f32;12]` is row-major 3×4 with rows l1,l2,l3 = ∇w and
     l0 = 1−l1−l2−l3. Our `TetInvRest` is column-major 3×3 padded to 16-byte
     columns, so `tet_inv_rest[c][r] = asset_row_{r+1}[c]` (transpose the
     3×3 linear part; lane 3=0).  The original note described the transpose;
     `asset_bridge::tests::inverse_rest_mapping_roundtrips_asset_affine`
     now locks the correct orientation against `rest_inverse_shape`.
   * `tet_volume = |det Dm| / 6` (or `1/(6|det(∇w)|)` from those rows),
     `vertex_mass = Σ_t 0.25 * density_g * volume_t` (`math::lumped_vertex_mass`;
     the asset has no density — pick per group).
   * bone transforms: world-from-bind affine rows per bone each frame via
     `BoneAffine::from_rows(...)`; call `write_bones` on pose change.
   * `SkinBindings` barycentric can be negative — not used by this solver.
4. Per frame: `solver.write_activation_targets(queue, &targets)` (or
   `write_active_strains` when flags bit 0 is clear); `solver.encode_frame(&mut
   encoder, queue, &AnatomyFrame::with_schedule(dt, AnatomySchedule::HERO))`;
   renderer consumes `solver.output_positions_buffer()` (V × vec4, xyz + w=1).
   `reset_to_rest` on respawn. For LOD < 0.05: `CrowdCapsuleSolver` with
   `AnatomySchedule::CROWD` (build capsules from asset `capsules`).
5. Optional diagnostics: `AnatomyFrame::with_energy_diagnostic()` then
   `read_tet_scratch` (sum `.energy`), and `read_positions`/`read_groups`.
6. GPU smoke test (TODO, not written): create adapter/device from an existing
   `WgpuRenderDevice`, build a one-tet `AnatomyMesh`, run one frame, assert
   finite output and `tension == 0` at rest; add timestamp queries per
   `docs/genny/02-solver.md` §6.

## Risks / limitations

* **No GPU runtime evidence.** wgpu binding layout/min_binding_size, dynamic
  offsets, pipeline entry point strings and dispatch ordering were written
  against wgpu 30.0.2's API but only type-checked, never created on a device.
  The colour pipeline depends on wgpu's dispatch-level storage visibility
  (documented ordering guarantee in one compute pass).
* Dynamic uniform offset slot count is `1 + C`; C from greedy colouring is
  data-dependent (typically 5–9, K4 lower bound 4). Buffer size = stride × (1+C).
* `determinant_guard` absolute threshold 1e-12 is unit-dependent (Pa·m etc.);
  adjust in `AnatomySolverConfig` for your scale.
* Lagged active tension (one substep) + omitted f_V/f_L derivatives are
  deliberate; strong active stress at large dt not GPU-stress-tested.
* Telemetry/timestamps not built into the solver; lead's frame graph should add
  them. TARGET budgets unverified.
* `CrowdSolverConfig::capsule_iterations` is currently unused (the schedule's
  `capsule_iterations` is authoritative) — API wart to clean up.
* No `unsafe`; all code is MPL-2.0-compatible new work; no third-party code
  copied (formulas re-derived from the cited papers).
