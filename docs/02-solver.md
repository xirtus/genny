# 02 — Anatomy GPU compute core (VBD + stable Neo-Hookean + Hill fiber)

Status: **implemented, naga-validated, CPU-oracle tested; no GPU execution or timing measured yet.**
Owner: Subagent 2 (solver-architect). Code: `crates/foreplay-render/src/anatomy/` (contract v1).
This is a real-time character deformation proxy — **not** a medical or clinical simulator.
No parameter set here is calibrated to a person; all constants are art-directable SI numbers.

## 1. Sources

| purpose | reference |
|---|---|
| VBD | Anka He Chen, Ziheng Liu, Yin Yang, Cem Yuksel. *Vertex Block Descent.* ACM Trans. Graph. 43(4), Article 116, SIGGRAPH 2024. DOI 10.1145/3658179. Local system: Eq. (7)–(9); analytic 3×3 solve / rank-deficient skip §3.2; vertex colouring §5. |
| stable Neo-Hookean | Breannan Smith, Fernando de Goes, Theodore Kim. *Stable Neo-Hookean Flesh Simulation.* ACM Trans. Graph. 37(2), Article 12, 2018. Energy Eq. (14), PK1 Eq. (18), Hessian Eq. (41) [our diagonal-block coefficient is 2μ, verified by finite difference]. |
| XPBD (synthesis role only) | Miles Macklin, Matthias Müller, Nuttapong Chentanez. *XPBD: Position-Based Simulation of Compliant Constrained Dynamics.* MIG 2016. Our per-substep "frozen tension" lag and compliance interpretation follow XPBD's `α̃ = α/h²` view; actual solve is VBD, not XPBD. |
| Hill muscle | A. V. Hill (1938) force–velocity hyperbola; Felix E. Zajac. *Muscle and tendon: properties, models, scaling, and application to biomechanics and motor control.* Crit. Rev. Biomed. Eng. 17(4), 1989; D. G. Thelen. *Adjustment of muscle mechanics model parameters to simulate dynamic contractions in older adults.* J. Biomech. Eng. 125(1), 2003 (Gaussian force–length). |
| anisotropic active fiber | Referenced phenomenology: Blemker & Delp 2005 (3-D muscle, fibre families) / Johansson et al. 2000 constitutive skeleton; the code here is an original reduced-order synthesis, not a copy of any implementation. |

All equations and constants below are our own written derivation; no code was imported.

## 2. Math

Notation: `F = Ds Dm⁻¹` (3×3, column-major), `Ds = [x1−x0, x2−x0, x3−x0]`,
`Dm` the same from bind-pose `X`, `J = det F`, `I_C = tr(FᵀF)`, `cof F = [f1×f2, f2×f0, f0×f1]`.
Shape-gradient vectors: `d_k = ∂F/∂x_k`; `d_1..d_3` are rows 1..3 of `Dm⁻¹`
(= WGSL columns 0..2), `d_0 = −(d_1+d_2+d_3)`.

### 2.1 Stable Neo-Hookean (per tet, times rest volume w0 = |det Dm|/6)

```
alpha = 1 + mu/lambda − mu/(4 lambda)
Psi(F) = mu/2 (I_C − 3) + lambda/2 (J − alpha)^2 − mu/2 ln(I_C + 1)
P(F)   = mu (1 − 1/(I_C+1)) F + lambda (J − alpha) cof(F)
```

No `ln J` and no inverse in P, so energy is finite at/below inversion (`J ≤ 0`). The
`ln(I_C+1)` origin barrier keeps Ψ coercive as singular values → 0.
`I_C+1 ≥ 1` always and `1 − 1/(I_C+1) ≥ 0` always.

Gradient and **diagonal VBD block** (only these are needed by VBD):

```
grad_k = ∂Ψ/∂x_k = P d_k
H_k    = mu (1 − 1/(I_C+1)) |d_k|^2 I
       + 2 mu/(I_C+1)^2 (F d_k)(F d_k)^T
       + lambda (cof F d_k)(cof F d_k)^T
```

`H_k` is PSD for every F (sum of PSD rank-1 / identity terms).  The
`lambda (J−alpha) ∂²J/∂F²` term of the full Hessian is **zero on a diagonal
vertex block** because J is affine in each vertex position — verified numerically
(`tests::tet_oracle_gradient_and_block_hessian_match_finite_differences`).
Cross-vertex blocks are never formed: VBD only needs the 3×3 diagonal block.

### 2.2 Anisotropic Hill-type fiber

Per tet: reference unit fiber `a` (`TetData.fiber_gain.xyz`), gain `g` (`fibers.w` ×
`GroupState.activation_gain`), `lam = |F a|`, `ac = F a / lam`.

```
f_L(lam)    = exp(−((lam − 1)/w)^2)                          (Thelen 2003)
shortening  s = −lam_dot / v_max :  f_V = n0 (1 − s)/(s + n0)  (Hill hyperbola; 0 at s=1)
lengthening lam_dot > 0          :  f_V = min(1 + (ecc − 1) lam_dot/v_max, ecc)
T_act       = sigma_max * act * g * f_L * f_V     (>= 0, nominal stress)
passive     = k_p * max(lam − 1, 0)                (tension-only)
tau         = T_act + passive
Psi_f       = T_act * lam + (k_p/2) max(lam−1,0)^2
dPsi_f/dx_k = tau * ac * (a · d_k)
H_k,fiber   = (tau / lam) * (a · d_k)^2 * (I − ac ac^T)     (rank-2 PSD, tau ≥ 0)
```

Implementation detail: `T_act` is evaluated once per substep in the `tension`
pass (using `lam_dot = (lam(x~) − lam(x_n))/h`) and **held frozen** during the
substep's VBD sweeps. The force/Hessian above are exactly the gradient/diagonal
Hessian of `tau lam` with frozen tau, so they are consistent with the energy
reported by the diagnostic `energy` entry point. This is the "XPBD-style lagged
multiplier" view: no derivative of f_L or f_V enters the Hessian, which keeps
`H_k` PSD. It is a deliberate quasi-Newton simplification; the price is at most
one substep of force-lag.

Active stress is **nominal** (force per reference cross-section) along the
reference fiber pulled into the current frame. With `lambda` large (near
incompressibility) the matrix resists the lateral compression and the tet
bulges: radial stretch ~ `lam^-1/2` for a homogeneous uniaxial block (the crowd
capsule uses exactly this closed form). `lambda/mu` = 50–200 gives visible
bulge; default authoring guidance: `mu` 1–20 kPa-ish art units, `lambda` 20×–100× `mu`.

### 2.3 Activation dynamics

```
da/dt = (u − a)/tau(u),  tau = tau_act if u > a else tau_deact
a ← clamp(u + (a − u) exp(−h/tau), 0, 1)    (exact exponential step; u = activation_target)
```

With `group_flags::ACTIVATION_DRIVEN` clear the host owns `active_strain`
(manual drive, e.g. baked animation curves). Values are clamped to [0,1].

### 2.4 VBD incremental step (per substep h = dt / substeps)

```
x~_i = x_i + h v_i + h^2 g                         (predict, previous = x_n)
G_i(x) = m_i/(2h^2) ||x_i − x~_i||^2 + sum_{tet∋i} w0 Psi_tet(x)
H_i = m_i/h^2 I + sum_t w0 H_{i,t} + (soft pin) k_pin w I
f_i = −m_i/h^2 (x_i − x~_i) − sum_t w0 P_t d_{t,k} − (soft pin) k_pin w (x_i − goal)
Δx_i = omega * H_i^{-1} f_i ;  skip vertex if |det H_i| <= det_guard
```

Dispatches run one colour at a time in ascending colour order (Gauss–Seidel);
vertices inside a colour are independent because no tet has two vertices of
that colour. `v ← (x − x_n)/h`, optionally `v *= exp(−velocity_damping h)`;
`output_written_positions[i] = (x,1)`.

Hard pins (`weight >= 1.0`) are Dirichlet: `predict` snaps the vertex to
`bone_matrix · rest_position` (or rest_position for bone = NO_PIN) and
`vbd_block` returns without touching it. Soft pins (`0<weight<1`) are springs of
stiffness `pin_stiffness * weight`. Pins are driven by 3×4 affine bone
matrices (`BoneAffine`, world-from-bind).

### 2.5 Crowd analytical capsule (LOD)

Homogeneous incompressible uniaxial fiber block, `F = diag(lam, lam^-1/2, lam^-1/2)`:

```
mu (lam − lam^-2) + sigma_max act f_L(lam) = 0   (damped Newton, default 6 iters, clamp [0.25, 1])
bulge = lam^-0.5 (radial_gain) ; radius = rest_radius * bulge
```

Endpoints: `q0 = bone[pb] · rest_p0`, `q1 = bone[db] · rest_p1` (bone-driven).
Optional `capsule_flags::SHORTEN_DISTAL` moves the distal endpoint along the
bone-driven axis to `q0 + dir * rest_len * lam`; default leaves it on the bone.
No `f_V` term (isometric assumption) and no coupling to the tet solve.
This is strictly a render LOD proxy: **never a collision or contact constraint**.

## 3. Buffer contract (v1)

Rust `contract.rs` is the source of truth; `tests::wgsl_struct_layouts_match_rust`
compares every struct size/offset with naga's WGSL layouter.

| record | B | fields / layout |
|---|---|---|
| `VertexState` | 96 | pos@0, predicted@16, previous@32, velocity@48, rest_position@64 (vec4 each), mass@80, pin@84, flags@88, pad@92 |
| `TetData` | 96 | verts vec4<u32>@0, inv_rest mat3x3<f32>@16 (48 B, columns padded 16), fiber_gain@64 (xyz unit ref fiber, w gain), group@80, volume@84, pad |
| `TetScratch` | 16 | tension, active_tension, lambda, energy |
| `GroupState` | 64 | mu, lambda, sigma_max, v_max, f_l_width, vmax_ratio, eccentric, passive_fiber_k, tau_act, tau_deact, activation_gain, flags, active_strain@48, activation_target@52, pad×2 |
| `BoneAffine` | 48 | rows r0,r1,r2 (vec4; xyz linear + w translation) |
| `SolverParams` | 96 | gravity_and_dt, timing, counts, counts2, misc, runtime (six vec4) |
| `PinRecord` | 16 | vertex, bone, weight, pad (CPU only; packed into index buffer as 2 u32) |
| `CrowdCapsule` | 64 | p0 (xyz, rest radius), p1 (xyz, gain), bones (prox, dist, group, flags), extras (radial gain, min stretch, 0, 0) |
| `CrowdCapsuleOut` | 48 | p0 (xyz, radius), p1 (xyz, posed stretch), info (act, tension, lam_eq, bulge) |

`SolverParams` component meaning:

* `gravity_and_dt` = gx,gy,gz, frame dt
* `timing` = h, 1/h, pin_stiffness, velocity_damping
* `counts` = V, T, G, C (colors)
* `counts2` = P (pins), sweeps, substeps, frame flags (`bit0` = energy diagnostic)
* `misc` = det_guard, relaxation omega, fiber lambda floor, reserved
* `runtime` = capsule_count, capsule_iterations, **color_index**, reserved

`indices: array<u32>` regions (`IndexLayout`):

```
[0, V+1)          vertex_tet_offsets   (CSR offsets)
[V+1, V+1+4T)     vertex_tets          (CSR tet ids)
[.., +C+1)        color_offsets
[.., +V)          color_vertices       (vertex ids grouped by colour)
[.., +2P)         pin words            (bone, weight.to_bits) per pin, same order as pins[]
```

### Bind groups (hero, `anatomy_vbd.wgsl`)

| binding | resource | kind |
|---|---|---|
| 0 | `SolverParams` uniform, **dynamic offset** | uniform, 96 B |
| 1 | `vertices` | storage rw, V×96 B |
| 2 | `tets` | storage ro, T×96 B |
| 3 | `tet_scratch` | storage rw, T×16 B |
| 4 | `indices` | storage ro, `IndexLayout::total_words`×u32 |
| 5 | `groups` | storage rw, G×64 B |
| 6 | `bones` | storage ro, B×48 B |
| 7 | `output_written_positions` | storage rw, V×vec4 |

7 storage buffers + 1 uniform = inside the WebGPU default
`max_storage_buffers_per_shader_stage = 8`. No other bind groups. No atomics,
no subgroups, no f16, no extensions.

Dynamic offset: the uniform buffer holds `1 + C` copies of `SolverParams` at
stride `align_up(96, device.limits().min_uniform_buffer_offset_alignment)`;
slot 0 = base params, slot `1+color` = same params with `runtime.z = color`.
`set_bind_group(0, &bg, &[offset])` selects the colour.

Crowd bind group: 0 uniform `SolverParams` (no dynamic offset), 1 `groups` rw,
2 `bones` ro, 3 `crowd_in` ro, 4 `crowd_out` rw. Four entry points share the
same layout (`activate`, `crowd_capsules`).

### Mapping from the canonical `foreplay-anatomy` SoA (ABI v1)

`AnatomyAsset` SoA (header + 30 descriptors; `rest_positions` `[f32;4]`,
`tetrahedra` `[u32;4]`, `tet_positions`, `tet_inv_rest` `[f32;12]` row-major
3×4, `tet_groups`, `muscle_fibers`, `fiber_directions`, `bones`,
`bone_rest_matrices`/`inverse_bind`, `pins` 48 B):

* `rest_positions[i] = asset.rest_positions()[i]`.
* `tets[t] = asset.tetrahedra()[t]` (tetrahedra index `tet_positions`).
* `fibers[t]`: xyz = normalized fiber direction for that tet's muscle group
  (from `fiber_directions` / `muscle_fibers`), w = activation gain (default 1).
* `tet_group[t] = asset.tet_groups()[t]` (0..16 tissue ids → map to a solver
  group index; the solver has G groups not 17; e.g. G = 17 or G = number of
  muscle groups).
* `tet_inv_rest[t]`: convert the asset's row-major 3×4 (rows l1,l2,l3 are
  `∇w_{1..3}` of the barycentric map, l0 = 1−l1−l2−l3) to the solver's 48-byte
  form, which the WGSL shader consumes as the true column-major `Dm⁻¹`:
  `tet_inv_rest[c][r] = asset_row_{r+1}[c]` — i.e. transpose the 3×3 linear
  part.  The affine translation (`-A·x0`) is not uploaded.  Lane 3 = 0.
  **Lead integration correction (2026-12-21):** the earlier wording "column c =
  row l_{c+1}" was the transpose and was caught by the
  `inverse_rest_mapping_roundtrips_asset_affine` bridge test; the implemented
  mapping is in `crates/foreplay-render/src/anatomy/asset_bridge.rs`.
  `tet_volume[t] = |det Dm|/6` (derive from `tet_positions`; the asset's l-rows
  give `Dm⁻¹` so `det(Dm⁻¹) = det(l1..l3)` and `w0 = 1/(6|det|)`).
* `vertex_mass`: lump `ρ_group * tet_volume / 4` per tet (use
  `math::lumped_vertex_mass`). The asset has no density — pick a density per
  group (e.g. 1000 kg/m³).
* `bones`: `BoneAffine::from_rows(row-major 3 affine rows of inverse_bind * current_bone_world)`.
  Each frame the host recomputes the world-from-bind affine per bone and calls
  `write_bones`.
* `pins`: use the lead's `asset_bridge::build_anatomy_bridge`; it is the one
  supported mapping.  Asset pins index muscle-loft vertices and **cannot** be
  copied into tet-vertex indices.  The bridge snaps the 172 source pins to 96
  unique tissue-cage vertices, adds 7 nearest-bone coverage anchors (so every
  tissue cell has ≥4 hard anchors), then adds 496 soft skeletal tethers with
  weight 0.001.  Result for the default asset: 599 pins, 103 hard (`weight=1`)
  and 496 soft.  This was tuned on the GPU probe; without the soft tethers the
  head cell sags about 0.53 m in 2 s.
* `groups`: fill `GroupState` (mu/lambda/fibre Hill params, flags,
  `active_strain`, `activation_target`); `group_flags` bits: 1 = integrate
  activation, 2 = active fiber, 4 = passive fiber.  The bridge uses 17 tissue
  groups, `mu=1200`, `lambda=180000`, `sigma_max=32000`,
  `passive_fiber_k=3000`, and all three integration bits.

The asset's `skin_bindings` barycentric coordinates can be negative; the solver
does not use them (only tet + bone transforms), so no assumption is made.

## 4. Pass order, dispatch and workgroups (hero)

All entry points: `@workgroup_size(64)`, 1D dispatch. `n = ceil(count/64)`.

Per frame: for `substep in 0..substeps` (defaults: Hero 2, Reduced 1):

1. `predict` — V — (sets previous=x, predicted=x~, hard-pin snap)
2. `activate` — G
3. `tension` — T — computes and freezes `TetScratch.tension` for all tets
4. `vbd_block` — for **sweep in 0..sweeps** (Hero 2, Reduced 1), for **colour
   c = 0..C in ascending order** — dispatch `ceil(n_c/64)` with dynamic
   uniform offset `(1+c)*stride`. C ≈ 5–9 for a tet mesh (K4 needs ≥4).
5. `finalize` — V — velocity from (x−x_prev)/h, write `output_written_positions`
6. after the last substep, if `frame_flags::ENERGY_DIAGNOSTIC`: `energy` — T

One compute pass holds all dispatches of the frame (same bind group). There is
**no global barrier** between dispatches inside a pass; wgpu guarantees
storage-buffer visibility between dispatches inside a pass (each dispatch is a
synchronisation point), which is what the colour-ordered Gauss–Seidel requires.
No atomics are used anywhere; every write targets a unique vertex or tet.
All dynamic state is per-block: `vertices`. Dispatches never write overlapping
vertices within a colour; colours never run concurrently.

Memory (per hero body): vertices 96 V; tets 96 T; tet_scratch 16 T; indices
`(2V + 2 + 4T + C + 2P) * 4` B; groups 64 G; bones 48 B; output 16 V; params
`(1+C) * stride` (stride = 256 typically). No per-frame allocation: buffers
and pipelines are created once in `AnatomySolver::new`; `encode_frame` only
writes the uniform copies.

LOD schedule (`AnatomySchedule{substeps, sweeps, capsule_iterations}`):

| tier | schedule | solve | host heuristic (`AnatomyLod::from_projected_height`) |
|---|---|---|---|
| Hero | 2 substeps, 2 sweeps | full VBD | projected height ≥ 20% viewport |
| Reduced | 1, 1 | same solver, fewer sweeps | 5%–20% |
| Crowd | 1 substep, 6 Newton iters | analytical capsule only | < 5% |

The heuristic is only a default; a host may choose per instance (distance,
importance, budget). Crowd runs `CrowdCapsuleSolver::encode_frame`:
`activate` (G) → `crowd_capsules` (N) repeated `substeps` times with h = dt/substeps.

## 5. Stability assumptions / limits

* `mu > 0`, `lambda > 0`, `f_l_width > 0`, `v_max > 0`; validated in
  `AnatomyMesh::validate`. `sigma_max`, `passive_fiber_k` ≥ 0.
* `determinant_guard` (default 1e-12): a vertex whose block determinant is
  below guard is skipped for that sweep (VBD §3.2). Inertia `m/h² I` keeps the
  block non-singular provided `dt` is finite; `substeps` keep `h` small.
* VBD assumes `M/h²` is positive; every vertex must have `vertex_mass > 0`.
  No global SPD requirement is placed on the assembled Hessian (VBD does not
  need it); diagonal blocks are PSD by construction.
* `alpha` uses `lambda`; extremely small lambda is rejected by validation.
* Fiber Hessian floor: `lam = max(|F a|, fiber_lambda_floor)`.
* Hard pins are Dirichlet and updated only in `predict`; soft pins use implicit
  spring `k_pin w` added to diagonal H and gradient.
* The tension lag (one substep) and the omitted `∂f_L/∂λ`, `∂f_V/∂λ̇` terms are
  deliberate stability/consistency trade-offs; with `substeps ≥ 2` and
  `dt ≤ 1/60` they are small. Very high `sigma_max` or very stiff `tau<0`
  could still make active motion step-limited; not tested on GPU.
* Crowd Newton: damped, clamped `[min_stretch, 1]`, `min_stretch` default 0.25;
  `act = 0` returns `lam = 1` exactly. If Newton is non-finite the loop clamps
  (no NaN contract was GPU-tested; fuzzing is pending).
* Gravity is `[0,-9.81,0]` by default (Y up as in the canonical asset); the
  solver itself is orientation agnostic.
* Units: SI (m, s, kg, Pa). No real anatomical calibration claimed.

## 6. Benchmark protocol (TARGETS — not measured)

Hardware: record GPU, driver, backend, OS. Scene: 1 hero body with 2k–10k
vertices / 5k–25k tets, ~8 colours, `AnatomySchedule::HERO`; crowd 500–2000
capsules. Timestamp queries around the compute pass only (exclude upload /
readback), 300 warmup frames, report median + p95 + min over 600 frames.
Also record `substeps`, `sweeps`, colour count, vertex/tet/capsule counts,
and (for sanity) `energy` per frame. Compare against CPU oracle energy change
per substep to verify descent.

**TARGET budgets (labels: TARGET, unverified):**

* Hero VBD compute < **1.5 ms** per frame at the reference scene.
* Crowd capsules < **0.15 ms** per frame for the reference crowd count.

These are aspirational product budgets. The current commit has **no timing
measurement** (no device runtime test was executed; only naga validation and
CPU math tests were run in this environment). Do not quote them as measured.

## 7. Validation performed (see report for exact commands)

* `wgsl_sources_parse_and_validate_with_naga`: both WGSL files parse and
  validate with naga 30.0.2, `ValidationFlags::all()`, `Capabilities::empty()`.
* `wgsl_struct_layouts_match_rust`: naga layouter sizes/offsets equal the Rust
  `#[repr(C)]` Pod records for every struct above.
* `tet_oracle_gradient_and_block_hessian_match_finite_differences`: f32 central
  differences agree with the analytic gradient and diagonal-block Hessian.
* PSD of diagonal blocks under large deformation, fibre-only check, rest stress
  zero, Hill curve values, activation step, capsule equilibrium residual,
  4-colouring on a K4-containing cube mesh, CSR/index packing, validation
  rejection.
* Not yet run: real `wgpu::Device` pipeline creation / dispatch / readback,
  timestamps, browser/downlevel-target check, multi-frame visual test.
