# 04 — High-resolution skin transfer: Delta Mush, tangential sliding, strain-driven surface detail

**Mode:** ENGINE R&D. **Status:** code + CPU reference + naga-validated WGSL landed in a new
module; **not yet integrated** into `anatomy/mod.rs`, `foreplay-render` lib.rs, or the unified
pipeline (lead owns wiring). **No GPU benchmark was run** — all performance numbers below are
*proposed gates*, not measurements. No medical or anatomical accuracy is claimed.

**Code authority:** `crates/foreplay-render/src/anatomy/skin/`

| file | role |
|---|---|
| `types.rs` | all `#[repr(C)] Pod + Zeroable` GPU records, flags, `SkinSssSpec` re-export |
| `precompute.rs` | asset-time CSR Laplacian, Delta Mush rest data, DDM `Omega` operator, strain-rest metric |
| `reference.rs` | CPU mirrors of every compute pass (test oracle)
| `sss.rs` | parameter contract for the **existing** screen-space SSS solver (no new solver) |
| `skin_transfer.wgsl` | `cs_skin_lap_smooth`, `cs_skin_dm_apply`, `cs_skin_ddm_eval` |
| `skin_slide.wgsl` | `cs_skin_slide`, `cs_skin_slide_reset` |
| `skin_surface.wgsl` | `cs_skin_strain` |
| `skin_surface_detail.wgsl` | `fs_skin_surface_detail` (3 wrinkle layers + pore parallax) |

WGSL is exposed as `SKIN_TRANSFER_WGSL`, `SKIN_SLIDE_WGSL`, `SKIN_SURFACE_WGSL`,
`SKIN_SURFACE_DETAIL_WGSL` and `SKIN_WGSL_MODULES` in `skin/mod.rs`.

---

## 1. Data-flow contract: what is precomputed, per-pass, output, unsupported

**Bold rule:** coarse muscle/fascia deformation (owned by other modules: LBS / KAN-fascia /
tet solver) produces `skin_raw[N]`; everything in this module is a *correction and
surface-detail layer* on top of it. It never re-solves the coarse body.

### 1.1 Precomputed data (asset time, static)

| data | record | bytes | notes |
|---|---|---|---|
| rest Laplacian CSR | `lap_offsets[N+1] u32`, `lap_neighbors[M] u32`, `lap_weights[M] f32` | `4N+8M+4` | row-normalised weights, `Σ_j w_ij = 1`; `M = 2E`; positive-part clamped cotangent or uniform; empty row for isolated vertex |
| Delta Mush per-vertex | `SkinDmVertex` | 64 | `rest_smoothed_mask` (smoothed rest + mask), `delta_local`, `frame_t`, `frame_b` |
| Direct Delta Mush operator | `DdmOmega` | 48 per (vertex, joint) | only for the direct path; `N·J·48 B` — 60k×64 = 184 MB |
| strain rest helper | `SkinStrainRest` | 32 | inverse rest tangent scatter `[i00,i01,i11,det]` + rest-line dir / gains |
| slide controls | `SkinSlideVertex` | 32 | limit, offset, mask, smoothness, friction, clearance |
| landmark proxies | `SkinLandmark` | 32 | tapered capsule `{a,ra},{b,rb}`; artist proxies, **not anatomy** |
| bind vertex (CPU adapter) | `SkinBindVertex` | 48 | rest pos/normal/tangent/UV for the vertex stage |

`precompute_delta_mush(rest, triangles, csr, params, masks) -> DeltaMushPrecomputed`:
K steps of `x' = (1−λ)x + λ·mean_neighbors(x)` on the rest mesh; smoothed-rest
area-weighted vertex normals; rest frame `t` = longest neighbour edge projected into the
tangent plane, `b = n × t` (`n = t × b` at runtime); `delta_local = F_rest^T (rest − rest_smooth)`.

`precompute_strain_rest(...)`: for each vertex `H_i = Σ_j w_ij [du_j;dv_j][du_j dv_j]`,
inverse `[i00,i01,i11,det]`; `det ≤ 0` marks an under-constrained vertex (shader falls back
to identity, wrinkle weights zero).

`precompute_direct_delta_mush(rest, csr, joint_weights, J, params) -> Vec<DdmOmega>`:
see §2.3. **CPU-only** (no GPU precompute entry point in this slice).

### 1.2 Per-frame inputs

| buffer | element | source |
|---|---|---|
| `skin_raw[N]` | `vec4` (xyz, w unused) | coarse stage (LBS / KAN fascia / tet solve) |
| `substrate_pos[N]`, `substrate_normal[N]` | `vec4` each | coarse substrate surface sampled at each skin vertex's Lagragian anchor (barycentric/tet bind owned by the anatomy asset) |
| `landmarks[L]` | `SkinLandmark` | deformed capsule endpoints/radii, updated by caller each frame |
| `ddm_joints[J]` | `mat4x4<f32>` column-major | rest→pose joint matrices (translation col 3) |
| `slide_state_in[N]` | `vec4` xyz = previous world slip, w = mask | previous frame's `state_out` |
| `dm_vertices[N]`, `strain_rest[N]`, `slide_vertex[N]` | static | §1.1 |

### 1.3 Per-frame outputs

`skin_smooth_final[N]` (vec4), `skin_dm_pos[N]` (vec4) + `skin_rotations[N]` (quat xyzw),
`skin_final_pos[N]` (vec4) + `slide_state_out[N]` (vec4), `SkinStrainTensor[N]` (64 B),
and the fragment detail normal `vec4(n_tbn.xyz, pore_height)`.

### 1.4 Explicitly unsupported inputs / out of scope

* LBS weight evaluation, muscle/fascia/tet solve, landmark rigid transform update.
* Volume/tet preservation, self-collision, two-way skin→substrate force, true plasticity.
* UV-seam welding / duplicated vertices (frames, strain and wrinkle direction are per-vertex
  topology values; a seam pair can disagree — author seam-consistent rest-line dirs or accept
  the seam), non-triangle faces (triangulate first), non-manifold/boundary rank-deficient
  local covariances (polar rotation can be ambiguous there; see §2.2).
* Pore **geometric** displacement: the pore path is a shading-space parallax + normal detail
  (see §5), no vertex displacement, no tessellation.
* Any medical/physiological validation, measured material constants, or claims that the
  parameters correspond to real tissue.
* Screen-space SSS solver itself (already live in `subsurface_taa.rs`); no second solver here.
* GPU precompute of the DDM `Omega` operator. The iterative Delta Mush path needs no such
  precompute.

---

## 2. Delta Mush (Le & Lewis 2019; original Delta Mush: Mancewicz et al. 2014)

### 2.1 Math

Let `r_i` be bind positions, `x_i` the coarse deformed positions.
Rest smoothing operator `S` = K Jacobi steps with row-normalised weights `w_ij` (λ=0.5, K≈10):

```
x_i^(t+1) = (1 − λ) x_i^(t) + λ Σ_j w_ij x_j^(t)
```

Precompute (once): `r̃ = S^K r`, rest frame `F_i = [t_i, b_i, n_i]` built from the
smoothed rest surface, delta `δ_i = F_i^T (r_i − r̃_i)`.

Per frame:
1. `x̃ = S^K x` (K ping-pong `cs_skin_lap_smooth` dispatches);
2. local rotation from the smoothed surface covariance
   `C_i = Σ_j w_ij (x̃_j − x̃_i)(r̃_j − r̃_i)^T`;
   `R_i = polar(C_i) = U V^T` from `C_i = U Σ V^T` with the reflection correction
   `diag(1,1,det(UV^T))` (nearest proper rotation, orthogonal Procrustes);
3. `y_i = x̃_i + R_i (t_i δ_ix + b_i δ_iy + n_i δ_iz)`;
4. optional `y_i = mix(raw_i, y_i, mask_i)` (`SKIN_DM_FLAG_USE_MASK`);
   optional `|y_i − raw_i| ≤ delta_clamp_m` safety clamp; invalid covariance → keep `raw_i`.

**GPU rotation extraction.** `cs_skin_dm_apply` computes `C^T C`, diagonalises it with 12
cyclic Jacobi sweeps (`jacobi_sym3`), sorts eigenvalues, forms `U` from `C v_k / σ_k`
(orthonormal complement for rank-deficient columns), applies the determinant fix and returns
`R = U V^T`; then `quat_from_mat3(R)` writes `skin_rotations` (identity fallback).
CPU mirror: `reference::polar_rotation_from_covariance`. The Jacobi solver caused the only
real algorithm bug found in this pass: updating eigenvector *rows* instead of *columns* left
`V^T M V` non-diagonal; fixed in both the Rust mirror and WGSL (regression: symmetric PSD
covariance → identity polar, rotation-recovery test).

**Bind-pose invariant.** `raw = r` ⇒ `x̃ = r̃` ⇒ `C_i` is symmetric PSD ⇒ `R_i = I` ⇒
`y_i = r̃_i + (r_i − r̃_i) = r_i` exactly (up to float rounding). With a rigid motion
`G`, the covariance is `R_G · C` and `R_i = R_G`, so `y = G r`. Tested on a cube and a
7×10 UV sphere; rank-deficient boundary/pole covariances are the known exception.

Complexity: `K·O(N+M)` neighbour adds + `O(N)` polar/apply per frame; no per-frame allocation
implied (buffers fit the existing pool).

### 2.2 Robustness notes

* `covariance_eps` (default `1e-10 m²`) gates the covariance Frobenius norm; `wsum > 1e-8`.
* `delta_clamp_m` (default 0 = off; typical 0.05 m) protects against spikes from bad coarse
  frames.
* Local rotations are temporally independent (no warm-start state) — deterministic.
* Boundary / duplicate UV poles can have rank-2 covariance. `polar` then fills the missing
  axis with an orthonormal complement (could pick either sign), so detail on those vertices
  is not guaranteed stationary. Prefer watertight meshes or paint mask 0 there.

### 2.3 Direct Delta Mush (Le & Lewis 2019) — validated mode and limits

`precompute_direct_delta_mush` implements the 2019 "operator `Omega`" formulation:

```
U_i = upper(v_i v_i^T), v_i = [x_i, 1]               (10 symmetric 4×4 entries)
Ψ_ij = smooth_κ^p( w_ij · U_i )                      (per-joint moment table)
W'_ij = smooth_λ^p( w_ij )                           (blended weight)
p_i = Σ_j top-right(Ψ_ij) / Σ_j bottom-right(Ψ_ij);  P_i = upper([p_i;1][p_i;1]^T)
Ω_ij = (1−α) Ψ_ij + α W'_ij P_i
runtime: Q_i = Σ_j M_j Ω_ij (4×4); Q_i /= Q_i[3][3];
S_i = Q3 − q_i p_i^T; R_i = polar(S_i); t_i = q_i − R_i p_i; out_i = R_i rest_i + t_i
```

`cs_skin_ddm_eval` is a single pass (no K smoothing); `DdmOmega` packs the 10 values as
`a=[00,01,02,03]`, `b=[11,12,13,22]`, `c=[23,33,0,0]`; `ddm_joints[j]` is column-major with
translation in column 3.

**Important divergence (documented, tested):** the paper's operator is the *implicit*
`(I + κL̄)^{-p}`; this slice uses explicit Jacobi smoothing `x ← (1−w)x + w·mean(x)` of the
per-joint tables. With `translation_kappa = 0.25` the rest pose drifts (measured maximum
0.1557 m on a 7×10 sphere) because the explicit filter can make `Q3 − q p^T` indefinite and
the polar factor then picks a 180° rotation. **Default `translation_kappa = 0.0`** (moment
tables unsmoothed) is the validated mode: rotation smoothing of `W'` stays enabled
(`rotation_lambda=0.5`, `iterations=20`, `translation_alpha=0.8`), and rest-pose + rigid
motion tests pass. Do not raise κ without reworking the precompute to the paper's implicit
solve. The iterative Delta Mush path is the recommended primary path for dense skin.

Memory: `N·J·48 B` (60k verts × 64 joints ≈ 184 MB). Direct path costs one compute pass;
smoothing path costs K+1.

### 2.4 Dispatch plan

| # | entry point | count | bind groups |
|---|---|---|---|
| 1 | `cs_skin_lap_smooth` | K × ceil(N/64) | group 0 with `dm_src`→`dm_dst` (ping-pong; first src = `skin_raw`, K swaps) |
| 2 | `cs_skin_dm_apply` | ceil(N/64) | group 0; `dm_src` = final smoothed, `dm_raw`, `dm_out`, `dm_rotations` |
| alt | `cs_skin_ddm_eval` | ceil(N/64) | group 1 only |

group 0 bindings (0..9): uniform `SkinDmParams`; `lap_offsets`, `lap_neighbors`, `lap_weights`;
`dm_vertices`; `dm_src`; `dm_dst` (read_write); `dm_raw`; `dm_out` (rw); `dm_rotations` (rw).
group 1 bindings (0..5): uniform `DdmParams`; `ddm_rest`; `ddm_omega`; `ddm_joints`;
`ddm_out` (rw); `ddm_rotations` (rw). Workgroup 64. A single bind-group layout per group
suffices; entry points ignore the bindings they do not use.

---

## 3. Skin sliding — Lagrangian-on-Lagrangian tangential glide

Original position-based model, *inspired by* SmplSkin-type tangential gliding; no upstream
code or equation was copied. Both skin and substrate are Lagrangian: the anatomy binding
defines, for each skin vertex, the substrate material point whose deformed position/normal
becomes `substrate_pos` / `substrate_normal`. At rest the anchor is the normal projection of
the skin vertex, `offset_m = dot(rest_skin − rest_substrate, rest_normal)`, so with zero slip
`substrate_pos + n·offset_m = rest_skin`.

**State.** `slide_state_in/out[N] = vec4(slip_xyz, mask)` — world-space tangential slip
relative to the substrate base, reset by `cs_skin_slide_reset` on teleport/rebind.

Per-frame `cs_skin_slide` (one invocation per vertex; optional neighbour topology for
smoothing):

```
n      = normalize(substrate_normal);  base = substrate_pos + n * offset_m
u_want = P_t(skin_in − base)                 # tangential offset of the DM result
u_prev = P_t(state_in.xyz)                   # reproject previous slip into current plane
d      = u_prev + (1 − friction) * (u_want − u_prev)      friction clamped [0, 0.9995]
d      = u_prev + clamp_len(d − u_prev, max_slip_rate * dt)
limit  = max(limit_m, 0) * mask              # falloff scales both limit and blend
d      = clamp_len(P_t(d), limit)
if smooth flag:  d = clamp_len(P_t(mix(d, Σ w_ij P_t(state_in_j), smoothness)), limit)
x = base + d
repeat projection_iterations (≤ 8):
    x = project_landmarks(x, clearance_m, n)  # if flag bit0
    d = clamp_len(P_t(x − base), limit); x = base + d
x = project_landmarks(x, clearance_m, n)      # final HARD non-penetration
out = mix(skin_in, x, mask);  state_out = (P_t(x − base), mask)
```

**Landmark proxies** (`SkinLandmark`): tapered capsule `a,ra → b,rb`; closest point on the
segment, `r(t) = mix(ra, rb, t) + clearance_m`; if `|x−c| < r` push to `c + r·dir`
(`dir` = x−c normalised; fallback `n` if exactly on the axis). Knees/elbows/scapulae are
authored as one or more capsules/spheres (e.g. patella sphere + limb capsule), transformed by
the rig, not anatomical measurements. Cost `O(N · L)` per projection pass.

**Limits / falloff / friction semantics** (all artist-facing, not physical):
* `mask ∈ [0,1]` — smooth falloff (painted weight or distance-to-landmark falloff). `0` pins
  the vertex to the Delta-Mush result; `1` full sliding. Because the limit and result are both
  scaled by `mask`, partial-mask boundary vertices still blend to the pinned surface.
* `limit_m` — maximum tangential slip for `mask=1`; typical 4–20 mm at knee/elbow/scapula.
  The mask is the smooth falloff; no separate radial formula is hard-coded (authored map).
* `friction` — slip *retention*: 0 re-targets the DM surface each frame; near 1 keeps the
  previous slip state (viscous drag). Not a Coulomb coefficient.
* `max_slip_rate_m_per_s` — global rate cap (default 0.08 m/s) × `dt_s`; 0 freezes slip.
* `smoothness` — Jacobi weight for neighbour-slip averaging using the **previous** state
  (double-buffered, so deterministic; no read/write race).
* `clearance_m` — non-penetration margin added to landmark radii.
* Final collision projection is the hard constraint; after it, the stored slip is the
  tangential part of the final vector, which may exceed `limit` in a contact frame — by design
  (non-penetration outranks the slip limit). Next frame re-clamps.

**Re-projection** means: after each landmark push, the slip is re-projected to the substrate
tangent plane, the limit re-applied, and the point re-derived (alternating projection);
the final landmark pass has the last word. When `mask < 1` the blended output can lose part of
the collision push — keep `mask = 1` inside contact zones (documented residual).

**Dispatch:** `cs_skin_slide` — ceil(N/64) workgroups, group(0) bindings 0..11:
uniform `SkinSlideParams`, `skin_in`, `substrate_pos`, `substrate_normal`, `slide_vertex`,
`landmarks`, `state_in`, `state_out` (rw), `skin_out` (rw), `lap_offsets`, `lap_neighbors`,
`lap_weights`. Swap state in/out after the pass. `cs_skin_slide_reset` uses the same layout.

---

## 4. Per-vertex stretch / compression tensor → wrinkle weights

`cs_skin_strain` mirrors `reference::compute_strain_tensor_reference`. Work in the rest
tangent frame `(t_i, b_i)` of the smoothed rest surface, after removing the Delta Mush local
rotation `R_i` (quaternion `skin_rotations`):

```
dr2_j = ( dot(r_j − r_i, t_i), dot(r_j − r_i, b_i) )
dx2_j = ( R_i^T (x_j − x_i) ).xy           # x = post-slide skin positions
B_i   = Σ_j w_ij dx2_j ⊗ dr2_j             # 2×2, columns b0,b1
H_i   = Σ_j w_ij dr2_j ⊗ dr2_j             # precomputed inverse (SkinStrainRest)
F2_i  = B_i H_i^{-1}                       # identity if det ≤ 0
C2_i  = F2_i^T F2_i
s1 ≥ s2 ≥ 0   : sqrt of eigenvalues of C2 (closed-form 2×2; θ = atan2 of major eigenvector)
shear         : 0.5·|F01 − F10|
```

Tensor layout (`SkinStrainTensor`, 64 B): `f_tangent=[F00,F10,F01,F11]` (column-major),
`principal=[s1,s2,θ,shear]`, `blend=[w_c,w_t,w_rest,pore_open]`,
`restline=[cosφ_r,sinφ_r,restline_gain,pore_gain]`.

Weights (with `t = tension = max(s1−1,0)`, `c = compression = max(1−s2,0)`,
`smooth01` = smoothstep of the normalised ramp between onset and full):

```
w_t = smooth01((t − tension_onset) / max(tension_full − tension_onset, 1e-5))
w_c = sqrt( smooth01((c − compression_onset) / max(compression_full − compression_onset, 1e-5)) )
w_rest = clamp(0.5·(w_t + w_c), 0, 1) · rest.detail.z
pore_open = clamp(1 + pore_scale_gain · (0.5·(s1+s2) − 1), 0.25, 2.0)
```

Defaults: onset 0.015, full 0.12 for both tension and compression; `pore_scale_gain=0.6`.
`w_c` is sqrt-shaped because buckling-ridge amplitude grows like the square root of the
shortening; the blend is a heuristic, not a constitutive law. Compression ridges are visible
only when `s2 < 1 − onset`.

**Dispatch:** `cs_skin_strain` — ceil(N/64) workgroups; group(0) bindings 0..9: uniform
`SkinStrainParams`, `positions` (post-slide vec4), `rest_positions`, `dm_vertices`,
`rotations`, `lap_offsets`, `lap_neighbors`, `lap_weights`, `strain_rest`, `strain_out`
(read_write). If `skin_rotations` is not produced (e.g. DM filtered out), use identity or
dispatch `cs_skin_dm_apply` with mask 0 to generate rotations only.

---

## 5. Dynamic wrinkle normal-map blend + pore micro-displacement (fragment helper)

`fs_skin_surface_detail` is a **drop-in fragment helper**, not a complete material. It takes
interpolated `uv`, `strain_principal` (`@location(1)`), `strain_blend` (`@location(2)`),
`detail_restline` (`@location(3)`), `view_dir_tangent` (`@location(4)`), and returns
`@location(0) xy(z) = detail TBN normal, w = signed pore height`. Bindings group(0) 0..6:
3 wrinkle normal maps (tension, compression, restline), pore normal map, pore height map (r),
filterable repeat sampler, uniform `SkinDetailUniforms`. Map convention: RGB UNORM tangent
normal, +Y up (flip y for DirectX-authored maps).

**Three directions** (all in the rest tangent frame):
1. **Tension lines** — normal map tile's +U maps to the major principal stretch axis `θ`;
   sample at `rot2(uv·tile_xy, −θ)`, rotate the decoded normal xy by `θ`; weight
   `blend.y · strengths.x`.
2. **Compression ridges** — tile's +U (ridge direction) maps to the minor principal axis
   `θ + π/2` (ridges perpendicular to the compression direction); weight
   `blend.x · strengths.y` (already sqrt-shaped).
3. **Rest-line anisotropy** — fixed per-vertex direction `φ_r = atan2(restline.y, restline.x)`
   (authored in `SkinStrainRest::detail.xy`, default `t_i`); weight `blend.z · strengths.z`.

Blend is alpha-style whiteout: `normalize(vec3(base.xy + layer.xy·w, base.z · mix(1, layer.z, w)))`
applied unconditionally for all layers (w clamped 0..1). All six texture samples are
unconditional so derivative mip selection stays in uniform control flow.

**Pore micro-displacement.** One-step parallax of the pore height field:
`h0 = tex(height, uv·tile_zw).r − 0.5`; `pore_amount = clamp(blend.w · pore_gain, 0, 2)`;
`shift = −(view_t.xy / max(view_t.z, min_view_z)) · h0 · height_contrast · depth_uv · pore_amount`;
re-sample pore normal and height at `uv·tile_zw + shift`; blend pore normal with weight
`strengths.w · clamp(pore_amount,0,1)`. This is a **shading-space** micro-displacement (a
parallax illusion), not geometric vertex displacement, no ray-march, no self-occlusion;
grazing views are clamped by `pore_params.z` (default 0.35).

Uniform defaults: `tile_tension_compression=[4,4,3,3]`, `tile_rest_pore=[6,6,64,64]`,
`strengths=[0.55,0.75,0.35,0.6]`, `pore_params=[0.0020,0.5,0.35,0]` (depth in UV units,
height contrast, min view z, reserved).

`cs_skin_strain` + `fs_skin_surface_detail` complete the per-vertex tensor → wrinkle/pore
chain; neither modifies geometry after the slide pass.

---

## 6. Subsurface-scattering parameter spec (aligned to existing `foreplay-render` conventions)

**No new solver.** The live screen-space solver: `crates/foreplay-render/src/subsurface_taa.rs`
— `SssProfile::from_variances(sigma_rgb_mm, max_radius_mm)` (11 taps, offsets
`[-1,-0.75,-0.5,-0.3,-0.15,0,0.15,0.3,0.5,0.75,1] × max_radius`), `Skin` preset
`sigma_rgb_mm=[2.4,0.95,0.42]`, `max_radius_mm=6.0`; `SubsurfaceScatteringConfig` default
`scatter_width_mm=12.0` (doc range 6..18), `depth_falloff=18.0` (`m^-1`).
Per-material inputs already in the unified pipeline: `UnifiedMaterial::sss_strength` (0..1) and
`sss_profile_index`, packed into `g0`/`g3` and consumed by `SubsurfaceScattering`.
The ray-tracer material record is `GpuPathTriangle.material_params=[roughness,metallic,ior,pad]`
and has **no SSS path today**; do not repurpose `pad` — a future path-trace extension should
be a separate field.

`SkinSssSpec` (in `sss.rs`) is the contract; all lengths in **millimetres** as the existing
API expects:

| field | default | range | maps to |
|---|---|---|---|
| `sigma_rgb_mm` | `[2.4, 0.95, 0.42]` | 0.05..10 per channel | `SssProfile::from_variances(...)` first arg |
| `max_radius_mm` | `6.0` | 0.5..50 | second arg of `from_variances` |
| `scatter_width_mm` | `12.0` | 6..18 | `SubsurfaceScatteringConfig::scatter_width_mm` |
| `depth_falloff_per_m` | `18.0` | 0..128 | `SubsurfaceScatteringConfig::depth_falloff` (`m^-1`) |
| `sss_strength` | `0.65` | 0..1 | per-material `sss_strength` (G-buffer) |
| `profile_index` | `0` | any index into `sss_profiles` | `sss_profile_index` |
| `thickness_mm` | `1.4` | 0.1..20 | artist slab thickness for optional future transmission estimate; not anatomical |
| `wrap` | `0.35` | 0..1 | reserved per-material diffuse-wrap data for future direct-light skin shading |

Integration (no code change to existing modules needed):

```rust
let spec = SkinSssSpec::default();
let profile = SssProfile::from_variances(spec.sigma_rgb_mm, spec.max_radius_mm); // existing
let mut cfg = SubsurfaceScatteringConfig { ..Default::default() };
cfg.scatter_width_mm = spec.scatter_width_mm;
cfg.depth_falloff    = spec.depth_falloff_per_m;
// material.sss_strength = spec.sss_strength; material.sss_profile_index = spec.profile_index;
```

`SkinSssSpec::sanitized()` clamps every field (non-finite → defaults), `validate()` reports
out-of-contract values. `kernel_taps()` reproduces the existing kernel formula for test
comparison (per-channel weights sum to 1, offsets identical); it does **not** add a solver.
`sigma_rgb_m()` (metres) and `channel_attenuation(distance_mm) = exp(−d/σ_c)` are reference
helpers for a *future* ray-trace thin-slab SSS hook; they are not used by the screen-space
path and are not physically calibrated. The numbers are artist-facing defaults, **not medical
measurements**. The Gaussian `sigma` here is a blur width, not a transport mean-free-path.

---

## 7. Performance gates (proposed — none measured this pass)

Assumed `N=120k` verts, average degree 6 (`M=720k`); one frame = K smoothing passes + apply
+ slide + strain + fragment. Proposed gates on a mid-range discrete GPU at 1080p; the same
dispatches are expected to fit integrated GPUs at a lower gate. No GPU dispatch code was wired
in this pass, therefore these are **acceptance targets only**:

| stage | work | gate |
|---|---|---|
| Delta Mush smoothing (K=10, λ=0.5) | 10 × `cs_skin_lap_smooth`; ~8 neighbour reads/vertex/pass | **≤ 0.9 ms total**; ≥ 8× faster than 1 ms/frame budget
| DM apply | 1 pass, ~6 neighbour reads + 1 polar (12×3 Jacobi) | ≤ 0.35 ms
| Direct DM eval | 1 pass × J mult-adds of 4×4 | ≤ 0.40 ms for J=64 (but 184 MB resident)
| slide | 1 pass, ≤ 8 proj iters × L capsules (L≤8) + optional 1 smoothing pass | ≤ 0.45 ms
| strain | 1 pass, CSR gather + closed-form 2×2 eigen | ≤ 0.20 ms
| detail fragment | 6 texture samples + ≤4 normalize per skin pixel | ≤ 0.40 ms at 1080p, 25% coverage
| allocation | steady state | zero per-frame allocations/buffer churn; all buffers pool-resident

Measurement method: reuse the existing `tessera_work_item_cap`/`gpu_scratch` GPU timing path,
dispatch once with timestamps, report p50/p95 over ≥ 300 frames; a miss closes the gate (not
waived). These are **not claimed as met**.

Numerical acceptance gates (all exercised in `reference.rs` tests):
* Delta Mush rest fixed point ≤ 2 mm on the test cube (threshold `2e-3 m`, passed); rigid
  motion ≤ 3 mm (threshold `3e-3 m`, passed); smoothed-rest remainder ≤ 2e-3.
* DDM rest ≤ 1 mm and rigid motion ≤ 2 mm on the closed test sphere (`translation_kappa=0`;
  passed). DDM with κ=0.25 measured 0.156 m rest drift — **gate fails**, hence default off.
* Strain: `s1=1.15, s2=0.90` recovered within 2e-3; tension/compression weights > 0.5;
  `pore_open = 1.015 ± 2e-3` (passed).
* Slide: limit clamp to 0.01 m exact; mask 0.5 → slip 0.005 and blended output 0.0125;
  landmark push radius ≥ 0.2099 m for r=0.2 + clearance 0.01; reset zeroes state (passed).
* All four WGSL modules: `naga 30.0.2` `front::wgsl::parse_str` + `Validator` with
  `ValidationFlags::all()`, `Capabilities::all()` → OK (see report).

---

## 8. Limitations (explicit)

* No medical accuracy claim; landmark capsules, falloff weights, friction/slip limits and SSS
  widths are artist-tuned heuristics.
* Delta Mush inherits the classic shrinkage/twist limitation (no volume preservation; twist
  candy-wrapper not fixed), and global reach ≈ K edges.
* Boundary / rank-deficient covariances can make the local rotation ambiguous; use masks or
  watertight geometry.
* Sliding is not a contact-mechanics simulation: no two-way coupling, no true friction cone,
  no skin thickness volume, no self-collision or collision with other skin patches, no CCD;
  hard landmark non-penetration is only as good as the capsule proxies (they can miss
  concavities/plates like the scapula body — approximate with several capsules).
* Partial `mask` can dilute the final landmark push; keep contact zones at mask 1.
* Wrinkle response is a strain heuristic on the surface tangent plane: no bending curvature
  term, no anisotropy tensor/rest-state prestress beyond the single rest-line direction; it
  depends on rest-frame quality and triangle density. No dynamic wrinkle memory.
* Pore detail is shading-space parallax + normal only; no geometric micro-displacement, no
  occlusion/ray-march, no UV seam handling; requires tileable height/normal maps.
* SSS: the contract only; no volumetric solver, no ray-traced SSS, no multiple scattering;
  `thickness_mm`/`wrap`/`channel_attenuation` are reserved helpers, not live shading.
* DDM: explicit-Jacobi approximation of the implicit paper operator; validated only with
  `translation_kappa=0`, and its CPU precompute is `O(p·J·(N+M)·10)` — slow for big rigs; no
  GPU precompute here.
* Not integrated/wired: `anatomy/mod.rs`, `foreplay-render/src/lib.rs`, pipeline bind groups
  and the unified shader are untouched (lead integration). `SKIN_*_WGSL` are `include_str!`
  constants reachable once `pub mod skin;` is added to `anatomy/mod.rs`.

---

## 9. Citations / URLs

* B. H. Le, J. P. Lewis. *Direct Delta Mush Skinning and Variants.* ACM Trans. Graph. 38(4),
  Article 113, 2019. https://doi.org/10.1145/3306346.3322982
* J. Mancewicz, M. L. Derksen, H. Rijpkema, C. A. Wilson. *Delta Mush: Smoothing Deformations
  While Preserving Detail.* DigiPro 2014. https://doi.org/10.1145/2633374.2633376
* S. Kalentchouk, M. Hutchinson, D. Tolani. *Enhanced Direct Delta Mush.* SIGGRAPH Asia 2020
  posters. https://arxiv.org/abs/2101.02798 · https://doi.org/10.1145/3415264.3425464
  (read for the polar/SVD and non-rigid caveats; not copied)
* libigl `direct_delta_mush` (MPL-2.0, math reference for the `Omega` operator layout only; no
  code copied): https://github.com/libigl/libigl/blob/main/include/igl/direct_delta_mush.cpp
* Delta Mush pseudocode summary (frame construction, mask/shrinkage pitfalls):
  https://github.com/tamnd/algorithm/blob/main/nodes/graphics-and-signals/character-animation/delta-mush/node.md
* M. Müller et al. *A Robust Method to Extract the Rotational Part of Deformations* (MIG
  2016) — alternative rotation extraction; this implementation uses cyclic Jacobi polar
  instead.
* Existing engine conventions read: `crates/foreplay-render/src/subsurface_taa.rs`
  (`SssProfile`, `SubsurfaceScatteringConfig`, `Skin` preset), `unified_pipeline.rs`
  (`sss_strength`, `sss_profile_index`), `gpu_pathtracer.rs` (`GpuPathTriangle::material_params`),
  `persona_skin_eye_gpu.rs` (bytemuck Pod/Zeroable uniform style).
