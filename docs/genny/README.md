# Genny — procedural anatomy, VBD tissue, and skin transfer (Rust + wgpu)

**Status:** ENGINE R&D vertical slice, 2026-12-21. This is a clean-room,
original replacement for the *ideas* in Houdini's Otto/Otis muscle-and-tissue
workflow. It contains **no `.hip` files, no Houdini geometry, and no
proprietary code**. Houdini is only a reference protocol until the user runs
the Apprentice captures.

## What actually runs

| Layer | Owner / path | State |
|---|---|---|
| Canonical generator + ABI v1 blob | [`foreplay-anatomy`](../../crates/foreplay-anatomy/README.md) | **Built, tested** (28 tests). Deterministic DNA → skeleton, 86 muscle lofts, 258 fiber polylines, 17 closed fascia cells, 1,096 tets, skin bindings, capsules, 709,888-byte blob. |
| Canonical → GPU record bridge | [`anatomy/asset_bridge.rs`](../../crates/foreplay-render/src/anatomy/asset_bridge.rs) | **Built, tested, GPU-run.** Repacks tissue tets, material groups, fibers, masses, pins, and crowd capsules. |
| Hero VBD / XPBD-family solver | [`anatomy/solver.rs`](../../crates/foreplay-render/src/anatomy/solver.rs), [`anatomy/wgsl/`](../../crates/foreplay-render/src/anatomy/wgsl) | **WGSL validated + real Metal dispatch measured.** Stable Neo-Hookean tets, anisotropic Hill-type active fibers, graph-coloured vertex blocks, bone-driven hard pins + soft skeletal tethers. |
| Crowd LOD | same module | **WGSL validated + GPU measured.** Analytical incompressible capsule bulge, 17 capsules per character; 64-instance batch run. |
| High-resolution skin transfer | [`anatomy/skin/`](../../crates/foreplay-render/src/anatomy/skin) | **Code + CPU oracle + naga-validated WGSL.** Iterative Delta Mush, Direct Delta Mush precompute path, tangential Lagrangian skin sliding, stretch/compression tensor, dynamic wrinkle/pore fragment helper, SSS parameter contract. **Not yet dispatched by a render-frame graph or wired into the unified material.** |
| Houdini dissection + capture protocol | [`01-houdini-otis-dissection.md`](01-houdini-otis-dissection.md), [`visual-ground-truth-protocol.md`](visual-ground-truth-protocol.md) | **Public documentation only.** Houdini Apprentice was not installed and no captures were made. |
| Moonshot portfolio | [`moonshot/README.md`](moonshot/README.md) | **21 bets, 12 run synthetic probes, 12 unrun entries.** See the ranked build-now list below. |

The requested name `sex-3d::anatomy` does not exist in this checkout. The new
canonical crate is `foreplay-anatomy`; the renderer consumer is
`foreplay-render::anatomy`. It has one owner per quantity: the canonical blob
owns authored anatomy; the solver owns deformation state.

## Using Genny in a game (2026-12-22)

One object does it: `foreplay_render::anatomy::GennyCharacter`.

```rust
use foreplay_anatomy::AnatomyDna;
use foreplay_anatomy::pose::{PoseSpec, ProtocolPose};
use foreplay_render::anatomy::GennyCharacter;

let mut genny = GennyCharacter::new(&device, &queue, &AnatomyDna::default())?;
genny.settle(&device, &queue, 1.0)?;                      // at spawn: settle gravity sag
// each frame: bones + muscle activation (one value per TISSUE_GROUP_NAMES entry)
genny.step(&device, &queue, &pose, &activation, dt)?;
// or a reference pose with matching activation:
genny.step_protocol(&device, &queue, ProtocolPose::BicepCurl { frame: 36.0 }, 1.0, dt)?;
let skin = genny.read_skin(&device, &queue)?;             // skinning + tissue correction
// another mesh (e.g. a Persona body in Genny's rest space):
let emb = genny.embed_mesh(&persona_rest_positions, 0.03);
let corr = genny.correction_for(&genny.cage_correction(&genny.read_cage(&device, &queue)?), &emb);
```

* Posing lives in `foreplay_anatomy::pose`: `PoseSpec` (root translation +
  joint rotations in rest-world axes about each bone's rest head),
  `skinning_matrices`, `lbs_skin`, the protocol pose suite
  (`protocol_pose`, `protocol_activation`) and `PoseSpec::to_json` so other
  tools (the Houdini reference script) use the same joint numbers.
* Every tissue-cage vertex is tethered to its own blended skinning transform
  ("skinned anchors", one extra bone slot per cage vertex). With the old
  single-nearest-bone pins the cage tore at the hips and shoulders in a
  squat; see the renders.
* `settle` records the gravity sag at rest, so a body at rest equals its
  authored shape and only the change the tissue makes in a pose shows.

### Pose suite renders

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
cargo run --release -p foreplay-render --example genny_pose_suite -- --out /tmp/genny_suite
```

Same five orthographic cameras as the Houdini/Otis captures. Each contact
sheet has three rows: plain skinning, the raw solved cage, and Genny's
result (skinning + tissue correction). Runs in under a second per shot on a
CPU Vulkan driver. Receipt: [`receipts/genny_pose_suite.json`](receipts/genny_pose_suite.json).

| shot | sheet |
|---|---|
| T-pose | ![](renders/tpose.jpg) |
| biceps curl hold | ![](renders/bicep_curl_hold.jpg) |
| squat hold | ![](renders/squat_hold.jpg) |
| run, phase 4 | ![](renders/run_cycle_phase04.jpg) |

Genny's own skin is a proxy mannequin; real bodies come next.

### Same poses for the Houdini reference

[`genny_pose_targets.json`](genny_pose_targets.json) holds every sampled
frame of the protocol (T-pose, curl ramp + hold, squat, 8 run phases) as joint
rotations plus muscle activation, written by
`cargo run -p foreplay-anatomy --example genny_pose_targets -- OUT.json`.
A Houdini session on the Mac (Apprentice, reference only) poses Otto's rig
from it so both sides are driven by the same numbers. That capture is not run
yet: it needs Houdini open on the Mac.

### Genny on a real body (Persona / MHR)

`foreplay_anatomy::rigged` puts any skinned body on Genny's anatomy:

1. `RiggedMesh::from_grig_bytes` reads a `.grig` file. Make one from Meta's
   MHR (Apache-2.0) with
   `python3 -I scripts/genny/mhr_to_grig.py rig.npz lod1.npz body.grig`
   (the npz files come from the two MHR release zips whose sha256 values are
   pinned in Persona's `fetch_mhr.sh`; never commit them or the `.grig`).
2. `fit_dna(&mhr_landmarks(&mesh)?, &AnatomyDna::default())` fits stature,
   leg length, shoulder/pelvis width and arm length (6 regenerate-and-measure
   rounds).
3. `GennyBody::from_rigged(asset, &mesh)` maps the body segment by segment
   onto Genny's skeleton (thigh onto femur, upper arm onto humerus, ...),
   which also lifts MHR's A-pose to Genny's T-pose, and converts its skin
   weights onto Genny bones. Named guesses: hands and feet keep their shape
   (uniform scale), torso/neck/head use a uniform stature scale.
4. Per frame: `body.skin(genny.bone_matrices())` plus
   `genny.correction_for(&genny.cage_correction(&cage), &embedding)`,
   smoothed over the body mesh with `MeshSmoother` (30 passes; without it
   the coarse cage leaves spikes at the hips in a squat).

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
cargo run --release -p foreplay-render --example genny_pose_suite -- \
  --body body.grig --out /tmp/genny_persona
```

Rows: skinning only, tissue correction exaggerated x4 (to see where it
acts), final. Receipt: [`receipts/genny_pose_suite_persona_mhr.json`](receipts/genny_pose_suite_persona_mhr.json)
(MHR mean body, 18,439 vertices; under 1 s per shot on a CPU Vulkan driver).

| shot | sheet |
|---|---|
| T-pose | ![](renders/persona_tpose.jpg) |
| biceps curl hold | ![](renders/persona_bicep_curl_hold.jpg) |
| squat hold | ![](renders/persona_squat_hold.jpg) |
| run, phase 4 | ![](renders/persona_run_cycle_phase04.jpg) |

Known gaps: the tissue cage is coarse (599 vertices, 1,096 tets), so the
correction is broad (thigh and buttock fullness, biceps thickening), not
fine muscle striation; the hands and feet are not simulated; poses are
retargeted by Genny's skeleton, not MHR's own rig.

## Locked ABI and runtime contract

* **ABI v1 (`foreplay-anatomy::AnatomyAsset`, exported also as
  `AnatomyAssetSoA`; the wrapper is an owning handle, its records/arrays are
  `#[repr(C)]` + Pod):** 128-byte
  header, 30 × 32-byte array directory, 30 contiguous 16-byte-aligned SoA
  arrays. Magic `FPANATOM`, version `1`, `total_bytes`, canonical offsets,
  element sizes and reserved zeros are checked by `AnatomyAsset::from_bytes`.
  `as_wgpu_bytes()` is a zero-copy byte view over the 16-byte-aligned owned
  storage; typed accessors are zero-copy casts of the same allocation.
* **Canonical blob → solver conversion:** `AnatomyBridge::from_asset()` is a
  one-time cook conversion because the GPU solver's packed records differ
  from the authored SoA arrays. It is not the steady-state copy; per-frame
  updates only touch group targets, bone affines, and solver state. There is
  no string-keyed attribute map, no dynamic attribute map, and no per-frame
  allocation.
* **Column-major correction:** asset `tet_inv_rest` is a row-major affine
  `[A | -A·x0]`. WGSL wants true column-major `Dm⁻¹`; the bridge transposes
  the 3×3 linear part (`solver_inv[c][r] = asset_row[r+1][c]`, lane 3 = 0).
  This was caught by a GPU-layout test, not assumed.
* **Pin distinction:** canonical `Pins` target muscle-loft end-caps (172 for
  the default asset). The VBD mesh is the tissue cage (599 vertices). The
  bridge snaps those 172 source pins to 96 unique cage vertices, adds 7
  nearest-bone coverage anchors so every tissue cell has ≥4 hard anchors, and
  adds 496 gentle skeletal tethers (`weight = 0.001`) so unsupported cells do
  not fall. All 599 cage vertices therefore have one pin record; 103 are hard
  (`weight = 1.0`) and 496 are soft. This is a deliberate derived contract,
  not a re-indexing claim.
* **Solver record contract:** `VertexState` 96 B, `TetData` 96 B,
  `GroupState` 64 B, `BoneAffine` 48 B, `SolverParams` 96 B, `CrowdCapsule`
  64 B; naga's layouter checks sizes/offsets against Rust. Workgroup 64;
  seven storage buffers + one dynamic uniform on the hero bind group; no
  atomics, subgroups, f16, or extensions.

## Final measured receipt (Apple M5, Metal)

Generated with the default DNA/asset and default bridge; raw JSON is
[`receipts/genny_anatomy_probe.json`](receipts/genny_anatomy_probe.json).

| Check | Measured result | Gate / reading |
|---|---:|---|
| Hero rest, zero gravity | 0.0000637 mm max displacement; volume ratio 1.000000; fiber stretch 1.000000 | **PASS** — no rest drift |
| Hero gravity on for 120 frames @ 60 Hz | finite; max 48.1 mm, RMS 13.7 mm, 0 vertices >100 mm; volume ratio 0.999512 | **PASS for the declared 2 s gate** |
| Upper-arm.L activation, 90 frames | mean fiber stretch **0.858678** (−14.13%); 64 tets; volume ratio 0.999365; inactive neighbour 1.000000 | **PASS** contraction + near-incompressibility |
| Hero GPU compute, 60 timestamp-query frames | **0.477 ms mean, 1.299 ms p95, 1.302 ms max** (60/60 valid) | **PASS** versus <1.5 ms target |
| Hero synchronous encode+submit+wait bound | 2.47 ms per frame | Not the GPU target; includes CPU/sync overhead |
| Crowd, 64 instances × 17 capsules, 60 frames | **0.00610 ms per character per frame** upper bound | **PASS** versus <0.15 ms target (this is a synchronous batch bound, not a timestamp counter) |
| WGSL validation | 8 hero/crowd entry points (6 hero + 2 crowd) and 7 skin entry points parsed + validated by naga 30.0.2; Rust/WGSL layouts checked | **PASS** |
| Automated tests | `foreplay-anatomy`: 28 passed; `foreplay-render --lib anatomy::`: 32 passed | **PASS** |
| 60-shot Houdini visual comparison | **not run** — no Houdini install, no reference PNGs | **BLOCKED on Phase 1 user capture** |
| Skin GPU dispatch / visual material | **not run / not wired** | **OPEN** |

Timing is hardware- and run-dependent. The timestamp-query path filters
unusable zero ticks instead of inventing a number; an earlier run had 59/60
usable pairs. Never promote a synchronous upper bound into a GPU-time claim.

## Commands

```sh
# canonical generator tests (28)
cargo test -p foreplay-anatomy --offline

# render anatomy tests: naga, layouts, CPU math oracle, bridge, skin oracles (32)
cargo test -p foreplay-render --lib anatomy:: --offline

# real Headless Metal probe; writes a fresh receipt
cargo run -p foreplay-render --example genny_anatomy_probe --offline -- \
  --out docs/genny/receipts/genny_anatomy_probe.json

# Houdini manifest helper tests (4)
python3 -m unittest discover -s scripts/genny/houdini -p 'test_*.py' -v

# moonshot synthetic probes (21-bet ledger, 12 run probes)
python3.13 scripts/genny/moonshot/probe_moonshot.py --out docs/genny/moonshot/probes.json
```

Useful optional probe environment overrides (engineering only):
`GENNY_MU_PA`, `GENNY_LAMBDA_PA`, `GENNY_SIGMA_MAX_PA`,
`GENNY_PASSIVE_FIBER_PA`, `GENNY_TETHER_WEIGHT`, `GENNY_DAMPING`,
`GENNY_HERO_SUBSTEPS`, `GENNY_HERO_SWEEPS`, `GENNY_DEBUG_GRAVITY=1`.
The receipt is generated with none of these set, i.e. the defaults.

## Minimal call path

```rust
use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_render::anatomy::{
    AnatomyBridge, AnatomyFrame, AnatomySchedule, AnatomySolver, AnatomySolverConfig,
};

let asset = generate_anatomy(&AnatomyDna::default())?;
let bridge = AnatomyBridge::from_asset(&asset)?;
let solver = AnatomySolver::new(&device, &bridge.mesh, &AnatomySolverConfig::default())?;

let mut encoder = device.create_command_encoder(&Default::default());
solver.write_activation_targets(&queue, &targets)?; // one f32 per tissue group
solver.encode_frame(
    &mut encoder,
    &queue,
    &AnatomyFrame::with_schedule(1.0 / 60.0, AnatomySchedule::HERO),
);
queue.submit(Some(encoder.finish()));
// Render `solver.output_positions_buffer()` (V × vec4, xyz + w=1).
```

The default bridge/fiber settings were picked by a GPU sweep, not by
eyeballing a screenshot: no tether left the head falling ~0.53 m in 2 s;
tethers of 0.001–0.05, active stress of 12–32 kPa, and substep/sweep
variations were measured. The chosen setting (`tether 0.001`, `sigma_max
32 kPa`) keeps 4.8 cm worst gravity sag and recovers 14.1% contraction at
99.94% volume. All numbers remain **interactive-proxy defaults**, not
calibrated patient tissue.

## Phase 1 — what the user should run before any visual claim

No Houdini Apprentice was found locally. Follow
[`visual-ground-truth-protocol.md`](visual-ground-truth-protocol.md), which is
written for manual GUI execution. In short:

> **Live update (2026-12-22):** Houdini 22.0.540 Apprentice and fxhoudinimcp
> 2.32.1 are now installed and connected; the official recipe was instantiated
> and a real Otis-solved frame-1 clay pass was rendered from five full-body
> views. The as-instantiated default Body Builder frame 1 is an **A-pose**,
> not a true T-pose, so those images remain a review baseline rather than a
> completed `tpose` manifest. See
> [`05-houdini-live-session.md`](05-houdini-live-session.md) for settings,
> measurements, and open capture steps.

1. Open Houdini Apprentice, record build/license/OS/GPU, set 24 fps,
   1920×1080, 1 unit = 1 m. Place **Test Geometry: Otto Muscle and Tissue
   Simulation**; select `tissue_setup` on `switch_sim_tissue` (fused core +
   shell; optionally repeat with `sliding_tissue_setup` as a separate run).
   Keep the recipe defaults, enable Skin Sliding, hide Shorts, render with
   the metric pass.
2. Lock the five orthographic cameras and three close-ups; log `H_rest`,
   front/left vectors, camera targets/spans, and all non-default parameters
   in the manifest. Start from T-pose and reset/preroll for each suite.
3. Capture the 60-shot plan: T-pose; 24-frame biceps ramp (sample 0/4/8/12/
   16/20/24) plus 36-frame hold; 24-frame 90°/90° squat hold; 16-frame
   in-place run loop at 0/2/4/6/8/10/12/14; full-body and close-up cameras.
   Keep all captures **outside** the repo until license/provenance is
   cleared (Apprentice output is non-commercial/watermarked).
4. Run the manifest helper's `refresh`/`verify`, fill the metadata gaps, and
   make an opaque, shuffled blind copy. Compare with the preset IoU,
   boundary/Chamfer, isolated-biceps bulge, temporal ramp and run-stability
   gates. Only then can we claim a visual match; the current receipt has no
   such claim.
5. Bring back the manifest + private pose/joint transforms + reference PNGs.
   The next build step is to wire the skin compute passes and a clay/metric
   renderer into a frame graph and run the comparison.

## Moonshot portfolio — what to build next

The 21-bet ledger is in [`moonshot/README.md`](moonshot/README.md). Adopt now:
**M01 isochoric multiplicative active strain** (exact `det F_a = 1`;
streamfunction-like bulge alternative is next), **M13 fixed-order
deterministic reductions + state digest**, **M18 harmonic muscle weights + SDF
thickness**, **M09 SDF-layer tangent-slip chart** and **M10 tension-only
fascia graph**. Prototype M03 divergence-free bulge (probe div ≈ 2.4e-9) and
M04 anisotropic crowd splats (6-lobe flat-top error 1.66%). Do not fund naive
low-rank spectral bases (99% energy needs 16/16, trunc@8=49.2% error),
16-sweep GS-XPBD, or block-Jacobi yet; those probes are recorded as no-go.
The full ledger keeps 12 probes executed and 12 hypotheses explicitly unrun.

## Honest open gaps

1. **Visual ground truth is missing.** No Houdini capture or side-by-side
   image comparison has been done; the protocol and manifest are ready.
2. **Skin is not in the live frame graph.** The four WGSL modules and CPU
   oracles are present and naga-validated; no GPU dispatch or timestamp
   measurement was taken, and the fragment helper is not yet inserted into
   the unified material shader. Skin sliding remains position-based and
   heuristic, not a validated contact-mechanics model.
3. **Hero mesh is the tissue cage, not per-muscle tets.** Muscle lofts and
   fibers are generated in the asset and sampled into tet fiber directions;
   a full set of individually closed, tet-meshed muscles is future work.
4. **Fascia/tissue limitations:** the 17 cells are closed but not all convex;
   the skin is a union of overlapping proxy lofts, not a single watertight
   manifold; skin-to-tet barycentrics can extrapolate (550/1368 fully
   inside, min ≈ −1.28). The cage is stylized and not medically certified.
5. **No 1:1 claim without comparison.** The 0.477 ms hero mean and 1.299 ms
   p95 are for the measured 599-vertex / 1,096-tet default asset on this M5.
   Different assets, LODs, other GPUs and render integration need their own
   receipt.

## Provenance and license

All generated geometry, tables, WGSL, Rust and docs are original work under
MPL-2.0 (runtime crates). No Z-Anatomy/BodyParts3D/SMPL/Houdini/Humanoit
assets, code, or node networks were copied. SideFX public docs, papers
(VBD, XPBD, Smith/de Goes/Kim, Le & Lewis, Mancewicz et al., Zajac/Thelen,
SKEL/OSSO/SOMA) are cited in the domain docs as ideas/reference only. Agent
scratch files are under `/tmp`; only clean-room deliverables are in this
tree. Houdini Apprentice captures are manual, non-commercial, kept outside
the repo, and never committed as assets.

Domain guides: [Houdini/Otis](01-houdini-otis-dissection.md) ·
[solver](02-solver.md) · [generator](03-anatomy.md) ·
[skin](04-skin.md) · [capture protocol](visual-ground-truth-protocol.md) ·
[moonshot](moonshot/README.md) · agent reports under
[`agents/`](agents/).
