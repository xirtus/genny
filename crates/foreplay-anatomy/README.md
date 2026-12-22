# foreplay-anatomy

**GPL-3.0 · no external assets**

`foreplay-anatomy` deterministically grows a stylized-but-anatomically-grounded
internal human anatomy from 64 bytes of character DNA: an adult T-pose skeleton
(222 bones), 43 bilateral superficial muscle pairs (86 unilateral lofts with
tendon-weighted ends, pins and three internal fibre polylines each), a closed
fascia / tissue cage (17 cell shells), a coarse tetrahedral mesh with
inverse-rest affine transforms, a skin hull with normals/UVs/bindings, and
crowd capsule primitives.

Everything is original procedural math and hand-written tables in this crate.
There are **no external asset files**, no copied Z-Anatomy / BodyParts3D meshes
or textures, and no Houdini assets or code.

## Build & test

```bash
cargo test --manifest-path crates/foreplay-anatomy/Cargo.toml --offline
```

The crate is currently a standalone Cargo workspace because the repository
root `Cargo.toml` is owned by the lead and was intentionally not edited. When
integrating: add `"crates/foreplay-anatomy"` to the root workspace `members`
and **delete the `[workspace]` table at the bottom of this crate's Cargo.toml**
(a package cannot be a member of two workspaces). The crate-local
`Cargo.lock` is disposable; the root lockfile is authoritative. Only
`bytemuck` (already in the root lock at 1.25.2) is required.

## Quick start

```rust
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, generate_anatomy};

let dna = AnatomyDna::default();                    // Balanced: 1.75 m, mass 1, fat 0.18
let asset: AnatomyAsset = generate_anatomy(&dna)?;  // fully validated blob
let bytes: Vec<u8> = asset.serialize();              // canonical, 16-byte aligned length
let copy = AnatomyAsset::from_bytes(&bytes)?;        // re-validate + aligned copy
assert_eq!(bytes, copy.serialize());                 // bit-exact round-trip

let positions = copy.rest_positions();               // &[[f32; 4]] zero-copy
let tet_inv = copy.tet_inv_rest();                   // &[[f32; 12]]
// wgpu: queue.write_buffer(&storage_buffer, 0, copy.as_wgpu_bytes());
```

`AnatomyDna` is `#[repr(C)] Pod + Zeroable`, exactly 64 bytes (also stored in
the blob's `dna` array):

| field | default | range | meaning |
|---|---:|---|---|
| `seed: u64` | 0 | any | small symmetric proxy jitter (splitmix64) |
| `stature_m` | 1.75 | 1.40–2.15 | floor-to-vertex height |
| `leg_ratio` | 0.522 | 0.45–0.57 | hip-joint height / stature |
| `arm_span_ratio` | 1.00 | 0.88–1.12 | fingertip span / stature |
| `shoulder_width_ratio` | 0.236 | 0.19–0.29 | biacromial breadth / stature |
| `pelvis_width_ratio` | 0.176 | 0.14–0.24 | biiliac breadth / stature |
| `muscle_mass` | 1.00 | 0.55–1.80 | muscle girth / stress multiplier |
| `body_fat` | 0.18 | 0.05–0.50 | soft-tissue thickness fraction |
| `head_scale` | 1.00 | 0.85–1.15 | cranial scale |
| `limb_girth` | 1.00 | 0.80–1.30 | limb skin/tissue radius multiplier |
| `preset: u32` | 0 | 0–4 | informational `MorphPreset` id (fields are authoritative) |
| `flags`, `reserved` | 0 | must be 0 | reserved |

Sex-neutral presets (`MorphPreset`): `Balanced`, `Slender`, `Robust`,
`Athletic`, `Soft`. `AnatomyDna::from_preset(p)` / `p.dna()` seeds the numeric
fields; generation always reads the numbers, never re-applies the preset.

## Canonical single-blob SoA contract (ABI v1)

Written early and independently consumable by the solver/renderer agents in
[`src/soa.rs`](src/soa.rs).

```text
offset 0     AnatomyHeader        128 bytes  (repr(C) Pod; magic/version/counts/flags/dna_hash)
offset 128   [ArrayDesc; 30]      960 bytes  (role, element_bytes, count, offset, flags)
offset 1088  first array          16-byte aligned; arrays follow contiguously with
                                   up-to-15 zero bytes of alignment padding
total        header.total_bytes   multiple of 16
```

* `ANATOMY_MAGIC = b"FPANATOM"`, `ANATOMY_VERSION = 1`,
  `ANATOMY_HEADER_BYTES = 128`, `ANATOMY_ALIGN_BYTES = 16`,
  `ANATOMY_DATA_OFFSET = 1088`.
* `serialize() -> Vec<u8>`, `from_bytes(&[u8]) -> Result<AnatomyAsset, AnatomyError>`,
  `as_wgpu_bytes() -> &[u8]` (same as `as_bytes()`, 16-byte aligned base and
  length `header.total_bytes`), `validate()`. `AnatomyAsset` owns a `Vec<u128>`
  so every typed accessor (`bones()`, `rest_positions()`, `tet_inv_rest()`,
  `muscle_vertices()`, …) is a zero-copy `bytemuck` cast of that one allocation.
* Directory order is canonical (index == role id). Every offset is exactly the
  aligned running cursor; element bytes equal `ANATOMY_ELEMENT_BYTES[i]`;
  counts must match the header; padding/reserved bytes are zero; the DNA
  fingerprint (FNV-1a 32 over the 64-byte DNA record) is checked on import.
* `from_bytes` validates the layout **and** semantics (indices, finiteness,
  positive tet volumes, inverse-rest affine, barycentric reconstruction,
  weights, closed fascia shells, pin/anchor equality, …).
  `AnatomyError::InvalidBlob(reason)` explains failures.

### Arrays (30 roles, in directory order)

| # | role | element | bytes | contents |
|---:|---|---|---:|---|
| 0 | RestPositions | `[f32;4]` | 16 | skin rest xyz, w=1 |
| 1 | RestNormals | `[f32;4]` | 16 | unit outward (w=0) |
| 2 | RestUv | `[f32;2]` | 8 | proxy cylindrical UV 0..1 |
| 3 | SkinTriangles | `[u32;3]` | 12 | indices into skin arrays |
| 4 | SkinBindings | `SkinBinding` | 64 | 4 bone ids + weights, tet id, bary λ0..3 |
| 5 | Bones | `Bone` | 64 | parent, name_id, flags, head, tail, radius, length |
| 6 | BoneRestMatrices | `[f32;16]` | 64 | world rest frames (row-major) |
| 7 | BoneInverseBind | `[f32;16]` | 64 | rigid inverse of rest frame |
| 8 | BoneNames | `[u8;32]` | 32 | null-padded names e.g. `humerus.L` |
| 9 | MusclePairNames | `[u8;32]` | 32 | e.g. `deltoid_lateral` |
| 10 | MuscleGroups | `MuscleGroup` | 64 | pair, side, flags, ranges, attachments, params |
| 11 | MuscleVertices | `MuscleVertex` | 56 | pos, normal, group, flags, tendon/skin weights, u, v |
| 12 | MuscleTriangles | `[u32;3]` | 12 | indices into MuscleVertices |
| 13 | MuscleFibers | `Fiber` | 16 | group, first_point, point_count, flags |
| 14 | FiberPoints | `[f32;4]` | 16 | xyz, normalized t |
| 15 | FiberDirections | `[f32;4]` | 16 | unit tangent xyz, cumulative arc length (m) |
| 16 | TetPositions | `[f32;4]` | 16 | tet-mesh vertices (xyz, w=1) |
| 17 | Tetrahedra | `[u32;4]` | 16 | positive-orientation tets into TetPositions |
| 18 | TetInvRest | `[f32;12]` | 48 | row-major 3×4 affine → (λ1,λ2,λ3) |
| 19 | TetGroups | `u32` | 4 | tissue group per tet (17 groups) |
| 20 | TissueGroupNames | `[u8;32]` | 32 | head, neck, thorax, abdomen, pelvis, limbs… |
| 21 | Landmarks | `LandmarkPoint` | 32 | landmark_id, bone, side, flags, position |
| 22 | Attachments | `Attachment` | 56 | muscle_group, kind, landmark, bone, position, pull_dir, area |
| 23 | Pins | `Pin` | 48 | vertex, muscle_group, attachment, kind, position, direction |
| 24 | FasciaVertices | `[f32;4]` | 16 | fascia boundary vertices |
| 25 | FasciaTriangles | `[u32;3]` | 12 | fascia boundary triangles |
| 26 | FasciaCells | `FasciaCell` | 32 | group, vertex/triangle ranges, flags |
| 27 | FasciaRegions | `FasciaRegion` | 32 | group, material, cell/triangle range, thickness |
| 28 | Capsules | `Capsule` | 48 | a, b, radius, flags, group, name_id |
| 29 | Dna | `AnatomyDna` | 64 | exactly one DNA record |

All element types are `#[repr(C)]`, `bytemuck::Pod + Zeroable`; sizes are
compile-time asserted. See `soa.rs` for every field and flag constant.

### Conventions

* World: right-handed, **+Y up, +Z anterior, +X = character's left**. Adult
  T-pose with arms along ±X, palms down, feet at y≈0, facing +Z.
* Matrices: **row-major** `[f32;16]`, column-vector convention
  `world = M * [local,1]`. Translation at indices 3/7/11, index 15 = 1.
  WGSL `mat4x4<f32>` is column-major: transpose on upload or construct with
  `mat4x4(vec4(m[0],m[4],m[8],m[12]), …)`.
* Bone rest frames: origin = head, +Y along the bone, +X from a stable world
  reference, +Z = X×Y. `BoneInverseBind` is the rigid inverse.
* `Tetrahedra` rows `[v0,v1,v2,v3]` are oriented so
  `dot(v1−v0, cross(v2−v0, v3−v0)) > 0`. `TetInvRest` rows are
  `[A00 A01 A02 b0 | A10 A11 A12 b1 | A20 A21 A22 b2]` such that
  `(λ1,λ2,λ3)ᵀ = A·x + b`, `λ0 = 1−λ1−λ2−λ3`, corresponding to the tet's
  vertex order.
* Side codes: `SIDE_LEFT=0` (+X), `SIDE_RIGHT=1` (−X), `SIDE_CENTER=2`.
  `NO_PARENT=u32::MAX`. `KIND_ORIGIN=0`, `KIND_INSERTION=1`.
  Muscle vertex flags: `PINNED=1, TENDON=2, INSERTION_SIDE=4, ORIGIN_SIDE=8,
  CAP=16`; fiber `CENTERLINE=1`; fascia cell `CLOSED=1, CONVEX=2`;
  fascia materials `SUPERFICIAL=0, DEEP_INVESTING=1, INTERMUSCULAR=2,
  CRANIAL=3`.
* Tissue group ids: 0 head, 1 neck, 2 thorax, 3 abdomen, 4 pelvis,
  5/6 upper_arm.L/R, 7/8 forearm.L/R, 9/10 hand.L/R, 11/12 thigh.L/R,
  13/14 shin.L/R, 15/16 foot.L/R (exported `TISSUE_GROUP_NAMES`).
* Skin vertices are **not** tet vertices: `SkinBindings[i].tet` indexes
  `Tetrahedra` and `bary` are barycentric weights for that tet. Because the
  coarse cage is only an envelope, these affine weights may extrapolate
  (in the default asset 550/1368 vertices have all weights ≥0; the minimum is
  about −1.28). A consumer needing non-negative weights should clamp/renormalise
  or use the bone weights; `skin_containment_fraction(&asset)` is exposed.
* `Pins`: two per unilateral muscle group (origin, insertion). Each pins the
  end-cap centre `MuscleVertex` (flag `PINNED|CAP`) to its `Attachment`, whose
  `position` is bit-identical to the landmark and pin position. `direction` is
  the attachment `pull_dir` (unit vector from anchor into the belly).

## Default asset statistics (Balanced DNA)

Measured by `tests/anatomy.rs::statistics_for_report`:

| quantity | value |
|---|---:|
| serialized blob size | **709,888 bytes** (≈693 KiB) |
| seed / DNA | 64 bytes |
| skin vertices / triangles | 1,368 / 2,608 |
| bones | 222 (plus 222 rest matrices, inverse binds, names) |
| landmarks | 153 (74 bilateral kinds × 2 + 5 midline) |
| muscle pairs / unilateral groups | 43 / 86 |
| muscle vertices / triangles | 3,612 / 6,880 |
| fibers / fiber points | 258 / 1,806 (3 fibers × 7 pts per group) |
| tet vertices / tetrahedra | 599 / 1,096 |
| tissue groups / fascia cells / regions | 17 / 17 / 17 |
| fascia vertices / triangles | 582 / 1,096 |
| pins / attachments | 172 / 172 (2 per group) |
| crowd capsules | 17 |

Bone inventory includes skull + mandible, 7 cervical / 12 thoracic / 5 lumbar
vertebrae, sacrum + coccyx, 12 rib pairs each as a 3-segment arc, 3-part
sternum, per-side ilium/ischium/pubis, clavicle, scapula, humerus, radius,
ulna, 2 carpals + 5 metacarpals + 14 phalanges per hand, femur, patella,
tibia, fibula, 7 tarsals + 5 metatarsals + 14 toe phalanges per foot
(222 total).

## Generation pipeline

1. **`dna.rs`** — 64-byte DNA validation, ranges, five presets, FNV-1a
   fingerprint, splitmix64 jitter.
2. **`skeleton.rs`** — `Metrics` derives every proportion from DNA. Spine
   (cervical/thoracic/lumbar with a sagittal curve), skull, sternum, rib arcs,
   pelvis, limbs and hands/feet are built procedurally. 222 bones with
   rest frames/inverse binds. Landmarks are our own 79-kind vocabulary
   (`landmarks.rs`) sampled bilaterally (153 points) and anchored to bones.
3. **`fascia.rs`** — 17 ring-loft tissue cells (head, neck, thorax, abdomen,
   pelvis, paired limb segments), each verified closed and star-shaped, then
   star-tetrahedralized from its centroid. Produces tet positions, tets,
   inverse-rest affine, tet groups, fascia boundary + material regions and one
   crowd capsule per group.
4. **`muscles.rs`** — 43 bilateral pairs from a hand-written table: origin and
   insertion are `LandmarkId`s, a quadratic-Bezier path is bowed per muscle,
   a 5-ring × 8-segment closed loft is generated, tendon weights taper to the
   pinned end-cap vertices, and three 7-point fibre polylines run inside each
   proxy.
5. **`skin.rs`** — multi-component closed skin lofts (torso, head, jaw, neck,
   arms, hands+fingers, legs, feet+toes) with accumulated normals, proxy UVs,
   nearest-4-bone weights and affine barycentric binding to the best tet.
6. **`soa.rs` + `validate.rs`** — canonical serialization and deep validation;
   `AnatomyAsset::from_arrays` re-validates what it built.
7. **`kinematics.rs`** — `shoulder_rhythm(abduction)`, `scapula_pose` (sliding
   on the thorax + upward rotation about a mid-scapula pivot),
   `forearm_supination_transform` / `forearm_pronation_transform` (radius and
   its hand children rotate around the ulna's long axis).

## Validation gates (enforced)

`AnatomyAsset::from_bytes` / `validate()` reject:

* bad magic, version, sizes, directory order, element sizes, misalignment,
  non-canonical offsets, overlapping arrays, non-zero padding/reserved bytes,
  count/header mismatches, DNA fingerprint mismatch, DNA out of range;
* non-finite floats anywhere; non-unit skin/muscle normals; non-unit
  attachment `pull_dir`; out-of-range indices; degenerate triangles;
* non-positive tet volumes, wrong `TetInvRest` affine at any tet vertex;
* bad bone weights (sum ≠ 1), bad bary sums, skin barycentric reconstruction
  error beyond tolerance; parent cycles; multiple/missing roots; non-rigid
  rest frames; rest × inverse_bind ≠ identity;
* muscle group range/gaps, attachment kinds, pin ↔ vertex ↔ attachment
  position equality bit-for-bit, direction agreement, pinned-flag ownership;
* fiber point/direction counts and unit tangents, non-decreasing arc length;
* fascia cells not closed (each directed edge appears once, opposite
  half-edge exists), non-positive cell volume, flag/sentinel checks.

Tests (`cargo test --manifest-path crates/foreplay-anatomy/Cargo.toml --offline`)
cover determinism, bounds, no-NaN, aligned offsets, bit-exact round-trip,
positive tet volumes + inverse affine, fiber/pin invariants, closed fascia,
all five presets and a parameter sweep, invalid DNA, and corrupted blobs
(magic, version, truncation, counts, NaN, bad tet index). Default run: 16
unit tests + 11 integration tests + 1 doctest, all passing.

## Honest limitations / non-gates

* **Stylized proxy**, not a medical device and not anatomically/regulatorily
  certified. No real-subject validation; numbers encode plausible adult
  heuristics derived from stature ratios.
* **Fascia cage is not a convex-cell set**: all 17 cells are closed cell shells
  and validation enforces closure/positive volume; only 1/17 satisfies the
  generator's strict convexity test (flag `FASCIA_CELL_CONVEX`). The union is a
  coarse multi-cell cage that overlaps at joints — not one watertight body.
* **Skin → tet embedding is affine barycentric and may extrapolate** (see
  above; 550/1368 fully inside by the bary≥0 test, min ≈ −1.28). There is no
  guarantee that every skin vertex lies inside a tet. Bone weights are
  nearest-4, normalised, but not manually painted.
* **Skin is a union of overlapping closed loft components** (torso, head, jaw,
  neck, arms, hands+fingers, legs, feet+toes), not a single watertight
  manifold. UVs are cylindrical/loft proxies; seams are not duplicated; there
  are no textures.
* Muscle proxies are tubes (lofted fusiform lofts), not sheet/volume-fitted
  muscles; no muscle sheet wrapping, no per-fibre attachment mapping beyond
  endpoints, no real tissue material calibration. `max_stress_kpa`,
  `tendon_fraction`, `skin_weight`, `activation_scale` and fascia `thickness_m`
  are solver hint parameters, not measured values.
* No facial muscles/viscera/organs, no cloth/collision/contact-solving, no
  dynamic contact-driven scapula/forearm solving (only the kinematic helpers),
  no LODs, no runtime authoring.
* Default seed 0 uses no jitter; other seeds apply tiny symmetric bow/radius
  variation only.

## Provenance & references

All code, landmark vocabulary, tables, radii, proportions and math in this
crate are original to Genny (GPL-3.0 here; also in Foreplay under MPL-2.0). No geometry, textures, code or data
were copied from Z-Anatomy, BodyParts3D, SMPL or any other asset.

Ideas only (cited for context, not code/data):

* SKEL — "From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital
  Humans" (2025), <https://arxiv.org/abs/2509.06607> — joint-centred parametric
  skeleton with biomechanically meaningful degrees of freedom.
* OSSO — "OSSO: Obtaining Skeletal Shape from Outside" (CVPR 2022),
  <https://openaccess.thecvf.com/content/CVPR2022/papers/Keller_OSSO_Obtaining_Skeletal_Shape_From_Outside_CVPR_2022_paper.pdf>
  — skeleton inside skin as a shape-model idea.
* SOMA — "SOMA: From Surface Observations to Muscle Anatomy",
  <https://vcai.mpi-inf.mpg.de/projects/SOMA/> — skin/muscle/skeleton
  relationship and muscle activation ideas.
* Z-Anatomy (<https://www.z-anatomy.com/>) — public anatomy-atlas *landmark
  naming concepts* only; our 79-kind table, positions and meshes are our own.

License: GNU GPL v3 (`LICENSE` at repository root).

## Files

```
crates/foreplay-anatomy/
  Cargo.toml            standalone workspace note + bytemuck
  README.md             this file
  src/lib.rs            public API + generate_anatomy + errors + gates
  src/dna.rs            64-byte AnatomyDna + MorphPreset + limits
  src/soa.rs            canonical ABI, Pod structs, directory, AnatomyAsset, serialize/from_bytes
  src/landmarks.rs      original 79-kind landmark vocabulary
  src/skeleton.rs       Metrics, 222-bone skeleton, landmark sampling
  src/skin.rs           multi-component skin hull, normals/UVs, bindings
  src/muscles.rs        43 pair table, muscle lofts, attachments, pins, fibres
  src/fascia.rs         17 tissue cells, tets/inv-rest, fascia boundary, capsules
  src/validate.rs       semantic validation
  src/kinematics.rs     shoulder rhythm, scapula sliding, forearm pronation/supination
  src/math.rs           tiny deterministic f32 helpers
  tests/anatomy.rs      integration gates + statistics_for_report
```
