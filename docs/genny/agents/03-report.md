# Subagent 03 report — procedural anatomy generator

**Agent:** anatomy-generator (Subagent 3) · **Mode:** ENGINE R&D · **Status:** complete vertical slice, compiling + tested.
**License:** MPL-2.0, crate version 1.1.0, blob ABI v1. **No root manifests, Cargo.lock or unrelated files touched. No commit.**

## Deliverables (new paths only)

```
crates/foreplay-anatomy/Cargo.toml
crates/foreplay-anatomy/Cargo.lock          (crate-local, disposable)
crates/foreplay-anatomy/README.md
crates/foreplay-anatomy/src/lib.rs
crates/foreplay-anatomy/src/dna.rs
crates/foreplay-anatomy/src/soa.rs
crates/foreplay-anatomy/src/landmarks.rs
crates/foreplay-anatomy/src/skeleton.rs
crates/foreplay-anatomy/src/skin.rs
crates/foreplay-anatomy/src/muscles.rs
crates/foreplay-anatomy/src/fascia.rs
crates/foreplay-anatomy/src/validate.rs
crates/foreplay-anatomy/src/kinematics.rs
crates/foreplay-anatomy/src/math.rs
crates/foreplay-anatomy/tests/anatomy.rs
docs/genny/03-anatomy.md
docs/genny/agents/03-report.md
```

**Integration caveat:** because root Cargo.toml is lead-owned and does not list
the crate, the crate has its own `[workspace]` table at the bottom of its
Cargo.toml so it builds/tests now. When adding `"crates/foreplay-anatomy"` to
the root workspace, **delete that `[workspace]` table**; a package cannot be a
member of two workspaces. The crate-local Cargo.lock is disposable; root lock
stays authoritative. Dependency: `bytemuck 1.25.2` (`derive`), already in root
lock. Rust edition 2024, rust-version 1.95, current toolchain 1.96.

## Commands / evidence

```
cargo test --manifest-path crates/foreplay-anatomy/Cargo.toml --offline
```

Result: **16 unit tests + 11 integration tests + 1 doctest = 28 passed, 0
failed** (last run ~2–3 s). No root-target builds were run. `#![forbid(unsafe_code)]`.

Statistics printed by `tests/anatomy.rs::statistics_for_report --nocapture`:

| quantity | value |
|---|---:|
| blob bytes | **709,888** |
| skin verts / tris | 1,368 / 2,608 |
| bones | 222 |
| landmarks | 153 (79 kinds: 74 bilateral ×2 + 5 midline) |
| muscle pairs / groups | 43 / 86 |
| muscle verts / tris | 3,612 / 6,880 |
| fibers / fiber points | 258 / 1,806 |
| tet verts / tets | 599 / 1,096 |
| tissue groups / fascia cells / regions | 17 / 17 / 17 |
| fascia verts / tris | 582 / 1,096 |
| pins / attachments | 172 / 172 |
| capsules | 17 |
| fascia convex-flag cells | **1 / 17** (closed 17/17) |
| skin bindings with all bary ≥ 0 | **550 / 1,368** (min ≈ −1.282) |

## Public API

```rust
pub fn generate_anatomy(dna: &AnatomyDna) -> Result<AnatomyAsset, AnatomyError>;
pub struct AnatomyDna { /* 64-byte #[repr(C)] Pod */ }
pub enum MorphPreset { Balanced, Slender, Robust, Athletic, Soft }
pub use soa::{AnatomyAsset, AnatomyArrays, AnatomyHeader, ArrayRole};
pub use landmarks::{LANDMARK_DEFS, LandmarkDef, LandmarkId, landmark_name};
pub use fascia::TISSUE_GROUP_NAMES;
pub fn skin_containment_fraction(asset: &AnatomyAsset) -> f32;
pub struct Gates; // TET_MESH_VALIDATED, FASCIA_CLOSURE_VALIDATED, FIBER_PINS_VALIDATED,
                  // SKIN_BINDING_IS_AFFINE_EXTRAPOLATION_ALLOWED,
                  // REGULATORY_OR_MEDICAL_CERTIFIED = false
pub enum AnatomyError { DnaOutOfRange{..}, DnaInvalid{..}, BlobTooShort{..}, BadMagic,
                        UnsupportedVersion{..}, InvalidBlob(String) }

// AnatomyAsset:
serialize() -> Vec<u8>; from_bytes(&[u8]) -> Result<Self, AnatomyError>;
from_arrays(AnatomyArrays) -> Result<Self, AnatomyError>;
validate() -> Result<(), AnatomyError>; as_bytes(); as_wgpu_bytes() -> &[u8];
header(); directory(); dna(); bone_name(i); muscle_pair_name(i); tissue_group_name(i);
rest_positions(), rest_normals(), rest_uv(), skin_triangles(), skin_bindings(),
bones(), bone_rest_matrices(), bone_inverse_bind(), bone_names(),
muscle_pair_names(), muscle_groups(), muscle_vertices(), muscle_triangles(),
muscle_fibers(), fiber_points(), fiber_directions(),
tet_positions(), tetrahedra(), tet_inv_rest(), tet_groups(), tissue_group_names(),
landmarks(), attachments(), pins(), fascia_vertices(), fascia_triangles(),
fascia_cells(), fascia_regions(), capsules()

// kinematics.rs:
shoulder_rhythm(abduction_deg) -> ShoulderRhythm;
scapula_pose(&AnatomyAsset, side, ScapulaMotion { elevation_deg, protraction_deg, upward_rotation_deg }) -> Option<[f32;16]>;
forearm_supination_transform(&AnatomyAsset, side, angle_rad) -> Option<[f32;16]>;
forearm_pronation_transform(...) -> Option<[f32;16]>;
```

## Canonical contract (already reported early to lead + solver-architect)

One 16-byte-aligned blob: `AnatomyHeader` (128 B: magic `b"FPANATOM"`, version
1, header_bytes 128, flags, total_bytes, directory_offset 128,
directory_count 30, data_offset 1088, dna_hash, 20 counts) + `[ArrayDesc;30]`
(960 B: role, element_bytes, count, offset, flags, reserved) + 30 contiguous
16-byte-aligned arrays. 30 roles include all requested arrays (skin rest
positions/normals/uv/weights, skin triangles/bindings, bones + rest matrices +
inverse binds + names, muscle pairs/groups/vertices/triangles/fibers/points/
directions, tetrahedra + positions + inv-rest + groups, tissue group names,
landmarks, attachments, pins, fascia vertices/triangles/cells/regions,
capsules, DNA). Element types are `#[repr(C)] bytemuck::Pod + Zeroable` with
sizes compile-asserted.

Key conventions: right-handed +Y up / +Z anterior / +X character-left T-pose
palms down. Row-major `[f32;16]` matrices, column-vector; translation at
3/7/11. `Tetrahedra` positive signed volume. `TetInvRest` = row-major 3×4
`[A|b]`: λ1..3 = A·x+b, λ0 = 1−Σ, corresponding to tet vertex order. Side
0 left (+X), 1 right (−X), 2 center. `NO_PARENT = u32::MAX`; KIND_ORIGIN 0,
KIND_INSERTION 1. All offsets/alignments/counts and field docs in `soa.rs`
(the source of truth). Zero-copy: `AnatomyAsset` stores `Vec<u128>`;
accessors cast slices into that allocation; `as_wgpu_bytes()` gives the
16-byte-aligned upload slice of length `header.total_bytes`.

## Validation results

* All semantic/layout gates in `validate.rs` pass on the default asset and on
  all 5 presets + parameter sweep (stature 1.60, leg .49, span .93, shoulder
  .27, pelvis .22, mass 1.6, fat .36, head 1.1, girth 1.2, seed 0xDEADBEEF).
* Determinism: identical DNA → identical blob bytes; seed 1 vs seed 2 differ
  and both validate. `serialize` twice equal; `from_bytes(serialize())`
  re-serializes bit-exactly.
* Checks: layout/canonical offsets/aligned starts; finite floats; no NaN;
  unit normals; positive tet volumes (1096/1096, sum ≈ 0.03–0.07 m³) and
  inverse-rest affine recovery at each tet vertex; skin bary reconstructs rest
  position; bone rest×inverse_bind = identity; single root, acyclic parents;
  pin position == attachment position == vertex position bit-for-bit; 2 pins
  per group, 3 fibers × 7 points per group; closed fascia shells (17/17),
  positive cell volumes; all 17 tet groups populated.
* Rejection tests: bad magic, bad version, short blob, truncated blob,
  directory count corruption, NaN position, out-of-range tet index, invalid
  DNA (NaN stature, fat .99) all return `Err`.

## Limitations / honest non-gates

* Stylized proxy only — **not** medical/regulatory certified, no subject
  validation.
* **Fascia cage = 17 independent closed cell shells, NOT a convex-cell set**:
  only 1/17 passes the strict convexity test (`FASCIA_CELL_CONVEX`); the union
  is multi-cell and overlaps at joints (not single watertight).
* **Skin→tet binding is affine barycentric best-tet; may extrapolate**:
  550/1368 vertices have all bary ≥0; min bary ≈ −1.282. Solver should use
  `TetInvRest` directly / bone weights or clamp-renormalise; this is not a
  guarantee of containment. `skin_containment_fraction` exposes the ratio.
* Skin is multiple overlapping closed loft components (not a watertight
  manifold); UVs are proxy cylindrical/loft coordinates with no duplicated
  seams; no textures.
* Muscle lofts are tubes (5 rings × 8 segments + 2 caps), not anatomically
  fitted sheets; stress/tendon fraction/skin weight/activation/thickness are
  solver hint parameters, not measurements. No viscera, facial muscles, cloth,
  collision or contact-driven dynamics; kinematic helpers are geometric
  approximations only (scapula rotation pivot is mid-scapula; shoulder rhythm
  is the linear 2:1 θ/3 split with θ/6 clavicle contribution; forearm rotates
  radius+hand about ulna axis).
* The 17 "tissue cells" are coarse envelopes (some oversized at joints);
  skin bary extrapolation and generous cell shapes are deliberate trade-offs
  for this pass.

## Provenance

Original procedural math/tables only. No external asset files; no copied
Z-Anatomy/BodyParts3D meshes or textures; no Houdini assets or code. Cited
ideas only: SKEL (arXiv 2509.06607), OSSO (CVPR 2022), SOMA
(vcai.mpi-inf.mpg.de/projects/SOMA/), Z-Anatomy landmark naming concepts.
Detailed provenance/licence/validation notes in crate `README.md` and
`docs/genny/03-anatomy.md`.

## Integration notes for lead / other agents

* Add crate to root members (lead), remove crate `[workspace]`, regenerate root
  lockfile as needed (only bytemuck new dep). Do not add GPL deps.
* Solver: header + directory offsets → bind one storage buffer; read
  `bones`/rest matrices (row-major!), `tet_positions`, `tetrahedra`,
  `tet_inv_rest`, `tet_groups`, `skin_bindings`, `pins`, `muscle_groups/
  vertices`, `fiber_points/directions`, `attachments`, `capsules`.
* Renderer: same buffer; skin triangles + rest positions/normals/uv; muscle
  triangles; fascia triangles; bone head/tail/radius for capsule rendering.
* Skin transfer: `skin_bindings` (4 bones + weights, tet + bary),
  `muscle_vertices` tendon_weight/skin_weight, `rest_*`.
* `kinematics.rs` helpers return row-major 4×4 deltas to pre-multiply bone rest
  matrices; `apply_delta` helper. Validated shoulders: +40° upward rotation
  moves the glenohumeral head upward; forearm π rotation preserves ulna-axis
  distance and flips the radius perpendicular offset.
* If a consumer wants 256-byte WebGPU dynamic offsets: use `asset.as_bytes()`
  copy into an aligned buffer offset; blob base is 16-byte aligned.
