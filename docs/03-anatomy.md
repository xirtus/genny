# 03 — Procedural internal anatomy (`foreplay-anatomy`)

**Mode:** ENGINE R&D. **Status:** vertical slice implemented, builds, 28 tests pass.
**Authority:** `crates/foreplay-anatomy` owns generated rest anatomy + its
binary contract. Downstream solver (`foreplay-anatomy` consumer) owns dynamic
deformation. No external asset file, no third-party mesh/texture, no Houdini
content. **License:** GPL-3.0 (this repository). **Crate version:** 1.1.0, blob ABI v1.

## Purpose

Generate a complete, deterministic, asset-free internal human proxy from a
64-byte DNA record, suitable for GPU upload and tet-based soft-body solving:

* adult T-pose skeleton: skull, mandible, 7 cervical + 12 thoracic + 5 lumbar
  vertebrae, sacrum, coccyx, 12 rib pairs × 3 segments, sternum (3), pelvis
  (ilium/ischium/pubis per side), clavicle, scapula, humerus, radius, ulna,
  carpals/metacarpals/phalanges, femur, patella, tibia, fibula,
  tarsals/metatarsals/toe phalanges → **222 bones** for default DNA;
* **43 bilateral superficial muscle pairs** (86 unilateral groups), landmark
  origin/insertion anchors, lofted closed proxy, tendon-weighted ends, pins at
  both caps, 3 internal fibre polylines per group;
* closed **fascia/tissue cage** = 17 independently closed cell shells (head,
  neck, thorax, abdomen, pelvis + paired limb segments) with material regions
  and thickness hints;
* **coarse tetrahedral mesh**: 1,096 tets, 599 vertices, positive orientation,
  per-tet inverse-rest affine, tissue group ids;
* **skin hull**: 1,368 vertices / 2,608 triangles (multi-component lofts:
  torso, head+jaw, neck, arms, hands+fingers, legs, feet+toes) with normals,
  proxy UVs, 4-bone weights, best-tet barycentric binding;
* **crowd capsules**: 17 coarse primitives;
* parametrics: stature, leg ratio, arm span, shoulder/pelvis width, muscle
  mass, body fat, head scale, limb girth, seed; 5 sex-neutral presets
  (`Balanced`, `Slender`, `Robust`, `Athletic`, `Soft`);
* kinematic helpers: `shoulder_rhythm` (2:1 GH:ST, clavicle θ/6),
  `scapula_pose` (sliding on thorax + upward rotation around a mid-scapula
  pivot), `forearm_supination_transform` / `forearm_pronation_transform`
  (radius + hand rotate around the ulna long axis).

## Source layout

| file | role |
|---|---|
| `src/lib.rs` | `generate_anatomy`, `AnatomyError`, `Gates`, re-exports |
| `src/dna.rs` | 64-byte `AnatomyDna`, `MorphPreset`, limits, validation, `fingerprint` |
| `src/soa.rs` | canonical Pod structs, header, directory, `AnatomyAsset`, `AnatomyArrays`, layout validation, `serialize`/`from_bytes`/`as_wgpu_bytes` |
| `src/landmarks.rs` | original 79-kind landmark vocabulary (`LandmarkId`, `LANDMARK_DEFS`) |
| `src/skeleton.rs` | `Metrics`, `HandLayout`/`FootLayout`, 222 bones, rest matrices, inverse binds, 153 landmark samples |
| `src/fascia.rs` | tissue cells, star tetrahedralization, `TetInvRest` computation, fascia boundary + regions, capsules |
| `src/muscles.rs` | `MUSCLE_SPECS` table (43 pairs), muscle lofts, fibre polylines, attachments, pins |
| `src/skin.rs` | skin lofts, normals, UVs, bindings |
| `src/validate.rs` | semantic checks run by `from_bytes`/`validate` |
| `src/kinematics.rs` | shoulder rhythm, scapula motion, forearm rotation |
| `src/math.rs` | internal deterministic f32 vec/mat helpers |
| `tests/anatomy.rs` | integration gates + `statistics_for_report` |

`Cargo.toml`: `bytemuck = "1.25.2"` (derive) only. `edition = 2024`,
`rust-version = "1.95"`. It currently has its own `[workspace]` table because
the root workspace is lead-owned. On integration add the member to root and
delete the `[workspace]` table (keep the crate's Cargo.lock disposable).

## Canonical blob contract (ABI v1) — for solver / renderer / skin-transfer

Read `crates/foreplay-anatomy/src/soa.rs` for full field docs and flag
constants. Summary:

```
0     AnatomyHeader      128 B   magic [u8;8]="FPANATOM", version u16=1,
                                  header_bytes=128, flags, total_bytes,
                                  directory_offset=128, directory_count=30,
                                  data_offset=1088, dna_hash, 20 counts
128   [ArrayDesc; 30]    960 B   {role:u32, element_bytes:u32, count:u32,
                                  offset:u32, flags=0, reserved:[u32;3]}
1088  arrays ...                 16-byte aligned; contiguous with <=15 B zero pad
```

All array offsets are absolute from blob start, 16-byte aligned, canonical
order. `AnatomyAsset` owns `Vec<u128>` (16-byte aligned) so every accessor
returns a zero-copy slice of that allocation. `as_wgpu_bytes()` returns the
same bytes (len = `header.total_bytes`) for `queue.write_buffer`; storage
buffer offset alignment rules still apply to any manual sub-slices.
`from_bytes()` copies to aligned storage and runs full validation.
`serialize()` is bit-exact on repeat and after round-trip.

Roles (index = directory order):

```
0 RestPositions [f32;4]      1 RestNormals [f32;4]      2 RestUv [f32;2]
3 SkinTriangles [u32;3]      4 SkinBindings (64B)      5 Bones (64B)
6 BoneRestMatrices [f32;16]  7 BoneInverseBind [f32;16] 8 BoneNames [u8;32]
9 MusclePairNames [u8;32]    10 MuscleGroups (64B)     11 MuscleVertices (56B)
12 MuscleTriangles [u32;3]   13 MuscleFibers (16B)     14 FiberPoints [f32;4]
15 FiberDirections [f32;4]   16 TetPositions [f32;4]   17 Tetrahedra [u32;4]
18 TetInvRest [f32;12]       19 TetGroups u32           20 TissueGroupNames [u8;32]
21 Landmarks (32B)           22 Attachments (56B)      23 Pins (48B)
24 FasciaVertices [f32;4]    25 FasciaTriangles [u32;3] 26 FasciaCells (32B)
27 FasciaRegions (32B)       28 Capsules (48B)         29 Dna (64B, count 1)
```

Pod records (sizes compile-time asserted):

* `SkinBinding { bones:[u32;4], weights:[f32;4], tet:u32, _reserved:[u32;3], bary:[f32;4] }` — 64 B.
  `bary` is λ0..λ3 in the tet's vertex order; reconstruction from rest_positions
  is validated. **May be negative** (affine extrapolation; see limitations).
* `Bone { parent, name_id, flags, _reserved, head:[f32;4], tail:[f32;4], radius_m, length_m, _reserved2:[u32;2] }` — 64 B.
  `parent == u32::MAX` (`NO_PARENT`) for the single `root`. `flags`:
  LEFT=1, RIGHT=2, AXIAL=4, APPENDICULAR=8, SESAMOID=16.
* `MuscleGroup { pair, side, flags, _reserved, first_vertex, vertex_count,
  first_triangle, triangle_count, first_fiber, fiber_count, origin_attachment,
  insertion_attachment, max_stress_kpa, tendon_fraction, rest_volume_m3,
  activation_scale }` — 64 B. One row per **side**; `pair` indexes
  `muscle_pair_names`; `side`: 0 left (+X), 1 right (−X). Group flags:
  SUPERFICIAL=1, DEEP=2, BIPENNATE_PROXY=4, TENDONS_BOTH_ENDS=8.
* `MuscleVertex { position:[f32;4], normal:[f32;4], group:u32, flags:u32,
  tendon_weight, skin_weight, u, v }` — 56 B. Vertex flags: PINNED=1,
  TENDON=2, INSERTION_SIDE=4, ORIGIN_SIDE=8, CAP=16. `u` around loft (0..1),
  `v` along fibre (0..1).
* `Fiber { group:u32, first_point:u32, point_count:u32, flags:u32 }` — 16 B;
  `CENTERLINE=1`. `FiberPoints`: xyz + normalized t; `FiberDirections`:
  unit tangent xyz + cumulative arc length (m).
* `LandmarkPoint { landmark_id:u32, bone:u32, side:u32, flags:u32, position:[f32;4] }` — 32 B.
* `Attachment { muscle_group, kind, landmark, bone, position:[f32;4],
  pull_dir:[f32;4], area_m2, flags }` — 56 B. `kind` 0 origin, 1 insertion;
  `pull_dir` unit anchor→belly direction.
* `Pin { vertex, muscle_group, attachment, kind, position:[f32;4],
  direction:[f32;4] }` — 48 B. `vertex` is the group end-cap centre; positions
  equal the attachment and landmark bit-for-bit.
* `FasciaCell { group, first_vertex, vertex_count, first_triangle,
  triangle_count, flags, _reserved:[u32;2] }` — 32 B. flags CLOSED=1,
  CONVEX=2 (CONVEX only when verified — default 1/17).
* `FasciaRegion { group, material, first_cell, cell_count, first_triangle,
  triangle_count, thickness_m, flags }` — 32 B. Materials: SUPERFICIAL=0,
  DEEP_INVESTING=1, INTERMUSCULAR=2, CRANIAL=3.
* `Capsule { a:[f32;4], b:[f32;4], radius:f32, flags:u32, group:u32,
  name_id:u32 }` — 48 B. flags CROWD_PRIMARY=1.
* `AnatomyDna` — 64 B fields listed in README/`dna.rs`.

Conventions: right-handed, +Y up, +Z anterior, +X character-left, T-pose,
palms down. Row-major `[f32;16]` matrices, column-vector; translation at
indices 3/7/11. WGSL matrices are column-major → transpose or index
`m[col*4+row]`. Tet affine is row-major 3×4: λ1..λ3 = row·[x,y,z,1],
λ0 = 1−Σ. The renderer's `asset_bridge` transposes its 3×3 linear part into
the solver's column-major `Dm⁻¹` upload. `Tetrahedra` rows `[v0..v3]` have
positive signed volume.

Tissue group ids (same namespace for `TetGroups` and `FasciaCells::group`):

```
0 head, 1 neck, 2 thorax, 3 abdomen, 4 pelvis,
5/6 upper_arm.L/R, 7/8 forearm.L/R, 9/10 hand.L/R,
11/12 thigh.L/R, 13/14 shin.L/R, 15/16 foot.L/R
```

`TISSUE_GROUP_NAMES` exported; `TET_GROUP` is per-tet (`tet_groups()[i]`).

## DNA & presets

`AnatomyDna` (Pod, 64 B) fields: `seed:u64`, `stature_m`, `leg_ratio`,
`arm_span_ratio`, `shoulder_width_ratio`, `pelvis_width_ratio`,
`muscle_mass`, `body_fat`, `head_scale`, `limb_girth`, `preset:u32`,
`flags:u32`, `reserved:[u32;3]`. Ranges are in `dna::limits`; invalid DNA is
rejected by `generate_anatomy` with `AnatomyError::DnaOutOfRange` /
`DnaInvalid`. Defaults: 1.75 m, leg 0.522, span 1.0, shoulder 0.236,
pelvis 0.176, mass 1.0, fat 0.18, head 1.0, girth 1.0, preset Balanced.
`seed` drives tiny symmetric bow/radius jitter (splitmix64); seed 0 gives the
un-jittered default.

Presets are **sex-neutral** starting points (`MorphPreset::Balanced`,
`Slender`, `Robust`, `Athletic`, `Soft`).

## Measured default counts (Balanced, seed 0)

```
blob bytes             709,888   (≈693 KiB)
skin verts/tris        1,368 / 2,608
bones                  222       (+ 222 rest matrices, inverse binds, names)
landmarks              153       (74 bilateral kinds ×2 + 5 midline; 79 kinds)
muscle pairs/groups    43 / 86
muscle verts/tris      3,612 / 6,880
fibers / points        258 / 1,806   (3 × 7 per group)
tet verts / tets       599 / 1,096
tissue groups          17
fascia verts/tris      582 / 1,096
fascia cells/regions   17 / 17
pins / attachments     172 / 172   (2 per group)
capsules               17
fascia convex cells    1 / 17      (closed cells 17/17)
skin bary all ≥ 0      550 / 1,368  (min bary ≈ −1.282)
```

Data offset = 1088; last array (Dna) ends at 709,888. Exact per-array
counts/offsets are printed by the `statistics_for_report` integration test and
are always available via `asset.directory()` / `asset.header()`.

## Generation invariants & validation gates

`AnatomyAsset::from_bytes()` / `validate()` enforce:

* layout: magic, version, header/directory sizes, canonical contiguous aligned
  offsets, matching element bytes/counts/header fields, zero padding/reserved,
  DNA fingerprint; every count equals array lengths;
* finiteness everywhere; unit normals; unit attachment `pull_dir`; UV finite;
* bones: single root, parent acyclic, rest frame orthonormal det=1, rest
  translation = head, rest×inverse_bind = identity, length = |tail−head|;
* skin: triangle indices/degeneracy; binding weights sum 1, bone ids valid;
  tet index valid, bary sum 1, rest position reconstructed to 2e-4·stature;
* tets: distinct valid vertex ids, strictly positive volume, `TetInvRest`
  maps all four vertices to the unit barycentric triple within 3e-3;
* muscles: contiguous group ranges, triangle vertices inside their group,
  attachments of correct kind, volume > 0, stress/tendon fraction sane;
  vertex ranges/weights; triangles; fiber point ranges contiguous, point/dir
  counts, unit directions, non-decreasing arc length;
* landmarks valid ids/bones/sides; attachments equal landmark positions and
  share the bone; pins have kind matching attachment, pin position ==
  attachment position == vertex position exactly, direction == pull_dir,
  vertex belongs to group and carries PINNED; every PINNED vertex is in pins;
* fascia cells: ranges in bounds, triangles use only cell vertices, every
  directed edge occurs once and has its opposite half-edge (closed oriented
  shell), volume > 0, `FASCIA_CELL_CLOSED` set; regions valid;
* capsules endpoints/radius/group/name id/flags; names valid non-empty.

Tests cover: determinism (same DNA bytes → identical blob; seed changes blob
and remains valid), bounds/no-NaN, aligned offsets, bit-exact serialize ↔
from_bytes round-trip, positive tet volume + inverse affine, fiber/pin
invariants, closed fascia, all five presets + a parameter sweep, invalid DNA,
and corrupted blobs (magic, version, truncate, directory count, NaN, bad tet
index). See `tests/anatomy.rs`; run:
`cargo test --manifest-path crates/foreplay-anatomy/Cargo.toml --offline`.

## Honest limitations (non-gates)

* Stylized anatomy proxy — **not medically or regulatorily certified**, no
  subject validation. Proportions/radii are heuristics.
* **Fascia cage: closed cell shells, not a convex-cell set** (1/17 convex flag).
  The union is multi-cell, overlaps at joints, not one watertight envelope.
* **Skin→tet barycentric binding is affine and may extrapolate**: 550/1368
  vertices fully inside a tet (bary ≥0), min bary ~ −1.282. Consumers can
  clamp/renorm or use the 4-bone weights. `skin_containment_fraction(&asset)`
  exposes the fraction. Solver should use `TetInvRest` directly for per-tet
  deformation rather than assuming non-negative embedding weights.
* Skin is multiple overlapping closed lofts; not a single manifold; UV seams not
  duplicated; no textures/material textures; no facial muscles/viscera.
* Muscle proxies are tube lofts; no sheet wrapping, no true pennation geometry,
  no per-fibre attachment maps beyond polylines/endpoints. Stress/tendon/skin
  weights and fascia thickness are hint parameters.
* Kinematic helpers are geometric approximations, not a contact solver;
  no dynamic coupling to the tet mesh (downstream solver owns that).
* No crowd LOD beyond 17 capsules; no streaming or compression.

## Alternatives considered (design rationale)

1. **Header + offset-table SoA blob** (chosen) — one storage buffer, zero-copy
   typed views, alignment-safe, extensible by role; rejected: separate
   `Vec<Vec<T>>` (no single wgpu upload) and JSON/msgpack (GPU-hostile).
2. **Hardcoded compiled constants** — rejected: DNA variation needed.
3. **Embedded/researched asset meshes** — rejected: licensing boundary and
   mission (original math only).
4. **Ellipsoid-only body** — rejected as unrecognizable; chose multi-loft hull.
5. **Single watertight skin manifold via marching cubes/remesh** — too costly
   for this pass; multi-component lofts chosen, honesty recorded.
6. **Full convex decomposition / Voronoi tet cage** — rejected for scope;
   17 star-shaped closed cells with centroid star-tets.
7. **Spring-mass muscle proxies only** — rejected: tets + inverse-rest affine
   provide solver-ready volumetric deformation; fibers stored for direction.
8. **Landmark positions fixed by named table only in code** — chose to store
   per-asset `LandmarkPoint` samples and anchor attachments to them.
9. **Per-pair single merged group** — rejected: per-side rows (86) needed for
   independent left/right activation.
10. **Quaternion pose solver / IK** — deferred; analytic kinematic deltas for
    scapula and radius/ulna only.
11. **Per-bone mesh proxies** — deferred; bones carry head/tail/radius (capsule
    proxies) and crowd capsules exist separately.
12. **Baked binary via serde** — rejected: bytemuck Pod types + manual layout
    checker gives zero-copy plus strict validation.

## Provenance (ideas only; no assets/code copied)

* SKEL, "From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital
  Humans" — https://arxiv.org/abs/2509.06607
* OSSO, "OSSO: Obtaining Skeletal Shape from Outside" (CVPR 2022) —
  https://openaccess.thecvf.com/content/CVPR2022/papers/Keller_OSSO_Obtaining_Skeletal_Shape_From_Outside_CVPR_2022_paper.pdf
* SOMA, "SOMA: From Surface Observations to Muscle Anatomy" —
  https://vcai.mpi-inf.mpg.de/projects/SOMA/
* Z-Anatomy — https://www.z-anatomy.com/ — landmark naming concepts only.

All landmark definitions, positions, proportions, radii, meshes, math and
tables are original to this repository. No copied Z-Anatomy/BodyParts3D
meshes/textures, no Houdini assets/code. License: GPL-3.0 (this repository).

## Integration notes

* Lead: add `"crates/foreplay-anatomy"` to root workspace members; delete the
  crate `[workspace]` table; root lockfile authoritative.
* Renderer: upload `as_wgpu_bytes()` into one `STORAGE | COPY_DST` buffer and
  index arrays using `asset.directory()` offsets (or build views on CPU).
  Normals/positions are `[f32;4]`; row-major matrices need WGSL transpose.
* Solver: per-tet rest affine `tet_inv_rest` (λ1..3), tet vertices/indices,
  groups, skin bindings (may extrapolate), pins (anchor constraints), fibres
  (directions/arc length), attachments (anatomical anchors), tissue group ids.
* Skin transfer: `rest_positions/normals/uv`, `skin_triangles`,
  `skin_bindings` (bone weights + tet + bary), muscle tendon/skin weights.
* Kinematics: use `shoulder_rhythm`, `scapula_pose`, `forearm_*_transform`
  (deltas pre-multiply the rest bone matrices).
