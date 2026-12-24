# Genny Pelvis 3-Step Sculpting Workflow

This pipeline shrinks the 3D sculpting lane down to editing a single low-poly
(~99 vertex, 80 quad) Catmull-Clark control cage `.obj` file. Everything else —
subdivision, UV/weight interpolation, `PelvicAnchorFrame` binding,
`PelvicTissueDrive` physiology modulation, `/rig/biped/anatomy` bus coupling,
sacrum-isolated `SO(3)` skinning (`PelvicSkinBinder`), and automated 6-angle
geometry/grazing QA — is handled in pure safe Rust inside `crates/genny-pelvis`
(`GPL-3.0-only`, `#![forbid(unsafe_code)]`).

`EmptySurfaceProvider` remains the default zero-geometry provider in normal
builds.

## 3-Step Workflow

### 1. Export the Starter Quad Cage
```sh
cargo run --release -p genny-pelvis --example pelvis_cage_tool -- \
  export-starter pelvis-cage.obj
```

### 2. Sculpt in Blender (or Any Subd Tool)
- Import `pelvis-cage.obj` (local units of `ischial_span_m`: `+X` left,
  `+Y` outward/inferior, `+Z` anterior).
- Keep the outer `rim` boundary loop at `y = 0` so it remains flush with the
  pelvic floor plane.
- Keep semantic face groups (`rim`, `mons`, `outer_fold`, `inner_fold`, `hood`,
  `vestibule`, `aperture_rim`, `posterior_recess`) so `PelvicParameters` and
  `PelvicTissueDrive` morph the right regions automatically before Catmull-Clark
  subdivision. (Even without group tags, `RegionWeights::infer_from_local_pos`
  provides a smooth positional fallback.)
- Optional semi-sharp creases can be noted as `# crease <v0_zero_based> <v1_zero_based> <weight>`.
- Export back as a quad-dominant Wavefront `.obj`.

### 3. Run One-Command 6-Angle QA & Contact Sheet
```sh
cargo run --release -p genny-pelvis --example pelvis_cage_tool -- \
  qa pelvis-cage.obj --subd 2 --size 512 --render-dir ./qa-renders
```
This runs `SubdCageSurfaceProvider`, checks every 3D geometry & grazing-angle
gate, writes all 6 views (`front`, `three_quarter`, `lateral`, `under`,
`low_front`, `natural_front`) plus a 3×2 `contact-sheet.png`, and exits `0` on
`PASS` or `1` on `FAIL`.

## Default Automated Gate Thresholds (`QaThresholds::default()`)
| Check | Limit | What It Blocks |
|---|---:|---|
| `valid_buffers` | `true` | NaN/Inf, mismatched lengths, OOB indices |
| `unreferenced_vertices` | `0` | Orphan vertices |
| `non_manifold_edges` | `0` | Pinched/torn seams |
| `inconsistent_winding_edges` | `0` | Flipped faces |
| `degenerate_triangles` | `0` | Zero-area slivers |
| `self_intersections` | `0` | Folded/crossing triangles (exact f64 test) |
| `aspect_ratio_p99` / `max` | `<= 4.5` / `<= 9.0` | Paper-thin razor fins (blocks `12.5:1` `+Z` walls) |
| `dihedral_p95_deg` / `max` | `<= 30°` / `<= 75°` | Sharp horizontal/vertical cliff ledges |
| `rim_max_offset_mm` | `<= 0.5 mm` | Floating outer boundary |
| Grazing view `max_row_dy` / `max_col_dx` | `<= 22.0` / `<= 22.0` | Harsh grazing-angle shelf steps on `front`, `three_quarter`, `under`, `low_front` (`lateral` checks silhouette coverage) |
