# genny-v5

100% watertight, zero-patching, all-quad procedural human generator (`GPL-3.0-only`, `#![forbid(unsafe_code)]`).

## Architecture
- **Base topology (`data/genny_v5_base.fpv5`):** Exported from Blender Studio's **Human Base Meshes Bundle v1.4.1** (`GEO-body_female_realistic`, **CC0 1.0 Public Domain**). `10,582` vertices, `10,570` quads + `20` tris, `0` boundary edges, `0` non-manifold edges.
- **Archetype morph basis (`data/genny_v5_basis.fpb5`):** Compact quantized `i16` (`0.1 mm`) rest-pose vertex deltas for 5 neutral archetypes (`SlimAthleticFemale`, `CurvyFemale`, `HourglassFemale`, `MuscularMale`, `LeanMale`). Zero proprietary meshes, textures, or trademarks are stored in this repository.
- **Native whole-mesh anatomy:** `Neutral` (default, zero genital sculpting), `Female`, and `Male` modes sculpt directly on the locally Red-Green-refined CC0 pelvic floor with `PelvicTissueDrive` modulation — zero patching, zero cutout holes, zero seams.
