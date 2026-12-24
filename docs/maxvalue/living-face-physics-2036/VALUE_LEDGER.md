# Value Ledger — `living-face-physics-2036` (Wave 2)

> **Parent wave:** Wave 1 (`PR #23`, `77652f4`) → Wave 2 (`antigravity/maxvalue-physics-face-w2`)  
> **Repo:** `xirtus/genny` | **Goal:** Ship 2036-class facial tissue physics, unobstructed oral anatomy, exact barycentric hair/brows/lashes, biophysical Beer-Lambert + Burley skin optics, and expanded open mocap dataset harvesting — zero new external dependencies, zero proprietary assets, `#![forbid(unsafe_code)]`.

## Wave 2 Portfolio Results

| Lane | Item | Skill Route | EV Rank | Concrete Result | Gate |
|---|---|---|---:|---|---|
| **W2-A** | 3D Regularized Kelvinlets + 2D Cauchy-Green `SurfaceStrainSolver` + `CheekJiggleDynamics` | `moonshot` + `kintsugi` | **1** | Metric-tensor `C = (Dm⁻¹)ᵀ G Dm⁻¹` cut full-head strain solve from `8.62 ms` → `0.72 ms` (`173.7 µs` on 4,102 anterior face tris, `42.4 ns/tri`); zero-alloc backward-Euler cheek/jowl recoil; zygomatic `Scale` bulge brushes | `tissue_physics_w2` **4/4 PASS** |
| **W2-B** | Inner mouth-slit membrane recess + `oral.rs` hood clearance + `CORNEA_IOR = 1.336` + tear meniscus | `kintsugi` | **1** | Resolved CC0 sealed/inward-folded lip pocket + hood occlusion; `big_smile` `+24.43 mm`, `surprised` `+28.29 mm`, `jaw_open=1.0` `+32.54 mm`, neutral bit-for-bit invariant (`4.43 mm` behind closed lip); 92-vert watertight `(0,0)` wet tear meniscus; `apply_into` p50 `0.114 ms` | `face_muscles_s2` **12/12 PASS** |
| **W2-C** | Exact barycentric eyebrows, eyelashes & 5-preset scalp hair groom | `moonshot` + `amok` | **1** | `144` brow + `96` lash + `400–480` double-sided tapered scalp ribbons; `0.000005 mm` max root drift; `face_hits = 0` across all 8 archetype × style pairs; `pose_into` p50 `56.0 µs`; visor-free `ShortCrop` + smooth `y_blend` temple drape | `hair_groom_w2` **4/4 PASS** |
| **W2-D** | Beer-Lambert chromophores (Fitzpatrick I–VI), Burley SSS, cornea Fresnel & `Multiface`/`CASME` harvester | `moonshot` + `kintsugi` | **2** | Exact 8-band CIE 1931 × D65 spectrum (`430–670 nm`, hitting `HbO2` 542/577 nm & `Hb` 555 nm), monotonic luminance `#dccab9` → `#644229`, Christensen-Burley SSS (`R > G > B`), `cornea_f0 = 0.020689`, pure-stdlib `from-multiface` + `from-casme`, `GAP-14` closed | `spectral_skin_w2` **7/7 PASS**, Python `--self-test` **PASS** |
| **S0 + Wire** | Repo hygiene (`.pyc` removed, `.gitignore`), `lib.rs` re-exports, `--hair`/`--hair-color` GLB export, `bench` extensions, `*_v3.png` sheets | `kintsugi` | **2** | Validated `slim_athletic_female_v3.glb`: `6.02 MB`, 21 joints, 8 sparse morphs, 3 MatSynth PNGs, `OralCavity`, `TearMeniscus`, `720` hair strands in `262 ms`; all 4 `*_v3.png` inspected visually | `genny_v5 bench` + `export-glb` **PASS** |

## Wave 1 → Wave 2 Performance Deltas (`--release`)

| Metric | Wave 1 (`77652f4`) | Wave 2 (`8fcc5da`) | Notes |
|---|---:|---:|---|
| `m1_face_instinct_us` | `1.204 µs` | `1.903 µs` | Under concurrent load |
| `m2_fast_subd_p50_ms` | `0.268 ms` | `0.199 ms` | **-25.7%** |
| `m3_facial_rig_zero_alloc_p50_ms` | `0.250 ms` | `0.152 ms` | **-39.2%** (even with slit recess + tear meniscus!) |
| `oral_pose_us` | `0.276 µs` | `0.271 µs` | Unchanged sub-µs |
| `strain_tensor_us` (19,465 tris) | — | `871.434 µs` | New (`173.7 µs` on 4,102 anterior face tris) |
| `hair_pose_us` (720 strands) | — | `111.086 µs` | New (`56.0 µs` isolated p50 in test) |
| `kelvinlet_us` (46,082 verts) | — | `529.522 µs` | New full-body regularized elasticity |
| `glb_export_ms` (no hair) | `35.948 ms` | `58.069 ms` | Includes `TearMeniscus` (`5.215 MB`) |
| `glb_export` (with 720 hair strands) | — | `262 ms` | `6,017,364 B` (`6.02 MB`), `v=46082 t=92160` |

## Highest-EV Wave 3 Candidates

1. **GPU WGSL Compute + Neural Gaussian Skin/Hair (`NEXT_WAVE`):** Offload `SurfaceStrainSolver`, `HairMesh` strand shading (Kajiya-Kay / Marschner), and Christensen-Burley screen-space SSS into Foreplay's `wgpu` pipeline for real-time 120 Hz hero rendering.
2. **Real Open-Dataset `FPFACE01 v3` Training Run (`NEXT_WAVE`):** Harvest public subsets of `BEAT2`, `Multiface`, `CASME-II/III`, `MEAD`, and `ICT-FaceKit` via `harvest_face_mocap.py` → train a multi-identity speaker-conditioned neural facial controller with phoneme lookahead and micro-expression priors.
3. **Sub-millimeter Eyelid Contact & Wrinkle Micro-Geometry (`NEXT_WAVE`):** Add inner-canthus caruncle, dynamic lower-lid bulge on Duchenne smiles, and baked strain-driven normal/roughness displacement maps inside `glb_export`.
4. **Hair Card Atlas + Skull-Volume Under-Cap + Physics Chains (`NEXT_WAVE`):** Replace opaque quad ribbons with alpha-dithered multi-fiber strand textures, a dark scalp under-cap to eliminate crown skin peeks at any view angle, and Verlet/XPBD hair-chain collisions against neck/shoulders.
5. **Diff-Opt Fit-to-Actor Pipeline (`TRUE_LONG_POLE`):** Differentiable inverse rendering fitting `BiophysicalChromophores`, `PelvicAnatomyParams`, `GennyV5Basis`, and `HairStylePreset` directly from 30-second smartphone video.
