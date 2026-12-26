# BASELINE — Root-Cause Anatomy Audit & `xirtus/genny` ↔ `xirtus/physi` Split Blueprint

- **Target Repo:** `/Users/xmacbookm5/Projects/deluxeSoftware/genny` (`main @ f9635e1`)
- **Base Cage Verified:** `crates/genny-v5/data/genny_v5_base.fpv5` (`10,582` verts, `10,590` polys, `h = 1639.3 mm`, `crotch_y = 760.8 mm`, `sc_base = 0.9531`)
- **Subdivision Pipeline:** Pre-CC `1-to-3` all-quad patch (`pelvic_sculpt.rs:141-407`) + `FastSubdStencil` **level-1 Catmull-Clark only** (`cage.rs:762-805`, `opts.subd_levels = 1`; fallback Red-Green is skipped because `pelvic_meta.refined_all_quad = true`, `cage.rs:815`).
- **QA Render Pose:** `make_pelvis_inspect_pose()` (`bin/genny_v5.rs:791-796`) abducts `ThighL/ThighR` by `±0.36 rad` (`±20.6°`) on Multi-Angle, Physiology Sweep, and AAA Controls sheets; `qa_pelvis_report.json` passes all numeric gates (`strict_pass: true`, `fidelity_pass: true`) while missing all 7 visual defects below.

---

## 1. Male Penoscrotal "Still Compressed / Tight Squeeze" (Crops 0, 3, 4)

### 1.1 Exact `file:line` Root Causes

| # | Defect Mechanism | Exact Location | Measured Geometric Proof (`BaseCage` → `sc = 1.0`) |
|---|---|---|---|
| **M1** | **Two separate `4×4` rectangular extrusion holes separated by an un-extruded 1-row saddle (`r = 4..=5`)** | `pelvic_sculpt.rs:1214` (`shaft_loop`: `r=0..4, c=1..5`) & `pelvic_sculpt.rs:1375` (`scro_loop`: `r=5..9, c=1..5`) | Leaves a `13.5 mm` non-extruded host-grid strip (`dY = 6.8 mm, dZ = 11.7 mm`) between ventral shaft rim `r = 4` and anterior scrotal rim `r = 5`. Topologically forces two separate stalks instead of one unified penoscrotal mass. |
| **M2** | **Paired adjacent valence-5 corners on `r = 4` & `r = 5` trigger Catmull-Clark inward saddle pull** | `pelvic_sculpt.rs:647-693` (`open_rect_cavity_on_grid`), `fast_subd.rs:170-189` (CC vertex rule) | Every hole corner (`grid[4][1]`, `grid[4][5]`, `grid[5][1]`, `grid[5][5]`) jumps from valence 4 → **valence 5** (`3` host + `2` tube quads) and sits 1 edge apart (`r=4` ↔ `r=5`). CC pulls adjacent valence-5 saddle vertices inward toward the concave centroid, carving a permanent horizontal pinch crease separating shaft and sac into two lobes. |
| **M3** | **Severe hourglass width bottleneck (`57.4 → 30.1 → 24.5 → 32.8 → 62.4 mm`) inherited from narrow female base cage** | `pelvic_sculpt.rs:1255` (`collar_rx`), `1396-1422` (`+3.0 mm` widen), `1460-1522` (`max_abs_x` clamps), `1540-1546` (`scro_rings`) | Base cage (`GEO-body_female_realistic`) is only **`27.7 mm` wide (`c=0..6`)** at `r = 6`, so `c=1..5` is only **`18.5 mm` raw (`24.5 mm` widened)**. Compare widths top-to-bottom: shaft `ring0` = **`46.4 mm` Rest / `57.4 mm` Peak** → `r = 4` rim clamped to **`≤ 32.6 mm`** (`outer_x_r4 * 0.82`) → `r = 5` rim clamped to **`≤ 30.1 mm`** (`outer_x_r5 * 0.80`) → `r = 6..7` scrotal waist = **`24.5 mm`** → `scro_rings[0]` (`host_b = 0.66`) = **`~32.8 mm`** → `scro_rings[3]` mid-sac = **`62.4 mm`**. |
| **M4** | **Incomplete Z/Y web projection with steep quadratic lateral drop-off** | `pelvic_sculpt.rs:1456-1524` (`w4`, `blend_w`, `center_w`) | `r = 4` blends only `w4 = 0.34..0.48` toward `ring0_ventral` at midline (`c=3`) and drops by `1 - 0.62*x^2` to **`0.13`** at `c = 1, 5`; `r = 5` blends `0.54..0.66` at midline and drops by `1 - 0.50*x^2` to **`0.27`** at `c = 1, 5`, leaving a recessed lateral/ventral cleft directly beneath the elevated shaft collar. |
| **M5** | **Rigid `Pelvis` collar trap + asymmetric thigh cradle widen + active PSD lateral squeeze in `Walk`/`Run`/`DeepSquat`** | `pelvic_sculpt.rs:1174-1208` (cradle skips `patch_band`, widens `transition_verts` only `+1.8 mm`), `1439-1445` (locks `c=0,6` to 100% `Pelvis`), `cage.rs:1899-1903` (`apply_hanging_pelvic_clearance_psd`) | Outer thighs widen `+17.5 mm` while the patch stays trapped at `27.7 mm` (`|x| ≤ 16 mm` rigid Pelvis); flexing thighs swing medially into the rigid scrotal rim (`worst_max_stretch = 3.538` DeepSquat, `3.593` HighLegLift in `qa_pelvis_report.json`). Worse, `cage.rs:1900-1901` explicitly applies **`tuck_x = -p0.x * 0.06` (-6% lateral inward crush)** and **`shift_y = -11.5 mm`** downward stretch below `hip_y - 97 mm`, pinching and elongating the narrow `24.5 mm` neck during gait & squat. |

### 1.2 Architectural Fix Direction (for `xirtus/physi`)
- Replace the two separate `4×4` openings + `r = 4..5` flat bridge with a **single unified penoscrotal base opening (`r = 0..=9`)** that extrudes 1–2 **shared continuous penoscrotal plinth rings** (`44–52 mm` lateral width, zero interior valence-5 saddle seam), then bifurcates smoothly off the anterior-superior vs inferior-ventral faces of the plinth into the shaft and inflated scrotal sac.
- Remove the negative `tuck_x` inward pinch in `cage.rs:1900`, widen `patch_band` + `transition_verts` monotonically with the male thigh cradle (`38–46 mm` base width), and transition `c = 0, 6` cleanly instead of locking a narrow `16 mm` cliff.

---

## 2. Female "Strange Side Lines" & Missing Vulvar Micro-Anatomy (Crops 1, 2, 5, 6)

### 2.1 Root Cause of Diagonal Parallel Corduroy Side Lines (Crops 1 & 6)

| # | Mechanism | Exact Location | Exact Geometric & Shading Evidence |
|---|---|---|---|
| **F1** | **4-Quad Exterior Transition Ring Valence-6 / Valence-3 Diagonal Chevron Chain** *(Primary Smoking Gun)* | `pelvic_sculpt.rs:365-397` (`subdivide_quad_patch_1to3`) | Along BOTH lateral sides of the Female `2×5` patch (`c = 0` & `c = 6`), 5 coarse exterior quads per side (`3412/8629`, `3503/8720`, `2895/8112`, `3508/8725`, `3499/8716`, spanning `z = +80 → -50 mm`) are each split into 4 quads via **flat bilinear** `p1, p2` (`[A,B,p1,p2], [B,C,m1,p1], [p1,m1,m2,p2], [p2,m2,D,A]`). Every shared outer vertex along the lateral vulva/perineum (`v = 3561, 8820` at `z=+30 mm`; `v = 3710, 8969` at `z=-0.5 mm`; `v = 3785, 9044` at `z=-30 mm`) jumps from valence 4 → **valence 6**, immediately paired with **valence-3** `p1, p2` and alternating `~35–45°` diagonal edges (`B–p1`, `A–p2`). Flat-interpolated `p1, p2` sink inward off the curved medial-thigh saddle, creating a corrugated chain of diagonal facets after level-1 CC. |
| **F2** | **`CavityAoGraph` Paints Dark Shading Stripes Directly Along the Diagonal Transition Facets** | `pelvic_shading.rs:366-399` (`compute_vertex_cavity`), `558-578` (`multi_bounce_crease_ao_rgb`) | Concavity onset is ultra-sensitive (`smoothstep(0.018, 0.115, h_curv)` + `1 - ao_hor^2.6`). At valence-6 outer poles and sunken valence-3 `p1, p2` chords along `c = 0, 6`, 1-ring/2-ring concavity triggers localized dark Crease AO bands that visually trace every diagonal transition edge as parallel corduroy stripes! |
| **F3** | **Curvature-Guarded Fairing Ignores `12–32°` Ripples + Sharp `y_inguinal_crease` Weight Cutoff Under `±20.6°` Inspect Abduction** | `pelvic_sculpt.rs:782` (`y_inguinal_crease`), `745-792` (`smooth_inguinal_bounded_weights`), `2656` (`fair_pelvic_roi(..., 34.0, 52.0)`), `bin/genny_v5.rs:791-796` | `fair_pelvic_roi` only touches edges with dihedral `> 34°` (leaving `12–32°` corduroy ripples untouched). Meanwhile `y_inguinal_crease(x) = crotch_y + 0.006 + 0.88*(|x|-0.020)` is a sharp linear diagonal cutoff for harmonic weight relaxation; under `make_pelvis_inspect_pose()` (`ThighL/R ±0.36 rad`), the valence-6 outer vertices pull laterally against rigid `c=2..4` Pelvis, sharpening the diagonal ridges. |
| **F4** | **`HipPelvisMuscleRig` Abduction Tendon Cord Cliff at `|x| = 32 mm`** | `hip_muscles.rs:606-630` (`gen_x_excl = 0.032*sc`, `groin_guard`), `1070-1097` (`AdductorLongus` / `Gracilis` cords `+3.5–3.8 mm`) | During `inspect_pose` (`±20.6°`) and `WideAbduction` (`±41.3°`), `AdductorLongus` & `Gracilis` raise a `+3.5 mm` proximal cord immediately outside `|x| = 32 mm` next to the `0 mm` genital exclusion zone (ramping over only `20 mm`), adding a secondary parallel lateral ridge beside the posterior vulva/perineum. |

### 2.2 Exact Female Patch Vertex Resolution & Edge Spacing (Measured in `mm`)

Pre-CC grid is `6 × 15` (`1-to-3` of `2 × 5` coarse); Post-CC level-1 (`FastSubdStencil::builtin_female()`) is **`12 × 30`**.

| Row `r` (pre-CC) | Anatomical Role (`pelvic_sculpt.rs:1829-1955`) | Total Patch Width (`c=0..6`) | `dx` Pre-CC | **`dx` Post-CC** | `dr` Pre-CC | **`dr` Post-CC** | `c = 0..3` X coords (`mm`) |
|---:|---|---:|---:|---:|---:|---:|---|
| `r = 0..2` | Mons / Anterior Commissure | `42.4 mm` | `7.07 mm` | **`3.54 mm`** | `14.92 mm` | **`7.46 mm`** | `[-21.2, -14.1, -7.0, 0.0]` |
| `r = 3` | Clitoral Hood Arch Peak | `42.5 mm` | `7.08 mm` | **`3.54 mm`** | `13.53 mm` | **`6.77 mm`** | `[-21.2, -14.1, -7.0, 0.0]` |
| `r = 4` | **Clitoral Glans (`grid[4][3]` = 1 vert!)** | `37.5 mm` | `6.26 mm` | **`3.13 mm`** | `13.53 mm` | **`6.77 mm`** | `[-18.8, -12.5, -6.2, 0.0]` |
| `r = 5` | **Upper Vestibule / Urethral Meatus (1 row!)** | `32.6 mm` | `5.44 mm` | **`2.72 mm`** | `13.53 mm` | **`6.77 mm`** | `[-16.3, -10.9, -5.4, 0.0]` |
| `r = 6..8` | **Vestibule Hole (`c=2..4`) & Labia Minora (`c=2,4`)** | **`27.7–28.1 mm`** | `4.62–4.68 mm` | **`2.31–2.34 mm`** | `11.09 mm` | **`5.55 mm`** | `[-13.9, -9.2, -4.6, 0.0]` |
| `r = 9` | Posterior Fourchette (hole bottom rim) | `28.3 mm` | `4.71 mm` | **`2.36 mm`** | `10.22 mm` | **`5.11 mm`** | `[-14.9, -10.0, -5.2, -0.3]` |
| `r = 10..11` | Perineal Body | `32.5–36.8 mm` | `5.42–6.13 mm` | **`2.71–3.07 mm`** | `10.22 mm` | **`5.11 mm`** | `[-17.0, -11.5, -6.0, -0.6]` |
| `r = 12..14` | Anal Sphincter Hole (`c=2..4`) | `41.0–48.6 mm` | `6.84–8.10 mm` | **`3.42–4.05 mm`** | `11.76 mm` | **`5.88 mm`** | `[-21.3, -14.5, -7.8, -1.1]` |

### 2.3 Why Female Vulva Reads as an Oval Hole Missing Real 3D Anatomy (Crops 1, 2, 5, 6)

1. **The Vestibule Extrusion Hole Literally Consumes the ONLY Labia Minora Columns (`c = 2, 4`)** (`pelvic_sculpt.rs:1886-1903` vs `1954` & `1975-1988`):
   - `c = 2, 4` are sculpted as "labia minora" (`+2.8..+6.2 mm` out), then `open_rect_cavity_on_grid(polys, &patch, 6, 3, 2, 2)` deletes the quads inside `c ∈ 2..=4, r ∈ 6..=9` so **`c = 2` and `c = 4` ARE the aperture boundary loop (`vest_loop`)**, which is then beveled inward (`+0.4–0.6 mm` along `vest_in_dir`) and corner-pinched (`su = 0.84, sv = 0.88`). Result: **zero independent 3D folded labia minora leaf** (needs ≥ 3 columns per side: lateral wall → thin rounded crest → medial mucosal face, PLUS an interior vestibule wall).
2. **Zero Interlabial Sulcus Column & Half-Width Labia Majora** (`pelvic_sculpt.rs:1870-1884`, `2252`):
   - Total patch width at `r = 6..9` is only **`27.7–28.3 mm`** (`±13.9 mm`), narrower than a single real adult labium majus (real bilateral majora span **`±28–36 mm`**, `56–72 mm` total width!).
   - `c = 1` (`-9.5 mm`, the ONLY majora peak column) is directly edge-adjacent to `c = 2` (`-4.8 mm`, hole rim) with **zero sulcus column between them**, and `c = 0` (`-14.2 mm`) is frozen at 0 displacement. Post-CC `sulcus` in `sculpt_native_pelvis` (`pelvic_sculpt.rs:2252`) is only `-0.45 mm` deep — completely invisible.
3. **Resolution Physically Too Coarse for Clitoral Complex, Frenulum, Urethral Meatus / Skene's Cushion, & Vestibular Bulbs:**
   - **Clitoral glans + overhanging hood + frenulum**: real glans is `4–6 mm × 5–7 mm` under a `2–3 mm` thick double-layered hood overhang. Currently **`grid[4][3]` is 1 single pre-CC vertex** at **`6.77 mm` post-CC AP spacing** (`3.13 mm` ML) — geometrically impossible to form an overhanging hood fold, recessed sub-preputial pocket, distinct rounded glans tubercle, and paired frenulum bands (`pelvic_sculpt.rs:1906-1921`).
   - **Urethral meatus & Skene's periurethral cushion**: real structure is `4–6 mm` wide sitting `15–20 mm` inferior to the clitoral glans. Currently **`r = 5` is a single pre-CC row** (`6.77 mm` post-CC AP), sculpted only as a `-0.8 mm` flat dip (`pelvic_sculpt.rs:1923-1925`) — **zero** urethral meatus or Skene's cushion geometry.
   - **Vestibular bulbs & Bartholin's glands**: **zero** lateral vestibular-bulb swelling geometry/sub-zone drive around the introitus walls and **zero** posterior-lateral (4/8 o'clock) Bartholin's moisture localization.
   - **Minimum Target Resolution for `xirtus/physi`:** Widen the female vulvar patch laterally by 1 coarse column per side (`4 × 5` coarse → `±34–38 mm` covering full labia majora + genitocrural crease!) and use **local `1-to-5` / 2-stage adaptive all-quad refinement (`~1.0–1.5 mm` post-CC spacing across hood/glans/minora/vestibule, `0` flat-bilinear valence-6/3 side rings!)** OR a dedicated high-density anatomical sub-patch stitched cleanly along the natural genitocrural & gluteal creases!

---

## 3. Public `xirtus/genny` ↔ Private `xirtus/physi` Repo Split Blueprint

### 3.1 Workspace & File-by-File Ownership Boundary

| Crate / File (`xirtus/genny`) | Destination | Exact Role & Refactor Note |
|---|---|---|
| `crates/foreplay-anatomy/` | **STAYS Public `xirtus/genny`** | Sex-neutral 222-bone / 43-muscle / fascia proxy (`MPL-2.0`/cleanroom). |
| `crates/foreplay-drape/` | **STAYS Public `xirtus/genny`** | Cloth & garment drape. |
| `crates/foreplay-motion/` | **STAYS Public `xirtus/genny`** | BVH, `InstinctBus`, `RigClass`, `FPACK02` container (mesh-free generic bus). |
| `crates/foreplay-people/` | **STAYS Public `xirtus/genny`** | General people/jiggle framework. |
| `crates/foreplay-physiology/` | **STAYS Public `xirtus/genny`** | Whole-body physiology + mesh-free `RegionalPlugin`, `OrganCoupling`, `PelvicTissueDrive` (`src/plugin.rs`). Zero geometry. |
| `crates/foreplay-skin/` | **STAYS Public `xirtus/genny`** | General 17-region living skin model. |
| `crates/genny-tissue/` | **STAYS Public `xirtus/genny`** | General soft-tissue solver. |
| `crates/genny-v5/src/{cage,fast_subd,fitter,presets,face_muscles,oral,hair_groom,hip_muscles,living,skin_synth,spectral_skin,tissue_physics,retarget,glb_export,lib}.rs` | **STAYS Public `xirtus/genny`** *(cleaned)* | Public `genny-v5` ships **Neutral / Mannequin-only** by default + exposes a clean zero-geometry **`PelvicAnatomyHook` / `PelvicCageExtension` trait** (cage refinement hook, post-CC hook, `FastSubdStencil` custom topology constructor, micro-joint GLB hook). Strip hardcoded `extrude_male_genitalia`, `sculpt_female_cage_topology`, `sculpt_native_pelvis` Male/Female branches, `apply_hanging_pelvic_clearance_psd` genital offsets, and `builtin_male`/`builtin_female` from public `genny-v5` into `xirtus/physi`. |
| `crates/genny-v5/src/wiggy_xpbd.rs` | **STAYS Public (generic XPBD) OR Shared** | Core `WiggyXpbdSolver` is general soft-tissue XPBD (breasts/cheeks/glutes/cloth); keep generic XPBD in `genny-v5` or `genny-tissue`, keep genital ROI builders (`build_pelvic_wiggy_solver`) in `xirtus/physi`. |
| `crates/genny-v5/src/pelvic_sculpt.rs` | **MOVES to Private `xirtus/physi`** | All Male/Female genital cage refinement, extrusion, vulvar/penoscrotal sculpting, and post-CC genital mucosa/cavity sculpting. |
| `crates/genny-v5/src/hydrostatic_tissue.rs` | **MOVES to Private `xirtus/physi`** | Corpora cavernosa / spongiosum / vestibular-bulb / clitoral-crura hydrostatic pressure & cross-section mechanics. |
| `crates/genny-v5/src/pelvic_shading.rs` | **MOVES to Private `xirtus/physi`** *(generic `CavityAoGraph` + ACES + dual-lobe GGX can stay/share in `genny-v5`)* | All genital micro-zones (`LabiaMajora`, `LabiaMinoraMucosa`, `GlansCorona`, `ScrotalRugae`, `PerinealRaphe`, `AnalRosette`, `MonsFollicle`, dorsal vein normal, genital `MatsynthPelvicAtlas`) move to `xirtus/physi`. |
| `crates/genny-v5/src/pelvic_micro_rig.rs` | **MOVES to Private `xirtus/physi`** | Articulated Male (`Shaft0..4`, `PrepuceSleeve`, `ScrotumRoot`, `TestisL/R`) & Female (`LabiaMajora/Minora`, `ClitoralHood`, `VestibuleRing`, `IntroitusDeep`, `PerinealBody`, `AnalSphincter` + new `ClitoralGlans`, `VestibularBulbL/R`, `SkeneCushion`) micro-rigs. |
| `crates/genny-v5/src/pelvic_live.rs` | **MOVES to Private `xirtus/physi`** | `PelvicLiveDriver`, `LivingPelvisRig`, genital ROI delta tables. |
| `crates/genny-v5/src/anatomy_contracts.rs` & `anatomy_action.rs` | **MOVES to Private `xirtus/physi`** | 14+ channel genital action controller, `HydrostaticPressures`, `FidelityDefectMetrics`. |
| `crates/genny-v5/src/pelvic_instinct.rs` & `pelvic_instinct_bridge.rs` | **MOVES to Private `xirtus/physi`** *(generic `RigBonePartition` / multi-class BVH folder trainer stays in `genny-v5`)* | Genital `/rig/biped/anatomy` dataset, trainer, `PelvisInstinctBridge`. |
| `crates/genny-v5/src/pelvis_qa.rs` + `bin/genny_v5.rs` (`qa-pelvis`, `train-pelvis-instinct`) + `examples/genny_v5_pelvis_proof.rs` + genital `tests/*pelvi*`/`hydrostatic_sculpt_w1`/`anatomy_action_w1` | **MOVES to Private `xirtus/physi`** | Dedicated `physi-cli` (`qa-pelvis`, `train-pelvis-instinct`, visual proof sheets, strict defect gates). |
| `crates/genny-pelvis/` (all 16 files: `physiology.rs`, `anchors.rs`, `bus.rs`, `surface.rs`, `procedural.rs`, `subd.rs`, `cage_provider.rs`, `skin_frame.rs`, `inverse_fit.rs`, `shape_space.rs`, `body_inverse.rs`, `body_compose.rs`, `live_conformer.rs`, `qa.rs`, `adapters.rs`, `lib.rs`) | **MOVES to Private `xirtus/physi`** *(or splits: keep only zero-geometry `RegionalPlugin`/`PelvicTissueDrive` already in `foreplay-physiology` + a minimal `PelvicAnatomyPlugin` trait in `genny-v5`!)* | `genny-pelvis` already declares itself the external `GPL-3.0-only` regional pelvic plugin crate; relocating it wholesale into private `xirtus/physi` (depending on public `xirtus/genny` crates via path/git) keeps public `xirtus/genny` 100% clean, mannequin-only, and zero-explicit-anatomy! |

### 3.2 `genny-pelvis` / `foreplay-physiology` Contract Extensions Required in Private `xirtus/physi`

Currently `foreplay-physiology::plugin` exposes `PelvicTissueDrive` (`7` scalars: `perfusion`, `engorgement`, `compliance_scale`, `moisture`, `temp_delta_c`, `color_shift`, `pelvic_floor_tone`) and `OrganCoupling` (`7` hemodynamic/autonomic scalars), while `genny-pelvis` exposes `PelvisPhysiologyPlugin`, `PelvicSurfaceProvider`, and `PelvicParameters` (`12` generic fold/aperture scalars). **Keep `foreplay-physiology::plugin` untouched (stable public ABI)** and layer a rich **`PhysiCompartmentDrive` + `PhysiAnatomyParams`** inside private `xirtus/physi`:

1. **Clitoral Complex (Crura / Body / Glans / Hood / Frenulum):**
   - Physiology state: `clitoral_crura_kpa` (deep cavernous tumescence lifting anterior vestibular roof), `clitoral_glans_engorgement` (`0..1`), `clitoral_hood_retraction` (`0..1`, sliding prepuce cuff), `clitoral_frenulum_tension`.
   - Morphometry params: `clitoral_glans_size_mm` (`4–7 mm`), `hood_overhang_ratio` (`0..1`), `hood_fold_thickness_mm`.
2. **Vestibular Bulbs (Bilateral Erectile Cushions flanking Introitus):**
   - Physiology state: `vestibular_bulb_kpa_l/r` (paired cavernous engorgement swelling lateral introital walls & narrowing/cushioning distal canal on arousal + pulsing with `bulbospongiosus`).
   - Morphometry params: `vestibular_bulb_fullness`.
3. **Skene's Glands & Urethral Meatus (Anterior Periurethral Cushion):**
   - Physiology state: `skene_cushion_turgor` (`0..1`, gently elevating the anterior periurethral sponge between clitoral frenulum and introitus), `skene_secretion`.
   - Morphometry params: `urethral_meatus_recess_mm`, `skene_cushion_prominence`.
4. **Bartholin's Glands (Posterior-Lateral Introitus 4 & 8 O'Clock Secretion Sources):**
   - Physiology state: `bartholin_moisture_l/r` (`0..1`, lagged behind arterial perfusion) driving **spatially localized fluid-film / wet-mucosa clearcoat gradients** emanating from the posterior-lateral vestibule rather than uniform flat wetness across the whole vulva.
5. **Outer Labia Majora, Dedicated Interlabial Sulcus, & Pleated Labia Minora:**
   - Physiology state: `labia_majora_edema` & `labia_majora_parting` (`0..1`), `labia_minora_vasocongestion` (`0..1`, independent Beer-Lambert flush + thickness swell).
   - Morphometry params: `majora_width_mm` (`25–34 mm` per side), `majora_anterior_commissure_fullness`, `interlabial_sulcus_depth_mm` (`4–7 mm`), `minora_protrusion_mm`, `minora_pleat_amplitude`, `minora_asymmetry_lr`, `fourchette_height`.
6. **Continuous Male Penoscrotal Web & Unified Plinth:**
   - Physiology state: `p_cavernosa_kpa`, `p_spongiosum_kpa`, `bulbourethral_moisture` (meatal pre-ejaculate sheen), `dartos_tone`, `cremaster_l/r`.
   - Morphometry params: `penoscrotal_plinth_width_mm` (`46–54 mm`), `penoscrotal_web_height` (`0..1`, continuous ventral webbing from shaft collar into anterior scrotum with zero saddle dip), `scrotal_neck_fullness`, `scrotal_asymmetry_lr_mm`, `foreskin_coverage`.

---

## 4. Cleanroom Morphometry & Local Reference Inventory

- **Cleanroom Project Docs (`/Users/xmacbookm5/Projects/deluxeSoftware/genny/docs/`):**
  - `03-anatomy.md`: 222-bone / 43-muscle-pair / 17-cell fascia cleanroom spec (`stature=1.75 m`, `pelvis_width_ratio=0.176`).
  - `pelvis-sculpting-workflow.md`: 3-step cage workflow & automated 3D QA gate thresholds (`dihedral p95 <= 30° / max <= 75°`, `aspect p99 <= 4.5`, `self_ix = 0`).
  - `audits/pelvis-aaa-audit/GAP_LEDGER.md`, `amok/pelvis-instinct-kintsugi/{GAP_LEDGER.md, qa_pelvis_report.json}`: historical metric baselines (current Female `majora_relief=14.80 mm`, `introitus_depth=23.51 mm`, `worst_max_stretch=2.976`; Male `shaft_len=135.55 mm`, `scrotal_w=66.55 mm`, `male_base_flare=1.258`, `worst_max_stretch=3.593`).
  - `megawaves/pelvis-{v5-perfection,10of10,aaa-2036}/MEGAWAVE_PLAN.md` & `moonshots/inverse-subd-genny/`: cleanroom inverse-subd & rigging plans.
- **Local Reference Files (`/Users/xmacbookm5/Projects/Persona/anatomy/` — DO NOT COPY, reference study only):**
  - `GN_Tools_2.8.23.zip`, `V_and_A_V1_hhlseWs.blend`, `Wiggy_0.2.1.blend`, `penis_simple_v2.2.blend` (already cleanroom-modeled functionally via `wiggy_xpbd.rs` and `anatomy_action.rs`; zero assets copied).
- **Published Adult Anatomical Morphometry Targets (Cleanroom Clinical Ranges for `xirtus/physi`):**
  - **Female:** Labia majora combined width `55–75 mm` (`±28–37 mm`), length `75–95 mm`, interlabial sulcus depth `4–7 mm`; labia minora fold thickness `2.5–4.5 mm`, protrusion `5–20 mm`; clitoral glans `4–6 mm` W × `5–7 mm` L under `2–3 mm` thick overhanging prepuce hood + paired `2 mm` frenulum bands; glans-to-urethral-meatus `15–22 mm`; urethral meatus / Skene's cushion `4–6 mm` wide; introitus AP `20–30 mm`, ML `8–16 mm` (closed cleft at rest, parting on engorgement/abduction); perineal body `25–35 mm`.
  - **Male:** Unified penoscrotal base/plinth width `46–56 mm` (monotonic from pubic root → ventral web → scrotal sac, zero `< 35 mm` hourglass neck); flaccid shaft length `90–115 mm`, erect `140–175 mm`, mid-shaft diameter `30–38 mm` (flaccid → erect); continuous anterior penoscrotal web smoothly bridging ventral shaft collar into anterior scrotum (`0` horizontal saddle crease); bilateral scrotal width `58–68 mm`, vertical drop `60–75 mm` with `4–6 mm` left-lower asymmetry.
