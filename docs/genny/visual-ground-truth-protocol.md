# Visual ground-truth capture protocol — Otto / Otis

**Status: protocol only — no Houdini captures were run and no reference images exist in this repository.** A human with Houdini Apprentice executes these steps manually outside the repo. Houdini is not installed on the research machine, so the procedure is based on SideFX's public manuals, not a tested local UI session. Version-sensitive wording is flagged rather than guessed.

**Protocol version:** 1.0. **Documentation checked:** 2026-12-21. **Baseline:** Houdini 22.0 manuals; Houdini 21+ required for Otis/Otto. Record the actual build and any UI-name difference in the manifest.

**Evidence basis:** SideFX [Introduction to muscles and tissues](https://www.sidefx.com/docs/houdini/muscles/overview.html), [Test Geometry: Otto](https://www.sidefx.com/docs/houdini/nodes/sop/testgeometry_otto.html), [Otto Muscle and Tissue Simulation](https://www.sidefx.com/docs/houdini/muscles/muscle_ottomuscletissuesim.html), [Otis configure and simulation](https://www.sidefx.com/docs/houdini/muscles/otissimulation.html), [Skin post-processing](https://www.sidefx.com/docs/houdini/muscles/skinpostprocessing.html), [Skin Deform](https://www.sidefx.com/docs/houdini/nodes/sop/skindeform.html), [Apprentice edition page](https://www.sidefx.com/get/try-houdini/), and [Apprentice FAQ](https://www.sidefx.com/faq/apprentice/). All were accessed 2026-12-21. Parameter semantics are collected in [`01-houdini-otis-dissection.md`](01-houdini-otis-dissection.md); items marked **[P]** below are Foreplay protocol decisions, not Houdini documentation.

## 0. Non-negotiable boundaries

- Use **Houdini Apprentice only for personal, non-commercial study**. Its listed limits include 1920×1080 rendering, a render watermark (except `.picnc` files), no third-party renderers, no Houdini Engine, and `.hipnc` scene format [Apprentice page/FAQ]. Do not remove or crop the watermark.
- Work in a private directory **outside this repository**, e.g. `$HOME/private/foreplay-captures/otto-v1/`. Create the manifest there with the helper in [`scripts/genny/houdini/`](../../scripts/genny/houdini/README.md). Never add `.hipnc`, caches, images, videos, textures, HDA/unpacked geometry, or exported joint data to the repo.
- Use only the **built-in Otto test geometry and built-in Otis recipes** shipped with the installed Apprentice. Do not download or import user `.hip` files, Houdini Apprentice assets from the web, Houdini Engine content, or proprietary characters.
- No Houdini Python, `hython`, batch import, or `.hipnc` parsing. The helper script only writes/validates a manifest and hashes PNGs; it never opens Houdini scene files.
- Preserve original render files unmodified. Save a full-resolution RGBA render per shot; do not paint out the watermark, retouch, denoise, or AI-upscale it.

## 1. Prepare one fixed Apprentice scene

These are manual GUI actions. Exact menu wording can differ by build; if it does, record the actual label in the manifest rather than silently changing the protocol.

1. Launch Houdini Apprentice, start a fresh scene, and note the exact version/build in **Help → About**. Set the timeline to **24 fps** and the render/output size to **1920×1080**, pixel aspect **1.0**. Houdini workflow docs require 1 unit = 1 metre for these assets [Muscle setup / Preparing geometry].
   SideFX states the Otis solver is not available in Houdini Core; its Apprentice page describes Apprentice as working like the full Houdini FX edition subject to the edition restrictions. This was not tested locally. If the Otis node is missing or greyed out in your Apprentice build, stop and record the build/licence rather than substituting the legacy Vellum workflow.
2. Place the built-in **Test Geometry: Otto Muscle and Tissue Simulation** recipe from the geometry-context tab menu (**Character FX → Muscles → Otis Muscle and Tissue Simulation** per official Muscle setup page). This is the official recipe that already wires Otto, bones, muscle setup, fascia/tissue switches, Otis configure/solver, and skin post-processing [recipe page]. If starting from a single Test Geometry: Otto node, export the appropriate built-in skin, simulation muscles, skeleton/organs and animation; do not substitute third-party geometry.
3. In the recipe, set `switch_sim_tissue` **Select Input** to `1` for **`tissue_setup`** (fused core+shell, the primary reference). Optionally repeat the whole capture with Select Input `2` (`sliding_tissue_setup`) as a separate run ID. Record the choice. Default `0` is fascia only and cannot drive the final skin pass correctly [recipe page].
4. Leave the official recipe geometry/remesh/solver defaults untouched; this is the reference configuration. Record the Houdini build, recipe name, `switch_sim_tissue`, and every non-default change. Make sure `otissolver1` is in memory-cache/auto-resimulation mode or that you deliberately reset and re-cook after changes. Record the frame range. The current docs' suggested starting point is **Substeps 40 at 24 fps, Iterations 10**; record the actual values. The Otto recipe's substep count depends on file frame rate (24 fps gives 40, 60 fps gives 16), so do not assume a constant expression.
5. Keep the render skin, tissue/muscle, bones visible per pass below. Hide Otto's **Shorts** for the reference passes so clothing is not part of the silhouette **[P]**. Use no floor, no external props, no ray-geo debug geometry in the beauty/metric render. Disable wrinkles and any manual Shot Sculpt fixes for the baseline (`switch_add_wrinkles` → 0), so the reference measures muscle/tissue/skin-slide deformation rather than artistic finishing. Record the settings.
6. Follow the recipe's T-pose/start-frame notes: simulation starts from T-pose and needs preroll. Use the recipe's `Blend` and `Rest Blend` setup or reset the simulation after changing pose/range. Do not compare frames from one pose range to another scene's ranges. For each pose suite start from the same rest geometry, reset the solver cache, and let it simulate from T-pose. Record source frame, start frame and whether the capture is **kinematic only** or **after Otis solve**. The primary ground truth must be the Otis-simulated result after Skin Deform.
7. For the primary skin contact sheet, turn **Skin Sliding** on at `skindeform1` (the recipe's standard configuration) and leave it on for all poses in that suite. Do not change it between candidate and reference. Record any other skin-deform setting you change.
8. Keep the Otto rig's own controls for posing. Do not edit the simulation points or move the rendered skin separately. Set the desired target pose using the rig controls/APEX Scene Animate that the recipe exposes; use the official animation flow if available. If a control name differs by build, write down the mapping.
9. Set the renderer to **Karma CPU** (record the actual product/version if Karma XPU/CPU is shown differently) for all captures. Use **24 fps**. Do not mix renderers between reference and candidate suites.

The official recipe's optional `Test Geometry: Otto Muscle Transfer` branch is **not** needed for the Otto ground truth. Do not use the Broot target or imported assets. The built-in Otto `Body Builder` clip is also **not** the protocol animation; create the poses below.

## 2. Units, cameras, framing, and poses [P]

### 2.1 Fixed measurement frame

At rest, open the skin/geometry spreadsheet and record:

- `H_rest`: world-space height from the lowest point of the bare skin foot to the top of the head (metres). Set the world origin `O` at the midpoint between the feet on the ground plane, `+Y` up. SideFX documents the Y-up ground normal default as `<0,1,0>`. If your scene origin differs, translate the camera target by the recorded delta; do not move the character.
- `F`: horizontal unit vector pointing from `O` toward the nose (front). `L`: horizontal unit vector from `O` toward the character's anatomical left. Record both vectors numerically. Do not assume Otto faces −Z without checking the scene.
- `T = O + (0, H_rest/2, 0)` (full-body target). Do not refit framing per pose.

All cameras are static, unparented to the rig, no shake/no animated camera, **orthographic**, no depth of field, no motion blur, and no tilt except the specified 3/4 elevation. Use one camera object per named view and store its exact transform. The aspect is 16:9 with square pixels.

| Camera name | Position / direction | Orthographic vertical span |
|---|---|---|
| `front_ortho` | on `+F` side of `T`, looking along `−F` | `1.25 × H_rest` |
| `back_ortho` | on `−F` side, looking along `+F` | `1.25 × H_rest` |
| `left_ortho` | on `+L` side, looking along `−L` | `1.25 × H_rest` |
| `right_ortho` | on `−L` side, looking along `+L` | `1.25 × H_rest` |
| `three_quarter_left_ortho` | camera azimuth **35°** from `F` toward `L`; elevation **+8°** above horizon; look at `T` | `1.25 × H_rest` |

Set the orthographic horizontal span to `(16/9) × vertical span` (Houdini's `Ortho Width` is the horizontal width unless a build names it differently; verify visually). A `1.25 H` vertical span leaves the 80%-height figure inside the frame and reserves margins for the Apprentice watermark. For 3/4, compute the view ray as the negative of `cos(8°)(cos(35°)F + sin(35°)L) + sin(8°)up`; place the camera at target minus that ray times any convenient distance. Keep the target at `T` and the same ortho span.

Close-ups use the same orientation and orthographic setup but a smaller vertical span:

| Close-up name | Look direction | Target | Vertical span |
|---|---|---|---|
| `cu_biceps_left_front_ortho` | front (`−F`) | midpoint of the left shoulder and elbow joint positions **in the current held pose**; for the curl ramp use the final held curl-pose midpoint for every phase | `0.30 × H_rest` |
| `cu_torso_left_three_quarter_ortho` | 3/4-left, 8° elevation | midpoint of the left shoulder and left hip joints in that held pose | `0.55 × H_rest` |
| `cu_thigh_left_lateral_ortho` | from `+L` toward `−L` | midpoint of the left hip and knee joints in the squat hold | `0.42 × H_rest` |

Record the chosen world target in the manifest for each close-up. Do not crop or zoom in an image editor; zoom in Houdini by changing the orthographic span before rendering. If a target moved between poses, log both values. The only intentionally moving-target comparison is **between poses**, never between a reference and candidate of the same shot.

### 2.2 Canonical poses

**Live calibration note (Houdini 22.0.540 Apprentice, 2026-12-22).** The
recipe as instantiated uses `testgeometry_otto.animation=0` (the only embedded
clip, **Body Builder**) with `addanimation=1`. Its frame 1 is a relaxed
**A-pose** with arms sloping down, not a horizontal T-pose. Do not label that
frame `tpose` without first producing the rig's true rest T-pose and logging
it. The first real Otis frame-1 pass is documented separately in
[`05-houdini-live-session.md`](05-houdini-live-session.md); it is a useful
default-clip review baseline only.

All timings are at 24 fps. Pose definitions are requirements on joint motion; use the rig controls, not geometry edits. Log the actual joint transform matrices for every sampled frame in a private `pose_targets_private.json` alongside the manifest (outside the repo); these are the exact input for reproducing the pose in another engine. Record degrees only if the Houdini control reads them directly and say which axis/convention they use.

1. **`tpose`** — the rig's true rest T-pose, no extra deformation. Use the simulation's reference frame after reset. One still, source frame recorded (normally the start frame). This is the neutral silhouette and contact-sheet baseline.
2. **`bicep_curl` / `bicep_curl_hold`** — starting from T-pose, lower the arms to the settled sides, then symmetrically flex both elbows to **90°** so the forearms point forward and the wrists remain straight. Keep shoulders neutral/slightly abducted, chest upright, feet planted. Set muscle activation/tension to maximum at the final curl (or use the recipe's activation setup if the pose drives it). Do not use a shoulder press. **Ramp:** 24 frames, frames 0→24, source-frame sample phases **0, 4, 8, 12, 16, 20, 24**. **Hold:** keep the frame-24 pose through source frame **36**; capture the hold at frame 36. Frame 0 is the T-pose start of the same run. State whether activation is keyed by pose, by rig, or by hand; keep it identical across candidates.
3. **`squat_hold`** — from T-pose over 24 frames, plant both feet at shoulder width, lower the pelvis straight down with a **90° knee flexion** and **90° hip flexion** (thighs parallel to the floor), torso upright, arms reaching forward at shoulder height. Keep feet flat and the horizontal root position fixed. Hold through frame 36; capture at frame 36. Do not rest on the toes. Record pelvis height (should drop by roughly the leg-length geometry, not by a protocol-fixed number).
4. **`run_cycle`** — an in-place **16-frame loop** at 24 fps (phases 0–15), no horizontal root translation, fixed world cameras, feet returning to the same contact at phase 16. Use a brisk run with ~90° elbows and opposite arm/leg swing. Phase semantics: 0 left foot contact; 2 left mid-stance; 4 left push-off; 6 flight; 8 right contact; 10 right mid-stance; 12 right push-off; 14 flight. Loop horizontally and vertically in a repeatable cycle; record the mean pelvis height and vertical range. Capture phases **0, 2, 4, 6, 8, 10, 12, 14**. Do not let root motion carry the character out of the fixed camera frame.

These are **protocol pose specifications**, not claims about SideFX's built-in Body Builder clip. They deliberately stress biceps, abdomen/hip tissue, and periodic acceleration.

## 3. Render passes, colour, and naming

### 3.1 Metric pass (primary, colour-independent)

- Renderer: Karma CPU; 1920×1080; 24 fps.
- Override the render skin with a **constant white emission/unlit surface** (or render the geometry coverage as a matte) on a **transparent/black** background with **alpha enabled**, **no lights, no shadows, no textures, no SSS, no displacement/normal maps, no floor**. 32 samples, **denoise off**, motion blur off, DoF off, no adaptive sampling; no film grain. Preserve the Apprentice watermark.
- Save 8-bit **RGBA PNG** in linear-to-sRGB display encoding for viewing, but use the **alpha channel**, not RGB brightness, as the silhouette. Threshold at `alpha ≥ 0.5`. If a build cannot write alpha, render the same camera/pose as a pure white-on-black emission matte named the same shot with `_matte.png` and use luminance `≥ 0.5`; record that method. Never combine matte and beauty rows.
- The full image is evidence. The **metric region of interest** is the inset rectangle recorded in the manifest (`metric_roi_xyxy_px`, y down) chosen from the actual image so the whole posed figure lies inside it and the Apprentice watermark is excluded. A reasonable starting box for the specified framing is `[0.05W, 0.06H, 0.95W, 0.92H]`; confirm it visually. `excluded_watermark_bbox_xyxy_px` records the excluded area. Do not alter the image; mask only inside the evaluator. If excluding the watermark would cut the figure, mark that shot not metric-evaluable rather than painting it out.
- For `diag_left_biceps_only...`, hide skin, tissue, shorts and all other muscles; show only the left `muscle_id` region that begins with the left-side biceps name found in the scene (e.g. names containing `biceps` on the character's left; do not assume a fixed ID list). Record the actual `muscle_id` strings. Use the same cameras/poses and the same constant-emission pixel convention. This is a **muscle-only shape diagnostic**, not the final ground-truth skin.

### 3.2 Optional beauty pass (not used for blind metrics)

Use a neutral clay Principled material (base colour sRGB 0.50 grey, metallic 0, roughness 0.55, no texture, SSS, displacement, normal map), no environment/HDR texture, and three white 6500 K area lights fixed relative to the camera: key azimuth −35°, elevation +35°; fill +30°, +10°; rim +160°, +30°, all pointing at the target. Record world positions, sizes, power/exposure and the exact renderer settings. Set no auto-exposure; keep exposure constant across every image. Colour management: use the OCIO config shipped with the installed Houdini, ACEScg working space, display view **sRGB** (record the exact installed view name, e.g. `sRGB - Display`), look **None**, exposure 0, gamma 1. Record the OCIO config name/version. Do not use the beauty pass for silhouette or shape metrics.

### 3.3 File naming and full shot list

Relative to the private run root, every filename is `<pose>/<name>.png`. Use lowercase ASCII, underscores, and the exact names below. Do not add spaces or retime numbers. The manifest helper enumerates all **60 required PNGs**:

| Pose or clip | Shots |
|---|---|
| `tpose` | `front_ortho`, `back_ortho`, `left_ortho`, `right_ortho`, `three_quarter_left_ortho`, `cu_biceps_left_front_ortho`, `cu_torso_left_three_quarter_ortho`, `diag_left_biceps_only_front_ortho` (8) |
| `bicep_curl_hold` | the same five full-body cameras, `cu_biceps_left_front_ortho`, `diag_left_biceps_only_front_ortho` (7) |
| `squat_hold` | the same five full-body cameras, `cu_torso_left_three_quarter_ortho`, `cu_thigh_left_lateral_ortho` (7) |
| `bicep_curl_ramp` | phases `00,04,08,12,16,20,24`: `front_ortho` and `cu_biceps_left_front_ortho` (14) |
| `run_cycle` | phases `00,02,04,06,08,10,12,14`: `front_ortho`, `left_ortho`, `three_quarter_left_ortho` (24) |

Examples: `tpose/front_ortho.png`, `bicep_curl_ramp/phase12_cu_biceps_left_front_ortho.png`, `run_cycle/phase08_three_quarter_left_ortho.png`.

## 4. Manual capture checklist

Run **one package per scene/pose suite**. Use a new `run_id` for every parameter change (e.g. `otto-v1-tissue-20261221`). Do not mix a sliding-tissue run with a fused-tissue run.

1. Prepare the scene (§1), set/reset simulation, note Houdini build, version, license, OS, GPU, renderer, OCIO, timeline, start/capture frames, and `switch_sim_tissue`/Skin Sliding values.
2. Measure `H_rest`, `F`, `L`, `O`, and joint targets; create the fixed cameras with the spans above and lock them. Record camera transforms. Set all render settings; verify there is no autocrop, no DoF, no motion blur.
3. **T-pose suite:** reset the Otis solve to the rest frame; wait until geometry exists at the reference frame (do not capture an unsimulated proxy for the primary set). Render the 5 full-body + 2 close-up + 1 biceps-only diagnostic PNGs with the metric material. Check that the silhouette is fully inside the frame and alpha is present.
4. **Bicep curl suite:** from the T-pose start create the 24-frame curl and 12-frame hold as §2.2. Capture ramp phases 0/4/8/12/16/20/24 (front + biceps close-up), then hold frame 36 (five full-body cameras + biceps close-up + biceps-only diagnostic). Record all sampled source frames and joint transforms. Reset the simulation for a clean run if the recipe requires it.
5. **Squat suite:** reset to T-pose, pose the 24-frame descent to the 90°/90° squat hold, hold to frame 36. Capture five full-body views + torso and lateral-thigh close-ups at frame 36.
6. **Run suite:** reset again. Create the 16-frame in-place run loop with the phase semantics above. Capture the 8 sampled phases × 3 cameras. Verify the camera never moves and the foot contact phase is consistent across the loop.
7. (Optional) Re-run the same scene with `switch_sim_tissue = 2` (sliding tissue), a new `run_id`, and/or render the optional beauty pass. Do not include optional images in the primary 60-shot metric set unless both reference and candidate have them.
8. Copy the manifest helper output alongside the captures. Run `refresh` to record SHA-256, byte counts and PNG dimensions, then `verify` with no missing shots. Fill all unknown metadata slots in the JSON by hand (version, frames, camera targets, H, vectors, joint pose sidecar path, deviations). The helper cannot know your machine or frames and intentionally leaves them `null`.
9. Keep the full private folder and mapping file backed up outside the repo. To blind-compare, make an **independent blind copy** with opaque filenames and no pose/run/source labels; give the evaluator only the files, camera/pose identity for grouping, and the ROI masks — never the original manifest's provenance block.

## 5. Blind-comparison protocol

### 5.1 Blinding

1. The user (or a separate operator) duplicates the reference pack and the candidate pack into `blind_set/` using random opaque IDs such as `case-01.png`. The mapping `case → (source, run, pose, phase, camera)` stays in a separate secret file and is not shown to the evaluator.
2. Shuffle the combined pairs with a recorded random seed. Preserve only the grouping key needed for paired comparison (`pose`, `phase`, `camera`); do not expose whether a case is Houdini or Rust.
3. Choose the split before looking at candidate results: `dev` = T-pose + bicep-hold + squat-hold; `test` = all run-cycle frames + bicep-ramp frames. Parameters may be tuned on `dev` only; report `test` with the same frozen settings.
4. Evaluate all scheduled shots, including failures. Never replace a missing/failed candidate frame with a visually selected one. Missing or non-renderable shots fail the coverage gate.

### 5.2 Metrics (computed on the same camera, pose and frame)

Use the alpha threshold `M = alpha ≥ 0.5` inside the predeclared metric ROI. No registration/alignment, rescale, warp, or silhouette mirroring is allowed — the framing is the calibration. Report raw pixel counts, H in pixels, and normalized values.

1. **Silhouette IoU** — `|A ∩ B| / |A ∪ B|` for reference mask `A` and candidate mask `B`. Report each shot, per-pose mean, and macro mean; also report the minimum shot. This measures outline only.
2. **Boundary / Chamfer** — extract the 1-pixel outer boundary of each binary mask; compute the Euclidean distance transform of each boundary. Report symmetric mean:
   `d_chamfer = 0.5 (mean_{p∈∂A} d(p,∂B) + mean_{q∈∂B} d(q,∂A))`
   and the 95th percentile of both directed distances. Normalize by `H_px` (or as `%H_rest`), report in pixels as well. Lower is better. Use a documented connectivity convention for the boundary; do not smooth masks differently between sources.
3. **Isolated muscle bulge** — use `diag_left_biceps_only_front_ortho` at T-pose and bicep-curl hold. Define the longitudinal image-plane axis by the projection of the shoulder→elbow joint line for the held pose; use the same anchors for both sources. For 24 equal bins of normalized arc position `s∈[0,1]`, measure silhouette width perpendicular to that axis. Report (a) area ratio `area(hold)/area(rest)` for each source and the relative error, (b) `s_peak` location of maximum width and shift, (c) RMSE of the 24-bin width profile normalized by `H_px`, and (d) absolute max width error. This captures bulge, not just bulk silhouette.
4. **Tendon-shape proxy** — from the same isolated muscle silhouette, report widths at `s=0.10` and `s=0.90` relative to peak width (the insertion taper) and the end-region boundary Chamfer. If a tendon-mask colour pass was captured, optionally report its mask IoU and centroid displacement as a separate optional result, never as a substitute for the silhouette proxy. No public Houdini UI mask name is assumed.
5. **Temporal biceps response** — on `bicep_curl_ramp`, compute normalized isolated-muscle area above its T-pose value for each phase. Report amplitude, frame of peak, and Pearson correlation across the 7 phases against reference; a smooth interpolation from the 4-frame samples is acceptable and must be stated. Capture hold at frame 36 separately for the held-shape metric.
6. **Run silhouette stability** — per-phase IoU for all 3 cameras; report mean, worst, and the frame/phase of worst. Optionally report a 2D displacement of boundary centroids and vertical range, but do not hide the per-frame IoU behind an average.

### 5.3 Initial engineering gates (Foreplay choices, not SideFX claims)

These are pre-registered starting gates; revise only before any candidate result is seen and record the revision.

- **Blind/provenance gate:** evaluator can operate from opaque files and cannot infer source from filenames or metadata.
- **Coverage gate:** all 60 primary shots present and hash-verified for each compared run; same Houdini version/recipe/settings for the reference suite.
- **Silhouette gate:** macro IoU ≥ **0.97**, worst full-body held pose ≥ **0.95**; mean symmetric boundary error ≤ **0.75 % H_rest**, p95 ≤ **2.0 % H_rest**.
- **Biceps bulge gate:** peak-width relative error ≤ **10 %**, `s_peak` error ≤ **0.05** (5 % of anchor length), 24-bin width RMSE ≤ **2 % H_rest**.
- **Temporal gate:** area-curve correlation ≥ **0.90**, peak phase error ≤ **one 2-frame sample step** on the 7-phase ramp.
- **Run gate:** mean per-phase IoU ≥ **0.95**; worst per-phase IoU ≥ **0.90**. Report all camera/phase failures, not only the mean.

These metrics are discriminators for an independent reconstruction, not proof of physical equivalence. A pass means the geometry/texture-free visual behaviour is close under this pose set; it does not prove the solver equations, energy conservation, stiffness range, or unseen-pose generalization.
