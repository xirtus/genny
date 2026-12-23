# Houdini 22.0.540 live capture — first pass (2026-12-22)

**Status:** real Houdini Apprentice session; partial capture only. No
Apprentice output is committed to the repository. The temporary scene and
renders live outside it under `Projects/deluxeSoftware/genny-houdini/`.

## What was verified

| Item | Observed |
|---|---|
| Houdini | 22.0.540, macOS, Apple M5, UI available; `hou.isApprentice() == True` |
| License category | `licenseCategoryType.Apprentice` |
| fxhoudinimcp | 2.32.1 from PyPI in an isolated venv at `~/.local/share/genny/fxhoudinimcp-venv` |
| Houdini package | `~/Library/Preferences/houdini/22.0/packages/fxhoudinimcp.json` |
| MCP bridge | `http://127.0.0.1:8100`, `mcp.health` → `{"status":"ok", ...22.0.540}`, 212 commands |
| Recipe tool | `ToolRef` for `sidefx::recipe::muscles::testgeometry_otto_muscleandtissuesim` / `testgeometry_otto_muscletransfer` discoverable in the Data recipe category |
| Recipe instantiated | `applyRecipe(parent=/obj/GENNY_OTTO, jump=False)` took 29.56 s; scene saved as `otto_base.hipnc` |

The MCP bridge was used to inspect the scene and instantiate the official
recipe. The GUI was then closed because setting the final display flag makes
the viewport pull `OUT` → `deform_skin_by_tissue` → `cache11` with its default
`$FSTART..$FEND` range (1–240); that interactive cook was not completing in a
reasonable time. The saved scene was loaded in licensed `hython` for the
controlled single-frame work. `hython` startup with Apprentice was verified.

## Protocol settings applied

- `switch_sim_tissue.input = 1` → `tissue_setup` (fused shell/core).
- `deform_skin_by_tissue/skindeform1.skinsliding = 1`.
- `deform_skin_by_tissue/switch_add_wrinkles.input = 0`.
- `otissolver1`: `substeps = 40`, `iter = 10`; `otissolver1.startframe = 1`.
- Display/render flag on `OUT`; material override `/mat/genny_clay`.

The initial default `switch_sim_tissue=0` was changed **only** to the protocol
value above. No mesh, weights, node network, or solver parameter was altered.

## First controlled Otis frame

Playback range was set to 1–1 in the headless session to make `cache11`'s
`$FSTART/$FEND` range one frame. Then `OUT.geometry()` was evaluated on auto
update:

| Measure | Value |
|---|---:|
| Cook wall time | 554.96 s (second run; first frame-1 run: 315.61 s) |
| Geometry | 177,474 points / 177,472 prims, no reported errors |
| Bounding box | `[-0.491520, -0.018876, -0.132636]` → `[0.491450, 1.828230, 0.158319]` (m) |
| Internal height `H_rest` | 1.847106 m |
| Source raw skin vs final solved skin | 12.69 mm max, 1.94 mm RMS over 177,474 points |
| Silhouette IoU raw vs solved (`alpha ≥ 0.5`, watermark ROI excluded) | front 0.996887; back 0.996903; left 0.983672; right 0.983754; 3/4-left 0.990129 |

The first successful frame-1 run took 315.61 s; the 554.96 s run included the
same five-view render setup. The difference shows that the as-instantiated
default Body Builder frame is not an identity deformation: real Otis tissue
solve is visible even at this frame.

### Camera contract actually used

- World: +Y up, +Z front, +X character left (verified from the rendered face).
- `T = (0.0, 0.904677, 0.0)`, camera distance 4.0 m, orthographic.
- Horizontal ortho width = `1.25 × 1.847106 × 16/9 = 4.104681 m`.
- Front = +Z; back = −Z; left = +X; right = −X; 3/4-left = azimuth 35° from F
  toward L, elevation +8°.
- Camera matrices, world targets, and image paths are in
  `genny-houdini/review_preview/tissue_solved_frame1/tissue_meta.json`.

## Render method and caveat

These are **clay review renders**, not the protocol's primary Karma CPU
unlit-emission metric pass. They use Mantra (`ifd` ROP, `raytrace` engine,
3×3 samples, 1920×1080, RGBA PNG, transparent background, `soho_autoheadlight`
and a neutral grey `principledshader` material override). The alpha channel is
usable for silhouette review, but the renderer/lighting deviation is recorded
and must not be mistaken for the final Karma CPU capture contract. The
Apprentice watermark is preserved.

The five full-body views are rendered at 1920×1080 and alpha-verified:
`front_ortho`, `back_ortho`, `left_ortho`, `right_ortho`,
`three_quarter_left_ortho`. Contact sheets:

- `review_preview/raw_rest_clay/contact_sheet.png` (pre-solve rest skin)
- `review_preview/tissue_solved_frame1/contact_sheet.png` (Otis-solved frame 1)
- `review_preview/raw_vs_solved_front_3q.png` (side-by-side)

## Important correction: default frame 1 is an A-pose

The Test Geometry recipe is instantiated with `testgeometry_otto.animation=0`
(the built-in **Body Builder** clip) and `addanimation=1`. At frame 1 the
result is a relaxed **A-pose** (arms sloping down), not a horizontal T-pose.
The official Otto node help confirms Body Builder is the only embedded clip;
it is not the protocol's ideal T-pose. Therefore:

- Do **not** promote these images into `tpose/*` of the capture manifest;
- keep them as the default-clip frame-1 reference / review baseline;
- obtain the true T-pose by explicitly posing the rig or changing the
  animation source, record its source frame and joint transforms, and only
  then capture `tpose/front_ortho.png` etc.

This was a live-session finding, not a claim from the earlier documentation
review, which had warned "do not assume Otto faces −Z without checking" but had
not tested the default pose.

## Open before a complete Phase 1 package

1. Author/verify the true protocol T-pose (the default clip does not provide
   it). Record the rig/joint transform source.
2. Author bicep-curl ramp/hold, squat hold and in-place run-cycle poses, then
   run them through the Otis tissue solve with the same settings.
3. Render all 60 shots in the protocol directories with a consistent Karma CPU
   unlit-emission/alpha contract (or explicitly amend the protocol to permit
   this Mantra clay pass as a review-only fallback).
4. Add close-ups and the isolated left-biceps diagnostic; none are in this
   first five-view pass.
5. Populate and verify the external manifest hashes. The 60-shot manifest has
   **not** been completed.

The partial run is therefore useful for framing, scale, clay look, and the
first real Otis-vs-raw deformation measurement, but it is not a complete
Phase 1 reference pack and does not support a 1:1 visual-parity claim yet.
