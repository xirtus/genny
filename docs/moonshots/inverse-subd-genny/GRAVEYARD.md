# GRAVEYARD — Dead Ends & Falsified Hypotheses (`inverse-subd-genny`)

Logging every killed hypothesis with exact numbers so future passes never repeat dead ends.

## 1. Run 1 — Inverted `ControlCage` Quad Winding (`[a, b, d, c]` → `-Y` inward)
- **Observation:** Starter baseline showed `n_p50 = 149.3°` (`vicky`), `150.3°` (`mandy`), `146.7°` (`nicole`) while target CSVs had `mean_n.y = +0.574..+0.667`.
- **Failure Mode:** Normal-gated correspondence rejected 90% of points and flipped the cage inside-out: `bet1` hit `sx = 9,579..17,101`, `asp_max = 145..463`, `dih_max = 179.7°`, `36–39 s` per subject.
- **Root Cause & Kintsugi Fix:** `(+X) × (+Z) = -Y`. Fixed both `subd.rs::starter_cage()` and `inverse_fit.rs::build_regular_grid_cage()` to `[a, c, d, b]` (`+Y` outward). Also replaced Bet 3's midline `sign_x` step (`sym = 2.789 mm`) with a smooth odd ramp (`sym = 0.000 mm`) and tuned `UniformSpatialHash` cell sizing to `radius` (`36.4 s → 2.7 s`, 13.3× speedup).

## 2. Run 2 — Standing Front-Facing Pelvic Crop (Thigh-Gap U-Hook)
- **Observation:** `(x, z)` height grid of `pelvis_vicky.csv` revealed empty air (`count = 0`) at `z[-0.65, -0.45]` flanked by standing thigh shafts (`y = +0.125`), while the flat pinned rim sat at `y = 0.0`.
- **Failure Mode:** Forced a `35 mm` bottom U-shaped hook in `bet2` renders (`sx = 112..168`, `low_front max_row_dy = 22.41 > 22.00`).
- **Root Cause & Kintsugi Fix:** Switched `extract_targets.py` to `ControlCage`'s true inferior-anterior pelvic floor frame (`out_b = normalize(0, -0.35, -0.937)`) with outer-rim host-skin carrier quadric subtraction (`y_carrier = c0 + c1*z + c2*x^2 + c3*z^2`), eliminating the empty midline gap and seating the rim flush (`rim_med_y = +0.0059..+0.0077`).

## 3. Unnormalized Nicolet Gradient (`sx = 553..3,910`) & Aggressive Tangential XZ Drift
- **Observation:** Without `col_sum` normalization, `bet1`/`bet3` piled subdivided vertices into deep recesses (`asp_max = 160..220`, `sx = 308..3,910`). Even after `col_sum` normalization, `1.0×` and `0.18×` XZ step scales stretched `nicole` quads (`asp_p99 = 5.94..7.80`, `asp_max = 15.5..23.1`).
- **Kintsugi Fix:** Added `col_sum[i]` normalization, anisotropic Laplacian fairing (`4.5×` on XZ displacement + `anchor_w = 0.08`), 1-ring rim fade (`0.5×`), and `0.06×` tangential XZ step damping. All 3 subjects swept **`qa=PASS`** with `sx = 0`, `asp <= 2.43 / 2.99`, `dih <= 13.6° / 32.6°`, `rim = 0.000`, `sym = 0.000`.

## 4. Bet 2 (`bet2_multires_lspia_17x21`) — KILLED at Gate 2 (0/3 QA PASS)
- **Hypothesis:** Coarse-to-fine LSPIA (`9x11 → 17x21`, first with `0.35` semi-sharp creases, then without creases + tangential XZ fairing) would beat `bet1`/`bet3` on both accuracy and QA.
- **Measured Verdict:** Best raw point-to-point distance (`rmse = 5.45..6.20 mm`, `n_p50 = 16.3°..23.0°`), **but fails QA on 3/3 subjects**:
  - `vicky`: `asp = 6.21 / 12.10` (FAIL)
  - `mandy`: `asp = 7.76 / 29.17`, `dih_max = 92.98°` (FAIL)
  - `nicole`: `sx = 100`, `asp = 10.36 / 39.41`, `dih_max = 178.05°`, `three_quarter max_col_dx = 39.56 > 22.00` (FAIL)
- **Root Cause:** Direct per-vertex LSPIA lacks `(I + lambda * L)^{-1}` low-pass gradient preconditioning, so steep side walls (`29.5%–46.9%` of target points have `ny < 0.35`) pull adjacent vertices across each other into degenerate slivers.
