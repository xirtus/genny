# MOONSHOT Blueprint — Competing Wild Bets & Gate 2 Verdicts

## Winner Crystallized: **Bet 3 (`bet3_nicolet_overhang_13x15`)**
3D folded-overhang pure-quad control cage (`195` verts, `168` quads, `subd=2`) + `col_sum`-normalized Nicolet `(I + lambda * L)^{-1}` Laplacian preconditioner (`lambda = 1.8`, `smooth_weight = 0.065`, `4.5×` anisotropic XZ fairing, `0.06×` XZ step damping, 1-ring rim fade, `iters = 90`).

### Gate 2 Measured Results (`--release`, `--iters 90`, `--size 320`, pelvic-floor frame + carrier subtraction)
| Subject | Method | RMSE (mm) | p95 (mm) | s->t (mm) | t->s (mm) | n_p50 (°) | asp p99/max | dih p95/max (°) | sx | rim (mm) | sym (mm) | QA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `vicky` | `starter_9x11_unfitted` | 8.85 | 18.30 | 7.51/15.47 | 10.01/18.30 | 43.7 | — | — | — | — | — | baseline |
| `mandy` | `starter_9x11_unfitted` | 11.09 | 21.77 | 9.17/18.13 | 12.73/21.77 | 77.8 | — | — | — | — | — | baseline |
| `nicole` | `starter_9x11_unfitted` | 12.25 | 24.05 | 9.85/18.45 | 14.25/24.05 | 83.1 | — | — | — | — | — | baseline |
| `vicky` | `bet1_nicolet_regular_13x15` | 6.63 | 17.47 | 7.06/17.47 | 6.16/15.21 | 40.1 | 2.36/2.98 | 11.4/26.3 | 0 | 0.000 | 0.000 | PASS |
| `mandy` | `bet1_nicolet_regular_13x15` | 7.70 | 20.87 | 8.28/20.87 | 7.09/17.44 | 42.2 | 2.43/3.00 | 12.5/29.7 | 0 | 0.000 | 0.000 | PASS |
| `nicole` | `bet1_nicolet_regular_13x15` | 7.55 | 20.48 | 7.92/20.48 | 7.17/17.80 | 35.7 | 2.43/2.96 | 11.1/26.3 | 0 | 0.000 | 0.000 | PASS |
| `vicky` | `bet2_multires_lspia_17x21` | 5.45 | 16.27 | 3.90/9.77 | 6.65/16.27 | 16.3 | 6.21/12.10 | 13.8/62.6 | 0 | 0.000 | 0.000 | FAIL (killed) |
| `mandy` | `bet2_multires_lspia_17x21` | 6.20 | 16.93 | 4.59/11.25 | 7.47/16.93 | 23.0 | 7.76/29.17 | 15.6/93.0 | 0 | 0.000 | 0.000 | FAIL (killed) |
| `nicole` | `bet2_multires_lspia_17x21` | 6.02 | 18.11 | 4.37/10.07 | 7.32/18.11 | 21.8 | 10.36/39.41 | 15.3/178.0 | 100 | 0.000 | 0.000 | FAIL (killed) |
| **`vicky`** | **`bet3_nicolet_overhang_13x15`** | **6.35** | **17.52** | **7.04/17.52** | **5.58/13.46** | **38.7** | **2.38/2.99** | **13.3/29.4** | **0** | **0.000** | **0.000** | **PASS** |
| **`mandy`** | **`bet3_nicolet_overhang_13x15`** | **7.39** | **20.96** | **8.27/20.96** | **6.38/14.85** | **41.7** | **2.40/2.94** | **13.6/31.2** | **0** | **0.000** | **0.000** | **PASS** |
| **`nicole`** | **`bet3_nicolet_overhang_13x15`** | **7.28** | **20.50** | **7.93/20.50** | **6.56/16.18** | **35.8** | **2.43/2.95** | **12.2/32.6** | **0** | **0.000** | **0.000** | **PASS** |

*Honest note on residual RMSE (`6.35–7.39 mm` vs starter `8.85–12.25 mm`, −28% to −41%):* The remaining `s->t` distance is concentrated at the open lateral-posterior corners where the flat pinned rim (`y = 0`) bridges across the curved inner-thigh dropoff (where the cropped target has zero samples) and under the conservative `0.06×` tangential damping chosen to guarantee **3/3 `qa=PASS`** with `asp_max <= 2.99` and `sx = 0`. Higher tangential freedom (`0.18×`) drops `vicky` RMSE to `5.57 mm` (`asp=3.99/6.45`, `PASS`) but pushes `nicole` (`15.2%` back-facing internal canal) over `asp_p99 = 4.50`.

## Wave C1 — 3-Subject PCA Shape Space (`PelvisShapeSpace` / `PelvisMorphableProvider`)
- `verts=195`, `faces=168`, `modes=2` (`mode[0] std=0.430566`, `mode[1] std=0.151876`)
- Reconstruction RMSE: `0.000001 mm` (`vicky`, `mandy`, `nicole`)
- Full 6-angle clay QA (`--size 384`): **4/4 presets `PASS`** (`Mean`, `VickyCalibrated`, `MandyCalibrated`, `NicoleCalibrated`), all `sx=0`, `rim=0.000 mm`, `sym=0.000 mm`, `asp <= 2.43/2.99`, `dih <= 13.6°/32.6°`.
- Renders saved in `/tmp/moonshot-inverse-subd/renders/pelvis_{mean,vicky,mandy,nicole}/`.

## Wave C2 — Whole-Body Two-Stage Inverse Fit (`body_inverse.rs`)
Measured in `--release` via `inverse_fit_tool fit-body --sex 0.0` (both well under the `30 s` budget):
| Subject | Height (m) | Mass (kg) | Arm Drop (°) | Stage 1 RMSE / p95 / t->s (mm) | Stage 2 RMSE / p95 / t->s (mm) | Delta RMSE | Timing (s1 / s2 / total) | Torso Disp (mm) | Crotch Verts / mean / max (mm) |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | ---: | --- |
| `body_vicky` | 1.7714 | 65.1 | 52.8 | 64.08 / 131.76 / 46.90 | **54.76** / 131.76 / **36.95** | **−9.32 mm (−14.5%)** | 11.41 s / 4.45 s / **15.86 s** | 30.98 | 106 / 16.07 / 45.00 |
| `body_mandy` | 1.7755 | 76.0 | 53.2 | 64.21 / 133.18 / 46.01 | **56.09** / 133.18 / **36.97** | **−8.12 mm (−12.6%)** | 4.26 s / 3.61 s / **7.87 s** | 26.44 | 104 / 5.65 / 12.62 |

*Honest note:* `p95 = 131.76–133.18 mm` is dominated by distal arm/hand pose residual (single shoulder drop angle vs full elbow/wrist/finger pose matching). Within the `65 mm` torso/hip/thigh capture radius, Stage 2 cuts `t->s` RMSE by **−21.2% (`vicky`)** and **−19.6% (`mandy`)** while keeping the crotch smooth under `40×` stiffness (`crotch_mean` 52% lower on `vicky`, 79% lower on `mandy`). Note that because `LaplacianPreconditioner::solve` applies `40×` on the graph Laplacian coupling, one edge vertex of `vicky`'s crotch mask inherited its moving thigh neighbor's `45.00 mm` clamp — pinning or stronger Dirichlet boundary damping on the crotch mask is a clean future follow-up if zero rim carry-over is desired.
