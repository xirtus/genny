# BASELINE — `inverse-subd-genny`

## Environment & Target
- Host: macOS `arm64` (Apple Silicon), `--release` builds only.
- Target crate: `crates/genny-pelvis` (`GPL-3.0-only`, `#![forbid(unsafe_code)]`).
- Base commit: `xirtus/genny` `main` @ `4aae25f` (includes PR #12 Catmull-Clark OBJ cage + `SO(3)` skin binder + 6-angle QA).
- Default provider: `EmptySurfaceProvider` (zero genital geometry).

## Reference Target Ground Truth (Extracted to `/tmp/moonshot-inverse-subd/targets/` ONLY — deleted before PR)
Two extraction passes ran during Wave A/B (logged in `GRAVEYARD.md`):
- **Pass 1 (standing front-facing crop — superseded due to thigh-gap U-hook):** `vicky` `H=1.772742 m` (`17,801v/35,554t`, `1,035t` crop, `back=1.3%`, `steep=15.7%`), `mandy` `H=1.777051 m` (`17,801v/35,554t`, `1,013t` crop, `back=1.6%`, `steep=20.6%`), `nicole` `H=1.701694 m` (`36,982v/73,912t`, `6,822t` crop, `back=3.7%`, `steep=25.2%`).
- **Pass 2 (active Gate 2 pelvic-floor frame `out_b = normalize(0, -0.35, -0.937)` + outer-rim host-skin carrier quadric subtraction):**

| Subject | Height (m) | Full Mesh (verts / tris) | Pelvis Crop (tris / pts) | Pelvis Scale (m) | Carrier `(c0,c1,c2,c3)` | Rim med `y` / `|y|` | Mean Normal (`+Y` out) | Back-Facing | Steep (`ny<0.35`) | Mirror Sym mean / p95 (mm) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| `vicky` | 1.772742 | 17,801 / 35,554 | 1,878 / 6,000 | 0.11523 | `(+0.031,-0.255,+0.755,-0.948)` | `+0.0077 / 0.0631` | `(+0.008,+0.579,+0.049)` | 1.9% | 29.5% | 0.758 / 1.503 |
| `mandy` | 1.777051 | 17,801 / 35,554 | 1,882 / 6,000 | 0.11551 | `(+0.091,-0.240,+0.948,-1.079)` | `+0.0059 / 0.0732` | `(-0.003,+0.532,+0.034)` | 1.9% | 34.8% | 0.787 / 1.558 |
| `nicole` | 1.701694 | 36,982 / 73,912 | 8,545 / 6,000 | 0.11061 | `(+0.110,-0.148,-0.242,-1.072)` | `+0.0060 / 0.0594` | `(-0.000,+0.450,+0.029)` | 15.2% | 46.9% | 1.176 / 1.748 |

## Incumbent Baseline (Before Inverse Fitting)
1. **Quarantined Lane 3 height-field (`antigravity/pelvic-lane3-complete` @ `28ebe2a4`):**
   - `vulva_mesh_measure` 22/22, `vulva_depth_composition_gate` 3/3 (`0/0/0`), `pelvic_pose_coupling_gate` `rim p95=0.1430 mm`.
   - **Visual verdict:** NO-GO (3/4 & under views showed shredded `12.5:1` razor fins from `W1=0.6/D1=4.5` and `4.6:1` cliff bands from `vulva_z_shift_cubic`).
2. **PR #12 un-fitted starter cage (`ControlCage::starter_cage`, `9x11`, `subd=2`, after `+Y` winding fix):**
   - Clean QA (`aspect max=2.04`, `dihedral max=21.0°`, `self_x=0`, `rim=0.000 mm`, `sym=0.000 mm`).
   - Measured Chamfer baseline against active Pass 2 pelvic-floor targets (`inverse_fit_tool bench-bets`):
     - `vicky`: `rmse = 8.85 mm`, `p95 = 18.30 mm`, `s->t = 7.51 / 15.47 mm`, `t->s = 10.01 / 18.30 mm`, `n_p50 = 43.7°`
     - `mandy`: `rmse = 11.09 mm`, `p95 = 21.77 mm`, `s->t = 9.17 / 18.13 mm`, `t->s = 12.73 / 21.77 mm`, `n_p50 = 77.8°`
     - `nicole`: `rmse = 12.25 mm`, `p95 = 24.05 mm`, `s->t = 9.85 / 18.45 mm`, `t->s = 14.25 / 24.05 mm`, `n_p50 = 83.1°`

## Stop-Loss Budget
- Max 3 pelvic wild bets in Gate 2; crystallize best QA-passing bet (**Winner: `bet3_nicolet_overhang_13x15`**, 3/3 `qa=PASS`).
- Whole-body Stage 2 solve budget: `< 30 s` per subject in `--release` (**Achieved:** `15.86 s` `vicky`, `7.87 s` `mandy`).
