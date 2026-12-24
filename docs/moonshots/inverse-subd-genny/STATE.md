# STATE — `inverse-subd-genny`

- **Status:** **`ZERO_GAP_SIGNOFF`** (fresh `GAP_AUDITOR` returned `PASS_WITH_NOTES`; all P1/P2 doc items resolved; zero P0 blockers, zero reference leakage, zero `unsafe`, zero `MPL-2.0` edits)
- **Run:** `/moonshot` — Pure-Rust Inverse Procedural Subdivision (Pelvis + Whole Body)
- **Branch:** `antigravity/moonshot-inverse-subd` (base `xirtus/genny` `main` @ `4aae25f`, PR #12 merged)
- **Winner (Gate 2):** `bet3_nicolet_overhang_13x15` — **3/3 `qa=PASS`** (`vicky 6.35 mm`, `mandy 7.39 mm`, `nicole 7.28 mm` vs starter `8.85 / 11.09 / 12.25 mm`; `sx=0`, `asp <= 2.43/2.99`, `dih <= 13.6°/32.6°`, `rim=0.000 mm`, `sym=0.000 mm`). `bet2` killed and logged in `GRAVEYARD.md`.
- **Wave C1 (`shape_space.rs`):** 3-subject PCA (`195` verts, `168` quads, `2` modes, `0.000001 mm` exact recon), **4/4 presets `PASS`** (`Mean`, `VickyCalibrated`, `MandyCalibrated`, `NicoleCalibrated`), scalar-only `pca_summary.json`. Renders preserved at `/tmp/moonshot-inverse-subd/renders/pelvis_{mean,vicky,mandy,nicole}/`.
- **Wave C2 (`body_inverse.rs`):** `body_vicky` RMSE `64.08 → 54.76 mm` (`−14.5%`, `15.86 s`, `crotch_mean = 16.07 mm`), `body_mandy` RMSE `64.21 → 56.09 mm` (`−12.6%`, `7.87 s`, `crotch_mean = 5.65 mm`, `max = 12.62 mm`).
- **Gate Checklist:**
  - [x] PR #12 merged (`4aae25f`)
  - [x] Wave A: Blender read-only target extraction (Pass 1 superseded, Pass 2 pelvic-floor frame + carrier quadric -> `/tmp/moonshot-inverse-subd/targets/`, deleted before cleanup)
  - [x] Wave A: `BASELINE.md`, `DEEPREACH_BRIEF.md`, `REA_ORACLE_SPEC.md`, `HARVEST_LEDGER.json`, `MOONSHOT_BLUEPRINT.md`
  - [x] Wave B / Gate 2: `bench-bets` across Bets 1/2/3 + `GRAVEYARD.md` + visual inspection
  - [x] Wave C1: `shape_space.rs` PCA morphable provider + `pca_summary.json` + 4/4 preset renders
  - [x] Wave C2: `body_inverse.rs` whole-body Stage 1 + Stage 2 (`40×` soft crotch stiffness)
  - [x] Gate 3: `--release` tests (`genny-pelvis` default **18/18**, `--no-default-features` **15/15**, `genny-tissue --all-targets` clean) + fresh `GAP_AUDITOR` (`ZERO_GAP_SIGNOFF`)
