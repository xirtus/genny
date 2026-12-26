# AMOK State — Pelvis Rigging ↔ Instinct + Visual Kintsugi (`pelvis-instinct-kintsugi`)

- **Target Repo:** `xirtus/genny` (`GPL-3.0-only`, `#![forbid(unsafe_code)]`, zero edits to `MPL-2.0` `foreplay-*` crates, zero proprietary assets)
- **Baseline HEAD:** `e51a97e` (`main`) — `108/108` tests PASS, `qa-pelvis --fidelity --strict` EXIT 0
- **Integration Branch:** `antigravity/amok-pelvis-instinct`

## Premortem (Top 3 Risks & S0 Guards)
1. **Contract drift between Trainer (S2) and Runtime Bridge (S3):** Guarded by freezing `PELVIS_INSTINCT_INPUT_DIM = 24`, `PELVIS_INSTINCT_OUTPUT_DIM = 14`, `PelvisInstinctFeatures`, and `PelvisInstinctMetrics` in `anatomy_contracts.rs` at S0 before fan-out.
2. **Cross-class signal leakage (`/rig/biped/anatomy` contaminating `BipedCore`/`BipedFace`/`Quadruped`/`Arachnid`):** Guarded by mandatory `RigClass::BipedAnatomy` + FNV-1a schema hash validation on `InstinctBus::route_checked` and default `enable_anatomy = false` (`RigError::BusMuted`).
3. **Penoscrotal bridge expansion regressing `DeepSquat` / `Male-scaled` QA:** Guarded by `pelvic_sculpt` 56+ pose zero-inv/zero-self-ix/dihedral tests + `hydrostatic_sculpt_w1` + `qa-pelvis --fidelity --strict` + direct visual PNG inspection.

## Wave Schedule & Disjoint Ownership
- **S0 (Serial Spine — DONE):** Frozen `PelvisInstinctFeatures` / `PelvisInstinctMetrics` in `crates/genny-v5/src/anatomy_contracts.rs`.
- **Wave 1 (3 Parallel Disjoint Worktrees off S0):**
  - **S1 — Kintsugi Visual & Geometry Gold:** `pelvic_sculpt.rs` (continuous `r=4..5` penoscrotal web, zero squeeze), `pelvic_shading.rs` (eliminate grazing `if n.dot(v) < 0.0` normal-flip salmon band + MatSynth PBR sampler `MatsynthPelvicAtlas`), `tests/pelvic_shading_w1.rs`.
  - **S2 — Pelvis Instinct Brain & FPACK02 Multi-Bus Trainer:** NEW `pelvic_instinct.rs` + NEW `tests/pelvic_instinct_w1.rs` (trains real `RigInstinct` MLP on `/rig/biped/anatomy`, supports user clip/extra-bone ingestion + multi-class `FPACK02` pack save/load with holdout RMSE beating baseline & `< 25 µs` inference).
  - **S3 — Live Core + Physiology ↔ Pelvis Instinct Runtime Bridge:** NEW `pelvic_instinct_bridge.rs` + `retarget.rs` + `tests/retarget_s2.rs` (extracts 24-float features from live `CorePose`/`HumanPose` + `foreplay-physiology`, evaluates `/rig/biped/anatomy`, drives `LivingPelvisRig` + `PelvicMicroRig` + `WiggyXpbdSolver` zero-alloc `< 250 µs`, strict `BusMuted`/`ClassMismatch` guards).
- **Wave 1b (Integration + CLI + Visual Proof):** Wire `lib.rs` exports + `bin/genny_v5.rs` (`train-pelvis-instinct` CLI + MatSynth PBR sampling in QA tiles + Instinct live playback sheet), run full suite + `qa-pelvis --fidelity --strict`, visually inspect every PNG.
- **Gate 2 (Fresh Zero-History `GAP_AUDITOR`):** Independent read-only audit across `REALITY`, `PARITY`, `PERF_FLOOR`, `MAX_POTENTIAL` -> `GAP_LEDGER.md`.
- **Wave 2 (Kintsugi + Moonshot Closure & 150% Sweep):** Close 100% of P0/P1 gaps + highest-EV Moonshot bet, re-verify + re-render, build standalone `review.html`, merge PR to `xirtus/genny` `main`, clean all worktrees & `/tmp` caches.
