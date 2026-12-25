# AMOK State: `pelvis-v5-perfection`

- **Plan Source:** `docs/megawaves/pelvis-v5-perfection/MEGAWAVE_PLAN.md` + `docs/maxvalue/pelvis-v5-perfection/VALUE_LEDGER.md`
- **Status:** WAVE-1
- **Critical Path:** `S0 -> (S1 || S2 || S3 || S4) -> Merge -> Fresh GAP_AUDITOR -> 150% Sweep -> Visual Proof & review.html -> Final Kintsugi`
- **Serial Spine ($S$):** Stage 2 Kintsugi (`DQS+PSD`, Laplacian hip weights, zero-alloc `pose_into`, Male `FastSubdStencil`, `pelvis_qa.rs`) + disjoint module split (`pelvic_sculpt.rs`, `pelvic_live.rs`, `rest_skin_masks`, `genny-pelvis` dep).
- **Amdahl Target:** parallel width=4, disjoint waves=1 + 150% sweep

## Slices
| ID | Title | Wave | Depends On | Owned Paths | Worker / WT | Status | Verifier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | Kintsugi Spine & Disjoint Split | 0 (spine) | - | `cage.rs`, `fast_subd.rs`, `pelvis_qa.rs`, `lib.rs`, `Cargo.toml` | main wt | done | `cargo test --release -p genny-v5` |
| S1 | Watertight Male & Female Sculpt Overhaul (`G2,G6,G7`) | 1 | S0 | `crates/genny-v5/src/pelvic_sculpt.rs` | `amok-s1` | pending | `cargo test --release -p genny-v5 --test v5_integration` |
| S2 | Live `<0.15ms` `PelvicLiveDriver`, Bus & Idempotent `LivingHuman` (`G3,G11`) | 1 | S0 | `crates/genny-v5/src/pelvic_live.rs`, `crates/genny-v5/src/living.rs`, `crates/genny-v5/tests/pelvic_live_s2.rs` | `amok-s2` | pending | `cargo test --release -p genny-v5 --test pelvic_live_s2` |
| S3 | `genny-pelvis` CSR Speedup, Fold-Free Composer & Honest Rim Metric (`G4,G8`) | 1 | S0 | `crates/genny-pelvis/src/body_compose.rs`, `crates/genny-pelvis/src/subd.rs`, `crates/genny-pelvis/tests/pelvis_integration.rs` | `amok-s3` | pending | `cargo test --release -p genny-pelvis` |
| S4 | GLB Pelvic Morphs/`COLOR_0` + `qa-pelvis` Factory CLI + Spectral Proof (`G9,G13`) | 1 | S0 | `crates/genny-v5/src/glb_export.rs`, `crates/genny-v5/src/bin/genny_v5.rs`, `crates/genny-v5/tests/glb_export_s1.rs`, `crates/genny-v5/examples/genny_v5_pelvis_proof.rs` | `amok-s4` | pending | `cargo test --release -p genny-v5 --test glb_export_s1 && genny_v5 qa-pelvis` |

## Gate Ledger
| Gate | Status | P0 / P1 / P2 | Auditor | Notes |
| --- | --- | --- | --- | --- |
| Baseline Audit (Stage 1) | done | 4 / 6 / 3 | `42bcdf1a` | Seeded `GAP_LEDGER.md` |
| Stage 2 Kintsugi (`S0`) | done | 3 / 4 / 3 | orchestrator | Closed `G1` (Female `651->0`), `G5`, `G10` |
| Wave 1 Fresh Audit | pending | - | - | Target `0 P0 / 0 P1` |
| Final 150% + Kintsugi Audit | pending | - | - | Target `0 P0 / 0 P1`, visual proof + `review.html` |
