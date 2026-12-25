# Wave B Megawave Plan: `pelvis-10of10` (8.5/10 -> 10/10 Full Anatomical, Muscular & Shading Integration)

- **Mode:** TARGETED (`genny-v5` Wave B — following Wave A `028f790`)
- **Date / Commit:** `2026-12-25` @ `028f790`
- **Core Leap (1 sentence):** Wire Wave A's verified `M1` all-quad urogenital topology, `M3` 18-element `HipPelvisMuscleRig`, and `M4` geometric Crease-AO / Dual-Lobe GGX / Dartos-Rugae micro-shading together with Wave B's `M2` 10-joint `PelvicMicroRig` (quaternion erection `< 2 mm` parity, functional pelvic muscles, active thigh-squeeze collision, 31-joint GLB) and `M5` `qa-pelvis --fidelity` quantitative ship-gate CLI.

## 1. Wave A Verified Baseline (`028f790`)
- `M1` (`A1`): All-quad 1-to-3 Male (`6×12`, 32-sided post-CC shaft + continuous penoscrotal web + 40-sided bilateral scrotum) & Female (`6×15`, sagittal labia majora/minora/hood + 22 mm recessed introitus + 9 mm radial anal rosette) + `FastSubdStencil::builtin_female()` -> `55/55` tests PASS, `qa-pelvis --strict` PASS (`14/14` `inv=0, self_ix=0`, Female `<= 58.9°`, Male `<= 63.6°`), `DeepSquat` pointed wings eliminated.
- `M3` (`A2`): `HipPelvisMuscleRig` (18 elements, `9.2 µs` p50, `0` allocs, `+5.87 mm` glute, `+5.12 mm` rectus femoris, `-3.20 mm` inguinal furrow, `+3.50 mm` adductor cord, `0.894` abduction labial spread).
- `M4` (`A3`): `pelvic_shading.rs` (geometric Crease AO contrast `0.397` F / `0.452` M, energy-conserving dual-lobe GGX, dry thigh spec `0.0093`, dartos rugae `14.3°->26.5°`, Fitzpatrick I-VI Beer-Lambert chromophores).

## 2. Wave B Disjoint Parallel Slice DAG (`B1 || B2 || B3`)

| ID | Slice | Owned Paths (100% Disjoint) | Core Deliverables | Acceptance Verifier |
| --- | --- | --- | --- | --- |
| `B1` | `M2` `PelvicMicroRig` + Quaternion Erection + Active Collision + 31-Joint GLB | `pelvic_micro_rig.rs`, `pelvic_live.rs`, `glb_export.rs`, `tests/pelvic_live_s2.rs`, `tests/glb_export_s1.rs` | 10-joint/sex zero-alloc `<0.08 ms` `PelvicMicroRig` (ischiocavernosus/bulbospongiosus/cremaster/dartos/levator ani/sphincter + prepuce roll + Wiggy pendulum + active thigh-squeeze torque), quaternion erection parity `< 2 mm`, opt-in 31-joint `.glb` | `cargo test --release -p genny-v5 --test pelvic_live_s2 --test glb_export_s1` |
| `B2` | `M5` `qa-pelvis --fidelity` + Wire `M3` Muscles & `M4` Micro-Shading into QA & Proof | `pelvis_qa.rs`, `bin/genny_v5.rs`, `examples/genny_v5_pelvis_proof.rs`, `tests/v5_integration.rs` | `PelvicFidelityReport` landmark/muscle metrics, `qa-pelvis --fidelity --strict`, replace old Phong tile shader with `pelvic_shading::shade_pelvic_fragment` + `compute_cavity_ao` + `perturb_pelvic_micro_normal` + `HipPelvisMuscleRig` + new `qa_pelvis_muscles_sheet.png` | `genny_v5 qa-pelvis --out /tmp/amok-b2-qa --fidelity --strict` |
| `B3` | Wave A Sculpt & Weight Polish + Crate-Root Exports | `pelvic_sculpt.rs`, `cage.rs`, `lib.rs` | Plump non-hourglass scrotal pouch + pure-Pelvis lower-scrotum weights (eliminating blue Walk/Run scrotum tip compression), natural Beer-Lambert glans/mucosa chroma, crisp Female Rest->Mid->Peak->PF progression, re-export `hip_muscles`, `pelvic_shading`, `pelvic_micro_rig` in `lib.rs` | `cargo test --release -p genny-v5 --lib pelvic_sculpt::tests` |

## 3. Factory Asset & Final Gate
- **Factory Asset:** `genny_v5 qa-pelvis --out <dir> --fidelity --strict` emitting 5 HUD-labeled M4-shaded contact sheets (`multiangle`, `physiology_sweep`, `rigged_female`, `rigged_male`, `muscles_sheet`) + `qa_pelvis_report.json` with quantitative anatomical & muscle fidelity telemetry.
- **Final Gate:** Merge `B1 + B2 + B3` -> Stage 6 Final `/kintsugi` (wire `PelvicMicroRig` into `qa-pelvis` & `bench` unified frame!) -> inspect ALL 5 final PNGs directly -> rebuild standalone `review.html` -> `100%` `--release` tests green -> PR merge to `xirtus/genny` `main`.
