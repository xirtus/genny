# Value Ledger — `pelvis-v5-perfection`

- **Updated:** `2026-12-25`
- **EV Threshold:** `EV >= 10` (`EV = (Impact * Unlock * Prob) / Cost`, each `1-5`)
- **Active Scope / Repos:** `/Users/xmacbookm5/Projects/deluxeSoftware/genny` (`main` @ `9894702`, branch `antigravity/pelvis-v5-perfection`)
- **Stop-Loss:** Complete `NOW` Wave 1 (`S1 || S2 || S3 || S4`) + Fresh `GAP_AUDITOR` closure (`0 P0 / 0 P1`) + bounded 150% Sweep + Final Kintsugi hardening + PR merge; stop when only `TRUE_LONG_POLE` / `< 10 EV` remain.

## Ranked Candidate Portfolio

| ID | Candidate Move | Owned Paths | Impact | Unlock | Prob | Cost | EV | Routed Skill | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `V0` | `G1+G5+G10`: DQS+PSD, Laplacian hip weights, zero-alloc `pose_into`, Male `FastSubdStencil`, `pelvis_qa` | `cage.rs`, `fast_subd.rs`, `pelvis_qa.rs` | 5 | 5 | 5 | 2 | **62.5** | `kintsugi` (Stage 2 `S0`) | **DONE** |
| `V1` | `G13+G9`: `genny_v5 qa-pelvis` Ship-Gate CLI, `bench` coverage, GLB `COLOR_0` + pelvic morphs, spectral localized-wetness renderer (`S4`) | `glb_export.rs`, `bin/genny_v5.rs`, `tests/glb_export_s1.rs`, `examples/genny_v5_pelvis_proof.rs` | 5 | 5 | 5 | 2.5 | **50.0** | `amok` (Wave 1 `S4`) | QUEUED |
| `V2` | `G3+G11`: `<0.15 ms` zero-alloc `PelvicLiveDriver` + `/rig/biped/anatomy` bus + idempotent `LivingHuman` masks (`S2`) | `pelvic_live.rs`, `living.rs`, `tests/pelvic_live_s2.rs` | 5 | 5 | 5 | 3 | **41.7** | `amok` (Wave 1 `S2`) | QUEUED |
| `V3` | `G2+G6+G7`: Watertight Male `257->0` self-ix collar/glans/bilateral scrotum + smooth Female layered sculpting (`150 deg -> <70 deg`) & 4-stage sweep (`S1`) | `pelvic_sculpt.rs` | 5 | 4 | 4 | 2 | **40.0** | `amok` (Wave 1 `S1`) | QUEUED |
| `V4` | `G4+G8`: `genny-pelvis` `PelvicBodyComposer` CSR speedup (`129ms -> <2ms`), fold-free relaxation (`0` inv) & honest rim metric (`S3`) | `genny-pelvis/src/{body_compose,subd}.rs`, `tests/pelvis_integration.rs` | 4 | 4 | 5 | 2.5 | **32.0** | `amok` (Wave 1 `S3`) | QUEUED |

## Completed Wave Receipts

| Wave | Merged Items | Commit | Key `BEFORE -> AFTER` Delta | `GAP_AUDITOR` | Newly Unlocked |
| --- | --- | --- | --- | --- | --- |
| `Stage 2 (S0)` | `V0` (`G1`, `G5`, `G10`) | `antigravity/pelvis-v5-perfection` (S0) | Female `DeepSquat` `651 -> 0` inv tris, `HighLegLift` `161 -> 0`, `Run` `123 -> 0`, `0` self-ix across all 6 poses, groin fins eliminated; `pose_into` `0` alloc (`min=0.562 ms`); Male `FastSubdStencil` cached | Baseline `4 P0 / 6 P1` -> `3 P0 / 4 P1` | Parallel 4-slice `amok` Wave 1 (`S1..S4`) |

## Below Threshold / `TRUE_LONG_POLE` (Do Not Churn)

| Item | Reason | Today Probe |
| --- | --- | --- |
| Real-time `wgpu` GPU shader pipeline for pelvic Burley SSS | External GPU shader/surface infrastructure (`fp-engine` renderer) | CPU spectral `BurleyDiffusionProfile` + localized mucosal clearcoat in `qa-pelvis` |
| Bare-metal x86_64 Linux discrete-GPU latency profile | Host is `aarch64-apple-darwin` | Reproducible `--release` `genny_v5 bench` suite covering `pose_into`, `build_human(Male)`, `apply_pelvic_drive_into` |
