# Megawave Plan: `pelvis-v5-perfection`

- **Mode:** TARGETED (`genny-v5` + `genny-pelvis`)
- **Date / Commit:** `2026-12-25` @ `9894702` + Stage 2 Kintsugi `S0`
- **Execution Posture:** CHAINED (`gaps-auditor` -> `kintsugi` -> `megawave` -> `maxvalue` -> `amok` -> `kintsugi`)
- **Core Leap (1 sentence):** Turn `genny-v5` + `genny-pelvis` from a prototype with 651 posed groin inversions, 257 male rest self-intersections, and `73-163 ms` physiology rebuilds into a `< 0.5 ms` zero-alloc DQS+PSD watertight living human engine with zero self-intersections, zero inverted triangles, sculpted female & male anatomy, live `/rig/biped/anatomy` bus coupling, full `.glb` export, and an automated multi-angle geometric+visual ship-gate CLI.

## 1. Reality Anchor & Repetition Radar
- **Current Baseline (Post-Stage 2 Kintsugi):**
  - Stage 1 `GAP_LEDGER.md` exposed `4 P0 / 6 P1 / 3 P2`.
  - Stage 2 Kintsugi (`S0`) eliminated Female groin fins (`651 -> 0` inv tris, `0` self-ix across all 6 extreme poses), added zero-alloc DQS+PSD `GrownHuman::pose_into` (`min=0.562 ms`, `0` allocs), cached `FastSubdStencil::builtin_male()`, and wired `pelvis_qa.rs`.
  - Still open: Male `257` rest self-intersections (`G2`/`G7`), Female `150.4 deg` rest cleft cliff & flat 4-stage sweep (`G6`), missing `<0.15 ms` live `PelvicLiveDriver` + destructive `LivingHuman` mask drift (`G3`), `PelvicBodyComposer` `129 ms` + `322` inv tris (`G4`/`G8`), missing GLB pelvic morphs & `COLOR_0` (`G9`), and missing `genny_v5 qa-pelvis` ship-gate CLI (`G13`).
- **Repeated Toil to Automate:**
  1. Manually compiling examples, eye-balling renders, and discovering hidden self-intersections/inversions late -> build **`genny_v5 qa-pelvis --out <dir>`** deterministic geometric + multi-angle visual ship-gate CLI.
  2. Rebuilding the entire `46k`-vert human (`73-163 ms`) on every physiology tick -> build **`PelvicLiveDriver::apply_pelvic_drive_into`** (`<0.15 ms`, zero-alloc ROI morph + mask + bus driver).

## 2. 12-Month Peak (Organized 24/7 Multi-Agent Fleet)
| Lens | Concrete 1-Year End State (No Vague Adjectives) | Measurable Target |
| --- | --- | --- |
| **User Capabilities** | Drop any procedural `genny-v5` archetype into real-time 120 Hz animation (`DeepSquat`, `WideAbduction`, `HighLegLift`, locomotion) driven live by `PelvisPhysiologyPlugin` and isolated `/rig/biped/anatomy` buses, and export rigged `.glb` with regional mucosa colors & physiology morph targets. | `0` boundary/non-manifold edges, `0` self-intersections, `0` inv tris, `< 0.5 ms` frame budget |
| **Self-Built Factory** | Single-command `genny_v5 qa-pelvis --out <dir>` enforces hard topology, inversion, self-intersection, dihedral, Cauchy-Green strain & latency gates and renders multi-angle PBR/clay/strain sheets. | 1 command (`exit 0` only on full pass) |
| **Competitor & Tech Horizon** | Leapfrog Daz G9 geografts (cutout seams + UDIM mismatches) and MetaHuman static morphs with a single watertight Catmull-Clark mesh + live hemodynamic ODE physiology + analytical DQS/PSD. | Zero seams, `< 0.15 ms` physiology update, `0` proprietary blobs |
| **Stack Sovereignty** | 100% pure-Rust `#![forbid(unsafe_code)]`, zero-dep GLB exporter, CSR subdivision stencils, strict `MPL-2.0` vs `GPL-3.0-only` separation. | `0` unsafe blocks, `0` MPL/GPL boundary leaks |

## 3. Time Compression (Fake Calendar Time vs. True Hard Physics)
| Item | Traditional "Estimate" | Real Blocker Type | Bucket | Today Action / Probe |
| --- | --- | --- | --- | --- |
| DQS + Laplacian hip weights + inguinal/gluteal PSD | 3 weeks | Fake (math + tests) | `NOW` (Done in Stage 2) | Verified `651 -> 0` inv tris |
| Watertight Male collar/glans/bilateral scrotum & smooth Female layered sculpting | 6 weeks | Fake (parallelizable geometry) | `NOW` (`S1`) | `pelvic_sculpt.rs` + `pelvis_qa` `0` self-ix / `<75 deg` |
| `<0.15 ms` zero-alloc `PelvicLiveDriver` + `/rig/biped/anatomy` bus + idempotent `LivingHuman` | 3 weeks | Fake (parallelizable API) | `NOW` (`S2`) | `pelvic_live.rs` + `living.rs` |
| `PelvicBodyComposer` CSR caching + fold-free relaxation + honest rim metric | 2 weeks | Fake (parallelizable perf) | `NOW` (`S3`) | `genny-pelvis` `< 2 ms` + `0` inv |
| GLB pelvic morphs/`COLOR_0` + `genny_v5 qa-pelvis` factory CLI + `bench` coverage | 2 weeks | Fake (parallelizable tooling) | `NOW` (`S4`) | `glb_export.rs` + `genny_v5.rs` |
| Real-time `wgpu` GPU PBR+Burley SSS renderer & x86_64 discrete-GPU profiling | 4 weeks | True HW / GPU shader pipeline | `TRUE_LONG_POLE` | Today probe: CPU spectral Burley SSS + localized clearcoat in `qa-pelvis` |

## 4. Premortem (Fresh Adversarial — Top 4 Fatal Modes)
| Fatal Failure Mode (4 hrs from now) | Prevention in `S0` / Stop-Loss |
| --- | --- |
| 1. Two parallel `amok` workers collide on `cage.rs` or `Cargo.toml` | `S0` extracts `pelvic_sculpt.rs`, adds `rest_skin_masks` + `genny-pelvis` dep + `pelvic_live` stub BEFORE fan-out (`0` overlapping files). |
| 2. Male extrusion ring count changes break `FastSubdStencil::builtin_male()` | `builtin_male()` dynamically constructs its CSR topology by invoking `canonical_male_cage_topology()` inside `OnceLock` — auto-synced! |
| 3. Sculpted Female/Male geometry looks clean in numbers but uncanny/pinched visually | Mandatory visual inspection of ALL freshly rendered multi-angle PNGs by Orchestrator + fresh `GAP_AUDITOR` before PR merge. |
| 4. `MPL-2.0` crate accidentally imports `GPL-3.0-only` pelvic code | Strict workspace rule: all edits stay inside `crates/genny-v5` and `crates/genny-pelvis` (`GPL-3.0-only`). |

## 5. Factory Asset Locked Into `NOW`
- **Asset:** `genny_v5 qa-pelvis --out <dir>` CLI command (`crates/genny-v5/src/bin/genny_v5.rs`)
- **Eliminates:** Ad-hoc manual test examples and blind visual checks
- **Location:** `crates/genny-v5/src/bin/genny_v5.rs` + `crates/genny-v5/src/pelvis_qa.rs`

## 6. Executable `amok` Slice DAG (`NOW` Wave)
- **Serial Spine (`S0`):** Stage 2 Kintsugi (`DQS+PSD`, Laplacian hip weights, `pose_into`, `FastSubdStencil::builtin_male`, `pelvis_qa.rs`) + module split (`pelvic_sculpt.rs`, `rest_skin_masks`, `pelvic_live.rs` stub, `genny-pelvis` dep).
- **Critical Path:** `S0 -> (S1 || S2 || S3 || S4) -> Merge -> Fresh GAP_AUDITOR -> 150% Sweep -> Visual Proof & review.html -> Final Kintsugi`

| ID | Slice | Wave | Depends On | Owned Paths (Disjoint) | Ecosystem Reuse | Acceptance Verifier |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | Kintsugi Spine + Clean Split | 0 | - | `cage.rs`, `fast_subd.rs`, `pelvis_qa.rs`, `lib.rs`, `Cargo.toml` | `SurfaceStrainSolver`, `FastSubdStencil` | `cargo test --release -p genny-v5` |
| S1 | Watertight Male & Female Sculpt Overhaul (`G2,G6,G7`) | 1 | S0 | `crates/genny-v5/src/pelvic_sculpt.rs` | `PelvicTissueDrive`, `pelvis_qa` | `cargo test --release -p genny-v5 --test v5_integration` (`0` self-ix, `0` inv, `<75 deg` dih) |
| S2 | Live `<0.15ms` `PelvicLiveDriver`, Bus & Idempotent `LivingHuman` (`G3,G11`) | 1 | S0 | `crates/genny-v5/src/pelvic_live.rs`, `crates/genny-v5/src/living.rs`, `crates/genny-v5/tests/pelvic_live_s2.rs` | `genny-pelvis::PelvisPhysiologyPlugin`, `PelvicAnatomyBusConsumer`, `GennyInstinctRouter` | `cargo test --release -p genny-v5 --test pelvic_live_s2` |
| S3 | `genny-pelvis` CSR Speedup, Fold-Free Composer & Honest Rim Metric (`G4,G8`) | 1 | S0 | `crates/genny-pelvis/src/body_compose.rs`, `crates/genny-pelvis/src/subd.rs`, `crates/genny-pelvis/tests/pelvis_integration.rs` | `foreplay-physiology`, `genny-pelvis::qa` | `cargo test --release -p genny-pelvis` (`< 2 ms`, `0` inv on all poses) |
| S4 | GLB Pelvic Morphs/`COLOR_0` + `qa-pelvis` Factory CLI + Spectral Proof (`G9,G13`) | 1 | S0 | `crates/genny-v5/src/glb_export.rs`, `crates/genny-v5/src/bin/genny_v5.rs`, `crates/genny-v5/tests/glb_export_s1.rs`, `crates/genny-v5/examples/genny_v5_pelvis_proof.rs` | `BurleyDiffusionProfile`, `BiophysicalChromophores`, `pelvis_qa` | `cargo test --release -p genny-v5 --test glb_export_s1 && genny_v5 qa-pelvis` |

## 7. Honest Deferrals (`TRUE_LONG_POLE`)
- Live `wgpu` GPU shader pipeline for `genny-v5` pelvic SSS & x86_64 bare-metal Linux profiling (today probe: CPU spectral Burley SSS + localized clearcoat in `qa-pelvis` & `genny_v5_pelvis_proof`).
