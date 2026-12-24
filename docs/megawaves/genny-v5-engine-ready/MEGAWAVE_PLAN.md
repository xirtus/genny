# Megawave Plan: Genny v5 Engine-Ready Living Humans

- **Mode:** OPEN-ENDED (`/cynic /moonshot /kintsugi /megawave`)
- **Date / Baseline:** 2026-12-24 @ `ad77ec8` (+ Kintsugi gold cuts wiring `FastSubdStencil`, `apply_into`, `measure_mouth_seam_y`, and live `--arkit-csv` training)
- **Execution Posture:** PLAN-ONLY — Kintsugi unblocking cuts shipped in this PR; `NOW` wave `S0..S5` ready for `/amok`.
- **Core Leap (1 sentence):** Turn `genny-v5` from a fast standalone Rust crate into the live, haired, toothed, `.glb`-exporting, `wgpu`-rendered digital human inside `fp-engine`'s `Super Persona` studio and `InstinctBus`.

## 1. Reality Anchor & Repetition Radar
- **Verified Ecosystem Reality:**
  - `xirtus/genny` `main` @ `ad77ec8`: `genny-v5` (`GPL-3.0-only`, `#![forbid(unsafe_code)]`, `300 KB` CC0 all-quad base), 65-ch `FacialMuscleRig` + seated eyeballs, `FastSubdStencil` CSR level-1 Catmull-Clark, `LivingHuman` (`foreplay-skin::Vitals`), `FPFACE01` (`/rig/biped/face`, `16,722 B`, `0.686 µs/call` reloaded), MatSynth PBR skin, `genny-pelvis` (`21/21` pass).
  - `xirtus/Foreplay` `origin/master` @ `c4c9ad86`: hosts `super_persona_{physiology,instinct,pelvis,preview,session}.rs` in `foreplay-editor` — **zero** matches for `BipedFace`, `FPFACE01`, or `genny-v5` (verified live).
  - `xirtus/hair` `main` @ `3e89f84`: working pure-Rust strand grooming, triangle scalp attachments, `wgpu` micro-ribbons, and card baking (already proven on 3 hairstyles at 24,576 strands).
- **Repeated Toil to Automate:**
  1. Exporting `.obj` + loose JSON/PNG manifests manually for external DCC/engine checks → single-command `genny-v5 export-glb`.
  2. Re-writing bespoke software z-buffer examples for every visual change → single `genny-v5 qa-sheet` HTML/PNG generator.
  3. Maintaining forked `foreplay-motion` changes between `xirtus/genny` and `xirtus/Foreplay` → automated sync/CI check on `FPACK02` `SECTION_FACE = 5`.
  4. Re-testing `build_human` slider responsiveness via ad-hoc scripts → built-in `genny-v5 bench` JSON gate.

## 2. 12-Month Peak (Organized 24/7 Multi-Agent Fleet)
| Lens | Concrete 1-Year End State | Measurable Target |
| --- | --- | --- |
| **End-State Capabilities** | Generate any blended living human with native anatomy, MatSynth PBR skin, `xirtus/hair` scalp/brow/lash grooms, dental arches/tongue, live vitals, and `FPACK02` Walk/Run/Face/Anatomy buses inside `Super Persona`; export a rigged PBR `.glb` with morph targets in one click. | `<30 ms` `.glb` export, `<0.5 ms` GPU/hero @ `1080p`, `wt=(0,0)` on 100% of exports |
| **Self-Built Factory** | `genny-v5 {build,train-face-pack,export-glb,qa-sheet,bench}` + deterministic multi-angle/pixel-diff/benchmark CI gate shared by `genny` and `fp-engine`. | `1` CLI command replaces 5 manual steps, `<3 s` CI check |
| **Competitor & Tech Horizon** | Leapfrog MetaHuman (closed 1+ GB cloud lock-in, no native physiology) & Daz (patched cutouts, store morphs) with a `300 KB` CC0 single-mesh pure-Rust human + `16.7 KB` neural face rig + live organ/skin physiology. | `>3,000×` smaller base asset, `0` DCC runtime deps |
| **Stack Sovereignty** | Zero Blender/Maya/Unreal runtime dependency from base cage → hair → teeth → skin PBR → rigging → `.glb` → live `wgpu` viewport. | `0` external DCC calls at runtime |

## 3. Time Compression (`NOW` / `NEXT_WAVE` / `TRUE_LONG_POLE`)
| Item | Fake "Estimate" | Real Blocker Type | Bucket | Action / Today Probe |
| --- | --- | --- | --- | --- |
| Zero-dep rigged PBR `.glb` exporter + 8 FACS morphs (`M4`) | 4 weeks | Fake (binary spec) | `NOW` | `S1` (`crates/genny-v5/src/glb_export.rs`) |
| 21-bone `HumanSkeleton` → `InstinctBus` retarget (`M6a`) | 3 weeks | Fake (table map) | `NOW` | `S2` (`crates/genny-v5/src/retarget.rs`) |
| `genny-v5 export-glb` + `qa-sheet` HTML factory CLI | 2 weeks | Fake (glue) | `NOW` | `S3` (`crates/genny-v5/src/bin/genny_v5.rs`) |
| Procedural teeth arches + articulated tongue (`M5a`) | 4 weeks | Fake (parametric mesh) | `NOW` | `S4` (`crates/genny-v5/src/oral.rs`) |
| `xirtus/hair` scalp/brow/lash attach bridge (`M5b`) | 5 weeks | Fake (crate exists) | `NOW` | `S5` (`crates/genny-v5/src/hair_attach.rs` or adapter) |
| Sync `FPFACE01` + `genny-v5` into `fp-engine` `Super Persona` (`M6b`) | 4 weeks | Fake (slots exist) | `NEXT_WAVE` | Wire into `foreplay-editor/src/super_persona_v5.rs` (`GPL-3.0-only`) |
| `wgpu` compute LBS + triplanar MatSynth PBR WGSL (`M7`) | 8 weeks | Fake (shader port) | `NEXT_WAVE` | Probe after `S1`–`S4` freeze vertex/uniform layouts |
| `foreplay-drape` clothing fitting on `genny-v5` | 6 weeks | Fake (crate exists) | `NEXT_WAVE` | Reuse `crates/foreplay-drape` |
| 100+ scan demographic PCA shape space | 6+ months | True Data / Consent | `TRUE_LONG_POLE` | Today probe: CLI batch fitter already accepts `.obj`/`.glb` folders |
| Spectrophotometer-calibrated multi-layer optical SSS | 4+ months | True Physics / Capture | `TRUE_LONG_POLE` | Today probe: `SkinSwatch` accepts measured linear RGB hook |

## 4. Premortem (Fresh Adversarial — Top 5 Fatal Modes)
| Fatal Mode (4 hrs from now) | Exact Prevention in `S0` / Probe / Stop-Loss |
| --- | --- |
| `genny-v5` (`GPL-3.0-only`) leaks into `MPL-2.0` `foreplay-persona` / `super-persona` | Isolate ALL `genny-v5` editor wiring strictly inside `foreplay-editor` (`GPL-3.0-only`); gate PR with workspace license check. |
| `.glb` inverse-bind matrices or morph-target deltas render exploded in viewers | Freeze canonical 21-bone column-major IBM layout in `S0`; add strict round-trip glTF JSON/BIN parser test in `S1` (`<1e-4 m` max vertex delta). |
| `xirtus/hair` attachment drifts during `jaw_open` or Walk/Run | Bind scalp/brow/lash roots by barycentric `(tri_idx, u, v)` onto `BaseCage` / `PosedFace` post-deformation; assert `<0.5 mm` root drift. |
| `fp-engine` & `xirtus/genny` fork drift on `foreplay-motion` `FPACK02` | Pin exact `SECTION_FACE = 5` + `FACE_CHANNEL_NAMES` parity check in `S2` and sync via single PR to `xirtus/Foreplay`. |
| Worktree `target/` cache fills disk during parallel `amok` | Enforce `CARGO_TARGET_DIR=/tmp/amok-gv5er-<worker>` and immediate `git worktree remove` + `rm -rf` per merged slice. |

## 5. Factory Asset Locked Into `NOW`
- **Asset:** `genny-v5 export-glb` + `genny-v5 qa-sheet` (extends `crates/genny-v5/src/bin/genny_v5.rs`)
- **Eliminates:** Manual `.obj` conversion, loose PNG wiring, and bespoke one-off render examples on every visual PR.

## 6. Executable `amok` Slice DAG (`NOW` Wave)
- **Serial Spine (`S0`):** Freeze canonical 21-bone column-major IBM struct + glTF/morph target manifest + `oral`/`hair` attachment contract in `crates/genny-v5/src/lib.rs` (land once before fan-out).
- **Critical Path:** `S0 -> {S1, S2, S4, S5} -> S3 (CLI export-glb + qa-sheet) -> visual proof + GAP_AUDITOR`.

| ID | Slice | Wave | Depends | Owned Paths (Disjoint) | Ecosystem Reuse | Verifier |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | Frozen IBM, morph & attachment contract | 0 | - | `crates/genny-v5/src/lib.rs` | `HumanSkeleton`, `FaceMuscleState` | `cargo test --release -p genny-v5` |
| S1 | Zero-dep rigged PBR `.glb` exporter (`M4`) | 1 | S0 | `crates/genny-v5/src/glb_export.rs` | `skin_synth.rs`, `EyePair`, 8 FACS morphs | Round-trip glTF JSON/BIN test (`<30 ms`) |
| S2 | 21-bone → `InstinctBus` retarget (`M6a`) | 1 | S0 | `crates/genny-v5/src/retarget.rs` | `foreplay-motion` `InstinctBus` | `ClassMismatch` + Walk/Run/Face test |
| S4 | Procedural teeth arches & tongue (`M5a`) | 1 | S0 | `crates/genny-v5/src/oral.rs` | `FacialLandmarks::jaw_hinge` | Watertightness + `big_smile` proof crop |
| S5 | `xirtus/hair` scalp/brow/lash attach (`M5b`) | 1 | S0 | `crates/genny-v5/src/hair_attach.rs` | `xirtus/hair` guide/attachment API | Root drift `<0.5 mm` + multi-angle render |
| S3 | CLI `export-glb` + HTML `qa-sheet` | 2 | S1, S4 | `crates/genny-v5/src/bin/genny_v5.rs` | `S1`, `S4`, `S5` | 1-cmd build+glb+qa-sheet `<3 s` |

## 7. Honest Deferrals (`TRUE_LONG_POLE`)
- **100+ scan demographic PCA shape space** — gated on consented scan collection (batch fitter already ready).
- **Measured multi-layer optical SSS skin calibration** — gated on spectrophotometer/BRDF hardware (`SkinSwatch` hook already ready).
