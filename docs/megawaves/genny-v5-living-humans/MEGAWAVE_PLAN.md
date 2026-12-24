# Megawave Plan: Genny v5 Living Humans

- **Mode:** TARGETED (`genny-v5` across `xirtus/genny` + `xirtus/Foreplay` / `Super Persona`)
- **Date / Commit:** 2026-12-24 @ `8f53335` (+ Kintsugi `S0` repair in PR #20)
- **Execution Posture:** PLAN-ONLY (landing Kintsugi `S0` now; ready to launch `/amok` on `NOW` wave)
- **Core Leap (1 sentence):** Turn `genny-v5` from a Rust example outputting PNG sheets into a `<2 ms` GPU-ready, rigged `.glb`-exporting, physiology-driven digital human engine inside `Super Persona` and Instinct.

## 1. Reality Anchor & Repetition Radar
- **Current Baseline:**
  - `xirtus/genny` `crates/genny-v5` (`GPL-3.0-only`, `#![forbid(unsafe_code)]`): CC0 all-quad base (`300 KB` `genny_v5_base.fpv5`, `10,582` verts), quantized 5-archetype `genny_v5_basis.fpb5`, Catmull-Clark + Red-Green local pelvic refine, native `Neutral`/`Female`/`Male` anatomy (`PelvicAnatomyParams` incl. `foreskin`), anatomical UVs + `rest_positions`, 17-region `foreplay-skin` masks, pure-Rust MatSynth PBR skin synthesizer (`skin_synth.rs`), OBJ-with-UV export.
  - Measured fit quality (`--release`, 5/5 watertight `wt=(0, 0)`): chamfer **`4.44–6.27 mm`**, Front IoU **`0.978–0.985`**, Side IoU **`0.965–0.983`** (~`0.83–1.19 s` per fit).
  - Tests: `genny-v5` **6/6**, `genny-pelvis` **21/21** (`xirtus/Foreplay#463` already hosts opt-in `super_persona_pelvis.rs` in `foreplay-editor`).
- **Repeated Toil to Automate:**
  1. Re-running `genny_v5_fit` across all 5 benchmarks just to tweak a slider or export maps → build **`genny-v5` CLI**.
  2. Manually reading PNG sheets & busting viewer caches (`_v2`, `_v3`) → emit **versioned HTML/PNG QA contact sheet** automatically.
  3. Converting OBJ + PNGs manually to view inside Blender/`Super Persona` → build **rigged PBR `.glb` exporter** (`JOINTS_0`/`WEIGHTS_0`/textures embedded).
  4. Hand-wiring `genny-v5` meshes to `foreplay-skin`, `foreplay-physiology`, and `FPACK02` Instinct buses → **one `LivingHumanSession` adapter**.

## 2. 12-Month Peak (Organized 24/7 Multi-Agent Fleet)
| Lens | Concrete 1-Year End State (No Vague Adjectives) | Measurable Target |
| --- | --- | --- |
| **User Capabilities** | Generate any blended human with native anatomy, MatSynth PBR skin, hair/cloth drape, live vitals (sweat/veins/flush/wrinkles), and Instinct `.fipack` locomotion + anatomy buses directly in `Super Persona`; export rigged `.glb` in one click. | `<2 ms` slider rebuild, `120 Hz` live viewport, `wt=(0,0)` on 100% of exports |
| **Self-Built Factory** | `genny-v5` CLI (`build`, `bake-skin`, `export-glb`, `qa-sheet`) + deterministic silhouette/chamfer/pixel-diff gate used automatically on every PR. | 5 manual steps → `1` command, `<3 s` CI check |
| **Competitor & Tech Horizon** | Leapfrog MetaHuman (1+ GB closed cloud lock-in, no native physiology) & Daz (proprietary morph stores, patched cutouts, manual rigging) with a `300 KB` CC0 single-watertight-mesh pure-Rust human + live organ/skin physiology. | `>3000×` smaller base asset, zero patches, GPL/MPL cleanroom |
| **Stack Sovereignty** | Zero Blender/Maya/DCC runtime dependency from mesh generation → MatSynth texture bake → rigging → PBR export → live engine preview. | `0` external DCC calls at runtime |

## 3. Time Compression (Fake Calendar Time vs. True Hard Physics)
| Item | Traditional "Estimate" | Real Blocker Type | Bucket | Today Action / Probe |
| --- | --- | --- | --- | --- |
| Single-command `genny-v5` CLI + HTML QA sheet | 3 weeks | Fake (parallelizable) | `NOW` | Slice `S3` (`crates/genny-v5/src/bin/genny_v5.rs`) |
| Rigged PBR `.glb` exporter (skeleton + skin weights + MatSynth PNGs) | 4 weeks | Fake (parallelizable) | `NOW` | Slice `S1` (`crates/genny-v5/src/glb_export.rs`) |
| Precomputed Catmull-Clark stencil table (`<2 ms` rebuild) | 3 weeks | Fake (pure math) | `NOW` (`M1`) | Bench vs `HashMap` subd (`crates/genny-v5/src/fast_subd.rs`) |
| Live `foreplay-skin` `Vitals` → `genny-v5` vertex/shader driver | 4 weeks | Fake (API exists) | `NOW` | Slice `S2` (`crates/genny-v5/src/living.rs`) |
| `Super Persona` (`foreplay-editor`) `genny-v5` viewport + `PelvicAnatomyParams` UI | 6 weeks | Fake (wire to `#463`) | `NOW` | Slice `S4` (`foreplay-editor`, `GPL-3.0-only`) |
| 21-bone `genny-v5` → Instinct `FPACK02` bone-name retarget bridge | 3 weeks | Fake (table map) | `NOW` | Slice `S5` (zero cross-class bus mixing via `ClassMismatch`) |
| GPU compute skinning + triplanar MatSynth PBR WGSL | 8 weeks | Fake (shader port) | `NEXT_WAVE` | Probe `M2` after `S2` & `S4` land |
| Hair strand cards + `foreplay-drape` clothing fitting on `genny-v5` | 10 weeks | Fake (crates exist) | `NEXT_WAVE` | Reuse `xirtus/hair` + `foreplay-drape` |
| Facial FACS blendshape rig + eye/teeth/cornea sub-meshes | 8 weeks | Fake (CC0 bundle has eye/jaw) | `NEXT_WAVE` | Extract `realistic_eye`/`realistic_jaw` from CC0 bundle |
| 100+ scan demographic PCA shape space | 6+ months | True Data / Physics | `TRUE_LONG_POLE` | Today probe: fit pipeline CLI accepts arbitrary `.obj`/`.glb`/`.fpm` batch |
| Measured multi-layer optical SSS skin calibration | 4+ months | True Physics / Capture | `TRUE_LONG_POLE` | Today probe: `SkinSwatch` accepts measured linear RGB + spectral hook |

## 4. Premortem (Fresh Adversarial — Top 5 Fatal Modes)
| Fatal Failure Mode (4 hrs from now) | Prevention in `S0` / `moonshot` Probe / Stop-Loss |
| --- | --- |
| `MPL-2.0` / `GPL-3.0-only` license leak into `foreplay-persona` or `super-persona` | Keep all `genny-v5` editor integration strictly inside `foreplay-editor` (`GPL-3.0-only`). Gate every PR with workspace license check. |
| `.glb` joint/weight/normal mismatch renders twisted in Blender / engine | Freeze canonical 21-bone `HumanBone` order + column-major inverse bind matrices in `S0`; round-trip parse & pose test in `S1` (max vertex delta `<1e-4 m`). |
| `genny-v5` vs `foreplay-people` / Instinct retarget drift or cross-rig signal bleed | Route exclusively via `InstinctBus::route_checked` (`/rig/biped/core` vs `/rig/biped/anatomy`); assert `RigError::ClassMismatch` on wrong bus. |
| Parallel `amok` worktree build-cache disk exhaustion (`/System/Volumes/Data`) | Enforce `CARGO_TARGET_DIR=/tmp/megawave-gv5-<worker>` and immediate `git worktree remove` + `rm -rf` per merged slice. |
| Silent landmark-clamp or visual regression slips past unit tests | Already hardened in Kintsugi `S0` (`measure_*` using `reduce`, `OnceLock` cache, no silent `unwrap_or`); `S3` QA sheet diffs chamfer/IoU/crotch height and fails if `wt != (0,0)` or chamfer `> 6.5 mm`. |

## 5. Factory Asset Locked Into `NOW`
- **Asset:** `genny-v5` CLI (`crates/genny-v5/src/bin/genny_v5.rs`)
- **Eliminates:** Re-running full ICP fits to tweak sliders, manual PNG caching/inspection, ad-hoc texture exports, and manual `.obj` conversions.
- **Commands:** `genny-v5 build --archetype ... --girth ... --foreskin ... --out ...`, `bake-skin`, `export-glb`, `qa-sheet` (writes versioned HTML review with geometry metrics + MatSynth tiles + multi-angle crops).

## 6. `moonshot` Detours (Only Unknowns / 3x–1000x Bets)
- **`M1`:** `HashMap`-heavy `subdivide_catmull_clark` (~`180 ms` per rebuild) → Precomputed sparse CSR Catmull-Clark stencil matrix compiled once into `OnceLock`, turning slider updates into a pure flat linear gather (`<2 ms`, **~90× speedup**) | Falsify: `--release` `black_box` bench on `46k`-vert `SlimAthleticFemale` | Kill if: `p50 > 5 ms` or non-zero diff vs exact `subdivide_catmull_clark`.
- **`M2`:** CPU vertex-by-vertex PBR preview → Zero-copy `wgpu` compute LBS + triplanar MatSynth PBR + live `foreplay-skin` sweat/flush uniform buffer | Falsify: frame-time capture on M5 Metal GPU at `1080p` | Kill if: `>0.5 ms` GPU time per hero character.

## 7. Executable `amok` Slice DAG (`NOW` Wave)
- **Serial Spine (`S0`):** **Done in Kintsugi PR #20** (`measure_*` single-owner helpers, `OnceLock` cached `BaseCage::builtin_ref()` & `GennyV5Basis::builtin_ref()`, zero silent fallbacks, `Cargo.toml` cleanup).
- **Critical Path:** `S0 -> {S1, S2, S3, S4, S5} -> integration QA`.

| ID | Slice | Wave | Depends On | Owned Paths (Disjoint) | Ecosystem Reuse | Acceptance Verifier |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | Kintsugi landmark/cache/no-putty spine | 0 (done) | - | `crates/genny-v5/src/{cage,presets,fitter,lib}.rs` | `foreplay-skin`, `foreplay-physiology` | `cargo test --release -p genny-v5` (6/6) |
| S1 | Rigged PBR `.glb` exporter | 1 | S0 | `crates/genny-v5/src/glb_export.rs` | `skin_synth.rs`, `HumanSkeleton` | Round-trip glTF JSON/BIN test + `wt=(0,0)` + valid IBM |
| S2 | Live `foreplay-skin` `Vitals` driver + `M1` fast subd | 1 (**done**) | S0 | `crates/genny-v5/src/{living,fast_subd}.rs` | `foreplay-skin` (`Vitals`, `SkinSlide`, `look`) | `<5 ms` p50 rebuild + sweat/flush monotonic test |
| S3 | Factory asset: `genny-v5` CLI (`build`, `train-face-pack`, `bench`) | 1 (**done**) | S0 | `crates/genny-v5/src/bin/genny_v5.rs` | `skin_synth.rs`, `face_instinct.rs` | Single-cmd build (`<0.3 s`) + FPACK02 train (`<1 s`), zero ICP |
| S3b | Isolated `/rig/biped/face` 65-ch Facial Instinct (`FPFACE01`) + `FacialMuscleRig` + eyeballs | 1 (**done**) | S0 | `foreplay-motion/src/face_instinct.rs`, `genny-v5/src/face_muscles.rs` | `FPACK02` `SECTION_FACE = 5` | `<2 µs` infer, `<0.5 ms` p50 apply, `ClassMismatch` isolated |
| S4 | `Super Persona` `genny-v5` viewport & slider panel | 2 | S1, S2 | `fp-engine/crates/foreplay-editor/src/super_persona_v5.rs` | `Foreplay#463` slot (`GPL-3.0-only`) | `cargo test --release -p foreplay-editor --lib super_persona_` |
| S5 | 21-bone → Instinct `FPACK02` retarget bridge | 1 | S0 | `crates/genny-v5/src/retarget.rs` | `foreplay-motion` `InstinctBus` | Walk/Run + `/rig/biped/anatomy` isolation (`ClassMismatch`) |

## 8. Honest Deferrals (`TRUE_LONG_POLE`)
- **100+ scan demographic PCA shape space** — gated on real consented scan collection; Today Probe: batch CLI input flag already accepts arbitrary `.obj`/`.fpm` directories.
- **Measured optical SSS skin calibration** — gated on spectrophotometer/BRDF capture hardware; Today Probe: `SkinSwatch` cleanly separates linear base, melanin, and flush hooks for drop-in calibration.
