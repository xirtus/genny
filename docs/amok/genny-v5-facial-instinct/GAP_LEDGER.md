# GAP_LEDGER — `genny-v5-facial-instinct`

Static adversarial audit + closure pass of `genny-v5-facial-instinct` in `/tmp/amok-gv5face-main`.

## Summary Counts

| Severity | Found | Closed | Parked (P2) |
| --- | ---: | ---: | ---: |
| P0 | 0 | 0 | 0 |
| P1 | 7 | **7** | 0 |
| P2 | 7 | **7** | 0 |

## Findings & Closure Proof

| ID | Severity | File:Line | Gap / Failure Scenario | Root Fix Applied | Status |
| --- | --- | --- | --- | --- | --- |
| GAP-01 | P1 | `crates/foreplay-motion/src/face_instinct.rs:591-598` | Sign-inverted ARKit lateral gaze/jaw/mouth mapping vs `+X = character left`. | Flipped to `look_out_l - look_in_l`, `look_in_r - look_out_r`, `jaw_l - jaw_r`, `mouth_l - mouth_r`; updated `arkit_pairs_and_csv_edge_cases` (`74/74` pass). | **CLOSED** |
| GAP-02 | P1 | `crates/genny-v5/src/face_muscles.rs:558-605` | NaN/out-of-range gaze & `iris_rgb` poisoned eyeball vertices/colors. | Wrapped gaze in `sanitize_sym` and sanitized `iris_rgb` in `EyePair::pose` & `compute_eye_colors`; added regression test `nan_gaze_iris_and_mismatched_mesh_do_not_panic_or_poison` (`8/8` pass). | **CLOSED** |
| GAP-03 | P1 | `crates/genny-v5/src/face_muscles.rs:1149-1280` | `debug_assert_eq!` only on vertex count allowed release-mode OOB panic. | Runtime vertex-count guard returning unmodified neutral `PosedFace` cleanly; covered by `nan_gaze_iris_and_mismatched_mesh_do_not_panic_or_poison` (`8/8` pass). | **CLOSED** |
| GAP-04 | P1 | `crates/foreplay-motion/src/pack.rs:661-663` | `InstinctPack::into_parts` dropped `self.face` silently. | Documented legacy `into_parts`, added `into_all_parts` and `into_face` preserving `SECTION_FACE` without breaking callers. | **CLOSED** |
| GAP-05 | P1 | `crates/genny-v5/src/bin/genny_v5.rs:35-48,156-168` | Fragile `flag_val`, non-finite `flag_f32`, silent `--arkit-csv` failures. | `flag_val` rejects missing/flag-like values; `flag_f32` rejects `NaN`/`inf`; `--arkit-csv` checks existence, handles single files & dirs, propagates `read_dir` errors. Supervised CSV training queued in `PARKING_LOT.md`. | **CLOSED** |
| GAP-06 | P1 | `crates/genny-v5/examples/genny_v5_expressions.rs:349-400` | Cleanroom naming leak (`vicky`/`jason` local vars). | Renamed to `slim_f`, `slim_f_rig`, `live_slim_f`, `musc_m`, `musc_m_rig`. Re-verified cleanroom grep: `CLEAN: zero matches`. | **CLOSED** |
| GAP-07 | P1 | `crates/genny-v5/src/bin/genny_v5.rs:172-233` | No warmup, 30-sample max mislabeled `p99`; per-frame alloc note. | Added `warmup=5` + `iters=100` (200 warmup / 5000 timed for `m1`) and true nearest-rank `p99` (`p50=0.267/0.304 ms`, `p99=0.833/0.883 ms`). Reusable `apply_into(&mut PosedFace)` API tracked in `PARKING_LOT.md`. | **CLOSED** |
| GAP-08 | P2 | `crates/genny-v5/src/fast_subd.rs:245-280` | `assert_eq!` panics on wrong-length slices. | Added panic-free `try_apply_positions` / `try_apply_uvs` returning `Result<(), String>` (`fast_subd_living_s3` test green). | **CLOSED** |
| GAP-09 | P2 | `crates/genny-v5/src/living.rs:157-160` | Unbounded substep loop on huge finite `dt`. | Clamped `dt` / `steps` to `MAX_SUBSTEPS = 10_000`. | **CLOSED** |
| GAP-10 | P2 | `crates/foreplay-motion/src/pack.rs:788-868` | `read_u32` lacked `checked_add(4)`. | Switched `read_u32` to `c.checked_add(4).ok_or(PackError::LengthOverflow)?`. | **CLOSED** |
| GAP-11 | P2 | `crates/foreplay-motion/src/rig_instinct.rs:668` | Unreachable `chunk.try_into().unwrap()`. | Replaced with `.ok()?`. | **CLOSED** |
| GAP-12 | P2 | `crates/genny-v5/tests/fast_subd_living_s3.rs:159-183` | End-to-end build vs stencil-only speedup label & 20-sample `p99`. | Split into honest apples-to-apples `legacy vs fast_subd-wired build_human` e2e + 100-iter `stencil-only` true `p99`. | **CLOSED** |
| GAP-13 | P2 | `crates/genny-v5/src/cage.rs:1690-1709` | Duplicated mouth-seam detector vs `face_muscles.rs`. | Extracted single-owner `measure_mouth_seam_y` in `cage.rs`, called by both `classify_skin_masks` and `detect_mouth` (unified fallback `0.57`). | **CLOSED** |
| GAP-14 | P2 | `docs/amok/*`, `rig_instinct.rs`, `pack.rs` | Stale `56` channel count & missing `/rig/biped/face` / `SECTION_FACE = 5` doc notes. | Updated all docs and module headers to frozen `65` channels, `/rig/biped/face`, and `SECTION_FACE = 5`. | **CLOSED** |
