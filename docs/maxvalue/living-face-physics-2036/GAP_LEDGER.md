# Gap Ledger — Wave 2 (`living-face-physics-2036`)

> Fresh zero-shared-history adversarial `GAP_AUDITOR` report on `antigravity/maxvalue-physics-face-w2` (`8fcc5da`) vs `main` (`77652f4`).  
> **Summary:** `0 P0 | 3 P1 (3/3 CLOSED) | 8 P2 (4 closed, 4 parked for Wave 3)`

| ID | Severity | File:Line | Issue | Status | Resolution |
|---|---|---|---|---|---|
| **G1** | **P1** | `crates/genny-v5/src/bin/genny_v5.rs:599,627,640` | Unchecked `[0]` indexing in `cmd_bench()` panics if ROI, hair groom, or rest mesh is empty | **CLOSED** | Replaced all 6 unchecked `[0]` sites (`posed_buf`, `oral_buf`, `strain_buf`, `hair_buf`, `kelv_out`) with `.first()` |
| **G2** | **P1** | `crates/genny-v5/src/face_muscles.rs:26-31`, `spectral_skin.rs:25,405-410` | Duplicate `CORNEA_IOR` / `CORNEA_F0` / `cornea_f0()` definitions and `0.02067` doc typo | **CLOSED** | Single-sourced `CORNEA_IOR` + `CORNEA_F0` in `face_muscles.rs` (doc fixed to `≈ 0.02069`), re-exported & wrapped as `const fn cornea_f0()` in `spectral_skin.rs` |
| **G3** | **P1** | `scripts/genny/harvest_face_mocap.py:361,369-374` | Non-monotonic `*_r` scaling jump at `1.0 → 1.1` and `bool` accepted as number (`True → 1.0`) | **CLOSED** | Always divide OpenFace `*_r` intensity tokens by `5.0`; reject `isinstance(val, bool)` in both `clamp_unit` and `_is_number` |
| **G4** | P2 | `crates/genny-v5/src/hair_groom.rs:1353` | `HairStylePreset::None => unreachable!()` panic macro inside library code | **CLOSED** | Replaced with `return 0` (zero panic macros left in Wave 2 `src/*.rs`) |
| **G5** | P2 | `crates/genny-v5/src/hair_groom.rs:377-381` | `pose_into` silently skips degenerate/mismatched triangles leaving stale verts | **PARKED (W3)** | Valid `GrownHuman` inputs are non-degenerate; add strand collapse reset + upfront length check in W3 |
| **G6** | P2 | `crates/genny-v5/src/hair_groom.rs:182,795,901` | Unused fields `RootAnchor::tri_idx` and `GroomBuilder::{scale, color}` | **PARKED (W3)** | Harmless internal metadata kept for planned W3 strand-editing / BVH diagnostics |
| **G7** | P2 | `crates/genny-v5/src/hair_groom.rs:474-490` | `mean_upper_lash_root_y` rest-space heuristic and `ring_count - 1` | **PARKED (W3)** | Split `StrandKind::Lash` into `UpperLash`/`LowerLash` and use `saturating_sub(1)` in W3 |
| **G8** | P2 | `crates/genny-v5/examples/genny_v5_expressions.rs` | NaN-unsafe `<`/`>=` comparisons in CPU proof rasterizer | **PARKED (W3)** | Proof renderer only receives validated finite meshes; factor single triangle helper in W3 |
| **G9** | P2 | `crates/genny-v5/src/bin/genny_v5.rs:27-40` | `parse_hair_color` aliases undocumented in error message | **CLOSED** | Documented `blonde|black|silver` aliases in error string; move to `HairColorPreset::from_cli_name` in W3 |
| **G10** | P2 | `scripts/genny/harvest_face_mocap.py:578-592` | `convert_casme` emitted zero-weight frames when AU/Emotion absent; uncapped `n_out` | **CLOSED** | Skip empty `weights` events and raise explicit `ValueError` if `n_out > 6000` |
| **G11** | P2 | `scripts/genny/harvest_face_mocap.py:380-386,461-462` | `_normalize_multiface_frame` dropped sibling keys beside nested dicts; last JSON overwrote `fps` | **CLOSED** | Merge nested dicts with sibling keys via `max(...)` and keep first valid `fps` across directories |

## Verified Clean by Auditor
- All 8 inspected Rust files carry `SPDX-License-Identifier: GPL-3.0-only` and `#![forbid(unsafe_code)]`.
- Zero `Cargo.toml` / `Cargo.lock` changes; zero new external crates; pure-stdlib Python.
- Zero `unwrap` / `expect` / `panic!` / `todo!` / `unimplemented!` / `unreachable!` remaining in Wave 2 `src/*.rs`.
- Zero-alloc hot paths confirmed (`apply_kelvinlets_into`, `SurfaceStrainSolver::solve_into`, `FaceAndScalpGroom::pose_into`, `EyePair::pose_tear_meniscus_into`).
- Zero tracked `*.pyc`, `*.tmp`, `*.bak`, or `*__pycache__*`; `.gitignore` updated.
