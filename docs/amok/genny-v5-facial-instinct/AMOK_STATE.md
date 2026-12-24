# AMOK State — `genny-v5-facial-instinct`

- **Pipeline:** `/cynic` → `/moonshot` → `/megawave` → `/kintsugi` → `/amok`
- **Integration Branch:** `antigravity/genny-v5-facial-instinct` (off `7f05f47`)
- **Serial Spine (`S0`):** `RigClass::BipedFace` (`/rig/biped/face`), `is_biped_face_bone` + Cynic fix in `is_biped_anatomy_bone` (bare `"cheek"` no longer hijacks facial cheeks into `/rig/biped/anatomy`), `SECTION_FACE = 5` in `pack.rs`, `foreplay-motion` dep in `crates/genny-v5/Cargo.toml`.

## Cynic Indictment Sheet (Top 5 Blockers Cut)
| # | Lens | Blocker (Evidence) | Own vs MOAT | What It Blocked | Exact Unblocking Cut | Proof |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Coupling Trap | `rig_instinct.rs:146` bare `"cheek"` token in `is_biped_anatomy_bone` | Own | Facial cheek bones misrouted into `/rig/biped/anatomy` pelvic bus | Add `is_biped_face_bone`, guard `is_biped_anatomy_bone`, replace with `"butt_cheek"` | Unit test verifies `cheek_raiser.L` → `BipedFace`, `butt_cheek.L` → `BipedAnatomy` |
| 2 | Sacred Cow | `FPACK02` lacked a dedicated scalar muscle bus for faces | Own | Forcing 65 scalar FACS muscles into 3D limb-tip quaternion channels | Add `RigClass::BipedFace` + `FPFACE01` (`SECTION_FACE = 5`) inside `FPACK02` | `train-face-pack` round-trip + `ClassMismatch` rejection |
| 3 | Hardware Betrayal | `subdivide_catmull_clark` uses `HashMap` + `Vec` rebuilds (~180 ms) | Own | Interactive `<2 ms` slider/expression tuning impossible | Moonshot `M2`: `OnceLock` sparse CSR Catmull-Clark stencil (`fast_subd.rs`) | `--release` `black_box` bench `<5 ms` p50, `<1e-5 m` max diff |
| 4 | Verification Blindness | `genny-v5` had no sealed eyeballs or dynamic facial expressions | Own | Couldn't visually verify smiles, blinks, gaze, or wrinkles | Procedural UV-sphere `EyeL`/`EyeR` + `FacialMuscleRig` + 4 PBR expression sheets | Real PNGs in `assets/` inspected by `read_file` |
| 5 | Escapeless Incumbent Trap | MetaHuman/Daz couple proprietary DCC rigs, 1 GB+ assets, and locked cloud capture | MOAT | Zero-friction, physiology-driven open facial muscle AI | Cleanroom `FPFACE01` trained on ARKit 52 CSV + `foreplay-skin::Vitals` in `300 KB` CC0 mesh | `<25 µs` inference + ARKit CSV importer |

## Wave Schedule
- **Wave 0 (`S0`):** Serial spine (`rig_instinct.rs`, `pack.rs`, `lib.rs`, `Cargo.toml`) — DONE (`2e3fa08`)
- **Wave 1 (Parallel Blitz):** `S1` (`face_instinct.rs` + `pack.rs`), `S2` (`face_muscles.rs`), `S3` (`fast_subd.rs` + `living.rs`) — DONE (`03a2279`)
- **Wave 2 (Integration + Proof + Audit):** `S4` (`genny_v5` CLI + `genny_v5_expressions` PBR proof sheets) → Fresh `GAP_AUDITOR` (0 P0, 7/7 P1 closed) → `review.html` → PR merge — DONE
