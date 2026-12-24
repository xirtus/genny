# Value Ledger — `living-face-2036`

- **Updated:** 2026-12-24
- **EV Threshold:** `EV >= 10` (`EV = (Impact * Unlock * Prob) / Cost`, each `1-5`)
- **Base Repo / HEAD:** `xirtus/genny` `main` @ `51f0ef7` (`fp-engine` `origin/master` @ `c4c9ad86`, `xirtus/hair` @ `3e89f84`)
- **License & Cleanroom Floor:** `foreplay-motion` = `MPL-2.0`; `genny-v5` = `GPL-3.0-only` + `#![forbid(unsafe_code)]`; zero new external crates; zero proprietary packs/files committed.

## Ranked Candidate Portfolio

| ID | Candidate Move | Repo(s) / Paths | Impact | Unlock | Prob | Cost | EV | Routed Skill | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `W1-A` | `FaceMicroLife` (blinks, saccades, gaze-lid coupling, micro-expressions) + `SpeechVisemeDriver` (PCM audio + text co-articulation) + BEAT2 JSON & OpenFace FACS AU CSV importers + sequence `tau_s` calibration | `foreplay-motion/src/{face_dynamics,face_instinct,lib}.rs` | 5 | 5 | 5 | 2 | **62.5** | `amok` + `moonshot` | **DONE** (`2555a5a`) |
| `W1-B` | `OralCavity` (watertight upper/lower teeth arches, dark oral hood, articulated tongue) + RigLogic-inspired 12-pair PSD correctives + blink-gated gaze-lid coupling | `genny-v5/src/{oral,face_muscles}.rs`, `tests/face_muscles_s2.rs` | 5 | 4 | 5 | 2 | **50.0** | `amok` + `kintsugi` | **DONE** (`eda43db`) |
| `W1-C` | Zero-dep pure-Rust rigged PBR `.glb` exporter (`21`-bone skeleton, IBMs, 8 FACS morphs, `EyePair`, MatSynth PNGs, `ExtraSubmesh` + validator) | `genny-v5/src/glb_export.rs`, `tests/glb_export_s1.rs` | 5 | 5 | 4 | 2 | **50.0** | `amok` + `moonshot` | **DONE** (`944c988`) |
| `W1-D` | `GennyInstinctRouter` (22→21 bone retarget + `RigClass` isolation) + universal stdlib Python face mocap harvester (MediaPipe/BEAT2/OpenFace/Blender/WAV) | `genny-v5/src/retarget.rs`, `tests/retarget_s2.rs`, `scripts/genny/harvest_face_mocap.py` | 4 | 5 | 5 | 2 | **50.0** | `amok` + `megawave` | **DONE** (`ed20f25`) |
| `W2-0` | Part sealed CC0 mouth-seam ring on `genny_v5_base.fpv5` so `OralCavity` teeth/tongue/dark hood render visibly inside `big_smile`, `surprised`, and `speech` | `genny-v5/src/cage.rs`, `oral.rs` | 5 | 4 | 4 | 2 | **40.0** | `kintsugi` | NEXT UP (W2) |
| `W2-A` | `xirtus/hair` barycentric scalp/brow/lash attach bridge (`<0.5 mm` drift) | `genny-v5/src/hair_attach.rs` | 5 | 4 | 4 | 3 | **26.7** | `amok` | QUEUED (W2) |
| `W2-B` | Sync `FPFACE01` + `genny-v5` into `fp-engine` `Super Persona` (`foreplay-editor`, `GPL-3.0-only`) | `fp-engine/crates/foreplay-editor/src/super_persona_v5.rs` | 5 | 5 | 4 | 4 | **25.0** | `amok` | QUEUED (W2) |
| `W2-C` | `wgpu` compute LBS + triplanar MatSynth PBR + wrinkle/sweat/flush shader (`M7`) | `genny-v5` + `fp-engine` renderer | 5 | 5 | 3 | 4 | **18.8** | `moonshot` | QUEUED (W2) |
| `W2-D` | Fast CSR local pelvic refine (replace `117 ms` `refine_red_green_skinned` in female `build_human`) | `genny-v5/src/cage.rs` | 4 | 3 | 4 | 2 | **24.0** | `kintsugi` | QUEUED (W2) |

## DEEPREACH: Facial Training Data, `REA` Targets & Buy-vs-Build Verdict

| Source | Format / License | What It Gives Us | Action |
| --- | --- | --- | --- |
| **`BEAT2`** (`PantoMatrix/BEAT`, HF `haiyangliu0/BEAT2`) | Audio + text + SMPL-X + FLAME / **52 ARKit blendshapes** | Hours of naturalistic conversational speech, blinks, eyebrow punctuation, emotion | **PRIMARY FREE DATASET** (`from_beat2_json` + `harvest_face_mocap.py from-beat2`) |
| **`USC-ICT/ICT-FaceKit`** | Light Stage scans, **53 ARKit-standard blendshapes** (research/open) | Clean anatomical expression basis & neutral-to-FACS delta shapes | **PRIMARY ANATOMICAL BASIS** (cleanroom math reference) |
| **`VOCASET` / `FLAME`** (`TimoBolkart/voca`) | Audio + 4D scans mapped to FLAME (research license) | Crisp speech lip-sync dynamics (12 speakers) | **SPEECH TIMING PRIOR** (never commit raw scans) |
| **MediaPipe Face Landmarker + `H0wZy/captureforge`** | GPL-3.0 / Apache-2.0, **52 ARKit blendshapes from any webcam/MP4** | Infinite free custom mocap without an iPhone TrueDepth camera | **UNLIMITED CUSTOM CAPTURE** (`harvest_face_mocap.py from-video`) |
| **OpenFace / Py-Feat FACS AU CSV** | `AU01_r`..`AU45_r` (`0..5` intensity) | Emotion & micro-expression psychology research corpora | **EMOTION / MICRO-EXPR** (`from_facs_au_csv`) |
| **`aigc3d/LAM_Audio2Expression` / `NVIDIA/Audio2Face-3D-Training-Framework`** | Open weights/framework (Wav2Vec → 52 ARKit) | End-to-end speech waveform → expression reference | **AUDIO-TO-FACE BENCHMARK** (lightweight pure-Rust `SpeechVisemeDriver` shipped now) |
| **Blender Studio Open Movies (CC-BY)** | `.blend` rigs & facial shape-key action curves | Hand-crafted film-grade timing, blinks, asymmetric acting, squash/stretch | **ACTING TIMING HARVEST** (`harvest_face_mocap.py from-blender`) |
| **Epic `MetaHuman-DNA-Calibration` (`RigLogic`)** | Source-available (Epic/GitHub link; NOT redistributed) | Architecture blueprint: PSD corrective combo products + animated normal maps + joint-group layering | **CLEANROOM ARCHITECTURE ONLY** (12-pair PSD correctives + dynamic wrinkle strain in Rust) |
| **Paid Motion/MetaHuman Packs** | Proprietary EULAs (**forbid redistribution/training ML weights for redistribution**) | Convenient polished clips for private tests only | **DO NOT BUY FOR CORE TRAINING** — free BEAT2 + MediaPipe + Open Movies + synthetic self-play beats paid packs legally, cheaply, and with cleaner labels. |

## Below Threshold / `TRUE_LONG_POLE`

| Item | Reason | Today Probe |
| --- | --- | --- |
| 100+ Light-Stage 4D scan demographic PCA | External capture hardware & consent | Batch CLI fitter accepts `.obj`/`.glb` folders |
| Spectrophotometer optical SSS BRDF calibration | Physical measurement hardware | `SkinSwatch` exposes linear RGB + melanin/flush hooks |
