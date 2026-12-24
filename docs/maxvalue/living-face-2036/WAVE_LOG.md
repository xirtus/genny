# Wave Log — `living-face-2036`

| Wave | Branch / Commit | Items Merged | Key Verified Numbers (`--release`) | `GAP_AUDITOR` | Newly Unlocked |
| --- | --- | --- | --- | --- | --- |
| `S0` | `bc2453e` | Stubs (`oral.rs`, `glb_export.rs`, `retarget.rs`), `VALUE_LEDGER.md`, `DEEPREACH` dataset guide | Zero conflicts across 4 parallel worktrees | Spine | `W1-A..D` |
| `W1` | `8633e54` (octopus merge of `2555a5a`, `eda43db`, `944c988`, `ed20f25`) | `FaceMicroLife`, `SpeechVisemeDriver`, BEAT2/OpenFace importers, `FPFACE01` v2 `channel_tau_s`, watertight `OralCavity`, 12-pair PSD correctives, zero-dep PBR `.glb` exporter, `GennyInstinctRouter`, `harvest_face_mocap.py` | `export-glb`: **35.95 ms** (`5.21 MB`, 21 joints, 8 morphs, 3 PNGs) \| `oral_pose`: **0.276 µs** \| `m3 zero-alloc`: **p50 0.250 / p99 0.282 ms** \| `m2`: **p50 0.268 ms** \| `m1`: **1.204 µs** \| `build_female p50`: **44.72 ms** | **0 P0 \| 3 P1 CLOSED \| 4 P2 CLOSED** (9 P2 parked for W2) | `W2-0` (part sealed CC0 mouth seam), `W2-A` (`xirtus/hair`), `W2-B` (`fp-engine` `Super Persona` sync), `W2-C` (`wgpu` shader) |
