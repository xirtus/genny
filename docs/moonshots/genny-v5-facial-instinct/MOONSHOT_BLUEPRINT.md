# Moonshot Blueprint — `genny-v5-facial-instinct`

## Ranked Wild Bets
- **`M1` — Micro-Neural FACS + Physiology + Speech Controller (`FPFACE01`):**
  - Replace hand-keyed state machines / multi-hundred-MB facial transformers with a `16 -> 48 -> 56` tanh MLP + temporal muscle inertia (`<18 KB` weights, pure Rust, zero runtime deps, trained on ARKit 52 CSV + Rockstar-style FACS/physiology synergies).
  - Falsify: `--release` `black_box` inference bench (`<25 µs` target; kill if `>200 µs`).
- **`M2` — Precomputed Sparse CSR Catmull-Clark Stencil (`FastSubdStencil`):**
  - Replace `HashMap`-allocated `subdivide_catmull_clark` (~`180 ms`) with a `OnceLock` CSR gather matrix over canonical `genny_v5_base.fpv5` (`10,582 -> 42,350` verts).
  - Falsify: `--release` `black_box` bench comparing exact max vertex error (`<1e-5 m`) and `p50 < 5 ms` (target **>20× speedup**; kill and log in `GRAVEYARD.md` if `p50 > 5 ms` or error `>1e-5 m`).
- **`M3` — Sparse Precomputed Facial Muscle + Volume-Preserving Cheek + Eye-Wrap Rig (`<0.5 ms`):**
  - Solve facial skin/cheek-bulge/lid-wrap/jaw-hinge displacements once at load per character into sparse vertex lists so posing all 56 FACS muscles + procedural eyeballs + dynamic compression wrinkle strain costs `<0.5 ms/frame` on CPU with zero heap allocations per frame.
  - Falsify: `--release` `black_box` `FacialMuscleRig::apply` bench (`<1.0 ms` target).
