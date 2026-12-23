# Subagent 1 report — Houdini Apprentice Otto / Otis dissection

## Files written

- [`docs/genny/01-houdini-otis-dissection.md`](../01-houdini-otis-dissection.md)
  — clean-room, public-docs-only node/layer mechanics, parameter inventory,
  topology contract, unknowns, version differences, 12 implementation candidates
  with go/no-go probes.
- [`docs/genny/visual-ground-truth-protocol.md`](../visual-ground-truth-protocol.md)
  — user-run manual Apprentice protocol: fixed orthographic cameras, 60-shot
  plan, pose definitions, units/framing/render/colour rules, hash-verified PNG
  manifest, blind metrics and initial gates. **No captures exist.**
- [`scripts/genny/houdini/capture_manifest.py`](../../../scripts/genny/houdini/capture_manifest.py)
  — dependency-free Python 3.9+ helper (`init`, `refresh`, `verify`, `summary`);
  no Houdini/API/.hip integration.
- [`scripts/genny/houdini/test_capture_manifest.py`](../../../scripts/genny/houdini/test_capture_manifest.py)
  — 4 stdlib `unittest` tests.
- [`scripts/genny/houdini/README.md`](../../../scripts/genny/houdini/README.md)
  — exact invocation and safety boundary.

No pre-existing files were edited. No commit was made.

## Verified public facts (access date 2026-12-21)

- Houdini 22.0 live manuals: Otis is a **single unified pass** over muscles+bones,
  tissue core, and tissue shell/fat. Fascia = core only; tissue = core+shell;
  fused shares boundary points, separated allows Shell-to-Core sliding.
- Otis/Otto nodes are marked **Since 21.0**; the H21 release notes introduce the
  Otis solver, configure/properties/solidify nodes, Otto, recipes, auto tension
  lines and Skin Deform. H22 removed H21's unsupported Tissue Solidify `Core Only`
  option; Otto has a `version` parameter (`v1` for pre-H22 compatibility).
- Configure inputs: muscles, animated triangulated bones, tissue; outputs:
  simulation geometry + constraint geometry to **two-input** Otis Solver. Solver
  currently requires collision geometry to be pinned simulation geometry, and
  supports a small Vellum-derived constraint subset (Tetrahedral Stretch, Pin,
  Stitch); it is GPU/OpenCL-oriented and described as built on VBD.
- Documented layers/attachments: Muscle Ends (stiffness, damping, threshold,
  rest length, end radii), Muscle Glue (same family plus mask, candidates,
  glue-center threshold), Tissue-to-Muscle/Tissue-to-Bone (stiffness, damping,
  distance threshold), muscle-to-tissue multiplier mask. In the single pass
  Tissue-to-Muscle is bidirectional: muscle drives tissue and tissue pushes
  back/dampens muscle.
- **Substeps** split a frame; **Iterations** are material passes within each
  substep. Docs give a starting point of 40 substeps at 24 fps and 10 iterations;
  Otto recipe says 24 fps → 40, 60 fps → 16. Most numeric UI defaults are not
  printed on the public pages, so they remain **UNKNOWN**, not zero.
- **Fiber Strength**, `fiberstiffness`, `muscletension`, and **Fiber Scale Range**
  (`minfiberscale`/`maxfiberscale`) are documented. There is **no Otis control
  literally called "Fibre Contraction Stiffness."** One explicitly documented
  numeric default is Muscle properties `Shape Stiffness` = 100,000.
- **No `Skin Sliding Falloff` parameter** exists in H21/H22 Skin Deform docs.
  Skin Sliding is quasistatic edge-length matching with Tension and
  low/full-resolution relax/slide iterations; per-point strength is a mask.
  "Distance Softness"/falloff belongs to the separate Muscle Blur group, valid
  when input 2 is muscles, not tissue.
- Skin post-processing: animated render skin + simulated tissue outer surface,
  `tpose` on inputs, `skinmask`, reference frame, Skin Sliding; optional
  Wrinkle Deformer, Delta Mush and Shot Sculpt. Recipe's `skinmask` excludes
  head/hands/feet; `tissue` input group defines simulated skin region.
- Apprentice licence page/FAQ: free for personal non-commercial projects;
  no commercial use; 1920×1080 render cap; watermark except `.picnc`; `.hipnc`;
  no Houdini Engine/third-party renderers; cannot share pipeline with commercial
  Houdini. Public docs only; no `.hip`/assets imported or inspected.

## Unknowns / not verified

- Exact VBD update/projection equations, constraint potentials, contact
  algorithm, damping/volume/fiber weighting, convergence thresholds, solver
  internals and GPU data layout: not disclosed by the manuals.
- Numeric ranges/defaults for nearly all controls (docs HTML/markdown do not
  include them; Shape Stiffness 100,000 is the exception found).
- Exact Skin Sliding formulation/any "falloff"; exact tissue constraint
  attribute names; shrink-wrap details; Otto's muscle-ID list and overrides.
- Houdini was **not installed** locally: `/Applications` and `$HOME/Applications`
  depth-2 searches for Houdini/SideFX, plus `command -v houdini hython hbatch`,
  returned no match. No app/binary inspection and no REA call were performed.
  User must verify UI wording/build in their Apprentice installation.

## Commands / tests run

```text
python3 -m unittest discover -s scripts/genny/houdini -p 'test_*.py' -v
```

Initial run found a test expectation bug for `verify --allow-missing`; fixed
the test (allowed-missing means missing shots do not fail, unsealed/mismatch
still do) and reran: **4 tests passed**. `python3 -m py_compile` passed for the
helper and tests. A link check resolved 28 unique SideFX URLs in the two
research documents: all returned HTTP 200 on 2026-12-21. All relative
Markdown links in the four documentation files resolve.

The helper has no Houdini dependency. No capture command was run because no
renders exist and the user must produce them manually in Apprentice.
