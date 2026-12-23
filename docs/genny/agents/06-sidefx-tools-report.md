# 06 — SideFX procedural tools portfolio: gap register and clean-room REA plan

Agent: `sidefx-tool-scout` (lead subagent), ENGINE R&D, 2026-12-22. Read-only research; no commits; no crate edits.

## Deliverables

| Path | Contents |
|---|---|
| [docs/design/polymour-overhaul/sidefx-procedural-tools-portfolio.html](../../design/polymour-overhaul/sidefx-procedural-tools-portfolio.html) | **Primary deliverable.** Self-contained, file://-safe HTML: 32-row sortable/filterable register (JS inline, no CDN). Filters: family, status, need tier, effort, risk, REA depth; free-text search; default sort = need desc. Also has "already owned" table, clean-room REA protocol, licence boundary, family taxonomy and thesis. |
| [docs/design/polymour-overhaul/sidefx-procedural-tools-portfolio.json](../../design/polymour-overhaul/sidefx-procedural-tools-portfolio.json) | Machine-readable source rows/scores/gates; same data as HTML. Validated JSON. |
| [docs/design/polymour-overhaul/sidefx-procedural-tools-portfolio.md](../../design/polymour-overhaul/sidefx-procedural-tools-portfolio.md) | Supporting Markdown report: summary, taxonomy, baseline, roadmap/kill gates, licence, thesis, unknowns. |
| docs/genny/agents/06-sidefx-tools-report.md | This handoff. |

Only these paths were written. Repo was not committed. Existing dirty files were not touched.

## Headline

- 32 missing/partial tools: 8 P0, 13 P1, 10 P2, 1 P3. Missing = no native path; partial = pieces exist but the workflow is not usable end to end.
- **Do not re-bet** the owned baseline: GeoDetail, SopDag/cache, WrangleVM, sparse SDF/VDB, PolyCop, TerrainGraph, TopScheduler checkpoints, foil UV adapter, Persona rig/groom, Vellum cloth, Neptune water, lightmapper/probes, spreadsheet, PLNK publish. They are listed with owner paths in the HTML.
- The previous prose report's 12 bets and Gemini's 12 are still valid. This register is the gap-cut: each row has a "Δ vs existing bets/docs" cell so it does not silently repeat them.

## Top 8 P0 recommendations (need score)

1. **PolyBevel 3.0** — 95 — existing modifier is width-only; edge/vertex selection, round/chamfer, profile, clamp overlap, harden normals, TopoDelta.
2. **PolyExtrude** — 92 — existing direct calls; add graph op, per-face distance/inset, taper/twist, side/cap groups, attribute policy.
3. **RBD constraint network** — 90 — missing authored glue/hinge/slide/pin/break/collision-layer graph; no global solver unification.
4. **Quad Remesh** — 88 — no remesh path; adaptive SDF remesh then quad-dominant remesh.
5. **RBD Material Fracture asset** — 87 — turn VoronoiFracture/chaos_fracture into a stable-piece destruction asset with mass/inertia and break events.
6. **UV Flatten seam graph + pinned charts** — 86 — foil unwrap exists; add persistent chart ids, seams/pins, distortion reporting.
7. **HDA-style typed recipe interface** — 86 — `.fhda` params/validation exist; add typed ports, ParamSpec, presets, docs, migrations and generated UI.
8. **Vellum constraint authoring** — 85 — cloth/groom solvers exist; author constraints, panels/seams, pins, breakable constraints.

**Highest-impact moonshots (later, high risk):** ML Deformer / simulation→surrogate compiler, compiled GPU-resident cook regions, sparse Pyro, Gaussian Splat SOPs, bounded MPM granular, production fracture. The HTML rates them and gives each a gate.

## Key gaps (by family)

- Modeling: only 9 direct modifiers / 16 SOP ops; no general remesh, connectivity, path, sweep/loft, bridge/fill, crease subdiv; bevel/extrude not authorable.
- Simulation: no authored constraint graph, fracture asset contract, particle lifecycle, pyro, MPM. Vellum solver pieces exist without the authoring layer.
- UV: foil seam unwrap + exact density is good; single-tile charts, diagnostic-only chart ids, no UDIM paging/trim-repack.
- Pipeline: `.fhda` validation exists; no typed parameter interface/ports/presets; USD is only a plan.
- UX: spreadsheet + CookReport exist; no per-node timing, writer provenance, node info, attribute visualizers.

## Evidence and sources

- Repo facts from: `crates/foreplay-polyamour/src/{sop_dag,geo_detail,wrangle_vm,sparse_sdf,uv_atlas,modifiers,ops,kinefx}.rs`, `crates/foreplay-core/src/{tops,skeleton_modifiers}.rs`, `crates/foreplay-terrain/src/{graph,poly_cop}.rs`, `crates/foreplay-render/src/{vellum_gpu,continuum_vfx}.rs`, editor/harness spreadsheet paths, and the overhaul docs listed below.
- SideFX + ecology sources (all accessed 2026-12-22; 200-checked): Apprentice FAQ, Houdini 22 what's-new, polybevel/polyextrude/subdivide/quadremesh/sweep/uvflatten/uvlayout/vdbreshapesdf/connectivity/findshortestpath/polybridge/popsolver/pyrosolver_sparse/mpmsolver/kinefx biped retarget/joint rotate corrective/blendshapes, digital assets, PDG/TOPs, USD, Labs docs + LICENSE, MOPs site. Full list with per-row URLs in HTML/JSON.
- Existing docs to cross-read: [overhaul README](../../design/polymour-overhaul/README.md), [workflow backlog](../../design/polymour-overhaul/houdini-workflow-backlog.md), [verification status](../../design/polymour-overhaul/verification-status.md), [original 12 bets](../../sidefx-foreplay-moonshots.md), [Gemini review](../../sidefx-foreplay-gemini-review.md), [Genny README](../README.md), [22.0.540 live session](../05-houdini-live-session.md).

## Caveats / unknowns

- **No new benchmark** was run; need scores and all gates are proposals, not measured results. Effort/risk are S/M/L/XL and low/medium/high guesses.
- **hython node-catalog read failed** at 2026-12-22: `No licenses could be found` (Apprentice licence unavailable at that moment). Retry when live; record node type / parameter schema / description only — never HDA internals.
- Behaviour is from public SideFX docs + the documented 22.0.540 session; not re-run for each node. Current file inventory is a source read, not a fresh build/test.
- **REA boundary**: public docs, public parameter UI, black-box outputs from self-authored fixtures only. Never copy `.hip/.hipnc/.hda/.otl` or proprietary networks, never decompile, never read shipped HDA internals. Apprentice outputs are non-commercial/watermarked and stay outside the repo; do not put Apprentice-created HDAs into Engine.
- Licences: Apprentice non-commercial/no Engine; Labs BSD-style w/ no-endorsement; MOPs third-party LGPL (not SideFX); OpenUSD Apache-based with trademark variation; OpenVDB Apache-2.0; Alembic BSD-3-Clause. Runtime MPL, editor/export GPL; no GPL deps in runtime.

## Quick next probes

1. Cube → PolyBevel → PolyExtrude → Subdivide: node-info counts, spreadsheet rows, digests (outside-repo captures).
2. Three-body RBD glue/hinge break, 3 reruns: break tick + impulse ledger.
3. Retarget one owned walk clip to a different-proportion rig: foot-contact error.
4. Cage-bake a two-chart slab: hit/miss, normal handedness, material-ID parity.
