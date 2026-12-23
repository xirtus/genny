# 05 — Moonshot bets: challenger report for the anatomy / muscle / fascia / skin pipeline

Agent: `moonshot-bets` (lead's subagent), ENGINE R&D, 2026-12-21.
Deliverables:

| Path | Contents |
|---|---|
| [docs/genny/moonshot/README.md](../moonshot/README.md) | full portfolio, 21-bet ledger, integration notes, references |
| [docs/genny/moonshot/probes.json](../moonshot/probes.json) | machine-readable probe results (12 executed, deterministic) |
| `scripts/genny/moonshot/probe_moonshot.py` | pure-Python/numpy probe runner (no Cargo deps) |
| `docs/genny/agents/05-report.md` | this report |

Writes only in these paths. No crate/source edits. No commit. No sleep/no
wait on other agents; the baseline was read from the existing tissue-lab
document (`docs/persona/tissue-lab-muscle-skin-opportunity.md`), the jiggle
moonshot list and anatomy research notes, since the four sibling reports were
not yet on disk when this agent started.

## 1. Headline

Give the lead a small set of changes that **beat the baseline on volume
correctness, cost and authoring**, and a clear list of **killed ideas**:

1. **M01 — isochoric multiplicative active strain** is the highest-value
   change: `F = F_e F_a`, `F_a = λ_a m⊗m + λ_a^{-1/2}(I−m⊗m)`,
   `λ_a = 1 − s_max·a`. It fits the existing tet cage, needs +1 f32 per
   muscle and makes the lateral bulge *exactly* isochoric (P01):
   det error 4.4e-16; area ratio 1.25 at λ_a=0.8. By contrast a linear
   bulge law at ν=0.45 loses **4.952 % volume at 20 % shortening** (gate is
   ≤2 %) — the baseline does not have a linear bulge law, but this quantifies
   why the isochoric frame is the right default.
2. **M03 — streamfunction bulge operator** is the best outside-the-box
   solver-free tier: an axisymmetric, **divergence-free** analytic field from
   a streamfunction (quadrupole: belly outflow, end inflow). P03: max discrete
   divergence 2.37e-9, closed-flux residual 4.22e-4, mean axial/radial strain
   ratio −1.9992. **Correction to my own first idea:** the source/sink Biot–
   Savart doublet is divergence-free but has zero lateral displacement on the
   belly midplane (it is axial transport); the streamfunction is the right
   primitive. A 2 mm belly bulge corresponds to ~0.5 % mean axial shortening
   with σ_x=6 cm (localisation 22.76× peak/mean).
3. **M13 — deterministic timeline is a must-have**, not an option. P09:
   1,296 float32 force terms sum with a **57 ulp spread** across 200 input
   permutations (1.09e-4 absolute on |sum|=18.01). If reductions depend on
   GPU scheduling (atomics), a bit-exact rollback digest can flip. Require
   fixed-order segmented reductions or integer fixed point + a state digest.
4. **M18 + M09 + M10 (authoring + sliding + fascia)** are cheap and go now:
   harmonic (Laplace) per-muscle weights give partition-of-unity to 3.33e-15
   with zero on foreign seeds (P12); SDF-layer tangent slide with
   re-projection keeps area to 1.24e-3 at δ/R=0.05 (P07); a tension-only
   fascia graph is a unilateral-constraint formalisation of the baseline
   intent (UNRUN for the graph itself).
5. **Kills / reversals:** the naive "low-rank bake-free basis" story is a
   **no-go** (P02: 99 % energy needs rank 16/16 for a synthetic 16-muscle
   operator; rank 14 for 95 %; truncation at 8 modes 49 %). Naive GS-XPBD
   compounds are **no-go at a 16–32 iteration budget** (P05: edge residual
   19.15 % at 16 sweeps; 1 % only at 1,024 sweeps — area error is masked
   ~0 after each projection, the edge residual is the real convergence
   signal). Block-Jacobi on this isotropic hex8 assembly was a **null result**
   (23 vs 23 iterations; P10) — re-open only on the real Neo-Hookean tangent.
6. **UNRUN high-risk research bets:** thin-shell skin (M06), Cosserat rods
   (M07), real MPM dynamics (M08, only the affine APIC roundtrip P06 was
   proven), shape-matching clusters (M15), neural reduced operator (M17),
   buckling micro-wrinkles (M19), anisotropic orientation tensor (M21),
   contact event wave (M20), plus any claim on *real* anatomy operators.

## 2. Ranked portfolio (detail in README §3)

**Build now:** M01 active-strain, M13 determinism, M18 harmonic weights +
SDF thickness, M10 fascia unilateral graph, M09 slide chart.

**Prototype next:** M03 streamfunction bulge → M04 anisotropic lobe splats
(crowd) → M07 rods → M11 calibration → M16 twin (residual + envelope) →
M20 contact event.

**Conditional / only after measurement:** M02 real operator SVD, M12 nested
modal LOD, M05 XPBD (crowd only, after acceleration), M14 block
preconditioner, M16 extrapolation, M11 identifiability (P08 cond 75.6 —
choose observables by condition number).

**Research (no crate time yet):** M06, M08, M15, M17, M19, M21.

**Kill:** "compression without a measured operator", naive PBD hero path,
any volume-preservation claim from linear stiffness, comparing to DCC quality
without a reference capture.

## 3. Probe results (executed; 12/12)

Run: `python3.13 scripts/genny/moonshot/probe_moonshot.py --out docs/genny/moonshot/probes.json`
(3.13.14, numpy 2.4.6, macOS arm64). Synthetic math only — not engine
benchmarks; all inputs deterministic.

| Probe | Headline measured | Verdict |
|---|---|---|
| P01 active strain | det err 4.44e-16; area 1.25× at λ=0.8; linear ν=.45 −4.952 % vol at 20 % stroke | **GO** |
| P02 spectral operator | ell=.03: 99 % energy rank 16/16, 95 % rank 14; trunc@8 = 49.2 %; ell=.12: 95 % at 10 | **NO-GO naive** |
| P03 streamfunction bulge | max div 2.37e-9; closure 4.22e-4; axial/radial −1.9992; 2 mm bulge ↔ 0.502 % shortening | **GO** |
| P04 splat lobes | k=1 0.7148, k=3 0.0982, k=4 0.0793, k=6 0.0166; ≤5 % at k=6 | **CONDITIONAL** |
| P05 XPBD compound | 16 sweeps → edge residual 19.15 %, height 1.0175; ≤1 % at 1,024 sweeps | **NO-GO at 16–32** |
| P06 APIC roundtrip | quad 7.1e-15 / 6.4e-15; linear also 1.4e-14 | **GO (exactness only)** |
| P07 SDF slide | reprojected area ratio 0.99875674; raw 1.0012536; lift 0.12492 mm | **GO (reproject)** |
| P08 identifiability | singular values 7.99 / 1.00 / 0.106; cond 75.62 | **CONDITIONAL** |
| P09 f32 order | 57 ulp spread over 200 permutations; pairwise err 1.14e-6 | **GO (fix order)** |
| P10 block Jacobi | 23 vs 23 PCG iterations (blocks scalar → same as point) | **null / untested** |
| P11 predictive twin | linear 0.0373 in-dist / 0.2275 extrap; quad 0.0380 / 0.2125 | **CONDITIONAL** |
| P12 harmonic weights | partition-of-unity err 3.33e-15; weights [5.9e-5, 0.933] | **GO** |

**UNRUN (honest label; no probe):** M06, M07, M10 fascia graph, M14 on real
tangent, M15, M17, M19, M20, M21; everything about real anatomy operators
(M02/M12/M16); P06 does not test dynamics or stress transfer.

## 4. Integration into the shared `AnatomyAssetSoA` / WGSL pipeline

Fields and dispatch sketch are in README §6. Short form:

```
AnatomyAssetSoA {
  revision, source_sha256, cook_sha256, n_verts, n_tets, n_muscles, n_lods;
  per-vertex:  rest_pos, rest_normal, bone_idx[4], bone_w[4],
               muscle_w (sparse CSR ≤4), thickness, sld_seed[2];
  per-muscle:  tet_range, fibre_axis, s_max (λ_a), rest_len,
               sigma_x, sigma_r (M03), activation_driver;
  per-tet:     verts[4], rest_Dm_inv[9], volume0, muscle_id,
               fibre_m0[3], material_id;
  runtime:     activation[n_muscles], slide[2;n_verts], digest[32];
}
```

WGSL passes: (1) activation_drive → λ_a; (2) tet_precompute `F_a`,
`F_e = F F_a^-1` → existing implicit solve (M01); (3) low tier/crowd
`bulge_operator` M03/M04 (no solve); (4) `slide_update` M09 with re-projection
+ friction cone; (5) `digest` (M13) fixed-order segmented reduction.
Crowd = M04 only; hero = M01 + additive M09/M20. Never two live skin solvers;
low tiers replace the tet solve, they do not add to it.

Type-state/handles: `AnatomyRef<Cooked>` → `Bound<Gpu>` via a generation
handle; `revision` + `cook_sha256` pinned; deterministic cook rejects bad
topology.

## 5. License / provenance

All probes are clean-room numpy (no external code/data imported). External
papers/docs are cited in README §7 as prior-art pointers (Stable Neo-Hookean
PDF, Houdini Vellum/Otis docs, Chaos Flesh docs, APIC). No external asset was
used. No new dependencies; scripts are stdlib + numpy only. Do not copy
Houdini/Chaos docs, assets or terms.

## 6. Recommendation

Adopt M01 + M13 + M18 + M10 + M09 in the next shared pipeline wave; prototype
M03 then M04; explicitly do not fund M02/M05/M14 until the gates in README
§8 fire. Re-run `probe_moonshot.py` before quoting any number.
