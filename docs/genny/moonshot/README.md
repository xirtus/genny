# Anatomy moonshot ledger — outside-the-box bets for procedural muscle / fascia / skin

Status: research challenge report, 2026-12-21 (America/Chicago).
Author: `moonshot-bets` (subagent of `lead`). Mode: ENGINE R&D.
Writes confined to `docs/genny/moonshot/`, `docs/genny/agents/05-report.md`,
`scripts/genny/moonshot/`. No crate/source edits, no commits.

Read with: [05-report.md](../agents/05-report.md) · [probes.json](probes.json) ·
[probe_moonshot.py](../../../scripts/genny/moonshot/probe_moonshot.py).

---

## 0. What this is

This is the **challenger** document for the four-agent baseline (procedural
anatomy generator, WGSL anatomy solver, skin sliding / Delta Mush transfer,
Houdini Otis dissection). It asks: *which ideas would make Otis's layered
muscle → tissue → skin behaviour a side effect of something cheaper and more
native to Foreplay, rather than a re-implementation of Houdini primitives?*

Every probe here is a **synthetic math micro-probe** (pure Python + numpy, no
Cargo deps, deterministic seeds). None is a product measurement, a benchmark of
repo code, or an accuracy claim against real anatomy. Numbers are copied from
`probes.json`; `UNRUN` is used wherever no experiment was executed.

There are **21 distinct approaches** below (M01–M21), **6 high-risk**
(M06, M08, M15, M17, M19, M21), and **12 executed probes** (P01–P12).

---

## 1. The baseline, in one breath

From the current tissue lab / anatomy research (do not re-derive here):

- implicit **Neo-Hookean tet cages** with per-tet pressure / volume,
  Maxwell viscoelasticity (`elastic.rs`), 384 / 1,296 tets, 0.2–1.5 ms p95 at
  120 Hz on the M5 class;
- activation as **additive active fibre stress** `P_a = a T_max (F m0)⊗m0`,
  pinned ends, fibre direction per tet, activation from joint-angle tables;
- **fascia/sheath v1 = tension-only directional edges** with a slide/friction
  limit; tendons = pin weights;
- a separate **additive squishy surface field** (depth, jiggle, volume, flex,
  thickness radius, plastification, hysteresis-gated oscillator) with contact
  penetration from spheres/planes; `tet_impulse` is the existing actuator;
- **procedural authoring** from rig-derived bone-weight masks, thickness ray
  cast and joint axes; one baked descriptor (deterministic JSON) per region;
- mesh stays the rendered skin (`MHR`), not a DCC round trip; no Houdini/Chaos
  asset or code.

Strengths: in-repo, measured, deterministic-ish, GPU-friendly, and honest
about being a physiologically-inspired game model.

Gaps this ledger attacks:

1. **Linear-stiffness bulge is volume-wrong by construction** at game-size
   strokes (P01: ν=0.45 loses ~4.95 % volume at 20 % shortening).
2. **Sliding is a post-skin tangent scalar today** (`s_i` in the squishy
   field); Otis-style *tissue slides over muscle across a layer* has no
   silhouette-scale surrogate in the baseline.
3. **Every tier pays tet-solve cost**: hero cages at 1,296 tets do not scale
   to crowd; no analytic/closed-form geometry sits between "solve" and
   "spring".
4. **Authoring is per-character baked, not measured against an operator
   basis**: no compression argument, no calibration identifiability design,
   no LOD invariant.
5. **Determinism is assumed, not enforced**: atomic reductions reorder
   float32 sums; a bit-exact rollback digest can flip (P09).
6. It re-implements DCC *layer semantics* (muscle→fat→skin→slide). That is
   safe, but it is not the cheapest or the most differentiable story.

---

## 2. Six challenges to the baseline

1. **Stop paying for incompressibility with a linear law.** Use a multiplicative
   isochoric active-strain frame (M01): `F = F_e F_a`, `det F_a = 1` exactly,
   one scalar activation; the existing pressure/volume term then does the
   lateral bulge. The baseline's additive active stress is a valid contractile
   spring, but the linear-elastic *bulge* still needs the nonlinear volume term
   to be right; P01 quantifies the gap.
2. **A muscle is not only a tet volume.** A divergence-free analytic
   *streamfunction bulge operator* (M03) gives a closed-form, solver-free,
   isochoric belly bulge for ~zero cost; the streamfunction (not a source/sink
   doublet) is the right primitive. Use it as the low tier and as the
   activation target the elastic tier should approach.
3. **Crowd LOD should be anisotropic lobes, not smaller cages.** Four to six
   anisotropic splat lobes per muscle, packed per character instance (M04).
   P04: one isotropic Gaussian has 71.5 % L2 profile error; six equal-width
   lobes reach 1.66 % on a smooth flat-top profile.
4. **Skin sliding is a chart problem.** A tangent-slip coordinate on an SDF /
   implicit layer, re-projected each step (M09), is kinematic, area-stable to
   O(δ²) (P07: 1.24e-3 drift at δ/R=0.05) and avoids a second solid. This
   replaces the "slide attachments" idea without copying its data model.
5. **Compression is earned, not assumed.** P02 shows localized per-muscle
   fields are *not* low-rank (99 % energy at rank 16/16 at ell=0.03). Do not
   build a "bake-free basis" story until a real cooked operator measures
   it; prefer nested SVD LOD only if the real spectrum supports it (M02/M12).
6. **Determinism must be a typed contract, not a hope.** P09: 1,296 float32
   force terms spread 57 ulp across 200 input permutations. Fixed-order
   segmented reductions (or integer fixed point) + state digest → (M13).

---

## 3. Ranked portfolio

### Build now (cheap, lands inside the shared AnatomyAssetSoA / WGSL pipeline)

| # | Bet | Why now | First gate |
|---|---|---|---|
| M01 | Isochoric multiplicative active strain `λ_a` | P01 exact; 1 scalar per muscle; fits existing tet cage | det F_a=1, 20 % stroke, ΔV/V0 ≤2 %, 0 rollbacks |
| M13 | Deterministic reduction contract + state digest | P09 shows real spread; cross-cutting | 1,000 replay digests identical; rollback ≤1 tick |
| M18 | Harmonic (Laplace) muscle weight fields + SDF thickness | P12 partition-of-unity 3e-15; seam-free by construction | 8 masks, seam ≤.02, hold-out landmarks |
| M10 | Tension-only fascia graph with unilateral constraint & slide limit | already the baseline intent; formalise as a constraint set | no compression stiffness; 120 Hz stable; slide ≤8 mm |
| M09 | SDF-layer tangent-slip skin chart + re-projection | P07 valid; small kernel, no second solver | 5 mm drag recovers ≥95 % in 1 s; area drift ≤ O(δ²) bound |

### Prototype next (one wave each, measurable)

| # | Bet | Probe status | Cheapest decisive gate |
|---|---|---|---|
| M03 | Divergence-free streamfunction bulge operator | P03: div 2.4e-9, closure 4.2e-4 | silhouette ~2 mm belly bulge at 0.5 % axial shortening; cost <0.05 ms hero |
| M04 | Anisotropic lobe splats for crowd | P04: 6 lobes ≤1.66 % | crowd 64 chars: silhouette P95 ≤2 mm vs hero at ≥8 m, ≤0.15 ms |
| M07 | Cosserat rods for slender muscles / fascia bands | UNRUN | 1-D stroke/twist vs tet cage; ≤0.02 ms per rod chain |
| M11 | Differentiable calibration + observable design | P08: cond 75.6 for 3 observables | held-out landmark/relaxation P95 ≤2 mm, identifiability cond ≤30 |
| M16 | Predictive twin: joint angle → activation | P11: in-dist RMSE 0.037, extrapolation 0.227 | held-out pose RMSE ≤0.05 with residual solver, out-of-envelope check |
| M20 | Event-driven Hertzian contact dent + 1-D wave | UNRUN | rebound/dent wave gates; 0 extra state beyond ring buffer |
| M02 | Measured spectral operator compression (only after real operator) | P02 is a no-go for naive basis | real cooked operator: rank ≤60 % of muscle count at ≥99 % energy OR kill |
| M12 | Nested modal LOD + state handoff | P02 only (synthetic) | transition jump ≤0.5 px, no hysteresis oscillation |
| M05 | XPBD/PBD compound fallback for crowd only | P05: **no-go at 16 sweeps** (needs ~1024) | revisit only with damping/Anderson; do not put in hero path |

### Research bets (high risk / high reward; UNRUN — go/no-go before any crate work)

| # | Bet | Why high-risk | Kills it |
|---|---|---|---|
| M08 | MPM / wavelet material-point tissue | P06 only proves APIC affine roundtrip (7.1e-15); real cost/topology/plasticity untested | >1.5 ms hero, energy drift >1 %, bake cost > cage |
| M15 | Shape-matching / cluster-based meshless elasticity | needs polar decomposition per cluster; volume not natural | volume drift, artifacts on sliding |
| M17 | Neural reduced operator (tiny per-body MLP/conditioned operator) | needs owned training data + license clean | held-out ≤2 mm at <0.05 ms; extrapolation |
| M06 | Thin-shell skin (membrane + bending, Kirchhoff-Love) | needs shell/surface code, hard with contacts | wave speed + wrinkle scale matches measured data |
| M19 | Buckling micro-wrinkle eigenmodes from compression | analytic scaling only, unvalidated | wavelength/growth matches captured data |
| M21 | Fascia orientation-tensor (anisotropic passive) field | no clean data authority | improves held-out anisotropic response |

### Kill / do not do

- **Kill the "SVD compress the localised per-muscle operator" story** until
  a real operator shows low rank (P02). Do not repeat the assertion.
- **Kill naive GS-XPBD muscle compounds for hero** (P05); only crowd tier
  after an acceleration study.
- Do not build a second live skin solver (baseline rule) — M09/M20 must stay
  additive/kinematic around the authoritative tet solver.
- Do not claim volume preservation from a linear-stiffness model (P01).
- Do not compare to Houdini/Chaos quality without a reference capture.

---

## 4. Approach ledger (21 bets)

Legend: **risk** L/M/H (H = high-risk bets); **probe** = executed id or UNRUN;
**go/no-go** is the gate text that decides.

### M01 — Isochoric multiplicative active-strain muscle · risk M · P01 · **GO**

- **Hypothesis:** `F = F_e F_a` with `F_a(λ_a, m) = λ_a m⊗m + λ_a^-1/2 (I − m⊗m)`,
  `λ_a = 1 − s_max·a` (s_max ≤ 0.4), gives exactly isochoric fibre shortening
  with one scalar per muscle; the passive Neo-Hookean + pressure solve on
  `F_e = F F_a^-1` produces the lateral bulge. Replaces the additive active
  stress as the default for closed muscles.
- **Math/mechanism:** `det F_a = λ_a · λ_a^-1 = 1`; transverse area grows `1/λ_a`
  (1.25× at 20 % shortening); `P_e = ∂W(F_e)/∂F`. Fits the existing tet layout
  unchanged (no new solve).
- **Gate:** det F_a=1 to 1e-12; with the existing implicit solve: rest identity
  at a=0; ≥20 % fibre stroke at peak with |ΔV|/V0 ≤2 %; 0 rollbacks; 60↔120 Hz
  agreement ≤5 %; p95 ≤1 ms for 1 muscle, ≤2 ms 4 groups.
- **Budget:** same as today's cage (0.2–0.3 ms for 384 tets); +1 f32 per muscle.
- **Assets/authority:** per-tet `m0` (fibre direction, existing), group id,
  `s_max`; existing `elastic.rs` contract; measured against tissue lab.
- **Failure:** buckling / non-objective if fibres are not material; large-`a`
  singular `F_e`; local inversion at pinned ends.
- **Probe:** P01 — det error 4.44e-16 for λ_a∈[0.6,0.9]; linear ν=0.45 volume
  error −4.952 % at 20 % stroke (ν=0.3 −10.11 %, ν=0.49 −3.552 %).

### M02 — Spectral low-rank muscle→skin operator · risk M · P02 · **NO-GO for naive basis; CONDITIONAL on measured operator**

- **Hypothesis:** the V×M per-muscle skin displacement matrix is compressible
  to rank r ≪ M (`u = U_r Σ_r V_rᵀ a`), making runtime a small matvec and
  giving nested LOD for free.
- **Math:** SVD; energy threshold rank; runtime `2Vr` flops.
- **Gate:** rank at ≥99 % energy ≤60 % of M AND truncation error ≤2 % at that
  rank; measured on a real cooked operator (not synthetic).
- **Budget:** if true, V=10k, M=24, r=8: 160k MAC/frame, ~1 MB f16 → very cheap.
- **Failure:** localised fields are nearly independent → rank≈M (P02);
  compression without a measured operator is a story, not a design.
- **Probe:** synthetic 16-muscle × 2048-vertex operator, ell=0.03: 90 % energy
  rank 13/16, 95 % at 14, 99 % at 16; truncation at 8 modes 49.2 %; ell=0.12
  (strong coupling) gets 95 % at rank 10. Storage ratio 1.0× at r=16.

### M03 — Streamfunction divergence-free analytic bulge operator · risk H · P03 · **GO (prototype)**

- **Hypothesis:** an axisymmetric divergence-free displacement field built
  from a streamfunction ψ (a quadrupole: belly outflow, end inflow) gives an
  analytic isochoric belly bulge with O(V·M) cost and no solver; can serve as
  the low tier and as target for M01.
- **Math:** `u_x = (1/r)∂ψ/∂r`, `u_r = −(1/r)∂ψ/∂x`,
  `ψ = (r²/σ_r²)(x/σ_x) exp(−x²/2σ_x² − r²/2σ_r²)`; divergence zero by
  construction. (A source/sink doublet is also divergence-free but has **zero
  lateral field on the belly midplane** — it is axial transport, wrong primitive.)
- **Gate:** |div u| ≤1e-6 grid units; closed flux residual ≤1 %; mean axial
  strain = −2·mean radial strain within 1 %; visible 2 mm belly bulge per
  0.5 % mean shortening (σ_x = 6 cm); cost ≤0.05 ms hero for 24 muscles.
- **Budget:** 24 kernels × (V=16k) ≈ 0.4 M evals/frame; can be precomputed as
  3-channel displacement per vertex × muscles basis (static rest-only geometry).
- **Assets:** per-muscle segment (origin, insertion, radius, σ), rest positions;
  no volume mesh needed.
- **Failure:** not a force equilibrium (must be blended with the elastic
  tier); singular outside ideal medium; kinematic field can look "inflated"
  if blended wrong.
- **Probe:** P03 — max |div|=2.37e-9, closure 4.22e-4, axial/radial ratio
  −1.9992, peak/mean radial 22.76× (localisation knob), 2 mm belly bulge ↔
  0.502 % mean axial shortening.

### M04 — Anisotropic lobe splats for crowd · risk M · P04 · **GO (crowd LOD)**

- **Hypothesis:** crowd tier = 3–8 anisotropic Gaussian lobes per muscle
  applied along a cheap direction field on the skinned surface, amplitude =
  activation (analytic, memoryless). Replaces a smaller tet solve.
- **Math:** `u(n) = Σ_k A_k a exp(−((n−c_k)·t)²/2σ_∥² − …) n` per lobe, with
  lobe centres pre-baked along the fibre.
- **Gate:** silhouette P95 ≤2 mm vs hero at ≥8 m; ≤0.15 ms for the whole
  crowd armature (CPU + GPU); 8–16 LODs; no temporal popping (amplitude only).
- **Budget:** ≤ 24 muscles × 6 lobes × 64 crowds = 9,216 lobes/frame ≈ fine
  for a single instanced draw; state = 1 f32 per muscle activation.
- **Assets:** rest surface + per-muscle frame; shares M03/M01 amplitude.
- **Failure:** flat-top profile is hard for one Gaussian (P04 k=1 71.5 % L2);
  normals/grazing-angle fidelity untested; depth ordering with clothing.
- **Probe:** P04 — k=1 0.7148, k=3 0.0982, k=4 0.0793, k=6 0.0166, k=8 0.0057;
  first ≤5 % at k=6.

### M05 — XPBD / PBD compound "muscle bag" with global volume constraint · risk M · P05 · **NO-GO at 16–32 iterations**

- **Hypothesis:** 16–32 Gauss-Seidel sweeps with a global area/volume
  constraint is a cheap, stable crowd alternative to an implicit tet solve.
- **Math:** alternating distance-constraint projections with one global
  `C=A−A0` projection `p_i ← p_i − λ ∇_i A`, `λ = C/Σ|∇A|²`.
- **Gate:** ≤16 sweeps → area error ≤0.5 % and edge residual ≤1 %.
- **Budget:** 48 verts × 16 sweeps = 768 edge ops → cheap if it converged.
- **Failure:** **linear convergence**: P05 needs ~1,024 sweeps for 1 % edge
  residual; area error is masked (~0 after every projection), so the naïve
  "area looks fine" reading is a measurement trap. Need damping / Anderson.
- **Probe:** P05 — at 16 sweeps edge residual 19.15 %, height ratio 1.0175;
  1 % edge residual at 1,024 sweeps (height ratio 1.25 ≈ isochoric).
- **Verdict:** kill for hero; not a drop-in crowd tier until accelerated.

### M06 — Thin-shell skin (membrane + bending) · risk H · UNRUN

- **Hypothesis:** solve the skin surface directly as a thin elastic shell
  (membrane tension + bending) with thickness from SDF; drop the thin tet ring.
- **Math:** shell strain `ε(Γ)` from surface metric; bending from curvature
  change; implicit/XPBD or spectral modes; thickness `h(x)` from ray cast.
- **Gate:** 1 cm dent returns with 2 rebounds; same wave speed; ≤0.5 ms hero;
  no inversion at joints; area/volume drift bounds.
- **Budget:** unknown; ≈surface-vertex count, no volume unknowns.
- **Assets/authority:** rest surface + thickness field; needs shell/contact
  implementation; no data yet.
- **Failure:** shell locking / contact ambiguity; volume-preservation weaker
  than tets; hard with skinning at joints.
- **UNRUN.** Not first wave — the tet volume remains the volume truth.

### M07 — Cosserat / discrete elastic rods for slender muscles and fascia bands · risk M · UNRUN

- **Hypothesis:** thin/long muscles, tendons, and fascia bands are 1-D
  centreline + twist; a discrete elastic rod (DER) is far cheaper than 3-D
  tets and gives twist that cable edges cannot.
- **Math:** Cosserat rod energy (stretch, shear, bend, twist); implicit
  integration; activation = rest-length scaling; attached to rig endpoints.
- **Gate:** axial stroke & twist match tet cage within 5 % on 3 test muscles;
  ≤0.02 ms per rod chain; no length drift.
- **Budget:** 16 rods × 30 nodes → negligible.
- **Assets:** centreline curves from generator skeleton; fibre attachment
  bands; muscle→tendon pin weights.
- **Failure:** thin muscles may buckle; rod-skin coupling needs skinning
  weights; validation needed.
- **UNRUN.**

### M08 — MPM / wavelet material-point tissue · risk H · P06 only · **RESEARCH**

- **Hypothesis:** particles + background grid (or wavelet/grid-free
  material-point) avoid tet connectivity and give topology-free slicing,
  remesh-free authoring, plasticity.
- **Math:** APIC P2G/G2P with quadratic B-splines; elasticity via particle
  F; no mesh. Stage: 1-D affine roundtrip only.
- **Gate:** affine roundtrip ≤1e-12 (P06 ✓); then energy conservation ≤1 % over
  6 periods, ≤1.5 ms hero, surface extraction ≤0.5 ms, re-cook deterministic.
- **Budget:** grid transfer cost O(particles × 27 nodes) per step; likely too
  heavy for hero without a second-tier design.
- **Assets:** per-particle F and volume; owned shape data.
- **Failure:** energy noise, particle-grid splat cost, slicing contact.
- **Probe:** P06 — quadratic B-spline+APIC affine roundtrip 7.1e-15 / 6.4e-15;
  linear B-spline also affine-exact (1.4e-14), so exactness does not
  discriminate; C1/energy behaviour is untested.

### M09 — SDF-layer tangent-slip skin chart · risk M · P07 · **GO (next wave)**

- **Hypothesis:** store a tangent slide coordinate `s∈R²` on an implicit/
  SDF surface layer; migrate it with surface tangential velocity and
  re-project to the SDF; the layer slides over the volume without a second
  solid. Replaces Otis "slide attachment" semantics.
- **Math:** `s ← s + Δt P_t v`; `x = SDF project(x0(s) + n h(s))`; friction
  cone/tether restore; `s` reset at separation.
- **Gate:** 5 mm drag recovers ≥95 % by 1 s; no interpenetration; area drift
  ≤O(δ²) bound (P07 1.24e-3 at δ/R=0.05); ≤0.05 ms; 2-sided contact.
- **Budget:** per-vertex 2 f32 slide + 1 projection (O(V) or local).
- **Assets:** per-vertex anchor chart, SDF or closest-point; friction param.
- **Failure:** chart distortion near high curvature; re-projection branch;
  slip hysteresis bookkeeping; needs contact velocity.
- **Probe:** P07 — reprojected area ratio 0.99875674 (drift 1.24e-3);
  raw-tangent area 1.0012536, radial excursion 0.12492 mm; offset layer
  0.99887212.

### M10 — Tension-only fascia graph + slide limit (unilateral) · risk M · P05 partial · **GO (build simple)**

- **Hypothesis:** sheath as a sparse tension-only graph (no compression
  stiffness) plus a bounded slide constraint; global envelope pressure
  multiplier optional.
- **Math:** constraint `C=max(0, |e|−l_rest(1+εmax))`; no negative stiffness;
  friction cone on slide; clamp slip to 8 mm.
- **Gate:** no compression stiffness (force=0 in compression); 120 Hz stable
  with 2 substeps; slide ≤8 mm then recovery; 0 rollbacks; ≤0.1 ms.
- **Budget:** ~2k edges for a torso; one pass per substep.
- **Assets:** fascia graph from generator (region boundaries + fibre dirs).
- **Failure:** unilateral constraints chatter; coupling to tet pressure.
- **Probe:** P05's global constraint projection is the nearest measured piece
  (projection is stable, convergence slow); fascia graph itself **UNRUN**.

### M11 — Differentiable calibration + observable design · risk M · P08 · **CONDITIONAL**

- **Hypothesis:** fit (T_max, stiffness, damping) to captured jiggle traces
  by finite differences/adjoint; choose observables by Jacobian condition
  number; hold out poses/body shapes.
- **Math:** `θ* = argmin Σ ||y(θ) − y*||²`; scaled Jacobian `d obs / d ln θ`;
  condition number gate.
- **Gate:** held-out landmark P95 ≤2 mm; condition number ≤30; no parameter
  outside its physiological range.
- **Budget:** offline cook, minutes per character; tiny runtime (params only).
- **Assets/authority:** owned motion/EMG capture or animation reference; no
  third-party data without license.
- **Failure:** unidentifiable parameters (P08 cond 75.6 with 3 observables);
  overfit to one pose; needs residuals.
- **Probe:** P08 — singular values 7.99 / 1.00 / 0.106, condition 75.62 →
  these 3 observables are insufficient; add release-time/energy observables.

### M12 — Nested modal LOD with state handoff · risk M · P02 only · **CONDITIONAL**

- **Hypothesis:** activation→displacement is a truncated SVD basis; switching
  LOD is dropping modes, not switching models; state transfer is analytic
  (same coefficients).
- **Math:** nested subspaces `U_r ⊂ U_R`; handoff = identity on coefficients.
- **Gate:** jump ≤0.5 px at 1080p on LOD switch; no hysteresis churn; error
  at tier ≤ gate silhouette.
- **Budget:** only meaningful if M02 finds a low-rank real operator (P02
  says probably not for localised muscles).
- **Failure:** if spectrum is flat (P02), the 8-mode crowd loses ~49 %
  displacement (not acceptable) → then keep M04 splats instead.
- **UNRUN on real operator.**

### M13 — Deterministic timeline: fixed-order reduction + state digest · risk M · P09 · **BUILD NOW**

- **Hypothesis:** bit-exact replay requires fixed reduction order (or integer
  fixed point) and a digest of the full simulation state at tick boundaries.
- **Math:** canonical reduction tree; segmented scan per workgroup; no
  atomics for state sums; digest = hash(f32 bit patterns ordered by index).
- **Gate:** 1,000 replays → identical digest; resimulate after rollback ≤1
  tick: 0 divergent words for 10,000 ticks; cost ≤0.02 ms.
- **Budget:** negligible extra.
- **Assets:** tick/state schema; golden corpus.
- **Failure:** float conversion in different drivers (fma contraction!),
  shader compiler differences → need explicit `fma`-free ops or fixed point.
- **Probe:** P09 — 1,296 f32 terms: permutation spread 57 ulp (1.09e-4 abs
  on |sum|=18.01); numpy pairwise err 1.14e-6; sequential 3.81e-6.

### M14 — Block-sparse preconditioner (block Jacobi / coloured GS / hierarchical) · risk M · P10 null · **REOPEN ONLY ON REAL TANGENT**

- **Hypothesis:** the implicit solve is preconditioned per node by a 3×3
  block from the Neo-Hookean tangent (matrix-free), cutting iterations ≥2×.
- **Gate:** ≤50 % of point-Jacobi iterations at the same residual, on the
  real Hessian; ≤+10 % memory.
- **Probe:** P10 — 23 vs 23 iterations; on this isotropic hex8 assembly the
  nodal 3×3 diagonal blocks are scalar → block Jacobi == point Jacobi. The
  preconditioner question is NOT answered by this probe.
- **UNRUN on real tangent.**

### M15 — Shape-matching / cluster-based meshless elasticity · risk H · UNRUN

- **Hypothesis:** per-cluster 3×3 fit (polar decomposition) + volume
  constraint is a meshless, connectivity-free elastic tier on the GPU.
- **Gate:** volume drift ≤2 %; 0.5 mm accuracy vs tet cage on 3 poses; ≤0.3 ms.
- **Failure:** volume constraint not natural; plastic history / contact
  handling; cluster seams.
- **UNRUN.**

### M16 — Predictive twin: joint angle → activation · risk M · P11 · **CONDITIONAL**

- **Hypothesis:** small monotone/ridge regression (or tiny MLP) predicts
  activation from joint angles at runtime; residual solve handles surprises.
- **Gate:** held-out activation RMSE ≤0.05; extrapolation ≤0.10; ≤100 params.
- **Probe:** P11 — linear in-dist 0.0373 but extrapolation 0.227; quadratic
  0.0380 / 0.2125. In-distribution passes, extrapolation fails → needs
  residual physics and envelope gating.
- **UNRUN on real anatomy data.**

### M17 — Neural reduced operator / operator learning · risk H · UNRUN

- **Hypothesis:** per-body small MLP / graph operator predicts
  activation→skin displacement (or a latent force field) and replaces the
  per-frame solve on hero/crowd.
- **Gate:** held-out ≤2 mm; extrapolation envelope; <0.05 ms; model bytes ≤64 KB;
  training data fully owned; license clean.
- **Failure:** data acquisition/license, drift, no per-word determinism story
  (weight quantization order), generalization across bodies.
- **UNRUN.**

### M18 — Harmonic (Laplace) muscle weights + SDF thickness cook · risk L–M · P12 · **BUILD NOW**

- **Hypothesis:** per-muscle weight fields = harmonic functions with seeds on
  the surface; thickness from SDF/ray; deterministic cook → content hash.
  Removes per-character hand-painted masks.
- **Math:** solve `L w_j = 0`, `w_j|seed_j = 1`, `w_j|other = 0`; partition of
  unity follows. Symmetric seeds → symmetry.
- **Gate:** partition of unity to 1e-9; weights∈[0,1]; zero on foreign seeds;
  seam ≤0.02; 8 masks ≥95 % region precision; deterministic hash.
- **Budget:** cook-time only (one sparse Laplacian solve per muscle).
- **Assets:** mesh/graph Laplacian, seeds (auto from joint axes + bones).
- **Failure:** seed placement quality; thin regions, holes; symmetry not
  guaranteed unless seeds symmetric.
- **Probe:** P12 — max partition error 3.33e-15; weights [5.89e-5, 0.933];
  zero on foreign seeds (528 unknowns, 8 seeds, grid).

### M19 — Buckling micro-wrinkle eigenmodes from compression · risk H · UNRUN

- **Hypothesis:** compressive skin stress selects wrinkle wavelengths
  (buckling eigenmodes of the compressed shell); derive from the stress
  state, not authoring.
- **Gate:** wavelength/growth matches captured data; ≤0.05 ms; no popping.
- **Failure:** needs stress at the surface, validation data; speculative.
- **UNRUN.**

### M20 — Event-driven Hertzian contact dent + 1-D wave · risk M · UNRUN

- **Hypothesis:** per-contact analytic dent (Hertzian profile) + 1-D wave
  along the compact site graph, only active during contacts; replaces
  additive squishy field state.
- **Gate:** ≥2 rebounds, residual <0.5 mm by 2 s; monotone in press depth;
  wave front speed 3–5 m/s; ≤0.02 ms when no contact.
- **Failure:** multiple contacts overlap; wave on arbitrary graph.
- **UNRUN.** (baseline has the squishy field; this is an alternative.)

### M21 — Fascia anisotropic orientation-tensor field · risk H · UNRUN

- **Hypothesis:** a per-region fibre orientation tensor (from anatomy priors)
  drives an anisotropic passive stiffness; replaces hand-authored bands.
- **Gate:** improves held-out anisotropic response vs isotropic within same
  tet count; no new assets beyond a small per-region tensor field.
- **Failure:** no clean data authority; could add tunable knobs without proof.
- **UNRUN.**

---

## 5. Probe ledger (all executed, 12/12; deterministic)

Run: `python3.13 scripts/genny/moonshot/probe_moonshot.py --out docs/genny/moonshot/probes.json`
(interpreter 3.13.14, numpy 2.4.6, macOS arm64). `probes.json` carries per-probe
`metrics`, `gate`, `verdict`, `interpretation`, `limitations`. All numbers
below are from that file; wall times are on the order of 0.001–3 s (not
benchmarks of engine code).

| Probe | What was tested | headline measured | verdict |
|---|---|---|---|
| P01 | active-strain frame vs linear lateral bulge | det err 4.44e-16; area 1.25× at λ=0.8; linear ν=0.45: −4.952 % volume at 20 % stroke | GO |
| P02 | SVD of synthetic 16-muscle→2048-vertex operator, 5 smoothing lengths | ell=0.03: 99 % energy rank 16/16; 95 % rank 14; trunc at 8 modes 49.2 %; ell=0.12: 95 % at 10 | NO-GO naive basis |
| P03 | streamfunction bulge: div & flux closure | max div 2.37e-9; closure 4.22e-4; axial/radial −1.9992; 2 mm bulge ↔ 0.502 % shortening | GO |
| P04 | isotropic lobe fit to flat-top bulge profile | k=1 0.7148, k=3 0.0982, k=4 0.0793, k=6 0.0166; first ≤5 % at 6 | CONDITIONAL |
| P05 | XPBD compound, contracted bag + global area | 16 sweeps: edge residual 19.15 %, height 1.0175; ≤1 % only at 1,024 sweeps | NO-GO at 16–32 |
| P06 | APIC 1-D affine roundtrip (quad vs linear B-spline) | quad 7.1e-15 / 6.4e-15; linear also 1.4e-14 | GO (exactness only) |
| P07 | 5 mm tangent slide on R=10 cm sphere ± re-projection | reprojected area ratio 0.99875674; raw 1.0012536; radial lift 0.12492 mm | GO (reproject) |
| P08 | identifiability of (k,c,T) from 3 observables | singular values 7.99 / 1.00 / 0.106, cond 75.62 | CONDITIONAL |
| P09 | f32 sum order, 1,296 terms, 200 permutations | spread 57 ulp (1.09e-4 abs); pairwise err 1.14e-6 | GO (must fix order) |
| P10 | point vs 3×3 block Jacobi PCG, hetero hex8 | 23 vs 23 iterations (blocks scalar; null result) | UNTESTED on real tangent |
| P11 | joint-angle→activation ridge (5 joints, 24 muscles) | linear 0.0373 in-dist / 0.2275 extrap; quadratic 0.0380 / 0.2125 | CONDITIONAL |
| P12 | harmonic weight fields on 30×20 grid, 8 seeds | partition-of-unity err 3.33e-15; weights [5.9e-5, 0.933] | GO |

**Explicitly UNRUN (no probe executed):** M06 thin shell, M07 rods,
M08 real MPM dynamics (only affine roundtrip P06), M10 fascia graph,
M14 on a real tangent, M15 shape matching, M17 neural operator,
M19 buckling, M20 contact wave, M21 orientation tensor, plus all
M02/M12/M16 claims about a *real* mesh or real motion data.

**Probe honesty notes:**

- P02's spectrum is an artefact of my synthetic Gaussian fields and a
  Gaussian low-pass. It shows a mechanism can fail; it does not measure real
  anatomy's operator.
- P05's "area error ~0 after every projection" is a measurement trap —
  gate on the edge residual, not on area.
- P10 is a null result, not a verdict on preconditioners.
- P11's synthetic target is arbitrary; only the estimation protocol is
  demonstrated.
- P08's 1-DOF model is not an anatomy model.

---

## 6. Integration with the shared `AnatomyAssetSoA` / WGSL pipeline

Proposed SoA layout (names are a suggestion for lead + solver-architect;
this task does not edit crates). `cook` computes; `runtime` only uploads.

```
AnatomyAssetSoA (per character, immutable rest part hashed)
  revision: u64, source_sha256: [u8;32], cook_sha256: [u8;32]
  n_verts, n_tets, n_muscles, n_lods
  // per-vertex (skinned skin)
  rest_pos: [f32;3], rest_normal: [f32;3]
  bone_idx: [u16;4], bone_w: [f32;4]
  muscle_w: sparse CSR (vertex -> (muscle_id, weight) up to 4)
  thickness: f32|f16, sld_seed: [f32;2]   // M09 slide chart (rest)
  // per-muscle
  fibre_axis: [f32;3] or per-tet m0; tet_start: u32, tet_count: u32
  lambda_a_max: f32 (s_max in M01); rest_len, sigma_x, sigma_r (M03)
  activator: u8 (joint-angle table index) or twin weights (M16)
  // per-tet
  verts: [u32;4]; rest_Dm_inv: [f32;9]; volume0: f32
  muscle_id: u16; fibre_m0: [f32;3]; material_id: u16
  // runtime state (double buffer, per tick)
  activation: [f32; n_muscles]
  slide: [f32;2; n_verts]                 // M09
  digest: [u8;32]                          // M13
```

WGSL dispatch sketch (compute, 120 Hz):

1. `activation_drive`: joint angles → per-muscle `a` (table or M16 twin);
   `λ_a = 1 − s_max·a` (M01) — trivial cost.
2. `build_F_a` / `tet_precompute`: per-tet `F_a`, `P_e` at SIMD-in-vertex;
   reuse existing implicit solver on `F_e = F F_a^-1` (M01).
3. `bulge_operator` (M03/M04): low tier / crowd: evaluate streamfunction or
   splat lobes into a per-vertex displacement buffer. No solve.
4. `slide_update` (M09): integrate tangent velocity, re-project to SDF,
   friction cone.
5. `digest`: fixed-order segmented reduction over device indices (M13).

Crowd path: `M04` only (no tet solve), optionally `M03`; hero path: M01
solver + M09/M20 additive layers. **Never two live skin solvers** — M03/M04
are the low tiers replacing, not adding to, the tet solve.

Type-state / handles: `AnatomyRef<Cooked>` → `Bound<Gpu>` via a generation
handle in the asset store; no string ids; `revision` + `cook_sha256` pinned;
cook is deterministic and rejects invalid topology (lead's baseline rule).

---

## 7. External prior art and license notes

Used as **ideas/definitions only**, no code or data imported (all probes are
clean-room numpy):

- Stable Neo-Hookean Flesh Simulation (Kim et al.) — hyperelastic energy used
  by the baseline: <https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf>
- Houdini Vellum muscles & tissue / Otis docs (proprietary product, docs are
  reference only — do not copy docs/assets/terms):
  <https://www.sidefx.com/docs/houdini/muscles/overviewvellum.html>,
  <https://www.sidefx.com/docs/houdini/muscles/overview.html>
- Chaos Flesh (Unreal, proprietary; reference only):
  <https://dev.epicgames.com/documentation/unreal-engine/chaos-flesh-quickstart>
- APIC (Jiang et al., MLS-MPM; public papers): APIC transfer idea used in P06.
- Houdini/Chaos/SideFX: proprietary — implementations here are original
  math, no code copied.
- The repo's anatomy research notes list BodyParts3D (CC BY 4.0) /
  Z-Anatomy (CC BY-SA 4.0) / Humanoit (MIT) / MHR (Apache) etc.; any asset
  reuse must keep those attributions. No external asset was used here.
- License of this document and probe script: MPL-2.0 (same as repo runtime
  docs policy); no new dependencies.

External pages were not fetched in this run; these URLs are from the baseline
docs' reference list and are cited as prior-art pointers, not as verified
claims.

---

## 8. Decision summary (what lead should do)

1. **Adopt now, in the shared pipeline:** M01 (`λ_a` active strain),
   M13 (fixed-order reductions + digest), M18 (harmonic weights + SDF
   thickness), M10 (tension-only fascia + slide limit) and M09 (slide chart).
   These need no new solver, fit the existing SoA, and each has a probe.
2. **Prototype next, in this order:** M03 streamfunction bulge (1 wave,
   cheapest high-reward), M04 crowd splats, M07 rods, M11 calibration,
   M16 twin (with residual), M20 contact event.
3. **Do not build yet:** M02/M12 spectral compression (P02 no-go),
   M05 XPBD compounds (P05 no-go), block preconditioners on isotropic
   assemblies (P10 null); re-open only with a measured real operator.
4. **Research only, no crate time until a gate fires:** M06, M08, M15, M17,
   M19, M21.
5. **Kill the claim** that localised anatomy is low-rank or that a linear
   stiffness law preserves volume. Both are contradicted by P01/P02.

What would change these recommendations: a real cooked 24-muscle skin
operator showing 99 % energy at rank ≤14 (restores M02/M12); a deformed
Neo-Hookean block-Jacobi iteration reduction ≥2× (restores M14); a damped
XPBD converging in ≤32 sweeps (restores M05 for crowd); held-out anatomy
data showing neural operator error ≤2 mm (opens M17).

---

## Files

- `docs/genny/moonshot/README.md` — this ledger + portfolio.
- `docs/genny/moonshot/probes.json` — machine-readable results (12 run, all
  with `status:"run"` plus `verdict`, `gate`, `limitations`; `UNRUN` is
  described here rather than encoded as fake probe rows).
- `scripts/genny/moonshot/probe_moonshot.py` — the deterministic probe runner
  (`--only P01,...`, `--out`).
- `docs/genny/agents/05-report.md` — structured report for the lead.
