# DEEPREACH Brief — Inverse Procedural Subdivision for Genny (`inverse-subd-genny`)

## 4-Quadrant Synthesis of Priors & Bottlenecks

### Quadrant 1 — Academic & Mathematical Priors (Primary Citations)
1. **Large Steps in Inverse Rendering of Geometry** — Baptiste Nicolet, Alec Jacobson, Wenzel Jakob (SIGGRAPH Asia 2021, *ACM Trans. Graph.* 40(6)).
   - *Mechanism:* Reparameterize vertex positions via `u = (I + λ L) x` (equivalently precondition gradients by `(I + λ L)^{-1}` where `L` is the graph/cotangent Laplacian). Suppresses high-frequency mesh tangling and enables 10x–100x larger stable optimization steps without self-intersections.
   - *Direct use here:* Core preconditioner in both `crates/genny-pelvis/src/inverse_fit.rs` (on the Catmull-Clark control cage) and `crates/genny-pelvis/src/body_inverse.rs` (on the ~18k MHR whole-body skin with 40x crotch stiffness).
2. **Catmull-Clark Subdivision Surfaces & Exact Linear Limit Operator** — Edwin Catmull & Jim Clark (1978, *Computer-Aided Design* 10(6)); DeRose, Kass, Truong (SIGGRAPH 1998, semi-sharp creases).
   - *Mechanism:* For fixed topology and crease weights, `k` rounds of Catmull-Clark subdivision define an exact sparse linear operator `X_sub = M_k P`. Differentiating any surface energy with respect to control-cage vertices `P` reduces to the exact transpose pull-back `G_cage = M_k^T G_sub`.
   - *Direct use here:* `SubdivisionOperator` in `inverse_fit.rs`, verified against `ControlCage::subdivide` to `< 1e-6`.
3. **Progressive Iterative Approximation for Least Squares (LSPIA)** — Hongwei Lin, Guiqing Li, etc. (*Computer-Aided Design* 2014).
   - *Mechanism:* Coarse-to-fine iterative displacement update `ΔP_i = μ Σ_{j ∈ N(i)} w_{ij} (t_j - x_j)` converges monotonically to the least-squares subdivision fit without factorizing dense normal matrices.
   - *Direct use here:* Competing Wild Bet 2 (`9x11 -> 17x21` multiresolution LSPIA).
4. **SIREN / Signed Heat Method** — Sitzmann et al. (Stanford, NeurIPS 2020) and Feng & Crane (CMU, *Signed Heat Method for Distance & Surface Reconstruction*, 2024).
   - *Relevance:* Considered as neural/implicit alternatives for arbitrary topology; rejected for the default runtime crate because explicit low-poly Catmull-Clark quad cages yield exact C2 continuity, zero neural inference dependency, Blender round-trip editability, and deterministic `< 1 ms` CPU evaluation with `#![forbid(unsafe_code)]`.

### Quadrant 2 — Forgotten & Lean Systems Principles
- **Matrix-free CG on SPD stencils** (`A = I + λ L`): On a 195–260 vertex control cage, Conjugate Gradient with Dirichlet rim pinning converges in `< 30` iterations (`< 0.1 ms` in `--release` on Apple Silicon) with zero external linear-algebra crate bloat (no `nalgebra`, `faer`, `lapack`, or `scipy`).
- **Pure-Rust Spatial Hashing:** Uniform grid hash over normalized pelvic bounds gives O(1) expected normal-gated nearest-neighbor queries for ~6,000 target points with zero external `kdtree` dependency.

### Quadrant 3 — Adjacent Codebase Assets (`xirtus/genny` & `xirtus/Foreplay`)
- `crates/genny-pelvis/src/subd.rs` (PR #12): Pure-Rust Catmull-Clark subdivision, semi-sharp creases, `RegionWeights`, `.obj` import/export.
- `crates/genny-pelvis/src/qa.rs` (PR #12): Pure-Rust 3D topology/anti-fin/self-intersection/symmetry/rim checker + 6-angle software clay renderer.
- `crates/foreplay-people/src/body_fit.rs` & `body_wrap.rs`: Existing tape-measure `PersonRecipe` fitting and 40x-stiffness crotch wrap conventions.

### Quadrant 4 — Inherent Bottleneck Map (Why Previous Lane 3 Failed)
1. **Single-valued `+Z` height-field parameterization** (`W1=0.6`, `D1=4.5`) cannot represent folded 3D labial/hood overhangs without producing `12.5:1` razor fins and `4.6:1` cliff bands visible at 3/4 and under grazing angles.
2. **Manual parameter tweaking** couples 20+ hand-tuned analytic constants across overlapping regions, causing local fixes on `front` to shred `three_quarter` and `under`.
3. **Whole-body fitting gap:** Tape-measure sliders (`BodyShape`) capture global girths well, but surface residuals (bust/glute/clavicle/silhouette contours) require a Laplacian-preconditioned point-to-plane pass that keeps the crotch 40x stiffer so genital geometry is never leaked from a body scan.
4. **Environment constraint:** System `python3` has no `numpy`/`scipy`/`torch`/`open3d`; Blender embeds `numpy` only for read-only `/tmp/` point-cloud extraction, while the entire solver runs in zero-bloat pure safe Rust.
