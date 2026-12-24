# REA Oracle Spec — `inverse-subd-genny`

## Hard Invariants (Zero-Gap Contract)
1. **Zero reference asset leakage:** Zero vertices, faces, textures, UV maps, or rendered pixels from `vicki.blend`, `mandy V1.2.blend`, or `Nicole1.0.blend` may exist anywhere in git. Only clean-room algorithms, clean-room cage topologies, compact derived PCA summary scalars (`pca_summary.json`: `vertex_count`, `face_count`, `mode_count`, `mode_stds`, `presets`), and our own renders/metrics (saved outside git in `/tmp/moonshot-inverse-subd/renders/`) may be produced.
2. **Default zero-geometry safety:** `EmptySurfaceProvider` remains the default provider in `genny-pelvis` (`GPL-3.0-only`, `#![forbid(unsafe_code)]`). No `MPL-2.0` `foreplay-*` crate is modified.
3. **Exact subdivision operator parity:** `SubdivisionOperator::apply(&cage.vertices)` must match `cage.subdivide(levels).positions` to `< 1e-6` Euclidean max error across all vertices (including boundary, interior, extraordinary, and semi-sharp crease rules).
4. **Pelvic inverse-fit parity & QA:**
   - Bidirectional Chamfer RMSE & p95 in millimetres (scaled by `0.065 * H`).
   - Normal angle error p50 / p95 in degrees.
   - `evaluate_full_qa` passes (`VERDICT: PASS`): `0` unreferenced verts, `0` non-manifold edges, `0` bad winding, `0` degenerate tris, `0` self-intersections, `aspect_ratio_p99 <= 4.5`, `aspect_ratio_max <= 9.0`, `dihedral_p95_deg <= 30.0`, `dihedral_max_deg <= 75.0`, `rim_max_offset_mm <= 0.5`, `max_row_dy <= 22.0` and `max_col_dx <= 22.0` on all 4 3D grazing views (`front`, `three_quarter`, `under`, `low_front`).
   - Synthetic non-vacuity test: recover a known 3D folded-overhang target cage to `< 0.8 mm` RMSE and pass full QA.
5. **PCA Morphable Provider (`PelvisMorphableProvider`):**
   - Implements `PelvicSurfaceProvider` with presets `Mean`, `VickyCalibrated`, `MandyCalibrated`, `NicoleCalibrated`.
   - Composes cleanly with `SubdCageSurfaceProvider` -> `PelvicParameters` -> `PelvicTissueDrive` -> optional `/rig/biped/anatomy` bus.
   - Every preset passes `evaluate_full_qa` (`VERDICT: PASS`).
6. **Whole-Body Inverse Fit (`body_inverse.rs`, `#[cfg(feature = "people")]`):**
   - Stage 1 matches `PersonRecipe` (`height_m`, `mass_kg`, `body_fat`, `BodyShape`) against oriented body point cloud.
   - Stage 2 applies `(I + lambda L)^-1` Laplacian-preconditioned point-to-plane residual displacement with **40x crotch stiffness** so pelvic geometry is never copied from the body scan.
   - Strictly reduces bidirectional Chamfer RMSE/p95 vs Stage 1 alone; crotch mean/max residual displacement stays drastically smaller than torso/limb displacement.
   - Runtime budget: `< 30 s` per subject in `--release`.
7. **CLI Parity (`examples/inverse_fit_tool.rs`):**
   - `bench-bets`
   - `fit-pelvis`
   - `export-pca`
   - `fit-body`
8. **Build & Feature Parity (`--release`):**
   - `cargo test --release -p genny-pelvis` (default features)
   - `cargo test --release -p genny-pelvis --no-default-features`
   - `cargo check --release -p genny-tissue --all-targets`
