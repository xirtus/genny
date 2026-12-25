# Ecosystem Map: `pelvis-v5-perfection`

| In-House Asset / Crate | Location | How This Wave Integrates With It |
| --- | --- | --- |
| `foreplay-physiology` (`GPL-3.0-only`) | `crates/foreplay-physiology` | Drives `PelvisPhysiologyPlugin` closed-loop hemodynamics (`OrganCoupling`, `PelvicTissueDrive`, `0.0 L` blood loss). |
| `foreplay-motion` (`MPL-2.0`) | `crates/foreplay-motion` | Supplies `RigClass::BipedAnatomy` & `InstinctBus` strict cross-class isolation (zero genital geometry in `MPL-2.0`). |
| `foreplay-skin` (`MPL-2.0`) | `crates/foreplay-skin` | 17-region `SkinRegion` & `LivingBody` flush/sweat mapped idempotently via `GrownHuman::rest_skin_masks`. |
| `genny-pelvis` (`GPL-3.0-only`) | `crates/genny-pelvis` | Direct dependency of `genny-v5` for `PelvisPhysiologyPlugin` & `PelvicAnatomyBusConsumer` live wiring; legacy `PelvicBodyComposer` hardened & accelerated (`129ms -> <2ms`). |
| `genny-v5::spectral_skin` | `crates/genny-v5/src/spectral_skin.rs` | `BiophysicalChromophores` + `BurleyDiffusionProfile` wired into `qa-pelvis` & `genny_v5_pelvis_proof` for localized mucosal erythema & clearcoat wetness. |
| `genny-v5::tissue_physics` | `crates/genny-v5/src/tissue_physics.rs` | `SurfaceStrainSolver` reused by `pelvis_qa` & `qa-pelvis` CLI for exact 2D Cauchy-Green principal stretch measurement. |
| `genny-v5::fast_subd` | `crates/genny-v5/src/fast_subd.rs` | `FastSubdStencil::builtin()` + new `builtin_male()` cached CSR stencils eliminate `HashMap` Catmull-Clark across all 5 archetypes. |
