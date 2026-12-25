# MEGAWAVE PLAN — Pelvis AAA Hydrostatic Fullness, Look Perfection, Wiggy+GN_Tools XPBD & Instinct Control (`pelvis-aaa-2036`)

## 1. Reality Anchor & Reference Forensics (`/anatomy/`, Read-Only Cleanroom)
- **Baseline:** `xirtus/genny` `main` @ `70c19b8` (`88/88` tests pass, `qa-pelvis --fidelity --strict` `EXIT=0`, **but** fresh `Ashizukai` audit returned **`HOLD_P0`** with `5 P0 / 6 P1 / 1 P2` and `4 FALSE_CLAIM`s).
- **Decoded Reference Targets (zero proprietary files copied):**
  - `penis_simple_v2.2.blend`: Plump ovoid shaft (`Wx/Hz ∈ [1.03, 1.14]` along entire length), **`1.444× Wx / 1.532× Hz` flared base + `DATA_TRANSFER` host normal blend**, full convex ovoid scrotum (`Wx = 1.28 W_s, Dy = 1.20 W_s, Dz = 0.98 W_s`), smooth glans taper (`~5.2°` oblique corona), velvety shader (`Roughness 0.42–0.52`, `Coat = 0.0` dry, `SSS = 1.0`, `SSS Scale = 6mm/15mm`, `SSS Radius = (1.0, 0.20, 0.10)`).
  - `V_and_A_V1_hhlseWs.blend`: Curved almond/teardrop labia majora (`±11.8 → ±13.3 → ±10.3 mm`), nested layered labia minora, rounded elliptic introital lips, smooth concentric anal dimple (`32.3 mm` perineal span, **zero** parity spokes).
  - `Wiggy_0.2.1.blend` + `GN_Tools_2.8.23.zip`: XPBD with **Bone Restore** (`k = s^3 * 1600 / m`, implicit rest-relative damping), 3-color rotation-invariant bend, **open-ended `V_0/V` volume pressure**, area-ratio **Squeeze bulge**, **`Far-At-Rest` + 3-ray `Rest Overlap` self-collision**, coupled **Return Wave + 3-slot Ripple/Dent**, delta-only **Corrective Smooth**, **Max Distance + Bounce**, energy-free depenetration, NaN guard, and **idle bypass**.

## 2. Falsifiable Moonshot Bets (`M1..M5`)
1. **`M1` — Hydrostatic Blood-Pressure Fullness (`hydrostatic_tissue.rs`):** Twin corpora cavernosa + corpus spongiosum pressure pair `(P_cav, P_spo) ∈ [1.2..16.0] kPa` driving parallel-transport Bishop-frame incompressible cross-sections (`A/A_rest ∈ [0.96, 1.05]`, `Wx/Hz ∈ [1.03, 1.18]`, `ΔV/V_0 <= 1.5%`, pressure-stiffened `EI(P)` & dorsal-vein relief) — shaft NEVER looks deflated, pinched, or empty of blood at rest, hang, bend (`0°..90°`), or stretch.
2. **`M2` — 4-Region Look Perfection (`pelvic_sculpt.rs`, `pelvic_shading.rs`, `genny_v5.rs`):** Base flare `>= 1.22× mid_shaft` + collar normal blend (`<= 6°`), strictly convex scrotal fundus (`kappa_bottom > 0`) & neck-to-sac width `>= 0.72`, ACES filmic tone map + barycentric zone blend (kills `dom_vi`!) + dry velvety glans (`glans_clipped_white_px < 0.2%`), curved teardrop female majora + rounded bevelled introital lips + smooth concentric anal dimple (zero `ii%2` spokes & phase-warped soft micro-pleats).
3. **`M3` — Cleanroom `Wiggy` + `GN_Tools` XPBD (`wiggy_xpbd.rs`):** `#![forbid(unsafe_code)]`, `0` heap allocs across 10k hot steps, idle bypass `<= 0.015 ms` p99, active pelvic ROI `<= 0.25 ms` p99, frame-0 rest-overlap spike `<= 0.1 mm`, squeeze volume error `<= 3%`, monotonic Bone Restore (`s=0..1`), reciprocal two-body contact, NaN self-recovery.
4. **`M4` — Instinct `/rig/biped/anatomy` Procedural Action Controller (`anatomy_action.rs`, `pelvic_live.rs`, `pelvic_micro_rig.rs`):** Strict `RigClass::BipedAnatomy` checked policy/controller composing breathing + heartbeat turgor pulse (`±0.12..0.35 kPa`), phasic/tonic Kegel bulbospongiosus/levator pulse, inertial gait/thrust/recoil sway via Bone Restore + XPBD, thermal dartos/cremaster reflex, thigh squeeze/abduction coupling, and hydrostatic pressure ramp — with zero blood loss (`blood_lost_l == 0.0`) and `RigError::ClassMismatch` enforcement.
5. **`M5` — Zero-Blind-Spot Truth & Fidelity CLI (`pelvis_qa.rs`, `bin/genny_v5.rs`, `glb_export.rs`):** Wire `LivingPelvisRig` (micro-rig + hydrostatic + Wiggy XPBD + collision) live into `qa-pelvis`, cache `CavityAoGraph` & `SurfaceStrainSolver`, enforce visual-defect + stretch + Male parity `<= 1.9 mm` gates, expose `--pelvic-micro-rig` (31-joint GLB truth), and render 6 proof sheets (including new `qa_pelvis_aaa_controls_sheet.png`).

## 3. Premortem & Tripwires
1. **Merge-conflict thrash on `pelvic_sculpt.rs` / `pelvic_live.rs`:** Prevented by strict 0-overlap ownership across `W1-A || W1-B || W1-C || W1-D` and staging cross-module wiring cleanly into `W2-INT`.
2. **Numeric gates pass while visuals still fail:** Prevented by baking quantitative checks for every user-annotated visual defect directly into `PelvicFidelityReport` AND visually inspecting every regenerated PNG via `read_file` in both Wave 1 and Wave 2.
3. **Subd/topology regression (`bnd != 0` or `inv > 0`):** Prevented by keeping `FastSubdStencil` topology invariants untouched and running `cargo test --release -p genny-v5 -p genny-pelvis` + `qa-pelvis --fidelity --strict` at every gate.

## 4. Strictly Disjoint Parallel Slice DAG
- **Spine `S0`:** `anatomy_contracts.rs` (NEW), `lib.rs` exports, `docs/{audits,megawaves}`.
- **Wave 1 (Parallel, 0 overlap):**
  - `W1-A`: `crates/genny-v5/src/hydrostatic_tissue.rs` (NEW), `crates/genny-v5/src/pelvic_sculpt.rs`, `crates/genny-v5/tests/hydrostatic_sculpt_w1.rs` (NEW)
  - `W1-B`: `crates/genny-v5/src/wiggy_xpbd.rs` (NEW), `crates/genny-v5/tests/wiggy_xpbd_w1.rs` (NEW)
  - `W1-C`: `crates/genny-v5/src/pelvic_shading.rs`, `crates/genny-v5/tests/pelvic_shading_w1.rs`
  - `W1-D`: `crates/genny-v5/src/anatomy_action.rs` (NEW), `crates/genny-v5/src/pelvic_live.rs`, `crates/genny-v5/src/pelvic_micro_rig.rs`, `crates/genny-v5/tests/anatomy_action_w1.rs` (NEW)
- **Wave 2 (`W2-INT` → Fresh `GAP_AUDITOR` #2 → Cynic/Moonshot/AMOK Polish → Final Kintsugi):** `pelvis_qa.rs`, `bin/genny_v5.rs`, `glb_export.rs`, `examples/genny_v5_pelvis_proof.rs`, `cage.rs` (strain/chart polish), plus standalone `docs/amok/pelvis-aaa-2036/review.html`.
