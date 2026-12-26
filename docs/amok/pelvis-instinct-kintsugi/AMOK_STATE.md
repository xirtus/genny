# AMOK State — `pelvis-instinct-kintsugi`

- **Status:** **`SHIP` (COMPLETE — 0 open P0, 0 open P1)**
- **Branch:** `antigravity/amok-pelvis-instinct` (off `main` @ `e51a97e`)
- **Visual Review:** `/tmp/anatomy-physiology-captures/pelvis_instinct_amok/review.html`
- **Preserved Proof Assets:** `/tmp/anatomy-physiology-captures/pelvis_instinct_amok/assets/` (7 high-res PNGs + `qa_pelvis_report.json` + `pelvis_instinct.fipack`)

## Completed Phases & Slices

| Phase | Slice / Agent | Commit | Key Outcome |
| --- | --- | --- | --- |
| Phase 0 | `S0` Serial Spine | `e699a65` | Froze `PELVIS_INSTINCT_INPUT_DIM=24`, `PELVIS_INSTINCT_OUTPUT_DIM=14`, `PelvisInstinctFeatures`, `PelvisInstinctMetrics` in `anatomy_contracts.rs`. |
| Wave 1 | `S1` Visual & MatSynth Kintsugi | `ff13af2` | Fixed 27–39% penoscrotal X-pinch (`r=4..5`); killed grazing `n=-n` flip & `k_diffuse` jump (**177×** smoother: `0.20882 → 0.00118`); built triplanar `MatsynthPelvicAtlas`. |
| Wave 1 | `S2` Pelvis Instinct & `FPACK02` | `cf78186` | Built trainable pure-Rust `RigInstinct` (`FPINST02`) MLP on `/rig/biped/anatomy`, `FPACK02` export/import, extra-bone auto-partitioner (`classify_extra_rig_bones`). |
| Wave 1 | `S3` Live Bridge & Router | `5dd94b7` | Built `PelvisInstinctBridge` (`CorePose` + `foreplay-physiology` → `/rig/biped/anatomy` → `LivingPelvisRig`) with strict `BusMuted`/`ClassMismatch` rails. |
| Wave 1b | Integration & 7th Proof Sheet | `0f6c8d4` | Wired `shade_pelvic_barycentric_matsynth`, `train-pelvis-instinct` CLI, and `qa_pelvis_instinct_sheet.png`. |
| Audit 1 | Fresh `Ashizukai` `GAP_AUDITOR` | — | Caught 2 P0 (`G1`, `G2`) + 5 P1 (`G3`–`G7`). |
| Wave 2 | `W2-A` Batch Folder Trainer & Determinism | `0e92dfb` | Closed `G2` (debug gate), `G5` (bit-exact `FPACK02` `fnv1a_64`), `G3` (`load_animation_clips_from_path` `.bvh`/`.json`, `5.16×` holdout gain, real sibling MLPs, zero dummy buses). |
| Wave 2 | `W2-B` Whole-Body Bridge & Signed Decode | `47eb132` | Closed `G1` (full-body `human.pose_into` in `step_checked`), `G4` (signed 14-ch decode `2.38e-7` parity, 9×-fast last layer, single `apply_to_human`, Male sex-aware targets, `union_roi=1,841`). |
| Wave 2 | `W2-C` Perf Floor (`WiggyXPBD` + `MatSynth`) | `5f8e3b1` | Closed `G7`: Male `WiggyXPBD` `460.6 → 155.7 µs` standalone (`206.1 µs` QA w/ collider), `MatsynthPelvicAtlas` `52.85 → 15.89 ns/sample` (**3.33× faster**). |
| Wave 2b | CLI `--clips`, Strict QA & Kintsugi Polish | `8c047f0` | Wired `--clips` CLI, strict QA gating on all 8 Instinct tiles, fixed Male `hood_retraction` bleed & XPBD equilibrium priming (`inv=0, ix=0` on 8/8 tiles). |
| Audit 2 | Fresh `Ashizukai` `GAP_AUDITOR` + `G10` Close | Final | Verified `G1`–`G7` CLOSED, caught & closed `G10` (5/5 parallel `retarget_s2` passes at `21.25–22.38 µs` p50). **`VERDICT: SHIP`**. |
