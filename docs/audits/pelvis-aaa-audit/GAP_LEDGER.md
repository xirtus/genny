# GAP_LEDGER — Pelvis AAA Fullness, Look, Wiggy/GN_Tools & Instinct Audit

- **Repo:** `xirtus/genny` (`HEAD @ 70c19b8`, macOS `aarch64`)
- **Auditor:** Fresh zero-shared-history `Ashizukai` (`e12f1495`) + `Hidarizukai` pure-Python SDNA forensics (`cac4af9c`)
- **Verdict:** `HOLD_P0` (`4 VERIFIED | 4 PARTIAL | 1 UNVERIFIED | 4 FALSE_CLAIM`, `5 P0 / 6 P1 / 1 P2`)

## EV-Scored Open Gaps (`EV = (Impact × Unlock × Prob) / Cost`)

| ID | Class | Sev | Root Cause (`file:line`) | EV | Route | Status |
|---|---|---|---|---:|---|---|
| **G5** | `REALITY` | `P0` | `review.html` `FALSE_CLAIM`s (`include_pelvic_micro_rig: false` default `glb_export.rs:138`, Male parity `4.82 mm` vs `1.0–1.9 mm`, `cmd_qa_pelvis` never runs `PelvicMicroRig` or soft-tissue collision, stretch `[0.39..2.99]` ungated, zero visual-defect QA metrics) | **62.5** | `kintsugi` | OPEN -> `W2-INT` |
| **G2** | `REALITY` | `P0` | Male "vacuumed base" & "empty of blood" deflation: zero proximal crural flare (`pelvic_sculpt.rs:1031-1044`), pinched `collar_rx` clamp (`:1110`) + 1-row `c=2..=4` web (`:1338`), Rest `-84°` kink (`:983-1003`), uncoupled linear non-volume-conserving stretch (`pelvic_micro_rig.rs:1561-1562`) | **50.0** | `kintsugi`+`moonshot` | OPEN -> `W1-A` |
| **G3** | `REALITY` | `P0` | Male glans plastic pink helmet & white dots: `alpha2=0.032..0.057` (`pelvic_shading.rs:680,1266`) → `3.91–6.48` radiance + ZERO tone mapping (`genny_v5.rs:1254`), `+31.4%` single-ring corona jump (`0.86→1.13`), hard `axial_w` (`:2242`), binary `mw > 0.12` (`cage.rs:1671`), hard per-triangle `dom_vi` (`genny_v5.rs:1197`) | **50.0** | `kintsugi` | OPEN -> `W1-A`/`W1-C`/`W2-INT` |
| **G1** | `REALITY` | `P0` | Male inverted scrotum bottom & pinched lateral stalk neck: `post_clearance=0.54` posterior crush (`pelvic_sculpt.rs:1387`), 1-quad bridge jump `zc=9.8→33.8mm` (`:1338,1357`), upward `raphe_up + 0.45*raphe_indent` dimpling fundus (`:1396,1460`) | **40.0** | `kintsugi` | OPEN -> `W1-A` |
| **G4** | `REALITY` | `P0` | Female inferior defects: constant-X `c=1,5` parallel majora rails (`pelvic_sculpt.rs:1603`), unrounded rectangular `vest_loop` + `dom_vi` slit stair-stepping (`genny_v5.rs:1197`), diagonal hood/mons pinch (`:1655,1679,2131`), geometric spoke anus (`ii%2` sawtooth `:1850` + pure `cos(12θ)` `pelvic_shading.rs:1101`) | **40.0** | `kintsugi` | OPEN -> `W1-A`/`W1-C`/`W2-INT` |
| **G10** | `PERF_FLOOR` | `P1` | `qa-pelvis` rebuilds `CavityAoGraph` CSR ~12× per sex (`genny_v5.rs:860`) and `SurfaceStrainSolver` per pose (`pelvis_qa.rs:212`) | **30.0** | `kintsugi` | OPEN -> `W2-INT` |
| **G12** | `REALITY` | `P1` | `cage.rs:1881-1920` clearance shear creates `[0.39..2.87]` scrotal neck hotspot while erect shaft stays rigid gray in `qa-pelvis` | **24.0** | `kintsugi` | OPEN -> `W2-INT` |
| **G7** | `PARITY` | `P1` | Missing `Wiggy_0.2.1.blend` XPBD softbody, open-ended `V_0/V` volume pressure, Squeeze bulge, `Far-At-Rest` + 3-ray `Rest Overlap` self-collision, Return Wave / Ripple, Corrective Smooth | **18.8** | `moonshot` | OPEN -> `W1-B` |
| **G6** | `PARITY` | `P1` | Missing `/rig/biped/anatomy` procedural Instinct action controller & deterministic `FPINST02` anatomy policy (currently heuristic substring matcher in `pelvic_live.rs:109-217`) | **15.0** | `cynic`→`moonshot` | OPEN -> `W1-D` |
| **G8** | `PARITY` | `P1` | Missing `GN_Tools_2.8.23.zip` Bone Restore (`k = s^3 * 1600 / m`, rest-relative damping), 3-color rotation-invariant bend, Wave Soft Bodies dent/ripple, reciprocal soft-body contact, idle bypass | **15.0** | `moonshot` | OPEN -> `W1-B` |
| **G9** | `PARITY` | `P1` | Missing `V_and_A` & `penis_simple` control-vs-deform action parity (articulated canal/pucker/retract/turgor channels) | **12.0** | `amok` | OPEN -> `W1-D` |
| **G11** | `MAX_POTENTIAL` | `P2` | Live `fp-engine` `wgpu` GPU fragment shader hook (out-of-repo; CPU closed-loop + 31-joint GLB shipped first) | **10.0** | `moonshot` | TRACKED (`NEXT_WAVE`) |
