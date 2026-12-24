# Ecosystem Map — `genny-v5-facial-instinct`

| In-House Asset | Path | License | How This Wave Reuses It |
| --- | --- | --- | --- |
| `foreplay-motion` `FPACK02` / `RigClass` | `crates/foreplay-motion/src/{rig_instinct,pack}.rs` | `MPL-2.0` | Adds `RigClass::BipedFace` (`/rig/biped/face`), `SECTION_FACE = 5`, `FPFACE01` neural controller |
| `foreplay-people::FaceMuscles` | `crates/foreplay-people/src/face.rs` | `MPL-2.0` | Exact 65 asymmetric `[L, R]` + scalar FACS channel parity & expression recipes |
| `foreplay-skin::Vitals` | `crates/foreplay-skin/src/vitals.rs` | `MPL-2.0` | Live exertion HR, breath phase, sweat, flush → `FaceContext` & `SkinSurfaceMask` |
| `foreplay-physiology::PelvicTissueDrive` | `crates/foreplay-physiology/src/plugin.rs` | `GPL-3.0-only` | Coupled alongside `Vitals` inside `LivingHuman` (isolated from `/rig/biped/face`) |
| `genny-v5` `BaseCage` / `measure_*` / `skin_synth` | `crates/genny-v5/src/{cage,skin_synth,presets}.rs` | `GPL-3.0-only` | `OnceLock` base cage, unbiased landmark detection, MatSynth PBR skin rendering |
