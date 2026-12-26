# Ecosystem Map — Pelvis Rigging ↔ Instinct + MatSynth

| In-House Component | Path | License | Role in This Run |
| --- | --- | --- | --- |
| `foreplay-motion::rig_instinct` | `crates/foreplay-motion/src/rig_instinct.rs` | MPL-2.0 (read-only) | `RigInstinct` (`FPINST02`), `InstinctBus`, `RigClass::{BipedCore, BipedFace, BipedAnatomy, Quadruped, Arachnid}`, `RigSchema`, `RigError` |
| `foreplay-motion::pack` | `crates/foreplay-motion/src/pack.rs` | MPL-2.0 (read-only) | `InstinctPack` (`FPACK02`) shareable multi-bus bundle + `PackMetadata` + `fnv1a_64` |
| `foreplay-physiology::plugin` | `crates/foreplay-physiology` | GPL-3.0-only | `Physiology`, `PhysiologySnapshot`, `PelvicTissueDrive`, `RegionalPlugin` |
| `genny-v5::anatomy_action` | `crates/genny-v5/src/anatomy_action.rs` | GPL-3.0-only | 14 typed `/rig/biped/anatomy` channels (`ANATOMY_BUS_CHANNELS`), `anatomy_rig_schema()`, `AnatomyActionController` |
| `genny-v5::pelvic_micro_rig` | `crates/genny-v5/src/pelvic_micro_rig.rs` | GPL-3.0-only | 10-joint-per-sex articulated `PelvicMicroRig` (31-joint GLB export) |
| `genny-v5::pelvic_live` | `crates/genny-v5/src/pelvic_live.rs` | GPL-3.0-only | `LivingPelvisRig` + `PelvicLiveDriver` (`< 2.5 µs` hot update, `0.601 mm` parity) |
| `genny-v5::wiggy_xpbd` | `crates/genny-v5/src/wiggy_xpbd.rs` | GPL-3.0-only | Zero-alloc XPBD soft-tissue solver (Bone Restore, Squeeze, Rest Overlap, Wave/Ripple) |
| `genny-v5::skin_synth` | `crates/genny-v5/src/skin_synth.rs` | GPL-3.0-only | Pure-Rust MatSynth procedural 2K PBR maps (`Body`, `PelvicMucosa`, `Face`, `Lips`, `Areola`) |
| `genny-v5::retarget` | `crates/genny-v5/src/retarget.rs` | GPL-3.0-only | `GennyInstinctRouter`, `CorePose` -> `HumanPose` checked retargeting |
