# Moonshot Blueprint — `genny-v5-engine-ready`

- **Baseline (`ad77ec8` + Kintsugi Gold Cuts):** `genny-v5` (`GPL-3.0-only`, `#![forbid(unsafe_code)]`) builds a `46,082`-vert watertight CC0 human in pure Rust with 65-ch `FacialMuscleRig`, seated procedural eyeballs, `FastSubdStencil` CSR level-1 Catmull-Clark, MatSynth PBR skin, `LivingHuman` vitals, and isolated `/rig/biped/face` `FPFACE01` (`16.7 KB`, `0.686 µs/call` reloaded).
- **Incumbent Obligations We Refuse to Copy (`MOAT`):**
  - MetaHuman / Daz lock characters inside 1+ GB proprietary bundles, cloud generators, and DCC runtimes with zero native organ/skin physiology.
  - Our clean-room `300 KB` CC0 single-watertight-mesh pipeline runs natively in Rust with zero external DCC calls and strict `MPL-2.0` / `GPL-3.0-only` license separation.

## Ranked Wild Bets (`M4`–`M7`)

| ID | Wild Bet | Target Bottleneck / Ceiling | Asymmetric Mechanism | Falsification Micro-Bench | Kill Criterion |
| --- | --- | --- | --- | --- | --- |
| **`M4`** | **Zero-Dep Rigged PBR `.glb` Exporter** | Manual `.obj` + PNG handoff into Blender/`fp-engine`; zero embedded skeleton/morphs | Pure-Rust glTF 2.0 binary writer (`JSON` + 4-byte-aligned `BIN` chunk): `21`-bone `HumanSkeleton` + `JOINTS_0`/`WEIGHTS_0` + `EyePair` mesh + embedded MatSynth PNGs + 8 FACS morph targets (`neutral`/`smile`/`big_smile`/`wink`/`angry`/`sad`/`surprised`/`jaw_open`) | `--release` round-trip glTF parser test + Blender/viewer import check (`<30 ms` export, `wt=(0,0)`) | Export `>150 ms`, non-zero skin-weight sum error `>1e-4`, or any new external crate |
| **`M5`** | **Procedural Dental Arches + `xirtus/hair` Groom Attach** | Bald crowns, missing brows/lashes, and flat open-mouth peach slab in `big_smile`/`surprised`/`panting` | Procedural watertight upper/lower teeth arches + articulated tongue driven by `jaw_hinge`/`TONGUE_*` + direct `xirtus/hair` triangle-attached scalp/brow/lash guide curves (`24k` strands CPU/GPU baked to cards) | Multi-angle visual proof sheet (`neutral`, `big_smile`, `surprised`, `profile`) across all 5 archetypes | Open-mouth cavity still shows blank skin slab or hair detaches `>0.5 mm` during `jaw_open`/Walk |
| **`M6`** | **Canonical `fp-engine` `Super Persona` + `InstinctBus` Sync** | `origin/master` of `fp-engine` has **zero** `BipedFace`, `FPFACE01`, or `genny-v5` wiring (verified by `git grep`) | Thin `HumanBone → Instinct` 21-bone retarget table + `GPL-3.0-only` `foreplay-editor/src/super_persona_v5.rs` plugging `genny-v5` + `FPFACE01` into existing `super_persona_{physiology,instinct,pelvis}.rs` slots (`RigError::ClassMismatch` enforced) | `cargo test --release -p foreplay-editor --lib super_persona_` + live viewport Walk/Run/Smile check | Any `MPL-2.0` crate pulling `genny-v5`, or cross-class bus leak between `BipedCore`/`BipedFace`/`BipedAnatomy` |
| **`M7`** | **Zero-Copy `wgpu` Compute Skinning + Triplanar MatSynth PBR** | CPU z-buffer software rasterizer in examples; no real-time 120 Hz hero shader | Single `wgpu` compute LBS + sparse 65-ch facial delta pass reading `FastSubdStencil` buffers + triplanar MatSynth PBR + dynamic `wrinkle_strain` normal blend + `LivingHuman` sweat/flush uniform buffer (zero CPU readbacks) | M5 Metal GPU frame-time capture at `1080p` (`1` and `10` hero characters) | `>0.5 ms` GPU time per hero character at `1080p` or any GPU→CPU readback inside frame loop |

## Wave Ordering & Stop-Loss
1. **`M4` + `M6` (high leverage, pure Rust, zero GPU risk):** Ship first — unlocks instant engine/Blender interoperability and kills the `genny ↔ fp-engine` split.
2. **`M5` (visual ceiling killer):** Immediately after `M4` — turns expression proof sheets from bald/toothless prototypes into film-grade living humans.
3. **`M7` (GPU physics floor):** After `M4`–`M6` freeze vertex/uniform layouts.
4. **Stop-loss:** If any bet exceeds its kill criterion in `--release` falsification, log exact numbers in `GRAVEYARD.md` and lock the simplest working fallback.
