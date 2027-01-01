# Genny

**Photoreal procedural people built from the inside out, in Rust.**
222 bones, 86 muscles, fascia, organs, GPU soft-tissue physics, spectral Beer-Lambert skin,
grown eyes, barycentric strand hair, and 164+ real-proportion faces — with no scanned photo
textures and no image generator.

![Genny V5 — 82 regular people with real measured proportions](docs/people/genny-set.jpg)

*The default **`genny`** set: 41 women and 41 men (ages 21–72), fitted in millimetres against real
3D human proportions (`IDEAL_WOMAN` / `IDEAL_MAN`) and rendered in pure Rust with subsurface skin,
grown irises, brows, lashes, and strand hair.*

## Face casts: V5 first, then Characters, then Caveman pack

Genny and Foreplay's Persona Studio load the newest measured face cast first and by default. Only
three cast tiers appear in pickers (`CAST_SETS`) — no primitive or intermediate wave sets sit
ahead of them (`LEGACY_CAST_SETS` stay hidden solely so older saved scenes continue to resolve):

1. **`genny` (V5 regulars, 82 faces — loaded first & default everywhere):** opens automatically
   in Persona Studio (default `"Selene"`), with close-up pore optics, procedural makeup, and
   muscle-driven aging across an entire lifetime.
2. **`characters` (82 distinct faces — preset tier 2):** ages 19–88, lean to very heavy,
   memorable non-generic features ready to pick or blend part-by-part.
3. **`cavepeople` (Caveman pack — preset tier 3):** the classic bright-haired expressive sets
   preserved as presets underneath, alongside full FACS muscle, lip, cheek, and tongue controls.

### V5 close-ups: skin optics, makeup & lifetime aging

![Close-up skin pores, eyes, and 20 procedural makeup styles](docs/people/makeup.jpg)

![Procedural aging across a lifetime — Selene 26 to 91 and Viggo 28 to 94](docs/people/aging.jpg)

*See [photographs.md](docs/people/photographs.md), [makeup.md](docs/people/makeup.md), and
[aging.md](docs/people/aging.md) for the path-traced studio camera, 19 millimetre measurements,
20 procedural makeup styles, and muscle-driven aging.*

### Character faces (`characters`, 82 people)

![All 82 character faces](docs/people/genny-characters.jpg)

*Blend any number of whole faces or swap individual parts (nose, jaw, ears, brows) with `mix_cast`
and `resize` across 19 measured proportions — keeping every face grounded in real scan space.*

### Caveman pack (classic expressive & stylized presets)

![Caveman pack — classic bright-haired expressive faces and FACS muscle smiles](docs/people/face-muscles-smiles.jpg)

![Facial muscle, lip, cheek, and tongue articulation](docs/people/face-lips.jpg)

![Classic caveman pack compared with natural proportions](docs/people/natural-set.jpg)

## Living skin, macro detail & live studio

![Living skin up close — sweat drops, veins after a run, goosebumps at 3 °C, and skin folds](docs/people/living-skin-closeups.jpg)

![Macro teeth, gums, skin pores, and facial stubble](docs/people/persona-tool-teeth.jpg)

![Interactive face sculpting and expression controls](docs/people/face-studio.jpg)

## Real bodies & inner anatomy

### 33 ANSUR-II measured body builds (`BODY_TYPES`)

![Female body builds](docs/people/bodies-builds-women.jpg)

![Male body builds](docs/people/bodies-builds-men.jpg)

*Every person defaults to `Outfit::base_body()` (plain skin, real toes, `sculpt: 1.0`,
`measured: 1.0`, `sculpted_head: 1.0`, `head_size: 1.0`) — no painted primitive mannequins.
19 tape-measured `BodyArea` sliders move one area at a time while leaving the other 18 within
0.1 cm.*

### Built from the inside out

![Inner anatomy — superficial muscles, deep musculature, organs and vessels, and 222-bone skeleton](docs/people/inner-body.jpg)

### Full-body studio & draped clothing

![Persona studio — live character with draped clothing](docs/people/persona-tool-outfits.jpg)

## Start here (`genny-v5` is the workspace default)

`genny-v5` is configured as `default-members` in [`Cargo.toml`](Cargo.toml), so plain `cargo run`
targets the modern all-quad watertight V5 generator automatically.

```sh
# Build one of the 5 neutral V5 archetypes (OBJ + MapSynth PBR skin manifest):
cargo run --release -- build \
  --archetype slim_athletic_female --expression smile --out /tmp/genny-v5-out

# Export a rigged, morph-targeted, PBR-textured glTF 2.0 (.glb) with strand hair:
cargo run --release -- export-glb \
  --archetype slim_athletic_female --hair long_waves --hair-color chestnut \
  --out /tmp/genny-v5-out/slim.glb

# Strict multi-angle & extreme-pose QA gate:
cargo run --release -- qa-pelvis \
  --out /tmp/genny-v5-qa --fidelity --strict

# Interactive Three.js full-physiology showcase (or export static bundle with --export-dir):
cargo run --release -- showcase --port 8765

# Benchmarks:
cargo run --release -- bench
```

Lower-level `MPL-2.0` crowd/MHR runtime (`foreplay-people`, defaulting to plain base-body skin
and real toes; use `LooseGarment::outfit(&person)` for draped cloth, or opt into street-distance
painted colours with `Person::new_painted` / `Person::painted_crowd`):

```rust
use foreplay_people::{Expression, Motion, Person, PersonRecipe};

let crowd = Person::crowd(12, 7)?;                         // 12 plain base-body adults
let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0))?;
hero.set_face(&Expression::Smile.muscles());               // or any mix of named face muscles
let skin = hero.animate(Motion::Walk, t)?;                 // Idle / Walk / Run / any PoseSpec
let mesh = hero.mesh(&skin);                               // positions, normals, uvs, indices
```

Additional tests and GPU tissue suite:

```sh
cargo test --release --workspace
cargo test --release -p foreplay-physiology --all-features
cargo test --release -p genny-pelvis

# GPU soft-tissue solver (Vulkan; lavapipe works):
python3 -I scripts/genny/mhr_to_grig.py rig.npz lod1.npz body.grig
cargo run --release -p genny-tissue --example genny_pose_suite -- --out suite --body body.grig
```

## What is in here

| Crate | What it does |
| --- | --- |
| [`genny-v5`](crates/genny-v5) | **Workspace default.** **`GPL-3.0-only`**, `#![forbid(unsafe_code)]`. 100% procedural all-quad watertight human generator built on Blender Studio's CC0 Public Domain base cage (`data/genny_v5_base.fpv5`, 10,582 verts, 0 boundary/non-manifold edges) with 5 neutral morph archetypes (`slim_athletic_female`, `curvy_female`, `hourglass_female`, `muscular_male`, `lean_male`), Catmull-Clark subdivision + `FastSubdStencil`, `spectral_skin.rs` (8-band Beer-Lambert chromophores + Burley diffusion + cornea Fresnel), `hair_groom.rs` (barycentric scalp/brow/lash strands), `hydrostatic_tissue.rs` (pressurized incompressible profiles + dorsal vein relief), `oral.rs`, `face_muscles.rs`, `wiggy_xpbd.rs`, `glb_export.rs` (zero-dep rigged glTF 2.0 `.glb` + PBR textures + morph targets), `pelvis_qa.rs` strict extreme-pose QA, and the `genny_v5` factory CLI (`build`, `export-glb`, `train-face-pack`, `train-pelvis-instinct`, `speak`, `qa-pelvis`, `showcase`, `bench`). |
| [`foreplay-people`](crates/foreplay-people) | **`MPL-2.0` lower-level crowd/MHR runtime.** `Person::random(seed)`, `Person::crowd(n, seed)`, `Person::new(&recipe)` (sex, height, mass, body fat, muscle, skin tone). Bodies and face shapes from Meta's MHR scan space (Apache-2.0, shipped cooked in the crate); every head starts from Blender Studio's CC0 artist-sculpted realistic female/male heads wrapped onto that mesh, rigged onto Genny's skeleton. Defaults to `Outfit::base_body()` (plain skin, real toes, zero painted clothes or hair cap); `LooseGarment::outfit(&person)` cuts draped garments, and `Person::new_painted` / `Person::painted_crowd` opt back into painted street-distance crowd colours. Face controls named after the facial muscles (FACS) plus 11 ready expressions, and [scanned faces and expressions](docs/people/gnm.md) from Google's GNM (Apache-2.0). Ships BodyParts3D inner anatomy (CC-BY-4.0, see `data/LICENSE-BODYPARTS3D.txt`). |
| [`foreplay-anatomy`](crates/foreplay-anatomy) | The anatomy generator. A 64-byte `AnatomyDna` becomes an `AnatomyAsset`: 222 bones, 86 muscle lofts with fibre directions, 17 fascia/tissue groups, a tetrahedral tissue cage and a skin bound to it. Forward kinematics and protocol poses (`pose`), and the bridge that maps a scanned body onto the skeleton (`rigged`). No external assets. |
| [`foreplay-motion`](crates/foreplay-motion) | Movement learned from example clips: it picks the moment that best fits where the person wants to go, and plants the feet. Ships with our own walking and running motion, reads BVH clips, and supports shareable `.fipack` (`FPACK02`) packs with `FPINST02` OSC/MIDI rig-class isolation (`RigClass`, `RigSchema`, `RigInstinct`, `InstinctBus`, `RigError::ClassMismatch`). |
| [`foreplay-drape`](crates/foreplay-drape) | `MPL-2.0`. Pattern-cut, sewn, and draped clothing solver over a moving body (dependency of `foreplay-people`). |
| [`foreplay-skin`](crates/foreplay-skin) | `MPL-2.0`, zero external dependencies. Living skin for any character mesh: sliding and bunching wrinkles plus a body-state model (`Vitals`, `SkinRegion`, `Surroundings`) driving flush, sweat, veins, goosebumps, and shivering. Enables `LivingBody` when paired with `foreplay-physiology`. |
| [`foreplay-physiology`](crates/foreplay-physiology) | **`GPL-3.0-only`.** Whole-body physiology model (`docs/people/physiology.md`): closed-loop circulation, blood gases and acid-base, breathing under chemical control, posture, blood loss, altitude, and muscle fatigue/recovery (`FlexingBody`, `LivingBody`). Includes the mesh-free `RegionalPlugin` / `PelvicTissueDrive` hook (`src/plugin.rs`) for external anatomy plugins (including `genny-pelvis`). |
| [`genny-pelvis`](crates/genny-pelvis) | **`GPL-3.0-only`.** External regional pelvic plugin implementing `foreplay_physiology::plugin::RegionalPlugin` (`PelvisPhysiologyPlugin`), exact `foreplay-anatomy` pelvic bone/landmark anchor resolution (`PelvicAnchorFrame`), optional `FPINST02`/`FPACK02` `/rig/biped/anatomy` motion bus consumer (`PelvicAnatomyBusConsumer`, strictly isolated from `BipedCore` and non-anatomy rigs via `RigError::ClassMismatch`), pure-data `PelvicParameters` + `PelvicSurfaceProvider` trait (defaulting to zero-geometry `EmptySurfaceProvider`), and pure-math skin/tissue adapters. Ships zero genital geometry by default. |
| [`genny-tissue`](crates/genny-tissue) | The GPU soft-tissue solver (wgpu + WGSL): Vertex Block Descent with stable Neo-Hookean tissue and Hill-type active muscle fibres, skinned anchors, crowd LOD. `GennyCharacter` is the one-call entry point: `new → settle → step(pose, activation, dt) → read_skin / correction_for`, so bodies bulge, jiggle and slide under the skin. |

The `foreplay-*` crates keep the exact names they have inside the Foreplay engine so code moves
between both repositories unchanged. `genny-v5`, `genny-tissue`, `genny-pelvis`, and
`foreplay-physiology` stay strictly `GPL-3.0-only`, keeping the licence boundary clean against
the permissive `MPL-2.0` runtime crates (`foreplay-skin`, `foreplay-anatomy`, `foreplay-motion`,
`foreplay-drape`, `foreplay-people`).

## Measured performance

Measured on a single CPU core (release build) and GPU solver suite:
- Building a person takes about **120 ms** (shape, skeleton fit, rig) — run once at load time.
- Posing and skinning **18,439 vertices** takes **0.13 ms**; building the render mesh takes **1.3 ms** (**0.5 ms** without detailed hands).
- GPU tissue solver on a scanned body: **under 2 mm** error in T-pose; in a deep squat, **41 mm** peak tissue motion (**5 mm** mean) with zero tearing (`docs/renders/persona_*.jpg`).

Every person has hands with knuckles, tendons, and nails, feet with real toes, adult proportions
(7.2 to 8 heads tall), 19 isolated `BodyArea` sliders, 33 named `BODY_TYPES` builds, finger
articulation, and a `Mover` controller that walks, turns, stops, and keeps planted feet still.

## Next up

1. **Finer tissue cage**: move beyond the 599-vertex broad-bulge cage for finer skin sliding,
   wrinkles, and hands/feet inside the GPU solver.
2. **Deeper sex-specific inner anatomy**: extend the inner skeleton, muscle, and organ generator
   beyond today's scan-driven outer body differences.
3. **Physical face-muscle simulation**: drive the existing FACS controls and measured expression
   shapes from a full physical muscle solve.

## The whole stack

Each of these does one thing well. They were made to work together, and they meet in Foreplay.

| | What it makes | |
| --- | --- | --- |
| **[Foreplay](https://github.com/xirtus/Foreplay)** | The game engine where all of these meet | **Start here** for a whole game |
| **[Genny](https://github.com/xirtus/genny)** | People, from bones to skin | You are here |
| **[Fauna](https://github.com/xirtus/fauna)** | Animals, from bones to fur and feathers | The animals around them |
| **[Uvea](https://github.com/xirtus/uvea)** | Eyes for people and animals, grown and lit by real optics | Their eyes |
| **[Flora](https://github.com/xirtus/flora)** | Trees, plants and forests | Where both can hide |
| **[Instinct](https://github.com/xirtus/instinct)** | How bodies move: walking, swimming, flying, faces | Moves people and animals |
| **[Eris](https://github.com/xirtus/eris)** | What people and animals want, and what they decide to do | Makes a lion hunt |
| **[MapSynth](https://github.com/xirtus/mapsynth)** | Materials grown from math, no photo textures | Bark, soil, rock |
| **[Tessera](https://github.com/xirtus/Tessera)** | A million small things, each at the detail you can see | Moss, leaves, stones |
| **[Iguazu](https://github.com/xirtus/iguazu)** | Particles that touch the world and stay where they land | Dust, spray, sparks |
| **[Neptune](https://github.com/xirtus/neptune)** | Water: oceans, rivers and waterfalls | Something to swim in |
| **[RockForge](https://github.com/xirtus/rockforge)** | Rocks that split, weather and crack | Something to climb |
| **[Miss Daisy](https://github.com/xirtus/missdaisy)** | Cars, suspension and driving | Something to drive |

[Fauna](https://github.com/xirtus/fauna) is Genny's sibling: Genny makes the people, Fauna the
animals. Both build a body from the inside out, so that one day a person can turn into a wolf in
front of you. That does not work yet.

## Licences

- Genny's `genny-v5`, `genny-tissue`, `genny-pelvis`, and `foreplay-physiology` crates are **GPL-3.0-only** ([LICENSE](LICENSE)).
- `crates/genny-v5/data/genny_v5_base.fpv5` derives from Blender Studio's **CC0 Public Domain** Human Base Meshes topology; `genny_v5_basis.fpb5` stores compact quantized archetype deltas conformed onto that cage.
- Synced engine crates `foreplay-anatomy`, `foreplay-drape`, `foreplay-motion`, `foreplay-skin`, and
  the code of `foreplay-people` carry **MPL-2.0** from Foreplay (github.com/xirtus/Foreplay).
- `crates/foreplay-people/data/mhr_people.fpb` is derived from Meta's Momentum Human Rig (MHR)
  release, © Meta Platforms, Inc. and affiliates, **Apache-2.0**: see
  [data/README.md](crates/foreplay-people/data/README.md) and
  [LICENSE-MHR.txt](crates/foreplay-people/data/LICENSE-MHR.txt).
- `crates/foreplay-people/data/inner_body.fpan` is derived from BodyParts3D, © The Database Center
  for Life Science, **CC-BY-4.0**: see
  [data/LICENSE-BODYPARTS3D.txt](crates/foreplay-people/data/LICENSE-BODYPARTS3D.txt).
- No third-party anatomy atlas, MetaHuman, Houdini or other closed asset is used or shipped.
  Houdini's Otis was studied as a visual reference only.
