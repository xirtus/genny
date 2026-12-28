# Genny

**Realistic procedural people with real anatomy, in Rust.** Genny builds a human from the inside out:
skeleton, 86 muscles, fat and fascia, a soft-tissue solver on the GPU, spectral Beer-Lambert skin,
and barycentric hair/brow/lash grooms. Start with **`genny-v5`** for the modern all-quad watertight
character pipeline and GLB exporter, or drop down to **`foreplay-people`** for the lower-level
`MPL-2.0` MHR crowd runtime.

## Start here (`genny-v5`)

```sh
# Build one of the 5 neutral archetypes (OBJ + MapSynth PBR skin manifest):
cargo run --release -p genny-v5 --bin genny_v5 -- build \
  --archetype slim_athletic_female --expression smile --out /tmp/genny-v5-out

# Export a rigged, morph-targeted, PBR-textured glTF 2.0 (.glb) with strand hair:
cargo run --release -p genny-v5 --bin genny_v5 -- export-glb \
  --archetype slim_athletic_female --hair long_waves --hair-color chestnut \
  --out /tmp/genny-v5-out/slim.glb

# Strict multi-angle & extreme-pose QA gate:
cargo run --release -p genny-v5 --bin genny_v5 -- qa-pelvis \
  --out /tmp/genny-v5-qa --fidelity --strict

# Interactive Three.js full-physiology showcase (or export static bundle with --export-dir):
cargo run --release -p genny-v5 --bin genny_v5 -- showcase --port 8765
```

Lower-level `MPL-2.0` crowd/MHR API (`foreplay-people`, defaults to `Outfit::base_body()` — plain
skin, real toes, no painted clothes or hair cap; use `Person::new_painted` / `Person::painted_crowd`
for street-distance painted crowd colours, or `LooseGarment::outfit(&person)` for draped cloth):

![Crowd walking](docs/renders/people_lineup_walk.jpg)

```rust
use foreplay_people::{Expression, Motion, Person, PersonRecipe};

let crowd = Person::crowd(12, 7)?;                         // 12 plain base-body adults
let painted = Person::painted_crowd(12, 7)?;               // opt-in painted street-distance crowd
let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0))?;
hero.set_face(&Expression::Smile.muscles());               // or any mix of named face muscles
let skin = hero.animate(Motion::Walk, t)?;                 // Idle / Walk / Run / any PoseSpec
let mesh = hero.mesh(&skin);                               // positions, normals, uvs, colours, indices
```

## What is in here

| Crate | What it does |
| --- | --- |
| [`genny-v5`](crates/genny-v5) | **Start here.** **`GPL-3.0-only`**, `#![forbid(unsafe_code)]`. 100% procedural all-quad watertight human generator built on Blender Studio's CC0 Public Domain base cage (`data/genny_v5_base.fpv5`, 10,582 verts, 0 boundary/non-manifold edges) with 5 neutral morph archetypes (`presets.rs`: `slim_athletic_female`, `curvy_female`, `hourglass_female`, `muscular_male`, `lean_male`), Catmull-Clark subdivision + `FastSubdStencil`, `spectral_skin.rs` (8-band Beer-Lambert chromophores + Burley diffusion + cornea Fresnel), `hair_groom.rs` (barycentric scalp/brow/lash strands), `hydrostatic_tissue.rs` (pressurized incompressible profiles + dorsal vein relief), `oral.rs`, `face_muscles.rs`, `wiggy_xpbd.rs`, `glb_export.rs` (zero-dep rigged glTF 2.0 `.glb` + PBR textures + morph targets), `pelvis_qa.rs` strict extreme-pose QA, and the `genny_v5` factory CLI (`build`, `export-glb`, `train-face-pack`, `train-pelvis-instinct`, `speak`, `qa-pelvis`, `showcase`, `bench`). |
| [`foreplay-people`](crates/foreplay-people) | **`MPL-2.0` lower-level crowd/MHR runtime.** `Person::random(seed)`, `Person::crowd(n, seed)`, `Person::new(&recipe)` (sex, height, mass, body fat, muscle, skin tone). Bodies and face shapes from Meta's MHR scan space (Apache-2.0, shipped cooked in the crate); every head starts from Blender Studio's CC0 artist-sculpted realistic female/male heads wrapped onto that mesh, matched to the height and mass you ask for, rigged onto Genny's skeleton. Defaults to `Outfit::base_body()` (plain skin, real toes, zero painted clothes or hair cap); `LooseGarment::outfit(&person)` still cuts garments via `Outfit::garment_regions(&rest)`, and `Person::new_painted` / `Person::painted_crowd` opt back into painted street-distance crowd colours. Face controls named after the facial muscles (FACS) plus 11 ready expressions, and [scanned faces and expressions](docs/people/gnm.md) from Google's GNM (Apache-2.0). Also ships BodyParts3D inner anatomy (CC-BY-4.0, see `data/LICENSE-BODYPARTS3D.txt`). |
| [`foreplay-anatomy`](crates/foreplay-anatomy) | The anatomy generator. A 64-byte `AnatomyDna` becomes an `AnatomyAsset`: 222 bones, 86 muscle lofts with fibre directions, 17 fascia/tissue groups, a tetrahedral tissue cage and a skin bound to it. Forward kinematics and protocol poses (`pose`), and the bridge that maps a scanned body onto the skeleton (`rigged`). No external assets. |
| [`foreplay-motion`](crates/foreplay-motion) | Movement learned from example clips: it picks the moment that best fits where the person wants to go, and plants the feet. Ships with our own walking and running motion, reads BVH clips, and supports shareable `.fipack` (`FPACK02`) packs with `FPINST02` OSC/MIDI rig-class isolation (`RigClass`, `RigSchema`, `RigInstinct`, `InstinctBus`, `RigError::ClassMismatch`). |
| [`foreplay-drape`](crates/foreplay-drape) | MPL-2.0. Pattern-cut, sewn, and draped clothing solver over a moving body (dependency of `foreplay-people`). |
| [`foreplay-skin`](crates/foreplay-skin) | MPL-2.0, zero external dependencies. Living skin for any character mesh: sliding and bunching wrinkles plus a cheap body-state model (`Vitals`, `SkinRegion`, `Surroundings`) driving flush, sweat, veins, goosebumps, and shivering. Enables `LivingBody` when paired with `foreplay-physiology`. |
| [`foreplay-physiology`](crates/foreplay-physiology) | **GPL-3.0-only.** Whole-body physiology model (`docs/people/physiology.md`): closed-loop circulation, blood gases and acid-base, breathing under chemical control, posture, blood loss, altitude, and muscle fatigue/recovery (`FlexingBody`, `LivingBody`). Includes the mesh-free `RegionalPlugin` / `PelvicTissueDrive` hook (`src/plugin.rs`) ready for external anatomy plugins (including `genny-pelvis`). |
| [`genny-pelvis`](crates/genny-pelvis) | **GPL-3.0-only.** External regional pelvic plugin crate implementing `foreplay_physiology::plugin::RegionalPlugin` (`PelvisPhysiologyPlugin`), exact `foreplay-anatomy` pelvic bone/landmark anchor resolution (`PelvicAnchorFrame`), optional `FPINST02`/`FPACK02` `/rig/biped/anatomy` motion bus consumer (`PelvicAnatomyBusConsumer`, strictly isolated from `BipedCore` and non-anatomy rigs via `RigError::ClassMismatch`), pure-data `PelvicParameters` + `PelvicSurfaceProvider` trait (defaulting to zero-geometry `EmptySurfaceProvider`), and pure-math skin/tissue adapters. Ships zero genital geometry by default. |
| [`genny-tissue`](crates/genny-tissue) | The GPU soft-tissue solver (wgpu + WGSL): Vertex Block Descent with stable Neo-Hookean tissue and Hill-type active muscle fibres, skinned anchors, crowd LOD. `GennyCharacter` is the one-call entry point: `new → settle → step(pose, activation, dt) → read_skin / correction_for`, so bodies bulge, jiggle and slide under the skin. |

Names: the `foreplay-*` crates keep the names they have inside the Foreplay engine, so code moves
between the two repositories unchanged. `foreplay-physiology` stays strictly `GPL-3.0-only`, keeping
the licence boundary with permissive `MPL-2.0` crates (`foreplay-skin`, `foreplay-anatomy`,
`foreplay-motion`, `foreplay-drape`, `foreplay-people`).

## Try it

```sh
# Modern all-quad watertight character build & rigged GLB export (genny-v5):
cargo run --release -p genny-v5 --bin genny_v5 -- build \
  --archetype slim_athletic_female --expression neutral --out /tmp/genny-v5-out
cargo run --release -p genny-v5 --bin genny_v5 -- export-glb \
  --archetype slim_athletic_female --hair long_waves --hair-color chestnut \
  --out /tmp/genny-v5-out/slim.glb
cargo run --release -p genny-v5 --bin genny_v5 -- bench

# Lower-level foreplay-people crowd lineup and per-frame benchmark (CPU only):
cargo run --release -p foreplay-people --example people_showcase -- out 10 7
cargo run --release -p foreplay-people --example people_bench

# Tissue solver through T-pose, bicep curl, squat and run on a scanned body (needs Vulkan;
# lavapipe works: VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json):
python3 -I scripts/genny/mhr_to_grig.py rig.npz lod1.npz body.grig   # from the MHR release zips
cargo run --release -p genny-tissue --example genny_pose_suite -- --out suite --body body.grig

cargo test --release --workspace
cargo test --release -p foreplay-physiology --all-features
cargo test --release -p genny-pelvis
```

## How good is it today

![Faces before and after the CC0 sculpted heads](docs/renders/people_faces_before_after.jpg)

Left of each pair: the scan-average face. Right: the same person on the CC0 sculpted head (eyes,
lashes and brows in these pictures come from Foreplay's Persona layer, not this repo).

![Faces](docs/renders/people_faces_expressions.jpg)

Measured in a cloud container (one CPU core, release build):
- Building a person takes about 120 ms (shape, skeleton fit, rig). Do it at load time.
- Posing and skinning 18,439 vertices takes 0.13 ms; building the render mesh takes 1.3 ms (0.5 ms without the detailed hands).
- The tissue solver on a scanned body: under 2 mm error in T-pose; in a deep squat, 41 mm of tissue
  motion at most and 5 mm on average, with no tearing (`docs/renders/persona_*.jpg`).

Every person has hands with knuckles, tendons and nails, and `Person::new` defaults to
`Outfit::base_body()` (`plain: true, barefoot: true`), showing plain skin and feet with real toes.
Both are our own anatomy skins that ride on the body, so they fit every shape and pose. Heads are
an adult's size (7.2 to 8 heads tall).

`PersonRecipe::body` has a slider for each area of the body (waist, hips, chest, thighs and more), and
`BODY_TYPES` holds 16 named builds to start from. Fingers bend with each motion. `Mover` walks, turns and
stops a person from a stick or AI wish, and keeps planted feet still.

Known gaps, in the order we plan to close them:

1. **Eyes**: the lod1 scan mesh has flat eye regions. A real eyeball, lids and lashes are next.
2. **Hair and clothes in `foreplay-people`**: `genny-v5` ships barycentric scalp/brow/lash strand hair (`hair_groom.rs`). In `foreplay-people`, `Person::new` now defaults to `Outfit::base_body()` with draped cloth via `LooseGarment::outfit(&person)` (painted street-distance crowd colors are opt-in via `Person::new_painted` / `Person::painted_crowd`).
3. **Face muscles**: today they are a control layer that mixes learned expression shapes. Next is a
   physical face-muscle simulation driving the same controls.
4. **Tissue detail**: the 599-vertex tissue cage gives broad bulges only. A finer cage with skin
   sliding and wrinkles is next, along with hands and feet in the solver.
5. **Sex-specific inner anatomy**: bodies and faces differ by sex (from the scans), but the inner
   skeleton and muscle generator is still sex-neutral.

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

[Fauna](https://github.com/xirtus/fauna) is Genny's sibling: Genny makes the people, Fauna the animals. Both build a body from the inside out, so that one day a person can turn into a wolf in front of you. That does not work yet.

If you want people in your game, you are in the right place. If you want them to walk through a forest, climb, swim and be hunted by a lion, start with [Foreplay](https://github.com/xirtus/Foreplay).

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
