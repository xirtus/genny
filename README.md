# Genny

**Realistic procedural people with real anatomy, in Rust.** Genny builds a human from the inside out:
skeleton, 86 muscles, fat and fascia, a soft-tissue solver on the GPU, and a skin that comes from
scans of real people. A game gets varied, rigged, animated adults with faces in a few lines of code.

![Crowd walking](docs/renders/people_lineup_walk.jpg)

```rust
use foreplay_people::{Expression, Motion, Person, PersonRecipe};

let crowd = Person::crowd(12, 7)?;                         // 12 different everyday adults
let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0))?;
hero.set_face(&Expression::Smile.muscles());               // or any mix of named face muscles
let skin = hero.animate(Motion::Walk, t)?;                 // Idle / Walk / Run / any PoseSpec
let mesh = hero.mesh(&skin);                               // positions, normals, uvs, colours, indices
```

## What is in here

| Crate | What it does |
| --- | --- |
| [`foreplay-people`](crates/foreplay-people) | **Start here.** `Person::random(seed)`, `Person::crowd(n, seed)`, `Person::new(&recipe)` (sex, height, mass, body fat, muscle, skin tone). Bodies and face shapes from Meta's MHR scan space (Apache-2.0, shipped cooked in the crate); every head starts from Blender Studio's CC0 artist-sculpted realistic female/male heads wrapped onto that mesh (crisper noses, jaws and lids than the scan average), matched to the height and mass you ask for, rigged onto Genny's skeleton. Face controls named after the facial muscles (FACS: frontalis, corrugator, orbicularis oculi/oris, zygomaticus major, levator labii, depressor anguli oris, risorius, mentalis, jaw) plus 11 ready expressions, and [scanned faces and expressions](docs/people/gnm.md) from Google's GNM (Apache-2.0). Idle, walk and run. Painted everyday clothes and hair so a crowd reads as dressed. |
| [`foreplay-anatomy`](crates/foreplay-anatomy) | The anatomy generator. A 64-byte `AnatomyDna` becomes an `AnatomyAsset`: 222 bones, 86 muscle lofts with fibre directions, 17 fascia/tissue groups, a tetrahedral tissue cage and a skin bound to it. Forward kinematics and protocol poses (`pose`), and the bridge that maps a scanned body onto the skeleton (`rigged`). No external assets. |
| [`foreplay-motion`](crates/foreplay-motion) | Movement learned from example clips: it picks the moment that best fits where the person wants to go, and plants the feet. Ships with our own walking and running motion, and reads BVH clips. |
| [`genny-tissue`](crates/genny-tissue) | The GPU soft-tissue solver (wgpu + WGSL): Vertex Block Descent with stable Neo-Hookean tissue and Hill-type active muscle fibres, skinned anchors, crowd LOD. `GennyCharacter` is the one-call entry point: `new → settle → step(pose, activation, dt) → read_skin / correction_for`, so bodies bulge, jiggle and slide under the skin. |

Names: the three `foreplay-*` crates keep the names they have inside the Foreplay engine, so code moves
between the two repositories unchanged.

## Try it

```sh
# Crowd lineup (idle + walking) and 3 women / 3 men through every expression, CPU only:
cargo run --release -p foreplay-people --example people_showcase -- out 10 7

# Per-frame cost of one person:
cargo run --release -p foreplay-people --example people_bench

# Tissue solver through T-pose, bicep curl, squat and run on a scanned body (needs Vulkan;
# lavapipe works: VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json):
python3 -I scripts/genny/mhr_to_grig.py rig.npz lod1.npz body.grig   # from the MHR release zips
cargo run --release -p genny-tissue --example genny_pose_suite -- --out suite --body body.grig

cargo test --release --workspace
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

Every person has hands with knuckles, tendons and nails, and `Outfit::barefoot` shows feet with real
toes. Both are our own anatomy skins that ride on the body, so they fit every shape and pose. Heads are
an adult's size (7.2 to 8 heads tall).

`PersonRecipe::body` has a slider for each area of the body (waist, hips, chest, thighs and more), and
`BODY_TYPES` holds 16 named builds to start from. Fingers bend with each motion. `Mover` walks, turns and
stops a person from a stick or AI wish, and keeps planted feet still.

Known gaps, in the order we plan to close them:

1. **Eyes**: the lod1 scan mesh has flat eye regions. A real eyeball, lids and lashes are next.
2. **Hair and clothes**: painted on for now. Strand hair and real cloth come from the Persona layer.
3. **Face muscles**: today they are a control layer that mixes learned expression shapes. Next is a
   physical face-muscle simulation driving the same controls.
4. **Tissue detail**: the 599-vertex tissue cage gives broad bulges only. A finer cage with skin
   sliding and wrinkles is next, along with hands and feet in the solver.
5. **Sex-specific inner anatomy**: bodies and faces differ by sex (from the scans), but the inner
   skeleton and muscle generator is still sex-neutral.

## Licences

- Genny's code is **GPL-3.0-only** ([LICENSE](LICENSE)). The same code also ships inside the Foreplay
  engine (github.com/xirtus/Foreplay) under MPL-2.0.
- `crates/foreplay-people/data/mhr_people.fpb` is derived from Meta's Momentum Human Rig (MHR)
  release, © Meta Platforms, Inc. and affiliates, **Apache-2.0**: see
  [data/README.md](crates/foreplay-people/data/README.md) and
  [LICENSE-MHR.txt](crates/foreplay-people/data/LICENSE-MHR.txt).
- No third-party anatomy atlas, MetaHuman, Houdini or other closed asset is used or shipped.
  Houdini's Otis was studied as a visual reference only.
