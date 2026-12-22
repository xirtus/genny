# foreplay-people: realistic people in one call

Any game gets varied, realistic, rigged adults with faces in a few lines:

```rust
use foreplay_people::{Expression, Motion, Person, PersonRecipe};

let crowd = Person::crowd(12, 7)?;                       // 12 different everyday adults
let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0))?;
hero.set_face(&Expression::Smile.muscles());             // or any FaceMuscles mix
let skin = hero.animate(Motion::Walk, t)?;               // Idle / Walk / Run / any PoseSpec
let mesh = hero.mesh(&skin);                             // positions, normals, uvs, indices
```

Proof sheet: `cargo run --release -p foreplay-people --example people_showcase -- OUT_DIR 10 7`
(CPU only: a crowd idle and walking, and two faces through all expressions).

## How it works
- **Body**: Meta MHR scan space (Apache-2.0, shipped cooked in `crates/foreplay-people/data`).
  Component 1 is the female(+)/male(−) build axis (value from Persona's fitted presets); component 0
  (overall mass) is bisected to hit the requested mass at a Siri density for the body fat. The other
  components are random within the population spread, so every seed is a different person.
- **Skeleton**: Genny (`foreplay-anatomy`). `fit_dna` fits Genny's skeleton to the body's joints and
  `GennyBody::from_rigged` rigs the skin to Genny bones, so `Person::anatomy` can drive
  `foreplay_render::anatomy::GennyCharacter` for muscle and fat motion.
- **Face**: `FaceMuscles` names the facial muscles (FACS action units: frontalis, corrugator,
  orbicularis oculi/oris, zygomaticus major, levator labii, depressor anguli oris, risorius, mentalis,
  jaw). Each drives MHR's learned expression shapes. The muscle→shape table was read off the shapes
  (where they move, which way); smile is capped at 0.6 of MHR's shape, which reads as a grimace at 1.
- **Motion**: idle/walk curves written from gait references (hand-tuned, not capture); run is Genny's
  protocol run cycle.

## Costs (this container, one CPU core, release)
- Build a person: ~120 ms (shape + Genny skeleton fit + rig). Do it at load time.
- Pose + skin 18,439 vertices: ~5 ms CPU (LBS); move to GPU skinning for crowds.

## Known gaps
- Eyes on the lod1 mesh are flat (no eyeball): Persona's FaceRig/eye shader is the fix (Persona line).
- No hair, clothes, or textures yet: `skin_albedo` is a flat tone stand-in for Matsynth skin.
- Hands are MHR's smooth glove; fingers follow one Genny carpal bone.
- Face muscles are a linear control layer on learned shapes; a physical face-muscle simulation is next.
