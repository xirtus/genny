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

## Body builds
`cargo run --release -p foreplay-persona --example persona_body_sheet -- OUT_DIR a:build=Statue b:sex=0,waist=-2,hips=1`

![Women](bodies-builds-women.jpg)
![Men](bodies-builds-men.jpg)

People in these pictures come with their own skin, eyes, brows and hair; `grid=1` draws a plain grey mannequin
instead, for judging shape, and `hair=0` leaves the hair out.

Everyone has a natural [resting face](face-controls.md#at-rest) and blinks and looks around in games.
Every part of the face can be moved, and faces follow hormones, age and weight:
see [face-controls.md](face-controls.md).

## Under the skin
`BodyScan::builtin().fit(..)` puts real bones, muscles and organs inside any person: [inner-body.md](inner-body.md).

## How it works
- **Body**: Meta MHR scan space (Apache-2.0, shipped cooked in `crates/foreplay-people/data`).
  Component 1 is the female(+)/male(−) build axis (value from Persona's fitted presets); component 0
  (overall mass) is bisected to hit the requested mass at a Siri density for the body fat. The other
  components are random within the population spread, so every seed is a different person.
- **Body sliders** (`PersonRecipe::body`, a `BodyShape`): 19 areas (`BodyArea`: shoulders, neck, ribcage, back,
  chest, bust, waist, belly, hips, buttocks, thighs, calves, arms, leg and arm length). Each moves its own tape
  measurement by a set number of centimetres per step and leaves the other 18 within 0.1 cm
  (`tests/body_shape.rs`). `Person::tape` reads the measurements back. -2 to 2 is the everyday range, 5 the limit.
  The step sizes are our estimate of one standard deviation among adults, not taken from a survey table.
  The recipe's mass is matched before the sliders; `Person::mass_kg` reports the finished body.
- **Sculpted form** (`PersonRecipe::sculpt`, 1 by default): the scan average is blurry, so the body takes the chest,
  waist, back and seat of Blender Studio's CC0 woman and man, laid onto our mesh. 0 is the plain scan.
- **Real measurements** (`PersonRecipe::measured`, 1 by default): sliders that bring an average body to what 1,986
  women and 4,082 men of the ANSUR II survey measure at that height and weight. Under a body mass index of about 19
  weight comes off flesh and muscle, not off the ribs. Very thin bodies are set by eye: the survey has none.
- **Named builds** (`BODY_TYPES`, 33): women Petite, Wisp, Reed, Runway, Runway second cut, Runway first cut, Willow, Runner, Classic, Classic slim,
  Hourglass, Straight, Pear, Lifter, Curvy, Full, Grand, and the earlier "Classic, first cut"; men Rail, Wiry, Slack,
  Compact, Lean, Everyman, Swimmer, Statue, Bodybuilder, Titan, Stocky, Dad, Giant, Tower, Colossus. From 43 to
  195 kg and 1.50 to 2.08 m. `recipe.with_first_build(b)` gives a build as it was before the sculpted form.
  `body_type("Statue").unwrap().recipe(seed)` makes a new person with that build, `recipe.with_build(b)` puts it on
  someone you have. Bodies are adults only and smooth at the groin, as if under underwear.
- **Hormones** (`PersonRecipe::set_hormones`): estrogen and testosterone, two separate sliders from 0 to 1. Typical
  levels for the build change nothing; the rest widens hips or shoulders, moves fat and grows muscle.
- **Life** (`PersonRecipe::set_life`): age (18 to 95), fitness and weight. `Life::at(t)` runs through a whole adult
  life with one slider, `Life::stoop` adds the posture. Age lowers chest, belly and seat, thins the limbs and
  rounds the upper back. Both kinds write into the recipe's own fields and can be moved
  back without a trace.
- **Layers** (`PersonRecipe::layers`, a `BodyLayers`): 17 muscle groups (left and right apart), `tone` (how sharply
  muscles show), 13 fat pads in centimetres and 15 bones in standard deviations, each on its own. Muscles and tone
  need Persona (`persona_person` or `defined_person`).
  How strongly hormones, life and layers act is our estimate, set by eye.

![Hormones](body-hormones.jpg)
![Range](body-range.jpg)

- Every person has real calves: the two heads of the muscle swell high at the back, fuller in people with more
  muscle (`calf_muscles`), and narrow to the heel tendon. `pelvis_forward` carries the hips further under the ribs.
- **Muscle definition**: `people_bridge::defined_person(&recipe, None)` adds Persona's surface muscles from the
  recipe's `body_fat` and `muscle`. `persona_person` does so for every recipe that uses the sliders.
- **Head shape**: the scan average face is soft (wide, pudgy noses and jaws). Every person's head
  starts from Blender Studio's CC0 realistic female/male sculpts (Human Base Meshes, by Dan Ulrich)
  wrapped onto the MHR mesh (`data/cc0_heads.bin`, `PersonRecipe::sculpted_head`, default 1), and the
  MHR head components then vary it per person.
- **Scanned faces** (`PersonRecipe::scan_face`, 0 to 1, default 0): faces from Google's GNM Head (Apache-2.0),
  learned from real head scans and carried onto the MHR mesh (`foreplay_people::scan_face`). At 1 the seed picks
  a person from the real spread of noses, jaws, eyes and ears, and it replaces the CC0 sculpt and the MHR head
  components. The face gets fuller or leaner with the person's body mass index (`ScanFaces::set_weight`). `Person::with_scan_face(&recipe, &numbers)` takes 170 numbers of your own, for example from a fit.
  `PersonRecipe::random_scanned(seed)` is a random person with one, and picks a skin tone that goes with the face:
  deep tones come with a clear share of the group they are common in, other mixes run fair to tan.
  `SCAN_CAST` holds named people we want to keep (Paloma, Freya, Marisol, Imani, Mina, Yuna, Kenji, Ren), built with
  `scan_person("Mina")`. `ScanFaces::leaning` makes a face for one group: averages look mild, so go 1.5 to 2 times as far.
  `ScanFaces::shape(&mut face, &[(ScanFeature::JawWidth, -2.0)])` changes one of 16 measurements (face, jaw, chin, eyes,
  nose, mouth, brow), counted in standard deviations among real people. The other measurements stay put and the rest
  of the face follows as it does in real people. `people_bridge::scan_person_params` gives the named people their age, brows, lips and hair.
  `people_bridge::scan_face_offsets` puts the same face on the lod0 hero mesh.
- **Scanned expressions**: `Person::set_scan_expression(ScanExpression::Smile, 0.9)`. 20 averages from the same
  scans plus a closed-lip smile. Brows, eyes, cheeks and mouth move together, so they look calmer than a muscle mix.
- **Head size**: the scan mean is about 8.4 heads tall because its skull is low. `head_size_offset`
  brings every person to an adult's 7.2 to 8 heads (`PersonRecipe::head_size`, default 1).
- **Persona layer** (`foreplay_persona::people_bridge`): `persona_person` adds Persona's face sculpt
  sliders (straighter, finer noses; softer jaws and fuller lips for women, firmer jaws and brows for
  men); `shapely_person(recipe, 1.0)` also slims a wider waist toward the CC0 sculpts' waist-to-hip
  ratio (women 0.67, men 0.82; our population average is about 0.77 and 0.97) at the same height and
  mass; `people_face` gives Persona eyeballs, lashes and brows on posed skin.
- **Skeleton**: Genny (`foreplay-anatomy`). `fit_dna` fits Genny's skeleton to the body's joints and
  `GennyBody::from_rigged` rigs the skin to Genny bones, so `Person::anatomy` can drive
  `foreplay_render::anatomy::GennyCharacter` for muscle and fat motion.
- **Face**: `FaceMuscles` names the facial muscles (FACS action units: frontalis, corrugator,
  orbicularis oculi/oris, zygomaticus major, levator labii, depressor anguli oris, risorius, mentalis,
  jaw). Each drives MHR's learned expression shapes. The muscle→shape table was read off the shapes
  (where they move, which way); smile is capped at 0.6 of MHR's shape, which reads as a grimace at 1.
- **Motion**: idle/walk curves written from gait references (hand-tuned, not capture); run is Genny's
  protocol run cycle.

- **Living skin** (`LivingSkin`): skin that slides, folds, sweats, flushes and shivers, with a dial for
  each: [living-skin.md](living-skin.md).
- **Jiggle** (`Jiggle`): fat and slack muscle lag, swing and settle on every body, and the chest
  breathes: [jiggle.md](jiggle.md).

## Costs (this container, one CPU core, release)
- Build a person: 100 to 270 ms (shape + mass + Genny skeleton fit + rig), the thinnest take longest. Do it at load time.
- `shapely_person`: about 0.65 s more (tape-measure fit); build on a worker thread.
- Pose + skin 18,439 vertices: 0.13 ms; render mesh 0.25 ms (`people_bench`).

## Hands and feet

`Person::mesh` replaces the scan's smooth gloves with hands that have knuckles, tendons and nails
(`Person::real_hands`, on by default; turn it off for far crowds). Set `Outfit::barefoot` for feet with
real toes instead of shoes. Both ride on the body, so they fit every shape and pose.
For clothes with a mesh of their own (`Dressed`, `LooseGarment`), call `person.set_outfit(person.outfit.base_body())`:
the body is then plain skin from neck to toes, smooth like a doll's, with no painted clothes under the real ones.
The fingers bend with Genny's finger bones: every built-in motion has relaxed hands, and
`motion::curl_fingers(&mut pose, amount)` closes them (1 = a loose fist). They come from
Persona's anatomy layer: `cargo run --release -p foreplay-persona --example cook_hands_feet`, then
`scripts/people/cook_hands_feet.py`, which writes `crates/foreplay-people/data/hands_feet.fphf`.

## Known gaps
- Against the survey, very heavy women are still about 2 cm narrow at the shoulders and 4 cm thin at the neck.
- Fat and muscle follow the bones; on this fast path they do not swing or press against each other
  (`GennyCharacter` has the tissue solver).
- Eyeballs, lashes and brows come from Persona (`people_face`); the game crowd draw path does not use
  them yet. No teeth or tongue.
- No real hair, clothes, or textures yet: `skin_albedo` is a flat tone stand-in for Matsynth skin.
- Face muscles are a linear control layer on learned shapes; a physical face-muscle simulation is next.


## In games
- `fpkit new` projects get plugin `persona-people` (tag `sandbox`); the island showcase then turns its
  passers-by into Persona people (`play/crowd.rs`, `Crowd::use_persona_people`) and the player into
  one of the cast (`play/people.rs`: `PLAYER`, `TOWN`). Without a plugin
  list the showcase keeps its imported townsfolk models.
- Standalone copy (GPL-3, with the GPU tissue solver as `genny-tissue`): github.com/xirtus/genny.

## Named people and face looks

Ask for someone from the house cast by name, and get the same face every time. People come in named sets
(`CAST_SETS`):

```rust
use foreplay_persona::face_cast::{cast_member, cast_person, CAVEPEOPLE};
let rosa = cast_person(cast_member("Rosa").unwrap())?;   // a posable `Person`
```

The "cavepeople" set: Rosa, Marina, Violet, Lime, Peony, Azure, Jade (women), Basil, Sol, Cobalt, Clover, Amber,
Ember (men), are soft and cartoonish on purpose. The "first real" set (`FIRST_REAL`: Iris, Freya, Naomi,
Mei, Alma, Wren, Marco, Theo, Kofi, Jun, Dorian, Ellis) is the first true-to-life generation, kept as it is.
The "real" set (`REAL`: Nova, Sky, Amara, Yuki, Luca, Finn, Kwame, Ren) has wider eyes with a low inner corner,
clustered lashes, and each person's own brows, features and make-up (their `Groom`). The "v3" set (`V3`: "Iris v3",
"Wren v3", "Nova v3" and so on) has the ten women of those two sets again with a softer jaw, higher brows and larger eyes. The "eighth wave" set
(`EIGHTH_WAVE`: Carmen, Isolde, Priya, Lark, Saffron, Tamsin, Petra, Linnea, Odette, Agnes, Bruno, Milo, Rafael,
Viktor, Edmund) sets our own controls finely over the learned head. The newest and most lifelike set is "lifelike"
(`LIFELIKE`: Lucia, Elowen, Leila, Fern, Maeve, Astrid, Greta, Hazel, Celeste, Edith, Otto, Oscar, Diego, Stefan,
Walter, Gordon): the same controls over scanned head shapes, from the twenties to the seventies, lean to heavy.
Start there. Older sets stay as they are, so a game keeps its faces.

`people_bridge::persona_person(&PersonRecipe::random(seed))` makes anyone else. A `FaceRange` places each person
between women and men, young and old, lean and heavy, over scanned head shapes; the features lean toward groups that
the skin tone is common in, and most people run fair to tan. All 117 `FaceSculpt` controls work on
top of any face. `EyeShape` is `Almond` (women), `Level` (men) or `Round` (the older sets). No outside mesh, texture
or morph data beyond the notices in `crates/foreplay-people` is in them.

See a face in the portrait renderer (`--cast NAME`, `--person SEED [--expr smile]` or `--look NAME`):

```sh
cargo run --release -p foreplay-persona --example persona_face_portrait -- out.ppm --person 21
```

Use `--scan-cast Mina` for one of the named scanned people. Add `--scan SEED` for a scanned face on a cast member's or a generated person's styling, and
`--scan-expr Smile=0.9` for a scanned expression.
