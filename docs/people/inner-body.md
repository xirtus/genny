# Under the skin: bones, muscles, organs, vessels

![Outer muscles, deep muscles, organs and skeleton in one of our people](inner-body.jpg)

Any `Person` can carry a whole anatomy: 897 named parts from one real adult, fitted to that person's own skeleton,
build and body fat, in any standing pose.

```rust
use foreplay_people::{BodyScan, BODY_SCAN_CREDIT, surface_veins, limb_vessels};

let scan = BodyScan::builtin();
let mesh = person.mesh(&skin);                          // skin from Person::pose / animate
let body = scan.fit(&person, &skin, (&positions, &triangles))?;
for (part, points) in scan.parts.iter().zip(&body.positions) {
    // part.name "left femur", part.tissue Bone / Muscle / Lung .., part.triangles, part.fibres
}
let veins = surface_veins(&person, &skin)?;             // cephalic, basilic, saphenous ..: points + radii in metres
let all = limb_vessels(&person, &skin)?;                // these plus limb arteries and nerves; Vessel::tube(8) makes a mesh
```

**Show the credit** (`BODY_SCAN_CREDIT`) in any game, film or picture that shows the scanned parts: BodyParts3D is
CC BY 4.0. Licence, changes and hashes: `crates/foreplay-people/data/`. The vessels from `vessels.rs` are our own.

## How the fit works
1. Bones follow the person's joints, segment by segment, and keep their true shape. Radius crosses over ulna.
2. Soft parts blend between the bones they touch, and follow the skin more the closer they lie to it.
3. What still pokes out is moved in: bones whole, each end by a few millimetres, and the rest by a smooth field.

`tests/inner_body.rs` holds it to: under 1.25 % of points outside the skin and none by more than 8 mm, for a man of 78 kg,
a man of 112 kg and a woman of 59 kg.

## In motion
![A curl and a squat, with and without the skin; working muscles glow](muscles.jpg)

`InnerRig` fits once and then follows any pose in about 3 ms. `MuscleRig` adds what the muscles do about it.

```rust
use foreplay_people::{Flex, InnerRig, Load, MuscleRig};

let rig = MuscleRig::new(&person, InnerRig::new(&person, BodyScan::builtin())?)?;   // seconds, at load
// every frame:
let mats = person.bone_matrices(&pose)?;
let load = Load { hands: [12.0, 0.0], ..Load::default() };          // kg in the left and right hand
let states = rig.read(&person, &mats, &Flex::default(), Some(&load)); // stretch, effort, thickness per muscle
let skin = person.skin(&mats);
let bulge = rig.bulge(&mats, &states);                              // offset (m) and tension (0..1) per skin vertex
let inside = rig.inner(&mats, &skin, &states);                      // every part, muscles swollen
```
- **Length.** Each of 188 muscles has a middle line from bone to bone. Its length now against its length in `fit_stance()`
  is the stretch. A muscle keeps its volume, so a short one is thick; tendons hardly give.
- **Effort.** `Flex` is effort on purpose, one number per group (`MUSCLE_GROUPS`) and side. `Load` adds what it takes to
  hold the pose: body weight, what the hands carry and the push of the ground, shared at each joint by the muscles that
  can turn it that way. A hand with less than nought kilograms pushes on the floor (a push-up), `feet: Some([0.0; 2])`
  is a body that sits or lies, and `brace` is how hard hands and feet may push against each other along the floor, which
  is what carries wide stances. A straight knee or elbow locks and needs no muscle.
- **Order.** Pose, these muscles, soft tissue in motion (Jiggle), living skin. Nothing here remembers the last frame, and
  in `fit_stance()` with no effort nothing moves, so the resting shape stays the body's own.

- **Pace.** `rig.pace(&mut states, &before, dt)` turns the efforts of a held pose into those of a moving one: lifting
  costs more than holding, letting down costs less.

Strength at the elbow and trunk is set so that a man of about 75 kg turns the joint as hard as measured men do: elbow
bending 70 N m and stretching 47 (281 and 186 N at the wrist, men of 20 to 29, Douma et al. 2014,
[10.1186/2052-1847-6-10](https://doi.org/10.1186/2052-1847-6-10), with a forearm of 25 cm assumed), trunk forward 249 and
back 373 (15 men who were not athletes, turning at 60 degrees a second,
[PMC5833971](https://pmc.ncbi.nlm.nih.gov/articles/PMC5833971)), of which we take 0.7 at the small of the back. The 0.7 is
our estimate. Hip, knee, ankle and shoulder strengths come straight from muscle size and were not checked; the hip
stretches with about 650 N m, which is surely too much.

What is measured and what is not: muscle sizes and paths come from the scan. Force per area (60 N/cm²), tendon give and
the extra roundness of a tense belly (16 %) are typical values, and muscles share a load by strength and lever, not as a
nervous system would. Read the efforts as a good estimate for games and films, not as a clinical measurement. Holding
still is all it counts: speed and momentum are left out. The shoulder blade is not a joint here, so trapezius and serratus simply take 60 % of what the
shoulder and chest do, and that share is a guess.

Pictures and film: `cargo run --release -p foreplay-persona --example muscle_film -- FRAMES`, then
`python3 scripts/anatomy/muscle_film.py FRAMES muscles.mp4`.

`tests/muscles.rs` checks a man of 64 kg, a man of 118 kg and a woman of 60 kg.

## The film
```sh
cargo run --release -p foreplay-persona --example anatomy_film -- crates/foreplay-people/data/inner_body.fpan FRAMES --size 1920 1080
python3 scripts/anatomy/film.py FRAMES anatomy.mp4
python3 scripts/anatomy/film.py FRAMES still.jpg --still 1500 --title "Skeleton"
```
81 seconds from clothes to bone and back out to hair and cloth, on the CPU. `--detail 1.0` when cooking gives the
28 MB scan used for the published pictures (needs the BodyParts3D release, see `scripts/anatomy/cook_bodyparts3d.py`).

## Limits
- One fit takes seconds (about 3 s for the light scan, 20 s for the full one): do it at load, or in the background, not per frame.
- The scan is of a man. A woman gets his organs and pelvis scaled to her. Reproductive organs are left out for everyone.
- One fit is one pose. For a body in motion use `InnerRig`, below.
- The face muscles are thin in the scan, so some skull shows between them.
