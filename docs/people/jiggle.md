# Jiggle

Fat and slack muscle are a soft layer on the bones. `foreplay_people::Jiggle` moves that layer over
the whole skin of any `Person`: it lags when the body speeds up, swings when it stops, sags when the
body tilts, and settles.

```rust
let mut jiggle = Jiggle::new(&person)?;            // once per person, 0.1 to 0.5 s
// every frame:
let mats = person.bone_matrices(&pose)?;
let skin = person.skin(&mats);                     // plus MuscleRig::bulge offsets, if used
let drive = JiggleDrive { tension: Some(&bulge.tension), motion: living.vitals.motion() };
let body = jiggle.step(&mats, &skin, &drive, dt);  // then LivingSkin::settle(body)
```

- **How thick**: the fat under each vertex comes from the person, by comparing them with a lean copy
  of themselves, and adds up to four fifths of their fat. `Jiggle::fat()` gives it in metres.
- **How fast**: thickness sets the swing. At the navel a 55 kg man's skin sways at 12 Hz, too stiff
  to see, a 136 kg man's at 3 Hz and a 136 kg woman's at 2 Hz. `Jiggle::frequency(vertex)`.
- **Breasts** are not part of the layer. Each hangs from the ribs as one mass on a soft spring, tied
  down only at its rim. The whole breast slides and turns, stretches and squashes with its volume
  kept, and the front half trails behind as a second, lighter mass. It is looser near rest and firmer
  at the end of its reach, and bigger ones are slower. The spring is set on the loose side of
  treadmill measurements ([PMC6413842](https://pmc.ncbi.nlm.nih.gov/articles/PMC6413842), averages
  over the women measured); a test keeps it there:

  | Up and down range, 64 kg woman | Measured | Jiggle |
  | --- | --- | --- |
  | Running, no support | 44 mm | 66 mm |
  | Running, sports top | 14 to 34 mm | 38 mm |
  | Walking, no support | 12 mm | 21 mm |
  | Walking, sports top | 6 to 10 mm | 10 mm |

- **Tensed muscle** holds still; pass `tension` from `MuscleRig`. **Tight clothes** hold flesh too:
  `jiggle.wear(&cover, 1.0)` is a sports top, 0.5 a light one.
- **Breathing** lifts the ribs and belly from `Vitals::motion()`; `breathe` puts it on the pose.
- **Dials**: `controls.amount`, `controls.firmness`, `controls.breath`.
- It ticks at 240 Hz inside, so 30, 60 and 120 frames per second agree to about 2 mm. Jumps
  over 60 m/s count as a cut and start settled; call `reset()` for your own cuts.
- **Cost**: 2 to 3 ms a frame for one person on one CPU core. Use it for the people near the camera.

Stiffness, damping and the ordinary fat and muscle map are marked `GUESS` in `jiggle.rs`: they sit
inside published ranges and are not measured on one person.

Not yet: flesh pressing against flesh, chairs or the ground.

The swing, stretch and softness near rest follow ideas from
[JigglePhysics](https://github.com/naelstrof/JigglePhysics) (MIT); no code was taken.

Film it, without on the left and with on the right:

```
cargo run --release -p foreplay-persona --example persona_jiggle -- OUT run:move=run,kg=84,seed=3,hair=60000
```
