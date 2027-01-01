# Ageing

Any adult face of ours can be 18 to 95 years old. `foreplay_persona::aging` changes its shape, grows its wrinkles and
ages its skin. The person stays recognisable, and nobody has to age the average way.

![The same people at different ages](aging.jpg)

```rust
use foreplay_persona::aging::{AgeControls, age_head, creases_of};

let mut age = AgeControls::default();             // natural for the person's own years
age.set("age", 72.0);
age.set("smiles", 1.2);                           // laughed a lot
params.aging = Some(age);                         // AgeControls also prints and parses: age=72,smiles=1.2

age_head(&mut head, &mean_cm, &faces, &rig.eyes, scale, &mut params);  // after every other face control
scene.creases = creases_of(&params, &muscles);    // again whenever the muscles move
```

```sh
cargo run --release -p foreplay-persona --example persona_face_portrait -- out.ppm --pssp assets/persona/mhr_lod0_face.pssp \
    --long --cast Selene --build age=75 --age-preset "outdoor worker"        # or --aging "age=75,frowns=1.2,sun=0"
```

The regular Genny set ages by `age_years` by itself. The caveman pack keeps its old drawn-on lines unless
`FaceParams::aging` is set. For a game person, `age_person` changes the shape once, when they are made.

## Controls

`AGE_CONTROLS` lists all 23 with their range and what both ends look like. What nobody set follows the age.

| Group | Controls |
|---|---|
| Age | `age` |
| Skin | `lines`, `crepe`, `sun`, `spots`, `veins` |
| Shape | `weight`, `sag`, `hollow`, `bone`, `growth` (ears and nose), `lips`, `neck` |
| Eyes and teeth | `eyes`, `teeth` |
| Hair | `grey`, `hairloss` |
| Habits | `smiles`, `frowns`, `raises`, `squints`, `purses`, `pouts` |

`AGE_PRESETS`: natural, gets round, gets thin and lined, keeps their looks, goes bald, sheltered, outdoor worker,
long-time smoker, a life of laughter, a life of worry, lost a lot of weight, full face. A preset multiplies what is
natural for that person, so it works at any age. They mix like characters do:

```rust
let age = AgeControls::mix(&[("gets round", 0.6), ("outdoor worker", 0.4)], &natural);
```

## One person, a whole life

Ageing is not one blend from young to old. Every part has its own path:

- **Weight** goes both ways: baby fat until the early twenties, more weight from about 30 to 60, less after 70. How much
  is the person's own.
- **Nose and ears** only grow, **lips** only thin, and **skin** loosens slowly until 50 and faster after.
- **Past 62** more happens: lids hang over the eyes, the mouth sinks in, the chin comes up, folds get heavy.
- **Hair** goes grey, finer and thinner. A man's temples may go back; a bare crown only comes with `goes bald` or
  `hairloss` above 0.7.
- **Eyes**: smaller pupils, yellower whites, for many a pale ring round the iris. **Teeth**: darker and worn.

`aging::person_at(cast_member, years)` makes the whole game person at that age, face and body: weight, belly, seat, arms
and legs. `Life::stoop` gives their poses the rounder back.

## How wrinkles grow

No line is drawn by hand. Skin folds across the direction it is squeezed, so:

1. Each habit moves the average head by its muscles (`FaceTissue`), and every triangle is measured for how much it
   shortens and which way.
2. Lines are walked across that direction, strongest squeeze first, as far apart as the skin there folds: 2 mm at the lids,
   1 cm on the forehead. Crow's feet, forehead lines, frown lines and lip lines come out by themselves.
3. The years and the person's habits set how deep each line stays at rest. The muscles at work fold the same lines
   deeper, so the crease a smile makes at 25 is the one that stays at 60.

The idea of driving wrinkles by compression is also how Houdini artists (wrinkle deformer over a tissue solve) and
Blender Studio work on films. Theirs is simulated per shot; ours is a formula that any head can use.

## Measured against people

`aging/tests.rs` ages the average woman from 30 to 69 and compares:

| Change, mm | Measured | Ours |
|---|---|---|
| Eye opening, height | -2.6 | -2.3 |
| Eye opening, width | -2.8 | -1.2 |
| Nose width | +4.2 | +2.6 |
| Nose to lip | +2.5 | +2.0 |

Measured: 3D photographs of Korean women, 60-79 against 20-39 ([PMC7875215](https://pmc.ncbi.nlm.nih.gov/articles/PMC7875215)).
Also used: the lips on MRI ([doi](https://doi.org/10.1097/PRS.0000000000005190)), the order in which lines appear in
women and men ([doi](https://doi.org/10.1111/dsu.12377)), and smoking, sun and thinness
([doi](https://doi.org/10.1016/j.jid.2017.04.002)). The spread over the face and the growth between the measured ages
are set by eye.

For great old age, twelve published pairs of portraits of the same person at about 20 and past 100 were measured, with
the distance between the eyes as the ruler. Only the average change was used; no photograph or face is in the engine.

| Change, mm | Twelve people, 22 to 101 | Viggo, 28 to 94 | Selene, 26 to 91 |
|---|---|---|---|
| Chin below the eyes | -3.9 | -3.2 | 0.0 |
| Nose width | +2.2 | +2.6 | +0.3 |
| Nose tip, lower | +3.6 | +1.2 | +2.8 |
| Upper lip | -1.3 | -1.9 | -1.5 |
| Lower lip | -2.6 | -3.9 | -3.9 |
| Eye opening, height | -1.1 | -2.1 | -1.4 |
| Face width | -4.9 | -0.1 | +2.1 |

Our faces still end up a little too wide.

From PubMed: weight over ten years ([doi](https://doi.org/10.1186/s12937-015-0078-0),
[doi](https://doi.org/10.1017/S000711452100012X)), hair loss
([doi](https://doi.org/10.1046/j.1365-2133.2001.04289.x)), the ring round the iris
([doi](https://doi.org/10.3109/09286586.2014.949782)), tooth colour ([doi](https://doi.org/10.1111/idj.12176)), and the
pupil (Winn 1994, PMID 8125724).

## In a game

`CreaseTable` holds one person's wrinkles as a small texture, and `shaders/creases.wgsl` folds them by the muscles that
pull at that moment. The showcase draws its people with it.

## The body

`PersonRecipe::set_life` changes the body's shape. [Jiggle](jiggle.md) follows it: `JiggleControls::slack` is 0 at 30
and about 1 in the eighties. Old flesh is softer, swings further and comes to rest later: on the same 85 kg woman the
belly goes 37 mm after a sudden stop instead of 26, and needs 6 frames more to settle.

## Not yet

- Height loss: about 5 cm in men and 8 cm in women by 80 ([doi](https://doi.org/10.1093/oxfordjournals.aje.a010106)).
  Only the part that comes from the rounder back is there.
- Someone with a build of their own (the characters set) keeps their weight at every age unless `weight` is set.
- Wrinkles come from the average face's muscles; only their number, place along the line and depth are the person's own.
