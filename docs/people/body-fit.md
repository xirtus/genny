# Turn any body model into our sliders

```sh
python3 scripts/people/fit_body.py              # pick a file in a window
python3 scripts/people/fit_body.py body.glb     # or name it (drag it into the terminal)
```

Drop in an adult body model (or a whole folder of them) and get back a **body preset**: our own
procedural body (sex, height, the 20 scan shape components and the 19 `BodyShape` sliders) matched
to the model's shape, a side-by-side picture, a closeness score, anatomical measures and a report of
where our controls can't follow. A few seconds per body on a laptop.

```sh
python3 scripts/people/fit_body.py ~/Scans/      # a whole folder: presets + summary.csv + reach.md
```

![Fit of two bodies: model grey, ours blue, outlines on top](body-fit.jpg)

*Left: an A-pose woman not made with our sliders (random scan body), 0.21 cm average tape
difference. Right: a T-pose man, 0.87 cm. Grey is the model, blue is our fitted body.*

## What you get (in `~/Foreplay Bodies`, or `--out`)
- `NAME.fpbody`: the preset, a dozen numbers in a text file. Nothing of the model is in it.
  Fits are made on the sculpted body (`sculpt = 1`, `measured = 1` in the file). Presets written before
  it have neither line, read as 0, and keep the plain scan body they were fitted on.
- `NAME-compare.png`: model and our body from the front, side and back, and both outlines on top of each other.
- `NAME-report.txt` and `.json`: how the model was stood up, closeness, anatomical measures (model vs ours),
  the difference per body region, sliders that hit their limit, every slider, and a non-breaking
  `physiology` baseline profile (also written standalone as `NAME-physiology.json`).
- `NAME-physiology.json`: baseline `foreplay_physiology::Subject` defaults (`sex`, `height_m`,
  `mass_kg`, `body_fat`, `resting_hr_bpm`, `max_hr_bpm`, `vo2_max_ml_kg_min`, `vo2_max_l_min`,
  `vo2_rest_l_min`, `blood_volume_l`, `haemoglobin_g_dl`, `cardiac_output_rest_l_min`,
  `lung_vital_capacity_l`) plus verified `genny_pelvis_anchors` readiness (`sacrum`, `coccyx`,
  `ilium.{L,R}`, `ischium.{L,R}`, `pubis.{L,R}`, `femur.{L,R}` and all 10 pelvic landmarks).
  `.fpbody` itself stays strictly unchanged and free of physiology or genital geometry.
- For several models: `summary.csv` (one row per body: every measure, gap and slider, ready for
  setting procedural targets and ranges) and `reach.md` (where our controls fall short, per body and
  on average; hand it to the body slider work).

Anatomical measures: height; bust and underbust girth; bust height; breast projection, spacing (peak
to peak), cleavage depth (peaks to the valley between them), upper breast slope and fold height;
waist, hip girth and hip width; buttock projection, buttock height and gluteal fold height; belly
depth; thigh and calf girth; shoulder width.

Use it in a game:

```rust
use foreplay_people::{Person, body_fit::BodyPreset};
let preset = BodyPreset::from_text(&std::fs::read_to_string("Coach.fpbody")?);
let person = preset.person(seed)?;   // face, skin and clothes from the seed
```

## Models it reads
OBJ, glTF, GLB, PLY and STL with plain Python (nothing to install). FBX, DAE, BLEND and USD through
Blender when it is installed (else export glTF first). Any units (m, cm, mm, inches), Y or Z up, any
facing, T-pose, A-pose or arms down, any mesh layout, welded or not.

Options: `--name`, `--sex woman|man|0..1` (default: the fit decides), `--height METRES` (when the
units are odd), `--fat 0.25` (sets the preset's mass, not its shape), `--wrap` (below),
`--keep-head`, `--keep-feet`, `--reach-m M`, `--rounds LIST|N`, `--min-cos C`, `--along-normal A`,
`--face`, `--face-warp`, `--yes`, `--no-open`.

When `--face` and `--wrap` are passed together in a single run, `--face` (and optional
`--face-warp`, writing `NAME.fpfacewarp`) runs first and `--wrap` runs on top of the fitted face
person with `--keep-head` enabled automatically, so the wrap preserves the fitted head/face shape
and no outputs overwrite each other.

Best results: one person, standing, in underwear or sportswear, hair off the shoulders. Clothes and
long hair count as body. Hands and feet are not fitted. The face is read with `--face`.

## The face too (`--face`)
`--face` also reads the model's face into our own 170 face numbers (`crates/foreplay-people/src/face_fit.rs`)
and writes body and face together as `NAME.fpperson`. It needs no marks on the face and any mesh will do.
A face is a likeness: only your own, or with permission. The `.fpbody` stays free of it.

```rust
use foreplay_people::face_fit::Likeness;
let someone = Likeness::from_text(&std::fs::read_to_string("Coach.fpperson")?);
let person = someone.person(seed)?;
```

For a head without a body, call `fit_marked_face` with three or more points, such as the eye corners, nose and chin.

How close: on random faces of our own, cut into another mesh, the skin comes back within 0.13 mm and each
point within 0.6 mm; on two heads an artist sculpted (Blender Studio, CC0), the skin within 0.21 mm. Face shape only: skin
colour, hair, brows, wrinkles and an expression on the model are not read. A stylised face gives the nearest real one.

## Mix people like patches on a synth
![Freya with the nose of one person, the eyes of another and the jaw of a third](mixed-faces.jpg)

```rust
use foreplay_people::face_mix::mix_people;
let new = mix_people("Freya nose=Marisol eyes=Yuna*0.6 jaw=Paloma body=Mina*0.5 skin=Imani*0.3", |name| my_people.get(name))?;
```

The first name gives everything not asked for. Parts: skull, brows, eyes, nose, cheeks, mouth, chin, jaw, ears,
or `face` for all of them; `*0.6` takes 60 %, `*1.5` overdoes it. `body` blends whole bodies, not single parts. Your people are
`.fpperson` files or `ScanPerson::likeness()` of the built-in cast. Nothing is cut and pasted: the mix is the real-looking face
nearest to all wishes, so there are no seams, and a part keeps about 60 to 90 % of what made it special.
To see one: `cargo run --release -p foreplay-persona --example persona_face_portrait -- out.ppm --mix "Freya nose=Marisol"`.

## Wrap: the same body, not just the same measures (`--wrap`)
Sliders match tape measures and outlines to a centimetre or two, but not the surface between them:
the shape of a chest, a stomach or a face is finer than any slider. `--wrap` lays our fitted body onto
the model's skin and keeps the difference as one smooth offset per vertex of our own mesh, in our
rest pose (`crates/foreplay-people/src/body_wrap.rs`):

1. Each shoulder, elbow, hip and knee is turned until that limb's skin lies on the model's.
2. Our skin is pulled onto the model's (closest points both ways, mostly along the surface normal),
   held together by a stiffness that is eased off round by round, and made stiffer wherever the
   skin starts to fold. Hands keep our own shape (nails, creases): the wrist and each finger are turned
   at the knuckle to the model's, then each hand is moved, turned and sized as a whole onto the
   model's hand and blended in at the wrist, so fingers never web together. Skin tucked inside the mouth and behind the ears
   is not matched; between the legs only the broad shape is followed (the skin there is 40 times
   stiffer), so no detail comes across and our body stays smooth. A pull along our own skin's normal
   reaches across gaps that closest points miss, such as an armpit or a thigh gap that sits higher
   than ours. Holes in the model (skin cut away under an add-on piece) are never matched.
   Armpit skin (shared between the upper arm and the trunk) is lifted to the top of the model's
   fold right above it, so a closed, arms-down armpit opens into a slit instead of a web.
3. The offsets are turned back through each vertex's bones into our rest pose and saved as
   `NAME.fpwrap` (110 KB, tenths of a millimetre). `BodyPreset::load` reads it beside `NAME.fpbody`,
   and `preset.person(seed)` adds it on top of the sliders, so the body poses, animates and dresses
   like any other person. `preset.without_wrap()` gives the slider body alone.

To give a wrapped body a face made with our own face tools instead of the model's, build that person
first (scan face, `sculpt_face`, eye shape) and call `body_wrap::wrap_person(&fit, &person,
&WrapOptions { keep_head: true, .. })`. The head then keeps its own shape and only moves and grows as a
whole to where the model's head is; the wrap fades in down the neck, so there is no seam under the jaw.
Add the offsets to that same person. Our own hands are kept the same way by default (`keep_hands`), and
`keep_feet: true` does it for the feet, so toes and nails stay ours.

On a sculpted test model the average gap between the skins drops from about 9 mm to about 1 mm (chest,
stomach, face and back 1 to 2 mm), and the preset rebuilds the wrapped body exactly.

**A wrap is close to a copy of the model's shape.** Only wrap models you made yourself, CC0 models,
or models whose owner lets you; the script asks before it wraps. The `.fpbody` alone stays numbers
only and can be shared without its wrap.

```rust
let preset = BodyPreset::load(Path::new("Coach.fpbody"))?;   // with Coach.fpwrap if there
let person = preset.person(seed)?;
```

One such body is built in: `BodyPreset::athletic_man().person(seed)` is a lean, muscular man (from a CC0
sculpt), with a different face for every seed.

## Rules
- **Adults only.** The tool says so and asks before it runs; results stay inside our adult range.
- Use models you made yourself, CC0 models, or models you have permission to use.
- The model never leaves your computer: it is read by the script, handed to the fitter in a
  temporary file that is deleted afterwards, and no vertex, triangle or texture goes into the preset.
  Our body stays smooth: detail between the legs is never measured or copied.

## How it works (`crates/foreplay-people/src/body_fit.rs`)
1. **Stand it up** (`align`): up is the axis the skin spreads along most (area-weighted, so a T-pose
   as wide as it is tall still reads right), feet are the wider end, units are whichever of m/cm/mm/in
   gives an adult height, the torso's wide axis is left-right, and the toes say which way is front
   (the hips when there are no feet).
2. **Measure** (`Profile`): 64 horizontal slices from ankles to chin. In each: the girth (convex
   hull, as a tape reads) of every piece and of the torso, the torso's width, the side reach, and the
   front and back outline in 7 columns across the body (middle line, each breast's inner slope, peak
   and outer side; each buttock the same way), and two gaps per side: from the middle line to the
   first skin (between the thighs) and the widest gap further out (between arm and chest). The gaps
   change smoothly where legs or arms join the trunk, so the fit can follow a thigh gap or a clear
   armpit.
3. **Match the pose**: arm and leg angles are read off the model, and our body is posed the same.
   The fit then also moves the feet (pointed, as for heels), the arms (swung back or forward) and
   the head and neck (tipped forward or back), and the head size.
4. **Fit**: the best plain scan body over sex and a build range from BMI 13.5 to 52 (about 90 to
   300 lb at average heights), then Gauss-Newton with Levenberg damping over the 20 scan shape
   components, the 19 sliders and the body details below (bodies built in parallel), Huber loss at 3 cm so one bad slice (a
   hand on a hip) can't pull the fit, and a small pull to 0 so shapes the tape can't see stay put.
   Sliders are held to +-4, scan components to +-6.

### Body details (`BodyDetail`, centimetres)
Shapes whole-body scans smooth away, set straight in centimetres after the sliders (and smoothed, so
nothing stacks into a ridge): `thigh_gap_cm`, `buttock_cleft_cm`, `gluteal_fold_cm` (fold sits
lower), `armpit_cm` (chest hollow under the arm), `waist_pinch_cm` (sides only),
`breast_spacing_cm`, `breast_roundness_cm` (round upper curve), `breast_fold_cm` (crease under the
breast, set by hand) and `navel_cm` (every body now has a navel, 0.6 cm deep; this adds to it). They
are in `.fpbody` files by name. The slider fields themselves are smoothed too, so overlapping bust,
bust lift and chest sliders no longer leave creases.

Our own extreme bodies, fitted (average difference, cm): 45 kg / 1.78 m woman 0.19, 120 kg / 1.62 m
woman 0.79, 135 kg / 1.75 m man 0.26, full-busted woman 0.24, lean man 0.28.

Checks: `cargo test --release -p foreplay-people body_fit -- --include-ignored` (Z-up centimetre
model facing X stands up right; a scrambled A-pose triangle soup of a known body is followed within
0.4 cm and its preset rebuilds the same body).

Gaps: muscle/flesh layers (`PersonRecipe.layers`) are fitted once they are on master; no head or
face fit yet; a sitting or strongly posed model needs a standing one; arms resting against the chest
can shift the bust tape by about 2 cm.
