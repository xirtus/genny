# Face controls: put every part of the face where you want it

Everything here goes on top of a finished face, saved presets included. A
control left at 0 changes nothing.

```rust
use foreplay_persona::face_build::FaceBuild;
use foreplay_persona::face_control::{FaceControls, Side};

let mut person = persona_person(&recipe)?;

// Sliders: -1 .. 1 (up to 1.5), both sides or one.
let mut face = FaceControls::default();
face.set("brow_up", 0.5);
face.set_side("mouth_corner", Side::Left, 0.8);
// Points: drag in centimetres (out, up, forward), or pin.
face.drag("nose_tip", Side::Both, [0.0, 0.2, 0.1]);
face.pin("nose_base", Side::Both);
face.apply(&mut person)?;

// The same person with another build.
let own = FaceBuild::of(&recipe);
own.shift_to(&FaceBuild { testosterone: 0.8, age_years: 60.0, ..own }).apply(&mut person)?;
```

`FaceControls` prints and parses as text (`brow_up=0.5,mouth_corner:l=0.8,@nose_base=pin`),
so a face saves as one line. `apply_params` and `apply_eyes` set brow hair, iris
and pupil sizes for the renderer. `controls()` lists every control with its group
and the words for its two ends, `handles()` every point.

Try them: `persona_face_portrait OUT.ppm --pssp FILE --cast Elowen --control
brow_up=1 --build estrogen=0.5,testosterone=0.5,age=40,body_fat=0.3,muscle=1.5`.

## Face Studio

`cargo run --release -p foreplay-face-studio` opens a window to do all of this with
the mouse. It is also in Persona Studio, on the Face tab.

![Face Studio](face-studio.jpg)

- Drag a point to move that part of the face. Hold Shift to pull it out or push it
  in. Alt-click pins a point, double-click lets it go.
- Drag beside the face to turn the head, scroll to zoom.
- *Both sides together* off moves one side alone.
- Pick an expression to see the face move by its own muscles.
- Undo and redo with the buttons or Ctrl/Cmd+Z and Shift+Z.
- Save writes a small text file; `face-studio FILE` or Open brings it back.

It draws a quick picture while something moves and a finished one when it rests.
`foreplay_persona::face_studio` is the same without a window, for other tools:
`FaceDraft` is what is edited, `StudioWorker` draws it on its own thread, and
`Picture::drag` turns a mouse move into a move of a face point.

## Placement controls

The 117 shape sliders of `face_sculpt` work here too, by the same names.

| Group | Control | -1 | +1 |
|---|---|---|---|
| Bones | `skull_width` | narrow | wide |
| Bones | `skull_length` | short | long |
| Bones | `socket_height` | low sockets | tall sockets |
| Bones | `socket_width` | narrow sockets | wide sockets |
| Bones | `socket_rim` | rim back | rim forward |
| Bones | `cheekbone_forward` | flat | forward |
| Bones | `cheekbone_arch` | slim arch | wide arch |
| Bones | `midface_forward` | back | forward |
| Bones | `midface_length` | short | long |
| Bones | `jaw_forward` | back | forward |
| Bones | `jaw_side` | to the right | to the left |
| Bones | `jaw_tilt` | tips right | tips left |
| Bones | `jaw_height` | corner high | corner low |
| Bones | `temple_hollow` | full | hollow |
| Bones | `forehead_round` | flat | round |
| Jaw | `chin_cleft` | smooth | cleft |
| Jaw | `chin_drop` | raised | low |
| Brows | `brow_up` | low | high |
| Brows | `brow_apart` | close | apart |
| Brows | `brow_turn` | tails low | tails high |
| Brows | `brow_inner_up` | inner end low | inner end high |
| Brows | `brow_arch` | straight | arched |
| Brows | `brow_arch_out` | arch inward | arch outward |
| Brows | `brow_tail_up` | tail low | tail high |
| Brows | `brow_long` | short | long |
| Brows | `brow_thick` | fine | bushy |
| Brows | `brow_dense` | sparse | dense |
| Brows | `brow_tail_drop` | level tail | falling tail |
| Eyes | `eye_up` | low | high |
| Eyes | `eye_apart` | close | apart |
| Eyes | `eye_forward` | deep-set | prominent |
| Eyes | `eye_scale` | small | large |
| Eyes | `eye_turn` | outer end low | outer end high |
| Eyes | `eye_long` | short | long |
| Eyes | `upper_lid` | low lid | raised lid |
| Eyes | `lower_lid` | low lid | raised lid |
| Eyes | `lid_peak` | peak inward | peak outward |
| Eyes | `inner_corner_up` | low | high |
| Eyes | `inner_corner_in` | short | to the nose |
| Eyes | `outer_corner_up` | low | high |
| Eyes | `outer_corner_out` | short | to the temple |
| Eyes | `lid_crease` | low crease | high crease |
| Eyes | `lid_fold` | open lid | hooded |
| Eyes | `iris_size` | small iris | large iris |
| Eyes | `pupil_size` | small pupil | large pupil |
| Nose | `nose_up` | low | high |
| Nose | `nose_scale` | small | large |
| Nose | `nose_shift` | to the right | to the left |
| Nose | `nose_bend` | bends right | bends left |
| Lips | `mouth_up` | low | high |
| Lips | `mouth_forward` | back | forward |
| Lips | `mouth_scale` | small | large |
| Lips | `mouth_side` | to the right | to the left |
| Lips | `mouth_tilt` | right side up | left side up |
| Cheeks | `cheek_up` | low | lifted |
| Cheeks | `cheek_hollow` | full | hollow |
| Cheeks | `cheek_dimple` | smooth | dimple |
| Ears | `ear_turn` | tips back | tips forward |
| Ears | `ear_lobe` | short lobe | long lobe |
| Ears | `ear_top` | round | pointed |
| Neck | `neck_up` | low throat | high throat |
| Neck | `adams_apple` | smooth | prominent |

## Points

`crown`, `forehead`, `forehead_side`, `temple`, `glabella`, `brow_inner`, `brow_middle`, `brow_arch`, `brow_tail`, `eye_inner`, `eye_upper`, `eye_lower`, `eye_outer`, `lid_crease`, `under_eye`, `nose_root`, `nose_bridge`, `nose_flank`, `nose_tip`, `nose_wing`, `nose_base`, `nostril`, `cheekbone`, `cheekbone_side`, `cheek_front`, `cheek`, `cheek_low`, `smile_fold`, `lip_top`, `lip_peak`, `lip_side`, `mouth_corner`, `lip_bottom`, `lip_bottom_side`, `chin_crease`, `chin`, `chin_side`, `chin_under`, `jaw_line`, `jaw_middle`, `jaw_corner`, `jaw_back`, `ear_top`, `ear_back`, `ear_lobe`, `ear_front`, `throat`, `neck_side`.

Points off the middle have a left and a right one. `FaceControls::mirrored`
swaps the sides. Pinned points hold still while others are dragged.
`set_humanoit` takes the five Humanoit slider names in their -100 .. 100 range.

## Builds

Half of the way between the average scanned woman and man belongs to each
hormone. On top, testosterone builds the brow ridge, jaw, chin, nose, larynx,
brows and beard; estrogen fills lips and cheeks and keeps the jaw small. Age,
body fat and muscle follow the ranges in `face_range`. A face at its own build
stays exactly as it was. The strengths of the hormones' own effects are tuned by
eye, not measured.

![The same two people with different hormones](face-controls-hormones.jpg)
![The same two people at other ages and weights](face-controls-life.jpg)

## Muscles

`face_tissue` moves each face by its own muscles. The skin is an elastic sheet
over fat, tied to the skull by tissue of a known depth. Solving it backwards from
the scanned expressions gives each muscle's pull; solving it forwards with the
person's own fat, muscle and age gives how *their* face moves.

```rust
use foreplay_persona::face_tissue::FaceTissue;

let tissue = FaceTissue::of_person(&person); // the same every time for a seed
tissue.give(&mut person);                    // once, when the face is finished
tissue.set_face(&mut person, &Expression::Smile.muscles());
```

- The average person gets the scanned shapes back unchanged.
- Smiles come from GNM's scans of people smiling, split into a closed smile, what
  parts the lips and what widens it. Each person has their own mix, their own
  strength on each side, and their own share of eyes, dimples and neck.
- Fat keeps its volume, so pushed-up cheeks bulge.
- Lids close exactly, however wide the eyes are. Smiles narrow each eye by a
  share of its own opening.
- `FaceTissue::depths()` gives tissue depth and fat share per skin vertex.

The tissue depths are rounded typical adult means. How far a pull spreads, how
strengths vary and how often habits occur are set by eye. The solve is linear and
runs once per person (about 0.3 s on one core, so for heroes rather than crowds); playing expressions costs what it did before. People who are
not given a tissue move as they always did.

Try it: `persona_face_portrait ... --cast Elowen --act Smile=0.8 --tissue 5`.

![One smile, different people and different muscles](face-muscles-smiles.jpg)

## At rest

![Four faces with every muscle off, and at rest](face-resting.jpg)

A face with every muscle off is a mask. So everyone starts with a resting face of their own
(`foreplay_people::RestingFace`, the same every time for a person): a trace of a smile, awake eyes, one side a
little ahead of the other. Only muscles move; saved faces and presets keep their shape.

```rust
let mut p = Person::random(7)?;                  // already wears p.resting
let m = p.live_face(&FaceMuscles::default(), t); // blinks, small eye movements, breath at the nose
let m = p.live_face(&Expression::Smile.muscles(), t); // the same under an expression
p.set_face(&FaceMuscles::default());             // every muscle off
```

`live_face` moves the skin. Turn the eyeballs by the `look_side` and `look_up` it returns; `GamePerson::live` in the
island showcase does that, and moves lashes and brows along. `liveliness` turns the movement down to 0. The stronger an
expression, the less of the resting tone stays, and an expression that looks somewhere keeps its own gaze.

In Face Studio, **Natural at rest** switches it off and **Blink and look around** sets it going. The examples
take `persona_face_portrait --rest off` and `persona_face_sweep --idle 0.033 --frames 300`.

## Playing face animation made elsewhere

`face_curves::muscles` turns named animation curves into `FaceMuscles`: the 52
shapes phones record (`mouthSmileLeft`, `jawOpen`) and MetaHuman's rig controls
(`mouthCornerPullL`, with or without `CTRL_expressions_`).

```rust
use foreplay_persona::face_curves::muscles;
use foreplay_persona::people_bridge::HeadActor;

let muscles = muscles(|name| curves.get(name).copied().unwrap_or(0.0));
let mouth_rig = MouthRig::new(&mean_cm).seated(&mean_cm, &calm_head); // teeth fit these lips
let head = actor.pose(&muscles);              // HeadActor: one person's head
let mouth = mouth_rig.pose_tongue(&mean_cm, &head, &muscles);
```

The lids follow `look_side` and `look_up`; whoever draws the eyeballs turns them
(`portrait::Scene::look` does). A tongue put out opens the mouth by itself;
`tongue_side` and `tongue_up` point it, inside the mouth or out.

See every shape on a cast member, one picture each:

`cargo run --release -p foreplay-persona --example persona_face_sweep -- OUT_FOLDER --pssp mhr_lod0_face.pssp --cast Elowen`

`--clip` plays a clip of your own, and `--dna` draws that rig's own head beside
ours in plain clay. Neither comes with this repository.

The lips stay shut until a muscle opens them (`lip_seal`): a pucker, a smirk or
puffed cheeks leave no slit, while a smile with both corners, a raised or lowered
lip or an open jaw part them. `lips_together` holds them shut over an open jaw.

![Smirk, pucker, puffed cheeks, tongue](face-lips.jpg)

Not there yet: the lips cannot stick together in the corners as the mouth opens,
and lip shapes come from the average scan, not
from each person's own.

## Pictures from code

`portrait` draws a finished face with skin, eyes, hair and lights: fill a `Scene`,
pick a `Shot` (view, size, turn, shadows) and call `Scene::draw`. `Shadows::Draft`
is for moving pictures, `Shadows::Fine` for stills.
