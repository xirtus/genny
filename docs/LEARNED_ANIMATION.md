# Instinct, our procedural animation system

Its home is [xirtus/instinct](https://github.com/xirtus/instinct); until the code moves there it is
the crate `foreplay-motion`, plugin `learned-motion`. It has two halves:

* **Body Language**: how a body moves and shows its state, within what its joints find easy. Today:
  gait, stance, breathing at rest, fighting, swimming, stumbling and the sense of strain
  (`own`, `combat`, `swim`, `runout`, `comfort`). Planned: tiredness, fear and mood in every move.
* **Muscle Memory**: what it has learned from many moves. Today: how spine, shoulders, elbows and
  knees go with hands, feet and head (`instinct`, trained by [Rehearsal](REHEARSAL.md)). Planned:
  how muscles flex with the work, and timing.


Goal: characters that walk, turn, start, stop and react like people, learned
from the motion we have, running live in Foreplay on every body Genny makes.

## What exists already

* `foreplay-core`: two-bone and FABRIK IK, a `PoseSearchDatabase`, the Bollo
  inertializer, phase-synced blend spaces, stride / orientation warping,
  slope foot planting, a Fourier crowd gait, an LQR balance controller.
  The showcase hero (`play/hero/motion.rs`) uses the inertializer, phase sync
  and foot planting on baked clips, and `foreplay-player` uses the
  procedural clip crafter. Nothing calls the pose search.
* `foreplay-people::Motion`: hand-tuned idle / walk / run curves on Genny's
  skeleton. No turns, starts or stops; the game slides and rotates the body.
* No motion clips in the repo, and nothing that learns from data yet.

## What others do (December 2026)

| Who | What | Limits |
|---|---|---|
| Unreal 5.7 | Motion Matching (Pose Search) + Choosers, Game Animation Sample (500+ clips, plus a new set of 400 in 5.7), Mover, foot placement rig node | Search over a hand-captured database; quality = size of the capture; Epic's clips are Unreal-only |
| Houdini 21 | KineFX, APEX rigs, Autorig Builder, motion mixer, animation catalog, muscles | Offline rigging and editing; its feature page lists no motion matching or learned locomotion |
| Research | Learned Motion Matching (Ubisoft 2020), DeepPhase phase manifolds (2022), physics tracking (DeepMimic, AMP/ASE, PHC, MaskedMimic), text-to-motion diffusion (NVIDIA Kimodo 2026) | Each solves one part; most datasets are research-only |

We found no single product that has all of these: motion chosen from data, a
small learned model, physical weight, any body shape and an open licence.
That combination is the aim.

## Design (stages)

1. **Motion matching on our own database** (done, crate `foreplay-motion`).
   Every frame of every clip becomes a feature row (feet, hips velocity, the
   next second of path and heading), plus mirrored copies. The game's wish
   becomes a predicted path through critically damped springs. Every 0.1 s
   the matcher jumps to the frame that best fits path and feet; jumps are
   hidden by inertialization (offsets that decay, no cross-fade), planted
   feet are pinned by two-bone IK. The game can
   gate clips by gait, so a walk is never served by a slow jog.
   This stage picks and blends examples; it has no neural network yet.
2. **Learned and compact**: train small networks (decompressor, stepper,
   projector, as in Learned Motion Matching) plus a phase manifold so poses
   between clips are invented rather than copied; a few hundred KB per
   character, CPU only. Trainer written in Rust.
3. **Any body** (first part done): drive Genny's skeleton, then correct per body
   (leg length, hip width, mass from Genny's tissue) with IK and stride
   warping, so a tall heavy person and a small light one move differently
   from the same model.
4. **Weight and reaction**: the active ragdoll (`KoopmanLqrBalance`) tracks the
   kinematic pose, so slopes, pushes, carrying and stumbles come from physics.
5. **Style and our own data**: style vectors (tired, confident, cautious,
   sexy, old), learned from data we may train on, plus motion that our own
   tools generate. Train on what our Rust produces.

## Data rules

* Never commit third-party motion files to a repo. Examples take a folder
  path; pack files stay on the owner's machine.
* Train only on data whose licence allows it: our own motion, packs bought
  for any engine whose licence does not forbid AI use, open data such as
  100STYLE (CC BY 4.0) and CMU (free for any use). Unreal-only content
  (Epic's samples) is study material: measure it, never train on it.

## Try it

```
cargo run --release -p foreplay-motion --example clip_study -- BVH_DIR > study.tsv
cargo run --release -p foreplay-motion --example walk_turn_stop -- BVH_DIR OUT_DIR
cargo run --release -p foreplay-motion --example walk_turn_stop -- own OUT_DIR
```

`clip_study` prints speed, cadence, stride, contact share, the source's own
foot skate, hip bob and sway, turn rate and arm swing for each clip.
`walk_turn_stop` runs the same wish script through the looping-clip baseline
and the matcher, writes side-by-side frames and `metrics.json`.

## Stage 1: what the numbers mean, and what is missing

`skate` is the horizontal slide of a foot the source clip marks as planted,
`pop` the 99th percentile change of joint speed, `lag` the distance between
the body and where the game's springs put it. The baseline has zero lag by
construction: the game drags the body, which is why its feet slide.

The baseline is a looping-clip controller built on the same clips and
skeleton. It stands in for how `foreplay-people` moves today; it is not that
code.

### Grown clips (`grow.rs`)

Recorded sets rarely hold every start and turn, and a matcher can only pick
what is there. `Gait::grow` makes them from one steady gait: it plans a new
path, sets footprints where that path needs them, moves each foot from print
to print with the recorded swing, leans the body into the turn, lets the head
lead, and joins body and feet with leg IK. A short run is first looped from
its best stride. One walk and one run give 66 clips (starts in nine
directions, turns up to 180 degrees on either foot, bends, stops, slow and
fast), 132 with mirrors. Grown clips belong to the clip they grew from: same
licence, never committed.

Grown starts, stops and turns carry a small extra cost in the search
(`Database::prefer_steady`): the first second of a stop looks just like a
steady walk, and without the cost a long walk keeps slipping into one.

### Our own motion (`own.rs`)

`own::database(&Style)` needs no motion files: a stand, a walk and a run
written as footsteps (heel strike, flat, roll over the ball, swing), hips
riding over them, spine, arms and head answering, then grown into starts,
stops and turns. `Style` sets pace, bounce, hip sway, arm swing, lean and more;
default, relaxed, confident and tired are ready made. A library builds in
under 0.1 s and is shared by any number of people. The numbers are hand-set,
not fitted to anyone's clips, so this motion is free to ship.

Side steps and backing up (`own::strafe`, clips named `*strafe*`) come every
45 degrees at walking and running speeds, with starts and stops of their own
(`own::strafe_burst`). The chest keeps the heading while the hips turn half
way towards the travel, so knees and feet never point more than 45 degrees off
it; backward steps land toe first. `Matcher::follow` uses them when the body
goes some other way than it faces without turning towards it, and only then
searches them, so people who just walk pay nothing extra.

Turning on the spot (`own::turn`, clips `spin_*`) is stepping round, at rates
from 1.2 to 5.5 rad/s, chest ahead of the hips. `Matcher::follow` looks a little
ahead along the turn, so a quick look round is caught up with in about a third
of a second and a slow one takes small steps.

### In a game

```rust
let library = MotionLibrary::own(&Style::confident()); // once, on a worker
let mut mover = Mover::new(&library, &person, pos, yaw).unwrap();
// every frame, after the game moved the person:
mover.follow(pos, yaw, velocity, dt);
let skin = person.pose(&mover.pose(ground_height))?;
```

The island's passers-by (`foreplay-showcase`, plugin `persona-people`) use it.

The player does too (plugin `learned-motion`, `Hero::use_learned_motion`):
`play/hero/learned.rs` puts the motion on the 30-joint hero rig for standing,
turning on the spot, walking, running and sprinting in any direction; climbing,
swimming, boards and weapons keep their own poses on top or instead. Feet follow slopes and
steps.

Jumps (`play/hero/jump.rs`) push off the foot that stood last, carry the other
knee, and reach for the ground when it is about 0.3 s away; standing jumps use
both feet and the arms. Running on starts with the foot that came down. The
knees give by how hard the landing was, over feet that stay where they are.

Imported bodies take the pose through their usual retarget; `Grounding` then
puts the ball of each foot where the motion has it (`GroundIn::feet`), since
other leg proportions alone make planted feet slide (27 cm/s on the Meshy hero,
5 with it).

With plugin `persona-people` the player is a Genny person
(`play/hero/person.rs`, `Hero::use_person`, who it is: `people::PLAYER`). The
hero rig is built to the person's height, legs, arms and shoulders and keeps
doing every move, on foot or not; `BodyDriver::copy` hands its pose over
without a floor, so it holds on slopes, in the water and in the air. The balls
of the feet land where the rig's do, and so do the wrists while the hands hold
something. Eyes, brows, lashes and hair (`play/people.rs`) ride on the skull.

When a planted foot can no longer reach its print (a hard turn, a stop from a
sprint), it takes a quick step to the new one instead of dragging. Between two
frames of the 30 Hz motion the ball of the foot is put on the line between
them (blending joint angles alone leaves it a few millimetres off, a flutter
at 60 Hz), and legs ease into full reach instead of snapping straight.

### Any body (`body.rs`)

`BodyDriver` puts the pose on another skeleton each frame. `GENNY` maps it to
`foreplay-anatomy`, so every `foreplay-people` person can be driven: joint
turns are copied from T-pose to T-pose, vertebrae share the bend, ankles go
exactly to the motion's pinned feet, and soles stay on the floor. A trailing
foot that stands too far back comes up on its ball before the hips drop. Scale the
database by `leg_ratio` first, so strides fit the person. Genny people's toes
now bend at the ball of the foot, so heels can lift.

### Fighting (`combat.rs`)

No clips. `combat::Move::new(blow, arms, target, left_leads, feet)` writes one move for the
enemy who is there and the feet as they stand: jab, cross, hook, uppercut, overhand, knee,
front, round and side kick, cuts at any angle, thrusts, blocks, slips, ducks, dodges and being
hit from any side. `Move::at` gives the pose at any moment, `Move::place` how far the body has
gone, `Move::beat` ties it to a game's wind-up, active and recovery frames.

- The blow is tried and corrected until the fist, foot or edge lands on the target.
- Power runs from the hips to the chest to the hand; feet step or turn on the ball, and stand
  otherwise. The body travels as far as its feet carry it, instead of being pushed.
- A sword is aimed, then the arm is solved for it: edge along the cut, second hand on the grip
  of a great sword, wrist and forearm inside their range.

In the showcase `play/combat/fight.rs` picks the blow and the target and keeps time with the
melee rules (hit-stop included); `play/hero/fight.rs` puts it on the hero. All 8 `Arms` variants
are wired end to end: `Fists`, `Blade`, `Great`, `Dual` (paired 0.75 m blades with off-hand
cross-slashes, twin thrusts and crossed-blade guard), `Staff` (quarterstaff with spaced 0.22 m two-hand grip), `Spear` (1.00 m tip reach, wide 0.22 m
two-hand grip and deep lunging thrusts),
`Dagger` (0.30 m close-quarters blade with snappy arcs), and `Hatchet` (0.50 m head-heavy axe with
high wind-ups and heavy chops). `Blow::Hurt` scales recoil, spine/head whip, guard-break flail,
hip drop and stagger step across three impact height zones (head snap, gut fold, low-leg buckle)
and `power` (`0..1`).

Weapons also chain: `Move::after(&last, t, blow, target, turn, feet)` starts the next cut from
where the last one left body, blade(s) and feet, so nothing goes back to the guard in between.
`Blow::Spin` goes once round on the front foot and `Blow::Leap` comes down on someone further away.
In the showcase the light chain flows, the second heavy blow is the spin, and two-handed weapons'
first heavy one is the leap when the target is far. Stills:
`--example instinct_shots -- OUT cuts|sword|dual|staff|spear|dagger|hatchet|hurt 2000 near`.
How they compare with recorded weapon work: `--swings`, see [REHEARSAL.md](REHEARSAL.md).

| checked over 1,206 variants and 336 pairs of cuts | |
|---|---|
| lands within | 15 cm at worst, most cuts 2 cm, punches 7 cm |
| standing foot slides | under 3 cm/s |
| hand or foot peak speed | punches from 9 m/s, round kick from 12, blades from 15 |

Enemies are Persona people with the same moves (`play/combat/people.rs`). Limbs are planned over
the whole move inside what joints allow (`limbs.rs`), so hips and shoulders never spin round.

Missing: throws, ground fighting and shields.

### Holding things (`foreplay_people::grip`)

`Hands::take` puts any handle in one or both hands. The hand is measured from the drawn skin, the
handle is laid on the palm, and every finger joint and the thumb bend until the skin touches. A
tool only lists its handles (`Handle::stick`, `facing`, `sliding`) and where it is (`Place::InHand`
follows the hand, `Place::At` pulls the hands to it). Checked on three people for handles 22 to
60 mm thick: fingers within 1 mm. In the showcase the sword, great sword, rifle and pistol use it.

### Two people together (`duo.rs`, `foreplay_people::together`)

Wave, handshake, hug, hold hands, talk and argue, without clips. `Partner::new`
measures a person's shoulders, arms, palms and the skin of trunk and head;
`Duo::new(kind, builds, seed)` fits the move to the two; `Duo::at(seconds, ..)`
gives both bodies and `Partner::pose` puts them on the people. Hands go to a
place on the other's skin, not to a joint angle, so any two people fit. Either
can leave early (`Duo::leave`), and `join_hands` joins the hands of two who
walk.

Fitting a hug takes 0.04 to 0.2 s: make it on a worker thread as two people
walk up to each other. The rest is quick. On real people the palms lie on the
other's back or hand to within about 2 cm (3 cm at worst in our test). Still
missing: chests and clothes do not give way, and nobody's face changes yet.

```
cargo run --release -p foreplay-showcase --example together_stills -- OUT_DIR hug Dorian Alma 1.4
```

### Joints that never break (`joints.rs`)

Whatever asks for a pose (a clip, a foot lock, a slope, a skateboard), `BodyDriver` keeps the
ankles and toes of every person it drives inside human limits, as its last step. The limits
are soft: free over the everyday range, then stiffer up to 46° up, 52° down, 33° to the side
and 38° round. Past them the foot tips about its ball: the heel comes up, the toes stay flat
and the foot does not slide. Knees fold no further than flesh lets them.

`joints::limit(joint, left, turn)` gives the same for any pose: rotation in, rotation out, for
neck, shoulder, elbow, wrist, hip, knee, ankle and toes. `BodyDriver::ankles` and
`Mover::ankles` say how far the ankles are bent, and `Ankle::is_human` checks it in tests.

Arms and legs run through the same limits before feet and held hands are placed
(`joints::hold_arm`, `hold_leg`): the further a joint is pushed the wrong way, the less it
follows, and a hand turned too far takes its forearm along.

Skin follows with dual quaternions (`foreplay_anatomy::skinning`), so a high kick or a bent elbow
no longer folds the way plain blending does.

Worst ankle bend over 14 s of standing, walking, turning, running, sprinting and stopping, on
eight people and styles (`cargo test -p foreplay-people --test people -- --nocapture`):

| | up | down | sideways | round | planted slide |
|---|---|---|---|---|---|
| before | 86° | 78° | 105° | 108° | 2.1 to 3.2 cm/s |
| with the limits | 45° | 50° | 33° | 38° | 2.2 to 3.3 cm/s |

### A body with a sense of pain (`comfort.rs`)

Every joint has a `Rule`: where it rests, how far it goes at ease, how far it goes at all, how
stiff it is, and how a neighbour opens it up (an arm raised to the side turns further). Inside its
ease a joint costs nothing. Past it, the cost climbs faster the further it goes, so a limb is held
back softly and never hits a wall.

`Body::reach` shares one reach over a whole chain. When a hand is pulled behind the back, the
collarbone, chest and hips turn a little each until no joint hurts more than it must; a high kick
tilts the hips and leans the chest away. An easy pose is not touched at all. The answer depends
only on the pose it is given, so nothing jumps from frame to frame.

The rules are data and `Body::new` takes any skeleton: `Body::human` is ours, a camel or a robot
arm brings its own table. `BodyDriver` uses it for every person; `Body::pain` says how strained a
joint is. To see it, the arm or leg alone on the left and the whole body on the right:
`cargo run --release -p foreplay-showcase --example comfort_pull -- OUT_DIR behind|low|kick`.

### Instinct (`instinct.rs`)

A small network that is told where hips, hands, feet and head are and answers with the spine,
collar bones, elbows and knees that go with them. `Instinct::fill` does both steps: ask it, then
bring hands and feet exactly to their places. It is trained from a folder of animations by
`foreplay-rehearsal`, see [REHEARSAL.md](REHEARSAL.md).

In play, `Instinct::advise` gives our own punches, blade moves and swimming strokes half of what
it says; hands, feet and hips stay where the move planned them. Great swords do without: two
hands on one grip leave the arms no choice. No trained file ships. The game looks for one in
`assets-local/instinct.bin`, or where `FOREPLAY_INSTINCT` says, and moves as before without it.

### Running it out (`runout.rs`)

When whatever carried a person stops (a board at a curb, a jump off a cart, a shove), hand the
pose and the speed to `runout::Runout::new(&skeleton, &globals, velocity)`, call `step(dt, &ground)`
and draw `pose()`. The body turns to where it is going, puts one foot after the other under
itself, steps up over edges, brakes, and ends standing with both feet down. No clips; any
floor height function works. Skateboarders use it when the board hits something
(`skate_film still OUT 1280 pad-hit SECONDS..`).

### Measured on a Genny person

Same 19 s wish script, same 28 recorded clips (with mirrors), slide measured
at the person's ankles:

| | looping clips | matcher, recorded clips | matcher + grown clips |
|---|---|---|---|
| planted-foot slide, cm/s | 33.8 | 13.9 | 5.2 |
| planted frames that slide over 1 cm | 27 % | 12 % | 5 % |
| mean lag behind the wish, cm | 0 (by construction) | 20 | 15 |

Search takes about 0.4 ms (18,132 rows, brute force) every third frame; a
tree or the learned stage 2 is needed before crowds use it.

Missing: slopes and stairs for the passers-by, motion that differs by mass and age.

## Swimming

`foreplay_motion::swim` makes front crawl, breaststroke, swimming under water,
treading water and a flutter kick from paths of the hands and feet; no clips.
`Swimmer::at(stroke, phase, climb, &mut moment)` gives any moment, `metres` and
`seconds` how far and how long one loop goes. Its tests hold every joint inside
the easy range of `comfort`, let no joint jump, and check that a crawler
breathes above the water. In the showcase `play/hero/swimming.rs` picks the
stroke by speed and fades between them. Look at it with
`cargo run --release -p foreplay-showcase --example swim_stills -- OUT_DIR 2.6`
(or `1.4`, `still`, `dive`).
