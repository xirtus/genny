# Physiology (`foreplay-physiology`)

A whole-body model of the circulation, the blood gases, breathing and muscle
effort. It exists to be right about the body, not to be cheap: it is a study
and teaching model, and it is **not a medical device and not for diagnosis,
treatment or any clinical decision**. Nothing in it is tuned to make a game
feel good.

It is a **separate plugin with its own licence**, `GPL-3.0-only`, so it sits
with the studio and tooling crates and games do not link it. Games keep using
`foreplay-skin`'s cheap `Vitals`. This crate can drive those same `Vitals` when
you want the real thing behind them (`skin` feature, on by default).

```
cargo test -p foreplay-physiology                              # the checks below
cargo test --release -p foreplay-physiology --features people  # and on a real person
cargo run --release -p foreplay-physiology --example physiology_log
```

The example prints every number beside the published value it is checked
against, at rest, standing, on a bike, after blood loss, at altitude and
holding the breath, plus the endurance table.

## What it models

| Part | What it does |
| --- | --- |
| `Subject` | Who the body belongs to: mass, height, body fat, sex, age, fitness, haemoglobin. Everything else follows from it: body surface, blood volume, VO2 max, resting and maximal heart rate, lung volume. `Subject::trained_man()` is the rider in Mortensen 2008. |
| `Circulation` | A closed loop with pressures and volumes, not a heart-rate curve. Mean arterial pressure comes out of `CVP + output / conductance`; the heart fills off a Frank–Starling curve from the central venous pressure; eight vascular beds each open and close on their own; the baroreflex and the filling reflex set nerve traffic, heart rate, contractility and venous tone; blood pools in the legs on standing and the muscle pump sends it back. Blood loss is compensated and then, past about a third of the blood, gives way. |
| `gas` | Severinghaus's oxygen dissociation curve with the Bohr shift, carbon dioxide content with the Haldane effect, Henderson–Hasselbalch for pH, the alveolar gas equation, and a lung gas store that both gases pass through. |
| `Breathing` | Alveolar ventilation aimed at a carbon dioxide set point that acidosis and low oxygen both pull down, plus a feed-forward lift from effort. Tidal volume grows before rate does. Holding the breath builds an urge from carbon dioxide, from falling oxygen and from the diaphragm being held still, and the breakpoint is where the urge wins. |
| `Fatigue` | A three-compartment muscle model (active, tired, resting) per joint group, with the published call-up and recovery rates, so holding an effort gives out on the measured endurance curve and comes back with rest. |
| `Physiology` | The loop that ties them together: oxygen demand per bed, the shortfall when flow cannot meet it, oxygen debt and its repayment, lactate production and clearance with its buffering, bicarbonate, core temperature, fuel. |

`Activity` says what the body is being asked to do: `rest()`, `standing()`,
`run(speed)`, `cycle(share)`, `work(share)`, `at_intensity(&who, share)`,
`at_altitude(m)`, plus blood loss, fluid, fear and breath holding. Call
`advance(seconds, &activity)`; it takes 0.1 s substeps itself, and the answer
does not depend on how big a step you hand it.

## How it connects to the body

The model only produces numbers. Where those numbers go:

```
pose  ->  InnerRig / MuscleRig  ->  Jiggle  ->  living skin  ->  draw
             ^ effort in, tension out (FlexingBody)      ^ LivingBody
```

* **Heartbeat and breath.** `Physiology::motion()` gives `pulse` (the beat
  shape through the cardiac cycle), `breath` (air in the lungs, 0..1),
  `tremor` and `tremor_hz` (the shake of tired muscle; shivering stays with
  `Vitals`), `pump`
  (muscle still full of blood after work) and `pant`. The names match
  `foreplay_skin::BodyMotion`, but it is a separate type with two more fields,
  so copy the values across.
* **Veins, flush, sweat.** With the `skin` feature, `LivingBody` runs this
  model and `foreplay_skin::Vitals` together: the skin gets its drive from
  this model's oxygen use, its heart rate, ventilation and oxygen use are
  replaced by this model's own, and the water the skin loses as sweat is taken
  back out of the blood volume here, so a long hot run really does empty the
  circulation. `LivingBody::look(region)` gives flush, surface water and vein
  filling for a region.
* **Muscle flexing (Jiggle).** With the `people` feature (off by default),
  `people::FlexingBody::step` takes a person, their `MuscleRig`, a pose, any
  flexing on purpose and any load. It reads what each muscle is asked for,
  tires it, and returns the rig's `Bulge` with the tension each muscle can
  still hold. Pass that `tension` to `JiggleDrive`. On an 85 kg man shaken up
  and down, thigh flesh swings 1.46 mm slack, 0.41 mm tensed and 0.87 mm after
  three minutes of holding; his belly swings the same throughout. A flex on
  purpose fades as its muscle tires, and so does its bulge. Left and
  right tire together, and the pose itself does not sag. Do not use
  `JiggleControls::firmness` for this: it stiffens fat too.

Nothing here moves a vertex, draws anything or owns a pose.

## Checked against

`tests/reference.rs` checks these cases against ranges, some of them wide, so
a passing test means "in the right region", not "equal to the paper". The
model was also tuned on these same cases (the 15 beats at 3842 m and the
rider's top oxygen uptake are set, not predicted); none was held back as a blind test.

| Case | Source |
| --- | --- |
| Resting pressures, output, gases, and how the blood is shared between organs | Joyner & Casey 2015, [10.1152/physrev.00035.2013](https://doi.org/10.1152/physrev.00035.2013) |
| A trained man riding from rest to all out: heart rate, stroke volume, output, pressure, oxygen uptake, ventilation, extraction, lactate, pH | Mortensen et al. 2008, [10.1113/jphysiol.2007.149401](https://doi.org/10.1113/jphysiol.2007.149401) |
| One litre of blood withdrawn: filling pressure down, stroke volume down a fifth, heart rate up, pressure held | Cooke et al. 2015, [10.1152/japplphysiol.00106.2015](https://doi.org/10.1152/japplphysiol.00106.2015) |
| Past about a third of the blood: the defence gives way, the pressure falls, the heart slows | Schiller, Howard & Convertino 2017, [10.1177/1535370217694099](https://doi.org/10.1177/1535370217694099) |
| Extreme altitude: arterial oxygen 28 mmHg, carbon dioxide 11 mmHg, alkalosis | Sutton et al. 1988 (Everest II), [10.1152/jappl.1988.64.4.1309](https://doi.org/10.1152/jappl.1988.64.4.1309) |
| Breath holding: the breakpoint, and what breathing oxygen first does to it | Parkes 2006, [10.1113/expphysiol.2005.031625](https://doi.org/10.1113/expphysiol.2005.031625) |
| Muscle giving out: the rates | Frey-Law et al. 2012, [10.1016/j.jbiomech.2012.04.018](https://doi.org/10.1016/j.jbiomech.2012.04.018) |
| Muscle giving out: endurance per joint group at 20–80 % of what it can hold | Frey Law & Avin 2010, [10.1080/00140130903389068](https://doi.org/10.1080/00140130903389068) |
| The lumped-circulation approach itself | Heldt et al. 2002, [10.1152/japplphysiol.00241.2001](https://doi.org/10.1152/japplphysiol.00241.2001) |

Where it misses, from the example's output:

* **Hard holds give out too soon.** At 80 % effort the endurance times are 11 to
  46 % short for every group but elbow (grip 26 s against 48 s, knee 17 against
  29). This follows from the published rates themselves, which we keep as they
  are. At 20 to 60 % most are within a quarter; the worst is elbow at 60 %.
* **Gut and kidney flow** fall to about 35 % of rest in all-out work; about
  25 % is reported.

## Tried on exercises

A fit man of 74 kg and 1.70 m, each exercise from rested until one muscle group
could no longer give what the pose needs at that pace. Repetitions take 3 s, the
push-up 2.4 s.

| Exercise | Lasted | What gave out |
| --- | --- | --- |
| Curls, 14 kg in each hand | 26 | biceps |
| Push-ups | 35 | triceps |
| Sit-ups | 62 | stomach |
| Warrior pose | 4 min 40 s | front of the thigh |
| Chair pose | 4 min 45 s | front of the thigh |
| Boat pose | 6 min 40 s | front of the hip |
| Locust pose | 6 min 35 s | buttocks |
| Downward dog | over 10 min | nothing |

The strength of his elbows and trunk is set to measured men (see
[inner-body.md](inner-body.md)); the counts themselves come out of the model.
Only the curls have something to be held against: 14 kg is 63 % of what his
elbow can hold, and people manage about 15 repetitions at 70 % of the most they
can lift once, and more at lighter weights (269 studies, Nuzzo et al. 2024,
[10.1007/s40279-023-01937-7](https://doi.org/10.1007/s40279-023-01937-7)). So 26 is
on the high side. The long holds were not compared with anyone and are probably
too long: discomfort, balance and sore wrists end them sooner in real life.
Momentum is left out.

## Regional & Pelvis Anatomy Plugin Contract

External regional physiology and anatomy plugins (for example an external
**`genny-pelvis`** crate) attach to `Physiology` through the mesh-free
`foreplay_physiology::plugin` contract without editing core organ loops or
drifting any published reference benchmark.

### Licence Boundary

`foreplay-physiology` is **`GPL-3.0-only`**. External plugins that depend on
it (such as `genny-pelvis` in `https://github.com/xirtus/genny`) must likewise
be **`GPL-3.0-only`**. Permissive crates (`foreplay-skin`, `foreplay-anatomy`,
`foreplay-people`) never depend on `foreplay-physiology` or any pelvis plugin;
coupling only flows inward from the GPL-3.0-only layer.

### Types & Entry Points

| Item | Role |
| --- | --- |
| `PhysiologySnapshot` | Read-only state handed to every plugin per substep (`who`, `map_mmhg`, `cvp_mmhg`, `heart_bpm`, `cardiac_output_l_min`, `blood_volume_l`, `sympathetic`, `vagal`, `core_c`, `sao2`, `paco2_mmhg`, `lactate_mmol`, `ph`, `trunk_effort`, `trunk_capacity`, `hip_effort`, `hip_capacity`, `upright`, `fear`). Note: `vagal` is derived as `1.0 - sympathetic`; `hip_effort`/`hip_capacity` read `Group::Knee` (which covers `glutes`, `hip_flexors`, and `adductors` in `people::joint_of`); `blood_volume_l` is effective central blood volume after subtracting currently pooled blood. |
| `OrganCoupling` | Sanitized return struct fed back into the closed loop each substep: `extra_flow_l_min` (`0.0..=2.0`, routed into `Bed::Other` demand/conductance), `pooled_blood_l` (`0.0..=0.5`, transient venous sequestration subtracted via `Circulation::add_fluid` without counting as blood loss and returned exactly when pooling drops), `extra_vo2_l_min` (`0.0..=2.0`, routed into `Bed::Other` before the `VO2max` ceiling), `sympathetic_delta` (`-1.0..=1.0`), `vagal_delta` (`-1.0..=1.0`), `ventilation_drive` (`0.0..=2.0`), and `pelvic_floor_effort` (`0.0..=1.0`, coupled into `Group::Trunk` fatigue/bracing). Non-finite values sanitize to `0.0`. |
| `PelvicTissueDrive` | Mesh-free output bundle for `genny-tissue`, `foreplay-people::Jiggle`, and `foreplay-skin` shaders: `perfusion`, `engorgement`, `compliance_scale` (`> 0.0`, default `1.0`), `moisture`, `temp_delta_c`, `color_shift`, `pelvic_floor_tone`. |
| `RegionalPlugin` | Trait with `id(&self) -> &'static str`, `step(&mut self, dt: f32, snap: &PhysiologySnapshot) -> OrganCoupling`, and default `tissue_drive(&self) -> Option<PelvicTissueDrive>`. |
| `Physiology::advance_with_plugins` | Steps all plugins per 0.1 s substep, applies pooled volume deltas, routes coupling through `Circulation::step_with_coupling` and `Breathing::step_with_drive`, and returns the first sanitized `PelvicTissueDrive`. `Physiology::advance()` stays behavior-identical. |
| `LivingBody::step_with_plugins` | `skin` feature wrapper forwarding plugins into `Physiology::advance_with_plugins`. |
| `people::FlexingBody::step_with_plugins` | `people` feature wrapper forwarding plugins into `Physiology::advance_with_plugins` and returning `(Bulge, Option<PelvicTissueDrive>)`. |

### Verified `foreplay-anatomy` Pelvic Anchors

Verified directly against `crates/foreplay-anatomy/src/skeleton.rs` and
`crates/foreplay-anatomy/src/landmarks.rs`:

* **Bones (exact bone names):**
  * Axial: `sacrum`, `coccyx`
  * Bilateral (`.L` / `.R` suffix): `ilium.L`, `ilium.R`, `ischium.L`,
    `ischium.R`, `pubis.L`, `pubis.R` (plus `femur.L` / `femur.R` parented to
    `ilium.{L,R}`)
* **Landmarks (`LandmarkId` / string key / side / anchor bone):**
  * `SacrumDorsum` (`"sacrum_dorsum"`, centre, `sacrum`)
  * `Coccyx` (`"coccyx"`, centre, `coccyx`)
  * `IliacCrest` (`"iliac_crest"`, bilateral, `ilium.{L,R}`)
  * `AnteriorSuperiorIliacSpine` (`"anterior_superior_iliac_spine"`, bilateral, `ilium.{L,R}`)
  * `PosteriorSuperiorIliacSpine` (`"posterior_superior_iliac_spine"`, bilateral, `ilium.{L,R}`)
  * `AnteriorInferiorIliacSpine` (`"anterior_inferior_iliac_spine"`, bilateral, `ilium.{L,R}`)
  * `GlutealSurfaceIlium` (`"gluteal_surface_ilium"`, bilateral, `ilium.{L,R}`)
  * `PubicCrest` (`"pubic_crest"`, bilateral, `pubis.{L,R}`)
  * `IschialTuberosity` (`"ischial_tuberosity"`, bilateral, `ischium.{L,R}`)
  * `GreaterTrochanter` (`"greater_trochanter"`, bilateral, `femur.{L,R}`)

## What it does not do

* No pulsatile pressure wave, no valves, no chambers: the circulation is mean
  flow, so there is no systolic and diastolic pressure, only a mean.
* No pulmonary circulation of its own, no shunt, no ventilation–perfusion
  mismatch, so it will not model lung disease.
* No kidney beyond a slow bicarbonate drift, no hormones, no digestion, no
  immune response, no drugs, no disease.
* No acclimatisation to altitude beyond the first hours.
* Sex enters only through body composition, blood volume and haemoglobin.
* The breath-hold urge, the shake of tired muscle and the firmness number are
  our own estimates, not measured values, and are marked as such in the code.
* Genital anatomy and function are not modelled here and are not part of this
  crate.

Where this model's parts are shown over scanned anatomy, that anatomy comes
from BodyParts3D, © The Database Center for Life Science, licensed
**CC BY 4.0**, and the credit must be visible wherever those parts are shown
(`foreplay_people::BODY_SCAN_CREDIT`).
