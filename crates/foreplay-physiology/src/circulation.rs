// SPDX-License-Identifier: GPL-3.0-only

//! The circulation: one closed loop of blood with its own pressures, a heart
//! that fills and empties, eight vascular beds that open and close, and the
//! reflex that defends pressure when they compete.
//!
//! The model is of mean pressures and flows, not of the pulse: a beat is a
//! stroke volume, not a waveform. Within a step the arteries are taken as
//! quasi-static (`MAP = CVP + output / conductance`), which keeps the loop
//! stable at any frame rate instead of needing a stiff integrator. What takes
//! time is in the time constants: the heart, the beds opening, the reflexes,
//! the blood volume.
//!
//! Sources:
//! * Volumes and compliances: the lumped circulations of Heldt et al. 2002
//!   (doi 10.1152/japplphysiol.00241.2001) and Beneken, with the venous
//!   compliance at the high end of their range, fitted here against the blood
//!   withdrawal of Cooke et al. 2015 (doi 10.1152/japplphysiol.00106.2015:
//!   1 L taken, central venous pressure 5.9 -> 1.2 mmHg).
//! * How blood is shared out at rest and at work, and the ceiling on muscle
//!   flow: Joyner & Casey 2015 (doi 10.1152/physrev.00035.2013).
//! * Pressures and output at every step of a hard ride: Mortensen et al. 2008
//!   (doi 10.1113/jphysiol.2007.149401).
//! * Standing: Jacob et al. and the 60-degree tilt series quoted in
//!   `crates/foreplay-physiology/README.md`, stroke volume 103 -> 55 mL over
//!   40 minutes.
//!
//! Highest heart rate, resting rate and the share each bed takes are the
//! person's; the time constants, the pooling volume and the reflex gains are
//! our estimates, chosen so the model lands inside the measured ranges in
//! `tests/reference.rs`.

use crate::subject::Subject;

/// A part of the body that the blood is shared out between.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Bed {
    Brain,
    /// The heart's own muscle.
    Heart,
    /// Muscle that is working now.
    WorkingMuscle,
    /// Muscle that is not.
    RestingMuscle,
    /// Gut, liver, spleen.
    Splanchnic,
    Kidneys,
    Skin,
    /// Bone, fat, connective tissue, everything else.
    Other,
}

/// How many [`Bed`]s there are.
pub const BEDS: usize = 8;

impl Bed {
    pub const ALL: [Bed; BEDS] = [
        Bed::Brain,
        Bed::Heart,
        Bed::WorkingMuscle,
        Bed::RestingMuscle,
        Bed::Splanchnic,
        Bed::Kidneys,
        Bed::Skin,
        Bed::Other,
    ];

    /// Its name in plain words.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Bed::Brain => "brain",
            Bed::Heart => "heart muscle",
            Bed::WorkingMuscle => "working muscle",
            Bed::RestingMuscle => "resting muscle",
            Bed::Splanchnic => "gut and liver",
            Bed::Kidneys => "kidneys",
            Bed::Skin => "skin",
            Bed::Other => "the rest",
        }
    }

    /// Share of resting blood flow (sums to 1).
    const fn rest_share(self) -> f32 {
        match self {
            Bed::Brain => 0.136,
            Bed::Heart => 0.045,
            Bed::WorkingMuscle => 0.055,
            Bed::RestingMuscle => 0.127,
            Bed::Splanchnic => 0.255,
            Bed::Kidneys => 0.2,
            Bed::Skin => 0.055,
            Bed::Other => 0.127,
        }
    }

    /// Share of resting oxygen use (sums to 1).
    const fn rest_oxygen_share(self) -> f32 {
        match self {
            Bed::Brain => 0.19,
            Bed::Heart => 0.11,
            Bed::WorkingMuscle => 0.06,
            Bed::RestingMuscle => 0.14,
            Bed::Splanchnic => 0.24,
            Bed::Kidneys => 0.07,
            Bed::Skin => 0.02,
            Bed::Other => 0.17,
        }
    }

    /// Most its conductance can rise above rest.
    const fn open_most(self) -> f32 {
        match self {
            Bed::Brain => 1.6,
            Bed::Heart => 4.5,
            Bed::WorkingMuscle => 60.0,
            Bed::RestingMuscle => 2.0,
            Bed::Splanchnic => 1.4,
            Bed::Kidneys => 1.3,
            Bed::Skin => 9.0,
            Bed::Other => 1.5,
        }
    }

    /// Least its conductance can fall to, as a share of rest.
    const fn close_most(self) -> f32 {
        match self {
            Bed::Brain => 0.75,
            Bed::Heart => 0.9,
            Bed::WorkingMuscle => 0.6,
            Bed::RestingMuscle => 0.35,
            // The gut and the kidneys give up most: a quarter of rest at hard
            // work (Joyner & Casey 2015).
            Bed::Splanchnic => 0.2,
            Bed::Kidneys => 0.2,
            Bed::Skin => 0.25,
            Bed::Other => 0.4,
        }
    }

    /// How much the sympathetic nerves can shut it, 0 none .. 1 all the way to
    /// [`Bed::close_most`]. The brain is almost exempt; working muscle keeps
    /// most of its dilation but not all (sympathetic restraint).
    const fn nerve_hold(self) -> f32 {
        match self {
            Bed::Brain => 0.1,
            Bed::Heart => 0.0,
            Bed::WorkingMuscle => 0.35,
            Bed::RestingMuscle => 1.0,
            Bed::Splanchnic => 1.0,
            Bed::Kidneys => 1.0,
            Bed::Skin => 0.8,
            Bed::Other => 1.0,
        }
    }

    /// Most of the oxygen it can pull out of the blood passing through.
    #[must_use]
    pub const fn extraction_most(self) -> f32 {
        match self {
            Bed::Brain => 0.55,
            Bed::Heart => 0.85,
            Bed::WorkingMuscle => 0.92,
            Bed::RestingMuscle => 0.6,
            Bed::Splanchnic => 0.7,
            Bed::Kidneys => 0.3,
            Bed::Skin => 0.4,
            Bed::Other => 0.6,
        }
    }

    /// Seconds for its vessels to open and to close again (estimates; muscle
    /// opens in tens of seconds and takes minutes to settle).
    const fn times(self) -> (f32, f32) {
        match self {
            Bed::WorkingMuscle => (14.0, 55.0),
            Bed::Skin => (40.0, 110.0),
            Bed::Heart => (6.0, 20.0),
            _ => (18.0, 40.0),
        }
    }
}

/// One number for each [`Bed`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PerBed(pub [f32; BEDS]);

impl PerBed {
    #[must_use]
    pub fn all(x: f32) -> Self {
        Self([x; BEDS])
    }
    #[must_use]
    pub fn of(f: impl Fn(Bed) -> f32) -> Self {
        let mut v = [0.0; BEDS];
        for b in Bed::ALL {
            v[b as usize] = f(b);
        }
        Self(v)
    }
    #[must_use]
    pub fn sum(&self) -> f32 {
        self.0.iter().sum()
    }
}

impl std::ops::Index<Bed> for PerBed {
    type Output = f32;
    fn index(&self, b: Bed) -> &f32 {
        &self.0[b as usize]
    }
}
impl std::ops::IndexMut<Bed> for PerBed {
    fn index_mut(&mut self, b: Bed) -> &mut f32 {
        &mut self.0[b as usize]
    }
}

/// What the rest of the body asks of the circulation this step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Demand {
    /// Blood each bed would like, L/min, before any competition.
    pub wants: PerBed,
    /// Effort as the brain orders it, 0..1: raises heart rate, squeezes the
    /// veins and resets the pressure the reflex defends, before any blood has
    /// moved. (Central command.)
    pub command: f32,
    /// How upright the body is: 0 lying flat, 1 standing or head-up.
    pub upright: f32,
    /// Working muscle squeezing the veins, 0..1: it empties the legs and helps
    /// the heart fill.
    pub pump: f32,
    /// Fright, 0..1.
    pub fear: f32,
    /// Blood leaving the body, litres per second.
    pub bleeding_l_s: f32,
    /// Fluid lost (sweat) or taken in (a drink), litres per second, negative
    /// for a loss.
    pub fluid_l_s: f32,
    /// Core temperature, C: a warm body beats faster.
    pub core_c: f32,
    /// How far arterial oxygen saturation is below its usual 0.97, while
    /// breathing: thin air quickens the pulse.
    pub low_oxygen: f32,
}

impl Default for Demand {
    fn default() -> Self {
        Self {
            wants: PerBed::default(),
            command: 0.0,
            upright: 0.0,
            pump: 0.0,
            fear: 0.0,
            bleeding_l_s: 0.0,
            fluid_l_s: 0.0,
            core_c: 36.9,
            low_oxygen: 0.0,
        }
    }
}

/// Resting central venous pressure, mmHg, which the heart's filling curve is
/// pinned to.
const CVP_REF: f32 = 3.7;
/// Resting mean arterial pressure, mmHg.
const MAP_REF: f32 = 92.0;
/// Arterial compliance, mL/mmHg (estimate, Heldt's systemic arteries).
const ARTERIAL_C: f32 = 2.0;
/// Venous compliance, mL/mmHg.
const VENOUS_C: f32 = 180.0;
/// Share of the blood the veins hold without stretching at all: the rest of
/// what is in them is what makes the filling pressure.
const VENOUS_SLACK: f32 = 0.70;
/// Blood that drops into the legs and belly on standing, mL: at once, and the
/// slower part as fluid leaves the vessels over minutes.
const POOL_FAST: f32 = 850.0;
const POOL_SLOW: f32 = 550.0;
/// Blood the veins can squeeze back out of their slack, mL.
const VENOCONSTRICT: f32 = 420.0;

fn ease(x: &mut f32, to: f32, dt: f32, up: f32, down: f32) {
    let seconds = if to > *x { up } else { down };
    *x += (to - *x) * (1.0 - (-dt / seconds.max(1.0e-3)).exp());
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The circulation of one body.
#[derive(Clone, Debug, PartialEq)]
pub struct Circulation {
    /// Mean arterial pressure, mmHg.
    pub map: f32,
    /// Central venous (filling) pressure, mmHg.
    pub cvp: f32,
    /// Blood the heart moves, L/min.
    pub output: f32,
    /// Heart rate, beats per minute.
    pub heart_bpm: f32,
    /// Blood per beat, mL.
    pub stroke_ml: f32,
    /// Blood through each bed, L/min.
    pub flow: PerBed,
    /// Blood in the body, litres.
    pub blood_l: f32,
    /// Blood lost so far, litres.
    pub lost_l: f32,
    /// Sympathetic outflow, 0 none .. 1 all it has.
    pub nerve: f32,
    /// How hard the heart squeezes, 1 at rest.
    pub contractility: f32,
    /// How open the vessels are kept overall, 1 at rest: the reflex works on
    /// this to hold the pressure it is defending.
    pub tone: f32,
    /// How far the defence has given way, 0 holding .. 1 collapsing.
    pub giving_way: f32,
    conductance: PerBed,
    rest_conductance: PerBed,
    rest_blood_l: f32,
    sv_ref: f32,
    starling_ref: f32,
    pooled_slow: f32,
    /// The sympathetic drive the heart still feels. It follows effort at once
    /// and lets go over a minute and a half, which is why the pulse comes down
    /// slowly after work stops.
    hr_drive: f32,
    plasma_shift: f32,
}

impl Circulation {
    /// A rested circulation lying still.
    #[must_use]
    pub fn new(who: &Subject) -> Self {
        let output = who.cardiac_output_rest_l();
        let drive = MAP_REF - CVP_REF;
        let rest_conductance = PerBed::of(|b| output * b.rest_share() / drive);
        let starling_ref = starling(CVP_REF);
        let hr = who.heart_rest();
        Self {
            map: MAP_REF,
            cvp: CVP_REF,
            output,
            heart_bpm: hr,
            stroke_ml: output * 1000.0 / hr,
            flow: PerBed::of(|b| output * b.rest_share()),
            blood_l: who.blood_l(),
            lost_l: 0.0,
            nerve: 0.25,
            contractility: 1.0,
            tone: 1.0,
            giving_way: 0.0,
            conductance: rest_conductance,
            rest_conductance,
            rest_blood_l: who.blood_l(),
            sv_ref: output * 1000.0 / hr,
            starling_ref,
            pooled_slow: 0.0,
            hr_drive: 0.0,
            plasma_shift: 0.0,
        }
    }

    /// Resting flow through a bed, L/min.
    #[must_use]
    pub fn rest_flow(&self, bed: Bed) -> f32 {
        self.rest_conductance[bed] * (MAP_REF - CVP_REF)
    }

    /// Moves the circulation on by `dt` seconds.
    pub fn step(&mut self, dt: f32, who: &Subject, d: &Demand) {
        self.step_with_coupling(dt, who, d, 0.0, 0.0, 0.0);
    }

    /// Moves the circulation on by `dt` seconds with optional regional plugin
    /// coupling routed into [`Bed::Other`] conductance and autonomic drive.
    ///
    /// Passing zeros is identical to [`Self::step`].
    pub fn step_with_coupling(
        &mut self,
        dt: f32,
        who: &Subject,
        d: &Demand,
        extra_other_flow_l_min: f32,
        sympathetic_delta: f32,
        vagal_delta: f32,
    ) {
        let extra_flow =
            crate::plugin::sanitize_range(extra_other_flow_l_min, 0.0, crate::plugin::MAX_EXTRA_FLOW_L_MIN, 0.0);
        let symp_delta = crate::plugin::sanitize_range(sympathetic_delta, -1.0, 1.0, 0.0);
        let vagal_delta = crate::plugin::sanitize_range(vagal_delta, -1.0, 1.0, 0.0);
        let command = d.command.clamp(0.0, 1.5);
        // Blood volume: what is lost, what is drunk, and the plasma that
        // leaves the vessels for the working muscle (which is why haemoglobin
        // reads higher at the end of a hard ride).
        self.lost_l += d.bleeding_l_s.max(0.0) * dt;
        self.blood_l = (self.blood_l - (d.bleeding_l_s.max(0.0) - d.fluid_l_s) * dt).max(0.5);
        ease(
            &mut self.plasma_shift,
            0.075 * command.min(1.0),
            dt,
            70.0,
            260.0,
        );

        // The reflex. Effort resets the pressure the body defends upward;
        // what is left over after that is the error the baroreflex works on.
        let defended = MAP_REF + 48.0 * command.powf(1.15) + 6.0 * d.fear;
        let error = (defended - self.map).clamp(-40.0, 60.0);
        // An emptying heart is felt before any pressure moves: the receptors
        // in the chest answer to how full it is, which is why standing up
        // quickens the pulse while the pressure holds.
        let underfilled = (CVP_REF - self.cvp).max(0.0);
        // Past about a third of the blood gone, the defence gives way: the
        // vessels let go, the heart slows and the pressure falls away. That is
        // the turn from compensated blood loss into collapse (Schiller,
        // Howard & Convertino 2017, doi 10.1177/1535370217694099).
        let lost_share = self.lost_l / who.blood_l().max(0.5);
        self.giving_way = smooth(0.26, 0.42, lost_share).max(smooth(-4.5, -6.0, self.cvp) * 0.8);
        let autonomic = 0.55 * symp_delta - 0.55 * vagal_delta;
        let want_nerve =
            ((0.25 + 0.78 * command + 0.021 * error + 0.062 * underfilled + 0.45 * d.fear
                + autonomic)
                * (1.0 - 0.6 * self.giving_way))
                .clamp(0.0, 1.0);
        ease(&mut self.nerve, want_nerve, dt, 2.5, 9.0);
        let extra = ((self.nerve - 0.25) / 0.75).clamp(0.0, 1.0);
        ease(
            &mut self.contractility,
            1.0 + 0.3 * extra + 0.15 * command.min(1.0),
            dt,
            7.0,
            25.0,
        );

        // Heart rate: effort and warmth lift it, the reflex trims it, and it
        // comes down slowly afterwards because the nerves let go slowly.
        let (lo, hi) = (who.heart_rest(), who.heart_max());
        ease(&mut self.hr_drive, command.min(1.0), dt, 7.0, 72.0);
        let hr_autonomic = 36.0 * symp_delta - 28.0 * vagal_delta;
        let want_hr = (lo
            + (hi - lo) * (0.92 * self.hr_drive + 0.1 * extra).clamp(0.0, 1.0)
            + 9.0 * (d.core_c - 36.9).max(0.0)
            + 0.33 * error.max(0.0) * (1.0 - command.min(1.0))
            + 1.4 * underfilled * (1.0 - command.min(1.0))
            - 45.0 * self.giving_way
            // Set so that 3842 m gives about the 15 beats measured there.
            + 120.0 * d.low_oxygen * (1.0 - command.min(1.0))
            + 48.0 * d.fear
            + hr_autonomic)
            .clamp(0.5 * lo, hi);
        ease(&mut self.heart_bpm, want_hr, dt, 9.0, 48.0);

        // Each bed opens towards the flow it asks for and the nerves hold it
        // back. Working muscle asks for most and is held back least.
        let head = (self.map - self.cvp).max(12.0);
        let extra_other_g = extra_flow / head;
        for b in Bed::ALL {
            let rest = self.rest_conductance[b];
            let (extra_want, open_max) = if b == Bed::Other {
                (extra_flow, rest * b.open_most() + extra_other_g)
            } else {
                (0.0, rest * b.open_most())
            };
            let wants = ((d.wants[b] + extra_want) / head).max(rest * b.close_most());
            let target = wants.clamp(rest * b.close_most(), open_max);
            let (up, down) = b.times();
            ease(&mut self.conductance[b], target, dt, up, down);
            self.conductance[b] =
                self.conductance[b].clamp(rest * b.close_most() * 0.9, open_max);
        }

        // The reflex holds the pressure it is defending by opening or
        // closing everything together, each bed as far as it will go: the gut
        // and the kidneys give way, working muscle hardly does, the brain not
        // at all. This is what shares out the blood when the asking is more
        // than the heart can meet.
        let ratio = (self.map / defended.max(20.0)).clamp(0.4, 2.2);
        let want_tone = (self.tone * ratio).clamp(0.25, 3.5) * (1.0 + 0.9 * self.giving_way);
        ease(&mut self.tone, want_tone, dt, 9.0, 9.0);
        ease(
            &mut self.pooled_slow,
            POOL_SLOW * d.upright.clamp(0.0, 1.0),
            dt,
            300.0,
            180.0,
        );
        let held = PerBed::of(|b| {
            let share = 0.25 + 0.75 * b.nerve_hold();
            let rest = self.rest_conductance[b];
            let open_max = if b == Bed::Other {
                rest * b.open_most() + extra_other_g
            } else {
                rest * b.open_most()
            };
            // Two things narrow a bed: the nerves, which shut the gut and the
            // kidneys down hard and working muscle hardly at all, and the
            // overall tone that defends the pressure.
            let shut = 1.0 - b.nerve_hold() * extra * (1.0 - b.close_most());
            (self.conductance[b] * shut * self.tone.powf(share))
                .clamp(rest * b.close_most(), open_max)
        });
        let g_total = held.sum().max(1.0e-4);
        let blood_ml = self.blood_l * 1000.0 * (1.0 - self.plasma_shift);
        let pooled = (POOL_FAST * d.upright.clamp(0.0, 1.0) + self.pooled_slow)
            * (1.0 - 0.75 * d.pump.clamp(0.0, 1.0));
        let slack = VENOUS_SLACK * self.rest_blood_l * 1000.0
            - VENOCONSTRICT * extra
            - 480.0 * d.pump.clamp(0.0, 1.0)
            + pooled;
        let lungs = 0.12 * self.rest_blood_l * 1000.0 - 150.0 * d.upright.clamp(0.0, 1.0);
        for _ in 0..4 {
            let arterial = 0.062 * self.rest_blood_l * 1000.0 + ARTERIAL_C * self.map;
            let venous = blood_ml - arterial - lungs;
            self.cvp = ((venous - slack) / VENOUS_C).clamp(-6.0, 25.0);
            let fill = starling(self.cvp) / self.starling_ref;
            // Very fast beats leave less time to fill.
            let hurry = 1.0 - 0.12 * smooth(150.0, 205.0, self.heart_bpm);
            self.stroke_ml = (self.sv_ref * fill * self.contractility * hurry).max(2.0);
            self.output = self.heart_bpm * self.stroke_ml / 1000.0;
            self.map = (self.cvp + self.output / g_total).clamp(15.0, 220.0);
        }
        self.flow = PerBed::of(|b| held[b] * (self.map - self.cvp).max(0.0));
    }

    /// Adds (or with a negative number takes away) fluid from the blood,
    /// litres: a drink, a drip, or the water that goes out as sweat.
    pub fn add_fluid(&mut self, litres: f32) {
        self.blood_l = (self.blood_l + litres).max(0.5);
    }

    /// How much higher haemoglobin reads than it really is, because plasma has
    /// left the vessels for the working muscle and because blood has been
    /// lost and replaced by fluid.
    #[must_use]
    pub fn rest_blood_hb_factor(&self) -> f32 {
        (1.0 / (1.0 - self.plasma_shift)).clamp(1.0, 1.25)
    }

    /// Oxygen each bed uses when nothing is being asked of the body, L/min.
    #[must_use]
    pub fn rest_oxygen(&self, who: &Subject) -> PerBed {
        PerBed::of(|b| who.vo2_rest_l() * b.rest_oxygen_share())
    }
}

/// The heart's filling curve: more blood in means more blood out, less and
/// less steeply as it fills (Frank-Starling).
fn starling(cvp: f32) -> f32 {
    let x = (cvp + 8.0).max(0.2);
    x / (x + 9.0)
}
