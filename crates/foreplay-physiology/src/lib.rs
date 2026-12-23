// SPDX-License-Identifier: GPL-3.0-only

//! # Physiology
//!
//! A working model of what goes on inside a body: a closed circulation with
//! its own pressures, blood that carries oxygen and carbon dioxide, lungs
//! under chemical control, muscle that tires and recovers, and the reflexes
//! that hold it all together. Effort goes in; heart rate, blood pressure,
//! breathing, blood gases, acid, temperature, where the blood is going and how
//! tired each part is come out.
//!
//! It is built for study, teaching and film, not for a game and not for
//! anyone's diagnosis. Everything it reports is a model of a typical healthy
//! adult, and every number has either a source or a note that it is an
//! estimate. See `docs/people/physiology.md`.
//!
//! ```
//! use foreplay_physiology::{Activity, Physiology, Subject};
//!
//! let mut body = Physiology::new(Subject::default());
//! body.advance(10.0 * 60.0, &Activity::rest());          // ten minutes still
//! let calm = body.blood.heart_bpm;
//! body.advance(12.0 * 60.0, &Activity::run(3.2));        // twelve minutes running
//! assert!(body.blood.heart_bpm > calm + 50.0);
//! assert!(body.lactate_mmol > calm * 0.0 + 1.2);
//! ```
//!
//! ## How it hangs together
//! 1. **Effort** arrives as what each muscle group is being asked for and what
//!    the whole body is costing in oxygen ([`Activity`]).
//! 2. **The brain orders the change** before any blood moves: heart rate and
//!    breathing rise with central command.
//! 3. **The beds open and close** ([`circulation`]): working muscle asks for
//!    blood, the gut and kidneys give theirs up, and the reflex defends
//!    pressure when the asking is more than the heart can meet.
//! 4. **Gas is carried** ([`gas`]): each bed takes what oxygen it can out of
//!    the blood it gets, what it cannot get is borrowed anaerobically, and the
//!    carbon dioxide comes back to the lungs.
//! 5. **Breathing answers** ([`breathing`]) the carbon dioxide, the acid and
//!    the thin air.
//! 6. **Muscle tires** ([`fatigue`]) at rates measured joint by joint, and the
//!    whole body flags from acid, heat and fuel.
//!
//! ## What it does not do
//! No disease, no drugs, no pulse waveform, no pregnancy, no children (the
//! model is of an adult), no digestion or hormones beyond what effort needs,
//! and nothing below the neck is reproductive. Arrhythmias, clotting and the
//! immune system are out.

pub mod breathing;
pub mod circulation;
pub mod fatigue;
pub mod gas;
#[cfg(feature = "people")]
pub mod people;
pub mod plugin;
#[cfg(feature = "skin")]
pub mod skin;
pub mod subject;

pub use breathing::{Breathing, Chemistry};
pub use circulation::{Bed, Circulation, Demand, PerBed};
pub use fatigue::{Fatigue, GROUPS, Group};
pub use plugin::{OrganCoupling, PelvicTissueDrive, PhysiologySnapshot, RegionalPlugin};
pub use subject::{Air, Subject};

/// Oxygen used lying still, mL/kg/min: the convention everything else is
/// measured against.
pub const REST_VO2: f32 = 3.5;
/// Heat made per litre of oxygen used, joules.
const HEAT_PER_L_O2: f32 = 20_900.0;
/// Heat it takes to warm a kilogram of body by a degree, joules.
const BODY_HEAT: f32 = 3_480.0;

/// What the body is being asked to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Activity {
    /// What each muscle group is being asked for, 0..1 of the most it could
    /// do fresh. From a pose and effort system such as Instinct's muscle rig.
    pub effort: [f32; GROUPS],
    /// What the work costs the whole body in oxygen, mL/kg/min above rest.
    pub oxygen_cost: f32,
    /// External work as a share of the energy spent, 0 for carrying yourself
    /// about (all of it becomes heat), about 0.25 on a bike.
    pub efficiency: f32,
    /// Muscle squeezing the veins, 0..1: walking and running do, standing
    /// still does not.
    pub pump: f32,
    /// 0 lying flat, 1 upright.
    pub upright: f32,
    /// 0 breathing freely, 1 holding the breath.
    pub hold_breath: f32,
    /// Fright or thrill, 0..1.
    pub fear: f32,
    /// Blood leaving the body, litres per second.
    pub bleeding_l_s: f32,
    /// Fluid taken in (a drink) less fluid lost (sweat), litres per second.
    pub fluid_l_s: f32,
    /// The air around and above the body.
    pub air: Air,
    /// Core temperature from a heat model such as living skin's. `None` lets
    /// this crate keep its own rough core temperature.
    pub core_c: Option<f32>,
}

impl Default for Activity {
    fn default() -> Self {
        Self::rest()
    }
}

impl Activity {
    /// Lying still.
    #[must_use]
    pub fn rest() -> Self {
        Self {
            effort: [0.0; GROUPS],
            oxygen_cost: 0.0,
            efficiency: 0.0,
            pump: 0.0,
            upright: 0.0,
            hold_breath: 0.0,
            fear: 0.0,
            bleeding_l_s: 0.0,
            fluid_l_s: 0.0,
            air: Air::sea_level(),
            core_c: None,
        }
    }

    /// Standing still.
    #[must_use]
    pub fn standing() -> Self {
        Self {
            upright: 1.0,
            oxygen_cost: 0.6,
            ..Self::rest()
        }
    }

    /// Moving over flat ground at `speed` metres a second: the ACSM walking
    /// and running equations, 0.1 and 0.2 mL/kg per metre.
    #[must_use]
    pub fn run(speed: f32) -> Self {
        let per_metre = if speed < 2.0 { 0.1 } else { 0.2 };
        let hard = (speed / 6.0).clamp(0.0, 1.0);
        let mut effort = [0.0; GROUPS];
        effort[Group::Ankle as usize] = 0.18 + 0.3 * hard;
        effort[Group::Knee as usize] = 0.15 + 0.3 * hard;
        effort[Group::Trunk as usize] = 0.08 + 0.12 * hard;
        effort[Group::General as usize] = 0.1 + 0.2 * hard;
        Self {
            effort,
            oxygen_cost: per_metre * speed.max(0.0) * 60.0,
            pump: (0.4 + speed * 0.2).clamp(0.0, 1.0),
            upright: 1.0,
            ..Self::rest()
        }
    }

    /// Riding a bike at `share` of what an average person can keep up (1 is
    /// about 42 mL/kg/min of oxygen, above 1 is a sprint). A quarter of the
    /// energy leaves as work on the pedals.
    #[must_use]
    pub fn cycle(share: f32) -> Self {
        let mut effort = [0.0; GROUPS];
        effort[Group::Knee as usize] = (0.25 * share).clamp(0.0, 1.0);
        effort[Group::Ankle as usize] = (0.2 * share).clamp(0.0, 1.0);
        effort[Group::General as usize] = (0.2 * share).clamp(0.0, 1.0);
        Self {
            effort,
            oxygen_cost: 42.0 * share.max(0.0),
            efficiency: 0.24,
            pump: 0.85,
            upright: 0.6,
            ..Self::rest()
        }
    }

    /// Hard work on the spot: lifting, fighting, climbing.
    #[must_use]
    pub fn work(share: f32) -> Self {
        let mut effort = [0.0; GROUPS];
        for g in Group::ALL {
            effort[g as usize] = (0.45 * share).clamp(0.0, 1.0);
        }
        Self {
            effort,
            oxygen_cost: 42.0 * share.max(0.0),
            pump: 0.5,
            upright: 1.0,
            ..Self::rest()
        }
    }

    /// Work at a share of what this person's own body can take up: 0.6 is a
    /// steady ride, 1.0 is as hard as they can go, above that is a sprint
    /// they cannot hold.
    #[must_use]
    pub fn at_intensity(who: &Subject, share: f32) -> Self {
        let cost = (who.vo2_max_ml_kg() - REST_VO2).max(5.0) * share.max(0.0);
        let mut me = Self::cycle(cost / 42.0);
        me.oxygen_cost = cost;
        me
    }

    /// The same activity in thinner air.
    #[must_use]
    pub fn at_altitude(mut self, metres: f32) -> Self {
        self.air = Air::at_altitude(metres);
        self
    }

    /// Effort as the brain orders it, 0..1, from the work asked of the body.
    fn command(&self, who: &Subject) -> f32 {
        let aerobic =
            (self.oxygen_cost / (who.vo2_max_ml_kg() - REST_VO2).max(5.0)).clamp(0.0, 1.4);
        let held: f32 = Group::ALL
            .iter()
            .map(|g| self.effort[*g as usize])
            .fold(0.0, f32::max);
        aerobic.max(0.55 * held)
    }
}

/// Numbers a renderer or an animation system needs: the beat, the breath, the
/// shake and how firm the flesh is.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct BodyMotion {
    /// The heartbeat's push now, 0..1, one wave per beat.
    pub pulse: f32,
    /// Air in the lungs: 0 a rested breath out, 1 full.
    pub breath: f32,
    /// Shaking now, 0..1 (tiredness and cold both shake).
    pub tremor: f32,
    /// How fast it shakes, Hz.
    pub tremor_hz: f32,
    /// Muscles full of blood after work, 0..1.
    pub pump: f32,
    /// Panting, 0..1: parted lips, wide nostrils.
    pub pant: f32,
    /// How firm the working flesh is, 0 slack .. 1 braced. One number for
    /// the whole body; for Jiggle use the tension from the `people` feature.
    pub firmness: f32,
}

/// One body, running.
#[derive(Clone, Debug, PartialEq)]
pub struct Physiology {
    pub who: Subject,
    /// The circulation: pressures, output, where the blood goes.
    pub blood: Circulation,
    /// Breathing.
    pub breath: Breathing,
    /// How tired each group of muscles is.
    pub fatigue: Fatigue,
    /// Oxygen pressure in the gas at the bottom of the lungs, mmHg.
    pub alveolar_o2: f32,
    /// Carbon dioxide pressure there, mmHg.
    pub alveolar_co2: f32,
    /// Arterial oxygen pressure, mmHg.
    pub pao2: f32,
    /// Arterial carbon dioxide pressure, mmHg.
    pub paco2: f32,
    /// Arterial oxygen saturation, 0..1.
    pub sao2: f32,
    /// Oxygen in a litre of arterial blood, mL.
    pub arterial_o2: f32,
    /// Carbon dioxide in a litre of the blood coming back, mL.
    pub venous_co2: f32,
    /// Oxygen in a litre of the blood coming back, mL (mixed venous).
    pub venous_o2: f32,
    /// Oxygen pressure in the blood coming back, mmHg.
    pub pvo2: f32,
    /// Oxygen the body is using, L/min.
    pub vo2_l: f32,
    /// Carbon dioxide the body is making, L/min.
    pub vco2_l: f32,
    /// Oxygen each bed is using, L/min.
    pub bed_o2: PerBed,
    /// Oxygen the working muscle asked for and did not get, L/min.
    pub shortfall_l: f32,
    /// Oxygen borrowed and not yet paid back, litres.
    pub oxygen_debt_l: f32,
    /// Lactate in the blood, mmol/L.
    pub lactate_mmol: f32,
    /// Bicarbonate, mmol/L: the buffer that acid eats into, and that the
    /// kidneys put back over hours.
    pub bicarbonate_mmol: f32,
    /// Core temperature, C.
    pub core_c: f32,
    /// Carbohydrate left to burn, 0 empty .. 1 full.
    pub fuel: f32,
    /// Haemoglobin as it would now be measured, g/dL (it reads higher when
    /// plasma has left the vessels).
    pub haemoglobin: f32,
    beat_phase: f32,
    buffer_co2_l: f32,
    clock: f32,
    lung_l: f32,
    carry: f32,
    pooled_blood_l: f32,
}

impl Physiology {
    /// A rested body, lying still, at sea level.
    #[must_use]
    pub fn new(who: Subject) -> Self {
        let blood = Circulation::new(&who);
        let mut me = Self {
            breath: Breathing::new(&who),
            blood,
            fatigue: Fatigue::default(),
            alveolar_o2: 100.0,
            alveolar_co2: 40.0,
            pao2: 95.0,
            paco2: 40.0,
            sao2: 0.975,
            arterial_o2: 200.0,
            venous_o2: 150.0,
            pvo2: 40.0,
            vo2_l: who.vo2_rest_l(),
            vco2_l: who.vo2_rest_l() * 0.8,
            bed_o2: PerBed::default(),
            shortfall_l: 0.0,
            oxygen_debt_l: 0.0,
            lactate_mmol: 1.0,
            bicarbonate_mmol: 24.0,
            core_c: 36.9,
            fuel: 1.0,
            haemoglobin: who.hb_g_dl(),
            beat_phase: 0.0,
            buffer_co2_l: 0.0,
            venous_co2: 520.0,
            clock: 0.0,
            lung_l: (0.030 * who.mass_kg).clamp(1.6, 3.6),
            carry: 0.0,
            pooled_blood_l: 0.0,
            who,
        };
        me.bed_o2 = me.blood.rest_oxygen(&who);
        me.arterial_o2 = gas::o2_content(me.haemoglobin, me.pao2, 7.4, 37.0);
        me.venous_o2 = me.arterial_o2 - 50.0;
        me
    }

    /// Arterial pH.
    #[must_use]
    pub fn ph(&self) -> f32 {
        gas::ph(self.paco2, self.bicarbonate_mmol)
    }

    /// Share of the oxygen in the blood that the body takes out, 0..1.
    #[must_use]
    pub fn extraction(&self) -> f32 {
        ((self.arterial_o2 - self.venous_o2) / self.arterial_o2.max(1.0)).clamp(0.0, 1.0)
    }

    /// Blood through the working muscle, mL/min per 100 g, if `kg` of it is
    /// working. Published peaks are 250 to 400 (Joyner & Casey 2015).
    #[must_use]
    pub fn muscle_flow_ml_100g(&self, kg: f32) -> f32 {
        self.blood.flow[Bed::WorkingMuscle] * 1000.0 / (kg.max(0.1) * 10.0)
    }

    /// Oxygen in use as a share of the most this body can use, 0..1.
    #[must_use]
    pub fn intensity(&self) -> f32 {
        ((self.vo2_l - self.who.vo2_rest_l())
            / (self.who.vo2_max_l() - self.who.vo2_rest_l()).max(0.1))
        .clamp(0.0, 1.2)
    }

    /// Blood currently sequestered in regional vascular/venous plexuses by
    /// active plugins, litres. Returned automatically when plugins release it.
    #[must_use]
    pub fn pooled_blood_l(&self) -> f32 {
        self.pooled_blood_l
    }

    /// Read-only whole-body snapshot for regional plugins.
    #[must_use]
    pub fn snapshot(&self, doing: &Activity) -> PhysiologySnapshot {
        let sympathetic = self.blood.nerve.clamp(0.0, 1.0);
        let vagal = (1.0 - sympathetic).clamp(0.0, 1.0);
        PhysiologySnapshot {
            who: self.who,
            map_mmhg: self.blood.map,
            cvp_mmhg: self.blood.cvp,
            heart_bpm: self.blood.heart_bpm,
            cardiac_output_l_min: self.blood.output,
            blood_volume_l: self.blood.blood_l,
            sympathetic,
            vagal,
            core_c: self.core_c,
            sao2: self.sao2,
            paco2_mmhg: self.paco2,
            lactate_mmol: self.lactate_mmol,
            ph: self.ph(),
            trunk_effort: plugin::sanitize_range(doing.effort[Group::Trunk as usize], 0.0, 1.0, 0.0),
            trunk_capacity: self.fatigue[Group::Trunk].capacity(),
            // Hip/pelvic-girdle muscles map to Group::Knee in people::joint_of.
            hip_effort: plugin::sanitize_range(doing.effort[Group::Knee as usize], 0.0, 1.0, 0.0),
            hip_capacity: self.fatigue[Group::Knee].capacity(),
            upright: plugin::sanitize_range(doing.upright, 0.0, 1.0, 0.0),
            fear: plugin::sanitize_range(doing.fear, 0.0, 1.0, 0.0),
        }
    }

    /// Runs the body for a stretch of time.
    pub fn advance(&mut self, seconds: f32, doing: &Activity) {
        let n = (seconds / 0.1).ceil().max(1.0);
        for _ in 0..n as u32 {
            self.one_step(seconds / n, doing);
        }
    }

    /// Runs the body for a stretch of time with one or more regional plugins
    /// coupled into every substep.
    ///
    /// Returns the first sanitized [`PelvicTissueDrive`] reported by the
    /// plugins, if any. Calling with an empty slice or zero-output plugins
    /// cleanly releases any previously pooled blood back into circulation.
    pub fn advance_with_plugins(
        &mut self,
        seconds: f32,
        doing: &Activity,
        plugins: &mut [&mut dyn RegionalPlugin],
    ) -> Option<PelvicTissueDrive> {
        if !seconds.is_finite() || seconds <= 0.0 {
            return plugins
                .iter()
                .find_map(|p| p.tissue_drive().map(PelvicTissueDrive::sanitized));
        }
        let n = (seconds / 0.1).ceil().max(1.0);
        let dt = seconds / n;
        for _ in 0..n as u32 {
            let snap = self.snapshot(doing);
            let mut coupling = OrganCoupling::default();
            for plugin in plugins.iter_mut() {
                coupling = coupling.combine(plugin.step(dt, &snap));
            }
            self.apply_pooled_blood(coupling.pooled_blood_l);
            self.one_step_with_coupling(dt, doing, coupling);
        }
        plugins
            .iter()
            .find_map(|p| p.tissue_drive().map(PelvicTissueDrive::sanitized))
    }

    /// Moves the body on by `dt` seconds, in steps small enough to be steady.
    pub fn step(&mut self, dt: f32, doing: &Activity) {
        self.advance(dt, doing);
    }

    fn apply_pooled_blood(&mut self, target_l: f32) {
        let target = plugin::sanitize_range(target_l, 0.0, plugin::MAX_POOLED_BLOOD_L, 0.0);
        let delta = target - self.pooled_blood_l;
        if delta != 0.0 {
            let before = self.blood.blood_l;
            self.blood.add_fluid(-delta);
            let withdrawn = before - self.blood.blood_l;
            self.pooled_blood_l =
                (self.pooled_blood_l + withdrawn).clamp(0.0, plugin::MAX_POOLED_BLOOD_L);
        }
    }

    fn one_step(&mut self, dt: f32, doing: &Activity) {
        self.one_step_with_coupling(dt, doing, OrganCoupling::default());
    }

    fn one_step_with_coupling(&mut self, dt: f32, doing: &Activity, coupling: OrganCoupling) {
        if dt <= 0.0 {
            return;
        }
        let coupling = coupling.sanitized();
        self.clock += dt;
        let who = self.who;
        let min = dt / 60.0;
        let command = doing.command(&who);

        // --- what the body is asking for -------------------------------
        // Overheating and an empty tank both cap what can be asked.
        let able =
            (1.0 - smooth(39.3, 40.6, self.core_c)) * (1.0 - 0.35 * smooth(0.25, 0.0, self.fuel));
        // Afterwards the body is still paying: oxygen borrowed, lactate to
        // put back together, a warm body burning faster.
        let paying = 7.0 * self.oxygen_debt_l / who.mass_kg
            + 1.0 * (self.lactate_mmol - 1.0).max(0.0)
            + 14.0 * (self.core_c - 37.1).max(0.0);
        // While the work is still going on, that bill is already inside the
        // cost of the work itself.
        let asked_ml_kg = REST_VO2
            + doing.oxygen_cost.max(0.0) * able
            + paying.min(10.0) * (1.0 - 0.8 * command.min(1.0));
        let asked_l = asked_ml_kg * who.mass_kg * 1.0e-3;
        let extra = (asked_l - who.vo2_rest_l()).max(0.0);
        // Where the extra oxygen is wanted. Most goes to the working muscle;
        // the heart and the breathing muscles take their cut.
        // Most of the extra oxygen goes to the working muscle while the work
        // is going on. Afterwards the bill is the whole body's: the liver
        // putting lactate back together, the heart, the breathing, a warm body
        // burning faster.
        let at_work = (2.0 * command).clamp(0.0, 1.0);
        let muscle_share = 0.42 + 0.44 * at_work;
        let want = PerBed::of(|b| {
            let rest = who.vo2_rest_l() * rest_share_o2(b);
            let share = match b {
                Bed::WorkingMuscle => muscle_share,
                Bed::Heart => 0.05 + 0.01 * (1.0 - at_work),
                Bed::RestingMuscle => 0.04 + 0.1 * (1.0 - at_work),
                Bed::Splanchnic => 0.01 + 0.2 * (1.0 - at_work),
                Bed::Brain => 0.01,
                Bed::Skin => 0.01 + 0.03 * (1.0 - at_work),
                Bed::Kidneys => 0.005 + 0.03 * (1.0 - at_work),
                Bed::Other => 0.005 + 0.07 * (1.0 - at_work),
            };
            rest + extra * share
        });
        let want = if coupling.extra_vo2_l_min > 0.0 {
            let mut w = want;
            w[Bed::Other] += coupling.extra_vo2_l_min;
            w
        } else {
            want
        };
        // Nobody can take up more oxygen than their own ceiling, however much
        // is asked of them: the rest of the work is paid for anaerobically.
        let ceiling = who.vo2_max_l() * 1.02;
        let want = if want.sum() > ceiling {
            PerBed::of(|b| want[b] * ceiling / want.sum())
        } else {
            want
        };
        // Blood each bed would need to get that, at a sensible extraction.
        let hot = smooth(36.9, 38.6, self.core_c);
        let wants = PerBed::of(|b| {
            let aim = 0.82 * b.extraction_most();
            let need = want[b] * 1000.0 / (self.arterial_o2.max(60.0) * aim) * 1000.0 / 1000.0;
            let floor = self.blood.rest_flow(b);
            match b {
                // The skin is opened by heat, not by its own oxygen need.
                Bed::Skin => floor * (1.0 + 8.0 * hot),
                Bed::WorkingMuscle => need.max(floor),
                _ => need.max(floor),
            }
        });

        // --- circulation ------------------------------------------------
        let d = Demand {
            wants,
            command,
            upright: doing.upright,
            pump: doing.pump,
            fear: doing.fear,
            bleeding_l_s: doing.bleeding_l_s,
            fluid_l_s: doing.fluid_l_s,
            core_c: self.core_c,
            low_oxygen: (0.97 - self.sao2).max(0.0) * (1.0 - doing.hold_breath.clamp(0.0, 1.0)),
        };
        self.blood.step_with_coupling(
            dt,
            &who,
            &d,
            coupling.extra_flow_l_min,
            coupling.sympathetic_delta,
            coupling.vagal_delta,
        );
        self.haemoglobin = who.hb_g_dl() * (self.blood.rest_blood_hb_factor());

        // --- oxygen out of the blood, carbon dioxide back in -------------
        let ph = self.ph();
        let temp = self.core_c;
        let mut used = 0.0;
        let mut venous_o2 = 0.0;
        let mut shortfall = 0.0;
        let mut co2_made = 0.0;
        let out = self.blood.output.max(0.05);
        // Carbohydrate against fat: more sugar the harder the work.
        let rq = 0.76 + 0.24 * self.intensity().clamp(0.0, 1.0);
        for b in Bed::ALL {
            let q = self.blood.flow[b].max(1.0e-3);
            let can = q * self.arterial_o2 * b.extraction_most() / 1000.0;
            let got = want[b].min(can);
            if b == Bed::WorkingMuscle {
                shortfall = (want[b] - got).max(0.0);
            }
            self.bed_o2[b] = got;
            used += got;
            let cv = (self.arterial_o2 - got * 1000.0 / q).max(5.0);
            venous_o2 += cv * q / out;
            co2_made += got * rq;
        }
        self.shortfall_l = shortfall;
        self.vo2_l = used;
        // The blood takes time to come back round.
        ease(&mut self.venous_o2, venous_o2, dt, 12.0, 12.0);
        // The body's carbon dioxide store is large, so what reaches the lungs
        // follows what the tissues make only slowly: the reason breathing
        // settles long after the work has stopped.
        ease(
            &mut self.vco2_l,
            co2_made + self.buffer_co2_l,
            dt,
            45.0,
            45.0,
        );
        self.pvo2 = gas::o2_pressure(self.haemoglobin, self.venous_o2, ph, temp);
        self.venous_co2 = gas::co2_content(
            self.paco2,
            self.venous_o2 / self.arterial_o2.max(1.0) * self.sao2,
            ph,
        ) + self.vco2_l * 1000.0 / out;

        // --- the lungs ---------------------------------------------------
        let uptake = out * (self.arterial_o2 - self.venous_o2) / 1000.0;
        self.breath.step_with_drive(
            dt,
            &who,
            breathing::Chemistry {
                vco2_l: self.vco2_l,
                paco2: self.paco2,
                pao2: self.pao2,
                ph,
            },
            doing.hold_breath,
            command,
            coupling.ventilation_drive,
        );
        debug_assert!(self.breath.ventilation.is_finite());
        let va = self.breath.alveolar();
        let (pio2, pico2) = (doing.air.inspired_o2_mmhg(), doing.air.inspired_co2_mmhg());
        let d_o2 = (va * (pio2 - self.alveolar_o2) - 863.0 * uptake) / self.lung_l;
        let d_co2 = (va * (pico2 - self.alveolar_co2) + 863.0 * self.vco2_l) / self.lung_l;
        self.alveolar_o2 = (self.alveolar_o2 + d_o2 * min).clamp(0.0, 680.0);
        self.alveolar_co2 = (self.alveolar_co2 + d_co2 * min).clamp(0.5, 160.0);
        // Not all blood meets fresh gas: a gap that widens with age, with the
        // blood racing past, and in thin air (less time and less pressure to
        // drive the oxygen across).
        let gap = (4.0 + 0.25 * (who.age_years - 25.0).max(0.0) + 2.6 * self.vo2_l)
            * (self.alveolar_o2 / 100.0).clamp(0.2, 1.4).sqrt();
        self.pao2 = (self.alveolar_o2 - gap).max(3.0);
        self.paco2 = self.alveolar_co2 + 1.0;
        self.sao2 = gas::saturation(self.pao2, ph, temp);
        self.arterial_o2 = gas::o2_content(self.haemoglobin, self.pao2, ph, temp);

        // --- borrowing, acid and fuel ------------------------------------
        // What the muscle could not get aerobically it gets from glycolysis,
        // and that is paid back afterwards.
        self.oxygen_debt_l =
            (self.oxygen_debt_l + (shortfall - 0.42 * self.oxygen_debt_l) * min).clamp(0.0, 9.0);
        // Lactate pours out once the work passes the point where the muscle
        // can no longer keep up aerobically: higher in a trained body.
        let threshold = 0.50 + 0.20 * who.fitness.clamp(0.0, 1.0);
        let hard = smooth(threshold, 1.08, self.intensity());
        let made_mmol = (who.muscle_kg() * (0.02 + 4.0 * hard) + 78.0 * shortfall) * min;
        let cleared = self.lactate_mmol * who.mass_kg * 0.012 * (1.0 - 0.3 * hard) * min;
        // Millimoles made and cleared, over the litres of body they spread
        // through (about three fifths of it).
        let spread_l = 0.62 * who.mass_kg;
        let before = self.lactate_mmol;
        self.lactate_mmol = (self.lactate_mmol + (made_mmol - cleared) / spread_l).clamp(0.3, 32.0);
        // Acid driving carbon dioxide out of the bicarbonate it meets: about
        // half of it, the rest being taken up by the body's other buffers.
        // This is why the lungs blow off more carbon dioxide than the muscles
        // make, and why the exchange ratio climbs past one in hard work.
        let freed =
            ((self.lactate_mmol - before) / min.max(1.0e-6) * spread_l * 22.26 * 0.45 * 1.0e-3)
                .max(0.0);
        ease(&mut self.buffer_co2_l, freed, dt, 20.0, 60.0);
        // Acid eats into the buffer at once; the kidneys put it back, or trade
        // it away to settle a pH the lungs have moved, over hours.
        // Breathing hard also lowers the buffer, as the body's own buffers
        // take up the slack within minutes.
        let buffered =
            (24.0 - 0.72 * (self.lactate_mmol - 1.0) - 0.45 * (40.0 - self.paco2).max(0.0))
                .max(4.0);
        ease(&mut self.bicarbonate_mmol, buffered, dt, 90.0, 90.0);
        let renal = gas::bicarbonate(self.paco2, 7.4);
        ease(
            &mut self.bicarbonate_mmol,
            renal.clamp(5.0, 32.0),
            dt,
            6.0 * 3600.0,
            6.0 * 3600.0,
        );
        // Carbohydrate burnt, grams: a litre of oxygen burns about 1.23 g of
        // it when nothing else is being burnt, and the share of it rises with
        // the respiratory exchange ratio.
        let sugar_share = ((rq - 0.7) / 0.3).clamp(0.0, 1.0);
        let burn_g = self.vo2_l * 1.23 * sugar_share * min;
        self.fuel = (self.fuel - burn_g / (380.0 + 220.0 * who.fitness)).clamp(0.0, 1.0);

        // --- heat (only when nothing better is driving it) ---------------
        if let Some(c) = doing.core_c {
            self.core_c = c;
        } else {
            let heat = self.vo2_l * HEAT_PER_L_O2 / 60.0 * (1.0 - doing.efficiency.clamp(0.0, 0.3));
            let rest_heat = who.vo2_rest_l() * HEAT_PER_L_O2 / 60.0;
            let lose = rest_heat + 330.0 * (self.core_c - 36.8) * (who.area_m2() / 1.8);
            self.core_c =
                (self.core_c + (heat - lose) * dt / (BODY_HEAT * who.mass_kg)).clamp(28.0, 43.0);
        }

        // --- muscle tiring ------------------------------------------------
        let mut asking = doing.effort;
        for x in &mut asking {
            *x = plugin::sanitize_range(*x, 0.0, 1.0, 0.0);
        }
        if coupling.pelvic_floor_effort > 0.0 {
            let trunk = &mut asking[Group::Trunk as usize];
            *trunk = trunk.max(coupling.pelvic_floor_effort);
        }
        self.fatigue.step(dt, &asking);
        let acid = smooth(4.0, 14.0, self.lactate_mmol);
        let heat = smooth(38.5, 40.2, self.core_c);
        let empty = smooth(0.3, 0.02, self.fuel);
        let winded = smooth(0.75, 1.05, self.intensity());
        self.fatigue.whole_body =
            (0.45 * acid + 0.3 * heat + 0.35 * empty + 0.25 * winded).clamp(0.0, 1.0);
        ease(&mut self.carry, command.min(1.0), dt, 60.0, 400.0);

        self.beat_phase = (self.beat_phase + dt * self.blood.heart_bpm / 60.0).fract();
    }

    /// How hard one group of muscles is holding now, 0 slack .. 1 all it has.
    /// This is what makes that part of the body firm. For tension under each
    /// point of the skin, see the `people` feature.
    #[must_use]
    pub fn bracing(&self, group: Group) -> f32 {
        self.fatigue[group].active.clamp(0.0, 1.0)
    }

    /// The beat, the breath, the shake and how firm the flesh is.
    #[must_use]
    pub fn motion(&self) -> BodyMotion {
        let x = self.beat_phase;
        let main = (-(x - 0.16).powi(2) / 0.008).exp();
        let second = 0.35 * (-(x - 0.45).powi(2) / 0.02).exp();
        let tired: f32 = Group::ALL
            .iter()
            .map(|g| self.fatigue[*g].tired)
            .fold(0.0, f32::max);
        let shake = (0.8 * smooth(0.45, 0.95, tired) + 0.5 * self.fatigue.whole_body).min(1.0);
        let braced: f32 = Group::ALL
            .iter()
            .map(|g| self.fatigue[*g].active)
            .fold(0.0, f32::max);
        BodyMotion {
            pulse: (main + second).min(1.0),
            breath: self.breath.depth,
            tremor: shake,
            tremor_hz: 9.0 - 2.0 * smooth(0.3, 1.0, tired),
            pump: self.carry,
            pant: smooth(18.0, 90.0, self.breath.ventilation),
            firmness: braced.clamp(0.0, 1.0),
        }
    }
}

fn rest_share_o2(b: Bed) -> f32 {
    // Mirrors Bed::rest_oxygen_share, which is private to the module.
    match b {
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

fn ease(x: &mut f32, to: f32, dt: f32, up: f32, down: f32) {
    let seconds = if to > *x { up } else { down };
    *x += (to - *x) * (1.0 - (-dt / seconds.max(1.0e-3)).exp());
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
