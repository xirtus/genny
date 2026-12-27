// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A body that reacts: heart, breathing, heat, sweat, blood in the skin,
//! goosebumps and shivering, and how each recovers.
//!
//! Sources:
//! * Heat balance, skin blood flow and sweating: Gagge's two-node model as
//!   published in pythermalcomfort (`two_nodes_gagge`, gains 120, 0.5 and
//!   170), with one skin node per [`SkinRegion`] instead of one for the body.
//! * Where sweat comes out: Smith & Havenith 2011 (see [`RegionTraits`]).
//! * Shivering heat: Tikuisis & Giesbrecht 1999, as quoted in Proc. Aust.
//!   Physiol. Soc. 32(2) Suppl. 1, 41P: `(155.5 (37-Tcore) + 47 (33-Tskin) - 1.57 (33-Tskin)^2) / sqrt(fat %)`.
//! * Oxygen cost of walking and running: the ACSM metabolic equations.
//!
//! Time constants of heart, breath, veins and goosebumps are our estimates,
//! chosen to match how fast people visibly change.
//!
//! [`RegionTraits`]: crate::region::RegionTraits

use crate::region::{PerRegion, SkinRegion};
use std::f32::consts::{PI, TAU};

/// The person whose body this is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Physique {
    pub mass_kg: f32,
    pub height_m: f32,
    /// Body fat fraction, 0.04..0.5.
    pub body_fat: f32,
    /// 0 female .. 1 male.
    pub sex: f32,
    pub age_years: f32,
    /// 0 untrained .. 1 endurance athlete.
    pub fitness: f32,
}

impl Default for Physique {
    fn default() -> Self {
        Self {
            mass_kg: 70.0,
            height_m: 1.72,
            body_fat: 0.22,
            sex: 0.5,
            age_years: 30.0,
            fitness: 0.45,
        }
    }
}

impl Physique {
    /// Skin area, m^2 (Du Bois).
    #[must_use]
    pub fn area_m2(&self) -> f32 {
        0.202 * self.mass_kg.powf(0.425) * self.height_m.powf(0.725)
    }
    /// Most oxygen the body can use, ml/kg/min.
    #[must_use]
    pub fn vo2_max(&self) -> f32 {
        (30.0 + 34.0 * self.fitness + 6.0 * (self.sex - 0.5))
            * (1.0 - 0.006 * (self.age_years - 30.0).max(0.0))
    }
    fn heart_rest(&self) -> f32 {
        76.0 - 26.0 * self.fitness
    }
    fn heart_max(&self) -> f32 {
        208.0 - 0.7 * self.age_years
    }
    /// Vital capacity, litres.
    fn lungs_l(&self) -> f32 {
        (3.7 + 1.5 * self.sex) * (self.height_m / 1.70).powi(2)
    }
}

/// The air and clothes around the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surroundings {
    pub air_c: f32,
    /// Relative humidity, 0..1.
    pub humidity: f32,
    /// Air speed over the skin, m/s (add the running speed yourself, or let
    /// [`Drive::run`] do it).
    pub wind_ms: f32,
    /// Water arriving on the skin (rain, a swim), g/m^2/s.
    pub rain: f32,
    /// Clothing insulation per region, clo (0 bare, 0.6 a jumper).
    pub clothes: PerRegion,
}

impl Surroundings {
    /// A mild room in gym clothes.
    #[must_use]
    pub fn mild() -> Self {
        Self::at(24.0)
    }
    /// Still air at this temperature, in gym clothes.
    #[must_use]
    pub fn at(air_c: f32) -> Self {
        let clothes = PerRegion::of(|r| match r {
            SkinRegion::Hips => 0.35,
            SkinRegion::Thighs | SkinRegion::Chest | SkinRegion::UpperBack => 0.12,
            SkinRegion::Feet => 0.8,
            _ => 0.0,
        });
        Self {
            air_c,
            humidity: 0.5,
            wind_ms: 0.15,
            rain: 0.0,
            clothes,
        }
    }
}

/// What the person is doing and feeling.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Drive {
    /// Oxygen the muscles ask for above rest, ml/kg/min.
    pub oxygen: f32,
    /// Extra air speed from moving, m/s.
    pub airflow_ms: f32,
    /// Fright or thrill, 0..1: heart jumps, face pales, hair stands up.
    pub fear: f32,
    /// Embarrassment, 0..1: the face, ears and neck blush.
    pub embarrassment: f32,
}

impl Drive {
    /// Standing about.
    pub const REST: Drive = Drive {
        oxygen: 0.0,
        airflow_ms: 0.0,
        fear: 0.0,
        embarrassment: 0.0,
    };

    /// Moving over flat ground at `speed` m/s (walking below 2 m/s).
    #[must_use]
    pub fn run(speed: f32) -> Self {
        let cost = if speed < 2.0 { 0.1 } else { 0.2 };
        Drive {
            oxygen: cost * speed.max(0.0) * 60.0,
            airflow_ms: speed.max(0.0),
            ..Self::REST
        }
    }

    /// Hard work on the spot (lifting, fighting, climbing), 0..1 of what an
    /// average person can keep up; above 1 is a sprint.
    #[must_use]
    pub fn work(amount: f32) -> Self {
        Drive {
            oxygen: 42.0 * amount.max(0.0),
            airflow_ms: 0.5,
            ..Self::REST
        }
    }
}

/// Numbers for a body-motion system such as Jiggle.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct BodyMotion {
    /// Air in the lungs: 0 a rested out-breath, 1 a full breath.
    pub breath: f32,
    /// Shivering strength now, 0..1 (it comes in bursts).
    pub tremor: f32,
    /// Shivering frequency, Hz.
    pub tremor_hz: f32,
    /// Muscles full of blood after work, 0..1.
    pub pump: f32,
    /// How hard the person is panting, 0..1 (parted lips, wide nostrils).
    pub pant: f32,
}

/// What the skin of each region looks like now.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SkinState {
    /// Blood in the skin: 0 normal, 1 deep flush, -1 drained pale.
    pub flush: PerRegion,
    /// Raw cold redness (nose, ears, knuckles), 0..1.
    pub nip: PerRegion,
    /// Water on the skin, g/m^2 (the same as micrometres of film).
    pub water: PerRegion,
    /// Goosebumps, 0..1.
    pub goose: PerRegion,
    /// How full the surface veins are, 0..1.
    pub veins: PerRegion,
}

/// Water skin holds as beads before it runs off, g/m^2 (estimate).
pub const DRIP_G_M2: f32 = 60.0;

/// The live state of one body. Call [`Vitals::step`] every frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Vitals {
    pub who: Physique,
    /// Heart rate, beats per minute.
    pub heart_bpm: f32,
    /// Oxygen in use, ml/kg/min.
    pub vo2: f32,
    /// Oxygen owed from work above what the lungs supplied, ml/kg.
    pub debt: f32,
    /// Air moved, litres per minute.
    pub ventilation: f32,
    /// Core temperature, C.
    pub core_c: f32,
    /// Skin temperature, C.
    pub skin_c: PerRegion,
    /// Shivering heat, W/m^2.
    pub shiver_w: f32,
    /// Sweat made so far, grams.
    pub sweat_g: f32,
    /// Water that ran off so far, grams.
    pub dripped_g: f32,
    /// How each region looks.
    pub skin: SkinState,
    pump: f32,
    fear: f32,
    breath_phase: f32,
    beat_phase: f32,
    clock: f32,
}

/// Moves `x` towards `to` with separate time constants for rising and falling.
fn ease(x: &mut f32, to: f32, dt: f32, (up, down): (f32, f32)) {
    let seconds = if to > *x { up } else { down };
    *x += (to - *x) * (1.0 - (-dt / seconds).exp());
}
/// Moves `x` towards `to` using precomputed exponential factors `1 - exp(-dt / tau)`.
#[inline]
fn ease_with(x: &mut f32, to: f32, (up_k, down_k): (f32, f32)) {
    let k = if to > *x { up_k } else { down_k };
    *x += (to - *x) * k;
}
#[inline]
fn decay_factor(dt: f32, tau: f32) -> f32 {
    1.0 - (-dt / tau).exp()
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
/// Saturated vapour pressure, kPa (the form Gagge's model uses).
fn vapour_kpa(c: f32) -> f32 {
    (18.6686 - 4030.183 / (c + 235.0)).exp() * 0.133_322
}

const REST_VO2: f32 = 3.5;
/// Heat to evaporate a gram of sweat, J.
const LATENT: f32 = 2430.0;

impl Vitals {
    /// Someone rested and comfortable.
    #[must_use]
    pub fn new(who: Physique) -> Self {
        let mut v = Self {
            who,
            heart_bpm: who.heart_rest(),
            vo2: REST_VO2,
            debt: 0.0,
            ventilation: 0.0,
            core_c: 36.8,
            skin_c: PerRegion::all(33.7),
            shiver_w: 0.0,
            sweat_g: 0.0,
            dripped_g: 0.0,
            skin: SkinState::default(),
            pump: 0.0,
            fear: 0.0,
            breath_phase: 0.0,
            beat_phase: 0.0,
            clock: 0.0,
        };
        v.ventilation = v.ventilation_for(REST_VO2);
        v
    }

    /// Runs the body for a stretch of time in steps of a quarter second.
    pub fn advance(&mut self, seconds: f32, drive: &Drive, air: &Surroundings) {
        let n = (seconds / 0.25).ceil().max(1.0);
        for _ in 0..n as u32 {
            self.step(seconds / n, drive, air);
        }
    }

    /// Moves the body on by `dt` seconds (a frame).
    pub fn step(&mut self, dt: f32, drive: &Drive, air: &Surroundings) {
        if dt <= 0.0 {
            return;
        }
        self.clock += dt;
        ease(&mut self.fear, drive.fear.clamp(0.0, 1.0), dt, (0.6, 12.0));
        self.heart_and_lungs(dt, drive);
        self.heat(dt, drive, air);
        self.look(dt, drive);
    }

    fn ventilation_for(&self, vo2: f32) -> f32 {
        // Litres of air per litre of oxygen: about 25 in easy work, rising
        // past the threshold where acid builds up.
        let hard = smooth(0.55, 1.0, vo2 / self.who.vo2_max()).max(smooth(4.0, 30.0, self.debt));
        vo2 * self.who.mass_kg * 0.001 * (25.0 + 13.0 * hard)
    }

    fn heart_and_lungs(&mut self, dt: f32, drive: &Drive) {
        let max = self.who.vo2_max();
        // Overheating forces anyone to slow down, whatever is asked of them.
        let able = 1.0 - smooth(39.2, 40.4, self.core_c);
        let asked = REST_VO2 + drive.oxygen.max(0.0) * able + self.shiver_w * 0.05;
        // What the lungs cannot supply yet is borrowed and paid back later:
        // the reason people pant after a sprint is over.
        self.debt = (self.debt + (asked - self.vo2) * dt / 60.0).clamp(0.0, 60.0);
        let want = (asked + self.debt * 60.0 / 130.0).min(max);
        ease(&mut self.vo2, want, dt, (28.0, 28.0));
        let share = ((self.vo2 - REST_VO2) / (max - REST_VO2)).clamp(0.0, 1.0);
        let (lo, hi) = (self.who.heart_rest(), self.who.heart_max());
        let heart = (lo + (hi - lo) * share + 9.0 * (self.core_c - 36.9).max(0.0) + 55.0 * self.fear).min(hi);
        ease(&mut self.heart_bpm, heart, dt, (14.0, 75.0));
        let air = self.ventilation_for(self.vo2) * (1.0 + 0.7 * self.fear);
        ease(&mut self.ventilation, air, dt, (18.0, 30.0));
        self.breath_phase = (self.breath_phase + dt * self.breaths_per_min() / 60.0).fract();
        self.beat_phase = (self.beat_phase + dt * self.heart_bpm / 60.0).fract();
        let work = (drive.oxygen / max).clamp(0.0, 1.2);
        ease(&mut self.pump, work.min(1.0), dt, (70.0, 420.0));
    }

    fn tidal_l(&self) -> f32 {
        let (rest, most) = (0.11 * self.who.lungs_l(), 0.56 * self.who.lungs_l());
        rest + (most - rest) * (1.0 - (-(self.ventilation - 7.0).max(0.0) / 32.0).exp())
    }

    /// Breaths per minute.
    #[must_use]
    pub fn breaths_per_min(&self) -> f32 {
        (self.ventilation / self.tidal_l()).clamp(8.0, 62.0)
    }

    fn heat(&mut self, dt: f32, drive: &Drive, air: &Surroundings) {
        let area = self.who.area_m2();
        let mean = self.skin_c.mean();
        // Blood carries core heat to the skin, more when warm, less when cold.
        let warm_core = (self.core_c - 36.8).max(0.0);
        let cold_skin = (33.7 - mean).max(0.0);
        let shell = 0.1;
        let body = shell * mean + (1.0 - shell) * self.core_c;
        let fat = (self.who.body_fat * 100.0).clamp(4.0, 50.0);
        // Shivering.
        let c = (33.0 - mean).max(0.0);
        let shiver = ((155.5 * (37.0 - self.core_c) + 47.0 * c - 1.57 * c * c) / fat.sqrt()).clamp(0.0, 260.0)
            * smooth(0.3, 3.0, c);
        ease(&mut self.shiver_w, shiver, dt, (25.0, 25.0));
        // Sweat, g/m^2/h, averaged over the skin. Trained people sweat more.
        let most = 550.0 + 550.0 * self.who.fitness;
        let sweat = (170.0 * (body - 36.49).max(0.0) * ((mean - 33.7).max(0.0) / 10.7).exp()
            * (0.8 + 0.6 * self.who.fitness)
            * (1.0 + 0.6 * self.pump))
            .min(most)
            + 60.0 * self.fear;
        let mut total = 0.0f32;
        let mut sweat_sum = 0.0f32;
        for r in SkinRegion::ALL {
            let t = r.traits();
            total += t.area;
            sweat_sum += t.sweat;
        }
        let spread = sweat_sum / SkinRegion::ALL.len() as f32;
        // Heat made: 20.9 kJ per litre of oxygen.
        let made = self.vo2 * self.who.mass_kg * 1.0e-3 * 20_900.0 / 60.0 / area;
        let vapour_air = air.humidity * vapour_kpa(air.air_c);
        let breath_loss = 0.0014 * made * (34.0 - air.air_c) + 0.0173 * made * (5.87 - vapour_air);
        let mut to_skin = 0.0;
        let wind = (air.wind_ms * air.wind_ms + drive.airflow_ms * drive.airflow_ms).sqrt();
        // Hoist loop-invariant transcendental and constant terms outside the 17-region loop.
        let fat_k = 5.28 * (22.0 / fat).sqrt();
        let conv_base = (8.3 * wind.powf(0.6)).max(3.1);
        let drip_k = decay_factor(dt, 8.0);
        let skin_store = 0.97 * 3600.0 * shell * self.who.mass_kg / area;
        let core_c = self.core_c;
        let mut sweat_added = 0.0f32;
        let mut dripped_added = 0.0f32;
        for r in SkinRegion::ALL {
            let t = r.traits();
            let share = t.area / total;
            let skin = self.skin_c[r];
            let local_cold = (33.7 - skin).max(0.0);
            // Hands and feet shut down first; the head hardly does.
            let flow = ((6.3 + 120.0 * warm_core * t.flow.sqrt())
                / (1.0 + 0.5 * t.flow * t.flow * (0.7 * cold_skin + 0.3 * local_cold)))
                .clamp(0.5, 90.0);
            let k = fat_k + 1.163 * flow;
            let in_w = k * (core_c - skin);
            to_skin += in_w * share;
            let conv = conv_base * t.airing;
            let dress = 0.155 * air.clothes[r];
            let dry = (skin - air.air_c) / (1.0 / (conv + 4.7) + dress);
            // Water: sweat and rain in, evaporation and drips out.
            let rate = sweat * t.sweat / spread / 3600.0;
            let water = &mut self.skin.water[r];
            let to_vapour = (vapour_kpa(skin) - vapour_air).max(0.0) / (1.0 / (16.5 * conv) + dress / 7.4);
            let covered = *water / (*water + 14.0);
            let dries = (to_vapour * covered / LATENT).min(*water / dt + rate);
            *water += (rate + air.rain - dries) * dt;
            // Runs off faster the more there is above what beads hold.
            let over = (*water - DRIP_G_M2).max(0.0) * drip_k;
            *water = (*water - over).max(0.0);
            sweat_added += rate * dt * area * share;
            dripped_added += over * area * share;
            let wet = dries * LATENT + 0.06 * to_vapour * (1.0 - covered);
            // Rain and pool water are cooler than skin.
            let douse = air.rain * 4.18 * (skin - air.air_c);
            self.skin_c[r] = (skin + (in_w - dry - wet - douse) * dt / skin_store).clamp(2.0, 42.0);
        }
        self.sweat_g += sweat_added;
        self.dripped_g += dripped_added;
        let store = 0.97 * 3600.0 * (1.0 - shell) * self.who.mass_kg / area;
        self.core_c += (made + self.shiver_w - breath_loss - to_skin) * dt / store;
    }

    fn look(&mut self, dt: f32, drive: &Drive) {
        let mean = self.skin_c.mean();
        let warm_core = (self.core_c - 36.8).max(0.0);
        let effort = ((self.vo2 - REST_VO2) / self.who.vo2_max()).clamp(0.0, 1.0);
        // Goosebumps come over a person in waves.
        let wave = 0.82 + 0.18 * (self.clock * 0.21).sin();
        // Hoist dt-dependent exponential decay factors and region-invariant terms.
        let flush_k = (decay_factor(dt, 14.0), decay_factor(dt, 45.0));
        let nip_d = decay_factor(dt, 40.0);
        let nip_k = (nip_d, nip_d);
        let goose_k = (decay_factor(dt, 1.6), decay_factor(dt, 7.0));
        let vein_k = (decay_factor(dt, 20.0), decay_factor(dt, 120.0));
        let hot = smooth(0.1, 1.6, warm_core) * 0.75 + 0.45 * smooth(0.35, 1.0, effort);
        let chill_mean = 0.9 * smooth(31.8, 29.2, mean);
        let vein_base = 0.12 + 0.55 * smooth(0.1, 1.4, warm_core);
        let embarr = drive.embarrassment.clamp(0.0, 1.0);
        let fear = self.fear;
        let pump = self.pump;
        for r in SkinRegion::ALL {
            let t = r.traits();
            let skin = self.skin_c[r];
            let cold = smooth(31.5, 24.0, skin) * (0.45 + 0.25 * t.flow.min(1.6));
            let blush = embarr
                * match r {
                    SkinRegion::Face => 1.0,
                    SkinRegion::Neck => 0.8,
                    SkinRegion::Forehead => 0.6,
                    SkinRegion::Chest => 0.45,
                    _ => 0.0,
                };
            let pale = 0.55 * fear * f32::from(u8::from(r as u8 <= SkinRegion::Neck as u8));
            let flush = ((hot * (1.0 - cold)).max(blush) * t.blush.max(0.25) - cold - pale).clamp(-1.0, 1.0);
            ease_with(&mut self.skin.flush[r], flush, flush_k);
            let raw = match r {
                SkinRegion::Face => 1.0,
                SkinRegion::Hands => 0.8,
                SkinRegion::Knees => 0.35,
                SkinRegion::Feet => 0.5,
                _ => 0.0,
            };
            ease_with(&mut self.skin.nip[r], raw * smooth(28.0, 18.0, skin), nip_k);
            let chill = smooth(31.0, 27.5, skin).max(chill_mean);
            let bumps = (chill * wave).max(fear * 0.9) * t.goose;
            ease_with(&mut self.skin.goose[r], bumps, goose_k);
            let limb = f32::from(u8::from(r as u8 >= SkinRegion::UpperArms as u8 || r == SkinRegion::Neck));
            let full = (vein_base + 0.6 * pump * (0.4 + 0.6 * limb) - 0.5 * smooth(31.0, 25.0, skin))
                .clamp(0.0, 1.0)
                * t.vein;
            ease_with(&mut self.skin.veins[r], full, vein_k);
        }
    }

    /// The heartbeat's push of blood now, 0..1.
    #[must_use]
    pub fn pulse(&self) -> f32 {
        let x = self.beat_phase;
        // A quick rise, a slower fall and a small second wave.
        let main = (-(x - 0.16).powi(2) / 0.008).exp();
        let second = 0.35 * (-(x - 0.45).powi(2) / 0.02).exp();
        (main + second).min(1.0)
    }

    /// Breathing, shivering and pump for the body-motion system.
    #[must_use]
    pub fn motion(&self) -> BodyMotion {
        self.motion_at(self.breath_phase)
    }

    /// [`Self::motion`] at another point of the breath, 0..1 from its start:
    /// for a game whose body lives faster than its clock, which counts its own
    /// breaths with [`Self::breaths_per_min`].
    #[must_use]
    pub fn motion_at(&self, breath: f32) -> BodyMotion {
        let depth = self.tidal_l() / (0.62 * self.who.lungs_l());
        // At rest breathing out takes longer than in; panting evens it out.
        let pant = smooth(18.0, 90.0, self.ventilation);
        let rise = 0.38 + 0.1 * pant;
        let p = breath.rem_euclid(1.0);
        let wave = if p < rise {
            0.5 - 0.5 * (PI * p / rise).cos()
        } else {
            let q = (p - rise) / (1.0 - rise);
            (0.5 + 0.5 * (PI * q.powf(0.8 + 0.2 * pant)).cos()).max(0.0)
        };
        // Shivering swells and fades every few seconds.
        let t = self.clock;
        let burst = 0.55 + 0.3 * (TAU * 0.19 * t).sin() + 0.15 * (TAU * 0.47 * t + 1.0).sin();
        BodyMotion {
            breath: (wave * depth).clamp(0.0, 1.0),
            tremor: (self.shiver_w / 110.0).clamp(0.0, 1.0) * burst + 0.12 * self.fear,
            tremor_hz: 8.5,
            pump: self.pump,
            pant,
        }
    }
}
