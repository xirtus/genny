// SPDX-License-Identifier: GPL-3.0-only

//! Joining this model to living skin.
//!
//! The two meet at one place: this crate owns the heart, the breathing, the
//! blood and how tired the body is; `foreplay-skin` owns heat, sweat and what
//! the skin looks like. [`LivingBody`] runs them as one loop, so there is
//! never a second set of heart and breathing numbers to go stale.
//!
//! Living skin is MPL-2.0 and this crate is GPL-3.0-only, so the join only
//! goes this way: skin knows nothing about physiology, and anything that links
//! this crate takes on its licence.

use crate::{Activity, PelvicTissueDrive, Physiology, RegionalPlugin, Subject};
use foreplay_skin::{Drive, Physique, SkinRegion, Surroundings, Vitals};

/// One body, with its insides and its skin kept in step.
#[derive(Clone, Debug)]
pub struct LivingBody {
    /// Heart, vessels, breathing, blood, muscle.
    pub inside: Physiology,
    /// Heat, sweat, flush, veins, goosebumps.
    pub skin: Vitals,
}

impl LivingBody {
    #[must_use]
    pub fn new(who: Subject) -> Self {
        let skin = Vitals::new(Physique {
            mass_kg: who.mass_kg,
            height_m: who.height_m,
            body_fat: who.body_fat,
            sex: who.sex,
            age_years: who.age_years,
            fitness: who.fitness,
        });
        Self {
            inside: Physiology::new(who),
            skin,
        }
    }

    /// Moves both on by `dt` seconds.
    ///
    /// The skin's own heart, breathing and oxygen numbers are overwritten with
    /// this model's, and its core temperature is handed back the other way, so
    /// the heat it works out is what the circulation feels.
    pub fn step(&mut self, dt: f32, doing: &Activity, air: &Surroundings) {
        let mut doing = *doing;
        doing.core_c = Some(self.skin.core_c);
        // Sweat is water leaving the blood.
        let before = self.skin.sweat_g;
        self.inside.advance(dt, &doing);
        self.sync_skin(dt, &doing, air, before);
    }

    /// Same as [`Self::step`], additionally running regional plugins inside
    /// [`Physiology::advance_with_plugins`] and returning any sanitized
    /// [`PelvicTissueDrive`].
    pub fn step_with_plugins(
        &mut self,
        dt: f32,
        doing: &Activity,
        air: &Surroundings,
        plugins: &mut [&mut dyn RegionalPlugin],
    ) -> Option<PelvicTissueDrive> {
        let mut doing = *doing;
        doing.core_c = Some(self.skin.core_c);
        let before = self.skin.sweat_g;
        let drive = self.inside.advance_with_plugins(dt, &doing, plugins);
        self.sync_skin(dt, &doing, air, before);
        drive
    }

    fn sync_skin(&mut self, dt: f32, doing: &Activity, air: &Surroundings, sweat_before_g: f32) {
        let drive = Drive {
            oxygen: (self.inside.vo2_l * 1000.0 / self.inside.who.mass_kg - crate::REST_VO2)
                .max(0.0),
            airflow_ms: 0.0,
            fear: doing.fear,
            embarrassment: 0.0,
        };
        self.skin.advance(dt, &drive, air);
        self.skin.heart_bpm = self.inside.blood.heart_bpm;
        self.skin.ventilation = self.inside.breath.ventilation;
        self.skin.vo2 = self.inside.vo2_l * 1000.0 / self.inside.who.mass_kg;
        // Sweat comes out of the body's water, and about a third of what is
        // lost comes out of the blood itself.
        let sweated_l = ((self.skin.sweat_g - sweat_before_g) * 1.0e-3).max(0.0);
        self.inside.blood.add_fluid(-0.35 * sweated_l);
    }

    /// How flushed, wet and veiny each part of the skin is now.
    #[must_use]
    pub fn look(&self, region: SkinRegion) -> (f32, f32, f32) {
        (
            self.skin.skin.flush[region],
            self.skin.skin.water[region],
            self.skin.skin.veins[region],
        )
    }
}
