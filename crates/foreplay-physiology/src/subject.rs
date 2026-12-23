// SPDX-License-Identifier: GPL-3.0-only

//! Who the body belongs to, and the few whole-body numbers everything else is
//! built on.
//!
//! Sources are named per field. Where a number is our own estimate it says so.

/// A person's fixed make-up. Everything that changes over seconds or minutes
/// lives in [`crate::Physiology`], not here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Subject {
    pub mass_kg: f32,
    pub height_m: f32,
    /// Body fat fraction, 0.04..0.55.
    pub body_fat: f32,
    /// 0 female .. 1 male. Blood volume, haemoglobin and lung size follow it.
    pub sex: f32,
    pub age_years: f32,
    /// 0 untrained .. 1 endurance athlete. Sets resting heart rate, the most
    /// oxygen the body can use, heart size and how much blood it holds.
    pub fitness: f32,
    /// Haemoglobin, g/dL. `None` takes the usual value for the sex.
    pub haemoglobin: Option<f32>,
}

impl Default for Subject {
    fn default() -> Self {
        Self {
            mass_kg: 70.0,
            height_m: 1.72,
            body_fat: 0.22,
            sex: 0.5,
            age_years: 30.0,
            fitness: 0.45,
            haemoglobin: None,
        }
    }
}

impl Subject {
    /// A trained man of 85 kg, near the cycling study this model is checked
    /// against (Mortensen et al. 2008, 13 trained men, 84.7 kg, VO2max
    /// 4.7 L/min).
    #[must_use]
    pub fn trained_man() -> Self {
        Self {
            mass_kg: 85.0,
            height_m: 1.88,
            body_fat: 0.12,
            sex: 1.0,
            age_years: 28.0,
            // Gives the 4.6 L/min they measured as these men's most.
            fitness: 0.63,
            haemoglobin: Some(15.3),
        }
    }

    /// Skin area, m^2 (Du Bois).
    #[must_use]
    pub fn area_m2(&self) -> f32 {
        0.202 * self.mass_kg.powf(0.425) * self.height_m.powf(0.725)
    }

    /// Haemoglobin, g/dL.
    #[must_use]
    pub fn hb_g_dl(&self) -> f32 {
        self.haemoglobin.unwrap_or(13.6 + 1.6 * self.sex)
    }

    /// Blood the body holds, litres (Nadler, Hidalgo & Bloch 1962, with a
    /// trained person's larger volume added on top: endurance training raises
    /// it by roughly a tenth).
    #[must_use]
    pub fn blood_l(&self) -> f32 {
        let (h, w) = (self.height_m, self.mass_kg);
        let man = 0.3669 * h * h * h + 0.032_19 * w + 0.6041;
        let woman = 0.3561 * h * h * h + 0.033_08 * w + 0.1833;
        (woman + (man - woman) * self.sex.clamp(0.0, 1.0))
            * (1.0 + 0.12 * (self.fitness - 0.45).max(0.0))
    }

    /// Most oxygen the body can take up, mL/kg/min.
    #[must_use]
    pub fn vo2_max_ml_kg(&self) -> f32 {
        (30.0 + 34.0 * self.fitness + 6.0 * (self.sex - 0.5))
            * (1.0 - 0.006 * (self.age_years - 30.0).max(0.0))
    }

    /// Most oxygen the body can take up, L/min.
    #[must_use]
    pub fn vo2_max_l(&self) -> f32 {
        self.vo2_max_ml_kg() * self.mass_kg * 1.0e-3
    }

    /// Oxygen used lying still, L/min: 3.5 mL/kg/min of fat-free mass plus a
    /// little for the fat (the "1 MET" convention, which overstates rest in
    /// heavy people).
    #[must_use]
    pub fn vo2_rest_l(&self) -> f32 {
        let lean = self.mass_kg * (1.0 - self.body_fat);
        (3.9 * lean + 1.0 * (self.mass_kg - lean)) * 1.0e-3
    }

    /// Muscle the body carries, kg (estimate from lean mass: a little under
    /// half of it in an average adult).
    #[must_use]
    pub fn muscle_kg(&self) -> f32 {
        self.mass_kg * (1.0 - self.body_fat) * 0.52
    }

    /// Heart rate lying still, beats per minute.
    #[must_use]
    pub fn heart_rest(&self) -> f32 {
        76.0 - 26.0 * self.fitness.clamp(0.0, 1.0)
    }

    /// Highest heart rate, beats per minute (Tanaka et al. 2001).
    #[must_use]
    pub fn heart_max(&self) -> f32 {
        208.0 - 0.7 * self.age_years
    }

    /// Blood the heart moves in a minute lying still, L/min (cardiac index
    /// 3.0 L/min/m^2).
    #[must_use]
    pub fn cardiac_output_rest_l(&self) -> f32 {
        3.0 * self.area_m2()
    }

    /// Vital capacity, litres (estimate, scaled by height).
    #[must_use]
    pub fn lungs_l(&self) -> f32 {
        (3.7 + 1.5 * self.sex) * (self.height_m / 1.70).powi(2)
    }
}

/// What the body is breathing and where it stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    /// Air pressure, mmHg (760 at sea level).
    pub pressure_mmhg: f32,
    /// Oxygen fraction of dry air, 0.2093 in the open.
    pub oxygen_fraction: f32,
    /// Carbon dioxide fraction breathed in (0 in the open; raise it for a
    /// closed space).
    pub co2_fraction: f32,
    pub air_c: f32,
}

impl Default for Air {
    fn default() -> Self {
        Self::sea_level()
    }
}

impl Air {
    #[must_use]
    pub fn sea_level() -> Self {
        Self {
            pressure_mmhg: 760.0,
            oxygen_fraction: 0.2093,
            co2_fraction: 0.0,
            air_c: 21.0,
        }
    }

    /// Open air at this height above the sea, metres (the US Standard
    /// Atmosphere up to 11 km).
    #[must_use]
    pub fn at_altitude(metres: f32) -> Self {
        let p = 760.0 * (1.0 - 2.255_77e-5 * metres.max(0.0)).powf(5.2559);
        Self {
            pressure_mmhg: p,
            air_c: 21.0 - 0.0065 * metres.max(0.0),
            ..Self::sea_level()
        }
    }

    /// Oxygen pressure breathed in, mmHg, once the air is wet and warm
    /// (saturated vapour at 37 C is 47 mmHg).
    #[must_use]
    pub fn inspired_o2_mmhg(&self) -> f32 {
        (self.pressure_mmhg - 47.0).max(0.0) * self.oxygen_fraction
    }

    /// Carbon dioxide pressure breathed in, mmHg.
    #[must_use]
    pub fn inspired_co2_mmhg(&self) -> f32 {
        (self.pressure_mmhg - 47.0).max(0.0) * self.co2_fraction
    }
}
