// SPDX-License-Identifier: GPL-3.0-only

//! How much oxygen and carbon dioxide blood carries, and how acid it is.
//!
//! Sources:
//! * Oxygen against its pressure: Severinghaus 1979, "Simple, accurate
//!   equations for human blood O2 dissociation computations"
//!   (doi 10.1152/jappl.1979.46.3.599): `S = 1 / (23400 / (p^3 + 150 p) + 1)`,
//!   good to about 0.5 % saturation over the whole curve.
//! * Where the curve sits when blood is warm or acid: the standard Bohr
//!   factors, `dlog10(p50)/dpH = -0.48` and `+0.024 per C`, as in Severinghaus
//!   1979 and Kelman 1966.
//! * Carbon dioxide carried: the Douglas/Kelman form, fitted here as content
//!   against pressure and saturation.
//! * Acid-base: Henderson-Hasselbalch, `pH = 6.1 + log10(HCO3 / (0.03 PCO2))`.
//!
//! Everything is per litre of blood unless a name says otherwise. Oxygen
//! volumes are millilitres at standard temperature and pressure, dry.

/// Oxygen a gram of haemoglobin carries when full, mL (Hüfner's number).
pub const HUFNER: f32 = 1.34;
/// Oxygen dissolved in plasma, mL per litre of blood per mmHg.
pub const O2_SOLUBILITY: f32 = 0.031;

/// Saturation (0..1) of haemoglobin at this oxygen pressure, for blood at
/// `ph` and `temp_c`.
#[must_use]
pub fn saturation(po2_mmhg: f32, ph: f32, temp_c: f32) -> f32 {
    let p = virtual_po2(po2_mmhg.max(0.0), ph, temp_c);
    let s = 1.0 / (23_400.0 / (p * p * p + 150.0 * p) + 1.0);
    s.clamp(0.0, 1.0)
}

/// The oxygen pressure this blood behaves as if it had at pH 7.4 and 37 C.
fn virtual_po2(po2: f32, ph: f32, temp_c: f32) -> f32 {
    let shift = -0.48 * (ph - 7.4) + 0.024 * (temp_c - 37.0);
    po2 * 10f32.powf(-shift)
}

/// Oxygen pressure, mmHg, at this saturation: [`saturation`] run backwards.
#[must_use]
pub fn po2_at(saturation_0_1: f32, ph: f32, temp_c: f32) -> f32 {
    let s = saturation_0_1.clamp(1.0e-4, 0.999_9);
    // Severinghaus' own inverse, in terms of the virtual pressure.
    let a = 23_400.0 * s / (1.0 - s);
    let mut p = 26.0_f32;
    for _ in 0..40 {
        let f = p * p * p + 150.0 * p - a;
        let d = 3.0 * p * p + 150.0;
        p = (p - f / d).max(0.01);
    }
    let shift = -0.48 * (ph - 7.4) + 0.024 * (temp_c - 37.0);
    p * 10f32.powf(shift)
}

/// Oxygen in a litre of blood, mL.
#[must_use]
pub fn o2_content(hb_g_dl: f32, po2_mmhg: f32, ph: f32, temp_c: f32) -> f32 {
    HUFNER * hb_g_dl * 10.0 * saturation(po2_mmhg, ph, temp_c) + O2_SOLUBILITY * po2_mmhg.max(0.0)
}

/// The oxygen pressure that goes with this much oxygen in a litre of blood.
///
/// [`o2_content`] climbs with pressure the whole way, so this is found by
/// halving the interval: steady even above full saturation, where all that is
/// left is the little that stays dissolved.
#[must_use]
pub fn o2_pressure(hb_g_dl: f32, content_ml_l: f32, ph: f32, temp_c: f32) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 800.0_f32);
    for _ in 0..42 {
        let mid = 0.5 * (lo + hi);
        if o2_content(hb_g_dl, mid, ph, temp_c) < content_ml_l {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Carbon dioxide in a litre of blood, mL, as pressure and oxygen saturation
/// set it. The Haldane effect is in the `0.18 (1 - s)` term: blood that has
/// given up its oxygen carries more carbon dioxide at the same pressure.
#[must_use]
pub fn co2_content(pco2_mmhg: f32, saturation_0_1: f32, ph: f32) -> f32 {
    let p = pco2_mmhg.max(1.0);
    let bicarb = bicarbonate(p, ph);
    // Dissolved plus bound, as millilitres per litre (22.26 mL per mmol).
    (bicarb * 22.26 + 0.0301 * p * 22.26 * 0.75)
        * (1.0 + 0.18 * (1.0 - saturation_0_1.clamp(0.0, 1.0)))
}

/// Bicarbonate, mmol/L, from pressure and pH (Henderson-Hasselbalch).
#[must_use]
pub fn bicarbonate(pco2_mmhg: f32, ph: f32) -> f32 {
    (0.0301 * pco2_mmhg.max(1.0) * 10f32.powf(ph - 6.1)).clamp(1.0, 50.0)
}

/// pH from carbon dioxide pressure and bicarbonate.
#[must_use]
pub fn ph(pco2_mmhg: f32, bicarbonate_mmol: f32) -> f32 {
    6.1 + (bicarbonate_mmol.max(1.0) / (0.0301 * pco2_mmhg.max(1.0))).log10()
}

/// Oxygen pressure in the gas at the bottom of the lungs, mmHg: the alveolar
/// gas equation, with `r` the respiratory exchange ratio.
#[must_use]
pub fn alveolar_o2(inspired_o2_mmhg: f32, paco2_mmhg: f32, r: f32) -> f32 {
    (inspired_o2_mmhg
        - paco2_mmhg / r.max(0.3) * (1.0 - inspired_o2_mmhg / 713.0 * (1.0 - r.max(0.3))))
    .max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curve_passes_through_its_landmarks() {
        // Classic points: 97 % at 100 mmHg, 75 % at 40, 50 % at 26.6.
        assert!((saturation(100.0, 7.4, 37.0) - 0.975).abs() < 0.015);
        assert!((saturation(40.0, 7.4, 37.0) - 0.75).abs() < 0.02);
        assert!((saturation(26.6, 7.4, 37.0) - 0.5).abs() < 0.02);
    }

    #[test]
    fn acid_and_warm_blood_lets_oxygen_go() {
        let cold = saturation(40.0, 7.4, 37.0);
        let hot = saturation(40.0, 7.2, 39.0);
        assert!(hot < cold - 0.08, "{hot} vs {cold}");
    }

    #[test]
    fn pressure_and_content_agree_both_ways() {
        for p in [20.0, 40.0, 60.0, 100.0, 140.0] {
            let c = o2_content(15.0, p, 7.4, 37.0);
            assert!(
                (o2_pressure(15.0, c, 7.4, 37.0) - p).abs() < 0.5,
                "{p} -> {c}"
            );
        }
    }

    #[test]
    fn resting_arterial_blood_holds_about_200_ml_a_litre() {
        let c = o2_content(15.0, 95.0, 7.4, 37.0);
        assert!((195.0..215.0).contains(&c), "{c}");
    }
}
