// SPDX-License-Identifier: GPL-3.0-only

//! Wave 2 (`living-face-physics-2036`) biophysical spectral skin optics:
//! Beer-Lambert epidermal/dermal chromophore absorption (Donner & Jensen 2006/2008),
//! Burley normalized subsurface diffusion (Christensen & Burley 2015),
//! live `LivingHuman` physiological modulation, and ocular cornea Schlick Fresnel
//! (`IOR = 1.336`).

#![forbid(unsafe_code)]

use core::f32::consts::PI;

use crate::skin_synth::SkinSwatch;

/// Number of spectral sampling bands across the visible spectrum.
pub const SPECTRAL_BANDS: usize = 8;

/// Visible-spectrum wavelengths (nm) hitting the exact `HbO2` (542, 577 nm) and
/// deoxy-`Hb` (555 nm) Q-band peaks while resolving melanin slope and carotene blue absorption.
pub const SPECTRAL_WAVELENGTHS_NM: [f32; SPECTRAL_BANDS] = [
    430.0, 470.0, 510.0, 542.0, 555.0, 577.0, 620.0, 670.0,
];

/// Refractive index of the human ocular cornea (Gullstrand model).
pub const CORNEA_IOR: f32 = 1.336;

/// Effective searchlight scaling factor converting true mean free path (`mfp_m`)
/// into Burley's diffuse distance parameter `d = mfp / 3.5` (Christensen & Burley 2015).
pub const BURLEY_SEARCHLIGHT_SCALE: f32 = 3.5;

/// Minimum safe radius (meters) used to keep Burley `R(r)` finite at the origin.
const MIN_BURLEY_RADIUS_M: f32 = 1e-4;

/// CIE 1931 2-deg * D65 quadrature matrix mapping 8-band spectral reflectance
/// directly to linear sRGB (IEC 61966-2-1), normalized so flat `1.0` maps to `[1.0, 1.0, 1.0]`.
const SPECTRAL_TO_LINEAR_RGB: [[f32; SPECTRAL_BANDS]; 3] = [
    // R
    [0.04953, -0.07949, -0.29561, -0.09217, 0.02883, 0.44957, 0.85624, 0.08310],
    // G
    [-0.05586, 0.01399, 0.33588, 0.32134, 0.21912, 0.22875, -0.05372, -0.00943],
    // B
    [0.45228, 0.62798, 0.02905, -0.03418, -0.02698, -0.03725, -0.01056, -0.00050],
];

/// Calibrated dimensionless optical densities at [`SPECTRAL_WAVELENGTHS_NM`].
///
/// Eumelanin follows a smooth exponential/power falloff from UV/blue into red
/// (softened by superficial epidermal forward scattering).
const EUMELANIN_SIGMA: [f32; SPECTRAL_BANDS] = [
    2.5750, 2.1079, 1.7541, 1.5296, 1.4502, 1.3287, 1.1303, 0.9493,
];

/// Pheomelanin exhibits a steeper blue-to-red falloff yielding warm peach/golden undertones.
const PHEOMELANIN_SIGMA: [f32; SPECTRAL_BANDS] = [
    1.1296, 0.8164, 0.6060, 0.4853, 0.4451, 0.3862, 0.2971, 0.2238,
];

/// Oxy-hemoglobin (`HbO2`): classic twin Q-band peaks at 542 nm & 577 nm, minimal red absorption.
const HBO2_SIGMA: [f32; SPECTRAL_BANDS] = [
    0.62, 0.26, 0.22, 0.88, 0.56, 0.92, 0.05, 0.02,
];

/// Deoxy-hemoglobin (`Hb`): broad single Q-band at 555 nm and stronger red absorption
/// (producing a cool cyanotic shift under low `SpO2` / hypoxia).
const HB_SIGMA: [f32; SPECTRAL_BANDS] = [
    0.58, 0.28, 0.28, 0.62, 0.94, 0.60, 0.34, 0.24,
];

/// Beta-carotene: blue/violet absorption peaking around 450–480 nm for subtle golden warmth.
const CAROTENE_SIGMA: [f32; SPECTRAL_BANDS] = [
    0.62, 0.92, 0.30, 0.04, 0.01, 0.00, 0.00, 0.00,
];

/// Dermal water and baseline tissue scattering absorption.
const BASELINE_WATER_SIGMA: [f32; SPECTRAL_BANDS] = [
    0.08, 0.06, 0.06, 0.05, 0.05, 0.06, 0.08, 0.11,
];

/// Stratum corneum / neutral keratin diffuse reflectance floor preventing crushed black shadows.
const KERATIN_SURFACE_FLOOR: f32 = 0.018;

/// Dermal collagen baseline scattering reflectance multiplier.
const DERMAL_SCATTER_ALBEDO: f32 = 0.95;

/// Effective dermal hemoglobin optical-path gain.
const DERMAL_BLOOD_GAIN: f32 = 1.40;

#[inline]
fn clean_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Biophysical skin chromophore concentrations feeding the 8-band Beer-Lambert model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiophysicalChromophores {
    /// Eumelanin concentration (`0.0..=1.5`; Fitzpatrick I ~`0.06` -> VI ~`0.92`).
    pub eumelanin: f32,
    /// Pheomelanin concentration (`0.0..=1.0`; warm red-golden undertone).
    pub pheomelanin: f32,
    /// Dermal blood volume fraction (`0.0..=1.0`; perfusion, default ~`0.22`).
    pub blood_volume: f32,
    /// Oxygen saturation `SpO2` / `HbO2` fraction (`0.0..=1.0`; default ~`0.97`).
    pub oxygen_sat: f32,
    /// Beta-carotene concentration (`0.0..=1.0`; golden/olive undertone, default ~`0.12`).
    pub carotene: f32,
    /// Surface sebum/sweat moisture sheen (`0.0..=1.0`; default ~`0.15`).
    pub water_sheen: f32,
}

impl Default for BiophysicalChromophores {
    fn default() -> Self {
        Self::fitzpatrick(2)
    }
}

impl BiophysicalChromophores {
    /// Returns calibrated chromophore presets for Fitzpatrick skin phototypes I–VI.
    ///
    /// Out-of-range indices are safely clamped to `1..=6`.
    #[must_use]
    pub fn fitzpatrick(type_num: u8) -> Self {
        match type_num.clamp(1, 6) {
            1 => Self {
                eumelanin: 0.06,
                pheomelanin: 0.07,
                blood_volume: 0.21,
                oxygen_sat: 0.97,
                carotene: 0.06,
                water_sheen: 0.14,
            },
            2 => Self {
                eumelanin: 0.14,
                pheomelanin: 0.10,
                blood_volume: 0.22,
                oxygen_sat: 0.97,
                carotene: 0.09,
                water_sheen: 0.15,
            },
            3 => Self {
                eumelanin: 0.26,
                pheomelanin: 0.13,
                blood_volume: 0.22,
                oxygen_sat: 0.97,
                carotene: 0.12,
                water_sheen: 0.15,
            },
            4 => Self {
                eumelanin: 0.42,
                pheomelanin: 0.15,
                blood_volume: 0.22,
                oxygen_sat: 0.97,
                carotene: 0.13,
                water_sheen: 0.16,
            },
            5 => Self {
                eumelanin: 0.64,
                pheomelanin: 0.16,
                blood_volume: 0.21,
                oxygen_sat: 0.97,
                carotene: 0.12,
                water_sheen: 0.17,
            },
            _ => Self {
                eumelanin: 0.92,
                pheomelanin: 0.14,
                blood_volume: 0.20,
                oxygen_sat: 0.97,
                carotene: 0.10,
                water_sheen: 0.18,
            },
        }
    }

    /// Guards against `NaN`/`inf` and clamps all chromophore concentrations to physical bounds.
    #[must_use]
    pub fn sanitize(self) -> Self {
        Self {
            eumelanin: clean_clamp(self.eumelanin, 0.0, 1.5, 0.14),
            pheomelanin: clean_clamp(self.pheomelanin, 0.0, 1.0, 0.10),
            blood_volume: clean_clamp(self.blood_volume, 0.0, 1.0, 0.22),
            oxygen_sat: clean_clamp(self.oxygen_sat, 0.0, 1.0, 0.97),
            carotene: clean_clamp(self.carotene, 0.0, 1.0, 0.12),
            water_sheen: clean_clamp(self.water_sheen, 0.0, 1.0, 0.15),
        }
    }

    /// Evaluates the 8-band spectral skin reflectance curve via Beer-Lambert absorption
    /// through a double-pass epidermis and perfused dermal scattering layer.
    #[must_use]
    pub fn evaluate_spectrum(&self) -> [f32; SPECTRAL_BANDS] {
        let c = self.sanitize();
        let mut out = [0.0f32; SPECTRAL_BANDS];
        for i in 0..SPECTRAL_BANDS {
            let tau_epi = c.eumelanin * EUMELANIN_SIGMA[i]
                + c.pheomelanin * PHEOMELANIN_SIGMA[i]
                + c.carotene * CAROTENE_SIGMA[i];
            let t_epi = (-tau_epi).exp();

            let hb_eff = c.oxygen_sat * HBO2_SIGMA[i] + (1.0 - c.oxygen_sat) * HB_SIGMA[i];
            let tau_derm = DERMAL_BLOOD_GAIN * c.blood_volume * hb_eff + BASELINE_WATER_SIGMA[i];
            let t_derm = (-tau_derm).exp();

            out[i] = KERATIN_SURFACE_FLOOR + DERMAL_SCATTER_ALBEDO * (t_epi * t_epi) * t_derm;
        }
        out
    }

    /// Integrates the Beer-Lambert spectral reflectance into linear-light sRGB in `[0.01, 0.98]`.
    #[must_use]
    pub fn evaluate_skin_rgb(&self) -> [f32; 3] {
        let spec = self.evaluate_spectrum();
        let mut rgb = [0.0f32; 3];
        for (ch, weights) in SPECTRAL_TO_LINEAR_RGB.iter().enumerate() {
            let mut acc = 0.0f32;
            for i in 0..SPECTRAL_BANDS {
                acc += weights[i] * spec[i];
            }
            rgb[ch] = clean_clamp(acc, 0.01, 0.98, 0.5);
        }
        rgb
    }

    /// Modulates chromophore concentrations from live `foreplay-skin` / `LivingHuman` vitals.
    ///
    /// - `flush` in `-1.0..=1.0`: positive values dilate dermal capillaries (raising
    ///   `blood_volume`); negative values blanch/vasoconstrict toward pale skin.
    /// - `spo2` in `0.0..=1.0`: arterial/capillary oxygen saturation (`HbO2` fraction).
    /// - `sweat` in `0.0..=1.0`: raises surface `water_sheen`.
    #[must_use]
    pub fn modulate_from_living(&self, flush: f32, spo2: f32, sweat: f32) -> Self {
        let base = self.sanitize();
        let fl = clean_clamp(flush, -1.0, 1.0, 0.0);
        let sat = if spo2.is_finite() {
            spo2.clamp(0.0, 1.0)
        } else {
            base.oxygen_sat
        };
        let sw = clean_clamp(sweat, 0.0, 1.0, 0.0);

        let blood_volume = if fl >= 0.0 {
            base.blood_volume + (1.0 - base.blood_volume) * (fl * 0.65)
        } else {
            base.blood_volume * (1.0 + fl * 0.72)
        };
        let water_sheen = base.water_sheen + (1.0 - base.water_sheen) * (sw * 0.85);

        Self {
            eumelanin: base.eumelanin,
            pheomelanin: base.pheomelanin,
            blood_volume,
            oxygen_sat: sat,
            carotene: base.carotene,
            water_sheen,
        }
        .sanitize()
    }

    /// Converts these biophysical chromophores into a [`SkinSwatch`] for `MatsynthSkinSpec`
    /// and CPU/GPU skin shaders.
    #[must_use]
    pub fn to_skin_swatch(&self) -> SkinSwatch {
        let c = self.sanitize();
        let base_linear_rgb = c.evaluate_skin_rgb();

        let melanin_sample = Self {
            eumelanin: (c.eumelanin + 0.38).min(1.5),
            ..c
        };
        let flush_sample = Self {
            blood_volume: (c.blood_volume + 0.42).min(1.0),
            oxygen_sat: c.oxygen_sat.max(0.92),
            ..c
        };

        SkinSwatch {
            base_linear_rgb,
            melanin_tint: melanin_sample.evaluate_skin_rgb(),
            flush_tint: flush_sample.evaluate_skin_rgb(),
            melanin_strength: (0.14 + 0.28 * c.eumelanin).clamp(0.08, 0.45),
            flush_strength: (0.10 + 0.36 * c.blood_volume).clamp(0.06, 0.55),
        }
    }
}

/// Normalized Burley subsurface diffusion reflectance profile (Christensen & Burley 2015).
///
/// Exact radial form per RGB channel:
/// `R(r) = A * s * (exp(-s * r) + exp(-s * r / 3)) / (8 * PI * r)`
/// where `s = BURLEY_SEARCHLIGHT_SCALE / mfp_m` preserves exact total integral `A`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurleyDiffusionProfile {
    /// Linear-light diffuse surface reflectance `A`.
    pub albedo_rgb: [f32; 3],
    /// Per-channel scattering mean free path in meters (`[R, G, B]`).
    /// Red scatters farthest (~`3.8 mm`) for natural subsurface ear/cheek/nose glow.
    pub mfp_m: [f32; 3],
}

impl Default for BurleyDiffusionProfile {
    fn default() -> Self {
        Self::from_chromophores(&BiophysicalChromophores::default())
    }
}

impl BurleyDiffusionProfile {
    /// Derives a physically calibrated diffusion profile from skin chromophores.
    ///
    /// Higher melanin attenuates diffuse reflectance `A` and slightly tightens
    /// shallow scatter distances while preserving the crimson-dominated `R > G > B` halo.
    #[must_use]
    pub fn from_chromophores(c: &BiophysicalChromophores) -> Self {
        let s = c.sanitize();
        let albedo_rgb = s.evaluate_skin_rgb();
        let mel_atten = 1.0 - 0.32 * (s.eumelanin / 1.5).clamp(0.0, 1.0);
        let blood_boost = 1.0 + 0.14 * s.blood_volume;
        Self {
            albedo_rgb,
            mfp_m: [
                0.0038 * mel_atten * blood_boost,
                0.0014 * mel_atten,
                0.0007 * mel_atten,
            ],
        }
    }

    /// Evaluates normalized radial diffusion reflectance `R(r)` at distance `radius_m` (meters).
    ///
    /// Safely clamps non-positive, zero, or non-finite radii so output is always finite and `>= 0`.
    #[must_use]
    pub fn eval_rgb(&self, radius_m: f32) -> [f32; 3] {
        let r = if radius_m.is_finite() {
            radius_m.max(MIN_BURLEY_RADIUS_M)
        } else {
            MIN_BURLEY_RADIUS_M
        };
        let denom = 8.0 * PI * r;
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let a = clean_clamp(self.albedo_rgb[i], 0.0, 1.0, 0.0);
            let mfp = if self.mfp_m[i].is_finite() && self.mfp_m[i] > 1e-6 {
                self.mfp_m[i]
            } else {
                1e-6
            };
            let s = BURLEY_SEARCHLIGHT_SCALE / mfp;
            let sr = s * r;
            let val = a * s * ((-sr).exp() + (-sr / 3.0).exp()) / denom;
            out[i] = if val.is_finite() && val >= 0.0 {
                val
            } else {
                0.0
            };
        }
        out
    }

    /// Fast analytic wrap-lighting + crimson-shifted backlit subsurface helper for
    /// CPU portrait renderers and preview shaders.
    ///
    /// - `ndotl`: dot product `N · L` in `-1.0..=1.0`.
    /// - `thickness_norm`: normalized local tissue thickness (`0.0` thin ear/nostril, `1.0` thick cheek).
    #[must_use]
    pub fn subsurface_wrap_rgb(&self, ndotl: f32, thickness_norm: f32) -> [f32; 3] {
        let nl = clean_clamp(ndotl, -1.0, 1.0, 0.0);
        let thick = clean_clamp(thickness_norm, 0.0, 1.0, 0.5);
        let max_mfp = self.mfp_m[0]
            .max(self.mfp_m[1])
            .max(self.mfp_m[2])
            .max(1e-6);

        let back = (-nl).max(0.0);
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let a = clean_clamp(self.albedo_rgb[i], 0.0, 1.0, 0.0);
            let mfp = if self.mfp_m[i].is_finite() && self.mfp_m[i] > 1e-6 {
                self.mfp_m[i]
            } else {
                1e-6
            };
            let norm_scatter = (mfp / max_mfp).clamp(0.05, 1.0);
            let wrap = 0.55 * norm_scatter;
            let diffuse_wrap = ((nl + wrap) / (1.0 + wrap)).clamp(0.0, 1.0);

            // Beer-Lambert optical attenuation through thin backlit features (ears, wings of nose).
            let optical_depth = (0.35 + 2.4 * thick) / norm_scatter;
            let transmit = back * (-optical_depth).exp() * 0.85;

            let v = a * (diffuse_wrap + transmit);
            out[i] = if v.is_finite() {
                v.clamp(0.0, 2.0)
            } else {
                0.0
            };
        }
        out
    }
}

/// Normal-incidence Schlick base reflectance `F0` for the ocular cornea (`IOR = 1.336`).
#[must_use]
pub fn cornea_f0() -> f32 {
    let num = CORNEA_IOR - 1.0;
    let den = CORNEA_IOR + 1.0;
    let r = num / den;
    r * r
}

/// Schlick Fresnel approximation for the ocular cornea (`IOR = 1.336`).
///
/// `cos_theta` is clamped to `[0.0, 1.0]`, returning `F0 ≈ 0.02069` at normal incidence
/// (`cos_theta = 1.0`) and `1.0` at grazing angle (`cos_theta = 0.0`).
#[must_use]
pub fn cornea_fresnel_schlick(cos_theta: f32) -> f32 {
    let c = clean_clamp(cos_theta, 0.0, 1.0, 1.0);
    let f0 = cornea_f0();
    let m = 1.0 - c;
    let m2 = m * m;
    (f0 + (1.0 - f0) * m2 * m2 * m).clamp(0.0, 1.0)
}
