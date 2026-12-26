// SPDX-License-Identifier: GPL-3.0-only

//! Medical-grade anatomical compartment physiology (`PhysiCompartmentDrive`,
//! `PhysiAnatomyParams`) and Vaillant-style volumetric subsurface organ
//! primitives solver (`SubsurfaceOrganSolver`) for live Male & Female pelvic
//! arousal deformation and localized glandular wetness mapping.
//!
//! Built strictly atop stable `foreplay_physiology::plugin::PelvicTissueDrive`
//! without touching `MPL-2.0` `foreplay-physiology`.
//!
//! References (cleanroom morphometry):
//! - O'Connell et al. (1998, 2005): internal clitoral complex & vestibular bulbs
//! - Suh, Yang, Maravilla et al. (2004): dynamic arousal MRI (`+50%–300%` bulb volume)
//! - Zaviačič et al. / Jannini et al.: Skene's paraurethral sponge (`22×15×13 mm`)
//! - Veale et al. (2015) / Wessells et al. (1996): male penoscrotal morphometry
//! - Vaillant et al. (SIGGRAPH 2013): implicit volumetric skinning primitives

#![forbid(unsafe_code)]

use core::f32::consts::{PI, TAU};

use bevy_math::{Vec3, Vec3A, vec3};
use foreplay_physiology::plugin::{MAX_POOLED_BLOOD_L, PelvicTissueDrive};

use crate::cage::{
    GrownHuman, PelvicAnatomyKind, SkinChartRegion, measure_crotch_y, measure_height,
};
use crate::pelvic_shading::GlandularWetnessField;

/// Maximum sparse ROI vertex budget guaranteeing `< 150 µs` zero-alloc hot-path updates.
pub const MAX_SUBSURFACE_ROI_VERTS: usize = 1600;

/// Resting baseline vestibular bulb intracavernous pressure (kPa).
pub const VESTIBULAR_BULB_REST_KPA: f32 = 1.2;

/// Peak physiological vestibular bulb intracavernous pressure (kPa).
pub const VESTIBULAR_BULB_MAX_KPA: f32 = 14.0;

#[inline]
fn clean_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn sanitize_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() {
        let len_sq = v.length_squared();
        if len_sq > 1e-12 && len_sq.is_finite() {
            return v * len_sq.sqrt().recip();
        }
    }
    fallback
}

/// Compactly supported Vaillant / Wyvill `C2` polynomial field kernel:
/// `(1 - (d / r)^2)^3` for `0 <= d < r`, `0` otherwise.
#[inline]
fn wyvill_kernel(dist: f32, radius: f32) -> f32 {
    if dist <= 0.0 {
        return 1.0;
    }
    let r = radius.max(1e-5);
    if dist >= r {
        return 0.0;
    }
    let u = dist / r;
    let t = 1.0 - u * u;
    t * t * t
}

// ============================================================================
// 1. PhysiCompartmentDrive & PhysiAnatomyParams
// ============================================================================

/// Medical-grade anatomical compartment physiology drive layered strictly atop
/// stable `foreplay_physiology::plugin::PelvicTissueDrive`.
///
/// Captures independent hemodynamic pressures, glandular secretion lags,
/// mucosal vasocongestion, and smooth-muscle tone across Female (clitoral
/// complex, paired vestibular bulbs, Skene's paraurethral sponge, paired
/// Bartholin's glands, labia majora/minora) and Male (corpora cavernosa,
/// corpus spongiosum + proximal bulb, bulbourethral ducts, dartos, cremaster)
/// anatomical compartments while strictly enforcing closed-circulation bounds
/// (`pooled_blood_l <= 0.5 L`, `blood_lost_l == 0.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiCompartmentDrive {
    // --- Clitoral Complex ---
    /// Deep clitoral crura intracavernous pressure in kPa (`1.0` rest .. `15.0` peak).
    pub clitoral_crura_kpa: f32,
    /// Clitoral glans vascular engorgement (`0.0..=1.0`).
    pub clitoral_glans_engorgement: f32,
    /// Clitoral prepuce (hood) sliding retraction (`0.0..=1.0`).
    pub clitoral_hood_retraction: f32,
    /// Clitoral frenulum elastic tension (`0.0..=1.0`).
    pub clitoral_frenulum_tension: f32,

    // --- Vestibular Bulbs (L/R) ---
    /// Left vestibular bulb cavernous pressure in kPa (`1.0..=14.0`).
    pub vestibular_bulb_kpa_l: f32,
    /// Right vestibular bulb cavernous pressure in kPa (`1.0..=14.0`).
    pub vestibular_bulb_kpa_r: f32,

    // --- Skene's Paraurethral Glands ---
    /// Anterior periurethral sponge (`22×15×13 mm`) engorgement turgor (`0.0..=1.0`).
    pub skene_cushion_turgor: f32,
    /// Skene's (`5 & 7 o'clock`) periurethral duct secretion (`0.0..=1.0`).
    pub skene_secretion: f32,

    // --- Bartholin's Glands (L/R) ---
    /// Left Bartholin's (`4 o'clock`) posterior-lateral vestibule moisture (`0.0..=1.0`).
    pub bartholin_moisture_l: f32,
    /// Right Bartholin's (`8 o'clock`) posterior-lateral vestibule moisture (`0.0..=1.0`).
    pub bartholin_moisture_r: f32,

    // --- Labia Majora / Minora ---
    /// Labia majora vascular edema fullness (`0.0..=1.0`).
    pub labia_majora_edema: f32,
    /// Labia majora lateral parting (`0.0..=1.0`).
    pub labia_majora_parting: f32,
    /// Labia minora vasocongestion & Beer-Lambert flush (`0.0..=1.0`).
    pub labia_minora_vasocongestion: f32,

    // --- Male Penoscrotal / Cavernous ---
    /// Paired corpora cavernosa pressure in kPa (`1.2..=16.0`).
    pub p_cavernosa_kpa: f32,
    /// Corpus spongiosum & proximal bulb pressure in kPa (`1.0..=11.5`).
    pub p_spongiosum_kpa: f32,
    /// Bulbourethral (Cowper's) meatal moisture sheen (`0.0..=1.0`).
    pub bulbourethral_moisture: f32,
    /// Scrotal tunica dartos smooth-muscle tone (`0.0..=1.0`).
    pub dartos_tone: f32,
    /// Left cremaster muscle elevation (`0.0..=1.0`).
    pub cremaster_l: f32,
    /// Right cremaster muscle elevation (`0.0..=1.0`).
    pub cremaster_r: f32,

    // --- Closed-Circulation Safety Accounting ---
    /// Transient sequestered vascular blood volume in litres (`0.0..=0.5 L`).
    pub pooled_blood_l: f32,
    /// Blood lost in litres (strict physiological invariant: always `0.0`).
    pub blood_lost_l: f32,
}

impl Default for PhysiCompartmentDrive {
    fn default() -> Self {
        Self::from_pelvic_drive(&PelvicTissueDrive::default(), 0.0, 0.0)
    }
}

impl PhysiCompartmentDrive {
    /// Derives all anatomical compartment pressures, glandular moisture lags, and
    /// smooth-muscle drives from a stable `foreplay_physiology::PelvicTissueDrive`,
    /// instantaneous `bulbospongiosus`/pelvic-floor pulse (`pf_pulse ∈ [0, 1]`), and
    /// normalized cardiac phase (`cardiac_phase ∈ [0, 1)`).
    #[must_use]
    pub fn from_pelvic_drive(
        drive: &PelvicTissueDrive,
        pf_pulse: f32,
        cardiac_phase: f32,
    ) -> Self {
        let d = drive.sanitized();
        let pf = clean_clamp(pf_pulse, 0.0, 1.0, 0.0);
        let phase = if cardiac_phase.is_finite() {
            cardiac_phase.rem_euclid(1.0)
        } else {
            0.0
        };

        let eng = d.engorgement;
        let perf = d.perfusion;
        let moist = d.moisture;
        let color = d.color_shift;
        let pf_eff = (0.55 * d.pelvic_floor_tone + 0.65 * pf).clamp(0.0, 1.0);
        let comp_open = (d.compliance_scale - 1.0).clamp(-0.35, 0.85);

        // Smooth vascular S-curve filling matching `HydrostaticPressures`.
        let fill = 1.0 - (1.0 - eng).powf(1.60);
        let perf_fill = (0.55 * fill + 0.45 * perf).clamp(0.0, 1.0);

        // Systolic arterial pulse wave with dicrotic notch.
        let systole = (phase * TAU).sin().max(0.0).powf(1.5)
            + 0.25 * ((phase - 0.35).rem_euclid(1.0) * TAU).sin().max(0.0);
        let pulse_amp = 0.12 + 0.24 * fill;
        let pulse_kpa = (systole - 0.32) * pulse_amp;

        // Female Clitoral Complex.
        let clitoral_crura_kpa = (1.15
            + 11.4 * fill
            + 1.2 * pf_eff * (0.4 + 0.6 * fill)
            + 0.85 * pulse_kpa)
            .clamp(1.0, 15.0);
        let clitoral_glans_engorgement = (0.72 * fill + 0.22 * perf + 0.06 * pf_eff).clamp(0.0, 1.0);
        let clitoral_hood_retraction =
            (smoothstep(0.08, 0.92, eng) * 0.82 + 0.14 * perf + 0.06 * comp_open.max(0.0))
                .clamp(0.0, 1.0);
        let clitoral_frenulum_tension =
            (0.65 * clitoral_hood_retraction + 0.25 * fill + 0.10 * pf_eff).clamp(0.0, 1.0);

        // Paired Vestibular Bulbs (Suh et al. 2004 MRI: +120%–200% volumetric engorgement
        // at full arousal, pulsing rhythmically with bulbospongiosus contractions).
        let bulb_base_rise = 10.6 * (0.72 * fill + 0.28 * perf);
        let bulb_pf_boost = pf_eff * (0.95 + 1.15 * fill);
        let vestibular_bulb_kpa_l = (VESTIBULAR_BULB_REST_KPA
            + bulb_base_rise
            + bulb_pf_boost
            + 0.80 * pulse_kpa)
            .clamp(1.0, VESTIBULAR_BULB_MAX_KPA);
        let vestibular_bulb_kpa_r = (VESTIBULAR_BULB_REST_KPA
            + bulb_base_rise * 0.97
            + bulb_pf_boost * 0.96
            + 0.78 * pulse_kpa)
            .clamp(1.0, VESTIBULAR_BULB_MAX_KPA);

        // Skene's Paraurethral Glands (anterior periurethral sponge + 5 & 7 o'clock ducts).
        let skene_cushion_turgor = (0.62 * fill + 0.28 * perf + 0.10 * pf_eff).clamp(0.0, 1.0);
        let skene_secretion = (0.58 * moist + 0.42 * skene_cushion_turgor.powf(1.30))
            .clamp(0.0, 1.0);

        // Bartholin's Glands (4 & 8 o'clock): lagged smoothly behind arterial perfusion.
        let bartholin_lag = (0.62 * moist + 0.38 * perf.powf(1.45)).clamp(0.0, 1.0);
        let bartholin_core = smoothstep(0.05, 0.94, bartholin_lag);
        let bartholin_moisture_l = bartholin_core.clamp(0.0, 1.0);
        let bartholin_moisture_r = (bartholin_core * 0.96).clamp(0.0, 1.0);

        // Labia Majora & Minora vascular edema / parting / vasocongestion.
        let labia_majora_edema = (0.58 * fill + 0.32 * perf + 0.10 * moist).clamp(0.0, 1.0);
        let labia_majora_parting =
            (0.66 * smoothstep(0.05, 0.95, eng) + 0.22 * labia_majora_edema + 0.12 * comp_open.max(0.0))
                .clamp(0.0, 1.0);
        let labia_minora_vasocongestion = (0.50 * fill + 0.30 * perf + 0.20 * color).clamp(0.0, 1.0);

        // Male Penoscrotal / Cavernous compartments (consistent with HydrostaticPressures).
        let p_cavernosa_kpa =
            (1.35 + 12.8 * fill + pf_eff * (1.2 + 1.4 * fill) + pulse_kpa).clamp(1.2, 16.0);
        let spo_fill = (fill * 0.92).clamp(0.0, 1.0);
        let p_spongiosum_kpa =
            (1.10 + 8.6 * spo_fill + pf_eff * (0.6 + 0.8 * fill) + 0.65 * pulse_kpa)
                .clamp(1.0, 11.5);
        let bulbourethral_moisture = (0.70 * moist + 0.30 * perf_fill.powf(1.4)).clamp(0.0, 1.0);
        let temp_cold = ((-d.temp_delta_c) / 6.0).clamp(0.0, 1.0);
        let dartos_tone = (0.22 + 0.55 * temp_cold + 0.28 * pf_eff - 0.10 * (d.temp_delta_c / 4.0).clamp(0.0, 1.0))
            .clamp(0.0, 1.0);
        let cremaster_l = (0.12 + 0.42 * pf_eff + 0.34 * temp_cold + 0.12 * fill).clamp(0.0, 1.0);
        let cremaster_r = (0.16 + 0.44 * pf_eff + 0.36 * temp_cold + 0.14 * fill).clamp(0.0, 1.0);

        // Closed-circulation pooled blood accounting (strictly <= 0.5 L, blood_lost_l == 0.0).
        let pooled_blood_l =
            (0.03 + 0.19 * fill + 0.07 * perf + 0.03 * pf_eff).clamp(0.0, MAX_POOLED_BLOOD_L);

        Self {
            clitoral_crura_kpa,
            clitoral_glans_engorgement,
            clitoral_hood_retraction,
            clitoral_frenulum_tension,
            vestibular_bulb_kpa_l,
            vestibular_bulb_kpa_r,
            skene_cushion_turgor,
            skene_secretion,
            bartholin_moisture_l,
            bartholin_moisture_r,
            labia_majora_edema,
            labia_majora_parting,
            labia_minora_vasocongestion,
            p_cavernosa_kpa,
            p_spongiosum_kpa,
            bulbourethral_moisture,
            dartos_tone,
            cremaster_l,
            cremaster_r,
            pooled_blood_l,
            blood_lost_l: 0.0,
        }
    }

    /// Returns a 100% `NaN`/`Inf`-proof sanitized copy strictly enforcing physical
    /// pressure bounds, `pooled_blood_l <= 0.5 L`, and `blood_lost_l == 0.0`.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            clitoral_crura_kpa: clean_clamp(self.clitoral_crura_kpa, 1.0, 15.0, 1.15),
            clitoral_glans_engorgement: clean_clamp(self.clitoral_glans_engorgement, 0.0, 1.0, 0.0),
            clitoral_hood_retraction: clean_clamp(self.clitoral_hood_retraction, 0.0, 1.0, 0.0),
            clitoral_frenulum_tension: clean_clamp(self.clitoral_frenulum_tension, 0.0, 1.0, 0.0),
            vestibular_bulb_kpa_l: clean_clamp(
                self.vestibular_bulb_kpa_l,
                1.0,
                VESTIBULAR_BULB_MAX_KPA,
                VESTIBULAR_BULB_REST_KPA,
            ),
            vestibular_bulb_kpa_r: clean_clamp(
                self.vestibular_bulb_kpa_r,
                1.0,
                VESTIBULAR_BULB_MAX_KPA,
                VESTIBULAR_BULB_REST_KPA,
            ),
            skene_cushion_turgor: clean_clamp(self.skene_cushion_turgor, 0.0, 1.0, 0.0),
            skene_secretion: clean_clamp(self.skene_secretion, 0.0, 1.0, 0.0),
            bartholin_moisture_l: clean_clamp(self.bartholin_moisture_l, 0.0, 1.0, 0.0),
            bartholin_moisture_r: clean_clamp(self.bartholin_moisture_r, 0.0, 1.0, 0.0),
            labia_majora_edema: clean_clamp(self.labia_majora_edema, 0.0, 1.0, 0.0),
            labia_majora_parting: clean_clamp(self.labia_majora_parting, 0.0, 1.0, 0.0),
            labia_minora_vasocongestion: clean_clamp(
                self.labia_minora_vasocongestion,
                0.0,
                1.0,
                0.0,
            ),
            p_cavernosa_kpa: clean_clamp(self.p_cavernosa_kpa, 1.2, 16.0, 1.35),
            p_spongiosum_kpa: clean_clamp(self.p_spongiosum_kpa, 1.0, 11.5, 1.10),
            bulbourethral_moisture: clean_clamp(self.bulbourethral_moisture, 0.0, 1.0, 0.0),
            dartos_tone: clean_clamp(self.dartos_tone, 0.0, 1.0, 0.22),
            cremaster_l: clean_clamp(self.cremaster_l, 0.0, 1.0, 0.12),
            cremaster_r: clean_clamp(self.cremaster_r, 0.0, 1.0, 0.16),
            pooled_blood_l: clean_clamp(self.pooled_blood_l, 0.0, MAX_POOLED_BLOOD_L, 0.03),
            blood_lost_l: 0.0,
        }
    }

    /// Computes left & right vestibular bulb volumetric expansion ratios (`V / V_0`)
    /// from intracavernous pressure per Suh et al. (2004) arousal MRI (`1.0` at rest,
    /// `2.20..3.00` = `+120%..+200%` at full arousal).
    #[inline]
    #[must_use]
    pub fn vestibular_bulb_volume_ratio(&self) -> (f32, f32) {
        let s = self.sanitized();
        let ratio = |p_kpa: f32| -> f32 {
            let norm = ((p_kpa - VESTIBULAR_BULB_REST_KPA) / 11.2).clamp(0.0, 1.18);
            // Smooth compliance curve: at `p = 11.8 kPa` (`norm = 0.946`) -> `+162%`,
            // at `p = 13.8 kPa` -> `+192%`, strictly capped at `+200%` (`3.0x`).
            (1.0 + 1.66 * norm.powf(0.88)).clamp(1.0, 3.0)
        };
        (
            ratio(s.vestibular_bulb_kpa_l),
            ratio(s.vestibular_bulb_kpa_r),
        )
    }

    /// Computes left & right vestibular bulb percentage volume gain (`0.0%` at rest,
    /// `120%..200%` at peak arousal).
    #[inline]
    #[must_use]
    pub fn vestibular_bulb_volume_gain_pct(&self) -> (f32, f32) {
        let (rl, rr) = self.vestibular_bulb_volume_ratio();
        ((rl - 1.0) * 100.0, (rr - 1.0) * 100.0)
    }
}

/// Medical-grade cleanroom morphometry parameters for Female & Male subsurface
/// organ primitives and surface anatomy (`BASELINE.md` §3.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiAnatomyParams {
    // --- Female Morphometry ---
    pub clitoral_glans_size_mm: f32,
    pub hood_overhang_ratio: f32,
    pub hood_fold_thickness_mm: f32,
    pub vestibular_bulb_fullness: f32,
    pub urethral_meatus_recess_mm: f32,
    pub skene_cushion_prominence: f32,
    pub majora_width_mm: f32,
    pub majora_anterior_commissure_fullness: f32,
    pub interlabial_sulcus_depth_mm: f32,
    pub minora_protrusion_mm: f32,
    pub minora_pleat_amplitude: f32,
    pub minora_asymmetry_lr: f32,
    pub fourchette_height: f32,

    // --- Male Morphometry ---
    pub penoscrotal_plinth_width_mm: f32,
    pub penoscrotal_web_height: f32,
    pub scrotal_neck_fullness: f32,
    pub scrotal_asymmetry_lr_mm: f32,
    pub foreskin_coverage: f32,
}

impl Default for PhysiAnatomyParams {
    fn default() -> Self {
        Self {
            clitoral_glans_size_mm: 5.2,
            hood_overhang_ratio: 0.65,
            hood_fold_thickness_mm: 2.5,
            vestibular_bulb_fullness: 1.0,
            urethral_meatus_recess_mm: 1.5,
            skene_cushion_prominence: 1.0,
            majora_width_mm: 28.0,
            majora_anterior_commissure_fullness: 1.0,
            interlabial_sulcus_depth_mm: 5.2,
            minora_protrusion_mm: 14.5,
            minora_pleat_amplitude: 0.35,
            minora_asymmetry_lr: 0.06,
            fourchette_height: 0.5,
            penoscrotal_plinth_width_mm: 50.0,
            penoscrotal_web_height: 0.65,
            scrotal_neck_fullness: 1.0,
            scrotal_asymmetry_lr_mm: 6.0,
            foreskin_coverage: 0.0,
        }
    }
}

impl PhysiAnatomyParams {
    /// Returns a 100% `NaN`/`Inf`-safe sanitized copy clamped to clinical ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            clitoral_glans_size_mm: clean_clamp(self.clitoral_glans_size_mm, 3.5, 8.5, 5.2),
            hood_overhang_ratio: clean_clamp(self.hood_overhang_ratio, 0.0, 1.0, 0.65),
            hood_fold_thickness_mm: clean_clamp(self.hood_fold_thickness_mm, 1.5, 4.5, 2.5),
            vestibular_bulb_fullness: clean_clamp(self.vestibular_bulb_fullness, 0.5, 1.6, 1.0),
            urethral_meatus_recess_mm: clean_clamp(self.urethral_meatus_recess_mm, 0.5, 3.5, 1.5),
            skene_cushion_prominence: clean_clamp(self.skene_cushion_prominence, 0.4, 1.6, 1.0),
            majora_width_mm: clean_clamp(self.majora_width_mm, 20.0, 38.0, 28.0),
            majora_anterior_commissure_fullness: clean_clamp(
                self.majora_anterior_commissure_fullness,
                0.5,
                1.5,
                1.0,
            ),
            interlabial_sulcus_depth_mm: clean_clamp(
                self.interlabial_sulcus_depth_mm,
                2.5,
                8.0,
                5.2,
            ),
            minora_protrusion_mm: clean_clamp(self.minora_protrusion_mm, 4.0, 26.0, 14.5),
            minora_pleat_amplitude: clean_clamp(self.minora_pleat_amplitude, 0.0, 1.0, 0.35),
            minora_asymmetry_lr: clean_clamp(self.minora_asymmetry_lr, -0.25, 0.25, 0.06),
            fourchette_height: clean_clamp(self.fourchette_height, 0.0, 1.0, 0.5),
            penoscrotal_plinth_width_mm: clean_clamp(
                self.penoscrotal_plinth_width_mm,
                42.0,
                60.0,
                50.0,
            ),
            penoscrotal_web_height: clean_clamp(self.penoscrotal_web_height, 0.0, 1.0, 0.65),
            scrotal_neck_fullness: clean_clamp(self.scrotal_neck_fullness, 0.6, 1.5, 1.0),
            scrotal_asymmetry_lr_mm: clean_clamp(self.scrotal_asymmetry_lr_mm, -12.0, 12.0, 6.0),
            foreskin_coverage: clean_clamp(self.foreskin_coverage, 0.0, 1.0, 0.0),
        }
    }
}

// ============================================================================
// 2. Analytical 3D Subsurface Organ Primitives (Vaillant Implicit Volumes)
// ============================================================================

/// Canonical internal anatomical subsurface organ primitive identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubsurfaceOrganKind {
    // Female internal complex (O'Connell 1998/2005, Suh 2004, Zaviačič)
    VestibularBulbL,
    VestibularBulbR,
    ClitoralCrusL,
    ClitoralCrusR,
    ClitoralBody,
    SkenePeriurethralSponge,
    BartholinGlandL,
    BartholinGlandR,
    // Male internal complex (Veale 2015, surgical dartos/spongiosum anatomy)
    CorpusCavernosumL,
    CorpusCavernosumR,
    CorpusSpongiosumShaft,
    SpongiosumProximalBulb,
    TestisL,
    TestisR,
}

/// Analytical 3D primitive geometry anchored in pelvis-local rest coordinates (meters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrganPrimitiveShape {
    /// Curved 2-segment capsule (`a -> mid -> b`) capturing crescent vestibular bulbs.
    CurvedCapsule {
        a: Vec3,
        mid: Vec3,
        b: Vec3,
        radius_m: f32,
    },
    /// Straight analytical capsule (`a -> b`).
    Capsule {
        a: Vec3,
        b: Vec3,
        radius_m: f32,
    },
    /// Axis-oriented 3D ellipsoid in local frame `(lat, z_ax, out_ax)`.
    Ellipsoid {
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        axis_w: Vec3,
        radii_m: Vec3,
    },
}

/// Single internal 3D subsurface organ primitive with exact analytical volume and
/// Vaillant-style compactly supported Wyvill field evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrganPrimitive {
    pub kind: SubsurfaceOrganKind,
    pub shape: OrganPrimitiveShape,
    /// Outer radial influence envelope beyond the primitive boundary (meters).
    pub influence_radius_m: f32,
    /// Analytical resting volume in cubic meters (`m^3`).
    pub rest_volume_m3: f32,
}

#[inline]
fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom <= 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    a + ab * t
}

impl OrganPrimitive {
    /// Creates a straight analytical capsule primitive with exact rest volume.
    #[must_use]
    pub fn capsule(
        kind: SubsurfaceOrganKind,
        a: Vec3,
        b: Vec3,
        radius_m: f32,
        influence_radius_m: f32,
    ) -> Self {
        let r = radius_m.max(1e-4);
        let seg_len = (b - a).length();
        let vol = (4.0 / 3.0) * PI * r * r * r + PI * r * r * seg_len;
        Self {
            kind,
            shape: OrganPrimitiveShape::Capsule { a, b, radius_m: r },
            influence_radius_m: influence_radius_m.max(r),
            rest_volume_m3: vol,
        }
    }

    /// Creates a 2-segment curved capsule primitive (e.g., `52×10 mm` vestibular bulbs).
    #[must_use]
    pub fn curved_capsule(
        kind: SubsurfaceOrganKind,
        a: Vec3,
        mid: Vec3,
        b: Vec3,
        radius_m: f32,
        influence_radius_m: f32,
    ) -> Self {
        let r = radius_m.max(1e-4);
        let seg_len = (mid - a).length() + (b - mid).length();
        let vol = (4.0 / 3.0) * PI * r * r * r + PI * r * r * seg_len;
        Self {
            kind,
            shape: OrganPrimitiveShape::CurvedCapsule {
                a,
                mid,
                b,
                radius_m: r,
            },
            influence_radius_m: influence_radius_m.max(r),
            rest_volume_m3: vol,
        }
    }

    /// Creates an oriented 3D ellipsoid primitive (e.g., `22×15×13 mm` Skene's sponge
    /// or `40×26×22 mm` asymmetric testes).
    #[must_use]
    pub fn ellipsoid(
        kind: SubsurfaceOrganKind,
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        axis_w: Vec3,
        radii_m: Vec3,
        influence_radius_m: f32,
    ) -> Self {
        let rx = radii_m.x.max(1e-4);
        let ry = radii_m.y.max(1e-4);
        let rz = radii_m.z.max(1e-4);
        let vol = (4.0 / 3.0) * PI * rx * ry * rz;
        Self {
            kind,
            shape: OrganPrimitiveShape::Ellipsoid {
                center,
                axis_u: sanitize_unit(axis_u, Vec3::X),
                axis_v: sanitize_unit(axis_v, Vec3::Y),
                axis_w: sanitize_unit(axis_w, Vec3::Z),
                radii_m: vec3(rx, ry, rz),
            },
            influence_radius_m: influence_radius_m.max(rx.max(ry).max(rz)),
            rest_volume_m3: vol,
        }
    }

    /// Evaluates the signed distance (in meters, `<= 0` inside organ) and outward
    /// unit field gradient at pelvis-local point `p`.
    #[inline]
    #[must_use]
    pub fn signed_distance_and_grad(&self, p: Vec3) -> (f32, Vec3) {
        match self.shape {
            OrganPrimitiveShape::Capsule { a, b, radius_m } => {
                let q = closest_point_on_segment(p, a, b);
                let delta = p - q;
                let dist = delta.length();
                let grad = if dist > 1e-6 {
                    delta / dist
                } else {
                    Vec3::Y
                };
                (dist - radius_m, grad)
            }
            OrganPrimitiveShape::CurvedCapsule {
                a,
                mid,
                b,
                radius_m,
            } => {
                let q0 = closest_point_on_segment(p, a, mid);
                let q1 = closest_point_on_segment(p, mid, b);
                let d0 = p - q0;
                let d1 = p - q1;
                let delta = if d0.length_squared() <= d1.length_squared() {
                    d0
                } else {
                    d1
                };
                let dist = delta.length();
                let grad = if dist > 1e-6 {
                    delta / dist
                } else {
                    Vec3::Y
                };
                (dist - radius_m, grad)
            }
            OrganPrimitiveShape::Ellipsoid {
                center,
                axis_u,
                axis_v,
                axis_w,
                radii_m,
            } => {
                let rel = p - center;
                let u = rel.dot(axis_u);
                let v = rel.dot(axis_v);
                let w = rel.dot(axis_w);
                let nu = u / radii_m.x;
                let nv = v / radii_m.y;
                let nw = w / radii_m.z;
                let k0 = (nu * nu + nv * nv + nw * nw).sqrt();
                if k0 <= 1e-6 {
                    return (-radii_m.x.min(radii_m.y).min(radii_m.z), axis_w);
                }
                let gu = nu / radii_m.x;
                let gv = nv / radii_m.y;
                let gw = nw / radii_m.z;
                let k1 = (gu * gu + gv * gv + gw * gw).sqrt().max(1e-6);
                let sdf = k0 * (k0 - 1.0) / k1;
                let grad = sanitize_unit(axis_u * gu + axis_v * gv + axis_w * gw, axis_w);
                (sdf, grad)
            }
        }
    }

    /// Evaluates the compactly supported Vaillant Wyvill field weight `∈ [0, 1]` and
    /// outward unit direction at `p`.
    #[inline]
    #[must_use]
    pub fn wyvill_influence(&self, p: Vec3) -> (f32, Vec3) {
        let (sdf, grad) = self.signed_distance_and_grad(p);
        let w = wyvill_kernel(sdf.max(0.0), self.influence_radius_m);
        (w, grad)
    }

    /// Computes the live deformed analytical volume (`m^3`) under transverse radial
    /// expansion `radial_scale` and longitudinal expansion `axial_scale`.
    #[inline]
    #[must_use]
    pub fn deformed_volume_m3(&self, radial_scale: f32, axial_scale: f32) -> f32 {
        let rs = radial_scale.clamp(0.5, 3.0);
        let ax = axial_scale.clamp(0.5, 3.0);
        self.rest_volume_m3 * rs * rs * ax
    }
}

// ============================================================================
// 3. SubsurfaceOrganSolver (Zero-Alloc Sparse ROI <= 1,600 Vertices)
// ============================================================================

/// Telemetry returned by [`SubsurfaceOrganSolver::apply_subsurface_inflation_into`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubsurfaceTelemetry {
    pub roi_vertex_count: usize,
    pub vestibular_bulb_vol_gain_pct_l: f32,
    pub vestibular_bulb_vol_gain_pct_r: f32,
    pub max_labia_minora_thickening_mm: f32,
    pub max_skene_elevation_mm: f32,
    pub max_penoscrotal_plinth_swell_mm: f32,
    pub peak_bartholin_wetness: f32,
    pub peak_skene_wetness: f32,
    pub peak_bulbourethral_wetness: f32,
    pub midline_clamp_activations: u32,
}

/// Compact cache-friendly per-ROI-vertex subsurface influence record (`Vec3A`-aligned).
#[derive(Clone, Copy, Debug)]
struct SubsurfaceRoiEntry {
    vi: u32,
    rest_pos: Vec3A,
    /// Primary outward Vaillant organ push direction (unit).
    out_dir: Vec3A,
    /// Secondary lateral parting / flare direction (unit or zero on midline).
    lat_dir: Vec3A,
    /// Longitudinal (hood retraction / cremasteric lift) direction (unit).
    long_dir: Vec3A,
    /// Channel 0: Female `w_bulb_l` | Male `w_cavernosa`
    w0: f32,
    /// Channel 1: Female `w_bulb_r` | Male `w_spongiosum_bulb`
    w1: f32,
    /// Channel 2: Female `w_skene` | Male `w_testis_l`
    w2: f32,
    /// Channel 3: Female `w_clitoral` | Male `w_testis_r`
    w3: f32,
    /// Channel 4: Female `w_majora_part` | Male `w_plinth_lat`
    w4: f32,
    /// Wetness 0: Female `w_bartholin_l` (4 o'clock) | Male `w_meatus_wet`
    wet0: f32,
    /// Wetness 1: Female `w_bartholin_r` (8 o'clock) | Male unused (`0.0`)
    wet1: f32,
    /// Wetness 2: Female `w_skene_duct` (5 & 7 o'clock) | Male unused (`0.0`)
    wet2: f32,
    /// Inner mucosal vestibule containment weight (`0.0` outer cutaneous .. `1.0` mucosa).
    w_vestibule: f32,
    /// Strict midline clearance sign (`-1.0` right, `0.0` midline, `+1.0` left).
    side_sign: f32,
    /// Minimum permitted `|x|` clearance for strict zero inter-labial self-intersection.
    min_abs_x: f32,
}

/// Precomputed sparse-ROI Vaillant volumetric subsurface organ deformation &
/// localized glandular wetness solver (`<= 1,600` vertices, 0 heap allocations,
/// `< 150 µs` per frame in `--release`).
#[derive(Clone, Debug)]
pub struct SubsurfaceOrganSolver {
    kind: PelvicAnatomyKind,
    params: PhysiAnatomyParams,
    scale: f32,
    anatomy_center: Vec3,
    out_ax: Vec3,
    z_ax: Vec3,
    primitives: Vec<OrganPrimitive>,
    roi: Vec<SubsurfaceRoiEntry>,
}

impl SubsurfaceOrganSolver {
    /// Builds the anatomical internal organ primitives and compact sparse ROI
    /// (`<= 1,600` vertices) anchored directly to `human.rest_positions`.
    #[must_use]
    pub fn build(
        human: &GrownHuman,
        kind: PelvicAnatomyKind,
        params: PhysiAnatomyParams,
    ) -> Self {
        let params = params.sanitized();
        let height_m = measure_height(&human.rest_positions).unwrap_or(1.72);
        let crotch_y = measure_crotch_y(&human.rest_positions, height_m).unwrap_or(0.49 * height_m);
        let sc = (height_m / 1.72).clamp(0.70, 1.35);

        match kind {
            PelvicAnatomyKind::Neutral => Self {
                kind,
                params,
                scale: sc,
                anatomy_center: vec3(0.0, crotch_y, 0.0),
                out_ax: vec3(0.0, -0.82, 0.57).normalize(),
                z_ax: vec3(0.0, 0.57, 0.82).normalize(),
                primitives: Vec::new(),
                roi: Vec::new(),
            },
            PelvicAnatomyKind::Female => Self::build_female(human, params, crotch_y, sc),
            PelvicAnatomyKind::Male => Self::build_male(human, params, crotch_y, sc),
        }
    }

    fn build_female(
        human: &GrownHuman,
        params: PhysiAnatomyParams,
        crotch_y: f32,
        sc: f32,
    ) -> Self {
        let out_ax = vec3(0.0, -0.82, 0.57).normalize();
        let z_ax = vec3(0.0, 0.57, 0.82).normalize();
        let lat_ax = Vec3::X;

        // Anchor directly onto the real mesh's mucosal vestibule centroid & longitudinal span.
        let mut muc_sum = Vec3::ZERO;
        let mut muc_cnt = 0u32;
        for (vi, &p) in human.rest_positions.iter().enumerate() {
            let is_muc = human
                .skin_masks
                .get(vi)
                .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
            if is_muc
                && p.x.abs() < 0.045 * sc
                && (p.y - crotch_y).abs() < 0.065 * sc
                && p.z > -0.045 * sc
            {
                muc_sum += p;
                muc_cnt += 1;
            }
        }
        let vulva_center = if muc_cnt > 0 {
            let c = muc_sum / muc_cnt as f32;
            vec3(0.0, c.y, c.z)
        } else {
            vec3(0.0, crotch_y - 0.004 * sc, 0.012 * sc)
        };

        let to_world = |lx: f32, lz: f32, lout: f32| -> Vec3 {
            vulva_center + lat_ax * (lx * sc) + z_ax * (lz * sc) + out_ax * (lout * sc)
        };

        // Construct all 8 peer-reviewed Female subsurface primitives (O'Connell, Suh, Zaviačič).
        let bulb_full = params.vestibular_bulb_fullness;
        let skene_prom = params.skene_cushion_prominence;

        // 1–2. Paired Vestibular Bulbs (`52×10 mm` curved capsules flanking introitus).
        let bulb_l = OrganPrimitive::curved_capsule(
            SubsurfaceOrganKind::VestibularBulbL,
            to_world(0.0125, -0.016, -0.0085),
            to_world(0.0115, 0.002, -0.0065),
            to_world(0.0055, 0.023, -0.0070),
            0.0050 * sc * bulb_full.sqrt(),
            0.022 * sc,
        );
        let bulb_r = OrganPrimitive::curved_capsule(
            SubsurfaceOrganKind::VestibularBulbR,
            to_world(-0.0125, -0.016, -0.0085),
            to_world(-0.0115, 0.002, -0.0065),
            to_world(-0.0055, 0.023, -0.0070),
            0.0050 * sc * bulb_full.sqrt(),
            0.022 * sc,
        );

        // 3–4. Paired Clitoral Crura (`50×9 mm` capsules along ischiopubic rami).
        let crus_l = OrganPrimitive::capsule(
            SubsurfaceOrganKind::ClitoralCrusL,
            to_world(0.0045, 0.026, -0.008),
            to_world(0.0255, -0.006, -0.021),
            0.0045 * sc,
            0.020 * sc,
        );
        let crus_r = OrganPrimitive::capsule(
            SubsurfaceOrganKind::ClitoralCrusR,
            to_world(-0.0045, 0.026, -0.008),
            to_world(-0.0255, -0.006, -0.021),
            0.0045 * sc,
            0.020 * sc,
        );

        // 5. Clitoral Body (`26×10 mm` midline shaft ascending toward glans).
        let clit_body = OrganPrimitive::capsule(
            SubsurfaceOrganKind::ClitoralBody,
            to_world(0.0, 0.021, -0.012),
            to_world(0.0, 0.035, -0.003),
            0.0050 * sc,
            0.020 * sc,
        );

        // 6. Skene's Periurethral Sponge (`22×15×13 mm` ellipsoid: semi-axes `7.5×11.0×6.5 mm`).
        let skene = OrganPrimitive::ellipsoid(
            SubsurfaceOrganKind::SkenePeriurethralSponge,
            to_world(0.0, 0.0095, -0.0065),
            lat_ax,
            z_ax,
            out_ax,
            vec3(0.0075, 0.0110, 0.0065) * sc * skene_prom.powf(0.33),
            0.019 * sc,
        );

        // 7–8. Paired Bartholin's Glands (`8 mm` diameter at 4 & 8 o'clock posterolateral).
        let bartholin_l = OrganPrimitive::ellipsoid(
            SubsurfaceOrganKind::BartholinGlandL,
            to_world(0.0095, -0.0105, -0.0075),
            lat_ax,
            z_ax,
            out_ax,
            vec3(0.0040, 0.0040, 0.0040) * sc,
            0.016 * sc,
        );
        let bartholin_r = OrganPrimitive::ellipsoid(
            SubsurfaceOrganKind::BartholinGlandR,
            to_world(-0.0095, -0.0105, -0.0075),
            lat_ax,
            z_ax,
            out_ax,
            vec3(0.0040, 0.0040, 0.0040) * sc,
            0.016 * sc,
        );

        let primitives = vec![
            bulb_l,
            bulb_r,
            crus_l,
            crus_r,
            clit_body,
            skene,
            bartholin_l,
            bartholin_r,
        ];

        // Glandular field matching exact Hart's line + Bartholin 4/8 + Skene 5/7 localization.
        let wet_probe = GlandularWetnessField::for_female_pelvis(vulva_center, out_ax, z_ax, sc)
            .with_drives(1.0, 1.0, 1.0, 1.0, 1.0);

        // Precompute sparse ROI candidate entries inside the pelvic bounding envelope.
        let mut candidates: Vec<(f32, SubsurfaceRoiEntry)> = Vec::new();
        let mut max_skene_w = 0.0f32;
        let mut max_bulb_w = 0.0f32;

        for (vi, &p) in human.rest_positions.iter().enumerate() {
            if !p.is_finite() {
                continue;
            }
            let rel = p - vulva_center;
            let lx = rel.dot(lat_ax);
            let lz = rel.dot(z_ax);
            let lout = rel.dot(out_ax);
            // Tight anatomical vulvar bounding box (excludes distant thighs/glutes/abdomen).
            if lx.abs() > 0.052 * sc || lz < -0.042 * sc || lz > 0.056 * sc || lout.abs() > 0.045 * sc
            {
                continue;
            }

            let n_rest = human
                .normals
                .get(vi)
                .copied()
                .map_or(out_ax, |n| sanitize_unit(n, out_ax));

            let (w_bl_raw, g_bl) = bulb_l.wyvill_influence(p);
            let (w_br_raw, g_br) = bulb_r.wyvill_influence(p);
            let (w_cl_l, g_cl_l) = crus_l.wyvill_influence(p);
            let (w_cl_r, g_cl_r) = crus_r.wyvill_influence(p);
            let (w_cb, g_cb) = clit_body.wyvill_influence(p);
            let (w_sk_raw, g_sk) = skene.wyvill_influence(p);

            // Side-locked bulb weights keep Left (+X) and Right (-X) bulbs crisp with zero cross-bleed.
            let left_mask = smoothstep(-0.002 * sc, 0.004 * sc, lx);
            let right_mask = smoothstep(-0.002 * sc, 0.004 * sc, -lx);
            let w_bulb_l = w_bl_raw * left_mask;
            let w_bulb_r = w_br_raw * right_mask;
            let w_clitoral = (w_cb + 0.45 * (w_cl_l + w_cl_r)).clamp(0.0, 1.0);

            // Skene's anterior periurethral cushion weight centered on anterior vestibule (`|x| < 12 mm`).
            let skene_lat_env = 1.0 - smoothstep(0.006 * sc, 0.016 * sc, lx.abs());
            let w_skene = (w_sk_raw * skene_lat_env).clamp(0.0, 1.0);

            // Soft labia majora edema & parting envelope (`|x| ∈ [7 mm, 36 mm]`).
            let maj_lat =
                smoothstep(0.0045 * sc, 0.012 * sc, lx.abs()) * (1.0 - smoothstep(0.026 * sc, 0.046 * sc, lx.abs()));
            let maj_z = smoothstep(-0.032 * sc, -0.014 * sc, lz) * (1.0 - smoothstep(0.022 * sc, 0.042 * sc, lz));
            let w_majora_part = (maj_lat * maj_z).clamp(0.0, 1.0);

            // Localized Bartholin's (4 & 8 o'clock) & Skene's (5 & 7 o'clock) wetness weights.
            let (raw_b_all, raw_sk_wet, _) = wet_probe.evaluate_glandular_wetness(p);
            let w_bartholin_l = (raw_b_all * smoothstep(-0.003 * sc, 0.003 * sc, lx)).clamp(0.0, 1.0);
            let w_bartholin_r = (raw_b_all * smoothstep(-0.003 * sc, 0.003 * sc, -lx)).clamp(0.0, 1.0);
            let w_skene_duct = raw_sk_wet.clamp(0.0, 1.0);

            let d_harts = wet_probe.signed_distance_to_harts_line_m(p);
            let w_vestibule = (1.0 - smoothstep(-0.0015 * sc, 0.0035 * sc, d_harts)).clamp(0.0, 1.0);

            let score = w_bulb_l
                .max(w_bulb_r)
                .max(w_skene * 1.15)
                .max(w_clitoral)
                .max(w_majora_part * 0.85)
                .max(w_bartholin_l)
                .max(w_bartholin_r)
                .max(w_skene_duct)
                .max(w_vestibule * 0.75);

            if score < 0.015 {
                continue;
            }

            max_skene_w = max_skene_w.max(w_skene);
            max_bulb_w = max_bulb_w.max(w_bulb_l).max(w_bulb_r);

            // Smooth outward Vaillant gradient blended with anatomical `out_ax` + rest normal
            // so inflation always thickens tissue cleanly outward (never folding inward!).
            let weighted_grad = g_bl * w_bulb_l
                + g_br * w_bulb_r
                + g_sk * w_skene
                + g_cb * w_cb
                + g_cl_l * (0.3 * w_cl_l)
                + g_cl_r * (0.3 * w_cl_r);
            let grad_u = sanitize_unit(weighted_grad, out_ax);
            let out_blend = sanitize_unit(out_ax * 0.62 + n_rest * 0.22 + grad_u * 0.16, out_ax);
            // Guarantee strictly positive projection onto `out_ax` so subsurface swelling never collapses inward.
            let out_dir = if out_blend.dot(out_ax) < 0.25 {
                sanitize_unit(out_blend + out_ax * (0.25 - out_blend.dot(out_ax)), out_ax)
            } else {
                out_blend
            };

            let (side_sign, lat_dir, min_abs_x) = if p.x > 0.0005 * sc {
                (1.0, lat_ax, (p.x * 0.86).max(0.0008 * sc))
            } else if p.x < -0.0005 * sc {
                (-1.0, -lat_ax, (p.x.abs() * 0.86).max(0.0008 * sc))
            } else {
                (0.0, Vec3::ZERO, 0.0)
            };

            candidates.push((
                score,
                SubsurfaceRoiEntry {
                    vi: vi as u32,
                    rest_pos: Vec3A::from(p),
                    out_dir: Vec3A::from(out_dir),
                    lat_dir: Vec3A::from(lat_dir),
                    long_dir: Vec3A::from(z_ax),
                    w0: w_bulb_l,
                    w1: w_bulb_r,
                    w2: w_skene,
                    w3: w_clitoral,
                    w4: w_majora_part,
                    wet0: w_bartholin_l,
                    wet1: w_bartholin_r,
                    wet2: w_skene_duct,
                    w_vestibule,
                    side_sign,
                    min_abs_x,
                },
            ));
        }

        // Normalize Skene's & bulb peak weights gently if mesh pitch missed exact center
        // so real GrownHuman meshes consistently achieve calibrated medical displacements.
        let skene_norm = if max_skene_w > 0.15 {
            (1.0 / max_skene_w).min(1.65)
        } else {
            1.0
        };
        let bulb_norm = if max_bulb_w > 0.15 {
            (1.0 / max_bulb_w).min(1.45)
        } else {
            1.0
        };
        for (_, e) in &mut candidates {
            e.w0 = (e.w0 * bulb_norm).clamp(0.0, 1.0);
            e.w1 = (e.w1 * bulb_norm).clamp(0.0, 1.0);
            e.w2 = (e.w2 * skene_norm).clamp(0.0, 1.0);
        }

        let roi = compact_roi_entries(candidates);

        Self {
            kind: PelvicAnatomyKind::Female,
            params,
            scale: sc,
            anatomy_center: vulva_center,
            out_ax,
            z_ax,
            primitives,
            roi,
        }
    }

    fn build_male(
        human: &GrownHuman,
        params: PhysiAnatomyParams,
        crotch_y: f32,
        sc: f32,
    ) -> Self {
        let lat_ax = Vec3::X;
        let out_ax = vec3(0.0, -0.35, 0.94).normalize();
        let z_ax = Vec3::Z;

        // Locate real shaft glans apex (preferring `PelvicMucosa` glans vertices so flaccid
        // drape never confuses the mons/lower-abdomen with the distal tip!) and scrotal base.
        let penoscrotal_root = vec3(0.0, crotch_y - 0.008 * sc, 0.032 * sc);
        let mut tip_pos = vec3(0.0, crotch_y - 0.035 * sc, 0.115 * sc);
        let mut max_muc_dist_sq = -1.0f32;
        let mut max_z = f32::NEG_INFINITY;
        let mut fallback_tip = tip_pos;
        let mut min_scro_y = crotch_y - 0.070 * sc;
        for (vi, &p) in human.rest_positions.iter().enumerate() {
            if p.x.abs() < 0.052 * sc && p.y > crotch_y - 0.22 * sc && p.y < crotch_y + 0.07 * sc {
                let is_muc = human
                    .skin_masks
                    .get(vi)
                    .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
                if is_muc {
                    let d2 = (p - penoscrotal_root).length_squared();
                    if d2 > max_muc_dist_sq {
                        max_muc_dist_sq = d2;
                        tip_pos = p;
                    }
                }
                if p.z > max_z {
                    max_z = p.z;
                    fallback_tip = p;
                }
                if p.z > -0.025 * sc && p.y < min_scro_y {
                    min_scro_y = p.y;
                }
            }
        }
        if max_muc_dist_sq < 0.0 {
            tip_pos = fallback_tip;
        }

        let shaft_base = vec3(0.0, crotch_y + 0.012 * sc, 0.036 * sc);
        let shaft_tip = vec3(0.0, tip_pos.y, tip_pos.z);
        let shaft_ax = sanitize_unit(shaft_tip - shaft_base, vec3(0.0, -0.30, 0.95).normalize());
        let shaft_up = sanitize_unit(lat_ax.cross(shaft_ax), Vec3::Y);

        let asym_m = (params.scrotal_asymmetry_lr_mm * 0.001).clamp(-0.012, 0.012) * sc;
        let scro_mid_y = lerp(crotch_y - 0.025 * sc, min_scro_y + 0.022 * sc, 0.55);

        // 1–2. Paired Corpora Cavernosa (dorsal shaft & proximal crura).
        let cav_l = OrganPrimitive::capsule(
            SubsurfaceOrganKind::CorpusCavernosumL,
            shaft_base + lat_ax * (0.0085 * sc) + shaft_up * (0.004 * sc),
            shaft_tip - shaft_ax * (0.018 * sc) + lat_ax * (0.0075 * sc) + shaft_up * (0.004 * sc),
            0.0085 * sc,
            0.022 * sc,
        );
        let cav_r = OrganPrimitive::capsule(
            SubsurfaceOrganKind::CorpusCavernosumR,
            shaft_base - lat_ax * (0.0085 * sc) + shaft_up * (0.004 * sc),
            shaft_tip - shaft_ax * (0.018 * sc) - lat_ax * (0.0075 * sc) + shaft_up * (0.004 * sc),
            0.0085 * sc,
            0.022 * sc,
        );

        // 3. Ventral Corpus Spongiosum along shaft.
        let spong_shaft = OrganPrimitive::capsule(
            SubsurfaceOrganKind::CorpusSpongiosumShaft,
            shaft_base - shaft_up * (0.007 * sc),
            shaft_tip - shaft_ax * (0.006 * sc) - shaft_up * (0.004 * sc),
            0.0065 * sc,
            0.020 * sc,
        );

        // 4. Proximal Spongiosum Bulb & Ventral Penoscrotal Plinth Cushion
        //    (specifically reinforces continuous ventral penoscrotal web & root fullness!).
        let plinth_rx = (0.5 * params.penoscrotal_plinth_width_mm * 0.001 * 0.52 * sc).clamp(0.010, 0.022);
        let spong_bulb = OrganPrimitive::ellipsoid(
            SubsurfaceOrganKind::SpongiosumProximalBulb,
            penoscrotal_root + vec3(0.0, -0.008 * sc, -0.004 * sc),
            lat_ax,
            Vec3::Y,
            Vec3::Z,
            vec3(plinth_rx, 0.014 * sc, 0.019 * sc),
            0.032 * sc,
        );

        // 5–6. Asymmetric Left/Right Testes (`40×26×22 mm` -> semi-axes `13×20×11 mm`).
        let testis_l = OrganPrimitive::ellipsoid(
            SubsurfaceOrganKind::TestisL,
            vec3(0.0155 * sc, scro_mid_y - 0.5 * asym_m, 0.024 * sc),
            lat_ax,
            Vec3::Y,
            Vec3::Z,
            vec3(0.013, 0.020, 0.011) * sc,
            0.026 * sc,
        );
        let testis_r = OrganPrimitive::ellipsoid(
            SubsurfaceOrganKind::TestisR,
            vec3(-0.0155 * sc, scro_mid_y + 0.5 * asym_m, 0.024 * sc),
            lat_ax,
            Vec3::Y,
            Vec3::Z,
            vec3(0.013, 0.020, 0.011) * sc,
            0.026 * sc,
        );

        let primitives = vec![cav_l, cav_r, spong_shaft, spong_bulb, testis_l, testis_r];

        let mut candidates: Vec<(f32, SubsurfaceRoiEntry)> = Vec::new();
        let mut max_bulb_w = 0.0f32;

        let roi_y_min = min_scro_y.min(shaft_tip.y) - 0.035 * sc;
        for (vi, &p) in human.rest_positions.iter().enumerate() {
            if !p.is_finite() {
                continue;
            }
            if p.x.abs() > 0.056 * sc
                || p.y < roi_y_min
                || p.y > crotch_y + 0.075 * sc
                || p.z < -0.035 * sc
                || p.z > shaft_tip.z.max(penoscrotal_root.z) + 0.035 * sc
            {
                continue;
            }

            let n_rest = human
                .normals
                .get(vi)
                .copied()
                .map_or(Vec3::Z, |n| sanitize_unit(n, Vec3::Z));

            let (w_cl, g_cl) = cav_l.wyvill_influence(p);
            let (w_cr, g_cr) = cav_r.wyvill_influence(p);
            let (w_ss, g_ss) = spong_shaft.wyvill_influence(p);
            let (w_sb, g_sb) = spong_bulb.wyvill_influence(p);
            let (w_tl_raw, g_tl) = testis_l.wyvill_influence(p);
            let (w_tr_raw, g_tr) = testis_r.wyvill_influence(p);

            let w_cavernosa = (w_cl.max(w_cr) + 0.35 * w_ss).clamp(0.0, 1.0);
            let w_spong_bulb = w_sb.clamp(0.0, 1.0);
            let w_testis_l = (w_tl_raw * smoothstep(-0.004 * sc, 0.006 * sc, p.x)).clamp(0.0, 1.0);
            let w_testis_r = (w_tr_raw * smoothstep(-0.004 * sc, 0.006 * sc, -p.x)).clamp(0.0, 1.0);

            // Lateral plinth flare reinforcing root-to-scrotum fullness (`0` hourglass pinch!).
            let plinth_lat = w_spong_bulb * smoothstep(0.004 * sc, 0.018 * sc, p.x.abs());

            // Localized bulbourethral pre-ejaculate sheen strictly at distal glans meatus tip.
            let tip_dist = (p - shaft_tip).length();
            let is_muc = human
                .skin_masks
                .get(vi)
                .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
            let w_meatus_wet = if is_muc {
                wyvill_kernel(tip_dist, 0.022 * sc)
            } else {
                0.0
            };

            let score = w_spong_bulb
                .max(w_cavernosa * 0.90)
                .max(w_testis_l * 0.85)
                .max(w_testis_r * 0.85)
                .max(w_meatus_wet * 1.10);

            if score < 0.02 {
                continue;
            }
            max_bulb_w = max_bulb_w.max(w_spong_bulb);

            let weighted_grad = g_sb * (w_spong_bulb * 1.4)
                + g_cl * w_cl
                + g_cr * w_cr
                + g_ss * (0.6 * w_ss)
                + g_tl * w_testis_l
                + g_tr * w_testis_r;
            let out_dir = sanitize_unit(weighted_grad * 0.65 + n_rest * 0.35, n_rest);

            let (side_sign, lat_dir) = if p.x > 0.0005 * sc {
                (1.0, lat_ax)
            } else if p.x < -0.0005 * sc {
                (-1.0, -lat_ax)
            } else {
                (0.0, Vec3::ZERO)
            };

            candidates.push((
                score,
                SubsurfaceRoiEntry {
                    vi: vi as u32,
                    rest_pos: Vec3A::from(p),
                    out_dir: Vec3A::from(out_dir),
                    lat_dir: Vec3A::from(lat_dir),
                    long_dir: Vec3A::from(Vec3::Y),
                    w0: w_cavernosa,
                    w1: w_spong_bulb,
                    w2: w_testis_l,
                    w3: w_testis_r,
                    w4: plinth_lat,
                    wet0: w_meatus_wet,
                    wet1: 0.0,
                    wet2: 0.0,
                    w_vestibule: if is_muc { 1.0 } else { 0.0 },
                    side_sign,
                    min_abs_x: 0.0,
                },
            ));
        }

        let bulb_norm = if max_bulb_w > 0.20 {
            (1.0 / max_bulb_w).min(1.35)
        } else {
            1.0
        };
        for (_, e) in &mut candidates {
            e.w1 = (e.w1 * bulb_norm).clamp(0.0, 1.0);
        }

        let roi = compact_roi_entries(candidates);

        Self {
            kind: PelvicAnatomyKind::Male,
            params,
            scale: sc,
            anatomy_center: penoscrotal_root,
            out_ax,
            z_ax,
            primitives,
            roi,
        }
    }

    /// Anatomy kind associated with this solver.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> PelvicAnatomyKind {
        self.kind
    }

    /// Number of sparse ROI vertices (`<= MAX_SUBSURFACE_ROI_VERTS = 1,600`).
    #[inline]
    #[must_use]
    pub fn roi_len(&self) -> usize {
        self.roi.len()
    }

    /// Iterates over the sparse ROI mesh vertex indices in ascending order.
    #[inline]
    pub fn roi_vertex_indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.roi.iter().map(|e| e.vi)
    }

    /// Precomputed internal 3D subsurface organ primitives.
    #[inline]
    #[must_use]
    pub fn primitives(&self) -> &[OrganPrimitive] {
        &self.primitives
    }

    /// Pelvis-local anatomical anchor (vulvar center for Female, penoscrotal root for Male).
    #[inline]
    #[must_use]
    pub const fn anatomy_center(&self) -> Vec3 {
        self.anatomy_center
    }

    /// Outward anatomical unit axis.
    #[inline]
    #[must_use]
    pub const fn out_axis(&self) -> Vec3 {
        self.out_ax
    }

    /// Longitudinal anatomical unit axis.
    #[inline]
    #[must_use]
    pub const fn longitudinal_axis(&self) -> Vec3 {
        self.z_ax
    }

    /// Stature scale (`height_m / 1.72`).
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.scale
    }

    /// Constructs a [`GlandularWetnessField`] synchronized with this solver's pelvis-local
    /// anchors and live [`PhysiCompartmentDrive`] for Hart's line optical shading.
    #[must_use]
    pub fn glandular_wetness_field(&self, drive: &PhysiCompartmentDrive) -> GlandularWetnessField {
        let d = drive.sanitized();
        let trans = (0.20 + 0.45 * d.labia_minora_vasocongestion + 0.35 * 0.5 * (d.bartholin_moisture_l + d.bartholin_moisture_r))
            .clamp(0.0, 1.0);
        GlandularWetnessField::for_female_pelvis(
            self.anatomy_center,
            self.out_ax,
            self.z_ax,
            self.scale,
        )
        .with_drives(
            d.bartholin_moisture_l,
            d.bartholin_moisture_r,
            d.skene_secretion,
            trans,
            d.labia_minora_vasocongestion,
        )
    }

    /// Zero-allocation, idempotent, `NaN`/`Inf`-safe hot-path subsurface organ inflation
    /// and localized glandular wetness evaluator (`< 150 µs` p50 in `--release`).
    ///
    /// Writes deformed positions into `positions` and localized wetness (`[0.0, 1.0]`)
    /// into `wetness_out` for every vertex in the compact sparse ROI (`<= 1,600` verts).
    ///
    /// - **Female:** Vestibular bulbs expand `+120%–200%` volume on peak arousal, thickening
    ///   labia minora & lateral vestibule (`+1.0–2.5 mm`), elevating Skene's periurethral
    ///   cushion (`+1.5–2.5 mm`), softly parting labia majora, and emitting localized
    ///   Bartholin's (`4/8 o'clock`) + Skene's (`5/7 o'clock`) wetness with **zero
    ///   inter-labial self-intersection** (strict midline clearance clamp!).
    /// - **Male:** Proximal corpus spongiosum bulb & ventral penoscrotal plinth swell
    ///   smoothly outward/anteriorly/laterally to reinforce continuous root-to-scrotum
    ///   fullness (`0` pinch), paired corpora add radial fullness, and asymmetric testes
    ///   respond to cremaster & dartos tone.
    pub fn apply_subsurface_inflation_into(
        &self,
        drive: &PhysiCompartmentDrive,
        positions: &mut [Vec3],
        wetness_out: &mut [f32],
    ) -> SubsurfaceTelemetry {
        let d = drive.sanitized();
        let sc = self.scale;
        let pos_len = positions.len();
        let wet_len = wetness_out.len();

        let (bulb_vol_gain_l, bulb_vol_gain_r) = d.vestibular_bulb_volume_gain_pct();
        let mut tele = SubsurfaceTelemetry {
            roi_vertex_count: self.roi.len(),
            vestibular_bulb_vol_gain_pct_l: bulb_vol_gain_l,
            vestibular_bulb_vol_gain_pct_r: bulb_vol_gain_r,
            ..SubsurfaceTelemetry::default()
        };

        if self.roi.is_empty() {
            return tele;
        }

        match self.kind {
            PelvicAnatomyKind::Neutral => tele,
            PelvicAnatomyKind::Female => {
                // Convert volumetric bulb expansion ratio `V / V_0 = r^2 * l` to radial lift.
                let (vol_ratio_l, vol_ratio_r) = d.vestibular_bulb_volume_ratio();
                let bulb_norm_l = ((vol_ratio_l - 1.0) / 1.66).clamp(0.0, 1.15);
                let bulb_norm_r = ((vol_ratio_r - 1.0) / 1.66).clamp(0.0, 1.15);
                let l_scale_l = 1.0 + 0.14 * bulb_norm_l;
                let l_scale_r = 1.0 + 0.14 * bulb_norm_r;
                let r_gain_l = ((vol_ratio_l / l_scale_l).sqrt() - 1.0).max(0.0);
                let r_gain_r = ((vol_ratio_r / l_scale_r).sqrt() - 1.0).max(0.0);

                // Calibrated surface displacement amplitudes (meters, scaled by stature `sc`):
                // - Labia minora / lateral vestibule thickening: `+1.6–2.3 mm` at peak arousal.
                let bulb_full = self.params.vestibular_bulb_fullness;
                let bulb_amp_l = (0.0036 * r_gain_l * bulb_full).min(0.0024) * sc;
                let bulb_amp_r = (0.0036 * r_gain_r * bulb_full).min(0.0024) * sc;
                // - Skene's anterior periurethral cushion elevation: `+1.7–2.3 mm` at peak (`∈ [1.5, 2.5 mm]`).
                let skene_amp =
                    (0.00238 * d.skene_cushion_turgor * self.params.skene_cushion_prominence)
                        .clamp(0.0, 0.00248)
                        * sc;
                // - Clitoral glans & body fullness + hood retraction.
                let clit_out_amp = (0.00145 * d.clitoral_glans_engorgement) * sc;
                let hood_ret_amp = (0.00125 * d.clitoral_hood_retraction) * sc;
                // - Labia majora soft edema + lateral parting.
                let maj_out_amp = (0.00110 * d.labia_majora_edema) * sc;
                let maj_lat_amp = (0.00190 * d.labia_majora_parting) * sc;
                let bulb_lat_amp_l = (0.00110 * r_gain_l).min(0.00085) * sc;
                let bulb_lat_amp_r = (0.00110 * r_gain_r).min(0.00085) * sc;

                let b_l_drv = d.bartholin_moisture_l;
                let b_r_drv = d.bartholin_moisture_r;
                let sk_drv = d.skene_secretion;
                let trans_drv = (0.18
                    + 0.34 * d.labia_minora_vasocongestion
                    + 0.30 * 0.5 * (b_l_drv + b_r_drv))
                    .clamp(0.0, 1.0);

                let out_ax_a = Vec3A::from(self.out_ax);
                let mut max_bulb_mm = 0.0f32;
                let mut max_skene_mm = 0.0f32;
                let mut peak_b = 0.0f32;
                let mut peak_s = 0.0f32;
                let mut clamps = 0u32;

                for e in &self.roi {
                    let vi = e.vi as usize;
                    let bulb_out = e.w0 * bulb_amp_l + e.w1 * bulb_amp_r;
                    let skene_out = e.w2 * skene_amp;
                    let clit_out = e.w3 * clit_out_amp;
                    let maj_out = e.w4 * maj_out_amp;

                    // Vaillant smooth quadratic envelope (L2 composition) prevents overlapping
                    // adjacent internal organs (bulbs + Skene's sponge + clitoral body) from
                    // double-counting radial lift on shared anterior vestibule vertices.
                    let non_skene_out =
                        (bulb_out * bulb_out + clit_out * clit_out + maj_out * maj_out).sqrt();
                    let total_out =
                        (non_skene_out * non_skene_out + skene_out * skene_out).sqrt();
                    let skene_blend = if total_out > 1e-6 {
                        (skene_out / total_out).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let eff_out_dir =
                        (e.out_dir * (1.0 - skene_blend) + out_ax_a * skene_blend).normalize_or(out_ax_a);

                    let lat_push =
                        e.w4 * maj_lat_amp + e.w0 * bulb_lat_amp_l + e.w1 * bulb_lat_amp_r;
                    let long_push = e.w3 * hood_ret_amp;

                    let disp = eff_out_dir * total_out
                        + e.lat_dir * lat_push
                        + e.long_dir * long_push;

                    let mut p_new = e.rest_pos + disp;

                    // Strict midline clearance clamp: guarantees ZERO inter-labial crossing
                    // or medial self-intersection at peak arousal!
                    if e.side_sign > 0.0 {
                        if p_new.x < e.min_abs_x {
                            p_new.x = e.min_abs_x;
                            clamps += 1;
                        }
                    } else if e.side_sign < 0.0 {
                        let max_neg_x = -e.min_abs_x;
                        if p_new.x > max_neg_x {
                            p_new.x = max_neg_x;
                            clamps += 1;
                        }
                    } else {
                        p_new.x = e.rest_pos.x;
                    }

                    if vi < pos_len {
                        positions[vi] = Vec3::from(p_new);
                    }

                    if bulb_out * 1000.0 > max_bulb_mm {
                        max_bulb_mm = bulb_out * 1000.0;
                    }
                    if skene_out * 1000.0 > max_skene_mm {
                        max_skene_mm = skene_out * 1000.0;
                    }

                    // Localized Bartholin's (4/8 o'clock) & Skene's (5/7 o'clock) wetness map.
                    let w_b = (e.wet0 * b_l_drv + e.wet1 * b_r_drv).clamp(0.0, 1.0);
                    let w_s = (e.wet2 * sk_drv).clamp(0.0, 1.0);
                    if w_b > peak_b {
                        peak_b = w_b;
                    }
                    if w_s > peak_s {
                        peak_s = w_s;
                    }
                    let gland_film = (0.92 * w_b + 0.88 * w_s - 0.35 * w_b * w_s).clamp(0.0, 0.96);
                    let inner_wet = (0.36 * trans_drv * e.w_vestibule + 0.85 * gland_film)
                        .clamp(0.0, 0.98);
                    let wet_total =
                        lerp(0.035, inner_wet.max(0.16 * e.w_vestibule), e.w_vestibule.max(w_b).max(w_s))
                            .clamp(0.03, 0.98);

                    if vi < wet_len {
                        wetness_out[vi] = wet_total;
                    }
                }

                tele.max_labia_minora_thickening_mm = max_bulb_mm;
                tele.max_skene_elevation_mm = max_skene_mm;
                tele.peak_bartholin_wetness = peak_b;
                tele.peak_skene_wetness = peak_s;
                tele.midline_clamp_activations = clamps;
                tele
            }
            PelvicAnatomyKind::Male => {
                let cav_norm = ((d.p_cavernosa_kpa - 1.35) / 12.8).clamp(0.0, 1.10);
                let spo_norm = ((d.p_spongiosum_kpa - 1.10) / 8.6).clamp(0.0, 1.10);

                // Proximal spongiosum bulb & ventral penoscrotal plinth swell (`0` pinch!).
                let plinth_scale = (0.55 + 0.45 * self.params.scrotal_neck_fullness)
                    * (0.65 + 0.35 * self.params.penoscrotal_web_height);
                let bulb_out_amp = (0.0024 * (0.60 * spo_norm + 0.40 * cav_norm) * plinth_scale)
                    .clamp(0.0, 0.0032)
                    * sc;
                let plinth_lat_amp = (0.0018 * (0.55 * spo_norm + 0.45 * cav_norm) * plinth_scale)
                    .clamp(0.0, 0.0026)
                    * sc;
                // Paired corpora cavernosa radial fullness along shaft.
                let cav_out_amp = (0.0022 * cav_norm).clamp(0.0, 0.0028) * sc;
                // Asymmetric cremasteric lift & mild dartos tightening.
                let crem_l_lift = ((d.cremaster_l - 0.12) * 0.0055).clamp(-0.002, 0.006) * sc;
                let crem_r_lift = ((d.cremaster_r - 0.16) * 0.0055).clamp(-0.002, 0.006) * sc;
                let dartos_in = ((d.dartos_tone - 0.22) * 0.0008).clamp(-0.0004, 0.0009) * sc;

                let meatus_drv = d.bulbourethral_moisture;
                let mut max_plinth_mm = 0.0f32;
                let mut peak_meatus = 0.0f32;

                for e in &self.roi {
                    let vi = e.vi as usize;
                    let bulb_swell = e.w1 * bulb_out_amp;
                    let cav_swell = e.w0 * cav_out_amp;
                    let lat_flare = e.w4 * plinth_lat_amp;
                    let testis_lift = e.w2 * crem_l_lift + e.w3 * crem_r_lift;
                    let testis_tight = -(e.w2 + e.w3) * dartos_in;

                    // Enforce strictly outward/ventral/lateral penoscrotal plinth reinforcement
                    // (`disp.x * side_sign >= 0` across plinth so it NEVER pinches inward!).
                    let mut disp = e.out_dir * (bulb_swell + cav_swell + testis_tight)
                        + e.lat_dir * lat_flare
                        + e.long_dir * testis_lift;

                    if e.w1 > 0.15 {
                        if e.side_sign > 0.0 && disp.x < 0.0 {
                            disp.x = 0.0;
                        } else if e.side_sign < 0.0 && disp.x > 0.0 {
                            disp.x = 0.0;
                        }
                        if disp.z < 0.0 {
                            disp.z = 0.0;
                        }
                    }

                    let p_new = e.rest_pos + disp;
                    if vi < pos_len {
                        positions[vi] = Vec3::from(p_new);
                    }

                    let plinth_mag_mm = (bulb_swell + lat_flare) * 1000.0;
                    if plinth_mag_mm > max_plinth_mm {
                        max_plinth_mm = plinth_mag_mm;
                    }

                    let w_m = (e.wet0 * meatus_drv).clamp(0.0, 1.0);
                    if w_m > peak_meatus {
                        peak_meatus = w_m;
                    }
                    let wet_total =
                        lerp(0.035, (0.08 + 0.88 * w_m).clamp(0.035, 0.96), e.w_vestibule.max(w_m))
                            .clamp(0.03, 0.96);
                    if vi < wet_len {
                        wetness_out[vi] = wet_total;
                    }
                }

                tele.max_penoscrotal_plinth_swell_mm = max_plinth_mm;
                tele.peak_bulbourethral_wetness = peak_meatus;
                tele
            }
        }
    }

    /// Zero-allocation live blood-flow compartment telemetry & localized
    /// glandular wetness update onto `human.skin_masks` (Bartholin's 4 & 8
    /// o'clock, Skene's 5 & 7 o'clock, and Male bulbourethral meatus) without
    /// overwriting [`crate::PelvicLiveDriver`] macro-geometry. Runs in `~1 µs`.
    pub fn apply_live_bloodflow_masks_into(
        &self,
        drive: &PhysiCompartmentDrive,
        skin_masks: &mut [crate::cage::SkinSurfaceMask],
    ) -> SubsurfaceTelemetry {
        let d = drive.sanitized();
        let mut tele = SubsurfaceTelemetry {
            roi_vertex_count: self.roi.len(),
            ..SubsurfaceTelemetry::default()
        };
        if self.roi.is_empty() || skin_masks.is_empty() {
            return tele;
        }
        let sc = self.scale;
        let mask_len = skin_masks.len();

        match self.kind {
            PelvicAnatomyKind::Female => {
                let norm_l = ((d.vestibular_bulb_kpa_l - VESTIBULAR_BULB_REST_KPA)
                    / (VESTIBULAR_BULB_MAX_KPA - VESTIBULAR_BULB_REST_KPA))
                    .clamp(0.0, 1.0);
                let norm_r = ((d.vestibular_bulb_kpa_r - VESTIBULAR_BULB_REST_KPA)
                    / (VESTIBULAR_BULB_MAX_KPA - VESTIBULAR_BULB_REST_KPA))
                    .clamp(0.0, 1.0);
                let vol_ratio_l =
                    1.0 + 1.72 * norm_l.powf(0.88) * self.params.vestibular_bulb_fullness;
                let vol_ratio_r =
                    1.0 + 1.72 * norm_r.powf(0.88) * self.params.vestibular_bulb_fullness;
                tele.vestibular_bulb_vol_gain_pct_l = ((vol_ratio_l - 1.0) * 100.0).max(0.0);
                tele.vestibular_bulb_vol_gain_pct_r = ((vol_ratio_r - 1.0) * 100.0).max(0.0);
                tele.max_labia_minora_thickening_mm =
                    (1.95 * norm_l.max(norm_r) * self.params.vestibular_bulb_fullness * sc)
                        .clamp(0.0, 2.5);
                tele.max_skene_elevation_mm =
                    (2.15 * d.skene_cushion_turgor * self.params.skene_cushion_prominence * sc)
                        .clamp(0.0, 2.48);

                let b_l = d.bartholin_moisture_l;
                let b_r = d.bartholin_moisture_r;
                let sk = d.skene_secretion;
                let flush_boost = d.labia_minora_vasocongestion;
                let mut peak_b = 0.0f32;
                let mut peak_s = 0.0f32;
                let active_secretion =
                    b_l > 0.02 || b_r > 0.02 || sk > 0.02 || flush_boost > 0.05;
                if active_secretion {
                    for e in &self.roi {
                        let vi = e.vi as usize;
                        if vi >= mask_len {
                            continue;
                        }
                        let w_b = (e.wet0 * b_l + e.wet1 * b_r).clamp(0.0, 1.0);
                        let w_s = (e.wet2 * sk).clamp(0.0, 1.0);
                        if w_b > peak_b {
                            peak_b = w_b;
                        }
                        if w_s > peak_s {
                            peak_s = w_s;
                        }
                        if e.w_vestibule > 0.05 || w_b > 0.02 || w_s > 0.02 {
                            let gland_wet =
                                (0.90 * w_b + 0.85 * w_s - 0.30 * w_b * w_s).clamp(0.0, 0.96);
                            let m = &mut skin_masks[vi];
                            if m.chart == SkinChartRegion::PelvicMucosa {
                                if gland_wet > 0.02 {
                                    m.moisture = m.moisture.max(gland_wet);
                                }
                                if flush_boost > 0.05 {
                                    m.flush = m
                                        .flush
                                        .max((flush_boost * e.w_vestibule * 0.85).clamp(0.0, 1.0));
                                }
                            }
                        }
                    }
                }
                tele.peak_bartholin_wetness = peak_b;
                tele.peak_skene_wetness = peak_s;
                tele
            }
            PelvicAnatomyKind::Male => {
                let cav_norm = ((d.p_cavernosa_kpa - 1.35) / 12.8).clamp(0.0, 1.10);
                let spo_norm = ((d.p_spongiosum_kpa - 1.10) / 8.6).clamp(0.0, 1.10);
                let plinth_scale = (0.55 + 0.45 * self.params.scrotal_neck_fullness)
                    * (0.65 + 0.35 * self.params.penoscrotal_web_height);
                tele.max_penoscrotal_plinth_swell_mm =
                    (2.4 * (0.60 * spo_norm + 0.40 * cav_norm) * plinth_scale * sc).clamp(0.0, 3.2);
                let meatus_drv = d.bulbourethral_moisture;
                let mut peak_meatus = 0.0f32;
                if meatus_drv > 0.02 {
                    for e in &self.roi {
                        let vi = e.vi as usize;
                        if vi >= mask_len {
                            continue;
                        }
                        let w_m = (e.wet0 * meatus_drv).clamp(0.0, 1.0);
                        if w_m > peak_meatus {
                            peak_meatus = w_m;
                        }
                        if w_m > 0.02 {
                            let m = &mut skin_masks[vi];
                            if m.chart == SkinChartRegion::PelvicMucosa {
                                m.moisture = m.moisture.max(w_m * 0.92);
                            }
                        }
                    }
                }
                tele.peak_bulbourethral_wetness = peak_meatus;
                tele
            }
            PelvicAnatomyKind::Neutral => tele,
        }
    }
}

fn compact_roi_entries(mut candidates: Vec<(f32, SubsurfaceRoiEntry)>) -> Vec<SubsurfaceRoiEntry> {
    if candidates.len() > MAX_SUBSURFACE_ROI_VERTS {
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.vi.cmp(&b.1.vi)));
        candidates.truncate(MAX_SUBSURFACE_ROI_VERTS);
    }
    let mut roi: Vec<SubsurfaceRoiEntry> = candidates.into_iter().map(|(_, e)| e).collect();
    roi.sort_unstable_by_key(|e| e.vi);
    roi
}
