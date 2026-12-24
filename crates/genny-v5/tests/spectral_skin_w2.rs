// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use genny_v5::spectral_skin::{
    BiophysicalChromophores, BurleyDiffusionProfile, CORNEA_IOR, cornea_f0, cornea_fresnel_schlick,
};

fn rel_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[test]
fn fitzpatrick_luminance_strictly_decreases_and_stays_bounded() {
    let mut prev_lum = f32::INFINITY;
    for t in 1u8..=6 {
        let c = BiophysicalChromophores::fitzpatrick(t);
        let rgb = c.evaluate_skin_rgb();
        for ch in rgb {
            assert!(ch.is_finite(), "Fitzpatrick {t} produced non-finite channel");
            assert!(
                (0.01..=0.98).contains(&ch),
                "Fitzpatrick {t} channel {ch} outside [0.01, 0.98]"
            );
        }
        let lum = rel_luminance(rgb);
        assert!(
            lum < prev_lum,
            "Fitzpatrick {t} luminance ({lum}) not strictly below previous ({prev_lum})"
        );
        prev_lum = lum;
    }

    // Out-of-range phototypes clamp cleanly to 1 and 6.
    assert_eq!(
        BiophysicalChromophores::fitzpatrick(0),
        BiophysicalChromophores::fitzpatrick(1)
    );
    assert_eq!(
        BiophysicalChromophores::fitzpatrick(99),
        BiophysicalChromophores::fitzpatrick(6)
    );
}

#[test]
fn flush_increases_red_to_green_and_hypoxia_shifts_cooler() {
    let base = BiophysicalChromophores::fitzpatrick(2);
    let base_rgb = base.evaluate_skin_rgb();

    let flushed = BiophysicalChromophores {
        blood_volume: 0.62,
        oxygen_sat: 0.97,
        ..base
    };
    let flush_rgb = flushed.evaluate_skin_rgb();
    assert!(
        flush_rgb[0] / flush_rgb[1] > base_rgb[0] / base_rgb[1] + 0.15,
        "flush should strongly raise R/G ratio: base={base_rgb:?}, flush={flush_rgb:?}"
    );

    let oxy = BiophysicalChromophores {
        blood_volume: 0.35,
        oxygen_sat: 0.98,
        ..base
    }
    .evaluate_skin_rgb();
    let hypoxic = BiophysicalChromophores {
        blood_volume: 0.35,
        oxygen_sat: 0.55,
        ..base
    }
    .evaluate_skin_rgb();
    assert!(
        hypoxic[0] / hypoxic[2] < oxy[0] / oxy[2],
        "hypoxia should reduce R/B ratio (cool shift): oxy={oxy:?}, hypoxic={hypoxic:?}"
    );
    assert!(
        hypoxic[0] / hypoxic[1] < oxy[0] / oxy[1],
        "hypoxia should reduce R/G ratio via deoxy-Hb red absorption: oxy={oxy:?}, hypoxic={hypoxic:?}"
    );
}

#[test]
fn carotene_warms_skin_tone() {
    let base = BiophysicalChromophores::fitzpatrick(2);
    let base_rgb = base.evaluate_skin_rgb();
    let warm = BiophysicalChromophores {
        carotene: 0.65,
        ..base
    }
    .evaluate_skin_rgb();

    let base_warmth = (base_rgb[0] + base_rgb[1]) * 0.5 - base_rgb[2];
    let hi_warmth = (warm[0] + warm[1]) * 0.5 - warm[2];
    assert!(
        hi_warmth > base_warmth + 0.08,
        "higher carotene should increase (R+G)/2 - B warmth: base={base_warmth}, hi={hi_warmth}"
    );
}

#[test]
fn modulate_from_living_and_sanitize_guard_non_finite() {
    let base = BiophysicalChromophores::fitzpatrick(3);
    let flushed = base.modulate_from_living(0.8, 0.96, 0.7);
    assert!(flushed.blood_volume > base.blood_volume);
    assert!(flushed.water_sheen > base.water_sheen);
    assert!((flushed.oxygen_sat - 0.96).abs() < 1e-6);

    let blanched = base.modulate_from_living(-0.9, 0.88, 0.0);
    assert!(blanched.blood_volume < base.blood_volume);
    assert!((blanched.oxygen_sat - 0.88).abs() < 1e-6);

    let dirty = BiophysicalChromophores {
        eumelanin: f32::NAN,
        pheomelanin: f32::INFINITY,
        blood_volume: -5.0,
        oxygen_sat: 3.0,
        carotene: f32::NEG_INFINITY,
        water_sheen: 9.0,
    };
    let clean = dirty.modulate_from_living(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    for v in [
        clean.eumelanin,
        clean.pheomelanin,
        clean.blood_volume,
        clean.oxygen_sat,
        clean.carotene,
        clean.water_sheen,
    ] {
        assert!(v.is_finite());
    }
    assert!(clean.blood_volume >= 0.0 && clean.blood_volume <= 1.0);
    assert!(clean.oxygen_sat >= 0.0 && clean.oxygen_sat <= 1.0);
    assert!(clean.water_sheen >= 0.0 && clean.water_sheen <= 1.0);
}

#[test]
fn to_skin_swatch_produces_valid_matsynth_swatch() {
    for t in 1u8..=6 {
        let c = BiophysicalChromophores::fitzpatrick(t);
        let sw = c.to_skin_swatch();
        assert_eq!(sw.base_linear_rgb, c.evaluate_skin_rgb());
        for ch in sw
            .base_linear_rgb
            .into_iter()
            .chain(sw.melanin_tint)
            .chain(sw.flush_tint)
        {
            assert!(ch.is_finite() && (0.01..=0.98).contains(&ch));
        }
        assert!(sw.melanin_strength.is_finite() && sw.melanin_strength > 0.0);
        assert!(sw.flush_strength.is_finite() && sw.flush_strength > 0.0);
        assert!(
            rel_luminance(sw.melanin_tint) <= rel_luminance(sw.base_linear_rgb),
            "melanin tint should not brighten base skin for type {t}"
        );
        assert!(
            sw.flush_tint[0] / sw.flush_tint[1] > sw.base_linear_rgb[0] / sw.base_linear_rgb[1],
            "flush tint should shift redder for type {t}"
        );
    }
}

#[test]
fn burley_diffusion_red_dominates_and_guards_edges() {
    let prof = BurleyDiffusionProfile::from_chromophores(&BiophysicalChromophores::fitzpatrick(2));
    assert!(prof.mfp_m[0] > prof.mfp_m[1] && prof.mfp_m[1] > prof.mfp_m[2]);

    let at_2mm = prof.eval_rgb(0.002);
    assert!(
        at_2mm[0] > at_2mm[1] && at_2mm[1] > at_2mm[2],
        "expected red > green > blue scatter at r=2mm, got {at_2mm:?}"
    );

    let at_zero = prof.eval_rgb(0.0);
    let at_neg = prof.eval_rgb(-0.01);
    let at_nan = prof.eval_rgb(f32::NAN);
    for sample in [at_zero, at_neg, at_nan] {
        for ch in sample {
            assert!(ch.is_finite() && ch >= 0.0);
        }
    }
    assert_eq!(at_zero, at_neg);
    assert_eq!(at_zero, at_nan);
    assert!(at_zero[0] > at_2mm[0], "diffusion should peak near r=0");

    // Terminator glow: at N·L = 0, red wraps farthest past the terminator.
    let term = prof.subsurface_wrap_rgb(0.0, 0.25);
    assert!(term[0] > term[1] && term[1] > term[2] && term[2] > 0.0);

    // Backlit thin tissue (ear/nostril) produces strong crimson transmission relative to blue.
    let backlit = prof.subsurface_wrap_rgb(-0.85, 0.05);
    assert!(
        backlit[0] > backlit[1] * 1.8 && backlit[1] > backlit[2] * 1.8,
        "expected crimson backlit glow, got {backlit:?}"
    );
}

#[test]
fn cornea_fresnel_schlick_exact_bounds_and_monotonicity() {
    assert!((CORNEA_IOR - 1.336).abs() < 1e-6);
    let f0 = cornea_f0();
    let expected_f0 = ((1.336f32 - 1.0) / (1.336f32 + 1.0)).powi(2);
    assert!(
        (f0 - expected_f0).abs() < 1e-6,
        "unexpected cornea F0={f0}, expected {expected_f0}"
    );
    assert!((f0 - 0.02069).abs() < 1e-4, "cornea F0 out of expected band: {f0}");

    assert!((cornea_fresnel_schlick(1.0) - f0).abs() < 1e-6);
    assert!((cornea_fresnel_schlick(0.0) - 1.0).abs() < 1e-6);
    assert!((cornea_fresnel_schlick(-0.5) - 1.0).abs() < 1e-6);
    assert!((cornea_fresnel_schlick(1.5) - f0).abs() < 1e-6);
    assert!(cornea_fresnel_schlick(f32::NAN).is_finite());

    let mut prev = 1.01f32;
    for step in 0..=10 {
        let cos_t = step as f32 / 10.0;
        let f = cornea_fresnel_schlick(cos_t);
        assert!(f <= prev, "Fresnel must decrease monotonically with cos_theta");
        prev = f;
    }
}
