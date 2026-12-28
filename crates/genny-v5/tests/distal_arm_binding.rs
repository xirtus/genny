// SPDX-License-Identifier: GPL-3.0-only
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::{Archetype, BaseCage, BuildOptions, GennyV5Basis};

#[test]
fn fingertips_do_not_follow_the_hips_or_legs() {
    let base = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    for archetype in [Archetype::MuscularMale, Archetype::SlimAthleticFemale] {
        let character = basis.build_archetype(
            base,
            archetype,
            false,
            &PelvicTissueDrive::default(),
            &BuildOptions::default(),
        );
        let mut samples = 0;
        for ((p, ids), weights) in character
            .positions
            .iter()
            .zip(&character.bones)
            .zip(&character.weights)
        {
            let upper = if p.x >= 0.0 { 7 } else { 11 };
            let hand = upper + 1;
            let wrist = character.rest_heads[hand];
            let from_wrist = p - wrist;
            let away = (wrist - character.rest_heads[upper]).normalize_or_zero();
            if from_wrist.dot(away) < 0.070
                || from_wrist.length() > 0.28
                || p.x.abs() < wrist.x.abs() - 0.04
            {
                continue;
            }
            samples += 1;
            let stray: f32 = ids
                .iter()
                .zip(weights)
                .filter_map(|(&id, &weight)| {
                    (usize::from(id) != upper && usize::from(id) != hand).then_some(weight)
                })
                .sum();
            assert!(
                stray < 0.01,
                "{archetype:?} hand vertex {p:?} has {stray} off-arm weight"
            );
        }
        assert!(
            samples > 100,
            "hand regressions must sample both hands: {samples}"
        );
    }
}

#[test]
fn distal_feet_do_not_follow_the_thighs() {
    let character = GennyV5Basis::builtin_ref().build_archetype(
        BaseCage::builtin_ref(),
        Archetype::MuscularMale,
        false,
        &PelvicTissueDrive::default(),
        &BuildOptions::default(),
    );
    let ankle_height = character.rest_heads[15].y.min(character.rest_heads[18].y);
    let mut samples = 0;
    for ((p, ids), weights) in character
        .positions
        .iter()
        .zip(&character.bones)
        .zip(&character.weights)
    {
        if p.y >= ankle_height - 0.03 {
            continue;
        }
        samples += 1;
        let thigh: f32 = ids
            .iter()
            .zip(weights)
            .filter_map(|(&id, &weight)| matches!(id, 13 | 16).then_some(weight))
            .sum();
        assert!(thigh < 0.01, "Foot vertex {p:?} has {thigh} thigh weight");
    }
    assert!(samples > 100);
}
