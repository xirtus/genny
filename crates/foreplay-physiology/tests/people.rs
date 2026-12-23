// SPDX-License-Identifier: GPL-3.0-only
#![cfg(feature = "people")]

//! On a real person: tensed muscle holds still, spent muscle swings again,
//! and the belly does not care what the thighs are doing.

use foreplay_people::{
    BodyScan, Flex, InnerRig, Jiggle, JiggleDrive, MUSCLE_GROUPS, MuscleRig, Person, PersonRecipe,
    fit_stance,
};
use foreplay_physiology::{Activity, Subject, people::FlexingBody};

/// Mean swing in mm of the chosen skin points while the body is shaken up
/// and down by 2 cm for two seconds.
fn swing(person: &Person, tension: &[f32], points: &[usize]) -> f32 {
    let mut jiggle = Jiggle::new(person).unwrap();
    let mats = person.bone_matrices(&fit_stance()).unwrap();
    let skin = person.skin(&mats);
    let mut sum = 0.0;
    for f in 0..120_u16 {
        let up = 0.02 * (f32::from(f) * 0.3).sin();
        let moved: Vec<[f32; 3]> = skin.iter().map(|q| [q[0], q[1] + up, q[2]]).collect();
        let drive = JiggleDrive {
            tension: Some(tension),
            ..JiggleDrive::default()
        };
        jiggle.step(&mats, &moved, &drive, 1.0 / 60.0);
        let off = jiggle.offsets();
        sum += points
            .iter()
            .map(|&i| off[i].iter().map(|x| x * x).sum::<f32>().sqrt())
            .sum::<f32>();
    }
    1000.0 * sum / (120.0 * points.len() as f32)
}

#[test]
fn tensed_thighs_hold_still_until_they_are_spent() {
    let person = Person::new(&PersonRecipe::man(3, 1.78, 85.0)).unwrap();
    let inner = InnerRig::new(&person, BodyScan::builtin()).unwrap();
    let rig = MuscleRig::new(&person, inner).unwrap();
    let pose = fit_stance();
    let mut flex = Flex::default();
    for name in ["quads", "hamstrings", "adductors"] {
        let g = MUSCLE_GROUPS.iter().position(|m| *m == name).unwrap();
        flex[g] = [1.0, 1.0];
    }
    let who = Subject::default();
    let doing = Activity::standing();
    let step = |body: &mut FlexingBody, dt: f32, flex: &Flex| {
        body.step(dt, &person, &rig, &pose, flex, None, &doing)
            .unwrap()
    };

    let slack = step(&mut FlexingBody::new(who), 1.0, &Flex::default()).tension;
    let mut body = FlexingBody::new(who);
    let fresh = step(&mut body, 1.0, &flex);
    let spent = step(&mut body, 180.0, &flex);
    // The bulge goes down with the strength.
    let [tall, low] = [&fresh, &spent].map(|b| b.offset.iter().map(|o| o.length()).sum::<f32>());
    assert!(low < 0.8 * tall, "the bulge stayed: {tall} to {low}");
    let (fresh, spent) = (fresh.tension, spent.tension);

    // Where the thighs tense, and the front of the belly.
    let thigh: Vec<usize> = (0..fresh.len()).filter(|&i| fresh[i] > 0.6).collect();
    let rest = &person.body.rest_positions;
    let navel = 0.61 * person.rest_height();
    let belly: Vec<usize> = (0..rest.len())
        .filter(|&i| {
            rest[i][0].abs() < 0.06 && (rest[i][1] - navel).abs() < 0.05 && rest[i][2] > 0.0
        })
        .collect();
    assert!(thigh.len() > 50 && belly.len() > 5);

    let [a, b, c] = [&slack, &fresh, &spent].map(|t| swing(&person, t, &thigh));
    println!("thigh swing, mm: slack {a:.2}, tensed {b:.2}, after three minutes {c:.2}");
    assert!(b < 0.7 * a, "tensed {b} should swing less than slack {a}");
    assert!(
        c > 1.1 * b && c < a,
        "spent {c} should lie between {b} and {a}"
    );

    let [a, b] = [&slack, &fresh].map(|t| swing(&person, t, &belly));
    println!("belly swing, mm: slack {a:.2}, thighs tensed {b:.2}");
    assert!((a - b).abs() < 0.05 * a, "the belly moved from {a} to {b}");
}
