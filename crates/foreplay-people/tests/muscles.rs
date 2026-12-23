// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Muscles at work in several builds.

use bevy_math::Vec3;
use foreplay_people::{
    BodyScan, Flex, InnerRig, Load, MUSCLE_GROUPS, MuscleRig, Person, PersonRecipe, PoseSpec, Tissue, fit_stance,
};

fn curl() -> PoseSpec {
    let mut p = fit_stance();
    for b in ["ulna", "radius"] {
        p.rotate_sym(b, [0.0, 1.0, 0.0], -90.0);
    }
    p
}

fn squat() -> PoseSpec {
    let mut p = fit_stance();
    p.rotate("sacrum", [1.0, 0.0, 0.0], 34.0);
    p.rotate_sym("femur", [1.0, 0.0, 0.0], -122.0);
    p.rotate_sym("tibia", [1.0, 0.0, 0.0], 118.0);
    p.rotate_sym("talus", [1.0, 0.0, 0.0], -30.0);
    p
}

fn group(n: &str) -> usize {
    MUSCLE_GROUPS.iter().position(|g| *g == n).unwrap()
}

fn check(recipe: &PersonRecipe) {
    let person = Person::new(recipe).unwrap();
    let rig = MuscleRig::new(&person, InnerRig::new(&person, BodyScan::builtin()).unwrap()).unwrap();
    let slack = Flex::default();
    for g in 0..MUSCLE_GROUPS.len() {
        for side in 0..2 {
            assert!(rig.strands.iter().any(|s| s.group == g && s.side == side), "{} is missing", MUSCLE_GROUPS[g]);
        }
    }

    // Standing slack, the body keeps the shape it was given.
    let still = person.bone_matrices(&fit_stance()).unwrap();
    let states = rig.read(&person, &still, &slack, None);
    assert!(states.iter().all(|s| (s.thickness - 1.0).abs() < 1e-3 && s.effort == 0.0));
    assert!(rig.bulge(&still, &states).offset.iter().all(|o| o.length() < 1e-4));

    // A bent arm: the biceps is short and thick, and lifts the skin.
    let bent = person.bone_matrices(&curl()).unwrap();
    let at = |n: &str| rig.strands.iter().position(|s| s.name == n).unwrap();
    let biceps = at("long head of left biceps brachii");
    let free = rig.read(&person, &bent, &slack, None);
    assert!(free[biceps].stretch < 0.93, "{:?}", free[biceps]);
    assert!(free[biceps].thickness > 1.05);
    let mut flex = slack;
    flex[group("biceps")][0] = 1.0;
    let tense = rig.read(&person, &bent, &flex, None);
    assert!(tense[biceps].thickness > free[biceps].thickness * 1.1);
    let (a, b) = (rig.bulge(&bent, &free), rig.bulge(&bent, &tense));
    let most = |b: &foreplay_people::Bulge| b.offset.iter().map(|o| o.length()).fold(0.0, f32::max);
    assert!(most(&b) > most(&a) && most(&b) > 0.004 && most(&b) < 0.031, "{} {}", most(&a), most(&b));
    assert!(b.tension.iter().all(|t| (0.0..=1.0).contains(t)) && b.tension.iter().any(|t| *t > 0.6));
    assert_eq!(b.offset, rig.bulge(&bent, &rig.read(&person, &bent, &flex, None)).offset, "no memory");

    // Weight in one hand works that arm, on the side that lifts.
    let held = rig.groups(&rig.read(&person, &bent, &slack, Some(&Load { hands: [10.0, 0.0], ..Load::default() })));
    assert!(held[group("biceps")][0] > 0.2 && held[group("biceps")][0] > held[group("biceps")][1] * 1.5, "{held:?}");
    let heavy = rig.read(&person, &bent, &slack, Some(&Load { hands: [16.0; 2], ..Load::default() }));
    let light = rig.read(&person, &bent, &slack, Some(&Load { hands: [4.0; 2], ..Load::default() }));
    assert!(heavy[biceps].effort > light[biceps].effort + 0.1);
    assert!(heavy[at("medial head of left triceps brachii")].effort < heavy[biceps].effort * 0.5);

    // A squat stretches the buttocks and loads the front of the thigh.
    let low = person.bone_matrices(&squat()).unwrap();
    let load = Load::default();
    let down = rig.read(&person, &low, &slack, Some(&load));
    let up = rig.groups(&rig.read(&person, &still, &slack, Some(&load)));
    assert!(down[at("left gluteus maximus")].stretch > 1.1);
    assert!(rig.groups(&down)[group("quads")][0] > up[group("quads")][0] + 0.15, "{:?} {up:?}", rig.groups(&down));

    // Hands on the floor: straight arms lock, bent ones need the triceps.
    let front = |pose: &PoseSpec, load: Load| rig.groups(&rig.read(&person, &person.bone_matrices(pose).unwrap(), &slack, Some(&load)));
    let on_hands = Load { hands: [-0.33 * person.mass_kg; 2], brace: 0.1, ..load };
    let plank = |bend: f32| {
        let mut p = PoseSpec::rest();
        p.rotate("sacrum", [1.0, 0.0, 0.0], 90.0);
        p.rotate_sym("humerus", [0.0, 1.0, 0.0], -90.0 + bend * 0.5);
        for b in ["ulna", "radius"] {
            p.rotate_sym(b, [0.0, 1.0, 0.0], -bend);
        }
        p
    };
    let (straight, bent_arms) = (front(&plank(0.0), on_hands), front(&plank(80.0), on_hands));
    assert!(bent_arms[group("triceps")][0] > straight[group("triceps")][0] + 0.2, "{bent_arms:?} {straight:?}");
    assert!(straight[group("abs")][0] > 0.05, "{straight:?}");

    // Legs held up from lying: the front of the hip lifts them.
    let mut lying = PoseSpec::rest();
    lying.rotate("sacrum", [1.0, 0.0, 0.0], -90.0);
    lying.rotate_sym("femur", [1.0, 0.0, 0.0], -20.0);
    let legs = rig.read(&person, &person.bone_matrices(&lying).unwrap(), &slack, Some(&Load { feet: Some([0.0; 2]), ..load }));
    let (psoas, buttock) = (legs[at("left psoas major")].effort, legs[at("left gluteus maximus")].effort);
    assert!(psoas > 0.05 && psoas > 2.0 * buttock, "{psoas} {buttock}");

    // The chest's weight is on the stomach when it leaves the floor.
    let mut crunch = PoseSpec::rest();
    crunch.rotate("sacrum", [1.0, 0.0, 0.0], -90.0);
    let up = front(&crunch, Load { feet: Some([0.0; 2]), ..load });
    assert!(up[group("abs")][0] > 0.25 && up[group("abs")][0] < 1.0, "{up:?}");
    assert!(up[group("lower_back")][0] < 0.1, "{up:?}");

    // Lifting a weight takes more than holding it, letting it down less.
    let mut more = curl();
    for b in ["ulna", "radius"] {
        more.rotate_sym(b, [0.0, 1.0, 0.0], -10.0);
    }
    let further = rig.read(&person, &person.bone_matrices(&more).unwrap(), &slack, Some(&Load { hands: [4.0; 2], ..load }));
    let (mut lifts, mut lowers) = (further.clone(), light.clone());
    rig.pace(&mut lifts, &light, 0.15);
    rig.pace(&mut lowers, &further, 0.15);
    assert!(lifts[biceps].effort > further[biceps].effort * 1.05, "{} {}", lifts[biceps].effort, further[biceps].effort);
    assert!(lowers[biceps].effort < light[biceps].effort * 0.95, "{} {}", lowers[biceps].effort, light[biceps].effort);

    // Arms out to the sides: the shoulder blades are held too.
    let wide = front(&PoseSpec::rest(), load);
    assert!(wide[group("traps")][0] > 0.02 && wide[group("serratus")][0] > 0.02, "{wide:?}");

    // Bones keep their size, and nothing flies off.
    for (mats, states) in [(&bent, &heavy), (&low, &down)] {
        let skin = person.skin(mats);
        let inner = rig.inner(mats, &skin, states);
        for ((part, now), was) in rig.rig.scan.parts.iter().zip(&inner).zip(&rig.rig.stance) {
            assert!(now.iter().all(|p| p.is_finite()), "{}", part.name);
            for t in part.triangles.iter().step_by(7) {
                let len = |q: &[Vec3]| q[t[0] as usize].distance(q[t[1] as usize]);
                if part.tissue == Tissue::Bone {
                    assert!((len(now) - len(was)).abs() < 1e-4, "{} bends", part.name);
                } else {
                    assert!(len(now) < len(was) * 6.0 + 0.03, "{} tears: {} {}", part.name, len(was), len(now));
                }
            }
        }
    }
}

#[test]
fn slim_man() {
    check(&PersonRecipe::man(3, 1.84, 64.0));
}

#[test]
fn heavy_man() {
    check(&PersonRecipe::man(5, 1.76, 118.0));
}

#[test]
fn woman() {
    check(&PersonRecipe::woman(7, 1.66, 60.0));
}
