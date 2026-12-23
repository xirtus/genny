// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Single fat pads and bones, hormones and life.

use foreplay_people::{
    BodyArea, Bone, FatPad, Hormones, Life, Motion, Muscle, Person, PersonRecipe, PoseSpec,
    body_type,
};

fn woman() -> PersonRecipe {
    PersonRecipe {
        sex: 0.0,
        height_m: 1.68,
        mass_kg: Some(62.0),
        body_fat: 0.25,
        ..PersonRecipe::default()
    }
}

fn skin(r: &PersonRecipe) -> Vec<[f32; 3]> {
    let p = Person::new(r).expect("person");
    p.pose(&PoseSpec::rest()).expect("rest")
}

fn height(v: &[[f32; 3]]) -> f32 {
    let (lo, hi) = v
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[1]), h.max(p[1])));
    hi - lo
}

/// Height (share of the body) and size in cm of the biggest change.
fn biggest_move(a: &[[f32; 3]], b: &[[f32; 3]]) -> (f32, f32) {
    let h = height(a);
    let (mut at, mut most) = (0.0, 0.0);
    for (p, q) in a.iter().zip(b) {
        let d = p
            .iter()
            .zip(q)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt();
        if d > most {
            (at, most) = (p[1] / h, d);
        }
    }
    (at, 100.0 * most)
}

#[test]
fn every_fat_pad_grows_its_own_place() {
    let base = skin(&woman());
    for (pad, lo, hi) in [
        (FatPad::Chin, 0.80, 0.90),
        (FatPad::UpperArm, 0.70, 0.86),
        (FatPad::Chest, 0.68, 0.80),
        (FatPad::Back, 0.64, 0.78),
        (FatPad::Flanks, 0.54, 0.68),
        (FatPad::UpperBelly, 0.60, 0.70),
        (FatPad::LowerBelly, 0.51, 0.62),
        (FatPad::Hips, 0.42, 0.58),
        (FatPad::Buttocks, 0.44, 0.57),
        (FatPad::InnerThigh, 0.33, 0.48),
        (FatPad::OuterThigh, 0.33, 0.52),
        (FatPad::Knee, 0.22, 0.35),
        (FatPad::Calf, 0.12, 0.26),
    ] {
        let mut r = woman();
        r.layers.set_fat(pad, 1.0);
        let v = skin(&r);
        let (at, cm) = biggest_move(&base, &v);
        assert!((lo..hi).contains(&at), "{pad:?} moved the skin at {at}");
        assert!((0.2..2.0).contains(&cm), "{pad:?} moved it {cm} cm");
        assert!((height(&v) - height(&base)).abs() < 0.004, "{pad:?} height");
    }
}

#[test]
fn bones_change_the_frame_and_keep_the_height() {
    let base = skin(&woman());
    for bone in Bone::ALL {
        for sd in [-2.0, 2.0] {
            let mut r = woman();
            r.layers.set_bone(bone, sd);
            let p = Person::new(&r).expect("person");
            let v = p.pose(&PoseSpec::rest()).expect("rest");
            assert!(
                (height(&v) - height(&base)).abs() < 0.006,
                "{bone:?} height"
            );
            assert!(biggest_move(&base, &v).1 > 0.15, "{bone:?} did nothing");
            let walk = p.animate(Motion::Walk, 0.4).expect("walk");
            assert!(walk.iter().flatten().all(|x| x.is_finite()));
        }
    }
}

fn same(a: &PersonRecipe, b: &PersonRecipe) {
    let near = |x: f32, y: f32, what: &str| assert!((x - y).abs() < 1e-3, "{what}: {x} {y}");
    near(a.sex, b.sex, "sex");
    near(a.body_fat, b.body_fat, "fat");
    near(a.muscle, b.muscle, "muscle");
    near(a.mass_kg.unwrap(), b.mass_kg.unwrap(), "mass");
    for area in BodyArea::ALL {
        near(a.body.get(area), b.body.get(area), area.name());
    }
    for pad in FatPad::ALL {
        near(a.layers.fat(pad), b.layers.fat(pad), pad.name());
    }
    near(a.layers.tone, b.layers.tone, "tone");
}

#[test]
fn hormones_and_life_can_be_moved_and_put_back() {
    let start = woman();
    let mut r = start.clone();
    r.set_hormones(Hormones::typical(0.0));
    r.set_life(Life::default());
    same(&r, &start);
    for (e, t) in [(0.2, 0.9), (1.0, 1.0), (0.0, 0.0), (0.7, 0.4)] {
        r.set_hormones(Hormones {
            estrogen: e,
            testosterone: t,
        });
        r.set_life(Life {
            age_years: 78.0,
            fitness: 0.9,
            weight: 0.5,
        });
        assert_eq!(
            r.hormones(),
            Hormones {
                estrogen: e,
                testosterone: t
            }
        );
    }
    r.set_life(Life::default());
    r.set_hormones(Hormones::typical(0.0));
    same(&r, &start);
}

#[test]
fn each_hormone_works_alone() {
    let tape = |e: f32, t: f32| {
        let mut r = woman();
        r.set_hormones(Hormones {
            estrogen: e,
            testosterone: t,
        });
        let p = Person::new(&r).expect("person");
        let v = p.pose(&PoseSpec::rest()).expect("rest");
        assert!((height(&v) - 1.68).abs() < 0.02);
        [BodyArea::Hips, BodyArea::Ribcage, BodyArea::UpperArms].map(|a| p.tape.cm(a))
    };
    let (low, more_e, more_t) = (tape(0.4, 0.3), tape(0.9, 0.3), tape(0.4, 0.8));
    assert!(more_e[0] > low[0] + 3.0, "estrogen widens the hips");
    assert!(more_t[1] > low[1] + 3.0, "testosterone widens the ribs");
    assert!(more_t[2] > low[2] + 1.0, "testosterone grows the arms");
}

#[test]
fn a_whole_life_builds_and_only_adults() {
    for sex in [0.0, 1.0] {
        for t in [0.0, 0.5, 1.0] {
            let mut r = PersonRecipe { sex, ..woman() };
            let l = Life::at(t);
            r.set_life(l);
            let p = Person::new(&r).expect("person");
            let mut pose = Motion::Idle.pose(&p.anatomy, 0.0);
            l.stoop(&mut pose);
            assert!(
                p.pose(&pose)
                    .expect("pose")
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite())
            );
        }
    }
    let mut r = woman();
    r.set_life(Life {
        age_years: 9.0,
        ..Life::default()
    });
    assert_eq!(r.life().age_years, 18.0);
}

#[test]
fn average_people_measure_like_the_survey() {
    // ANSUR II averages, read off a fit by height and weight, cm: thigh
    // (just below the buttocks) and hips. The tape rings here sit a little
    // lower than the survey's, so only the size is held, within 8 percent.
    use foreplay_people::BodyArea::{Hips, Waist};
    for (recipe, hips) in [
        (PersonRecipe::woman(0, 1.63, 66.0), 102.0),
        (PersonRecipe::man(0, 1.76, 77.0), 98.5),
    ] {
        let person = Person::new(&PersonRecipe {
            variety: 0.0,
            ..recipe
        })
        .unwrap();
        let got = person.tape.cm(Hips);
        assert!(
            (got / hips - 1.0).abs() < 0.08,
            "hips {got:.1}, survey {hips}"
        );
        assert!(
            (person.mass_kg / recipe.mass_kg.unwrap() - 1.0).abs() < 0.03,
            "{}",
            person.mass_kg
        );
        // Heavier people are bigger around the waist, by more than 8 mm a kilo.
        let heavy = PersonRecipe {
            mass_kg: Some(recipe.mass_kg.unwrap() + 15.0),
            variety: 0.0,
            ..recipe
        };
        let more = Person::new(&heavy).unwrap().tape.cm(Waist) - person.tape.cm(Waist);
        assert!(more > 10.0, "waist grew {more:.1} cm");
    }
}

#[test]
fn raised_arms_leave_no_bag_under_the_arm() {
    use foreplay_people::PoseSpec;
    let person = Person::new(&PersonRecipe {
        variety: 0.0,
        ..PersonRecipe::man(0, 1.80, 84.0)
    })
    .unwrap();
    let skin = person.pose(&PoseSpec::rest()).unwrap();
    // Lowest skin of the level arm, by distance from the middle: it must
    // rise all the way from the armpit to the elbow, never sag again.
    let low = |x: f32| {
        skin.iter()
            .filter(|p| (p[0] - x).abs() < 0.012 && p[1] > 1.1)
            .fold(f32::MAX, |m, p| m.min(p[1]))
    };
    let line: Vec<f32> = (0..8).map(|i| low(0.23 + 0.02 * i as f32)).collect();
    assert!(line.windows(2).all(|w| w[1] > w[0] - 0.006), "{line:?}");
    assert!(line[1] - line[0] < 0.06, "a step under the arm: {line:?}");
}

/// Everyone's calf swells high at the back and narrows to the heel tendon,
/// and more muscle makes it swell more.
#[test]
fn calves_swell_high_and_taper_to_the_heel() {
    // How far the back of the leg stands behind the knee-to-ankle line.
    let back = |person: &Person, t: f32| {
        let at = |name| {
            let i = foreplay_anatomy::pose::bone_index(&person.anatomy, name).unwrap();
            person.anatomy.bones()[i].head
        };
        let (k, a) = (at("tibia.L"), at("talus.L"));
        let c = [
            k[0] + (a[0] - k[0]) * t,
            k[1] + (a[1] - k[1]) * t,
            k[2] + (a[2] - k[2]) * t,
        ];
        person
            .body
            .rest_positions
            .iter()
            .filter(|p| p[0] > 0.0 && (p[0] - c[0]).abs() < 0.1 && (p[1] - c[1]).abs() < 0.012)
            .fold(0.0_f32, |m, p| m.max(c[2] - p[2]))
    };
    for recipe in [
        PersonRecipe::woman(3, 1.66, 64.0),
        PersonRecipe::man(3, 1.78, 80.0),
        body_type("Runway").unwrap().recipe(2),
        body_type("Bodybuilder").unwrap().recipe(2),
    ] {
        let p = Person::new(&recipe).unwrap();
        let line: Vec<f32> = (0..10).map(|i| back(&p, 0.05 + 0.09 * i as f32)).collect();
        assert!(line[2].max(line[3]) > 1.12 * line[0], "no swell: {line:?}");
        assert!(line[7] < 0.65 * line[3], "no taper: {line:?}");
        // One smooth swell, no second one lower down.
        assert!(line[4..].windows(2).all(|w| w[1] < w[0]), "{line:?}");
    }
    let mut strong = PersonRecipe::woman(3, 1.66, 64.0);
    let plain = back(&Person::new(&strong).unwrap(), 0.28);
    strong.layers.set_muscle(Muscle::Calves, 1.0);
    assert!(back(&Person::new(&strong).unwrap(), 0.28) > plain + 0.001);
}

#[test]
fn hips_come_forward_under_the_ribs() {
    let mut r = PersonRecipe::woman(3, 1.70, 60.0);
    let a = Person::new(&r).unwrap().body.rest_positions;
    r.layers.set_bone(Bone::PelvisForward, 3.0);
    let b = Person::new(&r).unwrap().body.rest_positions;
    let mean = |lo: f32, hi: f32| {
        let d: Vec<f32> = a
            .iter()
            .zip(&b)
            .filter(|(p, _)| p[0].abs() < 0.12 && (lo..hi).contains(&p[1]))
            .map(|(p, q)| q[2] - p[2])
            .collect();
        d.iter().sum::<f32>() / d.len() as f32
    };
    // Standing straight again, that reads as the ribs moving back.
    let (feet, hips, ribs) = (mean(0.0, 0.1), mean(0.92, 1.0), mean(1.1, 1.2));
    assert!((hips - feet).abs() < 0.005, "{feet} {hips}");
    assert!(hips - ribs > 0.02, "{hips} {ribs}");
}
