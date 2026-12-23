// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Living skin on real game people.

use foreplay_anatomy::pose::Side;
use foreplay_people::{FaceMuscles, LivingSkin, Motion, Person, PersonRecipe, skin_veins::skin_veins};
use foreplay_skin::{Drive, SkinRegion, Surroundings};

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

fn man() -> Person {
    Person::new(&PersonRecipe { variety: 0.0, ..PersonRecipe::man(3, 1.80, 78.0) }).unwrap()
}

fn bent_arm(p: &Person, deg: f32) -> Vec<[f32; 3]> {
    let mut pose = Motion::Idle.pose(&p.anatomy, 0.0);
    for b in ["ulna", "radius"] {
        pose.rotate_side(b, Side::Left, [0.0, 1.0, 0.0], -deg);
    }
    p.pose(&pose).unwrap()
}

#[test]
fn a_bending_elbow_slides_and_folds_and_a_standing_body_stays_smooth() {
    let p = man();
    let mut s = LivingSkin::new(&p);
    let stand = p.animate(Motion::Idle, 0.0).unwrap();
    s.settle(&stand);
    let deep = |s: &LivingSkin| s.folds.folds.iter().filter(|f| f.height > 0.001).count() as f32 / stand.len() as f32;
    assert!(deep(&s) < 0.03, "standing folds {}", deep(&s));

    let body = bent_arm(&p, 125.0);
    s.reset();
    let skin = s.settle(&body).to_vec();
    let mut far = 0.0f32;
    for i in 0..skin.len() {
        let d = dist(skin[i], body[i]);
        assert!(d.is_finite() && d < 0.045, "{i} slid {d}");
        // Faces belong to the face muscles.
        if s.mesh.slack[i] == 0.0 {
            assert!(d < 1e-6);
        }
        if matches!(s.region(i), SkinRegion::Forearms | SkinRegion::UpperArms) {
            far = far.max(d);
        }
    }
    assert!(far > 0.004, "elbow skin slid only {far}");
    let arm = (0..skin.len())
        .filter(|&i| body[i][0] > 0.0 && s.region(i) == SkinRegion::Forearms)
        .map(|i| s.folds.folds[i].height)
        .fold(0.0, f32::max);
    assert!(arm > 0.000_5, "elbow folds {arm}");
}

#[test]
fn frames_flow_without_jumps() {
    let mut p = man();
    // One fold in this man's armpit can settle two ways, and a hair's breadth
    // (20 grams, or a smile) decides which: hold the face so it stays put.
    p.set_face(&FaceMuscles::default());
    let mut s = LivingSkin::new(&p);
    let mut last = s.settle(&bent_arm(&p, 60.0)).to_vec();
    let mut held = bent_arm(&p, 60.0);
    for k in 1..12 {
        let body = bent_arm(&p, 60.0 + 2.0 * k as f32);
        let now = s.settle(&body).to_vec();
        for i in 0..now.len() {
            let (skin, under) = (dist(now[i], last[i]), dist(body[i], held[i]));
            assert!(skin < under + 0.008, "frame {k} vertex {i} jumped {skin}, body {under}");
        }
        (last, held) = (now, body);
    }
}

#[test]
fn every_dial_moves_only_its_own_reaction() {
    let p = man();
    let mut s = LivingSkin::new(&p);
    s.vitals.advance(900.0, &Drive::run(3.6), &Surroundings::at(27.0));
    let all = s.look();
    s.controls.sweat = 0.0;
    let dry = s.look();
    s.controls.veins = 0.0;
    let flat = s.look();
    assert!(all.iter().any(|v| v.water > 20.0) && all.iter().any(|v| v.veins > 0.7));
    for ((a, b), c) in all.iter().zip(&dry).zip(&flat) {
        assert_eq!((b.water, b.flush, b.veins, b.goose), (0.0, a.flush, a.veins, a.goose));
        assert_eq!((c.water, c.flush, c.veins), (0.0, a.flush, 0.0));
    }
}

#[test]
fn every_region_is_there_on_both_sides() {
    let p = man();
    let s = LivingSkin::new(&p);
    let rest = p.rest_skin();
    for r in SkinRegion::ALL {
        let (mut left, mut right) = (0usize, 0usize);
        for (i, q) in rest.iter().enumerate() {
            if s.region(i) == r {
                if q[0] > 0.0 { left += 1 } else { right += 1 }
            }
        }
        assert!(left > 20 && right > 20, "{r:?} {left} {right}");
        assert!((left as f32 / right as f32 - 1.0).abs() < 0.3, "{r:?} {left} {right}");
    }
}

#[test]
fn veins_lie_on_the_skin_of_every_build() {
    for r in [PersonRecipe::man(3, 1.85, 72.0), PersonRecipe::woman(5, 1.60, 90.0)] {
        let p = Person::new(&r).unwrap();
        let rest = p.rest_skin();
        let veins = skin_veins(&p);
        assert!(veins.len() >= 30, "{}", veins.len());
        for v in &veins {
            assert_eq!(v.points.len(), v.radius.len());
            for w in v.points.windows(2) {
                assert!(dist(w[0], w[1]) < 0.035, "gap {}", dist(w[0], w[1]));
            }
            for q in &v.points {
                let near = rest.iter().map(|r| dist(*r, *q)).fold(1.0, f32::min);
                // Broad hips have triangles 4 cm across.
                assert!(near < 0.025, "{near} off the skin");
            }
        }
    }
}
