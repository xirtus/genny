// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

use foreplay_people::basis::Basis;
use foreplay_people::{Expression, Motion, Person, PersonRecipe};

#[test]
fn builtin_basis_reads() {
    let b = Basis::builtin();
    assert_eq!(b.vertex_count(), 18_439);
    assert_eq!(b.body.len(), 20);
    assert_eq!(b.head.shapes.len(), 20);
    assert_eq!(b.expressions.shapes.len(), 72);
    assert_eq!(b.joints.len(), 127);
    assert!(Basis::from_bytes(b"FPPL0001junk").is_err());
    assert!(Basis::from_bytes(b"nope").is_err());
}

#[test]
fn same_seed_same_person_and_hits_height_and_mass() {
    let r = PersonRecipe::woman(3, 1.66, 60.0);
    let a = Person::new(&r).unwrap();
    let b = Person::new(&r).unwrap();
    assert_eq!(a.body.rest_positions, b.body.rest_positions);
    assert!((a.mass_kg - 60.0).abs() < 0.5, "mass {}", a.mass_kg);
    let skin = a.animate(Motion::Idle, 0.0).unwrap();
    let (lo, hi) = skin
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[1]), h.max(p[1])));
    // Genny re-fits the skeleton, so allow a couple of centimetres.
    assert!(
        ((hi - lo) - 1.66).abs() < 0.05,
        "standing height {}",
        hi - lo
    );
}

#[test]
fn crowd_differs_and_motion_is_finite() {
    let crowd = Person::crowd(4, 11).unwrap();
    assert_ne!(crowd[0].body_coefficients, crowd[1].body_coefficients);
    for p in &crowd {
        for m in [Motion::Idle, Motion::Walk, Motion::Run] {
            for i in 0..4 {
                let s = p.animate(m, i as f32 * 0.1).unwrap();
                assert!(s.iter().flatten().all(|v| v.is_finite()));
            }
        }
        let mesh = p.mesh(&p.animate(Motion::Walk, 0.3).unwrap());
        assert_eq!(mesh.positions.len(), mesh.uvs.len());
        assert_eq!(mesh.indices.len(), 36_874 * 3);
    }
}

#[test]
fn expressions_move_only_the_face() {
    let mut p = Person::new(&PersonRecipe::man(5, 1.8, 78.0)).unwrap();
    let rest = p.rest_skin();
    let top = rest.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
    for e in Expression::ALL {
        p.set_face(&e.muscles());
        let s = p.rest_skin();
        let mut moved = 0.0f32;
        for (a, b) in rest.iter().zip(&s) {
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            if d > 1e-5 {
                assert!(
                    a[1] > top - 0.35,
                    "{} moved a vertex below the head",
                    e.name()
                );
            }
            moved = moved.max(d);
        }
        if e != Expression::Neutral {
            assert!(
                moved > 0.002 && moved < 0.05,
                "{} max move {moved}",
                e.name()
            );
        }
    }
}

#[test]
fn cc0_head_sculpts_load_and_are_small() {
    let h = foreplay_people::basis::HeadSculpts::builtin();
    assert!(h.index.len() > 3000);
    let n = foreplay_people::basis::Basis::builtin().vertex_count() as u32;
    assert!(h.index.iter().all(|&i| i < n));
    for d in h.female.iter().chain(&h.male) {
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(l < 0.02, "offset {l} m");
    }
}
