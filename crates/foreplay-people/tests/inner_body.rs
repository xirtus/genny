// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use bevy_math::Vec3;
use foreplay_people::{BodyScan, Person, PersonRecipe, PoseSpec, Tissue, limb_vessels, surface_veins};

struct Stood {
    person: Person,
    skin: Vec<[f32; 3]>,
    cover: (Vec<Vec3>, Vec<[u32; 3]>),
}

fn stand(recipe: &PersonRecipe) -> Stood {
    let person = Person::new(recipe).unwrap();
    let mut pose = PoseSpec::rest();
    pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -66.0);
    let skin = person.pose(&pose).unwrap();
    let cover = (skin.iter().map(|&p| p.into()).collect(), person.triangles().to_vec());
    Stood { person, skin, cover }
}

/// How often a straight line from `p` leaves the skin, less how often it enters.
fn inside(p: Vec3, (pos, tris): &(Vec<Vec3>, Vec<[u32; 3]>)) -> bool {
    let dir = Vec3::new(0.031, 0.017, 1.0);
    let mut turns = 0;
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        let (e1, e2) = (b - a, c - a);
        let h = dir.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-14 {
            continue;
        }
        let s = p - a;
        let u = s.dot(h) / det;
        let q = s.cross(e1);
        let v = dir.dot(q) / det;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && e2.dot(q) / det > 0.0 {
            turns += if det > 0.0 { -1 } else { 1 };
        }
    }
    turns != 0
}

/// Metres from `p` to the nearest spot on the skin.
fn from_skin(p: Vec3, (pos, tris): &(Vec<Vec3>, Vec<[u32; 3]>)) -> f32 {
    let edge = |a: Vec3, b: Vec3| {
        let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-20)).clamp(0.0, 1.0);
        p.distance(a + (b - a) * t)
    };
    tris.iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| pos[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            let over = [(a, b), (b, c), (c, a)].iter().all(|&(a, b)| (b - a).cross(p - a).dot(n) >= 0.0);
            if over && n != Vec3::ZERO { (p - a).dot(n).abs() } else { edge(a, b).min(edge(b, c)).min(edge(c, a)) }
        })
        .fold(f32::MAX, f32::min)
}

fn span(p: &[Vec3]) -> f32 {
    let mid = p.iter().sum::<Vec3>() / p.len() as f32;
    let far = |from: Vec3| p.iter().copied().max_by(|a, b| a.distance(from).total_cmp(&b.distance(from))).unwrap();
    let a = far(mid);
    a.distance(far(a))
}

#[test]
fn the_scan_reads_and_leaves_reproductive_organs_out() {
    let scan = BodyScan::builtin();
    assert!(scan.parts.len() > 850, "{} parts", scan.parts.len());
    for name in ["left femur", "right deltoid", "left rectus abdominis", "mandible", "jejunum"] {
        let found = scan.part(name).is_some() || scan.parts.iter().any(|p| p.name.contains(name));
        assert!(found, "{name}");
    }
    for p in &scan.parts {
        assert!(!["penis", "testis", "prostate", "seminal"].iter().any(|w| p.name.contains(w)), "{}", p.name);
        assert!(p.triangles.iter().flatten().all(|&i| (i as usize) < p.positions.len()), "{}", p.name);
        assert!(p.fibres.is_empty() || p.fibres.len() == p.positions.len(), "{}", p.name);
    }
    assert!(BodyScan::from_bytes(b"nope").is_err());
}

fn fits(recipe: &PersonRecipe) {
    let s = stand(recipe);
    let scan = BodyScan::builtin();
    let body = scan.fit(&s.person, &s.skin, (&s.cover.0, &s.cover.1)).unwrap();
    assert_eq!(body.positions.len(), scan.parts.len());

    // Everything stays under the skin.
    let (mut all, mut out, mut worst) = (0, 0, (0.0, String::new()));
    for (p, q) in scan.parts.iter().zip(&body.positions) {
        assert!(q.iter().all(|p| p.is_finite()), "{}", p.name);
        if p.tissue != Tissue::Guide && p.tissue != Tissue::Eye {
            for &x in q.iter().step_by(97) {
                all += 1;
                if !inside(x, &s.cover) {
                    out += 1;
                    let far = from_skin(x, &s.cover);
                    if far > worst.0 {
                        worst = (far, p.name.clone());
                    }
                }
            }
        }
    }
    assert!(out * 80 < all, "{out} of {all} points are outside the skin");
    assert!(worst.0 < 0.008, "{worst:?} is that many metres outside the skin");

    // Long bones keep the proportions of a skeleton: same on both sides, and
    // all scaled alike.
    let grown = |name: &str| {
        let i = scan.part(name).unwrap();
        span(&body.positions[i]) / span(&scan.parts[i].positions)
    };
    for bone in ["femur", "tibia", "humerus", "ulna"] {
        let (l, r) = (grown(&format!("left {bone}")), grown(&format!("right {bone}")));
        assert!((l / r - 1.0).abs() < 0.04, "{bone}: {l} {r}");
        assert!((0.75..1.35).contains(&l), "{bone}: {l}");
    }
}

#[test]
fn a_man_holds_his_anatomy() {
    fits(&PersonRecipe::man(3, 1.80, 78.0));
}

#[test]
fn a_heavy_man_holds_his_anatomy() {
    fits(&PersonRecipe::man(5, 1.74, 112.0));
}

#[test]
fn a_woman_holds_her_anatomy() {
    fits(&PersonRecipe::woman(8, 1.64, 59.0));
}

#[test]
fn veins_run_just_under_the_skin() {
    let s = stand(&PersonRecipe::man(3, 1.80, 78.0));
    let veins = surface_veins(&s.person, &s.skin).unwrap();
    for name in ["cephalic vein", "basilic vein", "great saphenous vein"] {
        assert_eq!(veins.iter().filter(|v| v.name == name).count(), 2, "{name}: one per side");
    }
    let mut deep = 0.0_f32;
    for v in &veins {
        assert!(v.surface && v.points.len() == v.radii.len(), "{}", v.name);
        for p in v.points.iter().step_by(6) {
            let near = from_skin(*p, &s.cover);
            deep = deep.max(near);
        }
    }
    assert!(deep < 0.025, "a surface vein lies {deep} m deep");
    assert!(limb_vessels(&s.person, &s.skin).unwrap().len() > veins.len());
}
