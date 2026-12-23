// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skin slides over what it covers, folds where it is squeezed, and its
//! close-up relief stays within life size.

use foreplay_skin::{SkinMesh, SkinSlide, SlideTuning, Vein, VeinMap, Wrinkles, look, strain};

type V3 = [f32; 3];

fn dist(a: V3, b: V3) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

const AROUND: usize = 28;
const RINGS: usize = 61;

/// An arm: a tube 60 cm long and 8 cm thick along x, open at both ends.
fn tube() -> (Vec<V3>, Vec<[u32; 3]>) {
    let mut p = Vec::new();
    for i in 0..RINGS {
        for k in 0..AROUND {
            let a = std::f32::consts::TAU * k as f32 / AROUND as f32;
            p.push([i as f32 * 0.01 - 0.3, 0.04 * a.cos(), 0.04 * a.sin()]);
        }
    }
    let mut t = Vec::new();
    for i in 0..RINGS - 1 {
        for k in 0..AROUND {
            let (a, b) = ((i * AROUND + k) as u32, (i * AROUND + (k + 1) % AROUND) as u32);
            let (c, d) = (a + AROUND as u32, b + AROUND as u32);
            t.extend([[a, b, c], [b, d, c]]);
        }
    }
    (p, t)
}

/// Bends the tube at its middle by `deg`, blending over a few centimetres.
fn bend(p: &[V3], deg: f32) -> Vec<V3> {
    p.iter()
        .map(|&[x, y, z]| {
            let w = ((x + 0.03) / 0.06).clamp(0.0, 1.0);
            let a = deg.to_radians();
            let (s, c) = a.sin_cos();
            let turned = [c * x - s * y, s * x + c * y, z];
            [0, 1, 2].map(|k| [x, y, z][k] * (1.0 - w) + turned[k] * w)
        })
        .collect()
}

/// Loose skin with both ends tied down.
fn arm(slack: f32) -> SkinMesh {
    let (p, t) = tube();
    let s = p.iter().map(|q| if q[0].abs() > 0.28 { 0.0 } else { slack }).collect();
    SkinMesh::new(p, t, s)
}

#[test]
fn sliding_shares_out_the_stretch() {
    let m = arm(0.02);
    let body = bend(&m.rest, 90.0);
    let mut s = SkinSlide::new(&m, SlideTuning::default());
    for _ in 0..10 {
        s.solve(&m, &body);
    }
    let worst = |p: &[V3]| strain(&m, p).iter().fold(1.0f32, |w, s| w.max(s.most));
    let (glued, slid) = (worst(&body), worst(s.positions()));
    assert!(slid - 1.0 < 0.75 * (glued - 1.0), "glued {glued} slid {slid}");
    let moved = body.iter().zip(s.positions()).map(|(a, b)| dist(*a, *b)).fold(0.0, f32::max);
    assert!(moved > 0.004 && moved < 0.03, "moved {moved}");
}

#[test]
fn skin_stays_on_the_body() {
    let m = arm(0.02);
    let body = bend(&m.rest, 70.0);
    let mut s = SkinSlide::new(&m, SlideTuning::default());
    let skin = s.solve(&m, &body).to_vec();
    // The straight half is a true cylinder: every point lies in its facets.
    for (r, q) in m.rest.iter().zip(&skin) {
        if r[0] < -0.06 && q[0] < -0.05 {
            let radius = (q[1] * q[1] + q[2] * q[2]).sqrt();
            assert!((0.0395..=0.0401).contains(&radius), "{radius}");
        }
    }
    // Where it is tied down it does not move at all.
    for i in 0..m.rest.len() {
        if m.slack[i] == 0.0 {
            assert!(dist(skin[i], body[i]) < 1e-6);
        }
    }
}

#[test]
fn glued_means_glued() {
    let m = arm(0.02);
    let body = bend(&m.rest, 90.0);
    let mut s = SkinSlide::new(&m, SlideTuning { slide: 0.0, ..SlideTuning::default() });
    for (a, b) in s.solve(&m, &body).iter().zip(&body) {
        assert!(dist(*a, *b) < 1e-6);
    }
}

#[test]
fn turning_the_whole_body_strains_nothing() {
    let m = arm(0.02);
    let moved: Vec<V3> = m.rest.iter().map(|p| [2.0 - p[1], 1.0 + p[0], p[2] - 3.0]).collect();
    for s in strain(&m, &moved) {
        assert!((s.most - 1.0).abs() < 1e-3 && (s.least - 1.0).abs() < 1e-3, "{s:?}");
    }
}

#[test]
fn strain_reads_a_known_squeeze() {
    let m = arm(0.02);
    let now: Vec<V3> = m.rest.iter().map(|p| [0.8 * p[0], p[1], p[2]]).collect();
    for s in strain(&m, &now) {
        assert!((s.least - 0.8).abs() < 1e-3 && (s.most - 1.0).abs() < 1e-3, "{s:?}");
        assert!(s.across[0].abs() > 0.999, "{s:?}");
    }
}

fn folds(m: &SkinMesh, squeeze: f32, frames: usize) -> Wrinkles {
    let now: Vec<V3> = m.rest.iter().map(|p| [squeeze * p[0], p[1], p[2]]).collect();
    let (s, spacing) = (strain(m, &now), vec![0.03; m.rest.len()]);
    let mut w = Wrinkles::new(m);
    for _ in 0..frames {
        w.update(m, &s, &spacing, 0.0, 6);
    }
    w
}

#[test]
fn folds_come_only_with_squeezing_and_deepen_with_it() {
    let m = arm(0.02);
    let tall = |q: f32| folds(&m, q, 10).folds.iter().map(|f| f.height).fold(0.0, f32::max);
    assert!(tall(1.0) < 1e-6);
    assert!(tall(1.2) < 1e-6);
    let (some, more) = (tall(0.8), tall(0.65));
    assert!(some > 0.000_5 && more > 1.5 * some && more < 0.02, "{some} {more}");
}

#[test]
fn folds_run_across_the_squeeze_and_line_up() {
    let m = arm(0.02);
    let w = folds(&m, 0.7, 40);
    for f in &w.folds {
        let l = (f.wave[0].powi(2) + f.wave[1].powi(2) + f.wave[2].powi(2)).sqrt();
        assert!(f.wave[0].abs() > 0.97 * l, "{f:?}");
    }
    // Round the arm, neighbours agree about where the crease is.
    let mut agree = 0.0;
    let mut count = 0.0;
    for i in 10..RINGS - 10 {
        for k in 0..AROUND {
            let (a, b) = (w.folds[i * AROUND + k], w.folds[i * AROUND + (k + 1) % AROUND]);
            let turn = if a.wave[0] * b.wave[0] < 0.0 { a.phase + b.phase } else { a.phase - b.phase };
            agree += turn.cos();
            count += 1.0;
        }
    }
    assert!(agree / count > 0.85, "{}", agree / count);
}

#[test]
fn folds_do_not_swim() {
    let m = arm(0.02);
    let (a, b) = (folds(&m, 0.7, 60), folds(&m, 0.7, 61));
    let drift: f32 = a.folds.iter().zip(&b.folds).map(|(a, b)| 1.0 - (a.phase - b.phase).cos()).sum::<f32>()
        / a.folds.len() as f32;
    assert!(drift < 0.01, "{drift}");
}

#[test]
fn close_up_relief_is_life_size() {
    let spots = || (0..4000).map(|i| [0.000_37 * i as f32, 0.02 * (i as f32 * 0.7).sin(), 0.01]);
    let most = |f: &dyn Fn(V3) -> f32| spots().map(f).fold(0.0, f32::max);
    assert_eq!(most(&|p| look::goosebumps(p, 0.0, 1)), 0.0);
    let goose = most(&|p| look::goosebumps(p, 1.0, 1));
    assert!((0.000_2..0.000_6).contains(&goose), "{goose}");
    assert_eq!(most(&|p| look::beads(p, 0.0, 1).height), 0.0);
    let (damp, dripping) = (most(&|p| look::beads(p, 12.0, 1).height), most(&|p| look::beads(p, 60.0, 1).height));
    assert!(damp < 0.000_6 && dripping > damp && dripping < 0.003, "{damp} {dripping}");
}

#[test]
fn veins_swell_and_hide_under_fat() {
    let v = Vein { points: vec![[0.0; 3], [0.05, 0.0, 0.0], [0.1, 0.01, 0.0]], radius: vec![0.0015; 3] };
    let m = VeinMap::new(&[v]);
    let on = [0.03, 0.0, 0.0];
    let (calm, full, fat) = (m.at(on, 0.1, 0.000_5), m.at(on, 1.0, 0.000_5), m.at(on, 1.0, 0.02));
    assert!(full.height > 10.0 * calm.height && full.height < 0.003);
    assert!(fat.height < 0.02 * full.height && fat.tint < 0.02);
    assert_eq!(m.at([0.03, 0.02, 0.0], 1.0, 0.0).tint, 0.0);
}
