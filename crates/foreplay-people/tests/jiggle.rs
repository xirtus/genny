// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Jiggle: flesh follows the physics, on lean and heavy bodies.

use foreplay_people::{Jiggle, JiggleDrive, Motion, MotionLibrary, Mover, Person, PersonRecipe, Style};
use foreplay_skin::BodyMotion;

fn person(woman: bool, kg: f32) -> Person {
    let r = if woman { PersonRecipe::woman(0, 1.66, kg) } else { PersonRecipe::man(0, 1.78, kg) };
    Person::new(&PersonRecipe { variety: 0.0, ..r }).unwrap()
}

fn len(v: &[f32; 3]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// The front of the belly at the height of the navel.
fn belly(p: &Person) -> usize {
    let rest = &p.body.rest_positions;
    let y = 0.61 * p.rest_height();
    (0..rest.len())
        .filter(|&i| rest[i][0].abs() < 0.02 && (rest[i][1] - y).abs() < 0.03)
        .max_by(|&a, &b| rest[a][2].total_cmp(&rest[b][2]))
        .unwrap()
}

/// Offsets at the end of `secs` of `motion`, and the furthest the belly went.
fn film(p: &Person, j: &mut Jiggle, motion: Motion, secs: f32, fps: f32, speed: f32) -> (Vec<[f32; 3]>, f32) {
    let (b, mut most) = (belly(p), 0.0f32);
    j.reset();
    for f in 0..=(secs * fps).round() as usize {
        let t = f as f32 / fps;
        let mut pose = motion.pose(&p.anatomy, t);
        pose.root_translation[2] += speed * t;
        let mats = p.bone_matrices(&pose).unwrap();
        j.step(&mats, &p.skin(&mats), &JiggleDrive::default(), 1.0 / fps);
        most = most.max(len(&j.offsets()[b]));
    }
    (j.offsets(), most)
}

#[test]
fn standing_flesh_is_where_the_shape_says() {
    let p = person(true, 100.0);
    let mut j = Jiggle::new(&p).unwrap();
    let mats = p.bone_matrices(&Motion::Idle.pose(&p.anatomy, 0.0)).unwrap();
    let skin = p.skin(&mats);
    for _ in 0..60 {
        j.step(&mats, &skin, &JiggleDrive::default(), 1.0 / 60.0);
    }
    let far = j.offsets().iter().map(len).fold(0.0, f32::max);
    assert!(far < 2e-4, "{far}");
}

#[test]
fn heavy_bodies_move_more_and_slower_than_lean_ones() {
    for woman in [true, false] {
        let got: Vec<(f32, f32)> = [55.0, 85.0, 136.0]
            .iter()
            .map(|&kg| {
                let p = person(woman, kg);
                let mut j = Jiggle::new(&p).unwrap();
                (film(&p, &mut j, Motion::Run, 2.0, 60.0, 0.0).1, j.frequency(belly(&p)))
            })
            .collect();
        println!("belly, metres and Hz: {got:?}");
        assert!(got[0].0 < got[1].0 && got[1].0 < got[2].0, "{got:?}");
        assert!(got[0].1 > got[1].1 && got[1].1 > got[2].1, "{got:?}");
        assert!((0.01..0.08).contains(&got[2].0) && (1.5..6.0).contains(&got[2].1), "{got:?}");
    }
}

#[test]
fn the_frame_rate_and_steady_travel_change_nothing() {
    let p = person(false, 120.0);
    let mut j = Jiggle::new(&p).unwrap();
    let (base, _) = film(&p, &mut j, Motion::Run, 1.5, 120.0, 0.0);
    for (fps, speed) in [(30.0, 0.0), (60.0, 0.0), (120.0, 8.0)] {
        let (o, _) = film(&p, &mut j, Motion::Run, 1.5, fps, speed);
        let mut off: Vec<f32> =
            o.iter().zip(&base).map(|(a, b)| len(&std::array::from_fn(|k| a[k] - b[k]))).collect();
        off.sort_by(f32::total_cmp);
        let (typical, most) = (off[off.len() / 2], off[off.len() * 99 / 100]);
        println!("{fps} fps, {speed} m/s: half within {typical}, 99 % within {most}");
        assert!(typical < 0.001 && most < 0.004, "{fps} {speed}: {typical} {most}");
    }
}

#[test]
fn tensed_muscle_and_tight_clothes_hold_still() {
    let p = person(false, 80.0);
    let n = p.body.rest_positions.len();
    let mut j = Jiggle::new(&p).unwrap();
    let shake = |j: &mut Jiggle, tension: f32| {
        let tension = vec![tension; n];
        let mats = p.bone_matrices(&Motion::Idle.pose(&p.anatomy, 0.0)).unwrap();
        let skin = p.skin(&mats);
        j.reset();
        let mut sum = 0.0;
        for f in 0..60 {
            let up = 0.02 * (f as f32 * 0.4).sin();
            let moved: Vec<[f32; 3]> = skin.iter().map(|q| [q[0], q[1] + up, q[2]]).collect();
            let drive = JiggleDrive { tension: Some(&tension), ..JiggleDrive::default() };
            j.step(&mats, &moved, &drive, 1.0 / 60.0);
            sum += j.offsets().iter().map(len).sum::<f32>() / n as f32;
        }
        sum
    };
    let slack = shake(&mut j, 0.0);
    let tense = shake(&mut j, 1.0);
    j.wear(&vec![1.0; n], 1.5);
    let held = shake(&mut j, 0.0);
    println!("slack {slack} tense {tense} held {held}");
    assert!(tense < 0.7 * slack && held < 0.7 * slack);
}

#[test]
fn a_stop_swings_and_settles() {
    let p = person(true, 120.0);
    let mut j = Jiggle::new(&p).unwrap();
    let (b, mats) = (belly(&p), p.bone_matrices(&Motion::Idle.pose(&p.anatomy, 0.0)).unwrap());
    let skin = p.skin(&mats);
    let mut track = Vec::new();
    for f in 0..180 {
        // Falling at 2 m/s until 0.5 s, then still.
        let y = 2.0 * (0.5 - f as f32 / 60.0).max(0.0);
        let moved: Vec<[f32; 3]> = skin.iter().map(|q| [q[0], q[1] + y, q[2]]).collect();
        j.step(&mats, &moved, &JiggleDrive::default(), 1.0 / 60.0);
        track.push(j.offsets()[b][1]);
    }
    let low = track[30..60].iter().copied().fold(0.0, f32::min);
    let back = track[30..90].iter().copied().fold(0.0, f32::max);
    assert!(low < -0.01 && back > 0.05 * -low, "down {low}, back up {back}");
    assert!(track[150..].iter().all(|y| y.abs() < 0.0005), "{:?}", &track[150..]);
}

#[test]
fn breath_lifts_the_chest_and_a_cut_starts_over() {
    let p = person(false, 75.0);
    let mut j = Jiggle::new(&p).unwrap();
    let mats = p.bone_matrices(&Motion::Idle.pose(&p.anatomy, 0.0)).unwrap();
    let skin = p.skin(&mats);
    let motion = BodyMotion { breath: 1.0, ..BodyMotion::default() };
    let out = j.step(&mats, &skin, &JiggleDrive { motion, ..JiggleDrive::default() }, 1.0 / 60.0).to_vec();
    let most = out.iter().zip(&skin).map(|(a, b)| a[2] - b[2]).fold(0.0, f32::max);
    assert!((0.005..0.03).contains(&most), "{most}");
    let far: Vec<[f32; 3]> = skin.iter().map(|q| [q[0] + 50.0, q[1], q[2]]).collect();
    j.step(&mats, &far, &JiggleDrive::default(), 1.0 / 60.0);
    assert!(j.offsets().iter().map(len).fold(0.0, f32::max) < 2e-4);
}

#[test]
fn fat_adds_up_to_the_person() {
    for (woman, kg) in [(true, 45.0), (true, 64.0), (true, 120.0), (false, 80.0), (false, 136.0)] {
        let p = person(woman, kg);
        let j = Jiggle::new(&p).unwrap();
        let rest = &p.body.rest_positions;
        let mut volume = 0.0;
        for t in &foreplay_people::basis::Basis::builtin().triangles {
            let [a, b, c] = t.map(|i| rest[i as usize]);
            let (u, v): ([f32; 3], [f32; 3]) =
                (std::array::from_fn(|k| b[k] - a[k]), std::array::from_fn(|k| c[k] - a[k]));
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            volume += len(&n) / 2.0 * t.iter().map(|&i| j.fat()[i as usize]).sum::<f32>() / 3.0;
        }
        let want = 0.8 * foreplay_people::jiggle::fat_share(&p.recipe) * p.mass_kg / 920.0;
        println!("{woman} {kg} kg: {volume} of {want} m3");
        assert!((volume / want - 1.0).abs() < 0.15, "{woman} {kg}: {volume} {want}");
    }
}

/// Up and down range of an average woman's breasts against her ribs, against
/// treadmill measurements (PMC6413842, means of its women): running 44 mm
/// without support and 14 to 34 mm in sports tops, walking 12 and 6 to 10 mm.
/// Ours is set on the loose side of that average.
#[test]
fn breasts_move_as_far_as_measured() {
    let p = person(true, 64.0);
    let rest = &p.body.rest_positions;
    let k = p.rest_height() / 1.7;
    let chest = (0..rest.len())
        .filter(|&i| rest[i][2] > 0.0)
        .min_by(|&a, &b| {
            let d = |i: usize| (rest[i][0] / k - 0.09).powi(2) + (rest[i][1] / k - 1.22).powi(2);
            d(a).total_cmp(&d(b))
        })
        .unwrap();
    let library = MotionLibrary::own(&Style::relaxed());
    let mut j = Jiggle::new(&p).unwrap();
    for (hold, speed, low, high) in
        [(0.0, 2.9, 40.0, 75.0), (1.0, 2.9, 14.0, 40.0), (0.0, 1.35, 9.0, 24.0), (1.0, 1.35, 5.0, 14.0)]
    {
        j.wear(&vec![1.0; rest.len()], hold);
        j.reset();
        let mut mover = Mover::new(&library, &p, [0.0; 3], 0.0).unwrap();
        let (mut least, mut most, mut z, dt) = (1.0f32, -1.0f32, 0.0, 1.0 / 60.0);
        for f in 0..240 {
            z += speed * dt;
            mover.follow([0.0, 0.0, z], 0.0, [0.0, 0.0, speed], dt);
            let mats = p.bone_matrices(&mover.pose(0.0)).unwrap();
            j.step(&mats, &p.skin(&mats), &JiggleDrive::default(), dt);
            if f > 90 {
                let y = j.offsets()[chest][1];
                (least, most) = (least.min(y), most.max(y));
            }
        }
        let range = 1000.0 * (most - least);
        println!("support {hold}, {speed} m/s: {range:.0} mm");
        assert!((low..high).contains(&range), "support {hold}, {speed} m/s: {range} mm");
    }
}
