// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use foreplay_people::basis::Basis;
use foreplay_people::{Expression, Motion, Person, PersonRecipe, Region};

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
        assert!(mesh.indices.len() > 36_874 * 3);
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

/// Adults are about 7 to 8 heads tall; the scan mean alone is about 8.4.
#[test]
fn heads_are_adult_sized() {
    let base = &foreplay_people::basis::Basis::builtin().base;
    let chin = [0.0, 1.52, 0.137];
    let d2 = |p: &[f32; 3]| -> f32 { p.iter().zip(&chin).map(|(a, b)| (a - b).powi(2)).sum() };
    let chin = (0..base.len())
        .min_by(|&a, &b| d2(&base[a]).total_cmp(&d2(&base[b])))
        .unwrap();
    for r in [
        PersonRecipe::woman(1, 1.68, 59.0),
        PersonRecipe::man(1, 1.79, 77.0),
    ] {
        let skin = Person::new(&r).unwrap().rest_skin();
        let top = skin.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        let low = skin.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let heads = (top - low) / (top - skin[chin][1]);
        assert!((7.0..8.0).contains(&heads), "{heads} heads tall");
    }
}

#[test]
fn movers_keep_planted_feet_still_and_stay_with_the_game() {
    use foreplay_people::{MotionLibrary, Mover, PersonRecipe, Style};
    for style in [
        Style::default(),
        Style::relaxed(),
        Style::confident(),
        Style::tired(),
    ] {
        let t0 = std::time::Instant::now();
        let library = MotionLibrary::own(&style);
        eprintln!("library {:?}", t0.elapsed());
        for person in [
            PersonRecipe::woman(3, 1.58, 55.0),
            PersonRecipe::man(4, 1.92, 90.0),
        ] {
            let person = Person::new(&person).unwrap();
            let mut m = Mover::new(&library, &person, [5.0, 0.0, -3.0], 0.4).unwrap();
            let (dt, mut pos, mut yaw, mut speed) =
                (1.0f32 / 60.0, [5.0f32, 0.0, -3.0], 0.4f32, 0.0f32);
            let (mut slide, mut planted, mut last) = (0.0f32, 0.0f32, m.feet());
            let mut bend = [0.0f32; 4];
            for i in 0..60 * 14 {
                let t = i as f32 * dt;
                // Stand, walk, bend round to the left, run, sprint, stop.
                let want = if t < 1.0 || t > 11.0 {
                    0.0
                } else if t < 7.0 {
                    1.3
                } else if t < 9.0 {
                    3.6
                } else {
                    7.2
                };
                speed += (want - speed) * (1.0 - (-4.0 * dt).exp());
                yaw += if (4.0..5.0).contains(&t) {
                    1.5 * dt
                } else {
                    0.0
                };
                let vel = [yaw.sin() * speed, 0.0, yaw.cos() * speed];
                pos = [pos[0] + vel[0] * dt, 0.0, pos[2] + vel[2] * dt];
                m.follow(pos, yaw, vel, dt);
                let feet = m.feet();
                for a in m.ankles() {
                    assert!(a.is_human(), "an ankle breaks at {t}: {a:?}");
                    for (w, v) in bend.iter_mut().zip([a.up, -a.up, a.roll.abs(), a.twist.abs()]) {
                        *w = w.max(v.to_degrees());
                    }
                }
                for k in 0..2 {
                    let gone = |a: [f32; 3], b: [f32; 3]| (a[0] - b[0]).hypot(a[2] - b[2]);
                    let b = feet[k].ankle;
                    // Braking from a sprint skids, as it does for anybody.
                    let skid = (11.0..12.2).contains(&t);
                    if last[k].stands && feet[k].stands && !skid {
                        // Rolling over heel or ball moves one, never both.
                        slide += gone(last[k].ankle, b).min(gone(last[k].ball, feet[k].ball));
                        planted += dt;
                    }
                    assert!(
                        b[1] > 0.0 && (b[0] - pos[0]).hypot(b[2] - pos[2]) < 1.6,
                        "foot lost at {t}: {b:?} vs {pos:?}"
                    );
                }
                last = feet;
            }
            let rate = slide / planted * 100.0;
            eprintln!("slide {rate:.1} cm/s, ankles up, down, roll, twist {bend:.0?}");
            assert!(rate < 8.0, "planted feet slide {rate:.1} cm/s");
            let skin = person.pose(&m.pose(0.0)).unwrap();
            let low = skin.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            assert!(low.abs() < 0.03, "soles at {low}");
        }
    }
}

#[test]
fn real_hands_and_feet_follow_every_body_and_pose() {
    use foreplay_people::extremities::{self, LimbEnd};
    let parts = extremities::builtin();
    assert_eq!(parts.iter().filter(|e| e.end == LimbEnd::Hand).count(), 2);
    assert_eq!(parts.iter().filter(|e| e.end == LimbEnd::Foot).count(), 2);
    for r in [
        PersonRecipe::woman(3, 1.5, 48.0),
        PersonRecipe::man(5, 1.95, 120.0),
    ] {
        let mut p = Person::new(&r).unwrap();
        for m in [Motion::Idle, Motion::Run] {
            let skin = p.animate(m, 0.2).unwrap();
            for e in parts {
                // Every new vertex stays close to the glove or sock it replaces.
                let hidden: Vec<[f32; 3]> = e
                    .hidden
                    .iter()
                    .map(|&t| skin[p.triangles()[t as usize][0] as usize])
                    .collect();
                let (pos, nrm) = e.place(&skin);
                for (q, n) in pos.iter().zip(&nrm).step_by(7) {
                    let d = hidden
                        .iter()
                        .map(|h| (0..3).map(|k| (h[k] - q[k]).powi(2)).sum::<f32>())
                        .fold(f32::MAX, f32::min)
                        .sqrt();
                    assert!(d < 0.03, "{:?} vertex {d} m from the body", e.end);
                    let l: f32 = n.iter().map(|v| v * v).sum();
                    assert!((l - 1.0).abs() < 1e-3);
                }
            }
        }
        // Feet show only without shoes; switched off, the scan mesh comes back.
        let skin = p.rest_skin();
        assert!(p.outfit.barefoot);
        let barefoot = p.mesh(&skin).positions.len();
        let mut o = p.outfit.clone();
        o.barefoot = false;
        p.set_outfit(o);
        let shod = p.mesh(&skin).positions.len();
        assert!(barefoot > shod);
        p.real_hands = false;
        assert_eq!(p.mesh(&skin).indices.len(), 36_874 * 3);
    }
}

#[test]
fn fingers_bend_at_their_own_joints() {
    use foreplay_people::motion::curl_fingers;
    let p = Person::new(&PersonRecipe::woman(4, 1.7, 62.0)).unwrap();
    let flat = foreplay_people::PoseSpec::rest();
    let mut fist = flat.clone();
    curl_fingers(&mut fist, 1.0);
    let (a, b) = (p.pose(&flat).unwrap(), p.pose(&fist).unwrap());
    let len = |u: [f32; 3], v: [f32; 3]| (0..3).map(|k| (u[k] - v[k]).powi(2)).sum::<f32>().sqrt();
    // The left fingertip comes down toward the palm; nothing above the wrist moves.
    let tip = (0..a.len())
        .max_by(|&i, &j| a[i][0].total_cmp(&a[j][0]))
        .unwrap();
    assert!(b[tip][0] < a[tip][0] - 0.05 && b[tip][1] < a[tip][1] - 0.01);
    let wrist = a[tip][0] - 0.24;
    for (u, v) in a.iter().zip(&b) {
        assert!(u[0].abs() > wrist || len(*u, *v) < 1e-4);
    }
    // Skin edges keep their length: bones turn about this hand's joints.
    let mut stretched = 0;
    for t in p.triangles() {
        let (i, j) = (t[0] as usize, t[1] as usize);
        if len(b[i], b[j]) > 2.5 * len(a[i], a[j]) + 0.002 {
            stretched += 1;
        }
    }
    assert!(stretched < 20, "{stretched} stretched edges");
}

#[test]
fn scan_faces_change_the_head_only_and_are_the_seeds_own() {
    use foreplay_people::ScanFaces;
    let plain = PersonRecipe::woman(3, 1.68, 61.0);
    let recipe = PersonRecipe {
        scan_face: 1.0,
        ..plain
    };
    let far = |a: &Person, b: &Person| -> (f32, f32) {
        // Without the expression: scanned faces rest their lids differently.
        let (a, b) = (&a.body.rest_positions, &b.body.rest_positions);
        let top = a.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        let mut m = (0.0f32, 0.0f32);
        for (p, q) in a.iter().zip(b) {
            let d = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>().sqrt();
            let side = if p[1] > top - 0.33 {
                &mut m.0
            } else {
                &mut m.1
            };
            *side = side.max(d);
        }
        m
    };
    let a = Person::new(&recipe).unwrap();
    assert_eq!(a.rest_skin(), Person::new(&recipe).unwrap().rest_skin());
    let other = Person::new(&PersonRecipe { seed: 4, ..recipe }).unwrap();
    assert!(far(&a, &other).0 > 0.003, "two seeds, two faces");

    // The mean head's own numbers give the mean head back.
    let faces = ScanFaces::builtin();
    let bare = PersonRecipe {
        face_variety: 0.0,
        sculpted_head: 0.0,
        sex: 1.0,
        ..plain
    };
    let same = PersonRecipe {
        scan_face: 1.0,
        ..bare
    };
    let mean = Person::with_scan_face(&same, &faces.origin).unwrap();
    let (head, body) = far(&Person::new(&bare).unwrap(), &mean);
    assert!(head < 1e-3 && body < 1e-3, "{head} {body}");
}

#[test]
fn scan_expressions_move_the_face_and_switch_off() {
    use foreplay_people::ScanExpression;
    let mut p = Person::new(&PersonRecipe::man(5, 1.8, 78.0)).unwrap();
    let rest = p.rest_skin();
    let top = rest.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
    for e in ScanExpression::ALL {
        p.set_scan_expression(e, 1.0);
        let mut most = 0.0f32;
        for (a, b) in rest.iter().zip(&p.rest_skin()) {
            let d = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
            assert!(d < 1e-4 || a[1] > top - 0.33, "{e:?} moved the body");
            most = most.max(d);
        }
        assert!((0.002..0.06).contains(&most), "{e:?} moves {most} m");
        p.set_scan_expression(e, 0.0);
        assert_eq!(rest, p.rest_skin());
    }
}

#[test]
fn damaged_scan_face_files_are_errors() {
    use foreplay_people::scan_face::{BUILTIN_SCAN_FACES as B, ScanFaces};
    assert!(ScanFaces::from_bytes(&B[..B.len() - 1]).is_err());
    assert!(ScanFaces::from_bytes(b"FPGF0001").is_err());
    let mut b = B.to_vec();
    b[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(ScanFaces::from_bytes(&b).is_err());
}

/// Cheeks and jaw widen with body mass; the skull does not follow as much.
#[test]
fn heavier_people_have_fuller_scanned_faces() {
    let base = &foreplay_people::basis::Basis::builtin().base;
    let nearest = |q: [f32; 3]| {
        let d2 = |p: &[f32; 3]| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>();
        (0..base.len())
            .min_by(|&a, &b| d2(&base[a]).total_cmp(&d2(&base[b])))
            .unwrap()
    };
    let (cheek, skull) = (nearest([0.06, 1.55, 0.08]), nearest([0.08, 1.68, 0.03]));
    let faces = foreplay_people::ScanFaces::builtin();
    assert!((20.0..30.0).contains(&faces.average_bmi));
    for sex in [0.0, 1.0] {
        let wide = |bmi: f32| {
            let mut c = faces.average(sex, [1.0; 4]);
            faces.set_weight(&mut c, bmi);
            let mut v = base.clone();
            faces.add_into(&mut v, &c, 1.0);
            (v[cheek][0], v[skull][0])
        };
        let (lean, heavy) = (wide(19.0), wide(38.0));
        let (grown, bone) = (heavy.0 - lean.0, heavy.1 - lean.1);
        assert!((0.004..0.03).contains(&grown), "cheek {grown} m");
        assert!(bone < 0.6 * grown, "skull {bone} m, cheek {grown} m");
    }
}

/// Skin tone goes with the scanned face, and every tone still turns up.
#[test]
fn scanned_people_have_a_skin_tone_that_fits_their_face() {
    use foreplay_people::ScanFaces;
    let (mut fair, mut tan, mut deep) = (0, 0, 0);
    for seed in 0..2000 {
        let r = PersonRecipe::random_scanned(seed);
        assert_eq!(r.skin_tone, ScanFaces::skin_tone(seed));
        let g = ScanFaces::groups(seed);
        let black = g[3] / g.iter().sum::<f32>();
        if black < 0.05 {
            assert!(r.skin_tone < 0.72, "seed {seed}: {}", r.skin_tone);
        }
        if black > 0.8 {
            assert!(r.skin_tone > 0.6, "seed {seed}: {}", r.skin_tone);
        }
        match r.skin_tone {
            t if t < 0.3 => fair += 1,
            t if t < 0.6 => tan += 1,
            _ => deep += 1,
        }
    }
    assert!(fair > 150 && tan > 600 && deep > 300, "{fair} {tan} {deep}");
}

/// Everyone in the scanned cast builds, has a name of their own and a face
/// of their own.
#[test]
fn the_scan_cast_builds_and_nobody_shares_a_face() {
    use foreplay_people::{SCAN_CAST, scan_person};
    let mut seen: Vec<(&str, Vec<[f32; 3]>)> = Vec::new();
    for p in SCAN_CAST {
        assert_eq!(scan_person(&p.name.to_uppercase()), Some(p));
        let person = p.person().unwrap();
        assert_eq!(person.recipe.skin_tone, p.skin_tone);
        let skin = person.rest_skin();
        for (name, other) in &seen {
            assert_ne!(*name, p.name);
            assert!(skin != *other, "{name} and {} look the same", p.name);
        }
        seen.push((p.name, skin));
    }
}

/// Each scanned-face slider moves its own measurement and no other.
#[test]
fn scan_feature_sliders_keep_to_their_own_measurement() {
    use foreplay_people::{ScanFaces, ScanFeature};
    let faces = ScanFaces::builtin();
    let measure = |c: &[f32]| {
        let mut v = foreplay_people::basis::Basis::builtin().base.clone();
        faces.add_into(&mut v, c, 1.0);
        ScanFeature::ALL.map(|f| f.measure(&v))
    };
    let mean = faces.average(0.0, [1.0; 4]);
    let before = measure(&mean);
    for f in ScanFeature::ALL {
        let mut c = mean.clone();
        faces.shape(&mut c, &[(f, 2.0)]);
        let after = measure(&c);
        for g in ScanFeature::ALL {
            let mm = (after[g as usize] - before[g as usize]) * 1000.0;
            if g == f {
                assert!(mm > 1.0 && mm < 8.0, "{f:?} moved {mm} mm");
            } else {
                assert!(mm.abs() < 0.4, "{f:?} moved {g:?} by {mm} mm");
            }
        }
    }
}

#[test]
fn the_base_body_is_plain_skin_with_nothing_painted_on() {
    let recipe = PersonRecipe::woman(4, 1.68, 62.0);
    let p = Person::new(&recipe).unwrap();
    assert!(p.outfit.plain);
    assert!(p.outfit.barefoot);
    assert!(p.regions().iter().all(|r| *r == Region::Skin));
    // Garment partition remains intact for mesh clothes (LooseGarment::outfit).
    let gr = p.outfit.garment_regions(&p.rest_skin());
    assert!(gr.contains(&Region::Top) && gr.contains(&Region::Bottom) && gr.contains(&Region::Shoes));
    assert_eq!(foreplay_people::LooseGarment::outfit(&p).len(), 3);
    // Explicit opt-in restores painted street-distance crowd colours.
    let painted = Person::new_painted(&recipe).unwrap();
    assert!(!painted.outfit.plain && !painted.outfit.barefoot);
    assert!(painted.regions().contains(&Region::Top));
    assert!(painted.regions().contains(&Region::Hair));
}

#[test]
fn hands_hang_in_line_with_the_forearm() {
    let p = Person::new(&PersonRecipe::woman(4, 1.68, 62.0)).unwrap();
    let mats = p.bone_matrices(&Motion::Idle.pose(&p.anatomy, 0.0)).unwrap();
    let at = |name: &str| -> [f32; 3] {
        let i = foreplay_anatomy::pose::bone_index(&p.anatomy, name).unwrap();
        let (m, h) = (&mats[i], p.anatomy.bones()[i].head);
        std::array::from_fn(|r| m[r][0] * h[0] + m[r][1] * h[1] + m[r][2] * h[2] + m[r][3])
    };
    for s in ["L", "R"] {
        let [elbow, wrist, knuckle] =
            ["ulna", "carpal_proximal", "finger_proximal_3"].map(|b| at(&format!("{b}.{s}")));
        // Seen from the side: how far each leans forward, degrees.
        let lean = |a: [f32; 3], b: [f32; 3]| (b[2] - a[2]).atan2(a[1] - b[1]).to_degrees();
        let bend = lean(wrist, knuckle) - lean(elbow, wrist);
        assert!((-25.0..5.0).contains(&bend), "{s}: the hand is cocked {bend} degrees");
    }
}

#[test]
fn the_wrist_joint_sits_inside_the_wrist() {
    for recipe in [PersonRecipe::woman(4, 1.68, 62.0), PersonRecipe::man(5, 1.80, 80.0)] {
        let p = Person::new(&recipe).unwrap();
        let head = |b: &str| {
            let i = foreplay_anatomy::pose::bone_index(&p.anatomy, b).unwrap();
            p.anatomy.bones()[i].head
        };
        let (elbow, wrist) = (head("ulna.L"), head("carpal_proximal.L"));
        // The arm lies along X here. A ring of skin just above the wrist.
        let x = wrist[0] - 0.12 * (wrist[0] - elbow[0]);
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for q in p.body.rest_positions.iter().filter(|q| (q[0] - x).abs() < 0.01) {
            for k in 0..2 {
                lo[k] = lo[k].min(q[k + 1]);
                hi[k] = hi[k].max(q[k + 1]);
            }
        }
        for k in 0..2 {
            let off = 0.5 * (lo[k] + hi[k]) - wrist[k + 1];
            assert!(off.abs() < 0.012, "the wrist joint is {off} m off the middle");
        }
    }
}
