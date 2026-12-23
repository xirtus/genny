// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::control::{Simulation, Wish};
use crate::database::{Database, Weights};
use crate::ik::two_bone;
use crate::inertia::{Inertializer, PoseVel};
use crate::runtime::{LoopBaseline, Matcher, Output};
use crate::skeleton::{Clip, Globals, Rig, mirror_clip};
use bevy_math::{Quat, Vec3};

/// A synthetic biped walking +Z: hips, two legs, legs swing sinusoidally.
fn synth_bvh(frames: usize, speed_cm_s: f32) -> String {
    let mut s = String::from(
        "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n\
JOINT LeftLeg\n{\nOFFSET 10 -5 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT LeftShin\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT LeftFoot\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT LeftToeBase\n{\nOFFSET 0 -5 12\nCHANNELS 3 Zrotation Yrotation Xrotation\nEnd Site\n{\nOFFSET 0 0 5\n}\n}\n}\n}\n}\n\
JOINT RightLeg\n{\nOFFSET -10 -5 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT RightShin\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT RightFoot\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT RightToeBase\n{\nOFFSET 0 -5 12\nCHANNELS 3 Zrotation Yrotation Xrotation\nEnd Site\n{\nOFFSET 0 0 5\n}\n}\n}\n}\n}\n}\nMOTION\n",
    );
    s += &format!("Frames: {frames}\nFrame Time: 0.033333\n");
    for f in 0..frames {
        let t = f as f32 / 30.0;
        let ph = t * std::f32::consts::TAU * 0.9;
        let z = speed_cm_s * t;
        s += &format!("0 100 {z} 0 0 0 ");
        for (side, off) in [(1.0, 0.0f32), (-1.0, std::f32::consts::PI)] {
            let _ = side;
            let hip = 20.0 * (ph + off).sin();
            let knee = 30.0 * (0.5 - 0.5 * (ph + off).cos());
            s += &format!("0 0 {} 0 0 {} 0 0 0 0 0 0 ", -hip, knee);
        }
        s += "\n";
    }
    s
}

fn db() -> Database {
    let (sk, walk) = crate::bvh::parse(&synth_bvh(120, 130.0), 0.01).unwrap();
    let (_, idle) = crate::bvh::parse(&synth_bvh(120, 0.0), 0.01).unwrap();
    Database::build(sk, &[("idle".into(), idle), ("walk".into(), walk)], Weights::default())
}

#[test]
fn bvh_reads_hierarchy_and_units() {
    let (sk, clip) = crate::bvh::parse(&synth_bvh(10, 100.0), 0.01).unwrap();
    assert_eq!(sk.len(), 9);
    assert_eq!(clip.len(), 10);
    assert!((clip.root[0].y - 1.0).abs() < 1e-5);
    assert_eq!(sk.parents[sk.find(&["LeftShin"]).unwrap()], sk.find(&["LeftLeg"]));
    assert!(Rig::detect(&sk).is_some());
}

#[test]
fn two_bone_reaches_target_and_keeps_lengths() {
    let (sk, clip) = crate::bvh::parse(&synth_bvh(1, 0.0), 0.01).unwrap();
    let rig = Rig::detect(&sk).unwrap();
    let mut rot = clip.rot[0].clone();
    let mut g = Globals::default();
    sk.fk(clip.root[0], &rot, &mut g);
    let leg = rig.legs[0];
    let target = g.pos[leg.ankle] + Vec3::new(0.05, 0.12, 0.15);
    two_bone(&sk, &mut rot, &mut g, clip.root[0], leg, target);
    assert!((g.pos[leg.ankle] - target).length() < 2e-3, "{:?} vs {target:?} knee {:?} hip {:?}", g.pos[leg.ankle], g.pos[leg.knee], g.pos[leg.hip]);
    assert!(((g.pos[leg.knee] - g.pos[leg.hip]).length() - 0.45).abs() < 1e-3);
}

#[test]
fn inertialization_starts_at_source_and_decays() {
    let n = 3;
    let src = PoseVel { rot: vec![Quat::from_rotation_x(0.5); n], hips: Vec3::Y, ang: vec![Vec3::ZERO; n], hips_vel: Vec3::ZERO };
    let dst = PoseVel { rot: vec![Quat::IDENTITY; n], hips: Vec3::ZERO, ang: vec![Vec3::ZERO; n], hips_vel: Vec3::ZERO };
    let mut i = Inertializer::new(n, 0.1);
    i.transition(&src, &dst);
    let mut p = dst.clone();
    i.apply(&mut p, 1.0 / 30.0);
    assert!(p.rot[0].angle_between(Quat::IDENTITY) > 0.4);
    for _ in 0..60 {
        p = dst.clone();
        i.apply(&mut p, 1.0 / 30.0);
    }
    assert!(p.rot[0].angle_between(Quat::IDENTITY) < 0.01);
    assert!(p.hips.length() < 0.01);
}

#[test]
fn spring_prediction_heads_for_the_wish() {
    let s = Simulation::new(Vec3::ZERO, 0.0);
    let w = Wish { velocity: Vec3::new(1.0, 0.0, 0.0), facing: None };
    let p = s.predict(&w);
    assert!(p[2].0.x > p[1].0.x && p[1].0.x > p[0].0.x && p[0].0.x > 0.0);
    assert!(p[2].1 > 1.2, "heading turns toward +X: {}", p[2].1);
}

#[test]
fn matcher_walks_when_asked_and_stands_when_not() {
    let db = std::sync::Arc::new(db());
    let mut m = Matcher::new(db, "idle", Vec3::ZERO, 0.0);
    let mut o = Output::default();
    let walk = Wish { velocity: Vec3::new(0.0, 0.0, 1.3), facing: None };
    for _ in 0..90 {
        m.step(&walk, &mut o);
    }
    assert!(o.pos.z > 1.5, "walked {}", o.pos.z);
    assert_eq!(o.clip, "walk");
    let z = o.pos.z;
    for _ in 0..90 {
        m.step(&Wish::default(), &mut o);
    }
    assert!(o.pos.z - z < 1.2);
    assert_eq!(o.clip, "idle");
}

#[test]
fn baseline_moves_with_the_simulation() {
    let db = db();
    let mut b = LoopBaseline::new(&db, "idle", "walk", "walk", Vec3::ZERO, 0.0);
    let mut o = Output::default();
    for _ in 0..60 {
        b.step(&Wish { velocity: Vec3::new(0.0, 0.0, 1.3), facing: None }, &mut o);
    }
    assert!((o.pos - o.sim_pos).length() < 1e-5);
    assert!(o.pos.z > 1.0);
}

#[test]
fn mirror_swaps_sides_and_reflects() {
    let (sk, clip) = crate::bvh::parse(&synth_bvh(5, 100.0), 0.01).unwrap();
    let m = mirror_clip(&sk, &clip);
    let (l, r) = (sk.find(&["LeftLeg"]).unwrap(), sk.find(&["RightLeg"]).unwrap());
    let q = clip.rot[3][r];
    assert!((m.rot[3][l].x - q.x).abs() < 1e-6 && (m.rot[3][l].y + q.y).abs() < 1e-6);
    let c2: Clip = mirror_clip(&sk, &m);
    assert!(c2.rot[3][l].angle_between(clip.rot[3][l]) < 1e-5);
}

/// A clean walk with real stances: feet stand on prints, hips glide.
fn stepping_walk(seconds: f32) -> (crate::skeleton::Skeleton, Clip) {
    let (sk, _) = crate::bvh::parse(&synth_bvh(2, 0.0), 0.01).unwrap();
    let rig = Rig::detect(&sk).unwrap();
    let (fps, speed, cycle) = (30.0, 1.3f32, 1.1f32);
    let mut clip = Clip { fps, root: vec![], rot: vec![] };
    let mut g = Globals::default();
    for i in 0..(seconds * fps) as usize {
        let t = i as f32 / fps;
        let root = Vec3::new(0.0, 0.95, speed * t);
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        for (k, leg) in rig.legs.iter().enumerate() {
            rot[leg.hip] = Quat::from_rotation_x(-0.3);
            rot[leg.knee] = Quat::from_rotation_x(0.6);
            rot[leg.ankle] = Quat::from_rotation_x(-0.3);
            sk.fk(root, &rot, &mut g);
            let ph = t / cycle + 0.5 * k as f32;
            let (n, x) = (ph.floor(), ph.fract());
            // 60 % on the ground, then swing to the next print.
            let s = ((x - 0.6) / 0.4).clamp(0.0, 1.0);
            let ease = s * s * (3.0 - 2.0 * s);
            let z = speed * cycle * (n - 0.5 * k as f32 + 0.3 + ease);
            let side = sk.offsets[leg.hip].x;
            let target = Vec3::new(side, 0.07 + 0.12 * (std::f32::consts::PI * s).sin(), z);
            two_bone(&sk, &mut rot, &mut g, root, *leg, target);
        }
        clip.root.push(root);
        clip.rot.push(rot);
    }
    (sk, clip)
}

fn standing(sk: &crate::skeleton::Skeleton) -> Clip {
    Clip { fps: 30.0, root: vec![Vec3::new(0.0, 1.015, 0.0); 60], rot: vec![vec![Quat::IDENTITY; sk.len()]; 60] }
}

#[test]
fn grown_turn_ends_turned_and_planted_feet_stay_put() {
    use crate::grow::{Gait, Plan, Turn};
    let (sk, walk) = stepping_walk(8.0);
    let stand = standing(&sk);
    let gait = Gait::new(&sk, &walk, &stand).expect("steady steps");
    assert!((gait.speed() - 1.3).abs() < 0.1, "{}", gait.speed());
    for degrees in [90.0f32, -45.0] {
        let plan = Plan { turns: vec![Turn { at: 0.5, seconds: 0.9, degrees, slow_to: 0.7 }], ..Plan::default() };
        let clip = gait.grow(&plan).expect("grown");
        let last = crate::skeleton::yaw_of(*clip.rot.last().unwrap().first().unwrap()).to_degrees();
        assert!((last - degrees).abs() < 6.0, "wanted {degrees}, got {last}");
        // Low ankles stand still.
        let rig = Rig::detect(&sk).unwrap();
        let mut g = Globals::default();
        let mut prev: Option<[Vec3; 2]> = None;
        let (mut planted, mut slid) = (0, 0);
        for f in 0..clip.len() {
            sk.fk(clip.root[f], &clip.rot[f], &mut g);
            let now = rig.legs.map(|l| g.pos[l.ankle]);
            if let Some(p) = prev {
                for k in 0..2 {
                    if now[k].y < 0.075 && p[k].y < 0.075 {
                        planted += 1;
                        slid += ((now[k] - p[k]).length() > 0.01) as usize;
                    }
                }
            }
            prev = Some(now);
        }
        assert!(planted > 60, "{planted}");
        assert!(slid * 20 < planted, "{slid} of {planted} planted frames slid");
    }
}

#[test]
fn grown_start_and_stop_stand_still_at_the_right_end() {
    use crate::grow::{Gait, Plan};
    let (sk, walk) = stepping_walk(8.0);
    let stand = standing(&sk);
    let gait = Gait::new(&sk, &walk, &stand).expect("steady steps");
    let speed = |c: &Clip, i: usize| (c.root[i + 1] - c.root[i]).length() * c.fps;
    let start = gait.grow(&Plan { from_stand: true, ..Plan::default() }).unwrap();
    assert!(speed(&start, 0) < 0.05 && speed(&start, start.len() - 5) > 1.1);
    let stop = gait.grow(&Plan { to_stand: true, seconds: 2.0, ..Plan::default() }).unwrap();
    assert!(speed(&stop, 2) > 1.1 && speed(&stop, stop.len() - 5) < 0.05);
    // Hands and feet move without a jump all the way through.
    for c in [&start, &stop] {
        let worst = (0..c.len() - 1).map(|i| speed(c, i)).fold(0.0, f32::max);
        assert!(worst < 2.0, "{worst}");
    }
}

#[test]
fn body_driver_puts_feet_where_the_motion_puts_them() {
    use crate::body::{BodyBone, BodyDriver, BodyNames, BodyPose};
    let (sk, walk) = stepping_walk(3.0);
    // The same body with longer shins, named its own way, soles at y = 0.
    let mut rest = Globals::default();
    let tall = 0.03;
    sk.fk(Vec3::new(0.0, 1.0 + tall, 0.0), &vec![Quat::IDENTITY; sk.len()], &mut rest);
    let mut bones: Vec<BodyBone> = (0..sk.len())
        .map(|j| {
            let below = sk.names[j].contains("Foot") || sk.names[j].contains("Toe");
            let head = rest.pos[j] - Vec3::Y * if below { tall } else { 0.0 };
            BodyBone { name: sk.names[j].replace("Left", "l_").replace("Right", "r_"), parent: sk.parents[j], head, tail: head + Vec3::NEG_Y * 0.1 }
        })
        .collect();
    let feet: Vec<(String, usize, Vec3)> = bones.iter().enumerate().filter(|b| b.1.name.ends_with("Foot")).map(|(i, b)| (b.name.replace("Foot", "Heel"), i, b.head)).collect();
    for (name, p, head) in feet {
        bones.push(BodyBone { name, parent: Some(p), head, tail: head - Vec3::Z * 0.06 });
    }
    // Side names come after the stem in `BodyNames`.
    for b in &mut bones {
        for s in ["l_", "r_"] {
            if let Some(r) = b.name.strip_prefix(s) {
                b.name = format!("{r}.{}", &s[..1]);
            }
        }
    }
    let names = BodyNames {
        spine: &[("Hips", "Hips", "Hips", 0.0)],
        limbs: &[("Leg", "Leg", "Shin"), ("Shin", "Shin", "Foot"), ("Foot", "Foot", ""), ("ToeBase", "ToeBase", "")],
        leg: ["Leg", "Shin", "Foot", "ToeBase", "Heel"],
        arm: ["Arm", "ForeArm", "", "Hand"],
        knuckle: "",
        sides: [".l", ".r"],
    };
    let mut d = BodyDriver::new(&sk, &names, bones).expect("all legs found");
    assert!(d.leg_ratio > 1.02);
    let rig = Rig::detect(&sk).unwrap();
    let mut g = Globals::default();
    let mut pose = BodyPose::default();
    for f in 0..walk.len() {
        sk.fk(walk.root[f], &walk.rot[f], &mut g);
        let down = rig.legs.map(|l| g.pos[l.ankle].y < 0.075);
        d.drive(&g, down, 0.0, 1.0 / 30.0, &mut pose);
        for (k, l) in d.legs().iter().enumerate() {
            let (is, want) = (pose.pos[l.ankle], g.pos[rig.legs[k].ankle]);
            assert!(is.y > -0.01);
            if down[k] && f > 3 {
                assert!(Vec3::new(is.x - want.x, 0.0, is.z - want.z).length() < 0.005, "frame {f}: {is} vs {want}");
            }
        }
    }
}

/// A step the growing misses leaves both feet in the air far too long.
#[test]
fn our_own_motion_never_floats() {
    let db = crate::own::database(&crate::own::Style::default());
    let mut air = 0;
    for (i, f) in db.frames.iter().enumerate() {
        let same = i > 0 && db.frames[i - 1].clip == f.clip;
        air = if f.contact == [false; 2] { if same { air + 1 } else { 1 } } else { 0 };
        assert!(air as f32 / db.fps < 0.31, "{} floats at frame {}", db.names[f.clip], f.index);
    }
}

#[test]
fn side_steps_face_ahead_and_go_sideways() {
    use crate::own::{Style, strafe};
    let (sk, c) = (crate::own::skeleton(), strafe(&Style::default(), 90.0, 1.3));
    let db = Database::build(sk, &[("walk_strafe_90".into(), c)], Weights::default());
    let f = &db.frames[db.frames.len() / 2];
    // One second ahead: to the left (+X), still facing +Z.
    assert!(f.raw[19] > 1.0 && f.raw[20].abs() < 0.1, "goes to {} {}", f.raw[19], f.raw[20]);
    assert!(f.raw[26] > 0.99, "faces {} {}", f.raw[25], f.raw[26]);
}

#[test]
fn joints_stop_where_people_do() {
    use crate::joints::{Ankle, Joint, limit};
    use Joint::*;
    let bone = |j: Joint, left: bool| match j {
        Neck => Vec3::Y,
        Shoulder | Elbow | Wrist => if left { Vec3::X } else { Vec3::NEG_X },
        _ => Vec3::NEG_Y,
    };
    // Everyday poses come back untouched, on both sides.
    for (j, axis, a) in [(Knee, Vec3::X, 2.0), (Hip, Vec3::X, -1.6), (Hip, Vec3::Z, 0.6), (Elbow, Vec3::Y, -2.0), (Shoulder, Vec3::Z, -1.4), (Shoulder, Vec3::Y, -1.6), (Neck, Vec3::Y, 1.0), (Ankle, Vec3::X, 0.4)] {
        for left in [true, false] {
            let mirrored = !left && axis != Vec3::X && j != Neck;
            let q = Quat::from_axis_angle(axis, if mirrored { -a } else { a });
            assert!(limit(j, left, q).angle_between(q) < 1e-3, "{j:?} left {left} changed {axis} {a}");
        }
    }
    // A knee and an elbow never fold backwards.
    assert!((limit(Knee, true, Quat::from_rotation_x(-1.2)) * Vec3::NEG_Y).z < 0.07);
    for (left, s) in [(true, 1.0), (false, -1.0)] {
        assert!((limit(Elbow, left, Quat::from_rotation_y(1.2 * s)) * bone(Elbow, left)).z > -0.09);
    }
    // Any turn at all ends up human, evenly for left and right.
    for i in 1..4000 {
        let r = |k: f32| (i as f32 * k).sin();
        let q = Quat::from_xyzw(r(1.31), r(2.17), r(3.71), r(0.77)).normalize();
        let m = Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
        for j in [Neck, Shoulder, Elbow, Wrist, Hip, Knee, Ankle, Toes] {
            let (l, rr) = (limit(j, true, q), limit(j, false, m));
            assert!(l.is_finite() && (l.length() - 1.0).abs() < 1e-3, "{j:?} {q}");
            let way = |q: Quat, left| q * bone(j, left);
            let (a, b) = (way(l, true), way(rr, false));
            assert!((a - Vec3::new(-b.x, b.y, b.z)).length() < 0.01, "{j:?} {q}: {a} {b}");
        }
        assert!(Ankle::of(limit(Ankle, true, q)).is_human());
        assert!((limit(Shoulder, true, q) * Vec3::X).z > -0.85);
    }
}

/// Thrown off at any speed, over a step or not: it stands in the end, a foot
/// that is down stays where it is, and nothing jumps.
#[test]
fn running_it_out_ends_on_both_feet() {
    use crate::runout::Runout;
    let sk = crate::own::skeleton();
    let rig = Rig::detect(&sk).unwrap();
    let dt = 1.0 / 120.0;
    for (speed, side, kerb) in [(4.4f32, true, 0.17f32), (2.0, true, 0.0), (6.5, false, 0.0), (0.0, false, 0.0), (5.0, true, 0.0)] {
        // Crouched, across the way it goes.
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        rot[0] = Quat::from_rotation_y(if side { -1.2 } else { 0.0 });
        for l in rig.legs {
            rot[l.hip] = Quat::from_rotation_x(-0.8);
            rot[l.knee] = Quat::from_rotation_x(1.4);
            rot[l.ankle] = Quat::from_rotation_x(-0.6);
        }
        let mut g = Globals::default();
        sk.fk(Vec3::new(0.0, 0.85, 0.0), &rot, &mut g);
        let ground = move |p: Vec3| if p.z > 0.45 { kerb } else { 0.0 };
        let mut r = Runout::new(&sk, &g, Vec3::Z * speed).unwrap();
        let (mut last, mut was, mut jolt, mut slide) = (g, [false; 2], 0.0f32, 0.0f32);
        for i in 0..480 {
            r.step(dt, &ground);
            let now = r.pose();
            for (j, (a, b)) in now.pos.iter().zip(&last.pos).enumerate() {
                assert!(a.is_finite());
                if a.distance(*b) / dt > jolt.max(8.0) { eprintln!("  {i} {} {:.1}", sk.names[j], a.distance(*b) / dt); }
                jolt = jolt.max(a.distance(*b) / dt);
            }
            let down = r.planted();
            for (k, l) in rig.legs.iter().enumerate() {
                if down[k] && was[k] {
                    slide = slide.max((now.pos[l.toe] - last.pos[l.toe]).with_y(0.0).length() / dt);
                }
                let low = now.pos[l.toe].y - ground(now.pos[l.toe]);
                assert!(!down[k] || low > -0.01, "{speed}: foot {low} under the floor at step {i}");
            }
            (last, was) = (now, down);
        }
        eprintln!("{speed} m/s: stood after {:.2} m, fastest joint {jolt:.1} m/s, planted foot {slide:.2} m/s", r.hips().z);
        assert!(r.stands(), "{speed} m/s still going at {:?}", r.velocity());
        assert!(jolt < 9.0 + speed * 2.2, "{speed}: a joint moves at {jolt} m/s");
        let feet = rig.legs.map(|l| last.pos[l.ankle]);
        assert!((0.1..0.45).contains(&feet[0].distance(feet[1])), "stands with feet {} apart", feet[0].distance(feet[1]));
    }
}
