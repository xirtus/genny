use super::*;

const DT: f32 = 1.0 / 120.0;

fn every() -> Vec<(Blow, Arms, Target, bool)> {
    let mut v = Vec::new();
    for arms in Arms::ALL {
        for (blow, h) in repertoire(arms) {
            for left in [true, false] {
                for height in [h[0], 0.5 * (h[0] + h[1]), h[1]] {
                    for step in [-0.05, 0.12, 0.35] {
                        v.push((blow, arms, Target::at(reach(blow, arms) + step, height), left));
                    }
                }
            }
        }
    }
    v
}

struct Seen {
    slide: f32,
    under: f32,
    pop: f32,
    speed: f32,
    at: (f32, String),
    /// Furthest wrist bend and forearm roll, degrees.
    wrist: f32,
    roll: f32,
    /// Second hand off the grip, metres.
    off: f32,
}

fn play(m: &Move) -> Seen {
    let (sk, rig) = body();
    let mut f = Frame::default();
    let mut s = Seen { slide: 0.0, under: 0.0, pop: 0.0, speed: 0.0, at: (0.0, String::new()), wrist: 0.0, roll: 0.0, off: 0.0 };
    let mut last: Option<(Frame, Vec<Vec3>)> = None;
    let steps = (m.end / DT) as usize;
    for i in 0..=steps {
        let t = i as f32 * DT;
        m.at(t, 0.0, &sk, &rig, &mut f);
        assert!(f.rot.iter().all(|q| q.is_finite()), "{:?} at {t}", m.blow);
        if m.arms.is_two_handed() {
            let at = |n: &str| f.globals.pos[sk.find(&[n]).unwrap()];
            s.off = s.off.max((at("RightHand").distance(at("LeftHand")) - m.arms.grip_spacing()).abs());
        }
        for side in ["Left", "Right"] {
            let [a, e, h] = ["Arm", "ForeArm", "Hand"].map(|j| sk.find(&[&format!("{side}{j}")]).unwrap());
            s.wrist = s.wrist.max((f.rot[h] * Vec3::X).angle_between(Vec3::X).to_degrees());
            let _ = (a, e);
            s.roll = s.roll.max(2.0 * f.rot[h].x.atan2(f.rot[h].w).to_degrees().abs());
        }
        for (k, l) in rig.legs.iter().enumerate() {
            s.under = s.under.max(0.0 - f.globals.pos[l.toe].y.min(f.globals.pos[l.ankle].y - 0.02));
            if let Some((p, _)) = &last
                && p.contact[k]
                && f.contact[k]
            {
                let d = f.globals.pos[l.toe] - p.globals.pos[l.toe];
                s.slide = s.slide.max(d.length() / DT);
            }
        }
        if let Some((p, v0)) = &last {
            let v: Vec<Vec3> = f.globals.pos.iter().zip(&p.globals.pos).map(|(a, b)| (*a - *b) / DT).collect();
            if !v0.is_empty() {
                for (j, (a, b)) in v.iter().zip(v0).enumerate() {
                    let a = (*a - *b).length() / DT;
                    if a > s.pop {
                        s.pop = a;
                        s.at = (t / m.hit, sk.names[j].clone());
                    }
                }
            }
            s.speed = s.speed.max((f.striker - p.striker).length() / DT);
            last = Some((f.clone(), v));
        } else {
            last = Some((f.clone(), vec![]));
        }
    }
    s
}

fn nearest(m: &Move, to: Target) -> f32 {
    let (sk, rig) = body();
    let mut f = Frame::default();
    let p = Vec3::new(to.left, to.height, to.ahead);
    let len = m.arms.blade_length().max(0.30).min(1.0);
    (0..=20)
        .map(|i| {
            m.at(m.hit * 0.8 + (m.through - m.hit * 0.8) * i as f32 / 20.0, 0.0, &sk, &rig, &mut f);
            let dist = |b: (Vec3, Quat)| {
                let d = b.1 * Vec3::Z;
                (b.0 + d * (p - b.0).dot(d).clamp(0.1, len)).distance(p)
            };
            match (f.blade, f.off_blade) {
                (Some(a), Some(b)) => dist(a).min(dist(b)),
                (Some(a), None) => dist(a),
                _ => f.striker.distance(p),
            }
        })
        .fold(f32::INFINITY, f32::min)
}

/// Runs `f` over all of `every()`, on a few threads.
fn over_all<T: Send>(f: impl Fn(usize, Blow, Arms, Target, bool) -> T + Sync) -> Vec<T> {
    let all = every();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((blow, arms, to, left)) = all.get(i).copied() else { break };
                let v = f(i, blow, arms, to, left);
                done.lock().unwrap().push((i, v));
            });
        }
    });
    let mut v = done.into_inner().unwrap();
    v.sort_by_key(|r| r.0);
    v.into_iter().map(|r| r.1).collect()
}

/// Every blow at every height and distance, all the way through: it lands,
/// feet stay planted, no joint is bent past what a person can do and no arm or
/// blade goes through the body.
#[test]
fn every_blow_lands_with_planted_feet_and_whole_joints() {
    let wrong: Vec<String> = over_all(|_, blow, arms, to, left| {
        let m = Move::new(blow, arms, to, left, None);
        let (s, h) = (play(&m), human(&m));
        let miss = nearest(&m, to);
        let mut wrong = vec![];
        let mut check = |ok: bool, what: String| {
            if !ok {
                wrong.push(format!("{blow:?} {arms:?} {to:?} left {left}: {what}"));
            }
        };
        // Backhand cuts at someone too close are the hardest.
        check(miss < 0.15, format!("misses by {miss}"));
        check(s.slide < 0.03, format!("a standing foot slides {} m/s", s.slide));
        check(s.under < 0.005, format!("a foot {} m under the floor", s.under));
        check(s.pop < 3000.0, format!("a joint jumps, {} m/s2 at {:?}", s.pop, s.at));
        check(s.off < 0.08, format!("second hand {} m off the grip", s.off));
        for ((over, at, side), joint) in h.over.iter().zip(["shoulder", "elbow", "wrist", "hip", "knee"]) {
            check(*over < 15.0, format!("{side} {joint} {over} degrees past its range at {at}"));
        }
        check(h.inside[0].0 < 0.045, format!("an arm {} m in the body at {}", h.inside[0].0, h.inside[0].1));
        check(h.inside[1].0 < 0.05, format!("the blade {} m in the body at {}", h.inside[1].0, h.inside[1].1));
        wrong
    })
    .concat();
    assert!(wrong.is_empty(), "{} of them, first {:#?}", wrong.len(), wrong.iter().step_by(wrong.len().div_ceil(40)).collect::<Vec<_>>());
}

/// Cuts that flow into each other: no jump where one takes over from the
/// other, and each lands as well as from the guard.
#[test]
fn a_cut_flows_into_the_next_one() {
    let (sk, rig) = body();
    let mut wrong = vec![];
    for arms in [Arms::Blade, Arms::Great, Arms::Dual, Arms::Staff, Arms::Spear, Arms::Dagger, Arms::Hatchet] {
        for left in [true, false] {
            for k in 0..12 {
                let angle = -180.0 + 30.0 * k as f32;
                let to = |b| Target::at(reach(b, arms) + 0.15, 1.25);
                let one = Blow::Cut { angle };
                let first = Move::new(one, arms, to(one), left, None);
                let back = [150.0, 180.0, 210.0].map(|d: f32| Blow::Cut { angle: (angle + d + 180.0).rem_euclid(360.0) - 180.0 });
                for next in back.into_iter().chain([Blow::Thrust, Blow::Spin { left: true }, Blow::Spin { left: false }, Blow::Leap]) {
                    let m = Move::after(&first, first.through, next, to(next), 0.0, None);
                    let (mut a, mut b) = (Frame::default(), Frame::default());
                    first.at(first.through, 0.0, &sk, &rig, &mut a);
                    m.at(0.0, 0.0, &sk, &rig, &mut b);
                    let place = first.place(first.through);
                    let (j, off) = a.globals.pos.iter().zip(&b.globals.pos).map(|(p, q)| (*p - place).distance(*q)).enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                    let turn = a.blade.unwrap().1.angle_between(b.blade.unwrap().1).to_degrees();
                    let off_turn = match (a.off_blade, b.off_blade) {
                        (Some(x), Some(y)) => x.1.angle_between(y.1).to_degrees(),
                        _ => 0.0,
                    };
                    let (s, h, miss) = (play(&m), human(&m), nearest(&m, to(next)));
                    let mut check = |ok: bool, what: String| {
                        if !ok {
                            wrong.push(format!("{one:?} then {next:?} {arms:?} left {left}: {what}"));
                        }
                    };
                    check(off < 0.05, format!("{} jumps {off} m", sk.names[j]));
                    check(turn < 12.0, format!("the blade jumps {turn} degrees"));
                    check(off_turn < 12.0, format!("the off-hand blade jumps {off_turn} degrees"));
                    check(miss < 0.15, format!("misses by {miss}"));
                    check(s.slide < 0.03, format!("a standing foot slides {} m/s", s.slide));
                    check(s.pop < 3600.0, format!("a joint jumps, {} m/s2 at {:?}", s.pop, s.at));
                    check(s.off < 0.08, format!("second hand {} m off the grip", s.off));
                    for ((over, at, side), joint) in h.over.iter().zip(["shoulder", "elbow", "wrist", "hip", "knee"]) {
                        check(*over < 15.0, format!("{side} {joint} {over} degrees past its range at {at}"));
                    }
                    check(h.inside[0].0 < 0.045, format!("an arm {} m in the body at {}", h.inside[0].0, h.inside[0].1));
                    check(h.inside[1].0 < 0.05, format!("the blade {} m in the body at {}", h.inside[1].0, h.inside[1].1));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} of them {:#?}", wrong.len(), wrong.iter().step_by(wrong.len().div_ceil(40)).collect::<Vec<_>>());
}

#[test]
fn blows_are_as_fast_as_in_good_fights() {
    // Knuckles, feet and blade, metres a second (measured: punches 9 to 15,
    // kicks up to 26, blades well over 15).
    for (blow, arms, h, least) in [
        (Blow::Straight { lead: true }, Arms::Fists, 1.55, 9.0),
        (Blow::Straight { lead: false }, Arms::Fists, 1.55, 9.0),
        (Blow::RoundKick, Arms::Fists, 1.4, 12.0),
        (Blow::Cut { angle: -45.0 }, Arms::Blade, 1.3, 15.0),
        (Blow::Cut { angle: -90.0 }, Arms::Great, 1.3, 15.0),
        (Blow::Cut { angle: -45.0 }, Arms::Dual, 1.3, 14.0),
        (Blow::Cut { angle: -45.0 }, Arms::Staff, 1.3, 14.0),
        (Blow::Cut { angle: -45.0 }, Arms::Spear, 1.3, 14.0),
        (Blow::Cut { angle: -45.0 }, Arms::Dagger, 1.3, 10.0),
        (Blow::Cut { angle: -90.0 }, Arms::Hatchet, 1.3, 12.0),
    ] {
        let m = Move::new(blow, arms, Target::at(reach(blow, arms) + 0.1, h), true, None);
        let v = play(&m).speed;
        assert!(v > least, "{blow:?} {arms:?}: {v} m/s");
    }
}

#[test]
fn power_comes_from_the_ground_up() {
    let (sk, rig) = body();
    let m = Move::new(Blow::Straight { lead: false }, Arms::Fists, Target::at(0.95, 1.55), true, None);
    let mut f = Frame::default();
    let fastest = |j: &str, hand: bool| {
        let j = sk.find(&[j]).unwrap();
        let mut f0 = Frame::default();
        let mut best = (0.0, 0.0);
        for i in 1..(m.hit * 240.0) as usize + 8 {
            let t = i as f32 / 240.0;
            m.at(t - 1.0 / 240.0, 0.0, &sk, &rig, &mut f0);
            let mut f1 = Frame::default();
            m.at(t, 0.0, &sk, &rig, &mut f1);
            let v = if hand { f1.globals.pos[j].distance(f0.globals.pos[j]) } else { f1.globals.rot[j].angle_between(f0.globals.rot[j]) };
            if v > best.1 {
                best = (t, v);
            }
        }
        best.0
    };
    let (hips, chest, hand) = (fastest("Hips", false), fastest("Chest", false), fastest("RightHand", true));
    assert!(hips < chest && chest < hand, "hips {hips}, chest {chest}, hand {hand}");
    m.at(0.0, 0.0, &sk, &rig, &mut f);
}

#[test]
fn moves_start_and_end_in_the_guard() {
    let (sk, rig) = body();
    let (mut a, mut b) = (Frame::default(), Frame::default());
    let all = every().into_iter().step_by(7).chain(Arms::ALL.into_iter().flat_map(|arms| {
        [Blow::Block, Blow::Slip { left: true }, Blow::Slip { left: false }, Blow::Duck, Blow::Dodge { left: 0.6, ahead: -0.6 }, Blow::Hurt { left: 0.4, ahead: -0.9, power: 1.0 }]
            .into_iter()
            .flat_map(move |blow| [true, false].map(|left| (blow, arms, Target::at(0.0, 1.5), left)))
    }));
    for (blow, arms, to, left) in all {
        let m = Move::new(blow, arms, to, left, None);
        for (t, left) in [(0.0, left), (m.end, m.ends_left)] {
            m.at(t, 0.0, &sk, &rig, &mut a);
            Move::guard(arms, left).at(0.0, 0.0, &sk, &rig, &mut b);
            for (j, (p, q)) in a.globals.pos.iter().zip(&b.globals.pos).enumerate() {
                let off = (*p - a.place).distance(*q);
                assert!(off < 0.03, "{blow:?} {arms:?} at {t}: {} is {off} m off the guard", sk.names[j]);
            }
        }
    }
}

#[test]
fn getting_hit_and_getting_away_keep_the_feet_honest() {
    for arms in Arms::ALL {
        for k in 0..8 {
            let (left, ahead) = (k as f32 / 8.0 * std::f32::consts::TAU).sin_cos();
            for left_leads in [true, false] {
                for blow in [Blow::Dodge { left: left * 0.9, ahead: ahead * 0.9 }, Blow::Hurt { left, ahead, power: 0.3 }, Blow::Hurt { left, ahead, power: 1.0 }] {
                    for height in [0.75, 1.1, 1.6] {
                        let m = Move::new(blow, arms, Target::at(0.0, height), left_leads, None);
                        let s = play(&m);
                        assert!(s.slide < 0.03 && s.under < 0.005 && s.pop < 2600.0, "{blow:?} {arms:?} h={height}: slide {} under {} pop {} {:?}", s.slide, s.under, s.pop, s.at);
                        if matches!(blow, Blow::Hurt { .. }) {
                            let h = human(&m);
                            for ((over, at, side), joint) in h.over.iter().zip(["shoulder", "elbow", "wrist", "hip", "knee"]) {
                                assert!(*over < 15.0, "{blow:?} {arms:?} h={height}: {side} {joint} {over} deg over at {at}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn strong_hurt_visibly_outweighs_light_hurt() {
    let (sk, rig) = body();
    let chest = sk.find(&["Chest"]).unwrap();
    let head = sk.find(&["Head"]).unwrap();
    for arms in Arms::ALL {
        for height in [0.75, 1.12, 1.60] {
            let light = Move::new(Blow::Hurt { left: 0.25, ahead: -0.97, power: 0.2 }, arms, Target::at(0.0, height), true, None);
            let heavy = Move::new(Blow::Hurt { left: 0.25, ahead: -0.97, power: 1.0 }, arms, Target::at(0.0, height), true, None);
            let measure = |m: &Move| {
                let mut f0 = Frame::default();
                let mut f = Frame::default();
                m.at(0.0, 0.0, &sk, &rig, &mut f0);
                let mut chest_d = 0.0f32;
                let mut head_d = 0.0f32;
                let mut step_d = 0.0f32;
                let mut drop_d = 0.0f32;
                for i in 1..=(m.end / DT) as usize {
                    let t = i as f32 * DT;
                    m.at(t, 0.0, &sk, &rig, &mut f);
                    chest_d = chest_d.max(f.globals.rot[chest].angle_between(f0.globals.rot[chest]));
                    head_d = head_d.max(f.globals.rot[head].angle_between(f0.globals.rot[head]));
                    step_d = step_d.max(f.place.length());
                    drop_d = drop_d.max(f0.root.y - f.root.y);
                }
                (chest_d, head_d, step_d, drop_d)
            };
            let (lc, lh, ls, ld) = measure(&light);
            let (hc, hh, hs, hd) = measure(&heavy);
            assert!(hc > lc + 0.20, "{arms:?} h={height}: heavy chest {hc:.2} vs light {lc:.2}");
            assert!(hh > lh + 0.15, "{arms:?} h={height}: heavy head {hh:.2} vs light {lh:.2}");
            assert!(hs > ls + 0.30, "{arms:?} h={height}: heavy step {hs:.2} vs light {ls:.2}");
            assert!(hd > ld + 0.04, "{arms:?} h={height}: heavy drop {hd:.2} vs light {ld:.2}");
        }
    }
}

#[test]
fn a_move_can_start_from_feet_anywhere() {
    let feet = [Stand { ball: Vec3::new(0.10, 0.025, 0.10), yaw: 5.0 }, Stand { ball: Vec3::new(-0.10, 0.025, 0.05), yaw: -5.0 }];
    let (sk, rig) = body();
    for (blow, arms, to, left) in every().into_iter().step_by(5) {
        let m = Move::new(blow, arms, to, left, Some(feet));
        let mut f = Frame::default();
        m.at(0.0, 0.0, &sk, &rig, &mut f);
        for (l, s) in rig.legs.iter().zip(feet) {
            let off = f.globals.pos[l.toe].distance(s.ball);
            assert!(off < 0.02, "{blow:?}: a foot starts {off} m away");
        }
        let s = play(&m);
        assert!(s.slide < 0.03 && nearest(&m, to) < 0.16, "{blow:?} {arms:?} {to:?}: slide {} miss {}", s.slide, nearest(&m, to));
    }
}


/// How far each joint is past what a person can do (degrees), and how deep an
/// arm or the blade is inside the fighter's own trunk or head (metres).
struct Human {
    over: [(f32, f32, &'static str); 8],
    inside: [(f32, f32); 2],
}

fn human(m: &Move) -> Human {
    use crate::joints::{limit, Joint};
    let (sk, _) = body();
    let mut f = Frame::default();
    let n = |s: &str| sk.find(&[s]).unwrap_or_else(|| panic!("{s}"));
    let mut h = Human { over: [(0.0, 0.0, ""); 8], inside: [(0.0, 0.0); 2] };
    let list: Vec<(usize, Joint, bool, &'static str)> = [
        ("LeftArm", Joint::Shoulder, true, "shoulder"), ("RightArm", Joint::Shoulder, false, "shoulder"),
        ("LeftForeArm", Joint::Elbow, true, "elbow"), ("RightForeArm", Joint::Elbow, false, "elbow"),
        ("LeftHand", Joint::Wrist, true, "wrist"), ("RightHand", Joint::Wrist, false, "wrist"),
    ].map(|(s, j, l, w)| (n(s), j, l, w)).into();
    let (_, rig) = body();
    let mut list = list;
    for (k, l) in rig.legs.iter().enumerate() {
        list.push((l.hip, Joint::Hip, k == L, "hip"));
        list.push((l.knee, Joint::Knee, k == L, "knee"));
    }
    let slot = |w: &str| ["shoulder", "elbow", "wrist", "hip", "knee"].iter().position(|x| *x == w).unwrap();
    for i in 0..=(m.end / DT) as usize {
        let t = i as f32 * DT;
        m.at(t, 0.0, &sk, &rig, &mut f);
        for (j, joint, left, what) in &list {
            let d = f.rot[*j].angle_between(limit(*joint, *left, f.rot[*j])).to_degrees();
            let e = &mut h.over[slot(what)];
            if d > e.0 {
                *e = (d, t / m.hit, if *left { "L" } else { "R" });
            }
        }
        let g = &f.globals;
        let (hips, neck, head, turn) = (g.pos[rig.hips], g.pos[n("Neck1")], g.pos[n("Head")], g.rot[n("Chest")]);
        let depth = |p: Vec3| {
            let up = neck - hips;
            let s = ((p - hips).dot(up) / up.length_squared()).clamp(0.0, 1.0);
            let d = turn.inverse() * (p - (hips + up * s));
            // Half as deep as wide, narrower at the waist and the neck.
            let wide = if s > 0.85 { 0.06 } else { 0.15 };
            let r = Vec3::new(d.x / wide, d.y / 0.06, d.z / wide.min(0.105)).length();
            let skull = 0.095 - p.distance(head + turn * Vec3::Y * 0.10);
            ((1.0 - r) * 0.1).max(skull)
        };
        for side in ["Left", "Right"] {
            let [e, w] = ["ForeArm", "Hand"].map(|j| g.pos[n(&format!("{side}{j}"))]);
            for k in 0..=6 {
                let d = depth(e.lerp(w, k as f32 / 6.0)) + 0.03;
                if d > h.inside[0].0 && d > 0.03 {
                    h.inside[0] = (d, t / m.hit);
                }
            }
        }
        if let Some((p, q)) = f.blade {
            let len = m.arms.blade_length();
            for k in 1..10 {
                let d = depth(p + q * Vec3::Z * (len * 0.1 * k as f32));
                if d > h.inside[1].0 {
                    h.inside[1] = (d, t / m.hit);
                }
            }
        }
        if let Some((p, q)) = f.off_blade {
            let len = m.arms.blade_length();
            for k in 1..10 {
                let d = depth(p + q * Vec3::Z * (len * 0.1 * k as f32));
                if d > h.inside[1].0 {
                    h.inside[1] = (d, t / m.hit);
                }
            }
        }
    }
    h
}

#[test]
#[ignore = "prints the table"]
fn human_table() {
    let all = over_all(|i, blow, arms, to, left| {
        let m = Move::new(blow, arms, to, left, None);
        let p = play(&m);
        let rest = [100.0 * nearest(&m, to), 100.0 * p.slide, p.pop, 100.0 * p.off, 100.0 * p.under, p.speed];
        (i, format!("{arms:?} {blow:?}"), human(&m), rest)
    });
    let mut rows: Vec<(String, Human, [f32; 6])> = Vec::new();
    for (_, name, h, rest) in all {
        if rows.last().is_none_or(|r| r.0 != name) {
            rows.push((name, h, rest));
        } else {
            let (_, r, w) = rows.last_mut().unwrap();
            for (a, b) in r.over.iter_mut().zip(h.over) {
                if b.0 > a.0 { *a = b; }
            }
            for (a, b) in r.inside.iter_mut().zip(h.inside) {
                if b.0 > a.0 { *a = b; }
            }
            for (a, b) in w.iter_mut().zip(rest) {
                *a = a.max(b);
            }
        }
    }
    println!("{:32} shoulder     elbow        wrist        hip          knee         arm in     blade in    miss slide   pop  off under speed", "");
    for (n, h, w) in rows {
        let o: String = h.over[..5].iter().map(|(d, t, s)| format!("{d:4.0} @{t:4.2}{s:1}  ")).collect();
        println!("{n:32} {o} {:.3}@{:.2} {:.3}@{:.2} {:4.0} {:4.0} {:6.0} {:4.0} {:4.1} {:4.0}", h.inside[0].0, h.inside[0].1, h.inside[1].0, h.inside[1].1, w[0], w[1], w[2], w[3], w[4], w[5]);
    }
}

#[test]
#[ignore = "prints how long planning takes"]
fn time() {
    let all: Vec<_> = every().into_iter().step_by(9).collect();
    for arms in Arms::ALL {
        let v: Vec<_> = all.iter().filter(|e| e.1 == arms).collect();
        let t = std::time::Instant::now();
        for (blow, arms, to, left) in &v {
            std::hint::black_box(Move::new(*blow, *arms, *to, *left, None));
        }
        println!("{arms:?} {:.1} ms a move", t.elapsed().as_secs_f32() * 1000.0 / v.len() as f32);
    }
}
