// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One character walks, turns left, turns around, jogs and stops, twice from
//! the same wishes: left the looping-clip baseline ("before"), right the
//! motion matcher ("after"). The body is a Genny person
//! (`foreplay-people`). Writes PPM frames + metrics.json.
//!
//! cargo run --release -p foreplay-motion --example walk_turn_stop -- BVH_DIR OUT_DIR [frames-every-n] [person-seed]
//!
//! BVH_DIR holds the motion clips (kept outside the repo, see
//! docs/LEARNED_ANIMATION.md); clips missing from it are skipped. `own` in its
//! place uses Foreplay's own motion (`foreplay_motion::own`).

#[path = "common/stage.rs"]
mod stage;

use bevy_math::Vec3;
use foreplay_anatomy::pose::PoseSpec;
use foreplay_motion::body::{BodyBone, BodyDriver, BodyPose, GENNY};
use foreplay_motion::control::Wish;
use foreplay_motion::database::{Database, Weights};
use foreplay_motion::grow::Gait;
use foreplay_motion::metrics::Recorder;
use foreplay_motion::own::{self, Style};
use foreplay_motion::runtime::{LoopBaseline, Matcher, Output};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton, yaw_of};
use foreplay_people::{Hair, Legs, Outfit, Person, PersonRecipe, Sleeves};
use stage::{Actor, Footprint, View, render};
use std::io::Write;
use std::sync::Arc;

const CLIPS: &[&str] = &[
    "idle_neutral",
    "idle_relaxed_weight_shift",
    "walk_forward",
    "walk_confident",
    "run_jog",
    "run_sprint",
    "start_sprint",
    "stop_from_run",
    "turn_left_90",
    "turn_right_90",
    "turn_180",
    "direction_change_sharp",
    "walk_strafe_left",
    "walk_strafe_right",
];

/// The wish script: (until second, velocity, label).
fn wish_at(t: f32) -> (Wish, &'static str) {
    let dir = |deg: f32| Vec3::new(deg.to_radians().sin(), 0.0, deg.to_radians().cos());
    let (v, label) = if t < 1.5 {
        (Vec3::ZERO, "stand")
    } else if t < 5.5 {
        (dir(0.0) * 1.4, "walk")
    } else if t < 8.5 {
        (dir(90.0) * 1.4, "turn left 90, walk")
    } else if t < 11.5 {
        (dir(-90.0) * 1.4, "turn around 180, walk")
    } else if t < 15.0 {
        (dir(180.0) * 4.0, "turn right 90, run")
    } else {
        (Vec3::ZERO, "stop, stand")
    };
    (Wish { velocity: v, facing: None }, label)
}

/// A Genny person that follows the motion skeleton.
struct Walker {
    driver: BodyDriver,
    pose: BodyPose,
    recorder: Recorder,
}

impl Walker {
    fn new(person: &Person, skel: &Skeleton) -> Option<Self> {
        let a = &person.anatomy;
        let v = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
        let bones = a
            .bones()
            .iter()
            .enumerate()
            .map(|(i, b)| BodyBone {
                name: a.bone_name(i).unwrap_or_default().to_string(),
                parent: ((b.parent as usize) < a.bones().len()).then_some(b.parent as usize),
                head: v(b.head),
                tail: v(b.tail),
            })
            .collect();
        Some(Self { driver: BodyDriver::new(skel, &GENNY, bones)?, pose: BodyPose::default(), recorder: Recorder::default() })
    }

    fn step(&mut self, o: &Output, floor: f32, dt: f32) {
        self.driver.drive(&o.globals, o.contact, floor, dt, &mut self.pose);
        // Measured on the person, not on the motion skeleton.
        let globals = Globals { pos: self.pose.pos.clone(), rot: self.pose.world.clone() };
        self.recorder.push(&Output { globals, ..o.clone() }, self.driver.legs());
    }

    fn skin(&self, person: &Person) -> Vec<[f32; 3]> {
        let mut spec = PoseSpec { root_translation: self.pose.root.to_array(), joints: vec![] };
        for (i, axis, deg) in self.pose.turns() {
            spec.rotate(&self.driver.bones[i].name, axis.to_array(), deg);
        }
        person.pose(&spec).expect("the driver only names the person's own bones")
    }
}

struct Track {
    marks: Vec<(Vec3, f32, f32)>,
    cam_target: Vec3,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).ok_or("BVH_DIR")?);
    let out = std::path::PathBuf::from(args.get(2).ok_or("OUT_DIR")?);
    let every: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(7);
    std::fs::create_dir_all(&out)?;
    let mut skel: Option<Skeleton> = None;
    let mut clips: Vec<(String, Clip)> = Vec::new();
    for name in CLIPS {
        let p = dir.join(format!("{name}.bvh"));
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let (sk, clip) = foreplay_motion::bvh::parse(&text, 0.01)?;
        skel.get_or_insert(sk);
        clips.push((name.to_string(), clip));
    }
    if args[1] == "own" {
        // Foreplay's own footsteps, no motion files at all.
        let style = Style::default();
        skel = Some(own::skeleton());
        clips = vec![
            ("idle_neutral".into(), own::stand(&style)),
            ("walk_forward".into(), own::walk(&style)),
            ("run_sprint".into(), own::run(&style, 3.7)),
        ];
    }
    let skel = skel.ok_or("no clips found")?;
    if std::env::var_os("FP_NO_GROW").is_none() {
        let find = |n: &str| clips.iter().find(|c| c.0 == n).map(|c| &c.1);
        let mut grown = Vec::new();
        for (gait, name) in [("walk_forward", "walk"), ("run_sprint", "run_grown")] {
            let (Some(c), Some(stand)) = (find(gait), find("idle_neutral")) else { continue };
            match Gait::new(&skel, c, stand) {
                Some(g) => {
                    let set = g.grow_set(name);
                    eprintln!("{gait}: {:.2} m/s, {} clips grown", g.speed(), set.len());
                    grown.extend(set);
                }
                None => eprintln!("{gait}: no steady steps found"),
            }
        }
        clips.extend(grown);
    }
    if std::env::var_os("FP_NO_MIRROR").is_none() {
        let m: Vec<(String, Clip)> = clips.iter().map(|(n, c)| (format!("{n}_mirror"), foreplay_motion::skeleton::mirror_clip(&skel, c))).collect();
        clips.extend(m);
    }
    let mut person = Person::new(&PersonRecipe::woman(seed, 1.72, 62.0))?;
    // Stride and hip height of the clips, for this person's legs.
    let k = Walker::new(&person, &skel).ok_or("the clips miss a leg joint")?.driver.leg_ratio;
    let skel = skel.scaled(k);
    clips.iter_mut().for_each(|c| c.1 = c.1.scaled(k));
    eprintln!("person: {:.2} m, motion scaled by {k:.3}", person.height_m);
    let teal = [0.0, 0.62, 0.55];
    person.set_outfit(Outfit { top: [1.0, 0.05, 0.32], bottom: [0.035, 0.03, 0.10], shoes: teal, hair_color: [0.02, 0.012, 0.05], sleeves: Sleeves::Short, legs: Legs::Long, hair: Hair::Short, barefoot: false, plain: false });
    let colors = person.vertex_colors();
    let mut walkers = [(); 2].map(|_| Walker::new(&person, &skel).expect("checked above"));
    let mut db = Database::build(skel, &clips, Weights::default());
    db.prefer_steady(own::is_special);
    let db = Arc::new(db);
    eprintln!(
        "database: {} clips, {} frames, {} joints",
        clips.len(),
        db.frames.len(),
        db.skeleton.len()
    );
    let ground = {
        let mut v: Vec<f32> = Vec::new();
        let mut g = foreplay_motion::skeleton::Globals::default();
        let c = &clips[0].1;
        for f in 0..c.len() {
            db.skeleton.fk(c.root[f], &c.rot[f], &mut g);
            for l in db.rig.legs {
                v.push(g.pos[l.toe].y.min(g.pos[l.ankle].y - 0.04));
            }
        }
        v.sort_by(f32::total_cmp);
        v[v.len() / 10] - 0.02
    };
    let fps = db.fps;
    // Only draw this many seconds, e.g. FP_SHOW=1.4,3.0
    let shown = std::env::var("FP_SHOW").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some(a.parse().ok()?..b.parse().ok()?))).unwrap_or(0.0..f32::MAX);
    let total = (19.0 * fps) as usize;
    let mut before = LoopBaseline::new(
        &db,
        "idle_neutral",
        "walk_forward",
        "run_sprint",
        Vec3::ZERO,
        0.0,
    );
    let mut after = Matcher::new(db.clone(), "idle_neutral", Vec3::ZERO, 0.0);
    let (mut ob, mut oa) = (Output::default(), Output::default());
    let mut tracks = [Track { marks: vec![], cam_target: Vec3::new(0.0, 1.0, 0.0) }, Track { marks: vec![], cam_target: Vec3::new(0.0, 1.0, 0.0) }];
    let (w, h) = (960usize, 720usize);
    let mut panel = vec![0u8; w * h * 3];
    let mut frame = vec![0u8; w * 2 * h * 3];
    let mut captions = std::fs::File::create(out.join("captions.tsv"))?;
    let mut drawn = 0;
    let mut search_us = Vec::new();
    for i in 0..total {
        let t = i as f32 / fps;
        let (wish, label) = wish_at(t);
        before.step(&wish, &mut ob);
        // Gait gate: running clips only while running is asked for or still
        // happening, so a walk is a walk.
        let running = wish.velocity.length().max(after.sim.vel.length()) > 2.2;
        after.allowed = db.names.iter().map(|n| running || !["run_", "start_sprint", "stop_from_run", "direction_change"].iter().any(|r| n.starts_with(r))).collect();
        after.step(&wish, &mut oa);
        search_us.push(after.last_search_us);
        walkers[0].step(&ob, ground, 1.0 / fps);
        walkers[1].step(&oa, ground, 1.0 / fps);
        let feet = |o: &Output| {
            db.rig.legs.iter().enumerate().map(|(k, l)| {
                let p = o.globals.pos[l.ankle];
                format!("{:.3},{:.3},{:.3},{}", p.x, p.y, p.z, o.contact[k] as u8)
            }).collect::<Vec<_>>().join("\t")
        };
        writeln!(captions, "{i}\t{t:.2}\t{label}\t{}\t{}\t{}\t{}\t{}\t{}", ob.clip, ob.frame, oa.clip, oa.frame, feet(&ob), feet(&oa))?;
        for (k, o) in [&ob, &oa].into_iter().enumerate() {
            let tr = &mut tracks[k];
            for (f, l) in db.rig.legs.iter().enumerate() {
                if o.contact[f] {
                    let p = o.globals.pos[l.ankle];
                    let p = Vec3::new(p.x, 0.0, p.z);
                    // One print per place, not one per frame.
                    if tr.marks.iter().rev().take(4).all(|m| (m.0 - p).length() > 0.012) {
                        tr.marks.push((p, yaw_of(o.globals.rot[l.ankle]), t));
                    }
                }
            }
            let goal = Vec3::new(o.pos.x, 0.9, o.pos.z);
            tr.cam_target = tr.cam_target.lerp(goal, 0.16);
        }
        if i % every != 0 || !shown.contains(&t) {
            continue;
        }
        for (k, tr) in tracks.iter().enumerate() {
            let view = View { eye: tr.cam_target + Vec3::new(2.45, 0.6, 2.3), target: tr.cam_target, fov_y: 0.62 };
            let prints: Vec<Footprint> = tr
                .marks
                .iter()
                .filter(|m| t - m.2 < 8.0)
                .map(|m| Footprint { p: m.0, yaw: m.1, color: if k == 0 { Vec3::new(0.75, 0.10, 0.12) } else { Vec3::new(0.05, 0.30, 0.75) }, alpha: 0.55 * (1.0 - (t - m.2) / 8.0) })
                .collect();
            let skin = walkers[k].skin(&person);
            render(&mut panel, w, h, &view, &Actor { positions: &skin, triangles: person.triangles(), colors: &colors }, &prints);
            for y in 0..h {
                let dst = (y * w * 2 + k * w) * 3;
                frame[dst..dst + w * 3].copy_from_slice(&panel[y * w * 3..(y + 1) * w * 3]);
            }
        }
        let mut f = std::fs::File::create(out.join(format!("f{drawn:05}.ppm")))?;
        drawn += 1;
        write!(f, "P6\n{} {}\n255\n", w * 2, h)?;
        f.write_all(&frame)?;
    }
    let [b, a] = [0, 1].map(|k| walkers[k].recorder.report(fps));
    search_us.sort_by(f64::total_cmp);
    let json = format!(
        "{{\n  \"database_frames\": {},\n  \"clips\": {},\n  \"search_p50_us\": {:.1},\n  \"transitions\": {},\n  \"before\": {:?},\n  \"after\": {:?}\n}}\n",
        db.frames.len(),
        clips.len(),
        search_us[search_us.len() / 2],
        after.transitions,
        b,
        a
    );
    std::fs::write(out.join("metrics.json"), &json)?;
    println!("{json}");
    Ok(())
}
