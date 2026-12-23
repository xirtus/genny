// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Study a folder of BVH clips: what makes each one move the way it does.
//! Prints one row per clip: speed, cadence, stride, contact share, the
//! source's own foot skate, hip bob and sway, turn rate, arm swing.
//!
//! cargo run --release -p foreplay-motion --example clip_study -- DIR [scale=0.01] > study.tsv

use bevy_math::Vec3;
use foreplay_motion::database::{Database, Weights};
use foreplay_motion::skeleton::Globals;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).ok_or("DIR")?);
    let scale: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.01);
    let mut names: Vec<_> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("bvh"))).collect();
    names.sort();
    println!("clip\tsec\tspeed_m_s\tcadence_steps_s\tstride_m\tcontact_pct\tsource_skate_cm_s\thip_bob_cm\thip_sway_cm\tturn_deg_s\tarm_swing_deg");
    for p in names {
        let text = std::fs::read_to_string(&p)?;
        let (sk, clip) = match foreplay_motion::bvh::parse(&text, scale) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{}: {e}", p.display());
                continue;
            }
        };
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let db = Database::build(sk, &[(name.clone(), clip.clone())], Weights::default());
        let n = db.frames.len();
        let fps = db.fps;
        let secs = n as f32 / fps;
        let dist: f32 = db.frames.iter().map(|f| f.step_pos.length()).sum();
        let turn: f32 = db.frames.iter().map(|f| f.step_yaw.abs()).sum::<f32>().to_degrees();
        // Steps = contact onsets.
        let mut steps = 0;
        let mut contact_frames = 0;
        let mut skate = 0.0;
        let mut g = Globals::default();
        let mut prev: Option<[Vec3; 2]> = None;
        let (mut hy, mut hx) = (Vec::new(), Vec::new());
        let mut arm: Vec<f32> = Vec::new();
        let la = db.skeleton.find(&["LeftArm", "LeftUpperArm"]);
        for (i, f) in db.frames.iter().enumerate() {
            db.skeleton.fk(clip.root[i], &clip.rot[i], &mut g);
            let feet = [g.pos[db.rig.legs[0].ankle], g.pos[db.rig.legs[1].ankle]];
            for k in 0..2 {
                if f.contact[k] {
                    contact_frames += 1;
                    if i > 0 && !db.frames[i - 1].contact[k] {
                        steps += 1;
                    }
                    if let (Some(pv), true) = (prev, i > 0 && db.frames[i - 1].contact[k]) {
                        let d = feet[k] - pv[k];
                        skate += Vec3::new(d.x, 0.0, d.z).length();
                    }
                }
            }
            prev = Some(feet);
            hy.push(f.hips.y);
            hx.push(f.hips.x);
            if let (Some(a), Some(e)) = (la, db.skeleton.find(&["LeftForeArm", "LeftLowerArm"])) {
                let d = g.rot[0].inverse() * (g.pos[e] - g.pos[a]);
                arm.push(d.z.atan2(-d.y).to_degrees());
            }
        }
        let range = |v: &[f32]| {
            let mut s = v.to_vec();
            s.sort_by(f32::total_cmp);
            if s.is_empty() { 0.0 } else { s[s.len() * 95 / 100] - s[s.len() * 5 / 100] }
        };
        println!(
            "{name}\t{secs:.1}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{:.1}\t{:.1}\t{:.1}\t{:.0}\t{:.0}",
            dist / secs,
            steps as f32 / secs,
            if steps > 0 { dist / steps as f32 } else { 0.0 },
            contact_frames as f32 * 50.0 / n as f32,
            if contact_frames > 0 { skate * 100.0 / (contact_frames as f32 / fps) } else { 0.0 },
            range(&hy) * 100.0,
            range(&hx) * 100.0,
            turn / secs,
            range(&arm),
        );
    }
    Ok(())
}
