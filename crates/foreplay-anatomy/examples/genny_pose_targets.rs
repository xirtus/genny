// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Write the reference pose suite's joint numbers (every sampled frame of
//! docs/genny/visual-ground-truth-protocol.md) as one JSON file, so a
//! reference tool (Houdini/Otis, Blender) can pose its rig the same way.
//!
//! `cargo run -p foreplay-anatomy --example genny_pose_targets -- OUT.json`

use foreplay_anatomy::pose::{ProtocolPose, protocol_activation, protocol_pose};
use foreplay_anatomy::{AnatomyDna, TISSUE_GROUP_NAMES, generate_anatomy};

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "genny_pose_targets.json".into());
    let asset = generate_anatomy(&AnatomyDna::default()).expect("default anatomy");
    let mut frames: Vec<(String, ProtocolPose)> = vec![("tpose/frame00".into(), ProtocolPose::TPose)];
    for f in [0, 4, 8, 12, 16, 20, 24, 36] {
        frames.push((format!("bicep_curl/frame{f:02}"), ProtocolPose::BicepCurl { frame: f as f32 }));
    }
    for f in [0, 12, 24, 36] {
        frames.push((format!("squat/frame{f:02}"), ProtocolPose::Squat { frame: f as f32 }));
    }
    for p in (0..16).step_by(2) {
        frames.push((format!("run_cycle/phase{p:02}"), ProtocolPose::Run { phase: p as f32 }));
    }
    let mut s = String::from("{\n\"note\": \"Genny protocol poses. Axes: rest-world +X character left, +Y up, +Z front; degrees; each rotation pivots on the named Genny bone's rest head and applies parent-first. Activation is 0..1 per tissue group. Genny's default body is 1.75 m; scale root translation by your rig's height.\",\n");
    s.push_str(&format!("\"tissue_groups\": {:?},\n\"frames\": {{\n", TISSUE_GROUP_NAMES));
    for (i, (name, p)) in frames.iter().enumerate() {
        let a = protocol_activation(*p);
        s.push_str(&format!(
            "\"{name}\": {{\"pose\": {}, \"activation\": {:?}}}{}\n",
            protocol_pose(&asset, *p).to_json(),
            a,
            if i + 1 < frames.len() { "," } else { "" }
        ));
    }
    s.push_str("}\n}\n");
    std::fs::write(&out, s).expect("write");
    eprintln!("wrote {out} ({} frames)", frames.len());
}
