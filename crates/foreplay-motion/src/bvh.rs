// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! BVH reader (hierarchy + motion). End sites are dropped; channel order is
//! honoured per joint.

use crate::skeleton::{Clip, Skeleton};
use bevy_math::{Quat, Vec3};

#[derive(Debug)]
pub struct BvhError(pub String);

impl std::fmt::Display for BvhError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bvh: {}", self.0)
    }
}

impl std::error::Error for BvhError {}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ch {
    Px,
    Py,
    Pz,
    Rx,
    Ry,
    Rz,
}

/// Parse BVH text. `scale` converts file units to metres (0.01 for cm).
pub fn parse(text: &str, scale: f32) -> Result<(Skeleton, Clip), BvhError> {
    let mut tok = text.split_whitespace().peekable();
    let mut names = Vec::new();
    let mut parents: Vec<Option<usize>> = Vec::new();
    let mut offsets = Vec::new();
    let mut chans: Vec<Vec<Ch>> = Vec::new();
    let mut stack: Vec<Option<usize>> = Vec::new();
    let mut in_end = false;
    let mut pending: Option<usize> = None;
    let err = |s: &str| BvhError(s.to_string());
    let num = |t: Option<&str>| -> Result<f32, BvhError> { t.ok_or_else(|| err("eof"))?.parse::<f32>().map_err(|_| err("number")) };
    loop {
        let Some(t) = tok.next() else { return Err(err("no MOTION")) };
        match t {
            "HIERARCHY" => {}
            "ROOT" | "JOINT" => {
                let name = tok.next().ok_or_else(|| err("joint name"))?.to_string();
                let parent = stack.last().copied().flatten();
                names.push(name);
                parents.push(parent);
                offsets.push(Vec3::ZERO);
                chans.push(Vec::new());
                pending = Some(names.len() - 1);
            }
            "End" => {
                tok.next();
                in_end = true;
                pending = None;
            }
            "{" => stack.push(if in_end { None } else { pending }),
            "}" => {
                if stack.pop().flatten().is_none() {
                    in_end = false;
                }
            }
            "OFFSET" => {
                let v = Vec3::new(num(tok.next())?, num(tok.next())?, num(tok.next())?) * scale;
                if !in_end && let Some(j) = stack.last().copied().flatten() {
                    offsets[j] = v;
                }
            }
            "CHANNELS" => {
                let n = num(tok.next())? as usize;
                let j = stack.last().copied().flatten().ok_or_else(|| err("channels outside joint"))?;
                for _ in 0..n {
                    let c = match tok.next().ok_or_else(|| err("channel"))? {
                        "Xposition" => Ch::Px,
                        "Yposition" => Ch::Py,
                        "Zposition" => Ch::Pz,
                        "Xrotation" => Ch::Rx,
                        "Yrotation" => Ch::Ry,
                        "Zrotation" => Ch::Rz,
                        other => return Err(BvhError(format!("channel {other}"))),
                    };
                    chans[j].push(c);
                }
            }
            "MOTION" => break,
            other => return Err(BvhError(format!("unexpected token {other}"))),
        }
    }
    if tok.next() != Some("Frames:") {
        return Err(err("Frames:"));
    }
    let frames = num(tok.next())? as usize;
    if (tok.next(), tok.next()) != (Some("Frame"), Some("Time:")) {
        return Err(err("Frame Time:"));
    }
    let dt = num(tok.next())?;
    let n = names.len();
    let mut rot = Vec::with_capacity(frames);
    let mut root = Vec::with_capacity(frames);
    for _ in 0..frames {
        let mut r = vec![Quat::IDENTITY; n];
        let mut rp = offsets[0];
        for j in 0..n {
            let mut q = Quat::IDENTITY;
            let mut p = offsets[j];
            let mut has_p = false;
            for c in &chans[j] {
                let v = num(tok.next())?;
                match c {
                    Ch::Px => {
                        p.x = v * scale;
                        has_p = true
                    }
                    Ch::Py => {
                        p.y = v * scale;
                        has_p = true
                    }
                    Ch::Pz => {
                        p.z = v * scale;
                        has_p = true
                    }
                    Ch::Rx => q *= Quat::from_rotation_x(v.to_radians()),
                    Ch::Ry => q *= Quat::from_rotation_y(v.to_radians()),
                    Ch::Rz => q *= Quat::from_rotation_z(v.to_radians()),
                }
            }
            r[j] = q.normalize();
            if j == 0 && has_p {
                rp = p;
            }
        }
        rot.push(r);
        root.push(rp);
    }
    Ok((Skeleton { names, parents, offsets }, Clip { fps: 1.0 / dt, root, rot }))
}
