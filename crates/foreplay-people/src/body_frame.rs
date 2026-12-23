// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The frame under a thin body.
//!
//! The scans' mass component shrinks a light person evenly, ribs and joints
//! too, which reads as a deflated body. Real people lose fat and muscle and
//! keep their bones: a thin man still has a deep ribcage, square elbows and
//! big knees. This puts the bones back, and lets a man's front run in one
//! line from the breastbone to the hips instead of caving in under the chest.

use crate::basis::Basis;
use crate::body_layers::{BodyLayers, Bone};
use crate::body_shape::{BodyArea, BodyTape, b_normal, ease, limb_joints, mound, plateau};

/// How much of the frame a body of this rib girth has lost: 0 none, 1 all of
/// what a starved scan loses. `height` in metres.
fn lost(ribs_cm: f32, height: f32, sex: f32) -> f32 {
    let share = 0.01 * ribs_cm / height;
    // GUESS: rib girth over height where bones start to go, and how far.
    let (from, span) = (0.390 + 0.085 * sex, 0.05 + 0.035 * sex);
    ((from - share) / span).clamp(0.0, 1.2)
}

/// Gives a thin body its bones back.
pub(crate) fn keep_frame(skin: &mut [[f32; 3]], joints: &mut [[f32; 3]], height: f32, sex: f32) {
    let sex = sex.clamp(0.0, 1.0);
    let tape = BodyTape::measure(skin, joints);
    let u = lost(tape.cm(BodyArea::Ribcage), height, sex);
    let mut bones = BodyLayers::NONE;
    if u > 0.0 {
        bones.set_bone(Bone::RibcageDepth, (1.6 + 2.6 * sex) * u);
        bones.set_bone(Bone::RibcageWidth, (0.5 + 1.3 * sex) * u);
    }
    if u > 0.0 || sex > 0.0 {
        bones.set_bone(Bone::Elbows, (1.0 + sex) * u + 1.2 * sex);
        bones.set_bone(Bone::Knees, (1.2 + 0.8 * sex) * u + 0.6 * sex);
    }
    // The scans' wrists are 0.8 to 1.5 cm thinner around than those of the
    // adults in the ANSUR II survey, women's ankles 1.2 cm.
    bones.set_bone(Bone::Wrists, 1.0 + 0.6 * sex);
    bones.set_bone(Bone::Ankles, 0.6 * (1.0 - sex));
    bones.apply(skin, joints);
    // Far past the scans, very heavy backs fold into a hard shelf over the
    // hips, and very thin chests pull into a pit at the armpit.
    let heavy = ease(0.62, 0.80, 0.01 * tape.cm(BodyArea::Ribcage) / height);
    let thin = u.min(1.0);
    if heavy > 0.0 || thin > 0.0 {
        let limbs = limb_joints();
        soften(skin, |i, [x, y, _]| {
            let trunk = 1.0 - ease(0.1, 0.5, limbs.arm[i]);
            let shelf = plateau(0.93, 1.02, 1.17, 1.27, y) * ease(0.35, -0.1, b_normal(i)[2]);
            let pit = mound(((x.abs() - 0.145) / 0.06).powi(2) + ((y - 1.25) / 0.08).powi(2))
                * ease(-0.2, 0.2, b_normal(i)[2]);
            (heavy * shelf * trunk).max(thin * pit * (1.0 - ease(0.4, 0.8, limbs.arm[i])))
        });
    }
}

/// The neck runs into the back in one long curve; the scans, and thin and
/// muscular bodies most, have a hard corner there. Run it last.
pub(crate) fn soft_nape(skin: &mut [[f32; 3]]) {
    soften(skin, |i, [x, y, _]| {
        mound((x / 0.11).powi(2) + ((y - 1.45) / 0.085).powi(2)) * ease(0.1, -0.4, b_normal(i)[2])
    });
}

/// Relaxes the skin toward its neighbours where `weight` (0..1) says so.
fn soften(skin: &mut [[f32; 3]], weight: impl Fn(usize, [f32; 3]) -> f32) {
    let b = Basis::builtin();
    let w: Vec<f32> = b
        .base
        .iter()
        .enumerate()
        .map(|(i, &c)| weight(i, c))
        .collect();
    let near: Vec<&[u32; 3]> = b
        .triangles
        .iter()
        .filter(|t| t.iter().any(|&i| w[i as usize] > 0.0))
        .collect();
    let mut sum = vec![([0.0_f32; 3], 0.0_f32); skin.len()];
    for _ in 0..30 {
        for t in &near {
            for k in 0..3 {
                let (i, a, c) = (
                    t[k] as usize,
                    t[(k + 1) % 3] as usize,
                    t[(k + 2) % 3] as usize,
                );
                for q in 0..3 {
                    sum[i].0[q] += skin[a][q] + skin[c][q];
                }
                sum[i].1 += 2.0;
            }
        }
        for ((p, s), w) in skin.iter_mut().zip(&mut sum).zip(&w) {
            if *w > 0.0 && s.1 > 0.0 {
                for q in 0..3 {
                    p[q] += 0.6 * w * (s.0[q] / s.1 - p[q]);
                }
            }
            *s = ([0.0; 3], 0.0);
        }
    }
}

const LOW: f32 = 0.90;
const STEP: f32 = 0.01;
const ROWS: usize = 46;

/// Fills the hollows along the front of the trunk, most of the way to a
/// string pulled tight from the chest to the hips.
pub(crate) fn straight_front(skin: &mut [[f32; 3]], sex: f32) {
    let amount = sex.clamp(0.0, 1.0);
    if amount == 0.0 {
        return;
    }
    let b = Basis::builtin();
    let limbs = limb_joints();
    // One line down the middle, one down each half of the chest.
    let gaps = [(0.0, 0.025), (0.075, 0.03)].map(|(cx, r): (f32, f32)| {
        let mut sum = [(0.0_f32, 0.0_f32); ROWS];
        for (i, c) in b.base.iter().enumerate() {
            if (c[0].abs() - cx).abs() > r || limbs.arm[i] > 0.2 || b_normal(i)[2] < 0.3 {
                continue;
            }
            let at = (c[1] - LOW) / STEP;
            for (row, s) in sum.iter_mut().enumerate() {
                let w = (1.0 - 0.5 * (at - row as f32).abs()).max(0.0);
                s.0 += w * skin[i][2];
                s.1 += w;
            }
        }
        let line = sum.map(|(z, w)| z / w.max(1e-6));
        // The tight string: the highest chord over each row.
        std::array::from_fn::<f32, ROWS, _>(|k| {
            let mut top = line[k];
            for lo in 0..k {
                for hi in k + 1..ROWS {
                    let t = (k - lo) as f32 / (hi - lo) as f32;
                    top = top.max(line[lo] + t * (line[hi] - line[lo]));
                }
            }
            top - line[k]
        })
    });
    for (i, c) in b.base.iter().enumerate() {
        let at = (c[1] - LOW) / STEP;
        if at <= 0.0 || at >= (ROWS - 1) as f32 {
            continue;
        }
        let ax = c[0].abs();
        let front = ease(-0.1, 0.45, b_normal(i)[2]) * (1.0 - ease(0.12, 0.20, ax));
        let w = amount * front * (1.0 - ease(0.0, 0.4, limbs.arm[i]));
        if w <= 0.0 {
            continue;
        }
        let row = at as usize;
        let read = |g: &[f32; ROWS]| g[row] + at.fract() * (g[row + 1] - g[row]);
        let side = ease(0.02, 0.07, ax);
        // The fold under the chest muscle stays, only shallower.
        skin[i][2] += w * (0.9 * read(&gaps[0]) * (1.0 - side) + 0.8 * read(&gaps[1]) * side);
    }
}
