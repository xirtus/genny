// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sculpted form on the scanned bodies.
//!
//! The scan basis is an average of people in sportswear: it knows how bodies
//! vary, but its breasts are one bound mass and its muscles, collarbones and
//! shoulder blades are blurred. `data/body_form.fpbf` holds what a sculptor's
//! woman and man have on top of our average ones (Human Base Meshes by
//! Blender Studio, CC0, laid onto our mesh by
//! `scripts/people/cook_body_form.py`), and the woman's breasts by
//! themselves, measured from the chest wall under them.

use crate::basis::Basis;
use crate::body_shape::{b_normal, mound};
use crate::breast::CENTER;
use std::sync::OnceLock;

type Offsets = Vec<[f32; 3]>;

/// Offsets in metres on a body of the mean height.
struct Form {
    skin: Offsets,
    joints: Offsets,
    /// From the chest wall to the skin of the breasts.
    breasts: Offsets,
}

/// The woman's, then the man's.
fn forms() -> &'static [Form; 2] {
    static F: OnceLock<[Form; 2]> = OnceLock::new();
    F.get_or_init(|| {
        let d: &[u8] = include_bytes!("../data/body_form.fpbf");
        let b = Basis::builtin();
        let (n, j) = (b.vertex_count(), b.joint_rest.len());
        assert!(d.starts_with(b"FPBF"), "body_form.fpbf is ours");
        assert_eq!(d.len(), 16 + 2 * (3 * 4 + (2 * n + j) * 6));
        let mut at = 16;
        let mut read = |count: usize| -> Offsets {
            let unit = f32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]);
            let bytes = &d[at + 4..][..count * 6];
            at += 4 + count * 6;
            let one = |c: &[u8]| f32::from(i16::from_le_bytes([c[0], c[1]])) * unit;
            bytes
                .chunks_exact(6)
                .map(|c| [one(c), one(&c[2..]), one(&c[4..])])
                .collect()
        };
        [0, 1].map(|_| Form {
            skin: read(n),
            joints: read(j),
            breasts: read(n),
        })
    })
}

fn add(to: &mut [[f32; 3]], offsets: &Offsets, w: f32) {
    if w != 0.0 {
        for (p, d) in to.iter_mut().zip(offsets) {
            (0..3).for_each(|a| p[a] += w * d[a]);
        }
    }
}

/// Puts the sculpted form on a scanned body. `scale` is its height over the
/// mean height, `sex` blends the woman's form into the man's.
pub(crate) fn apply(
    skin: &mut [[f32; 3]],
    joints: &mut [[f32; 3]],
    sex: f32,
    amount: f32,
    scale: f32,
) {
    let sex = sex.clamp(0.0, 1.0);
    for (form, share) in forms().iter().zip([1.0 - sex, sex]) {
        let w = share * amount * scale;
        add(skin, &form.skin, w);
        add(joints, &form.joints, w);
    }
}

/// How far the sculpted breasts stand off the chest wall, metres.
fn depth() -> f32 {
    static D: OnceLock<f32> = OnceLock::new();
    *D.get_or_init(|| forms()[0].breasts.iter().fold(0.0, |m, d| m.max(d[2])))
}

/// How thick the sculpted breasts are over the chest wall at each vertex,
/// metres at the mean height. `own` as in [`resize_breasts`], `slider` is the
/// bust slider.
pub(crate) fn breast_depth(own: f32, slider: f32) -> Vec<f32> {
    let bigger = 0.01 * crate::BodyArea::Bust.step_cm() * slider;
    let k = (own + (bigger / depth()).max(-0.95 * own)).max(0.0);
    forms()[0].breasts.iter().map(|d| k * d[0].hypot(d[1]).hypot(d[2])).collect()
}

/// Makes the breasts `bigger` and moves them `higher` (metres). `own` is how
/// much of a grown breast is there already (1 for a woman, 0 for a man).
pub(crate) fn resize_breasts(
    skin: &mut [[f32; 3]],
    own: f32,
    bigger: f32,
    higher: f32,
    scale: f32,
) {
    let more = (bigger / (depth() * scale)).max(-0.95 * own);
    add(skin, &forms()[0].breasts, more * scale);
    if higher != 0.0 {
        let b = Basis::builtin();
        for (i, (p, c)) in skin.iter_mut().zip(&b.base).enumerate() {
            let q = ((c[0].abs() - CENTER[0]) / 0.10).powi(2) + ((c[1] - CENTER[1]) / 0.11).powi(2);
            if q < 1.0 && b_normal(i)[2] > 0.0 && c[2] > 0.0 {
                p[1] += higher * mound(q);
            }
        }
    }
}
