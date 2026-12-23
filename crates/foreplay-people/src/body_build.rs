// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Whole-body muscle and flesh, apart from each other.
//!
//! The scans mostly know heavy against light: fat and muscle come mixed.
//! `data/body_build.fpbb` adds the missing directions: how an adult's body
//! differs between little and much muscle, at little and much weight. They
//! are the CC0 shapes of the MakeHuman community (young adults, all origins
//! averaged), carried onto our mesh by `scripts/people/cook_body_build.py`.

use crate::basis::Basis;
use crate::body_shape::{limb_joints, scale_of};
use std::sync::OnceLock;

const SHAPES: usize = 8;

/// Offsets in metres on the mean body, `[sex][shape][vertex]`; shapes run
/// over muscle (min, average, max) and within it weight, without the middle.
struct Builds {
    skin: [Vec<Vec<[f32; 3]>>; 2],
    joints: [Vec<Vec<[f32; 3]>>; 2],
}

fn builds() -> &'static Builds {
    static B: OnceLock<Builds> = OnceLock::new();
    B.get_or_init(|| {
        let d: &[u8] = include_bytes!("../data/body_build.fpbb");
        let n = Basis::builtin().vertex_count();
        assert!(d.starts_with(b"FPBB"), "body_build.fpbb is ours");
        let size = 4 + n * 6;
        assert_eq!(d.len(), 16 + 2 * SHAPES * size);
        let skin = [0, 1].map(|sex| {
            (0..SHAPES)
                .map(|s| {
                    let at = &d[16 + (sex * SHAPES + s) * size..][..size];
                    let unit = f32::from_le_bytes([at[0], at[1], at[2], at[3]]);
                    let read = |c: &[u8]| f32::from(i16::from_le_bytes([c[0], c[1]])) * unit;
                    at[4..]
                        .chunks_exact(6)
                        .map(|c| [read(c), read(&c[2..]), read(&c[4..])])
                        .collect()
                })
                .collect::<Vec<Vec<[f32; 3]>>>()
        });
        let joints = [0, 1].map(|sex: usize| skin[sex].iter().map(|s| carry_joints(s)).collect());
        Builds { skin, joints }
    })
}

/// A joint goes where the ring of skin around it goes on average.
fn carry_joints(skin: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let b = Basis::builtin();
    let hands = &limb_joints().hand_joint;
    let ring = |j: usize| {
        let at = b.joint_rest[j];
        let (mut sum, mut w) = ([0.0_f32; 3], 1e-6_f32);
        for (p, d) in b.base.iter().zip(skin) {
            let r2: f32 = (0..3).map(|a| (p[a] - at[a]).powi(2)).sum();
            let k = (-r2 / (0.07 * 0.07)).exp();
            (0..3).for_each(|a| sum[a] += k * d[a]);
            w += k;
        }
        sum.map(|s| s / w)
    };
    (0..b.joint_rest.len())
        .map(|j| {
            // Hands stay whole.
            if hands[j] > 0.0 { [0.0; 3] } else { ring(j) }
        })
        .collect()
}

/// Moves a body toward more or less muscle and flesh (-1..1 each, a little
/// beyond is fine). `sex` blends the women's and the men's shapes.
pub(crate) fn apply(
    skin: &mut [[f32; 3]],
    joints: &mut [[f32; 3]],
    sex: f32,
    muscle: f32,
    flesh: f32,
) {
    if muscle == 0.0 && flesh == 0.0 {
        return;
    }
    let k = scale_of(skin);
    let b = builds();
    // Tent weights over the 3 x 3 grid, straight on past its edge.
    let tent = |x: f32| [(-x).max(0.0), 1.0 - x.abs().min(1.0), x.max(0.0)];
    let (m, f) = (tent(muscle), tent(flesh));
    for (s, share) in [(0, 1.0 - sex.clamp(0.0, 1.0)), (1, sex.clamp(0.0, 1.0))] {
        for i in 0..SHAPES {
            let cell = i + usize::from(i >= 4);
            let w = share * m[cell / 3] * f[cell % 3] * k;
            if w == 0.0 {
                continue;
            }
            for (p, d) in skin
                .iter_mut()
                .zip(&b.skin[s][i])
                .chain(joints.iter_mut().zip(&b.joints[s][i]))
            {
                (0..3).for_each(|a| p[a] += w * d[a]);
            }
        }
    }
}
