// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Painted-on everyday clothes and hair so a crowd reads as dressed people
//! at street distance. Regions come from the skin weights (which bone a
//! vertex follows) and its height on the body; colours from the seed.
//! Real garments are Persona's cloth layer; this is the zero-cost default.

use crate::basis::Basis;
use crate::person::Rng;

/// What covers one skin vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    Skin,
    Hair,
    Top,
    Bottom,
    Shoes,
}

/// Sleeve length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sleeves {
    Short,
    Long,
}

/// Leg length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Legs {
    Shorts,
    Long,
}

/// Hair length (painted cap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hair {
    Shaved,
    Short,
    Long,
}

/// An everyday outfit. Colours are linear RGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outfit {
    pub top: [f32; 3],
    pub bottom: [f32; 3],
    pub shoes: [f32; 3],
    pub hair_color: [f32; 3],
    pub sleeves: Sleeves,
    pub legs: Legs,
    pub hair: Hair,
}

fn srgb(c: u32) -> [f32; 3] {
    let f = |v: u32| ((v & 255) as f32 / 255.0).powf(2.2);
    [f(c >> 16), f(c >> 8), f(c)]
}

impl Outfit {
    /// A random everyday outfit (more long hair for female builds).
    pub fn random(seed: u64, sex: f32) -> Self {
        let mut r = Rng::new(seed ^ 0x00C1_07E5);
        let tops = [
            0xf2f0ea, 0x2b3a55, 0x8a1c2b, 0x3f6b4a, 0xd9b44a, 0x6b7f99, 0x1d1d1f, 0xc96f53,
            0x5d4a7a, 0x9fc4d8,
        ];
        let bottoms = [0x2c3e5c, 0x1f1f22, 0x6e6250, 0xb9ad94, 0x3b4a3a, 0x4a5a78];
        let shoes = [0xf4f4f0, 0x202020, 0x5a3a24, 0x8c8c8c];
        let hair = [
            0x1a1410, 0x2e2018, 0x4a3020, 0x7a5532, 0xb08850, 0xd8c49a, 0x8c8c88,
        ];
        let pick =
            |r: &mut Rng, xs: &[u32]| xs[(r.uniform() * xs.len() as f32) as usize % xs.len()];
        let female = sex < 0.5;
        let hl = r.uniform();
        Outfit {
            top: srgb(pick(&mut r, &tops)),
            bottom: srgb(pick(&mut r, &bottoms)),
            shoes: srgb(pick(&mut r, &shoes)),
            hair_color: srgb(pick(&mut r, &hair)),
            sleeves: if r.uniform() < 0.6 {
                Sleeves::Short
            } else {
                Sleeves::Long
            },
            legs: if r.uniform() < 0.35 {
                Legs::Shorts
            } else {
                Legs::Long
            },
            hair: match (female, hl) {
                (true, h) if h < 0.75 => Hair::Long,
                (true, _) => Hair::Short,
                (false, h) if h < 0.15 => Hair::Shaved,
                (false, h) if h < 0.92 => Hair::Short,
                _ => Hair::Long,
            },
        }
    }

    /// Region of every vertex of `rest` (positions in the basis vertex order,
    /// rest pose, +Y up, facing +Z).
    pub fn regions(&self, rest: &[[f32; 3]]) -> Vec<Region> {
        let b = Basis::builtin();
        let dominant = |v: usize| {
            let w = &b.skin_weights[v];
            let k = (0..8).max_by(|&a, &c| w[a].total_cmp(&w[c])).unwrap_or(0);
            b.joints[b.skin_joints[v][k] as usize].name.as_str()
        };
        let top_y = rest.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        // Head centre: mean of head-bone vertices.
        let head: Vec<usize> = (0..rest.len())
            .filter(|&v| dominant(v).starts_with("c_head"))
            .collect();
        let hc = if head.is_empty() {
            [0.0, top_y - 0.1, 0.0]
        } else {
            let s = head.iter().fold([0.0f32; 3], |a, &v| {
                [a[0] + rest[v][0], a[1] + rest[v][1], a[2] + rest[v][2]]
            });
            let n = head.len() as f32;
            [s[0] / n, s[1] / n, s[2] / n]
        };
        let head_h = top_y - hc[1];
        (0..rest.len())
            .map(|v| {
                let name = dominant(v);
                let p = rest[v];
                let has = |s: &str| name.contains(s);
                if has("c_head") || has("eye") || has("c_jaw") {
                    let up = (p[1] - hc[1]) / head_h.max(1e-3); // 0 centre .. 1 crown
                    let back = (hc[2] - p[2]) / head_h.max(1e-3); // >0 behind centre
                    let side = (p[0] - hc[0]).abs() / head_h.max(1e-3);
                    let hair = match self.hair {
                        Hair::Shaved => up > 0.55 && back > -0.2,
                        Hair::Short => {
                            up > 0.35 + 0.2 * (-back).clamp(0.0, 1.0)
                                || (back > 0.25 && up > -0.2)
                                || (side > 0.62 && up > 0.15)
                        }
                        Hair::Long => {
                            up > 0.3 + 0.2 * (-back).clamp(0.0, 1.0)
                                || back > 0.1
                                || (side > 0.6 && up > -0.3)
                        }
                    };
                    return if hair { Region::Hair } else { Region::Skin };
                }
                if has("c_neck") {
                    let long_back = self.hair == Hair::Long && p[2] < hc[2] - 0.02;
                    return if long_back {
                        Region::Hair
                    } else {
                        Region::Skin
                    };
                }
                if has("foot")
                    || has("ball")
                    || has("talocrural")
                    || has("subtalar")
                    || has("transversetarsal")
                {
                    return Region::Shoes;
                }
                if has("lowleg") {
                    return match self.legs {
                        Legs::Long => Region::Bottom,
                        Legs::Shorts => Region::Skin,
                    };
                }
                if has("upleg") || name == "root" || name == "body_world" || has("c_spine0") {
                    return Region::Bottom;
                }
                if has("lowarm") || has("wrist_twist") {
                    return match self.sleeves {
                        Sleeves::Long => Region::Top,
                        Sleeves::Short => Region::Skin,
                    };
                }
                if has("wrist")
                    || has("thumb")
                    || has("index")
                    || has("middle")
                    || has("ring")
                    || has("pinky")
                {
                    return Region::Skin;
                }
                Region::Top
            })
            .collect()
    }
}
