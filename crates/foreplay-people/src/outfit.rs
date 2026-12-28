// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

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
    /// No shoes: the feet show, with toes and nails.
    pub barefoot: bool,
    /// Nothing painted on: skin all over, for clothes with a mesh of their
    /// own. See [`Outfit::base_body`].
    pub plain: bool,
}

fn srgb(c: u32) -> [f32; 3] {
    let f = |v: u32| ((v & 255) as f32 / 255.0).powf(2.2);
    [f(c >> 16), f(c >> 8), f(c)]
}

impl Outfit {
    /// A random everyday outfit (more long hair for female builds).
    pub fn random(seed: u64, sex: f32) -> Self {
        let mut r = Rng::new(seed ^ 0x00C1_07E5);
        // Bright, neon-leaning colours; no browns.
        let tops = [
            0xff2d95, 0x00e5ff, 0xc6ff00, 0xff6b00, 0x7a2bff, 0xffe600, 0x00ff85, 0xff3b3b,
            0x2f6bff, 0xf7f7ff,
        ];
        let bottoms = [0x1a1aff, 0x111118, 0x5b1fd6, 0x00a6a6, 0xf4f4fa, 0xe6007e];
        let shoes = [0xf7f7ff, 0x111118, 0x39ff14, 0xff2d95];
        let hair = [
            0xff1fa2, 0x00d9ff, 0x9b30ff, 0x2bff5e, 0xffd000, 0x2a6cff, 0xff5a1f, 0x101018,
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
            barefoot: false,
            plain: false,
        }
    }

    /// The same hair on the bare base body: even skin from neck to toes and
    /// no painted clothes, for real clothes to go over. The body underneath
    /// is smooth like a doll's, without intimate detail.
    #[must_use]
    pub fn base_body(self) -> Self {
        Self {
            barefoot: true,
            plain: true,
            ..self
        }
    }

    /// Region of every vertex of `rest` (positions in the basis vertex order,
    /// rest pose, +Y up, facing +Z). When `self.plain` is true (see
    /// [`Outfit::base_body`]), every vertex is [`Region::Skin`] with no
    /// painted clothes or hair cap.
    pub fn regions(&self, rest: &[[f32; 3]]) -> Vec<Region> {
        if self.plain {
            return vec![Region::Skin; rest.len()];
        }
        self.partition_regions(rest, self.barefoot)
    }

    /// Full clothing, hair, and footwear partition ignoring `plain` and
    /// `barefoot`, so mesh garment cutters (such as
    /// [`crate::LooseGarment::outfit`]) still resolve shirt, trousers, and
    /// shoes on a [`Outfit::base_body`] person.
    pub fn garment_regions(&self, rest: &[[f32; 3]]) -> Vec<Region> {
        self.partition_regions(rest, false)
    }

    fn partition_regions(&self, rest: &[[f32; 3]], barefoot: bool) -> Vec<Region> {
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
                    return if barefoot {
                        Region::Skin
                    } else {
                        Region::Shoes
                    };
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
