// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Mixes faces by feature, like patches on a synth: the eyes of one person,
//! the nose of a second and the jaw of a third.
//!
//! ```
//! use foreplay_people::face_mix::{FacePart, mix_faces};
//! use foreplay_people::scan_cast::scan_person;
//! let face = |n| scan_person(n).unwrap().face_numbers();
//! let new = mix_faces(&face("Freya"), &[
//!     (FacePart::Nose, &face("Paloma"), 1.0),
//!     (FacePart::Mouth, &face("Yuna"), 0.6),
//! ]);
//! ```
//!
//! Nothing is cut and pasted. The mix is the face whose 170 numbers come
//! nearest to every wish at once, so there are no seams, and the skin between
//! two features joins them the way it does in real people.

use crate::basis::Basis;
use crate::body_fit::BodyPreset;
use crate::body_shape::{BodyArea, BodyDetail};
use crate::face_fit::{CHEEK, CHIN, Likeness, NASION, solve};
use crate::scan_face::{IDENTITY, ScanFaces};
use bevy_math::DVec3;
use std::sync::OnceLock;

/// A part of the face that can come from someone else.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FacePart {
    /// Forehead and skull.
    Skull,
    Brows,
    /// Eyes and lids.
    Eyes,
    Nose,
    Cheeks,
    /// Lips and the skin around them.
    Mouth,
    Chin,
    /// Corners and line of the jaw.
    Jaw,
    Ears,
}

const PARTS: usize = 9;

impl FacePart {
    pub const ALL: [FacePart; PARTS] = [
        FacePart::Skull,
        FacePart::Brows,
        FacePart::Eyes,
        FacePart::Nose,
        FacePart::Cheeks,
        FacePart::Mouth,
        FacePart::Chin,
        FacePart::Jaw,
        FacePart::Ears,
    ];

    #[must_use]
    pub fn name(self) -> &'static str {
        ["skull", "brows", "eyes", "nose", "cheeks", "mouth", "chin", "jaw", "ears"][self as usize]
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name().eq_ignore_ascii_case(name))
    }
}

struct Mixer {
    /// `share[i][part]`: how much each vertex belongs to each part; sums to 1.
    share: Vec<[f64; PARTS]>,
    weight: Vec<f64>,
    /// `move_of[(3 i + axis) * IDENTITY + k]`, metres for one spread of number `k`.
    move_of: Vec<f64>,
    /// Lower half solved once.
    normal: Vec<f64>,
}

/// How dear a number is that real people do not have, against a millimetre of a wish missed.
const HOLD: f64 = 0.02;

impl Mixer {
    fn get() -> &'static Self {
        static M: OnceLock<Mixer> = OnceLock::new();
        M.get_or_init(Self::new)
    }

    fn new() -> Self {
        let (b, f) = (Basis::builtin(), ScanFaces::builtin());
        let at = |v: usize| DVec3::from(b.base[v].map(f64::from));
        let side = |p: DVec3| DVec3::new(p.x.abs(), p.y, p.z);
        let (nasion, chin, cheek, jaw) = (at(NASION), at(CHIN), side(at(CHEEK)), side(at(2269)));
        let eye = side((at(1334) + at(1548)) * 0.5);
        let (under, lip) = (at(2759), at(2736));
        let long = nasion.y - chin.y;
        let mean: Vec<DVec3> = f.identity.index.iter().map(|&i| side(at(i as usize))).collect();
        // the ear is what stands out most beside the eyes and nose
        let ear = mean
            .iter()
            .filter(|p| p.y < eye.y + 0.2 * long && p.y > under.y - 0.1 * long)
            .fold(DVec3::ZERO, |a, p| if p.x > a.x { *p } else { a });
        // middles of the parts, with the reach of each, in face lengths
        let brow = eye + DVec3::new(0.0, 0.16 * long, 0.01);
        let places: [(FacePart, DVec3, f64); 16] = [
            (FacePart::Skull, nasion + DVec3::new(0.0, 0.55 * long, -0.01), 0.42),
            (FacePart::Skull, nasion + DVec3::new(0.0, 0.8 * long, -0.09), 0.8),
            (FacePart::Skull, nasion + DVec3::new(0.05, 0.3 * long, -0.13), 0.6),
            (FacePart::Brows, brow, 0.12),
            (FacePart::Brows, nasion + DVec3::new(0.0, 0.10 * long, 0.0), 0.10),
            (FacePart::Eyes, eye, 0.13),
            (FacePart::Nose, nasion.lerp(under, 0.35), 0.11),
            (FacePart::Nose, nasion.lerp(under, 0.8) + DVec3::new(0.0, 0.0, 0.012), 0.15),
            (FacePart::Cheeks, cheek, 0.20),
            (FacePart::Cheeks, cheek.lerp(DVec3::new(jaw.x, lip.y, lip.z - 0.03), 0.55), 0.18),
            (FacePart::Mouth, DVec3::new(0.0, lip.y + 0.04 * long, lip.z), 0.13),
            (FacePart::Mouth, DVec3::new(0.021, lip.y + 0.04 * long, lip.z - 0.006), 0.12),
            (FacePart::Chin, DVec3::new(0.0, chin.y + 0.08 * long, lip.z - 0.004), 0.24),
            (FacePart::Jaw, jaw, 0.20),
            (FacePart::Jaw, jaw.lerp(chin, 0.4), 0.14),
            (FacePart::Ears, ear, 0.20),
        ];
        let share: Vec<[f64; PARTS]> = mean
            .iter()
            .map(|p| {
                let mut s = [0.0f64; PARTS];
                for (part, c, r) in places {
                    let e = (p.distance(c) / (r * long)).powi(2);
                    s[part as usize] = s[part as usize].max((-1.6 * e).exp());
                }
                // sharper than the plain bells, so that a part is mostly its own in its middle
                let s = s.map(|x| (x + 1e-12).powi(2));
                let sum: f64 = s.iter().sum();
                s.map(|x| x / sum)
            })
            .collect();
        let weight: Vec<f64> = mean.iter().map(|p| if p.z > cheek.z - 0.3 * long && p.y > chin.y - 0.15 * long { 1.0 } else { 0.25 }).collect();
        let n = mean.len();
        let mut move_of = vec![0.0; n * 3 * IDENTITY];
        for (k, s) in f.identity.shapes.iter().enumerate() {
            for (i, v) in s.iter().enumerate() {
                for a in 0..3 {
                    move_of[(3 * i + a) * IDENTITY + k] = f64::from(v[a]) * f64::from(f.spread[k]);
                }
            }
        }
        let mut normal = vec![0.0; IDENTITY * IDENTITY];
        for (r, row) in move_of.chunks_exact(IDENTITY).enumerate() {
            let w = weight[r / 3] * 1.0e6 / n as f64;
            for u in 0..IDENTITY {
                let f = w * row[u];
                for (o, x) in normal[u * IDENTITY..=u * IDENTITY + u].iter_mut().zip(row) {
                    *o += f * x;
                }
            }
        }
        for u in 0..IDENTITY {
            normal[u * IDENTITY + u] += HOLD * HOLD;
        }
        Self { share, weight, move_of, normal }
    }
}

/// The face `base` with some parts moved towards other faces: 0 leaves a part as it is, 1 makes
/// it the other's, 1.5 brings out what sets the other apart even more. All faces are numbers for
/// [`ScanFaces`]. Parts that nobody asks for stay, apart from the skin that joins them.
#[must_use]
pub fn mix_faces(base: &[f32], parts: &[(FacePart, &[f32], f32)]) -> Vec<f32> {
    let (m, f) = (Mixer::get(), ScanFaces::builtin());
    let mut wish = vec![0.0f64; m.weight.len() * 3];
    for (part, face, amount) in parts {
        let change: Vec<f64> = (0..IDENTITY)
            .map(|k| f64::from((face.get(k).unwrap_or(&f.origin[k]) - base.get(k).unwrap_or(&f.origin[k])) / f.spread[k].max(1e-9)))
            .collect();
        for (r, row) in m.move_of.chunks_exact(IDENTITY).enumerate() {
            let much = m.share[r / 3][*part as usize] * f64::from(*amount);
            if much.abs() > 1e-4 {
                wish[r] += much * row.iter().zip(&change).map(|(a, b)| a * b).sum::<f64>();
            }
        }
    }
    let mut b = vec![0.0; IDENTITY];
    for (r, row) in m.move_of.chunks_exact(IDENTITY).enumerate() {
        let w = m.weight[r / 3] * 1.0e6 / m.weight.len() as f64 * wish[r];
        if w != 0.0 {
            b.iter_mut().zip(row).for_each(|(o, x)| *o += w * x);
        }
    }
    let z = solve(&mut m.normal.clone(), b);
    (0..IDENTITY).map(|k| base.get(k).unwrap_or(&f.origin[k]) + z[k] as f32 * f.spread[k]).collect()
}

/// Makes a new person from people you have, by a line such as
/// `Freya nose=Paloma eyes=Yuna*0.6 body=Mina*0.5`: the first name gives all that is not asked for.
/// `body` blends the whole body, height, weight and head size included; `skin` the skin tone.
///
/// # Errors
/// Names the word that is not known.
pub fn mix_people<'a>(line: &str, find: impl Fn(&str) -> Option<&'a Likeness>) -> Result<Likeness, String> {
    let find = |n: &str| find(n).ok_or_else(|| format!("nobody is called {n}"));
    let mut words = line.split_whitespace();
    let mut new = find(words.next().ok_or("empty line")?)?.clone();
    let mut parts: Vec<(FacePart, &[f32], f32)> = Vec::new();
    for w in words {
        let (what, who) = w.split_once('=').ok_or_else(|| format!("{w}: write part=name"))?;
        let (who, amount) = who.split_once('*').unwrap_or((who, "1"));
        let amount: f32 = amount.parse().map_err(|_| format!("{w}: {amount} is no number"))?;
        let other = find(who)?;
        match what {
            "body" => new.body = blend_bodies(&new.body, &other.body, amount),
            "skin" => {
                if let (Some(a), Some(b)) = (new.skin_tone, other.skin_tone) {
                    new.skin_tone = Some((a + (b - a) * amount).clamp(0.0, 1.0));
                }
            }
            "face" => parts.extend(FacePart::ALL.map(|p| (p, other.face.as_slice(), amount))),
            _ => parts.push((FacePart::from_name(what).ok_or_else(|| format!("{what} is no part of a face"))?, &other.face, amount)),
        }
    }
    if !parts.is_empty() {
        new.face = mix_faces(&new.face, &parts);
    }
    Ok(new)
}

/// The body `t` of the way from `a` to `b`.
#[must_use]
pub fn blend_bodies(a: &BodyPreset, b: &BodyPreset, t: f32) -> BodyPreset {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: f32, y: f32| x + (y - x) * t;
    let mut n = a.clone();
    n.sex = mix(a.sex, b.sex);
    n.height_m = mix(a.height_m, b.height_m);
    n.mass_kg = mix(a.mass_kg, b.mass_kg);
    n.body_fat = mix(a.body_fat, b.body_fat);
    n.head_size = mix(a.head_size, b.head_size);
    n.sculpt = mix(a.sculpt, b.sculpt);
    n.measured = mix(a.measured, b.measured);
    if a.scan.is_some() || b.scan.is_some() {
        let (x, y) = (a.scan.unwrap_or_default(), b.scan.unwrap_or_default());
        n.scan = Some(std::array::from_fn(|k| mix(x[k], y[k])));
    }
    for area in BodyArea::ALL {
        n.shape = n.shape.with(area, mix(a.shape.get(area), b.shape.get(area)));
    }
    for d in BodyDetail::ALL {
        n.shape = n.shape.with_detail(d, mix(a.shape.detail(d), b.shape.detail(d)));
    }
    // a wrap belongs to one body only
    n.wrap = if t == 0.0 { a.wrap.clone() } else { None };
    n
}

/// Our vertices that belong mostly to `part`, for showing it.
#[must_use]
pub fn part_vertices(part: FacePart) -> Vec<u32> {
    let f = ScanFaces::builtin();
    Mixer::get()
        .share
        .iter()
        .zip(&f.identity.index)
        .filter(|(s, _)| s[part as usize] > 0.6)
        .map(|(_, i)| *i)
        .collect()
}
