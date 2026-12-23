// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What living skin looks like up close: sweat beads, goosebumps and veins as
//! small relief in the rest pose, so they stay on the skin as it moves.
//!
//! Sizes: hair follicles a few millimetres apart lift into bumps about a third
//! of a millimetre high; sweat first shows as a sheen, then as beads under a
//! millimetre that merge into drops of 2 to 4 mm (our estimates from photos).

use crate::slide::{add, dot, len, mul, sub};

type V3 = [f32; 3];

fn hash(c: [i32; 3], seed: u32) -> u32 {
    let mut h = seed
        ^ (c[0] as u32).wrapping_mul(0x8da6_b343)
        ^ (c[1] as u32).wrapping_mul(0xd816_3841)
        ^ (c[2] as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}
fn share(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.0
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth noise, 0..1, with features about one unit across.
pub(crate) fn noise(p: V3, seed: u32) -> f32 {
    let b = p.map(f32::floor);
    let f = [0, 1, 2].map(|k| {
        let t = p[k] - b[k];
        t * t * (3.0 - 2.0 * t)
    });
    (0..8)
        .map(|k: i32| {
            let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            let c = [0, 1, 2].map(|a| b[a] as i32 + o[a]);
            let w: f32 = (0..3).map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] }).product();
            w * share(hash(c, seed))
        })
        .sum()
}

/// [`noise`] with features `size` metres across, where `size` may change over
/// the skin: it fades between fixed octaves, so it never slides or tears.
pub(crate) fn sized_noise(p: V3, size: f32, seed: u32) -> f32 {
    let o = size.max(1e-4).log2();
    let (lo, t) = (o.floor(), o - o.floor());
    let at = |o: f32| noise(mul(p, 1.0 / o.exp2()), seed ^ (o as i32 as u32).wrapping_mul(0x9E37));
    let t = t * t * (3.0 - 2.0 * t);
    at(lo) * (1.0 - t) + at(lo + 1.0) * t
}

/// Calls `f(distance in cells, random 0..1)` for the scattered points near `p`.
fn scatter(p: V3, cell: f32, seed: u32, mut f: impl FnMut(f32, f32)) {
    let q = mul(p, 1.0 / cell);
    let base = q.map(|x| x.floor() as i32);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let c = [base[0] + x, base[1] + y, base[2] + z];
                let h = hash(c, seed);
                let o = [
                    share(h),
                    share(h.wrapping_mul(0x9E37_79B1)),
                    share(h.wrapping_mul(0x85EB_CA77)),
                ];
                let d = [0, 1, 2].map(|k| c[k] as f32 + 0.15 + 0.7 * o[k] - q[k]);
                f(len(d), share(h.wrapping_mul(0xC2B2_AE3D)));
            }
        }
    }
}

/// Goosebump relief at rest point `p` (metres), metres. `amount` 0..1.
#[must_use]
pub fn goosebumps(p: V3, amount: f32, seed: u32) -> f32 {
    if amount <= 0.01 {
        return 0.0;
    }
    let mut h: f32 = 0.0;
    scatter(p, 0.0031, seed ^ 0x6005, |d, id| {
        // A small round hill, with a dimple where the hair comes out.
        let r = 0.40 + 0.12 * id;
        let hill = smooth(r, 0.0, d);
        h = h.max((0.7 + 0.6 * id) * hill * (1.0 - 0.25 * smooth(0.12, 0.0, d)));
    });
    0.00034 * amount * h
}

/// Water standing on the skin at a point.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Beads {
    /// Height of the water above the skin, metres.
    pub height: f32,
    /// 1 inside a bead, 0 on bare skin.
    pub inside: f32,
    /// Thin wet film between the beads, 0 dry .. 1 slick.
    pub film: f32,
}

/// Sweat (or rain) at rest point `p` for `water` g/m^2.
#[must_use]
pub fn beads(p: V3, water: f32, seed: u32) -> Beads {
    if water < 0.5 {
        return Beads::default();
    }
    let mut b = Beads {
        film: smooth(1.0, 26.0, water),
        ..Beads::default()
    };
    // (cell size, water at which this size starts and is common)
    for (k, (cell, from, full, common)) in [
        (0.0015, 5.0, 26.0, 0.75),
        (0.0036, 14.0, 45.0, 0.62),
        (0.0075, 26.0, 75.0, 0.42),
    ]
    .into_iter()
    .enumerate()
    {
        let grown = smooth(from, full, water);
        if grown <= 0.0 {
            continue;
        }
        scatter(p, cell, seed ^ (0x5EA7 + k as u32 * 977), |d, id| {
            if id > common * (0.35 + 0.65 * grown) {
                return;
            }
            let r = (0.16 + 0.24 * (id * 57.0).fract()) * (0.55 + 0.45 * grown);
            if d < r {
                // A cap with a contact angle of about 65 degrees.
                let x = d / r;
                let h = r * cell * 0.62 * (1.0 - x * x).sqrt();
                b.height = b.height.max(h);
                b.inside = b.inside.max(smooth(1.0, 0.86, x));
            }
        });
    }
    b
}

/// A surface vein: a line of points with a radius, in the rest pose.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Vein {
    pub points: Vec<V3>,
    /// Radius when relaxed, metres (one per point).
    pub radius: Vec<f32>,
}

/// Veins ready to look up from a pixel.
#[derive(Clone, Debug, Default)]
pub struct VeinMap {
    pieces: Vec<(V3, V3, f32, f32)>,
    cells: std::collections::HashMap<[i32; 3], Vec<u32>>,
}

const VEIN_CELL: f32 = 0.012;
const VEIN_REACH: f32 = 0.007;

/// A vein seen through the skin at a point.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct VeinHere {
    /// Raised skin, metres.
    pub height: f32,
    /// Blue-green tint, 0..1.
    pub tint: f32,
}

impl VeinMap {
    /// Files the veins by place.
    #[must_use]
    pub fn new(veins: &[Vein]) -> Self {
        let mut m = Self::default();
        for v in veins {
            for (p, r) in v.points.windows(2).zip(v.radius.windows(2)) {
                let id = m.pieces.len() as u32;
                m.pieces.push((p[0], p[1], r[0], r[1]));
                let lo = [0, 1, 2].map(|k| ((p[0][k].min(p[1][k]) - VEIN_REACH) / VEIN_CELL).floor() as i32);
                let hi = [0, 1, 2].map(|k| ((p[0][k].max(p[1][k]) + VEIN_REACH) / VEIN_CELL).floor() as i32);
                for x in lo[0]..=hi[0] {
                    for y in lo[1]..=hi[1] {
                        for z in lo[2]..=hi[2] {
                            m.cells.entry([x, y, z]).or_default().push(id);
                        }
                    }
                }
            }
        }
        m
    }

    /// The vein at rest point `p`. `full` 0..1 is how engorged they are;
    /// `cover` is the fat over them, metres.
    #[must_use]
    pub fn at(&self, p: V3, full: f32, cover: f32) -> VeinHere {
        let mut best = VeinHere::default();
        let show = (-cover / 0.0035).exp();
        let key = p.map(|x| (x / VEIN_CELL).floor() as i32);
        for &i in self.cells.get(&key).into_iter().flatten() {
            let (a, b, ra, rb) = self.pieces[i as usize];
            let ab = sub(b, a);
            let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
            let d = len(sub(p, add(a, mul(ab, t))));
            let r = (ra + (rb - ra) * t) * (0.75 + 0.75 * full);
            // Skin drapes over the vein, so the ridge is wider than the vein.
            let w = r + 0.0009 + 0.7 * cover;
            let x = d / w;
            let ridge = (-x * x * 1.3).exp();
            best.height = best.height.max(1.15 * r * full * full * show * ridge);
            best.tint = best.tint.max((0.25 + 0.75 * full) * show * (-x * x).exp());
        }
        best
    }

    /// The map as plain numbers for a shader, four to a row.
    ///
    /// Row 0: cells (a power of two), first row of the lists, first row of the
    /// pieces, 0. Then one row per cell: its key and `start * 64 + count`, 0
    /// when empty; look from [`cell_hash`] on, one cell further at a time.
    /// Then the lists of piece numbers, four to a row; then two rows per
    /// piece: end and radius, end and radius.
    #[must_use]
    pub fn table(&self) -> Vec<[f32; 4]> {
        let slots = (self.cells.len() * 2).next_power_of_two().max(4);
        let mut cells = vec![[0.0f32; 4]; slots];
        let mut lists: Vec<f32> = Vec::new();
        let mut order: Vec<_> = self.cells.iter().collect();
        order.sort_unstable_by_key(|(k, _)| **k);
        for (key, ids) in order {
            let n = ids.len().min(63);
            let mut at = cell_hash(*key) as usize & (slots - 1);
            while cells[at][3] != 0.0 {
                at = (at + 1) & (slots - 1);
            }
            let [x, y, z] = key.map(|k| k as f32);
            cells[at] = [x, y, z, (lists.len() * 64 + n) as f32];
            lists.extend(ids[..n].iter().map(|&i| i as f32));
        }
        lists.resize(lists.len().next_multiple_of(4), 0.0);
        let pieces = 1 + slots + lists.len() / 4;
        let mut t = vec![[slots as f32, (1 + slots) as f32, pieces as f32, 0.0]];
        t.append(&mut cells);
        t.extend(lists.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]));
        for (a, b, ra, rb) in &self.pieces {
            t.push([a[0], a[1], a[2], *ra]);
            t.push([b[0], b[1], b[2], *rb]);
        }
        t
    }
}

/// Where [`VeinMap::table`] starts looking for a cell.
#[must_use]
pub fn cell_hash(key: [i32; 3]) -> u32 {
    hash(key, 0x7E1A)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_table_holds_every_vein() {
        let vein = |k: usize| Vein {
            points: (0..20).map(|i| [0.01 * i as f32, 0.02 * k as f32, 0.003 * (i * k % 5) as f32]).collect(),
            radius: vec![0.001; 20],
        };
        let map = VeinMap::new(&(0..9).map(vein).collect::<Vec<_>>());
        let t = map.table();
        let [slots, lists, pieces, _] = t[0].map(|x| x as usize);
        assert_eq!(t.len(), pieces + 2 * map.pieces.len());
        for (key, ids) in &map.cells {
            let mut at = cell_hash(*key) as usize & (slots - 1);
            while t[1 + at][..3] != key.map(|k| k as f32) {
                assert_ne!(t[1 + at][3], 0.0, "cell {key:?} is missing");
                at = (at + 1) & (slots - 1);
            }
            let (start, n) = (t[1 + at][3] as usize / 64, t[1 + at][3] as usize % 64);
            let got: Vec<u32> = (start..start + n).map(|i| t[lists + i / 4][i % 4] as u32).collect();
            assert_eq!(&got, ids);
        }
    }
}
