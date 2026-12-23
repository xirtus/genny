// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Breasts as two organs on a chest wall.
//!
//! The scanned women wore sports bras, so the scans hold one bound mass with
//! a bridge over the breastbone. This finds the chest wall under it (the
//! smoothest surface that joins the skin around) and puts two separate
//! breasts back, as far forward as the scan had them.
//!
//! Proportions are general adult anatomy: a round base from the second to
//! the sixth rib, from beside the breastbone to the front of the armpit, a
//! long straight slope above and a full curve down to the fold below.

use crate::basis::Basis;
use crate::body_shape::{b_normal, ease, scale_of};
use std::sync::OnceLock;

/// Middle of the left breast on the mean body: across, up (metres).
pub(crate) const CENTER: [f32; 2] = [0.092, 1.256];

/// How far a breast lifts the skin at a place on the mean body (0 to 1), and
/// how far below the middle that place is (0 to 1). `base` scales the
/// footprint, `lift` moves the middle up (metres).
pub(crate) fn mound(c: [f32; 3], base: f32, lift: f32) -> (f32, f32) {
    if c[2] <= 0.0 {
        return (0.0, 0.0);
    }
    let u = (c[0].abs() - CENTER[0]) / base;
    let v = (c[1] - CENTER[1] - lift) / base;
    // The inner edge stays at the breastbone, however wide the base, so the
    // two slopes meet in a valley there.
    let inner = 0.088 / base.max(1.0);
    let u = u / if u < 0.0 { inner } else { 0.078 };
    let v = v / if v > 0.0 { 0.120 } else { 0.074 };
    // Broad and round in the middle, not a cone.
    let q = 1.0 - (u * u + v * v).powf(1.25);
    if q <= 0.0 {
        return (0.0, 0.0);
    }
    let edge = 0.8 + 0.8 * ease(-0.3, 0.8, v);
    (q.powf(edge), ease(0.3, -0.8, v))
}

/// The skin that is solved for, and its neighbours.
struct Patch {
    /// Vertices of the chest wall, then two rings around it.
    verts: Vec<u32>,
    free: usize,
    /// Rows (vertices that have all their neighbours in `verts`).
    near: Vec<Vec<u32>>,
}

fn patch() -> &'static Patch {
    static P: OnceLock<Patch> = OnceLock::new();
    P.get_or_init(|| {
        let b = Basis::builtin();
        let mut near = vec![Vec::<u32>::new(); b.vertex_count()];
        for t in &b.triangles {
            for k in 0..3 {
                for o in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    if !near[t[k] as usize].contains(&o) {
                        near[t[k] as usize].push(o);
                    }
                }
            }
        }
        let mut slot = vec![u32::MAX; b.vertex_count()];
        let mut verts: Vec<u32> = (0..b.vertex_count() as u32)
            .filter(|&i| {
                let c = b.base[i as usize];
                let across = c[0].abs() / 0.168;
                let up = (c[1] - 1.225) / 0.170;
                across.powi(4) + up.powi(4) < 1.0 && c[2] > 0.0 && b_normal(i as usize)[2] > -0.2
            })
            .collect();
        let free = verts.len();
        let mut rows = free;
        for ring in 0..2 {
            let from = verts.len();
            for (s, &v) in verts.iter().enumerate() {
                slot[v as usize] = s as u32;
            }
            let mut more = Vec::new();
            for &v in &verts {
                for &o in &near[v as usize] {
                    if slot[o as usize] == u32::MAX {
                        slot[o as usize] = 0;
                        more.push(o);
                    }
                }
            }
            verts.extend(more);
            if ring == 0 {
                rows = verts.len();
            }
            for (s, &v) in verts.iter().enumerate().skip(from) {
                slot[v as usize] = s as u32;
            }
        }
        let near = verts[..rows]
            .iter()
            .map(|&v| near[v as usize].iter().map(|&o| slot[o as usize]).collect())
            .collect();
        Patch { verts, free, near }
    })
}

impl Patch {
    /// Bend at each row: a place minus the mean of its neighbours.
    fn bend(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(
            self.near.iter().enumerate().map(|(i, n)| {
                x[i] - n.iter().map(|&o| x[o as usize]).sum::<f64>() / n.len() as f64
            }),
        );
    }

    /// The transpose of [`Self::bend`], on the free vertices only.
    fn unbend(&self, r: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (i, (n, r)) in self.near.iter().zip(r).enumerate() {
            out[i] += r;
            for &o in n {
                out[o as usize] -= r / n.len() as f64;
            }
        }
        out[self.free..].fill(0.0);
    }

    /// The chest wall under this skin, one list per axis.
    fn wall(&self, skin: &[[f32; 3]]) -> [Vec<f64>; 3] {
        [0, 1, 2].map(|a| {
            let mut x: Vec<f64> = self
                .verts
                .iter()
                .map(|&v| f64::from(skin[v as usize][a]))
                .collect();
            self.relax(&mut x);
            x
        })
    }

    /// Moves the free vertices to the least bent surface (conjugate
    /// gradients on the squared bend).
    fn relax(&self, x: &mut [f64]) {
        let n = x.len();
        let (mut r, mut q) = (vec![0.0; n], vec![0.0; n]);
        let mut bend = Vec::with_capacity(self.near.len());
        self.bend(x, &mut bend);
        self.unbend(&bend, &mut r);
        r.iter_mut().for_each(|v| *v = -*v);
        let mut p = r.clone();
        let mut rr: f64 = r.iter().map(|v| v * v).sum();
        let stop = 1e-14 * self.free as f64;
        for _ in 0..600 {
            if rr < stop {
                break;
            }
            self.bend(&p, &mut bend);
            self.unbend(&bend, &mut q);
            let a = rr / bend.iter().map(|v| v * v).sum::<f64>().max(1e-300);
            for i in 0..self.free {
                x[i] += a * p[i];
                r[i] -= a * q[i];
            }
            let next: f64 = r.iter().map(|v| v * v).sum();
            let b = next / rr;
            rr = next;
            for i in 0..self.free {
                p[i] = r[i] + b * p[i];
            }
        }
    }
}

/// Where each vertex of the mean body lies once its chest is relaxed: the
/// places [`mound`] is read at.
pub(crate) fn places() -> &'static [[f32; 3]] {
    static P: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    P.get_or_init(|| {
        let mut at = Basis::builtin().base.clone();
        let wall = patch().wall(&at);
        for (s, &v) in patch().verts[..patch().free].iter().enumerate() {
            at[v as usize] = wall.each_ref().map(|x| x[s] as f32);
        }
        at
    })
}

/// The breastbone runs down and forward in nearly a straight line, with the
/// ribs beside it. The relaxed wall still bows out there, because the skin
/// around the breasts already leans toward them.
fn straight_breastbone(wall: &mut [Vec<f64>; 3], k: f32) {
    /// Ends of the straight part on the mean body, metres.
    const ENDS: [f32; 2] = [1.125, 1.365];
    /// Share of the bow that goes. GUESS: a living chest keeps a little.
    const SHARE: f32 = 0.85;
    let patch = patch();
    let at = |s: usize| places()[patch.verts[s] as usize];
    // Depth of the midline by height, in 1 cm steps.
    let mid = |y: f32| {
        let (mut z, mut w) = (0.0_f32, 1e-6_f32);
        for s in 0..patch.verts.len() {
            let c = at(s);
            let near =
                (1.0 - c[0].abs() / 0.02).max(0.0) * (1.0 - (c[1] - y).abs() / 0.02).max(0.0);
            z += near * wall[2][s] as f32;
            w += near;
        }
        z / w
    };
    let [low, high] = ENDS.map(mid);
    const STEPS: usize = 24;
    let step = (ENDS[1] - ENDS[0]) / STEPS as f32;
    let bow: [f32; STEPS + 1] = std::array::from_fn(|i| {
        let t = i as f32 / STEPS as f32;
        (mid(ENDS[0] + step * i as f32) - low - (high - low) * t).clamp(0.0, 0.04 * k)
    });
    let moved: Vec<f32> = (0..patch.free)
        .map(|s| {
            let c = at(s);
            let t = ((c[1] - ENDS[0]) / step).clamp(0.0, STEPS as f32 - 1e-3);
            let (i, f) = (t as usize, t.fract());
            SHARE * (bow[i] * (1.0 - f) + bow[i + 1] * f) * (1.0 - ease(0.03, 0.15, c[0].abs()))
        })
        .collect();
    for (z, d) in wall[2].iter_mut().zip(moved) {
        *z -= f64::from(d);
    }
}

/// Replaces the bound chest of a scanned woman (`amount` 1) by a chest wall
/// with two breasts on it, `bigger` and `higher` than the scan had them (metres).
pub(crate) fn free_breasts(skin: &mut [[f32; 3]], amount: f32, bigger: f32, higher: f32) {
    if amount <= 0.0 {
        return;
    }
    let patch = patch();
    let base = places();
    let k = scale_of(skin);
    let mut wall = patch.wall(skin);
    straight_breastbone(&mut wall, k);
    // A heavy chest carries heavy breasts even where the scan's bridge hid
    // them. GUESS: from 1 cm on the thinnest to 7 cm.
    let half = |x: f32| {
        let near = |v: &&u32| base[**v as usize][1] > 1.2 && base[**v as usize][1] < 1.3;
        let side = patch.verts.iter().filter(near);
        side.fold(x, |m, &v| m.max(skin[v as usize][0].abs()))
    };
    let least = k * (0.01 + 0.06 * ease(0.13, 0.24, half(0.0) / k));
    // As far forward at the middle as the scan was.
    let forward = |size: f32| {
        let (mut want, mut has) = (0.0_f32, 1e-6_f32);
        for (s, &v) in patch.verts[..patch.free].iter().enumerate() {
            let c = base[v as usize];
            let r = (c[0].abs() - CENTER[0]).hypot(c[1] - CENTER[1]);
            if r < 0.03 {
                want += skin[v as usize][2] - wall[2][s] as f32;
                has += mound(c, size, 0.0).0;
            }
        }
        (want / has).max(least)
    };
    // Larger breasts stand on a wider base. GUESS: 4.5 cm = the usual base.
    let base_of = |out: f32| (out / (0.045 * k)).powf(0.3).clamp(0.8, 1.3);
    let out = (forward(base_of(forward(1.0))) + bigger).max(0.006 * k);
    let size = base_of(out);
    // Weight brings the middle down. GUESS: 2.5 mm for every centimetre
    // past the usual size.
    let sag = 0.25 * (out / k - 0.045).clamp(0.0, 0.10);
    let lift = higher / k - sag;
    for (s, &v) in patch.verts[..patch.free].iter().enumerate() {
        let c = base[v as usize];
        let (w, low) = mound(c, size, lift);
        let d = [0.18 * c[0].signum(), -0.10 * low, 1.0];
        for a in 0..3 {
            let to = wall[a][s] as f32 + out * w * d[a];
            let p = &mut skin[v as usize][a];
            *p += amount.min(1.0) * (to - *p);
        }
    }
}
