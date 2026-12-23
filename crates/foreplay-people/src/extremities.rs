// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real hands and feet for every person.
//!
//! The scan body ends in smooth gloves and toeless socks. These skins, grown
//! from Persona's own bones, tendons, fat pads and nails, replace them at
//! render time. Each vertex rides on nearby triangles of the body, so the
//! hands and feet follow any body shape and pose without their own rig.
//!
//! Cooked by `foreplay-persona`'s example `cook_hands_feet` and
//! `scripts/people/cook_hands_feet.py` into `data/hands_feet.fphf`.

use crate::basis::{Basis, BasisError};
use std::sync::OnceLock;

static BUILTIN: &[u8] = include_bytes!("../data/hands_feet.fphf");
/// Body triangles each vertex rides on.
const BIND: usize = 6;

/// Which limb end a part replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimbEnd {
    Hand,
    Foot,
}

#[derive(Clone, Copy, Debug)]
struct Bind {
    /// Indices into [`Extremity::riders`].
    tri: [u16; BIND],
    weight: [f32; BIND],
    /// The vertex in each triangle's frame at rest.
    local: [[f32; 3]; BIND],
    normal: [[f32; 3]; BIND],
}

/// One hand or foot.
#[derive(Clone, Debug)]
pub struct Extremity {
    pub end: LimbEnd,
    /// Triangles of this part (its own vertex numbering).
    pub triangles: Vec<[u32; 3]>,
    /// 1 on nail plates, 0 on skin.
    pub nail: Vec<f32>,
    /// The body vertex whose texture point each vertex takes.
    pub nearest: Vec<u32>,
    /// Body triangles this part replaces.
    pub hidden: Vec<u32>,
    bind: Vec<Bind>,
    /// Body triangles any vertex rides on, each once.
    riders: Vec<u32>,
    /// Summed size of the hidden triangles on the mean body.
    rest_size: f32,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    a.map(|v| v / l)
}

/// Edge-length measure of a triangle, metres.
fn size(skin: &[[f32; 3]], t: [u32; 3]) -> f32 {
    let [a, b, c] = t.map(|i| skin[i as usize]);
    let n = cross(sub(b, a), sub(c, a));
    dot(n, n).sqrt().sqrt()
}

/// Centre and axes of a body triangle.
struct Frame {
    o: [f32; 3],
    axes: [[f32; 3]; 3],
}

fn frame(skin: &[[f32; 3]], t: [u32; 3]) -> Frame {
    let [a, b, c] = t.map(|i| skin[i as usize]);
    let (e, f) = (sub(b, a), sub(c, a));
    let n = cross(e, f);
    let x = unit(e);
    let z = unit(n);
    Frame {
        o: [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0),
        axes: [x, cross(z, x), z],
    }
}

impl Extremity {
    /// Positions and normals for posed body skin (positions in the basis
    /// vertex order).
    #[must_use]
    pub fn place(&self, skin: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let tris = &Basis::builtin().triangles;
        // Overall growth against the mean body: one scale for the whole part,
        // so single stretched triangles leave no dents.
        let now: f32 = self
            .hidden
            .iter()
            .map(|&h| size(skin, tris[h as usize]))
            .sum();
        let scale = now / self.rest_size.max(1e-9);
        let frames: Vec<Frame> = self
            .riders
            .iter()
            .map(|&t| frame(skin, tris[t as usize]))
            .collect();
        self.bind
            .iter()
            .map(|b| {
                let (mut p, mut n) = ([0.0f32; 3], [0.0f32; 3]);
                for k in 0..BIND {
                    let f = &frames[b.tri[k] as usize];
                    for a in 0..3 {
                        let (mut dp, mut dn) = (0.0, 0.0);
                        for (axis, (l, m)) in f.axes.iter().zip(b.local[k].iter().zip(&b.normal[k]))
                        {
                            dp += axis[a] * l;
                            dn += axis[a] * m;
                        }
                        p[a] += b.weight[k] * (f.o[a] + dp * scale);
                        n[a] += b.weight[k] * dn;
                    }
                }
                (p, unit(n))
            })
            .unzip()
    }
}

impl Extremity {
    /// Colours blended from the body skin under each vertex.
    #[must_use]
    pub fn blend_colors(&self, body: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let tris = &Basis::builtin().triangles;
        let mean: Vec<[f32; 3]> = self
            .riders
            .iter()
            .map(|&t| {
                let c = tris[t as usize].map(|i| body[i as usize]);
                [0, 1, 2].map(|a| (c[0][a] + c[1][a] + c[2][a]) / 3.0)
            })
            .collect();
        self.bind
            .iter()
            .map(|b| {
                let mut c = [0.0f32; 3];
                for (&t, w) in b.tri.iter().zip(&b.weight) {
                    for a in 0..3 {
                        c[a] += w * mean[t as usize][a];
                    }
                }
                c
            })
            .collect()
    }
}

struct Rd<'a>(&'a [u8]);

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], BasisError> {
        if n > self.0.len() {
            return Err(BasisError("hands and feet: truncated".into()));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32, BasisError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u16s(&mut self, n: usize) -> Result<Vec<u16>, BasisError> {
        let b = self.take(n * 2)?;
        Ok(b.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }
}

/// Left and right hands and feet for the built-in people mesh.
///
/// # Panics
/// Never for the shipped data (checked by tests).
#[must_use]
pub fn builtin() -> &'static [Extremity] {
    static E: OnceLock<Vec<Extremity>> = OnceLock::new();
    E.get_or_init(|| from_bytes(BUILTIN, Basis::builtin()).expect("built-in hands and feet"))
}

/// Parse an `.fphf` file made for `basis`.
///
/// # Errors
/// If the file is damaged or does not fit the basis.
pub fn from_bytes(bytes: &[u8], basis: &Basis) -> Result<Vec<Extremity>, BasisError> {
    let bad = |s: &str| BasisError(format!("hands and feet: {s}"));
    let mut r = Rd(bytes);
    if r.take(8)? != b"FPHF0001" {
        return Err(bad("not an FPHF0001 file"));
    }
    let parts = r.u32()?;
    if parts > 8 {
        return Err(bad("too many parts"));
    }
    let mut out = Vec::new();
    for _ in 0..parts {
        let end = match r.u32()? {
            0 => LimbEnd::Hand,
            1 => LimbEnd::Foot,
            _ => return Err(bad("unknown part")),
        };
        let (nv, nt, nh) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
        if nv > 65_535 || nt > 1 << 18 || nh > basis.triangles.len() {
            return Err(bad("size out of range"));
        }
        let pos: Vec<[f32; 3]> = r
            .take(nv * 12)?
            .chunks_exact(12)
            .map(|c| [0, 4, 8].map(|o| f32::from_le_bytes(c[o..o + 4].try_into().unwrap())))
            .collect();
        let nrm: Vec<[f32; 3]> = r
            .take(nv * 3)?
            .chunks_exact(3)
            .map(|c| [0, 1, 2].map(|k| f32::from(c[k] as i8) / 127.0))
            .collect();
        let nail = r
            .take(nv)?
            .iter()
            .map(|&n| f32::from(n) / 255.0)
            .collect::<Vec<_>>();
        let tri = r.u16s(nv * BIND)?;
        let weight = r.take(nv * BIND)?;
        let triangles = r.u16s(nt * 3)?;
        let hidden: Vec<u32> = r.u16s(nh)?.into_iter().map(u32::from).collect();
        let body = basis.triangles.len();
        if tri.iter().any(|&t| usize::from(t) >= body)
            || hidden.iter().any(|&t| t as usize >= body)
            || triangles.iter().any(|&i| usize::from(i) >= nv)
            || pos.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(bad("index out of range"));
        }
        let mut riders: Vec<u32> = tri.iter().map(|&t| u32::from(t)).collect();
        riders.sort_unstable();
        riders.dedup();
        let mut nearest = Vec::with_capacity(nv);
        let bind = (0..nv)
            .map(|v| {
                let tri: [u16; BIND] = std::array::from_fn(|k| tri[v * BIND + k]);
                let sum: f32 = (0..BIND).map(|k| f32::from(weight[v * BIND + k])).sum();
                let corners = tri.iter().flat_map(|&t| basis.triangles[usize::from(t)]);
                let d2 = |i: u32| {
                    let d = sub(basis.base[i as usize], pos[v]);
                    dot(d, d)
                };
                nearest.push(
                    corners
                        .min_by(|&a, &b| d2(a).total_cmp(&d2(b)))
                        .unwrap_or(0),
                );
                let frames = tri.map(|t| frame(&basis.base, basis.triangles[usize::from(t)]));
                Bind {
                    tri: tri.map(|t| riders.binary_search(&u32::from(t)).unwrap_or(0) as u16),
                    weight: std::array::from_fn(|k| f32::from(weight[v * BIND + k]) / sum.max(1.0)),
                    local: std::array::from_fn(|k| {
                        frames[k].axes.map(|a| dot(a, sub(pos[v], frames[k].o)))
                    }),
                    normal: std::array::from_fn(|k| frames[k].axes.map(|a| dot(a, nrm[v]))),
                }
            })
            .collect();
        let rest_size = hidden
            .iter()
            .map(|&h| size(&basis.base, basis.triangles[h as usize]))
            .sum();
        out.push(Extremity {
            end,
            triangles: triangles
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]].map(u32::from))
                .collect(),
            nail,
            nearest,
            hidden,
            bind,
            riders,
            rest_size,
        });
    }
    Ok(out)
}
