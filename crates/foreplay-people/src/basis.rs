// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The built-in body basis: Meta's MHR lod1 scan space (Apache-2.0), cooked
//! by `scripts/people/cook_mhr_people.py` into `data/mhr_people.fpb`.

use std::sync::OnceLock;

/// Cooked data shipped inside the crate (Apache-2.0, see `data/README.md`).
pub static BUILTIN_FPB: &[u8] = include_bytes!("../data/mhr_people.fpb");

/// Sparse shape block (head identity or expressions).
#[derive(Clone, Debug, Default)]
pub struct SparseBlock {
    /// Vertices this block moves.
    pub index: Vec<u32>,
    /// `shapes[k][i]` = metres per unit coefficient for vertex `index[i]`.
    pub shapes: Vec<Vec<[f32; 3]>>,
}

/// One skeleton joint of the basis.
#[derive(Clone, Debug)]
pub struct BasisJoint {
    pub name: String,
    pub parent: i32,
}

/// Linear body space: `v = base + sum(c_i * body_i)`.
#[derive(Clone, Debug)]
pub struct Basis {
    pub base: Vec<[f32; 3]>,
    pub body: Vec<Vec<[f32; 3]>>,
    pub joint_rest: Vec<[f32; 3]>,
    pub joint_delta: Vec<Vec<[f32; 3]>>,
    pub joints: Vec<BasisJoint>,
    pub triangles: Vec<[u32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub uv_triangles: Vec<[u32; 3]>,
    pub skin_joints: Vec<[u8; 8]>,
    pub skin_weights: Vec<[f32; 8]>,
    pub head: SparseBlock,
    pub expressions: SparseBlock,
    /// Triangles away from the arms, for tape measures.
    pub tape_triangles: Vec<[u32; 3]>,
}

/// Why a basis file could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasisError(pub String);

impl std::fmt::Display for BasisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "people basis: {}", self.0)
    }
}
impl std::error::Error for BasisError {}

pub(crate) struct Rd<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) o: usize,
}

impl<'a> Rd<'a> {
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], BasisError> {
        let s = self
            .b
            .get(
                self.o
                    ..self
                        .o
                        .checked_add(n)
                        .ok_or_else(|| BasisError("size overflow".into()))?,
            )
            .ok_or_else(|| BasisError("truncated".into()))?;
        self.o += n;
        Ok(s)
    }
    pub(crate) fn u32(&mut self) -> Result<u32, BasisError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub(crate) fn f32s(&mut self, n: usize) -> Result<Vec<f32>, BasisError> {
        Ok(self
            .take(n * 4)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
    pub(crate) fn i16s(&mut self, n: usize) -> Result<Vec<i16>, BasisError> {
        Ok(self
            .take(n * 2)?
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }
    pub(crate) fn u16s(&mut self, n: usize) -> Result<Vec<u16>, BasisError> {
        Ok(self
            .take(n * 2)?
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }
    pub(crate) fn u32s(&mut self, n: usize) -> Result<Vec<u32>, BasisError> {
        Ok(self
            .take(n * 4)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
    /// `k` quantized shapes of `n` vertices.
    pub(crate) fn shapes(&mut self, k: usize, n: usize) -> Result<Vec<Vec<[f32; 3]>>, BasisError> {
        let scale = self.f32s(k)?;
        let q = self.i16s(k * n * 3)?;
        Ok((0..k)
            .map(|c| {
                q[c * n * 3..(c + 1) * n * 3]
                    .chunks_exact(3)
                    .map(|v| {
                        [
                            v[0] as f32 * scale[c],
                            v[1] as f32 * scale[c],
                            v[2] as f32 * scale[c],
                        ]
                    })
                    .collect()
            })
            .collect())
    }
}

fn vec3s(f: Vec<f32>) -> Vec<[f32; 3]> {
    f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

fn tris(u: Vec<u16>, max: usize) -> Result<Vec<[u32; 3]>, BasisError> {
    let t: Vec<[u32; 3]> = u
        .chunks_exact(3)
        .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
        .collect();
    if t.iter().flatten().any(|&i| i as usize >= max) {
        return Err(BasisError("triangle index out of range".into()));
    }
    Ok(t)
}

impl Basis {
    /// The basis shipped with the crate, parsed once.
    pub fn builtin() -> &'static Basis {
        static B: OnceLock<Basis> = OnceLock::new();
        B.get_or_init(|| Basis::from_bytes(BUILTIN_FPB).expect("built-in people basis is valid"))
    }

    /// Parse an `.fpb` file.
    pub fn from_bytes(b: &[u8]) -> Result<Self, BasisError> {
        let mut r = Rd { b, o: 0 };
        if r.take(8)? != b"FPPL0001" {
            return Err(BasisError("not an FPPL0001 file".into()));
        }
        let (nv, nt, nuv, nj, kb, nblocks) = (
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
        );
        if nv == 0
            || nv > 65_535
            || nt == 0
            || nt > 1 << 20
            || nuv > 65_535
            || nj == 0
            || nj > 255
            || kb > 64
            || nblocks > 8
        {
            return Err(BasisError("header out of range".into()));
        }
        let base = vec3s(r.f32s(nv * 3)?);
        let body = r.shapes(kb, nv)?;
        let joint_rest = vec3s(r.f32s(nj * 3)?);
        let joint_delta = (0..kb)
            .map(|_| r.f32s(nj * 3).map(vec3s))
            .collect::<Result<Vec<_>, _>>()?;
        let mut joints = Vec::with_capacity(nj);
        for _ in 0..nj {
            let parent = r.u32()? as i32;
            let raw = r.take(24)?;
            let end = raw.iter().position(|&c| c == 0).unwrap_or(24);
            joints.push(BasisJoint {
                name: String::from_utf8_lossy(&raw[..end]).into_owned(),
                parent,
            });
        }
        let triangles = tris(r.u16s(nt * 3)?, nv)?;
        let uvs: Vec<[f32; 2]> = r
            .f32s(nuv * 2)?
            .chunks_exact(2)
            .map(|c| [c[0], c[1]])
            .collect();
        let uv_triangles = tris(r.u16s(nt * 3)?, nuv.max(1))?;
        let sj = r.take(nv * 8)?;
        let sw = r.take(nv * 8)?;
        let mut skin_joints = Vec::with_capacity(nv);
        let mut skin_weights = Vec::with_capacity(nv);
        for v in 0..nv {
            let mut j = [0u8; 8];
            let mut w = [0f32; 8];
            for k in 0..8 {
                j[k] = sj[v * 8 + k];
                if j[k] as usize >= nj {
                    return Err(BasisError("skin joint out of range".into()));
                }
                w[k] = sw[v * 8 + k] as f32 / 255.0;
            }
            skin_joints.push(j);
            skin_weights.push(w);
        }
        let mut head = SparseBlock::default();
        let mut expressions = SparseBlock::default();
        for _ in 0..nblocks {
            let (kind, k, n) = (r.u32()?, r.u32()? as usize, r.u32()? as usize);
            if k > 256 || n > nv {
                return Err(BasisError("block out of range".into()));
            }
            let index = r.u32s(n)?;
            if index.iter().any(|&i| i as usize >= nv) {
                return Err(BasisError("block index out of range".into()));
            }
            let shapes = r.shapes(k, n)?;
            let blk = SparseBlock { index, shapes };
            match kind {
                1 => head = blk,
                3 => expressions = blk,
                _ => {}
            }
        }
        if base.iter().flatten().any(|v| !v.is_finite()) {
            return Err(BasisError("non-finite base".into()));
        }
        // Arm/hand weight per vertex; tape triangles keep the torso and legs.
        let arm: Vec<bool> = joints
            .iter()
            .map(|j| {
                [
                    "uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb",
                ]
                .iter()
                .any(|s| j.name.contains(s))
            })
            .collect();
        let armw: Vec<f32> = (0..nv)
            .map(|v| {
                (0..8)
                    .filter(|&k| arm[skin_joints[v][k] as usize])
                    .map(|k| skin_weights[v][k])
                    .sum()
            })
            .collect();
        let tape_triangles = triangles
            .iter()
            .copied()
            .filter(|t| t.iter().all(|&i| armw[i as usize] < 0.2))
            .collect();
        Ok(Basis {
            base,
            body,
            joint_rest,
            joint_delta,
            joints,
            triangles,
            uvs,
            uv_triangles,
            skin_joints,
            skin_weights,
            head,
            expressions,
            tape_triangles,
        })
    }

    /// Vertex count.
    pub fn vertex_count(&self) -> usize {
        self.base.len()
    }

    /// Body vertices and joints for body coefficients `c` (unscaled, MHR mean frame).
    pub fn evaluate(&self, c: &[f32], head: &[f32]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let mut v = self.base.clone();
        let mut j = self.joint_rest.clone();
        for ((comp, jd), &ci) in self.body.iter().zip(&self.joint_delta).zip(c) {
            if ci == 0.0 {
                continue;
            }
            for (o, d) in v.iter_mut().zip(comp) {
                for a in 0..3 {
                    o[a] += d[a] * ci;
                }
            }
            for (o, d) in j.iter_mut().zip(jd) {
                for a in 0..3 {
                    o[a] += d[a] * ci;
                }
            }
        }
        self.head.add_into(&mut v, head, 1.0);
        (v, j)
    }
}

/// Offset (metres) that gives the scan head its real size, for a point `p`
/// of the mean mesh and a `sex` (0 female .. 1 male).
///
/// The scan mean is about 8.4 heads tall because its skull is low above the
/// eyes; real adults are near 7.5. The head grows a little about the top of
/// the neck and the skull rises above the brows. The shoulders stay.
#[must_use]
pub fn head_size_offset(p: [f32; 3], sex: f32) -> [f32; 3] {
    let ease = |lo: f32, hi: f32| {
        let t = ((p[1] - lo) / (hi - lo)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let m = sex.clamp(0.0, 1.0);
    let grow = (0.055 * (1.0 - m) + 0.03 * m) * ease(1.43, 1.54);
    let crown = (0.011 * (1.0 - m) + 0.006 * m) * ease(1.65, 1.728);
    [
        p[0] * grow,
        (p[1] - 1.48) * grow + crown,
        (p[2] - 0.02) * grow,
    ]
}

impl SparseBlock {
    /// Adds `scale * sum(w_k * shape_k)` into `out`.
    pub fn add_into(&self, out: &mut [[f32; 3]], w: &[f32], scale: f32) {
        for (shape, &wk) in self.shapes.iter().zip(w) {
            if wk == 0.0 {
                continue;
            }
            let s = wk * scale;
            for (&i, d) in self.index.iter().zip(shape) {
                let o = &mut out[i as usize];
                o[0] += d[0] * s;
                o[1] += d[1] * s;
                o[2] += d[2] * s;
            }
        }
    }
}

/// Artist-sculpted head shapes on the people mesh: Blender Studio's CC0
/// "Human Base Meshes" realistic female and male heads (by Dan Ulrich),
/// wrapped onto the MHR topology by `scripts/people/fit_cc0_heads.py`.
/// Offsets are metres in basis space; head size and placement stay MHR's.
#[derive(Debug, Clone)]
pub struct HeadSculpts {
    pub index: Vec<u32>,
    pub female: Vec<[f32; 3]>,
    pub male: Vec<[f32; 3]>,
}

/// The built-in head sculpts.
pub static BUILTIN_HEADS: &[u8] = include_bytes!("../data/cc0_heads.bin");

impl HeadSculpts {
    /// Reads the `FPHD0001` format.
    ///
    /// # Errors
    /// On a bad header or short data.
    pub fn from_bytes(b: &[u8]) -> Result<Self, BasisError> {
        if b.len() < 12 || &b[..8] != b"FPHD0001" {
            return Err(BasisError("not an FPHD0001 head sculpt file".into()));
        }
        let n = u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize;
        if b.len() != 12 + n * 4 + 2 * n * 12 {
            return Err(BasisError("head sculpt file has the wrong size".into()));
        }
        let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let index = (0..n)
            .map(|i| {
                u32::from_le_bytes([b[12 + i * 4], b[13 + i * 4], b[14 + i * 4], b[15 + i * 4]])
            })
            .collect();
        let vecs = |start: usize| -> Vec<[f32; 3]> {
            (0..n)
                .map(|i| {
                    [
                        f(start + i * 12),
                        f(start + i * 12 + 4),
                        f(start + i * 12 + 8),
                    ]
                })
                .collect()
        };
        let female = vecs(12 + n * 4);
        let male = vecs(12 + n * 4 + n * 12);
        Ok(Self {
            index,
            female,
            male,
        })
    }

    /// The built-in sculpts (parsed once).
    ///
    /// # Panics
    /// Never for the shipped data (checked by tests).
    pub fn builtin() -> &'static HeadSculpts {
        static H: OnceLock<HeadSculpts> = OnceLock::new();
        H.get_or_init(|| HeadSculpts::from_bytes(BUILTIN_HEADS).expect("built-in head sculpts"))
    }

    /// Adds `amount *` the head for `sex` (0 female .. 1 male, blended).
    pub fn add_into(&self, out: &mut [[f32; 3]], sex: f32, amount: f32) {
        let m = sex.clamp(0.0, 1.0);
        for ((&i, f), mm) in self.index.iter().zip(&self.female).zip(&self.male) {
            if let Some(o) = out.get_mut(i as usize) {
                for a in 0..3 {
                    o[a] += amount * (f[a] * (1.0 - m) + mm[a] * m);
                }
            }
        }
    }
}
