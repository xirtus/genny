// SPDX-License-Identifier: GPL-3.0-only

//! Reusable sacrum-isolated Horn quaternion `SO(3)` skin binder.
//!
//! Solves the cross-bone frame discontinuity problem across the sacrum/femur
//! skin-weight boundary:
//! * Sacrum-pure host vertices share **one rigid `SO(3)` rotation** fitted to
//!   the centered sacrum point cloud (`horn_so3_cloud`), so femur motion in
//!   1-ring neighbors can never leak onto the pelvic rim.
//! * Non-sacrum host vertices compute smooth local 1-ring `SO(3)` rotations
//!   (`horn_so3_ring`).
//! * Offsets are barycentrically interpolated per host triangle, guaranteeing
//!   bit-identical frames along every shared interior coarse edge.

use std::collections::HashMap;

use bevy_math::Vec3;

const MAT3_ID: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Best-fit proper rotation `R in SO(3)` from cross-covariance
/// `B = sum d_posed * d_rest^T` using Horn's 4x4 symmetric Davenport K-matrix
/// solved via max-pivot Jacobi eigendecomposition in `f64`.
#[must_use]
pub fn horn_so3_from_cov(b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let scale = b
        .iter()
        .flat_map(|r| r.iter())
        .map(|&x| x * x)
        .sum::<f64>()
        .sqrt();
    if scale < 1e-18 {
        return MAT3_ID;
    }
    let [sxx, sxy, sxz] = b[0];
    let [syx, syy, syz] = b[1];
    let [szx, szy, szz] = b[2];
    let mut k = [
        [sxx + syy + szz, szy - syz, sxz - szx, syx - sxy],
        [szy - syz, sxx - syy - szz, sxy + syx, sxz + szx],
        [sxz - szx, sxy + syx, -sxx + syy - szz, syz + szy],
        [syx - sxy, sxz + szx, syz + szy, -sxx - syy + szz],
    ];
    let mut vecs = [
        [1.0f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..24 {
        let (mut p, mut q) = (0usize, 1usize);
        let mut max_off = 0.0f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let v = k[i][j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 * scale {
            break;
        }
        let app = k[p][p];
        let aqq = k[q][q];
        let apq = k[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        k[p][p] = app - t * apq;
        k[q][q] = aqq + t * apq;
        k[p][q] = 0.0;
        k[q][p] = 0.0;
        for r in 0..4 {
            if r != p && r != q {
                let krp = k[r][p];
                let krq = k[r][q];
                k[r][p] = c * krp - s * krq;
                k[p][r] = k[r][p];
                k[r][q] = s * krp + c * krq;
                k[q][r] = k[r][q];
            }
        }
        for r in 0..4 {
            let vrp = vecs[r][p];
            let vrq = vecs[r][q];
            vecs[r][p] = c * vrp - s * vrq;
            vecs[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    for i in 1..4 {
        if k[i][i] > k[best][best] {
            best = i;
        }
    }
    let (qw, qx, qy, qz) = (vecs[0][best], vecs[1][best], vecs[2][best], vecs[3][best]);
    let ql = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    if ql < 1e-18 {
        return MAT3_ID;
    }
    let (w, x, y, z) = (qw / ql, qx / ql, qy / ql, qz / ql);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Best-fit proper rotation `R in SO(3)` over a single host vertex's 1-ring.
#[must_use]
pub fn horn_so3_ring(ring: &[(u32, [f64; 3])], v_pos: Vec3, skin: &[Vec3]) -> [[f64; 3]; 3] {
    if ring.len() < 2 {
        return MAT3_ID;
    }
    let (vx, vy, vz) = (v_pos.x as f64, v_pos.y as f64, v_pos.z as f64);
    let mut b = [[0.0f64; 3]; 3];
    for &(u, dr) in ring {
        let up = skin[u as usize];
        let dp = [up.x as f64 - vx, up.y as f64 - vy, up.z as f64 - vz];
        for r in 0..3 {
            for c in 0..3 {
                b[r][c] += dp[r] * dr[c];
            }
        }
    }
    horn_so3_from_cov(b)
}

/// Best-fit proper rotation `R in SO(3)` over a centered point cloud.
#[must_use]
pub fn horn_so3_cloud(refs: &[(u32, [f64; 3])], skin: &[Vec3]) -> [[f64; 3]; 3] {
    let n = refs.len();
    if n < 3 {
        return MAT3_ID;
    }
    let inv = 1.0 / n as f64;
    let mut cr = [0.0f64; 3];
    let mut cp = [0.0f64; 3];
    for &(v, r) in refs {
        let p = skin[v as usize];
        cr[0] += r[0];
        cr[1] += r[1];
        cr[2] += r[2];
        cp[0] += p.x as f64;
        cp[1] += p.y as f64;
        cp[2] += p.z as f64;
    }
    for k in 0..3 {
        cr[k] *= inv;
        cp[k] *= inv;
    }
    let mut b = [[0.0f64; 3]; 3];
    for &(v, r) in refs {
        let p = skin[v as usize];
        let dp = [p.x as f64 - cp[0], p.y as f64 - cp[1], p.z as f64 - cp[2]];
        let dr = [r[0] - cr[0], r[1] - cr[1], r[2] - cr[2]];
        for row in 0..3 {
            for col in 0..3 {
                b[row][col] += dp[row] * dr[col];
            }
        }
    }
    horn_so3_from_cov(b)
}

#[inline]
fn mat3_mul_vec3(m: &[[f64; 3]; 3], v: Vec3) -> [f64; 3] {
    let (x, y, z) = (v.x as f64, v.y as f64, v.z as f64);
    [
        m[0][0] * x + m[0][1] * y + m[0][2] * z,
        m[1][0] * x + m[1][1] * y + m[1][2] * z,
        m[2][0] * x + m[2][1] * y + m[2][2] * z,
    ]
}

/// Binds a set of offset surface vertices to a host triangle mesh using
/// sacrum-isolated continuous per-vertex `SO(3)` rotations.
#[derive(Clone, Debug, Default)]
pub struct PelvicSkinBinder {
    host_verts: Vec<u32>,
    host_slot: HashMap<u32, usize>,
    host_rings: Vec<Vec<(u32, [f64; 3])>>,
    host_sacrum: Vec<bool>,
    sacrum_refs: Vec<(u32, [f64; 3])>,
}

impl PelvicSkinBinder {
    /// Builds the binder from a host triangle mesh (`rest_skin`, `host_tris`)
    /// and a per-vertex `sacrum_pure` mask.
    #[must_use]
    pub fn build(rest_skin: &[Vec3], host_tris: &[[u32; 3]], sacrum_pure: &[bool]) -> Self {
        let mut seen = vec![false; rest_skin.len()];
        let mut host_verts = Vec::new();
        for t in host_tris {
            for &v in t {
                if let Some(s) = seen.get_mut(v as usize)
                    && !*s
                {
                    *s = true;
                    host_verts.push(v);
                }
            }
        }
        host_verts.sort_unstable();
        let mut host_slot = HashMap::with_capacity(host_verts.len());
        for (idx, &v) in host_verts.iter().enumerate() {
            host_slot.insert(v, idx);
        }

        let mut adj_raw: Vec<Vec<u32>> = vec![Vec::new(); host_verts.len()];
        for t in host_tris {
            for k in 0..3 {
                let v = t[k];
                if let Some(&slot) = host_slot.get(&v) {
                    let u1 = t[(k + 1) % 3];
                    let u2 = t[(k + 2) % 3];
                    if u1 != v {
                        adj_raw[slot].push(u1);
                    }
                    if u2 != v {
                        adj_raw[slot].push(u2);
                    }
                }
            }
        }

        let mut host_rings = Vec::with_capacity(host_verts.len());
        let mut host_sacrum = Vec::with_capacity(host_verts.len());
        let mut sacrum_refs = Vec::new();

        for (slot, mut nbrs) in adj_raw.into_iter().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            let v = host_verts[slot];
            let vp = rest_skin[v as usize];
            let ring = nbrs
                .into_iter()
                .map(|u| {
                    let up = rest_skin[u as usize];
                    (
                        u,
                        [
                            up.x as f64 - vp.x as f64,
                            up.y as f64 - vp.y as f64,
                            up.z as f64 - vp.z as f64,
                        ],
                    )
                })
                .collect();
            host_rings.push(ring);
            let is_sacrum = sacrum_pure.get(v as usize).copied().unwrap_or(false);
            host_sacrum.push(is_sacrum);
            if is_sacrum {
                sacrum_refs.push((v, [vp.x as f64, vp.y as f64, vp.z as f64]));
            }
        }

        Self {
            host_verts,
            host_slot,
            host_rings,
            host_sacrum,
            sacrum_refs,
        }
    }

    /// Computes one proper `SO(3)` rotation matrix per host vertex in `skin`.
    #[must_use]
    pub fn vertex_rotations(&self, skin: &[Vec3]) -> Vec<[[f64; 3]; 3]> {
        let use_sacrum = self.sacrum_refs.len() >= 3;
        let r_sacrum = if use_sacrum {
            horn_so3_cloud(&self.sacrum_refs, skin)
        } else {
            MAT3_ID
        };
        self.host_verts
            .iter()
            .zip(&self.host_rings)
            .enumerate()
            .map(|(k, (&v, ring))| {
                if use_sacrum && self.host_sacrum.get(k).copied().unwrap_or(false) {
                    r_sacrum
                } else {
                    horn_so3_ring(ring, skin[v as usize], skin)
                }
            })
            .collect()
    }

    /// Places a single surface vertex anchored on `tri` with barycentric
    /// weights `bary` and rest world offset `offset` using precomputed
    /// `rots` from [`Self::vertex_rotations`].
    #[must_use]
    pub fn place_vertex(
        &self,
        tri: [u32; 3],
        bary: [f32; 3],
        offset: Vec3,
        skin: &[Vec3],
        rots: &[[[f64; 3]; 3]],
    ) -> Vec3 {
        let base = skin[tri[0] as usize] * bary[0]
            + skin[tri[1] as usize] * bary[1]
            + skin[tri[2] as usize] * bary[2];
        let olen = (offset.x as f64 * offset.x as f64
            + offset.y as f64 * offset.y as f64
            + offset.z as f64 * offset.z as f64)
            .sqrt();
        if olen < 1e-12 {
            return base;
        }
        let d0 = mat3_mul_vec3(&rots[self.host_slot[&tri[0]]], offset);
        let d1 = mat3_mul_vec3(&rots[self.host_slot[&tri[1]]], offset);
        let d2 = mat3_mul_vec3(&rots[self.host_slot[&tri[2]]], offset);
        let (wa, wb, wc) = (bary[0] as f64, bary[1] as f64, bary[2] as f64);
        let mut d = [
            wa * d0[0] + wb * d1[0] + wc * d2[0],
            wa * d0[1] + wb * d1[1] + wc * d2[1],
            wa * d0[2] + wb * d1[2] + wc * d2[2],
        ];
        let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if dl > 1e-18 {
            let s = olen / dl;
            d[0] *= s;
            d[1] *= s;
            d[2] *= s;
        }
        base + Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32)
    }

    /// Returns the rotation matrix assigned to host vertex `v` if bound.
    #[must_use]
    pub fn rotation_of(&self, v: u32, rots: &[[[f64; 3]; 3]]) -> Option<[[f64; 3]; 3]> {
        self.host_slot.get(&v).and_then(|&slot| rots.get(slot).copied())
    }
}
