// SPDX-License-Identifier: GPL-3.0-only

//! Precomputed flat sparse CSR level-1 Catmull-Clark subdivision stencil.
//!
//! Eliminates all `HashMap` construction, sorting, and heap allocations from
//! the runtime subdivision hot path while matching `BaseCage`'s canonical
//! level-1 Catmull-Clark operator (`subdivide_catmull_clark`) vertex-for-vertex.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::OnceLock;

use bevy_math::Vec3;
use crate::BaseCage;
use crate::cage::avg_skin;

/// Precomputed sparse CSR stencil for exact level-1 Catmull-Clark subdivision.
///
/// Output vertex layout matches `subdivide_catmull_clark(..., levels: 1)`:
/// - `0..in_verts`: smoothed original vertices (interior Catmull-Clark or boundary 1-6-1)
/// - `in_verts..in_verts + in_faces`: face points
/// - `in_verts + in_faces..out_verts`: edge points in sorted `(min(a,b), max(a,b))` order
#[derive(Clone, Debug)]
pub struct FastSubdStencil {
    /// CSR row offsets of length `out_verts + 1`.
    pub row_ptr: Vec<usize>,
    /// Flat column indices referencing the input cage vertices.
    pub col_idx: Vec<u32>,
    /// Flat linear stencil weights aligned with `col_idx`.
    pub weights: Vec<f32>,
    /// Input control-cage vertex count.
    pub in_verts: usize,
    /// Output level-1 subdivided vertex count.
    pub out_verts: usize,
    /// Subdivided all-quad topology (`4 * in_faces` quads for an all-quad cage).
    pub polys: Vec<Vec<u32>>,
    /// Deterministic triangulation of `polys` (`6` indices per quad).
    pub triangles: Vec<u32>,
    /// Precomputed subdivided bone indices matching `subdivide_catmull_clark`.
    pub bones: Vec<[u8; 4]>,
    /// Precomputed subdivided bone weights matching `subdivide_catmull_clark`.
    pub skin_weights: Vec<[f32; 4]>,
    // Compact exact UV topology (original UVs stay unsmoothed; edges use midpoint).
    in_faces: usize,
    face_ptr: Vec<usize>,
    face_verts: Vec<u32>,
    edge_verts: Vec<[u32; 2]>,
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Merges `(col, weight)` contributions into a sorted, deduplicated sparse CSR row.
fn push_merged_row(
    row_ptr: &mut Vec<usize>,
    col_idx: &mut Vec<u32>,
    weights: &mut Vec<f32>,
    terms: &mut Vec<(u32, f64)>,
) {
    terms.sort_unstable_by_key(|&(c, _)| c);
    let mut i = 0usize;
    while i < terms.len() {
        let col = terms[i].0;
        let mut acc = terms[i].1;
        i += 1;
        while i < terms.len() && terms[i].0 == col {
            acc += terms[i].1;
            i += 1;
        }
        if acc.abs() > 1e-12 {
            col_idx.push(col);
            weights.push(acc as f32);
        }
    }
    row_ptr.push(col_idx.len());
    terms.clear();
}

impl FastSubdStencil {
    /// Returns the process-wide `OnceLock`-cached stencil for `BaseCage::builtin_ref()`.
    #[must_use]
    pub fn builtin() -> &'static Self {
        static CACHE: OnceLock<FastSubdStencil> = OnceLock::new();
        CACHE.get_or_init(|| Self::from_cage(BaseCage::builtin_ref()))
    }

    /// Returns the process-wide `OnceLock`-cached stencil for the canonical Male extruded cage.
    #[must_use]
    pub fn builtin_male() -> &'static Self {
        static CACHE: OnceLock<FastSubdStencil> = OnceLock::new();
        CACHE.get_or_init(|| {
            let (nv, polys, bones, weights) = crate::cage::canonical_male_cage_topology();
            Self::from_topology(nv, &polys, &bones, &weights)
        })
    }

    /// Returns the process-wide `OnceLock`-cached stencil for the canonical Female all-quad vulvar cage.
    #[must_use]
    pub fn builtin_female() -> &'static Self {
        static CACHE: OnceLock<FastSubdStencil> = OnceLock::new();
        CACHE.get_or_init(|| {
            let (nv, polys, bones, weights) = crate::cage::canonical_female_cage_topology();
            Self::from_topology(nv, &polys, &bones, &weights)
        })
    }

    /// Precomputes the exact level-1 Catmull-Clark sparse CSR stencil from `cage`.
    #[must_use]
    pub fn from_cage(cage: &BaseCage) -> Self {
        Self::from_topology(
            cage.rest_positions.len(),
            &cage.polys,
            &cage.bones,
            &cage.weights,
        )
    }

    /// Precomputes the exact level-1 Catmull-Clark sparse CSR stencil from raw cage topology.
    #[must_use]
    pub fn from_topology(
        nv: usize,
        in_polys: &[Vec<u32>],
        in_bones: &[[u8; 4]],
        in_weights: &[[f32; 4]],
    ) -> Self {
        let nf = in_polys.len();

        let mut face_ptr = Vec::with_capacity(nf + 1);
        face_ptr.push(0);
        let mut face_verts = Vec::with_capacity(nf * 4);
        let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(nf * 2);
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

        for (fi, f) in in_polys.iter().enumerate() {
            let m = f.len();
            for i in 0..m {
                let v = f[i];
                face_verts.push(v);
                vert_faces[v as usize].push(fi);
                edge_faces
                    .entry(edge_key(v, f[(i + 1) % m]))
                    .or_default()
                    .push(fi);
            }
            face_ptr.push(face_verts.len());
        }

        let mut edges: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
        edges.sort_unstable();
        let ne = edges.len();

        let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
        let mut edge_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(ne);
        let mut edge_verts = Vec::with_capacity(ne);
        let fp_base = nv as u32;
        let ep_base = (nv + nf) as u32;

        for (ei, &e) in edges.iter().enumerate() {
            let (a, b) = e;
            vert_edges[a as usize].push(e);
            vert_edges[b as usize].push(e);
            edge_idx.insert(e, ep_base + ei as u32);
            edge_verts.push([a, b]);
        }

        let out_verts = nv + nf + ne;
        let mut row_ptr = Vec::with_capacity(out_verts + 1);
        row_ptr.push(0);
        // Expected nnz: ~9 per vertex + ~4 per face + ~6 per edge.
        let est_nnz = nv * 9 + nf * 4 + ne * 6;
        let mut col_idx = Vec::with_capacity(est_nnz);
        let mut weights = Vec::with_capacity(est_nnz);
        let mut terms: Vec<(u32, f64)> = Vec::with_capacity(64);

        // Rows 0..nv: smoothed original vertices.
        for v in 0..nv {
            let inc_f = &vert_faces[v];
            let inc_e = &vert_edges[v];
            let n = inc_f.len();
            let bnd_nbrs: Vec<u32> = inc_e
                .iter()
                .filter(|e| edge_faces[e].len() == 1)
                .map(|&(a, b)| if a as usize == v { b } else { a })
                .collect();

            if !bnd_nbrs.is_empty() {
                if bnd_nbrs.len() == 2 {
                    terms.push((bnd_nbrs[0], 1.0 / 8.0));
                    terms.push((v as u32, 6.0 / 8.0));
                    terms.push((bnd_nbrs[1], 1.0 / 8.0));
                } else {
                    terms.push((v as u32, 1.0));
                }
            } else if n >= 3 && inc_e.len() == n {
                let nf_f = n as f64;
                let inv_n2 = 1.0 / (nf_f * nf_f);
                // (f_avg + 2 * r_avg + (n - 3) * p) / n
                terms.push((v as u32, (nf_f - 3.0) / nf_f));
                for &fi in inc_f {
                    let f = &in_polys[fi];
                    let w_f = inv_n2 / f.len() as f64;
                    for &u in f {
                        terms.push((u, w_f));
                    }
                }
                for &(a, b) in inc_e {
                    // 2 / n * (1 / n) * 0.5 = 1 / n^2
                    terms.push((a, inv_n2));
                    terms.push((b, inv_n2));
                }
            } else {
                terms.push((v as u32, 1.0));
            }
            push_merged_row(&mut row_ptr, &mut col_idx, &mut weights, &mut terms);
        }

        // Rows nv..nv+nf: face points (simple vertex centroid).
        for f in in_polys {
            if !f.is_empty() {
                let w_f = 1.0 / f.len() as f64;
                for &u in f {
                    terms.push((u, w_f));
                }
            }
            push_merged_row(&mut row_ptr, &mut col_idx, &mut weights, &mut terms);
        }

        // Rows nv+nf..out_verts: edge points in sorted edge order.
        for &e in &edges {
            let (a, b) = e;
            let inc = &edge_faces[&e];
            if inc.len() == 2 {
                terms.push((a, 0.25));
                terms.push((b, 0.25));
                for &fi in inc {
                    let f = &in_polys[fi];
                    let w_f = 0.25 / f.len() as f64;
                    for &u in f {
                        terms.push((u, w_f));
                    }
                }
            } else {
                terms.push((a, 0.5));
                terms.push((b, 0.5));
            }
            push_merged_row(&mut row_ptr, &mut col_idx, &mut weights, &mut terms);
        }

        // Output quad polygons and triangulation matching `subdivide_catmull_clark` + `triangulate_polys`.
        let mut polys = Vec::with_capacity(face_verts.len());
        let mut triangles = Vec::with_capacity(face_verts.len() * 6);
        for (fi, f) in in_polys.iter().enumerate() {
            let m = f.len();
            let fp = fp_base + fi as u32;
            for i in 0..m {
                let v = f[i];
                let e_next = edge_idx[&edge_key(v, f[(i + 1) % m])];
                let e_prev = edge_idx[&edge_key(f[(i + m - 1) % m], v)];
                polys.push(vec![v, e_next, fp, e_prev]);
                triangles.extend_from_slice(&[v, e_next, fp, v, fp, e_prev]);
            }
        }

        // Precomputed subdivided skinning (original -> face averages -> sorted edge averages),
        // matching `subdivide_catmull_clark` vertex-for-vertex.
        let mut bones = Vec::with_capacity(out_verts);
        let mut skin_weights = Vec::with_capacity(out_verts);
        bones.extend_from_slice(in_bones);
        skin_weights.extend_from_slice(in_weights);
        let mut sk: Vec<([u8; 4], [f32; 4])> = Vec::with_capacity(8);
        for f in in_polys {
            sk.clear();
            for &v in f {
                sk.push((in_bones[v as usize], in_weights[v as usize]));
            }
            let (fb, fw) = avg_skin(&sk);
            bones.push(fb);
            skin_weights.push(fw);
        }
        for &[a, b] in &edge_verts {
            let (eb, ew) = avg_skin(&[
                (in_bones[a as usize], in_weights[a as usize]),
                (in_bones[b as usize], in_weights[b as usize]),
            ]);
            bones.push(eb);
            skin_weights.push(ew);
        }

        Self {
            row_ptr,
            col_idx,
            weights,
            in_verts: nv,
            out_verts,
            polys,
            triangles,
            bones,
            skin_weights,
            in_faces: nf,
            face_ptr,
            face_verts,
            edge_verts,
        }
    }

    /// Number of input control-cage faces baked into this stencil.
    #[inline]
    #[must_use]
    pub fn in_faces(&self) -> usize {
        self.in_faces
    }

    /// Panic-free checked variant of [`Self::apply_positions`].
    pub fn try_apply_positions(
        &self,
        in_pos: &[Vec3],
        out_pos: &mut Vec<Vec3>,
    ) -> Result<(), String> {
        if in_pos.len() != self.in_verts {
            return Err(format!(
                "FastSubdStencil::apply_positions expected {} input vertices, got {}",
                self.in_verts,
                in_pos.len()
            ));
        }
        out_pos.resize(self.out_verts, Vec3::ZERO);

        let mut start = self.row_ptr[0];
        for (dst, &end) in out_pos.iter_mut().zip(&self.row_ptr[1..]) {
            let cols = &self.col_idx[start..end];
            let ws = &self.weights[start..end];
            let mut acc = Vec3::ZERO;
            for (&c, &w) in cols.iter().zip(ws) {
                acc += in_pos[c as usize] * w;
            }
            *dst = acc;
            start = end;
        }
        Ok(())
    }

    /// Evaluates the exact level-1 Catmull-Clark subdivided positions into `out_pos`.
    ///
    /// Performs zero heap allocations when `out_pos.capacity() >= self.out_verts`.
    pub fn apply_positions(&self, in_pos: &[Vec3], out_pos: &mut Vec<Vec3>) {
        self.try_apply_positions(in_pos, out_pos)
            .expect("FastSubdStencil::apply_positions input length mismatch");
    }

    /// Panic-free checked variant of [`Self::apply_uvs`].
    pub fn try_apply_uvs(
        &self,
        in_uv: &[[f32; 2]],
        out_uv: &mut Vec<[f32; 2]>,
    ) -> Result<(), String> {
        if in_uv.len() != self.in_verts {
            return Err(format!(
                "FastSubdStencil::apply_uvs expected {} input UVs, got {}",
                self.in_verts,
                in_uv.len()
            ));
        }
        out_uv.resize(self.out_verts, [0.0, 0.0]);

        let nv = self.in_verts;
        let nf = self.in_faces;

        // Original vertices keep their exact input UVs.
        out_uv[..nv].copy_from_slice(in_uv);

        // Face points average their polygon corner UVs.
        let mut f_start = self.face_ptr[0];
        for (dst, &f_end) in out_uv[nv..nv + nf].iter_mut().zip(&self.face_ptr[1..]) {
            let verts = &self.face_verts[f_start..f_end];
            if verts.is_empty() {
                *dst = [0.0, 0.0];
            } else {
                let mut su = 0.0f32;
                let mut sv = 0.0f32;
                for &v in verts {
                    let uv = in_uv[v as usize];
                    su += uv[0];
                    sv += uv[1];
                }
                let inv_m = 1.0 / verts.len() as f32;
                *dst = [su * inv_m, sv * inv_m];
            }
            f_start = f_end;
        }

        // Edge points use exact edge midpoints.
        for (dst, &[a, b]) in out_uv[nv + nf..].iter_mut().zip(&self.edge_verts) {
            let ua = in_uv[a as usize];
            let ub = in_uv[b as usize];
            *dst = [0.5 * (ua[0] + ub[0]), 0.5 * (ua[1] + ub[1])];
        }
        Ok(())
    }

    /// Evaluates the exact level-1 subdivided UVs into `out_uv`, matching
    /// `subdivide_catmull_clark` (original UVs preserved, face UVs averaged,
    /// edge UVs linearly midpointed).
    ///
    /// Performs zero heap allocations when `out_uv.capacity() >= self.out_verts`.
    pub fn apply_uvs(&self, in_uv: &[[f32; 2]], out_uv: &mut Vec<[f32; 2]>) {
        self.try_apply_uvs(in_uv, out_uv)
            .expect("FastSubdStencil::apply_uvs input length mismatch");
    }
}
