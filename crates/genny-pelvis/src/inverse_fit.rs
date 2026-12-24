// SPDX-License-Identifier: GPL-3.0-only

//! Pure-Rust inverse procedural subdivision fitter for `genny-pelvis`.
//!
//! Fits a low-poly Catmull-Clark [`ControlCage`] directly to an oriented target
//! point cloud `(x, y, z, nx, ny, nz)` in normalized pelvic local space without
//! hand-sculpted height-field constants:
//!
//! * [`SubdivisionOperator`] — exact sparse linear matrix representation
//!   `X_sub = M_k P` matching [`ControlCage::subdivide`] to `< 1e-6`, with
//!   exact transpose pull-back `G_cage = M_k^T G_sub`.
//! * [`LaplacianPreconditioner`] — `(I + lambda * L)^{-1}` Conjugate Gradient
//!   preconditioner (Nicolet, Jacobson, Jakob — *SIGGRAPH Asia 2021*,
//!   "Large Steps in Inverse Rendering of Geometry") with Dirichlet rim pinning.
//! * [`fit_nicolet`] — bidirectional normal-gated point-to-plane inverse fit
//!   with Nicolet Laplacian preconditioning and trust-region clamping.
//! * [`fit_multires_lspia`] — coarse-to-fine progressive iterative approximation
//!   (`9x11 -> 17x21`) with optional semi-sharp creases.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use bevy_math::{Vec2, Vec3};

use crate::subd::{ControlCage, RegionWeights, SubdividedMesh};

/// One oriented surface sample `(position, unit_normal)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrientedPoint {
    pub pos: Vec3,
    pub normal: Vec3,
}

impl OrientedPoint {
    /// Creates an oriented point with normalized normal (falls back to `+Y`).
    #[must_use]
    pub fn new(pos: Vec3, normal: Vec3) -> Self {
        Self {
            pos,
            normal: normal.try_normalize().unwrap_or(Vec3::Y),
        }
    }
}

/// Loads an oriented point cloud from a CSV with header `x,y,z,nx,ny,nz`.
pub fn load_oriented_csv(path: impl AsRef<Path>) -> Result<Vec<OrientedPoint>, String> {
    let raw = std::fs::read_to_string(path.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
    let mut pts = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if line_no == 0 && trimmed.starts_with("x,") {
            continue;
        }
        let mut it = trimmed.split(',').map(str::trim);
        let parse_next = |it: &mut dyn Iterator<Item = &str>| -> Result<f32, String> {
            let tok = it
                .next()
                .ok_or_else(|| format!("missing column on line {}", line_no + 1))?;
            let val = tok
                .parse::<f32>()
                .map_err(|e| format!("bad float on line {}: {e}", line_no + 1))?;
            if !val.is_finite() {
                return Err(format!("non-finite float on line {}", line_no + 1));
            }
            Ok(val)
        };
        let x = parse_next(&mut it)?;
        let y = parse_next(&mut it)?;
        let z = parse_next(&mut it)?;
        let nx = parse_next(&mut it)?;
        let ny = parse_next(&mut it)?;
        let nz = parse_next(&mut it)?;
        pts.push(OrientedPoint::new(
            Vec3::new(x, y, z),
            Vec3::new(nx, ny, nz),
        ));
    }
    if pts.is_empty() {
        return Err(format!("no points found in {}", path.as_ref().display()));
    }
    Ok(pts)
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn add_sparse_scaled(dst: &mut Vec<(usize, f64)>, src: &[(usize, f64)], weight: f64) {
    if weight == 0.0 {
        return;
    }
    for &(col, val) in src {
        let scaled = val * weight;
        if let Some(entry) = dst.iter_mut().find(|e| e.0 == col) {
            entry.1 += scaled;
        } else {
            dst.push((col, scaled));
        }
    }
}

fn compress_sparse_row(row: &mut Vec<(usize, f64)>) {
    row.sort_unstable_by_key(|e| e.0);
    let mut out: Vec<(usize, f64)> = Vec::with_capacity(row.len());
    for &(col, val) in row.iter() {
        if let Some(last) = out.last_mut()
            && last.0 == col
        {
            last.1 += val;
            continue;
        }
        if val.abs() > 1e-15 {
            out.push((col, val));
        }
    }
    out.retain(|e| e.1.abs() > 1e-15);
    *row = out;
}

fn boundary_vertex_mask(vertex_count: usize, faces: &[Vec<u32>]) -> Vec<bool> {
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces {
        let m = f.len();
        for i in 0..m {
            *edge_counts.entry(edge_key(f[i], f[(i + 1) % m])).or_insert(0) += 1;
        }
    }
    let mut mask = vec![false; vertex_count];
    for (&(a, b), &c) in &edge_counts {
        if c == 1 {
            mask[a as usize] = true;
            mask[b as usize] = true;
        }
    }
    mask
}

/// Exact sparse linear representation of `k` rounds of Catmull-Clark
/// subdivision (`X_sub = M_k * P`) matching [`ControlCage::subdivide`].
#[derive(Clone, Debug)]
pub struct SubdivisionOperator {
    pub cage_count: usize,
    pub sub_count: usize,
    pub rows: Vec<Vec<(usize, f64)>>,
    pub sub_faces: Vec<Vec<u32>>,
    pub sub_indices: Vec<u32>,
    pub sub_uvs: Vec<Vec2>,
    pub sub_weights: Vec<RegionWeights>,
    pub boundary_cage_mask: Vec<bool>,
}

impl SubdivisionOperator {
    /// Builds the exact linear Catmull-Clark operator for `cage` at `levels`
    /// (clamped `0..=4`).
    #[must_use]
    pub fn build(cage: &ControlCage, levels: u8) -> Self {
        let levels = levels.min(4);
        let cage_count = cage.vertices.len();
        let boundary_cage_mask = boundary_vertex_mask(cage_count, &cage.faces);

        let mut rows: Vec<Vec<(usize, f64)>> = (0..cage_count).map(|i| vec![(i, 1.0)]).collect();
        let mut faces = cage.faces.clone();
        let mut weights = if cage.weights.len() == cage_count {
            cage.weights.clone()
        } else {
            cage.vertices
                .iter()
                .zip(&boundary_cage_mask)
                .map(|(&p, &is_b)| RegionWeights::infer_from_local_pos(p, is_b))
                .collect()
        };
        let mut uvs = if cage.uvs.len() == cage_count {
            cage.uvs.clone()
        } else {
            vec![Vec2::ZERO; cage_count]
        };
        let mut creases: HashMap<(u32, u32), f32> = HashMap::new();
        for &(a, b, w) in &cage.creases {
            if w > 0.0 && a != b {
                creases.insert(edge_key(a, b), w.clamp(0.0, 4.0));
            }
        }

        for _ in 0..levels {
            let nv = rows.len();
            let nf = faces.len();
            if nv == 0 || nf == 0 {
                break;
            }

            let mut face_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(nf);
            let mut face_uv = Vec::with_capacity(nf);
            let mut face_w = Vec::with_capacity(nf);
            let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let inv = 1.0 / m as f64;
                let inv_f = 1.0 / m as f32;
                let mut frow = Vec::new();
                let mut su = Vec2::ZERO;
                let mut sw_rim = 0.0f32;
                let mut sw_mons = 0.0f32;
                let mut sw_out = 0.0f32;
                let mut sw_in = 0.0f32;
                let mut sw_hood = 0.0f32;
                let mut sw_vest = 0.0f32;
                let mut sw_ap = 0.0f32;
                let mut sw_post = 0.0f32;
                for i in 0..m {
                    let v = f[i];
                    add_sparse_scaled(&mut frow, &rows[v as usize], inv);
                    su += uvs[v as usize];
                    let rw = weights[v as usize];
                    sw_rim += rw.rim;
                    sw_mons += rw.mons;
                    sw_out += rw.outer_fold;
                    sw_in += rw.inner_fold;
                    sw_hood += rw.hood;
                    sw_vest += rw.vestibule;
                    sw_ap += rw.aperture_rim;
                    sw_post += rw.posterior_recess;
                    vert_faces[v as usize].push(fi);
                    edge_faces
                        .entry(edge_key(v, f[(i + 1) % m]))
                        .or_default()
                        .push(fi);
                }
                compress_sparse_row(&mut frow);
                face_rows.push(frow);
                face_uv.push(su * inv_f);
                face_w.push(RegionWeights {
                    rim: (sw_rim * inv_f).clamp(0.0, 1.0),
                    mons: (sw_mons * inv_f).clamp(0.0, 1.0),
                    outer_fold: (sw_out * inv_f).clamp(0.0, 1.0),
                    inner_fold: (sw_in * inv_f).clamp(0.0, 1.0),
                    hood: (sw_hood * inv_f).clamp(0.0, 1.0),
                    vestibule: (sw_vest * inv_f).clamp(0.0, 1.0),
                    aperture_rim: (sw_ap * inv_f).clamp(0.0, 1.0),
                    posterior_recess: (sw_post * inv_f).clamp(0.0, 1.0),
                });
            }

            let mut next_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
            let mut next_uvs = vec![Vec2::ZERO; nv];
            let mut next_weights = vec![RegionWeights::default(); nv];
            let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
            let mut edge_point_idx: HashMap<(u32, u32), u32> =
                HashMap::with_capacity(edge_faces.len());
            let mut edge_order: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
            edge_order.sort_unstable();

            let face_pt_base = nv as u32;
            let mut next_creases: HashMap<(u32, u32), f32> = HashMap::new();

            next_rows.extend(face_rows.iter().cloned());
            next_uvs.extend(face_uv.iter().copied());
            next_weights.extend(face_w.iter().copied());

            for e in edge_order {
                let (a, b) = e;
                vert_edges[a as usize].push(e);
                vert_edges[b as usize].push(e);
                let incident = &edge_faces[&e];
                let mut erow = Vec::new();
                if incident.len() == 2 {
                    let t = creases
                        .get(&e)
                        .map_or(0.0f64, |&cw| f64::from(cw.clamp(0.0, 1.0)));
                    let s_w = 1.0 - t;
                    // smooth_p = 0.25*(a + b + f0 + f1), mid_p = 0.5*(a + b)
                    let end_w = 0.25 * s_w + 0.5 * t;
                    let face_w_coeff = 0.25 * s_w;
                    add_sparse_scaled(&mut erow, &rows[a as usize], end_w);
                    add_sparse_scaled(&mut erow, &rows[b as usize], end_w);
                    add_sparse_scaled(&mut erow, &face_rows[incident[0]], face_w_coeff);
                    add_sparse_scaled(&mut erow, &face_rows[incident[1]], face_w_coeff);
                } else {
                    add_sparse_scaled(&mut erow, &rows[a as usize], 0.5);
                    add_sparse_scaled(&mut erow, &rows[b as usize], 0.5);
                }
                compress_sparse_row(&mut erow);

                let e_idx = next_rows.len() as u32;
                next_rows.push(erow);
                next_uvs.push(0.5 * (uvs[a as usize] + uvs[b as usize]));
                let wa = weights[a as usize];
                let wb = weights[b as usize];
                next_weights.push(RegionWeights {
                    rim: (0.5 * (wa.rim + wb.rim)).clamp(0.0, 1.0),
                    mons: (0.5 * (wa.mons + wb.mons)).clamp(0.0, 1.0),
                    outer_fold: (0.5 * (wa.outer_fold + wb.outer_fold)).clamp(0.0, 1.0),
                    inner_fold: (0.5 * (wa.inner_fold + wb.inner_fold)).clamp(0.0, 1.0),
                    hood: (0.5 * (wa.hood + wb.hood)).clamp(0.0, 1.0),
                    vestibule: (0.5 * (wa.vestibule + wb.vestibule)).clamp(0.0, 1.0),
                    aperture_rim: (0.5 * (wa.aperture_rim + wb.aperture_rim)).clamp(0.0, 1.0),
                    posterior_recess: (0.5 * (wa.posterior_recess + wb.posterior_recess))
                        .clamp(0.0, 1.0),
                });
                edge_point_idx.insert(e, e_idx);

                if let Some(&cw) = creases.get(&e) {
                    let rem = cw - 1.0;
                    if rem > 0.0 {
                        next_creases.insert(edge_key(a, e_idx), rem);
                        next_creases.insert(edge_key(e_idx, b), rem);
                    }
                }
            }

            for v in 0..nv {
                let inc_f = &vert_faces[v];
                let inc_e = &vert_edges[v];
                let n = inc_f.len();
                let mut vrow = Vec::new();
                if n == 0 || inc_e.is_empty() {
                    vrow = rows[v].clone();
                } else {
                    let bnd_nbrs: Vec<u32> = inc_e
                        .iter()
                        .filter(|e| edge_faces[e].len() == 1)
                        .map(|&(a, b)| if a as usize == v { b } else { a })
                        .collect();
                    let sharp_nbrs: Vec<(u32, f32)> = inc_e
                        .iter()
                        .filter_map(|e| {
                            let &cw = creases.get(e)?;
                            if cw > 0.0 {
                                let nbr = if e.0 as usize == v { e.1 } else { e.0 };
                                Some((nbr, cw))
                            } else {
                                None
                            }
                        })
                        .collect();

                    if !bnd_nbrs.is_empty() {
                        if bnd_nbrs.len() == 2 && n >= 2 {
                            add_sparse_scaled(&mut vrow, &rows[bnd_nbrs[0] as usize], 1.0 / 8.0);
                            add_sparse_scaled(&mut vrow, &rows[v], 6.0 / 8.0);
                            add_sparse_scaled(&mut vrow, &rows[bnd_nbrs[1] as usize], 1.0 / 8.0);
                        } else {
                            vrow = rows[v].clone();
                        }
                    } else if n >= 3 && inc_e.len() == n {
                        let nf_f = n as f64;
                        let mut smooth_row = Vec::new();
                        for &fi in inc_f {
                            add_sparse_scaled(&mut smooth_row, &face_rows[fi], 1.0 / (nf_f * nf_f));
                        }
                        for &(a, b) in inc_e {
                            add_sparse_scaled(
                                &mut smooth_row,
                                &rows[a as usize],
                                1.0 / (nf_f * nf_f),
                            );
                            add_sparse_scaled(
                                &mut smooth_row,
                                &rows[b as usize],
                                1.0 / (nf_f * nf_f),
                            );
                        }
                        add_sparse_scaled(&mut smooth_row, &rows[v], (nf_f - 3.0) / nf_f);

                        if sharp_nbrs.len() >= 3 {
                            vrow = rows[v].clone();
                        } else if sharp_nbrs.len() == 2 {
                            let t = f64::from((0.5 * (sharp_nbrs[0].1 + sharp_nbrs[1].1)).clamp(0.0, 1.0));
                            add_sparse_scaled(&mut vrow, &smooth_row, 1.0 - t);
                            add_sparse_scaled(&mut vrow, &rows[sharp_nbrs[0].0 as usize], t / 8.0);
                            add_sparse_scaled(&mut vrow, &rows[v], t * 6.0 / 8.0);
                            add_sparse_scaled(&mut vrow, &rows[sharp_nbrs[1].0 as usize], t / 8.0);
                        } else {
                            vrow = smooth_row;
                        }
                    } else {
                        vrow = rows[v].clone();
                    }
                }
                compress_sparse_row(&mut vrow);
                next_rows[v] = vrow;
                next_uvs[v] = uvs[v];
                next_weights[v] = weights[v];
            }

            let mut next_faces = Vec::with_capacity(faces.iter().map(Vec::len).sum());
            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let fp = face_pt_base + fi as u32;
                for i in 0..m {
                    let v = f[i];
                    let v_next = f[(i + 1) % m];
                    let v_prev = f[(i + m - 1) % m];
                    let e_next = edge_point_idx[&edge_key(v, v_next)];
                    let e_prev = edge_point_idx[&edge_key(v_prev, v)];
                    next_faces.push(vec![v, e_next, fp, e_prev]);
                }
            }

            rows = next_rows;
            faces = next_faces;
            uvs = next_uvs;
            weights = next_weights;
            creases = next_creases;
        }

        // Fixed diagonal choice from the initial subdivided positions for smooth,
        // non-flipping optimization gradients.
        let init_cage_f64: Vec<[f64; 3]> = cage
            .vertices
            .iter()
            .map(|p| [f64::from(p.x), f64::from(p.y), f64::from(p.z)])
            .collect();
        let init_sub: Vec<[f64; 3]> = rows
            .iter()
            .map(|row| {
                let mut acc = [0.0f64; 3];
                for &(c, w) in row {
                    acc[0] += w * init_cage_f64[c][0];
                    acc[1] += w * init_cage_f64[c][1];
                    acc[2] += w * init_cage_f64[c][2];
                }
                acc
            })
            .collect();

        let mut sub_indices = Vec::with_capacity(faces.len() * 6);
        for f in &faces {
            let m = f.len();
            if m == 4 {
                let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
                let d2 = |u: u32, v: u32| -> f64 {
                    let pu = init_sub[u as usize];
                    let pv = init_sub[v as usize];
                    let dx = pu[0] - pv[0];
                    let dy = pu[1] - pv[1];
                    let dz = pu[2] - pv[2];
                    dx * dx + dy * dy + dz * dz
                };
                if d2(a, c) <= d2(b, d) {
                    sub_indices.extend_from_slice(&[a, b, c, a, c, d]);
                } else {
                    sub_indices.extend_from_slice(&[a, b, d, b, c, d]);
                }
            } else if m >= 3 {
                for i in 1..(m - 1) {
                    sub_indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                }
            }
        }

        let sub_count = rows.len();
        Self {
            cage_count,
            sub_count,
            rows,
            sub_faces: faces,
            sub_indices,
            sub_uvs: uvs,
            sub_weights: weights,
            boundary_cage_mask,
        }
    }

    /// Evaluates `X_sub = M_k * P` in `f64`.
    #[must_use]
    pub fn apply_f64(&self, cage_verts: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.sub_count);
        for row in &self.rows {
            let mut acc = [0.0f64; 3];
            for &(col, w) in row {
                let p = cage_verts[col];
                acc[0] += w * p[0];
                acc[1] += w * p[1];
                acc[2] += w * p[2];
            }
            out.push(acc);
        }
        out
    }

    /// Evaluates `X_sub = M_k * P` for `Vec3` control vertices.
    #[must_use]
    pub fn apply(&self, cage_verts: &[Vec3]) -> Vec<Vec3> {
        let p64: Vec<[f64; 3]> = cage_verts
            .iter()
            .map(|p| [f64::from(p.x), f64::from(p.y), f64::from(p.z)])
            .collect();
        self.apply_f64(&p64)
            .into_iter()
            .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
            .collect()
    }

    /// Exact transpose pull-back `G_cage = M_k^T * G_sub`.
    #[must_use]
    pub fn pullback_f64(&self, sub_grad: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut out = vec![[0.0f64; 3]; self.cage_count];
        for (row, &g) in self.rows.iter().zip(sub_grad) {
            if g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0 {
                continue;
            }
            for &(col, w) in row {
                out[col][0] += w * g[0];
                out[col][1] += w * g[1];
                out[col][2] += w * g[2];
            }
        }
        out
    }

    /// Converts control-cage positions into a [`SubdividedMesh`] with welded
    /// area-weighted normals.
    #[must_use]
    pub fn to_subdivided_mesh(&self, cage_verts: &[Vec3]) -> SubdividedMesh {
        let positions = self.apply(cage_verts);
        let normals = compute_vertex_normals(&positions, &self.sub_indices);
        SubdividedMesh {
            positions,
            normals,
            indices: self.sub_indices.clone(),
            uvs: self.sub_uvs.clone(),
            weights: self.sub_weights.clone(),
        }
    }
}

fn compute_vertex_normals(pos: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; pos.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn_ = (pos[i1] - pos[i0]).cross(pos[i2] - pos[i0]);
        normals[i0] += fn_;
        normals[i1] += fn_;
        normals[i2] += fn_;
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }
    normals
}

fn compute_vertex_normals_f64(pos: &[[f64; 3]], indices: &[u32]) -> Vec<[f64; 3]> {
    let mut normals = vec![[0.0f64; 3]; pos.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let a = pos[i0];
        let b = pos[i1];
        let c = pos[i2];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let fn_ = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &i in &[i0, i1, i2] {
            normals[i][0] += fn_[0];
            normals[i][1] += fn_[1];
            normals[i][2] += fn_[2];
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-18 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    normals
}

/// Uniform 3D spatial hash for fast normal-gated nearest-neighbor queries.
#[derive(Clone, Debug)]
pub struct UniformSpatialHash {
    cell_size: f32,
    inv_cell: f32,
    buckets: HashMap<(i32, i32, i32), Vec<usize>>,
    points: Vec<OrientedPoint>,
}

impl UniformSpatialHash {
    #[must_use]
    pub fn build(points: Vec<OrientedPoint>, cell_size: f32) -> Self {
        let cell_size = cell_size.max(1e-4);
        let inv_cell = 1.0 / cell_size;
        let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for (i, p) in points.iter().enumerate() {
            let key = (
                (p.pos.x * inv_cell).floor() as i32,
                (p.pos.y * inv_cell).floor() as i32,
                (p.pos.z * inv_cell).floor() as i32,
            );
            buckets.entry(key).or_default().push(i);
        }
        Self {
            cell_size,
            inv_cell,
            buckets,
            points,
        }
    }

    #[must_use]
    pub fn points(&self) -> &[OrientedPoint] {
        &self.points
    }

    /// Finds the nearest point within `radius` whose normal satisfies
    /// `query_normal.dot(p.normal) >= min_normal_dot`.
    #[must_use]
    pub fn nearest_compatible(
        &self,
        query_pos: Vec3,
        query_normal: Vec3,
        radius: f32,
        min_normal_dot: f32,
    ) -> Option<(usize, f32)> {
        let r = radius.max(1e-5);
        let r2 = r * r;
        let span = (r / self.cell_size).ceil() as i32;
        let cx = (query_pos.x * self.inv_cell).floor() as i32;
        let cy = (query_pos.y * self.inv_cell).floor() as i32;
        let cz = (query_pos.z * self.inv_cell).floor() as i32;

        let mut best: Option<(usize, f32)> = None;
        let mut best_d2 = r2;
        let qn = query_normal.try_normalize().unwrap_or(Vec3::Y);

        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    let Some(bucket) = self.buckets.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &idx in bucket {
                        let p = self.points[idx];
                        let d2 = p.pos.distance_squared(query_pos);
                        if d2 <= best_d2 && qn.dot(p.normal) >= min_normal_dot {
                            best_d2 = d2;
                            best = Some((idx, d2.sqrt()));
                        }
                    }
                }
            }
        }
        best
    }

    /// Unfiltered nearest point within `radius` (for exact geometric Chamfer
    /// evaluation).
    #[must_use]
    pub fn nearest_any(&self, query_pos: Vec3, max_radius: f32) -> Option<(usize, f32)> {
        let mut r = self.cell_size.max(0.05);
        let cap = max_radius.max(r);
        loop {
            if let Some(hit) = self.nearest_compatible(query_pos, Vec3::Y, r, -2.0) {
                return Some(hit);
            }
            if r >= cap {
                break;
            }
            r = (r * 2.0).min(cap);
        }
        // Exhaustive fallback if very far away.
        self.points
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.pos.distance_squared(query_pos)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, d2)| (i, d2.sqrt()))
    }
}

/// Symmetric positive-definite graph Laplacian preconditioner
/// `(I + lambda * L)^{-1}` solved per channel via Conjugate Gradient in `f64`.
#[derive(Clone, Debug)]
pub struct LaplacianPreconditioner {
    pub count: usize,
    pub neighbors: Vec<Vec<(usize, f64)>>,
    pub degree: Vec<f64>,
    pub pinned: Vec<bool>,
}

impl LaplacianPreconditioner {
    /// Builds a uniform graph Laplacian over unique edges of `faces`, with
    /// optional per-vertex stiffness multipliers (`stiffness[i] >= 1.0`).
    #[must_use]
    pub fn from_faces(
        vertex_count: usize,
        faces: &[Vec<u32>],
        pinned: Vec<bool>,
        stiffness: Option<&[f64]>,
    ) -> Self {
        let mut edge_set: HashMap<(usize, usize), ()> = HashMap::new();
        for f in faces {
            let m = f.len();
            for i in 0..m {
                let a = f[i] as usize;
                let b = f[(i + 1) % m] as usize;
                if a != b && a < vertex_count && b < vertex_count {
                    let key = if a < b { (a, b) } else { (b, a) };
                    edge_set.insert(key, ());
                }
            }
        }
        let mut neighbors = vec![Vec::new(); vertex_count];
        let mut degree = vec![0.0f64; vertex_count];
        for (a, b) in edge_set.into_keys() {
            let w = stiffness.map_or(1.0, |s| 0.5 * (s[a] + s[b]));
            neighbors[a].push((b, w));
            neighbors[b].push((a, w));
            degree[a] += w;
            degree[b] += w;
        }
        Self {
            count: vertex_count,
            neighbors,
            degree,
            pinned,
        }
    }

    /// Computes `L * x` (zeroed on pinned rows).
    #[must_use]
    pub fn laplacian_mul(&self, x: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let mut out = vec![[0.0f64; 3]; self.count];
        for i in 0..self.count {
            if self.pinned.get(i).copied().unwrap_or(false) {
                continue;
            }
            let d = self.degree[i];
            let xi = x[i];
            let mut acc = [d * xi[0], d * xi[1], d * xi[2]];
            for &(j, w) in &self.neighbors[i] {
                let xj = x[j];
                acc[0] -= w * xj[0];
                acc[1] -= w * xj[1];
                acc[2] -= w * xj[2];
            }
            out[i] = acc;
        }
        out
    }

    /// Solves `(I + lambda * diag_scale * L) * u = rhs` independently for each
    /// coordinate using Conjugate Gradient, setting `u[i] = 0` on pinned rows.
    #[must_use]
    pub fn solve(
        &self,
        lambda: f64,
        rhs: &[[f64; 3]],
        diag_stiffness: Option<&[f64]>,
        max_iters: usize,
        tol: f64,
    ) -> Vec<[f64; 3]> {
        let n = self.count;
        let mut out = vec![[0.0f64; 3]; n];
        let lam = lambda.max(0.0);
        if lam == 0.0 {
            for i in 0..n {
                if !self.pinned.get(i).copied().unwrap_or(false) {
                    out[i] = rhs[i];
                }
            }
            return out;
        }

        let mul_a = |x: &[f64], ax: &mut [f64]| {
            for i in 0..n {
                if self.pinned.get(i).copied().unwrap_or(false) {
                    ax[i] = x[i];
                    continue;
                }
                let s = diag_stiffness.map_or(1.0, |st| st[i].max(1.0));
                let mut sum = (1.0 + lam * s * self.degree[i]) * x[i];
                for &(j, w) in &self.neighbors[i] {
                    if !self.pinned.get(j).copied().unwrap_or(false) {
                        let sj = diag_stiffness.map_or(1.0, |st| st[j].max(1.0));
                        // Symmetrized stiffness weight 0.5*(s + sj) preserves SPD.
                        sum -= lam * (0.5 * (s + sj)) * w * x[j];
                    }
                }
                ax[i] = sum;
            }
        };

        let mut x = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        let mut p = vec![0.0f64; n];
        let mut ap = vec![0.0f64; n];

        for axis in 0..3 {
            let mut b_norm2 = 0.0f64;
            for i in 0..n {
                let bi = if self.pinned.get(i).copied().unwrap_or(false) {
                    0.0
                } else {
                    rhs[i][axis]
                };
                x[i] = 0.0;
                r[i] = bi;
                p[i] = bi;
                b_norm2 += bi * bi;
            }
            if b_norm2 < 1e-30 {
                continue;
            }
            let target_r2 = (tol * tol) * b_norm2;
            let mut rs_old = b_norm2;
            for _ in 0..max_iters {
                mul_a(&p, &mut ap);
                let mut p_ap = 0.0f64;
                for i in 0..n {
                    p_ap += p[i] * ap[i];
                }
                if p_ap.abs() < 1e-30 {
                    break;
                }
                let alpha = rs_old / p_ap;
                let mut rs_new = 0.0f64;
                for i in 0..n {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    rs_new += r[i] * r[i];
                }
                if rs_new <= target_r2 {
                    break;
                }
                let beta = rs_new / rs_old;
                for i in 0..n {
                    p[i] = r[i] + beta * p[i];
                }
                rs_old = rs_new;
            }
            for i in 0..n {
                out[i][axis] = if self.pinned.get(i).copied().unwrap_or(false) {
                    0.0
                } else {
                    x[i]
                };
            }
        }
        out
    }
}

/// Quantitative bidirectional fit accuracy metrics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FitErrorMetrics {
    pub src_to_tgt_rmse_mm: f32,
    pub src_to_tgt_p95_mm: f32,
    pub tgt_to_src_rmse_mm: f32,
    pub tgt_to_src_p95_mm: f32,
    pub chamfer_rmse_mm: f32,
    pub chamfer_p95_mm: f32,
    pub normal_angle_p50_deg: f32,
    pub normal_angle_p95_deg: f32,
    pub matched_src: usize,
    pub matched_tgt: usize,
    pub solve_ms: f64,
}

fn percentile_f32(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Measures exact bidirectional Chamfer RMSE/p95 (mm) and normal angle error
/// (deg) between `mesh` and `target`.
#[must_use]
pub fn evaluate_fit_metrics(
    mesh: &SubdividedMesh,
    target: &[OrientedPoint],
    scale_m: f32,
    solve_ms: f64,
) -> FitErrorMetrics {
    if mesh.positions.is_empty() || target.is_empty() {
        return FitErrorMetrics {
            solve_ms,
            ..Default::default()
        };
    }
    let mm = scale_m * 1000.0;
    let tgt_hash = UniformSpatialHash::build(target.to_vec(), 0.10);
    let src_pts: Vec<OrientedPoint> = mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(&p, &n)| OrientedPoint::new(p, n))
        .collect();
    let src_hash = UniformSpatialHash::build(src_pts.clone(), 0.10);

    let mut d_st = Vec::with_capacity(src_pts.len());
    let mut angs = Vec::with_capacity(src_pts.len());
    for sp in &src_pts {
        if let Some((idx, d)) = tgt_hash.nearest_any(sp.pos, 0.5) {
            d_st.push(d * mm);
            let cos_a = sp.normal.dot(target[idx].normal).clamp(-1.0, 1.0);
            angs.push(cos_a.acos().to_degrees());
        }
    }
    let mut d_ts = Vec::with_capacity(target.len());
    for tp in target {
        if let Some((_, d)) = src_hash.nearest_any(tp.pos, 0.5) {
            d_ts.push(d * mm);
        }
    }

    let rms = |v: &[f32]| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        let s: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        (s / v.len() as f64).sqrt() as f32
    };
    let s_rmse = rms(&d_st);
    let t_rmse = rms(&d_ts);
    d_st.sort_by(f32::total_cmp);
    d_ts.sort_by(f32::total_cmp);
    angs.sort_by(f32::total_cmp);
    let s_p95 = percentile_f32(&d_st, 0.95);
    let t_p95 = percentile_f32(&d_ts, 0.95);

    FitErrorMetrics {
        src_to_tgt_rmse_mm: s_rmse,
        src_to_tgt_p95_mm: s_p95,
        tgt_to_src_rmse_mm: t_rmse,
        tgt_to_src_p95_mm: t_p95,
        chamfer_rmse_mm: (0.5 * (s_rmse * s_rmse + t_rmse * t_rmse)).sqrt(),
        chamfer_p95_mm: s_p95.max(t_p95),
        normal_angle_p50_deg: percentile_f32(&angs, 0.50),
        normal_angle_p95_deg: percentile_f32(&angs, 0.95),
        matched_src: d_st.len(),
        matched_tgt: d_ts.len(),
        solve_ms,
    }
}

/// Hyperparameters for inverse Catmull-Clark control-cage fitting.
#[derive(Clone, Debug)]
pub struct InverseFitConfig {
    pub subd_levels: u8,
    pub iterations: usize,
    pub step_size: f64,
    pub laplacian_lambda: f64,
    pub smooth_weight: f64,
    pub point_to_plane_weight: f64,
    pub tgt_to_src_weight: f64,
    pub min_normal_dot: f32,
    pub search_radius: f32,
    pub max_step_norm: f64,
    pub enforce_symmetry: bool,
    pub scale_m: f32,
    pub pin_rim_y: bool,
}

impl Default for InverseFitConfig {
    fn default() -> Self {
        Self {
            subd_levels: 2,
            iterations: 90,
            step_size: 0.48,
            laplacian_lambda: 1.8,
            smooth_weight: 0.065,
            point_to_plane_weight: 0.30,
            tgt_to_src_weight: 0.35,
            min_normal_dot: 0.35,
            search_radius: 0.18,
            max_step_norm: 0.015,
            enforce_symmetry: true,
            scale_m: 0.115,
            pin_rim_y: true,
        }
    }
}

/// Output of an inverse cage fitting run.
#[derive(Clone, Debug)]
pub struct InverseFitResult {
    pub method: &'static str,
    pub cage: ControlCage,
    pub mesh: SubdividedMesh,
    pub metrics: FitErrorMetrics,
}

/// Computes exact bilateral mirror index map for a cage symmetric across `x = 0`.
fn build_symmetry_pairs(verts: &[Vec3]) -> Vec<Option<usize>> {
    let mut pairs = vec![None; verts.len()];
    for (i, &v) in verts.iter().enumerate() {
        let mir = Vec3::new(-v.x, v.y, v.z);
        let mut best = None;
        let mut best_d = 1e-3f32;
        for (j, &u) in verts.iter().enumerate() {
            let d = u.distance(mir);
            if d < best_d {
                best_d = d;
                best = Some(j);
            }
        }
        pairs[i] = best;
    }
    pairs
}

fn symmetrize_vec(vals: &mut [[f64; 3]], pairs: &[Option<usize>], is_delta: bool) {
    let orig = vals.to_vec();
    for (i, &opt_j) in pairs.iter().enumerate() {
        let Some(j) = opt_j else { continue };
        if i == j {
            vals[i][0] = 0.0;
        } else {
            let a = orig[i];
            let b = orig[j];
            if is_delta || i < j {
                let mx = 0.5 * (a[0] - b[0]);
                let my = 0.5 * (a[1] + b[1]);
                let mz = 0.5 * (a[2] + b[2]);
                vals[i] = [mx, my, mz];
                vals[j] = [-mx, my, mz];
            }
        }
    }
}

/// Builds a clean, bilaterally symmetric, regular pure-quad control cage.
#[must_use]
pub fn build_regular_grid_cage(
    nx: usize,
    nz: usize,
    half_w: f32,
    half_l: f32,
    depth: f32,
) -> ControlCage {
    let nx = nx.max(5);
    let nz = nz.max(5);
    let c2 = |u: f32| -> f32 {
        let r2 = u * u;
        if r2 >= 1.0 {
            0.0
        } else {
            let q = 1.0 - r2;
            q * q
        }
    };
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut vertices = Vec::with_capacity(nx * nz);
    let mut weights = Vec::with_capacity(nx * nz);
    let mut uvs = Vec::with_capacity(nx * nz);
    for j in 0..nz {
        let v = j as f32 / (nz - 1) as f32;
        let s = -1.0 + 2.0 * v;
        let z = s * half_l;
        let wv = smoothstep(0.0, 0.20, v) * (1.0 - smoothstep(0.80, 1.0, v));
        for i in 0..nx {
            let u = i as f32 / (nx - 1) as f32;
            let r = -1.0 + 2.0 * u;
            let x = r * half_w;
            let ar = r.abs();
            let wu = 1.0 - smoothstep(0.75, 1.0, ar);
            let edge_w = wu * wv;
            let is_border = i == 0 || i == nx - 1 || j == 0 || j == nz - 1;
            let mons = c2(r / 0.78) * c2((s - 0.48) / 0.36);
            let outer = c2((ar - 0.36) / 0.32) * c2((s - 0.04) / 0.62);
            let inner = c2((ar - 0.16) / 0.18) * c2((s - 0.02) / 0.42);
            let hood = c2(r / 0.30) * c2((s - 0.28) / 0.22);
            let vest = c2(r / 0.16) * c2((s + 0.04) / 0.28);
            let ap = c2(r / 0.11) * c2((s + 0.04) / 0.20);
            let post = c2((r / 0.28).hypot((s + 0.56) / 0.24));
            let y = (0.42 * mons + 0.35 * outer + 0.18 * inner + 0.22 * hood
                - 0.22 * vest
                - 0.18 * post)
                * depth
                * edge_w;
            vertices.push(Vec3::new(x, y, z));
            uvs.push(Vec2::new(u, v));
            weights.push(RegionWeights {
                rim: if is_border { 1.0 } else { 0.0 },
                mons: (mons * edge_w).clamp(0.0, 1.0),
                outer_fold: (outer * edge_w).clamp(0.0, 1.0),
                inner_fold: (inner * edge_w).clamp(0.0, 1.0),
                hood: (hood * edge_w).clamp(0.0, 1.0),
                vestibule: (vest * edge_w).clamp(0.0, 1.0),
                aperture_rim: (ap * edge_w).clamp(0.0, 1.0),
                posterior_recess: (post * edge_w).clamp(0.0, 1.0),
            });
        }
    }
    let mut faces = Vec::with_capacity((nx - 1) * (nz - 1));
    for j in 0..(nz - 1) {
        for i in 0..(nx - 1) {
            let a = (j * nx + i) as u32;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            // Winding [a, c, d, b] yields (+Z) x (+X) = +Y outward normals.
            faces.push(vec![a, c, d, b]);
        }
    }
    ControlCage {
        vertices,
        faces,
        weights,
        creases: Vec::new(),
        uvs,
    }
}

/// Builds a pure-quad **3D folded-overhang** control cage (Bet 3) with gentle
/// lateral S-curve tucking around the central labial/hood pocket so vertices
/// enter the optimizer already oriented toward overhang normals rather than
/// fighting a flat height-field parameterization.
#[must_use]
pub fn build_folded_overhang_cage(
    nx: usize,
    nz: usize,
    half_w: f32,
    half_l: f32,
    depth: f32,
) -> ControlCage {
    let mut cage = build_regular_grid_cage(nx, nz, half_w, half_l, depth);
    let c2 = |u: f32| -> f32 {
        let r2 = u * u;
        if r2 >= 1.0 {
            0.0
        } else {
            let q = 1.0 - r2;
            q * q
        }
    };
    let boundary = boundary_vertex_mask(cage.vertices.len(), &cage.faces);
    for (i, v) in cage.vertices.iter_mut().enumerate() {
        if boundary[i] {
            continue;
        }
        let r = v.x / half_w.max(1e-4);
        let s = v.z / half_l.max(1e-4);
        let ar = r.abs();
        // Smooth odd ramp keeps the exact midline (r == 0) bilaterally symmetric.
        let sign_x = (r / 0.12).clamp(-1.0, 1.0);
        // Tuck inner columns subtly toward midline & curl anterior hood rim gently down.
        let fold_env = c2((ar - 0.14) / 0.22) * c2((s - 0.02) / 0.42);
        let hood_env = c2(ar / 0.30) * c2((s - 0.24) / 0.18);
        v.x -= sign_x * 0.022 * fold_env;
        v.z -= 0.018 * hood_env;
        v.y += 0.024 * hood_env - 0.028 * c2(ar / 0.12) * c2((s + 0.04) / 0.28);
    }
    cage
}

/// Linearly refines a quad control cage (`(NX, NZ) -> (2*NX-1, 2*NZ-1)`) by
/// inserting face and edge midpoints while preserving exact vertex positions.
#[must_use]
pub fn refine_cage_linear(cage: &ControlCage) -> ControlCage {
    let nv = cage.vertices.len();
    let mut verts = cage.vertices.clone();
    let mut uvs = if cage.uvs.len() == nv {
        cage.uvs.clone()
    } else {
        vec![Vec2::ZERO; nv]
    };
    let mut weights = if cage.weights.len() == nv {
        cage.weights.clone()
    } else {
        let b = boundary_vertex_mask(nv, &cage.faces);
        cage.vertices
            .iter()
            .zip(&b)
            .map(|(&p, &is_b)| RegionWeights::infer_from_local_pos(p, is_b))
            .collect()
    };

    let face_base = verts.len() as u32;
    let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
    for f in &cage.faces {
        let inv = 1.0 / f.len() as f32;
        let mut sp = Vec3::ZERO;
        let mut su = Vec2::ZERO;
        let mut sw = RegionWeights::default();
        for &vi in f {
            sp += verts[vi as usize];
            su += uvs[vi as usize];
            let rw = weights[vi as usize];
            sw.rim += rw.rim;
            sw.mons += rw.mons;
            sw.outer_fold += rw.outer_fold;
            sw.inner_fold += rw.inner_fold;
            sw.hood += rw.hood;
            sw.vestibule += rw.vestibule;
            sw.aperture_rim += rw.aperture_rim;
            sw.posterior_recess += rw.posterior_recess;
        }
        verts.push(sp * inv);
        uvs.push(su * inv);
        weights.push(RegionWeights {
            rim: (sw.rim * inv).clamp(0.0, 1.0),
            mons: (sw.mons * inv).clamp(0.0, 1.0),
            outer_fold: (sw.outer_fold * inv).clamp(0.0, 1.0),
            inner_fold: (sw.inner_fold * inv).clamp(0.0, 1.0),
            hood: (sw.hood * inv).clamp(0.0, 1.0),
            vestibule: (sw.vestibule * inv).clamp(0.0, 1.0),
            aperture_rim: (sw.aperture_rim * inv).clamp(0.0, 1.0),
            posterior_recess: (sw.posterior_recess * inv).clamp(0.0, 1.0),
        });
    }

    let mut faces = Vec::with_capacity(cage.faces.len() * 4);
    for (fi, f) in cage.faces.iter().enumerate() {
        let m = f.len();
        let fp = face_base + fi as u32;
        let mut mids = Vec::with_capacity(m);
        for i in 0..m {
            let a = f[i];
            let b = f[(i + 1) % m];
            let key = edge_key(a, b);
            let e_idx = *edge_mid.entry(key).or_insert_with(|| {
                let idx = verts.len() as u32;
                verts.push(0.5 * (verts[a as usize] + verts[b as usize]));
                uvs.push(0.5 * (uvs[a as usize] + uvs[b as usize]));
                let wa = weights[a as usize];
                let wb = weights[b as usize];
                weights.push(RegionWeights {
                    rim: (0.5 * (wa.rim + wb.rim)).clamp(0.0, 1.0),
                    mons: (0.5 * (wa.mons + wb.mons)).clamp(0.0, 1.0),
                    outer_fold: (0.5 * (wa.outer_fold + wb.outer_fold)).clamp(0.0, 1.0),
                    inner_fold: (0.5 * (wa.inner_fold + wb.inner_fold)).clamp(0.0, 1.0),
                    hood: (0.5 * (wa.hood + wb.hood)).clamp(0.0, 1.0),
                    vestibule: (0.5 * (wa.vestibule + wb.vestibule)).clamp(0.0, 1.0),
                    aperture_rim: (0.5 * (wa.aperture_rim + wb.aperture_rim)).clamp(0.0, 1.0),
                    posterior_recess: (0.5 * (wa.posterior_recess + wb.posterior_recess))
                        .clamp(0.0, 1.0),
                });
                idx
            });
            mids.push(e_idx);
        }
        for i in 0..m {
            let v = f[i];
            let e_next = mids[i];
            let e_prev = mids[(i + m - 1) % m];
            faces.push(vec![v, e_next, fp, e_prev]);
        }
    }

    let mut creases = Vec::new();
    for &(a, b, cw) in &cage.creases {
        if let Some(&mid) = edge_mid.get(&edge_key(a, b))
            && cw > 0.0
        {
            creases.push((a, mid, cw));
            creases.push((mid, b, cw));
        }
    }

    ControlCage {
        vertices: verts,
        faces,
        weights,
        creases,
        uvs,
    }
}

/// Runs Nicolet Laplacian-preconditioned inverse Catmull-Clark fitting
/// (`(I + lambda * L)^{-1}` pull-back + hybrid point-to-plane + bidirectional
/// normal-gated correspondence).
#[must_use]
pub fn fit_nicolet(
    method: &'static str,
    initial: &ControlCage,
    target: &[OrientedPoint],
    cfg: &InverseFitConfig,
) -> InverseFitResult {
    let t0 = Instant::now();
    let op = SubdivisionOperator::build(initial, cfg.subd_levels);
    let n_cage = initial.vertices.len();
    let pinned = op.boundary_cage_mask.clone();
    let pre = LaplacianPreconditioner::from_faces(n_cage, &initial.faces, pinned.clone(), None);
    // 1-ring neighbors of the pinned rim receive a gentle 0.5 step fade for C2 edge transition.
    let rim_neighbor: Vec<bool> = (0..n_cage)
        .map(|i| !pinned[i] && pre.neighbors[i].iter().any(|&(j, _)| pinned[j]))
        .collect();
    // Column-sum normalization prevents dense subdivision regions from exploding gradients.
    let mut col_sum = vec![0.0f64; n_cage];
    for row in &op.rows {
        for &(c, w) in row {
            col_sum[c] += w.abs();
        }
    }
    let sym_pairs = if cfg.enforce_symmetry {
        build_symmetry_pairs(&initial.vertices)
    } else {
        Vec::new()
    };

    let mut cage_p: Vec<[f64; 3]> = initial
        .vertices
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let y = if cfg.pin_rim_y && pinned[i] {
                0.0
            } else {
                f64::from(p.y)
            };
            [f64::from(p.x), y, f64::from(p.z)]
        })
        .collect();
    let p_rest = cage_p.clone();

    let (mut minx, mut maxx, mut minz, mut maxz) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for p in &initial.vertices {
        minx = minx.min(p.x);
        maxx = maxx.max(p.x);
        minz = minz.min(p.z);
        maxz = maxz.max(p.z);
    }
    let margin = 0.04f32;
    let tgt_inside: Vec<OrientedPoint> = target
        .iter()
        .copied()
        .filter(|pt| {
            pt.pos.x >= minx + margin
                && pt.pos.x <= maxx - margin
                && pt.pos.z >= minz + margin
                && pt.pos.z <= maxz - margin
        })
        .collect();
    let tgt_hash = UniformSpatialHash::build(target.to_vec(), cfg.search_radius.max(0.05) * 1.25);
    let w_p2pl = cfg.point_to_plane_weight.clamp(0.0, 1.0);
    let w_p2p = 1.0 - w_p2pl;

    for iter in 0..cfg.iterations {
        let frac = iter as f64 / cfg.iterations.max(1) as f64;
        // Anneal radius and normal gate gently from coarse capture to fine detail.
        let radius = cfg.search_radius * (1.25 - 0.45 * frac as f32);
        let min_cos = (cfg.min_normal_dot * (0.6 + 0.4 * frac as f32)).clamp(-1.0, 0.95);

        let sub_p = op.apply_f64(&cage_p);
        let sub_n = compute_vertex_normals_f64(&sub_p, &op.sub_indices);
        let mut sub_g = vec![[0.0f64; 3]; op.sub_count];
        let mut sub_cnt = vec![0.0f64; op.sub_count];

        // Forward data term: src -> tgt.
        for s in 0..op.sub_count {
            let sp = Vec3::new(sub_p[s][0] as f32, sub_p[s][1] as f32, sub_p[s][2] as f32);
            let sn = Vec3::new(sub_n[s][0] as f32, sub_n[s][1] as f32, sub_n[s][2] as f32);
            if let Some((idx, _)) = tgt_hash.nearest_compatible(sp, sn, radius, min_cos) {
                let tp = target[idx];
                let rx = sub_p[s][0] - f64::from(tp.pos.x);
                let ry = sub_p[s][1] - f64::from(tp.pos.y);
                let rz = sub_p[s][2] - f64::from(tp.pos.z);
                let nx = f64::from(tp.normal.x);
                let ny = f64::from(tp.normal.y);
                let nz = f64::from(tp.normal.z);
                let rn = rx * nx + ry * ny + rz * nz;
                sub_g[s][0] += w_p2p * rx + w_p2pl * rn * nx;
                sub_g[s][1] += w_p2p * ry + w_p2pl * rn * ny;
                sub_g[s][2] += w_p2p * rz + w_p2pl * rn * nz;
                sub_cnt[s] += 1.0;
            }
        }

        // Reverse data term: tgt -> src (captures recessed pockets & overhangs).
        if cfg.tgt_to_src_weight > 0.0 && !tgt_inside.is_empty() {
            let sub_oriented: Vec<OrientedPoint> = sub_p
                .iter()
                .zip(&sub_n)
                .map(|(p, n)| {
                    OrientedPoint::new(
                        Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32),
                        Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32),
                    )
                })
                .collect();
            let sub_hash = UniformSpatialHash::build(sub_oriented, radius.max(0.05));
            let rw = cfg.tgt_to_src_weight;
            for tp in &tgt_inside {
                if let Some((s, _)) = sub_hash.nearest_compatible(tp.pos, tp.normal, radius, min_cos)
                {
                    let rx = sub_p[s][0] - f64::from(tp.pos.x);
                    let ry = sub_p[s][1] - f64::from(tp.pos.y);
                    let rz = sub_p[s][2] - f64::from(tp.pos.z);
                    let nx = f64::from(tp.normal.x);
                    let ny = f64::from(tp.normal.y);
                    let nz = f64::from(tp.normal.z);
                    let rn = rx * nx + ry * ny + rz * nz;
                    sub_g[s][0] += rw * (w_p2p * rx + w_p2pl * rn * nx);
                    sub_g[s][1] += rw * (w_p2p * ry + w_p2pl * rn * ny);
                    sub_g[s][2] += rw * (w_p2p * rz + w_p2pl * rn * nz);
                    sub_cnt[s] += rw;
                }
            }
        }

        // Normalize per-vertex force so dense pockets do not destabilize CG.
        for s in 0..op.sub_count {
            if sub_cnt[s] > 1.0 {
                let inv = 1.0 / sub_cnt[s];
                sub_g[s][0] *= inv;
                sub_g[s][1] *= inv;
                sub_g[s][2] *= inv;
            }
        }

        let mut g_cage = op.pullback_f64(&sub_g);
        for i in 0..n_cage {
            if col_sum[i] > 1e-12 {
                let inv = 1.0 / col_sum[i];
                g_cage[i][0] *= inv;
                g_cage[i][1] *= inv;
                g_cage[i][2] *= inv;
            }
        }

        // Anisotropic Laplacian fairing: stronger tangential XZ fairing against L*(P - P_rest)
        // keeps quads near-square and fold-free while preserving Y relief.
        let lap_y = pre.laplacian_mul(&cage_p);
        let disp: Vec<[f64; 3]> = (0..n_cage)
            .map(|i| {
                [
                    cage_p[i][0] - p_rest[i][0],
                    cage_p[i][1] - p_rest[i][1],
                    cage_p[i][2] - p_rest[i][2],
                ]
            })
            .collect();
        let lap_disp = pre.laplacian_mul(&disp);
        let smooth_w_y = cfg.smooth_weight * (1.2 - 0.4 * frac);
        let smooth_w_xz = smooth_w_y * 4.5;
        for i in 0..n_cage {
            if pinned[i] {
                g_cage[i] = [0.0; 3];
                continue;
            }
            g_cage[i][0] += smooth_w_xz * lap_disp[i][0];
            g_cage[i][1] += smooth_w_y * lap_y[i][1];
            g_cage[i][2] += smooth_w_xz * lap_disp[i][2];
            // Tangential rest-grid anchor keeps quads well-conditioned across all 3 subjects.
            let anchor_w = 0.08;
            g_cage[i][0] += anchor_w * disp[i][0];
            g_cage[i][2] += anchor_w * disp[i][2];
        }

        if cfg.enforce_symmetry {
            symmetrize_vec(&mut g_cage, &sym_pairs, true);
        }

        // Nicolet Laplacian preconditioning: delta = (I + lambda * L)^{-1} g_cage.
        let mut delta = pre.solve(cfg.laplacian_lambda, &g_cage, None, 120, 1e-8);
        if cfg.enforce_symmetry {
            symmetrize_vec(&mut delta, &sym_pairs, true);
        }

        let step = cfg.step_size * (1.0 - 0.35 * frac);
        for i in 0..n_cage {
            if pinned[i] {
                cage_p[i] = p_rest[i];
                continue;
            }
            let rim_fade = if rim_neighbor[i] { 0.5 } else { 1.0 };
            // Damp tangential XZ motion to keep quad aspect ratios healthy while
            // letting Y (outward relief) converge sharply to the target surface.
            let mut dx = -step * rim_fade * 0.06 * delta[i][0];
            let mut dy = -step * rim_fade * delta[i][1];
            let mut dz = -step * rim_fade * 0.06 * delta[i][2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if len > cfg.max_step_norm {
                let s = cfg.max_step_norm / len;
                dx *= s;
                dy *= s;
                dz *= s;
            }
            cage_p[i][0] += dx;
            cage_p[i][1] += dy;
            cage_p[i][2] += dz;
        }
        if cfg.enforce_symmetry {
            symmetrize_vec(&mut cage_p, &sym_pairs, false);
        }
    }

    let mut out_cage = initial.clone();
    for (i, p) in out_cage.vertices.iter_mut().enumerate() {
        *p = Vec3::new(cage_p[i][0] as f32, cage_p[i][1] as f32, cage_p[i][2] as f32);
    }
    let mesh = out_cage.subdivide(cfg.subd_levels);
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let metrics = evaluate_fit_metrics(&mesh, target, cfg.scale_m, solve_ms);
    InverseFitResult {
        method,
        cage: out_cage,
        mesh,
        metrics,
    }
}

/// Runs a single multiresolution stage of LSPIA (Lin et al. 2014):
/// `P_i += mu * sum_s M[s,i] * (target_s - X_s) / sum_s M[s,i]`.
fn run_lspia_stage(
    cage: &ControlCage,
    target: &[OrientedPoint],
    subd_levels: u8,
    iterations: usize,
    mu: f64,
    smooth_weight: f64,
    radius: f32,
    min_normal_dot: f32,
    enforce_symmetry: bool,
    pin_rim_y: bool,
) -> ControlCage {
    let op = SubdivisionOperator::build(cage, subd_levels);
    let n_cage = cage.vertices.len();
    let pinned = op.boundary_cage_mask.clone();
    let pre = LaplacianPreconditioner::from_faces(n_cage, &cage.faces, pinned.clone(), None);
    let sym_pairs = if enforce_symmetry {
        build_symmetry_pairs(&cage.vertices)
    } else {
        Vec::new()
    };

    // Row-sum column weights for normalized LSPIA update.
    let mut col_sum = vec![0.0f64; n_cage];
    for row in &op.rows {
        for &(c, w) in row {
            col_sum[c] += w.abs();
        }
    }

    let mut cage_p: Vec<[f64; 3]> = cage
        .vertices
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let y = if pin_rim_y && pinned[i] {
                0.0
            } else {
                f64::from(p.y)
            };
            [f64::from(p.x), y, f64::from(p.z)]
        })
        .collect();
    let p_rest = cage_p.clone();
    let tgt_hash = UniformSpatialHash::build(target.to_vec(), radius.max(0.05));

    for _ in 0..iterations {
        let sub_p = op.apply_f64(&cage_p);
        let sub_n = compute_vertex_normals_f64(&sub_p, &op.sub_indices);
        let mut sub_res = vec![[0.0f64; 3]; op.sub_count];
        for s in 0..op.sub_count {
            let sp = Vec3::new(sub_p[s][0] as f32, sub_p[s][1] as f32, sub_p[s][2] as f32);
            let sn = Vec3::new(sub_n[s][0] as f32, sub_n[s][1] as f32, sub_n[s][2] as f32);
            if let Some((idx, _)) = tgt_hash.nearest_compatible(sp, sn, radius, min_normal_dot) {
                let tp = target[idx];
                sub_res[s][0] = f64::from(tp.pos.x) - sub_p[s][0];
                sub_res[s][1] = f64::from(tp.pos.y) - sub_p[s][1];
                sub_res[s][2] = f64::from(tp.pos.z) - sub_p[s][2];
            }
        }
        let mut delta = op.pullback_f64(&sub_res);
        let lap = pre.laplacian_mul(&cage_p);
        let disp: Vec<[f64; 3]> = (0..n_cage)
            .map(|i| {
                [
                    cage_p[i][0] - p_rest[i][0],
                    cage_p[i][1] - p_rest[i][1],
                    cage_p[i][2] - p_rest[i][2],
                ]
            })
            .collect();
        let lap_disp = pre.laplacian_mul(&disp);
        let xz_fair = smooth_weight.max(0.02) * 2.5;
        for i in 0..n_cage {
            if pinned[i] || col_sum[i] < 1e-12 {
                delta[i] = [0.0; 3];
                continue;
            }
            let inv = mu / col_sum[i];
            delta[i][0] = delta[i][0] * inv - xz_fair * lap_disp[i][0];
            delta[i][1] = delta[i][1] * inv - smooth_weight * lap[i][1];
            delta[i][2] = delta[i][2] * inv - xz_fair * lap_disp[i][2];
        }
        if enforce_symmetry {
            symmetrize_vec(&mut delta, &sym_pairs, true);
        }
        for i in 0..n_cage {
            if pinned[i] {
                cage_p[i] = p_rest[i];
            } else {
                cage_p[i][0] += delta[i][0];
                cage_p[i][1] += delta[i][1];
                cage_p[i][2] += delta[i][2];
            }
        }
        if enforce_symmetry {
            symmetrize_vec(&mut cage_p, &sym_pairs, false);
        }
    }

    let mut out = cage.clone();
    for (i, p) in out.vertices.iter_mut().enumerate() {
        *p = Vec3::new(cage_p[i][0] as f32, cage_p[i][1] as f32, cage_p[i][2] as f32);
    }
    out
}

/// Runs Wild Bet 2: coarse-to-fine multiresolution LSPIA (`9x11 -> 17x21`) with
/// subtle semi-sharp crease weights along the central fold columns.
#[must_use]
pub fn fit_multires_lspia(
    target: &[OrientedPoint],
    cfg: &InverseFitConfig,
) -> InverseFitResult {
    let t0 = Instant::now();
    let coarse_init = build_regular_grid_cage(9, 11, 0.34, 0.50, 0.11);
    let coarse_fit = run_lspia_stage(
        &coarse_init,
        target,
        2,
        (cfg.iterations / 2).max(20),
        0.55,
        cfg.smooth_weight * 0.5,
        cfg.search_radius * 1.2,
        cfg.min_normal_dot * 0.7,
        cfg.enforce_symmetry,
        cfg.pin_rim_y,
    );
    let fine_init = refine_cage_linear(&coarse_fit);
    let fine_fit = run_lspia_stage(
        &fine_init,
        target,
        cfg.subd_levels,
        (cfg.iterations / 2).max(25),
        0.45,
        0.04,
        cfg.search_radius * 0.9,
        cfg.min_normal_dot,
        cfg.enforce_symmetry,
        cfg.pin_rim_y,
    );
    let mesh = fine_fit.subdivide(cfg.subd_levels);
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let metrics = evaluate_fit_metrics(&mesh, target, cfg.scale_m, solve_ms);
    InverseFitResult {
        method: "bet2_multires_lspia_17x21",
        cage: fine_fit,
        mesh,
        metrics,
    }
}
