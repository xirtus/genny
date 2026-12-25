// SPDX-License-Identifier: GPL-3.0-only

//! Pure-Rust Catmull-Clark subdivision and Wavefront `.obj` control-cage I/O
//! for `genny-pelvis`.
//!
//! Coordinates are normalized in [`crate::PelvicAnchorFrame`] local space
//! (dimensionless units of `ischial_span_m`):
//! * `+X`: character's left (`pelvic_basis().x_axis`)
//! * `+Z`: posterior-to-anterior (`pelvic_basis().z_axis`)
//! * `+Y`: outward / inferior (`-pelvic_basis().y_axis`, positive protrudes)
//!
//! The starter cage is a clean, bilaterally symmetric, pure-quad manifold
//! (`9 x 11 = 99` vertices, `80` quads) ready to import into Blender, sculpt
//! organically, export back as `.obj`, and validate with `qa`.

use core::fmt;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use bevy_math::{Vec2, Vec3};

/// Per-vertex semantic weights in `0.0..=1.0`, linearly interpolated during
/// Catmull-Clark subdivision so parameters and physiology drives stay C2 smooth.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RegionWeights {
    pub rim: f32,
    pub mons: f32,
    pub outer_fold: f32,
    pub inner_fold: f32,
    pub hood: f32,
    pub vestibule: f32,
    pub aperture_rim: f32,
    pub posterior_recess: f32,
}

impl RegionWeights {
    /// Returns semantic weights associated with a Wavefront `.obj` group,
    /// object, or material name (case-insensitive substring match).
    #[must_use]
    pub fn from_group_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        let mut w = Self::default();
        if lower.contains("rim") || lower.contains("border") || lower.contains("edge") {
            w.rim = 1.0;
        }
        if lower.contains("mons") || lower.contains("pubic") {
            w.mons = 1.0;
        }
        if lower.contains("outer") || lower.contains("majora") {
            w.outer_fold = 1.0;
        }
        if lower.contains("inner") || lower.contains("minora") {
            w.inner_fold = 1.0;
        }
        if lower.contains("hood") || lower.contains("prepuce") || lower.contains("clit") {
            w.hood = 1.0;
        }
        if lower.contains("vestibule") || lower.contains("cleft") {
            w.vestibule = 1.0;
        }
        if lower.contains("aperture") || lower.contains("slit") || lower.contains("introitus") {
            w.aperture_rim = 1.0;
        }
        if lower.contains("posterior") || lower.contains("anus") || lower.contains("perineum") {
            w.posterior_recess = 1.0;
        }
        w
    }

    /// Smooth positional fallback used when an imported `.obj` lacks semantic
    /// group tags so `PelvicParameters` and `PelvicTissueDrive` still work.
    #[must_use]
    pub fn infer_from_local_pos(p: Vec3, is_boundary: bool) -> Self {
        let ax = p.x.abs();
        let c2 = |u: f32| -> f32 {
            let r2 = u * u;
            if r2 >= 1.0 {
                0.0
            } else {
                let q = 1.0 - r2;
                q * q
            }
        };
        Self {
            rim: if is_boundary { 1.0 } else { 0.0 },
            mons: c2(ax / 0.30) * c2((p.z - 0.30) / 0.22),
            outer_fold: c2((ax - 0.14) / 0.12) * c2((p.z - 0.02) / 0.34),
            inner_fold: c2((ax - 0.06) / 0.06) * c2((p.z - 0.01) / 0.24),
            hood: c2(ax / 0.08) * c2((p.z - 0.16) / 0.12),
            vestibule: c2(ax / 0.07) * c2((p.z + 0.02) / 0.16),
            aperture_rim: c2(ax / 0.045) * c2((p.z + 0.02) / 0.10),
            posterior_recess: c2((ax / 0.10).hypot((p.z + 0.32) / 0.12)),
        }
    }

    /// Dominant semantic group name for Wavefront `.obj` export.
    #[must_use]
    pub fn dominant_group_name(self) -> &'static str {
        let pairs = [
            ("rim", self.rim),
            ("mons", self.mons),
            ("outer_fold", self.outer_fold),
            ("inner_fold", self.inner_fold),
            ("hood", self.hood),
            ("vestibule", self.vestibule),
            ("aperture_rim", self.aperture_rim),
            ("posterior_recess", self.posterior_recess),
        ];
        pairs
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|&(_, v)| v > 0.05)
            .map_or("body", |(name, _)| name)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            rim: self.rim + o.rim,
            mons: self.mons + o.mons,
            outer_fold: self.outer_fold + o.outer_fold,
            inner_fold: self.inner_fold + o.inner_fold,
            hood: self.hood + o.hood,
            vestibule: self.vestibule + o.vestibule,
            aperture_rim: self.aperture_rim + o.aperture_rim,
            posterior_recess: self.posterior_recess + o.posterior_recess,
        }
    }

    #[inline]
    fn scale(self, s: f32) -> Self {
        Self {
            rim: self.rim * s,
            mons: self.mons * s,
            outer_fold: self.outer_fold * s,
            inner_fold: self.inner_fold * s,
            hood: self.hood * s,
            vestibule: self.vestibule * s,
            aperture_rim: self.aperture_rim * s,
            posterior_recess: self.posterior_recess * s,
        }
    }

    #[inline]
    fn clamped(self) -> Self {
        Self {
            rim: self.rim.clamp(0.0, 1.0),
            mons: self.mons.clamp(0.0, 1.0),
            outer_fold: self.outer_fold.clamp(0.0, 1.0),
            inner_fold: self.inner_fold.clamp(0.0, 1.0),
            hood: self.hood.clamp(0.0, 1.0),
            vestibule: self.vestibule.clamp(0.0, 1.0),
            aperture_rim: self.aperture_rim.clamp(0.0, 1.0),
            posterior_recess: self.posterior_recess.clamp(0.0, 1.0),
        }
    }

    #[inline]
    fn max_componentwise(self, o: Self) -> Self {
        Self {
            rim: self.rim.max(o.rim),
            mons: self.mons.max(o.mons),
            outer_fold: self.outer_fold.max(o.outer_fold),
            inner_fold: self.inner_fold.max(o.inner_fold),
            hood: self.hood.max(o.hood),
            vestibule: self.vestibule.max(o.vestibule),
            aperture_rim: self.aperture_rim.max(o.aperture_rim),
            posterior_recess: self.posterior_recess.max(o.posterior_recess),
        }
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.rim == 0.0
            && self.mons == 0.0
            && self.outer_fold == 0.0
            && self.inner_fold == 0.0
            && self.hood == 0.0
            && self.vestibule == 0.0
            && self.aperture_rim == 0.0
            && self.posterior_recess == 0.0
    }
}

/// Parse error returned by [`ControlCage::from_obj`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CageParseError {
    EmptyMesh,
    InvalidVertex { line: usize },
    InvalidFace { line: usize },
    IndexOutOfRange { line: usize, index: i64 },
    DegenerateFace { line: usize },
    NonFinite { line: usize },
}

impl fmt::Display for CageParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "control cage OBJ has no vertices or faces"),
            Self::InvalidVertex { line } => write!(f, "invalid vertex record on line {line}"),
            Self::InvalidFace { line } => write!(f, "invalid face record on line {line}"),
            Self::IndexOutOfRange { line, index } => {
                write!(f, "face vertex index {index} out of range on line {line}")
            }
            Self::DegenerateFace { line } => write!(f, "face has fewer than 3 vertices on line {line}"),
            Self::NonFinite { line } => write!(f, "non-finite coordinate on line {line}"),
        }
    }
}

impl std::error::Error for CageParseError {}

/// Low-poly polygonal control cage (typically pure quads) in normalized
/// [`crate::PelvicAnchorFrame`] local coordinates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControlCage {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<Vec<u32>>,
    pub weights: Vec<RegionWeights>,
    pub creases: Vec<(u32, u32, f32)>,
    pub uvs: Vec<Vec2>,
}

/// Triangulated result of [`ControlCage::subdivide`], still in normalized
/// pelvic local space.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubdividedMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub uvs: Vec<Vec2>,
    pub weights: Vec<RegionWeights>,
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn auto_uvs(vertices: &[Vec3]) -> Vec<Vec2> {
    if vertices.is_empty() {
        return Vec::new();
    }
    let (mut minx, mut maxx) = (f32::MAX, f32::MIN);
    let (mut minz, mut maxz) = (f32::MAX, f32::MIN);
    for p in vertices {
        minx = minx.min(p.x);
        maxx = maxx.max(p.x);
        minz = minz.min(p.z);
        maxz = maxz.max(p.z);
    }
    let sx = (maxx - minx).max(1e-5);
    let sz = (maxz - minz).max(1e-5);
    vertices
        .iter()
        .map(|p| Vec2::new((p.x - minx) / sx, (p.z - minz) / sz))
        .collect()
}

fn boundary_vertex_mask(vertex_count: usize, faces: &[Vec<u32>]) -> Vec<bool> {
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces {
        let n = f.len();
        for i in 0..n {
            *edge_counts.entry(edge_key(f[i], f[(i + 1) % n])).or_insert(0) += 1;
        }
    }
    let mut mask = vec![false; vertex_count];
    for (&(a, b), &count) in &edge_counts {
        if count == 1 {
            if let Some(m) = mask.get_mut(a as usize) {
                *m = true;
            }
            if let Some(m) = mask.get_mut(b as usize) {
                *m = true;
            }
        }
    }
    mask
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const SUBD_CACHE_MAX_ENTRIES: usize = 64;

#[inline]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(FNV_PRIME)
}

#[inline]
fn fnv_u32(h: u64, v: u32) -> u64 {
    fnv_u64(h, u64::from(v))
}

fn canonicalize_creases(creases: &[(u32, u32, f32)]) -> Vec<(u32, u32, u32)> {
    if creases.is_empty() {
        return Vec::new();
    }
    let mut map: HashMap<(u32, u32), f32> = HashMap::with_capacity(creases.len());
    for &(a, b, w) in creases {
        if w > 0.0 && a != b {
            map.insert(edge_key(a, b), w.clamp(0.0, 4.0));
        }
    }
    let mut out: Vec<(u32, u32, u32)> = map
        .into_iter()
        .map(|((a, b), w)| (a, b, w.to_bits()))
        .collect();
    out.sort_unstable_by_key(|&(a, b, _)| (a, b));
    out
}

fn hash_topology(
    in_verts: usize,
    levels: u8,
    faces: &[Vec<u32>],
    creases: &[(u32, u32, u32)],
) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u64(h, in_verts as u64);
    h = fnv_u64(h, u64::from(levels));
    h = fnv_u64(h, faces.len() as u64);
    for f in faces {
        h = fnv_u64(h, f.len() as u64);
        for &vi in f {
            h = fnv_u32(h, vi);
        }
    }
    h = fnv_u64(h, creases.len() as u64);
    for &(a, b, wb) in creases {
        h = fnv_u32(h, a);
        h = fnv_u32(h, b);
        h = fnv_u32(h, wb);
    }
    h
}

fn hash_uvs(uvs: &[Vec2]) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u64(h, uvs.len() as u64);
    for &uv in uvs {
        h = fnv_u32(h, uv.x.to_bits());
        h = fnv_u32(h, uv.y.to_bits());
    }
    h
}

fn hash_weights(weights: &[RegionWeights]) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u64(h, weights.len() as u64);
    for &w in weights {
        h = fnv_u32(h, w.rim.to_bits());
        h = fnv_u32(h, w.mons.to_bits());
        h = fnv_u32(h, w.outer_fold.to_bits());
        h = fnv_u32(h, w.inner_fold.to_bits());
        h = fnv_u32(h, w.hood.to_bits());
        h = fnv_u32(h, w.vestibule.to_bits());
        h = fnv_u32(h, w.aperture_rim.to_bits());
        h = fnv_u32(h, w.posterior_recess.to_bits());
    }
    h
}

fn add_sparse_scaled(dst: &mut Vec<(u32, f64)>, src: &[(u32, f64)], weight: f64) {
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

fn compress_sparse_row(row: &mut Vec<(u32, f64)>) {
    row.sort_unstable_by_key(|e| e.0);
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(row.len());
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

fn flatten_csr(rows: &[Vec<(u32, f64)>]) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut cols = Vec::with_capacity(total_nnz);
    let mut weights = Vec::with_capacity(total_nnz);
    offsets.push(0);
    for row in rows {
        for &(col, w) in row {
            cols.push(col);
            weights.push(w as f32);
        }
        offsets.push(cols.len() as u32);
    }
    (offsets, cols, weights)
}

#[derive(Clone)]
struct CachedSubdAttrs {
    uvs_hash: u64,
    weights_hash: u64,
    in_uvs: Vec<Vec2>,
    in_weights: Vec<RegionWeights>,
    out_uvs: Vec<Vec2>,
    out_weights: Vec<RegionWeights>,
}

/// Precomputed contiguous CSR Catmull-Clark subdivision stencil keyed by cage
/// topology, crease weights, and subdivision depth.
struct SubdStencil {
    topo_hash: u64,
    in_verts: usize,
    levels: u8,
    face_offsets: Vec<u32>,
    faces_flat: Vec<u32>,
    creases: Vec<(u32, u32, u32)>,
    in_boundary_mask: Vec<bool>,
    out_verts: usize,
    pos_row_offsets: Vec<u32>,
    pos_col_indices: Vec<u32>,
    pos_col_weights: Vec<f32>,
    attr_row_offsets: Vec<u32>,
    attr_col_indices: Vec<u32>,
    attr_col_weights: Vec<f32>,
    /// True when every subdivided face is a quad (always true for `levels >= 1`).
    all_quads: bool,
    sub_quads: Vec<[u32; 4]>,
    sub_poly_tris: Vec<[u32; 3]>,
    cached_attrs: RwLock<Option<CachedSubdAttrs>>,
}

impl SubdStencil {
    fn matches(
        &self,
        topo_hash: u64,
        in_verts: usize,
        levels: u8,
        faces: &[Vec<u32>],
        creases: &[(u32, u32, u32)],
    ) -> bool {
        if self.topo_hash != topo_hash
            || self.in_verts != in_verts
            || self.levels != levels
            || self.face_offsets.len() != faces.len() + 1
            || self.creases != creases
        {
            return false;
        }
        for (fi, f) in faces.iter().enumerate() {
            let start = self.face_offsets[fi] as usize;
            let end = self.face_offsets[fi + 1] as usize;
            if self.faces_flat[start..end] != f[..] {
                return false;
            }
        }
        true
    }

    fn build(
        topo_hash: u64,
        in_verts: usize,
        faces_in: &[Vec<u32>],
        canon_creases: &[(u32, u32, u32)],
        levels: u8,
    ) -> Self {
        let mut face_offsets = Vec::with_capacity(faces_in.len() + 1);
        let total_corners: usize = faces_in.iter().map(Vec::len).sum();
        let mut faces_flat = Vec::with_capacity(total_corners);
        face_offsets.push(0);
        for f in faces_in {
            faces_flat.extend_from_slice(f);
            face_offsets.push(faces_flat.len() as u32);
        }

        let in_boundary_mask = boundary_vertex_mask(in_verts, faces_in);

        let mut pos_rows: Vec<Vec<(u32, f64)>> = (0..in_verts).map(|i| vec![(i as u32, 1.0)]).collect();
        let mut attr_rows: Vec<Vec<(u32, f64)>> =
            (0..in_verts).map(|i| vec![(i as u32, 1.0)]).collect();
        let mut faces: Vec<Vec<u32>> = faces_in.to_vec();
        let mut creases: HashMap<(u32, u32), f32> = HashMap::with_capacity(canon_creases.len());
        for &(a, b, wb) in canon_creases {
            creases.insert((a, b), f32::from_bits(wb));
        }

        for _ in 0..levels {
            let nv = pos_rows.len();
            let nf = faces.len();
            if nv == 0 || nf == 0 {
                break;
            }

            // 1. Face points (average of each face's corners).
            let mut face_pos_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(nf);
            let mut face_attr_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(nf);
            let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(nf * 2);
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

            for (fi, f) in faces.iter().enumerate() {
                let m = f.len();
                let inv = 1.0 / m as f64;
                let mut fprow = Vec::new();
                let mut farow = Vec::new();
                for i in 0..m {
                    let v = f[i];
                    add_sparse_scaled(&mut fprow, &pos_rows[v as usize], inv);
                    add_sparse_scaled(&mut farow, &attr_rows[v as usize], inv);
                    vert_faces[v as usize].push(fi);
                    edge_faces
                        .entry(edge_key(v, f[(i + 1) % m]))
                        .or_default()
                        .push(fi);
                }
                compress_sparse_row(&mut fprow);
                compress_sparse_row(&mut farow);
                face_pos_rows.push(fprow);
                face_attr_rows.push(farow);
            }

            // 2. Edge points (with boundary & semi-sharp crease handling).
            let mut next_pos_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); nv];
            let mut next_attr_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); nv];
            let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nv];
            let mut edge_point_idx: HashMap<(u32, u32), u32> =
                HashMap::with_capacity(edge_faces.len());
            let mut edge_order: Vec<(u32, u32)> = edge_faces.keys().copied().collect();
            edge_order.sort_unstable();

            let face_pt_base = nv as u32;
            let mut next_creases: HashMap<(u32, u32), f32> = HashMap::new();

            next_pos_rows.extend(face_pos_rows.iter().cloned());
            next_attr_rows.extend(face_attr_rows.into_iter());

            for e in edge_order {
                let (a, b) = e;
                vert_edges[a as usize].push(e);
                vert_edges[b as usize].push(e);
                let incident = &edge_faces[&e];

                let mut eprow = Vec::new();
                if incident.len() == 2 {
                    let t = creases
                        .get(&e)
                        .map_or(0.0f64, |&cw| f64::from(cw.clamp(0.0, 1.0)));
                    let s_w = 1.0 - t;
                    let end_w = 0.25 * s_w + 0.5 * t;
                    let face_w_coeff = 0.25 * s_w;
                    add_sparse_scaled(&mut eprow, &pos_rows[a as usize], end_w);
                    add_sparse_scaled(&mut eprow, &pos_rows[b as usize], end_w);
                    add_sparse_scaled(&mut eprow, &face_pos_rows[incident[0]], face_w_coeff);
                    add_sparse_scaled(&mut eprow, &face_pos_rows[incident[1]], face_w_coeff);
                } else {
                    add_sparse_scaled(&mut eprow, &pos_rows[a as usize], 0.5);
                    add_sparse_scaled(&mut eprow, &pos_rows[b as usize], 0.5);
                }
                compress_sparse_row(&mut eprow);

                let mut earow = Vec::new();
                add_sparse_scaled(&mut earow, &attr_rows[a as usize], 0.5);
                add_sparse_scaled(&mut earow, &attr_rows[b as usize], 0.5);
                compress_sparse_row(&mut earow);

                let e_idx = next_pos_rows.len() as u32;
                next_pos_rows.push(eprow);
                next_attr_rows.push(earow);
                edge_point_idx.insert(e, e_idx);

                if let Some(&cw) = creases.get(&e) {
                    let rem = cw - 1.0;
                    if rem > 0.0 {
                        next_creases.insert(edge_key(a, e_idx), rem);
                        next_creases.insert(edge_key(e_idx, b), rem);
                    }
                }
            }

            // 3. Updated original vertex points.
            for v in 0..nv {
                let inc_f = &vert_faces[v];
                let inc_e = &vert_edges[v];
                let n = inc_f.len();
                next_attr_rows[v] = attr_rows[v].clone();
                if n == 0 || inc_e.is_empty() {
                    next_pos_rows[v] = pos_rows[v].clone();
                    continue;
                }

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

                let mut vrow = Vec::new();
                if !bnd_nbrs.is_empty() {
                    if bnd_nbrs.len() == 2 && n >= 2 {
                        add_sparse_scaled(&mut vrow, &pos_rows[bnd_nbrs[0] as usize], 0.125);
                        add_sparse_scaled(&mut vrow, &pos_rows[v], 0.75);
                        add_sparse_scaled(&mut vrow, &pos_rows[bnd_nbrs[1] as usize], 0.125);
                    } else {
                        vrow = pos_rows[v].clone();
                    }
                } else if n >= 3 && inc_e.len() == n {
                    let nf_f = n as f64;
                    let mut smooth_row = Vec::new();
                    let f_coeff = 1.0 / (nf_f * nf_f);
                    for &fi in inc_f {
                        add_sparse_scaled(&mut smooth_row, &face_pos_rows[fi], f_coeff);
                    }
                    let e_coeff = 1.0 / (nf_f * nf_f);
                    for &(a, b) in inc_e {
                        add_sparse_scaled(&mut smooth_row, &pos_rows[a as usize], e_coeff);
                        add_sparse_scaled(&mut smooth_row, &pos_rows[b as usize], e_coeff);
                    }
                    add_sparse_scaled(&mut smooth_row, &pos_rows[v], (nf_f - 3.0) / nf_f);
                    compress_sparse_row(&mut smooth_row);

                    if sharp_nbrs.len() >= 3 {
                        vrow = pos_rows[v].clone();
                    } else if sharp_nbrs.len() == 2 {
                        let avg_c = f64::from((0.5 * (sharp_nbrs[0].1 + sharp_nbrs[1].1)).clamp(0.0, 1.0));
                        add_sparse_scaled(&mut vrow, &smooth_row, 1.0 - avg_c);
                        add_sparse_scaled(&mut vrow, &pos_rows[sharp_nbrs[0].0 as usize], 0.125 * avg_c);
                        add_sparse_scaled(&mut vrow, &pos_rows[v], 0.75 * avg_c);
                        add_sparse_scaled(&mut vrow, &pos_rows[sharp_nbrs[1].0 as usize], 0.125 * avg_c);
                    } else {
                        vrow = smooth_row;
                    }
                } else {
                    vrow = pos_rows[v].clone();
                }

                compress_sparse_row(&mut vrow);
                next_pos_rows[v] = vrow;
            }

            // 4. Emit subdivided quads (preserving face winding).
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

            pos_rows = next_pos_rows;
            attr_rows = next_attr_rows;
            faces = next_faces;
            creases = next_creases;
        }

        let out_verts = pos_rows.len();
        let (pos_row_offsets, pos_col_indices, pos_col_weights) = flatten_csr(&pos_rows);
        let (attr_row_offsets, attr_col_indices, attr_col_weights) = flatten_csr(&attr_rows);

        let mut all_quads = true;
        let mut sub_quads = Vec::with_capacity(faces.len());
        let mut sub_poly_tris = Vec::new();
        for f in &faces {
            let m = f.len();
            if m == 4 {
                sub_quads.push([f[0], f[1], f[2], f[3]]);
            } else {
                all_quads = false;
                if m >= 3 {
                    for i in 1..(m - 1) {
                        sub_poly_tris.push([f[0], f[i], f[i + 1]]);
                    }
                }
            }
        }

        Self {
            topo_hash,
            in_verts,
            levels,
            face_offsets,
            faces_flat,
            creases: canon_creases.to_vec(),
            in_boundary_mask,
            out_verts,
            pos_row_offsets,
            pos_col_indices,
            pos_col_weights,
            attr_row_offsets,
            attr_col_indices,
            attr_col_weights,
            all_quads,
            sub_quads,
            sub_poly_tris,
            cached_attrs: RwLock::new(None),
        }
    }

    fn eval_attrs(
        &self,
        in_uvs: &[Vec2],
        in_weights: &[RegionWeights],
    ) -> (Vec<Vec2>, Vec<RegionWeights>) {
        let offsets = &self.attr_row_offsets;
        let cols = &self.attr_col_indices;
        let wts = &self.attr_col_weights;
        let mut out_uvs = Vec::with_capacity(self.out_verts);
        let mut out_weights = Vec::with_capacity(self.out_verts);
        let clamp_new = self.levels > 0;
        for r in 0..self.out_verts {
            let start = offsets[r] as usize;
            let end = offsets[r + 1] as usize;
            let mut su = Vec2::ZERO;
            let mut sw = RegionWeights::default();
            for k in start..end {
                let col = cols[k] as usize;
                let w = wts[k];
                su += in_uvs[col] * w;
                sw = sw.add(in_weights[col].scale(w));
            }
            out_uvs.push(su);
            out_weights.push(if clamp_new && r >= self.in_verts {
                sw.clamped()
            } else {
                sw
            });
        }
        (out_uvs, out_weights)
    }

    fn evaluate(&self, cage: &ControlCage) -> SubdividedMesh {
        // 1. Contiguous CSR SpMV for vertex positions (zero HashMap allocations).
        let in_v = &cage.vertices;
        let offsets = &self.pos_row_offsets;
        let cols = &self.pos_col_indices;
        let wts = &self.pos_col_weights;
        let mut positions = Vec::with_capacity(self.out_verts);
        for r in 0..self.out_verts {
            let start = offsets[r] as usize;
            let end = offsets[r + 1] as usize;
            let mut acc = Vec3::ZERO;
            for k in start..end {
                acc += in_v[cols[k] as usize] * wts[k];
            }
            positions.push(acc);
        }

        // 2. Attributes (uvs & weights): fast-path cache hit when input uvs/weights match.
        let (uvs, weights) = if cage.uvs.len() == self.in_verts && cage.weights.len() == self.in_verts
        {
            let uh = hash_uvs(&cage.uvs);
            let wh = hash_weights(&cage.weights);
            let hit = self
                .cached_attrs
                .read()
                .ok()
                .and_then(|guard| {
                    guard.as_ref().and_then(|c| {
                        if c.uvs_hash == uh
                            && c.weights_hash == wh
                            && c.in_uvs == cage.uvs
                            && c.in_weights == cage.weights
                        {
                            Some((c.out_uvs.clone(), c.out_weights.clone()))
                        } else {
                            None
                        }
                    })
                });
            if let Some(cached) = hit {
                cached
            } else {
                let (out_uvs, out_weights) = self.eval_attrs(&cage.uvs, &cage.weights);
                if let Ok(mut guard) = self.cached_attrs.write() {
                    *guard = Some(CachedSubdAttrs {
                        uvs_hash: uh,
                        weights_hash: wh,
                        in_uvs: cage.uvs.clone(),
                        in_weights: cage.weights.clone(),
                        out_uvs: out_uvs.clone(),
                        out_weights: out_weights.clone(),
                    });
                }
                (out_uvs, out_weights)
            }
        } else {
            let inferred_uvs = if cage.uvs.len() == self.in_verts {
                cage.uvs.clone()
            } else {
                auto_uvs(&cage.vertices)
            };
            let inferred_weights = if cage.weights.len() == self.in_verts {
                cage.weights.clone()
            } else {
                cage.vertices
                    .iter()
                    .zip(&self.in_boundary_mask)
                    .map(|(&p, &is_b)| RegionWeights::infer_from_local_pos(p, is_b))
                    .collect()
            };
            self.eval_attrs(&inferred_uvs, &inferred_weights)
        };

        // 3. Triangulate quads along their shorter diagonal for balanced aspect ratios.
        let mut indices =
            Vec::with_capacity(self.sub_quads.len() * 6 + self.sub_poly_tris.len() * 3);
        if self.all_quads || self.levels > 0 {
            for &[a, b, c, d] in &self.sub_quads {
                let d_ac = positions[a as usize].distance_squared(positions[c as usize]);
                let d_bd = positions[b as usize].distance_squared(positions[d as usize]);
                if d_ac <= d_bd {
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                } else {
                    indices.extend_from_slice(&[a, b, d, b, c, d]);
                }
            }
        } else {
            // Preserve exact original face order when `levels == 0` has mixed polygon faces.
            for f in &cage.faces {
                let m = f.len();
                if m == 4 {
                    let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
                    let d_ac = positions[a as usize].distance_squared(positions[c as usize]);
                    let d_bd = positions[b as usize].distance_squared(positions[d as usize]);
                    if d_ac <= d_bd {
                        indices.extend_from_slice(&[a, b, c, a, c, d]);
                    } else {
                        indices.extend_from_slice(&[a, b, d, b, c, d]);
                    }
                } else if m >= 3 {
                    for i in 1..(m - 1) {
                        indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                    }
                }
            }
        }

        // 4. Welded area-weighted smooth normals.
        let mut normals = vec![Vec3::ZERO; positions.len()];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let p0 = positions[i0];
            let fn_ = (positions[i1] - p0).cross(positions[i2] - p0);
            normals[i0] += fn_;
            normals[i1] += fn_;
            normals[i2] += fn_;
        }
        for n in &mut normals {
            *n = n.try_normalize().unwrap_or(Vec3::Y);
        }

        SubdividedMesh {
            positions,
            normals,
            indices,
            uvs,
            weights,
        }
    }
}

static SUBD_STENCIL_CACHE: OnceLock<RwLock<Vec<Arc<SubdStencil>>>> = OnceLock::new();

fn get_or_build_stencil(cage: &ControlCage, levels: u8) -> Arc<SubdStencil> {
    let in_verts = cage.vertices.len();
    let canon_creases = canonicalize_creases(&cage.creases);
    let topo_hash = hash_topology(in_verts, levels, &cage.faces, &canon_creases);
    let cache = SUBD_STENCIL_CACHE.get_or_init(|| RwLock::new(Vec::new()));

    if let Ok(guard) = cache.read()
        && let Some(found) = guard
            .iter()
            .find(|s| s.matches(topo_hash, in_verts, levels, &cage.faces, &canon_creases))
    {
        return Arc::clone(found);
    }

    let built = Arc::new(SubdStencil::build(
        topo_hash,
        in_verts,
        &cage.faces,
        &canon_creases,
        levels,
    ));

    if let Ok(mut guard) = cache.write() {
        if let Some(found) = guard
            .iter()
            .find(|s| s.matches(topo_hash, in_verts, levels, &cage.faces, &canon_creases))
        {
            return Arc::clone(found);
        }
        if guard.len() >= SUBD_CACHE_MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }

    built
}

impl ControlCage {
    /// Clean, bilaterally symmetric pure-quad starter cage (`9 x 11 = 99`
    /// vertices, `80` quads) ready to import into Blender and sculpt.
    #[must_use]
    pub fn starter_cage() -> Self {
        const NX: usize = 9;
        const NZ: usize = 11;
        let half_w = 0.34f32;
        let half_l = 0.50f32;
        let depth = 0.11f32;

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

        let mut vertices = Vec::with_capacity(NX * NZ);
        let mut weights = Vec::with_capacity(NX * NZ);
        let mut uvs = Vec::with_capacity(NX * NZ);

        for j in 0..NZ {
            let v = j as f32 / (NZ - 1) as f32;
            let s = -1.0 + 2.0 * v; // -1 posterior -> +1 anterior
            let z = s * half_l;
            let wv = smoothstep(0.0, 0.22, v) * (1.0 - smoothstep(0.78, 1.0, v));

            for i in 0..NX {
                let u = i as f32 / (NX - 1) as f32;
                let r = -1.0 + 2.0 * u; // -1 right -> +1 left
                let x = r * half_w;
                let ar = r.abs();
                let wu = 1.0 - smoothstep(0.75, 1.0, ar);
                let edge_w = wu * wv;
                let is_border = i == 0 || i == NX - 1 || j == 0 || j == NZ - 1;

                // Gentle, organic low-frequency forms (no sharp fins or cliffs).
                let mons = c2(r / 0.78) * c2((s - 0.48) / 0.36);
                let outer = c2((ar - 0.36) / 0.32) * c2((s - 0.04) / 0.62);
                let inner = c2((ar - 0.16) / 0.18) * c2((s - 0.02) / 0.42);
                let hood = c2(r / 0.30) * c2((s - 0.28) / 0.22);
                let vest = c2(r / 0.16) * c2((s + 0.04) / 0.28);
                let ap = c2(r / 0.11) * c2((s + 0.04) / 0.20);
                let post = c2((r / 0.28).hypot((s + 0.56) / 0.24));

                let h = 0.50 * mons + 0.42 * outer + 0.24 * inner + 0.28 * hood
                    - 0.26 * vest
                    - 0.20 * post;
                let y = h * depth * edge_w;

                vertices.push(Vec3::new(x, y, z));
                uvs.push(Vec2::new(u, v));
                weights.push(
                    RegionWeights {
                        rim: if is_border { 1.0 } else { 0.0 },
                        mons: mons * edge_w,
                        outer_fold: outer * edge_w,
                        inner_fold: inner * edge_w,
                        hood: hood * edge_w,
                        vestibule: vest * edge_w,
                        aperture_rim: ap * edge_w,
                        posterior_recess: post * edge_w,
                    }
                    .clamped(),
                );
            }
        }

        let mut faces = Vec::with_capacity((NX - 1) * (NZ - 1));
        for j in 0..(NZ - 1) {
            for i in 0..(NX - 1) {
                let a = (j * NX + i) as u32;
                let b = a + 1;
                let c = a + NX as u32;
                let d = c + 1;
                // Winding [a, c, d, b] yields (+Z) x (+X) = +Y outward normals.
                faces.push(vec![a, c, d, b]);
            }
        }

        Self {
            vertices,
            faces,
            weights,
            creases: Vec::new(),
            uvs,
        }
    }

    /// Parses a Wavefront `.obj` control cage (`v`, `vt`, `f`, `g`/`o`/`usemtl`,
    /// and optional `# crease <a> <b> <weight>` directives).
    pub fn from_obj(src: &str) -> Result<Self, CageParseError> {
        let mut vertices = Vec::new();
        let mut raw_uvs = Vec::new();
        let mut faces = Vec::new();
        let mut face_uvs = Vec::new();
        let mut face_groups: Vec<RegionWeights> = Vec::new();
        let mut creases = Vec::new();
        let mut current_group = RegionWeights::default();
        let mut saw_named_group = false;

        for (idx, raw_line) in src.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# crease ") {
                let mut parts = rest.split_whitespace();
                if let (Some(a), Some(b), Some(w)) = (parts.next(), parts.next(), parts.next())
                    && let (Ok(ai), Ok(bi), Ok(wf)) =
                        (a.parse::<u32>(), b.parse::<u32>(), w.parse::<f32>())
                    && wf.is_finite()
                {
                    creases.push((ai, bi, wf.clamp(0.0, 4.0)));
                }
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let mut tokens = line.split_whitespace();
            let Some(head) = tokens.next() else {
                continue;
            };
            match head {
                "v" => {
                    let (Some(xs), Some(ys), Some(zs)) =
                        (tokens.next(), tokens.next(), tokens.next())
                    else {
                        return Err(CageParseError::InvalidVertex { line: line_no });
                    };
                    let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    else {
                        return Err(CageParseError::InvalidVertex { line: line_no });
                    };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err(CageParseError::NonFinite { line: line_no });
                    }
                    vertices.push(Vec3::new(x, y, z));
                }
                "vt" => {
                    if let (Some(us), Some(vs)) = (tokens.next(), tokens.next())
                        && let (Ok(u), Ok(v)) = (us.parse::<f32>(), vs.parse::<f32>())
                        && u.is_finite()
                        && v.is_finite()
                    {
                        raw_uvs.push(Vec2::new(u, v));
                    }
                }
                "g" | "o" | "usemtl" => {
                    let name = tokens.collect::<Vec<_>>().join(" ");
                    let w = RegionWeights::from_group_name(&name);
                    if !w.is_zero() {
                        saw_named_group = true;
                    }
                    current_group = w;
                }
                "f" => {
                    let mut fverts = Vec::new();
                    let mut fuv = Vec::new();
                    for tok in tokens {
                        let mut segs = tok.split('/');
                        let Some(v_tok) = segs.next() else {
                            return Err(CageParseError::InvalidFace { line: line_no });
                        };
                        let Ok(v_idx) = v_tok.parse::<i64>() else {
                            return Err(CageParseError::InvalidFace { line: line_no });
                        };
                        let resolved_v = if v_idx > 0 {
                            v_idx - 1
                        } else if v_idx < 0 {
                            vertices.len() as i64 + v_idx
                        } else {
                            return Err(CageParseError::IndexOutOfRange {
                                line: line_no,
                                index: v_idx,
                            });
                        };
                        if resolved_v < 0 || resolved_v as usize >= vertices.len() {
                            return Err(CageParseError::IndexOutOfRange {
                                line: line_no,
                                index: v_idx,
                            });
                        }
                        fverts.push(resolved_v as u32);
                        if let Some(vt_tok) = segs.next()
                            && !vt_tok.is_empty()
                            && let Ok(vt_idx) = vt_tok.parse::<i64>()
                        {
                            let r_vt = if vt_idx > 0 {
                                vt_idx - 1
                            } else {
                                raw_uvs.len() as i64 + vt_idx
                            };
                            if r_vt >= 0 && (r_vt as usize) < raw_uvs.len() {
                                fuv.push(raw_uvs[r_vt as usize]);
                            }
                        }
                    }
                    if fverts.len() < 3 {
                        return Err(CageParseError::DegenerateFace { line: line_no });
                    }
                    faces.push(fverts);
                    face_uvs.push(fuv);
                    face_groups.push(current_group);
                }
                _ => {}
            }
        }

        if vertices.is_empty() || faces.is_empty() {
            return Err(CageParseError::EmptyMesh);
        }

        // Validate crease indices cleanly.
        creases.retain(|&(a, b, _)| (a as usize) < vertices.len() && (b as usize) < vertices.len() && a != b);

        // Assign UVs per vertex (from `vt` if available, else auto planar UV).
        let mut uvs = auto_uvs(&vertices);
        if !raw_uvs.is_empty() {
            let mut uv_acc = vec![Vec2::ZERO; vertices.len()];
            let mut uv_cnt = vec![0u32; vertices.len()];
            for (f, fuv) in faces.iter().zip(&face_uvs) {
                if fuv.len() == f.len() {
                    for (&vi, &uv) in f.iter().zip(fuv) {
                        uv_acc[vi as usize] += uv;
                        uv_cnt[vi as usize] += 1;
                    }
                }
            }
            for i in 0..vertices.len() {
                if uv_cnt[i] > 0 {
                    uvs[i] = uv_acc[i] / uv_cnt[i] as f32;
                }
            }
        }

        // Assign semantic weights from positional fallback + group overrides.
        let boundary = boundary_vertex_mask(vertices.len(), &faces);
        let mut weights: Vec<RegionWeights> = vertices
            .iter()
            .zip(&boundary)
            .map(|(&p, &is_b)| RegionWeights::infer_from_local_pos(p, is_b))
            .collect();
        if saw_named_group {
            for (f, &gw) in faces.iter().zip(&face_groups) {
                if !gw.is_zero() {
                    for &vi in f {
                        let w = &mut weights[vi as usize];
                        *w = w.max_componentwise(gw).clamped();
                    }
                }
            }
        }

        Ok(Self {
            vertices,
            faces,
            weights,
            creases,
            uvs,
        })
    }

    /// Exports this control cage as a Blender-ready Wavefront `.obj` string.
    #[must_use]
    pub fn to_obj(&self) -> String {
        let mut out = String::new();
        out.push_str("# genny-pelvis Catmull-Clark control cage\n");
        out.push_str("# Local space (units of ischial_span_m): +X left, +Y outward, +Z anterior\n");
        out.push_str("# Semantic face groups: rim, mons, outer_fold, inner_fold, hood, vestibule, aperture_rim, posterior_recess\n");
        out.push_str("# Optional crease edges: # crease <v0_zero_based> <v1_zero_based> <weight>\n");
        for p in &self.vertices {
            out.push_str(&format!("v {:.6} {:.6} {:.6}\n", p.x, p.y, p.z));
        }
        for uv in &self.uvs {
            out.push_str(&format!("vt {:.6} {:.6}\n", uv.x, uv.y));
        }
        for &(a, b, w) in &self.creases {
            out.push_str(&format!("# crease {a} {b} {w:.4}\n"));
        }
        let has_uvs = self.uvs.len() == self.vertices.len();
        let mut last_group = "";
        for f in &self.faces {
            if f.is_empty() {
                continue;
            }
            let mut avg = RegionWeights::default();
            for &vi in f {
                if let Some(&w) = self.weights.get(vi as usize) {
                    avg = avg.add(w);
                }
            }
            let group = avg.scale(1.0 / f.len() as f32).dominant_group_name();
            if group != last_group {
                out.push_str(&format!("g {group}\n"));
                last_group = group;
            }
            out.push('f');
            for &vi in f {
                let idx = vi + 1;
                if has_uvs {
                    out.push_str(&format!(" {idx}/{idx}"));
                } else {
                    out.push_str(&format!(" {idx}"));
                }
            }
            out.push('\n');
        }
        out
    }

    /// Runs `levels` (clamped `0..=4`) of pure-Rust Catmull-Clark subdivision
    /// with semi-sharp creases and smooth linear interpolation of UVs and
    /// [`RegionWeights`], then triangulates consistently with area-weighted
    /// welded vertex normals.
    ///
    /// Uses a precomputed contiguous CSR subdivision stencil cached by
    /// `(in_verts, levels, face topology, creases)` so repeated evaluations of
    /// deformed cages execute as a pure sparse matrix-vector multiply with zero
    /// `HashMap` allocations.
    #[must_use]
    pub fn subdivide(&self, levels: u8) -> SubdividedMesh {
        let levels = levels.min(4);
        if self.vertices.is_empty() || self.faces.is_empty() {
            let weights = if self.weights.len() == self.vertices.len() {
                self.weights.clone()
            } else {
                self.vertices
                    .iter()
                    .map(|&p| RegionWeights::infer_from_local_pos(p, false))
                    .collect()
            };
            let uvs = if self.uvs.len() == self.vertices.len() {
                self.uvs.clone()
            } else {
                auto_uvs(&self.vertices)
            };
            return SubdividedMesh {
                normals: vec![Vec3::Y; self.vertices.len()],
                positions: self.vertices.clone(),
                indices: Vec::new(),
                uvs,
                weights,
            };
        }

        let stencil = get_or_build_stencil(self, levels);
        stencil.evaluate(self)
    }
}
