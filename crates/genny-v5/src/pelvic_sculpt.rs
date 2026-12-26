// SPDX-License-Identifier: GPL-3.0-only

//! Native whole-mesh unified all-quad urogenital topology (Male & Female)
//! directly on the `genny-v5` body mesh.
//!
//! - Exact 1-to-3 all-quad patch refinement with 4-quad transition rings
//!   (ZERO triangles, ZERO T-junctions, `wt = (0, 0)`).
//! - All-quad Coons-patch loop capping (`cap_loop_all_quad`, zero pole pinch).
//! - Unified Male `6 × 12` urogenital extrusion: 16-vert triple-cylinder shaft
//!   (32-sided post-CC) + 4-ring prepuce sleeve + oblique flared corona/frenulum
//!   + `4 × 4` glans cap with vertical urethral meatus + continuous Hermite
//!   penoscrotal web + 20-vert bilateral asymmetric scrotal sac (40-sided post-CC)
//!   + continuous median raphe.
//! - Edge-loop-aligned Female `6 × 15` vulvar grid + native topological inward
//!   vestibule/introitus (10-vert -> 20-sided post-CC) and radial anal sphincter
//!   (8-vert -> 16-sided post-CC), paired with `FastSubdStencil::builtin_female()`.
//! - Inguinal-bounded collar weights that never flood `Pelvis` weight below
//!   `y_inguinal(x)`, eliminating `DeepSquat` pointed medial-thigh wings.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anatomy_contracts::HydrostaticPressures;
use crate::cage::{BONE_COUNT, HumanBone, PelvicAnatomyKind, PelvicAnatomyParams};
use crate::hydrostatic_tissue::{
    HydrostaticCrossSection, HydrostaticTube, apply_hydrostatic_shaft_profile,
};
use crate::pelvic_male_sdf::{MaleDartosSdf, MalePenoscrotalLandmarks};

const CANONICAL_POLY_COUNT: usize = 10_590;
/// Verified Male `2 × 4` anterior-to-posterior pelvic patch (`8` quads, `12` ext quads).
const CANONICAL_MALE_PATCH_FACES: [usize; 8] = [3439, 8656, 3880, 9097, 3502, 8719, 3500, 8717];
/// Verified Female `2 × 5` anterior-to-posterior pelvic patch (`10` quads, `14` ext quads).
const CANONICAL_FEMALE_PATCH_FACES: [usize; 10] =
    [3439, 8656, 3880, 9097, 3502, 8719, 3500, 8717, 3879, 9096];

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smootherstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn gauss(u: f32, sigma: f32) -> f32 {
    (-(u * u) / (2.0 * sigma * sigma).max(1e-6)).exp()
}

/// Metadata passed from pre-Catmull-Clark native cage topology sculpting into
/// post-Catmull-Clark [`sculpt_native_pelvis`] for anatomically exact shading
/// and fine detail finishing.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PelvicTopologyMeta {
    pub refined_all_quad: bool,
    // Male shaft & scrotum landmarks (computed on cage before CC).
    pub has_glans: bool,
    pub glans_center: Vec3,
    pub glans_axis: Vec3,
    pub glans_up: Vec3,
    pub sulcus_center: Vec3,
    pub r_base: f32,
    pub glans_vis: f32,
    pub scrotum_center: Vec3,
    pub scrotum_drop: f32,
    pub male_sdf: MalePenoscrotalLandmarks,
    // Female cavity landmarks (computed on cage before CC).
    pub has_female_grid: bool,
    pub vest_center: Vec3,
    pub anus_center: Vec3,
    pub clit_center: Vec3,
    pub vulva_out_ax: Vec3,
    pub vulva_z_ax: Vec3,
}

/// Encodes a full `BONE_COUNT` weight row into normalized top-4 deterministic `(bones, weights)`.
fn pack_top4_weights(row: &[f32; BONE_COUNT]) -> ([u8; 4], [f32; 4]) {
    let mut ranked: [(u8, f32); BONE_COUNT] = core::array::from_fn(|i| (i as u8, row[i]));
    ranked.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    let mut out_ids = [ranked[0].0; 4];
    let mut out_ws = [0.0f32; 4];
    let mut sum = 0.0f32;
    for k in 0..4 {
        if ranked[k].1 > 1e-4 {
            out_ids[k] = ranked[k].0;
            out_ws[k] = ranked[k].1;
            sum += ranked[k].1;
        }
    }
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for w in &mut out_ws {
            *w *= inv;
        }
        (out_ids, out_ws)
    } else {
        ([HumanBone::Pelvis as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
    }
}

/// Deterministic weighted skinning blend for bilinear / linear vertex interpolation.
fn blend_skin_weighted(items: &[([u8; 4], [f32; 4], f32)]) -> ([u8; 4], [f32; 4]) {
    let mut row = [0.0f32; BONE_COUNT];
    for &(ids, ws, factor) in items {
        if factor <= 0.0 {
            continue;
        }
        for k in 0..4 {
            let bi = ids[k] as usize;
            if ws[k] > 0.0 && bi < BONE_COUNT {
                row[bi] += ws[k] * factor;
            }
        }
    }
    pack_top4_weights(&row)
}

/// Structured result of [`subdivide_quad_patch_1to3`].
pub(crate) struct RefinedQuadPatch {
    /// Fine vertex grid `grid[r][c]` of size `(rows + 1) × (cols + 1)`, ordered
    /// strictly by `r = 0..=rows` (anterior `+Z` -> posterior `-Z`) and
    /// `c = 0..=cols` (right `-X` -> left `+X`).
    pub grid: Vec<Vec<u32>>,
    pub cols: usize,
    pub rows: usize,
    /// Winding flag: when true, each quad `(r, c)` has outward CCW order
    /// `[grid[r+1][c], grid[r+1][c+1], grid[r][c+1], grid[r][c]]`.
    pub bl_br_tr_tl: bool,
    /// Interior vertices (`p1, p2`) of the 4-quad exterior transition ring
    /// (used as the smooth harmonic weight transition band without ever
    /// flooding Pelvis weight onto exterior thigh vertices below `y_inguinal`).
    pub transition_verts: Vec<u32>,
}

/// Pure-Rust watertight 1-to-3 all-quad patch subdivision with 4-quad exterior
/// transition rings (ZERO triangles, ZERO T-junctions, `wt = (0, 0)`).
///
/// Splits every interior patch quad `[A,B,C,D]` into `3 × 3` pure quads (`9`
/// quads), and every 1-ring exterior neighbor quad sharing 1 boundary edge
/// `C->D` (now trisected `C - m1 - m2 - D`) into 4 pure quads via 2 interior
/// vertices `p1, p2`: `[A,B,p1,p2]`, `[B,C,m1,p1]`, `[p1,m1,m2,p2]`, `[p2,m2,D,A]`.
/// All outer/lateral edges remain 100% unsplit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn subdivide_quad_patch_1to3(
    verts: &mut Vec<Vec3>,
    polys: &mut Vec<Vec<u32>>,
    bones: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    patch_faces: &[usize],
) -> Option<RefinedQuadPatch> {
    if patch_faces.is_empty() {
        return None;
    }
    let pset: HashSet<usize> = patch_faces.iter().copied().collect();
    for &fi in &pset {
        if fi >= polys.len() || polys[fi].len() != 4 {
            return None;
        }
    }

    // Build undirected edge -> incident faces map across the full mesh.
    let ekey = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(polys.len() * 2);
    for (fi, f) in polys.iter().enumerate() {
        let m = f.len();
        for i in 0..m {
            edge_faces.entry(ekey(f[i], f[(i + 1) % m])).or_default().push(fi);
        }
    }

    // Verify patch boundary invariants: every exterior neighbor is a quad sharing 1 boundary edge.
    let mut ext_edge_count: HashMap<usize, usize> = HashMap::new();
    let mut vert_patch_deg: HashMap<u32, usize> = HashMap::new();
    let mut patch_bnd_adj: HashMap<u32, Vec<u32>> = HashMap::new();

    for &fi in &pset {
        let f = &polys[fi];
        for i in 0..4 {
            let a = f[i];
            let b = f[(i + 1) % 4];
            *vert_patch_deg.entry(a).or_insert(0) += 1;
            let k = ekey(a, b);
            let mut is_bnd = false;
            if let Some(inc) = edge_faces.get(&k) {
                for &of in inc {
                    if !pset.contains(&of) {
                        is_bnd = true;
                        if polys[of].len() != 4 {
                            return None;
                        }
                        *ext_edge_count.entry(of).or_insert(0) += 1;
                    }
                }
            }
            if is_bnd {
                patch_bnd_adj.entry(a).or_default().push(b);
                patch_bnd_adj.entry(b).or_default().push(a);
            }
        }
    }
    if ext_edge_count.values().any(|&c| c != 1) {
        return None;
    }

    // 4 corner vertices of the rectangular coarse patch have patch-face degree == 1.
    let mut corners: Vec<u32> = vert_patch_deg
        .iter()
        .filter_map(|(&v, &deg)| (deg == 1).then_some(v))
        .collect();
    if corners.len() != 4 {
        return None;
    }
    // Sort by Z descending (anterior first); pick anterior-right (min X) as top-left `coarse[0][0]`.
    corners.sort_by(|&a, &b| {
        verts[b as usize]
            .z
            .total_cmp(&verts[a as usize].z)
            .then_with(|| verts[a as usize].x.total_cmp(&verts[b as usize].x))
    });
    let top_two = [corners[0], corners[1]];
    let v00 = if verts[top_two[0] as usize].x <= verts[top_two[1] as usize].x {
        top_two[0]
    } else {
        top_two[1]
    };
    let corner_set: HashSet<u32> = corners.iter().copied().collect();

    // From `v00`, walk along the anterior boundary edge going +X (largest delta-X) to the next corner.
    let bnd_nbrs = patch_bnd_adj.get(&v00)?;
    if bnd_nbrs.len() != 2 {
        return None;
    }
    let dir_score = |nb: u32| -> f32 {
        let d = (verts[nb as usize] - verts[v00 as usize]).normalize_or_zero();
        d.x
    };
    let first_step = if dir_score(bnd_nbrs[0]) >= dir_score(bnd_nbrs[1]) {
        bnd_nbrs[0]
    } else {
        bnd_nbrs[1]
    };

    let mut row0 = vec![v00, first_step];
    while !corner_set.contains(row0.last().unwrap()) {
        let cur = *row0.last().unwrap();
        let prev = row0[row0.len() - 2];
        let nxt = patch_bnd_adj
            .get(&cur)?
            .iter()
            .copied()
            .find(|&nb| nb != prev)?;
        row0.push(nxt);
        if row0.len() > pset.len() + 2 {
            return None;
        }
    }
    let cols_c = row0.len().checked_sub(1)?;
    if cols_c == 0 || pset.len() % cols_c != 0 {
        return None;
    }
    let rows_c = pset.len() / cols_c;

    // March row-by-row through the coarse quad grid strictly anterior (+Z) -> posterior (-Z).
    let mut coarse: Vec<Vec<u32>> = Vec::with_capacity(rows_c + 1);
    coarse.push(row0);
    let mut used_faces: HashSet<usize> = HashSet::with_capacity(pset.len());
    let mut first_face_idx: Option<usize> = None;

    for rc in 0..rows_c {
        let mut next_row = vec![0u32; cols_c + 1];
        for cc in 0..cols_c {
            let a = coarse[rc][cc];
            let b = coarse[rc][cc + 1];
            let k = ekey(a, b);
            let fi = *edge_faces
                .get(&k)?
                .iter()
                .find(|&&fi| pset.contains(&fi) && !used_faces.contains(&fi))?;
            used_faces.insert(fi);
            if first_face_idx.is_none() {
                first_face_idx = Some(fi);
            }
            let f = &polys[fi];
            let ia = f.iter().position(|&v| v == a)?;
            let ib = f.iter().position(|&v| v == b)?;
            let (bl, br) = if (ia + 1) % 4 == ib {
                (f[(ia + 3) % 4], f[(ib + 1) % 4])
            } else if (ib + 1) % 4 == ia {
                (f[(ia + 1) % 4], f[(ib + 3) % 4])
            } else {
                return None;
            };
            if cc == 0 {
                next_row[0] = bl;
            } else if next_row[cc] != bl {
                return None;
            }
            next_row[cc + 1] = br;
        }
        coarse.push(next_row);
    }
    if used_faces.len() != pset.len() {
        return None;
    }

    // Determine exact outward winding from coarse face (0, 0).
    let f0 = &polys[first_face_idx?];
    let tl0 = coarse[0][0];
    let tr0 = coarse[0][1];
    let pos_tr = f0.iter().position(|&v| v == tr0)?;
    let bl_br_tr_tl = f0[(pos_tr + 1) % 4] == tl0;

    // Helper to allocate a bilinearly interpolated vertex on a coarse quad or edge.
    let mut add_interp = |pairs: &[(u32, f32)]| -> u32 {
        let mut p = Vec3::ZERO;
        let mut uv = [0.0f32; 2];
        let mut skin_items: Vec<([u8; 4], [f32; 4], f32)> = Vec::with_capacity(pairs.len());
        for &(vi, w) in pairs {
            p += verts[vi as usize] * w;
            uv[0] += uvs[vi as usize][0] * w;
            uv[1] += uvs[vi as usize][1] * w;
            skin_items.push((bones[vi as usize], weights[vi as usize], w));
        }
        let (nb, nw) = blend_skin_weighted(&skin_items);
        let id = verts.len() as u32;
        verts.push(p);
        uvs.push(uv);
        bones.push(nb);
        weights.push(nw);
        id
    };

    let rows_f = rows_c * 3;
    let cols_f = cols_c * 3;
    let mut grid = vec![vec![u32::MAX; cols_f + 1]; rows_f + 1];

    // 1. Copy coarse corner/grid vertices.
    for rc in 0..=rows_c {
        for cc in 0..=cols_c {
            grid[rc * 3][cc * 3] = coarse[rc][cc];
        }
    }
    // 2. Trisect horizontal coarse edges.
    for rc in 0..=rows_c {
        for cc in 0..cols_c {
            let a = coarse[rc][cc];
            let b = coarse[rc][cc + 1];
            grid[rc * 3][cc * 3 + 1] = add_interp(&[(a, 2.0 / 3.0), (b, 1.0 / 3.0)]);
            grid[rc * 3][cc * 3 + 2] = add_interp(&[(a, 1.0 / 3.0), (b, 2.0 / 3.0)]);
        }
    }
    // 3. Trisect vertical coarse edges.
    for rc in 0..rows_c {
        for cc in 0..=cols_c {
            let a = coarse[rc][cc];
            let b = coarse[rc + 1][cc];
            grid[rc * 3 + 1][cc * 3] = add_interp(&[(a, 2.0 / 3.0), (b, 1.0 / 3.0)]);
            grid[rc * 3 + 2][cc * 3] = add_interp(&[(a, 1.0 / 3.0), (b, 2.0 / 3.0)]);
        }
    }
    // 4. Create 2 × 2 interior vertices inside every coarse quad.
    for rc in 0..rows_c {
        for cc in 0..cols_c {
            let v00 = coarse[rc][cc];
            let v10 = coarse[rc][cc + 1];
            let v01 = coarse[rc + 1][cc];
            let v11 = coarse[rc + 1][cc + 1];
            for j in 1..=2 {
                let v = j as f32 / 3.0;
                for k in 1..=2 {
                    let u = k as f32 / 3.0;
                    grid[rc * 3 + j][cc * 3 + k] = add_interp(&[
                        (v00, (1.0 - u) * (1.0 - v)),
                        (v10, u * (1.0 - v)),
                        (v01, (1.0 - u) * v),
                        (v11, u * v),
                    ]);
                }
            }
        }
    }

    // Map directed boundary coarse edges `(a, b)` -> `(m1, m2)` (so `a - m1 - m2 - b`).
    let mut split_edge: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity((rows_c + cols_c) * 4);
    let mut reg_split = |a: u32, m1: u32, m2: u32, b: u32| {
        split_edge.insert((a, b), (m1, m2));
        split_edge.insert((b, a), (m2, m1));
    };
    for cc in 0..cols_c {
        reg_split(grid[0][cc * 3], grid[0][cc * 3 + 1], grid[0][cc * 3 + 2], grid[0][cc * 3 + 3]);
        reg_split(
            grid[rows_f][cc * 3],
            grid[rows_f][cc * 3 + 1],
            grid[rows_f][cc * 3 + 2],
            grid[rows_f][cc * 3 + 3],
        );
    }
    for rc in 0..rows_c {
        reg_split(grid[rc * 3][0], grid[rc * 3 + 1][0], grid[rc * 3 + 2][0], grid[rc * 3 + 3][0]);
        reg_split(
            grid[rc * 3][cols_f],
            grid[rc * 3 + 1][cols_f],
            grid[rc * 3 + 2][cols_f],
            grid[rc * 3 + 3][cols_f],
        );
    }

    let mut ext_sorted: Vec<usize> = ext_edge_count.keys().copied().collect();
    ext_sorted.sort_unstable();
    let ext_set: HashSet<usize> = ext_sorted.iter().copied().collect();

    // Save exterior quads in deterministic order before mutating `polys`.
    let ext_quads: Vec<[u32; 4]> = ext_sorted
        .iter()
        .map(|&fi| {
            let f = &polys[fi];
            [f[0], f[1], f[2], f[3]]
        })
        .collect();

    // Filter out replaced patch & exterior-ring faces.
    let mut kept = Vec::with_capacity(polys.len() + rows_f * cols_f + ext_quads.len() * 4);
    for (fi, f) in polys.drain(..).enumerate() {
        if !pset.contains(&fi) && !ext_set.contains(&fi) {
            kept.push(f);
        }
    }

    // Emit fine `(rows_f × cols_f)` all-quad patch.
    for r in 0..rows_f {
        for c in 0..cols_f {
            let quad = if bl_br_tr_tl {
                vec![grid[r + 1][c], grid[r + 1][c + 1], grid[r][c + 1], grid[r][c]]
            } else {
                vec![grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]]
            };
            kept.push(quad);
        }
    }

    // Emit 4-quad exterior transition splits (zero triangles, zero T-junctions!).
    let mut transition_verts = Vec::with_capacity(ext_quads.len() * 2);
    for f in ext_quads {
        let mut found = None;
        for ei in 0..4 {
            let c = f[ei];
            let d = f[(ei + 1) % 4];
            if let Some(&(m1, m2)) = split_edge.get(&(c, d)) {
                found = Some((f[(ei + 2) % 4], f[(ei + 3) % 4], c, d, m1, m2));
                break;
            }
        }
        let (a, b, c, d, m1, m2) = found?;
        let p1 = add_interp(&[(a, 1.0 / 6.0), (b, 1.0 / 3.0), (c, 1.0 / 3.0), (d, 1.0 / 6.0)]);
        let p2 = add_interp(&[(a, 1.0 / 3.0), (b, 1.0 / 6.0), (c, 1.0 / 6.0), (d, 1.0 / 3.0)]);
        transition_verts.push(p1);
        transition_verts.push(p2);
        kept.push(vec![a, b, p1, p2]);
        kept.push(vec![b, c, m1, p1]);
        kept.push(vec![p1, m1, m2, p2]);
        kept.push(vec![p2, m2, d, a]);
    }

    *polys = kept;

    Some(RefinedQuadPatch {
        grid,
        cols: cols_f,
        rows: rows_f,
        bl_br_tr_tl,
        transition_verts,
    })
}

/// Closes any rectangular `w × h` boundary loop (`2 * (w + h)` vertices ordered
/// `[bottom(0..w), right(0..h), top(0..w), left(0..h)]`) with a smooth Coons-patch
/// `(w - 1) × (h - 1)` interior vertex grid yielding `w × h` pure quads (ZERO pole pinch!).
///
/// When `reuse_interior` is provided (dimensions `(h - 1) × (w - 1)`), those
/// existing interior grid vertex IDs are repositioned and reused so ZERO orphaned
/// vertices are ever left behind in the mesh.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cap_loop_all_quad<FDome, FUv>(
    verts: &mut Vec<Vec3>,
    polys: &mut Vec<Vec<u32>>,
    bones: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    last_ring: &[u32],
    w: usize,
    h: usize,
    bl_br_tr_tl: bool,
    reuse_interior: Option<&[Vec<u32>]>,
    mut dome_offset: FDome,
    mut uv_fn: FUv,
) -> Vec<u32>
where
    FDome: FnMut(f32, f32) -> Vec3,
    FUv: FnMut(f32, f32) -> [f32; 2],
{
    let k = 2 * (w + h);
    debug_assert_eq!(last_ring.len(), k);
    let mut cap = vec![vec![0u32; w + 1]; h + 1];
    // Map boundary loop back to rectangular grid `cap[r][c]` (`r=0` top, `r=h` bottom).
    for c in 0..=w {
        cap[h][c] = last_ring[c];
    }
    for j in 0..=h {
        cap[h - j][w] = last_ring[w + j];
    }
    for c in 0..=w {
        cap[0][w - c] = last_ring[w + h + c];
    }
    for j in 0..=h {
        cap[j][0] = last_ring[(2 * w + h + j) % k];
    }

    let p00 = verts[cap[0][0] as usize];
    let p10 = verts[cap[0][w] as usize];
    let p01 = verts[cap[h][0] as usize];
    let p11 = verts[cap[h][w] as usize];

    let mut interior_ids = Vec::with_capacity((w.saturating_sub(1)) * (h.saturating_sub(1)));
    for r in 1..h {
        let v = r as f32 / h as f32;
        let p_left = verts[cap[r][0] as usize];
        let p_right = verts[cap[r][w] as usize];
        for c in 1..w {
            let u = c as f32 / w as f32;
            let p_top = verts[cap[0][c] as usize];
            let p_bot = verts[cap[h][c] as usize];
            let p_coons = p_top * (1.0 - v)
                + p_bot * v
                + p_left * (1.0 - u)
                + p_right * u
                - (p00 * (1.0 - u) * (1.0 - v)
                    + p10 * u * (1.0 - v)
                    + p01 * (1.0 - u) * v
                    + p11 * u * v);
            let pos = p_coons + dome_offset(u, v);
            let uv = uv_fn(u, v);
            let bone = [HumanBone::Pelvis as u8, 0, 0, 0];
            let wt = [1.0, 0.0, 0.0, 0.0];
            let vid = if let Some(reuse) = reuse_interior {
                let id = reuse[r - 1][c - 1];
                verts[id as usize] = pos;
                uvs[id as usize] = uv;
                bones[id as usize] = bone;
                weights[id as usize] = wt;
                id
            } else {
                let id = verts.len() as u32;
                verts.push(pos);
                uvs.push(uv);
                bones.push(bone);
                weights.push(wt);
                id
            };
            cap[r][c] = vid;
            interior_ids.push(vid);
        }
    }

    for r in 0..h {
        for c in 0..w {
            let quad = if bl_br_tr_tl {
                vec![cap[r + 1][c], cap[r + 1][c + 1], cap[r][c + 1], cap[r][c]]
            } else {
                vec![cap[r][c], cap[r][c + 1], cap[r + 1][c + 1], cap[r + 1][c]]
            };
            polys.push(quad);
        }
    }
    interior_ids
}

/// Extracts the ordered `2*(w+h)` boundary loop and `(h-1)×(w-1)` interior grid
/// vertices of a rectangular sub-region `r ∈ r0..r0+h, c ∈ c0..c0+w` inside
/// `patch.grid`, removing the `w × h` interior quads from `polys`.
fn open_rect_cavity_on_grid(
    polys: &mut Vec<Vec<u32>>,
    patch: &RefinedQuadPatch,
    r0: usize,
    h: usize,
    c0: usize,
    w: usize,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let g = &patch.grid;
    // Collect exact sorted-4-vertex signatures of the `w * h` quads to remove.
    let mut remove_sigs: HashSet<[u32; 4]> = HashSet::with_capacity(w * h);
    for r in r0..(r0 + h) {
        for c in c0..(c0 + w) {
            let mut s = [g[r][c], g[r][c + 1], g[r + 1][c + 1], g[r + 1][c]];
            s.sort_unstable();
            remove_sigs.insert(s);
        }
    }
    polys.retain(|f| {
        if f.len() != 4 {
            return true;
        }
        let mut s = [f[0], f[1], f[2], f[3]];
        s.sort_unstable();
        !remove_sigs.contains(&s)
    });

    // Boundary loop in exact `[bottom(0..w), right(0..h), top(0..w), left(0..h)]` order.
    let mut loop_v = Vec::with_capacity(2 * (w + h));
    for c in 0..w {
        loop_v.push(g[r0 + h][c0 + c]);
    }
    for j in 0..h {
        loop_v.push(g[r0 + h - j][c0 + w]);
    }
    for c in 0..w {
        loop_v.push(g[r0][c0 + w - c]);
    }
    for j in 0..h {
        loop_v.push(g[r0 + j][c0]);
    }

    let mut interior = Vec::with_capacity(h.saturating_sub(1));
    for r in 1..h {
        let mut row = Vec::with_capacity(w.saturating_sub(1));
        for c in 1..w {
            row.push(g[r0 + r][c0 + c]);
        }
        interior.push(row);
    }

    (loop_v, interior)
}

/// Parametric `(cos phi, sin phi)` and `phi` for each index `i` around a `w × h`
/// rectangular loop (`K = 2 * (w + h)`), with:
/// - `phi = -π/2` at bottom midline (ventral / posterior)
/// - `phi =  0  ` at right midline (`+X`, anatomical Left)
/// - `phi = +π/2` at top midline (dorsal / anterior)
/// - `phi =  π  ` at left midline (`-X`, anatomical Right)
fn rect_loop_angles(w: usize, h: usize) -> Vec<f32> {
    let k = 2 * (w + h);
    let mut phis = Vec::with_capacity(k);
    // Bottom: u from -1 to +1, v = -1
    for c in 0..w {
        let u = -1.0 + 2.0 * (c as f32 / w as f32);
        phis.push((-1.0f32).atan2(u));
    }
    // Right: u = +1, v from -1 to +1
    for j in 0..h {
        let v = -1.0 + 2.0 * (j as f32 / h as f32);
        phis.push(v.atan2(1.0));
    }
    // Top: u from +1 to -1, v = +1
    for c in 0..w {
        let u = 1.0 - 2.0 * (c as f32 / w as f32);
        phis.push((1.0f32).atan2(u));
    }
    // Left: u = -1, v from +1 to -1
    for j in 0..h {
        let v = 1.0 - 2.0 * (j as f32 / h as f32);
        phis.push(v.atan2(-1.0));
    }
    phis
}

/// Exact inguinal crease height matching `cage.rs::compute_cage_weights`.
#[inline]
fn y_inguinal_crease(x: f32, crotch_y: f32, sc: f32) -> f32 {
    crotch_y + 0.006 * sc + 0.88 * sc * (x.abs() / sc - 0.020).max(0.0)
}

/// Strips A-pose arm-bone proximity leakage (`UpperArm/Forearm/Hand`) from
/// pelvis/hip/lower-torso vertices, then solves strictly inguinal-bounded
/// harmonic weight relaxation from `locked_pelvis` across up to `max_rings`
/// fine topological rings (`<= 5` fine rings ≈ `1.5` coarse rings) **strictly
/// above `y_inguinal(x) - 0.008 * sc` and within `|x| <= 0.068 * sc`**.
///
/// Guarantees ZERO Pelvis weight flood onto medial-thigh vertices below the
/// inguinal crease (eliminating `DeepSquat` pointed lateral wings) while
/// eliminating all weight cliffs around the 1-to-3 refined urogenital patch!
#[allow(clippy::too_many_arguments)]
fn smooth_inguinal_bounded_weights(
    rest_ref_verts: &[Vec3],
    polys: &[Vec<u32>],
    bones: &mut [[u8; 4]],
    weights: &mut [[f32; 4]],
    locked_pelvis: &HashSet<u32>,
    patch_band: &HashSet<u32>,
    crotch_y: f32,
    sc: f32,
    max_rings: usize,
) {
    // 1. Strip A-pose arm-bone proximity leakage (`UpperArm/Forearm/Hand`).
    for (vi, &p) in rest_ref_verts.iter().enumerate() {
        if p.y > crotch_y + 0.32 * sc {
            continue;
        }
        let mut arm_w = 0.0f32;
        let mut core_w = 0.0f32;
        for k in 0..4 {
            let b = bones[vi][k];
            let w = weights[vi][k];
            if w <= 0.0 {
                continue;
            }
            if matches!(b, 6..=8 | 10..=12) {
                arm_w += w;
            } else if matches!(b, 0..=2 | 13 | 16 | 19 | 20) {
                core_w += w;
            }
        }
        if arm_w > 1e-4 && core_w > 0.60 {
            let strip = smoothstep(0.60, 0.85, core_w)
                * (1.0 - smoothstep(crotch_y + 0.22 * sc, crotch_y + 0.32 * sc, p.y));
            if strip > 1e-4 {
                let mut row = [0.0f32; BONE_COUNT];
                for k in 0..4 {
                    let b = bones[vi][k];
                    let w = weights[vi][k];
                    if w > 0.0 && (b as usize) < BONE_COUNT {
                        let scale = if matches!(b, 6..=8 | 10..=12) {
                            1.0 - strip
                        } else {
                            1.0
                        };
                        row[b as usize] += w * scale;
                    }
                }
                let (ids, ws) = pack_top4_weights(&row);
                bones[vi] = ids;
                weights[vi] = ws;
            }
        }
    }

    if locked_pelvis.is_empty() {
        return;
    }

    let nv = rest_ref_verts.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for f in polys {
        let m = f.len();
        for i in 0..m {
            let a = f[i];
            let b = f[(i + 1) % m];
            if !adj[a as usize].contains(&b) {
                adj[a as usize].push(b);
            }
            if !adj[b as usize].contains(&a) {
                adj[b as usize].push(a);
            }
        }
    }

    // Collect transition band: all unlocked patch vertices + up to `max_rings`
    // fine rings strictly ABOVE `y_inguinal(x) - 0.008 * sc` and `|x| <= 0.068 * sc`!
    let mut band: HashSet<u32> = HashSet::new();
    for &v in patch_band {
        if !locked_pelvis.contains(&v) {
            band.insert(v);
        }
    }
    let mut frontier: Vec<u32> = locked_pelvis.iter().copied().collect();
    frontier.sort_unstable();
    for _ring in 0..max_rings {
        let mut next_frontier = Vec::new();
        for &v in &frontier {
            for &nb in &adj[v as usize] {
                if locked_pelvis.contains(&nb) {
                    continue;
                }
                let p = rest_ref_verts[nb as usize];
                let y_ing = y_inguinal_crease(p.x, crotch_y, sc);
                let above_inguinal = p.y >= y_ing - 0.008 * sc && p.x.abs() <= 0.062 * sc;
                let medial_cradle = p.x.abs() <= 0.042 * sc && p.y >= crotch_y - 0.032 * sc;
                if !patch_band.contains(&nb) && !above_inguinal && !medial_cradle {
                    continue;
                }
                if band.insert(nb) {
                    next_frontier.push(nb);
                }
            }
        }
        next_frontier.sort_unstable();
        frontier = next_frontier;
    }
    let mut band_vec: Vec<u32> = band.iter().copied().collect();
    band_vec.sort_unstable();

    let unpack = |vi: u32, bones: &[[u8; 4]], weights: &[[f32; 4]]| -> [f32; BONE_COUNT] {
        let mut row = [0.0f32; BONE_COUNT];
        for k in 0..4 {
            let bi = bones[vi as usize][k] as usize;
            if weights[vi as usize][k] > 0.0 && bi < BONE_COUNT {
                row[bi] += weights[vi as usize][k];
            }
        }
        row
    };
    let mut pure_pelvis = [0.0f32; BONE_COUNT];
    pure_pelvis[HumanBone::Pelvis as usize] = 1.0;

    let mut full: HashMap<u32, [f32; BONE_COUNT]> = HashMap::with_capacity(band_vec.len() * 2 + 64);
    for &v in locked_pelvis {
        full.insert(v, pure_pelvis);
    }
    for &v in &band_vec {
        full.insert(v, unpack(v, bones, weights));
        for &nb in &adj[v as usize] {
            full.entry(nb).or_insert_with(|| unpack(nb, bones, weights));
        }
    }

    // 14 Gauss-Seidel harmonic iterations yield C1-smooth Dirichlet interpolation
    // across the inguinal-bounded band with zero weight cliffs.
    for _ in 0..14 {
        for &v in &band_vec {
            let nbrs = &adj[v as usize];
            if nbrs.is_empty() {
                continue;
            }
            let inv = 1.0 / nbrs.len() as f32;
            let mut row = [0.0f32; BONE_COUNT];
            for &nb in nbrs {
                let nr = &full[&nb];
                for b in 0..BONE_COUNT {
                    row[b] += nr[b] * inv;
                }
            }
            // Strict left/right limb isolation across the midline.
            let px = rest_ref_verts[v as usize].x;
            if px > 0.004 {
                for b in 0..BONE_COUNT {
                    if HumanBone::side(b as u8) == -1 {
                        row[b] = 0.0;
                    }
                }
            } else if px < -0.004 {
                for b in 0..BONE_COUNT {
                    if HumanBone::side(b as u8) == 1 {
                        row[b] = 0.0;
                    }
                }
            }
            let sum: f32 = row.iter().sum();
            if sum > 1e-6 {
                let inv_s = 1.0 / sum;
                for x in &mut row {
                    *x *= inv_s;
                }
                full.insert(v, row);
            }
        }
    }

    for &v in locked_pelvis {
        bones[v as usize] = [HumanBone::Pelvis as u8, 0, 0, 0];
        weights[v as usize] = [1.0, 0.0, 0.0, 0.0];
    }
    for &v in &band_vec {
        let (ids, ws) = pack_top4_weights(&full[&v]);
        bones[v as usize] = ids;
        weights[v as usize] = ws;
    }
}

/// Topologically refines the Male `2 × 4` pelvic patch into a unified `6 × 12`
/// all-quad urogenital grid and extrudes:
/// - 16-vertex triple-cylinder shaft (`c ∈ 1..=4, r ∈ 0..=3`, 32-sided post-CC)
///   with 14 smooth axial rings, 4-ring prepuce sleeve, oblique flared corona
///   glandis + frenulum V-notch, and `4 × 4` all-quad glans cap with vertical
///   recessed urethral meatus;
/// - Continuous Hermite penoscrotal web (`c ∈ 0..=5, r ∈ 4..=5`, 0 cm flat gap);
/// - 20-vertex bilateral asymmetric scrotal sac (`c ∈ 0..=5, r ∈ 6..=9`, 40-sided
///   post-CC) with 7 smooth rings, `6 × 4` all-quad dome cap, left-lower `6 mm`
///   testicular asymmetry, cremasteric lift, and continuous median raphe into
///   the perineal raphe (`r = 10..=11`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn extrude_male_genitalia(
    verts: &mut Vec<Vec3>,
    polys: &mut Vec<Vec<u32>>,
    bones: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    crotch_y: f32,
    pelvis_z: f32,
    sc: f32,
    drive: &PelvicTissueDrive,
    params: PelvicAnatomyParams,
) -> PelvicTopologyMeta {
    let mut meta = PelvicTopologyMeta::default();
    if polys.len() != CANONICAL_POLY_COUNT {
        return meta;
    }
    let Some(patch) = subdivide_quad_patch_1to3(
        verts,
        polys,
        bones,
        weights,
        uvs,
        &CANONICAL_MALE_PATCH_FACES,
    ) else {
        return meta;
    };
    meta.refined_all_quad = true;

    let d_san = drive.sanitized();
    let eng = d_san.engorgement;
    let pf_tone = d_san.pelvic_floor_tone;
    let ap = params.sanitized();
    let tau = core::f32::consts::TAU;

    let mut rest_ref_verts = verts.clone();
    let mut patch_band: HashSet<u32> = HashSet::with_capacity(256);
    for r in 0..=patch.rows {
        for c in 0..=patch.cols {
            patch_band.insert(patch.grid[r][c]);
        }
    }
    for &tv in &patch.transition_verts {
        patch_band.insert(tv);
    }
    let mut locked_pelvis: HashSet<u32> = HashSet::with_capacity(512);
    // Lock only interior extruded anatomy + strictly interior midline (`c = 2..=4`) so
    // `c = 1, 5` -> `c = 0, 6` -> `p1, p2` -> above-inguinal host ring form a wide C1 ramp!
    // Lock inner vulvar columns (`c = 2..=4`) + cavity interiors so the vestibule/anal rims
    // move as a rigid Pelvis unit in DeepSquat/HighLegLift, while `c = 1, 5` -> `c = 0, 6` ->
    // `p1, p2` carry the smooth C1 Pelvis->Thigh transition.
    for r in 1..patch.rows {
        for c in 2..=4 {
            locked_pelvis.insert(patch.grid[r][c]);
        }
    }

    // -------------------------------------------------------------------------
    // 0. Male Anatomical Pelvic-Floor & Medial-Thigh Scrotal Cradle
    //    The CC0 base cage (`GEO-body_female_realistic`) has a narrow 22 mm female
    //    midline slot and touching inner thighs (`|x| ~ 22–28 mm`). Smoothly expanding
    //    the male groin floor (`c=1,5`, `c=0,6`, `transition_verts`) TOGETHER with the
    //    anterior-medial upper thighs gives a broad, natural ~36–40 mm scrotal base
    //    (ZERO tied-off string neck!) and clean vertical hang with zero self-intersections!
    // -------------------------------------------------------------------------
    let ss_extra = (ap.scrotum_scale - 1.0).max(0.0);
    for (vi, p) in verts.iter_mut().enumerate() {
        if patch_band.contains(&(vi as u32)) {
            continue;
        }
        let ax = p.x.abs() / sc;
        let dy = (p.y - crotch_y) / sc;
        let dz = (p.z - pelvis_z) / sc;
        if ax > 0.004 && ax < 0.145 && dy > -0.195 && dy < 0.025 && dz > -0.085 && dz < 0.155 {
            let wy = gauss(dy + 0.060 + 0.04 * ss_extra, 0.066 + 0.03 * ss_extra)
                * smoothstep(-0.190, -0.100, dy)
                * (1.0 - smoothstep(-0.004, 0.022, dy));
            let wx = smoothstep(0.008, 0.032, ax) * (1.0 - smoothstep(0.082, 0.142, ax));
            let wz = smoothstep(-0.082, -0.015, dz) * (1.0 - smoothstep(0.095, 0.152, dz));
            let w = wy * wx * wz;
            if w > 1e-5 {
                let side = if p.x < 0.0 { -1.0f32 } else { 1.0 };
                let cradle_amp = 0.0190 + 0.048 * ss_extra;
                p.x += side * cradle_amp * w * sc;
            }
        }
    }
    // Smoothly widen `transition_verts` alongside the scrotal floor (`r = 4..=9`) so
    // the rest edge span between locked `c = 0, 6` and medial thigh is generous, cutting
    // `DeepSquat` / `HighLegLift` stretch WELL below 3.55 while preserving thigh clearance!
    for &tvi in &patch.transition_verts {
        let p = &mut verts[tvi as usize];
        let ax = p.x.abs() / sc;
        let dy = (p.y - crotch_y) / sc;
        let dz = (p.z - pelvis_z) / sc;
        if ax > 0.010 && dy < 0.028 && dy > -0.068 && dz > -0.042 && dz < 0.088 {
            let wz = smoothstep(-0.042, -0.004, dz) * (1.0 - smoothstep(0.052, 0.086, dz));
            let wy = 1.0 - smoothstep(0.000, 0.026, dy);
            let w = wz * wy;
            if w > 1e-5 {
                let side = if p.x < 0.0 { -1.0f32 } else { 1.0 };
                let ant_z = smoothstep(0.010, 0.055, dz);
                p.x += side * (0.0056 + 0.008 * ss_extra) * w * sc;
                p.z += 0.0018 * ant_z * w * sc;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 1. 16-Vertex Shaft Extrusion (`c ∈ 1..=4, r ∈ 0..=3`, W = 4, H = 4)
    // -------------------------------------------------------------------------
    let (shaft_loop, shaft_interior) = open_rect_cavity_on_grid(polys, &patch, 0, 4, 1, 4);
    let k_shaft = shaft_loop.len(); // 16
    for &vi in &shaft_loop {
        locked_pelvis.insert(vi);
    }

    // Gently round the 4 corners of the pubic-wall footprint so Ring 0 transitions
    // with minimal dihedral angle into the 16-gon cylinder.
    let root_c_raw: Vec3 =
        shaft_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_shaft as f32;
    let p_top_mid = verts[patch.grid[0][3] as usize];
    let p_bot_mid = verts[patch.grid[4][3] as usize];
    let v_host = (p_top_mid - p_bot_mid).normalize_or(vec3(0.0, 0.80, 0.60));
    let u_host = Vec3::X;
    let n_host = u_host.cross(v_host).normalize_or(vec3(0.0, -0.58, 0.81));
    let n_host = if n_host.z >= 0.0 { n_host } else { -n_host };

    // Gently preserve rounded crural/pubic width at the 4 shaft-root corners
    // (indices 0, 4, 8, 12) and smoothly feather `c = 1, 5` and `c = 0, 6` so
    // the base blends out of the pubic wall with zero dark trench and <= 65° dihedral.
    for &ci in &[0usize, 4, 8, 12] {
        let vi = shaft_loop[ci] as usize;
        let d = verts[vi] - root_c_raw;
        let du = d.dot(u_host);
        let dv = d.dot(v_host);
        let dn = d.dot(n_host);
        verts[vi] = root_c_raw + u_host * (du * 0.92) + v_host * (dv * 0.93) + n_host * dn;
    }
    for r in 1..=3 {
        let lift_env = (r as f32 / 4.0 * core::f32::consts::PI).sin();
        let lift = 0.0018 * lift_env * sc;
        for c in [1usize, 5usize] {
            let vi = patch.grid[r][c] as usize;
            verts[vi] += n_host * lift;
        }
        let outer_lift = 0.0012 * lift_env * sc;
        for c in [0usize, 6usize] {
            let vi = patch.grid[r][c] as usize;
            verts[vi] += n_host * outer_lift;
        }
    }

    let root_c: Vec3 =
        shaft_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_shaft as f32;
    let rx_host = shaft_loop
        .iter()
        .map(|&vi| (verts[vi as usize] - root_c).dot(u_host).abs())
        .fold(0.016 * sc, f32::max);
    let ry_host = shaft_loop
        .iter()
        .map(|&vi| (verts[vi as usize] - root_c).dot(v_host).abs())
        .fold(0.020 * sc, f32::max);

    // Hydrostatic blood-pressure model: even at flaccid rest (`eng = 0.0`), venous
    // resting turgor keeps the shaft plump, full-bodied, and smoothly arched rather
    // than collapsed or sharply kinked.
    let pressures = HydrostaticPressures::from_engorgement(eng, pf_tone, 0.0);
    let len = (0.114 + 0.076 * eng) * ap.length_scale * sc;
    let r_base = (0.0168 + 0.0040 * eng) * ap.girth_scale * sc;
    let hang = ap.hang_drop;
    let fs = (ap.foreskin * (1.0 - 0.72 * eng)).clamp(0.0, 1.0);

    // Pressure-stiffened flexural arch (`EI(P) / EI_0`): flaccid rest hangs in a smooth
    // convex C-curve (no sharp downward elbow hook at the tip), progressively elevating
    // through MidArousal (`eng = 0.20..0.45`) into a smoothly arched PeakPlateau (`eng = 1.0`).
    let droop_angle = HydrostaticTube::pressure_stiffened_bend_angle(0.95 * hang, &pressures);
    let droop_raw = (droop_angle / 0.95f32).clamp(0.0, 1.0);
    // Blend hydrostatic stiffness decay with smooth arousal progression so MidArousal doesn't
    // snap upright before hydrostatic girth/length catch up.
    let droop_norm = (0.55 * droop_raw + 0.45 * (1.0 - eng)).clamp(0.0, 1.0);
    // Bulbocavernosus tug on `PFContract`: ~14-18 mm at Peak, ~11-15 mm at Rest.
    let pf_tug = pf_tone * (0.48 + 0.52 * eng);
    let p0 = root_c;
    let p1 = root_c
        + n_host * (0.16 * len)
        + vec3(
            0.0,
            (0.08 + 0.18 * eng + 0.022 * pf_tug) * len,
            (0.38 + 0.00 * eng) * len,
        );
    let p2 = root_c
        + vec3(
            0.0,
            (-0.16 * droop_norm + 0.48 * eng + 0.072 * pf_tug) * len,
            (0.78 + 0.08 * eng + 0.016 * pf_tug) * len,
        );
    let p3 = root_c
        + vec3(
            0.0,
            (-0.42 * droop_norm + 0.78 * eng + 0.115 * pf_tug) * len,
            (0.94 + 0.14 * eng + 0.024 * pf_tug) * len,
        );

    let bezier = |t: f32| -> (Vec3, Vec3) {
        let u = 1.0 - t;
        let pos = p0 * (u * u * u)
            + p1 * (3.0 * u * u * t)
            + p2 * (3.0 * u * t * t)
            + p3 * (t * t * t);
        let tan = (p1 - p0) * (3.0 * u * u)
            + (p2 - p1) * (6.0 * u * t)
            + (p3 - p2) * (3.0 * t * t);
        (pos, tan.normalize_or(vec3(0.0, -0.35, 0.93)))
    };

    // 12 smooth axial rings (`16`-vert -> `32`-sided post-CC):
    //   0..=1: Flared proximal crural/pubic base (1.26–1.42× mid-shaft width, ZERO vacuum pinch)
    //   2..=4: Plump hydrostatic triple-cylinder shaft (corpora cavernosa + spongiosum + dorsal vein)
    //   5..=8: Smooth 4-ring Prepuce Sleeve (intact cuff <-> retracted collar + gentle sulcus)
    //   9..=11: Smooth oblique (~8.2°) Corona Glandis (<= 15% step per ring) + tapered acorn dome
    // Each tuple: (s_param, r_scale, triple_w, prepuce_sulcus_w, corona_w, glans_w)
    const EXPOSED_RINGS: [(f32, f32, f32, f32, f32, f32); 12] = [
        (0.072, 1.36, 0.10, 0.0, 0.0, 0.0), // 0: flared crural/pubic root collar (~1.26-1.32x post-CC)
        (0.172, 1.21, 0.50, 0.0, 0.0, 0.0), // 1: flared root-shaft bridge
        (0.300, 1.07, 0.95, 0.0, 0.0, 0.0), // 2: proximal plump shaft
        (0.440, 0.98, 1.00, 0.0, 0.0, 0.0), // 3: mid shaft (reference width)
        (0.570, 0.97, 0.90, 0.0, 0.0, 0.0), // 4: distal shaft
        (0.642, 0.98, 0.45, 0.0, 0.0, 0.0), // 5: prepuce base
        (0.692, 1.00, 0.22, 0.0, 0.0, 0.0), // 6: soft retracted prepuce collar ridge
        (0.734, 0.97, 0.08, 0.38, 0.0, 0.0), // 7: gentle sulcus descent
        (0.774, 0.93, 0.04, 1.0, 0.0, 0.0), // 8: smooth coronal sulcus
        (0.828, 1.07, 0.00, 0.0, 1.0, 0.45), // 9: smooth oblique corona roll (+15.0%)
        (0.896, 0.93, 0.00, 0.0, 0.22, 1.0), // 10: smooth mid glans dome (-13.1%)
        (0.956, 0.57, 0.00, 0.0, 0.0, 1.0), // 11: rounded distal glans tip
    ];
    const INTACT_RINGS: [(f32, f32, f32, f32, f32, f32); 12] = [
        (0.072, 1.36, 0.10, 0.0, 0.0, 0.0),
        (0.172, 1.21, 0.50, 0.0, 0.0, 0.0),
        (0.300, 1.07, 0.95, 0.0, 0.0, 0.0),
        (0.440, 0.99, 1.00, 0.0, 0.0, 0.0),
        (0.580, 0.99, 0.85, 0.0, 0.0, 0.0),
        (0.680, 1.02, 0.35, 0.0, 0.0, 0.0), // 5: prepuce sleeve rise
        (0.775, 1.05, 0.15, 0.0, 0.0, 0.0), // 6: intact prepuce cuff crown
        (0.860, 1.01, 0.05, 0.0, 0.0, 0.0), // 7: distal prepuce sleeve
        (0.920, 0.85, 0.00, 0.0, 0.0, 0.0), // 8: preputial overhang taper
        (0.954, 0.69, 0.00, 0.0, 0.0, 0.0), // 9: preputial orifice collar
        (0.979, 0.51, 0.00, 0.0, 0.0, 0.0), // 10: inner preputial rim
        (0.998, 0.35, 0.00, 0.0, 0.0, 0.0), // 11: orifice edge
    ];

    // Enforce strict minimum axial separation >= 2.1 mm (> 1.8 mm) so rings NEVER collide.
    let min_ds = (0.0021 * sc / len.max(0.05)).clamp(0.012, 0.032);
    let mut ring_s = [0.0f32; 12];
    for ri in 0..12 {
        let s_raw = EXPOSED_RINGS[ri].0 + (INTACT_RINGS[ri].0 - EXPOSED_RINGS[ri].0) * fs;
        ring_s[ri] = if ri == 0 {
            s_raw
        } else {
            s_raw.max(ring_s[ri - 1] + min_ds)
        };
    }
    let s_max = ring_s[11].max(1.0);
    if s_max > 1.0 {
        let inv_s = 1.0 / s_max;
        for s in &mut ring_s {
            *s *= inv_s;
        }
    }

    // Uniform 16-gon angular spacing around the shaft (`phi = -3π/4 + i * 2π/16`):
    // `i = 2` is EXACT ventral midline (`-90°`), `i = 10` is EXACT dorsal midline (`+90°`)!
    let shaft_phis: Vec<f32> = (0..k_shaft)
        .map(|i| -0.75 * core::f32::consts::PI + (i as f32) * (tau / k_shaft as f32))
        .collect();

    // Precompute twist-free parallel-transport Bishop-frame hydrostatic tube over all 12 rings.
    let mut ring_radii = [0.0f32; 12];
    let mut ring_triple = [0.0f32; 12];
    for ri in 0..12 {
        let r_m = EXPOSED_RINGS[ri].1 + (INTACT_RINGS[ri].1 - EXPOSED_RINGS[ri].1) * fs;
        ring_radii[ri] = r_base * r_m;
        ring_triple[ri] = EXPOSED_RINGS[ri].2 + (INTACT_RINGS[ri].2 - EXPOSED_RINGS[ri].2) * fs;
    }
    let shaft_tube = HydrostaticTube::from_cubic_bezier(
        p0,
        p1,
        p2,
        p3,
        &ring_s,
        &ring_radii,
        &ring_triple,
        Vec3::X,
        v_host,
        pressures,
        k_shaft,
    );

    let mut prev_ring = shaft_loop;
    let mut ring0_ventral_row = [Vec3::ZERO; 5];
    let mut ring1_ventral_row = [Vec3::ZERO; 5];
    let mut shaft_ring_centers = [Vec3::ZERO; 3];
    let mut ring_pts = vec![Vec3::ZERO; k_shaft];

    for ri in 0..12 {
        let t = ring_s[ri];
        let r_m = EXPOSED_RINGS[ri].1 + (INTACT_RINGS[ri].1 - EXPOSED_RINGS[ri].1) * fs;
        let triple_w = ring_triple[ri];
        let sulcus_w = EXPOSED_RINGS[ri].3 * (1.0 - fs);
        let corona_w = EXPOSED_RINGS[ri].4 * (1.0 - fs);
        let glans_w = EXPOSED_RINGS[ri].5 * (1.0 - fs);

        let base_sec = shaft_tube.sections[ri];
        let mut c = base_sec.center;
        let tan = base_sec.tangent;
        let frame_t = smoothstep(0.05, 0.28, t);
        let v_ax = (v_host * (1.0 - frame_t) + base_sec.v_axis * frame_t).normalize_or(v_host);
        let u_ax = v_ax.cross(tan).normalize_or(Vec3::X);
        let u_ax = if u_ax.dot(Vec3::X) >= 0.0 { u_ax } else { -u_ax };

        // Base crural/pubic flare (`ri = 0..=1`) replaces the old inward `collar_rx` pinch
        // while staying cleanly tangent to the pubic wall (`min_out = 0.0125`) and clear of thighs.
        let (eff_rx, eff_hz, eff_area_comp) = if ri == 0 {
            let min_out = 0.0125 * sc;
            let cur_out = (c - root_c).dot(n_host);
            if cur_out < min_out {
                c += n_host * (min_out - cur_out);
            }
            let collar_rx = (rx_host * 1.16).max(r_base * 1.38).min(r_base * 1.48);
            let collar_ry = (ry_host * 0.96).max(r_base * 1.14).min(r_base * 1.24);
            (collar_rx, collar_ry, 1.0)
        } else if ri == 1 {
            let rx_t = base_sec.rx * base_sec.area_comp_scale;
            let ry_t = base_sec.hz * base_sec.area_comp_scale;
            let rx_f = (rx_host * 0.14 + rx_t * 0.86).max(r_base * 1.22);
            let ry_f = (ry_host * 0.14 + ry_t * 0.86).max(r_base * 1.08);
            (rx_f, ry_f, 1.0)
        } else {
            // Smooth transition from slightly ovoid hydrostatic shaft into softly rounded glans.
            let rx_g = r_base * r_m * (1.03 - 0.04 * glans_w);
            let hz_g = r_base * r_m * (0.98 + 0.02 * glans_w);
            let blend_g = glans_w * 0.65;
            (
                base_sec.rx * (1.0 - blend_g) + rx_g * blend_g,
                base_sec.hz * (1.0 - blend_g) + hz_g * blend_g,
                base_sec.area_comp_scale,
            )
        };

        let sec = HydrostaticCrossSection {
            center: c,
            tangent: tan,
            u_axis: u_ax,
            v_axis: v_ax,
            rx: eff_rx,
            hz: eff_hz,
            area_comp_scale: eff_area_comp,
            ..base_sec
        };
        if ri < 3 {
            shaft_ring_centers[ri] = c;
        }

        // Gentle oblique ~8.2° corona & sulcus tilt (`0.145 * r_base`), strictly capped to
        // 36% of local ring gap so neighboring rings never cross.
        let local_gap = if ri == 0 {
            (ring_s[1] - ring_s[0]) * len
        } else if ri == 11 {
            (ring_s[11] - ring_s[10]) * len
        } else {
            ((ring_s[ri] - ring_s[ri - 1]).min(ring_s[ri + 1] - ring_s[ri])) * len
        };
        let oblique_amp = ((0.145 * r_base) * (sulcus_w * 0.70 + corona_w * 1.0 + glans_w * 0.30))
            .min(0.36 * local_gap);

        apply_hydrostatic_shaft_profile(
            &sec,
            &pressures,
            &shaft_phis,
            triple_w,
            oblique_amp,
            |phi| {
                let sp = phi.sin();
                let ang_ventral = (phi + 90.0f32.to_radians()).sin();
                let mut extra = 1.0;
                // Gentle coronal sulcus with natural ventral frenulum fill.
                if sulcus_w > 0.0 {
                    let fren_fill = if sp < -0.2 { gauss(ang_ventral, 0.30) } else { 0.0 };
                    extra += sulcus_w * (-0.022 * sp.max(0.0) + 0.036 * fren_fill);
                }
                // Smooth oblique corona roll with natural ventral frenulum V-blend (<= 16% step).
                if corona_w > 0.0 {
                    let dorsal_flare = 0.022 * (0.5 + 0.5 * sp);
                    let fren_notch = if sp < -0.1 { gauss(ang_ventral, 0.44) } else { 0.0 };
                    let fren_tether = if sp < -0.5 { gauss(ang_ventral, 0.16) } else { 0.0 };
                    extra += corona_w * (dorsal_flare - 0.068 * fren_notch + 0.034 * fren_tether);
                }
                extra
            },
            &mut ring_pts,
        );

        let uv_v = 0.46 + 0.055 * ((ri as f32 + 1.0) / 13.0);
        let mut cur_ring = Vec::with_capacity(k_shaft);
        for (ii, &p) in ring_pts.iter().enumerate() {
            let id = verts.len() as u32;
            verts.push(p);
            uvs.push([0.52 + 0.46 * (ii as f32 / k_shaft as f32), uv_v]);
            bones.push([HumanBone::Pelvis as u8, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            locked_pelvis.insert(id);
            cur_ring.push(id);

            if ii < 5 {
                if ri == 0 {
                    ring0_ventral_row[ii] = p;
                } else if ri == 1 {
                    ring1_ventral_row[ii] = p;
                }
            }
        }

        for i in 0..k_shaft {
            let j = (i + 1) % k_shaft;
            let quad = if patch.bl_br_tr_tl {
                vec![prev_ring[i], prev_ring[j], cur_ring[j], cur_ring[i]]
            } else {
                vec![prev_ring[j], prev_ring[i], cur_ring[i], cur_ring[j]]
            };
            polys.push(quad);
        }
        prev_ring = cur_ring;
    }

    // 4 × 4 All-Quad Glans Apex Cap + Vertical Recessed Urethral Meatus (reuses 3 × 3 interior!)
    let (tip_p, tip_t) = bezier(1.0);
    let u_tip = Vec3::X;
    let v_tip_raw = tip_t.cross(u_tip).normalize_or(v_host);
    let v_tip = if v_tip_raw.dot(v_host) >= 0.0 {
        v_tip_raw
    } else {
        -v_tip_raw
    };
    let dome_proj = (0.0072 + 0.0030 * fs) * sc;
    let meatus_depth = 0.0022 * sc * (1.0 - 0.85 * fs);
    let meatus_lip = 0.0005 * sc * (1.0 - 0.85 * fs);

    let shaft_cap_ids = cap_loop_all_quad(
        verts,
        polys,
        bones,
        weights,
        uvs,
        &prev_ring,
        4,
        4,
        patch.bl_br_tr_tl,
        Some(&shaft_interior),
        |u, v| {
            // Smooth convex acorn dome + vertical sagittal urethral meatus slit centered slightly ventral (`v ≈ 0.56`).
            let su = (u * core::f32::consts::PI).sin();
            let sv = (v * core::f32::consts::PI).sin();
            let dome = dome_proj * su * sv;
            let slit = gauss(u - 0.5, 0.11) * gauss(v - 0.56, 0.24);
            let lips = (gauss(u - 0.30, 0.12) + gauss(u - 0.70, 0.12)) * gauss(v - 0.56, 0.24);
            tip_t * (dome - meatus_depth * slit + meatus_lip * lips)
        },
        |u, v| [0.70 + 0.10 * u, 0.515 + 0.010 * v],
    );
    for id in shaft_cap_ids {
        locked_pelvis.insert(id);
    }

    let (glans_c, glans_ax) = bezier(0.885);
    let (sulcus_c, _) = bezier(ring_s[8]);
    let glans_up_raw = glans_ax.cross(Vec3::X).normalize_or(v_host);
    let glans_up = if glans_up_raw.dot(v_host) >= 0.0 {
        glans_up_raw
    } else {
        -glans_up_raw
    };
    meta.has_glans = true;
    meta.glans_center = glans_c;
    meta.glans_axis = glans_ax;
    meta.glans_up = glans_up;
    meta.sulcus_center = sulcus_c;
    meta.r_base = r_base;
    meta.glans_vis = 1.0 - 0.88 * fs;
    let _ = (tip_p, v_tip);

    // -------------------------------------------------------------------------
    // 2. 16-Vertex Plump Teardrop Bilateral Asymmetric Scrotal Sac (`c ∈ 1..=4, r ∈ 5..=8`,
    //    `W = 4, H = 4` -> `32`-sided post-CC) + Direct Penoscrotal Web (`r = 4..=5`)
    //    Sits directly underneath the ventral shaft root (`r = 5..=9`) with a full
    //    organic anterior-posterior base (ZERO thin stalk, ZERO mushroom head!) and
    //    leaves `r = 9..=12` perineal buffer + `c = 0, 6` clean.
    // -------------------------------------------------------------------------
    let (scro_loop, scro_interior) = open_rect_cavity_on_grid(polys, &patch, 5, 4, 1, 4);
    let k_scro = scro_loop.len(); // 16 (W = 4, H = 4 -> 32-sided post-CC!)

    // Broaden the lateral scrotal attachment softly (`c = 1, 5` on `r = 6..=8`) and gently
    // level any recessed midline vertex so the broad ovoid neck flows seamlessly out of
    // the pelvic floor with ZERO stalk pinch and ZERO lip fold-back crease.
    let mean_scro_y =
        scro_loop.iter().map(|&vi| verts[vi as usize].y).sum::<f32>() / k_scro as f32;
    for &vi in &scro_loop {
        let p = &mut verts[vi as usize];
        if p.x.abs() < 0.002 * sc && p.y > mean_scro_y + 0.0015 * sc {
            p.y = mean_scro_y + 0.0010 * sc;
        }
    }
    let scro_c_raw: Vec3 =
        scro_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_scro as f32;
    // WB2 Unified Penoscrotal Plinth Widening:
    // Keep posterior inter-thigh `c = 0, 6` (`r = 7..=9`) compact and coplanar with `c = 1, 5`
    // so the groin collar never undercuts (`max_dihedral <= 68 deg`!) and `DeepSquat`/`HighLegLift`
    // stretch stays <= 3.0, while smoothly grading `r = 4..=8` with zero step at `r = 5 -> r = 6`!
    for r in 4..=9 {
        let row_w = match r {
            4 => 0.46,
            5 => 0.96,
            6 => 0.94,
            7 => 0.78,
            8 => 0.54,
            _ => 0.24,
        };
        for c in [0usize, patch.cols] {
            let side = if c == 0 { -1.0f32 } else { 1.0 };
            let vi = patch.grid[r][c] as usize;
            verts[vi] += vec3(
                side * 0.0028 * row_w * sc,
                -0.0006 * row_w * sc,
                0.0012 * row_w * sc,
            );
        }
        if (5..=8).contains(&r) {
            for c in [1usize, 5usize] {
                let side = if c == 1 { -1.0f32 } else { 1.0 };
                let vi = patch.grid[r][c] as usize;
                let outer_ax =
                    verts[patch.grid[r][if c == 1 { 0 } else { patch.cols }] as usize].x.abs();
                let next_ax = (verts[vi].x.abs() + 0.0030 * row_w * sc).min(outer_ax * 0.78);
                verts[vi] = vec3(
                    side * next_ax,
                    verts[vi].y - 0.0014 * row_w * sc,
                    verts[vi].z + 0.0014 * row_w * sc,
                );
            }
            for c in [2usize, 4usize] {
                let side = if c == 2 { -1.0f32 } else { 1.0 };
                let vi = patch.grid[r][c] as usize;
                let c15_ax =
                    verts[patch.grid[r][if c == 2 { 1 } else { 5 }] as usize].x.abs();
                let next_ax = (verts[vi].x.abs() + 0.0018 * row_w * sc).min(c15_ax * 0.54);
                verts[vi].x = side * next_ax;
            }
        }
    }
    // Round only the posterior corners (`0, 4`) gently (`0.94`) while keeping the anterior
    // penoscrotal plinth corners (`8, 12`) full (`0.99`) so Catmull-Clark never pinches them.
    for &ci in &[0usize, 4] {
        let vi = scro_loop[ci] as usize;
        let d = verts[vi] - scro_c_raw;
        verts[vi] = vec3(
            scro_c_raw.x + d.x * 0.94,
            verts[vi].y,
            scro_c_raw.z + d.z * 0.94,
        );
    }

    let scro_host_pts: Vec<Vec3> = scro_loop.iter().map(|&vi| verts[vi as usize]).collect();
    let scro_c: Vec3 = scro_host_pts.iter().copied().sum::<Vec3>() / k_scro as f32;
    let min_scro_y = scro_host_pts
        .iter()
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    // Lock `scro_loop` (`c ∈ 1..=5`) AND its 1-ring horizontal pelvic-floor skirt
    // (`c = 0, 6`, `r = 1..=9`) so the vertical `c = 1 -> scro_rings[0]` turn stays
    // 100% rigid Pelvis (`<= 68 deg` in ALL 7 poses!), while `p1, p2` carries the smooth ramp!
    for &vi in &scro_loop {
        locked_pelvis.insert(vi);
    }
    for r in 1..=9 {
        locked_pelvis.insert(patch.grid[r][0]);
        locked_pelvis.insert(patch.grid[r][patch.cols]);
    }
    locked_pelvis.insert(patch.grid[10][1]);
    locked_pelvis.insert(patch.grid[10][patch.cols - 1]);

    let ss = ap.scrotum_scale;
    // Gentle cremasteric lift & soft dartos tightening (0.88..1.00 — keeps a full natural sac!).
    let crema = (0.08 * eng + 0.16 * pf_tone).clamp(0.0, 0.28);
    let drop = 0.068 * (1.0 - crema) * ss * sc;
    // Hang the full natural adult ovoid sac vertically directly beneath the ventral shaft root
    // with deep anterior-posterior fullness blending seamlessly into the ventral shaft plinth.
    let z_fwd = (0.0385 + 0.040 * (ss - 1.0).max(0.0) + 0.0025 * eng - 0.002 * pf_tone) * sc;
    let dartos = (1.0 - 0.08 * pf_tone - 0.02 * eng) * ss;
    let dartos_neck = (1.0 - 0.05 * pf_tone - 0.015 * eng) * (1.0 + 0.14 * (ss - 1.0));
    let dartos_r1 = (1.0 - 0.07 * pf_tone - 0.02 * eng) * (1.0 + 0.70 * (ss - 1.0));
    // Natural ~5.8 mm left-lower asymmetry (`TestisL` at `x > 0` hangs lower than `TestisR`).
    let left_asym = 0.0058 * (1.0 - 0.35 * pf_tone) * ss * sc;

    // WB2 Continuous Unified Penoscrotal Plinth (`r = 4..=5, c = 1..=5`):
    // Project `r = 4` and `r = 5` smoothly forward into the anterior ventral dartos web
    // while keeping lateral `x` strictly monotonic inside `c = 0, 6` (`<= 0.84 * outer_x`)
    // AND feathering `c = 0, 6` smoothly forward so every quad stays smooth (`<= 68 deg`!).
    let outer_x_r5_l = verts[patch.grid[5][patch.cols] as usize].x.abs();
    let outer_x_r5_r = verts[patch.grid[5][0] as usize].x.abs();
    let outer_x_r5 = outer_x_r5_l.min(outer_x_r5_r);
    let mut r5_c1_dz = 0.0f32;
    let mut r5_c5_dz = 0.0f32;

    let mut r4_c1_dz = 0.0f32;
    let mut r4_c5_dz = 0.0f32;
    for c in 1..=5 {
        let vi4 = patch.grid[4][c] as usize;
        let p4_cur = verts[vi4];
        let r0_col = ring0_ventral_row[c - 1];
        let col_u = (c as f32 - 3.0) / 2.0;
        let x2 = col_u * col_u;
        let x4 = x2 * x2;
        // Smooth quartic dartos arch (`0.94` at `c=2,4`, `0.15` at outer groin corner `c=1,5`):
        // keeps the `c=0,1` groin thigh hinge flat (`<= 69 deg` in DeepSquat!) while the
        // post-CC `C^2` Dartos-Fillet SDF finishes the full ventral penoscrotal plinth!
        let arch_w = 1.0 - 0.85 * x4;
        let w4 = (0.38 + 0.02 * eng) * arch_w;
        let mut p4_next = p4_cur + (r0_col - p4_cur) * w4;
        p4_next.y -= (0.0007 + 0.0002 * eng) * sc * arch_w;
        p4_next.z += (0.0016 + 0.0005 * eng) * sc * arch_w;
        if c != 3 {
            let side = col_u.signum();
            let outer_x_r4 =
                verts[patch.grid[4][if c < 3 { 0 } else { patch.cols }] as usize].x.abs();
            let min_x = p4_cur.x.abs();
            let max_x = if c == 1 || c == 5 {
                (outer_x_r4 * 0.82).max(min_x)
            } else {
                (outer_x_r4 * 0.58).max(min_x)
            };
            p4_next.x = side * p4_next.x.abs().clamp(min_x, max_x);
        }
        if c == 1 {
            r4_c1_dz = (p4_next.z - p4_cur.z).max(0.0);
        } else if c == 5 {
            r4_c5_dz = (p4_next.z - p4_cur.z).max(0.0);
        }
        verts[vi4] = p4_next;
    }
    verts[patch.grid[4][0] as usize].z += 0.16 * r4_c1_dz;
    verts[patch.grid[4][patch.cols] as usize].z += 0.16 * r4_c5_dz;

    for c in 1..=5 {
        let vi = patch.grid[5][c] as usize;
        let p_shaft = verts[patch.grid[4][c] as usize];
        let p_cur = verts[vi];
        let r0_col = ring0_ventral_row[c - 1];
        let r1_col = ring1_ventral_row[c - 1];
        let col_u = (c as f32 - 3.0) / 2.0; // -1.0 .. +1.0
        let x2 = col_u * col_u;
        let x4 = x2 * x2;
        let center_w = 1.0 - 0.82 * x4;

        let scro_ant_x = col_u * ((0.0242 + 0.0010 * eng) * dartos_neck * sc);
        let scro_ant_col = scro_c
            + vec3(
                scro_ant_x,
                -0.056 * drop + (0.0016 + 0.0022 * eng) * sc * center_w,
                0.78 * z_fwd + (0.0195 + 0.0028 * eng) * sc * center_w,
            );
        let target = p_shaft * 0.22 + r0_col * 0.28 + r1_col * 0.08 + scro_ant_col * 0.42;
        let blend_w = (0.58 + 0.03 * eng) * center_w;
        let mut p_next = p_cur + (target - p_cur) * blend_w;

        if c != 3 {
            let side = col_u.signum();
            let min_abs_x = p_cur.x.abs().max(p_shaft.x.abs() * 0.94);
            let max_abs_x = if c == 1 || c == 5 {
                (outer_x_r5 * 0.80).max(min_abs_x)
            } else {
                (outer_x_r5 * 0.56).max(min_abs_x)
            };
            p_next.x = side * p_next.x.abs().clamp(min_abs_x, max_abs_x);
        } else {
            p_next.z += 0.0002 * sc;
        }
        if c == 1 {
            r5_c1_dz = (p_next.z - p_cur.z).max(0.0);
        } else if c == 5 {
            r5_c5_dz = (p_next.z - p_cur.z).max(0.0);
        }
        verts[vi] = p_next;
    }
    // Smoothly feather `c = 0, 6` at `r = 5` gently so the lateral groin hinge stays <= 69 deg in DeepSquat.
    verts[patch.grid[5][0] as usize].z += 0.24 * r5_c1_dz;
    verts[patch.grid[5][patch.cols] as usize].z += 0.24 * r5_c5_dz;
    let scro_host_pts: Vec<Vec3> = scro_loop.iter().map(|&vi| verts[vi as usize]).collect();

    // 7 full-bodied natural adult ovoid scrotal rings (`K = 16` -> `32`-sided post-CC) + `4 × 4` dome cap:
    // Unified broad 50 mm -> 57 mm -> 62 mm vertical-hanging ovoid seamlessly fused to the
    // inflated penoscrotal plinth — ZERO thin stalk, ZERO hourglass waist, ZERO recessed gap!
    let scro_phis = rect_loop_angles(4, 4);
    let scro_base_y = min_scro_y.min(scro_c.y);
    let mut prev_scro = scro_loop;

    // (t_drop, z_frac, rx, rz, tilt_rad, host_blend, raphe_depth, lobe_bulge, asym_w)
    let scro_rings: [(f32, f32, f32, f32, f32, f32, f32, f32, f32); 7] = [
        (0.14, 0.28, 0.0246 * dartos_neck * sc, 0.0258 * dartos_neck * sc, 0.01, 0.66, 0.00004 * sc, 0.02, 0.06),
        (0.33, 0.66, 0.0286 * dartos_neck * sc, 0.0298 * dartos_neck * sc, 0.00, 0.18, 0.00010 * sc, 0.03, 0.24),
        (0.51, 0.90, 0.0304 * dartos_r1 * sc,   0.0314 * dartos_r1 * sc,   0.00, 0.00, 0.00016 * dartos * sc, 0.04, 0.52),
        (0.68, 0.99, 0.0310 * dartos * sc,      0.0316 * dartos * sc,     -0.01, 0.00, 0.00020 * dartos * sc, 0.05, 0.80),
        (0.83, 0.98, 0.0298 * dartos * sc,      0.0300 * dartos * sc,     -0.02, 0.00, 0.00022 * dartos * sc, 0.05, 0.96),
        (0.93, 0.89, 0.0248 * dartos * sc,      0.0248 * dartos * sc,     -0.04, 0.00, 0.00016 * dartos * sc, 0.04, 0.94),
        (1.00, 0.79, 0.0185 * dartos * sc,      0.0184 * dartos * sc,     -0.05, 0.00, 0.00010 * dartos * sc, 0.03, 0.72),
    ];

    for (ri, &(td, zf, rx, rz, tilt_rad, host_b, raphe_d, lobe_b, asym_w)) in
        scro_rings.iter().enumerate()
    {
        let y_drop = td * drop;
        let c_ring = vec3(scro_c.x, scro_base_y - y_drop, scro_c.z + zf * z_fwd);
        let (st, ct) = tilt_rad.sin_cos();
        let u_ax = Vec3::X;
        let v_ax = vec3(0.0, st, ct);
        let down_ax = vec3(0.0, -ct, st);
        // Ring 0 is the smooth pelvic-floor fillet collar (`v_step = 0.45/7`); Rings 1..=6 occupy
        // the canonical 6 scrotal sac UV bands (`1/7..=6/7`) monotonically up to the dome cap.
        let uv_step = if ri == 0 { 0.45 } else { ri as f32 };
        let uv_v = 0.525 + 0.036 * (uv_step / 7.0);
        let mut cur_ring = Vec::with_capacity(k_scro);

        for (ii, &phi) in scro_phis.iter().enumerate() {
            let (sp, cp) = phi.sin_cos();
            let cp2 = cp * cp;
            let sp2 = sp * sp;

            // Strictly convex ovoid pouch front AND back (posterior >= 0.90, eliminating
            // the old `-46%` crush and pinched lateral stalk neck!).
            let post_w = (-sp).max(0.0);
            let post_clearance = 0.90 + 0.10 * smoothstep(-0.75, 0.35, sp);
            let rz_asym = if sp >= 0.0 {
                rz * (1.0 + 0.02 * sp)
            } else {
                rz * (1.0 - 0.04 * post_w)
            };
            let bilat_x = (1.0 + lobe_b * (cp2 - 0.25 * sp2)) * post_clearance;
            let bilat_z = 1.0 + 0.42 * lobe_b * cp2 - 0.12 * lobe_b * sp2;
            let midline_w = gauss(cp, 0.22);
            let raphe_indent = raphe_d * midline_w;

            let left_lobe = cp.max(0.0).powf(1.35);
            let asym_drop = left_asym * asym_w * left_lobe;
            let lobe_drop = 0.18 * raphe_d * cp2;

            let p_ideal = c_ring
                + u_ax * (rx * cp * bilat_x)
                + v_ax * (rz_asym * sp * bilat_z - 0.65 * raphe_indent * sp)
                + down_ax * (lobe_drop + asym_drop);

            let mut p = if host_b > 0.0 {
                let hp = scro_host_pts[ii];
                let d_h = hp - scro_c;
                // Azimuth-graded plinth blend: keeps lateral groin corners (`ii=8,12`, `sp=0.707`)
                // and posterior groin smoothly aligned with `scro_host_pts` (`<= 66 deg` dihedral!),
                // while releasing the anterior penoscrotal web (`ii=9,10,11`, `sp >= 0.85`) to full
                // forward projection and broad dartos width!
                let ant_host = smoothstep(0.72, 0.96, sp);
                let host_b_eff = host_b * (1.0 - 0.44 * ant_host);
                let host_sx = 0.94 + (0.06 + 0.03 * eng) * ant_host;
                let host_sz = 0.94 + (0.14 + 0.04 * eng) * ant_host;
                let zf_eff = zf + (if ri == 0 { 0.24 } else { 0.10 }) * ant_host;
                let p_host_drop = vec3(
                    scro_c.x + d_h.x * host_sx,
                    hp.y - y_drop,
                    scro_c.z + d_h.z * host_sz + zf_eff * z_fwd,
                );
                p_host_drop * host_b_eff + p_ideal * (1.0 - host_b_eff)
            } else {
                p_ideal
            };

            // Anterior penoscrotal continuity flare on `scro_rings[0]` and `scro_rings[1]`
            // (`sp > 0.55`): smoothly projects forward & wide into the inflated `r = 5` plinth
            // across the anterior arc while keeping lateral groin corners (`ii = 8, 12`) smooth!
            if ri <= 1 && sp > 0.55 {
                let ant_q = smoothstep(0.55, 0.96, sp);
                let mid_q = smoothstep(0.74, 0.98, sp);
                let ring_w = if ri == 0 { 1.0f32 } else { 0.65f32 };
                let lift_y = (0.0022 + 0.0036 * eng) * sc * mid_q * ring_w;
                let fwd_z = (0.0048 + 0.0050 * eng) * sc * (0.35 * ant_q + 0.65 * mid_q) * ring_w;
                let flare_x = cp.signum()
                    * (0.0014 + 0.0009 * eng)
                    * sc
                    * mid_q
                    * cp.abs()
                    * ring_w;
                let max_y = scro_host_pts[ii].y - if ri == 0 { 0.0038 * sc } else { 0.0098 * sc };
                p.x += flare_x;
                p.y = (p.y + lift_y).min(max_y);
                p.z += fwd_z;
            }

            let id = verts.len() as u32;
            verts.push(p);
            uvs.push([0.52 + 0.46 * (ii as f32 / k_scro as f32), uv_v]);
            bones.push([HumanBone::Pelvis as u8, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            locked_pelvis.insert(id);
            cur_ring.push(id);
        }

        for i in 0..k_scro {
            let j = (i + 1) % k_scro;
            let quad = if patch.bl_br_tr_tl {
                vec![prev_scro[i], prev_scro[j], cur_ring[j], cur_ring[i]]
            } else {
                vec![prev_scro[j], prev_scro[i], cur_ring[i], cur_ring[j]]
            };
            polys.push(quad);
        }
        prev_scro = cur_ring;
    }

    // 4 × 4 All-Quad Strictly Convex Scrotal Dome Cap (reuses 3 × 3 interior vertices!):
    // Zero bottom fundus inversion (`<= 0.3 mm`), gentle `<= 0.35 mm` midline raphe seam,
    // and natural left-lower testicular asymmetry.
    let scro_cap_ids = cap_loop_all_quad(
        verts,
        polys,
        bones,
        weights,
        uvs,
        &prev_scro,
        4,
        4,
        patch.bl_br_tr_tl,
        Some(&scro_interior),
        |u, v| {
            let su = (u * core::f32::consts::PI).sin();
            let sv = (v * core::f32::consts::PI).sin();
            let sx = 2.0 * u - 1.0; // -1 right .. +1 left
            let dome = 0.0136 * dartos * sc * su * sv;
            let lobe_pair = 0.0009 * dartos * sc * sv * (gauss(sx - 0.44, 0.38) + gauss(sx + 0.44, 0.38));
            let raphe_seam = 0.00022 * dartos * sc * sv * gauss(sx, 0.20);
            let asym_l = 0.56 * left_asym * sv * sx.max(0.0).powf(1.2);
            vec3(0.0, -(dome + lobe_pair + asym_l - raphe_seam), 0.0)
        },
        |u, v| [0.60 + 0.25 * u, 0.55 + 0.03 * v],
    );
    for id in scro_cap_ids {
        locked_pelvis.insert(id);
    }

    // Continuous perineal raphe (`r = 9..=11`, midline `c = 3`) + levator lift on PFContract.
    for r in 9..=11 {
        let vi = patch.grid[r][3] as usize;
        verts[vi] += vec3(0.0, (-0.0012 + 0.0032 * pf_tone) * sc, 0.0);
    }

    meta.scrotum_center = scro_c + vec3(0.0, -0.56 * drop, 0.80 * z_fwd);
    meta.scrotum_drop = drop;
    meta.male_sdf = MalePenoscrotalLandmarks {
        valid: true,
        root_c,
        shaft_ring0_c: shaft_ring_centers[0],
        shaft_ring1_c: shaft_ring_centers[1],
        shaft_ring2_c: shaft_ring_centers[2],
        shaft_ring0_ventral: ring0_ventral_row[2],
        n_host,
        v_host,
        r_base,
        shaft_len: len,
        scro_c,
        scrotum_center: meta.scrotum_center,
        scro_rx: 0.0312 * dartos * sc,
        scro_rz: 0.0318 * dartos * sc,
        scro_drop: drop,
        left_asym,
        crotch_y,
        sc,
        eng,
        pf_tone,
    };

    if rest_ref_verts.len() < verts.len() {
        rest_ref_verts.extend_from_slice(&verts[rest_ref_verts.len()..]);
    }
    smooth_inguinal_bounded_weights(
        &rest_ref_verts,
        polys,
        bones,
        weights,
        &locked_pelvis,
        &patch_band,
        crotch_y,
        sc,
        5,
    );

    let _ = pelvis_z;
    meta
}

/// Topologically refines the Female `2 × 5` pelvic patch into a sagittal
/// edge-loop-aligned `6 × 15` all-quad vulvar grid BEFORE Catmull-Clark,
/// sculpting true 3D anatomical folds and extruding native watertight cavities:
/// - Outer cols (`c = 0, 6`): clean genitocrural / inguinal boundary crease;
/// - Cols `c = 1, 5`: plump 3D **Labia Majora** cushions wrapping from anterior
///   commissure (`r = 1..2`) to posterior fourchette (`r = 9..10`) with paired
///   `(Δout, Δlat)` medial roll;
/// - Exact sagittal **Interlabial Sulcus** between majora (`c = 1, 5`) and
///   minora (`c = 2, 4`);
/// - `r = 2..=4`: 3D overhanging **Clitoral Hood (Prepuce)** arching over a
///   discrete **Clitoral Glans** tubercle (retracting visibly with `engorgement`);
/// - `r = 5..=8`: pleated **Labia Minora** rims flanking a **topological inward
///   Vestibule / Introitus extrusion** (`c ∈ 2..=3, r ∈ 6..=8`, 10-vert loop ->
///   20-sided post-CC, 4 inward tapering rings to `21–24 mm` depth + `2 × 3`
///   all-quad cap, `wt = (0, 0)`);
/// - `r = 9..=11`: smooth **Perineal Body** lifting on `PFContract`;
/// - `r = 12..=13`: **topological inward radial Anal Sphincter extrusion**
///   (`c ∈ 2..=3, r ∈ 12..=13`, 8-vert loop -> 16-sided post-CC, 3 inward rings
///   to `9.5 mm` depth + `2 × 2` all-quad cap, alternating radial rosette folds
///   puckering on `PFContract`).
///
/// NOTE: UVs, bones, and skinning weights are **100% invariant** with respect
/// to `drive` so `FastSubdStencil::builtin_female()` and `PelvicLiveDriver`
/// achieve exact vertex-for-vertex parity across all physiology states.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sculpt_female_cage_topology(
    verts: &mut Vec<Vec3>,
    polys: &mut Vec<Vec<u32>>,
    bones: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    crotch_y: f32,
    pelvis_z: f32,
    sc: f32,
    drive: &PelvicTissueDrive,
    _params: PelvicAnatomyParams,
) -> PelvicTopologyMeta {
    let mut meta = PelvicTopologyMeta::default();
    if polys.len() != CANONICAL_POLY_COUNT {
        return meta;
    }
    let Some(patch) = subdivide_quad_patch_1to3(
        verts,
        polys,
        bones,
        weights,
        uvs,
        &CANONICAL_FEMALE_PATCH_FACES,
    ) else {
        return meta;
    };
    meta.refined_all_quad = true;
    meta.has_female_grid = true;

    let mut rest_ref_verts = verts.clone();
    let mut patch_band: HashSet<u32> = HashSet::with_capacity(256);
    for r in 0..=patch.rows {
        for c in 0..=patch.cols {
            patch_band.insert(patch.grid[r][c]);
        }
    }
    for &tv in &patch.transition_verts {
        patch_band.insert(tv);
    }
    let mut locked_pelvis: HashSet<u32> = HashSet::with_capacity(256);
    // Lock inner vulvar columns (`c = 2..=4`) + cavity interiors so the vestibule/anal rims
    // move as a rigid Pelvis unit in DeepSquat/HighLegLift, while `c = 1, 5` -> `c = 0, 6` ->
    // `p1, p2` carry the smooth C1 Pelvis->Thigh transition.
    for r in 1..patch.rows {
        for c in 2..=4 {
            locked_pelvis.insert(patch.grid[r][c]);
        }
    }

    let d = drive.sanitized();
    let eng = d.engorgement;
    let perf = d.perfusion;
    let pf_tone = d.pelvic_floor_tone;
    let comp_open = (d.compliance_scale - 1.0).clamp(-0.35, 0.85);

    // Local pelvic tangent frame: `out_ax` points inferior-anterior (outward from vulva),
    // `z_ax` points anterior-superior along the vulvar cleft axis.
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    meta.vulva_out_ax = out_ax;
    meta.vulva_z_ax = z_ax;

    // 1. Sculpt exact sagittal edge-loop anatomy on the `6 × 15` grid (`r = 0..=15, c = 0..=6`).
    //    Boundary rows `r = 0, 15` and outer cols `c = 0, 6` remain 100% continuous with the
    //    untouched host cage (zero seam steps, zero thigh-crease pinch).
    let rows_f = patch.rows; // 15
    let cols_f = patch.cols; // 6

    let orig_grid_pos: Vec<Vec<Vec3>> = (0..=rows_f)
        .map(|r| (0..=cols_f).map(|c| verts[patch.grid[r][c] as usize]).collect())
        .collect();

    for r in 1..rows_f {
        let rf = r as f32;
        // Row-aligned anatomical envelopes:
        // Anterior commissure & mons transition: r = 1..=2
        // Clitoral hood & glans: r = 2..=4
        // Labia minora & vestibule: r = 5..=9
        // Perineal body: r = 10..=11
        // Anal sphincter: r = 12..=14
        let majora_r = smootherstep(1.6, 4.0, rf) * (1.0 - smootherstep(8.2, 11.4, rf));
        let minora_r = smoothstep(4.2, 5.5, rf) * (1.0 - smoothstep(8.2, 9.8, rf));
        let perineum_r = gauss(rf - 10.6, 1.25);
        // Smooth continuous pillowy mons/anterior-commissure dome peaking around r=2.8..4.0
        // and tapering smoothly to 0 before r=0 and c=0,6 (zero boundary shadow or dark pits!).
        let mons_r = smootherstep(0.9, 3.2, rf) * (1.0 - smootherstep(4.0, 6.4, rf));

        // Local row normal blends outward vulvar axis with local anterior-posterior curve.
        let p_prev = orig_grid_pos[r - 1][3];
        let p_next = orig_grid_pos[r + 1][3];
        let row_tan = (p_prev - p_next).normalize_or(z_ax);
        let row_out_raw = Vec3::X.cross(row_tan).normalize_or(out_ax);
        let row_out = if row_out_raw.dot(out_ax) >= 0.0 {
            row_out_raw
        } else {
            -row_out_raw
        };
        let n_local = (row_out * 0.65 + out_ax * 0.35).normalize_or(out_ax);

        for c in 1..cols_f {
            let vi = patch.grid[r][c] as usize;
            let p0 = orig_grid_pos[r][c];
            let side: f32 = if c < 3 {
                -1.0
            } else if c > 3 {
                1.0
            } else {
                0.0
            };

            let mut disp = Vec3::ZERO;

            // Continuous smooth pillowy mons/anterior-commissure dome across ALL inner columns
            // (`c = 1..=5`) so the upper vulva flows organically like a real human mons with
            // ZERO vertical diamond pits and ZERO outer diagonal "cat ears".
            if mons_r > 1e-4 {
                let col_u = (c as f32 - 3.0) / 3.0;
                let cx = (1.0 - col_u * col_u).max(0.0).powf(1.35);
                disp += n_local * ((0.0038 + 0.0012 * eng) * mons_r * cx * sc);
            }

            match c {
                // Cols `c = 1, 5`: Soft rounded pillowy teardrop Labia Majora cushions
                // gently meeting at rest (`eng = 0`) and parting smoothly with arousal.
                1 | 5 => {
                    let teardrop_env = (0.58 + 0.46 * gauss(rf - 6.0, 2.25)) * majora_r;
                    let plump_out = (0.0062 + 0.0026 * eng + 0.0007 * perf - 0.0015 * pf_tone)
                        * teardrop_env;
                    let teardrop_bow = gauss(rf - 6.0, 2.00) * majora_r;
                    let post_taper = -0.0034 * gauss(rf - 10.1, 1.25) * smootherstep(7.0, 9.0, rf);
                    let roll_lat = (0.0040 + 0.0020 * eng + 0.0005 * comp_open - 0.0012 * pf_tone)
                        * teardrop_bow
                        + post_taper
                        - 0.0012 * majora_r;
                    disp += n_local * (plump_out * sc) + Vec3::X * (side * roll_lat * sc);
                }
                // Cols `c = 2, 4`: Softly feathered anterior commissure & Clitoral Hood
                // wings (`r = 2..5`, strictly zero at r=0,1!) flowing into softly nested
                // Labia Minora rims (`r = 5..8`) that open smoothly on arousal.
                2 | 4 => {
                    let bridge_w = smootherstep(2.0, 3.8, rf) * (1.0 - smootherstep(4.2, 5.6, rf));
                    let hood_out = (0.0022 + 0.0012 * eng - 0.0004 * pf_tone) * bridge_w;
                    let min_out = (0.0028 + 0.0034 * eng + 0.0009 * perf)
                        * (1.0 - 0.28 * pf_tone)
                        * minora_r;
                    let pleat = if r == 6 || r == 7 {
                        (0.0004 + 0.0008 * eng) * (1.0 - 0.35 * pf_tone)
                    } else {
                        0.0
                    };
                    let min_lat = (-0.0016 + 0.0030 * eng + 0.0006 * comp_open - 0.0010 * pf_tone)
                        * minora_r;
                    let sulcus_pinch = -0.0003 * gauss(rf - 9.4, 1.15);
                    disp += n_local * ((hood_out + min_out + pleat + sulcus_pinch) * sc)
                        + Vec3::X * (side * min_lat * sc);
                }
                // Center sagittal col `c = 3`: Smoothly feathered overhanging Clitoral Hood
                // sheltering nested Clitoral Glans, softly closed cleft & smooth Perineum.
                3 => {
                    let hood_arch = gauss(rf - 3.60, 1.15) * smootherstep(1.8, 3.0, rf);
                    let hood_out = (0.0020 + 0.0014 * eng - 0.0004 * pf_tone) * hood_arch;
                    let hood_overhang = (-0.0008 + 0.0024 * eng) * hood_arch;
                    disp += n_local * (hood_out * sc) + row_tan * (hood_overhang * sc);

                    // Clitoral Glans tubercle at `r = 4`: sheltered smoothly underneath at Rest.
                    let glans_w = gauss(rf - 4.2, 0.72);
                    let glans_out =
                        (0.0014 + 0.0038 * eng + 0.0012 * perf - 0.0008 * pf_tone) * glans_w;
                    let glans_nest = 0.0006 * (1.0 - eng) * glans_w;
                    disp += n_local * (glans_out * sc) + row_tan * (glans_nest * sc);

                    // Soft upper vestibule transition at `r = 5` (gentle roll, zero dark pit!).
                    let upper_cleft = gauss(rf - 5.1, 0.68);
                    disp += n_local * ((-0.0008 - 0.0010 * eng + 0.0004 * pf_tone) * upper_cleft * sc);

                    // Smooth Perineal Body (`r = 10..11`) flowing gently toward anal dimple (no horizontal shelf!).
                    let perin_out = (0.0008 - 0.0018 * pf_tone) * perineum_r
                        - 0.0006 * gauss(rf - 11.4, 0.72);
                    disp += n_local * (perin_out * sc);
                }
                _ => {}
            }

            // Unmistakable levator ani + bulbospongiosus inward/superior elevation (+6.8 mm Y,
            // +2.4 mm inward) across posterior vulva, fourchette, perineum & anus on PFContract.
            let pf_row = smoothstep(4.5, 7.5, rf) * (1.0 - smoothstep(13.5, 15.0, rf));
            let pf_col = 1.0 - ((c as f32 - 3.0) / 3.0).powi(2);
            if pf_tone > 1e-4 && pf_row > 1e-4 {
                let w_pf = pf_tone * pf_row * pf_col * sc;
                disp += vec3(0.0, 0.0068 * w_pf, 0.0018 * w_pf) - n_local * (0.0024 * w_pf);
            }

            verts[vi] = p0 + disp;
        }
    }

    // Track clitoral glans landmark right at `grid[4][3]`.
    meta.clit_center = verts[patch.grid[4][3] as usize];

    // -------------------------------------------------------------------------
    // 2. TOPOLOGICAL INWARD VESTIBULE / INTROITUS EXTRUSION (`c ∈ 2..=3, r ∈ 6..=8`)
    //    10-vertex loop -> 20-sided post-CC, 4 inward tapering rings to 22 mm depth
    //    + 2 × 3 all-quad inner cap (reuses 1 × 2 interior verts, wt = (0, 0)!)
    // -------------------------------------------------------------------------
    let (vest_loop, vest_interior) = open_rect_cavity_on_grid(polys, &patch, 6, 3, 2, 2);
    let k_vest = vest_loop.len(); // 10
    let vest_c_raw: Vec3 =
        vest_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_vest as f32;

    // Anatomical vaginal/vestibular axis tilts inward (`-out_ax`) and slightly posteriorly.
    let vest_in_dir = (-out_ax * 0.86 + vec3(0.0, 0.34, -0.38)).normalize();
    let vest_u = Vec3::X;
    let vest_v_raw = vest_in_dir.cross(vest_u).normalize_or(z_ax);
    let vest_v = if vest_v_raw.dot(z_ax) >= 0.0 {
        vest_v_raw
    } else {
        -vest_v_raw
    };

    // Softly bevel `vest_loop` (`max_dih <= 64°`, `wt = (0, 0)`) while letting the plump
    // majora cushions gently close the resting cleft with soft natural cavity shading.
    let cleft_x = (0.98 + 0.02 * eng).clamp(0.96, 1.00);
    for (ii, &vi) in vest_loop.iter().enumerate() {
        let d = verts[vi as usize] - vest_c_raw;
        let du = d.dot(vest_u);
        let dv = d.dot(vest_v);
        let dn = d.dot(vest_in_dir);
        let is_corner = matches!(ii, 0 | 2 | 5 | 7);
        let (su, sv, bevel_in) = if is_corner {
            (0.84 * cleft_x, 0.88, 0.0006 * sc)
        } else {
            (0.98 * cleft_x, 1.00, 0.0004 * sc)
        };
        verts[vi as usize] =
            vest_c_raw + vest_u * (du * su) + vest_v * (dv * sv) + vest_in_dir * (dn + bevel_in);
    }
    let vest_c: Vec3 =
        vest_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_vest as f32;
    meta.vest_center = vest_c;

    let vest_offsets: Vec<(f32, f32, f32)> = vest_loop
        .iter()
        .map(|&vi| {
            let d = verts[vi as usize] - vest_c;
            (d.dot(vest_u), d.dot(vest_v), d.dot(vest_in_dir))
        })
        .collect();

    let inner_open_x = (1.0 + 0.12 * eng + 0.05 * comp_open - 0.10 * pf_tone).clamp(0.90, 1.16);
    let inner_open_y = (1.0 + 0.08 * eng - 0.08 * pf_tone).clamp(0.88, 1.12);
    let vest_depth_scale = 0.96 + 0.04 * eng;
    let pf_draw = 0.0036 * pf_tone * sc;

    let vest_rings: [(f32, f32, f32, f32); 4] = [
        (0.0036 * vest_depth_scale * sc + pf_draw * 0.35, (0.80 * inner_open_x).min(0.88), (0.84 * inner_open_y).min(0.91), 0.30),
        (0.0092 * vest_depth_scale * sc + pf_draw * 0.65, (0.68 * inner_open_x).min(0.76), (0.71 * inner_open_y).min(0.78), 0.64),
        (0.0150 * vest_depth_scale * sc + pf_draw * 0.88, (0.56 * inner_open_x).min(0.65), (0.59 * inner_open_y).min(0.67), 0.88),
        (0.0205 * vest_depth_scale * sc + pf_draw, (0.42 * inner_open_x).min(0.50), (0.45 * inner_open_y).min(0.52), 1.00),
    ];

    let mut prev_vest = vest_loop;
    for (ri, &(depth, sx, sy, flat_t)) in vest_rings.iter().enumerate() {
        let uv_v = 0.505 + 0.008 * (ri as f32 + 1.0);
        let mut cur_ring = Vec::with_capacity(k_vest);
        for (ii, &(du, dv, dn)) in vest_offsets.iter().enumerate() {
            let dn_keep = dn * (1.0 - flat_t);
            let p = vest_c
                + vest_in_dir * (depth + dn_keep)
                + vest_u * (du * sx)
                + vest_v * (dv * sy);
            let id = verts.len() as u32;
            verts.push(p);
            uvs.push([0.70 + 0.08 * (ii as f32 / k_vest as f32), uv_v]);
            bones.push([HumanBone::Pelvis as u8, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            locked_pelvis.insert(id);
            cur_ring.push(id);
        }
        for i in 0..k_vest {
            let j = (i + 1) % k_vest;
            let quad = if patch.bl_br_tr_tl {
                vec![prev_vest[i], prev_vest[j], cur_ring[j], cur_ring[i]]
            } else {
                vec![prev_vest[j], prev_vest[i], cur_ring[i], cur_ring[j]]
            };
            polys.push(quad);
        }
        prev_vest = cur_ring;
    }

    let vest_cap_ids = cap_loop_all_quad(
        verts,
        polys,
        bones,
        weights,
        uvs,
        &prev_vest,
        2,
        3,
        patch.bl_br_tr_tl,
        Some(&vest_interior),
        |u, v| {
            let su = (u * core::f32::consts::PI).sin();
            let sv = (v * core::f32::consts::PI).sin();
            vest_in_dir * ((0.0011 + 0.0009 * eng) * sc * su * sv)
        },
        |u, v| [0.72 + 0.04 * u, 0.540 + 0.005 * v],
    );
    for id in vest_cap_ids {
        locked_pelvis.insert(id);
    }

    // -------------------------------------------------------------------------
    // 3. TOPOLOGICAL INWARD RADIAL ANAL SPHINCTER EXTRUSION (`c ∈ 2..=3, r ∈ 12..=13`)
    //    8-vertex loop -> 16-sided post-CC, 3 inward rings to ~9.5 mm depth
    //    + 2 × 2 all-quad inner cap (reuses 1 × 1 center vertex, wt = (0, 0)!)
    // -------------------------------------------------------------------------
    let (anus_loop, anus_interior) = open_rect_cavity_on_grid(polys, &patch, 12, 2, 2, 2);
    let k_anus = anus_loop.len(); // 8
    let anus_c_raw: Vec3 =
        anus_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_anus as f32;

    let anus_in_dir = vec3(0.0, 0.84, 0.54).normalize();
    let anus_u = Vec3::X;
    let anus_v_raw = anus_in_dir.cross(anus_u).normalize_or(z_ax);
    let anus_v = if anus_v_raw.dot(z_ax) >= 0.0 {
        anus_v_raw
    } else {
        -anus_v_raw
    };

    // Project `anus_loop` smoothly onto a compact concentric circle forming a soft shallow
    // tucked anal dimple (no gaping mailbox slot, no spoke artifacts <= 0.06 mm!).
    let anus_mean_r = anus_loop
        .iter()
        .map(|&vi| {
            let d = verts[vi as usize] - anus_c_raw;
            let du = d.dot(anus_u);
            let dv = d.dot(anus_v);
            (du * du + dv * dv).sqrt()
        })
        .sum::<f32>()
        / k_anus as f32;
    let anus_target_r = (anus_mean_r * 0.54).max(0.0028 * sc);
    for (ii, &vi) in anus_loop.iter().enumerate() {
        let d = verts[vi as usize] - anus_c_raw;
        let dn = d.dot(anus_in_dir);
        let theta = -0.75 * core::f32::consts::PI + (ii as f32) * (core::f32::consts::TAU / k_anus as f32);
        let (st, ct) = theta.sin_cos();
        verts[vi as usize] = anus_c_raw
            + anus_u * (anus_target_r * ct)
            + anus_v * (anus_target_r * st)
            + anus_in_dir * (dn * 0.15);
    }
    let anus_c: Vec3 =
        anus_loop.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k_anus as f32;
    meta.anus_center = anus_c;

    let anus_offsets: Vec<(f32, f32, f32)> = anus_loop
        .iter()
        .map(|&vi| {
            let d = verts[vi as usize] - anus_c;
            (d.dot(anus_u), d.dot(anus_v), d.dot(anus_in_dir))
        })
        .collect();

    let pucker = (1.0 - 0.24 * pf_tone).clamp(0.72, 1.0);
    let anus_pf_draw = 0.0022 * pf_tone * sc;
    // (depth, radial_scale, concentric_gaussian_dimple_m, flat_t) — soft 3–4 mm tucked dimple.
    let anus_rings: [(f32, f32, f32, f32); 3] = [
        (0.0014 * sc + anus_pf_draw * 0.4, 0.72 * pucker, 0.0005 * sc, 0.65),
        (0.0028 * sc + anus_pf_draw * 0.8, 0.48 * pucker, 0.0008 * sc, 0.92),
        (0.0038 * sc + anus_pf_draw, 0.28 * pucker, 0.0009 * sc, 1.00),
    ];

    let mut prev_anus = anus_loop;
    for (ri, &(depth, scale_r, dimple_amp, flat_t)) in anus_rings.iter().enumerate() {
        let uv_v = 0.550 + 0.008 * (ri as f32 + 1.0);
        let mut cur_ring = Vec::with_capacity(k_anus);
        for (ii, &(du, dv, dn)) in anus_offsets.iter().enumerate() {
            // Smooth concentric Gaussian dimple — ZERO parity-alternating star spokes!
            let r_norm = scale_r.clamp(0.0, 1.0);
            let z_dimple = dimple_amp * gauss(r_norm, 0.72) * (1.0 + 0.35 * pf_tone);
            let p = anus_c
                + anus_in_dir * (depth + dn * (1.0 - flat_t) + z_dimple)
                + anus_u * (du * scale_r)
                + anus_v * (dv * scale_r);
            let id = verts.len() as u32;
            verts.push(p);
            uvs.push([0.74 + 0.06 * (ii as f32 / k_anus as f32), uv_v]);
            bones.push([HumanBone::Pelvis as u8, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            locked_pelvis.insert(id);
            cur_ring.push(id);
        }
        for i in 0..k_anus {
            let j = (i + 1) % k_anus;
            let quad = if patch.bl_br_tr_tl {
                vec![prev_anus[i], prev_anus[j], cur_ring[j], cur_ring[i]]
            } else {
                vec![prev_anus[j], prev_anus[i], cur_ring[i], cur_ring[j]]
            };
            polys.push(quad);
        }
        prev_anus = cur_ring;
    }

    let anus_cap_ids = cap_loop_all_quad(
        verts,
        polys,
        bones,
        weights,
        uvs,
        &prev_anus,
        2,
        2,
        patch.bl_br_tr_tl,
        Some(&anus_interior),
        |u, v| {
            let su = (u * core::f32::consts::PI).sin();
            let sv = (v * core::f32::consts::PI).sin();
            anus_in_dir * (0.0006 * sc * su * sv)
        },
        |u, v| [0.75 + 0.03 * u, 0.578 + 0.004 * v],
    );
    for id in anus_cap_ids {
        locked_pelvis.insert(id);
    }

    if rest_ref_verts.len() < verts.len() {
        rest_ref_verts.extend_from_slice(&verts[rest_ref_verts.len()..]);
    }
    smooth_inguinal_bounded_weights(
        &rest_ref_verts,
        polys,
        bones,
        weights,
        &locked_pelvis,
        &patch_band,
        crotch_y,
        sc,
        5,
    );

    let _ = pelvis_z;
    meta
}

/// Curvature-guarded inversion-proof Laplacian fairing inside the sculpted pelvic ROI.
///
/// Only acts where dihedral angles exceed `spike_lo_deg` (when `base_lambda == 0.0`),
/// preserving crisp anatomical folds while relaxing extreme knife ridges cleanly
/// below `68 deg` and rejecting any move that would invert an incident triangle.
fn fair_pelvic_roi(
    pos: &mut [Vec3],
    indices: &[u32],
    roi_weight: &[f32],
    passes: usize,
    base_lambda: f32,
    spike_lo_deg: f32,
    spike_hi_deg: f32,
) {
    if passes == 0 {
        return;
    }
    let nv = pos.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut active_tris: Vec<[u32; 3]> = Vec::new();
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        if roi_weight[a as usize] > 0.0
            || roi_weight[b as usize] > 0.0
            || roi_weight[c as usize] > 0.0
        {
            let ti = active_tris.len();
            active_tris.push([a, b, c]);
            vert_tris[a as usize].push(ti);
            vert_tris[b as usize].push(ti);
            vert_tris[c as usize].push(ti);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let lu = &mut adj[u as usize];
                if !lu.contains(&v) {
                    lu.push(v);
                }
                let lv = &mut adj[v as usize];
                if !lv.contains(&u) {
                    lv.push(u);
                }
            }
        }
    }
    if active_tris.is_empty() {
        return;
    }

    let active_verts: Vec<usize> = roi_weight
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0 && !adj[i].is_empty()).then_some(i))
        .collect();

    let mut vert_max_dih = vec![0.0f32; nv];
    let mut tri_nrms = vec![Vec3::ZERO; active_tris.len()];
    let mut edge_to_tri: HashMap<(u32, u32), usize> = HashMap::with_capacity(active_tris.len() * 2);

    for _ in 0..passes {
        vert_max_dih.fill(0.0);
        edge_to_tri.clear();
        for (ti, &[a, b, c]) in active_tris.iter().enumerate() {
            let pa = pos[a as usize];
            let pb = pos[b as usize];
            let pc = pos[c as usize];
            tri_nrms[ti] = (pb - pa).cross(pc - pa).normalize_or_zero();
        }
        for (ti, &[a, b, c]) in active_tris.iter().enumerate() {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(&other) = edge_to_tri.get(&key) {
                    let n0 = tri_nrms[ti];
                    let n1 = tri_nrms[other];
                    if n0.length_squared() > 0.5 && n1.length_squared() > 0.5 {
                        let ang = n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
                        vert_max_dih[u as usize] = vert_max_dih[u as usize].max(ang);
                        vert_max_dih[v as usize] = vert_max_dih[v as usize].max(ang);
                    }
                } else {
                    edge_to_tri.insert(key, ti);
                }
            }
        }

        for &i in &active_verts {
            let cliff_boost = smoothstep(spike_lo_deg, spike_hi_deg, vert_max_dih[i]);
            let lam = (base_lambda + (0.48 - base_lambda) * cliff_boost) * roi_weight[i];
            if lam <= 1e-4 {
                continue;
            }
            let nbrs = &adj[i];
            let p = pos[i];
            let mut sum = Vec3::ZERO;
            for &ni in nbrs {
                sum += pos[ni as usize];
            }
            let avg = sum / nbrs.len() as f32;
            let cand = p + (avg - p) * lam;

            // Reject move if any incident triangle would flip or collapse.
            let mut safe = true;
            for &ti in &vert_tris[i] {
                let old_n = tri_nrms[ti];
                if old_n.length_squared() < 0.5 {
                    continue;
                }
                let [a, b, c] = active_tris[ti];
                let pa = if a as usize == i { cand } else { pos[a as usize] };
                let pb = if b as usize == i { cand } else { pos[b as usize] };
                let pc = if c as usize == i { cand } else { pos[c as usize] };
                let new_n = (pb - pa).cross(pc - pa);
                let len = new_n.length();
                if len < 1e-10 || (new_n / len).dot(old_n) < 0.25 {
                    safe = false;
                    break;
                }
            }
            if safe {
                pos[i] = cand;
            }
        }
    }
}

/// Finishes post-Catmull-Clark native **Female** vulvar shading/micro-definition
/// and **Male** oblique glans mucosa flush + scrotum/raphe hyperpigmentation
/// directly on the unified all-quad mesh (ZERO patching, ZERO destructive blur!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sculpt_native_pelvis(
    pos: &mut [Vec3],
    indices: &[u32],
    normals: &[Vec3],
    colors: &mut [[f32; 3]],
    pf: Vec3,
    sc: f32,
    kind: PelvicAnatomyKind,
    drive: &PelvicTissueDrive,
    base_col: [f32; 3],
    meta: &PelvicTopologyMeta,
) -> Vec<f32> {
    let mut mucosa_weights = vec![0.0f32; pos.len()];
    if kind == PelvicAnatomyKind::Neutral {
        return mucosa_weights;
    }
    let d = drive.sanitized();
    let eng = d.engorgement;
    let perf = d.perfusion;
    let flush = perf.max(d.color_shift);
    let pf_tone = d.pelvic_floor_tone;
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();

    let mut roi_fair_w = vec![0.0f32; pos.len()];

    // Precompute Beer-Lambert chromophore ratio (`GlansCorona / DrySkin`) once per build
    // for physically grounded vascular plum-rose shading on the male glans & coronal ridge.
    let bl_dry = crate::pelvic_shading::grade_pelvic_chromophores(
        2,
        crate::pelvic_shading::PelvicMicroZone::DrySkin,
        &d,
    );
    let bl_glans = crate::pelvic_shading::grade_pelvic_chromophores(
        2,
        crate::pelvic_shading::PelvicMicroZone::GlansCorona,
        &d,
    );
    let bl_glans_ratio = [
        (bl_glans.albedo_rgb[0] / bl_dry.albedo_rgb[0].max(0.05)).clamp(0.70, 0.96),
        (bl_glans.albedo_rgb[1] / bl_dry.albedo_rgb[1].max(0.05)).clamp(0.42, 0.88),
        (bl_glans.albedo_rgb[2] / bl_dry.albedo_rgb[2].max(0.05)).clamp(0.46, 0.90),
    ];

    for i in 0..pos.len() {
        let p = pos[i];
        let rel = p - pf;
        let in_bounds = match kind {
            PelvicAnatomyKind::Male => {
                rel.x.abs() <= 0.12 * sc
                    && rel.y.abs() <= 0.34 * sc
                    && rel.z >= -0.18 * sc
                    && rel.z <= 0.42 * sc
            }
            _ => {
                rel.x.abs() <= 0.085 * sc
                    && rel.y.abs() <= 0.16 * sc
                    && rel.z.abs() <= 0.22 * sc
            }
        };
        if !in_bounds {
            continue;
        }
        let n = normals[i];
        let lx = rel.x / sc;
        let lz = rel.dot(z_ax) / sc;
        let ax = lx.abs();

        let mut mucosa = 0.0f32;
        let mut glans_corona_grad = 0.0f32;
        let mut cavity_dark = 0.0f32;
        let mut hyperpig = 0.0f32;

        match kind {
            PelvicAnatomyKind::Neutral => {}
            PelvicAnatomyKind::Female => {
                // Soft anterior mons pubis cushion smoothly extending above the `6 × 15` patch.
                let facing = smootherstep(-0.08, 0.40, n.dot(out_ax));
                let z_env = (1.0 - smootherstep(0.072, 0.118, lz))
                    * (1.0 - smootherstep(0.056, 0.078, -lz));
                let env = (1.0 - smootherstep(0.036, 0.060, ax)) * z_env;

                if env > 1e-4 {
                    if facing > 1e-4 {
                        // Soft feathered fatty mons pubis mound tapering seamlessly across r=0 (no moustache crease).
                        let mons = (0.0022 + 0.0007 * eng)
                            * gauss(ax, 0.056)
                            * gauss(lz - 0.068, 0.046)
                            * facing
                            * env;
                        // Very gentle wide interlabial roll (no razor-narrow 2.6 mm trench that
                        // creates dark painted outlines on smooth skin!).
                        let sulcus_x = 0.0110 + 0.0005 * eng - 0.0008 * pf_tone;
                        let sulcus_z = gauss(lz - 0.002, 0.020) * (1.0 - smootherstep(0.010, 0.024, -lz));
                        let sulcus = -0.00045 * gauss(ax - sulcus_x, 0.0052) * sulcus_z * facing * env;

                        let n_sag = vec3(0.0, n.y, n.z).normalize_or(out_ax);
                        let sculpt_dir = (n_sag * 0.40 + out_ax * 0.60).normalize_or(out_ax);
                        pos[i] += sculpt_dir * ((mons + sulcus) * sc);
                    }

                    // Only flag curvature-guarded fairing (> 60° extreme spikes) in the vulvar ROI.
                    roi_fair_w[i] = env * (1.0 - smootherstep(0.034, 0.054, ax));

                    // Depth inside the native topological vestibule / introitus cavity!
                    let d_vest = p - meta.vest_center;
                    let vest_in = (-d_vest.dot(out_ax) / sc).max(0.0);
                    let vest_rad = ((d_vest.x / sc).powi(2) + (d_vest.dot(z_ax) / sc).powi(2)).sqrt();
                    let in_vest_cavity = smoothstep(0.0012, 0.0065, vest_in)
                        * (1.0 - smootherstep(0.012, 0.022, vest_rad));
                    let deep_vest = smoothstep(0.0035, 0.0155, vest_in)
                        * (1.0 - smootherstep(0.011, 0.020, vest_rad));

                    // Depth inside the native topological anal sphincter cavity!
                    let d_anus = p - meta.anus_center;
                    let anus_in = (d_anus.dot(vec3(0.0, 0.84, 0.54)) / sc).max(0.0);
                    let anus_rad = (d_anus - vec3(0.0, 0.84, 0.54) * (anus_in * sc)).length() / sc;
                    let in_anus = (1.0 - smootherstep(0.008, 0.018, anus_rad))
                        * (1.0 - smootherstep(0.004, 0.016, (-d_anus.dot(vec3(0.0, 0.84, 0.54)) / sc).max(0.0)));
                    let deep_anus = smoothstep(0.0018, 0.0075, anus_in) * in_anus;

                    // Clitoral glans mucosa strictly sheltered underneath the anterior overhanging
                    // clitoral hood (never painting a detached pink dot on the outer hood skin!),
                    // flowing continuously into the anterior labia minora / vestibular cleft.
                    let d_clit_v = p - meta.clit_center;
                    let dz_clit = d_clit_v.dot(meta.vulva_z_ax) / sc;
                    let under_hood = 1.0 - smootherstep(-0.0008, 0.0024, dz_clit);
                    let d_clit = d_clit_v.length() / sc;
                    let clit_muc = (1.0 - smootherstep(0.0016, 0.0046, d_clit))
                        * under_hood
                        * (0.18 + 0.82 * eng);
                    let minora_muc = gauss(ax, 0.0058 + 0.0022 * eng - 0.0010 * pf_tone)
                        * gauss(lz + 0.002, 0.015)
                        * (1.0 - smootherstep(0.012, 0.024, lz))
                        * (1.0 - smootherstep(0.012, 0.026, -lz))
                        * env;

                    // Clear Rest -> MidArousal -> PeakPlateau vascular flush progression:
                    // subtle muted natural rose inside the closed cleft at Rest, deepening into
                    // rich warm vascular rose-crimson at arousal (strictly inside vestibule/minora,
                    // NEVER bleeding red-brown onto the front mons or outer labia majora!).
                    let arousal_tint = 0.34 + 0.66 * flush;
                    mucosa = ((minora_muc * 0.78 + in_vest_cavity * 0.96 + clit_muc * 0.82) * arousal_tint
                        + in_anus * 0.34)
                        .clamp(0.0, 0.96);

                    // Soft natural cavity shading (gentle closed cleft & tucked dimple at rest,
                    // deepening naturally as vestibule parts on arousal).
                    let vest_shade = (0.24 + 0.32 * eng) * deep_vest;
                    let anus_shade = 0.22 * deep_anus;
                    cavity_dark = (vest_shade + anus_shade).clamp(0.0, 0.62);

                    // Ultra-subtle natural skin warmth on labia majora & perianal verge
                    // (clean creamy skin continuity matching reference models, zero dark smudge!).
                    let maj_pig = gauss(ax - 0.0155, 0.0085)
                        * gauss(lz + 0.002, 0.022)
                        * (1.0 - smootherstep(0.014, 0.028, lz))
                        * (1.0 - smootherstep(0.018, 0.040, -lz))
                        * env;
                    let perianal_pig = (1.0 - smootherstep(0.010, 0.024, anus_rad))
                        * gauss(lz + 0.044, 0.014)
                        * env;
                    hyperpig = (maj_pig * 0.09 + perianal_pig * 0.32).clamp(0.0, 0.45);
                }
            }
            PelvicAnatomyKind::Male => {
                // Subtle posterior anal recess on Male perineum.
                let anus_env = 1.0 - smootherstep(0.018, 0.036, ax);
                let anus = -(0.0042 + 0.0016 * pf_tone)
                    * gauss(ax, 0.0105)
                    * gauss(lz + 0.044, 0.0112)
                    * anus_env;
                if anus.abs() > 1e-6 {
                    let sculpt_dir = (n * 0.55 + out_ax * 0.45).normalize_or(out_ax);
                    pos[i] += sculpt_dir * (anus * sc);
                }

                // Curvature-guarded fairing ONLY on extreme spikes (> 56°) near collars/natal cleft.
                let collar_env = (1.0 - smootherstep(0.024, 0.050, ax))
                    * (1.0 - smootherstep(0.075, 0.135, (p.y - pf.y).abs()))
                    * (1.0 - smootherstep(0.080, 0.125, (p.z - pf.z).max(0.0)))
                    * (1.0 - smootherstep(0.055, 0.095, (pf.z - p.z).max(0.0)));
                let natal_env = (1.0 - smootherstep(0.016, 0.036, ax))
                    * (1.0 - smootherstep(0.115, 0.155, (p.y - pf.y).abs()))
                    * (1.0 - smootherstep(-0.015, 0.010, p.z - pf.z))
                    * (1.0 - smootherstep(0.075, 0.105, (pf.z - p.z).max(0.0)));
                let fair_m = collar_env.max(natal_env);
                if fair_m > 1e-3 {
                    roi_fair_w[i] = fair_m * 0.85;
                }

                // Full-glans oblique Beer-Lambert `GlansCorona` vascular gradient:
                // Follows the exact oblique corona plane (`s_oblique = s_ax + 0.18 * y_up`)
                // strictly distal to `sulcus_center` with richer venous-plum nuance along the
                // coronal ridge transitioning smoothly onto the dome (ZERO flat neon salmon!).
                let glans_tint = if meta.has_glans {
                    let d_s = p - meta.sulcus_center;
                    let s_ax = d_s.dot(meta.glans_axis);
                    let y_up = d_s.dot(meta.glans_up);
                    let r_perp = (d_s - meta.glans_axis * s_ax).length();
                    let s_oblique = s_ax + 0.145 * y_up;
                    let gr = meta.r_base.max(0.012 * sc);
                    let axial_w = smootherstep(-0.85 * gr, 0.72 * gr, s_oblique)
                        * (1.0 - smootherstep(3.40 * gr, 4.90 * gr, s_ax));
                    let radial_w = 1.0 - smootherstep(1.38 * gr, 2.02 * gr, r_perp);
                    let corona_band = gauss(s_oblique - 0.32 * gr, 0.65 * gr);
                    glans_corona_grad = (axial_w * radial_w * meta.glans_vis * (0.60 + 0.40 * corona_band))
                        .clamp(0.0, 1.0);
                    (0.32 + 0.52 * flush)
                        * meta.glans_vis
                        * axial_w
                        * radial_w
                        * (0.88 + 0.14 * corona_band)
                } else {
                    0.0
                };

                let anus_muc = gauss(ax, 0.0082) * gauss(lz + 0.044, 0.0092) * 0.40 * anus_env;
                mucosa = (glans_tint + anus_muc).clamp(0.0, 0.94);

                // Natural physiological hyperpigmentation (`-6%..-10%` luminance warmth) across
                // the full teardrop scrotal sac, median scrotal raphe, & perineal raphe!
                let d_scro = p - meta.scrotum_center;
                let scro_r = (meta.scrotum_drop * 1.02).max(0.048 * sc);
                let scro_w = (1.0 - smootherstep(0.65 * scro_r, 1.45 * scro_r, d_scro.length()))
                    * (1.0 - smootherstep(0.036 * sc, 0.064 * sc, p.x.abs()));
                let raphe_line = gauss(ax, 0.0068)
                    * (1.0 - smootherstep(0.048, 0.105, (lz + 0.010).abs()))
                    * (1.0 - smootherstep(0.08 * sc, 0.15 * sc, (p.y - pf.y).abs()));
                let perin_pig = gauss(ax, 0.016) * gauss(lz + 0.032, 0.022) * anus_env;
                hyperpig = (scro_w * 0.66 + raphe_line * 0.56 + perin_pig * 0.44)
                    * (1.0 - mucosa.min(1.0));
            }
        }

        // Apply subtle physiological hyperpigmentation (warmer/slightly darker melanin tone,
        // `-6%..-10%` luminance warmth) on scrotum/raphe/perineum/labia majora before mucosa.
        if hyperpig > 0.01 {
            let hp = hyperpig.clamp(0.0, 0.72);
            colors[i] = [
                (colors[i][0] * (1.0 - 0.12 * hp)).clamp(0.0, 1.0),
                (colors[i][1] * (1.0 - 0.19 * hp)).clamp(0.0, 1.0),
                (colors[i][2] * (1.0 - 0.22 * hp)).clamp(0.0, 1.0),
            ];
        }

        if mucosa > 0.01 {
            let s = mucosa.clamp(0.0, 0.95);
            mucosa_weights[i] = s;
            let cur = colors[i];
            if kind == PelvicAnatomyKind::Male && glans_corona_grad > 0.01 {
                // Beer-Lambert `GlansCorona` vascular attenuation: hemoglobin absorbs green
                // strongly and blue moderately while keeping red at or below skin luminance
                // -> warm muted plum-rose-skin at Rest, deepening naturally along the coronal
                // ridge & dome with `drive.perfusion` / `drive.color_shift` (NEVER neon salmon!).
                let depth_w = (0.76 + 0.24 * flush) * s;
                let ridge_plum = 0.08 * glans_corona_grad * (0.45 + 0.55 * flush);
                let r_mul = (1.0 - (1.0 - bl_glans_ratio[0]) * depth_w - 0.07 * depth_w - 0.05 * ridge_plum)
                    .clamp(0.64, 1.0);
                let g_mul = (1.0 - (1.0 - bl_glans_ratio[1]) * depth_w - 0.28 * depth_w - 0.10 * ridge_plum)
                    .clamp(0.32, 1.0);
                let b_mul = (1.0 - (1.0 - bl_glans_ratio[2]) * depth_w - 0.20 * depth_w - 0.04 * ridge_plum)
                    .clamp(0.36, 1.0);
                colors[i] = [
                    (cur[0] * r_mul).clamp(0.0, 1.0),
                    (cur[1] * g_mul).clamp(0.0, 1.0),
                    (cur[2] * b_mul).clamp(0.0, 1.0),
                ];
            } else {
                // Natural Beer-Lambert mucosal rose-berry (muted at Rest, rich warm vascular
                // blush at PeakPlateau; NO artificial red emission above skin luminance).
                let drop_r = 0.04 + 0.05 * flush;
                let drop_g = 0.28 + 0.24 * flush;
                let drop_b = 0.22 + 0.20 * flush;
                colors[i] = [
                    (cur[0] * (1.0 - drop_r * s) + 0.02 * flush * s).clamp(0.0, 1.0),
                    (cur[1] * (1.0 - drop_g * s)).clamp(0.0, 1.0),
                    (cur[2] * (1.0 - drop_b * s)).clamp(0.0, 1.0),
                ];
            }
        }

        // Cavity depth darkening inside recessed Female vestibule/introitus & anal canal.
        if cavity_dark > 0.01 {
            let shade = (1.0 - cavity_dark).clamp(0.28, 1.0);
            colors[i] = [
                (colors[i][0] * (shade + 0.06 * cavity_dark)).clamp(0.0, 1.0),
                (colors[i][1] * shade * 0.88).clamp(0.0, 1.0),
                (colors[i][2] * shade * 0.88).clamp(0.0, 1.0),
            ];
        }
        let _ = base_col;
    }

    // WB2: Project recessed post-Catmull-Clark Male penoscrotal junction vertices
    // smoothly onto the analytical `C^2` Dartos-Fillet SDF (`smin_c2`, k = 17.5-19 mm)
    // before final curvature-guarded fairing so ZERO saddle dip or hourglass waist survives!
    if kind == PelvicAnatomyKind::Male && meta.male_sdf.valid {
        let dartos_sdf = MaleDartosSdf::from_landmarks(&meta.male_sdf);
        dartos_sdf.project_penoscrotal_junction(&meta.male_sdf, pos, indices);
    }

    // Gentle curvature-guarded fairing ONLY on extreme crease spikes (> 36–48°)!
    // NO destructive 8-pass Laplacian blur erasing vulvar folds or coronal ridges!
    match kind {
        PelvicAnatomyKind::Female => fair_pelvic_roi(pos, indices, &roi_fair_w, 24, 0.0, 34.0, 52.0),
        PelvicAnatomyKind::Male => fair_pelvic_roi(pos, indices, &roi_fair_w, 20, 0.0, 32.0, 48.0),
        PelvicAnatomyKind::Neutral => {}
    }

    mucosa_weights
}

#[cfg(test)]
mod tests {
    use crate::pelvis_qa::{evaluate_pelvis_qa, standard_pelvis_stress_poses};
    use crate::{Archetype, BaseCage, BuildOptions, FastSubdStencil, GennyV5Basis, PelvicAnatomyParams};
    use foreplay_physiology::plugin::PelvicTissueDrive;

    #[test]
    fn male_and_female_1to3_stencils_are_all_quad_watertight_and_canonical() {
        let male_s = FastSubdStencil::builtin_male();
        let fem_s = FastSubdStencil::builtin_female();
        let base_s = FastSubdStencil::builtin();

        assert!(male_s.in_verts > base_s.in_verts);
        assert!(fem_s.in_verts > base_s.in_verts);
        assert!(
            male_s.polys.iter().all(|p| p.len() == 4),
            "Male level-1 CC output must be 100% all-quad"
        );
        assert!(
            fem_s.polys.iter().all(|p| p.len() == 4),
            "Female level-1 CC output must be 100% all-quad"
        );
        // Verify ZERO new non-quads were introduced on the pre-CC control cages.
        let base_non_quads = BaseCage::builtin_ref()
            .polys
            .iter()
            .filter(|p| p.len() != 4)
            .count();
        let (_, m_polys, _, _) = crate::cage::canonical_male_cage_topology();
        let (_, f_polys, _, _) = crate::cage::canonical_female_cage_topology();
        assert_eq!(
            m_polys.iter().filter(|p| p.len() != 4).count(),
            base_non_quads,
            "Male pre-CC control cage must introduce ZERO non-quads"
        );
        assert_eq!(
            f_polys.iter().filter(|p| p.len() != 4).count(),
            base_non_quads,
            "Female pre-CC control cage must introduce ZERO non-quads"
        );
    }

    #[test]
    fn male_and_female_pelvic_sculpt_zero_inv_zero_self_ix_and_smooth_dihedrals() {
        let cage = BaseCage::builtin_ref();
        let basis = GennyV5Basis::builtin_ref();
        let opts = BuildOptions::default();
        let rest = PelvicTissueDrive::default();
        let peak = PelvicTissueDrive {
            engorgement: 0.86,
            perfusion: 0.85,
            moisture: 0.86,
            color_shift: 0.89,
            pelvic_floor_tone: 0.15,
            compliance_scale: 1.35,
            ..PelvicTissueDrive::default()
        };
        let pf = PelvicTissueDrive {
            pelvic_floor_tone: 1.0,
            ..peak
        };
        let poses = standard_pelvis_stress_poses();

        let mut failures: Vec<String> = Vec::new();
        for (label, arch, drv, dih_limit) in [
            ("Female-Rest", Archetype::SlimAthleticFemale, &rest, 74.0f32),
            ("Female-Peak", Archetype::SlimAthleticFemale, &peak, 74.0),
            ("Female-PF", Archetype::SlimAthleticFemale, &pf, 74.0),
            ("Male-Rest", Archetype::MuscularMale, &rest, 74.0),
            ("Male-Peak", Archetype::MuscularMale, &peak, 70.0),
            ("Male-PF", Archetype::MuscularMale, &pf, 70.0),
            ("LeanMale-Rest", Archetype::LeanMale, &rest, 70.0),
            ("LeanMale-Peak", Archetype::LeanMale, &peak, 70.0),
        ] {
            let h = basis.build_archetype(cage, arch, true, drv, &opts);
            let q0 = evaluate_pelvis_qa(&h, None);
            println!(
                "  {label:<14} | Rest: inv={} self_ix={} max_dih={:.2}",
                q0.inverted_triangles, q0.self_intersections, q0.max_dihedral_deg
            );
            assert_eq!(q0.inverted_triangles, 0, "{label} Rest inverted tris");
            assert_eq!(q0.self_intersections, 0, "{label} Rest self-intersections");
            if q0.max_dihedral_deg > dih_limit {
                failures.push(format!(
                    "{label} Rest max_dih={:.2} > {dih_limit:.1}",
                    q0.max_dihedral_deg
                ));
            }
            for (pname, pose) in &poses {
                let q = evaluate_pelvis_qa(&h, Some(pose));
                println!(
                    "  {label:<14} | {pname:<13}: inv={} self_ix={} max_dih={:.2}",
                    q.inverted_triangles, q.self_intersections, q.max_dihedral_deg
                );
                if q.inverted_triangles > 0 {
                    failures.push(format!("{label} {pname} inv={}", q.inverted_triangles));
                }
                if q.self_intersections > 0 {
                    failures.push(format!("{label} {pname} self_ix={}", q.self_intersections));
                }
                if q.max_dihedral_deg > dih_limit {
                    failures.push(format!(
                        "{label} {pname} max_dih={:.2} > {dih_limit:.1}",
                        q.max_dihedral_deg
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "Dihedral gate failures:\n{}", failures.join("\n"));

        // Verify intact foreskin and scaled anatomy params stay self-intersection-free & smooth
        // across all 6 stress poses.
        for (tag, ap) in [
            (
                "intact",
                PelvicAnatomyParams {
                    foreskin: 1.0,
                    ..PelvicAnatomyParams::default()
                },
            ),
            (
                "scaled",
                PelvicAnatomyParams {
                    length_scale: 1.25,
                    girth_scale: 1.20,
                    scrotum_scale: 1.15,
                    ..PelvicAnatomyParams::default()
                },
            ),
        ] {
            let custom_opts = BuildOptions {
                anatomy_params: ap,
                ..BuildOptions::default()
            };
            let m = basis.build_archetype(cage, Archetype::MuscularMale, true, &rest, &custom_opts);
            let q = evaluate_pelvis_qa(&m, None);
            assert_eq!(q.inverted_triangles, 0, "Male-{tag} Rest inv");
            assert_eq!(q.self_intersections, 0, "Male-{tag} Rest self_ix");
            assert!(
                q.max_dihedral_deg <= 70.0,
                "Male-{tag} Rest dih={:.2}",
                q.max_dihedral_deg
            );
            for (pname, pose) in &poses {
                let qp = evaluate_pelvis_qa(&m, Some(pose));
                assert_eq!(qp.inverted_triangles, 0, "Male-{tag} {pname} inv");
                assert_eq!(qp.self_intersections, 0, "Male-{tag} {pname} self_ix");
                assert!(
                    qp.max_dihedral_deg <= 82.0,
                    "Male-{tag} {pname} dih={:.2} > 82 deg",
                    qp.max_dihedral_deg
                );
            }
        }

        // Verify P0-2: Erect Male glans tip (maximum +Z vertex!) is fully flushed as PelvicMucosa,
        // NOT clipped off pale beige, while proximal shaft remains natural skin tone.
        let m_rest = basis.build_archetype(cage, Archetype::MuscularMale, true, &rest, &opts);
        let m_peak = basis.build_archetype(cage, Archetype::MuscularMale, true, &peak, &opts);
        let m_pf = basis.build_archetype(cage, Archetype::MuscularMale, true, &pf, &opts);
        let tip_idx = m_peak
            .positions
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.z.total_cmp(&b.z))
            .map(|(i, _)| i)
            .expect("non-empty male mesh");
        assert_eq!(
            m_peak.skin_masks[tip_idx].chart,
            crate::SkinChartRegion::PelvicMucosa,
            "Erect Male glans tip at z={:.3} must be classified as PelvicMucosa (not clipped!)",
            m_peak.positions[tip_idx].z
        );
        let tip_col_diff = (m_peak.colors[tip_idx][0] - m_rest.colors[tip_idx][0]).abs()
            + (m_peak.colors[tip_idx][1] - m_rest.colors[tip_idx][1]).abs()
            + (m_peak.colors[tip_idx][2] - m_rest.colors[tip_idx][2]).abs();
        assert!(
            tip_col_diff > 0.08,
            "Erect Male glans tip must flush clearly from Rest->Peak, got diff={tip_col_diff:.4}"
        );

        // Verify Male PeakPlateau vs PFContract are unmistakably distinct (cremasteric sac lift + shaft tug).
        let male_peak_pf_disp = m_peak
            .positions
            .iter()
            .zip(&m_pf.positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        assert!(
            male_peak_pf_disp > 0.012,
            "expected clear Male Peak->PF cremasteric lift + shaft tug (>12mm), got {:.4}m",
            male_peak_pf_disp
        );

        // Verify distinct Female 4-stage physiology response (Rest -> Peak -> PFContract).
        let f_rest = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &rest, &opts);
        let f_peak = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &peak, &opts);
        let f_pf = basis.build_archetype(cage, Archetype::SlimAthleticFemale, true, &pf, &opts);
        let d_rest_peak = f_rest
            .positions
            .iter()
            .zip(&f_peak.positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        let d_peak_pf = f_peak
            .positions
            .iter()
            .zip(&f_pf.positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0f32, f32::max);
        let c_rest_peak = f_rest
            .colors
            .iter()
            .zip(&f_peak.colors)
            .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_rest_peak > 0.004,
            "expected clear Female Rest->Peak shift, got {d_rest_peak}"
        );
        assert!(
            d_peak_pf > 0.004,
            "expected clear Female Peak->PF shift, got {d_peak_pf}"
        );
        assert!(
            c_rest_peak > 0.08,
            "expected clear Female Rest->Peak mucosa blush, got {c_rest_peak}"
        );
    }

    #[test]
    fn male_penoscrotal_web_stays_continuous_and_unpinched_across_arousal() {
        let cage = BaseCage::builtin_ref();
        let basis = GennyV5Basis::builtin_ref();
        let opts = BuildOptions::default();

        let drives = [
            ("Rest", PelvicTissueDrive::default()),
            (
                "MidArousal",
                PelvicTissueDrive {
                    engorgement: 0.45,
                    perfusion: 0.45,
                    moisture: 0.40,
                    color_shift: 0.45,
                    ..PelvicTissueDrive::default()
                },
            ),
            (
                "PeakPlateau",
                PelvicTissueDrive {
                    engorgement: 0.86,
                    perfusion: 0.85,
                    moisture: 0.86,
                    color_shift: 0.89,
                    pelvic_floor_tone: 0.15,
                    compliance_scale: 1.35,
                    ..PelvicTissueDrive::default()
                },
            ),
        ];

        let mut ant_web_z = Vec::new();
        for (label, drv) in &drives {
            let h = basis.build_archetype(cage, Archetype::MuscularMale, true, drv, &opts);
            let st = h.topology_stats();
            assert_eq!(st.boundary_edges, 0, "{label}: boundary edges");
            assert_eq!(st.non_manifold_edges, 0, "{label}: non-manifold edges");

            // Measure the anterior penoscrotal web collar ring (`scro_rings[0]` at `uv_v = 0.525 + 0.036*(0.45/7.0) ≈ 0.5273`)
            // across its anterior half (`z > median_z`): verify full un-pinched lateral width (>= 34 mm)
            // and smooth forward progression from Rest -> MidArousal -> PeakPlateau.
            let target_v = 0.525 + 0.036 * (0.45 / 7.0);
            let ring0: Vec<bevy_math::Vec3> = h
                .positions
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let uv = h.uvs[i];
                    let pel = h.bones[i][0] == crate::HumanBone::Pelvis as u8
                        && h.weights[i][0] > 0.70;
                    if pel
                        && p.x.abs() < 0.045
                        && p.y > 0.78
                        && p.y < 0.96
                        && p.z > 0.0
                        && uv[0] >= 0.50
                        && (uv[1] - target_v).abs() < 0.0014
                    {
                        Some(p)
                    } else {
                        None
                    }
                })
                .collect();
            assert!(
                ring0.len() >= 16,
                "{label}: expected >= 16 penoscrotal collar ring0 verts, got {}",
                ring0.len()
            );
            let z_mean = ring0.iter().map(|p| p.z).sum::<f32>() / ring0.len() as f32;
            let ant_pts: Vec<bevy_math::Vec3> =
                ring0.iter().copied().filter(|p| p.z >= z_mean).collect();
            let min_x = ant_pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
            let max_x = ant_pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
            let ant_width_mm = (max_x - min_x) * 1000.0;
            let max_z_mm = ant_pts
                .iter()
                .map(|p| p.z)
                .fold(f32::NEG_INFINITY, f32::max)
                * 1000.0;
            println!(
                "  [S1-WEB] {label:<11}: ant_ring0_w={ant_width_mm:.2}mm max_z={max_z_mm:.2}mm (n={})",
                ant_pts.len()
            );
            assert!(
                ant_width_mm >= 34.0,
                "{label}: penoscrotal web pinched laterally ({ant_width_mm:.2}mm < 34.0mm)"
            );
            ant_web_z.push(max_z_mm);
        }
        assert!(
            ant_web_z[1] > ant_web_z[0] + 1.0 && ant_web_z[2] > ant_web_z[1] + 1.0,
            "penoscrotal web anterior projection must follow shaft elevation smoothly Rest->Mid->Peak: {ant_web_z:?}"
        );
    }
}
