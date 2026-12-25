// SPDX-License-Identifier: GPL-3.0-only

//! Animated whole-body composer stitching any opt-in [`PelvicSurfaceProvider`]
//! cleanly onto a rigged, animated `foreplay_people::Person` using a
//! sacrum-isolated Horn quaternion `SO(3)` pelvic-girdle frame and fold-free
//! bounded-stretch elastic collar relaxation.
//!
//! > **Architecture Note:** For zero-seam production humans, watertight
//! > `genny-v5` is the primary path. [`PelvicBodyComposer`] serves as the
//! > legacy `MHR` compatibility adapter for stitching opt-in pelvic surfaces onto
//! > `foreplay_people::Person`.
//!
//! Default builds pass [`crate::EmptySurfaceProvider`], returning the exact
//! unmodified `person.mesh(posed_skin)` with zero genital vertices and zero
//! masked host triangles.

use std::sync::{Arc, RwLock};

use bevy_math::Vec3;
use foreplay_people::person::Person;
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anchors::PelvicAnchorFrame;
use crate::inverse_fit::OrientedPoint;
use crate::live_conformer::HostSaddleSurface;
use crate::surface::{PelvicParameters, PelvicSurfaceOutput, PelvicSurfaceProvider};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(FNV_PRIME)
}

#[inline]
fn fnv_u32(h: u64, v: u32) -> u64 {
    fnv_u64(h, u64::from(v))
}

/// Quantitative deformation, stretching, and seam-integrity diagnostics for a
/// composed animated pelvic mesh relative to rest pose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PelvicPoseMetrics {
    /// True max Euclidean distance (mm) from final composed pelvic boundary
    /// vertices to the actual posed host groin triangles (`posed_skin`),
    /// measured after all relaxation and anti-fold guards (never circular).
    pub true_rim_seam_max_mm: f32,
    /// Max non-rigid displacement (mm) of the host groin skin relative to the
    /// rigid sacrum `SO(3)` frame (proves how hard the pose stretched the groin).
    pub collar_stretch_delta_max_mm: f32,
    /// Minimum posed-to-rest edge length ratio across the pelvic mesh.
    pub min_edge_stretch: f32,
    /// Mean posed-to-rest edge length ratio across the pelvic mesh.
    pub mean_edge_stretch: f32,
    /// Maximum posed-to-rest edge length ratio across the pelvic mesh.
    pub max_edge_stretch: f32,
    /// Number of pelvic triangles whose normal flipped (`dot < 0`) relative to
    /// their rest local orientation.
    pub inverted_triangles: usize,
    /// Number of collapsed/degenerate pelvic triangles (`area < 1e-10 m^2`).
    pub degenerate_triangles: usize,
    /// Centroid displacement (mm) of the pelvic surface from rest pose.
    pub pelvis_displacement_mm: f32,
    /// Per-pelvis-vertex mean incident edge stretch ratio (`1.0` = unstretched).
    pub per_vertex_stretch: Vec<f32>,
}

/// Unified render-ready body + opt-in pelvic surface mesh in world metres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComposedBodyMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub host_vertex_count: usize,
    pub pelvis_vertex_count: usize,
    pub masked_host_triangles: usize,
    /// True max distance (mm) from final composed pelvic boundary vertices to
    /// actual posed host groin triangles (`posed_skin`).
    pub rim_seam_max_mm: f32,
    /// Max non-rigid groin skin shift (mm) absorbed by the elastic collar.
    pub collar_stretch_delta_max_mm: f32,
}

impl ComposedBodyMesh {
    /// Exports this unified animated mesh as a Wavefront `.obj` string.
    #[must_use]
    pub fn to_obj(&self) -> String {
        let mut s = String::with_capacity(self.positions.len() * 32 + self.indices.len() * 12);
        s.push_str("# genny-pelvis animated composed body mesh\n");
        for p in &self.positions {
            s.push_str(&format!("v {:.5} {:.5} {:.5}\n", p[0], p[1], p[2]));
        }
        for tri in self.indices.chunks_exact(3) {
            s.push_str(&format!("f {} {} {}\n", tri[0] + 1, tri[1] + 1, tri[2] + 1));
        }
        s
    }

    /// Validates finite attributes and in-bounds indices.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let n = self.positions.len();
        self.normals.len() == n
            && self.uvs.len() == n
            && self.colors.len() == n
            && self.indices.len().is_multiple_of(3)
            && self.indices.iter().all(|&i| (i as usize) < n)
            && self
                .positions
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            && self
                .normals
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
    }

    /// Measures real posed edge stretch ratios, triangle inversion/degeneracy,
    /// and displacement of the pelvic submesh relative to a rest-pose
    /// `ComposedBodyMesh` built with the same topology.
    #[must_use]
    pub fn measure_pose_metrics(
        &self,
        rest: &ComposedBodyMesh,
        pelvis_indices: &[u32],
    ) -> PelvicPoseMetrics {
        let nv = self.pelvis_vertex_count;
        if nv == 0 || rest.pelvis_vertex_count != nv {
            return PelvicPoseMetrics {
                true_rim_seam_max_mm: self.rim_seam_max_mm,
                collar_stretch_delta_max_mm: self.collar_stretch_delta_max_mm,
                ..PelvicPoseMetrics::default()
            };
        }
        let posed_slice = &self.positions[self.host_vertex_count..self.host_vertex_count + nv];
        let rest_slice = &rest.positions[rest.host_vertex_count..rest.host_vertex_count + nv];

        let mut rest_c = Vec3::ZERO;
        let mut posed_c = Vec3::ZERO;
        for (r, p) in rest_slice.iter().zip(posed_slice) {
            rest_c += Vec3::from_array(*r);
            posed_c += Vec3::from_array(*p);
        }
        rest_c /= nv as f32;
        posed_c /= nv as f32;
        let pelvis_displacement_mm = posed_c.distance(rest_c) * 1000.0;

        // Rigid Horn SO(3) fit of rest->posed pelvic vertices to detect true
        // local triangle flips independent of global body rotation.
        let refs: Vec<(u32, [f64; 3])> = rest_slice
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u32, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]))
            .collect();
        let posed_vecs: Vec<Vec3> = posed_slice.iter().map(|&p| Vec3::from_array(p)).collect();
        let r_mat = crate::skin_frame::horn_so3_cloud(&refs, &posed_vecs);
        let rot_vec = |v: Vec3| -> Vec3 {
            let (dx, dy, dz) = (f64::from(v.x), f64::from(v.y), f64::from(v.z));
            Vec3::new(
                (r_mat[0][0] * dx + r_mat[0][1] * dy + r_mat[0][2] * dz) as f32,
                (r_mat[1][0] * dx + r_mat[1][1] * dy + r_mat[1][2] * dz) as f32,
                (r_mat[2][0] * dx + r_mat[2][1] * dy + r_mat[2][2] * dz) as f32,
            )
        };

        let mut min_stretch = f32::INFINITY;
        let mut max_stretch = 0.0f32;
        let mut sum_stretch = 0.0f64;
        let mut edge_count = 0usize;
        let mut vert_stretch_sum = vec![0.0f32; nv];
        let mut vert_stretch_cnt = vec![0u32; nv];
        let mut inverted_triangles = 0usize;
        let mut degenerate_triangles = 0usize;

        for tri in pelvis_indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= nv || i1 >= nv || i2 >= nv {
                continue;
            }
            let (r0, r1, r2) = (
                Vec3::from_array(rest_slice[i0]),
                Vec3::from_array(rest_slice[i1]),
                Vec3::from_array(rest_slice[i2]),
            );
            let (p0, p1, p2) = (posed_vecs[i0], posed_vecs[i1], posed_vecs[i2]);

            let rn = (r1 - r0).cross(r2 - r0);
            let pn = (p1 - p0).cross(p2 - p0);
            let area = 0.5 * pn.length();
            if area < 1e-10 {
                degenerate_triangles += 1;
            } else if rot_vec(rn).dot(pn) < 0.0 {
                inverted_triangles += 1;
            }

            for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                let rl = Vec3::from_array(rest_slice[a]).distance(Vec3::from_array(rest_slice[b]));
                if rl > 1e-6 {
                    let pl = posed_vecs[a].distance(posed_vecs[b]);
                    let ratio = pl / rl;
                    min_stretch = min_stretch.min(ratio);
                    max_stretch = max_stretch.max(ratio);
                    sum_stretch += f64::from(ratio);
                    edge_count += 1;
                    vert_stretch_sum[a] += ratio;
                    vert_stretch_cnt[a] += 1;
                    vert_stretch_sum[b] += ratio;
                    vert_stretch_cnt[b] += 1;
                }
            }
        }

        let per_vertex_stretch: Vec<f32> = vert_stretch_sum
            .into_iter()
            .zip(vert_stretch_cnt)
            .map(|(s, c)| if c > 0 { s / c as f32 } else { 1.0 })
            .collect();

        PelvicPoseMetrics {
            true_rim_seam_max_mm: self.rim_seam_max_mm,
            collar_stretch_delta_max_mm: self.collar_stretch_delta_max_mm,
            min_edge_stretch: if edge_count > 0 { min_stretch } else { 1.0 },
            mean_edge_stretch: if edge_count > 0 {
                (sum_stretch / edge_count as f64) as f32
            } else {
                1.0
            },
            max_edge_stretch: if edge_count > 0 { max_stretch } else { 1.0 },
            inverted_triangles,
            degenerate_triangles,
            pelvis_displacement_mm,
            per_vertex_stretch,
        }
    }
}

/// Exact closest point & barycentric weights on triangle `(a, b, c)`.
#[inline]
fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a * u + b * v + c * w, [u, v, w])
}

/// Precomputed per-triangle bounding sphere on the posed crotch triangles for
/// exact triangle-inequality-pruned closest-point queries.
#[derive(Clone, Copy)]
struct PosedTriAccel {
    tri: [u32; 3],
    cen: Vec3,
    rad: f32,
}

#[inline]
fn skin_v3(skin: &[[f32; 3]], idx: u32) -> Vec3 {
    Vec3::from_array(skin[idx as usize])
}

/// Exact closest point on `crotch_tris` using triangle-inequality bounding-sphere
/// pruning (100% mathematically identical to brute-force over all `crotch_tris`).
fn closest_on_posed_crotch(
    p: Vec3,
    posed_skin: &[[f32; 3]],
    accel: &[PosedTriAccel],
    seed_tri_idx: usize,
) -> (Vec3, usize, f32) {
    let n = accel.len();
    if n == 0 {
        return (p, 0, 0.0);
    }
    let seed = seed_tri_idx.min(n - 1);
    let st = accel[seed].tri;
    let (mut best_pt, _) = closest_point_on_tri(
        p,
        skin_v3(posed_skin, st[0]),
        skin_v3(posed_skin, st[1]),
        skin_v3(posed_skin, st[2]),
    );
    let mut best_d2 = best_pt.distance_squared(p);
    // If `p` already lies directly on its real posed host triangle (<= 0.0003 mm),
    // no triangle in `crotch_tris` can have negative distance — exact O(1) exit.
    if best_d2 <= 1e-13 {
        return (best_pt, seed, best_d2.sqrt());
    }
    let mut best_d = best_d2.sqrt();
    let mut best_idx = seed;

    for (ti, ta) in accel.iter().enumerate() {
        let max_r = ta.rad + best_d;
        if p.distance_squared(ta.cen) >= max_r * max_r {
            continue;
        }
        let (cp, _) = closest_point_on_tri(
            p,
            skin_v3(posed_skin, ta.tri[0]),
            skin_v3(posed_skin, ta.tri[1]),
            skin_v3(posed_skin, ta.tri[2]),
        );
        let d2 = cp.distance_squared(p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_d = d2.sqrt();
            best_pt = cp;
            best_idx = ti;
            if best_d2 <= 1e-13 {
                return (best_pt, best_idx, best_d);
            }
        }
    }
    (best_pt, best_idx, best_d)
}

/// Horn SO(3) rotation from `(vertex_index, rest_xyz)` references against raw
/// `&[[f32; 3]]` posed skin without allocating an intermediate `Vec<Vec3>`.
fn horn_so3_cloud_raw(refs: &[(u32, [f64; 3])], skin: &[[f32; 3]]) -> [[f64; 3]; 3] {
    let n = refs.len();
    if n < 3 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / n as f64;
    let mut cr = [0.0f64; 3];
    let mut cp = [0.0f64; 3];
    for &(v, r) in refs {
        let p = skin[v as usize];
        cr[0] += r[0];
        cr[1] += r[1];
        cr[2] += r[2];
        cp[0] += f64::from(p[0]);
        cp[1] += f64::from(p[1]);
        cp[2] += f64::from(p[2]);
    }
    for k in 0..3 {
        cr[k] *= inv;
        cp[k] *= inv;
    }
    let mut b = [[0.0f64; 3]; 3];
    for &(v, r) in refs {
        let p = skin[v as usize];
        let dp = [
            f64::from(p[0]) - cp[0],
            f64::from(p[1]) - cp[1],
            f64::from(p[2]) - cp[2],
        ];
        let dr = [r[0] - cr[0], r[1] - cr[1], r[2] - cr[2]];
        for row in 0..3 {
            for col in 0..3 {
                b[row][col] += dp[row] * dr[col];
            }
        }
    }
    crate::skin_frame::horn_so3_from_cov(b)
}

/// Static precomputed rest binding for one pelvic surface vertex.
#[derive(Clone, Copy, Debug)]
struct VertexRestBinding {
    rest_p: Vec3,
    host_tri: [u32; 3],
    host_tri_idx: u32,
    host_bary: [f32; 3],
    host_femur_w: f32,
}

/// Precomputed static surface topology, CSR 1-ring adjacency, boundary ring,
/// rest triangle geometry, and static rest host-triangle barycentric bindings.
#[derive(Clone, Debug)]
struct CachedSurfaceBinding {
    surf_hash: u64,
    nv: usize,
    ni: usize,
    first_pos: Vec3,
    last_pos: Vec3,
    is_bnd: Vec<bool>,
    bnd_verts: Vec<u32>,
    /// Indices into `bnd_verts` for `(prev, next)` boundary neighbors (`u32::MAX` if absent).
    bnd_ring_nbrs: Vec<[u32; 2]>,
    /// Rest edge lengths to `(prev, next)` boundary neighbors.
    bnd_ring_rest_lens: Vec<[f32; 2]>,
    /// Flat CSR 1-ring neighbor offsets (`len == nv + 1`).
    adj_offsets: Vec<u32>,
    /// Flat CSR 1-ring neighbor indices.
    adj_neighbors: Vec<u32>,
    /// Precomputed `1.0 / deg[i]` per vertex for division-free CSR SOR.
    adj_inv_deg: Vec<f32>,
    /// Per-vertex static rest host binding.
    bindings: Vec<VertexRestBinding>,
    /// Flat CSR incident triangle indices per vertex (`len == nv + 1`).
    vert_tri_offsets: Vec<u32>,
    vert_tris: Vec<u32>,
    /// Precomputed rest unnormalized triangle normals `(r1 - r0) x (r2 - r0)` and their squared lengths.
    rest_tri_normals: Vec<Vec3>,
    rest_tri_normal_sq: Vec<f32>,
    /// Precomputed squared max allowed edge lengths `(rl * 2.18)^2` per triangle (`f32::INFINITY` if `rl <= 1e-6`).
    rest_tri_max_edge_sq: Vec<[f32; 3]>,
    /// Sampled `(vi, rest_xyz)` subset for fast patch Horn SO(3) checks.
    horn_sample_refs: Vec<(u32, [f64; 3])>,
    half_x: f32,
    half_z: f32,
}

/// Precomputed host triangle hole-exclusion cache keyed by host mesh signature
/// and elliptical mask radii.
#[derive(Clone, Debug)]
struct CachedHostMask {
    host_hash: u64,
    host_indices_len: usize,
    host_source_len: usize,
    rx_bits: u32,
    rz_bits: u32,
    kept_host_indices: Vec<u32>,
    masked_host_triangles: usize,
}

/// Thread-safe cloneable wrapper for an `Arc<RwLock<Option<T>>>` cache slot.
#[derive(Debug)]
struct CacheSlot<T>(Arc<RwLock<Option<T>>>);

impl<T> Default for CacheSlot<T> {
    fn default() -> Self {
        Self(Arc::new(RwLock::new(None)))
    }
}

impl<T> Clone for CacheSlot<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

fn hash_surface(positions: &[Vec3], indices: &[u32]) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u64(h, positions.len() as u64);
    h = fnv_u64(h, indices.len() as u64);
    let step_p = (positions.len() / 128).max(1);
    let mut i = 0;
    while i < positions.len() {
        let p = positions[i];
        h = fnv_u32(h, p.x.to_bits());
        h = fnv_u32(h, p.y.to_bits());
        h = fnv_u32(h, p.z.to_bits());
        i += step_p;
    }
    if let Some(&p) = positions.last() {
        h = fnv_u32(h, p.x.to_bits());
        h = fnv_u32(h, p.y.to_bits());
        h = fnv_u32(h, p.z.to_bits());
    }
    let step_i = (indices.len() / 128).max(1);
    let mut k = 0;
    while k < indices.len() {
        h = fnv_u32(h, indices[k]);
        k += step_i;
    }
    if let Some(&last) = indices.last() {
        h = fnv_u32(h, last);
    }
    h
}

fn hash_host_topology(indices: &[u32], source: &[u32]) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u64(h, indices.len() as u64);
    h = fnv_u64(h, source.len() as u64);
    // Strided sample + endpoints keeps host cache verification O(1) (~1 us)
    // while catching outfit or topology swaps reliably.
    let step_i = (indices.len() / 64).max(1);
    let mut k = 0;
    while k < indices.len() {
        h = fnv_u32(h, indices[k]);
        k += step_i;
    }
    if let Some(&last) = indices.last() {
        h = fnv_u32(h, last);
    }
    let step_s = (source.len() / 64).max(1);
    let mut s = 0;
    while s < source.len() {
        h = fnv_u32(h, source[s]);
        s += step_s;
    }
    if let Some(&last) = source.last() {
        h = fnv_u32(h, last);
    }
    h
}

/// Builds boundary mask, boundary ring neighbors, and flat CSR 1-ring adjacency
/// from triangle indices using sort+dedup with zero `HashMap` allocations.
fn build_topology_csr(
    nv: usize,
    indices: &[u32],
) -> (Vec<bool>, Vec<u32>, Vec<[u32; 2]>, Vec<u32>, Vec<u32>) {
    let nt = indices.len() / 3;
    let mut undirected_edges: Vec<(u32, u32)> = Vec::with_capacity(nt * 3);
    let mut directed_edges: Vec<(u32, u32)> = Vec::with_capacity(nt * 6);
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u == v {
                continue;
            }
            undirected_edges.push(if u < v { (u, v) } else { (v, u) });
            directed_edges.push((u, v));
            directed_edges.push((v, u));
        }
    }

    // 1. Boundary edges appear exactly once in sorted `undirected_edges`.
    undirected_edges.sort_unstable();
    let mut is_bnd = vec![false; nv];
    let mut bnd_edges: Vec<(u32, u32)> = Vec::new();
    let mut i = 0;
    while i < undirected_edges.len() {
        let e = undirected_edges[i];
        let mut j = i + 1;
        while j < undirected_edges.len() && undirected_edges[j] == e {
            j += 1;
        }
        if j - i == 1 {
            if (e.0 as usize) < nv {
                is_bnd[e.0 as usize] = true;
            }
            if (e.1 as usize) < nv {
                is_bnd[e.1 as usize] = true;
            }
            bnd_edges.push(e);
        }
        i = j;
    }

    let mut bnd_verts = Vec::new();
    let mut vert_to_bnd = vec![u32::MAX; nv];
    for (vi, &b) in is_bnd.iter().enumerate() {
        if b {
            vert_to_bnd[vi] = bnd_verts.len() as u32;
            bnd_verts.push(vi as u32);
        }
    }
    let mut bnd_ring_nbrs = vec![[u32::MAX; 2]; bnd_verts.len()];
    for &(u, v) in &bnd_edges {
        let bu = vert_to_bnd[u as usize];
        let bv = vert_to_bnd[v as usize];
        if bu != u32::MAX && bv != u32::MAX {
            let slot_u = &mut bnd_ring_nbrs[bu as usize];
            if slot_u[0] == u32::MAX {
                slot_u[0] = bv;
            } else if slot_u[1] == u32::MAX && slot_u[0] != bv {
                slot_u[1] = bv;
            }
            let slot_v = &mut bnd_ring_nbrs[bv as usize];
            if slot_v[0] == u32::MAX {
                slot_v[0] = bu;
            } else if slot_v[1] == u32::MAX && slot_v[0] != bu {
                slot_v[1] = bu;
            }
        }
    }

    // 2. Flat CSR 1-ring adjacency via sort+dedup on `directed_edges`.
    directed_edges.sort_unstable();
    directed_edges.dedup();
    let mut deg = vec![0u32; nv];
    for &(u, _) in &directed_edges {
        if (u as usize) < nv {
            deg[u as usize] += 1;
        }
    }
    let mut adj_offsets = Vec::with_capacity(nv + 1);
    adj_offsets.push(0u32);
    let mut running = 0u32;
    for &d in &deg {
        running += d;
        adj_offsets.push(running);
    }
    let mut adj_neighbors = vec![0u32; running as usize];
    let mut cursor = adj_offsets[..nv].to_vec();
    for &(u, v) in &directed_edges {
        let ui = u as usize;
        if ui < nv {
            let pos = cursor[ui] as usize;
            adj_neighbors[pos] = v;
            cursor[ui] += 1;
        }
    }

    (is_bnd, bnd_verts, bnd_ring_nbrs, adj_offsets, adj_neighbors)
}

/// Reusable animated pelvic-to-body composer using a sacrum-isolated Horn
/// `SO(3)` pelvic-girdle frame, precomputed static host bindings, flat CSR
/// adjacency, and fold-free bounded-stretch collar relaxation.
///
/// > **Production vs. Legacy Path:** For zero-seam production humans,
/// > watertight `genny-v5` is the primary path. `PelvicBodyComposer` serves as
/// > the legacy `MHR` compatibility adapter for `foreplay_people::Person`.
#[derive(Clone, Debug)]
pub struct PelvicBodyComposer {
    pub anchors: PelvicAnchorFrame,
    pub host_origin: Vec3,
    pub host_x: Vec3,
    pub host_out: Vec3,
    pub host_z: Vec3,
    pub pelvic_span_m: f32,
    pub host_saddle: HostSaddleSurface,
    crotch_tris: Vec<[u32; 3]>,
    crotch_tri_rest_cen: Vec<Vec3>,
    crotch_tri_rest_rad: Vec<f32>,
    sacrum_refs: Vec<(u32, [f64; 3])>,
    sacrum_rest_c: Vec3,
    rest_skin: Vec<Vec3>,
    rest_skin_local: Vec<[f32; 3]>,
    femur_w: Vec<f32>,
    binding_cache: CacheSlot<Arc<CachedSurfaceBinding>>,
    host_mask_cache: CacheSlot<Arc<CachedHostMask>>,
}

impl PelvicBodyComposer {
    /// Builds a composer anchored to `person`'s rest anatomy and crotch skin,
    /// precomputing sacrum `SO(3)` references, host crotch acceleration data,
    /// and pelvic-local coordinates once up front.
    pub fn from_person(person: &Person) -> Result<Self, String> {
        let anchors = PelvicAnchorFrame::from_asset(&person.anatomy)
            .map_err(|e| format!("pelvic anchors failed: {e}"))?;
        let rest_skin: Vec<Vec3> = person
            .body
            .rest_positions
            .iter()
            .map(|&p| Vec3::from_array(p))
            .collect();
        let h = rest_skin
            .iter()
            .map(|p| p.y)
            .fold(0.0f32, f32::max)
            .max(1.2);

        // Locate actual crotch midline nadir directly on the character's rest skin.
        // Search tightly near x = 0 first so low inner-thigh vertices (|x| ~ 0.015)
        // never pull the origin ~10 cm down between the legs.
        let mut nadir: Option<Vec3> = None;
        for &p in &rest_skin {
            if p.x.abs() < 0.006
                && p.y > 0.35 * h
                && p.y < 0.60 * h
                && nadir.is_none_or(|c| p.y < c.y)
            {
                nadir = Some(p);
            }
        }
        if nadir.is_none() {
            for &p in &rest_skin {
                if p.x.abs() < 0.015
                    && p.y > 0.35 * h
                    && p.y < 0.60 * h
                    && nadir.is_none_or(|c| p.y < c.y)
                {
                    nadir = Some(p);
                }
            }
        }
        let scale_h = h / 1.72;
        let host_origin = if let Some(raw_nadir) = nadir {
            Vec3::new(
                0.0,
                raw_nadir.y + 0.014 * scale_h,
                raw_nadir.z + 0.026 * scale_h,
            )
        } else {
            let pf = anchors.pelvic_floor_center();
            Vec3::new(0.0, pf.y, pf.z)
        };
        // Standing Genny (+Y up, +Z front, +X left):
        //   host_out points inferior-anterior (normal out of the pelvic floor),
        //   host_z runs posterior perineum -> anterior mons (orthogonal to host_out).
        let host_x = Vec3::X;
        let host_out = Vec3::new(0.0, -0.85, 0.52).normalize();
        let host_z = Vec3::new(0.0, 0.52, 0.85).normalize();
        // Compact span (scaled to stature) sits inside the inter-thigh pelvic
        // floor with zero degenerate corner triangles.
        let pelvic_span_m = 0.090 * scale_h;

        // Precompute pelvic-local coordinates of every rest host vertex once.
        let inv_pelvic_span = 1.0 / pelvic_span_m;
        let rest_skin_local: Vec<[f32; 3]> = rest_skin
            .iter()
            .map(|&p| {
                let rel = p - host_origin;
                [
                    rel.dot(host_x) * inv_pelvic_span,
                    rel.dot(host_out) * inv_pelvic_span,
                    rel.dot(host_z) * inv_pelvic_span,
                ]
            })
            .collect();

        // Identify all rigid pelvic-girdle bones (`sacrum`, `coccyx`, `ilium`,
        // `ischium`, `pubis`, `pelvis`) so Horn SO(3) tracks the full rigid
        // pelvic girdle across DeepSquat, Walk, Sprint, and Hip Abduction.
        let mut sacrum_ids = Vec::new();
        let mut femur_ids = Vec::new();
        let bone_count = person.anatomy.header().bone_count as usize;
        for idx in 0..bone_count {
            if let Some(name) = person.anatomy.bone_name(idx) {
                let low = name.to_ascii_lowercase();
                if low.contains("sacrum")
                    || low.contains("pelvis")
                    || low.contains("coccyx")
                    || low.contains("ilium")
                    || low.contains("ischium")
                    || low.contains("pubis")
                {
                    sacrum_ids.push(idx as u32);
                } else if low.contains("femur") || low.contains("thigh") {
                    femur_ids.push(idx as u32);
                }
            }
        }
        let femur_w: Vec<f32> = person
            .body
            .bones
            .iter()
            .zip(&person.body.weights)
            .map(|(bones, weights)| {
                let mut w = 0.0f32;
                for k in 0..4 {
                    if femur_ids.contains(&bones[k]) {
                        w += weights[k];
                    }
                }
                w
            })
            .collect();
        let pelvis_w: Vec<f32> = person
            .body
            .bones
            .iter()
            .zip(&person.body.weights)
            .map(|(bones, weights)| {
                let mut w_pelvis = 0.0f32;
                let mut w_total = 0.0f32;
                for k in 0..4 {
                    let wk = weights[k].max(0.0);
                    w_total += wk;
                    if sacrum_ids.contains(&bones[k]) {
                        w_pelvis += wk;
                    }
                }
                if w_total > 1e-6 {
                    w_pelvis / w_total
                } else {
                    0.0
                }
            })
            .collect();
        let mut sacrum_pure: Vec<bool> = pelvis_w
            .iter()
            .zip(&femur_w)
            .map(|(&wp, &wf)| wp >= 0.85 && wf <= 0.05)
            .collect();
        if sacrum_pure.iter().filter(|&&b| b).count() < 16 {
            sacrum_pure = pelvis_w
                .iter()
                .zip(&femur_w)
                .map(|(&wp, &wf)| wp >= 0.55 && wf <= 0.10)
                .collect();
        }
        if sacrum_pure.iter().filter(|&&b| b).count() < 16 {
            let mut ranked: Vec<(usize, f32)> = pelvis_w
                .iter()
                .zip(&femur_w)
                .enumerate()
                .filter(|&(_, (&wp, _))| wp > 0.25)
                .map(|(i, (&wp, &wf))| (i, wp - wf))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            sacrum_pure = vec![false; pelvis_w.len()];
            for (i, _) in ranked.into_iter().take(64) {
                sacrum_pure[i] = true;
            }
        }

        // Precompute sacrum Horn SO(3) reference cloud + centroid once.
        let mut sacrum_refs = Vec::new();
        let mut sacrum_rest_sum = Vec3::ZERO;
        for (vi, &is_s) in sacrum_pure.iter().enumerate() {
            if is_s {
                let p = rest_skin[vi];
                sacrum_rest_sum += p;
                sacrum_refs.push((vi as u32, [f64::from(p.x), f64::from(p.y), f64::from(p.z)]));
            }
        }
        let sacrum_rest_c = if sacrum_refs.len() >= 3 {
            sacrum_rest_sum / sacrum_refs.len() as f32
        } else {
            host_origin
        };

        // Collect generous un-cropped groin/pelvis host triangles + rest accel.
        let mut crotch_tris = Vec::new();
        let mut crotch_tri_rest_cen = Vec::new();
        let mut crotch_tri_rest_rad = Vec::new();
        let mut saddle_pts = Vec::new();
        for &tri in &person.body.triangles {
            let a = rest_skin[tri[0] as usize];
            let b = rest_skin[tri[1] as usize];
            let c = rest_skin[tri[2] as usize];
            let cen = (a + b + c) / 3.0;
            let rel = cen - host_origin;
            let lx = rel.dot(host_x) * inv_pelvic_span;
            let lz = rel.dot(host_z) * inv_pelvic_span;
            let ly = rel.dot(host_out) * inv_pelvic_span;
            if lx.abs() <= 1.25 && lz.abs() <= 1.45 && ly >= -0.85 && ly <= 0.85 {
                let max_fw = femur_w[tri[0] as usize]
                    .max(femur_w[tri[1] as usize])
                    .max(femur_w[tri[2] as usize]);
                let rad = a.distance(cen).max(b.distance(cen)).max(c.distance(cen));
                crotch_tris.push(tri);
                crotch_tri_rest_cen.push(cen);
                crotch_tri_rest_rad.push(rad);
                if max_fw <= 0.45 && lx.abs() <= 0.65 && lz.abs() <= 0.85 {
                    saddle_pts.push(OrientedPoint::new(Vec3::new(lx, ly, lz), Vec3::Y));
                }
            }
        }
        if saddle_pts.len() < 12 {
            for &tri in &crotch_tris {
                let a = rest_skin[tri[0] as usize];
                let b = rest_skin[tri[1] as usize];
                let c = rest_skin[tri[2] as usize];
                let rel = (a + b + c) / 3.0 - host_origin;
                let lx = rel.dot(host_x) * inv_pelvic_span;
                let lz = rel.dot(host_z) * inv_pelvic_span;
                let ly = rel.dot(host_out) * inv_pelvic_span;
                if lx.abs() <= 0.65 && lz.abs() <= 0.85 {
                    saddle_pts.push(OrientedPoint::new(Vec3::new(lx, ly, lz), Vec3::Y));
                }
            }
        }
        let host_saddle = HostSaddleSurface::fit_rim(&saddle_pts);

        Ok(Self {
            anchors,
            host_origin,
            host_x,
            host_out,
            host_z,
            pelvic_span_m,
            host_saddle,
            crotch_tris,
            crotch_tri_rest_cen,
            crotch_tri_rest_rad,
            sacrum_refs,
            sacrum_rest_c,
            rest_skin,
            rest_skin_local,
            femur_w,
            binding_cache: CacheSlot::default(),
            host_mask_cache: CacheSlot::default(),
        })
    }

    /// Exact closest point on rest `crotch_tris` using bounding-sphere pruning.
    fn closest_on_rest_crotch(&self, p: Vec3, seed_idx: usize) -> (Vec3, [u32; 3], usize, [f32; 3]) {
        let seed = seed_idx.min(self.crotch_tris.len() - 1);
        let seed_tri = self.crotch_tris[seed];
        let (mut best_pt, mut best_bary) = closest_point_on_tri(
            p,
            self.rest_skin[seed_tri[0] as usize],
            self.rest_skin[seed_tri[1] as usize],
            self.rest_skin[seed_tri[2] as usize],
        );
        let mut best_tri = seed_tri;
        let mut best_tri_idx = seed;
        let mut best_d2 = best_pt.distance_squared(p);
        let mut best_d = best_d2.sqrt();

        for (ti, &tri) in self.crotch_tris.iter().enumerate() {
            let max_r = self.crotch_tri_rest_rad[ti] + best_d;
            if p.distance_squared(self.crotch_tri_rest_cen[ti]) >= max_r * max_r {
                continue;
            }
            let a = self.rest_skin[tri[0] as usize];
            let b = self.rest_skin[tri[1] as usize];
            let c = self.rest_skin[tri[2] as usize];
            let (cp, bary) = closest_point_on_tri(p, a, b, c);
            let d2 = cp.distance_squared(p);
            if d2 < best_d2 {
                best_d2 = d2;
                best_d = d2.sqrt();
                best_pt = cp;
                best_tri = tri;
                best_tri_idx = ti;
                best_bary = bary;
            }
        }
        (best_pt, best_tri, best_tri_idx, best_bary)
    }

    /// Builds (or retrieves from cache) static rest host-triangle barycentric
    /// bindings, boundary ring, flat CSR neighbor graph, and rest triangle
    /// geometry for `surf`.
    fn get_or_build_surface_binding(&self, surf: &PelvicSurfaceOutput) -> Arc<CachedSurfaceBinding> {
        let surf_hash = hash_surface(&surf.positions, &surf.indices);
        let first_pos = surf.positions.first().copied().unwrap_or(Vec3::ZERO);
        let last_pos = surf.positions.last().copied().unwrap_or(Vec3::ZERO);
        if let Ok(guard) = self.binding_cache.0.read()
            && let Some(cached) = guard.as_ref()
            && cached.surf_hash == surf_hash
            && cached.nv == surf.positions.len()
            && cached.ni == surf.indices.len()
            && cached.first_pos == first_pos
            && cached.last_pos == last_pos
        {
            return Arc::clone(cached);
        }

        let nv = surf.positions.len();
        let (is_bnd, bnd_verts, bnd_ring_nbrs, adj_offsets, adj_neighbors) =
            build_topology_csr(nv, &surf.indices);

        let src_origin = self.anchors.pelvic_floor_center();
        let src_basis = self.anchors.pelvic_basis();
        let sx = src_basis.x_axis.truncate().normalize_or(Vec3::X);
        let so = -src_basis.y_axis.truncate().normalize_or(Vec3::Y);
        let sz = src_basis.z_axis.truncate().normalize_or(Vec3::Z);
        let inv_span = 1.0 / self.anchors.ischial_span_m().max(0.05);

        let mut min_lx = f32::MAX;
        let mut max_lx = f32::MIN;
        let mut min_lz = f32::MAX;
        let mut max_lz = f32::MIN;
        let mut local_coords = Vec::with_capacity(nv);
        for &wp in &surf.positions {
            let d = wp - src_origin;
            let lx = d.dot(sx) * inv_span;
            let ly = d.dot(so) * inv_span;
            let lz = d.dot(sz) * inv_span;
            min_lx = min_lx.min(lx);
            max_lx = max_lx.max(lx);
            min_lz = min_lz.min(lz);
            max_lz = max_lz.max(lz);
            local_coords.push((lx, ly, lz));
        }
        let half_x = max_lx.abs().max(min_lx.abs()).max(1e-3);
        let half_z = max_lz.abs().max(min_lz.abs()).max(1e-3);

        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        // Precompute rest closest host triangle for every pelvic vertex using
        // exact triangle-inequality sphere pruning over `crotch_tris` (same
        // exact rest seating geometry as baseline, cached once per surface).
        let mut bindings = Vec::with_capacity(nv);
        let mut prev_tri_idx = 0usize;
        for (i, &(lx, ly, lz)) in local_coords.iter().enumerate() {
            let saddle_y = self.host_saddle.eval_f32(lx, lz);
            let nominal_carrier = self.host_origin
                + self.host_x * (lx * self.pelvic_span_m)
                + self.host_out * (saddle_y * self.pelvic_span_m)
                + self.host_z * (lz * self.pelvic_span_m);

            let (skin_pt, best_tri, best_tri_idx, best_bary) =
                self.closest_on_rest_crotch(nominal_carrier, prev_tri_idx);
            prev_tri_idx = best_tri_idx;

            let host_femur_w = self.femur_w[best_tri[0] as usize] * best_bary[0]
                + self.femur_w[best_tri[1] as usize] * best_bary[1]
                + self.femur_w[best_tri[2] as usize] * best_bary[2];

            let r = (lx / half_x).abs().max((lz / half_z).abs());
            let seat_t = if is_bnd[i] {
                1.0
            } else {
                smoothstep(0.70, 0.99, r)
            };
            let carrier_p = nominal_carrier.lerp(skin_pt, seat_t);
            // Smooth +2.2 mm outward skin-thickness clearance across the interior
            // tapering to exact 0.0 mm on the welded rim so coarse host groin
            // triangles never poke jaggedly through the subdivided pelvic collar.
            let clearance_m = if is_bnd[i] {
                0.0
            } else {
                0.0022 * (1.0 - smoothstep(0.75, 0.99, r))
            };
            let relief = ly.clamp(-0.08, 0.08) * (1.0 - seat_t);
            let rest_p = carrier_p + self.host_out * (relief * self.pelvic_span_m + clearance_m);

            bindings.push(VertexRestBinding {
                rest_p,
                host_tri: best_tri,
                host_tri_idx: best_tri_idx as u32,
                host_bary: best_bary,
                host_femur_w,
            });
        }

        // Eliminate sub-0.45 mm pinched sliver edges in the outer rest collar
        // (`r > 0.65`, interior vertices only) caused by `lerp(skin_pt, seat_t)`
        // near coarse MHR groin creases. Leaves the rim (`0.0000 mm` on rest
        // host) and central sculpted relief (`r <= 0.65`) untouched!
        let mut collar_pos: Vec<Vec3> = bindings.iter().map(|b| b.rest_p).collect();
        let mut collar_tmp = collar_pos.clone();
        const MIN_COLLAR_EDGE_SQ: f32 = 0.00045 * 0.00045; // 0.45 mm
        for _ in 0..12 {
            let mut touched = false;
            collar_tmp.copy_from_slice(&collar_pos);
            for i in 0..nv {
                if is_bnd[i] {
                    continue;
                }
                let (lx, _, lz) = local_coords[i];
                let r = (lx / half_x).abs().max((lz / half_z).abs());
                if r < 0.62 {
                    continue;
                }
                let start = adj_offsets[i] as usize;
                let end = adj_offsets[i + 1] as usize;
                if start == end {
                    continue;
                }
                let p = collar_pos[i];
                let mut has_sliver = false;
                let mut sum = Vec3::ZERO;
                for &nb_v in &adj_neighbors[start..end] {
                    let q = collar_pos[nb_v as usize];
                    sum += q;
                    if p.distance_squared(q) < MIN_COLLAR_EDGE_SQ {
                        has_sliver = true;
                    }
                }
                if has_sliver {
                    let avg = sum * (1.0 / (end - start) as f32);
                    collar_tmp[i] = p.lerp(avg, 0.55);
                    touched = true;
                }
            }
            if !touched {
                break;
            }
            collar_pos.copy_from_slice(&collar_tmp);
        }
        for i in 0..nv {
            bindings[i].rest_p = collar_pos[i];
        }

        // Precompute rest lengths along the boundary rim loop.
        let mut bnd_ring_rest_lens = Vec::with_capacity(bnd_verts.len());
        for (bi, &vi) in bnd_verts.iter().enumerate() {
            let p = bindings[vi as usize].rest_p;
            let [n0, n1] = bnd_ring_nbrs[bi];
            let l0 = if n0 != u32::MAX {
                p.distance(bindings[bnd_verts[n0 as usize] as usize].rest_p)
            } else {
                0.0
            };
            let l1 = if n1 != u32::MAX {
                p.distance(bindings[bnd_verts[n1 as usize] as usize].rest_p)
            } else {
                0.0
            };
            bnd_ring_rest_lens.push([l0, l1]);
        }

        // Precompute rest triangle normals and squared max edge stretch bounds once.
        let nt = surf.indices.len() / 3;
        let mut rest_tri_normals = Vec::with_capacity(nt);
        let mut rest_tri_normal_sq = Vec::with_capacity(nt);
        let mut rest_tri_max_edge_sq = Vec::with_capacity(nt);
        const MAX_STRETCH_GUARD: f32 = 2.18;
        let max_s2 = MAX_STRETCH_GUARD * MAX_STRETCH_GUARD;
        for tri in surf.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (r0, r1, r2) = (bindings[i0].rest_p, bindings[i1].rest_p, bindings[i2].rest_p);
            let rn = (r1 - r0).cross(r2 - r0);
            rest_tri_normals.push(rn);
            rest_tri_normal_sq.push(rn.length_squared());
            let l01_sq = r0.distance_squared(r1);
            let l12_sq = r1.distance_squared(r2);
            let l20_sq = r2.distance_squared(r0);
            rest_tri_max_edge_sq.push([
                if l01_sq > 1e-12 { l01_sq * max_s2 } else { f32::INFINITY },
                if l12_sq > 1e-12 { l12_sq * max_s2 } else { f32::INFINITY },
                if l20_sq > 1e-12 { l20_sq * max_s2 } else { f32::INFINITY },
            ]);
        }

        let step_h = (nv / 128).max(1);
        let mut horn_sample_refs = Vec::with_capacity(nv / step_h + 1);
        let mut hi = 0;
        while hi < nv {
            let rp = bindings[hi].rest_p;
            horn_sample_refs.push((hi as u32, [f64::from(rp.x), f64::from(rp.y), f64::from(rp.z)]));
            hi += step_h;
        }

        // Precompute flat CSR incident triangles for every vertex (used by
        // monotonically-safe Phase D rim + interior re-seating).
        let mut vert_tri_deg = vec![0u32; nv];
        for tri in surf.indices.chunks_exact(3) {
            for &v in tri {
                vert_tri_deg[v as usize] += 1;
            }
        }
        let mut vert_tri_offsets = Vec::with_capacity(nv + 1);
        vert_tri_offsets.push(0u32);
        let mut vert_tri_total = 0u32;
        for &d in &vert_tri_deg {
            vert_tri_total += d;
            vert_tri_offsets.push(vert_tri_total);
        }
        let mut vert_tris = vec![0u32; vert_tri_total as usize];
        let mut vert_tri_cur = vert_tri_offsets[..nv].to_vec();
        for (ti, tri) in surf.indices.chunks_exact(3).enumerate() {
            for &v in tri {
                let vi = v as usize;
                let pos = vert_tri_cur[vi] as usize;
                vert_tris[pos] = ti as u32;
                vert_tri_cur[vi] += 1;
            }
        }

        let adj_inv_deg: Vec<f32> = (0..nv)
            .map(|i| {
                let d = adj_offsets[i + 1] - adj_offsets[i];
                if d > 0 { 1.0 / d as f32 } else { 0.0 }
            })
            .collect();

        let built = Arc::new(CachedSurfaceBinding {
            surf_hash,
            nv,
            ni: surf.indices.len(),
            first_pos,
            last_pos,
            is_bnd,
            bnd_verts,
            bnd_ring_nbrs,
            bnd_ring_rest_lens,
            adj_offsets,
            adj_neighbors,
            adj_inv_deg,
            bindings,
            vert_tri_offsets,
            vert_tris,
            rest_tri_normals,
            rest_tri_normal_sq,
            rest_tri_max_edge_sq,
            horn_sample_refs,
            half_x,
            half_z,
        });
        if let Ok(mut guard) = self.binding_cache.0.write() {
            *guard = Some(Arc::clone(&built));
        }
        built
    }

    /// Returns cached kept host triangle indices and masked triangle count for
    /// the inner elliptical host aperture mask.
    fn filter_host_indices(
        &self,
        host_indices: &[u32],
        host_source: &[u32],
        half_x: f32,
        half_z: f32,
        extra_cap: usize,
    ) -> (Vec<u32>, usize) {
        let rx_mask = (half_x * 0.55).max(1e-3);
        let rz_mask = (half_z * 0.55).max(1e-3);
        let rx_bits = rx_mask.to_bits();
        let rz_bits = rz_mask.to_bits();
        let host_hash = hash_host_topology(host_indices, host_source);

        if let Ok(guard) = self.host_mask_cache.0.read()
            && let Some(cached) = guard.as_ref()
            && cached.host_hash == host_hash
            && cached.host_indices_len == host_indices.len()
            && cached.host_source_len == host_source.len()
            && cached.rx_bits == rx_bits
            && cached.rz_bits == rz_bits
        {
            let mut out = Vec::with_capacity(cached.kept_host_indices.len() + extra_cap);
            out.extend_from_slice(&cached.kept_host_indices);
            return (out, cached.masked_host_triangles);
        }

        let inv_rx2 = 1.0 / (rx_mask * rx_mask);
        let inv_rz2 = 1.0 / (rz_mask * rz_mask);
        let mut kept = Vec::with_capacity(host_indices.len());
        let mut masked_host_triangles = 0usize;
        for tri in host_indices.chunks_exact(3) {
            let mut inside = false;
            if let Some(&s0) = host_source.get(tri[0] as usize)
                && let Some(&s1) = host_source.get(tri[1] as usize)
                && let Some(&s2) = host_source.get(tri[2] as usize)
            {
                let l0 = self.rest_skin_local[s0 as usize];
                let l1 = self.rest_skin_local[s1 as usize];
                let l2 = self.rest_skin_local[s2 as usize];
                let lx = (l0[0] + l1[0] + l2[0]) * (1.0 / 3.0);
                let ly = (l0[1] + l1[1] + l2[1]) * (1.0 / 3.0);
                let lz = (l0[2] + l1[2] + l2[2]) * (1.0 / 3.0);
                let ellip = lx * lx * inv_rx2 + lz * lz * inv_rz2;
                if ellip < 1.0 && ly > -0.30 {
                    inside = true;
                }
            }
            if inside {
                masked_host_triangles += 1;
            } else {
                kept.extend_from_slice(tri);
            }
        }

        if let Ok(mut guard) = self.host_mask_cache.0.write() {
            *guard = Some(Arc::new(CachedHostMask {
                host_hash,
                host_indices_len: host_indices.len(),
                host_source_len: host_source.len(),
                rx_bits,
                rz_bits,
                kept_host_indices: kept.clone(),
                masked_host_triangles,
            }));
        }

        let mut out = Vec::with_capacity(kept.len() + extra_cap);
        out.extend_from_slice(&kept);
        (out, masked_host_triangles)
    }

    /// Composes `person.mesh(posed_skin)` with an opt-in
    /// [`PelvicSurfaceProvider`] (returns untouched host mesh when provider is
    /// [`crate::EmptySurfaceProvider`]).
    #[must_use]
    pub fn compose_with_provider(
        &self,
        person: &Person,
        posed_skin: &[[f32; 3]],
        provider: &dyn PelvicSurfaceProvider,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> ComposedBodyMesh {
        let surf = provider.build(&self.anchors, params, drive);
        self.compose_with_surface(person, posed_skin, &surf)
    }

    /// Composes `person.mesh(posed_skin)` with a pre-built
    /// [`PelvicSurfaceOutput`] (e.g. from
    /// [`crate::SubdCageSurfaceProvider::build_with_anatomy_bus`] with live
    /// `/rig/biped/anatomy` bus modulation).
    #[must_use]
    pub fn compose_with_surface(
        &self,
        person: &Person,
        posed_skin: &[[f32; 3]],
        surf: &PelvicSurfaceOutput,
    ) -> ComposedBodyMesh {
        let host = person.mesh(posed_skin);
        let host_vertex_count = host.positions.len();
        if surf.is_empty() || !surf.is_valid() || self.crotch_tris.is_empty() {
            return ComposedBodyMesh {
                positions: host.positions,
                normals: host.normals,
                uvs: host.uvs,
                colors: host.colors,
                indices: host.indices,
                host_vertex_count,
                pelvis_vertex_count: 0,
                masked_host_triangles: 0,
                rim_seam_max_mm: 0.0,
                collar_stretch_delta_max_mm: 0.0,
            };
        }

        // 1. Compute ONE rigid sacrum-isolated Horn SO(3) transform across the
        //    precomputed sacrum-pure host vertices directly from `posed_skin`
        //    (zero full-body `Vec<Vec3>` allocation).
        let (rest_c, posed_c, r_mat) = if self.sacrum_refs.len() >= 3 {
            let mut posed_sum = Vec3::ZERO;
            for &(vi, _) in &self.sacrum_refs {
                posed_sum += skin_v3(posed_skin, vi);
            }
            let pc = posed_sum / self.sacrum_refs.len() as f32;
            let r = horn_so3_cloud_raw(&self.sacrum_refs, posed_skin);
            (self.sacrum_rest_c, pc, r)
        } else {
            (
                self.host_origin,
                self.host_origin,
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
        };
        let r32 = [
            [r_mat[0][0] as f32, r_mat[0][1] as f32, r_mat[0][2] as f32],
            [r_mat[1][0] as f32, r_mat[1][1] as f32, r_mat[1][2] as f32],
            [r_mat[2][0] as f32, r_mat[2][1] as f32, r_mat[2][2] as f32],
        ];
        let rot_vec = |v: Vec3| -> Vec3 {
            Vec3::new(
                r32[0][0] * v.x + r32[0][1] * v.y + r32[0][2] * v.z,
                r32[1][0] * v.x + r32[1][1] * v.y + r32[1][2] * v.z,
                r32[2][0] * v.x + r32[2][1] * v.y + r32[2][2] * v.z,
            )
        };
        let xform_pt = |p: Vec3| -> Vec3 { posed_c + rot_vec(p - rest_c) };

        let x_p = rot_vec(self.host_x);
        let out_p = rot_vec(self.host_out);
        let z_p = rot_vec(self.host_z);

        // 2. Fetch precomputed rest bindings, boundary ring, and CSR adjacency.
        let cache = self.get_or_build_surface_binding(surf);
        let nv = cache.bindings.len();
        let nb = cache.bnd_verts.len();

        let mut rigid_pts = Vec::with_capacity(nv);
        for b in &cache.bindings {
            rigid_pts.push(xform_pt(b.rest_p));
        }

        // 3. Evaluate raw Lagrangian rim positions on `posed_skin` and estimate
        //    low-femur pelvic-floor rigid translation offset.
        let mut floor_shift_sum = Vec3::ZERO;
        let mut floor_shift_w = 0.0f32;
        let mut raw_groin_delta_max_mm = 0.0f32;
        let mut raw_bnd_pts = Vec::with_capacity(nb);
        for &vi in &cache.bnd_verts {
            let b = &cache.bindings[vi as usize];
            let posed_skin_pt = skin_v3(posed_skin, b.host_tri[0]) * b.host_bary[0]
                + skin_v3(posed_skin, b.host_tri[1]) * b.host_bary[1]
                + skin_v3(posed_skin, b.host_tri[2]) * b.host_bary[2];
            raw_bnd_pts.push(posed_skin_pt);
            let raw_d = posed_skin_pt - rigid_pts[vi as usize];
            raw_groin_delta_max_mm = raw_groin_delta_max_mm.max(raw_d.length() * 1000.0);
            let w = (1.0 - b.host_femur_w).clamp(0.0, 1.0).powi(2);
            if w > 0.05 {
                floor_shift_sum += raw_d * w;
                floor_shift_w += w;
            }
        }
        let floor_shift = if floor_shift_w > 1e-4 {
            let s = floor_shift_sum / floor_shift_w;
            let len = s.length();
            let cap = 0.30 * self.pelvic_span_m;
            if len > cap { s * (cap / len) } else { s }
        } else {
            Vec3::ZERO
        };

        for p in &mut rigid_pts {
            *p += floor_shift;
        }

        // Lazy posed crotch triangle accelerator: built only when needed for
        // Eulerian rim gliding or honest off-seed rim distance measurement.
        let build_posed_accel = || -> Vec<PosedTriAccel> {
            let mut acc = Vec::with_capacity(self.crotch_tris.len());
            for &tri in &self.crotch_tris {
                let a = skin_v3(posed_skin, tri[0]);
                let b = skin_v3(posed_skin, tri[1]);
                let c = skin_v3(posed_skin, tri[2]);
                let cen = (a + b + c) * (1.0 / 3.0);
                let rad = a
                    .distance_squared(cen)
                    .max(b.distance_squared(cen))
                    .max(c.distance_squared(cen))
                    .sqrt();
                acc.push(PosedTriAccel { tri, cen, rad });
            }
            acc
        };
        let mut posed_accel_opt: Option<Vec<PosedTriAccel>> = None;

        // 4. Compute smooth, shear-bounded rim displacement anchored onto the
        //    actual posed host groin surface.
        //    - Mild poses (`<= 4.0 mm`, Idle/Walk): exact Lagrangian host skin
        //      attachment (0.0000 mm honest gap, zero extra queries).
        //    - Moderate poses (`4.0..20.0 mm`, Sprint/Run): exact Lagrangian
        //      attachment first, with local on-surface rim gliding only if any
        //      crease triangle folds or stretches > 2.18x.
        //    - Extreme thigh poses (`> 20.0 mm`, DeepSquat/WideAbduction/HighLegLift):
        //      smooth Eulerian-Lagrangian blend + 1D rim delta smoothing +
        //      Lipschitz edge clamping + unbiased projection onto `crotch_tris`.
        let mut bnd_delta = vec![Vec3::ZERO; nb];
        let mut bnd_proj_tri = vec![0usize; nb];

        if raw_groin_delta_max_mm <= 4.0 {
            for (bi, &vi) in cache.bnd_verts.iter().enumerate() {
                bnd_delta[bi] = raw_bnd_pts[bi] - rigid_pts[vi as usize];
                bnd_proj_tri[bi] = cache.bindings[vi as usize].host_tri_idx as usize;
            }
        } else {
            let posed_accel = posed_accel_opt.get_or_insert_with(build_posed_accel);
            let shear_thresh = 0.08 * self.pelvic_span_m;
            for (bi, &vi) in cache.bnd_verts.iter().enumerate() {
                let b = &cache.bindings[vi as usize];
                let base_p = rigid_pts[vi as usize];
                let p_lagr = raw_bnd_pts[bi];
                let lagr_len = (p_lagr - base_p).length();
                let t_len = ((lagr_len - 0.5 * shear_thresh) / (1.5 * shear_thresh)).clamp(0.0, 1.0);
                let (p_seed, seed_tri) = if t_len <= 0.0 {
                    (p_lagr, b.host_tri_idx as usize)
                } else {
                    let (p_eul, eul_tri, _) = closest_on_posed_crotch(
                        base_p,
                        posed_skin,
                        posed_accel,
                        b.host_tri_idx as usize,
                    );
                    let eul_w = t_len * t_len * (3.0 - 2.0 * t_len);
                    (p_lagr.lerp(p_eul, eul_w), eul_tri)
                };
                let mut d = p_seed - base_p;
                let tx = d.dot(x_p);
                let ty = d.dot(out_p);
                let tz = d.dot(z_p);
                let max_tan = 0.22 * self.pelvic_span_m;
                let tan_len = tx.hypot(tz);
                if tan_len > 1e-6 {
                    let s = max_tan / (tan_len + max_tan);
                    d = x_p * (tx * s) + out_p * ty + z_p * (tz * s);
                }
                bnd_delta[bi] = d;
                bnd_proj_tri[bi] = seed_tri;
            }

            let mut bnd_next = vec![Vec3::ZERO; nb];
            for _ in 0..5 {
                for _ in 0..2 {
                    for bi in 0..nb {
                        let [n0, n1] = cache.bnd_ring_nbrs[bi];
                        if n0 != u32::MAX && n1 != u32::MAX {
                            bnd_next[bi] = bnd_delta[bi] * 0.50
                                + (bnd_delta[n0 as usize] + bnd_delta[n1 as usize]) * 0.25;
                        } else {
                            bnd_next[bi] = bnd_delta[bi];
                        }
                    }
                    bnd_delta.copy_from_slice(&bnd_next);
                }
                for _ in 0..2 {
                    for bi in 0..nb {
                        let vi = cache.bnd_verts[bi] as usize;
                        let p_i = rigid_pts[vi] + bnd_delta[bi];
                        let [n0, n1] = cache.bnd_ring_nbrs[bi];
                        let [rl0, rl1] = cache.bnd_ring_rest_lens[bi];
                        let mut corr = Vec3::ZERO;
                        let mut cnt = 0.0f32;
                        for (nb_idx, rl) in [(n0, rl0), (n1, rl1)] {
                            if nb_idx == u32::MAX || rl <= 1e-6 {
                                continue;
                            }
                            let vj = cache.bnd_verts[nb_idx as usize] as usize;
                            let p_j = rigid_pts[vj] + bnd_delta[nb_idx as usize];
                            let diff = p_i - p_j;
                            let dist = diff.length();
                            let min_l = rl * 0.65;
                            let max_l = rl * 1.50;
                            if dist > max_l && dist > 1e-8 {
                                corr += (p_j + diff * (max_l / dist)) - p_i;
                                cnt += 1.0;
                            } else if dist < min_l && dist > 1e-8 {
                                corr += (p_j + diff * (min_l / dist)) - p_i;
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 {
                            bnd_delta[bi] += corr * (0.45 / cnt);
                        }
                    }
                }
                for bi in 0..nb {
                    let vi = cache.bnd_verts[bi] as usize;
                    let p_cand = rigid_pts[vi] + bnd_delta[bi];
                    let (p_host, tri_idx, _) = closest_on_posed_crotch(
                        p_cand,
                        posed_skin,
                        posed_accel,
                        bnd_proj_tri[bi],
                    );
                    bnd_proj_tri[bi] = tri_idx;
                    bnd_delta[bi] = p_host - rigid_pts[vi];
                }
            }
        }

        // 5. Solve discrete harmonic membrane relaxation (`Δδ = 0`) over
        //    interior vertices using CSR SOR (`omega = 1.65`) with early exit.
        let mean_rim_delta = if nb > 0 {
            bnd_delta.iter().copied().sum::<Vec3>() / nb as f32
        } else {
            Vec3::ZERO
        };
        let mut delta = vec![mean_rim_delta; nv];
        let mut collar_stretch_delta_max_mm = 0.0f32;
        for (bi, &vi) in cache.bnd_verts.iter().enumerate() {
            let d = bnd_delta[bi];
            delta[vi as usize] = d;
            collar_stretch_delta_max_mm =
                collar_stretch_delta_max_mm.max((d + floor_shift).length() * 1000.0);
        }

        let adj_off = &cache.adj_offsets;
        let adj_nbr = &cache.adj_neighbors;
        let adj_inv_deg = &cache.adj_inv_deg;
        let is_bnd = &cache.is_bnd;
        const SOR_OMEGA: f32 = 1.65;
        let max_sor = if raw_groin_delta_max_mm <= 4.0 { 12 } else { 32 };
        for iter in 0..max_sor {
            let mut max_step2 = 0.0f32;
            let track = (iter & 3) == 3;
            for i in 0..nv {
                if is_bnd[i] {
                    continue;
                }
                let start = adj_off[i] as usize;
                let end = adj_off[i + 1] as usize;
                let inv_d = adj_inv_deg[i];
                if inv_d == 0.0 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                for &nb_v in &adj_nbr[start..end] {
                    sum += delta[nb_v as usize];
                }
                let avg = sum * inv_d;
                let cur = delta[i];
                let step = (avg - cur) * SOR_OMEGA;
                delta[i] = cur + step;
                if track {
                    max_step2 = max_step2.max(step.length_squared());
                }
            }
            if track && max_step2 < 1e-9 {
                break;
            }
        }

        // Reuse `delta` buffer in-place for `pelvis_posed` (saves a 50 KB heap alloc).
        for i in 0..nv {
            delta[i] += rigid_pts[i];
        }
        let mut pelvis_posed = delta;
        if raw_groin_delta_max_mm <= 4.0 {
            for (bi, &vi) in cache.bnd_verts.iter().enumerate() {
                pelvis_posed[vi as usize] = raw_bnd_pts[bi];
            }
        }

        // 6. Fast sqrt-free fold-free & bounded-stretch untangling guard, fused
        //    with welded normal accumulation on the clean fast path so Idle/Walk
        //    traverse `surf.indices` only ONCE!
        const MIN_COS_SQ: f32 = 0.08 * 0.08;
        let evaluate_bad_tris = |posed: &[Vec3], use_patch_horn: bool, bad_vert: &mut [bool]| -> usize {
            bad_vert.fill(false);
            let check_r = if !use_patch_horn {
                r_mat
            } else {
                crate::skin_frame::horn_so3_cloud(&cache.horn_sample_refs, posed)
            };
            let m = [
                [check_r[0][0] as f32, check_r[0][1] as f32, check_r[0][2] as f32],
                [check_r[1][0] as f32, check_r[1][1] as f32, check_r[1][2] as f32],
                [check_r[2][0] as f32, check_r[2][1] as f32, check_r[2][2] as f32],
            ];
            let rot_check = |v: Vec3| -> Vec3 {
                Vec3::new(
                    m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
                    m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                    m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
                )
            };

            let mut bad_tris = 0usize;
            for (ti, tri) in surf.indices.chunks_exact(3).enumerate() {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let (p0, p1, p2) = (posed[i0], posed[i1], posed[i2]);
                let rn = cache.rest_tri_normals[ti];
                let pn = (p1 - p0).cross(p2 - p0);
                let pn_sq = pn.length_squared();
                let dot = rot_check(rn).dot(pn);
                let flipped = pn_sq < 1e-18
                    || dot <= 0.0
                    || (dot * dot <= MIN_COS_SQ * cache.rest_tri_normal_sq[ti] * pn_sq);

                let max_sq = cache.rest_tri_max_edge_sq[ti];
                let over_stretched = p0.distance_squared(p1) > max_sq[0]
                    || p1.distance_squared(p2) > max_sq[1]
                    || p2.distance_squared(p0) > max_sq[2];

                if flipped || over_stretched {
                    bad_tris += 1;
                    bad_vert[i0] = true;
                    bad_vert[i1] = true;
                    bad_vert[i2] = true;
                }
            }
            bad_tris
        };

        // Fused read-only validity check + normal accumulation (single pass on clean poses!).
        let m0 = if raw_groin_delta_max_mm > 4.0 {
            let r0 = crate::skin_frame::horn_so3_cloud(&cache.horn_sample_refs, &pelvis_posed);
            [
                [r0[0][0] as f32, r0[0][1] as f32, r0[0][2] as f32],
                [r0[1][0] as f32, r0[1][1] as f32, r0[1][2] as f32],
                [r0[2][0] as f32, r0[2][1] as f32, r0[2][2] as f32],
            ]
        } else {
            r32
        };
        let mut p_nrm = vec![Vec3::ZERO; nv];
        let mut has_bad = false;
        for (ti, tri) in surf.indices.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (p0, p1, p2) = (pelvis_posed[i0], pelvis_posed[i1], pelvis_posed[i2]);
            let pn = (p1 - p0).cross(p2 - p0);
            p_nrm[i0] += pn;
            p_nrm[i1] += pn;
            p_nrm[i2] += pn;
            if !has_bad {
                let rn = cache.rest_tri_normals[ti];
                let rn_rot = Vec3::new(
                    m0[0][0] * rn.x + m0[0][1] * rn.y + m0[0][2] * rn.z,
                    m0[1][0] * rn.x + m0[1][1] * rn.y + m0[1][2] * rn.z,
                    m0[2][0] * rn.x + m0[2][1] * rn.y + m0[2][2] * rn.z,
                );
                let pn_sq = pn.length_squared();
                let dot = rn_rot.dot(pn);
                let max_sq = cache.rest_tri_max_edge_sq[ti];
                if pn_sq < 1e-18
                    || dot <= 0.0
                    || (dot * dot <= MIN_COS_SQ * cache.rest_tri_normal_sq[ti] * pn_sq)
                    || p0.distance_squared(p1) > max_sq[0]
                    || p1.distance_squared(p2) > max_sq[1]
                    || p2.distance_squared(p0) > max_sq[2]
                {
                    has_bad = true;
                }
            }
        }

        if has_bad {
            let mut bad_vert = vec![false; nv];
            let mut posed_tmp = vec![Vec3::ZERO; nv];
            let mut bad_tris = evaluate_bad_tris(&pelvis_posed, true, &mut bad_vert);

            // Phase A: Interior-only CSR Laplacian delta smoothing (preserves
            // rest curvature and relief while NEVER lifting the rim!).
            for _ in 0..24 {
                if bad_tris == 0 {
                    break;
                }
                let mut moved_interior = false;
                posed_tmp.copy_from_slice(&pelvis_posed);
                for i in 0..nv {
                    if is_bnd[i] {
                        continue;
                    }
                    let start = adj_off[i] as usize;
                    let end = adj_off[i + 1] as usize;
                    if start == end {
                        continue;
                    }
                    let mut active = bad_vert[i];
                    if !active {
                        for &nb_v in &adj_nbr[start..end] {
                            if bad_vert[nb_v as usize] {
                                active = true;
                                break;
                            }
                        }
                    }
                    if !active {
                        continue;
                    }
                    let deg_inv = 1.0 / (end - start) as f32;
                    let mut sum_d = Vec3::ZERO;
                    for &nb_v in &adj_nbr[start..end] {
                        let ni = nb_v as usize;
                        sum_d += pelvis_posed[ni] - rigid_pts[ni];
                    }
                    let avg_d = sum_d * deg_inv;
                    let cur_d = pelvis_posed[i] - rigid_pts[i];
                    let w = if bad_vert[i] { 0.75 } else { 0.40 };
                    posed_tmp[i] = rigid_pts[i] + cur_d.lerp(avg_d, w);
                    moved_interior = true;
                }
                if !moved_interior {
                    break;
                }
                pelvis_posed.copy_from_slice(&posed_tmp);
                bad_tris = evaluate_bad_tris(&pelvis_posed, true, &mut bad_vert);
            }

            // Phase B1: On-surface rim DELTA sliding + gentle inward tangential
            // gliding off sharp thigh-groin creases onto the smooth posed pelvic
            // floor, keeping every rim vertex strictly flush (`0.0000 mm`) on
            // `crotch_tris`!
            if bad_tris > 0 {
                let posed_accel = posed_accel_opt.get_or_insert_with(build_posed_accel);
                let mut vert_to_bnd = vec![u32::MAX; nv];
                for (bi, &vi) in cache.bnd_verts.iter().enumerate() {
                    vert_to_bnd[vi as usize] = bi as u32;
                }
                let mut pull_w = vec![0.0f32; nv];
                let mut pull_tmp = vec![0.0f32; nv];

                for _ in 0..20 {
                    if bad_tris == 0 {
                        break;
                    }
                    for i in 0..nv {
                        pull_w[i] = if bad_vert[i] { 1.0 } else { 0.0 };
                    }
                    for _ in 0..6 {
                        for i in 0..nv {
                            let start = adj_off[i] as usize;
                            let end = adj_off[i + 1] as usize;
                            if start == end {
                                pull_tmp[i] = pull_w[i];
                                continue;
                            }
                            let mut sum = pull_w[i];
                            for &nb_v in &adj_nbr[start..end] {
                                sum += pull_w[nb_v as usize];
                            }
                            pull_tmp[i] = pull_w[i].max(sum / (end - start + 1) as f32);
                        }
                        pull_w.copy_from_slice(&pull_tmp);
                    }

                    posed_tmp.copy_from_slice(&pelvis_posed);
                    for (bi, &vi_u32) in cache.bnd_verts.iter().enumerate() {
                        let i = vi_u32 as usize;
                        let w = pull_w[i];
                        if w < 1e-3 {
                            continue;
                        }
                        let [n0, n1] = cache.bnd_ring_nbrs[bi];
                        let cur_d = pelvis_posed[i] - rigid_pts[i];
                        let avg_d = if n0 != u32::MAX && n1 != u32::MAX {
                            let v0 = cache.bnd_verts[n0 as usize] as usize;
                            let v1 = cache.bnd_verts[n1 as usize] as usize;
                            ((pelvis_posed[v0] - rigid_pts[v0])
                                + (pelvis_posed[v1] - rigid_pts[v1]))
                                * 0.5
                        } else {
                            mean_rim_delta
                        };
                        let cand_d = cur_d.lerp(avg_d, 0.55 * w).lerp(mean_rim_delta, 0.10 * w);
                        let cand_p = rigid_pts[i] + cand_d;
                        let (p_host, tri_idx, _) = closest_on_posed_crotch(
                            cand_p,
                            posed_skin,
                            posed_accel,
                            bnd_proj_tri[bi],
                        );
                        bnd_proj_tri[bi] = tri_idx;
                        posed_tmp[i] = p_host;
                    }
                    // Full CSR SOR interior re-solve so strain distributes across the whole patch.
                    let mut sor_d: Vec<Vec3> = (0..nv)
                        .map(|i| posed_tmp[i] - rigid_pts[i])
                        .collect();
                    for _ in 0..16 {
                        for i in 0..nv {
                            if is_bnd[i] {
                                continue;
                            }
                            let start = adj_off[i] as usize;
                            let end = adj_off[i + 1] as usize;
                            let inv_d = adj_inv_deg[i];
                            if inv_d == 0.0 {
                                continue;
                            }
                            let mut sum = Vec3::ZERO;
                            for &nb_v in &adj_nbr[start..end] {
                                sum += sor_d[nb_v as usize];
                            }
                            let avg = sum * inv_d;
                            let cur = sor_d[i];
                            sor_d[i] = cur + (avg - cur) * SOR_OMEGA;
                        }
                    }
                    for i in 0..nv {
                        if !is_bnd[i] {
                            posed_tmp[i] = rigid_pts[i] + sor_d[i];
                        }
                    }
                    pelvis_posed.copy_from_slice(&posed_tmp);
                    bad_tris = evaluate_bad_tris(&pelvis_posed, true, &mut bad_vert);
                }

                // Phase B2: Smooth multi-ring diffused rim + interior pullback ONLY
                // for residual creases that cannot be resolved on-surface.
                for pass in 0..24 {
                    if bad_tris == 0 {
                        break;
                    }
                    for i in 0..nv {
                        pull_w[i] = if bad_vert[i] { 1.0 } else { 0.0 };
                    }
                    for _ in 0..5 {
                        for i in 0..nv {
                            let start = adj_off[i] as usize;
                            let end = adj_off[i + 1] as usize;
                            if start == end {
                                pull_tmp[i] = pull_w[i];
                                continue;
                            }
                            let mut sum = pull_w[i];
                            for &nb_v in &adj_nbr[start..end] {
                                sum += pull_w[nb_v as usize];
                            }
                            pull_tmp[i] = pull_w[i].max(sum / (end - start + 1) as f32);
                        }
                        pull_w.copy_from_slice(&pull_tmp);
                    }

                    let step_pull = (0.15 + 0.04 * pass as f32).min(0.65);
                    posed_tmp.copy_from_slice(&pelvis_posed);
                    for i in 0..nv {
                        let w = pull_w[i];
                        if w < 1e-3 {
                            continue;
                        }
                        let cur_d = pelvis_posed[i] - rigid_pts[i];
                        if !is_bnd[i] {
                            let start = adj_off[i] as usize;
                            let end = adj_off[i + 1] as usize;
                            let mut sum_d = Vec3::ZERO;
                            for &nb_v in &adj_nbr[start..end] {
                                sum_d += pelvis_posed[nb_v as usize] - rigid_pts[nb_v as usize];
                            }
                            let avg_d = sum_d / (end - start).max(1) as f32;
                            let next_d = cur_d
                                .lerp(avg_d, 0.55 * w)
                                .lerp(mean_rim_delta, step_pull * w);
                            posed_tmp[i] = rigid_pts[i] + next_d;
                        } else {
                            let bi = vert_to_bnd[i] as usize;
                            let [n0, n1] = cache.bnd_ring_nbrs[bi];
                            let avg_d = if n0 != u32::MAX && n1 != u32::MAX {
                                let v0 = cache.bnd_verts[n0 as usize] as usize;
                                let v1 = cache.bnd_verts[n1 as usize] as usize;
                                ((pelvis_posed[v0] - rigid_pts[v0])
                                    + (pelvis_posed[v1] - rigid_pts[v1]))
                                    * 0.5
                            } else {
                                mean_rim_delta
                            };
                            let next_d = cur_d
                                .lerp(avg_d, 0.60 * w)
                                .lerp(mean_rim_delta, step_pull * w);
                            posed_tmp[i] = rigid_pts[i] + next_d;
                        }
                    }
                    pelvis_posed.copy_from_slice(&posed_tmp);
                    bad_tris = evaluate_bad_tris(&pelvis_posed, true, &mut bad_vert);
                }
            }

            // Phase C: Exact mathematical zero-inversion & bounded-stretch guarantee.
            if bad_tris > 0 {
                let saved_d: Vec<Vec3> = (0..nv)
                    .map(|i| (pelvis_posed[i] - rigid_pts[i]) - mean_rim_delta)
                    .collect();
                let mut lo = 0.0f32;
                let mut hi = 1.0f32;
                for _ in 0..10 {
                    let mid = 0.5 * (lo + hi);
                    for i in 0..nv {
                        posed_tmp[i] = rigid_pts[i] + mean_rim_delta + saved_d[i] * mid;
                    }
                    if evaluate_bad_tris(&posed_tmp, true, &mut bad_vert) == 0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                for i in 0..nv {
                    pelvis_posed[i] = rigid_pts[i] + mean_rim_delta + saved_d[i] * lo;
                }
            }

            // Phase D: Monotonically-safe incident-triangle-gated rim re-seating
            // onto the actual posed host groin (`crotch_tris`)! Every single rim
            // AND interior vertex update is gated by `check_vert_incident_ok`,
            // making it mathematically impossible to introduce any inversion,
            // degeneracy, or `> 2.18x` stretch while pulling rim vertices as
            // flush as geometrically possible onto `posed_skin`.
            let posed_accel = posed_accel_opt.get_or_insert_with(build_posed_accel);
            let final_r =
                crate::skin_frame::horn_so3_cloud(&cache.horn_sample_refs, &pelvis_posed);
            let rot_final = |v: Vec3| -> Vec3 {
                let (dx, dy, dz) = (f64::from(v.x), f64::from(v.y), f64::from(v.z));
                Vec3::new(
                    (final_r[0][0] * dx + final_r[0][1] * dy + final_r[0][2] * dz) as f32,
                    (final_r[1][0] * dx + final_r[1][1] * dy + final_r[1][2] * dz) as f32,
                    (final_r[2][0] * dx + final_r[2][1] * dy + final_r[2][2] * dz) as f32,
                )
            };
            let check_vert_incident_ok = |vi: usize, cand: Vec3, posed: &[Vec3]| -> bool {
                let ts = cache.vert_tri_offsets[vi] as usize;
                let te = cache.vert_tri_offsets[vi + 1] as usize;
                for &ti_u32 in &cache.vert_tris[ts..te] {
                    let ti = ti_u32 as usize;
                    let base = ti * 3;
                    let (i0, i1, i2) = (
                        surf.indices[base] as usize,
                        surf.indices[base + 1] as usize,
                        surf.indices[base + 2] as usize,
                    );
                    let p0 = if i0 == vi { cand } else { posed[i0] };
                    let p1 = if i1 == vi { cand } else { posed[i1] };
                    let p2 = if i2 == vi { cand } else { posed[i2] };
                    let pn = (p1 - p0).cross(p2 - p0);
                    let pn_sq = pn.length_squared();
                    if pn_sq < 1e-18 {
                        return false;
                    }
                    let dot = rot_final(cache.rest_tri_normals[ti]).dot(pn);
                    if dot <= 0.0 || dot * dot <= MIN_COS_SQ * cache.rest_tri_normal_sq[ti] * pn_sq
                    {
                        return false;
                    }
                    let max_sq = cache.rest_tri_max_edge_sq[ti];
                    if p0.distance_squared(p1) > max_sq[0]
                        || p1.distance_squared(p2) > max_sq[1]
                        || p2.distance_squared(p0) > max_sq[2]
                    {
                        return false;
                    }
                }
                true
            };

            for _ in 0..14 {
                let mut any_snapped = false;
                for (bi, &vi_u32) in cache.bnd_verts.iter().enumerate() {
                    let vi = vi_u32 as usize;
                    let cur = pelvis_posed[vi];
                    let (p_host, tri_idx, dist) =
                        closest_on_posed_crotch(cur, posed_skin, posed_accel, bnd_proj_tri[bi]);
                    if dist <= 1e-6 {
                        bnd_proj_tri[bi] = tri_idx;
                        continue;
                    }
                    if check_vert_incident_ok(vi, p_host, &pelvis_posed) {
                        pelvis_posed[vi] = p_host;
                        bnd_proj_tri[bi] = tri_idx;
                        any_snapped = true;
                    } else {
                        let mut lo = 0.0f32;
                        let mut hi = 1.0f32;
                        for _ in 0..6 {
                            let mid = 0.5 * (lo + hi);
                            let cand = cur.lerp(p_host, mid);
                            if check_vert_incident_ok(vi, cand, &pelvis_posed) {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        if lo > 0.01 {
                            pelvis_posed[vi] = cur.lerp(p_host, lo);
                            any_snapped = true;
                        }
                    }
                }
                if !any_snapped {
                    break;
                }
                // Safe Gauss-Seidel interior relaxation (2 passes): only accepts
                // moves that strictly preserve every incident triangle's validity.
                for _ in 0..2 {
                    for i in 0..nv {
                        if is_bnd[i] {
                            continue;
                        }
                        let start = adj_off[i] as usize;
                        let end = adj_off[i + 1] as usize;
                        if start == end {
                            continue;
                        }
                        let mut sum_d = Vec3::ZERO;
                        for &nb_v in &adj_nbr[start..end] {
                            sum_d += pelvis_posed[nb_v as usize] - rigid_pts[nb_v as usize];
                        }
                        let avg_d = sum_d / (end - start) as f32;
                        let cur_d = pelvis_posed[i] - rigid_pts[i];
                        let cand = rigid_pts[i] + cur_d.lerp(avg_d, 0.65);
                        if check_vert_incident_ok(i, cand, &pelvis_posed) {
                            pelvis_posed[i] = cand;
                        }
                    }
                }
            }
        }

        // 7. HONEST geometric rim seam gap metric:
        //    Measure the true Euclidean distance from EVERY final composed rim
        //    vertex `pelvis_posed[v]` (AFTER all relaxation, smoothing, and
        //    anti-fold guards) to the ACTUAL posed host surface triangles in
        //    `posed_skin` (exact sphere-pruned `closest_point_on_tri` over all
        //    `crotch_tris`, never a tautology against a snapped target variable!).
        let mut rim_seam_max_mm = 0.0f32;
        for (bi, &vi) in cache.bnd_verts.iter().enumerate() {
            let p_final = pelvis_posed[vi as usize];
            let seed_idx = bnd_proj_tri[bi].min(self.crotch_tris.len() - 1);
            let st = self.crotch_tris[seed_idx];
            let (seed_pt, _) = closest_point_on_tri(
                p_final,
                skin_v3(posed_skin, st[0]),
                skin_v3(posed_skin, st[1]),
                skin_v3(posed_skin, st[2]),
            );
            let seed_d2 = seed_pt.distance_squared(p_final);
            let true_dist_m = if seed_d2 <= 1e-13 {
                seed_d2.sqrt()
            } else {
                let posed_accel = posed_accel_opt.get_or_insert_with(build_posed_accel);
                closest_on_posed_crotch(p_final, posed_skin, posed_accel, seed_idx).2
            };
            rim_seam_max_mm = rim_seam_max_mm.max(true_dist_m * 1000.0);
        }

        // 8. Mask only the deep inner elliptical core directly beneath the
        //    aperture using precomputed rest-local coordinates & cache.
        let (mut indices, masked_host_triangles) = self.filter_host_indices(
            &host.indices,
            &host.source,
            cache.half_x,
            cache.half_z,
            surf.indices.len(),
        );

        // 9. Recompute smooth welded normals only when untangling modified
        //    `pelvis_posed`; on clean poses `p_nrm` was already accumulated in Step 6!
        if has_bad {
            p_nrm.fill(Vec3::ZERO);
            for tri in surf.indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let p0 = pelvis_posed[i0];
                let fn_ = (pelvis_posed[i1] - p0).cross(pelvis_posed[i2] - p0);
                p_nrm[i0] += fn_;
                p_nrm[i1] += fn_;
                p_nrm[i2] += fn_;
            }
        }
        for n in &mut p_nrm {
            let l2 = n.length_squared();
            if l2 > 1e-20 {
                *n *= l2.sqrt().recip();
            } else {
                *n = out_p;
            }
        }

        // 10. Append pelvic mesh with mucosa-modulated skin albedo.
        let base_alb = person.skin_albedo();
        let mut positions = host.positions;
        let mut normals = host.normals;
        let mut uvs = host.uvs;
        let mut colors = host.colors;
        positions.reserve(pelvis_posed.len());
        normals.reserve(pelvis_posed.len());
        uvs.reserve(pelvis_posed.len());
        colors.reserve(pelvis_posed.len());
        let v_base = positions.len() as u32;
        for (i, &pp) in pelvis_posed.iter().enumerate() {
            let cs = surf.color_shifts.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let col = [
                (base_alb[0] * (1.0 - 0.10 * cs) + 0.08 * cs).clamp(0.0, 1.0),
                (base_alb[1] * (1.0 - 0.28 * cs)).clamp(0.0, 1.0),
                (base_alb[2] * (1.0 - 0.24 * cs)).clamp(0.0, 1.0),
            ];
            positions.push([pp.x, pp.y, pp.z]);
            normals.push([p_nrm[i].x, p_nrm[i].y, p_nrm[i].z]);
            uvs.push(surf.uvs[i].to_array());
            colors.push(col);
        }
        for &idx in &surf.indices {
            indices.push(v_base + idx);
        }

        ComposedBodyMesh {
            positions,
            normals,
            uvs,
            colors,
            indices,
            host_vertex_count,
            pelvis_vertex_count: pelvis_posed.len(),
            masked_host_triangles,
            rim_seam_max_mm,
            collar_stretch_delta_max_mm,
        }
    }
}
