// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fascia / tissue cage, coarse tetrahedralization, inverse-rest affine
//! transforms, tissue groups and crowd capsules.
//!
//! The cage is a set of **17 independently closed cell shells** (one per
//! tissue group: head, neck, thorax, abdomen, pelvis and the six paired limb
//! segments). Each cell is a small ring loft; its boundary faces double as
//! fascia boundary triangles labelled with a material region. Each cell is
//! star-tetrahedralized from its vertex centroid: every boundary triangle
//! becomes one positive-volume tet `[centre, a, b, c]`. Cells overlap slightly
//! at the joints; the union is deliberately a coarse multi-cell cage, not a
//! single watertight body manifold.
//!
//! `FASCIA_CELL_CLOSED` is set only after the generator verifies that every
//! undirected edge of the cell is used by exactly two triangles with opposite
//! orientation. `FASCIA_CELL_CONVEX` is set only when every vertex lies behind
//! every outward face plane (within tolerance). Do not assume both bits on
//! arbitrary custom data; use [`crate::AnatomyAsset::validate`].

use std::collections::HashMap;

use crate::AnatomyError;
use crate::dna::AnatomyDna;
use crate::math::*;
use crate::skeleton::{Metrics, SkeletonBuild, side_sign};
use crate::soa::{
    CAPSULE_FLAG_CROWD_PRIMARY, Capsule, FASCIA_CELL_CLOSED, FASCIA_CELL_CONVEX,
    FASCIA_MATERIAL_CRANIAL, FASCIA_MATERIAL_DEEP_INVESTING, FASCIA_MATERIAL_INTERMUSCULAR,
    FASCIA_MATERIAL_SUPERFICIAL, FasciaCell, FasciaRegion, SIDE_LEFT, SIDE_RIGHT, pack_fixed_name,
};

/// Tissue group names in canonical id order.
pub const TISSUE_GROUP_NAMES: [&str; 17] = [
    "head",
    "neck",
    "thorax",
    "abdomen",
    "pelvis",
    "upper_arm.L",
    "upper_arm.R",
    "forearm.L",
    "forearm.R",
    "hand.L",
    "hand.R",
    "thigh.L",
    "thigh.R",
    "shin.L",
    "shin.R",
    "foot.L",
    "foot.R",
];

pub const TG_HEAD: u32 = 0;
pub const TG_NECK: u32 = 1;
pub const TG_THORAX: u32 = 2;
pub const TG_ABDOMEN: u32 = 3;
pub const TG_PELVIS: u32 = 4;
pub const TG_UPPER_ARM: [u32; 2] = [5, 6];
pub const TG_FOREARM: [u32; 2] = [7, 8];
pub const TG_HAND: [u32; 2] = [9, 10];
pub const TG_THIGH: [u32; 2] = [11, 12];
pub const TG_SHIN: [u32; 2] = [13, 14];
pub const TG_FOOT: [u32; 2] = [15, 16];
pub const TISSUE_GROUP_COUNT: usize = 17;

/// Material region grouping for the fascia boundary (one region per group).
pub(crate) const FASCIA_REGION_MATERIALS: [u32; 17] = [
    FASCIA_MATERIAL_CRANIAL,
    FASCIA_MATERIAL_INTERMUSCULAR,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_SUPERFICIAL,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_SUPERFICIAL,
    FASCIA_MATERIAL_SUPERFICIAL,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_DEEP_INVESTING,
    FASCIA_MATERIAL_SUPERFICIAL,
    FASCIA_MATERIAL_SUPERFICIAL,
];

/// Proxy sheet thickness (metres) returned in `FasciaRegion::thickness_m`.
/// These are generator hints for rendering/solver stiffness, not measurements.
pub(crate) const FASCIA_REGION_THICKNESS: [f32; 17] = [
    0.0030, 0.0020, 0.0040, 0.0030, 0.0040, 0.0025, 0.0025, 0.0020, 0.0020, 0.0015, 0.0015,
    0.0030, 0.0030, 0.0025, 0.0025, 0.0020, 0.0020,
];

 /// Output of the tissue stage.
pub(crate) struct TissueBuild {
    pub tet_positions: Vec<[f32; 4]>,
    pub tetrahedra: Vec<[u32; 4]>,
    pub tet_inv_rest: Vec<[f32; 12]>,
    pub tet_groups: Vec<u32>,
    pub tissue_group_names: Vec<[u8; 32]>,
    pub fascia_vertices: Vec<[f32; 4]>,
    pub fascia_triangles: Vec<[u32; 3]>,
    pub fascia_cells: Vec<FasciaCell>,
    pub fascia_regions: Vec<FasciaRegion>,
    pub capsules: Vec<Capsule>,
}

#[derive(Clone, Copy)]
struct Ring {
    center: V3,
    u: V3,
    v: V3,
    ru: f32,
    rv: f32,
    /// Superellipse exponent: 1 = ellipse, < 1 = slightly squarer.
    power: f32,
}

struct CellMesh {
    verts: Vec<V3>,
    tris: Vec<[u32; 3]>,
}

impl CellMesh {
    fn signed_volume(&self) -> f64 {
        let mut vol = 0.0f64;
        for t in &self.tris {
            let a = self.verts[t[0] as usize];
            let b = self.verts[t[1] as usize];
            let c = self.verts[t[2] as usize];
            vol += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
                - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
                + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
                / 6.0;
        }
        vol
    }

    fn flip_triangles(&mut self) {
        for t in &mut self.tris {
            t.swap(1, 2);
        }
    }

    fn centroid(&self) -> V3 {
        let mut c = [0.0f32; 3];
        for v in &self.verts {
            c[0] += v[0];
            c[1] += v[1];
            c[2] += v[2];
        }
        let inv = 1.0 / self.verts.len() as f32;
        [c[0] * inv, c[1] * inv, c[2] * inv]
    }

    fn edge_report(&self) -> (bool, usize) {
        // Returns (closed_with_consistent_orientation, boundary_edge_count).
        let mut directed: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &self.tris {
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *directed.entry(e).or_insert(0) += 1;
            }
        }
        let mut bad_edges = 0usize;
        for (&(a, b), &count) in directed.iter() {
            if count != 1 {
                bad_edges += 1;
                continue;
            }
            match directed.get(&(b, a)) {
                Some(&rev) if rev == 1 => {}
                _ => bad_edges += 1,
            }
        }
        (bad_edges == 0, bad_edges)
    }

    fn is_convex(&self) -> bool {
        let c = self.centroid();
        let mut extent = 0.0f32;
        for v in &self.verts {
            extent = extent.max(dist(*v, c));
        }
        let eps = extent * 2e-4 + 1e-7;
        for t in &self.tris {
            let a = self.verts[t[0] as usize];
            let b = self.verts[t[1] as usize];
            let cc = self.verts[t[2] as usize];
            let n = cross(sub(b, a), sub(cc, a));
            if dot(n, sub(c, a)) > 0.0 {
                return false; // orientation not outward relative to centroid
            }
            for v in &self.verts {
                if dot(n, sub(*v, a)) > eps * len(n) {
                    return false;
                }
            }
        }
        true
    }
}

fn se_x(angle: f32, r: f32, p: f32) -> f32 {
    let c = angle.cos();
    let s = if c < 0.0 { -1.0 } else { 1.0 };
    r * s * c.abs().powf(p)
}

fn se_y(angle: f32, r: f32, p: f32) -> f32 {
    let s = angle.sin();
    let sg = if s < 0.0 { -1.0 } else { 1.0 };
    r * sg * s.abs().powf(p)
}

/// Builds a closed ring loft with fan caps at `cap_start` and `cap_end`.
fn ring_loft(rings: &[Ring], segments: usize, cap_start: V3, cap_end: V3) -> CellMesh {
    assert!(rings.len() >= 2);
    assert!(segments >= 3);
    let mut verts = Vec::with_capacity(rings.len() * segments + 2);
    for ring in rings {
        for k in 0..segments {
            let theta = core::f32::consts::TAU * k as f32 / segments as f32;
            let x = se_x(theta, ring.ru, ring.power);
            let y = se_y(theta, ring.rv, ring.power);
            verts.push(add(
                ring.center,
                add(mul(ring.u, x), mul(ring.v, y)),
            ));
        }
    }
    let start_center = verts.len() as u32;
    verts.push(cap_start);
    let end_center = verts.len() as u32;
    verts.push(cap_end);

    let mut tris = Vec::new();
    let idx = |i: usize, k: usize, segs: usize| -> u32 { (i * segs + (k % segs)) as u32 };
    for i in 0..rings.len() - 1 {
        for k in 0..segments {
            let a = idx(i, k, segments);
            let b = idx(i, k + 1, segments);
            let c = idx(i + 1, k + 1, segments);
            let d = idx(i + 1, k, segments);
            // Consistent winding, fixed later globally by signed volume.
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    for k in 0..segments {
        // Bottom cap: opposite direction to the side edge (ring0 k → k+1).
        tris.push([start_center, idx(0, k + 1, segments), idx(0, k, segments)]);
        // Top cap: opposite direction to the side edge (last k+1 → k).
        tris.push([end_center, idx(rings.len() - 1, k, segments), idx(rings.len() - 1, k + 1, segments)]);
    }
    let mut mesh = CellMesh { verts, tris };
    let v = mesh.signed_volume();
    if !(v > 0.0) {
        mesh.flip_triangles();
    }
    mesh
}

fn torso_ring(m: &Metrics, y_frac: f32, inflate: f32) -> Ring {
    let (rx, rz) = m.torso_profile(y_frac);
    Ring {
        center: m.spine_point(y_frac),
        u: [1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        ru: rx * inflate,
        rv: rz * inflate,
        power: 0.85,
    }
}

fn limb_ring_y(
    m: &Metrics,
    center: V3,
    rx: f32,
    rz: f32,
    power: f32,
) -> Ring {
    let _ = m;
    Ring {
        center,
        u: [1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        ru: rx,
        rv: rz,
        power,
    }
}

fn limb_ring_x(m: &Metrics, center: V3, ry: f32, rz: f32, power: f32) -> Ring {
    let _ = m;
    Ring {
        center,
        u: [0.0, 1.0, 0.0],
        v: [0.0, 0.0, 1.0],
        ru: ry,
        rv: rz,
        power,
    }
}

fn limb_ring_z(m: &Metrics, center: V3, rx: f32, ry: f32, power: f32) -> Ring {
    let _ = m;
    Ring {
        center,
        u: [1.0, 0.0, 0.0],
        v: [0.0, 1.0, 0.0],
        ru: rx,
        rv: ry,
        power,
    }
}

fn ellipsoid_ring(m: &Metrics, center: V3, radii: V3, lat_deg: f32) -> Ring {
    let _ = m;
    let lat = lat_deg.to_radians();
    let c = lat.cos();
    let s = lat.sin();
    Ring {
        center: [center[0], center[1] + radii[1] * s, center[2]],
        u: [1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        ru: radii[0] * c,
        rv: radii[2] * c,
        power: 1.0,
    }
}

/// Build one tissue cell for every group; errors would indicate a generator bug.
fn build_cells(m: &Metrics) -> Result<Vec<(u32, CellMesh)>, AnatomyError> {
    let h = m.h;
    let s2 = m.limb_scale();
    let mut cells: Vec<(u32, CellMesh)> = Vec::with_capacity(TISSUE_GROUP_COUNT);

    // Head (ellipsoid with two latitude rings and polar cap centres).
    {
        let hs = m.dna.head_scale;
        let c = [0.0, h - 0.086 * h, 0.004 * h];
        let radii = [0.080 * h * hs, 0.098 * h * hs, 0.101 * h * hs];
        let rings = [
            ellipsoid_ring(m, c, radii, -55.0),
            ellipsoid_ring(m, c, radii, -20.0),
            ellipsoid_ring(m, c, radii, 20.0),
            ellipsoid_ring(m, c, radii, 55.0),
        ];
        let top = [c[0], c[1] + radii[1], c[2]];
        let bottom = [c[0], c[1] - radii[1], c[2]];
        cells.push((TG_HEAD, ring_loft(&rings, 12, bottom, top)));
    }

    // Neck.
    {
        let mut rings = Vec::new();
        for yf in [0.792f32, 0.840, 0.888] {
            let y = yf * h;
            let c = [0.0, y, m.spine_z(yf) + 0.012 * h];
            rings.push(limb_ring_y(m, c, 0.036 * h * s2, 0.038 * h * s2, 1.0));
        }
        let bottom = rings[0].center;
        let top = rings[2].center;
        cells.push((TG_NECK, ring_loft(&rings, 8, bottom, top)));
    }

    // Torso segments: thorax, abdomen, pelvis (12-sided rings, slightly
    // squarer superellipse like the torso profile).
    {
        let mk = |yfs: &[f32], inflate: f32| -> CellMesh {
            let rings: Vec<Ring> = yfs.iter().map(|&y| torso_ring(m, y, inflate)).collect();
            let bottom = [0.0, yfs[0] * h - 0.002 * h, rings[0].center[2]];
            let top = [0.0, yfs[yfs.len() - 1] * h + 0.002 * h, rings[rings.len() - 1].center[2]];
            ring_loft(&rings, 12, bottom, top)
        };
        cells.push((TG_THORAX, mk(&[0.638, 0.712, 0.792], 1.035)));
        cells.push((TG_ABDOMEN, mk(&[0.576, 0.607, 0.640], 1.035)));
        cells.push((TG_PELVIS, mk(&[0.462, 0.512, 0.576], 1.045)));
    }

    // Paired limbs.
    for side in [SIDE_LEFT, SIDE_RIGHT] {
        let s = side_sign(side);
        let si = side as usize;

        // Upper arm.
        {
            let ts = [0.0f32, 0.35, 0.72, 1.0];
            let rr = [(0.042, 0.048), (0.034, 0.039), (0.028, 0.031), (0.025, 0.027)];
            let a = m.shoulder_joint(s);
            let b = m.elbow_center(s);
            let mut rings = Vec::new();
            for (j, &t) in ts.iter().enumerate() {
                let c = lerp(a, b, t);
                rings.push(limb_ring_x(m, c, rr[j].0 * h * s2 * 1.03, rr[j].1 * h * s2 * 1.03, 1.0));
            }
            let bottom = rings[0].center;
            let top = rings[rings.len() - 1].center;
            cells.push((TG_UPPER_ARM[si], ring_loft(&rings, 8, bottom, top)));
        }

        // Forearm.
        {
            let ts = [0.0f32, 0.28, 0.70, 1.0];
            let rr = [(0.026, 0.028), (0.030, 0.033), (0.021, 0.025), (0.016, 0.021)];
            let a = m.elbow_center(s);
            let b = m.wrist_center(s);
            let mut rings = Vec::new();
            for (j, &t) in ts.iter().enumerate() {
                let c = lerp(a, b, t);
                rings.push(limb_ring_x(m, c, rr[j].0 * h * s2 * 1.03, rr[j].1 * h * s2 * 1.03, 1.0));
            }
            let bottom = rings[0].center;
            let top = rings[rings.len() - 1].center;
            cells.push((TG_FOREARM[si], ring_loft(&rings, 8, bottom, top)));
        }

        // Hand (palm only; finger skin extrapolates from this cell).
        {
            let ts = [0.0f32, 0.25, 0.50];
            let rr = [(0.011, 0.030), (0.013, 0.036), (0.010, 0.031)];
            let wrist = m.wrist_center(s);
            let mut rings = Vec::new();
            for (j, &t) in ts.iter().enumerate() {
                let c = add(wrist, [s * t * m.hand_len, 0.0, 0.0]);
                rings.push(limb_ring_x(m, c, rr[j].0 * h * s2, rr[j].1 * h * s2, 0.9));
            }
            let bottom = rings[0].center;
            let top = rings[rings.len() - 1].center;
            cells.push((TG_HAND[si], ring_loft(&rings, 8, bottom, top)));
        }

        // Thigh.
        {
            let ts = [0.0f32, 0.30, 0.68, 1.0];
            let rr = [(0.055, 0.060), (0.052, 0.058), (0.043, 0.045), (0.033, 0.034)];
            let a = m.hip_joint(s);
            let b = m.knee_center(s);
            let mut rings = Vec::new();
            for (j, &t) in ts.iter().enumerate() {
                let c = lerp(a, b, t);
                rings.push(limb_ring_y(m, c, rr[j].0 * h * s2 * 1.04, rr[j].1 * h * s2 * 1.04, 1.0));
            }
            // ring_loft caps attach to the first and last ring arrays; ring
            // order is proximal→distal here (volume sign is fixed inside).
            cells.push((TG_THIGH[si], ring_loft(&rings, 8, rings[0].center, rings[3].center)));
        }

        // Shin.
        {
            let ts = [0.0f32, 0.25, 0.65, 1.0];
            let rr = [(0.032, 0.034), (0.036, 0.042), (0.027, 0.029), (0.018, 0.021)];
            let a = m.knee_center(s);
            let b = m.ankle_center(s);
            let mut rings = Vec::new();
            for (j, &t) in ts.iter().enumerate() {
                let c = lerp(a, b, t);
                rings.push(limb_ring_y(m, c, rr[j].0 * h * s2 * 1.04, rr[j].1 * h * s2 * 1.04, 1.0));
            }
            cells.push((TG_SHIN[si], ring_loft(&rings, 8, rings[0].center, rings[3].center)));
        }

        // Foot (lofted along +Z from heel region to metatarsal heads).
        {
            let ts = [-0.034f32, 0.010, 0.048, 0.090];
            let yc = [0.036f32, 0.034, 0.028, 0.022];
            let rx = [0.025f32, 0.030, 0.034, 0.032];
            let ry = [0.028f32, 0.027, 0.022, 0.016];
            let mut rings = Vec::new();
            for j in 0..4 {
                let c = [s * m.ankle_x, yc[j] * h, ts[j] * h];
                rings.push(limb_ring_z(m, c, rx[j] * h * s2, ry[j] * h * s2, 0.85));
            }
            let bottom = rings[0].center;
            let top = rings[rings.len() - 1].center;
            cells.push((TG_FOOT[si], ring_loft(&rings, 8, bottom, top)));
        }
    }

    cells.sort_by_key(|(g, _)| *g);
    if cells.len() != TISSUE_GROUP_COUNT {
        return Err(AnatomyError::InvalidBlob(format!(
            "internal: generated {} tissue cells instead of {TISSUE_GROUP_COUNT}",
            cells.len()
        )));
    }
    for (i, (g, c)) in cells.iter().enumerate() {
        if *g as usize != i {
            return Err(AnatomyError::InvalidBlob(
                "internal: tissue cells are not in group order".into(),
            ));
        }
        let (closed, bad) = c.edge_report();
        if !closed {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: tissue cell {i} is not closed ({bad} bad edges)"
            )));
        }
        if !(c.signed_volume() > 0.0) {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: tissue cell {i} has non-positive volume"
            )));
        }
    }
    Ok(cells)
}

/// Inverts the 3x3 matrix with columns `e1,e2,e3` and returns the 3x4 affine
/// `[A | -A p0]` mapping a point to barycentric coordinates (λ1, λ2, λ3).
fn inv_rest_affine(p0: V3, p1: V3, p2: V3, p3: V3) -> Result<[f32; 12], AnatomyError> {
    let e1 = [p1[0] as f64 - p0[0] as f64, p1[1] as f64 - p0[1] as f64, p1[2] as f64 - p0[2] as f64];
    let e2 = [p2[0] as f64 - p0[0] as f64, p2[1] as f64 - p0[1] as f64, p2[2] as f64 - p0[2] as f64];
    let e3 = [p3[0] as f64 - p0[0] as f64, p3[1] as f64 - p0[1] as f64, p3[2] as f64 - p0[2] as f64];
    let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let c23 = cross(e2, e3);
    let det = dot(e1, c23);
    if !(det > 1e-18) || !det.is_finite() {
        return Err(AnatomyError::InvalidBlob(
            "internal: degenerate tetrahedron (non-positive volume)".into(),
        ));
    }
    let c31 = cross(e3, e1);
    let c12 = cross(e1, e2);
    let inv_det = 1.0 / det;
    let r0 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
    let r1 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
    let r2 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
    let p0d = [p0[0] as f64, p0[1] as f64, p0[2] as f64];
    let mut m = [0.0f32; 12];
    let rows = [r0, r1, r2];
    for (i, r) in rows.iter().enumerate() {
        m[i * 4] = r[0] as f32;
        m[i * 4 + 1] = r[1] as f32;
        m[i * 4 + 2] = r[2] as f32;
        m[i * 4 + 3] = -(r[0] * p0d[0] + r[1] * p0d[1] + r[2] * p0d[2]) as f32;
    }
    Ok(m)
}

fn capsule_for_group(
    skel: &SkeletonBuild,
    group: u32,
    cell: &CellMesh,
    bone_name: &str,
) -> Capsule {
    // simple: endpoints from the extreme centroid axis; use bounding box
    // along the principal spread axis (largest variance direction proxy).
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in &cell.verts {
        for i in 0..3 {
            lo[i] = lo[i].min(v[i]);
            hi[i] = hi[i].max(v[i]);
        }
    }
    let center = cell.centroid();
    let span = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let axis = if span[0] >= span[1] && span[0] >= span[2] {
        0
    } else if span[1] >= span[2] {
        1
    } else {
        2
    };
    let mut a = center;
    let mut b = center;
    a[axis] = lo[axis] + 0.25 * span[axis];
    b[axis] = hi[axis] - 0.25 * span[axis];
    let mut radius = 0.0f32;
    for v in &cell.verts {
        let mut d = 0.0f32;
        for i in 0..3 {
            if i != axis {
                d += (v[i] - center[i]).powi(2);
            }
        }
        radius = radius.max(d.sqrt());
    }
    Capsule {
        a: to4(a),
        b: to4(b),
        radius: radius * 0.92,
        flags: CAPSULE_FLAG_CROWD_PRIMARY,
        group,
        name_id: skel.bone_id(bone_name).unwrap_or(0),
    }
}

fn capsule_bone_name(group: usize) -> &'static str {
    match group {
        0 => "skull",
        1 => "cervical_4",
        2 => "thoracic_6",
        3 => "lumbar_2",
        4 => "sacrum",
        5 => "humerus.L",
        6 => "humerus.R",
        7 => "radius.L",
        8 => "radius.R",
        9 => "carpal_distal.L",
        10 => "carpal_distal.R",
        11 => "femur.L",
        12 => "femur.R",
        13 => "tibia.L",
        14 => "tibia.R",
        15 => "talus.L",
        16 => "talus.R",
        _ => "root",
    }
}

/// Builds the complete tissue stage for one DNA record.
pub(crate) fn build_tissue(
    m: &Metrics,
    skel: &SkeletonBuild,
    _dna: &AnatomyDna,
) -> Result<TissueBuild, AnatomyError> {
    let cells = build_cells(m)?;

    let mut tet_positions: Vec<[f32; 4]> = Vec::new();
    let mut tetrahedra: Vec<[u32; 4]> = Vec::new();
    let mut tet_inv_rest: Vec<[f32; 12]> = Vec::new();
    let mut tet_groups: Vec<u32> = Vec::new();
    let mut fascia_vertices: Vec<[f32; 4]> = Vec::new();
    let mut fascia_triangles: Vec<[u32; 3]> = Vec::new();
    let mut fascia_cells: Vec<FasciaCell> = Vec::new();
    let mut fascia_regions: Vec<FasciaRegion> = Vec::new();
    let mut capsules: Vec<Capsule> = Vec::new();

    for (group, (_, cell)) in cells.iter().enumerate() {
        let group = group as u32;
        let (closed, bad) = cell.edge_report();
        if !closed {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: cell {group} not closed ({bad} bad edges)"
            )));
        }
        let convex = cell.is_convex();
        let volume = cell.signed_volume();
        if !(volume > 0.0) {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: cell {group} has non-positive volume {volume}"
            )));
        }

        // --- Tets: star from vertex centroid to every boundary triangle -----
        let center = cell.centroid();
        let center_idx = tet_positions.len() as u32;
        tet_positions.push(to4(center));
        let base = tet_positions.len() as u32;
        for v in &cell.verts {
            tet_positions.push(to4(*v));
        }
        let mut tet_volume_sum = 0.0f64;
        for t in &cell.tris {
            let a = base + t[0];
            let mut b = base + t[1];
            let mut c = base + t[2];
            let p = [
                from4(tet_positions[center_idx as usize]),
                from4(tet_positions[a as usize]),
                from4(tet_positions[b as usize]),
                from4(tet_positions[c as usize]),
            ];
            let vol = tet_signed_volume(p);
            if vol < 0.0 {
                // A cell should be star-shaped around its centroid; if a face
                // is inverted we still orient the tet positively. Track sum
                // afterwards separately to detect non-star topology.
                core::mem::swap(&mut b, &mut c);
            }
            let p = [
                from4(tet_positions[center_idx as usize]),
                from4(tet_positions[a as usize]),
                from4(tet_positions[b as usize]),
                from4(tet_positions[c as usize]),
            ];
            let vol = tet_signed_volume(p);
            if !(vol > 1e-15) {
                return Err(AnatomyError::InvalidBlob(format!(
                    "internal: degenerate tet in cell {group}"
                )));
            }
            let inv = inv_rest_affine(p[0], p[1], p[2], p[3])?;
            tetrahedra.push([center_idx, a, b, c]);
            tet_inv_rest.push(inv);
            tet_groups.push(group);
            tet_volume_sum += vol;
        }
        // A non-star cell would make the signed sum diverge from the mesh
        // volume. Reject; we only emit star-shaped cells.
        if (tet_volume_sum - volume).abs() > 1.0e-5 * volume.abs().max(1e-9) {
            return Err(AnatomyError::InvalidBlob(format!(
                "internal: cell {group} tet volume sum {tet_volume_sum} != mesh volume {volume}"
            )));
        }

        // --- Fascia boundary copy -------------------------------------------
        let fascia_vbase = fascia_vertices.len() as u32;
        for v in &cell.verts {
            fascia_vertices.push(to4(*v));
        }
        let f_tri_start = fascia_triangles.len() as u32;
        for t in &cell.tris {
            fascia_triangles.push([fascia_vbase + t[0], fascia_vbase + t[1], fascia_vbase + t[2]]);
        }
        let tri_count = cell.tris.len() as u32;
        let mut cell_flags = 0u32;
        if closed {
            cell_flags |= FASCIA_CELL_CLOSED;
        }
        if convex {
            cell_flags |= FASCIA_CELL_CONVEX;
        }
        fascia_cells.push(FasciaCell {
            group,
            first_vertex: fascia_vbase,
            vertex_count: cell.verts.len() as u32,
            first_triangle: f_tri_start,
            triangle_count: tri_count,
            flags: cell_flags,
            _reserved: [0; 2],
        });
        fascia_regions.push(FasciaRegion {
            group,
            material: FASCIA_REGION_MATERIALS[group as usize],
            first_cell: group,
            cell_count: 1,
            first_triangle: f_tri_start,
            triangle_count: tri_count,
            thickness_m: FASCIA_REGION_THICKNESS[group as usize],
            flags: 0,
        });

        capsules.push(capsule_for_group(
            skel,
            group,
            cell,
            capsule_bone_name(group as usize),
        ));
    }

    let tissue_group_names: Vec<[u8; 32]> = TISSUE_GROUP_NAMES.iter().map(|s| pack_fixed_name(s)).collect();

    Ok(TissueBuild {
        tet_positions,
        tetrahedra,
        tet_inv_rest,
        tet_groups,
        tissue_group_names,
        fascia_vertices,
        fascia_triangles,
        fascia_cells,
        fascia_regions,
        capsules,
    })
}

fn tet_signed_volume(p: [V3; 4]) -> f64 {
    let a = [p[1][0] as f64 - p[0][0] as f64, p[1][1] as f64 - p[0][1] as f64, p[1][2] as f64 - p[0][2] as f64];
    let b = [p[2][0] as f64 - p[0][0] as f64, p[2][1] as f64 - p[0][1] as f64, p[2][2] as f64 - p[0][2] as f64];
    let c = [p[3][0] as f64 - p[0][0] as f64, p[3][1] as f64 - p[0][1] as f64, p[3][2] as f64 - p[0][2] as f64];
    let det = a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    det / 6.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superellipse_helpers_are_finite() {
        for k in 0..16 {
            let a = core::f32::consts::TAU * k as f32 / 16.0;
            assert!(se_x(a, 2.0, 0.85).is_finite());
            assert!(se_y(a, 2.0, 0.85).is_finite());
        }
    }
}
