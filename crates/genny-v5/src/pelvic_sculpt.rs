// SPDX-License-Identifier: GPL-3.0-only

//! Native whole-mesh pelvic extrusion (Male) and watertight anatomical
//! sculpting (Female/Male) directly on the unified `genny-v5` body mesh.
//!
//! Zero patching, zero cutout seams, `wt = (0, 0)`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::cage::{BONE_COUNT, HumanBone, PelvicAnatomyKind, PelvicAnatomyParams};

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

/// Solves discrete harmonic weight interpolation from the `100% Pelvis` extrusion
/// boundary loops across a 3-ring transition band out to the untouched host cage.
///
/// Minimizes discrete Dirichlet energy (`sum ||grad w||^2`) while enforcing strict
/// left/right limb isolation so zero shear cliffs or inverted triangles appear in
/// `DeepSquat`, `WideAbduction`, `HighLegLift`, `Walk`, or `Run`.
fn smooth_extrusion_collar_weights(
    verts: &[Vec3],
    polys: &[Vec<u32>],
    bones: &mut [[u8; 4]],
    weights: &mut [[f32; 4]],
    boundary_verts: &HashSet<u32>,
    crotch_y: f32,
    sc: f32,
) {
    if boundary_verts.is_empty() {
        return;
    }
    let nv = verts.len();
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

    // Collect 4 topological rings around `boundary_verts` as the harmonic transition band.
    let mut band: HashSet<u32> = HashSet::new();
    let mut frontier: Vec<u32> = boundary_verts.iter().copied().collect();
    for _ring in 0..4 {
        let mut next_frontier = Vec::new();
        for &v in &frontier {
            for &nb in &adj[v as usize] {
                if !boundary_verts.contains(&nb) && band.insert(nb) {
                    next_frontier.push(nb);
                }
            }
        }
        frontier = next_frontier;
    }
    let mut band_vec: Vec<u32> = band.iter().copied().collect();
    band_vec.sort_unstable();

    // Smoothly strip A-pose arm-bone proximity leakage (`UpperArm/Forearm/Hand`) from
    // pelvis/hip/lower-torso vertices (where torso+thigh weight dominates > 0.65 and vertex
    // sits well below the axilla) while renormalizing existing torso/thigh weights proportionally.
    // Eliminates the grazing iliac-crest Walk/Run inversion without touching arm vertices or
    // introducing any spatial cutoff step.
    for (vi, &p) in verts.iter().enumerate() {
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

    // Unpack full weight vectors for boundary, band, and 1-ring exterior Dirichlet boundary.
    let mut full: HashMap<u32, [f32; BONE_COUNT]> = HashMap::with_capacity(band_vec.len() * 2 + 32);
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
    for &v in boundary_verts {
        full.insert(v, pure_pelvis);
    }
    for &v in &band_vec {
        full.insert(v, unpack(v, bones, weights));
        for &nb in &adj[v as usize] {
            full.entry(nb).or_insert_with(|| unpack(nb, bones, weights));
        }
    }

    // 10 Gauss-Seidel harmonic relaxation iterations over the 3-ring transition band.
    for _ in 0..10 {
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
            // Preserve strict left/right limb isolation across the midline.
            let px = verts[v as usize].x;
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

    for &v in boundary_verts {
        bones[v as usize] = [HumanBone::Pelvis as u8, 0, 0, 0];
        weights[v as usize] = [1.0, 0.0, 0.0, 0.0];
    }
    for &v in &band_vec {
        let (ids, ws) = pack_top4_weights(&full[&v]);
        bones[v as usize] = ids;
        weights[v as usize] = ws;
    }
}

/// Computes the outward unit surface normal and centroid of a small polygon island.
fn island_frame(verts: &[Vec3], polys: &[Vec<u32>], island_faces: &HashSet<usize>) -> (Vec3, Vec3, Vec<u32>) {
    let mut vset: HashSet<u32> = HashSet::new();
    let mut n_sum = Vec3::ZERO;
    for &fi in island_faces {
        let f = &polys[fi];
        for &vi in f {
            vset.insert(vi);
        }
        if f.len() >= 3 {
            let p0 = verts[f[0] as usize];
            for i in 1..(f.len() - 1) {
                let a = verts[f[i] as usize] - p0;
                let b = verts[f[i + 1] as usize] - p0;
                n_sum += a.cross(b);
            }
        }
    }
    let mut vs: Vec<u32> = vset.into_iter().collect();
    vs.sort_unstable();
    let centroid = if vs.is_empty() {
        Vec3::ZERO
    } else {
        vs.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / vs.len() as f32
    };
    let n_out = vec3(0.0, n_sum.y, n_sum.z).normalize_or(vec3(0.0, -0.58, 0.81));
    (centroid, n_out, vs)
}

/// Pure-Rust watertight manifold extrusion of a connected polygon island
/// into a smooth ringed tube capped cleanly at `cap_center`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extrude_quad_island(
    verts: &mut Vec<Vec3>,
    polys: &mut Vec<Vec<u32>>,
    bones: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    island_faces: &HashSet<usize>,
    rings: &[(Vec3, Vec3, Vec3, f32, f32, f32)],
    cap_center: Vec3,
) {
    if island_faces.is_empty() || rings.is_empty() {
        return;
    }
    let mut directed: HashSet<(u32, u32)> = HashSet::new();
    for &fi in island_faces {
        let f = &polys[fi];
        let m = f.len();
        for i in 0..m {
            directed.insert((f[i], f[(i + 1) % m]));
        }
    }
    let mut next_map: HashMap<u32, u32> = HashMap::new();
    let mut bnd_edges = Vec::new();
    for &(a, b) in &directed {
        if !directed.contains(&(b, a)) {
            if next_map.insert(a, b).is_some() {
                return;
            }
            bnd_edges.push((a, b));
        }
    }
    if bnd_edges.len() < 4 {
        return;
    }
    // Deterministic start vertex for canonical topology ordering.
    let start = bnd_edges.iter().map(|&(a, _)| a).min().unwrap_or(bnd_edges[0].0);
    let mut loop_v = Vec::with_capacity(bnd_edges.len());
    let mut cur = start;
    for _ in 0..bnd_edges.len() {
        loop_v.push(cur);
        let Some(&nxt) = next_map.get(&cur) else {
            return;
        };
        cur = nxt;
        if cur == start {
            break;
        }
    }
    if loop_v.len() != bnd_edges.len() || cur != start {
        return;
    }
    let k = loop_v.len();

    let centroid = loop_v.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>() / k as f32;
    let (_, u0, v0, _, _, _) = rings[0];
    let phis: Vec<f32> = loop_v
        .iter()
        .map(|&vi| {
            let d = verts[vi as usize] - centroid;
            d.dot(v0).atan2(d.dot(u0))
        })
        .collect();

    let mut kept = Vec::with_capacity(polys.len() - island_faces.len());
    for (fi, f) in polys.drain(..).enumerate() {
        if !island_faces.contains(&fi) {
            kept.push(f);
        }
    }
    *polys = kept;

    let tau = core::f32::consts::TAU;
    let n_rings = rings.len().max(1) as f32;
    let mut prev_ring = loop_v;
    for (ri, &(c, u, v, rx, ry, raphe)) in rings.iter().enumerate() {
        let vt = 0.46 + 0.055 * ((ri as f32 + 1.0) / (n_rings + 1.0));
        let mut cur_ring = Vec::with_capacity(k);
        let down = u.cross(v);
        for &phi in &phis {
            let (sp, cp) = phi.sin_cos();
            let sp2 = sp * sp;
            let cp2 = cp * cp;
            // Bilateral ovoid testicular lobes + gentle central median raphe indent when `raphe > 0`.
            let (bilat_x, lobe_z, lobe_drop) = if raphe > 0.0 {
                (
                    1.0 + 0.11 * (cp2 - sp2),
                    1.0 + 0.12 * cp2,
                    0.42 * raphe * (cp2 - sp2),
                )
            } else {
                (1.0, 1.0, 0.0)
            };
            let p = c
                + u * (rx * cp * bilat_x)
                + v * (ry * sp * lobe_z - raphe * sp * sp2)
                + down * lobe_drop;
            let id = verts.len() as u32;
            verts.push(p);
            uvs.push([0.52 + 0.46 * (phi / tau + 0.5).clamp(0.0, 1.0), vt]);
            bones.push([HumanBone::Pelvis as u8, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            cur_ring.push(id);
        }
        for i in 0..k {
            let j = (i + 1) % k;
            polys.push(vec![prev_ring[i], prev_ring[j], cur_ring[j], cur_ring[i]]);
        }
        prev_ring = cur_ring;
    }

    let cap_id = verts.len() as u32;
    verts.push(cap_center);
    uvs.push([0.75, 0.518]);
    bones.push([HumanBone::Pelvis as u8, 0, 0, 0]);
    weights.push([1.0, 0.0, 0.0, 0.0]);
    for i in 0..k {
        let j = (i + 1) % k;
        polys.push(vec![prev_ring[i], prev_ring[j], cap_id]);
    }
}

/// Topologically extrudes resting/aroused male shaft + coronal ridge + glans
/// + hanging bilateral scrotum straight from the CC0 pelvic quads.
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
) -> Option<(Vec3, f32, f32)> {
    const CANONICAL_POLY_COUNT: usize = 10_590;
    const CANONICAL_SHAFT_FACES: [usize; 2] = [3439, 8656];
    const CANONICAL_SCROTUM_FACES: [usize; 2] = [3502, 8719];

    let poly_center = |f: &[u32], vs: &[Vec3]| -> Vec3 {
        f.iter().map(|&vi| vs[vi as usize]).sum::<Vec3>() / f.len().max(1) as f32
    };
    let d_san = drive.sanitized();
    let eng = d_san.engorgement;
    let pf_tone = d_san.pelvic_floor_tone;
    let ap = params.sanitized();

    let (shaft_faces, scro_vert_sigs): (HashSet<usize>, Option<[Vec<u32>; 2]>) =
        if polys.len() == CANONICAL_POLY_COUNT {
            (
                HashSet::from(CANONICAL_SHAFT_FACES),
                Some([
                    polys[CANONICAL_SCROTUM_FACES[0]].clone(),
                    polys[CANONICAL_SCROTUM_FACES[1]].clone(),
                ]),
            )
        } else {
            let mut shaft_cands: Vec<(usize, f32)> = polys
                .iter()
                .enumerate()
                .filter_map(|(fi, f)| {
                    let c = poly_center(f, verts);
                    if c.x.abs() < 0.028 * sc
                        && c.y > crotch_y + 0.015 * sc
                        && c.y < crotch_y + 0.072 * sc
                        && c.z > pelvis_z + 0.042 * sc
                    {
                        let target = vec3(0.0, crotch_y + 0.042 * sc, pelvis_z + 0.085 * sc);
                        Some((fi, c.distance_squared(target)))
                    } else {
                        None
                    }
                })
                .collect();
            shaft_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            (shaft_cands.iter().take(2).map(|&(fi, _)| fi).collect(), None)
        };

    // Pre-identify scrotum faces on the original cage so we can smooth boundary + 1-ring
    // Pelvis weights cleanly across both extrusion collars before mutating `polys`.
    let initial_scro_faces: HashSet<usize> = if polys.len() == CANONICAL_POLY_COUNT {
        HashSet::from(CANONICAL_SCROTUM_FACES)
    } else {
        let mut scro_cands: Vec<(usize, f32)> = polys
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| {
                let c = poly_center(f, verts);
                if c.x.abs() < 0.036 * sc
                    && c.y > crotch_y - 0.025 * sc
                    && c.y < crotch_y + 0.034 * sc
                    && c.z > pelvis_z - 0.022 * sc
                    && c.z < pelvis_z + 0.056 * sc
                {
                    let target = vec3(0.0, crotch_y + 0.002 * sc, pelvis_z + 0.018 * sc);
                    Some((fi, c.distance_squared(target)))
                } else {
                    None
                }
            })
            .collect();
        scro_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        scro_cands.iter().take(2).map(|&(fi, _)| fi).collect()
    };

    // Eliminate bone-weight shear cliff at both extrusion collars before subdividing.
    let mut bnd_verts: HashSet<u32> = HashSet::new();
    for &fi in shaft_faces.iter().chain(initial_scro_faces.iter()) {
        for &vi in &polys[fi] {
            bnd_verts.insert(vi);
        }
    }
    smooth_extrusion_collar_weights(verts, polys, bones, weights, &bnd_verts, crotch_y, sc);

    let mut glans_info = None;
    if shaft_faces.len() == 2 {
        let (root_c, n_host, loop_vs) = island_frame(verts, polys, &shaft_faces);
        let u_host = Vec3::X;
        let v_host = n_host.cross(u_host).normalize_or(Vec3::Y);
        let rx_host = loop_vs
            .iter()
            .map(|&vi| (verts[vi as usize] - root_c).dot(u_host).abs())
            .fold(0.016 * sc, f32::max);
        let ry_host = loop_vs
            .iter()
            .map(|&vi| (verts[vi as usize] - root_c).dot(v_host).abs())
            .fold(0.018 * sc, f32::max);

        let len = (0.128 + 0.064 * eng) * ap.length_scale * sc;
        let r_base = (0.0208 + 0.0052 * eng) * ap.girth_scale * sc;
        let hang = ap.hang_drop;
        let fs = (ap.foreskin * (1.0 - 0.75 * eng)).clamp(0.0, 1.0);

        // Leave the pubic symphysis cleanly along the outward pubic normal (`+Z`),
        // then curve gracefully downward (flaccid) or forward-upward (erect) with full
        // clearance from both the lower belly and the anterior scrotum.
        // `pf_tone` (`PFContract`) adds a crisp bulbocavernosus upward shaft tug.
        let pf_tug = pf_tone * (0.42 + 0.58 * eng);
        let p0 = root_c;
        let p1 = root_c
            + n_host * (0.16 * len)
            + vec3(
                0.0,
                (0.06 + 0.17 * eng + 0.020 * pf_tug) * len,
                (0.25 + 0.16 * eng) * len,
            );
        let p2 = root_c
            + vec3(
                0.0,
                (-0.42 * hang + 0.80 * eng + 0.072 * pf_tug) * len,
                (0.54 + 0.36 * eng + 0.016 * pf_tug) * len,
            );
        let p3 = root_c
            + vec3(
                0.0,
                (-0.96 * hang + 1.32 * eng + 0.120 * pf_tug) * len,
                (0.48 + 0.58 * eng + 0.024 * pf_tug) * len,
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
            (pos, tan.normalize_or(vec3(0.0, -0.4, 0.92)))
        };

        // 9 deterministic shaft rings: tangent-aligned base collar -> smooth body ->
        // clear coronal sulcus -> coronal ridge -> anatomically rounded glans dome.
        let exposed: [(f32, f32, f32); 9] = [
            (0.08, 1.00, 0.98),
            (0.21, 1.01, 0.98),
            (0.36, 0.98, 0.96),
            (0.51, 0.96, 0.94),
            (0.64, 0.94, 0.92),
            (0.72, 0.87, 0.86),
            (0.80, 1.09, 1.06),
            (0.89, 0.90, 0.87),
            (0.965, 0.56, 0.52),
        ];
        let intact: [(f32, f32, f32); 9] = [
            (0.08, 1.00, 0.98),
            (0.21, 1.02, 0.99),
            (0.36, 1.01, 0.99),
            (0.51, 1.01, 0.99),
            (0.65, 1.01, 0.99),
            (0.75, 1.03, 1.01),
            (0.85, 1.00, 0.98),
            (0.935, 0.80, 0.77),
            (0.99, 0.42, 0.40),
        ];
        let mut rings = Vec::with_capacity(exposed.len());
        for (ri, (&(t0, rx0, ry0), &(t1, rx1, ry1))) in exposed.iter().zip(&intact).enumerate() {
            let t = t0 + (t1 - t0) * fs;
            let rx_m = rx0 + (rx1 - rx0) * fs;
            let ry_m = ry0 + (ry1 - ry0) * fs;
            let (mut c, tan) = bezier(t);
            let u_ax = Vec3::X;
            let v_tan = tan.cross(u_ax).normalize_or(v_host);
            // Smoothly blend ring orientation from host tangent plane (`v_host`) into Bézier
            // normal frame (`v_tan`) so Ring 0 NEVER tilts backward into the pubic wall!
            let frame_t = smoothstep(0.06, 0.34, t);
            let v_ax = (v_host * (1.0 - frame_t) + v_tan * frame_t).normalize_or(v_host);

            let (rx, ry) = if ri == 0 {
                // Guarantee collar stands cleanly outside the pubic tangent plane with
                // `dr <= 0` relative to the host loop so it never folds back on itself.
                let min_out = 0.013 * sc;
                let cur_out = (c - root_c).dot(n_host);
                if cur_out < min_out {
                    c += n_host * (min_out - cur_out);
                }
                let collar_rx = (rx_host * 0.88).min(r_base * 1.04);
                let collar_ry = (ry_host * 0.84).min(r_base * 1.02);
                (collar_rx, collar_ry)
            } else if ri == 1 {
                // Smooth radius bridge from host collar into scaled shaft girth.
                let rx_target = r_base * rx_m;
                let ry_target = r_base * ry_m;
                (
                    rx_host * 0.25 + rx_target * 0.75,
                    ry_host * 0.25 + ry_target * 0.75,
                )
            } else {
                (r_base * rx_m, r_base * ry_m)
            };
            rings.push((c, u_ax, v_ax, rx, ry, 0.0));
        }
        let (tip_p, tip_t) = bezier(1.0);
        let cap_center = tip_p + tip_t * ((0.0032 + 0.0045 * fs) * sc);
        // Pass glans dome center, true shaft base radius, and foreskin exposure visibility.
        glans_info = Some((bezier(0.87).0, r_base, 1.0 - 0.86 * fs));

        extrude_quad_island(verts, polys, bones, weights, uvs, &shaft_faces, &rings, cap_center);
    }

    let scro_faces: HashSet<usize> = if let Some(sigs) = scro_vert_sigs {
        polys
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| (f == &sigs[0] || f == &sigs[1]).then_some(fi))
            .collect()
    } else {
        let mut scro_cands: Vec<(usize, f32)> = polys
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| {
                let c = poly_center(f, verts);
                if c.x.abs() < 0.036 * sc
                    && c.y > crotch_y - 0.025 * sc
                    && c.y < crotch_y + 0.034 * sc
                    && c.z > pelvis_z - 0.022 * sc
                    && c.z < pelvis_z + 0.056 * sc
                {
                    let target = vec3(0.0, crotch_y + 0.002 * sc, pelvis_z + 0.018 * sc);
                    Some((fi, c.distance_squared(target)))
                } else {
                    None
                }
            })
            .collect();
        scro_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        scro_cands.iter().take(2).map(|&(fi, _)| fi).collect()
    };

    if scro_faces.len() == 2 {
        let (scro_c_raw, _, scro_vs) = island_frame(verts, polys, &scro_faces);
        // Gently level any recessed posterior midline vertex in the scrotum loop so the
        // host perineal rim is smooth and non-concave before extruding.
        let mean_y = scro_vs.iter().map(|&vi| verts[vi as usize].y).sum::<f32>()
            / scro_vs.len().max(1) as f32;
        for &vi in &scro_vs {
            let p = &mut verts[vi as usize];
            if p.x.abs() < 0.002 * sc && p.y > mean_y + 0.0015 * sc {
                p.y = mean_y + 0.001 * sc;
            }
        }
        let scro_c = scro_vs.iter().map(|&vi| verts[vi as usize]).sum::<Vec3>()
            / scro_vs.len().max(1) as f32;
        let rx_scro = scro_vs
            .iter()
            .map(|&vi| (verts[vi as usize].x - scro_c.x).abs())
            .fold(0.011 * sc, f32::max);
        let rz_scro = scro_vs
            .iter()
            .map(|&vi| (verts[vi as usize].z - scro_c.z).abs())
            .fold(0.016 * sc, f32::max);

        // Hang naturally beneath the ventral shaft base with a broad smooth penoscrotal web
        // (eliminating the narrow pinched stalk and exaggerated forward jut), sculpting clear
        // bilateral ovoid testicular lobes separated by a gentle central median raphe.
        // `PFContract` (`pf_tone`) drives a visible cremasteric sac lift & tightening.
        let ss = ap.scrotum_scale;
        let crema = (0.11 * eng + 0.24 * pf_tone).clamp(0.0, 0.34);
        let drop = (0.058 * (1.0 - crema)) * ss * sc;
        let z_fwd = (0.036 + 0.003 * eng - 0.004 * pf_tone) * sc;
        let sac_w = (1.0 - 0.10 * pf_tone) * ss;
        let u_ax = Vec3::X;
        let v_r0 = vec3(0.0, 0.18, 0.98).normalize();
        let v_r1 = vec3(0.0, 0.10, 0.995).normalize();
        let v_flat = Vec3::Z;

        // Broad Ring 0 (`~15..17.5 mm`, never wider than host `rx_scro` on lean archetypes)
        // bridges smoothly from the perineal rim + penoscrotal web into the bilateral ovoid pouch.
        let r0_x = (rx_scro * 0.88).clamp(0.0125 * sc, 0.0175 * sc).min(rx_scro * 0.94);
        let r0_y = (rz_scro * 0.82).clamp(0.0145 * sc, 0.0195 * sc).min(rz_scro * 0.90);
        let rings = [
            (
                scro_c + vec3(0.0, -0.14 * drop, 0.30 * z_fwd),
                u_ax,
                v_r0,
                r0_x,
                r0_y,
                0.0,
            ),
            (
                scro_c + vec3(0.0, -0.40 * drop, 0.72 * z_fwd),
                u_ax,
                v_r1,
                0.0218 * sac_w * sc,
                0.0195 * sac_w * sc,
                0.0022 * sac_w * sc,
            ),
            (
                scro_c + vec3(0.0, -0.68 * drop, 1.00 * z_fwd),
                u_ax,
                v_flat,
                0.0268 * sac_w * sc,
                0.0215 * sac_w * sc,
                0.0044 * sac_w * sc,
            ),
            (
                scro_c + vec3(0.0, -0.89 * drop, 0.92 * z_fwd),
                u_ax,
                v_flat,
                0.0228 * sac_w * sc,
                0.0180 * sac_w * sc,
                0.0038 * sac_w * sc,
            ),
            (
                scro_c + vec3(0.0, -1.00 * drop, 0.78 * z_fwd),
                u_ax,
                v_flat,
                0.0136 * sac_w * sc,
                0.0108 * sac_w * sc,
                0.0016 * sac_w * sc,
            ),
        ];
        let cap_center = scro_c + vec3(0.0, -1.04 * drop, 0.74 * z_fwd);
        let _ = scro_c_raw;
        extrude_quad_island(verts, polys, bones, weights, uvs, &scro_faces, &rings, cap_center);
    }

    glans_info
}

/// Curvature-adaptive inversion-proof Laplacian fairing inside the sculpted pelvic ROI.
///
/// Preserves smooth anatomical relief while relaxing high-curvature triangle ridges
/// cleanly below `70 deg`, rejecting any vertex move that would invert an incident
/// triangle, and feathering smoothly to `0.0` at the ROI boundary.
fn fair_pelvic_roi(
    pos: &mut [Vec3],
    indices: &[u32],
    roi_weight: &[f32],
    passes: usize,
    base_lambda: f32,
) {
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

        // Gauss-Seidel with strict non-inversion guard guarantees zero flipped tris.
        for &i in &active_verts {
            let nbrs = &adj[i];
            let p = pos[i];
            let mut sum = Vec3::ZERO;
            for &ni in nbrs {
                sum += pos[ni as usize];
            }
            let avg = sum / nbrs.len() as f32;
            let cliff_boost = smoothstep(28.0, 56.0, vert_max_dih[i]);
            let lam = (base_lambda + (0.60 - base_lambda) * cliff_boost) * roi_weight[i];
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

/// Sculpts high-detail native **Female** vulvar anatomy (mons, majora, minora,
/// hood/glans, vestibule/introitus, perineum, anus) OR **Male** glans/anus
/// finish directly onto the unified mesh (ZERO patching!).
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
    glans_info: Option<(Vec3, f32, f32)>,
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
    let comp_open = (d.compliance_scale - 1.0).clamp(-0.35, 0.85);
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    let g2 = |u: f32, s: f32| (-(u * u) / (2.0 * s * s).max(1e-6)).exp();

    // Compute exact sagittal glans axis via surface-normal integral over the glans dome
    // (Divergence Theorem: radial shaft normals cancel, leaving pure distal glans axis).
    let glans_ax = if kind == PelvicAnatomyKind::Male {
        if let Some((gc, gr, _)) = glans_info {
            let root_est = pf + vec3(0.0, 0.042 * sc, 0.072 * sc);
            let coarse = vec3(0.0, gc.y - root_est.y, gc.z - root_est.z)
                .normalize_or(vec3(0.0, -0.35 + 0.70 * eng, 0.94 - 0.10 * eng).normalize());
            let r_scan_sq = (1.55 * gr).powi(2);
            let mut n_sum = Vec3::ZERO;
            for (vi, &p) in pos.iter().enumerate() {
                if p.distance_squared(gc) <= r_scan_sq {
                    n_sum += normals[vi];
                }
            }
            let sag = vec3(0.0, n_sum.y, n_sum.z);
            let dir = sag.try_normalize().unwrap_or(coarse);
            if dir.dot(coarse) >= 0.0 { dir } else { -dir }
        } else {
            Vec3::Z
        }
    } else {
        Vec3::Z
    };

    let mut roi_fair_w = vec![0.0f32; pos.len()];

    for i in 0..pos.len() {
        let p = pos[i];
        let rel = p - pf;
        let in_bounds = match kind {
            PelvicAnatomyKind::Male => {
                rel.x.abs() <= 0.10 * sc
                    && rel.y.abs() <= 0.30 * sc
                    && rel.z >= -0.18 * sc
                    && rel.z <= 0.36 * sc
            }
            _ => {
                rel.x.abs() <= 0.082 * sc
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
        let mut mucosa = 0.0f32;

        match kind {
            PelvicAnatomyKind::Neutral => {}
            PelvicAnatomyKind::Female => {
                // Smooth C2 facing fade prevents inner-thigh walls (`n ≈ ±X`) from ever being
                // pushed into each other or creating a hard cutoff step.
                let facing = smootherstep(-0.04, 0.44, n.dot(out_ax));
                if facing <= 1e-4 {
                    continue;
                }
                let ax = lx.abs();
                // Smooth C-infinity odd function across midline (`0.0` at `x == 0`),
                // mathematically preventing medial PFContract narrowing from ever crossing `x == 0`.
                let side_odd = (lx / 0.009).tanh();

                // Smooth C2 ROI envelope feathering cleanly to 0 before the posterior gluteal fold
                // (`lz < -0.058`) and inner-thigh hip creases so surrounding rigging stays pristine.
                let z_env = (1.0 - smootherstep(0.058, 0.094, lz))
                    * (1.0 - smootherstep(0.042, 0.060, -lz));
                let env = facing * (1.0 - smootherstep(0.034, 0.058, ax)) * z_env;
                if env <= 1e-4 {
                    continue;
                }
                // Cover the full sculpted vulvar/perineal transition band strictly inside `z_env`
                // (never pulling vertices across the posterior gluteal fold at `z ≈ -0.065`).
                roi_fair_w[i] = env * (1.0 - smootherstep(0.036, 0.056, ax));

                // 1. Mons pubis: soft anterior-superior fatty cushion.
                let mons = (0.0105 + 0.0016 * eng) * g2(ax, 0.036) * g2(lz - 0.056, 0.031);

                // 2. Labia majora: broad rounded folds that plump & part noticeably with
                //    engorgement, tapering smoothly medially toward the posterior commissure
                //    so they never bulge into the posterior Thigh-Pelvis shear crease in Run.
                let post_taper = 1.0 - 0.30 * smootherstep(0.002, 0.044, -lz);
                let maj_x = (0.0168 + 0.0026 * eng - 0.0020 * pf_tone)
                    * post_taper
                    * (1.0 - 0.20 * ((lz - 0.010) / 0.046).powi(2)).max(0.50);
                let maj_env = g2(lz - 0.010, 0.034) * (1.0 - smootherstep(0.024, 0.052, -lz));
                let majora = (0.0094 + 0.0046 * eng) * maj_env * g2(ax - maj_x, 0.0118);

                // 3. Labia minora: smooth C2 inner ridges that clearly swell & emerge with
                //    engorgement + perfusion, and tuck during PFContract.
                let min_x = 0.0074 + 0.0024 * eng - 0.0014 * pf_tone;
                let min_env = g2(lz - 0.008, 0.023) * (1.0 - smootherstep(0.014, 0.032, -lz));
                let minora = (0.0024 + 0.0052 * eng + 0.0020 * perf)
                    * (1.0 - 0.34 * pf_tone)
                    * min_env
                    * g2(ax - min_x, 0.0062);

                // 4. Clitoral hood & glans: subtle emergence & swelling at PeakPlateau.
                let hood = (0.0042 + 0.0026 * eng) * g2(ax, 0.0098) * g2(lz - 0.029, 0.0104);
                let glans = (0.0016 + 0.0036 * eng + 0.0012 * perf)
                    * g2(ax, 0.0058)
                    * g2(lz - 0.022, 0.0068);

                // 5. Vestibule & introitus: smooth broad U-shaped recess deepening with engorgement
                //    & compliance; during `PFContract`, a broad levator-ani hammock lifts & narrows
                //    the entire pelvic floor together without pinching the midline in DeepSquat.
                let vest_w = (0.0088 + 0.0024 * eng + 0.0010 * comp_open - 0.0006 * pf_tone)
                    .clamp(0.0082, 0.0126);
                let cleft = -(0.0046 + 0.0020 * eng) * g2(ax, vest_w) * g2(lz - 0.004, 0.026);
                let intro_depth = 0.0038 + 0.0020 * eng + 0.0010 * comp_open;
                let intro = -intro_depth * g2(ax, vest_w * 1.34) * g2(lz + 0.008, 0.0158);
                let pf_window = (1.0 - smootherstep(-0.004, 0.024, lz))
                    * (1.0 - smootherstep(0.028, 0.056, -lz));
                let pf_basin = -0.0028 * pf_tone * pf_window * g2(ax, 0.036) * g2(lz + 0.014, 0.030);

                // 6. Perineal body & posterior anal recess (both lift & tighten with PFContract).
                let perineum = (0.0012 - 0.0016 * pf_tone) * g2(ax, 0.020) * g2(lz + 0.028, 0.014);
                let anus_w = (0.0112 - 0.0005 * pf_tone).max(0.0104);
                let anus = -(0.0038 + 0.0006 * pf_tone) * g2(ax, anus_w) * g2(lz + 0.044, 0.0125);

                let shift_out = (mons
                    + majora
                    + minora
                    + hood
                    + glans
                    + cleft
                    + intro
                    + pf_basin
                    + perineum
                    + anus)
                    * env;

                // Blend sagittal surface normal with `out_ax` so folds hug curved pelvic contour
                // without ever pushing opposing inner-thigh walls laterally into each other.
                let n_sag = vec3(0.0, n.y, n.z).normalize_or(out_ax);
                let sculpt_dir = (n_sag * 0.40 + out_ax * 0.60).normalize_or(out_ax);

                // Tangential parting during engorgement (strictly inside central labial zone,
                // never pushing into the lateral thigh-pelvis shear crease) vs. smooth levator-ani
                // anterior-superior lift & medial narrowing during `PFContract`.
                let lat_env = g2(ax - 0.0105, 0.0078)
                    * g2(lz - 0.006, 0.020)
                    * (1.0 - smootherstep(0.010, 0.026, -lz))
                    * env;
                let part_x = side_odd * (0.0024 * eng - 0.0020 * pf_tone) * lat_env;
                let pf_core = pf_window * g2(ax, 0.034) * g2(lz + 0.014, 0.030) * env;
                let pf_lift_dir = (Vec3::Y * 0.94 + z_ax * 0.14).normalize();
                let pf_lift = pf_lift_dir * (0.0038 * pf_tone * pf_core * sc);

                let disp = sculpt_dir * (shift_out * sc)
                    + Vec3::X * (part_x * sc)
                    + pf_lift;
                pos[i] += disp;

                // Mucosal erythema mask responds visibly to `perfusion` and `color_shift`.
                let vulva_muc = min_env * g2(ax, 0.0108 + 0.0028 * eng);
                let glans_muc = g2(ax, 0.0062) * g2(lz - 0.022, 0.0072) * 0.88;
                let anus_muc = g2(ax, 0.0088) * g2(lz + 0.045, 0.0098) * 0.45;
                let arousal_tint = 0.52 + 0.48 * flush;
                mucosa = ((vulva_muc * 0.86 + glans_muc * (0.45 + 0.48 * eng)) * arousal_tint
                    + anus_muc)
                    * env;
            }
            PelvicAnatomyKind::Male => {
                let ax = lx.abs();
                let anus_env = 1.0 - smootherstep(0.018, 0.036, ax);
                let anus = -(0.0045 + 0.0016 * pf_tone)
                    * g2(ax, 0.0105)
                    * g2(lz + 0.044, 0.0112)
                    * anus_env;
                if anus.abs() > 1e-6 {
                    let sculpt_dir = (n * 0.55 + out_ax * 0.45).normalize_or(out_ax);
                    pos[i] += sculpt_dir * (anus * sc);
                }
                // Gentle fairing around the perineal/scrotal & shaft-base collars & posterior
                // natal cleft (never over-smoothing the sculpted coronal ridge or glans!).
                let collar_env = (1.0 - smootherstep(0.022, 0.048, ax))
                    * (1.0 - smootherstep(0.060, 0.120, (p.y - pf.y).abs()))
                    * (1.0 - smootherstep(0.045, 0.085, (p.z - pf.z).max(0.0)))
                    * (1.0 - smootherstep(0.055, 0.090, (pf.z - p.z).max(0.0)));
                let natal_env = (1.0 - smootherstep(0.016, 0.036, ax))
                    * (1.0 - smootherstep(0.115, 0.155, (p.y - pf.y).abs()))
                    * (1.0 - smootherstep(-0.015, 0.010, p.z - pf.z))
                    * (1.0 - smootherstep(0.075, 0.105, (pf.z - p.z).max(0.0)));
                let fair_m = collar_env.max(natal_env);
                if fair_m > 1e-3 {
                    roi_fair_w[i] = fair_m * 0.94;
                }
                // Directional axial glans tint strictly distal to the coronal sulcus so the
                // entire coronal ridge + glans dome + tip flushes naturally while the shaft
                // stays warm skin tone.
                let glans_tint = if let Some((gc, gr, vis)) = glans_info {
                    let d_g = p - gc;
                    let s_ax = d_g.dot(glans_ax);
                    let r_perp = (d_g - glans_ax * s_ax).length();
                    let axial_w = smootherstep(-1.12 * gr, -0.50 * gr, s_ax)
                        * (1.0 - smootherstep(2.20 * gr, 3.00 * gr, s_ax));
                    let radial_w = 1.0 - smootherstep(1.32 * gr, 1.92 * gr, r_perp);
                    let ridge_nuance = 0.90 + 0.10 * g2(s_ax + 0.42 * gr, 0.38 * gr);
                    (0.32 + 0.50 * flush) * vis * axial_w * radial_w * ridge_nuance
                } else {
                    0.0
                };
                mucosa = glans_tint + g2(ax, 0.0082) * g2(lz + 0.044, 0.0092) * 0.42 * anus_env;
            }
        }

        if mucosa > 0.01 {
            let s = mucosa.clamp(0.0, 0.92);
            mucosa_weights[i] = s;
            // Warm hemoglobin-driven erythema deepens cleanly from Rest -> Mid -> PeakPlateau.
            let warm_r = 0.07 + 0.11 * flush;
            let drop_g = 0.28 + 0.22 * flush;
            let drop_b = 0.22 + 0.17 * flush;
            colors[i] = [
                (base_col[0] * (1.0 - 0.04 * s) + warm_r * s).clamp(0.0, 1.0),
                (base_col[1] * (1.0 - drop_g * s)).clamp(0.0, 1.0),
                (base_col[2] * (1.0 - drop_b * s)).clamp(0.0, 1.0),
            ];
        }
    }

    // Curvature-adaptive Laplacian fairing eliminates knife cliffs while keeping anatomy crisp.
    match kind {
        PelvicAnatomyKind::Female => fair_pelvic_roi(pos, indices, &roi_fair_w, 8, 0.14),
        PelvicAnatomyKind::Male => fair_pelvic_roi(pos, indices, &roi_fair_w, 5, 0.14),
        PelvicAnatomyKind::Neutral => {}
    }

    mucosa_weights
}

#[cfg(test)]
mod tests {
    use crate::pelvis_qa::{evaluate_pelvis_qa, standard_pelvis_stress_poses};
    use crate::{Archetype, BaseCage, BuildOptions, GennyV5Basis, PelvicAnatomyParams};
    use foreplay_physiology::plugin::PelvicTissueDrive;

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
                failures.push(format!("{label} Rest max_dih={:.2} > {dih_limit:.1}", q0.max_dihedral_deg));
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
            assert!(q.max_dihedral_deg <= 70.0, "Male-{tag} Rest dih={:.2}", q.max_dihedral_deg);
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
        assert!(d_rest_peak > 0.004, "expected clear Female Rest->Peak shift, got {d_rest_peak}");
        assert!(d_peak_pf > 0.004, "expected clear Female Peak->PF shift, got {d_peak_pf}");
        assert!(c_rest_peak > 0.08, "expected clear Female Rest->Peak mucosa blush, got {c_rest_peak}");
    }
}
