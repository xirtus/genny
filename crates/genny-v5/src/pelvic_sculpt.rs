// SPDX-License-Identifier: GPL-3.0-only

//! Native whole-mesh pelvic extrusion (Male) and watertight anatomical
//! sculpting (Female/Male) directly on the unified `genny-v5` body mesh.
//!
//! Zero patching, zero cutout seams, `wt = (0, 0)`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::cage::{HumanBone, PelvicAnatomyKind, PelvicAnatomyParams};

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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
    let start = bnd_edges[0].0;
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
        for &phi in &phis {
            let (sp, cp) = phi.sin_cos();
            let sp2 = sp * sp;
            let p = c + u * (rx * cp) + v * (ry * sp - raphe * sp * sp2);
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
    let eng = drive.sanitized().engorgement;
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

    let mut glans_info = None;
    if shaft_faces.len() == 2 {
        let root_pts: Vec<Vec3> = shaft_faces
            .iter()
            .flat_map(|&fi| polys[fi].iter().map(|&vi| verts[vi as usize]))
            .collect();
        let root_c = root_pts.iter().copied().sum::<Vec3>() / root_pts.len() as f32;
        let len = (0.128 + 0.062 * eng) * ap.length_scale * sc;
        let r_base = (0.0275 + 0.0065 * eng) * ap.girth_scale * sc;
        let hang = ap.hang_drop;
        let fs = (ap.foreskin * (1.0 - 0.75 * eng)).clamp(0.0, 1.0);

        let p0 = root_c;
        let p1 = root_c + vec3(0.0, (-0.16 + 0.44 * eng) * len, (0.38 + 0.14 * eng) * len);
        let p2 = root_c + vec3(0.0, (-0.64 * hang + 1.04 * eng) * len, (0.42 + 0.48 * eng) * len);
        let p3 = root_c + vec3(0.0, (-1.04 * hang + 1.48 * eng) * len, (0.32 + 0.76 * eng) * len);
        let bezier = |t: f32| -> (Vec3, Vec3) {
            let u = 1.0 - t;
            let pos = p0 * (u * u * u) + p1 * (3.0 * u * u * t) + p2 * (3.0 * u * t * t) + p3 * (t * t * t);
            let tan = (p1 - p0) * (3.0 * u * u)
                + (p2 - p1) * (6.0 * u * t)
                + (p3 - p2) * (3.0 * t * t);
            (pos, tan.normalize_or(vec3(0.0, -0.7, 0.7)))
        };

        let exposed: [(f32, f32, f32); 9] = [
            (0.05, 1.24, 1.18),
            (0.20, 1.04, 1.02),
            (0.38, 1.01, 1.00),
            (0.54, 0.99, 0.98),
            (0.66, 0.96, 0.96),
            (0.73, 0.88, 0.89),
            (0.80, 1.18, 1.15),
            (0.90, 0.96, 0.94),
            (0.97, 0.54, 0.52),
        ];
        let intact: [(f32, f32, f32); 9] = [
            (0.05, 1.24, 1.18),
            (0.20, 1.05, 1.03),
            (0.38, 1.03, 1.02),
            (0.54, 1.03, 1.02),
            (0.66, 1.04, 1.03),
            (0.75, 1.06, 1.05),
            (0.85, 1.05, 1.04),
            (0.94, 0.84, 0.82),
            (1.00, 0.42, 0.40),
        ];
        let mut rings = Vec::with_capacity(exposed.len());
        for (&(t0, rx0, ry0), &(t1, rx1, ry1)) in exposed.iter().zip(&intact) {
            let t = t0 + (t1 - t0) * fs;
            let rx_m = rx0 + (rx1 - rx0) * fs;
            let ry_m = ry0 + (ry1 - ry0) * fs;
            let (c, tan) = bezier(t);
            let u_ax = Vec3::X;
            let v_ax = tan.cross(u_ax).normalize_or(Vec3::Z);
            rings.push((c, u_ax, v_ax, r_base * rx_m, r_base * ry_m, 0.0));
        }
        let (tip_p, tip_t) = bezier(1.0);
        let cap_center = tip_p + tip_t * ((0.004 + 0.006 * fs) * sc);
        glans_info = Some((bezier(0.88).0, r_base * 1.45, 1.0 - 0.88 * fs));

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
        let scro_pts: Vec<Vec3> = scro_faces
            .iter()
            .flat_map(|&fi| polys[fi].iter().map(|&vi| verts[vi as usize]))
            .collect();
        let scro_c = scro_pts.iter().copied().sum::<Vec3>() / scro_pts.len() as f32;
        let ss = ap.scrotum_scale;
        let drop = (0.072 - 0.014 * eng) * ss * sc;
        let z_fwd = 0.022 * sc;
        let u_ax = Vec3::X;
        let v_ax = Vec3::Z;
        let rings = [
            (scro_c + vec3(0.0, -0.16 * drop, 0.45 * z_fwd), u_ax, v_ax, 0.032 * ss * sc, 0.027 * ss * sc, 0.002 * ss * sc),
            (scro_c + vec3(0.0, -0.44 * drop, 0.90 * z_fwd), u_ax, v_ax, 0.041 * ss * sc, 0.033 * ss * sc, 0.004 * ss * sc),
            (scro_c + vec3(0.0, -0.76 * drop, 1.00 * z_fwd), u_ax, v_ax, 0.039 * ss * sc, 0.031 * ss * sc, 0.005 * ss * sc),
            (scro_c + vec3(0.0, -0.95 * drop, 0.80 * z_fwd), u_ax, v_ax, 0.024 * ss * sc, 0.019 * ss * sc, 0.003 * ss * sc),
        ];
        let cap_center = scro_c + vec3(0.0, -1.03 * drop, 0.72 * z_fwd);
        extrude_quad_island(verts, polys, bones, weights, uvs, &scro_faces, &rings, cap_center);
    }

    glans_info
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
    let _ = indices;
    let mut mucosa_weights = vec![0.0f32; pos.len()];
    if kind == PelvicAnatomyKind::Neutral {
        return mucosa_weights;
    }
    let d = drive.sanitized();
    let eng = d.engorgement;
    let perf = d.perfusion;
    let out_ax = vec3(0.0, -0.82, 0.57).normalize();
    let z_ax = vec3(0.0, 0.57, 0.82).normalize();
    let g2 = |u: f32, s: f32| (-(u * u) / (2.0 * s * s).max(1e-6)).exp();

    for i in 0..pos.len() {
        let p = pos[i];
        let rel = p - pf;
        if rel.x.abs() > 0.072 * sc || rel.y.abs() > 0.14 * sc || rel.z.abs() > 0.18 * sc {
            continue;
        }
        let n = normals[i];
        let lx = rel.x / sc;
        let lz = rel.dot(z_ax) / sc;
        let mut shift_out = 0.0f32;
        let mut mucosa = 0.0f32;

        match kind {
            PelvicAnatomyKind::Neutral => {}
            PelvicAnatomyKind::Female => {
                if n.dot(out_ax) < -0.25 && rel.z < 0.02 * sc {
                    continue;
                }
                let ax = lx.abs();
                let mons = 0.014 * g2(ax, 0.032) * g2(lz - 0.056, 0.028);
                let maj_curve = 0.0155 * (1.0 - 0.25 * ((lz - 0.008) / 0.042).powi(2)).max(0.4);
                let maj_env = g2(lz - 0.006, 0.034);
                let majora = (0.016 + 0.003 * eng) * maj_env * g2(ax - maj_curve, 0.0092);
                let min_env = g2(lz - 0.006, 0.022);
                let minora = (0.010 + 0.0035 * eng + 0.0015 * perf) * min_env * g2(ax - 0.0050, 0.0032);
                let hood = (0.0085 + 0.0022 * eng) * g2(ax, 0.0065) * g2(lz - 0.027, 0.0072);
                let glans = (0.0045 + 0.0018 * eng) * g2(ax, 0.0028) * g2(lz - 0.022, 0.0035);
                let cleft = -0.016 * g2(ax, 0.0032) * g2(lz - 0.002, 0.026);
                let intro = -0.012 * g2(ax, 0.0045) * g2(lz + 0.009, 0.0085);
                let anus = -0.010 * g2(ax, 0.0062) * g2(lz + 0.044, 0.0068);
                let env = (1.0 - smoothstep(0.038, 0.062, ax))
                    * (1.0 - smoothstep(0.056, 0.092, lz.abs()));
                shift_out = (mons + majora + minora + hood + glans + cleft + intro + anus) * env;
                mucosa = ((min_env * g2(ax, 0.009) * 0.85)
                    + g2(ax, 0.007) * g2(lz + 0.044, 0.008) * 0.50)
                    * env;
            }
            PelvicAnatomyKind::Male => {
                let ax = lx.abs();
                let anus_env = 1.0 - smoothstep(0.015, 0.030, ax);
                let anus = -0.009 * g2(ax, 0.0065) * g2(lz + 0.044, 0.0070) * anus_env;
                shift_out = anus;
                let glans_tint = if let Some((gc, gr, vis)) = glans_info {
                    0.42 * vis * g2(p.distance(gc), gr)
                } else {
                    0.0
                };
                mucosa = glans_tint + g2(ax, 0.007) * g2(lz + 0.044, 0.008) * 0.45 * anus_env;
            }
        }

        if shift_out.abs() > 1e-6 {
            pos[i] += out_ax * (shift_out * sc);
        }
        if mucosa > 0.01 {
            let s = mucosa.clamp(0.0, 0.88);
            mucosa_weights[i] = s;
            colors[i] = [
                (base_col[0] * (1.0 - 0.05 * s) + 0.09 * s).clamp(0.0, 1.0),
                (base_col[1] * (1.0 - 0.34 * s)).clamp(0.0, 1.0),
                (base_col[2] * (1.0 - 0.26 * s)).clamp(0.0, 1.0),
            ];
        }
    }
    mucosa_weights
}
