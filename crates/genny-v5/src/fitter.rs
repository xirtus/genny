// SPDX-License-Identifier: GPL-3.0-only

//! Multi-scale Laplacian-regularized bidirectional non-rigid ICP conformer
//! fitting the CC0 all-quad [`BaseCage`] tightly onto any local `FPM1`
//! benchmark mesh while keeping the pelvic floor `40×` stiffer (never copying
//! benchmark cutout caps!) and fingers/toes crisp.

use std::collections::HashMap;
use std::path::Path;

use bevy_math::{Quat, Vec3, vec3};

use crate::cage::{BaseCage, GrownHuman, HumanBone, HumanPose, compute_poly_normals};

#[derive(Clone, Debug)]
pub struct FpmMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

impl FpmMesh {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
        if bytes.len() < 12 || &bytes[0..4] != b"FPM1" {
            return Err(format!("{} is not a valid FPM1 file", path.as_ref().display()));
        }
        let nv = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let nt = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let expected = 12 + nv * 12 + nt * 12;
        if bytes.len() != expected {
            return Err(format!("FPM1 size mismatch: got {} expected {}", bytes.len(), expected));
        }

        let mut positions = Vec::with_capacity(nv);
        let mut z_min = f32::MAX;
        for i in 0..nv {
            let o = 12 + i * 12;
            let xb = f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
            let yb = f32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap());
            let zb = f32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap());
            z_min = z_min.min(zb);
            positions.push(vec3(xb, zb, -yb));
        }
        for p in &mut positions {
            p.y -= z_min;
        }

        let t_off = 12 + nv * 12;
        let mut triangles = Vec::with_capacity(nt);
        for i in 0..nt {
            let o = t_off + i * 12;
            let a = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
            let b = u32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap());
            let c = u32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap());
            if (a as usize) < nv && (b as usize) < nv && (c as usize) < nv {
                triangles.push([a, b, c]);
            }
        }

        let mut vol6 = 0.0f64;
        for &[a, b, c] in &triangles {
            vol6 += positions[a as usize]
                .as_dvec3()
                .dot(positions[b as usize].as_dvec3().cross(positions[c as usize].as_dvec3()));
        }
        if vol6 < 0.0 {
            for t in &mut triangles {
                t.swap(1, 2);
            }
        }

        let mut normals = vec![Vec3::ZERO; nv];
        for &[a, b, c] in &triangles {
            let (pa, pb, pc) = (positions[a as usize], positions[b as usize], positions[c as usize]);
            let fn_ = (pb - pa).cross(pc - pa);
            normals[a as usize] += fn_;
            normals[b as usize] += fn_;
            normals[c as usize] += fn_;
        }
        for n in &mut normals {
            *n = n.try_normalize().unwrap_or(Vec3::Y);
        }

        Ok(Self { positions, normals, triangles })
    }

    #[must_use]
    pub fn height(&self) -> f32 {
        self.positions.iter().map(|p| p.y).fold(0.0f32, f32::max)
    }
}

struct SpatialGrid {
    cell: f32,
    buckets: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialGrid {
    fn build(pts: &[Vec3], cell: f32) -> Self {
        let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(pts.len());
        for (i, &p) in pts.iter().enumerate() {
            let k = (
                (p.x / cell).floor() as i32,
                (p.y / cell).floor() as i32,
                (p.z / cell).floor() as i32,
            );
            buckets.entry(k).or_default().push(i);
        }
        Self { cell, buckets }
    }

    fn nearest_compatible(
        &self,
        q: Vec3,
        qn: Vec3,
        pts: &[Vec3],
        nrms: &[Vec3],
        reach: f32,
        min_cos: f32,
        skip: &[bool],
    ) -> Option<(usize, Vec3)> {
        let rad_cells = (reach / self.cell).ceil() as i32;
        let bx = (q.x / self.cell).floor() as i32;
        let by = (q.y / self.cell).floor() as i32;
        let bz = (q.z / self.cell).floor() as i32;
        let mut best = None;
        let mut best_d2 = reach * reach;
        for dz in -rad_cells..=rad_cells {
            for dy in -rad_cells..=rad_cells {
                for dx in -rad_cells..=rad_cells {
                    if let Some(list) = self.buckets.get(&(bx + dx, by + dy, bz + dz)) {
                        for &j in list {
                            if skip.get(j).copied().unwrap_or(false) {
                                continue;
                            }
                            let d2 = pts[j].distance_squared(q);
                            if d2 < best_d2 && nrms[j].dot(qn) >= min_cos {
                                best_d2 = d2;
                                best = Some((j, pts[j]));
                            }
                        }
                    }
                }
            }
        }
        best
    }
}

/// Result of conforming the CC0 all-quad cage onto one local benchmark.
#[derive(Clone, Debug)]
pub struct CageFitResult {
    pub scale: f32,
    pub arm_drop_delta_rad: f32,
    pub leg_spread_delta_rad: f32,
    /// Fitted vertex positions in the benchmark's exact A-pose (for direct comparison!).
    pub fitted_posed: Vec<Vec3>,
    /// Canonical un-posed deltas added to `BaseCage::rest_positions * scale`.
    pub rest_deltas: Vec<Vec3>,
    pub align_pose: HumanPose,
}

fn measure_arm_angle(pts: &[Vec3], sh: Vec3, min_x: f32) -> f32 {
    if let Some(tip) = pts.iter().copied().filter(|v| v.x > min_x).max_by(|a, b| a.x.total_cmp(&b.x)) {
        let d = tip - sh;
        d.x.max(0.05).atan2((-d.y).max(0.05))
    } else {
        0.78
    }
}

fn measure_ankle_x(pts: &[Vec3], h: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for &p in pts {
        if p.x > 0.02 && p.y > 0.04 * h && p.y < 0.09 * h {
            sum += p.x;
            n += 1;
        }
    }
    if n > 0 { sum / n as f32 } else { 0.12 }
}

/// Fits the CC0 all-quad [`BaseCage`] onto `target` via A-pose pre-alignment
/// + 8-round multi-scale Laplacian bidirectional non-rigid ICP.
#[must_use]
pub fn fit_cage_to_mesh(cage: &BaseCage, target: &FpmMesh) -> CageFitResult {
    let h_tgt = target.height().max(1.2);
    let scale = h_tgt / cage.height.max(1.2);
    let nv = cage.rest_positions.len();

    let scaled_rest: Vec<Vec3> = cage.rest_positions.iter().map(|&p| p * scale).collect();
    let c_src = cage.crotch_y * scale;
    let crotch_tgt_raw = target
        .positions
        .iter()
        .filter(|p| p.x.abs() < 0.010 && p.y > 0.35 * h_tgt && p.y < 0.56 * h_tgt)
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    let crotch_tgt = if crotch_tgt_raw.is_finite() { crotch_tgt_raw } else { c_src };
    let warped_heads = cage.warped_heads(scale, crotch_tgt, h_tgt);

    // Measure A-pose arm drop angle & leg spread delta so limbs overlap cleanly before ICP.
    let sh_l = warped_heads[HumanBone::UpperArmL as usize];
    let hip_l = warped_heads[HumanBone::ThighL as usize];
    let a_cc0 = measure_arm_angle(&scaled_rest, sh_l, sh_l.x + 0.15);
    let a_tgt = measure_arm_angle(&target.positions, sh_l, sh_l.x + 0.15);
    // Inspect actual CC0 vs target arm/leg angles carefully:
    // On +X (left side), positive Z-rotation lifts +X toward +Y (out/up),
    // and rotates -Y toward +X (wider A-pose!).
    // So to increase arm drop angle from vertical (more outward), UpperArmL rotates +Z.
    // Wait: let's clamp conservatively & ALSO verify in debug printout!
    let arm_drop_delta_rad = (a_tgt - a_cc0).clamp(-0.65, 0.65);

    let an_cc0 = measure_ankle_x(&scaled_rest, h_tgt);
    let an_tgt = measure_ankle_x(&target.positions, h_tgt);
    let leg_len = (hip_l.y - 0.07 * scale).max(0.4);
    let leg_spread_delta_rad = ((an_tgt - an_cc0) / leg_len).atan().clamp(-0.22, 0.22);

    let mut align_pose = HumanPose::default();
    align_pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(arm_drop_delta_rad);
    align_pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(-arm_drop_delta_rad);
    align_pose.local_rot[HumanBone::ThighL as usize] = Quat::from_rotation_z(leg_spread_delta_rad);
    align_pose.local_rot[HumanBone::ThighR as usize] = Quat::from_rotation_z(-leg_spread_delta_rad);
    println!(
        "  [align] scale={:.3} crotch={:.3}->{:.3} a_cc0={:.1}deg a_tgt={:.1}deg d_arm={:.1}deg an_cc0={:.3} an_tgt={:.3} d_leg={:.1}deg",
        scale,
        c_src,
        crotch_tgt,
        a_cc0.to_degrees(),
        a_tgt.to_degrees(),
        arm_drop_delta_rad.to_degrees(),
        an_cc0,
        an_tgt,
        leg_spread_delta_rad.to_degrees(),
    );

    // Pose cage with warped skeleton heads and align torso Z onto target ribcage/waist band.
    let mut x = cage.pose_positions(&scaled_rest, &warped_heads, &align_pose);
    let mean_yz = |pts: &[Vec3], lo: f32, hi: f32| -> (f32, f32) {
        let (mut sy, mut sz, mut n) = (0.0f32, 0.0f32, 0usize);
        for &p in pts {
            if p.y > lo && p.y < hi {
                sy += p.y;
                sz += p.z;
                n += 1;
            }
        }
        if n > 0 { (sy / n as f32, sz / n as f32) } else { (0.0, 0.0) }
    };
    let (_, tgt_z) = mean_yz(&target.positions, 0.50 * h_tgt, 0.80 * h_tgt);
    let (_, src_z) = mean_yz(&x, 0.50 * h_tgt, 0.80 * h_tgt);
    let z_shift = tgt_z - src_z;
    for p in &mut x {
        p.z += z_shift;
    }
    align_pose.root_offset.z = z_shift;

    // Smooth piecewise vertical body-proportion warp matching target crotch height (`0 -> crotch_tgt -> 0.84*h`).
    let anchor_top = 0.84 * h_tgt;
    if (crotch_tgt - c_src).abs() > 0.004
        && c_src > 0.3
        && anchor_top > c_src + 0.15
        && anchor_top > crotch_tgt + 0.15
    {
        let leg_s = (crotch_tgt / c_src).clamp(0.82, 1.22);
        let torso_s = (anchor_top - crotch_tgt) / (anchor_top - c_src);
        for p in &mut x {
            if p.y <= c_src {
                p.y *= leg_s;
            } else if p.y < anchor_top {
                p.y = crotch_tgt + (p.y - c_src) * torso_s;
            }
        }
    }

    let smoothstep = |e0: f32, e1: f32, v: f32| -> f32 {
        let t = ((v - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    // 2-landmark face alignment (nose tip + chin): locks eyes, nose, lips & chin cleanly,
    // with a wide chest-to-jaw Z ramp (`0.78..0.89*h`) to avoid vertical neck shear creases.
    let find_nose = |pts: &[Vec3]| -> Option<Vec3> {
        pts.iter()
            .copied()
            .filter(|p| p.x.abs() < 0.014 && p.y > 0.87 * h_tgt && p.y < 0.96 * h_tgt)
            .max_by(|a, b| a.z.total_cmp(&b.z))
    };
    let find_chin_y = |pts: &[Vec3], nose: Vec3| -> Option<f32> {
        pts.iter()
            .filter(|p| p.x.abs() < 0.016 && p.z > nose.z - 0.042 && p.y > 0.84 * h_tgt && p.y < nose.y - 0.025)
            .map(|p| p.y)
            .fold(None, |acc: Option<f32>, y| Some(acc.map_or(y, |c| c.min(y))))
    };
    if let (Some(nt), Some(ns)) = (find_nose(&target.positions), find_nose(&x)) {
        let head_dy = (nt.y - ns.y).clamp(-0.045, 0.045);
        let head_dz = (nt.z - ns.z).clamp(-0.12, 0.12);
        let y_scale = if let (Some(ct), Some(cs)) = (find_chin_y(&target.positions, nt), find_chin_y(&x, ns)) {
            ((nt.y - ct) / (ns.y - cs).max(0.03)).clamp(0.84, 1.18)
        } else {
            1.0
        };
        for p in &mut x {
            let wy = smoothstep(0.84 * h_tgt, 0.89 * h_tgt, p.y);
            let wz = smoothstep(0.78 * h_tgt, 0.89 * h_tgt, p.y);
            let dy_local = head_dy + (p.y - ns.y) * (y_scale - 1.0);
            p.y += dy_local * wy;
            p.z += head_dz * wz;
        }
    }
    let aligned_init = x.clone();
    let aligned_nose = find_nose(&aligned_init).unwrap_or(vec3(0.0, 0.915 * h_tgt, 0.11));
    let aligned_chin_y = find_chin_y(&aligned_init, aligned_nose).unwrap_or(aligned_nose.y - 0.068 * h_tgt);

    // Build 2D front-face max-Z depth map (`6 mm` bins) to mask out interior oral-cavity
    // and eye-socket vertices in both Forward and Reverse ICP (prevents cheek dimples!).
    let neck_y = 0.862 * h_tgt;
    let bin_sz = 0.006f32;
    let mut face_max_z: HashMap<(i32, i32), f32> = HashMap::new();
    for &p in &target.positions {
        if p.y > neck_y && p.x.abs() < 0.085 && p.z > aligned_nose.z - 0.11 {
            let k = ((p.x / bin_sz).floor() as i32, (p.y / bin_sz).floor() as i32);
            face_max_z
                .entry(k)
                .and_modify(|mz| *mz = (*mz).max(p.z))
                .or_insert(p.z);
        }
    }
    let max_z_local = |px: f32, py: f32| -> f32 {
        let bx = (px / bin_sz).floor() as i32;
        let by = (py / bin_sz).floor() as i32;
        let mut best = f32::NEG_INFINITY;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(&mz) = face_max_z.get(&(bx + dx, by + dy)) {
                    best = best.max(mz);
                }
            }
        }
        best
    };

    // Build cutout-shield + interior-face-cavity skip mask!
    let tgt_pts: Vec<Vec3> = target.positions.clone();
    let tgt_nrm: Vec<Vec3> = target.normals.clone();
    let tgt_skip: Vec<bool> = tgt_pts
        .iter()
        .map(|p| {
            let in_crotch = p.x.abs() < 0.055
                && p.y > crotch_tgt - 0.028
                && p.y < crotch_tgt + 0.095
                && p.z > -0.025;
            let in_face_interior = p.y > aligned_chin_y + 0.005
                && p.y < aligned_nose.y + 0.035
                && p.x.abs() < 0.062
                && p.z > aligned_nose.z - 0.095
                && p.z < max_z_local(p.x, p.y) - 0.014;
            in_crotch || in_face_interior
        })
        .collect();
    let tgt_grid = SpatialGrid::build(&tgt_pts, 0.025);

    // Precompute rest normals on aligned head to protect eyelid/lip/nostril creases from folding!
    let init_nrms = compute_poly_normals(&aligned_init, &cage.polys);
    let hand_cut = sh_l.x + 0.34 * scale;
    let tgt_hz = find_nose(&target.positions).map_or(0.05, |n| n.z - 0.06);
    let stiff: Vec<f64> = aligned_init
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if p.x.abs() < 0.068 && p.y > crotch_tgt - 0.030 && p.y < crotch_tgt + 0.095 {
                40.0
            } else if p.x.abs() > hand_cut || p.y < 0.052 * h_tgt {
                6.0
            } else if p.y > neck_y {
                let mut s = 2.8f64;
                if p.z > tgt_hz {
                    // Smooth face stiffness ramp avoids any abrupt cheek/mouth-corner boundary step.
                    let wx = 1.0 - smoothstep(0.032, 0.065, p.x.abs());
                    let wy_lo = smoothstep(aligned_chin_y - 0.018, aligned_chin_y + 0.002, p.y);
                    let wy_hi = 1.0 - smoothstep(aligned_nose.y + 0.025, aligned_nose.y + 0.048, p.y);
                    let face_w = wx * wy_lo * wy_hi;
                    s += f64::from(face_w) * (9.0 - 2.8);

                    // Extra smooth protection across the mouth slit & lip corners.
                    let mx = 1.0 - smoothstep(0.028, 0.048, p.x.abs());
                    let my_lo = smoothstep(aligned_chin_y + 0.010, aligned_chin_y + 0.020, p.y);
                    let my_hi = 1.0 - smoothstep(aligned_nose.y - 0.020, aligned_nose.y - 0.008, p.y);
                    let mz = smoothstep(aligned_nose.z - 0.056, aligned_nose.z - 0.036, p.z);
                    s += f64::from(mx * my_lo * my_hi * mz) * 10.0;

                    if init_nrms[i].z < 0.45 && p.x.abs() < 0.055 {
                        // Keep inner eyelid/lip/nostril folds crisp & never self-folded.
                        s = s.max(14.0);
                    }
                }
                s
            } else {
                1.0
            }
        })
        .collect();

    // 8-round multi-scale Laplacian-regularized bidirectional ICP.
    let rounds = [
        (42.0f64, 0.095f32, 0.25f32),
        (24.0, 0.075, 0.32),
        (13.0, 0.058, 0.38),
        (7.0, 0.044, 0.42),
        (3.8, 0.034, 0.46),
        (2.2, 0.026, 0.48),
        (1.4, 0.022, 0.50),
        (0.9, 0.018, 0.52),
    ];

    let mut pull_sum = vec![Vec3::ZERO; nv];
    let mut pull_w = vec![0.0f64; nv];
    let mut rhs = vec![[0.0f64; 3]; nv];
    let mut x_d = vec![[0.0f64; 3]; nv];
    let mut x_next = vec![[0.0f64; 3]; nv];

    for &(lambda, reach, min_cos) in &rounds {
        let nrms = compute_poly_normals(&x, &cage.polys);
        pull_sum.fill(Vec3::ZERO);
        pull_w.fill(0.0);

        // Forward: cage -> target (tighter normal gate on face prevents eyelid/lip pinch!).
        for i in 0..nv {
            let is_face = aligned_init[i].y > neck_y && aligned_init[i].z > tgt_hz - 0.02;
            let mc = if is_face { min_cos.max(0.55) } else { min_cos };
            let rc = if is_face { reach.min(0.035) } else { reach };
            if let Some((_, tp)) = tgt_grid.nearest_compatible(x[i], nrms[i], &tgt_pts, &tgt_nrm, rc, mc, &tgt_skip) {
                pull_sum[i] += tp;
                pull_w[i] += 1.0;
            }
        }
        // Reverse: target -> cage (skip inner mouth/eyelid/nostril cavities on face!).
        let src_grid = SpatialGrid::build(&x, 0.025);
        let no_skip = vec![false; nv];
        for (j, (&tp, &tn)) in tgt_pts.iter().zip(&tgt_nrm).enumerate() {
            if tgt_skip[j] {
                continue;
            }
            let is_face = tp.y > neck_y && tp.z > tgt_hz - 0.02 && tp.x.abs() < 0.055;
            if is_face && tn.z < 0.55 {
                continue;
            }
            if tp.y > aligned_chin_y + 0.014
                && tp.y < aligned_nose.y - 0.012
                && tp.x.abs() < 0.050
                && tp.z > aligned_nose.z - 0.055
            {
                continue;
            }
            let mc = if is_face { min_cos.max(0.55) } else { min_cos };
            let rc = if is_face { reach.min(0.028) } else { reach };
            if let Some((i, _)) = src_grid.nearest_compatible(tp, tn, &x, &nrms, rc, mc, &no_skip) {
                pull_sum[i] += tp * 0.65;
                pull_w[i] += 0.65;
            }
        }

        // Assemble & solve the strictly SPD symmetric-edge-weighted Laplacian system:
        //   (W_i + sum_j k_ij) X_i - sum_j k_ij X_j = W_i T_i + sum_j k_ij (X_prev_i - X_prev_j)
        // where k_ij = lambda * 0.5 * (stiff[i] + stiff[j]) / max(deg_i, deg_j).
        // Unconditionally stable with omega = 0.90 and zero blowup!
        for i in 0..nv {
            x_d[i] = [f64::from(x[i].x), f64::from(x[i].y), f64::from(x[i].z)];
            let deg_i = cage.neighbors[i].len().max(1) as f64;
            let mut l_prev = [0.0f64; 3];
            for &nb in &cage.neighbors[i] {
                let j = nb as usize;
                let deg_j = cage.neighbors[j].len().max(1) as f64;
                let k_ij = lambda * 0.5 * (stiff[i] + stiff[j]) / deg_i.max(deg_j);
                let pnb = x[j];
                l_prev[0] += k_ij * f64::from(x[i].x - pnb.x);
                l_prev[1] += k_ij * f64::from(x[i].y - pnb.y);
                l_prev[2] += k_ij * f64::from(x[i].z - pnb.z);
            }
            rhs[i][0] = f64::from(pull_sum[i].x) + l_prev[0];
            rhs[i][1] = f64::from(pull_sum[i].y) + l_prev[1];
            rhs[i][2] = f64::from(pull_sum[i].z) + l_prev[2];
        }
        x_next.copy_from_slice(&x_d);
        for _ in 0..32 {
            for i in 0..nv {
                let deg_i = cage.neighbors[i].len().max(1) as f64;
                let mut diag = pull_w[i];
                let mut acc = rhs[i];
                for &nb in &cage.neighbors[i] {
                    let j = nb as usize;
                    let deg_j = cage.neighbors[j].len().max(1) as f64;
                    let k_ij = lambda * 0.5 * (stiff[i] + stiff[j]) / deg_i.max(deg_j);
                    diag += k_ij;
                    let xn = x_next[j];
                    acc[0] += k_ij * xn[0];
                    acc[1] += k_ij * xn[1];
                    acc[2] += k_ij * xn[2];
                }
                if diag < 1e-9 {
                    continue;
                }
                let inv = 1.0 / diag;
                let om = 0.90;
                for k in 0..3 {
                    let target_k = acc[k] * inv;
                    x_next[i][k] = x_next[i][k] * (1.0 - om) + target_k * om;
                }
            }
        }

        for i in 0..nv {
            let np = vec3(x_next[i][0] as f32, x_next[i][1] as f32, x_next[i][2] as f32);
            if np.is_finite() {
                let step = (np - x[i]).clamp_length_max(reach * 0.85);
                x[i] += step;
            }
        }
        // Enforce exact bilateral X symmetry after every round.
        let sym_copy = x.clone();
        for i in 0..nv {
            let mi = cage.mirror[i] as usize;
            let pm = sym_copy[mi];
            x[i] = 0.5 * (sym_copy[i] + vec3(-pm.x, pm.y, pm.z));
        }
    }

    // Exact inverse-LBS un-pose back into canonical rest space using `warped_heads`,
    // preserving 100% of vertical leg-length warp AND head alignment with zero pivot mismatch!
    let xf = cage.bone_xforms(&warped_heads, &align_pose);
    let mut rest_deltas = Vec::with_capacity(nv);
    for i in 0..nv {
        let ids = cage.bones[i];
        let ws = cage.weights[i];
        let mut r_blend = bevy_math::Mat3::ZERO;
        let mut t_blend = Vec3::ZERO;
        for k in 0..4 {
            if ws[k] > 0.0 {
                let (m, t) = xf[ids[k] as usize];
                r_blend += m * ws[k];
                t_blend += t * ws[k];
            }
        }
        let det = r_blend.determinant();
        let rest_c = if det.abs() > 1e-4 {
            r_blend.inverse() * (x[i] - t_blend)
        } else {
            x[i] - t_blend
        };
        rest_deltas.push(rest_c - scaled_rest[i]);
    }

    CageFitResult {
        scale,
        arm_drop_delta_rad,
        leg_spread_delta_rad,
        fitted_posed: x,
        rest_deltas,
        align_pose,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BenchmarkMetrics {
    pub chamfer_mean_mm: f32,
    pub chamfer_p95_mm: f32,
    pub front_iou: f32,
    pub side_iou: f32,
    pub vertices: usize,
    pub triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
}

fn silhouette_iou(a: &[Vec3], b: &[Vec3], side_view: bool, h: f32) -> f32 {
    const W: usize = 160;
    const H: usize = 200;
    let mut ma = vec![false; W * H];
    let mut mb = vec![false; W * H];
    let span = h * 1.1;
    let splat = |pts: &[Vec3], mask: &mut [bool]| {
        for &p in pts {
            let u = if side_view { p.z } else { p.x };
            let px = (((u / span) + 0.5) * W as f32).round() as isize;
            let py = ((1.0 - (p.y / span)) * H as f32).round() as isize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (x, y) = (px + dx, py + dy);
                    if x >= 0 && x < W as isize && y >= 0 && y < H as isize {
                        mask[y as usize * W + x as usize] = true;
                    }
                }
            }
        }
    };
    splat(a, &mut ma);
    splat(b, &mut mb);
    let mut inter = 0usize;
    let mut union = 0usize;
    for i in 0..(W * H) {
        if ma[i] && mb[i] {
            inter += 1;
        }
        if ma[i] || mb[i] {
            union += 1;
        }
    }
    if union == 0 { 0.0 } else { inter as f32 / union as f32 }
}

#[must_use]
pub fn evaluate_benchmark(grown: &GrownHuman, posed_positions: &[Vec3], target: &FpmMesh) -> BenchmarkMetrics {
    let topo = grown.topology_stats();
    let stride_g = (posed_positions.len() / 2200).max(1);
    let stride_t = (target.positions.len() / 2200).max(1);
    let g_sub: Vec<Vec3> = posed_positions.iter().step_by(stride_g).copied().collect();
    let t_sub: Vec<Vec3> = target.positions.iter().step_by(stride_t).copied().collect();

    let mut dists = Vec::with_capacity(g_sub.len() + t_sub.len());
    for &gp in &g_sub {
        let d2 = target
            .positions
            .iter()
            .step_by(2)
            .map(|&tp| tp.distance_squared(gp))
            .fold(f32::MAX, f32::min);
        dists.push(d2.sqrt() * 1000.0);
    }
    for &tp in &t_sub {
        let d2 = posed_positions
            .iter()
            .step_by(2)
            .map(|&gp| gp.distance_squared(tp))
            .fold(f32::MAX, f32::min);
        dists.push(d2.sqrt() * 1000.0);
    }
    dists.sort_by(f32::total_cmp);
    let mean = if dists.is_empty() { 0.0 } else { dists.iter().sum::<f32>() / dists.len() as f32 };
    let p95 = if dists.is_empty() {
        0.0
    } else {
        dists[((dists.len() as f32 * 0.95) as usize).min(dists.len() - 1)]
    };

    let h = target.height().max(1.2);
    BenchmarkMetrics {
        chamfer_mean_mm: mean,
        chamfer_p95_mm: p95,
        front_iou: silhouette_iou(posed_positions, &target.positions, false, h),
        side_iou: silhouette_iou(posed_positions, &target.positions, true, h),
        vertices: topo.vertices,
        triangles: topo.triangles,
        boundary_edges: topo.boundary_edges,
        non_manifold_edges: topo.non_manifold_edges,
    }
}
