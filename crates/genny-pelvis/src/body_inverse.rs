// SPDX-License-Identifier: GPL-3.0-only

//! Whole-body two-stage inverse fitting (`#[cfg(feature = "people")]`).
//!
//! * **Stage 1 (Parametric `PersonRecipe` Fit):** Estimates stature, arm-pose
//!   elevation, body mass, and key [`BodyShape`] sliders (`Waist`, `Hips`,
//!   `Bust`, `Ribcage`, `Thighs`, `ShoulderWidth`, `Buttocks`) directly from an
//!   oriented target body point cloud `(x, y, z, nx, ny, nz)` (Genny metres:
//!   `+X` left, `+Y` up, `+Z` front, feet at `y = 0`).
//! * **Stage 2 (Laplacian-Preconditioned Residual):** Applies
//!   `(I + lambda * s * L)^{-1}` point-to-plane residual displacement (Nicolet,
//!   Jacobson, Jakob — *SIGGRAPH Asia 2021*) on the MHR rest skin with **40x
//!   soft crotch Laplacian stiffness** (`CROTCH_STIFFNESS = 40.0`), `0.05`
//!   forward pull damping, and reverse-pass exclusion inside the pelvic gap so
//!   high-frequency pelvic detail is suppressed (broad thigh-gap coupling can
//!   still move the mask boundary slightly).

use std::time::Instant;

use bevy_math::Vec3;
use foreplay_anatomy::pose::{Affine, PoseSpec, skinning_matrices};
use foreplay_people::person::Person;
use foreplay_people::{BodyArea, BodyShape, PersonRecipe};

use crate::inverse_fit::{LaplacianPreconditioner, OrientedPoint, UniformSpatialHash};

/// Stiffness multiplier between the legs relative to `1.0` elsewhere, matching
/// `foreplay_people::body_wrap`'s privacy/anatomy guardrail.
pub const CROTCH_STIFFNESS: f64 = 40.0;

/// Configuration for [`fit_whole_body_inverse`].
#[derive(Clone, Debug)]
pub struct WholeBodyFitConfig {
    /// Target sex (`0.0` female .. `1.0` male).
    pub sex: f32,
    /// Target body fat fraction (`0.05..=0.50`).
    pub body_fat: f32,
    /// Deterministic recipe seed.
    pub seed: u64,
    /// Annealed Laplacian preconditioner lambdas (stiff to fine).
    pub stage2_lambdas: Vec<f64>,
    /// Residual search radius in metres.
    pub reach_m: f32,
    /// Minimum normal dot product for correspondence gating.
    pub min_normal_dot: f32,
    /// Step size per Stage 2 round.
    pub step_size: f64,
    /// Trust-region max vertex displacement per round (metres).
    pub max_step_m: f64,
    /// Maximum total residual displacement per vertex (metres).
    pub max_total_offset_m: f64,
    /// Max CG iterations per Stage 2 round.
    pub cg_max_iters: usize,
    /// Crotch stiffness multiplier (default `40.0`).
    pub crotch_stiffness: f64,
}

impl Default for WholeBodyFitConfig {
    fn default() -> Self {
        Self {
            sex: 0.0,
            body_fat: 0.24,
            seed: 42,
            stage2_lambdas: vec![20.0, 10.0, 5.0, 2.5, 1.2],
            reach_m: 0.065,
            min_normal_dot: 0.25,
            step_size: 0.72,
            max_step_m: 0.015,
            max_total_offset_m: 0.045,
            cg_max_iters: 45,
            crotch_stiffness: CROTCH_STIFFNESS,
        }
    }
}

/// Quantitative Stage 1 vs Stage 2 report for whole-body fitting.
#[derive(Clone, Debug)]
pub struct WholeBodyFitReport {
    pub height_m: f32,
    pub mass_kg: f32,
    pub detected_arm_drop_deg: f32,
    pub stage1_rmse_mm: f32,
    pub stage1_p95_mm: f32,
    pub stage1_tgt_rmse_mm: f32,
    pub stage2_rmse_mm: f32,
    pub stage2_p95_mm: f32,
    pub stage2_tgt_rmse_mm: f32,
    pub torso_mean_disp_mm: f32,
    pub crotch_vert_count: usize,
    pub crotch_mean_disp_mm: f32,
    pub crotch_max_disp_mm: f32,
    pub stage1_ms: f64,
    pub stage2_ms: f64,
}

/// Result of [`fit_whole_body_inverse`].
#[derive(Clone, Debug)]
pub struct WholeBodyFitResult {
    pub recipe: PersonRecipe,
    pub pose: PoseSpec,
    /// Per-vertex rest-space residual offsets (`person.add_rest_offsets(&offsets)`).
    pub offsets: Vec<[f32; 3]>,
    pub crotch_mask: Vec<bool>,
    pub report: WholeBodyFitReport,
}

/// Detects the target cloud's approximate arm drop below horizontal (degrees)
/// from points beyond the torso (`|x| > 0.20 * H` and `0.45 * H < y < 0.85 * H`).
fn detect_arm_drop_deg(target: &[OrientedPoint], height_m: f32) -> f32 {
    let sh_y = 0.82 * height_m;
    let sh_x = 0.105 * height_m;
    let mut sum_dx = 0.0f64;
    let mut sum_dy = 0.0f64;
    let mut cnt = 0usize;
    for p in target {
        let ax = p.pos.x.abs();
        if ax > 0.17 * height_m && ax < 0.45 * height_m && p.pos.y > 0.45 * height_m && p.pos.y < 0.86 * height_m {
            sum_dx += f64::from(ax - sh_x);
            sum_dy += f64::from(sh_y - p.pos.y);
            cnt += 1;
        }
    }
    if cnt < 20 || sum_dx.abs() < 1e-4 {
        return 0.0;
    }
    (sum_dy.atan2(sum_dx).to_degrees() as f32).clamp(0.0, 82.0)
}

fn arm_pose_from_drop(drop_deg: f32) -> PoseSpec {
    let mut pose = PoseSpec::rest();
    if drop_deg > 2.0 {
        let d = drop_deg.clamp(0.0, 82.0);
        // `rotate_sym("humerus", +Z, -d)` lowers both arms from Genny's T-pose.
        pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -d);
    }
    pose
}

/// Identifies vertices between the legs on a posed body mesh (matches
/// `foreplay_people::body_wrap`'s privacy/anatomy region).
fn between_the_legs(p: &[[f32; 3]]) -> Vec<bool> {
    let h = p.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
    let mut crotch: Option<[f32; 3]> = None;
    for &v in p {
        if v[0].abs() < 0.012
            && v[1] > 0.30 * h
            && v[1] < 0.70 * h
            && crotch.is_none_or(|c| v[1] < c[1])
        {
            crotch = Some(v);
        }
    }
    let Some(c) = crotch else {
        return vec![false; p.len()];
    };
    p.iter()
        .map(|v| {
            let (dx, dy) = (v[0] / 0.075, (v[1] - (c[1] + 0.03)) / 0.075);
            dx * dx + dy * dy < 1.0 && v[2] > c[2] - 0.02
        })
        .collect()
}

/// Computes welded area-weighted vertex normals for an indexed triangle mesh.
fn mesh_normals(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    for &[i0, i1, i2] in tris {
        let a = Vec3::from_array(pos[i0 as usize]);
        let b = Vec3::from_array(pos[i1 as usize]);
        let c = Vec3::from_array(pos[i2 as usize]);
        let fn_ = (b - a).cross(c - a);
        acc[i0 as usize] += fn_;
        acc[i1 as usize] += fn_;
        acc[i2 as usize] += fn_;
    }
    for n in &mut acc {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }
    acc
}

/// Measures torso horizontal band extents (width X, depth Z) around a height
/// fraction `frac * H`.
fn band_extents(pts: &[Vec3], height_m: f32, frac: f32, half_band: f32, x_cap: f32) -> (f32, f32) {
    let y0 = (frac - half_band) * height_m;
    let y1 = (frac + half_band) * height_m;
    let mut xs = Vec::new();
    let mut zs = Vec::new();
    for p in pts {
        if p.y >= y0 && p.y <= y1 && p.x.abs() <= x_cap {
            xs.push(p.x.abs());
            zs.push(p.z);
        }
    }
    if xs.len() < 8 {
        return (0.0, 0.0);
    }
    xs.sort_by(f32::total_cmp);
    zs.sort_by(f32::total_cmp);
    let q = |v: &[f32], f: f32| v[((v.len() - 1) as f32 * f).round() as usize];
    (2.0 * q(&xs, 0.96), q(&zs, 0.97) - q(&zs, 0.03))
}

fn invert_linear_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

/// Rotates a vector delta from posed space back into rest space using the
/// vertex's blended LBS linear part `sum_k w_k * M_k`.
fn unpose_delta(delta: [f64; 3], bones: [u32; 4], weights: [f32; 4], mats: &[Affine]) -> [f32; 3] {
    let mut lin = [[0.0f64; 3]; 3];
    let mut wsum = 0.0f64;
    for k in 0..4 {
        let w = f64::from(weights[k]);
        if w <= 0.0 {
            continue;
        }
        let Some(m) = mats.get(bones[k] as usize) else {
            continue;
        };
        wsum += w;
        for r in 0..3 {
            for c in 0..3 {
                lin[r][c] += w * f64::from(m[r][c]);
            }
        }
    }
    if wsum > 1e-6 && (wsum - 1.0).abs() > 1e-4 {
        let inv = 1.0 / wsum;
        for row in &mut lin {
            for v in row {
                *v *= inv;
            }
        }
    }
    if let Some(inv_m) = invert_linear_3x3(lin) {
        [
            (inv_m[0][0] * delta[0] + inv_m[0][1] * delta[1] + inv_m[0][2] * delta[2]) as f32,
            (inv_m[1][0] * delta[0] + inv_m[1][1] * delta[1] + inv_m[1][2] * delta[2]) as f32,
            (inv_m[2][0] * delta[0] + inv_m[2][1] * delta[1] + inv_m[2][2] * delta[2]) as f32,
        ]
    } else {
        [delta[0] as f32, delta[1] as f32, delta[2] as f32]
    }
}

fn measure_cloud_error(
    posed_pos: &[[f32; 3]],
    target: &[OrientedPoint],
    tgt_hash: &UniformSpatialHash,
    max_r: f32,
) -> (f32, f32, f32) {
    let mut d_st = Vec::with_capacity(posed_pos.len());
    for &p in posed_pos {
        if let Some((_, d)) = tgt_hash.nearest_any(Vec3::from_array(p), max_r) {
            d_st.push(d * 1000.0);
        }
    }
    let src_pts: Vec<OrientedPoint> = posed_pos
        .iter()
        .map(|&p| OrientedPoint::new(Vec3::from_array(p), Vec3::Y))
        .collect();
    let src_hash = UniformSpatialHash::build(src_pts, 0.05);
    let mut d_ts = Vec::with_capacity(target.len());
    for tp in target {
        if let Some((_, d)) = src_hash.nearest_any(tp.pos, max_r) {
            d_ts.push(d * 1000.0);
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
    let p95 = if d_st.is_empty() {
        0.0
    } else {
        d_st[((d_st.len() - 1) as f32 * 0.95).round() as usize]
    };
    (s_rmse, p95, t_rmse)
}

/// Runs two-stage whole-body inverse fitting against an oriented body point
/// cloud (`+X` left, `+Y` up, `+Z` front, feet at `y = 0`, metres).
pub fn fit_whole_body_inverse(
    target: &[OrientedPoint],
    cfg: &WholeBodyFitConfig,
) -> Result<WholeBodyFitResult, String> {
    if target.is_empty() {
        return Err("target body point cloud is empty".to_string());
    }
    let t1 = Instant::now();
    let ymin = target.iter().map(|p| p.pos.y).fold(f32::MAX, f32::min);
    let ymax = target.iter().map(|p| p.pos.y).fold(f32::MIN, f32::max);
    let height_m = (ymax - ymin).clamp(1.25, 2.35);
    let tgt_pts: Vec<Vec3> = target.iter().map(|p| p.pos).collect();

    // Detect A-pose arm drop so Genny's T-pose aligns cleanly with the target.
    let drop_deg = detect_arm_drop_deg(target, height_m);
    let pose = arm_pose_from_drop(drop_deg);

    // Stage 1: Estimate mass from hip/waist band extents, then refine key sliders.
    let (_, t_hip_d) = band_extents(&tgt_pts, height_m, 0.52, 0.025, 0.25);
    let (t_hip_w, _) = band_extents(&tgt_pts, height_m, 0.52, 0.025, 0.25);
    let (t_waist_w, t_waist_d) = band_extents(&tgt_pts, height_m, 0.62, 0.025, 0.20);
    let (t_chest_w, t_chest_d) = band_extents(&tgt_pts, height_m, 0.72, 0.025, 0.22);

    let est_bmi = 19.5f32
        + ((t_hip_w + t_waist_w) / height_m - 0.34).clamp(-0.08, 0.14) * 55.0
        + ((t_hip_d + t_waist_d) / height_m - 0.24).clamp(-0.06, 0.14) * 45.0;
    let mut mass_kg = (est_bmi * height_m * height_m).clamp(44.0, 125.0);

    let mut body_shape = BodyShape::default();
    let make_recipe = |mass: f32, shape: BodyShape| -> PersonRecipe {
        let mut r = if cfg.sex < 0.5 {
            PersonRecipe::woman(cfg.seed, height_m, mass)
        } else {
            PersonRecipe::man(cfg.seed, height_m, mass)
        };
        r.sex = cfg.sex.clamp(0.0, 1.0);
        r.body_fat = cfg.body_fat.clamp(0.06, 0.45);
        r.body = shape;
        r
    };

    // Quick 2-pass band-ratio calibration for mass and torso sliders.
    for _ in 0..2 {
        let recipe = make_recipe(mass_kg, body_shape);
        let person = Person::new(&recipe).map_err(|e| format!("Person::new failed: {e}"))?;
        let mats = skinning_matrices(&person.anatomy, &pose)
            .map_err(|e| format!("skinning_matrices failed: {e:?}"))?;
        let posed = person.skin(&mats);
        let src_pts: Vec<Vec3> = posed.iter().map(|&p| Vec3::from_array(p)).collect();

        let (s_hip_w, s_hip_d) = band_extents(&src_pts, height_m, 0.52, 0.025, 0.25);
        let (s_waist_w, s_waist_d) = band_extents(&src_pts, height_m, 0.62, 0.025, 0.20);
        let (s_chest_w, s_chest_d) = band_extents(&src_pts, height_m, 0.72, 0.025, 0.22);

        if s_waist_w > 0.05 && t_waist_w > 0.05 {
            let ratio = ((t_waist_w / s_waist_w) * (t_waist_d.max(0.05) / s_waist_d.max(0.05))).sqrt();
            body_shape.set(
                BodyArea::Waist,
                (body_shape.get(BodyArea::Waist) + (ratio - 1.0) * 6.0).clamp(-2.8, 2.8),
            );
        }
        if s_hip_w > 0.05 && t_hip_w > 0.05 {
            let ratio = ((t_hip_w / s_hip_w) * (t_hip_d.max(0.05) / s_hip_d.max(0.05))).sqrt();
            body_shape.set(
                BodyArea::Hips,
                (body_shape.get(BodyArea::Hips) + (ratio - 1.0) * 6.0).clamp(-2.8, 2.8),
            );
            mass_kg = (mass_kg * (0.65 + 0.35 * ratio)).clamp(44.0, 125.0);
        }
        if s_chest_w > 0.05 && t_chest_w > 0.05 {
            let ratio_d = t_chest_d.max(0.05) / s_chest_d.max(0.05);
            body_shape.set(
                BodyArea::Bust,
                (body_shape.get(BodyArea::Bust) + (ratio_d - 1.0) * 5.0).clamp(-2.5, 2.5),
            );
            let ratio_w = t_chest_w / s_chest_w;
            body_shape.set(
                BodyArea::Ribcage,
                (body_shape.get(BodyArea::Ribcage) + (ratio_w - 1.0) * 5.0).clamp(-2.5, 2.5),
            );
        }
    }

    let recipe = make_recipe(mass_kg, body_shape);
    let person = Person::new(&recipe).map_err(|e| format!("Person::new failed: {e}"))?;
    let mats = skinning_matrices(&person.anatomy, &pose)
        .map_err(|e| format!("skinning_matrices failed: {e:?}"))?;
    let mut posed_pos = person.skin(&mats);
    let n_verts = posed_pos.len();
    let stage1_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let tgt_hash = UniformSpatialHash::build(target.to_vec(), cfg.reach_m.max(0.05));
    let (s1_rmse, s1_p95, s1_tgt_rmse) =
        measure_cloud_error(&posed_pos, target, &tgt_hash, cfg.reach_m * 3.0);

    // Stage 2: Laplacian-preconditioned point-to-plane residual with 40x crotch stiffness.
    let t2 = Instant::now();
    let crotch_mask = between_the_legs(&posed_pos);
    let stiffness: Vec<f64> = crotch_mask
        .iter()
        .map(|&is_c| if is_c { cfg.crotch_stiffness } else { 1.0 })
        .collect();
    let faces_vec: Vec<Vec<u32>> = person
        .body
        .triangles
        .iter()
        .map(|t| vec![t[0], t[1], t[2]])
        .collect();
    let pinned = vec![false; n_verts];
    let pre = LaplacianPreconditioner::from_faces(n_verts, &faces_vec, pinned, None);

    // Compute crotch centroid to exclude target points inside the pelvic gap during reverse pass.
    let mut crotch_center = Vec3::ZERO;
    let mut crotch_cnt = 0usize;
    for (i, &is_c) in crotch_mask.iter().enumerate() {
        if is_c {
            crotch_center += Vec3::from_array(posed_pos[i]);
            crotch_cnt += 1;
        }
    }
    if crotch_cnt > 0 {
        crotch_center /= crotch_cnt as f32;
    }
    let tgt_non_crotch: Vec<OrientedPoint> = target
        .iter()
        .copied()
        .filter(|tp| {
            if crotch_cnt == 0 {
                return true;
            }
            let dx = tp.pos.x / 0.080;
            let dy = (tp.pos.y - (crotch_center.y + 0.02)) / 0.085;
            !(dx * dx + dy * dy < 1.0 && tp.pos.z > crotch_center.z - 0.04)
        })
        .collect();

    let mut posed_delta = vec![[0.0f64; 3]; n_verts];
    let base_posed = posed_pos.clone();

    for &lam in &cfg.stage2_lambdas {
        let normals = mesh_normals(&posed_pos, &person.body.triangles);
        let mut grad = vec![[0.0f64; 3]; n_verts];
        let mut cnt = vec![0.0f64; n_verts];

        // Forward pass (src -> tgt), damped heavily inside crotch zone.
        for i in 0..n_verts {
            let p = Vec3::from_array(posed_pos[i]);
            if let Some((idx, _)) =
                tgt_hash.nearest_compatible(p, normals[i], cfg.reach_m, cfg.min_normal_dot)
            {
                let tp = target[idx];
                let rx = f64::from(p.x - tp.pos.x);
                let ry = f64::from(p.y - tp.pos.y);
                let rz = f64::from(p.z - tp.pos.z);
                let nx = f64::from(tp.normal.x);
                let ny = f64::from(tp.normal.y);
                let nz = f64::from(tp.normal.z);
                let rn = rx * nx + ry * ny + rz * nz;
                // Hybrid point-to-plane (0.7) + point-to-point (0.3).
                let w = if crotch_mask[i] { 0.05 } else { 1.0 };
                grad[i][0] += w * (0.3 * rx + 0.7 * rn * nx);
                grad[i][1] += w * (0.3 * ry + 0.7 * rn * ny);
                grad[i][2] += w * (0.3 * rz + 0.7 * rn * nz);
                cnt[i] += w;
            }
        }

        // Reverse pass (tgt -> src, excluding crotch scan points).
        let src_oriented: Vec<OrientedPoint> = posed_pos
            .iter()
            .zip(&normals)
            .map(|(&p, &n)| OrientedPoint::new(Vec3::from_array(p), n))
            .collect();
        let src_hash = UniformSpatialHash::build(src_oriented, cfg.reach_m.max(0.05));
        for tp in &tgt_non_crotch {
            if let Some((i, _)) =
                src_hash.nearest_compatible(tp.pos, tp.normal, cfg.reach_m, cfg.min_normal_dot)
            {
                if crotch_mask[i] {
                    continue;
                }
                let p = posed_pos[i];
                let rx = f64::from(p[0] - tp.pos.x);
                let ry = f64::from(p[1] - tp.pos.y);
                let rz = f64::from(p[2] - tp.pos.z);
                let nx = f64::from(tp.normal.x);
                let ny = f64::from(tp.normal.y);
                let nz = f64::from(tp.normal.z);
                let rn = rx * nx + ry * ny + rz * nz;
                let w = 0.55;
                grad[i][0] += w * (0.3 * rx + 0.7 * rn * nx);
                grad[i][1] += w * (0.3 * ry + 0.7 * rn * ny);
                grad[i][2] += w * (0.3 * rz + 0.7 * rn * nz);
                cnt[i] += w;
            }
        }

        for i in 0..n_verts {
            if cnt[i] > 1.0 {
                let inv = 1.0 / cnt[i];
                grad[i][0] *= inv;
                grad[i][1] *= inv;
                grad[i][2] *= inv;
            }
        }

        // Preconditioned solve: (I + lambda * diag_stiffness * L)^{-1} grad.
        let step_d = pre.solve(lam, &grad, Some(&stiffness), cfg.cg_max_iters, 1e-5);

        for i in 0..n_verts {
            let mut dx = -cfg.step_size * step_d[i][0];
            let mut dy = -cfg.step_size * step_d[i][1];
            let mut dz = -cfg.step_size * step_d[i][2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if len > cfg.max_step_m {
                let s = cfg.max_step_m / len;
                dx *= s;
                dy *= s;
                dz *= s;
            }
            let mut nx = posed_delta[i][0] + dx;
            let mut ny = posed_delta[i][1] + dy;
            let mut nz = posed_delta[i][2] + dz;
            let tlen = (nx * nx + ny * ny + nz * nz).sqrt();
            if tlen > cfg.max_total_offset_m {
                let s = cfg.max_total_offset_m / tlen;
                nx *= s;
                ny *= s;
                nz *= s;
            }
            posed_delta[i] = [nx, ny, nz];
            posed_pos[i] = [
                base_posed[i][0] + nx as f32,
                base_posed[i][1] + ny as f32,
                base_posed[i][2] + nz as f32,
            ];
        }
    }
    let stage2_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let (s2_rmse, s2_p95, s2_tgt_rmse) =
        measure_cloud_error(&posed_pos, target, &tgt_hash, cfg.reach_m * 3.0);

    // Measure displacement stats (verify crotch stays smooth relative to torso).
    let mut torso_sum = 0.0f64;
    let mut torso_cnt = 0usize;
    let mut crotch_sum = 0.0f64;
    let mut crotch_max = 0.0f64;
    let mut crotch_used = 0usize;
    for i in 0..n_verts {
        let d = (posed_delta[i][0] * posed_delta[i][0]
            + posed_delta[i][1] * posed_delta[i][1]
            + posed_delta[i][2] * posed_delta[i][2])
            .sqrt()
            * 1000.0;
        if crotch_mask[i] {
            crotch_sum += d;
            crotch_max = crotch_max.max(d);
            crotch_used += 1;
        } else if base_posed[i][1] > 0.50 * height_m && base_posed[i][1] < 0.80 * height_m {
            torso_sum += d;
            torso_cnt += 1;
        }
    }

    // Un-pose residuals back to Genny rest space via vertex LBS linear inverse.
    let offsets: Vec<[f32; 3]> = (0..n_verts)
        .map(|i| unpose_delta(posed_delta[i], person.body.bones[i], person.body.weights[i], &mats))
        .collect();

    Ok(WholeBodyFitResult {
        recipe,
        pose,
        offsets,
        crotch_mask,
        report: WholeBodyFitReport {
            height_m,
            mass_kg: person.mass_kg,
            detected_arm_drop_deg: drop_deg,
            stage1_rmse_mm: s1_rmse,
            stage1_p95_mm: s1_p95,
            stage1_tgt_rmse_mm: s1_tgt_rmse,
            stage2_rmse_mm: s2_rmse,
            stage2_p95_mm: s2_p95,
            stage2_tgt_rmse_mm: s2_tgt_rmse,
            torso_mean_disp_mm: if torso_cnt > 0 {
                (torso_sum / torso_cnt as f64) as f32
            } else {
                0.0
            },
            crotch_vert_count: crotch_used,
            crotch_mean_disp_mm: if crotch_used > 0 {
                (crotch_sum / crotch_used as f64) as f32
            } else {
                0.0
            },
            crotch_max_disp_mm: crotch_max as f32,
            stage1_ms,
            stage2_ms,
        },
    })
}
