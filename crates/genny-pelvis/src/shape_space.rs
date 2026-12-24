// SPDX-License-Identifier: GPL-3.0-only

//! Clean-room low-dimensional PCA shape space over fitted pelvic control cages.
//!
//! Stores only a mean cage topology, orthonormal principal displacement modes,
//! and low-dimensional scalar preset coordinates (`Mean`, `VickyCalibrated`,
//! `MandyCalibrated`, `NicoleCalibrated`) — zero reference mesh vertices,
//! textures, or images.

use bevy_math::Vec3;
use foreplay_physiology::plugin::PelvicTissueDrive;

use crate::anchors::PelvicAnchorFrame;
use crate::bus::AnatomyBusPrediction;
use crate::cage_provider::SubdCageSurfaceProvider;
use crate::subd::ControlCage;
use crate::surface::{PelvicParameters, PelvicSurfaceOutput, PelvicSurfaceProvider};

/// Named calibrated presets in the low-dimensional pelvic shape space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PelvisPreset {
    Mean,
    VickyCalibrated,
    MandyCalibrated,
    NicoleCalibrated,
}

/// Low-dimensional PCA/SVD morphable model over a shared [`ControlCage`]
/// topology (`X(c) = mean + sum_k c[k] * modes[k]`).
#[derive(Clone, Debug, PartialEq)]
pub struct PelvisShapeSpace {
    pub base_cage: ControlCage,
    pub mean_vertices: Vec<Vec3>,
    /// Orthonormal unit-length mode vectors in `R^{3 * N_cage}`.
    pub modes: Vec<Vec<Vec3>>,
    /// Standard deviation (singular value / sqrt(n-1)) of each mode.
    pub mode_stds: Vec<f32>,
    /// Low-dimensional coordinates for `(label, coords)`.
    pub presets: Vec<(&'static str, Vec<f32>)>,
}

/// Exact symmetric Jacobi eigendecomposition for a small `k x k` matrix
/// (used for `k <= 8` Gram matrix PCA — zero external crate bloat).
fn jacobi_eigen_symmetric(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if n <= 1 {
        let evals = a.into_iter().enumerate().map(|(i, r)| r[i]).collect();
        return (evals, v);
    }

    for _ in 0..80 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i][j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for k in 0..n {
            if k == p || k == q {
                continue;
            }
            let akp = a[k][p];
            let akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[p][k] = a[k][p];
            a[k][q] = s * akp + c * akq;
            a[q][k] = a[k][q];
        }
        for row in &mut v {
            let vkp = row[p];
            let vkq = row[q];
            row[p] = c * vkp - s * vkq;
            row[q] = s * vkp + c * vkq;
        }
    }

    let evals: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    // Columns of `v` are eigenvectors.
    let mut evecs = vec![vec![0.0f64; n]; n];
    for col in 0..n {
        for row in 0..n {
            evecs[col][row] = v[row][col];
        }
    }
    (evals, evecs)
}

impl PelvisShapeSpace {
    /// Fits an exact PCA shape space via Gram-matrix SVD over `samples` sharing
    /// the same control-cage topology (`max_modes` keeps top principal axes).
    pub fn from_cages(
        samples: &[(&'static str, &ControlCage)],
        max_modes: usize,
    ) -> Result<Self, String> {
        let m = samples.len();
        if m == 0 {
            return Err("cannot build PelvisShapeSpace from zero cages".to_string());
        }
        let base_cage = samples[0].1.clone();
        let n_verts = base_cage.vertices.len();
        for &(name, c) in samples.iter().skip(1) {
            if c.vertices.len() != n_verts {
                return Err(format!(
                    "cage '{name}' has {} vertices, expected {n_verts}",
                    c.vertices.len()
                ));
            }
        }

        // Mean vertices in f64.
        let mut mean64 = vec![[0.0f64; 3]; n_verts];
        for &(_, c) in samples {
            for (i, p) in c.vertices.iter().enumerate() {
                mean64[i][0] += f64::from(p.x);
                mean64[i][1] += f64::from(p.y);
                mean64[i][2] += f64::from(p.z);
            }
        }
        let inv_m = 1.0 / m as f64;
        for p in &mut mean64 {
            p[0] *= inv_m;
            p[1] *= inv_m;
            p[2] *= inv_m;
        }
        let mean_vertices: Vec<Vec3> = mean64
            .iter()
            .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
            .collect();

        // Centered residuals D (m x 3N).
        let centered: Vec<Vec<[f64; 3]>> = samples
            .iter()
            .map(|&(_, c)| {
                c.vertices
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        [
                            f64::from(p.x) - mean64[i][0],
                            f64::from(p.y) - mean64[i][1],
                            f64::from(p.z) - mean64[i][2],
                        ]
                    })
                    .collect()
            })
            .collect();

        // Gram matrix G = D D^T (m x m).
        let mut gram = vec![vec![0.0f64; m]; m];
        for i in 0..m {
            for j in i..m {
                let mut dot = 0.0f64;
                for v in 0..n_verts {
                    dot += centered[i][v][0] * centered[j][v][0]
                        + centered[i][v][1] * centered[j][v][1]
                        + centered[i][v][2] * centered[j][v][2];
                }
                gram[i][j] = dot;
                gram[j][i] = dot;
            }
        }

        let (evals, evecs) = jacobi_eigen_symmetric(gram);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));

        let mut modes = Vec::new();
        let mut mode_stds = Vec::new();
        let dof = (m.saturating_sub(1)).max(1) as f64;
        for idx in order {
            if modes.len() >= max_modes {
                break;
            }
            let lam = evals[idx];
            if lam <= 1e-12 {
                continue;
            }
            let norm_inv = 1.0 / lam.sqrt();
            let ev = &evecs[idx];
            let mut mode = vec![Vec3::ZERO; n_verts];
            for v in 0..n_verts {
                let mut mx = 0.0f64;
                let mut my = 0.0f64;
                let mut mz = 0.0f64;
                for s in 0..m {
                    mx += ev[s] * centered[s][v][0];
                    my += ev[s] * centered[s][v][1];
                    mz += ev[s] * centered[s][v][2];
                }
                mode[v] = Vec3::new(
                    (mx * norm_inv) as f32,
                    (my * norm_inv) as f32,
                    (mz * norm_inv) as f32,
                );
            }
            modes.push(mode);
            mode_stds.push((lam / dof).sqrt() as f32);
        }

        // Project each sample onto the orthonormal basis.
        let mut presets = Vec::with_capacity(m);
        for (si, &(name, _)) in samples.iter().enumerate() {
            let mut coords = Vec::with_capacity(modes.len());
            for mode in &modes {
                let mut c = 0.0f64;
                for v in 0..n_verts {
                    c += centered[si][v][0] * f64::from(mode[v].x)
                        + centered[si][v][1] * f64::from(mode[v].y)
                        + centered[si][v][2] * f64::from(mode[v].z);
                }
                coords.push(c as f32);
            }
            presets.push((name, coords));
        }

        Ok(Self {
            base_cage,
            mean_vertices,
            modes,
            mode_stds,
            presets,
        })
    }

    /// Evaluates `mean + sum_k coords[k] * modes[k]` into a concrete [`ControlCage`].
    #[must_use]
    pub fn evaluate_cage(&self, coords: &[f32]) -> ControlCage {
        let mut cage = self.base_cage.clone();
        cage.vertices.clone_from(&self.mean_vertices);
        for (k, mode) in self.modes.iter().enumerate() {
            let w = coords.get(k).copied().unwrap_or(0.0);
            if !w.is_finite() || w == 0.0 {
                continue;
            }
            for (v, &dv) in cage.vertices.iter_mut().zip(mode) {
                *v += dv * w;
            }
        }
        cage
    }

    /// Evaluates a named preset label (or mean cage if absent).
    #[must_use]
    pub fn preset_coords(&self, label: &str) -> Vec<f32> {
        self.presets
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(label))
            .map(|(_, c)| c.clone())
            .unwrap_or_else(|| vec![0.0; self.modes.len()])
    }

    /// Evaluates a compact Rust summary report (no raw mesh dump, safe to log).
    #[must_use]
    pub fn summary(&self) -> String {
        let mut out = format!(
            "PelvisShapeSpace: verts={} faces={} modes={}\n",
            self.mean_vertices.len(),
            self.base_cage.faces.len(),
            self.modes.len()
        );
        for (k, sd) in self.mode_stds.iter().enumerate() {
            out.push_str(&format!("  mode[{k}] std={sd:.6}\n"));
        }
        for (name, c) in &self.presets {
            out.push_str(&format!("  preset '{name}': {c:?}\n"));
        }
        out
    }

    /// Exports compact derived PCA basis JSON (only low-dim derived floats,
    /// zero raw reference mesh/UV/texture bytes).
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!(
            "  \"vertex_count\": {},\n  \"face_count\": {},\n  \"mode_count\": {},\n",
            self.mean_vertices.len(),
            self.base_cage.faces.len(),
            self.modes.len()
        ));
        s.push_str("  \"mode_stds\": [");
        for (i, sd) in self.mode_stds.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("{sd:.6}"));
        }
        s.push_str("],\n  \"presets\": {\n");
        for (pi, (name, coords)) in self.presets.iter().enumerate() {
            if pi > 0 {
                s.push_str(",\n");
            }
            s.push_str(&format!("    \"{name}\": ["));
            for (ci, c) in coords.iter().enumerate() {
                if ci > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!("{c:.6}"));
            }
            s.push(']');
        }
        s.push_str("\n  }\n}\n");
        s
    }

    /// Computes reconstruction RMSE in mm against a target cage using `coords`.
    #[must_use]
    pub fn reconstruction_rmse_mm(&self, cage: &ControlCage, coords: &[f32], scale_m: f32) -> f32 {
        let pred = self.evaluate_cage(coords);
        if pred.vertices.is_empty() || pred.vertices.len() != cage.vertices.len() {
            return 0.0;
        }
        let sum2: f64 = pred
            .vertices
            .iter()
            .zip(&cage.vertices)
            .map(|(a, b)| f64::from(a.distance_squared(*b)))
            .sum();
        ((sum2 / pred.vertices.len() as f64).sqrt() * f64::from(scale_m) * 1000.0) as f32
    }
}

/// Opt-in [`PelvicSurfaceProvider`] backed by a [`PelvisShapeSpace`] and
/// coordinates, composing directly into [`SubdCageSurfaceProvider`] so
/// `PelvicParameters`, `PelvicTissueDrive`, and optional `/rig/biped/anatomy`
/// bus predictions stay C2 smooth.
#[derive(Clone, Debug, PartialEq)]
pub struct PelvisMorphableProvider {
    shape_space: PelvisShapeSpace,
    coords: Vec<f32>,
    subd_levels: u8,
}

impl PelvisMorphableProvider {
    /// Creates a morphable provider from `shape_space` and PCA `coords`.
    #[must_use]
    pub fn new(shape_space: PelvisShapeSpace, coords: Vec<f32>, subd_levels: u8) -> Self {
        Self {
            shape_space,
            coords,
            subd_levels: subd_levels.min(4),
        }
    }

    /// Creates a morphable provider positioned at a named [`PelvisPreset`].
    #[must_use]
    pub fn from_preset(
        shape_space: PelvisShapeSpace,
        preset: PelvisPreset,
        subd_levels: u8,
    ) -> Self {
        let coords = match preset {
            PelvisPreset::Mean => vec![0.0; shape_space.modes.len()],
            PelvisPreset::VickyCalibrated => shape_space.preset_coords("vicky"),
            PelvisPreset::MandyCalibrated => shape_space.preset_coords("mandy"),
            PelvisPreset::NicoleCalibrated => shape_space.preset_coords("nicole"),
        };
        Self::new(shape_space, coords, subd_levels)
    }

    /// Sets the active shape-space coordinates (clamped safely to finite floats).
    pub fn set_coords(&mut self, coords: Vec<f32>) {
        self.coords = coords
            .into_iter()
            .map(|c| if c.is_finite() { c } else { 0.0 })
            .collect();
    }

    /// Returns the underlying [`SubdCageSurfaceProvider`] at the current coords.
    #[must_use]
    pub fn active_cage_provider(&self) -> SubdCageSurfaceProvider {
        SubdCageSurfaceProvider::new(self.shape_space.evaluate_cage(&self.coords), self.subd_levels)
    }

    /// Builds the pelvic surface with optional isolated `/rig/biped/anatomy`
    /// bus modulation.
    #[must_use]
    pub fn build_with_anatomy_bus(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
        bus_prediction: Option<&AnatomyBusPrediction>,
    ) -> PelvicSurfaceOutput {
        self.active_cage_provider()
            .build_with_anatomy_bus(anchors, params, drive, bus_prediction)
    }
}

impl PelvicSurfaceProvider for PelvisMorphableProvider {
    fn id(&self) -> &'static str {
        "genny.pelvis.morphable_pca"
    }

    fn build(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> PelvicSurfaceOutput {
        self.build_with_anatomy_bus(anchors, params, drive, None)
    }
}
