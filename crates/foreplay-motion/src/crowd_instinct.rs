// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room 8-wide SoA quantized crowd inference (`QuantizedMlp8` +
//! [`CrowdInstinctBank`]).
//!
//! Designed for 120 Hz multi-species crowds (1,024+ heterogeneous agents) with:
//! - Per-row symmetric `i8` weight quantization (4× smaller L1/L2 footprint).
//! - 4×8 blocked SoA micro-kernel (zero `unsafe` code in this module, zero external crates)
//!   that loads each 8-agent input column once per 4 output rows and broadcasts
//!   each `i8` weight across all 8 lanes for NEON/AVX auto-vectorization.
//! - Strict [`RigClass`] isolation via per-species model buckets: agents of one
//!   species can never be evaluated through another species' weights.
//! - LOD cadence staggering (`HeroLod0` every tick, `MidLod1` 2-frame stagger,
//!   `CrowdLod2` 4-frame stagger) with zero steady-state heap allocations.

#![forbid(unsafe_code)]

use crate::face_dynamics::FaceMicroLife;
use crate::face_instinct::{
    DEFAULT_FACE_TAU_S, FACE_CONTEXT_DIM, FACE_HIDDEN_DIM, FACE_MUSCLE_CHANNELS, FaceContext,
    FaceInstinct, FaceMuscleState,
};
use crate::instinct::Instinct;
use crate::rig_instinct::{RigClass, RigError, RigInstinct};

/// Hidden-layer nonlinearity supported by [`QuantizedMlp8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    Tanh,
}

impl Activation {
    #[inline(always)]
    fn apply(self, x: f32) -> f32 {
        match self {
            Self::Silu => x / (1.0 + (-x).exp()),
            Self::Tanh => x.tanh(),
        }
    }
}

/// One per-row `i8`-quantized fully-connected layer packed for 4×8 SoA GEMM.
///
/// Weights for output rows `o..o+4` are interleaved by input index as
/// `[o/4][in_dim][4]` so the 4×8 micro-kernel streams sequentially from L1.
/// Trailing `out_dim % 4` rows follow in plain row-major layout.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedLayer8 {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Per-row `i8`-quantized weights (4-row blocked then tail row-major).
    pub weights_i8: Vec<i8>,
    /// Per-row dequantization scale (`max_abs / 127.0`).
    pub row_scales: Vec<f32>,
    /// Per-row additive bias in `f32`.
    pub biases: Vec<f32>,
    /// Optional hidden activation (`None` for linear output layers).
    pub activation: Option<Activation>,
}

impl QuantizedLayer8 {
    /// Quantizes a row-major `[out_dim][in_dim]` `f32` matrix into `i8` per row
    /// and packs it into 4-row blocked order for [`Self::eval_batch8`].
    #[must_use]
    pub fn from_row_major_f32(
        in_dim: usize,
        out_dim: usize,
        weights: &[f32],
        biases: &[f32],
        activation: Option<Activation>,
    ) -> Self {
        let mut q_row_major = vec![0i8; out_dim.saturating_mul(in_dim)];
        let mut row_scales = vec![0.0f32; out_dim];
        let mut out_biases = vec![0.0f32; out_dim];

        for o in 0..out_dim {
            let b = biases.get(o).copied().unwrap_or(0.0);
            out_biases[o] = if b.is_finite() { b } else { 0.0 };
            let start = o.saturating_mul(in_dim);
            let end = start.saturating_add(in_dim);
            let Some(src) = weights.get(start..end) else {
                continue;
            };
            let max_abs = src
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .map(f32::abs)
                .fold(0.0f32, f32::max);
            if max_abs <= 0.0 {
                continue;
            }
            let scale = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            row_scales[o] = scale;
            let dst = &mut q_row_major[start..end];
            for (d, &w) in dst.iter_mut().zip(src.iter()) {
                let wf = if w.is_finite() { w } else { 0.0 };
                *d = (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }

        // Pack full 4-row blocks as [block][in_dim][4], then tail row-major.
        let mut packed = Vec::with_capacity(q_row_major.len());
        let full_blocks = out_dim / 4;
        for blk in 0..full_blocks {
            let r0 = blk * 4;
            for i in 0..in_dim {
                packed.push(q_row_major[r0 * in_dim + i]);
                packed.push(q_row_major[(r0 + 1) * in_dim + i]);
                packed.push(q_row_major[(r0 + 2) * in_dim + i]);
                packed.push(q_row_major[(r0 + 3) * in_dim + i]);
            }
        }
        let tail_start = full_blocks * 4;
        if tail_start < out_dim {
            packed.extend_from_slice(&q_row_major[tail_start * in_dim..]);
        }

        Self {
            in_dim,
            out_dim,
            weights_i8: packed,
            row_scales,
            biases: out_biases,
            activation,
        }
    }

    /// Evaluates one 8-agent SoA panel: `input[in_dim][8] -> output[out_dim][8]`.
    ///
    /// Performs zero heap allocations. Safe when slices are at least `in_dim`
    /// and `out_dim` long; returns immediately if malformed.
    pub fn eval_batch8(&self, input: &[[f32; 8]], output: &mut [[f32; 8]]) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        if in_dim == 0
            || out_dim == 0
            || input.len() < in_dim
            || output.len() < out_dim
            || self.row_scales.len() < out_dim
            || self.biases.len() < out_dim
            || self.weights_i8.len() < out_dim.saturating_mul(in_dim)
        {
            return;
        }
        let inp = &input[..in_dim];
        let full_blocks = out_dim / 4;
        let block_stride = in_dim * 4;
        let act = self.activation;

        for blk in 0..full_blocks {
            let o = blk * 4;
            let w_blk = &self.weights_i8[blk * block_stride..(blk + 1) * block_stride];
            let mut a0 = [0.0f32; 8];
            let mut a1 = [0.0f32; 8];
            let mut a2 = [0.0f32; 8];
            let mut a3 = [0.0f32; 8];

            for (x, w4) in inp.iter().zip(w_blk.chunks_exact(4)) {
                let w0 = f32::from(w4[0]);
                let w1 = f32::from(w4[1]);
                let w2 = f32::from(w4[2]);
                let w3 = f32::from(w4[3]);
                for lane in 0..8 {
                    let xl = x[lane];
                    a0[lane] = w0.mul_add(xl, a0[lane]);
                    a1[lane] = w1.mul_add(xl, a1[lane]);
                    a2[lane] = w2.mul_add(xl, a2[lane]);
                    a3[lane] = w3.mul_add(xl, a3[lane]);
                }
            }

            let s0 = self.row_scales[o];
            let s1 = self.row_scales[o + 1];
            let s2 = self.row_scales[o + 2];
            let s3 = self.row_scales[o + 3];
            let b0 = self.biases[o];
            let b1 = self.biases[o + 1];
            let b2 = self.biases[o + 2];
            let b3 = self.biases[o + 3];

            let out_rows = &mut output[o..o + 4];
            match act {
                Some(a) => {
                    for lane in 0..8 {
                        out_rows[0][lane] = a.apply(b0 + a0[lane] * s0);
                        out_rows[1][lane] = a.apply(b1 + a1[lane] * s1);
                        out_rows[2][lane] = a.apply(b2 + a2[lane] * s2);
                        out_rows[3][lane] = a.apply(b3 + a3[lane] * s3);
                    }
                }
                None => {
                    for lane in 0..8 {
                        out_rows[0][lane] = b0 + a0[lane] * s0;
                        out_rows[1][lane] = b1 + a1[lane] * s1;
                        out_rows[2][lane] = b2 + a2[lane] * s2;
                        out_rows[3][lane] = b3 + a3[lane] * s3;
                    }
                }
            }
        }

        // Tail rows (0..=3) in plain row-major layout.
        let tail_start = full_blocks * 4;
        let tail_base = full_blocks * block_stride;
        for t in 0..(out_dim - tail_start) {
            let o = tail_start + t;
            let row = &self.weights_i8[tail_base + t * in_dim..tail_base + (t + 1) * in_dim];
            let mut acc = [0.0f32; 8];
            for (x, &wq) in inp.iter().zip(row.iter()) {
                let wf = f32::from(wq);
                for lane in 0..8 {
                    acc[lane] = wf.mul_add(x[lane], acc[lane]);
                }
            }
            let s = self.row_scales[o];
            let b = self.biases[o];
            let dst = &mut output[o];
            match act {
                Some(a) => {
                    for lane in 0..8 {
                        dst[lane] = a.apply(b + acc[lane] * s);
                    }
                }
                None => {
                    for lane in 0..8 {
                        dst[lane] = b + acc[lane] * s;
                    }
                }
            }
        }
    }

    /// Evaluates one scalar vector through this layer (used for unit verification).
    pub fn eval_single(&self, input: &[f32], output: &mut [f32]) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        if in_dim == 0 || out_dim == 0 || input.len() < in_dim || output.len() < out_dim {
            return;
        }
        let inp = &input[..in_dim];
        let full_blocks = out_dim / 4;
        let block_stride = in_dim * 4;
        let act = self.activation;

        for blk in 0..full_blocks {
            let o = blk * 4;
            let w_blk = &self.weights_i8[blk * block_stride..(blk + 1) * block_stride];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (&xl, w4) in inp.iter().zip(w_blk.chunks_exact(4)) {
                a0 += f32::from(w4[0]) * xl;
                a1 += f32::from(w4[1]) * xl;
                a2 += f32::from(w4[2]) * xl;
                a3 += f32::from(w4[3]) * xl;
            }
            let vals = [
                self.biases[o] + a0 * self.row_scales[o],
                self.biases[o + 1] + a1 * self.row_scales[o + 1],
                self.biases[o + 2] + a2 * self.row_scales[o + 2],
                self.biases[o + 3] + a3 * self.row_scales[o + 3],
            ];
            match act {
                Some(a) => {
                    for k in 0..4 {
                        output[o + k] = a.apply(vals[k]);
                    }
                }
                None => {
                    output[o..o + 4].copy_from_slice(&vals);
                }
            }
        }

        let tail_start = full_blocks * 4;
        let tail_base = full_blocks * block_stride;
        for t in 0..(out_dim - tail_start) {
            let o = tail_start + t;
            let row = &self.weights_i8[tail_base + t * in_dim..tail_base + (t + 1) * in_dim];
            let mut acc = 0.0f32;
            for (&xl, &wq) in inp.iter().zip(row.iter()) {
                acc += f32::from(wq) * xl;
            }
            let v = self.biases[o] + acc * self.row_scales[o];
            output[o] = match act {
                Some(a) => a.apply(v),
                None => v,
            };
        }
    }
}

/// Complete per-row `i8`-quantized MLP with fused input normalization and
/// 8-wide SoA batched execution.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedMlp8 {
    pub in_mean: Vec<f32>,
    pub in_scale: Vec<f32>,
    pub layers: Vec<QuantizedLayer8>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub max_hidden_dim: usize,
}

impl QuantizedMlp8 {
    /// Quantizes an `FPINST01` humanoid body [`Instinct`] (SiLU hidden layers).
    #[must_use]
    pub fn from_instinct(net: &Instinct) -> Self {
        let mut layers = Vec::with_capacity(net.layers.len());
        let last = net.layers.len().saturating_sub(1);
        let mut max_hidden_dim = 0usize;
        for (l, (w, b)) in net.layers.iter().enumerate() {
            let in_dim = net.sizes.get(l).copied().unwrap_or(0);
            let out_dim = net.sizes.get(l + 1).copied().unwrap_or(b.len());
            let act = if l == last { None } else { Some(Activation::Silu) };
            if l != last {
                max_hidden_dim = max_hidden_dim.max(out_dim);
            }
            layers.push(QuantizedLayer8::from_row_major_f32(
                in_dim, out_dim, w, b, act,
            ));
        }
        let in_dim = net.mean.len();
        let out_dim = layers.last().map_or(0, |l| l.out_dim);
        Self {
            in_mean: net.mean.to_vec(),
            in_scale: net.scale.to_vec(),
            layers,
            in_dim,
            out_dim,
            max_hidden_dim,
        }
    }

    /// Quantizes an `FPINST02` species [`RigInstinct`] (SiLU hidden layers).
    #[must_use]
    pub fn from_rig_instinct(rig: &RigInstinct) -> Self {
        let mut layers = Vec::with_capacity(rig.layers.len());
        let last = rig.layers.len().saturating_sub(1);
        let mut max_hidden_dim = 0usize;
        for (l, (w, b)) in rig.layers.iter().enumerate() {
            let in_dim = rig.sizes.get(l).copied().unwrap_or(0);
            let out_dim = rig.sizes.get(l + 1).copied().unwrap_or(b.len());
            let act = if l == last { None } else { Some(Activation::Silu) };
            if l != last {
                max_hidden_dim = max_hidden_dim.max(out_dim);
            }
            layers.push(QuantizedLayer8::from_row_major_f32(
                in_dim, out_dim, w, b, act,
            ));
        }
        let in_dim = rig.mean.len();
        let out_dim = layers.last().map_or(0, |l| l.out_dim);
        Self {
            in_mean: rig.mean.clone(),
            in_scale: rig.scale.clone(),
            layers,
            in_dim,
            out_dim,
            max_hidden_dim,
        }
    }

    /// Quantizes an `FPFACE01` [`FaceInstinct`] (`16 -> 48 (tanh) -> 65`).
    #[must_use]
    pub fn from_face_instinct(face: &FaceInstinct) -> Self {
        let in_scale: Vec<f32> = face
            .in_std
            .iter()
            .map(|&s| 1.0 / s.max(1e-6))
            .collect();
        let l0 = QuantizedLayer8::from_row_major_f32(
            FACE_CONTEXT_DIM,
            FACE_HIDDEN_DIM,
            &face.w1,
            &face.b1,
            Some(Activation::Tanh),
        );
        let l1 = QuantizedLayer8::from_row_major_f32(
            FACE_HIDDEN_DIM,
            FACE_MUSCLE_CHANNELS,
            &face.w2,
            &face.b2,
            None,
        );
        Self {
            in_mean: face.in_mean.to_vec(),
            in_scale,
            layers: vec![l0, l1],
            in_dim: FACE_CONTEXT_DIM,
            out_dim: FACE_MUSCLE_CHANNELS,
            max_hidden_dim: FACE_HIDDEN_DIM,
        }
    }

    /// Total quantized weight storage in bytes (`i8` weights only, 4× leaner than `f32`).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.weights_i8.len()).sum()
    }

    /// Normalizes raw `input_soa` in-place using `(x - mean) * scale`.
    #[inline]
    pub fn normalize_batch8(&self, input_soa: &mut [[f32; 8]]) {
        let n = self.in_dim.min(input_soa.len());
        for i in 0..n {
            let m = self.in_mean[i];
            let s = self.in_scale[i];
            let row = &mut input_soa[i];
            for lane in 0..8 {
                row[lane] = (row[lane] - m) * s;
            }
        }
    }

    /// Evaluates an already-normalized 8-agent SoA batch into `out_soa` with
    /// zero heap allocations.
    pub fn eval_batch8(
        &self,
        input_soa: &[[f32; 8]],
        hidden_a: &mut [[f32; 8]],
        hidden_b: &mut [[f32; 8]],
        out_soa: &mut [[f32; 8]],
    ) {
        let count = self.layers.len();
        if count == 0 {
            return;
        }
        if count == 1 {
            self.layers[0].eval_batch8(input_soa, out_soa);
            return;
        }
        self.layers[0].eval_batch8(input_soa, hidden_a);
        let mut use_a_as_src = true;
        for layer in &self.layers[1..count - 1] {
            if use_a_as_src {
                layer.eval_batch8(hidden_a, hidden_b);
            } else {
                layer.eval_batch8(hidden_b, hidden_a);
            }
            use_a_as_src = !use_a_as_src;
        }
        if use_a_as_src {
            self.layers[count - 1].eval_batch8(hidden_a, out_soa);
        } else {
            self.layers[count - 1].eval_batch8(hidden_b, out_soa);
        }
    }

    /// Evaluates a single raw (unnormalized) vector for accuracy verification.
    pub fn eval_single(
        &self,
        input: &[f32],
        norm_buf: &mut [f32],
        hidden_a: &mut [f32],
        hidden_b: &mut [f32],
        out: &mut [f32],
    ) -> usize {
        if self.layers.is_empty()
            || norm_buf.len() < self.in_dim
            || out.len() < self.out_dim
        {
            return 0;
        }
        for i in 0..self.in_dim {
            let v = input.get(i).copied().unwrap_or(0.0);
            norm_buf[i] = (v - self.in_mean[i]) * self.in_scale[i];
        }
        let count = self.layers.len();
        if count == 1 {
            self.layers[0].eval_single(&norm_buf[..self.in_dim], out);
            return self.out_dim;
        }
        self.layers[0].eval_single(&norm_buf[..self.in_dim], hidden_a);
        let mut use_a = true;
        for layer in &self.layers[1..count - 1] {
            if use_a {
                layer.eval_single(hidden_a, hidden_b);
            } else {
                layer.eval_single(hidden_b, hidden_a);
            }
            use_a = !use_a;
        }
        if use_a {
            self.layers[count - 1].eval_single(hidden_a, out);
        } else {
            self.layers[count - 1].eval_single(hidden_b, out);
        }
        self.out_dim
    }
}

/// Simulation cadence tier for crowd instinct scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CrowdLod {
    /// Updated every tick (120 Hz).
    HeroLod0,
    /// Updated every 2nd tick, staggered by `agent_idx & 1`.
    MidLod1,
    /// Updated every 4th tick, staggered by `agent_idx & 3`.
    CrowdLod2,
}

impl CrowdLod {
    /// Returns `true` when `agent_idx` is due for evaluation on `frame`.
    #[inline]
    #[must_use]
    pub const fn is_due(self, agent_idx: usize, frame: u64) -> bool {
        match self {
            Self::HeroLod0 => true,
            Self::MidLod1 => (agent_idx & 1) == (frame as usize & 1),
            Self::CrowdLod2 => (agent_idx & 3) == (frame as usize & 3),
        }
    }

    #[inline]
    #[must_use]
    pub const fn stride(self) -> f32 {
        match self {
            Self::HeroLod0 => 1.0,
            Self::MidLod1 => 2.0,
            Self::CrowdLod2 => 4.0,
        }
    }
}

/// Per-tick telemetry returned by [`CrowdInstinctBank::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrowdStepStats {
    pub frame: u64,
    pub total_agents: usize,
    pub body_evaluated: usize,
    pub face_evaluated: usize,
}

const REST_HEART_BPM: f32 = 64.0;
const MIN_HEART_BPM: f32 = 45.0;
const MAX_HEART_BPM: f32 = 200.0;
const REST_BREATH_DEPTH: f32 = 0.22;
const MIN_BREATH_DEPTH: f32 = 0.15;
const REST_CORE_TEMP_C: f32 = 37.0;
const MIN_CORE_TEMP_C: f32 = 34.0;
const MAX_CORE_TEMP_C: f32 = 41.5;
const REST_SPO2: f32 = 0.985;
const MIN_SPO2: f32 = 0.85;
const MAX_SPO2: f32 = 0.995;
const FATIGUE_BUILD_RATE: f32 = 0.015;
const FATIGUE_REC_RATE: f32 = 0.003;

#[inline(always)]
fn clean_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn clean_phase(v: f32) -> f32 {
    if !v.is_finite() {
        0.0
    } else if (0.0..1.0).contains(&v) {
        v
    } else {
        v.rem_euclid(1.0)
    }
}

#[derive(Clone, Copy)]
struct VitalsCoeffs {
    dt: f32,
    k_hr_up: f32,
    k_hr_dn: f32,
    k_bd: f32,
    k_temp_up: f32,
    k_temp_dn: f32,
    k_flush: f32,
    k_sweat_up: f32,
    k_sweat_dn: f32,
    k_spo2: f32,
}

impl VitalsCoeffs {
    #[inline]
    fn new(dt_s: f32) -> Self {
        let dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s.min(10.0)
        } else {
            0.0
        };
        if dt == 0.0 {
            return Self {
                dt: 0.0,
                k_hr_up: 0.0,
                k_hr_dn: 0.0,
                k_bd: 0.0,
                k_temp_up: 0.0,
                k_temp_dn: 0.0,
                k_flush: 0.0,
                k_sweat_up: 0.0,
                k_sweat_dn: 0.0,
                k_spo2: 0.0,
            };
        }
        Self {
            dt,
            k_hr_up: (1.0 - (-dt / 6.0).exp()).clamp(0.0, 1.0),
            k_hr_dn: (1.0 - (-dt / 18.0).exp()).clamp(0.0, 1.0),
            k_bd: (1.0 - (-dt / 3.5).exp()).clamp(0.0, 1.0),
            k_temp_up: (1.0 - (-dt / 180.0).exp()).clamp(0.0, 1.0),
            k_temp_dn: (1.0 - (-dt / 240.0).exp()).clamp(0.0, 1.0),
            k_flush: (1.0 - (-dt / 8.0).exp()).clamp(0.0, 1.0),
            k_sweat_up: (1.0 - (-dt / 45.0).exp()).clamp(0.0, 1.0),
            k_sweat_dn: (1.0 - (-dt / 90.0).exp()).clamp(0.0, 1.0),
            k_spo2: (1.0 - (-dt / 10.0).exp()).clamp(0.0, 1.0),
        }
    }
}

#[derive(Clone, Copy)]
struct VitalStepOut {
    effort: f32,
    fear: f32,
    arousal: f32,
    heart_norm: f32,
    breath_phase: f32,
    breath_depth: f32,
    fatigue: f32,
    sp_o2: f32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_vital_lane(
    c: VitalsCoeffs,
    effort: &mut f32,
    fear: &mut f32,
    arousal: &mut f32,
    heart_bpm: &mut f32,
    breath_phase: &mut f32,
    breath_depth: &mut f32,
    fatigue: &mut f32,
    core_temp_c: &mut f32,
    dermal_flush: &mut f32,
    dermal_sweat: &mut f32,
    sp_o2: &mut f32,
) -> VitalStepOut {
    let eff = clean_clamp(*effort, 0.0, 1.0, 0.0);
    let fr = clean_clamp(*fear, 0.0, 1.0, 0.0);
    let aro = clean_clamp(*arousal, 0.0, 1.0, 0.0);
    let hr = clean_clamp(*heart_bpm, MIN_HEART_BPM, MAX_HEART_BPM, REST_HEART_BPM);
    let bphase = clean_phase(*breath_phase);
    let bdepth = clean_clamp(*breath_depth, MIN_BREATH_DEPTH, 1.0, REST_BREATH_DEPTH);
    let fat = clean_clamp(*fatigue, 0.0, 1.0, 0.0);
    let temp = clean_clamp(*core_temp_c, MIN_CORE_TEMP_C, MAX_CORE_TEMP_C, REST_CORE_TEMP_C);
    let flush = clean_clamp(*dermal_flush, 0.0, 1.0, 0.0);
    let sweat = clean_clamp(*dermal_sweat, 0.0, 1.0, 0.0);
    let o2 = clean_clamp(*sp_o2, MIN_SPO2, MAX_SPO2, REST_SPO2);

    // Heitsman-inspired continuous reserve/recovery fatigue balance.
    let thermal_drag = (temp - 37.5).max(0.0) * 0.25 + (0.95 - o2).max(0.0) * 4.0;
    let fat_build = FATIGUE_BUILD_RATE * eff * (1.0 - fat) * (1.0 + thermal_drag);
    let fat_rec = FATIGUE_REC_RATE * (1.0 - 0.85 * eff) * fat;
    let fat_next = (fat + (fat_build - fat_rec) * c.dt).clamp(0.0, 1.0);

    // Sympathetic/vagal heart rate tracking effort + fear + arousal + thermal drift.
    let hr_drive = (eff * 0.80 + fr * 0.38 + aro * 0.30 + fat_next * 0.22).clamp(0.0, 1.0);
    let hr_target = (REST_HEART_BPM + 126.0 * hr_drive + (temp - REST_CORE_TEMP_C).max(0.0) * 8.0)
        .clamp(MIN_HEART_BPM, MAX_HEART_BPM);
    let k_hr = if hr_target >= hr { c.k_hr_up } else { c.k_hr_dn };
    let hr_next = (hr + (hr_target - hr) * k_hr).clamp(MIN_HEART_BPM, MAX_HEART_BPM);
    let hr_norm = ((hr_next - 60.0) / 135.0).clamp(0.0, 1.0);

    // Respiratory cadence (12..45 breaths/min) and depth.
    let breath_drive = (0.75 * eff + 0.40 * fr + 0.25 * aro + 0.45 * fat_next).clamp(0.0, 1.0);
    let breath_hz = 0.20 + 0.55 * breath_drive;
    let mut bphase_next = bphase + breath_hz * c.dt;
    if bphase_next >= 1.0 {
        bphase_next -= bphase_next.floor();
    }
    let bd_drive = (0.65 * eff + 0.35 * fat_next + 0.25 * fr + 0.20 * aro).clamp(0.0, 1.0);
    let bd_target = (REST_BREATH_DEPTH + (1.0 - REST_BREATH_DEPTH) * bd_drive)
        .clamp(MIN_BREATH_DEPTH, 1.0);
    let bdepth_next = (bdepth + (bd_target - bdepth) * c.k_bd).clamp(MIN_BREATH_DEPTH, 1.0);

    // Core thermal loop with evaporative sweat damping.
    let temp_target = (REST_CORE_TEMP_C + 2.2 * eff + 0.45 * fat_next + 0.15 * fr - 0.35 * sweat)
        .clamp(36.0, 40.5);
    let k_temp = if temp_target >= temp {
        c.k_temp_up
    } else {
        c.k_temp_dn
    };
    let temp_next = (temp + (temp_target - temp) * k_temp).clamp(MIN_CORE_TEMP_C, MAX_CORE_TEMP_C);

    // Dermal perfusion flush and sweat response.
    let heat_load = ((temp_next - 36.9) / 2.2).clamp(0.0, 1.0);
    let flush_target = (0.55 * heat_load + 0.45 * hr_norm + 0.30 * aro + 0.20 * fr).clamp(0.0, 1.0);
    let flush_next = (flush + (flush_target - flush) * c.k_flush).clamp(0.0, 1.0);

    let sweat_target = (0.75 * heat_load + 0.45 * eff + 0.20 * fr).clamp(0.0, 1.0);
    let k_sweat = if sweat_target >= sweat {
        c.k_sweat_up
    } else {
        c.k_sweat_dn
    };
    let sweat_next = (sweat + (sweat_target - sweat) * k_sweat).clamp(0.0, 1.0);

    // Arterial oxygen saturation (dips slightly under heavy fatigue/effort/shallow fear breathing).
    let o2_target = (REST_SPO2
        - 0.055 * eff * (0.4 + 0.6 * fat_next)
        - 0.025 * fat_next
        - 0.015 * fr * (1.0 - bdepth_next))
        .clamp(0.86, MAX_SPO2);
    let o2_next = (o2 + (o2_target - o2) * c.k_spo2).clamp(MIN_SPO2, MAX_SPO2);

    *effort = eff;
    *fear = fr;
    *arousal = aro;
    *heart_bpm = hr_next;
    *breath_phase = bphase_next;
    *breath_depth = bdepth_next;
    *fatigue = fat_next;
    *core_temp_c = temp_next;
    *dermal_flush = flush_next;
    *dermal_sweat = sweat_next;
    *sp_o2 = o2_next;

    VitalStepOut {
        effort: eff,
        fear: fr,
        arousal: aro,
        heart_norm: hr_norm,
        breath_phase: bphase_next,
        breath_depth: bdepth_next,
        fatigue: fat_next,
        sp_o2: o2_next,
    }
}

/// Pure-Rust Structure-of-Arrays physiological vitals bank for 1,024+ crowd agents.
///
/// Tracks heart rate, breathing phase/depth, Heitsman-inspired fatigue/recovery,
/// core temperature, dermal flush/sweat, and `SpO2` with zero heap allocations
/// and zero per-agent transcendental calls inside [`Self::step_all`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrowdVitalsSoA {
    pub effort: Vec<f32>,
    pub fear: Vec<f32>,
    pub arousal: Vec<f32>,
    pub heart_bpm: Vec<f32>,
    pub breath_phase: Vec<f32>,
    pub breath_depth: Vec<f32>,
    pub fatigue: Vec<f32>,
    pub core_temp_c: Vec<f32>,
    pub dermal_flush: Vec<f32>,
    pub dermal_sweat: Vec<f32>,
    pub sp_o2: Vec<f32>,
}

impl CrowdVitalsSoA {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            effort: Vec::with_capacity(capacity),
            fear: Vec::with_capacity(capacity),
            arousal: Vec::with_capacity(capacity),
            heart_bpm: Vec::with_capacity(capacity),
            breath_phase: Vec::with_capacity(capacity),
            breath_depth: Vec::with_capacity(capacity),
            fatigue: Vec::with_capacity(capacity),
            core_temp_c: Vec::with_capacity(capacity),
            dermal_flush: Vec::with_capacity(capacity),
            dermal_sweat: Vec::with_capacity(capacity),
            sp_o2: Vec::with_capacity(capacity),
        }
    }

    #[must_use]
    pub fn with_agents(count: usize) -> Self {
        Self {
            effort: vec![0.0; count],
            fear: vec![0.0; count],
            arousal: vec![0.0; count],
            heart_bpm: vec![REST_HEART_BPM; count],
            breath_phase: vec![0.0; count],
            breath_depth: vec![REST_BREATH_DEPTH; count],
            fatigue: vec![0.0; count],
            core_temp_c: vec![REST_CORE_TEMP_C; count],
            dermal_flush: vec![0.0; count],
            dermal_sweat: vec![0.0; count],
            sp_o2: vec![REST_SPO2; count],
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        self.effort.reserve(additional);
        self.fear.reserve(additional);
        self.arousal.reserve(additional);
        self.heart_bpm.reserve(additional);
        self.breath_phase.reserve(additional);
        self.breath_depth.reserve(additional);
        self.fatigue.reserve(additional);
        self.core_temp_c.reserve(additional);
        self.dermal_flush.reserve(additional);
        self.dermal_sweat.reserve(additional);
        self.sp_o2.reserve(additional);
    }

    /// Number of complete agent vital lanes shared across all SoA arrays.
    #[must_use]
    pub fn len(&self) -> usize {
        self.effort
            .len()
            .min(self.fear.len())
            .min(self.arousal.len())
            .min(self.heart_bpm.len())
            .min(self.breath_phase.len())
            .min(self.breath_depth.len())
            .min(self.fatigue.len())
            .min(self.core_temp_c.len())
            .min(self.dermal_flush.len())
            .min(self.dermal_sweat.len())
            .min(self.sp_o2.len())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        self.effort.clear();
        self.fear.clear();
        self.arousal.clear();
        self.heart_bpm.clear();
        self.breath_phase.clear();
        self.breath_depth.clear();
        self.fatigue.clear();
        self.core_temp_c.clear();
        self.dermal_flush.clear();
        self.dermal_sweat.clear();
        self.sp_o2.clear();
    }

    pub fn push_default(&mut self) {
        self.push_agent(0.0, 0.0, 0.0, 0.0, 0.0, REST_HEART_BPM);
    }

    /// Appends one sanitized agent lane initialized from drive and baseline vitals.
    pub fn push_agent(
        &mut self,
        effort: f32,
        fear: f32,
        arousal: f32,
        breath_phase: f32,
        fatigue: f32,
        heart_bpm: f32,
    ) {
        let hr = if heart_bpm.is_finite() && heart_bpm > 0.0 {
            heart_bpm.clamp(MIN_HEART_BPM, MAX_HEART_BPM)
        } else {
            REST_HEART_BPM
        };
        self.effort.push(clean_clamp(effort, 0.0, 1.0, 0.0));
        self.fear.push(clean_clamp(fear, 0.0, 1.0, 0.0));
        self.arousal.push(clean_clamp(arousal, 0.0, 1.0, 0.0));
        self.heart_bpm.push(hr);
        self.breath_phase.push(clean_phase(breath_phase));
        self.breath_depth.push(REST_BREATH_DEPTH);
        self.fatigue.push(clean_clamp(fatigue, 0.0, 1.0, 0.0));
        self.core_temp_c.push(REST_CORE_TEMP_C);
        self.dermal_flush.push(0.0);
        self.dermal_sweat.push(0.0);
        self.sp_o2.push(REST_SPO2);
    }

    /// Updates an agent's instantaneous effort, fear, and arousal drives with NaN/Inf sanitization.
    pub fn set_drive(&mut self, idx: usize, effort: f32, fear: f32, arousal: f32) -> bool {
        if idx >= self.len() {
            return false;
        }
        self.effort[idx] = clean_clamp(effort, 0.0, 1.0, 0.0);
        self.fear[idx] = clean_clamp(fear, 0.0, 1.0, 0.0);
        self.arousal[idx] = clean_clamp(arousal, 0.0, 1.0, 0.0);
        true
    }

    /// Advances every agent's continuous physiological loop in-place with zero heap allocations.
    pub fn step_all(&mut self, dt_s: f32) {
        let n = self.len();
        let c = VitalsCoeffs::new(dt_s);
        let effort = &mut self.effort[..n];
        let fear = &mut self.fear[..n];
        let arousal = &mut self.arousal[..n];
        let heart_bpm = &mut self.heart_bpm[..n];
        let breath_phase = &mut self.breath_phase[..n];
        let breath_depth = &mut self.breath_depth[..n];
        let fatigue = &mut self.fatigue[..n];
        let core_temp_c = &mut self.core_temp_c[..n];
        let dermal_flush = &mut self.dermal_flush[..n];
        let dermal_sweat = &mut self.dermal_sweat[..n];
        let sp_o2 = &mut self.sp_o2[..n];

        for i in 0..n {
            let _ = step_vital_lane(
                c,
                &mut effort[i],
                &mut fear[i],
                &mut arousal[i],
                &mut heart_bpm[i],
                &mut breath_phase[i],
                &mut breath_depth[i],
                &mut fatigue[i],
                &mut core_temp_c[i],
                &mut dermal_flush[i],
                &mut dermal_sweat[i],
                &mut sp_o2[i],
            );
        }
    }
}

#[derive(Clone, Debug)]
struct SpeciesBucket {
    rig_class: RigClass,
    namespace: String,
    schema_hash: u64,
    has_face: bool,
    mlp: QuantizedMlp8,
    active: Vec<usize>,
}

#[inline]
fn species_bucket_schema_hash(namespace: &str, in_dim: usize, out_dim: usize) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h = OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
    };
    mix(b"FPCRWD01");
    mix(&(namespace.len() as u32).to_le_bytes());
    mix(namespace.as_bytes());
    mix(&(in_dim as u64).to_le_bytes());
    mix(&(out_dim as u64).to_le_bytes());
    h
}

#[inline]
fn parse_builtin_namespace(ns: &str) -> Option<RigClass> {
    match ns {
        "/rig/biped/core" => Some(RigClass::BipedCore),
        "/rig/biped/anatomy" => Some(RigClass::BipedAnatomy),
        "/rig/biped/aux" => Some(RigClass::BipedAux),
        "/rig/biped/face" => Some(RigClass::BipedFace),
        "/rig/quadruped" => Some(RigClass::Quadruped),
        "/rig/arachnid" => Some(RigClass::Arachnid),
        "/rig/avian" => Some(RigClass::Avian),
        _ => None,
    }
}

#[inline]
fn validate_bucket_route(
    sp: &SpeciesBucket,
    target_namespace: &str,
    target_class: &RigClass,
    expected_hash: Option<u64>,
) -> Result<(), RigError> {
    if &sp.rig_class != target_class {
        return Err(RigError::ClassMismatch {
            expected: sp.rig_class.clone(),
            got: target_class.clone(),
        });
    }
    if sp.namespace != target_namespace {
        if let Some(ns_cls) = parse_builtin_namespace(target_namespace) {
            if ns_cls != sp.rig_class {
                return Err(RigError::ClassMismatch {
                    expected: sp.rig_class.clone(),
                    got: ns_cls,
                });
            }
        } else if let Some(ns_cls) = RigClass::parse(target_namespace) {
            if ns_cls != sp.rig_class {
                return Err(RigError::ClassMismatch {
                    expected: sp.rig_class.clone(),
                    got: ns_cls,
                });
            }
        }
        return Err(RigError::NamespaceMismatch {
            expected: sp.namespace.clone(),
            got: target_namespace.to_string(),
        });
    }
    if let Some(h) = expected_hash {
        if sp.schema_hash != h {
            return Err(RigError::SchemaMismatch {
                expected: sp.schema_hash,
                got: h,
            });
        }
    }
    Ok(())
}

/// 120 Hz heterogeneous multi-species crowd evaluator with strict [`RigClass`]
/// isolation, cached `u64` schema-hash verification, SoA vitals, LOD staggering,
/// `FaceInstinct`, and `FaceMicroLife`.
///
/// Once populated via [`Self::register_species`] / [`Self::add_agent_checked`],
/// [`Self::step`], [`Self::step_living_crowd`], and
/// [`Self::step_multi_species_checked`] perform **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct CrowdInstinctBank {
    species: Vec<SpeciesBucket>,
    face_mlp: QuantizedMlp8,
    face_tau_s: f32,
    face_channel_tau_s: [f32; FACE_MUSCLE_CHANNELS],
    max_in_dim: usize,
    max_out_dim: usize,
    max_hidden_dim: usize,

    // Per-agent storage (flat strided body buffers avoid nested Vecs).
    agent_species: Vec<usize>,
    agent_lod: Vec<CrowdLod>,
    agent_gait_drive: Vec<f32>,
    agent_body_in: Vec<f32>,
    agent_body_out: Vec<f32>,
    agent_face_ctx: Vec<FaceContext>,
    agent_face_state: Vec<FaceMuscleState>,
    agent_micro_life: Vec<FaceMicroLife>,
    vitals: CrowdVitalsSoA,

    // Pre-allocated SoA scratch buffers (reused every step, 0 steady-state allocs).
    scratch_in: Vec<[f32; 8]>,
    scratch_a: Vec<[f32; 8]>,
    scratch_b: Vec<[f32; 8]>,
    scratch_out: Vec<[f32; 8]>,
    face_active: Vec<usize>,
    frame: u64,
}

impl CrowdInstinctBank {
    /// Creates an empty bank configured with the shared isolated `FPFACE01`
    /// facial-muscle controller for biped species.
    #[must_use]
    pub fn new(face: &FaceInstinct) -> Self {
        let face_mlp = QuantizedMlp8::from_face_instinct(face);
        let max_in_dim = face_mlp.in_dim;
        let max_out_dim = face_mlp.out_dim;
        let max_hidden_dim = face_mlp.max_hidden_dim;
        Self {
            species: Vec::new(),
            face_mlp,
            face_tau_s: if face.tau_s.is_finite() && face.tau_s > 1e-4 {
                face.tau_s
            } else {
                DEFAULT_FACE_TAU_S
            },
            face_channel_tau_s: face.channel_tau_s,
            max_in_dim,
            max_out_dim,
            max_hidden_dim,
            agent_species: Vec::new(),
            agent_lod: Vec::new(),
            agent_gait_drive: Vec::new(),
            agent_body_in: Vec::new(),
            agent_body_out: Vec::new(),
            agent_face_ctx: Vec::new(),
            agent_face_state: Vec::new(),
            agent_micro_life: Vec::new(),
            vitals: CrowdVitalsSoA::new(),
            scratch_in: vec![[0.0; 8]; max_in_dim],
            scratch_a: vec![[0.0; 8]; max_hidden_dim],
            scratch_b: vec![[0.0; 8]; max_hidden_dim],
            scratch_out: vec![[0.0; 8]; max_out_dim],
            face_active: Vec::new(),
            frame: 0,
        }
    }

    /// Registers an isolated species model bucket with a cached deterministic
    /// `u64` schema hash derived from `(namespace, in_dim, out_dim)`.
    ///
    /// Biped core species also run `FaceInstinct` + `FaceMicroLife`;
    /// `BipedFace`, `BipedAnatomy`, `Quadruped`, `Avian`, and `Arachnid`
    /// buckets stay strictly isolated.
    ///
    /// Call before adding agents so flat per-agent body strides stay uniform.
    pub fn register_species(&mut self, rig_class: RigClass, mlp: QuantizedMlp8) -> usize {
        let namespace = rig_class.namespace();
        let schema_hash = species_bucket_schema_hash(&namespace, mlp.in_dim, mlp.out_dim);
        self.register_species_inner(rig_class, namespace, schema_hash, mlp)
    }

    /// Registers an isolated species model bucket with an explicit cached `u64`
    /// `schema_hash` (e.g. from [`crate::rig_instinct::RigSchema::schema_hash`]).
    pub fn register_species_with_schema(
        &mut self,
        rig_class: RigClass,
        schema_hash: u64,
        mlp: QuantizedMlp8,
    ) -> usize {
        let namespace = rig_class.namespace();
        self.register_species_inner(rig_class, namespace, schema_hash, mlp)
    }

    /// Convenience helper that quantizes a [`RigInstinct`] and caches its exact
    /// [`RigInstinct::schema_hash`].
    pub fn register_rig_species(&mut self, rig: &RigInstinct) -> usize {
        let rig_class = rig.rig_class().clone();
        let namespace = rig_class.namespace();
        let schema_hash = rig.schema_hash();
        let mlp = QuantizedMlp8::from_rig_instinct(rig);
        self.register_species_inner(rig_class, namespace, schema_hash, mlp)
    }

    fn register_species_inner(
        &mut self,
        rig_class: RigClass,
        namespace: String,
        schema_hash: u64,
        mlp: QuantizedMlp8,
    ) -> usize {
        let new_in = self.max_in_dim.max(mlp.in_dim);
        let new_out = self.max_out_dim.max(mlp.out_dim);
        let new_h = self.max_hidden_dim.max(mlp.max_hidden_dim);

        if !self.agent_species.is_empty() && (new_in != self.max_in_dim || new_out != self.max_out_dim)
        {
            let count = self.agent_species.len();
            let mut next_in = vec![0.0f32; count * new_in];
            let mut next_out = vec![0.0f32; count * new_out];
            for a in 0..count {
                next_in[a * new_in..a * new_in + self.max_in_dim]
                    .copy_from_slice(&self.agent_body_in[a * self.max_in_dim..(a + 1) * self.max_in_dim]);
                next_out[a * new_out..a * new_out + self.max_out_dim]
                    .copy_from_slice(&self.agent_body_out[a * self.max_out_dim..(a + 1) * self.max_out_dim]);
            }
            self.agent_body_in = next_in;
            self.agent_body_out = next_out;
        }

        self.max_in_dim = new_in;
        self.max_out_dim = new_out;
        self.max_hidden_dim = new_h;
        self.scratch_in.resize(new_in, [0.0; 8]);
        self.scratch_a.resize(new_h, [0.0; 8]);
        self.scratch_b.resize(new_h, [0.0; 8]);
        self.scratch_out.resize(new_out, [0.0; 8]);

        let has_face = matches!(rig_class, RigClass::BipedCore);
        let id = self.species.len();
        self.species.push(SpeciesBucket {
            rig_class,
            namespace,
            schema_hash,
            has_face,
            mlp,
            active: Vec::new(),
        });
        id
    }

    /// Pre-reserves per-agent storage, vitals SoA lanes, and active index buckets
    /// so subsequent additions and all step methods perform zero allocations.
    pub fn reserve_agents(&mut self, capacity: usize) {
        self.agent_species.reserve(capacity);
        self.agent_lod.reserve(capacity);
        self.agent_gait_drive.reserve(capacity);
        self.agent_body_in.reserve(capacity.saturating_mul(self.max_in_dim));
        self.agent_body_out.reserve(capacity.saturating_mul(self.max_out_dim));
        self.agent_face_ctx.reserve(capacity);
        self.agent_face_state.reserve(capacity);
        self.agent_micro_life.reserve(capacity);
        self.vitals.reserve(capacity);
        self.face_active.reserve(capacity);
        for sp in &mut self.species {
            sp.active.reserve(capacity);
        }
    }

    /// Adds one agent to `species_id` after verifying `target_class` matches the
    /// registered [`RigClass`] for that species bucket.
    pub fn add_agent_checked(
        &mut self,
        species_id: usize,
        target_class: &RigClass,
        lod: CrowdLod,
        initial_input: &[f32],
        face_ctx: FaceContext,
        seed: u64,
    ) -> Result<usize, RigError> {
        let sp = self
            .species
            .get(species_id)
            .ok_or(RigError::InvalidNetwork)?;
        if &sp.rig_class != target_class {
            return Err(RigError::ClassMismatch {
                expected: sp.rig_class.clone(),
                got: target_class.clone(),
            });
        }
        let idx = self.agent_species.len();
        self.agent_species.push(species_id);
        self.agent_lod.push(lod);
        self.agent_gait_drive.push(0.0);

        let in_start = self.agent_body_in.len();
        self.agent_body_in.resize(in_start + self.max_in_dim, 0.0);
        let copy_len = initial_input.len().min(sp.mlp.in_dim).min(self.max_in_dim);
        self.agent_body_in[in_start..in_start + copy_len]
            .copy_from_slice(&initial_input[..copy_len]);

        let out_start = self.agent_body_out.len();
        self.agent_body_out.resize(out_start + self.max_out_dim, 0.0);
        let clean_ctx = face_ctx.sanitized();
        let init_hr = if clean_ctx.heart_norm > 0.0 {
            REST_HEART_BPM + clean_ctx.heart_norm * 126.0
        } else {
            REST_HEART_BPM
        };
        self.vitals.push_agent(
            clean_ctx.effort,
            clean_ctx.fear,
            clean_ctx.arousal,
            clean_ctx.breath_phase,
            clean_ctx.fatigue,
            init_hr,
        );
        self.agent_face_ctx.push(clean_ctx);
        self.agent_face_state.push(FaceMuscleState::neutral());
        self.agent_micro_life.push(FaceMicroLife::new(seed));
        Ok(idx)
    }

    /// Updates one agent's input vector after verifying `target_class`.
    pub fn set_agent_input_checked(
        &mut self,
        agent_idx: usize,
        target_class: &RigClass,
        input: &[f32],
    ) -> Result<(), RigError> {
        let &sp_id = self
            .agent_species
            .get(agent_idx)
            .ok_or(RigError::InvalidNetwork)?;
        let sp = &self.species[sp_id];
        if &sp.rig_class != target_class {
            return Err(RigError::ClassMismatch {
                expected: sp.rig_class.clone(),
                got: target_class.clone(),
            });
        }
        let base = agent_idx * self.max_in_dim;
        let copy_len = input.len().min(sp.mlp.in_dim);
        self.agent_body_in[base..base + copy_len].copy_from_slice(&input[..copy_len]);
        Ok(())
    }

    /// Reads an agent's latest body output slice (persisted across LOD stagger ticks).
    #[must_use]
    pub fn agent_body_output(&self, agent_idx: usize) -> Option<&[f32]> {
        let &sp_id = self.agent_species.get(agent_idx)?;
        let out_dim = self.species.get(sp_id)?.mlp.out_dim;
        let base = agent_idx * self.max_out_dim;
        self.agent_body_out.get(base..base + out_dim)
    }

    /// Reads an agent's latest 65-channel facial muscle state.
    #[must_use]
    pub fn agent_face_state(&self, agent_idx: usize) -> Option<&FaceMuscleState> {
        self.agent_face_state.get(agent_idx)
    }

    /// Reads an agent's current [`FaceContext`].
    #[must_use]
    pub fn agent_face_context(&self, agent_idx: usize) -> Option<&FaceContext> {
        self.agent_face_ctx.get(agent_idx)
    }

    /// Reads an agent's latest vitals-modulated gait/exertion drive in `0.0..=1.0`.
    #[must_use]
    pub fn agent_gait_drive(&self, agent_idx: usize) -> Option<f32> {
        self.agent_gait_drive.get(agent_idx).copied()
    }

    /// Reads an agent's owning [`RigClass`].
    #[must_use]
    pub fn agent_rig_class(&self, agent_idx: usize) -> Option<&RigClass> {
        let &sp_id = self.agent_species.get(agent_idx)?;
        self.species.get(sp_id).map(|s| &s.rig_class)
    }

    /// Borrows the integrated SoA vitals bank.
    #[must_use]
    pub fn vitals(&self) -> &CrowdVitalsSoA {
        &self.vitals
    }

    /// Mutably borrows the integrated SoA vitals bank.
    #[must_use]
    pub fn vitals_mut(&mut self) -> &mut CrowdVitalsSoA {
        &mut self.vitals
    }

    /// Sets an agent's instantaneous `(effort, fear, arousal)` physiological drive.
    pub fn set_agent_drive(&mut self, agent_idx: usize, effort: f32, fear: f32, arousal: f32) -> bool {
        self.vitals.set_drive(agent_idx, effort, fear, arousal)
    }

    #[must_use]
    pub fn agent_count(&self) -> usize {
        self.agent_species.len()
    }

    #[must_use]
    pub fn species_count(&self) -> usize {
        self.species.len()
    }

    #[must_use]
    pub fn species_rig_class(&self, species_id: usize) -> Option<&RigClass> {
        self.species.get(species_id).map(|s| &s.rig_class)
    }

    #[must_use]
    pub fn species_namespace(&self, species_id: usize) -> Option<&str> {
        self.species.get(species_id).map(|s| s.namespace.as_str())
    }

    #[must_use]
    pub fn species_schema_hash(&self, species_id: usize) -> Option<u64> {
        self.species.get(species_id).map(|s| s.schema_hash)
    }

    #[must_use]
    pub fn find_species_by_namespace(&self, namespace: &str) -> Option<usize> {
        self.species.iter().position(|s| s.namespace == namespace)
    }

    /// Verifies that `agent_idx` belongs to `target_namespace`, `target_class`,
    /// and optional cached `schema_hash`, returning its owning `species_id`.
    ///
    /// Rejects cross-species dispatches (including `Quadruped` ->
    /// `"/rig/biped/anatomy"` and `Arachnid` -> `"/rig/biped/core"`) with
    /// [`RigError::ClassMismatch`] and performs zero mutations and zero heap
    /// allocations on built-in classes.
    #[inline]
    pub fn route_agent_checked(
        &self,
        agent_idx: usize,
        target_namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
    ) -> Result<usize, RigError> {
        let &sp_id = self
            .agent_species
            .get(agent_idx)
            .ok_or(RigError::InvalidNetwork)?;
        let sp = self.species.get(sp_id).ok_or(RigError::InvalidNetwork)?;
        validate_bucket_route(sp, target_namespace, target_class, expected_hash)?;
        Ok(sp_id)
    }

    /// Evaluates one species bucket after checking `target_class` strictly.
    /// Zero allocations and zero mutation if the class mismatches.
    pub fn step_species_checked(
        &mut self,
        species_id: usize,
        target_class: &RigClass,
        _dt: f32,
    ) -> Result<usize, RigError> {
        let sp = self
            .species
            .get(species_id)
            .ok_or(RigError::InvalidNetwork)?;
        if &sp.rig_class != target_class {
            return Err(RigError::ClassMismatch {
                expected: sp.rig_class.clone(),
                got: target_class.clone(),
            });
        }
        let frame = self.frame;
        let active = &mut self.species[species_id].active;
        active.clear();
        for (a, (&sp_id, &lod)) in self
            .agent_species
            .iter()
            .zip(self.agent_lod.iter())
            .enumerate()
        {
            if sp_id == species_id && lod.is_due(a, frame) {
                active.push(a);
            }
        }
        let count = eval_species_bucket(
            &self.species[species_id],
            self.max_in_dim,
            self.max_out_dim,
            &self.agent_body_in,
            &mut self.agent_body_out,
            &mut self.scratch_in,
            &mut self.scratch_a,
            &mut self.scratch_b,
            &mut self.scratch_out,
        );
        Ok(count)
    }

    /// Steps all heterogeneous species buckets strictly isolated, plus
    /// `FaceInstinct` + `FaceMicroLife` for due biped agents.
    ///
    /// Performs **zero steady-state heap allocations**.
    pub fn step(&mut self, dt: f32) -> CrowdStepStats {
        let frame = self.frame;
        let total_agents = self.agent_species.len();

        for sp in &mut self.species {
            sp.active.clear();
        }
        self.face_active.clear();

        // Partition due agents strictly by species bucket.
        for (a, (&sp_id, &lod)) in self
            .agent_species
            .iter()
            .zip(self.agent_lod.iter())
            .enumerate()
        {
            if !lod.is_due(a, frame) {
                continue;
            }
            if let Some(sp) = self.species.get_mut(sp_id) {
                sp.active.push(a);
                if sp.has_face {
                    self.face_active.push(a);
                }
            }
        }

        // 1. Evaluate each species body MLP strictly isolated in 8-wide SoA panels.
        let mut body_evaluated = 0usize;
        for sp in &self.species {
            body_evaluated += eval_species_bucket(
                sp,
                self.max_in_dim,
                self.max_out_dim,
                &self.agent_body_in,
                &mut self.agent_body_out,
                &mut self.scratch_in,
                &mut self.scratch_a,
                &mut self.scratch_b,
                &mut self.scratch_out,
            );
        }

        // 2. Evaluate shared FaceInstinct + temporal inertia + FaceMicroLife on bipeds.
        let face_evaluated = self.eval_face_active(dt);

        self.frame = self.frame.wrapping_add(1);
        CrowdStepStats {
            frame,
            total_agents,
            body_evaluated,
            face_evaluated,
        }
    }

    /// Advances continuous SoA vitals, modulates live `FaceContext` +
    /// `gait_drive`, partitions LOD-due agents by isolated species bucket, and
    /// evaluates body + face MLPs with **zero heap allocations**.
    pub fn step_living_crowd(&mut self, dt_s: f32) -> CrowdStepStats {
        let frame = self.frame;
        let total_agents = self.agent_species.len();

        for sp in &mut self.species {
            sp.active.clear();
        }
        self.face_active.clear();

        let coeffs = VitalsCoeffs::new(dt_s);
        let n = total_agents
            .min(self.vitals.len())
            .min(self.agent_gait_drive.len())
            .min(self.agent_lod.len())
            .min(self.agent_face_ctx.len());

        // Single cache-resident sweep: step vitals -> modulate FaceContext & gait_drive -> partition.
        {
            let effort = &mut self.vitals.effort[..n];
            let fear = &mut self.vitals.fear[..n];
            let arousal = &mut self.vitals.arousal[..n];
            let heart_bpm = &mut self.vitals.heart_bpm[..n];
            let breath_phase = &mut self.vitals.breath_phase[..n];
            let breath_depth = &mut self.vitals.breath_depth[..n];
            let fatigue = &mut self.vitals.fatigue[..n];
            let core_temp_c = &mut self.vitals.core_temp_c[..n];
            let dermal_flush = &mut self.vitals.dermal_flush[..n];
            let dermal_sweat = &mut self.vitals.dermal_sweat[..n];
            let sp_o2 = &mut self.vitals.sp_o2[..n];
            let sp_ids = &self.agent_species[..n];
            let lods = &self.agent_lod[..n];
            let gait_out = &mut self.agent_gait_drive[..n];
            let face_ctxs = &mut self.agent_face_ctx[..n];

            for a in 0..n {
                let v = step_vital_lane(
                    coeffs,
                    &mut effort[a],
                    &mut fear[a],
                    &mut arousal[a],
                    &mut heart_bpm[a],
                    &mut breath_phase[a],
                    &mut breath_depth[a],
                    &mut fatigue[a],
                    &mut core_temp_c[a],
                    &mut dermal_flush[a],
                    &mut dermal_sweat[a],
                    &mut sp_o2[a],
                );
                let oxy_factor = ((v.sp_o2 - MIN_SPO2) / (REST_SPO2 - MIN_SPO2)).clamp(0.0, 1.0);
                gait_out[a] = ((v.effort * (1.0 - 0.35 * v.fatigue)
                    + 0.15 * v.fear
                    + 0.10 * v.arousal)
                    * (0.75 + 0.25 * oxy_factor)
                    * (0.85 + 0.15 * v.breath_depth))
                    .clamp(0.0, 1.0);

                if let Some(sp) = self.species.get_mut(sp_ids[a]) {
                    if sp.has_face {
                        let ctx = &mut face_ctxs[a];
                        ctx.effort = v.effort;
                        ctx.fear = v.fear;
                        ctx.arousal = v.arousal;
                        ctx.heart_norm = v.heart_norm;
                        ctx.breath_phase = v.breath_phase;
                        ctx.fatigue = v.fatigue;
                    }
                    if lods[a].is_due(a, frame) {
                        sp.active.push(a);
                        if sp.has_face {
                            self.face_active.push(a);
                        }
                    }
                }
            }
        }

        let mut body_evaluated = 0usize;
        for sp in &self.species {
            body_evaluated += eval_species_bucket(
                sp,
                self.max_in_dim,
                self.max_out_dim,
                &self.agent_body_in,
                &mut self.agent_body_out,
                &mut self.scratch_in,
                &mut self.scratch_a,
                &mut self.scratch_b,
                &mut self.scratch_out,
            );
        }

        let face_evaluated = self.eval_face_active(dt_s);

        self.frame = self.frame.wrapping_add(1);
        CrowdStepStats {
            frame,
            total_agents,
            body_evaluated,
            face_evaluated,
        }
    }

    /// Validates every `(species_id, namespace, rig_class, expected_hash)` route
    /// atomically against cached `u64` schema hashes before calling
    /// [`Self::step_living_crowd`].
    ///
    /// If any route mismatches, returns immediately with **zero state mutation**
    /// and **zero heap allocations** for built-in classes.
    pub fn step_multi_species_checked(
        &mut self,
        dt_s: f32,
        routes: &[(usize, &str, &RigClass, Option<u64>)],
    ) -> Result<CrowdStepStats, RigError> {
        for &(sp_id, ns, cls, expected_hash) in routes {
            let sp = self.species.get(sp_id).ok_or(RigError::InvalidNetwork)?;
            validate_bucket_route(sp, ns, cls, expected_hash)?;
        }
        Ok(self.step_living_crowd(dt_s))
    }

    fn eval_face_active(&mut self, dt: f32) -> usize {
        let face_evaluated = self.face_active.len();
        if face_evaluated == 0 {
            return 0;
        }
        let dt_safe = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let alphas_1 = precompute_face_alphas(dt_safe, self.face_tau_s, &self.face_channel_tau_s);
        let alphas_2 =
            precompute_face_alphas(dt_safe * 2.0, self.face_tau_s, &self.face_channel_tau_s);
        let alphas_4 =
            precompute_face_alphas(dt_safe * 4.0, self.face_tau_s, &self.face_channel_tau_s);

        for chunk in self.face_active.chunks(8) {
            let n = chunk.len();
            for (lane, &a) in chunk.iter().enumerate() {
                let raw = self.agent_face_ctx[a].sanitized().to_array();
                for i in 0..FACE_CONTEXT_DIM {
                    self.scratch_in[i][lane] = raw[i];
                }
            }
            for lane in n..8 {
                for i in 0..FACE_CONTEXT_DIM {
                    self.scratch_in[i][lane] = 0.0;
                }
            }
            self.face_mlp
                .normalize_batch8(&mut self.scratch_in[..FACE_CONTEXT_DIM]);
            self.face_mlp.eval_batch8(
                &self.scratch_in[..FACE_CONTEXT_DIM],
                &mut self.scratch_a,
                &mut self.scratch_b,
                &mut self.scratch_out[..FACE_MUSCLE_CHANNELS],
            );

            for (lane, &a) in chunk.iter().enumerate() {
                let lod = self.agent_lod[a];
                let alphas = match lod {
                    CrowdLod::HeroLod0 => &alphas_1,
                    CrowdLod::MidLod1 => &alphas_2,
                    CrowdLod::CrowdLod2 => &alphas_4,
                };
                let state = &mut self.agent_face_state[a];
                if dt_safe > 0.0 {
                    for c in 0..FACE_MUSCLE_CHANNELS {
                        let raw_t = self.scratch_out[c][lane];
                        let target = if raw_t.is_finite() {
                            if crate::face_instinct::is_bipolar_channel(c) {
                                raw_t.clamp(-1.0, 1.0)
                            } else {
                                raw_t.clamp(0.0, 1.0)
                            }
                        } else {
                            0.0
                        };
                        let cur = if state.values[c].is_finite() {
                            state.values[c]
                        } else {
                            0.0
                        };
                        state.values[c] = cur + (target - cur) * alphas[c];
                    }
                    state.sanitized();
                }
                let ctx = &self.agent_face_ctx[a];
                self.agent_micro_life[a].apply(
                    dt_safe * lod.stride(),
                    ctx.breath_phase,
                    ctx.arousal,
                    [ctx.gaze_x, ctx.gaze_y],
                    state,
                );
            }
        }
        face_evaluated
    }
}

#[inline]
fn precompute_face_alphas(
    dt: f32,
    base_tau: f32,
    channel_tau: &[f32; FACE_MUSCLE_CHANNELS],
) -> [f32; FACE_MUSCLE_CHANNELS] {
    let mut alphas = [0.0f32; FACE_MUSCLE_CHANNELS];
    if dt <= 0.0 {
        return alphas;
    }
    for (i, slot) in alphas.iter_mut().enumerate() {
        let t = channel_tau[i];
        let tau = if t.is_finite() && t > 1e-4 { t } else { base_tau };
        *slot = (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0);
    }
    alphas
}

#[allow(clippy::too_many_arguments)]
fn eval_species_bucket(
    sp: &SpeciesBucket,
    max_in_dim: usize,
    max_out_dim: usize,
    agent_body_in: &[f32],
    agent_body_out: &mut [f32],
    scratch_in: &mut [[f32; 8]],
    scratch_a: &mut [[f32; 8]],
    scratch_b: &mut [[f32; 8]],
    scratch_out: &mut [[f32; 8]],
) -> usize {
    if sp.active.is_empty() {
        return 0;
    }
    let in_dim = sp.mlp.in_dim;
    let out_dim = sp.mlp.out_dim;
    if in_dim == 0 || out_dim == 0 {
        return 0;
    }

    for chunk in sp.active.chunks(8) {
        let n = chunk.len();
        for (lane, &a) in chunk.iter().enumerate() {
            let base = a * max_in_dim;
            let row = &agent_body_in[base..base + in_dim];
            for i in 0..in_dim {
                scratch_in[i][lane] = row[i];
            }
        }
        for lane in n..8 {
            for i in 0..in_dim {
                scratch_in[i][lane] = 0.0;
            }
        }
        sp.mlp.normalize_batch8(&mut scratch_in[..in_dim]);
        sp.mlp.eval_batch8(
            &scratch_in[..in_dim],
            scratch_a,
            scratch_b,
            &mut scratch_out[..out_dim],
        );
        for (lane, &a) in chunk.iter().enumerate() {
            let base = a * max_out_dim;
            let dst = &mut agent_body_out[base..base + out_dim];
            for o in 0..out_dim {
                dst[o] = scratch_out[o][lane];
            }
        }
    }
    sp.active.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instinct::{IN, OUT, turn};

    fn sample_body_instinct(hidden: usize) -> Instinct {
        let sizes = vec![IN, hidden, OUT];
        let mut s = 0x1234_5678u32;
        let mut rand_vec = |n: usize, scale: f32| {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (((s >> 16) as f32 / 65536.0) - 0.5) * 2.0 * scale
                })
                .collect::<Vec<_>>()
        };
        let l0_w = rand_vec(IN * hidden, (2.0 / (IN + hidden) as f32).sqrt());
        let l0_b = rand_vec(hidden, 0.05);
        let l1_w = rand_vec(hidden * OUT, (2.0 / (hidden + OUT) as f32).sqrt());
        // Match real trained Instinct outputs centered around unit 6D rotation axes.
        let rest_axes = crate::instinct::axes(bevy_math::Quat::IDENTITY);
        let mut l1_b = rand_vec(OUT, 0.05);
        for (i, b) in l1_b.iter_mut().enumerate() {
            *b += rest_axes[i % 6];
        }
        Instinct {
            mean: [0.02; IN],
            scale: [1.1; IN],
            sizes,
            layers: vec![(l0_w, l0_b), (l1_w, l1_b)],
            sources: "crowd test".into(),
        }
    }

    #[test]
    fn quantized_mlp8_matches_f32_within_accuracy_budget() {
        // 1. Body Instinct (18 -> 64 -> 132) output RMSE & angular RMSE.
        let body = sample_body_instinct(64);
        let q_body = QuantizedMlp8::from_instinct(&body);
        assert_eq!(q_body.weight_bytes(), IN * 64 + 64 * OUT);

        let mut in_soa = vec![[0.0f32; 8]; IN];
        let mut ha = vec![[0.0f32; 8]; 64];
        let mut hb = vec![[0.0f32; 8]; 64];
        let mut out_soa = vec![[0.0f32; 8]; OUT];
        let mut xs = [[0.0f32; IN]; 8];
        for lane in 0..8 {
            for i in 0..IN {
                let v = ((lane * 13 + i * 7) as f32 * 0.17).sin() * 0.8;
                xs[lane][i] = v;
                in_soa[i][lane] = v;
            }
        }
        q_body.normalize_batch8(&mut in_soa);
        q_body.eval_batch8(&in_soa, &mut ha, &mut hb, &mut out_soa);

        let mut sq_err = 0.0f64;
        let mut deg_sq = 0.0f64;
        let mut deg_cnt = 0usize;
        for lane in 0..8 {
            let ref_out = body.answer(&xs[lane]);
            for o in 0..OUT {
                let d = f64::from(out_soa[o][lane] - ref_out[o]);
                sq_err += d * d;
            }
            for j in 0..(OUT / 6) {
                let q_ref = turn(&ref_out[j * 6..j * 6 + 6]);
                let q_arr = [
                    out_soa[j * 6][lane],
                    out_soa[j * 6 + 1][lane],
                    out_soa[j * 6 + 2][lane],
                    out_soa[j * 6 + 3][lane],
                    out_soa[j * 6 + 4][lane],
                    out_soa[j * 6 + 5][lane],
                ];
                let q_q8 = turn(&q_arr);
                let ang_deg = f64::from(q_ref.angle_between(q_q8).to_degrees());
                deg_sq += ang_deg * ang_deg;
                deg_cnt += 1;
            }
        }
        let body_rmse = (sq_err / (8 * OUT) as f64).sqrt();
        let body_deg_rmse = (deg_sq / deg_cnt as f64).sqrt();
        assert!(body_rmse <= 0.005, "body output RMSE {body_rmse:.6} > 0.005");
        assert!(
            body_deg_rmse <= 0.15,
            "body angle RMSE {body_deg_rmse:.4}° > 0.15°"
        );

        // 2. FaceInstinct (16 -> 48 -> 65) output RMSE.
        let face = FaceInstinct::train_default_starter();
        let q_face = QuantizedMlp8::from_face_instinct(&face);
        let mut f_in = vec![[0.0f32; 8]; FACE_CONTEXT_DIM];
        let mut f_ha = vec![[0.0f32; 8]; FACE_HIDDEN_DIM];
        let mut f_hb = vec![[0.0f32; 8]; FACE_HIDDEN_DIM];
        let mut f_out = vec![[0.0f32; 8]; FACE_MUSCLE_CHANNELS];
        let ctxs = [
            FaceContext { valence: 0.9, social_smile: 0.8, ..FaceContext::default() },
            FaceContext { arousal: 0.8, surprise: 0.9, ..FaceContext::default() },
            FaceContext { pain: 0.7, effort: 0.9, ..FaceContext::default() },
            FaceContext { disgust: 0.85, ..FaceContext::default() },
            FaceContext { fear: 0.8, heart_norm: 0.9, ..FaceContext::default() },
            FaceContext { valence: -0.8, fatigue: 0.7, ..FaceContext::default() },
            FaceContext { speech_energy: 0.9, speech_open: 0.8, ..FaceContext::default() },
            FaceContext { gaze_x: 0.6, gaze_y: -0.5, ..FaceContext::default() },
        ];
        for lane in 0..8 {
            let a = ctxs[lane].to_array();
            for i in 0..FACE_CONTEXT_DIM {
                f_in[i][lane] = a[i];
            }
        }
        q_face.normalize_batch8(&mut f_in);
        q_face.eval_batch8(&f_in, &mut f_ha, &mut f_hb, &mut f_out);
        let mut f_sq = 0.0f64;
        for lane in 0..8 {
            let ref_st = face.predict(&ctxs[lane]);
            for c in 0..FACE_MUSCLE_CHANNELS {
                let raw = f_out[c][lane];
                let q_val = if crate::face_instinct::is_bipolar_channel(c) {
                    raw.clamp(-1.0, 1.0)
                } else {
                    raw.clamp(0.0, 1.0)
                };
                let d = f64::from(q_val - ref_st.values[c]);
                f_sq += d * d;
            }
        }
        let face_rmse = (f_sq / (8 * FACE_MUSCLE_CHANNELS) as f64).sqrt();
        assert!(face_rmse <= 0.005, "face RMSE {face_rmse:.6} > 0.005");
    }

    #[test]
    fn crowd_bank_enforces_species_isolation_and_lod_stagger() {
        let body = sample_body_instinct(64);
        let face = FaceInstinct::train_default_starter();
        let mut bank = CrowdInstinctBank::new(&face);
        let sp_biped = bank.register_species(RigClass::BipedCore, QuantizedMlp8::from_instinct(&body));
        let sp_quad = bank.register_species(RigClass::Quadruped, QuantizedMlp8::from_instinct(&body));
        bank.reserve_agents(16);

        // Wrong RigClass rejected without mutation.
        let err = bank
            .add_agent_checked(sp_biped, &RigClass::Quadruped, CrowdLod::HeroLod0, &[0.0; IN], FaceContext::default(), 1)
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedCore,
                got: RigClass::Quadruped,
            }
        );
        assert_eq!(bank.agent_count(), 0);

        let a_hero = bank
            .add_agent_checked(sp_biped, &RigClass::BipedCore, CrowdLod::HeroLod0, &[0.1; IN], FaceContext { valence: 0.7, ..FaceContext::default() }, 10)
            .unwrap();
        let a_mid = bank
            .add_agent_checked(sp_biped, &RigClass::BipedCore, CrowdLod::MidLod1, &[0.2; IN], FaceContext::default(), 20)
            .unwrap();
        let a_crowd = bank
            .add_agent_checked(sp_biped, &RigClass::BipedCore, CrowdLod::CrowdLod2, &[0.3; IN], FaceContext::default(), 30)
            .unwrap();
        let a_quad = bank
            .add_agent_checked(sp_quad, &RigClass::Quadruped, CrowdLod::HeroLod0, &[0.4; IN], FaceContext::default(), 40)
            .unwrap();

        // Wrong class on step_species_checked rejected.
        assert_eq!(
            bank.step_species_checked(sp_quad, &RigClass::BipedCore, 1.0 / 120.0).unwrap_err(),
            RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::BipedCore,
            }
        );

        let s0 = bank.step(1.0 / 120.0);
        assert_eq!(s0.total_agents, 4);
        assert!(s0.body_evaluated >= 2); // Hero biped + Hero quad + staggered
        // Quadruped never receives FaceInstinct updates.
        assert_eq!(bank.agent_face_state(a_quad).unwrap(), &FaceMuscleState::neutral());
        assert!(bank.agent_body_output(a_hero).unwrap().iter().all(|v| v.is_finite()));
        assert!(bank.agent_body_output(a_mid).unwrap().iter().all(|v| v.is_finite()));
        assert!(bank.agent_body_output(a_crowd).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn vitals_soa_tracks_effort_fear_thermal_fatigue_spo2_and_sanitizes() {
        let mut vitals = CrowdVitalsSoA::with_agents(4);
        assert_eq!(vitals.len(), 4);
        // Agent 0: resting; Agent 1: hard sprint; Agent 2: high fear; Agent 3: poisoned non-finite.
        assert!(vitals.set_drive(1, 1.0, 0.0, 0.5));
        assert!(vitals.set_drive(2, 0.0, 1.0, 0.8));
        vitals.effort[3] = f32::NAN;
        vitals.fear[3] = f32::INFINITY;
        vitals.arousal[3] = f32::NEG_INFINITY;
        vitals.heart_bpm[3] = f32::NAN;
        vitals.breath_phase[3] = f32::INFINITY;
        vitals.breath_depth[3] = f32::NAN;
        vitals.fatigue[3] = f32::INFINITY;
        vitals.core_temp_c[3] = f32::NAN;
        vitals.dermal_flush[3] = f32::NEG_INFINITY;
        vitals.dermal_sweat[3] = f32::NAN;
        vitals.sp_o2[3] = f32::NAN;

        // First confirm NaN dt still sanitizes every field.
        vitals.step_all(f32::NAN);
        for v in [
            vitals.effort[3],
            vitals.fear[3],
            vitals.arousal[3],
            vitals.heart_bpm[3],
            vitals.breath_phase[3],
            vitals.breath_depth[3],
            vitals.fatigue[3],
            vitals.core_temp_c[3],
            vitals.dermal_flush[3],
            vitals.dermal_sweat[3],
            vitals.sp_o2[3],
        ] {
            assert!(v.is_finite(), "expected finite sanitized vital, got {v}");
        }

        // Advance 60 s at 0.25 s steps.
        for _ in 0..240 {
            vitals.step_all(0.25);
        }
        assert!(vitals.heart_bpm[1] > vitals.heart_bpm[0] + 60.0);
        assert!(vitals.heart_bpm[2] > vitals.heart_bpm[0] + 35.0);
        assert!(vitals.fatigue[1] > 0.35);
        assert!(vitals.core_temp_c[1] > vitals.core_temp_c[0] + 0.3);
        assert!(vitals.dermal_flush[1] > 0.3);
        assert!(vitals.dermal_sweat[1] > 0.2);
        assert!(vitals.breath_depth[1] > vitals.breath_depth[0] + 0.3);
        assert!(vitals.sp_o2[1] < vitals.sp_o2[0]);

        // Verify recovery lowers HR and fatigue once effort stops.
        let peak_hr = vitals.heart_bpm[1];
        let peak_fat = vitals.fatigue[1];
        vitals.set_drive(1, 0.0, 0.0, 0.0);
        for _ in 0..240 {
            vitals.step_all(0.25);
        }
        assert!(vitals.heart_bpm[1] < peak_hr - 30.0);
        assert!(vitals.fatigue[1] < peak_fat);
    }

    #[test]
    fn living_crowd_modulates_face_and_gait_from_vitals() {
        let body = sample_body_instinct(64);
        let face = FaceInstinct::train_default_starter();
        let mut bank = CrowdInstinctBank::new(&face);
        let sp_biped = bank.register_species(RigClass::BipedCore, QuantizedMlp8::from_instinct(&body));
        bank.reserve_agents(2);

        let a_rest = bank
            .add_agent_checked(sp_biped, &RigClass::BipedCore, CrowdLod::HeroLod0, &[0.1; IN], FaceContext::default(), 1)
            .unwrap();
        let a_sprint = bank
            .add_agent_checked(sp_biped, &RigClass::BipedCore, CrowdLod::HeroLod0, &[0.1; IN], FaceContext::default(), 2)
            .unwrap();
        assert!(bank.set_agent_drive(a_sprint, 1.0, 0.4, 0.7));

        for _ in 0..120 {
            let st = bank.step_living_crowd(0.1);
            assert_eq!(st.total_agents, 2);
            assert_eq!(st.face_evaluated, 2);
        }

        let ctx_rest = bank.agent_face_context(a_rest).unwrap();
        let ctx_sprint = bank.agent_face_context(a_sprint).unwrap();
        assert!(ctx_sprint.heart_norm > ctx_rest.heart_norm + 0.5);
        assert!(ctx_sprint.effort > 0.99);
        assert!(ctx_sprint.fatigue > 0.1);
        assert_ne!(ctx_sprint.breath_phase, ctx_rest.breath_phase);
        assert!(bank.agent_gait_drive(a_sprint).unwrap() > 0.6);
        assert!(bank.agent_gait_drive(a_rest).unwrap() < 0.01);
        assert_ne!(
            bank.agent_face_state(a_sprint).unwrap(),
            bank.agent_face_state(a_rest).unwrap()
        );
    }

    #[test]
    fn multi_species_route_isolation_and_checked_step_zero_mutation() {
        let body = sample_body_instinct(64);
        let face = FaceInstinct::train_default_starter();
        let mut bank = CrowdInstinctBank::new(&face);

        let sp_core = bank.register_species(RigClass::BipedCore, QuantizedMlp8::from_instinct(&body));
        let sp_face = bank.register_species(RigClass::BipedFace, QuantizedMlp8::from_face_instinct(&face));
        let sp_anat = bank.register_species(RigClass::BipedAnatomy, QuantizedMlp8::from_instinct(&body));
        let sp_quad = bank.register_species(RigClass::Quadruped, QuantizedMlp8::from_instinct(&body));
        let sp_avian = bank.register_species(RigClass::Avian, QuantizedMlp8::from_instinct(&body));
        let sp_arach = bank.register_species(RigClass::Arachnid, QuantizedMlp8::from_instinct(&body));
        bank.reserve_agents(6);

        let a_core = bank.add_agent_checked(sp_core, &RigClass::BipedCore, CrowdLod::HeroLod0, &[0.1; IN], FaceContext::default(), 1).unwrap();
        let a_face = bank.add_agent_checked(sp_face, &RigClass::BipedFace, CrowdLod::HeroLod0, &[0.1; FACE_CONTEXT_DIM], FaceContext::default(), 2).unwrap();
        let a_anat = bank.add_agent_checked(sp_anat, &RigClass::BipedAnatomy, CrowdLod::HeroLod0, &[0.1; IN], FaceContext::default(), 3).unwrap();
        let a_quad = bank.add_agent_checked(sp_quad, &RigClass::Quadruped, CrowdLod::HeroLod0, &[0.2; IN], FaceContext::default(), 4).unwrap();
        let a_avian = bank.add_agent_checked(sp_avian, &RigClass::Avian, CrowdLod::HeroLod0, &[0.3; IN], FaceContext::default(), 5).unwrap();
        let a_arach = bank.add_agent_checked(sp_arach, &RigClass::Arachnid, CrowdLod::HeroLod0, &[0.4; IN], FaceContext::default(), 6).unwrap();

        let h_core = bank.species_schema_hash(sp_core).unwrap();
        let h_face = bank.species_schema_hash(sp_face).unwrap();
        let h_anat = bank.species_schema_hash(sp_anat).unwrap();
        let h_quad = bank.species_schema_hash(sp_quad).unwrap();
        let h_avian = bank.species_schema_hash(sp_avian).unwrap();
        let h_arach = bank.species_schema_hash(sp_arach).unwrap();

        assert_eq!(bank.find_species_by_namespace("/rig/biped/face"), Some(sp_face));
        assert_eq!(bank.find_species_by_namespace("/rig/avian"), Some(sp_avian));
        assert_eq!(bank.agent_rig_class(a_avian), Some(&RigClass::Avian));

        // Happy-path checked routing.
        assert_eq!(bank.route_agent_checked(a_core, "/rig/biped/core", &RigClass::BipedCore, Some(h_core)), Ok(sp_core));
        assert_eq!(bank.route_agent_checked(a_face, "/rig/biped/face", &RigClass::BipedFace, Some(h_face)), Ok(sp_face));
        assert_eq!(bank.route_agent_checked(a_anat, "/rig/biped/anatomy", &RigClass::BipedAnatomy, Some(h_anat)), Ok(sp_anat));
        assert_eq!(bank.route_agent_checked(a_quad, "/rig/quadruped", &RigClass::Quadruped, Some(h_quad)), Ok(sp_quad));
        assert_eq!(bank.route_agent_checked(a_avian, "/rig/avian", &RigClass::Avian, Some(h_avian)), Ok(sp_avian));
        assert_eq!(bank.route_agent_checked(a_arach, "/rig/arachnid", &RigClass::Arachnid, Some(h_arach)), Ok(sp_arach));

        // Cross-species dispatches MUST return ClassMismatch (even when target_class echoes the agent).
        assert_eq!(
            bank.route_agent_checked(a_quad, "/rig/biped/anatomy", &RigClass::Quadruped, None),
            Err(RigError::ClassMismatch { expected: RigClass::Quadruped, got: RigClass::BipedAnatomy })
        );
        assert_eq!(
            bank.route_agent_checked(a_arach, "/rig/biped/core", &RigClass::Arachnid, None),
            Err(RigError::ClassMismatch { expected: RigClass::Arachnid, got: RigClass::BipedCore })
        );
        assert_eq!(
            bank.route_agent_checked(a_quad, "/rig/biped/anatomy", &RigClass::BipedAnatomy, Some(h_anat)),
            Err(RigError::ClassMismatch { expected: RigClass::Quadruped, got: RigClass::BipedAnatomy })
        );
        assert_eq!(
            bank.route_agent_checked(a_core, "/rig/biped/core", &RigClass::BipedCore, Some(h_core ^ 1)),
            Err(RigError::SchemaMismatch { expected: h_core, got: h_core ^ 1 })
        );

        let vitals_before = bank.vitals().clone();
        let frame_before = bank.frame;
        let out_before = bank.agent_body_output(a_core).unwrap().to_vec();
        let face_before = *bank.agent_face_state(a_core).unwrap();
        let gait_before = bank.agent_gait_drive(a_core).unwrap();

        let bad_routes = [
            (sp_core, "/rig/biped/core", &RigClass::BipedCore, Some(h_core)),
            (sp_quad, "/rig/biped/anatomy", &RigClass::Quadruped, None),
        ];
        assert_eq!(
            bank.step_multi_species_checked(1.0 / 120.0, &bad_routes),
            Err(RigError::ClassMismatch { expected: RigClass::Quadruped, got: RigClass::BipedAnatomy })
        );
        assert_eq!(bank.frame, frame_before);
        assert_eq!(bank.vitals(), &vitals_before);
        assert_eq!(bank.agent_body_output(a_core).unwrap(), out_before.as_slice());
        assert_eq!(bank.agent_face_state(a_core).unwrap(), &face_before);
        assert_eq!(bank.agent_gait_drive(a_core).unwrap(), gait_before);

        let good_routes = [
            (sp_core, "/rig/biped/core", &RigClass::BipedCore, Some(h_core)),
            (sp_face, "/rig/biped/face", &RigClass::BipedFace, Some(h_face)),
            (sp_anat, "/rig/biped/anatomy", &RigClass::BipedAnatomy, Some(h_anat)),
            (sp_quad, "/rig/quadruped", &RigClass::Quadruped, Some(h_quad)),
            (sp_avian, "/rig/avian", &RigClass::Avian, Some(h_avian)),
            (sp_arach, "/rig/arachnid", &RigClass::Arachnid, Some(h_arach)),
        ];
        let stats = bank.step_multi_species_checked(1.0 / 120.0, &good_routes).unwrap();
        assert_eq!(stats.total_agents, 6);
        assert_eq!(stats.body_evaluated, 6);
        assert_eq!(stats.face_evaluated, 1); // Only BipedCore runs the bank's auxiliary face MLP.
        assert_eq!(bank.agent_face_state(a_quad).unwrap(), &FaceMuscleState::neutral());
        assert_eq!(bank.agent_face_state(a_avian).unwrap(), &FaceMuscleState::neutral());
        assert_eq!(bank.agent_face_state(a_arach).unwrap(), &FaceMuscleState::neutral());
        assert_eq!(bank.agent_face_state(a_anat).unwrap(), &FaceMuscleState::neutral());
    }
}
