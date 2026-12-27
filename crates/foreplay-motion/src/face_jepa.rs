// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! **FaceJEPA + EGM + Soma `.craft`** (`MPL-2.0`, `#![forbid(unsafe_code)]`):
//! Joint-Embedding Predictive Architecture for anticipatory 65-channel facial
//! motion dynamics, Equilibrium Graph Machine anatomical constraints, and
//! zero-backprop shareable Soma `.craft` (`< 4 KB`) character personality deltas.

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use crate::face_dynamics::SpeechVisemeDriver;
use crate::face_instinct::{
    FACE_CONTEXT_DIM, FACE_MUSCLE_CHANNELS, FaceContext, FaceMuscleState, is_bipolar_channel,
};
use crate::rig_instinct::{RigClass, RigError};

/// Binary magic header for serialized [`FaceJepa`] weights (`FPJEPA01`).
pub const JEPA_MAGIC: &[u8; 8] = b"FPJEPA01";
/// Binary magic header for compact shareable [`SomaFaceCraft`] deltas (`FPCRAFT1`).
pub const CRAFT_MAGIC: &[u8; 8] = b"FPCRAFT1";
/// Latent manifold dimensionality of [`FaceJepa`].
pub const JEPA_LATENT_DIM: usize = 24;
/// Low-rank factorization rank for [`SomaFaceCraft`] (`65 × 4` by `4 × 24`).
pub const CRAFT_RANK: usize = 4;

const JEPA_VERSION: u8 = 1;
const CRAFT_VERSION: u8 = 1;

const ENC_IN_DIM: usize = FACE_MUSCLE_CHANNELS * 2 + FACE_CONTEXT_DIM; // 146
const ENC_HIDDEN_DIM: usize = 32;
const PRED_IN_DIM: usize = JEPA_LATENT_DIM + FACE_CONTEXT_DIM + 1; // 41
const PRED_HIDDEN_DIM: usize = 24;
const DEC_HIDDEN_DIM: usize = 32;

const EMA_DECAY: f32 = 0.985;
const MAX_CRAFT_NAME_BYTES: usize = 128;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn clean_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// 4-way unrolled `dst[i] += alpha * src[i]` that auto-vectorizes to FMA.
#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    let mut cd = dst.chunks_exact_mut(4);
    let cs = src.chunks_exact(4);
    let rs = cs.remainder();
    for (xd, xs) in cd.by_ref().zip(cs) {
        xd[0] += alpha * xs[0];
        xd[1] += alpha * xs[1];
        xd[2] += alpha * xs[2];
        xd[3] += alpha * xs[3];
    }
    for (xd, &xs) in cd.into_remainder().iter_mut().zip(rs.iter()) {
        *xd += alpha * xs;
    }
}

#[inline]
fn sanitize_dt(dt_s: f32) -> f32 {
    if dt_s.is_finite() && dt_s > 0.0 {
        dt_s.clamp(0.0, 0.25)
    } else {
        0.0
    }
}

#[inline]
fn dt_gate(dt_s: f32) -> f32 {
    let dt = sanitize_dt(dt_s);
    if dt <= 1e-6 {
        0.0
    } else {
        (dt * 30.0).clamp(0.05, 2.5)
    }
}

/// Deterministic XorShift64 PRNG for zero-dependency training & initialization.
#[derive(Clone, Copy, Debug)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed ^ 0xD1B5_4A32_D192_ED03
        };
        Self(if s == 0 { 1 } else { s })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_signed(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

// ============================================================================
// 1. Equilibrium Graph Machine (EGM) Anatomical Constraints
// ============================================================================

/// Convex + pairwise-coupling anatomical equilibrium constraints over the
/// 65-channel [`FaceMuscleState`].
///
/// Models an explicit non-negative violation energy `E(m) >= 0` and provides a
/// closed-form, idempotent, `< 0.5 µs` projection onto the anatomically valid
/// facial manifold.
#[derive(Clone, Copy, Debug, Default)]
pub struct EgmFaceConstraints;

impl EgmFaceConstraints {
    const JAW_SEAL_START: f32 = 0.15;
    const JAW_SEAL_SPAN: f32 = 0.55;
    const SMILE_GUARD_THRESH: f32 = 0.35;
    const ACTIVE_BLINK_THRESH: f32 = 0.55;
    const TONGUE_JAW_MIN: f32 = 0.12;
    const TONGUE_CLOSED_CAP: f32 = 0.25;
    const CHEEK_SUM_MAX: f32 = 1.15;
    const BROW_FIGHT_SUM_MAX: f32 = 1.45;

    #[inline]
    fn max_lip_seal(jaw_open: f32) -> f32 {
        if jaw_open <= Self::JAW_SEAL_START {
            1.0
        } else {
            let t = ((jaw_open - Self::JAW_SEAL_START) / Self::JAW_SEAL_SPAN).clamp(0.0, 1.0);
            let rem = 1.0 - t;
            rem * rem
        }
    }

    #[inline]
    fn open_eye_smile_limits(smile: f32) -> (f32, f32) {
        let t = ((smile - Self::SMILE_GUARD_THRESH) / (1.0 - Self::SMILE_GUARD_THRESH))
            .clamp(0.0, 1.0);
        // Preserves full Duchenne `big_smile` (zygo=0.96, oculi=0.65 -> cap=0.68)
        // while capping evil/squinted over-closure (`oculi=0.95` or drooping lids).
        let max_oculi = 1.0 - 0.34 * t;
        let max_blink = Self::ACTIVE_BLINK_THRESH - 0.33 * t;
        (max_oculi, max_blink)
    }

    #[inline]
    fn max_tongue_out(jaw_open: f32) -> f32 {
        if jaw_open >= Self::TONGUE_JAW_MIN {
            1.0
        } else {
            let frac = (jaw_open / Self::TONGUE_JAW_MIN).clamp(0.0, 1.0);
            Self::TONGUE_CLOSED_CAP * frac
        }
    }

    /// Evaluates the non-negative anatomical violation energy `E(m)`.
    ///
    /// Returns `0.0` for neutral and anatomically valid expressions, and a
    /// strictly positive scalar for out-of-range, non-finite, or physically
    /// contradictory muscle combinations.
    #[must_use]
    pub fn energy(state: &FaceMuscleState) -> f32 {
        let mut e = 0.0f32;
        let mut v = [0.0f32; FACE_MUSCLE_CHANNELS];

        // 1. Finiteness and unipolar/bipolar range bounds.
        for (i, &raw) in state.values.iter().enumerate() {
            if !raw.is_finite() {
                e += 10.0;
                v[i] = 0.0;
                continue;
            }
            if is_bipolar_channel(i) {
                let clamped = raw.clamp(-1.0, 1.0);
                let excess = (raw - clamped).abs();
                if excess > 0.0 {
                    e += 4.0 * excess * excess;
                }
                v[i] = clamped;
            } else {
                let clamped = raw.clamp(0.0, 1.0);
                let excess = (raw - clamped).abs();
                if excess > 0.0 {
                    e += 4.0 * excess * excess;
                }
                v[i] = clamped;
            }
        }

        // 2. Mouth jaw vs lip seal conflict (`lip_press` 40,41 & `lips_together` 44,45).
        let jaw_open = v[57];
        if jaw_open > Self::JAW_SEAL_START {
            let cap = Self::max_lip_seal(jaw_open);
            for idx in [40usize, 41, 44, 45] {
                if v[idx] > cap {
                    let diff = v[idx] - cap;
                    e += 2.5 * diff * diff;
                }
            }
        }

        // 3. Open-eye smile guard (zygomaticus_major 16/17 vs blink 10/11 & oculi 8/9).
        for (smile_i, blink_i, oculi_i) in [(16usize, 10usize, 8usize), (17, 11, 9)] {
            let smile = v[smile_i];
            let blink = v[blink_i];
            let oculi = v[oculi_i];
            if smile > Self::SMILE_GUARD_THRESH && blink < Self::ACTIVE_BLINK_THRESH {
                let (max_oculi, max_blink) = Self::open_eye_smile_limits(smile);
                if oculi > max_oculi {
                    let diff = oculi - max_oculi;
                    e += 2.5 * diff * diff;
                }
                if blink > max_blink {
                    let diff = blink - max_blink;
                    e += 2.5 * diff * diff;
                }
            }
        }

        // 4. Tongue vs closed jaw/teeth conflict (`tongue_out` 62 vs `jaw_open` 57).
        if jaw_open < Self::TONGUE_JAW_MIN {
            let cap = Self::max_tongue_out(jaw_open);
            if v[62] > cap {
                let diff = v[62] - cap;
                e += 3.0 * diff * diff;
            }
        }

        // 5. Cheek puff vs cheek suck conflict (`30/32`, `31/33`).
        for (puff_i, suck_i) in [(30usize, 32usize), (31, 33)] {
            let sum = v[puff_i] + v[suck_i];
            if sum > Self::CHEEK_SUM_MAX {
                let diff = sum - Self::CHEEK_SUM_MAX;
                e += 1.5 * diff * diff;
            }
        }

        // 6. Opposing brow fight coupling (`frontalis_inner` 0/1 vs `corrugator` 4/5).
        for (up_i, dn_i) in [(0usize, 4usize), (1, 5)] {
            let sum = v[up_i] + v[dn_i];
            if sum > Self::BROW_FIGHT_SUM_MAX {
                let diff = sum - Self::BROW_FIGHT_SUM_MAX;
                e += 2.0 * diff * diff;
            }
        }

        if e.is_finite() && e > 0.0 { e } else { 0.0 }
    }

    /// Projects `state` onto the anatomically valid facial manifold.
    ///
    /// Strictly non-increasing in violation energy (`energy(project(s)) <= energy(s)`),
    /// idempotent, zero-allocation, and guaranteed finite.
    #[must_use]
    pub fn project(state: &FaceMuscleState) -> FaceMuscleState {
        let mut out = state.clamped();
        let v = &mut out.values;

        // 1. Mouth jaw vs lip seal conflict.
        let jaw_open = v[57];
        if jaw_open > Self::JAW_SEAL_START {
            let cap = Self::max_lip_seal(jaw_open);
            for idx in [40usize, 41, 44, 45] {
                if v[idx] > cap {
                    v[idx] = cap;
                }
            }
        }

        // 2. Open-eye smile guard (only suppresses involuntary squint/drape when not blinking).
        for (smile_i, blink_i, oculi_i) in [(16usize, 10usize, 8usize), (17, 11, 9)] {
            let smile = v[smile_i];
            let blink = v[blink_i];
            if smile > Self::SMILE_GUARD_THRESH && blink < Self::ACTIVE_BLINK_THRESH {
                let (max_oculi, max_blink) = Self::open_eye_smile_limits(smile);
                if v[oculi_i] > max_oculi {
                    v[oculi_i] = max_oculi;
                }
                if v[blink_i] > max_blink {
                    v[blink_i] = max_blink;
                }
            }
        }

        // 3. Tongue vs closed jaw/teeth physical bound.
        if jaw_open < Self::TONGUE_JAW_MIN {
            let cap = Self::max_tongue_out(jaw_open);
            if v[62] > cap {
                v[62] = cap;
            }
        }

        // 4. Orthogonal half-space projection for cheek puff vs cheek suck.
        for (puff_i, suck_i) in [(30usize, 32usize), (31, 33)] {
            let sum = v[puff_i] + v[suck_i];
            if sum > Self::CHEEK_SUM_MAX {
                let half = 0.5 * (sum - Self::CHEEK_SUM_MAX);
                v[puff_i] = (v[puff_i] - half).clamp(0.0, 1.0);
                v[suck_i] = (v[suck_i] - half).clamp(0.0, 1.0);
            }
        }

        // 5. Orthogonal half-space projection for extreme opposing brow fights.
        for (up_i, dn_i) in [(0usize, 4usize), (1, 5)] {
            let sum = v[up_i] + v[dn_i];
            if sum > Self::BROW_FIGHT_SUM_MAX {
                let half = 0.5 * (sum - Self::BROW_FIGHT_SUM_MAX);
                v[up_i] = (v[up_i] - half).clamp(0.0, 1.0);
                v[dn_i] = (v[dn_i] - half).clamp(0.0, 1.0);
            }
        }

        out
    }
}

// ============================================================================
// 2. Compact Stack-Only MLP Building Blocks + LayerNorm
// ============================================================================

#[inline]
fn layer_norm_forward<const N: usize>(u: &[f32; N]) -> ([f32; N], f32) {
    let inv_n = 1.0 / (N as f32);
    let mut mean = 0.0f32;
    for &x in u {
        mean += clean_finite(x, 0.0);
    }
    mean *= inv_n;

    let mut var = 0.0f32;
    for &x in u {
        let d = clean_finite(x, 0.0) - mean;
        var += d * d;
    }
    var *= inv_n;

    let inv_std = 1.0 / (var + 1e-4).sqrt();
    let mut out = [0.0f32; N];
    for i in 0..N {
        out[i] = (clean_finite(u[i], 0.0) - mean) * inv_std;
    }
    (out, inv_std)
}

#[inline]
fn layer_norm_backward<const N: usize>(
    dout: &[f32; N],
    out: &[f32; N],
    inv_std: f32,
) -> [f32; N] {
    let inv_n = 1.0 / (N as f32);
    let mut mean_dy = 0.0f32;
    let mut mean_dy_y = 0.0f32;
    for i in 0..N {
        mean_dy += dout[i];
        mean_dy_y += dout[i] * out[i];
    }
    mean_dy *= inv_n;
    mean_dy_y *= inv_n;

    let mut du = [0.0f32; N];
    for i in 0..N {
        du[i] = inv_std * (dout[i] - mean_dy - out[i] * mean_dy_y);
    }
    du
}

#[derive(Clone, Debug, PartialEq)]
struct Mlp2 {
    in_dim: usize,
    hid_dim: usize,
    out_dim: usize,
    w1: Vec<f32>, // hid_dim * in_dim
    b1: Vec<f32>, // hid_dim
    w2: Vec<f32>, // out_dim * hid_dim
    b2: Vec<f32>, // out_dim
}

impl Mlp2 {
    fn xavier(in_dim: usize, hid_dim: usize, out_dim: usize, rng: &mut Rng64, out_scale: f32) -> Self {
        let lim1 = (6.0f32 / (in_dim + hid_dim) as f32).sqrt();
        let lim2 = (6.0f32 / (hid_dim + out_dim) as f32).sqrt() * out_scale;
        let w1 = (0..hid_dim * in_dim)
            .map(|_| rng.next_signed() * lim1)
            .collect();
        let b1 = vec![0.0; hid_dim];
        let w2 = (0..out_dim * hid_dim)
            .map(|_| rng.next_signed() * lim2)
            .collect();
        let b2 = vec![0.0; out_dim];
        Self {
            in_dim,
            hid_dim,
            out_dim,
            w1,
            b1,
            w2,
            b2,
        }
    }

    #[inline]
    fn forward_stack<const IN: usize, const HID: usize, const OUT: usize>(
        &self,
        x: &[f32; IN],
    ) -> ([f32; HID], [f32; OUT]) {
        let mut h = [0.0f32; HID];
        crate::instinct::matvec_f32_rows4(&self.w1, &self.b1, x, &mut h, false);
        for v in &mut h {
            *v = v.tanh();
        }
        let mut y = [0.0f32; OUT];
        crate::instinct::matvec_f32_rows4(&self.w2, &self.b2, &h, &mut y, false);
        (h, y)
    }

    fn ema_update_from(&mut self, src: &Self, decay: f32) {
        let keep = decay.clamp(0.0, 1.0);
        let take = 1.0 - keep;
        for (dst, &s) in self.w1.iter_mut().zip(&src.w1) {
            *dst = keep * *dst + take * s;
        }
        for (dst, &s) in self.b1.iter_mut().zip(&src.b1) {
            *dst = keep * *dst + take * s;
        }
        for (dst, &s) in self.w2.iter_mut().zip(&src.w2) {
            *dst = keep * *dst + take * s;
        }
        for (dst, &s) in self.b2.iter_mut().zip(&src.b2) {
            *dst = keep * *dst + take * s;
        }
    }

    fn write_bytes(&self, out: &mut Vec<u8>) {
        for &v in &self.w1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn read_bytes(
        cursor: &mut ByteReader<'_>,
        in_dim: usize,
        hid_dim: usize,
        out_dim: usize,
    ) -> Result<Self, String> {
        let w1 = cursor.read_f32_vec(hid_dim * in_dim)?;
        let b1 = cursor.read_f32_vec(hid_dim)?;
        let w2 = cursor.read_f32_vec(out_dim * hid_dim)?;
        let b2 = cursor.read_f32_vec(out_dim)?;
        Ok(Self {
            in_dim,
            hid_dim,
            out_dim,
            w1,
            b1,
            w2,
            b2,
        })
    }
}

struct MlpAdam {
    gw1: Vec<f32>,
    gb1: Vec<f32>,
    gw2: Vec<f32>,
    gb2: Vec<f32>,
    mw1: Vec<f32>,
    vw1: Vec<f32>,
    mb1: Vec<f32>,
    vb1: Vec<f32>,
    mw2: Vec<f32>,
    vw2: Vec<f32>,
    mb2: Vec<f32>,
    vb2: Vec<f32>,
}

impl MlpAdam {
    fn new(mlp: &Mlp2) -> Self {
        let nw1 = mlp.w1.len();
        let nb1 = mlp.b1.len();
        let nw2 = mlp.w2.len();
        let nb2 = mlp.b2.len();
        Self {
            gw1: vec![0.0; nw1],
            gb1: vec![0.0; nb1],
            gw2: vec![0.0; nw2],
            gb2: vec![0.0; nb2],
            mw1: vec![0.0; nw1],
            vw1: vec![0.0; nw1],
            mb1: vec![0.0; nb1],
            vb1: vec![0.0; nb1],
            mw2: vec![0.0; nw2],
            vw2: vec![0.0; nw2],
            mb2: vec![0.0; nb2],
            vb2: vec![0.0; nb2],
        }
    }

    fn zero_grad(&mut self) {
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw2.fill(0.0);
        self.gb2.fill(0.0);
    }

    fn accumulate<const IN: usize, const HID: usize, const OUT: usize>(
        &mut self,
        mlp: &Mlp2,
        x: &[f32; IN],
        h: &[f32; HID],
        dy: &[f32; OUT],
        dx_out: Option<&mut [f32; IN]>,
    ) {
        let mut dh = [0.0f32; HID];
        for o in 0..OUT {
            let d = dy[o];
            self.gb2[o] += d;
            let grow = &mut self.gw2[o * HID..(o + 1) * HID];
            let wrow = &mlp.w2[o * HID..(o + 1) * HID];
            axpy_f32(grow, h, d);
            axpy_f32(&mut dh, wrow, d);
        }

        let mut dpre = [0.0f32; HID];
        for i in 0..HID {
            let dp = dh[i] * (1.0 - h[i] * h[i]);
            dpre[i] = dp;
            self.gb1[i] += dp;
            let grow = &mut self.gw1[i * IN..(i + 1) * IN];
            axpy_f32(grow, x, dp);
        }

        if let Some(dx) = dx_out {
            for i in 0..HID {
                let dp = dpre[i];
                let wrow = &mlp.w1[i * IN..(i + 1) * IN];
                axpy_f32(dx, wrow, dp);
            }
        }
    }

    fn step(&mut self, mlp: &mut Mlp2, lr: f32, weight_decay: f32, b1_corr: f32, b2_corr: f32) {
        adam_update(
            &mut mlp.w1,
            &self.gw1,
            &mut self.mw1,
            &mut self.vw1,
            lr,
            weight_decay,
            b1_corr,
            b2_corr,
        );
        adam_update(
            &mut mlp.b1,
            &self.gb1,
            &mut self.mb1,
            &mut self.vb1,
            lr,
            0.0,
            b1_corr,
            b2_corr,
        );
        adam_update(
            &mut mlp.w2,
            &self.gw2,
            &mut self.mw2,
            &mut self.vw2,
            lr,
            weight_decay,
            b1_corr,
            b2_corr,
        );
        adam_update(
            &mut mlp.b2,
            &self.gb2,
            &mut self.mb2,
            &mut self.vb2,
            lr,
            0.0,
            b1_corr,
            b2_corr,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_update(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    weight_decay: f32,
    b1_corr: f32,
    b2_corr: f32,
) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    for i in 0..params.len() {
        let g = clean_finite(grads[i], 0.0).clamp(-4.0, 4.0);
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * g;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * g * g;
        let m_hat = m[i] / b1_corr;
        let v_hat = v[i] / b2_corr;
        let step = lr * (m_hat / (v_hat.sqrt() + EPS) + weight_decay * params[i]);
        let next = params[i] - step;
        if next.is_finite() {
            params[i] = next;
        }
    }
}

// ============================================================================
// 3. Binary Reader Helper (Zero-Panic, Strict Finite Validation)
// ============================================================================

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "binary read overflow".to_string())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "unexpected EOF while decoding binary payload".to_string())?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let b = self.read_bytes(1)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        let val = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !val.is_finite() {
            return Err("non-finite f32 encountered in binary payload".to_string());
        }
        Ok(val)
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "float array length overflow".to_string())?;
        if self.remaining() < byte_len {
            return Err("truncated float array in binary payload".to_string());
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }
}

// ============================================================================
// 4. FaceJEPA: Self-Supervised Anticipatory Facial Latent Dynamics
// ============================================================================

/// Summary metrics produced by [`FaceJepa::train_unlabeled_sequences`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JepaTrainReport {
    pub initial_pred_loss: f32,
    pub final_pred_loss: f32,
    pub initial_recon_rms: f32,
    pub final_recon_rms: f32,
    pub latent_min_std: f32,
    pub frames_seen: usize,
}

/// Joint-Embedding Predictive Architecture for 65-channel facial motion.
///
/// Consists of:
/// - Context encoder `E_θ`: `[state_t (65), vel_t (65), ctx_t (16)] -> z_t ∈ R^24`
/// - EMA target encoder `E_ξ`: collapse-free self-supervised training target
/// - Action-conditioned latent dynamics predictor `P_φ`: `[z_t (24), ctx (16), dt_s (1)] -> Δz`
/// - Manifold decoder `D_ψ`: `z_t (24) -> FaceMuscleState (65)`
#[derive(Clone, Debug, PartialEq)]
pub struct FaceJepa {
    encoder: Mlp2,
    ema_encoder: Mlp2,
    predictor: Mlp2,
    decoder: Mlp2,
}

#[derive(Clone, Copy)]
struct TrainTransition {
    x_cur: [f32; ENC_IN_DIM],
    x_next: [f32; ENC_IN_DIM],
    action_ctx: [f32; FACE_CONTEXT_DIM],
    target_state: [f32; FACE_MUSCLE_CHANNELS],
}

fn build_encoder_input(
    state: &FaceMuscleState,
    prev: &FaceMuscleState,
    ctx: &FaceContext,
) -> [f32; ENC_IN_DIM] {
    // It has never seen a tongue drawn back (`tongue_out` below 0).
    let [cur, prv] = [state, prev].map(|s| {
        let mut s = s.clamped();
        s.values[62] = s.values[62].max(0.0);
        s
    });
    let c = ctx.sanitized().to_array();
    let mut x = [0.0f32; ENC_IN_DIM];
    let mut i = 0usize;
    while i < FACE_MUSCLE_CHANNELS {
        x[i] = cur.values[i];
        x[FACE_MUSCLE_CHANNELS + i] = (cur.values[i] - prv.values[i]).clamp(-1.0, 1.0);
        i += 1;
    }
    let base = FACE_MUSCLE_CHANNELS * 2;
    let mut j = 0usize;
    while j < FACE_CONTEXT_DIM {
        x[base + j] = c[j];
        j += 1;
    }
    x
}

fn build_predictor_input(
    z: &[f32; JEPA_LATENT_DIM],
    ctx: &[f32; FACE_CONTEXT_DIM],
    dt_s: f32,
) -> [f32; PRED_IN_DIM] {
    let mut x = [0.0f32; PRED_IN_DIM];
    let mut i = 0usize;
    while i < JEPA_LATENT_DIM {
        x[i] = clean_finite(z[i], 0.0).clamp(-6.0, 6.0);
        i += 1;
    }
    let mut j = 0usize;
    while j < FACE_CONTEXT_DIM {
        x[JEPA_LATENT_DIM + j] = clean_finite(ctx[j], 0.0).clamp(-1.0, 1.0);
        j += 1;
    }
    x[JEPA_LATENT_DIM + FACE_CONTEXT_DIM] = (sanitize_dt(dt_s) * 30.0).clamp(0.0, 4.0);
    x
}

impl FaceJepa {
    fn initialized(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let encoder = Mlp2::xavier(ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM, &mut rng, 1.0);
        let ema_encoder = encoder.clone();
        let predictor = Mlp2::xavier(PRED_IN_DIM, PRED_HIDDEN_DIM, JEPA_LATENT_DIM, &mut rng, 1.0);
        let decoder = Mlp2::xavier(
            JEPA_LATENT_DIM,
            DEC_HIDDEN_DIM,
            FACE_MUSCLE_CHANNELS,
            &mut rng,
            0.8,
        );
        Self {
            encoder,
            ema_encoder,
            predictor,
            decoder,
        }
    }

    #[inline]
    fn encode_array(enc: &Mlp2, x: &[f32; ENC_IN_DIM]) -> ([f32; ENC_HIDDEN_DIM], [f32; JEPA_LATENT_DIM], f32) {
        let (h, u) = enc.forward_stack::<ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM>(x);
        let (z, inv_std) = layer_norm_forward(&u);
        (h, z, inv_std)
    }

    #[inline]
    fn predict_array(
        &self,
        z: &[f32; JEPA_LATENT_DIM],
        ctx_arr: &[f32; FACE_CONTEXT_DIM],
        dt_s: f32,
    ) -> ([f32; PRED_IN_DIM], [f32; PRED_HIDDEN_DIM], [f32; JEPA_LATENT_DIM], f32, f32) {
        let gate = dt_gate(dt_s);
        let x_p = build_predictor_input(z, ctx_arr, dt_s);
        let (h_p, delta_z) = self
            .predictor
            .forward_stack::<PRED_IN_DIM, PRED_HIDDEN_DIM, JEPA_LATENT_DIM>(&x_p);
        let mut u_p = [0.0f32; JEPA_LATENT_DIM];
        for d in 0..JEPA_LATENT_DIM {
            u_p[d] = clean_finite(z[d], 0.0) + gate * delta_z[d];
        }
        let (z_next, inv_std) = layer_norm_forward(&u_p);
        (x_p, h_p, z_next, inv_std, gate)
    }

    #[inline]
    fn decode_raw(&self, z: &[f32; JEPA_LATENT_DIM]) -> [f32; FACE_MUSCLE_CHANNELS] {
        let mut z_clean = [0.0f32; JEPA_LATENT_DIM];
        for d in 0..JEPA_LATENT_DIM {
            z_clean[d] = clean_finite(z[d], 0.0).clamp(-6.0, 6.0);
        }
        let (_, y) = self
            .decoder
            .forward_stack::<JEPA_LATENT_DIM, DEC_HIDDEN_DIM, FACE_MUSCLE_CHANNELS>(&z_clean);
        y
    }

    /// Computes base decoded values with gain + asymmetry applied, prior to
    /// Soma `.craft` low-rank/bias delta and EGM projection.
    #[inline]
    fn decode_pre_delta(
        &self,
        z: &[f32; JEPA_LATENT_DIM],
        expressiveness: f32,
        asymmetry_bias: f32,
    ) -> [f32; FACE_MUSCLE_CHANNELS] {
        let mut y = self.decode_raw(z);
        let gain = clean_finite(expressiveness, 1.0).clamp(0.25, 1.60);
        for v in &mut y {
            *v *= gain;
        }
        let asym = clean_finite(asymmetry_bias, 0.0).clamp(-0.35, 0.35);
        if asym.abs() > 1e-6 {
            let smile_amp = 0.5 * (y[16].max(0.0) + y[17].max(0.0));
            y[16] += asym * 0.35 * smile_amp;
            y[17] -= asym * 0.35 * smile_amp;
            y[28] += asym * 0.20 * smile_amp;
            y[29] -= asym * 0.20 * smile_amp;
        }
        y
    }

    /// Encodes `(state, prev, ctx)` into the 24-dimensional LayerNorm latent space.
    #[must_use]
    pub fn encode(
        &self,
        state: &FaceMuscleState,
        prev: &FaceMuscleState,
        ctx: &FaceContext,
    ) -> [f32; JEPA_LATENT_DIM] {
        let x = build_encoder_input(state, prev, ctx);
        let (_, z, _) = Self::encode_array(&self.encoder, &x);
        z
    }

    /// Predicts the next latent state `ẑ_{t+1} = norm(z_t + dt_gate * Δz)`
    /// conditioned on `ctx` and `dt_s`.
    #[must_use]
    pub fn predict_next_latent(
        &self,
        z: &[f32; JEPA_LATENT_DIM],
        ctx: &FaceContext,
        dt_s: f32,
    ) -> [f32; JEPA_LATENT_DIM] {
        let dt = sanitize_dt(dt_s);
        if dt <= 1e-6 {
            let (z_norm, _) = layer_norm_forward(z);
            return z_norm;
        }
        let ctx_arr = ctx.sanitized().to_array();
        let (_, _, z_next, _, _) = self.predict_array(z, &ctx_arr, dt);
        z_next
    }

    /// Decodes a 24-dimensional latent vector into an EGM-projected 65-channel
    /// [`FaceMuscleState`], optionally applying a [`SomaFaceCraft`] personality delta.
    #[must_use]
    pub fn decode(
        &self,
        z: &[f32; JEPA_LATENT_DIM],
        craft: Option<&SomaFaceCraft>,
    ) -> FaceMuscleState {
        let mut y = match craft {
            Some(c) => {
                let mut base = self.decode_pre_delta(z, c.expressiveness, c.asymmetry_bias);
                let mut h = [0.0f32; CRAFT_RANK];
                for r in 0..CRAFT_RANK {
                    let mut s = 0.0f32;
                    for d in 0..JEPA_LATENT_DIM {
                        s += clean_finite(c.v_delta[r][d], 0.0) * clean_finite(z[d], 0.0);
                    }
                    h[r] = s;
                }
                for k in 0..FACE_MUSCLE_CHANNELS {
                    let mut delta = clean_finite(c.bias_delta[k], 0.0);
                    for r in 0..CRAFT_RANK {
                        delta += clean_finite(c.u_delta[k][r], 0.0) * h[r];
                    }
                    base[k] += delta;
                }
                base
            }
            None => self.decode_raw(z),
        };
        for v in &mut y {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        y[62] = y[62].max(0.0);
        EgmFaceConstraints::project(&FaceMuscleState { values: y })
    }

    /// Runs one anticipatory facial dynamics step with strict [`RigClass::BipedFace`]
    /// isolation, zero heap allocation, and EGM anatomical projection.
    ///
    /// When `lookahead_ctx` is provided (e.g., an upcoming phoneme/viseme 60–100 ms
    /// ahead), blends the current latent rollout with a 1-step anticipatory latent
    /// prediction so lips and brows prepare smoothly before the event arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn step_anticipatory(
        &self,
        target_class: &RigClass,
        current: &FaceMuscleState,
        prev: &FaceMuscleState,
        now_ctx: &FaceContext,
        lookahead_ctx: Option<&FaceContext>,
        dt_s: f32,
        craft: Option<&SomaFaceCraft>,
    ) -> Result<FaceMuscleState, RigError> {
        if *target_class != RigClass::BipedFace {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: target_class.clone(),
            });
        }
        let dt = sanitize_dt(dt_s);
        let z_now = self.encode(current, prev, now_ctx);
        let z_next_now = self.predict_next_latent(&z_now, now_ctx, dt);

        let z_final = if let Some(ahead_ctx) = lookahead_ctx {
            let dt_ahead = (dt * 1.5).clamp(0.033, 0.10);
            let z_ahead = self.predict_next_latent(&z_next_now, ahead_ctx, dt_ahead);
            let mut blended = [0.0f32; JEPA_LATENT_DIM];
            for d in 0..JEPA_LATENT_DIM {
                blended[d] = 0.52 * z_next_now[d] + 0.48 * z_ahead[d];
            }
            let (z_norm, _) = layer_norm_forward(&blended);
            z_norm
        } else {
            z_next_now
        };

        Ok(self.decode(&z_final, craft))
    }

    /// Denoises a noisy facial motion sequence by projecting onto the smooth
    /// 24-dim JEPA latent manifold with forward predictor filtering, zero-phase
    /// backward smoothing, and EGM anatomical projection.
    #[must_use]
    pub fn denoise_trajectory(
        &self,
        noisy: &[FaceMuscleState],
        dt_s: f32,
        craft: Option<&SomaFaceCraft>,
    ) -> Vec<FaceMuscleState> {
        let n = noisy.len();
        if n == 0 {
            return Vec::new();
        }
        let dt = if dt_s.is_finite() && dt_s > 1e-4 {
            dt_s.clamp(1e-4, 0.25)
        } else {
            1.0 / 30.0
        };

        // 1. Encode each noisy observation onto the 24-dim latent manifold.
        let mut z_obs = Vec::with_capacity(n);
        let mut ctxs = Vec::with_capacity(n);
        for i in 0..n {
            let cur = noisy[i].clamped();
            let prv = if i == 0 { cur } else { noisy[i - 1].clamped() };
            let ctx = FaceContext::infer_from_muscles(&cur);
            z_obs.push(self.encode(&cur, &prv, &ctx));
            ctxs.push(ctx);
        }

        if n == 1 {
            return vec![self.decode(&z_obs[0], craft)];
        }

        // 2. Forward predictor-guided latent Kalman filter.
        let mut z_fwd = vec![[0.0f32; JEPA_LATENT_DIM]; n];
        z_fwd[0] = z_obs[0];
        for i in 1..n {
            let z_pred = self.predict_next_latent(&z_fwd[i - 1], &ctxs[i], dt);
            let mut mix = [0.0f32; JEPA_LATENT_DIM];
            for d in 0..JEPA_LATENT_DIM {
                mix[d] = 0.55 * z_pred[d] + 0.45 * z_obs[i][d];
            }
            let (z_n, _) = layer_norm_forward(&mix);
            z_fwd[i] = z_n;
        }

        // 3. Zero-phase backward Rauch-Tung-Striebel style smoothing pass.
        let mut z_bwd = vec![[0.0f32; JEPA_LATENT_DIM]; n];
        z_bwd[n - 1] = z_fwd[n - 1];
        for i in (0..n - 1).rev() {
            let mut mix = [0.0f32; JEPA_LATENT_DIM];
            for d in 0..JEPA_LATENT_DIM {
                mix[d] = 0.62 * z_fwd[i][d] + 0.38 * z_bwd[i + 1][d];
            }
            let (z_n, _) = layer_norm_forward(&mix);
            z_bwd[i] = z_n;
        }

        // 4. Centered 3-tap binomial latent polish on interior frames.
        let mut z_smooth = z_bwd.clone();
        if n >= 3 {
            for i in 1..n - 1 {
                let mut avg = [0.0f32; JEPA_LATENT_DIM];
                for d in 0..JEPA_LATENT_DIM {
                    avg[d] = 0.25 * z_bwd[i - 1][d] + 0.50 * z_bwd[i][d] + 0.25 * z_bwd[i + 1][d];
                }
                let (z_n, _) = layer_norm_forward(&avg);
                z_smooth[i] = z_n;
            }
        }

        z_smooth
            .iter()
            .map(|z| self.decode(z, craft))
            .collect()
    }

    fn evaluate_metrics(&self, transitions: &[TrainTransition], dt_s: f32) -> (f32, f32, f32) {
        if transitions.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let n = transitions.len();
        let mut pred_sq_sum = 0.0f64;
        let mut recon_sq_sum = 0.0f64;
        let mut latents = Vec::with_capacity(n);

        for tr in transitions {
            let (_, z_t, _) = Self::encode_array(&self.encoder, &tr.x_cur);
            let (_, z_tgt, _) = Self::encode_array(&self.ema_encoder, &tr.x_next);
            let (_, _, z_pred, _, _) = self.predict_array(&z_t, &tr.action_ctx, dt_s);
            let y_hat = self.decode_raw(&z_t);

            for d in 0..JEPA_LATENT_DIM {
                let diff = (z_pred[d] - z_tgt[d]) as f64;
                pred_sq_sum += diff * diff;
            }
            for k in 0..FACE_MUSCLE_CHANNELS {
                let diff = (y_hat[k] - tr.target_state[k]) as f64;
                recon_sq_sum += diff * diff;
            }
            latents.push(z_t);
        }

        let pred_loss = (pred_sq_sum / ((n * JEPA_LATENT_DIM) as f64)) as f32;
        let recon_rms = (recon_sq_sum / ((n * FACE_MUSCLE_CHANNELS) as f64)).sqrt() as f32;

        // Compute minimum per-dimension standard deviation across all latent vectors.
        let inv_n = 1.0 / (n as f64);
        let mut min_std = f64::INFINITY;
        for d in 0..JEPA_LATENT_DIM {
            let mut mean = 0.0f64;
            for z in &latents {
                mean += z[d] as f64;
            }
            mean *= inv_n;
            let mut var = 0.0f64;
            for z in &latents {
                let diff = z[d] as f64 - mean;
                var += diff * diff;
            }
            let std = (var * inv_n).sqrt();
            if std < min_std {
                min_std = std;
            }
        }
        let latent_min_std = if min_std.is_finite() { min_std as f32 } else { 0.0 };
        (pred_loss, recon_rms, latent_min_std)
    }

    /// Self-supervised training on UNLABELED 65-channel facial motion sequences.
    ///
    /// Optimizes jointly:
    /// 1. JEPA latent prediction loss `||P_φ(E_θ(x_t), a_t) - stopgrad(E_ξ(x_{t+1}))||^2`
    /// 2. VICReg variance + covariance regularization (anti-collapse)
    /// 3. Manifold decoder reconstruction loss `||D_ψ(z_t) - x_t||^2`
    /// 4. Exponential moving average target encoder update (`ema_decay = 0.985`)
    #[must_use]
    pub fn train_unlabeled_sequences(
        sequences: &[&[FaceMuscleState]],
        fps: f32,
        epochs: usize,
        seed: u64,
    ) -> (Self, JepaTrainReport) {
        let safe_fps = if fps.is_finite() && fps > 1e-3 {
            fps.clamp(1.0, 240.0)
        } else {
            30.0
        };
        let dt_s = 1.0 / safe_fps;

        let mut transitions = Vec::new();
        let mut frames_seen = 0usize;

        for seq in sequences {
            frames_seen += seq.len();
            if seq.len() < 2 {
                continue;
            }
            let cleaned: Vec<FaceMuscleState> = seq
                .iter()
                .map(|s| EgmFaceConstraints::project(s))
                .collect();
            let ctxs: Vec<FaceContext> = cleaned
                .iter()
                .map(FaceContext::infer_from_muscles)
                .collect();

            for t in 0..(cleaned.len() - 1) {
                let prev = if t == 0 { cleaned[0] } else { cleaned[t - 1] };
                let cur = cleaned[t];
                let next = cleaned[t + 1];
                let x_cur = build_encoder_input(&cur, &prev, &ctxs[t]);
                let x_next = build_encoder_input(&next, &cur, &ctxs[t + 1]);
                transitions.push(TrainTransition {
                    x_cur,
                    x_next,
                    action_ctx: ctxs[t + 1].to_array(),
                    target_state: cur.values,
                });
            }
        }

        let mut model = Self::initialized(seed);
        if transitions.is_empty() {
            return (
                model,
                JepaTrainReport {
                    initial_pred_loss: 0.0,
                    final_pred_loss: 0.0,
                    initial_recon_rms: 0.0,
                    final_recon_rms: 0.0,
                    latent_min_std: 0.0,
                    frames_seen,
                },
            );
        }

        let (initial_pred_loss, initial_recon_rms, initial_min_std) =
            model.evaluate_metrics(&transitions, dt_s);

        if epochs == 0 {
            return (
                model,
                JepaTrainReport {
                    initial_pred_loss,
                    final_pred_loss: initial_pred_loss,
                    initial_recon_rms,
                    final_recon_rms: initial_recon_rms,
                    latent_min_std: initial_min_std,
                    frames_seen,
                },
            );
        }

        let mut opt_enc = MlpAdam::new(&model.encoder);
        let mut opt_pred = MlpAdam::new(&model.predictor);
        let mut opt_dec = MlpAdam::new(&model.decoder);

        let n = transitions.len();
        let batch_size = n.clamp(8, 36).min(n);
        let mut indices: Vec<usize> = (0..n).collect();
        let mut rng = Rng64::new(seed.wrapping_add(0x517C_C1B7_2722_0A95));

        let mut b1_pow = 1.0f32;
        let mut b2_pow = 1.0f32;
        let lr_start = 0.020f32;
        let lr_end = 0.003f32;
        let weight_decay = 1e-4f32;

        // Reusable batch buffers (zero per-batch heap churn).
        let mut batch_z = Vec::with_capacity(batch_size);
        let mut batch_h_e = Vec::with_capacity(batch_size);
        let mut batch_inv_e = Vec::with_capacity(batch_size);
        let mut batch_z_tgt = Vec::with_capacity(batch_size);
        let mut batch_xp = Vec::with_capacity(batch_size);
        let mut batch_h_p = Vec::with_capacity(batch_size);
        let mut batch_z_pred = Vec::with_capacity(batch_size);
        let mut batch_inv_p = Vec::with_capacity(batch_size);
        let mut batch_gate = Vec::with_capacity(batch_size);
        let mut batch_h_d = Vec::with_capacity(batch_size);
        let mut batch_y_hat = Vec::with_capacity(batch_size);
        let mut batch_vic_dz = Vec::with_capacity(batch_size);
        let mut batch_centered = Vec::with_capacity(batch_size);

        for epoch in 0..epochs {
            // Deterministic Fisher-Yates shuffle.
            for i in (1..n).rev() {
                let j = rng.next_usize(i + 1);
                indices.swap(i, j);
            }

            let progress = (epoch as f32) / (epochs.max(1) as f32);
            let lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + (PI * progress).cos());

            let mut start = 0usize;
            while start < n {
                let end = (start + batch_size).min(n);
                let b_len = end - start;
                if b_len == 0 {
                    break;
                }

                opt_enc.zero_grad();
                opt_pred.zero_grad();
                opt_dec.zero_grad();

                batch_z.clear();
                batch_h_e.clear();
                batch_inv_e.clear();
                batch_z_tgt.clear();
                batch_xp.clear();
                batch_h_p.clear();
                batch_z_pred.clear();
                batch_inv_p.clear();
                batch_gate.clear();
                batch_h_d.clear();
                batch_y_hat.clear();

                // 1. Forward pass over mini-batch.
                for &idx in &indices[start..end] {
                    let tr = &transitions[idx];
                    let (h_e, z_t, inv_e) = Self::encode_array(&model.encoder, &tr.x_cur);
                    let (_, z_tgt, _) = Self::encode_array(&model.ema_encoder, &tr.x_next);
                    let (x_p, h_p, z_pred, inv_p, gate) =
                        model.predict_array(&z_t, &tr.action_ctx, dt_s);
                    let (h_d, y_hat) = model
                        .decoder
                        .forward_stack::<JEPA_LATENT_DIM, DEC_HIDDEN_DIM, FACE_MUSCLE_CHANNELS>(
                            &z_t,
                        );

                    batch_h_e.push(h_e);
                    batch_z.push(z_t);
                    batch_inv_e.push(inv_e);
                    batch_z_tgt.push(z_tgt);
                    batch_xp.push(x_p);
                    batch_h_p.push(h_p);
                    batch_z_pred.push(z_pred);
                    batch_inv_p.push(inv_p);
                    batch_gate.push(gate);
                    batch_h_d.push(h_d);
                    batch_y_hat.push(y_hat);
                }

                // 2. VICReg variance + covariance anti-collapse gradients on batch_z.
                batch_vic_dz.clear();
                batch_vic_dz.resize(b_len, [0.0f32; JEPA_LATENT_DIM]);
                if b_len >= 2 {
                    let inv_b = 1.0 / (b_len as f32);
                    let mut mean = [0.0f32; JEPA_LATENT_DIM];
                    for z in &batch_z {
                        for d in 0..JEPA_LATENT_DIM {
                            mean[d] += z[d];
                        }
                    }
                    for m in &mut mean {
                        *m *= inv_b;
                    }

                    batch_centered.clear();
                    batch_centered.resize(b_len, [0.0f32; JEPA_LATENT_DIM]);
                    let mut std = [0.0f32; JEPA_LATENT_DIM];
                    for b in 0..b_len {
                        for d in 0..JEPA_LATENT_DIM {
                            let c = batch_z[b][d] - mean[d];
                            batch_centered[b][d] = c;
                            std[d] += c * c;
                        }
                    }
                    for d in 0..JEPA_LATENT_DIM {
                        std[d] = (std[d] * inv_b + 1e-4).sqrt();
                    }

                    // Variance hinge loss (target std >= 0.70 per latent dim).
                    const VAR_GAMMA: f32 = 0.70;
                    const W_VAR: f32 = 1.6;
                    for d in 0..JEPA_LATENT_DIM {
                        if std[d] < VAR_GAMMA {
                            let scale = -W_VAR / ((JEPA_LATENT_DIM * b_len) as f32 * std[d]);
                            for b in 0..b_len {
                                batch_vic_dz[b][d] += scale * batch_centered[b][d];
                            }
                        }
                    }

                    // Off-diagonal covariance decorrelation penalty.
                    const W_COV: f32 = 0.08;
                    let inv_bm1 = 1.0 / ((b_len - 1) as f32);
                    let cov_grad_scale = W_COV * 4.0 / (JEPA_LATENT_DIM as f32 * (b_len - 1) as f32);
                    let mut cov = [[0.0f32; JEPA_LATENT_DIM]; JEPA_LATENT_DIM];
                    for b in 0..b_len {
                        for i in 0..JEPA_LATENT_DIM {
                            let ci = batch_centered[b][i];
                            for j in (i + 1)..JEPA_LATENT_DIM {
                                cov[i][j] += ci * batch_centered[b][j];
                            }
                        }
                    }
                    for i in 0..JEPA_LATENT_DIM {
                        for j in (i + 1)..JEPA_LATENT_DIM {
                            let v = cov[i][j] * inv_bm1;
                            cov[i][j] = v;
                            cov[j][i] = v;
                        }
                    }
                    for b in 0..b_len {
                        for i in 0..JEPA_LATENT_DIM {
                            let mut sum = 0.0f32;
                            for j in 0..JEPA_LATENT_DIM {
                                if i != j {
                                    sum += cov[i][j] * batch_centered[b][j];
                                }
                            }
                            batch_vic_dz[b][i] += cov_grad_scale * sum;
                        }
                    }
                }

                // 3. Backward pass: JEPA prediction + Decoder reconstruction + VICReg.
                let pred_scale = 2.0 / ((b_len * JEPA_LATENT_DIM) as f32);
                let recon_scale = 2.0 * 1.6 / ((b_len * FACE_MUSCLE_CHANNELS) as f32);

                for b in 0..b_len {
                    let tr = &transitions[indices[start + b]];

                    // JEPA latent prediction gradient (stop-grad on ema target).
                    let mut dz_pred = [0.0f32; JEPA_LATENT_DIM];
                    for d in 0..JEPA_LATENT_DIM {
                        dz_pred[d] = (batch_z_pred[b][d] - batch_z_tgt[b][d]) * pred_scale;
                    }
                    let du_p = layer_norm_backward(&dz_pred, &batch_z_pred[b], batch_inv_p[b]);
                    let mut ddelta = [0.0f32; JEPA_LATENT_DIM];
                    let gate = batch_gate[b];
                    for d in 0..JEPA_LATENT_DIM {
                        ddelta[d] = du_p[d] * gate;
                    }
                    let mut dx_p = [0.0f32; PRED_IN_DIM];
                    opt_pred.accumulate::<PRED_IN_DIM, PRED_HIDDEN_DIM, JEPA_LATENT_DIM>(
                        &model.predictor,
                        &batch_xp[b],
                        &batch_h_p[b],
                        &ddelta,
                        Some(&mut dx_p),
                    );

                    // Decoder reconstruction gradient.
                    let mut dy = [0.0f32; FACE_MUSCLE_CHANNELS];
                    for k in 0..FACE_MUSCLE_CHANNELS {
                        dy[k] = (batch_y_hat[b][k] - tr.target_state[k]) * recon_scale;
                    }
                    let mut dz_dec = [0.0f32; JEPA_LATENT_DIM];
                    opt_dec.accumulate::<JEPA_LATENT_DIM, DEC_HIDDEN_DIM, FACE_MUSCLE_CHANNELS>(
                        &model.decoder,
                        &batch_z[b],
                        &batch_h_d[b],
                        &dy,
                        Some(&mut dz_dec),
                    );

                    // Combine into encoder gradient.
                    let mut dz_total = [0.0f32; JEPA_LATENT_DIM];
                    for d in 0..JEPA_LATENT_DIM {
                        dz_total[d] =
                            du_p[d] + dx_p[d] + 0.55 * dz_dec[d] + batch_vic_dz[b][d];
                    }
                    let du_e = layer_norm_backward(&dz_total, &batch_z[b], batch_inv_e[b]);
                    opt_enc.accumulate::<ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM>(
                        &model.encoder,
                        &tr.x_cur,
                        &batch_h_e[b],
                        &du_e,
                        None,
                    );
                }

                // 4. Optimizer step + EMA target encoder update.
                b1_pow *= 0.9;
                b2_pow *= 0.999;
                let b1_corr = (1.0 - b1_pow).max(1e-6);
                let b2_corr = (1.0 - b2_pow).max(1e-6);

                opt_enc.step(&mut model.encoder, lr, weight_decay, b1_corr, b2_corr);
                opt_pred.step(&mut model.predictor, lr, weight_decay, b1_corr, b2_corr);
                opt_dec.step(&mut model.decoder, lr * 1.15, weight_decay, b1_corr, b2_corr);

                model.ema_encoder.ema_update_from(&model.encoder, EMA_DECAY);

                start = end;
            }
        }

        let (final_pred_loss, final_recon_rms, latent_min_std) =
            model.evaluate_metrics(&transitions, dt_s);

        (
            model,
            JepaTrainReport {
                initial_pred_loss,
                final_pred_loss,
                initial_recon_rms,
                final_recon_rms,
                latent_min_std,
                frames_seen,
            },
        )
    }

    /// Deterministically constructs a rich synthetic unlabeled motion corpus
    /// (co-articulated speech visemes + expressive emotion/wink/blink/gaze arcs).
    #[must_use]
    pub fn default_unlabeled_corpus() -> Vec<Vec<FaceMuscleState>> {
        let mut seqs = Vec::with_capacity(12);

        // Co-articulated speech viseme sequences.
        seqs.push(SpeechVisemeDriver::from_text(
            "Hello world, open wide ah oo ee.",
            0.85,
            30.0,
        ));
        seqs.push(SpeechVisemeDriver::from_text(
            "Mama papa baby, say cheese now!",
            0.85,
            30.0,
        ));
        seqs.push(SpeechVisemeDriver::from_text(
            "Oh what a bright warm day, wow!",
            0.75,
            30.0,
        ));

        // Smooth keyframe expression arcs.
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::smile(),
                FaceMuscleState::big_smile(),
                FaceMuscleState::smile(),
                FaceMuscleState::neutral(),
            ],
            5,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::surprised(),
                FaceMuscleState::neutral(),
            ],
            8,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::angry(),
                FaceMuscleState::disgusted(),
                FaceMuscleState::neutral(),
            ],
            6,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::sad(),
                FaceMuscleState::neutral(),
            ],
            8,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::afraid(),
                FaceMuscleState::surprised(),
                FaceMuscleState::neutral(),
            ],
            6,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::smirk(),
                FaceMuscleState::wink(),
                FaceMuscleState::smile(),
                FaceMuscleState::neutral(),
            ],
            5,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::talk_ah(),
                FaceMuscleState::talk_oo(),
                FaceMuscleState::pucker(),
                FaceMuscleState::neutral(),
            ],
            5,
        ));
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                FaceMuscleState::sprint_exertion(),
                FaceMuscleState::neutral(),
            ],
            7,
        ));

        // Blink + gaze sweep sequence.
        let mut gaze_left = FaceMuscleState::neutral();
        gaze_left.values[52] = 0.7;
        gaze_left.values[53] = 0.7;
        gaze_left.values[54] = 0.3;
        gaze_left.values[55] = 0.3;
        let mut gaze_right = FaceMuscleState::neutral();
        gaze_right.values[52] = -0.7;
        gaze_right.values[53] = -0.7;
        gaze_right.values[54] = -0.3;
        gaze_right.values[55] = -0.3;
        seqs.push(make_arc(
            &[
                FaceMuscleState::neutral(),
                gaze_left,
                FaceMuscleState::blink(),
                gaze_right,
                FaceMuscleState::neutral(),
            ],
            5,
        ));

        seqs
    }

    /// Trains the default ready-to-use starter [`FaceJepa`] on the built-in
    /// unlabeled corpus in `< 250 ms` release time and returns `(model, report)`.
    #[must_use]
    pub fn train_default_starter_with_report() -> (Self, JepaTrainReport) {
        let corpus = Self::default_unlabeled_corpus();
        let slices: Vec<&[FaceMuscleState]> = corpus.iter().map(Vec::as_slice).collect();
        Self::train_unlabeled_sequences(&slices, 30.0, 26, 0xFACE_1E9A_0001)
    }

    /// Builds a ready-to-use pretrained [`FaceJepa`] with zero external weights.
    #[must_use]
    pub fn train_default_starter() -> Self {
        Self::train_default_starter_with_report().0
    }

    /// Serializes this [`FaceJepa`] into the `FPJEPA01` binary format with an
    /// FNV-1a integrity checksum.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(80 * 1024);
        out.extend_from_slice(JEPA_MAGIC);
        out.push(JEPA_VERSION);
        out.push(FACE_MUSCLE_CHANNELS as u8);
        out.push(FACE_CONTEXT_DIM as u8);
        out.push(JEPA_LATENT_DIM as u8);
        out.extend_from_slice(&(ENC_HIDDEN_DIM as u16).to_le_bytes());
        out.extend_from_slice(&(PRED_HIDDEN_DIM as u16).to_le_bytes());
        out.extend_from_slice(&(DEC_HIDDEN_DIM as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        self.encoder.write_bytes(&mut out);
        self.ema_encoder.write_bytes(&mut out);
        self.predictor.write_bytes(&mut out);
        self.decoder.write_bytes(&mut out);

        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserializes a [`FaceJepa`] from `FPJEPA01` bytes, strictly validating
    /// magic, version, dimensions, finite floats, length, and checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 {
            return Err("FPJEPA01 buffer is too short".to_string());
        }
        let payload_len = bytes.len() - 8;
        let payload = &bytes[..payload_len];
        let stored_crc = u64::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
            bytes[payload_len + 4],
            bytes[payload_len + 5],
            bytes[payload_len + 6],
            bytes[payload_len + 7],
        ]);
        let computed_crc = fnv1a_64(payload);
        if stored_crc != computed_crc {
            return Err("FPJEPA01 checksum mismatch".to_string());
        }

        let mut r = ByteReader::new(payload);
        let magic = r.read_bytes(8)?;
        if magic != JEPA_MAGIC {
            return Err("invalid FPJEPA01 magic header".to_string());
        }
        let version = r.read_u8()?;
        if version != JEPA_VERSION {
            return Err(format!("unsupported FPJEPA01 version {version}"));
        }
        let channels = r.read_u8()? as usize;
        let ctx_dim = r.read_u8()? as usize;
        let lat_dim = r.read_u8()? as usize;
        let enc_h = r.read_u16()? as usize;
        let pred_h = r.read_u16()? as usize;
        let dec_h = r.read_u16()? as usize;
        let _reserved = r.read_u16()?;

        if channels != FACE_MUSCLE_CHANNELS
            || ctx_dim != FACE_CONTEXT_DIM
            || lat_dim != JEPA_LATENT_DIM
            || enc_h != ENC_HIDDEN_DIM
            || pred_h != PRED_HIDDEN_DIM
            || dec_h != DEC_HIDDEN_DIM
        {
            return Err("FPJEPA01 tensor dimension mismatch".to_string());
        }

        let encoder = Mlp2::read_bytes(&mut r, ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM)?;
        let ema_encoder = Mlp2::read_bytes(&mut r, ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM)?;
        let predictor = Mlp2::read_bytes(&mut r, PRED_IN_DIM, PRED_HIDDEN_DIM, JEPA_LATENT_DIM)?;
        let decoder =
            Mlp2::read_bytes(&mut r, JEPA_LATENT_DIM, DEC_HIDDEN_DIM, FACE_MUSCLE_CHANNELS)?;

        if r.remaining() != 0 {
            return Err("trailing garbage bytes in FPJEPA01 payload".to_string());
        }

        Ok(Self {
            encoder,
            ema_encoder,
            predictor,
            decoder,
        })
    }
}

fn make_arc(keyframes: &[FaceMuscleState], steps_per_seg: usize) -> Vec<FaceMuscleState> {
    if keyframes.is_empty() {
        return Vec::new();
    }
    let steps = steps_per_seg.max(1);
    let mut frames = Vec::with_capacity(keyframes.len().saturating_sub(1) * steps + 1);
    for seg in 0..keyframes.len().saturating_sub(1) {
        let a = &keyframes[seg].values;
        let b = &keyframes[seg + 1].values;
        for s in 0..steps {
            let t = (s as f32) / (steps as f32);
            let w = 0.5 * (1.0 - (PI * t).cos());
            let mut st = FaceMuscleState::neutral();
            for c in 0..FACE_MUSCLE_CHANNELS {
                st.values[c] = a[c] + (b[c] - a[c]) * w;
            }
            frames.push(EgmFaceConstraints::project(&st));
        }
    }
    if let Some(last) = keyframes.last() {
        frames.push(EgmFaceConstraints::project(last));
    }
    frames
}

// ============================================================================
// 5. Soma `.craft`: Zero-Backprop Shareable Character Personality Delta (< 4 KB)
// ============================================================================

/// Verification receipt returned by [`SomaFaceCraft::adapt_zero_backprop`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CraftEvalReceipt {
    pub before_rms: f32,
    pub after_rms: f32,
    pub promoted_epoch: u32,
    pub rolled_back: bool,
    pub frames_used: usize,
    pub eval_frames: usize,
}

/// Compact (`< 4 KB`) low-rank facial character personality delta adapted with
/// zero gradient backpropagation via closed-form ridge normal equations +
/// top-`CRAFT_RANK` deflated power-iteration SVD.
#[derive(Clone, Debug, PartialEq)]
pub struct SomaFaceCraft {
    pub name: String,
    pub epoch: u32,
    pub u_delta: [[f32; CRAFT_RANK]; FACE_MUSCLE_CHANNELS],
    pub v_delta: [[f32; JEPA_LATENT_DIM]; CRAFT_RANK],
    pub bias_delta: [f32; FACE_MUSCLE_CHANNELS],
    pub expressiveness: f32,
    pub asymmetry_bias: f32,
    pub verified_rms: f32,
}

impl SomaFaceCraft {
    fn clean_name(name: &str) -> String {
        let trimmed = name.trim();
        let s = if trimmed.is_empty() {
            "Unnamed"
        } else {
            trimmed
        };
        let mut out = String::new();
        for ch in s.chars() {
            if out.len() + ch.len_utf8() > MAX_CRAFT_NAME_BYTES {
                break;
            }
            out.push(ch);
        }
        out
    }

    /// Neutral identity personality craft (zero delta, `expressiveness = 1.0`).
    #[must_use]
    pub fn preset_neutral(name: &str) -> Self {
        Self {
            name: Self::clean_name(name),
            epoch: 0,
            u_delta: [[0.0; CRAFT_RANK]; FACE_MUSCLE_CHANNELS],
            v_delta: [[0.0; JEPA_LATENT_DIM]; CRAFT_RANK],
            bias_delta: [0.0; FACE_MUSCLE_CHANNELS],
            expressiveness: 1.0,
            asymmetry_bias: 0.0,
            verified_rms: 0.0,
        }
    }

    /// Warm expressive personality: lively brows, generous warm smile habit,
    /// and subtle natural left/right smile asymmetry.
    #[must_use]
    pub fn preset_warm_expressive(name: &str) -> Self {
        let mut c = Self::preset_neutral(name);
        c.expressiveness = 1.25;
        c.asymmetry_bias = 0.09;
        // Lively resting brow openness & gentle warmth.
        c.bias_delta[0] = 0.08;
        c.bias_delta[1] = 0.07;
        c.bias_delta[2] = 0.09;
        c.bias_delta[3] = 0.08;
        c.bias_delta[16] = 0.14;
        c.bias_delta[17] = 0.11;
        c.bias_delta[28] = 0.08;
        c.bias_delta[29] = 0.07;
        c.bias_delta[46] = 0.06;
        c.bias_delta[47] = 0.05;
        // Subtle rank-1 latent-coupled brow/cheek lift.
        c.u_delta[0][0] = 0.05;
        c.u_delta[1][0] = 0.05;
        c.u_delta[16][0] = 0.07;
        c.u_delta[17][0] = 0.06;
        c.v_delta[0][0] = 0.15;
        c.v_delta[0][1] = 0.10;
        c
    }

    /// Calm, reserved deadpan personality with low amplitude and relaxed lids.
    #[must_use]
    pub fn preset_deadpan(name: &str) -> Self {
        let mut c = Self::preset_neutral(name);
        c.expressiveness = 0.45;
        c.asymmetry_bias = 0.0;
        c.bias_delta[4] = 0.04;
        c.bias_delta[5] = 0.04;
        c.bias_delta[10] = 0.06;
        c.bias_delta[11] = 0.06;
        c.bias_delta[40] = 0.06;
        c.bias_delta[41] = 0.06;
        c
    }

    /// Articulate animated speaker personality: strong jaw/lip clarity and
    /// expressive brow punctuation during speech.
    #[must_use]
    pub fn preset_animated_speaker(name: &str) -> Self {
        let mut c = Self::preset_neutral(name);
        c.expressiveness = 1.32;
        c.asymmetry_bias = -0.05;
        c.bias_delta[0] = 0.10;
        c.bias_delta[1] = 0.10;
        c.bias_delta[2] = 0.09;
        c.bias_delta[3] = 0.09;
        c.bias_delta[22] = 0.06;
        c.bias_delta[23] = 0.06;
        c.bias_delta[24] = 0.05;
        c.bias_delta[25] = 0.05;
        c.bias_delta[57] = 0.04;
        c.u_delta[57][0] = 0.06;
        c.u_delta[0][0] = 0.05;
        c.u_delta[1][0] = 0.05;
        c.v_delta[0][2] = 0.15;
        c.v_delta[0][3] = 0.12;
        c
    }

    /// Zero-backprop online adaptation on `actor_frames`.
    ///
    /// Solves the exact ridge-regularized normal equations `(Z^T Z + λI) X = Z^T R`
    /// via Cholesky decomposition, extracts the optimal rank-`CRAFT_RANK` factor
    /// `U_delta * V_delta` via deflated power-iteration SVD, verifies on held-out /
    /// evaluation frames that `after_rms < before_rms`, and atomically promotes
    /// `epoch + 1` — or cleanly rolls back to `self` (`rolled_back: true`) on
    /// empty, degenerate, or regressive inputs.
    pub fn adapt_zero_backprop(
        &self,
        jepa: &FaceJepa,
        actor_frames: &[FaceMuscleState],
        ridge_lambda: f32,
    ) -> Result<(Self, CraftEvalReceipt), String> {
        if actor_frames.is_empty() {
            return Ok((
                self.clone(),
                CraftEvalReceipt {
                    before_rms: 0.0,
                    after_rms: 0.0,
                    promoted_epoch: self.epoch,
                    rolled_back: true,
                    frames_used: 0,
                    eval_frames: 0,
                },
            ));
        }

        let lam = if ridge_lambda.is_finite() && ridge_lambda >= 1e-5 {
            ridge_lambda.clamp(1e-5, 1e4)
        } else {
            1e-2
        };

        // Check for degenerate (all non-finite) inputs.
        let any_finite_nonzero = actor_frames.iter().any(|f| {
            f.values
                .iter()
                .any(|&v| v.is_finite() && v.abs() > 1e-6)
        });
        let cleaned: Vec<FaceMuscleState> = actor_frames
            .iter()
            .map(|f| EgmFaceConstraints::project(f))
            .collect();
        let n = cleaned.len();

        // Encode all actor frames onto JEPA latent manifold.
        let mut zs = Vec::with_capacity(n);
        for i in 0..n {
            let cur = cleaned[i];
            let prv = if i == 0 { cur } else { cleaned[i - 1] };
            let ctx = FaceContext::infer_from_muscles(&cur);
            zs.push(jepa.encode(&cur, &prv, &ctx));
        }

        // Split into fit & eval sets (deterministic interleaved 25% holdout when n >= 6).
        let mut fit_idx = Vec::with_capacity(n);
        let mut eval_idx = Vec::with_capacity(n);
        if n >= 6 {
            for i in 0..n {
                if i % 4 == 3 {
                    eval_idx.push(i);
                } else {
                    fit_idx.push(i);
                }
            }
        } else {
            for i in 0..n {
                fit_idx.push(i);
                eval_idx.push(i);
            }
        }

        let before_rms = eval_craft_rms(jepa, self, &cleaned, &zs, &eval_idx);
        if !any_finite_nonzero || !before_rms.is_finite() || before_rms < 1e-6 {
            return Ok((
                self.clone(),
                CraftEvalReceipt {
                    before_rms: clean_finite(before_rms, 0.0),
                    after_rms: clean_finite(before_rms, 0.0),
                    promoted_epoch: self.epoch,
                    rolled_back: true,
                    frames_used: fit_idx.len(),
                    eval_frames: eval_idx.len(),
                },
            ));
        }

        // Compute pre-delta base predictions and target residuals on fit frames.
        let n_fit = fit_idx.len();
        let mut residuals = Vec::with_capacity(n_fit);
        let mut mean_r = [0.0f32; FACE_MUSCLE_CHANNELS];
        for &i in &fit_idx {
            let base = jepa.decode_pre_delta(&zs[i], self.expressiveness, self.asymmetry_bias);
            let mut r = [0.0f32; FACE_MUSCLE_CHANNELS];
            for k in 0..FACE_MUSCLE_CHANNELS {
                r[k] = cleaned[i].values[k] - base[k];
                mean_r[k] += r[k];
            }
            residuals.push(r);
        }

        // Step A: Closed-form ridge-shrunk bias delta.
        let bias_shrink = (n_fit as f32) / ((n_fit as f32) + lam * 0.25);
        let inv_nfit = 1.0 / (n_fit as f32);
        let mut bias_delta = [0.0f32; FACE_MUSCLE_CHANNELS];
        for k in 0..FACE_MUSCLE_CHANNELS {
            bias_delta[k] = (mean_r[k] * inv_nfit * bias_shrink).clamp(-1.0, 1.0);
        }

        // Step B: Closed-form Ridge Normal Equations: (Z^T Z + λ I) X = Z^T R_centered.
        let mut ata = [[0.0f64; JEPA_LATENT_DIM]; JEPA_LATENT_DIM];
        let mut atb = [[0.0f64; FACE_MUSCLE_CHANNELS]; JEPA_LATENT_DIM];
        for (slot, &i) in fit_idx.iter().enumerate() {
            let z = &zs[i];
            let r = &residuals[slot];
            for a in 0..JEPA_LATENT_DIM {
                let za = z[a] as f64;
                for b in a..JEPA_LATENT_DIM {
                    ata[a][b] += za * (z[b] as f64);
                }
                for k in 0..FACE_MUSCLE_CHANNELS {
                    let rc = (r[k] - bias_delta[k]) as f64;
                    atb[a][k] += za * rc;
                }
            }
        }
        for a in 0..JEPA_LATENT_DIM {
            ata[a][a] += lam as f64;
            for b in (a + 1)..JEPA_LATENT_DIM {
                ata[b][a] = ata[a][b];
            }
        }

        let Some(x_sol) = solve_spd_cholesky(&ata, &atb) else {
            return Ok((
                self.clone(),
                CraftEvalReceipt {
                    before_rms,
                    after_rms: before_rms,
                    promoted_epoch: self.epoch,
                    rolled_back: true,
                    frames_used: n_fit,
                    eval_frames: eval_idx.len(),
                },
            ));
        };

        // W ∈ R^{65 × 24} where W[k][d] = x_sol[d][k].
        let mut w_rem = [[0.0f64; JEPA_LATENT_DIM]; FACE_MUSCLE_CHANNELS];
        for k in 0..FACE_MUSCLE_CHANNELS {
            for d in 0..JEPA_LATENT_DIM {
                w_rem[k][d] = x_sol[d][k];
            }
        }

        // Step C: Deflated power-iteration top-CRAFT_RANK SVD: W ≈ U_delta * V_delta.
        let mut u_delta = [[0.0f32; CRAFT_RANK]; FACE_MUSCLE_CHANNELS];
        let mut v_delta = [[0.0f32; JEPA_LATENT_DIM]; CRAFT_RANK];

        for r in 0..CRAFT_RANK {
            // Deterministic initialization from the largest-norm row of W_rem.
            let mut best_row = 0usize;
            let mut best_norm_sq = 0.0f64;
            for k in 0..FACE_MUSCLE_CHANNELS {
                let mut nsq = 0.0f64;
                for d in 0..JEPA_LATENT_DIM {
                    nsq += w_rem[k][d] * w_rem[k][d];
                }
                if nsq > best_norm_sq {
                    best_norm_sq = nsq;
                    best_row = k;
                }
            }
            if best_norm_sq < 1e-12 {
                break;
            }

            let inv_init = 1.0 / best_norm_sq.sqrt();
            let mut v = [0.0f64; JEPA_LATENT_DIM];
            for d in 0..JEPA_LATENT_DIM {
                v[d] = w_rem[best_row][d] * inv_init;
            }
            let mut u = [0.0f64; FACE_MUSCLE_CHANNELS];

            for _ in 0..16 {
                let mut u_nsq = 0.0f64;
                for k in 0..FACE_MUSCLE_CHANNELS {
                    let mut sum = 0.0f64;
                    for d in 0..JEPA_LATENT_DIM {
                        sum += w_rem[k][d] * v[d];
                    }
                    u[k] = sum;
                    u_nsq += sum * sum;
                }
                if u_nsq < 1e-14 {
                    break;
                }
                let inv_u = 1.0 / u_nsq.sqrt();
                for uk in &mut u {
                    *uk *= inv_u;
                }

                let mut v_nsq = 0.0f64;
                for d in 0..JEPA_LATENT_DIM {
                    let mut sum = 0.0f64;
                    for k in 0..FACE_MUSCLE_CHANNELS {
                        sum += w_rem[k][d] * u[k];
                    }
                    v[d] = sum;
                    v_nsq += sum * sum;
                }
                if v_nsq < 1e-14 {
                    break;
                }
                let inv_v = 1.0 / v_nsq.sqrt();
                for vd in &mut v {
                    *vd *= inv_v;
                }
            }

            let mut sigma = 0.0f64;
            for k in 0..FACE_MUSCLE_CHANNELS {
                let mut row_dot = 0.0f64;
                for d in 0..JEPA_LATENT_DIM {
                    row_dot += w_rem[k][d] * v[d];
                }
                sigma += u[k] * row_dot;
            }
            if !sigma.is_finite() || sigma <= 1e-8 {
                break;
            }

            let root_s = sigma.sqrt();
            for k in 0..FACE_MUSCLE_CHANNELS {
                u_delta[k][r] = (u[k] * root_s) as f32;
            }
            for d in 0..JEPA_LATENT_DIM {
                v_delta[r][d] = (v[d] * root_s) as f32;
            }

            // Deflate rank-1 component.
            for k in 0..FACE_MUSCLE_CHANNELS {
                let su = sigma * u[k];
                for d in 0..JEPA_LATENT_DIM {
                    w_rem[k][d] -= su * v[d];
                }
            }
        }

        // Step D: Atomic verification & promotion gate.
        let mut candidate = Self {
            name: self.name.clone(),
            epoch: self.epoch.saturating_add(1),
            u_delta,
            v_delta,
            bias_delta,
            expressiveness: self.expressiveness,
            asymmetry_bias: self.asymmetry_bias,
            verified_rms: 0.0,
        };

        let after_rms = eval_craft_rms(jepa, &candidate, &cleaned, &zs, &eval_idx);
        if after_rms.is_finite() && after_rms + 1e-6 < before_rms {
            candidate.verified_rms = after_rms;
            Ok((
                candidate,
                CraftEvalReceipt {
                    before_rms,
                    after_rms,
                    promoted_epoch: self.epoch.saturating_add(1),
                    rolled_back: false,
                    frames_used: n_fit,
                    eval_frames: eval_idx.len(),
                },
            ))
        } else {
            Ok((
                self.clone(),
                CraftEvalReceipt {
                    before_rms,
                    after_rms: clean_finite(after_rms, before_rms),
                    promoted_epoch: self.epoch,
                    rolled_back: true,
                    frames_used: n_fit,
                    eval_frames: eval_idx.len(),
                },
            ))
        }
    }

    /// Serializes this [`SomaFaceCraft`] to the compact `< 4 KB` `FPCRAFT1`
    /// binary format with an FNV-1a integrity checksum.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let name_clean = Self::clean_name(&self.name);
        let name_bytes = name_clean.as_bytes();
        let mut out = Vec::with_capacity(1800 + name_bytes.len());

        out.extend_from_slice(CRAFT_MAGIC);
        out.push(CRAFT_VERSION);
        out.push(FACE_MUSCLE_CHANNELS as u8);
        out.push(JEPA_LATENT_DIM as u8);
        out.push(CRAFT_RANK as u8);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(name_bytes);

        for row in &self.u_delta {
            for &v in row {
                out.extend_from_slice(&clean_finite(v, 0.0).to_le_bytes());
            }
        }
        for row in &self.v_delta {
            for &v in row {
                out.extend_from_slice(&clean_finite(v, 0.0).to_le_bytes());
            }
        }
        for &v in &self.bias_delta {
            out.extend_from_slice(&clean_finite(v, 0.0).to_le_bytes());
        }
        out.extend_from_slice(
            &clean_finite(self.expressiveness, 1.0)
                .clamp(0.25, 1.60)
                .to_le_bytes(),
        );
        out.extend_from_slice(
            &clean_finite(self.asymmetry_bias, 0.0)
                .clamp(-0.35, 0.35)
                .to_le_bytes(),
        );
        out.extend_from_slice(&clean_finite(self.verified_rms, 0.0).max(0.0).to_le_bytes());

        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserializes a [`SomaFaceCraft`] from `FPCRAFT1` bytes with strict
    /// magic, version, dimension, UTF-8, finite-value, and checksum checks.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 26 {
            return Err("FPCRAFT1 buffer is too short".to_string());
        }
        let payload_len = bytes.len() - 8;
        let payload = &bytes[..payload_len];
        let stored_crc = u64::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
            bytes[payload_len + 4],
            bytes[payload_len + 5],
            bytes[payload_len + 6],
            bytes[payload_len + 7],
        ]);
        if stored_crc != fnv1a_64(payload) {
            return Err("FPCRAFT1 checksum mismatch".to_string());
        }

        let mut r = ByteReader::new(payload);
        let magic = r.read_bytes(8)?;
        if magic != CRAFT_MAGIC {
            return Err("invalid FPCRAFT1 magic header".to_string());
        }
        let version = r.read_u8()?;
        if version != CRAFT_VERSION {
            return Err(format!("unsupported FPCRAFT1 version {version}"));
        }
        let channels = r.read_u8()? as usize;
        let lat_dim = r.read_u8()? as usize;
        let rank = r.read_u8()? as usize;
        if channels != FACE_MUSCLE_CHANNELS || lat_dim != JEPA_LATENT_DIM || rank != CRAFT_RANK {
            return Err("FPCRAFT1 tensor dimension mismatch".to_string());
        }

        let epoch = r.read_u32()?;
        let name_len = r.read_u16()? as usize;
        if name_len > MAX_CRAFT_NAME_BYTES {
            return Err("FPCRAFT1 name exceeds maximum allowed length".to_string());
        }
        let name_raw = r.read_bytes(name_len)?;
        let name = std::str::from_utf8(name_raw)
            .map_err(|_| "invalid UTF-8 in FPCRAFT1 name".to_string())?
            .to_string();

        let mut u_delta = [[0.0f32; CRAFT_RANK]; FACE_MUSCLE_CHANNELS];
        for row in &mut u_delta {
            for slot in row.iter_mut() {
                *slot = r.read_f32()?;
            }
        }
        let mut v_delta = [[0.0f32; JEPA_LATENT_DIM]; CRAFT_RANK];
        for row in &mut v_delta {
            for slot in row.iter_mut() {
                *slot = r.read_f32()?;
            }
        }
        let mut bias_delta = [0.0f32; FACE_MUSCLE_CHANNELS];
        for slot in &mut bias_delta {
            *slot = r.read_f32()?;
        }

        let expressiveness = r.read_f32()?.clamp(0.25, 1.60);
        let asymmetry_bias = r.read_f32()?.clamp(-0.35, 0.35);
        let verified_rms = r.read_f32()?.max(0.0);

        if r.remaining() != 0 {
            return Err("trailing garbage bytes in FPCRAFT1 payload".to_string());
        }

        Ok(Self {
            name,
            epoch,
            u_delta,
            v_delta,
            bias_delta,
            expressiveness,
            asymmetry_bias,
            verified_rms,
        })
    }
}

fn eval_craft_rms(
    jepa: &FaceJepa,
    craft: &SomaFaceCraft,
    targets: &[FaceMuscleState],
    zs: &[[f32; JEPA_LATENT_DIM]],
    indices: &[usize],
) -> f32 {
    if indices.is_empty() {
        return 0.0;
    }
    let mut sq = 0.0f64;
    for &i in indices {
        let pred = jepa.decode(&zs[i], Some(craft));
        let tgt = &targets[i].values;
        for k in 0..FACE_MUSCLE_CHANNELS {
            let d = (pred.values[k] - tgt[k]) as f64;
            sq += d * d;
        }
    }
    (sq / ((indices.len() * FACE_MUSCLE_CHANNELS) as f64)).sqrt() as f32
}

/// Solves symmetric positive-definite `A X = B` (`24 × 24` by `24 × 65`) via
/// Cholesky decomposition `A = L L^T`.
fn solve_spd_cholesky(
    a: &[[f64; JEPA_LATENT_DIM]; JEPA_LATENT_DIM],
    b: &[[f64; FACE_MUSCLE_CHANNELS]; JEPA_LATENT_DIM],
) -> Option<[[f64; FACE_MUSCLE_CHANNELS]; JEPA_LATENT_DIM]> {
    let mut l = [[0.0f64; JEPA_LATENT_DIM]; JEPA_LATENT_DIM];
    for i in 0..JEPA_LATENT_DIM {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return None;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }

    let mut x = [[0.0f64; FACE_MUSCLE_CHANNELS]; JEPA_LATENT_DIM];
    for col in 0..FACE_MUSCLE_CHANNELS {
        let mut y = [0.0f64; JEPA_LATENT_DIM];
        for i in 0..JEPA_LATENT_DIM {
            let mut sum = b[i][col];
            for k in 0..i {
                sum -= l[i][k] * y[k];
            }
            y[i] = sum / l[i][i];
        }
        for i in (0..JEPA_LATENT_DIM).rev() {
            let mut sum = y[i];
            for k in (i + 1)..JEPA_LATENT_DIM {
                sum -= l[k][i] * x[k][col];
            }
            let val = sum / l[i][i];
            if !val.is_finite() {
                return None;
            }
            x[i][col] = val;
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forward_scalar_ref<const IN: usize, const HID: usize, const OUT: usize>(
        mlp: &Mlp2,
        x: &[f32; IN],
    ) -> ([f32; HID], [f32; OUT]) {
        let mut h = [0.0f32; HID];
        for i in 0..HID {
            let row = &mlp.w1[i * IN..(i + 1) * IN];
            let mut sum = mlp.b1[i];
            for j in 0..IN {
                sum += row[j] * x[j];
            }
            h[i] = sum.tanh();
        }
        let mut y = [0.0f32; OUT];
        for o in 0..OUT {
            let row = &mlp.w2[o * HID..(o + 1) * HID];
            let mut sum = mlp.b2[o];
            for i in 0..HID {
                sum += row[i] * h[i];
            }
            y[o] = sum;
        }
        (h, y)
    }

    #[test]
    fn face_jepa_forward_stack_simd_matches_scalar_reference_and_zero_nan() {
        let jepa = FaceJepa::train_default_starter();

        // Check encoder (146 -> 32 -> 24), predictor (41 -> 24 -> 24), and decoder (24 -> 32 -> 65).
        let state = FaceMuscleState::smile();
        let prev = FaceMuscleState::neutral();
        let ctx = FaceContext {
            valence: 0.85,
            arousal: 0.6,
            social_smile: 0.9,
            gaze_x: -0.25,
            speech_open: 0.3,
            ..FaceContext::default()
        };
        let enc_in = build_encoder_input(&state, &prev, &ctx);
        let (eh_simd, ey_simd) = jepa
            .encoder
            .forward_stack::<ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM>(&enc_in);
        let (eh_ref, ey_ref) =
            forward_scalar_ref::<ENC_IN_DIM, ENC_HIDDEN_DIM, JEPA_LATENT_DIM>(&jepa.encoder, &enc_in);
        for (a, b) in eh_simd.iter().zip(&eh_ref) {
            assert!(a.is_finite() && (a - b).abs() < 1e-5, "enc h diff: {a} vs {b}");
        }
        for (a, b) in ey_simd.iter().zip(&ey_ref) {
            assert!(a.is_finite() && (a - b).abs() < 1e-5, "enc y diff: {a} vs {b}");
        }

        let (z, _) = layer_norm_forward(&ey_simd);
        let mut pred_in = [0.0f32; PRED_IN_DIM];
        pred_in[..JEPA_LATENT_DIM].copy_from_slice(&z);
        pred_in[JEPA_LATENT_DIM..JEPA_LATENT_DIM + FACE_CONTEXT_DIM]
            .copy_from_slice(&ctx.sanitized().to_array());
        pred_in[PRED_IN_DIM - 1] = dt_gate(1.0 / 30.0);
        let (ph_simd, py_simd) = jepa
            .predictor
            .forward_stack::<PRED_IN_DIM, PRED_HIDDEN_DIM, JEPA_LATENT_DIM>(&pred_in);
        let (ph_ref, py_ref) =
            forward_scalar_ref::<PRED_IN_DIM, PRED_HIDDEN_DIM, JEPA_LATENT_DIM>(&jepa.predictor, &pred_in);
        for (a, b) in ph_simd.iter().zip(&ph_ref) {
            assert!(a.is_finite() && (a - b).abs() < 1e-5, "pred h diff: {a} vs {b}");
        }
        for (a, b) in py_simd.iter().zip(&py_ref) {
            assert!(a.is_finite() && (a - b).abs() < 1e-5, "pred y diff: {a} vs {b}");
        }

        let (dh_simd, dy_simd) = jepa
            .decoder
            .forward_stack::<JEPA_LATENT_DIM, DEC_HIDDEN_DIM, FACE_MUSCLE_CHANNELS>(&z);
        let (dh_ref, dy_ref) =
            forward_scalar_ref::<JEPA_LATENT_DIM, DEC_HIDDEN_DIM, FACE_MUSCLE_CHANNELS>(&jepa.decoder, &z);
        for (a, b) in dh_simd.iter().zip(&dh_ref) {
            assert!(a.is_finite() && (a - b).abs() < 1e-5, "dec h diff: {a} vs {b}");
        }
        for (a, b) in dy_simd.iter().zip(&dy_ref) {
            assert!(a.is_finite() && (a - b).abs() < 1e-5, "dec y diff: {a} vs {b}");
        }

        // Non-finite state/context/dt inputs must remain strictly finite through step_anticipatory.
        let mut bad_state = FaceMuscleState::neutral();
        bad_state.values[0] = f32::NAN;
        bad_state.values[16] = f32::INFINITY;
        bad_state.values[57] = f32::NEG_INFINITY;
        let bad_ctx = FaceContext {
            valence: f32::NAN,
            arousal: f32::INFINITY,
            gaze_x: f32::NEG_INFINITY,
            ..FaceContext::default()
        };
        let out = jepa
            .step_anticipatory(
                &RigClass::BipedFace,
                &bad_state,
                &bad_state,
                &bad_ctx,
                Some(&bad_ctx),
                f32::NAN,
                None,
            )
            .expect("anticipatory step must succeed for BipedFace");
        assert!(out.values.iter().all(|v| v.is_finite()));
    }
}
