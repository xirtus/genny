// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A body's instinct: tell it where the hands, the feet and the head are and
//! it knows how the spine, collar bones, elbows and knees go with them.
//!
//! A small network learned from many moves (`foreplay-rehearsal` trains it).
//! It holds no clip and no timing: one pose question in, one pose out, so our
//! own moves only plan hands, feet and hips, and the rest of the body follows
//! the way people's bodies do. [`crate::comfort`] then brings the hands and
//! feet exactly where they belong.

use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

pub use crate::rig_instinct::{
    InstinctBus, RIG_INSTINCT_MAGIC, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
    is_biped_anatomy_bone,
};

/// The parts that are asked for, in this order.
pub const TIPS: [&str; 5] = ["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"];
/// The joints it answers for; hips and ends stay with the caller.
pub const JOINTS: [&str; 22] = [
    "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
];
pub const IN: usize = 18;
pub const OUT: usize = JOINTS.len() * 6;
/// Leg length that makes a place a plain number near one.
const REACH: f32 = 0.84;
const MAGIC: &[u8; 8] = b"FPINST01";

/// Fully connected layers with smooth bends between them.
#[derive(Clone, Debug, PartialEq)]
pub struct Instinct {
    pub mean: [f32; IN],
    pub scale: [f32; IN],
    /// Sizes from `IN` to `OUT`, and per layer weights (row per output) then
    /// offsets.
    pub sizes: Vec<usize>,
    pub layers: Vec<(Vec<f32>, Vec<f32>)>,
    /// Where it learned, one line per source, as written by the trainer.
    pub sources: String,
}

/// The question for a pose: places seen from the hips, and which way is up.
#[must_use]
pub fn ask(hips: (Vec3, Quat), tips: [Vec3; 5]) -> [f32; IN] {
    let back = hips.1.inverse();
    let mut x = [0.0; IN];
    for (k, t) in tips.iter().enumerate() {
        x[k * 3..k * 3 + 3].copy_from_slice(&(back * (*t - hips.0) / REACH).to_array());
    }
    x[15..].copy_from_slice(&(back * Vec3::Y).to_array());
    x
}

/// Stack scratch width for zero-alloc forward passes.
const STACK_SCRATCH: usize = 256;

/// Pre-resolved skeleton joint indices for [`JOINTS`] so [`Instinct::pose_into`]
/// skips all 22 linear name scans per frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkeletonJointMap {
    pub joints: [Option<usize>; JOINTS.len()],
    pub root: Option<usize>,
}

impl SkeletonJointMap {
    /// Builds an index lookup table for `sk` once per rig.
    #[must_use]
    pub fn build(sk: &Skeleton) -> Self {
        let joints = std::array::from_fn(|k| sk.names.iter().position(|m| m == JOINTS[k]));
        let root = (!sk.names.is_empty()).then_some(0);
        Self { joints, root }
    }
}

/// A turn as its first two axes, which a network can learn without jumps.
#[must_use]
pub fn axes(q: Quat) -> [f32; 6] {
    let m = Mat3::from_quat(q);
    let (a, b) = (m.x_axis, m.y_axis);
    [a.x, a.y, a.z, b.x, b.y, b.z]
}

#[must_use]
pub fn turn(v: &[f32]) -> Quat {
    if v.len() < 6 {
        return Quat::IDENTITY;
    }
    let a = Vec3::new(v[0], v[1], v[2]).normalize_or(Vec3::X);
    let b = Vec3::new(v[3], v[4], v[5]);
    let c = a.cross(b).normalize_or(Vec3::Z);
    Quat::from_mat3(&Mat3::from_cols(a, c.cross(a), c)).normalize()
}

/// No-grad SiLU activation (`x / (1 + exp(-x))`) for inference hot paths.
#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// 4-wide manually unrolled dot product structured for LLVM NEON/AVX auto-vectorization.
#[inline(always)]
pub(crate) fn dot_f32_unrolled4(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (ca, cb) in ac.by_ref().zip(bc.by_ref()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
        acc += x * y;
    }
    acc
}

/// 4-row × 4-lane blocked matrix-vector multiply structured for AArch64 NEON
/// (`4` independent `float32x4_t` accumulators, each input quad loaded once).
#[inline(always)]
pub(crate) fn matvec_f32_rows4(
    w: &[f32],
    biases: &[f32],
    src: &[f32],
    out: &mut [f32],
    apply_silu: bool,
) {
    let cur_len = src.len();
    let out_len = out.len().min(biases.len());
    let full_rows = out_len / 4;
    let row_stride = cur_len;
    let block_stride = cur_len * 4;

    for blk in 0..full_rows {
        let o = blk * 4;
        let wb = &w[blk * block_stride..(blk + 1) * block_stride];
        let r0 = &wb[..row_stride];
        let r1 = &wb[row_stride..row_stride * 2];
        let r2 = &wb[row_stride * 2..row_stride * 3];
        let r3 = &wb[row_stride * 3..block_stride];

        let (mut s0, mut s1, mut s2, mut s3) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
        let chunks = cur_len / 4;
        let n4 = chunks * 4;
        let x4 = &src[..n4];
        let w0 = &r0[..n4];
        let w1 = &r1[..n4];
        let w2 = &r2[..n4];
        let w3 = &r3[..n4];
        let mut i = 0usize;
        while i < n4 {
            let xv = [x4[i], x4[i + 1], x4[i + 2], x4[i + 3]];
            let v0 = [w0[i], w0[i + 1], w0[i + 2], w0[i + 3]];
            let v1 = [w1[i], w1[i + 1], w1[i + 2], w1[i + 3]];
            let v2 = [w2[i], w2[i + 1], w2[i + 2], w2[i + 3]];
            let v3 = [w3[i], w3[i + 1], w3[i + 2], w3[i + 3]];
            for k in 0..4 {
                let xk = xv[k];
                s0[k] = v0[k].mul_add(xk, s0[k]);
                s1[k] = v1[k].mul_add(xk, s1[k]);
                s2[k] = v2[k].mul_add(xk, s2[k]);
                s3[k] = v3[k].mul_add(xk, s3[k]);
            }
            i += 4;
        }
        let mut a0 = (s0[0] + s0[1]) + (s0[2] + s0[3]);
        let mut a1 = (s1[0] + s1[1]) + (s1[2] + s1[3]);
        let mut a2 = (s2[0] + s2[1]) + (s2[2] + s2[3]);
        let mut a3 = (s3[0] + s3[1]) + (s3[2] + s3[3]);
        for j in n4..cur_len {
            let rx = src[j];
            a0 = r0[j].mul_add(rx, a0);
            a1 = r1[j].mul_add(rx, a1);
            a2 = r2[j].mul_add(rx, a2);
            a3 = r3[j].mul_add(rx, a3);
        }
        let y0 = a0 + biases[o];
        let y1 = a1 + biases[o + 1];
        let y2 = a2 + biases[o + 2];
        let y3 = a3 + biases[o + 3];
        if apply_silu {
            out[o] = silu(y0);
            out[o + 1] = silu(y1);
            out[o + 2] = silu(y2);
            out[o + 3] = silu(y3);
        } else {
            out[o] = y0;
            out[o + 1] = y1;
            out[o + 2] = y2;
            out[o + 3] = y3;
        }
    }

    for o in (full_rows * 4)..out_len {
        let row = &w[o * row_stride..(o + 1) * row_stride];
        let y = dot_f32_unrolled4(row, src) + biases[o];
        out[o] = if apply_silu { silu(y) } else { y };
    }
}

/// Dual-input 4-row × 4-lane blocked matvec sweeping each weight block once
/// for both `(x, mirror(x))` to halve L1 traffic in [`Instinct::pose_into`].
#[inline(always)]
fn matvec_pair_rows4(
    w: &[f32],
    biases: &[f32],
    src_a: &[f32],
    src_b: &[f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
    apply_silu: bool,
) {
    let cur_len = src_a.len().min(src_b.len());
    let out_len = out_a.len().min(out_b.len()).min(biases.len());
    let full_rows = out_len / 4;
    let row_stride = cur_len;
    let block_stride = cur_len * 4;

    for blk in 0..full_rows {
        let o = blk * 4;
        let wb = &w[blk * block_stride..(blk + 1) * block_stride];
        let r0 = &wb[..row_stride];
        let r1 = &wb[row_stride..row_stride * 2];
        let r2 = &wb[row_stride * 2..row_stride * 3];
        let r3 = &wb[row_stride * 3..block_stride];

        let (mut a0, mut a1, mut a2, mut a3) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
        let (mut b0, mut b1, mut b2, mut b3) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
        let mut sa = src_a[..cur_len].chunks_exact(4);
        let mut sb = src_b[..cur_len].chunks_exact(4);
        let mut c0 = r0.chunks_exact(4);
        let mut c1 = r1.chunks_exact(4);
        let mut c2 = r2.chunks_exact(4);
        let mut c3 = r3.chunks_exact(4);
        for (((((va, vb), v0), v1), v2), v3) in sa
            .by_ref()
            .zip(sb.by_ref())
            .zip(c0.by_ref())
            .zip(c1.by_ref())
            .zip(c2.by_ref())
            .zip(c3.by_ref())
        {
            for k in 0..4 {
                let (xa, xb) = (va[k], vb[k]);
                let (w0, w1, w2, w3) = (v0[k], v1[k], v2[k], v3[k]);
                a0[k] = w0.mul_add(xa, a0[k]);
                a1[k] = w1.mul_add(xa, a1[k]);
                a2[k] = w2.mul_add(xa, a2[k]);
                a3[k] = w3.mul_add(xa, a3[k]);
                b0[k] = w0.mul_add(xb, b0[k]);
                b1[k] = w1.mul_add(xb, b1[k]);
                b2[k] = w2.mul_add(xb, b2[k]);
                b3[k] = w3.mul_add(xb, b3[k]);
            }
        }
        let mut sa0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
        let mut sa1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
        let mut sa2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
        let mut sa3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
        let mut sb0 = (b0[0] + b0[1]) + (b0[2] + b0[3]);
        let mut sb1 = (b1[0] + b1[1]) + (b1[2] + b1[3]);
        let mut sb2 = (b2[0] + b2[1]) + (b2[2] + b2[3]);
        let mut sb3 = (b3[0] + b3[1]) + (b3[2] + b3[3]);
        for (((((ra, rb), v0), v1), v2), v3) in sa
            .remainder()
            .iter()
            .zip(sb.remainder().iter())
            .zip(c0.remainder().iter())
            .zip(c1.remainder().iter())
            .zip(c2.remainder().iter())
            .zip(c3.remainder().iter())
        {
            sa0 += *v0 * *ra;
            sa1 += *v1 * *ra;
            sa2 += *v2 * *ra;
            sa3 += *v3 * *ra;
            sb0 += *v0 * *rb;
            sb1 += *v1 * *rb;
            sb2 += *v2 * *rb;
            sb3 += *v3 * *rb;
        }
        let ba = [sa0 + biases[o], sa1 + biases[o + 1], sa2 + biases[o + 2], sa3 + biases[o + 3]];
        let bb = [sb0 + biases[o], sb1 + biases[o + 1], sb2 + biases[o + 2], sb3 + biases[o + 3]];
        if apply_silu {
            for k in 0..4 {
                out_a[o + k] = silu(ba[k]);
                out_b[o + k] = silu(bb[k]);
            }
        } else {
            out_a[o..o + 4].copy_from_slice(&ba);
            out_b[o..o + 4].copy_from_slice(&bb);
        }
    }

    for o in (full_rows * 4)..out_len {
        let row = &w[o * row_stride..(o + 1) * row_stride];
        let (pa, pb) = dot_pair_unrolled4(row, &src_a[..cur_len], &src_b[..cur_len]);
        let ya = pa + biases[o];
        let yb = pb + biases[o];
        if apply_silu {
            out_a[o] = silu(ya);
            out_b[o] = silu(yb);
        } else {
            out_a[o] = ya;
            out_b[o] = yb;
        }
    }
}

/// Dual-input 4-wide unrolled dot product for tail rows in [`matvec_pair_rows4`].
#[inline(always)]
fn dot_pair_unrolled4(w: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let len = w.len().min(a.len()).min(b.len());
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut b0, mut b1, mut b2, mut b3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut wc = w[..len].chunks_exact(4);
    let mut ac = a[..len].chunks_exact(4);
    let mut bc = b[..len].chunks_exact(4);
    for ((cw, ca), cb) in wc.by_ref().zip(ac.by_ref()).zip(bc.by_ref()) {
        let (w0, w1, w2, w3) = (cw[0], cw[1], cw[2], cw[3]);
        a0 += w0 * ca[0];
        a1 += w1 * ca[1];
        a2 += w2 * ca[2];
        a3 += w3 * ca[3];
        b0 += w0 * cb[0];
        b1 += w1 * cb[1];
        b2 += w2 * cb[2];
        b3 += w3 * cb[3];
    }
    let mut sa = (a0 + a1) + (a2 + a3);
    let mut sb = (b0 + b1) + (b2 + b3);
    for ((&wv, &av), &bv) in wc.remainder().iter().zip(ac.remainder().iter()).zip(bc.remainder().iter()) {
        sa += wv * av;
        sb += wv * bv;
    }
    (sa, sb)
}

/// Smooth bend and its slope.
#[must_use]
pub fn bend(x: f32) -> (f32, f32) {
    let s = 1.0 / (1.0 + (-x).exp());
    (x * s, s + x * s * (1.0 - s))
}

#[cold]
fn answer_into_heap(
    mean: &[f32],
    scale: &[f32],
    layers: &[(Vec<f32>, Vec<f32>)],
    input: &[f32],
    out: &mut [f32],
) -> usize {
    let Some(last) = layers.len().checked_sub(1) else {
        return 0;
    };
    let in_len = mean.len().min(scale.len());
    if in_len == 0 {
        return 0;
    }
    let mut cur: Vec<f32> = (0..in_len)
        .map(|i| (input.get(i).copied().unwrap_or(0.0) - mean[i]) * scale[i])
        .collect();
    let mut next = Vec::new();
    for (l, (w, b)) in layers.iter().enumerate() {
        let cur_len = cur.len();
        let out_len = b.len();
        if cur_len == 0 || out_len == 0 || w.len() < cur_len.saturating_mul(out_len) {
            return 0;
        }
        if l == last {
            let write_len = out_len.min(out.len());
            for (o, &bias) in b[..write_len].iter().enumerate() {
                let row = &w[o * cur_len..(o + 1) * cur_len];
                out[o] = dot_f32_unrolled4(row, &cur) + bias;
            }
            return write_len;
        }
        next.resize(out_len, 0.0);
        for (o, (&bias, dst)) in b.iter().zip(next.iter_mut()).enumerate() {
            let row = &w[o * cur_len..(o + 1) * cur_len];
            *dst = silu(dot_f32_unrolled4(row, &cur) + bias);
        }
        std::mem::swap(&mut cur, &mut next);
    }
    0
}

#[cold]
fn answer_pair_into_heap(
    mean: &[f32],
    scale: &[f32],
    layers: &[(Vec<f32>, Vec<f32>)],
    in_a: &[f32],
    in_b: &[f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) -> usize {
    let na = answer_into_heap(mean, scale, layers, in_a, out_a);
    let nb = answer_into_heap(mean, scale, layers, in_b, out_b);
    na.min(nb)
}

fn answer_into_stack<const N: usize>(
    mean: &[f32; IN],
    scale: &[f32; IN],
    layers: &[(Vec<f32>, Vec<f32>)],
    input: &[f32],
    out: &mut [f32],
) -> usize {
    let Some(last) = layers.len().checked_sub(1) else {
        return 0;
    };
    let mut buf_a = [0.0f32; N];
    let mut buf_b = [0.0f32; N];
    for i in 0..IN {
        let val = input.get(i).copied().unwrap_or(0.0);
        buf_a[i] = (val - mean[i]) * scale[i];
    }
    let mut cur_len = IN;
    let mut a_is_src = true;

    for (l, (w, b)) in layers.iter().enumerate() {
        let out_len = b.len();
        if cur_len == 0 || out_len == 0 || w.len() < cur_len.saturating_mul(out_len) {
            return 0;
        }
        if l == last {
            let src = if a_is_src {
                &buf_a[..cur_len]
            } else {
                &buf_b[..cur_len]
            };
            let write_len = out_len.min(out.len());
            matvec_f32_rows4(w, b, src, &mut out[..write_len], false);
            return write_len;
        }
        if a_is_src {
            matvec_f32_rows4(w, b, &buf_a[..cur_len], &mut buf_b[..out_len], true);
        } else {
            matvec_f32_rows4(w, b, &buf_b[..cur_len], &mut buf_a[..out_len], true);
        }
        cur_len = out_len;
        a_is_src = !a_is_src;
    }
    0
}

fn answer_pair_into_stack<const N: usize>(
    mean: &[f32; IN],
    scale: &[f32; IN],
    layers: &[(Vec<f32>, Vec<f32>)],
    in_a: &[f32; IN],
    in_b: &[f32; IN],
    out_a: &mut [f32; OUT],
    out_b: &mut [f32; OUT],
) -> usize {
    let Some(last) = layers.len().checked_sub(1) else {
        return 0;
    };
    let mut a0 = [0.0f32; N];
    let mut a1 = [0.0f32; N];
    let mut b0 = [0.0f32; N];
    let mut b1 = [0.0f32; N];
    for i in 0..IN {
        let m = mean[i];
        let s = scale[i];
        a0[i] = (in_a[i] - m) * s;
        b0[i] = (in_b[i] - m) * s;
    }
    let mut cur_len = IN;
    let mut zero_is_src = true;

    for (l, (w, b)) in layers.iter().enumerate() {
        let out_len = b.len();
        if cur_len == 0 || out_len == 0 || w.len() < cur_len.saturating_mul(out_len) {
            return 0;
        }
        if l == last {
            let write_len = out_len.min(OUT);
            let (sa, sb) = if zero_is_src {
                (&a0[..cur_len], &b0[..cur_len])
            } else {
                (&a1[..cur_len], &b1[..cur_len])
            };
            matvec_pair_rows4(w, b, sa, sb, &mut out_a[..write_len], &mut out_b[..write_len], false);
            return write_len;
        }
        if zero_is_src {
            matvec_pair_rows4(w, b, &a0[..cur_len], &b0[..cur_len], &mut a1[..out_len], &mut b1[..out_len], true);
        } else {
            matvec_pair_rows4(w, b, &a1[..cur_len], &b1[..cur_len], &mut a0[..out_len], &mut b0[..out_len], true);
        }
        cur_len = out_len;
        zero_is_src = !zero_is_src;
    }
    0
}

impl Instinct {
    /// Zero-alloc forward pass for networks with hidden widths `<= 256`
    /// (falls back to heap scratch only for wider hidden layers).
    ///
    /// Returns the number of scalar outputs written into `out`, or `0` if the
    /// network has no layers or malformed layer dimensions.
    pub fn answer_into(&self, input: &[f32], out: &mut [f32]) -> usize {
        let Some(last) = self.layers.len().checked_sub(1) else {
            return 0;
        };
        let max_h = self.layers[..last]
            .iter()
            .map(|(_, b)| b.len())
            .fold(IN, usize::max);
        if max_h <= 64 {
            answer_into_stack::<64>(&self.mean, &self.scale, &self.layers, input, out)
        } else if max_h <= 128 {
            answer_into_stack::<128>(&self.mean, &self.scale, &self.layers, input, out)
        } else if max_h <= STACK_SCRATCH {
            answer_into_stack::<STACK_SCRATCH>(&self.mean, &self.scale, &self.layers, input, out)
        } else {
            answer_into_heap(&self.mean, &self.scale, &self.layers, input, out)
        }
    }

    /// Evaluates `(in_a, in_b)` simultaneously with one weight sweep per layer.
    fn answer_pair_into(
        &self,
        in_a: &[f32; IN],
        in_b: &[f32; IN],
        out_a: &mut [f32; OUT],
        out_b: &mut [f32; OUT],
    ) -> usize {
        let Some(last) = self.layers.len().checked_sub(1) else {
            return 0;
        };
        let max_h = self.layers[..last]
            .iter()
            .map(|(_, b)| b.len())
            .fold(IN, usize::max);
        if max_h <= 64 {
            answer_pair_into_stack::<64>(&self.mean, &self.scale, &self.layers, in_a, in_b, out_a, out_b)
        } else if max_h <= 128 {
            answer_pair_into_stack::<128>(&self.mean, &self.scale, &self.layers, in_a, in_b, out_a, out_b)
        } else if max_h <= STACK_SCRATCH {
            answer_pair_into_stack::<STACK_SCRATCH>(&self.mean, &self.scale, &self.layers, in_a, in_b, out_a, out_b)
        } else {
            answer_pair_into_heap(&self.mean, &self.scale, &self.layers, in_a, in_b, out_a, out_b)
        }
    }

    /// Raw answer for a question from [`ask`].
    #[must_use]
    pub fn answer(&self, x: &[f32; IN]) -> Vec<f32> {
        let Some((_, last_b)) = self.layers.last() else {
            return Vec::new();
        };
        let mut out = vec![0.0f32; last_b.len()];
        let n = self.answer_into(x, &mut out);
        out.truncate(n);
        out
    }

    /// Zero-alloc pose evaluation using a pre-resolved [`SkeletonJointMap`].
    ///
    /// Leaves `rot` untouched if the network has no layers or produces fewer
    /// than `OUT` scalars; safely ignores any joint index past `rot.len()`.
    pub fn pose_into(
        &self,
        hips: (Vec3, Quat),
        tips: [Vec3; 5],
        map: &SkeletonJointMap,
        rot: &mut [Quat],
    ) {
        let x = ask(hips, tips);
        let mx = mirror(&x);
        let mut straight = [0.0f32; OUT];
        let mut other = [0.0f32; OUT];
        if self.answer_pair_into(&x, &mx, &mut straight, &mut other) < OUT {
            return;
        }
        for (k, slot_idx) in map.joints.iter().enumerate() {
            let Some(j) = *slot_idx else { continue };
            let Some(dst) = rot.get_mut(j) else { continue };
            let o = twin(k);
            let q = turn(&other[o * 6..o * 6 + 6]);
            let q = Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
            *dst = turn(&straight[k * 6..k * 6 + 6]).slerp(q, 0.5);
        }
        if let Some(dst) = map.root.and_then(|i| rot.get_mut(i)) {
            *dst = hips.1;
        }
    }

    /// Local turns for `sk` (joints it does not know keep what `rot` has).
    /// Left and right are asked both ways round, so nobody is one-sided.
    pub fn pose(&self, sk: &Skeleton, hips: (Vec3, Quat), tips: [Vec3; 5], rot: &mut [Quat]) {
        let map = SkeletonJointMap::build(sk);
        self.pose_into(hips, tips, &map, rot);
    }

    /// The whole answer: instinct, then every limb brought to its place by
    /// the joints that mind it least.
    pub fn fill(&self, sk: &Skeleton, body: &crate::comfort::Body, hips: (Vec3, Quat), tips: [Vec3; 5], g: &mut Globals) {
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        self.pose(sk, hips, tips, &mut rot);
        sk.fk(hips.0, &rot, g);
        bring(sk, body, tips, g);
    }

    /// Lets a planned pose have the back, collar bones, elbows and knees that
    /// go with it: `share` of the way (`0..=1`) to what instinct says. Hips,
    /// hands, feet and head stay as they were planned, places and turns.
    pub fn advise(&self, sk: &Skeleton, body: &crate::comfort::Body, share: f32, g: &mut Globals) {
        let Some(at) = TIPS.iter().map(|n| sk.names.iter().position(|m| m == n)).collect::<Option<Vec<_>>>() else { return };
        let tips = std::array::from_fn(|k| g.pos[at[k]]);
        let hips = (g.pos[0], g.rot[0]);
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        self.pose(sk, hips, tips, &mut rot);
        let mut said = Globals::default();
        sk.fk(hips.0, &rot, &mut said);
        let keep = g.rot.clone();
        let planned = |j: usize| at.contains(&j) || !JOINTS.contains(&sk.names[j].as_str()) || sk.names[j].ends_with("ToeBase");
        // Turns in the world, then back to local ones.
        let world: Vec<Quat> = (0..sk.len()).map(|j| if planned(j) { keep[j] } else { keep[j].slerp(said.rot[j], share) }).collect();
        for j in 0..sk.len() {
            rot[j] = sk.parents[j].map_or(world[j], |p| world[p].inverse() * world[j]).normalize();
        }
        sk.fk(hips.0, &rot, g);
        bring(sk, body, tips, g);
        for &j in &at[..4] {
            body.spin(g, j, keep[j] * g.rot[j].inverse());
        }
        // Most sources turn the palm in the wrist. In a real arm the forearm
        // rolls: it takes over what the wrist would have to twist.
        for &hand in &at[..2] {
            let Some(arm) = sk.parents[hand] else { continue };
            let bone = sk.offsets[hand].normalize_or(Vec3::X);
            let q = g.rot[arm].inverse() * keep[hand];
            let roll = 2.0 * q.xyz().dot(bone).atan2(q.w);
            let roll = (roll + PI).rem_euclid(TAU) - PI;
            body.spin(g, arm, Quat::from_axis_angle((g.rot[arm] * bone).normalize(), roll));
            body.spin(g, hand, keep[hand] * g.rot[hand].inverse());
        }
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = MAGIC.to_vec();
        let mut n = |x: usize| o.extend((x as u32).to_le_bytes());
        n(self.sizes.len());
        self.sizes.iter().for_each(|s| n(*s));
        n(self.sources.len());
        o.extend(self.sources.as_bytes());
        for v in self.mean.iter().chain(&self.scale).chain(self.layers.iter().flat_map(|l| l.0.iter().chain(&l.1))) {
            o.extend(v.to_le_bytes());
        }
        o
    }

    /// `None` if the bytes are not one of these or do not fit together.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut at = b.strip_prefix(MAGIC)?;
        let mut take = |n: usize| -> Option<&[u8]> { let (a, r) = at.split_at_checked(n)?; at = r; Some(a) };
        let mut n = || -> Option<usize> { Some(u32::from_le_bytes(take(4)?.try_into().ok()?) as usize) };
        let count = n()?;
        if !(2..=9).contains(&count) { return None }
        let sizes = (0..count).map(|_| n()).collect::<Option<Vec<_>>>()?;
        let len = n()?;
        if sizes[0] != IN || sizes[count - 1] != OUT || sizes.iter().any(|s| *s == 0 || *s > 4096) { return None }
        let sources = String::from_utf8(take(len)?.to_vec()).ok()?;
        let mut f = |n: usize| -> Option<Vec<f32>> {
            let bytes = n.checked_mul(4)?;
            let slice = take(bytes)?;
            let mut v = Vec::with_capacity(n);
            for c in slice.chunks_exact(4) {
                let x = f32::from_le_bytes(c.try_into().ok()?);
                if !x.is_finite() {
                    return None;
                }
                v.push(x);
            }
            Some(v)
        };
        let mean = f(IN)?.try_into().ok()?;
        let scale = f(IN)?.try_into().ok()?;
        let mut layers = Vec::with_capacity(count - 1);
        for s in sizes.windows(2) {
            let w_count = s[0].checked_mul(s[1])?;
            layers.push((f(w_count)?, f(s[1])?));
        }
        at.is_empty().then_some(Self { mean, scale, sizes, layers, sources })
    }
}

/// Hands and feet to their places, whoever minds least moving most.
pub fn bring(sk: &Skeleton, body: &crate::comfort::Body, tips: [Vec3; 5], g: &mut Globals) {
    let j = |n: &str| sk.names.iter().position(|m| m == n);
    for _ in 0..2 {
        for (k, (tip, top)) in [("LeftHand", "LeftShoulder"), ("RightHand", "RightShoulder"), ("LeftFoot", "LeftLeg"), ("RightFoot", "RightLeg")].iter().enumerate() {
            let (Some(tip), Some(top)) = (j(tip), j(top)) else { continue };
            let chain = body.chain(top, tip);
            body.reach(g, &chain, tip, tips[k], &[]);
        }
    }
}

/// The question a mirror would ask.
#[must_use]
pub fn mirror(x: &[f32; IN]) -> [f32; IN] {
    let mut m = *x;
    for (a, b) in [(0, 3), (3, 0), (6, 9), (9, 6)] {
        m[a..a + 3].copy_from_slice(&x[b..b + 3]);
    }
    for i in (0..IN).step_by(3) {
        m[i] = -m[i];
    }
    m
}

/// The same joint on the other side.
#[must_use]
pub fn twin(k: usize) -> usize {
    match k { 0..=5 => k, 6..=9 => k + 4, 10..=13 => k - 4, 14..=17 => k + 4, _ => k - 4 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some() -> Instinct {
        let sizes = vec![IN, 8, OUT];
        let mut s = 1u32;
        let mut r = |n: usize| (0..n).map(|_| { s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (s >> 16) as f32 / 65536.0 - 0.5 }).collect::<Vec<_>>();
        let layers = sizes.windows(2).map(|w| (r(w[0] * w[1]), r(w[1]))).collect();
        Instinct { mean: [0.1; IN], scale: [1.0; IN], sizes, layers, sources: "own".into() }
    }

    #[test]
    fn it_reads_back_as_written_and_refuses_the_rest() {
        let a = some();
        let b = a.to_bytes();
        assert_eq!(Instinct::from_bytes(&b), Some(a));
        assert!(Instinct::from_bytes(&b[..b.len() - 1]).is_none());
        assert!(Instinct::from_bytes(b"something else entirely").is_none());
    }

    #[test]
    fn a_turn_survives_as_axes() {
        let q = Quat::from_euler(bevy_math::EulerRot::XYZ, 0.4, -1.1, 2.0);
        assert!(turn(&axes(q)).angle_between(q) < 1e-3);
    }

    /// Whatever the network says, a mirrored question gets the mirrored pose.
    #[test]
    fn nobody_is_one_sided() {
        let (n, sk) = (some(), crate::own::skeleton());
        let tips = [Vec3::new(0.5, 1.2, 0.2), Vec3::new(-0.2, 1.0, 0.4), Vec3::new(0.1, 0.1, 0.2), Vec3::new(-0.2, 0.1, -0.1), Vec3::new(0.05, 1.6, 0.1)];
        let x = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
        let other = [x(tips[1]), x(tips[0]), x(tips[3]), x(tips[2]), x(tips[4])];
        let (mut a, mut b) = (vec![Quat::IDENTITY; sk.len()], vec![Quat::IDENTITY; sk.len()]);
        n.pose(&sk, (Vec3::Y, Quat::IDENTITY), tips, &mut a);
        n.pose(&sk, (Vec3::Y, Quat::IDENTITY), other, &mut b);
        for (k, name) in JOINTS.iter().enumerate() {
            let j = sk.find(&[name]).unwrap();
            let o = sk.find(&[JOINTS[twin(k)]]).unwrap();
            let q = Quat::from_xyzw(b[o].x, -b[o].y, -b[o].z, b[o].w);
            assert!(a[j].angle_between(q) < 2e-3, "{name}");
        }
    }

    #[test]
    fn safety_empty_layers_short_slices_and_overflow_bytes() {
        let empty = Instinct {
            mean: [0.0; IN],
            scale: [1.0; IN],
            sizes: vec![IN],
            layers: Vec::new(),
            sources: String::new(),
        };
        assert!(empty.answer(&[0.0; IN]).is_empty());
        let mut out = [0.0f32; OUT];
        assert_eq!(empty.answer_into(&[0.0; IN], &mut out), 0);

        let sk = crate::own::skeleton();
        let mut short_rot = vec![Quat::from_rotation_x(0.2); 2];
        let kept = short_rot.clone();
        empty.pose(&sk, (Vec3::Y, Quat::IDENTITY), [Vec3::ZERO; 5], &mut short_rot);
        assert_eq!(short_rot, kept);

        let net = some();
        let mut tiny_rot = [Quat::from_rotation_z(0.3); 1];
        net.pose(&sk, (Vec3::Y, Quat::from_rotation_y(0.5)), [Vec3::ZERO; 5], &mut tiny_rot);
        assert!(tiny_rot[0].angle_between(Quat::from_rotation_y(0.5)) < 1e-5);
        let mut zero_rot: [Quat; 0] = [];
        net.pose(&sk, (Vec3::Y, Quat::IDENTITY), [Vec3::ZERO; 5], &mut zero_rot);
        assert_eq!(turn(&[1.0, 0.0]), Quat::IDENTITY);

        // Overflowing size dimensions / count rejected cleanly.
        let mut bad = MAGIC.to_vec();
        bad.extend(3u32.to_le_bytes());
        bad.extend((IN as u32).to_le_bytes());
        bad.extend(u32::MAX.to_le_bytes());
        bad.extend((OUT as u32).to_le_bytes());
        bad.extend(0u32.to_le_bytes());
        assert!(Instinct::from_bytes(&bad).is_none());

        // answer_into matches answer exactly.
        let x = [0.25f32; IN];
        let v_ref = net.answer(&x);
        let mut v_fast = [0.0f32; OUT];
        assert_eq!(net.answer_into(&x, &mut v_fast), OUT);
        for (a, b) in v_ref.iter().zip(v_fast.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        // pose_into matches pose exactly.
        let tips = [
            Vec3::new(0.4, 1.2, 0.3),
            Vec3::new(-0.3, 1.1, 0.2),
            Vec3::new(0.1, 0.1, 0.15),
            Vec3::new(-0.15, 0.08, -0.1),
            Vec3::new(0.0, 1.6, 0.05),
        ];
        let map = SkeletonJointMap::build(&sk);
        let mut r_a = vec![Quat::IDENTITY; sk.len()];
        let mut r_b = vec![Quat::IDENTITY; sk.len()];
        net.pose(&sk, (Vec3::Y, Quat::IDENTITY), tips, &mut r_a);
        net.pose_into((Vec3::Y, Quat::IDENTITY), tips, &map, &mut r_b);
        for (qa, qb) in r_a.iter().zip(r_b.iter()) {
            assert_eq!(qa, qb);
        }
    }
}

#[cfg(test)]
mod advice {
    use super::*;
    use crate::{comfort::Body, swim};

    /// Whatever the network says (this one always says T-pose), hands, feet
    /// and head stay where the move wants them, turned as it wants them.
    #[test]
    fn advice_leaves_hands_and_feet_in_their_places() {
        let rest = axes(Quat::IDENTITY);
        let net = Instinct { mean: [0.0; IN], scale: [1.0; IN], sizes: vec![IN, OUT], layers: vec![(vec![0.0; IN * OUT], (0..OUT).map(|i| rest[i % 6]).collect())], sources: String::new() };
        let s = swim::Swimmer::default();
        let body = Body::human(&s.sk);
        let tips = TIPS.map(|n| s.sk.find(&[n]).expect("our own skeleton"));
        let mut m = swim::Moment::default();
        for i in 0..20 {
            s.at(swim::Stroke::Crawl, i as f32 / 20.0, 0.0, &mut m);
            let mut plan = Globals::default();
            s.sk.fk(m.root, &m.rot, &mut plan);
            let mut g = plan.clone();
            net.advise(&s.sk, &body, 0.5, &mut g);
            for j in &tips[..4] {
                let off = g.pos[*j].distance(plan.pos[*j]);
                assert!(off < 0.02, "{} is {off} m off", s.sk.names[*j]);
                assert!(g.rot[*j].angle_between(plan.rot[*j]) < 0.01);
            }
            assert!(g.pos.iter().all(|p| p.is_finite()));
        }
    }
}
