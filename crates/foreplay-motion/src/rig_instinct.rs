// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Generalized articulated-rig instinct (`FPINST02`) with strict OSC/MIDI-style
//! [`RigClass`] and namespace bus isolation.
//!
//! While [`crate::instinct::Instinct`] (`FPINST01`) specializes in the fixed
//! 18-input → 22-joint humanoid mapping (`/rig/biped/core`), [`RigInstinct`]
//! works for **any** articulated skeleton or isolated secondary rig bus:
//! - `/rig/biped/anatomy` ([`RigClass::BipedAnatomy`]): pelvic, chest, soft-tissue,
//!   and anatomical extra bones on a biped.
//! - `/rig/biped/face` ([`RigClass::BipedFace`]): 65-channel scalar FACS facial
//!   muscle controller (`FPFACE01`, strictly excluded from `BipedAnatomy`).
//! - `/rig/biped/aux` ([`RigClass::BipedAux`]): fingers, jaw, eyes, ears, hair,
//!   cloth, and non-anatomy extra bones on a biped.
//! - `/rig/quadruped` ([`RigClass::Quadruped`]): horses, dogs, wolves, deer, etc.
//! - `/rig/arachnid` ([`RigClass::Arachnid`]): 8-legged spiders and similar rigs.
//! - `/rig/avian` ([`RigClass::Avian`]): birds and winged creatures.
//! - `/rig/custom/<slug>` ([`RigClass::Custom`]): any other articulated topology.
//!
//! Every [`RigInstinct`] enforces checked routing via [`RigInstinct::predict_checked`]
//! and [`RigInstinct::apply_checked`] (and multi-bus routing via [`InstinctBus`]):
//! signals from one `RigClass` or schema **never** mutate a different rig class.

use crate::instinct::{bend, turn};
use crate::skeleton::Skeleton;
use bevy_math::{Quat, Vec3};
use std::collections::HashSet;
use std::fmt;

/// Binary magic header for generalized rig instinct payloads.
pub const RIG_INSTINCT_MAGIC: &[u8; 8] = b"FPINST02";
const MAX_NAME_BYTES: usize = 4096;
const MAX_TIPS: usize = 512;
const MAX_CHANNELS: usize = 4096;
const MAX_LAYER_WIDTH: usize = 8192;

/// Strict rig-class isolation tag, modeled after OSC/MIDI bus channels.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RigClass {
    BipedCore,
    BipedAnatomy,
    BipedAux,
    BipedFace,
    Quadruped,
    Arachnid,
    Avian,
    Custom(String),
}

impl RigClass {
    /// Canonical OSC-style namespace for this rig class.
    #[must_use]
    pub fn namespace(&self) -> String {
        match self {
            Self::BipedCore => "/rig/biped/core".into(),
            Self::BipedAnatomy => "/rig/biped/anatomy".into(),
            Self::BipedAux => "/rig/biped/aux".into(),
            Self::BipedFace => "/rig/biped/face".into(),
            Self::Quadruped => "/rig/quadruped".into(),
            Self::Arachnid => "/rig/arachnid".into(),
            Self::Avian => "/rig/avian".into(),
            Self::Custom(s) => format!("/rig/custom/{}", slugify_segment(s)),
        }
    }

    /// Compact stable label stored in binary headers and JSON manifests.
    #[must_use]
    pub fn as_label(&self) -> String {
        match self {
            Self::BipedCore => "biped_core".into(),
            Self::BipedAnatomy => "biped_anatomy".into(),
            Self::BipedAux => "biped_aux".into(),
            Self::BipedFace => "biped_face".into(),
            Self::Quadruped => "quadruped".into(),
            Self::Arachnid => "arachnid".into(),
            Self::Avian => "avian".into(),
            Self::Custom(s) => format!("custom:{}", slugify_segment(s)),
        }
    }

    /// Parses either a label (`"biped_anatomy"`, `"biped_face"`, `"quadruped"`, `"custom:dragon"`)
    /// or an OSC namespace (`"/rig/biped/anatomy"`, `"/rig/biped/face"`, `"/rig/quadruped"`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "biped_core" | "bipedcore" | "/rig/biped/core" => Some(Self::BipedCore),
            "biped_anatomy" | "bipedanatomy" | "/rig/biped/anatomy" => Some(Self::BipedAnatomy),
            "biped_aux" | "bipedaux" | "/rig/biped/aux" => Some(Self::BipedAux),
            "biped_face" | "bipedface" | "/rig/biped/face" => Some(Self::BipedFace),
            "quadruped" | "/rig/quadruped" => Some(Self::Quadruped),
            "arachnid" | "/rig/arachnid" => Some(Self::Arachnid),
            "avian" | "/rig/avian" => Some(Self::Avian),
            _ => {
                if let Some(rest) = t.strip_prefix("custom:") {
                    Some(Self::Custom(slugify_segment(rest)))
                } else if let Some(rest) = t.strip_prefix("/rig/custom/") {
                    Some(Self::Custom(slugify_segment(rest)))
                } else {
                    None
                }
            }
        }
    }

    /// Full OSC-style channel address for `bone_name` under this rig class.
    #[must_use]
    pub fn address_for(&self, bone_name: &str) -> String {
        format!("{}/{}", self.namespace(), bone_name.trim())
    }
}

impl fmt::Display for RigClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_label())
    }
}

fn slugify_segment(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "rig".into()
    } else {
        out
    }
}

/// Classifies a facial muscle/expression bone into [`RigClass::BipedFace`]
/// (`/rig/biped/face`) so facial channels never misroute into pelvic anatomy
/// or body core buses.
#[must_use]
pub fn is_biped_face_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("butt_cheek") || n.contains("glute") {
        return false;
    }
    const FACE_TOKENS: &[&str] = &[
        "brow", "frontalis", "corrugator", "eyelid", "blink", "oculi", "cheek",
        "zygomatic", "nasolabial", "nostril", "lip", "mouth", "jaw", "chin",
        "mentalis", "risorius", "buccinator", "tongue", "eye_", "eyeball",
        "smile", "frown", "facs",
    ];
    FACE_TOKENS.iter().any(|tok| n.contains(tok))
}

/// Classifies an extra (non-core) humanoid bone into [`RigClass::BipedAnatomy`]
/// versus [`RigClass::BipedAux`] / [`RigClass::BipedFace`] so anatomical
/// soft-tissue buses stay strictly isolated from facial cheeks, fingers, hair,
/// and clothing accessories.
#[must_use]
pub fn is_biped_anatomy_bone(name: &str) -> bool {
    if is_biped_face_bone(name) {
        return false;
    }
    let n = name.to_ascii_lowercase();
    const ANATOMY_TOKENS: &[&str] = &[
        "vulva", "labia", "clit", "vagina", "anus", "rectum", "pelvic", "perine",
        "penis", "shaft", "glans", "testis", "testicle", "scrot", "dick", "cock",
        "breast", "boob", "nipple", "areola", "glute", "butt", "butt_cheek", "pubic",
        "pectoral", "groin", "jiggle", "ball_", "balls",
    ];
    ANATOMY_TOKENS.iter().any(|tok| n.contains(tok))
}

/// Errors produced by checked cross-rig routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RigError {
    ClassMismatch { expected: RigClass, got: RigClass },
    NamespaceMismatch { expected: String, got: String },
    SchemaMismatch { expected: u64, got: u64 },
    BusNotFound(String),
    BusMuted(String),
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClassMismatch { expected, got } => {
                write!(f, "rig class mismatch: bus expects {expected}, target is {got}")
            }
            Self::NamespaceMismatch { expected, got } => {
                write!(f, "rig namespace mismatch: bus expects {expected}, target is {got}")
            }
            Self::SchemaMismatch { expected, got } => {
                write!(f, "rig schema hash mismatch: expected {expected:016x}, got {got:016x}")
            }
            Self::BusNotFound(ns) => write!(f, "rig bus not found: {ns}"),
            Self::BusMuted(ns) => write!(f, "rig bus is muted: {ns}"),
        }
    }
}

impl std::error::Error for RigError {}

/// Describes a single animated bone channel predicted by a [`RigInstinct`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigChannel {
    /// Full OSC-style channel address (e.g. `"/rig/biped/anatomy/Vulva"`).
    pub address: String,
    /// Exact bone name in the skeleton (never stripped of suffixes like `.001` or `.L`).
    pub name: String,
    /// Exact parent bone name in the skeleton.
    pub parent: String,
    /// Whether this channel also predicts parent-relative local position offset.
    pub predict_pos: bool,
    /// Rest parent-relative local position in metres (or skeleton units).
    pub rest_local_pos: [f32; 3],
    /// Rest parent-relative local rotation quaternion `[x, y, z, w]`.
    pub rest_local_rot: [f32; 4],
}

impl RigChannel {
    /// Constructs a channel with its canonical OSC-style address derived from `rig_class`.
    #[must_use]
    pub fn new(
        rig_class: &RigClass,
        name: String,
        parent: String,
        predict_pos: bool,
        rest_local_pos: [f32; 3],
        rest_local_rot: [f32; 4],
    ) -> Self {
        let address = rig_class.address_for(&name);
        Self {
            address,
            name,
            parent,
            predict_pos,
            rest_local_pos,
            rest_local_rot,
        }
    }

    /// Number of scalar network outputs occupied by this channel.
    #[must_use]
    pub const fn output_width(&self) -> usize {
        if self.predict_pos { 9 } else { 6 }
    }

    #[must_use]
    pub fn rest_pos(&self) -> Vec3 {
        Vec3::from_array(self.rest_local_pos)
    }

    #[must_use]
    pub fn rest_rot(&self) -> Quat {
        let q = Quat::from_array(self.rest_local_rot);
        if q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    }
}

/// Structural contract describing rig class, OSC namespace, root, scale, tip
/// inputs, and output channels.
#[derive(Clone, Debug, PartialEq)]
pub struct RigSchema {
    pub rig_class: RigClass,
    pub namespace: String,
    pub root: String,
    pub scale_m: f32,
    pub tips: Vec<String>,
    pub channels: Vec<RigChannel>,
}

impl RigSchema {
    /// Constructs a schema with its canonical OSC namespace populated from `rig_class`.
    #[must_use]
    pub fn new(
        rig_class: RigClass,
        root: String,
        scale_m: f32,
        tips: Vec<String>,
        channels: Vec<RigChannel>,
    ) -> Self {
        let namespace = rig_class.namespace();
        Self {
            rig_class,
            namespace,
            root,
            scale_m,
            tips,
            channels,
        }
    }

    /// Deterministic FNV-1a 64-bit hash identifying this exact rig contract
    /// `(rig_class, namespace, root, tips, channels)`.
    #[must_use]
    pub fn schema_hash(&self) -> u64 {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0100_0000_01b3;
        let mut h = OFFSET;
        let mix = |hash: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *hash ^= u64::from(b);
                *hash = hash.wrapping_mul(PRIME);
            }
        };
        let mix_str = |hash: &mut u64, s: &str| {
            mix(hash, &(s.len() as u32).to_le_bytes());
            mix(hash, s.as_bytes());
        };
        mix_str(&mut h, &self.rig_class.as_label());
        mix_str(&mut h, &self.namespace);
        mix_str(&mut h, &self.root);
        mix(&mut h, &(self.tips.len() as u32).to_le_bytes());
        for t in &self.tips {
            mix_str(&mut h, t);
        }
        mix(&mut h, &(self.channels.len() as u32).to_le_bytes());
        for ch in &self.channels {
            mix_str(&mut h, &ch.address);
            mix_str(&mut h, &ch.name);
            mix_str(&mut h, &ch.parent);
            mix(&mut h, &[u8::from(ch.predict_pos)]);
        }
        h
    }

    /// Input feature dimension: `tips.len() * 3 + 3`.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.tips.len() * 3 + 3
    }

    /// Output vector dimension across all channels.
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.channels.iter().map(RigChannel::output_width).sum()
    }

    /// Starting index inside the flat output vector for each channel.
    #[must_use]
    pub fn channel_offsets(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.channels.len());
        let mut off = 0;
        for ch in &self.channels {
            out.push(off);
            off += ch.output_width();
        }
        out
    }

    /// Checks structural invariants, OSC namespace agreement, and finiteness.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let expected_ns = self.rig_class.namespace();
        if self.namespace != expected_ns
            || self.root.is_empty()
            || !self.scale_m.is_finite()
            || self.scale_m <= 0.0
            || self.tips.is_empty()
            || self.tips.len() > MAX_TIPS
            || self.channels.is_empty()
            || self.channels.len() > MAX_CHANNELS
        {
            return false;
        }
        if self.tips.iter().any(|t| t.is_empty() || t.len() > MAX_NAME_BYTES) {
            return false;
        }
        let prefix = format!("{}/", self.namespace);
        for ch in &self.channels {
            if ch.name.is_empty()
                || ch.name.len() > MAX_NAME_BYTES
                || ch.parent.len() > MAX_NAME_BYTES
                || !ch.address.starts_with(&prefix)
                || !ch.rest_local_pos.iter().all(|v| v.is_finite())
                || !ch.rest_local_rot.iter().all(|v| v.is_finite())
            {
                return false;
            }
        }
        true
    }

    /// Encodes a pose query into the flat input vector expected by [`RigInstinct`].
    #[must_use]
    pub fn encode_query(&self, root: (Vec3, Quat), tips: &[Vec3]) -> Vec<f32> {
        let inv_scale = 1.0 / self.scale_m.max(1e-5);
        let back = root.1.inverse();
        let mut x = vec![0.0f32; self.input_dim()];
        for k in 0..self.tips.len() {
            if let Some(&t) = tips.get(k) {
                let rel = (back * (t - root.0)) * inv_scale;
                x[k * 3..k * 3 + 3].copy_from_slice(&rel.to_array());
            }
        }
        let up = (back * Vec3::Y).to_array();
        let base = self.tips.len() * 3;
        x[base..base + 3].copy_from_slice(&up);
        x
    }
}

/// Arbitrary-width MLP predicting parent-relative transforms for one strictly
/// isolated rig bus (`FPINST02`).
#[derive(Clone, Debug, PartialEq)]
pub struct RigInstinct {
    pub schema: RigSchema,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    /// Layer widths from `schema.input_dim()` to `schema.output_dim()`.
    pub sizes: Vec<usize>,
    /// Per layer `(weights_row_major, biases)`.
    pub layers: Vec<(Vec<f32>, Vec<f32>)>,
    /// Provenance lines written by the trainer.
    pub sources: String,
}

impl RigInstinct {
    #[must_use]
    pub fn rig_class(&self) -> &RigClass {
        &self.schema.rig_class
    }

    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.schema.namespace
    }

    #[must_use]
    pub fn schema_hash(&self) -> u64 {
        self.schema.schema_hash()
    }

    /// Validates that a caller's target rig class (and optional namespace /
    /// schema hash) strictly matches this bus.
    pub fn check_route(
        &self,
        target_class: &RigClass,
        target_namespace: Option<&str>,
        expected_hash: Option<u64>,
    ) -> Result<(), RigError> {
        if &self.schema.rig_class != target_class {
            return Err(RigError::ClassMismatch {
                expected: self.schema.rig_class.clone(),
                got: target_class.clone(),
            });
        }
        if let Some(ns) = target_namespace {
            if self.schema.namespace != ns {
                return Err(RigError::NamespaceMismatch {
                    expected: self.schema.namespace.clone(),
                    got: ns.to_string(),
                });
            }
        }
        if let Some(h) = expected_hash {
            let actual = self.schema.schema_hash();
            if actual != h {
                return Err(RigError::SchemaMismatch {
                    expected: actual,
                    got: h,
                });
            }
        }
        Ok(())
    }

    /// Builds the normalized pose query vector for `(root, tips)`.
    #[must_use]
    pub fn ask(&self, root: (Vec3, Quat), tips: &[Vec3]) -> Vec<f32> {
        self.schema.encode_query(root, tips)
    }

    /// Runs the MLP forward pass on a query vector produced by [`Self::ask`].
    #[must_use]
    pub fn answer(&self, x: &[f32]) -> Vec<f32> {
        let in_dim = self.mean.len();
        let mut v: Vec<f32> = (0..in_dim)
            .map(|i| {
                let val = x.get(i).copied().unwrap_or(0.0);
                (val - self.mean[i]) * self.scale[i]
            })
            .collect();
        let last = self.layers.len().saturating_sub(1);
        for (l, (w, b)) in self.layers.iter().enumerate() {
            v = w
                .chunks_exact(v.len())
                .zip(b)
                .map(|(row, bias)| {
                    let s = row.iter().zip(&v).map(|(a, b)| a * b).sum::<f32>() + bias;
                    if l == last { s } else { bend(s).0 }
                })
                .collect();
        }
        v
    }

    /// Predicts parent-relative `(local_rot, optional_local_pos)` for every
    /// channel in `self.schema.channels`.
    #[must_use]
    pub fn predict(&self, root: (Vec3, Quat), tips: &[Vec3]) -> Vec<(Quat, Option<Vec3>)> {
        let x = self.ask(root, tips);
        let y = self.answer(&x);
        let mut out = Vec::with_capacity(self.schema.channels.len());
        let mut off = 0usize;
        for ch in &self.schema.channels {
            let q = turn(&y[off..off + 6]);
            let pos = if ch.predict_pos {
                let d = Vec3::new(y[off + 6], y[off + 7], y[off + 8]) * self.schema.scale_m;
                Some(ch.rest_pos() + d)
            } else {
                None
            };
            off += ch.output_width();
            out.push((q, pos));
        }
        out
    }

    /// Class-checked prediction: refuses to cross rig boundaries.
    pub fn predict_checked(
        &self,
        target_class: &RigClass,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Vec<(Quat, Option<Vec3>)>, RigError> {
        self.check_route(target_class, None, None)?;
        Ok(self.predict(root, tips))
    }

    /// Applies predicted parent-relative transforms onto matching joints of `sk`.
    pub fn apply_to_skeleton(
        &self,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        mut local_pos: Option<&mut [Vec3]>,
    ) {
        let preds = self.predict(root, tips);
        for (ch, (q, p_opt)) in self.schema.channels.iter().zip(preds) {
            let idx = sk
                .names
                .iter()
                .position(|n| n == &ch.name)
                .or_else(|| sk.names.iter().position(|n| n.eq_ignore_ascii_case(&ch.name)));
            let Some(j) = idx else { continue };
            if let Some(slot) = rot.get_mut(j) {
                *slot = q;
            }
            if let (Some(pos_slice), Some(p)) = (local_pos.as_deref_mut(), p_opt) {
                if let Some(slot) = pos_slice.get_mut(j) {
                    *slot = p;
                }
            }
        }
    }

    /// Class-checked application: returns [`RigError::ClassMismatch`] with
    /// **zero bone mutation** if `target_class` does not match this bus.
    pub fn apply_checked(
        &self,
        target_class: &RigClass,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        local_pos: Option<&mut [Vec3]>,
    ) -> Result<(), RigError> {
        self.check_route(target_class, None, None)?;
        self.apply_to_skeleton(sk, root, tips, rot, local_pos);
        Ok(())
    }

    /// Encodes this `RigInstinct` to the `FPINST02` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = RIG_INSTINCT_MAGIC.to_vec();
        let write_u32 = |o: &mut Vec<u8>, v: usize| o.extend_from_slice(&(v as u32).to_le_bytes());
        let write_str = |o: &mut Vec<u8>, s: &str| {
            write_u32(o, s.len());
            o.extend_from_slice(s.as_bytes());
        };
        let write_f32 = |o: &mut Vec<u8>, v: f32| o.extend_from_slice(&v.to_le_bytes());

        // Rig isolation header + schema
        write_str(&mut out, &self.schema.rig_class.as_label());
        write_str(&mut out, &self.schema.namespace);
        write_str(&mut out, &self.schema.root);
        write_f32(&mut out, self.schema.scale_m);
        write_u32(&mut out, self.schema.tips.len());
        for tip in &self.schema.tips {
            write_str(&mut out, tip);
        }
        write_u32(&mut out, self.schema.channels.len());
        for ch in &self.schema.channels {
            write_str(&mut out, &ch.address);
            write_str(&mut out, &ch.name);
            write_str(&mut out, &ch.parent);
            out.push(u8::from(ch.predict_pos));
            for &v in &ch.rest_local_pos {
                write_f32(&mut out, v);
            }
            for &v in &ch.rest_local_rot {
                write_f32(&mut out, v);
            }
        }

        // Network topology & provenance
        write_u32(&mut out, self.sizes.len());
        for &s in &self.sizes {
            write_u32(&mut out, s);
        }
        write_str(&mut out, &self.sources);

        // Weights & normalization
        for &v in self
            .mean
            .iter()
            .chain(&self.scale)
            .chain(self.layers.iter().flat_map(|(w, b)| w.iter().chain(b.iter())))
        {
            write_f32(&mut out, v);
        }
        out
    }

    /// Decodes and validates an `FPINST02` byte slice.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        struct Reader<'a>(&'a [u8]);
        impl<'a> Reader<'a> {
            fn take(&mut self, n: usize) -> Option<&'a [u8]> {
                let (head, rest) = self.0.split_at_checked(n)?;
                self.0 = rest;
                Some(head)
            }
            fn read_u32(&mut self) -> Option<usize> {
                Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
            }
            fn read_u8(&mut self) -> Option<u8> {
                Some(self.take(1)?[0])
            }
            fn read_f32(&mut self) -> Option<f32> {
                let v = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
                v.is_finite().then_some(v)
            }
            fn read_str(&mut self, max: usize) -> Option<String> {
                let len = self.read_u32()?;
                if len > max {
                    return None;
                }
                String::from_utf8(self.take(len)?.to_vec()).ok()
            }
            fn read_f32_vec(&mut self, n: usize) -> Option<Vec<f32>> {
                let bytes = self.take(n.checked_mul(4)?)?;
                let mut v = Vec::with_capacity(n);
                for chunk in bytes.chunks_exact(4) {
                    let arr: [u8; 4] = chunk.try_into().ok()?;
                    let x = f32::from_le_bytes(arr);
                    if !x.is_finite() {
                        return None;
                    }
                    v.push(x);
                }
                Some(v)
            }
        }

        let mut r = Reader(bytes.strip_prefix(RIG_INSTINCT_MAGIC)?);
        let rig_class = RigClass::parse(&r.read_str(MAX_NAME_BYTES)?)?;
        let namespace = r.read_str(MAX_NAME_BYTES)?;
        let root = r.read_str(MAX_NAME_BYTES)?;
        let scale_m = r.read_f32()?;
        let tip_count = r.read_u32()?;
        if tip_count == 0 || tip_count > MAX_TIPS {
            return None;
        }
        let mut tips = Vec::with_capacity(tip_count);
        for _ in 0..tip_count {
            tips.push(r.read_str(MAX_NAME_BYTES)?);
        }
        let channel_count = r.read_u32()?;
        if channel_count == 0 || channel_count > MAX_CHANNELS {
            return None;
        }
        let mut channels = Vec::with_capacity(channel_count);
        for _ in 0..channel_count {
            let address = r.read_str(MAX_NAME_BYTES)?;
            let name = r.read_str(MAX_NAME_BYTES)?;
            let parent = r.read_str(MAX_NAME_BYTES)?;
            let pred_flag = r.read_u8()?;
            if pred_flag > 1 {
                return None;
            }
            let rest_local_pos = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
            let rest_local_rot = [r.read_f32()?, r.read_f32()?, r.read_f32()?, r.read_f32()?];
            channels.push(RigChannel {
                address,
                name,
                parent,
                predict_pos: pred_flag == 1,
                rest_local_pos,
                rest_local_rot,
            });
        }
        let schema = RigSchema {
            rig_class,
            namespace,
            root,
            scale_m,
            tips,
            channels,
        };
        if !schema.is_valid() {
            return None;
        }

        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let layer_nodes = r.read_u32()?;
        if !(2..=9).contains(&layer_nodes) {
            return None;
        }
        let mut sizes = Vec::with_capacity(layer_nodes);
        for _ in 0..layer_nodes {
            let s = r.read_u32()?;
            if s == 0 || s > MAX_LAYER_WIDTH {
                return None;
            }
            sizes.push(s);
        }
        if sizes[0] != in_dim || sizes[layer_nodes - 1] != out_dim {
            return None;
        }
        let sources = r.read_str(1024 * 1024)?;

        let mean = r.read_f32_vec(in_dim)?;
        let scale = r.read_f32_vec(in_dim)?;
        let mut layers = Vec::with_capacity(layer_nodes - 1);
        for win in sizes.windows(2) {
            let w_count = win[0].checked_mul(win[1])?;
            let w = r.read_f32_vec(w_count)?;
            let b = r.read_f32_vec(win[1])?;
            layers.push((w, b));
        }
        r.0.is_empty().then_some(Self {
            schema,
            mean,
            scale,
            sizes,
            layers,
            sources,
        })
    }
}

/// Multi-bus OSC/MIDI-style router guaranteeing zero cross-class signal bleed.
///
/// Each bus owns its own namespace, [`RigClass`], schema hash, and mute state.
#[derive(Clone, Debug, Default)]
pub struct InstinctBus {
    buses: Vec<RigInstinct>,
    muted: HashSet<String>,
}

impl InstinctBus {
    #[must_use]
    pub fn new(buses: Vec<RigInstinct>) -> Self {
        Self {
            buses,
            muted: HashSet::new(),
        }
    }

    /// Mutes or unmutes a bus by its OSC namespace (e.g. `"/rig/biped/anatomy"`).
    pub fn set_muted(&mut self, namespace: &str, muted: bool) {
        if muted {
            self.muted.insert(namespace.to_string());
        } else {
            self.muted.remove(namespace);
        }
    }

    #[must_use]
    pub fn is_muted(&self, namespace: &str) -> bool {
        self.muted.contains(namespace)
    }

    #[must_use]
    pub fn namespaces(&self) -> Vec<&str> {
        self.buses.iter().map(RigInstinct::namespace).collect()
    }

    #[must_use]
    pub fn buses(&self) -> &[RigInstinct] {
        &self.buses
    }

    #[must_use]
    pub fn get(&self, namespace: &str) -> Option<&RigInstinct> {
        self.buses.iter().find(|b| b.namespace() == namespace)
    }

    /// Resolves an unmuted bus by OSC namespace and verifies target class + optional hash.
    pub fn route_checked(
        &self,
        namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
    ) -> Result<&RigInstinct, RigError> {
        let bus = self
            .get(namespace)
            .ok_or_else(|| RigError::BusNotFound(namespace.to_string()))?;
        if self.is_muted(namespace) {
            return Err(RigError::BusMuted(namespace.to_string()));
        }
        bus.check_route(target_class, Some(namespace), expected_hash)?;
        Ok(bus)
    }

    /// Applies one named bus after verifying mute state, [`RigClass`], namespace,
    /// and optional schema hash. Leaves the skeleton completely untouched on error.
    pub fn apply_checked(
        &self,
        namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        local_pos: Option<&mut [Vec3]>,
    ) -> Result<(), RigError> {
        let bus = self.route_checked(namespace, target_class, expected_hash)?;
        bus.apply_to_skeleton(sk, root, tips, rot, local_pos);
        Ok(())
    }

    /// Applies every unmuted bus matching `target_class` (ignoring all other classes).
    /// Returns the number of buses applied.
    pub fn apply_for_class(
        &self,
        target_class: &RigClass,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        mut local_pos: Option<&mut [Vec3]>,
    ) -> usize {
        let mut applied = 0usize;
        for bus in &self.buses {
            if bus.rig_class() != target_class || self.is_muted(bus.namespace()) {
                continue;
            }
            bus.apply_to_skeleton(sk, root, tips, rot, local_pos.as_deref_mut());
            applied += 1;
        }
        applied
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instinct::axes;

    fn make_bus(class: RigClass, root: &str, tip: &str, ch_name: &str, rot_q: Quat) -> RigInstinct {
        let ch = RigChannel::new(
            &class,
            ch_name.into(),
            root.into(),
            true,
            [0.02, -0.05, -0.08],
            [0.0, 0.0, 0.0, 1.0],
        );
        let schema = RigSchema::new(class, root.into(), 0.85, vec![tip.into()], vec![ch]);
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let mut bias = axes(rot_q).to_vec();
        bias.extend([0.05, -0.02, 0.01]);
        RigInstinct {
            schema,
            mean: vec![0.0; in_dim],
            scale: vec![1.0; in_dim],
            sizes: vec![in_dim, out_dim],
            layers: vec![(vec![0.0; in_dim * out_dim], bias)],
            sources: "open test".into(),
        }
    }

    #[test]
    fn fpinst02_round_trips_with_namespace_and_schema_hash() {
        let net = make_bus(
            RigClass::BipedAnatomy,
            "pelvis",
            "LeftHand",
            "Anus.L.001",
            Quat::from_rotation_x(0.3),
        );
        assert_eq!(net.namespace(), "/rig/biped/anatomy");
        assert_eq!(net.schema.channels[0].address, "/rig/biped/anatomy/Anus.L.001");
        let h1 = net.schema_hash();
        let bytes = net.to_bytes();
        assert_eq!(&bytes[..8], RIG_INSTINCT_MAGIC);
        let decoded = RigInstinct::from_bytes(&bytes).expect("decode FPINST02");
        assert_eq!(decoded, net);
        assert_eq!(decoded.schema_hash(), h1);
        assert!(RigInstinct::from_bytes(&bytes[..bytes.len() - 1]).is_none());
        assert!(RigInstinct::from_bytes(b"FPINST01garbage").is_none());
    }

    #[test]
    fn cross_talk_between_rig_classes_is_strictly_rejected_without_mutation() {
        let q_anat = Quat::from_rotation_z(0.5);
        let q_quad = Quat::from_rotation_x(0.7);
        let q_arach = Quat::from_rotation_y(-0.6);

        let anat = make_bus(RigClass::BipedAnatomy, "pelvis", "LeftHand", "Vulva", q_anat);
        let quad = make_bus(RigClass::Quadruped, "HorsePelvis", "FL_Hoof", "Vulva", q_quad);
        let arach = make_bus(RigClass::Arachnid, "Thorax", "Leg1_Tip", "Vulva", q_arach);

        // Deliberately reuse the same bone name "Vulva" to prove RigClass alone stops bleed!
        let sk = Skeleton {
            names: vec!["Root".into(), "Vulva".into()],
            parents: vec![None, Some(0)],
            offsets: vec![Vec3::ZERO, Vec3::Y * 0.1],
        };
        let orig_rot = vec![Quat::IDENTITY, Quat::from_rotation_x(0.11)];
        let orig_pos = vec![Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)];
        let mut rot = orig_rot.clone();
        let mut pos = orig_pos.clone();
        let tip = [Vec3::new(0.0, 1.0, 0.0)];

        // BipedAnatomy -> Quadruped MUST fail with zero mutation.
        let err = anat
            .apply_checked(&RigClass::Quadruped, &sk, (Vec3::ZERO, Quat::IDENTITY), &tip, &mut rot, Some(&mut pos))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: RigClass::Quadruped,
            }
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);

        // Quadruped -> Arachnid MUST fail with zero mutation.
        let err = quad
            .apply_checked(&RigClass::Arachnid, &sk, (Vec3::ZERO, Quat::IDENTITY), &tip, &mut rot, Some(&mut pos))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Arachnid,
            }
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);

        // Arachnid -> BipedCore MUST fail with zero mutation.
        let err = arach
            .apply_checked(&RigClass::BipedCore, &sk, (Vec3::ZERO, Quat::IDENTITY), &tip, &mut rot, Some(&mut pos))
            .unwrap_err();
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::Arachnid,
                got: RigClass::BipedCore,
            }
        );
        assert_eq!(rot, orig_rot);
        assert_eq!(pos, orig_pos);

        // predict_checked also rejects mismatched class.
        assert!(matches!(
            anat.predict_checked(&RigClass::Quadruped, (Vec3::ZERO, Quat::IDENTITY), &tip),
            Err(RigError::ClassMismatch { .. })
        ));

        // InstinctBus routes ONLY matching unmuted namespace and supports muting.
        let mut router = InstinctBus::new(vec![anat.clone(), quad.clone(), arach.clone()]);
        assert_eq!(
            router
                .apply_checked(
                    "/rig/quadruped",
                    &RigClass::Arachnid,
                    None,
                    &sk,
                    (Vec3::ZERO, Quat::IDENTITY),
                    &tip,
                    &mut rot,
                    Some(&mut pos)
                )
                .unwrap_err(),
            RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Arachnid,
            }
        );
        assert_eq!(rot, orig_rot);

        // Mute anatomy bus: routing returns BusMuted without mutation.
        router.set_muted("/rig/biped/anatomy", true);
        assert_eq!(
            router
                .apply_checked(
                    "/rig/biped/anatomy",
                    &RigClass::BipedAnatomy,
                    None,
                    &sk,
                    (Vec3::ZERO, Quat::IDENTITY),
                    &tip,
                    &mut rot,
                    Some(&mut pos)
                )
                .unwrap_err(),
            RigError::BusMuted("/rig/biped/anatomy".into())
        );
        assert_eq!(rot, orig_rot);

        // Unmute and apply matching class succeeds.
        router.set_muted("/rig/biped/anatomy", false);
        router
            .apply_checked(
                "/rig/biped/anatomy",
                &RigClass::BipedAnatomy,
                Some(anat.schema_hash()),
                &sk,
                (Vec3::ZERO, Quat::IDENTITY),
                &tip,
                &mut rot,
                Some(&mut pos),
            )
            .expect("matching route applies");
        assert!(rot[1].angle_between(q_anat) < 1e-3);
    }

    #[test]
    fn face_bone_classification_isolates_cheeks_from_anatomy() {
        assert!(is_biped_face_bone("cheek_raiser.L"));
        assert!(!is_biped_anatomy_bone("cheek_raiser.L"));
        assert!(is_biped_anatomy_bone("butt_cheek.L"));
    }
}
