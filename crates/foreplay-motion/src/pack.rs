// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shareable Instinct Pack (`.fipack`) binary container format.
//!
//! Supports reading **both** legacy `FPACK01` containers (single `FPINST01`
//! humanoid payload) and `FPACK02` multi-bus containers where each rig class
//! lives on its own strictly isolated OSC/MIDI-style bus with zero shared weights:
//! - `core` (`FPINST01`): `/rig/biped/core`
//! - `buses` (`FPINST02`, zero or more): `/rig/biped/anatomy`, `/rig/biped/aux`,
//!   `/rig/quadruped`, `/rig/arachnid`, `/rig/avian`, `/rig/custom/<slug>`
//! - `face` (`FPFACE01`, optional): `/rig/biped/face` (65-channel FACS muscle controller)
//!
//! `FPACK02` layout:
//! - Magic: `FPACK02` (7 bytes)
//! - Version: `2u8` (1 byte)
//! - Metadata JSON length: `u32` LE
//! - Metadata JSON bytes (UTF-8, [`PackMetadata`])
//! - Section count: `u32` LE
//! - For each section:
//!   - Section kind: `u8` (`1 = core`, `2 = legacy aux`, `3 = legacy universal`, `4 = isolated bus`, `5 = face`)
//!   - Section byte length: `u32` LE
//!   - Payload bytes (`FPINST01` for `core`, `FPINST02` for `aux`/`universal`/`bus`, `FPFACE01` for `face`)
//! - Integrity checksum: `u64` LE FNV-1a 64-bit over all preceding bytes
//!
//! A `.fipack` stores only metadata and learned network weights — never raw
//! animation clips or third-party keyframes.

use crate::face_instinct::{FACE_INSTINCT_MAGIC, FaceInstinct};
use crate::instinct::Instinct;
use crate::rig_instinct::{InstinctBus, RigClass, RigInstinct};
use std::collections::HashSet;
use std::fmt;
use std::path::Path;

/// Legacy v1 container magic bytes (read-only backwards compatibility).
pub const PACK_MAGIC_V1: &[u8; 7] = b"FPACK01";
/// Current v2 container magic bytes.
pub const PACK_MAGIC: &[u8; 7] = b"FPACK02";
/// Legacy v1 container format version.
pub const PACK_VERSION_V1: u8 = 1;
/// Current container format version.
pub const PACK_VERSION: u8 = 2;

/// `FPACK02` section tag for core humanoid `FPINST01` (`/rig/biped/core`).
pub const SECTION_CORE: u8 = 1;
/// `FPACK02` legacy section tag for a single auxiliary `FPINST02`.
pub const SECTION_AUX: u8 = 2;
/// `FPACK02` legacy section tag for a single universal `FPINST02`.
pub const SECTION_UNIVERSAL: u8 = 3;
/// `FPACK02` section tag for an isolated multi-bus `FPINST02` (multiple allowed).
pub const SECTION_BUS: u8 = 4;
/// `FPACK02` section tag for an isolated facial-muscle `FPFACE01` (`/rig/biped/face`).
pub const SECTION_FACE: u8 = 5;

/// Hard bound on JSON metadata header size (4 MiB).
const MAX_META_BYTES: usize = 4 * 1024 * 1024;
/// Hard bound on any embedded payload section size (256 MiB).
const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;
/// Hard bound on number of isolated sections in a single container.
const MAX_SECTIONS: usize = 128;
/// Minimum container size: magic + version + meta_len + count_or_len + checksum.
const MIN_PACK_BYTES: usize = 7 + 1 + 4 + 4 + 8;

/// FNV-1a 64-bit checksum over `bytes`.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Pack license classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackLicense {
    Open,
    Private,
}

impl PackLicense {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Private => "private",
        }
    }

    /// Parses `"open"` or `"private"` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, PackError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "open" => Ok(Self::Open),
            "private" => Ok(Self::Private),
            other => Err(PackError::InvalidMetadata(format!(
                "license must be \"open\" or \"private\", got \"{other}\""
            ))),
        }
    }
}

impl fmt::Display for PackLicense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Summary descriptor for one isolated `FPINST02` bus embedded inside a `.fipack`.
#[derive(Clone, Debug, PartialEq)]
pub struct PackBusInfo {
    pub rig_class: String,
    pub namespace: String,
    pub schema_hash: u64,
    pub root: String,
    pub tip_count: usize,
    pub channel_count: usize,
    pub holdout_err_deg: f32,
    pub tips: Vec<String>,
    pub channels: Vec<String>,
}

impl PackBusInfo {
    #[must_use]
    pub fn to_json(&self) -> String {
        let err = if self.holdout_err_deg.is_finite() {
            self.holdout_err_deg
        } else {
            0.0
        };
        let mut out = String::from("{");
        push_kv_str(&mut out, "rig_class", &self.rig_class, true);
        push_kv_str(&mut out, "namespace", &self.namespace, false);
        push_kv_str(&mut out, "schema_hash", &format!("{:016x}", self.schema_hash), false);
        push_kv_str(&mut out, "root", &self.root, false);
        out.push_str(&format!(",\"tip_count\":{}", self.tip_count));
        out.push_str(&format!(",\"channel_count\":{}", self.channel_count));
        out.push_str(&format!(",\"holdout_err_deg\":{err:.4}"));
        push_kv_str_array(&mut out, "tips", &self.tips);
        push_kv_str_array(&mut out, "channels", &self.channels);
        out.push('}');
        out
    }

    fn from_parser(p: &mut JsonParser<'_>) -> Result<Self, PackError> {
        let mut info = Self {
            rig_class: String::new(),
            namespace: String::new(),
            schema_hash: 0,
            root: String::new(),
            tip_count: 0,
            channel_count: 0,
            holdout_err_deg: 0.0,
            tips: Vec::new(),
            channels: Vec::new(),
        };
        p.skip_ws();
        p.expect_byte(b'{')?;
        p.skip_ws();
        if p.peek() == Some(b'}') {
            p.pos += 1;
            return Ok(info);
        }
        loop {
            p.skip_ws();
            let key = p.parse_string()?;
            p.skip_ws();
            p.expect_byte(b':')?;
            p.skip_ws();
            match key.as_str() {
                "rig_class" => info.rig_class = p.parse_string()?,
                "namespace" => info.namespace = p.parse_string()?,
                "schema_hash" => {
                    let s = p.parse_string()?;
                    info.schema_hash = u64::from_str_radix(s.trim(), 16).map_err(|e| {
                        PackError::InvalidMetadata(format!("invalid schema_hash hex: {e}"))
                    })?;
                }
                "root" => info.root = p.parse_string()?,
                "tip_count" => info.tip_count = p.parse_u64()? as usize,
                "channel_count" => info.channel_count = p.parse_u64()? as usize,
                "holdout_err_deg" => {
                    let v = p.parse_f64()? as f32;
                    if !v.is_finite() {
                        return Err(PackError::InvalidMetadata(
                            "bus holdout_err_deg must be finite".into(),
                        ));
                    }
                    info.holdout_err_deg = v;
                }
                "tips" => info.tips = p.parse_string_array()?,
                "channels" => info.channels = p.parse_string_array()?,
                _ => p.skip_value()?,
            }
            p.skip_ws();
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => {
                    return Err(PackError::InvalidMetadata(
                        "expected ',' or '}' in bus object".into(),
                    ));
                }
            }
        }
        Ok(info)
    }
}

/// Metadata header stored in a `.fipack` container.
///
/// Contains provenance and quality summary only — never raw clips or keyframes.
#[derive(Clone, Debug, PartialEq)]
pub struct PackMetadata {
    pub name: String,
    pub author: String,
    pub version: String,
    pub description: String,
    pub created_utc: String,
    pub license: String,
    pub shareable: bool,
    pub clip_count: usize,
    pub frame_count: usize,
    pub holdout_err_deg: f32,
    pub hidden_width: usize,
    pub sources: Vec<String>,
    /// Rig mode label: `"humanoid"`, `"humanoid+aux"`, `"universal"`, or `"multi-bus"`.
    pub rig_mode: String,
    pub aux_channel_count: usize,
    pub aux_holdout_err_deg: f32,
    pub aux_channels: Vec<String>,
    pub universal_tip_count: usize,
    pub universal_channel_count: usize,
    pub universal_holdout_err_deg: f32,
    pub universal_tips: Vec<String>,
    /// Per-bus metadata for every isolated `FPINST02` bus stored in `FPACK02`.
    pub buses: Vec<PackBusInfo>,
}

impl Default for PackMetadata {
    fn default() -> Self {
        Self {
            name: String::new(),
            author: String::new(),
            version: "1.0.0".into(),
            description: String::new(),
            created_utc: String::new(),
            license: PackLicense::Private.as_str().into(),
            shareable: false,
            clip_count: 0,
            frame_count: 0,
            holdout_err_deg: 0.0,
            hidden_width: 0,
            sources: Vec::new(),
            rig_mode: "humanoid".into(),
            aux_channel_count: 0,
            aux_holdout_err_deg: 0.0,
            aux_channels: Vec::new(),
            universal_tip_count: 0,
            universal_channel_count: 0,
            universal_holdout_err_deg: 0.0,
            universal_tips: Vec::new(),
            buses: Vec::new(),
        }
    }
}

impl PackMetadata {
    /// Human-readable description of the pack's isolated rig buses.
    #[must_use]
    pub fn rig_summary(&self) -> String {
        if self.rig_mode == "multi-bus" || self.buses.len() > 1 {
            let names: Vec<&str> = self.buses.iter().map(|b| b.namespace.as_str()).collect();
            return format!("Multi-bus ({} buses: {})", self.buses.len(), names.join(", "));
        }
        if self.universal_channel_count > 0 || self.rig_mode == "universal" {
            format!(
                "Universal ({} tips, {} channels)",
                self.universal_tip_count, self.universal_channel_count
            )
        } else if self.aux_channel_count > 0 || self.rig_mode == "humanoid+aux" {
            format!("Humanoid + {} aux bones", self.aux_channel_count)
        } else {
            "Humanoid".into()
        }
    }

    /// Serializes metadata to a compact UTF-8 JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
        let mut out = String::from("{");
        push_kv_str(&mut out, "name", &self.name, true);
        push_kv_str(&mut out, "author", &self.author, false);
        push_kv_str(&mut out, "version", &self.version, false);
        push_kv_str(&mut out, "description", &self.description, false);
        push_kv_str(&mut out, "created_utc", &self.created_utc, false);
        push_kv_str(&mut out, "license", &self.license, false);
        out.push_str(&format!(",\"shareable\":{}", self.shareable));
        out.push_str(&format!(",\"clip_count\":{}", self.clip_count));
        out.push_str(&format!(",\"frame_count\":{}", self.frame_count));
        out.push_str(&format!(",\"holdout_err_deg\":{:.4}", finite(self.holdout_err_deg)));
        out.push_str(&format!(",\"hidden_width\":{}", self.hidden_width));
        push_kv_str(&mut out, "rig_mode", &self.rig_mode, false);
        out.push_str(&format!(",\"aux_channel_count\":{}", self.aux_channel_count));
        out.push_str(&format!(
            ",\"aux_holdout_err_deg\":{:.4}",
            finite(self.aux_holdout_err_deg)
        ));
        out.push_str(&format!(",\"universal_tip_count\":{}", self.universal_tip_count));
        out.push_str(&format!(
            ",\"universal_channel_count\":{}",
            self.universal_channel_count
        ));
        out.push_str(&format!(
            ",\"universal_holdout_err_deg\":{:.4}",
            finite(self.universal_holdout_err_deg)
        ));
        push_kv_str_array(&mut out, "aux_channels", &self.aux_channels);
        push_kv_str_array(&mut out, "universal_tips", &self.universal_tips);
        out.push_str(",\"buses\":[");
        for (i, b) in self.buses.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&b.to_json());
        }
        out.push(']');
        push_kv_str_array(&mut out, "sources", &self.sources);
        out.push('}');
        out
    }

    /// Parses metadata from a UTF-8 JSON object (defaults v2 fields when
    /// reading legacy `FPACK01` headers).
    pub fn from_json(text: &str) -> Result<Self, PackError> {
        let mut p = JsonParser::new(text);
        let mut meta = PackMetadata::default();
        p.skip_ws();
        p.expect_byte(b'{')?;
        p.skip_ws();
        if p.peek() == Some(b'}') {
            p.pos += 1;
            p.skip_ws();
            if p.pos != p.bytes.len() {
                return Err(PackError::InvalidMetadata("trailing data after JSON object".into()));
            }
            return Ok(meta);
        }
        loop {
            p.skip_ws();
            let key = p.parse_string()?;
            p.skip_ws();
            p.expect_byte(b':')?;
            p.skip_ws();
            match key.as_str() {
                "name" => meta.name = p.parse_string()?,
                "author" => meta.author = p.parse_string()?,
                "version" => meta.version = p.parse_string()?,
                "description" => meta.description = p.parse_string()?,
                "created_utc" => meta.created_utc = p.parse_string()?,
                "license" => {
                    let lic = p.parse_string()?;
                    let parsed = PackLicense::parse(&lic)?;
                    meta.license = parsed.as_str().into();
                }
                "shareable" => meta.shareable = p.parse_bool()?,
                "clip_count" => meta.clip_count = p.parse_u64()? as usize,
                "frame_count" => meta.frame_count = p.parse_u64()? as usize,
                "holdout_err_deg" => {
                    let v = p.parse_f64()? as f32;
                    if !v.is_finite() {
                        return Err(PackError::InvalidMetadata(
                            "holdout_err_deg must be finite".into(),
                        ));
                    }
                    meta.holdout_err_deg = v;
                }
                "hidden_width" => meta.hidden_width = p.parse_u64()? as usize,
                "sources" => meta.sources = p.parse_string_array()?,
                "rig_mode" => meta.rig_mode = p.parse_string()?,
                "aux_channel_count" => meta.aux_channel_count = p.parse_u64()? as usize,
                "aux_holdout_err_deg" => {
                    let v = p.parse_f64()? as f32;
                    if !v.is_finite() {
                        return Err(PackError::InvalidMetadata(
                            "aux_holdout_err_deg must be finite".into(),
                        ));
                    }
                    meta.aux_holdout_err_deg = v;
                }
                "aux_channels" => meta.aux_channels = p.parse_string_array()?,
                "universal_tip_count" => meta.universal_tip_count = p.parse_u64()? as usize,
                "universal_channel_count" => meta.universal_channel_count = p.parse_u64()? as usize,
                "universal_holdout_err_deg" => {
                    let v = p.parse_f64()? as f32;
                    if !v.is_finite() {
                        return Err(PackError::InvalidMetadata(
                            "universal_holdout_err_deg must be finite".into(),
                        ));
                    }
                    meta.universal_holdout_err_deg = v;
                }
                "universal_tips" => meta.universal_tips = p.parse_string_array()?,
                "buses" => {
                    p.expect_byte(b'[')?;
                    p.skip_ws();
                    if p.peek() == Some(b']') {
                        p.pos += 1;
                    } else {
                        loop {
                            meta.buses.push(PackBusInfo::from_parser(&mut p)?);
                            p.skip_ws();
                            match p.peek() {
                                Some(b',') => p.pos += 1,
                                Some(b']') => {
                                    p.pos += 1;
                                    break;
                                }
                                _ => {
                                    return Err(PackError::InvalidMetadata(
                                        "expected ',' or ']' in buses array".into(),
                                    ));
                                }
                            }
                        }
                    }
                }
                _ => p.skip_value()?,
            }
            p.skip_ws();
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => {
                    return Err(PackError::InvalidMetadata(
                        "expected ',' or '}' in JSON object".into(),
                    ));
                }
            }
        }
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(PackError::InvalidMetadata("trailing data after JSON object".into()));
        }
        Ok(meta)
    }
}

/// Errors produced when reading, verifying, or writing a `.fipack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u8),
    LengthOverflow,
    ChecksumMismatch { expected: u64, actual: u64 },
    InvalidMetadata(String),
    InvalidInstinct,
    InvalidSection(u8),
    DuplicateSection(u8),
    DuplicateBus { namespace: String, schema_hash: u64 },
    EmptyPack,
    Io(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => write!(f, "pack file is too short to be a valid .fipack"),
            Self::BadMagic => write!(f, "invalid magic header (expected FPACK01 or FPACK02)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .fipack version {v}"),
            Self::LengthOverflow => write!(f, "pack header or payload length is out of bounds"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "checksum mismatch: expected {expected:016x}, got {actual:016x}")
            }
            Self::InvalidMetadata(msg) => write!(f, "invalid metadata JSON: {msg}"),
            Self::InvalidInstinct => write!(f, "embedded instinct payload is invalid"),
            Self::InvalidSection(k) => write!(f, "unknown .fipack section kind {k}"),
            Self::DuplicateSection(k) => write!(f, "duplicate .fipack section kind {k}"),
            Self::DuplicateBus {
                namespace,
                schema_hash,
            } => write!(f, "duplicate .fipack bus {namespace} ({schema_hash:016x})"),
            Self::EmptyPack => write!(f, ".fipack contains no instinct sections"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for PackError {}

/// A shareable trained multi-bus instinct pack wrapped with metadata and checksum.
///
/// Each rig class lives on its own strictly isolated section with zero shared weights:
/// - `core`: `/rig/biped/core` ([`Instinct`], `FPINST01`),
/// - `buses`: one or more isolated [`RigInstinct`] (`FPINST02`) buses tagged
///   with `RigClass`, OSC `namespace`, and `schema_hash`.
#[derive(Clone, Debug, PartialEq)]
pub struct InstinctPack {
    metadata: PackMetadata,
    core: Option<Instinct>,
    buses: Vec<RigInstinct>,
    face: Option<FaceInstinct>,
}

impl InstinctPack {
    /// Creates a core-only humanoid pack (`/rig/biped/core`).
    #[must_use]
    pub fn new(metadata: PackMetadata, instinct: Instinct) -> Self {
        Self {
            metadata,
            core: Some(instinct),
            buses: Vec::new(),
            face: None,
        }
    }

    /// Creates a multi-bus pack with optional core humanoid network plus
    /// isolated `FPINST02` buses.
    #[must_use]
    pub fn new_multi_bus(
        metadata: PackMetadata,
        core: Option<Instinct>,
        buses: Vec<RigInstinct>,
    ) -> Self {
        Self {
            metadata,
            core,
            buses,
            face: None,
        }
    }

    /// Creates a humanoid pack with optional auxiliary/anatomy bus.
    #[must_use]
    pub fn new_humanoid_aux(
        metadata: PackMetadata,
        core: Instinct,
        aux: Option<RigInstinct>,
    ) -> Self {
        Self {
            metadata,
            core: Some(core),
            buses: aux.into_iter().collect(),
            face: None,
        }
    }

    /// Creates a universal non-humanoid pack containing a single isolated bus.
    #[must_use]
    pub fn new_universal(metadata: PackMetadata, universal: RigInstinct) -> Self {
        Self {
            metadata,
            core: None,
            buses: vec![universal],
            face: None,
        }
    }

    /// Attaches an isolated facial-muscle controller (`FPFACE01`, `/rig/biped/face`).
    #[must_use]
    pub fn with_face(mut self, face: FaceInstinct) -> Self {
        self.face = Some(face);
        self
    }

    /// Borrow embedded isolated facial-muscle controller (`/rig/biped/face`), if present.
    #[must_use]
    pub fn face(&self) -> Option<&FaceInstinct> {
        self.face.as_ref()
    }

    /// Borrow pack metadata.
    #[must_use]
    pub fn metadata(&self) -> &PackMetadata {
        &self.metadata
    }

    /// Borrow embedded core humanoid [`Instinct`] (`/rig/biped/core`), if present.
    #[must_use]
    pub fn core(&self) -> Option<&Instinct> {
        self.core.as_ref()
    }

    /// Borrow all isolated `FPINST02` buses stored in this pack.
    #[must_use]
    pub fn buses(&self) -> &[RigInstinct] {
        &self.buses
    }

    /// Look up one isolated bus by OSC namespace (e.g. `"/rig/biped/anatomy"`).
    #[must_use]
    pub fn bus(&self, namespace: &str) -> Option<&RigInstinct> {
        self.buses.iter().find(|b| b.namespace() == namespace)
    }

    /// All isolated buses matching `class`.
    #[must_use]
    pub fn buses_for_class(&self, class: &RigClass) -> Vec<&RigInstinct> {
        self.buses
            .iter()
            .filter(|b| b.rig_class() == class)
            .collect()
    }

    /// Builds an [`InstinctBus`] router containing all `FPINST02` buses in this pack.
    #[must_use]
    pub fn router(&self) -> InstinctBus {
        InstinctBus::new(self.buses.clone())
    }

    /// Convenience accessor returning the first biped anatomy/aux bus, if present.
    #[must_use]
    pub fn aux(&self) -> Option<&RigInstinct> {
        self.buses.iter().find(|b| {
            matches!(
                b.rig_class(),
                RigClass::BipedAnatomy | RigClass::BipedAux
            )
        })
    }

    /// Convenience accessor returning the first non-biped universal bus, if present.
    #[must_use]
    pub fn universal(&self) -> Option<&RigInstinct> {
        self.buses.iter().find(|b| {
            !matches!(
                b.rig_class(),
                RigClass::BipedCore
                    | RigClass::BipedAnatomy
                    | RigClass::BipedAux
                    | RigClass::BipedFace
            )
        })
    }

    /// Convenience alias for [`Self::core`].
    #[must_use]
    pub fn instinct(&self) -> Option<&Instinct> {
        self.core.as_ref()
    }

    /// Unwraps and returns the embedded core humanoid [`Instinct`], if present.
    #[must_use]
    pub fn into_instinct(self) -> Option<Instinct> {
        self.core
    }

    /// Unwraps legacy components (`metadata`, `core`, `buses`).
    ///
    /// Use [`Self::into_all_parts`] to also extract the optional `SECTION_FACE`
    /// ([`FaceInstinct`]) controller without dropping it.
    #[must_use]
    pub fn into_parts(self) -> (PackMetadata, Option<Instinct>, Vec<RigInstinct>) {
        (self.metadata, self.core, self.buses)
    }

    /// Unwraps all pack components including the optional `SECTION_FACE`
    /// ([`FaceInstinct`]) controller.
    #[must_use]
    pub fn into_all_parts(
        self,
    ) -> (
        PackMetadata,
        Option<Instinct>,
        Vec<RigInstinct>,
        Option<FaceInstinct>,
    ) {
        (self.metadata, self.core, self.buses, self.face)
    }

    /// Consumes the pack and returns its embedded [`FaceInstinct`], if present.
    #[must_use]
    pub fn into_face(self) -> Option<FaceInstinct> {
        self.face
    }

    /// Encodes this pack to the `FPACK02` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let meta_json = self.metadata.to_json();
        let meta_bytes = meta_json.as_bytes();
        let mut sections: Vec<(u8, Vec<u8>)> = Vec::new();
        if let Some(core) = &self.core {
            sections.push((SECTION_CORE, core.to_bytes()));
        }
        for bus in &self.buses {
            sections.push((SECTION_BUS, bus.to_bytes()));
        }
        if let Some(face) = &self.face {
            sections.push((SECTION_FACE, face.to_bytes()));
        }
        let sec_bytes: usize = sections.iter().map(|(_, p)| 1 + 4 + p.len()).sum();
        let mut out =
            Vec::with_capacity(PACK_MAGIC.len() + 1 + 4 + meta_bytes.len() + 4 + sec_bytes + 8);
        out.extend_from_slice(PACK_MAGIC);
        out.push(PACK_VERSION);
        out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(meta_bytes);
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        for (kind, payload) in sections {
            out.push(kind);
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&payload);
        }
        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Encodes a core-only pack in legacy `FPACK01` format (for compat testing).
    #[must_use]
    pub fn to_v1_bytes(&self) -> Option<Vec<u8>> {
        let core = self.core.as_ref()?;
        let meta_json = self.metadata.to_json();
        let meta_bytes = meta_json.as_bytes();
        let payload = core.to_bytes();
        let mut out = Vec::with_capacity(
            PACK_MAGIC_V1.len() + 1 + 4 + meta_bytes.len() + 4 + payload.len() + 8,
        );
        out.extend_from_slice(PACK_MAGIC_V1);
        out.push(PACK_VERSION_V1);
        out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(meta_bytes);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Some(out)
    }

    /// Decodes and verifies either an `FPACK01` or `FPACK02` byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PackError> {
        let (version, meta_bytes, sections, _checksum) = split_and_verify(bytes)?;
        let meta_str = std::str::from_utf8(meta_bytes)
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))?;
        let metadata = PackMetadata::from_json(meta_str)?;
        if version == PACK_VERSION_V1 {
            let (_, payload) = sections.first().ok_or(PackError::EmptyPack)?;
            let core = Instinct::from_bytes(payload).ok_or(PackError::InvalidInstinct)?;
            return Ok(Self {
                metadata,
                core: Some(core),
                buses: Vec::new(),
                face: None,
            });
        }
        let mut core = None;
        let mut buses = Vec::new();
        let mut face = None;
        let mut seen_buses: HashSet<(String, u64)> = HashSet::new();
        for (kind, payload) in sections {
            match kind {
                SECTION_CORE => {
                    if core.is_some() {
                        return Err(PackError::DuplicateSection(kind));
                    }
                    core = Some(Instinct::from_bytes(payload).ok_or(PackError::InvalidInstinct)?);
                }
                SECTION_AUX | SECTION_UNIVERSAL | SECTION_BUS => {
                    let bus =
                        RigInstinct::from_bytes(payload).ok_or(PackError::InvalidInstinct)?;
                    let key = (bus.namespace().to_string(), bus.schema_hash());
                    if !seen_buses.insert(key.clone()) {
                        return Err(PackError::DuplicateBus {
                            namespace: key.0,
                            schema_hash: key.1,
                        });
                    }
                    buses.push(bus);
                }
                SECTION_FACE => {
                    if face.is_some() {
                        return Err(PackError::DuplicateSection(kind));
                    }
                    face = Some(FaceInstinct::from_bytes(payload).ok_or(PackError::InvalidInstinct)?);
                }
                other => return Err(PackError::InvalidSection(other)),
            }
        }
        if core.is_none() && buses.is_empty() && face.is_none() {
            return Err(PackError::EmptyPack);
        }
        Ok(Self {
            metadata,
            core,
            buses,
            face,
        })
    }

    /// Verifies container framing, version, checksum, metadata, and section
    /// magic headers without decoding full weight matrices.
    ///
    /// Returns `(metadata, checksum_fnv1a64)`.
    pub fn inspect_bytes(bytes: &[u8]) -> Result<(PackMetadata, u64), PackError> {
        let (_version, meta_bytes, sections, checksum) = split_and_verify(bytes)?;
        let meta_str = std::str::from_utf8(meta_bytes)
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))?;
        let metadata = PackMetadata::from_json(meta_str)?;
        if sections.is_empty() {
            return Err(PackError::EmptyPack);
        }
        let mut seen_core = false;
        let mut seen_face = false;
        let mut seen_buses: HashSet<(String, u64)> = HashSet::new();
        for (kind, payload) in sections {
            match kind {
                SECTION_CORE => {
                    if seen_core {
                        return Err(PackError::DuplicateSection(kind));
                    }
                    seen_core = true;
                    if !payload.starts_with(b"FPINST01") {
                        return Err(PackError::InvalidInstinct);
                    }
                }
                SECTION_AUX | SECTION_UNIVERSAL | SECTION_BUS => {
                    let key = RigInstinct::inspect_schema_header(payload)
                        .ok_or(PackError::InvalidInstinct)?;
                    if !seen_buses.insert(key.clone()) {
                        return Err(PackError::DuplicateBus {
                            namespace: key.0,
                            schema_hash: key.1,
                        });
                    }
                }
                SECTION_FACE => {
                    if seen_face {
                        return Err(PackError::DuplicateSection(kind));
                    }
                    seen_face = true;
                    if !payload.starts_with(FACE_INSTINCT_MAGIC) {
                        return Err(PackError::InvalidInstinct);
                    }
                }
                other => return Err(PackError::InvalidSection(other)),
            }
        }
        Ok((metadata, checksum))
    }

    /// Saves this pack to disk at `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PackError> {
        std::fs::write(path, self.to_bytes()).map_err(|e| PackError::Io(e.to_string()))
    }

    /// Loads and verifies a pack from disk at `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, PackError> {
        let bytes = std::fs::read(path).map_err(|e| PackError::Io(e.to_string()))?;
        Self::from_bytes(&bytes)
    }
}

type SplitSections<'a> = (u8, &'a [u8], Vec<(u8, &'a [u8])>, u64);

fn split_and_verify(bytes: &[u8]) -> Result<SplitSections<'_>, PackError> {
    if bytes.len() < MIN_PACK_BYTES {
        return Err(PackError::TooShort);
    }
    let magic = &bytes[..7];
    let version = bytes[7];
    let is_v1 = if magic == PACK_MAGIC_V1 {
        if version != PACK_VERSION_V1 {
            return Err(PackError::UnsupportedVersion(version));
        }
        true
    } else if magic == PACK_MAGIC {
        if version != PACK_VERSION {
            return Err(PackError::UnsupportedVersion(version));
        }
        false
    } else {
        return Err(PackError::BadMagic);
    };

    let body_end = bytes.len() - 8;
    let body = &bytes[..body_end];
    let expected =
        u64::from_le_bytes(bytes[body_end..].try_into().map_err(|_| PackError::TooShort)?);
    let actual = fnv1a_64(body);
    if expected != actual {
        return Err(PackError::ChecksumMismatch { expected, actual });
    }

    let mut cursor = 8usize;
    let read_u32 = |c: &mut usize| -> Result<usize, PackError> {
        let end = c.checked_add(4).ok_or(PackError::LengthOverflow)?;
        let slice = body.get(*c..end).ok_or(PackError::LengthOverflow)?;
        *c = end;
        Ok(u32::from_le_bytes(slice.try_into().map_err(|_| PackError::LengthOverflow)?) as usize)
    };

    let meta_len = read_u32(&mut cursor)?;
    if meta_len > MAX_META_BYTES {
        return Err(PackError::LengthOverflow);
    }
    let meta_end = cursor.checked_add(meta_len).ok_or(PackError::LengthOverflow)?;
    let meta_bytes = body.get(cursor..meta_end).ok_or(PackError::LengthOverflow)?;
    cursor = meta_end;

    if is_v1 {
        let payload_len = read_u32(&mut cursor)?;
        if payload_len > MAX_PAYLOAD_BYTES {
            return Err(PackError::LengthOverflow);
        }
        let payload_end = cursor.checked_add(payload_len).ok_or(PackError::LengthOverflow)?;
        if payload_end != body.len() {
            return Err(PackError::LengthOverflow);
        }
        let payload_bytes = &body[cursor..payload_end];
        return Ok((version, meta_bytes, vec![(SECTION_CORE, payload_bytes)], actual));
    }

    let section_count = read_u32(&mut cursor)?;
    if section_count == 0 {
        return Err(PackError::EmptyPack);
    }
    if section_count > MAX_SECTIONS {
        return Err(PackError::LengthOverflow);
    }
    let mut sections = Vec::with_capacity(section_count);
    for _ in 0..section_count {
        let kind = *body.get(cursor).ok_or(PackError::LengthOverflow)?;
        cursor += 1;
        let len = read_u32(&mut cursor)?;
        if len > MAX_PAYLOAD_BYTES {
            return Err(PackError::LengthOverflow);
        }
        let end = cursor.checked_add(len).ok_or(PackError::LengthOverflow)?;
        let slice = body.get(cursor..end).ok_or(PackError::LengthOverflow)?;
        cursor = end;
        sections.push((kind, slice));
    }
    if cursor != body.len() {
        return Err(PackError::LengthOverflow);
    }
    Ok((version, meta_bytes, sections, actual))
}

fn push_kv_str(out: &mut String, key: &str, value: &str, first: bool) {
    if !first {
        out.push(',');
    }
    push_json_str(out, key);
    out.push(':');
    push_json_str(out, value);
}

fn push_kv_str_array(out: &mut String, key: &str, values: &[String]) {
    out.push(',');
    push_json_str(out, key);
    out.push_str(":[");
    for (i, s) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, s);
    }
    out.push(']');
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), PackError> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(PackError::InvalidMetadata(format!(
                "expected '{}' at byte {}",
                b as char, self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, PackError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| PackError::InvalidMetadata("unterminated escape".into()))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(PackError::InvalidMetadata(
                                        "missing low surrogate in \\u escape".into(),
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(PackError::InvalidMetadata(
                                        "invalid low surrogate in \\u escape".into(),
                                    ));
                                }
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(cp).ok_or_else(|| {
                                    PackError::InvalidMetadata("invalid unicode scalar".into())
                                })?
                            } else {
                                char::from_u32(u32::from(code)).ok_or_else(|| {
                                    PackError::InvalidMetadata("invalid unicode scalar".into())
                                })?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(PackError::InvalidMetadata(format!(
                                "invalid escape \\{}",
                                other as char
                            )));
                        }
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    let start = self.pos - 1;
                    while let Some(c) = self.peek() {
                        if c < 0x80 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| PackError::InvalidMetadata(e.to_string()))?;
                    out.push_str(slice);
                }
            }
        }
        Err(PackError::InvalidMetadata("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16, PackError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| PackError::InvalidMetadata("truncated \\u escape".into()))?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| PackError::InvalidMetadata("non-ASCII \\u escape".into()))?;
        self.pos += 4;
        u16::from_str_radix(s, 16)
            .map_err(|_| PackError::InvalidMetadata("invalid hex in \\u escape".into()))
    }

    fn parse_bool(&mut self) -> Result<bool, PackError> {
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(PackError::InvalidMetadata("expected boolean".into()))
        }
    }

    fn parse_number_token(&mut self) -> Result<&'a str, PackError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if start == self.pos {
            return Err(PackError::InvalidMetadata("expected number".into()));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))
    }

    fn parse_u64(&mut self) -> Result<u64, PackError> {
        self.parse_number_token()?
            .parse::<u64>()
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))
    }

    fn parse_f64(&mut self) -> Result<f64, PackError> {
        self.parse_number_token()?
            .parse::<f64>()
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, PackError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            out.push(self.parse_string()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(PackError::InvalidMetadata(
                        "expected ',' or ']' in string array".into(),
                    ));
                }
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), PackError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b't' | b'f') => {
                let _ = self.parse_bool()?;
                Ok(())
            }
            Some(b'n') => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(PackError::InvalidMetadata("invalid literal".into()))
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(PackError::InvalidMetadata("unterminated array".into())),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(PackError::InvalidMetadata("unterminated object".into())),
                    }
                }
            }
            Some(_) => {
                let _ = self.parse_number_token()?;
                Ok(())
            }
            None => Err(PackError::InvalidMetadata("unexpected end of JSON".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comfort::Body;
    use crate::instinct::{IN, OUT};
    use crate::rig_instinct::{RigChannel, RigSchema};
    use crate::skeleton::Globals;
    use bevy_math::{Quat, Vec3};

    fn sample_instinct() -> Instinct {
        let sizes = vec![IN, 16, OUT];
        let mut s = 42u32;
        let mut rng = |n: usize| {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (s >> 16) as f32 / 65536.0 - 0.5
                })
                .collect::<Vec<_>>()
        };
        let layers = sizes
            .windows(2)
            .map(|w| (rng(w[0] * w[1]), rng(w[1])))
            .collect();
        Instinct {
            mean: [0.05; IN],
            scale: [1.2; IN],
            sizes,
            layers,
            sources: "open test-set".into(),
        }
    }

    fn sample_rig_bus(
        class: RigClass,
        root: &str,
        tips: &[&str],
        ch_name: &str,
    ) -> RigInstinct {
        let ch = RigChannel::new(
            &class,
            ch_name.into(),
            root.into(),
            true,
            [0.0, 0.1, -0.2],
            [0.0, 0.0, 0.0, 1.0],
        );
        let schema = RigSchema::new(
            class,
            root.into(),
            0.9,
            tips.iter().map(|s| (*s).into()).collect(),
            vec![ch],
        );
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let sizes = vec![in_dim, 8, out_dim];
        let layers = sizes
            .windows(2)
            .map(|w| (vec![0.05; w[0] * w[1]], vec![0.0; w[1]]))
            .collect();
        RigInstinct {
            schema,
            mean: vec![0.0; in_dim],
            scale: vec![1.0; in_dim],
            sizes,
            layers,
            sources: "open rig-test".into(),
        }
    }

    fn sample_meta() -> PackMetadata {
        PackMetadata {
            name: "Locomotion \"Alpha\"\nPack".into(),
            author: "Andreas & Team".into(),
            version: "1.2.3".into(),
            description: "Test pack with unicode: café & C:\\path".into(),
            created_utc: "2026-12-23T21:00:00Z".into(),
            license: PackLicense::Open.as_str().into(),
            shareable: true,
            clip_count: 120,
            frame_count: 14_400,
            holdout_err_deg: 7.25,
            hidden_width: 128,
            sources: vec!["Open locomotion".into(), "Open gestures\\waves".into()],
            ..PackMetadata::default()
        }
    }

    #[test]
    fn round_trip_multi_bus_fpack02() {
        let anat = sample_rig_bus(
            RigClass::BipedAnatomy,
            "pelvis",
            &["LeftHand", "RightHand"],
            "Vulva.001",
        );
        let quad = sample_rig_bus(
            RigClass::Quadruped,
            "HorsePelvis",
            &["FL_Hoof", "FR_Hoof"],
            "FL_Upper",
        );
        let arach = sample_rig_bus(
            RigClass::Arachnid,
            "Thorax",
            &["Leg1_Tip", "Leg2_Tip"],
            "Leg1_Hip",
        );
        let mut meta = sample_meta();
        meta.rig_mode = "multi-bus".into();
        meta.buses = vec![&anat, &quad, &arach]
            .into_iter()
            .map(|b| PackBusInfo {
                rig_class: b.rig_class().as_label(),
                namespace: b.namespace().to_string(),
                schema_hash: b.schema_hash(),
                root: b.schema.root.clone(),
                tip_count: b.schema.tips.len(),
                channel_count: b.schema.channels.len(),
                holdout_err_deg: 2.5,
                tips: b.schema.tips.clone(),
                channels: b.schema.channels.iter().map(|c| c.name.clone()).collect(),
            })
            .collect();

        let pack = InstinctPack::new_multi_bus(
            meta.clone(),
            Some(sample_instinct()),
            vec![anat.clone(), quad.clone(), arach.clone()],
        );
        let bytes = pack.to_bytes();
        assert_eq!(&bytes[..7], PACK_MAGIC);
        assert_eq!(bytes[7], PACK_VERSION);

        let decoded = InstinctPack::from_bytes(&bytes).expect("round-trip decode");
        assert_eq!(decoded, pack);
        assert_eq!(decoded.buses().len(), 3);
        assert_eq!(decoded.bus("/rig/biped/anatomy"), Some(&anat));
        assert_eq!(decoded.bus("/rig/quadruped"), Some(&quad));
        assert_eq!(decoded.bus("/rig/arachnid"), Some(&arach));

        let (inspected, checksum) = InstinctPack::inspect_bytes(&bytes).expect("inspect pack");
        assert_eq!(inspected, meta);
        assert_ne!(checksum, 0);
    }

    #[test]
    fn reads_legacy_fpack01_seamlessly() {
        let core_pack = InstinctPack::new(sample_meta(), sample_instinct());
        let v1_bytes = core_pack.to_v1_bytes().expect("encode v1");
        assert_eq!(&v1_bytes[..7], PACK_MAGIC_V1);
        assert_eq!(v1_bytes[7], PACK_VERSION_V1);

        let decoded = InstinctPack::from_bytes(&v1_bytes).expect("decode v1");
        assert_eq!(decoded.core(), core_pack.core());
        assert!(decoded.aux().is_none());
        assert!(decoded.universal().is_none());
        assert!(decoded.buses().is_empty());
        assert_eq!(decoded.metadata().rig_mode, "humanoid");

        let (inspected, checksum) = InstinctPack::inspect_bytes(&v1_bytes).expect("inspect v1");
        assert_eq!(inspected.name, core_pack.metadata().name);
        assert_ne!(checksum, 0);
    }

    #[test]
    fn rejects_checksum_tampering_and_bad_magic() {
        let pack = InstinctPack::new(sample_meta(), sample_instinct());
        let bytes = pack.to_bytes();

        let mut tampered_meta = bytes.clone();
        tampered_meta[16] ^= 0x01;
        assert!(matches!(
            InstinctPack::from_bytes(&tampered_meta),
            Err(PackError::ChecksumMismatch { .. })
        ));

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(InstinctPack::from_bytes(&bad_magic), Err(PackError::BadMagic)));

        let mut bad_ver = bytes.clone();
        bad_ver[7] = 99;
        assert!(matches!(
            InstinctPack::from_bytes(&bad_ver),
            Err(PackError::UnsupportedVersion(99))
        ));

        assert!(matches!(
            InstinctPack::from_bytes(&bytes[..10]),
            Err(PackError::TooShort)
        ));
    }

    #[test]
    fn loaded_pack_executes_instinct_fill() {
        let pack = InstinctPack::new(sample_meta(), sample_instinct());
        let bytes = pack.to_bytes();
        let loaded = InstinctPack::from_bytes(&bytes).expect("decode pack");
        let sk = crate::own::skeleton();
        let body = Body::human(&sk);
        let tips = [
            Vec3::new(0.3, 1.15, 0.25),
            Vec3::new(-0.3, 1.15, 0.25),
            Vec3::new(0.12, 0.08, 0.1),
            Vec3::new(-0.12, 0.08, -0.1),
            Vec3::new(0.0, 1.62, 0.02),
        ];
        let mut g = Globals::default();
        loaded
            .instinct()
            .expect("core instinct")
            .fill(&sk, &body, (Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY), tips, &mut g);
        assert_eq!(g.pos.len(), sk.len());
        assert!(g.pos.iter().all(|p| p.is_finite()));
        assert!(g.rot.iter().all(|q| q.is_finite()));
    }

    #[test]
    fn round_trip_fpack02_with_core_buses_and_face() {
        let anat = sample_rig_bus(
            RigClass::BipedAnatomy,
            "pelvis",
            &["LeftHand", "RightHand"],
            "Vulva.001",
        );
        let face = FaceInstinct::train_default_starter();
        let pack = InstinctPack::new_multi_bus(
            sample_meta(),
            Some(sample_instinct()),
            vec![anat.clone()],
        )
        .with_face(face.clone());

        let bytes = pack.to_bytes();
        let decoded = InstinctPack::from_bytes(&bytes).expect("decode FPACK02 with face");
        assert_eq!(decoded, pack);
        assert_eq!(decoded.core(), pack.core());
        assert_eq!(decoded.bus("/rig/biped/anatomy"), Some(&anat));
        assert_eq!(decoded.face(), Some(&face));

        let (inspected, checksum) = InstinctPack::inspect_bytes(&bytes).expect("inspect with face");
        assert_eq!(inspected.name, pack.metadata().name);
        assert_ne!(checksum, 0);
    }

    #[test]
    fn inspect_bytes_enforces_same_duplicate_bus_check_as_from_bytes() {
        let anat = sample_rig_bus(
            RigClass::BipedAnatomy,
            "pelvis",
            &["LeftHand", "RightHand"],
            "Vulva.001",
        );
        let expected_ns = anat.namespace().to_string();
        let expected_hash = anat.schema_hash();
        let pack = InstinctPack::new_multi_bus(sample_meta(), None, vec![anat.clone(), anat]);
        let bytes = pack.to_bytes();

        let err_from = InstinctPack::from_bytes(&bytes).unwrap_err();
        let err_inspect = InstinctPack::inspect_bytes(&bytes).unwrap_err();
        assert_eq!(
            err_from,
            PackError::DuplicateBus {
                namespace: expected_ns.clone(),
                schema_hash: expected_hash,
            }
        );
        assert_eq!(err_inspect, err_from);
    }
}
