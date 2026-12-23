// SPDX-License-Identifier: GPL-3.0-only

//! Optional, strictly isolated `FPINST02` / `FPACK02` motion bus consumer
//! binding exclusively to [`RigClass::BipedAnatomy`] (`/rig/biped/anatomy`).
//!
//! ## Isolation guarantees
//!
//! * Never binds to or mutates [`RigClass::BipedCore`] (`/rig/biped/core`),
//!   [`RigClass::BipedAux`] (`/rig/biped/aux`), [`RigClass::Quadruped`],
//!   [`RigClass::Arachnid`], [`RigClass::Avian`], or custom rig buses.
//! * Missing `/rig/biped/anatomy` buses and disabled consumers return
//!   `Ok(None)` cleanly — zero geometry, zero fallback bleed, zero cross-talk.
//! * Direct binding or evaluation of any mismatched [`RigInstinct`] returns
//!   `Err(RigError::ClassMismatch { expected: RigClass::BipedAnatomy, got })`
//!   with zero bone mutation.
//! * Evaluation routes strictly through [`RigInstinct::predict_checked`] /
//!   [`RigInstinct::apply_checked`] for [`RigClass::BipedAnatomy`].

use foreplay_motion::skeleton::Skeleton;
use foreplay_motion::{InstinctBus, InstinctPack, Quat, RigClass, RigError, RigInstinct, Vec3};

/// Canonical OSC-style namespace for the isolated biped anatomy bus.
pub const ANATOMY_BUS_NAMESPACE: &str = "/rig/biped/anatomy";

/// Predicted parent-relative transforms `(local_rot, optional_local_pos)` for
/// one evaluation step of the `/rig/biped/anatomy` bus.
pub type AnatomyBusPrediction = Vec<(Quat, Option<Vec3>)>;

/// Validates that `instinct` strictly belongs to [`RigClass::BipedAnatomy`]
/// under [`ANATOMY_BUS_NAMESPACE`].
///
/// Returns `Err(RigError::ClassMismatch { expected: RigClass::BipedAnatomy, got })`
/// if the rig class does not match, or `Err(RigError::NamespaceMismatch)` if
/// the namespace diverges from `/rig/biped/anatomy`.
pub fn check_anatomy_bus(instinct: &RigInstinct) -> Result<(), RigError> {
    if instinct.rig_class() != &RigClass::BipedAnatomy {
        return Err(RigError::ClassMismatch {
            expected: RigClass::BipedAnatomy,
            got: instinct.rig_class().clone(),
        });
    }
    if instinct.namespace() != ANATOMY_BUS_NAMESPACE {
        return Err(RigError::NamespaceMismatch {
            expected: ANATOMY_BUS_NAMESPACE.to_string(),
            got: instinct.namespace().to_string(),
        });
    }
    Ok(())
}

/// Optional runtime consumer for the isolated `/rig/biped/anatomy`
/// (`FPINST02`) motion bus.
#[derive(Clone, Debug)]
pub struct PelvicAnatomyBusConsumer {
    /// When `false`, evaluation returns `Ok(None)` without querying the bus or
    /// affecting `/rig/biped/core`.
    pub enabled: bool,
    bus: Option<RigInstinct>,
    expected_schema_hash: Option<u64>,
}

impl Default for PelvicAnatomyBusConsumer {
    fn default() -> Self {
        Self::empty()
    }
}

impl PelvicAnatomyBusConsumer {
    /// Creates an enabled consumer with no attached `/rig/biped/anatomy` bus.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            enabled: true,
            bus: None,
            expected_schema_hash: None,
        }
    }

    /// Creates a consumer from an explicit `Option<RigInstinct>`, validating
    /// that any supplied bus belongs strictly to [`RigClass::BipedAnatomy`].
    pub fn new(bus: Option<RigInstinct>) -> Result<Self, RigError> {
        if let Some(ref b) = bus {
            check_anatomy_bus(b)?;
        }
        let expected_schema_hash = bus.as_ref().map(RigInstinct::schema_hash);
        Ok(Self {
            enabled: true,
            bus,
            expected_schema_hash,
        })
    }

    /// Creates a consumer bound strictly to `/rig/biped/anatomy` inside an
    /// [`InstinctBus`] router.
    ///
    /// Returns an empty consumer (whose evaluations return `Ok(None)`) when no
    /// `/rig/biped/anatomy` bus is present or when that bus is muted on the
    /// router.
    pub fn from_router(router: &InstinctBus) -> Result<Self, RigError> {
        let Some(bus) = router.get(ANATOMY_BUS_NAMESPACE) else {
            return Ok(Self::empty());
        };
        if router.is_muted(ANATOMY_BUS_NAMESPACE) {
            return Ok(Self::empty());
        }
        check_anatomy_bus(bus)?;
        Ok(Self {
            enabled: true,
            bus: Some(bus.clone()),
            expected_schema_hash: Some(bus.schema_hash()),
        })
    }

    /// Creates a consumer bound strictly to `/rig/biped/anatomy` inside an
    /// [`InstinctPack`] (`FPACK02` / `FPACK01`).
    ///
    /// Returns an empty consumer (whose evaluations return `Ok(None)`) when the
    /// pack contains no `/rig/biped/anatomy` bus.
    pub fn from_pack(pack: &InstinctPack) -> Result<Self, RigError> {
        let Some(bus) = pack.bus(ANATOMY_BUS_NAMESPACE) else {
            return Ok(Self::empty());
        };
        check_anatomy_bus(bus)?;
        Ok(Self {
            enabled: true,
            bus: Some(bus.clone()),
            expected_schema_hash: Some(bus.schema_hash()),
        })
    }

    /// Returns a copy configured to require a specific schema hash when
    /// evaluating.
    #[must_use]
    pub const fn with_expected_schema_hash(mut self, hash: Option<u64>) -> Self {
        self.expected_schema_hash = hash;
        self
    }

    /// Enables or disables this consumer. Disabling instantly silences the
    /// anatomy bus without affecting `/rig/biped/core`.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns `true` when the consumer is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns `true` when an isolated `/rig/biped/anatomy` bus is attached.
    #[must_use]
    pub const fn has_bus(&self) -> bool {
        self.bus.is_some()
    }

    /// Borrows the bound `/rig/biped/anatomy` bus, if present.
    #[must_use]
    pub const fn bus(&self) -> Option<&RigInstinct> {
        self.bus.as_ref()
    }

    /// Returns the schema hash of the bound `/rig/biped/anatomy` bus, if
    /// present.
    #[must_use]
    pub fn schema_hash(&self) -> Option<u64> {
        self.bus.as_ref().map(RigInstinct::schema_hash)
    }

    /// Binds a [`RigInstinct`] after enforcing [`RigClass::BipedAnatomy`] and
    /// [`ANATOMY_BUS_NAMESPACE`] isolation. Leaves the previous binding
    /// unchanged on error.
    pub fn bind(&mut self, bus: RigInstinct) -> Result<(), RigError> {
        check_anatomy_bus(&bus)?;
        self.expected_schema_hash = Some(bus.schema_hash());
        self.bus = Some(bus);
        Ok(())
    }

    /// Detaches any bound anatomy bus.
    pub fn clear(&mut self) {
        self.bus = None;
        self.expected_schema_hash = None;
    }

    /// Evaluates the bound `/rig/biped/anatomy` bus via
    /// [`RigInstinct::predict_checked`].
    ///
    /// Returns `Ok(None)` when disabled or when no anatomy bus is attached.
    pub fn evaluate(
        &self,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<AnatomyBusPrediction>, RigError> {
        if !self.enabled {
            return Ok(None);
        }
        let Some(bus) = &self.bus else {
            return Ok(None);
        };
        check_anatomy_bus(bus)?;
        if let Some(expected) = self.expected_schema_hash {
            bus.check_route(
                &RigClass::BipedAnatomy,
                Some(ANATOMY_BUS_NAMESPACE),
                Some(expected),
            )?;
        }
        bus.predict_checked(&RigClass::BipedAnatomy, root, tips)
            .map(Some)
    }

    /// Directly evaluates a caller-supplied [`RigInstinct`] under strict
    /// [`RigClass::BipedAnatomy`] isolation.
    ///
    /// Rejects any non-`BipedAnatomy` bus with
    /// `Err(RigError::ClassMismatch { expected: RigClass::BipedAnatomy, got })`.
    pub fn evaluate_instinct(
        &self,
        instinct: &RigInstinct,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<AnatomyBusPrediction>, RigError> {
        check_anatomy_bus(instinct)?;
        if !self.enabled {
            return Ok(None);
        }
        instinct
            .predict_checked(&RigClass::BipedAnatomy, root, tips)
            .map(Some)
    }

    /// Directly applies a caller-supplied [`RigInstinct`] to `sk` under strict
    /// [`RigClass::BipedAnatomy`] isolation, returning
    /// `Err(RigError::ClassMismatch { expected: RigClass::BipedAnatomy, got })`
    /// with **zero mutation** if mismatched.
    pub fn apply_instinct(
        &self,
        instinct: &RigInstinct,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        local_pos: Option<&mut [Vec3]>,
    ) -> Result<bool, RigError> {
        check_anatomy_bus(instinct)?;
        if !self.enabled {
            return Ok(false);
        }
        instinct.apply_checked(&RigClass::BipedAnatomy, sk, root, tips, rot, local_pos)?;
        Ok(true)
    }

    /// Evaluates the `/rig/biped/anatomy` bus inside an [`InstinctBus`] router,
    /// returning `Ok(None)` if disabled, absent, or muted.
    pub fn evaluate_from_router(
        &self,
        router: &InstinctBus,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<AnatomyBusPrediction>, RigError> {
        if !self.enabled {
            return Ok(None);
        }
        let Some(bus) = router.get(ANATOMY_BUS_NAMESPACE) else {
            return Ok(None);
        };
        if router.is_muted(ANATOMY_BUS_NAMESPACE) {
            return Ok(None);
        }
        check_anatomy_bus(bus)?;
        if let Some(expected) = self.expected_schema_hash {
            bus.check_route(
                &RigClass::BipedAnatomy,
                Some(ANATOMY_BUS_NAMESPACE),
                Some(expected),
            )?;
        }
        bus.predict_checked(&RigClass::BipedAnatomy, root, tips)
            .map(Some)
    }

    /// Evaluates the `/rig/biped/anatomy` bus inside an [`InstinctPack`],
    /// returning `Ok(None)` if disabled or absent.
    pub fn evaluate_from_pack(
        &self,
        pack: &InstinctPack,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Option<AnatomyBusPrediction>, RigError> {
        if !self.enabled {
            return Ok(None);
        }
        let Some(bus) = pack.bus(ANATOMY_BUS_NAMESPACE) else {
            return Ok(None);
        };
        check_anatomy_bus(bus)?;
        if let Some(expected) = self.expected_schema_hash {
            bus.check_route(
                &RigClass::BipedAnatomy,
                Some(ANATOMY_BUS_NAMESPACE),
                Some(expected),
            )?;
        }
        bus.predict_checked(&RigClass::BipedAnatomy, root, tips)
            .map(Some)
    }

    /// Applies the bound `/rig/biped/anatomy` bus onto `sk`, returning
    /// `Ok(true)` if transforms were applied or `Ok(false)` when disabled or
    /// unbound.
    pub fn apply(
        &self,
        sk: &Skeleton,
        root: (Vec3, Quat),
        tips: &[Vec3],
        rot: &mut [Quat],
        local_pos: Option<&mut [Vec3]>,
    ) -> Result<bool, RigError> {
        if !self.enabled {
            return Ok(false);
        }
        let Some(bus) = &self.bus else {
            return Ok(false);
        };
        check_anatomy_bus(bus)?;
        if let Some(expected) = self.expected_schema_hash {
            bus.check_route(
                &RigClass::BipedAnatomy,
                Some(ANATOMY_BUS_NAMESPACE),
                Some(expected),
            )?;
        }
        bus.apply_checked(&RigClass::BipedAnatomy, sk, root, tips, rot, local_pos)?;
        Ok(true)
    }
}
