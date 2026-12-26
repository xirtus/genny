// SPDX-License-Identifier: GPL-3.0-only

//! Checked retarget bridge between `foreplay-motion`'s 22-joint humanoid core
//! ([`CoreJoint`] / [`CorePose`], aligned 1:1 with `foreplay_motion::instinct::JOINTS`),
//! the 65-channel `FPFACE01` facial muscle controller, the multi-bus
//! [`InstinctBus`] router, and `genny-v5`'s 21-bone [`HumanSkeleton`].
//!
//! Strict OSC/MIDI-style [`RigClass`] isolation is enforced at every boundary:
//! - `/rig/biped/core` routes only [`RigClass::BipedCore`] poses.
//! - `/rig/biped/face` routes only [`RigClass::BipedFace`] updates.
//! - `/rig/biped/anatomy` is **disabled by default** (`enable_anatomy = false`)
//!   and refused unless explicitly enabled.

#![forbid(unsafe_code)]

use bevy_math::{Quat, Vec3};
use foreplay_motion::face_instinct::{FaceContext, FaceInstinct, FaceMuscleState};
use foreplay_motion::rig_instinct::{InstinctBus, RigClass, RigError};
use foreplay_motion::skeleton::Skeleton;
use foreplay_skin::Drive;

use crate::anatomy_action::AnatomyBusChannels;
use crate::anatomy_contracts::PelvisInstinctFeatures;
use crate::cage::{BONE_COUNT, HumanBone, HumanPose};
use crate::living::LivingHuman;
use crate::pelvic_instinct_bridge::decode_anatomy_bus_output;

/// Canonical OSC namespace for the humanoid core rig bus.
pub const CORE_NAMESPACE: &str = "/rig/biped/core";
/// Canonical OSC namespace for the isolated 65-channel facial muscle bus.
pub const FACE_NAMESPACE: &str = "/rig/biped/face";
/// Canonical OSC namespace for the optional pelvic/soft-tissue anatomy bus.
pub const ANATOMY_NAMESPACE: &str = "/rig/biped/anatomy";

/// Number of articulated core body joints matching `foreplay_motion::instinct::JOINTS`.
pub const CORE_JOINT_COUNT: usize = 22;

/// Canonical 22-joint humanoid core enumeration matching
/// `foreplay_motion::instinct::JOINTS` index-for-index.
///
/// Root hips live separately on [`CorePose::hips_rot`] / [`CorePose::hips_offset`],
/// matching `foreplay_motion::instinct`'s convention ("hips and ends stay with the caller").
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreJoint {
    Spine1 = 0,
    Spine2 = 1,
    Chest = 2,
    Neck1 = 3,
    Neck2 = 4,
    Head = 5,
    LeftShoulder = 6,
    LeftArm = 7,
    LeftForeArm = 8,
    LeftHand = 9,
    RightShoulder = 10,
    RightArm = 11,
    RightForeArm = 12,
    RightHand = 13,
    LeftLeg = 14,
    LeftShin = 15,
    LeftFoot = 16,
    LeftToeBase = 17,
    RightLeg = 18,
    RightShin = 19,
    RightFoot = 20,
    RightToeBase = 21,
}

impl CoreJoint {
    /// All 22 core joints in exact `foreplay_motion::instinct::JOINTS` order.
    pub const ALL: [Self; CORE_JOINT_COUNT] = [
        Self::Spine1,
        Self::Spine2,
        Self::Chest,
        Self::Neck1,
        Self::Neck2,
        Self::Head,
        Self::LeftShoulder,
        Self::LeftArm,
        Self::LeftForeArm,
        Self::LeftHand,
        Self::RightShoulder,
        Self::RightArm,
        Self::RightForeArm,
        Self::RightHand,
        Self::LeftLeg,
        Self::LeftShin,
        Self::LeftFoot,
        Self::LeftToeBase,
        Self::RightLeg,
        Self::RightShin,
        Self::RightFoot,
        Self::RightToeBase,
    ];

    /// Canonical joint name in `foreplay_motion::instinct::JOINTS`.
    #[inline]
    #[must_use]
    pub const fn instinct_name(self) -> &'static str {
        foreplay_motion::instinct::JOINTS[self as usize]
    }
}

/// Parent-relative pose for the 22-joint humanoid core plus root hips.
#[derive(Clone, Debug, PartialEq)]
pub struct CorePose {
    pub hips_offset: Vec3,
    pub hips_rot: Quat,
    pub local_rot: [Quat; CORE_JOINT_COUNT],
}

impl Default for CorePose {
    fn default() -> Self {
        Self {
            hips_offset: Vec3::ZERO,
            hips_rot: Quat::IDENTITY,
            local_rot: [Quat::IDENTITY; CORE_JOINT_COUNT],
        }
    }
}

impl CorePose {
    /// Constructs a [`CorePose`] from a `foreplay_motion` [`Skeleton`] and its
    /// local rotation slice (missing joints default to [`Quat::IDENTITY`]).
    #[must_use]
    pub fn from_skeleton(sk: &Skeleton, hips_offset: Vec3, local_rot: &[Quat]) -> Self {
        let mut pose = Self {
            hips_offset: sanitize_vec3(hips_offset),
            hips_rot: local_rot.first().copied().map_or(Quat::IDENTITY, sanitize_quat),
            local_rot: [Quat::IDENTITY; CORE_JOINT_COUNT],
        };
        for joint in CoreJoint::ALL {
            let target = joint.instinct_name();
            if let Some(idx) = sk.names.iter().position(|n| n == target) {
                if let Some(&q) = local_rot.get(idx) {
                    pose.local_rot[joint as usize] = sanitize_quat(q);
                }
            }
        }
        pose
    }
}

/// Transparent canonical mapping between `foreplay_motion`'s 22-joint humanoid
/// core and `genny-v5`'s 21-bone [`HumanBone`] rig.
///
/// Notes:
/// - `hips_rot` / `hips_offset` drive [`HumanBone::Pelvis`] and `root_offset`.
/// - `Spine1` + `Spine2` compose into [`HumanBone::Lumbar`].
/// - `Neck1` + `Neck2` compose into [`HumanBone::Neck`].
/// - `LeftToeBase` / `RightToeBase` have no bone in the 21-bone cage.
/// - `BreastL` / `BreastR` are intentionally excluded so core motion never
///   leaks into secondary anatomy channels.
const MAPPED_BONE_PAIRS: &[(CoreJoint, HumanBone)] = &[
    (CoreJoint::Spine1, HumanBone::Lumbar),
    (CoreJoint::Spine2, HumanBone::Lumbar),
    (CoreJoint::Chest, HumanBone::Thoracic),
    (CoreJoint::Neck1, HumanBone::Neck),
    (CoreJoint::Neck2, HumanBone::Neck),
    (CoreJoint::Head, HumanBone::Head),
    (CoreJoint::LeftShoulder, HumanBone::ClavicleL),
    (CoreJoint::LeftArm, HumanBone::UpperArmL),
    (CoreJoint::LeftForeArm, HumanBone::ForearmL),
    (CoreJoint::LeftHand, HumanBone::HandL),
    (CoreJoint::RightShoulder, HumanBone::ClavicleR),
    (CoreJoint::RightArm, HumanBone::UpperArmR),
    (CoreJoint::RightForeArm, HumanBone::ForearmR),
    (CoreJoint::RightHand, HumanBone::HandR),
    (CoreJoint::LeftLeg, HumanBone::ThighL),
    (CoreJoint::LeftShin, HumanBone::ShinL),
    (CoreJoint::LeftFoot, HumanBone::FootL),
    (CoreJoint::RightLeg, HumanBone::ThighR),
    (CoreJoint::RightShin, HumanBone::ShinR),
    (CoreJoint::RightFoot, HumanBone::FootR),
];

/// Returns the explicit canonical mapping table between [`CoreJoint`] and [`HumanBone`].
#[must_use]
pub const fn mapped_bone_pairs() -> &'static [(CoreJoint, HumanBone)] {
    MAPPED_BONE_PAIRS
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-12 {
        let out = q.normalize();
        if out.is_finite() { out } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

#[inline]
fn is_anatomy_namespace(namespace: &str) -> bool {
    let ns = namespace.trim().to_ascii_lowercase();
    ns == ANATOMY_NAMESPACE || ns.starts_with("/rig/biped/anatomy/")
}

/// Retargets a 22-joint [`CorePose`] onto `genny-v5`'s 21-bone [`HumanPose`].
///
/// All output quaternions are guaranteed finite and unit-length, `root_offset`
/// is sanitized against non-finite values, bilateral L/R handedness is
/// preserved verbatim, and `BreastL`/`BreastR` remain untouched at identity.
#[must_use]
pub fn retarget_core_pose_to_human(core: &CorePose) -> HumanPose {
    let mut out = HumanPose {
        local_rot: [Quat::IDENTITY; BONE_COUNT],
        root_offset: sanitize_vec3(core.hips_offset),
    };
    out.local_rot[HumanBone::Pelvis as usize] = sanitize_quat(core.hips_rot);

    let mut assigned = [false; BONE_COUNT];
    for &(src, dst) in MAPPED_BONE_PAIRS {
        let q = sanitize_quat(core.local_rot[src as usize]);
        let di = dst as usize;
        out.local_rot[di] = if assigned[di] {
            sanitize_quat(out.local_rot[di] * q)
        } else {
            assigned[di] = true;
            q
        };
    }

    out
}

/// Retargets a `foreplay_motion` [`Skeleton`] local-rotation pose directly onto
/// a 21-bone [`HumanPose`].
#[must_use]
pub fn retarget_skeleton_pose_to_human(
    sk: &Skeleton,
    hips_offset: Vec3,
    local_rot: &[Quat],
) -> HumanPose {
    retarget_core_pose_to_human(&CorePose::from_skeleton(sk, hips_offset, local_rot))
}

/// Strict class-isolated router binding [`LivingHuman`], optional
/// [`FaceInstinct`] (`FPFACE01`), and optional multi-bus [`InstinctBus`]
/// (`FPINST02`) onto `genny-v5`.
#[derive(Clone, Debug)]
pub struct GennyInstinctRouter {
    face: Option<FaceInstinct>,
    bus: Option<InstinctBus>,
    living: LivingHuman,
    face_state: FaceMuscleState,
    enable_anatomy: bool,
}

impl GennyInstinctRouter {
    /// Creates a router with anatomy routing **disabled** by default.
    #[must_use]
    pub fn new(living: LivingHuman) -> Self {
        Self {
            face: None,
            bus: None,
            living,
            face_state: FaceMuscleState::neutral(),
            enable_anatomy: false,
        }
    }

    /// Attaches an isolated `/rig/biped/face` [`FaceInstinct`] controller.
    #[must_use]
    pub fn with_face(mut self, face: FaceInstinct) -> Self {
        self.face = Some(face);
        self
    }

    /// Attaches a multi-bus [`InstinctBus`] router.
    #[must_use]
    pub fn with_bus(mut self, bus: InstinctBus) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Enables or disables `/rig/biped/anatomy` bus routing.
    pub fn set_anatomy_enabled(&mut self, enabled: bool) {
        self.enable_anatomy = enabled;
    }

    /// Returns whether `/rig/biped/anatomy` bus routing is currently enabled.
    #[inline]
    #[must_use]
    pub const fn anatomy_enabled(&self) -> bool {
        self.enable_anatomy
    }

    /// Steps physiology and the isolated `/rig/biped/face` muscle state.
    ///
    /// Rejects any `class` other than [`RigClass::BipedFace`] with
    /// [`RigError::ClassMismatch`] and **zero mutation** to both `living` and
    /// `face_state`.
    pub fn step_face_checked(
        &mut self,
        class: &RigClass,
        dt: f32,
        drive: &Drive,
        emotion: [f32; 8],
        gaze: [f32; 2],
        speech: [f32; 2],
    ) -> Result<FaceMuscleState, RigError> {
        if class != &RigClass::BipedFace {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: class.clone(),
            });
        }
        let Some(face) = &self.face else {
            return Err(RigError::BusNotFound(FACE_NAMESPACE.to_string()));
        };
        let face_drive = self.living.step(dt, drive, emotion, gaze, speech);
        let ctx = FaceContext::from_array(face_drive.to_array());
        face.step_checked(class, &ctx, &mut self.face_state, dt)?;
        Ok(self.face_state)
    }

    /// Retargets a humanoid core pose only when `class` is [`RigClass::BipedCore`].
    pub fn route_core_pose(
        &self,
        class: &RigClass,
        core: &CorePose,
    ) -> Result<HumanPose, RigError> {
        if class != &RigClass::BipedCore {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedCore,
                got: class.clone(),
            });
        }
        Ok(retarget_core_pose_to_human(core))
    }

    /// Evaluates a named [`InstinctBus`] channel via [`InstinctBus::route_checked`].
    ///
    /// Refuses `/rig/biped/anatomy` (`RigClass::BipedAnatomy` or matching
    /// namespace) with [`RigError::BusMuted`] while `!self.enable_anatomy`.
    pub fn route_bus_checked(
        &self,
        class: &RigClass,
        namespace: &str,
        expected_hash: Option<u64>,
        input: &[f32],
    ) -> Result<Vec<f32>, RigError> {
        if !self.enable_anatomy
            && (class == &RigClass::BipedAnatomy || is_anatomy_namespace(namespace))
        {
            return Err(RigError::BusMuted(ANATOMY_NAMESPACE.to_string()));
        }
        let Some(bus) = &self.bus else {
            return Err(RigError::BusNotFound(namespace.to_string()));
        };
        let net = bus.route_checked(namespace, class, expected_hash)?;
        if input.iter().all(|v| v.is_finite()) {
            Ok(net.answer(input))
        } else {
            let clean: Vec<f32> = input
                .iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect();
            Ok(net.answer(&clean))
        }
    }

    /// Evaluates `/rig/biped/anatomy` via [`Self::route_bus_checked`] and decodes
    /// the sanitized 14-channel [`AnatomyBusChannels`] payload.
    ///
    /// Enforces [`RigError::ClassMismatch`] for any `class != RigClass::BipedAnatomy`
    /// and [`RigError::BusMuted`] while `!self.enable_anatomy`.
    pub fn route_anatomy_channels_checked(
        &self,
        class: &RigClass,
        features: &PelvisInstinctFeatures,
        expected_hash: Option<u64>,
    ) -> Result<AnatomyBusChannels, RigError> {
        if class != &RigClass::BipedAnatomy {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: class.clone(),
            });
        }
        let input = features.to_array();
        let raw = self.route_bus_checked(class, ANATOMY_NAMESPACE, expected_hash, &input)?;
        let net = self.bus.as_ref().and_then(|b| b.get(ANATOMY_NAMESPACE));
        Ok(decode_anatomy_bus_output(net, &raw))
    }

    /// Current isolated 65-channel facial muscle state.
    #[inline]
    #[must_use]
    pub const fn face_state(&self) -> &FaceMuscleState {
        &self.face_state
    }

    /// Shared reference to the attached [`FaceInstinct`], if any.
    #[inline]
    #[must_use]
    pub const fn face(&self) -> Option<&FaceInstinct> {
        self.face.as_ref()
    }

    /// Shared reference to the attached [`InstinctBus`], if any.
    #[inline]
    #[must_use]
    pub const fn bus(&self) -> Option<&InstinctBus> {
        self.bus.as_ref()
    }

    /// Shared reference to the coupled [`LivingHuman`] physiology state.
    #[inline]
    #[must_use]
    pub const fn living(&self) -> &LivingHuman {
        &self.living
    }

    /// Mutable reference to the coupled [`LivingHuman`] physiology state.
    #[inline]
    pub fn living_mut(&mut self) -> &mut LivingHuman {
        &mut self.living
    }
}
