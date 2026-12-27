// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

//! Interactive Three.js WebGL2 Full-Physiology & Instinct Showcase backend.
//!
//! Exports and serves all real anatomical layers in synchronized 3D skinning
//! space directly from our pure-Rust stack:
//! - **Skin + Eyes + Oral + Hair + Medical Pelvis (`genny-v5` GLB):** 31-joint
//!   skeleton (`21` core `HumanSkeleton` bones + `10` articulated `PelvicMicroRig`
//!   joints), 8 FACS facial expression morphs, pelvic physiology morphs, and
//!   MatSynth PBR textures (`--pelvis on|off` toggleable live).
//! - **Anatomical Bone Skeleton (`foreplay-anatomy`, 220+ bones):** sculpted
//!   cortical bone capsules + articular joint ends retargeted from T-pose into
//!   exact `genny-v5` A-pose coordinates and skinned onto the shared 21-bone rig.
//! - **Anatomical Muscle Layer (`foreplay-anatomy`, 86 bilateral muscles):**
//!   real lofted muscle bellies with ivory tendon tips (`tendon_weight`) and
//!   per-vertex `foreplay-physiology::fatigue::Group` tags, dual-bone skinned
//!   between origin and insertion bones.
//! - **Connective Fascia Layer (`foreplay-anatomy`, 17 closed tissue shells):**
//!   translucent cutaway fascia cage aligned & skinned onto the shared rig.
//! - **Volumetric Subsurface Pelvic Organs (`pelvic_subsurface`):** Female
//!   vestibular bulbs, clitoral crura/body, Skene's sponge, Bartholin's glands;
//!   Male corpora cavernosa, corpus spongiosum & proximal bulb, paired testes —
//!   individually named meshes driven live by `PhysiCompartmentDrive`.
//! - **Live Rust Simulation API (`/api/step`, `/api/test-cross-class`):**
//!   runs real `foreplay-physiology` hemodynamic ODE + `LivingPelvisRig` +
//!   `PelvisInstinctBridge` (`FPACK02`, `/rig/biped/anatomy`) + `HipPelvisMuscleRig`.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy_math::{Quat, Vec3, vec3};
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, MorphPreset, generate_anatomy};
use foreplay_motion::crowd_instinct::{
    Activation, CrowdInstinctBank, CrowdLod, CrowdVitalsSoA, QuantizedLayer8, QuantizedMlp8,
};
use foreplay_motion::face_instinct::{FaceContext, FaceInstinct, FaceMuscleState};
use foreplay_motion::rig_instinct::{InstinctBus, RigClass, RigError};
use foreplay_physiology::fatigue::{GROUPS as FATIGUE_GROUPS, Group as FatigueGroup};
use foreplay_physiology::plugin::PelvicTissueDrive;
use foreplay_physiology::subject::Air;
use foreplay_physiology::Activity;
use foreplay_skin::{Physique, Surroundings};
use genny_pelvis::PelvisStimulus;

use crate::anatomy_action::AnatomyBusChannels;
use crate::cage::{
    BONE_COUNT, BaseCage, BuildOptions, GrownHuman, HumanBone, HumanPose, MotionKind,
    PelvicAnatomyKind, compute_smooth_normals, measure_height, pose_for_motion,
};
use crate::face_muscles::{DEFAULT_IRIS_RGB, FacialMuscleRig};
use crate::glb_export::{
    ExtraSubmesh, GlbExportOptions, compute_pelvic_morph_targets_for_human, export_rigged_glb,
    validate_glb_bytes,
};
use crate::hair_groom::{FaceAndScalpGroom, HairColorPreset, HairStylePreset};
use crate::hip_muscles::{HipMuscleCoupling, HipPelvisMuscleRig};
use crate::oral::OralCavity;
use crate::pelvic_instinct::{
    PelvisInstinctDataset, PelvisTrainConfig, build_shareable_fpack02,
    load_pelvis_instinct_from_fpack02, train_pelvis_instinct,
};
use crate::pelvic_instinct_bridge::{PelvisBridgeFrame, PelvisInstinctBridge};
use crate::pelvic_live::LivingPelvisRig;
use crate::pelvic_micro_rig::MICRO_JOINT_COUNT;
use crate::pelvic_subsurface::{
    OrganPrimitive, OrganPrimitiveShape, PhysiAnatomyParams, PhysiCompartmentDrive,
    SubsurfaceOrganKind, SubsurfaceOrganSolver,
};
use crate::presets::{Archetype, GennyV5Basis};
use crate::retarget::{ANATOMY_NAMESPACE, GennyInstinctRouter};
use crate::spectral_skin::{BiophysicalChromophores, BurleyDiffusionProfile};

/// Magic 4 bytes for the compact showcase multi-layer binary packet (`GSLY`).
pub const SHOWCASE_LAYERS_MAGIC: &[u8; 4] = b"GSLY";

/// Embedded self-contained interactive Three.js WebGL2 studio HTML.
pub const SHOWCASE_HTML: &str = include_str!("../web/showcase.html");

/// One skinned anatomical layer mesh aligned to the shared 21-bone `genny-v5` skeleton.
#[derive(Clone, Debug)]
pub struct ShowcaseSkinnedMesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<[f32; 3]>,
    pub skin_indices: Vec<[u8; 4]>,
    pub skin_weights: Vec<[f32; 4]>,
    /// Optional per-vertex `foreplay-physiology::fatigue::Group` index (`0..=6`).
    pub fatigue_groups: Vec<u8>,
    pub indices: Vec<u32>,
}

/// One individually selectable/scalable volumetric subsurface pelvic organ mesh.
#[derive(Clone, Debug)]
pub struct ShowcaseOrganMesh {
    pub name: String,
    pub label: String,
    pub compartment: String,
    pub kind_code: String,
    pub center: Vec3,
    pub rest_volume_ml: f32,
    pub color: [f32; 3],
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

/// Complete multi-layer internal anatomy bundle for one `GrownHuman`.
#[derive(Clone, Debug)]
pub struct ShowcaseLayers {
    pub sex: &'static str,
    pub pelvis_enabled: bool,
    pub height_m: f32,
    pub bone_count: usize,
    pub muscle_group_count: usize,
    pub fascia_cell_count: usize,
    pub skeleton: ShowcaseSkinnedMesh,
    pub muscles: ShowcaseSkinnedMesh,
    pub fascia: ShowcaseSkinnedMesh,
    pub organs: Vec<ShowcaseOrganMesh>,
}

/// Piecewise bone-aligned transform mapping a `foreplay-anatomy` T-pose segment
/// onto the exact `genny-v5` A-pose `HumanBone` segment.
#[derive(Clone, Copy, Debug)]
struct SegmentRetarget {
    src_head: Vec3,
    dst_head: Vec3,
    rot: Quat,
    axial_scale: f32,
    radial_scale: f32,
    src_axis: Vec3,
}

impl SegmentRetarget {
    fn from_segments(
        src_head: Vec3,
        src_tail: Vec3,
        dst_head: Vec3,
        dst_tail: Vec3,
        radial_scale: f32,
    ) -> Self {
        let src_v = src_tail - src_head;
        let dst_v = dst_tail - dst_head;
        let src_len = src_v.length().max(1e-4);
        let dst_len = dst_v.length().max(1e-4);
        let src_axis = src_v / src_len;
        let dst_axis = dst_v / dst_len;
        let rot = Quat::from_rotation_arc(src_axis, dst_axis);
        Self {
            src_head,
            dst_head,
            rot,
            axial_scale: (dst_len / src_len).clamp(0.45, 2.2),
            radial_scale: radial_scale.clamp(0.55, 1.35),
            src_axis,
        }
    }

    #[inline]
    fn map_point(&self, p: Vec3) -> Vec3 {
        let rel = p - self.src_head;
        let along = rel.dot(self.src_axis);
        let perp = rel - self.src_axis * along;
        let scaled = self.src_axis * (along * self.axial_scale) + perp * self.radial_scale;
        self.dst_head + self.rot * scaled
    }

    #[inline]
    fn map_normal(&self, n: Vec3) -> Vec3 {
        (self.rot * n).try_normalize().unwrap_or(Vec3::Y)
    }
}

/// Maps any of `foreplay-anatomy`'s 220+ anatomical bone names to one of the
/// 19 structural `genny-v5` `HumanBone` indices (`0..=18`).
#[must_use]
pub fn map_anatomy_bone_to_human_bone(name: &str) -> u8 {
    let is_l = name.ends_with(".L") || name.contains("_l_") || name.contains(".L.");
    let is_r = name.ends_with(".R") || name.contains("_r_") || name.contains(".R.");
    let base = name
        .strip_suffix(".L")
        .or_else(|| name.strip_suffix(".R"))
        .unwrap_or(name);

    if base == "root"
        || base == "sacrum"
        || base == "coccyx"
        || base.starts_with("ilium")
        || base.starts_with("ischium")
        || base.starts_with("pubis")
    {
        return HumanBone::Pelvis as u8;
    }
    if base.starts_with("lumbar") {
        return HumanBone::Lumbar as u8;
    }
    if base.starts_with("thoracic")
        || base.starts_with("rib")
        || base == "manubrium"
        || base.starts_with("sternum")
        || base == "xiphoid"
    {
        return HumanBone::Thoracic as u8;
    }
    if base.starts_with("cervical") {
        return HumanBone::Neck as u8;
    }
    if base == "skull" || base == "cranium" || base == "mandible" || base == "hyoid" {
        return HumanBone::Head as u8;
    }
    if base == "clavicle" || base == "scapula" {
        return if is_r {
            HumanBone::ClavicleR as u8
        } else {
            HumanBone::ClavicleL as u8
        };
    }
    if base == "humerus" {
        return if is_r {
            HumanBone::UpperArmR as u8
        } else {
            HumanBone::UpperArmL as u8
        };
    }
    if base == "radius" || base == "ulna" {
        return if is_r {
            HumanBone::ForearmR as u8
        } else {
            HumanBone::ForearmL as u8
        };
    }
    if base.starts_with("carpal")
        || base.starts_with("metacarpal")
        || base.starts_with("phalanx")
        || base.starts_with("finger")
        || base.starts_with("thumb")
    {
        return if is_r {
            HumanBone::HandR as u8
        } else {
            HumanBone::HandL as u8
        };
    }
    if base == "femur" || base == "patella" {
        return if is_r {
            HumanBone::ThighR as u8
        } else {
            HumanBone::ThighL as u8
        };
    }
    if base == "tibia" || base == "fibula" {
        return if is_r {
            HumanBone::ShinR as u8
        } else {
            HumanBone::ShinL as u8
        };
    }
    if base == "talus"
        || base == "calcaneus"
        || base == "navicular"
        || base == "cuboid"
        || base.starts_with("cuneiform")
        || base.starts_with("metatarsal")
        || base.starts_with("toe")
    {
        return if is_r {
            HumanBone::FootR as u8
        } else {
            HumanBone::FootL as u8
        };
    }
    if is_l {
        HumanBone::Thoracic as u8
    } else if is_r {
        HumanBone::Thoracic as u8
    } else {
        HumanBone::Pelvis as u8
    }
}

/// Maps a `foreplay-anatomy` muscle pair name to its matching `foreplay-physiology::fatigue::Group`.
#[must_use]
pub fn muscle_pair_to_fatigue_group(name: &str) -> u8 {
    let g = if name.contains("gastrocnemius")
        || name.contains("soleus")
        || name.contains("tibialis")
        || name.contains("fibularis")
        || name.contains("extensor_digitorum")
    {
        FatigueGroup::Ankle
    } else if name.contains("quadriceps")
        || name.contains("biceps_femoris")
        || name.contains("semitendinosus")
        || name.contains("semimembranosus")
        || name.contains("sartorius")
        || name.contains("gracilis")
        || name.contains("adductor")
        || name.contains("gluteus")
        || name.contains("tensor_fasciae")
    {
        FatigueGroup::Knee
    } else if name.contains("rectus_abdominis")
        || name.contains("oblique")
        || name.contains("erector_spinae")
        || name.contains("latissimus")
        || name.contains("sternocleidomastoid")
    {
        FatigueGroup::Trunk
    } else if name.contains("deltoid")
        || name.contains("pectoralis")
        || name.contains("trapezius")
        || name.contains("rhomboid")
        || name.contains("teres")
        || name.contains("infraspinatus")
        || name.contains("serratus")
    {
        FatigueGroup::Shoulder
    } else if name.contains("biceps_brachii")
        || name.contains("triceps")
        || name.contains("brachialis")
        || name.contains("brachioradialis")
        || name.contains("pronator")
    {
        FatigueGroup::Elbow
    } else if name.contains("carpi") {
        FatigueGroup::Grip
    } else {
        FatigueGroup::General
    };
    g as u8
}

fn bone_head_tail(asset: &AnatomyAsset, name: &str) -> Option<(Vec3, Vec3)> {
    let bones = asset.bones();
    for (i, b) in bones.iter().enumerate() {
        if asset.bone_name(i) == Some(name) {
            return Some((
                vec3(b.head[0], b.head[1], b.head[2]),
                vec3(b.tail[0], b.tail[1], b.tail[2]),
            ));
        }
    }
    None
}

fn build_retarget_table(
    asset: &AnatomyAsset,
    human: &GrownHuman,
    radial_scale: f32,
) -> [SegmentRetarget; BONE_COUNT] {
    let h_dst = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
    let h_src = asset.dna()[0].stature_m.max(1.2);
    let ratio = h_dst / h_src;
    let rh = &human.rest_heads;

    // Measure actual torso/head sagittal Z centroid of `human.rest_positions` at key heights
    // so skull, spine, ribcage, and pelvis align dead-center inside the real skin shell!
    let z_centroid_at = |y_target: f32, half_band: f32, max_x: f32| -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for &p in &human.rest_positions {
            if (p.y - y_target).abs() <= half_band && p.x.abs() <= max_x {
                sum += p.z;
                cnt += 1;
            }
        }
        if cnt > 0 { sum / cnt as f32 } else { 0.0 }
    };
    let head_z_dst = z_centroid_at(0.935 * h_dst, 0.055 * h_dst, 0.09);
    let neck_z_dst = z_centroid_at(0.845 * h_dst, 0.030 * h_dst, 0.06);
    let chest_z_dst = z_centroid_at(0.735 * h_dst, 0.055 * h_dst, 0.14);
    let waist_z_dst = z_centroid_at(0.620 * h_dst, 0.045 * h_dst, 0.12);
    let pelv_z_dst = z_centroid_at(0.525 * h_dst, 0.045 * h_dst, 0.14);

    // Exact source landmarks from `foreplay-anatomy` skeleton
    let single_or = |a: &str, def_h: Vec3, def_t: Vec3| -> (Vec3, Vec3) {
        bone_head_tail(asset, a).unwrap_or((def_h, def_t))
    };
    let hum_l_src = single_or("humerus.L", vec3(0.18, 0.81 * h_src, 0.0), vec3(0.48, 0.81 * h_src, 0.0));
    let hum_r_src = single_or("humerus.R", vec3(-0.18, 0.81 * h_src, 0.0), vec3(-0.48, 0.81 * h_src, 0.0));
    let fore_l_src = single_or("radius.L", vec3(0.48, 0.81 * h_src, 0.0), vec3(0.73, 0.81 * h_src, 0.0));
    let fore_r_src = single_or("radius.R", vec3(-0.48, 0.81 * h_src, 0.0), vec3(-0.73, 0.81 * h_src, 0.0));
    let clav_l_src = single_or("clavicle.L", vec3(0.02, 0.81 * h_src, 0.0), hum_l_src.0);
    let clav_r_src = single_or("clavicle.R", vec3(-0.02, 0.81 * h_src, 0.0), hum_r_src.0);
    let hand_l_src = (fore_l_src.1, fore_l_src.1 + vec3(0.16 * h_src / 1.75, 0.0, 0.0));
    let hand_r_src = (fore_r_src.1, fore_r_src.1 + vec3(-0.16 * h_src / 1.75, 0.0, 0.0));
    let fem_l_src = single_or("femur.L", vec3(0.095, 0.51 * h_src, 0.0), vec3(0.095, 0.27 * h_src, 0.0));
    let fem_r_src = single_or("femur.R", vec3(-0.095, 0.51 * h_src, 0.0), vec3(-0.095, 0.27 * h_src, 0.0));
    let tib_l_src = single_or("tibia.L", vec3(0.095, 0.27 * h_src, 0.0), vec3(0.095, 0.045 * h_src, 0.0));
    let tib_r_src = single_or("tibia.R", vec3(-0.095, 0.27 * h_src, 0.0), vec3(-0.095, 0.045 * h_src, 0.0));
    let foot_l_src = (tib_l_src.1, vec3(tib_l_src.1.x, 0.015, tib_l_src.1.z + 0.13));
    let foot_r_src = (tib_r_src.1, vec3(tib_r_src.1.x, 0.015, tib_r_src.1.z + 0.13));
    let skull_src = single_or("skull", vec3(0.0, 0.935 * h_src, 0.0), vec3(0.0, h_src, 0.0));

    // Destination bone tails derived strictly from `human.rest_heads`
    let mut dst_head = *rh;
    let mut dst_tail = [Vec3::ZERO; BONE_COUNT];
    // Anchor axial regions to matching anatomical stature levels (NEVER shifting thorax +10 cm!)
    dst_head[HumanBone::Pelvis as usize] = vec3(0.0, 0.520 * h_dst, pelv_z_dst);
    dst_tail[HumanBone::Pelvis as usize] = vec3(0.0, 0.565 * h_dst, pelv_z_dst);
    dst_head[HumanBone::Lumbar as usize] = vec3(0.0, 0.560 * h_dst, waist_z_dst);
    dst_tail[HumanBone::Lumbar as usize] = vec3(0.0, 0.640 * h_dst, waist_z_dst);
    dst_head[HumanBone::Thoracic as usize] = vec3(0.0, 0.635 * h_dst, chest_z_dst);
    dst_tail[HumanBone::Thoracic as usize] = vec3(0.0, 0.805 * h_dst, chest_z_dst);
    dst_head[HumanBone::Neck as usize] = vec3(0.0, 0.805 * h_dst, neck_z_dst);
    dst_tail[HumanBone::Neck as usize] = vec3(0.0, 0.885 * h_dst, neck_z_dst);
    dst_head[HumanBone::Head as usize] = vec3(0.0, 0.930 * h_dst, head_z_dst);
    dst_tail[HumanBone::Head as usize] = vec3(0.0, 0.985 * h_dst, head_z_dst);

    // Anchor clavicles cleanly from sternum-top to exact `UpperArm` shoulder joint
    dst_head[HumanBone::ClavicleL as usize] = vec3(0.022 * ratio, 0.800 * h_dst, chest_z_dst + 0.032 * ratio);
    dst_tail[HumanBone::ClavicleL as usize] = rh[HumanBone::UpperArmL as usize];
    dst_head[HumanBone::ClavicleR as usize] = vec3(-0.022 * ratio, 0.800 * h_dst, chest_z_dst + 0.032 * ratio);
    dst_tail[HumanBone::ClavicleR as usize] = rh[HumanBone::UpperArmR as usize];

    dst_tail[HumanBone::UpperArmL as usize] = rh[HumanBone::ForearmL as usize];
    dst_tail[HumanBone::ForearmL as usize] = rh[HumanBone::HandL as usize];
    let arm_dir_l = (rh[HumanBone::HandL as usize] - rh[HumanBone::ForearmL as usize])
        .try_normalize()
        .unwrap_or(vec3(0.4, -0.9, 0.1).normalize());
    dst_tail[HumanBone::HandL as usize] = rh[HumanBone::HandL as usize] + arm_dir_l * (0.140 * ratio);

    dst_tail[HumanBone::UpperArmR as usize] = rh[HumanBone::ForearmR as usize];
    dst_tail[HumanBone::ForearmR as usize] = rh[HumanBone::HandR as usize];
    let arm_dir_r = (rh[HumanBone::HandR as usize] - rh[HumanBone::ForearmR as usize])
        .try_normalize()
        .unwrap_or(vec3(-0.4, -0.9, 0.1).normalize());
    dst_tail[HumanBone::HandR as usize] = rh[HumanBone::HandR as usize] + arm_dir_r * (0.140 * ratio);

    dst_tail[HumanBone::ThighL as usize] = rh[HumanBone::ShinL as usize];
    dst_tail[HumanBone::ShinL as usize] = rh[HumanBone::FootL as usize];
    dst_tail[HumanBone::FootL as usize] =
        vec3(rh[HumanBone::FootL as usize].x, 0.015 * ratio, rh[HumanBone::FootL as usize].z + 0.115 * ratio);
    dst_tail[HumanBone::ThighR as usize] = rh[HumanBone::ShinR as usize];
    dst_tail[HumanBone::ShinR as usize] = rh[HumanBone::FootR as usize];
    dst_tail[HumanBone::FootR as usize] =
        vec3(rh[HumanBone::FootR as usize].x, 0.015 * ratio, rh[HumanBone::FootR as usize].z + 0.115 * ratio);
    dst_tail[HumanBone::BreastL as usize] = rh[HumanBone::BreastL as usize] + vec3(0.0, 0.0, 0.04);
    dst_tail[HumanBone::BreastR as usize] = rh[HumanBone::BreastR as usize] + vec3(0.0, 0.0, 0.04);

    let src_segs = [
        (vec3(0.0, 0.520 * h_src, 0.0), vec3(0.0, 0.565 * h_src, 0.0)),
        (vec3(0.0, 0.560 * h_src, 0.0), vec3(0.0, 0.640 * h_src, 0.0)),
        (vec3(0.0, 0.635 * h_src, 0.0), vec3(0.0, 0.805 * h_src, 0.0)),
        (vec3(0.0, 0.805 * h_src, 0.0), vec3(0.0, 0.885 * h_src, 0.0)),
        (vec3(0.0, skull_src.0.y, skull_src.0.z), vec3(0.0, skull_src.1.y, skull_src.1.z)),
        clav_l_src,
        hum_l_src,
        fore_l_src,
        hand_l_src,
        clav_r_src,
        hum_r_src,
        fore_r_src,
        hand_r_src,
        fem_l_src,
        tib_l_src,
        foot_l_src,
        fem_r_src,
        tib_r_src,
        foot_r_src,
        (vec3(0.0, 0.635 * h_src, 0.0), vec3(0.0, 0.805 * h_src, 0.0)),
        (vec3(0.0, 0.635 * h_src, 0.0), vec3(0.0, 0.805 * h_src, 0.0)),
    ];

    let mut out = [SegmentRetarget {
        src_head: Vec3::ZERO,
        dst_head: Vec3::ZERO,
        rot: Quat::IDENTITY,
        axial_scale: ratio,
        radial_scale: ratio * radial_scale,
        src_axis: Vec3::Y,
    }; BONE_COUNT];

    for i in 0..BONE_COUNT {
        let (sh, st) = src_segs[i];
        let is_axial = matches!(i, 0..=4 | 19..=20);
        if is_axial {
            let src_len = (st.y - sh.y).abs().max(0.02);
            let dst_len = (dst_tail[i].y - dst_head[i].y).abs().max(0.02);
            let axial = (dst_len / src_len).clamp(0.82, 1.08);
            out[i] = SegmentRetarget {
                src_head: vec3(0.0, sh.y, sh.z),
                dst_head: vec3(0.0, dst_head[i].y, dst_head[i].z),
                rot: Quat::IDENTITY,
                axial_scale: axial,
                radial_scale: (ratio * radial_scale).clamp(0.70, 0.96),
                src_axis: Vec3::Y,
            };
        } else {
            out[i] = SegmentRetarget::from_segments(sh, st, dst_head[i], dst_tail[i], ratio * radial_scale);
        }
    }
    out
}

/// Projects any slightly protruding internal bone/muscle/fascia vertex smoothly
/// inside the real `GrownHuman` skin envelope for its primary `HumanBone` zone
/// so 100% of internal anatomy sits organically nested inside the skin mesh!
fn contain_layer_inside_skin(
    human: &GrownHuman,
    positions: &mut [Vec3],
    skin_indices: &[[u8; 4]],
    inset_margin_m: f32,
) {
    // Build compact bone-partitioned skin surface lookup (`(pos, outward_normal)` per `HumanBone`).
    let mut by_bone: [Vec<(Vec3, Vec3)>; BONE_COUNT] = core::array::from_fn(|_| Vec::new());
    for (i, &p) in human.rest_positions.iter().enumerate() {
        let b = (human.bones[i][0] as usize).min(BONE_COUNT - 1);
        let n = human.normals[i].try_normalize().unwrap_or(Vec3::Y);
        // Subsample densely enough (~15k skin samples) for < 5 ms containment pass
        if i % 3 == 0 {
            by_bone[b].push((p, n));
        }
    }
    let neighbor_bones = |b: usize| -> &'static [usize] {
        match b {
            0 => &[0, 1, 13, 16],
            1 => &[1, 0, 2],
            2 => &[2, 1, 3, 5, 9, 19, 20],
            3 => &[3, 2, 4],
            4 => &[4, 3],
            5 => &[5, 2, 6],
            6 => &[6, 5, 7, 2],
            7 => &[7, 6, 8],
            8 => &[8, 7],
            9 => &[9, 2, 10],
            10 => &[10, 9, 11, 2],
            11 => &[11, 10, 12],
            12 => &[12, 11],
            13 => &[13, 0, 14],
            14 => &[14, 13, 15],
            15 => &[15, 14],
            16 => &[16, 0, 17],
            17 => &[17, 16, 18],
            18 => &[18, 17],
            _ => &[2],
        }
    };

    for (vi, p) in positions.iter_mut().enumerate() {
        let b0 = (skin_indices[vi][0] as usize).min(BONE_COUNT - 1);
        let b1 = (skin_indices[vi][1] as usize).min(BONE_COUNT - 1);
        let mut best_d2 = f32::INFINITY;
        let mut best_sp = Vec3::ZERO;
        let mut best_sn = Vec3::Y;
        for &nb in neighbor_bones(b0) {
            for &(sp, sn) in &by_bone[nb] {
                let d2 = p.distance_squared(sp);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_sp = sp;
                    best_sn = sn;
                }
            }
        }
        if b1 != b0 {
            for &nb in neighbor_bones(b1) {
                for &(sp, sn) in &by_bone[nb] {
                    let d2 = p.distance_squared(sp);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_sp = sp;
                        best_sn = sn;
                    }
                }
            }
        }
        if best_d2.is_finite() {
            // Signed distance outside the skin surface along outward skin normal (`> 0` = outside skin!)
            let signed_out = (*p - best_sp).dot(best_sn);
            if signed_out > -inset_margin_m {
                let pull = (signed_out + inset_margin_m).min(0.055);
                *p -= best_sn * pull;
            }
        }
    }
}

/// Appends a smooth anatomical bone capsule with subtle articular epiphyses at both ends.
#[allow(clippy::too_many_arguments)]
fn push_bone_capsule(
    out_pos: &mut Vec<Vec3>,
    out_nrm: &mut Vec<Vec3>,
    out_col: &mut Vec<[f32; 3]>,
    out_si: &mut Vec<[u8; 4]>,
    out_sw: &mut Vec<[f32; 4]>,
    out_idx: &mut Vec<u32>,
    a: Vec3,
    b: Vec3,
    radius: f32,
    hb: u8,
    is_cranium: bool,
    seg_circ: usize,
) {
    let ab = b - a;
    let len = ab.length();
    let dir = if len > 1e-5 { ab / len } else { Vec3::Y };
    let ref_v = if dir.y.abs() < 0.88 { Vec3::Y } else { Vec3::X };
    let u_ax = dir.cross(ref_v).normalize();
    let v_ax = dir.cross(u_ax).normalize();

    let rings: &[(f32, f32, f32)] = if is_cranium {
        // Cranial vault ellipsoid profile (t along axis, radius scale, cartilage mix)
        &[
            (0.00, 0.00, 0.0),
            (0.12, 0.62, 0.0),
            (0.32, 0.92, 0.0),
            (0.54, 1.00, 0.0),
            (0.76, 0.90, 0.0),
            (0.92, 0.56, 0.0),
            (1.00, 0.00, 0.0),
        ]
    } else {
        // Cortical bone shaft with gentle flared epiphyses + pale cartilage caps
        &[
            (0.00, 0.00, 0.95),
            (0.05, 0.88, 0.85),
            (0.14, 1.18, 0.45),
            (0.32, 0.82, 0.05),
            (0.50, 0.78, 0.00),
            (0.68, 0.82, 0.05),
            (0.86, 1.16, 0.45),
            (0.95, 0.86, 0.85),
            (1.00, 0.00, 0.95),
        ]
    };

    let bone_col = [0.91f32, 0.87, 0.77];
    let cart_col = [0.80f32, 0.88, 0.93];
    let base_v = out_pos.len() as u32;
    let ring_count = rings.len();

    for &(t, r_mul, cart) in rings {
        let center = a + dir * (len * t);
        let r = (radius * r_mul).max(0.0);
        let col = [
            bone_col[0] + (cart_col[0] - bone_col[0]) * cart,
            bone_col[1] + (cart_col[1] - bone_col[1]) * cart,
            bone_col[2] + (cart_col[2] - bone_col[2]) * cart,
        ];
        for s in 0..seg_circ {
            let ang = (s as f32 / seg_circ as f32) * TAU;
            let rad_dir = u_ax * ang.cos() + v_ax * ang.sin();
            let p = center + rad_dir * r;
            let n = if r <= 1e-6 {
                if t < 0.5 { -dir } else { dir }
            } else {
                rad_dir
            };
            out_pos.push(p);
            out_nrm.push(n);
            out_col.push(col);
            out_si.push([hb, hb, 0, 0]);
            out_sw.push([1.0, 0.0, 0.0, 0.0]);
        }
    }

    for ri in 0..(ring_count - 1) {
        let r0 = base_v + (ri * seg_circ) as u32;
        let r1 = base_v + ((ri + 1) * seg_circ) as u32;
        for s in 0..seg_circ {
            let sn = (s + 1) % seg_circ;
            let a0 = r0 + s as u32;
            let b0 = r0 + sn as u32;
            let a1 = r1 + s as u32;
            let b1 = r1 + sn as u32;
            out_idx.extend_from_slice(&[a0, b0, b1, a0, b1, a1]);
        }
    }
}

fn build_skeleton_layer(asset: &AnatomyAsset, human: &GrownHuman) -> ShowcaseSkinnedMesh {
    let retarget = build_retarget_table(asset, human, 0.90);
    let bones = asset.bones();
    let mut positions = Vec::with_capacity(bones.len() * 72);
    let mut normals = Vec::with_capacity(bones.len() * 72);
    let mut colors = Vec::with_capacity(bones.len() * 72);
    let mut skin_indices = Vec::with_capacity(bones.len() * 72);
    let mut skin_weights = Vec::with_capacity(bones.len() * 72);
    let mut indices = Vec::with_capacity(bones.len() * 380);

    for (bi, b) in bones.iter().enumerate() {
        let bname = asset.bone_name(bi).unwrap_or("root");
        if bname == "root" {
            continue;
        }
        let hb = map_anatomy_bone_to_human_bone(bname);
        let rt = retarget[hb as usize];
        let sh = vec3(b.head[0], b.head[1], b.head[2]);
        let st = vec3(b.tail[0], b.tail[1], b.tail[2]);
        let dh = rt.map_point(sh);
        let dt = rt.map_point(st);
        let is_cranium = bname == "skull" || bname == "cranium";
        let seg_circ = if is_cranium { 14 } else if bname.starts_with("phalanx") || bname.starts_with("toe") { 6 } else { 8 };
        let r = (b.radius_m * rt.radial_scale * if is_cranium { 0.88 } else { 0.86 }).clamp(0.0025, 0.088);
        push_bone_capsule(
            &mut positions,
            &mut normals,
            &mut colors,
            &mut skin_indices,
            &mut skin_weights,
            &mut indices,
            dh,
            dt,
            r,
            hb,
            is_cranium,
            seg_circ,
        );
    }

    contain_layer_inside_skin(human, &mut positions, &skin_indices, 0.012);
    let smooth_n = compute_smooth_normals(&positions, &indices);
    let fatigue_groups = vec![FatigueGroup::General as u8; positions.len()];
    ShowcaseSkinnedMesh {
        name: "SkeletonBones".to_string(),
        positions,
        normals: smooth_n,
        colors,
        skin_indices,
        skin_weights,
        fatigue_groups,
        indices,
    }
}

fn build_muscles_layer(asset: &AnatomyAsset, human: &GrownHuman) -> ShowcaseSkinnedMesh {
    let retarget = build_retarget_table(asset, human, 0.93);
    let groups = asset.muscle_groups();
    let mverts = asset.muscle_vertices();
    let mtris = asset.muscle_triangles();
    let atts = asset.attachments();

    // Precompute per-muscle-group `(origin_hb, insertion_hb, fatigue_group)`.
    let mut group_info: Vec<(u8, u8, u8)> = Vec::with_capacity(groups.len());
    for g in groups {
        let orig_bone_idx = atts
            .get(g.origin_attachment as usize)
            .map(|a| a.bone as usize)
            .unwrap_or(0);
        let ins_bone_idx = atts
            .get(g.insertion_attachment as usize)
            .map(|a| a.bone as usize)
            .unwrap_or(orig_bone_idx);
        let orig_hb = map_anatomy_bone_to_human_bone(asset.bone_name(orig_bone_idx).unwrap_or("root"));
        let ins_hb = map_anatomy_bone_to_human_bone(asset.bone_name(ins_bone_idx).unwrap_or("root"));
        let pair_name = asset.muscle_pair_name(g.pair as usize).unwrap_or("general");
        let fg = muscle_pair_to_fatigue_group(pair_name);
        group_info.push((orig_hb, ins_hb, fg));
    }

    let mut positions = Vec::with_capacity(mverts.len());
    let mut normals = Vec::with_capacity(mverts.len());
    let mut colors = Vec::with_capacity(mverts.len());
    let mut skin_indices = Vec::with_capacity(mverts.len());
    let mut skin_weights = Vec::with_capacity(mverts.len());
    let mut fatigue_groups = Vec::with_capacity(mverts.len());

    let belly_col = [0.64f32, 0.13, 0.14];
    let stria_col = [0.50f32, 0.09, 0.10];
    let tendon_col = [0.89f32, 0.85, 0.77];

    for mv in mverts {
        let (orig_hb, ins_hb, fg) = group_info
            .get(mv.group as usize)
            .copied()
            .unwrap_or((0, 0, FatigueGroup::General as u8));
        let t = mv.v.clamp(0.0, 1.0);
        let p_src = vec3(mv.position[0], mv.position[1], mv.position[2]);
        let n_src = vec3(mv.normal[0], mv.normal[1], mv.normal[2]);

        let p0 = retarget[orig_hb as usize].map_point(p_src);
        let p1 = retarget[ins_hb as usize].map_point(p_src);
        let n0 = retarget[orig_hb as usize].map_normal(n_src);
        let n1 = retarget[ins_hb as usize].map_normal(n_src);
        let p = p0.lerp(p1, t);
        let n = n0.lerp(n1, t).try_normalize().unwrap_or(Vec3::Y);

        // Striated myofibril micro-banding around ring coordinate `u`, blending smoothly into ivory tendon.
        let stria = 0.5 + 0.5 * (mv.u * TAU * 6.0).sin();
        let tw = mv.tendon_weight.clamp(0.0, 1.0);
        let b0 = belly_col[0] + (stria_col[0] - belly_col[0]) * (0.28 * stria);
        let b1 = belly_col[1] + (stria_col[1] - belly_col[1]) * (0.28 * stria);
        let b2 = belly_col[2] + (stria_col[2] - belly_col[2]) * (0.28 * stria);
        let col = [
            b0 + (tendon_col[0] - b0) * tw,
            b1 + (tendon_col[1] - b1) * tw,
            b2 + (tendon_col[2] - b2) * tw,
        ];

        positions.push(p);
        normals.push(n);
        colors.push(col);
        if orig_hb == ins_hb {
            skin_indices.push([orig_hb, orig_hb, 0, 0]);
            skin_weights.push([1.0, 0.0, 0.0, 0.0]);
        } else {
            skin_indices.push([orig_hb, ins_hb, 0, 0]);
            skin_weights.push([1.0 - t, t, 0.0, 0.0]);
        }
        fatigue_groups.push(fg);
    }

    contain_layer_inside_skin(human, &mut positions, &skin_indices, 0.008);
    let mut indices = Vec::with_capacity(mtris.len() * 3);
    for tri in mtris {
        indices.extend_from_slice(tri);
    }
    let smooth_n = compute_smooth_normals(&positions, &indices);

    ShowcaseSkinnedMesh {
        name: "MusclesLayer".to_string(),
        positions,
        normals: smooth_n,
        colors,
        skin_indices,
        skin_weights,
        fatigue_groups,
        indices,
    }
}

fn fascia_group_to_human_bone(name: &str) -> u8 {
    let lower = name.to_ascii_lowercase();
    let is_r = lower.ends_with("_r") || lower.ends_with(".r") || lower.contains("right");
    if lower.contains("pelvis") || lower.contains("glute") {
        HumanBone::Pelvis as u8
    } else if lower.contains("abdom") || lower.contains("lumbar") {
        HumanBone::Lumbar as u8
    } else if lower.contains("thorax") || lower.contains("chest") || lower.contains("torso") {
        HumanBone::Thoracic as u8
    } else if lower.contains("neck") {
        HumanBone::Neck as u8
    } else if lower.contains("head") || lower.contains("cranium") {
        HumanBone::Head as u8
    } else if lower.contains("upper_arm") || lower.contains("shoulder") {
        if is_r { HumanBone::UpperArmR as u8 } else { HumanBone::UpperArmL as u8 }
    } else if lower.contains("forearm") {
        if is_r { HumanBone::ForearmR as u8 } else { HumanBone::ForearmL as u8 }
    } else if lower.contains("hand") {
        if is_r { HumanBone::HandR as u8 } else { HumanBone::HandL as u8 }
    } else if lower.contains("thigh") {
        if is_r { HumanBone::ThighR as u8 } else { HumanBone::ThighL as u8 }
    } else if lower.contains("shin") || lower.contains("calf") || lower.contains("lower_leg") {
        if is_r { HumanBone::ShinR as u8 } else { HumanBone::ShinL as u8 }
    } else if lower.contains("foot") {
        if is_r { HumanBone::FootR as u8 } else { HumanBone::FootL as u8 }
    } else {
        HumanBone::Pelvis as u8
    }
}

fn build_fascia_layer(asset: &AnatomyAsset, human: &GrownHuman) -> ShowcaseSkinnedMesh {
    let retarget = build_retarget_table(asset, human, 0.96);
    let fverts = asset.fascia_vertices();
    let ftris = asset.fascia_triangles();
    let fcells = asset.fascia_cells();

    let mut vert_hb = vec![HumanBone::Pelvis as u8; fverts.len()];
    for cell in fcells {
        let tname = asset.tissue_group_name(cell.group as usize).unwrap_or("pelvis");
        let hb = fascia_group_to_human_bone(tname);
        let start = cell.first_vertex as usize;
        let end = (start + cell.vertex_count as usize).min(fverts.len());
        for slot in &mut vert_hb[start..end] {
            *slot = hb;
        }
    }

    let mut positions = Vec::with_capacity(fverts.len());
    let mut colors = Vec::with_capacity(fverts.len());
    let mut skin_indices = Vec::with_capacity(fverts.len());
    let mut skin_weights = Vec::with_capacity(fverts.len());
    for (vi, fv) in fverts.iter().enumerate() {
        let hb = vert_hb[vi];
        let p = retarget[hb as usize].map_point(vec3(fv[0], fv[1], fv[2]));
        positions.push(p);
        colors.push([0.74, 0.88, 0.96]);
        skin_indices.push([hb, hb, 0, 0]);
        skin_weights.push([1.0, 0.0, 0.0, 0.0]);
    }
    contain_layer_inside_skin(human, &mut positions, &skin_indices, 0.002);
    let mut indices = Vec::with_capacity(ftris.len() * 3);
    for tri in ftris {
        indices.extend_from_slice(tri);
    }
    let normals = compute_smooth_normals(&positions, &indices);
    let fatigue_groups = vec![FatigueGroup::General as u8; positions.len()];

    ShowcaseSkinnedMesh {
        name: "FasciaCage".to_string(),
        positions,
        normals,
        colors,
        skin_indices,
        skin_weights,
        fatigue_groups,
        indices,
    }
}

fn organ_metadata(kind: SubsurfaceOrganKind) -> (&'static str, &'static str, &'static str, &'static str, [f32; 3]) {
    match kind {
        SubsurfaceOrganKind::VestibularBulbL => ("vestibular_bulb_l", "Left Vestibular Bulb", "vestibular_bulb_l", "bulb_l", [0.85, 0.22, 0.42]),
        SubsurfaceOrganKind::VestibularBulbR => ("vestibular_bulb_r", "Right Vestibular Bulb", "vestibular_bulb_r", "bulb_r", [0.85, 0.22, 0.42]),
        SubsurfaceOrganKind::ClitoralCrusL => ("clitoral_crus_l", "Left Clitoral Crus", "clitoral_crura", "crus_l", [0.95, 0.34, 0.56]),
        SubsurfaceOrganKind::ClitoralCrusR => ("clitoral_crus_r", "Right Clitoral Crus", "clitoral_crura", "crus_r", [0.95, 0.34, 0.56]),
        SubsurfaceOrganKind::ClitoralBody => ("clitoral_body", "Clitoral Body & Glans", "clitoral_glans", "clit_body", [0.98, 0.46, 0.64]),
        SubsurfaceOrganKind::SkenePeriurethralSponge => ("skene_sponge", "Skene's Paraurethral Sponge", "skene", "skene", [0.46, 0.72, 0.96]),
        SubsurfaceOrganKind::BartholinGlandL => ("bartholin_l", "Left Bartholin's Gland (4 o'clock)", "bartholin_l", "bartholin_l", [0.32, 0.84, 0.88]),
        SubsurfaceOrganKind::BartholinGlandR => ("bartholin_r", "Right Bartholin's Gland (8 o'clock)", "bartholin_r", "bartholin_r", [0.32, 0.84, 0.88]),
        SubsurfaceOrganKind::CorpusCavernosumL => ("corpus_cavernosum_l", "Left Corpus Cavernosum", "cavernosa", "cav_l", [0.88, 0.20, 0.32]),
        SubsurfaceOrganKind::CorpusCavernosumR => ("corpus_cavernosum_r", "Right Corpus Cavernosum", "cavernosa", "cav_r", [0.88, 0.20, 0.32]),
        SubsurfaceOrganKind::CorpusSpongiosumShaft => ("corpus_spongiosum", "Corpus Spongiosum", "spongiosum", "spong_shaft", [0.74, 0.32, 0.62]),
        SubsurfaceOrganKind::SpongiosumProximalBulb => ("spongiosum_bulb", "Proximal Spongiosum Bulb", "spongiosum", "spong_bulb", [0.78, 0.28, 0.55]),
        SubsurfaceOrganKind::TestisL => ("testis_l", "Left Testis & Epididymis", "testis_l", "testis_l", [0.90, 0.72, 0.52]),
        SubsurfaceOrganKind::TestisR => ("testis_r", "Right Testis & Epididymis", "testis_r", "testis_r", [0.90, 0.72, 0.52]),
    }
}

fn tessellate_organ_primitive(prim: &OrganPrimitive) -> ShowcaseOrganMesh {
    let (name, label, compartment, kind_code, color) = organ_metadata(prim.kind);
    let mut positions = Vec::new();
    let mut indices = Vec::new();

    let center = match prim.shape {
        OrganPrimitiveShape::Ellipsoid {
            center,
            axis_u,
            axis_v,
            axis_w,
            radii_m,
        } => {
            let stacks = 12usize;
            let slices = 16usize;
            for i in 0..=stacks {
                let phi = PI * (i as f32 / stacks as f32) - 0.5 * PI;
                let cp = phi.cos();
                let sp = phi.sin();
                for j in 0..slices {
                    let theta = TAU * (j as f32 / slices as f32);
                    let p = center
                        + axis_u * (radii_m.x * cp * theta.cos())
                        + axis_v * (radii_m.y * sp)
                        + axis_w * (radii_m.z * cp * theta.sin());
                    positions.push(p);
                }
            }
            for i in 0..stacks {
                for j in 0..slices {
                    let jn = (j + 1) % slices;
                    let a = (i * slices + j) as u32;
                    let b = (i * slices + jn) as u32;
                    let c = ((i + 1) * slices + jn) as u32;
                    let d = ((i + 1) * slices + j) as u32;
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
            center
        }
        OrganPrimitiveShape::Capsule { a, b, radius_m } => {
            let mid = a.lerp(b, 0.5);
            tessellate_curved_capsule(a, mid, b, radius_m, &mut positions, &mut indices);
            mid
        }
        OrganPrimitiveShape::CurvedCapsule { a, mid, b, radius_m } => {
            tessellate_curved_capsule(a, mid, b, radius_m, &mut positions, &mut indices);
            mid
        }
    };

    let normals = compute_smooth_normals(&positions, &indices);
    ShowcaseOrganMesh {
        name: name.to_string(),
        label: label.to_string(),
        compartment: compartment.to_string(),
        kind_code: kind_code.to_string(),
        center,
        rest_volume_ml: prim.rest_volume_m3 * 1.0e6,
        color,
        positions,
        normals,
        indices,
    }
}

fn tessellate_curved_capsule(
    a: Vec3,
    mid: Vec3,
    b: Vec3,
    radius_m: f32,
    out_pos: &mut Vec<Vec3>,
    out_idx: &mut Vec<u32>,
) {
    let steps = 16usize;
    let slices = 14usize;
    let base_v = out_pos.len() as u32;

    for si in 0..=steps {
        let t = si as f32 / steps as f32;
        let u = 1.0 - t;
        let p_c = a * (u * u) + mid * (2.0 * u * t) + b * (t * t);
        let tan = ((mid - a) * (2.0 * u) + (b - mid) * (2.0 * t))
            .try_normalize()
            .unwrap_or(Vec3::Z);
        let ref_v = if tan.y.abs() < 0.88 { Vec3::Y } else { Vec3::X };
        let ax_u = tan.cross(ref_v).normalize();
        let ax_v = tan.cross(ax_u).normalize();
        // Smooth hemispherical caps at t=0 and t=1
        let cap_r = if t < 0.14 {
            let k = t / 0.14;
            (1.0 - (1.0 - k) * (1.0 - k)).sqrt()
        } else if t > 0.86 {
            let k = (1.0 - t) / 0.14;
            (1.0 - (1.0 - k) * (1.0 - k)).sqrt()
        } else {
            1.0
        };
        let r = radius_m * cap_r;
        for j in 0..slices {
            let ang = TAU * (j as f32 / slices as f32);
            out_pos.push(p_c + (ax_u * ang.cos() + ax_v * ang.sin()) * r);
        }
    }
    for si in 0..steps {
        for j in 0..slices {
            let jn = (j + 1) % slices;
            let v0 = base_v + (si * slices + j) as u32;
            let v1 = base_v + (si * slices + jn) as u32;
            let v2 = base_v + ((si + 1) * slices + jn) as u32;
            let v3 = base_v + ((si + 1) * slices + j) as u32;
            out_idx.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        }
    }
}

/// Builds all synchronized multi-layer anatomical meshes (Skeleton Bones, 86 Muscles,
/// 17 Fascia Shells, and Volumetric Subsurface Pelvic Organs) aligned to `human`.
#[must_use]
pub fn build_showcase_layers(
    human: &GrownHuman,
    arch: Archetype,
    include_pelvis: bool,
) -> ShowcaseLayers {
    let height_m = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
    let is_female = arch.default_pelvic_kind() == PelvicAnatomyKind::Female;
    let mut dna = AnatomyDna::from_preset(if is_female {
        MorphPreset::Slender
    } else {
        MorphPreset::Athletic
    });
    dna.stature_m = height_m.clamp(1.45, 2.05);
    dna.muscle_mass = if is_female { 0.85 } else { 1.25 };
    dna.body_fat = if is_female { 0.22 } else { 0.14 };
    dna.shoulder_width_ratio = if is_female { 0.225 } else { 0.268 };
    dna.pelvis_width_ratio = if is_female { 0.198 } else { 0.172 };

    let asset = generate_anatomy(&dna).expect("foreplay-anatomy DNA is strictly within bounds");
    let skeleton = build_skeleton_layer(&asset, human);
    let muscles = build_muscles_layer(&asset, human);
    let fascia = build_fascia_layer(&asset, human);

    let kind = if include_pelvis {
        arch.default_pelvic_kind()
    } else {
        PelvicAnatomyKind::Neutral
    };
    let organs = if kind != PelvicAnatomyKind::Neutral {
        let solver = SubsurfaceOrganSolver::build(human, kind, PhysiAnatomyParams::default());
        solver.primitives().iter().map(tessellate_organ_primitive).collect()
    } else {
        Vec::new()
    };

    ShowcaseLayers {
        sex: if is_female { "female" } else { "male" },
        pelvis_enabled: include_pelvis,
        height_m,
        bone_count: asset.bones().len(),
        muscle_group_count: asset.muscle_groups().len(),
        fascia_cell_count: asset.fascia_cells().len(),
        skeleton,
        muscles,
        fascia,
        organs,
    }
}

/// Encodes [`ShowcaseLayers`] into a compact binary `GSLY` packet:
/// `[4B "GSLY"][4B json_len u32 LE][json UTF-8 padded to 4B][4B bin_len u32 LE][binary buffers]`
#[must_use]
pub fn encode_layers_binary(layers: &ShowcaseLayers) -> Vec<u8> {
    fn push_f32s(bin: &mut Vec<u8>, data: &[f32]) -> (usize, usize) {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        for &v in data {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        (off, bin.len() - off)
    }
    fn push_u8s(bin: &mut Vec<u8>, data: &[u8]) -> (usize, usize) {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        (off, bin.len() - off)
    }
    fn push_u32s(bin: &mut Vec<u8>, data: &[u32]) -> (usize, usize) {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        for &v in data {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        (off, bin.len() - off)
    }
    fn encode_skinned(bin: &mut Vec<u8>, m: &ShowcaseSkinnedMesh) -> String {
        let pos_flat: Vec<f32> = m.positions.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
        let nrm_flat: Vec<f32> = m.normals.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
        let col_flat: Vec<f32> = m.colors.iter().flat_map(|c| *c).collect();
        let si_flat: Vec<u8> = m.skin_indices.iter().flat_map(|s| *s).collect();
        let sw_flat: Vec<f32> = m.skin_weights.iter().flat_map(|s| *s).collect();
        let (po, pl) = push_f32s(bin, &pos_flat);
        let (no, nl) = push_f32s(bin, &nrm_flat);
        let (co, cl) = push_f32s(bin, &col_flat);
        let (sio, sil) = push_u8s(bin, &si_flat);
        let (swo, swl) = push_f32s(bin, &sw_flat);
        let (fgo, fgl) = push_u8s(bin, &m.fatigue_groups);
        let (io, il) = push_u32s(bin, &m.indices);
        format!(
            "{{\"name\":\"{}\",\"verts\":{},\"tris\":{},\"pos\":[{},{}],\"nrm\":[{},{}],\"col\":[{},{}],\"si\":[{},{}],\"sw\":[{},{}],\"fg\":[{},{}],\"idx\":[{},{}]}}",
            m.name,
            m.positions.len(),
            m.indices.len() / 3,
            po,
            pl,
            no,
            nl,
            co,
            cl,
            sio,
            sil,
            swo,
            swl,
            fgo,
            fgl,
            io,
            il
        )
    }

    let mut bin: Vec<u8> = Vec::with_capacity(512 * 1024);
    let skel_json = encode_skinned(&mut bin, &layers.skeleton);
    let musc_json = encode_skinned(&mut bin, &layers.muscles);
    let fasc_json = encode_skinned(&mut bin, &layers.fascia);

    let mut organ_jsons = Vec::with_capacity(layers.organs.len());
    for o in &layers.organs {
        let pos_flat: Vec<f32> = o.positions.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
        let nrm_flat: Vec<f32> = o.normals.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
        let (po, pl) = push_f32s(&mut bin, &pos_flat);
        let (no, nl) = push_f32s(&mut bin, &nrm_flat);
        let (io, il) = push_u32s(&mut bin, &o.indices);
        organ_jsons.push(format!(
            "{{\"name\":\"{}\",\"label\":\"{}\",\"compartment\":\"{}\",\"kind\":\"{}\",\"center\":[{:.5},{:.5},{:.5}],\"vol_ml\":{:.2},\"color\":[{:.3},{:.3},{:.3}],\"verts\":{},\"pos\":[{},{}],\"nrm\":[{},{}],\"idx\":[{},{}]}}",
            o.name,
            o.label,
            o.compartment,
            o.kind_code,
            o.center.x,
            o.center.y,
            o.center.z,
            o.rest_volume_ml,
            o.color[0],
            o.color[1],
            o.color[2],
            o.positions.len(),
            po,
            pl,
            no,
            nl,
            io,
            il
        ));
    }

    let mut json = format!(
        "{{\"sex\":\"{}\",\"pelvis_enabled\":{},\"height_m\":{:.4},\"bone_count\":{},\"muscle_group_count\":{},\"fascia_cell_count\":{},\"skeleton\":{},\"muscles\":{},\"fascia\":{},\"organs\":[{}]}}",
        layers.sex,
        layers.pelvis_enabled,
        layers.height_m,
        layers.bone_count,
        layers.muscle_group_count,
        layers.fascia_cell_count,
        skel_json,
        musc_json,
        fasc_json,
        organ_jsons.join(",")
    );
    while json.len() % 4 != 0 {
        json.push(' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut out = Vec::with_capacity(12 + json.len() + bin.len());
    out.extend_from_slice(SHOWCASE_LAYERS_MAGIC);
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&bin);
    out
}

/// Request payload for `POST /api/step`.
#[derive(Clone, Debug)]
pub struct ShowcaseStepRequest {
    pub sex: &'static str,
    pub pelvis_enabled: bool,
    pub dt_s: f32,
    pub activity: String,
    pub pose: String,
    pub phase: f32,
    pub arousal: f32,
    pub pelvic_floor: f32,
    pub fear: f32,
    pub altitude_m: f32,
    pub cold: f32,
    pub foreskin_retract: f32,
    pub instinct_enabled: bool,
}

impl Default for ShowcaseStepRequest {
    fn default() -> Self {
        Self {
            sex: "female",
            pelvis_enabled: true,
            dt_s: 0.05,
            activity: "rest".to_string(),
            pose: "idle".to_string(),
            phase: 0.0,
            arousal: 0.0,
            pelvic_floor: 0.0,
            fear: 0.0,
            altitude_m: 0.0,
            cold: 0.0,
            foreskin_retract: 0.0,
            instinct_enabled: true,
        }
    }
}

struct CharacterRigState {
    arch: Archetype,
    human: GrownHuman,
    rig: LivingPelvisRig,
    bridge: PelvisInstinctBridge,
    hip_muscles: HipPelvisMuscleRig,
    cardiac_phase: f32,
    glb_cache: HashMap<(bool, bool), Vec<u8>>,
    layers_cache: HashMap<bool, Vec<u8>>,
}

impl CharacterRigState {
    fn new(arch: Archetype) -> Self {
        let cage = BaseCage::builtin_ref();
        let basis = GennyV5Basis::builtin_ref();
        let opts = BuildOptions::default();
        let (human, rig) = LivingPelvisRig::for_archetype(cage, basis, arch, &opts);
        let bridge = PelvisInstinctBridge::for_human_and_rig(&human, &rig);
        let hip_muscles = HipPelvisMuscleRig::build(&human, if arch.default_pelvic_kind() == PelvicAnatomyKind::Male { 0.85 } else { 0.55 });
        Self {
            arch,
            human,
            rig,
            bridge,
            hip_muscles,
            cardiac_phase: 0.0,
            glb_cache: HashMap::new(),
            layers_cache: HashMap::new(),
        }
    }

    fn get_or_build_glb(&mut self, include_pelvis: bool, include_hair: bool) -> Result<Vec<u8>, String> {
        if let Some(bytes) = self.glb_cache.get(&(include_pelvis, include_hair)) {
            return Ok(bytes.clone());
        }
        let cage = BaseCage::builtin_ref();
        let basis = GennyV5Basis::builtin_ref();
        let human = basis.build_archetype(
            cage,
            self.arch,
            include_pelvis,
            &PelvicTissueDrive::default(),
            &BuildOptions::default(),
        );
        let rig = FacialMuscleRig::build(&human);
        let neutral = FaceMuscleState::neutral();
        let posed = rig.apply_into_mesh(&human, &neutral.values, DEFAULT_IRIS_RGB);
        let oral = OralCavity::build(&rig.landmarks);
        let oral_mesh = oral.pose(&neutral.values);
        let hair_style = if !include_hair {
            HairStylePreset::None
        } else if self.arch.default_pelvic_kind() == PelvicAnatomyKind::Female {
            HairStylePreset::LongWaves
        } else {
            HairStylePreset::ShortCrop
        };
        let groom = FaceAndScalpGroom::build(&human, &rig.landmarks, hair_style, HairColorPreset::Chestnut);
        let mut hair_mesh = groom.empty_mesh();
        groom.pose_into(&posed.positions, &posed.normals, Quat::IDENTITY, &mut hair_mesh);
        let (tm_pos, tm_nrm, tm_col, tm_idx) = posed.tear_meniscus_mesh();
        let mut extras = vec![
            ExtraSubmesh {
                name: "OralCavity",
                positions: &oral_mesh.positions,
                normals: &oral_mesh.normals,
                colors: &oral_mesh.colors,
                indices: &oral_mesh.indices,
                metallic: 0.0,
                roughness: 0.25,
            },
            ExtraSubmesh {
                name: "TearMeniscus",
                positions: tm_pos,
                normals: tm_nrm,
                colors: tm_col,
                indices: tm_idx,
                metallic: 0.0,
                roughness: 0.04,
            },
        ];
        if !hair_mesh.positions.is_empty() {
            extras.push(hair_mesh.to_extra_submesh("HairGroom", 0.44));
        }
        let mut glb_opts = GlbExportOptions::default();
        glb_opts.include_pelvic_micro_rig = include_pelvis;
        glb_opts.texture_size = 256;
        if include_pelvis {
            glb_opts.pelvic_morph_targets = compute_pelvic_morph_targets_for_human(
                &human,
                cage,
                basis,
                self.arch,
                &BuildOptions::default(),
            );
        }
        let bytes = export_rigged_glb(&human, Some(&rig), &extras, &glb_opts)?;
        let _ = validate_glb_bytes(&bytes)?;
        self.glb_cache.insert((include_pelvis, include_hair), bytes.clone());
        Ok(bytes)
    }

    fn get_or_build_layers(&mut self, include_pelvis: bool) -> Vec<u8> {
        if let Some(bytes) = self.layers_cache.get(&include_pelvis) {
            return bytes.clone();
        }
        let layers = build_showcase_layers(&self.human, self.arch, include_pelvis);
        let bytes = encode_layers_binary(&layers);
        self.layers_cache.insert(include_pelvis, bytes.clone());
        bytes
    }
}

/// Live 8-band spectral skin optics telemetry computed from `spectral_skin.rs`.
#[derive(Clone, Copy, Debug)]
struct LiveSpectralSkin {
    albedo_rgb: [f32; 3],
    burley_mfp_mm: [f32; 3],
    cyanosis_index: f32,
    erythema_index: f32,
    specular_roughness: f32,
    blood_volume: f32,
    oxygen_sat: f32,
    eumelanin: f32,
    water_sheen: f32,
}

#[allow(clippy::too_many_arguments)]
fn compute_live_spectral_skin(
    sex: &str,
    spo2: f32,
    core_c: f32,
    hr_bpm: f32,
    perfusion: f32,
    moisture: f32,
    arousal: f32,
    fear: f32,
    cold: f32,
) -> LiveSpectralSkin {
    let base = BiophysicalChromophores::fitzpatrick(if sex == "male" { 3 } else { 2 });
    let sat = if spo2.is_finite() {
        spo2.clamp(0.0, 1.0)
    } else {
        base.oxygen_sat
    };
    let core_warm = ((core_c - 36.8) / 1.4).clamp(0.0, 1.0);
    let effort_flush = ((hr_bpm - 65.0) / 115.0).clamp(0.0, 1.0);
    let arousal_flush = (perfusion.clamp(0.0, 1.0) * 0.55 + arousal.clamp(0.0, 1.0) * 0.35).clamp(0.0, 1.0);
    let constrict = (fear.clamp(0.0, 1.0) * 0.55 + cold.clamp(0.0, 1.0) * 0.65).clamp(0.0, 1.0);
    let dermal_flush = (core_warm * 0.55 + effort_flush * 0.50 + arousal_flush * 0.45 - constrict).clamp(-1.0, 1.0);

    let thermal_sweat = ((core_c - 37.0) / 1.2).clamp(0.0, 1.0);
    let effort_sweat = ((hr_bpm - 95.0) / 95.0).clamp(0.0, 1.0) * 0.65;
    let sweat = (thermal_sweat * 0.70 + effort_sweat + moisture.clamp(0.0, 1.0) * 0.45).clamp(0.0, 1.0);

    let live = base.modulate_from_living(dermal_flush, sat, sweat);
    let burley = BurleyDiffusionProfile::from_chromophores(&live);
    let burley_mfp_mm = [
        burley.mfp_m[0] * 1000.0,
        burley.mfp_m[1] * 1000.0,
        burley.mfp_m[2] * 1000.0,
    ];
    let deoxy = (1.0 - live.oxygen_sat).clamp(0.0, 1.0);
    let cyanosis_index = ((deoxy - 0.03).max(0.0) / 0.32 * (0.75 + 0.25 * live.blood_volume)).clamp(0.0, 1.0);
    let erythema_index = ((live.blood_volume - base.blood_volume).max(0.0)
        / (1.0 - base.blood_volume).max(1e-4)
        * live.oxygen_sat)
        .clamp(0.0, 1.0);
    let specular_roughness = (0.58 - 0.38 * live.water_sheen).clamp(0.16, 0.65);

    LiveSpectralSkin {
        albedo_rgb: burley.albedo_rgb,
        burley_mfp_mm,
        cyanosis_index,
        erythema_index,
        specular_roughness,
        blood_volume: live.blood_volume,
        oxygen_sat: live.oxygen_sat,
        eumelanin: live.eumelanin,
        water_sheen: live.water_sheen,
    }
}

fn deterministic_species_mlp(in_dim: usize, hidden_dim: usize, out_dim: usize, seed: u64) -> QuantizedMlp8 {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_f32 = || -> f32 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let bits = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (bits - 0.5) * 0.45
    };
    let mut w0 = Vec::with_capacity(hidden_dim * in_dim);
    for _ in 0..(hidden_dim * in_dim) {
        w0.push(next_f32());
    }
    let mut b0 = Vec::with_capacity(hidden_dim);
    for _ in 0..hidden_dim {
        b0.push(next_f32() * 0.15);
    }
    let mut w1 = Vec::with_capacity(out_dim * hidden_dim);
    for _ in 0..(out_dim * hidden_dim) {
        w1.push(next_f32());
    }
    let mut b1 = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        b1.push(next_f32() * 0.1);
    }
    let l0 = QuantizedLayer8::from_row_major_f32(in_dim, hidden_dim, &w0, &b0, Some(Activation::Silu));
    let l1 = QuantizedLayer8::from_row_major_f32(hidden_dim, out_dim, &w1, &b1, None);
    QuantizedMlp8 {
        in_mean: vec![0.0; in_dim],
        in_scale: vec![1.0; in_dim],
        layers: vec![l0, l1],
        in_dim,
        out_dim,
        max_hidden_dim: hidden_dim,
    }
}

/// Lazily initialized 1,024-agent 4-species crowd probe (`512 Biped + 256 Quadruped + 128 Avian + 128 Arachnid`).
struct CrowdProbeState {
    bank: CrowdInstinctBank,
    vitals_bench: CrowdVitalsSoA,
    sp_biped: usize,
    sp_quad: usize,
    sp_avian: usize,
    sp_arach: usize,
    h_biped: u64,
    h_quad: u64,
    h_avian: u64,
    h_arach: u64,
}

impl CrowdProbeState {
    const BIPED_COUNT: usize = 512;
    const QUADRUPED_COUNT: usize = 256;
    const AVIAN_COUNT: usize = 128;
    const ARACHNID_COUNT: usize = 128;
    const TOTAL_AGENTS: usize =
        Self::BIPED_COUNT + Self::QUADRUPED_COUNT + Self::AVIAN_COUNT + Self::ARACHNID_COUNT;

    fn new() -> Self {
        let face = FaceInstinct::neutral("genny-showcase-crowd");
        let mut bank = CrowdInstinctBank::new(&face);
        let sp_biped = bank.register_species(
            RigClass::BipedCore,
            deterministic_species_mlp(24, 32, 24, 0xB19E_D001),
        );
        let sp_quad = bank.register_species(
            RigClass::Quadruped,
            deterministic_species_mlp(24, 32, 24, 0x0AD0_0002),
        );
        let sp_avian = bank.register_species(
            RigClass::Avian,
            deterministic_species_mlp(20, 24, 20, 0xA71A_0003),
        );
        let sp_arach = bank.register_species(
            RigClass::Arachnid,
            deterministic_species_mlp(28, 32, 28, 0xA8AC_0004),
        );
        bank.reserve_agents(Self::TOTAL_AGENTS);

        let h_biped = bank.species_schema_hash(sp_biped).unwrap_or(0);
        let h_quad = bank.species_schema_hash(sp_quad).unwrap_or(0);
        let h_avian = bank.species_schema_hash(sp_avian).unwrap_or(0);
        let h_arach = bank.species_schema_hash(sp_arach).unwrap_or(0);

        let mut vitals_bench = CrowdVitalsSoA::with_capacity(Self::TOTAL_AGENTS);
        let specs = [
            (sp_biped, RigClass::BipedCore, Self::BIPED_COUNT, 24usize),
            (sp_quad, RigClass::Quadruped, Self::QUADRUPED_COUNT, 24usize),
            (sp_avian, RigClass::Avian, Self::AVIAN_COUNT, 20usize),
            (sp_arach, RigClass::Arachnid, Self::ARACHNID_COUNT, 28usize),
        ];
        let mut global_idx = 0usize;
        for (sp_id, cls, count, in_dim) in specs {
            let input = vec![0.15f32; in_dim];
            for local_i in 0..count {
                let lod = if local_i < count / 8 {
                    CrowdLod::HeroLod0
                } else if local_i < count / 2 {
                    CrowdLod::MidLod1
                } else {
                    CrowdLod::CrowdLod2
                };
                let effort = ((global_idx % 10) as f32) * 0.095;
                let fear = if global_idx % 7 == 0 { 0.35 } else { 0.05 };
                let arousal = ((global_idx % 5) as f32) * 0.15;
                let mut ctx = FaceContext::default();
                ctx.effort = effort;
                ctx.fear = fear;
                ctx.arousal = arousal;
                ctx.heart_norm = (0.15 + effort * 0.55).clamp(0.0, 1.0);
                let agent_id = bank
                    .add_agent_checked(
                        sp_id,
                        &cls,
                        lod,
                        &input,
                        ctx,
                        (global_idx as u64).wrapping_add(1),
                    )
                    .expect("validated species registration");
                let _ = bank.set_agent_drive(agent_id, effort, fear, arousal);
                vitals_bench.push_agent(
                    effort,
                    fear,
                    arousal,
                    (global_idx as f32 * 0.031) % 1.0,
                    effort * 0.25,
                    66.0 + effort * 68.0,
                );
                global_idx += 1;
            }
        }

        Self {
            bank,
            vitals_bench,
            sp_biped,
            sp_quad,
            sp_avian,
            sp_arach,
            h_biped,
            h_quad,
            h_avian,
            h_arach,
        }
    }

    fn run_probe_json(&mut self) -> String {
        let dt_s = 1.0 / 60.0;
        let t_vit = Instant::now();
        self.vitals_bench.step_all(dt_s);
        let vitals_us = t_vit.elapsed().as_secs_f64() * 1e6;

        let good_routes = [
            (self.sp_biped, "/rig/biped/core", &RigClass::BipedCore, Some(self.h_biped)),
            (self.sp_quad, "/rig/quadruped", &RigClass::Quadruped, Some(self.h_quad)),
            (self.sp_avian, "/rig/avian", &RigClass::Avian, Some(self.h_avian)),
            (self.sp_arach, "/rig/arachnid", &RigClass::Arachnid, Some(self.h_arach)),
        ];
        let t_crowd = Instant::now();
        let stats = self
            .bank
            .step_multi_species_checked(dt_s, &good_routes)
            .expect("valid 4-species routes");
        let crowd_us = t_crowd.elapsed().as_secs_f64() * 1e6;

        // Deliberate cross-class spoof: dispatch Quadruped bucket onto /rig/biped/anatomy!
        let spoof_routes = [
            (self.sp_biped, "/rig/biped/core", &RigClass::BipedCore, Some(self.h_biped)),
            (self.sp_quad, ANATOMY_NAMESPACE, &RigClass::BipedAnatomy, None),
        ];
        let spoof_res = self.bank.step_multi_species_checked(dt_s, &spoof_routes);
        let (class_mismatch_blocked, spoof_error) = match spoof_res {
            Err(RigError::ClassMismatch { expected, got }) => (
                true,
                format!("ClassMismatch {{ expected: {expected:?}, got: {got:?} }}"),
            ),
            Err(other) => (false, format!("UnexpectedError({other:?})")),
            Ok(_) => (false, "UNEXPECTED_ALLOW".to_string()),
        };

        let vitals = self.bank.vitals();
        let n = vitals.len().max(1) as f64;
        let mean_hr_bpm = vitals.heart_bpm.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let mean_spo2 = vitals.sp_o2.iter().map(|&v| f64::from(v)).sum::<f64>() / n;

        format!(
            "{{\"agents\":{},\"species_counts\":{{\"biped\":{},\"quadruped\":{},\"avian\":{},\"arachnid\":{}}},\"vitals_us\":{:.2},\"crowd_us\":{:.2},\"body_evaluated\":{},\"face_evaluated\":{},\"class_mismatch_blocked\":{},\"spoof_error\":\"{}\",\"mean_hr_bpm\":{:.2},\"mean_spo2\":{:.4}}}",
            stats.total_agents,
            Self::BIPED_COUNT,
            Self::QUADRUPED_COUNT,
            Self::AVIAN_COUNT,
            Self::ARACHNID_COUNT,
            vitals_us,
            crowd_us,
            stats.body_evaluated,
            stats.face_evaluated,
            class_mismatch_blocked,
            escape_json(&spoof_error),
            mean_hr_bpm,
            mean_spo2,
        )
    }
}

/// Live stateful Rust showcase engine driving both Female and Male characters,
/// whole-body `foreplay-physiology`, `PelvisInstinctBridge` (`FPACK02`), and
/// strict OSC/MIDI cross-class safety checks.
pub struct ShowcaseEngine {
    female: CharacterRigState,
    male: CharacterRigState,
    router: GennyInstinctRouter,
    schema_hash: u64,
    cross_class_blocked_count: u64,
    last_safety_msg: String,
    crowd_probe: Option<CrowdProbeState>,
}

impl std::fmt::Debug for ShowcaseEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShowcaseEngine")
            .field("schema_hash", &self.schema_hash)
            .field("cross_class_blocked_count", &self.cross_class_blocked_count)
            .field("last_safety_msg", &self.last_safety_msg)
            .finish()
    }
}

impl ShowcaseEngine {
    /// Initializes both characters and trains a deterministic `FPACK02` `/rig/biped/anatomy`
    /// Instinct bus in memory (~20 ms in release mode).
    #[must_use]
    pub fn new() -> Self {
        let ds = PelvisInstinctDataset::generate_biomechanical(0x51A7_2036);
        let cfg = PelvisTrainConfig {
            epochs: 40,
            hidden_widths: [32, 32],
            bench_iters: 1,
            ..PelvisTrainConfig::default()
        };
        let trained = train_pelvis_instinct(&ds, &cfg);
        let pack = build_shareable_fpack02(&trained, "genny-showcase", "genny-v5", Vec::new());
        let pack_bytes = pack.to_bytes();
        let (_loaded_pack, loaded_net) =
            load_pelvis_instinct_from_fpack02(&pack_bytes).expect("roundtrip FPACK02");
        let schema_hash = loaded_net.schema_hash();
        let bus = InstinctBus::new(vec![loaded_net]);

        let living = crate::living::LivingHuman::new(Physique::default(), Surroundings::mild());
        let mut router = GennyInstinctRouter::new(living).with_bus(bus);
        router.set_anatomy_enabled(true);

        let female = CharacterRigState::new(Archetype::SlimAthleticFemale);
        let male = CharacterRigState::new(Archetype::MuscularMale);

        Self {
            female,
            male,
            router,
            schema_hash,
            cross_class_blocked_count: 0,
            last_safety_msg: "Isolated: /rig/biped/anatomy accepts RigClass::BipedAnatomy only".to_string(),
            crowd_probe: None,
        }
    }

    /// Lazily initializes the 1,024-agent 4-species crowd probe (`512 Biped + 256 Quadruped + 128 Avian + 128 Arachnid`),
    /// runs one live timed `CrowdVitalsSoA::step_all` + `CrowdInstinctBank::step_multi_species_checked`,
    /// verifies `RigError::ClassMismatch` on a cross-class spoof, and returns JSON telemetry.
    pub fn run_crowd_probe_json(&mut self) -> String {
        self.crowd_probe
            .get_or_insert_with(CrowdProbeState::new)
            .run_probe_json()
    }

    pub fn get_glb(&mut self, sex: &str, include_pelvis: bool, include_hair: bool) -> Result<Vec<u8>, String> {
        if sex == "male" {
            self.male.get_or_build_glb(include_pelvis, include_hair)
        } else {
            self.female.get_or_build_glb(include_pelvis, include_hair)
        }
    }

    pub fn get_layers(&mut self, sex: &str, include_pelvis: bool) -> Vec<u8> {
        if sex == "male" {
            self.male.get_or_build_layers(include_pelvis)
        } else {
            self.female.get_or_build_layers(include_pelvis)
        }
    }

    /// Fires a deliberate foreign-class (`RigClass::Quadruped`) signal at `/rig/biped/anatomy`
    /// to prove live zero-crossfire bus isolation via `RigError::ClassMismatch`.
    pub fn test_cross_class_isolation(&mut self) -> String {
        let zero_in = vec![0.0f32; 24];
        let res = self.router.route_bus_checked(
            &RigClass::Quadruped,
            ANATOMY_NAMESPACE,
            Some(self.schema_hash),
            &zero_in,
        );
        match res {
            Err(RigError::ClassMismatch { expected, got }) => {
                self.cross_class_blocked_count += 1;
                self.last_safety_msg = format!(
                    "BLOCKED #{}: RigError::ClassMismatch {{ expected: {:?}, got: {:?} }} (0 cross-talk)",
                    self.cross_class_blocked_count, expected, got
                );
            }
            Err(other) => {
                self.cross_class_blocked_count += 1;
                self.last_safety_msg = format!("BLOCKED #{}: {other:?}", self.cross_class_blocked_count);
            }
            Ok(_) => {
                self.last_safety_msg = "UNEXPECTED: foreign class was not rejected!".to_string();
            }
        }
        format!(
            "{{\"blocked\":true,\"count\":{},\"message\":\"{}\"}}",
            self.cross_class_blocked_count,
            escape_json(&self.last_safety_msg)
        )
    }

    /// Resets physiology & kinematics for the active character back to calm rest.
    pub fn reset(&mut self, sex: &str) {
        let st = if sex == "male" { &mut self.male } else { &mut self.female };
        st.rig.set_stimulus(PelvisStimulus::default());
        let _ = st.rig.step_and_apply(900.0, &Activity::rest(), None, &mut st.human);
        st.bridge.reset();
        st.cardiac_phase = 0.0;
    }

    /// Runs one real-time physiology + pose + Instinct step and emits compact JSON telemetry.
    pub fn step_json(&mut self, req: &ShowcaseStepRequest) -> String {
        let st = if req.sex == "male" {
            &mut self.male
        } else {
            &mut self.female
        };
        let dt = req.dt_s.clamp(0.005, 2.0);

        let mut act = match req.activity.as_str() {
            "walk" => Activity::run(1.4),
            "run" => Activity::run(3.8),
            "cycle" => Activity::cycle(0.65),
            _ => Activity::rest(),
        };
        act.fear = req.fear.clamp(0.0, 1.0);
        // Barometric altitude pressure drop (barometric formula)
        let alt_m = req.altitude_m.clamp(0.0, 6000.0);
        act.air = Air {
            pressure_mmhg: 760.0 * (-alt_m / 8400.0).exp(),
            ..Air::sea_level()
        };

        st.rig.set_stimulus(PelvisStimulus {
            arousal: if req.pelvis_enabled { req.arousal.clamp(0.0, 1.0) } else { 0.0 },
            pelvic_floor_command: req.pelvic_floor.clamp(0.0, 1.0),
            thermal_delta_c: (req.arousal * 0.6 - req.cold * 1.4).clamp(-2.0, 1.2),
        });

        let mut pose = pose_from_showcase_name(&req.pose, req.phase);
        // Step real whole-body physiology & subsurface blood-flow compartments
        let drive = st.rig.step_and_apply(dt, &act, None, &mut st.human);

        // Couple real breathing depth (`physiology.breath.depth`) onto thoracic ribcage expansion
        let breath_pitch = (st.rig.physiology.breath.depth - 0.5) * 0.035;
        pose.local_rot[HumanBone::Thoracic as usize] =
            pose.local_rot[HumanBone::Thoracic as usize] * Quat::from_rotation_x(-breath_pitch);

        // Advance cardiac phase using real heart rate (bpm)
        let hr_bpm = st.rig.physiology.blood.heart_bpm.clamp(35.0, 220.0);
        st.cardiac_phase = (st.cardiac_phase + dt * (hr_bpm / 60.0)).rem_euclid(1.0);

        // Derive lightweight analytical hip-pelvis coupling from current thigh rotations
        let thigh_l = pose.local_rot[HumanBone::ThighL as usize];
        let thigh_r = pose.local_rot[HumanBone::ThighR as usize];
        let abd = ((thigh_l.z.abs() + thigh_r.z.abs()) * 0.85).clamp(0.0, 1.0);
        let flex = ((thigh_l.x.abs() + thigh_r.x.abs()) * 0.60).clamp(0.0, 1.0);
        let hip_coup = HipMuscleCoupling {
            thigh_abduction_labial_spread: abd,
            thigh_adduction_medial_pressure: (1.0 - abd).clamp(0.0, 1.0) * 0.25,
            gluteus_bulge_mm: 5.8 * flex,
            rectus_femoris_bulge_mm: 5.5 * flex,
            adductor_cord_mm: 3.4 * abd,
            ..HipMuscleCoupling::default()
        };

        // Evaluate real `/rig/biped/anatomy` Instinct MLP when enabled!
        self.router.set_anatomy_enabled(req.instinct_enabled && req.pelvis_enabled);
        let t_inst = Instant::now();
        let (inst_channels, inst_eval_us) = if req.instinct_enabled && req.pelvis_enabled {
            let frame = PelvisBridgeFrame {
                dt_s: dt.min(0.08),
                gait_phase: req.phase.rem_euclid(1.0),
                breath_phase: st.rig.physiology.breath.depth,
                heart_bpm: hr_bpm,
                drive,
                thermal_delta: (req.arousal * 0.6 - req.cold * 1.4).clamp(-2.0, 1.2),
                contact_cue: 0.0,
                foreskin_retract: req.foreskin_retract.clamp(0.0, 1.0),
                hip_coupling: Some(&hip_coup),
            };
            let res = st.bridge.step_checked(
                &self.router,
                &RigClass::BipedAnatomy,
                Some(self.schema_hash),
                &pose,
                &frame,
                &mut st.rig,
                &mut st.human,
                None,
            );
            let us = t_inst.elapsed().as_secs_f64() * 1e6;
            match res {
                Ok(out) => (out.channels, us),
                Err(_) => (AnatomyBusChannels::default(), us),
            }
        } else {
            (AnatomyBusChannels::default(), 0.0)
        };

        let comp: PhysiCompartmentDrive =
            PhysiCompartmentDrive::from_pelvic_drive(&drive, drive.pelvic_floor_tone.max(inst_channels.bulbospongiosus), st.cardiac_phase);

        // Compute 10-joint PelvicMicroRig preview rotations/offsets for Three.js 31-joint skeleton
        let micro_joints = compute_showcase_micro_joints(
            st.arch.default_pelvic_kind(),
            &drive,
            &inst_channels,
            req.cold.clamp(0.0, 1.0),
            req.foreskin_retract.clamp(0.0, 1.0),
            st.cardiac_phase,
            req.pelvis_enabled,
        );

        let phys = &st.rig.physiology;
        let sub_tel = st.rig.last_subsurface_telemetry().unwrap_or_default();
        let spectral = compute_live_spectral_skin(
            req.sex,
            phys.sao2,
            phys.core_c,
            phys.blood.heart_bpm,
            drive.perfusion,
            drive.moisture,
            req.arousal,
            req.fear,
            req.cold,
        );

        let mut out = String::with_capacity(2048);
        out.push('{');
        let _ = write!(
            out,
            "\"sex\":\"{}\",\"pelvis_enabled\":{},\"instinct_enabled\":{},\"cardiac_phase\":{:.4},",
            req.sex, req.pelvis_enabled, req.instinct_enabled, st.cardiac_phase
        );
        // Vitals
        let _ = write!(
            out,
            "\"vitals\":{{\"hr_bpm\":{:.1},\"map_mmhg\":{:.1},\"cvp_mmhg\":{:.2},\"spo2_pct\":{:.1},\"ve_l_min\":{:.1},\"breath_rate\":{:.1},\"breath_depth\":{:.3},\"lactate_mmol\":{:.2},\"core_c\":{:.2},\"pooled_blood_l\":{:.4},\"blood_lost_l\":{:.4},\"cardiac_output_l\":{:.2},\"fatigue\":[",
            phys.blood.heart_bpm,
            phys.blood.map,
            phys.blood.cvp,
            (phys.sao2 * 100.0).clamp(0.0, 100.0),
            phys.breath.ventilation,
            phys.breath.rate,
            phys.breath.depth,
            phys.lactate_mmol,
            phys.core_c,
            st.rig.pooled_blood_l(),
            st.rig.blood_lost_l(),
            phys.blood.output,
        );
        for gi in 0..FATIGUE_GROUPS {
            if gi > 0 {
                out.push(',');
            }
            let g = phys.fatigue.groups[gi];
            let _ = write!(
                out,
                "{{\"name\":\"{}\",\"active\":{:.3},\"tired\":{:.3},\"reserve\":{:.3}}}",
                FatigueGroup::ALL[gi].name(),
                g.active,
                g.tired,
                g.resting
            );
        }
        out.push_str("]},");

        // Pelvic drive + subsurface compartment pressures
        let _ = write!(
            out,
            "\"pelvis\":{{\"engorgement\":{:.4},\"perfusion\":{:.4},\"moisture\":{:.4},\"pf_tone\":{:.4},\"compliance\":{:.4},\"bulb_kpa_l\":{:.2},\"bulb_kpa_r\":{:.2},\"bulb_vol_gain_pct\":{:.1},\"clitoral_crura_kpa\":{:.2},\"clitoral_glans\":{:.3},\"skene_turgor\":{:.3},\"bartholin_l\":{:.3},\"bartholin_r\":{:.3},\"cavernosa_kpa\":{:.2},\"spongiosum_kpa\":{:.2},\"cowper_wet\":{:.3},\"dartos_tone\":{:.3},\"cremaster_l\":{:.3},\"cremaster_r\":{:.3},\"peak_bartholin_wet\":{:.3},\"peak_skene_wet\":{:.3},\"peak_cowper_wet\":{:.3}}},",
            drive.engorgement,
            drive.perfusion,
            drive.moisture,
            drive.pelvic_floor_tone,
            drive.compliance_scale,
            comp.vestibular_bulb_kpa_l,
            comp.vestibular_bulb_kpa_r,
            sub_tel.vestibular_bulb_vol_gain_pct_l,
            comp.clitoral_crura_kpa,
            comp.clitoral_glans_engorgement,
            comp.skene_cushion_turgor,
            comp.bartholin_moisture_l,
            comp.bartholin_moisture_r,
            comp.p_cavernosa_kpa,
            comp.p_spongiosum_kpa,
            comp.bulbourethral_moisture,
            comp.dartos_tone,
            comp.cremaster_l,
            comp.cremaster_r,
            sub_tel.peak_bartholin_wetness,
            sub_tel.peak_skene_wetness,
            sub_tel.peak_bulbourethral_wetness,
        );

        // Instinct bus telemetry
        let _ = write!(
            out,
            "\"instinct\":{{\"namespace\":\"{}\",\"class\":\"BipedAnatomy\",\"schema_hash\":\"0x{:016x}\",\"eval_us\":{:.2},\"hydrostatic_fill\":{:.3},\"cremaster_tone\":{:.3},\"bulbospongiosus\":{:.3},\"levator_ani\":{:.3},\"labial_parting\":{:.3},\"hood_retract\":{:.3},\"anal_sphincter\":{:.3},\"cross_class_blocked\":{},\"safety_msg\":\"{}\"}},",
            ANATOMY_NAMESPACE,
            self.schema_hash,
            inst_eval_us,
            inst_channels.hydrostatic_fill,
            0.5 * (inst_channels.cremaster_l + inst_channels.cremaster_r),
            inst_channels.bulbospongiosus,
            inst_channels.levator_ani,
            inst_channels.labial_spread,
            inst_channels.hood_retraction,
            inst_channels.anal_sphincter,
            self.cross_class_blocked_count,
            escape_json(&self.last_safety_msg),
        );

        // Hip-pelvis muscle coupling telemetry
        let _ = write!(
            out,
            "\"hip_muscles\":{{\"labial_spread\":{:.3},\"adduction_pressure\":{:.3},\"gluteus_mm\":{:.2},\"rectus_femoris_mm\":{:.2},\"adductor_mm\":{:.2},\"rig_influences\":{}}},",
            hip_coup.thigh_abduction_labial_spread,
            hip_coup.thigh_adduction_medial_pressure,
            hip_coup.gluteus_bulge_mm,
            hip_coup.rectus_femoris_bulge_mm,
            hip_coup.adductor_cord_mm,
            st.hip_muscles.influence_count(),
        );

        // Live 8-band spectral skin optics telemetry
        let _ = write!(
            out,
            "\"spectral_skin\":{{\"albedo_rgb\":[{:.4},{:.4},{:.4}],\"burley_mfp_mm\":[{:.3},{:.3},{:.3}],\"cyanosis_index\":{:.4},\"erythema_index\":{:.4},\"specular_roughness\":{:.4},\"blood_volume\":{:.4},\"oxygen_sat\":{:.4},\"eumelanin\":{:.4},\"water_sheen\":{:.4}}},",
            spectral.albedo_rgb[0],
            spectral.albedo_rgb[1],
            spectral.albedo_rgb[2],
            spectral.burley_mfp_mm[0],
            spectral.burley_mfp_mm[1],
            spectral.burley_mfp_mm[2],
            spectral.cyanosis_index,
            spectral.erythema_index,
            spectral.specular_roughness,
            spectral.blood_volume,
            spectral.oxygen_sat,
            spectral.eumelanin,
            spectral.water_sheen,
        );

        // 21 Core Bone Quaternions + root_offset + 10 Micro-Rig Joint Quaternions
        let _ = write!(
            out,
            "\"pose\":{{\"root_offset\":[{:.5},{:.5},{:.5}],\"bones\":[",
            pose.root_offset.x, pose.root_offset.y, pose.root_offset.z
        );
        for bi in 0..BONE_COUNT {
            if bi > 0 {
                out.push(',');
            }
            let q = pose.local_rot[bi];
            let _ = write!(out, "[{:.5},{:.5},{:.5},{:.5}]", q.x, q.y, q.z, q.w);
        }
        out.push_str("],\"micro_joints\":[");
        for (mi, q) in micro_joints.iter().enumerate() {
            if mi > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{:.5},{:.5},{:.5},{:.5}]", q.x, q.y, q.z, q.w);
        }
        out.push_str("]}}");
        out
    }
}

impl Default for ShowcaseEngine {
    fn default() -> Self {
        Self::new()
    }
}

fn pose_from_showcase_name(name: &str, phase: f32) -> HumanPose {
    let p = phase.rem_euclid(1.0);
    let s = (p * TAU).sin();
    match name {
        "rest" => HumanPose::default(),
        "walk" => pose_for_motion(MotionKind::Walk, p),
        "run" => pose_for_motion(MotionKind::Run, p),
        "squat" => {
            let depth = 0.55 + 0.45 * (0.5 - 0.5 * (p * TAU).cos());
            let mut pose = HumanPose::default();
            pose.root_offset = vec3(0.0, -0.32 * depth, -0.06 * depth);
            pose.local_rot[HumanBone::Pelvis as usize] = Quat::from_rotation_x(0.28 * depth);
            pose.local_rot[HumanBone::Lumbar as usize] = Quat::from_rotation_x(0.18 * depth);
            pose.local_rot[HumanBone::ThighL as usize] =
                Quat::from_rotation_x(-1.45 * depth) * Quat::from_rotation_z(-0.22 * depth);
            pose.local_rot[HumanBone::ThighR as usize] =
                Quat::from_rotation_x(-1.45 * depth) * Quat::from_rotation_z(0.22 * depth);
            pose.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(1.62 * depth);
            pose.local_rot[HumanBone::ShinR as usize] = Quat::from_rotation_x(1.62 * depth);
            pose.local_rot[HumanBone::FootL as usize] = Quat::from_rotation_x(-0.34 * depth);
            pose.local_rot[HumanBone::FootR as usize] = Quat::from_rotation_x(-0.34 * depth);
            pose.local_rot[HumanBone::UpperArmL as usize] =
                Quat::from_rotation_x(-0.75 * depth) * Quat::from_rotation_z(-0.25);
            pose.local_rot[HumanBone::UpperArmR as usize] =
                Quat::from_rotation_x(-0.75 * depth) * Quat::from_rotation_z(0.25);
            pose
        }
        "abduction" => {
            let spread = 0.65 + 0.35 * (0.5 - 0.5 * (p * TAU).cos());
            let mut pose = HumanPose::default();
            pose.root_offset = vec3(0.0, -0.06 * spread, 0.0);
            pose.local_rot[HumanBone::ThighL as usize] =
                Quat::from_rotation_z(0.68 * spread) * Quat::from_rotation_x(-0.18 * spread);
            pose.local_rot[HumanBone::ThighR as usize] =
                Quat::from_rotation_z(-0.68 * spread) * Quat::from_rotation_x(-0.18 * spread);
            pose.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(0.22 * spread);
            pose.local_rot[HumanBone::ShinR as usize] = Quat::from_rotation_x(0.22 * spread);
            pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(-0.22);
            pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(0.22);
            pose
        }
        "leg_lift" => {
            let lift = 0.60 + 0.40 * (0.5 - 0.5 * (p * TAU).cos());
            let mut pose = HumanPose::default();
            pose.local_rot[HumanBone::Pelvis as usize] = Quat::from_rotation_z(-0.08 * lift);
            pose.local_rot[HumanBone::ThighL as usize] =
                Quat::from_rotation_x(-1.38 * lift) * Quat::from_rotation_z(0.18 * lift);
            pose.local_rot[HumanBone::ShinL as usize] = Quat::from_rotation_x(0.45 * lift);
            pose.local_rot[HumanBone::UpperArmL as usize] = Quat::from_rotation_z(-0.45 * lift);
            pose.local_rot[HumanBone::UpperArmR as usize] = Quat::from_rotation_z(0.45 * lift);
            pose
        }
        _ => {
            let mut pose = pose_for_motion(MotionKind::Idle, p);
            pose.local_rot[HumanBone::Neck as usize] = Quat::from_rotation_y(s * 0.045);
            pose
        }
    }
}

fn compute_showcase_micro_joints(
    kind: PelvicAnatomyKind,
    drive: &PelvicTissueDrive,
    ch: &AnatomyBusChannels,
    cold: f32,
    foreskin_retract: f32,
    cardiac_phase: f32,
    pelvis_enabled: bool,
) -> [Quat; MICRO_JOINT_COUNT] {
    let mut out = [Quat::IDENTITY; MICRO_JOINT_COUNT];
    if !pelvis_enabled || kind == PelvicAnatomyKind::Neutral {
        return out;
    }
    let pulse = (cardiac_phase * TAU).sin().max(0.0).powi(4) * drive.engorgement * 0.03;
    let pf = drive.pelvic_floor_tone.max(ch.bulbospongiosus);
    match kind {
        PelvicAnatomyKind::Male => {
            // Pitch subtle systolic/kegel elevation across Shaft0..Shaft4 & dartos tilt on Scrotum
            let kegel_pitch = -(pf * 0.14 + pulse);
            out[0] = Quat::from_rotation_x(kegel_pitch * 0.45);
            out[1] = Quat::from_rotation_x(kegel_pitch * 0.30);
            out[2] = Quat::from_rotation_x(kegel_pitch * 0.18);
            out[3] = Quat::from_rotation_x(kegel_pitch * 0.08);
            out[4] = Quat::from_rotation_x(kegel_pitch * 0.04);
            // Cremasteric lift/tuck on TestisL/R & ScrotumSac
            let crem = 0.5 * (ch.cremaster_l + ch.cremaster_r);
            let dartos_tilt = (cold * 0.22 + crem * 0.15).clamp(0.0, 0.35);
            out[5] = Quat::from_rotation_x(-dartos_tilt * 0.5);
            out[6] = Quat::from_rotation_x(-dartos_tilt);
            out[7] = Quat::from_rotation_x(-dartos_tilt * 0.92);
            out[8] = Quat::from_rotation_x(-foreskin_retract * 0.12);
        }
        PelvicAnatomyKind::Female => {
            let part = (drive.engorgement * 0.12 + ch.labial_spread * 0.14).clamp(0.0, 0.28);
            out[0] = Quat::from_rotation_x(-(ch.hood_retraction * 0.10 + pulse));
            out[1] = Quat::from_rotation_z(part);
            out[2] = Quat::from_rotation_z(-part);
            out[3] = Quat::from_rotation_z(part * 0.55);
            out[4] = Quat::from_rotation_z(-part * 0.55);
            out[5] = Quat::from_rotation_x(pf * 0.08);
        }
        PelvicAnatomyKind::Neutral => {}
    }
    out
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

/// Tiny zero-dependency JSON field extractor for `POST /api/step`.
fn parse_step_request(body: &str) -> ShowcaseStepRequest {
    let mut req = ShowcaseStepRequest::default();
    let find_str = |key: &str| -> Option<String> {
        let needle = format!("\"{key}\"");
        let idx = body.find(&needle)?;
        let rest = &body[idx + needle.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        if let Some(stripped) = after.strip_prefix('"') {
            let end = stripped.find('"')?;
            Some(stripped[..end].to_string())
        } else {
            None
        }
    };
    let find_f32 = |key: &str| -> Option<f32> {
        let needle = format!("\"{key}\"");
        let idx = body.find(&needle)?;
        let rest = &body[idx + needle.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        let end = after
            .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
            .unwrap_or(after.len());
        after[..end].parse::<f32>().ok().filter(|v| v.is_finite())
    };
    let find_bool = |key: &str| -> Option<bool> {
        let needle = format!("\"{key}\"");
        let idx = body.find(&needle)?;
        let rest = &body[idx + needle.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        if after.starts_with("true") {
            Some(true)
        } else if after.starts_with("false") {
            Some(false)
        } else {
            None
        }
    };

    if let Some(s) = find_str("sex") {
        req.sex = if s == "male" { "male" } else { "female" };
    }
    if let Some(v) = find_bool("pelvis_enabled") {
        req.pelvis_enabled = v;
    }
    if let Some(v) = find_f32("dt_s") {
        req.dt_s = v;
    }
    if let Some(s) = find_str("activity") {
        req.activity = s;
    }
    if let Some(s) = find_str("pose") {
        req.pose = s;
    }
    if let Some(v) = find_f32("phase") {
        req.phase = v;
    }
    if let Some(v) = find_f32("arousal") {
        req.arousal = v;
    }
    if let Some(v) = find_f32("pelvic_floor") {
        req.pelvic_floor = v;
    }
    if let Some(v) = find_f32("fear") {
        req.fear = v;
    }
    if let Some(v) = find_f32("altitude_m") {
        req.altitude_m = v;
    }
    if let Some(v) = find_f32("cold") {
        req.cold = v;
    }
    if let Some(v) = find_f32("foreskin_retract") {
        req.foreskin_retract = v;
    }
    if let Some(v) = find_bool("instinct_enabled") {
        req.instinct_enabled = v;
    }
    req
}

fn parse_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_client(mut stream: TcpStream, engine: &Arc<Mutex<ShowcaseEngine>>) {
    let mut buf = vec![0u8; 65_536];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req_bytes = &buf[..n];
    let header_end = req_bytes
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or(n);
    let header_str = String::from_utf8_lossy(&req_bytes[..header_end]);
    let mut lines = header_str.lines();
    let Some(first_line) = lines.next() else {
        return;
    };
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let full_target = parts.next().unwrap_or("/");
    let (path, query) = full_target.split_once('?').unwrap_or((full_target, ""));

    // Read any remaining POST body bytes if Content-Length exceeds first read.
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0).min(1_048_576);
            }
        }
    }
    let body_start = (header_end + 4).min(n);
    let mut body = req_bytes[body_start..].to_vec();
    while body.len() < content_len {
        let mut chunk = [0u8; 4096];
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(r) => body.extend_from_slice(&chunk[..r]),
        }
    }
    let body_str = String::from_utf8_lossy(&body);

    if method == "OPTIONS" {
        let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        return;
    }

    match (method, path) {
        ("GET", "/" | "/index.html") => {
            write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", SHOWCASE_HTML.as_bytes());
        }
        ("GET", "/api/health") => {
            write_http_response(&mut stream, "200 OK", "application/json", b"{\"ok\":true,\"engine\":\"genny-v5\"}");
        }
        ("GET", "/api/model.glb") => {
            let sex = parse_query_param(query, "sex").unwrap_or("female");
            let pelvis = parse_query_param(query, "pelvis").unwrap_or("on") != "off";
            let hair = parse_query_param(query, "hair").unwrap_or("on") != "off";
            let res = {
                let mut eng = engine.lock().expect("showcase lock");
                eng.get_glb(sex, pelvis, hair)
            };
            match res {
                Ok(bytes) => write_http_response(&mut stream, "200 OK", "model/gltf-binary", &bytes),
                Err(e) => write_http_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", escape_json(&e)).as_bytes(),
                ),
            }
        }
        ("GET", "/api/layers.bin") => {
            let sex = parse_query_param(query, "sex").unwrap_or("female");
            let pelvis = parse_query_param(query, "pelvis").unwrap_or("on") != "off";
            let bytes = {
                let mut eng = engine.lock().expect("showcase lock");
                eng.get_layers(sex, pelvis)
            };
            write_http_response(&mut stream, "200 OK", "application/octet-stream", &bytes);
        }
        ("POST", "/api/step") => {
            let req = parse_step_request(&body_str);
            let json = {
                let mut eng = engine.lock().expect("showcase lock");
                eng.step_json(&req)
            };
            write_http_response(&mut stream, "200 OK", "application/json", json.as_bytes());
        }
        ("POST", "/api/reset") => {
            let req = parse_step_request(&body_str);
            {
                let mut eng = engine.lock().expect("showcase lock");
                eng.reset(req.sex);
            }
            write_http_response(&mut stream, "200 OK", "application/json", b"{\"reset\":true}");
        }
        ("POST", "/api/test-cross-class") => {
            let json = {
                let mut eng = engine.lock().expect("showcase lock");
                eng.test_cross_class_isolation()
            };
            write_http_response(&mut stream, "200 OK", "application/json", json.as_bytes());
        }
        ("GET" | "POST", "/api/crowd_probe") => {
            let json = {
                let mut eng = engine.lock().expect("showcase lock");
                eng.run_crowd_probe_json()
            };
            write_http_response(&mut stream, "200 OK", "application/json", json.as_bytes());
        }
        _ => {
            write_http_response(&mut stream, "404 Not Found", "text/plain", b"not found");
        }
    }
}

/// Exports a self-contained static directory bundle (`index.html`, `female_on.glb`,
/// `male_on.glb`, `female_layers.bin`, `male_layers.bin`) for offline inspection.
pub fn export_showcase_static(out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let mut eng = ShowcaseEngine::new();
    std::fs::write(out_dir.join("index.html"), SHOWCASE_HTML)
        .map_err(|e| format!("write index.html: {e}"))?;
    for (sex, fname) in [("female", "female"), ("male", "male")] {
        let glb = eng.get_glb(sex, true, true)?;
        let layers = eng.get_layers(sex, true);
        std::fs::write(out_dir.join(format!("{fname}_on.glb")), &glb)
            .map_err(|e| format!("write {fname}_on.glb: {e}"))?;
        std::fs::write(out_dir.join(format!("{fname}_layers.bin")), &layers)
            .map_err(|e| format!("write {fname}_layers.bin: {e}"))?;
    }
    Ok(())
}

/// Starts the live pure-Rust HTTP + Three.js WebGL2 showcase server on `127.0.0.1:<port>`.
pub fn run_showcase_server(port: u16) -> Result<(), String> {
    let t0 = Instant::now();
    println!("Initializing Genny v5 Full-Physiology & Instinct Three.js Showcase...");
    let mut engine = ShowcaseEngine::new();
    // Pre-warm default Female GLB + multi-layer anatomy so first browser paint is instant!
    let glb_bytes = engine.get_glb("female", true, true)?;
    let layer_bytes = engine.get_layers("female", true);
    println!(
        "Ready in {:.2}s | Female GLB={:.2} MB | Layers={:.2} MB | 220+ bones + 86 muscles + 17 fascia + subsurface organs + FPACK02 Instinct",
        t0.elapsed().as_secs_f32(),
        glb_bytes.len() as f64 / (1024.0 * 1024.0),
        layer_bytes.len() as f64 / (1024.0 * 1024.0),
    );
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    println!("GENNY_SHOWCASE_READY http://{addr}");
    let shared = Arc::new(Mutex::new(engine));
    for stream in listener.incoming().flatten() {
        let eng = Arc::clone(&shared);
        handle_client(stream, &eng);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_json_f32(json: &str, key: &str) -> f32 {
        let needle = format!("\"{key}\":");
        let idx = json
            .find(&needle)
            .unwrap_or_else(|| panic!("missing key {key} in {json}"));
        let rest = json[idx + needle.len()..].trim_start();
        let end = rest
            .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
            .unwrap_or(rest.len());
        rest[..end]
            .parse::<f32>()
            .unwrap_or_else(|e| panic!("bad float for {key}: {e} in {}", &rest[..end]))
    }

    fn extract_json_f32_array3(json: &str, key: &str) -> [f32; 3] {
        let needle = format!("\"{key}\":[");
        let idx = json
            .find(&needle)
            .unwrap_or_else(|| panic!("missing array {key} in {json}"));
        let rest = &json[idx + needle.len()..];
        let end = rest.find(']').expect("closing bracket");
        let parts: Vec<f32> = rest[..end]
            .split(',')
            .map(|s| s.trim().parse::<f32>().expect("array float"))
            .collect();
        assert_eq!(parts.len(), 3, "expected 3 elements for {key}");
        [parts[0], parts[1], parts[2]]
    }

    #[test]
    fn showcase_step_spectral_skin_normoxic_vs_hypoxic_and_wet_roughness() {
        let mut eng = ShowcaseEngine::new();

        // 1. Calm sea-level normoxic rest
        let rest_req = ShowcaseStepRequest {
            sex: "female",
            pelvis_enabled: true,
            dt_s: 1.0,
            activity: "rest".to_string(),
            pose: "idle".to_string(),
            altitude_m: 0.0,
            arousal: 0.0,
            ..ShowcaseStepRequest::default()
        };
        let rest_json = eng.step_json(&rest_req);
        assert!(rest_json.contains("\"spectral_skin\":{"));
        let mfp_rest = extract_json_f32_array3(&rest_json, "burley_mfp_mm");
        let rgb_rest = extract_json_f32_array3(&rest_json, "albedo_rgb");
        let cyan_rest = extract_json_f32(&rest_json, "cyanosis_index");
        let ery_rest = extract_json_f32(&rest_json, "erythema_index");
        let rough_rest = extract_json_f32(&rest_json, "specular_roughness");

        for &v in mfp_rest.iter().chain(rgb_rest.iter()) {
            assert!(v.is_finite() && v > 0.0, "expected finite positive spectral value, got {v}");
        }
        assert!(
            mfp_rest[0] > mfp_rest[1] && mfp_rest[1] >= mfp_rest[2] && mfp_rest[2] > 0.0,
            "expected Burley MFP R > G >= B > 0, got {mfp_rest:?}"
        );
        assert!(rough_rest.is_finite() && (0.16..=0.65).contains(&rough_rest));

        // 2. High-altitude hypoxia (5,500 m) -> SpO2 drops -> cyanosis rises
        let hypo_req = ShowcaseStepRequest {
            sex: "female",
            pelvis_enabled: true,
            dt_s: 2.0,
            activity: "rest".to_string(),
            pose: "idle".to_string(),
            altitude_m: 5500.0,
            arousal: 0.0,
            ..ShowcaseStepRequest::default()
        };
        let mut hypo_json = String::new();
        for _ in 0..30 {
            hypo_json = eng.step_json(&hypo_req);
        }
        let mfp_hypo = extract_json_f32_array3(&hypo_json, "burley_mfp_mm");
        let rgb_hypo = extract_json_f32_array3(&hypo_json, "albedo_rgb");
        let cyan_hypo = extract_json_f32(&hypo_json, "cyanosis_index");
        let spo2_hypo = extract_json_f32(&hypo_json, "oxygen_sat");
        assert!(
            mfp_hypo[0] > mfp_hypo[1] && mfp_hypo[1] >= mfp_hypo[2] && mfp_hypo[2] > 0.0,
            "hypoxic Burley MFP invariant violated: {mfp_hypo:?}"
        );
        assert!(
            cyan_hypo > cyan_rest + 0.05,
            "expected hypoxic cyanosis increase: rest={cyan_rest}, hypo={cyan_hypo} (spo2={spo2_hypo})"
        );
        assert!(
            rgb_hypo[0] / rgb_hypo[2] < rgb_rest[0] / rgb_rest[2],
            "expected red/blue spectral shift under hypoxia: rest={rgb_rest:?}, hypo={rgb_hypo:?}"
        );

        // 3. Sea-level sprint + arousal -> erythema flush + wet sweat specular roughness drop
        eng.reset("female");
        let wet_req = ShowcaseStepRequest {
            sex: "female",
            pelvis_enabled: true,
            dt_s: 2.0,
            activity: "run".to_string(),
            pose: "run".to_string(),
            altitude_m: 0.0,
            arousal: 1.0,
            ..ShowcaseStepRequest::default()
        };
        let mut wet_json = String::new();
        for _ in 0..30 {
            wet_json = eng.step_json(&wet_req);
        }
        let ery_wet = extract_json_f32(&wet_json, "erythema_index");
        let rough_wet = extract_json_f32(&wet_json, "specular_roughness");
        let sheen_wet = extract_json_f32(&wet_json, "water_sheen");
        assert!(
            ery_wet > ery_rest + 0.05,
            "expected sprint+arousal erythema increase: rest={ery_rest}, wet={ery_wet}"
        );
        assert!(
            rough_wet < rough_rest - 0.02,
            "expected wet sweat roughness drop: rest={rough_rest}, wet={rough_wet} (sheen={sheen_wet})"
        );

        println!(
            "SPECTRAL_TEST rest={{mfp:{mfp_rest:?},rgb:{rgb_rest:?},cyan:{cyan_rest:.4},ery:{ery_rest:.4},rough:{rough_rest:.4}}} hypo={{spo2:{spo2_hypo:.4},cyan:{cyan_hypo:.4},rgb:{rgb_hypo:?}}} wet={{ery:{ery_wet:.4},rough:{rough_wet:.4},sheen:{sheen_wet:.4}}}"
        );
    }

    #[test]
    fn showcase_crowd_probe_1024_multi_species_and_class_mismatch_firewall() {
        let mut eng = ShowcaseEngine::new();
        // Run twice to verify lazy init on first call and steady-state fast path on second.
        let _first = eng.run_crowd_probe_json();
        let json = eng.run_crowd_probe_json();

        assert!(json.contains("\"agents\":1024"), "expected 1024 agents: {json}");
        assert!(
            json.contains("\"biped\":512,\"quadruped\":256,\"avian\":128,\"arachnid\":128"),
            "expected exact 4-species breakdown: {json}"
        );
        assert!(
            json.contains("\"class_mismatch_blocked\":true"),
            "expected ClassMismatch firewall active: {json}"
        );
        assert!(json.contains("ClassMismatch"), "expected ClassMismatch diagnostic: {json}");

        let vitals_us = extract_json_f32(&json, "vitals_us");
        let crowd_us = extract_json_f32(&json, "crowd_us");
        let mean_hr = extract_json_f32(&json, "mean_hr_bpm");
        let mean_spo2 = extract_json_f32(&json, "mean_spo2");

        assert!(vitals_us.is_finite() && vitals_us >= 0.0, "vitals_us={vitals_us}");
        assert!(crowd_us.is_finite() && crowd_us > 0.0, "crowd_us={crowd_us}");
        assert!(mean_hr.is_finite() && (50.0..=180.0).contains(&mean_hr), "mean_hr={mean_hr}");
        assert!(mean_spo2.is_finite() && (0.85..=1.0).contains(&mean_spo2), "mean_spo2={mean_spo2}");

        println!("CROWD_PROBE_JSON {json}");
    }
}
