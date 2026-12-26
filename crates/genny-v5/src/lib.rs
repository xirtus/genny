// SPDX-License-Identifier: GPL-3.0-only

//! **Genny v5**: 100% cleanroom all-quad watertight human generator.
//!
//! Starts from Blender Studio's **CC0 Public Domain** `GEO-body_female_realistic`
//! topology (`10,582` vertices, `0` boundary edges, `0` non-manifold edges),
//! applies compact multi-archetype morph deltas (`FPB5`), subdivides via
//! Catmull-Clark + watertight Red-Green local pelvic refinement, and sculpts
//! native whole-mesh `Neutral` / `Female` / `Male` pelvic anatomy directly on
//! the body mesh (ZERO patching, ZERO cutouts, ZERO seams).

#![forbid(unsafe_code)]

pub mod anatomy_action;
pub mod anatomy_contracts;
pub mod cage;
pub mod face_muscles;
pub mod fast_subd;
pub mod fitter;
pub mod glb_export;
pub mod hair_groom;
pub mod hip_muscles;
pub mod hydrostatic_tissue;
pub mod living;
pub mod oral;
pub mod pelvic_female_medical;
pub mod pelvic_instinct;
pub mod pelvic_instinct_bridge;
pub mod pelvic_live;
pub mod pelvic_male_sdf;
pub mod pelvic_micro_rig;
pub mod pelvic_sculpt;
pub mod pelvic_shading;
pub mod pelvic_subsurface;
pub mod pelvis_qa;
pub mod presets;
pub mod retarget;
pub mod showcase;
pub mod skin_synth;
pub mod spectral_skin;
pub mod tissue_physics;
pub mod wiggy_xpbd;

pub use anatomy_action::{
    ANATOMY_CHANNEL_COUNT, ANATOMY_CHANNEL_NAMES, AnatomyActionController, AnatomyBusChannels,
    AnatomyChannelId, MAX_POOLED_BLOOD_L, build_anatomy_instinct_schema,
    build_default_anatomy_instinct_schema,
};
pub use anatomy_contracts::{
    AnatomyActionId, AnatomyActionInputs, AnatomyActionOutputs, AnatomyPhysicsConfig,
    AnatomyTelemetry, FidelityDefectMetrics, HydrostaticPressures, PELVIS_INSTINCT_INPUT_DIM,
    PELVIS_INSTINCT_OUTPUT_DIM, PelvisInstinctFeatures, PelvisInstinctMetrics,
};

pub use cage::{
    BONE_COUNT, BaseCage, BoneDef, BuildOptions, GrownHuman, HumanBone, HumanPose, HumanSkeleton,
    MeshTopologyStats, MotionKind, PelvicAnatomyKind, PelvicAnatomyParams, SkinChartRegion,
    SkinSurfaceMask, compute_smooth_normals, measure_chin_y, measure_crotch_y, measure_height,
    measure_mouth_seam_y, measure_nose_tip, pose_for_motion,
};
pub use face_muscles::{
    CORNEA_F0, CORNEA_IOR, DEFAULT_IRIS_RGB, EyePair, FacialLandmarks, FacialMuscleRig,
    MUSCLE_COUNT, MUSCLE_NAMES, PosedFace, ch as face_ch, cornea_caustic_color,
};
pub use fast_subd::FastSubdStencil;
pub use fitter::{BenchmarkMetrics, CageFitResult, FpmMesh, evaluate_benchmark, fit_cage_to_mesh};
pub use glb_export::{
    ExtraSubmesh, GlbExportOptions, GlbSummary, export_rigged_glb, validate_glb_bytes,
};
pub use hair_groom::{FaceAndScalpGroom, HairColorPreset, HairMesh, HairStylePreset};
pub use hip_muscles::{
    HIP_MUSCLE_COUNT, HIP_MUSCLE_NAMES, HipMuscleCoupling, HipMuscleId, HipPelvisMuscleRig,
};
pub use hydrostatic_tissue::{
    HydrostaticCrossSection, HydrostaticTube, MAX_AREA_RATIO, MAX_DORSAL_VEIN_RELIEF_M,
    MAX_WX_HZ_RATIO, MIN_AREA_RATIO, MIN_WX_HZ_RATIO, apply_hydrostatic_shaft_profile,
};
pub use living::{LivingFaceDrive, LivingHuman};
pub use oral::{OralCavity, OralMesh};
pub use pelvic_instinct::{
    AnimationClipInput, ClipFrameInput, DEFAULT_HOLDOUT_SUBJECT_START, DEFAULT_SUBJECT_COUNT,
    FolderIngestSummary, IngestedClipBundle, PELVIS_INSTINCT_TIPS, PelvisInstinctDataset,
    PelvisInstinctSample, PelvisPackOptions, PelvisTrainConfig, RigBonePartition,
    TrainedFolderPack, TrainedPelvisInstinct, build_neutral_sibling_bus,
    build_pelvis_instinct_schema, build_shareable_fpack02, build_shareable_fpack02_with_options,
    classify_extra_rig_bones, decode_pelvis_output, ingest_clip_frames,
    load_animation_clips_from_path, load_fpack02_file, load_pelvis_instinct_from_fpack02,
    predict_pelvis_channels_checked, predict_pelvis_channels_direct, save_fpack02_file,
    train_pelvis_instinct, train_pelvis_instinct_from_folder,
};
pub use pelvic_instinct_bridge::{
    KINEMATICS_MAX_DT_S, KINEMATICS_MIN_DT_S, PelvisBridgeFrame, PelvisBridgeStepOutput,
    PelvisInstinctBridge, PelvisKinematicsTracker, anatomy_channels_to_action_outputs,
    anatomy_channels_to_bus_targets, decode_anatomy_bus_output,
};
pub use pelvic_live::{LivingPelvisRig, PelvicBusTargets, PelvicLiveDriver};
pub use pelvic_micro_rig::{
    FEMALE_MICRO_JOINT_NAMES, MALE_MICRO_JOINT_NAMES, MICRO_JOINT_COUNT, PelvicFemaleJoint,
    PelvicMaleJoint, PelvicMicroRig, PelvicMicroTelemetry,
};
pub use pelvic_shading::{
    CavityAoGraph, DEFAULT_MATSYNTH_PELVIC_ATLAS_SIZE, DualLobeGgxSample, EPIDERMAL_F0,
    GlandularWetnessField, HARTS_LINE_DEFAULT_WIDTH_M, HARTS_LINE_MAX_WIDTH_M,
    HARTS_LINE_MIN_WIDTH_M, HartsLineOpticalSample, MAX_CAVITY_AO, MUCOSA_CLEARCOAT_F0,
    MatsynthPelvicAtlas, MatsynthPelvicSample, PelvicFragmentInput, PelvicLightRig,
    PelvicMicroNormalParams, PelvicMicroZone, PelvicShadeBreakdown, PelvicZonalMaterial,
    aces_filmic_tonemap_exposed, aces_filmic_tonemap_rgb, blend_collar_host_normals,
    blend_pelvic_zonal_material, classify_pelvic_micro_zone, compute_cavity_ao,
    eval_dual_lobe_ggx, eval_harts_line_step, grade_pelvic_chromophores,
    grade_pelvic_chromophores_from_base, modulate_cavity_live_into, multi_bounce_crease_ao_rgb,
    perturb_dorsal_vein_normal, perturb_pelvic_micro_normal, perturb_pelvic_micro_normal_filtered,
    shade_pelvic_barycentric, shade_pelvic_barycentric_filtered,
    shade_pelvic_barycentric_matsynth, shade_pelvic_fragment, shade_pelvic_fragment_detailed,
};
pub use pelvic_subsurface::{
    MAX_SUBSURFACE_ROI_VERTS, OrganPrimitive, OrganPrimitiveShape, PhysiAnatomyParams,
    PhysiCompartmentDrive, SubsurfaceOrganKind, SubsurfaceOrganSolver, SubsurfaceTelemetry,
    VESTIBULAR_BULB_MAX_KPA, VESTIBULAR_BULB_REST_KPA,
};
pub use pelvis_qa::{
    PelvicFidelityReport, PelvicQaReport, evaluate_pelvis_fidelity, evaluate_pelvis_qa,
    evaluate_pelvis_qa_with_muscles, evaluate_pelvis_qa_with_muscles_cached,
    pelvic_roi_vertices, standard_pelvis_stress_poses,
};
pub use presets::{Archetype, ArchetypeBasisEntry, GennyV5Basis};
pub use retarget::{
    CoreJoint, CorePose, GennyInstinctRouter, mapped_bone_pairs, retarget_core_pose_to_human,
    retarget_skeleton_pose_to_human,
};
pub use skin_synth::{MatsynthSkinSpec, MatsynthSkinTextures, SkinSwatch};
pub use spectral_skin::{
    BiophysicalChromophores, BurleyDiffusionProfile, SPECTRAL_BANDS, SPECTRAL_WAVELENGTHS_NM,
    cornea_f0, cornea_fresnel_schlick,
};
pub use tissue_physics::{
    CheekJiggleDynamics, KelvinletBrush, KelvinletKind, StrainSample, SurfaceStrainSolver,
    apply_kelvinlets_into, cheek_compression_bulge, eval_kelvinlet,
};
pub use wiggy_xpbd::{
    BEND_COLOR_COUNT, DENT_SLOT_COUNT, DentSlot, RIPPLE_SLOT_COUNT, ReciprocalSoftBodyWorld,
    RippleSlot, SoftBodyProxy, SoftCollider, WiggyStepInput, WiggyXpbdMesh, WiggyXpbdSolver,
};
pub use showcase::{
    SHOWCASE_HTML, SHOWCASE_LAYERS_MAGIC, ShowcaseEngine, ShowcaseLayers, ShowcaseOrganMesh,
    ShowcaseSkinnedMesh, ShowcaseStepRequest, build_showcase_layers, encode_layers_binary,
    export_showcase_static, run_showcase_server,
};
