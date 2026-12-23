// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `genny-pelvis`.

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_physiology::{Activity, Bed, Group, Physiology, Subject};
use genny_pelvis::{
    EmptySurfaceProvider, MAX_PELVIS_POOLED_BLOOD_L, PELVIC_BONE_NAMES, PELVIC_LANDMARK_IDS,
    PelvicAnchorFrame, PelvicParameters, PelvicSurfaceMetadata, PelvicSurfaceOutput,
    PelvicSurfaceProvider, PelvicTissueDrive, PelvisPhysiologyConfig, PelvisPhysiologyPlugin,
    PelvisStimulus, PhysiologySnapshot, RegionalPlugin, skin_surface_tuple,
    tissue_mechanics_tuple, to_skin_surface, to_tissue_mechanics,
};

struct StubSurfaceProvider;

impl PelvicSurfaceProvider for StubSurfaceProvider {
    fn id(&self) -> &'static str {
        "test.pelvis.stub"
    }

    fn build(
        &self,
        anchors: &PelvicAnchorFrame,
        params: &PelvicParameters,
        drive: &PelvicTissueDrive,
    ) -> PelvicSurfaceOutput {
        let p = params.sanitized();
        let d = drive.sanitized();
        let origin = anchors.pelvic_floor_center();
        let r = 0.01 * p.scale * (1.0 + 0.25 * d.engorgement);
        let positions = vec![
            origin + Vec3::new(-r, 0.0, 0.0),
            origin + Vec3::new(r, 0.0, 0.0),
            origin + Vec3::new(0.0, 0.0, r),
        ];
        let normals = vec![Vec3::Y; 3];
        let indices = vec![0, 1, 2];
        let uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
        ];
        let color_shifts = vec![d.color_shift; 3];
        PelvicSurfaceOutput {
            positions,
            normals,
            indices,
            uvs,
            color_shifts,
            metadata: PelvicSurfaceMetadata {
                provider_id: self.id(),
                region_tag: "pelvis.stub",
                anchor_origin: origin,
                is_empty: false,
                vertex_count: 3,
                triangle_count: 1,
            },
        }
    }
}

#[test]
fn resting_plugin_matches_unplugged_baseline() {
    let who = Subject::default();
    let doing = Activity::rest();
    let mut base = Physiology::new(who);
    let mut plugged = Physiology::new(who);
    let mut pelvis = PelvisPhysiologyPlugin::new();

    assert_eq!(pelvis.id(), "genny.pelvis");
    base.advance(300.0, &doing);
    let drive = plugged
        .advance_with_plugins(300.0, &doing, &mut [&mut pelvis])
        .expect("genny-pelvis emits drive");

    assert_eq!(drive, PelvicTissueDrive::default());
    assert_eq!(plugged.pooled_blood_l(), 0.0);
    assert_eq!(plugged.blood.lost_l, 0.0);
    assert!((base.blood.map - plugged.blood.map).abs() < 1e-5);
    assert!((base.blood.cvp - plugged.blood.cvp).abs() < 1e-5);
    assert!((base.blood.heart_bpm - plugged.blood.heart_bpm).abs() < 1e-5);
    assert!((base.blood.blood_l - plugged.blood.blood_l).abs() < 1e-5);
    assert!((base.breath.ventilation - plugged.breath.ventilation).abs() < 1e-5);
}

#[test]
fn closed_loop_arousal_plateau_and_reversible_detumescence() {
    let who = Subject::default();
    let doing = Activity::rest();
    let mut body = Physiology::new(who);
    body.advance(10.0 * 60.0, &doing);

    let baseline_blood = body.blood.blood_l;
    let baseline_cvp = body.blood.cvp;
    let baseline_hr = body.blood.heart_bpm;
    let baseline_vent = body.breath.ventilation;
    let baseline_other_flow = body.blood.flow[Bed::Other];

    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.4,
        thermal_delta_c: 0.5,
    });

    // Step across the ramp and verify smooth rise (allowing tiny closed-loop
    // baroreflex/sympathetic settling once near plateau).
    let mut prev_engorgement = 0.0;
    let mut last_drive = PelvicTissueDrive::default();
    for step in 0..18 {
        last_drive = body
            .advance_with_plugins(10.0, &doing, &mut [&mut pelvis])
            .expect("drive during arousal");
        let tol = if step < 10 { 0.0 } else { 1e-3 };
        assert!(
            last_drive.engorgement + tol >= prev_engorgement,
            "engorgement should rise smoothly (step {step}): {} < {prev_engorgement}",
            last_drive.engorgement
        );
        prev_engorgement = last_drive.engorgement;
        assert!(
            body.pooled_blood_l() <= MAX_PELVIS_POOLED_BLOOD_L + 1e-6,
            "pooled {} exceeded cap",
            body.pooled_blood_l()
        );
        assert_eq!(body.blood.lost_l, 0.0);
    }

    // Plateau assertions on tissue drive.
    assert!(last_drive.perfusion > 0.70, "perfusion {}", last_drive.perfusion);
    assert!(
        last_drive.engorgement > 0.65,
        "engorgement {}",
        last_drive.engorgement
    );
    assert!(
        last_drive.compliance_scale < 0.80,
        "compliance_scale {}",
        last_drive.compliance_scale
    );
    assert!(last_drive.moisture > 0.60, "moisture {}", last_drive.moisture);
    assert!(
        last_drive.temp_delta_c > 1.0,
        "temp_delta_c {}",
        last_drive.temp_delta_c
    );
    assert!(
        last_drive.color_shift > 0.65,
        "color_shift {}",
        last_drive.color_shift
    );
    assert!(
        last_drive.pelvic_floor_tone > 0.35,
        "pelvic_floor_tone {}",
        last_drive.pelvic_floor_tone
    );

    // Closed-loop cardiovascular & respiratory coupling.
    let pooled_peak = body.pooled_blood_l();
    assert!(pooled_peak > 0.09 && pooled_peak <= MAX_PELVIS_POOLED_BLOOD_L + 1e-6);
    assert!((body.blood.blood_l - (baseline_blood - pooled_peak)).abs() < 1e-4);
    assert_eq!(body.blood.lost_l, 0.0);
    assert!(
        body.blood.cvp < baseline_cvp,
        "cvp {} should drop from {baseline_cvp}",
        body.blood.cvp
    );
    assert!(
        body.blood.heart_bpm > baseline_hr + 4.0,
        "hr {} should rise from {baseline_hr}",
        body.blood.heart_bpm
    );
    assert!(
        body.breath.ventilation > baseline_vent + 0.5,
        "ventilation {} should rise from {baseline_vent}",
        body.breath.ventilation
    );
    assert!(
        body.blood.flow[Bed::Other] > baseline_other_flow + 0.1,
        "Bed::Other flow {} should rise from {baseline_other_flow}",
        body.blood.flow[Bed::Other]
    );
    assert!(body.bracing(Group::Trunk) > 0.2);

    // Detumescence returns cleanly to neutral baseline and exact blood volume.
    pelvis.set_stimulus(PelvisStimulus::default());
    let recovered = body
        .advance_with_plugins(15.0 * 60.0, &doing, &mut [&mut pelvis])
        .expect("drive during recovery");

    assert_eq!(recovered, PelvicTissueDrive::default());
    assert_eq!(body.pooled_blood_l(), 0.0);
    assert_eq!(body.blood.lost_l, 0.0);
    assert!(
        (body.blood.blood_l - baseline_blood).abs() < 1e-5,
        "blood {} did not restore to {baseline_blood}",
        body.blood.blood_l
    );
    assert!((body.blood.cvp - baseline_cvp).abs() < 0.25);
    assert!((body.blood.heart_bpm - baseline_hr).abs() < 2.0);
    assert!((body.breath.ventilation - baseline_vent).abs() < 0.6);
}

#[test]
fn hostile_stimulus_and_snapshot_stay_finite_and_bounded() {
    let mut cfg = PelvisPhysiologyConfig::default();
    cfg.max_pooled_blood_l = 99.0; // must clamp to <= MAX_PELVIS_POOLED_BLOOD_L
    cfg.max_extra_flow_l_min = f32::NAN;
    let mut pelvis = PelvisPhysiologyPlugin::with_config(cfg);
    assert!((pelvis.config().max_pooled_blood_l - MAX_PELVIS_POOLED_BLOOD_L).abs() < 1e-6);

    pelvis.set_stimulus(PelvisStimulus {
        arousal: f32::INFINITY,
        pelvic_floor_command: f32::NAN,
        thermal_delta_c: 500.0,
    });
    assert_eq!(pelvis.stimulus().arousal, 0.0);
    assert_eq!(pelvis.stimulus().pelvic_floor_command, 0.0);
    assert_eq!(pelvis.stimulus().thermal_delta_c, 10.0);

    let hostile_snap = PhysiologySnapshot {
        who: Subject::default(),
        map_mmhg: f32::NAN,
        cvp_mmhg: f32::NEG_INFINITY,
        heart_bpm: 900.0,
        cardiac_output_l_min: -5.0,
        blood_volume_l: f32::INFINITY,
        sympathetic: 5.0,
        vagal: -2.0,
        core_c: f32::NAN,
        sao2: 2.0,
        paco2_mmhg: -10.0,
        lactate_mmol: 99.0,
        ph: 7.4,
        trunk_effort: f32::NAN,
        trunk_capacity: 1.0,
        hip_effort: 4.0,
        hip_capacity: 1.0,
        upright: 1.0,
        fear: f32::NEG_INFINITY,
    };
    let coupling = pelvis.step(0.1, &hostile_snap);
    assert!(coupling.extra_flow_l_min.is_finite());
    assert!(coupling.pooled_blood_l.is_finite() && coupling.pooled_blood_l <= MAX_PELVIS_POOLED_BLOOD_L);
    assert!(coupling.extra_vo2_l_min.is_finite());
    assert!(coupling.sympathetic_delta.is_finite());
    assert!(coupling.vagal_delta.is_finite());
    assert!(coupling.ventilation_drive.is_finite());
    assert!(coupling.pelvic_floor_effort.is_finite());
    let drive = pelvis.tissue_drive().unwrap();
    assert!(drive.compliance_scale > 0.0 && drive.compliance_scale.is_finite());
}

#[test]
fn hypotension_and_hypovolemia_limit_engorgement() {
    let mut normotensive = PelvisPhysiologyPlugin::new();
    let mut hypotensive = PelvisPhysiologyPlugin::new();
    let stim = PelvisStimulus {
        arousal: 1.0,
        pelvic_floor_command: 0.0,
        thermal_delta_c: 0.0,
    };
    normotensive.set_stimulus(stim);
    hypotensive.set_stimulus(stim);

    let normal_snap = PhysiologySnapshot {
        who: Subject::default(),
        map_mmhg: 92.0,
        cvp_mmhg: 3.7,
        heart_bpm: 65.0,
        cardiac_output_l_min: 5.2,
        blood_volume_l: 5.0,
        sympathetic: 0.25,
        vagal: 0.75,
        core_c: 36.9,
        sao2: 0.97,
        paco2_mmhg: 40.0,
        lactate_mmol: 1.0,
        ph: 7.4,
        trunk_effort: 0.0,
        trunk_capacity: 1.0,
        hip_effort: 0.0,
        hip_capacity: 1.0,
        upright: 0.0,
        fear: 0.0,
    };
    let shock_snap = PhysiologySnapshot {
        map_mmhg: 48.0,
        blood_volume_l: 2.3,
        sympathetic: 0.9,
        vagal: 0.1,
        ..normal_snap
    };

    for _ in 0..1200 {
        let _ = normotensive.step(0.1, &normal_snap);
        let _ = hypotensive.step(0.1, &shock_snap);
    }

    assert!(normotensive.engorgement() > 0.75);
    assert!(
        hypotensive.engorgement() < 0.05,
        "engorgement under shock {} should stay severely limited",
        hypotensive.engorgement()
    );
}

#[cfg(feature = "skin")]
#[test]
fn living_body_step_with_genny_pelvis() {
    use foreplay_physiology::skin::LivingBody;
    use foreplay_skin::Surroundings;

    let mut living = LivingBody::new(Subject::default());
    let air = Surroundings::mild();
    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 0.9,
        pelvic_floor_command: 0.25,
        thermal_delta_c: 0.0,
    });

    let baseline_blood = living.inside.blood.blood_l;
    let drive = living
        .step_with_plugins(90.0, &Activity::rest(), &air, &mut [&mut pelvis])
        .expect("tissue drive from LivingBody");

    assert!(drive.engorgement > 0.5);
    assert!(living.inside.pooled_blood_l() > 0.06);
    assert!(living.inside.blood.blood_l < baseline_blood - 0.05);
    assert_eq!(living.inside.blood.lost_l, 0.0);
    assert!((living.skin.heart_bpm - living.inside.blood.heart_bpm).abs() < 1e-5);
}

#[cfg(feature = "people")]
#[test]
fn flexing_body_step_with_genny_pelvis() {
    use foreplay_people::{BodyScan, Flex, InnerRig, MuscleRig, Person, PersonRecipe, fit_stance};
    use foreplay_physiology::people::FlexingBody;

    let person = Person::new(&PersonRecipe::woman(7, 1.67, 60.0)).unwrap();
    let inner = InnerRig::new(&person, BodyScan::builtin()).unwrap();
    let rig = MuscleRig::new(&person, inner).unwrap();
    let pose = fit_stance();
    let flex = Flex::default();

    let mut body = FlexingBody::new(Subject::default());
    let mut pelvis = PelvisPhysiologyPlugin::new();
    pelvis.set_stimulus(PelvisStimulus {
        arousal: 0.85,
        pelvic_floor_command: 0.5,
        thermal_delta_c: 0.0,
    });

    let (bulge, drive) = body
        .step_with_plugins(
            60.0,
            &person,
            &rig,
            &pose,
            &flex,
            None,
            &Activity::standing(),
            &mut [&mut pelvis],
        )
        .unwrap();

    assert!(!bulge.tension.is_empty());
    let drive = drive.expect("tissue drive from FlexingBody");
    assert!(drive.engorgement > 0.45);
    assert!(drive.pelvic_floor_tone > 0.45);
    assert!(body.inside.pooled_blood_l() > 0.05);
    assert_eq!(body.inside.blood.lost_l, 0.0);
    assert!(body.inside.bracing(Group::Trunk) > 0.3);
}

#[test]
fn pelvic_anchor_frame_resolves_male_and_female_dna() {
    let male_dna = AnatomyDna {
        stature_m: 1.80,
        leg_ratio: 0.520,
        arm_span_ratio: 1.01,
        shoulder_width_ratio: 0.252,
        pelvis_width_ratio: 0.165,
        muscle_mass: 1.25,
        body_fat: 0.14,
        ..AnatomyDna::default()
    };
    let female_dna = AnatomyDna {
        stature_m: 1.66,
        leg_ratio: 0.528,
        arm_span_ratio: 0.99,
        shoulder_width_ratio: 0.218,
        pelvis_width_ratio: 0.205,
        muscle_mass: 0.90,
        body_fat: 0.26,
        ..AnatomyDna::default()
    };

    let male_asset = generate_anatomy(&male_dna).unwrap();
    let female_asset = generate_anatomy(&female_dna).unwrap();

    let male_frame = PelvicAnchorFrame::from_asset(&male_asset).unwrap();
    let female_frame = PelvicAnchorFrame::from_asset(&female_asset).unwrap();

    for frame in [&male_frame, &female_frame] {
        // Exact bone and landmark counts match contract tables.
        let bones = frame.bones();
        assert_eq!(bones.len(), PELVIC_BONE_NAMES.len());
        for (anchor, expected_name) in bones.iter().zip(PELVIC_BONE_NAMES) {
            assert_eq!(anchor.name, expected_name);
            assert!(anchor.length_m > 0.0 && anchor.radius_m > 0.0);
            let origin_world = anchor.rest_matrix.transform_point3(Vec3::ZERO);
            assert!(
                origin_world.distance(anchor.head) < 1e-5,
                "bone {} rest_matrix origin {:?} != head {:?}",
                anchor.name,
                origin_world,
                anchor.head
            );
        }

        let landmarks = frame.landmarks();
        assert_eq!(landmarks.len(), 18);
        for id in PELVIC_LANDMARK_IDS {
            assert!(landmarks.iter().any(|l| l.id == id));
        }

        // Bilateral symmetry: +X left, -X right.
        for pair in [
            &frame.iliac_crest,
            &frame.anterior_superior_iliac_spine,
            &frame.posterior_superior_iliac_spine,
            &frame.anterior_inferior_iliac_spine,
            &frame.gluteal_surface_ilium,
            &frame.pubic_crest,
            &frame.ischial_tuberosity,
            &frame.greater_trochanter,
        ] {
            assert!(pair.left.position.x > 0.0);
            assert!(pair.right.position.x < 0.0);
            assert!((pair.left.position.x + pair.right.position.x).abs() < 1e-5);
            assert!((pair.left.position.y - pair.right.position.y).abs() < 1e-5);
            assert!((pair.left.position.z - pair.right.position.z).abs() < 1e-5);
        }

        // Anatomical ordering: pubic symphysis sits anterior to coccyx.
        assert!(frame.pubic_symphysis_center().z > frame.coccyx_tip.position.z);
        assert!(frame.perineal_axis().z > 0.5);
        assert!(frame.ischial_span_m() > 0.05);
        assert!(frame.iliac_span_m() > frame.ischial_span_m());

        // Right-handed orthonormal pelvic basis at pelvic_floor_center.
        let basis = frame.pelvic_basis();
        assert!((basis.w_axis.truncate() - frame.pelvic_floor_center()).length() < 1e-5);
        let det = basis.x_axis.truncate().cross(basis.y_axis.truncate()).dot(basis.z_axis.truncate());
        assert!((det - 1.0).abs() < 1e-4, "basis determinant {det}");
    }

    // Female-proportioned wider pelvis ratio produces wider greater trochanter span.
    assert!(
        female_frame.greater_trochanter.span_m() > male_frame.greater_trochanter.span_m(),
        "female span {} should exceed male span {}",
        female_frame.greater_trochanter.span_m(),
        male_frame.greater_trochanter.span_m()
    );
}

#[test]
fn empty_and_stub_surface_providers_and_parameters() {
    let asset = generate_anatomy(&AnatomyDna::default()).unwrap();
    let frame = PelvicAnchorFrame::from_asset(&asset).unwrap();
    let drive = PelvicTissueDrive {
        perfusion: 0.8,
        engorgement: 0.6,
        compliance_scale: 0.72,
        moisture: 0.5,
        temp_delta_c: 0.9,
        color_shift: 0.7,
        pelvic_floor_tone: 0.3,
    };

    // Default EmptySurfaceProvider produces zero genital geometry.
    let empty_provider = EmptySurfaceProvider;
    assert_eq!(empty_provider.id(), "genny.pelvis.empty");
    let empty_out = empty_provider.build(&frame, &PelvicParameters::default(), &drive);
    assert!(empty_out.is_empty());
    assert!(empty_out.is_valid());
    assert_eq!(empty_out.metadata.vertex_count, 0);
    assert_eq!(empty_out.metadata.triangle_count, 0);
    assert_eq!(empty_out.metadata.provider_id, "genny.pelvis.empty");
    assert_eq!(empty_out.metadata.anchor_origin, frame.pelvic_floor_center());

    // PelvicParameters sanitize safely.
    let bad_params = PelvicParameters {
        scale: f32::NAN,
        width_ratio: 10.0,
        depth_ratio: -2.0,
        mons_fullness: 5.0,
        outer_fold_fullness: -1.0,
        inner_fold_projection: f32::INFINITY,
        inner_fold_asymmetry: -9.0,
        aperture_width: 3.0,
        aperture_length: -0.5,
        hood_coverage: f32::NAN,
        perineum_length_ratio: 9.0,
        posterior_recess_depth: 2.0,
    }
    .sanitized();
    assert_eq!(bad_params.scale, 1.0);
    assert_eq!(bad_params.width_ratio, 2.0);
    assert_eq!(bad_params.depth_ratio, 0.5);
    assert_eq!(bad_params.mons_fullness, 1.0);
    assert_eq!(bad_params.outer_fold_fullness, 0.0);
    assert_eq!(bad_params.inner_fold_projection, 0.0);
    assert_eq!(bad_params.inner_fold_asymmetry, -1.0);
    assert_eq!(bad_params.aperture_width, 1.0);
    assert_eq!(bad_params.aperture_length, 0.0);
    assert_eq!(bad_params.hood_coverage, 0.5);
    assert_eq!(bad_params.perineum_length_ratio, 2.0);
    assert_eq!(bad_params.posterior_recess_depth, 1.0);

    // Custom provider plugs cleanly into the exact trait boundary.
    let stub = StubSurfaceProvider;
    let out = stub.build(&frame, &PelvicParameters::default(), &drive);
    assert!(!out.is_empty());
    assert!(out.is_valid());
    assert_eq!(out.metadata.vertex_count, 3);
    assert_eq!(out.metadata.triangle_count, 1);
    assert_eq!(out.color_shifts[0], 0.7);
}

#[test]
fn skin_and_tissue_adapters_neutral_bounded_and_monotonic() {
    let neutral = PelvicTissueDrive::default();
    let (flush0, moist0, temp0) = skin_surface_tuple(&neutral);
    assert_eq!((flush0, moist0, temp0), (0.0, 0.0, 0.0));

    let (firm0, damp0, comp0) = tissue_mechanics_tuple(&neutral);
    assert_eq!((firm0, damp0, comp0), (1.0, 1.0, 1.0));

    let low = PelvicTissueDrive {
        perfusion: 0.25,
        engorgement: 0.20,
        compliance_scale: 0.90,
        moisture: 0.15,
        temp_delta_c: 0.3,
        color_shift: 0.20,
        pelvic_floor_tone: 0.10,
    };
    let high = PelvicTissueDrive {
        perfusion: 0.90,
        engorgement: 0.85,
        compliance_scale: 0.62,
        moisture: 0.80,
        temp_delta_c: 1.4,
        color_shift: 0.88,
        pelvic_floor_tone: 0.65,
    };

    let s_low = to_skin_surface(&low);
    let s_high = to_skin_surface(&high);
    assert!(s_high.flush_delta > s_low.flush_delta);
    assert!(s_high.moisture > s_low.moisture);
    assert!(s_high.temp_delta_c > s_low.temp_delta_c);
    assert!((0.0..=1.0).contains(&s_high.flush_delta));
    assert!((0.0..=1.0).contains(&s_high.moisture));

    let m_low = to_tissue_mechanics(&low);
    let m_high = to_tissue_mechanics(&high);
    assert!(m_high.firmness_mul > m_low.firmness_mul);
    assert!(m_high.damping_mul > m_low.damping_mul);
    assert!(m_high.compliance_scale < m_low.compliance_scale);
    assert!(m_high.compliance_scale > 0.0);

    // Hostile drive inputs sanitize safely.
    let hostile = PelvicTissueDrive {
        perfusion: f32::NAN,
        engorgement: 9.0,
        compliance_scale: -4.0,
        moisture: f32::INFINITY,
        temp_delta_c: 100.0,
        color_shift: -1.0,
        pelvic_floor_tone: 5.0,
    };
    let s_bad = to_skin_surface(&hostile);
    assert!((0.0..=1.0).contains(&s_bad.flush_delta));
    assert_eq!(s_bad.moisture, 0.0);
    assert_eq!(s_bad.temp_delta_c, 10.0);
    let m_bad = to_tissue_mechanics(&hostile);
    assert!(m_bad.firmness_mul.is_finite() && m_bad.firmness_mul > 0.0);
    assert!(m_bad.damping_mul.is_finite() && m_bad.damping_mul >= 0.5);
    assert!(m_bad.compliance_scale.is_finite() && m_bad.compliance_scale > 0.0);

    #[cfg(feature = "people")]
    {
        use foreplay_people::JiggleControls;
        let base = JiggleControls::default();
        let tuned = genny_pelvis::apply_to_jiggle_controls(base, &high);
        assert!(tuned.firmness > base.firmness);
        assert_eq!(tuned.amount, base.amount);
        assert_eq!(tuned.breath, base.breath);
    }
}
