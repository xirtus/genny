// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::glb_export::{
    ExtraSubmesh, GlbExportOptions, export_rigged_glb, validate_glb_bytes,
};
use genny_v5::{
    Archetype, BONE_COUNT, BaseCage, BuildOptions, FacialMuscleRig, GennyV5Basis, GrownHuman,
};

fn build_human(arch: Archetype) -> GrownHuman {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive::default();
    basis.build_archetype(cage, arch, false, &drive, &opts)
}

fn mock_tetrahedron_submesh() -> (Vec<Vec3>, Vec<Vec3>, Vec<[f32; 3]>, Vec<u32>) {
    let p0 = vec3(0.0, 1.50, 0.08);
    let p1 = vec3(0.01, 1.50, 0.09);
    let p2 = vec3(-0.01, 1.50, 0.09);
    let p3 = vec3(0.0, 1.515, 0.085);
    let positions = vec![p0, p1, p2, p3];
    let normals = vec![
        vec3(0.0, -1.0, 0.0),
        vec3(0.7, 0.2, 0.7).normalize(),
        vec3(-0.7, 0.2, 0.7).normalize(),
        vec3(0.0, 1.0, 0.0),
    ];
    let colors = vec![[0.95, 0.92, 0.88]; 4];
    let indices = vec![
        0, 2, 1,
        0, 1, 3,
        1, 2, 3,
        2, 0, 3,
    ];
    (positions, normals, colors, indices)
}

fn extract_embedded_pngs(glb: &[u8]) -> Vec<Vec<u8>> {
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_bytes = &glb[20..20 + json_len];
    let bin_start = 20 + json_len + 8;
    let bin_len = u32::from_le_bytes(glb[20 + json_len..24 + json_len].try_into().unwrap()) as usize;
    let bin = &glb[bin_start..bin_start + bin_len];

    // Scan bufferViews for PNG magic bytes (exact match for our 3 embedded textures).
    let json_str = std::str::from_utf8(json_bytes).unwrap().trim_end_matches(' ');
    let mut pngs = Vec::new();
    let needle = r#""mimeType":"image/png""#;
    let mut search = json_str;
    while let Some(pos) = search.find(needle) {
        let prefix = &search[..pos];
        let bv_key = r#""bufferView":"#;
        let bv_pos = prefix.rfind(bv_key).unwrap() + bv_key.len();
        let bv_idx: usize = prefix[bv_pos..]
            .split(',')
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap();

        let bvs_start = json_str.find(r#""bufferViews":["#).unwrap() + r#""bufferViews":["#.len();
        let mut cur = &json_str[bvs_start..];
        let mut off = 0usize;
        let mut len = 0usize;
        for i in 0..=bv_idx {
            let open = cur.find('{').unwrap();
            let close = cur.find('}').unwrap();
            if i == bv_idx {
                let obj = &cur[open..=close];
                let o_pos = obj.find(r#""byteOffset":"#).unwrap() + r#""byteOffset":"#.len();
                off = obj[o_pos..]
                    .split([',', '}'])
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
                let l_pos = obj.find(r#""byteLength":"#).unwrap() + r#""byteLength":"#.len();
                len = obj[l_pos..]
                    .split([',', '}'])
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
            }
            cur = &cur[close + 1..];
        }
        pngs.push(bin[off..off + len].to_vec());
        search = &search[pos + needle.len()..];
    }
    pngs
}

#[test]
fn export_and_validate_slim_female_with_extras_and_matsynth() {
    let human = build_human(Archetype::SlimAthleticFemale);
    let rig = FacialMuscleRig::build(&human);
    let (ep, en, ec, ei) = mock_tetrahedron_submesh();
    let extras = [ExtraSubmesh {
        name: "TeethMock",
        positions: &ep,
        normals: &en,
        colors: &ec,
        indices: &ei,
        metallic: 0.0,
        roughness: 0.22,
    }];
    let opts = GlbExportOptions::default();

    let t0 = Instant::now();
    let glb = export_rigged_glb(&human, Some(&rig), &extras, &opts).expect("export must succeed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let summary = validate_glb_bytes(&glb).expect("GLB validation must pass");
    println!(
        "SlimAthleticFemale GLB: total={} bytes (json={}, bin={}), verts={}, tris={}, nodes={}, joints={}, meshes={}, morphs={}, imgs={}, export={:.2} ms",
        summary.total_bytes,
        summary.json_bytes,
        summary.bin_bytes,
        summary.body_vertex_count,
        summary.body_triangle_count,
        summary.node_count,
        summary.joint_count,
        summary.mesh_count,
        summary.morph_target_count,
        summary.embedded_image_count,
        elapsed_ms
    );

    assert_eq!(summary.joint_count, BONE_COUNT);
    assert_eq!(summary.morph_target_count, 8);
    assert_eq!(summary.embedded_image_count, 3);
    assert_eq!(summary.mesh_count, 3); // Body + Eyes + TeethMock
    assert_eq!(summary.node_count, BONE_COUNT + 3);
    assert_eq!(summary.body_vertex_count, human.positions.len());
    assert_eq!(summary.body_triangle_count, human.indices.len() / 3);
    assert_eq!(summary.total_bytes, glb.len());

    // Confirm the pure-Rust PNG encoder emits PNGs decodable by the `image` crate.
    let pngs = extract_embedded_pngs(&glb);
    assert_eq!(pngs.len(), 3);
    for (i, png_bytes) in pngs.iter().enumerate() {
        let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
            .unwrap_or_else(|e| panic!("embedded PNG {i} failed decode: {e}"));
        assert_eq!(img.width(), opts.texture_size);
        assert_eq!(img.height(), opts.texture_size);
    }

    // Confirm targetNames are present in JSON.
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
    for name in [
        "smile",
        "big_smile",
        "smirk",
        "wink",
        "surprised",
        "angry",
        "sad",
        "jaw_open",
    ] {
        assert!(
            json_str.contains(&format!("\"{name}\"")),
            "missing morph target name '{name}' in GLB JSON"
        );
    }
}

#[test]
fn export_and_validate_muscular_male_without_extras() {
    let human = build_human(Archetype::MuscularMale);
    let rig = FacialMuscleRig::build(&human);
    let opts = GlbExportOptions::default();

    let t0 = Instant::now();
    let glb = export_rigged_glb(&human, Some(&rig), &[], &opts).expect("export must succeed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let summary = validate_glb_bytes(&glb).expect("GLB validation must pass");
    println!(
        "MuscularMale GLB: total={} bytes (json={}, bin={}), verts={}, tris={}, nodes={}, joints={}, meshes={}, morphs={}, imgs={}, export={:.2} ms",
        summary.total_bytes,
        summary.json_bytes,
        summary.bin_bytes,
        summary.body_vertex_count,
        summary.body_triangle_count,
        summary.node_count,
        summary.joint_count,
        summary.mesh_count,
        summary.morph_target_count,
        summary.embedded_image_count,
        elapsed_ms
    );

    assert_eq!(summary.joint_count, BONE_COUNT);
    assert_eq!(summary.morph_target_count, 8);
    assert_eq!(summary.embedded_image_count, 3);
    assert_eq!(summary.mesh_count, 2); // Body + Eyes
    assert_eq!(summary.node_count, BONE_COUNT + 2);
}

#[test]
fn validator_rejects_truncated_and_corrupt_glbs_without_panic() {
    let human = build_human(Archetype::LeanMale);
    let rig = FacialMuscleRig::build(&human);
    let opts = GlbExportOptions {
        include_eyeballs: false,
        include_morph_targets: false,
        embed_matsynth_textures: false,
        ..GlbExportOptions::default()
    };
    let good = export_rigged_glb(&human, Some(&rig), &[], &opts).expect("minimal export");
    let summary = validate_glb_bytes(&good).expect("minimal GLB valid");
    assert_eq!(summary.joint_count, BONE_COUNT);
    assert_eq!(summary.morph_target_count, 0);
    assert_eq!(summary.embedded_image_count, 0);
    assert_eq!(summary.mesh_count, 1);

    // Empty / tiny buffers.
    assert!(validate_glb_bytes(&[]).is_err());
    assert!(validate_glb_bytes(&good[..4]).is_err());
    assert!(validate_glb_bytes(&good[..11]).is_err());
    assert!(validate_glb_bytes(&good[..12]).is_err());
    assert!(validate_glb_bytes(&good[..good.len() - 1]).is_err());
    assert!(validate_glb_bytes(&good[..good.len() / 2]).is_err());

    // Bad magic.
    let mut bad_magic = good.clone();
    bad_magic[0] ^= 0xFF;
    assert!(validate_glb_bytes(&bad_magic).is_err());

    // Bad version.
    let mut bad_ver = good.clone();
    bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(validate_glb_bytes(&bad_ver).is_err());

    // Bad JSON chunk type.
    let mut bad_c0 = good.clone();
    bad_c0[16..20].copy_from_slice(b"XXXX");
    assert!(validate_glb_bytes(&bad_c0).is_err());

    // Trailing garbage.
    let mut trailing = good.clone();
    trailing.extend_from_slice(&[0u8; 4]);
    assert!(validate_glb_bytes(&trailing).is_err());

    // Corrupt JSON payload.
    let mut bad_json = good.clone();
    bad_json[20] = b'!';
    assert!(validate_glb_bytes(&bad_json).is_err());
}
