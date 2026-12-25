// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::glb_export::{
    ExtraSubmesh, GlbExportOptions, compute_pelvic_morph_targets,
    compute_pelvic_morph_targets_for_human, export_rigged_glb, validate_glb_bytes,
};
use genny_v5::{
    Archetype, BONE_COUNT, BaseCage, BuildOptions, FacialMuscleRig, GennyV5Basis, GrownHuman,
    SkinChartRegion,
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

fn glb_chunks(glb: &[u8]) -> (&str, &[u8]) {
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_str = std::str::from_utf8(&glb[20..20 + json_len])
        .unwrap()
        .trim_end_matches(' ');
    let bin_len = u32::from_le_bytes(glb[20 + json_len..24 + json_len].try_into().unwrap()) as usize;
    let bin_start = 20 + json_len + 8;
    let bin = &glb[bin_start..bin_start + bin_len];
    (json_str, bin)
}

fn parse_buffer_view(json_str: &str, bv_idx: usize) -> (usize, usize) {
    let bvs_start = json_str.find(r#""bufferViews":["#).unwrap() + r#""bufferViews":["#.len();
    let mut cur = &json_str[bvs_start..];
    for i in 0..=bv_idx {
        let open = cur.find('{').unwrap();
        let close = cur.find('}').unwrap();
        if i == bv_idx {
            let obj = &cur[open..=close];
            let o_pos = obj.find(r#""byteOffset":"#).unwrap() + r#""byteOffset":"#.len();
            let off: usize = obj[o_pos..].split([',', '}']).next().unwrap().parse().unwrap();
            let l_pos = obj.find(r#""byteLength":"#).unwrap() + r#""byteLength":"#.len();
            let len: usize = obj[l_pos..].split([',', '}']).next().unwrap().parse().unwrap();
            return (off, len);
        }
        cur = &cur[close + 1..];
    }
    panic!("bufferView {bv_idx} not found");
}

fn extract_accessor_json(json_str: &str, acc_idx: usize) -> &str {
    let accs_start = json_str.find(r#""accessors":["#).unwrap() + r#""accessors":["#.len();
    let bytes = json_str.as_bytes();
    let mut i = accs_start;
    let mut current = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] != b'{' {
            i += 1;
        }
        let obj_start = i;
        let mut depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let obj_end = i;
                        if current == acc_idx {
                            return &json_str[obj_start..=obj_end];
                        }
                        current += 1;
                        i += 1;
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    panic!("accessor {acc_idx} not found");
}

fn extract_body_color_0(glb: &[u8]) -> Vec<[f32; 3]> {
    let (json_str, bin) = glb_chunks(glb);
    let meshes_pos = json_str.find(r#""meshes":["#).unwrap();
    let body_slice = &json_str[meshes_pos..];
    let col_key = r#""COLOR_0":"#;
    let col_pos = body_slice
        .find(col_key)
        .expect("Body primitive must expose COLOR_0 attribute")
        + col_key.len();
    let acc_idx: usize = body_slice[col_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let acc_obj = extract_accessor_json(json_str, acc_idx);
    let bv_key = r#""bufferView":"#;
    let bv_pos = acc_obj.find(bv_key).unwrap() + bv_key.len();
    let bv_idx: usize = acc_obj[bv_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let (off, len) = parse_buffer_view(json_str, bv_idx);
    let raw = &bin[off..off + len];
    assert_eq!(raw.len() % 12, 0, "COLOR_0 VEC3 f32 byte length must be multiple of 12");
    raw.chunks_exact(12)
        .map(|c| {
            [
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
                f32::from_le_bytes(c[8..12].try_into().unwrap()),
            ]
        })
        .collect()
}

fn extract_named_morph_sparse_deltas(glb: &[u8], target_name: &str) -> Vec<(u32, Vec3)> {
    let (json_str, bin) = glb_chunks(glb);
    let tn_key = r#""targetNames":["#;
    let tn_start = json_str.find(tn_key).expect("missing targetNames") + tn_key.len();
    let tn_end = tn_start + json_str[tn_start..].find(']').unwrap();
    let names: Vec<&str> = json_str[tn_start..tn_end]
        .split(',')
        .map(|s| s.trim().trim_matches('"'))
        .collect();
    let target_idx = names
        .iter()
        .position(|&n| n == target_name)
        .unwrap_or_else(|| panic!("morph target '{target_name}' missing from {names:?}"));

    let targets_key = r#""targets":["#;
    let t_start = json_str.find(targets_key).expect("missing targets") + targets_key.len();
    let mut cur = &json_str[t_start..];
    let mut pos_acc_idx = None;
    for i in 0..=target_idx {
        let open = cur.find('{').unwrap();
        let close = cur.find('}').unwrap();
        if i == target_idx {
            let obj = &cur[open..=close];
            let p_key = r#""POSITION":"#;
            let p_pos = obj.find(p_key).unwrap() + p_key.len();
            pos_acc_idx = Some(
                obj[p_pos..]
                    .split([',', '}'])
                    .next()
                    .unwrap()
                    .parse::<usize>()
                    .unwrap(),
            );
        }
        cur = &cur[close + 1..];
    }
    let acc_obj = extract_accessor_json(json_str, pos_acc_idx.unwrap());
    let sp_pos = acc_obj
        .find(r#""sparse":{"count":"#)
        .unwrap_or_else(|| panic!("morph target '{target_name}' has zero sparse entries: {acc_obj}"));
    let sp_slice = &acc_obj[sp_pos + r#""sparse":{"count":"#.len()..];
    let sp_count: usize = sp_slice.split(',').next().unwrap().parse().unwrap();

    let idx_marker = r#""indices":{"bufferView":"#;
    let idx_pos = sp_slice.find(idx_marker).unwrap() + idx_marker.len();
    let idx_bv: usize = sp_slice[idx_pos..].split(',').next().unwrap().parse().unwrap();

    let val_marker = r#""values":{"bufferView":"#;
    let val_pos = sp_slice.find(val_marker).unwrap() + val_marker.len();
    let val_bv: usize = sp_slice[val_pos..].split([',', '}']).next().unwrap().parse().unwrap();

    let (idx_off, idx_len) = parse_buffer_view(json_str, idx_bv);
    let (val_off, val_len) = parse_buffer_view(json_str, val_bv);
    assert_eq!(idx_len, sp_count * 4);
    assert_eq!(val_len, sp_count * 12);

    let idx_raw = &bin[idx_off..idx_off + idx_len];
    let val_raw = &bin[val_off..val_off + val_len];
    (0..sp_count)
        .map(|k| {
            let vi = u32::from_le_bytes(idx_raw[k * 4..k * 4 + 4].try_into().unwrap());
            let dx = f32::from_le_bytes(val_raw[k * 12..k * 12 + 4].try_into().unwrap());
            let dy = f32::from_le_bytes(val_raw[k * 12 + 4..k * 12 + 8].try_into().unwrap());
            let dz = f32::from_le_bytes(val_raw[k * 12 + 8..k * 12 + 12].try_into().unwrap());
            (vi, vec3(dx, dy, dz))
        })
        .collect()
}

fn mean_rgb_for_chart(human: &GrownHuman, colors: &[[f32; 3]], chart: SkinChartRegion) -> ([f32; 3], usize) {
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for (m, c) in human.skin_masks.iter().zip(colors) {
        if m.chart == chart {
            sum[0] += f64::from(c[0]);
            sum[1] += f64::from(c[1]);
            sum[2] += f64::from(c[2]);
            n += 1;
        }
    }
    if n == 0 {
        ([0.0; 3], 0)
    } else {
        let inv = 1.0 / n as f64;
        ([(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32], n)
    }
}

fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn body_primitive_exports_color_0_preserving_pelvic_mucosa_lips_and_areola() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let drive = PelvicTissueDrive {
        perfusion: 0.90,
        engorgement: 0.85,
        compliance_scale: 0.78,
        moisture: 0.80,
        temp_delta_c: 0.6,
        color_shift: 0.85,
        pelvic_floor_tone: 0.20,
    };
    let human = basis.build_archetype(
        cage,
        Archetype::SlimAthleticFemale,
        true,
        &drive,
        &BuildOptions::default(),
    );
    let rig = FacialMuscleRig::build(&human);

    for embed_tex in [true, false] {
        let opts = GlbExportOptions {
            embed_matsynth_textures: embed_tex,
            ..GlbExportOptions::default()
        };
        let glb = export_rigged_glb(&human, Some(&rig), &[], &opts).expect("GLB export");
        let summary = validate_glb_bytes(&glb).expect("GLB validation");
        assert_eq!(summary.body_vertex_count, human.positions.len());

        let cols = extract_body_color_0(&glb);
        assert_eq!(cols.len(), human.positions.len());
        assert!(
            cols.iter().all(|c| c.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))),
            "all COLOR_0 values must be finite in [0, 1]"
        );

        let (body_rgb, body_n) = mean_rgb_for_chart(&human, &cols, SkinChartRegion::Body);
        let (muc_rgb, muc_n) = mean_rgb_for_chart(&human, &cols, SkinChartRegion::PelvicMucosa);
        let (lip_rgb, lip_n) = mean_rgb_for_chart(&human, &cols, SkinChartRegion::Lips);
        let (are_rgb, are_n) = mean_rgb_for_chart(&human, &cols, SkinChartRegion::Areola);
        assert!(body_n > 1000 && muc_n > 50 && lip_n > 20 && are_n > 10);

        let d_muc = rgb_dist(body_rgb, muc_rgb);
        let d_lip = rgb_dist(body_rgb, lip_rgb);
        let d_are = rgb_dist(body_rgb, are_rgb);
        println!(
            "COLOR_0 (tex={embed_tex}): Body={body_rgb:?}({body_n}) Mucosa={muc_rgb:?}({muc_n}, d={d_muc:.3}) Lips={lip_rgb:?}({lip_n}, d={d_lip:.3}) Areola={are_rgb:?}({are_n}, d={d_are:.3})"
        );
        let min_muc = if embed_tex { 0.10 } else { 0.05 };
        assert!(
            d_muc > min_muc,
            "PelvicMucosa COLOR_0 must stay distinct from Body (tex={embed_tex}, d={d_muc:.4})"
        );
        assert!(
            d_lip > 0.08,
            "Lips COLOR_0 must stay distinct from Body (tex={embed_tex}, d={d_lip:.4})"
        );
        assert!(
            d_are > 0.05,
            "Areola COLOR_0 must stay distinct from Body (tex={embed_tex}, d={d_are:.4})"
        );
        // Rosier hue on mucosa & lips: G/R ratio strictly lower than neutral body skin.
        assert!(muc_rgb[1] / muc_rgb[0].max(1e-4) < body_rgb[1] / body_rgb[0].max(1e-4) - 0.05);
        assert!(lip_rgb[1] / lip_rgb[0].max(1e-4) < body_rgb[1] / body_rgb[0].max(1e-4) - 0.05);
    }
}

#[test]
fn export_rigged_glb_with_pelvic_morph_targets_female_and_male() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let build_opts = BuildOptions::default();

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let human = basis.build_archetype(
            cage,
            arch,
            true,
            &PelvicTissueDrive::default(),
            &build_opts,
        );
        let rig = FacialMuscleRig::build(&human);
        let pelvic_morphs = compute_pelvic_morph_targets(cage, basis, arch, &build_opts);
        assert_eq!(pelvic_morphs.len(), 2);

        let opts = GlbExportOptions {
            pelvic_morph_targets: pelvic_morphs,
            ..GlbExportOptions::default()
        };
        let glb = export_rigged_glb(&human, Some(&rig), &[], &opts).expect("pelvic GLB export");
        let summary = validate_glb_bytes(&glb).expect("pelvic GLB validation");
        assert_eq!(
            summary.morph_target_count, 10,
            "{}: expected 8 FACS + 2 pelvic morph targets",
            arch.label()
        );

        for tname in ["pelvis_engorgement", "pelvis_floor_tone"] {
            let sparse = extract_named_morph_sparse_deltas(&glb, tname);
            assert!(
                sparse.len() >= 16,
                "{}/{tname}: expected >= 16 non-zero sparse vertices, got {}",
                arch.label(),
                sparse.len()
            );
            let mut max_disp = 0.0f32;
            for &(vi, d) in &sparse {
                assert!((vi as usize) < human.positions.len());
                assert!(d.is_finite(), "{}/{tname}: non-finite delta at v={vi}", arch.label());
                max_disp = max_disp.max(d.length());
            }
            println!(
                "Pelvic morph {}/{tname}: sparse_verts={}, max_disp={:.4} m",
                arch.label(),
                sparse.len(),
                max_disp
            );
            let (min_disp, max_bound) = match (arch, tname) {
                (Archetype::MuscularMale, "pelvis_engorgement") => (0.10f32, 0.40f32),
                _ => (1e-3f32, 0.025f32),
            };
            assert!(
                max_disp > min_disp && max_disp < max_bound,
                "{}/{tname}: unexpected max_disp={max_disp} (expected {min_disp}..{max_bound})",
                arch.label()
            );
        }
    }
}

fn extract_body_joints_and_weights(glb: &[u8]) -> (Vec<[u8; 4]>, Vec<[f32; 4]>) {
    let (json_str, bin) = glb_chunks(glb);
    let meshes_pos = json_str.find(r#""meshes":["#).unwrap();
    let body_slice = &json_str[meshes_pos..];

    let j_key = r#""JOINTS_0":"#;
    let j_pos = body_slice.find(j_key).expect("missing JOINTS_0") + j_key.len();
    let j_acc_idx: usize = body_slice[j_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let j_acc = extract_accessor_json(json_str, j_acc_idx);
    let j_bv_pos = j_acc.find(r#""bufferView":"#).unwrap() + r#""bufferView":"#.len();
    let j_bv: usize = j_acc[j_bv_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let (j_off, j_len) = parse_buffer_view(json_str, j_bv);
    let joints: Vec<[u8; 4]> = bin[j_off..j_off + j_len]
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();

    let w_key = r#""WEIGHTS_0":"#;
    let w_pos = body_slice.find(w_key).expect("missing WEIGHTS_0") + w_key.len();
    let w_acc_idx: usize = body_slice[w_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let w_acc = extract_accessor_json(json_str, w_acc_idx);
    let w_bv_pos = w_acc.find(r#""bufferView":"#).unwrap() + r#""bufferView":"#.len();
    let w_bv: usize = w_acc[w_bv_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let (w_off, w_len) = parse_buffer_view(json_str, w_bv);
    let weights: Vec<[f32; 4]> = bin[w_off..w_off + w_len]
        .chunks_exact(16)
        .map(|c| {
            [
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
                f32::from_le_bytes(c[8..12].try_into().unwrap()),
                f32::from_le_bytes(c[12..16].try_into().unwrap()),
            ]
        })
        .collect();

    (joints, weights)
}

fn extract_skin_ibms(glb: &[u8]) -> Vec<[f32; 16]> {
    let (json_str, bin) = glb_chunks(glb);
    let ibm_key = r#""inverseBindMatrices":"#;
    let ibm_pos = json_str.find(ibm_key).expect("missing inverseBindMatrices") + ibm_key.len();
    let acc_idx: usize = json_str[ibm_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let acc_obj = extract_accessor_json(json_str, acc_idx);
    let bv_pos = acc_obj.find(r#""bufferView":"#).unwrap() + r#""bufferView":"#.len();
    let bv_idx: usize = acc_obj[bv_pos..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let (off, len) = parse_buffer_view(json_str, bv_idx);
    assert_eq!(len % 64, 0, "IBM MAT4 byte length must be multiple of 64");
    bin[off..off + len]
        .chunks_exact(64)
        .map(|chunk| {
            let mut m = [0.0f32; 16];
            for k in 0..16 {
                m[k] = f32::from_le_bytes(chunk[k * 4..k * 4 + 4].try_into().unwrap());
            }
            m
        })
        .collect()
}

#[test]
fn export_pelvic_secondary_joints_25_with_color_0_and_pelvic_morph_alignment() {
    // Backward compatibility: default must remain false (21 joints).
    assert!(!GlbExportOptions::default().include_pelvic_secondary_joints);

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let build_opts = BuildOptions::default();

    for arch in [Archetype::SlimAthleticFemale, Archetype::MuscularMale] {
        let human = basis.build_archetype(
            cage,
            arch,
            true,
            &PelvicTissueDrive::default(),
            &build_opts,
        );
        let rig = FacialMuscleRig::build(&human);
        let pelvic_morphs =
            compute_pelvic_morph_targets_for_human(&human, cage, basis, arch, &build_opts);

        let opts = GlbExportOptions {
            include_pelvic_secondary_joints: true,
            pelvic_morph_targets: pelvic_morphs,
            ..GlbExportOptions::default()
        };
        let glb = export_rigged_glb(&human, Some(&rig), &[], &opts)
            .expect("25-joint pelvic GLB export must succeed");
        let summary = validate_glb_bytes(&glb).expect("25-joint pelvic GLB validation must pass");

        assert_eq!(
            summary.joint_count,
            BONE_COUNT + 4,
            "{}: expected 25 joints (21 + 4 pelvic secondary)",
            arch.label()
        );
        assert_eq!(summary.joint_count, 25);
        assert_eq!(summary.morph_target_count, 10);
        assert_eq!(summary.body_vertex_count, human.positions.len());

        let (json_str, _) = glb_chunks(&glb);
        for jname in ["PelvisFloor", "ShaftBase", "ShaftTip", "Scrotum"] {
            assert!(
                json_str.contains(&format!(r#""name":"{jname}""#)),
                "{}: missing secondary joint node '{jname}'",
                arch.label()
            );
        }

        // Verify node 0 (Pelvis) parents all 4 secondary joints (21, 22, 23, 24).
        let pelvis_start = json_str
            .find(r#""nodes":[{"name":"Pelvis""#)
            .expect("missing top-level nodes[0] Pelvis");
        let pelvis_end = pelvis_start + json_str[pelvis_start..].find('}').unwrap();
        let pelvis_node = &json_str[pelvis_start..=pelvis_end];
        for sec_idx in ["21", "22", "23", "24"] {
            assert!(
                pelvis_node.contains(sec_idx),
                "{}: Pelvis node must parent secondary joint {sec_idx}: {pelvis_node}",
                arch.label()
            );
        }

        // Verify 25 exact finite IBMs.
        let ibms = extract_skin_ibms(&glb);
        assert_eq!(ibms.len(), 25);
        for (ji, ibm) in ibms.iter().enumerate() {
            assert!(
                ibm.iter().all(|v| v.is_finite()),
                "{}: non-finite IBM at joint {ji}",
                arch.label()
            );
            assert!((ibm[0] - 1.0).abs() < 1e-6 && (ibm[5] - 1.0).abs() < 1e-6);
            assert!((ibm[10] - 1.0).abs() < 1e-6 && (ibm[15] - 1.0).abs() < 1e-6);
            if ji >= BONE_COUNT {
                // Pelvic secondary joints must have reasonable world Y around crotch/pelvis (~0.5..1.1 m).
                let head_y = -ibm[13];
                assert!(
                    (0.45..1.25).contains(&head_y),
                    "{}: secondary joint {ji} unexpected head_y={head_y}",
                    arch.label()
                );
            }
        }

        // Verify smooth local vertex skin weights on secondary joints.
        let (joints, weights) = extract_body_joints_and_weights(&glb);
        assert_eq!(joints.len(), human.positions.len());
        assert_eq!(weights.len(), human.positions.len());
        let mut sec_counts = [0usize; 4];
        for (vi, (j, w)) in joints.iter().zip(&weights).enumerate() {
            let sum: f32 = w.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-3,
                "{}: unnormalized weights sum={sum} at vertex {vi}",
                arch.label()
            );
            for k in 0..4 {
                assert!(
                    usize::from(j[k]) < 25,
                    "{}: joint index {} >= 25 at vertex {vi}",
                    arch.label(),
                    j[k]
                );
                if usize::from(j[k]) >= BONE_COUNT && w[k] > 0.02 {
                    sec_counts[usize::from(j[k]) - BONE_COUNT] += 1;
                }
            }
        }
        println!(
            "Secondary pelvic joints ({}): counts [PelvisFloor={}, ShaftBase={}, ShaftTip={}, Scrotum={}]",
            arch.label(),
            sec_counts[0],
            sec_counts[1],
            sec_counts[2],
            sec_counts[3]
        );
        assert!(
            sec_counts[0] >= 20,
            "{}: PelvisFloor should smoothly weight >= 20 vertices, got {}",
            arch.label(),
            sec_counts[0]
        );
        if arch == Archetype::MuscularMale {
            assert!(
                sec_counts[1] >= 15 && sec_counts[2] >= 15 && sec_counts[3] >= 15,
                "MuscularMale: ShaftBase/ShaftTip/Scrotum must each weight >= 15 vertices, got {:?}",
                sec_counts
            );
        }

        // Verify COLOR_0 alignment & distinctness alongside 25-joint rig.
        let cols = extract_body_color_0(&glb);
        assert_eq!(cols.len(), human.positions.len());
        let (body_rgb, body_n) = mean_rgb_for_chart(&human, &cols, SkinChartRegion::Body);
        let (muc_rgb, muc_n) = mean_rgb_for_chart(&human, &cols, SkinChartRegion::PelvicMucosa);
        assert!(body_n > 1000 && muc_n > 50);
        assert!(
            rgb_dist(body_rgb, muc_rgb) > 0.08,
            "{}: COLOR_0 PelvicMucosa must stay distinct from Body",
            arch.label()
        );

        // Verify pelvis_engorgement & pelvis_floor_tone sparse morph vertex alignment:
        // every displaced vertex must lie strictly inside the anatomical pelvic envelope.
        let h = genny_v5::measure_height(&human.rest_positions).unwrap_or(1.72);
        for tname in ["pelvis_engorgement", "pelvis_floor_tone"] {
            let sparse = extract_named_morph_sparse_deltas(&glb, tname);
            assert!(sparse.len() >= 16);
            let mut misaligned = 0usize;
            for &(vi, delta) in &sparse {
                let p = human.rest_positions[vi as usize];
                assert!(delta.is_finite());
                // Strictly inside pelvic region (no head/arm/foot bleed from index permutation).
                if p.x.abs() > 0.16 || p.y < 0.28 * h || p.y > 0.64 * h {
                    misaligned += 1;
                }
            }
            assert_eq!(
                misaligned, 0,
                "{}/{tname}: found {misaligned} morph delta vertices outside pelvic envelope!",
                arch.label()
            );
        }
    }
}

#[test]
fn export_pelvic_micro_rig_31_joints_male_and_female() {
    use genny_v5::pelvic_micro_rig::{
        FEMALE_MICRO_JOINT_NAMES, MALE_MICRO_JOINT_NAMES, MICRO_JOINT_COUNT,
    };

    // Backward compatibility: default must remain false (21 joints).
    assert!(!GlbExportOptions::default().include_pelvic_micro_rig);

    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let build_opts = BuildOptions::default();

    for (arch, expected_names) in [
        (Archetype::MuscularMale, &MALE_MICRO_JOINT_NAMES),
        (Archetype::SlimAthleticFemale, &FEMALE_MICRO_JOINT_NAMES),
    ] {
        let human = basis.build_archetype(
            cage,
            arch,
            true,
            &PelvicTissueDrive::default(),
            &build_opts,
        );
        let rig = FacialMuscleRig::build(&human);
        let opts = GlbExportOptions {
            include_pelvic_micro_rig: true,
            ..GlbExportOptions::default()
        };

        let glb = export_rigged_glb(&human, Some(&rig), &[], &opts)
            .expect("31-joint PelvicMicroRig GLB export must succeed");
        let summary = validate_glb_bytes(&glb)
            .expect("31-joint PelvicMicroRig GLB validation must pass");

        assert_eq!(
            summary.joint_count,
            BONE_COUNT + MICRO_JOINT_COUNT,
            "{}: expected 31 joints (21 + 10 PelvicMicroRig)",
            arch.label()
        );
        assert_eq!(summary.joint_count, 31);
        assert_eq!(summary.body_vertex_count, human.positions.len());

        let (json_str, _) = glb_chunks(&glb);
        for &jname in expected_names {
            assert!(
                json_str.contains(&format!(r#""name":"{jname}""#)),
                "{}: missing 31-joint micro-rig node '{jname}'",
                arch.label()
            );
        }

        // Verify Pelvis (node 0) roots the micro-rig hierarchy.
        let pelvis_start = json_str
            .find(r#""nodes":[{"name":"Pelvis""#)
            .expect("missing top-level nodes[0] Pelvis");
        let pelvis_end = pelvis_start + json_str[pelvis_start..].find('}').unwrap();
        let pelvis_node = &json_str[pelvis_start..=pelvis_end];
        assert!(
            pelvis_node.contains("21"),
            "{}: Pelvis node must parent PelvisFloor (21): {pelvis_node}",
            arch.label()
        );

        // Verify 31 exact finite IBMs.
        let ibms = extract_skin_ibms(&glb);
        assert_eq!(ibms.len(), 31);
        for (ji, ibm) in ibms.iter().enumerate() {
            assert!(
                ibm.iter().all(|v| v.is_finite()),
                "{}: non-finite IBM at joint {ji}",
                arch.label()
            );
            assert!((ibm[0] - 1.0).abs() < 1e-6 && (ibm[5] - 1.0).abs() < 1e-6);
            assert!((ibm[10] - 1.0).abs() < 1e-6 && (ibm[15] - 1.0).abs() < 1e-6);
            if ji >= BONE_COUNT {
                let head_y = -ibm[13];
                assert!(
                    (0.45..1.25).contains(&head_y),
                    "{}: micro joint {ji} unexpected head_y={head_y}",
                    arch.label()
                );
            }
        }

        // Verify smooth normalized vertex skin weights across the 10 micro-joints.
        let (joints, weights) = extract_body_joints_and_weights(&glb);
        assert_eq!(joints.len(), human.positions.len());
        assert_eq!(weights.len(), human.positions.len());
        let mut micro_counts = [0usize; MICRO_JOINT_COUNT];
        for (vi, (j, w)) in joints.iter().zip(&weights).enumerate() {
            let sum: f32 = w.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-3,
                "{}: unnormalized weights sum={sum} at vertex {vi}",
                arch.label()
            );
            for k in 0..4 {
                assert!(
                    usize::from(j[k]) < 31,
                    "{}: joint index {} >= 31 at vertex {vi}",
                    arch.label(),
                    j[k]
                );
                if usize::from(j[k]) >= BONE_COUNT && w[k] > 0.02 {
                    micro_counts[usize::from(j[k]) - BONE_COUNT] += 1;
                }
            }
        }
        println!(
            "31-joint PelvicMicroRig ({}): {:?} -> counts {:?}",
            arch.label(),
            expected_names,
            micro_counts
        );
        let covered_joints = micro_counts.iter().filter(|&&c| c >= 10).count();
        assert_eq!(
            covered_joints, MICRO_JOINT_COUNT,
            "{}: all 10 micro-joints must smoothly weight >= 10 vertices, got {:?}",
            arch.label(),
            micro_counts
        );
    }
}
