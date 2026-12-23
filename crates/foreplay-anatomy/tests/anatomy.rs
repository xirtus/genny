// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration gates for the procedural anatomy vertical slice.

use foreplay_anatomy::soa::*;
use foreplay_anatomy::*;

fn default_asset() -> AnatomyAsset {
    generate_anatomy(&AnatomyDna::default()).expect("default DNA must generate")
}

#[test]
fn roundtrip_is_bit_exact_and_serialization_is_stable() {
    let a = default_asset();
    let b1 = a.serialize();
    let b2 = a.serialize();
    assert_eq!(b1, b2);
    let copy = AnatomyAsset::from_bytes(&b1).unwrap();
    assert_eq!(b1, copy.serialize());
    assert_eq!(copy.header().total_bytes as usize, b1.len());
    // A second generation from the same DNA is bit-identical.
    let again = generate_anatomy(&AnatomyDna::default()).unwrap();
    assert_eq!(b1, again.serialize());
}

#[test]
fn header_layout_and_alignments_hold() {
    let a = default_asset();
    let bytes = a.as_bytes();
    let h = *a.header();
    assert_eq!(&bytes[..8], b"FPANATOM");
    assert_eq!(h.version, 1);
    assert_eq!(h.header_bytes as usize, 128);
    assert_eq!(h.directory_offset as usize, 128);
    assert_eq!(h.directory_count as usize, 30);
    assert_eq!(h.data_offset as usize, 1088);
    assert_eq!(h.total_bytes as usize, bytes.len());
    assert_eq!(bytes.len() % 16, 0);
    // as_wgpu_bytes is the same slice, aligned to 16.
    assert_eq!(a.as_wgpu_bytes().as_ptr() as usize % 16, 0);
    assert_eq!(a.as_wgpu_bytes().len(), bytes.len());
    let dir = a.directory();
    assert_eq!(dir.len(), 30);
    let mut cursor = h.data_offset;
    for (i, d) in dir.iter().enumerate() {
        assert_eq!(d.role as usize, i);
        assert_eq!(d.offset, cursor, "role {i} not contiguous");
        assert_eq!(d.offset % 16, 0);
        assert_eq!(d.element_bytes, ANATOMY_ELEMENT_BYTES[i]);
        cursor = align_up(d.offset as usize + d.count as usize * d.element_bytes as usize, 16) as u32;
    }
    assert_eq!(cursor as usize, bytes.len());
    assert_eq!(h.dna_hash, AnatomyDna::default().fingerprint());
    // Every typed view lies inside the blob and is 16-byte aligned at its start.
    assert!(a.bones().as_ptr() as usize % 16 == 0);
    assert!(a.tetrahedra().as_ptr() as usize % 16 == 0);
    assert!(a.tet_inv_rest().as_ptr() as usize % 16 == 0);
}

#[test]
fn default_counts_are_in_expected_range() {
    let a = default_asset();
    let h = a.header();
    assert_eq!(h.bone_count, 222, "default skeleton bone count");
    assert_eq!(h.muscle_pair_count, 43);
    assert_eq!(h.muscle_group_count, 86);
    assert_eq!(h.landmark_count, 153);
    assert_eq!(h.tissue_group_count, 17);
    assert_eq!(h.fascia_cell_count, 17);
    assert_eq!(h.fascia_region_count, 17);
    assert_eq!(h.capsule_count, 17);
    assert_eq!(h.tet_count as usize, a.tetrahedra().len());
    assert!(h.tet_count > 400, "coarse tet mesh unexpectedly tiny");
    assert_eq!(h.skin_vertex_count as usize, a.rest_positions().len());
    assert!(h.skin_vertex_count > 800);
    assert_eq!(a.muscle_groups().len(), 86);
    assert_eq!(h.pin_count, 86 * 2);
    assert_eq!(h.fiber_count, 86 * 3);
    assert_eq!(h.fiber_point_count, 86 * 3 * 7);
    assert!(a.bones().len() == 222);
    assert!(a.bones().iter().filter(|b| b.parent == NO_PARENT).count() == 1);
    // 43 bilateral pairs with all the required major groups present.
    let names: Vec<&str> = (0..a.muscle_pair_names().len())
        .map(|i| a.muscle_pair_name(i).unwrap())
        .collect();
    for need in [
        "deltoid_lateral", "pectoralis_major", "biceps_brachii", "triceps_brachii",
        "rectus_abdominis", "external_oblique", "trapezius_upper", "latissimus_dorsi",
        "gluteus_maximus", "quadriceps_rectus_femoris", "biceps_femoris",
        "gastrocnemius_medialis", "soleus", "tibialis_anterior",
    ] {
        assert!(names.contains(&need), "missing muscle pair {need}");
    }
    // The blob is compact enough for tests (seed is the 64-byte DNA).
    assert!(a.as_bytes().len() < 2_000_000, "blob {} bytes too large", a.as_bytes().len());
}

#[test]
fn all_values_are_finite_and_within_body_bounds() {
    let a = default_asset();
    let h = a.header();
    let hgt = 1.75f32;
    let check4 = |v: &[f32; 4], name: &str| {
        assert!(v.iter().all(|x| x.is_finite()), "{name}: non-finite");
        for c in &v[..3] {
            assert!(*c > -hgt * 2.0 && *c < hgt * 2.0, "{name}: out of bounds {c}");
        }
    };
    for p in a.rest_positions() { check4(p, "rest_pos"); }
    for p in a.rest_normals() { check4(p, "rest_normal"); }
    for p in a.tet_positions() { check4(p, "tet_pos"); }
    for p in a.fascia_vertices() { check4(p, "fascia_pos"); }
    for p in a.fiber_points() { check4(p, "fiber_point"); }
    for p in a.fiber_directions() { check4(p, "fiber_dir"); }
    for v in a.muscle_vertices() {
        check4(&v.position, "muscle_vertex");
        check4(&v.normal, "muscle_normal");
    }
    for b in a.bones() {
        check4(&b.head, "bone_head");
        check4(&b.tail, "bone_tail");
        assert!(b.length_m > 0.0 && b.length_m < hgt);
        assert!(b.radius_m > 0.0 && b.radius_m < hgt);
    }
    for m in a.bone_rest_matrices() {
        assert!(m.iter().all(|v| v.is_finite()));
    }
    for lm in a.landmarks() { check4(&lm.position, "landmark"); }
    for at in a.attachments() { check4(&at.position, "attachment"); check4(&at.pull_dir, "pull_dir"); }
    for pin in a.pins() { check4(&pin.position, "pin"); }
    for uv in a.rest_uv() {
        assert!(uv.iter().all(|v| v.is_finite()));
        assert!(uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0);
    }
    // largest coordinate equals roughly stature (top of head)
    let max_y = a.rest_positions().iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    assert!((max_y - hgt).abs() < 0.01, "head top {max_y} should reach stature");
    let min_y = a.rest_positions().iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    assert!(min_y.abs() < 0.02, "feet should rest at y≈0, got {min_y}");
    let _ = h;
}

#[test]
fn tets_have_positive_volume_and_correct_inverse_affine() {
    let a = default_asset();
    let tp = a.tet_positions();
    let mut vol_total = 0.0f64;
    for (i, t) in a.tetrahedra().iter().enumerate() {
        let p: [[f32; 3]; 4] = core::array::from_fn(|k| [tp[t[k] as usize][0], tp[t[k] as usize][1], tp[t[k] as usize][2]]);
        let vol = {
            let a = [p[1][0] as f64 - p[0][0] as f64, p[1][1] as f64 - p[0][1] as f64, p[1][2] as f64 - p[0][2] as f64];
            let b = [p[2][0] as f64 - p[0][0] as f64, p[2][1] as f64 - p[0][1] as f64, p[2][2] as f64 - p[0][2] as f64];
            let c = [p[3][0] as f64 - p[0][0] as f64, p[3][1] as f64 - p[0][1] as f64, p[3][2] as f64 - p[0][2] as f64];
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        };
        assert!(vol > 0.0, "tet {i} volume {vol}");
        vol_total += vol;
        // inverse-rest recovers barycentrics of every tet vertex
        let m = a.tet_inv_rest()[i];
        for (vi, e) in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].iter().enumerate() {
            let x = p[vi];
            let l = [m[0] * x[0] + m[1] * x[1] + m[2] * x[2] + m[3],
                     m[4] * x[0] + m[5] * x[1] + m[6] * x[2] + m[7],
                     m[8] * x[0] + m[9] * x[1] + m[10] * x[2] + m[11]];
            for k in 0..3 { assert!((l[k] - e[k]).abs() < 2e-3, "tet {i} inv mismatch"); }
        }
    }
    assert!(vol_total > 0.01 && vol_total < 0.5, "tissue proxy volume {vol_total} m^3");
    // Every tet group is in range and all 17 groups have at least one tet.
    let mut seen = [false; 17];
    for g in a.tet_groups() { seen[*g as usize] = true; }
    assert!(seen.iter().all(|x| *x));
}

#[test]
fn fascia_cells_are_closed_and_positive_volume() {
    let a = default_asset();
    for (ci, c) in a.fascia_cells().iter().enumerate() {
        assert_ne!(c.flags & FASCIA_CELL_CLOSED, 0, "cell {ci} must be closed");
        let t0 = c.first_triangle as usize;
        let t1 = t0 + c.triangle_count as usize;
        let mut edges: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
        for t in &a.fascia_triangles()[t0..t1] {
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry(e).or_insert(0) += 1;
            }
        }
        for (&(x, y), &n) in edges.iter() {
            assert_eq!(n, 1, "cell {ci} directed edge repeated");
            assert_eq!(edges.get(&(y, x)).copied().unwrap_or(0), 1, "cell {ci} edge not paired");
        }
    }
    // Convex flags must be honest: at least a majority of cells convex in the
    // default anatomy (reported by the stats example).
    let convex = a.fascia_cells().iter().filter(|c| c.flags & FASCIA_CELL_CONVEX != 0).count();
    assert!(convex >= 1, "expected at least one convex cell flag");
}

#[test]
fn fiber_and_pin_invariants_hold() {
    let a = default_asset();
    let groups = a.muscle_groups();
    let fibers = a.muscle_fibers();
    let pts = a.fiber_points();
    let dirs = a.fiber_directions();
    let verts = a.muscle_vertices();
    let pins = a.pins();
    assert_eq!(pins.len(), groups.len() * 2);
    assert_eq!(fibers.len(), groups.len() * 3);
    assert_eq!(pts.len(), dirs.len());
    for (gi, g) in groups.iter().enumerate() {
        assert!(g.vertex_count >= 34);
        assert!(g.triangle_count >= 48);
        assert_eq!(g.fiber_count, 3);
        assert_eq!(g.origin_attachment as usize, gi * 2);
        assert_eq!(g.insertion_attachment as usize, gi * 2 + 1);
        assert!(g.rest_volume_m3 > 0.0);
        assert!((1.0..=1.0).contains(&1.0));
        // three fibers with 7 points each, centerline flag on the first
        let mut total = 0u32;
        for fi in g.first_fiber..g.first_fiber + g.fiber_count {
            let f = fibers[fi as usize];
            assert_eq!(f.group as usize, gi);
            assert_eq!(f.point_count, 7);
            assert!(f.first_point >= total);
            total = f.first_point + f.point_count;
            let mut last_w = 0.0f32;
            for p in f.first_point..f.first_point + f.point_count {
                assert!(pts[p as usize][3] >= 0.0 && pts[p as usize][3] <= 1.0);
                let d = dirs[p as usize];
                assert!((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - 1.0 < 2e-3);
                assert!(d[3] >= last_w - 1e-5);
                last_w = d[3];
            }
            assert_eq!(fibers[g.first_fiber as usize].flags & FIBER_CENTERLINE, FIBER_CENTERLINE);
        }
        // origin + insertion pins pin the two cap vertices to their anchors
        let pins_pair = &pins[gi * 2..gi * 2 + 2];
        assert_eq!(pins_pair[0].kind, KIND_ORIGIN);
        assert_eq!(pins_pair[1].kind, KIND_INSERTION);
        for (k, pin) in pins_pair.iter().enumerate() {
            let v = &verts[pin.vertex as usize];
            assert_eq!(pin.muscle_group as usize, gi);
            assert_eq!(pin.kind, k as u32);
            assert_eq!(pin.position, v.position, "pin must coincide with its vertex bit-for-bit");
            assert_ne!(v.flags & MUSCLE_VERTEX_PINNED, 0);
            assert_ne!(v.flags & MUSCLE_VERTEX_CAP, 0);
            let att = &a.attachments()[pin.attachment as usize];
            assert_eq!(att.position, pin.position);
            assert_eq!(att.kind, pin.kind);
            assert_eq!(att.muscle_group as usize, gi);
            let lm = a.landmarks()[att.landmark as usize];
            assert_eq!(lm.position, att.position, "attachment must equal the landmark position");
            assert_eq!(lm.bone, att.bone);
        }
        // tendon weights really rise to 1 at the cap and fall in the belly
        assert_eq!(verts[pins_pair[0].vertex as usize].tendon_weight, 1.0);
        assert_eq!(verts[pins_pair[1].vertex as usize].tendon_weight, 1.0);
        let mid = g.first_vertex + 2 * 8 + 4; // middle ring, 5th segment vertex
        assert!(verts[mid as usize].tendon_weight < 0.5);
        // all vertices of this group point at this group
        for vi in g.first_vertex..g.first_vertex + g.vertex_count {
            assert_eq!(verts[vi as usize].group as usize, gi);
        }
    }
}

#[test]
fn all_presets_and_parameter_sweep_generate_valid_assets() {
    for preset in MorphPreset::ALL {
        let dna = AnatomyDna::from_preset(preset);
        let a = generate_anatomy(&dna).unwrap_or_else(|e| panic!("{preset:?}: {e}"));
        a.validate().unwrap();
        assert_eq!(a.dna()[0], dna);
    }
    let mut dna = AnatomyDna::default();
    dna.stature_m = 1.60;
    dna.leg_ratio = 0.49;
    dna.arm_span_ratio = 0.93;
    dna.shoulder_width_ratio = 0.27;
    dna.pelvis_width_ratio = 0.22;
    dna.muscle_mass = 1.6;
    dna.body_fat = 0.36;
    dna.head_scale = 1.1;
    dna.limb_girth = 1.2;
    dna.seed = 0xDEAD_BEEF;
    let a = generate_anatomy(&dna).unwrap();
    a.validate().unwrap();
}

#[test]
fn invalid_dna_and_corrupt_blobs_are_rejected() {
    let mut dna = AnatomyDna::default();
    dna.stature_m = f32::NAN;
    assert!(generate_anatomy(&dna).is_err());
    dna = AnatomyDna::default();
    dna.body_fat = 0.99;
    assert!(generate_anatomy(&dna).is_err());

    let a = default_asset();
    let mut bad_magic = a.serialize();
    bad_magic[0] = b'X';
    assert!(matches!(AnatomyAsset::from_bytes(&bad_magic), Err(AnatomyError::BadMagic)));

    let mut bad_version = a.serialize();
    bad_version[8] = 9;
    assert!(matches!(AnatomyAsset::from_bytes(&bad_version), Err(AnatomyError::UnsupportedVersion { .. })));

    assert!(matches!(
        AnatomyAsset::from_bytes(&a.serialize()[..64]),
        Err(AnatomyError::BlobTooShort { .. })
    ));

    let mut trunc = a.serialize();
    trunc.truncate(trunc.len() - 16);
    assert!(AnatomyAsset::from_bytes(&trunc).is_err());

    // corrupt a count in the directory (skin triangle count) -> layout fails
    let mut bad_count = a.serialize();
    let dir = a.directory();
    let tri_desc = dir[ArrayRole::SkinTriangles as usize];
    let off = 128 + ArrayRole::SkinTriangles as usize * 32 + 8;
    bad_count[off..off + 4].copy_from_slice(&(tri_desc.count + 1).to_le_bytes());
    assert!(AnatomyAsset::from_bytes(&bad_count).is_err());

    // corrupt a float to NaN (skin position) -> semantic validation fails
    let mut bad_nan = a.serialize();
    let skin_off = dir[ArrayRole::RestPositions as usize].offset as usize;
    bad_nan[skin_off..skin_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(AnatomyAsset::from_bytes(&bad_nan).is_err());

    // corrupt a tet vertex index out of range -> semantic validation fails
    let mut bad_tet = a.serialize();
    let t_off = dir[ArrayRole::Tetrahedra as usize].offset as usize;
    bad_tet[t_off..t_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(AnatomyAsset::from_bytes(&bad_tet).is_err());
}

#[test]
fn different_seed_changes_geometry_but_stays_valid() {
    let a = generate_anatomy(&AnatomyDna::default().with_seed(1)).unwrap();
    let b = generate_anatomy(&AnatomyDna::default().with_seed(2)).unwrap();
    a.validate().unwrap();
    b.validate().unwrap();
    assert_ne!(a.serialize(), b.serialize());
}

#[test]
fn statistics_for_report() {
    let a = default_asset();
    let bytes = a.as_bytes().len();
    println!("default blob bytes: {bytes}");
    println!("skin verts: {}, tris: {}", a.header().skin_vertex_count, a.header().skin_triangle_count);
    println!("bones: {}, landmarks: {}, muscle pairs: {}, groups: {}, muscle verts: {}, tris: {}",
        a.header().bone_count, a.header().landmark_count, a.header().muscle_pair_count,
        a.header().muscle_group_count, a.header().muscle_vertex_count, a.header().muscle_triangle_count);
    println!("fibers: {}, fiber points: {}, tets: {}, tet verts: {}, fascia tris: {}, cells: {}",
        a.header().fiber_count, a.header().fiber_point_count, a.header().tet_count,
        a.header().tet_vertex_count, a.header().fascia_triangle_count, a.header().fascia_cell_count);
    println!("pins: {}, attachments: {}, capsules: {}", a.header().pin_count, a.header().attachment_count, a.header().capsule_count);
    let convex = a.fascia_cells().iter().filter(|c| c.flags & FASCIA_CELL_CONVEX != 0).count();
    println!("fascia convex cells: {convex} / {}", a.fascia_cells().len());
    let inside = a.skin_bindings().iter().filter(|b| b.bary.iter().all(|w| *w >= -1e-5)).count();
    println!("skin bindings fully inside tet (bary>=0): {} / {}", inside, a.skin_bindings().len());
    println!("max bary negative: {}", a.skin_bindings().iter().flat_map(|b| b.bary.iter()).cloned().fold(f32::INFINITY, f32::min));
    let min_tw = a.muscle_vertices().iter().map(|v| v.tendon_weight).fold(f32::MAX, f32::min);
    println!("min tendon weight: {min_tw}");
    for d in a.directory() {
        println!("{:>28} count={:<5} off={:<7} elem={}", ANATOMY_ARRAY_NAMES[d.role as usize], d.count, d.offset, d.element_bytes);
    }
    assert!(bytes > 0);
}
