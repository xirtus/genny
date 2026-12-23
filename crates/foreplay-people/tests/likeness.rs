// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reading faces off models, and mixing them.

use foreplay_people::basis::Basis;
use foreplay_people::body_fit::FitMesh;
use foreplay_people::face_fit::{FaceOptions, fit_marked_face};
use foreplay_people::face_mix::{FacePart, mix_faces, part_vertices};
use foreplay_people::scan_cast::{SCAN_CAST, scan_person};
use foreplay_people::scan_face::ScanFaces;

type V = [f32; 3];

fn skin(face: &[f32]) -> Vec<V> {
    let mut v = Basis::builtin().base.clone();
    ScanFaces::builtin().add_into(&mut v, face, 1.0);
    v
}

fn off(a: V, b: V) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt() * 1000.0
}

/// Average distance over the front of the face, mm, once size and place are taken out.
fn apart(a: &[V], b: &[V]) -> f32 {
    let front: Vec<usize> = [FacePart::Brows, FacePart::Eyes, FacePart::Nose, FacePart::Cheeks, FacePart::Mouth, FacePart::Chin]
        .iter()
        .flat_map(|p| part_vertices(*p))
        .map(|i| i as usize)
        .collect();
    let n = front.len() as f32;
    let mid = |v: &[V]| -> V { std::array::from_fn(|k| front.iter().map(|&i| v[i][k]).sum::<f32>() / n) };
    let (ma, mb) = (mid(a), mid(b));
    let wide = |v: &[V], m: V| front.iter().map(|&i| off(v[i], m).powi(2)).sum::<f32>().sqrt();
    let s = wide(b, mb) / wide(a, ma);
    front.iter().map(|&i| off(std::array::from_fn(|k| (a[i][k] - ma[k]) * s + mb[k]), b[i])).sum::<f32>() / n
}

/// A model of the face in another mesh: every triangle in four, larger, turned and moved.
fn model(v: &[V]) -> (FitMesh, impl Fn(V) -> V) {
    let turned = |p: V| -> V {
        let (s, c) = 0.3f32.sin_cos();
        let q = [p[0] * 1.04, (p[1] - 1.6) * 1.04, p[2] * 1.04];
        [c * q[0] + s * q[2] + 0.2, q[1] + 1.7, -s * q[0] + c * q[2] - 0.1]
    };
    let mut m = FitMesh { positions: vec![], triangles: vec![] };
    for t in &Basis::builtin().triangles {
        let p = t.map(|i| v[i as usize]);
        if p[0][1] < 1.40 {
            continue;
        }
        // points inside the triangle, so that none of the corners is one of ours
        let mix = |a: f32, b: f32| -> V { turned(std::array::from_fn(|k| p[0][k] * (1.0 - a - b) + p[1][k] * a + p[2][k] * b)) };
        let first = m.positions.len() as u32;
        m.positions.extend([mix(0.0, 0.0), mix(1.0, 0.0), mix(0.0, 1.0), mix(0.5, 0.0), mix(0.5, 0.5), mix(0.0, 0.5)]);
        m.triangles.extend([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]].map(|t| t.map(|i: u32| i + first)));
    }
    (m, turned)
}

#[test]
fn a_face_is_read_off_a_model() {
    let faces = ScanFaces::builtin();
    for (seed, sex) in [(5u64, 0.0f32), (11, 1.0), (23, 0.0), (42, 1.0)] {
        let truth = skin(&faces.random(seed, sex, 1.0));
        let (m, turned) = model(&truth);
        // someone clicks the eye corners, the nose and the chin, a few millimetres off
        let marks: Vec<(usize, V)> = [1548usize, 1548 + 2886, 2759, 2834]
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let p = turned(truth[i]);
                (i, [p[0] + 0.004 * (k as f32 - 1.5), p[1] - 0.003, p[2] + 0.002])
            })
            .collect();
        let clock = std::time::Instant::now();
        let f = fit_marked_face(&m, &marks, sex, &FaceOptions::default()).unwrap();
        let (was, is) = (apart(&skin(&faces.average(sex, [1.0; 4])), &truth), apart(&skin(&f.face), &truth));
        println!("face {seed}: {was:.2} mm from the average, {is:.2} from the fit; skin {:.2} to {:.2} mm; size {:.3}, unusual {:.2}, {:?}", f.before_mm, f.after_mm, f.size, f.unusual, clock.elapsed());
        assert!(f.after_mm < 0.5 && is < 0.45 * was && is < 1.2, "{seed}: {is} of {was}");
    }
}

#[test]
fn features_mix_and_the_rest_stays() {
    let at = |n: &str| scan_person(n).unwrap().face_numbers();
    let (base, other) = (at(SCAN_CAST[1].name), at(SCAN_CAST[0].name));
    let (a, b) = (skin(&base), skin(&other));
    let mean = |x: &[V], y: &[V], p: FacePart| {
        let i = part_vertices(p);
        i.iter().map(|&i| off(x[i as usize], y[i as usize])).sum::<f32>() / i.len() as f32
    };
    let clock = std::time::Instant::now();
    for part in FacePart::ALL {
        let new = skin(&mix_faces(&base, &[(part, &other, 1.0)]));
        let (all, left) = (mean(&a, &b, part), mean(&new, &b, part));
        let rest: Vec<String> = FacePart::ALL
            .iter()
            .filter(|p| **p != part)
            .map(|p| format!("{} {:.1}/{:.1}", p.name(), mean(&new, &a, *p), mean(&b, &a, *p)))
            .collect();
        println!("{} ({} points): {all:.2} mm apart, {left:.2} after; moved {}", part.name(), part_vertices(part).len(), rest.join(", "));
        assert!(left < 0.45 * all, "{}: {left} of {all}", part.name());
    }
    println!("{:?}", clock.elapsed());
    // nothing asked, nothing changed; everything asked, the other face
    assert_eq!(mix_faces(&base, &[]), base);
    let all: Vec<_> = FacePart::ALL.iter().map(|p| (*p, other.as_slice(), 1.0)).collect();
    let new = skin(&mix_faces(&base, &all));
    assert!(apart(&new, &b) < 0.1, "{}", apart(&new, &b));
}

/// The whole way: someone with a body and a face of their own stands somewhere as a plain mesh, and
/// comes back as numbers, body and face.
#[test]
fn a_whole_person_is_read_off_a_model() {
    use foreplay_people::body_fit::{FitOptions, fit};
    use foreplay_people::face_fit::{Likeness, fit_face};
    use foreplay_people::{Person, PersonRecipe};
    let truth = ScanFaces::builtin().random(77, 0.0, 1.0);
    let mut r = PersonRecipe::woman(9, 1.68, 63.0);
    r.scan_face = 1.0;
    let who = Person::with_scan_face(&r, &truth).unwrap();
    let mesh = |p: &Person| FitMesh { positions: p.body.rest_positions.clone(), triangles: p.triangles().to_vec() };
    let body = fit(&mesh(&who), &FitOptions { sex: Some(0.0), rounds: 3, ..FitOptions::default() }).unwrap();
    let face = fit_face(&body, &FaceOptions::default()).unwrap();
    let like = Likeness::new(&body.preset, &face);
    let again = Likeness::from_text(&like.to_text());
    assert_eq!(again.to_text(), like.to_text());
    let back = again.person(1).unwrap();
    let average = Person::with_scan_face(&r, &ScanFaces::builtin().average(0.0, [1.0; 4])).unwrap();
    let was = apart(&average.body.rest_positions, &who.body.rest_positions);
    let is = apart(&back.body.rest_positions, &who.body.rest_positions);
    println!("whole person: {was:.2} mm to {is:.2}; skin {:.2} to {:.2}; size {:.3}", face.before_mm, face.after_mm, face.size);
    // the skin lies on the model's; single points may still sit a little beside their twins
    assert!(face.after_mm < 0.3 && is < 0.7 * was && is < 0.9, "{is} of {was}");
}

#[test]
fn people_mix_by_a_line() {
    use foreplay_people::face_fit::Likeness;
    use foreplay_people::face_mix::mix_people;
    let all: Vec<(&str, Likeness)> = SCAN_CAST.iter().map(|p| (p.name, p.likeness().unwrap())).collect();
    let find = |n: &str| all.iter().find(|p| p.0 == n).map(|p| &p.1);
    let (own, same) = (scan_person("Freya").unwrap().person().unwrap(), all[1].1.person(2).unwrap());
    let far = own.body.rest_positions.iter().zip(&same.body.rest_positions).map(|(a, b)| off(*a, *b)).sum::<f32>() / own.body.rest_positions.len() as f32;
    println!("Freya from her numbers is {far:.2} mm away; {:.1} and {:.1} kg", own.mass_kg, same.mass_kg);
    assert!(all[1].0 == "Freya" && far < 2.0, "{far}");
    let new = mix_people("Freya nose=Paloma eyes=Yuna*0.6 body=Mina*0.5 skin=Imani*0.3", find).unwrap();
    assert!(new.person(4).is_ok());
    assert!(mix_people("Freya nose=Nobody", find).is_err() && mix_people("Freya tail=Yuna", find).is_err());
}

/// Heads that an artist sculpted (Blender Studio, CC0), so nothing our numbers were made for.
#[test]
fn a_sculpted_head_is_read_too() {
    for sex in [0.0f32, 1.0] {
        let mut truth = Basis::builtin().base.clone();
        foreplay_people::basis::HeadSculpts::builtin().add_into(&mut truth, sex, 1.0);
        let (m, turned) = model(&truth);
        let marks: Vec<(usize, V)> = [1548usize, 1548 + 2886, 2759, 2834].iter().map(|&i| (i, turned(truth[i]))).collect();
        let f = fit_marked_face(&m, &marks, sex, &FaceOptions::default()).unwrap();
        let was = apart(&skin(&ScanFaces::builtin().average(sex, [1.0; 4])), &truth);
        println!("sculpt {sex}: skin {:.2} to {:.2} mm, points {was:.2} to {:.2}, unusual {:.2}", f.before_mm, f.after_mm, apart(&skin(&f.face), &truth), f.unusual);
        assert!(f.after_mm < 0.5 * f.before_mm);
    }
}
