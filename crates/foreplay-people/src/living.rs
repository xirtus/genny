// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Living skin on a [`Person`]: it slides and folds over the moving body, and
//! shows what [`Vitals`] says the body is going through.
//!
//! ```no_run
//! use foreplay_people::{LivingSkin, Motion, Person};
//! use foreplay_skin::{Drive, Surroundings};
//!
//! let hero = Person::random(3).unwrap();
//! let mut skin = LivingSkin::new(&hero);
//! // Each frame: what they do, the pose, then the skin on top of it.
//! skin.vitals.step(1.0 / 60.0, &Drive::run(3.5), &Surroundings::mild());
//! let body = hero.animate(Motion::Run, 0.2).unwrap();
//! let positions = skin.settle(&body); // draw these
//! # let _ = positions;
//! ```

use crate::basis::Basis;
use crate::motion::Motion;
use crate::person::Person;
use foreplay_anatomy::pose::{PoseSpec, Side};
use foreplay_skin::{
    PerRegion, Physique, REGIONS, SkinMesh, SkinRegion, SkinSlide, SlideTuning, Strain, VeinMap,
    Vitals, Wrinkles, strain,
};

/// Separate dials for every reaction; 1 is true to life, 0 is off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinControls {
    /// How freely skin slides over the body.
    pub slide: f32,
    /// How deep folds and wrinkles get.
    pub wrinkles: f32,
    pub flush: f32,
    pub sweat: f32,
    pub veins: f32,
    pub goosebumps: f32,
}

impl Default for SkinControls {
    fn default() -> Self {
        Self {
            slide: 1.0,
            wrinkles: 1.0,
            flush: 1.0,
            sweat: 1.0,
            veins: 1.0,
            goosebumps: 1.0,
        }
    }
}

/// What a renderer needs at one skin vertex.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SkinVertex {
    /// Blood: 0 normal, 1 deep flush, -1 drained pale.
    pub flush: f32,
    /// Raw cold redness, 0..1.
    pub nip: f32,
    /// Water, g/m^2.
    pub water: f32,
    /// Goosebumps, 0..1.
    pub goose: f32,
    /// How full the veins are, 0..1.
    pub veins: f32,
}

/// A person's skin, alive. One per person; keeps its state between frames.
#[derive(Clone, Debug)]
pub struct LivingSkin {
    pub controls: SkinControls,
    /// Heart, breath, heat and what the skin shows of them.
    pub vitals: Vitals,
    pub mesh: SkinMesh,
    pub folds: Wrinkles,
    /// Stretch and squeeze from the last [`LivingSkin::settle`].
    pub strain: Vec<Strain>,
    /// The veins under this skin, in the rest pose.
    pub veins: VeinMap,
    slide: SkinSlide,
    /// The four strongest regions of every vertex.
    regions: Vec<[(u8, f32); 4]>,
    spacing: Vec<f32>,
    age: f32,
}

impl LivingSkin {
    /// Skin for this person, rested, in their rest pose.
    #[must_use]
    pub fn new(person: &Person) -> Self {
        let basis = Basis::builtin();
        let r = &person.recipe;
        let hard = regions(basis);
        let plain = SkinMesh::new(person.rest_skin(), basis.triangles.clone(), vec![0.0; hard.len()]);
        let soft = blend_regions(&plain, &hard);
        let of = |f: &dyn Fn(SkinRegion) -> f32| -> Vec<f32> { soft.iter().map(|w| mix(w, &PerRegion::of(f))).collect() };
        let mut slack = of(&|r| r.traits().slack);
        let mut spacing = of(&|r| r.traits().crease);
        let normals = normals(&basis.base, &basis.triangles);
        for (i, p) in basis.base.iter().enumerate() {
            match hard[i] {
                // Faces are moved by their own muscles, and the pads of the
                // hand and foot are tied down so they can grip.
                SkinRegion::Face => slack[i] = 0.0,
                SkinRegion::Hands | SkinRegion::Feet if normals[i][1] < -0.5 => slack[i] *= 0.15,
                _ => {}
            }
            // The points of the elbows have the loosest skin of all.
            for e in ["l_lowarm", "r_lowarm"] {
                let d = distance(*p, joint(basis, e));
                let near = (1.0 - d / 0.075).clamp(0.0, 1.0);
                slack[i] = slack[i].max(0.022 * near);
            }
        }
        // Softer, fatter bodies fold in fewer, broader folds.
        let broad = 1.0 + 1.6 * (r.body_fat - 0.18).max(0.0);
        for s in &mut spacing {
            *s *= broad;
        }
        plain.soften(&mut slack, 2);
        let mut mesh = SkinMesh::new(plain.rest, plain.triangles, slack);
        let poses: Vec<_> = easy_poses(person).iter().filter_map(|p| person.pose(p).ok()).collect();
        mesh.relax(&poses.iter().map(Vec::as_slice).collect::<Vec<_>>());
        Self {
            controls: SkinControls::default(),
            vitals: Vitals::new(Physique {
                mass_kg: person.mass_kg,
                height_m: person.height_m,
                body_fat: r.body_fat,
                sex: r.sex,
                fitness: (0.45 + 0.6 * (r.muscle - 1.0) - 0.9 * (r.body_fat - 0.22)).clamp(0.05, 0.95),
                ..Physique::default()
            }),
            folds: Wrinkles::new(&mesh),
            strain: vec![Strain::default(); mesh.rest.len()],
            veins: VeinMap::new(&crate::skin_veins::skin_veins(person)),
            slide: SkinSlide::new(&mesh, SlideTuning::default()),
            regions: soft,
            spacing,
            age: 0.0,
            mesh,
        }
    }

    /// Age in years: older skin is looser and folds sooner.
    pub fn set_age(&mut self, years: f32) {
        self.vitals.who.age_years = years;
        self.age = ((years - 30.0) / 50.0).clamp(0.0, 1.0);
    }

    /// Lays the skin over the posed body (from [`Person::skin`],
    /// [`Person::animate`] or Jiggle) and returns the positions to draw.
    pub fn settle(&mut self, body: &[[f32; 3]]) -> &[[f32; 3]] {
        self.slide.tuning.slide = self.controls.slide * (1.0 + 0.5 * self.age);
        self.slide.solve(&self.mesh, body);
        self.strain = strain(&self.mesh, self.slide.positions());
        self.folds.depth = 0.55 * self.controls.wrinkles;
        self.folds.update(&self.mesh, &self.strain, &self.spacing, self.age, 6);
        self.slide.positions()
    }

    /// How far the skin at `vertex` has slid over `body` (as given to
    /// [`LivingSkin::settle`]), metres.
    #[must_use]
    pub fn slide_of(&self, body: &[[f32; 3]], vertex: usize) -> [f32; 3] {
        let p = self.slide.positions()[vertex];
        [0, 1, 2].map(|k| p[k] - body[vertex][k])
    }

    /// Starts over from glued skin, for a cut to a new pose.
    pub fn reset(&mut self) {
        self.slide.reset(&self.mesh);
    }

    /// What each vertex shows now.
    #[must_use]
    pub fn look(&self) -> Vec<SkinVertex> {
        let s = &self.vitals.skin;
        let c = &self.controls;
        self.regions
            .iter()
            .map(|w| SkinVertex {
                flush: mix(w, &s.flush) * c.flush,
                nip: mix(w, &s.nip) * c.flush,
                water: mix(w, &s.water) * c.sweat,
                goose: (mix(w, &s.goose) * c.goosebumps).min(1.5),
                veins: (mix(w, &s.veins) * c.veins).min(1.5),
            })
            .collect()
    }

    /// The main region of every vertex.
    pub fn region(&self, vertex: usize) -> SkinRegion {
        SkinRegion::ALL[self.regions[vertex][0].0 as usize]
    }
}

/// The everyday poses skin has settled into: standing, arms half raised, and
/// elbows, knees, hips and fingers a little bent.
fn easy_poses(person: &Person) -> Vec<PoseSpec> {
    let stand = Motion::Idle.pose(&person.anatomy, 0.0);
    let mut bent = stand.clone();
    for b in ["ulna", "radius"] {
        bent.rotate_side(b, Side::Left, [0.0, 1.0, 0.0], -45.0);
        bent.rotate_side(b, Side::Right, [0.0, 1.0, 0.0], -45.0);
    }
    for side in [Side::Left, Side::Right] {
        bent.rotate_side("tibia", side, [1.0, 0.0, 0.0], 50.0);
        bent.rotate_side("femur", side, [1.0, 0.0, 0.0], -40.0);
    }
    vec![Motion::TPose.pose(&person.anatomy, 0.0), stand, bent]
}

fn mix(w: &[(u8, f32); 4], v: &PerRegion) -> f32 {
    w.iter().map(|&(r, w)| v.0[r as usize] * w).sum()
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn joint(b: &Basis, name: &str) -> [f32; 3] {
    b.joints
        .iter()
        .position(|j| j.name == name)
        .map_or([0.0; 3], |i| b.joint_rest[i])
}

fn normals(p: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut n = vec![[0.0f32; 3]; p.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let (u, v) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
        let f = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &i in t {
            for k in 0..3 {
                n[i as usize][k] += f[k];
            }
        }
    }
    for v in &mut n {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        *v = v.map(|x| x / l);
    }
    n
}

/// The region of every vertex, read off the mean body: which joint moves it,
/// and on the trunk and head where it lies.
pub(crate) fn regions(b: &Basis) -> Vec<SkinRegion> {
    let n = normals(&b.base, &b.triangles);
    let knees = [joint(b, "l_lowleg"), joint(b, "r_lowleg")];
    let (hip, shoulder) = (joint(b, "l_upleg")[1], joint(b, "l_uparm")[1]);
    // Landmark heights between the hip joints and the shoulder joints.
    let up = |t: f32| hip + (shoulder - hip) * t;
    (0..b.base.len())
        .map(|i| {
            let p = b.base[i];
            let k = (0..8).fold(0, |m, k| if b.skin_weights[i][k] > b.skin_weights[i][m] { k } else { m });
            let name = b.joints[b.skin_joints[i][k] as usize].name.as_str();
            let part = name.trim_start_matches("l_").trim_start_matches("r_");
            if part.starts_with("c_neck") {
                return SkinRegion::Neck;
            }
            if part.starts_with("c_head") || part.starts_with("c_jaw") || part.starts_with("eye") || part.starts_with("c_t") {
                return if p[1] > 1.655 && p[1] < 1.71 && p[2] > 0.055 {
                    SkinRegion::Forehead
                } else if p[2] > 0.03 && p[1] < 1.665 || p[1] < 1.56 && p[2] > -0.01 || p[0].abs() > 0.072 && p[1] < 1.65 {
                    SkinRegion::Face
                } else if p[1] < 1.55 {
                    SkinRegion::Neck
                } else {
                    SkinRegion::Scalp
                };
            }
            if part.starts_with("uparm") {
                return SkinRegion::UpperArms;
            }
            if part.starts_with("lowarm") {
                return SkinRegion::Forearms;
            }
            if ["wrist", "thumb", "index", "middle", "ring", "pinky"].iter().any(|s| part.starts_with(s)) {
                return if part.starts_with("wrist_twist") { SkinRegion::Forearms } else { SkinRegion::Hands };
            }
            if ["foot", "tal", "sub", "trans", "ball"].iter().any(|s| part.starts_with(s)) {
                return SkinRegion::Feet;
            }
            if (part.starts_with("upleg") || part.starts_with("lowleg")) && knees.iter().any(|&q| distance(p, q) < 0.085) {
                return SkinRegion::Knees;
            }
            if part.starts_with("lowleg") {
                return SkinRegion::Calves;
            }
            if part.starts_with("upleg") && p[1] < up(-0.08) {
                return SkinRegion::Thighs;
            }
            let back = n[i][2] < -0.1 || p[2] < 0.0 && n[i][2] < 0.35;
            if p[1] < up(0.18) {
                SkinRegion::Hips
            } else if p[1] > up(0.98) {
                SkinRegion::Shoulders
            } else if back {
                if p[1] < up(0.52) { SkinRegion::LowerBack } else { SkinRegion::UpperBack }
            } else if p[1] < up(0.58) {
                SkinRegion::Belly
            } else {
                SkinRegion::Chest
            }
        })
        .collect()
}

/// Lets regions run into each other over a few centimetres.
fn blend_regions(mesh: &SkinMesh, hard: &[SkinRegion]) -> Vec<[(u8, f32); 4]> {
    let mut w = vec![[0.0f32; REGIONS]; hard.len()];
    for (w, r) in w.iter_mut().zip(hard) {
        w[*r as usize] = 1.0;
    }
    for _ in 0..14 {
        w = (0..w.len())
            .map(|i| {
                let near = mesh.neighbours(i);
                let k = 0.5 / near.len().max(1) as f32;
                let mut o = w[i].map(|x| 0.5 * x);
                for &(j, _) in near {
                    for (o, x) in o.iter_mut().zip(&w[j as usize]) {
                        *o += k * x;
                    }
                }
                o
            })
            .collect();
    }
    w.iter()
        .map(|w| {
            let mut order: Vec<u8> = (0..REGIONS as u8).collect();
            order.sort_by(|a, b| w[*b as usize].total_cmp(&w[*a as usize]));
            let best = [0, 1, 2, 3].map(|k| (order[k], w[order[k] as usize]));
            let sum: f32 = best.iter().map(|b| b.1).sum::<f32>().max(1e-6);
            best.map(|(r, w)| (r, w / sum))
        })
        .collect()
}
