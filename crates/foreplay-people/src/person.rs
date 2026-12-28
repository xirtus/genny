// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! [`PersonRecipe`] -> [`Person`]: a realistic, rigged, posable human.

use crate::basis::{Basis, SparseBlock};
use crate::body_form;
use crate::body_frame::{keep_frame, soft_nape, straight_front};
use crate::body_layers::BodyLayers;
use crate::body_shape::{BodyArea, BodyShape, BodyTape};
use crate::breast::free_breasts;
use crate::extremities::{self, LimbEnd};
use crate::face::{FaceMuscles, FACE_SHAPES};
use crate::life::{Hormones, Life};
use crate::measured;
use crate::motion::Motion;
use crate::outfit::{Outfit, Region};
use crate::resting::RestingFace;
use crate::scan_face::{SCAN_EXPRESSIONS, ScanExpression, ScanFaces};
use foreplay_anatomy::pose::{Affine, PoseSpec, skinning_matrices};
use foreplay_anatomy::rigged::{GennyBody, RigJoint, RiggedMesh, fit_dna, mhr_landmarks};
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, AnatomyError, generate_anatomy};

/// Body components used for body shape.
pub const BODY_COMPONENTS: usize = 20;
/// Head identity components (face shape).
pub const HEAD_COMPONENTS: usize = 20;

/// Everything that decides how a person looks. Cheap to copy and store.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonRecipe {
    /// Same seed, same person.
    pub seed: u64,
    /// 0 = female build .. 1 = male build (values between blend).
    pub sex: f32,
    /// Standing height, metres.
    pub height_m: f32,
    /// Body mass, kg. `None` keeps whatever the shape gives.
    pub mass_kg: Option<f32>,
    /// Body fat fraction (0.05..0.5), sets tissue density and Genny fat.
    pub body_fat: f32,
    /// Muscle mass multiplier for Genny's anatomy (1 = average).
    pub muscle: f32,
    /// How far from the average body the shape may wander (0 = mean body).
    pub variety: f32,
    /// How far from the average face (0 = mean face).
    pub face_variety: f32,
    /// Skin tone, 0 = very fair .. 1 = very deep.
    pub skin_tone: f32,
    /// How far the face moves toward the artist-sculpted CC0 heads
    /// (Blender Studio Human Base Meshes): 0 = the scan average, 1 = full.
    pub sculpted_head: f32,
    /// Head size against the body: 1 is a real adult's (about 7.6 heads
    /// tall), 0 the small-headed scan mean, more is stylised.
    pub head_size: f32,
    /// How much of the face is a scanned one ([`ScanFaces`]) picked by
    /// `seed`, `sex`, `face_variety` and body mass (heavier people have
    /// fuller faces): 0 = none, 1 = all of it, replacing
    /// the scan mean's own variety and `sculpted_head`.
    pub scan_face: f32,
    /// How far the body moves from the scans' average to what real adults of
    /// this height and weight measure (1 = all the way). Off for the named
    /// builds, which are drawn on the scan body, and without a `mass_kg`.
    pub measured: f32,
    /// How much of the sculpted form the body has: real breasts, chest
    /// muscles, collarbones and back instead of the scans' blurred ones
    /// (0 = none, 1 = all).
    pub sculpt: f32,
    /// Sliders per body area, on top of the height and mass above (the mass
    /// changes with them; [`Person::mass_kg`] is the result).
    pub body: BodyShape,
    /// Single muscles, tone, fat pads and bones, on top of the sliders.
    pub layers: BodyLayers,
    /// Set with [`PersonRecipe::set_hormones`]; `None` = typical for `sex`.
    pub hormones: Option<Hormones>,
    /// Set with [`PersonRecipe::set_life`]; `None` = an ordinary 30.
    pub life: Option<Life>,
}

impl Default for PersonRecipe {
    fn default() -> Self {
        Self {
            seed: 1,
            sex: 0.5,
            height_m: 1.70,
            mass_kg: None,
            body_fat: 0.25,
            muscle: 1.0,
            variety: 0.6,
            face_variety: 0.8,
            skin_tone: 0.35,
            sculpted_head: 1.0,
            head_size: 1.0,
            scan_face: 0.0,
            measured: 1.0,
            sculpt: 1.0,
            body: BodyShape::SCAN,
            layers: BodyLayers::NONE,
            hormones: None,
            life: None,
        }
    }
}

/// Small deterministic RNG (SplitMix64 + Box-Muller).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Standard normal.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

impl PersonRecipe {
    /// A random adult from everyday population ranges (heights by sex
    /// from adult anthropometric means, BMI about 19..33).
    pub fn random(seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let male = r.uniform() < 0.5;
        let sex = if male {
            0.9 + 0.1 * r.uniform()
        } else {
            0.1 * r.uniform()
        };
        let (h_mean, h_sd) = if male { (1.76, 0.07) } else { (1.63, 0.065) };
        let height_m = (h_mean + h_sd * r.normal().clamp(-2.5, 2.5)).clamp(1.45, 2.05);
        let bmi = (23.5 + 3.2 * r.normal().clamp(-1.4, 2.8)).clamp(18.5, 34.0);
        let body_fat = if male {
            0.10 + (bmi - 18.5) * 0.012
        } else {
            0.20 + (bmi - 18.5) * 0.013
        };
        Self {
            seed,
            sex,
            height_m,
            mass_kg: Some(bmi * height_m * height_m),
            body_fat: body_fat.clamp(0.06, 0.48),
            muscle: (1.0 + 0.12 * r.normal()).clamp(0.75, 1.35),
            variety: 0.6,
            face_variety: 0.85,
            // Fair to light tan for most, deep for about one in seven.
            skin_tone: {
                let t = r.uniform();
                if t < 0.85 {
                    0.1 + t * 0.44
                } else {
                    0.56 + (t - 0.85) * 2.2
                }
            },
            sculpted_head: 1.0,
            head_size: 1.0,
            scan_face: 0.0,
            measured: 1.0,
            sculpt: 1.0,
            body: BodyShape::SCAN,
            layers: BodyLayers::NONE,
            hormones: None,
            life: None,
        }
    }

    /// [`PersonRecipe::random`] with a face from real head scans
    /// ([`PersonRecipe::scan_face`]) and a skin tone that goes with it.
    pub fn random_scanned(seed: u64) -> Self {
        Self {
            scan_face: 1.0,
            skin_tone: ScanFaces::skin_tone(seed),
            ..Self::random(seed)
        }
    }

    /// An everyday woman of this height and mass.
    pub fn woman(seed: u64, height_m: f32, mass_kg: f32) -> Self {
        Self {
            seed,
            sex: 0.0,
            height_m,
            mass_kg: Some(mass_kg),
            body_fat: 0.28,
            ..Default::default()
        }
    }

    /// An everyday man of this height and mass.
    pub fn man(seed: u64, height_m: f32, mass_kg: f32) -> Self {
        Self {
            seed,
            sex: 1.0,
            height_m,
            mass_kg: Some(mass_kg),
            body_fat: 0.18,
            ..Default::default()
        }
    }

    /// Whole-body density, kg/m^3 (Siri two-compartment: fat 0.90, lean 1.10).
    pub fn density(&self) -> f32 {
        let f = self.body_fat.clamp(0.02, 0.7);
        1000.0 / (f / 0.90 + (1.0 - f) / 1.10)
    }

    /// Body and head coefficients for this recipe (mass not yet matched).
    fn coefficients(&self) -> ([f32; BODY_COMPONENTS], [f32; HEAD_COMPONENTS]) {
        let mut r = Rng::new(self.seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut body = [0.0f32; BODY_COMPONENTS];
        for (i, c) in body.iter_mut().enumerate() {
            // Higher components carry finer detail and get less spread.
            let sd = self.variety * if i < 6 { 0.8 } else { 0.55 };
            *c = sd * r.normal().clamp(-2.5, 2.5);
        }
        body[1] = build_axis_value(self.sex) + 0.25 * self.variety * r.normal().clamp(-2.0, 2.0);
        let mut head = [0.0f32; HEAD_COMPONENTS];
        for (i, c) in head.iter_mut().enumerate() {
            let sd = self.face_variety * if i < 8 { 0.75 } else { 0.55 };
            *c = sd * r.normal().clamp(-2.5, 2.5);
        }
        // MHR head components 0 and 1 carry most of the female/male face
        // difference (Persona's face work found a female head near -1.6, -1.4).
        let s = self.sex.clamp(0.0, 1.0);
        head[0] += -1.6 * (1.0 - s);
        head[1] += -1.4 * (1.0 - s);
        (body, head)
    }
}

/// MHR body component 1 runs female (+) to male (-); this is its value
/// for a sex setting (0 female .. 1 male), from Persona's fitted presets.
pub fn build_axis_value(sex: f32) -> f32 {
    1.8 * (1.0 - 2.0 * sex.clamp(0.0, 1.0))
}

/// Why a person could not be made.
#[derive(Debug)]
pub enum PersonError {
    Anatomy(AnatomyError),
    Pose(String),
}

impl std::fmt::Display for PersonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PersonError::Anatomy(e) => write!(f, "anatomy: {e:?}"),
            PersonError::Pose(s) => write!(f, "pose: {s}"),
        }
    }
}
impl std::error::Error for PersonError {}
impl From<AnatomyError> for PersonError {
    fn from(e: AnatomyError) -> Self {
        PersonError::Anatomy(e)
    }
}

/// A render-ready mesh, split on UV seams.
#[derive(Clone, Debug, Default)]
pub struct PersonMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Linear RGB per vertex: skin tone, painted clothes and hair.
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// The vertex of [`Person::skin`] each vertex is, or lies nearest to
    /// (real hands and feet have vertices of their own).
    pub source: Vec<u32>,
}

/// A realistic, rigged person on Genny's anatomy skeleton.
///
/// Space: metres, +Y up, +Z front (the person faces +Z), +X the person's
/// left, feet on y = 0 at rest.
#[derive(Clone, Debug)]
pub struct Person {
    pub recipe: PersonRecipe,
    pub body_coefficients: [f32; BODY_COMPONENTS],
    pub head_coefficients: [f32; HEAD_COMPONENTS],
    /// Genny anatomy (skeleton, muscles, tissue cage) fitted to this body.
    pub anatomy: AnatomyAsset,
    /// The skin, rigged to Genny's bones, in Genny's T-pose.
    pub body: GennyBody,
    /// Measured from the final mesh.
    pub mass_kg: f32,
    pub height_m: f32,
    /// Tape measurements of the finished body, in its scan rest pose.
    pub tape: BodyTape,
    /// Outfit and appearance (`Outfit::base_body` by default: plain skin and
    /// real toes, with no painted clothes or hair cap). Change it, then call
    /// [`Person::set_outfit`], or construct via [`Person::new_painted`] /
    /// [`Person::painted_crowd`] for street-distance painted crowd colours.
    pub outfit: Outfit,
    /// Hands with knuckles, tendons and nails in [`Person::mesh`] (on by
    /// default); off gives the scan's smooth gloves, for far-away crowds.
    pub real_hands: bool,
    /// Their face when they do nothing in particular, which they start out
    /// with ([`Person::set_resting_face`]).
    pub resting: RestingFace,
    regions: Vec<Region>,
    /// Rest skin -> Genny space scale (head uses it for expressions).
    head_scale: f32,
    face: [f32; FACE_SHAPES],
    /// Own expression shapes in place of the average ones.
    face_shapes: Option<std::sync::Arc<SparseBlock>>,
    scan_expression: [f32; SCAN_EXPRESSIONS],
    seam: SeamSplit,
}

#[derive(Clone, Debug, Default)]
struct SeamSplit {
    /// Source vertex of each render vertex.
    source: Vec<u32>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    /// One texture point per source vertex.
    uv_of: Vec<[f32; 2]>,
}

fn seam_split(b: &Basis) -> SeamSplit {
    let mut map = std::collections::HashMap::new();
    let mut s = SeamSplit {
        uv_of: vec![[0.0; 2]; b.base.len()],
        ..SeamSplit::default()
    };
    for (t, ut) in b.triangles.iter().zip(&b.uv_triangles) {
        for k in 0..3 {
            let key = (t[k], ut[k]);
            let next = s.source.len() as u32;
            let id = *map.entry(key).or_insert_with(|| {
                s.source.push(t[k]);
                s.uvs
                    .push(b.uvs.get(ut[k] as usize).copied().unwrap_or([0.0, 0.0]));
                next
            });
            s.indices.push(id);
        }
    }
    for (&v, &uv) in s.source.iter().zip(&s.uvs) {
        s.uv_of[v as usize] = uv;
    }
    s
}

/// MHR expression weights for `m`. A scanned face's lids already rest where
/// that person's do, so it goes without the scan mean's lid correction.
fn face_weights(m: &FaceMuscles, scan_face: f32) -> [f32; FACE_SHAPES] {
    let mut w = m.mhr_weights();
    for (k, raised) in [14, 15].into_iter().zip(m.levator_palpebrae) {
        let rest = FaceMuscles::LID_REST * (1.0 - raised.clamp(0.0, 1.0));
        w[k] = (w[k] - rest * scan_face.clamp(0.0, 1.0)).max(0.0);
    }
    w
}

fn y_range(v: &[[f32; 3]]) -> (f32, f32) {
    v.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
        (lo.min(p[1]), hi.max(p[1]))
    })
}

/// Enclosed volume, m^3.
pub fn mesh_volume(v: &[[f32; 3]], tris: &[[u32; 3]]) -> f32 {
    let s: f64 = tris
        .iter()
        .map(|t| {
            let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
            let cr = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            (a[0] * cr[0] + a[1] * cr[1] + a[2] * cr[2]) as f64
        })
        .sum();
    (s / 6.0).abs() as f32
}

/// Lets the pit of the stomach fall in under the ribs, as it does on thin
/// people: the shapes that take flesh off leave it standing out in front of
/// the breastbone. `t` 1 is about 1.6 cm.
fn hollow(skin: &mut [[f32; 3]], t: f32, scale: f32) {
    if t <= 0.0 {
        return;
    }
    // GUESS: place and size, by eye and by the profile of thin bodies.
    for p in skin.iter_mut() {
        let [x, y, z] = p.map(|c| c / scale);
        let up = (y - 1.165) / if y > 1.165 { 0.05 } else { 0.075 };
        let side = x / 0.11;
        let front = (z / 0.07).clamp(0.0, 1.0);
        let w = (-0.5 * (up * up + side * side)).exp() * front * front * (3.0 - 2.0 * front);
        p[2] -= 0.016 * t * w * scale;
    }
}

impl Person {
    /// A random everyday adult. Same seed, same person.
    pub fn random(seed: u64) -> Result<Self, PersonError> {
        Self::new(&PersonRecipe::random(seed))
    }

    /// A crowd of `n` different people (plain `base_body()` default).
    pub fn crowd(n: usize, seed: u64) -> Result<Vec<Self>, PersonError> {
        (0..n)
            .map(|i| Self::random(seed.wrapping_mul(1_000_003).wrapping_add(i as u64)))
            .collect()
    }

    /// Build a person with painted-on street-distance crowd clothes and hair.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn new_painted(recipe: &PersonRecipe) -> Result<Self, PersonError> {
        let mut person = Self::new(recipe)?;
        person.set_outfit(Outfit::random(recipe.seed, recipe.sex));
        Ok(person)
    }

    /// A crowd of `n` different people with painted-on street-distance crowd
    /// clothes and hair (opt-in legacy colour pass).
    ///
    /// # Errors
    /// If the anatomy fit fails for any member.
    pub fn painted_crowd(n: usize, seed: u64) -> Result<Vec<Self>, PersonError> {
        (0..n)
            .map(|i| {
                Self::new_painted(&PersonRecipe::random(
                    seed.wrapping_mul(1_000_003).wrapping_add(i as u64),
                ))
            })
            .collect()
    }

    /// Build a person from a recipe (about 10-30 ms). Defaults to
    /// [`Outfit::base_body`] (plain skin, real toes, no painted clothes or
    /// hair cap). Use [`Person::new_painted`] for painted crowd colours.
    pub fn new(recipe: &PersonRecipe) -> Result<Self, PersonError> {
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, None, None, true)
    }

    /// A person with this exact scanned face (up to
    /// [`IDENTITY`](crate::scan_face::IDENTITY) numbers) instead of one picked
    /// by the seed. `recipe.scan_face` still says how much of it to use.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn with_scan_face(recipe: &PersonRecipe, face: &[f32]) -> Result<Self, PersonError> {
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, Some(face), None, true)
    }

    /// A person with explicit body shape coefficients (for example from a
    /// tape-measure fit); the head still comes from the recipe. The
    /// recipe's `mass_kg` is not re-matched.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn from_body_coefficients(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, None, None, true)
    }

    /// As [`Person::from_body_coefficients`] for a body measured off a model:
    /// its limbs already have the model's own shape.
    pub(crate) fn from_measured(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, None, None, false)
    }

    /// [`Person::new`] with a last pass over the finished body before the
    /// skeleton is fitted: `finish(skin, joints)` gets the skin in the scan's
    /// rest pose (metres, basis vertex order) and the joints (basis order).
    /// Persona's muscle definition goes in here. `face` is as in
    /// [`Person::with_scan_face`].
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn sculpted(
        recipe: &PersonRecipe,
        face: Option<&[f32]>,
        finish: &dyn Fn(&mut [[f32; 3]], &[[f32; 3]]),
    ) -> Result<Self, PersonError> {
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, face, Some(finish), true)
    }

    /// As [`Person::from_body_coefficients`], with this exact scanned face.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn from_body_and_scan_face(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
        face: &[f32],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, Some(face), None, true)
    }

    fn build(
        recipe: &PersonRecipe,
        mut body_c: [f32; BODY_COMPONENTS],
        match_mass: Option<f32>,
        face: Option<&[f32]>,
        finish: Option<&dyn Fn(&mut [[f32; 3]], &[[f32; 3]])>,
        own_limbs: bool,
    ) -> Result<Self, PersonError> {
        let basis = Basis::builtin();
        let (_, mut head_c) = recipe.coefficients();
        let scanned = recipe.scan_face.clamp(0.0, 1.0);
        let mut scan_offsets = Vec::new();
        if scanned > 0.0 {
            let faces = ScanFaces::builtin();
            let mut own;
            let c = match face {
                Some(c) => c,
                None => {
                    own = faces.random(recipe.seed, recipe.sex, recipe.face_variety);
                    if let Some(kg) = recipe.mass_kg {
                        faces.set_weight(&mut own, kg / recipe.height_m.powi(2));
                    }
                    &own
                }
            };
            scan_offsets = vec![[0.0; 3]; basis.base.len()];
            faces.add_into(&mut scan_offsets, c, scanned);
            for h in &mut head_c {
                *h *= 1.0 - scanned;
            }
        }
        let sculpted = recipe.sculpted_head * (1.0 - scanned);
        let shape = |c: &[f32]| -> (Vec<[f32; 3]>, Vec<[f32; 3]>, f32) {
            let (mut v, mut j) = basis.evaluate(c, &head_c);
            if sculpted != 0.0 {
                crate::basis::HeadSculpts::builtin().add_into(&mut v, recipe.sex, sculpted);
            }
            for (p, d) in v.iter_mut().zip(&scan_offsets) {
                for a in 0..3 {
                    p[a] += d[a];
                }
            }
            if recipe.head_size != 0.0 {
                let means = basis.base.iter().chain(&basis.joint_rest);
                for (p, m) in v.iter_mut().chain(j.iter_mut()).zip(means) {
                    let d = crate::basis::head_size_offset(*m, recipe.sex);
                    for a in 0..3 {
                        p[a] += d[a] * recipe.head_size;
                    }
                }
            }
            let (lo, hi) = y_range(&v);
            let s = recipe.height_m / (hi - lo).max(1e-3);
            for p in v.iter_mut().chain(j.iter_mut()) {
                p[1] -= lo;
                for a in p.iter_mut() {
                    *a *= s;
                }
            }
            let vol = mesh_volume(&v, &basis.triangles);
            (v, j, vol)
        };
        // The survey's measurements hold for the sculpted bodies.
        let real = match match_mass {
            Some(kg) if recipe.sculpt > 0.0 && recipe.measured > 0.0 => BodyShape::SCAN.plus(
                &measured::correction(recipe.sex, recipe.height_m, kg),
                recipe.measured.min(1.0),
            ),
            _ => BodyShape::SCAN,
        };
        let l = &recipe.layers;
        let sculpt = recipe.sculpt.clamp(0.0, 1.0);
        let scale = recipe.height_m / crate::body_shape::MEAN_HEIGHT;
        let settle = |pos: &mut [[f32; 3]], joints: &mut [[f32; 3]], thinner: f32| {
            keep_frame(pos, joints, recipe.height_m, recipe.sex);
            body_form::apply(pos, joints, recipe.sex, sculpt, scale);
            // Thin people have less muscle too, and the sculpted man is a
            // strong one.
            let weaker = thinner * (0.3 + 0.2 * recipe.sex.clamp(0.0, 1.0)) * sculpt;
            crate::body_build::apply(pos, joints, recipe.sex, l.brawn - weaker, l.flesh - thinner);
            if own_limbs {
                crate::limb_form::centre_arms(pos, joints, sculpt);
            }
            hollow(pos, thinner.max(0.0) * (0.3 + 0.7 * recipe.sex.clamp(0.0, 1.0)), scale);
            if !real.is_scan() {
                real.apply(pos, joints);
            }
            mesh_volume(pos, &basis.triangles)
        };
        let (mut pos, mut joints, mut vol);
        if let Some(m) = match_mass {
            // Component 0 is overall mass. Below a light but healthy body it
            // folds the ribs in: from there on only flesh comes off, and
            // the ribs give way last of all.
            // GUESS: where that starts, in the component's own spread.
            const LIGHT: f32 = -1.6;
            let want = m / recipe.density();
            let mut build = |mass: f32, thinner: f32| {
                body_c[0] = mass;
                let (mut p, mut j, _) = shape(&body_c);
                let v = settle(&mut p, &mut j, thinner);
                (p, j, v)
            };
            let most = (1.5 + l.flesh).max(0.0);
            // Runs `x` from lighter to heavier until the volume is right.
            let mut find = |mut lo: f32, mut hi: f32, at: &dyn Fn(f32) -> (f32, f32)| {
                let (mut below, mut above) = (None, None);
                let mut best = None;
                for k in 0..24 {
                    // A straight line between the two ends, or halfway.
                    let x = match (below, above) {
                        (Some(a), Some(b)) if k % 3 != 2 => lo + (hi - lo) * (want - a) / (b - a),
                        _ => 0.5 * (lo + hi),
                    };
                    let (mass, thinner) = at(x);
                    let made: (_, _, f32) = build(mass, thinner);
                    let v = made.2;
                    best = Some(made);
                    if (v - want).abs() < 0.0005 * want {
                        break;
                    }
                    if v < want {
                        (lo, below) = (x, Some(v));
                    } else {
                        (hi, above) = (x, Some(v));
                    }
                }
                best.expect("at least one round")
            };
            let light = |thinner: f32| (LIGHT, thinner);
            (pos, joints, vol) = find(LIGHT, 3.5, &|x| (x, 0.0));
            if vol > 1.002 * want && most > 0.0 {
                (pos, joints, vol) = find(-most, 0.0, &|x| light(-x));
            }
            if vol > 1.002 * want {
                (pos, joints, vol) = find(-3.0, LIGHT, &|x| (x, most));
            }
        } else {
            (pos, joints, vol) = shape(&body_c);
            // Given coefficients (a fitted preset, a cast body) get the
            // same sculpted form as bodies made to a mass.
            if sculpt > 0.0 {
                vol = settle(&mut pos, &mut joints, 0.0);
            }
        }
        let shape_limbs = |pos: &mut [[f32; 3]], joints: &[[f32; 3]]| {
            let size = crate::limb_form::calf_strength(recipe).map(|c| c * sculpt);
            crate::limb_form::shape_calves(pos, joints, size);
        };
        let plain = recipe.body.is_scan() && recipe.layers.is_none();
        if !plain || match_mass.is_some() || finish.is_some() {
            // The bust goes on last: its chest wall is its own surface.
            let mut trunk = recipe.body;
            let [bigger, higher] = [BodyArea::Bust, BodyArea::BustLift].map(|a| {
                trunk.set(a, 0.0);
                0.01 * a.step_cm() * recipe.body.get(a) * scale
            });
            // Men get breasts only as far as the slider asks for them.
            let breasts = (1.0 - recipe.sex).max(bigger / (0.02 * scale)).min(1.0);
            if sculpt > 0.0 {
                trunk.apply(&mut pos, &mut joints);
                recipe.layers.apply(&mut pos, &mut joints);
                let own = 1.0 - recipe.sex.clamp(0.0, 1.0);
                body_form::resize_breasts(&mut pos, own, bigger, higher, scale);
            } else {
                // The named builds' small waists hollow the front under the
                // chest; take that out too.
                trunk.apply(&mut pos, &mut joints);
                straight_front(&mut pos, recipe.sex);
                recipe.layers.apply(&mut pos, &mut joints);
                soft_nape(&mut pos);
                free_breasts(&mut pos, breasts, bigger, higher);
            }
            if own_limbs {
                shape_limbs(&mut pos, &joints);
            }
            if let Some(f) = finish {
                f(&mut pos, &joints);
            }
            vol = mesh_volume(&pos, &basis.triangles);
        } else {
            // Every body gets its navel, even with nothing else changed.
            recipe.body.apply(&mut pos, &mut joints);
            if own_limbs {
                shape_limbs(&mut pos, &joints);
            }
        }
        let tape = BodyTape::measure(&pos, &joints);
        let rig = RiggedMesh {
            positions: pos,
            triangles: basis.triangles.clone(),
            joints: basis
                .joints
                .iter()
                .zip(&joints)
                .map(|(bj, &rest)| RigJoint {
                    name: bj.name.clone(),
                    parent: bj.parent,
                    rest,
                })
                .collect(),
            skin_joints: basis.skin_joints.iter().map(|j| j.map(u16::from)).collect(),
            skin_weights: basis.skin_weights.clone(),
        };
        let lm = mhr_landmarks(&rig)?;
        let mut base = AnatomyDna::default().with_seed(recipe.seed);
        base.body_fat = recipe.body_fat.clamp(0.04, 0.5);
        base.muscle_mass = recipe.muscle.clamp(0.6, 1.6);
        let dna = fit_dna(&lm, &base)?;
        let anatomy = generate_anatomy(&dna)?;
        let body = GennyBody::from_rigged(&anatomy, &rig)?;
        let (glo, ghi) = y_range(&body.rest_positions);
        let head_scale = (ghi - glo) / recipe.height_m;
        let outfit = Outfit::random(recipe.seed, recipe.sex).base_body();
        let regions = outfit.regions(&body.rest_positions);
        Ok(Person {
            recipe: *recipe,
            outfit,
            real_hands: true,
            regions,
            body_coefficients: body_c,
            head_coefficients: head_c,
            anatomy,
            body,
            mass_kg: vol * recipe.density(),
            height_m: recipe.height_m,
            tape,
            head_scale,
            face_shapes: None,
            face: face_weights(&RestingFace::of(recipe.seed).still(), recipe.scan_face),
            resting: RestingFace::of(recipe.seed),
            scan_expression: [0.0; SCAN_EXPRESSIONS],
            seam: seam_split(basis),
        })
    }

    /// Change the painted outfit.
    pub fn set_outfit(&mut self, outfit: Outfit) {
        self.outfit = outfit;
        self.regions = outfit.regions(&self.body.rest_positions);
    }

    /// What covers each skin vertex.
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    /// Linear RGB per skin vertex (welded order).
    pub fn vertex_colors(&self) -> Vec<[f32; 3]> {
        let skin = self.skin_albedo();
        self.regions
            .iter()
            .map(|r| match r {
                Region::Skin => skin,
                Region::Hair => self.outfit.hair_color,
                Region::Top => self.outfit.top,
                Region::Bottom => self.outfit.bottom,
                Region::Shoes => self.outfit.shoes,
            })
            .collect()
    }

    /// Moves the rest skin (Genny T-pose space, welded vertex order) by
    /// `offsets`; for sculpting tools such as Persona's face sculpt. The
    /// painted outfit regions are recomputed.
    ///
    /// # Panics
    /// If `offsets` is not one per skin vertex.
    pub fn add_rest_offsets(&mut self, offsets: &[[f32; 3]]) {
        assert_eq!(
            offsets.len(),
            self.body.rest_positions.len(),
            "one offset per skin vertex"
        );
        for (p, d) in self.body.rest_positions.iter_mut().zip(offsets) {
            for a in 0..3 {
                p[a] += d[a];
            }
        }
        self.regions = self.outfit.regions(&self.body.rest_positions);
    }

    /// Rest skin height in Genny space (its units per metre of `height_m`
    /// are `rest_height() / height_m`).
    pub fn rest_height(&self) -> f32 {
        let (lo, hi) = y_range(&self.body.rest_positions);
        hi - lo
    }

    /// Gives them this face at rest and shows it.
    pub fn set_resting_face(&mut self, face: RestingFace) {
        self.resting = face;
        self.set_face(&face.still());
    }

    /// The face `t` seconds in: `meant` over their [`Person::resting`] face,
    /// with blinks, glances and breath. The eyeballs are the drawer's to turn
    /// ([`FaceMuscles::look_side`] of the muscles this returns).
    pub fn live_face(&mut self, meant: &FaceMuscles, t: f32) -> FaceMuscles {
        let m = self.resting.under(meant, t);
        self.set_face(&m);
        m
    }

    /// Set the face from muscle activations. All off
    /// (`FaceMuscles::default()`) is a mask without any tone.
    pub fn set_face(&mut self, m: &FaceMuscles) {
        self.face = face_weights(m, self.recipe.scan_face);
    }

    /// Gives this person their own expression shapes, laid out like
    /// [`Basis::expressions`] (Persona's `face_tissue` makes them); `None`
    /// goes back to the average ones.
    pub fn set_face_shapes(&mut self, shapes: Option<std::sync::Arc<SparseBlock>>) {
        self.face_shapes = shapes;
    }

    /// Length in rest-skin units of a metre on the mean head.
    pub fn head_scale(&self) -> f32 {
        self.head_scale
    }

    /// Sets the weights of the expression shapes themselves.
    pub fn set_face_weights(&mut self, weights: [f32; FACE_SHAPES]) {
        self.face = weights;
    }

    /// Weights of the expression shapes from the last [`Person::set_face`].
    pub fn face_weights(&self) -> &[f32; FACE_SHAPES] {
        &self.face
    }

    /// Set how strongly a scanned expression shows (0 = off, 1 = as scanned).
    /// They add to each other and to [`Person::set_face`].
    pub fn set_scan_expression(&mut self, e: ScanExpression, amount: f32) {
        self.scan_expression[e as usize] = amount;
    }

    /// Rest skin with the current face, Genny T-pose space.
    pub fn rest_skin(&self) -> Vec<[f32; 3]> {
        let mut v = self.body.rest_positions.clone();
        if self.face.iter().any(|&w| w != 0.0) {
            self.face_shapes
                .as_deref()
                .unwrap_or(&Basis::builtin().expressions)
                .add_into(&mut v, &self.face, self.head_scale);
        }
        if self.scan_expression.iter().any(|&w| w != 0.0) {
            ScanFaces::builtin().expressions.add_into(
                &mut v,
                &self.scan_expression,
                self.head_scale,
            );
        }
        v
    }

    /// Bone matrices for a pose (pass to [`Person::skin`]).
    pub fn bone_matrices(&self, pose: &PoseSpec) -> Result<Vec<Affine>, PersonError> {
        let mut mats = skinning_matrices(&self.anatomy, pose)
            .map_err(|e| PersonError::Pose(format!("{e:?}")))?;
        self.body.seat_fingers(&mut mats);
        Ok(mats)
    }

    /// Skin positions for bone matrices.
    pub fn skin(&self, mats: &[Affine]) -> Vec<[f32; 3]> {
        self.body.skin_from(self.rest_skin(), mats)
    }

    /// Skin positions for a pose.
    pub fn pose(&self, pose: &PoseSpec) -> Result<Vec<[f32; 3]>, PersonError> {
        Ok(self.skin(&self.bone_matrices(pose)?))
    }

    /// Skin positions for a motion at time `t` seconds.
    pub fn animate(&self, motion: Motion, t: f32) -> Result<Vec<[f32; 3]>, PersonError> {
        self.pose(&motion.pose(&self.anatomy, t))
    }

    /// Render mesh (split on UV seams, smooth normals) for skin positions.
    pub fn mesh(&self, skin: &[[f32; 3]]) -> PersonMesh {
        let tris = &Basis::builtin().triangles;
        let mut n = vec![[0.0f32; 3]; skin.len()];
        for t in tris {
            let (a, b, c) = (
                skin[t[0] as usize],
                skin[t[1] as usize],
                skin[t[2] as usize],
            );
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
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
            *v = [v[0] / l, v[1] / l, v[2] / l];
        }
        let colors = self.vertex_colors();
        let source = &self.seam.source;
        let mut m = PersonMesh {
            positions: source.iter().map(|&s| skin[s as usize]).collect(),
            normals: source.iter().map(|&s| n[s as usize]).collect(),
            uvs: self.seam.uvs.clone(),
            colors: source.iter().map(|&s| colors[s as usize]).collect(),
            indices: Vec::new(),
            source: source.clone(),
        };
        let parts: Vec<_> = extremities::builtin()
            .iter()
            .filter(|e| match e.end {
                LimbEnd::Hand => self.real_hands,
                LimbEnd::Foot => self.outfit.barefoot,
            })
            .collect();
        let mut hidden = vec![false; tris.len()];
        for &t in parts.iter().flat_map(|e| &e.hidden) {
            hidden[t as usize] = true;
        }
        m.indices = self
            .seam
            .indices
            .chunks_exact(3)
            .zip(&hidden)
            .filter(|(_, h)| !**h)
            .flat_map(|(t, _)| t.iter().copied())
            .collect();
        for e in parts {
            let first = m.positions.len() as u32;
            let (p, n) = e.place(skin);
            m.positions.extend(p);
            m.normals.extend(n);
            for ((&v, &nail), c) in e.nearest.iter().zip(&e.nail).zip(e.blend_colors(&colors)) {
                m.uvs.push(self.seam.uv_of[v as usize]);
                m.source.push(v);
                // Nail plates are a little lighter and pinker than the skin.
                let tint = [1.12, 1.02, 1.06];
                m.colors
                    .push([0, 1, 2].map(|k| c[k] * (1.0 + (tint[k] - 1.0) * nail)));
            }
            m.indices
                .extend(e.triangles.iter().flatten().map(|i| i + first));
        }
        m
    }

    /// Triangles of the welded skin (same vertex order as [`Person::skin`]).
    pub fn triangles(&self) -> &[[u32; 3]] {
        &Basis::builtin().triangles
    }

    /// A simple linear-sRGB skin albedo for the recipe's tone (stand-in
    /// until the Matsynth skin layer is wired in).
    pub fn skin_albedo(&self) -> [f32; 3] {
        let t = self.recipe.skin_tone.clamp(0.0, 1.0);
        let fair = [0.80, 0.58, 0.48];
        let deep = [0.18, 0.10, 0.065];
        let mid = [0.55, 0.36, 0.25];
        let (a, b, s) = if t < 0.5 {
            (fair, mid, t * 2.0)
        } else {
            (mid, deep, (t - 0.5) * 2.0)
        };
        [
            a[0] + (b[0] - a[0]) * s,
            a[1] + (b[1] - a[1]) * s,
            a[2] + (b[2] - a[2]) * s,
        ]
    }
}
