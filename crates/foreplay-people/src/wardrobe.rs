// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tailored clothes on a person: measured, cut, sewn and worn, with real folds
//! that never pass through each other (`foreplay-drape`). For a crowd, or
//! clothes that must cost next to nothing, take [`crate::LooseGarment`].

use crate::person::{Person, PersonError};
use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::{PoseSpec, affine_point, bone_index};
use foreplay_drape::{Body, Cloth, Design, Fabric, Measures, Sewn, Style, Top, dress, shirt, trousers};

/// What to cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    Shirt,
    Trousers,
    Dress,
    /// From a [`Design`], by [`Dressed::wear`].
    Made(Top),
}

/// One garment being worn.
#[derive(Clone, Debug)]
pub struct Worn {
    pub cut: Cut,
    /// Its pattern: where each corner lies on the flat cloth, hems and seams.
    pub sewn: Sewn,
    /// Its first point and first triangle in [`Dressed::cloth`].
    pub point: usize,
    pub triangle: usize,
    fabric: Fabric,
    /// Where an open front is buttoned, on the pattern: half the gap, and the heights.
    button: Option<(f32, [f32; 2])>,
}

/// A person's clothes.
#[derive(Clone, Debug)]
pub struct Dressed {
    pub cloth: Cloth,
    pub worn: Vec<Worn>,
    body: Body,
    measures: Measures,
    /// How much of a shoe is round each point of the skin, metres.
    shoes: Vec<f32>,
}

fn points(skin: &[[f32; 3]]) -> Vec<Vec3> {
    skin.iter().map(|p| Vec3::from(*p)).collect()
}

/// How far the arms hang down while one is dressed, degrees; the slope of a sleeve.
const ARMS: f32 = 32.0;

fn dressing() -> PoseSpec {
    let mut p = PoseSpec::rest();
    p.rotate_sym("humerus", [0.0, 0.0, 1.0], -ARMS);
    p
}

/// Takes a person's measures, standing with the arms out and a little down.
///
/// # Errors
/// As [`Person::pose`].
pub fn measure(person: &Person) -> Result<Measures, PersonError> {
    let mats = person.bone_matrices(&dressing())?;
    let joint = |name| {
        bone_index(&person.anatomy, name).map_or(Vec3::ZERO, |i| {
            let h = person.anatomy.bones()[i].head;
            let p = affine_point(&mats[i], [h[0], h[1], h[2]]);
            Vec3::new(p[0].abs(), p[1], p[2])
        })
    };
    Ok(Measures::new(points(&person.skin(&mats)), ["humerus.L", "ulna.L", "femur.L", "tibia.L", "talus.L"].map(joint)))
}

impl Dressed {
    /// Nothing on yet, arms out and a little down.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person) -> Result<Self, PersonError> {
        let skin = points(&person.pose(&dressing())?);
        Ok(Self {
            cloth: Cloth::new(),
            worn: Vec::new(),
            body: Body { from: skin.clone(), to: skin, tris: person.triangles().to_vec() },
            measures: measure(person)?,
            shoes: Vec::new(),
        })
    }

    /// Leaves room for shoes that reach `high` metres over the floor, so that trousers fall over
    /// them. Say so before the first garment.
    pub fn leave_room_for_shoes(&mut self, high: f32) {
        let floor = self.body.to.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        self.shoes = self.body.to.iter().map(|p| 0.012 * ((floor + high - p.y) / 0.02).clamp(0.0, 1.0)).collect();
        let skin = std::mem::take(&mut self.body.to);
        self.body.to = self.with_shoes(skin);
        self.body.from.clone_from(&self.body.to);
    }

    fn with_shoes(&self, mut skin: Vec<Vec3>) -> Vec<Vec3> {
        if !self.shoes.is_empty() {
            let out = foreplay_drape::trim::normals(&skin, &self.body.tris);
            skin.iter_mut().zip(&out).zip(&self.shoes).for_each(|((p, n), s)| *p += *n * *s);
        }
        skin
    }

    /// Cuts a garment and hangs it round the body, puffed up; it has not fallen
    /// yet. For clothes whose resting places are kept and set afterwards.
    pub fn put_on_loose(&mut self, cut: Cut, style: &Style, fabric: &Fabric) {
        let sewn = match cut {
            Cut::Shirt => shirt(&self.measures, style),
            Cut::Trousers => trousers(&self.measures, style),
            Cut::Dress | Cut::Made(_) => dress(&self.measures, style),
        };
        self.add(cut, sewn, fabric);
    }

    /// As [`Self::put_on_loose`], for a [`Design`].
    pub fn wear_loose(&mut self, design: &Design, fabric: &Fabric) {
        let mut sewn = design.cut(&self.measures);
        if !self.worn.is_empty() && !matches!(design.top, Top::Waist { .. }) {
            // held over the shoulders of what is worn already, then let down
            let chest = self.measures.joints[0].y - 0.10;
            sewn.at.iter_mut().for_each(|p| p.y += 0.018 * ((p.y - chest) / 0.08).clamp(0.0, 1.0));
        }
        self.add(Cut::Made(design.top), sewn, fabric);
        // a narrow gap is there to be closed
        if design.open > 0.0 && design.open < 0.05 && let Some(w) = self.worn.last_mut() {
            w.button = Some((design.open * 0.5, [self.measures.waist + 0.005, self.measures.waist - 0.055]));
        }
    }

    /// As [`Self::put_on`], for a [`Design`].
    pub fn wear(&mut self, design: &Design, fabric: &Fabric) {
        // A shirt is tucked into what closes at the waist, and lies flat while a coat goes on.
        let waist = self.measures.waist;
        let tuck = matches!(design.top, Top::Waist { .. });
        let need = if tuck { self.cloth.at.iter().any(|p| p.y < waist - 0.03) } else { !self.worn.is_empty() };
        let mut gathered = Vec::new();
        if need {
            // little by little, so that it lies down without a fold
            for k in 1..=5 {
                self.cloth.undo(&gathered);
                let less = k as f32 / 5.0;
                gathered = self.cloth.gather(0..self.cloth.tris.len(), |p| {
                    if tuck { Vec2::new(1.0 - 0.42 * less * ((waist + 0.05 - p.y) / 0.05).clamp(0.0, 1.0), 1.0) } else { Vec2::splat(1.0 - 0.17 * less) }
                });
                (0..4).for_each(|_| self.cloth.step(&self.body, 1.0 / 60.0));
            }
        }
        self.wear_loose(design, fabric);
        self.settle();
        if need {
            self.cloth.undo(&gathered);
            (0..10).for_each(|_| self.cloth.step(&self.body, 1.0 / 60.0));
        }
    }

    #[must_use]
    pub fn measures(&self) -> &Measures {
        &self.measures
    }

    /// The skin the clothes last lay on.
    #[must_use]
    pub fn skin(&self) -> &[Vec3] {
        &self.body.to
    }

    #[must_use]
    pub fn body_tris(&self) -> &[[u32; 3]] {
        &self.body.tris
    }

    fn add(&mut self, cut: Cut, sewn: Sewn, fabric: &Fabric) {
        let triangle = self.cloth.tris.len();
        let point = self.cloth.wear(&sewn, fabric);
        self.worn.push(Worn { cut, sewn, point, triangle, fabric: *fabric, button: None });
    }

    /// Puts on one more garment over the others and lets it settle. Do this
    /// before the first [`Self::step`], inner garments first.
    pub fn put_on(&mut self, cut: Cut, style: &Style, fabric: &Fabric) {
        self.put_on_loose(cut, style, fabric);
        self.settle();
    }

    fn settle(&mut self) {
        // Cloth taken off a hanger does not whip about.
        let drag = std::mem::replace(&mut self.cloth.drag, 9.0);
        // a bib would fall over and a tube slide down before anything held it
        if matches!(self.worn.last().map(|w| w.cut), Some(Cut::Made(Top::Bib { .. } | Top::Tube { .. }))) {
            self.hold(self.worn.len() - 1);
        }
        for k in 0..24 {
            if k == 12 {
                self.hold(self.worn.len() - 1);
            }
            self.cloth.step(&self.body, 1.0 / 60.0);
        }
        self.cloth.drag = drag;
    }

    /// Trousers hang on their waistband, dungarees on their straps.
    fn hold(&mut self, which: usize) {
        let w = &self.worn[which];
        if let Some((gap, heights)) = w.button {
            for y in heights {
                let near = |x: f32| w.sewn.tris.iter().zip(&w.sewn.flat).zip(&w.sewn.back).filter(|(_, b)| !**b).flat_map(|((t, q), _)| (0..3).map(|k| (t[k], q[k]))).min_by(|a, b| a.1.distance(Vec2::new(x, y)).total_cmp(&b.1.distance(Vec2::new(x, y)))).map(|p| p.0 + w.point as u32);
                if let (Some(a), Some(b)) = (near(-gap), near(gap)) {
                    self.cloth.button(a, b, 0.004);
                }
            }
        }
        let top = w.sewn.flat.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
        let waist = self.measures.waist;
        let grips = |p: Vec2, open: f32| match w.cut {
            Cut::Trousers | Cut::Made(Top::Waist { .. }) => p.y > top - 0.025,
            // silicone along the edge
            Cut::Made(Top::Tube { .. }) => open < 0.016 && p.y > waist,
            // along the top of the bib, which the straps hold up
            Cut::Made(Top::Bib { wide, high, back }) => (p.y > waist + high - 0.03 && p.x.abs() < wide + 0.01) || (p.y > waist + back - 0.02 && p.y < waist + back + 0.004 && p.x.abs() < wide * 0.42),
            _ => false,
        };
        let mut band: Vec<u32> = w.sewn.tris.iter().zip(&w.sewn.flat).flat_map(|(t, q)| (0..3).filter(|k| grips(q[*k], w.sewn.edge[t[*k] as usize][0])).map(|k| t[k] + w.point as u32)).collect();
        if !band.is_empty() {
            band.sort_unstable();
            band.dedup();
            self.cloth.hold(band.into_iter(), &self.body);
        }
    }

    /// Cuts every triangle in four where the clothes are now, for finer folds.
    /// Let them settle again for a moment afterwards. Big folds form quickly in
    /// coarse cloth; this way they are not lost.
    pub fn finer(&mut self) {
        let old = std::mem::replace(&mut self.cloth, Cloth::new());
        self.cloth.rate = old.rate;
        self.cloth.drag = old.drag;
        let mut all = std::collections::HashMap::new();
        for w in &mut self.worn {
            let n = w.sewn.at.len();
            w.sewn.at.copy_from_slice(&old.at[w.point..w.point + n]);
            let (sewn, halves) = w.sewn.finer();
            let from = w.point as u32;
            w.triangle = self.cloth.tris.len();
            w.point = self.cloth.wear(&sewn, &w.fabric);
            let to = w.point as u32;
            // old numbers changed as well, when it is not the first garment
            all.extend(halves.into_iter().map(|([a, b], m)| ([a + from, b + from], (to, from, m + to))));
            w.sewn = sewn;
        }
        self.cloth.creased_as(&old, &all);
        self.body.from.clone_from(&self.body.to);
        (0..self.worn.len()).for_each(|i| self.hold(i));
    }

    /// Clothes that were washed and worn before: creases `high` metres, in
    /// cloth that keeps creases. Comes after [`Self::finer`].
    pub fn crumple(&mut self, high: f32, seed: u32) {
        for (i, w) in self.worn.iter().enumerate() {
            self.cloth.crumple(&w.sewn, w.point, high * w.fabric.crease[1], seed + 10 * i as u32);
        }
    }

    /// The way from how one stands while being dressed (0) to `pose` (1).
    #[must_use]
    pub fn towards(pose: &PoseSpec, s: f32) -> PoseSpec {
        let mut p = pose.scaled(s);
        p.rotate_sym("humerus", [0.0, 0.0, 1.0], -ARMS * (1.0 - s));
        p
    }

    /// Puts the clothes where the quick ones made from them ([`crate::Ready`]) are, to draw them.
    pub fn show(&mut self, skin: &[[f32; 3]], quick: &crate::Ready) {
        self.body.to = self.with_shoes(points(skin));
        self.body.from.clone_from(&self.body.to);
        for (w, c) in self.worn.iter().zip(&quick.cloths) {
            let n = w.sewn.at.len();
            self.cloth.at[w.point..w.point + n].copy_from_slice(&c.mesh().0[..n]);
        }
    }

    /// Follows the posed skin of [`Person::pose`] for `dt` seconds.
    pub fn step(&mut self, skin: &[[f32; 3]], dt: f32) {
        self.body.from = { let new = self.with_shoes(points(skin)); std::mem::replace(&mut self.body.to, new) };
        self.cloth.step(&self.body, dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, PersonRecipe};

    #[test]
    fn clothes_follow_the_arms_down_without_a_crossing() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut d = Dressed::new(&p).unwrap();
        d.put_on(Cut::Trousers, &Style { ease: 0.16, length: 1.0, sleeve: 0.0, flare: 0.04, edge: 0.04 }, &Fabric::TWILL);
        d.put_on(Cut::Shirt, &Style { ease: 0.16, length: 0.5, sleeve: 0.4, flare: 0.0, edge: 0.04 }, &Fabric::JERSEY);
        let pose = Motion::Idle.pose(&p.anatomy, 0.0);
        for k in 0..30 {
            d.step(&p.pose(&Dressed::towards(&pose, (k + 1) as f32 / 30.0)).unwrap(), 1.0 / 60.0);
        }
        let [mean, most] = d.cloth.stretch();
        assert_eq!(d.cloth.crossings(), 0);
        assert!(mean < 0.03 && most < 0.8, "stretched {mean} {most}");
    }
}
