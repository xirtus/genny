// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Patterns cut to a person's own measures.

use crate::pattern::{Panel, Sewn, sew};
use bevy_math::{Vec2, Vec3};

/// A person standing with the arms out and a little down, as a sleeve is cut
/// (`x` left, `y` up, `z` ahead), as a tailor sees them. Metres.
#[derive(Clone, Debug, Default)]
pub struct Measures {
    skin: Vec<Vec3>,
    /// Places of the left shoulder, elbow, hip, knee and ankle.
    pub joints: [Vec3; 5],
    pub neck: f32,
    pub waist: f32,
    pub crotch: f32,
    /// Middle of the body, front to back, in cells of 2 cm.
    middle: Vec<(Vec2, f32)>,
}

/// How a garment is cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    /// Extra cloth round the body, m.
    pub ease: f32,
    /// 0 none, 1 to the wrist or the ankle.
    pub length: f32,
    pub sleeve: f32,
    /// Extra width at the hem, all round, m.
    pub flare: f32,
    /// Side of the triangles, m.
    pub edge: f32,
}

pub(crate) fn curve(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Vec<Vec2> {
    (0..12)
        .map(|i| {
            let t = i as f32 / 12.0;
            let u = 1.0 - t;
            a * (u * u * u) + b * (3.0 * u * u * t) + c * (3.0 * u * t * t) + d * (t * t * t)
        })
        .collect()
}

impl Measures {
    #[must_use]
    pub fn new(skin: Vec<Vec3>, joints: [Vec3; 5]) -> Self {
        let mut m = Self { joints, ..Self::default() };
        let [shoulder, _, hip, ..] = joints;
        let x = shoulder.x;
        // Where the neck is narrowest, the waist too, and where the legs part.
        let wide = |y: f32, reach: f32| skin.iter().filter(|p| (p.y - y).abs() < 0.012 && p.x.abs() < reach).map(|p| p.x.abs()).fold(0.0, f32::max);
        let least = |a: f32, b: f32, reach| (0..30).map(|i| a + (b - a) * i as f32 / 29.0).min_by(|p, q| wide(*p, reach).total_cmp(&wide(*q, reach))).unwrap_or(a);
        m.neck = least(shoulder.y + 0.03, shoulder.y + 0.16, 0.2);
        m.waist = least(hip.y + 0.10, hip.y + 0.24, x + 0.04);
        m.crotch = skin.iter().filter(|p| p.x.abs() < 0.012 && p.y > joints[3].y && p.y < hip.y).map(|p| p.y).fold(f32::MAX, f32::min);
        let mut cells = std::collections::BTreeMap::<[i32; 2], (f32, f32)>::new();
        for p in &skin {
            let c = cells.entry([(p.x / 0.02).round() as i32, (p.y / 0.02).round() as i32]).or_insert((f32::MAX, f32::MIN));
            *c = (c.0.min(p.z), c.1.max(p.z));
        }
        m.middle = cells.into_iter().map(|([i, j], (a, b))| (Vec2::new(i as f32, j as f32) * 0.02, (a + b) * 0.5)).collect();
        m.skin = skin;
        m
    }

    /// Tape measure round the points that pass, seen along `axis`.
    fn round(&self, axis: Vec2, ok: impl Fn(&Vec3) -> bool) -> f32 {
        let across = axis.perp();
        let mut p: Vec<Vec2> = self.skin.iter().filter(|p| ok(p)).map(|p| Vec2::new(p.truncate().dot(across), p.z)).collect();
        p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        let half = |it: &mut dyn Iterator<Item = &Vec2>| {
            let mut h: Vec<Vec2> = Vec::new();
            for q in it {
                while h.len() > 1 && (h[h.len() - 1] - h[h.len() - 2]).perp_dot(*q - h[h.len() - 1]) <= 0.0 {
                    h.pop();
                }
                h.push(*q);
            }
            h.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>()
        };
        half(&mut p.iter()) + half(&mut p.iter().rev())
    }

    /// Round the trunk at height `y`.
    #[must_use]
    pub fn girth(&self, y: f32) -> f32 {
        let [shoulder, elbow, ..] = self.joints;
        let along = (elbow - shoulder).truncate().normalize_or(Vec2::X);
        // the arm begins where one is past the shoulder, going along it
        self.round(Vec2::Y, |p| {
            let q = Vec2::new(p.x.abs(), p.y) - shoulder.truncate();
            (p.y - y).abs() < 0.012 && (q.dot(along) < 0.015 || q.perp_dot(along).abs() > 0.075)
        })
    }

    /// Round the left arm, `far` from the shoulder joint, 1 being the elbow.
    #[must_use]
    pub fn arm(&self, far: f32) -> f32 {
        let [shoulder, elbow, ..] = self.joints;
        let (at, along) = (shoulder.lerp(elbow, far), (elbow - shoulder).normalize_or(Vec3::X));
        self.round(along.truncate(), |p| (*p - at).dot(along).abs() < 0.012 && p.distance(at) < 0.11)
    }

    /// Round the left leg at height `y`, below the crotch.
    #[must_use]
    pub fn leg(&self, y: f32) -> f32 {
        self.round(Vec2::Y, |p| (p.y - y).abs() < 0.012 && p.x > 0.0)
    }

    /// Middle of the left leg at height `y`, from the crotch down.
    #[must_use]
    pub fn shank(&self, y: f32) -> f32 {
        let (lo, hi) = self.skin.iter().filter(|p| (p.y - y).abs() < 0.012 && p.x > 0.0).fold((1.0f32, 0.0f32), |a, p| (a.0.min(p.x), a.1.max(p.x)));
        (lo + hi) * 0.5
    }

    /// Top of the shoulder line, `x` out from the middle.
    pub(crate) fn top(&self, x: f32) -> f32 {
        self.skin.iter().filter(|p| (p.x - x).abs() < 0.010 && p.y < self.neck).map(|p| p.y).fold(self.joints[0].y - 0.1, f32::max)
    }

    pub(crate) fn middle(&self, p: Vec2) -> f32 {
        let (mut sum, mut all) = (0.0, 1e-9);
        for (q, z) in &self.middle {
            let w = (-p.distance_squared(*q) / (0.05 * 0.05)).exp();
            sum += w * z;
            all += w;
        }
        sum / all
    }

    fn sew(&self, front: &Panel, back: &Panel, s: &Style, deep: f32) -> Sewn {
        sew(front, back, s.edge, deep, &|p| self.middle(p))
    }
}

/// Turns the left half, from the middle of the top round to the middle of the
/// bottom, into a whole piece.
pub(crate) fn whole(left: &[(bool, Vec<Vec2>)]) -> Panel {
    let mut p = Panel::default();
    for (open, points) in left {
        p.go(*open, points);
    }
    // the last point ends the left half; go back up mirrored
    let n = p.outline.len();
    for i in (0..n).rev() {
        let q = p.outline[i];
        if q.x > 1e-4 {
            p.outline.push(Vec2::new(-q.x, q.y));
        }
        // what led from i to i+1 now leads from i+1 to i
        if i > 0 {
            let open = p.open[i - 1];
            if q.x > 1e-4 { p.open.push(open) } else { p.open[n - 1] = open }
        }
    }
    p.open.resize(p.outline.len(), p.open[0]);
    p
}

/// A shirt or T-shirt: round neck, sleeves in one with the body.
#[must_use]
pub fn shirt(m: &Measures, s: &Style) -> Sewn {
    let [shoulder, elbow, hip, ..] = m.joints;
    let nape = 0.090;
    let chest = shoulder.y - 0.11;
    let half = m.girth(chest).max(m.girth(m.waist)) / 4.0 + s.ease / 4.0;
    let hem = hip.y + 0.06 - 0.28 * s.length;
    let up = 0.012;
    let neck = Vec2::new(nape, m.top(nape) + up);
    // The sleeve goes the way of the arm.
    let along = (elbow - shoulder).truncate().normalize_or(Vec2::X);
    let down = -along.perp();
    let far = 0.12 + 1.9 * s.sleeve;
    let over = m.arm(0.55) / 2.0;
    let point = shoulder.truncate() - down * (over * 0.62 + up);
    let tip = point + along * (elbow.distance(shoulder) * far);
    // Not round the hand: a sleeve narrows to the wrist.
    let cuff = m.arm(far.min(1.72)) / 2.0 + 0.018 + s.ease * 0.14 * (1.35 - s.sleeve);
    let under = tip + down * cuff;
    // Deep enough at the armpit to lift the arm.
    let deep = over + 0.045 + s.ease * 0.18;
    let q = point + down * deep;
    let pit = Vec2::new(half, (q.y + along.y / along.x * (half - q.x)).min(chest + 0.03));
    let low = Vec2::new(half + s.flare / 4.0, hem + 0.006);
    let mid = Vec2::new(0.0, hem);
    let piece = |drop: f32| {
        let dip = Vec2::new(0.0, neck.y - drop);
        whole(&[
            (true, curve(dip, dip + Vec2::X * nape * 0.75, neck - Vec2::new(0.004, drop * 0.55), neck)),
            (false, vec![neck, point]),
            (true, vec![tip]),
            (false, vec![under]),
            (false, curve(under.lerp(pit, 0.82), pit, pit, pit - Vec2::Y * 0.05)),
            (false, vec![pit - Vec2::Y * 0.05]),
            (true, vec![low, mid]),
        ])
    };
    m.sew(&piece(0.092), &piece(0.018), s, 0.75)
}

/// Loose trousers with a straight leg.
#[must_use]
pub fn trousers(m: &Measures, s: &Style) -> Sewn {
    let [_, _, hip, knee, ankle] = m.joints;
    let band = m.waist - 0.03;
    let seat = m.girth(hip.y - 0.03) / 4.0 + s.ease / 4.0;
    let waist = (m.girth(band) / 4.0 + 0.012).min(seat);
    let hem = knee.y + (ankle.y - knee.y) * (2.0 * s.length - 1.0) + 0.01;
    // Down under the seat and up again takes cloth that a flat leg lacks.
    let fork = Vec2::new(0.0, m.crotch - 0.055);
    let wide = 0.20 + s.flare / 2.0;
    let inner = (ankle.x - wide * 0.5).max(0.012);
    let top = Vec2::new(0.0, band);
    let piece = |dip: f32| {
        whole(&[
            (true, vec![top - Vec2::Y * dip]),
            (false, vec![Vec2::new(waist, band), Vec2::new(seat, hip.y - 0.02)]),
            (true, vec![Vec2::new(inner + wide, hem)]),
            (false, vec![Vec2::new(inner, hem), Vec2::new(0.016, fork.y - 0.03)]),
            (false, vec![fork]),
        ])
    };
    m.sew(&piece(0.012), &piece(0.0), s, 0.85)
}

/// A dress on narrow shoulders, close above the waist and wide at the hem.
#[must_use]
pub fn dress(m: &Measures, s: &Style) -> Sewn {
    let [shoulder, _, hip, _, ankle] = m.joints;
    let chest = shoulder.y - 0.12;
    // Round the fullest part, wherever that is.
    let bust = (0..12).map(|k| m.girth(chest + 0.02 - 0.015 * k as f32)).fold(0.0, f32::max) / 4.0 + s.ease / 4.0;
    let waist = m.girth(m.waist) / 4.0 + s.ease / 3.0;
    let seat = m.girth(hip.y) / 4.0 + s.ease / 2.0;
    let hem = hip.y + (ankle.y + 0.03 - hip.y) * s.length;
    let (nape, strap) = (0.095, 0.045);
    let a = Vec2::new(nape, m.top(nape) + 0.010);
    let b = Vec2::new(nape + strap, m.top(nape + strap) + 0.010);
    let pit = Vec2::new(bust, chest + 0.035);
    // The skirt is a slice of a ring, so that its hem hangs level.
    let slope = (s.flare / 4.0 / (hip.y - hem)).max(1e-3);
    let apex = Vec2::new(0.0, hip.y + seat / slope);
    let round = apex.y - hem;
    let hemline: Vec<Vec2> = (0..=16).rev().map(|k| { let (x, y) = (slope.atan() * k as f32 / 16.0).sin_cos(); apex + Vec2::new(x, -y) * round }).collect();
    let piece = |drop: f32| {
        let dip = Vec2::new(0.0, a.y - drop);
        whole(&[
            (true, curve(dip, dip + Vec2::X * nape * 0.7, a - Vec2::new(0.006, drop * 0.5), a)),
            (false, vec![a]),
            (true, curve(b, b - Vec2::Y * 0.10, pit - Vec2::X * 0.045, pit)),
            (false, vec![pit]),
            (false, curve(Vec2::new(waist, m.waist), Vec2::new(waist + 0.005, m.waist - 0.06), Vec2::new(seat, hip.y + 0.06), Vec2::new(seat, hip.y))),
            (false, vec![Vec2::new(seat, hip.y)]),
            (true, hemline.clone()),
        ])
    };
    m.sew(&piece(0.13), &piece(0.09), s, 0.75)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_half_becomes_a_whole() {
        let p = whole(&[(true, vec![Vec2::new(0.0, 1.0)]), (false, vec![Vec2::new(0.3, 1.0)]), (true, vec![Vec2::new(0.4, 0.0), Vec2::new(0.0, 0.0)])]);
        assert_eq!(p.outline.len(), 6);
        assert_eq!(p.open, [true, false, true, true, false, true]);
    }
}
