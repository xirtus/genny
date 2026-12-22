// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! Sliders for bodies: change one area of a body, such as the waist or the
//! calves, while the measurements of every other area stay where they are.
//!
//! A [`BodyShape`] holds one number per [`BodyArea`], counted in standard
//! deviations among adults: -2..2 is the everyday range, 4 is very far out.
//! It is applied to the scan body after height and mass are matched and
//! before the skeleton is fitted, so bones, muscles and clothes follow.
//!
//! Each area has a smooth displacement field on the skin (bones move with the
//! lengths and widths). The fields overlap, as flesh does, so a small Newton
//! solve on tape measurements finds the mix that moves only what was asked.
//!
//! Adults only: every body starts from the adult scan space.

use crate::basis::Basis;
use std::sync::OnceLock;

/// How many areas there are.
pub const AREAS: usize = 19;

/// One area of the body. More of it is wider, longer, fuller or higher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum BodyArea {
    /// Between the two shoulder joints. The arms move with them.
    ShoulderWidth,
    /// Height of the muscle between neck and shoulder.
    ShoulderSlope,
    /// Around the neck.
    Neck,
    /// Around the ribs, under the breasts.
    Ribcage,
    /// Width of the back under the arms.
    Back,
    /// Depth of the upper chest (the chest muscles).
    Chest,
    /// How far the breasts stand out from the ribs.
    Bust,
    /// How high the bust sits.
    BustLift,
    /// Around the narrowest part of the middle.
    Waist,
    /// How far the belly stands out.
    Belly,
    /// Around the hips.
    Hips,
    /// How far the buttocks stand out.
    Buttocks,
    /// How high the buttocks sit.
    ButtockLift,
    /// Around the upper thigh.
    Thighs,
    /// Around the calf.
    Calves,
    /// Around the upper arm.
    UpperArms,
    /// Around the forearm.
    Forearms,
    /// Leg length at the same height (the torso takes up the rest).
    LegLength,
    /// Shoulder to wrist.
    ArmLength,
}

use BodyArea as A;

impl BodyArea {
    /// Every area, in slider order.
    pub const ALL: [BodyArea; AREAS] = [
        A::ShoulderWidth,
        A::ShoulderSlope,
        A::Neck,
        A::Ribcage,
        A::Back,
        A::Chest,
        A::Bust,
        A::BustLift,
        A::Waist,
        A::Belly,
        A::Hips,
        A::Buttocks,
        A::ButtockLift,
        A::Thighs,
        A::Calves,
        A::UpperArms,
        A::Forearms,
        A::LegLength,
        A::ArmLength,
    ];

    /// Name for menus and files.
    #[must_use]
    pub fn name(self) -> &'static str {
        [
            "shoulder_width",
            "shoulder_slope",
            "neck",
            "ribcage",
            "back",
            "chest",
            "bust",
            "bust_lift",
            "waist",
            "belly",
            "hips",
            "buttocks",
            "buttock_lift",
            "thighs",
            "calves",
            "upper_arms",
            "forearms",
            "leg_length",
            "arm_length",
        ][self as usize]
    }

    /// The area with this [`BodyArea::name`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.name() == name)
    }

    /// Centimetres in one standard deviation, on a person 1.727 m tall.
    /// GUESS: rounded by us to be near the spread of adults of one sex.
    #[must_use]
    pub fn step_cm(self) -> f32 {
        [
            1.8, 0.35, 2.0, 5.0, 1.6, 0.9, 1.6, 1.2, 6.5, 2.0, 5.5, 1.5, 1.0, 4.5, 2.5, 2.8, 1.8,
            2.5, 2.0,
        ][self as usize]
    }
}

/// Body sliders, one per [`BodyArea`]. All zero is the body as scanned.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyShape {
    amount: [f32; AREAS],
}

impl BodyShape {
    /// The body as scanned.
    pub const SCAN: BodyShape = BodyShape {
        amount: [0.0; AREAS],
    };

    /// How far a slider goes either way.
    pub const LIMIT: f32 = 5.0;

    /// From `(area, standard deviations)` pairs; the rest stay 0.
    #[must_use]
    pub const fn of(changes: &[(BodyArea, f32)]) -> Self {
        let mut s = Self::SCAN;
        let mut i = 0;
        while i < changes.len() {
            s.amount[changes[i].0 as usize] = changes[i].1;
            i += 1;
        }
        s
    }

    /// A slider's value.
    #[must_use]
    pub fn get(&self, area: BodyArea) -> f32 {
        self.amount[area as usize]
    }

    /// Sets a slider, held to [`BodyShape::LIMIT`].
    pub fn set(&mut self, area: BodyArea, amount: f32) {
        let v = if amount.is_finite() { amount } else { 0.0 };
        self.amount[area as usize] = v.clamp(-Self::LIMIT, Self::LIMIT);
    }

    /// With one slider set.
    #[must_use]
    pub fn with(mut self, area: BodyArea, amount: f32) -> Self {
        self.set(area, amount);
        self
    }

    /// This shape plus `t` times `other`.
    #[must_use]
    pub fn plus(mut self, other: &BodyShape, t: f32) -> Self {
        for a in A::ALL {
            self.set(a, self.get(a) + other.get(a) * t);
        }
        self
    }

    /// No slider is moved.
    #[must_use]
    pub fn is_scan(&self) -> bool {
        self.amount.iter().all(|&x| x == 0.0)
    }

    /// How far down a slider may go before skin would sink into the ribs.
    fn floor(area: BodyArea, tape: &BodyTape, k: f32) -> f32 {
        match area {
            A::Chest => -1.4 * k,
            A::Bust => -(tape.cm(A::Bust) + 0.6 * k).max(0.0),
            A::Buttocks => -3.1 * k,
            _ => f32::MIN,
        }
    }

    /// Applies the sliders to a body in the basis rest pose (metres, feet at
    /// y = 0, basis vertex and joint order).
    pub fn apply(&self, skin: &mut [[f32; 3]], joints: &mut [[f32; 3]]) {
        if self.is_scan() {
            return;
        }
        let g = Guide::builtin();
        let k = scale_of(skin);
        let fields = g.fields(skin, joints, k);
        let start = g.measure(skin, joints);
        let mut want = start;
        for a in A::ALL {
            want.cm[a as usize] += (self.get(a) * a.step_cm() * k).max(Self::floor(a, &start, k));
        }
        let shaped = |x: &[f32; AREAS]| {
            let (mut v, mut j) = (skin.to_vec(), joints.to_vec());
            for (f, &t) in fields.iter().zip(x) {
                f.add_into(&mut v, &mut j, t);
            }
            (v, j)
        };
        let error = |x: &[f32; AREAS]| {
            let (v, j) = shaped(x);
            let m = g.measure(&v, &j);
            std::array::from_fn::<f32, AREAS, _>(|i| want.cm[i] - m.cm[i])
        };
        let mut x = [0.0_f32; AREAS];
        let mut e = error(&x);
        // Newton steps; the second Jacobian is taken near the answer, where
        // big changes have bent the tape's path.
        for round in 0..2 {
            let mut jac = [[0.0_f32; AREAS]; AREAS];
            for c in 0..AREAS {
                let h = 0.02 * fields[c].unit;
                let mut y = x;
                y[c] += h;
                let d = error(&y);
                for r in 0..AREAS {
                    jac[r][c] = (e[r] - d[r]) / h;
                }
            }
            for _ in 0..4 + round {
                if e.iter().all(|r| r.abs() < 0.02) {
                    break;
                }
                let step = solve(jac, e);
                let size = |e: &[f32; AREAS]| e.iter().map(|r| r * r).sum::<f32>();
                // Half steps if a full one makes it worse.
                let tried = [1.0, 0.5, 0.25, 0.1].into_iter().find_map(|t| {
                    let y = std::array::from_fn(|i| x[i] + t * step[i]);
                    let d = error(&y);
                    (size(&d) < size(&e)).then_some((y, d))
                });
                let Some((y, d)) = tried else { break };
                (x, e) = (y, d);
            }
        }
        let (v, j) = shaped(&x);
        skin.copy_from_slice(&v);
        joints.copy_from_slice(&j);
    }
}

/// What a tape measure reads on a body, in centimetres, one per area.
/// `ShoulderSlope`, `Chest`, `Bust`, `BustLift`, `Belly`, `Buttocks` and
/// `ButtockLift` are positions against the skeleton, so only their changes
/// mean something.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyTape {
    cm: [f32; AREAS],
}

impl BodyTape {
    /// Measures a body in the basis rest pose (basis vertex and joint order).
    #[must_use]
    pub fn measure(skin: &[[f32; 3]], joints: &[[f32; 3]]) -> Self {
        Guide::builtin().measure(skin, joints)
    }

    /// One area's reading, centimetres.
    #[must_use]
    pub fn cm(&self, area: BodyArea) -> f32 {
        self.cm[area as usize]
    }
}

/// Height of the mean body the areas are drawn on, metres.
const MEAN_HEIGHT: f32 = 1.727;

fn scale_of(v: &[[f32; 3]]) -> f32 {
    let (lo, hi) = v
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[1]), h.max(p[1])));
    (hi - lo) / MEAN_HEIGHT
}

/// 0 below `a`, 1 above `b`, smooth between.
fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 between `b` and `c`, falling to 0 at `a` and `d`.
fn plateau(a: f32, b: f32, c: f32, d: f32, x: f32) -> f32 {
    ease(a, b, x) * (1.0 - ease(c, d, x))
}

/// A smooth mound: 1 at the middle, 0 at `q` = 1.
fn mound(q2: f32) -> f32 {
    let t = (1.0 - q2).max(0.0);
    t * t * (3.0 - 2.0 * t)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-9);
    a.map(|x| x / l)
}

/// Gauss elimination with row pivoting.
fn solve(mut a: [[f32; AREAS]; AREAS], mut b: [f32; AREAS]) -> [f32; AREAS] {
    for c in 0..AREAS {
        let p = (c..AREAS)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap_or(c);
        a.swap(c, p);
        b.swap(c, p);
        if a[c][c].abs() < 1e-9 {
            continue;
        }
        let row = a[c];
        for r in 0..AREAS {
            if r != c {
                let f = a[r][c] / row[c];
                for (x, y) in a[r].iter_mut().zip(row) {
                    *x -= f * y;
                }
                b[r] -= f * b[c];
            }
        }
    }
    std::array::from_fn(|i| {
        if a[i][i].abs() < 1e-9 {
            0.0
        } else {
            b[i] / a[i][i]
        }
    })
}

/// How one area moves the skin and the joints per unit of its amount.
struct Field {
    skin: Vec<(u32, [f32; 3])>,
    /// Extra that grows with the square of the amount, both ways the same
    /// (a heavier bust hangs lower).
    heavy: Vec<(u32, [f32; 3])>,
    joints: Vec<(u32, [f32; 3])>,
    /// An everyday amount, for the solver's probe.
    unit: f32,
}

impl Field {
    fn add_into(&self, v: &mut [[f32; 3]], j: &mut [[f32; 3]], t: f32) {
        if t == 0.0 {
            return;
        }
        let add = |o: &mut [[f32; 3]], list: &[(u32, [f32; 3])], t: f32| {
            for (i, d) in list {
                let p = &mut o[*i as usize];
                for a in 0..3 {
                    p[a] += d[a] * t;
                }
            }
        };
        add(v, &self.skin, t);
        add(v, &self.heavy, t.max(0.0) * t);
        add(j, &self.joints, t);
    }
}

/// Which bones hold a vertex, and rings and patches to measure, found once
/// on the mean body so every body shape is treated the same.
struct Guide {
    /// Share of arm and hand bones per vertex.
    arm: Vec<f32>,
    /// Arm joints, left then right: shoulder, elbow, wrist.
    arms: [[usize; 3]; 2],
    /// Hip, knee, ankle.
    legs: [[usize; 3]; 2],
    /// Joint belongs to an arm (moves with the shoulder), with its side.
    arm_joint: Vec<f32>,
    spine: usize,
    ring_ribs: Vec<u32>,
    /// Midline of the chest wall under the breasts.
    breastbone: Vec<u32>,
    ring_waist: Vec<u32>,
    ring_hips: Vec<u32>,
    ring_neck: Vec<u32>,
    /// Upper arm, forearm, thigh, calf; left then right.
    limb: [[Vec<u32>; 2]; 4],
    back: [Vec<u32>; 2],
    slope: Vec<u32>,
    chest: Vec<u32>,
    bust: Vec<u32>,
    belly: Vec<u32>,
    buttocks: Vec<u32>,
}

/// Where along a limb its ring sits.
const UPPER_ARM_AT: f32 = 0.52;
const FOREARM_AT: f32 = 0.22;
const THIGH_AT: f32 = 0.38;
const CALF_AT: f32 = 0.30;

const BUST: [f32; 2] = [0.082, 1.250];
const BUTTOCK: [f32; 2] = [0.078, 0.875];

impl Guide {
    fn builtin() -> &'static Guide {
        static G: OnceLock<Guide> = OnceLock::new();
        G.get_or_init(|| Guide::new(Basis::builtin()))
    }

    fn new(b: &Basis) -> Self {
        let joint = |n: &str| {
            b.joints
                .iter()
                .position(|j| j.name == n)
                .expect("the people basis has MHR joints")
        };
        const ARM: [&str; 8] = [
            "uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb",
        ];
        let arm_joint: Vec<f32> = b
            .joints
            .iter()
            .map(|j| match ARM.iter().any(|s| j.name.contains(s)) {
                true if j.name.starts_with("l_") => 1.0,
                true => -1.0,
                false => 0.0,
            })
            .collect();
        let arm: Vec<f32> = (0..b.vertex_count())
            .map(|v| {
                (0..8)
                    .filter(|&k| arm_joint[b.skin_joints[v][k] as usize] != 0.0)
                    .map(|k| b.skin_weights[v][k])
                    .sum()
            })
            .collect();
        let limbs =
            |names: [&str; 3]| ["l_", "r_"].map(|s| names.map(|n| joint(&format!("{s}{n}"))));
        let arms = limbs(["uparm", "lowarm", "wrist"]);
        let legs = limbs(["upleg", "lowleg", "foot"]);
        let find = |f: &dyn Fn([f32; 3], f32) -> bool| -> Vec<u32> {
            (0..b.vertex_count())
                .filter(|&v| f(b.base[v], arm[v]))
                .map(|v| v as u32)
                .collect()
        };
        let level = |y: f32| find(&|p, a| (p[1] - y).abs() < 0.007 && a < 0.2);
        let around = |from: usize, to: usize, at: f32, is_arm: bool| {
            let (p0, p1) = (b.joint_rest[from], b.joint_rest[to]);
            let ax = sub(p1, p0);
            let l2 = dot(ax, ax);
            let half = 0.007 / l2.sqrt();
            find(&|p, a| {
                let d = sub(p, p0);
                let t = dot(d, ax) / l2;
                let r2 = dot(d, d) - t * t * l2;
                (t - at).abs() < half
                    && r2 < 0.14 * 0.14
                    && (a > 0.5) == is_arm
                    && p[0] * p0[0] > 0.0
            })
        };
        let limb = [
            (arms, 0, UPPER_ARM_AT, true),
            (arms, 1, FOREARM_AT, true),
            (legs, 0, THIGH_AT, false),
            (legs, 1, CALF_AT, false),
        ]
        .map(|(l, i, at, is_arm)| [0, 1].map(|s| around(l[s][i], l[s][i + 1], at, is_arm)));
        let n = normals(&b.base, &b.triangles);
        let patch = |c: [f32; 2], r: f32, front: bool| -> Vec<u32> {
            (0..b.vertex_count())
                .filter(|&v| {
                    let p = b.base[v];
                    let d = (p[0].abs() - c[0]).hypot(p[1] - c[1]);
                    d < r && arm[v] < 0.2 && (n[v][2] > 0.2) == front && n[v][2].abs() > 0.2
                })
                .map(|v| v as u32)
                .collect()
        };
        Guide {
            arms,
            legs,
            spine: joint("c_spine3"),
            // The tape runs behind the breasts.
            ring_ribs: level(1.195)
                .into_iter()
                .filter(|&v| {
                    let p = b.base[v as usize];
                    p[2] < 0.06 || !(0.025..0.14).contains(&p[0].abs())
                })
                .collect(),
            breastbone: find(&|p, _| {
                (p[1] - 1.195).abs() < 0.02 && p[0].abs() < 0.015 && p[2] > 0.0
            }),
            ring_waist: level(1.115),
            ring_hips: level(0.875),
            ring_neck: level(1.485)
                .into_iter()
                .filter(|&v| b.base[v as usize][0].abs() < 0.075)
                .collect(),
            limb,
            back: [1.0, -1.0].map(|s| {
                find(&|p, a| {
                    (p[1] - 1.275).abs() < 0.012 && a < 0.35 && p[0] * s > 0.13 && p[2] < 0.05
                })
            }),
            slope: find(&|p, a| {
                a < 0.3 && (0.085..0.115).contains(&p[0].abs()) && p[1] > 1.435 && p[2] < 0.02
            }),
            chest: patch([0.075, 1.325], 0.03, true),
            bust: patch(BUST, 0.035, true),
            belly: patch([0.0, 1.03], 0.035, true),
            buttocks: patch(BUTTOCK, 0.035, false),
            arm,
            arm_joint,
        }
    }

    fn measure(&self, v: &[[f32; 3]], j: &[[f32; 3]]) -> BodyTape {
        let level = |ring: &[u32]| {
            hull(ring.iter().map(|&i| {
                let p = v[i as usize];
                [p[0], p[2]]
            }))
        };
        let limb = |rings: &[Vec<u32>; 2], bones: &[[usize; 3]; 2], from: usize| {
            0.5 * (0..2)
                .map(|s| {
                    let ax = unit(sub(j[bones[s][from + 1]], j[bones[s][from]]));
                    let side = unit(if ax[1].abs() > 0.9 {
                        [ax[1], -ax[0], 0.0]
                    } else {
                        [-ax[2], 0.0, ax[0]]
                    });
                    let up = [
                        ax[1] * side[2] - ax[2] * side[1],
                        ax[2] * side[0] - ax[0] * side[2],
                        ax[0] * side[1] - ax[1] * side[0],
                    ];
                    hull(
                        rings[s]
                            .iter()
                            .map(|&i| [dot(v[i as usize], side), dot(v[i as usize], up)]),
                    )
                })
                .sum::<f32>()
        };
        let mean = |set: &[u32], axis: usize| {
            set.iter().map(|&i| v[i as usize][axis]).sum::<f32>() / set.len().max(1) as f32
        };
        let dist = |a: usize, b: usize| {
            let d = sub(j[a], j[b]);
            dot(d, d).sqrt()
        };
        let spine_z = j[self.spine][2];
        let hip_z = j[self.legs[0][0]][2];
        let mut cm = [0.0; AREAS];
        let mut put = |a: BodyArea, m: f32| cm[a as usize] = m * 100.0;
        put(A::ShoulderWidth, dist(self.arms[0][0], self.arms[1][0]));
        put(
            A::ShoulderSlope,
            mean(&self.slope, 1) - 0.5 * (j[self.arms[0][0]][1] + j[self.arms[1][0]][1]),
        );
        put(A::Neck, level(&self.ring_neck));
        put(A::Ribcage, level(&self.ring_ribs));
        put(A::Back, mean(&self.back[0], 0) - mean(&self.back[1], 0));
        put(A::Chest, mean(&self.chest, 2) - spine_z);
        put(A::Bust, mean(&self.bust, 2) - mean(&self.breastbone, 2));
        put(A::BustLift, mean(&self.bust, 1) - j[self.spine][1]);
        put(A::Waist, level(&self.ring_waist));
        put(A::Belly, mean(&self.belly, 2) - hip_z);
        put(A::Hips, level(&self.ring_hips));
        put(A::Buttocks, hip_z - mean(&self.buttocks, 2));
        put(
            A::ButtockLift,
            mean(&self.buttocks, 1) - j[self.legs[0][0]][1],
        );
        put(A::UpperArms, limb(&self.limb[0], &self.arms, 0));
        put(A::Forearms, limb(&self.limb[1], &self.arms, 1));
        put(A::Thighs, limb(&self.limb[2], &self.legs, 0));
        put(A::Calves, limb(&self.limb[3], &self.legs, 1));
        put(A::LegLength, j[self.legs[0][0]][1]);
        put(
            A::ArmLength,
            0.5 * self
                .arms
                .iter()
                .map(|a| dist(a[0], a[1]) + dist(a[1], a[2]))
                .sum::<f32>(),
        );
        BodyTape { cm }
    }

    /// The fields on this body. Where an area lies is read on the mean body;
    /// which way its skin moves, on the body itself.
    fn fields(&self, v: &[[f32; 3]], j: &[[f32; 3]], k: f32) -> [Field; AREAS] {
        let b = Basis::builtin();
        let n = normals(v, &b.triangles);
        let mut out: [Field; AREAS] = std::array::from_fn(|_| Field {
            skin: Vec::new(),
            heavy: Vec::new(),
            joints: Vec::new(),
            unit: 0.01 * k,
        });
        // Girth fields count in shares of the radius.
        for a in [
            A::Neck,
            A::Ribcage,
            A::Waist,
            A::Hips,
            A::Thighs,
            A::Calves,
            A::UpperArms,
            A::Forearms,
            A::LegLength,
            A::ArmLength,
        ] {
            out[a as usize].unit = 0.05;
        }
        let rest = &b.joint_rest;
        let leg_shift = |y: f32| {
            let hip = 0.86;
            if y < hip {
                (y - 0.08).max(0.0)
            } else {
                (hip - 0.08) * (1.0 - ease(hip, 1.40, y))
            }
        };
        let mid_z = |ring: &[u32]| {
            let (lo, hi) = ring.iter().fold((f32::MAX, f32::MIN), |(l, h), &i| {
                let z = v[i as usize][2];
                (l.min(z), h.max(z))
            });
            0.5 * (lo + hi)
        };
        let (rib_z, waist_z, hip_z, neck_z) = (
            mid_z(&self.ring_ribs),
            mid_z(&self.ring_waist),
            mid_z(&self.ring_hips),
            mid_z(&self.ring_neck),
        );
        for (i, (&c, &p)) in b.base.iter().zip(v).enumerate() {
            let [x, y, z] = c;
            let (ax, s) = (x.abs(), if x < 0.0 { -1.0 } else { 1.0 });
            let arm = self.arm[i];
            let body = 1.0 - ease(0.0, 0.6, arm);
            let mut put = |a: BodyArea, w: f32, d: [f32; 3]| {
                if w.abs() > 1e-4 {
                    out[a as usize].skin.push((i as u32, d.map(|q| q * w)));
                }
            };
            // Lengths and widths of the skeleton.
            let shoulder =
                arm + (1.0 - arm) * ease(0.05, 0.17, ax) * ease(1.16, 1.38, y) * body.max(0.3);
            put(A::ShoulderWidth, shoulder, [s, 0.0, 0.0]);
            put(A::LegLength, leg_shift(y) * (1.0 - arm), [0.0, k, 0.0]);
            if arm > 0.0 {
                let a = self.arms[usize::from(x < 0.0)].map(|q| (rest[q], j[q]));
                put(A::ArmLength, arm, along(&a, c));
            }
            // Neck and shoulders.
            let top = 1.545 - 0.5 * z.max(0.0);
            let neck = plateau(1.425, 1.47, top - 0.035, top, y) * (1.0 - ease(0.07, 0.12, ax));
            put(A::Neck, neck, [p[0], 0.0, p[2] - neck_z]);
            let trap = plateau(0.02, 0.09, 0.11, 0.18, ax)
                * ease(1.30, 1.43, y)
                * (1.0 - ease(1.49, 1.54, y))
                * (1.0 - 0.8 * arm)
                * ease(0.06, -0.02, z).max(0.35);
            put(A::ShoulderSlope, trap, [0.0, 1.0, -0.15]);
            // Torso.
            put(
                A::Ribcage,
                plateau(1.04, 1.19, 1.31, 1.44, y) * body,
                // Mostly wider; the front stays flat under the chest.
                [
                    p[0],
                    0.0,
                    0.85 * (p[2] - rib_z).min(0.0) + 0.35 * (p[2] - rib_z).max(0.0),
                ],
            );
            put(
                A::Waist,
                plateau(0.94, 1.09, 1.13, 1.23, y) * body,
                [p[0], 0.0, 0.8 * (p[2] - waist_z)],
            );
            put(
                A::Hips,
                plateau(0.56, 0.84, 0.90, 1.12, y) * body,
                [p[0], 0.0, 0.55 * (p[2] - hip_z)],
            );
            let lat = plateau(1.17, 1.26, 1.30, 1.40, y)
                * ease(0.07, 0.15, ax)
                * (1.0 - ease(0.02, 0.09, z))
                * (1.0 - ease(0.2, 0.8, arm));
            put(A::Back, lat, [s, 0.0, -0.25]);
            let normal = n[i];
            let front = ease(-0.1, 0.35, b_normal(i)[2]) * body;
            let rear = ease(-0.1, 0.35, -b_normal(i)[2]) * body;
            // Upper chest: a flat fan from the breastbone to the armpit.
            let q = ((ax - 0.078) / 0.098).powi(2) + ((y - 1.315) / 0.082).powi(2);
            put(A::Chest, mound(q) * front, [0.0, 0.0, 1.0]);
            // Bust: long soft upper slope, tight round lower edge.
            let dy = y - BUST[1];
            let ry = if dy > 0.0 { 0.122 } else { 0.076 };
            let rx = if ax > BUST[0] { 0.095 } else { 0.110 };
            let q = ((ax - BUST[0]) / rx).powi(2) + (dy / ry).powi(2);
            let w = mound(q) * front * (0.55 + 0.45 * ease(0.0, 0.07, ax));
            let lower = ease(0.6, -0.9, dy / ry);
            put(
                A::Bust,
                w * (0.85 + 0.25 * lower),
                [0.2 * normal[0], -0.10 - 0.15 * lower, 0.2 * normal[2] + 0.8],
            );
            let hang = w * (0.5 + 0.5 * lower) * 3.0 / k;
            let q = ((ax - BUST[0]) / 0.10).powi(2) + (dy / 0.10).powi(2);
            put(A::BustLift, mound(q) * front, [0.0, 1.0, 0.0]);
            // Belly: one mound, deepest just under the navel.
            let ry = if y > 1.03 { 0.20 } else { 0.15 };
            let q = (x / 0.19).powi(2) + ((y - 1.03) / ry).powi(2);
            put(
                A::Belly,
                mound(q) * front,
                [0.3 * normal[0], 0.0, 0.7 + 0.3 * normal[2]],
            );
            // Buttocks: full below, sloping to the waist above.
            let dy = y - BUTTOCK[1];
            let ry = if dy > 0.0 { 0.135 } else { 0.085 };
            let q = ((ax - BUTTOCK[0]) / 0.105).powi(2) + (dy / ry).powi(2);
            let cleft = ease(0.0, 0.03, ax);
            put(
                A::Buttocks,
                mound(q) * rear * (0.35 + 0.65 * cleft),
                [0.25 * normal[0], 0.0, 0.25 * normal[2] - 0.75],
            );
            put(A::ButtockLift, mound(q) * rear, [0.0, 1.0, 0.0]);
            if hang > 1e-3 {
                let heavy = &mut out[A::Bust as usize].heavy;
                heavy.push((i as u32, [0.0, -hang, 0.0]));
            }
            // Limbs: swell about the bone, fading before the joints.
            let side = usize::from(x < 0.0);
            let mut girth = |a: BodyArea, bones: [usize; 3], from: usize, w: f32, s: [f32; 4]| {
                let (r0, r1) = (rest[bones[from]], rest[bones[from + 1]]);
                let axis = sub(r1, r0);
                let t = dot(sub(c, r0), axis) / dot(axis, axis);
                let w = w * plateau(s[0], s[1], s[2], s[3], t);
                if w > 1e-4 {
                    let (p0, p1) = (j[bones[from]], j[bones[from + 1]]);
                    let u = unit(sub(p1, p0));
                    let d = sub(p, p0);
                    let h = dot(d, u);
                    let radial = std::array::from_fn(|q| (d[q] - u[q] * h) * w);
                    out[a as usize].skin.push((i as u32, radial));
                }
            };
            let (arms, legs) = (self.arms[side], self.legs[side]);
            let is_arm = ease(0.35, 0.9, arm);
            girth(A::UpperArms, arms, 0, is_arm, [-0.05, 0.4, 0.62, 1.05]);
            girth(A::Forearms, arms, 1, is_arm, [-0.12, 0.15, 0.35, 0.95]);
            let leg = (1.0 - ease(0.05, 0.3, arm)) * (1.0 - ease(0.76, 0.97, y));
            girth(A::Thighs, legs, 0, leg, [-0.2, 0.28, 0.44, 0.98]);
            girth(A::Calves, legs, 1, leg, [-0.02, 0.22, 0.38, 0.95]);
        }
        for (i, &r) in rest.iter().enumerate() {
            let s = self.arm_joint[i];
            let i = i as u32;
            if s != 0.0 {
                let a = self.arms[usize::from(s < 0.0)].map(|q| (rest[q], j[q]));
                out[A::ShoulderWidth as usize]
                    .joints
                    .push((i, [s, 0.0, 0.0]));
                out[A::ArmLength as usize].joints.push((i, along(&a, r)));
            } else {
                out[A::LegLength as usize]
                    .joints
                    .push((i, [0.0, leg_shift(r[1]) * k, 0.0]));
            }
        }
        out
    }
}

/// Mean-body normals.
fn b_normal(i: usize) -> [f32; 3] {
    static N: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    N.get_or_init(|| {
        let b = Basis::builtin();
        normals(&b.base, &b.triangles)
    })[i]
}

/// How far a point on the arm moves when both arm bones grow by a full
/// length: `a` = shoulder, elbow, wrist as (mean body, this body).
fn along(a: &[([f32; 3], [f32; 3]); 3], c: [f32; 3]) -> [f32; 3] {
    let mut d = [0.0; 3];
    for w in a.windows(2) {
        let axis = sub(w[1].0, w[0].0);
        let t = (dot(sub(c, w[0].0), axis) / dot(axis, axis)).clamp(0.0, 1.0);
        let real = sub(w[1].1, w[0].1);
        for q in 0..3 {
            d[q] += real[q] * t;
        }
    }
    d
}

pub(crate) fn normals(v: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut n = vec![[0.0f32; 3]; v.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| v[i as usize]);
        let (u, w) = (sub(b, a), sub(c, a));
        let f = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        for &i in t {
            for k in 0..3 {
                n[i as usize][k] += f[k];
            }
        }
    }
    n.into_iter().map(unit).collect()
}

/// Length of a tape pulled tight around points: their convex hull.
fn hull(points: impl Iterator<Item = [f32; 2]>) -> f32 {
    let mut p: Vec<[f32; 2]> = points.collect();
    if p.len() < 3 {
        return 0.0;
    }
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let turn = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut h: Vec<[f32; 2]> = Vec::with_capacity(p.len() + 1);
    for pass in 0..2 {
        let keep = h.len() + 1;
        for &q in &p {
            while h.len() > keep && turn(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
        if pass == 0 {
            p.reverse();
        }
    }
    (0..h.len())
        .map(|i| {
            let (a, b) = (h[i], h[(i + 1) % h.len()]);
            (a[0] - b[0]).hypot(a[1] - b[1])
        })
        .sum()
}
