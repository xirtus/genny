// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Muscles that shorten, thicken and tense as a person moves.
//!
//! For a pose, [`MuscleRig::read`] gives every muscle its length and effort,
//! [`MuscleRig::bulge`] the move that makes on the skin, and
//! [`MuscleRig::inner`] the muscles themselves. Nothing here remembers the
//! last frame: the same pose and effort always give the same shape. What lags,
//! swings or shakes comes after, from whoever simulates soft tissue.
//!
//! - A muscle keeps its volume. What it loses in length it gains in thickness,
//!   in the belly, because a tendon hardly gives.
//! - A tense muscle pulls its tendon a few per cent longer and draws up, so it
//!   thickens even when the joint stays still.
//! - Bone does not give way, so a muscle grows outward and lifts all that lies
//!   on it: brachialis pushes biceps, soleus pushes the calf heads.
//! - [`Load`] works out how hard each muscle has to pull to hold a pose: the
//!   weight of the limbs, of what the hands carry and of the body on its feet,
//!   shared among the muscles that can turn each joint that way.
//!
//! In the stance of the fit ([`crate::fit_stance`]) with no effort, nothing
//! moves: the resting shape belongs to the body.

use std::collections::HashMap;

use bevy_math::{Affine3A, Vec3};
use foreplay_anatomy::pose::{Affine, bone_index};

use crate::inner_body::{Fibre, Tissue, Tree, parallel};
use crate::inner_rig::{InnerRig, KNEECAP, Ride, affine, mix};
use crate::person::{Person, PersonError};

/// Muscle groups, in the order of the body's single-muscle sliders.
pub const MUSCLE_GROUPS: [&str; 18] = [
    "pecs", "delts", "traps", "rear_shoulder", "lats", "lower_back", "abs", "obliques", "serratus",
    "glutes", "biceps", "triceps", "forearm_muscles", "quads", "adductors", "hamstrings", "calf_muscles", "hip_flexors",
];

/// Effort of each group, 0 slack .. 1 all it has, left then right.
pub type Flex = [[f32; 2]; MUSCLE_GROUPS.len()];

/// Newtons a square metre of muscle can pull.
const TENSION: f32 = 6.0e5;
/// Tendon stretch at full effort, share of the whole muscle's length.
const TENDON_GIVE: f32 = 0.035;
/// How much rounder a belly gets at full effort, beyond keeping its volume.
/// Read off ultrasound of a tensed upper arm, about a fifth; a guess for the rest.
const ROUNDING: f32 = 0.16;
/// Fibre lengths a second a muscle shortens at with nothing to pull, about 10
/// for mixed human muscle, and how bent Hill's curve is. Textbook values.
const FASTEST: f32 = 10.0;
const HILL: f32 = 0.25;
/// How hard the shoulder blade's muscles work for each part of what the arm's
/// do. GUESS.
const BLADE: f32 = 0.6;
/// A knee or elbow bent less than this can lock, degrees. GUESS.
const STRAIGHT: f32 = 14.0;
/// Metres of lever the point of the elbow gives the triceps, from about 2.0 to
/// 2.5 cm in measured arms.
const ELBOW_POINT: f32 = 0.022;
const NODES: usize = 12;
/// Ends (0 origin, 1 insertion) and the bone each is fixed to.
const FIXED: [(&str, usize, &str); 9] = [
    ("acromial part of", 0, "scapula"),
    ("clavicular part of left pectoralis", 0, "clavicle"),
    ("clavicular part of right pectoralis", 0, "clavicle"),
    ("coracobrachialis", 0, "scapula"),
    ("long head of left triceps", 0, "scapula"),
    ("long head of right triceps", 0, "scapula"),
    ("short head of left biceps brachii", 1, "radius"),
    ("short head of right biceps brachii", 1, "radius"),
    ("ulnar head of", 1, "carpal_proximal"),
];

/// What brings a group's pull, worked out from its size and lever, to what men
/// of about 75 kg turn a joint with on a dynamometer, in newton metres:
/// elbow bending 70 and stretching 47, trunk forward 249 and back 373. The
/// trunk was measured about the hips with a pad on the chest, which makes
/// about 0.7 of that at the small of the back, where this rig bends: 175 and
/// 260. The rest are left as they come out. Sources: docs/people/inner-body.md.
fn measured(group: &str) -> f32 {
    match group {
        "biceps" => 0.70,
        "triceps" => 1.80,
        "abs" | "obliques" => 0.45,
        "lower_back" => 1.80,
        _ => 1.0,
    }
}

/// Metres a muscle's fibres are long at most. Those along the spine are chains
/// of short ones, each from rib to rib or bone to bone, not one long rope:
/// about 12, 14 and 5 cm in dissected bodies. The rest have no limit.
fn fibres_of(name: &str) -> f32 {
    [("longissimus", 0.12), ("iliocostalis", 0.14), ("multifidus", 0.055), ("spinalis", 0.055)]
        .iter()
        .find(|f| name.contains(f.0))
        .map_or(f32::MAX, |f| f.1)
}

fn group_of(name: &str) -> Option<usize> {
    let has = |k: &[&str]| k.iter().any(|x| name.contains(x));
    if has(&["capitis", "longus colli", "cervicis", " foot", " hand", "brevis of", "hallucis brevis", "digitorum brevis"]) {
        return None;
    }
    let g = match () {
        () if has(&["pectoralis"]) => "pecs",
        () if has(&["deltoid"]) => "delts",
        () if has(&["trapezius", "rhomboid", "levator scapulae"]) => "traps",
        () if has(&["infraspinatus", "teres m", "supraspinatus", "subscapularis"]) && !has(&["pronator"]) => "rear_shoulder",
        () if has(&["latissimus"]) => "lats",
        () if has(&["iliocostalis", "longissimus", "spinalis thoracis", "multifidus", "quadratus lumborum"]) => "lower_back",
        () if has(&["rectus abdominis"]) => "abs",
        () if has(&["external oblique", "internal oblique", "transversus abdominis"]) => "obliques",
        () if has(&["serratus anterior"]) => "serratus",
        () if has(&["iliacus", "psoas major"]) => "hip_flexors",
        () if has(&["gluteus", "tensor fasciae"]) => "glutes",
        () if has(&["biceps brachii", "brachialis", "coracobrachialis"]) => "biceps",
        () if has(&["triceps", "anconeus"]) => "triceps",
        () if has(&["brachioradialis", "carpi", "digitorum superficialis", "digitorum profundus", "extensor digiti", "extensor indicis", "pollicis longus", "pronator", "supinator", "palmaris"]) => "forearm_muscles",
        () if has(&["rectus femoris", "vastus", "sartorius"]) => "quads",
        () if has(&["adductor brevis", "adductor longus", "adductor magnus", "adductor minimus", "gracilis", "pectineus"]) => "adductors",
        () if has(&["biceps femoris", "semitendinosus", "semimembranosus"]) => "hamstrings",
        () if has(&["gastrocnemius", "soleus", "plantaris", "tibialis", "fibularis", "digitorum longus", "hallucis longus", "popliteus"]) => "calf_muscles",
        // The forearm's own finger extensor has no other name.
        () if has(&["extensor digitorum"]) => "forearm_muscles",
        () => return None,
    };
    MUSCLE_GROUPS.iter().position(|x| *x == g)
}

/// One muscle, or one head of one.
#[derive(Clone, Debug)]
pub struct Strand {
    pub name: String,
    /// Index into [`MUSCLE_GROUPS`].
    pub group: usize,
    /// 0 left, 1 right.
    pub side: usize,
    /// Its middle line in the stance, origin to insertion.
    line: Vec<(Vec3, Ride)>,
    /// Joints between its two ends.
    over: Vec<usize>,
    /// Lies round the bone, never clear of it.
    wraps: bool,
    /// Metres along the line in the stance.
    pub length: f32,
    /// Share of the length that is red muscle.
    pub belly: f32,
    /// Newtons at full effort.
    pub strength: f32,
}

/// What a muscle is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MuscleState {
    /// Length now over length in the stance.
    pub stretch: f32,
    /// 0 slack .. 1 all it has.
    pub effort: f32,
    /// Thickness of the belly now over its thickness in the stance.
    pub thickness: f32,
}

/// What moves on the skin, in [`Person::skin`] order.
#[derive(Clone, Debug, Default)]
pub struct Bulge {
    /// Metres to add to each skin position, in the pose.
    pub offset: Vec<Vec3>,
    /// How tense the muscle beneath is, 0..1.
    pub tension: Vec<f32>,
}

/// Weights the muscles have to hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    /// Kilograms in the left and right hand. Less than nought when the hand
    /// pushes on the floor and carries that much of the body, as in a push-up.
    pub hands: [f32; 2],
    /// Share of the body's weight on the left and right foot. `None` shares it
    /// by how near the body's centre of mass stands to each foot that is down.
    /// `Some([0.0; 2])` is a body that sits or lies.
    pub feet: Option<[f32; 2]>,
    /// How far hands and feet push against each other along the floor, for
    /// each newton straight down: 0 on ice, about 0.5 for bare feet on a mat.
    /// It lets wide legs carry the body as struts.
    pub brace: f32,
}

impl Default for Load {
    fn default() -> Self {
        Self { hands: [0.0; 2], feet: None, brace: 0.5 }
    }
}

/// The muscle under a point: which ones, and how many metres of belly.
type Column = [(u16, f32); 6];

/// The muscles of one person.
#[derive(Clone, Debug)]
pub struct MuscleRig {
    pub rig: InnerRig,
    pub strands: Vec<Strand>,
    skin_columns: Vec<Column>,
    skin_normals: Vec<Vec3>,
    /// Columns and outward directions of the scan's muscles and sheets.
    inner_columns: Vec<Vec<(Column, Vec3)>>,
    joints: Vec<Joint>,
    bodies: Vec<Mass>,
    feet: [[usize; 2]; 2],
    hands: [[usize; 2]; 2],
    weight: f32,
}

/// A joint and the bones beyond it.
#[derive(Clone, Debug)]
struct Joint {
    bone: usize,
    /// 1 for a bone that turns with the joint, less for a kneecap.
    beyond: Vec<f32>,
}

/// A piece of the body: its share of the mass, between the heads of two bones.
#[derive(Clone, Copy, Debug)]
struct Mass {
    share: f32,
    from: usize,
    to: usize,
    at: f32,
}

/// Full in the middle of the belly, nothing where it turns to tendon.
fn swell(f: &Fibre) -> f32 {
    (std::f32::consts::PI * f.along.clamp(0.0, 1.0)).sin().max(0.0).powf(0.8) * (1.0 - f.tendon).clamp(0.0, 1.0)
}

fn grid(p: Vec3) -> [i32; 3] {
    (p / CELL).floor().as_ivec3().to_array()
}

const CELL: f32 = 0.009;

/// Muscle points by place: strand, swell.
struct Flesh {
    points: Vec<(Vec3, u16, f32)>,
    bone: HashMap<[i32; 3], ()>,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl Flesh {
    /// The muscle met going inward from `p` against `n`, down to the bone.
    fn column(&self, p: Vec3, n: Vec3) -> Column {
        let mut met: Vec<(u16, f32, f32, f32, f32)> = Vec::new();
        let mut seen: Vec<u32> = Vec::new();
        let steps = (0.085 / CELL) as i32;
        for s in 0..steps {
            let at = p - n * (s as f32 * CELL);
            let c = grid(at);
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &i in self.cells.get(&[c[0] + x, c[1] + y, c[2] + z]).into_iter().flatten() {
                            let (q, m, w) = self.points[i as usize];
                            let deep = (p - q).dot(n);
                            if deep < -0.001 || (p - q - n * deep).length_squared() > CELL * CELL || seen.contains(&i) {
                                continue;
                            }
                            seen.push(i);
                            match met.iter_mut().find(|x| x.0 == m) {
                                Some(x) => *x = (m, x.1.min(deep), x.2.max(deep), x.3 + w, x.4 + 1.0),
                                None => met.push((m, deep, deep, w, 1.0)),
                            }
                        }
                    }
                }
            }
            if s > 1 && self.bone.contains_key(&c) {
                break;
            }
        }
        let mut v: Vec<(u16, f32)> = met.iter().map(|x| (x.0, (x.2 - x.1.max(0.0)) * x.3 / x.4)).filter(|x| x.1 > 1e-4).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.resize(6, (0, 0.0));
        [0, 1, 2, 3, 4, 5].map(|k| v[k])
    }
}

/// Averages columns with their neighbours, `rounds` times.
fn spread(columns: &mut Vec<Column>, triangles: &[[u32; 3]], rounds: usize) {
    let mut beside = vec![Vec::new(); columns.len()];
    for t in triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            beside[a as usize].push(b);
            beside[b as usize].push(a);
        }
    }
    for _ in 0..rounds {
        let next = (0..columns.len())
            .map(|v| {
                let mut sum: Vec<(u16, f32)> = Vec::with_capacity(16);
                let mut put = |c: &Column, w: f32| {
                    for &(m, t) in c.iter().filter(|x| x.1 > 0.0) {
                        match sum.iter_mut().find(|x| x.0 == m) {
                            Some(x) => x.1 += t * w,
                            None => sum.push((m, t * w)),
                        }
                    }
                };
                let n = beside[v].len();
                put(&columns[v], if n == 0 { 1.0 } else { 0.4 });
                for &u in &beside[v] {
                    put(&columns[u as usize], 0.6 / n as f32);
                }
                sum.sort_by(|a, b| b.1.total_cmp(&a.1));
                sum.resize(6, (0, 0.0));
                [0, 1, 2, 3, 4, 5].map(|k| sum[k])
            })
            .collect();
        *columns = next;
    }
}

fn point_normals(p: &[Vec3], t: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for t in t {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let f = (b - a).cross(c - a);
        t.iter().for_each(|&i| n[i as usize] += f);
    }
    n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect()
}

impl MuscleRig {
    /// Reads the muscles of `person` off their fitted scan. Takes seconds.
    ///
    /// # Errors
    /// If the skeleton lacks a bone.
    pub fn new(person: &Person, rig: InnerRig) -> Result<Self, PersonError> {
        let stance = person.bone_matrices(&crate::fit_stance())?;
        let mut strands = Vec::new();
        let (mut hard, mut hard_rides) = (Vec::new(), Vec::new());
        for (i, part) in rig.scan.parts.iter().enumerate().filter(|(_, p)| p.tissue == Tissue::Bone) {
            hard.extend(rig.stance[i].iter().copied());
            hard_rides.extend(rig.rides[i].iter().map(|r| (r, part.name.contains("left"), part.name.contains("right"))));
        }
        let hard = Tree::new(hard);
        // The knob below each knee, left then right.
        let shins: Vec<(Vec3, Ride)> = ["left tibia", "right tibia"]
            .iter()
            .filter_map(|n| {
                let i = rig.scan.parts.iter().position(|p| p.name == *n)?;
                let q = &rig.stance[i];
                let (low, high) = q.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.y), a.1.max(p.y)));
                let share = |p: Vec3| (p.y - low) / (high - low);
                let k = (0..q.len()).filter(|&k| (0.84..0.92).contains(&share(q[k]))).max_by(|&a, &b| q[a].z.total_cmp(&q[b].z))?;
                Some((q[k], rig.rides[i][k]))
            })
            .collect();
        // The back of each heel bone, left then right.
        let heels: Vec<(Vec3, Ride)> = ["left calcaneus", "right calcaneus"]
            .iter()
            .filter_map(|n| {
                let i = rig.scan.parts.iter().position(|p| p.name == *n)?;
                let k = (0..rig.stance[i].len()).min_by(|&a, &b| rig.stance[i][a].z.total_cmp(&rig.stance[i][b].z))?;
                Some((rig.stance[i][k], rig.rides[i][k]))
            })
            .collect();
        let mut flesh = Flesh { points: Vec::new(), bone: HashMap::new(), cells: HashMap::new() };
        for (i, part) in rig.scan.parts.iter().enumerate() {
            let pos = &rig.stance[i];
            if part.tissue == Tissue::Bone {
                flesh.bone.extend(pos.iter().map(|&p| (grid(p), ())));
            }
            let Some(group) = group_of(&part.name).filter(|_| part.tissue == Tissue::Muscle && !part.fibres.is_empty()) else { continue };
            // The middle line: the mean of each slice across the fibres.
            let mut slices = vec![(Vec3::ZERO, 0.0_f32, HashMap::<u16, f32>::new()); NODES];
            for ((&p, f), r) in pos.iter().zip(&part.fibres).zip(&rig.rides[i]) {
                let s = &mut slices[((f.along * NODES as f32) as usize).min(NODES - 1)];
                s.0 += p;
                s.1 += 1.0;
                for &(b, w) in r {
                    *s.2.entry(b).or_default() += w;
                }
            }
            let mut line: Vec<(Vec3, Ride)> = slices
                .into_iter()
                .filter(|s| s.1 > 0.0)
                .map(|(p, n, r)| {
                    let mut r: Vec<(u16, f32)> = r.into_iter().collect();
                    r.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    r.resize(4, (0, 0.0));
                    let sum = r[..4].iter().map(|x| x.1).sum::<f32>().max(1e-9);
                    (p / n, [0, 1, 2, 3].map(|k| (r[k].0, r[k].1 / sum)))
                })
                .collect();
            // Each end holds on to the bone nearest to most of its edge.
            let ends = [0.0_f32, 1.0].map(|end| {
                let mut votes: Vec<(&Ride, usize)> = Vec::new();
                for (&p, _) in pos.iter().zip(&part.fibres).filter(|(_, f)| (f.along - end).abs() < 0.04) {
                    let Some((_, k)) = hard.nearest(p, 0.05, |_| true) else { continue };
                    let ride = hard_rides[k as usize].0;
                    match votes.iter_mut().find(|v| v.0 == ride) {
                        Some(v) => v.1 += 1,
                        None => votes.push((ride, 1)),
                    }
                }
                votes.iter().max_by_key(|v| v.1).map_or(line[if end > 0.5 { line.len() - 1 } else { 0 }].1, |v| *v.0)
            });
            let last = line.len() - 1;
            let mut wraps = false;
            for (end, k) in [(0, 0), (1, last)] {
                line[k].1 = ends[end];
                // The very tip, past the middle of its slice.
                let tip: Vec<Vec3> = pos.iter().zip(&part.fibres).filter(|(_, f)| (f.along - end as f32).abs() < 0.04).map(|x| *x.0).collect();
                if !tip.is_empty() {
                    line[k].0 = tip.iter().sum::<Vec3>() / tip.len() as f32;
                }
            }
            // Where two bones lie close, the nearest is not always the right one.
            for (name, end, onto) in FIXED {
                if part.name.starts_with(name) || part.name.contains(&format!(" {name}")) {
                    let side = if part.name.contains("left") { "L" } else { "R" };
                    if let Some(b) = bone_index(&person.anatomy, &format!("{onto}.{side}")) {
                        line[if end == 0 { 0 } else { last }].1 = [(b as u16, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)];
                    }
                }
            }
            // The scan ends the elbow's flexors at the crook of the arm; their
            // tendons dive on to the shaft.
            if let Some((_, deep)) = [("biceps brachii", 0.03), ("brachialis", 0.015)].iter().find(|x| part.name.contains(x.0)) {
                let (elbow, wrist) = if part.name.contains("left") { ("ulna.L", "carpal_proximal.L") } else { ("ulna.R", "carpal_proximal.R") };
                if let (Some(a), Some(b)) = (bone_index(&person.anatomy, elbow), bone_index(&person.anatomy, wrist)) {
                    line[last].0 += (head(person, &stance, b) - head(person, &stance, a)).normalize_or_zero() * *deep;
                }
            }
            // The thigh's front pulls on the shin through the kneecap.
            if (part.name.contains("vastus") || part.name.contains("rectus femoris"))
                && let Some(&(knob, ride)) = shins.get(usize::from(part.name.contains("right")))
            {
                line[last].1 = [((stance.len() + usize::from(part.name.contains("right"))) as u16, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)];
                wraps = true;
                line.push((knob, ride));
            }
            // The scan keeps the Achilles tendon apart from its muscles.
            if let Some(&(heel, ride)) = heels.get(usize::from(part.name.contains("right"))).filter(|_| ["gastrocnemius", "soleus", "plantaris"].iter().any(|n| part.name.contains(n))) {
                line.push((heel, ride));
            }
            let length: f32 = line.windows(2).map(|w| w[0].0.distance(w[1].0)).sum();
            if line.len() < 5 || length < 0.02 {
                continue;
            }
            let volume = part.triangles.iter().map(|t| { let [a, b, c] = t.map(|i| pos[i as usize]); a.dot(b.cross(c)) }).sum::<f32>().abs() / 6.0;
            let belly = 1.0 - part.fibres.iter().map(|f| f.tendon).sum::<f32>() / part.fibres.len() as f32;
            let m = strands.len() as u16;
            flesh.points.extend(pos.iter().zip(&part.fibres).map(|(&p, f)| (p, m, swell(f))));
            strands.push(Strand {
                name: part.name.clone(),
                group,
                side: usize::from(!part.name.contains("left")),
                line,
                over: Vec::new(),
                wraps,
                length,
                belly: belly.clamp(0.35, 1.0),
                // Fibres run at a slant, over about half of the belly.
                strength: TENSION * volume / (0.5 * length * belly.clamp(0.35, 1.0)).min(fibres_of(&part.name))
                    * measured(MUSCLE_GROUPS[group]),
            });
        }
        for (i, p) in flesh.points.iter().enumerate() {
            flesh.cells.entry(grid(p.0)).or_default().push(i as u32);
        }

        let skin_normals = point_normals(&rig.stance_skin, person.triangles());
        let which: Vec<usize> = (0..rig.stance_skin.len()).collect();
        let mut skin_columns = parallel(&which, |&v| flesh.column(rig.stance_skin[v], skin_normals[v]));
        // Fat passes a push on, but blurs it.
        spread(&mut skin_columns, person.triangles(), 4 + (person.recipe.body_fat.max(0.0) * 40.0) as usize);
        let parts: Vec<usize> = (0..rig.scan.parts.len()).collect();
        let inner_columns = parallel(&parts, |&i| {
            let part = &rig.scan.parts[i];
            if !matches!(part.tissue, Tissue::Muscle | Tissue::Fascia) || group_of(&part.name).is_none() && part.tissue == Tissue::Muscle {
                return Vec::new();
            }
            let out: Vec<Vec3> = rig.under[i].iter().map(|u| skin_normals[u.0 as usize]).collect();
            let mut c: Vec<Column> = rig.stance[i].iter().zip(&out).map(|(&p, &n)| flesh.column(p, n)).collect();
            spread(&mut c, &part.triangles, 5);
            c.into_iter().zip(out).collect()
        });

        let bone = |n: &str| bone_index(&person.anatomy, n).ok_or_else(|| PersonError::Pose(format!("no bone {n}")));
        let bones = person.anatomy.bones();
        let beyond = |j: usize| -> Vec<f32> {
            (0..bones.len())
                .map(|mut b| loop {
                    if b == j {
                        return 1.0;
                    }
                    let up = bones[b].parent as usize;
                    if up >= bones.len() || up == b {
                        return 0.0;
                    }
                    b = up;
                })
                .chain([0.0; 2])
                .collect()
        };
        let mut joints = Vec::new();
        let mut bodies = vec![
            Mass { share: 0.081, from: bone("skull")?, to: bone("skull")?, at: 0.0 },
            // The chest and upper belly bear on the lower back, the hips do not.
            Mass { share: 0.286, from: bone("lumbar_2")?, to: bone("thoracic_4")?, at: 0.5 },
            Mass { share: 0.211, from: bone("sacrum")?, to: bone("lumbar_4")?, at: 0.3 },
        ];
        joints.push(Joint { bone: bone("lumbar_2")?, beyond: beyond(bone("lumbar_2")?) });
        let (mut feet, mut hands) = ([[0; 2]; 2], [[0; 2]; 2]);
        for (k, s) in ["L", "R"].into_iter().enumerate() {
            let b = |n: &str| bone(&format!("{n}.{s}"));
            let (shoulder, elbow, wrist, grip) = (b("humerus")?, b("ulna")?, b("carpal_proximal")?, b("finger_proximal_3")?);
            let (hip, knee, ankle, toe) = (b("femur")?, b("tibia")?, b("talus")?, b("toe_phalanx_proximal_3")?);
            for j in [shoulder, elbow, wrist, hip, knee, ankle] {
                let mut far = beyond(j);
                // Both forearm bones turn at the elbow.
                if j == elbow {
                    beyond(b("radius")?).iter().zip(&mut far).for_each(|(a, f)| *f = f.max(*a));
                }
                if j == hip || j == knee {
                    far[bones.len() + k] = if j == hip { 1.0 } else { KNEECAP };
                }
                joints.push(Joint { bone: j, beyond: far });
            }
            bodies.extend([
                Mass { share: 0.028, from: shoulder, to: elbow, at: 0.44 },
                Mass { share: 0.016, from: elbow, to: wrist, at: 0.43 },
                Mass { share: 0.006, from: wrist, to: grip, at: 0.7 },
                Mass { share: 0.100, from: hip, to: knee, at: 0.43 },
                Mass { share: 0.0465, from: knee, to: ankle, at: 0.43 },
                Mass { share: 0.0145, from: ankle, to: toe, at: 0.5 },
            ]);
            feet[k] = [ankle, toe];
            hands[k] = [wrist, grip];
        }
        let heads: Vec<Vec3> = joints.iter().map(|j| head(person, &stance, j.bone)).collect();
        for s in &mut strands {
            let far = |j: &Joint, r: &Ride| r.iter().map(|x| j.beyond[x.0 as usize] * x.1).sum::<f32>() > 0.5;
            let (a, b) = (s.line[0].1, s.line[s.line.len() - 1].1);
            s.over = (0..joints.len()).filter(|&j| far(&joints[j], &a) != far(&joints[j], &b)).collect();
            let line = s.taut(s.line.iter().map(|x| x.0).collect(), &heads);
            s.length = line.windows(2).map(|w| w[0].distance(w[1])).sum();
        }
        Ok(Self { rig, strands, skin_columns, skin_normals, inner_columns, joints, bodies, feet, hands, weight: person.mass_kg * 9.81 })
    }

    /// Length, effort and thickness of every strand in a pose.
    ///
    /// `flex` is effort on purpose, such as a clenched biceps; `load` adds
    /// what the pose needs. `None` takes the pose as weightless.
    #[must_use]
    pub fn read(&self, person: &Person, mats: &[Affine], flex: &Flex, load: Option<&Load>) -> Vec<MuscleState> {
        let moves = self.rig.moves(mats);
        let heads: Vec<Vec3> = self.joints.iter().map(|j| head(person, mats, j.bone)).collect();
        let lines: Vec<Vec<Vec3>> = self.strands.iter().map(|s| s.taut(s.line.iter().map(|(p, r)| mix(&moves, r).transform_point3(*p)).collect(), &heads)).collect();
        let held = load.map_or_else(|| vec![0.0; self.strands.len()], |l| self.hold(person, mats, &lines, l));
        self.strands
            .iter()
            .zip(&lines)
            .zip(held)
            .map(|((s, line), held)| {
                let stretch = line.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>() / s.length;
                let effort = flex[s.group][s.side].max(held).clamp(0.0, 1.0);
                // Only the belly changes length, and a tense one more so.
                let red = (1.0 + (stretch - 1.0 - TENDON_GIVE * effort) / s.belly).clamp(0.6, 1.5);
                let thickness = red.powf(-0.7) * (1.0 + ROUNDING * effort);
                MuscleState { stretch, effort, thickness }
            })
            .collect()
    }

    /// Turns the efforts of a held pose, in `now`, into those of a moving one.
    /// `before` is how the muscles were `dt` seconds ago.
    ///
    /// A muscle gives less the faster it shortens, so lifting a weight takes
    /// more of it than holding the weight does; it gives more while it is
    /// drawn out, so letting the weight down takes less (Hill's curve).
    /// Momentum is not counted.
    pub fn pace(&self, now: &mut [MuscleState], before: &[MuscleState], dt: f32) {
        if dt <= 0.0 {
            return;
        }
        for ((s, now), was) in self.strands.iter().zip(now).zip(before) {
            // Its fibres are about half as long as its belly.
            let speed = (was.stretch - now.stretch) / (0.5 * s.belly * dt * FASTEST);
            let gives = if speed > 0.0 {
                ((1.0 - speed) / (1.0 + speed / HILL)).max(0.25)
            } else {
                1.0 + 0.4 * (-speed / 0.1).min(1.0)
            };
            now.effort = (now.effort / gives).min(1.0);
        }
    }

    /// How hard each strand pulls to keep the pose still, 0..1.
    fn hold(&self, person: &Person, mats: &[Affine], lines: &[Vec<Vec3>], load: &Load) -> Vec<f32> {
        let head = |b: usize| head(person, mats, b);
        // Every weight with the bone that carries it.
        let mut pulls: Vec<(Vec3, usize, f32)> =
            self.bodies.iter().map(|m| (head(m.from).lerp(head(m.to), m.at), m.from, -m.share * self.weight)).collect();
        // What the hands hold hangs from the grip; the floor meets the palm.
        let mut ground: Vec<(Vec3, usize, f32)> = Vec::new();
        for (h, kg) in self.hands.iter().zip(load.hands) {
            if kg < 0.0 {
                ground.push((head(h[0]).lerp(head(h[1]), 0.4), h[0], -kg * 9.81));
            } else {
                pulls.push((head(h[1]), h[0], -kg * 9.81));
            }
        }
        let total: f32 = pulls.iter().map(|p| p.2).sum();
        let centre = pulls.iter().map(|p| p.0 * p.2).sum::<Vec3>() / total;
        let left = (-total - ground.iter().map(|g| g.2).sum::<f32>()).max(0.0);
        let soles = self.feet.map(|f| (head(f[0]), head(f[1])));
        let low = soles.iter().map(|s| s.0.y.min(s.1.y)).fold(f32::MAX, f32::min);
        let share = load.feet.unwrap_or_else(|| {
            let near = soles.map(|(a, b)| {
                let down = 1.0 - ((a.y.min(b.y) - low) / 0.04).clamp(0.0, 1.0);
                let m = (a + b) * 0.5 - centre;
                down / (m.x.hypot(m.z) + 0.03)
            });
            near.map(|n| n / (near[0] + near[1]).max(1e-6))
        });
        for ((a, b), (f, s)) in soles.into_iter().zip(self.feet.iter().zip(share)) {
            // The ground pushes under the centre of mass, within the foot.
            let along = b - a;
            let t = ((centre - a).dot(along) / along.length_squared().max(1e-6)).clamp(0.2, 1.0);
            ground.push((a + along * t, f[0], left * s));
        }
        // Hands and feet push along the floor towards the centre of mass, and
        // what they push along the floor comes to nothing in all.
        let mut sideways: Vec<Vec3> = ground
            .iter()
            .map(|g| {
                let to = centre - g.0;
                Vec3::new(to.x, 0.0, to.z) / to.y.max(0.1)
            })
            .map(|t| t.clamp_length_max(load.brace.max(0.0)))
            .zip(&ground)
            .map(|(t, g)| t * g.2)
            .collect();
        let (rest, down) = (sideways.iter().sum::<Vec3>(), ground.iter().map(|g| g.2).sum::<f32>().max(1.0));
        sideways.iter_mut().zip(&ground).for_each(|(s, g)| *s -= rest * (g.2 / down));
        let pulls: Vec<(Vec3, usize, Vec3)> = pulls
            .into_iter()
            .map(|p| (p.0, p.1, Vec3::Y * p.2))
            .chain(ground.iter().zip(sideways).map(|(g, s)| (g.0, g.1, Vec3::Y * g.2 + s)))
            .collect();
        let mut effort = vec![0.0_f32; lines.len()];
        for (k, j) in self.joints.iter().enumerate() {
            let at = head(j.bone);
            let turn: Vec3 = pulls.iter().filter(|p| j.beyond[p.1] > 0.5).map(|p| (p.0 - at).cross(p.2)).sum();
            let need = turn.length();
            if need < 0.2 || self.locked(k, mats, &head, turn) {
                continue;
            }
            let axis = -turn / need;
            // What each strand that crosses the joint could do about it.
            let extends = self.bends(k, mats).map_or(0.0, |b| -axis.dot(b));
            let could: Vec<f32> = self
                .strands
                .iter()
                .zip(lines)
                .map(|(s, line)| {
                    if !s.over.contains(&k) || k == 0 && MUSCLE_GROUPS[s.group] == "lats" {
                        return 0.0;
                    }
                    let mut lever = self.lever(s, line, j, at, axis);
                    // The point of the elbow holds the triceps' tendon off the
                    // joint however far it bends; a straight line cuts past it.
                    if k % 6 == 2 && s.name.contains("triceps brachii") {
                        lever = lever.max(ELBOW_POINT * extends);
                    }
                    lever * s.strength
                })
                .collect();
            let all: f32 = could.iter().filter(|c| **c > 0.0).sum();
            let most = could.iter().copied().fold(0.0, f32::max);
            if all < 1.0 {
                continue;
            }
            let share = need / all;
            for ((e, c), s) in effort.iter_mut().zip(could).zip(&self.strands) {
                let lever = c / s.strength;
                if c > 0.0 {
                    // Those with a poor lever join in less.
                    let use_ = (lever / 0.012).min(1.0) * (c / most * 6.0).min(1.0);
                    *e = e.max(share * use_);
                }
            }
        }
        let mut effort: Vec<f32> = effort.into_iter().map(|e| e.min(1.0)).collect();
        // The shoulder blade is no joint of its own here, but it has to be
        // held: these work along with what moves the arm.
        for side in 0..2 {
            let most = |g: &str| self.strands.iter().zip(&effort).filter(|(s, _)| s.side == side && MUSCLE_GROUPS[s.group] == g).map(|x| *x.1).fold(0.0, f32::max);
            let (raise, push) = (most("delts"), most("pecs"));
            for (s, e) in self.strands.iter().zip(&mut effort).filter(|x| x.0.side == side) {
                match MUSCLE_GROUPS[s.group] {
                    "traps" => *e = e.max(BLADE * raise),
                    "serratus" => *e = e.max(BLADE * raise.max(push)),
                    _ => {}
                }
            }
        }
        effort
    }

    /// Whether joint `k` is a straight knee or elbow that `turn` presses
    /// further straight: the bones and bands carry that, not muscle.
    fn locked(&self, k: usize, mats: &[Affine], head: &impl Fn(usize) -> Vec3, turn: Vec3) -> bool {
        let Some(bends) = self.bends(k, mats) else { return false };
        let [a, b, c] = [k - 1, k, k + 1].map(|i| head(self.joints[i].bone));
        (b - a).angle_between(c - b).to_degrees() < STRAIGHT && turn.dot(bends) < 0.0
    }

    /// The axis a knee or elbow bends about in this pose, if `k` is one.
    fn bends(&self, k: usize, mats: &[Affine]) -> Option<Vec3> {
        // The lower back comes first, then six joints a side: shoulder,
        // elbow, wrist, hip, knee, ankle.
        let closes = match (k.checked_sub(1)? % 6, (k - 1) / 6) {
            (4, _) => Vec3::X,
            (1, 0) => Vec3::NEG_Y,
            (1, _) => Vec3::Y,
            _ => return None,
        };
        Some(affine(&mats[self.joints[k - 1].bone]).transform_vector3(closes))
    }

    /// Metres of lever a strand has at a joint, to turn what lies beyond it
    /// about `axis`; negative if it turns it back. It is how much the strand
    /// shortens for each radian the joint gives way.
    fn lever(&self, s: &Strand, line: &[Vec3], j: &Joint, at: Vec3, axis: Vec3) -> f32 {
        let goes = |k: usize| {
            let far: f32 = s.line[k].1.iter().map(|x| j.beyond[x.0 as usize] * x.1).sum();
            axis.cross(line[k] - at) * far
        };
        (1..line.len()).map(|k| (line[k - 1] - line[k]).normalize_or_zero().dot(goes(k) - goes(k - 1))).sum()
    }

    /// The skin's move and tension for these states, on top of [`Person::skin`].
    #[must_use]
    pub fn bulge(&self, mats: &[Affine], states: &[MuscleState]) -> Bulge {
        let moves = self.rig.moves(mats);
        let mut b = Bulge::default();
        for ((c, &n), r) in self.skin_columns.iter().zip(&self.skin_normals).zip(&self.rig.skin_rides) {
            let up = rise(c, states);
            b.offset.push(if up == 0.0 { Vec3::ZERO } else { turn(&moves, r, n) * up });
            let (all, tense) = c.iter().fold((0.004, 0.0), |(a, t), x| (a + x.1, t + x.1 * states.get(x.0 as usize).map_or(0.0, |s| s.effort)));
            b.tension.push(tense / all);
        }
        b
    }

    /// Every inner part in the pose, muscles shaped by `states`. `skin` is
    /// [`Person::skin`] before any bulge.
    #[must_use]
    pub fn inner(&self, mats: &[Affine], skin: &[[f32; 3]], states: &[MuscleState]) -> Vec<Vec<Vec3>> {
        self.rig.pose_with(mats, skin, |i, v| self.inner_columns[i].get(v).map_or(Vec3::ZERO, |(c, n)| *n * rise(c, states)))
    }

    /// The strongest effort in each group.
    #[must_use]
    pub fn groups(&self, states: &[MuscleState]) -> Flex {
        let mut f = Flex::default();
        for (s, m) in self.strands.iter().zip(states) {
            let e = &mut f[s.group][s.side];
            *e = e.max(m.effort);
        }
        f
    }
}

/// Where a joint is in the pose.
fn head(person: &Person, mats: &[Affine], bone: usize) -> Vec3 {
    let h = person.anatomy.bones()[bone].head;
    affine(&mats[bone]).transform_point3(Vec3::new(h[0], h[1], h[2]))
}

impl Strand {
    /// Pulls the line straight where nothing holds it in, as a biceps does
    /// across a bent elbow. Where that would cut nearer to a joint, the line
    /// stays: there it wraps the bone.
    fn taut(&self, mut line: Vec<Vec3>, joints: &[Vec3]) -> Vec<Vec3> {
        for _ in 0..if self.wraps || self.over.is_empty() { 0 } else { 30 } {
            for k in 1..line.len() - 1 {
                // Overshoot, to settle in fewer rounds.
                let to = line[k].lerp((line[k - 1] + line[k + 1]) * 0.5, 1.6);
                let at = |p: Vec3| self.over.iter().map(|&j| joints[j].distance_squared(p)).fold(f32::MAX, f32::min);
                if at(to) > at(line[k]) {
                    line[k] = to;
                }
            }
        }
        line
    }
}

fn turn(moves: &[Affine3A], r: &Ride, n: Vec3) -> Vec3 {
    mix(moves, r).transform_vector3(n).normalize_or_zero()
}

/// Metres a point rises on the muscles under it.
fn rise(c: &Column, states: &[MuscleState]) -> f32 {
    let sum: f32 = c.iter().filter(|x| x.1 > 0.0).map(|&(m, t)| t * (states[m as usize].thickness - 1.0)).sum();
    // Skin and sheath hold on: past a centimetre or so it takes ever more.
    0.03 * (sum / 0.03).tanh()
}
