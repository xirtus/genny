// SPDX-License-Identifier: GPL-3.0-only

//! Muscle that tires and comes back.
//!
//! Each group of muscles is kept in three states: resting, active and
//! fatigued. Effort moves muscle from resting to active, work moves active
//! muscle to fatigued, and rest moves fatigued muscle back. When there is not
//! enough left to meet what is asked, the task fails: that is the moment a
//! held weight drops or a grip gives.
//!
//! Source: Xia & Frey Law 2008, and the fitted rates in Frey-Law, Looft &
//! Heitsman 2012, "A three-compartment muscle fatigue model accurately
//! predicts joint-specific maximum endurance times for sustained isometric
//! tasks" (doi 10.1016/j.jbiomech.2012.04.018), Table 1. The endurance curves
//! those rates reproduce are from Frey Law & Avin 2010, "Endurance time is
//! joint-specific" (doi 10.1080/00140130903389068), Table 2:
//! `seconds = b0 * effort^b1`, effort as a fraction of the most that group
//! can do.
//!
//! The model is of holding still. Shortening and lengthening work, and the
//! way whole-body endurance also runs out of fuel and breath, are handled
//! elsewhere ([`crate::Physiology`] feeds its own whole-body fatigue in).

/// A group of muscles that tires at its own rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Group {
    Ankle,
    Knee,
    Trunk,
    Shoulder,
    Elbow,
    /// Hand and grip.
    Grip,
    /// Anything not listed: the average of the measured joints.
    General,
}

/// How many [`Group`]s there are.
pub const GROUPS: usize = 7;

impl Group {
    pub const ALL: [Group; GROUPS] = [
        Group::Ankle,
        Group::Knee,
        Group::Trunk,
        Group::Shoulder,
        Group::Elbow,
        Group::Grip,
        Group::General,
    ];

    /// How fast working muscle tires and tired muscle comes back, per second
    /// (Frey-Law et al. 2012, Table 1).
    #[must_use]
    pub const fn rates(self) -> (f32, f32) {
        match self {
            Group::Ankle => (0.005_89, 0.000_58),
            Group::Knee => (0.015_00, 0.001_49),
            Group::Trunk => (0.007_55, 0.000_75),
            Group::Shoulder => (0.018_20, 0.001_68),
            Group::Elbow => (0.009_12, 0.000_94),
            Group::Grip => (0.009_80, 0.000_64),
            Group::General => (0.009_70, 0.000_91),
        }
    }

    /// How long this group can hold `effort` (a fraction of the most it can
    /// do) before it gives, seconds, as measured across the literature
    /// (Frey Law & Avin 2010, Table 2). Used to check the model, not by it.
    #[must_use]
    pub fn measured_endurance_s(self, effort: f32) -> f32 {
        let (b0, b1) = match self {
            Group::Ankle => (34.71, -2.06),
            Group::Knee => (19.38, -1.88),
            Group::Trunk => (22.69, -2.27),
            Group::Shoulder => (14.86, -1.83),
            Group::Elbow => (17.98, -2.21),
            Group::Grip => (33.55, -1.61),
            Group::General => (21.92, -1.98),
        };
        b0 * effort.clamp(0.02, 1.0).powf(b1)
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Group::Ankle => "ankle",
            Group::Knee => "knee",
            Group::Trunk => "trunk",
            Group::Shoulder => "shoulder",
            Group::Elbow => "elbow",
            Group::Grip => "grip",
            Group::General => "general",
        }
    }
}

/// How fast muscle is called up, per second (the tracking factor `L` of the
/// paper: fast enough next to the tiring that its exact value does not
/// matter).
const CALL_UP: f32 = 10.0;

/// One group's three states, each a share of what the group could do fresh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupState {
    /// Muscle doing the work now, 0..1.
    pub active: f32,
    /// Muscle that has had enough, 0..1.
    pub tired: f32,
    /// Muscle still in reserve, 0..1.
    pub resting: f32,
}

impl Default for GroupState {
    fn default() -> Self {
        Self {
            active: 0.0,
            tired: 0.0,
            resting: 1.0,
        }
    }
}

impl GroupState {
    /// The most this group could put out right now, 0..1.
    #[must_use]
    pub fn capacity(&self) -> f32 {
        (self.active + self.resting).clamp(0.0, 1.0)
    }
}

/// Every group of one body.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Fatigue {
    pub groups: [GroupState; GROUPS],
    /// How much the whole body is flagging for reasons that are not one
    /// group's: breath, heat, fuel, acid. 0..1, filled in by
    /// [`crate::Physiology`].
    pub whole_body: f32,
}

impl std::ops::Index<Group> for Fatigue {
    type Output = GroupState;
    fn index(&self, g: Group) -> &GroupState {
        &self.groups[g as usize]
    }
}
impl std::ops::IndexMut<Group> for Fatigue {
    fn index_mut(&mut self, g: Group) -> &mut GroupState {
        &mut self.groups[g as usize]
    }
}

impl Fatigue {
    /// Moves every group on by `dt` seconds. `asked` is what each group is
    /// being asked for, 0..1 of what it could do fresh.
    ///
    /// Returns, for each group, what it is actually managing to put out: less
    /// than it was asked once it has tired.
    pub fn step(&mut self, dt: f32, asked: &[f32; GROUPS]) -> [f32; GROUPS] {
        let mut out = [0.0; GROUPS];
        for (i, g) in Group::ALL.into_iter().enumerate() {
            let (fatigue, recover) = g.rates();
            let s = &mut self.groups[i];
            let want = asked[i].clamp(0.0, 1.0);
            // Call up what is wanted, out of what is left. The call is quick
            // next to the tiring, and is integrated exactly so that the step
            // size cannot make it ring.
            let reachable = want.min(s.active + s.resting);
            let moved = (reachable - s.active) * (1.0 - (-CALL_UP * dt).exp());
            s.active += moved;
            s.resting -= moved;
            // Working muscle tires; tired muscle comes back.
            let to_tired = s.active * (1.0 - (-fatigue * dt).exp());
            let to_rest = s.tired * (1.0 - (-recover * dt).exp());
            s.active = (s.active - to_tired).max(0.0);
            s.tired = (s.tired + to_tired - to_rest).clamp(0.0, 1.0);
            s.resting = (s.resting + to_rest).clamp(0.0, 1.0);
            let sum = s.active + s.tired + s.resting;
            if sum > 1.0e-6 {
                s.active /= sum;
                s.tired /= sum;
                s.resting /= sum;
            }
            out[i] = s.active;
        }
        out
    }

    /// How long this group could hold `effort` from where it is now, seconds,
    /// by running the model forward. `None` means it can hold it for longer
    /// than `most_s`.
    #[must_use]
    pub fn endurance_s(mut self, group: Group, effort: f32, most_s: f32) -> Option<f32> {
        let mut asked = [0.0; GROUPS];
        asked[group as usize] = effort;
        let dt = 0.25;
        let mut t = 0.0;
        while t < most_s {
            self.step(dt, &asked);
            t += dt;
            // It has given when there is no longer enough muscle left to put
            // out what it was asked for.
            if self[group].capacity() < effort - 0.001 {
                return Some(t);
            }
        }
        None
    }
}
