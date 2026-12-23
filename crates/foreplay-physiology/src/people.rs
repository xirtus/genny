// SPDX-License-Identifier: GPL-3.0-only

//! Joining this model to a person's muscles and to Jiggle.
//!
//! The muscle rig knows what each muscle is asked for, from the pose, the
//! load and any flexing on purpose. This model knows what a tired muscle can
//! still give. [`FlexingBody`] puts the two together once a frame, and the
//! answer goes to Jiggle as tension under each point of the skin: a tensed
//! muscle holds still, a slack or spent one swings.
//!
//! It is tension under the skin and not `JiggleControls::firmness`, because
//! that dial stiffens fat too, and tensing a thigh does not firm a belly.

use crate::{Activity, GROUPS, Group, PelvicTissueDrive, Physiology, RegionalPlugin, Subject};
use foreplay_people::{Bulge, Flex, Load, MUSCLE_GROUPS, MuscleRig, MuscleState, Person, PoseSpec};

/// The joint whose endurance a muscle group is counted with.
#[must_use]
pub fn joint_of(muscle_group: &str) -> Group {
    match muscle_group {
        "calf_muscles" => Group::Ankle,
        "quads" | "hamstrings" | "adductors" | "glutes" | "hip_flexors" => Group::Knee,
        "lower_back" | "abs" | "obliques" | "serratus" => Group::Trunk,
        "pecs" | "delts" | "traps" | "rear_shoulder" | "lats" => Group::Shoulder,
        "biceps" | "triceps" => Group::Elbow,
        "forearm_muscles" => Group::Grip,
        _ => Group::General,
    }
}

/// What the rig asks of each joint: its hardest working muscle, either side.
/// The endurance data is for one joint, so left and right tire together.
#[must_use]
pub fn effort_of(flex: &Flex) -> [f32; GROUPS] {
    let mut out = [0.0_f32; GROUPS];
    for (name, sides) in MUSCLE_GROUPS.iter().zip(flex) {
        let e = &mut out[joint_of(name) as usize];
        *e = e.max(sides[0]).max(sides[1]);
    }
    out
}

/// How much of each muscle group is at work: its muscles' efforts weighed by
/// their strength. One small muscle at its limit does not tire a whole joint.
#[must_use]
pub fn shared(rig: &MuscleRig, states: &[MuscleState]) -> Flex {
    let (mut sum, mut all) = (Flex::default(), Flex::default());
    for (s, m) in rig.strands.iter().zip(states) {
        sum[s.group][s.side] += m.effort * s.strength;
        all[s.group][s.side] += s.strength;
    }
    for (a, b) in sum.iter_mut().flatten().zip(all.iter().flatten()) {
        *a /= b.max(1.0e-6);
    }
    sum
}

/// A person's insides driven by what their muscles are doing.
#[derive(Clone, Debug)]
pub struct FlexingBody {
    /// Heart, vessels, breathing, blood, muscle.
    pub inside: Physiology,
    /// The muscles after the last step, to tell how fast they move.
    before: Vec<MuscleState>,
}

impl FlexingBody {
    #[must_use]
    pub fn new(who: Subject) -> Self {
        Self {
            inside: Physiology::new(who),
            before: Vec::new(),
        }
    }

    /// Moves the body on by `dt` seconds in this pose and returns the bulge
    /// and tension of its muscles. Add the offsets to the skin and pass
    /// `tension` to `JiggleDrive`.
    ///
    /// `doing.effort` is raised to what the pose, the load and `flex` need;
    /// the rest of `doing` is taken as it is. A spent muscle gives only what
    /// it has left, so its tension drops while the pose stays the caller's.
    ///
    /// # Errors
    /// When the pose does not fit the person's skeleton.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f32,
        person: &Person,
        rig: &MuscleRig,
        pose: &PoseSpec,
        flex: &Flex,
        load: Option<&Load>,
        doing: &Activity,
    ) -> Result<Bulge, foreplay_people::PersonError> {
        let (bulge, _) =
            self.step_inner(dt, person, rig, pose, flex, load, doing, None)?;
        Ok(bulge)
    }

    /// Same as [`Self::step`], additionally stepping regional plugins each
    /// substep and returning any sanitized [`PelvicTissueDrive`].
    ///
    /// # Errors
    /// When the pose does not fit the person's skeleton.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_plugins(
        &mut self,
        dt: f32,
        person: &Person,
        rig: &MuscleRig,
        pose: &PoseSpec,
        flex: &Flex,
        load: Option<&Load>,
        doing: &Activity,
        plugins: &mut [&mut dyn RegionalPlugin],
    ) -> Result<(Bulge, Option<PelvicTissueDrive>), foreplay_people::PersonError> {
        self.step_inner(dt, person, rig, pose, flex, load, doing, Some(plugins))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_inner(
        &mut self,
        dt: f32,
        person: &Person,
        rig: &MuscleRig,
        pose: &PoseSpec,
        flex: &Flex,
        load: Option<&Load>,
        doing: &Activity,
        plugins: Option<&mut [&mut dyn RegionalPlugin]>,
    ) -> Result<(Bulge, Option<PelvicTissueDrive>), foreplay_people::PersonError> {
        let mats = person.bone_matrices(pose)?;
        let mut states = rig.read(person, &mats, flex, load);
        let held = states.clone();
        rig.pace(&mut states, &self.before, dt);
        let mut doing = *doing;
        for (e, asked) in doing
            .effort
            .iter_mut()
            .zip(effort_of(&shared(rig, &states)))
        {
            *e = e.max(asked);
        }
        let drive = match plugins {
            Some(plugins) => self.inside.advance_with_plugins(dt, &doing, plugins),
            None => {
                self.inside.advance(dt, &doing);
                None
            }
        };
        // A flex on purpose fades as the muscle tires, and its bulge with it.
        let mut left = *flex;
        for (name, sides) in MUSCLE_GROUPS.iter().zip(&mut left) {
            let most = self.inside.fatigue[joint_of(name)].capacity();
            *sides = sides.map(|e| e.min(most));
        }
        states = rig.read(person, &mats, &left, load);
        rig.pace(&mut states, &self.before, dt);
        self.before = held;
        for (state, strand) in states.iter_mut().zip(&rig.strands) {
            let joint = joint_of(MUSCLE_GROUPS[strand.group]);
            state.effort = state.effort.min(self.inside.fatigue[joint].capacity());
        }
        Ok((rig.bulge(&mats, &states), drive))
    }
}
