// SPDX-License-Identifier: GPL-3.0-only

//! Breathing: how much air the body asks for, how it splits that into deep or
//! quick breaths, and what holding the breath feels like.
//!
//! The controller aims the air that reaches the gas-exchanging part of the
//! lungs at whatever keeps carbon dioxide at its set point,
//! `VA = 863 VCO2 / PaCO2`, and then moves that set point: acid blood and thin
//! air push it down, which is why someone working hard blows off carbon
//! dioxide and someone high up blows off a great deal more.
//!
//! Sources:
//! * The 863 constant and the dead-space split: any respiratory physiology
//!   text; dead space taken as 2.2 mL/kg plus the airway's own.
//! * How far the set point moves in thin air: Operation Everest II (Sutton et
//!   al. 1988, doi 10.1152/jappl.1988.64.4.1309), where at an inspired oxygen
//!   pressure of 43 mmHg arterial carbon dioxide fell to 11 mmHg.
//! * Holding the breath: Parkes 2006 (doi 10.1113/expphysiol.2005.031625).
//!   The urge is modelled as a feeling that grows, not as a hard limit: the
//!   breath comes well before anything runs out, and a big breath in or a few
//!   breaths of oxygen first make it longer.
//!
//! The time constants and the shape of the urge are our estimates.

use crate::subject::Subject;

/// The state of one person's breathing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breathing {
    /// Air that reaches the gas-exchanging part of the lungs, L/min.
    pub ventilation: f32,
    /// Air in one breath, litres.
    pub tidal_l: f32,
    /// Breaths a minute.
    pub rate: f32,
    /// Where in the breath the chest is: 0 a rested breath out, 1 full.
    pub depth: f32,
    /// How badly the body wants to breathe, 0 easy .. 1 about to give in.
    pub urge: f32,
    /// How long the breath has been held, seconds.
    pub held_s: f32,
    phase: f32,
    dead_l: f32,
}

/// What the blood is telling the breathing centre this step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chemistry {
    /// Carbon dioxide reaching the lungs, L/min.
    pub vco2_l: f32,
    /// Arterial carbon dioxide pressure, mmHg.
    pub paco2: f32,
    /// Arterial oxygen pressure, mmHg.
    pub pao2: f32,
    /// Arterial pH.
    pub ph: f32,
}

impl Breathing {
    #[must_use]
    pub fn new(who: &Subject) -> Self {
        Self {
            ventilation: 6.0,
            tidal_l: 0.5,
            rate: 12.0,
            depth: 0.0,
            urge: 0.0,
            held_s: 0.0,
            phase: 0.0,
            dead_l: 0.0022 * who.mass_kg,
        }
    }

    /// Air that reaches the gas-exchanging part of the lungs, L/min.
    #[must_use]
    pub fn alveolar(&self) -> f32 {
        (self.tidal_l - self.dead_l).max(0.02) * self.rate
    }

    /// All the air moved in a minute, litres, the dead space included: what a
    /// mouthpiece would measure.
    #[must_use]
    pub fn moved(&self) -> f32 {
        self.tidal_l * self.rate
    }

    /// The carbon dioxide pressure the body is aiming for, mmHg: lower when
    /// the blood is acid and much lower when the air is thin.
    #[must_use]
    pub fn set_point(ph: f32, pao2_mmhg: f32) -> f32 {
        let acid = ((7.4 - ph) / 0.2).clamp(0.0, 1.5);
        let thin = smooth(68.0, 26.0, pao2_mmhg).powf(1.6);
        (40.0 - 7.0 * acid - 32.0 * thin).clamp(6.0, 48.0)
    }

    /// Moves breathing on by `dt` seconds.
    ///
    /// * `vco2_l` is the carbon dioxide reaching the lungs, L/min.
    /// * `hold` is 0 for breathing freely and 1 for holding the breath.
    /// * `command` is effort as the brain orders it, 0..1, which lifts
    ///   breathing before the blood has changed at all.
    pub fn step(&mut self, dt: f32, who: &Subject, blood: Chemistry, hold: f32, command: f32) {
        self.step_with_drive(dt, who, blood, hold, command, 0.0);
    }

    /// Moves breathing on by `dt` seconds with an optional extra respiratory
    /// drive from regional plugins (`0.0..=2.0`).
    ///
    /// Passing `0.0` is identical to [`Self::step`].
    pub fn step_with_drive(
        &mut self,
        dt: f32,
        who: &Subject,
        blood: Chemistry,
        hold: f32,
        command: f32,
        extra_drive: f32,
    ) {
        let Chemistry {
            vco2_l,
            paco2,
            pao2,
            ph,
        } = blood;
        let hold = hold.clamp(0.0, 1.0);
        let extra_drive =
            crate::plugin::sanitize_range(extra_drive, 0.0, crate::plugin::MAX_VENTILATION_DRIVE, 0.0);
        let set = Self::set_point(ph, pao2);
        // What the controller wants, plus a push from the brain that does not
        // wait for the blood, plus a trim for the error left over.
        let want_alveolar = (863.0 * vco2_l.max(0.01) / set.max(8.0))
            * (1.0 + 0.25 * (paco2 - set).clamp(-1.0, 8.0) / 8.0)
            + 3.0 * command
            + 6.0 * extra_drive;
        let vital = who.lungs_l();
        let most = 30.0 * vital;
        let want_alveolar = (want_alveolar.min(most * 0.8) * (1.0 - hold)).max(0.5 * (1.0 - hold));
        ease(&mut self.ventilation, want_alveolar, dt, 14.0, 24.0);
        // Deep before quick: each breath grows from a resting 7 mL/kg towards
        // well over half the vital capacity, and only then does the rate
        // climb. Air moved is what reaches the lungs plus what only fills the
        // airway and comes straight back out.
        let (rest_tidal, most_tidal) = (0.0070 * who.mass_kg, 0.58 * vital);
        let reach = self.ventilation;
        self.tidal_l = rest_tidal
            + (most_tidal - rest_tidal) * (1.0 - (-(reach - 4.0).max(0.0) / (4.5 * vital)).exp());
        self.rate = (reach / (self.tidal_l - self.dead_l).max(0.03)).clamp(6.0, 64.0);

        // Holding the breath. The urge grows from the carbon dioxide rising
        // and from the diaphragm being held still, and it does not stop at 1.
        if hold > 0.5 {
            self.held_s += dt;
            // Carbon dioxide does not stop mattering once it is high, so this
            // term keeps growing; breathing oxygen first takes the second term
            // away and the hold runs on until the first alone gives in.
            let gas = ((paco2 - 42.0) / 21.0).max(0.0) + 0.6 * smooth(82.0, 42.0, pao2);
            let still = smooth(12.0, 80.0, self.held_s);
            ease(
                &mut self.urge,
                (0.62 * gas + 0.5 * still).min(1.4),
                dt,
                3.0,
                3.0,
            );
        } else {
            self.held_s = 0.0;
            ease(&mut self.urge, 0.0, dt, 2.0, 6.0);
            self.phase = (self.phase + dt * self.rate / 60.0).fract();
        }
        self.depth = self.breath_shape(hold);
    }

    /// True when the body is about to take the breath whatever it is told.
    #[must_use]
    pub fn at_breakpoint(&self) -> bool {
        self.urge >= 1.0
    }

    /// Where the chest is in this breath, 0..1: in is quicker than out at
    /// rest, and the two even out when panting.
    fn breath_shape(&self, hold: f32) -> f32 {
        if hold > 0.5 {
            // Held, the chest stays where it was, with the small tug of the
            // diaphragm still trying.
            return self.depth;
        }
        let vital = self.tidal_l.max(0.05);
        let pant = smooth(18.0, 90.0, self.ventilation);
        let rise = 0.38 + 0.1 * pant;
        let p = self.phase;
        let wave = if p < rise {
            0.5 - 0.5 * (std::f32::consts::PI * p / rise).cos()
        } else {
            let q = (p - rise) / (1.0 - rise);
            (0.5 + 0.5 * (std::f32::consts::PI * q.powf(0.8 + 0.2 * pant)).cos()).max(0.0)
        };
        (wave * (vital / (0.62 * vital.max(0.05)))).clamp(0.0, 1.0)
            * (self.tidal_l / (0.58 * 5.0)).clamp(0.15, 1.0)
    }
}

fn ease(x: &mut f32, to: f32, dt: f32, up: f32, down: f32) {
    let seconds = if to > *x { up } else { down };
    *x += (to - *x) * (1.0 - (-dt / seconds.max(1.0e-3)).exp());
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
