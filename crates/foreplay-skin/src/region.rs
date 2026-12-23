// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Where on the body a patch of skin is, and how skin there behaves.

/// Number of [`SkinRegion`]s.
pub const REGIONS: usize = 17;

/// A part of the body whose skin sweats, flushes and moves in its own way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SkinRegion {
    Scalp,
    Forehead,
    /// Cheeks, nose, ears, lips and chin.
    Face,
    Neck,
    Shoulders,
    Chest,
    Belly,
    UpperBack,
    LowerBack,
    UpperArms,
    Forearms,
    Hands,
    Hips,
    Thighs,
    Knees,
    Calves,
    Feet,
}

/// What sets one region apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionTraits {
    /// Share of the body's surface.
    pub area: f32,
    /// Sweat rate at a hard run, g/m^2/h: medians for men at 75% of VO2max
    /// (Smith & Havenith 2011, doi 10.1007/s00421-010-1744-8). Scalp and
    /// belly are not in that table; theirs are our estimates.
    pub sweat: f32,
    /// How much blood flow swings with heat and cold, 1 = trunk (estimate).
    pub flow: f32,
    /// How red it turns when flushed, 0..1 (estimate).
    pub blush: f32,
    /// How well goosebumps show, 0..1: hairless palms and faces show none.
    pub goose: f32,
    /// How full the veins can get, 0..1 (estimate).
    pub vein: f32,
    /// Wind and still-air heat loss against the body's mean (estimate: thin
    /// parts lose heat faster).
    pub airing: f32,
    /// How far skin glides over what is under it, metres (estimate).
    pub slack: f32,
    /// Distance between wrinkles when the skin bunches, metres (estimate).
    pub crease: f32,
}

impl SkinRegion {
    /// Every region, in index order.
    pub const ALL: [SkinRegion; REGIONS] = [
        Self::Scalp,
        Self::Forehead,
        Self::Face,
        Self::Neck,
        Self::Shoulders,
        Self::Chest,
        Self::Belly,
        Self::UpperBack,
        Self::LowerBack,
        Self::UpperArms,
        Self::Forearms,
        Self::Hands,
        Self::Hips,
        Self::Thighs,
        Self::Knees,
        Self::Calves,
        Self::Feet,
    ];

    /// This region's traits.
    #[must_use]
    pub const fn traits(self) -> RegionTraits {
        #[allow(clippy::too_many_arguments)]
        const fn t(
            area: f32,
            sweat: f32,
            flow: f32,
            blush: f32,
            goose: f32,
            vein: f32,
            airing: f32,
            slack_mm: f32,
            crease_mm: f32,
        ) -> RegionTraits {
            RegionTraits {
                area,
                sweat,
                flow,
                blush,
                goose,
                vein,
                airing,
                slack: slack_mm * 0.001,
                crease: crease_mm * 0.001,
            }
        }
        match self {
            //                    area  sweat  flow blush goose vein airing slack crease
            Self::Scalp => t(0.030, 900.0, 0.6, 0.3, 0.0, 0.2, 1.0, 4.0, 5.0),
            Self::Forehead => t(0.010, 1710.0, 0.6, 0.6, 0.0, 0.5, 1.2, 3.0, 5.0),
            Self::Face => t(0.030, 285.0, 0.7, 1.0, 0.0, 0.1, 1.3, 0.0, 2.5),
            Self::Neck => t(0.025, 622.0, 0.8, 0.8, 0.35, 0.8, 1.0, 14.0, 7.0),
            Self::Shoulders => t(0.050, 656.0, 0.9, 0.5, 0.8, 0.4, 1.0, 20.0, 7.0),
            Self::Chest => t(0.090, 480.0, 1.0, 0.7, 0.6, 0.35, 0.9, 20.0, 8.0),
            Self::Belly => t(0.080, 380.0, 0.9, 0.3, 0.6, 0.25, 0.9, 26.0, 34.0),
            Self::UpperBack => t(0.090, 960.0, 1.0, 0.5, 0.8, 0.15, 0.9, 25.0, 9.0),
            Self::LowerBack => t(0.060, 856.0, 1.0, 0.35, 0.7, 0.1, 0.9, 25.0, 26.0),
            Self::UpperArms => t(0.080, 243.0, 1.0, 0.4, 1.0, 0.8, 1.1, 14.0, 6.0),
            Self::Forearms => t(0.060, 385.0, 1.2, 0.4, 1.0, 1.0, 1.2, 14.0, 5.0),
            Self::Hands => t(0.050, 160.0, 2.2, 0.6, 0.0, 1.0, 1.6, 6.0, 2.5),
            Self::Hips => t(0.065, 353.0, 0.7, 0.2, 0.7, 0.05, 0.8, 18.0, 24.0),
            Self::Thighs => t(0.140, 320.0, 0.8, 0.35, 1.0, 0.5, 0.9, 14.0, 9.0),
            Self::Knees => t(0.030, 350.0, 0.9, 0.6, 0.8, 0.5, 1.1, 18.0, 6.0),
            Self::Calves => t(0.090, 365.0, 0.9, 0.35, 0.9, 0.9, 1.1, 10.0, 7.0),
            Self::Feet => t(0.060, 240.0, 2.0, 0.4, 0.0, 0.9, 1.5, 5.0, 3.5),
        }
    }
}

/// One number per region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerRegion(pub [f32; REGIONS]);

impl Default for PerRegion {
    fn default() -> Self {
        Self([0.0; REGIONS])
    }
}

impl PerRegion {
    /// The same number everywhere.
    #[must_use]
    pub const fn all(v: f32) -> Self {
        Self([v; REGIONS])
    }

    /// Computes a number for every region.
    #[must_use]
    pub fn of(mut f: impl FnMut(SkinRegion) -> f32) -> Self {
        Self(SkinRegion::ALL.map(&mut f))
    }

    /// Mean over the skin, weighted by area.
    #[must_use]
    pub fn mean(&self) -> f32 {
        let (mut sum, mut area) = (0.0, 0.0);
        for r in SkinRegion::ALL {
            sum += self[r] * r.traits().area;
            area += r.traits().area;
        }
        sum / area
    }
}

impl std::ops::Index<SkinRegion> for PerRegion {
    type Output = f32;
    fn index(&self, r: SkinRegion) -> &f32 {
        &self.0[r as usize]
    }
}

impl std::ops::IndexMut<SkinRegion> for PerRegion {
    fn index_mut(&mut self, r: SkinRegion) -> &mut f32 {
        &mut self.0[r as usize]
    }
}
