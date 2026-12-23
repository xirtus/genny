// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The closet: ready garments as plain numbers, and outfits put together from
//! them. Every one is a [`Design`], a [`Fabric`], a Matsynth cloth by name,
//! dyes, and a list of what is sewn on. Change any number and it is another garment.

use crate::wardrobe::Dressed;
use bevy_math::{Vec2, Vec3};
use foreplay_drape::shoe::{Close as Lacing, Panel, Shod, Shoe, Sole, Toe};
use foreplay_drape::trim::{Lay, Piece, Stuff, normals, strap};
use foreplay_drape::{Arms, Design, Elastic, Fabric, Line, Lower, Top};

/// What is sewn on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trim {
    /// Ribbed band round the neck, this high.
    Neckband(f32),
    /// Stand, fall, point: metres.
    Collar(f32, f32, f32),
    /// Turned back fronts of a jacket: how wide, and with a notch or without.
    Lapels(f32),
    Hood(f32),
    /// Doubled strip down the front with buttons this far apart.
    Buttons(f32),
    Zip,
    /// Size, and how high its top is over the waist.
    ChestPocket(f32, f32),
    /// Pocket for both hands of a sweatshirt.
    Muff,
    /// Patch pockets low on the front of a jacket.
    SidePockets,
    /// Five pockets, fly, yoke and gold stitching.
    Jeans,
    /// Slanted pockets, a sharp crease and a clean waistband.
    Dress,
    /// Leather, linear colour.
    Belt([f32; 3]),
    /// Ground colour of the silk.
    Tie([f32; 3]),
    /// Armour plates in pockets, front and back, with pouches under the front one.
    Plates,
    /// Big pockets on the outside of the thighs.
    Cargo,
    /// Dungaree straps with metal clips, this wide.
    Braces(f32),
    /// Thin straps from the edge in front over the shoulders.
    Spaghetti(f32),
}

/// Drawings over the threads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Print {
    Plain,
    /// Hibiscus and palm leaves: ground, flower, leaf.
    Aloha([[f32; 3]; 3]),
    /// Stripes along the cloth: width, colour, how many times their own width apart.
    Stripes(f32, [f32; 3], f32),
    /// Two-way checks.
    Check(f32, [f32; 3]),
}

#[derive(Clone, Copy, Debug)]
pub struct Garment {
    pub name: &'static str,
    pub design: Design,
    pub fabric: Fabric,
    /// A cloth of `matsynth::cloth::CLOTHS`.
    pub cloth: &'static str,
    /// Warp (or yarn, or pile) and weft, linear.
    pub dye: [[f32; 3]; 2],
    pub print: Print,
    pub trims: &'static [Trim],
    /// 0 for the sofa, 1 for a night out.
    pub dressy: f32,
}

const fn round(wide: f32, front: f32) -> Top {
    Top::Neck { line: Line::Round, wide, front, back: 0.018 }
}
const fn sleeve(long: f32, wide: f32) -> Arms {
    Arms::Sleeve { long, wide }
}
const fn hem(to: f32, flare: f32) -> Lower {
    Lower::Hem { to, flare }
}
const fn legs(to: f32, close: f32, ease: f32, flare: f32) -> Lower {
    Lower::Legs { to, close, ease, flare }
}
const NONE: Elastic = Elastic { waist: 0.0, hem: 0.0, cuff: 0.0, neck: 0.0, deep: 0.0 };
const RIBBED: Elastic = Elastic { waist: 0.0, hem: 0.80, cuff: 0.72, neck: 0.0, deep: 0.055 };
/// Buttoned cuffs.
const CUFFED: Elastic = Elastic { waist: 0.0, hem: 0.0, cuff: 0.74, neck: 0.0, deep: 0.055 };
const E: f32 = 0.012;

const fn top(neck: Top, arms: Arms, fit: f32, ease: f32, lower: Lower) -> Design {
    Design { top: neck, arms, fit, ease, lower, elastic: NONE, open: 0.0, edge: E }
}
const fn bottom(rise: f32, fit: f32, ease: f32, lower: Lower) -> Design {
    Design { top: Top::Waist { rise }, arms: Arms::Strap(0.0), fit, ease, lower, elastic: NONE, open: 0.0, edge: E }
}
const fn same(c: [f32; 3]) -> [[f32; 3]; 2] {
    [c, c]
}
const WHITE: [f32; 3] = [0.70, 0.69, 0.66];
const BLACK: [f32; 3] = [0.012, 0.012, 0.014];
const NAVY: [f32; 3] = [0.010, 0.014, 0.027];
const CHARCOAL: [f32; 3] = [0.040, 0.042, 0.047];
const INDIGO: [[f32; 3]; 2] = [[0.030, 0.055, 0.125], [0.58, 0.57, 0.53]];

const fn made(name: &'static str, design: Design, fabric: Fabric, cloth: &'static str, dye: [[f32; 3]; 2], trims: &'static [Trim], dressy: f32) -> Garment {
    Garment { name, design, fabric, cloth, dye, print: Print::Plain, trims, dressy }
}
const VEE: Top = Top::Neck { line: Line::Vee, wide: 0.085, front: 0.165, back: 0.016 };
const SHIRT_NECK: Top = Top::Neck { line: Line::Round, wide: 0.076, front: 0.075, back: 0.012 };

pub const CLOSET: [Garment; 58] = [
    // tops
    made("t-shirt", top(round(0.090, 0.092), sleeve(0.35, 0.06), 0.25, 0.12, hem(0.52, 0.0)), Fabric::JERSEY, "jersey", same(WHITE), &[Trim::Neckband(0.018)], 0.1),
    made("black t-shirt", top(round(0.090, 0.092), sleeve(0.35, 0.05), 0.4, 0.10, hem(0.52, 0.0)), Fabric::JERSEY, "jersey", same([0.022, 0.022, 0.024]), &[Trim::Neckband(0.018)], 0.2),
    made("boxy t-shirt", top(round(0.092, 0.080), sleeve(0.45, 0.13), 0.0, 0.26, hem(0.57, 0.0)), Fabric::JERSEY, "jersey", same([0.16, 0.115, 0.075]), &[Trim::Neckband(0.024)], 0.3),
    made("baby tee", top(round(0.095, 0.085), sleeve(0.24, 0.02), 0.7, 0.05, hem(-0.12, 0.0)), Fabric::JERSEY, "jersey", same([0.60, 0.22, 0.27]), &[Trim::Neckband(0.012)], 0.4),
    made("tank top", top(round(0.100, 0.150), Arms::Strap(0.035), 0.8, -0.03, hem(0.05, 0.0)), Fabric::JERSEY, "rib knit", same(WHITE), &[], 0.2),
    made("tube top", top(Top::Tube { high: 0.055 }, Arms::Strap(0.0), 1.0, -0.08, hem(-0.22, 0.0)), Fabric::STRETCH, "velour", [[0.24, 0.012, 0.055], [0.12, 0.006, 0.028]], &[], 0.6),
    made("camisole", top(Top::Neck { line: Line::Heart, wide: 0.105, front: 0.165, back: 0.13 }, Arms::Strap(0.012), 0.7, 0.05, hem(0.02, 0.05)), Fabric::SATIN, "silk satin", same([0.58, 0.44, 0.34]), &[], 0.7),
    made("blouse", Design { elastic: CUFFED, ..top(VEE, sleeve(1.0, 0.16), 0.35, 0.18, hem(0.47, 0.05)) }, Fabric { ..Fabric::SATIN }, "silk", [[0.50, 0.42, 0.33], [0.56, 0.48, 0.38]], &[Trim::Collar(0.022, 0.040, 0.012), Trim::Buttons(0.075)], 0.6),
    made("dress shirt", Design { elastic: CUFFED, ..top(SHIRT_NECK, sleeve(1.0, 0.06), 0.45, 0.14, hem(0.62, 0.0)) }, Fabric::POPLIN, "poplin", [[0.68, 0.70, 0.74], [0.68, 0.70, 0.74]], &[Trim::Collar(0.030, 0.044, 0.030), Trim::Buttons(0.085), Trim::ChestPocket(0.11, 0.20)], 0.6),
    made("shirt and tie", Design { elastic: CUFFED, ..top(SHIRT_NECK, sleeve(1.0, 0.05), 0.5, 0.12, hem(0.62, 0.0)) }, Fabric::POPLIN, "poplin", same([0.70, 0.70, 0.70]), &[Trim::Tie([0.16, 0.010, 0.016]), Trim::Collar(0.030, 0.044, 0.026), Trim::Buttons(0.085)], 0.9),
    Garment { print: Print::Aloha([[0.022, 0.085, 0.120], [0.62, 0.075, 0.060], [0.10, 0.26, 0.10]]), ..made("hawaiian shirt", top(Top::Neck { line: Line::Vee, wide: 0.084, front: 0.135, back: 0.014 }, sleeve(0.50, 0.12), 0.0, 0.22, hem(0.57, 0.02)), Fabric::RAYON, "rayon", same([0.022, 0.085, 0.120]), &[Trim::Collar(0.012, 0.058, 0.026), Trim::Buttons(0.090), Trim::ChestPocket(0.12, 0.19)], 0.4) },
    Garment { print: Print::Stripes(0.011, NAVY, 2.4), ..made("sailor top", top(Top::Neck { line: Line::Round, wide: 0.125, front: 0.055, back: 0.030 }, sleeve(0.45, 0.04), 0.5, 0.05, hem(0.02, 0.0)), Fabric::JERSEY, "jersey", same(WHITE), &[], 0.4) },
    made("sweatshirt", Design { elastic: RIBBED, ..top(round(0.092, 0.085), sleeve(0.98, 0.13), 0.0, 0.24, hem(0.42, 0.0)) }, Fabric::FLEECE, "jersey", same([0.24, 0.245, 0.25]), &[Trim::Neckband(0.026)], 0.1),
    made("fisherman sweater", Design { elastic: RIBBED, ..top(round(0.090, 0.075), sleeve(0.98, 0.12), 0.1, 0.20, hem(0.47, 0.0)) }, Fabric::KNIT, "cable knit", same([0.60, 0.52, 0.38]), &[Trim::Neckband(0.030)], 0.4),
    made("nordic sweater", Design { elastic: RIBBED, ..top(round(0.090, 0.075), sleeve(0.98, 0.12), 0.1, 0.18, hem(0.47, 0.0)) }, Fabric::KNIT, "fair isle", [[0.050, 0.070, 0.105], [0.62, 0.55, 0.42]], &[Trim::Neckband(0.030)], 0.4),
    made("loose sweater", Design { elastic: Elastic { hem: 0.9, cuff: 0.8, deep: 0.04, ..NONE }, ..top(Top::Neck { line: Line::Round, wide: 0.150, front: 0.100, back: 0.05 }, sleeve(1.0, 0.20), 0.0, 0.32, hem(0.72, 0.0)) }, Fabric::KNIT, "loose knit", same([0.50, 0.25, 0.22]), &[], 0.5),
    // hoodies and jackets
    made("hoodie", Design { elastic: RIBBED, ..top(round(0.096, 0.095), sleeve(1.0, 0.14), 0.0, 0.26, hem(0.47, 0.0)) }, Fabric::FLEECE, "jersey", same([0.055, 0.095, 0.075]), &[Trim::Hood(0.20), Trim::Muff], 0.1),
    made("big hoodie", Design { elastic: RIBBED, ..top(round(0.100, 0.095), sleeve(1.02, 0.24), 0.0, 0.46, hem(0.77, 0.0)) }, Fabric::FLEECE, "jersey", same([0.30, 0.235, 0.165]), &[Trim::Hood(0.23), Trim::Muff], 0.3),
    made("zip hoodie", Design { elastic: RIBBED, ..top(round(0.096, 0.110), sleeve(1.0, 0.13), 0.05, 0.24, hem(0.47, 0.0)) }, Fabric::FLEECE, "jersey", same(CHARCOAL), &[Trim::Hood(0.20), Trim::Zip, Trim::Muff], 0.2),
    made("denim jacket", Design { elastic: Elastic { hem: 0.93, cuff: 0.9, deep: 0.04, ..NONE }, ..top(SHIRT_NECK, sleeve(1.0, 0.10), 0.2, 0.22, hem(0.25, 0.0)) }, Fabric::DENIM, "denim", INDIGO, &[Trim::Collar(0.026, 0.058, 0.022), Trim::Buttons(0.080), Trim::ChestPocket(0.12, 0.17)], 0.4),
    made("leather jacket", Design { open: 0.10, elastic: NONE, ..top(Top::Neck { line: Line::Vee, wide: 0.084, front: 0.17, back: 0.012 }, sleeve(1.0, 0.09), 0.4, 0.18, hem(0.45, 0.0)) }, Fabric::LEATHER, "hide", same([0.016, 0.014, 0.013]), &[Trim::Lapels(0.075), Trim::Collar(0.024, 0.048, 0.010)], 0.7),
    made("suit jacket", Design { open: 0.014, ..top(Top::Neck { line: Line::Vee, wide: 0.082, front: 0.33, back: 0.010 }, sleeve(0.93, 0.05), 0.75, 0.15, hem(0.72, 0.06)) }, Fabric::SUITING, "wool twill", [NAVY, [0.015, 0.020, 0.036]], &[Trim::Lapels(0.082), Trim::Collar(0.026, 0.040, 0.004), Trim::SidePockets], 0.9),
    made("body armour", top(round(0.088, 0.075), Arms::Strap(0.042), 0.6, 0.17, hem(0.30, 0.0)), Fabric::DENIM, "canvas", same([0.052, 0.056, 0.036]), &[Trim::Plates], 0.2),
    // trousers, shorts, skirts
    made("cargo pants", bottom(-0.035, 0.45, 0.06, legs(3.0, 0.25, 0.12, 0.02)), Fabric::TWILL, "canvas", same([0.085, 0.078, 0.050]), &[Trim::Dress, Trim::Cargo, Trim::Belt([0.020, 0.018, 0.016])], 0.1),
    made("jeans", bottom(-0.040, 0.8, 0.03, legs(3.0, 0.55, 0.06, 0.0)), Fabric::DENIM, "denim", INDIGO, &[Trim::Jeans], 0.2),
    made("ripped jeans", bottom(-0.045, 0.9, 0.01, legs(3.0, 0.85, 0.035, 0.0)), Fabric::DENIM, "ripped denim", [[0.085, 0.130, 0.215], [0.60, 0.60, 0.57]], &[Trim::Jeans], 0.4),
    made("cords", bottom(-0.035, 0.85, 0.03, legs(3.0, 0.75, 0.05, 0.0)), Fabric::CORDUROY, "corduroy", [[0.22, 0.095, 0.030], [0.10, 0.045, 0.016]], &[Trim::Jeans, Trim::Belt([0.060, 0.026, 0.012])], 0.3),
    made("dress pants", bottom(-0.025, 0.85, 0.03, legs(2.98, 0.75, 0.05, 0.0)), Fabric::SUITING, "wool twill", [NAVY, [0.015, 0.020, 0.036]], &[Trim::Dress, Trim::Belt([0.045, 0.018, 0.009])], 0.8),
    made("capris", bottom(0.02, 0.85, 0.03, legs(2.55, 0.75, 0.05, 0.0)), Fabric::TWILL, "canvas", same([0.52, 0.44, 0.31]), &[Trim::Dress], 0.4),
    made("sweatpants", Design { elastic: Elastic { waist: 0.86, hem: 0.62, deep: 0.05, ..NONE }, ..bottom(-0.030, 0.2, 0.10, legs(2.98, 0.35, 0.14, 0.02)) }, Fabric::FLEECE, "jersey", same([0.24, 0.245, 0.25]), &[], 0.0),
    made("shorts", bottom(-0.035, 0.5, 0.05, legs(1.42, 0.1, 0.11, 0.03)), Fabric::TWILL, "canvas", same([0.36, 0.28, 0.17]), &[Trim::Dress], 0.2),
    made("denim shorts", bottom(0.0, 0.85, 0.02, legs(1.13, 0.4, 0.045, 0.02)), Fabric::DENIM, "denim", INDIGO, &[Trim::Jeans], 0.4),
    made("board shorts", bottom(-0.02, 0.5, 0.05, legs(1.26, 0.1, 0.12, 0.04)), Fabric::POPLIN, "rayon", same([0.020, 0.16, 0.19]), &[], 0.2),
    made("mini skirt", bottom(0.02, 0.9, 0.02, hem(1.20, 0.10)), Fabric::DENIM, "denim", INDIGO, &[Trim::Jeans], 0.5),
    made("skater skirt", bottom(0.03, 0.9, 0.02, hem(1.26, 1.10)), Fabric::WOOL, "wool twill", [[0.17, 0.018, 0.022], [0.13, 0.014, 0.018]], &[], 0.5),
    made("long skirt", bottom(0.03, 0.8, 0.03, hem(2.85, 1.10)), Fabric::RAYON, "rayon", same([0.13, 0.055, 0.020]), &[], 0.5),
    // whole pieces
    made("slip dress", top(Top::Neck { line: Line::Vee, wide: 0.100, front: 0.185, back: 0.17 }, Arms::Strap(0.010), 0.75, 0.05, hem(1.28, 0.22)), Fabric::SATIN, "silk satin", same([0.012, 0.10, 0.075]), &[], 0.9),
    made("sun dress", top(Top::Neck { line: Line::Square, wide: 0.105, front: 0.140, back: 0.11 }, Arms::Strap(0.030), 0.85, 0.03, hem(1.28, 0.90)), Fabric::LINEN, "linen", same([0.62, 0.34, 0.055]), &[], 0.5),
    made("assuit dress", top(Top::Neck { line: Line::Round, wide: 0.105, front: 0.150, back: 0.16 }, Arms::Strap(0.020), 0.85, 0.02, hem(1.22, 0.10)), Fabric::ASSUIT, "assuit club", same(BLACK), &[], 1.0),
    made("sweater dress", Design { elastic: Elastic { cuff: 0.8, deep: 0.05, ..NONE }, ..top(round(0.088, 0.060), sleeve(1.0, 0.04), 0.75, 0.05, hem(1.24, 0.0)) }, Fabric::KNIT, "wool knit", same([0.18, 0.055, 0.050]), &[Trim::Neckband(0.050)], 0.6),
    Garment { print: Print::Aloha([[0.60, 0.50, 0.36], [0.55, 0.10, 0.085], [0.15, 0.24, 0.12]]), ..made("romper", Design { elastic: Elastic { waist: 0.80, ..NONE }, ..top(Top::Neck { line: Line::Vee, wide: 0.105, front: 0.165, back: 0.10 }, Arms::Strap(0.026), 0.6, 0.08, legs(1.18, 0.1, 0.12, 0.10)) }, Fabric::RAYON, "rayon", same([0.60, 0.50, 0.36]), &[], 0.5) },
    made("overalls", top(Top::Bib { wide: 0.125, high: 0.215, back: 0.13 }, Arms::Strap(0.0), 0.35, 0.10, legs(3.0, 0.2, 0.12, 0.03)), Fabric::DENIM, "denim", INDIGO, &[Trim::Braces(0.034), Trim::ChestPocket(0.15, 0.17), Trim::Jeans], 0.3),
    // less of everything: crops, minis and open shirts
    made("evening gown", top(Top::Neck { line: Line::Vee, wide: 0.100, front: 0.185, back: 0.17 }, Arms::Strap(0.010), 0.75, 0.05, hem(2.45, 0.42)), Fabric::SATIN, "silk satin", same([0.012, 0.10, 0.075]), &[], 0.9),
    made("velvet mini dress", top(Top::Neck { line: Line::Heart, wide: 0.105, front: 0.150, back: 0.15 }, Arms::Strap(0.014), 0.95, 0.01, hem(1.20, 0.04)), Fabric::VELVET, "velvet", [[0.10, 0.012, 0.16], [0.05, 0.006, 0.08]], &[], 1.0),
    made("crop sweater", Design { elastic: Elastic { cuff: 0.72, deep: 0.05, ..NONE }, ..top(round(0.105, 0.080), sleeve(0.98, 0.12), 0.1, 0.17, hem(-0.05, 0.0)) }, Fabric::KNIT, "cable knit", same([0.60, 0.52, 0.38]), &[Trim::Neckband(0.026)], 0.5),
    // its stitches are open: always over another top
    made("open knit top", top(Top::Neck { line: Line::Round, wide: 0.140, front: 0.090, back: 0.05 }, sleeve(0.90, 0.14), 0.0, 0.22, hem(0.10, 0.0)), Fabric::KNIT, "loose knit", same(NEON[4].1), &[], 0.6),
    made("velour crop hoodie", Design { elastic: Elastic { cuff: 0.72, deep: 0.05, ..NONE }, ..top(round(0.096, 0.110), sleeve(1.0, 0.09), 0.3, 0.13, hem(0.02, 0.0)) }, Fabric::FLEECE, "velour", [NEON[0].1, [0.004, 0.22, 0.24]], &[Trim::Hood(0.19), Trim::Zip], 0.4),
    made("velour shorts", Design { elastic: Elastic { waist: 0.86, deep: 0.04, ..NONE }, ..bottom(-0.020, 0.5, 0.05, legs(1.16, 0.1, 0.07, 0.03)) }, Fabric::FLEECE, "velour", [NEON[0].1, [0.004, 0.22, 0.24]], &[], 0.3),
    made("corduroy mini", bottom(0.02, 0.9, 0.02, hem(1.20, 0.14)), Fabric::CORDUROY, "corduroy", [[0.42, 0.13, 0.020], [0.20, 0.060, 0.010]], &[Trim::Jeans], 0.5),
    made("pencil skirt", bottom(0.03, 0.95, 0.015, hem(1.62, 0.0)), Fabric::SUITING, "wool twill", [CHARCOAL, [0.055, 0.057, 0.062]], &[], 0.7),
    made("leather mini", bottom(0.02, 0.9, 0.02, hem(1.18, 0.06)), Fabric::LEATHER, "hide", same([0.016, 0.014, 0.013]), &[], 0.8),
    made("shredded silk mini", bottom(0.01, 0.9, 0.02, hem(1.24, 0.45)), Fabric::RAYON, "recycled silk", same([0.45, 0.06, 0.12]), &[], 0.7),
    made("neon mini", bottom(0.02, 1.0, -0.04, hem(1.16, 0.0)), Fabric::STRETCH, "lycra", same(NEON[2].1), &[], 0.8),
    made("muscle tank", top(round(0.098, 0.135), Arms::Strap(0.042), 0.75, -0.02, hem(0.42, 0.0)), Fabric::JERSEY, "rib knit", same(WHITE), &[], 0.3),
    made("open silk shirt", Design { open: 0.05, ..top(VEE, sleeve(0.45, 0.10), 0.1, 0.18, hem(0.45, 0.0)) }, Fabric::SATIN, "silk", [NEON[1].1, NEON[1].1], &[Trim::Collar(0.016, 0.050, 0.020)], 0.7),
    made("open linen shirt", Design { open: 0.05, ..top(VEE, sleeve(0.45, 0.10), 0.1, 0.18, hem(0.45, 0.0)) }, Fabric::LINEN, "linen", same([0.66, 0.60, 0.48]), &[Trim::Collar(0.016, 0.050, 0.020)], 0.4),
    made("hemp shorts", bottom(-0.030, 0.6, 0.05, legs(1.26, 0.1, 0.09, 0.03)), Fabric::LINEN, "hemp", same([0.34, 0.26, 0.15]), &[Trim::Dress], 0.3),
    made("corduroy shorts", bottom(-0.030, 0.6, 0.04, legs(1.24, 0.1, 0.08, 0.03)), Fabric::CORDUROY, "corduroy", [[0.025, 0.115, 0.075], [0.012, 0.055, 0.036]], &[Trim::Jeans], 0.4),
];

/// A number from 0 to 1 out of three whole ones.
fn chance(i: i32, j: i32, k: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9E37_79B1) ^ (j as u32).wrapping_mul(0x85EB_CA77) ^ k.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

fn over(c: Vec3, top: Vec3, how: f32) -> Vec3 {
    c.lerp(top, how.clamp(0.0, 1.0))
}

/// Inside is above 0: how much of a pixel `px` wide is covered.
fn ink(inside: f32, px: f32) -> f32 {
    (inside / px.max(0.0004) + 0.5).clamp(0.0, 1.0)
}

/// One leaf of a palm: a rib with narrow fingers. `p` from its foot, along +y, `long` metres.
fn palm(p: Vec2, long: f32) -> (f32, f32) {
    let t = p.y / long;
    if !(-0.05..=1.1).contains(&t) {
        return (-1.0, 0.0);
    }
    let bend = p.x - 0.18 * long * t * t;
    let rib = 0.0011 - bend.abs();
    // fingers leave the rib at half a right angle
    let along = p.y - bend.abs() * 0.85;
    let n = 13.0;
    let f = (along / long * n).rem_euclid(1.0) - 0.5;
    let s = along / long;
    let reach = 0.42 * long * (s * (1.02 - s) * 4.0).max(0.0).powf(0.6);
    let u = bend.abs() / reach.max(1e-4);
    let finger = if (0.0..1.02).contains(&s) { (0.40 * (1.0 - u.powi(3)) - f.abs()) * long / n * 0.76 } else { -1.0 };
    (rib.max(finger), u)
}

/// Hibiscus seen from the front: how far inside, how far out from the middle (0 to 1), vein.
fn hibiscus(p: Vec2, r: f32) -> (f32, f32, f32) {
    let (d, a) = (p.length() / r, p.y.atan2(p.x));
    let part = (a / std::f32::consts::TAU * 5.0 + 0.12 * d).rem_euclid(1.0) - 0.5;
    let ruffle = 0.030 * (part * 34.0).sin() + 0.018 * (part * 71.0 + 1.0).sin();
    let edge = 0.60 + 0.40 * (1.0 - (part.abs() * 2.0).powf(3.2)) + ruffle;
    let vein = (1.0 - ((part * 9.0).rem_euclid(1.0) - 0.5).abs() * 5.0).max(0.0) * (d * (1.15 - d) * 3.0).max(0.0);
    // the edge of the petal that lies over the next
    let fold = (-((part.abs() - 0.5) * 16.0 * d).powi(2)).exp();
    ((edge - d) * r, d, vein.max(fold))
}

impl Print {
    /// The dye at `p` on the bolt, where the cloth is dyed `ground`; `px` is the width of a pixel.
    #[must_use]
    pub fn dye(&self, p: Vec2, ground: Vec3, px: f32) -> Vec3 {
        match *self {
            Self::Plain => ground,
            Self::Stripes(wide, c, gap) => {
                let step = wide * gap;
                let y = p.y.rem_euclid(step);
                over(ground, Vec3::from(c), ink((wide * 0.5 - (y - step * 0.5).abs()).min(1.0), px))
            }
            Self::Check(wide, c) => {
                let on = |x: f32| ink(wide * 0.25 - (x.rem_euclid(wide) - wide * 0.5).abs(), px);
                over(ground, Vec3::from(c), 0.5 * (on(p.x) + on(p.y)))
            }
            Self::Aloha([_, flower, leaf]) => {
                let (flower, leaf) = (Vec3::from(flower), Vec3::from(leaf));
                let mut c = ground;
                const STEP: f32 = 0.135;
                let near = |k: u32, f: &mut dyn FnMut(Vec2, i32, i32)| {
                    let q = p / STEP;
                    for i in -2..=2i32 {
                        for j in -2..=2i32 {
                            let (a, b) = (q.x.floor() as i32 + i, q.y.floor() as i32 + j);
                            let o = Vec2::new(a as f32 + 0.5 * (b & 1) as f32 + 0.30 * chance(a, b, k), b as f32 + 0.30 * chance(a, b, k + 1));
                            f(p - o * STEP, a, b);
                        }
                    }
                };
                // three big leaves behind every flower, then small ones, darker below
                for layer in 0..3u32 {
                    near(1, &mut |d, a, b| {
                        let turn = std::f32::consts::TAU * (chance(a, b, 9) + layer as f32 / 3.0 + 0.10 * chance(a, b, 20 + layer));
                        let long = 0.115 + 0.035 * chance(a, b, 30 + layer);
                        let (inside, u) = palm(Vec2::from_angle(turn).rotate(d), long);
                        let tone = [0.42, 0.75, 1.15][layer as usize] * (0.75 + 0.45 * u);
                        c = over(c, leaf * tone, ink(inside, px));
                    });
                }
                near(1, &mut |d, a, b| {
                    let r = 0.046 + 0.016 * chance(a, b, 5);
                    let turn = Vec2::from_angle(6.3 * chance(a, b, 6));
                    let q = turn.rotate(d) * Vec2::new(1.0, 1.0 + 0.25 * chance(a, b, 7));
                    let (inside, out, vein) = hibiscus(q, r);
                    if inside < -px {
                        return;
                    }
                    let pale = chance(a, b, 8) > 0.55;
                    let petal = if pale { flower.lerp(Vec3::new(0.80, 0.66, 0.42), 0.82) } else { flower };
                    let throat = flower * Vec3::new(0.50, 0.25, 0.4);
                    let mut f = petal.lerp(petal * 1.25 + 0.03, out).lerp(throat, (1.0 - out * 2.6).clamp(0.0, 1.0));
                    f *= 1.0 - 0.28 * vein;
                    c = over(c, f, ink(inside, px));
                    // the long stamen with its yellow dust
                    let s = Vec2::new(q.x - 0.10 * q.y * q.y / r, q.y);
                    if s.y > 0.0 && s.y < r * 0.95 {
                        c = over(c, Vec3::new(0.78, 0.45, 0.22), ink(0.0014 - s.x.abs(), px));
                        let dots = ((s.y * 1400.0).sin() * (s.x * 1500.0 + s.y * 300.0).cos()).max(0.0);
                        if s.y > r * 0.5 {
                            c = over(c, Vec3::new(0.85, 0.58, 0.06), ink(0.0036 - s.x.abs(), px) * (0.4 + 0.6 * dots));
                        }
                    }
                });
                c
            }
        }
    }
}

/// A garment by name.
#[must_use]
pub fn garment(name: &str) -> Option<&'static Garment> {
    CLOSET.iter().find(|g| g.name == name)
}

/// Something that sits on the skin: a cut of [`crate::fitted`] in a cloth and a colour.
/// Wears with no solver at all.
#[derive(Clone, Copy, Debug)]
pub struct Close {
    pub name: &'static str,
    /// Cut, by its name in [`crate::fitted::FITS`].
    pub fit: &'static str,
    /// `lycra`, or a cloth of `matsynth::cloth::CLOTHS`.
    pub cloth: &'static str,
    pub dye: [f32; 3],
    pub print: Print,
    /// Band along the edges.
    pub band: Option<[f32; 3]>,
}

const fn close(name: &'static str, fit: &'static str, cloth: &'static str, dye: [f32; 3]) -> Close {
    Close { name, fit, cloth, dye, print: Print::Plain, band: None }
}

pub const CLOSE: [Close; 26] = [
    // the beach
    close("red one-piece", "one-piece", "lycra", [0.42, 0.018, 0.022]),
    Close { band: Some([0.66, 0.62, 0.55]), ..close("navy racing suit", "racing suit", "lycra", [0.010, 0.018, 0.050]) },
    close("emerald plunge suit", "plunge one-piece", "lycra", [0.008, 0.120, 0.075]),
    close("black strapless suit", "strapless one-piece", "lycra", BLACK),
    Close { print: Print::Aloha([[0.020, 0.055, 0.110], [0.62, 0.10, 0.12], [0.06, 0.24, 0.16]]), ..close("tropical one-piece", "one-piece", "lycra", [0.020, 0.055, 0.110]) },
    close("coral bikini", "bikini", "lycra", NEON[6].1),
    close("turquoise tie bikini", "tie bikini", "lycra", NEON[0].1),
    close("hot pink bikini", "bikini", "lycra", NEON[2].1),
    Close { print: Print::Stripes(0.010, [0.68, 0.66, 0.60], 2.2), ..close("striped bikini", "bandeau bikini", "lycra", [0.015, 0.045, 0.120]) },
    Close { band: Some([0.70, 0.68, 0.62]), ..close("surf bikini", "sporty bikini", "lycra", [0.010, 0.170, 0.200]) },
    Close { print: Print::Check(0.012, [0.60, 0.020, 0.030]), ..close("gingham bikini", "high-waist bikini", "lycra", [0.70, 0.67, 0.62]) },
    Close { print: Print::Aloha([[0.012, 0.075, 0.120], [0.70, 0.30, 0.05], [0.03, 0.22, 0.20]]), ..close("tropical trunks", "swim trunks", "poplin", [0.012, 0.075, 0.120]) },
    close("orange trunks", "swim trunks", "poplin", [0.62, 0.150, 0.020]),
    Close { band: Some([0.55, 0.05, 0.03]), ..close("black jammers", "jammers", "lycra", BLACK) },
    Close { band: Some([0.62, 0.60, 0.10]), ..close("rash guard", "rash guard", "lycra", [0.016, 0.040, 0.070]) },
    // underneath
    Close { band: Some([0.62, 0.61, 0.58]), ..close("white briefs", "briefs", "jersey", WHITE) },
    Close { band: Some([0.03, 0.03, 0.035]), ..close("grey boxer briefs", "boxer briefs", "jersey", [0.20, 0.205, 0.215]) },
    close("cotton bra top", "bra top", "jersey", [0.42, 0.30, 0.24]),
    // sport
    Close { band: Some([0.03, 0.03, 0.035]), ..close("sports top", "sports top", "lycra", [0.105, 0.060, 0.150]) },
    close("black leggings", "leggings", "lycra", BLACK),
    close("plum leggings", "leggings", "lycra", [0.105, 0.060, 0.150]),
    close("hot pink leggings", "leggings", "lycra", NEON[2].1),
    close("turquoise top", "sports top", "lycra", NEON[0].1),
    close("violet rash guard", "rash guard", "lycra", NEON[1].1),
    // worn under shorts or a skirt
    close("fishnets", "leggings", "fishnet", BLACK),
    close("cycling shorts", "cycling shorts", "lycra", BLACK),
];

/// Something that sits on the skin, by name.
#[must_use]
pub fn close_fit(name: &str) -> Option<&'static Close> {
    CLOSE.iter().find(|g| g.name == name)
}

/// What a shoe is cut from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matter {
    Calf,
    Grain,
    Patent,
    Suede,
    Canvas,
    Mesh,
}

/// A shoe with its colours, linear.
#[derive(Clone, Copy, Debug)]
pub struct Footwear {
    pub name: &'static str,
    pub shoe: Shoe,
    /// The body, and the panels laid over it.
    pub matter: [Matter; 2],
    pub body: [f32; 3],
    pub overlay: [f32; 3],
    pub flash: [f32; 3],
    pub lining: [f32; 3],
    pub sole: [f32; 3],
    pub tread: [f32; 3],
    pub lace: [f32; 3],
}

const TAN: [f32; 3] = [0.30, 0.135, 0.050];
const GUM: [f32; 3] = [0.40, 0.21, 0.085];
const CREAM: [f32; 3] = [0.62, 0.57, 0.46];
const ROUND: Toe = Toe { room: 0.012, shape: 2.3, high: 0.036 };

pub const SHOES: [Footwear; 14] = [
    // sneakers
    Footwear { name: "court sneakers", shoe: Shoe { toe: ROUND, sole: Sole::Cup { heel: 0.018, fore: 0.012, wide: 0.0045 }, close: Lacing::Laces { rows: 6, gap: 0.016 }, collar: [0.082, 0.024], padding: 0.0045, throat: 0.66, panels: &[Panel::Eyestay, Panel::Counter], ply: 0.0013 }, matter: [Matter::Calf, Matter::Calf], body: [0.72, 0.71, 0.68], overlay: [0.70, 0.69, 0.66], flash: WHITE, lining: [0.60, 0.57, 0.50], sole: [0.70, 0.69, 0.65], tread: [0.60, 0.58, 0.52], lace: [0.74, 0.73, 0.70] },
    Footwear { name: "canvas high tops", shoe: Shoe { toe: Toe { room: 0.014, shape: 2.4, high: 0.033 }, sole: Sole::Taped { thick: 0.011 }, close: Lacing::Laces { rows: 8, gap: 0.014 }, collar: [0.150, 0.004], padding: 0.0008, throat: 0.69, panels: &[Panel::ToeCap, Panel::Eyestay], ply: 0.0012 }, matter: [Matter::Canvas, Matter::Canvas], body: [0.014, 0.014, 0.016], overlay: [0.014, 0.014, 0.016], flash: BLACK, lining: CREAM, sole: [0.72, 0.70, 0.64], tread: [0.35, 0.17, 0.07], lace: [0.74, 0.73, 0.70] },
    Footwear { name: "skate shoes", shoe: Shoe { toe: ROUND, sole: Sole::Taped { thick: 0.013 }, close: Lacing::Laces { rows: 6, gap: 0.016 }, collar: [0.080, 0.020], padding: 0.0070, throat: 0.65, panels: &[Panel::ToeCap, Panel::Eyestay, Panel::Flash], ply: 0.0014 }, matter: [Matter::Canvas, Matter::Suede], body: [0.018, 0.024, 0.045], overlay: [0.022, 0.030, 0.058], flash: [0.68, 0.66, 0.60], lining: BLACK, sole: [0.70, 0.68, 0.61], tread: GUM, lace: [0.72, 0.71, 0.68] },
    Footwear { name: "runners", shoe: Shoe { toe: Toe { room: 0.013, shape: 2.1, high: 0.037 }, sole: Sole::Foam { heel: 0.023, fore: 0.014, wide: 0.0055 }, close: Lacing::Laces { rows: 6, gap: 0.015 }, collar: [0.088, 0.026], padding: 0.0065, throat: 0.65, panels: &[Panel::Eyestay, Panel::Counter, Panel::Flash], ply: 0.0009 }, matter: [Matter::Mesh, Matter::Suede], body: [0.10, 0.15, 0.19], overlay: [0.045, 0.060, 0.080], flash: [0.75, 0.20, 0.035], lining: [0.04, 0.05, 0.06], sole: [0.72, 0.71, 0.68], tread: [0.70, 0.18, 0.03], lace: [0.65, 0.64, 0.60] },
    Footwear { name: "designer sneakers", shoe: Shoe { toe: Toe { room: 0.016, shape: 2.6, high: 0.045 }, sole: Sole::Foam { heel: 0.036, fore: 0.026, wide: 0.0105 }, close: Lacing::Laces { rows: 7, gap: 0.019 }, collar: [0.092, 0.020], padding: 0.0100, throat: 0.67, panels: &[Panel::ToeCap, Panel::Eyestay, Panel::Counter, Panel::Flash], ply: 0.0022 }, matter: [Matter::Mesh, Matter::Calf], body: [0.52, 0.48, 0.40], overlay: [0.64, 0.61, 0.54], flash: [0.17, 0.25, 0.20], lining: [0.42, 0.36, 0.28], sole: [0.66, 0.62, 0.52], tread: [0.22, 0.20, 0.17], lace: [0.66, 0.62, 0.52] },
    // formal
    Footwear { name: "oxfords", shoe: Shoe { toe: Toe { room: 0.022, shape: 1.75, high: 0.026 }, sole: Sole::Welted { thick: 0.0050, heel: 0.021, welt: 0.0048 }, close: Lacing::Laces { rows: 5, gap: 0.004 }, collar: [0.070, 0.022], padding: 0.0006, throat: 0.60, panels: &[Panel::ToeCap, Panel::Eyestay], ply: 0.0008 }, matter: [Matter::Calf, Matter::Calf], body: [0.012, 0.011, 0.011], overlay: [0.012, 0.011, 0.011], flash: BLACK, lining: [0.42, 0.27, 0.14], sole: [0.014, 0.012, 0.011], tread: TAN, lace: [0.012, 0.012, 0.012] },
    Footwear { name: "brown derbies", shoe: Shoe { toe: Toe { room: 0.018, shape: 1.95, high: 0.029 }, sole: Sole::Welted { thick: 0.0060, heel: 0.022, welt: 0.0058 }, close: Lacing::Laces { rows: 4, gap: 0.009 }, collar: [0.070, 0.022], padding: 0.0008, throat: 0.59, panels: &[Panel::Eyestay, Panel::Counter], ply: 0.0011 }, matter: [Matter::Calf, Matter::Calf], body: [0.145, 0.052, 0.020], overlay: [0.125, 0.044, 0.017], flash: TAN, lining: [0.42, 0.27, 0.14], sole: [0.055, 0.028, 0.014], tread: TAN, lace: [0.075, 0.030, 0.014] },
    Footwear { name: "loafers", shoe: Shoe { toe: Toe { room: 0.016, shape: 1.95, high: 0.028 }, sole: Sole::Welted { thick: 0.0050, heel: 0.018, welt: 0.0045 }, close: Lacing::Slip, collar: [0.066, 0.022], padding: 0.0006, throat: 0.60, panels: &[Panel::Flash], ply: 0.0012 }, matter: [Matter::Calf, Matter::Calf], body: [0.115, 0.018, 0.016], overlay: [0.10, 0.016, 0.014], flash: [0.10, 0.016, 0.014], lining: [0.42, 0.27, 0.14], sole: [0.030, 0.012, 0.010], tread: TAN, lace: BLACK },
    Footwear { name: "patent slippers", shoe: Shoe { toe: Toe { room: 0.016, shape: 1.8, high: 0.026 }, sole: Sole::Welted { thick: 0.0040, heel: 0.016, welt: 0.0030 }, close: Lacing::Slip, collar: [0.064, 0.022], padding: 0.0005, throat: 0.64, panels: &[], ply: 0.0 }, matter: [Matter::Patent, Matter::Patent], body: [0.010, 0.010, 0.011], overlay: BLACK, flash: BLACK, lining: [0.20, 0.012, 0.022], sole: [0.012, 0.011, 0.011], tread: TAN, lace: BLACK },
    Footwear { name: "ballet flats", shoe: Shoe { toe: Toe { room: 0.007, shape: 2.1, high: 0.026 }, sole: Sole::Welted { thick: 0.0032, heel: 0.006, welt: 0.0012 }, close: Lacing::Slip, collar: [0.052, 0.022], padding: 0.0010, throat: 0.80, panels: &[], ply: 0.0 }, matter: [Matter::Calf, Matter::Calf], body: [0.50, 0.24, 0.19], overlay: BLACK, flash: BLACK, lining: [0.52, 0.43, 0.33], sole: [0.12, 0.07, 0.04], tread: TAN, lace: BLACK },
    Footwear { name: "red flats", shoe: Shoe { toe: Toe { room: 0.014, shape: 1.45, high: 0.024 }, sole: Sole::Welted { thick: 0.0032, heel: 0.012, welt: 0.0012 }, close: Lacing::Slip, collar: [0.054, 0.022], padding: 0.0006, throat: 0.79, panels: &[], ply: 0.0 }, matter: [Matter::Patent, Matter::Patent], body: [0.34, 0.012, 0.016], overlay: BLACK, flash: BLACK, lining: [0.52, 0.43, 0.33], sole: [0.014, 0.012, 0.011], tread: TAN, lace: BLACK },
    // boots
    Footwear { name: "chelsea boots", shoe: Shoe { toe: Toe { room: 0.018, shape: 1.8, high: 0.028 }, sole: Sole::Welted { thick: 0.0060, heel: 0.024, welt: 0.0045 }, close: Lacing::Gore, collar: [0.165, 0.004], padding: 0.0008, throat: 0.30, panels: &[Panel::Gore], ply: -0.0008 }, matter: [Matter::Suede, Matter::Canvas], body: [0.20, 0.115, 0.055], overlay: [0.055, 0.032, 0.018], flash: TAN, lining: [0.36, 0.25, 0.15], sole: [0.040, 0.024, 0.014], tread: BLACK, lace: BLACK },
    Footwear { name: "work boots", shoe: Shoe { toe: Toe { room: 0.016, shape: 2.4, high: 0.043 }, sole: Sole::Welted { thick: 0.0110, heel: 0.024, welt: 0.0080 }, close: Lacing::Laces { rows: 8, gap: 0.014 }, collar: [0.165, 0.004], padding: 0.0050, throat: 0.63, panels: &[Panel::ToeCap, Panel::Eyestay, Panel::Counter], ply: 0.0018 }, matter: [Matter::Grain, Matter::Grain], body: [0.36, 0.185, 0.065], overlay: [0.34, 0.170, 0.060], flash: TAN, lining: [0.22, 0.12, 0.06], sole: [0.30, 0.17, 0.08], tread: [0.05, 0.04, 0.035], lace: [0.32, 0.19, 0.05] },
    Footwear { name: "combat boots", shoe: Shoe { toe: Toe { room: 0.016, shape: 2.4, high: 0.041 }, sole: Sole::Welted { thick: 0.0130, heel: 0.022, welt: 0.0075 }, close: Lacing::Laces { rows: 10, gap: 0.013 }, collar: [0.205, 0.004], padding: 0.0040, throat: 0.63, panels: &[Panel::ToeCap, Panel::Eyestay, Panel::Counter], ply: 0.0016 }, matter: [Matter::Grain, Matter::Grain], body: [0.016, 0.015, 0.015], overlay: [0.016, 0.015, 0.015], flash: BLACK, lining: [0.03, 0.03, 0.03], sole: [0.016, 0.015, 0.014], tread: [0.014, 0.014, 0.014], lace: BLACK },
];

/// Shoes by name.
#[must_use]
pub fn footwear(name: &str) -> Option<&'static Footwear> {
    SHOES.iter().find(|g| g.name == name)
}

/// Things that go together, inner first, and the shoes to them.
pub const OUTFITS: [(&str, &[&str], &str); 31] = [
    ("guard", &["cargo pants", "black t-shirt", "body armour"], "combat boots"),
    ("everyday", &["jeans", "t-shirt"], "court sneakers"),
    ("hawaii", &["shorts", "hawaiian shirt"], "canvas high tops"),
    ("office", &["dress shirt", "dress pants"], "brown derbies"),
    ("suit", &["shirt and tie", "dress pants", "suit jacket"], "oxfords"),
    ("sofa", &["sweatpants", "sweatshirt"], ""),
    ("street", &["ripped jeans", "big hoodie"], "designer sneakers"),
    ("gym", &["sweatpants", "zip hoodie"], "runners"),
    ("winter", &["cords", "fisherman sweater"], "work boots"),
    ("cabin", &["jeans", "nordic sweater"], "chelsea boots"),
    ("denim", &["cords", "black t-shirt", "denim jacket"], "combat boots"),
    ("skater", &["skater skirt", "baby tee"], "skate shoes"),
    ("summer", &["sun dress"], "ballet flats"),
    ("evening", &["evening gown"], "red flats"),
    ("club", &["assuit dress"], "patent slippers"),
    ("garden", &["t-shirt", "overalls"], "work boots"),
    ("holiday", &["romper"], "court sneakers"),
    ("sailor", &["denim shorts", "sailor top"], "canvas high tops"),
    ("night out", &["mini skirt", "tube top"], "red flats"),
    ("velvet", &["velvet mini dress"], "patent slippers"),
    ("silk", &["slip dress"], "red flats"),
    ("cosy", &["corduroy mini", "crop sweater"], "chelsea boots"),
    ("studio", &["pencil skirt", "camisole"], "patent slippers"),
    ("leather", &["leather mini", "camisole"], "combat boots"),
    ("neon", &["neon mini", "tube top"], "designer sneakers"),
    ("lounge", &["velour shorts", "velour crop hoodie"], "runners"),
    ("market", &["shredded silk mini", "tank top"], "ballet flats"),
    ("festival", &["denim shorts", "tube top", "open knit top"], "combat boots"),
    ("marina", &["hemp shorts", "open linen shirt"], "canvas high tops"),
    ("cocktail", &["corduroy shorts", "open silk shirt"], "loafers"),
    ("beach bar", &["board shorts", "muscle tank"], "skate shoes"),
];

/// A row of stitching on the front or the back of the pattern.
#[derive(Clone, Debug)]
pub struct Row {
    pub back: bool,
    pub path: Vec<Vec2>,
    /// Two rows side by side, this far apart; 0 for one.
    pub twin: f32,
    /// A cut or a fold runs just beside it, and not only thread.
    pub seam: bool,
}

impl Row {
    /// Metres from `p` to the row, and how far along it that is.
    #[must_use]
    pub fn far(&self, p: Vec2) -> (f32, f32) {
        let (mut best, mut run) = ((f32::MAX, 0.0), 0.0);
        for w in self.path.windows(2) {
            let d = w[1] - w[0];
            let long = d.length().max(1e-6);
            let t = ((p - w[0]).dot(d) / (long * long)).clamp(0.0, 1.0);
            let far = p.distance(w[0] + d * t);
            if far < best.0 {
                best = (far, run + t * long);
            }
            run += long;
        }
        best
    }
}

impl Garment {
    /// Seams and stitching drawn on number `which` of `d`: fly, yoke, pockets, waistband, crease.
    #[must_use]
    pub fn rows(&self, d: &Dressed, which: usize) -> Vec<Row> {
        let w = &d.worn[which];
        let m = d.measures();
        let mut out = Vec::new();
        if !matches!(self.design.top, Top::Waist { .. }) {
            return out;
        }
        // height of the top edge at `x`
        let edge = |x: f32, back: bool| w.sewn.flat.iter().zip(&w.sewn.back).filter(|(_, b)| **b == back).flat_map(|(q, _)| q).filter(|p| (p.x - x).abs() < 0.02).map(|p| p.y).fold(f32::MIN, f32::max);
        let half = |back: bool| { let low = edge(0.0, back) - 0.06; w.sewn.flat.iter().zip(&w.sewn.back).filter(|(_, b)| **b == back).flat_map(|(q, _)| q).filter(|p| p.y > low).map(|p| p.x).fold(0.0, f32::max) };
        let jeans = self.trims.contains(&Trim::Jeans);
        let dress = self.trims.contains(&Trim::Dress);
        if !(jeans || dress) {
            return out;
        }
        let band = 0.040;
        for back in [false, true] {
            let h = half(back);
            let path: Vec<Vec2> = (0..=16).map(|k| (k as f32 / 8.0 - 1.0) * h).map(|x| Vec2::new(x, edge(x, back) - band)).collect();
            out.push(Row { back, path, twin: 0.0, seam: true });
        }
        let (top, crotch) = (edge(0.0, false), m.joints[2].y - 0.065);
        let h = half(false);
        let bow = |a: Vec2, b: Vec2, c: Vec2| (0..=10).map(|k| k as f32 / 10.0).map(|t| a.lerp(b, t).lerp(b.lerp(c, t), t)).collect::<Vec<_>>();
        if matches!(self.design.lower, Lower::Legs { .. }) {
            // the fly, and the seam up the middle
            let mut j = vec![Vec2::new(0.036, top - band)];
            j.extend(bow(Vec2::new(0.036, top - 0.13), Vec2::new(0.034, top - 0.17), Vec2::new(0.002, top - 0.185)));
            out.push(Row { back: false, path: j, twin: if jeans { 0.006 } else { 0.0 }, seam: false });
            out.push(Row { back: false, path: vec![Vec2::new(0.0, top - 0.002), Vec2::new(0.0, crotch)], twin: 0.0, seam: true });
            out.push(Row { back: true, path: vec![Vec2::new(0.0, edge(0.0, true) - 0.002), Vec2::new(0.0, crotch)], twin: if jeans { 0.006 } else { 0.0 }, seam: true });
        }
        for s in [-1.0f32, 1.0] {
            let at = |x: f32, y: f32| Vec2::new(s * x, y);
            if jeans {
                out.push(Row { back: false, path: bow(at(h * 0.60, top - band), at(h * 0.62, top - 0.115), at(h * 1.12, top - 0.120)), twin: 0.006, seam: true });
                let y = edge(0.0, true);
                out.push(Row { back: true, path: vec![at(0.0, y - 0.105), at(half(true) * 1.15, y - 0.070)], twin: 0.006, seam: true });
            } else {
                out.push(Row { back: false, path: vec![at(h * 0.72, top - band), at(h * 1.04, top - 0.20)], twin: 0.0, seam: true });
                out.push(Row { back: true, path: vec![at(0.050, top - 0.085), at(0.165, top - 0.085)], twin: 0.0, seam: true });
            }
        }
        out
    }

    /// Everything sewn on, laid on the garment as worn: number `which` of `d`.
    #[must_use]
    pub fn finish(&self, d: &Dressed, which: usize) -> Vec<Piece> {
        let w = &d.worn[which];
        let at = &d.cloth.at[w.point..w.point + w.sewn.at.len()];
        let lay = Lay::new(at, &w.sewn);
        let m = d.measures();
        let top_of = w.sewn.flat.iter().zip(&w.sewn.back).filter(|(_, b)| !**b).flat_map(|(q, _)| q).filter(|p| p.x.abs() < 0.015);
        let (low, high) = top_of.fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
        let mut out = Vec::new();
        let rect = |c: Vec2, w: f32, h: f32| [c + Vec2::new(-w, -h), c + Vec2::new(w, -h), c + Vec2::new(w, h), c + Vec2::new(-w, h)];
        // a pocket with a pointed foot, its top at `y`
        let pocket = |x: f32, y: f32, w: f32| vec![Vec2::new(x - w * 0.5, y), Vec2::new(x - w * 0.47, y - w * 0.95), Vec2::new(x, y - w * 1.18), Vec2::new(x + w * 0.47, y - w * 0.95), Vec2::new(x + w * 0.5, y)];
        let thick = self.fabric.thick;
        for t in self.trims {
            match *t {
                Trim::Neckband(h) => out.extend(lay.neckband(h, thick.max(0.0014))),
                Trim::Collar(stand, fall, point) => out.extend(lay.collar(stand, fall, point)),
                Trim::Hood(size) => out.extend(lay.hood(size)),
                Trim::Zip => out.extend(lay.zip(high - 0.004, low + 0.004)),
                Trim::Buttons(gap) => {
                    out.extend(lay.patch(&rect(Vec2::new(0.0, (low + high) * 0.5), 0.016, (high - low) * 0.5 - 0.002), false, thick * 1.3, 0.0, 0.006, Stuff::Cloth));
                    let mut y = high - 0.014;
                    while y > low + 0.05 {
                        out.extend(lay.button(Vec2::new(0.0, y), false, 0.0057, thick * 1.3 + 0.0006, if self.cloth == "denim" { Stuff::Metal } else { Stuff::Button }));
                        y -= gap;
                    }
                }
                Trim::ChestPocket(size, up) => {
                    let middle = matches!(self.design.top, Top::Bib { .. });
                    let x = if middle { 0.0 } else { 0.092 };
                    out.extend(lay.patch(&pocket(x, m.waist + up, size), false, thick, 0.0, 0.007, Stuff::Cloth));
                    if self.cloth == "denim" && !middle {
                        out.extend(lay.patch(&pocket(-x, m.waist + up, size), false, thick, 0.0, 0.007, Stuff::Cloth));
                    }
                }
                Trim::Muff => {
                    let y = low + 0.060;
let whole = [Vec2::new(-0.175, y), Vec2::new(0.175, y), Vec2::new(0.175, y + 0.075), Vec2::new(0.105, y + 0.205), Vec2::new(-0.105, y + 0.205), Vec2::new(-0.175, y + 0.075)];
                    if self.trims.contains(&Trim::Zip) {
                        // two, one on each side of the zip
                        for side in [-1.0f32, 1.0] {
                            out.extend(lay.patch(&whole.map(|p| Vec2::new((p.x * side).max(0.014) * side, p.y)).into_iter().fold(vec![], |mut v: Vec<Vec2>, p| { if v.last().is_none_or(|l| l.distance(p) > 0.004) { v.push(p) } v }), false, thick, 0.006, 0.010, Stuff::Cloth));
                        }
                    } else {
                        out.extend(lay.patch(&whole, false, thick, 0.006, 0.010, Stuff::Cloth));
                    }
                }
                Trim::SidePockets => {
                    for x in [-0.125f32, 0.125] {
                        out.extend(lay.patch(&rect(Vec2::new(x, m.waist - 0.085), 0.072, 0.026), false, thick, 0.0, 0.007, Stuff::Cloth));
                    }
                    for y in [m.waist + 0.005, m.waist - 0.055] {
                        out.extend(lay.button(Vec2::new(self.design.open * 0.5 + 0.018, y), false, 0.0095, thick * 0.4, Stuff::Button));
                    }
                }
                Trim::Lapels(wide) => {
                    let gap = self.design.open * 0.5;
                    let Top::Neck { wide: neck, .. } = self.design.top else { continue };
                    let top = w.sewn.flat.iter().flatten().filter(|p| (p.x.abs() - neck).abs() < 0.02).map(|p| p.y).fold(f32::MIN, f32::max);
                    let Top::Neck { front, .. } = self.design.top else { continue };
                    let dip = top - front;
                    let edge = |t: f32| Vec2::new(gap.max(neck * t + 0.10 * neck * t * (1.0 - t) * 4.0) + 0.001, dip + front * t - 0.03 * front * t * (1.0 - t) * 4.0);
                    for side in [-1.0f32, 1.0] {
                        let mut p: Vec<Vec2> = (0..=10).map(|k| edge(0.80 * k as f32 / 10.0)).collect();
                        let up = p[10];
                        // the notch, the tip, and a belly down to the button
                        p.push(up + Vec2::new(wide * 0.48, -0.022));
                        p.push(up + Vec2::new(wide * 1.00, -0.014));
                        p.push(up + Vec2::new(wide * 0.92, -0.050));
                        for k in 1..9 {
                            let t = k as f32 / 9.0;
                            p.push((up + Vec2::new(wide * 0.92, -0.050)).lerp(edge(0.0), t) + Vec2::new(wide * 0.26 * (t * (1.0 - t) * 4.0), 0.0));
                        }
                        let p: Vec<Vec2> = p.into_iter().map(|q| Vec2::new(q.x * side, q.y)).collect();
                        out.extend(lay.patch(&p, false, thick * 1.5, 0.003, 0.006, Stuff::Cloth));
                    }
                }
                Trim::Jeans => {
                    let hip = m.joints[2].y;
                    if !matches!(self.design.top, Top::Bib { .. }) {
                        out.extend(lay.button(Vec2::new(0.0, high - 0.017), false, 0.0085, thick * 0.5, Stuff::Metal));
                    }
                    for x in [-0.085f32, 0.085] {
                        out.extend(lay.patch(&pocket(x, hip + 0.055, 0.135), true, thick, 0.0, 0.007, Stuff::Cloth));
                        for (x, back) in [(x * 1.05, false), (x * 1.3, true)] {
                            if matches!(self.design.top, Top::Waist { .. }) {
                                let y = w.sewn.flat.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
                                out.extend(lay.patch(&rect(Vec2::new(x, y - 0.024), 0.0055, 0.024), back, thick * 1.4, 0.002, 0.004, Stuff::Cloth));
                            }
                        }
                    }
                }
                Trim::Dress => out.extend(lay.button(Vec2::new(0.0, high - 0.016), false, 0.0075, thick * 0.4, Stuff::Button)),
                Trim::Belt(_) => {
                    for back in [false, true] {
                        let of = || w.sewn.flat.iter().zip(&w.sewn.back).filter(|(_, b)| **b == back).flat_map(|(q, _)| q);
                        let edge = |x: f32| of().filter(|p| (p.x - x).abs() < 0.02).map(|p| p.y).fold(f32::MIN, f32::max);
                        let low = edge(0.0) - 0.04;
                        let h = of().filter(|p| p.y > low).map(|p| p.x).fold(0.0, f32::max) - 0.001;
                        let line: Vec<Vec2> = (0..=16).map(|k| (k as f32 / 8.0 - 1.0) * h).map(|x| Vec2::new(x, edge(x) - 0.004)).collect();
                        let mut p: Vec<Vec2> = line.iter().map(|q| *q - Vec2::Y * 0.031).collect();
                        p.extend(line.iter().rev());
                        out.extend(lay.patch(&p, back, thick + 0.0030, 0.0, 0.006, Stuff::Leather));
                        if !back {
                            let y = edge(0.0) - 0.0195;
                            // a frame of four bars, and the tongue
                            for (c, x, z) in [(Vec2::new(-0.021, 0.0), 0.0022, 0.0195), (Vec2::new(0.021, 0.0), 0.0022, 0.0195), (Vec2::new(0.0, 0.0178), 0.0225, 0.0021), (Vec2::new(0.0, -0.0178), 0.0225, 0.0021), (Vec2::new(0.004, 0.0), 0.0190, 0.0014)] {
                                out.extend(lay.patch(&rect(c + Vec2::Y * y, x, z), false, thick + 0.0062, 0.0, 0.0022, Stuff::Metal));
                            }
                        }
                    }
                }
                Trim::Tie(_) => {
                    let end = m.waist - 0.035;
                    let y = high + 0.004;
                    let blade = [Vec2::new(-0.013, y - 0.030), Vec2::new(-0.041, end + 0.045), Vec2::new(0.0, end), Vec2::new(0.041, end + 0.045), Vec2::new(0.013, y - 0.030)];
                    out.extend(lay.patch(&blade, false, 0.0042, 0.0030, 0.006, Stuff::Silk));
                    out.extend(lay.patch(&[Vec2::new(-0.012, y - 0.040), Vec2::new(0.012, y - 0.040), Vec2::new(0.021, y), Vec2::new(-0.021, y)], false, 0.0090, 0.0060, 0.004, Stuff::Silk));
                }
                Trim::Plates => {
                    // shooter's cut: the upper corners taken off for the arms
                    let top = m.joints[0].y - 0.050;
                    let plate = |grow: f32, y: f32| [Vec2::new(-0.128 - grow, y - 0.305 - grow), Vec2::new(0.128 + grow, y - 0.305 - grow), Vec2::new(0.128 + grow, y - 0.095), Vec2::new(0.080 + grow, y + grow), Vec2::new(-0.080 - grow, y + grow), Vec2::new(-0.128 - grow, y - 0.095)];
                    for back in [false, true] {
                        out.extend(lay.patch(&plate(0.0, top), back, 0.017, 0.006, 0.008, Stuff::Webbing));
                    }
                    for x in [-0.084f32, 0.0, 0.084] {
                        // a pouch with its flap
                        let y = top - 0.300;
                        out.extend(lay.patch(&rect(Vec2::new(x, y + 0.066), 0.037, 0.066), false, 0.040, 0.008, 0.007, Stuff::Cloth));
                        out.extend(lay.patch(&rect(Vec2::new(x, y + 0.112), 0.039, 0.026), false, 0.0425, 0.009, 0.006, Stuff::Cloth));
                    }
                }
                Trim::Cargo => {
                    let y = (m.crotch + m.joints[3].y) * 0.5 + 0.03;
                    let far = w.sewn.flat.iter().flatten().filter(|p| (p.y - y).abs() < 0.03).map(|p| p.x).fold(0.0, f32::max);
                    for (x, back) in [(-far + 0.074, false), (far - 0.074, false), (-far + 0.074, true), (far - 0.074, true)] {
                        out.extend(lay.patch(&rect(Vec2::new(x, y), 0.066, 0.095), back, thick + 0.004, 0.009, 0.007, Stuff::Cloth));
                        out.extend(lay.patch(&rect(Vec2::new(x, y + 0.078), 0.069, 0.027), back, thick * 2.0 + 0.0065, 0.009, 0.006, Stuff::Cloth));
                    }
                }
                Trim::Braces(wide) => {
                    let Top::Bib { wide: bib, high: up, back } = self.design.top else { continue };
                    let skin = d.skin();
                    let faces = &d.body_tris();
                    let n = normals(skin, faces);
                    for side in [-1.0f32, 1.0] {
                        let a = lay.spot(Vec2::new(side * (bib - wide * 0.7), m.waist + up - 0.022), false);
                        let b = lay.spot(Vec2::new(-side * bib * 0.20, m.waist + back - 0.015), true);
                        let (Some((a, an)), Some((b, bn))) = (a, b) else { continue };
                        let over = Vec3::new(side * 0.092, m.joints[0].y + 0.055, m.joints[0].z);
                        out.push(strap(skin, &n, a + an * 0.003, &[over], b + bn * 0.003, wide, 0.0045));
                        out.extend(lay.button(Vec2::new(side * (bib - wide * 0.7), m.waist + up - 0.026), false, 0.0095, 0.0055, Stuff::Metal));
                    }
                }
                Trim::Spaghetti(_) => {}
            }
        }
        // whatever another garment covers is left away
        for o in &d.worn[which + 1..] {
            let cover = Lay::new(&d.cloth.at[o.point..o.point + o.sewn.at.len()], &o.sewn);
            for p in &mut out {
                let hidden: Vec<bool> = p.at.iter().map(|q| cover.near(*q).is_some_and(|(far, up)| far < 0.022 && up < 0.014)).collect();
                p.leave_out(&hidden);
            }
        }
        out.retain(|p| !p.tris.is_empty());
        out
    }
}

/// Leaves away what trousers and long skirts hang over: the shafts of boots, tongues, laces.
pub fn under_hems(d: &Dressed, shod: &mut Shod) {
    for o in &d.worn {
        let cover = Lay::new(&d.cloth.at[o.point..o.point + o.sewn.at.len()], &o.sewn);
        // the cloth has to go on below, or it is the hem that only comes near
        let close = |q: Vec3| cover.near(q).is_some_and(|(far, up)| far < 0.022 && up < 0.012);
        for p in std::iter::once(&mut shod.upper).chain(&mut shod.tongue).chain(&mut shod.laces).chain(&mut shod.eyelets) {
            let hidden: Vec<bool> = p.at.iter().map(|q| close(*q) && close(*q - Vec3::Y * 0.022)).collect();
            p.leave_out(&hidden);
        }
    }
}

/// Bright, clean colours that go with each other in any two, linear. The first three belong together.
pub const NEON: [(&str, [f32; 3]); 8] = [
    ("turquoise", [0.013, 0.610, 0.658]),
    ("violet", [0.181, 0.014, 0.831]),
    ("hot pink", [0.905, 0.004, 0.254]),
    ("tangerine", [1.000, 0.262, 0.004]),
    ("lime", [0.305, 0.831, 0.007]),
    ("electric blue", [0.007, 0.102, 0.956]),
    ("coral", [1.000, 0.080, 0.080]),
    ("lemon", [0.956, 0.791, 0.013]),
];

/// Dyes that go with most things, plain ones first, linear.
const DYES: [[f32; 3]; 16] = [
    BLACK, CHARCOAL, NAVY, WHITE, [0.24, 0.245, 0.25], [0.52, 0.44, 0.31], [0.16, 0.115, 0.075], [0.055, 0.095, 0.075],
    [0.17, 0.018, 0.022], [0.105, 0.060, 0.150], [0.020, 0.16, 0.19], [0.60, 0.22, 0.27], [0.62, 0.34, 0.055], [0.012, 0.10, 0.075], [0.46, 0.055, 0.035], [0.10, 0.16, 0.42],
];

impl Garment {
    /// Cut from cloth of another colour. Prints lose their ground colour only, a net of silver
    /// stays as it is.
    #[must_use]
    pub fn dyed(&self, c: [f32; 3]) -> Self {
        let mut g = *self;
        if !g.cloth.contains("assuit") {
            let ratio = (Vec3::from(g.dye[1]) / Vec3::from(g.dye[0]).max(Vec3::splat(1e-3))).min(Vec3::splat(1.6));
            // denim keeps its pale weft
            let second = if g.cloth.contains("denim") { Vec3::from(g.dye[1]) } else { (Vec3::from(c) * ratio).min(Vec3::splat(0.92)) };
            g.dye = [c, second.to_array()];
        }
        g
    }

    /// The same kind of garment as another shop would sell it: other dyes, and a cut a
    /// little longer or shorter, wider or closer. `much` from 0 (this one) to 1.
    #[must_use]
    pub fn vary(&self, seed: u32, much: f32) -> Self {
        let roll = |k: u32| chance(seed as i32, k as i32, 77);
        let wobble = |k: u32, by: f32| (roll(k) * 2.0 - 1.0) * by * much;
        let mut g = *self;
        // denim, prints and patterned knits keep their dyes
        if g.print == Print::Plain && !g.cloth.contains("denim") && g.cloth != "fair isle" && !g.cloth.contains("assuit") && roll(1) < much * 1.2 {
            let many = if g.dressy > 0.5 { 16.0 } else { 12.0 };
            let c = Vec3::from(DYES[(roll(2) * many) as usize % 16]);
            let ratio = Vec3::from(g.dye[1]) / Vec3::from(g.dye[0]).max(Vec3::splat(1e-3));
            g.dye = [c.to_array(), (c * ratio).min(Vec3::splat(0.8)).to_array()];
        }
        let d = &mut g.design;
        d.ease = (d.ease + wobble(3, 0.05)).max(d.ease.min(0.0));
        d.fit = (d.fit + wobble(4, 0.15)).clamp(0.0, 1.0);
        match &mut d.lower {
            Lower::Hem { to, flare } => {
                *to += wobble(5, 0.12);
                *flare *= 1.0 + wobble(6, 0.3);
            }
            Lower::Legs { to, ease, .. } => {
                if *to < 2.8 {
                    *to += wobble(5, 0.12);
                }
                *ease = (*ease + wobble(6, 0.03)).max(0.02);
            }
        }
        if let Arms::Sleeve { long, wide } = &mut d.arms {
            if *long < 0.9 {
                *long += wobble(7, 0.08);
            }
            *wide = (*wide + wobble(8, 0.03)).max(0.01);
        }
        g
    }
}

/// Something to wear, from `dressy` 0 (the sofa) to 1 (a night out): inner first, and the shoes.
/// The same seed gives the same clothes.
#[must_use]
pub fn dress_up(dressy: f32, seed: u32) -> (Vec<Garment>, Option<&'static Footwear>) {
    let how = |o: &(&str, &[&str], &str)| { let g: Vec<f32> = o.1.iter().filter_map(|n| garment(n)).map(|g| g.dressy).collect(); g.iter().sum::<f32>() / g.len().max(1) as f32 };
    let best = OUTFITS.iter().enumerate().min_by(|(i, a), (j, b)| {
        let far = |i: usize, o| (how(o) - dressy).abs() + 0.30 * chance(seed as i32, i as i32, 78);
        far(*i, *a).total_cmp(&far(*j, *b))
    });
    let Some((_, (_, names, shoes))) = best else { return (vec![], None) };
    let all: Vec<Garment> = names.iter().enumerate().filter_map(|(k, n)| Some(garment(n)?.vary(seed.wrapping_add(31 * k as u32), 0.8))).collect();
    // one in four likes it loud
    let loud = chance(seed as i32, 5, 79) < 0.25;
    (if loud { neon(&all, seed) } else { all }, footwear(shoes))
}

/// An outfit in [`NEON`] colours, no two next to each other the same. Seed 0 is turquoise over hot pink.
#[must_use]
pub fn neon(outfit: &[Garment], seed: u32) -> Vec<Garment> {
    let start = if seed == 0 { 2 } else { (chance(seed as i32, 1, 80) * 8.0) as usize };
    let step = if seed == 0 { 6 } else { 1 + (chance(seed as i32, 2, 80) * 7.0) as usize };
    outfit.iter().enumerate().map(|(k, g)| g.dyed(NEON[(start + k * step) % NEON.len()].1)).collect()
}

impl Footwear {
    /// The pair, made for the feet of the posed `skin`; `ankles` are the joints there.
    #[must_use]
    pub fn pair(&self, skin: &[Vec3], tris: &[[u32; 3]], ankles: [Vec3; 2]) -> Vec<Shod> {
        ankles.iter().filter_map(|a| self.shoe.make(skin, tris, *a)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_can_be_cut_for_anybody_and_varied() {
        for p in [crate::PersonRecipe::man(3, 1.90, 98.0), crate::PersonRecipe::woman(4, 1.58, 50.0)] {
            let m = crate::measure(&crate::Person::new(&p).unwrap()).unwrap();
            for g in &CLOSET {
                for seed in 0..3 {
                    let v = g.vary(seed, seed as f32 * 0.5);
                    let s = Design { edge: 0.03, ..v.design }.cut(&m);
                    assert!(s.tris.len() > 80 && s.at.iter().all(|p| p.is_finite()), "{} {seed}: {}", g.name, s.tris.len());
                    assert!(s.rest.is_empty() || s.rest.len() == s.flat.len());
                }
            }
        }
        for seed in 0..40 {
            let all = neon(&[CLOSET[0], CLOSET[1], CLOSET[2]], seed);
            assert!(all[0].dye[0] != all[1].dye[0] && all[1].dye[0] != all[2].dye[0], "{seed}");
        }
        assert!(dress_up(0.0, 1).0.iter().all(|g| g.dressy < 0.6));
        assert!(dress_up(1.0, 1).0.iter().any(|g| g.dressy > 0.6));
    }

    #[test]
    fn every_outfit_names_garments_that_exist() {
        assert!(CLOSE.iter().all(|c| crate::fitted::fit(c.fit).is_some()));
        for (name, all, shoes) in OUTFITS {
            assert!(shoes.is_empty() || footwear(shoes).is_some(), "{name}: {shoes}");
            for g in all {
                assert!(garment(g).is_some(), "{name}: {g}");
            }
        }
    }
}
