// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Who wears what, and when.
//!
//! [`Wearing`] is one person's clothes by slot: a new top takes the place of the old one, a dress
//! takes the place of top and skirt, a jacket goes over both. Pieces that belong to a person stay
//! on whatever they change into. [`Choices`] remembers what everybody chose for work, sport, the
//! beach or a night out, picks something to their own taste where they chose nothing, and goes
//! into a saved game as plain text.
//!
//! Nobody is ever left uncovered: [`Wearing::layers`] adds a plain layer under open knits, nets
//! and open shirts, and wherever a piece is missing.
//!
//! ```
//! use foreplay_people::choices::{Choices, Occasion, Slot};
//! let mut c = Choices::default();
//! let mut out = c.wears("naomi", false, Occasion::Night);
//! out.put_on("leather jacket").unwrap();
//! c.choose("naomi", Occasion::Night, out);
//! let again = Choices::from_text(&c.to_text());
//! assert_eq!(again.wears("naomi", false, Occasion::Night).at(Slot::Over), Some("leather jacket"));
//! ```

use crate::closet::{CLOSE, CLOSET, Close, Footwear, Garment, OUTFITS, SHOES, footwear, garment};
use foreplay_drape::{Lower, Top};
use std::collections::BTreeMap;

/// Where something is worn. One piece each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    /// On the skin, above the waist or all in one.
    UnderTop,
    /// On the skin, below the waist.
    UnderBottom,
    Bottom,
    Top,
    /// Dresses and rompers: in place of top and bottom.
    Whole,
    /// Jackets and armour.
    Over,
    Feet,
}

/// Something of the closet, by name.
#[derive(Clone, Copy, Debug)]
pub enum Piece {
    Sewn(&'static Garment),
    Close(&'static Close),
    Shoes(&'static Footwear),
}

/// Looks a piece up in [`CLOSET`], [`CLOSE`] and [`SHOES`].
#[must_use]
pub fn piece(name: &str) -> Option<Piece> {
    garment(name).map(Piece::Sewn).or_else(|| CLOSE.iter().find(|c| c.name == name).map(Piece::Close)).or_else(|| footwear(name).map(Piece::Shoes))
}

/// Cloth one can look through.
fn holes(cloth: &str) -> bool {
    matches!(cloth, "loose knit" | "fishnet")
}

impl Piece {
    #[must_use]
    pub fn slot(&self) -> Slot {
        match self {
            Self::Shoes(_) => Slot::Feet,
            Self::Close(c) => if crate::fitted::fit(c.fit).is_some_and(|f| f.bodice.is_some()) { Slot::UnderTop } else { Slot::UnderBottom },
            Self::Sewn(g) => match (g.design.top, g.design.lower) {
                (Top::Waist { .. } | Top::Bib { .. }, _) => Slot::Bottom,
                _ if g.name.ends_with("jacket") || g.name == "body armour" => Slot::Over,
                (_, Lower::Legs { .. }) => Slot::Whole,
                (_, Lower::Hem { to, .. }) => if to > 1.0 { Slot::Whole } else { Slot::Top },
            },
        }
    }

    /// Does it cover [the chest, the hips], from all sides and without holes?
    #[must_use]
    pub fn covers(&self) -> [bool; 2] {
        match self {
            Self::Shoes(_) => [false; 2],
            Self::Close(c) => crate::fitted::fit(c.fit).filter(|_| !holes(c.cloth)).map_or([false; 2], |f| [f.bodice.is_some(), f.bottom.is_some()]),
            Self::Sewn(g) if holes(g.cloth) => [false; 2],
            Self::Sewn(g) => match self.slot() {
                Slot::Bottom => [false, true],
                Slot::Whole => [true; 2],
                _ => [g.design.open < 0.02, false],
            },
        }
    }
}

/// Why something was not put on or taken off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum No {
    /// Nothing in the closet has this name.
    Unknown,
    /// It would take the place of something that belongs to this person.
    Theirs,
}

/// What one person has on, inner first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Wearing {
    names: Vec<&'static str>,
    /// Belongs to the person and stays on.
    theirs: Vec<&'static str>,
}

impl Piece {
    fn name(&self) -> &'static str {
        match self { Self::Sewn(g) => g.name, Self::Close(c) => c.name, Self::Shoes(s) => s.name }
    }
}

fn slot(name: &str) -> Option<Slot> {
    piece(name).map(|p| p.slot())
}

/// Two slots that cannot both be used.
fn clash(a: Slot, b: Slot) -> bool {
    let whole = |a, b| a == Slot::Whole && matches!(b, Slot::Top | Slot::Bottom);
    a == b || whole(a, b) || whole(b, a)
}

impl Wearing {
    /// Puts `names` on, inner first. Unknown ones are left out.
    #[must_use]
    pub fn of(names: &[&str]) -> Self {
        let mut w = Self::default();
        names.iter().for_each(|n| { let _ = w.put_on(n); });
        w
    }

    /// Puts it on in place of what is worn there.
    ///
    /// # Errors
    /// [`No::Unknown`], or [`No::Theirs`] if that place is taken by something of their own.
    pub fn put_on(&mut self, name: &str) -> Result<(), No> {
        let new = piece(name).ok_or(No::Unknown)?;
        let (s, name) = (new.slot(), new.name());
        let gone = |n: &&'static str| slot(n).is_some_and(|o| clash(o, s));
        if self.theirs.iter().any(|n| gone(n) && *n != name) {
            return Err(No::Theirs);
        }
        // the same place in the order, so that a tucked shirt stays tucked
        let at = self.names.iter().position(|n| slot(n) == Some(s));
        if let Some(i) = at {
            self.names[i] = name;
        }
        let mut seen = false;
        self.names.retain(|n| if *n == name { !std::mem::replace(&mut seen, true) } else { !gone(n) });
        if at.is_none() {
            let i = self.names.iter().position(|n| slot(n) > Some(s)).unwrap_or(self.names.len());
            self.names.insert(i, name);
        }
        Ok(())
    }

    /// Puts it on for good: a guard's armour, somebody's old jacket.
    ///
    /// # Errors
    /// As [`Self::put_on`].
    pub fn always(&mut self, name: &str) -> Result<(), No> {
        self.put_on(name)?;
        let name = piece(name).ok_or(No::Unknown)?.name();
        if !self.theirs.contains(&name) {
            self.theirs.push(name);
        }
        Ok(())
    }

    /// Takes off what is worn there.
    ///
    /// # Errors
    /// [`No::Theirs`] if it belongs to them.
    pub fn take_off(&mut self, s: Slot) -> Result<(), No> {
        if self.theirs.iter().any(|n| slot(n) == Some(s)) {
            return Err(No::Theirs);
        }
        self.names.retain(|n| slot(n) != Some(s));
        Ok(())
    }

    #[must_use]
    pub fn at(&self, s: Slot) -> Option<&'static str> {
        self.names.iter().copied().find(|n| slot(n) == Some(s))
    }

    /// Everything to draw, inner first, with a plain layer wherever something would show.
    /// A man may go without a top.
    #[must_use]
    pub fn layers(&self, man: bool) -> Vec<Piece> {
        let mut all: Vec<Piece> = self.names.iter().filter_map(|n| piece(n)).collect();
        let has = |all: &[Piece], k: usize| all.iter().any(|p| p.covers()[k]);
        // over tights, under everything that is sewn
        for (k, plain) in [(1, "cycling shorts"), (0, "sports top")] {
            if !has(&all, k) && !(man && k == 0) {
                let at = all.iter().position(|p| !matches!(p, Piece::Close(_))).unwrap_or(all.len());
                all.extend(piece(plain));
                all[at..].rotate_right(1);
            }
        }
        all
    }
}

/// What people dress for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Occasion {
    Home,
    Day,
    Work,
    Sport,
    Beach,
    Cold,
    Night,
}

impl Occasion {
    pub const ALL: [(Self, &'static str); 7] = [(Self::Home, "home"), (Self::Day, "day"), (Self::Work, "work"), (Self::Sport, "sport"), (Self::Beach, "beach"), (Self::Cold, "cold"), (Self::Night, "night")];

    /// Outfits of [`OUTFITS`] that suit it: [for her, for him].
    #[must_use]
    pub fn outfits(self) -> [&'static [&'static str]; 2] {
        match self {
            Self::Home => [&["sofa", "lounge"], &["sofa", "beach bar"]],
            Self::Day => [&["everyday", "skater", "summer", "holiday", "sailor", "market", "festival", "garden"], &["everyday", "hawaii", "marina", "street", "garden", "beach bar"]],
            Self::Work => [&["office", "suit", "studio"], &["office", "suit"]],
            Self::Sport => [&[], &[]],
            Self::Beach => [&[], &[]],
            Self::Cold => [&["winter", "cabin", "denim", "cosy"], &["winter", "cabin", "denim", "street"]],
            Self::Night => [&["velvet", "silk", "cosy", "leather", "neon", "club", "night out", "evening"], &["cocktail", "suit", "denim"]],
        }
    }

    /// Without an outfit of its own: pieces that sit on the skin, [for her, for him].
    fn close(self) -> [&'static [&'static [&'static str]]; 2] {
        match self {
            Self::Sport => [&[&["black leggings", "turquoise top", "runners"], &["plum leggings", "sports top", "runners"], &["cycling shorts", "violet rash guard", "runners"]], &[&["shorts", "muscle tank", "runners"], &["sweatpants", "t-shirt", "runners"]]],
            Self::Beach => [&[&["coral bikini"], &["turquoise tie bikini"], &["hot pink bikini"], &["striped bikini"], &["surf bikini"], &["red one-piece"], &["emerald plunge suit"], &["tropical one-piece"]], &[&["tropical trunks"], &["orange trunks"], &["black jammers"], &["tropical trunks", "open linen shirt"]]],
            _ => [&[], &[]],
        }
    }
}

/// What everybody chose to wear, for a saved game.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Choices {
    people: BTreeMap<(String, Occasion), Wearing>,
}

/// The same number for the same words, on every machine.
fn taste(id: &str, of: &str) -> usize {
    id.bytes().chain([0]).chain(of.bytes()).fold(0x811c_9dc5u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193)) as usize >> 4
}

fn tidy(id: &str) -> String {
    id.chars().map(|c| if c.is_control() { ' ' } else { c }).collect()
}

impl Choices {
    /// Remembers what `id` wears to it.
    pub fn choose(&mut self, id: &str, to: Occasion, w: Wearing) {
        self.people.insert((tidy(id), to), w);
    }

    /// Forgets it: they pick for themselves again.
    pub fn forget(&mut self, id: &str, to: Occasion) {
        self.people.remove(&(tidy(id), to));
    }

    /// What they chose, or else something to their own taste, the same every time.
    #[must_use]
    pub fn wears(&self, id: &str, man: bool, to: Occasion) -> Wearing {
        let id = tidy(id);
        if let Some(w) = self.people.get(&(id.clone(), to)) {
            return w.clone();
        }
        let word = Occasion::ALL.iter().find(|o| o.0 == to).map_or("", |o| o.1);
        let (sewn, close, n) = (to.outfits()[usize::from(man)], to.close()[usize::from(man)], taste(&id, word));
        if let Some(o) = (!sewn.is_empty()).then(|| sewn[n % sewn.len()]).and_then(|n| OUTFITS.iter().find(|o| o.0 == n)) {
            // the order of the outfit says what is tucked in
            let names: Vec<&'static str> = o.1.iter().copied().chain([o.2]).filter_map(|n| piece(n).map(|p| p.name())).collect();
            return Wearing { names, theirs: vec![] };
        }
        if close.is_empty() { Wearing::default() } else { Wearing::of(close[n % close.len()]) }
    }

    /// One line for each choice: who, when, what, and a star before what is theirs for good.
    #[must_use]
    pub fn to_text(&self) -> String {
        self.people.iter().map(|((id, to), w)| {
            let when = Occasion::ALL.iter().find(|o| o.0 == *to).map_or("", |o| o.1);
            let what: Vec<String> = w.names.iter().map(|n| format!("{}{n}", if w.theirs.contains(n) { "*" } else { "" })).collect();
            format!("{id}\t{when}\t{}\n", what.join(", "))
        }).collect()
    }

    /// Reads [`Self::to_text`]. Lines and pieces it does not know are left out, so that an old
    /// save opens after the closet has changed.
    #[must_use]
    pub fn from_text(s: &str) -> Self {
        let mut c = Self::default();
        for l in s.lines() {
            let mut part = l.split('\t');
            let (Some(id), Some(when), Some(what)) = (part.next(), part.next(), part.next()) else { continue };
            let Some(to) = Occasion::ALL.iter().find(|o| o.1 == when) else { continue };
            let mut w = Wearing::default();
            for n in what.split(", ") {
                let (n, theirs) = n.strip_prefix('*').map_or((n, false), |n| (n, true));
                let Some(p) = piece(n) else { continue };
                if w.names.iter().any(|o| slot(o).is_some_and(|o| clash(o, p.slot()))) {
                    continue;
                }
                w.names.push(p.name());
                if theirs {
                    w.theirs.push(p.name());
                }
            }
            c.people.insert((id.to_string(), to.0), w);
        }
        c
    }
}

/// How many pieces there are to choose from.
#[must_use]
pub fn how_many() -> usize {
    CLOSET.len() + CLOSE.len() + SHOES.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_piece_takes_the_place_of_the_old_one() {
        let mut w = Wearing::of(&["denim shorts", "tube top", "combat boots"]);
        w.put_on("crop sweater").unwrap();
        assert_eq!((w.at(Slot::Top), w.at(Slot::Bottom)), (Some("crop sweater"), Some("denim shorts")));
        w.put_on("denim jacket").unwrap();
        w.put_on("velvet mini dress").unwrap();
        assert_eq!((w.at(Slot::Top), w.at(Slot::Bottom), w.at(Slot::Whole), w.at(Slot::Over)), (None, None, Some("velvet mini dress"), Some("denim jacket")));
        w.put_on("jeans").unwrap();
        assert_eq!(w.at(Slot::Whole), None);
        assert_eq!(w.put_on("crown jewels"), Err(No::Unknown));
        // a shirt that was tucked in stays inside the trousers
        let mut o = Choices::default().wears("kofi", true, Occasion::Work);
        let first = o.names[0];
        assert_eq!(slot(first), Some(Slot::Top));
        o.put_on("t-shirt").unwrap();
        assert_eq!(o.names[0], "t-shirt");
    }

    #[test]
    fn what_is_theirs_stays_on() {
        let mut w = Wearing::of(&["jeans", "t-shirt"]);
        w.always("body armour").unwrap();
        assert_eq!((w.put_on("suit jacket"), w.take_off(Slot::Over)), (Err(No::Theirs), Err(No::Theirs)));
        assert!(w.put_on("black t-shirt").is_ok() && w.at(Slot::Over) == Some("body armour"));
    }

    #[test]
    fn nobody_is_left_uncovered() {
        let mut tried: Vec<(bool, Wearing)> = CLOSET.iter().map(|g| g.name).chain(CLOSE.iter().map(|c| c.name)).chain([""]).flat_map(|n| [false, true].map(|m| (m, Wearing::of(&[n])))).collect();
        for k in 0..60 {
            for man in [false, true] {
                tried.extend(Occasion::ALL.iter().map(|o| (man, Choices::default().wears(&format!("p{k}"), man, o.0))));
            }
        }
        for (man, w) in tried {
            let all = w.layers(man);
            assert!(all.iter().any(|p| p.covers()[1]) && (man || all.iter().any(|p| p.covers()[0])), "{man} {w:?}");
        }
    }

    #[test]
    fn choices_are_kept_and_everyone_has_a_taste() {
        let mut c = Choices::default();
        let mut w = Wearing::of(&["leather mini", "camisole", "combat boots"]);
        w.always("leather jacket").unwrap();
        c.choose("Naomi\tB", Occasion::Night, w.clone());
        let again = Choices::from_text(&c.to_text());
        assert_eq!(again, c);
        assert_eq!(again.wears("Naomi\tB", false, Occasion::Night), w);
        assert_eq!(Choices::from_text("x\tnight\tjeans, a hat we no longer sell\nrubbish\n").wears("x", true, Occasion::Night).names, ["jeans"]);
        let many: std::collections::BTreeSet<_> = (0..40).map(|k| format!("{:?}", c.wears(&format!("p{k}"), false, Occasion::Day))).collect();
        assert!(many.len() >= 6, "{}", many.len());
        c.forget("Naomi\tB", Occasion::Night);
        assert!(c.to_text().is_empty() && how_many() > 90);
        for o in Occasion::ALL {
            for n in o.0.outfits().concat() {
                assert!(OUTFITS.iter().any(|x| x.0 == n), "{n}");
            }
            for n in o.0.close().concat().concat() {
                assert!(piece(n).is_some(), "{n}");
            }
        }
    }
}
