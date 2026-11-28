// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Colorblind-safe categorical palettes: IBM, Okabe-Ito, and Paul Tol.
//!
//! Behavior: three functions select colors from stored palette tables.
//! [`color_palette_ibm`] reads the five IBM colors, [`color_palette_okabe_ito`] the eight
//! Okabe-Ito colors, and [`color_palette_tol`] one of the 18 Paul Tol palettes of
//! [`TolPalette`]. Each color is a row of three 8-bit red, green, and blue (RGB) channels.
//! A selection is `None`, which returns every color in palette order, or a slice of
//! [`ColorChoice`] requests. The output keeps the request order and repetitions, so IBM
//! `[4, 0, 4]` gives yellow, blue, yellow, and an empty slice gives no color.
//! `ColorChoice::Index` is zero-based. IBM and Okabe-Ito indices must satisfy `0 <= i < n`.
//! Tol indices are cyclic: index `i` selects row `i mod n` with a nonnegative remainder, so
//! `n` selects the first color and `-1` the last. `ColorChoice::Name` matches a stored color
//! name under the choice-name rule of `designopt_core::choice_names` (`"ORANGE"` selects
//! `orange`, and `"Sky_Blue"` selects `sky-blue`). Ten Tol palettes
//! (`sunset` to `smooth-rainbow`) have no color names and reject every name request.
//! The last row of `muted`, `sunset`, `nightfall`, `burd`, `prgn`, `ylorbr`, `iridescent`,
//! `incandescent`, `discrete-rainbow`, `discrete-rainbow-23`, and `smooth-rainbow` is the
//! author's color for missing or invalid data. The functions return it as an ordinary row and
//! do not detect missing data. They never resample a palette, also where its author permits
//! interpolation. The tables and the selection rules equal those of DesignOptPy, whose
//! functions return the same rows divided by 255 as floats in `[0, 1]`.
//!
//! The palettes carry no good or bad meaning. For good and bad designs use
//! [`crate::style::GOOD_COLOR`] and [`crate::style::BAD_COLOR`]; for plain series use
//! [`crate::style::item_color`].
//!
//! Theory: the palette authors chose the colors so that they stay distinguishable for the
//! common forms of color-vision deficiency (deuteranopia, protanopia, and tritanopia).
//! Selection does not test the accessibility of a complete figure. An 8-bit channel holds
//! the integers 0 to 255, so a division by 255 maps the full byte range to `[0, 1]`. Cyclic
//! indexing lets a caller color any number of series with a short palette; the rule is the
//! remainder after division by the palette length (modular arithmetic).

use crate::{Result, invalid};

/// One stored palette color: its name, when the palette names its colors, and its 8-bit
/// red, green, and blue channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaletteColor {
    /// Lowercase, hyphenated color name, such as `"sky-blue"`. `None` in the ten Tol palettes
    /// without color names.
    pub name: Option<&'static str>,
    /// Red, green, and blue channels, each in `0..=255`.
    pub rgb: [u8; 3],
}

/// Return a stored color with a name.
const fn named(name: &'static str, rgb: [u8; 3]) -> PaletteColor {
    PaletteColor {
        name: Some(name),
        rgb,
    }
}

/// Return a stored color of a palette without color names.
const fn unnamed(rgb: [u8; 3]) -> PaletteColor {
    PaletteColor { name: None, rgb }
}

/// The IBM palette in palette order: blue, purple, pink, orange, yellow.
pub const IBM: [PaletteColor; 5] = [
    named("blue", [0x64, 0x8F, 0xFF]),
    named("purple", [0x78, 0x5E, 0xF0]),
    named("pink", [0xDC, 0x26, 0x7F]),
    named("orange", [0xFE, 0x61, 0x00]),
    named("yellow", [0xFF, 0xB0, 0x00]),
];

/// The Okabe-Ito palette in palette order: black, orange, sky-blue, bluish-green, yellow, blue,
/// vermilion, reddish-purple.
pub const OKABE_ITO: [PaletteColor; 8] = [
    named("black", [0x00, 0x00, 0x00]),
    named("orange", [0xE6, 0x9F, 0x00]),
    named("sky-blue", [0x56, 0xB4, 0xE9]),
    named("bluish-green", [0x00, 0x9E, 0x73]),
    named("yellow", [0xF0, 0xE4, 0x42]),
    named("blue", [0x00, 0x72, 0xB2]),
    named("vermilion", [0xD5, 0x5E, 0x00]),
    named("reddish-purple", [0xCC, 0x79, 0xA7]),
];

/// Tol `bright`: the role colors of [`crate::style`].
const BRIGHT: [PaletteColor; 7] = [
    named("blue", [0x44, 0x77, 0xAA]),
    named("red", [0xEE, 0x66, 0x77]),
    named("green", [0x22, 0x88, 0x33]),
    named("yellow", [0xCC, 0xBB, 0x44]),
    named("cyan", [0x66, 0xCC, 0xEE]),
    named("purple", [0xAA, 0x33, 0x77]),
    named("grey", [0xBB, 0xBB, 0xBB]),
];
/// Tol `high-contrast`.
const HIGH_CONTRAST: [PaletteColor; 5] = [
    named("white", [0xFF, 0xFF, 0xFF]),
    named("blue", [0x00, 0x44, 0x88]),
    named("yellow", [0xDD, 0xAA, 0x33]),
    named("red", [0xBB, 0x55, 0x66]),
    named("black", [0x00, 0x00, 0x00]),
];
/// Tol `vibrant`.
const VIBRANT: [PaletteColor; 7] = [
    named("orange", [0xEE, 0x77, 0x33]),
    named("blue", [0x00, 0x77, 0xBB]),
    named("cyan", [0x33, 0xBB, 0xEE]),
    named("magenta", [0xEE, 0x33, 0x77]),
    named("red", [0xCC, 0x33, 0x11]),
    named("teal", [0x00, 0x99, 0x88]),
    named("grey", [0xBB, 0xBB, 0xBB]),
];
/// Tol `muted`; the last row (`pale-grey`) marks missing data.
const MUTED: [PaletteColor; 10] = [
    named("rose", [0xCC, 0x66, 0x77]),
    named("indigo", [0x33, 0x22, 0x88]),
    named("sand", [0xDD, 0xCC, 0x77]),
    named("green", [0x11, 0x77, 0x33]),
    named("cyan", [0x88, 0xCC, 0xEE]),
    named("wine", [0x88, 0x22, 0x55]),
    named("purple", [0xAA, 0x44, 0x99]),
    named("olive", [0x99, 0x99, 0x33]),
    named("teal", [0x44, 0xAA, 0x99]),
    named("pale-grey", [0xDD, 0xDD, 0xDD]),
];
/// Tol `medium-contrast`.
const MEDIUM_CONTRAST: [PaletteColor; 8] = [
    named("white", [0xFF, 0xFF, 0xFF]),
    named("light-blue", [0x66, 0x99, 0xCC]),
    named("dark-blue", [0x00, 0x44, 0x88]),
    named("light-yellow", [0xEE, 0xCC, 0x66]),
    named("dark-red", [0x99, 0x44, 0x55]),
    named("dark-yellow", [0x99, 0x77, 0x00]),
    named("light-red", [0xEE, 0x99, 0xAA]),
    named("black", [0x00, 0x00, 0x00]),
];
/// Tol `pale`.
const PALE: [PaletteColor; 6] = [
    named("pale-blue", [0xBB, 0xCC, 0xEE]),
    named("pale-cyan", [0xCC, 0xEE, 0xFF]),
    named("pale-green", [0xCC, 0xDD, 0xAA]),
    named("pale-yellow", [0xEE, 0xEE, 0xBB]),
    named("pale-red", [0xFF, 0xCC, 0xCC]),
    named("pale-grey", [0xDD, 0xDD, 0xDD]),
];
/// Tol `dark`.
const DARK: [PaletteColor; 6] = [
    named("dark-blue", [0x22, 0x22, 0x55]),
    named("dark-cyan", [0x22, 0x55, 0x55]),
    named("dark-green", [0x22, 0x55, 0x22]),
    named("dark-yellow", [0x66, 0x66, 0x33]),
    named("dark-red", [0x66, 0x33, 0x33]),
    named("dark-grey", [0x55, 0x55, 0x55]),
];
/// Tol `light`.
const LIGHT: [PaletteColor; 9] = [
    named("light-blue", [0x77, 0xAA, 0xDD]),
    named("orange", [0xEE, 0x88, 0x66]),
    named("light-yellow", [0xEE, 0xDD, 0x88]),
    named("pink", [0xFF, 0xAA, 0xBB]),
    named("light-cyan", [0x99, 0xDD, 0xFF]),
    named("mint", [0x44, 0xBB, 0x99]),
    named("pear", [0xBB, 0xCC, 0x33]),
    named("olive", [0xAA, 0xAA, 0x00]),
    named("pale-grey", [0xDD, 0xDD, 0xDD]),
];
/// Tol `sunset`, a diverging scheme; the last row marks missing data.
const SUNSET: [PaletteColor; 12] = [
    unnamed([0x36, 0x4B, 0x9A]),
    unnamed([0x4A, 0x7B, 0xB7]),
    unnamed([0x6E, 0xA6, 0xCD]),
    unnamed([0x98, 0xCA, 0xE1]),
    unnamed([0xC2, 0xE4, 0xEF]),
    unnamed([0xEA, 0xEC, 0xCC]),
    unnamed([0xFE, 0xDA, 0x8B]),
    unnamed([0xFD, 0xB3, 0x66]),
    unnamed([0xF6, 0x7E, 0x4B]),
    unnamed([0xDD, 0x3D, 0x2D]),
    unnamed([0xA5, 0x00, 0x26]),
    unnamed([0xFF, 0xFF, 0xFF]),
];
/// Tol `nightfall`, a diverging scheme; the last row marks missing data.
const NIGHTFALL: [PaletteColor; 18] = [
    unnamed([0x12, 0x5A, 0x56]),
    unnamed([0x00, 0x76, 0x7B]),
    unnamed([0x23, 0x8F, 0x9D]),
    unnamed([0x42, 0xA7, 0xC6]),
    unnamed([0x60, 0xBC, 0xE9]),
    unnamed([0x9D, 0xCC, 0xEF]),
    unnamed([0xC6, 0xDB, 0xED]),
    unnamed([0xDE, 0xE6, 0xE7]),
    unnamed([0xEC, 0xEA, 0xDA]),
    unnamed([0xF0, 0xE6, 0xB2]),
    unnamed([0xF9, 0xD5, 0x76]),
    unnamed([0xFF, 0xB9, 0x54]),
    unnamed([0xFD, 0x9A, 0x44]),
    unnamed([0xF5, 0x76, 0x34]),
    unnamed([0xE9, 0x4C, 0x1F]),
    unnamed([0xD1, 0x18, 0x07]),
    unnamed([0xA0, 0x18, 0x13]),
    unnamed([0xFF, 0xFF, 0xFF]),
];
/// Tol `burd` (blue to red), a diverging scheme; the last row marks missing data.
const BURD: [PaletteColor; 10] = [
    unnamed([0x21, 0x66, 0xAC]),
    unnamed([0x43, 0x93, 0xC3]),
    unnamed([0x92, 0xC5, 0xDE]),
    unnamed([0xD1, 0xE5, 0xF0]),
    unnamed([0xF7, 0xF7, 0xF7]),
    unnamed([0xFD, 0xDB, 0xC7]),
    unnamed([0xF4, 0xA5, 0x82]),
    unnamed([0xD6, 0x60, 0x4D]),
    unnamed([0xB2, 0x18, 0x2B]),
    unnamed([0xFF, 0xEE, 0x99]),
];
/// Tol `prgn` (purple to green), a diverging scheme; the last row marks missing data.
const PRGN: [PaletteColor; 10] = [
    unnamed([0x76, 0x2A, 0x83]),
    unnamed([0x99, 0x70, 0xAB]),
    unnamed([0xC2, 0xA5, 0xCF]),
    unnamed([0xE7, 0xD4, 0xE8]),
    unnamed([0xF7, 0xF7, 0xF7]),
    unnamed([0xD9, 0xF0, 0xD3]),
    unnamed([0xAC, 0xD3, 0x9E]),
    unnamed([0x5A, 0xAE, 0x61]),
    unnamed([0x1B, 0x78, 0x37]),
    unnamed([0xFF, 0xEE, 0x99]),
];
/// Tol `ylorbr` (yellow, orange, brown), a sequential scheme; the last row marks missing data.
const YLORBR: [PaletteColor; 10] = [
    unnamed([0xFF, 0xFF, 0xE5]),
    unnamed([0xFF, 0xF7, 0xBC]),
    unnamed([0xFE, 0xE3, 0x91]),
    unnamed([0xFE, 0xC4, 0x4F]),
    unnamed([0xFB, 0x9A, 0x29]),
    unnamed([0xEC, 0x70, 0x14]),
    unnamed([0xCC, 0x4C, 0x02]),
    unnamed([0x99, 0x34, 0x04]),
    unnamed([0x66, 0x25, 0x06]),
    unnamed([0x88, 0x88, 0x88]),
];
/// Tol `iridescent`, a sequential scheme; the last row marks missing data.
const IRIDESCENT: [PaletteColor; 24] = [
    unnamed([0xFE, 0xFB, 0xE9]),
    unnamed([0xFC, 0xF7, 0xD5]),
    unnamed([0xF5, 0xF3, 0xC1]),
    unnamed([0xEA, 0xF0, 0xB5]),
    unnamed([0xDD, 0xEC, 0xBF]),
    unnamed([0xD0, 0xE7, 0xCA]),
    unnamed([0xC2, 0xE3, 0xD2]),
    unnamed([0xB5, 0xDD, 0xD8]),
    unnamed([0xA8, 0xD8, 0xDC]),
    unnamed([0x9B, 0xD2, 0xE1]),
    unnamed([0x8D, 0xCB, 0xE4]),
    unnamed([0x81, 0xC4, 0xE7]),
    unnamed([0x7B, 0xBC, 0xE7]),
    unnamed([0x7E, 0xB2, 0xE4]),
    unnamed([0x88, 0xA5, 0xDD]),
    unnamed([0x93, 0x98, 0xD2]),
    unnamed([0x9B, 0x8A, 0xC4]),
    unnamed([0x9D, 0x7D, 0xB2]),
    unnamed([0x9A, 0x70, 0x9E]),
    unnamed([0x90, 0x63, 0x88]),
    unnamed([0x80, 0x57, 0x70]),
    unnamed([0x68, 0x49, 0x57]),
    unnamed([0x46, 0x35, 0x3A]),
    unnamed([0x99, 0x99, 0x99]),
];
/// Tol `incandescent`, a sequential scheme; the last row marks missing data.
const INCANDESCENT: [PaletteColor; 12] = [
    unnamed([0xCE, 0xFF, 0xFF]),
    unnamed([0xC6, 0xF7, 0xD6]),
    unnamed([0xA2, 0xF4, 0x9B]),
    unnamed([0xBB, 0xE4, 0x53]),
    unnamed([0xD5, 0xCE, 0x04]),
    unnamed([0xE7, 0xB5, 0x03]),
    unnamed([0xF1, 0x99, 0x03]),
    unnamed([0xF6, 0x79, 0x0B]),
    unnamed([0xF9, 0x49, 0x02]),
    unnamed([0xE4, 0x05, 0x15]),
    unnamed([0xA8, 0x00, 0x03]),
    unnamed([0x88, 0x88, 0x88]),
];
/// Tol `discrete-rainbow` (14 colors); the last row marks missing data.
const DISCRETE_RAINBOW: [PaletteColor; 15] = [
    unnamed([0xD1, 0xBB, 0xD7]),
    unnamed([0xAE, 0x76, 0xA3]),
    unnamed([0x88, 0x2E, 0x72]),
    unnamed([0x19, 0x65, 0xB0]),
    unnamed([0x52, 0x89, 0xC7]),
    unnamed([0x7B, 0xAF, 0xDE]),
    unnamed([0x4E, 0xB2, 0x65]),
    unnamed([0x90, 0xC9, 0x87]),
    unnamed([0xCA, 0xE0, 0xAB]),
    unnamed([0xF7, 0xF0, 0x56]),
    unnamed([0xF6, 0xC1, 0x41]),
    unnamed([0xF1, 0x93, 0x2D]),
    unnamed([0xE8, 0x60, 0x1C]),
    unnamed([0xDC, 0x05, 0x0C]),
    unnamed([0x77, 0x77, 0x77]),
];
/// Tol `discrete-rainbow-23` (23 colors); the last row marks missing data.
const DISCRETE_RAINBOW_23: [PaletteColor; 24] = [
    unnamed([0xE8, 0xEC, 0xFB]),
    unnamed([0xD9, 0xCC, 0xE3]),
    unnamed([0xCA, 0xAC, 0xCB]),
    unnamed([0xBA, 0x8D, 0xB4]),
    unnamed([0xAA, 0x6F, 0x9E]),
    unnamed([0x99, 0x4F, 0x88]),
    unnamed([0x88, 0x2E, 0x72]),
    unnamed([0x19, 0x65, 0xB0]),
    unnamed([0x43, 0x7D, 0xBF]),
    unnamed([0x61, 0x95, 0xCF]),
    unnamed([0x7B, 0xAF, 0xDE]),
    unnamed([0x4E, 0xB2, 0x65]),
    unnamed([0x90, 0xC9, 0x87]),
    unnamed([0xCA, 0xE0, 0xAB]),
    unnamed([0xF7, 0xF0, 0x56]),
    unnamed([0xF7, 0xCB, 0x45]),
    unnamed([0xF4, 0xA7, 0x36]),
    unnamed([0xEE, 0x80, 0x26]),
    unnamed([0xE6, 0x55, 0x18]),
    unnamed([0xDC, 0x05, 0x0C]),
    unnamed([0xA5, 0x17, 0x0E]),
    unnamed([0x72, 0x19, 0x0E]),
    unnamed([0x42, 0x15, 0x0A]),
    unnamed([0x77, 0x77, 0x77]),
];
/// Tol `smooth-rainbow` (34 colors); the last row marks missing data.
const SMOOTH_RAINBOW: [PaletteColor; 35] = [
    unnamed([0xE8, 0xEC, 0xFB]),
    unnamed([0xDD, 0xD8, 0xEF]),
    unnamed([0xD1, 0xC1, 0xE1]),
    unnamed([0xC3, 0xA8, 0xD1]),
    unnamed([0xB5, 0x8F, 0xC2]),
    unnamed([0xA7, 0x78, 0xB4]),
    unnamed([0x9B, 0x62, 0xA7]),
    unnamed([0x8C, 0x4E, 0x99]),
    unnamed([0x6F, 0x4C, 0x9B]),
    unnamed([0x60, 0x59, 0xA9]),
    unnamed([0x55, 0x68, 0xB8]),
    unnamed([0x4E, 0x79, 0xC5]),
    unnamed([0x4D, 0x8A, 0xC6]),
    unnamed([0x4E, 0x96, 0xBC]),
    unnamed([0x54, 0x9E, 0xB3]),
    unnamed([0x59, 0xA5, 0xA9]),
    unnamed([0x60, 0xAB, 0x9E]),
    unnamed([0x69, 0xB1, 0x90]),
    unnamed([0x77, 0xB7, 0x7D]),
    unnamed([0x8C, 0xBC, 0x68]),
    unnamed([0xA6, 0xBE, 0x54]),
    unnamed([0xBE, 0xBC, 0x48]),
    unnamed([0xD1, 0xB5, 0x41]),
    unnamed([0xDD, 0xAA, 0x3C]),
    unnamed([0xE4, 0x9C, 0x39]),
    unnamed([0xE7, 0x8C, 0x35]),
    unnamed([0xE6, 0x79, 0x32]),
    unnamed([0xE4, 0x63, 0x2D]),
    unnamed([0xDF, 0x48, 0x28]),
    unnamed([0xDA, 0x22, 0x22]),
    unnamed([0xB8, 0x22, 0x1E]),
    unnamed([0x95, 0x21, 0x1B]),
    unnamed([0x72, 0x1E, 0x17]),
    unnamed([0x52, 0x1A, 0x13]),
    unnamed([0x66, 0x66, 0x66]),
];

/// The 18 Paul Tol palettes. The default is `Bright`.
///
/// The first eight palettes name their colors; the other ten do not, and reject name requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TolPalette {
    /// `bright`, seven named colors. They are the role colors of [`crate::style`]: blue is
    /// [`crate::style::BLUE`], red [`crate::style::BAD_COLOR`], green
    /// [`crate::style::GOOD_COLOR`], yellow [`crate::style::YELLOW`], cyan
    /// [`crate::style::CYAN`], purple [`crate::style::PURPLE`], and grey
    /// [`crate::style::PHASE_COLOR`]. This is the default.
    #[default]
    Bright,
    /// `high-contrast`, five named colors.
    HighContrast,
    /// `vibrant`, seven named colors.
    Vibrant,
    /// `muted`, ten named colors; the last (`pale-grey`) marks missing data.
    Muted,
    /// `medium-contrast`, eight named colors.
    MediumContrast,
    /// `pale`, six named colors.
    Pale,
    /// `dark`, six named colors.
    Dark,
    /// `light`, nine named colors.
    Light,
    /// `sunset`, 12 unnamed colors; the last marks missing data.
    Sunset,
    /// `nightfall`, 18 unnamed colors; the last marks missing data.
    Nightfall,
    /// `burd`, 10 unnamed colors; the last marks missing data.
    Burd,
    /// `prgn`, 10 unnamed colors; the last marks missing data.
    Prgn,
    /// `ylorbr`, 10 unnamed colors; the last marks missing data.
    Ylorbr,
    /// `iridescent`, 24 unnamed colors; the last marks missing data.
    Iridescent,
    /// `incandescent`, 12 unnamed colors; the last marks missing data.
    Incandescent,
    /// `discrete-rainbow`, 15 unnamed colors; the last marks missing data.
    DiscreteRainbow,
    /// `discrete-rainbow-23`, 24 unnamed colors; the last marks missing data.
    DiscreteRainbow23,
    /// `smooth-rainbow`, 35 unnamed colors; the last marks missing data.
    SmoothRainbow,
}

impl TolPalette {
    /// Every palette in the order of the variants.
    pub const ALL: [TolPalette; 18] = [
        Self::Bright,
        Self::HighContrast,
        Self::Vibrant,
        Self::Muted,
        Self::MediumContrast,
        Self::Pale,
        Self::Dark,
        Self::Light,
        Self::Sunset,
        Self::Nightfall,
        Self::Burd,
        Self::Prgn,
        Self::Ylorbr,
        Self::Iridescent,
        Self::Incandescent,
        Self::DiscreteRainbow,
        Self::DiscreteRainbow23,
        Self::SmoothRainbow,
    ];

    /// Return the shared name, for example `"high-contrast"` or `"discrete-rainbow-23"`.
    /// DesignOptPy uses the same names for `palette_type`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bright => "bright",
            Self::HighContrast => "high-contrast",
            Self::Vibrant => "vibrant",
            Self::Muted => "muted",
            Self::MediumContrast => "medium-contrast",
            Self::Pale => "pale",
            Self::Dark => "dark",
            Self::Light => "light",
            Self::Sunset => "sunset",
            Self::Nightfall => "nightfall",
            Self::Burd => "burd",
            Self::Prgn => "prgn",
            Self::Ylorbr => "ylorbr",
            Self::Iridescent => "iridescent",
            Self::Incandescent => "incandescent",
            Self::DiscreteRainbow => "discrete-rainbow",
            Self::DiscreteRainbow23 => "discrete-rainbow-23",
            Self::SmoothRainbow => "smooth-rainbow",
        }
    }

    /// Return the palette that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`.
    ///
    /// No alias applies. DesignOptPy matches `palette_type` under the same rule.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|palette| {
            designopt_core::choice_names::choice_name_matches(name, palette.as_str())
        })
    }

    /// Return the stored colors in palette order. Unnamed palettes have `name: None` in every row.
    pub fn colors(self) -> &'static [PaletteColor] {
        match self {
            Self::Bright => &BRIGHT,
            Self::HighContrast => &HIGH_CONTRAST,
            Self::Vibrant => &VIBRANT,
            Self::Muted => &MUTED,
            Self::MediumContrast => &MEDIUM_CONTRAST,
            Self::Pale => &PALE,
            Self::Dark => &DARK,
            Self::Light => &LIGHT,
            Self::Sunset => &SUNSET,
            Self::Nightfall => &NIGHTFALL,
            Self::Burd => &BURD,
            Self::Prgn => &PRGN,
            Self::Ylorbr => &YLORBR,
            Self::Iridescent => &IRIDESCENT,
            Self::Incandescent => &INCANDESCENT,
            Self::DiscreteRainbow => &DISCRETE_RAINBOW,
            Self::DiscreteRainbow23 => &DISCRETE_RAINBOW_23,
            Self::SmoothRainbow => &SMOOTH_RAINBOW,
        }
    }
}
designopt_core::assert_choice_names!(TolPalette);

/// One color request: a zero-based index or a color name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorChoice<'a> {
    /// Zero-based row index. IBM and Okabe-Ito need `0 <= i < n`; Tol indices are cyclic.
    Index(i64),
    /// Color name, matched under the choice-name rule of `designopt_core::choice_names`, such as
    /// `"Sky_Blue"` for `sky-blue`.
    Name(&'a str),
}

/// Return colors of the IBM palette.
///
/// Input: `selection` is `None` for the five colors in palette order (blue, purple, pink,
/// orange, yellow), or requests in output order: zero-based indices `0 <= i < 5` and color
/// names (choice-name rule). An empty slice selects no color.
/// Output: one `[red, green, blue]` byte row per request. DesignOptPy `color_palette_ibm`
/// returns the same rows divided by 255.
///
/// Errors: `InvalidInput` for an index outside `0..5` or an unknown name, before any output.
/// The first failing request decides the message.
pub fn color_palette_ibm(selection: Option<&[ColorChoice<'_>]>) -> Result<Vec<[u8; 3]>> {
    select(&IBM, "IBM", selection, None)
}

/// Return colors of the Okabe-Ito palette.
///
/// Input: `selection` is `None` for the eight colors in palette order (black, orange, sky-blue,
/// bluish-green, yellow, blue, vermilion, reddish-purple), or requests in output order:
/// zero-based indices `0 <= i < 8` and color names (choice-name rule). An empty slice
/// selects no color.
/// Output: one `[red, green, blue]` byte row per request. DesignOptPy
/// `color_palette_okabe_ito` returns the same rows divided by 255.
///
/// Errors: `InvalidInput` for an index outside `0..8` or an unknown name, before any output.
/// The first failing request decides the message.
pub fn color_palette_okabe_ito(selection: Option<&[ColorChoice<'_>]>) -> Result<Vec<[u8; 3]>> {
    select(&OKABE_ITO, "Okabe-Ito", selection, None)
}

/// Return colors of a Paul Tol palette.
///
/// Inputs: `selection` is `None` for every color of `palette` in palette order, or requests in
/// output order. An index `i` of any sign selects row `i.rem_euclid(n)` of the `n` stored rows,
/// so on `bright` (n = 7) the requests `[0, 7, 14, -1, -8]` give blue, blue, blue, grey, grey.
/// A name matches a stored color name under the choice-name rule. An empty slice selects no color.
/// `palette` is one of the 18 [`TolPalette`] values.
/// Output: one `[red, green, blue]` byte row per request. DesignOptPy `color_palette_tol`
/// returns the same rows divided by 255.
///
/// Errors: `InvalidInput` for an unknown name, or for any name on one of the ten palettes
/// without color names (also when other requests are indices), before any output. The first
/// failing request decides the message.
pub fn color_palette_tol(
    selection: Option<&[ColorChoice<'_>]>,
    palette: TolPalette,
) -> Result<Vec<[u8; 3]>> {
    let label = format!("Tol {}", palette.as_str());
    select(palette.colors(), &label, selection, Some(palette))
}

/// Resolve each request against one stored palette, in request order.
///
/// Inputs: the stored `colors`, the palette `label` for messages ("IBM", "Okabe-Ito", or
/// "Tol bright"), the requests, and the Tol palette, if any. Tol indices are cyclic; other
/// indices must lie in `0..n`.
/// Output: the selected byte rows. Errors: the first request that names no stored color, or an
/// index outside the palette, gives `InvalidInput`.
fn select(
    colors: &[PaletteColor],
    label: &str,
    selection: Option<&[ColorChoice<'_>]>,
    tol: Option<TolPalette>,
) -> Result<Vec<[u8; 3]>> {
    let Some(requests) = selection else {
        return Ok(colors.iter().map(|color| color.rgb).collect());
    };
    let count = colors.len();
    let mut rows = Vec::with_capacity(requests.len());
    for request in requests {
        let row = match *request {
            ColorChoice::Index(index) if tol.is_some() => {
                // `count` is at most 35, so it converts to i64 exactly, and the nonnegative
                // remainder is below `count`.
                let row = index.rem_euclid(count as i64) as usize;
                colors[row]
            }
            ColorChoice::Index(index) => usize::try_from(index)
                .ok()
                .and_then(|row| colors.get(row).copied())
                .ok_or_else(|| {
                    invalid(&format!(
                        "palette index {index} is outside the {count} colors of the {label} palette"
                    ))
                })?,
            ColorChoice::Name(name) => {
                if let Some(palette) = tol
                    && colors.iter().any(|color| color.name.is_none())
                {
                    return Err(invalid(&format!(
                        "the Tol palette \"{}\" does not define color names",
                        palette.as_str()
                    )));
                }
                colors
                    .iter()
                    .find(|color| {
                        color.name.is_some_and(|stored| {
                            designopt_core::choice_names::choice_name_matches(name, stored)
                        })
                    })
                    .copied()
                    .ok_or_else(|| {
                        invalid(&format!(
                            "color \"{name}\" is not present in the {label} palette"
                        ))
                    })?
            }
        };
        rows.push(row.rgb);
    }
    Ok(rows)
}
