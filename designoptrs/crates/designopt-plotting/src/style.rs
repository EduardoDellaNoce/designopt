// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared look of the native SVG figures: font, colors with fixed meanings, and color maps.
//!
//! Every figure has a white background and dark text. The colors come from Paul Tol's "bright"
//! palette, which stays distinguishable for the common forms of color-vision deficiency.
//! Two colors keep one meaning in every figure: green ([`GOOD_COLOR`]) marks good, accepted,
//! or feasible designs, and red ([`BAD_COLOR`]) marks bad, rejected, or infeasible ones.
//! Series that only need to be told apart take [`ITEM_COLORS`] (blue, cyan, yellow, and
//! purple), so they never read as good or bad. Grey ([`NEUTRAL_COLOR`] and [`PHASE_COLOR`])
//! is for references, shading, and annotations.
//!
//! These are the same color roles as the DesignOptPy figures, so figures of both
//! implementations read the same way.

/// Font stack of all text. Computer Modern (the default font of LaTeX documents) comes first.
/// A viewer without a Computer Modern font uses Times New Roman or its default serif font.
pub const FONT_FAMILY: &str =
    "'CMU Serif', 'Latin Modern Roman', 'Computer Modern', 'Times New Roman', serif";

/// Paul Tol "bright" blue.
pub const BLUE: [u8; 3] = [0x44, 0x77, 0xAA];
/// Paul Tol "bright" cyan, a light color that needs a darker outline on white.
pub const CYAN: [u8; 3] = [0x66, 0xCC, 0xEE];
/// Paul Tol "bright" yellow, a light color that needs a darker outline on white.
pub const YELLOW: [u8; 3] = [0xCC, 0xBB, 0x44];
/// Paul Tol "bright" purple.
pub const PURPLE: [u8; 3] = [0xAA, 0x33, 0x77];

/// Color of good, accepted, or feasible designs, and only of those (Paul Tol "bright" green).
pub const GOOD_COLOR: [u8; 3] = [0x22, 0x88, 0x33];
/// Color of bad, rejected, or infeasible designs, and only of those (Paul Tol "bright" red).
/// Markers in this color are drawn as crosses, so the category also survives grayscale printing.
pub const BAD_COLOR: [u8; 3] = [0xEE, 0x66, 0x77];
/// Colors that tell series apart without a good or bad meaning: blue, cyan, yellow, purple.
pub const ITEM_COLORS: [[u8; 3]; 4] = [BLUE, CYAN, YELLOW, PURPLE];
/// Dark grey for reference lines, annotations, and neutral keys.
pub const NEUTRAL_COLOR: [u8; 3] = [0x44, 0x44, 0x44];
/// Light grey for shaded regions and undeformed reference geometry.
pub const PHASE_COLOR: [u8; 3] = [0xBB, 0xBB, 0xBB];

/// Figure background.
pub(crate) const BACKGROUND: &str = "#ffffff";
/// Main text color.
pub(crate) const TEXT: &str = "#222222";
/// Secondary text color, for counts and method notes.
pub(crate) const MUTED_TEXT: &str = "#555555";
/// Axis lines and tick marks.
pub(crate) const AXIS: &str = "#444444";
/// Box edges of 3D scenes, darker than the grid so they stay visible behind surfaces.
pub(crate) const GRID_DARK: &str = "#c8c8c8";
/// Light grid lines behind the data.
pub(crate) const GRID: &str = "#e4e4e4";

/// Return the item color of the series with a zero-based index.
///
/// Input: any index. An index beyond the four item colors repeats them; the caller then
/// separates the series with a second cue, such as a marker shape or a dashed line.
/// Output: one of [`ITEM_COLORS`].
pub fn item_color(index: usize) -> [u8; 3] {
    ITEM_COLORS[index % ITEM_COLORS.len()]
}

/// Return a darker shade of a color, for outlines and for text in a series color.
///
/// Inputs: a color and a `factor` in `[0, 1]` that scales the red, green, and blue channels;
/// smaller is darker. A factor outside `[0, 1]` is clamped to that interval.
/// Output: the scaled color.
pub fn darker_color(color: [u8; 3], factor: f64) -> [u8; 3] {
    let factor = if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        1.0
    };
    color.map(|channel| (channel as f64 * factor).round() as u8)
}

/// Return whether a color is light enough to need a darker outline on white.
///
/// Input: a color. Output: true when the lightness estimate exceeds 0.6, as for the cyan,
/// yellow, and grey of the "bright" palette; blue, red, green, and purple are darker.
/// The estimate weights the encoded channels by the sRGB luminance weights 0.2126, 0.7152,
/// and 0.0722. Without the sRGB linearization, it follows perceived lightness closely enough
/// to sort a palette. DesignOptPy uses the same rule.
pub fn is_light_color(color: [u8; 3]) -> bool {
    let [red, green, blue] = color.map(|channel| channel as f64 / 255.0);
    0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.6
}

/// Return the color of an ordered quantity on a single-hue blue ramp.
///
/// Input: a fraction; values outside `[0, 1]` and NaN saturate (NaN gives the light end).
/// Output: light blue at 0, Paul Tol blue near 0.7, and dark navy at 1.
/// Lightness falls monotonically along the ramp, so the order survives grayscale printing and
/// color-vision deficiency. The ramp contains no green or red, which keep their good and bad
/// meanings.
pub fn sequential_color(fraction: f64) -> [u8; 3] {
    ramp(
        fraction,
        0.0,
        &[
            (0.0, [0xDA, 0xE6, 0xF2]),
            (0.4, [0x7E, 0xA6, 0xCF]),
            (0.7, [0x44, 0x77, 0xAA]),
            (1.0, [0x14, 0x26, 0x42]),
        ],
    )
}

/// Return the color of a signed quantity on a blue-grey-ochre diverging map.
///
/// Input: a fraction; 0.5 is the center (zero for a symmetric range). Values outside `[0, 1]`
/// saturate, and NaN gives the center. Output: dark blue at 0, mid grey at 0.5, and dark ochre
/// at 1. The two arms run along the blue-yellow axis, which stays distinct for the common forms
/// of color-vision deficiency, and avoid the reserved good (green) and bad (red) colors.
/// The center is light grey (#C8C8C8), the lightest tone of the map, so lightness grows with
/// the magnitude also in grayscale; it is not white, so values near zero stay visible on white.
pub fn diverging_color(fraction: f64) -> [u8; 3] {
    ramp(
        fraction,
        0.5,
        &[
            (0.0, [0x1B, 0x3A, 0x6B]),
            (0.25, [0x55, 0x88, 0xBB]),
            (0.5, [0xC8, 0xC8, 0xC8]),
            (0.75, [0xC4, 0xA2, 0x3C]),
            (1.0, [0x6E, 0x50, 0x0C]),
        ],
    )
}

/// Interpolate piecewise linearly between sorted color stops in encoded sRGB.
/// A NaN fraction takes `nan_fraction`.
fn ramp(fraction: f64, nan_fraction: f64, stops: &[(f64, [u8; 3])]) -> [u8; 3] {
    let f = if fraction.is_nan() {
        nan_fraction
    } else {
        fraction.clamp(0.0, 1.0)
    };
    for pair in stops.windows(2) {
        let ((a, ca), (b, cb)) = (pair[0], pair[1]);
        if f <= b {
            let t = if b > a { (f - a) / (b - a) } else { 0.0 };
            return std::array::from_fn(|i| {
                (ca[i] as f64 * (1.0 - t) + cb[i] as f64 * t).round() as u8
            });
        }
    }
    stops[stops.len() - 1].1
}

/// Format three bytes as a CSS hexadecimal color.
pub(crate) fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}
