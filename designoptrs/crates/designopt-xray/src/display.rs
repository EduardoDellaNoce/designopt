//! Display options of the native X-Ray window: the portable subset of the DesignOptPy plotting keywords.
//!
//! Behavior: `XRayDisplayOptions` holds one record per shared workbook style option, such as `plot_options_valid` or
//! `legend_options`. Each record holds the portable keys of its group as `Option` fields. `None` keeps the native
//! style of the window, so a workbook that sets nothing keeps the native look. A set key replaces the native value of
//! its element. The options change no sample, label, count, or result, so they are not numerical inputs.
//!
//! Theory: DesignOptPy passes its name-value options to Matplotlib unchanged. The native window is not Matplotlib, so
//! it can honor only keys with a native element: marker shape, size, fill, edge, width, opacity, line color, line
//! style, and font size. The workbook reader rejects every other key by name, so a workbook never asks for a style
//! that the window silently ignores. Sizes use the Matplotlib unit, the point of 1/72 inch. The window converts them
//! to GUI points (1/96 inch at 100 % scale) with the factor 4/3.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Result, XRayError};
use serde::{Deserialize, Serialize};

/// Display options of the native window, read from the shared Other Options rows. `None` keeps the native style.
///
/// The field names are the workbook option names of DesignOptPy. Each style record holds the portable keys of its
/// Matplotlib keyword group; the workbook reader rejects any other key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct XRayDisplayOptions {
    /// `Axes.scatter` keys of the good or valid samples (the native filled dots).
    pub plot_options_valid: MarkerStyleOptions,
    /// `Axes.scatter` keys of every bad sample: each violated-requirement class and the rejected class.
    /// `marker` replaces the per-requirement shapes and the rejected cross; `facecolors` replaces the requirement
    /// colors as fill.
    pub plot_options_bad: MarkerStyleOptions,
    /// `Axes.scatter` keys of the physically infeasible samples (the native unfilled rings).
    pub plot_options_physically_infeasible: MarkerStyleOptions,
    /// `Line2D` keys of the thin dashed extension lines of the sample box. `linestyle` `none` hides them.
    pub plot_options_intervals: LineStyleOptions,
    /// `Line2D` keys of the black casing of the sample box.
    pub plot_options_box: LineStyleOptions,
    /// `Text` keys of the axis labels.
    pub axis_labels_options: TextStyleOptions,
    /// `Axes.legend` key of the legend entry labels.
    pub legend_options: LegendStyleOptions,
    /// Color of the current box: its lines, edges, handles, box fields, and slider ranges. `None` keeps the native
    /// blue. The window accent elsewhere (buttons, status text, selection marks) keeps the native color.
    pub draggable_lines_color: Option<[u8; 3]>,
    /// `Line2D` keys of the current box lines and edges. `color` replaces `draggable_lines_color` in the plots.
    pub draggable_line_options: LineStyleOptions,
    /// Half-width of the selection patch around a bound line, as a fraction of the design-space length of the
    /// line's variable. Domain: finite and positive. It also sets the grab tolerance of a bound line, at least the
    /// native 6 GUI points. `None` keeps the native tolerance of 6 GUI points.
    pub patch_relative_width: Option<f64>,
    /// Opacity of the selection patches, in `[0, 1]`. `None` draws no patch unless `patch_options` is set; the
    /// patch then uses the DesignOptPy default `0.01`.
    pub patch_alpha: Option<f64>,
    /// `Patch` keys of the selection patches.
    pub patch_options: PatchStyleOptions,
}

/// Portable `Axes.scatter` keys of one sample class. `None` keeps the native value of that key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MarkerStyleOptions {
    /// Key `marker`: the marker shape.
    pub marker: Option<MarkerCode>,
    /// Key `s`: the marker area in square points. Domain: finite and positive. The window draws a marker of
    /// diameter `sqrt(s)` points.
    pub s: Option<f64>,
    /// Key `facecolors`: the fill color, or no fill.
    pub facecolors: Option<PaintColor>,
    /// Key `edgecolors`: the edge color, or no edge.
    pub edgecolors: Option<PaintColor>,
    /// Key `linewidths`: the edge width in points. Domain: finite and nonnegative.
    pub linewidths: Option<f64>,
    /// Key `alpha`: the opacity, in `[0, 1]`.
    pub alpha: Option<f64>,
}

/// Portable `Line2D` keys of one line group. `None` keeps the native value of that key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LineStyleOptions {
    /// Key `color`: the line color.
    pub color: Option<[u8; 3]>,
    /// Key `linewidth`: the line width in points. Domain: finite and nonnegative.
    pub linewidth: Option<f64>,
    /// Key `linestyle`: the dash pattern. `none` hides the lines.
    pub linestyle: Option<LineStyleCode>,
    /// Key `alpha`: the opacity, in `[0, 1]`.
    pub alpha: Option<f64>,
}

/// Portable `Text` keys of the axis labels. `None` keeps the native value of that key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TextStyleOptions {
    /// Key `fontsize`: the font size in points. Domain: finite and positive. The Display text scale still applies
    /// in the window; the styled projection export draws the size without it.
    pub fontsize: Option<f64>,
    /// Key `color`: the text color.
    pub color: Option<[u8; 3]>,
}

/// Portable `Axes.legend` key. `None` keeps the native value.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LegendStyleOptions {
    /// Key `fontsize`: the font size of the entry labels in points. Domain: finite and positive. The Display text
    /// scale still applies in the window; the styled projection export draws the size without it.
    pub fontsize: Option<f64>,
}

/// Portable `Patch` keys of the selection patches. `None` keeps the native value of that key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PatchStyleOptions {
    /// Key `facecolor`: the fill color, or no fill. `None` fills with the draggable line color.
    pub facecolor: Option<PaintColor>,
    /// Key `edgecolor`: the edge color, or no edge. `None` draws no edge.
    pub edgecolor: Option<PaintColor>,
    /// Key `linewidth`: the edge width in points. Domain: finite and nonnegative.
    pub linewidth: Option<f64>,
}

/// A fill or edge color, or no paint. Matplotlib reads the color `none` of these keys as "draw nothing".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PaintColor {
    /// Draw no fill or no edge.
    None,
    /// Paint with this red, green, and blue color.
    Rgb([u8; 3]),
}

/// Matplotlib marker codes that the native window draws. The serde name and `as_str` are the Matplotlib code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarkerCode {
    /// `o`: a circle.
    #[serde(rename = "o")]
    Circle,
    /// `s`: a square.
    #[serde(rename = "s")]
    Square,
    /// `^`: a triangle that points up.
    #[serde(rename = "^")]
    TriangleUp,
    /// `v`: a triangle that points down.
    #[serde(rename = "v")]
    TriangleDown,
    /// `D`: a diamond.
    #[serde(rename = "D")]
    Diamond,
    /// `x`: a thin diagonal cross.
    #[serde(rename = "x")]
    Cross,
    /// `+`: a thin upright cross.
    #[serde(rename = "+")]
    Plus,
    /// `X`: a filled diagonal cross.
    #[serde(rename = "X")]
    FilledCross,
    /// `P`: a filled upright cross, drawn as two filled rectangles.
    #[serde(rename = "P")]
    FilledPlus,
}

impl MarkerCode {
    /// Every marker code, in the order of the workbook documentation.
    pub const ALL: [Self; 9] = [
        Self::Circle,
        Self::Square,
        Self::TriangleUp,
        Self::TriangleDown,
        Self::Diamond,
        Self::Cross,
        Self::Plus,
        Self::FilledCross,
        Self::FilledPlus,
    ];

    /// Return the Matplotlib code of this marker.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Circle => "o",
            Self::Square => "s",
            Self::TriangleUp => "^",
            Self::TriangleDown => "v",
            Self::Diamond => "D",
            Self::Cross => "x",
            Self::Plus => "+",
            Self::FilledCross => "X",
            Self::FilledPlus => "P",
        }
    }

    /// Return the marker of an exact Matplotlib code, or `None` for any other text. Letter case counts, so `d` fails.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|code| code.as_str() == name)
    }
}

/// Matplotlib line styles that the native window draws. The serde name and `as_str` are the Matplotlib code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineStyleCode {
    /// `-`: a solid line.
    #[serde(rename = "-")]
    Solid,
    /// `--`: a dashed line.
    #[serde(rename = "--")]
    Dashed,
    /// `-.`: a line of alternating dashes and dots.
    #[serde(rename = "-.")]
    DashDot,
    /// `:`: a dotted line.
    #[serde(rename = ":")]
    Dotted,
    /// `none`: no line.
    #[serde(rename = "none")]
    None,
}

impl LineStyleCode {
    /// Every line style code, in the order of the workbook documentation.
    pub const ALL: [Self; 5] = [
        Self::Solid,
        Self::Dashed,
        Self::DashDot,
        Self::Dotted,
        Self::None,
    ];

    /// Return the Matplotlib code of this line style.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solid => "-",
            Self::Dashed => "--",
            Self::DashDot => "-.",
            Self::Dotted => ":",
            Self::None => "none",
        }
    }

    /// Return the line style of an exact code, or `None` for any other text. The workbook reader maps the other
    /// Matplotlib spellings, such as `dashed`, to these codes first.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|code| code.as_str() == name)
    }
}

impl XRayDisplayOptions {
    /// Check the numeric domains of every set key.
    ///
    /// Errors: `InvalidInput` that names the option and key when a size (`s`, `fontsize`) or `patch_relative_width`
    /// is not finite and positive, a width (`linewidths`, `linewidth`) is not finite and nonnegative, or an opacity
    /// (`alpha`, `patch_alpha`) lies outside `[0, 1]`. Colors and codes are valid by their types.
    pub fn validate(&self) -> Result<()> {
        for (name, marker) in [
            ("plot_options_valid", &self.plot_options_valid),
            ("plot_options_bad", &self.plot_options_bad),
            (
                "plot_options_physically_infeasible",
                &self.plot_options_physically_infeasible,
            ),
        ] {
            positive(name, "s", marker.s)?;
            nonnegative(name, "linewidths", marker.linewidths)?;
            opacity(name, "alpha", marker.alpha)?;
        }
        for (name, line) in [
            ("plot_options_intervals", &self.plot_options_intervals),
            ("plot_options_box", &self.plot_options_box),
            ("draggable_line_options", &self.draggable_line_options),
        ] {
            nonnegative(name, "linewidth", line.linewidth)?;
            opacity(name, "alpha", line.alpha)?;
        }
        positive(
            "axis_labels_options",
            "fontsize",
            self.axis_labels_options.fontsize,
        )?;
        positive("legend_options", "fontsize", self.legend_options.fontsize)?;
        nonnegative("patch_options", "linewidth", self.patch_options.linewidth)?;
        if self
            .patch_relative_width
            .is_some_and(|width| !width.is_finite() || width <= 0.0)
        {
            return Err(invalid("patch_relative_width must be finite and positive"));
        }
        if self
            .patch_alpha
            .is_some_and(|alpha| !(0.0..=1.0).contains(&alpha))
        {
            return Err(invalid("patch_alpha must lie in [0, 1]"));
        }
        Ok(())
    }
}

/// Require a set size to be finite and positive.
fn positive(option: &str, key: &str, value: Option<f64>) -> Result<()> {
    match value {
        Some(value) if !value.is_finite() || value <= 0.0 => Err(invalid(format!(
            "{option} key '{key}' must be finite and positive"
        ))),
        _ => Ok(()),
    }
}

/// Require a set width to be finite and nonnegative.
fn nonnegative(option: &str, key: &str, value: Option<f64>) -> Result<()> {
    match value {
        Some(value) if !value.is_finite() || value < 0.0 => Err(invalid(format!(
            "{option} key '{key}' must be finite and nonnegative"
        ))),
        _ => Ok(()),
    }
}

/// Require a set opacity to lie in `[0, 1]`. NaN fails.
fn opacity(option: &str, key: &str, value: Option<f64>) -> Result<()> {
    match value {
        Some(value) if !(0.0..=1.0).contains(&value) => {
            Err(invalid(format!("{option} key '{key}' must lie in [0, 1]")))
        }
        _ => Ok(()),
    }
}

/// Construct an input error of the display options.
fn invalid(message: impl Into<String>) -> XRayError {
    XRayError::InvalidInput(message.into())
}
