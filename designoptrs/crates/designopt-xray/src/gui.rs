//! Native egui window of Box X-Ray.
//!
//! The layout has configuration tabs on the left, square projections and one legend tile on the right,
//! and the command row below. Automated callers can render and tessellate
//! frames without creating an operating-system window.
//!
//! One blue color marks the current solution box everywhere: the box fields, the slider range, and
//! the plot box with its draggable lines. A black casing marks the box that produced the shown
//! samples. When the two boxes differ, the plots therefore show directly that the samples describe
//! earlier inputs. The workbook display options (`XRayConfig::display`) can replace the blue and restyle the markers
//! and lines; unset options keep this native look.
//!
//! # Using the window
//!
//! The left side holds the input tabs, the right side the projections, and the lower row the commands and the
//! outcome of the last operation. **Hide inputs** (`I`) gives the plots the whole width.
//!
//! | Tab | Content |
//! | --- | --- |
//! | Design Variables | **Undo** and **Redo**, then per variable the design-space and box bounds and a range slider. |
//! | System Parameters | The model summary and its constant parameters. Disabled for stored data. |
//! | Quantities of Interest | Per performance quantity: violation text, active status, limits, and violation color. Physical feasibility quantities always apply. |
//! | Values from Plot | The selected sample: its class, full design, responses with limits, and physical feasibility. A click on a value copies its exact text. |
//! | Post-processing | The optimization result with its stopping reason and work counts, the diagnostic archive, **Save figures and data**, and **Save inputs as workbook**. |
//! | Settings | Model, sampler, batch size, time limit, monitor, projection pairs (normal or matrix view), and optimization work. **Apply** validates them together. |
//!
//! Commands: **Update Plot** (`U`) evaluates the current inputs. **Optimize** (`O`) runs box SSO, or the trim of
//! stored rows, and then updates the projections of the new box. **Cancel** (`Escape`) requests that a running job
//! stops. `S` saves figures and data, and `L` switches between **Fit all** and **Larger plots**. A text field with the focus
//! receives letter keys first. The status field shows the outcome, the progress of a running job, and a
//! **History** of earlier messages; the application opens no dialogs. A save never overwrites a file.
//!
//! Reading the plots: valid designs are filled dots, physically infeasible designs rings, and rejected evaluations
//! crosses. Each violated requirement has its own color and open shape (cross, plus, triangle, square, diamond).
//! A bad sample shows one performance marker: by default the requirement with the largest normalized deficit.
//! A physically infeasible sample that also violates a requirement counts in two classes. A click on a legend class
//! hides its markers; a class row under the pointer emphasizes that class in every plot, and `Ctrl+click` keeps
//! the emphasis. The bar icon of a tile opens a table of its classes, and the corner icon enlarges it.
//!
//! Two boxes: a black casing shows the box that produced the shown samples, and the blue box is the current box.
//! Drag a blue line or a slider handle to move a bound. Edits do not evaluate the model, so the two boxes separate
//! until **Update Plot**. A bound outside its interval moves to the nearest end (`Input adjusted`). Rejected text
//! returns to the accepted value and marks the field. **Undo** (`Ctrl+Z`) and **Redo** (`Ctrl+Y`) step through
//! bound edits and optimizations without evaluating a model.
//!
//! Selection: open **Values from Plot** and click a projection, or `Ctrl+click` on another tab. The nearest sample
//! is selected; a hollow diamond marks the same design in the other projections, which did not evaluate it.
//! Selection needs samples that describe the current inputs.
//!
//! While a job runs, the input fields are locked, and the display controls still apply. A display change never
//! changes a sample, a label, or a count. `monitor` is a one-based monitor ordinal; the launcher orders monitors by
//! primary status and desktop position, and uses the last monitor when the ordinal is too large. The desktop
//! manager can override the placement.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    EvaluatorRegistry, INFEASIBLE_COLOR, JobKind, JobResult, Projection, ProjectionResult,
    REJECTED_COLOR, Result, SampleLayer, VALID_COLOR, XRayConfig, XRayError, XRaySession,
    XRayWorker,
};
use designopt_core::parallel::{WorkerCount, map_ordered};
use designopt_sso::SsoTerminationReason;
pub use eframe::egui;
use egui::{
    Align, Color32, FontId, Id, Key, KeyboardShortcut, Modifiers, Pos2, Rect, RichText, Sense,
    Shape, Stroke, TextFormat, TextStyle, TextureId, Vec2,
    epaint::{
        ClippedShape, Mesh, Primitive, TextShape,
        tessellator::{TessellationOptions, Tessellator},
    },
    text::LayoutJob,
};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::JoinHandle,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Smallest projection tile, in GUI points. A narrower window uses fewer columns.
const MINIMUM_TILE_WIDTH: f32 = 220.0;
/// Space around each square projection, in GUI points. It holds the tile icons, tick labels, and axis labels.
const MARGIN_LEFT: f32 = 58.0;
const MARGIN_RIGHT: f32 = 14.0;
const MARGIN_BOTTOM: f32 = 46.0;
const MARGIN_TOP: f32 = 26.0;
/// A bound line accepts a press at this distance, in GUI points.
const GRAB_DISTANCE: f32 = 6.0;
/// Horizontal space at each end of a range-slider track, in GUI points.
const SLIDER_MARGIN: f32 = 20.0;
/// Shortest time between two freshness comparisons while inputs change, in seconds.
const FRESHNESS_INTERVAL: f64 = 0.1;
/// Time between two freshness comparisons while nothing changes, in seconds.
const FRESHNESS_IDLE_INTERVAL: f64 = 0.5;
const FIELD_HEIGHT: f32 = 26.0;
/// Height of the command row and of its buttons, in GUI points.
const COMMAND_ROW_HEIGHT: f32 = 60.0;
const COMMAND_HEIGHT: f32 = 32.0;
/// Width of the sample-count control at the right end of the command row, in GUI points.
const SAMPLE_COUNT_WIDTH: f32 = 250.0;
/// Largest width of the status field, in GUI points. The freshness notice receives the remaining width.
const STATUS_MAXIMUM_WIDTH: f32 = 780.0;
/// Space inside a text field, in GUI points. A field grows by this space beyond its text width.
const FIELD_MARGIN: i8 = 5;
/// Space inside a group frame, in GUI points. Column headers above the frames use the same offset.
const GROUP_MARGIN: i8 = 8;
/// Largest and smallest font size of a numeric field, in GUI points.
const FIELD_FONT_SIZE: f32 = 13.5;
const FIELD_MINIMUM_FONT_SIZE: f32 = 8.0;
/// Advance width of one monospace character, as a fraction of the font size (Hack: 1233/2048 em).
const MONOSPACE_ADVANCE: f32 = 0.61;
/// Height of the line below the plot header: an interaction hint, or a banner about the samples.
const NOTICE_HEIGHT: f32 = 30.0;
/// Width of the legend beside an enlarged projection, in GUI points.
const FOCUS_LEGEND_WIDTH: f32 = 400.0;
/// Largest samples per projection with an automatic white outline on good dots. The outline
/// adds a white disk or stroke to every dot, so it stays off for large sample counts.
const AUTOMATIC_OUTLINE_SAMPLES: usize = 5000;
/// Smallest number of samples in the changed meshes of one frame that the mesh threads build.
/// A smaller rebuild takes less time than the start of the threads, so the window thread builds it.
const PARALLEL_MESH_SAMPLES: usize = 4000;
/// Marker size and opacity of the Dense markers preset.
const DENSE_MARKER_SCALE: f32 = 0.7;
const DENSE_MARKER_OPACITY: f32 = 0.55;
/// Width of the fixed legend column beside a scrolled grid of larger plots, in GUI points.
const LEGEND_COLUMN_WIDTH: f32 = 380.0;
/// Number of earlier status messages that the history keeps.
const STATUS_HISTORY_LENGTH: usize = 20;
const TEXT_COLOR: Color32 = Color32::from_gray(25);
const WEAK_TEXT_COLOR: Color32 = Color32::from_gray(90);
const ERROR_COLOR: Color32 = Color32::from_rgb(185, 20, 20);
const WARNING_COLOR: Color32 = Color32::from_rgb(166, 72, 0);
const SUCCESS_COLOR: Color32 = Color32::from_rgb(21, 120, 55);
/// Color of the current solution box: the box fields, the slider range, and the plot box.
const BOX_COLOR: Color32 = Color32::from_rgb(29, 78, 216);
const BOX_TINT: Color32 = Color32::from_rgb(226, 234, 252);
/// Translucent fill inside the current box. It lies under the samples, so it hides no marker.
const BOX_FILL: Color32 = Color32::from_rgba_premultiplied(6, 17, 48, 22);
const PLOT_FRAME_COLOR: Color32 = Color32::from_gray(190);
const WARNING_FILL: Color32 = Color32::from_rgb(255, 244, 222);
const ERROR_FILL: Color32 = Color32::from_rgb(253, 234, 234);

/// The paint counts of one offscreen frame of [`XRayApp::render_headless`].
///
/// Tessellation checks the complete egui paint commands without a display.
#[derive(Debug, Clone)]
pub struct HeadlessRenderSummary {
    /// The egui shapes that the frame painted.
    pub shapes: usize,
    /// The clipped primitives that tessellation produced from the shapes.
    pub primitives: usize,
    /// The projection panels that the frame drew.
    pub displayed_panels: usize,
    /// The samples of the drawn panels.
    pub displayed_samples: usize,
    /// The column count of the projection grid.
    pub displayed_columns: usize,
}

/// One monitor in physical desktop pixels, independent of the GUI point scale.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorGeometry {
    /// The name that the operating system reports.
    pub name: String,
    /// The top-left corner `[x, y]` on the desktop.
    pub origin: [f32; 2],
    /// The width and height. Both must be finite and positive.
    pub size: [f32; 2],
    /// The monitor is the primary monitor.
    pub is_primary: bool,
}

/// The monitor that a window opens on and the physical desktop position of its top-left corner.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorPlacement {
    /// The one-based ordinal that the caller asked for.
    pub requested_monitor: usize,
    /// The one-based ordinal of the chosen monitor: the requested one, or the last one when the request is too
    /// large.
    pub selected_monitor: usize,
    /// The name of the chosen monitor.
    pub monitor_name: String,
    /// The window position, inset from the monitor origin by 5 % of each side, at most 64 pixels.
    pub physical_position: [f32; 2],
}

/// Choose the monitor of a one-based ordinal in an ordered monitor list.
///
/// An ordinal larger than the list selects the last monitor. The function accesses no display or window.
///
/// # Errors
///
/// `InvalidInput` for an empty list, an ordinal of zero, or a monitor origin or size that is not finite, or a
/// size that is not positive.
pub fn plan_monitor_placement(
    monitors: &[MonitorGeometry],
    requested_monitor: usize,
) -> Result<MonitorPlacement> {
    if requested_monitor == 0
        || monitors.is_empty()
        || monitors.iter().any(|m| {
            m.origin.iter().chain(&m.size).any(|v| !v.is_finite())
                || m.size.iter().any(|&v| v <= 0.0)
        })
    {
        return Err(XRayError::InvalidInput(
            "monitor placement requires a one-based ordinal and finite positive monitor geometry"
                .into(),
        ));
    }
    let selected_monitor = requested_monitor.min(monitors.len());
    let monitor = &monitors[selected_monitor - 1];
    Ok(MonitorPlacement {
        requested_monitor,
        selected_monitor,
        monitor_name: monitor.name.clone(),
        physical_position: [
            monitor.origin[0] + (monitor.size[0] * 0.05).min(64.0),
            monitor.origin[1] + (monitor.size[1] * 0.05).min(64.0),
        ],
    })
}

/// Column count and tile side of the projection grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridLayout {
    /// The number of tile columns, at least one.
    pub columns: usize,
    /// The side of one square tile, in GUI points.
    pub tile: f32,
}

/// Choose the column count and tile side of the projection grid without dropping tiles or samples.
///
/// `tile_count` includes the legend tile. The grid uses at most `requested_columns` columns.
/// When every tile fits in `available` (GUI points) with a side of at least 220 GUI points, the grid
/// uses the column count that gives the largest tiles, so no scrolling is necessary. Otherwise the
/// tiles fill the width with as many columns as stay usable, and the grid scrolls. Return at least
/// one column. Larger tiles show the same samples with less overlap; a scrolled grid shows fewer
/// tiles at a time.
///
/// # Errors
///
/// `InvalidInput` when a side of `available` is not finite and positive, or when `requested_columns`
/// or `tile_count` is zero.
pub fn projection_grid(
    available: Vec2,
    requested_columns: usize,
    tile_count: usize,
) -> Result<GridLayout> {
    let [width, height] = [available.x, available.y];
    if !width.is_finite()
        || width <= 0.0
        || !height.is_finite()
        || height <= 0.0
        || requested_columns == 0
        || tile_count == 0
    {
        return Err(XRayError::InvalidInput(
            "projection layout requires positive width, height, columns, and tile count".into(),
        ));
    }
    let mut best = GridLayout {
        columns: 1,
        tile: 0.0,
    };
    for columns in 1..=requested_columns.min(tile_count) {
        let rows = tile_count.div_ceil(columns);
        let tile = (width / columns as f32).min(height / rows as f32).floor();
        if tile >= best.tile {
            best = GridLayout { columns, tile };
        }
    }
    if best.tile >= MINIMUM_TILE_WIDTH {
        return Ok(best);
    }
    let columns = requested_columns
        .min(tile_count)
        .min((width / MINIMUM_TILE_WIDTH).floor().max(1.0) as usize);
    Ok(GridLayout {
        columns,
        tile: (width / columns as f32).floor(),
    })
}

/// Return a grid with exactly `columns` columns for `tile_count` tiles in `available`.
/// The tiles are as large as the width and the height allow. Below the minimum tile width they
/// take the whole width instead, and the grid scrolls. The matrix view uses this grid, because
/// each of its rows must hold one design variable on the vertical axis of every plot.
fn exact_grid(available: Vec2, columns: usize, tile_count: usize) -> GridLayout {
    let columns = columns.max(1);
    let rows = tile_count.div_ceil(columns).max(1);
    let width = (available.x / columns as f32).floor();
    let fitting = width.min((available.y / rows as f32).floor());
    GridLayout {
        columns,
        tile: if fitting >= MINIMUM_TILE_WIDTH {
            fitting
        } else {
            width
        }
        .max(1.0),
    }
}

/// Move one handle of a range slider and return the new ordered interval.
/// The limits stay fixed, so moving one handle cannot move the other handle on the track.
/// `value` outside the limits moves the handle to the limit. A handle stops at the other handle.
pub fn move_range_handle(
    limits: [f64; 2],
    values: [f64; 2],
    upper_handle: bool,
    value: f64,
) -> [f64; 2] {
    let value = value.clamp(limits[0], limits[1]);
    if upper_handle {
        [values[0], value.max(values[0])]
    } else {
        [value.min(values[1]), values[1]]
    }
}

/// Return the shortest text that converts back to exactly the same number.
///
/// The text is the shortest round-trip format of Rust without a trailing `.0`, so a bound is never rounded.
/// Infinite values read `Inf` and `-Inf`; NaN reads `NaN`.
pub fn exact_text(value: f64) -> String {
    if value.is_infinite() {
        return if value > 0.0 { "Inf" } else { "-Inf" }.into();
    }
    let text = format!("{value:?}");
    text.strip_suffix(".0").map_or(text.clone(), str::to_owned)
}

/// Tick positions of one axis with their labels and an optional shared power of ten.
#[derive(Debug, Clone, PartialEq)]
pub struct AxisTicks {
    /// Tick positions in the data units of the axis.
    pub values: Vec<f64>,
    /// One label per tick, in the data units divided by `10^exponent`.
    pub labels: Vec<String>,
    /// Shared power of ten of the labels. Zero means that the labels hold the data values.
    pub exponent: i32,
}

/// Return the distance between ticks for a finite positive `range`: 1, 2, or 5 times a power of ten.
fn tick_step(range: f64, maximum_ticks: usize) -> f64 {
    let rough = range / maximum_ticks.max(1) as f64;
    let power = 10_f64.powf(rough.log10().floor());
    let scaled = rough / power;
    let factor = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .find(|factor| *factor >= scaled - 1e-9)
        .unwrap_or(10.0);
    factor * power
}

/// Return the tick values inside `[lower, upper]`, at most about `maximum_ticks + 1` of them.
/// Rounding can place a tick at a limit just outside the interval, so a small margin keeps it.
fn tick_values(lower: f64, upper: f64, maximum_ticks: usize) -> (Vec<f64>, f64) {
    let range = upper - lower;
    if !range.is_finite() || range <= 0.0 {
        return (Vec::new(), 1.0);
    }
    let step = tick_step(range, maximum_ticks);
    if !step.is_finite() || step <= 0.0 {
        return (Vec::new(), 1.0);
    }
    let margin = 1e-9 * range;
    let first = (lower / step).ceil() as i64;
    // The step is at least range / maximum_ticks, so this count covers the whole interval.
    let count = maximum_ticks.max(1) as i64 + 2;
    let mut values = Vec::new();
    for index in first..first.saturating_add(count) {
        let value = (index as f64) * step;
        if !value.is_finite() || value > upper + margin {
            break;
        }
        if value >= lower - margin {
            values.push(if value.abs() < margin { 0.0 } else { value });
        }
    }
    (values, step)
}

/// Plan at most about `maximum_ticks + 1` ticks of one axis over a finite interval with `lower < upper`.
///
/// The tick step is 1, 2, or 5 times a power of ten. When the largest bound magnitude is at least `1e4` or
/// below `1e-3`, the labels share one power of ten, so they stay short. The plots and the range sliders use
/// the same ticks, so one quantity reads the same in both.
pub fn axis_ticks(lower: f64, upper: f64, maximum_ticks: usize) -> AxisTicks {
    let (values, step) = tick_values(lower, upper, maximum_ticks);
    let largest = lower.abs().max(upper.abs());
    let exponent = if largest >= 1e4 || (largest > 0.0 && largest < 1e-3) {
        largest.log10().floor() as i32
    } else {
        0
    };
    let scale = 10_f64.powi(exponent);
    // A step of 1, 2, or 5 times 10^k needs exactly -k decimals.
    let decimals = (-(step / scale).log10().floor()).clamp(0.0, 12.0) as usize;
    let labels = values
        .iter()
        .map(|value| format!("{:.*}", decimals, value / scale))
        .collect();
    AxisTicks {
        values,
        labels,
        exponent,
    }
}

/// Vertical position of one part of a label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    /// On the base line.
    Normal,
    /// Lowered: after `_`, or the index digits of a word such as `v0`.
    Subscript,
    /// Raised, after `^`.
    Superscript,
}

/// Split a label at TeX-style subscript and superscript marks, such as `d_{1c}` or `m/s^2`.
/// A mark applies to a braced group or to one letter or digit that ends its word. A name such as
/// `energy_balance` therefore stays literal, because its underscore is a word separator. Any other
/// use of a mark keeps the whole text literal, so a label never loses a character. Two scripts of
/// one kind on one base, as in `a_b_c`, also stay literal, because the marks then separate words.
///
/// A label whose first word is one letter and one or two digits, such as `v0 [m/s]` or `x12`, shows
/// the digits as a subscript index, as engineers write v₀. The word must end the text or precede a
/// space or `[`, so a unit such as `[m2]` and a word such as `x10y` stay literal.
pub fn label_parts(text: &str) -> Vec<(String, Script)> {
    let characters: Vec<char> = text.chars().collect();
    let digits = characters
        .iter()
        .skip(1)
        .take_while(|c| c.is_ascii_digit())
        .count();
    let ends = characters
        .get(1 + digits)
        .is_none_or(|c| *c == ' ' || *c == '[');
    if characters.first().is_some_and(char::is_ascii_alphabetic)
        && (1..=2).contains(&digits)
        && ends
    {
        let index: String = characters[1..1 + digits].iter().collect();
        let rest: String = characters[1 + digits..].iter().collect();
        let mut parts = vec![
            (characters[0].to_string(), Script::Normal),
            (index, Script::Subscript),
        ];
        let tail = marked_label_parts(&rest);
        if !rest.is_empty() {
            parts.extend(tail);
        }
        return parts;
    }
    marked_label_parts(text)
}

/// Split a label at its TeX-style marks only; see `label_parts`.
fn marked_label_parts(text: &str) -> Vec<(String, Script)> {
    let literal = || vec![(text.to_owned(), Script::Normal)];
    let characters: Vec<char> = text.chars().collect();
    let mut parts: Vec<(String, Script)> = Vec::new();
    let mut plain = String::new();
    let mut used_scripts: Vec<Script> = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        let mark = characters[index];
        if mark != '_' && mark != '^' {
            plain.push(mark);
            index += 1;
            continue;
        }
        let script = if mark == '_' {
            Script::Subscript
        } else {
            Script::Superscript
        };
        let (content, next) = if characters.get(index + 1) == Some(&'{') {
            let Some(length) = characters[index + 2..].iter().position(|c| *c == '}') else {
                return literal();
            };
            let content: String = characters[index + 2..index + 2 + length].iter().collect();
            (content, index + 3 + length)
        } else {
            let Some(next) = characters.get(index + 1).filter(|c| c.is_alphanumeric()) else {
                return literal();
            };
            if characters
                .get(index + 2)
                .is_some_and(|c| c.is_alphanumeric())
            {
                return literal();
            }
            (next.to_string(), index + 2)
        };
        if plain.is_empty() && (parts.is_empty() || used_scripts.contains(&script)) {
            return literal();
        }
        if !plain.is_empty() {
            parts.push((std::mem::take(&mut plain), Script::Normal));
            used_scripts.clear();
        }
        parts.push((content, script));
        used_scripts.push(script);
        index = next;
    }
    if !plain.is_empty() {
        parts.push((plain, Script::Normal));
    }
    parts
}

/// Return the Unicode superscript form of a text of digits, such as `²` for `2`, or `None`.
/// The default proportional font holds these digit glyphs, and they sit at the right height.
fn superscript_digits(text: &str) -> Option<String> {
    const DIGITS: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    text.chars()
        .map(|c| c.to_digit(10).map(|d| DIGITS[d as usize]))
        .collect()
}

/// Append a label with subscripts and superscripts to a text layout.
/// A superscript of digits uses the Unicode superscript digits. A smaller raised font would sit at
/// the top of the whole row, which places it above the unit brackets.
fn append_label(job: &mut LayoutJob, text: &str, size: f32, color: Color32) {
    for (part, script) in label_parts(text) {
        let (part, font_size, valign) = match script {
            Script::Normal => (part, size, Align::BOTTOM),
            Script::Subscript => (part, size * 0.72, Align::BOTTOM),
            Script::Superscript => match superscript_digits(&part) {
                Some(digits) => (digits, size, Align::BOTTOM),
                None => (part, size * 0.72, Align::TOP),
            },
        };
        job.append(
            &part,
            0.0,
            TextFormat {
                font_id: FontId::proportional(font_size),
                color,
                valign,
                ..Default::default()
            },
        );
    }
}

/// Build a text layout with subscripts and superscripts from a label.
/// Every tab, the legend, and the plots use this layout, so a name has one form everywhere.
fn label_layout(text: &str, size: f32, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    append_label(&mut job, text, size, color);
    job
}

/// Append plain text to a text layout.
fn append_text(job: &mut LayoutJob, text: &str, size: f32, color: Color32) {
    job.append(
        text,
        0.0,
        TextFormat {
            font_id: FontId::proportional(size),
            color,
            valign: Align::BOTTOM,
            ..Default::default()
        },
    );
}

/// Return `name [unit]`, or only the name when the unit is empty.
fn with_unit(name: &str, unit: &str) -> String {
    if unit.is_empty() {
        name.to_owned()
    } else {
        format!("{name} [{unit}]")
    }
}

/// Return the display name of a record, or its name when the display name is empty.
fn shown_name<'a>(display_name: &'a str, name: &'a str) -> &'a str {
    if display_name.is_empty() {
        name
    } else {
        display_name
    }
}

/// Tab of the left panel. The first five tabs show the study inputs and results. Settings holds the extra native options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tab {
    /// Design Variables: the design-space and box bounds.
    DesignVariable,
    /// System Parameters: the model summary and its constant parameters.
    SystemParameters,
    /// Quantities of Interest: the requirements, their limits, and their colors.
    QuantitiesOfInterest,
    /// Values from Plot: the selected sample.
    ValuesFromPlot,
    /// Post-processing: the optimization result and the saves.
    PostProcessing,
    /// Settings: the model, the sampler, the limits, and the projection pairs.
    Settings,
}

/// One edit from a control. Every edit validates before it changes the domain, and none evaluates the model.
///
/// `variable`, `parameter`, and `quantity` are zero-based indices. `upper` selects the upper bound or limit.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// Text of one solution-box bound.
    BoxBound {
        variable: usize,
        upper: bool,
        text: String,
    },
    /// Text of one design-space bound.
    SpaceBound {
        variable: usize,
        upper: bool,
        text: String,
    },
    /// Both solution-box bounds from one range slider.
    BoxInterval {
        variable: usize,
        lower: f64,
        upper: f64,
    },
    /// Text of one constant parameter.
    Parameter { parameter: usize, text: String },
    /// Text of one quantity limit. `physical` selects a physical feasibility quantity.
    Limit {
        physical: bool,
        quantity: usize,
        upper: bool,
        text: String,
    },
    /// Activation of one performance quantity.
    Active { quantity: usize, active: bool },
    /// Violation color of one quantity. A color changes the display only.
    Color {
        physical: bool,
        quantity: usize,
        color: [u8; 3],
    },
    /// Text of the samples per projection.
    Samples(String),
    /// Maximum plots per row of the projection grid. A column count changes the display only.
    PlotsPerRow(usize),
}

impl Edit {
    /// Return this edit with the finished text of its field.
    fn with_text(mut self, finished: String) -> Self {
        match &mut self {
            Self::BoxBound { text, .. }
            | Self::SpaceBound { text, .. }
            | Self::Parameter { text, .. }
            | Self::Limit { text, .. }
            | Self::Samples(text) => *text = finished,
            Self::BoxInterval { .. }
            | Self::Active { .. }
            | Self::Color { .. }
            | Self::PlotsPerRow(_) => {}
        }
        self
    }
}

/// Return the widget identity of the field that produces `target`. The text of `target` is ignored.
fn field_id(target: &Edit) -> Id {
    Id::new((
        "xray-field",
        format!("{:?}", target.clone().with_text(String::new())),
    ))
}

/// A field whose last text the domain rejected, and the reason in short form.
struct RejectedField {
    id: Id,
    note: String,
}

/// The one text field being edited, the edits of fields that the user finished in this frame, and
/// the field whose last text the domain rejected.
#[derive(Default)]
struct FieldEdits {
    pending: Option<PendingField>,
    finished: Vec<Edit>,
    /// A rejected field keeps a red frame and a note until it is edited again, so the error has a location.
    rejected: Option<RejectedField>,
}

impl FieldEdits {
    /// Return the note of the rejected field when it is one of `ids`.
    fn rejected_note(&self, ids: &[Id]) -> Option<&str> {
        self.rejected
            .as_ref()
            .filter(|rejected| ids.contains(&rejected.id))
            .map(|rejected| rejected.note.as_str())
    }
}

/// The unfinished text of one field and the edit that this text becomes.
struct PendingField {
    id: Id,
    text: String,
    target: Edit,
}

/// Visual role of a numeric field.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FieldRole {
    /// An ordinary value, such as a design-space bound, a parameter, or a requirement limit.
    Plain,
    /// A solution-box bound, in this color of the current box (see `field_box_color`).
    Box(Color32),
}

/// Severity of the status text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Severity {
    Normal,
    Warning,
    Error,
}

/// One earlier status message, its severity, and the GUI time when it appeared, in seconds.
struct StatusEntry {
    text: String,
    severity: Severity,
    time: f64,
}

/// One solution bound that the pointer is moving, or would move if pressed.
/// The line keeps its distance to the pointer from the press, so a grab never makes the line jump.
#[derive(Clone, Copy, PartialEq)]
struct DragFace {
    /// Index of the projection whose line the press grabbed.
    projection: usize,
    /// Design variable of the bound.
    coordinate: usize,
    /// True for the upper bound, false for the lower bound.
    upper: bool,
    /// Line position minus pointer position at the press, in GUI points along the dragged axis.
    offset: f32,
    /// Pointer position at the press, in GUI points.
    origin: Pos2,
    /// Plot area that the last conversion of the pointer used, in GUI points. A frame that draws
    /// the plot in another area asks for one more frame, so the line returns under the pointer.
    plot: Rect,
    /// True after the pointer first leaves `origin`. Until then, the bound keeps its value, so a
    /// press and release without a move changes nothing.
    moved: bool,
}

/// Marker shape of a sample class. The first seven shapes are the native classes; the last three exist only for the
/// Matplotlib marker codes `v`, `X`, and `P` of the plot style options.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Marker {
    Dot,
    Cross,
    Ring,
    Plus,
    Triangle,
    Square,
    Diamond,
    TriangleDown,
    FilledCross,
    FilledPlus,
}

impl Marker {
    /// Return the shape that draws a Matplotlib marker code.
    fn of_code(code: crate::MarkerCode) -> Self {
        match code {
            crate::MarkerCode::Circle => Self::Dot,
            crate::MarkerCode::Square => Self::Square,
            crate::MarkerCode::TriangleUp => Self::Triangle,
            crate::MarkerCode::TriangleDown => Self::TriangleDown,
            crate::MarkerCode::Diamond => Self::Diamond,
            crate::MarkerCode::Cross => Self::Cross,
            crate::MarkerCode::Plus => Self::Plus,
            crate::MarkerCode::FilledCross => Self::FilledCross,
            crate::MarkerCode::FilledPlus => Self::FilledPlus,
        }
    }

    /// Return the extent of the shape at marker scale 1, in GUI points: the diameter of a circle, the side of a
    /// square, or the tip-to-tip size of the other shapes. The `s` key of a plot style sets this extent.
    fn native_extent(self) -> f32 {
        match self {
            Self::Dot | Self::FilledCross | Self::FilledPlus => 5.6,
            Self::Ring => 6.0,
            Self::Cross | Self::Square => 5.2,
            Self::Plus => 6.5,
            Self::Triangle | Self::TriangleDown => 5.72,
            Self::Diamond => 6.76,
        }
    }

    /// Return the native edge width of the shape at marker scale 1, in GUI points.
    fn native_edge_width(self) -> f32 {
        match self {
            Self::Dot | Self::Ring => 1.0,
            _ => 1.1,
        }
    }
}

/// How the markers of one sample class look: the shape, its size, and its two paints.
///
/// The native classes have one look each, set by `MarkerLook::native`. The plot style options of the workbook
/// (`plot_options_valid`, `plot_options_bad`, `plot_options_physically_infeasible`) replace one value for each key
/// that they set (see `MarkerLook::styled`). The legend and the class tables draw their swatches with the look of
/// the plots, so a key always shows the marker that the plots draw.
#[derive(Clone, Copy, PartialEq)]
struct MarkerLook {
    marker: Marker,
    /// Factor on the native size of `marker`. The `s` key sets it; the native size is 1.
    size: f32,
    /// Fill color, or `None` for no fill.
    fill: Option<Color32>,
    /// Edge or stroke color, or `None` for no edge.
    edge: Option<Color32>,
    /// Edge width in GUI points at marker scale 1, or `None` for the native width of `marker`.
    edge_width: Option<f32>,
}

impl MarkerLook {
    /// Return the native look of `marker` in `color`: a filled dot, or the outline of every other shape.
    fn native(marker: Marker, color: Color32) -> Self {
        let filled = marker == Marker::Dot;
        Self {
            marker,
            size: 1.0,
            fill: filled.then_some(color),
            edge: (!filled).then_some(color),
            edge_width: None,
        }
    }

    /// Return the look of a class whose native look is `marker` in `color`, with each set key of `style` replacing
    /// its native value.
    ///
    /// `marker` replaces the shape and `s` the size (extent `sqrt(s) * 4/3` GUI points, because a Matplotlib point is
    /// 1/72 inch and a GUI point 1/96 inch). `facecolors` and `edgecolors` replace the fill and the edge, and
    /// `none` removes them. `linewidths` sets the edge width, also times 4/3. `alpha` multiplies both paints.
    /// The thin strokes `x` and `+` have no fill: their stroke is `edgecolors`, else `facecolors`, else `color`.
    /// An empty `style` gives the native look.
    fn styled(marker: Marker, color: Color32, style: &crate::MarkerStyleOptions) -> Self {
        let native = Self::native(marker, color);
        let marker = style.marker.map_or(marker, Marker::of_code);
        let paint = |value: crate::PaintColor| match value {
            crate::PaintColor::None => None,
            crate::PaintColor::Rgb([r, g, b]) => Some(Color32::from_rgb(r, g, b)),
        };
        let (fill, edge) = if matches!(marker, Marker::Cross | Marker::Plus) {
            let stroke = match (style.edgecolors, style.facecolors) {
                (Some(edge), _) => paint(edge),
                (None, Some(face)) => paint(face),
                (None, None) => Some(color),
            };
            (None, stroke)
        } else {
            (
                style.facecolors.map_or(native.fill, paint),
                style.edgecolors.map_or(native.edge, paint),
            )
        };
        let opacity = style.alpha.map_or(1.0, |alpha| alpha as f32);
        Self {
            marker,
            size: style.s.map_or(1.0, |area| {
                area.sqrt() as f32 * 4.0 / 3.0 / marker.native_extent()
            }),
            fill: fill.map(|color| color.gamma_multiply(opacity)),
            edge: edge.map(|color| color.gamma_multiply(opacity)),
            edge_width: style.linewidths.map(|width| width as f32 * 4.0 / 3.0),
        }
    }

    /// Return this look with both paints faded by `factor`, the Display opacity or the dimming of a hidden class.
    fn faded(self, factor: f32) -> Self {
        Self {
            fill: self.fill.map(|color| color.gamma_multiply(factor)),
            edge: self.edge.map(|color| color.gamma_multiply(factor)),
            ..self
        }
    }
}

/// The marker look of every sample class of one display configuration.
#[derive(Clone, PartialEq)]
struct ClassLooks {
    valid: MarkerLook,
    infeasible: MarkerLook,
    rejected: MarkerLook,
    /// One look per performance quantity: its shape and violation color.
    violated: Vec<MarkerLook>,
    /// The common bad class of the marker criterion `None`: a diamond in the shared bad color.
    bad: MarkerLook,
    /// Whether every bad sample shows the common bad class (marker criterion `None`).
    common_bad: bool,
    /// Whether the valid class keeps its native dots, which the cached meshes draw as atlas discs.
    native_valid: bool,
}

impl ClassLooks {
    /// Return the looks of the classes of `config` under its display options.
    fn new(config: &XRayConfig) -> Self {
        let display = &config.display;
        let rgb = |[r, g, b]: [u8; 3]| Color32::from_rgb(r, g, b);
        let bad = &display.plot_options_bad;
        Self {
            valid: MarkerLook::styled(Marker::Dot, rgb(VALID_COLOR), &display.plot_options_valid),
            infeasible: MarkerLook::styled(
                Marker::Ring,
                rgb(INFEASIBLE_COLOR),
                &display.plot_options_physically_infeasible,
            ),
            rejected: MarkerLook::styled(Marker::Cross, rgb(REJECTED_COLOR), bad),
            violated: config
                .quantities
                .iter()
                .enumerate()
                .map(|(index, q)| {
                    MarkerLook::styled(violation_marker(index), rgb(q.violation_color), bad)
                })
                .collect(),
            bad: MarkerLook::styled(
                Marker::Diamond,
                rgb(designopt_plotting::style::BAD_COLOR),
                bad,
            ),
            common_bad: config.marker_criterion.is_none(),
            native_valid: display.plot_options_valid == crate::MarkerStyleOptions::default(),
        }
    }
}

/// Return the color of the current box in the plots: `draggable_line_options.color`, else
/// `draggable_lines_color`, else the native blue. `draggable_line_options.alpha` sets its opacity.
fn plot_box_color(display: &crate::XRayDisplayOptions) -> Color32 {
    let line = &display.draggable_line_options;
    let color = line
        .color
        .or(display.draggable_lines_color)
        .map_or(BOX_COLOR, |[r, g, b]| Color32::from_rgb(r, g, b));
    color.gamma_multiply(line.alpha.map_or(1.0, |alpha| alpha as f32))
}

/// Return the color of the current box outside the plots (box fields and slider ranges): `draggable_lines_color`,
/// else the native blue. The other accent uses of the native blue, such as buttons and status text, keep it.
fn field_box_color(display: &crate::XRayDisplayOptions) -> Color32 {
    display
        .draggable_lines_color
        .map_or(BOX_COLOR, |[r, g, b]| Color32::from_rgb(r, g, b))
}

/// Return the shapes of one line through `points` in the style `code`, with `native` dash and gap lengths for an
/// unset style (`None` for a solid native line). `none` gives no shape. Matplotlib scales its dash patterns with the
/// line width, so the patterns here are the Matplotlib patterns in GUI points times the width in points.
fn styled_line(
    points: &[Pos2],
    stroke: Stroke,
    code: Option<crate::LineStyleCode>,
    native: Option<(f32, f32)>,
) -> Vec<Shape> {
    let unit = (stroke.width * 3.0 / 4.0).max(1.0) * 4.0 / 3.0;
    let (dashes, gaps): (Vec<f32>, Vec<f32>) = match code {
        Some(crate::LineStyleCode::None) => return Vec::new(),
        Some(crate::LineStyleCode::Solid) => return vec![Shape::line(points.to_vec(), stroke)],
        Some(crate::LineStyleCode::Dashed) => (vec![3.7 * unit], vec![1.6 * unit]),
        Some(crate::LineStyleCode::Dotted) => (vec![unit], vec![1.65 * unit]),
        Some(crate::LineStyleCode::DashDot) => {
            (vec![6.4 * unit, unit], vec![1.6 * unit, 1.6 * unit])
        }
        None => match native {
            Some((dash, gap)) => (vec![dash], vec![gap]),
            None => return vec![Shape::line(points.to_vec(), stroke)],
        },
    };
    Shape::dashed_line_with_offset(points, stroke, &dashes, &gaps, 0.0)
}

/// Display size and opacity of the sample markers. They change no sample, no label, and no count.
#[derive(Clone, Copy, PartialEq)]
struct MarkerStyle {
    /// Factor on the default marker size.
    scale: f32,
    /// Factor on the marker color alpha, from 0.15 to 1.
    opacity: f32,
    /// Good or valid dots carry a thin white outline, so dense dots stay separate. The outline
    /// adds triangles to every dot, so it costs drawing time with many samples.
    outline: bool,
    /// Each marker sits on a white disk, which separates the markers of an emphasized class from
    /// the faded samples below them.
    halo: bool,
}

/// One class of samples in the legend. A hidden class keeps its counts but draws no markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SampleClass {
    Valid,
    Infeasible,
    Rejected,
    /// Violation of the performance quantity with this index.
    Violated(usize),
    /// Every bad sample, in one common class, when the marker criterion is `None`.
    Bad,
    /// Not a class: the legend line that explains the plots on hover.
    Explanation,
}

/// One legend row: the first drawn entry of a sample class.
#[derive(Clone)]
struct LegendEntry {
    class: SampleClass,
    /// Name of the violated quantity, drawn before the label with its subscripts, or empty.
    name: String,
    label: String,
    /// The class color: the bar of the class tables uses it.
    color: Color32,
    /// The marker of the class, as the plots draw it.
    look: MarkerLook,
}

/// The identity of one retained projection result.
type EvidenceKey = (u64, u64, u64, u64);

/// The legend rows and valid-sample counts, and the evidence, colors, texts, and display options that they describe.
/// They come from one scan of all samples, which runs only when this evidence or its display changes.
struct LegendCache {
    evidence: EvidenceKey,
    colors: Vec<[u8; 3]>,
    texts: Vec<(String, String)>,
    /// The display options of the window, which set the marker looks of the entries.
    display: crate::XRayDisplayOptions,
    /// Whether the entries merge every bad sample into the common bad class.
    common_bad: bool,
    entries: Vec<LegendEntry>,
    /// Samples drawn as good or valid designs, per projection.
    valid_counts: Vec<usize>,
    /// Samples of each class per projection, at the index that `class_slot` returns.
    class_counts: Vec<Vec<usize>>,
}

/// How a class row emphasizes its class. The legend and the class tables use these words.
const CLASS_EMPHASIS: &str =
    "Point at or focus a class to emphasize it in the plots; Ctrl+click keeps the emphasis.";

/// Draw the class table of one projection: per legend class its marker, name, exact count,
/// share of all `total` samples, and a bar of that share in the class color. Return the class
/// whose row is under the pointer or has the focus, and the class of a Ctrl+click on a row.
/// `focus_first` gives the keyboard focus to the first class row, so a table opened from the
/// keyboard starts at its content.
///
/// The count of a class is the number of samples that the plot shows as that class. A bad sample
/// shows one performance-violation marker. A physically infeasible sample shows its ring and, when
/// it also violates a performance requirement or is rejected, that marker too, so it counts in two
/// classes and the counts can add up to more than `total`. Then a note says so. The share is a
/// display of the count; it rounds to one decimal.
fn class_table(
    ui: &mut egui::Ui,
    id: &str,
    entries: &[LegendEntry],
    counts: &[usize],
    total: usize,
    focus_first: bool,
) -> (Option<SampleClass>, Option<SampleClass>) {
    let mut focus_first = focus_first;
    let width = number_column_width(
        entries
            .iter()
            .filter_map(|entry| counts.get(class_slot(entry.class)?))
            .map(|count| count.to_string())
            .collect::<Vec<_>>()
            .iter()
            .map(String::as_str),
    );
    let mut pointed = None;
    let mut kept = None;
    egui::Grid::new(id)
        .num_columns(5)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            let heading = |ui: &mut egui::Ui, text: &str| {
                ui.label(RichText::new(text).size(13.0).color(Color32::from_gray(50)));
            };
            ui.label("");
            heading(ui, "Class");
            heading(ui, "Count");
            heading(ui, "Share");
            ui.label("");
            ui.end_row();
            for entry in entries {
                let Some(count) = class_slot(entry.class).and_then(|k| counts.get(k)) else {
                    continue;
                };
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                let mut shapes = Vec::new();
                push_marker(
                    &mut |shape| shapes.push(shape),
                    rect.center(),
                    entry.look,
                    1.3,
                );
                ui.painter().extend(shapes);
                let mut job = LayoutJob::default();
                if !entry.name.is_empty() {
                    append_label(&mut job, &entry.name, 14.0, TEXT_COLOR);
                    append_text(&mut job, ": ", 14.0, TEXT_COLOR);
                }
                append_text(&mut job, &entry.label, 14.0, TEXT_COLOR);
                let label = ui
                    .add(egui::Label::new(job).sense(Sense::click()))
                    .on_hover_text(CLASS_EMPHASIS);
                if std::mem::take(&mut focus_first) {
                    label.request_focus();
                }
                if label.hovered() || label.has_focus() {
                    pointed = Some(entry.class);
                }
                if label.clicked() && ui.input(|i| i.modifiers.command) {
                    kept = Some(entry.class);
                }
                number_cell(ui, &count.to_string(), width);
                let share = if total > 0 {
                    *count as f32 / total as f32
                } else {
                    0.0
                };
                ui.label(
                    RichText::new(format!("{:.1} %", 100.0 * share)).color(Color32::from_gray(70)),
                );
                // The bar takes the free width of the row, so close shares look different.
                let length = (ui.available_width() - 4.0).clamp(140.0, 220.0);
                let (bar, _) = ui.allocate_exact_size(Vec2::new(length, 10.0), Sense::hover());
                ui.painter().rect_filled(bar, 2.0, Color32::from_gray(232));
                ui.painter().rect_filled(
                    Rect::from_min_size(bar.min, Vec2::new(bar.width() * share, bar.height())),
                    2.0,
                    entry.color,
                );
                ui.end_row();
            }
        });
    let listed: usize = entries
        .iter()
        .filter_map(|entry| counts.get(class_slot(entry.class)?))
        .sum();
    if listed > total {
        ui.label(
            RichText::new("A physically infeasible sample also counts in its performance class, so the shares add up to more than 100 %.")
                .color(WEAK_TEXT_COLOR),
        );
    }
    (pointed, kept)
}

/// Return the index of `class` in the per-class counts of the legend cache: good or valid
/// designs, physically infeasible designs, rejected evaluations, the common bad class, and then one
/// index per requirement. The explanation row has no samples, so it has no index.
fn class_slot(class: SampleClass) -> Option<usize> {
    match class {
        SampleClass::Valid => Some(0),
        SampleClass::Infeasible => Some(1),
        SampleClass::Rejected => Some(2),
        SampleClass::Bad => Some(3),
        SampleClass::Violated(q) => Some(4 + q),
        SampleClass::Explanation => None,
    }
}

/// The display inputs of the sample meshes: the violation colors and the display options of the window.
#[derive(Clone, PartialEq)]
struct Appearance {
    colors: Vec<[u8; 3]>,
    display: crate::XRayDisplayOptions,
    /// Whether every bad sample shows the common bad class (marker criterion `None`).
    common_bad: bool,
}

/// The inputs that decide the pixels of one cached projection, except its screen position.
#[derive(Clone, PartialEq)]
struct PanelKey {
    evidence: EvidenceKey,
    size: [u32; 2],
    pixels_per_point: u32,
    appearance: Appearance,
    hidden: Vec<SampleClass>,
    /// Bit patterns of the marker scale and opacity, and the outline and halo flags.
    marker: [u32; 4],
    /// The atlas disc quads of the dots. Their texture coordinates change when the font atlas grows.
    discs: DotDiscs,
}

/// The quad that egui draws for a small filled circle: a square that shows a disc of the font
/// atlas. Egui calls such a disc a prerasterized disc.
#[derive(Clone, Copy, PartialEq)]
struct DiscQuad {
    /// Side of the square, in GUI points.
    side: f32,
    /// Texture coordinates of the disc in the font atlas.
    uv: Rect,
}

impl DiscQuad {
    /// Add this quad at `center` in `color` to `mesh`, as egui adds a prerasterized disc.
    fn add(self, mesh: &mut Mesh, center: Pos2, color: Color32) {
        mesh.add_rect_with_uv(
            Rect::from_center_size(center, Vec2::splat(self.side)),
            self.uv,
            color,
        );
    }
}

/// The atlas disc quads of the filled circles of one marker style, or `None` where egui draws a
/// circle of that radius as a polygon.
#[derive(Clone, Copy, PartialEq)]
struct DotDiscs {
    /// A good or valid dot.
    dot: Option<DiscQuad>,
    /// The white disk below an outlined dot. Only opaque outlined dots use it.
    outline: Option<DiscQuad>,
    /// The white disk below each marker of an emphasized class.
    halo: Option<DiscQuad>,
}

impl DotDiscs {
    /// Return the disc quads that `ctx` draws for the filled circles of `style`.
    ///
    /// Egui keeps prerasterized discs of up to 8 pixels radius in its font atlas, but its public
    /// interface does not give them. So this function asks egui to tessellate one white circle of
    /// each radius and keeps the quad that comes back. A dot of the cache is then this quad at the
    /// dot center, exactly as egui draws a single circle. A circle that egui draws as a polygon
    /// gives `None`.
    fn probe(ctx: &egui::Context, style: MarkerStyle, pixels_per_point: f32) -> Self {
        let disc = |radius: f32| probe_disc(ctx, radius, pixels_per_point);
        Self {
            dot: disc(2.8 * style.scale),
            outline: if style.outline && style.opacity >= 1.0 {
                disc(2.8 * style.scale + 0.7)
            } else {
                None
            },
            halo: if style.halo {
                disc(5.0 * style.scale)
            } else {
                None
            },
        }
    }
}

/// Return the quad of a prerasterized disc that `ctx` draws for a white filled circle of `radius`
/// points, or `None` when the tessellation gives anything else, for example a polygon.
fn probe_disc(ctx: &egui::Context, radius: f32, pixels_per_point: f32) -> Option<DiscQuad> {
    let circle = ClippedShape {
        clip_rect: Rect::EVERYTHING,
        shape: Shape::circle_filled(Pos2::ZERO, radius, Color32::WHITE),
    };
    let primitives = ctx.tessellate(vec![circle], pixels_per_point);
    let [primitive] = primitives.as_slice() else {
        return None;
    };
    let Primitive::Mesh(mesh) = &primitive.primitive else {
        return None;
    };
    if mesh.vertices.len() != 4
        || mesh.indices.len() != 6
        || mesh.texture_id != TextureId::default()
    {
        return None;
    }
    let positions: Vec<Pos2> = mesh.vertices.iter().map(|vertex| vertex.pos).collect();
    let uvs: Vec<Pos2> = mesh.vertices.iter().map(|vertex| vertex.uv).collect();
    Some(DiscQuad {
        side: Rect::from_points(&positions).width(),
        uv: Rect::from_points(&uvs),
    })
}

/// Sample markers and evidence lines of one projection, ready for the graphics card.
///
/// Egui repaints all shapes at each pointer event. Converting thousands of markers to triangles at
/// each frame would make hovering and dragging slow. The samples change only when evidence, the
/// plot size, a color, or the hidden classes change, so the triangles are kept and only moved when
/// the view scrolls.
struct PanelCache {
    key: PanelKey,
    origin: Pos2,
    mesh: Arc<Mesh>,
}

/// What the shown samples describe, compared with the current inputs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FreshnessState {
    /// No projection result exists.
    NoSamples,
    /// The declared inputs equal the producing inputs. `verifiable` is false when undeclared model
    /// state can differ, so equal declarations cannot prove equal responses.
    Unchanged { verifiable: bool },
    /// The inputs changed, so the shown samples are historical.
    Changed,
    /// The comparison failed.
    Unknown,
}

/// The shown notice about input changes, and when it was last compared.
struct Freshness {
    revision: u64,
    evidence: Option<EvidenceKey>,
    /// Identity and revision of the accepted optimization configuration, if an optimization result exists.
    optimization_evidence: Option<(u64, u64)>,
    time: f64,
    text: String,
    /// The state of the shown samples.
    state: FreshnessState,
    /// The state of the optimization evidence: `NoSamples` without an optimization result.
    optimization_state: FreshnessState,
}

impl Freshness {
    /// Return the inputs that this comparison saw, in the form of `XRayApp::freshness_key`.
    fn key(&self) -> (u64, Option<EvidenceKey>, Option<(u64, u64)>) {
        (self.revision, self.evidence, self.optimization_evidence)
    }
}

/// Return the freshness state of one configuration comparison, as the notice about input changes
/// names it: an error is `Unknown`, no producing inputs is `NoSamples`, changed inputs are `Changed`,
/// and equal inputs are `Unchanged`, verifiable when the provenance is verifiable.
fn freshness_state_of(status: &Result<crate::ConfigurationStatus>) -> FreshnessState {
    match status {
        Err(_) => FreshnessState::Unknown,
        Ok(status) if !status.producing_inputs_available => FreshnessState::NoSamples,
        Ok(status) if status.inputs_changed => FreshnessState::Changed,
        Ok(status) => FreshnessState::Unchanged {
            verifiable: status.provenance_verifiable,
        },
    }
}

/// The kind and planned size of the running job. Progress compares completed work with these totals.
struct RunningJob {
    kind: JobKind,
    pairs: usize,
    /// Planned model rows of a plot update. Zero for stored rows and for optimization.
    rows: usize,
    /// Largest iteration count of a model optimization. Zero when no limit applies.
    iterations: usize,
}

/// Design-space and box bounds of every variable: lower, box lower, box upper, and upper.
type Bounds = Vec<[f64; 4]>;

/// A bundle export that a separate thread writes, so the window keeps drawing frames.
///
/// The thread writes a `BundleEvidence` copy, so edits during the write do not change the files.
/// The thread is separate from the job worker, so a save and an update can run together.
/// Dropping the job waits for the write to end, so a closing window leaves no staging folder.
struct ExportJob {
    /// The folder that the save creates.
    folder: PathBuf,
    /// The outcome of `BundleEvidence::write`, sent once by the thread.
    receiver: Receiver<Result<Vec<PathBuf>>>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for ExportJob {
    /// Wait for the write thread to end. A finished thread ends at once.
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// One change of the plot order or the axes of one projection pair, at a list position.
#[derive(Clone, Copy)]
enum PairAction {
    Swap(usize),
    Up(usize),
    Down(usize),
}

/// One row or column of the pair matrix, whose name the user clicked.
#[derive(Clone, Copy)]
enum PairLine {
    Row(usize),
    Column(usize),
}

/// The path field that a file browser fills.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BrowseTarget {
    /// An existing workbook or session to open.
    Input,
    /// A new workbook file for the inputs.
    Workbook,
    /// The parent folder of saved results.
    SaveRoot,
    /// A new diagnostic archive file.
    Diagnostic,
}

/// A file browser inside the window. It needs no operating-system dialog and no extra dependency.
/// It reads one folder when it opens or changes folder, never at each frame.
struct FileBrowser {
    target: BrowseTarget,
    folder: PathBuf,
    /// Entry names and whether each entry is a folder: folders first, then accepted files, by name.
    entries: Vec<(String, bool)>,
    error: Option<String>,
    /// The new file name of a new-file target.
    file_name: String,
    /// The editable folder path. Enter opens the typed folder.
    location: String,
    /// Named starting folders: the working folder, the home folder, and the drives that exist.
    places: Vec<(String, PathBuf)>,
    /// The entry that the arrow keys selected, if any.
    cursor: Option<usize>,
    /// The selection changed in this frame, so the list scrolls to it once.
    scroll: bool,
    /// Letters typed for type-ahead selection, and the GUI time of the last one.
    typed: String,
    typed_time: f64,
}

impl FileBrowser {
    /// Open a browser in the folder of `start`, or in its parent when `start` names a file.
    /// A missing or relative path starts in the working folder.
    fn open(target: BrowseTarget, start: &str) -> Self {
        let path = std::path::absolute(start.trim()).unwrap_or_else(|_| PathBuf::from("."));
        let (folder, file_name) = if path.is_dir() {
            (path, String::new())
        } else {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let parent = path
                .parent()
                .filter(|parent| parent.is_dir())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
            (parent, name)
        };
        let mut places = Vec::new();
        if let Ok(working) = std::env::current_dir() {
            places.push(("Working folder".to_owned(), working));
        }
        if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
            places.push(("Home".to_owned(), PathBuf::from(home)));
        }
        if cfg!(windows) {
            for letter in 'A'..='Z' {
                let drive = PathBuf::from(format!("{letter}:\\"));
                if drive.is_dir() {
                    places.push((format!("{letter}:"), drive));
                }
            }
        }
        let mut browser = Self {
            target,
            folder: std::path::absolute(&folder).unwrap_or(folder),
            entries: Vec::new(),
            error: None,
            file_name,
            location: String::new(),
            places,
            cursor: None,
            scroll: false,
            typed: String::new(),
            typed_time: 0.0,
        };
        browser.read();
        browser
    }
    /// Read the entries of the current folder. An input target lists only workbooks and sessions;
    /// a folder target lists only folders.
    fn read(&mut self) {
        self.entries.clear();
        self.error = None;
        self.location = self.folder.display().to_string();
        let listing = match std::fs::read_dir(&self.folder) {
            Ok(listing) => listing,
            Err(error) => {
                self.error = Some(format!("This folder cannot be read: {error}"));
                return;
            }
        };
        for entry in listing.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let folder = entry.file_type().is_ok_and(|kind| kind.is_dir());
            let extension = Path::new(&name)
                .extension()
                .map(|x| x.to_string_lossy().to_ascii_lowercase());
            let accepted = folder
                || match self.target {
                    BrowseTarget::Input => {
                        matches!(extension.as_deref(), Some("xlsx" | "ods" | "json"))
                    }
                    BrowseTarget::Workbook => extension.as_deref() == Some("xlsx"),
                    BrowseTarget::Diagnostic => extension.as_deref() == Some("zip"),
                    BrowseTarget::SaveRoot => false,
                };
            if accepted {
                self.entries.push((name, folder));
            }
        }
        self.entries
            .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| natural_order(&a.0, &b.0)));
    }
}

/// Compare two names as a person reads them: runs of digits compare as numbers, so `run-9`
/// comes before `run-10`, and other characters compare without case. Equal names under this
/// order fall back to their exact text, so the order is total.
fn natural_order(a: &str, b: &str) -> std::cmp::Ordering {
    let (mut x, mut y) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (x.peek().copied(), y.peek().copied()) {
            (None, None) => return a.cmp(b),
            (None, Some(_)) => return std::cmp::Ordering::Less,
            (Some(_), None) => return std::cmp::Ordering::Greater,
            (Some(p), Some(q)) if p.is_ascii_digit() && q.is_ascii_digit() => {
                let run = |it: &mut std::iter::Peekable<std::str::Chars<'_>>| {
                    let mut digits = String::new();
                    while let Some(c) = it.peek().copied().filter(char::is_ascii_digit) {
                        digits.push(c);
                        it.next();
                    }
                    digits
                };
                let (m, n) = (run(&mut x), run(&mut y));
                let (m, n) = (m.trim_start_matches('0'), n.trim_start_matches('0'));
                let order = m.len().cmp(&n.len()).then_with(|| m.cmp(n));
                if order != std::cmp::Ordering::Equal {
                    return order;
                }
            }
            (Some(p), Some(q)) => {
                let order = p.to_lowercase().cmp(q.to_lowercase());
                if order != std::cmp::Ordering::Equal {
                    return order;
                }
                x.next();
                y.next();
            }
        }
    }
}

/// What the box lines of the plots can do now. The legend states it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LineState {
    Draggable,
    LockedForInspection,
    LockedForJob,
}

/// The state of the native window: the session, the model worker, and the display choices.
///
/// One worker owns the model jobs. Drawing reads retained evidence and never evaluates the model.
pub struct XRayApp {
    /// The session that holds the live domain and the committed evidence.
    pub session: XRaySession,
    registry: EvaluatorRegistry,
    worker: XRayWorker,
    draft: XRayConfig,
    sampling_options: String,
    seed: u64,
    sequence: u64,
    status: String,
    severity: Severity,
    /// Record name in the status text, drawn with its subscripts.
    status_subject: Option<String>,
    history: VecDeque<StatusEntry>,
    last_error: Option<String>,
    /// Outcome to show after the projection job that follows an optimization.
    pending_outcome: Option<(String, Severity)>,
    running: Option<RunningJob>,
    tab: Tab,
    active_face: Option<DragFace>,
    active_handle: Option<(usize, bool)>,
    /// The one text field being edited. Other fields show accepted values.
    fields: FieldEdits,
    /// Earlier bounds for Undo, and undone bounds for Redo.
    undo: Vec<Bounds>,
    redo: Vec<Bounds>,
    /// Variable and frame of the last slider or line move. Moves of one gesture share one undo step.
    undo_gesture: Option<(usize, u64)>,
    frame: u64,
    /// The primary pointer button is down in this frame, or its release arrives in this frame, so a
    /// slider or line drag goes on. A last move that arrives with the release stays in the gesture.
    pointer_down: bool,
    time: f64,
    /// Sample classes that the plots do not draw. Counts and labels stay unchanged.
    hidden: Vec<SampleClass>,
    /// Projection shown alone at a large size, or `None` for the grid.
    focused: Option<usize>,
    save_root: String,
    input_path: String,
    diagnostic_path: String,
    /// Update Plot relabels the shown model samples when only activation, labels, or (for a model
    /// that declares limit-independent measures) limits changed. Default: false.
    relabel_retained_samples: bool,
    /// Update Plot copies the shown model projections whose sampling box did not change after a
    /// box-bound edit, and evaluates only the other pairs. Default: false.
    reuse_unchanged_projections: bool,
    /// The save that a separate thread writes, or `None` when no save runs.
    export: Option<ExportJob>,
    displayed_panels: usize,
    displayed_samples: usize,
    displayed_columns: usize,
    /// Column count of the grid in the last frame. The header of the next frame states it.
    shown_columns: usize,
    /// The panel size and the projection count of the last Fit all grid. The hover text of Auto
    /// columns and the gain of Fit input panel width state the arrangement that they give.
    grid_space: Option<(Vec2, usize)>,
    /// The scrolled content of the current tab was taller than its panel in the last frame.
    tab_overflow: bool,
    native_window: bool,
    placed_monitor: Option<usize>,
    panel_caches: Vec<Option<PanelCache>>,
    /// Threads that build the changed sample meshes of one frame (see `set_mesh_workers`).
    mesh_workers: WorkerCount,
    /// The font atlas size when this frame probed the disc quads of the sample meshes.
    disc_atlas_size: Option<[usize; 2]>,
    /// The legend class under the pointer or keyboard focus in the last frame. The plots then fade
    /// the other samples, so one class can be traced across all plots.
    emphasis: Option<SampleClass>,
    /// Hide inputs turned on Auto columns, so Show inputs turns it off again.
    auto_from_hide: bool,
    /// The user chose the column policy in this session, so Hide inputs keeps it.
    column_choice: bool,
    /// The user chose Auto columns or Larger plots in this session, so the notice line no longer
    /// suggests them.
    free_width_used: bool,
    /// The class row of the Values from Plot table under the pointer or the focus in this frame.
    /// The side panel draws before the plots, so the plots read it in the same frame.
    card_emphasis: Option<SampleClass>,
    /// The legend class that a Ctrl+click keeps emphasized after the pointer leaves the legend.
    kept_emphasis: Option<SampleClass>,
    /// The projection whose pinned class table is open.
    class_popup: Option<usize>,
    /// The class button that opened the table, which takes the focus back when it closes.
    class_popup_return: Option<Id>,
    /// The table opened from the keyboard, so its first class row takes the focus once.
    class_popup_focus: bool,
    /// The notice line named the toolbar buttons that use the free width in the last frame, so
    /// the toolbar outlines them.
    free_width_hint: bool,
    /// The projection that the next frame scrolls into view in the larger-plots grid.
    scroll_to_tile: Option<usize>,
    /// Triangles of the emphasized class per projection, drawn above the faded samples.
    emphasis_caches: Vec<Option<PanelCache>>,
    /// The legend rows and the evidence and colors they describe. They scan all samples once.
    legend: Option<LegendCache>,
    freshness: Option<Freshness>,
    plot_rects: Vec<Option<Rect>>,
    slider_rects: Vec<Rect>,
    slider_handles: Vec<[f32; 2]>,
    status_row_rects: Vec<Rect>,
    /// The input tabs are hidden, so the plots use the whole width.
    inputs_hidden: bool,
    /// The plots fill the width and the grid scrolls, instead of fitting all plots in the panel.
    larger_plots: bool,
    /// The exact plots per row of Larger plots, or `None` for the automatic count, at which two
    /// whole rows fill the visible height. Fit all uses the maximum per row of the configuration.
    larger_columns: Option<usize>,
    /// The plots per row that fit the panel at the minimum plot width, when that limit lowered the
    /// chosen count of Larger plots in the last frame. `None` when the chosen count fits.
    larger_width_limit: Option<usize>,
    /// Factor on the size of the plot text: titles, tick labels, and axis labels.
    text_scale: f32,
    /// Good or valid dots carry a thin white outline: `None` chooses it from the sample count.
    dot_outline: Option<bool>,
    /// The legend is hidden in every layout, so the plots get its space.
    legend_collapsed: bool,
    /// The grid ignores the column limit and chooses the largest plots that fit.
    auto_columns: bool,
    /// Fit all left more than a quarter of the panel width unused in the last frame.
    wide_margin: bool,
    /// Display size and opacity factors of the sample markers.
    marker_scale: f32,
    marker_opacity: f32,
    /// The open file browser, if any.
    browser: Option<FileBrowser>,
    /// The new workbook file for Save inputs as workbook.
    workbook_path: String,
}

impl XRayApp {
    /// Construct a dormant application around an owned session and a compiled evaluator registry.
    ///
    /// No window opens and no model runs. `seed` is the root of the job seeds. Call [`refresh`](Self::refresh)
    /// or [`run_native`] to start model work.
    pub fn new(session: XRaySession, registry: EvaluatorRegistry, seed: u64) -> Self {
        let draft = session.domain.config().clone();
        let sampling_options = serde_json::to_string_pretty(&draft.projection_sampling.options)
            .unwrap_or_else(|_| "{}".into());
        let mut app = Self {
            session,
            registry,
            worker: XRayWorker::default(),
            draft,
            sampling_options,
            seed,
            sequence: 0,
            status: "Ready.".into(),
            severity: Severity::Normal,
            status_subject: None,
            history: VecDeque::new(),
            last_error: None,
            pending_outcome: None,
            running: None,
            tab: Tab::DesignVariable,
            active_face: None,
            active_handle: None,
            fields: FieldEdits::default(),
            undo: Vec::new(),
            redo: Vec::new(),
            undo_gesture: None,
            frame: 0,
            pointer_down: false,
            time: 0.0,
            hidden: Vec::new(),
            focused: None,
            save_root: "RESULTS/XRay".into(),
            input_path: String::new(),
            diagnostic_path: "optimization.xray.zip".into(),
            relabel_retained_samples: false,
            reuse_unchanged_projections: false,
            export: None,
            displayed_panels: 0,
            displayed_samples: 0,
            displayed_columns: 0,
            shown_columns: 0,
            grid_space: None,
            tab_overflow: false,
            native_window: false,
            placed_monitor: None,
            panel_caches: Vec::new(),
            mesh_workers: WorkerCount::ONE,
            disc_atlas_size: None,
            emphasis: None,
            auto_from_hide: false,
            column_choice: false,
            free_width_used: false,
            card_emphasis: None,
            kept_emphasis: None,
            class_popup: None,
            class_popup_return: None,
            class_popup_focus: false,
            free_width_hint: false,
            scroll_to_tile: None,
            emphasis_caches: Vec::new(),
            legend: None,
            freshness: None,
            plot_rects: Vec::new(),
            slider_rects: Vec::new(),
            slider_handles: Vec::new(),
            status_row_rects: Vec::new(),
            inputs_hidden: false,
            larger_plots: false,
            larger_columns: None,
            larger_width_limit: None,
            text_scale: 1.0,
            dot_outline: None,
            legend_collapsed: false,
            auto_columns: false,
            wide_margin: false,
            marker_scale: 1.0,
            marker_opacity: 1.0,
            browser: None,
            workbook_path: String::new(),
        };
        if let Err(error) = app.registry.bind_domain(&mut app.session.domain) {
            app.record_error(error);
        }
        app
    }
    /// Return the most recent recoverable error without changing retained evidence.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
    /// Return whether the worker still owns a model job, including pending cancellation.
    pub fn is_busy(&self) -> bool {
        self.worker.is_busy()
    }
    /// Return the text of the status field: the outcome of the last operation.
    pub fn status_text(&self) -> &str {
        &self.status
    }
    /// Choose whether Update Plot relabels the shown model samples without a model call when the
    /// inputs changed only in activation, the requirement space, the marker criterion, the
    /// optimization options, or, for a model that declares limit-independent measures, the limits.
    ///
    /// Default: false, so Update Plot always draws new samples and calls the model. With true, an
    /// admitted edit keeps the earlier samples, seed, and evaluation counts, and the status names
    /// the relabel; any other edit still draws new samples (see [`relabel_projections`](crate::relabel_projections)).
    pub fn set_relabel_retained_samples(&mut self, relabel: bool) {
        self.relabel_retained_samples = relabel;
    }
    /// Choose whether Update Plot copies the shown model projections whose sampling box did not
    /// change after an edit of box bounds only, and draws and evaluates only the other pairs.
    ///
    /// Default: false, so Update Plot draws and evaluates every pair. With true, a pair that shows
    /// every edited variable keeps its earlier samples and labels, and the status names the copied
    /// pairs (see [`compute_projections_reusing`](crate::compute_projections_reusing)). Turning it on
    /// declares that the model responses do
    /// not depend on the box bounds; the model receives the whole configuration, so it could read
    /// them. The new pairs draw other values of the seeded stream than a full update, so the plots
    /// differ from a full update with the same seed. A reusing update runs serially.
    pub fn set_reuse_unchanged_projections(&mut self, reuse: bool) {
        self.reuse_unchanged_projections = reuse;
    }
    /// Choose the number of threads that evaluate the model over the projection pairs of Update Plot.
    ///
    /// Default: `WorkerCount::ONE`, the serial loop on the job thread. With more threads, a model
    /// projection job with a built-in sampler uses
    /// [`compute_projections_in_parallel`](crate::compute_projections_in_parallel): the result is
    /// the same, for both marker criteria, when the registry factory makes independent model
    /// instances. The progress bar then advances only after all pairs are evaluated.
    /// A custom sampler or a live input observer keeps the serial loop. See
    /// [`XRayWorker::set_workers`](crate::XRayWorker::set_workers). A running job keeps its count.
    pub fn set_model_workers(&mut self, workers: WorkerCount) {
        self.worker.set_workers(workers);
    }
    /// Choose the number of threads that build the changed sample meshes of one frame.
    ///
    /// Default: `WorkerCount::ONE`, which builds every mesh on the window thread. A frame builds a
    /// mesh again when its plot size, scale, colors, hidden classes, marker style, emphasized class,
    /// or evidence changed, so a resize drag or a color edit rebuilds all meshes in each frame. Each
    /// mesh is a pure function of its inputs and has its own tessellator, so the meshes, and so the
    /// drawn frame, are the same for every count. A frame that rebuilds fewer than 4000 samples
    /// stays on the window thread, because starting the threads would take longer than the build.
    pub fn set_mesh_workers(&mut self, workers: WorkerCount) {
        self.mesh_workers = workers;
    }
    /// Set the folder below which Save writes each new `XRay-<time>` folder. Default: `RESULTS/XRay`,
    /// relative to the current folder.
    pub fn set_save_root(&mut self, root: impl Into<String>) {
        self.save_root = root.into();
    }
    /// Start Save, as the Save button and key S do: one SVG per projection, the results table,
    /// and the session, written by a separate thread to a new folder.
    ///
    /// [`poll_jobs`](Self::poll_jobs) reports the outcome in the status field. The window keeps its
    /// retained evidence after an error.
    ///
    /// # Errors
    ///
    /// `Worker` while a save still runs, `InvalidInput` when the save root cannot be created, and the
    /// errors of [`XRaySession::bundle_evidence`] for evidence that is not current.
    pub fn save(&mut self) -> Result<()> {
        self.save_bundle()
    }
    /// Return whether a save still runs on its thread.
    pub fn is_saving(&self) -> bool {
        self.export.is_some()
    }
    /// Return the complete notice about input changes, or an empty text before the first frame.
    /// The command row shows a short form of this notice and the complete text on hover.
    pub fn freshness_text(&self) -> &str {
        self.freshness.as_ref().map_or("", |x| x.text.as_str())
    }
    /// Return the current tab.
    pub fn tab(&self) -> Tab {
        self.tab
    }
    /// Show a tab. A press on a projection selects a sample only on [`Tab::ValuesFromPlot`].
    pub fn set_tab(&mut self, tab: Tab) {
        self.tab = tab;
    }
    /// Show projection `index` alone at a large size, or the grid of all projections for `None`.
    /// The enlarged projection accepts the same gestures as in the grid. This changes only the display.
    pub fn set_enlarged(&mut self, index: Option<usize>) {
        self.focused = index;
    }
    /// Choose larger plots that fill the panel width in a scrolled grid, or `false` to fit all plots in the panel.
    /// This changes only the display.
    pub fn set_larger_plots(&mut self, larger: bool) {
        self.larger_plots = larger;
    }
    /// Choose the exact plots per row of Larger plots, from 1 to 16, or `None` for the automatic
    /// count, at which two whole rows fill the visible height. A count outside 1 to 16 moves to the
    /// nearest end. Fit all keeps the maximum per row of the configuration. This changes only the
    /// display.
    pub fn set_larger_plots_per_row(&mut self, columns: Option<usize>) {
        self.larger_columns = columns.map(|columns| columns.clamp(1, 16));
    }
    /// Hide or show the input tabs. Hidden tabs give the plots the whole window width.
    ///
    /// Hidden tabs ask for plots that use the whole width. Fit all keeps square plots, so a wide
    /// panel would hold the same number of columns with wide empty margins. Hiding therefore also
    /// turns on Auto columns, and showing the tabs again turns it off. It does so only while the
    /// user has made no column choice in this session: a click on Auto columns or a change of the
    /// maximum per row is an explicit choice, and hiding keeps it. The notice line says when Auto
    /// columns follows the hidden tabs. This changes only the display.
    pub fn set_inputs_hidden(&mut self, hidden: bool) {
        if hidden == self.inputs_hidden {
            return;
        }
        self.inputs_hidden = hidden;
        if hidden && !self.auto_columns && !self.column_choice {
            self.auto_columns = true;
            self.auto_from_hide = true;
        } else if !hidden && self.auto_from_hide {
            self.auto_columns = false;
            self.auto_from_hide = false;
        }
    }
    /// Return the plot area of projection `index` in the last frame, in GUI points.
    /// A projection that the last frame did not draw, because another one is enlarged, has no area.
    pub fn plot_rect(&self, index: usize) -> Option<Rect> {
        self.plot_rects.get(index).copied().flatten()
    }
    /// Return the range slider of variable `index` in the last frame, in GUI points.
    pub fn slider_rect(&self, index: usize) -> Option<Rect> {
        self.slider_rects.get(index).copied()
    }
    /// Return the screen positions of the lower and upper handle of variable `index` in the last frame.
    pub fn slider_handles(&self, index: usize) -> Option<[f32; 2]> {
        self.slider_handles.get(index).copied()
    }
    /// Return the areas of the status field and the three commands in the last frame, in GUI points.
    /// The order is status field, Update Plot, Optimize, and Cancel.
    pub fn status_row_rects(&self) -> &[Rect] {
        &self.status_row_rects
    }
    /// Start Update Plot: a projection job on a copy of the inputs, with the next child seed of the root seed.
    ///
    /// Unfinished field text is applied first. With the relabel or reuse options on, an admitted edit
    /// starts a relabel or a reusing job instead.
    ///
    /// # Errors
    ///
    /// The error of a rejected field text, of binding the registered model, or of starting the job, for
    /// example `Worker` while another job runs.
    pub fn refresh(&mut self) -> Result<()> {
        self.start(JobKind::Projections)
    }
    /// Start box SSO (solution space optimization), or the trim of stored rows for a stored source.
    ///
    /// The completed candidate box commits only if all declared inputs still match. A completed
    /// optimization starts a projection job for its new box, so the plots show the new box at once.
    ///
    /// # Errors
    ///
    /// The errors of [`refresh`](Self::refresh).
    pub fn optimize(&mut self) -> Result<()> {
        self.start(JobKind::Optimization)
    }
    /// Request cooperative cancellation. Running evaluator calls remain active until they return.
    pub fn cancel(&self) {
        self.worker.cancel();
    }
    /// Restore the design-space and box bounds before the last bound edit or optimization.
    ///
    /// Field edits, slider moves, line drags, and optimization each record one step. One slider or
    /// line drag records one step for the whole gesture. Undo changes inputs only: it evaluates no
    /// model, so the shown samples become historical until Update Plot. Return `false` when no step exists.
    pub fn undo(&mut self) -> bool {
        self.step_history(true)
    }
    /// Apply again the bounds that the last Undo removed. Return `false` when no step exists.
    pub fn redo(&mut self) -> bool {
        self.step_history(false)
    }
    /// Move one step in the bound history. `backward` selects Undo.
    fn step_history(&mut self, backward: bool) -> bool {
        if self.worker.is_busy() {
            return false;
        }
        let (from, to) = if backward {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        let Some(bounds) = from.pop() else {
            return false;
        };
        let current = bounds_of(self.session.domain.config());
        to.push(current);
        self.undo_gesture = None;
        let mut config = self.session.domain.config().clone();
        let answer = if bounds.len() == config.variables.len() {
            for (v, b) in config.variables.iter_mut().zip(&bounds) {
                [v.lower, v.box_lower, v.box_upper, v.upper] = *b;
            }
            self.session.domain.replace_config(config)
        } else {
            Err(XRayError::InvalidInput(
                "the variables changed since this step was recorded".into(),
            ))
        };
        match answer {
            Ok(()) => {
                let text = if backward {
                    "Undo: the earlier bounds are back. Press Update Plot to evaluate them."
                } else {
                    "Redo: the bounds are applied again. Press Update Plot to evaluate them."
                };
                self.set_status(text, Severity::Normal);
                self.freshness = None;
                true
            }
            Err(error) => {
                self.undo.clear();
                self.redo.clear();
                self.record_error(error);
                false
            }
        }
    }
    /// Poll the jobs once without waiting, and commit only complete results whose producing inputs still match.
    ///
    /// A recoverable failure keeps the earlier evidence and becomes available through
    /// [`last_error`](Self::last_error).
    pub fn poll_jobs(&mut self) {
        self.poll_save();
        let Some((answer, checked_records)) = self.worker.poll_with_checked_records() else {
            return;
        };
        self.running = None;
        let mut follow_up = false;
        let valid_word = self.valid_word();
        let before = bounds_of(self.session.domain.config());
        let commit = answer.and_then(|answer| match answer {
            JobResult::Projections(result) => {
                let count = result.projections.len();
                let text = if let Some(record) = &result.reused {
                    format!(
                        "Plot updated: {count} projections in {}. {} pairs kept their earlier samples, because their sampling box did not change; {} model evaluations for the other pairs.",
                        duration_text(result.elapsed_seconds),
                        record.copied_pairs(),
                        result.work_plan.evaluation_count,
                    )
                } else if result.relabel.is_some() {
                    format!(
                        "Plot relabeled: {count} projections of the shown samples in {}. No model ran; the samples and model evaluation counts are those of the earlier update.",
                        duration_text(result.elapsed_seconds)
                    )
                } else if result.work_plan.evaluation_count == 0 {
                    format!(
                        "Plot updated: {count} projections of stored rows in {}. No model ran.",
                        duration_text(result.elapsed_seconds)
                    )
                } else {
                    format!(
                        "Plot updated: {count} projections from {} model evaluations in {}.",
                        result.work_plan.evaluation_count,
                        duration_text(result.elapsed_seconds)
                    )
                };
                // The worker of this window checks each projection record in its own thread,
                // so this thread only checks that the result still matches the inputs.
                if checked_records {
                    self.session.commit_checked_projections(*result)?;
                } else {
                    self.session.commit_projections(*result)?;
                }
                let outcome = self
                    .pending_outcome
                    .take()
                    .unwrap_or((text, Severity::Normal));
                self.set_status(outcome.0, outcome.1);
                Ok(())
            }
            JobResult::Optimization(result) => {
                let reason = termination_text(result.termination_reason);
                let implication = termination_implication(result.termination_reason);
                let rows = result.evaluated_rows;
                let iterations = result.n_iterations;
                self.session.commit_optimization(*result)?;
                self.undo.push(before.clone());
                self.redo.clear();
                self.pending_outcome = Some((
                    format!(
                        "Optimization stopped: {reason}. {implication}\n{iterations} iterations, {rows} model evaluations. The plots show the new box; Undo restores the earlier one. Samples are evidence, not proof that every design in the box is {valid_word}."
                    ),
                    Severity::Normal,
                ));
                follow_up = true;
                Ok(())
            }
            JobResult::StoredTrim(trim) => {
                let incomplete = !trim.result.trimming_complete;
                let others = trim.result.number_other_rows > 0;
                self.pending_outcome = Some((
                    format!(
                        "Optimization finished: the box holds {} valid and {} other stored rows after {} trimming passes; search complete: {}.\nNo model ran, so a region without rows is untested. Undo restores the earlier box.",
                        trim.result.number_valid_rows,
                        trim.result.number_other_rows,
                        trim.result.trimming_passes,
                        if trim.result.trimming_complete {
                            "yes"
                        } else {
                            "no"
                        },
                    ),
                    if incomplete || others {
                        Severity::Warning
                    } else {
                        Severity::Normal
                    },
                ));
                follow_up = true;
                self.session.commit_stored_trim(*trim)?;
                self.undo.push(before.clone());
                self.redo.clear();
                Ok(())
            }
        });
        match commit {
            Ok(()) => {
                self.last_error = None;
                self.freshness = None;
                if follow_up && let Err(error) = self.refresh() {
                    self.pending_outcome = None;
                    self.record_error(error);
                }
            }
            Err(error) => {
                self.pending_outcome = None;
                self.record_error(error);
            }
        }
    }
    /// Render controls and visible cached panels into an egui context without requiring a native frame.
    /// This polls worker completion but does not start model work unless a user activates a computation control.
    pub fn ui(&mut self, ctx: &egui::Context) {
        install_style(ctx);
        self.frame = self.frame.wrapping_add(1);
        // A released pointer ends the drag gesture one frame after its last move, so the next
        // drag of the same variable starts a new Undo step.
        self.pointer_down = ctx.input(|i| i.pointer.primary_down() || i.pointer.primary_released());
        // A new press starts a new gesture, also right after the release of the last one.
        if ctx.input(|i| i.pointer.primary_pressed()) {
            self.undo_gesture = None;
        }
        if !self.pointer_down
            && self
                .undo_gesture
                .is_some_and(|(_, frame)| self.frame.wrapping_sub(frame) > 1)
        {
            self.undo_gesture = None;
        }
        self.time = ctx.input(|i| i.time);
        self.poll_jobs();
        self.displayed_panels = 0;
        self.displayed_samples = 0;
        self.displayed_columns = 0;
        if self.native_window && self.placed_monitor != Some(self.session.domain.config().monitor) {
            self.place_on_monitor(ctx);
        }
        if self.worker.is_busy() || self.export.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        let busy = self.worker.is_busy();
        // Escape cancels a running job. Without a job it closes an open class table or a pinned
        // explanation, so each Escape undoes the last thing that opened.
        if self.browser.is_none() && ctx.input(|i| i.key_pressed(Key::Escape)) {
            let pinned = [
                Id::new("xray-legend-note-pinned"),
                Id::new("xray-freshness-pinned"),
            ];
            let open_note = pinned.iter().find(|id| {
                ctx.data(|data| data.get_temp::<bool>(**id))
                    .unwrap_or(false)
            });
            if busy {
                self.cancel();
            } else if self.class_popup.is_some() {
                self.class_popup = None;
                if let Some(id) = self.class_popup_return.take() {
                    ctx.memory_mut(|memory| memory.request_focus(id));
                }
            } else if let Some(id) = open_note {
                ctx.data_mut(|data| data.insert_temp(*id, false));
            }
        }
        if !ctx.wants_keyboard_input() && self.browser.is_none() {
            let plain = ctx.input(|i| i.modifiers.is_none());
            if plain && ctx.input(|i| i.key_pressed(Key::I)) {
                self.set_inputs_hidden(!self.inputs_hidden);
            }
            if plain && ctx.input(|i| i.key_pressed(Key::L)) {
                self.larger_plots = !self.larger_plots;
                self.free_width_used = true;
            }
            if plain && let Some(index) = self.focused {
                let count = self
                    .session
                    .projection_result()
                    .map_or(0, |result| result.projections.len());
                if count > 0 && ctx.input(|i| i.key_pressed(Key::ArrowRight)) {
                    self.focused = Some((index + 1) % count);
                }
                if count > 0 && ctx.input(|i| i.key_pressed(Key::ArrowLeft)) {
                    self.focused = Some((index + count - 1) % count);
                }
            }
            if !busy {
                let undo = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
                let redo = KeyboardShortcut::new(Modifiers::COMMAND, Key::Y);
                let redo_shifted =
                    KeyboardShortcut::new(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z);
                if ctx.input_mut(|i| i.consume_shortcut(&redo) || i.consume_shortcut(&redo_shifted))
                {
                    self.redo();
                }
                if ctx.input_mut(|i| i.consume_shortcut(&undo)) {
                    self.undo();
                }
                if plain && ctx.input(|i| i.key_pressed(Key::U)) {
                    let answer = self.refresh();
                    self.handle(answer);
                }
                if plain && ctx.input(|i| i.key_pressed(Key::O)) {
                    let answer = self.optimize();
                    self.handle(answer);
                }
                if plain && ctx.input(|i| i.key_pressed(Key::S)) {
                    let answer = self.save_bundle();
                    self.handle(answer);
                }
            }
        }
        self.follow_dragged_bound(ctx);
        self.update_freshness(ctx);
        egui::TopBottomPanel::bottom("xray-status-row")
            .frame(
                egui::Frame::side_top_panel(&ctx.style())
                    .inner_margin(egui::Margin::symmetric(8, 6)),
            )
            .exact_height(COMMAND_ROW_HEIGHT + 12.0)
            .show(ctx, |ui| self.status_row(ui));
        let busy = self.worker.is_busy();
        let width = ctx.input(|i| i.content_rect().width());
        let mut edits = Vec::new();
        if !self.inputs_hidden {
            // All tabs share one panel width, so a tab change never moves the plots. A drag on
            // the panel edge resizes the panel for every tab.
            egui::SidePanel::left("xray-tabs")
                .resizable(true)
                .default_width((width * 0.34).max(440.0).min(width * 0.6))
                .width_range(360.0..=(width * 0.6).max(360.0))
                .show(ctx, |ui| {
                    self.tabs(ui, busy, &mut edits);
                    resize_grip(ui);
                });
        }
        self.disc_atlas_size = None;
        egui::CentralPanel::default().show(ctx, |ui| self.projection_panel(ui, &mut edits));
        self.file_browser(ctx);
        self.finish_field_edit(ctx);
        // The disc quads of the sample meshes hold texture coordinates of the font atlas. Text of
        // this frame can grow the atlas after the meshes were built. The next frame then probes the
        // new atlas and builds the meshes again, so it comes at once.
        if self
            .disc_atlas_size
            .is_some_and(|size| size != ctx.fonts(|fonts| fonts.font_image_size()))
        {
            ctx.request_repaint();
        }
        let finished = std::mem::take(&mut self.fields.finished);
        // The panels drew the earlier values, so a frame that applies an edit asks for one more
        // frame at once. Otherwise the plots would show the edit only after the next input.
        if !finished.is_empty() || !edits.is_empty() {
            ctx.request_repaint();
        }
        for edit in finished.into_iter().chain(edits) {
            self.apply_edit(edit);
        }
    }
    /// Move the dragged box bound to the pointer, at the start of a frame, before any panel draws.
    ///
    /// Behavior: while a line drag is active, the bound takes the axis value under the pointer plus
    /// the grab offset, limited to the design space and the other bound of the variable. The plots,
    /// the range slider, and the box fields of this frame then all show the new bound. A press and
    /// release without a move changes nothing. The release applies its last move and ends the drag.
    /// A new press, a running job, or the Values tab also ends it. An unchanged bound gives no edit.
    ///
    /// Theory: an immediate-mode window draws every control from the current values in each frame.
    /// An edit found while the plots draw applies only after they drew, so the frame shows the bound
    /// one pointer move behind. This method uses the plot area that the last frame drew, so it can
    /// convert the pointer position before the plots draw again. A layout change can move that area,
    /// for example when `I` hides the inputs or the window size changes. The plot loop then asks for
    /// one more frame, which converts the same pointer position with the new area, so the line
    /// returns under the pointer and the drag goes on.
    /// The axes keep the design space of the shown samples, as in the drawn plot.
    fn follow_dragged_bound(&mut self, ctx: &egui::Context) {
        let Some(mut face) = self.active_face else {
            return;
        };
        let (pressed, down, released, pointer) = ctx.input(|input| {
            (
                input.pointer.primary_pressed(),
                input.pointer.primary_down(),
                input.pointer.primary_released(),
                input.pointer.interact_pos(),
            )
        });
        // A new press starts a new gesture, which the plot may grab again.
        if pressed
            || !(down || released)
            || self.worker.is_busy()
            || self.tab == Tab::ValuesFromPlot
        {
            self.active_face = None;
            return;
        }
        let (Some(pointer), Some(plot), Some(result)) = (
            pointer,
            self.plot_rect(face.projection),
            self.session.projection_result(),
        ) else {
            return;
        };
        face.plot = plot;
        face.moved |= pointer != face.origin;
        // The release ends the drag after its last move applies, so the next press cannot
        // continue it.
        self.active_face = (!released).then_some(face);
        let live = &self.session.domain.config().variables;
        let (Some(projection), Some(axis), Some(v)) = (
            result.projections.get(face.projection),
            result.configuration.variables.get(face.coordinate),
            live.get(face.coordinate),
        ) else {
            return;
        };
        if !face.moved {
            return;
        }
        let (screen, low, high) = if face.coordinate == projection.pair[0] {
            (pointer.x + face.offset, plot.left(), plot.right())
        } else {
            (pointer.y + face.offset, plot.bottom(), plot.top())
        };
        let value = screen_to_data(screen, axis, low, high);
        let [lower, upper] = move_range_handle(
            [v.lower, v.upper],
            [v.box_lower, v.box_upper],
            face.upper,
            value,
        );
        if [lower, upper] != [v.box_lower, v.box_upper] {
            self.apply_edit(Edit::BoxInterval {
                variable: face.coordinate,
                lower,
                upper,
            });
        }
    }
    /// Open the file browser for one path field. The browser starts in the folder of the field's path.
    fn open_browser(&mut self, target: BrowseTarget) {
        let start = match target {
            BrowseTarget::Input => &self.input_path,
            BrowseTarget::Workbook => &self.workbook_path,
            BrowseTarget::SaveRoot => &self.save_root,
            BrowseTarget::Diagnostic => &self.diagnostic_path,
        };
        self.browser = Some(FileBrowser::open(target, start));
    }

    /// Draw the file browser, when it is open, as a modal window, and copy a chosen path into its field.
    ///
    /// The browser lists one folder: subfolders first, then the files that the field accepts. It reads
    /// the folder only when it opens or changes folder, never at each frame. Breadcrumb buttons open a
    /// parent folder, the location field takes a typed folder on Enter, and named places open the
    /// working folder, the home folder, or a drive. Up and Down select an entry, Enter opens or
    /// chooses it, Backspace opens the parent folder, and Escape closes the browser. A new-file target
    /// also takes a file name. The saves create new files only, so an existing name makes the save fail.
    fn file_browser(&mut self, ctx: &egui::Context) {
        let Some(browser) = &mut self.browser else {
            return;
        };
        let mut chosen = None;
        let mut close = false;
        let mut navigate = None;
        let title = match browser.target {
            BrowseTarget::Input => "Open a workbook or session",
            BrowseTarget::Workbook => "Save the inputs as a new workbook",
            BrowseTarget::SaveRoot => "Choose the results folder",
            BrowseTarget::Diagnostic => "Save the diagnostic archive as a new file",
        };
        let filter = match browser.target {
            BrowseTarget::Input => {
                "Showing folders, workbooks (.xlsx, .ods), and sessions (.json)."
            }
            BrowseTarget::Workbook => "Showing folders and workbooks (.xlsx).",
            BrowseTarget::SaveRoot => "Showing folders.",
            BrowseTarget::Diagnostic => "Showing folders and archives (.zip).",
        };
        // Keyboard navigation applies while no text field has the focus. A focused entry row or
        // button does not take letters or arrows, so it does not stop navigation.
        let typing = text_field_focused(ctx);
        if !typing && !browser.entries.is_empty() {
            let last = browser.entries.len() - 1;
            ctx.input(|i| {
                if i.key_pressed(Key::ArrowDown) {
                    browser.cursor = Some(browser.cursor.map_or(0, |k| (k + 1).min(last)));
                    browser.scroll = true;
                }
                if i.key_pressed(Key::ArrowUp) {
                    browser.cursor = Some(browser.cursor.map_or(0, |k| k.saturating_sub(1)));
                    browser.scroll = true;
                }
            });
        }
        // Typed letters select the first entry whose name starts with them (type-ahead).
        if !typing {
            let typed: String = ctx.input(|i| {
                i.events
                    .iter()
                    .filter_map(|event| match event {
                        egui::Event::Text(text) => Some(text.clone()),
                        _ => None,
                    })
                    .collect()
            });
            if !typed.is_empty() {
                let now = ctx.input(|i| i.time);
                if now - browser.typed_time > 1.0 {
                    browser.typed.clear();
                }
                browser.typed.push_str(&typed.to_lowercase());
                browser.typed_time = now;
                if let Some(k) = browser
                    .entries
                    .iter()
                    .position(|(name, _)| name.to_lowercase().starts_with(&browser.typed))
                {
                    browser.cursor = Some(k);
                    browser.scroll = true;
                }
            }
        }
        let keyboard_open =
            !typing && ctx.input(|i| i.key_pressed(Key::Enter)) && browser.cursor.is_some();
        if !typing && ctx.input(|i| i.key_pressed(Key::Backspace)) {
            navigate = browser.folder.parent().map(Path::to_path_buf);
        }
        let mut focus_cursor = None;
        let modal = egui::Modal::new(Id::new("xray-file-browser")).show(ctx, |ui| {
            ui.set_width(820.0);
            ui.label(RichText::new(title).size(16.5).strong());
            ui.separator();
            // Breadcrumbs show the whole folder path; each part opens its folder.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let mut partial = PathBuf::new();
                let mut crumbs = Vec::new();
                for component in browser.folder.components() {
                    partial.push(component);
                    let name = component
                        .as_os_str()
                        .to_string_lossy()
                        .trim_end_matches(['\\', '/'])
                        .to_owned();
                    if !name.is_empty() {
                        crumbs.push((name, partial.clone()));
                    }
                }
                // A long path keeps its first part and its last folders; a menu holds the middle.
                let length: usize = crumbs.iter().map(|(name, _)| name.chars().count() + 3).sum();
                let keep = if length > 80 && crumbs.len() > 4 { 3 } else { crumbs.len() };
                let hidden = crumbs.len() - keep;
                let last = crumbs.len().saturating_sub(1);
                for (k, (name, folder)) in crumbs.iter().enumerate() {
                    if hidden > 0 && (1..=hidden).contains(&k) {
                        if k == 1 {
                            ui.menu_button("…", |ui| {
                                for (name, folder) in &crumbs[1..=hidden] {
                                    if ui.button(name).clicked() {
                                        navigate = Some(folder.clone());
                                    }
                                }
                            });
                            ui.label(RichText::new("›").color(WEAK_TEXT_COLOR));
                        }
                        continue;
                    }
                    if k == last {
                        let _ = ui.add(egui::Button::selectable(
                            true,
                            RichText::new(name).strong().color(BOX_COLOR),
                        ));
                    } else {
                        if ui.small_button(name).clicked() {
                            navigate = Some(folder.clone());
                        }
                        ui.label(RichText::new("›").color(WEAK_TEXT_COLOR));
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Folder");
                let id = Id::new("xray-browser-location");
                let width = ui.available_width() - 120.0;
                // The path keeps one readable font size. A path longer than the field shows its
                // start and its end around an ellipsis while the field has no focus, so the
                // current folder name stays visible. The focused field holds the whole path.
                let font = FontId::monospace(12.5);
                let character = ui
                    .painter()
                    .layout_no_wrap("0".to_owned(), font.clone(), TEXT_COLOR)
                    .size()
                    .x
                    .max(1.0);
                let fitting = ((width - 14.0) / character).floor().max(12.0) as usize;
                let mut elided = (!ui.memory(|m| m.has_focus(id)))
                    .then(|| elide_middle(&browser.location, fitting))
                    .flatten();
                let buffer = match &mut elided {
                    Some(text) => text,
                    None => &mut browser.location,
                };
                let response = ui.add(
                    egui::TextEdit::singleline(buffer)
                        .id(id)
                        .hint_text(hint_text("Type a folder path and press Enter"))
                        .font(font)
                        .desired_width(width)
                        .min_size(Vec2::new(0.0, FIELD_HEIGHT)),
                );
                // The field selects its whole path on focus, so typing replaces it and arrows edit it.
                if response.gained_focus()
                    && let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), id)
                {
                    let end = browser.location.chars().count();
                    state.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                        egui::text::CCursor::new(0),
                        egui::text::CCursor::new(end),
                    )));
                    state.store(ui.ctx(), id);
                }
                if response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    navigate = Some(PathBuf::from(browser.location.trim()));
                }
                response.on_hover_text(format!(
                    "{}\nThe current folder. Edit the path and press Enter to open it.",
                    browser.folder.display()
                ));
                if ui
                    .add_enabled(
                        browser.folder.parent().is_some(),
                        egui::Button::new("Up one folder"),
                    )
                    .on_hover_text("Open the parent folder. Shortcut: Backspace.")
                    .clicked()
                {
                    navigate = browser.folder.parent().map(Path::to_path_buf);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Places").color(WEAK_TEXT_COLOR));
                for (name, place) in &browser.places {
                    if ui
                        .small_button(name)
                        .on_hover_text(place.display().to_string())
                        .clicked()
                    {
                        navigate = Some(place.clone());
                    }
                }
            });
            ui.separator();
            ui.label(RichText::new(filter).color(WEAK_TEXT_COLOR));
            egui::ScrollArea::vertical()
                .max_height(300.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    if let Some(error) = &browser.error {
                        ui.label(RichText::new(error).color(ERROR_COLOR));
                    }
                    if browser.entries.is_empty() && browser.error.is_none() {
                        ui.label(
                            RichText::new("This folder holds no matching entries.")
                                .color(WEAK_TEXT_COLOR),
                        );
                    }
                    for (k, (name, folder)) in browser.entries.iter().enumerate() {
                        let (rect, response) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), 24.0),
                            Sense::click(),
                        );
                        let selected = browser.cursor == Some(k);
                        if selected {
                            ui.painter().rect_filled(rect, 3.0, BOX_TINT);
                            ui.painter().rect_stroke(
                                rect,
                                3.0,
                                Stroke::new(1.0_f32, BOX_COLOR),
                                egui::StrokeKind::Inside,
                            );
                            if browser.scroll {
                                ui.scroll_to_rect(rect, None);
                            }
                        } else if response.hovered() {
                            ui.painter().rect_filled(rect, 3.0, Color32::from_gray(238));
                        }
                        let icon = Rect::from_center_size(
                            Pos2::new(rect.left() + 12.0, rect.center().y),
                            Vec2::new(14.0, 11.0),
                        );
                        if *folder {
                            ui.painter()
                                .rect_filled(icon, 2.0, Color32::from_rgb(232, 190, 90));
                        } else {
                            ui.painter().rect_stroke(
                                icon.shrink2(Vec2::new(2.0, 0.0)),
                                1.0,
                                Stroke::new(1.2_f32, Color32::from_gray(110)),
                                egui::StrokeKind::Inside,
                            );
                        }
                        ui.painter().text(
                            Pos2::new(rect.left() + 28.0, rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            name,
                            FontId::proportional(14.0),
                            TEXT_COLOR,
                        );
                        let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
                        let kind = if *folder { "Folder" } else { "File" };
                        response.widget_info(|| {
                            egui::WidgetInfo::selected(
                                egui::WidgetType::SelectableLabel,
                                true,
                                selected,
                                format!("{kind} {name}"),
                            )
                        });
                        // Keyboard focus moves the selection, and a focused row has its own outline.
                        if response.gained_focus() {
                            focus_cursor = Some(k);
                        }
                        if response.has_focus() {
                            ui.painter().rect_stroke(
                                rect.shrink(1.0),
                                3.0,
                                Stroke::new(2.0_f32, BOX_COLOR),
                                egui::StrokeKind::Inside,
                            );
                        }
                        // Enter opens the selected row only. A focused row also reads Enter as a
                        // click, so a click counts only without Enter, and one row opens.
                        if (response.clicked() && !keyboard_open) || (selected && keyboard_open) {
                            if *folder {
                                navigate = Some(browser.folder.join(name));
                            } else if browser.target == BrowseTarget::Input {
                                chosen = Some(browser.folder.join(name));
                            } else {
                                browser.file_name.clone_from(name);
                            }
                        }
                    }
                });
            ui.separator();
            let new_file = matches!(
                browser.target,
                BrowseTarget::Workbook | BrowseTarget::Diagnostic
            );
            if new_file {
                ui.horizontal(|ui| {
                    ui.label("New file name");
                    ui.add(
                        egui::TextEdit::singleline(&mut browser.file_name)
                            .desired_width(320.0)
                            .min_size(Vec2::new(0.0, FIELD_HEIGHT)),
                    );
                });
                hint(
                    ui,
                    "Saving never overwrites a file: an existing name makes the save fail.",
                );
            } else if browser.target == BrowseTarget::Input {
                hint(ui, "Click a workbook or a session to choose it.");
            }
            hint(
                ui,
                "Keys: type a name to select it, Up and Down select, Enter opens or chooses, Backspace opens the parent folder, Escape closes.",
            );
            // One footer row: the primary choice on the right, Cancel beside it.
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                let primary = match browser.target {
                    BrowseTarget::SaveRoot => Some(("Use this folder", true)),
                    BrowseTarget::Workbook | BrowseTarget::Diagnostic => {
                        Some(("Use this name", !browser.file_name.trim().is_empty()))
                    }
                    BrowseTarget::Input => None,
                };
                if let Some((text, enabled)) = primary {
                    let button =
                        egui::Button::new(RichText::new(text).strong().color(Color32::WHITE))
                            .fill(BOX_COLOR)
                            .min_size(Vec2::new(130.0, 28.0));
                    if ui.add_enabled(enabled, button).clicked() {
                        chosen = Some(match browser.target {
                            BrowseTarget::SaveRoot => browser.folder.clone(),
                            _ => browser.folder.join(browser.file_name.trim()),
                        });
                    }
                }
                if ui
                    .add(egui::Button::new("Cancel").min_size(Vec2::new(90.0, 28.0)))
                    .on_hover_text("Close the browser. Shortcut: Escape.")
                    .clicked()
                {
                    close = true;
                }
            });
        });
        browser.scroll = false;
        if let Some(k) = focus_cursor {
            browser.cursor = Some(k);
        }
        if modal.should_close() {
            close = true;
        }
        if let Some(folder) = navigate {
            browser.folder = std::path::absolute(&folder).unwrap_or(folder);
            browser.cursor = None;
            browser.read();
        }
        if let Some(path) = chosen {
            let text = path.display().to_string();
            match browser.target {
                BrowseTarget::Input => self.input_path = text,
                BrowseTarget::Workbook => self.workbook_path = text,
                BrowseTarget::SaveRoot => self.save_root = text,
                BrowseTarget::Diagnostic => self.diagnostic_path = text,
            }
            close = true;
        }
        if close {
            self.browser = None;
        }
    }

    /// Return whether the session shows stored observations instead of a model.
    fn is_stored(&self) -> bool {
        self.session.domain.config().sample_data.is_some()
    }
    /// Return the word for a sample that meets every requirement: `valid` with physical feasibility
    /// requirements, otherwise `good`. Without physical requirements every design is physically feasible,
    /// so both words then mean the same designs.
    fn valid_word(&self) -> &'static str {
        if self.session.domain.config().physical_quantities.is_empty() {
            "good"
        } else {
            "valid"
        }
    }
    /// Replace the status text and add the earlier text to the history.
    /// An error or warning also carries a prefix, so the severity stays readable without color.
    /// A status other than an error also removes the mark of a rejected field, because the error that
    /// it locates is gone.
    fn set_status(&mut self, text: impl Into<String>, severity: Severity) {
        let text = text.into();
        if severity != Severity::Error {
            self.fields.rejected = None;
        }
        self.status_subject = None;
        self.status = match severity {
            Severity::Normal => text,
            Severity::Warning => format!("Warning: {text}"),
            Severity::Error => format!("Error: {text}"),
        };
        self.severity = severity;
        if self
            .history
            .front()
            .is_none_or(|last| last.text != self.status)
        {
            self.history.push_front(StatusEntry {
                text: self.status.clone(),
                severity,
                time: self.time,
            });
            self.history.truncate(STATUS_HISTORY_LENGTH);
        }
    }
    /// Compare current inputs with the inputs of the shown samples and update the notice.
    /// The comparison serializes the configuration, so it runs at most ten times per second while inputs change.
    /// A periodic comparison also observes declared collaborator inputs, which change without a domain revision.
    /// Only a live input observer can change without a window event. Without one, an idle window
    /// requests no periodic repaint, because each frame draws the whole window and every sample.
    fn update_freshness(&mut self, ctx: &egui::Context) {
        // A declared collaborator input changes without an event, so an idle window also compares.
        let domain = &self.session.domain;
        if domain.evaluator_input_observer_live() || domain.sampler_input_observer_live() {
            ctx.request_repaint_after(Duration::from_secs_f64(FRESHNESS_IDLE_INTERVAL));
        }
        let now = ctx.input(|i| i.time);
        let (revision, evidence, optimization) = self.freshness_key();
        if let Some(shown) = &self.freshness {
            let same = shown.revision == revision
                && shown.evidence == evidence
                && shown.optimization_evidence == optimization;
            let age = now - shown.time;
            if (same && age < FRESHNESS_IDLE_INTERVAL) || (!same && age < FRESHNESS_INTERVAL) {
                if !same {
                    ctx.request_repaint_after(Duration::from_secs_f64(FRESHNESS_INTERVAL));
                }
                return;
            }
        }
        let status = self.session.projections_configuration_status();
        let state = freshness_state_of(&status);
        let text = match &status {
            Err(error) => format!("Inputs cannot be compared: {error}"),
            Ok(status) if !status.producing_inputs_available => "No samples are shown.".to_owned(),
            Ok(status) if status.inputs_changed => {
                let action = if self.is_stored() {
                    "select and label the stored rows"
                } else {
                    "evaluate them"
                };
                format!("Inputs changed since the last plot update. Press Update Plot to {action}.")
            }
            Ok(status) if status.provenance_verifiable => {
                "Inputs unchanged since the last plot update.".to_owned()
            }
            Ok(_) => {
                "Inputs unchanged since the last plot update. Changes inside the model cannot be checked."
                    .to_owned()
            }
        };
        let optimization_state = if self.session.optimization_result().is_some() {
            freshness_state_of(&self.session.optimization_configuration_status())
        } else {
            FreshnessState::NoSamples
        };
        self.freshness = Some(Freshness {
            revision,
            evidence,
            optimization_evidence: optimization,
            time: now,
            text,
            state,
            optimization_state,
        });
    }
    /// Return the inputs that decide a freshness comparison without a collaborator input: the
    /// domain revision, the identity of the shown samples, and the identity of the accepted
    /// optimization configuration.
    fn freshness_key(&self) -> (u64, Option<EvidenceKey>, Option<(u64, u64)>) {
        let session = &self.session;
        (
            session.domain.revision(),
            session
                .projection_result()
                .map(|result| evidence_identity(session, result)),
            session
                .optimization_configuration
                .as_ref()
                .filter(|_| session.optimization_result().is_some())
                .map(|stamp| (stamp.domain_identity, stamp.domain_revision)),
        )
    }
    /// Return whether the shown samples describe the current inputs, for display only.
    ///
    /// Behavior: the answer of the last comparison of `update_freshness` when that comparison saw the
    /// current revision and samples, otherwise a new comparison with `projections_current`.
    /// Actions such as selection and export compare again themselves.
    ///
    /// Theory: without a collaborator input, the answer depends only on the revision and on the
    /// samples, so the kept answer is exact. A declared collaborator input can change without an
    /// event; the kept answer then follows it at the next comparison, at most 0.5 s later. A frame
    /// therefore needs no capture of collaborator inputs and no comparison of configuration texts.
    fn projections_fresh(&self) -> bool {
        match &self.freshness {
            Some(shown) if self.freshness_key() == shown.key() => {
                matches!(shown.state, FreshnessState::Unchanged { .. })
            }
            _ => self.session.projections_current(),
        }
    }
    /// Return whether the optimization evidence describes the current inputs, for display only.
    /// It keeps the answer as `projections_fresh` does, and otherwise asks `optimization_current`.
    fn optimization_fresh(&self) -> bool {
        match &self.freshness {
            Some(shown) if self.freshness_key() == shown.key() => {
                matches!(shown.optimization_state, FreshnessState::Unchanged { .. })
            }
            _ => self.session.optimization_current(),
        }
    }
    /// Return the freshness state of the last comparison, or `NoSamples` before the first frame.
    fn freshness_state(&self) -> FreshnessState {
        self.freshness
            .as_ref()
            .map_or(FreshnessState::NoSamples, |x| x.state)
    }
    /// Draw the commands, the status field, the notice about input changes, and the sample count.
    /// The status field is the only outcome signal, so the window opens no dialog that waits for a click.
    /// Update Plot carries the accent color when the shown samples do not describe the current inputs.
    fn status_row(&mut self, ui: &mut egui::Ui) {
        let busy = self.worker.is_busy();
        // Each control receives its own rectangle, centered on the row. An automatic row layout
        // centers each control in the height used so far, so the controls can leave the panel.
        let area = ui.available_rect_before_wrap();
        let spacing = 8.0;
        let mut left = area.left();
        let mut command_slot = |width: f32| {
            let slot = Rect::from_center_size(
                Pos2::new(left + width / 2.0, area.center().y),
                Vec2::new(width, COMMAND_HEIGHT),
            );
            left += width + spacing;
            slot
        };
        let update_slot = command_slot(150.0);
        let optimize_slot = command_slot(130.0);
        let cancel_slot = command_slot(100.0);
        let count_slot = Rect::from_x_y_ranges(
            (area.right() - SAMPLE_COUNT_WIDTH)..=area.right(),
            area.y_range(),
        );
        let free = (count_slot.left() - spacing - left).max(240.0);
        let status_width = (free - 280.0).clamp(120.0, STATUS_MAXIMUM_WIDTH);
        let status_slot = Rect::from_x_y_ranges(left..=left + status_width, area.y_range());
        let badge_slot = Rect::from_x_y_ranges(
            (status_slot.right() + 2.0 * spacing)..=(count_slot.left() - spacing),
            area.y_range(),
        );
        self.status_row_rects = vec![status_slot, update_slot, optimize_slot, cancel_slot];

        let state = self.freshness_state();
        let stored = self.is_stored();
        let needs_update = matches!(state, FreshnessState::NoSamples | FreshnessState::Changed);
        ui.add_enabled_ui(!busy, |ui| {
            let update = command_button("Update Plot", "U", needs_update && !busy);
            let update_hint = if stored {
                "Select and label the stored rows for the current box. No model runs. Shortcut: U."
            } else {
                "Evaluate the model on new samples for the current inputs. Shortcut: U."
            };
            if ui
                .put(update_slot, update)
                .on_hover_text(update_hint)
                .on_disabled_hover_text("A job is running. Wait, or press Cancel.")
                .clicked()
            {
                let answer = self.refresh();
                self.handle(answer);
            }
            let optimize_hint = if stored {
                "Trim the box to the stored rows, then update the plots. No model runs. Shortcut: O."
            } else {
                "Search for a large box of good designs with box solution space optimization (SSO), then update the plots. Shortcut: O."
            };
            if ui
                .put(optimize_slot, command_button("Optimize", "O", false))
                .on_hover_text(optimize_hint)
                .on_disabled_hover_text("A job is running. Wait, or press Cancel.")
                .clicked()
            {
                let answer = self.optimize();
                self.handle(answer);
            }
        });
        let cancel = ui.add_enabled_ui(busy, |ui| {
            ui.put(cancel_slot, command_button("Cancel", "Esc", busy))
                .on_hover_text(
                    "Request that the running job stops at its next check. Shortcut: Escape.",
                )
                .on_disabled_hover_text("No job is running.")
        });
        if cancel.inner.clicked() {
            self.cancel();
            self.set_status(
                "Cancellation requested; waiting for the next cooperative check",
                Severity::Normal,
            );
        }
        ui.scope_builder(egui::UiBuilder::new().max_rect(status_slot), |ui| {
            self.status_field(ui, status_slot);
        });
        ui.scope_builder(egui::UiBuilder::new().max_rect(badge_slot), |ui| {
            self.freshness_badge(ui, badge_slot, busy);
        });
        let count_builder = egui::UiBuilder::new()
            .max_rect(count_slot)
            .layout(egui::Layout::right_to_left(Align::Center));
        ui.scope_builder(count_builder, |ui| self.sample_count(ui, busy));
        ui.advance_cursor_after_rect(area);
    }
    /// Draw the status field: the outcome of the last operation, or the progress of the running job.
    ///
    /// A caption column on the left states the role and the severity, on the first line of the
    /// message. The `Error:` or `Warning:` prefix of the status text, and an `Invalid Input:` prefix,
    /// move into the caption, so the message does not repeat them. `status_text` keeps them. A History
    /// menu lists the earlier messages. After an optimization that ended before its stopping test,
    /// the caption reads `Not converged` in amber; a click on it opens the optimization result.
    fn status_field(&mut self, ui: &mut egui::Ui, slot: Rect) {
        let progress = self.progress_text();
        let mut message = self
            .status
            .strip_prefix("Error: ")
            .or_else(|| self.status.strip_prefix("Warning: "))
            .unwrap_or(&self.status);
        let invalid = message.strip_prefix("Invalid Input: ");
        if let Some(rest) = invalid {
            message = rest;
        }
        // A search that ended before its stopping test gets an amber caption and stripe, so the
        // limit stays visible outside Post-processing.
        let limited = message.contains(NOT_CONVERGED);
        let (stripe, fill, text_color, caption) = match (progress.is_some(), self.severity) {
            (true, _) => (BOX_COLOR, Color32::WHITE, TEXT_COLOR, "Running"),
            (false, Severity::Normal) if limited => {
                (WARNING_COLOR, Color32::WHITE, TEXT_COLOR, "Not converged")
            }
            (false, Severity::Normal) => (
                Color32::from_gray(170),
                Color32::WHITE,
                TEXT_COLOR,
                "Last operation",
            ),
            (false, Severity::Warning) => (WARNING_COLOR, WARNING_FILL, WARNING_COLOR, "Warning"),
            (false, Severity::Error) if invalid.is_some() => {
                (ERROR_COLOR, ERROR_FILL, ERROR_COLOR, "Invalid input")
            }
            (false, Severity::Error) => (ERROR_COLOR, ERROR_FILL, ERROR_COLOR, "Error"),
        };
        let complete = progress
            .as_ref()
            .map_or_else(|| self.status.clone(), |(_, text)| text.clone());
        ui.interact(slot, ui.id().with("xray-status-hover"), Sense::hover())
            .on_hover_text(complete);
        let painter = ui.painter();
        painter.rect_filled(slot, 4.0, fill);
        painter.rect_stroke(
            slot,
            4.0,
            Stroke::new(1.0_f32, Color32::from_gray(200)),
            egui::StrokeKind::Inside,
        );
        painter.rect_filled(
            Rect::from_min_size(slot.min, Vec2::new(4.0, slot.height())),
            egui::CornerRadius {
                nw: 4,
                sw: 4,
                ne: 0,
                se: 0,
            },
            stripe,
        );
        // The caption of a limited search is a button: it opens the optimization result, which
        // explains the stopping reason. The message borrows the status, so the tab changes at
        // the end of this function.
        let mut open_result = false;
        if limited && progress.is_none() {
            let caption_rect = Rect::from_min_size(
                Pos2::new(slot.left() + 8.0, slot.top() + 3.0),
                Vec2::new(100.0, 20.0),
            );
            let response = ui
                .interact(
                    caption_rect,
                    ui.id().with("xray-not-converged"),
                    Sense::click(),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text("Open the optimization result, which explains the stopping reason.");
            response.widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::WidgetType::Button,
                    true,
                    "Not converged: view the optimization result",
                )
            });
            // An underline marks the caption as a link, as the Details link of the notice.
            ui.painter().line_segment(
                [
                    Pos2::new(slot.left() + 12.0, slot.top() + 21.0),
                    Pos2::new(slot.left() + 93.0, slot.top() + 21.0),
                ],
                Stroke::new(1.0_f32, WARNING_COLOR),
            );
            if response.hovered() || response.has_focus() {
                ui.painter().rect_stroke(
                    caption_rect,
                    3.0,
                    Stroke::new(1.0_f32, WARNING_COLOR),
                    egui::StrokeKind::Inside,
                );
            }
            if response.clicked() {
                open_result = true;
            }
        }
        let caption_color = if self.severity == Severity::Normal && progress.is_none() && !limited {
            WEAK_TEXT_COLOR
        } else {
            stripe
        };
        let top = slot.top() + 5.0;
        painter.text(
            Pos2::new(slot.left() + 12.0, top + 1.0),
            egui::Align2::LEFT_TOP,
            caption,
            FontId::proportional(12.5),
            caption_color,
        );
        // The caption and the History menu share the left column, so the message has the whole width.
        let history_slot = Rect::from_min_size(
            Pos2::new(slot.left() + 10.0, slot.bottom() - 25.0),
            Vec2::new(96.0, 22.0),
        );
        let inner = Rect::from_min_max(
            Pos2::new(slot.left() + 116.0, top),
            Pos2::new(slot.right() - 8.0, slot.bottom() - 3.0),
        );
        let mut content = ui.new_child(egui::UiBuilder::new().max_rect(inner));
        if let Some((fraction, text)) = progress {
            let spinner = Pos2::new(inner.left() + 7.0, inner.top() + 9.0);
            activity_indicator_at(&content.painter().clone(), spinner, 7.0, self.time);
            let mut job = LayoutJob::default();
            append_text(&mut job, &text, 13.5, TEXT_COLOR);
            job.wrap.max_width = inner.width() - 22.0;
            job.wrap.max_rows = 2;
            let galley = content.painter().layout_job(job);
            let height = galley.size().y;
            content
                .painter()
                .galley(inner.min + Vec2::new(22.0, 0.0), galley, TEXT_COLOR);
            content.add_space(height + 3.0);
            content.add(
                egui::ProgressBar::new(fraction.unwrap_or(0.0))
                    .desired_height(5.0)
                    .desired_width(inner.width())
                    .fill(BOX_COLOR)
                    .animate(false),
            );
        } else {
            let mut job = LayoutJob::default();
            match self
                .status_subject
                .as_deref()
                .and_then(|subject| message.find(subject).map(|at| (subject, at)))
            {
                Some((subject, at)) => {
                    append_text(&mut job, &message[..at], 13.5, text_color);
                    append_label(&mut job, subject, 13.5, text_color);
                    append_text(&mut job, &message[at + subject.len()..], 13.5, text_color);
                }
                None => match message.split_once('\n') {
                    // A message can hold an outcome line and, after a line break, its details.
                    // The outcome line is larger and darker; the details are quieter below it.
                    Some((outcome, details)) if self.severity == Severity::Normal => {
                        // The implication of a limited search is drawn in the warning color.
                        match outcome.strip_suffix(NOT_CONVERGED) {
                            Some(head) => {
                                append_text(&mut job, head, 14.0, Color32::from_gray(10));
                                append_text(&mut job, NOT_CONVERGED, 14.0, WARNING_COLOR);
                            }
                            None => append_text(&mut job, outcome, 14.0, Color32::from_gray(10)),
                        }
                        append_text(&mut job, "\n", 14.0, Color32::from_gray(10));
                        append_text(&mut job, details, 12.5, Color32::from_gray(75));
                    }
                    _ => append_text(&mut job, message, 13.5, text_color),
                },
            }
            job.wrap.max_width = inner.width();
            egui::ScrollArea::vertical()
                .id_salt("xray-status")
                .max_height(inner.height())
                .auto_shrink([false, true])
                .show(&mut content, |ui| {
                    ui.add(egui::Label::new(job).wrap().selectable(true));
                });
        }
        let earlier = self.history.len().saturating_sub(1);
        let mut history = ui.new_child(egui::UiBuilder::new().max_rect(history_slot));
        history
            .menu_button(
                RichText::new(format!("History ({earlier})")).size(12.5),
                |ui| {
                    // The open list shows message ages in seconds, so it repaints while idle.
                    ui.ctx()
                        .request_repaint_after(Duration::from_secs_f64(FRESHNESS_IDLE_INTERVAL));
                    ui.set_min_width(560.0);
                    if earlier == 0 {
                        ui.label(RichText::new("No earlier messages.").color(WEAK_TEXT_COLOR));
                    }
                    egui::ScrollArea::vertical()
                        .max_height(340.0)
                        .show(ui, |ui| {
                            for entry in self.history.iter().skip(1) {
                                let color = match entry.severity {
                                    Severity::Normal => TEXT_COLOR,
                                    Severity::Warning => WARNING_COLOR,
                                    Severity::Error => ERROR_COLOR,
                                };
                                ui.horizontal_top(|ui| {
                                    ui.add_sized(
                                        [72.0, 18.0],
                                        egui::Label::new(
                                            RichText::new(age_text(self.time - entry.time))
                                                .size(12.5)
                                                .color(WEAK_TEXT_COLOR),
                                        ),
                                    );
                                    ui.add(
                                        egui::Label::new(RichText::new(&entry.text).color(color))
                                            .wrap()
                                            .selectable(true),
                                    );
                                });
                                ui.separator();
                            }
                        });
                },
            )
            .response
            .on_hover_text("Show the earlier status messages, newest first.");
        if open_result {
            self.tab = Tab::PostProcessing;
            self.set_inputs_hidden(false);
            ui.ctx().data_mut(|data| {
                data.insert_temp(
                    Id::new("xray-section-jump"),
                    "Optimization result".to_owned(),
                )
            });
        }
    }
    /// Return the completed fraction, when the planned work is known, and the progress text of the running job.
    /// Only the counters that apply to the job kind appear, and each counter names what it counts. An
    /// optimization can stop before its iteration limit, so its text says "at most". The estimate of
    /// the remaining time assumes a constant rate, so the text says "about".
    fn progress_text(&self) -> Option<(Option<f32>, String)> {
        let job = self.worker.progress().ok().flatten()?;
        let running = self.running.as_ref()?;
        let elapsed = job.elapsed_seconds;
        let estimate = |fraction: f32| {
            if fraction > 0.05 && elapsed > 0.15 && fraction < 1.0 {
                let left = elapsed * f64::from((1.0 - fraction) / fraction);
                format!(", about {} left", duration_text(left))
            } else {
                String::new()
            }
        };
        Some(match running.kind {
            JobKind::Projections if running.rows > 0 => {
                let fraction = job.evaluated_rows as f32 / running.rows as f32;
                (
                    Some(fraction),
                    format!(
                        "Updating: {} of {} model evaluations ({:.0} %); {} of {} projections complete; {} elapsed{}",
                        job.evaluated_rows,
                        running.rows,
                        100.0 * fraction,
                        job.completed_pairs,
                        running.pairs,
                        duration_text(elapsed),
                        estimate(fraction)
                    ),
                )
            }
            JobKind::Projections => (
                Some(job.completed_pairs as f32 / running.pairs.max(1) as f32),
                format!(
                    "Selecting stored rows: {} of {} projections complete; {}",
                    job.completed_pairs,
                    running.pairs,
                    duration_text(elapsed)
                ),
            ),
            JobKind::Optimization if self.is_stored() => (
                None,
                format!(
                    "Trimming the box to the stored rows; {}",
                    duration_text(elapsed)
                ),
            ),
            JobKind::Optimization if running.iterations > 0 => (
                Some(job.completed_iterations as f32 / running.iterations as f32),
                format!(
                    "Optimizing: {} of at most {} iterations complete; {} model rows evaluated; {}",
                    job.completed_iterations,
                    running.iterations,
                    job.evaluated_rows,
                    duration_text(elapsed)
                ),
            ),
            JobKind::Optimization => (
                None,
                format!(
                    "Optimizing: {} iterations complete; {} model rows evaluated; {}",
                    job.completed_iterations,
                    job.evaluated_rows,
                    duration_text(elapsed)
                ),
            ),
            JobKind::Relabel => (
                Some(job.completed_pairs as f32 / running.pairs.max(1) as f32),
                format!(
                    "Relabeling the shown samples: {} of {} projections complete; {}",
                    job.completed_pairs,
                    running.pairs,
                    duration_text(elapsed)
                ),
            ),
        })
    }
    /// Draw a short form of the notice about input changes. The complete notice appears on hover.
    fn freshness_badge(&mut self, ui: &mut egui::Ui, slot: Rect, busy: bool) {
        let state = self.freshness_state();
        let (color, text) = match state {
            FreshnessState::NoSamples => (WEAK_TEXT_COLOR, "No samples shown"),
            // Both cases use one phrase. The information mark and the hover text state the
            // difference: undeclared model state can change responses without a visible input change.
            FreshnessState::Unchanged { .. } if self.is_stored() => {
                (SUCCESS_COLOR, "Rows match the current inputs")
            }
            FreshnessState::Unchanged { .. } => (SUCCESS_COLOR, "Samples match the current inputs"),
            FreshnessState::Changed if busy => (BOX_COLOR, "Updating to the current inputs"),
            FreshnessState::Changed => (WARNING_COLOR, "Inputs changed: press Update Plot"),
            FreshnessState::Unknown => (ERROR_COLOR, "Inputs cannot be compared"),
        };
        let mut hover = self.freshness_text().to_owned();
        if state == (FreshnessState::Unchanged { verifiable: false }) {
            hover.push_str(" The model declares no complete record of its internal settings, so equal inputs cannot prove equal responses.");
        }
        // The badge is a button: a click, or Enter with the focus, pins its explanation, so the
        // explanation does not need a pointer that hovers.
        let response = ui
            .allocate_rect(slot, Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("{text}. Details"))
        });
        let pinned = Id::new("xray-freshness-pinned");
        if response.clicked() {
            let open = ui
                .ctx()
                .data(|data| data.get_temp::<bool>(pinned))
                .unwrap_or(false);
            ui.ctx().data_mut(|data| data.insert_temp(pinned, !open));
        }
        if ui
            .ctx()
            .data(|data| data.get_temp::<bool>(pinned))
            .unwrap_or(false)
        {
            egui::Area::new(Id::new("xray-freshness-note"))
                .order(egui::Order::Foreground)
                .pivot(egui::Align2::LEFT_BOTTOM)
                .fixed_pos(slot.left_top() - Vec2::new(0.0, 6.0))
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_max_width(420.0);
                        ui.label(&hover);
                        if ui.button("Close").clicked() {
                            ui.ctx().data_mut(|data| data.insert_temp(pinned, false));
                        }
                    });
                });
        }
        if response.has_focus() {
            ui.painter().rect_stroke(
                slot,
                4.0,
                Stroke::new(1.5_f32, BOX_COLOR),
                egui::StrokeKind::Inside,
            );
        }
        let painter = ui.painter();
        let dot = Pos2::new(slot.left() + 8.0, slot.center().y);
        painter.circle_filled(dot, 5.0, color);
        let mut text = RichText::new(text).color(color);
        if state == FreshnessState::Changed {
            text = text.strong();
        }
        let galley = egui::WidgetText::from(text).into_galley(
            ui,
            Some(egui::TextWrapMode::Wrap),
            slot.width() - 92.0,
            TextStyle::Body,
        );
        let position = Pos2::new(slot.left() + 20.0, slot.center().y - galley.size().y / 2.0);
        let end = position + galley.size();
        painter.galley(position, galley, color);
        // An underlined Details tells that a click opens more than the short form.
        let mut details = LayoutJob::default();
        details.append(
            "Details",
            0.0,
            TextFormat {
                font_id: FontId::proportional(13.0),
                color: BOX_COLOR,
                underline: Stroke::new(1.0_f32, BOX_COLOR),
                ..Default::default()
            },
        );
        let details = painter.layout_job(details);
        painter.galley(
            Pos2::new(end.x + 10.0, slot.center().y - details.size().y / 2.0),
            details,
            BOX_COLOR,
        );
        response.on_hover_text(format!("{hover}\nClick to keep this explanation open."));
    }
    /// Finish the unfinished field when it lost the focus, also when its tab is no longer shown.
    /// Enter, Tab, a click elsewhere, or a tab change finishes the edit, and Escape discards it.
    fn finish_field_edit(&mut self, ctx: &egui::Context) {
        let Some(pending) = &self.fields.pending else {
            return;
        };
        if ctx.memory(|memory| memory.has_focus(pending.id)) {
            return;
        }
        if let Some(pending) = self.fields.pending.take()
            && !ctx.input(|i| i.key_pressed(Key::Escape))
        {
            self.fields
                .finished
                .push(pending.target.with_text(pending.text));
        }
    }
    /// Draw the editable samples per projection, or the read-only row count of stored data, from the right.
    /// While a job runs, the label says that the field holds the requested count, which can differ
    /// from the count of the shown samples.
    fn sample_count(&mut self, ui: &mut egui::Ui, busy: bool) {
        let config = self.session.domain.config();
        if let Some(data) = &config.sample_data {
            ui.label(RichText::new(format!("Stored rows: {}", data.number_rows())).strong())
                .on_hover_text("Number of stored observations. Each plot shows the rows whose other variables lie inside the box.");
            return;
        }
        let shown = config.samples_per_pair.to_string();
        ui.add_enabled_ui(!busy, |ui| {
            number_field(
                ui,
                &mut self.fields,
                Edit::Samples(String::new()),
                &shown,
                80.0,
                FIELD_FONT_SIZE,
                FieldRole::Plain,
                "Set the number of model samples in each projection. More samples show finer detail and take longer.",
            );
        });
        let label = if busy {
            "Requested samples per projection"
        } else {
            "Samples per projection"
        };
        ui.label(RichText::new(label).strong());
    }
    /// Draw the tab selector as a fixed grid of equal buttons, then the current tab.
    /// The grid has three columns, or two in a panel too narrow for 13-point names.
    /// Every tab keeps its position in every mode. A tab without content, such as System Parameters
    /// for stored data, stays in place and is disabled with the reason on hover.
    /// The Settings tab keeps its Apply row above the scrolled content, so the row stays visible.
    fn tabs(&mut self, ui: &mut egui::Ui, busy: bool, edits: &mut Vec<Edit>) {
        let shows_parameters =
            !self.is_stored() && !self.session.domain.config().parameters.is_empty();
        if !shows_parameters && self.tab == Tab::SystemParameters {
            self.tab = Tab::DesignVariable;
        }
        let tabs = [
            (Tab::DesignVariable, "Design Variables"),
            (Tab::SystemParameters, "System Parameters"),
            (Tab::QuantitiesOfInterest, "Quantities of Interest"),
            (Tab::ValuesFromPlot, "Values from Plot"),
            (Tab::PostProcessing, "Post-processing"),
            (Tab::Settings, "Settings"),
        ];
        ui.add_space(6.0);
        let spacing = 4.0;
        // One font size fits the longest name, so no button grows past its column and widens the
        // panel. A narrow panel uses two columns before the names become smaller than 13 points.
        let fitted = |columns: f32| {
            let width = ((ui.available_width() - (columns - 1.0) * spacing) / columns).floor();
            let room = width - 2.0 * ui.spacing().button_padding.x - 4.0;
            let size = tabs
                .iter()
                .map(|(_, name)| {
                    let natural = ui.ctx().fonts_mut(|fonts| {
                        fonts
                            .layout_no_wrap(
                                (*name).to_owned(),
                                FontId::proportional(14.5),
                                TEXT_COLOR,
                            )
                            .size()
                            .x
                    });
                    14.5 * (room / natural).min(1.0)
                })
                .fold(14.5_f32, f32::min)
                .max(10.0);
            (width, size)
        };
        let (mut columns, (mut width, mut size)) = (3, fitted(3.0));
        if size < 13.0 {
            columns = 2;
            (width, size) = fitted(2.0);
        }
        for row in tabs.chunks(columns) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = spacing;
                for (value, name) in row {
                    let selected = self.tab == *value;
                    let mut text = RichText::new(*name).size(size);
                    if selected {
                        text = text.strong().color(BOX_COLOR);
                    }
                    let enabled = *value != Tab::SystemParameters || shows_parameters;
                    let reason = if self.is_stored() {
                        "Stored data has no system parameters: no model runs."
                    } else {
                        "The model declares no system parameters."
                    };
                    if ui
                        .add_enabled_ui(enabled, |ui| {
                            ui.add_sized([width, 30.0], egui::Button::selectable(selected, text))
                        })
                        .inner
                        .on_disabled_hover_text(reason)
                        .clicked()
                    {
                        self.tab = *value;
                    }
                }
            });
            ui.add_space(spacing - ui.spacing().item_spacing.y);
        }
        ui.add_space(4.0);
        ui.separator();
        if self.tab == Tab::Settings {
            ui.add_enabled_ui(!busy, |ui| self.settings_actions(ui));
            let mut links = vec![("Display", "Display"), ("Projection pairs", "Pairs")];
            if !self.is_stored() {
                links.insert(0, ("Model and sampling", "Model"));
                links.push((
                    "Optimization (box solution space optimization, SSO)",
                    "Optimization",
                ));
            }
            if self.tab_overflow {
                section_links(ui, &links);
            }
            ui.separator();
        }
        if self.tab == Tab::DesignVariable {
            self.undo_row(ui, busy);
            ui.separator();
        }
        if self.tab == Tab::PostProcessing && self.tab_overflow {
            section_links(
                ui,
                &[
                    ("Optimization result", "Result"),
                    ("Save results", "Save"),
                    ("Configuration files", "Files"),
                ],
            );
            ui.separator();
        }
        let output = egui::ScrollArea::vertical()
            .auto_shrink(false)
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
            .show(ui, |ui| {
                ui.add_space(2.0);
                if busy {
                    // The values matter during a job, so they stay readable; only editing stops.
                    // Gray field fills and a lock note show the locked state. The note is not a
                    // link, so it uses the text color and not the blue of links and box lines.
                    let visuals = ui.visuals_mut();
                    visuals.disabled_alpha = 0.85;
                    visuals.extreme_bg_color = Color32::from_gray(236);
                    visuals.text_edit_bg_color = Some(Color32::from_gray(236));
                    ui.horizontal(|ui| {
                        let (icon, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                        lock_icon(ui.painter(), icon.center(), Color32::from_gray(70));
                        ui.label(
                            RichText::new(
                                "Inputs are locked. Press Escape or Cancel to stop the job.",
                            )
                            .color(Color32::from_gray(50)),
                        );
                    });
                }
                ui.add_enabled_ui(!busy, |ui| match self.tab {
                    Tab::DesignVariable => self.design_tab(ui, edits),
                    Tab::SystemParameters => self.parameter_tab(ui),
                    Tab::QuantitiesOfInterest => self.quantity_tab(ui, edits),
                    Tab::ValuesFromPlot => self.values_tab(ui),
                    Tab::PostProcessing => self.postprocessing_tab(ui),
                    Tab::Settings => self.settings_tab(ui),
                });
            });
        // Section links appear in the next frame only when the content does not fit the panel.
        self.tab_overflow = output.content_size.y > output.inner_rect.height() + 1.0;
    }
    /// Return the column count of the matrix view, `n - 1` for `n` variables, when the shown
    /// projections form that view, or `None` for a normal grid. The shown projections form it
    /// when their pairs are the matrix pairs of their variables, in matrix order, and their view
    /// is the matrix view. Their view is the current view when the current pairs are the shown
    /// pairs, and otherwise the view that produced them. So a matrix view whose new samples are
    /// not yet computed keeps the normal grid of the shown samples, and a return to an equal
    /// normal pair list shows the normal grid at once. The check copies no configuration, so it
    /// stays cheap for large stored observations.
    fn matrix_columns(&self) -> Option<usize> {
        let result = self.session.projection_result()?;
        let current = self.session.domain.config();
        let shown: Vec<[usize; 2]> = result.projections.iter().map(|p| p.pair).collect();
        let view = if current.projection_pairs() == shown {
            current.projection_view
        } else {
            result.configuration.projection_view
        };
        let n = result.configuration.variables.len();
        (view == crate::ProjectionView::Matrix && shown == crate::domain::matrix_pairs(n))
            .then(|| n.saturating_sub(1))
    }
    /// Return the Fit all grid layout for a panel of `size` with at most `requested` columns, as
    /// the drawn grid chooses it: with the three legend places while the legend shows, and with
    /// the projections alone while it is hidden. `None` means that no grid was drawn.
    fn fit_all_layout(&self, size: Vec2, requested: usize) -> Option<GridLayout> {
        if self.matrix_columns().is_some() {
            return None;
        }
        let (_, count) = self.grid_space?;
        if self.legend_collapsed {
            return projection_grid(size, requested, count.max(1)).ok();
        }
        let band_height = legend_band_height(
            self.legend
                .as_ref()
                .map_or(4, |legend| legend.entries.len()),
            self.text_scale,
        );
        Some(
            fit_layout(
                Rect::from_min_size(Pos2::ZERO, size),
                requested,
                false,
                count,
                LEGEND_COLUMN_WIDTH + 8.0,
                band_height,
            )
            .1,
        )
    }
    /// Draw Undo and Redo. They stay outside the scope that a running job disables, so a disabled
    /// button always looks disabled and states its reason.
    fn undo_row(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.horizontal(|ui| {
            let busy_reason = "A job is running. Undo and Redo apply after it ends.";
            let undo = ui
                .add_enabled(
                    !busy && !self.undo.is_empty(),
                    egui::Button::new("Undo").shortcut_text("Ctrl+Z"),
                )
                .on_hover_text("Restore the bounds before the last field edit, slider move, line drag, or optimization.")
                .on_disabled_hover_text(if busy {
                    busy_reason
                } else {
                    "No earlier bounds are recorded."
                });
            if undo.clicked() {
                self.undo();
            }
            let redo = ui
                .add_enabled(
                    !busy && !self.redo.is_empty(),
                    egui::Button::new("Redo").shortcut_text("Ctrl+Y"),
                )
                .on_hover_text("Apply again the bounds that the last Undo removed.")
                .on_disabled_hover_text(if busy {
                    busy_reason
                } else {
                    "No undone bounds are recorded."
                });
            if redo.clicked() {
                self.redo();
            }
        });
    }
    /// Draw one panel per design variable: four bound fields and one range slider.
    ///
    /// From left to right, the fields are design-space lower, box lower, box upper, and design-space
    /// upper. The box fields are wider and hold blue text, the color of the box in the plots. Each
    /// column uses one font size, the largest that shows every exact value of the column, so the
    /// digits of one column line up. The slider track spans the design space, so it does not change
    /// when a handle moves.
    fn design_tab(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        // A running job disables this scope; the lock note then replaces the editing help.
        if ui.is_enabled() {
            hint(
                ui,
                "A field applies its value on Enter, on Tab, or when you click elsewhere. Escape discards the text. Moving a bound does not run the model.",
            );
        }
        if !self.is_stored() {
            ui.checkbox(
                &mut self.reuse_unchanged_projections,
                "Update Plot keeps the projections whose sampling box did not change",
            )
            .on_hover_text("After an edit of box bounds only, a projection that shows every edited variable keeps its earlier samples and labels, and only the other projections call the model. Use it only for a model whose responses do not depend on the box bounds. The new samples then differ from a full update with the same seed. Off by default.");
        }
        let variables = self.session.domain.config().variables.clone();
        // `draggable_lines_color` colors the box fields and slider ranges as it colors the box in the plots.
        let box_color = field_box_color(&self.session.domain.config().display);
        let spacing = ui.spacing().item_spacing.x;
        let offset = f32::from(GROUP_MARGIN) + 1.0;
        let total = ui.available_width() - 2.0 * offset - 3.0 * spacing;
        let widths = [0.2 * total, 0.3 * total, 0.3 * total, 0.2 * total];
        let values = |v: &crate::DesignVariable| [v.lower, v.box_lower, v.box_upper, v.upper];
        let sizes: Vec<f32> = (0..4)
            .map(|column| {
                variables
                    .iter()
                    .map(|v| fit_font_size(widths[column], &exact_text(values(v)[column])))
                    .fold(FIELD_FONT_SIZE, f32::min)
            })
            .collect();
        let long = widths[0] >= 116.0;
        let headers = [
            (
                if long {
                    "Design space lower"
                } else {
                    "Space lower"
                },
                WEAK_TEXT_COLOR,
                "Lowest explored value. The plot axes span the design space.",
            ),
            (
                "Box lower",
                box_color,
                "Lowest value of the solution box. Hidden variables are sampled inside the box.",
            ),
            (
                "Box upper",
                box_color,
                "Highest value of the solution box. Hidden variables are sampled inside the box.",
            ),
            (
                if long {
                    "Design space upper"
                } else {
                    "Space upper"
                },
                WEAK_TEXT_COLOR,
                "Highest explored value. The plot axes span the design space.",
            ),
        ];
        ui.horizontal(|ui| {
            ui.add_space(offset);
            for ((text, color, tooltip), width) in headers.into_iter().zip(widths) {
                ui.add_sized(
                    [width, 18.0],
                    egui::Label::new(RichText::new(text).size(12.5).strong().color(color)),
                )
                .on_hover_text(tooltip);
            }
        });
        self.slider_rects.clear();
        self.slider_handles.clear();
        // While the samples describe earlier inputs, the producing bounds mark the edited fields.
        let shown_bounds = self
            .session
            .projection_result()
            .filter(|_| !self.projections_fresh())
            .map(|result| bounds_of(&result.configuration))
            .filter(|bounds| bounds.len() == variables.len());
        for (i, v) in variables.iter().enumerate() {
            let description = if v.description.is_empty() {
                String::new()
            } else {
                format!("{}\n", v.description)
            };
            group(ui, |ui| {
                let fields = [
                    (
                        false,
                        false,
                        "Set the lowest explored value. The plot axes span the design space.",
                    ),
                    (
                        true,
                        false,
                        "Set the lowest solution-box value. Hidden plot coordinates are sampled within this box.",
                    ),
                    (
                        true,
                        true,
                        "Set the highest solution-box value. Hidden plot coordinates are sampled within this box.",
                    ),
                    (
                        false,
                        true,
                        "Set the highest explored value. The plot axes span the design space.",
                    ),
                ];
                let targets: Vec<Edit> = fields
                    .iter()
                    .map(|(is_box, upper, _)| {
                        let (variable, upper, text) = (i, *upper, String::new());
                        if *is_box {
                            Edit::BoxBound {
                                variable,
                                upper,
                                text,
                            }
                        } else {
                            Edit::SpaceBound {
                                variable,
                                upper,
                                text,
                            }
                        }
                    })
                    .collect();
                let ids: Vec<Id> = targets.iter().map(field_id).collect();
                match self.fields.rejected_note(&ids) {
                    Some(note) => {
                        let names = [
                            "Design-space lower bound",
                            "Box lower bound",
                            "Box upper bound",
                            "Design-space upper bound",
                        ];
                        let field = self
                            .fields
                            .rejected
                            .as_ref()
                            .and_then(|r| ids.iter().position(|id| *id == r.id))
                            .map_or("Field", |k| names[k]);
                        // The row keeps one line: the note shows the reason, and the field hover
                        // and the status field show the whole message.
                        let short = format!("✖ {field} not applied: {}", first_sentence(note));
                        let full = format!("{field} not applied: {note}");
                        ui.horizontal_wrapped(|ui| {
                            let response = ui.label(label_layout(&v.label(), 15.5, TEXT_COLOR));
                            if !v.description.is_empty() {
                                response.on_hover_text(&v.description);
                            }
                            ui.label(RichText::new(short).color(ERROR_COLOR))
                                .on_hover_text(full);
                        });
                    }
                    None => title_row(ui, &v.label(), &v.description),
                }
                ui.horizontal(|ui| {
                    for (column, ((is_box, _, role), target)) in
                        fields.iter().zip(&targets).enumerate()
                    {
                        let response = number_field(
                            ui,
                            &mut self.fields,
                            target.clone(),
                            &exact_text(values(v)[column]),
                            widths[column],
                            sizes[column],
                            if *is_box {
                                FieldRole::Box(box_color)
                            } else {
                                FieldRole::Plain
                            },
                            &format!("{description}{role}"),
                        );
                        if let Some(shown) = shown_bounds.as_ref().and_then(|b| b.get(i))
                            && shown[column] != values(v)[column]
                        {
                            let mark = Rect::from_min_size(
                                response.rect.left_top() + Vec2::new(1.0, 2.0),
                                Vec2::new(4.0, response.rect.height() - 4.0),
                            );
                            ui.painter().rect_filled(mark, 2.0, WARNING_COLOR);
                            response.on_hover_text(format!(
                                "Edited: the shown samples used {}.",
                                exact_text(shown[column])
                            ));
                        }
                    }
                });
                let edited = shown_bounds
                    .as_ref()
                    .and_then(|b| b.get(i))
                    .map_or([false; 2], |shown| {
                        [shown[1] != v.box_lower, shown[2] != v.box_upper]
                    });
                let (rect, handles, moved) = range_slider(
                    ui,
                    i,
                    [v.lower, v.upper],
                    [v.box_lower, v.box_upper],
                    edited,
                    &mut self.active_handle,
                    box_color,
                );
                self.slider_rects.push(rect);
                self.slider_handles.push(handles);
                if let Some([lower, upper]) = moved {
                    edits.push(Edit::BoxInterval {
                        variable: i,
                        lower,
                        upper,
                    });
                }
            });
        }
    }
    /// Draw the model summary and one row per constant parameter: name, value, and description.
    /// The summary names the model and the work that one plot update needs.
    fn parameter_tab(&mut self, ui: &mut egui::Ui) {
        let config = self.session.domain.config();
        let summary = [
            (
                "Model",
                format!("{} v{}", config.evaluator_id, config.evaluator_version),
            ),
            (
                "Sampling policy",
                format!(
                    "{} v{}",
                    config.projection_sampling.id, config.projection_sampling.version
                ),
            ),
            ("Projections", config.projection_pairs().len().to_string()),
            (
                "Model evaluations per update",
                // Pairs that reuse the samples of an equivalent pair evaluate nothing.
                config.plan_workload().map_or_else(
                    |_| "unavailable".to_owned(),
                    |plan| plan.evaluation_count.to_string(),
                ),
            ),
        ];
        section(ui, "Model", |ui| {
            settings_grid(ui, "xray-model-summary", |ui| {
                for (label, value) in summary {
                    ui.label(RichText::new(label).color(WEAK_TEXT_COLOR));
                    ui.label(value);
                    ui.end_row();
                }
            });
            hint(ui, "Change the model and the sampling in Settings.");
        });
        let parameters = self.session.domain.config().parameters.clone();
        let size = parameters
            .iter()
            .map(|p| fit_font_size(140.0, &exact_text(p.value)))
            .fold(FIELD_FONT_SIZE, f32::min);
        let mut ids = Vec::new();
        section(ui, "Constant parameters", |ui| {
            hint(
                ui,
                "Every model call receives these constant values. A changed value makes the shown samples historical until Update Plot.",
            );
            fit_width(ui, "xray-parameters-scroll", |ui| {
                egui::Grid::new("xray-parameters")
                    .num_columns(3)
                    .spacing([12.0, 8.0])
                    .show(ui, |ui| {
                        for (i, p) in parameters.iter().enumerate() {
                            ui.label(label_layout(&with_unit(&p.name, &p.unit), 14.5, TEXT_COLOR));
                            let target = Edit::Parameter {
                                parameter: i,
                                text: String::new(),
                            };
                            ids.push(field_id(&target));
                            number_field(
                                ui,
                                &mut self.fields,
                                target,
                                &exact_text(p.value),
                                140.0,
                                size,
                                FieldRole::Plain,
                                "Set the constant value that every model call receives.",
                            );
                            ui.label(label_layout(&p.description, 14.0, WEAK_TEXT_COLOR));
                            ui.end_row();
                        }
                    });
            });
            rejected_note(ui, &self.fields, &ids);
        });
    }
    /// Draw one panel per quantity: active checkbox, lower and upper limit, and violation color.
    /// One header row names the columns for all panels. Each panel shows the violation text that the
    /// legend uses. Physical feasibility quantities follow without a checkbox, because they always stay active.
    fn quantity_tab(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        hint(
            ui,
            "A design is good when it meets every active requirement. -Inf removes the lower limit, and Inf removes the upper limit. A color changes only the display.",
        );
        if !self.is_stored() {
            let edits_text = if self
                .registry
                .limit_independent_measures(self.session.domain.config())
            {
                "activation or limit"
            } else {
                "activation"
            };
            ui.checkbox(
                &mut self.relabel_retained_samples,
                format!("Update Plot relabels the shown samples after {edits_text} edits"),
            )
            .on_hover_text("No model call: the plots keep the earlier samples, seed, and model evaluation counts, with new labels for the current requirements. A bound, pair, or parameter edit still draws new samples. Off by default.");
        }
        let config = self.session.domain.config();
        let groups = [
            (false, config.quantities.clone()),
            (true, config.physical_quantities.clone()),
        ];
        let offset = f32::from(GROUP_MARGIN) + 1.0;
        let spacing = ui.spacing().item_spacing.x;
        let check_width = 56.0;
        let color_width = 56.0;
        let width =
            ((ui.available_width() - 2.0 * offset - check_width - color_width - 3.0 * spacing)
                / 2.0)
                .clamp(60.0, 200.0);
        let size = groups
            .iter()
            .flat_map(|(_, quantities)| quantities)
            .flat_map(|q| [q.lower, q.upper])
            .map(|value| fit_font_size(width, &exact_text(value)))
            .fold(FIELD_FONT_SIZE, f32::min);
        let header = |ui: &mut egui::Ui, first: &str| {
            ui.horizontal(|ui| {
                ui.add_space(offset);
                for (text, w) in [
                    (first, check_width),
                    ("Lower limit", width),
                    ("Upper limit", width),
                    ("Color", color_width),
                ] {
                    ui.add_sized(
                        [w, 18.0],
                        egui::Label::new(
                            RichText::new(text)
                                .size(12.5)
                                .strong()
                                .color(WEAK_TEXT_COLOR),
                        ),
                    );
                }
            });
        };
        for (physical, quantities) in groups {
            if quantities.is_empty() {
                continue;
            }
            if physical {
                section_heading(ui, "Physical feasibility requirements");
                hint(
                    ui,
                    "These requirements always apply. A design that violates one is physically infeasible.",
                );
            }
            header(ui, if physical { "" } else { "Active" });
            for (i, q) in quantities.iter().enumerate() {
                let description = if q.description.is_empty() {
                    String::new()
                } else {
                    format!("{}\n", q.description)
                };
                group(ui, |ui| {
                    title_row(ui, &with_unit(&q.display_name, &q.unit), &q.description);
                    if !q.violation_text.is_empty() {
                        ui.label(
                            RichText::new(format!("Violation: {}", q.violation_text))
                                .color(WEAK_TEXT_COLOR),
                        );
                    }
                    let targets: Vec<Edit> = [false, true]
                        .into_iter()
                        .map(|upper| Edit::Limit {
                            physical,
                            quantity: i,
                            upper,
                            text: String::new(),
                        })
                        .collect();
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(check_width, FIELD_HEIGHT),
                            egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                            |ui| {
                                if physical {
                                    ui.label(RichText::new("always").color(WEAK_TEXT_COLOR))
                                        .on_hover_text(
                                            "Physical feasibility requirements always apply.",
                                        );
                                } else {
                                    let mut active = q.active;
                                    let response = ui.checkbox(&mut active, "").on_hover_text(format!(
                                        "{description}Apply this requirement. Physical feasibility requirements and model rejection (+Inf deficit) stay active."
                                    ));
                                    if response.changed() {
                                        edits.push(Edit::Active { quantity: i, active });
                                    }
                                }
                            },
                        );
                        for ((value, extreme), target) in [(q.lower, "lowest"), (q.upper, "highest")]
                            .into_iter()
                            .zip(&targets)
                        {
                            number_field(
                                ui,
                                &mut self.fields,
                                target.clone(),
                                &exact_text(value),
                                width,
                                size,
                                FieldRole::Plain,
                                &format!(
                                    "{description}Set the {extreme} accepted value. -Inf removes the lower limit, and Inf removes the upper limit."
                                ),
                            );
                        }
                        ui.allocate_ui_with_layout(
                            Vec2::new(color_width, FIELD_HEIGHT),
                            egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                            |ui| {
                                let mut color = q.violation_color;
                                let response = ui
                                    .color_edit_button_srgb(&mut color)
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text(format!(
                                        "{description}Click to choose the display color for a violation of this requirement. The color does not change which designs are good."
                                    ));
                                let border = if response.hovered() {
                                    Stroke::new(2.0_f32, BOX_COLOR)
                                } else {
                                    Stroke::new(1.0_f32, Color32::from_gray(120))
                                };
                                ui.painter().rect_stroke(
                                    response.rect,
                                    2.0,
                                    border,
                                    egui::StrokeKind::Outside,
                                );
                                if !physical {
                                    let mut shapes = Vec::new();
                                    push_marker(
                                        &mut |shape| shapes.push(shape),
                                        response.rect.center(),
                                        MarkerLook::native(violation_marker(i), Color32::WHITE),
                                        1.7,
                                    );
                                    ui.painter().extend(shapes);
                                }
                                if response.changed() {
                                    edits.push(Edit::Color {
                                        physical,
                                        quantity: i,
                                        color,
                                    });
                                }
                            },
                        );
                    });
                    let ids: Vec<Id> = targets.iter().map(field_id).collect();
                    rejected_note(ui, &self.fields, &ids);
                });
            }
        }
    }
    /// Return the label and value of each row of the Values from Plot tab.
    /// Normalized deficits have no physical unit, so their labels omit the unit, and their values say so.
    /// Model response and physical feasibility are separate rows: a model rejection is not a requirement
    /// violation, and a physically infeasible sample is not a bad one.
    pub fn selected_rows(&self) -> Vec<(String, String)> {
        let live = self.session.domain.config();
        let config = self
            .session
            .projection_result()
            .map_or_else(|| live.clone(), |r| r.configuration.with_display_from(live));
        let selected = self.session.selected();
        let mut rows = Vec::new();
        for (i, v) in config.variables.iter().enumerate() {
            let value = selected
                .and_then(|s| s.values.get(i))
                .map(|x| exact_text(*x));
            rows.push((
                format!("{} :", v.label()),
                value.unwrap_or_else(|| "N/A".into()),
            ));
        }
        for (i, q) in config.quantities.iter().enumerate() {
            let measure = selected.and_then(|s| s.performance_measure.get(i));
            let deficit = selected.and_then(|s| s.performance_deficit.get(i));
            rows.push(match (measure, deficit) {
                (Some(measure), _) => (
                    format!("{} :", with_unit(&q.display_name, &q.unit)),
                    exact_text(*measure),
                ),
                (None, Some(deficit)) => (
                    format!("{} :", q.display_name),
                    format!("Deficit (dimensionless): {}", exact_text(*deficit)),
                ),
                (None, None) => (
                    format!("{} :", with_unit(&q.display_name, &q.unit)),
                    "N/A".into(),
                ),
            });
        }
        let stored = self.is_stored();
        let (response, physical) =
            selected.map_or(("unavailable", "unavailable"), |s| s.response_states());
        rows.push((
            if stored {
                "Stored response:"
            } else {
                "Model response:"
            }
            .into(),
            response.into(),
        ));
        rows.push(("Physical feasibility:".into(), physical.into()));
        rows
    }
    /// Draw the classification and the values of the selected sample. The user can select and copy the values.
    ///
    /// The classification comes from the labels of the projection that holds the sample, so it equals
    /// the marker of that sample. Each requirement row compares the sample's deficit with zero: a
    /// nonpositive deficit meets the requirement, a positive deficit violates it, and positive infinity
    /// means that the model rejected the design. The limit column shows the configured limits.
    /// Below the values, the class counts of the selected projection state how many of its samples
    /// the plot shows as each legend class.
    fn values_tab(&mut self, ui: &mut egui::Ui) {
        let Some(selected) = self.session.selected().cloned() else {
            hint(
                ui,
                "Click a sample in any projection to inspect it. On the other tabs, Ctrl+click a sample. The nearest sample in that projection is selected, and its full design and its responses appear here.",
            );
            if !self.projections_fresh() {
                ui.label(
                    RichText::new("Selection needs samples that describe the current inputs. Press Update Plot first.")
                        .color(WARNING_COLOR),
                );
            }
            return;
        };
        let Some(result) = self.session.projection_result() else {
            return;
        };
        let live = self.session.domain.config();
        let config = result.configuration.with_display_from(live);
        let Some(projection) = result.projections.get(selected.projection_index) else {
            return;
        };
        let r = selected.sample_index;
        let [a, b] = projection.pair;
        let stored = self.is_stored();
        let valid_word = self.valid_word();
        // The legend and the plot markers use these same labels.
        let labels = projection.row_labels(r);
        let (verdict, color) = if labels.model_rejected {
            (
                if stored {
                    "Rejected row: a response is +Inf".to_owned()
                } else {
                    "Rejected by the model: a response is +Inf".to_owned()
                },
                Color32::from_rgb(REJECTED_COLOR[0], REJECTED_COLOR[1], REJECTED_COLOR[2]),
            )
        } else {
            let good = labels.is_good_performance;
            let feasible = labels.is_physically_feasible;
            let violated: Vec<&str> = config
                .quantities
                .iter()
                .zip(&selected.performance_deficit)
                .zip(&projection.performance_active)
                .filter(|((_, deficit), active)| **active && **deficit > 0.0)
                .map(|((q, _), _)| shown_name(&q.display_name, &q.name))
                .collect();
            match (good, feasible) {
                (true, true) => (
                    format!("{} design", capitalized(valid_word)),
                    Color32::from_rgb(VALID_COLOR[0], VALID_COLOR[1], VALID_COLOR[2]),
                ),
                (true, false) => (
                    "Good design, but physically infeasible".to_owned(),
                    WARNING_COLOR,
                ),
                (false, feasible) => (
                    format!(
                        "Bad design: violates {}{}",
                        if violated.is_empty() {
                            "a requirement".to_owned()
                        } else {
                            violated.join(", ")
                        },
                        if feasible || config.physical_quantities.is_empty() {
                            ""
                        } else {
                            "; physically infeasible"
                        }
                    ),
                    ERROR_COLOR,
                ),
            }
        };
        let rows = self.selected_rows();
        let mut copied = None;
        group(ui, |ui| {
            // The texts wrap beside the button, so a long name never widens the side panel.
            let button_width = 120.0;
            ui.horizontal(|ui| {
                let mut job = label_layout(&verdict, 16.0, color);
                job.wrap.max_width = (ui.available_width() - button_width).max(120.0);
                ui.label(job);
                ui.with_layout(egui::Layout::right_to_left(Align::Min), |ui| {
                    let response = ui
                        .button("Copy sample")
                        .on_hover_text("Copy the classification, the design, and the responses as tab-separated text.");
                    if response.clicked() {
                        copied = Some(());
                    }
                    copied_feedback(ui, &response, response.clicked());
                });
            });
            let mut job = LayoutJob::default();
            append_text(
                &mut job,
                &format!("Sample {} of projection ", r + 1),
                14.0,
                WEAK_TEXT_COLOR,
            );
            append_label(
                &mut job,
                &config.variables[a].label(),
                14.0,
                WEAK_TEXT_COLOR,
            );
            append_text(&mut job, " × ", 14.0, WEAK_TEXT_COLOR);
            append_label(
                &mut job,
                &config.variables[b].label(),
                14.0,
                WEAK_TEXT_COLOR,
            );
            job.wrap.max_width = ui.available_width();
            ui.label(job);
        });
        let copied = copied.map(|()| {
            let mut text = format!("Sample\t{}\nClassification\t{verdict}\n", r + 1);
            for (label, value) in &rows {
                text.push_str(&format!(
                    "{}\t{value}\n",
                    label.trim_end_matches([':', ' '])
                ));
            }
            text
        });
        section_heading(ui, "Design");
        let variable_count = config.variables.len();
        // Padding aligns the decimal points of each column; the values keep every digit.
        let design_values = aligned_numbers(
            &rows[..variable_count]
                .iter()
                .map(|row| row.1.clone())
                .collect::<Vec<_>>(),
        );
        let design_width = number_column_width(design_values.iter().map(String::as_str));
        let response_values: Vec<String> = [
            (&selected.performance_measure, &selected.performance_deficit),
            (&selected.physical_measure, &selected.physical_deficit),
        ]
        .into_iter()
        .flat_map(|(measures, deficits)| {
            (0..deficits.len().max(measures.len())).map(|i| {
                measures
                    .get(i)
                    .or_else(|| deficits.get(i))
                    .map_or_else(|| "N/A".to_owned(), |x| exact_text(*x))
            })
        })
        .collect();
        let response_values = aligned_numbers(&response_values);
        let response_width = number_column_width(response_values.iter().map(String::as_str));
        group(ui, |ui| {
            fit_width(ui, "xray-values-design-scroll", |ui| {
                egui::Grid::new("xray-values-design")
                    .num_columns(2)
                    .spacing([24.0, 6.0])
                    .show(ui, |ui| {
                        for (i, v) in config.variables.iter().enumerate() {
                            ui.label(label_layout(&v.label(), 14.0, TEXT_COLOR));
                            number_cell(ui, &design_values[i], design_width);
                            ui.end_row();
                        }
                    });
            });
        });
        section_heading(ui, "Responses");
        // A model can return deficits without raw measures. A deficit is dimensionless, so a row
        // without its measure names the deficit and shows no unit.
        let deficit_only =
            selected.performance_measure.is_empty() && selected.physical_measure.is_empty();
        group(ui, |ui| {
            fit_width(ui, "xray-values-responses-scroll", |ui| {
                egui::Grid::new("xray-values-responses")
                .num_columns(4)
                .spacing([20.0, 6.0])
                .show(ui, |ui| {
                    for text in [
                        "Quantity",
                        if deficit_only { "Deficit" } else { "Value" },
                        "Limits",
                        "Requirement",
                    ] {
                        ui.label(RichText::new(text).size(13.0).color(Color32::from_gray(50)));
                    }
                    ui.end_row();
                    let groups = [
                        (
                            &config.quantities,
                            &selected.performance_measure,
                            &selected.performance_deficit,
                            Some(&projection.performance_active),
                        ),
                        (
                            &config.physical_quantities,
                            &selected.physical_measure,
                            &selected.physical_deficit,
                            None,
                        ),
                    ];
                    let mut row = 0;
                    for (quantities, measures, deficits, active) in groups {
                        for (i, q) in quantities.iter().enumerate() {
                            if measures.get(i).is_some() {
                                ui.label(label_layout(
                                    &with_unit(&q.display_name, &q.unit),
                                    14.0,
                                    TEXT_COLOR,
                                ));
                            } else {
                                ui.label(label_layout(
                                    &format!("{} (deficit)", q.display_name),
                                    14.0,
                                    TEXT_COLOR,
                                ))
                                .on_hover_text("The model returned no raw measure, so the value is the dimensionless deficit.");
                            }
                            let value = response_values.get(row).map_or("N/A", String::as_str);
                            row += 1;
                            number_cell(ui, value, response_width);
                            ui.label(RichText::new(limits_text(q.lower, q.upper)).color(WEAK_TEXT_COLOR))
                                .on_hover_text("Configured limits. The requirement column comes from the model deficit: a nonpositive deficit meets the requirement.");
                            let is_active =
                                active.is_none_or(|flags| flags.get(i).copied().unwrap_or(true));
                            let (state, color) = match deficits.get(i) {
                                None => ("unavailable", WEAK_TEXT_COLOR),
                                Some(d) if *d == f64::INFINITY => (
                                    "rejected",
                                    Color32::from_rgb(
                                        REJECTED_COLOR[0],
                                        REJECTED_COLOR[1],
                                        REJECTED_COLOR[2],
                                    ),
                                ),
                                Some(_) if !is_active => ("not applied", WEAK_TEXT_COLOR),
                                Some(d) if *d <= 0.0 => ("met", SUCCESS_COLOR),
                                Some(_) => ("violated", ERROR_COLOR),
                            };
                            ui.label(RichText::new(state).strong().color(color));
                            ui.end_row();
                        }
                    }
                });
            });
        });
        section_heading(ui, "Response states");
        group(ui, |ui| {
            fit_width(ui, "xray-values-states-scroll", |ui| {
                egui::Grid::new("xray-values-states")
                    .num_columns(2)
                    .spacing([24.0, 6.0])
                    .show(ui, |ui| {
                        for (label, value) in &rows[variable_count + config.quantities.len()..] {
                            ui.label(label.trim_end_matches(':'));
                            ui.label(RichText::new(value).strong());
                            ui.end_row();
                        }
                    });
            });
        });
        // Dense markers can hide a small class, so the counts of the inspected projection stand
        // beside its samples. They come from the legend scan of the same evidence.
        let identity = evidence_identity(&self.session, result);
        if let Some(legend) = self
            .legend
            .as_ref()
            .filter(|legend| legend.evidence == identity)
            && let Some(counts) = legend.class_counts.get(selected.projection_index)
        {
            section_heading(ui, "Classes in this projection");
            let total = projection.len();
            let rule = marker_sentence(config.marker_criterion, stored);
            group(ui, |ui| {
                hint(
                    ui,
                    &format!(
                        "The plotted class of each of the {total} {}.{rule} {CLASS_EMPHASIS}",
                        if stored { "rows" } else { "samples" },
                    ),
                );
                let mut result = (None, None);
                fit_width(ui, "xray-values-classes-scroll", |ui| {
                    result = class_table(
                        ui,
                        "xray-values-classes",
                        &legend.entries,
                        counts,
                        total,
                        false,
                    );
                });
                let (pointed, kept) = result;
                self.card_emphasis = pointed;
                if let Some(class) = kept {
                    self.kept_emphasis = (self.kept_emphasis != Some(class)).then_some(class);
                }
            });
        }
        if let Some(text) = copied {
            ui.ctx().copy_text(text);
        }
    }
    /// Draw the optimization result first, then the save commands, then the configuration files.
    ///
    /// The result shows its stopping reason with a visible explanation of what it implies, its work
    /// counts, and the box before the optimization beside the box that it found. Numbers there have
    /// four significant digits; the exact values appear on hover, and a click copies them. Each path
    /// field has a Browse button.
    fn postprocessing_tab(&mut self, ui: &mut egui::Ui) {
        let mut browse = None;
        section(ui, "Optimization result", |ui| {
            let Some(result) = self.session.optimization_result() else {
                ui.label(
                    RichText::new("No optimization result. Press Optimize (O) to search for a larger box of good designs.")
                        .color(WEAK_TEXT_COLOR),
                );
                return;
            };
            let current = self.optimization_fresh();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Optimization stopped: {}",
                        termination_text(result.termination_reason)
                    ))
                    .size(15.5)
                    .strong(),
                );
                // A search that ended before its stopping test carries a warning mark, so the
                // limit is not read as convergence.
                if termination_implication(result.termination_reason) == NOT_CONVERGED {
                    egui::Frame::new()
                        .fill(WARNING_FILL)
                        .stroke(Stroke::new(1.0_f32, WARNING_COLOR))
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.label(RichText::new("Not converged").color(WARNING_COLOR).strong())
                        });
                }
            });
            // The stopping reason decides how far the box can be trusted, so its meaning stays
            // visible below it and does not need a pointer.
            ui.add(
                egui::Label::new(
                    RichText::new(termination_explanation(result.termination_reason))
                        .color(Color32::from_gray(45)),
                )
                .wrap(),
            );
            ui.add_space(2.0);
            let rows = [
                ("Iterations", result.n_iterations.to_string()),
                ("Model evaluations", result.evaluated_rows.to_string()),
                ("Time", duration_text(result.elapsed_seconds)),
            ];
            let diagnostics_available = result.diagnostics.is_some();
            let width = number_column_width(rows.iter().map(|row| row.1.as_str()));
            egui::Grid::new("xray-optimization")
                .num_columns(2)
                .spacing([24.0, 6.0])
                .show(ui, |ui| {
                    for (label, value) in rows {
                        ui.label(RichText::new(label).color(WEAK_TEXT_COLOR));
                        number_cell(ui, &value, width);
                        ui.end_row();
                    }
                    ui.label(RichText::new("Inputs").color(WEAK_TEXT_COLOR));
                    if current {
                        ui.label(RichText::new("current").strong().color(SUCCESS_COLOR));
                    } else {
                        ui.label(
                            RichText::new("historical: inputs changed after this result")
                                .strong()
                                .color(WARNING_COLOR),
                        );
                    }
                    ui.end_row();
                });
            ui.add_space(4.0);
            egui::CollapsingHeader::new(RichText::new("Box before and after").strong())
                .id_salt("xray-box-change")
                .default_open(true)
                .show(ui, |ui| {
                    hint(
                        ui,
                        "Rounded to four significant digits. Click an interval to copy its exact bounds.",
                    );
                    // Each row holds the variable label and, for the box before and the box found,
                    // the rounded interval and its exact text. The rounded text of a variable
                    // shares the power of ten of its plot axes.
                    let rows: Vec<(String, [(LayoutJob, String); 2])> = result
                        .configuration
                        .variables
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| {
                            let lower = *result.candidate_lower.get(i)?;
                            let upper = *result.candidate_upper.get(i)?;
                            let exponent = axis_ticks(v.lower, v.upper, 5).exponent;
                            let scale = 10_f64.powi(exponent);
                            let cell = |low: f64, high: f64| {
                                let mut job = LayoutJob::default();
                                job.append(
                                    &format!(
                                        "[{}, {}]",
                                        compact_number(low / scale),
                                        compact_number(high / scale)
                                    ),
                                    0.0,
                                    TextFormat {
                                        font_id: FontId::monospace(13.0),
                                        color: TEXT_COLOR,
                                        ..Default::default()
                                    },
                                );
                                if exponent != 0 {
                                    append_label(
                                        &mut job,
                                        &format!(" ×10^{{{exponent}}}"),
                                        13.0,
                                        TEXT_COLOR,
                                    );
                                }
                                (job, format!("[{}, {}]", exact_text(low), exact_text(high)))
                            };
                            Some((
                                v.label(),
                                [cell(v.box_lower, v.box_upper), cell(lower, upper)],
                            ))
                        })
                        .collect();
                    // One width per column puts the copy icons of a column in one line.
                    let widths: [f32; 2] = [0, 1].map(|column| {
                        rows.iter()
                            .map(|(_, cells)| {
                                ui.painter().layout_job(cells[column].0.clone()).size().x
                            })
                            .fold(0.0, f32::max)
                    });
                    fit_width(ui, "xray-box-change-scroll", |ui| {
                        egui::Grid::new("xray-box-change-grid")
                            .num_columns(3)
                            .spacing([18.0, 4.0])
                            .show(ui, |ui| {
                                for text in ["Variable", "Box before", "Box found"] {
                                    ui.label(
                                        RichText::new(text)
                                            .size(13.0)
                                            .color(Color32::from_gray(50)),
                                    );
                                }
                                ui.end_row();
                                for (label, cells) in rows {
                                    ui.label(label_layout(&label, 14.0, TEXT_COLOR));
                                    for ((job, exact), width) in cells.into_iter().zip(widths) {
                                        // A painted cell keeps the text at the left edge, so the
                                        // icons of one column line up. Hover and focus draw the
                                        // frame of a button.
                                        let (rect, response) = ui.allocate_exact_size(
                                            Vec2::new(width + 34.0, ui.spacing().interact_size.y),
                                            Sense::click(),
                                        );
                                        let response = response
                                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                                            .on_hover_text(format!(
                                                "Exact: {exact}. Click to copy the exact interval."
                                            ));
                                        response.widget_info(|| {
                                            egui::WidgetInfo::labeled(
                                                egui::WidgetType::Button,
                                                true,
                                                format!("Copy {exact}"),
                                            )
                                        });
                                        if response.hovered() || response.has_focus() {
                                            let visuals = ui.style().interact(&response);
                                            ui.painter().rect(
                                                rect,
                                                visuals.corner_radius,
                                                visuals.weak_bg_fill,
                                                visuals.bg_stroke,
                                                egui::StrokeKind::Inside,
                                            );
                                        }
                                        let galley = ui.painter().layout_job(job);
                                        ui.painter().galley(
                                            Pos2::new(
                                                rect.left() + 4.0,
                                                rect.center().y - galley.size().y / 2.0,
                                            ),
                                            galley,
                                            TEXT_COLOR,
                                        );
                                        copy_icon(
                                            ui.painter(),
                                            Pos2::new(
                                                response.rect.right() - 11.0,
                                                response.rect.center().y,
                                            ),
                                        );
                                        if response.clicked() {
                                            ui.ctx().copy_text(exact);
                                        }
                                        copied_feedback(ui, &response, response.clicked());
                                    }
                                    ui.end_row();
                                }
                            });
                    });
                });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(egui::Button::new(
                        RichText::new("Discard optimization result").color(ERROR_COLOR),
                    ))
                    .on_hover_text("Remove the optimization result and its input record. A later save then holds no optimization result. The box, the samples, and their evaluation stay.")
                    .clicked()
                {
                    self.session.discard_optimization();
                    self.freshness = None;
                    self.set_status(
                        "Optimization result discarded: current box and projections preserved",
                        Severity::Normal,
                    );
                }
                ui.label(
                    RichText::new("Removes the stored record only. The box and the plots stay.")
                        .color(WEAK_TEXT_COLOR),
                );
            });
            ui.add_space(8.0);
            ui.label(RichText::new("Diagnostic archive (new file)").strong());
            if path_row(ui, &mut self.diagnostic_path, "optimization.xray.zip") {
                browse = Some(BrowseTarget::Diagnostic);
            }
            if ui
                .add_enabled(
                    diagnostics_available,
                    egui::Button::new("Save optimization diagnostics"),
                )
                .on_hover_text("Write the retained native optimization arrays to a new archive file.")
                .on_disabled_hover_text("This result kept no native diagnostics. Enable them in Settings, Optimization, before Optimize.")
                .clicked()
            {
                match self.session.export_diagnostics(&self.diagnostic_path) {
                    Ok(()) => {
                        let saved =
                            format!("Save completed: diagnostics in {}", self.diagnostic_path);
                        self.set_status(saved, Severity::Normal);
                    }
                    Err(error) => self.record_error(error),
                }
            }
            hint(
                ui,
                "The archive keeps exact arrays and marks unavailable fields. It contains no executable model or continuation state.",
            );
        });
        section(ui, "Save results", |ui| {
            ui.label(RichText::new("Results folder").strong());
            if path_row(ui, &mut self.save_root, "RESULTS/XRay") {
                browse = Some(BrowseTarget::SaveRoot);
            }
            let resolved = std::path::absolute(&self.save_root)
                .map_or_else(|_| self.save_root.clone(), |p| p.display().to_string());
            hint(ui, "Each save writes a new folder XRay-<time> inside:");
            // The path breaks after its separators, so no folder name splits.
            let font = FontId::monospace(12.5);
            let advance = ui
                .painter()
                .layout_no_wrap("0".to_owned(), font.clone(), TEXT_COLOR)
                .size()
                .x;
            let limit = ((ui.available_width() / advance).floor() as usize).max(8);
            let galley = ui
                .painter()
                .layout_no_wrap(wrap_path(&resolved, limit), font, TEXT_COLOR);
            let (rect, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
            ui.painter().galley(rect.min, galley, TEXT_COLOR);
            let response = ui
                .button("Copy path")
                .on_hover_text("Copy the complete results folder path.");
            if response.clicked() {
                ui.ctx().copy_text(resolved.clone());
            }
            copied_feedback(ui, &response, response.clicked());
            if ui
                .add_enabled(
                    self.projections_fresh() && self.export.is_none(),
                    egui::Button::new(
                        RichText::new("Save figures and data").strong().color(Color32::WHITE),
                    )
                    .shortcut_text(RichText::new("S").color(Color32::from_rgb(205, 218, 250)))
                    .fill(BOX_COLOR)
                    .min_size(Vec2::new(0.0, 28.0)),
                )
                .on_hover_text("Write one SVG figure per projection, the results table (CSV), and the session (JSON) to a new folder. Shortcut: S.")
                .on_disabled_hover_text("Saving needs samples that describe the current inputs, and no save that still runs. Press Update Plot first.")
                .clicked()
            {
                let answer = self.save_bundle();
                self.handle(answer);
            }
        });
        section(ui, "Configuration files", |ui| {
            ui.label(RichText::new("Open a workbook (.xlsx or .ods) or session (.json)").strong());
            if path_row(
                ui,
                &mut self.input_path,
                "path/to/XRayInput.xlsx or session.json",
            ) {
                browse = Some(BrowseTarget::Input);
            }
            if ui
                .add_enabled(!self.input_path.trim().is_empty(), egui::Button::new("Open"))
                .on_hover_text("Replace the inputs with this workbook, or the inputs and samples with this session.")
                .on_disabled_hover_text("Enter or browse for a workbook or session file first.")
                .clicked()
            {
                let answer = self.open_input();
                self.handle(answer);
            }
            ui.add_space(6.0);
            ui.label(RichText::new("Save the inputs as a new workbook (.xlsx)").strong());
            if path_row(ui, &mut self.workbook_path, "path/to/NewXRayInput.xlsx") {
                browse = Some(BrowseTarget::Workbook);
            }
            if ui
                .add_enabled(
                    !self.workbook_path.trim().is_empty(),
                    egui::Button::new("Save inputs as workbook"),
                )
                .on_hover_text("Write the current inputs to this new workbook file.")
                .on_disabled_hover_text("Enter or browse for the new workbook file first.")
                .clicked()
            {
                let answer = crate::workbook::write_xray_workbook(
                    &self.workbook_path,
                    self.session.domain.config(),
                    &Default::default(),
                )
                .map(|()| {
                    let saved = format!("Save completed: inputs in {}", self.workbook_path);
                    self.set_status(saved, Severity::Normal);
                });
                self.handle(answer);
            }
            hint(
                ui,
                "Rust models must be compiled and registered. A workbook supplies data, not executable model code.",
            );
        });
        if let Some(target) = browse {
            self.open_browser(target);
        }
    }
    /// Draw the Apply row of the Settings tab: Apply, Apply and update, Revert, and the change marker.
    /// The row stays above the scrolled settings, so the change marker is always visible.
    fn settings_actions(&mut self, ui: &mut egui::Ui) {
        let changed = self.settings_changed();
        ui.horizontal(|ui| {
            let mut apply = RichText::new("Apply");
            if changed {
                apply = apply.strong().color(Color32::WHITE);
            }
            let mut button = egui::Button::new(apply).min_size(Vec2::new(80.0, 28.0));
            if changed {
                button = button.fill(BOX_COLOR);
            }
            let mut update = false;
            let mut applied = ui
                .add_enabled(changed, button)
                .on_hover_text(
                    "Validate all settings together and install them. Invalid settings change nothing.",
                )
                .on_disabled_hover_text("No setting differs from the installed configuration.")
                .clicked();
            if ui
                .add_enabled(
                    changed,
                    egui::Button::new("Apply and update plot").min_size(Vec2::new(0.0, 28.0)),
                )
                .on_hover_text("Apply the settings, then evaluate the current inputs.")
                .on_disabled_hover_text("No setting differs from the installed configuration.")
                .clicked()
            {
                applied = true;
                update = true;
            }
            if applied {
                let revision = self.session.domain.revision();
                match self.apply_settings() {
                    Ok(()) if update => {
                        let answer = self.refresh();
                        self.handle(answer);
                    }
                    Ok(()) if self.session.domain.revision() != revision => self.set_status(
                        "Settings applied. They change the samples: press Update Plot (U).",
                        Severity::Normal,
                    ),
                    Ok(()) => self.set_status(
                        "Settings applied. The shown samples stay current.",
                        Severity::Normal,
                    ),
                    Err(error) => self.record_error(error),
                }
            }
            if ui
                .add_enabled(
                    changed,
                    egui::Button::new("Revert").min_size(Vec2::new(70.0, 28.0)),
                )
                .on_hover_text("Discard the unapplied settings.")
                .on_disabled_hover_text("No setting differs from the installed configuration.")
                .clicked()
            {
                self.sync_draft();
            }
            if changed {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter()
                    .circle_filled(rect.center(), 4.5, WARNING_COLOR);
                ui.label(RichText::new("Unapplied changes").strong().color(WARNING_COLOR));
            } else {
                ui.label(RichText::new("All settings applied").color(WEAK_TEXT_COLOR));
            }
        });
    }
    /// Draw the run options of the native application: model, sampler, display, pairs, and optimization work.
    /// These fields stay unchanged until Apply, which validates them together.
    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        hint(
            ui,
            "Settings change only when you press Apply. Apply validates them together, so invalid settings change nothing.",
        );
        let stored = self.is_stored();
        if !stored {
            self.model_and_sampler_fields(ui);
        }
        self.layout_fields(ui);
        self.pair_fields(ui);
        if !stored {
            self.optimization_fields(ui);
        }
    }
    /// Return whether a draft setting differs from the installed configuration.
    /// Only the Settings tab calls this, so the small serializations here do not slow other frames.
    fn settings_changed(&self) -> bool {
        let live = self.session.domain.config();
        let draft = &self.draft;
        let mut changed = draft.monitor != live.monitor
            || draft.desired_pairs != live.desired_pairs
            || draft.projection_view != live.projection_view;
        if !self.is_stored() {
            let options = |o: &XRayConfig| serde_json::to_value(&o.optimization_options).ok();
            changed |= draft.batch_size != live.batch_size
                || draft.reuse_samples_of_equivalent_pairs
                    != live.reuse_samples_of_equivalent_pairs
                || draft.projection_sampling.id != live.projection_sampling.id
                || draft.projection_sampling.version != live.projection_sampling.version
                || draft.evaluator_id != live.evaluator_id
                || draft.evaluator_version != live.evaluator_version
                || draft.limits != live.limits
                || options(draft) != options(live)
                || serde_json::from_str::<serde_json::Value>(&self.sampling_options)
                    .map_or(true, |value| value != live.projection_sampling.options);
        }
        changed
    }
    /// Draw the monitor field. The plots per row and the markers are set above the plots, where they apply at once.
    fn layout_fields(&mut self, ui: &mut egui::Ui) {
        section(ui, "Display", |ui| {
            settings_grid(ui, "xray-display", |ui| {
                ui.label("Monitor (1 = primary)");
                drag_value(ui, egui::DragValue::new(&mut self.draft.monitor).range(1..=128))
                    .on_hover_text("Monitors are numbered from 1: the primary monitor first, then by desktop position.");
                ui.end_row();
            });
            hint(
                ui,
                "Set the plots per row and the markers with the controls above the plots.",
            );
        });
    }
    /// Draw the model, sampler, batch size, and time-limit fields of a model source.
    fn model_and_sampler_fields(&mut self, ui: &mut egui::Ui) {
        section(ui, "Model and sampling", |ui| {
            // An unbounded field width would widen the grid, and with it the side panel.
            let field_width = (ui.available_width() - 200.0).max(160.0);
            settings_grid(ui, "xray-model", |ui| {
                ui.label("Registered model");
                egui::ComboBox::from_id_salt("model")
                    .selected_text(format!(
                        "{} v{}",
                        self.draft.evaluator_id, self.draft.evaluator_version
                    ))
                    .show_ui(ui, |ui| {
                        for (id, version) in self.registry.models() {
                            let selected = self.draft.evaluator_id == id;
                            if ui
                                .selectable_label(selected, format!("{id} v{version}"))
                                .clicked()
                            {
                                self.draft.evaluator_id = id.into();
                                self.draft.evaluator_version = version.into();
                            }
                        }
                    });
                ui.end_row();
                ui.label("Sampling policy");
                egui::ComboBox::from_id_salt("projection-sampling")
                    .selected_text(format!(
                        "{} v{}",
                        self.draft.projection_sampling.id, self.draft.projection_sampling.version
                    ))
                    .show_ui(ui, |ui| {
                        for (id, version) in self.registry.samplers.policies() {
                            let selected = self.draft.projection_sampling.id == id;
                            if ui
                                .selectable_label(selected, format!("{id} v{version}"))
                                .clicked()
                            {
                                self.draft.projection_sampling.id = id.into();
                                self.draft.projection_sampling.version = version.into();
                                self.sampling_options = "{}".into();
                            }
                        }
                    });
                ui.end_row();
                ui.label("Sampler options (JSON)");
                ui.add(
                    egui::TextEdit::multiline(&mut self.sampling_options)
                        .font(TextStyle::Monospace)
                        .desired_rows(2)
                        .desired_width(field_width)
                        .hint_text(hint_text("{}")),
                )
                .on_hover_text("A JSON object with the numerical options of the sampling policy, for example {\"scramble\": false}.");
                ui.end_row();
                ui.label("Evaluation batch size");
                let batch = &mut self.draft.batch_size;
                drag_value(ui, egui::DragValue::new(batch).range(1..=1_000_000)).on_hover_text(
                    "Rows per model call. The batch size changes the work, not the results.",
                );
                ui.end_row();
                ui.label("Job time limit [s]");
                let seconds = &mut self.draft.limits.maximum_wall_time_seconds;
                drag_value(ui, egui::DragValue::new(seconds).range(0.001..=86400.0))
                    .on_hover_text("Jobs check the limit between model calls. A running model call is not interrupted.");
                ui.end_row();
            });
        });
    }
    /// Draw the projection view, the sample reuse, the projection pairs as a check matrix over the
    /// variables, and then the plot order and axes.
    ///
    /// The normal view plots the checked pairs; the matrix view plots every ordered pair, one row
    /// per variable on the vertical axis, and keeps the checked pairs for a return to the normal
    /// view. Sample reuse shares one sample set between pairs of the same two variables; stored
    /// observations evaluate nothing, so they do not show it.
    /// A checked cell above the diagonal selects one plot of its two variables. Clearing a cell
    /// removes that pair; checking a cell appends it, with the row variable on the horizontal axis.
    /// The order list below the matrix swaps the axes of a pair and moves it in the plot order.
    /// The projection tiles come from the retained samples, so a changed pair appears after Update Plot.
    fn pair_fields(&mut self, ui: &mut egui::Ui) {
        let stored = self.is_stored();
        let labels: Vec<String> = self
            .session
            .domain
            .config()
            .variables
            .iter()
            .map(|v| shown_name(&v.display_name, &v.name).to_owned())
            .collect();
        section(ui, "Projection pairs", |ui| {
            let count = labels.len();
            ui.horizontal(|ui| {
                ui.label("View");
                for (view, text, tip) in [
                    (
                        crate::ProjectionView::Normal,
                        "Normal",
                        "The pairs checked below, in the plot order below.",
                    ),
                    (
                        crate::ProjectionView::Matrix,
                        "Matrix",
                        "One row per design variable: each plot of row i has variable i on the vertical axis, against every other variable on the horizontal axis.",
                    ),
                ] {
                    if ui
                        .add(egui::Button::selectable(self.draft.projection_view == view, text))
                        .on_hover_text(tip)
                        .clicked()
                    {
                        self.draft.projection_view = view;
                    }
                }
            });
            if !stored {
                ui
                    .checkbox(
                        &mut self.draft.reuse_samples_of_equivalent_pairs,
                        "Reuse samples of equivalent pairs",
                    )
                    .on_hover_text("Two pairs of the same two variables in the swapped axis order share one set of samples, so the second pair costs no model evaluation. The draws of the later pairs then differ from a run without reuse.");
            }
            if self.draft.projection_view == crate::ProjectionView::Matrix {
                hint(
                    ui,
                    &format!(
                        "Matrix view: {count} rows of {} plots, {} plots in total. Row i shows variable i on the vertical axis against every other variable, in variable order. The pair list of the normal view below stays for a later return.",
                        count.saturating_sub(1),
                        count * count.saturating_sub(1)
                    ),
                );
            }
            hint(
                ui,
                "Normal view: each checked cell gives one plot. A new pair puts the row variable on the horizontal axis. Click a variable name to check or clear its whole row or column.",
            );
            let mut toggle = None;
            let mut line = None;
            fit_width(ui, "xray-pair-matrix-scroll", |ui| {
                egui::Grid::new("xray-pair-matrix")
                    .spacing([10.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("");
                        for (j, label) in labels.iter().enumerate().skip(1) {
                            if ui
                                .add(
                                    egui::Button::new(label_layout(label, 14.0, TEXT_COLOR))
                                        .small(),
                                )
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text("Click to check or clear every pair of this column.")
                                .clicked()
                            {
                                line = Some(PairLine::Column(j));
                            }
                        }
                        ui.end_row();
                        for i in 0..count.saturating_sub(1) {
                            if ui
                                .add(
                                    egui::Button::new(label_layout(&labels[i], 14.0, TEXT_COLOR))
                                        .small(),
                                )
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text("Click to check or clear every pair of this row.")
                                .clicked()
                            {
                                line = Some(PairLine::Row(i));
                            }
                            for j in 1..count {
                                if j <= i {
                                    ui.label("");
                                    continue;
                                }
                                let existing = self.draft.desired_pairs.iter().position(|p| {
                                    (p[0] == i && p[1] == j) || (p[0] == j && p[1] == i)
                                });
                                let mut checked = existing.is_some();
                                let [x, y] =
                                    existing.map_or([i, j], |k| self.draft.desired_pairs[k]);
                                // The check box is centered in its column, under its header.
                                let response = ui
                                    .vertical_centered(|ui| ui.checkbox(&mut checked, ""))
                                    .inner
                                    .on_hover_text(format!(
                                        "{} on the horizontal axis, {} on the vertical axis.",
                                        labels[x], labels[y]
                                    ));
                                if response.changed() {
                                    toggle = Some((i, j, existing));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
            match toggle {
                Some((_, _, Some(k))) => {
                    self.draft.desired_pairs.remove(k);
                }
                Some((i, j, None)) => self.draft.desired_pairs.push([i, j]),
                None => {}
            }
            if let Some(line) = line {
                // The cells of a row pair it with later variables; the cells of a column with earlier ones.
                let cells: Vec<[usize; 2]> = match line {
                    PairLine::Row(i) => ((i + 1)..count).map(|j| [i, j]).collect(),
                    PairLine::Column(j) => (0..j).map(|i| [i, j]).collect(),
                };
                let present = |pairs: &[[usize; 2]], [i, j]: [usize; 2]| {
                    pairs
                        .iter()
                        .position(|p| (p[0] == i && p[1] == j) || (p[0] == j && p[1] == i))
                };
                let pairs = &mut self.draft.desired_pairs;
                if cells.iter().all(|cell| present(pairs, *cell).is_some()) {
                    pairs.retain(|p| {
                        cells.iter().all(|[i, j]| {
                            !((p[0] == *i && p[1] == *j) || (p[0] == *j && p[1] == *i))
                        })
                    });
                } else {
                    for cell in cells {
                        if present(pairs, cell).is_none() {
                            pairs.push(cell);
                        }
                    }
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "{} pairs selected",
                        self.draft.desired_pairs.len()
                    ))
                    .color(WEAK_TEXT_COLOR),
                );
                if ui
                    .button("All pairs")
                    .on_hover_text(
                        "Replace the list with every pair of different variables, in declared order.",
                    )
                    .clicked()
                {
                    self.draft.desired_pairs = (0..count)
                        .flat_map(|i| ((i + 1)..count).map(move |j| [i, j]))
                        .collect();
                }
                if ui
                    .button("None")
                    .on_hover_text("Clear the list. Apply needs at least one pair.")
                    .clicked()
                {
                    self.draft.desired_pairs.clear();
                }
            });
            let mut action = None;
            egui::CollapsingHeader::new(RichText::new("Plot order and axes: swap or reorder").strong())
                .id_salt("xray-pair-order")
                .show(ui, |ui| {
                    hint(ui, "Plots follow this order. Swap axes exchanges the horizontal and the vertical variable of one plot.");
                    fit_width(ui, "xray-pair-order-scroll", |ui| {
                        egui::Grid::new("xray-pair-order-grid")
                            .num_columns(4)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                let last = self.draft.desired_pairs.len().saturating_sub(1);
                                for (k, pair) in self.draft.desired_pairs.iter().enumerate() {
                                    let name = |index: usize| {
                                        labels.get(index).map_or("?", String::as_str)
                                    };
                                    let mut job = LayoutJob::default();
                                    append_text(
                                        &mut job,
                                        &format!("{}.  ", k + 1),
                                        14.0,
                                        WEAK_TEXT_COLOR,
                                    );
                                    append_label(&mut job, name(pair[0]), 14.0, TEXT_COLOR);
                                    append_text(&mut job, "  ×  ", 14.0, WEAK_TEXT_COLOR);
                                    append_label(&mut job, name(pair[1]), 14.0, TEXT_COLOR);
                                    ui.label(job);
                                    if ui.small_button("Swap axes").clicked() {
                                        action = Some(PairAction::Swap(k));
                                    }
                                    if ui.add_enabled(k > 0, egui::Button::new("Up").small()).clicked() {
                                        action = Some(PairAction::Up(k));
                                    }
                                    if ui
                                        .add_enabled(k < last, egui::Button::new("Down").small())
                                        .clicked()
                                    {
                                        action = Some(PairAction::Down(k));
                                    }
                                    ui.end_row();
                                }
                            });
                    });
                });
            let pairs = &mut self.draft.desired_pairs;
            match action {
                Some(PairAction::Swap(k)) => pairs[k].swap(0, 1),
                Some(PairAction::Up(k)) => pairs.swap(k, k - 1),
                Some(PairAction::Down(k)) => pairs.swap(k, k + 1),
                None => {}
            }
        });
    }
    /// Draw the optimization work and diagnostic fields. An edit stores explicit options in the draft.
    fn optimization_fields(&mut self, ui: &mut egui::Ui) {
        section(
            ui,
            "Optimization (box solution space optimization, SSO)",
            |ui| {
                let mut options = self.draft.effective_optimization_options();
                let mut changed = false;
                settings_grid(ui, "xray-optimization-options", |ui| {
                    ui.label("Samples per iteration");
                    let samples = &mut options.number_samples;
                    changed |= drag_value(ui, egui::DragValue::new(samples).range(1..=1_000_000))
                        .on_hover_text("Model samples in each optimization iteration.")
                        .changed();
                    ui.end_row();
                });
                hint(
                    ui,
                    "Fewer samples per iteration reduce work and can reduce solution quality.",
                );
                ui.label(RichText::new("Keep for the diagnostic archive").strong());
                changed |= ui
                    .checkbox(&mut options.retain_history, "Per-iteration history")
                    .changed();
                changed |= ui
                    .checkbox(&mut options.save_evaluated_samples, "Sampled designs")
                    .changed();
                changed |= ui
                    .checkbox(
                        &mut options.save_evaluation,
                        "Deficits of the sampled designs (normalized requirement margins)",
                    )
                    .changed();
                if changed {
                    self.draft.optimization_options = Some(options);
                }
            },
        );
    }
    /// Copy the settings of the draft onto the live configuration and install the validated result.
    /// Bounds, limits, and colors stay live, so a field edit after opening the tab is not lost.
    fn apply_settings(&mut self) -> Result<()> {
        let mut config = self.session.domain.config().clone();
        config.monitor = self.draft.monitor;
        config.maximum_number_of_plots_per_row = self.draft.maximum_number_of_plots_per_row;
        config.desired_pairs = self.draft.desired_pairs.clone();
        config.projection_view = self.draft.projection_view;
        if !self.is_stored() {
            config.reuse_samples_of_equivalent_pairs = self.draft.reuse_samples_of_equivalent_pairs;
            config.batch_size = self.draft.batch_size;
            config.projection_sampling = self.draft.projection_sampling.clone();
            config.projection_sampling.options = serde_json::from_str(&self.sampling_options)
                .map_err(|error| {
                    XRayError::InvalidInput(format!("invalid sampler JSON: {error}"))
                })?;
            config.evaluator_id = self.draft.evaluator_id.clone();
            config.evaluator_version = self.draft.evaluator_version.clone();
            config.optimization_options = self.draft.optimization_options.clone();
            config.limits = self.draft.limits.clone();
        }
        let mut domain = self.session.domain.clone();
        if config.evaluator_id != domain.config().evaluator_id
            || config.evaluator_version != domain.config().evaluator_version
        {
            domain.set_evaluator_input_provider(None)?;
        }
        if config.projection_sampling.id != domain.config().projection_sampling.id
            || config.projection_sampling.version != domain.config().projection_sampling.version
        {
            domain.set_sampler_input_provider(None)?;
        }
        domain.replace_config(config)?;
        self.registry.bind_domain(&mut domain)?;
        self.session.domain = domain;
        self.sync_draft();
        Ok(())
    }
    /// Apply one edit from a control. A value equal to the accepted value changes nothing.
    /// A rejected edit leaves the domain unchanged, reports `Invalid Input` in the status field, and
    /// marks its field with the reason. An edit during a job changes nothing, because the job
    /// evaluates a copy of the earlier inputs. The plots per row are the exception: they change only
    /// the display, so they apply also during a job.
    pub fn apply_edit(&mut self, edit: Edit) {
        if self.worker.is_busy() && !matches!(edit, Edit::PlotsPerRow(_)) {
            return;
        }
        let id = field_id(&edit);
        let subject = self.edit_subject(&edit);
        match self.install_edit(edit) {
            Ok(()) => {
                if self.fields.rejected.as_ref().is_some_and(|r| r.id == id) {
                    self.fields.rejected = None;
                }
            }
            Err(error) => {
                self.last_error = Some(error.to_string());
                let message = error_message(&error);
                self.set_status(format!("Invalid Input: {message}"), Severity::Error);
                self.status_subject = subject;
                self.fields.rejected = Some(RejectedField {
                    id,
                    note: rejected_note_text(&message),
                });
            }
        }
        self.freshness = None;
    }
    /// Return the name of the record that an edit changes, as the status text names it.
    fn edit_subject(&self, edit: &Edit) -> Option<String> {
        let config = self.session.domain.config();
        match edit {
            Edit::BoxBound { variable, .. }
            | Edit::SpaceBound { variable, .. }
            | Edit::BoxInterval { variable, .. } => config
                .variables
                .get(*variable)
                .map(|v| shown_name(&v.display_name, &v.name).to_owned()),
            Edit::Parameter { parameter, .. } => {
                config.parameters.get(*parameter).map(|p| p.name.clone())
            }
            Edit::Limit {
                physical, quantity, ..
            } => if *physical {
                &config.physical_quantities
            } else {
                &config.quantities
            }
            .get(*quantity)
            .map(|q| shown_name(&q.display_name, &q.name).to_owned()),
            _ => None,
        }
    }
    /// Validate one edit and install the changed configuration.
    /// A rejected text names its field and states that the earlier value stays.
    /// A changed bound records the earlier bounds for Undo. The moves of one slider or line drag
    /// share one record, so one Undo reverses the whole gesture.
    fn install_edit(&mut self, edit: Edit) -> Result<()> {
        let mut config = self.session.domain.config().clone();
        let before = bounds_of(&config);
        let mut adjusted = None;
        let gesture = match &edit {
            Edit::BoxInterval { variable, .. } => Some(*variable),
            _ => None,
        };
        let bounds_edit = matches!(
            edit,
            Edit::BoxBound { .. } | Edit::SpaceBound { .. } | Edit::BoxInterval { .. }
        );
        let changed = match edit {
            Edit::BoxBound {
                variable,
                upper,
                text,
            } => {
                let v = record_at(&mut config.variables, variable, "design variable")?;
                let field = format!(
                    "{} box {} bound",
                    shown_name(&v.display_name, &v.name),
                    side(upper)
                );
                let old = if upper { v.box_upper } else { v.box_lower };
                let value = parse_finite(&text, &field, old)?;
                let allowed = if upper {
                    [v.box_lower, v.upper]
                } else {
                    [v.lower, v.box_upper]
                };
                let clipped = value.clamp(allowed[0], allowed[1]);
                if clipped != value {
                    adjusted = Some(format!(
                        "Input adjusted: {field} {} lies outside [{}, {}]. Using {}.",
                        exact_text(value),
                        exact_text(allowed[0]),
                        exact_text(allowed[1]),
                        exact_text(clipped)
                    ));
                }
                let target = if upper {
                    &mut v.box_upper
                } else {
                    &mut v.box_lower
                };
                let changed = *target != clipped;
                *target = clipped;
                changed
            }
            Edit::SpaceBound {
                variable,
                upper,
                text,
            } => {
                let v = record_at(&mut config.variables, variable, "design variable")?;
                let field = format!(
                    "{} design-space {} bound",
                    shown_name(&v.display_name, &v.name),
                    side(upper)
                );
                let old = if upper { v.upper } else { v.lower };
                let value = parse_finite(&text, &field, old)?;
                let lower_bound = if upper { v.lower } else { value };
                let upper_bound = if upper { value } else { v.upper };
                if lower_bound >= upper_bound {
                    return Err(XRayError::InvalidInput(format!(
                        "{field}: {} would leave no interval. The value {} stays.",
                        text.trim(),
                        exact_text(old)
                    )));
                }
                let changed = (lower_bound, upper_bound) != (v.lower, v.upper);
                v.lower = lower_bound;
                v.upper = upper_bound;
                v.box_lower = v.box_lower.clamp(lower_bound, upper_bound);
                v.box_upper = v.box_upper.clamp(lower_bound, upper_bound);
                changed
            }
            Edit::BoxInterval {
                variable,
                lower,
                upper,
            } => {
                let v = record_at(&mut config.variables, variable, "design variable")?;
                let changed = (v.box_lower, v.box_upper) != (lower, upper);
                v.box_lower = lower;
                v.box_upper = upper;
                changed
            }
            Edit::Parameter { parameter, text } => {
                let p = record_at(&mut config.parameters, parameter, "parameter")?;
                let value = parse_finite(&text, &p.name, p.value)?;
                let changed = p.value != value;
                p.value = value;
                changed
            }
            Edit::Limit {
                physical,
                quantity,
                upper,
                text,
            } => {
                let group = if physical {
                    &mut config.physical_quantities
                } else {
                    &mut config.quantities
                };
                let q = record_at(group, quantity, "quantity")?;
                let old = if upper { q.upper } else { q.lower };
                let value = designopt_io::csv::parse_optional_number(&text)
                    .ok()
                    .flatten()
                    .ok_or_else(|| {
                        XRayError::InvalidInput(format!(
                            "{} {} limit: \"{}\" is not a number, Inf, or -Inf. The value {} stays.",
                            shown_name(&q.display_name, &q.name),
                            side(upper),
                            text.trim(),
                            exact_text(old)
                        ))
                    })?;
                let target = if upper { &mut q.upper } else { &mut q.lower };
                let changed = *target != value;
                *target = value;
                changed
            }
            Edit::Active { quantity, active } => {
                let q = record_at(&mut config.quantities, quantity, "quantity")?;
                let changed = q.active != active;
                q.active = active;
                changed
            }
            Edit::Color {
                physical,
                quantity,
                color,
            } => {
                let group = if physical {
                    &mut config.physical_quantities
                } else {
                    &mut config.quantities
                };
                let q = record_at(group, quantity, "quantity")?;
                let changed = q.violation_color != color;
                q.violation_color = color;
                changed
            }
            Edit::Samples(text) => {
                let count = text
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|count| *count > 0)
                    .ok_or_else(|| {
                        XRayError::InvalidInput(format!(
                            "samples per projection: \"{}\" is not a positive integer. The value {} stays.",
                            text.trim(),
                            config.samples_per_pair
                        ))
                    })?;
                let changed = config.samples_per_pair != count;
                config.samples_per_pair = count;
                changed
            }
            Edit::PlotsPerRow(columns) => {
                let changed = config.maximum_number_of_plots_per_row != columns;
                config.maximum_number_of_plots_per_row = columns;
                self.draft.maximum_number_of_plots_per_row = columns;
                changed
            }
        };
        if changed {
            self.session.domain.replace_config(config)?;
            if bounds_edit {
                // A move continues the gesture of the same variable while the pointer stays down,
                // also across frames without a move, or in the frame right after the last move.
                let held = self.pointer_down;
                let continues = gesture.is_some()
                    && self.undo_gesture.is_some_and(|(variable, frame)| {
                        Some(variable) == gesture && (held || self.frame.wrapping_sub(frame) <= 1)
                    });
                if !continues {
                    self.undo.push(before);
                    self.redo.clear();
                }
                self.undo_gesture = gesture.map(|variable| (variable, self.frame));
            }
        }
        if let Some(text) = adjusted {
            self.set_status(text, Severity::Warning);
        }
        Ok(())
    }
    /// Render and tessellate one offscreen frame of `width` by `height` GUI points.
    ///
    /// No window, graphics context, or operating-system figure is created. Each call uses a new egui context.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `width` is not finite and in `[640, 8192]`, or `height` is not finite and in
    /// `[480, 8192]`.
    pub fn render_headless(&mut self, width: f32, height: f32) -> Result<HeadlessRenderSummary> {
        if !width.is_finite()
            || !height.is_finite()
            || width < 640.0
            || height < 480.0
            || width > 8192.0
            || height > 8192.0
        {
            return Err(XRayError::InvalidInput(
                "headless GUI dimensions must be finite and within 640×480 through 8192×8192"
                    .into(),
            ));
        }
        // Each call has a new context with a new clock, so the earlier comparison time means nothing.
        self.freshness = None;
        let context = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, height))),
            ..Default::default()
        };
        let output = context.run(input, |ctx| self.ui(ctx));
        let shapes = output.shapes.len();
        let primitives = context
            .tessellate(output.shapes, output.pixels_per_point)
            .len();
        Ok(HeadlessRenderSummary {
            shapes,
            primitives,
            displayed_panels: self.displayed_panels,
            displayed_samples: self.displayed_samples,
            displayed_columns: self.displayed_columns,
        })
    }
    /// Derive a reproducible seed for each requested job and preserve one-worker ownership.
    fn start(&mut self, kind: JobKind) -> Result<()> {
        // A press and a release can arrive in one frame, so the field can still hold its text here.
        // A rejected value stops the request, because the job would otherwise use an older value.
        if !self.worker.is_busy() {
            if let Some(pending) = self.fields.pending.take() {
                self.fields
                    .finished
                    .push(pending.target.with_text(pending.text));
            }
            for edit in std::mem::take(&mut self.fields.finished) {
                self.freshness = None;
                let id = field_id(&edit);
                if let Err(error) = self.install_edit(edit) {
                    self.fields.rejected = Some(RejectedField {
                        id,
                        note: rejected_note_text(&error_message(&error)),
                    });
                    return Err(error);
                }
            }
        }
        self.registry.bind_domain(&mut self.session.domain)?;
        let child_seed = self
            .seed
            .wrapping_add(self.sequence.wrapping_mul(0x9e3779b97f4a7c15));
        if kind == JobKind::Projections
            && (self.start_relabel(child_seed)? || self.start_reuse(child_seed)?)
        {
            return Ok(());
        }
        let config = self.session.domain.config();
        let pairs = config.projection_pairs().len();
        let stored = config.sample_data.is_some();
        // The progress counts evaluated rows, so pairs that reuse samples add none.
        let rows = match kind {
            JobKind::Projections if !stored => config
                .plan_workload()
                .map_or(0, |plan| plan.evaluation_count),
            _ => 0,
        };
        let iterations = match kind {
            JobKind::Optimization if !stored => config
                .effective_optimization_options()
                .phase_iterations()
                .map_or(0, |(exploration, consolidation)| {
                    exploration.saturating_add(consolidation)
                }),
            _ => 0,
        };
        self.worker.start_with_checked_records(
            kind,
            &self.session.domain,
            &self.registry,
            child_seed,
        )?;
        self.running = Some(RunningJob {
            kind,
            pairs,
            rows,
            iterations,
        });
        self.sequence = self.sequence.wrapping_add(1);
        self.last_error = None;
        let text = match kind {
            JobKind::Projections => "Updating projections",
            JobKind::Optimization => "Optimizing",
            JobKind::Relabel => "Relabeling the shown samples",
        };
        self.set_status(text, Severity::Normal);
        Ok(())
    }
    /// Start a relabel of the shown model samples when the option is on and the edits admit one.
    /// Return true when the relabel job started. False means that Update Plot draws new samples.
    /// Samples that still describe the current inputs are drawn again, as without the option.
    fn start_relabel(&mut self, seed: u64) -> Result<bool> {
        let Some(previous) = self.session.projection_result() else {
            return Ok(false);
        };
        let domain = &self.session.domain;
        if !self.relabel_retained_samples
            || domain.config().sample_data.is_some()
            || self.session.projections_current()
        {
            return Ok(false);
        }
        let allow_limits = self.registry.limit_independent_measures(domain.config());
        let Ok(scope) = crate::relabel_scope(domain, previous, allow_limits) else {
            return Ok(false);
        };
        // The clone shares every array of the retained projections.
        let previous = previous.clone();
        let pairs = previous.projections.len();
        self.worker
            .start_relabel(domain, &self.registry, previous, scope, seed)?;
        self.running = Some(RunningJob {
            kind: JobKind::Relabel,
            pairs,
            rows: 0,
            iterations: 0,
        });
        self.sequence = self.sequence.wrapping_add(1);
        self.last_error = None;
        self.set_status("Relabeling the shown samples", Severity::Normal);
        Ok(true)
    }
    /// Start a projection job that copies the shown model projections whose sampling box did not
    /// change, when the option is on and only box bounds changed. Return true when the job started.
    /// False means that Update Plot draws and evaluates every pair: the option is off, the shown
    /// projections are current, the edit admits no copy (see `reusable_pairs`), or no pair shows
    /// every edited variable.
    fn start_reuse(&mut self, seed: u64) -> Result<bool> {
        let Some(previous) = self.session.projection_result() else {
            return Ok(false);
        };
        let domain = &self.session.domain;
        if !self.reuse_unchanged_projections
            || domain.config().sample_data.is_some()
            || self.session.projections_current()
        {
            return Ok(false);
        }
        let Ok(copied) = crate::reusable_pairs(domain, previous) else {
            return Ok(false);
        };
        let copies = copied.iter().filter(|copy| **copy).count();
        if copies == 0 {
            return Ok(false);
        }
        // The progress counts evaluated rows. Copied pairs and pairs that reuse the samples of an
        // equivalent pair add none.
        let drawn = domain
            .config()
            .sample_sources()
            .iter()
            .filter(|source| source.is_none())
            .count();
        let rows = (drawn - copies).saturating_mul(domain.config().samples_per_pair);
        // The clone shares every array of the retained projections.
        let previous = previous.clone();
        let pairs = previous.projections.len();
        self.worker
            .start_reusing(domain, &self.registry, previous, seed)?;
        self.running = Some(RunningJob {
            kind: JobKind::Projections,
            pairs,
            rows,
            iterations: 0,
        });
        self.sequence = self.sequence.wrapping_add(1);
        self.last_error = None;
        self.set_status("Updating projections", Severity::Normal);
        Ok(true)
    }
    /// Store a recoverable failure without erasing retained numerical evidence.
    fn record_error(&mut self, error: XRayError) {
        self.last_error = Some(error.to_string());
        let text = match &error {
            XRayError::InvalidInput(message) => format!("Invalid Input: {message}"),
            other => other.to_string(),
        };
        self.set_status(text, Severity::Error);
    }
    /// Record a failed UI operation, leaving successful operation-specific status messages intact.
    fn handle(&mut self, answer: Result<()>) {
        if let Err(error) = answer {
            self.record_error(error);
        }
    }
    /// Reset the settings draft from the installed configuration after an accepted apply or a load.
    fn sync_draft(&mut self) {
        self.draft = self.session.domain.config().clone();
        self.sampling_options =
            serde_json::to_string_pretty(&self.draft.projection_sampling.options)
                .unwrap_or_else(|_| "{}".into());
    }
    /// Enumerate monitors only for an interactive native window, then request physical placement and maximization.
    /// Use primary-first desktop order. An enumeration failure appears in the status field and leaves the window in place.
    fn place_on_monitor(&mut self, ctx: &egui::Context) {
        let requested = self.session.domain.config().monitor;
        self.placed_monitor = Some(requested);
        let placement = (|| -> Result<MonitorPlacement> {
            let mut displays = display_info::DisplayInfo::all()
                .map_err(|e| XRayError::Worker(format!("monitor enumeration failed: {e}")))?;
            displays.sort_by_key(|d| (!d.is_primary, d.x, d.y, d.id));
            let geometry = displays
                .into_iter()
                .map(|d| MonitorGeometry {
                    name: d.friendly_name,
                    origin: [d.x as f32, d.y as f32],
                    size: [d.width as f32, d.height as f32],
                    is_primary: d.is_primary,
                })
                .collect::<Vec<_>>();
            plan_monitor_placement(&geometry, requested)
        })();
        match placement {
            Ok(placement) => {
                let scale = ctx.pixels_per_point();
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(false));
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(Pos2::new(
                    placement.physical_position[0] / scale,
                    placement.physical_position[1] / scale,
                )));
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
            }
            Err(error) => self.set_status(
                format!("{error}; the window keeps its operating-system position"),
                Severity::Warning,
            ),
        }
    }
    /// Save current evidence to a new timestamped folder below the save path.
    ///
    /// This thread checks freshness once and copies the evidence (`XRaySession::bundle_evidence`);
    /// the copy shares the projection arrays. A separate thread then formats the table, the session,
    /// and the figures and writes the folder, so the window keeps drawing frames. `poll_save`
    /// reports `Save completed` or the write error when the thread ends.
    fn save_bundle(&mut self) -> Result<()> {
        if self.export.is_some() {
            return Err(XRayError::Worker(
                "a save still runs; wait for Save completed".into(),
            ));
        }
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |x| x.as_millis());
        let root = Path::new(&self.save_root);
        std::fs::create_dir_all(root).map_err(|error| {
            XRayError::InvalidInput(format!("cannot create {}: {error}", root.display()))
        })?;
        let folder = root.join(format!("XRay-{suffix}"));
        let evidence = self.session.bundle_evidence()?;
        let (sender, receiver) = mpsc::channel();
        let target = folder.clone();
        let handle = std::thread::Builder::new()
            .name("designopt-xray-save".into())
            .spawn(move || {
                let _ = sender.send(evidence.write(&target));
            })
            .map_err(|error| XRayError::Worker(error.to_string()))?;
        self.set_status(format!("Saving to {}", folder.display()), Severity::Normal);
        self.export = Some(ExportJob {
            folder,
            receiver,
            handle: Some(handle),
        });
        Ok(())
    }
    /// Report the outcome of a finished save without waiting. Do nothing while the save runs.
    fn poll_save(&mut self) {
        let Some(job) = &self.export else {
            return;
        };
        let answer = match job.receiver.try_recv() {
            Ok(answer) => answer,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(XRayError::Worker(
                "the save thread stopped without a result".into(),
            )),
        };
        let job = self.export.take().expect("a save job was just inspected");
        match answer {
            Ok(files) => self.set_status(
                format!(
                    "Save completed: {} files in {}",
                    files.len(),
                    job.folder.display()
                ),
                Severity::Normal,
            ),
            Err(error) => self.record_error(error),
        }
    }
    /// Load JSON evidence or workbook inputs using only an already compiled evaluator registry.
    fn open_input(&mut self) -> Result<()> {
        let path = PathBuf::from(&self.input_path);
        let config = self.session.domain.config();
        let mut session = if path
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("json"))
        {
            XRaySession::read_session(&path, &config.limits, &Default::default())?
        } else {
            // The file is read once: its sheets choose the evaluator and then give the configuration.
            // A Stored Samples sheet needs no model, so its evaluator ID is blank.
            let loaded = crate::workbook::read_xray_workbook_choosing_evaluator(
                &path,
                |stored| {
                    if stored {
                        ""
                    } else {
                        config.evaluator_id.as_str()
                    }
                },
                &config.evaluator_version,
                &config.limits,
                &Default::default(),
            )?;
            XRaySession::new(crate::XRayDomain::new(loaded)?)
        };
        self.registry.bind_domain(&mut session.domain)?;
        self.session = session;
        self.sync_draft();
        self.freshness = None;
        self.pending_outcome = None;
        self.fields = FieldEdits::default();
        self.panel_caches.clear();
        self.emphasis_caches.clear();
        self.legend = None;
        self.hidden.clear();
        self.focused = None;
        self.undo.clear();
        self.redo.clear();
        self.set_status(
            "Loaded native configuration. Press Update Plot to evaluate it.",
            Severity::Normal,
        );
        Ok(())
    }
    /// Draw the header of the plot panel: the input toggle, the title, the source of the shown
    /// samples, the display controls, and one notice line.
    ///
    /// The notice line holds a banner while a job runs or while the samples are historical, and
    /// otherwise a hint for the plot gestures of the current tab. The line also names the hidden
    /// sample classes. It keeps its height in all states, and its buttons do not move the layout
    /// cursor, so the plots do not move when a banner or a button appears. The command row below
    /// holds Update Plot, so the historical banner holds no button. An enlarged projection names
    /// itself in place of the source summary and shows its navigation.
    fn projection_header(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        let busy = self.worker.is_busy();
        let live = self.session.domain.config();
        let stored = live.sample_data.is_some();
        let context = match (&live.sample_data, self.session.projection_result()) {
            (Some(data), _) => format!(
                "Stored data · {} rows · no model evaluation",
                data.number_rows()
            ),
            (None, Some(result)) => format!(
                "{} v{} · {} projections × {} samples",
                short_model_name(&result.configuration.evaluator_id),
                result.configuration.evaluator_version,
                result.projections.len(),
                result.configuration.samples_per_pair
            ),
            (None, None) => format!("Model {} v{}", live.evaluator_id, live.evaluator_version),
        };
        let full_context = match self.session.projection_result() {
            Some(result) if live.sample_data.is_none() => format!(
                "Shown samples: model {} version {}, {} projections, {} samples each.",
                result.configuration.evaluator_id,
                result.configuration.evaluator_version,
                result.projections.len(),
                result.configuration.samples_per_pair
            ),
            _ => context.clone(),
        };
        let columns = live.maximum_number_of_plots_per_row;
        let projections: Vec<[usize; 2]> = self
            .session
            .projection_result()
            .map(|result| result.projections.iter().map(|p| p.pair).collect())
            .unwrap_or_default();
        let names: Vec<String> = live
            .variables
            .iter()
            .map(|v| shown_name(&v.display_name, &v.name).to_owned())
            .collect();
        let hidden_names: Vec<String> = self
            .hidden
            .iter()
            .map(|class| match class {
                SampleClass::Valid => capitalized(self.valid_word()),
                SampleClass::Infeasible => "Physically infeasible".to_owned(),
                SampleClass::Rejected => "Rejected".to_owned(),
                SampleClass::Bad => "Bad design".to_owned(),
                SampleClass::Violated(q) => live.quantities.get(*q).map_or_else(String::new, |q| {
                    shown_name(&q.display_name, &q.name).to_owned()
                }),
                SampleClass::Explanation => String::new(),
            })
            .collect();
        let count = projections.len();
        let mut focus = self.focused.filter(|index| *index < count);
        let mut toggle_inputs = false;
        ui.horizontal(|ui| {
            // The controls take their width first, from the right, so the summary on the left
            // truncates instead of running under them.
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                if let Some(index) = focus {
                    if ui
                        .button("Show all projections")
                        .on_hover_text("Return to the grid of all projections.")
                        .clicked()
                    {
                        focus = None;
                    } else {
                        if ui
                            .add(egui::Button::new("Next").shortcut_text(
                                RichText::new("→").monospace().color(WEAK_TEXT_COLOR),
                            ))
                            .on_hover_text("Enlarge the next projection. Shortcut: Right arrow key.")
                            .clicked()
                        {
                            focus = Some((index + 1) % count);
                        }
                        if ui
                            .add(egui::Button::new("Previous").shortcut_text(
                                RichText::new("←").monospace().color(WEAK_TEXT_COLOR),
                            ))
                            .on_hover_text(
                                "Enlarge the previous projection. Shortcut: Left arrow key.",
                            )
                            .clicked()
                        {
                            focus = Some((index + count - 1) % count);
                        }
                    }
                    ui.add_space(8.0);
                    self.view_menu(ui);
                    self.dense_toggle(ui);
                } else {
                    self.view_menu(ui);
                    self.dense_toggle(ui);
                    ui.separator();
                    let matrix = self.matrix_columns();
                    if let Some(per_row) = matrix {
                        ui.label(RichText::new(format!("Matrix view: {per_row} per row")).strong())
                            .on_hover_text("Each row holds one design variable on the vertical axis, against every other variable. The column count is fixed, so Auto columns and Max per row do not apply. Change the view in Settings, Projection pairs.");
                        ui.add_space(8.0);
                        self.layout_choice(ui);
                    }
                    // A click on the plot-size choice changes `larger_plots` while it draws, so
                    // the frame keeps the controls of the size that it started with.
                    let larger = self.larger_plots;
                    if matrix.is_none() && larger {
                        self.larger_columns_control(ui);
                    }
                    if matrix.is_none() && !larger {
                    let mut label = RichText::new("Auto columns");
                    if self.auto_columns {
                        label = label.strong().color(BOX_COLOR);
                    }
                    // The hover text states the arrangement that Auto columns gives in this panel.
                    let preview = self
                        .grid_space
                        .and_then(|(size, _)| self.fit_all_layout(size, 16))
                        .map_or_else(String::new, |layout| {
                            // The plot area is the tile without the margins of its labels.
                            let plot = plot_rect(
                                Rect::from_min_size(Pos2::ZERO, Vec2::splat(layout.tile)),
                                self.text_scale,
                            );
                            format!(
                                " In this panel: {} columns of plot areas about {:.0} points wide.",
                                layout.columns,
                                plot.width()
                            )
                        });
                    let auto = ui
                        .add(egui::Button::new(label).selected(self.auto_columns))
                        .on_hover_text(format!("Choose the column count that gives the largest plots, beyond the maximum per row.{preview} A second click restores the maximum. This changes only the display."));
                    if self.free_width_hint && !self.auto_columns {
                        hint_outline(ui, auto.rect);
                    }
                    if auto.clicked() {
                        self.auto_columns = !self.auto_columns;
                        self.auto_from_hide = false;
                        self.free_width_used = true;
                        self.column_choice = true;
                    }
                    if self.auto_columns {
                        // Auto columns ignores the maximum, so the row shows the chosen count in
                        // place of a field that has no effect.
                        if self.shown_columns > 0 {
                            ui.label(
                                RichText::new(self.shown_columns.to_string())
                                    .strong()
                                    .color(TEXT_COLOR),
                            )
                            .on_hover_text("The number of columns that Auto columns chose for the current panel size.");
                        }
                        ui.label("Columns:");
                    } else {
                        // The row is right to left, so the shown count comes first and reads
                        // after the field: "Max per row [4] (3 shown)".
                        if self.shown_columns > 0 && self.shown_columns != columns {
                            ui.label(
                                RichText::new(format!("({} shown)", self.shown_columns))
                                    .color(WEAK_TEXT_COLOR),
                            )
                            .on_hover_text("The number of columns that the grid shows now.");
                        }
                        let mut shown = columns;
                        let response =
                            drag_value(ui, egui::DragValue::new(&mut shown).range(1..=16));
                        if response.changed() && shown != columns {
                            edits.push(Edit::PlotsPerRow(shown));
                            self.column_choice = true;
                        }
                        response.on_hover_text("Maximum plots per row. A narrow window uses fewer columns. This changes only the display, also during a job.");
                        ui.label("Max per row");
                    }
                    ui.add_space(8.0);
                    self.layout_choice(ui);
                    }
                }
                ui.with_layout(egui::Layout::left_to_right(Align::Center), |ui| {
                    let (text, tip) = if self.inputs_hidden {
                        ("Show inputs", "Show the input tabs again. Shortcut: I.")
                    } else {
                        (
                            "Hide inputs",
                            if self.column_choice {
                                "Hide the input tabs, so the plots use the whole width. Your column choice stays. Shortcut: I."
                            } else {
                                "Hide the input tabs, so the plots use the whole width. Auto columns turns on while they are hidden; Show inputs turns it off. Shortcut: I."
                            },
                        )
                    };
                    toggle_inputs = ui
                        .add(egui::Button::new(text).shortcut_text(
                            RichText::new("I").monospace().color(WEAK_TEXT_COLOR),
                        ))
                        .on_hover_text(tip)
                        .clicked();
                    ui.add_space(4.0);
                    ui.label(RichText::new("Solution space").size(18.0).strong());
                    ui.add_space(4.0);
                    // An enlarged projection names itself in place of the source summary, which moves to the hover text.
                    match focus {
                        Some(index) => {
                            let [a, b] = projections[index];
                            let mut job = LayoutJob::default();
                            append_text(
                                &mut job,
                                &format!("Projection {} of {count}: ", index + 1),
                                14.5,
                                TEXT_COLOR,
                            );
                            append_label(
                                &mut job,
                                names.get(a).map_or("?", String::as_str),
                                14.5,
                                TEXT_COLOR,
                            );
                            append_text(&mut job, " × ", 14.5, TEXT_COLOR);
                            append_label(
                                &mut job,
                                names.get(b).map_or("?", String::as_str),
                                14.5,
                                TEXT_COLOR,
                            );
                            ui.label(job).on_hover_text(&context);
                        }
                        None => {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&context).size(13.0).color(WEAK_TEXT_COLOR),
                                )
                                    .truncate(),
                            )
                            .on_hover_text(full_context.clone());
                        }
                    }
                });
            });
        });
        if toggle_inputs {
            self.set_inputs_hidden(!self.inputs_hidden);
        }
        self.focused = focus;
        let (rect, _) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), NOTICE_HEIGHT),
            Sense::hover(),
        );
        let state = self.freshness_state();
        let selecting = self.tab == Tab::ValuesFromPlot;
        let historical = !busy && state == FreshnessState::Changed;
        // Fit all leaves a wide margin when the height limits square plots in a wide panel. The
        // notice line then names the two toolbar buttons that use the free width, and the toolbar
        // outlines them from the next frame on. One control exists for each choice.
        let free_width = !busy
            && !historical
            && !self.free_width_used
            && self.wide_margin
            && !self.larger_plots
            && self.focused.is_none()
            && rect.width() >= 1100.0;
        self.free_width_hint = free_width;
        let mut job = LayoutJob::default();
        let (fill, stroke, color) = if busy {
            // The banner names the sample count of the running update, so the count of the
            // shown samples in the header is not read as the count of the job.
            let what = match self.running.as_ref().map(|job| job.kind) {
                Some(JobKind::Optimization) => "Optimizing the box.".to_owned(),
                Some(JobKind::Relabel) => "Relabeling the shown samples.".to_owned(),
                _ if !stored => format!(
                    "Updating the projections to {} samples each.",
                    self.session.domain.config().samples_per_pair
                ),
                _ => "Updating the projections.".to_owned(),
            };
            append_text(
                &mut job,
                &format!(
                    "{what} The shown samples stay until the new result is ready. Escape cancels."
                ),
                14.0,
                BOX_COLOR,
            );
            (BOX_TINT, BOX_COLOR, BOX_COLOR)
        } else if historical {
            append_text(
                &mut job,
                "⚠ The shown samples come from earlier inputs (black box). Edited fields have an orange mark.",
                14.0,
                WARNING_COLOR,
            );
            (WARNING_FILL, WARNING_COLOR, WARNING_COLOR)
        } else {
            let text = if selecting {
                if stored {
                    "Click a row to inspect it. The box lines cannot move on this tab.".to_owned()
                } else {
                    "Click a sample to inspect it. The box lines cannot move on this tab."
                        .to_owned()
                }
            } else {
                let stored_note = if stored {
                    " Optimize trims the box to the stored rows."
                } else {
                    ""
                };
                // The display options can give the current box another color than blue.
                let line = if plot_box_color(&self.session.domain.config().display) == BOX_COLOR {
                    "blue box line"
                } else {
                    "current box line"
                };
                format!(
                    "Drag a {line} to move a box bound. Ctrl+click a {noun} to inspect it.{stored_note}",
                    noun = if stored { "row" } else { "sample" },
                )
            };
            append_text(&mut job, &text, 14.0, WEAK_TEXT_COLOR);
            // The toolbar shows the Auto columns state too, so an emphasis note replaces this one.
            if self.auto_from_hide
                && self.inputs_hidden
                && !self.larger_plots
                && self.emphasis.is_none()
                && self.matrix_columns().is_none()
            {
                append_text(
                    &mut job,
                    " Auto columns is on while the inputs are hidden.",
                    14.0,
                    WEAK_TEXT_COLOR,
                );
            }
            (Color32::TRANSPARENT, Color32::TRANSPARENT, WEAK_TEXT_COLOR)
        };
        // The faded samples are not removed; the note says so and names the emphasized class.
        if let Some(entry) = self
            .emphasis
            .filter(|class| !self.hidden.contains(class))
            .and_then(|class| {
                self.legend
                    .as_ref()
                    .and_then(|legend| legend.entries.iter().find(|entry| entry.class == class))
            })
        {
            let color = Color32::from_gray(40);
            let lead = if self.kept_emphasis == Some(entry.class) {
                "  ·  Kept emphasis: "
            } else {
                "  ·  Emphasized: "
            };
            append_text(&mut job, lead, 14.0, color);
            if entry.name.is_empty() {
                append_text(&mut job, &entry.label, 14.0, color);
            } else {
                append_label(&mut job, &entry.name, 14.0, color);
            }
            let ending = if self.kept_emphasis == Some(entry.class) {
                " (others faded, none removed; Clear emphasis ends it)"
            } else {
                " (others faded, none removed; move the pointer or focus off the row to end)"
            };
            append_text(&mut job, ending, 14.0, color);
        }
        if !hidden_names.is_empty() {
            append_text(&mut job, "  ·  Hidden in the plots: ", 14.0, ERROR_COLOR);
            for (k, name) in hidden_names.iter().enumerate() {
                if k > 0 {
                    append_text(&mut job, ", ", 14.0, ERROR_COLOR);
                }
                append_label(&mut job, name, 14.0, ERROR_COLOR);
            }
            append_text(&mut job, " (counts unchanged).", 14.0, ERROR_COLOR);
        }
        let painter = ui.painter_at(rect);
        let banner = rect.shrink2(Vec2::new(0.0, 2.0));
        painter.rect_filled(banner, 4.0, fill);
        painter.rect_stroke(
            banner,
            4.0,
            Stroke::new(1.0_f32, stroke),
            egui::StrokeKind::Inside,
        );
        let mut left = banner.left() + 8.0;
        if busy {
            activity_indicator_at(
                &painter,
                Pos2::new(left + 7.0, banner.center().y),
                7.0,
                ui.input(|i| i.time),
            );
            left += 20.0;
        }
        let mut right = banner.right() - 4.0;
        let mut show_legend = false;
        // The buttons of the line take their places from the right edge one after the other,
        // so two buttons never cover each other. They stand inside the reserved line and do not
        // move the layout cursor, so a button that appears never moves the plots.
        let mut clear_emphasis = false;
        if self.legend_collapsed && self.session.projection_result().is_some() {
            let button = Rect::from_min_max(
                Pos2::new(right - 117.0, banner.top() + 2.0),
                Pos2::new(right, banner.bottom() - 2.0),
            );
            show_legend = put_in_place(
                ui,
                button,
                "xray-show-legend",
                egui::Button::new("Show legend"),
            )
            .on_hover_text("Show the legend again. It explains the markers and the box lines.")
            .clicked();
            right = button.left() - 8.0;
        }
        if self.kept_emphasis.is_some() {
            let button = Rect::from_min_max(
                Pos2::new(right - 128.0, banner.top() + 2.0),
                Pos2::new(right, banner.bottom() - 2.0),
            );
            clear_emphasis = put_in_place(
                ui,
                button,
                "xray-clear-emphasis",
                egui::Button::new("Clear emphasis"),
            )
            .on_hover_text(
                "Stop the kept emphasis, so the plots draw every class at full strength.",
            )
            .clicked();
            right = button.left() - 8.0;
        }
        if free_width {
            let text = if self.auto_columns {
                "The height limits the plots. Larger plots (L), marked above, uses the free width."
            } else {
                "The height limits the plots. Auto columns or Larger plots (L), marked above, use the free width."
            };
            let lead = painter.layout_no_wrap(
                text.to_owned(),
                FontId::proportional(14.0),
                WEAK_TEXT_COLOR,
            );
            let lead_left = right - 4.0 - lead.size().x;
            painter.galley(
                Pos2::new(lead_left, banner.center().y - lead.size().y / 2.0),
                lead,
                WEAK_TEXT_COLOR,
            );
            right = lead_left - 16.0;
        }
        job.wrap.max_width = right - left;
        job.wrap.max_rows = 1;
        let galley = painter.layout_job(job);
        painter.galley(
            Pos2::new(left, banner.center().y - galley.size().y / 2.0),
            galley,
            color,
        );
        if show_legend {
            self.legend_collapsed = false;
        }
        if clear_emphasis {
            self.kept_emphasis = None;
        }
    }
    /// Draw the Display menu: the plot text size, the marker size and opacity, and a preset for dense plots.
    /// Every choice changes only the display: all samples stay drawn and counted. The label states
    /// whether the markers use the dense preset or other custom values. A drawn triangle marks the menu.
    fn view_menu(&mut self, ui: &mut egui::Ui) {
        let dense =
            self.marker_scale == DENSE_MARKER_SCALE && self.marker_opacity == DENSE_MARKER_OPACITY;
        let custom = self.marker_scale != 1.0
            || self.marker_opacity != 1.0
            || self.text_scale != 1.0
            || self.dot_outline.is_some();
        let label = if dense && self.text_scale == 1.0 && self.dot_outline.is_none() {
            "Display: dense markers"
        } else if custom {
            "Display: custom"
        } else {
            "Display"
        };
        let response = ui
            .menu_button(format!("{label}     "), |ui| {
                ui.set_min_width(300.0);
                ui.label(
                    RichText::new("Display only: every sample stays drawn and counted.")
                        .color(WEAK_TEXT_COLOR),
                );
                ui.label(RichText::new("Plot text").strong());
                ui.add(
                    egui::Slider::new(&mut self.text_scale, 0.8..=1.5)
                        .text("Size")
                        .fixed_decimals(1),
                );
                ui.separator();
                ui.label(RichText::new("Markers").strong());
                ui.add(
                    egui::Slider::new(&mut self.marker_scale, 0.5..=2.0)
                        .text("Size")
                        .fixed_decimals(1),
                );
                ui.add(
                    egui::Slider::new(&mut self.marker_opacity, 0.15..=1.0)
                        .text("Opacity")
                        .fixed_decimals(2),
                );
                ui.horizontal(|ui| {
                    let mut dense = self.marker_scale == DENSE_MARKER_SCALE
                        && self.marker_opacity == DENSE_MARKER_OPACITY;
                    if ui
                        .checkbox(&mut dense, "Dense markers")
                        .on_hover_text(
                            "Smaller and lighter markers, so dense regions show their mixture.",
                        )
                        .changed()
                    {
                        (self.marker_scale, self.marker_opacity) = if dense {
                            (DENSE_MARKER_SCALE, DENSE_MARKER_OPACITY)
                        } else {
                            (1.0, 1.0)
                        };
                    }
                    if ui.button("Reset markers").clicked() {
                        self.marker_scale = 1.0;
                        self.marker_opacity = 1.0;
                    }
                    if ui.button("Reset text").clicked() {
                        self.text_scale = 1.0;
                    }
                });
                ui.label(RichText::new("White outline on good dots").strong());
                ui.radio_value(
                    &mut self.dot_outline,
                    None,
                    format!("Automatic: on up to {AUTOMATIC_OUTLINE_SAMPLES} samples per plot"),
                )
                .on_hover_text("The outline keeps dense good dots separate. It adds drawing work for every dot, so it turns off for many samples.");
                ui.radio_value(&mut self.dot_outline, Some(true), "On");
                ui.radio_value(&mut self.dot_outline, Some(false), "Off");
            })
            .response
            .on_hover_text("Choose the plot text size and the marker size and opacity.");
        let tip = Pos2::new(response.rect.right() - 12.0, response.rect.center().y);
        ui.painter().add(Shape::convex_polygon(
            vec![
                tip + Vec2::new(-4.5, -2.5),
                tip + Vec2::new(4.5, -2.5),
                tip + Vec2::new(0.0, 3.0),
            ],
            TEXT_COLOR,
            Stroke::NONE,
        ));
    }

    /// Draw the Dense markers toggle. Its selected state shows whether the preset is active.
    fn dense_toggle(&mut self, ui: &mut egui::Ui) {
        let dense =
            self.marker_scale == DENSE_MARKER_SCALE && self.marker_opacity == DENSE_MARKER_OPACITY;
        let mut label = RichText::new("Dense markers");
        if dense {
            label = label.strong().color(BOX_COLOR);
        }
        if ui
            .add(egui::Button::new(label).selected(dense))
            .on_hover_text("Smaller and lighter markers, so dense regions show their mixture. Every sample stays drawn and counted. Click again for the default markers.")
            .clicked()
        {
            (self.marker_scale, self.marker_opacity) = if dense {
                (1.0, 1.0)
            } else {
                (DENSE_MARKER_SCALE, DENSE_MARKER_OPACITY)
            };
        }
    }
    /// Draw the column controls of Larger plots in a right-to-left toolbar row: Auto columns, the
    /// exact plots per row, and the plot-size choice.
    ///
    /// Behavior: the field sets the exact number of plots per row. The plots fill the panel width,
    /// so fewer plots per row give larger plots, and the grid scrolls. Auto columns chooses the
    /// count at which two whole rows fill the visible height; the field then shows that count. A
    /// plot keeps the minimum readable width, so a narrow panel holds fewer plots per row. A note
    /// after the field then names the count that fits. The maximum per row of Fit all, which is
    /// the workbook option, does not apply here.
    fn larger_columns_control(&mut self, ui: &mut egui::Ui) {
        let automatic = self.larger_columns.is_none();
        let mut label = RichText::new("Auto columns");
        if automatic {
            label = label.strong().color(BOX_COLOR);
        }
        let auto = ui
            .add(egui::Button::new(label).selected(automatic))
            .on_hover_text("Choose the plots per row so two whole rows fill the visible height. A second click keeps the current count. This changes only the display.");
        if auto.clicked() {
            self.larger_columns = if automatic {
                Some(self.shown_columns.clamp(1, 16))
            } else {
                None
            };
        }
        if let Some(fit) = self.larger_width_limit {
            ui.label(RichText::new(format!("({fit} fit)")).color(WEAK_TEXT_COLOR))
                .on_hover_text(format!(
                    "A plot needs at least {MINIMUM_TILE_WIDTH:.0} points of width, so this panel holds {fit} plots per row."
                ));
        }
        let mut per_row = self
            .larger_columns
            .unwrap_or(self.shown_columns)
            .clamp(1, 16);
        let response = drag_value(ui, egui::DragValue::new(&mut per_row).range(1..=16));
        if response.changed() {
            self.larger_columns = Some(per_row);
        }
        response.on_hover_text("Plots per row. The plots fill the panel width, so fewer plots per row give larger plots. This changes only the display.");
        ui.label("Plots per row");
        ui.add_space(8.0);
        self.layout_choice(ui);
    }
    /// Draw the plot-size choice: all plots fit the panel, or larger plots fill the width and scroll.
    fn layout_choice(&mut self, ui: &mut egui::Ui) {
        let options = [
            (
                true,
                "Larger plots",
                "Plots fill the width; the grid scrolls and the legend stays beside it.",
            ),
            (false, "Fit all", "All plots fit in the panel."),
        ];
        let frame = egui::Frame::new()
            .stroke(Stroke::new(1.0_f32, Color32::from_gray(165)))
            .corner_radius(5.0)
            .inner_margin(1.0);
        let mut larger_rect = None;
        let control = frame.show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for (larger, text, tip) in options {
                let selected = self.larger_plots == larger;
                let mut label = RichText::new(text);
                if selected {
                    label = label.strong().color(BOX_COLOR);
                }
                // Framed buttons in one row read as one choice; the selected one has the accent fill.
                let mut button = egui::Button::new(label).selected(selected);
                if larger {
                    button =
                        button.shortcut_text(RichText::new("L").monospace().color(WEAK_TEXT_COLOR));
                }
                let response = ui.add(button).on_hover_text(format!(
                    "Plot size: {tip} Shortcut: L switches the plot size."
                ));
                if larger {
                    larger_rect = Some(response.rect);
                }
                if response.clicked() {
                    self.larger_plots = larger;
                    if larger {
                        self.free_width_used = true;
                    }
                }
            }
        });
        // The suggestion marks only Larger plots, below the control, so it never reads as a
        // second selection.
        if self.free_width_hint
            && let Some(rect) = larger_rect
        {
            hint_outline(
                ui,
                Rect::from_x_y_ranges(rect.x_range(), control.response.rect.y_range()),
            );
        }
    }

    /// Draw the Solution Space panel: square projection tiles and one legend tile on a white ground.
    ///
    /// A press selects a sample on the Values from Plot tab, and otherwise drags a bound line. A
    /// Ctrl+click selects a sample from every tab and opens Values from Plot. An enlarged projection
    /// replaces the grid; it accepts the same gestures and uses larger markers and labels. The current
    /// box has a light tint under the samples, solid blue edges, and thin dashed extensions across the
    /// plot. The box of the shown samples has a black casing under the blue edges, so both stay
    /// visible where they coincide. The legend uses the free cells of the last grid row, a column
    /// beside the grid, or a band below it. Tiles have no title: their axis labels name them. The
    /// matrix view fixes the grid to `n - 1` columns, one row per vertical variable.
    fn projection_panel(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        self.projection_header(ui, edits);
        let Some(result) = self.session.projection_result() else {
            ui.add_space(12.0);
            if self.session.domain.config().sample_data.is_some() {
                ui.label("Update Plot selects the stored rows and labels them. No model runs.");
            } else {
                ui.label("Update Plot evaluates the compiled Rust model on sampled full designs.");
            }
            ui.label("The displayed coordinates span the outer design space. Other coordinates stay within the selected box.");
            return;
        };
        let live = self.session.domain.config();
        let display = result.configuration.with_display_from(live);
        let count = result.projections.len();
        let focused = self.focused.filter(|index| *index < count);
        // Larger plots keep the legend in a fixed column beside the scrolled grid, so it stays in
        // view. Fit all moves the legend beside the grid when the free width holds it and no plot
        // becomes smaller; the grid and the legend are then centered together.
        let full = ui.available_rect_before_wrap();
        // A collapsed legend takes no space in any layout; the notice line offers Show legend.
        let legend_shown = !self.legend_collapsed;
        let legend_column = LEGEND_COLUMN_WIDTH + 8.0;
        // Auto columns lifts the column limit, so the grid chooses the largest plots that fit.
        // The matrix view fixes the column count instead, so each row keeps one variable.
        let matrix = self.matrix_columns();
        let requested_columns = match matrix {
            Some(columns) => columns,
            None if self.auto_columns => 16,
            None => live.maximum_number_of_plots_per_row,
        };
        // Fit all has three legend places: a cell of the grid, a column beside the grid, or a
        // band below the grid whose columns stand side by side. It takes the place that gives
        // the largest plots. The band suits a wide, high panel, where square plots in a grid
        // would leave free height. The band height comes from the class rows and the explanation
        // lines, so it does not change when a sample is selected.
        let band_height = legend_band_height(
            self.legend
                .as_ref()
                .map_or(4, |legend| legend.entries.len()),
            self.text_scale,
        );
        let mut band = false;
        let (side_legend, grid_area) = if focused.is_some() || !legend_shown {
            (false, full)
        } else if self.larger_plots {
            let side = full.width() > 900.0;
            let width = full.width() - if side { legend_column } else { 0.0 };
            (
                side,
                Rect::from_min_size(full.min, Vec2::new(width, full.height())),
            )
        } else {
            match fit_layout(
                full,
                requested_columns,
                matrix.is_some(),
                count,
                legend_column,
                band_height,
            )
            .0
            {
                LegendPlace::Cell => (false, full),
                LegendPlace::Beside(area) => (true, area),
                LegendPlace::Below(area) => {
                    band = true;
                    (false, area)
                }
            }
        };
        let available = grid_area.size();
        // Tile positions relative to the panel origin, and the legend area.
        let (placements, legend_tile, columns, height) = if let Some(index) = focused {
            let legend_width = if legend_shown {
                FOCUS_LEGEND_WIDTH.min(available.x * 0.35)
            } else {
                0.0
            };
            let side = (available.x - legend_width)
                .min(available.y)
                .max(MINIMUM_TILE_WIDTH)
                .floor();
            (
                vec![(index, Rect::from_min_size(Pos2::ZERO, Vec2::splat(side)))],
                Rect::from_min_size(Pos2::new(side, 0.0), Vec2::new(legend_width, side)),
                1,
                side,
            )
        } else {
            let requested = requested_columns;
            self.larger_width_limit = None;
            let tiles = if side_legend || band || !legend_shown {
                count
            } else {
                count + 1
            };
            let layout = if self.larger_plots {
                // Automatic Larger plots show two whole rows in the visible height, or one row in
                // a low panel, with as many columns as fit. A chosen count of plots per row fills
                // the panel width instead, so fewer plots per row give larger plots. A plot keeps
                // the minimum readable width, so a narrow panel holds fewer plots per row. The
                // grid scrolls by whole rows. The maximum per row of Fit all does not apply.
                let rows_in_view = if available.y / 2.0 >= 360.0 { 2.0 } else { 1.0 };
                let target = (available.y / rows_in_view).max(MINIMUM_TILE_WIDTH);
                match (matrix, self.larger_columns) {
                    (Some(columns), _) => GridLayout {
                        columns,
                        tile: target.min(available.x / columns as f32).floor(),
                    },
                    (None, Some(chosen)) => {
                        // Return the plots per row that fit `width` at the minimum plot width,
                        // the column count, and the tile that fills `width`.
                        let plan = |width: f32| {
                            let fit = ((width / MINIMUM_TILE_WIDTH).floor() as usize).max(1);
                            let columns = chosen.min(fit).min(tiles).max(1);
                            (fit, columns, (width / columns as f32).floor())
                        };
                        // A grid taller than the panel scrolls, and its scroll bar takes width,
                        // so the plots then share the width beside the bar.
                        let (mut fit, mut columns, mut tile) = plan(available.x);
                        if tiles.div_ceil(columns) as f32 * tile > available.y + 0.5 {
                            (fit, columns, tile) =
                                plan(available.x - ui.spacing().scroll.allocated_width());
                        }
                        if chosen.min(tiles) > fit {
                            self.larger_width_limit = Some(fit);
                        }
                        GridLayout { columns, tile }
                    }
                    (None, None) => {
                        let columns = ((available.x / target).floor() as usize).clamp(1, tiles);
                        GridLayout {
                            columns,
                            tile: target.min(available.x / columns as f32).floor(),
                        }
                    }
                }
            } else if let Some(columns) = matrix {
                exact_grid(available, columns, tiles)
            } else {
                projection_grid(available, requested, tiles).unwrap_or(GridLayout {
                    columns: 1,
                    tile: available.x.max(1.0),
                })
            };
            let mut layout = layout;
            let rows = tiles.div_ceil(layout.columns);
            // A grid taller than the panel scrolls, and its scroll bar takes width; the tiles
            // then shrink to the width left beside the bar, so the right column stays whole.
            let bar = ui.spacing().scroll.allocated_width();
            if rows as f32 * layout.tile > available.y + 0.5
                && layout.columns as f32 * layout.tile > available.x - bar
            {
                layout.tile = ((available.x - bar) / layout.columns as f32)
                    .floor()
                    .max(1.0);
            }
            let grid_width = layout.columns as f32 * layout.tile;
            let left = ((available.x - grid_width) / 2.0).max(0.0);
            let grid = Rect::from_min_size(Pos2::new(left, 0.0), Vec2::new(grid_width, 0.0));
            let first = tile_rect(grid, count, layout.columns, layout.tile);
            let free_cells = layout.columns - count % layout.columns;
            (
                (0..count)
                    .map(|i| (i, tile_rect(grid, i, layout.columns, layout.tile)))
                    .collect(),
                Rect::from_min_size(
                    first.min,
                    Vec2::new(free_cells as f32 * layout.tile, layout.tile),
                ),
                layout.columns,
                rows as f32 * layout.tile,
            )
        };
        self.displayed_columns = columns;
        self.grid_space = (focused.is_none() && !self.larger_plots).then_some((full.size(), count));
        self.shown_columns = columns;
        // Fit all leaves a wide margin when the height limits square plots in a wide panel.
        self.wide_margin = focused.is_none()
            && !self.larger_plots
            && (columns as f32 * placements.first().map_or(0.0, |(_, tile)| tile.width()))
                + if side_legend { legend_column } else { 0.0 }
                < 0.72 * full.width();
        let pixels_per_point = ui.ctx().pixels_per_point();
        let identity = evidence_identity(&self.session, result);
        let colors: Vec<[u8; 3]> = display
            .quantities
            .iter()
            .map(|q| q.violation_color)
            .collect();
        let appearance = Appearance {
            colors: colors.clone(),
            display: display.display.clone(),
            common_bad: display.marker_criterion.is_none(),
        };
        let geometry_matches = live.variables.len() == result.configuration.variables.len()
            && live
                .variables
                .iter()
                .zip(&result.configuration.variables)
                .all(|(current, prior)| current.name == prior.name);
        let overlay = if geometry_matches {
            live.variables.clone()
        } else {
            result.configuration.variables.clone()
        };
        let busy = self.worker.is_busy();
        let selecting = self.tab == Tab::ValuesFromPlot;
        let stored = live.sample_data.is_some();
        let rejected_label = if stored {
            "Rejected row"
        } else {
            "Model rejected"
        };
        let texts: Vec<(String, String)> = display
            .quantities
            .iter()
            .map(|q| (q.display_name.clone(), q.violation_text.clone()))
            .collect();
        if self.legend.as_ref().is_none_or(|legend| {
            legend.evidence != identity
                || legend.colors != colors
                || legend.texts != texts
                || legend.display != display.display
                || legend.common_bad != display.marker_criterion.is_none()
        }) {
            let (entries, valid_counts, class_counts) =
                legend_entries(result, &display, rejected_label);
            self.legend = Some(LegendCache {
                evidence: identity,
                colors: colors.clone(),
                texts,
                display: display.display.clone(),
                common_bad: display.marker_criterion.is_none(),
                entries,
                valid_counts,
                class_counts,
            });
        }
        let valid_word = if display.physical_quantities.is_empty() {
            "good"
        } else {
            "valid"
        };
        let selected = self
            .session
            .selected()
            .map(|s| (s.projection_index, s.values.clone()));
        let hidden = self.hidden.clone();
        // An enlarged projection draws larger markers and labels. The View menu scales the plot text.
        let scale = if focused.is_some() { 1.4 } else { 1.0 };
        let text = self.text_scale * if focused.is_some() { 1.2 } else { 1.0 };
        // Small plots draw slightly smaller markers, so dense regions overlap less. Large plots
        // draw markers up to a quarter larger, so the marks keep their size relative to the plot.
        let side = placements
            .first()
            .map_or(300.0, |(_, tile)| plot_rect(*tile, text).width());
        let fit = (side / 260.0).clamp(0.8, 1.25);
        let most = result
            .projections
            .iter()
            .map(Projection::len)
            .max()
            .unwrap_or(0);
        let style = MarkerStyle {
            scale: self.marker_scale * scale * fit,
            opacity: self.marker_opacity,
            outline: self
                .dot_outline
                .unwrap_or(most <= AUTOMATIC_OUTLINE_SAMPLES),
            halo: false,
        };
        // The emphasized class is drawn again above the faded samples, each marker on a white disk.
        let halo_style = MarkerStyle {
            halo: true,
            ..style
        };
        let discs = DotDiscs::probe(ui.ctx(), style, pixels_per_point);
        let halo_discs = DotDiscs::probe(ui.ctx(), halo_style, pixels_per_point);
        self.disc_atlas_size = Some(ui.ctx().fonts(|fonts| fonts.font_image_size()));
        self.panel_caches.resize_with(count, || None);
        self.emphasis_caches.resize_with(count, || None);
        // A legend row under the pointer or the focus fades the other classes. A hidden class
        // stays hidden, so it gets no emphasis.
        // A class that the rebuilt legend no longer lists, for example a deactivated requirement,
        // cannot stay emphasized.
        let listed = |class: &SampleClass| {
            self.legend
                .as_ref()
                .is_some_and(|legend| legend.entries.iter().any(|entry| entry.class == *class))
        };
        if self.kept_emphasis.is_some_and(|class| !listed(&class)) {
            self.kept_emphasis = None;
        }
        let emphasis_hidden: Option<Vec<SampleClass>> = self
            .emphasis
            .filter(|class| !hidden.contains(class) && listed(class))
            .and_then(|class| {
                self.legend.as_ref().map(|legend| {
                    legend
                        .entries
                        .iter()
                        .map(|entry| entry.class)
                        .filter(|other| *other != class)
                        .collect()
                })
            });
        let mut emphasized = None;
        let mut keep_class = None;
        self.plot_rects = vec![None; count];
        let mut selection = None;
        let mut open_values = false;
        let mut warned = false;
        let mut toggle_focus = None;
        let mut class_popup_toggle: Option<usize> = None;
        // The tile whose class table is open, in screen points. A tile that this frame does not
        // draw, or that the grid scrolled out of view, gives none.
        let mut popup_anchor: Option<Rect> = None;
        let mut jump_focus = None;
        let mut scroll_to = None;
        let scroll_target = self.scroll_to_tile.take();
        // The projections that the grid shows now, for the list beside larger plots.
        let mut in_view = Vec::new();
        // The enlarged view lists every projection below its legend, so another plot is one
        // click away. Each entry holds the two shown variable names and the good count.
        let valid_counts: Vec<usize> = self
            .legend
            .as_ref()
            .map(|legend| legend.valid_counts.clone())
            .unwrap_or_default();
        let list_rows: Vec<(String, String, String)> = result
            .projections
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let name = |index: usize| {
                    shown_name(
                        &display.variables[index].display_name,
                        &display.variables[index].name,
                    )
                    .to_owned()
                };
                let count = valid_counts
                    .get(k)
                    .map_or_else(String::new, |count| format!("{count} {valid_word}"));
                (name(p.pair[0]), name(p.pair[1]), count)
            })
            .collect();
        let mut toggle_class = None;
        let line_state = if busy {
            LineState::LockedForJob
        } else if selecting {
            LineState::LockedForInspection
        } else {
            LineState::Draggable
        };
        let draggable = line_state == LineState::Draggable && geometry_matches;
        let mut collapse = None;
        let legend_state = LegendState {
            lines: line_state,
            selection: selected.is_some(),
            stored,
            hidden: &hidden,
            text: self.text_scale,
            marker_criterion: display.marker_criterion,
            band,
            legend_fontsize: display.display.legend_options.fontsize,
            box_color: plot_box_color(&display.display),
        };
        let mut grid_ui = ui.new_child(egui::UiBuilder::new().max_rect(grid_area));
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(&mut grid_ui, |ui| {
                let width = ui.available_width();
                let (area, _) = ui.allocate_exact_size(
                    Vec2::new(width, height.max(ui.available_height())),
                    Sense::hover(),
                );
                let painter = ui.painter_at(area);
                painter.rect_filled(area, 4.0, Color32::WHITE);
                painter.rect_stroke(
                    area,
                    4.0,
                    Stroke::new(1.0_f32, Color32::from_gray(205)),
                    egui::StrokeKind::Inside,
                );
                let origin = area.min.to_vec2();
                // Prepare pass: build every changed sample mesh of the shown tiles before the tile
                // loop draws them. Each mesh is a pure function of its projection, the display
                // configuration, the plot rectangle, the point scale, the hidden classes, and the
                // marker style, and each build has its own tessellator. So the builds are
                // independent, and threads give the same triangles as a build in the tile loop.
                // The plot rectangles, keys, and visibility tests are those of the tile loop.
                let mut builds = Vec::new();
                for (i, tile) in &placements {
                    let plot = plot_rect(tile.translate(origin), text);
                    if !plot.expand(2.0).intersect(painter.clip_rect()).is_positive() {
                        continue;
                    }
                    let key = panel_key(
                        identity,
                        plot,
                        pixels_per_point,
                        &appearance,
                        &hidden,
                        style,
                        discs,
                    );
                    if self.panel_caches[*i].as_ref().is_none_or(|c| c.key != key) {
                        builds.push(MeshBuild {
                            index: *i,
                            plot,
                            key,
                            hidden: &hidden,
                            style,
                            discs,
                            emphasis: false,
                        });
                    }
                    if let Some(others) = &emphasis_hidden {
                        let key = panel_key(
                            identity,
                            plot,
                            pixels_per_point,
                            &appearance,
                            others,
                            halo_style,
                            halo_discs,
                        );
                        if self.emphasis_caches[*i].as_ref().is_none_or(|c| c.key != key) {
                            builds.push(MeshBuild {
                                index: *i,
                                plot,
                                key,
                                hidden: others,
                                style: halo_style,
                                discs: halo_discs,
                                emphasis: true,
                            });
                        }
                    }
                }
                let rebuilt: usize = builds
                    .iter()
                    .map(|build| result.projections[build.index].len())
                    .sum();
                let workers = if rebuilt >= PARALLEL_MESH_SAMPLES {
                    self.mesh_workers
                } else {
                    WorkerCount::ONE
                };
                let meshes = map_ordered(workers, &builds, |_, build| {
                    panel_mesh(
                        &result.projections[build.index],
                        &display,
                        build.plot,
                        pixels_per_point,
                        build.hidden,
                        build.style,
                        build.discs,
                    )
                });
                for (build, mesh) in builds.into_iter().zip(meshes) {
                    let cache = if build.emphasis {
                        &mut self.emphasis_caches[build.index]
                    } else {
                        &mut self.panel_caches[build.index]
                    };
                    *cache = Some(PanelCache {
                        key: build.key,
                        origin: build.plot.min,
                        mesh: Arc::new(mesh),
                    });
                }
                for (i, tile) in &placements {
                    let (i, tile) = (*i, tile.translate(origin));
                    if scroll_target == Some(i) {
                        ui.scroll_to_rect(tile, Some(Align::TOP));
                    }
                    if ui.clip_rect().intersects(tile.shrink(tile.height() * 0.25)) {
                        in_view.push(i);
                    }
                    let p = &result.projections[i];
                    self.displayed_panels += 1;
                    self.displayed_samples += p.len();
                    let plot = plot_rect(tile, text);
                    self.plot_rects[i] = Some(plot);
                    // The dragged bound of this frame came from the earlier area of this plot.
                    // One more frame converts the pointer with the new area.
                    if self
                        .active_face
                        .is_some_and(|face| face.projection == i && face.plot != plot)
                    {
                        ui.ctx().request_repaint();
                    }
                    let [a, b] = p.pair;
                    let producing = &result.configuration.variables;
                    let map_x = |value: f64| {
                        data_to_screen(value, &producing[a], plot.left(), plot.right())
                    };
                    let map_y = |value: f64| {
                        data_to_screen(value, &producing[b], plot.bottom(), plot.top())
                    };
                    let lines = [
                        map_x(overlay[a].box_lower),
                        map_x(overlay[a].box_upper),
                        map_y(overlay[b].box_lower),
                        map_y(overlay[b].box_upper),
                    ];
                    if focused.is_none()
                        && selected.as_ref().is_some_and(|(index, _)| *index == i)
                    {
                        painter.rect_stroke(
                            tile.shrink(3.0),
                            6.0,
                            Stroke::new(2.0_f32, Color32::from_gray(110)),
                            egui::StrokeKind::Inside,
                        );
                    }
                    let current = Rect::from_x_y_ranges(lines[0]..=lines[1], lines[3]..=lines[2]);
                    painter
                        .with_clip_rect(plot.intersect(painter.clip_rect()))
                        .rect_filled(current, 0.0, BOX_FILL);
                    if focused.is_some() {
                        draw_grid_lines(&painter, plot, &producing[a], &producing[b]);
                    }
                    let key = panel_key(
                        identity,
                        plot,
                        pixels_per_point,
                        &appearance,
                        &hidden,
                        style,
                        discs,
                    );
                    let emphasis_key = emphasis_hidden.as_ref().map(|others| {
                        panel_key(
                            identity,
                            plot,
                            pixels_per_point,
                            &appearance,
                            others,
                            halo_style,
                            halo_discs,
                        )
                    });
                    let samples_clip = plot.expand(2.0).intersect(painter.clip_rect());
                    let samples_painter = painter.with_clip_rect(samples_clip);
                    // The samples of a tile outside the scrolled view have an empty clip
                    // rectangle, so egui would drop each of their shapes. Such a tile builds and
                    // moves no mesh: the cache keeps its last position, and the mesh moves once
                    // when the tile scrolls into view. Axes, counts, and controls stay drawn.
                    let samples_visible = samples_clip.is_positive();
                    // The prepare pass built every changed mesh, so these calls only move a
                    // kept mesh. The build closures stay as the definition of each mesh.
                    if samples_visible {
                        let mesh = cached_mesh(&mut self.panel_caches[i], key, plot, || {
                            panel_mesh(p, &display, plot, pixels_per_point, &hidden, style, discs)
                        });
                        samples_painter.add(Shape::Mesh(mesh));
                    }
                    if samples_visible
                        && let (Some(key), Some(others)) = (emphasis_key, &emphasis_hidden)
                    {
                        // A white veil fades every sample; then the emphasized class is drawn
                        // again above it. All samples stay drawn and counted.
                        samples_painter.rect_filled(
                            plot.expand(2.0),
                            0.0,
                            Color32::from_white_alpha(190),
                        );
                        // The veil covers only the samples: half of the box tint and the grid
                        // lines are drawn again below the emphasized class, so together with the
                        // faded tint below the veil the box keeps about its normal strength.
                        samples_painter.rect_filled(
                            current,
                            0.0,
                            Color32::from_rgba_premultiplied(3, 8, 24, 11),
                        );
                        if focused.is_some() {
                            draw_grid_lines(&samples_painter, plot, &producing[a], &producing[b]);
                        }
                        let mesh = cached_mesh(&mut self.emphasis_caches[i], key, plot, || {
                            panel_mesh(
                                p,
                                &display,
                                plot,
                                pixels_per_point,
                                others,
                                halo_style,
                                halo_discs,
                            )
                        });
                        samples_painter.add(Shape::Mesh(mesh));
                    }
                    draw_axes(
                        &painter,
                        plot,
                        &display.variables[a],
                        &display.variables[b],
                        &producing[a],
                        &producing[b],
                        AxisText {
                            scale: text,
                            labels: &display.display.axis_labels_options,
                        },
                    );
                    // The axis labels name the plot, and its class table holds the counts, so the
                    // tile has no title. The top margin holds the Selected badge and the icons.
                    let header_middle = plot.top() - 12.0 * text;
                    if focused.is_none()
                        && selected.as_ref().is_some_and(|(index, _)| *index == i)
                    {
                        // The badge starts at the plot edge, right of the power of ten of the
                        // vertical axis.
                        let badge = painter.layout_no_wrap(
                            "Selected".to_owned(),
                            FontId::proportional(12.5 * text),
                            Color32::WHITE,
                        );
                        let size = badge.size() + Vec2::new(10.0, 2.0);
                        let rect = Rect::from_min_size(
                            Pos2::new(plot.left(), header_middle - size.y / 2.0),
                            size,
                        );
                        painter.rect_filled(rect, 3.0, Color32::from_gray(100));
                        painter.galley(rect.min + Vec2::new(5.0, 1.0), badge, Color32::WHITE);
                    }
                    // The enlarge control is a real button, so the keyboard can focus it and Enter presses it.
                    let icon = Rect::from_center_size(
                        Pos2::new(plot.right() - 10.0, header_middle),
                        Vec2::splat(20.0),
                    );
                    let action = if focused.is_some() {
                        "Show all"
                    } else {
                        "Enlarge"
                    };
                    // A class button left of the enlarge control opens a pinned table of the
                    // plotted classes of this projection, so the counts need no selection.
                    let classes_icon = icon.translate(Vec2::new(-26.0, 0.0));
                    let classes_response = ui
                        .put(
                            classes_icon.expand(2.0).intersect(tile),
                            egui::Button::new("").frame(false),
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Show the plotted classes of this projection: counts and shares.");
                    classes_response.widget_info(|| {
                        egui::WidgetInfo::labeled(
                            egui::WidgetType::Button,
                            true,
                            "Plotted classes of this projection",
                        )
                    });
                    classes_icon_mark(
                        &painter,
                        classes_icon,
                        classes_response.hovered()
                            || classes_response.has_focus()
                            || self.class_popup == Some(i),
                    );
                    if classes_response.clicked() {
                        class_popup_toggle = Some(i);
                        // A keyboard press moves the focus into the table; closing the table
                        // returns the focus to this button.
                        self.class_popup_return = Some(classes_response.id);
                        self.class_popup_focus = classes_response.has_focus();
                    }
                    let icon_response = ui
                        // The hit area is larger than the icon but stays inside the tile, so it
                        // never extends the scrolled content.
                        .put(icon.expand(3.0).intersect(tile), egui::Button::new("").frame(false))
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text(if focused.is_some() {
                            "Show all projections. Enter also does this while the control has the keyboard focus."
                        } else {
                            "Enlarge this projection."
                        });
                    let action_name = format!(
                        "{action} {} × {}",
                        shown_name(&display.variables[a].display_name, &display.variables[a].name),
                        shown_name(&display.variables[b].display_name, &display.variables[b].name)
                    );
                    icon_response.widget_info(|| {
                        egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &action_name)
                    });
                    let tile_hovered = ui.rect_contains_pointer(tile);
                    let active = icon_response.hovered() || icon_response.has_focus();
                    enlarge_icon(&painter, icon, focused.is_some(), active, tile_hovered);
                    let classes_active =
                        classes_response.hovered() || classes_response.has_focus();
                    if tile_hovered || icon_response.has_focus() || classes_response.has_focus() {
                        // A label left of both icons names the action of the icon under the
                        // pointer or the focus, or else the enlarge action of the tile. It never
                        // covers an icon.
                        let (text, highlighted) = if classes_active {
                            ("Classes", true)
                        } else {
                            (action, active)
                        };
                        let label = painter.layout_no_wrap(
                            text.to_owned(),
                            FontId::proportional(12.0),
                            if highlighted { BOX_COLOR } else { Color32::from_gray(70) },
                        );
                        let position = Pos2::new(
                            classes_icon.left() - label.size().x - 5.0,
                            icon.center().y - label.size().y / 2.0,
                        );
                        painter.rect_filled(
                            Rect::from_min_size(position, label.size()).expand(2.0),
                            3.0,
                            Color32::WHITE,
                        );
                        painter.galley(position, label, TEXT_COLOR);
                    }
                    if self.class_popup == Some(i) {
                        // The open class table follows its tile and marks it with a frame.
                        popup_anchor = Some(tile);
                        painter.rect_stroke(
                            tile.shrink(3.0),
                            6.0,
                            Stroke::new(2.0_f32, Color32::from_gray(110)),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if icon_response.clicked() {
                        toggle_focus = Some(i);
                    }
                    // `patch_relative_width` sets the grab tolerance of a bound line as a fraction of the
                    // design-space length of its variable, which the axis of that variable spans. A thin line
                    // keeps at least the native tolerance, so it stays easy to grab.
                    let [grab_x, grab_y] = grab_tolerances(&display.display, plot);
                    // The offset is the signed distance from the position to the line.
                    let near_bound = |position: Pos2| {
                        [
                            (a, false, lines[0] - position.x, grab_x),
                            (a, true, lines[1] - position.x, grab_x),
                            (b, false, lines[2] - position.y, grab_y),
                            (b, true, lines[3] - position.y, grab_y),
                        ]
                        .into_iter()
                        .filter(|item| item.2.abs() <= item.3)
                        .min_by(|left, right| left.2.abs().total_cmp(&right.2.abs()))
                        .map(|(coordinate, upper, offset, _)| DragFace {
                            projection: i,
                            coordinate,
                            upper,
                            offset,
                            origin: position,
                            plot,
                            moved: false,
                        })
                    };
                    let mut highlighted = self.active_face.filter(|f| f.projection == i);
                    if !busy {
                        let response = ui.interact(
                            plot.expand(GRAB_DISTANCE),
                            ui.id().with(("xray-plot", i)),
                            Sense::click_and_drag(),
                        );
                        let command = ui.input(|input| input.modifiers.command);
                        let mut select_at = |position: Pos2| {
                            if self.session.projections_current() {
                                let x = screen_to_data(
                                    position.x,
                                    &producing[a],
                                    plot.left(),
                                    plot.right(),
                                );
                                let y = screen_to_data(
                                    position.y,
                                    &producing[b],
                                    plot.bottom(),
                                    plot.top(),
                                );
                                selection = Some((i, x, y));
                            } else {
                                warned = true;
                            }
                        };
                        if selecting || command {
                            if response.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                            }
                            if response.clicked()
                                && let Some(position) = response.interact_pointer_pos()
                            {
                                select_at(position);
                                open_values = !selecting;
                            }
                        }
                        if !selecting && geometry_matches {
                            if !command
                                && let Some(position) = response.hover_pos()
                                && let Some(face) = near_bound(position)
                            {
                                highlighted = highlighted.or(Some(face));
                                ui.ctx().set_cursor_icon(
                                    if face.coordinate == a
                                        && (position.x - lines[usize::from(face.upper)]).abs()
                                            <= grab_x
                                    {
                                        egui::CursorIcon::ResizeHorizontal
                                    } else {
                                        egui::CursorIcon::ResizeVertical
                                    },
                                );
                            }
                            // egui starts the drag of an area that also senses clicks only after
                            // the pointer moves 6 points, because until then the press can still
                            // be a click. The press itself grabs the line instead, so the line
                            // follows the pointer from the first move. `follow_dragged_bound`
                            // moves the bound at the start of each later frame, before anything
                            // draws.
                            if !command
                                && response.is_pointer_button_down_on()
                                && ui.input(|input| input.pointer.primary_pressed())
                            {
                                let origin = ui.input(|input| input.pointer.press_origin());
                                self.active_face = origin.and_then(near_bound);
                            }
                            if response.drag_stopped() {
                                self.active_face = None;
                            }
                        }
                    }
                    let clipped =
                        painter.with_clip_rect(plot.expand(3.0).intersect(painter.clip_rect()));
                    let highlighted = highlighted.filter(|_| draggable).map(|face| {
                        usize::from(face.coordinate != a) * 2 + usize::from(face.upper)
                    });
                    draw_patches(&clipped, plot, lines, &display.display);
                    draw_box_lines(
                        &clipped,
                        plot,
                        lines,
                        highlighted,
                        draggable,
                        &display.display,
                    );
                    if let Some((index, values)) = &selected
                        && let (Some(x), Some(y)) = (values.get(a), values.get(b))
                    {
                        let center = Pos2::new(map_x(*x), map_y(*y));
                        if *index == i {
                            selected_sample_marker(&clipped, plot, center);
                        } else {
                            selected_design_marker(&clipped, center);
                        }
                    }
                }
                if legend_shown && !side_legend && !band && let Some(cached) = &self.legend {
                    let area = legend_tile.translate(origin).shrink(10.0);
                    // The enlarged view frames its legend, as the side column does.
                    let frame = painter.add(Shape::Noop);
                    let (clicked, pointed, kept, bottom) =
                        legend_area(ui, &painter, area, cached, &legend_state);
                    toggle_class = clicked;
                    emphasized = pointed;
                    keep_class = kept;
                    if focused.is_some() {
                        let framed = Rect::from_min_max(
                            area.min - Vec2::splat(8.0),
                            Pos2::new(area.right() + 4.0, (bottom + 10.0).min(area.bottom())),
                        );
                        painter.set(
                            frame,
                            Shape::Rect(egui::epaint::RectShape::new(
                                framed,
                                4.0,
                                Color32::WHITE,
                                Stroke::new(1.0_f32, Color32::from_gray(205)),
                                egui::StrokeKind::Inside,
                            )),
                        );
                    }
                    if let Some(current) = focused {
                        let list = Rect::from_min_max(
                            Pos2::new(area.left() - 8.0, bottom + 24.0),
                            Pos2::new(area.right() + 4.0, area.bottom()),
                        );
                        jump_focus = projection_list(
                            ui,
                            &painter,
                            list,
                            &list_rows,
                            Some(current),
                            &[],
                        );
                    }
                    if hide_legend_button(ui, area, self.text_scale) {
                        collapse = Some(true);
                    }
                }
            });
        if band && let Some(cached) = &self.legend {
            // The band starts below the last grid row, so it follows the plots it explains.
            let top = (full.top() + height + 8.0).min(full.bottom() - band_height);
            let strip = Rect::from_min_max(
                Pos2::new(full.left(), top),
                Pos2::new(full.right(), (top + band_height).min(full.bottom())),
            );
            let painter = ui.painter_at(strip);
            let frame = painter.add(Shape::Noop);
            let (clicked, pointed, kept, _) =
                legend_area(ui, &painter, strip.shrink(12.0), cached, &legend_state);
            toggle_class = clicked;
            emphasized = pointed;
            keep_class = kept;
            painter.set(
                frame,
                Shape::Rect(egui::epaint::RectShape::new(
                    strip,
                    4.0,
                    Color32::WHITE,
                    Stroke::new(1.0_f32, Color32::from_gray(205)),
                    egui::StrokeKind::Inside,
                )),
            );
            if hide_legend_button(ui, strip.shrink(12.0), self.text_scale) {
                collapse = Some(true);
            }
        }
        if side_legend && let Some(cached) = &self.legend {
            let column = Rect::from_min_size(
                Pos2::new(grid_area.right() + 8.0, full.top()),
                Vec2::new(LEGEND_COLUMN_WIDTH, full.height()),
            );
            let painter = ui.painter_at(column);
            // The frame fits the legend content, so the column does not look empty below it.
            let frame = painter.add(Shape::Noop);
            let (clicked, pointed, kept, bottom) =
                legend_area(ui, &painter, column.shrink(12.0), cached, &legend_state);
            toggle_class = clicked;
            emphasized = pointed;
            keep_class = kept;
            let framed = Rect::from_min_max(
                column.min,
                Pos2::new(column.right(), (bottom + 12.0).min(column.bottom())),
            );
            painter.set(
                frame,
                Shape::Rect(egui::epaint::RectShape::new(
                    framed,
                    4.0,
                    Color32::WHITE,
                    Stroke::new(1.0_f32, Color32::from_gray(205)),
                    egui::StrokeKind::Inside,
                )),
            );
            // The button comes after the frame, so the frame does not paint over it.
            if hide_legend_button(ui, column.shrink(12.0), self.text_scale) {
                collapse = Some(true);
            }
            // Beside larger plots, the free column below the legend lists every projection, so
            // a plot below the visible rows is one click away.
            let list =
                Rect::from_min_max(Pos2::new(column.left(), framed.bottom() + 12.0), column.max);
            scroll_to = projection_list(ui, &painter, list, &list_rows, None, &in_view);
        }
        ui.advance_cursor_after_rect(full);
        if let Some(collapsed) = collapse {
            self.legend_collapsed = collapsed;
        }
        if let Some(index) = toggle_focus {
            self.focused = if focused.is_some() { None } else { Some(index) };
        }
        if let Some(index) = jump_focus {
            self.focused = Some(index);
        }
        if let Some(index) = class_popup_toggle {
            self.class_popup = (self.class_popup != Some(index)).then_some(index);
            ui.ctx().request_repaint();
        }
        let grid_view = grid_area;
        // The pinned class table of one projection. Its rows emphasize their classes, as legend
        // rows do.
        if let Some(index) = self.class_popup.filter(|index| *index < count)
            && let Some(source) = popup_anchor.filter(|tile| grid_view.intersects(*tile))
            && let Some(legend) = self.legend.as_ref()
            && let Some(counts) = legend.class_counts.get(index)
        {
            let total = result.projections[index].len();
            let (x, y, _) = &list_rows[index];
            let fresh = self.projections_fresh();
            let mut close = false;
            let mut pointed = None;
            let mut kept = None;
            // The table stands beside its tile, on the side with more room, so its own plot stays
            // visible; the plot panel bounds it.
            let right_room = grid_view.right() - source.right();
            let left_room = source.left() - grid_view.left();
            let (pivot, position) = if right_room >= left_room {
                (
                    egui::Align2::LEFT_TOP,
                    source.right_top() + Vec2::new(4.0, 0.0),
                )
            } else {
                (
                    egui::Align2::RIGHT_TOP,
                    source.left_top() - Vec2::new(4.0, 0.0),
                )
            };
            let shown = egui::Area::new(Id::new("xray-class-popup"))
                .order(egui::Order::Foreground)
                .pivot(pivot)
                .fixed_pos(position)
                .constrain_to(grid_view)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        let mut heading = LayoutJob::default();
                        append_label(&mut heading, x, 15.0, TEXT_COLOR);
                        append_text(&mut heading, " × ", 15.0, TEXT_COLOR);
                        append_label(&mut heading, y, 15.0, TEXT_COLOR);
                        append_text(&mut heading, ": plotted classes", 15.0, TEXT_COLOR);
                        ui.label(heading);
                        let rule = marker_sentence(display.marker_criterion, stored);
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!(
                                    "{total} {} in this projection.{rule}",
                                    if stored { "rows" } else { "samples" },
                                ))
                                .color(WEAK_TEXT_COLOR),
                            )
                            .wrap(),
                        );
                        // Counts of historical samples describe earlier inputs.
                        if !fresh {
                            ui.label(
                                RichText::new(
                                    "The shown samples come from earlier inputs. Press Update Plot for current counts.",
                                )
                                .color(WARNING_COLOR),
                            );
                        }
                        ui.set_max_width(520.0);
                        // The rows emphasize their classes; the line says so, because the rows
                        // look like plain table text.
                        ui.label(RichText::new(CLASS_EMPHASIS).color(WEAK_TEXT_COLOR));
                        (pointed, kept) = class_table(
                            ui,
                            "xray-class-popup-table",
                            &legend.entries,
                            counts,
                            total,
                            std::mem::take(&mut self.class_popup_focus),
                        );
                        let close_button = ui
                            .button("Close")
                            .on_hover_text("Close this table. Escape or a click elsewhere also closes it.");
                        if close_button.clicked() {
                            close = true;
                        }
                    });
                });
            // A click outside the table and outside every class button closes it.
            let outside = ui.input(|i| {
                i.pointer.primary_clicked()
                    && i.pointer
                        .interact_pos()
                        .is_some_and(|pos| !shown.response.rect.contains(pos))
            });
            if close || (outside && class_popup_toggle.is_none()) {
                self.class_popup = None;
                if close && let Some(id) = self.class_popup_return.take() {
                    ui.ctx().memory_mut(|memory| memory.request_focus(id));
                }
            }
            emphasized = emphasized.or(pointed);
            if let Some(class) = kept {
                keep_class = Some(class);
            }
        } else if class_popup_toggle.is_none() && self.class_popup.is_some() {
            // The tile of the table is not in view, for example because another projection is
            // enlarged or the grid scrolled; the table closes, so it does not return later.
            self.class_popup = None;
        }
        if let Some(index) = scroll_to {
            self.scroll_to_tile = Some(index);
            ui.ctx().request_repaint();
        }
        // The tiles come before the legend in each frame, so a new emphasis needs one more frame.
        if let Some(class) = keep_class {
            self.kept_emphasis = (self.kept_emphasis != Some(class)).then_some(class);
        }
        // A row under the pointer or the focus wins; otherwise a kept emphasis stays. A row of
        // the class table on Values from Plot also emphasizes its class.
        let emphasized = emphasized
            .or(self.card_emphasis.take())
            .or(self.kept_emphasis);
        if emphasized != self.emphasis {
            self.emphasis = emphasized;
            ui.ctx().request_repaint();
        }
        if let Some(class) = toggle_class {
            if self.kept_emphasis == Some(class) {
                self.kept_emphasis = None;
            }
            match self.hidden.iter().position(|c| *c == class) {
                Some(k) => {
                    self.hidden.remove(k);
                }
                None => self.hidden.push(class),
            }
        }
        if warned {
            self.set_status(
                "Selection unavailable: the shown samples do not describe the current inputs. Press Update Plot first.",
                Severity::Warning,
            );
        }
        if let Some((i, x, y)) = selection {
            let answer = self.session.select_nearest(i, x, y).map(|_| ());
            if answer.is_ok() && open_values {
                self.tab = Tab::ValuesFromPlot;
                self.set_inputs_hidden(false);
            }
            self.handle(answer);
        }
    }
}

impl eframe::App for XRayApp {
    /// Paint the native application and poll jobs once for this operating-system frame.
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.ui(ctx);
    }
}

/// Open the native desktop window, and start Update Plot when the session holds no current projections.
///
/// `workers` sets both [`XRayApp::set_model_workers`] and [`XRayApp::set_mesh_workers`]; one worker keeps
/// every loop serial. The call returns when the window closes. Call it only from an interactive main thread;
/// [`XRayApp::render_headless`] draws a frame without a window.
///
/// # Errors
///
/// The errors of [`XRayApp::refresh`], and `Worker` when the native window fails.
pub fn run_native(
    session: XRaySession,
    registry: EvaluatorRegistry,
    seed: u64,
    workers: WorkerCount,
) -> Result<()> {
    let mut app = XRayApp::new(session, registry, seed);
    app.set_model_workers(workers);
    app.set_mesh_workers(workers);
    app.native_window = true;
    if !app.session.projections_current() {
        app.refresh()?;
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 900.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Solution Space Box X-Ray",
        options,
        Box::new(move |_cc| Ok(Box::new(app))),
    )
    .map_err(|e| XRayError::Worker(format!("native window failed: {e}")))
}

/// Install the light style of the window once per context.
/// The style fixes the light theme, larger text, consistent spacing, and visible field borders.
fn install_style(ctx: &egui::Context) {
    let id = Id::new("xray-style-installed");
    if ctx.data(|data| data.get_temp::<bool>(id)).unwrap_or(false) {
        return;
    }
    ctx.set_theme(egui::ThemePreference::Light);
    ctx.set_style_of(egui::Theme::Light, window_style());
    ctx.data_mut(|data| data.insert_temp(id, true));
}

/// Return the style of the window: text sizes, spacing, and the light colors.
fn window_style() -> egui::Style {
    let mut style = egui::Style {
        visuals: window_visuals(),
        ..Default::default()
    };
    style.text_styles = [
        (TextStyle::Small, FontId::proportional(12.0)),
        (TextStyle::Body, FontId::proportional(14.0)),
        (TextStyle::Button, FontId::proportional(14.0)),
        (TextStyle::Heading, FontId::proportional(18.0)),
        (TextStyle::Monospace, FontId::monospace(13.5)),
    ]
    .into();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 4.0);
    style.spacing.interact_size.y = 24.0;
    // Solid scroll bars stay visible, so content below the edge of a panel is discoverable.
    style.spacing.scroll = egui::style::ScrollStyle {
        foreground_color: true,
        ..egui::style::ScrollStyle::solid()
    };
    style
}

/// Return the light colors of the window, which match the white projection tiles.
/// Text fields and buttons carry a visible border, so an editable field reads as editable.
fn window_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::light();
    // Disabled buttons look clearly disabled. The tabs raise this alpha while a job runs, so the
    // locked values stay readable there.
    visuals.disabled_alpha = 0.4;
    let border = Stroke::new(1.0_f32, Color32::from_gray(165));
    visuals.override_text_color = Some(TEXT_COLOR);
    visuals.panel_fill = Color32::from_gray(243);
    visuals.extreme_bg_color = Color32::WHITE;
    visuals.faint_bg_color = Color32::from_gray(247);
    visuals.widgets.inactive.bg_stroke = border;
    // Check marks and menu arrows use this stroke; the light default reads as disabled.
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.5_f32, TEXT_COLOR);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_gray(232);
    visuals.widgets.inactive.bg_fill = Color32::from_gray(232);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_gray(222);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BOX_COLOR);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Color32::from_gray(205));
    visuals.selection.bg_fill = BOX_TINT;
    visuals.selection.stroke = Stroke::new(1.0_f32, BOX_COLOR);
    for widget in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        widget.corner_radius = egui::CornerRadius::same(4);
    }
    visuals
}

/// Return one large command button. A primary button has the accent fill and white text.
/// Place `widget` in `rect` without moving the layout cursor of `ui`, and return its response.
/// `id_salt` gives the widget a stable identity, which must be unique among the children of `ui`.
///
/// `Ui::put` moves the cursor of a top-down layout to the bottom edge of the placed widget. A
/// button that `put` places inside an area that `ui` already allocated therefore moves every later
/// widget, by the distance between the two bottom edges. This helper draws the widget in a child
/// `Ui` that `ui` does not allocate, so the area below stays where it is.
fn put_in_place(
    ui: &mut egui::Ui,
    rect: Rect,
    id_salt: &str,
    widget: impl egui::Widget,
) -> egui::Response {
    ui.new_child(
        egui::UiBuilder::new()
            .id_salt(id_salt)
            .max_rect(rect)
            .layout(egui::Layout::centered_and_justified(
                egui::Direction::TopDown,
            )),
    )
    .add(widget)
}

/// The shortcut key appears inside the button, so the keyboard command stays discoverable.
fn command_button(text: &str, shortcut: &str, primary: bool) -> egui::Button<'static> {
    let mut label = RichText::new(text.to_owned()).size(15.0);
    let mut key = RichText::new(shortcut.to_owned()).size(12.5);
    if primary {
        label = label.strong().color(Color32::WHITE);
        key = key.color(Color32::from_rgb(205, 218, 250));
    } else {
        key = key.color(WEAK_TEXT_COLOR);
    }
    let button = egui::Button::new(label).shortcut_text(key);
    if primary {
        button.fill(BOX_COLOR)
    } else {
        button
    }
}

/// Draw one drag value in the style of a text field: a white ground and the monospace font.
fn drag_value(ui: &mut egui::Ui, value: egui::DragValue<'_>) -> egui::Response {
    ui.scope(|ui| {
        let visuals = &mut ui.visuals_mut().widgets;
        visuals.inactive.weak_bg_fill = Color32::WHITE;
        visuals.inactive.bg_fill = Color32::WHITE;
        visuals.hovered.weak_bg_fill = Color32::WHITE;
        ui.style_mut().override_text_style = Some(TextStyle::Monospace);
        ui.add(value.speed(0.1).min_decimals(0))
    })
    .inner
}

/// Return the placeholder text of an empty text field, in the weak text color and italics.
/// The window's text color applies to field text, so a placeholder needs its own color.
fn hint_text(text: &str) -> RichText {
    RichText::new(text).color(Color32::from_gray(140)).italics()
}

/// Draw a short explanation in the weak text color. It wraps at the available width.
fn hint(ui: &mut egui::Ui, text: &str) {
    ui.add(egui::Label::new(RichText::new(text).color(WEAK_TEXT_COLOR)).wrap());
}

/// Draw one collapsible section of a tab: a heading that opens and closes it, and a group of controls.
/// A closed section keeps a long tab short, so its lower controls stay within reach.
/// A section link stores the title of its section; the section then opens and scrolls into view.
fn section(ui: &mut egui::Ui, title: &str, contents: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(6.0);
    let jump = Id::new("xray-section-jump");
    let requested = ui
        .ctx()
        .data(|data| data.get_temp::<String>(jump))
        .as_deref()
        == Some(title);
    let mut header =
        egui::CollapsingHeader::new(RichText::new(title).size(16.5).strong().color(TEXT_COLOR))
            .id_salt(("xray-section", title))
            .default_open(true);
    if requested {
        header = header.open(Some(true));
    }
    let response = header.show_unindented(ui, |ui| group(ui, contents));
    if requested {
        ui.scroll_to_rect(response.header_response.rect, Some(Align::TOP));
        ui.ctx().data_mut(|data| data.remove::<String>(jump));
    }
}

/// Draw links that open one section of a long tab and scroll it into view.
fn section_links(ui: &mut egui::Ui, titles: &[(&str, &str)]) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Go to").color(WEAK_TEXT_COLOR));
        for (title, short) in titles {
            if ui
                .button(*short)
                .on_hover_text(format!("Open {title} and scroll to it."))
                .clicked()
            {
                ui.ctx().data_mut(|data| {
                    data.insert_temp(Id::new("xray-section-jump"), (*title).to_owned())
                });
            }
        }
    });
}

/// Draw the heading of one section of a tab.
fn section_heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(text).size(16.5).strong().color(TEXT_COLOR));
    ui.add_space(2.0);
}

/// Draw the title of one group: a label and an optional description, both with their subscripts.
fn title_row(ui: &mut egui::Ui, label: &str, description: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(label_layout(label, 15.5, TEXT_COLOR));
        if !description.is_empty() {
            ui.label(label_layout(description, 14.0, WEAK_TEXT_COLOR));
        }
    });
}

/// Draw the reason of a rejected field below its row, when the rejected field is one of `ids`.
fn rejected_note(ui: &mut egui::Ui, fields: &FieldEdits, ids: &[Id]) {
    if let Some(note) = fields.rejected_note(ids) {
        ui.label(
            RichText::new(format!("✖ Not applied: {}", first_sentence(note))).color(ERROR_COLOR),
        )
        .on_hover_text(format!("Not applied: {note}"));
    }
}

/// Return `text` shortened to `fitting` characters around one ellipsis, or `None` when it fits.
/// The end keeps about two thirds of the room, because the end of a path names its folder.
fn elide_middle(text: &str, fitting: usize) -> Option<String> {
    let count = text.chars().count();
    if count <= fitting {
        return None;
    }
    let tail = (fitting - 1) * 2 / 3;
    let head = fitting - 1 - tail;
    let start: String = text.chars().take(head).collect();
    let end: String = text.chars().skip(count - tail).collect();
    Some(format!("{start}…{end}"))
}

/// Return the first sentence of `text`, which ends at the first period that a space follows.
/// A text without such a period is returned whole.
fn first_sentence(text: &str) -> &str {
    text.find(". ").map_or(text, |at| &text[..=at])
}

/// Return the short form of a rejection message: the text after the field name.
fn rejected_note_text(message: &str) -> String {
    message
        .split_once(": ")
        .map_or(message, |(_, rest)| rest)
        .to_owned()
}

/// Draw content that can be wider than the side panel inside a horizontal scroll area.
/// The side panel can be resized, so content wider than the panel would otherwise widen it, and
/// the plots and sliders would move without a user action.
fn fit_width(ui: &mut egui::Ui, id: &str, contents: impl FnOnce(&mut egui::Ui)) {
    egui::ScrollArea::horizontal()
        .id_salt(id)
        .auto_shrink([false, true])
        .show(ui, contents);
}

/// Draw one path field with a Browse button on its right. Return whether Browse was clicked.
/// All path fields share one height, so the forms align.
fn path_row(ui: &mut egui::Ui, text: &mut String, placeholder: &str) -> bool {
    let mut browse = false;
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 96.0 - 2.0 * f32::from(FIELD_MARGIN) - 4.0).max(120.0);
        ui.add(
            egui::TextEdit::singleline(text)
                .desired_width(width)
                .margin(FIELD_MARGIN)
                .min_size(Vec2::new(0.0, FIELD_HEIGHT))
                .hint_text(hint_text(placeholder)),
        );
        browse = ui
            .add(egui::Button::new("Browse…").min_size(Vec2::new(86.0, FIELD_HEIGHT)))
            .on_hover_text("Choose the path in a file browser.")
            .clicked();
    });
    browse
}

/// Break a path into lines of at most `limit` characters after its separators `\` and `/`.
/// A folder name longer than a line stays whole on its own line.
fn wrap_path(path: &str, limit: usize) -> String {
    let mut lines: Vec<String> = vec![String::new()];
    let mut part = String::new();
    let flush = |part: &mut String, lines: &mut Vec<String>| {
        let line = lines.last_mut().expect("lines start with one line");
        if !line.is_empty() && line.chars().count() + part.chars().count() > limit {
            lines.push(std::mem::take(part));
        } else {
            line.push_str(part);
            part.clear();
        }
    };
    for character in path.chars() {
        part.push(character);
        if character == '\\' || character == '/' {
            flush(&mut part, &mut lines);
        }
    }
    flush(&mut part, &mut lines);
    lines.join("\n")
}

/// Return exact numbers padded on the right so that, right-aligned in a monospace column, their
/// decimal points line up. A number without a decimal point aligns as an integer. The padding is
/// display only; the numbers keep every digit.
fn aligned_numbers(texts: &[String]) -> Vec<String> {
    let fraction = |text: &str| {
        if text.contains(['e', 'E']) || text.chars().any(char::is_alphabetic) {
            return None;
        }
        text.find('.').map(|dot| text[dot + 1..].chars().count())
    };
    let longest = texts
        .iter()
        .filter_map(|text| fraction(text))
        .max()
        .unwrap_or(0);
    texts
        .iter()
        .map(|text| {
            let pad = match fraction(text) {
                Some(digits) => longest - digits,
                None if longest > 0 && text.chars().all(|c| c.is_ascii_digit() || c == '-') => {
                    longest + 1
                }
                None => 0,
            };
            format!("{text}{}", " ".repeat(pad))
        })
        .collect()
}

/// Return a number with at most four significant digits, such as `2.756e5` or `0.1908`, for a compact table.
fn compact_number(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return exact_text(value);
    }
    let exponent = value.abs().log10().floor() as i32;
    if !(-3..5).contains(&exponent) {
        let mantissa = value / 10_f64.powi(exponent);
        let text = format!("{mantissa:.3}");
        let text = text.trim_end_matches('0').trim_end_matches('.');
        return format!("{text}e{exponent}");
    }
    let text = format!("{value:.*}", (3 - exponent).max(0) as usize);
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

/// Explain whether a stopping reason is an ordinary end, a work limit, or a failure, in plain words.
/// The implication of a stopping reason that ended the search before its stopping test. The
/// status field and the Post-processing tab draw it in the warning color.
const NOT_CONVERGED: &str = "Convergence was not established.";

/// Return one short sentence that states what a stopping reason implies for the found box.
/// The status line shows it after the reason, so the outcome line says whether the search met its
/// stopping test. `termination_explanation` holds the longer text of the Post-processing tab.
fn termination_implication(reason: SsoTerminationReason) -> &'static str {
    match reason {
        SsoTerminationReason::ConsolidationComplete
        | SsoTerminationReason::ExplorationConverged => "The search met its stopping test.",
        SsoTerminationReason::IterationLimit
        | SsoTerminationReason::EvaluationLimit
        | SsoTerminationReason::ConsolidationEvaluationLimit
        | SsoTerminationReason::ExplorationEvaluationLimit
        | SsoTerminationReason::WorkLimit => NOT_CONVERGED,
        SsoTerminationReason::Stopped => "The search ended before its stopping test.",
        SsoTerminationReason::NotRun => "The result holds no search evidence.",
        SsoTerminationReason::NoValidSample => {
            "Update Plot shows which samples of the box are good."
        }
        SsoTerminationReason::GeometryUnavailable | SsoTerminationReason::GeometryIncomplete => {
            "The search could not test its progress."
        }
    }
}

fn termination_explanation(reason: SsoTerminationReason) -> &'static str {
    match reason {
        SsoTerminationReason::ConsolidationComplete
        | SsoTerminationReason::ExplorationConverged => {
            "An ordinary end: the search met its stopping test. The samples still do not certify every design in the box."
        }
        SsoTerminationReason::IterationLimit => {
            "The search used all of its iterations. This is not convergence: more iterations can change the box. Increase the iteration count or the samples per iteration in the optimization options to search longer."
        }
        SsoTerminationReason::EvaluationLimit
        | SsoTerminationReason::ConsolidationEvaluationLimit
        | SsoTerminationReason::ExplorationEvaluationLimit
        | SsoTerminationReason::WorkLimit => {
            "The search used all of its allowed model evaluations or work. This is not convergence: more work can change the box."
        }
        SsoTerminationReason::Stopped => "A request stopped the search before its stopping test.",
        SsoTerminationReason::NotRun => {
            "No complete evaluation batch ran, so the result holds no search evidence."
        }
        SsoTerminationReason::NoValidSample => {
            "One of two facts stopped the search: no accepted sample that meets every requirement remains in the returned box, or the last consolidation batch was invalid and the search rolled back to the box before it. The result does not state which one applies. Update Plot samples the returned box, so its plots show which samples there are good."
        }
        SsoTerminationReason::GeometryUnavailable | SsoTerminationReason::GeometryIncomplete => {
            "A geometry step of the search was unavailable, so the search could not test its progress."
        }
    }
}

/// Draw light grid lines at the ticks of both axes. Only an enlarged projection uses them, so values read easily.
fn draw_grid_lines(
    painter: &egui::Painter,
    plot: Rect,
    x_range: &crate::DesignVariable,
    y_range: &crate::DesignVariable,
) {
    let stroke = Stroke::new(1.0_f32, Color32::from_gray(232));
    let x_ticks = axis_ticks(
        x_range.lower,
        x_range.upper,
        ((plot.width() / 60.0) as usize).clamp(2, 12),
    );
    let y_ticks = axis_ticks(
        y_range.lower,
        y_range.upper,
        ((plot.height() / 60.0) as usize).clamp(2, 12),
    );
    for value in &x_ticks.values {
        let x = data_to_screen(*value, x_range, plot.left(), plot.right());
        painter.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            stroke,
        );
    }
    for value in &y_ticks.values {
        let y = data_to_screen(*value, y_range, plot.bottom(), plot.top());
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            stroke,
        );
    }
}

/// Return the marker of the violation of performance quantity `quantity`.
/// Each requirement has its own shape as well as its own color, so the plots stay readable without color.
fn violation_marker(quantity: usize) -> Marker {
    [
        Marker::Cross,
        Marker::Plus,
        Marker::Triangle,
        Marker::Square,
        Marker::Diamond,
    ][quantity % 5]
}

/// Draw a two-column grid of settings with aligned labels and controls.
fn settings_grid(ui: &mut egui::Ui, id: &str, contents: impl FnOnce(&mut egui::Ui)) {
    egui::Grid::new(id)
        .num_columns(2)
        .spacing([16.0, 8.0])
        .min_col_width(170.0)
        .show(ui, contents);
}

/// Draw one read-only exact number in the monospace font, right-aligned in a cell of fixed `width`,
/// and return whether a click copied it to the clipboard.
///
/// Trailing spaces in `text` are alignment padding from `aligned_numbers`. Text layout drops
/// trailing spaces, so the cell paints the number itself and leaves the padding as empty space.
/// The decimal points of one column therefore line up. A click copies the number without padding.
/// The fixed width means that the cell never widens its grid beyond the panel.
fn number_cell(ui: &mut egui::Ui, text: &str, width: f32) -> bool {
    let number = text.trim_end();
    let padding = text.chars().count() - number.chars().count();
    let font = FontId::monospace(FIELD_FONT_SIZE);
    let advance = ui
        .painter()
        .layout_no_wrap("0".to_owned(), font.clone(), TEXT_COLOR)
        .size()
        .x;
    let galley = ui
        .painter()
        .layout_no_wrap(number.to_owned(), font, TEXT_COLOR);
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, galley.size().y.max(18.0)), Sense::click());
    let left = rect.right() - padding as f32 * advance - galley.size().x;
    if response.hovered() {
        ui.painter().rect_filled(
            Rect::from_min_max(Pos2::new(left - 3.0, rect.top()), rect.max),
            3.0,
            BOX_TINT,
        );
    }
    ui.painter().galley(
        Pos2::new(left, rect.center().y - galley.size().y / 2.0),
        galley,
        TEXT_COLOR,
    );
    let response = response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Click to copy the exact value.");
    if response.clicked() {
        ui.ctx().copy_text(number.to_owned());
    }
    copied_feedback(ui, &response, response.clicked());
    response.clicked()
}

/// Draw a small copy symbol, two overlapping sheets, centered at `center`.
fn copy_icon(painter: &egui::Painter, center: Pos2) {
    let stroke = Stroke::new(1.2_f32, Color32::from_gray(110));
    let back = Rect::from_center_size(center + Vec2::new(-1.5, -1.5), Vec2::new(7.0, 8.0));
    let front = Rect::from_center_size(center + Vec2::new(1.5, 1.5), Vec2::new(7.0, 8.0));
    painter.rect_stroke(back, 1.0, stroke, egui::StrokeKind::Inside);
    painter.rect_filled(front, 1.0, Color32::WHITE);
    painter.rect_stroke(front, 1.0, stroke, egui::StrokeKind::Inside);
}

/// Show "Copied" beside a copy control for 1.5 seconds after a click copied its text.
/// The note sits beside the control, so a copy never replaces the outcome of the last operation.
fn copied_feedback(ui: &egui::Ui, response: &egui::Response, clicked: bool) {
    let id = response.id.with("xray-copied");
    let now = ui.input(|i| i.time);
    if clicked {
        ui.ctx().data_mut(|data| data.insert_temp(id, now));
    }
    let Some(time) = ui.ctx().data(|data| data.get_temp::<f64>(id)) else {
        return;
    };
    if now - time > 1.5 {
        ui.ctx().data_mut(|data| data.remove::<f64>(id));
        return;
    }
    ui.ctx().request_repaint_after(Duration::from_millis(100));
    let painter = ui
        .ctx()
        .layer_painter(egui::LayerId::new(egui::Order::Tooltip, id));
    let galley = painter.layout_no_wrap(
        "✔ Copied".to_owned(),
        FontId::proportional(12.5),
        Color32::WHITE,
    );
    let rect = Rect::from_min_size(
        Pos2::new(response.rect.right() + 6.0, response.rect.center().y - 10.0),
        galley.size() + Vec2::new(12.0, 6.0),
    );
    painter.rect_filled(rect, 4.0, SUCCESS_COLOR);
    painter.galley(rect.min + Vec2::new(6.0, 3.0), galley, Color32::WHITE);
}

/// Return the width of a column of monospace numbers that holds the longest of `texts`.
fn number_column_width<'a>(texts: impl IntoIterator<Item = &'a str>) -> f32 {
    let characters = texts
        .into_iter()
        .map(|text| text.chars().count())
        .max()
        .unwrap_or(1);
    characters as f32 * FIELD_FONT_SIZE * MONOSPACE_ADVANCE + 6.0
}

/// Return the last dotted part of a model identity, such as `constant_force_crash` for
/// `examples.constant_force_crash`, for a compact summary. The hover text shows the full identity.
fn short_model_name(id: &str) -> &str {
    id.rsplit('.').next().unwrap_or(id)
}

/// Return the text with its first letter in upper case.
fn capitalized(text: &str) -> String {
    let mut characters = text.chars();
    characters.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(characters).collect()
    })
}

/// Return a duration with a readable unit: milliseconds below one second, otherwise seconds.
/// Values keep about three significant digits, which suffices for a time.
fn duration_text(seconds: f64) -> String {
    let milliseconds = seconds * 1e3;
    if milliseconds < 10.0 {
        format!("{milliseconds:.1} ms")
    } else if seconds < 1.0 {
        format!("{milliseconds:.0} ms")
    } else if seconds < 100.0 {
        format!("{seconds:.2} s")
    } else {
        format!("{seconds:.0} s")
    }
}

/// Return the age of a status message, such as `12 s ago`.
fn age_text(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    if seconds < 60.0 {
        format!("{seconds:.0} s ago")
    } else {
        format!("{:.0} min ago", seconds / 60.0)
    }
}

/// Return `lower` or `upper` for one side of an interval.
fn side(upper: bool) -> &'static str {
    if upper { "upper" } else { "lower" }
}

/// Describe the configured limits of a quantity, such as `≤ 320` or `0 … 5`.
fn limits_text(lower: f64, upper: f64) -> String {
    match (lower.is_finite(), upper.is_finite()) {
        (true, true) => format!("{} … {}", exact_text(lower), exact_text(upper)),
        (false, true) => format!("≤ {}", exact_text(upper)),
        (true, false) => format!("≥ {}", exact_text(lower)),
        (false, false) => "no limit".to_owned(),
    }
}

/// Describe why an optimization stopped, in plain words. No reason certifies a continuous box.
fn termination_text(reason: SsoTerminationReason) -> &'static str {
    match reason {
        SsoTerminationReason::NotRun => "not run: no complete evaluation batch",
        SsoTerminationReason::NoValidSample => {
            "no valid sample remains, or the last consolidation was invalid"
        }
        SsoTerminationReason::ConsolidationComplete => "consolidation complete: purity target met",
        SsoTerminationReason::ExplorationConverged => "exploration converged",
        SsoTerminationReason::WorkLimit => "work limit reached",
        SsoTerminationReason::GeometryUnavailable => "a geometry calculation was unavailable",
        SsoTerminationReason::GeometryIncomplete => "the convergence comparison was unavailable",
        SsoTerminationReason::EvaluationLimit => "evaluation limit reached",
        SsoTerminationReason::ConsolidationEvaluationLimit => {
            "consolidation evaluation limit reached"
        }
        SsoTerminationReason::ExplorationEvaluationLimit => "exploration evaluation limit reached",
        SsoTerminationReason::IterationLimit => "iteration limit reached",
        SsoTerminationReason::Stopped => "stopped by request",
    }
}

/// Return the message of an error without the generic input prefix, which the status field states once.
fn error_message(error: &XRayError) -> String {
    match error {
        XRayError::InvalidInput(message) => message.clone(),
        other => other.to_string(),
    }
}

/// Return the design-space and box bounds of every variable.
fn bounds_of(config: &XRayConfig) -> Bounds {
    config
        .variables
        .iter()
        .map(|v| [v.lower, v.box_lower, v.box_upper, v.upper])
        .collect()
}

/// Draw a small circled `i` that marks a hover text with more information.
fn info_mark(painter: &egui::Painter, center: Pos2, color: Color32) {
    painter.circle_stroke(center, 6.5, Stroke::new(1.2_f32, color));
    painter.text(
        center + Vec2::new(0.0, 0.5),
        egui::Align2::CENTER_CENTER,
        "i",
        FontId::proportional(11.0),
        color,
    );
}

/// Draw a gray dashed line below a toolbar button that the notice line names.
/// Solid blue frames mark the keyboard focus and a selection, so a suggestion never looks like
/// either, and a line below one button does not mark the other buttons of its control.
fn hint_outline(ui: &egui::Ui, rect: Rect) {
    let y = rect.bottom() + 3.0;
    let stroke = Stroke::new(1.5_f32, Color32::from_gray(115));
    ui.painter().extend(Shape::dashed_line(
        &[
            Pos2::new(rect.left() + 3.0, y),
            Pos2::new(rect.right() - 3.0, y),
        ],
        stroke,
        4.0,
        3.0,
    ));
}

/// Draw the class button of a projection tile: three short bars of different heights, the sign
/// of a count table. The bars turn blue while the pointer or the focus is on the button, or while
/// its table is open.
fn classes_icon_mark(painter: &egui::Painter, rect: Rect, active: bool) {
    let color = if active {
        BOX_COLOR
    } else {
        Color32::from_gray(105)
    };
    if active {
        painter.rect_filled(rect.expand(2.0), 3.0, BOX_TINT);
    }
    painter.rect_stroke(
        rect.expand(1.0),
        3.0,
        Stroke::new(1.0_f32, Color32::from_gray(if active { 120 } else { 205 })),
        egui::StrokeKind::Inside,
    );
    let base = rect.bottom() - 4.0;
    for (k, height) in [5.0, 10.0, 7.0].into_iter().enumerate() {
        let x = rect.left() + 5.0 + k as f32 * 4.5;
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(x, base - height), Pos2::new(x + 3.0, base)),
            0.5,
            color,
        );
    }
}

/// Return whether the widget with the keyboard focus is a text field. `Context::wants_keyboard_input`
/// is true for any focused widget, so a focused button would also block letter keys.
fn text_field_focused(ctx: &egui::Context) -> bool {
    ctx.memory(|memory| memory.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some())
}

/// Draw a small closed padlock, which marks controls that a running job locks.
fn lock_icon(painter: &egui::Painter, center: Pos2, color: Color32) {
    let body = Rect::from_center_size(center + Vec2::new(0.0, 2.5), Vec2::new(11.0, 8.0));
    painter.rect_filled(body, 1.5, color);
    // The shackle is a half circle of line segments above the body.
    let shackle: Vec<Pos2> = (0..=8)
        .map(|k| {
            let angle = std::f32::consts::PI * k as f32 / 8.0;
            Pos2::new(
                center.x - 3.5 * angle.cos(),
                body.top() - 0.5 - 4.0 * angle.sin(),
            )
        })
        .collect();
    painter.add(Shape::line(shackle, Stroke::new(1.6_f32, color)));
}

/// Draw three dots at the right edge of the side panel, which mark the edge that resizes the panel.
fn resize_grip(ui: &mut egui::Ui) {
    let rect = ui.clip_rect();
    let x = rect.right() - 3.0;
    // The hover area senses no press, so the panel resize keeps its drag.
    ui.interact(
        Rect::from_center_size(Pos2::new(x, rect.center().y), Vec2::new(8.0, 28.0)),
        ui.id().with("xray-resize-grip"),
        Sense::hover(),
    )
    .on_hover_text("Drag to resize the inputs. All tabs share this width.");
    for dy in [-8.0, 0.0, 8.0] {
        ui.painter().circle_filled(
            Pos2::new(x, rect.center().y + dy),
            1.6,
            Color32::from_gray(150),
        );
    }
}

/// Draw the enlarge or reduce icon of a projection tile: two corner brackets.
/// The icon darkens while the pointer is over the tile and turns blue under the pointer.
fn enlarge_icon(
    painter: &egui::Painter,
    rect: Rect,
    reduce: bool,
    hovered: bool,
    tile_hovered: bool,
) {
    let color = if hovered {
        BOX_COLOR
    } else if tile_hovered {
        Color32::from_gray(50)
    } else {
        Color32::from_gray(105)
    };
    if hovered {
        painter.rect_filled(rect.expand(2.0), 3.0, BOX_TINT);
    }
    painter.rect_stroke(
        rect.expand(1.0),
        3.0,
        Stroke::new(1.0_f32, Color32::from_gray(if hovered { 120 } else { 205 })),
        egui::StrokeKind::Inside,
    );
    let stroke = Stroke::new(1.8_f32, color);
    let r = rect.shrink(2.5);
    let arm = 5.0;
    let corners = [
        (r.left_top(), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)),
        (r.right_bottom(), Vec2::new(-1.0, 0.0), Vec2::new(0.0, -1.0)),
    ];
    for (corner, along_x, along_y) in corners {
        let tip = if reduce {
            corner + (along_x + along_y) * 5.0
        } else {
            corner
        };
        let sign = if reduce { -1.0 } else { 1.0 };
        painter.line_segment([tip, tip + along_x * arm * sign], stroke);
        painter.line_segment([tip, tip + along_y * arm * sign], stroke);
    }
}

/// Draw a small rotating arc at a center point that shows work in progress.
/// It moves with the repaints that a running job already requests, so it adds no frames.
fn activity_indicator_at(painter: &egui::Painter, center: Pos2, radius: f32, time: f64) {
    let start = (time * 4.0) as f32;
    let points: Vec<Pos2> = (0..=16)
        .map(|k| {
            let angle = start + k as f32 / 16.0 * 4.4;
            center + radius * Vec2::new(angle.cos(), angle.sin())
        })
        .collect();
    painter.add(Shape::line(points, Stroke::new(2.0_f32, BOX_COLOR)));
}

/// Return one record of a group, or an error for an index outside the group.
fn record_at<'a, T>(records: &'a mut [T], index: usize, name: &str) -> Result<&'a mut T> {
    records
        .get_mut(index)
        .ok_or_else(|| XRayError::InvalidInput(format!("{name} index {index} does not exist")))
}

/// Parse a finite number from a text field. NaN and infinity are rejected.
/// The message names the field and the earlier value, which stays.
fn parse_finite(text: &str, field: &str, old: f64) -> Result<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            XRayError::InvalidInput(format!(
                "{field}: \"{}\" is not a finite number. The value {} stays.",
                text.trim(),
                exact_text(old)
            ))
        })
}

/// Identify one retained projection result of one domain.
/// A domain identity is unique in a process, and a new result has another revision, seed, or run time.
/// Two results with an equal identity come from the same inputs and seed, so they hold the same samples.
fn evidence_identity(session: &XRaySession, result: &ProjectionResult) -> EvidenceKey {
    (
        session.domain.identity(),
        result.producing_configuration.domain_revision,
        result.seed,
        result.elapsed_seconds.to_bits(),
    )
}

/// Draw one group of controls in a white rounded frame.
fn group(ui: &mut egui::Ui, contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .fill(Color32::WHITE)
        .corner_radius(6.0)
        .inner_margin(f32::from(GROUP_MARGIN))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            contents(ui);
        });
    ui.add_space(6.0);
}

/// Return the largest monospace font size, up to `FIELD_FONT_SIZE`, at which `text` fits a field of `width`.
/// The size never falls below `FIELD_MINIMUM_FONT_SIZE`; a longer text then scrolls inside the field.
fn fit_font_size(width: f32, text: &str) -> f32 {
    let room = width - 2.0 * f32::from(FIELD_MARGIN) - 4.0;
    let characters = text.chars().count().max(1) as f32;
    (room / (characters * MONOSPACE_ADVANCE)).clamp(FIELD_MINIMUM_FONT_SIZE, FIELD_FONT_SIZE)
}

/// Draw one numeric field that becomes `target` with its text when the user finishes it.
///
/// Only the focused field holds unfinished text, so every other field always shows the accepted value.
/// A field that takes the focus from another field finishes that field, because the other field can
/// draw earlier in the same frame. `XRayApp::finish_field_edit` handles every other loss of focus.
/// Values are right-aligned in the monospace font of `font_size`, so the digits of a column line up.
/// A longer unfinished text uses a smaller font, so the field always shows every digit.
/// A rejected field keeps a red frame until it takes the focus or accepts a value.
#[allow(clippy::too_many_arguments)]
fn number_field(
    ui: &mut egui::Ui,
    fields: &mut FieldEdits,
    target: Edit,
    shown: &str,
    width: f32,
    font_size: f32,
    role: FieldRole,
    tooltip: &str,
) -> egui::Response {
    let id = field_id(&target);
    let mut text = match &fields.pending {
        Some(pending) if pending.id == id => pending.text.clone(),
        _ => shown.to_owned(),
    };
    let size = font_size.min(fit_font_size(width, &text));
    let mut field = egui::TextEdit::singleline(&mut text)
        .id(id)
        .font(FontId::monospace(size))
        .margin(FIELD_MARGIN)
        .desired_width((width - 2.0 * f32::from(FIELD_MARGIN)).max(1.0))
        .horizontal_align(Align::RIGHT)
        .vertical_align(Align::Center)
        .min_size(Vec2::new(width, FIELD_HEIGHT));
    if let FieldRole::Box(color) = role {
        field = field.text_color(color);
    }
    let rejected = fields.rejected.as_ref().filter(|r| r.id == id);
    // Only a running job disables a field, so the disabled hover text names that reason.
    // A long exact value also states its four-digit form, as the box table does.
    let rounded = shown
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && shown.trim().len() > 10)
        .map(|value| format!("{tooltip}\nAbout {}.", compact_number(value)));
    let mut response = ui
        .add(field)
        .on_hover_text(rounded.as_deref().unwrap_or(tooltip))
        .on_disabled_hover_text("Locked while a job runs. Press Escape or Cancel to stop the job.");
    if let Some(rejected) = rejected {
        ui.painter().rect_stroke(
            response.rect,
            4.0,
            Stroke::new(2.0_f32, ERROR_COLOR),
            egui::StrokeKind::Outside,
        );
        response = response.on_hover_text(format!("Not applied: {}", rejected.note));
    }
    match &mut fields.pending {
        // Typed text and Enter can arrive in one frame, so the text is kept also without the focus.
        Some(pending) if pending.id == id => pending.text.clone_from(&text),
        _ => {}
    }
    if response.has_focus() {
        if fields.rejected.as_ref().is_some_and(|r| r.id == id) {
            fields.rejected = None;
        }
        if let Some(previous) = fields.pending.take_if(|pending| pending.id != id)
            && !ui.input(|i| i.key_pressed(Key::Escape))
        {
            fields
                .finished
                .push(previous.target.with_text(previous.text));
        }
        fields.pending = Some(PendingField { id, text, target });
    }
    response
}

/// Convert a value on the track of a slider to a screen position.
fn track_position(value: f64, limits: [f64; 2], left: f32, right: f32) -> f32 {
    let span = limits[1] - limits[0];
    let fraction = if span > 0.0 {
        ((value - limits[0]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    left + fraction as f32 * (right - left)
}

/// Draw one range slider and return its area, its handle positions, and any interval that the pointer selected.
/// The track spans the fixed `limits`. A press selects the nearer handle. Two handles at one position
/// select by the pointer side, because only the handle on that side can move toward the pointer.
/// The box range and the handles have `box_color`, the color of the current box. The ticks are those of the plot
/// axes, with one shared power of ten at the right end.
fn range_slider(
    ui: &mut egui::Ui,
    variable: usize,
    limits: [f64; 2],
    values: [f64; 2],
    edited: [bool; 2],
    active: &mut Option<(usize, bool)>,
    box_color: Color32,
) -> (Rect, [f32; 2], Option<[f64; 2]>) {
    let width = ui.available_width();
    let maximum_ticks = (((width - 2.0 * SLIDER_MARGIN) / 62.0) as usize).max(1);
    let ticks = axis_ticks(limits[0], limits[1], maximum_ticks);
    let height = if ticks.exponent == 0 { 40.0 } else { 50.0 };
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    let response = response
        .on_disabled_hover_text("Locked while a job runs. Press Escape or Cancel to stop the job.");
    let left = rect.left() + SLIDER_MARGIN;
    let right = (rect.right() - SLIDER_MARGIN).max(left + 1.0);
    let positions = [
        track_position(values[0], limits, left, right),
        track_position(values[1], limits, left, right),
    ];
    let mut moved = None;
    // egui starts the drag of an area that also senses clicks only after the pointer moves
    // 6 points. The press selects and moves the handle instead, so the handle follows the pointer
    // from the press. A click whose press and release arrive in one frame still moves the handle.
    let held = response.is_pointer_button_down_on();
    let pressed = held && ui.input(|i| i.pointer.primary_pressed());
    if pressed || response.clicked() {
        let origin = ui.input(|i| i.pointer.press_origin());
        if let Some(origin) = origin {
            let lower_distance = (origin.x - positions[0]).abs();
            let upper_distance = (origin.x - positions[1]).abs();
            let upper = if lower_distance == upper_distance {
                origin.x > positions[1]
            } else {
                upper_distance < lower_distance
            };
            *active = Some((variable, upper));
        }
    }
    if (held || response.clicked())
        && let Some((_, upper)) = active.filter(|(owner, _)| *owner == variable)
        && let Some(position) = response.interact_pointer_pos()
    {
        let fraction = f64::from((position.x - left) / (right - left)).clamp(0.0, 1.0);
        let value = limits[0] + fraction * (limits[1] - limits[0]);
        let proposed = move_range_handle(limits, values, upper, value);
        if proposed != values {
            moved = Some(proposed);
        }
    }
    if response.drag_stopped() || response.clicked() {
        *active = None;
    }
    let shown = moved.unwrap_or(values);
    let positions = [
        track_position(shown[0], limits, left, right),
        track_position(shown[1], limits, left, right),
    ];
    let enabled = ui.is_enabled();
    let painter = ui.painter_at(rect);
    let track_top = rect.top() + 8.0;
    let track = Rect::from_min_max(
        Pos2::new(left, track_top),
        Pos2::new(right, track_top + 5.0),
    );
    painter.rect_filled(track, 2.0, Color32::from_gray(232));
    painter.rect_stroke(
        track,
        2.0,
        Stroke::new(1.0_f32, Color32::from_gray(165)),
        egui::StrokeKind::Middle,
    );
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(positions[0], track.top()),
            Pos2::new(positions[1], track.bottom()),
        ),
        0.0,
        if enabled {
            box_color
        } else {
            Color32::from_gray(190)
        },
    );
    let text_color = if enabled {
        Color32::from_gray(45)
    } else {
        Color32::from_gray(95)
    };
    for (tick, label) in ticks.values.iter().zip(&ticks.labels) {
        let x = track_position(*tick, limits, left, right);
        painter.line_segment(
            [
                Pos2::new(x, track.bottom() + 1.0),
                Pos2::new(x, track.bottom() + 6.0),
            ],
            Stroke::new(1.0_f32, text_color),
        );
        painter.text(
            Pos2::new(x, track.bottom() + 7.0),
            egui::Align2::CENTER_TOP,
            label,
            FontId::proportional(12.0),
            text_color,
        );
    }
    if ticks.exponent != 0 {
        let galley = painter.layout_job(exponent_layout(ticks.exponent, 12.0, text_color));
        painter.galley(
            Pos2::new(rect.right() - galley.size().x - 2.0, track.bottom() + 22.0),
            galley,
            text_color,
        );
    }
    let handle_color = if enabled {
        box_color
    } else {
        Color32::from_gray(150)
    };
    for (x, edited) in positions.into_iter().zip(edited) {
        let handle = Rect::from_center_size(Pos2::new(x, track.center().y), Vec2::new(11.0, 17.0));
        // An edited bound has an orange handle, as its field has an orange mark.
        let (fill, stroke) = if edited {
            (WARNING_FILL, WARNING_COLOR)
        } else {
            (Color32::WHITE, handle_color)
        };
        painter.rect_filled(handle, 3.0, fill);
        painter.rect_stroke(
            handle,
            3.0,
            Stroke::new(1.5_f32, stroke),
            egui::StrokeKind::Middle,
        );
    }
    (rect, positions, moved)
}

/// Return the screen area of one tile of the grid.
fn tile_rect(area: Rect, index: usize, columns: usize, tile: f32) -> Rect {
    let (row, column) = (index / columns, index % columns);
    Rect::from_min_size(
        area.min + Vec2::new(column as f32 * tile, row as f32 * tile),
        Vec2::splat(tile),
    )
}

/// Return the square plot area inside one tile. The margins keep a fixed size, so labels are never cropped.
/// `text` scales the margins with the plot text, so larger labels never collide.
fn plot_rect(tile: Rect, text: f32) -> Rect {
    let [left, right, bottom, top] =
        [MARGIN_LEFT, MARGIN_RIGHT, MARGIN_BOTTOM, MARGIN_TOP].map(|m| m * text);
    let horizontal = tile.width() - left - right;
    let vertical = tile.height() - bottom - top;
    let side = horizontal.min(vertical).max(10.0);
    Rect::from_min_size(
        tile.min
            + Vec2::new(
                left + (horizontal - side) / 2.0,
                top + (vertical - side) / 2.0,
            ),
        Vec2::splat(side),
    )
}

/// Map a value of a variable to a screen coordinate between two ends.
fn data_to_screen(value: f64, variable: &crate::DesignVariable, low: f32, high: f32) -> f32 {
    let span = variable.upper - variable.lower;
    let fraction = ((value - variable.lower) / span).clamp(0.0, 1.0);
    low + fraction as f32 * (high - low)
}

/// Map a screen coordinate between two ends to a value of a variable, inside its interval.
fn screen_to_data(screen: f32, variable: &crate::DesignVariable, low: f32, high: f32) -> f64 {
    let fraction = f64::from((screen - low) / (high - low)).clamp(0.0, 1.0);
    variable.lower * (1.0 - fraction) + variable.upper * fraction
}

/// Draw the current box of one projection over its samples.
///
/// `lines` holds the screen positions of the lower and upper x line, then the lower and upper y line.
/// Each line extends across the plot as a thin dashed line, and the box edges between the lines are
/// solid. The black casing of the box of the shown samples, which the cached mesh holds, stays
/// visible on both sides of a coinciding blue edge. While dragging is possible, a hollow handle marks
/// the middle of each box edge. A handle covers at most 30 % of its edge, so a small box keeps its
/// samples visible, and a very short edge has no handle. The line under the pointer or in a drag
/// (`highlighted`, an index into `lines`) is thicker.
///
/// `display` sets the color (`draggable_line_options.color`, else `draggable_lines_color`), the opacity, the base
/// width of the lines and edges (`draggable_line_options.linewidth` points times 4/3; the emphasis keeps its native
/// extra width), and the dash pattern of the extensions (`draggable_line_options.linestyle`).
fn draw_box_lines(
    painter: &egui::Painter,
    plot: Rect,
    lines: [f32; 4],
    highlighted: Option<usize>,
    draggable: bool,
    display: &crate::XRayDisplayOptions,
) {
    let color = plot_box_color(display);
    let style = &display.draggable_line_options;
    let base = |native: f32| {
        style
            .linewidth
            .map_or(native, |width| width as f32 * 4.0 / 3.0)
    };
    for (index, position) in lines.into_iter().enumerate() {
        let points = if index < 2 {
            [
                Pos2::new(position, plot.top()),
                Pos2::new(position, plot.bottom()),
            ]
        } else {
            [
                Pos2::new(plot.left(), position),
                Pos2::new(plot.right(), position),
            ]
        };
        let width: f32 = base(1.0) + if highlighted == Some(index) { 1.0 } else { 0.0 };
        painter.extend(styled_line(
            &points,
            Stroke::new(width, color),
            style.linestyle,
            Some((6.0, 5.0)),
        ));
    }
    let edges = [
        [Pos2::new(lines[0], lines[2]), Pos2::new(lines[0], lines[3])],
        [Pos2::new(lines[1], lines[2]), Pos2::new(lines[1], lines[3])],
        [Pos2::new(lines[0], lines[2]), Pos2::new(lines[1], lines[2])],
        [Pos2::new(lines[0], lines[3]), Pos2::new(lines[1], lines[3])],
    ];
    for (index, edge) in edges.into_iter().enumerate() {
        let width: f32 = base(2.0) + if highlighted == Some(index) { 1.0 } else { 0.0 };
        painter.line_segment(edge, Stroke::new(width, color));
    }
    if !draggable {
        return;
    }
    for (index, edge) in edges.into_iter().enumerate() {
        let length = (edge[1] - edge[0]).length();
        let long = (0.3 * length).min(20.0);
        if long < 8.0 {
            continue;
        }
        let middle = edge[0] + (edge[1] - edge[0]) / 2.0;
        let size = if index < 2 {
            Vec2::new(7.0, long)
        } else {
            Vec2::new(long, 7.0)
        };
        let handle = Rect::from_center_size(middle, size);
        let fill = if highlighted == Some(index) {
            color
        } else {
            Color32::WHITE
        };
        painter.rect_filled(handle, 2.5, fill);
        painter.rect_stroke(
            handle,
            2.5,
            Stroke::new(1.5_f32, color),
            egui::StrokeKind::Inside,
        );
    }
}

/// Return the grab tolerances of the vertical and the horizontal bound lines of one plot, in GUI points.
///
/// Without `patch_relative_width`, both are the native `GRAB_DISTANCE` of 6 GUI points. With a width `w`, each is
/// `w` times the design-space length of the line's variable, converted to GUI points with the axis scale of the
/// plot, but at least `GRAB_DISTANCE`. The axes span the design space, so the length is `w` times the plot width
/// for a vertical line and `w` times the plot height for a horizontal line.
fn grab_tolerances(display: &crate::XRayDisplayOptions, plot: Rect) -> [f32; 2] {
    let tolerance = |extent: f32| {
        display.patch_relative_width.map_or(GRAB_DISTANCE, |width| {
            (width as f32 * extent).max(GRAB_DISTANCE)
        })
    };
    [tolerance(plot.width()), tolerance(plot.height())]
}

/// Draw the selection patches: a band around each bound line, when `patch_alpha` or `patch_options` is set.
///
/// The half-width of a band is `patch_relative_width` times the design-space length of its variable, without the
/// minimum of the grab tolerance; without `patch_relative_width` it is the native
/// grab tolerance of 6 GUI points, so the band shows the grab area. The fill is `patch_options.facecolor`, else the
/// color of the current box lines, at opacity `patch_alpha` (default 0.01). The edge is
/// `patch_options.edgecolor` with `patch_options.linewidth` points times 4/3 (default 1 point), and no edge without
/// an edge color. Without either option, no band is drawn: the native look.
fn draw_patches(
    painter: &egui::Painter,
    plot: Rect,
    lines: [f32; 4],
    display: &crate::XRayDisplayOptions,
) {
    let patch = &display.patch_options;
    if display.patch_alpha.is_none() && *patch == crate::PatchStyleOptions::default() {
        return;
    }
    let rgb = |[r, g, b]: [u8; 3]| Color32::from_rgb(r, g, b);
    let line_color = display
        .draggable_line_options
        .color
        .or(display.draggable_lines_color)
        .map_or(BOX_COLOR, rgb);
    let fill = match patch.facecolor {
        None => Some(line_color),
        Some(crate::PaintColor::None) => None,
        Some(crate::PaintColor::Rgb(color)) => Some(rgb(color)),
    }
    .map(|color| color.gamma_multiply(display.patch_alpha.unwrap_or(0.01) as f32));
    let stroke = match patch.edgecolor {
        Some(crate::PaintColor::Rgb(color)) => Stroke::new(
            patch.linewidth.map_or(1.0, |width| width as f32) * 4.0 / 3.0,
            rgb(color),
        ),
        _ => Stroke::NONE,
    };
    let half = |extent: f32| {
        display
            .patch_relative_width
            .map_or(GRAB_DISTANCE, |width| width as f32 * extent)
    };
    let (half_x, half_y) = (half(plot.width()), half(plot.height()));
    let bands = [lines[0], lines[1]]
        .map(|x| Rect::from_x_y_ranges((x - half_x)..=(x + half_x), plot.y_range()))
        .into_iter()
        .chain(
            [lines[2], lines[3]]
                .map(|y| Rect::from_x_y_ranges(plot.x_range(), (y - half_y)..=(y + half_y))),
        );
    for band in bands {
        if let Some(color) = fill {
            painter.rect_filled(band, 0.0, color);
        }
        painter.rect_stroke(band, 0.0, stroke, egui::StrokeKind::Middle);
    }
}

/// Mark the selected sample in its projection: a black ring on a white halo, and ticks on both axes.
fn selected_sample_marker(painter: &egui::Painter, plot: Rect, center: Pos2) {
    painter.circle_stroke(center, 7.5, Stroke::new(5.0_f32, Color32::WHITE));
    painter.circle_stroke(center, 7.5, Stroke::new(2.5_f32, Color32::BLACK));
    let tick = Stroke::new(2.5_f32, Color32::BLACK);
    painter.line_segment(
        [
            Pos2::new(center.x, plot.bottom()),
            Pos2::new(center.x, plot.bottom() - 9.0),
        ],
        tick,
    );
    painter.line_segment(
        [
            Pos2::new(plot.left(), center.y),
            Pos2::new(plot.left() + 9.0, center.y),
        ],
        tick,
    );
}

/// Mark the position of the selected design in another projection with a hollow diamond.
/// That projection did not evaluate this design, so the mark shows a position, not a sample.
fn selected_design_marker(painter: &egui::Painter, center: Pos2) {
    let points = |r: f32| {
        vec![
            center + Vec2::new(0.0, -r),
            center + Vec2::new(r, 0.0),
            center + Vec2::new(0.0, r),
            center + Vec2::new(-r, 0.0),
        ]
    };
    painter.add(Shape::closed_line(
        points(6.5),
        Stroke::new(4.0_f32, Color32::WHITE),
    ));
    painter.add(Shape::closed_line(
        points(6.5),
        Stroke::new(1.8_f32, Color32::BLACK),
    ));
}

/// Return the cache key of the sample mesh of one plot.
///
/// Inputs: the evidence identity, the plot rectangle of this frame, the point scale, the
/// violation colors and the display options, the classes that the mesh does not draw, the marker style, and the
/// disc quads of that style. The key holds the plot size but not its position, so a scrolled plot keeps its
/// mesh.
fn panel_key(
    evidence: EvidenceKey,
    plot: Rect,
    pixels_per_point: f32,
    appearance: &Appearance,
    hidden: &[SampleClass],
    style: MarkerStyle,
    discs: DotDiscs,
) -> PanelKey {
    PanelKey {
        evidence,
        size: [plot.width().to_bits(), plot.height().to_bits()],
        pixels_per_point: pixels_per_point.to_bits(),
        appearance: appearance.clone(),
        hidden: hidden.to_vec(),
        marker: [
            style.scale.to_bits(),
            style.opacity.to_bits(),
            u32::from(style.outline),
            u32::from(style.halo),
        ],
        discs,
    }
}

/// One sample mesh that the prepare pass of the plot tiles builds: the normal mesh of a projection,
/// or with `emphasis`, the mesh of its emphasized class.
struct MeshBuild<'a> {
    index: usize,
    plot: Rect,
    key: PanelKey,
    hidden: &'a [SampleClass],
    style: MarkerStyle,
    discs: DotDiscs,
    emphasis: bool,
}

/// Return the triangles of `cache`, built again by `build` only when `key` changed.
/// A scrolled view moves the kept triangles to the new `plot` position, so a scroll builds nothing.
fn cached_mesh(
    cache: &mut Option<PanelCache>,
    key: PanelKey,
    plot: Rect,
    build: impl FnOnce() -> Mesh,
) -> Arc<Mesh> {
    if cache.as_ref().is_none_or(|c| c.key != key) {
        *cache = Some(PanelCache {
            key,
            origin: plot.min,
            mesh: Arc::new(build()),
        });
    }
    let cached = cache.as_mut().expect("cache was just filled");
    if cached.origin != plot.min {
        Arc::make_mut(&mut cached.mesh).translate(plot.min - cached.origin);
        cached.origin = plot.min;
    }
    cached.mesh.clone()
}

/// Convert the samples and evidence lines of one projection to triangles once.
/// The black casing and its thin dashed extensions show the box of these samples. They stay when
/// the user moves a blue line, so a difference between them shows that the samples no longer describe
/// the current box. Samples of a class in `hidden` are not drawn. `style` sets the display size and
/// opacity of the markers; it changes no sample and no count.
/// Each shape goes to the tessellator as soon as it is made, in drawing order, so no list of
/// shapes with one entry per marker is kept. The triangles equal those of the whole list.
///
/// A filled circle with a quad in `discs` (a dot, the white disk of an outlined dot, or a halo) is
/// that quad of a prerasterized disc of the font atlas: 4 vertices and 6 indices instead of a
/// feathered polygon of 16 or 32 vertices and 66 or 138 indices. An opaque outlined dot is a white disk 0.7
/// points larger below the colored dot, instead of a dot with a white stroke. Egui draws each
/// frame by copying every cached vertex, so the smaller quads shorten every frame. Only the edge
/// pixels change, because the atlas disc has its own anti-aliasing. Rings, crosses, requirement
/// markers, translucent outlined dots, and circles larger than the atlas discs keep their polygons.
fn panel_mesh(
    p: &Projection,
    config: &XRayConfig,
    plot: Rect,
    pixels_per_point: f32,
    hidden: &[SampleClass],
    style: MarkerStyle,
    discs: DotDiscs,
) -> Mesh {
    let [a, b] = p.pair;
    let (x_variable, y_variable) = (&config.variables[a], &config.variables[b]);
    let options = TessellationOptions {
        prerasterized_discs: false,
        ..Default::default()
    };
    let mut tessellator = Tessellator::new(pixels_per_point, options, [1, 1], Vec::new());
    tessellator.set_clip_rect(Rect::EVERYTHING);
    let mut mesh = Mesh::default();
    // The plot style options replace the native markers; without them every class keeps its native look.
    let looks = ClassLooks::new(config);
    for layer in SampleLayer::DRAWING_ORDER {
        let class = match layer {
            SampleLayer::Infeasible => Some(SampleClass::Infeasible),
            SampleLayer::Valid => Some(SampleClass::Valid),
            SampleLayer::Rejected => Some(SampleClass::Rejected),
            SampleLayer::Violated => None,
        };
        if class.is_some_and(|class| hidden.contains(&class)) {
            continue;
        }
        for r in 0..p.len() {
            if let Some(color) = layer.color(p, r, config) {
                let (marker, look) = match layer {
                    SampleLayer::Infeasible => (Marker::Ring, looks.infeasible),
                    SampleLayer::Valid => (Marker::Dot, looks.valid),
                    SampleLayer::Rejected => (Marker::Cross, looks.rejected),
                    SampleLayer::Violated => {
                        let Some(q) = p.row_labels(r).violated_requirement else {
                            continue;
                        };
                        let class = if looks.common_bad {
                            SampleClass::Bad
                        } else {
                            SampleClass::Violated(q)
                        };
                        if hidden.contains(&class) {
                            continue;
                        }
                        if looks.common_bad {
                            (Marker::Diamond, looks.bad)
                        } else {
                            (violation_marker(q), looks.violated[q])
                        }
                    }
                };
                let center = Pos2::new(
                    data_to_screen(p.coordinate(r, a), x_variable, plot.left(), plot.right()),
                    data_to_screen(p.coordinate(r, b), y_variable, plot.bottom(), plot.top()),
                );
                let color =
                    Color32::from_rgb(color[0], color[1], color[2]).gamma_multiply(style.opacity);
                if style.halo {
                    add_disc(
                        &mut tessellator,
                        &mut mesh,
                        discs.halo,
                        center,
                        5.0 * style.scale,
                        Color32::WHITE,
                    );
                }
                // Only native dots use the atlas discs and the white outline of the Display menu.
                let native_dot = marker == Marker::Dot && looks.native_valid;
                match (native_dot, style.outline, discs.outline) {
                    (true, true, Some(outline)) if discs.dot.is_some() => {
                        outline.add(&mut mesh, center, Color32::WHITE);
                        add_disc(
                            &mut tessellator,
                            &mut mesh,
                            discs.dot,
                            center,
                            2.8 * style.scale,
                            color,
                        );
                    }
                    (true, true, _) => tessellator.tessellate_shape(
                        Shape::Circle(egui::epaint::CircleShape {
                            center,
                            radius: 2.8 * style.scale,
                            fill: color,
                            stroke: Stroke::new(0.7_f32, Color32::WHITE),
                        }),
                        &mut mesh,
                    ),
                    (true, false, _) => add_disc(
                        &mut tessellator,
                        &mut mesh,
                        discs.dot,
                        center,
                        2.8 * style.scale,
                        color,
                    ),
                    (false, _, _) => push_marker(
                        &mut |shape| tessellator.tessellate_shape(shape, &mut mesh),
                        center,
                        look.faded(style.opacity),
                        style.scale,
                    ),
                }
            }
        }
    }
    let x = [
        data_to_screen(x_variable.box_lower, x_variable, plot.left(), plot.right()),
        data_to_screen(x_variable.box_upper, x_variable, plot.left(), plot.right()),
    ];
    let y = [
        data_to_screen(y_variable.box_lower, y_variable, plot.bottom(), plot.top()),
        data_to_screen(y_variable.box_upper, y_variable, plot.bottom(), plot.top()),
    ];
    // `plot_options_intervals` styles the thin extensions and `plot_options_box` the casing; a width in points
    // becomes 4/3 GUI points.
    let line_stroke = |line: &crate::LineStyleOptions, native_width: f32| {
        let color = line
            .color
            .map_or(Color32::BLACK, |[r, g, b]| Color32::from_rgb(r, g, b))
            .gamma_multiply(line.alpha.map_or(1.0, |alpha| alpha as f32));
        let width = line
            .linewidth
            .map_or(native_width, |width| width as f32 * 4.0 / 3.0);
        Stroke::new(width, color)
    };
    let intervals = &config.display.plot_options_intervals;
    let dashed = line_stroke(intervals, 1.0);
    let extensions = x
        .map(|value| {
            [
                Pos2::new(value, plot.top()),
                Pos2::new(value, plot.bottom()),
            ]
        })
        .into_iter()
        .chain(y.map(|value| {
            [
                Pos2::new(plot.left(), value),
                Pos2::new(plot.right(), value),
            ]
        }));
    for points in extensions {
        styled_line(&points, dashed, intervals.linestyle, Some((3.0, 4.0)))
            .into_iter()
            .for_each(|shape| tessellator.tessellate_shape(shape, &mut mesh));
    }
    let casing = &config.display.plot_options_box;
    let casing_stroke = line_stroke(casing, 4.0);
    let corners = Rect::from_two_pos(Pos2::new(x[0], y[0]), Pos2::new(x[1], y[1]));
    match casing.linestyle {
        None | Some(crate::LineStyleCode::Solid) => tessellator.tessellate_shape(
            Shape::rect_stroke(corners, 0.0, casing_stroke, egui::StrokeKind::Middle),
            &mut mesh,
        ),
        code => styled_line(
            &[
                corners.left_top(),
                corners.right_top(),
                corners.right_bottom(),
                corners.left_bottom(),
                corners.left_top(),
            ],
            casing_stroke,
            code,
            None,
        )
        .into_iter()
        .for_each(|shape| tessellator.tessellate_shape(shape, &mut mesh)),
    }
    mesh
}

/// Add a filled circle of `radius` points at `center` to `mesh`: the quad of `disc` when egui has
/// a prerasterized disc for this radius, otherwise the feathered polygon of `tessellator`.
fn add_disc(
    tessellator: &mut Tessellator,
    mesh: &mut Mesh,
    disc: Option<DiscQuad>,
    center: Pos2,
    radius: f32,
    color: Color32,
) {
    match disc {
        Some(disc) => disc.add(mesh, center, color),
        None => tessellator.tessellate_shape(Shape::circle_filled(center, radius, color), mesh),
    }
}

/// Add the shapes of one sample marker at the display `scale`, in drawing order, through `add`.
/// Good or valid dots are slightly larger than the other markers, so the region that meets every
/// requirement stands out. Violation shapes are open outlines, so a dot under one stays visible.
/// `look` gives the shape, its size factor, its fill, and its edge (see `MarkerLook`). A native look draws exactly
/// the native marker. The filled crosses `X` and `P` fill two bars and outline their union.
fn push_marker(add: &mut impl FnMut(Shape), center: Pos2, look: MarkerLook, scale: f32) {
    let scale = scale * look.size;
    let stroke = look.edge.map_or(Stroke::NONE, |color| {
        let width = look.edge_width.unwrap_or(look.marker.native_edge_width());
        Stroke::new(width * scale.sqrt(), color)
    });
    let fill = look.fill;
    let size = 2.6 * scale;
    match look.marker {
        Marker::Dot | Marker::Ring => {
            let radius = if look.marker == Marker::Dot { 2.8 } else { 3.0 } * scale;
            add(Shape::Circle(egui::epaint::CircleShape {
                center,
                radius,
                fill: fill.unwrap_or(Color32::TRANSPARENT),
                stroke,
            }));
        }
        Marker::Cross => {
            push_segments(
                add,
                stroke,
                [
                    [center - Vec2::splat(size), center + Vec2::splat(size)],
                    [
                        center + Vec2::new(-size, size),
                        center + Vec2::new(size, -size),
                    ],
                ],
            );
        }
        Marker::Plus => {
            let arm = size * 1.25;
            push_segments(
                add,
                stroke,
                [
                    [center - Vec2::new(arm, 0.0), center + Vec2::new(arm, 0.0)],
                    [center - Vec2::new(0.0, arm), center + Vec2::new(0.0, arm)],
                ],
            );
        }
        Marker::Triangle | Marker::TriangleDown => {
            // An open triangle has a long outline, so a thinner stroke keeps its ink equal to a cross.
            let r = size * 1.1;
            let tip = if look.marker == Marker::Triangle {
                1.0
            } else {
                -1.0
            };
            push_outline(
                add,
                vec![
                    center + Vec2::new(0.0, -r * tip),
                    center + Vec2::new(0.87 * r, 0.5 * r * tip),
                    center + Vec2::new(-0.87 * r, 0.5 * r * tip),
                ],
                fill,
                stroke,
            );
        }
        Marker::Square => {
            let rect = Rect::from_center_size(center, Vec2::splat(2.0 * size));
            if let Some(color) = fill {
                add(Shape::rect_filled(rect, 0.0, color));
            }
            add(Shape::rect_stroke(
                rect,
                0.0,
                stroke,
                egui::StrokeKind::Middle,
            ));
        }
        Marker::Diamond => {
            let r = size * 1.3;
            push_outline(
                add,
                vec![
                    center + Vec2::new(0.0, -r),
                    center + Vec2::new(r, 0.0),
                    center + Vec2::new(0.0, r),
                    center + Vec2::new(-r, 0.0),
                ],
                fill,
                stroke,
            );
        }
        Marker::FilledCross | Marker::FilledPlus => {
            // Two bars of length 2a and width 2b; the cross `X` turns the plus `P` by 45 degrees.
            let a = 2.8 * scale;
            let b = a / 3.0;
            let turn = if look.marker == Marker::FilledCross {
                std::f32::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            let point = |x: f32, y: f32| {
                if turn == 1.0 {
                    center + Vec2::new(x, y)
                } else {
                    center + Vec2::new(turn * (x - y), turn * (x + y))
                }
            };
            if let Some(color) = fill {
                for (x, y) in [(a, b), (b, a)] {
                    add(Shape::convex_polygon(
                        vec![point(-x, -y), point(x, -y), point(x, y), point(-x, y)],
                        color,
                        Stroke::NONE,
                    ));
                }
            }
            add(Shape::closed_line(
                [
                    (-b, -a),
                    (b, -a),
                    (b, -b),
                    (a, -b),
                    (a, b),
                    (b, b),
                    (b, a),
                    (-b, a),
                    (-b, b),
                    (-a, b),
                    (-a, -b),
                    (-b, -b),
                ]
                .into_iter()
                .map(|(x, y)| point(x, y))
                .collect(),
                stroke,
            ));
        }
    }
}

/// Add the line segments of a thin `x` or `+` marker with `stroke`. These markers have no fill.
fn push_segments(add: &mut impl FnMut(Shape), stroke: Stroke, segments: [[Pos2; 2]; 2]) {
    for segment in segments {
        add(Shape::line_segment(segment, stroke));
    }
}

/// Add a closed convex outline through `points` with `stroke`, filled with `fill` when it is set.
fn push_outline(
    add: &mut impl FnMut(Shape),
    points: Vec<Pos2>,
    fill: Option<Color32>,
    stroke: Stroke,
) {
    match fill {
        Some(color) => add(Shape::convex_polygon(points, color, stroke)),
        None => add(Shape::closed_line(points, stroke)),
    }
}

/// The text style of the axes of one projection.
#[derive(Clone, Copy)]
struct AxisText<'a> {
    /// Factor of the plot text: the View menu sets it, and an enlarged projection raises it.
    scale: f32,
    /// `axis_labels_options`: `fontsize` in points and `color` replace the native size and color of the axis
    /// labels. The scale still applies to the font size.
    labels: &'a crate::TextStyleOptions,
}

/// Draw the frame, the left and bottom axis lines, inward ticks, tick labels, and axis labels of one projection.
/// `text` holds the factor of the plot text and the axis label options.
fn draw_axes(
    painter: &egui::Painter,
    plot: Rect,
    x_label: &crate::DesignVariable,
    y_label: &crate::DesignVariable,
    x_range: &crate::DesignVariable,
    y_range: &crate::DesignVariable,
    text: AxisText<'_>,
) {
    let scale = text.scale;
    painter.rect_stroke(
        plot,
        0.0,
        Stroke::new(1.0_f32, PLOT_FRAME_COLOR),
        egui::StrokeKind::Middle,
    );
    let axis = Stroke::new(1.0_f32, Color32::BLACK);
    painter.line_segment([plot.left_top(), plot.left_bottom()], axis);
    painter.line_segment([plot.left_bottom(), plot.right_bottom()], axis);
    let tick_font = FontId::proportional(13.0 * scale);
    let maximum_x = ((plot.width() / (46.0 * scale)) as usize).clamp(2, 12);
    let maximum_y = ((plot.height() / (32.0 * scale)) as usize).clamp(2, 12);
    let x_ticks = axis_ticks(x_range.lower, x_range.upper, maximum_x);
    let y_ticks = axis_ticks(y_range.lower, y_range.upper, maximum_y);
    for (value, label) in x_ticks.values.iter().zip(&x_ticks.labels) {
        let x = data_to_screen(*value, x_range, plot.left(), plot.right());
        painter.line_segment(
            [
                Pos2::new(x, plot.bottom()),
                Pos2::new(x, plot.bottom() - 4.0),
            ],
            axis,
        );
        painter.text(
            Pos2::new(x, plot.bottom() + 4.0),
            egui::Align2::CENTER_TOP,
            label,
            tick_font.clone(),
            Color32::BLACK,
        );
    }
    for (value, label) in y_ticks.values.iter().zip(&y_ticks.labels) {
        let y = data_to_screen(*value, y_range, plot.bottom(), plot.top());
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.left() + 4.0, y)],
            axis,
        );
        let anchor = if (y - plot.bottom()).abs() < 6.0 {
            egui::Align2::RIGHT_BOTTOM
        } else {
            egui::Align2::RIGHT_CENTER
        };
        painter.text(
            Pos2::new(plot.left() - 5.0, y),
            anchor,
            label,
            tick_font.clone(),
            Color32::BLACK,
        );
    }
    if x_ticks.exponent != 0 {
        let galley = painter.layout_job(exponent_layout(
            x_ticks.exponent,
            12.5 * scale,
            Color32::BLACK,
        ));
        painter.galley(
            Pos2::new(plot.right() - galley.size().x, plot.bottom() + 23.0 * scale),
            galley,
            Color32::BLACK,
        );
    }
    if y_ticks.exponent != 0 {
        // The power of ten sits above the tick labels, left of the plot, clear of the tile icons.
        let galley = painter.layout_job(exponent_layout(
            y_ticks.exponent,
            12.5 * scale,
            Color32::BLACK,
        ));
        painter.galley(
            Pos2::new(
                plot.left() - galley.size().x - 8.0,
                plot.top() - galley.size().y - 8.0,
            ),
            galley,
            Color32::BLACK,
        );
    }
    // A Matplotlib point is 4/3 GUI points.
    let label_size = text
        .labels
        .fontsize
        .map_or(14.0, |points| points as f32 * 4.0 / 3.0)
        * scale;
    let label_color = text
        .labels
        .color
        .map_or(Color32::BLACK, |[r, g, b]| Color32::from_rgb(r, g, b));
    let x_galley = painter.layout_job(label_layout(&x_label.label(), label_size, label_color));
    painter.galley(
        Pos2::new(
            plot.center().x - x_galley.size().x / 2.0,
            plot.bottom() + 22.0 * scale,
        ),
        x_galley,
        label_color,
    );
    let y_galley = painter.layout_job(label_layout(&y_label.label(), label_size, label_color));
    let y_size = y_galley.size();
    painter.add(
        TextShape::new(
            Pos2::new(
                plot.left() - MARGIN_LEFT * scale + 2.0,
                plot.center().y + y_size.x / 2.0,
            ),
            y_galley,
            label_color,
        )
        .with_angle(-std::f32::consts::FRAC_PI_2),
    );
}

/// Build the `×10^n` text of an axis with a shared power of ten.
fn exponent_layout(exponent: i32, size: f32, color: Color32) -> LayoutJob {
    label_layout(&format!("×10^{{{exponent}}}"), size, color)
}

/// Return one entry per sample class that some projection shows, in legend order, and the count of
/// good or valid samples in each projection.
/// A projection can lack a class that another projection shows, so the entries cover all projections.
/// A class without samples has no entry. The order is valid, infeasible, rejected, then requirements.
/// With the marker criterion `None`, one common class "Bad design" replaces the requirement classes.
fn legend_entries(
    result: &ProjectionResult,
    config: &XRayConfig,
    rejected_label: &str,
) -> (Vec<LegendEntry>, Vec<usize>, Vec<Vec<usize>>) {
    let mut valid = false;
    let mut infeasible = false;
    let mut rejected = false;
    let mut violated = vec![false; config.quantities.len()];
    let common_bad = config.marker_criterion.is_none();
    let mut bad = false;
    let mut valid_counts = Vec::with_capacity(result.projections.len());
    let mut class_counts = Vec::with_capacity(result.projections.len());
    for p in &result.projections {
        let mut count = 0;
        let mut counts = vec![0; 4 + config.quantities.len()];
        for r in 0..p.len() {
            if SampleLayer::Valid.color(p, r, config).is_some() {
                valid = true;
                count += 1;
                counts[0] += 1;
            }
            if SampleLayer::Infeasible.color(p, r, config).is_some() {
                infeasible = true;
                counts[1] += 1;
            }
            if SampleLayer::Rejected.color(p, r, config).is_some() {
                rejected = true;
                counts[2] += 1;
            }
            if SampleLayer::Violated.color(p, r, config).is_some()
                && let Some(q) = p.row_labels(r).violated_requirement
            {
                if common_bad {
                    bad = true;
                    counts[3] += 1;
                } else {
                    violated[q] = true;
                    counts[4 + q] += 1;
                }
            }
        }
        valid_counts.push(count);
        class_counts.push(counts);
    }
    let rgb = |color: [u8; 3]| Color32::from_rgb(color[0], color[1], color[2]);
    let looks = ClassLooks::new(config);
    let mut entries = Vec::new();
    if valid {
        entries.push(LegendEntry {
            class: SampleClass::Valid,
            name: String::new(),
            label: if config.physical_quantities.is_empty() {
                "Good design"
            } else {
                "Valid design"
            }
            .into(),
            color: rgb(VALID_COLOR),
            look: looks.valid,
        });
    }
    if infeasible {
        entries.push(LegendEntry {
            class: SampleClass::Infeasible,
            name: String::new(),
            label: "Physically infeasible".into(),
            color: rgb(INFEASIBLE_COLOR),
            look: looks.infeasible,
        });
    }
    if rejected {
        entries.push(LegendEntry {
            class: SampleClass::Rejected,
            name: String::new(),
            label: rejected_label.into(),
            color: rgb(REJECTED_COLOR),
            look: looks.rejected,
        });
    }
    if bad {
        entries.push(LegendEntry {
            class: SampleClass::Bad,
            name: String::new(),
            label: "Bad design".into(),
            color: rgb(designopt_plotting::style::BAD_COLOR),
            look: looks.bad,
        });
    }
    for (index, (q, shown)) in config.quantities.iter().zip(violated).enumerate() {
        if shown {
            entries.push(LegendEntry {
                class: SampleClass::Violated(index),
                name: shown_name(&q.display_name, &q.name).to_owned(),
                label: q.violation_text.clone(),
                color: rgb(q.violation_color),
                look: looks.violated[index],
            });
        }
    }
    (entries, valid_counts, class_counts)
}

/// Draw the Hide button at the top right of a legend area and return whether it was clicked.
/// A hidden legend frees its space; the notice line above the plots then offers Show legend.
fn hide_legend_button(ui: &mut egui::Ui, area: Rect, t: f32) -> bool {
    // The button stands right of the title "Legend", where every legend form starts.
    let rect = Rect::from_min_size(
        Pos2::new(area.left() + 62.0 * t, area.top() - 2.0),
        Vec2::new(54.0, 22.0),
    );
    ui.put(rect, egui::Button::new("Hide").small())
        .on_hover_text("Hide the legend, so the plots get its space. The notice line above the plots then offers Show legend.")
        .clicked()
}

/// Where the Fit all legend goes, and the area of the grid of plots for the two places outside
/// the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
enum LegendPlace {
    /// The legend takes one cell of the grid.
    Cell,
    /// The legend stands in a column beside the grid; the area holds the grid.
    Beside(Rect),
    /// The legend fills a band below the grid; the area holds the grid above it.
    Below(Rect),
}

/// Choose the Fit all layout in `full` with at most `columns` per row for `count` projections,
/// or with exactly `columns` per row when `exact` is true.
///
/// The legend has three places: a cell of the grid, a column of `legend_column` points beside the
/// grid, or a band of `band_height` points below the grid in a panel at least 1100 points wide.
/// A place whose whole grid fits the height beats a place that needs scrolling; among places of
/// the same kind, the one with the largest square tiles wins, and a tie keeps the legend in the
/// grid, which moves nothing. Beside the grid, the grid and the legend are centered together. Return that
/// place and the grid layout. The panel, the plot gain of Fit input panel width, and the preview
/// of Auto columns all use this choice, so their numbers agree with the drawn plots.
fn fit_layout(
    full: Rect,
    columns: usize,
    exact: bool,
    count: usize,
    legend_column: f32,
    band_height: f32,
) -> (LegendPlace, GridLayout) {
    let fallback = GridLayout {
        columns: 1,
        tile: full.width().max(1.0),
    };
    // The matrix view needs exactly `columns` columns; the other views take up to that many.
    let projection_grid = |size: Vec2, columns: usize, tiles: usize| {
        if exact {
            Ok(exact_grid(size, columns, tiles))
        } else {
            projection_grid(size, columns, tiles)
        }
    };
    // A grid that needs no scrolling beats one that scrolls, because Fit all promises that
    // every plot is in view; among grids of the same kind, the larger tile wins.
    let fits = |layout: &GridLayout, height: f32, tiles: usize| {
        tiles.div_ceil(layout.columns) as f32 * layout.tile <= height + 0.5
    };
    let better = |candidate: (bool, f32), current: (bool, f32)| match (candidate.0, current.0) {
        (true, false) => true,
        (false, true) => false,
        _ => candidate.1 > current.1,
    };
    let in_grid = projection_grid(full.size(), columns, count + 1).unwrap_or(fallback);
    let mut place = (LegendPlace::Cell, in_grid);
    let mut score = (fits(&in_grid, full.height(), count + 1), in_grid.tile);
    if let Ok(beside) = projection_grid(
        Vec2::new((full.width() - legend_column).max(1.0), full.height()),
        columns,
        count.max(1),
    ) {
        let grid_width = beside.columns as f32 * beside.tile;
        let candidate = (fits(&beside, full.height(), count.max(1)), beside.tile);
        if better(candidate, score) && grid_width + legend_column <= full.width() {
            let left = full.left() + ((full.width() - grid_width - legend_column) / 2.0).max(0.0);
            let area = Rect::from_min_size(
                Pos2::new(left, full.top()),
                Vec2::new(grid_width, full.height()),
            );
            place = (LegendPlace::Beside(area), beside);
            score = candidate;
        }
    }
    let above_band = Rect::from_min_size(
        full.min,
        Vec2::new(full.width(), (full.height() - band_height - 8.0).max(1.0)),
    );
    if full.width() >= 1100.0
        && let Ok(banded) = projection_grid(above_band.size(), columns, count.max(1))
        && better(
            (
                fits(&banded, above_band.height(), count.max(1)),
                banded.tile - 1.0,
            ),
            score,
        )
    {
        place = (LegendPlace::Below(above_band), banded);
    }
    place
}

/// Return the height of the legend band below the plots, in GUI points, for `entries` class rows
/// at the text factor `t`. The band holds its parts side by side, so its height is that of the
/// title with the taller of the class column and the explanation, plus the margins. The six
/// explanation topics stand in two columns.
fn legend_band_height(entries: usize, t: f32) -> f32 {
    let title = 25.0 * t;
    let classes = entries.max(4) as f32 * 22.0 * t;
    // The explanation stands in two columns of three topics; one topic can wrap once.
    let note = 4.0 * 19.5 * t;
    title + classes.max(note) + 26.0
}

/// Draw the legend in `area`, return the sample class whose row the user clicked, and return the
/// bottom edge of the drawn content.
///
/// The explanation line opens a pinned note on a click, and its hover text shows the same note,
/// so the note does not depend on a pointer that hovers. Tab and Enter reach the class rows and
/// the explanation, because each is an interactive egui response with a label.
///
/// The second output is the shown class whose row is under the pointer or has the keyboard focus.
/// The plots fade the other samples for it; the row gets a light gray fill. The third output is
/// the class of a Ctrl+click, which keeps or releases its emphasis; a plain click hides or shows.
fn legend_area(
    ui: &egui::Ui,
    painter: &egui::Painter,
    area: Rect,
    cached: &LegendCache,
    state: &LegendState<'_>,
) -> (
    Option<SampleClass>,
    Option<SampleClass>,
    Option<SampleClass>,
    f32,
) {
    let mut clicked = None;
    let mut pointed = None;
    let mut kept = None;
    let pinned = Id::new("xray-legend-note-pinned");
    let (rows, bottom) = draw_legend(painter, area, &cached.entries, state);
    for (class, rect) in rows {
        if class == SampleClass::Explanation {
            let response = ui
                .interact(rect, ui.id().with("xray-legend-note"), Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(legend_note(state));
            response.widget_info(|| {
                egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "How to read these plots")
            });
            if response.has_focus() {
                painter.rect_stroke(
                    rect,
                    3.0,
                    Stroke::new(1.5_f32, BOX_COLOR),
                    egui::StrokeKind::Inside,
                );
            }
            if response.clicked() {
                let open = ui
                    .ctx()
                    .data(|data| data.get_temp::<bool>(pinned))
                    .unwrap_or(false);
                ui.ctx().data_mut(|data| data.insert_temp(pinned, !open));
            }
            if ui
                .ctx()
                .data(|data| data.get_temp::<bool>(pinned))
                .unwrap_or(false)
            {
                egui::Area::new(Id::new("xray-legend-note-area"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(rect.left_bottom() + Vec2::new(0.0, 4.0))
                    .show(ui.ctx(), |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| {
                            ui.set_max_width(360.0);
                            ui.label(legend_note(state));
                            if ui.button("Close").clicked() {
                                ui.ctx().data_mut(|data| data.insert_temp(pinned, false));
                            }
                        });
                    });
            }
            continue;
        }
        let response = ui
            .interact(rect, ui.id().with(("xray-legend", class)), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("The plots fade the other samples while the pointer or the focus is here. Ctrl+click keeps that emphasis. Click to hide or show these samples. The counts stay unchanged.");
        let shown = !state.hidden.contains(&class);
        if shown && (response.hovered() || response.has_focus()) {
            pointed = Some(class);
            painter.rect_filled(
                Rect::from_min_max(rect.min - Vec2::new(5.0, 0.0), rect.max),
                3.0,
                Color32::from_black_alpha(14),
            );
        }
        let name = cached
            .entries
            .iter()
            .find(|entry| entry.class == class)
            .map_or_else(String::new, |entry| {
                if entry.name.is_empty() {
                    entry.label.clone()
                } else {
                    format!("{}: {}", entry.name, entry.label)
                }
            });
        response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::Checkbox,
                true,
                shown,
                format!("Show {name}"),
            )
        });
        if response.has_focus() {
            // The ring starts left of the check box, so it does not cross it.
            painter.rect_stroke(
                Rect::from_min_max(rect.min - Vec2::new(5.0, 0.0), rect.max),
                3.0,
                Stroke::new(1.5_f32, BOX_COLOR),
                egui::StrokeKind::Outside,
            );
        }
        if response.clicked() {
            if ui.input(|i| i.modifiers.command) {
                kept = Some(class);
            } else {
                clicked = Some(class);
            }
        }
    }
    (clicked, pointed, kept, bottom)
}

/// Draw the list of all projections in `area`, and return the projection that the user clicked.
///
/// Each row shows the projection number, its pair of shown variable names, and its count of
/// good or valid samples. Each entry of `rows` holds the two names and the count text. The row of
/// `current` has the selection fill; `None` marks no row. In the enlarged view a click or Enter
/// on another row enlarges that projection, as Previous and Next do; beside larger plots it
/// scrolls that plot into view. Rows that do not fit the area are not drawn; Previous, Next, and
/// the scroll bar still reach them. The rows of `in_view`, the projections that the scrolled
/// grid shows now, have a light gray fill.
fn projection_list(
    ui: &egui::Ui,
    painter: &egui::Painter,
    area: Rect,
    rows: &[(String, String, String)],
    current: Option<usize>,
    in_view: &[usize],
) -> Option<usize> {
    let row_height = 24.0;
    if area.height() < 40.0 + 2.0 * row_height {
        return None;
    }
    let fitting = (((area.height() - 62.0) / row_height).floor() as usize).min(rows.len());
    let framed = Rect::from_min_size(
        area.min,
        Vec2::new(area.width(), 58.0 + fitting as f32 * row_height),
    );
    painter.rect(
        framed,
        4.0,
        Color32::WHITE,
        Stroke::new(1.0_f32, Color32::from_gray(205)),
        egui::StrokeKind::Inside,
    );
    let inner = framed.shrink2(Vec2::new(8.0, 8.0));
    painter.text(
        inner.left_top(),
        egui::Align2::LEFT_TOP,
        "All projections",
        FontId::proportional(15.0),
        TEXT_COLOR,
    );
    painter.text(
        inner.left_top() + Vec2::new(0.0, 20.0),
        egui::Align2::LEFT_TOP,
        if current.is_some() {
            "Click a row to enlarge that projection."
        } else {
            "Click a row to scroll to it. Gray rows are in view."
        },
        FontId::proportional(12.5),
        Color32::from_gray(80),
    );
    let mut clicked = None;
    for (index, (x, y, count)) in rows.iter().enumerate().take(fitting) {
        let row = Rect::from_min_size(
            Pos2::new(inner.left(), inner.top() + 44.0 + index as f32 * row_height),
            Vec2::new(inner.width(), row_height - 2.0),
        );
        let is_current = current == Some(index);
        let response = ui
            .interact(
                row,
                ui.id().with(("xray-projection-list", index)),
                Sense::click(),
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(if current.is_some() {
                "Enlarge this projection."
            } else {
                "Scroll this projection into view."
            });
        let mut name = String::new();
        name.push_str(x);
        name.push_str(" × ");
        name.push_str(y);
        response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::SelectableLabel,
                true,
                is_current,
                format!("Projection {}: {name}", index + 1),
            )
        });
        if is_current {
            painter.rect_filled(row, 3.0, ui.visuals().selection.bg_fill);
        } else if in_view.contains(&index) {
            // A light tint marks the projections that the scrolled grid shows now.
            painter.rect_filled(row, 3.0, Color32::from_gray(238));
        }
        if !is_current && (response.hovered() || response.has_focus()) {
            painter.rect_filled(row, 3.0, Color32::from_black_alpha(14));
        }
        if response.has_focus() {
            painter.rect_stroke(
                row,
                3.0,
                Stroke::new(1.5_f32, BOX_COLOR),
                egui::StrokeKind::Inside,
            );
        }
        let color = if is_current {
            BOX_COLOR
        } else {
            Color32::from_gray(30)
        };
        if !count.is_empty() {
            painter.text(
                Pos2::new(row.right() - 6.0, row.center().y),
                egui::Align2::RIGHT_CENTER,
                count,
                FontId::proportional(12.5),
                Color32::from_gray(90),
            );
        }
        // The numbers end at one edge, so the names of all rows start at one position.
        painter.text(
            Pos2::new(row.left() + 24.0, row.center().y),
            egui::Align2::RIGHT_CENTER,
            (index + 1).to_string(),
            FontId::proportional(13.5),
            Color32::from_gray(90),
        );
        let mut job = LayoutJob::default();
        append_label(&mut job, x, 13.5, color);
        append_text(&mut job, " × ", 13.5, color);
        append_label(&mut job, y, 13.5, color);
        job.wrap.max_width = row.width() - 112.0;
        job.wrap.max_rows = 1;
        let galley = painter.layout_job(job);
        painter.galley(
            Pos2::new(row.left() + 34.0, row.center().y - galley.size().y / 2.0),
            galley,
            color,
        );
        if response.clicked() && !is_current {
            clicked = Some(index);
        }
    }
    clicked
}

/// Return the explanation of the plots that the legend shows below its rows.
///
/// The note holds one line per topic, and each line starts with its label and a colon, so the
/// legend can draw the labels darker and a reader can scan the topics.
fn legend_note(state: &LegendState<'_>) -> String {
    let (others, word) = if state.stored {
        ("only rows inside the box of the shown rows.", "rows")
    } else {
        ("sampled inside the box of the shown samples.", "samples")
    };
    // The common bad class shows no requirement marker, so its note has no marker line.
    let markers = marker_rule(state.marker_criterion, state.stored)
        .map_or_else(String::new, |rule| format!("Markers: {rule}\n"));
    format!(
        "Axes: the design space.\nOther variables: {others}\nCounts: the bar icon of a plot opens the count of each class over the whole plot.\n{markers}Evidence: {word} do not certify every design in the box.\nClasses: {first}{rest} A click on a row hides or shows its samples.",
        // The topic lines continue after their colon in lower case.
        first = CLASS_EMPHASIS[..1].to_lowercase(),
        rest = &CLASS_EMPHASIS[1..],
    )
}

/// Return the one sentence that states which marker a bad sample with several violated
/// requirements shows. The legend and the class table use it, so the rule has one wording.
/// Each deficit is normalized by the scale of its requirement, so deficits of quantities with
/// different units can be compared. The common bad class (`None`) shows no requirement marker, so it has no
/// sentence.
fn marker_rule(criterion: Option<crate::MarkerCriterion>, stored: bool) -> Option<String> {
    let one = if stored { "row" } else { "sample" };
    Some(match criterion? {
        crate::MarkerCriterion::Worst => {
            format!(
                "a bad {one} shows only its worst performance violation (largest normalized deficit)."
            )
        }
        crate::MarkerCriterion::Random => {
            format!("a bad {one} shows one of its performance violations, chosen at random.")
        }
    })
}

/// Return the marker rule of `marker_rule` as a sentence that starts with a capital letter and a space before
/// it, or empty text for the common bad class.
fn marker_sentence(criterion: Option<crate::MarkerCriterion>, stored: bool) -> String {
    marker_rule(criterion, stored).map_or_else(String::new, |rule| {
        format!(" {}{}", rule[..1].to_uppercase(), &rule[1..])
    })
}

/// Append `note` to `job`, one topic per line, with each label before its colon in a darker color.
fn append_note(job: &mut LayoutJob, note: &str, size: f32) {
    for (k, line) in note.lines().enumerate() {
        if k > 0 {
            // A line break, then an empty line of a small font: a gap of a few points.
            append_text(job, "\n", size, Color32::from_gray(55));
            append_text(job, "\n", 2.5, Color32::from_gray(55));
        }
        match line.split_once(": ") {
            Some((label, rest)) => {
                append_text(job, &format!("{label}: "), size, Color32::BLACK);
                append_text(job, rest, size, Color32::from_gray(70));
            }
            None => append_text(job, line, size, Color32::from_gray(55)),
        }
    }
}

/// What the legend explains besides the sample classes.
struct LegendState<'a> {
    /// What the blue lines can do now.
    lines: LineState,
    /// A selected sample is marked.
    selection: bool,
    /// The samples are stored rows, not new model samples.
    stored: bool,
    /// Sample classes that the plots do not draw.
    hidden: &'a [SampleClass],
    /// Factor on the legend text, the same as on the plot text.
    text: f32,
    /// How a bad sample with several violated requirements chooses its one marker. `None`: one common class.
    marker_criterion: Option<crate::MarkerCriterion>,
    /// The legend fills a wide, low band below the plots, so its parts stand side by side.
    band: bool,
    /// The `fontsize` of `legend_options` in points, which replaces the native size of the class rows.
    legend_fontsize: Option<f64>,
    /// The color of the current box lines in the plots.
    box_color: Color32,
}

/// Draw the legend in its own area, so it covers no sample, and return the area of each interactive
/// row and the bottom edge of the drawn content.
///
/// It lists the sample classes, each with a check box that shows whether the plots draw it. Then
/// it shows the box lines as the plots draw them, the selection marks, and how to read the plots.
/// A hidden class is dimmed and says so; a click on its row shows it again. `state.text` scales
/// every font and row spacing, as it scales the plot text. The explanation goes below the rows,
/// or into a second column when the area is wide but low, or else into a line that opens it.
/// In a band below the plots (`state.band`), the classes, the box-line keys, the selection keys,
/// and the explanation stand in columns side by side.
fn draw_legend(
    painter: &egui::Painter,
    area: Rect,
    entries: &[LegendEntry],
    state: &LegendState<'_>,
) -> (Vec<(SampleClass, Rect)>, f32) {
    let t = state.text;
    let row_width = area.width().min(420.0 * t);
    let tile = Rect::from_min_size(area.min, Vec2::new(row_width, area.height()));
    let text_left = tile.left() + 42.0 * t;
    let width = tile.right() - text_left;
    let text = Color32::from_gray(30);
    let size = 13.5 * t;
    // A Matplotlib point is 4/3 GUI points. The Display text scale still applies.
    let entry_size = state
        .legend_fontsize
        .map_or(size, |points| points as f32 * 4.0 / 3.0 * t);
    let row_job = |name: &str, label: &str, color: Color32| {
        let mut job = LayoutJob::default();
        if !name.is_empty() {
            append_label(&mut job, name, entry_size, color);
            append_text(&mut job, ": ", entry_size, color);
        }
        append_text(&mut job, label, entry_size, color);
        job.wrap.max_width = width;
        job
    };
    let first_row = |galley: &egui::Galley| {
        galley
            .rows
            .first()
            .map_or(galley.size().y, |row| row.height())
    };
    let symbol = |offset: f32| tile.left() + offset * t;
    let mut rows = Vec::new();
    let mut y = tile.top();
    let title = painter.layout_no_wrap("Legend".into(), FontId::proportional(15.0 * t), TEXT_COLOR);
    let title_height = title.size().y;
    painter.galley(Pos2::new(tile.left(), y), title, TEXT_COLOR);
    y += title_height + 6.0 * t;
    for entry in entries {
        let hidden = state.hidden.contains(&entry.class);
        let color = if hidden {
            Color32::from_gray(150)
        } else {
            text
        };
        let label = if hidden {
            format!("{} (hidden)", entry.label)
        } else {
            entry.label.clone()
        };
        let galley = painter.layout_job(row_job(&entry.name, &label, color));
        let middle = y + first_row(&galley) / 2.0;
        // The check box copies the look of the egui check boxes of the tabs.
        let check = Rect::from_center_size(Pos2::new(symbol(7.0), middle), Vec2::splat(13.0 * t));
        // Larger legend symbols match the plot markers.
        painter.rect_filled(check, 4.0, Color32::from_gray(232));
        painter.rect_stroke(
            check,
            4.0,
            Stroke::new(1.0_f32, Color32::from_gray(165)),
            egui::StrokeKind::Inside,
        );
        if !hidden {
            let a = check.left_center() + Vec2::new(2.5, 0.0) * t;
            let b = check.center_bottom() + Vec2::new(-1.0, -3.0) * t;
            let c = check.right_top() + Vec2::new(-2.5, 2.5) * t;
            painter.line_segment([a, b], Stroke::new(1.6_f32, TEXT_COLOR));
            painter.line_segment([b, c], Stroke::new(1.6_f32, TEXT_COLOR));
        }
        let mut shapes = Vec::new();
        let look = if hidden {
            entry.look.faded(0.3)
        } else {
            entry.look
        };
        push_marker(
            &mut |shape| shapes.push(shape),
            Pos2::new(symbol(28.0), middle),
            look,
            1.5 * t,
        );
        painter.extend(shapes);
        let height = galley.size().y;
        painter.galley(Pos2::new(text_left, y), galley, color);
        rows.push((
            entry.class,
            Rect::from_min_size(
                Pos2::new(tile.left(), y - 2.0),
                Vec2::new(tile.width(), height + 4.0),
            ),
        ));
        y += height + 5.0 * t;
    }
    y += 4.0 * t;
    let current = match state.lines {
        LineState::Draggable => "Current box: drag a line or handle",
        LineState::LockedForInspection => "Current box (locked while inspecting)",
        LineState::LockedForJob => "Current box (locked while a job runs)",
    };
    // The box-line keys and the selection keys form two groups. Each key is a symbol code and
    // its text. A group uses two columns in a wide area only when each of its keys fits one line
    // there, so no key wraps and the explanation below keeps its room. A last unpaired key uses
    // the full width.
    let line_keys: Vec<(u8, &str)> = vec![
        (0, current),
        (
            1,
            if state.stored {
                "Box of the shown rows"
            } else {
                "Box of the shown samples"
            },
        ),
        (
            2,
            if state.box_color == BOX_COLOR {
                "Coincident bounds: blue over black"
            } else {
                "Coincident bounds: box line over black"
            },
        ),
        (3, "Blue tint: inside the current box"),
    ];
    let selection_keys: Vec<(u8, &str)> = if state.selection {
        vec![
            (4, "Selected sample"),
            (5, "Axis ticks: its coordinates"),
            (6, "Same design elsewhere (position)"),
        ]
    } else {
        Vec::new()
    };
    let column_width = (area.width() - 16.0) / 2.0;
    let key_job = |label: &str, max_width: f32| {
        let mut job = LayoutJob::default();
        append_text(&mut job, label, size, text);
        job.wrap.max_width = max_width - 42.0 * t;
        job
    };
    let draw_key = |code: u8, label: &str, left: f32, top: f32, max_width: f32| -> f32 {
        let galley = painter.layout_job(key_job(label, max_width));
        let middle = top + first_row(&galley) / 2.0;
        let ends = [
            Pos2::new(left + 16.0 * t, middle),
            Pos2::new(left + 38.0 * t, middle),
        ];
        let center = Pos2::new(left + 27.0 * t, middle);
        match code {
            0 => {
                painter.line_segment(ends, Stroke::new(2.0_f32, state.box_color));
            }
            1 => {
                painter.line_segment(ends, Stroke::new(4.0_f32, Color32::BLACK));
            }
            2 => {
                painter.line_segment(ends, Stroke::new(4.0_f32, Color32::BLACK));
                painter.line_segment(ends, Stroke::new(2.0_f32, state.box_color));
            }
            3 => {
                let swatch = Rect::from_two_pos(
                    ends[0] - Vec2::new(0.0, 6.0),
                    ends[1] + Vec2::new(0.0, 6.0),
                );
                painter.rect_filled(swatch, 2.0, BOX_FILL);
                painter.rect_stroke(
                    swatch,
                    2.0,
                    Stroke::new(1.5_f32, state.box_color),
                    egui::StrokeKind::Inside,
                );
            }
            4 => {
                painter.circle_stroke(center, 6.0 * t, Stroke::new(2.5_f32, Color32::BLACK));
            }
            5 => {
                painter.line_segment(
                    [
                        center + Vec2::new(-6.0, 5.0) * t,
                        center + Vec2::new(-6.0, -4.0) * t,
                    ],
                    Stroke::new(2.5_f32, Color32::BLACK),
                );
            }
            _ => selected_design_marker(painter, center),
        }
        let height = galley.size().y;
        painter.galley(Pos2::new(left + 42.0 * t, top), galley, text);
        height
    };
    let note = legend_note(state);
    let note_job = |max_width: f32| {
        let mut job = LayoutJob::default();
        append_note(&mut job, &note, 13.0 * t);
        job.wrap.max_width = max_width;
        job
    };
    if state.band {
        // In the band, the box-line keys, the selection keys, and the explanation each take a
        // column right of the classes, all starting below the title.
        let top = tile.top() + title_height + 6.0 * t;
        let key_width = 300.0 * t;
        let mut left = tile.right() + 24.0;
        let mut bottom = y;
        for group in [&line_keys, &selection_keys] {
            if group.is_empty() {
                continue;
            }
            let mut key_y = top;
            for (code, label) in group.iter() {
                key_y += draw_key(*code, label, left, key_y, key_width) + 5.0 * t;
            }
            bottom = bottom.max(key_y);
            left += key_width + 24.0;
        }
        // The explanation topics fill two columns, so the band stays low.
        let lines: Vec<&str> = note.lines().collect();
        let half = lines.len().div_ceil(2);
        let column = ((area.right() - left - 24.0) / 2.0).max(200.0);
        let mut note_bottom = top;
        for (k, part) in [&lines[..half], &lines[half..]].into_iter().enumerate() {
            let mut job = LayoutJob::default();
            append_note(&mut job, &part.join("\n"), 13.0 * t);
            job.wrap.max_width = column;
            let galley = painter.layout_job(job);
            note_bottom = note_bottom.max(top + galley.size().y);
            painter.galley(
                Pos2::new(left + k as f32 * (column + 24.0), top),
                galley,
                Color32::from_gray(55),
            );
        }
        return (rows, bottom.max(note_bottom));
    }
    for group in [&line_keys, &selection_keys] {
        let fits = area.width() >= 560.0 * t
            && group.iter().all(|(_, label)| {
                painter
                    .layout_no_wrap((*label).to_owned(), FontId::proportional(size), text)
                    .size()
                    .x
                    <= column_width - 42.0 * t
            });
        let step = if fits { 2 } else { 1 };
        for pair in group.chunks(step) {
            let max_width = if pair.len() == 2 {
                column_width
            } else {
                area.width()
            };
            let mut height: f32 = 0.0;
            for (k, (code, label)) in pair.iter().enumerate() {
                let left = tile.left() + k as f32 * (column_width + 16.0);
                height = height.max(draw_key(*code, label, left, y, max_width));
            }
            y += height + 5.0 * t;
        }
    }
    y += 6.0 * t;
    let below = painter.layout_job(note_job(area.width().min(760.0 * t)));
    let beside_width = area.width() - row_width - 24.0;
    if y + below.size().y <= area.bottom() - 2.0 {
        let bottom = y + below.size().y;
        painter.galley(Pos2::new(tile.left(), y), below, Color32::from_gray(55));
        return (rows, bottom);
    }
    if beside_width >= 220.0 {
        let beside = painter.layout_job(note_job(beside_width.min(420.0 * t)));
        if tile.top() + title_height + 6.0 * t + beside.size().y <= area.bottom() + 10.0 {
            painter.galley(
                Pos2::new(tile.right() + 24.0, tile.top() + title_height + 6.0 * t),
                beside,
                Color32::from_gray(55),
            );
            return (rows, y);
        }
    }
    // Which samples a plot shows and the evidence caution always stay visible; the full
    // explanation opens from the line below them.
    let caution = if state.stored {
        "Each plot shows the rows whose other variables lie inside the box of the shown rows. Rows are evidence; they do not certify every design in the box."
    } else {
        "The other variables are sampled inside the box of the shown samples. Samples are evidence; they do not certify every design in the box."
    };
    // The marker rule and the class gestures also stay visible, in short form.
    let one = if state.stored { "row" } else { "sample" };
    let rule = match state.marker_criterion {
        Some(crate::MarkerCriterion::Worst) => format!(" A bad {one} shows its worst violation."),
        Some(crate::MarkerCriterion::Random) => {
            format!(" A bad {one} shows one violation, chosen at random.")
        }
        None => String::new(),
    };
    let caution = format!(
        "{caution} The bar icon of a plot counts its classes.{rule} Point at a class to emphasize it; click it to hide it."
    );
    let mut caution_job = LayoutJob::default();
    append_text(&mut caution_job, &caution, 13.0 * t, Color32::from_gray(55));
    caution_job.wrap.max_width = area.width();
    let caution = painter.layout_job(caution_job);
    let caution_height = caution.size().y;
    painter.galley(Pos2::new(tile.left(), y), caution, Color32::from_gray(55));
    y += caution_height + 3.0 * t;
    let line = painter.layout_no_wrap(
        "How to read these plots".to_owned(),
        FontId::proportional(13.0 * t),
        BOX_COLOR,
    );
    let center = Pos2::new(symbol(7.0), y + line.size().y / 2.0);
    info_mark(painter, center, BOX_COLOR);
    let rect = Rect::from_min_size(Pos2::new(symbol(18.0), y), line.size());
    let bottom = y + line.size().y;
    painter.galley(rect.min, line, BOX_COLOR);
    rows.push((SampleClass::Explanation, rect.expand(2.0)));
    (rows, bottom)
}
