//! Native egui window of Box X-Ray. This module never calls Python.
//! The layout has configuration tabs on the left, square projections and one
//! legend tile on the right, and the status row below. Automated callers can render and tessellate
//! frames without creating an operating-system window.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    EvaluatorRegistry, INFEASIBLE_COLOR, JobKind, JobResult, Projection, ProjectionResult,
    REJECTED_COLOR, Result, SampleLayer, VALID_COLOR, XRayConfig, XRayError, XRaySession,
    XRayWorker,
};
pub use eframe::egui;
use egui::{
    Align, Color32, FontId, Id, Pos2, Rect, Sense, Shape, Stroke, TextFormat, Vec2,
    epaint::{
        Mesh, TextShape,
        tessellator::{TessellationOptions, Tessellator},
    },
    text::LayoutJob,
};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Smallest projection tile, in GUI points. A narrower window uses fewer columns.
const MINIMUM_TILE_WIDTH: f32 = 220.0;
/// Space around each square projection, in GUI points. It holds the tick labels and axis labels.
const MARGIN_LEFT: f32 = 58.0;
const MARGIN_RIGHT: f32 = 18.0;
const MARGIN_BOTTOM: f32 = 46.0;
const MARGIN_TOP: f32 = 22.0;
/// A bound line accepts a press at this distance, in GUI points.
const GRAB_DISTANCE: f32 = 6.0;
/// Horizontal space at each end of a range-slider track, in GUI points.
const SLIDER_MARGIN: f32 = 20.0;
/// Shortest time between two freshness comparisons while inputs change, in seconds.
const FRESHNESS_INTERVAL: f64 = 0.1;
/// Time between two freshness comparisons while nothing changes, in seconds.
const FRESHNESS_IDLE_INTERVAL: f64 = 0.5;
const FIELD_HEIGHT: f32 = 24.0;
/// Height of the controls in the lower row, in GUI points.
const STATUS_ROW_HEIGHT: f32 = 50.0;
/// Width of the sample-count control at the right end of the lower row, in GUI points.
const SAMPLE_COUNT_WIDTH: f32 = 190.0;
/// Space inside a text field, in GUI points. A field grows by this space beyond its text width.
const FIELD_MARGIN: i8 = 4;
const ERROR_COLOR: Color32 = Color32::from_rgb(204, 0, 0);
const WARNING_COLOR: Color32 = Color32::from_rgb(191, 64, 0);
const BOUND_LINE_COLOR: Color32 = Color32::from_rgb(0, 0, 255);

/// Actual headless paint output counts. Tessellation verifies the complete egui paint commands without a display.
#[derive(Debug, Clone)]
pub struct HeadlessRenderSummary {
    pub shapes: usize,
    pub primitives: usize,
    pub displayed_panels: usize,
    pub displayed_samples: usize,
    pub displayed_columns: usize,
}

/// One native monitor's physical desktop origin and size, independent of the GUI point scale.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorGeometry {
    pub name: String,
    pub origin: [f32; 2],
    pub size: [f32; 2],
    pub is_primary: bool,
}

/// A resolved one-based monitor and a physical desktop position inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorPlacement {
    pub requested_monitor: usize,
    pub selected_monitor: usize,
    pub monitor_name: String,
    pub physical_position: [f32; 2],
}

/// Resolve a one-based ordinal in an already ordered monitor list; use the final monitor when the ordinal is too large.
/// Reject an empty list, zero ordinal, or nonfinite/nonpositive geometry. No display or window is accessed.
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

/// Choose a responsive column count without dropping tiles or samples.
/// `tile_count` includes the legend tile. Each column needs `MINIMUM_TILE_WIDTH` points. Return at least one column.
pub fn projection_column_count(
    available_width: f32,
    requested_columns: usize,
    tile_count: usize,
) -> Result<usize> {
    if !available_width.is_finite()
        || available_width <= 0.0
        || requested_columns == 0
        || tile_count == 0
    {
        return Err(XRayError::InvalidInput(
            "projection layout requires positive width, columns, and tile count".into(),
        ));
    }
    Ok(requested_columns
        .min(tile_count)
        .min((available_width / MINIMUM_TILE_WIDTH).floor().max(1.0) as usize))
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
/// Rust's shortest round-trip format never rounds a bound. Infinite values read `Inf` and `-Inf`.
pub fn exact_text(value: f64) -> String {
    if value.is_infinite() {
        return if value > 0.0 { "Inf" } else { "-Inf" }.into();
    }
    let text = format!("{value:?}");
    text.strip_suffix(".0").map_or(text.clone(), str::to_owned)
}

/// Return a compact tick label with at most four significant digits, such as `2.5e+05` or `0.15`.
fn short_number(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    if !(-4..4).contains(&exponent) {
        let mantissa = value / 10_f64.powi(exponent);
        let text = format!("{mantissa:.3}");
        let text = text.trim_end_matches('0').trim_end_matches('.');
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{text}e{sign}{:02}", exponent.abs());
    }
    let text = format!("{value:.*}", (3 - exponent).max(0) as usize);
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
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

/// Plan the ticks of one axis over a finite interval with `lower < upper`.
/// A large or small interval shares one power of ten, so the labels stay short.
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
    Normal,
    Subscript,
    Superscript,
}

/// Split a label at TeX-style subscript and superscript marks, such as `d_{1c}` or `m/s^2`.
/// A mark applies to a braced group or to one letter or digit that ends its word. A name such as
/// `energy_balance` therefore stays literal, because its underscore is a word separator. Any other
/// use of a mark keeps the whole text literal, so a label never loses a character. Two scripts of
/// one kind on one base, as in `a_b_c`, also stay literal, because the marks then separate words.
pub fn label_parts(text: &str) -> Vec<(String, Script)> {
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

/// Build a text layout with subscripts and superscripts from a label.
fn label_layout(text: &str, size: f32, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    for (part, script) in label_parts(text) {
        let (font_size, valign) = match script {
            Script::Normal => (size, Align::BOTTOM),
            Script::Subscript => (size * 0.72, Align::BOTTOM),
            Script::Superscript => (size * 0.72, Align::TOP),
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
    job
}

/// Return `name [unit]`, or only the name when the unit is empty.
fn with_unit(name: &str, unit: &str) -> String {
    if unit.is_empty() {
        name.to_owned()
    } else {
        format!("{name} [{unit}]")
    }
}

/// Break text at spaces into lines of at most `limit` characters. A longer word stays whole.
fn wrap_text(text: &str, limit: usize) -> String {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split(' ') {
        match lines.last_mut() {
            Some(line) if line.len() + 1 + word.len() <= limit => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.push(word.to_owned()),
        }
    }
    lines.join("\n")
}

/// Tab of the left panel. The first five tabs show the study inputs and results. Settings holds the extra native options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    DesignVariable,
    SystemParameters,
    QuantitiesOfInterest,
    ValuesFromPlot,
    PostProcessing,
    Settings,
}

/// One edit from a control. Every edit validates before it changes the domain, and none evaluates the model.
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
            Self::BoxInterval { .. } | Self::Active { .. } | Self::Color { .. } => {}
        }
        self
    }
}

/// The one text field being edited, and the edits of fields that the user finished in this frame.
#[derive(Default)]
struct FieldEdits {
    pending: Option<PendingField>,
    finished: Vec<Edit>,
}

/// The unfinished text of one field and the edit that this text becomes.
struct PendingField {
    id: Id,
    text: String,
    target: Edit,
}

/// Severity of the status text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Severity {
    Normal,
    Warning,
    Error,
}

/// One solution bound that the pointer is moving.
#[derive(Clone, Copy)]
struct DragFace {
    projection: usize,
    coordinate: usize,
    upper: bool,
}

/// Marker shape of a sample class.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Marker {
    Dot,
    Cross,
    Ring,
}

/// One legend row: the first drawn entry of a sample class.
#[derive(Clone)]
struct LegendEntry {
    label: String,
    color: Color32,
    marker: Marker,
}

/// The identity of one retained projection result.
type EvidenceKey = (u64, u64, u64, u64);

/// The rows of a legend, and the evidence, colors, and violation texts that they describe.
struct LegendCache {
    evidence: EvidenceKey,
    colors: Vec<[u8; 3]>,
    texts: Vec<String>,
    entries: Vec<LegendEntry>,
}

/// The inputs that decide the pixels of one cached projection, except its screen position.
#[derive(Clone, PartialEq)]
struct PanelKey {
    evidence: EvidenceKey,
    size: [u32; 2],
    pixels_per_point: u32,
    colors: Vec<[u8; 3]>,
}

/// Sample markers and evidence lines of one projection, ready for the graphics card.
///
/// Egui repaints all shapes at each pointer event. Converting thousands of markers to triangles at
/// each frame would make hovering and dragging slow. The samples change only when evidence or the
/// plot size changes, so the triangles are kept and only moved when the view scrolls.
struct PanelCache {
    key: PanelKey,
    origin: Pos2,
    mesh: Arc<Mesh>,
}

/// The shown notice about input changes, and when it was last compared.
struct Freshness {
    revision: u64,
    evidence: Option<EvidenceKey>,
    time: f64,
    text: String,
    changed: bool,
}

/// Native application state. A single worker owns model jobs; cached drawing never evaluates the model.
pub struct XRayApp {
    pub session: XRaySession,
    registry: EvaluatorRegistry,
    worker: XRayWorker,
    draft: XRayConfig,
    sampling_options: String,
    seed: u64,
    sequence: u64,
    status: String,
    severity: Severity,
    last_error: Option<String>,
    /// Outcome to show after the projection job that follows an optimization.
    pending_outcome: Option<(String, Severity)>,
    tab: Tab,
    add_pair: [usize; 2],
    active_face: Option<DragFace>,
    active_handle: Option<(usize, bool)>,
    /// The one text field being edited. Other fields show accepted values.
    fields: FieldEdits,
    save_root: String,
    input_path: String,
    diagnostic_path: String,
    displayed_panels: usize,
    displayed_samples: usize,
    displayed_columns: usize,
    native_window: bool,
    placed_monitor: Option<usize>,
    panel_caches: Vec<Option<PanelCache>>,
    /// The legend rows and the evidence and colors they describe. They scan all samples once.
    legend: Option<LegendCache>,
    freshness: Option<Freshness>,
    plot_rects: Vec<Rect>,
    slider_rects: Vec<Rect>,
    slider_handles: Vec<[f32; 2]>,
    status_row_rects: Vec<Rect>,
}

impl XRayApp {
    /// Construct a dormant native application around an owned session and compiled evaluator registry.
    /// No window opens and no model runs. Call `refresh` or `run_native` to start model work.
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
            last_error: None,
            pending_outcome: None,
            tab: Tab::DesignVariable,
            add_pair: [0, 1],
            active_face: None,
            active_handle: None,
            fields: FieldEdits::default(),
            save_root: "RESULTS/XRay".into(),
            input_path: String::new(),
            diagnostic_path: "optimization.xray.zip".into(),
            displayed_panels: 0,
            displayed_samples: 0,
            displayed_columns: 0,
            native_window: false,
            placed_monitor: None,
            panel_caches: Vec::new(),
            legend: None,
            freshness: None,
            plot_rects: Vec::new(),
            slider_rects: Vec::new(),
            slider_handles: Vec::new(),
            status_row_rects: Vec::new(),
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
    /// Return the persistent notice about input changes, or an empty text before the first frame.
    pub fn freshness_text(&self) -> &str {
        self.freshness.as_ref().map_or("", |x| x.text.as_str())
    }
    /// Return the current tab.
    pub fn tab(&self) -> Tab {
        self.tab
    }
    /// Show a tab. A press on a projection selects a sample only on `Tab::ValuesFromPlot`.
    pub fn set_tab(&mut self, tab: Tab) {
        self.tab = tab;
    }
    /// Return the plot area of projection `index` in the last frame, in GUI points.
    pub fn plot_rect(&self, index: usize) -> Option<Rect> {
        self.plot_rects.get(index).copied()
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
    pub fn status_row_rects(&self) -> &[Rect] {
        &self.status_row_rects
    }
    /// Start an independent copied projection calculation using the next deterministic native child seed.
    pub fn refresh(&mut self) -> Result<()> {
        self.start(JobKind::Projections)
    }
    /// Start native box SSO, or the trim of stored rows for a stored source.
    /// Its completed candidate commits only if all declared inputs still match.
    /// A completed optimization starts a projection job for its new box, so the plots show the new box at once.
    pub fn optimize(&mut self) -> Result<()> {
        self.start(JobKind::Optimization)
    }
    /// Request cooperative cancellation. Running evaluator calls remain active until they return.
    pub fn cancel(&self) {
        self.worker.cancel();
    }
    /// Poll once without waiting and commit only complete results with matching producing configuration.
    /// Recoverable failures retain earlier evidence and become available through `last_error`.
    pub fn poll_jobs(&mut self) {
        let Some(answer) = self.worker.poll() else {
            return;
        };
        let mut follow_up = false;
        let commit = answer.and_then(|answer| match answer {
            JobResult::Projections(result) => {
                let count = result.projections.len();
                self.session.commit_projections(*result)?;
                let outcome = self.pending_outcome.take().unwrap_or((
                    format!("Plot completed: {count} projections ready"),
                    Severity::Normal,
                ));
                self.set_status(outcome.0, outcome.1);
                Ok(())
            }
            JobResult::Optimization(result) => {
                self.session.commit_optimization(*result)?;
                self.pending_outcome = Some((
                    "Optimization completed: samples are evidence, not a continuous-box certificate".into(),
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
                        "Optimization completed: the box holds {} valid and {} other stored rows after {} passes, complete: {}. No new design was evaluated, so a region without rows is untested.",
                        trim.result.number_valid_rows,
                        trim.result.number_other_rows,
                        trim.result.trimming_passes,
                        trim.result.trimming_complete,
                    ),
                    if incomplete || others {
                        Severity::Warning
                    } else {
                        Severity::Normal
                    },
                ));
                follow_up = true;
                self.session.commit_stored_trim(*trim)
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
        if ctx.style().visuals.dark_mode {
            ctx.set_visuals(window_visuals());
        }
        self.poll_jobs();
        self.displayed_panels = 0;
        self.displayed_samples = 0;
        self.displayed_columns = 0;
        if self.native_window && self.placed_monitor != Some(self.session.domain.config().monitor) {
            self.place_on_monitor(ctx);
        }
        if self.worker.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        let busy = self.worker.is_busy();
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.cancel();
        }
        if !busy && !ctx.wants_keyboard_input() {
            if ctx.input(|i| i.key_pressed(egui::Key::U)) {
                let answer = self.refresh();
                self.handle(answer);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::O)) {
                let answer = self.optimize();
                self.handle(answer);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::S)) {
                let answer = self.save_bundle();
                self.handle(answer);
            }
        }
        self.update_freshness(ctx);
        egui::TopBottomPanel::bottom("xray-status-row")
            .frame(egui::Frame::side_top_panel(&ctx.style()).inner_margin(6.0))
            .exact_height(STATUS_ROW_HEIGHT + 12.0)
            .show(ctx, |ui| self.status_row(ui));
        let busy = self.worker.is_busy();
        let width = ctx.input(|i| i.content_rect().width());
        let mut edits = Vec::new();
        egui::SidePanel::left("xray-tabs")
            .resizable(false)
            .exact_width((width * 0.4).max(320.0))
            .show(ctx, |ui| self.tabs(ui, busy, &mut edits));
        egui::CentralPanel::default().show(ctx, |ui| self.projection_panel(ui, &mut edits));
        self.finish_field_edit(ctx);
        let finished = std::mem::take(&mut self.fields.finished);
        for edit in finished.into_iter().chain(edits) {
            self.apply_edit(edit);
        }
    }
    /// Return whether the session shows stored observations instead of a model.
    fn is_stored(&self) -> bool {
        self.session.domain.config().sample_data.is_some()
    }
    /// Replace the status text. An error or warning also carries a prefix, so the severity stays readable without color.
    fn set_status(&mut self, text: impl Into<String>, severity: Severity) {
        let text = text.into();
        self.status = match severity {
            Severity::Normal => text,
            Severity::Warning => format!("Warning: {text}"),
            Severity::Error => format!("Error: {text}"),
        };
        self.severity = severity;
    }
    /// Compare current inputs with the inputs of the shown samples and update the notice.
    /// The comparison serializes the configuration, so it runs at most ten times per second while inputs change.
    /// A periodic comparison also observes declared collaborator inputs, which change without a domain revision.
    fn update_freshness(&mut self, ctx: &egui::Context) {
        // A declared collaborator input changes without an event, so an idle window also compares.
        ctx.request_repaint_after(Duration::from_secs_f64(FRESHNESS_IDLE_INTERVAL));
        let now = ctx.input(|i| i.time);
        let revision = self.session.domain.revision();
        let evidence = self
            .session
            .projection_result()
            .map(|result| evidence_identity(&self.session, result));
        if let Some(shown) = &self.freshness {
            let same = shown.revision == revision && shown.evidence == evidence;
            let age = now - shown.time;
            if (same && age < FRESHNESS_IDLE_INTERVAL) || (!same && age < FRESHNESS_INTERVAL) {
                if !same {
                    ctx.request_repaint_after(Duration::from_secs_f64(FRESHNESS_INTERVAL));
                }
                return;
            }
        }
        let status = self.session.projections_configuration_status();
        let (text, changed) = match status {
            Err(error) => (format!("Inputs cannot be compared: {error}"), true),
            Ok(status) if !status.producing_inputs_available => {
                ("No samples are shown.".to_owned(), false)
            }
            Ok(status) if status.inputs_changed => {
                let action = if self.is_stored() {
                    "select and label the stored rows"
                } else {
                    "evaluate them"
                };
                (
                    format!(
                        "Inputs changed since the last plot update. Press Update Plot to {action}."
                    ),
                    true,
                )
            }
            Ok(status) if status.provenance_verifiable => {
                ("Inputs unchanged since the last plot update.".to_owned(), false)
            }
            Ok(_) => (
                "Inputs unchanged since the last plot update. Changes inside the model cannot be checked."
                    .to_owned(),
                false,
            ),
        };
        self.freshness = Some(Freshness {
            revision,
            evidence,
            time: now,
            text,
            changed,
        });
    }
    /// Draw the status field, the commands, the notice about input changes, and the sample count.
    /// The status field is the only outcome signal, so the window opens no dialog that waits for a click.
    fn status_row(&mut self, ui: &mut egui::Ui) {
        let busy = self.worker.is_busy();
        let mut progress = None;
        if let Ok(Some(job)) = self.worker.progress() {
            progress = Some(format!(
                "{}: {} rows, {} pairs, {} iterations, {:.1} s",
                self.status,
                job.evaluated_rows,
                job.completed_pairs,
                job.completed_iterations,
                job.elapsed_seconds
            ));
        }
        // Each control receives its own rectangle over the full row height. An automatic row layout
        // centers each control in the height used so far, so the controls can leave the panel.
        let area = ui.available_rect_before_wrap();
        let spacing = ui.spacing().item_spacing.x;
        let mut left = area.left();
        let mut next_slot = |width: f32| {
            let slot = Rect::from_x_y_ranges(left..=left + width, area.y_range());
            left += width + spacing;
            slot
        };
        let status_slot = next_slot((area.width() * 0.3).max(120.0));
        let update_slot = next_slot(170.0);
        let optimize_slot = next_slot(170.0);
        let cancel_slot = next_slot(80.0);
        let count_slot = Rect::from_x_y_ranges(
            (area.right() - SAMPLE_COUNT_WIDTH)..=area.right(),
            area.y_range(),
        );
        let notice_slot = Rect::from_x_y_ranges(
            left..=(count_slot.left() - spacing).max(left + 1.0),
            area.y_range(),
        );
        self.status_row_rects = vec![status_slot, update_slot, optimize_slot, cancel_slot];

        let shown = progress.unwrap_or_else(|| self.status.clone());
        let color = match self.severity {
            Severity::Normal => ui.visuals().text_color(),
            Severity::Warning => WARNING_COLOR,
            Severity::Error => ERROR_COLOR,
        };
        ui.scope_builder(egui::UiBuilder::new().max_rect(status_slot), |ui| {
            egui::Frame::group(ui.style())
                .inner_margin(4.0)
                .show(ui, |ui| {
                    let inner = status_slot.size() - Vec2::splat(10.0);
                    ui.set_min_size(inner);
                    ui.set_max_size(inner);
                    egui::ScrollArea::vertical()
                        .id_salt("xray-status")
                        .min_scrolled_height(inner.y)
                        .max_height(inner.y)
                        .auto_shrink(false)
                        .show(ui, |ui| {
                            let mut text = shown.as_str();
                            ui.add(
                                egui::TextEdit::multiline(&mut text)
                                    .frame(false)
                                    .text_color(color)
                                    .desired_rows(1)
                                    .desired_width(inner.x - 6.0),
                            );
                        });
                });
        });
        ui.add_enabled_ui(!busy, |ui| {
            if ui
                .put(update_slot, egui::Button::new("Update Plot"))
                .clicked()
            {
                let answer = self.refresh();
                self.handle(answer);
            }
            if ui
                .put(optimize_slot, egui::Button::new("Optimize"))
                .clicked()
            {
                let answer = self.optimize();
                self.handle(answer);
            }
        });
        let cancel = ui.add_enabled_ui(busy, |ui| {
            ui.put(cancel_slot, egui::Button::new("Cancel"))
                .on_hover_text("Request that the running background job stops.")
        });
        if cancel.inner.clicked() {
            self.cancel();
            self.set_status(
                "Cancellation requested; waiting for the next cooperative check",
                Severity::Normal,
            );
        }
        let (text, changed) = self
            .freshness
            .as_ref()
            .map_or(("", false), |x| (x.text.as_str(), x.changed));
        let mut notice = egui::RichText::new(text).strong();
        if changed {
            notice = notice.color(WARNING_COLOR);
        }
        let notice_builder = egui::UiBuilder::new()
            .max_rect(notice_slot)
            .layout(egui::Layout::left_to_right(Align::Center).with_main_wrap(false));
        ui.scope_builder(notice_builder, |ui| {
            ui.add(egui::Label::new(notice).wrap());
        });
        let count_builder = egui::UiBuilder::new()
            .max_rect(count_slot)
            .layout(egui::Layout::right_to_left(Align::Center));
        ui.scope_builder(count_builder, |ui| self.sample_count(ui, busy));
        ui.advance_cursor_after_rect(area);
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
            && !ctx.input(|i| i.key_pressed(egui::Key::Escape))
        {
            self.fields
                .finished
                .push(pending.target.with_text(pending.text));
        }
    }
    /// Draw the editable samples per projection, or the read-only row count of stored data, from the right.
    fn sample_count(&mut self, ui: &mut egui::Ui, busy: bool) {
        let config = self.session.domain.config();
        if let Some(data) = &config.sample_data {
            ui.label(egui::RichText::new(format!("Data points: {}", data.number_rows())).strong());
            return;
        }
        let shown = config.samples_per_pair.to_string();
        ui.add_enabled_ui(!busy, |ui| {
            number_field(
                ui,
                &mut self.fields,
                Edit::Samples(String::new()),
                &shown,
                56.0,
                None,
                "Set the samples of each projection.",
            );
        });
        ui.label(egui::RichText::new("Points per Figure:").strong());
    }
    /// Draw the tab selector and the current tab.
    fn tabs(&mut self, ui: &mut egui::Ui, busy: bool, edits: &mut Vec<Edit>) {
        let shows_parameters =
            !self.is_stored() && !self.session.domain.config().parameters.is_empty();
        if !shows_parameters && self.tab == Tab::SystemParameters {
            self.tab = Tab::DesignVariable;
        }
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.tab, Tab::DesignVariable, "Design Variable");
            if shows_parameters {
                ui.selectable_value(&mut self.tab, Tab::SystemParameters, "System Parameters");
            }
            ui.selectable_value(
                &mut self.tab,
                Tab::QuantitiesOfInterest,
                "Quantities of Interest",
            );
            ui.selectable_value(&mut self.tab, Tab::ValuesFromPlot, "Values from Plot");
            ui.selectable_value(&mut self.tab, Tab::PostProcessing, "PostProcessing");
            ui.selectable_value(&mut self.tab, Tab::Settings, "Settings");
        });
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                ui.add_enabled_ui(!busy, |ui| match self.tab {
                    Tab::DesignVariable => self.design_tab(ui, edits),
                    Tab::SystemParameters => self.parameter_tab(ui),
                    Tab::QuantitiesOfInterest => self.quantity_tab(ui, edits),
                    Tab::ValuesFromPlot => self.values_tab(ui),
                    Tab::PostProcessing => self.postprocessing_tab(ui),
                    Tab::Settings => self.settings_tab(ui),
                });
            });
    }
    /// Draw one panel per design variable: four bound fields and one range slider.
    /// From left to right, the fields are space lower, box lower, box upper, and space upper. Red text
    /// marks the design-space bounds. The slider track spans the design space, so it does not change
    /// when a handle moves.
    fn design_tab(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        let variables = self.session.domain.config().variables.clone();
        self.slider_rects.clear();
        self.slider_handles.clear();
        for (i, v) in variables.iter().enumerate() {
            let description = if v.description.is_empty() {
                String::new()
            } else {
                format!("{}\n", v.description)
            };
            panel(ui, &v.label(), |ui| {
                let spacing = ui.spacing().item_spacing.x;
                let width = (ui.available_width() - 3.0 * spacing) / 4.0;
                ui.horizontal(|ui| {
                    let fields = [
                        (false, false, v.lower, "Set the lowest explored value. Plot pairs span the design space."),
                        (true, false, v.box_lower, "Set the lowest solution-box value. Other plot coordinates are sampled within this box."),
                        (true, true, v.box_upper, "Set the highest solution-box value. Other plot coordinates are sampled within this box."),
                        (false, true, v.upper, "Set the highest explored value. Plot pairs span the design space."),
                    ];
                    for (is_box, upper, value, role) in fields {
                        let (variable, text) = (i, String::new());
                        number_field(
                            ui,
                            &mut self.fields,
                            if is_box {
                                Edit::BoxBound { variable, upper, text }
                            } else {
                                Edit::SpaceBound { variable, upper, text }
                            },
                            &exact_text(value),
                            width,
                            (!is_box).then_some(Color32::RED),
                            &format!("{description}{role}"),
                        );
                    }
                });
                let (rect, handles, moved) = range_slider(
                    ui,
                    i,
                    [v.lower, v.upper],
                    [v.box_lower, v.box_upper],
                    &mut self.active_handle,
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
    /// Draw one row per constant parameter: label, value, and description.
    fn parameter_tab(&mut self, ui: &mut egui::Ui) {
        let parameters = self.session.domain.config().parameters.clone();
        panel(ui, "Constant Design Parameters", |ui| {
            egui::Grid::new("xray-parameters")
                .num_columns(3)
                .show(ui, |ui| {
                    for (i, p) in parameters.iter().enumerate() {
                        ui.label(format!("{} :", with_unit(&p.name, &p.unit)));
                        number_field(
                            ui,
                            &mut self.fields,
                            Edit::Parameter {
                                parameter: i,
                                text: String::new(),
                            },
                            &exact_text(p.value),
                            110.0,
                            None,
                            "Set the constant value that every model call receives.",
                        );
                        ui.label(&p.description);
                        ui.end_row();
                    }
                });
        });
    }
    /// Draw one panel per quantity: active checkbox, lower and upper limit, and violation color.
    /// Physical feasibility quantities follow without a checkbox, because they always stay active.
    fn quantity_tab(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        let config = self.session.domain.config();
        let groups = [
            (false, config.quantities.clone()),
            (true, config.physical_quantities.clone()),
        ];
        for (physical, quantities) in groups {
            if physical && !quantities.is_empty() {
                ui.label(egui::RichText::new("Physical feasibility requirements").strong());
            }
            for (i, q) in quantities.iter().enumerate() {
                let title = with_unit(&q.display_name, &q.unit);
                let description = if q.description.is_empty() {
                    String::new()
                } else {
                    format!("{}\n", q.description)
                };
                panel(ui, &title, |ui| {
                    let width = ((ui.available_width() - 120.0) / 2.0).max(60.0);
                    egui::Grid::new(("xray-quantity", physical, i))
                        .num_columns(4)
                        .show(ui, |ui| {
                            ui.label("Active");
                            ui.vertical_centered(|ui| ui.label("Lower Bound"));
                            ui.vertical_centered(|ui| ui.label("Upper Bound"));
                            ui.label("Colour");
                            ui.end_row();
                            if physical {
                                ui.label("");
                            } else {
                                let mut active = q.active;
                                let response = ui.checkbox(&mut active, "").on_hover_text(format!(
                                    "{description}Apply this declared requirement. Physical feasibility requirements and model rejection (+Inf deficit) stay active."
                                ));
                                if response.changed() {
                                    edits.push(Edit::Active { quantity: i, active });
                                }
                            }
                            for (upper, value, extreme) in
                                [(false, q.lower, "lowest"), (true, q.upper, "highest")]
                            {
                                number_field(
                                    ui,
                                    &mut self.fields,
                                    Edit::Limit {
                                        physical,
                                        quantity: i,
                                        upper,
                                        text: String::new(),
                                    },
                                    &exact_text(value),
                                    width,
                                    None,
                                    &format!(
                                        "{description}Set the {extreme} accepted value. `Inf` and `-Inf` leave this side unbounded."
                                    ),
                                );
                            }
                            let mut color = q.violation_color;
                            let response = ui.color_edit_button_srgb(&mut color).on_hover_text(format!(
                                "{description}Choose the display color for violation of this requirement. This color does not change which designs are good."
                            ));
                            if response.changed() {
                                edits.push(Edit::Color {
                                    physical,
                                    quantity: i,
                                    color,
                                });
                            }
                            ui.end_row();
                        });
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
    /// Draw read-only fields for the values of the selected sample. The user can copy their text.
    fn values_tab(&mut self, ui: &mut egui::Ui) {
        panel(ui, "Selected Values from Plot", |ui| {
            let width = (ui.available_width() - 170.0).max(120.0);
            egui::Grid::new("xray-values")
                .num_columns(2)
                .show(ui, |ui| {
                    for (label, value) in self.selected_rows() {
                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            ui.label(label);
                        });
                        let mut text = value.as_str();
                        ui.add(egui::TextEdit::singleline(&mut text).desired_width(width));
                        ui.end_row();
                    }
                });
        });
    }
    /// Draw the save path, the save and discard commands, and the configuration and diagnostic files.
    fn postprocessing_tab(&mut self, ui: &mut egui::Ui) {
        panel(ui, "", |ui| {
            ui.horizontal(|ui| {
                ui.label("Save Path:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.save_root)
                        .desired_width(f32::INFINITY)
                        .min_size(Vec2::new(0.0, FIELD_HEIGHT)),
                )
                .on_hover_text("Set the parent folder of saved results.");
            });
        });
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.session.projections_current(),
                    egui::Button::new("Save Figure and Data"),
                )
                .on_hover_text("Write the figures, the results table, and the session to a new folder.")
                .clicked()
            {
                let answer = self.save_bundle();
                self.handle(answer);
            }
            if ui
                .button("Discard Optimization Result")
                .on_hover_text("Remove the optimization result and its input record. A later save then holds no optimization result. The box, the samples, and their evaluation stay.")
                .clicked()
            {
                if self.session.optimization_result().is_some() {
                    self.session.discard_optimization();
                    self.set_status(
                        "Optimization result discarded: current box and projections preserved",
                        Severity::Normal,
                    );
                } else {
                    self.set_status(
                        "Nothing discarded: no optimization result is stored",
                        Severity::Warning,
                    );
                }
            }
        });
        ui.add_space(8.0);
        panel(ui, "Configuration Files", |ui| {
            ui.label("Workbook or session JSON path");
            ui.text_edit_singleline(&mut self.input_path);
            ui.horizontal(|ui| {
                if ui.button("Open configuration / session").clicked() {
                    let answer = self.open_input();
                    self.handle(answer);
                }
                if ui.button("Save configuration workbook").clicked() {
                    let answer = crate::workbook::write_xray_workbook(
                        &self.input_path,
                        self.session.domain.config(),
                        &Default::default(),
                    );
                    self.handle(answer);
                }
            });
            ui.small("Rust models must be compiled and registered. A workbook supplies data, not executable model code.");
        });
        if let Some(result) = self.session.optimization_result() {
            let text = format!(
                "{:?}; {} rows; {} iterations; {:.3} s. Its inputs are {}.",
                result.termination_reason,
                result.evaluated_rows,
                result.n_iterations,
                result.elapsed_seconds,
                if self.session.optimization_current() {
                    "current"
                } else {
                    "historical"
                }
            );
            let diagnostics_available = result.diagnostics.is_some();
            panel(ui, "Optimization Result", |ui| {
                ui.label(text);
                ui.label("New optimization diagnostic archive");
                ui.text_edit_singleline(&mut self.diagnostic_path);
                if ui
                    .add_enabled(
                        diagnostics_available,
                        egui::Button::new("Save retained optimization diagnostics"),
                    )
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
                ui.small("Exact arrays preserve unavailable fields. The archive contains no executable evaluator or continuation state.");
            });
        }
    }
    /// Draw the native run options: model, sampler, pairs, layout, and optimization work.
    /// These fields stay unchanged until Apply, which validates them together.
    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        ui.label("These settings stay unchanged until Apply. Invalid settings leave the live configuration unchanged.");
        let stored = self.is_stored();
        if !stored {
            self.model_and_sampler_fields(ui);
        }
        self.layout_fields(ui);
        self.pair_fields(ui);
        if !stored {
            self.optimization_fields(ui);
            ui.horizontal(|ui| {
                ui.label("Cooperative job deadline [s]");
                let seconds = &mut self.draft.limits.maximum_wall_time_seconds;
                ui.add(egui::DragValue::new(seconds).range(0.001..=86400.0));
            });
        }
        if ui.button("Apply").clicked() {
            let answer = self.apply_settings();
            match answer {
                Ok(()) => self.set_status(
                    "Settings applied. Press Update Plot if they change the samples.",
                    Severity::Normal,
                ),
                Err(error) => self.record_error(error),
            }
        }
    }
    /// Draw the monitor and column fields.
    fn layout_fields(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("One-based monitor");
            ui.add(egui::DragValue::new(&mut self.draft.monitor).range(1..=128));
            ui.label("Maximum plots per row");
            let columns = &mut self.draft.maximum_number_of_plots_per_row;
            ui.add(egui::DragValue::new(columns).range(1..=16));
        });
    }
    /// Draw the batch size, sampler, and registered model fields of a model source.
    fn model_and_sampler_fields(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Batch size");
            let batch = &mut self.draft.batch_size;
            ui.add(egui::DragValue::new(batch).range(1..=1_000_000));
        });
        ui.horizontal(|ui| {
            ui.label("Projection sampling policy");
            egui::ComboBox::from_id_salt("projection-sampling")
                .selected_text(&self.draft.projection_sampling.id)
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
        });
        ui.label("Sampler numerical options (JSON object)");
        ui.text_edit_multiline(&mut self.sampling_options);
        ui.horizontal(|ui| {
            ui.label("Registered Rust model");
            egui::ComboBox::from_id_salt("model")
                .selected_text(&self.draft.evaluator_id)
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
        });
    }
    /// Draw the list of projection pairs with remove buttons and an add-pair control.
    /// The projection tiles come from the retained samples, so a changed pair appears after Update Plot.
    fn pair_fields(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("Projection pairs", |ui| {
            let names: Vec<String> = self
                .session
                .domain
                .config()
                .variables
                .iter()
                .map(|v| v.name.clone())
                .collect();
            let mut remove = None;
            for (i, pair) in self.draft.desired_pairs.iter().enumerate() {
                ui.horizontal(|ui| {
                    let name = |index: usize| names.get(index).map_or("?", String::as_str);
                    ui.label(format!("{} × {}", name(pair[0]), name(pair[1])));
                    if ui.small_button("Remove").clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = remove {
                self.draft.desired_pairs.remove(i);
            }
            ui.horizontal(|ui| {
                for c in 0..2 {
                    let last = names.len() - 1;
                    egui::ComboBox::from_id_salt(("pair", c))
                        .selected_text(&names[self.add_pair[c].min(last)])
                        .show_ui(ui, |ui| {
                            for (i, name) in names.iter().enumerate() {
                                ui.selectable_value(&mut self.add_pair[c], i, name);
                            }
                        });
                }
                if ui.button("Add pair").clicked() {
                    self.draft.desired_pairs.push(self.add_pair);
                }
            });
        });
    }
    /// Draw the optimization work and diagnostic fields. An edit stores explicit options in the draft.
    fn optimization_fields(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("SSO work and diagnostics", |ui| {
            ui.label("Default full trimming examines more candidate boxes. Smaller limits can reduce solution quality.");
            let mut options = self.draft.effective_optimization_options();
            let mut changed = false;
            ui.horizontal(|ui| {
                ui.label("Samples per iteration");
                let samples = &mut options.number_samples;
                changed |= ui
                    .add(egui::DragValue::new(samples).range(1..=1_000_000))
                    .changed();
            });
            changed |= ui
                .checkbox(&mut options.retain_history, "Retain iteration diagnostics")
                .changed();
            changed |= ui
                .checkbox(
                    &mut options.save_evaluated_samples,
                    "Retain sampled designs in native diagnostics",
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut options.save_evaluation,
                    "Retain deficit matrices in native diagnostics",
                )
                .changed();
            if changed {
                self.draft.optimization_options = Some(options);
            }
        });
    }
    /// Copy the settings of the draft onto the live configuration and install the validated result.
    /// Bounds, limits, and colors stay live, so a field edit after opening the tab is not lost.
    fn apply_settings(&mut self) -> Result<()> {
        let mut config = self.session.domain.config().clone();
        config.monitor = self.draft.monitor;
        config.maximum_number_of_plots_per_row = self.draft.maximum_number_of_plots_per_row;
        config.desired_pairs = self.draft.desired_pairs.clone();
        if !self.is_stored() {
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
    /// A rejected edit leaves the domain unchanged and reports `Invalid Input` in the status field.
    /// An edit during a job changes nothing, because the job evaluates a copy of the earlier inputs.
    pub fn apply_edit(&mut self, edit: Edit) {
        if self.worker.is_busy() {
            return;
        }
        if let Err(error) = self.install_edit(edit) {
            self.last_error = Some(error.to_string());
            self.set_status(format!("Invalid Input: {error}"), Severity::Error);
        }
        self.freshness = None;
    }
    /// Validate one edit and install the changed configuration.
    fn install_edit(&mut self, edit: Edit) -> Result<()> {
        let mut config = self.session.domain.config().clone();
        let mut adjusted = None;
        let changed = match edit {
            Edit::BoxBound {
                variable,
                upper,
                text,
            } => {
                let value = parse_finite(&text, "solution-box bound")?;
                let v = record_at(&mut config.variables, variable, "design variable")?;
                let allowed = if upper {
                    [v.box_lower, v.upper]
                } else {
                    [v.lower, v.box_upper]
                };
                let clipped = value.clamp(allowed[0], allowed[1]);
                if clipped != value {
                    adjusted = Some(format!(
                        "Input adjusted: box bound {} lies outside [{}, {}]. Using {}.",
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
                let value = parse_finite(&text, "design-space bound")?;
                let v = record_at(&mut config.variables, variable, "design variable")?;
                let lower_bound = if upper { v.lower } else { value };
                let upper_bound = if upper { value } else { v.upper };
                if lower_bound >= upper_bound {
                    return Err(XRayError::InvalidInput(format!(
                        "design-space bound {text} would leave no interval"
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
                let value = parse_finite(&text, "parameter")?;
                let p = record_at(&mut config.parameters, parameter, "parameter")?;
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
                let value = designopt_io::csv::parse_optional_number(&text)?.ok_or_else(|| {
                    XRayError::InvalidInput(
                        "quantity limits require a number or signed infinity".into(),
                    )
                })?;
                let group = if physical {
                    &mut config.physical_quantities
                } else {
                    &mut config.quantities
                };
                let q = record_at(group, quantity, "quantity")?;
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
                let count = text.trim().parse::<usize>().map_err(|_| {
                    XRayError::InvalidInput(format!(
                        "points per figure must be a positive integer, not {text}"
                    ))
                })?;
                let changed = config.samples_per_pair != count;
                config.samples_per_pair = count;
                changed
            }
        };
        if changed {
            self.session.domain.replace_config(config)?;
        }
        if let Some(text) = adjusted {
            self.set_status(text, Severity::Warning);
        }
        Ok(())
    }
    /// Render and tessellate one offscreen frame. No window, graphics context, or operating-system figure is created.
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
                self.install_edit(edit)?;
            }
        }
        self.registry.bind_domain(&mut self.session.domain)?;
        let child_seed = self
            .seed
            .wrapping_add(self.sequence.wrapping_mul(0x9e3779b97f4a7c15));
        self.worker
            .start(kind, &self.session.domain, &self.registry, child_seed)?;
        self.sequence = self.sequence.wrapping_add(1);
        self.last_error = None;
        let text = match kind {
            JobKind::Projections => "Updating projections",
            JobKind::Optimization => "Optimizing",
        };
        self.set_status(text, Severity::Normal);
        Ok(())
    }
    /// Store a recoverable failure without erasing retained numerical evidence.
    fn record_error(&mut self, error: XRayError) {
        self.last_error = Some(error.to_string());
        self.set_status(error.to_string(), Severity::Error);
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
    fn save_bundle(&mut self) -> Result<()> {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |x| x.as_millis());
        let root = Path::new(&self.save_root);
        std::fs::create_dir_all(root).map_err(|error| {
            XRayError::InvalidInput(format!("cannot create {}: {error}", root.display()))
        })?;
        let folder = root.join(format!("XRay-{suffix}"));
        let files = self.session.export_bundle(&folder)?;
        self.set_status(
            format!(
                "Save completed: {} files in {}",
                files.len(),
                folder.display()
            ),
            Severity::Normal,
        );
        Ok(())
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
            let data = designopt_io::workbook::read_xlsx(&path, &Default::default())?;
            let evaluator_id = if crate::workbook::has_stored_samples(&data) {
                ""
            } else {
                config.evaluator_id.as_str()
            };
            let loaded = crate::workbook::read_xray_workbook(
                &path,
                evaluator_id,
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
        self.legend = None;
        self.set_status(
            "Loaded native configuration. Press Update Plot to evaluate it.",
            Severity::Normal,
        );
        Ok(())
    }
    /// Draw the Solution Space panel: square projection tiles and one legend tile on a white ground.
    /// A press selects a sample on the Values from Plot tab, and otherwise drags a bound line.
    fn projection_panel(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        ui.label("Solution Space");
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
        let tiles = result.projections.len() + 1;
        let available = ui.available_width();
        let columns =
            projection_column_count(available, live.maximum_number_of_plots_per_row, tiles)
                .unwrap_or(1);
        self.displayed_columns = columns;
        let tile = (available / columns as f32).floor();
        let rows = tiles.div_ceil(columns);
        let pixels_per_point = ui.ctx().pixels_per_point();
        let identity = evidence_identity(&self.session, result);
        let colors: Vec<[u8; 3]> = display
            .quantities
            .iter()
            .map(|q| q.violation_color)
            .collect();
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
        let texts: Vec<String> = display
            .quantities
            .iter()
            .map(|q| q.violation_text.clone())
            .collect();
        if self.legend.as_ref().is_none_or(|legend| {
            legend.evidence != identity || legend.colors != colors || legend.texts != texts
        }) {
            self.legend = Some(LegendCache {
                evidence: identity,
                colors: colors.clone(),
                texts,
                entries: legend_entries(result, &display, rejected_label),
            });
        }
        self.panel_caches
            .resize_with(result.projections.len(), || None);
        self.plot_rects.clear();
        let mut selection = None;
        let mut warned = false;
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                let height = (rows as f32 * tile).max(ui.available_height());
                let (area, _) =
                    ui.allocate_exact_size(Vec2::new(available, height), Sense::hover());
                let painter = ui.painter_at(area);
                painter.rect_filled(area, 0.0, Color32::WHITE);
                for (i, p) in result.projections.iter().enumerate() {
                    self.displayed_panels += 1;
                    self.displayed_samples += p.samples.nrows();
                    let tile_rect = tile_rect(area, i, columns, tile);
                    let plot = plot_rect(tile_rect);
                    self.plot_rects.push(plot);
                    let [a, b] = p.pair;
                    let producing = &result.configuration.variables;
                    let key = PanelKey {
                        evidence: identity,
                        size: [plot.width().to_bits(), plot.height().to_bits()],
                        pixels_per_point: pixels_per_point.to_bits(),
                        colors: colors.clone(),
                    };
                    let cache = &mut self.panel_caches[i];
                    if cache.as_ref().is_none_or(|c| c.key != key) {
                        *cache = Some(PanelCache {
                            key,
                            origin: plot.min,
                            mesh: Arc::new(panel_mesh(p, &display, plot, pixels_per_point)),
                        });
                    }
                    let cached = cache.as_mut().expect("cache was just filled");
                    if cached.origin != plot.min {
                        Arc::make_mut(&mut cached.mesh).translate(plot.min - cached.origin);
                        cached.origin = plot.min;
                    }
                    painter
                        .with_clip_rect(plot.expand(1.0).intersect(painter.clip_rect()))
                        .add(Shape::Mesh(cached.mesh.clone()));
                    draw_axes(
                        &painter,
                        plot,
                        &display.variables[a],
                        &display.variables[b],
                        &producing[a],
                        &producing[b],
                    );
                    if stored {
                        painter.text(
                            Pos2::new(plot.center().x, plot.top() - 4.0),
                            egui::Align2::CENTER_BOTTOM,
                            point_count_text(p.samples.nrows()),
                            FontId::proportional(12.0),
                            Color32::BLACK,
                        );
                    }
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
                    let stroke = Stroke::new(1.2_f32, BOUND_LINE_COLOR);
                    let clipped = painter.with_clip_rect(plot.intersect(painter.clip_rect()));
                    for x in &lines[0..2] {
                        clipped.add(Shape::dashed_line(
                            &[Pos2::new(*x, plot.top()), Pos2::new(*x, plot.bottom())],
                            stroke,
                            6.0,
                            4.0,
                        ));
                    }
                    for y in &lines[2..4] {
                        clipped.add(Shape::dashed_line(
                            &[Pos2::new(plot.left(), *y), Pos2::new(plot.right(), *y)],
                            stroke,
                            6.0,
                            4.0,
                        ));
                    }
                    if busy {
                        continue;
                    }
                    let response = ui.interact(
                        plot.expand(GRAB_DISTANCE),
                        ui.id().with(("xray-plot", i)),
                        Sense::click_and_drag(),
                    );
                    let near_bound = |position: Pos2| {
                        [
                            (a, false, (position.x - lines[0]).abs()),
                            (a, true, (position.x - lines[1]).abs()),
                            (b, false, (position.y - lines[2]).abs()),
                            (b, true, (position.y - lines[3]).abs()),
                        ]
                        .into_iter()
                        .filter(|item| item.2 <= GRAB_DISTANCE)
                        .min_by(|left, right| left.2.total_cmp(&right.2))
                        .map(|(coordinate, upper, _)| DragFace {
                            projection: i,
                            coordinate,
                            upper,
                        })
                    };
                    if selecting {
                        if response.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                        }
                        if response.clicked()
                            && let Some(position) = response.interact_pointer_pos()
                        {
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
                        }
                        continue;
                    }
                    if !geometry_matches {
                        continue;
                    }
                    if let Some(position) = response.hover_pos()
                        && let Some(face) = near_bound(position)
                    {
                        ui.ctx().set_cursor_icon(
                            if face.coordinate == a
                                && (position.x - lines[usize::from(face.upper)]).abs()
                                    <= GRAB_DISTANCE
                            {
                                egui::CursorIcon::ResizeHorizontal
                            } else {
                                egui::CursorIcon::ResizeVertical
                            },
                        );
                    }
                    if response.drag_started() {
                        let origin = ui.input(|input| input.pointer.press_origin());
                        self.active_face = origin.and_then(near_bound);
                    }
                    if response.dragged()
                        && let Some(face) = self.active_face.filter(|f| f.projection == i)
                        && let Some(position) = response.interact_pointer_pos()
                    {
                        let (screen, low, high) = if face.coordinate == a {
                            (position.x, plot.left(), plot.right())
                        } else {
                            (position.y, plot.bottom(), plot.top())
                        };
                        let value = screen_to_data(screen, &producing[face.coordinate], low, high);
                        let v = &overlay[face.coordinate];
                        let [lower, upper] = move_range_handle(
                            [v.lower, v.upper],
                            [v.box_lower, v.box_upper],
                            face.upper,
                            value,
                        );
                        edits.push(Edit::BoxInterval {
                            variable: face.coordinate,
                            lower,
                            upper,
                        });
                    }
                    if response.drag_stopped() {
                        self.active_face = None;
                    }
                }
                let legend = tile_rect(area, result.projections.len(), columns, tile);
                if let Some(cached) = &self.legend {
                    draw_legend(&painter, plot_rect(legend), &cached.entries);
                }
            });
        if warned {
            self.set_status(
                "Selection unavailable: the shown samples do not describe the current inputs. Press Update Plot first.",
                Severity::Warning,
            );
        }
        if let Some((i, x, y)) = selection {
            let answer = self.session.select_nearest(i, x, y).map(|_| ());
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

/// Open the native desktop application and start initial projection work when no current evidence is present.
/// Call this only from an interactive main thread. Automated qualification uses `XRayApp::render_headless` instead.
pub fn run_native(session: XRaySession, registry: EvaluatorRegistry, seed: u64) -> Result<()> {
    let mut app = XRayApp::new(session, registry, seed);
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

/// Return the light colors of the window, which match the white projection tiles.
/// Text fields and buttons carry a visible border, so an editable field reads as editable.
fn window_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::light();
    let border = Stroke::new(1.0_f32, Color32::from_gray(170));
    visuals.override_text_color = Some(Color32::from_gray(20));
    visuals.panel_fill = Color32::from_gray(240);
    visuals.extreme_bg_color = Color32::WHITE;
    visuals.widgets.inactive.bg_stroke = border;
    visuals.widgets.inactive.weak_bg_fill = Color32::from_gray(232);
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals
}

/// Return one record of a group, or an error for an index outside the group.
fn record_at<'a, T>(records: &'a mut [T], index: usize, name: &str) -> Result<&'a mut T> {
    records
        .get_mut(index)
        .ok_or_else(|| XRayError::InvalidInput(format!("{name} index {index} does not exist")))
}

/// Parse a finite number from a text field. NaN and infinity are rejected.
fn parse_finite(text: &str, name: &str) -> Result<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            XRayError::InvalidInput(format!("{name} must be a finite number, not {text}"))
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

/// Return the text that counts the points of one stored plot, with a singular form for one point.
fn point_count_text(count: usize) -> String {
    format!("{count} {}", if count == 1 { "point" } else { "points" })
}

/// Draw one titled group of controls. An empty title draws only the frame.
fn panel(ui: &mut egui::Ui, title: &str, contents: impl FnOnce(&mut egui::Ui)) {
    if !title.is_empty() {
        ui.label(title);
    }
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        contents(ui);
    });
    ui.add_space(4.0);
}

/// Draw one centered numeric field that becomes `target` with its text when the user finishes it.
/// Only the focused field holds unfinished text, so every other field always shows the accepted value.
/// A field that takes the focus from another field finishes that field, because the other field can
/// draw earlier in the same frame. `XRayApp::finish_field_edit` handles every other loss of focus.
fn number_field(
    ui: &mut egui::Ui,
    fields: &mut FieldEdits,
    target: Edit,
    shown: &str,
    width: f32,
    color: Option<Color32>,
    tooltip: &str,
) -> egui::Response {
    let id = Id::new(("xray-field", format!("{target:?}")));
    let mut text = match &fields.pending {
        Some(pending) if pending.id == id => pending.text.clone(),
        _ => shown.to_owned(),
    };
    let mut field = egui::TextEdit::singleline(&mut text)
        .id(id)
        .margin(FIELD_MARGIN)
        .desired_width((width - 2.0 * f32::from(FIELD_MARGIN)).max(1.0))
        .horizontal_align(Align::Center)
        .vertical_align(Align::Center)
        .min_size(Vec2::new(width, FIELD_HEIGHT));
    if let Some(color) = color {
        field = field.text_color(color);
    }
    let response = ui.add(field).on_hover_text(tooltip);
    match &mut fields.pending {
        // Typed text and Enter can arrive in one frame, so the text is kept also without the focus.
        Some(pending) if pending.id == id => pending.text.clone_from(&text),
        _ => {}
    }
    if response.has_focus() {
        if let Some(previous) = fields.pending.take_if(|pending| pending.id != id)
            && !ui.input(|i| i.key_pressed(egui::Key::Escape))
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
fn range_slider(
    ui: &mut egui::Ui,
    variable: usize,
    limits: [f64; 2],
    values: [f64; 2],
    active: &mut Option<(usize, bool)>,
) -> (Rect, [f32; 2], Option<[f64; 2]>) {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 40.0), Sense::click_and_drag());
    let left = rect.left() + SLIDER_MARGIN;
    let right = (rect.right() - SLIDER_MARGIN).max(left + 1.0);
    let positions = [
        track_position(values[0], limits, left, right),
        track_position(values[1], limits, left, right),
    ];
    let mut moved = None;
    if response.drag_started() || response.clicked() {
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
    if (response.dragged() || response.clicked())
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
    painter.rect_filled(track, 2.0, Color32::from_gray(238));
    painter.rect_stroke(
        track,
        2.0,
        Stroke::new(1.0_f32, Color32::from_gray(150)),
        egui::StrokeKind::Middle,
    );
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(positions[0], track.top()),
            Pos2::new(positions[1], track.bottom()),
        ),
        0.0,
        Color32::from_gray(if enabled { 150 } else { 205 }),
    );
    let text_color = if enabled {
        Color32::from_gray(30)
    } else {
        Color32::from_gray(150)
    };
    let maximum_ticks = (((right - left) / 62.0) as usize).max(1);
    let (ticks, _) = tick_values(limits[0], limits[1], maximum_ticks);
    for tick in ticks {
        let x = track_position(tick, limits, left, right);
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
            short_number(tick),
            FontId::proportional(11.0),
            text_color,
        );
    }
    for x in positions {
        let handle = Rect::from_center_size(Pos2::new(x, track.center().y), Vec2::new(10.0, 15.0));
        painter.rect_filled(handle, 2.0, Color32::from_gray(250));
        painter.rect_stroke(
            handle,
            2.0,
            Stroke::new(1.0_f32, Color32::from_gray(90)),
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
fn plot_rect(tile: Rect) -> Rect {
    let horizontal = tile.width() - MARGIN_LEFT - MARGIN_RIGHT;
    let vertical = tile.height() - MARGIN_BOTTOM - MARGIN_TOP;
    let side = horizontal.min(vertical).max(10.0);
    Rect::from_min_size(
        tile.min
            + Vec2::new(
                MARGIN_LEFT + (horizontal - side) / 2.0,
                MARGIN_TOP + (vertical - side) / 2.0,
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

/// Convert the samples and evidence lines of one projection to triangles once.
/// The black dashed lines and the solid black box show the box of these samples. They stay when the
/// user moves a blue line, so a difference between them shows that the samples no longer describe
/// the current box.
fn panel_mesh(p: &Projection, config: &XRayConfig, plot: Rect, pixels_per_point: f32) -> Mesh {
    let [a, b] = p.pair;
    let (x_variable, y_variable) = (&config.variables[a], &config.variables[b]);
    let mut shapes = Vec::with_capacity(p.samples.nrows() * 2 + 32);
    for layer in SampleLayer::DRAWING_ORDER {
        let marker = match layer {
            SampleLayer::Infeasible => Marker::Ring,
            SampleLayer::Valid => Marker::Dot,
            SampleLayer::Violated | SampleLayer::Rejected => Marker::Cross,
        };
        for r in 0..p.samples.nrows() {
            if let Some(color) = layer.color(p, r, config) {
                let center = Pos2::new(
                    data_to_screen(p.samples[(r, a)], x_variable, plot.left(), plot.right()),
                    data_to_screen(p.samples[(r, b)], y_variable, plot.bottom(), plot.top()),
                );
                push_marker(
                    &mut shapes,
                    center,
                    marker,
                    Color32::from_rgb(color[0], color[1], color[2]),
                );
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
    let dashed = Stroke::new(1.5_f32, Color32::BLACK);
    for value in x {
        shapes.extend(Shape::dashed_line(
            &[
                Pos2::new(value, plot.top()),
                Pos2::new(value, plot.bottom()),
            ],
            dashed,
            6.0,
            4.0,
        ));
    }
    for value in y {
        shapes.extend(Shape::dashed_line(
            &[
                Pos2::new(plot.left(), value),
                Pos2::new(plot.right(), value),
            ],
            dashed,
            6.0,
            4.0,
        ));
    }
    shapes.push(Shape::rect_stroke(
        Rect::from_two_pos(Pos2::new(x[0], y[0]), Pos2::new(x[1], y[1])),
        0.0,
        Stroke::new(2.0_f32, Color32::BLACK),
        egui::StrokeKind::Middle,
    ));
    let options = TessellationOptions {
        prerasterized_discs: false,
        ..Default::default()
    };
    let mut tessellator = Tessellator::new(pixels_per_point, options, [1, 1], Vec::new());
    tessellator.set_clip_rect(Rect::EVERYTHING);
    let mut mesh = Mesh::default();
    tessellator.tessellate_shape(Shape::Vec(shapes), &mut mesh);
    mesh
}

/// Add the shapes of one sample marker.
fn push_marker(shapes: &mut Vec<Shape>, center: Pos2, marker: Marker, color: Color32) {
    match marker {
        Marker::Dot => shapes.push(Shape::circle_filled(center, 2.2, color)),
        Marker::Ring => shapes.push(Shape::circle_stroke(
            center,
            3.0,
            Stroke::new(1.0_f32, color),
        )),
        Marker::Cross => {
            let stroke = Stroke::new(1.3_f32, color);
            let size = 3.2;
            shapes.push(Shape::line_segment(
                [center - Vec2::splat(size), center + Vec2::splat(size)],
                stroke,
            ));
            shapes.push(Shape::line_segment(
                [
                    center + Vec2::new(-size, size),
                    center + Vec2::new(size, -size),
                ],
                stroke,
            ));
        }
    }
}

/// Draw the left and bottom axis lines, inward ticks, tick labels, and axis labels of one projection.
fn draw_axes(
    painter: &egui::Painter,
    plot: Rect,
    x_label: &crate::DesignVariable,
    y_label: &crate::DesignVariable,
    x_range: &crate::DesignVariable,
    y_range: &crate::DesignVariable,
) {
    let axis = Stroke::new(1.0_f32, Color32::BLACK);
    painter.line_segment([plot.left_top(), plot.left_bottom()], axis);
    painter.line_segment([plot.left_bottom(), plot.right_bottom()], axis);
    let tick_font = FontId::proportional(11.0);
    let maximum_x = ((plot.width() / 42.0) as usize).clamp(2, 8);
    let maximum_y = ((plot.height() / 30.0) as usize).clamp(2, 8);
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
        painter.text(
            Pos2::new(plot.left() - 5.0, y),
            egui::Align2::RIGHT_CENTER,
            label,
            tick_font.clone(),
            Color32::BLACK,
        );
    }
    if x_ticks.exponent != 0 {
        let galley = painter.layout_job(exponent_layout(x_ticks.exponent));
        painter.galley(
            Pos2::new(plot.right() - galley.size().x, plot.bottom() + 20.0),
            galley,
            Color32::BLACK,
        );
    }
    if y_ticks.exponent != 0 {
        let galley = painter.layout_job(exponent_layout(y_ticks.exponent));
        painter.galley(
            Pos2::new(plot.left(), plot.top() - galley.size().y - 1.0),
            galley,
            Color32::BLACK,
        );
    }
    let x_galley = painter.layout_job(label_layout(&x_label.label(), 13.0, Color32::BLACK));
    painter.galley(
        Pos2::new(
            plot.center().x - x_galley.size().x / 2.0,
            plot.bottom() + 21.0,
        ),
        x_galley,
        Color32::BLACK,
    );
    let y_galley = painter.layout_job(label_layout(&y_label.label(), 13.0, Color32::BLACK));
    let y_size = y_galley.size();
    painter.add(
        TextShape::new(
            Pos2::new(
                plot.left() - MARGIN_LEFT + 4.0,
                plot.center().y + y_size.x / 2.0,
            ),
            y_galley,
            Color32::BLACK,
        )
        .with_angle(-std::f32::consts::FRAC_PI_2),
    );
}

/// Build the `×10^n` text of an axis with a shared power of ten.
fn exponent_layout(exponent: i32) -> LayoutJob {
    label_layout(&format!("×10^{{{exponent}}}"), 11.0, Color32::BLACK)
}

/// Return one entry per sample class that some projection shows, in legend order.
/// A projection can lack a class that another projection shows, so the entries cover all projections.
/// A class without samples has no entry. The order is valid, infeasible, rejected, then requirements.
fn legend_entries(
    result: &ProjectionResult,
    config: &XRayConfig,
    rejected_label: &str,
) -> Vec<LegendEntry> {
    let mut valid = false;
    let mut infeasible = false;
    let mut rejected = false;
    let mut violated = vec![false; config.quantities.len()];
    for p in &result.projections {
        for r in 0..p.samples.nrows() {
            valid |= SampleLayer::Valid.color(p, r, config).is_some();
            infeasible |= SampleLayer::Infeasible.color(p, r, config).is_some();
            rejected |= SampleLayer::Rejected.color(p, r, config).is_some();
            if SampleLayer::Violated.color(p, r, config).is_some()
                && let Some(q) = p.violated_requirement[r]
            {
                violated[q] = true;
            }
        }
    }
    let rgb = |color: [u8; 3]| Color32::from_rgb(color[0], color[1], color[2]);
    let mut entries = Vec::new();
    if valid {
        entries.push(LegendEntry {
            label: if config.physical_quantities.is_empty() {
                "Good design"
            } else {
                "Valid design"
            }
            .into(),
            color: rgb(VALID_COLOR),
            marker: Marker::Dot,
        });
    }
    if infeasible {
        entries.push(LegendEntry {
            label: "Physically infeasible".into(),
            color: rgb(INFEASIBLE_COLOR),
            marker: Marker::Ring,
        });
    }
    if rejected {
        entries.push(LegendEntry {
            label: rejected_label.into(),
            color: rgb(REJECTED_COLOR),
            marker: Marker::Cross,
        });
    }
    for (q, shown) in config.quantities.iter().zip(violated) {
        if shown {
            entries.push(LegendEntry {
                label: wrap_text(&q.violation_text, 36),
                color: rgb(q.violation_color),
                marker: Marker::Cross,
            });
        }
    }
    entries
}

/// Draw the legend in its own tile, so it covers no sample. One line represents all draggable lines.
fn draw_legend(painter: &egui::Painter, tile: Rect, entries: &[LegendEntry]) {
    if entries.is_empty() {
        return;
    }
    let font = FontId::proportional(12.0);
    let galleys: Vec<_> = entries
        .iter()
        .map(|entry| painter.layout_no_wrap(entry.label.clone(), font.clone(), Color32::BLACK))
        .collect();
    let line_galley =
        painter.layout_no_wrap("Draggable box lines".into(), font.clone(), Color32::BLACK);
    let text_width = galleys
        .iter()
        .map(|galley| galley.size().x)
        .fold(line_galley.size().x, f32::max);
    let height =
        galleys.iter().map(|g| g.size().y + 4.0).sum::<f32>() + line_galley.size().y + 12.0;
    let frame = Rect::from_min_size(tile.min, Vec2::new(text_width + 38.0, height));
    painter.rect_filled(frame, 2.0, Color32::WHITE);
    painter.rect_stroke(
        frame,
        2.0,
        Stroke::new(1.0_f32, Color32::from_gray(190)),
        egui::StrokeKind::Middle,
    );
    let mut y = frame.top() + 4.0;
    for (entry, galley) in entries.iter().zip(galleys) {
        let row = galley.size().y;
        let mut shapes = Vec::new();
        push_marker(
            &mut shapes,
            Pos2::new(frame.left() + 16.0, y + row / 2.0),
            entry.marker,
            entry.color,
        );
        painter.extend(shapes);
        painter.galley(Pos2::new(frame.left() + 30.0, y), galley, Color32::BLACK);
        y += row + 4.0;
    }
    let row = line_galley.size().y;
    painter.add(Shape::dashed_line(
        &[
            Pos2::new(frame.left() + 6.0, y + row / 2.0),
            Pos2::new(frame.left() + 26.0, y + row / 2.0),
        ],
        Stroke::new(1.2_f32, BOUND_LINE_COLOR),
        6.0,
        4.0,
    ));
    painter.galley(
        Pos2::new(frame.left() + 30.0, y),
        line_galley,
        Color32::BLACK,
    );
}
