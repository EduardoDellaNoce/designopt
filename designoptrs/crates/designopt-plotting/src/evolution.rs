// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Region-state evolution of one component and iteration of a component SSO run.
//!
//! Behavior: [`component_evolution_svg`] draws one panel of one or two coordinates: the region at
//! the start of the iteration (dashed outline), the region after growth or before trimming
//! (light fill), the region after trimming (darker fill), and the evaluated samples of the
//! iteration by class. [`component_evolution_scene`] draws three coordinates as a 3D scene of the
//! grown and trimmed surfaces with the samples. Both functions draw supplied geometry and supplied
//! classes only; they query no model and classify nothing.
//!
//! Theory: acceptability belongs to the whole design, while the regions belong to one component.
//! A not acceptable sample can therefore lie inside the trimmed region of this component when
//! another component's trimmed region excludes it, or when every trimmed region contains it (the
//! trimming kept a bad design). The sample classes name these cases, so the figure does not
//! suggest that the region of one component decides acceptability on its own.

use crate::candidate::CandidateSliceData;
use crate::frame::GlyphPaint;
use crate::sso_frame::{
    Anchor, AxisSpec, FigureSpec, Fill, Key, Mark, Panel, PanelRow, Pos, Stroke, TickSpec,
};
use crate::style::{BLUE, MarkerShape, PHASE_EDGE_COLOR, darker_color};
use crate::{
    PlotOptions, Point3d, Result, Scene3d, SceneLegendEntry, SceneSymbol, SsoPhase, SvgPlot,
    Triangle3d, invalid,
};
use ndarray::Array2;

/// State of a candidate region within one iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionState {
    /// The trimmed region of the previous iteration, where this iteration starts.
    Initial,
    /// The region after growth (exploration iterations), before trimming.
    Grown,
    /// The region before trimming of a consolidation iteration (no growth).
    BeforeTrim,
    /// The region after trimming.
    Trimmed,
}

impl RegionState {
    /// Return the interface name: `"initial"`, `"grown"`, `"before-trim"`, or `"trimmed"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::Grown => "grown",
            Self::BeforeTrim => "before-trim",
            Self::Trimmed => "trimmed",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 4] = [Self::Initial, Self::Grown, Self::BeforeTrim, Self::Trimmed];

    /// Return the state that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|state| designopt_core::choice_names::choice_name_matches(name, state.as_str()))
    }

    /// Return the legend label of the state: "region at the start", "region after
    /// growth\n(before trimming)", "region before trimming", or "region after trimming". The line
    /// break starts a second line of the legend entry, as DesignOptPy breaks this key. A single
    /// figure can merge the keys of equal drawings, and a series names the grown state with the
    /// label of `BeforeTrim` (see [`EvolutionLegend::states`]).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Initial => "region at the start",
            Self::Grown => "region after growth\n(before trimming)",
            Self::BeforeTrim => "region before trimming",
            Self::Trimmed => "region after trimming",
        }
    }
}
designopt_core::assert_choice_names!(RegionState);

/// Class of an evaluated sample in the evolution figures of one component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvolutionSampleClass {
    /// The design is acceptable (the label that drives trimming).
    Acceptable,
    /// The design is not acceptable, and the trimmed regions of the iteration are not retained.
    NotAcceptable,
    /// Not acceptable, outside the trimmed region of this component.
    OutsideTrimmed,
    /// Not acceptable, inside the trimmed region of this component, outside that of another one.
    ExcludedByOtherComponent,
    /// Not acceptable, inside the trimmed region of every component.
    InsideEveryTrimmed,
}

impl EvolutionSampleClass {
    /// Every class, in legend order.
    pub const ALL: [Self; 5] = [
        Self::Acceptable,
        Self::NotAcceptable,
        Self::OutsideTrimmed,
        Self::ExcludedByOtherComponent,
        Self::InsideEveryTrimmed,
    ];

    /// Return the interface name, such as `"outside-trimmed"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Acceptable => "acceptable",
            Self::NotAcceptable => "not-acceptable",
            Self::OutsideTrimmed => "outside-trimmed",
            Self::ExcludedByOtherComponent => "excluded-by-other-component",
            Self::InsideEveryTrimmed => "inside-every-trimmed",
        }
    }

    /// Return the class that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|class| designopt_core::choice_names::choice_name_matches(name, class.as_str()))
    }

    /// Return the legend label of the class. The label of `ExcludedByOtherComponent` has a line
    /// break before "excluded", as DesignOptPy breaks it, so the legend entry takes two lines. On
    /// one line, the label is wider than a series panel (305 pixels for two coordinates, 380 for
    /// three).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Acceptable => "acceptable sample",
            Self::NotAcceptable => "not acceptable sample",
            Self::OutsideTrimmed => "not acceptable, outside the trimmed region",
            Self::ExcludedByOtherComponent => {
                "not acceptable, inside the trimmed region,\nexcluded by another component"
            }
            Self::InsideEveryTrimmed => "not acceptable, inside every trimmed region",
        }
    }

    /// Return the marker of the class and its area factor relative to the point size.
    fn marker(self) -> (MarkerShape, f64) {
        match self {
            Self::Acceptable => (MarkerShape::Circle, 1.0),
            Self::NotAcceptable | Self::OutsideTrimmed => (MarkerShape::Cross, 1.0),
            Self::ExcludedByOtherComponent => (MarkerShape::TriangleUp, 1.6),
            Self::InsideEveryTrimmed => (MarkerShape::Square, 1.6),
        }
    }

    /// Return the paint of the class in a color: filled circles and squares (the square with a
    /// darker edge), crosses, and an open triangle. Red marks get a thin white outline.
    fn paint(self, color: [u8; 3]) -> GlyphPaint {
        match self {
            Self::Acceptable => GlyphPaint {
                fill: Some(color),
                edge: None,
                opacity: 1.0,
            },
            Self::NotAcceptable | Self::OutsideTrimmed => GlyphPaint {
                fill: None,
                edge: Some((color, 1.3)),
                opacity: 1.0,
            },
            Self::ExcludedByOtherComponent => GlyphPaint {
                fill: None,
                edge: Some((color, 1.2)),
                opacity: 1.0,
            },
            Self::InsideEveryTrimmed => GlyphPaint {
                fill: Some(color),
                edge: Some((darker_color(color, 0.6), 0.8)),
                opacity: 1.0,
            },
        }
    }
}
designopt_core::assert_choice_names!(EvolutionSampleClass);

/// Graphics properties of one region state.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionStyle {
    /// Fill color.
    pub fill: [u8; 3],
    /// Fill opacity in `[0, 1]`; zero draws no fill.
    pub fill_alpha: f64,
    /// Edge color.
    pub edge: [u8; 3],
    /// Edge width in pixels, finite and positive.
    pub edge_width: f64,
    /// Dashed edge.
    pub dashed: bool,
}

impl RegionStyle {
    /// Return the style of the region at the start: a dashed `#8C8C8C` outline of width 1, no fill.
    pub fn initial() -> Self {
        Self {
            fill: PHASE_EDGE_COLOR,
            fill_alpha: 0.0,
            edge: PHASE_EDGE_COLOR,
            edge_width: 1.0,
            dashed: true,
        }
    }

    /// Return the style of the region after growth or before trimming: blue fill at opacity 0.2
    /// with a blue edge of width 0.6.
    pub fn grown() -> Self {
        Self {
            fill: BLUE,
            fill_alpha: 0.2,
            edge: BLUE,
            edge_width: 0.6,
            dashed: false,
        }
    }

    /// Return the style of the region after trimming: blue fill at opacity 0.32 with a darker
    /// blue edge (`darker_color(BLUE, 0.7)`) of width 1.2.
    pub fn trimmed() -> Self {
        Self {
            fill: BLUE,
            fill_alpha: 0.32,
            edge: darker_color(BLUE, 0.7),
            edge_width: 1.2,
            dashed: false,
        }
    }

    /// Validate the opacity and the edge width.
    fn validate(&self) -> Result<()> {
        if !(self.fill_alpha.is_finite() && (0.0..=1.0).contains(&self.fill_alpha))
            || !(self.edge_width.is_finite() && self.edge_width > 0.0)
        {
            return Err(invalid(
                "region style opacity must lie in [0, 1] and edge width be finite and positive",
            ));
        }
        Ok(())
    }
}

/// One region state of a panel: its classified slice geometry and its style.
#[derive(Clone, Debug)]
pub struct EvolutionRegion {
    /// The state.
    pub state: RegionState,
    /// Slice geometry from [`crate::candidate_slice`]: intervals (one coordinate), filled
    /// triangles (two), or vertices and faces (three).
    pub slice: CandidateSliceData,
    /// Graphics properties.
    pub style: RegionStyle,
}

/// One evolution panel: one component in one iteration.
#[derive(Clone, Debug)]
pub struct EvolutionPanel {
    /// Title above the panel (for three coordinates, the scene title); empty draws none.
    pub title: String,
    /// One axis label per displayed coordinate, one to three.
    pub axis_labels: Vec<String>,
    /// Design-space range `[lower, upper]` of each displayed coordinate, finite and ordered.
    pub limits: Vec<[f64; 2]>,
    /// Regions in drawing order: initial, grown or before trim, trimmed.
    pub regions: Vec<EvolutionRegion>,
    /// Sample rows by displayed coordinates; zero rows draw no samples.
    pub sample_points: Array2<f64>,
    /// Class of each sample row.
    pub sample_classes: Vec<EvolutionSampleClass>,
    /// Color of each sample row.
    pub sample_colors: Vec<[u8; 3]>,
    /// Marker area of the samples in square points, finite and positive.
    pub point_size: f64,
    /// Phase of the iteration; it names the region before trimming.
    pub phase: SsoPhase,
    /// The first iteration: no region exists before it, and the figure says so.
    pub first_iteration: bool,
}

/// Legend of an evolution figure.
#[derive(Clone, Debug, Default)]
pub struct EvolutionLegend {
    /// Draw the legend.
    pub show: bool,
    /// Legend title, such as the acceptability rule and, in a series, the component. A line break
    /// starts a new line.
    pub title: String,
    /// States to name; `None` names the states drawn in this panel and merges the keys of equal
    /// drawings (a single figure). `Some` names these states (a series): the grown and the
    /// before-trim state share one key, "region before trimming", at the place of the first of
    /// them, because a series names that region one way in every panel. A one-coordinate legend
    /// names no state, because the rows of the panel name them.
    pub states: Option<Vec<RegionState>>,
    /// Classes to name; `None` names the classes drawn in this panel.
    pub classes: Option<Vec<EvolutionSampleClass>>,
}

/// Validate a panel for `coordinates` displayed coordinates.
fn validate_panel(panel: &EvolutionPanel) -> Result<usize> {
    let k = panel.axis_labels.len();
    if !(1..=3).contains(&k)
        || panel.limits.len() != k
        || panel.regions.iter().any(|r| r.slice.dimensions.len() != k)
        || (panel.sample_points.nrows() > 0 && panel.sample_points.ncols() != k)
    {
        return Err(invalid(
            "evolution panels need one to three coordinates with one label, one limit pair, and slices of that dimension",
        ));
    }
    if panel
        .limits
        .iter()
        .any(|[low, high]| !(low.is_finite() && high.is_finite() && low < high))
    {
        return Err(invalid("evolution limits must be finite and ordered"));
    }
    let rows = panel.sample_points.nrows();
    if panel.sample_classes.len() != rows || panel.sample_colors.len() != rows {
        return Err(invalid(
            "sample classes and colors need one entry per sample row",
        ));
    }
    if !(panel.point_size.is_finite() && panel.point_size > 0.0) {
        return Err(invalid("point_size must be finite and positive"));
    }
    for region in &panel.regions {
        region.style.validate()?;
    }
    for label in panel.axis_labels.iter().chain([&panel.title]) {
        crate::diagnostic::label_check(label)?;
    }
    Ok(k)
}

/// Return the radius in pixels of a marker of area `area` square points at 100 pixels per inch.
fn radius_of(area: f64) -> f64 {
    0.5 * area.sqrt() * 100.0 / 72.0
}

/// Return the label of the grown or before-trim state of a phase.
fn grown_key(phase: SsoPhase) -> &'static str {
    match phase {
        SsoPhase::Exploration => RegionState::Grown.label(),
        SsoPhase::Consolidation => RegionState::BeforeTrim.label(),
    }
}

/// Return whether two slices draw the same geometry.
fn same_drawing(a: &CandidateSliceData, b: &CandidateSliceData) -> bool {
    a.intervals == b.intervals
        && a.filled_triangles == b.filled_triangles
        && a.vertices == b.vertices
        && a.faces == b.faces
}

/// Return the legend region keys of a panel, with the merges of equal drawings of a single
/// figure: "region after trimming\n(trimming removed nothing visible)" and "region at the
/// start\nand before trimming". The line breaks are those of DesignOptPy.
///
/// A series (`legend.states` is `Some`) names the region before trimming one way in every
/// panel, "region before trimming", so the grown state of an exploration iteration and the
/// before-trim state of a consolidation iteration share one key. That key sits at the place of
/// the first of the two listed states, and its style comes from the first of the two states that
/// the panel draws, else the grown default.
fn region_keys(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    two: bool,
) -> Vec<(String, RegionStyle)> {
    let find = |state: RegionState| panel.regions.iter().find(|r| r.state == state);
    let grown = find(RegionState::Grown).or_else(|| find(RegionState::BeforeTrim));
    let trimmed = find(RegionState::Trimmed);
    let initial = find(RegionState::Initial);
    let mut keys = Vec::new();
    match &legend.states {
        Some(states) => {
            let before_trim =
                |state: &RegionState| matches!(state, RegionState::Grown | RegionState::BeforeTrim);
            let mut before_trim_named = false;
            for state in states {
                let (label, style) = match state {
                    RegionState::Initial if two => (
                        RegionState::Initial.label(),
                        initial.map_or_else(RegionStyle::initial, |r| r.style.clone()),
                    ),
                    RegionState::Initial => continue,
                    RegionState::Grown | RegionState::BeforeTrim if before_trim_named => continue,
                    RegionState::Grown | RegionState::BeforeTrim => {
                        before_trim_named = true;
                        let drawn = states
                            .iter()
                            .filter(|listed| before_trim(listed))
                            .find_map(|&listed| find(listed));
                        (
                            RegionState::BeforeTrim.label(),
                            drawn.map_or_else(RegionStyle::grown, |r| r.style.clone()),
                        )
                    }
                    RegionState::Trimmed => (
                        RegionState::Trimmed.label(),
                        trimmed.map_or_else(RegionStyle::trimmed, |r| r.style.clone()),
                    ),
                };
                keys.push((label.to_string(), style));
            }
        }
        None => {
            let start_equals = matches!((initial, grown), (Some(i), Some(g)) if same_drawing(&i.slice, &g.slice))
                && panel.phase == SsoPhase::Consolidation;
            let removed_nothing =
                matches!((grown, trimmed), (Some(g), Some(t)) if same_drawing(&g.slice, &t.slice));
            if let Some(region) = initial
                && two
            {
                keys.push((
                    if start_equals {
                        "region at the start\nand before trimming".into()
                    } else {
                        RegionState::Initial.label().into()
                    },
                    region.style.clone(),
                ));
            }
            if let Some(region) = grown
                && !removed_nothing
                && !(start_equals && two)
            {
                keys.push((grown_key(panel.phase).into(), region.style.clone()));
            }
            if let Some(region) = trimmed {
                keys.push((
                    if removed_nothing {
                        "region after trimming\n(trimming removed nothing visible)".into()
                    } else {
                        RegionState::Trimmed.label().into()
                    },
                    region.style.clone(),
                ));
            }
        }
    }
    keys
}

/// Return the legend sample classes of a panel.
fn class_keys(panel: &EvolutionPanel, legend: &EvolutionLegend) -> Vec<EvolutionSampleClass> {
    match &legend.classes {
        Some(classes) => classes.clone(),
        None => EvolutionSampleClass::ALL
            .into_iter()
            .filter(|class| panel.sample_classes.contains(class))
            .collect(),
    }
}

/// Return the color of the first sample of a class, or the class default.
fn class_color(panel: &EvolutionPanel, class: EvolutionSampleClass) -> [u8; 3] {
    panel
        .sample_classes
        .iter()
        .position(|c| *c == class)
        .map_or(
            if class == EvolutionSampleClass::Acceptable {
                crate::style::GOOD_COLOR
            } else {
                crate::style::BAD_COLOR
            },
            |index| panel.sample_colors[index],
        )
}

/// Draw one evolution panel of one or two coordinates as SVG.
///
/// Inputs: `panel`, the supplied region slices, samples, classes, colors, and texts of one
/// component in one iteration (see [`EvolutionPanel`]); `legend`, the legend switch, title, and the
/// states and classes to name; `options`, the figure width and height, the record limit
/// `max_points`, the text sizes, and the interpreter (the axis labels and limits come from the
/// panel). The note of a first iteration takes `options.text_font_size`, the legend
/// `options.legend_font_size`, and the panel title 14/16 of `options.label_font_size`.
///
/// Output: two coordinates draw, in a square data area over the panel limits (the largest square
/// that fits the figure, centered), each region as its filled slice triangles with its outline (the
/// edges used by one triangle only), the samples by class, and "no region before the first
/// iteration" at the top center of a first iteration. One coordinate draws one row per state
/// (rows 5 to 3: at the start, after growth or before trimming, after trimming) and three sample
/// rows (2: acceptable; 1: not acceptable outside the trimmed region, or with the trimmed regions
/// not retained; 0: not acceptable inside the trimmed region), each row named with its count of
/// samples. The legend above the panel wraps its title to the figure width, then lists the region
/// keys (two coordinates only) and the sample classes; a key with a line break in its label (see
/// [`RegionState::label`] and [`EvolutionSampleClass::label`]) takes one legend row per line. The
/// rows of one coordinate name the region states, so its legend lists only the sample classes, as
/// DesignOptPy does. A series legend (`legend.states` is `Some`) names the region before trimming
/// with one key, "region before trimming", also when it lists both the grown and the before-trim
/// state. `plotted` counts the finite sample rows and `skipped` the others. The legend takes
/// [`component_evolution_legend_height`] pixels of the fixed figure height.
///
/// Errors (`InvalidInput`): three coordinates (`use component_evolution_scene for three
/// coordinates`), the panel validation (coordinate count 1 to 3 equal to every slice dimension,
/// label, limit, and sample column count; finite ordered limits; one class and color per sample;
/// finite positive point size; style opacity in `[0, 1]` and positive edge widths; label checks),
/// more sample rows than `max_points`, the `PlotOptions::validate` errors, an
/// `options.x_scale` or `options.y_scale` that is not linear ("this plot draws linear axes only:
/// set x_scale and y_scale to linear"), and text sizes whose margins leave no data area inside
/// the figure width or make the figure taller than 4294967295 pixels ("figure is too small for
/// its text sizes: increase the width or reduce the text sizes").
pub fn component_evolution_svg(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    let k = validate_svg_inputs(panel, legend, options)?;
    let rows = panel.sample_points.nrows();
    let finite: Vec<bool> = (0..rows)
        .map(|r| panel.sample_points.row(r).iter().all(|v| v.is_finite()))
        .collect();
    let plotted = finite.iter().filter(|&&f| f).count();
    let panel_spec = if k == 2 {
        two_coordinate_panel(panel, &finite, options.text_font_size)
    } else {
        one_coordinate_panel(panel, &finite, options.text_font_size)
    };
    let figure = FigureSpec {
        width: f64::from(options.width),
        title: options.title.clone(),
        legend: legend_keys(panel, legend, k == 2, options),
        rows: vec![PanelRow::single(200.0, panel_spec)],
        notes: Vec::new(),
        items: "samples",
        plotted,
        skipped: rows - plotted,
        fixed_height: Some(f64::from(options.height)),
        text: options.text(),
    };
    crate::sso_frame::render(&figure)
}

/// Return the height in pixels that the legend of [`component_evolution_svg`] takes from a figure
/// of fixed height.
///
/// Inputs: the inputs of `component_evolution_svg(panel, legend, options)`. Output: the height of
/// the legend rows of that figure, title lines included, from the layout code of the renderer:
/// each legend row takes 1.5 times `options.legend_font_size` (21 pixels at the default 14) per
/// line of its entry with the most lines, and the rows wrap at the figure width `options.width`. The result is zero when `legend.show` is false. A figure with
/// this legend and a height larger by this value has the data height of the same figure without
/// a legend, within the rounding of the figure height to whole pixels.
///
/// Theory: the figure height is fixed, and the data area takes the height that the title, the
/// legend, the axes, and the count note leave. So the legend reduces the data height by its own
/// height, and a series panel that carries the legend keeps the data area of the other panels
/// when it grows by this height. The layout packs several keys into one row of a wide figure, so
/// a count of label lines overestimates the height.
///
/// Errors (`InvalidInput`): the input errors of `component_evolution_svg`.
pub fn component_evolution_legend_height(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    options: &PlotOptions,
) -> Result<f64> {
    let k = validate_svg_inputs(panel, legend, options)?;
    Ok(crate::sso_frame::legend_rows_height(
        &legend_keys(panel, legend, k == 2, options),
        f64::from(options.width),
        options.text(),
    ))
}

/// Check the inputs of [`component_evolution_svg`] and return the coordinate count, one or two.
///
/// Errors (`InvalidInput`): the errors that `component_evolution_svg` documents.
fn validate_svg_inputs(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    options: &PlotOptions,
) -> Result<usize> {
    options.validate()?;
    crate::frame::require_linear_scales(options)?;
    let k = validate_panel(panel)?;
    if k == 3 {
        return Err(invalid(
            "use component_evolution_scene for three coordinates",
        ));
    }
    crate::diagnostic::label_check(&legend.title)?;
    if panel.sample_points.nrows() > options.max_points {
        return Err(invalid("evolution samples exceed max_points"));
    }
    Ok(k)
}

/// Return the legend entries of a one- or two-coordinate evolution figure, none when
/// `legend.show` is false.
///
/// Inputs: the validated panel and legend, `two` (two coordinates), and the options, whose width
/// and legend size wrap the title. Output: the title lines, then the region keys (two coordinates
/// only, see [`region_keys`]), then the sample classes.
fn legend_keys(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    two: bool,
    options: &PlotOptions,
) -> Vec<Key> {
    let mut keys: Vec<Key> = Vec::new();
    if !legend.show {
        return keys;
    }
    if !legend.title.is_empty() {
        // A long title wraps into lines that fit the figure, so no word is cut off.
        for line in crate::sso_frame::wrap(
            &legend.title,
            f64::from(options.width) - 40.0,
            options.legend_font_size,
        ) {
            keys.push(Key::Header { text: line });
            keys.push(Key::Break);
        }
    }
    // The rows of one coordinate name the region states, so its legend lists no region key.
    if two {
        for (text, style) in region_keys(panel, legend, two) {
            keys.push(Key::Patch {
                text,
                fill: Fill {
                    color: (style.fill_alpha > 0.0).then_some(style.fill),
                    opacity: style.fill_alpha.max(0.0),
                    hatch: None,
                    hatch_color: style.edge,
                    edge: Some(edge_stroke(&style)),
                },
            });
        }
        keys.push(Key::Break);
    }
    for class in class_keys(panel, legend) {
        let (shape, _) = class.marker();
        keys.push(Key::Glyph {
            text: class.label().into(),
            shape,
            paint: class.paint(class_color(panel, class)),
        });
    }
    keys
}

/// Return the edge stroke of a region style.
fn edge_stroke(style: &RegionStyle) -> Stroke {
    let stroke = Stroke::exact(style.edge, style.edge_width);
    if style.dashed {
        stroke.dashed(&[4.0, 2.5])
    } else {
        stroke
    }
}

/// Bit pattern of a segment between two points, independent of the point order.
type EdgeKey = ((u64, u64), (u64, u64));

/// Return the boundary edges of a triangulation: the edges that belong to one triangle only.
fn boundary_edges(triangles: &[[[f64; 2]; 3]]) -> Vec<[[f64; 2]; 2]> {
    let key = |p: [f64; 2]| (p[0].to_bits(), p[1].to_bits());
    let mut counts: std::collections::HashMap<EdgeKey, (usize, [[f64; 2]; 2])> =
        std::collections::HashMap::new();
    for triangle in triangles {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let (p, q) = (triangle[a], triangle[b]);
            let edge = if key(p) <= key(q) {
                (key(p), key(q))
            } else {
                (key(q), key(p))
            };
            counts.entry(edge).or_insert((0, [p, q])).0 += 1;
        }
    }
    let mut edges: Vec<([u64; 4], [[f64; 2]; 2])> = counts
        .into_iter()
        .filter(|(_, (count, _))| *count == 1)
        .map(|(edge, (_, segment))| ([edge.0.0, edge.0.1, edge.1.0, edge.1.1], segment))
        .collect();
    // A fixed order keeps the SVG text the same for the same geometry.
    edges.sort_by_key(|(key, _)| *key);
    // Merged grid rectangles meet along axis-parallel lines with T-junctions, so a shared side
    // can be split differently on its two sides. Along each such line, a piece covered by an even
    // number of unmatched edges lies between two triangles; only odd coverage is the boundary.
    let mut result: Vec<[[f64; 2]; 2]> = Vec::new();
    let mut lines: std::collections::BTreeMap<(usize, u64), Vec<[f64; 2]>> =
        std::collections::BTreeMap::new();
    for (_, [p, q]) in edges {
        if p[1] == q[1] {
            lines
                .entry((0, p[1].to_bits()))
                .or_default()
                .push([p[0].min(q[0]), p[0].max(q[0])]);
        } else if p[0] == q[0] {
            lines
                .entry((1, p[0].to_bits()))
                .or_default()
                .push([p[1].min(q[1]), p[1].max(q[1])]);
        } else {
            result.push([p, q]);
        }
    }
    for ((axis, level), intervals) in lines {
        let level = f64::from_bits(level);
        let mut cuts: Vec<f64> = intervals.iter().flatten().copied().collect();
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        for pair in cuts.windows(2) {
            let middle = 0.5 * (pair[0] + pair[1]);
            let cover = intervals
                .iter()
                .filter(|[a, b]| *a <= middle && middle <= *b)
                .count();
            if !cover.is_multiple_of(2) {
                result.push(if axis == 0 {
                    [[pair[0], level], [pair[1], level]]
                } else {
                    [[level, pair[0]], [level, pair[1]]]
                });
            }
        }
    }
    result
}

/// Return the glyph marks of the samples of a panel in one display row layout.
fn sample_marks(
    panel: &EvolutionPanel,
    finite: &[bool],
    position: impl Fn(usize) -> [f64; 2],
) -> Vec<Mark> {
    let mut marks = Vec::new();
    for class in EvolutionSampleClass::ALL {
        for (row, _) in finite
            .iter()
            .enumerate()
            .filter(|(row, f)| **f && panel.sample_classes[*row] == class)
        {
            let (shape, factor) = class.marker();
            let color = panel.sample_colors[row];
            let mut paint = class.paint(color);
            if color == crate::style::BAD_COLOR && paint.fill.is_some() {
                paint.edge = Some(([0xFF; 3], 0.5));
            }
            marks.push(Mark::Glyphs {
                points: vec![position(row)],
                shape,
                radius: radius_of(panel.point_size * factor),
                paint,
            });
        }
    }
    marks
}

/// Return the two-coordinate panel: region fills and outlines, then the samples. `note_size` is
/// the size of the panel note in pixels.
fn two_coordinate_panel(panel: &EvolutionPanel, finite: &[bool], note_size: f64) -> Panel {
    let mut spec = Panel::new(
        AxisSpec::linear(
            panel.limits[0][0],
            panel.limits[0][1],
            &panel.axis_labels[0],
        ),
        AxisSpec::linear(
            panel.limits[1][0],
            panel.limits[1][1],
            &panel.axis_labels[1],
        ),
    );
    spec.title_left = panel.title.clone();
    // A square data area over the design-space ranges, so region shapes are not stretched when
    // the ranges are equal.
    spec.square = true;
    for region in &panel.regions {
        if region.style.fill_alpha > 0.0 {
            spec.marks.push(Mark::Triangles {
                triangles: region.slice.filled_triangles.clone(),
                fill: Fill::plain(region.style.fill, region.style.fill_alpha),
            });
        }
        spec.marks.push(Mark::Segments {
            segments: boundary_edges(&region.slice.filled_triangles),
            stroke: edge_stroke(&region.style),
        });
    }
    spec.marks.extend(sample_marks(panel, finite, |row| {
        [panel.sample_points[[row, 0]], panel.sample_points[[row, 1]]]
    }));
    if panel.first_iteration {
        spec.marks.push(Mark::Text {
            x: Pos::Frac(0.5),
            y: Pos::Frac(1.0),
            dx: 0.0,
            dy: 16.0,
            text: "no region before the first iteration".into(),
            anchor: Anchor::Middle,
            color: crate::style::NEUTRAL_COLOR,
            size: note_size,
            clip: true,
        });
    }
    spec
}

/// Return the one-coordinate panel: one row per state and per sample group. `note_size` is the
/// size of the panel note in pixels.
fn one_coordinate_panel(panel: &EvolutionPanel, finite: &[bool], note_size: f64) -> Panel {
    let retained = panel
        .regions
        .iter()
        .any(|r| r.state == RegionState::Trimmed);
    let drawn = panel.sample_points.nrows() > 0;
    let count = |classes: &[EvolutionSampleClass]| {
        panel
            .sample_classes
            .iter()
            .zip(finite)
            .filter(|(c, f)| **f && classes.contains(c))
            .count()
    };
    let with_count = |text: &str, n: Option<usize>| match n {
        Some(n) if drawn => format!("{text} (n = {n})"),
        _ => text.to_string(),
    };
    use EvolutionSampleClass as C;
    let outside_text = if retained {
        "not acceptable, outside the trimmed region"
    } else {
        "not acceptable, trimmed region not retained"
    };
    let rows = [
        (
            0.0,
            with_count(
                "not acceptable, inside the trimmed region",
                retained.then(|| count(&[C::ExcludedByOtherComponent, C::InsideEveryTrimmed])),
            ),
        ),
        (
            1.0,
            with_count(
                outside_text,
                Some(count(&[C::NotAcceptable, C::OutsideTrimmed])),
            ),
        ),
        (2.0, with_count("acceptable", Some(count(&[C::Acceptable])))),
        (3.0, "after trimming".into()),
        (
            4.0,
            match panel.phase {
                SsoPhase::Exploration => "after growth, before trimming".into(),
                SsoPhase::Consolidation => "before trimming".into(),
            },
        ),
        (5.0, "at the start".into()),
    ];
    let mut spec = Panel::new(
        AxisSpec::linear(
            panel.limits[0][0],
            panel.limits[0][1],
            &panel.axis_labels[0],
        ),
        AxisSpec::linear(-0.6, 5.6, "").with_ticks(TickSpec::Fixed(rows.to_vec())),
    );
    spec.title_left = panel.title.clone();
    spec.grid = false;
    for region in &panel.regions {
        let (row, stroke) = match region.state {
            RegionState::Initial => (
                5.0,
                Stroke::exact(region.style.edge, region.style.edge_width * 1.2).dashed(&[4.0, 2.5]),
            ),
            RegionState::Grown | RegionState::BeforeTrim => (
                4.0,
                Stroke::exact(region.style.fill, 6.0)
                    .faded((region.style.fill_alpha * 2.25).min(1.0)),
            ),
            RegionState::Trimmed => (3.0, Stroke::exact(region.style.edge, 6.0)),
        };
        spec.marks.push(Mark::Segments {
            segments: region
                .slice
                .intervals
                .iter()
                .map(|[a, b]| [[*a, row], [*b, row]])
                .collect(),
            stroke,
        });
    }
    spec.marks.extend(sample_marks(panel, finite, |row| {
        let height = match panel.sample_classes[row] {
            C::Acceptable => 2.0,
            C::NotAcceptable | C::OutsideTrimmed => 1.0,
            C::ExcludedByOtherComponent | C::InsideEveryTrimmed => 0.0,
        };
        [panel.sample_points[[row, 0]], height]
    }));
    if panel.first_iteration {
        spec.marks.push(Mark::Text {
            x: Pos::Frac(0.5),
            y: Pos::Data(5.0),
            dx: 0.0,
            dy: 4.0,
            text: "no region before the first iteration".into(),
            anchor: Anchor::Middle,
            color: crate::style::NEUTRAL_COLOR,
            size: note_size,
            clip: true,
        });
    }
    spec
}

/// Build the 3D scene of one evolution panel of three coordinates.
///
/// Inputs: `panel` with three coordinates (the vertices and faces of each slice); `legend`, the
/// legend switch, title, states, and classes.
///
/// Output: a scene with the grown (or before-trim) and trimmed surfaces as triangles in the fill
/// color and opacity of their style (the region at the start is not drawn), the finite samples as
/// points in their colors, `axis_limits` equal to the panel limits (so the box axes span the
/// design-space range of each coordinate), `title` equal to the panel title, and legend entries
/// for the drawn states and classes. The legend title comes first, one legend entry per line, so
/// a title with line breaks fits a narrow figure. A key with a line break in its label (see
/// [`RegionState::label`] and [`EvolutionSampleClass::label`]) is one entry of two lines, which
/// [`crate::scene3d_svg`] writes one below the other. A first iteration adds the entry "no region
/// before the first iteration" ("region at the start not shown" otherwise) and "a sample drawn
/// over a surface can lie outside it". Render it with [`crate::scene3d_svg`], which writes the
/// panel title as the plot title. For a cube, as the two-coordinate panels have a square data
/// area, render it with `Camera3d::normalize_axes`: each axis then spans the same length.
///
/// Errors (`InvalidInput`): one or two coordinates (`use component_evolution_svg for one or two
/// coordinates`) and the panel validation of [`component_evolution_svg`].
pub fn component_evolution_scene(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
) -> Result<Scene3d> {
    let k = validate_panel(panel)?;
    if k != 3 {
        return Err(invalid(
            "use component_evolution_svg for one or two coordinates",
        ));
    }
    crate::diagnostic::label_check(&legend.title)?;
    // The box axes span the design-space ranges, so every iteration keeps one frame. The panel
    // title is the title of the scene.
    let mut scene = Scene3d {
        axis_limits: Some([panel.limits[0], panel.limits[1], panel.limits[2]]),
        title: panel.title.clone(),
        ..Scene3d::default()
    };
    for region in &panel.regions {
        if region.state == RegionState::Initial {
            continue;
        }
        for face in &region.slice.faces {
            if face.iter().any(|&v| v >= region.slice.vertices.len()) {
                return Err(invalid("slice faces must index slice vertices"));
            }
            scene.triangles.push(Triangle3d {
                points: face.map(|v| region.slice.vertices[v]),
                color: region.style.fill,
                opacity: region.style.fill_alpha,
                closed_surface: region.slice.closed_surface,
            });
        }
    }
    for row in 0..panel.sample_points.nrows() {
        let point = panel.sample_points.row(row);
        let (_, factor) = panel.sample_classes[row].marker();
        scene.points.push(Point3d {
            position: [point[0], point[1], point[2]],
            color: panel.sample_colors[row],
            radius: radius_of(panel.point_size * factor).clamp(1.0, 32.0),
        });
    }
    if legend.show {
        let note = |text: &str| SceneLegendEntry {
            label: text.into(),
            color: crate::style::NEUTRAL_COLOR,
            symbol: SceneSymbol::DottedLine,
        };
        // Each line of the title is a note entry of its own.
        for line in legend.title.lines().filter(|line| !line.is_empty()) {
            scene.legend.push(note(line));
        }
        for (text, style) in region_keys(panel, legend, false) {
            scene.legend.push(SceneLegendEntry {
                label: text,
                color: style.fill,
                symbol: SceneSymbol::Surface,
            });
        }
        for class in class_keys(panel, legend) {
            scene.legend.push(SceneLegendEntry {
                label: class.label().into(),
                color: class_color(panel, class),
                symbol: SceneSymbol::Point,
            });
        }
        scene.legend.push(note(if panel.first_iteration {
            "no region before the first iteration"
        } else {
            "region at the start not shown"
        }));
        scene
            .legend
            .push(note("a sample drawn over a surface can lie outside it"));
    }
    Ok(scene)
}

#[cfg(test)]
#[path = "../tests/private/evolution_legend_bounds.rs"]
mod evolution_legend_bounds;
