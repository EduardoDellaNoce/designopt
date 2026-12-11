// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Region-state evolution of one component and iteration of a component SSO run.

use crate::candidate::CandidateSliceData;
use crate::frame::GlyphPaint;
use crate::sso_frame::{
    Anchor, AxisSpec, FigureSpec, Fill, Key, Mark, Panel, PanelRow, Pos, Stroke, TickSpec,
};
use crate::style::{BLUE, MarkerShape, PHASE_EDGE_COLOR, darker_color};
use crate::{
    FigureOptions, Point3d, PointRole, Result, Scene3d, SceneLegendEntry, SceneMarker, SceneSymbol,
    SsoPhase, SvgPlot, Triangle3d, invalid,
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

    /// Return the state that a name selects under the rule of [`designopt_core::choice_names`],
    /// or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|state| designopt_core::choice_names::choice_name_matches(name, state.as_str()))
    }

    /// Return the legend label of the state: "region at the start", "region after
    /// growth\n(before trimming)", "region before trimming", or "region after trimming". The line
    /// break starts a second line of the legend entry. A single figure can merge the keys of equal
    /// drawings, and a series names the grown state with the label of `BeforeTrim` (see
    /// [`EvolutionLegend::states`]).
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

    /// Return the class that a name selects under the rule of [`designopt_core::choice_names`],
    /// or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|class| designopt_core::choice_names::choice_name_matches(name, class.as_str()))
    }

    /// Return the legend label of the class. The label of `ExcludedByOtherComponent` has a line
    /// break before "excluded", so the legend entry takes two lines; on one line, the label is
    /// wider than a series panel (305 pixels for two coordinates, 380 for three).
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
    /// darker edge), crosses, and an open triangle. A filled red mark gets a thin white outline
    /// instead. The panels and the legend keys take this one paint, so a key is the plotted mark.
    fn paint(self, color: [u8; 3]) -> GlyphPaint {
        let mut paint = self.class_paint(color);
        if color == crate::style::BAD_COLOR && paint.fill.is_some() {
            paint.edge = Some(([0xFF; 3], 0.5));
        }
        paint
    }

    /// Return the paint of the class in a color before the outline rule of [`Self::paint`].
    fn class_paint(self, color: [u8; 3]) -> GlyphPaint {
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
    /// Draw the legend. Default: `false`.
    pub show: bool,
    /// Legend title, such as the acceptability rule and, in a series, the component. A line break
    /// starts a new line. Default: empty.
    pub title: String,
    /// States to name; `None` names the states drawn in this panel and merges the keys of equal
    /// drawings (a single figure). `Some` names these states (a series): the grown and the
    /// before-trim state share one key, "region before trimming", at the place of the first of
    /// them, because a series names that region one way in every panel. A one-coordinate legend
    /// names no state, because the rows of the panel name them. Default: `None`.
    pub states: Option<Vec<RegionState>>,
    /// Classes to name; `None` names the classes drawn in this panel. Default: `None`.
    pub classes: Option<Vec<EvolutionSampleClass>>,
    /// Keys of the region layers, in place of the state keys: entry `i` names the region at
    /// index `i` of the panels, such as "candidate region" for a figure whose panel titles name
    /// the region stage, and "previous stage" for an outline of the region before the stage. Each
    /// key takes the style of the first panel of two coordinates that draws a region at that
    /// index. Empty names the states. Default: empty.
    pub region_labels: Vec<String>,
    /// Labels that replace the default label of a class, such as a stage figure whose region is
    /// not a trimmed region. A class without an entry keys with [`EvolutionSampleClass::label`].
    /// Default: none.
    pub class_labels: Vec<(EvolutionSampleClass, String)>,
    /// Notes below the panels, in the note style of the figure, such as the label rule of the
    /// samples. A note wraps at the figure width; a line break starts a new line. Notes are drawn
    /// also when `show` is false. Default: none.
    pub notes: Vec<String>,
}

impl EvolutionLegend {
    /// Check every text of the legend: the title, the region and class labels, and the notes.
    fn validate(&self) -> Result<()> {
        [&self.title]
            .into_iter()
            .chain(&self.region_labels)
            .chain(self.class_labels.iter().map(|(_, label)| label))
            .chain(&self.notes)
            .try_for_each(|text| crate::diagnostic::label_check(text))
    }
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

/// Return the legend region keys of the panels of one figure, with the merges of equal drawings
/// of a single panel: "region after trimming\n(trimming removed nothing visible)" and "region at
/// the start\nand before trimming".
///
/// A series (`legend.states` is `Some`, or a figure of several panels) names the region before
/// trimming one way in every panel, "region before trimming", so the grown state of an exploration
/// iteration and the before-trim state of a consolidation iteration share one key. That key sits
/// at the place of the first of the two listed states. The style of each key comes from the first
/// panel that draws its state, else from the default style of the state. A figure of several
/// panels without `legend.states` lists the states that its panels draw.
fn region_keys(
    panels: &[EvolutionPanel],
    legend: &EvolutionLegend,
    two: bool,
) -> Vec<(String, RegionStyle)> {
    let find = |state: RegionState| {
        panels
            .iter()
            .find_map(|panel| panel.regions.iter().find(|r| r.state == state))
    };
    let listed = legend.states.clone().or_else(|| {
        (panels.len() > 1).then(|| {
            RegionState::ALL
                .into_iter()
                .filter(|&state| find(state).is_some())
                .collect()
        })
    });
    let mut keys = Vec::new();
    match &listed {
        Some(states) => {
            let before_trim =
                |state: &RegionState| matches!(state, RegionState::Grown | RegionState::BeforeTrim);
            let mut before_trim_named = false;
            for state in states {
                let (label, style) = match state {
                    RegionState::Initial if two => (
                        RegionState::Initial.label(),
                        find(RegionState::Initial)
                            .map_or_else(RegionStyle::initial, |r| r.style.clone()),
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
                        find(RegionState::Trimmed)
                            .map_or_else(RegionStyle::trimmed, |r| r.style.clone()),
                    ),
                };
                keys.push((label.to_string(), style));
            }
        }
        None => {
            let panel = &panels[0];
            let find = |state: RegionState| panel.regions.iter().find(|r| r.state == state);
            let grown = find(RegionState::Grown).or_else(|| find(RegionState::BeforeTrim));
            let trimmed = find(RegionState::Trimmed);
            let initial = find(RegionState::Initial);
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

/// Return the legend label of a class: the replacement of the legend, or the class default.
fn class_label(legend: &EvolutionLegend, class: EvolutionSampleClass) -> String {
    legend
        .class_labels
        .iter()
        .find(|(key, _)| *key == class)
        .map_or_else(|| class.label().to_owned(), |(_, label)| label.clone())
}

/// Return the legend sample classes of the panels of one figure.
fn class_keys(panels: &[EvolutionPanel], legend: &EvolutionLegend) -> Vec<EvolutionSampleClass> {
    match &legend.classes {
        Some(classes) => classes.clone(),
        None => EvolutionSampleClass::ALL
            .into_iter()
            .filter(|class| {
                panels
                    .iter()
                    .any(|panel| panel.sample_classes.contains(class))
            })
            .collect(),
    }
}

/// Return the color of the first sample of a class in the panels, or the class default.
fn class_color(panels: &[EvolutionPanel], class: EvolutionSampleClass) -> [u8; 3] {
    panels
        .iter()
        .find_map(|panel| {
            panel
                .sample_classes
                .iter()
                .position(|c| *c == class)
                .map(|index| panel.sample_colors[index])
        })
        .unwrap_or(if class == EvolutionSampleClass::Acceptable {
            crate::style::GOOD_COLOR
        } else {
            crate::style::BAD_COLOR
        })
}

/// Draw one evolution panel of one or two coordinates as SVG: the regions of one component in one
/// iteration of a component SSO run, and the evaluated samples by class.
///
/// The panel shows the region at the start of the iteration (dashed outline), the region after
/// growth or before trimming (light fill), the region after trimming (darker fill), and the
/// samples. The function draws supplied geometry and classes only; it queries no model and
/// classifies nothing. [`EvolutionPanel::grid_svg`] draws several panels under one legend, and
/// [`component_evolution_scene`] draws three coordinates. The axis labels and limits come from the
/// panel; `figure` gives the size, `max_points`, the text sizes, and the interpreter. The note of a
/// first iteration takes `figure.text_font_size`, the legend `figure.legend_font_size`, and the
/// panel title 14/16 of `figure.label_font_size`.
///
/// Two coordinates draw, in a square data area over the panel limits (the largest square that fits
/// the figure, centered), each region as its filled slice triangles with its outline (the edges
/// used by one triangle only), the samples by class, and "no region before the first iteration" in
/// two lines at the top center of a first iteration. Every mark is clipped to the data area. One
/// coordinate draws one row per state (rows 5 to 3: at the start, after growth or before trimming,
/// after trimming) and three sample rows (2: acceptable; 1: not acceptable outside the trimmed
/// region, or with the trimmed regions not retained; 0: not acceptable inside the trimmed region),
/// each row named with its count of samples. The legend above the panel wraps its title to the
/// figure width, then lists the region keys (two coordinates only, because the rows of one
/// coordinate name the states) and the sample classes; a key with a line break in its label takes
/// one legend row per line. The legend takes [`component_evolution_legend_height`] pixels of the
/// fixed figure height. `plotted` counts the finite sample rows and `skipped` the others.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for:
/// - three coordinates (use [`component_evolution_scene`]);
/// - a panel that fails validation: a coordinate count outside 1 to 3 or other than every slice
///   dimension, label count, limit count, and sample column count; limits that are not finite and ordered; not one
///   class and color per sample; a point size that is not finite and positive; a style opacity
///   outside `[0, 1]` or an edge width that is not positive; a label over 4096 bytes or with a
///   character that XML 1.0 forbids;
/// - a legend title, region label, class label, or note over 4096 bytes or with a character that
///   XML 1.0 forbids;
/// - more sample rows than `figure.max_points` or invalid `figure`;
/// - text sizes whose margins leave no data area inside the figure width or make the figure
///   taller than 4294967295 pixels ("figure is too small for its text sizes").
///
/// # Notes
///
/// Acceptability belongs to the whole design, while the regions belong to one component. A not
/// acceptable sample can therefore lie inside the trimmed region of this component when another
/// component's trimmed region excludes it, or when every trimmed region contains it (the trimming
/// kept a bad design). The sample classes ([`EvolutionSampleClass`]) name these cases, so the
/// figure does not suggest that the region of one component decides acceptability on its own.
pub fn component_evolution_svg(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    EvolutionPanel::grid_svg(std::slice::from_ref(panel), 1, legend, figure)
}

impl EvolutionPanel {
    /// Draw evolution panels of one or two coordinates as one figure: rows of `columns` panels
    /// below one legend, with one count note.
    ///
    /// Each panel is drawn as [`component_evolution_svg`] draws it, so a series of iterations or
    /// of lesson steps reads as small multiples. The legend above the grid names the region states
    /// and sample classes of all panels ([`EvolutionLegend`]); without `legend.states`, a figure of
    /// several panels names every state that its panels draw, with the series key "region before
    /// trimming". Every row gets the same data height, and two-coordinate panels keep a square
    /// data area, so all panels of a full grid have one size and their frames align. A last row
    /// with fewer panels than `columns` spreads its panels over the figure width.
    ///
    /// Inputs: `panels`, one to 64 panels that all have one or all have two coordinates;
    /// `columns`, in `1..=panels.len()`; `legend`; `figure`, whose `width` and `height` are the
    /// size of the whole figure. Output: the figure; `plotted` counts the finite sample rows of all
    /// panels and `skipped` the others.
    ///
    /// # Errors
    ///
    /// [`crate::DesignOptError::InvalidInput`] for the errors of [`component_evolution_svg`] for
    /// any panel, panels with different coordinate counts, a panel count outside 1 to 64 or a
    /// column count outside `1..=panels.len()`, and more sample rows in all panels than
    /// `figure.max_points`.
    pub fn grid_svg(
        panels: &[EvolutionPanel],
        columns: usize,
        legend: &EvolutionLegend,
        figure: &FigureOptions,
    ) -> Result<SvgPlot> {
        figure.validate()?;
        if panels.is_empty() || panels.len() > 64 || columns == 0 || columns > panels.len() {
            return Err(invalid(
                "an evolution grid needs one to 64 panels and a column count in 1..=panels",
            ));
        }
        legend.validate()?;
        let mut k = 0;
        for panel in panels {
            let count = validate_panel(panel)?;
            if count == 3 {
                return Err(invalid(
                    "use component_evolution_scene for three coordinates",
                ));
            }
            if k != 0 && count != k {
                return Err(invalid(
                    "the panels of an evolution grid need one coordinate count",
                ));
            }
            k = count;
        }
        let rows: usize = panels.iter().map(|panel| panel.sample_points.nrows()).sum();
        if rows > figure.max_points {
            return Err(invalid("evolution samples exceed max_points"));
        }
        let mut plotted = 0;
        let mut panel_rows = Vec::new();
        // Panels over the same two axes share them: tick labels and axis labels only on the left
        // column and below the lowest panel of each column, so the panels can be larger.
        let shared = k == 2
            && panels.iter().all(|panel| {
                panel.limits == panels[0].limits && panel.axis_labels == panels[0].axis_labels
            });
        for (index, chunk) in panels.chunks(columns).enumerate() {
            let mut specs = Vec::new();
            for (offset, panel) in chunk.iter().enumerate() {
                let finite: Vec<bool> = (0..panel.sample_points.nrows())
                    .map(|r| panel.sample_points.row(r).iter().all(|v| v.is_finite()))
                    .collect();
                plotted += finite.iter().filter(|&&f| f).count();
                let mut spec = if k == 2 {
                    two_coordinate_panel(panel, &finite, figure.text_font_size)
                } else {
                    one_coordinate_panel(panel, &finite, figure.text_font_size)
                };
                if shared {
                    if offset > 0 {
                        spec.y = spec.y.unlabeled();
                        spec.y.label.clear();
                    }
                    if (index + 1) * columns + offset < panels.len() {
                        spec.x = spec.x.unlabeled();
                        spec.x.label.clear();
                    }
                }
                specs.push(spec);
            }
            panel_rows.push(PanelRow {
                height: 200.0,
                panels: specs,
                weights: Vec::new(),
                gap: if index == 0 { 0.0 } else { 6.0 },
                heading: String::new(),
            });
        }
        let spec = FigureSpec {
            width: f64::from(figure.width),
            title: figure.title.clone(),
            legend: legend_keys(panels, legend, k == 2, figure),
            rows: panel_rows,
            notes: legend.notes.clone(),
            // Panels can show the same samples again (one batch at several stages), so the sum
            // over the panels counts drawn marks, not distinct samples.
            items: "marks",
            plotted,
            skipped: rows - plotted,
            fixed_height: Some(f64::from(figure.height)),
            text: figure.text(),
            options: Default::default(),
        };
        crate::projection::render_square_grid(&spec, false)
    }
}

/// Return the height in pixels that the legend of [`component_evolution_svg`] takes from a figure
/// of fixed height.
///
/// The inputs are those of `component_evolution_svg(panel, legend, figure)`. The result is the
/// height of the legend rows of that figure, title lines included, from the layout code of the
/// renderer: each legend row takes 1.5 times `figure.legend_font_size` per line of its entry
/// with the most lines, and the rows wrap at `figure.width`. It is zero when `legend.show` is
/// false. The figure height is fixed, so the legend reduces the data height by this value. A
/// caller that sizes a figure of [`EvolutionPanel::grid_svg`] passes the figure width: the grid
/// legend of the same panels and states has this height. A count of label lines overestimates the
/// height, because the layout packs several keys into one row of a wide figure.
///
/// # Errors
///
/// The input errors of [`component_evolution_svg`].
pub fn component_evolution_legend_height(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    figure: &FigureOptions,
) -> Result<f64> {
    let k = validate_svg_inputs(panel, legend, figure)?;
    Ok(crate::sso_frame::legend_rows_height(
        &legend_keys(std::slice::from_ref(panel), legend, k == 2, figure),
        f64::from(figure.width),
        figure.text(),
    ))
}

/// Check the inputs of [`component_evolution_svg`] and return the coordinate count, one or two.
///
/// Errors (`InvalidInput`): the errors that `component_evolution_svg` documents.
fn validate_svg_inputs(
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    figure: &FigureOptions,
) -> Result<usize> {
    figure.validate()?;
    let k = validate_panel(panel)?;
    if k == 3 {
        return Err(invalid(
            "use component_evolution_scene for three coordinates",
        ));
    }
    legend.validate()?;
    if panel.sample_points.nrows() > figure.max_points {
        return Err(invalid("evolution samples exceed max_points"));
    }
    Ok(k)
}

/// Return the legend entries of a one- or two-coordinate evolution figure, none when
/// `legend.show` is false.
///
/// Inputs: the validated panels and legend, `two` (two coordinates), and the figure options, whose
/// width and legend size wrap the title. Output: the title lines, then the region keys (two
/// coordinates only, see [`region_keys`]), then the sample classes.
fn legend_keys(
    panels: &[EvolutionPanel],
    legend: &EvolutionLegend,
    two: bool,
    figure: &FigureOptions,
) -> Vec<Key> {
    let mut keys: Vec<Key> = Vec::new();
    if !legend.show {
        return keys;
    }
    if !legend.title.is_empty() {
        // A long title wraps into lines that fit the figure, so no word is cut off.
        for line in crate::sso_frame::wrap(
            &legend.title,
            f64::from(figure.width) - 40.0,
            figure.legend_font_size,
        ) {
            keys.push(Key::Header { text: line });
            keys.push(Key::Break);
        }
    }
    // The rows of one coordinate name the region states, so its legend lists no region key.
    let layer_keys = two && !legend.region_labels.is_empty();
    if layer_keys {
        for (index, label) in legend.region_labels.iter().enumerate() {
            let Some(region) = panels.iter().find_map(|panel| panel.regions.get(index)) else {
                continue;
            };
            keys.push(Key::Patch {
                text: label.clone(),
                fill: Fill {
                    color: (region.style.fill_alpha > 0.0).then_some(region.style.fill),
                    opacity: region.style.fill_alpha.max(0.0),
                    hatch: None,
                    hatch_color: region.style.edge,
                    edge: Some(edge_stroke(&region.style)),
                },
            });
        }
    }
    if two && !layer_keys {
        for (text, style) in region_keys(panels, legend, two) {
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
    }
    // A single region key shares its row with the sample classes.
    if two && !layer_keys {
        keys.push(Key::Break);
    }
    // A key glyph has the size of the markers of the first panel.
    let point_size = panels.first().map_or(0.0, |panel| panel.point_size);
    for class in class_keys(panels, legend) {
        let (shape, factor) = class.marker();
        keys.push(Key::Glyph {
            text: class_label(legend, class),
            shape,
            paint: class.paint(class_color(panels, class)),
            radius: radius_of(
                point_size * factor * crate::projection::matplotlib_area_factor(shape),
            ),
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
pub(crate) fn boundary_edges(triangles: &[[[f64; 2]; 3]]) -> Vec<[[f64; 2]; 2]> {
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

/// Join boundary edges into polylines and remove the steps of the grid classification.
///
/// The slice triangles come from a grid classification, so their boundary is a chain of edges
/// shorter than a grid cell. Where the interpolated crossing moves between grid rows, the chain
/// makes steps of less than a pixel. Drawn as separate segments, these steps look like short
/// ticks along the edge, and a dash pattern restarts at every short edge, so a dashed outline
/// draws solid. Each chain becomes one polyline (closed loops repeat their first point), and the
/// Douglas-Peucker simplification removes every vertex closer than about one pixel of a
/// 300-pixel data area to the simplified line. Corners larger than that stay.
///
/// `spans` are the displayed widths of the x and y axes in data units. The simplification
/// measures distances in fractions of these widths, so an axis with a small span keeps its
/// corners when the other axis spans much more.
pub(crate) fn outline_paths(edges: &[[[f64; 2]; 2]], spans: [f64; 2]) -> Vec<Vec<[f64; 2]>> {
    let tolerance: f64 = 0.003;
    let scale = spans.map(|span| {
        if span.is_finite() && span > 0.0 {
            span
        } else {
            1.0
        }
    });
    // A local origin keeps the endpoint keys small when the coordinates have a large offset.
    let origin = edges.first().map_or([0.0, 0.0], |edge| edge[0]);
    let edges: Vec<[[f64; 2]; 2]> = edges
        .iter()
        .map(|edge| edge.map(|p| [(p[0] - origin[0]) / scale[0], (p[1] - origin[1]) / scale[1]]))
        .collect();
    // Endpoints match within a small fraction of the tolerance.
    let quantum = (tolerance * 1e-3).max(f64::MIN_POSITIVE);
    let key = |p: [f64; 2]| {
        (
            (p[0] / quantum).round() as i64,
            (p[1] / quantum).round() as i64,
        )
    };
    // Two triangles whose shared side differs in the last bits leave that side twice in `edges`.
    // At the tolerance it is one interior side: an even count of equal sides is interior, so
    // only sides of odd count (and of positive length) stay on the boundary.
    let undirected = |[p, q]: [[f64; 2]; 2]| {
        let (a, b) = (key(p), key(q));
        if a <= b { (a, b) } else { (b, a) }
    };
    let mut counts = std::collections::HashMap::<_, usize>::new();
    for edge in &edges {
        *counts.entry(undirected(*edge)).or_default() += 1;
    }
    let mut kept: Vec<[[f64; 2]; 2]> = Vec::new();
    for edge in &edges {
        let side = undirected(*edge);
        if side.0 != side.1 && counts.get(&side).is_some_and(|count| count % 2 == 1) {
            counts.remove(&side);
            kept.push(*edge);
        }
    }
    let edges = kept.as_slice();
    let mut ends: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::new();
    for (index, [p, q]) in edges.iter().enumerate() {
        ends.entry(key(*p)).or_default().push(index);
        ends.entry(key(*q)).or_default().push(index);
    }
    let mut used = vec![false; edges.len()];
    let mut paths = Vec::new();
    for start in 0..edges.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut path = vec![edges[start][0], edges[start][1]];
        // Extend the chain at its end, then at its start, until no unused edge continues it.
        for _ in 0..2 {
            loop {
                let last = *path.last().expect("a path has points");
                let next = ends
                    .get(&key(last))
                    .and_then(|list| list.iter().copied().find(|&index| !used[index]));
                let Some(index) = next else { break };
                used[index] = true;
                let [p, q] = edges[index];
                path.push(if key(p) == key(last) { q } else { p });
            }
            path.reverse();
        }
        let path = simplified(&path, tolerance);
        paths.push(
            path.into_iter()
                .map(|p| [p[0] * scale[0] + origin[0], p[1] * scale[1] + origin[1]])
                .collect(),
        );
    }
    paths
}

/// Return the Douglas-Peucker simplification of a polyline: the ends stay, and an inner vertex
/// stays only when it lies farther than `tolerance` from the line through the kept vertices.
fn simplified(points: &[[f64; 2]], tolerance: f64) -> Vec<[f64; 2]> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let first = points[0];
    let last = points[points.len() - 1];
    let length = (last[0] - first[0]).hypot(last[1] - first[1]);
    // A closed loop has no line between its equal ends: measure from its first point.
    let distance = |p: [f64; 2]| {
        if length <= tolerance {
            (p[0] - first[0]).hypot(p[1] - first[1])
        } else {
            let (dx, dy) = (last[0] - first[0], last[1] - first[1]);
            ((p[0] - first[0]) * dy - (p[1] - first[1]) * dx).abs() / length
        }
    };
    let (far, largest) = (1..points.len() - 1)
        .map(|index| (index, distance(points[index])))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("three points have an inner vertex");
    if largest <= tolerance {
        return vec![first, last];
    }
    let mut head = simplified(&points[..=far], tolerance);
    head.pop();
    head.extend(simplified(&points[far..], tolerance));
    head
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
            let paint = class.paint(color);
            let radius = radius_of(
                panel.point_size * factor * crate::projection::matplotlib_area_factor(shape),
            );
            if paint.fill.is_none() && class != EvolutionSampleClass::NotAcceptable {
                // A white halo keeps an open or stroke mark of an iteration visible on the blue
                // region fills, as DesignOptPy draws it. The plain not acceptable class of a
                // lesson stage has no trimmed regions to tell apart and draws plain crosses: their
                // halos would cut the region outline and the fill in a dense panel.
                let width = paint.edge.map_or(1.0, |(_, width)| width);
                marks.push(Mark::Glyphs {
                    points: vec![position(row)],
                    shape,
                    radius,
                    paint: GlyphPaint {
                        fill: None,
                        edge: Some(([0xFF; 3], width + 2.4)),
                        opacity: 1.0,
                    },
                });
            }
            marks.push(Mark::Glyphs {
                points: vec![position(row)],
                shape,
                radius,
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
    // About five tick steps on both axes, as DesignOptPy draws them, so equal ranges get equal
    // ticks (5 for [-6, 6], 0.2 for [0, 1]).
    for axis in [&mut spec.x, &mut spec.y] {
        let ticks = crate::frame::Ticks::new(
            crate::Axis {
                low: axis.low,
                high: axis.high,
            },
            5,
            false,
        );
        // Labels with a shared power-of-ten factor keep the automatic rule.
        if ticks.factor.is_none() {
            axis.ticks = TickSpec::Fixed(ticks.values.into_iter().zip(ticks.labels).collect());
        }
    }
    for region in &panel.regions {
        if region.style.fill_alpha > 0.0 {
            spec.marks.push(Mark::Triangles {
                triangles: region.slice.filled_triangles.clone(),
                fill: Fill::plain(region.style.fill, region.style.fill_alpha),
            });
        }
        let spans = [
            panel.limits[0][1] - panel.limits[0][0],
            panel.limits[1][1] - panel.limits[1][0],
        ];
        for points in outline_paths(&boundary_edges(&region.slice.filled_triangles), spans) {
            spec.marks.push(Mark::Line {
                points,
                stroke: edge_stroke(&region.style),
            });
        }
    }
    spec.marks.extend(sample_marks(panel, finite, |row| {
        [panel.sample_points[[row, 0]], panel.sample_points[[row, 1]]]
    }));
    if panel.first_iteration {
        // Two lines keep the note inside the narrow square data area of a grid panel.
        for (line, text) in ["no region before", "the first iteration"]
            .into_iter()
            .enumerate()
        {
            spec.marks.push(Mark::Text {
                x: Pos::Frac(0.5),
                y: Pos::Frac(1.0),
                dx: 0.0,
                dy: 16.0 + 1.25 * note_size * line as f64,
                text: text.into(),
                anchor: Anchor::Middle,
                color: crate::style::NEUTRAL_COLOR,
                size: note_size,
                clip: true,
            });
        }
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
/// `panel` has three coordinates (the vertices and faces of each slice). The result is a scene
/// with the grown (or before-trim) and trimmed surfaces as triangles in the fill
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
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for one or two coordinates (use
/// [`component_evolution_svg`]) and for the panel and legend validation of
/// [`component_evolution_svg`].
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
    legend.validate()?;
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
        let (shape, factor) = panel.sample_classes[row].marker();
        scene.points.push(Point3d {
            position: [point[0], point[1], point[2]],
            color: panel.sample_colors[row],
            radius: radius_of(panel.point_size * factor).clamp(1.0, 32.0),
            opacity: 1.0,
            marker: if shape == MarkerShape::Cross {
                SceneMarker::Cross
            } else {
                SceneMarker::Disc
            },
            role: PointRole::Design,
        });
    }
    if legend.show {
        let note = |text: &str| SceneLegendEntry {
            label: text.into(),
            color: crate::style::NEUTRAL_COLOR,
            symbol: SceneSymbol::DottedLine,
            count: false,
        };
        // Each line of the title is a note entry of its own.
        for line in legend.title.lines().filter(|line| !line.is_empty()) {
            scene.legend.push(note(line));
        }
        for (text, style) in region_keys(std::slice::from_ref(panel), legend, false) {
            scene.legend.push(SceneLegendEntry {
                label: text,
                color: style.fill,
                symbol: SceneSymbol::Surface,
                count: false,
            });
        }
        for class in class_keys(std::slice::from_ref(panel), legend) {
            scene.legend.push(SceneLegendEntry {
                label: class_label(legend, class),
                color: class_color(std::slice::from_ref(panel), class),
                symbol: SceneSymbol::Point,
                count: true,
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

#[cfg(test)]
#[path = "../tests/private/outline_simplification.rs"]
mod outline_simplification;
