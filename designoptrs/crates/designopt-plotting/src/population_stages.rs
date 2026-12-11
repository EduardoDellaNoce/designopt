// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Stage views of population optimizers: differential evolution, genetic algorithm, and
//! particle swarm.

mod render;

pub(crate) use render::edge_glyphs_svg;
pub use render::population_stage_svg;

use crate::{Result, invalid, invalid_xml_character};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis};

/// Largest number of coordinate pairs, one row of four panels each, that a differential-evolution
/// or genetic-algorithm view shows without `selected_pairs`.
pub const MAX_STAGE_PAIR_ROWS: usize = 3;

/// Largest number of coordinate-pair panels that a particle-swarm view shows without
/// `selected_pairs`.
pub const MAX_SWARM_PANELS: usize = 9;

/// Largest number of targets, couples, or particles whose connector lines or velocity arrows a
/// panel draws. Larger counts draw an evenly spaced sample.
pub const MAX_CONNECTED_GROUPS: usize = 12;

/// Distance within which designs count as one stack, as a fraction of the bound range of each
/// plotted coordinate, or of the shown axis range when the axes are zoomed and that range is
/// smaller.
pub const STACK_TOLERANCE: f64 = 0.005;

/// Largest number of named ring groups of the highlighted decision in one panel.
const HIGHLIGHT_NAMES: usize = 4;
/// Largest central spread of the designs, as a fraction of the display range of a variable, that
/// zooms the variable in a static view: one third, so a population that fills a third of a
/// panel or less gets the panel.
const ZOOM_SPAN: f64 = 1.0 / 3.0;
/// Display margin around the design bounds, as a fraction of each span.
const DESIGN_MARGIN: f64 = 0.03;
/// Display margin around observed populations, as a fraction of each span.
const OBSERVED_MARGIN: f64 = 0.05;
/// Largest ratio of two design spans that still gets one screen scale in a panel.
const EQUAL_SCALE_SPAN_RATIO: f64 = 4.0;
/// Largest number of panels or grid cells of one view.
const MAX_PANELS: usize = 64;
/// Footnote of every stage view that shows a stack note: what a stack count includes.
/// Footnote of the differential-evolution views: the rule of binomial recombination, which the
/// recombination panel shows only as a displacement from target to trial.
const RECOMBINATION_NOTE: &str = "recombination: each trial coordinate comes from the donor vector or from the target; at least one comes from the donor vector";
const STACK_FOOTNOTE: &str = "stack counts: n ... here = n designs within 0.5 % of the axis range (or of the bound range, if shorter) of the most crowded point, in both coordinates";
/// Footnote of the differential-evolution views that states the donor rule. The projection onto
/// the bounds can change the length and the direction of the step, so the step arrow, which ends
/// at the recorded donor vector, is not always F times the difference.
const DONOR_NOTE: &str =
    r"donor vector: $x_{r1} + F\,(x_{r2} - x_{r3})$, projected onto the bounds";
/// Layers of genetic-algorithm candidates that the zoom of one stage leaves out. A mutation can
/// move a candidate across the whole domain; the highlighted candidates keep their squares, so the
/// zoom of the mutation and survivor stages shows the decision of the highlighted couple and marks
/// the far candidates with edge glyphs.
const CANDIDATE_LAYERS: [&str; 3] = ["mutated candidate", "candidate discarded", "candidate kept"];

/// Population optimizer whose stages a view draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopulationStage {
    /// Differential evolution: donor selection, donor vectors, recombination, survivor selection.
    DifferentialEvolution,
    /// Genetic algorithm: parent selection, crossover, mutation, survivor selection.
    GeneticAlgorithm,
    /// Particle swarm: current and next swarm, best positions, and velocities in one panel.
    ParticleSwarm,
}

impl PopulationStage {
    /// Return the canonical stage name: `differential_evolution`, `genetic_algorithm`, or
    /// `particle_swarm`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DifferentialEvolution => "differential_evolution",
            Self::GeneticAlgorithm => "genetic_algorithm",
            Self::ParticleSwarm => "particle_swarm",
        }
    }

    /// Return the stage that a name selects, or `None`.
    ///
    /// The name matches under the choice-name rule of [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            [
                "differential_evolution",
                "genetic_algorithm",
                "particle_swarm"
            ]
        ) {
            Some("differential_evolution") => Some(Self::DifferentialEvolution),
            Some("genetic_algorithm") => Some(Self::GeneticAlgorithm),
            Some("particle_swarm") => Some(Self::ParticleSwarm),
            _ => None,
        }
    }

    /// Return the method words of the view title: `Differential evolution`,
    /// `Genetic algorithm`, or `Particle swarm`.
    pub const fn method_name(self) -> &'static str {
        match self {
            Self::DifferentialEvolution => "Differential evolution",
            Self::GeneticAlgorithm => "Genetic algorithm",
            Self::ParticleSwarm => "Particle swarm",
        }
    }

    /// Return the headings of the stage panels of one pair, in panel order; particle swarm has
    /// one panel per pair and no heading.
    const fn headings(self) -> &'static [&'static str] {
        match self {
            Self::DifferentialEvolution => &[
                "1. donor selection",
                r"2. donor vectors: $x_{r1} + F\,(x_{r2} - x_{r3})$",
                "3. recombination",
                "4. survivor selection",
            ],
            Self::GeneticAlgorithm => &[
                "1. parent selection",
                "2. crossover",
                "3. mutation",
                "4. survivor selection",
            ],
            Self::ParticleSwarm => &[],
        }
    }

    /// Return the number of panels of one coordinate pair: four stages, or one swarm panel.
    const fn panels_per_pair(self) -> usize {
        match self {
            Self::ParticleSwarm => 1,
            _ => 4,
        }
    }
}

/// Saved evidence of one completed generation, borrowed from the result of a run.
///
/// Every array has one design per row and one column per design variable. Indices are zero-based
/// rows of `starting_population`. The variant gives the stage of the view.
#[derive(Debug, Clone)]
pub enum PopulationStageRecord<'a> {
    /// One differential-evolution generation.
    DifferentialEvolution {
        /// One-based generation number of the run, as retained (it can skip numbers).
        iteration: usize,
        /// Population before the generation, `n` rows.
        starting_population: ArrayView2<'a, f64>,
        /// The three donor members of each target, one row per target.
        donor_indices: &'a [[usize; 3]],
        /// Donor vector of each target, `n` rows.
        donor_vectors: ArrayView2<'a, f64>,
        /// Trial vector of each target after crossover, `n` rows.
        trial_vectors: ArrayView2<'a, f64>,
        /// True where the trial replaced its target, one entry per target.
        accepted: &'a [bool],
    },
    /// One genetic-algorithm generation.
    GeneticAlgorithm {
        /// One-based generation number of the run, as retained (it can skip numbers).
        iteration: usize,
        /// Population before the generation, `n` rows.
        starting_population: ArrayView2<'a, f64>,
        /// The two parents of each couple. Couple `c` produced offspring rows `2c` and `2c + 1`;
        /// zero couples are allowed.
        parent_indices: &'a [[usize; 2]],
        /// Designs after crossover and before mutation, `n` rows.
        offspring: ArrayView2<'a, f64>,
        /// Designs after mutation (the candidates of survivor selection), `n` rows.
        mutated: ArrayView2<'a, f64>,
        /// True for the rows that crossover changed, one entry per row.
        crossover_is_offspring: &'a [bool],
        /// True for the rows that mutation changed, one entry per row.
        mutation_is_mutated: &'a [bool],
        /// True where the candidate replaced the member of its row, one entry per row.
        survivor_is_new: &'a [bool],
    },
    /// One particle-swarm generation.
    ParticleSwarm {
        /// One-based generation number of the run, as retained (it can skip numbers).
        iteration: usize,
        /// Positions before the move, `n` rows.
        starting_population: ArrayView2<'a, f64>,
        /// Positions after the move (the next swarm), `n` rows.
        population: ArrayView2<'a, f64>,
        /// Displacement of each particle in design units, `n` rows.
        velocities: ArrayView2<'a, f64>,
        /// Personal best positions used by the move, `n` rows.
        starting_personal_best_positions: ArrayView2<'a, f64>,
        /// Global best position used by the move, or `None` before any finite observation.
        starting_global_best_position: Option<ArrayView1<'a, f64>>,
    },
}

impl<'a> PopulationStageRecord<'a> {
    /// Return the stage of the record, from its variant.
    pub fn stage(&self) -> PopulationStage {
        match self {
            Self::DifferentialEvolution { .. } => PopulationStage::DifferentialEvolution,
            Self::GeneticAlgorithm { .. } => PopulationStage::GeneticAlgorithm,
            Self::ParticleSwarm { .. } => PopulationStage::ParticleSwarm,
        }
    }

    /// Return the one-based generation number of the record.
    pub fn iteration(&self) -> usize {
        match self {
            Self::DifferentialEvolution { iteration, .. }
            | Self::GeneticAlgorithm { iteration, .. }
            | Self::ParticleSwarm { iteration, .. } => *iteration,
        }
    }

    /// Return the population before the generation.
    fn starting_population(&self) -> ArrayView2<'a, f64> {
        match self {
            Self::DifferentialEvolution {
                starting_population,
                ..
            }
            | Self::GeneticAlgorithm {
                starting_population,
                ..
            }
            | Self::ParticleSwarm {
                starting_population,
                ..
            } => *starting_population,
        }
    }
}

/// Retained records of one population run and the populations that frame them.
#[derive(Debug, Clone)]
pub struct PopulationStageHistory<'a> {
    /// Lower design bounds, one finite value per design variable, at least two variables.
    pub lower: ArrayView1<'a, f64>,
    /// Upper design bounds, one finite value per design variable, `lower <= upper`.
    pub upper: ArrayView1<'a, f64>,
    /// Initial population of the run, or `None` when the result did not retain it. It sets the
    /// marker size and enters observed axis limits; the view never substitutes another population.
    pub initial_population: Option<ArrayView2<'a, f64>>,
    /// Final population of the run, or `None` when the result did not retain it. It enters
    /// observed axis limits only.
    pub final_population: Option<ArrayView2<'a, f64>>,
    /// Retained records of one algorithm, in history order. Each record is one animation frame.
    pub records: Vec<PopulationStageRecord<'a>>,
}

impl PopulationStageHistory<'_> {
    /// Return the number of animation frames: one per retained record.
    pub fn frame_count(&self) -> usize {
        self.records.len()
    }
}

/// Objective values on a grid of the two design variables of a two-variable problem: the
/// contour background of the stage panels.
#[derive(Debug, Clone)]
pub struct ObjectiveGrid {
    /// Strictly increasing finite nodes of design variable 0 (the horizontal axis), at least two.
    pub x: Vec<f64>,
    /// Strictly increasing finite nodes of design variable 1 (the vertical axis), at least two.
    pub y: Vec<f64>,
    /// Finite objective values, `values[(row_y, column_x)]`, shape `(y.len(), x.len())`.
    pub values: Array2<f64>,
}

/// Layout and display choices of a population stage view. Size, title, and marker budget come
/// from [`crate::FigureOptions`].
#[derive(Debug, Clone)]
pub struct PopulationStageOptions {
    /// One axis name per design variable; empty uses `$x_{1}$`, `$x_{2}$`, ... (one-based).
    /// Default: empty.
    pub variable_names: Vec<String>,
    /// True draws the bounds, widened by 3 % of each span, as axis limits, with a thin outline at
    /// the bounds; false uses the observed populations, widened by 5 % of each span. Animation
    /// frames use these limits; the static view can zoom (see [`population_stage_data`]).
    /// Default: `true`.
    pub use_design_space_as_axis_limits: bool,
    /// True draws grid lines at the ticks. Default: `true`.
    pub show_grid: bool,
    /// True draws the legends: one above each stage panel of the first pair (differential
    /// evolution, genetic algorithm) or one above the whole figure (particle swarm).
    /// Default: `true`.
    pub include_legend: bool,
    /// Rows of the particle-swarm panel grid, positive, or `None` to derive them. Other stages
    /// reject `Some`. Default: `None`.
    pub number_of_rows: Option<usize>,
    /// Columns of the particle-swarm panel grid, positive, or `None` to derive them. Other stages
    /// reject `Some`. Default: `None`.
    pub number_of_columns: Option<usize>,
    /// Zero-based coordinate pairs `[across, up]` to show, in this order (repeats allowed), or
    /// `None` for the first pairs up to [`MAX_STAGE_PAIR_ROWS`] or [`MAX_SWARM_PANELS`]. A single
    /// pair (selected, or the only pair of two variables) gives the four stages of differential
    /// evolution or the genetic algorithm a two-by-two grid. Default: `None`.
    pub selected_pairs: Option<Vec<[usize; 2]>>,
}

impl Default for PopulationStageOptions {
    /// Return generated names, bound limits, grid lines, legends, a derived panel grid, and the
    /// first pairs.
    fn default() -> Self {
        Self {
            variable_names: Vec::new(),
            use_design_space_as_axis_limits: true,
            show_grid: true,
            include_legend: true,
            number_of_rows: None,
            number_of_columns: None,
            selected_pairs: None,
        }
    }
}

impl PopulationStageOptions {
    /// Check the options that need no history: positive grid sizes, a nonempty `selected_pairs`
    /// with two distinct entries in each pair, and names of at most 4096 bytes of valid XML text.
    ///
    /// The record count, the variable count, and the stage are checked with the history by
    /// [`population_stage_data`].
    ///
    /// # Errors
    ///
    /// `InvalidInput` that names the option.
    pub fn validate(&self) -> Result<()> {
        if self.number_of_rows == Some(0) {
            return Err(invalid("number_of_rows must be positive"));
        }
        if self.number_of_columns == Some(0) {
            return Err(invalid("number_of_columns must be positive"));
        }
        if let Some(pairs) = &self.selected_pairs {
            check_selected_pairs(pairs, None)?;
        }
        if self
            .variable_names
            .iter()
            .any(|name| name.len() > 4096 || name.chars().any(invalid_xml_character))
        {
            return Err(invalid(
                "variable_names exceed 4096 bytes or contain invalid XML characters",
            ));
        }
        Ok(())
    }
}

/// Message of an invalid pair selection.
const PAIR_MESSAGE: &str = "selected_pairs must contain distinct valid zero-based coordinate pairs";

/// Check a selection of zero-based coordinate pairs, the one pair check of the crate.
///
/// Inputs: the pairs and, when known, the number of design variables. Output: `Ok` when the
/// selection is not empty and each pair holds two distinct indices below `dimension` (no range
/// check for `None`). Otherwise the input error [`PAIR_MESSAGE`]. An empty selection is an error,
/// because a selection asks for at least one panel.
pub(crate) fn check_selected_pairs(pairs: &[[usize; 2]], dimension: Option<usize>) -> Result<()> {
    let below = |index: usize| dimension.is_none_or(|d| index < d);
    if pairs.is_empty() || pairs.iter().any(|&[a, b]| a == b || !below(a) || !below(b)) {
        return Err(invalid(PAIR_MESSAGE));
    }
    Ok(())
}

/// Role of a ring of the highlighted decision. The role sets the ring shape and edge style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingRole {
    /// The traced target (differential evolution): solid circle.
    Target,
    /// A donor member, parent, or competing member: dashed circle.
    Member,
    /// The donor vector of the target: dotted circle.
    Donor,
    /// The trial vector of the target: solid square.
    Trial,
    /// A child of the traced couple: dotted circle.
    Child,
    /// A mutated candidate of the traced couple: solid square.
    Candidate,
    /// The traced particle before the move: solid circle.
    Now,
    /// The traced particle after the move: dashed circle.
    Next,
}

impl RingRole {
    /// Return the lowercase role name: `target`, `member`, `donor`, `trial`, `child`, `candidate`,
    /// `now`, or `next`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Member => "member",
            Self::Donor => "donor",
            Self::Trial => "trial",
            Self::Child => "child",
            Self::Candidate => "candidate",
            Self::Now => "now",
            Self::Next => "next",
        }
    }

    /// Return whether the ring is a square (trial, candidate) rather than a circle.
    pub const fn is_square(self) -> bool {
        matches!(self, Self::Trial | Self::Candidate)
    }

    /// Return the role of a ring from its name: the first word.
    fn of_name(name: &str) -> Self {
        let word = name.split(' ').next().unwrap_or_default();
        // The donor members of differential evolution are named r1, r2, and r3.
        if let Some(digits) = word.strip_prefix('r')
            && !digits.is_empty()
            && digits.chars().all(|c| c.is_ascii_digit())
        {
            return Self::Member;
        }
        match word {
            "member" | "parent" => Self::Member,
            "donor" => Self::Donor,
            "trial" => Self::Trial,
            "child" => Self::Child,
            "candidate" => Self::Candidate,
            "now" => Self::Now,
            "next" => Self::Next,
            _ => Self::Target,
        }
    }
}

/// Projected markers of one role in one panel.
#[derive(Debug, Clone)]
pub struct StageLayer {
    /// Role text, the legend text without a count, such as `population member` or `trial accepted`.
    pub role: String,
    /// Marker positions `[across, up]` in data units, in record row order; nonfinite positions
    /// stay in the list and are not drawn.
    pub points: Vec<[f64; 2]>,
}

/// Thin connector lines of one role that join related designs in one panel.
#[derive(Debug, Clone)]
pub struct StageConnectors {
    /// Role text, the legend text, such as `donor members, joined`.
    pub role: String,
    /// True for a dashed line (a couple without crossover).
    pub dashed: bool,
    /// Polylines in data units, each at least two points.
    pub polylines: Vec<Vec<[f64; 2]>>,
}

/// Arrows of one role in one panel.
#[derive(Debug, Clone)]
pub struct StageArrows {
    /// Role text, the legend text, such as `velocity (displacement)`.
    pub role: String,
    /// Arrows as `[start, end]` in data units.
    pub arrows: Vec<[[f64; 2]; 2]>,
}

/// One ring of the highlighted decision.
#[derive(Debug, Clone)]
pub struct HighlightRing {
    /// Ring position in data units.
    pub point: [f64; 2],
    /// Role, which sets the ring shape and edge style.
    pub role: RingRole,
    /// Name written beside the ring, or `None`. Rings that coincide in the projection (within 1 %
    /// of each axis span of the first ring of a group) share one name on the first ring: equal
    /// names read `"<name> (×<count>)"`, different names are joined by `", "`. At most four
    /// groups per panel are named.
    pub name: Option<String>,
}

/// The highlighted decision in one panel: dark links and rings.
#[derive(Debug, Clone)]
pub struct StageHighlight {
    /// Dark polylines in data units.
    pub links: Vec<Vec<[f64; 2]>>,
    /// True when the links are dashed: the pulls of a particle to its best positions, or the
    /// difference from `x_r3` to `x_r2` of a differential-evolution donor.
    pub dashed_links: bool,
    /// The step arrow `[start, end]`: the move of the traced particle (particle swarm), or the
    /// step from the base member `x_r1` to the donor of the target (differential evolution).
    pub step: Option<[[f64; 2]; 2]>,
    /// Rings in decision order.
    pub rings: Vec<HighlightRing>,
}

/// Count of the designs stacked on the most crowded point of a panel.
#[derive(Debug, Clone)]
pub struct StackNote {
    /// Note text, such as `74 kept, 26 discarded here`.
    pub text: String,
    /// Mean position of the stacked designs in data units, where the note points.
    pub at: [f64; 2],
}

/// One legend entry of a panel.
#[derive(Debug, Clone)]
pub struct StageLegendEntry {
    /// Entry text; survivor entries carry their count, such as `target kept: 57`.
    pub text: String,
    /// False when the entry has no marker with a finite position in this frame, or, for a
    /// connector set, no line of nonzero length; an animation frame draws it faded, and the
    /// static view removes it.
    pub present: bool,
}

/// One panel of a stage view.
#[derive(Debug, Clone)]
pub struct StagePanel {
    /// Zero-based grid cell in row-major order.
    pub cell: usize,
    /// Zero-based coordinate pair `[across, up]`.
    pub pair: [usize; 2],
    /// Stage heading (`1. donor selection`, ...) of the panels of the first pair; `None` otherwise.
    pub heading: Option<String>,
    /// Marker layers in legend order. The drawing puts kept designs and the global best on top.
    pub layers: Vec<StageLayer>,
    /// Connector sets in legend order.
    pub connectors: Vec<StageConnectors>,
    /// Arrow sets (the velocities of particle swarm).
    pub arrows: Vec<StageArrows>,
    /// Rings and links of the highlighted decision.
    pub highlight: StageHighlight,
    /// Stack count of the most crowded point, or `None` (panels without one, or no stack).
    pub stack_note: Option<StackNote>,
    /// Legend entries: marker layers, then connectors, then ring roles. Only the stage panels of
    /// the first pair have a legend. For particle swarm, the first panel holds the legend of the
    /// whole figure, which the drawing places above all panels.
    pub legend: Vec<StageLegendEntry>,
    /// Horizontal axis limits in data units.
    pub x_limits: (f64, f64),
    /// Vertical axis limits in data units.
    pub y_limits: (f64, f64),
    /// True when one data unit has the same screen length on both axes.
    pub equal_aspect: bool,
    /// True when a zoom window of the static view replaced the limits of either axis.
    pub zoomed: bool,
    /// Marker and ring positions outside a zoom window; empty without zoom. The drawing marks
    /// each with a small triangle on the nearest window edge, pointing outward, in the drawing of
    /// its marker.
    pub outside: Vec<[f64; 2]>,
}

/// Inspectable geometry of a population stage view: the numbers that [`population_stage_svg`]
/// draws.
#[derive(Debug, Clone)]
pub struct PopulationStageData {
    /// Stage of the records.
    pub stage: PopulationStage,
    /// One-based generation number of the drawn record.
    pub iteration: usize,
    /// Row count of the next population of the drawn record (the population size).
    pub population_size: usize,
    /// Coordinate pairs in panel order.
    pub pairs: Vec<[usize; 2]>,
    /// Panel grid `[rows, columns]`.
    pub grid: [usize; 2],
    /// Panels in cell order. Particle swarm leaves extra grid cells empty.
    pub panels: Vec<StagePanel>,
    /// Title lines: method, pair note, iteration, and population size; the highlighted decision.
    pub title: Vec<String>,
    /// Footnote lines above the stack footnote: the connector-sample note when not every decision
    /// is joined, the recombination rule of differential evolution, and the zoom line of the
    /// static view.
    pub notes: Vec<String>,
    /// Footnote that defines the stack counts. Frames always have it; the static view has it
    /// only when a panel shows a stack note.
    pub footnote: Option<String>,
    /// Zero-based variables whose axes the static view zoomed, ascending; empty without zoom.
    pub zoomed_variables: Vec<usize>,
    /// Number of markers outside the zoom windows of all panels.
    pub outside_markers: usize,
}

/// Return the geometry of one population stage view: the numbers that [`population_stage_svg`]
/// draws.
///
/// A stage view replays one retained generation of a population optimizer. Differential
/// evolution and the genetic algorithm get four panels per pair of design variables, one per stage
/// of a generation: donor selection, donor vectors, recombination, and survivor selection; or
/// parent selection, crossover, mutation, and survivor selection. Particle swarm gets one panel
/// per pair with the current and next swarm, the personal and global best positions, and the
/// velocity arrows. Dark rings and links trace one decision through every panel: the first target
/// whose trial was accepted, the first couple that crossed over, or the particle with the largest
/// velocity.
///
/// Each panel is a projection onto two design coordinates, so it hides the other coordinates. Two
/// designs that coincide in a panel can differ elsewhere. A binomial trial lies at its target, at
/// its donor, or at a corner of the box they span, depending on which of the two shown
/// coordinates came from the donor. The views draw the saved decisions of the run and never rerun
/// an operator, so the random draws of the run are shown as they happened. Hundreds of crossing
/// connector lines would hide the markers, so a panel joins the designs of at most
/// [`MAX_CONNECTED_GROUPS`] decisions, evenly spaced by index; the markers still show every
/// design, and a footnote says how many decisions are joined. A converged population sits on one
/// point and draws as one dot, so a stack note counts the designs within [`STACK_TOLERANCE`] of
/// the bound range of the most crowded point.
///
/// Inputs:
/// - `history`: bounds (at least two variables, finite, `lower <= upper`), the retained
///   populations, and at least one record, all of one stage. Each record has one row per member
///   in every array, one column per design variable, and indices below the member count.
/// - `frame`: `Some(k)` gives frame `k` (zero-based index into `history.records`) of an
///   animation: the limits of `options`, no zoom, every legend entry in its slot (survivor counts
///   included, absent entries with `present: false`), and the footnote. Frames keep fixed limits,
///   so they stay comparable and have one size. `None` gives the static view of the last record:
///   absent marker-layer entries removed, the footnote only with a stack note, and the zoom to the
///   designs.
/// - `contour`: objective grid of a two-variable problem, or `None`. It does not change the
///   geometry; the drawing uses it as background.
/// - `options`: names, limits, grid, legends, panel grid, and pair selection.
///
/// Output: pairs, grid, panels (layers, connectors, arrows, highlight, stack notes, legends,
/// limits, scaling), title lines, footnotes, and zoom evidence. Layer points keep nonfinite
/// positions; the drawing skips and counts them.
///
/// Pairs: without `selected_pairs`, the unordered pairs in lexicographic order, at most
/// [`MAX_STAGE_PAIR_ROWS`] (differential evolution, genetic algorithm) or [`MAX_SWARM_PANELS`]
/// (particle swarm); the title then says `", first k of m coordinate pairs"`. A selection keeps
/// its order and orientation and the title says `", k selected of m coordinate pairs"` when
/// `k != m`. Grid: four panels per pair in one row, or a two-by-two grid for a single pair;
/// particle swarm takes `rows = ceil(sqrt(k))` and `columns = ceil(k / rows)`, or derives the
/// missing size from a given one.
///
/// Static zoom: a converged population fills a tiny part of the design space, so the static view
/// zooms each variable whose designs fill at most one third of its axis range, with the rule of
/// [`zoom_panels`] on the marker and ring positions. The zoom works per variable, not per panel,
/// so panels that share a variable stay comparable. Particle swarm keeps one screen scale, so it
/// zooms only if every shown variable qualifies, with one common half-width. The stage operators
/// of differential evolution and the genetic algorithm keep parallel lines parallel under any axis
/// scaling, so their zoomed panels give up one screen scale and fill their cells. Then each stage
/// of these two methods tries the same rule on its own panels, in the ranges that the first zoom
/// leaves: the parents and children of a converged genetic algorithm zoom further, while a stage
/// with far mutated candidates keeps its range. A footnote first counts the markers outside the
/// windows, when there are any, then says `axes zoomed to the designs in <names> (not the
/// bounds)`, or for stages that zoom on their own `each panel zoomed in <names> to the designs of
/// its stage (not the bounds)`, with `stages <numbers>: ` before each group of stages that zoom in
/// other variables and the stages that leave out the candidates of other couples at the end.
///
/// # Errors
///
/// `InvalidInput`, before any drawing, for the options, the bounds, an empty or mixed history,
/// misaligned arrays or masks, out-of-range indices, an invalid pair selection, grid sizes for a
/// stage other than particle swarm, a grid that cannot hold the pairs, more than 64 panels, names
/// of the wrong count, a contour grid of another problem dimension or with a shape that does not
/// match its nodes, and a frame index outside the records.
pub fn population_stage_data(
    history: &PopulationStageHistory<'_>,
    frame: Option<usize>,
    contour: Option<&ObjectiveGrid>,
    options: &PopulationStageOptions,
) -> Result<PopulationStageData> {
    Ok(build(history, frame, contour, options)?.data)
}

/// Drawing role of one marker layer: shape, size multiple, fill, and stacking.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerStyle {
    /// Marker shape.
    pub(crate) shape: crate::frame::Shape,
    /// Marker area as a multiple of the base area of the view.
    pub(crate) area: f64,
    /// Filled or open drawing.
    pub(crate) fill: Fill,
    /// Marker opacity in `[0, 1]`.
    pub(crate) opacity: f64,
    /// True draws the layer after the other layers (kept designs, the global best).
    pub(crate) top: bool,
}

/// Filled or open marker drawing.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Fill {
    /// Colored fill with an optional edge color.
    Filled {
        /// Fill color.
        color: [u8; 3],
        /// Edge color, or `None`.
        edge: Option<[u8; 3]>,
    },
    /// Colored outline without fill.
    Open {
        /// Outline color.
        color: [u8; 3],
        /// Outline width in pixels.
        width: f64,
    },
}

/// Symbol of one legend entry.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LegendSymbol {
    /// The marker of the layer with this index in the panel.
    Layer(usize),
    /// A connector line, solid or dashed.
    Connector {
        /// True for a dashed line.
        dashed: bool,
    },
    /// A ring of the highlighted decision.
    Ring(RingRole),
    /// The dark links of the highlighted decision, solid or dashed.
    Links {
        /// True for dashed links.
        dashed: bool,
    },
    /// A velocity arrow.
    Arrow,
    /// The dark step arrow of the traced particle.
    Step,
}

/// Geometry of a view plus the drawing hints that the public data does not carry.
pub(crate) struct StageView {
    /// The public geometry.
    pub(crate) data: PopulationStageData,
    /// Layer styles of each panel, aligned with its layers.
    pub(crate) layer_styles: Vec<Vec<LayerStyle>>,
    /// Legend symbols of each panel, aligned with its legend entries.
    pub(crate) legend_symbols: Vec<Vec<LegendSymbol>>,
    /// Axis name of each design variable.
    pub(crate) names: Vec<String>,
    /// Lower and upper bound of each design variable, for the bounds outline.
    pub(crate) bounds: Vec<(f64, f64)>,
    /// True when the limits come from the bounds, so the panels draw the bounds outline.
    pub(crate) design_limits: bool,
    /// Base marker radius in pixels.
    pub(crate) base_radius: f64,
    /// True for an animation frame, false for the static view.
    pub(crate) animated: bool,
}

/// A polyline of design rows in all design coordinates.
type Polyline<'a> = Vec<ArrayView1<'a, f64>>;

/// The zoom window of each design variable, or `None` where the variable keeps its range.
type Windows = Vec<Option<(f64, f64)>>;

/// A connector set: role text, dash flag, and polylines.
type ConnectorSet<'a> = (&'static str, bool, Vec<Polyline<'a>>);

/// An arrow set: role text and `(start, displacement)` design rows.
type ArrowSet<'a> = (
    &'static str,
    Vec<(ArrayView1<'a, f64>, ArrayView1<'a, f64>)>,
);

/// One stage panel in all design coordinates, before projection onto a pair.
struct PanelContent<'a> {
    /// Marker layers: role text and design rows.
    layers: Vec<(&'static str, Vec<ArrayView1<'a, f64>>)>,
    /// Connector sets in legend order.
    connectors: Vec<ConnectorSet<'a>>,
    /// Arrow sets in legend order.
    arrows: Vec<ArrowSet<'a>>,
    /// Dark links of the highlighted decision.
    links: Vec<Vec<ArrayView1<'a, f64>>>,
    /// True for dashed links.
    dashed_links: bool,
    /// Step arrow `(start, end)` of the traced particle.
    step: Option<(ArrayView1<'a, f64>, ArrayView1<'a, f64>)>,
    /// Ringed designs and their names, in decision order.
    rings: Vec<(ArrayView1<'a, f64>, String)>,
    /// Named design groups of the stack note; empty for panels without one.
    stacks: Vec<(&'static str, Vec<ArrayView1<'a, f64>>)>,
    /// Ring-role and link legend entries after the layers and connectors.
    extras: Vec<(&'static str, LegendSymbol)>,
    /// Survivor counts of the four layers of a survivor panel, in layer order.
    counts: Option<[usize; 4]>,
    /// Drawing styles of the layers.
    styles: Vec<LayerStyle>,
}

impl<'a> PanelContent<'a> {
    /// Return an empty panel.
    fn new() -> Self {
        Self {
            layers: Vec::new(),
            connectors: Vec::new(),
            arrows: Vec::new(),
            links: Vec::new(),
            dashed_links: false,
            step: None,
            rings: Vec::new(),
            stacks: Vec::new(),
            extras: Vec::new(),
            counts: None,
            styles: Vec::new(),
        }
    }

    /// Append one marker layer with its style.
    fn layer(&mut self, role: &'static str, rows: Vec<ArrayView1<'a, f64>>, style: LayerStyle) {
        self.layers.push((role, rows));
        self.styles.push(style);
    }
}

/// Return row `index` of a borrowed matrix with the lifetime of the matrix data.
fn row<'a>(matrix: ArrayView2<'a, f64>, index: usize) -> ArrayView1<'a, f64> {
    matrix.index_axis_move(Axis(0), index)
}

/// Return the rows of `matrix` whose `mask` entry equals `keep`, in row order.
fn masked<'a>(matrix: ArrayView2<'a, f64>, mask: &[bool], keep: bool) -> Vec<ArrayView1<'a, f64>> {
    (0..matrix.nrows())
        .filter(|&i| mask[i] == keep)
        .map(|i| row(matrix, i))
        .collect()
}

/// Return every row of `matrix`, in row order.
fn all_rows(matrix: ArrayView2<'_, f64>) -> Vec<ArrayView1<'_, f64>> {
    (0..matrix.nrows()).map(|i| row(matrix, i)).collect()
}

/// Return the indices of the targets, couples, or particles whose connectors or arrows a panel
/// draws: every index up to [`MAX_CONNECTED_GROUPS`], otherwise that many indices evenly spaced
/// over `0..count` (first and last included), in order and without repeats.
///
/// Input: a count of decisions. Output: ascending indices below `count`. The positions
/// `k (count - 1) / 11` are never exactly half-integers, so rounding to the nearest integer is
/// unambiguous.
fn connector_sample(count: usize) -> Vec<usize> {
    if count <= MAX_CONNECTED_GROUPS {
        return (0..count).collect();
    }
    let mut sample: Vec<usize> = (0..MAX_CONNECTED_GROUPS)
        .map(|k| {
            (k as f64 * (count - 1) as f64 / (MAX_CONNECTED_GROUPS - 1) as f64).round() as usize
        })
        .collect();
    sample.dedup();
    sample
}

/// Return the footnote line that states a connector sample, or `None` when every group is drawn.
///
/// Inputs: drawn and total group counts, the plural group name (`targets`, `couples`,
/// `particles`), and the plural connector name (`lines`, `velocity arrows`).
fn connector_note(drawn: usize, count: usize, name: &str, what: &str) -> Option<String> {
    (drawn != count)
        .then(|| format!("{what} drawn for {drawn} of {count} {name} (evenly spaced by index)"))
}

/// Return the traced target of a differential-evolution generation: the first accepted target,
/// otherwise target 0.
fn traced_target(accepted: &[bool]) -> usize {
    accepted.iter().position(|&a| a).unwrap_or(0)
}

/// Return the traced couple of a genetic-algorithm generation and its two child rows: the first
/// complete couple that crossed over, otherwise couple 0. `None` without couples. The child rows
/// are empty when the couple has no complete pair of offspring rows.
fn traced_couple(
    parent_indices: &[[usize; 2]],
    crossover_is_offspring: &[bool],
    rows: usize,
) -> Option<(usize, Vec<usize>)> {
    if parent_indices.is_empty() {
        return None;
    }
    let couples = parent_indices.len().min(rows / 2);
    let couple = (0..couples)
        .find(|&c| crossover_is_offspring[2 * c])
        .unwrap_or(0);
    let children = if couple < couples {
        vec![2 * couple, 2 * couple + 1]
    } else {
        Vec::new()
    };
    Some((couple, children))
}

/// Return the traced particle: the first particle with the largest velocity norm (a NaN norm
/// counts as the largest, as in NumPy `argmax`), otherwise particle 0.
fn traced_particle(velocities: ArrayView2<'_, f64>) -> usize {
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in velocities.rows().into_iter().enumerate() {
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm.is_nan() {
            return i;
        }
        if best.is_none_or(|(_, b)| norm > b) {
            best = Some((i, norm));
        }
    }
    best.map_or(0, |(i, _)| i)
}

/// Return the footnote lines of a record above the stack footnote: the connector-sample note, when
/// not every decision is joined, and the donor and recombination rules of differential evolution.
pub(crate) fn record_notes(record: &PopulationStageRecord<'_>) -> Vec<String> {
    let (count, name, what) = match record {
        PopulationStageRecord::DifferentialEvolution { donor_indices, .. } => {
            (donor_indices.len(), "targets", "lines")
        }
        PopulationStageRecord::GeneticAlgorithm { parent_indices, .. } => {
            (parent_indices.len(), "couples", "lines")
        }
        PopulationStageRecord::ParticleSwarm {
            starting_population,
            ..
        } => (starting_population.nrows(), "particles", "velocity arrows"),
    };
    let mut lines: Vec<String> = connector_note(connector_sample(count).len(), count, name, what)
        .into_iter()
        .collect();
    if record.stage() == PopulationStage::DifferentialEvolution {
        lines.push(DONOR_NOTE.to_string());
        lines.push(RECOMBINATION_NOTE.to_string());
    }
    lines
}

/// Return the line of the title after the first line: the highlighted decision.
fn title_tail(record: &PopulationStageRecord<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    match record {
        PopulationStageRecord::DifferentialEvolution {
            donor_indices,
            accepted,
            ..
        } => {
            let target = traced_target(accepted);
            let [r1, r2, r3] = donor_indices[target].map(|i| i + 1);
            lines.push(format!(
                "highlighted: target {}; donor members r1, r2, r3 = {r1}, {r2}, {r3}; trial {}",
                target + 1,
                if accepted[target] {
                    "accepted"
                } else {
                    "rejected"
                }
            ));
        }
        PopulationStageRecord::GeneticAlgorithm {
            starting_population,
            parent_indices,
            crossover_is_offspring,
            survivor_is_new,
            ..
        } => {
            if let Some((couple, children)) = traced_couple(
                parent_indices,
                crossover_is_offspring,
                starting_population.nrows(),
            ) {
                let [a, b] = parent_indices[couple];
                let decisions = children
                    .iter()
                    .enumerate()
                    .map(|(k, &row)| {
                        format!(
                            "candidate {} vs member {}: {}",
                            k + 1,
                            row + 1,
                            if survivor_is_new[row] { "won" } else { "lost" }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!(
                    "highlighted: couple {} (members {} and {}); {decisions}",
                    couple + 1,
                    a + 1,
                    b + 1
                ));
            }
        }
        PopulationStageRecord::ParticleSwarm { velocities, .. } => {
            lines.push(format!(
                "highlighted: particle {} (largest velocity magnitude)",
                traced_particle(*velocities) + 1
            ));
        }
    }
    lines
}

/// Return the first title line of a record: method, pair note, iteration, and population size.
fn title_head(record: &PopulationStageRecord<'_>, pair_note: &str) -> String {
    format!(
        "{}{pair_note}, iteration {}, population size {}",
        record.stage().method_name(),
        record.iteration(),
        population_size(record)
    )
}

/// Return the row count of the next population of a record: the member count for differential
/// evolution and the genetic algorithm, the next swarm for particle swarm.
fn population_size(record: &PopulationStageRecord<'_>) -> usize {
    match record {
        PopulationStageRecord::ParticleSwarm { population, .. } => population.nrows(),
        other => other.starting_population().nrows(),
    }
}

/// Return the title lines of a record. The drawing uses them to reserve the same title height in
/// every frame.
pub(crate) fn record_title(record: &PopulationStageRecord<'_>, pair_note: &str) -> Vec<String> {
    let mut lines = vec![title_head(record, pair_note)];
    lines.extend(title_tail(record));
    lines
}

/// Return the marker styles of the views: base shapes and colors of the roles.
mod styles {
    use super::{Fill, LayerStyle};
    use crate::frame::Shape;
    use crate::style::{
        BACKGROUND_COLOR, BAD_COLOR, GOOD_COLOR, MEMBER_EDGE_COLOR, PHASE_COLOR, darker_color,
        item_color,
    };

    /// Return a layer style.
    const fn style(shape: Shape, area: f64, fill: Fill, opacity: f64, top: bool) -> LayerStyle {
        LayerStyle {
            shape,
            area,
            fill,
            opacity,
            top,
        }
    }

    /// Open grey circle of a population member (edge 1 point).
    pub(super) fn member() -> LayerStyle {
        style(
            Shape::Circle,
            1.0,
            Fill::Open {
                color: MEMBER_EDGE_COLOR,
                width: 1.33,
            },
            1.0,
            false,
        )
    }

    /// Purple filled plus of a selected donor member, parent, or personal best position.
    pub(super) fn selected(area: f64) -> LayerStyle {
        style(
            Shape::Plus,
            area,
            Fill::Filled {
                color: item_color(3),
                edge: Some(BACKGROUND_COLOR),
            },
            1.0,
            false,
        )
    }

    /// Area factor of a star: a star of the crate encloses the area of a circle of the same
    /// radius, so its tips reach 1.673 radii; this factor gives tips at one radius, the size of
    /// the Matplotlib star of DesignOptPy for the same nominal area.
    const STAR_AREA: f64 = 1.0 / (1.673 * 1.673);

    /// Yellow star of a donor vector or child, with a darker yellow edge. `area` is the nominal
    /// area, as in DesignOptPy.
    pub(super) fn star(area: f64, opacity: f64) -> LayerStyle {
        style(
            Shape::Star,
            area * STAR_AREA,
            Fill::Filled {
                color: item_color(2),
                edge: Some(darker_color(item_color(2), 0.6)),
            },
            opacity,
            false,
        )
    }

    /// Blue filled triangle of a trial vector or mutated candidate, with a white edge. The stage
    /// drawing points it up, as DesignOptPy does.
    pub(super) fn candidate() -> LayerStyle {
        style(
            Shape::Triangle,
            1.2,
            Fill::Filled {
                color: item_color(0),
                edge: Some(BACKGROUND_COLOR),
            },
            1.0,
            false,
        )
    }

    /// Survivor decision: green filled (kept, drawn on top) or red open (discarded) marker of the
    /// role shape: a circle for a member, a triangle for a candidate.
    pub(super) fn fate(shape: Shape, area: f64, kept: bool) -> LayerStyle {
        if kept {
            style(
                shape,
                area,
                Fill::Filled {
                    color: GOOD_COLOR,
                    edge: Some(BACKGROUND_COLOR),
                },
                1.0,
                true,
            )
        } else {
            style(
                shape,
                area,
                Fill::Open {
                    color: BAD_COLOR,
                    width: 1.73,
                },
                1.0,
                false,
            )
        }
    }

    /// Small light-grey filled circle of a member paired with a child.
    pub(super) fn replaced() -> LayerStyle {
        style(
            Shape::Circle,
            0.5,
            Fill::Filled {
                color: PHASE_COLOR,
                edge: None,
            },
            1.0,
            false,
        )
    }

    /// Blue filled circle of the next swarm, with a white edge.
    pub(super) fn next_swarm() -> LayerStyle {
        style(
            Shape::Circle,
            0.8,
            Fill::Filled {
                color: item_color(0),
                edge: Some(BACKGROUND_COLOR),
            },
            1.0,
            false,
        )
    }

    /// Large yellow star of the global best position, drawn on top.
    pub(super) fn global_best() -> LayerStyle {
        style(
            Shape::Star,
            4.0 * STAR_AREA,
            Fill::Filled {
                color: item_color(2),
                edge: Some(darker_color(item_color(2), 0.55)),
            },
            1.0,
            true,
        )
    }
}

/// Build the four differential-evolution panels of one generation in all design coordinates.
fn differential_evolution_panels<'a>(
    current: ArrayView2<'a, f64>,
    donor_indices: &[[usize; 3]],
    donors: ArrayView2<'a, f64>,
    trials: ArrayView2<'a, f64>,
    accepted: &[bool],
) -> Vec<PanelContent<'a>> {
    use crate::frame::Shape;
    let n = current.nrows();
    let mut is_donor = vec![false; n];
    for indices in donor_indices {
        for &i in indices {
            is_donor[i] = true;
        }
    }
    let selected = masked(current, &is_donor, true);
    let sample = connector_sample(donor_indices.len());
    // Connectors: a closed polygon through the three donor members of each sampled target; a
    // line from the base member x_r1 of each sampled target to its donor vector; a line from
    // each sampled target to its trial vector.
    let selection: Vec<Vec<_>> = sample
        .iter()
        .map(|&t| {
            let [a, b, c] = donor_indices[t];
            vec![
                row(current, a),
                row(current, b),
                row(current, c),
                row(current, a),
            ]
        })
        .collect();
    let donor_lines: Vec<Vec<_>> = sample
        .iter()
        .map(|&t| vec![row(current, donor_indices[t][0]), row(donors, t)])
        .collect();
    let recombination: Vec<Vec<_>> = sample
        .iter()
        .map(|&t| vec![row(current, t), row(trials, t)])
        .collect();
    let target = traced_target(accepted);
    let members: Vec<_> = donor_indices[target]
        .iter()
        .map(|&m| row(current, m))
        .collect();
    let target_row = row(current, target);
    let trial_row = row(trials, target);
    let donor_row = row(donors, target);

    let mut selection_panel = PanelContent::new();
    selection_panel.layer("population member", all_rows(current), styles::member());
    selection_panel.layer(
        "selected donor member",
        selected.clone(),
        styles::selected(1.3),
    );
    selection_panel
        .connectors
        .push(("donor members, joined", false, selection));
    selection_panel.links = vec![
        members
            .iter()
            .copied()
            .chain(std::iter::once(members[0]))
            .collect(),
    ];
    // The donor members are named by their role in the donor rule; the title gives their
    // member numbers.
    let donor_names = ["r1", "r2", "r3"];
    selection_panel.rings = std::iter::once((target_row, format!("target {}", target + 1)))
        .chain(
            members
                .iter()
                .zip(donor_names)
                .map(|(&m, name)| (m, name.to_string())),
        )
        .collect();
    selection_panel.stacks = vec![("members", all_rows(current))];
    selection_panel.extras = vec![
        ("highlighted target", LegendSymbol::Ring(RingRole::Target)),
        (
            "donor members of the target",
            LegendSymbol::Ring(RingRole::Member),
        ),
        ("highlighted links", LegendSymbol::Links { dashed: false }),
    ];

    let mut donor_panel = PanelContent::new();
    donor_panel.layer("population member", all_rows(current), styles::member());
    donor_panel.layer("selected donor member", selected, styles::selected(1.3));
    donor_panel.layer("donor vector", all_rows(donors), styles::star(2.0, 1.0));
    donor_panel.connectors.push((
        "base member $x_{r1}$ to its donor vector",
        false,
        donor_lines,
    ));
    // The donor rule of the target: a step arrow from the base member x_r1 to the recorded
    // (projected) donor, and a dashed link from x_r3 to x_r2, the difference that F scales. Inside
    // the bounds, the step is parallel to the difference in every projection.
    donor_panel.step = Some((members[0], donor_row));
    donor_panel.links = vec![vec![members[2], members[1]]];
    donor_panel.dashed_links = true;
    donor_panel.rings = members
        .iter()
        .zip(donor_names)
        .map(|(&m, name)| (m, name.to_string()))
        .chain(std::iter::once((donor_row, "donor".into())))
        .collect();
    donor_panel.extras = vec![
        (
            "donor vector of the target",
            LegendSymbol::Ring(RingRole::Donor),
        ),
        (
            "step of the target: $x_{r1}$ to its donor vector",
            LegendSymbol::Step,
        ),
        (
            "difference $x_{r3}$ to $x_{r2}$",
            LegendSymbol::Links { dashed: true },
        ),
    ];

    let trace = |panel: &mut PanelContent<'a>| {
        panel.links = vec![vec![target_row, trial_row]];
        panel.rings = vec![(target_row, "target".into()), (trial_row, "trial".into())];
        panel.extras = vec![
            ("highlighted target", LegendSymbol::Ring(RingRole::Target)),
            (
                "trial vector of the target",
                LegendSymbol::Ring(RingRole::Trial),
            ),
        ];
    };
    let mut recombination_panel = PanelContent::new();
    recombination_panel.layer("target vector", all_rows(current), styles::member());
    recombination_panel.layer("donor vector", all_rows(donors), styles::star(2.0, 0.45));
    recombination_panel.layer("trial vector", all_rows(trials), styles::candidate());
    recombination_panel
        .connectors
        .push(("target to its trial vector", false, recombination));
    trace(&mut recombination_panel);

    let won = accepted.iter().filter(|&&a| a).count();
    let mut survivor_panel = PanelContent::new();
    survivor_panel.layer(
        "target kept",
        masked(current, accepted, false),
        styles::fate(Shape::Circle, 1.0, true),
    );
    survivor_panel.layer(
        "trial rejected",
        masked(trials, accepted, false),
        styles::fate(Shape::Triangle, 1.2, false),
    );
    survivor_panel.layer(
        "target replaced",
        masked(current, accepted, true),
        styles::fate(Shape::Circle, 1.0, false),
    );
    survivor_panel.layer(
        "trial accepted",
        masked(trials, accepted, true),
        styles::fate(Shape::Triangle, 1.2, true),
    );
    survivor_panel.counts = Some([n - won, n - won, won, won]);
    survivor_panel.stacks = vec![
        (
            "kept",
            masked(current, accepted, false)
                .into_iter()
                .chain(masked(trials, accepted, true))
                .collect(),
        ),
        (
            "discarded",
            masked(current, accepted, true)
                .into_iter()
                .chain(masked(trials, accepted, false))
                .collect(),
        ),
    ];
    trace(&mut survivor_panel);
    vec![
        selection_panel,
        donor_panel,
        recombination_panel,
        survivor_panel,
    ]
}

/// Build the four genetic-algorithm panels of one generation in all design coordinates.
#[allow(
    clippy::too_many_arguments,
    reason = "The record fields of one generation are the distinct inputs of the panels."
)]
fn genetic_algorithm_panels<'a>(
    current: ArrayView2<'a, f64>,
    parent_indices: &[[usize; 2]],
    offspring: ArrayView2<'a, f64>,
    mutated: ArrayView2<'a, f64>,
    is_offspring: &[bool],
    is_mutated: &[bool],
    use_new: &[bool],
) -> Vec<PanelContent<'a>> {
    use crate::frame::Shape;
    let n = current.nrows();
    let mut is_parent = vec![false; n];
    for pair in parent_indices {
        for &i in pair {
            is_parent[i] = true;
        }
    }
    let parents = masked(current, &is_parent, true);
    let sample = connector_sample(parent_indices.len());
    let couples = parent_indices.len().min(offspring.nrows() / 2);
    let complete: Vec<usize> = sample.iter().copied().filter(|&c| c < couples).collect();
    // Connectors: a line between the parents of each sampled couple; for a complete sampled
    // couple that crossed over, a path parent 0 -> child -> parent 1 for each of its two children;
    // a dashed parent line for a complete sampled couple without crossover; a line from each drawn
    // mutated offspring row to its mutated design.
    let selection: Vec<Vec<_>> = sample
        .iter()
        .map(|&c| {
            let [a, b] = parent_indices[c];
            vec![row(current, a), row(current, b)]
        })
        .collect();
    let mut crossover = Vec::new();
    let mut skipped = Vec::new();
    for &c in &complete {
        let [a, b] = parent_indices[c];
        if is_offspring[2 * c] {
            for child in [2 * c, 2 * c + 1] {
                crossover.push(vec![
                    row(current, a),
                    row(offspring, child),
                    row(current, b),
                ]);
            }
        } else {
            skipped.push(vec![row(current, a), row(current, b)]);
        }
    }
    let mut drawn_children = vec![sample.len() == parent_indices.len(); offspring.nrows()];
    if sample.len() != parent_indices.len() {
        for &c in &complete {
            drawn_children[2 * c] = true;
            drawn_children[2 * c + 1] = true;
        }
    }
    let mutation: Vec<Vec<_>> = (0..offspring.nrows())
        .filter(|&r| is_mutated[r] && drawn_children[r])
        .map(|r| vec![row(offspring, r), row(mutated, r)])
        .collect();
    let traced = traced_couple(parent_indices, is_offspring, offspring.nrows());
    let couple_rows: Vec<usize> = traced
        .as_ref()
        .map_or(Vec::new(), |(c, _)| parent_indices[*c].to_vec());
    let children: Vec<usize> = traced.map_or(Vec::new(), |(_, rows)| rows);
    let couple_parents: Vec<_> = couple_rows.iter().map(|&r| row(current, r)).collect();

    let mut selection_panel = PanelContent::new();
    selection_panel.layer("population member", all_rows(current), styles::member());
    selection_panel.layer("selected parent", parents.clone(), styles::selected(1.3));
    selection_panel
        .connectors
        .push(("parents of a couple, joined", false, selection));
    if couple_parents.len() == 2 {
        selection_panel.links = vec![couple_parents.clone()];
    }
    selection_panel.rings = couple_rows
        .iter()
        .zip(&couple_parents)
        .map(|(r, &p)| (p, format!("parent {}", r + 1)))
        .collect();
    selection_panel.stacks = vec![("members", all_rows(current))];
    selection_panel.extras = vec![
        ("highlighted parents", LegendSymbol::Ring(RingRole::Member)),
        ("highlighted links", LegendSymbol::Links { dashed: false }),
    ];

    let mut crossover_panel = PanelContent::new();
    crossover_panel.layer("population member", all_rows(current), styles::member());
    crossover_panel.layer("selected parent", parents, styles::selected(1.3));
    crossover_panel.layer(
        "child",
        masked(offspring, is_offspring, true),
        styles::star(2.0, 1.0),
    );
    crossover_panel
        .connectors
        .push(("parent to child to parent", false, crossover));
    crossover_panel
        .connectors
        .push(("couple without crossover", true, skipped));
    if couple_parents.len() == 2 {
        crossover_panel.links = children
            .iter()
            .map(|&r| vec![couple_parents[0], row(offspring, r), couple_parents[1]])
            .collect();
    }
    crossover_panel.rings = children
        .iter()
        .enumerate()
        .map(|(k, &r)| (row(offspring, r), format!("child {}", k + 1)))
        .collect();
    crossover_panel.extras = vec![(
        "children of the highlighted couple",
        LegendSymbol::Ring(RingRole::Child),
    )];

    let mut mutation_panel = PanelContent::new();
    mutation_panel.layer(
        "member paired with a child",
        masked(current, is_offspring, true),
        styles::replaced(),
    );
    mutation_panel.layer(
        "member kept as candidate",
        masked(current, is_offspring, false),
        styles::member(),
    );
    mutation_panel.layer(
        "child",
        masked(offspring, is_offspring, true),
        styles::star(2.0, 1.0),
    );
    mutation_panel.layer("mutated candidate", all_rows(mutated), styles::candidate());
    mutation_panel
        .connectors
        .push(("child to its mutated candidate", false, mutation));
    mutation_panel.links = children
        .iter()
        .map(|&r| vec![row(offspring, r), row(mutated, r)])
        .collect();
    mutation_panel.rings = children
        .iter()
        .enumerate()
        .map(|(k, &r)| (row(mutated, r), format!("candidate {}", k + 1)))
        .collect();
    mutation_panel.extras = vec![(
        "candidates of the highlighted couple",
        LegendSymbol::Ring(RingRole::Candidate),
    )];

    let new = use_new.iter().filter(|&&a| a).count();
    let mut survivor_panel = PanelContent::new();
    survivor_panel.layer(
        "member kept",
        masked(current, use_new, false),
        styles::fate(Shape::Circle, 1.0, true),
    );
    survivor_panel.layer(
        "candidate discarded",
        masked(mutated, use_new, false),
        styles::fate(Shape::Triangle, 1.2, false),
    );
    survivor_panel.layer(
        "member discarded",
        masked(current, use_new, true),
        styles::fate(Shape::Circle, 1.0, false),
    );
    survivor_panel.layer(
        "candidate kept",
        masked(mutated, use_new, true),
        styles::fate(Shape::Triangle, 1.2, true),
    );
    survivor_panel.counts = Some([n - new, n - new, new, new]);
    survivor_panel.stacks = vec![
        (
            "kept",
            masked(current, use_new, false)
                .into_iter()
                .chain(masked(mutated, use_new, true))
                .collect(),
        ),
        (
            "discarded",
            masked(current, use_new, true)
                .into_iter()
                .chain(masked(mutated, use_new, false))
                .collect(),
        ),
    ];
    // Each traced candidate competes with the member of its row: a link joins the two.
    survivor_panel.links = children
        .iter()
        .map(|&r| vec![row(mutated, r), row(current, r)])
        .collect();
    survivor_panel.rings = children
        .iter()
        .enumerate()
        .map(|(k, &r)| (row(mutated, r), format!("candidate {}", k + 1)))
        .chain(
            children
                .iter()
                .map(|&r| (row(current, r), format!("member {}", r + 1))),
        )
        .collect();
    survivor_panel.extras = vec![
        (
            "candidates of the highlighted couple",
            LegendSymbol::Ring(RingRole::Candidate),
        ),
        ("competing members", LegendSymbol::Ring(RingRole::Member)),
    ];
    vec![
        selection_panel,
        crossover_panel,
        mutation_panel,
        survivor_panel,
    ]
}

/// Build the particle-swarm panel of one generation in all design coordinates.
fn particle_swarm_panel<'a>(
    current: ArrayView2<'a, f64>,
    following: ArrayView2<'a, f64>,
    velocities: ArrayView2<'a, f64>,
    personal: ArrayView2<'a, f64>,
    global: Option<ArrayView1<'a, f64>>,
) -> PanelContent<'a> {
    let particle = traced_particle(velocities);
    let mut panel = PanelContent::new();
    panel.layer(
        "personal best position",
        all_rows(personal),
        styles::selected(1.1),
    );
    panel.layer(
        "global best position",
        global.into_iter().collect(),
        styles::global_best(),
    );
    panel.layer("current swarm", all_rows(current), styles::member());
    panel.layer("next swarm", all_rows(following), styles::next_swarm());
    panel.arrows.push((
        "velocity (displacement)",
        connector_sample(current.nrows())
            .into_iter()
            .map(|r| (row(current, r), row(velocities, r)))
            .collect(),
    ));
    let now = row(current, particle);
    // The pulls of the move: from the particle to its personal best and to the global best.
    panel.links = std::iter::once(vec![now, row(personal, particle)])
        .chain(global.map(|g| vec![now, g]))
        .collect();
    panel.dashed_links = true;
    panel.step = Some((now, row(following, particle)));
    panel.rings = vec![
        (now, "now".into()),
        (row(following, particle), "next".into()),
    ];
    panel.stacks = vec![("next positions", all_rows(following))];
    panel
}

/// Build the stage panels of one record in all design coordinates.
fn record_panels<'a>(record: &PopulationStageRecord<'a>) -> Vec<PanelContent<'a>> {
    match record {
        PopulationStageRecord::DifferentialEvolution {
            starting_population,
            donor_indices,
            donor_vectors,
            trial_vectors,
            accepted,
            ..
        } => differential_evolution_panels(
            *starting_population,
            donor_indices,
            *donor_vectors,
            *trial_vectors,
            accepted,
        ),
        PopulationStageRecord::GeneticAlgorithm {
            starting_population,
            parent_indices,
            offspring,
            mutated,
            crossover_is_offspring,
            mutation_is_mutated,
            survivor_is_new,
            ..
        } => genetic_algorithm_panels(
            *starting_population,
            parent_indices,
            *offspring,
            *mutated,
            crossover_is_offspring,
            mutation_is_mutated,
            survivor_is_new,
        ),
        PopulationStageRecord::ParticleSwarm {
            starting_population,
            population,
            velocities,
            starting_personal_best_positions,
            starting_global_best_position,
            ..
        } => vec![particle_swarm_panel(
            *starting_population,
            *population,
            *velocities,
            *starting_personal_best_positions,
            *starting_global_best_position,
        )],
    }
}

/// Legend of the whole particle-swarm figure: text and symbol, in legend order.
const SWARM_LEGEND: [(&str, LegendSymbol); 9] = [
    ("current swarm", LegendSymbol::Layer(2)),
    ("next swarm", LegendSymbol::Layer(3)),
    ("personal best position", LegendSymbol::Layer(0)),
    ("global best position", LegendSymbol::Layer(1)),
    ("velocity (displacement)", LegendSymbol::Arrow),
    (
        "highlighted particle now",
        LegendSymbol::Ring(RingRole::Now),
    ),
    (
        "highlighted particle next",
        LegendSymbol::Ring(RingRole::Next),
    ),
    ("step of the highlighted particle", LegendSymbol::Step),
    (
        "links to its personal and global best positions",
        LegendSymbol::Links { dashed: true },
    ),
];

/// Check the bounds and records of a history and return its stage and variable count.
fn check_history(history: &PopulationStageHistory<'_>) -> Result<(PopulationStage, usize)> {
    let d = history.lower.len();
    if d < 2
        || history.upper.len() != d
        || history
            .lower
            .iter()
            .chain(history.upper.iter())
            .any(|v| !v.is_finite())
    {
        return Err(invalid(
            "population stage views need at least two finite design bounds",
        ));
    }
    if history
        .lower
        .iter()
        .zip(history.upper.iter())
        .any(|(l, u)| l > u)
    {
        return Err(invalid(
            "population stage bounds need lower <= upper in every design variable",
        ));
    }
    let Some(first) = history.records.first() else {
        return Err(invalid(
            "population stage views need at least one retained record",
        ));
    };
    let stage = first.stage();
    if history.records.iter().any(|r| r.stage() != stage) {
        return Err(invalid(
            "population stage records must come from one algorithm",
        ));
    }
    if [history.initial_population, history.final_population]
        .iter()
        .flatten()
        .any(|p| p.ncols() != d)
    {
        return Err(invalid(
            "initial and final populations need one column per design variable",
        ));
    }
    for record in &history.records {
        check_record(record, d)?;
    }
    Ok((stage, d))
}

/// Check the array shapes, masks, and indices of one record of `d` design variables.
fn check_record(record: &PopulationStageRecord<'_>, d: usize) -> Result<()> {
    let current = record.starting_population();
    let n = current.nrows();
    if n == 0 || current.ncols() != d {
        return Err(invalid(
            "population stage records need a nonempty starting population with one column per design variable",
        ));
    }
    let shaped = |matrix: &ArrayView2<'_, f64>| matrix.dim() == (n, d);
    match record {
        PopulationStageRecord::DifferentialEvolution {
            donor_indices,
            donor_vectors,
            trial_vectors,
            accepted,
            ..
        } => {
            if donor_indices.len() != n
                || !shaped(donor_vectors)
                || !shaped(trial_vectors)
                || accepted.len() != n
            {
                return Err(invalid(
                    "differential-evolution records need one donor index row, donor vector, trial vector, and acceptance flag per member",
                ));
            }
            if donor_indices.iter().flatten().any(|&i| i >= n) {
                return Err(invalid(
                    "donor indices must refer to members of the starting population",
                ));
            }
        }
        PopulationStageRecord::GeneticAlgorithm {
            parent_indices,
            offspring,
            mutated,
            crossover_is_offspring,
            mutation_is_mutated,
            survivor_is_new,
            ..
        } => {
            if !shaped(offspring)
                || !shaped(mutated)
                || [crossover_is_offspring, mutation_is_mutated, survivor_is_new]
                    .iter()
                    .any(|mask| mask.len() != n)
            {
                return Err(invalid(
                    "genetic-algorithm records need one offspring row, mutated design, and mask entry per member",
                ));
            }
            if parent_indices.iter().flatten().any(|&i| i >= n) {
                return Err(invalid(
                    "parent indices must refer to members of the starting population",
                ));
            }
        }
        PopulationStageRecord::ParticleSwarm {
            population,
            velocities,
            starting_personal_best_positions,
            starting_global_best_position,
            ..
        } => {
            if !shaped(population)
                || !shaped(velocities)
                || !shaped(starting_personal_best_positions)
                || starting_global_best_position.is_some_and(|g| g.len() != d)
            {
                return Err(invalid(
                    "particle-swarm records need one next position, velocity, and personal best per member and a global best with one entry per design variable",
                ));
            }
        }
    }
    Ok(())
}

/// Check a contour grid of a problem with `d` design variables.
fn check_contour(contour: Option<&ObjectiveGrid>, d: usize) -> Result<()> {
    let Some(grid) = contour else {
        return Ok(());
    };
    if d != 2 {
        return Err(invalid(
            "a contour grid applies to two-variable problems only",
        ));
    }
    let increasing = |nodes: &[f64]| {
        nodes.len() >= 2
            && nodes.iter().all(|v| v.is_finite())
            && nodes.windows(2).all(|w| w[0] < w[1])
    };
    if !increasing(&grid.x)
        || !increasing(&grid.y)
        || grid.values.dim() != (grid.y.len(), grid.x.len())
        || grid.values.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "the contour grid needs at least two finite strictly increasing nodes per axis and one finite value per node, indexed [y, x]",
        ));
    }
    Ok(())
}

/// Resolve the coordinate pairs, the panel grid `[rows, columns]`, and the pair note of the
/// title (`""`, `", first k of m coordinate pairs"`, or `", k selected of m coordinate pairs"`).
pub(crate) fn resolve_pairs(
    stage: PopulationStage,
    d: usize,
    options: &PopulationStageOptions,
) -> Result<(Vec<[usize; 2]>, [usize; 2], String)> {
    let all: Vec<[usize; 2]> = (0..d)
        .flat_map(|a| (a + 1..d).map(move |b| [a, b]))
        .collect();
    let (pairs, note) = match &options.selected_pairs {
        None => {
            let cap = match stage {
                PopulationStage::ParticleSwarm => MAX_SWARM_PANELS,
                _ => MAX_STAGE_PAIR_ROWS,
            };
            let pairs: Vec<[usize; 2]> = all.iter().copied().take(cap).collect();
            let note = if pairs.len() == all.len() {
                String::new()
            } else {
                format!(", first {} of {} coordinate pairs", pairs.len(), all.len())
            };
            (pairs, note)
        }
        Some(selected) => {
            check_selected_pairs(selected, Some(d))?;
            let note = if selected.len() == all.len() {
                String::new()
            } else {
                format!(
                    ", {} selected of {} coordinate pairs",
                    selected.len(),
                    all.len()
                )
            };
            (selected.clone(), note)
        }
    };
    let grid = match stage {
        PopulationStage::ParticleSwarm => stage_layout(
            pairs.len(),
            options.number_of_rows,
            options.number_of_columns,
        )?,
        _ => {
            if options.number_of_rows.is_some() || options.number_of_columns.is_some() {
                return Err(invalid(
                    "number_of_rows and number_of_columns apply to the particle-swarm stage only",
                ));
            }
            // A single pair takes a two-by-two grid: one row of four panels would be wider
            // than 2:1.
            if pairs.len() == 1 {
                [2, 2]
            } else {
                [pairs.len(), 4]
            }
        }
    };
    let cells = grid[0].saturating_mul(grid[1]);
    if cells > MAX_PANELS || pairs.len() * stage.panels_per_pair() > MAX_PANELS {
        return Err(invalid(
            "a population stage view holds at most 64 panels and grid cells",
        ));
    }
    Ok((pairs, grid, note))
}

/// Resolve the particle-swarm grid for `count` panels: `rows = ceil(sqrt(count))` and
/// `columns = ceil(count / rows)` without sizes, so a grid that is not square is portrait; a given size derives the other; both sizes are
/// kept. A grid with fewer cells than panels is an input error.
fn stage_layout(count: usize, rows: Option<usize>, columns: Option<usize>) -> Result<[usize; 2]> {
    let (rows, columns) = match (rows, columns) {
        (None, None) => {
            let rows = (count as f64).sqrt().ceil() as usize;
            (rows, count.div_ceil(rows))
        }
        (None, Some(columns)) => (count.div_ceil(columns), columns),
        (Some(rows), None) => (rows, count.div_ceil(rows)),
        (Some(rows), Some(columns)) => (rows, columns),
    };
    if rows.saturating_mul(columns) < count {
        return Err(invalid(
            "the requested subplot grid cannot hold every pair of design variables",
        ));
    }
    Ok([rows, columns])
}

/// Return equal limits widened by `0.05 * max(1, |value|)` on each side; unequal limits unchanged.
fn finite_limits(lower: f64, upper: f64) -> (f64, f64) {
    if lower != upper {
        return (lower, upper);
    }
    let half = 0.05 * lower.abs().max(1.0);
    (lower - half, upper + half)
}

/// Return the axis limits of every design variable and the spans that decide equal scaling.
fn variable_limits(
    history: &PopulationStageHistory<'_>,
    d: usize,
    design: bool,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    let mut limits = Vec::with_capacity(d);
    let mut spans = Vec::with_capacity(d);
    for v in 0..d {
        let bounds = finite_limits(history.lower[v], history.upper[v]);
        let (base, margin) = if design {
            (bounds, DESIGN_MARGIN)
        } else {
            // Observed populations: initial, final, every starting population, and the next
            // swarm of every particle-swarm record.
            let mut sources: Vec<ArrayView2<'_, f64>> = history
                .initial_population
                .into_iter()
                .chain(history.final_population)
                .collect();
            for record in &history.records {
                sources.push(record.starting_population());
                if let PopulationStageRecord::ParticleSwarm { population, .. } = record {
                    sources.push(*population);
                }
            }
            let finite = sources
                .iter()
                .flat_map(|p| p.column(v).to_vec())
                .filter(|x| x.is_finite());
            let range = finite.fold(None, |range: Option<(f64, f64)>, x| match range {
                None => Some((x, x)),
                Some((lo, hi)) => Some((lo.min(x), hi.max(x))),
            });
            (
                range.map_or(bounds, |(lo, hi)| finite_limits(lo, hi)),
                OBSERVED_MARGIN,
            )
        };
        let span = base.1 - base.0;
        spans.push(span);
        limits.push((base.0 - margin * span, base.1 + margin * span));
    }
    (limits, spans)
}

/// Project a design row onto a coordinate pair.
fn project(design: &ArrayView1<'_, f64>, [a, b]: [usize; 2]) -> [f64; 2] {
    [design[a], design[b]]
}

/// Return the stack note of named, projected design groups, or `None`.
///
/// Inputs: groups of projected positions, and the ranges of the two plotted coordinates (the bound
/// ranges, or the shown axis ranges where a zoom makes them smaller).
/// The tolerance of each coordinate is `max(STACK_TOLERANCE * range, smallest positive normal)`.
/// For each design, the neighbors are the designs within the tolerance in both coordinates,
/// itself included; the first design with the most neighbors marks the stack. Output: `None`
/// when that count is below `max(3, 0.05 * total)`; otherwise the note
/// `"<count> <name>, <count> <name> here"` (groups without a design at the stack left out) at
/// the mean of the stacked designs. Nonfinite positions never count.
fn stack_note(groups: &[(&str, Vec<[f64; 2]>)], ranges: [f64; 2]) -> Option<StackNote> {
    let stacked: Vec<[f64; 2]> = groups.iter().flat_map(|(_, p)| p.iter().copied()).collect();
    if stacked.is_empty() {
        return None;
    }
    let tolerance = ranges.map(|r| (STACK_TOLERANCE * r).max(f64::MIN_POSITIVE));
    let near = |p: &[f64; 2], q: &[f64; 2]| {
        (p[0] - q[0]).abs() <= tolerance[0] && (p[1] - q[1]).abs() <= tolerance[1]
    };
    let mut best = (0usize, 0usize);
    for (i, p) in stacked.iter().enumerate() {
        let count = stacked.iter().filter(|q| near(q, p)).count();
        if count > best.1 {
            best = (i, count);
        }
    }
    if (best.1 as f64) < f64::max(3.0, 0.05 * stacked.len() as f64) {
        return None;
    }
    let center = stacked[best.0];
    let parts: Vec<String> = groups
        .iter()
        .filter_map(|(name, points)| {
            let count = points.iter().filter(|p| near(p, &center)).count();
            (count > 0).then(|| format!("{count} {name}"))
        })
        .collect();
    let members: Vec<&[f64; 2]> = stacked.iter().filter(|p| near(p, &center)).collect();
    let count = members.len() as f64;
    let at = [
        members.iter().map(|p| p[0]).sum::<f64>() / count,
        members.iter().map(|p| p[1]).sum::<f64>() / count,
    ];
    Some(StackNote {
        text: format!("{} here", parts.join(", ")),
        at,
    })
}

/// Name the rings of one panel from their decision names, with axis `spans` of the panel.
///
/// Rings that coincide (within 1 % of each span of the first ring of a group) form one group;
/// the first [`HIGHLIGHT_NAMES`] groups get a name on their first ring: `"<name> (×<count>)"`
/// for equal names, the names joined by `", "` otherwise.
fn name_rings(rings: &mut [HighlightRing], names: &[String], spans: [f64; 2]) {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for index in 0..names.len().min(rings.len()) {
        let point = rings[index].point;
        let close = |members: &&mut Vec<usize>| {
            let leader = rings[members[0]].point;
            (leader[0] - point[0]).abs() <= 0.01 * spans[0]
                && (leader[1] - point[1]).abs() <= 0.01 * spans[1]
        };
        match groups.iter_mut().find(close) {
            Some(members) => members.push(index),
            None => groups.push(vec![index]),
        }
    }
    for ring in rings.iter_mut() {
        ring.name = None;
    }
    for members in groups.iter().take(HIGHLIGHT_NAMES) {
        let mut unique: Vec<&str> = Vec::new();
        for &index in members {
            if !unique.contains(&names[index].as_str()) {
                unique.push(&names[index]);
            }
        }
        let text = if unique.len() == 1 && members.len() > 1 {
            format!("{} (×{})", unique[0], members.len())
        } else {
            join_names(&unique)
        };
        rings[members[0]].name = Some(text);
    }
}

/// Join different ring names with `", "`, with numbered names of one role in one plural group:
/// `["candidate 2", "member 1", "member 2"]` gives `"candidate 2, members 1, 2"`. A shorter name
/// keeps a crowded group readable.
fn join_names(names: &[&str]) -> String {
    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    for name in names {
        match name.split_once(' ') {
            Some((role, number))
                if number.chars().all(|c| c.is_ascii_digit())
                    && ["member", "parent", "candidate", "child"].contains(&role) =>
            {
                match groups.iter_mut().find(|(r, _)| *r == role) {
                    Some((_, numbers)) => numbers.push(number),
                    None => groups.push((role, vec![number])),
                }
            }
            _ => groups.push((name, Vec::new())),
        }
    }
    groups
        .into_iter()
        .map(|(role, numbers)| match numbers.len() {
            0 => role.to_string(),
            1 => format!("{role} {}", numbers[0]),
            _ => {
                let plural = if role == "child" {
                    "children".to_string()
                } else {
                    format!("{role}s")
                };
                format!("{plural} {}", numbers.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Return the quantile `q` in `[0, 1]` of sorted finite values by linear interpolation between
/// neighbors at the position `q (n - 1)` (the NumPy default method).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * q;
    let below = position.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    let t = position - below as f64;
    let (a, b) = (sorted[below], sorted[above]);
    let difference = b - a;
    // NumPy interpolates from the nearer neighbor, so the result is exact at both ends.
    if t >= 0.5 {
        b - difference * (1.0 - t)
    } else {
        a + difference * t
    }
}

/// Zoom the axes of a static stage view to its designs with the rule of [`zoom_windows`]: the
/// markers of every layer and the highlighted rings, which the windows keep.
///
/// `stages` is the number of stage panels per pair whose panels zoom further on their own (four
/// for a differential-evolution or genetic-algorithm view of one pair, zero otherwise);
/// `equal_scale` keeps one screen scale (see [`zoom_windows`]). The windows of the whole view come
/// first; then each stage (the panels `s`, `s + stages`, ...) tries the rule in the ranges they
/// leave, without the genetic-algorithm candidates of [`CANDIDATE_LAYERS`]. Return the zoomed
/// variables, the count of markers outside the windows, and the footnote line, or
/// `None` when no variable zooms.
fn zoom(
    panels: &mut [StagePanel],
    limits: &[(f64, f64)],
    names: &[String],
    stages: usize,
    equal_scale: bool,
) -> Option<(Vec<usize>, usize, String)> {
    let mut zoomed: Vec<ZoomPanel> = panels
        .iter()
        .map(|panel| {
            let rings: Vec<[f64; 2]> = panel.highlight.rings.iter().map(|r| r.point).collect();
            ZoomPanel {
                pair: panel.pair,
                points: panel
                    .layers
                    .iter()
                    .flat_map(|layer| layer.points.iter().copied())
                    .chain(rings.iter().copied())
                    .collect(),
                traced: rings,
                x_limits: panel.x_limits,
                y_limits: panel.y_limits,
                equal_aspect: panel.equal_aspect,
                outside: Vec::new(),
            }
        })
        .collect();
    let shared = zoom_windows(&zoomed, limits, equal_scale);
    let shown: Vec<(f64, f64)> = limits
        .iter()
        .zip(&shared)
        .map(|(limit, window)| window.unwrap_or(*limit))
        .collect();
    // The candidates of the genetic algorithm outside the highlighted couple do not count for the
    // zoom of one stage (see `CANDIDATE_LAYERS`).
    let without_candidates = |index: usize| -> (ZoomPanel, bool) {
        let panel = &panels[index];
        let mut zoom = zoomed[index].clone();
        let candidates = panel.layers.iter().any(|layer| {
            CANDIDATE_LAYERS.contains(&layer.role.as_str()) && !layer.points.is_empty()
        });
        zoom.points = panel
            .layers
            .iter()
            .filter(|layer| !CANDIDATE_LAYERS.contains(&layer.role.as_str()))
            .flat_map(|layer| layer.points.iter().copied())
            .chain(zoom.traced.iter().copied())
            .collect();
        (zoom, candidates)
    };
    let (extra, partial): (Vec<Windows>, Vec<bool>) = (0..stages)
        .map(|s| {
            let (group, candidates): (Vec<ZoomPanel>, Vec<bool>) = (s..panels.len())
                .step_by(stages)
                .map(without_candidates)
                .unzip();
            (
                zoom_windows(&group, &shown, equal_scale),
                candidates.into_iter().any(|c| c),
            )
        })
        .unzip();
    let any = |windows: &[Option<(f64, f64)>]| windows.iter().any(Option::is_some);
    if !any(&shared) && !extra.iter().any(|w| any(w)) {
        return None;
    }
    let (mut outside, mut unequal) = (0, false);
    let mut variables = vec![false; limits.len()];
    for (index, (panel, zoom)) in panels.iter_mut().zip(zoomed.iter_mut()).enumerate() {
        let mut windows = shared.clone();
        if stages > 0 {
            for (window, own) in windows.iter_mut().zip(&extra[index % stages]) {
                if own.is_some() {
                    *window = *own;
                }
            }
        }
        let (count, lost) = apply_windows(std::slice::from_mut(zoom), &windows, equal_scale);
        outside += count;
        unequal |= lost;
        let [a, b] = panel.pair;
        panel.zoomed = windows[a].is_some() || windows[b].is_some();
        for v in [a, b] {
            variables[v] |= windows[v].is_some();
        }
        panel.x_limits = zoom.x_limits;
        panel.y_limits = zoom.y_limits;
        panel.equal_aspect = zoom.equal_aspect;
        panel.outside.append(&mut zoom.outside);
    }
    // One statement per group of stages that zoom in the same variables: a panel of a stage with
    // its own window shows the designs of that stage, and the others the designs of the view.
    let mut parts = Vec::new();
    if stages == 0 || !extra.iter().any(|w| any(w)) {
        parts.push(format!(
            "axes zoomed to the designs in {} (not the bounds)",
            joined_names(&shared, names)
        ));
    } else {
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (s, own) in extra.iter().enumerate() {
            let merged: Vec<Option<(f64, f64)>> =
                shared.iter().zip(own).map(|(a, b)| b.or(*a)).collect();
            let key = joined_names(&merged, names);
            if key.is_empty() {
                continue;
            }
            match groups.iter_mut().find(|(k, _)| *k == key) {
                Some((_, members)) => members.push(s),
                None => groups.push((key, vec![s])),
            }
        }
        let numbers = |members: &[usize]| {
            members
                .iter()
                .map(|s| (s + 1).to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let own_stage = |members: &[usize]| members.iter().all(|&s| any(&extra[s]));
        for (text, members) in &groups {
            let what = if own_stage(members) {
                "the designs of its stage"
            } else {
                "the designs of the view"
            };
            let lead = if groups.len() == 1 {
                "each panel".to_string()
            } else {
                format!(
                    "{} {}: each panel",
                    if members.len() == 1 {
                        "stage"
                    } else {
                        "stages"
                    },
                    numbers(members)
                )
            };
            parts.push(format!(
                "{lead} zoomed in {text} to {what} (not the bounds)"
            ));
        }
        let without: Vec<usize> = (0..stages)
            .filter(|&s| partial[s] && any(&extra[s]))
            .collect();
        if !without.is_empty() {
            let last = parts.len() - 1;
            parts[last].push_str(&format!(
                "; the zoom of {} does not use the candidates of other couples",
                // "and" before the last number, so a line break never splits the list.
                match without.split_last() {
                    Some((last, [])) => format!("stage {}", last + 1),
                    Some((last, rest)) => format!("stages {} and {}", numbers(rest), last + 1),
                    None => String::new(),
                }
            ));
        }
    }
    let line = zoom_line(parts.join("\n"), outside, unequal);
    let variables = (0..limits.len()).filter(|&v| variables[v]).collect();
    Some((variables, outside, line))
}

/// Return the sorted names of the variables that have a window, joined by `", "`.
fn joined_names(windows: &[Option<(f64, f64)>], names: &[String]) -> String {
    let mut sorted: Vec<&str> = windows
        .iter()
        .zip(names)
        .filter(|(w, _)| w.is_some())
        .map(|(_, name)| name.as_str())
        .collect();
    sorted.sort_unstable();
    sorted.join(", ")
}

/// Return the zoom note: the line `"{outside} markers outside the views: triangles at the edges,
/// in the marker color"` for `outside > 0`, then `text`, then the line `"some panels not to
/// scale"` when `unequal`. The omission count comes first, as the truthful signal of the note. One
/// sentence per line, joined by `"\n"`.
fn zoom_line(text: String, outside: usize, unequal: bool) -> String {
    let mut lines = Vec::new();
    if outside > 0 {
        lines.push(format!(
            "{outside} markers outside the views: triangles at the edges, in the marker color"
        ));
    }
    lines.push(text);
    if unequal {
        lines.push("some panels not to scale".into());
    }
    lines.join("\n")
}

/// One panel of a static population view, as the zoom rule of [`zoom_panels`] sees it.
#[derive(Clone, Debug)]
pub(crate) struct ZoomPanel {
    /// Zero-based coordinate pair `[across, up]`.
    pub(crate) pair: [usize; 2],
    /// Every marker position of the panel, highlighted designs included; nonfinite positions take
    /// no part.
    pub(crate) points: Vec<[f64; 2]>,
    /// Positions of highlighted designs, which a window keeps inside (empty for a view without
    /// highlighted designs).
    pub(crate) traced: Vec<[f64; 2]>,
    /// Horizontal limits in data units; the zoom window replaces them.
    pub(crate) x_limits: (f64, f64),
    /// Vertical limits in data units; the zoom window replaces them.
    pub(crate) y_limits: (f64, f64),
    /// One screen scale on both axes; a panel that zooms one variable only loses it.
    pub(crate) equal_aspect: bool,
    /// Marker positions outside the zoom windows (output; empty without zoom). The drawing marks
    /// each with an edge glyph.
    pub(crate) outside: Vec<[f64; 2]>,
}

/// Return the marker area, in square points, of a population view with `rows` members in the
/// initial population: 30 for up to 40 members, else `max(8, 30 sqrt(40 / rows))`, so dense
/// populations stay readable. The stage views and the generic population view share this rule; a
/// circle of area `a` has the radius `0.5 sqrt(a)` points, or `2/3 sqrt(a)` pixels at 4/3 pixels
/// per point.
pub(crate) fn marker_area(rows: usize) -> f64 {
    if rows <= 40 {
        30.0
    } else {
        (30.0 * (40.0 / rows as f64).sqrt()).max(8.0)
    }
}

/// Return the zoom windows of the variables that qualify in `panels`, indexed by variable.
///
/// Inputs: the panels and the shown range of every design variable (`ranges[v]`, the display
/// limits, or the window of an earlier zoom). A variable qualifies when its central designs span
/// at most one third ([`ZOOM_SPAN`]) of its shown range and at least `1e-5` of it. The central
/// designs are the finite marker coordinates of every panel that shows the variable, without the
/// `floor(0.01 n)` smallest and largest of the `n` values, widened to keep every highlighted
/// design. Its window is `center ± 0.6 ×` that span. With `equal_scale`, when some panel has one
/// screen scale, the variables zoom only when every shown variable qualifies, with one common
/// half-width (the largest), so every panel with one screen scale keeps it.
///
/// Theory: a converged population fills a tiny part of the design space, so on the full bounds
/// every panel shows one dot. Zooming each variable, not each panel, keeps one scale per variable,
/// so panels that share a variable stay comparable. Up to 99 values, every value counts, so no
/// design of a small population lies outside its window; a few far outliers of a large population
/// do not block the zoom. A population collapsed below `1e-5` of the range keeps the full view: a
/// window that narrow would show one marker and hide the operators that still reach far.
pub(crate) fn zoom_windows(
    panels: &[ZoomPanel],
    ranges: &[(f64, f64)],
    equal_scale: bool,
) -> Windows {
    let d = ranges.len();
    let mut values: Vec<Option<Vec<f64>>> = vec![None; d];
    let mut traced: Vec<Vec<f64>> = vec![Vec::new(); d];
    for panel in panels {
        let [a, b] = panel.pair;
        for (axis, v) in [(0, a), (1, b)] {
            let list = values[v].get_or_insert_with(Vec::new);
            list.extend(panel.points.iter().map(|p| p[axis]));
            traced[v].extend(panel.traced.iter().map(|p| p[axis]));
        }
    }
    let mut windows: Vec<Option<(f64, f64)>> = vec![None; d];
    for v in 0..d {
        let Some(list) = &values[v] else { continue };
        let mut data: Vec<f64> = list.iter().copied().filter(|x| x.is_finite()).collect();
        let (low, high) = ranges[v];
        let span = high - low;
        // The ranges are finite, so the span is a number.
        if data.is_empty() || span <= 0.0 {
            continue;
        }
        data.sort_by(f64::total_cmp);
        let trim = data.len() / 100;
        let mut central_low = data[trim];
        let mut central_high = data[data.len() - 1 - trim];
        for &x in traced[v].iter().filter(|x| x.is_finite()) {
            central_low = central_low.min(x);
            central_high = central_high.max(x);
        }
        if central_high - central_low > ZOOM_SPAN * span || central_high - central_low < 1e-5 * span
        {
            continue;
        }
        let half = 0.6 * (central_high - central_low);
        let center = 0.5 * (central_low + central_high);
        windows[v] = Some((center - half, center + half));
    }
    if equal_scale && panels.iter().any(|p| p.equal_aspect) && windows.iter().any(Option::is_some) {
        // One screen scale shows true directions. It survives a zoom only when every shown
        // variable zooms, with one window size for all of them.
        if (0..d).any(|v| values[v].is_some() && windows[v].is_none()) {
            return vec![None; d];
        }
        let common = windows
            .iter()
            .flatten()
            .map(|(low, high)| 0.5 * (high - low))
            .fold(f64::NEG_INFINITY, f64::max);
        for window in windows.iter_mut().flatten() {
            let center = 0.5 * (window.0 + window.1);
            *window = (center - common, center + common);
        }
    }
    windows
}

/// Set the zoom `windows` (indexed by variable) on `panels` and record the markers outside them.
///
/// A zoomed panel loses one screen scale unless `equal_scale` holds and both of its variables
/// zoom. Return the count of markers outside the windows and whether a panel with one screen
/// scale lost it.
fn apply_windows(
    panels: &mut [ZoomPanel],
    windows: &[Option<(f64, f64)>],
    equal_scale: bool,
) -> (usize, bool) {
    let mut outside = 0;
    let mut unequal = false;
    for panel in panels.iter_mut() {
        let [a, b] = panel.pair;
        let (x_zoomed, y_zoomed) = (windows[a].is_some(), windows[b].is_some());
        if !(x_zoomed || y_zoomed) {
            continue;
        }
        if panel.equal_aspect && !(x_zoomed && y_zoomed && equal_scale) {
            panel.equal_aspect = false;
            unequal |= equal_scale;
        }
        let x_window = windows[a].unwrap_or(panel.x_limits);
        let y_window = windows[b].unwrap_or(panel.y_limits);
        let beyond = |p: &[f64; 2]| {
            p[0] < x_window.0 || p[0] > x_window.1 || p[1] < y_window.0 || p[1] > y_window.1
        };
        let mut found: Vec<[f64; 2]> = panel.points.iter().filter(|p| beyond(p)).copied().collect();
        outside += found.len();
        panel.outside.append(&mut found);
        panel.x_limits = x_window;
        panel.y_limits = y_window;
    }
    (outside, unequal)
}

/// Zoom the axes of a static population view to its designs with one screen scale kept (see
/// [`zoom_windows`]).
///
/// Inputs: the panels, the display limits of every design variable (`limits[v]`, the same in every
/// panel that shows `v`), and the variable names. Markers outside a window are recorded in
/// `outside`.
///
/// Output: the zoomed variables (ascending), the count of markers outside the windows, and the
/// note: the line "{m} markers outside the views: triangles at the edges, in the marker color"
/// for `m > 0`, then "axes zoomed to the designs in {sorted names} (not the bounds)"; `None` when
/// no variable zooms (the panels are then unchanged).
pub(crate) fn zoom_panels(
    panels: &mut [ZoomPanel],
    limits: &[(f64, f64)],
    names: &[String],
) -> Option<(Vec<usize>, usize, String)> {
    let windows = zoom_windows(panels, limits, true);
    if windows.iter().all(Option::is_none) {
        return None;
    }
    let (outside, unequal) = apply_windows(panels, &windows, true);
    let zoomed: Vec<usize> = (0..limits.len())
        .filter(|&v| windows[v].is_some())
        .collect();
    let text = format!(
        "axes zoomed to the designs in {} (not the bounds)",
        joined_names(&windows, names)
    );
    Some((zoomed, outside, zoom_line(text, outside, unequal)))
}

/// Return whether a projected position has two finite coordinates.
fn finite_point(p: &[f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

/// Build the geometry and drawing hints of one view. See [`population_stage_data`].
pub(crate) fn build(
    history: &PopulationStageHistory<'_>,
    frame: Option<usize>,
    contour: Option<&ObjectiveGrid>,
    options: &PopulationStageOptions,
) -> Result<StageView> {
    options.validate()?;
    let (stage, d) = check_history(history)?;
    let names: Vec<String> = if options.variable_names.is_empty() {
        (1..=d).map(|k| crate::default_name("x", k)).collect()
    } else if options.variable_names.len() == d {
        options.variable_names.clone()
    } else {
        return Err(invalid(
            "variable_names must contain one name per design variable",
        ));
    };
    check_contour(contour, d)?;
    let (pairs, grid, pair_note) = resolve_pairs(stage, d, options)?;
    let count = history.records.len();
    let index = match frame {
        Some(k) if k < count => k,
        Some(k) => {
            return Err(invalid(&format!(
                "frame {k} is outside the {count} frames of this view"
            )));
        }
        None => count - 1,
    };
    let record = &history.records[index];
    let rows = history.initial_population.map_or_else(
        || history.records[0].starting_population().nrows(),
        |p| p.nrows(),
    );
    // Marker area in square points (30 up to 40 members, smaller for large populations); the
    // radius in pixels of a circle of that area, at 4/3 pixels per point.
    let base_radius = 0.5 * marker_area(rows).sqrt() * 4.0 / 3.0;
    let design = options.use_design_space_as_axis_limits;
    let (limits, spans) = variable_limits(history, d, design);
    let bounds: Vec<(f64, f64)> = (0..d)
        .map(|v| (history.lower[v], history.upper[v]))
        .collect();
    let ranges: Vec<f64> = bounds.iter().map(|(l, u)| u - l).collect();
    let contents = record_panels(record);
    let animated = frame.is_some();
    let mut panels = Vec::new();
    let mut layer_styles = Vec::new();
    let mut legend_symbols = Vec::new();
    let mut ring_names = Vec::new();
    let mut panel_stacks = Vec::new();
    for (pair_index, &pair) in pairs.iter().enumerate() {
        let [a, b] = pair;
        let equal_aspect = match stage {
            PopulationStage::ParticleSwarm => true,
            _ => {
                design
                    && spans[a] > 0.0
                    && spans[b] > 0.0
                    && spans[a].max(spans[b]) <= EQUAL_SCALE_SPAN_RATIO * spans[a].min(spans[b])
            }
        };
        for (stage_index, content) in contents.iter().enumerate() {
            let layers: Vec<StageLayer> = content
                .layers
                .iter()
                .map(|(role, rows)| StageLayer {
                    role: (*role).into(),
                    points: rows.iter().map(|r| project(r, pair)).collect(),
                })
                .collect();
            let mut legend = Vec::new();
            let mut symbols = Vec::new();
            if options.include_legend && pair_index == 0 {
                if stage == PopulationStage::ParticleSwarm {
                    for (text, symbol) in SWARM_LEGEND {
                        let present = match symbol {
                            LegendSymbol::Layer(i) => layers[i].points.iter().any(finite_point),
                            _ => true,
                        };
                        legend.push(StageLegendEntry {
                            text: text.into(),
                            present,
                        });
                        symbols.push(symbol);
                    }
                } else {
                    for (i, layer) in layers.iter().enumerate() {
                        let (text, present) = match content.counts {
                            Some(counts) => (format!("{}: {}", layer.role, counts[i]), true),
                            None => (layer.role.clone(), layer.points.iter().any(finite_point)),
                        };
                        legend.push(StageLegendEntry { text, present });
                        symbols.push(LegendSymbol::Layer(i));
                    }
                    // A line set whose lines all have zero length in every shown pair (parents
                    // that coincide) draws nothing, so its entry is absent.
                    let drawn = |lines: &[Vec<ArrayView1<'_, f64>>]| {
                        lines.iter().any(|line| {
                            line.windows(2).any(|w| {
                                pairs.iter().any(|&[p, q]| {
                                    [(p, limits[p]), (q, limits[q])]
                                        .iter()
                                        .any(|&(v, (lo, hi))| {
                                            (w[0][v] - w[1][v]).abs() > 2e-3 * (hi - lo)
                                        })
                                })
                            })
                        })
                    };
                    for (role, dashed, lines) in &content.connectors {
                        legend.push(StageLegendEntry {
                            text: (*role).into(),
                            present: drawn(lines),
                        });
                        symbols.push(LegendSymbol::Connector { dashed: *dashed });
                    }
                    for (text, symbol) in &content.extras {
                        let present = match symbol {
                            LegendSymbol::Links { .. } => drawn(&content.links),
                            _ => true,
                        };
                        legend.push(StageLegendEntry {
                            text: (*text).into(),
                            present,
                        });
                        symbols.push(*symbol);
                    }
                }
            }
            // The stack notes are counted once the axis limits are final (after a zoom).
            panel_stacks.push(
                content
                    .stacks
                    .iter()
                    .map(|(name, rows)| (*name, rows.iter().map(|r| project(r, pair)).collect()))
                    .collect::<Vec<(&str, Vec<[f64; 2]>)>>(),
            );
            panels.push(StagePanel {
                cell: pair_index * stage.panels_per_pair() + stage_index,
                pair,
                heading: (pair_index == 0)
                    .then(|| stage.headings().get(stage_index).map(|h| (*h).to_string()))
                    .flatten(),
                layers,
                connectors: content
                    .connectors
                    .iter()
                    .map(|(role, dashed, lines)| StageConnectors {
                        role: (*role).into(),
                        dashed: *dashed,
                        polylines: lines
                            .iter()
                            .map(|line| line.iter().map(|r| project(r, pair)).collect())
                            .collect(),
                    })
                    .collect(),
                arrows: content
                    .arrows
                    .iter()
                    .map(|(role, arrows)| StageArrows {
                        role: (*role).into(),
                        arrows: arrows
                            .iter()
                            .map(|(start, step)| {
                                let s = project(start, pair);
                                let v = project(step, pair);
                                [s, [s[0] + v[0], s[1] + v[1]]]
                            })
                            .collect(),
                    })
                    .collect(),
                highlight: StageHighlight {
                    links: content
                        .links
                        .iter()
                        .map(|line| line.iter().map(|r| project(r, pair)).collect())
                        .collect(),
                    dashed_links: content.dashed_links,
                    step: content.step.map(|(start, end)| {
                        let s = project(&start, pair);
                        let e = project(&end, pair);
                        // The step is the displacement from now to next, drawn from now.
                        [s, [s[0] + (e[0] - s[0]), s[1] + (e[1] - s[1])]]
                    }),
                    rings: content
                        .rings
                        .iter()
                        .map(|(r, name)| HighlightRing {
                            point: project(r, pair),
                            role: RingRole::of_name(name),
                            name: None,
                        })
                        .collect(),
                },
                stack_note: None,
                legend,
                x_limits: limits[a],
                y_limits: limits[b],
                equal_aspect,
                zoomed: false,
                outside: Vec::new(),
            });
            layer_styles.push(content.styles.clone());
            legend_symbols.push(symbols);
            ring_names.push(
                content
                    .rings
                    .iter()
                    .map(|(_, name)| name.clone())
                    .collect::<Vec<_>>(),
            );
        }
    }
    let title = record_title(record, &pair_note);
    let mut notes = record_notes(record);
    let mut zoomed_variables = Vec::new();
    let mut outside_markers = 0;
    if !animated {
        // The static view lists only the entries with a marker or a visible connector line;
        // counted survivor entries and ring roles always stay.
        for (panel, symbols) in panels.iter_mut().zip(legend_symbols.iter_mut()) {
            let keep: Vec<bool> = panel.legend.iter().map(|e| e.present).collect();
            let mut k = keep.iter();
            panel.legend.retain(|_| *k.next().expect("aligned"));
            let mut k = keep.iter();
            symbols.retain(|_| *k.next().expect("aligned"));
        }
        // The stages of the one pair zoom on their own; a view of several pairs keeps one window
        // per variable in every stage, so the highlighted design keeps its place along each row.
        let (stages, equal_scale) = match stage {
            PopulationStage::ParticleSwarm => (0, true),
            _ if pairs.len() > 1 => (0, false),
            _ => (stage.panels_per_pair(), false),
        };
        if let Some((zoomed, outside, line)) =
            zoom(&mut panels, &limits, &names, stages, equal_scale)
        {
            zoomed_variables = zoomed;
            outside_markers = outside;
            notes.push(line);
        }
    }
    // A stack is counted within a fraction of the bound range, or of the shown axis range when
    // the axes are zoomed: on zoomed axes, designs within 0.5 % of the bound range can lie far
    // apart on the screen, and a count would then name designs that the panel shows apart.
    for (panel, groups) in panels.iter_mut().zip(&panel_stacks) {
        if groups.is_empty() {
            continue;
        }
        let [a, b] = panel.pair;
        let shown = [
            ranges[a].min(panel.x_limits.1 - panel.x_limits.0),
            ranges[b].min(panel.y_limits.1 - panel.y_limits.0),
        ];
        panel.stack_note = stack_note(groups, shown);
    }
    let footnote = (animated || panels.iter().any(|p| p.stack_note.is_some()))
        .then(|| STACK_FOOTNOTE.to_string());
    // Ring names are placed in the final panel geometry: groups use the shown axis spans.
    for (panel, names) in panels.iter_mut().zip(&ring_names) {
        let spans = [
            panel.x_limits.1 - panel.x_limits.0,
            panel.y_limits.1 - panel.y_limits.0,
        ];
        name_rings(&mut panel.highlight.rings, names, spans);
    }
    Ok(StageView {
        data: PopulationStageData {
            stage,
            iteration: record.iteration(),
            population_size: population_size(record),
            pairs,
            grid,
            panels,
            title,
            notes,
            footnote,
            zoomed_variables,
            outside_markers,
        },
        layer_styles,
        legend_symbols,
        names,
        bounds,
        design_limits: design,
        base_radius,
        animated,
    })
}

#[cfg(test)]
#[path = "../tests/private/stage_helpers.rs"]
mod stage_helpers;
