//! Movable-node truss studies: the optimization lesson, the component solution-space study, and
//! their shared model, limit, and figure helpers.
//!
//! Behavior: a movable node is a truss node whose coordinates a design chooses; the coordinates of
//! the movable nodes are the design variables. The catalogue entries of
//! `designopt_truss::movable_node_truss_study` give the truss, its bar properties, units, start,
//! and design spaces. The module has four parts.
//!
//! - Shared helpers: [`movable_node_mapping`] is the truss model as a bottom-up mapping
//!   (displacement in the load direction, mass, and the stress of each bar, with one
//!   structural-rejection column); [`movable_node_layout`] gives one component per movable node;
//!   [`movable_node_requirement_limits`] sets the limits of a displacement, mass, or combined study
//!   from the initial responses; [`movable_node_displacements`] solves the deformation of one
//!   drawn design.
//! - The optimization lesson [`run_movable_node_optimization`]: minimum displacement, minimum
//!   mass, and the best combined margin score with a point solver.
//! - The solution-space study [`run_movable_node_study`]: a box and planar-trimming and
//!   corner-removal component solution spaces for up to three requirement studies, with optional
//!   genetic-algorithm reference searches and independent validation draws.
//! - The figures: [`movable_node_truss_figure`] draws a truss figure with its region layers, and
//!   [`write_movable_node_figure`] saves it and, for a spatial truss, one camera turn: one GIF
//!   file at half the figure size (Cargo feature `gif-export`, on by default), and also SVG frames
//!   for a figure without region layers. [`movable_node_study_figures`] gives the metric and
//!   comparison views of one study.
//!
//! The library prints nothing. The binaries `application_truss_movable_node_optimization` and
//! `application_truss_movable_node_solution_spaces` print the lines that the progress callbacks
//! send and save the figures. [`optimization_results_settings`], [`optimization_results_record`],
//! [`study_results_settings`], and [`study_results_record`] build the `settings` and `results`
//! objects of the `Results.json` file of the two binaries under the DesignOptPy keys; they write
//! no file. DesignOptPy has the same studies in
//! `truss_movable_node_optimization.py`, `truss_movable_node_solution_spaces.py`, and
//! `truss_movable_node_figures.py`.
//!
//! Theory: the requirement limits are the responses of the initial truss, so the initial truss
//! lies on the boundary of every study. A component solution space is a Cartesian product of one
//! region per movable node: each node may take any position in its own region, whatever the other
//! nodes take, so each region lies in the coordinates of the node that it moves and is drawn at
//! that node. Native seeds (`ChaCha8Rng`) do not reproduce NumPy samples, so the regions and the
//! genetic-algorithm results differ from DesignOptPy; the deterministic rules (limits, scores,
//! view angles, rotation schedule) agree with DesignOptPy reference vectors.
//!
//! Host difference: the Rust truss model reports near-singular geometries through its acceptance
//! rule (`TrussError::DesignRejected` gives a rejected row) and through optional diagnostics, not
//! through a warning record, so the minimum-mass searches print no conditioning warning.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;
use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, MappedDesignEvaluator, MappingResponse,
    Result, format_general, sample_box,
};
use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
use designopt_plotting::style::{CYAN, MarkerShape, NEUTRAL_COLOR, PURPLE, YELLOW};
use designopt_plotting::{
    AzimuthRotationOptions, Camera3d, CandidateSliceData, NamedPlot, PlotOptions, Scene3d,
    SsoComparisonOptions, SsoComparisonRun, SsoMetricOptions, SvgPlot, TrussRegionLayer,
    TrussStructureData, TrussStructureOptions, azimuth_rotation_frame, sso_comparison_views,
    sso_metric_views, truss_structure_scene, truss_structure_with_regions_svg,
};
use designopt_point::accounting::EvaluationBudget;
use designopt_point::constrained::{ConstrainedOptions, SequentialOptions};
use designopt_point::population::{GeneticAlgorithmOptions, PopulationOptions};
use designopt_point::workflow::{
    MappedOptimizationResult, MappedOptions, PerformanceScoreOptions, PerformanceScorers,
    PointSolver, PopulationSolver, QuantityMappers, QuantityOptions, SolverSelection,
    optimize_performance_score, optimize_quantities_of_interest,
};
use designopt_regions::{
    CandidateRegion, GeometryWorkPolicy, Region, RegionError, RegionSamplingOptions, sample_region,
};
use designopt_sso::components::{
    ComponentIterationRecord, ComponentLayout, ComponentOptimizationResult, ComponentRegionKind,
    ComponentShapeType, ComponentSsoOptions, ComponentTrimmingOptions,
    initialize_component_regions, optimize_components_with,
};
use designopt_sso::purity::{
    PurityRegion, SolutionSpacePurityEstimate, estimate_solution_space_purity,
};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, LeannessPolicy,
    RandomProvenance, TrimOptions, TrimmingOrderMode, TrimmingPasses, optimize_box_with,
};
use designopt_truss::{
    MovableNodeProperties, MovableNodeTrussStudy, MovableNodeTrussStudyName, TrussError,
    TrussModel, analyze_truss, evaluate_movable_node_truss, movable_node_positions,
    movable_node_truss_study,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

use crate::RunOutput;
use crate::continuous_area_stiffness::{
    IterationLine, IterationLogLevel, kebab_case, report_iteration,
};
use crate::lesson_records::bounds_record;
use crate::run_results::{number, numbers, optional_count, optional_number, unavailable};
use crate::sso_figures::{box_run_history, component_run_history, region_slice};

/// Azimuth of the first frame of a rotating view, in degrees.
pub const ROTATION_INITIAL_AZIMUTH: f64 = 10.0;
/// Length of one camera turn of a rotating view, in seconds.
pub const ROTATION_DURATION: f64 = 5.0;
/// Frame rate of a rotating view; with the duration, 150 frames.
pub const ROTATION_FRAMES_PER_SECOND: f64 = 30.0;
/// Raster pixels per SVG pixel of the GIF turn of a spatial figure: half the figure size in each
/// direction (1280 by 960 pixels for a 2560 by 1920 figure), a quarter of the pixels.
pub const ROTATION_GIF_SCALE: f64 = 0.5;

/// The validation generator starts from `(seed + 104729) mod 2^32` by default, apart from the
/// search draws, which start from the seed itself.
const VALIDATION_SEED_OFFSET: u64 = 104_729;
/// Seeds and validation seeds lie in `[0, 2^32)`, the seed domain of DesignOptPy.
const SEED_LIMIT: u64 = 1 << 32;
/// Legend text of the box layer of a truss figure.
const BOX_LABEL: &str = "box solution space";
/// Legend text of the planar-trimming layer of a truss figure.
const PLANAR_LABEL: &str = "planar-trimming component solution spaces";
/// Legend text of the corner-removal layer of a truss figure.
const CORNER_LABEL: &str = "corner-removal component solution spaces";

/// Requirement study of the movable-node examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovableNodeStudyKind {
    /// The displacement may not exceed that of the initial truss, `displacement`.
    Displacement,
    /// The mass may not exceed that of the initial truss, `mass`.
    Mass,
    /// Both limits together, `displacement-and-mass`.
    DisplacementAndMass,
}

impl MovableNodeStudyKind {
    /// Every study kind, in run order.
    pub const ALL: [Self; 3] = [Self::Displacement, Self::Mass, Self::DisplacementAndMass];

    /// Return the stable name: `displacement`, `mass`, or `displacement-and-mass`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Displacement => "displacement",
            Self::Mass => "mass",
            Self::DisplacementAndMass => "displacement-and-mass",
        }
    }

    /// Return the label, a part of figure file names and printed lines: `Displacement`, `Mass`,
    /// or `DisplacementAndMass`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Displacement => "Displacement",
            Self::Mass => "Mass",
            Self::DisplacementAndMass => "DisplacementAndMass",
        }
    }

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error for any other text.
    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| designopt_core::choice_names::choice_name_matches(name, kind.name()))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!(
                    "unknown study {name:?}; use displacement, mass, or displacement-and-mass"
                ))
            })
    }
}
designopt_core::assert_choice_names!(MovableNodeStudyKind, name);

/// Component method of the solution-space study.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovableNodeComponentMethod {
    /// Planar trimming, `planar`: each node region is cut with planes.
    Planar,
    /// Corner removal, `corner`: axis-aligned corners are removed from each node region.
    Corner,
}

impl MovableNodeComponentMethod {
    /// Every component method, in run order.
    pub const ALL: [Self; 2] = [Self::Planar, Self::Corner];

    /// Return the stable name: `planar` or `corner`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Planar => "planar",
            Self::Corner => "corner",
        }
    }

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error for any other text.
    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|method| designopt_core::choice_names::choice_name_matches(name, method.name()))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!(
                    "unknown component method {name:?}; use planar or corner"
                ))
            })
    }

    /// Return the search method of the records.
    fn search_method(self) -> MovableNodeSearchMethod {
        match self {
            Self::Planar => MovableNodeSearchMethod::Planar,
            Self::Corner => MovableNodeSearchMethod::Corner,
        }
    }
}
designopt_core::assert_choice_names!(MovableNodeComponentMethod, name);

/// Search method of one record of the solution-space study.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovableNodeSearchMethod {
    /// The box search, `box`.
    Box,
    /// Planar-trimming components, `planar`.
    Planar,
    /// Corner-removal components, `corner`.
    Corner,
}

impl MovableNodeSearchMethod {
    /// Return the stable name: `box`, `planar`, or `corner`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Planar => "planar",
            Self::Corner => "corner",
        }
    }

    /// Return the figure label: `Box`, `Planar trimming`, or `Corner removal`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Planar => "Planar trimming",
            Self::Corner => "Corner removal",
        }
    }

    /// Return the color of the method in every figure. The box is the reference against which
    /// the component regions are compared, so it takes the neutral color; green and red stay
    /// reserved for good and bad designs, and blue is the optimized truss.
    fn color(self) -> [u8; 3] {
        match self {
            Self::Box => NEUTRAL_COLOR,
            Self::Planar => PURPLE,
            Self::Corner => CYAN,
        }
    }

    /// Return the comparison marker of the method: the DesignOptPy markers `x`, `o`, and `d`.
    fn marker(self) -> MarkerShape {
        match self {
            Self::Box => MarkerShape::Cross,
            Self::Planar => MarkerShape::Circle,
            Self::Corner => MarkerShape::ThinDiamond,
        }
    }

    /// Return the folder prefix of the metric views of the method: `PerformanceBox`,
    /// `PerformancePlanarTrimming`, or `PerformanceCornerRemoval`.
    fn folder(self) -> &'static str {
        match self {
            Self::Box => "PerformanceBox",
            Self::Planar => "PerformancePlanarTrimming",
            Self::Corner => "PerformanceCornerRemoval",
        }
    }
}

/// Point solver of the optimization lesson.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MovableNodeSolver {
    /// Sequential quadratic programming, `sqp`: a gradient method with finite differences.
    #[default]
    Sqp,
    /// The genetic algorithm, `genetic-algorithm`: a stochastic population method.
    GeneticAlgorithm,
}

impl MovableNodeSolver {
    /// Every solver.
    pub const ALL: [Self; 2] = [Self::Sqp, Self::GeneticAlgorithm];

    /// Return the stable name: `sqp` or `genetic-algorithm`, the names of DesignOptPy `solve`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sqp => "sqp",
            Self::GeneticAlgorithm => "genetic-algorithm",
        }
    }

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error for any other text.
    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|solver| designopt_core::choice_names::choice_name_matches(name, solver.name()))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!(
                    "unknown solver {name:?}; use sqp or genetic-algorithm"
                ))
            })
    }
}
designopt_core::assert_choice_names!(MovableNodeSolver, name);

/// Return the truss model of a movable-node study as a bottom-up mapping.
///
/// Input: a catalogue entry of `designopt_truss::movable_node_truss_study`. Output: a closure that
/// maps finite design rows of shape `(n_samples, n_movable_coordinates)`, node-major, to the
/// performance columns `displacement_in_load_direction` (`study.units.length`), `mass`
/// (`study.units.mass`), and `stress[i]` (`study.units.stress`) of every bar `i`, and one physical
/// feasibility column: `-inf` for an accepted geometry and `+inf` for a rejected one (a
/// zero-length bar, a collapsed node, or a mechanism). A rejected row has `+inf` in every
/// performance column. A closure is a `BottomUpMapping`, so the point workflows and
/// `MappedDesignEvaluator` take it directly.
///
/// The closure calls `evaluate_movable_node_truss` with the bar area, the Young's modulus, and the
/// density of the entry. No second moment of area is given, so the model has no buckling column.
/// Errors of a call: the input and numerical errors of `evaluate_movable_node_truss`, converted to
/// `DesignOptError`.
pub fn movable_node_mapping(
    study: &MovableNodeTrussStudy,
) -> impl FnMut(ArrayView2<'_, f64>) -> Result<MappingResponse> + '_ {
    let properties = movable_node_properties(study);
    move |designs: ArrayView2<'_, f64>| -> Result<MappingResponse> {
        evaluate_movable_node_truss(designs, &study.definition, &properties)?
            .into_mapping_response()
    }
}

/// Return the fixed bar properties of a study: its area and modulus for every bar, and its
/// density, which adds the mass column.
fn movable_node_properties(study: &MovableNodeTrussStudy) -> MovableNodeProperties {
    let mut properties = MovableNodeProperties::new(study.cross_section_area, study.young_modulus);
    properties.density = Some(study.density.into());
    properties
}

/// Return one component per movable node of a movable-node study.
///
/// Input: a catalogue entry. Output: component `j` holds the `d` design columns `d * j` to
/// `d * j + d - 1` of the `j`-th movable node row, in row order, where `d` is 2 (planar) or 3
/// (spatial). A component is a group of design variables.
///
/// Errors: `InvalidInput("the movable-node studies need complete movable coordinate rows")` when
/// a node row has fixed and movable (NaN) coordinates. Every movable node of the seven catalogue
/// entries has a complete row, so the design columns of one node are contiguous.
pub fn movable_node_layout(study: &MovableNodeTrussStudy) -> Result<ComponentLayout> {
    let positions = study.definition.node_positions();
    let dimension = positions.ncols();
    let mut nodes = 0;
    for row in positions.rows() {
        let free = row.iter().filter(|value| value.is_nan()).count();
        if free > 0 && free < dimension {
            return Err(DesignOptError::InvalidInput(
                "the movable-node studies need complete movable coordinate rows".into(),
            ));
        }
        nodes += usize::from(free > 0);
    }
    ComponentLayout::new(
        (0..nodes)
            .map(|node| (dimension * node..dimension * (node + 1)).collect())
            .collect(),
        dimension * nodes,
    )
}

/// Return the performance limits of one requirement study of a movable-node truss.
///
/// Inputs: `initial_performance`, the response row of the initial truss `[d0, m0, stress...]`
/// with a finite positive displacement `d0` and mass `m0` and at least two entries; `kind`, the
/// study. Output: `lower = [0, 0, -inf, ...]`, one entry per response, and `upper` with `+inf`
/// everywhere except `upper[0] = d0` (displacement and combined studies) and `upper[1] = m0` (mass
/// and combined studies).
///
/// Errors: `InvalidInput` for a row of fewer than two entries, or a `d0` or `m0` that is not finite
/// and positive.
///
/// Theory: the limits are the responses of the initial truss, so the initial truss lies on the
/// boundary of every study: a good design is never more flexible or heavier than the initial
/// truss. The lower limits 0 are physical, because displacement and mass are nonnegative. They
/// also set the normalization of the relative deficits: with the limits `[0, y0]`, the relative
/// deficit of a response `y` is `max(-y / y0, y / y0 - 1)`. The stress columns have no limits, so
/// they are diagnostics.
pub fn movable_node_requirement_limits(
    initial_performance: ArrayView1<'_, f64>,
    kind: MovableNodeStudyKind,
) -> Result<(Array1<f64>, Array1<f64>)> {
    if initial_performance.len() < 2 {
        return Err(DesignOptError::InvalidInput(
            "initial_performance must be a row of at least two responses".into(),
        ));
    }
    if !initial_performance
        .iter()
        .take(2)
        .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "the initial displacement and mass must be finite and positive".into(),
        ));
    }
    let count = initial_performance.len();
    let mut lower = Array1::from_elem(count, f64::NEG_INFINITY);
    lower[0] = 0.0;
    lower[1] = 0.0;
    let mut upper = Array1::from_elem(count, f64::INFINITY);
    if kind != MovableNodeStudyKind::Mass {
        upper[0] = initial_performance[0];
    }
    if kind != MovableNodeStudyKind::Displacement {
        upper[1] = initial_performance[1];
    }
    Ok((lower, upper))
}

/// Return the evaluator of one requirement study: the truss mapping with the study limits as
/// performance requirements and the structural-rejection column as the physical feasibility
/// requirement (satisfied at `-inf`, violated at `+inf`).
fn study_evaluator<'s>(
    study: &'s MovableNodeTrussStudy,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Result<MappedDesignEvaluator<impl FnMut(ArrayView2<'_, f64>) -> Result<MappingResponse> + 's>>
{
    MappedDesignEvaluator::new(
        movable_node_mapping(study),
        DeficitConversionPolicy {
            lower_limit: Some(lower.clone()),
            upper_limit: Some(upper.clone()),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )
}

/// Return the static three-dimensional view of a spatial study from its camera position.
///
/// Input: a catalogue entry. Output: `(azimuth, elevation)` in degrees, or `None` when the entry
/// has no camera position (every planar entry and `18-coordinate-spatial`), the initial node
/// positions cannot be filled, or the camera sits at the target.
///
/// The target `c` is the center of the bounding box of the node positions at the initial design:
/// per coordinate, `(min + max) / 2`. With `v = camera_position - c`, the azimuth is
/// `degrees(atan2(v_y, v_x))` and the elevation is `degrees(atan2(v_z, hypot(v_x, v_y)))`. The
/// scene views are orthographic, so only the direction from the target to the camera matters, not
/// its distance. For `9-coordinate-spatial`, the view is about (-72.5, 30.0) degrees; for
/// `36-coordinate-spatial`, about (-65.4, 30.5) degrees.
pub fn movable_node_view_angles(study: &MovableNodeTrussStudy) -> Option<(f64, f64)> {
    let camera = study.camera_position?;
    let positions = movable_node_positions(
        study.initial_design.view().insert_axis(Axis(0)),
        &study.definition,
    )
    .ok()?;
    let geometry = positions.index_axis(Axis(0), 0);
    let mut direction = [0.0; 3];
    for (axis, value) in direction.iter_mut().enumerate() {
        let column = geometry.column(axis);
        let (low, high) = column
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
                (l.min(v), h.max(v))
            });
        *value = camera[axis] - (low + high) / 2.0;
    }
    if direction.iter().all(|&value| value == 0.0) {
        return None;
    }
    let azimuth = direction[1].atan2(direction[0]).to_degrees();
    let elevation = direction[2]
        .atan2(direction[0].hypot(direction[1]))
        .to_degrees();
    Some((azimuth, elevation))
}

/// Return the node displacements of one design, or `None` when it has no equilibrium.
///
/// Inputs: a catalogue entry and one finite design of `n_movable_coordinates` values, node-major.
/// Output: `Ok(Some(displacements))` of shape `(n_nodes, n_dimensions)` in `study.units.length`,
/// or `Ok(None)` when the truss analysis rejects the geometry (`TrussError::DesignRejected`), for
/// example a rejected optimum of a stochastic solver or a sampled truss with a collapsed node.
///
/// Errors: the input and numerical errors of `movable_node_positions`, `TrussModel::new`, and
/// `analyze_truss`.
///
/// The function fills the movable coordinates with `movable_node_positions` and solves the linear
/// equilibrium with `analyze_truss`. The evaluator rejects such a row instead of failing, so one
/// rejected design must not abort the figures: the caller draws it without deformation and prints
/// `"{what} has no equilibrium; it is drawn without deformation."`.
pub fn movable_node_displacements(
    study: &MovableNodeTrussStudy,
    design: ArrayView1<'_, f64>,
) -> Result<Option<Array2<f64>>> {
    let definition = &study.definition;
    let positions = movable_node_positions(design.insert_axis(Axis(0)), definition)?;
    let model = TrussModel::new(
        positions.index_axis(Axis(0), 0).to_owned(),
        definition.connectivity().clone(),
        study.cross_section_area,
        study.young_modulus,
        definition.node_forces().clone(),
        definition.prescribed_displacements().clone(),
    );
    match model.and_then(|model| analyze_truss(&model, None)) {
        Ok(result) => Ok(Some(result.displacements)),
        Err(TrussError::DesignRejected(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Options of the movable-node optimization lesson.
///
/// `Default::default()` is the full lesson: `16-coordinate-planar` with sequential quadratic
/// programming (SQP) and its solver default limit of 100 iterations per problem.
/// [`MovableNodeOptimizationOptions::fast_first_run`] stops each problem after 5 iterations.
#[derive(Debug, Clone)]
pub struct MovableNodeOptimizationOptions {
    /// Catalogue entry. Default `16-coordinate-planar`.
    pub topology: MovableNodeTrussStudyName,
    /// Point solver of all three problems. Default `Sqp`.
    pub solver: MovableNodeSolver,
    /// Iteration limit of each problem. `None` (default) keeps the solver default: 100 SQP
    /// iterations or 100 generations of the genetic algorithm.
    pub max_iterations: Option<usize>,
    /// Largest number of model rows of each problem (`EvaluationBudget::total`). `None` (default)
    /// sets no budget.
    pub max_evaluations: Option<usize>,
    /// Seed of the genetic algorithm, in `[0, 2^32)`. Default 4. SQP draws nothing. Native seeds do
    /// not reproduce NumPy samples.
    pub seed: u64,
}

impl Default for MovableNodeOptimizationOptions {
    /// Return the full lesson: `16-coordinate-planar`, SQP, solver default iterations, no budget,
    /// seed 4.
    fn default() -> Self {
        Self {
            topology: MovableNodeTrussStudyName::SixteenCoordinatePlanar,
            solver: MovableNodeSolver::Sqp,
            max_iterations: None,
            max_evaluations: None,
            seed: 4,
        }
    }
}

impl MovableNodeOptimizationOptions {
    /// Return the small settings of a fast first run: at most 5 solver iterations per problem.
    /// The other settings keep their defaults. The problems then stop at their iteration limit,
    /// so the designs are not yet optimal.
    pub fn fast_first_run() -> Self {
        Self {
            max_iterations: Some(5),
            ..Self::default()
        }
    }

    /// Check every setting against its documented domain. Return an input error for a seed of
    /// at least `2^32`. Both solvers have an iteration limit, so every `max_iterations` applies.
    pub fn validate(&self) -> Result<()> {
        if self.seed >= SEED_LIMIT {
            return Err(DesignOptError::InvalidInput(
                "seed must lie in [0, 2^32)".into(),
            ));
        }
        Ok(())
    }

    /// Return the native solver of these options: SQP with the iteration limit, or the genetic
    /// algorithm with the iteration limit as its generation count and `seed` as its seed.
    fn point_solver(&self) -> PointSolver {
        match self.solver {
            MovableNodeSolver::Sqp => {
                let defaults = SequentialOptions::default();
                PointSolver::Sqp(SequentialOptions {
                    common: ConstrainedOptions {
                        max_iterations: self
                            .max_iterations
                            .unwrap_or(defaults.common.max_iterations),
                        ..defaults.common.clone()
                    },
                    ..defaults
                })
            }
            MovableNodeSolver::GeneticAlgorithm => {
                genetic_algorithm(None, self.max_iterations, self.seed)
            }
        }
    }
}

/// Return the genetic-algorithm solver with an optional population size, an optional generation
/// count (`None` keeps the defaults: 40 members, 100 generations), and the seed of its
/// `ChaCha8Rng` stream, which the workflow creates.
fn genetic_algorithm(
    population_size: Option<usize>,
    max_iterations: Option<usize>,
    seed: u64,
) -> PointSolver {
    let defaults = PopulationOptions::default();
    PointSolver::GeneticAlgorithm(PopulationSolver {
        options: GeneticAlgorithmOptions {
            population: PopulationOptions {
                population_size: population_size.unwrap_or(defaults.population_size),
                max_iterations: max_iterations.unwrap_or(defaults.max_iterations),
                ..defaults
            },
            ..GeneticAlgorithmOptions::default()
        },
        seed,
        ..PopulationSolver::default()
    })
}

/// The complete movable-node optimization lesson.
#[derive(Debug, Clone)]
pub struct MovableNodeOptimization {
    /// Catalogue entry: the truss, its materials, units, start, and design spaces.
    pub study: MovableNodeTrussStudy,
    /// Names of the response columns: displacement, mass, and the stress of each bar.
    pub performance_names: Vec<String>,
    /// Responses of the initial truss: displacement, mass, and the stress of each bar.
    pub initial_performance: Array1<f64>,
    /// Minimum-displacement result over the displacement design space. Its objective is the
    /// displacement, `None` when the budget denied the first batch, `+inf` for a rejected design.
    pub displacement: MappedOptimizationResult,
    /// Minimum-mass result over the mass design space, with the objective rules of `displacement`.
    pub mass: MappedOptimizationResult,
    /// Best combined margin score over the displacement design space; its objective is the score.
    pub combined: MappedOptimizationResult,
    /// Start of the combined problem; it equals `displacement.design`.
    pub combined_start_design: Array1<f64>,
    /// Responses of the combined design, with `+inf` for a rejected geometry.
    pub combined_performance: Array1<f64>,
    /// Responses of the three designs, one row per problem in the order displacement, mass,
    /// combined, for the summary table.
    pub design_performance: Array2<f64>,
    /// Wall-clock seconds of the three problems and the response checks.
    pub elapsed_seconds: f64,
}

/// Solve the three problems without progress output. Inputs, outputs, and errors follow
/// [`run_movable_node_optimization_with_progress`].
pub fn run_movable_node_optimization(
    options: &MovableNodeOptimizationOptions,
) -> Result<MovableNodeOptimization> {
    run_movable_node_optimization_with_progress(options, &mut |_| Ok(()))
}

/// Solve the displacement, mass, and combined problems of a movable-node truss.
///
/// Behavior: evaluate the initial truss, minimize the displacement over the displacement design
/// space and the mass over the mass design space, both from the initial truss, and then minimize
/// the combined performance score over the displacement design space from the displacement
/// design. After each problem, send its lines to `progress` at once: the optimum with the units of
/// the study, then `"  status {status}, success {true|false}, {n} model evaluations."`. A combined
/// score that is not negative (or unavailable) adds
/// `"  The combined design did not leave the initial truss: its score is not negative."`. An
/// unavailable objective prints `unavailable`; values use six significant digits
/// (`format_general(value, 6)`). An error from `progress` stops the lesson and is returned.
///
/// Inputs: `options` (see [`MovableNodeOptimizationOptions`]). Output: the lesson record.
/// Errors: the input errors of `options.validate()` and of [`movable_node_layout`], and the errors
/// of the truss model and of the point workflows. An ordinary solver stop is `Ok` with its status.
///
/// Score (theory). With the limits `[0, y0]` of a response `y`, the relative deficit is
/// `max(-y / y0, y / y0 - 1)`: `y / y0 - 1` while `y >= y0 / 2`. A margin is a negative deficit
/// taken with a positive sign; a margin of 0.1 means a response 10 percent below the initial one.
/// A good design (both deficits at most zero) gets the score `-sqrt(margin_d * margin_m)`, the
/// negative geometric mean of its margins. A bad design gets the Euclidean norm of its positive
/// deficits, and a rejected design `+inf`. The stress columns have no limits, so they are neutral.
/// This is the default scoring of `optimize_performance_score`.
///
/// Why the combined problem starts at the displacement design. At the initial truss both margins
/// are zero, so the score is 0. Near it, the score falls only along directions that lower
/// displacement and mass together, and rises in proportion to the step along any other direction.
/// The score has no gradient there; such a point is called a kink. A gradient method with finite
/// differences can step out of the improving directions, shorten its step below its tolerance,
/// and stop at the initial truss with score 0, although the initial truss is not a local minimum.
/// The displacement design has a positive displacement margin; near it only the mass limit can be
/// violated, the score equals the smooth mass deficit, and it keeps falling into the good region.
/// The limits stay at the initial responses, so a good combined design is never more flexible or
/// heavier than the initial truss.
///
/// Limits: each result is a local optimum; a termination status does not certify a global
/// optimum. Stresses are diagnostics without limits. If the displacement solve does not leave the
/// initial truss, the combined solve starts at the kink and can stop there with score 0.
pub fn run_movable_node_optimization_with_progress(
    options: &MovableNodeOptimizationOptions,
    progress: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<MovableNodeOptimization> {
    options.validate()?;
    let started = Instant::now();
    let study = movable_node_truss_study(options.topology);
    // Every movable node must have a complete coordinate row; the layout checks it.
    movable_node_layout(&study)?;
    let units = study.units;
    let solver = options.point_solver();
    let mapped = MappedOptions {
        evaluation_budget: EvaluationBudget {
            total: options.max_evaluations,
        },
        ..MappedOptions::default()
    };
    let quantity_options = QuantityOptions {
        mapped: mapped.clone(),
        ..QuantityOptions::default()
    };

    // Step 1: the responses of the initial truss.
    let initial = study.initial_design.view().insert_axis(Axis(0));
    let response =
        evaluate_movable_node_truss(initial, &study.definition, &movable_node_properties(&study))?;
    let performance_names = response.performance_names.clone();
    let initial_performance = response.performance.row(0).to_owned();
    let mut mapping = movable_node_mapping(&study);

    // Step 2: minimize the displacement over the displacement design space.
    let space = &study.displacement_design_space;
    let displacement = optimize_quantities_of_interest(
        &mut mapping,
        initial,
        space.lower().view(),
        space.upper().view(),
        &mut QuantityMappers {
            objective: &mut |performance: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| {
                Ok(performance.column(0).insert_axis(Axis(1)).to_owned())
            },
            inequality: None,
            equality: None,
            combined: None,
        },
        SolverSelection::Native(&solver),
        &quantity_options,
    )?;
    progress(&format!(
        "Minimum displacement: {} {} (initial {} {}).",
        optional_general(displacement.objective),
        units.length,
        format_general(initial_performance[0], 6),
        units.length
    ))?;
    progress(&status_line(&displacement))?;

    // Step 3: minimize the mass over the mass design space.
    let mass_space = &study.mass_design_space;
    let mass = optimize_quantities_of_interest(
        &mut mapping,
        initial,
        mass_space.lower().view(),
        mass_space.upper().view(),
        &mut QuantityMappers {
            objective: &mut |performance: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| {
                Ok(performance.column(1).insert_axis(Axis(1)).to_owned())
            },
            inequality: None,
            equality: None,
            combined: None,
        },
        SolverSelection::Native(&solver),
        &quantity_options,
    )?;
    progress(&format!(
        "Minimum mass: {} {} (initial {} {}).",
        optional_general(mass.objective),
        units.mass,
        format_general(initial_performance[1], 6),
        units.mass
    ))?;
    progress(&status_line(&mass))?;

    // Step 4: minimize the combined score from the displacement design, which avoids the kink of
    // the score at the initial truss.
    let (lower, upper) = movable_node_requirement_limits(
        initial_performance.view(),
        MovableNodeStudyKind::DisplacementAndMass,
    )?;
    let mut evaluator = study_evaluator(&study, &lower, &upper)?;
    let combined_start_design = displacement.design.clone();
    let combined = optimize_performance_score(
        &mut evaluator,
        combined_start_design.view().insert_axis(Axis(0)),
        space.lower().view(),
        space.upper().view(),
        SolverSelection::Native(&solver),
        &PerformanceScoreOptions {
            mapped,
            ..PerformanceScoreOptions::default()
        },
        PerformanceScorers::default(),
    )?;
    let mut designs = Array2::zeros((3, study.initial_design.len()));
    for (row, result) in [&displacement, &mass, &combined].into_iter().enumerate() {
        designs.row_mut(row).assign(&result.design);
    }
    let design_performance = mapping(designs.view())?.performance_measure().clone();
    progress(&format!(
        "Best combined score: {} (displacement {} {}, mass {} {}).",
        optional_general(combined.objective),
        format_general(design_performance[[2, 0]], 6),
        units.length,
        format_general(design_performance[[2, 1]], 6),
        units.mass
    ))?;
    progress(&status_line(&combined))?;
    if !combined.objective.is_some_and(|score| score < 0.0) {
        progress(
            "  The combined design did not leave the initial truss: its score is not negative.",
        )?;
    }
    // The mapping and the evaluator borrow the study, which the record takes over.
    drop(mapping);
    drop(evaluator);
    Ok(MovableNodeOptimization {
        combined_performance: design_performance.row(2).to_owned(),
        study,
        performance_names,
        initial_performance,
        displacement,
        mass,
        combined,
        combined_start_design,
        design_performance,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Return six significant digits of an available value, or `unavailable`.
fn optional_general(value: Option<f64>) -> String {
    value.map_or_else(
        || "unavailable".to_string(),
        |value| format_general(value, 6),
    )
}

/// Return the status line of one point problem: the qualified status, the success flag
/// (`true` or `false`, the `Summary.csv` spelling), and the number of model rows.
fn status_line(result: &MappedOptimizationResult) -> String {
    format!(
        "  status {}, success {}, {} model evaluations.",
        result.optimization.status.as_str(),
        result.optimization.success,
        result.number_of_evaluations
    )
}

/// Return the comma-separated summary table of the optimization lesson: one row per problem.
///
/// Columns: `problem,objective,displacement,mass,status,success,evaluations,x0,x1,...`, one `x`
/// column per design coordinate. `problem` is the study kind name; `success` is `true` or
/// `false`; an unavailable objective is an empty field, and the `+inf` objective of a rejected
/// design is `inf`. Floats use `{:e}`, the shortest round-trip text in exponent form.
pub fn optimization_summary_table(lesson: &MovableNodeOptimization) -> String {
    let coordinates = lesson.study.initial_design.len();
    let mut table = String::from("problem,objective,displacement,mass,status,success,evaluations");
    for index in 0..coordinates {
        table.push_str(&format!(",x{index}"));
    }
    table.push('\n');
    let results = [&lesson.displacement, &lesson.mass, &lesson.combined];
    for ((kind, result), response) in MovableNodeStudyKind::ALL
        .into_iter()
        .zip(results)
        .zip(lesson.design_performance.rows())
    {
        table.push_str(&format!(
            "{},{},{:e},{:e},{},{},{}",
            kind.name(),
            result
                .objective
                .map_or(String::new(), |value| format!("{value:e}")),
            response[0],
            response[1],
            result.optimization.status.as_str(),
            result.optimization.success,
            result.number_of_evaluations
        ));
        for value in &result.design {
            table.push_str(&format!(",{value:e}"));
        }
        table.push('\n');
    }
    table
}

/// Options of the movable-node component solution-space study.
///
/// `Default::default()` is the full study of the DesignOptPy defaults: the 36-coordinate spatial
/// truss, the displacement study with the box and planar trimming, and the catalogue budgets of
/// 300 iterations per phase of 100 samples with 1000 to 10000 padding rows. It is a long run in the
/// release build and a very long run in the debug build.
/// [`MovableNodeStudyOptions::fast_first_run`] uses the 4-coordinate planar truss with 10
/// iterations per phase.
#[derive(Debug, Clone)]
pub struct MovableNodeStudyOptions {
    /// Catalogue entry. Default `36-coordinate-spatial`.
    pub topology: MovableNodeTrussStudyName,
    /// Nonempty selection of unique requirement studies. They run in the order displacement,
    /// mass, displacement and mass, whatever the order here. Default `[Displacement]`.
    pub studies: Vec<MovableNodeStudyKind>,
    /// Unique component methods, run in the order planar, corner after the box. Empty runs the
    /// box only. Default `[Planar]`.
    pub component_methods: Vec<MovableNodeComponentMethod>,
    /// Start each component search from the box of the study instead of the initial design.
    /// Default false.
    pub start_components_from_box: bool,
    /// Positive samples per iteration of every search. `None` (default) takes the catalogue value
    /// (100).
    pub number_samples: Option<usize>,
    /// Fixed iterations of each phase in every study. `None` (default) takes the catalogue value
    /// of each study.
    pub maximum_iterations_per_phase: Option<usize>,
    /// Finite nonnegative initial growth rate of every search. `None` (default) takes the
    /// catalogue value: the displacement rate for the displacement and combined studies, the mass
    /// rate for the mass study.
    pub growth_rate: Option<f64>,
    /// Trimming-pass policy of every search. `None` (default) takes the catalogue value
    /// (`reduced`).
    pub trimming_passes: Option<TrimmingPasses>,
    /// Largest number of model rows of each search. `None` (default) sets no limit.
    pub maximum_function_evaluations: Option<usize>,
    /// Fewest padding rows of each component iteration. Default 1000.
    pub minimum_padding: usize,
    /// Most padding rows of each component iteration, at least `minimum_padding`. Default 10000.
    pub maximum_padding: usize,
    /// Independent designs drawn inside each final region to check it. Zero (default) skips the
    /// check, and every `validation` is `None`.
    pub validation_samples: usize,
    /// Seed of the validation generators, in `[0, 2^32)`. `None` (default) uses
    /// `(seed + 104729) mod 2^32`.
    pub validation_seed: Option<u64>,
    /// Before the studies, minimize the displacement, the mass, or the combined score of each
    /// enabled study with the genetic algorithm, for comparison. The references do not change the
    /// limits. Default false.
    pub reference_searches: bool,
    /// Positive population size of the genetic algorithm. `None` (default) keeps 40.
    pub reference_population_size: Option<usize>,
    /// Positive number of generations of the genetic algorithm. `None` (default) keeps 100.
    pub reference_max_iterations: Option<usize>,
    /// Trusses drawn inside a region of each study for the figures ([`draw_study_trusses`]).
    /// `None` takes the catalogue value; `Some(0)` draws none. Default `Some(3)`.
    pub random_truss_count: Option<usize>,
    /// Seed of every search, of the sampled trusses, and of the genetic algorithm, in
    /// `[0, 2^32)`. Default 4. Native seeds do not reproduce NumPy samples.
    pub seed: u64,
    /// Iteration records sent to the progress callback. Default `Info`.
    pub iteration_log: IterationLogLevel,
    /// Retain the iteration records of every search. The metric and comparison views of
    /// [`movable_node_study_figures`] need them. Default true.
    pub keep_diagnostics: bool,
}

impl Default for MovableNodeStudyOptions {
    /// Return the full study configuration. See the type documentation for its cost.
    fn default() -> Self {
        Self {
            topology: MovableNodeTrussStudyName::ThirtySixCoordinateSpatial,
            studies: vec![MovableNodeStudyKind::Displacement],
            component_methods: vec![MovableNodeComponentMethod::Planar],
            start_components_from_box: false,
            number_samples: None,
            maximum_iterations_per_phase: None,
            growth_rate: None,
            trimming_passes: None,
            maximum_function_evaluations: None,
            minimum_padding: 1000,
            maximum_padding: 10_000,
            validation_samples: 0,
            validation_seed: None,
            reference_searches: false,
            reference_population_size: None,
            reference_max_iterations: None,
            random_truss_count: Some(3),
            seed: 4,
            iteration_log: IterationLogLevel::Info,
            keep_diagnostics: true,
        }
    }
}

impl MovableNodeStudyOptions {
    /// Return the small settings of a fast first run: the 4-coordinate planar truss with 10
    /// iterations per phase. The other settings keep their defaults. The smaller budget gives
    /// smaller regions.
    pub fn fast_first_run() -> Self {
        Self {
            topology: MovableNodeTrussStudyName::FourCoordinatePlanar,
            maximum_iterations_per_phase: Some(10),
            ..Self::default()
        }
    }

    /// Check every setting against its documented domain. Return an input error for the first
    /// violation: an empty or repeated study selection, a repeated component method, zero
    /// samples, a growth rate that is not finite and nonnegative, a minimum padding above the
    /// maximum, a zero reference population size or generation count, or a seed or validation
    /// seed of at least `2^32`.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: &str| Err(DesignOptError::InvalidInput(message.into()));
        let unique_studies = self
            .studies
            .iter()
            .enumerate()
            .all(|(index, kind)| !self.studies[..index].contains(kind));
        if self.studies.is_empty() || !unique_studies {
            return invalid("studies must be a nonempty selection of unique studies");
        }
        let unique_methods = self
            .component_methods
            .iter()
            .enumerate()
            .all(|(index, method)| !self.component_methods[..index].contains(method));
        if !unique_methods {
            return invalid("component methods must be a selection of unique methods");
        }
        if self.number_samples == Some(0) {
            return invalid("number_samples must be positive");
        }
        if self
            .growth_rate
            .is_some_and(|rate| !(rate.is_finite() && rate >= 0.0))
        {
            return invalid("growth_rate must be finite and nonnegative");
        }
        if self.minimum_padding > self.maximum_padding {
            return invalid("minimum padding must not exceed maximum padding");
        }
        if self.reference_population_size == Some(0) || self.reference_max_iterations == Some(0) {
            return invalid("reference population size and generations must be positive");
        }
        if self.seed >= SEED_LIMIT || self.validation_seed.is_some_and(|seed| seed >= SEED_LIMIT) {
            return invalid("seed and validation seed must lie in [0, 2^32)");
        }
        Ok(())
    }

    /// Return the selected studies in run order: displacement, mass, displacement and mass.
    pub fn studies_in_run_order(&self) -> Vec<MovableNodeStudyKind> {
        MovableNodeStudyKind::ALL
            .into_iter()
            .filter(|kind| self.studies.contains(kind))
            .collect()
    }

    /// Return the selected component methods in run order: planar, corner.
    pub fn component_methods_in_run_order(&self) -> Vec<MovableNodeComponentMethod> {
        MovableNodeComponentMethod::ALL
            .into_iter()
            .filter(|method| self.component_methods.contains(method))
            .collect()
    }

    /// Return the validation seed: the option, else `(seed + 104729) mod 2^32`.
    pub fn resolved_validation_seed(&self) -> u64 {
        self.validation_seed
            .unwrap_or((self.seed + VALIDATION_SEED_OFFSET) % SEED_LIMIT)
    }
}

/// Search result of one method and its complete returned evidence.
#[derive(Debug, Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Cold study records retain direct educational evidence, as in the continuous-area study."
)]
pub enum MovableNodeSearchResult {
    /// Box solution-space search.
    Box(BoxOptimizationResult),
    /// Product of component regions from planar trimming or corner removal.
    Components(ComponentOptimizationResult),
}

impl MovableNodeSearchResult {
    /// Return the termination reason in the kebab-case form of the result records, such as
    /// `iteration-limit`.
    pub fn status(&self) -> String {
        kebab_case(&match self {
            Self::Box(result) => format!("{:?}", result.termination_reason),
            Self::Components(result) => format!("{:?}", result.termination_reason),
        })
    }

    /// Return the number of completed iterations, counted also without retained records.
    pub fn n_iterations(&self) -> usize {
        match self {
            Self::Box(result) => result.n_iterations,
            Self::Components(result) => result.n_iterations,
        }
    }
}

/// One method of one study: its result, normalized measure, validation, and time.
#[derive(Debug, Clone)]
pub struct MovableNodeSearch {
    /// Method of the search.
    pub method: MovableNodeSearchMethod,
    /// Full native result, including termination, actual work, the options, and the retained
    /// iteration records.
    pub result: MovableNodeSearchResult,
    /// Returned measure divided by the volume of the design space, in `[0, 1]`. `None` when the
    /// search completed no iteration or reported no finite final measure.
    pub normalized_measure: Option<f64>,
    /// Independent validation evidence of the returned region, or `None` with
    /// `validation_samples == 0`. Its purity and interval are `None` when a component region
    /// could not be filled with draws.
    pub validation: Option<SolutionSpacePurityEstimate>,
    /// Nonnegative wall-clock seconds of the search and its validation.
    pub elapsed_seconds: f64,
}

/// One requirement study: its limits, its resolved budgets, and its searches.
///
/// Host difference: the DesignOptPy study record also holds `sampled_designs` and
/// `sampled_method`, because its `run()` draws the figures itself. The Rust library run draws no
/// figure, so this record has no such fields (they would always be empty); the binary gets the
/// same evidence from [`draw_study_trusses`].
#[derive(Debug, Clone)]
pub struct MovableNodeStudyRun {
    /// Requirement study.
    pub kind: MovableNodeStudyKind,
    /// Design space of the study: the mass design space for `Mass`, else the displacement design
    /// space of the catalogue entry.
    pub design_space: DesignBox,
    /// Lower performance limits of [`movable_node_requirement_limits`].
    pub performance_lower: Array1<f64>,
    /// Upper performance limits of [`movable_node_requirement_limits`].
    pub performance_upper: Array1<f64>,
    /// Fixed number of iterations of each phase.
    pub maximum_iterations_per_phase: usize,
    /// Initial growth rate of every search of the study.
    pub growth_rate: f64,
    /// The box search first, then the component methods in the order planar, corner.
    pub searches: Vec<MovableNodeSearch>,
}

/// One genetic-algorithm reference search.
#[derive(Debug, Clone)]
pub struct MovableNodeReferenceSearch {
    /// Study whose objective the search minimizes: the displacement, the mass, or the combined
    /// margin score.
    pub kind: MovableNodeStudyKind,
    /// Design, objective, and solver evidence of the search.
    pub result: MappedOptimizationResult,
    /// The explicit genetic-algorithm settings (DesignOptPy `options`), with the seed of its stream.
    pub solver: PointSolver,
}

/// Designs drawn for the figures of one study, and the region they come from.
#[derive(Debug, Clone)]
pub struct StudyTrusses {
    /// Region of the designs: the planar regions, else the corner regions, else the box.
    pub method: MovableNodeSearchMethod,
    /// One design per row, `(count, n_movable_coordinates)`.
    pub designs: Array2<f64>,
}

/// The complete movable-node solution-space study.
#[derive(Debug, Clone)]
pub struct MovableNodeSolutionSpaceStudy {
    /// Catalogue entry: the truss, its materials, units, start, design spaces, and settings.
    pub study: MovableNodeTrussStudy,
    /// One component per movable node: the design columns of each node.
    pub component_layout: ComponentLayout,
    /// Names of the response columns: displacement, mass, and the stress of each bar.
    pub performance_names: Vec<String>,
    /// Responses of the initial truss.
    pub initial_performance: Array1<f64>,
    /// One reference search per enabled study, in study order; empty without reference searches.
    pub references: Vec<MovableNodeReferenceSearch>,
    /// Enabled studies in the order displacement, mass, displacement and mass.
    pub studies: Vec<MovableNodeStudyRun>,
    /// Wall-clock seconds of the whole study.
    pub elapsed_seconds: f64,
}

/// One progress event of the solution-space study.
#[derive(Debug, Clone, Copy)]
pub enum MovableNodeProgress<'a> {
    /// One printed line: a start line, a reference-search line, or an iteration record.
    Line(&'a str),
    /// A completed requirement study with all its searches and validations.
    Study(&'a MovableNodeStudyRun),
}

/// Run the study without progress output. Inputs, outputs, and errors follow
/// [`run_movable_node_study_with_progress`].
pub fn run_movable_node_study(
    options: &MovableNodeStudyOptions,
) -> Result<MovableNodeSolutionSpaceStudy> {
    run_movable_node_study_with_progress(options, &mut |_| Ok(()))
}

/// Compare box, planar-trimming, and corner-removal solution spaces of movable truss nodes.
///
/// Behavior: evaluate the initial truss and send the study line
/// `"Movable-node study {topology}: {n} movable nodes, {d} coordinates each, studies {list},
/// methods box{, planar}{, corner}."` and the line
/// `"Initial truss: displacement {d0} {unit}, mass {m0} {unit}."` (six significant digits). With
/// `reference_searches`, run one genetic-algorithm search per enabled study and send
/// `"Reference search, {kind}: objective {value}, status {status}, {n} model evaluations."`. Then,
/// for each enabled study in the order displacement, mass, displacement and mass: set the limits
/// from the initial responses ([`movable_node_requirement_limits`]), run the box search and the
/// selected component methods from the same random numbers, validate each region, and send the
/// completed study as [`MovableNodeProgress::Study`]. Each search sends its iteration records as
/// lines (see `iteration_log`). An error from `progress` stops the study and is returned.
///
/// Inputs: `options` (see [`MovableNodeStudyOptions`]). Output: the study record.
/// Errors: the input errors of `options.validate()`, of [`movable_node_layout`], and of the
/// catalogue trimming-pass name; the errors of the truss model, the searches, the validation, and
/// the reference searches. An ordinary stop is `Ok` with its termination reason.
///
/// Model and requirements: [`movable_node_mapping`] returns the displacement in the load
/// direction, the mass, and the stress of each bar. A design is good when its responses meet the
/// limits of the study. A rejected geometry has infinite responses, so it is bad; the structural
/// solve decides physical feasibility. The requirement-space rule is the library default
/// `Omega2`: performance decides acceptance, physical feasibility decides usefulness.
///
/// Selected policies, not optimized values: fixed iteration counts in both phases, adaptive growth
/// (library target accepted fraction 0.7), no leanness, trimming in the order "score ascending,
/// then descending", the trimming passes, and for the component methods the padding limits, the
/// advanced shape construction in both phases, and the default region options. The component
/// searches start from the point box of the initial design, or from the box result with
/// `start_components_from_box`.
///
/// Theory: each method starts a new ChaCha8 generator from `seed`, so all methods of one study
/// start from the same random numbers (common random numbers). The validation draws are uniform in
/// the region (a component product one component at a time by rejection sampling), from a
/// generator seeded with the validation seed, so the empirical purity estimates the fraction of the
/// region volume that holds valid designs; its 95 percent Wilson score interval describes the
/// finite-sample uncertainty. A finite sample proves nothing about every design of the region.
/// With fixed iteration counts, a termination reason describes only the last consolidation batch.
pub fn run_movable_node_study_with_progress(
    options: &MovableNodeStudyOptions,
    progress: &mut dyn FnMut(MovableNodeProgress<'_>) -> Result<()>,
) -> Result<MovableNodeSolutionSpaceStudy> {
    options.validate()?;
    let started = Instant::now();
    let study = movable_node_truss_study(options.topology);
    let layout = movable_node_layout(&study)?;
    let passes = match options.trimming_passes {
        Some(passes) => passes,
        None => TrimmingPasses::from_name(study.trimming_passes).ok_or_else(|| {
            DesignOptError::InvalidInput(format!(
                "unknown catalogue trimming passes {:?}",
                study.trimming_passes
            ))
        })?,
    };
    let studies = options.studies_in_run_order();
    let methods = options.component_methods_in_run_order();

    // Step 1: the responses of the initial truss.
    let initial = study.initial_design.view().insert_axis(Axis(0));
    let response =
        evaluate_movable_node_truss(initial, &study.definition, &movable_node_properties(&study))?;
    let performance_names = response.performance_names.clone();
    let initial_performance = response.performance.row(0).to_owned();
    let method_names: Vec<&str> = std::iter::once("box")
        .chain(methods.iter().map(|method| method.name()))
        .collect();
    progress(MovableNodeProgress::Line(&format!(
        "Movable-node study {}: {} movable nodes, {} coordinates each, studies {}, methods {}.",
        options.topology.name(),
        layout.n_components(),
        layout.indices()[0].len(),
        studies
            .iter()
            .map(|kind| kind.name())
            .collect::<Vec<_>>()
            .join(", "),
        method_names.join(", ")
    )))?;
    progress(MovableNodeProgress::Line(&format!(
        "Initial truss: displacement {} {}, mass {} {}.",
        format_general(initial_performance[0], 6),
        study.units.length,
        format_general(initial_performance[1], 6),
        study.units.mass
    )))?;

    // Step 2: the reference searches of the genetic algorithm, one per enabled study.
    let mut references = Vec::new();
    if options.reference_searches {
        for &kind in &studies {
            let reference = reference_search(options, &study, &initial_performance, kind)?;
            progress(MovableNodeProgress::Line(&format!(
                "Reference search, {}: objective {}, status {}, {} model evaluations.",
                kind.name(),
                optional_general(reference.result.objective),
                reference.result.optimization.status.as_str(),
                reference.result.number_of_evaluations
            )))?;
            references.push(reference);
        }
    }

    // Step 3: the studies, each with the box and the component methods.
    let mut runs = Vec::with_capacity(studies.len());
    for &kind in &studies {
        let run = run_study(
            options,
            &study,
            &layout,
            &initial_performance,
            kind,
            passes,
            &methods,
            &mut |line| progress(MovableNodeProgress::Line(line)),
        )?;
        progress(MovableNodeProgress::Study(&run))?;
        runs.push(run);
    }
    Ok(MovableNodeSolutionSpaceStudy {
        study,
        component_layout: layout,
        performance_names,
        initial_performance,
        references,
        studies: runs,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Run one genetic-algorithm reference search of one study.
///
/// The displacement search minimizes the displacement over the displacement design space, the
/// mass search the mass over the mass design space, and the combined search the margin score over
/// the displacement design space, each from the initial truss. Each search starts a new generator
/// from `seed`. The references serve only for comparison; they do not change the limits.
fn reference_search(
    options: &MovableNodeStudyOptions,
    study: &MovableNodeTrussStudy,
    initial_performance: &Array1<f64>,
    kind: MovableNodeStudyKind,
) -> Result<MovableNodeReferenceSearch> {
    let solver = genetic_algorithm(
        options.reference_population_size,
        options.reference_max_iterations,
        options.seed,
    );
    let initial = study.initial_design.view().insert_axis(Axis(0));
    let space = &study.displacement_design_space;
    let result = match kind {
        MovableNodeStudyKind::DisplacementAndMass => {
            let (lower, upper) = movable_node_requirement_limits(initial_performance.view(), kind)?;
            let mut evaluator = study_evaluator(study, &lower, &upper)?;
            optimize_performance_score(
                &mut evaluator,
                initial,
                space.lower().view(),
                space.upper().view(),
                SolverSelection::Native(&solver),
                &PerformanceScoreOptions::default(),
                PerformanceScorers::default(),
            )?
        }
        _ => {
            let (bounds, column) = if kind == MovableNodeStudyKind::Mass {
                (&study.mass_design_space, 1)
            } else {
                (space, 0)
            };
            optimize_quantities_of_interest(
                &mut movable_node_mapping(study),
                initial,
                bounds.lower().view(),
                bounds.upper().view(),
                &mut QuantityMappers {
                    objective: &mut |performance: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| {
                        Ok(performance.column(column).insert_axis(Axis(1)).to_owned())
                    },
                    inequality: None,
                    equality: None,
                    combined: None,
                },
                SolverSelection::Native(&solver),
                &QuantityOptions::default(),
            )?
        }
    };
    Ok(MovableNodeReferenceSearch {
        kind,
        result,
        solver,
    })
}

/// Run the box search and the component methods of one requirement study, and validate each
/// returned region.
///
/// The selected policies of [`run_movable_node_study_with_progress`] are set here. Each search
/// sends its iteration lines to `progress`; an error from `progress` stops the search after that
/// iteration and is returned.
#[allow(
    clippy::too_many_arguments,
    reason = "The study steps stay visible in one function; the inputs are the resolved study parts."
)]
fn run_study(
    options: &MovableNodeStudyOptions,
    study: &MovableNodeTrussStudy,
    layout: &ComponentLayout,
    initial_performance: &Array1<f64>,
    kind: MovableNodeStudyKind,
    passes: TrimmingPasses,
    methods: &[MovableNodeComponentMethod],
    progress: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<MovableNodeStudyRun> {
    // Step 1: the limits of the study.
    let (lower, upper) = movable_node_requirement_limits(initial_performance.view(), kind)?;
    let mut evaluator = study_evaluator(study, &lower, &upper)?;

    // Step 2: the design space, the iteration count, and the growth rate of the study.
    let design_space = if kind == MovableNodeStudyKind::Mass {
        study.mass_design_space.clone()
    } else {
        study.displacement_design_space.clone()
    };
    let iterations = options.maximum_iterations_per_phase.unwrap_or(match kind {
        MovableNodeStudyKind::Displacement => study.displacement_maximum_iterations_per_phase,
        MovableNodeStudyKind::Mass => study.mass_maximum_iterations_per_phase,
        MovableNodeStudyKind::DisplacementAndMass => {
            study.displacement_and_mass_maximum_iterations_per_phase
        }
    });
    let growth_rate = options
        .growth_rate
        .unwrap_or(if kind == MovableNodeStudyKind::Mass {
            study.mass_growth_rate
        } else {
            study.displacement_growth_rate
        });
    let samples = options.number_samples.unwrap_or(study.number_samples);
    let volume = design_space.volume();
    if !(volume.is_finite() && volume > 0.0) {
        return Err(DesignOptError::Numerical(
            "design space volume is outside the positive finite range".into(),
        ));
    }

    // Step 3: the options. Both phases run a fixed number of iterations; adaptive growth uses the
    // library target accepted fraction; leanness is off.
    let box_options = BoxSsoOptions {
        number_samples: samples,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        growth_rate,
        adaptive_growth: true,
        apply_leanness: LeannessPolicy::Never,
        trimming_order: TrimmingOrderMode::ScoreAscendingThenDescending,
        trimming: TrimOptions {
            passes,
            ..Default::default()
        },
        maximum_function_evaluations: options.maximum_function_evaluations,
        retain_history: options.keep_diagnostics,
        ..Default::default()
    };
    // Each node is drawn inside its own candidate region, with padding rows for the shape
    // construction and trimming. The regions use their default options.
    let component_options = ComponentSsoOptions {
        number_samples: samples,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        growth_rate,
        adaptive_growth: true,
        apply_leanness: LeannessPolicy::Never,
        minimum_padding: options.minimum_padding,
        maximum_padding: Some(options.maximum_padding),
        shape_exploration: Some(ComponentShapeType::Advanced),
        shape_consolidation: Some(ComponentShapeType::Advanced),
        trimming: ComponentTrimmingOptions {
            passes,
            order: TrimmingOrderMode::ScoreAscendingThenDescending,
            ..Default::default()
        },
        maximum_function_evaluations: options.maximum_function_evaluations,
        retain_iterations: options.keep_diagnostics,
        ..Default::default()
    };
    let provenance = RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed: options.seed,
    };
    let validation_seed = options.resolved_validation_seed();

    // Step 4: the box, from the point box of the initial design.
    let start_point = DesignBox::new(study.initial_design.clone(), study.initial_design.clone())?;
    let mut searches = Vec::with_capacity(1 + methods.len());
    let started = Instant::now();
    let mut failure = None;
    let mut observe = |record: &BoxIterationRecord| {
        report_iteration(
            "box",
            options.iteration_log,
            &IterationLine::from_box(record),
            progress,
            &mut failure,
        )
    };
    let mut box_result = optimize_box_with(
        &mut evaluator,
        &start_point,
        &design_space,
        &box_options,
        &mut ChaCha8Rng::seed_from_u64(options.seed),
        &mut BoxSsoCallbacks {
            progress: Some(&mut observe),
            ..Default::default()
        },
    )?;
    if let Some(error) = failure {
        return Err(error);
    }
    box_result.random_provenance = Some(provenance.clone());
    // Step 5: the validation of each final region.
    let validation = estimate_solution_space_purity(
        &mut evaluator,
        PurityRegion::Box(&box_result.candidate_box),
        options.validation_samples,
        &mut ChaCha8Rng::seed_from_u64(validation_seed),
    )?;
    let normalized_measure = (box_result.n_iterations > 0 && box_result.final_measure.is_finite())
        .then(|| box_result.final_measure / volume);
    let component_start = if options.start_components_from_box {
        box_result.candidate_box.clone()
    } else {
        start_point
    };
    searches.push(MovableNodeSearch {
        method: MovableNodeSearchMethod::Box,
        result: MovableNodeSearchResult::Box(box_result),
        normalized_measure,
        validation,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    });

    // Step 4 (continued): the component methods, each from the same random numbers.
    for &method in methods {
        let started = Instant::now();
        let region_kind = match method {
            MovableNodeComponentMethod::Planar => ComponentRegionKind::Planar,
            MovableNodeComponentMethod::Corner => ComponentRegionKind::CornerRemoval,
        };
        let initial_regions = initialize_component_regions(
            &component_start,
            &design_space,
            layout,
            &vec![region_kind; layout.n_components()],
            &GeometryWorkPolicy::default(),
        )?;
        let mut failure = None;
        let mut observe = |record: &ComponentIterationRecord| {
            report_iteration(
                "component",
                options.iteration_log,
                &IterationLine::from_component(record),
                progress,
                &mut failure,
            )
        };
        let mut result = optimize_components_with(
            &mut evaluator,
            &initial_regions,
            &design_space,
            layout,
            &component_options,
            &mut ChaCha8Rng::seed_from_u64(options.seed),
            Some(&mut observe),
        )?;
        if let Some(error) = failure {
            return Err(error);
        }
        result.random_provenance = Some(provenance.clone());
        let validation = estimate_solution_space_purity(
            &mut evaluator,
            PurityRegion::Components {
                regions: &result.candidate_regions,
                layout,
            },
            options.validation_samples,
            &mut ChaCha8Rng::seed_from_u64(validation_seed),
        )?;
        let normalized_measure = result
            .final_measure
            .filter(|measure| result.n_iterations > 0 && measure.is_finite())
            .map(|measure| measure / volume);
        searches.push(MovableNodeSearch {
            method: method.search_method(),
            result: MovableNodeSearchResult::Components(result),
            normalized_measure,
            validation,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    Ok(MovableNodeStudyRun {
        kind,
        design_space,
        performance_lower: lower,
        performance_upper: upper,
        maximum_iterations_per_phase: iterations,
        growth_rate,
        searches,
    })
}

/// Return the summary lines of one study: one line per search with its normalized measure (four
/// significant digits, or `unavailable`), its termination reason, and, with validation, the valid
/// draws, the empirical purity, and its 95 percent Wilson interval. A region that could not be
/// sampled prints its validation as unavailable. The lines say "valid", not "good": these models
/// have a physical feasibility requirement, and a valid design is good and physically feasible.
pub fn study_summary_lines(run: &MovableNodeStudyRun) -> Vec<String> {
    run.searches
        .iter()
        .map(|search| {
            let measure = search
                .normalized_measure
                .map_or("unavailable".to_string(), |value| format_general(value, 4));
            let mut line = format!(
                "  {:<6} normalized measure {measure}, status {}",
                search.method.name(),
                search.result.status()
            );
            if let Some(validation) = &search.validation {
                match (validation.empirical_purity, validation.purity_interval) {
                    (Some(purity), Some((lower, upper))) => line.push_str(&format!(
                        ", validation {} of {} draws valid, purity {purity:.4}, 95% interval [{lower:.4}, {upper:.4}]",
                        validation.accepted_count, validation.draw_count
                    )),
                    _ => line.push_str(", validation unavailable (the region could not be sampled)"),
                }
            }
            line.push('.');
            line
        })
        .collect()
}

/// Return the comma-separated summary table of the solution-space study: one row for each method
/// of each study.
///
/// Columns: `study,method,normalized_measure,status,elapsed_seconds,validation_draws,
/// validation_valid,purity,purity_lower,purity_upper`. `validation_draws` is the number of
/// evaluated draws inside the region and `validation_valid` the number of valid ones. An
/// unavailable value is an empty field. Floats use `{:e}`; seconds use three decimals.
pub fn study_summary_table(runs: &[MovableNodeStudyRun]) -> String {
    let mut table = String::from(
        "study,method,normalized_measure,status,elapsed_seconds,validation_draws,validation_valid,purity,purity_lower,purity_upper\n",
    );
    let optional = |value: Option<f64>| value.map_or(String::new(), |value| format!("{value:e}"));
    for run in runs {
        for search in &run.searches {
            let validation = search.validation.as_ref();
            let interval = validation.and_then(|item| item.purity_interval);
            table.push_str(&format!(
                "{},{},{},{},{:.3},{},{},{},{},{}\n",
                run.kind.name(),
                search.method.name(),
                optional(search.normalized_measure),
                search.result.status(),
                search.elapsed_seconds,
                validation.map_or(String::new(), |item| item.draw_count.to_string()),
                validation.map_or(String::new(), |item| item.accepted_count.to_string()),
                optional(validation.and_then(|item| item.empirical_purity)),
                optional(interval.map(|bounds| bounds.0)),
                optional(interval.map(|bounds| bounds.1)),
            ));
        }
    }
    table
}

/// Return the `settings` object of `Results.json` of the optimization lesson, under the DesignOptPy keys.
///
/// Inputs: the lesson options and the rotation choice of the binary (`--no-rotating-views`), because the options
/// record has no such field. Output: an object with six keys: `topology` and `solver` (stable names),
/// `max_iterations` and `max_evaluations` (integers, or the unavailable tag `{"state": "unavailable"}` for the
/// solver default or no budget), `seed` (integer), and `rotating_views` (Boolean). The file holds numbers, text,
/// and Booleans only; the options keep the rest. The function writes no file and cannot fail.
pub fn optimization_results_settings(
    options: &MovableNodeOptimizationOptions,
    rotating_views: bool,
) -> Value {
    json!({
        "topology": options.topology.name(),
        "solver": options.solver.name(),
        "max_iterations": optional_count(options.max_iterations),
        "max_evaluations": optional_count(options.max_evaluations),
        "seed": options.seed,
        "rotating_views": rotating_views,
    })
}

/// Return the `results` object of `Results.json` of the optimization lesson: one object per problem.
///
/// Input: a completed lesson. Output: an object with the DesignOptPy keys `performance_names` (texts),
/// `initial_performance` and `combined_start_design` (floats), and `problems`, one object per
/// [`optimization_summary_table`] row in the order displacement, mass, displacement and mass. A problem object
/// holds the row values under the column names: `problem` (the study kind name), `objective`, `displacement`,
/// `mass` (the model responses of the design), `status`, `success` (Boolean), and `evaluations` (integer), and
/// `design` (floats) in place of the `x` columns.
///
/// Value rules: an unavailable objective (the budget denied the first batch), and a NaN objective, which means
/// the same, is the unavailable tag, as `Summary.csv` writes an empty field; the `+inf` objective and responses of
/// a rejected design keep the nonfinite tag. The file holds numbers, text, and Booleans only; the returned lesson
/// keeps the solver records. The function writes no file and cannot fail.
pub fn optimization_results_record(lesson: &MovableNodeOptimization) -> Value {
    let results = [&lesson.displacement, &lesson.mass, &lesson.combined];
    let problems: Vec<Value> = MovableNodeStudyKind::ALL
        .into_iter()
        .zip(results)
        .zip(lesson.design_performance.rows())
        .map(|((kind, result), response)| {
            json!({
                "problem": kind.name(),
                "objective": optional_number(result.objective.filter(|value| !value.is_nan())),
                "displacement": number(response[0]),
                "mass": number(response[1]),
                "status": result.optimization.status.as_str(),
                "success": result.optimization.success,
                "evaluations": result.number_of_evaluations,
                "design": numbers(result.design.iter().copied()),
            })
        })
        .collect();
    json!({
        "performance_names": lesson.performance_names,
        "initial_performance": numbers(lesson.initial_performance.iter().copied()),
        "combined_start_design": numbers(lesson.combined_start_design.iter().copied()),
        "problems": problems,
    })
}

/// Return the `settings` object of `Results.json` of the solution-space study, with the catalogue values of `study`.
///
/// Inputs: the study options, the catalogue entry of `options.topology` (it resolves the settings that the options
/// leave to the catalogue), the resolved case-figure choice, and the rotation choice of the binary. Output: an
/// object with 18 DesignOptPy keys: `topology`, `studies` and `component_methods` (names in run order),
/// `start_components_from_box`, `number_samples` (the option, else the catalogue value), `trimming_passes` (the
/// option, else the catalogue value, as text), `maximum_function_evaluations` (integer or unavailable),
/// `minimum_padding`, `maximum_padding`, `validation_samples`, `validation_seed` (resolved),
/// `reference_searches`, `reference_population_size` and `reference_max_iterations` (integers, or unavailable for
/// the solver defaults), `random_truss_count` (the option, else the catalogue value), `seed`, `case_figures`, and
/// `rotating_views`. Each study resolves its own iteration count and growth rate, so the study objects of
/// [`study_results_record`] hold them. The Rust-only settings `iteration_log` and `keep_diagnostics` are not
/// written. The file holds numbers, text, and Booleans only. The function writes no file and cannot fail.
pub fn study_results_settings(
    options: &MovableNodeStudyOptions,
    study: &MovableNodeTrussStudy,
    case_figures: bool,
    rotating_views: bool,
) -> Value {
    let studies: Vec<&str> = options
        .studies_in_run_order()
        .into_iter()
        .map(MovableNodeStudyKind::name)
        .collect();
    let component_methods: Vec<&str> = options
        .component_methods_in_run_order()
        .into_iter()
        .map(MovableNodeComponentMethod::name)
        .collect();
    json!({
        "topology": options.topology.name(),
        "studies": studies,
        "component_methods": component_methods,
        "start_components_from_box": options.start_components_from_box,
        "number_samples": options.number_samples.unwrap_or(study.number_samples),
        "trimming_passes": options
            .trimming_passes
            .map_or(study.trimming_passes, TrimmingPasses::as_str),
        "maximum_function_evaluations": optional_count(options.maximum_function_evaluations),
        "minimum_padding": options.minimum_padding,
        "maximum_padding": options.maximum_padding,
        "validation_samples": options.validation_samples,
        "validation_seed": options.resolved_validation_seed(),
        "reference_searches": options.reference_searches,
        "reference_population_size": optional_count(options.reference_population_size),
        "reference_max_iterations": optional_count(options.reference_max_iterations),
        "random_truss_count": options.random_truss_count.unwrap_or(study.random_truss_count),
        "seed": options.seed,
        "case_figures": case_figures,
        "rotating_views": rotating_views,
    })
}

/// Return the `results` object of `Results.json` of the solution-space study: references, studies, and methods.
/// `sampled_methods` holds one entry per study in run order: the method of the drawn trusses, or `None`.
///
/// Inputs: a completed study, and the region method of the trusses that the binary drew for each study
/// ([`draw_study_trusses`]; `None` when it drew none). Output: an object with the DesignOptPy keys
/// `performance_names` (texts), `initial_performance` (floats), `component_indices` (the zero-based design columns
/// of each movable node), `references` (one object per reference search in study order with `kind`, `objective`,
/// `status`, `evaluations`, and `design`; an empty list without reference searches), and `studies`, one object per
/// study in run order with `kind`, `maximum_iterations_per_phase`, `growth_rate`, `sampled_method` (the method
/// name, or unavailable), and `searches` in the order box, planar, corner. A search object holds the values of its
/// [`study_summary_table`] row under the column names, without `study`: `method`, `normalized_measure`, `status`,
/// `elapsed_seconds` (full precision), `validation_draws` and `validation_valid` (integers), `purity`,
/// `purity_lower`, and `purity_upper`; it adds `iterations` (completed iterations) and, for the method `box`,
/// `box` (the bounds of the returned box).
///
/// Value rules: a value that `Summary.csv` writes as an empty field is the unavailable tag, for example every
/// validation value without validation draws, and the purity values of a region that could not be sampled. A NaN
/// reference objective means "unavailable" and is the unavailable tag; a `+inf` objective of a rejected design
/// keeps the nonfinite tag. The file holds numbers, text, and Booleans only; the returned study keeps the regions,
/// the search results, and the validation designs. The function writes no file.
///
/// Errors: `InvalidInput` when `sampled_methods` does not hold one entry per study.
pub fn study_results_record(
    study: &MovableNodeSolutionSpaceStudy,
    sampled_methods: &[Option<MovableNodeSearchMethod>],
) -> Result<Value> {
    if sampled_methods.len() != study.studies.len() {
        return Err(DesignOptError::InvalidInput(format!(
            "sampled_methods must hold one entry per study: {} studies, {} entries",
            study.studies.len(),
            sampled_methods.len()
        )));
    }
    let references: Vec<Value> = study
        .references
        .iter()
        .map(|reference| {
            json!({
                "kind": reference.kind.name(),
                "objective": optional_number(
                    reference.result.objective.filter(|value| !value.is_nan())
                ),
                "status": reference.result.optimization.status.as_str(),
                "evaluations": reference.result.number_of_evaluations,
                "design": numbers(reference.result.design.iter().copied()),
            })
        })
        .collect();
    let studies: Vec<Value> = study
        .studies
        .iter()
        .zip(sampled_methods)
        .map(|(run, sampled_method)| {
            let searches: Vec<Value> = run
                .searches
                .iter()
                .map(|search| {
                    let validation = search.validation.as_ref();
                    let interval = validation.and_then(|item| item.purity_interval);
                    let mut method = json!({
                        "method": search.method.name(),
                        "normalized_measure": optional_number(search.normalized_measure),
                        "status": search.result.status(),
                        "elapsed_seconds": number(search.elapsed_seconds),
                        "validation_draws": optional_count(validation.map(|item| item.draw_count)),
                        "validation_valid": optional_count(
                            validation.map(|item| item.accepted_count)
                        ),
                        "purity": optional_number(validation.and_then(|item| item.empirical_purity)),
                        "purity_lower": optional_number(interval.map(|bounds| bounds.0)),
                        "purity_upper": optional_number(interval.map(|bounds| bounds.1)),
                        "iterations": search.result.n_iterations(),
                    });
                    if let MovableNodeSearchResult::Box(result) = &search.result {
                        method["box"] = bounds_record(&result.candidate_box);
                    }
                    method
                })
                .collect();
            json!({
                "kind": run.kind.name(),
                "maximum_iterations_per_phase": run.maximum_iterations_per_phase,
                "growth_rate": number(run.growth_rate),
                "sampled_method": sampled_method
                    .map_or_else(unavailable, |method| Value::from(method.name())),
                "searches": searches,
            })
        })
        .collect();
    Ok(json!({
        "performance_names": study.performance_names,
        "initial_performance": numbers(study.initial_performance.iter().copied()),
        "component_indices": study.component_layout.indices(),
        "references": references,
        "studies": studies,
    }))
}

/// Return the metric and comparison views of one study, named relative to the run folder.
///
/// Behavior: with `case_figures`, the metric views of each method first, in search order:
/// `sso_metric_views` of the retained run history, named `PerformanceBox<Label>/<view>`,
/// `PerformancePlanarTrimming<Label>/<view>`, or `PerformanceCornerRemoval<Label>/<view>`; then
/// always the comparison views of the methods, `PerformanceComparison<Label>/<view>`, where
/// `<Label>` is the study label. Each comparison run carries its method label ("Box", "Planar
/// trimming", "Corner removal"), color (box neutral grey, planar purple, corner cyan), and marker
/// (cross, circle, thin diamond: the DesignOptPy markers `x`, `o`, `d`).
///
/// Input: a study of [`run_movable_node_study`] and the case-figure choice. Output: the named
/// views; a name holds `/` for a subfolder. The views need retained iterations
/// (`keep_diagnostics`, default true); when a method has no retained iteration, the study gives no
/// view, as DesignOptPy skips them when a method ran no iteration. Errors: the errors of the
/// history adapters and of the two view functions.
///
/// Host difference: the metric views keep their view colors, because the Rust views take no line
/// color (DesignOptPy passes `line_options` with the method color).
pub fn movable_node_study_figures(
    run: &MovableNodeStudyRun,
    case_figures: bool,
) -> Result<Vec<NamedPlot>> {
    let retained = |search: &MovableNodeSearch| match &search.result {
        MovableNodeSearchResult::Box(result) => !result.iterations.is_empty(),
        MovableNodeSearchResult::Components(result) => !result.iterations.is_empty(),
    };
    if !run.searches.iter().all(retained) {
        return Ok(Vec::new());
    }
    let label = run.kind.label();
    let mut figures = Vec::new();
    let mut box_runs = Vec::new();
    let mut component_runs = Vec::new();
    for search in &run.searches {
        let history = match &search.result {
            MovableNodeSearchResult::Box(result) => box_run_history(result)?,
            MovableNodeSearchResult::Components(result) => component_run_history(result)?,
        };
        if case_figures {
            let folder = search.method.folder();
            for view in sso_metric_views(&history, &SsoMetricOptions::default())? {
                figures.push(NamedPlot {
                    name: format!("{folder}{label}/{}", view.name),
                    plot: view.plot,
                });
            }
        }
        let comparison = SsoComparisonRun {
            history,
            label: Some(search.method.label().into()),
            color: Some(search.method.color()),
            marker: Some(search.method.marker()),
            line_dash: None,
        };
        match search.result {
            MovableNodeSearchResult::Box(_) => box_runs.push(comparison),
            MovableNodeSearchResult::Components(_) => component_runs.push(comparison),
        }
    }
    for view in sso_comparison_views(&box_runs, &component_runs, &SsoComparisonOptions::default())?
    {
        figures.push(NamedPlot {
            name: format!("PerformanceComparison{label}/{}", view.name),
            plot: view.plot,
        });
    }
    Ok(figures)
}

/// Draw designs inside a region of one study for its truss figures.
///
/// Inputs: a study, its component layout, the number of designs, and the seed of a new
/// `ChaCha8Rng`. Output: `Ok(None)` for `count == 0` or when a component region cannot be filled
/// (the caller prints `"No sampled truss for the {kind} study: the region could not be
/// sampled."`); otherwise the designs and their region: the planar regions, else the corner
/// regions, else the box. A box is sampled uniformly. A component region is sampled one node at a
/// time inside its sampling box, keeping the draws inside the region (rejection sampling with
/// `RegionSamplingOptions::default()`, which adds no padding rows); this is uniform in the product
/// region. Errors: a study without a box search, and region sampling errors other than the sampling
/// limit (`Evaluation`).
pub fn draw_study_trusses(
    run: &MovableNodeStudyRun,
    layout: &ComponentLayout,
    count: usize,
    seed: u64,
) -> Result<Option<StudyTrusses>> {
    if count == 0 {
        return Ok(None);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for method in [
        MovableNodeSearchMethod::Planar,
        MovableNodeSearchMethod::Corner,
    ] {
        let Some(search) = run.searches.iter().find(|search| search.method == method) else {
            continue;
        };
        let MovableNodeSearchResult::Components(result) = &search.result else {
            continue;
        };
        let mut designs = Array2::zeros((count, layout.dimension()));
        for (region, indices) in result.candidate_regions.iter().zip(layout.indices()) {
            match sample_region(region, count, &mut rng, &RegionSamplingOptions::default()) {
                Ok(draws) => {
                    for (local, &global) in indices.iter().enumerate() {
                        designs
                            .column_mut(global)
                            .assign(&draws.samples.column(local));
                    }
                }
                Err(RegionError::SamplingLimit { .. }) => return Ok(None),
                Err(error) => {
                    return Err(DesignOptError::Evaluation(format!(
                        "region sampling failed: {error}"
                    )));
                }
            }
        }
        return Ok(Some(StudyTrusses { method, designs }));
    }
    let box_result = run
        .searches
        .iter()
        .find_map(|search| match &search.result {
            MovableNodeSearchResult::Box(result) => Some(result),
            MovableNodeSearchResult::Components(_) => None,
        })
        .ok_or_else(|| DesignOptError::InvalidInput("a study must hold a box search".into()))?;
    Ok(Some(StudyTrusses {
        method: MovableNodeSearchMethod::Box,
        designs: sample_box(&box_result.candidate_box, count, &mut rng)?,
    }))
}

/// Optional layers of one movable-node truss figure. `Default` draws nothing; set at least one
/// truss.
#[derive(Debug, Clone, Copy, Default)]
pub struct MovableNodeFigureLayers<'a> {
    /// Design of the initial truss: one finite value per movable coordinate, node-major.
    pub initial_design: Option<&'a [f64]>,
    /// Finite `(n_nodes, n_dimensions)` displacements of the initial truss.
    pub initial_displacements: Option<ArrayView2<'a, f64>>,
    /// Design of the optimized truss, as `initial_design`.
    pub optimized_design: Option<&'a [f64]>,
    /// Finite displacements of the optimized truss, as `initial_displacements`.
    pub optimized_displacements: Option<ArrayView2<'a, f64>>,
    /// Designs of sampled trusses, one per row. A matrix without rows draws none.
    pub sample_designs: Option<ArrayView2<'a, f64>>,
    /// Finite `(n_samples, n_nodes, n_dimensions)` displacements of the sampled trusses.
    pub sample_displacements: Option<ArrayView3<'a, f64>>,
    /// Box solution space of the study, with one dimension per movable coordinate.
    pub box_solution_space: Option<&'a DesignBox>,
    /// One planar-trimming region per movable node, in node order, each with the node dimension.
    pub planar_regions: Option<&'a [Region]>,
    /// One corner-removal region per movable node, in node order, each with the node dimension.
    pub corner_regions: Option<&'a [Region]>,
}

/// One drawn movable-node truss figure.
#[derive(Debug, Clone)]
pub struct MovableNodeTrussFigure {
    /// The static figure: 2D axes for a planar study, the 3D view for a spatial study.
    pub plot: SvgPlot,
    /// The 3D scene of a spatial study, for the rotation frames; `None` for a planar study.
    pub scene: Option<Scene3d>,
    /// The static camera of a spatial study; `None` for a planar study.
    pub camera: Option<Camera3d>,
    /// The figure options of the static figure (size and primitive limit), which the rotation
    /// frames reuse, so every frame has the size of the static view.
    pub options: PlotOptions,
    /// True when the figure draws at least one region layer (the box, planar, or corner layer of
    /// a study). [`write_movable_node_figure`] then writes the rotation as one GIF file only, without
    /// SVG frames.
    pub has_region_layers: bool,
}

/// Draw a movable-node truss with its deformations and the regions of a study.
///
/// Layers, in drawing order (2D; a 3D scene depth-sorts them): the support wall at x = 0; the
/// box solution space (one neutral grey box outline per movable node, 2.8 pixels); the
/// planar-trimming (purple) and corner-removal (cyan) component regions, one per movable node in
/// that node's coordinates, filled with opacity 0.25 in 2D and drawn as surfaces with opacity 0.2
/// and no edge lines in 3D; then the trusses and the loads of `truss_structure_svg`: the sampled
/// trusses in yellow, the initial truss light grey, and the optimized truss blue, each with its
/// deformed copy when its displacements are given (displacement scale 25, line width at most 4.2
/// pixels). The legend names every drawn group; a region layer gets an entry only when its slices
/// hold geometry, the box whenever it is given. The axes stay hidden.
///
/// Inputs: a catalogue entry and the layers. Output: the figure. The size is
/// [`crate::PANEL_SIZE`] (640 x 480 pixels; a truss drawing keeps its size) times
/// `study.figure_size_multiplier`, and the
/// primitive limit is at least the primitive count of the figure (members of every drawn layer,
/// node markers, slice triangles, box edges, wall, and arrows), so a large figure draws completely
/// and is never subsampled. A spatial study views the scene from [`movable_node_view_angles`], else
/// from the default camera, with the axis labels `"x (mm)"`, `"y (mm)"`, `"z (mm)"` of
/// `study.units.length`, and also returns the scene and the camera for the rotation. The figure
/// records whether it draws a region layer (`has_region_layers`: a box, planar, or corner layer
/// is given), which sets the format of the written rotation.
///
/// Region slices: `sso_figures::region_slice` classifies each whole region on a grid over its plot
/// envelope, with the step 0.01 (2D) or 0.05 (3D) of each envelope width. The 3D surfaces have no
/// edge lines: an edge on every small marching-tetrahedra triangle would make the surface look
/// opaque and hide the truss and the box behind it.
///
/// Errors: `InvalidInput` for incomplete movable coordinate rows ("the movable-node figures need
/// complete movable coordinate rows"), a region sequence without one region of the node dimension
/// per movable node, or a box without one dimension per movable coordinate, all before drawing;
/// the errors of `region_slice` and of the structure figure (for example a design of the wrong
/// length, or no truss to draw).
///
/// Theory: a component solution space is a Cartesian product of one region per movable node, so
/// each region lies in the coordinates of the node that it moves and is drawn at that node. The
/// deformation is magnified 25 times and comes from a linear solve, so a large drawn deformation
/// does not mean a large physical one. The support wall is an illustration. The region drawings
/// classify a grid, so they are sampled displays and certify nothing.
///
/// Host differences to DesignOptPy: the legend sits above the data area (the rule of the Rust
/// figures, so it never covers the data), not beside the axes, so the figure is not widened by a
/// legend factor; the 3D view is orthographic from a fixed camera instead of a Matplotlib 3D axes
/// with mouse rotation.
pub fn movable_node_truss_figure(
    study: &MovableNodeTrussStudy,
    layers: &MovableNodeFigureLayers<'_>,
) -> Result<MovableNodeTrussFigure> {
    // Step 1: check every layer before anything is drawn.
    let positions = study.definition.node_positions();
    let dimension = positions.ncols();
    let layout = movable_node_layout(study).map_err(|_| {
        DesignOptError::InvalidInput(
            "the movable-node figures need complete movable coordinate rows".into(),
        )
    })?;
    let nodes = layout.n_components();
    for (name, regions) in [
        ("planar_regions", layers.planar_regions),
        ("corner_regions", layers.corner_regions),
    ] {
        if let Some(regions) = regions
            && (regions.len() != nodes
                || regions
                    .iter()
                    .any(|region| region.bounds().dimension() != dimension))
        {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must hold one region of {dimension} coordinates per movable node ({nodes})"
            )));
        }
    }
    if let Some(space) = layers.box_solution_space
        && space.dimension() != layout.dimension()
    {
        return Err(DesignOptError::InvalidInput(format!(
            "box must have one dimension per movable coordinate ({})",
            layout.dimension()
        )));
    }
    let three_d = dimension == 3;
    // An array without rows draws no sampled truss.
    let samples = layers.sample_designs.filter(|designs| designs.nrows() > 0);
    let sample_count = samples.map_or(0, |designs| designs.nrows());

    // Step 2: the region layers, one box or slice per movable node in that node's coordinates.
    let (step_size, opacity) = if three_d { (0.05, 0.2) } else { (0.01, 0.25) };
    let mut regions = Vec::new();
    if let Some(space) = layers.box_solution_space {
        regions.push(TrussRegionLayer {
            label: BOX_LABEL.into(),
            color: NEUTRAL_COLOR,
            opacity,
            boxes: layout
                .indices()
                .iter()
                .map(|indices| {
                    [
                        indices.iter().map(|&i| space.lower()[i]).collect(),
                        indices.iter().map(|&i| space.upper()[i]).collect(),
                    ]
                })
                .collect(),
            slices: Vec::new(),
        });
    }
    for (region_set, color, label) in [
        (layers.planar_regions, PURPLE, PLANAR_LABEL),
        (layers.corner_regions, CYAN, CORNER_LABEL),
    ] {
        let Some(region_set) = region_set else {
            continue;
        };
        let slices: Vec<CandidateSliceData> = region_set
            .iter()
            .map(|region| region_slice(region, None, step_size))
            .collect::<Result<_>>()?;
        // A layer without drawn geometry names nothing, so it adds no legend entry.
        let drawn = slices.iter().any(|slice| {
            if three_d {
                !slice.faces.is_empty()
            } else {
                !slice.filled_triangles.is_empty()
            }
        });
        regions.push(TrussRegionLayer {
            label: if drawn { label.into() } else { String::new() },
            color,
            opacity,
            boxes: Vec::new(),
            slices,
        });
    }

    // Step 3: the trusses, the wall, and the loads.
    let connectivity: Vec<[usize; 2]> = study
        .definition
        .connectivity()
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1]])
        .collect();
    let areas = vec![study.cross_section_area; connectivity.len()];
    let data = TrussStructureData {
        node_forces: Some(study.definition.node_forces().view()),
        prescribed_displacements: Some(study.definition.prescribed_displacements().view()),
        cross_section_areas: Some(&areas),
        initial_design: layers.initial_design,
        initial_displacements: layers.initial_displacements,
        optimized_design: layers.optimized_design,
        optimized_displacements: layers.optimized_displacements,
        sample_designs: samples,
        sample_displacements: samples.and(layers.sample_displacements),
        ..TrussStructureData::new(positions.view(), &connectivity)
    };
    let length = study.units.length;
    let camera = three_d.then(|| {
        let mut camera = Camera3d {
            axis_labels: [
                format!("x ({length})"),
                format!("y ({length})"),
                format!("z ({length})"),
            ],
            ..Camera3d::default()
        };
        if let Some((azimuth, elevation)) = movable_node_view_angles(study) {
            camera.azimuth = azimuth;
            camera.elevation = elevation;
        }
        camera
    });
    let style = TrussStructureOptions {
        sample_colors: vec![YELLOW; sample_count],
        show_wall: true,
        show_loads: true,
        show_legend: true,
        camera: camera.clone(),
        ..TrussStructureOptions::default()
    };
    let defaults = PlotOptions {
        width: crate::PANEL_SIZE[0],
        height: crate::PANEL_SIZE[1],
        ..PlotOptions::default()
    };
    let multiplier = study.figure_size_multiplier;
    let trusses = sample_count
        + usize::from(layers.initial_design.is_some())
        + usize::from(layers.optimized_design.is_some());
    // Two layers (reference and deformed) of members and node markers per truss, the slice
    // triangles, twelve edges per box, the wall, and three segments per load arrow.
    let members_and_markers = 2 * (connectivity.len() + positions.nrows()) * trusses;
    let region_primitives: usize = regions
        .iter()
        .map(|layer| {
            12 * layer.boxes.len()
                + layer
                    .slices
                    .iter()
                    .map(|slice| slice.faces.len() + slice.filled_triangles.len())
                    .sum::<usize>()
        })
        .sum();
    let primitives = members_and_markers + region_primitives + 6 + 3 * positions.nrows();
    let options = PlotOptions {
        width: (f64::from(defaults.width) * multiplier).round() as u32,
        height: (f64::from(defaults.height) * multiplier).round() as u32,
        max_points: defaults.max_points.max(primitives),
        ..defaults
    };
    let plot = truss_structure_with_regions_svg(&data, &style, &regions, &options)?;
    let scene = if three_d {
        Some(truss_structure_scene(&data, &style, &regions)?)
    } else {
        None
    };
    Ok(MovableNodeTrussFigure {
        plot,
        scene,
        camera,
        options,
        has_region_layers: !regions.is_empty(),
    })
}

/// Save a movable-node truss figure and, for a spatial study, one camera turn.
///
/// Inputs: the run output, the figure stem relative to the run folder (a `/` starts a subfolder,
/// such as `TrussResultDisplacement/InitialTrussBoxComponent`), the figure, and whether a spatial
/// figure also saves its rotating view. Output: `Ok(())`. Without a run folder (`--no-save`), the
/// function writes nothing.
///
/// Files: `<stem>.svg` through `RunOutput::write_svg`, which prints its `SVG:` line. For a spatial
/// figure with `rotating_views`, one camera turn of 150 frames:
///
/// - a figure without region layers writes the frame sequence `<stem>-rotation/` (`frame_0000.svg`
///   to `frame_0149.svg` and `frames.json`), which the run-folder `index.html` plays with a slider
///   at 30 frames per second from frame 0, and prints `Frames: <folder> (150 frames)`;
/// - every spatial figure, with or without region layers, writes one looping GIF file `<stem>.gif`
///   with all 150 frames at half the figure size ([`ROTATION_GIF_SCALE`]; 1280 by 960 pixels for a
///   2560 by 1920 figure), with the delay `round(1000 / 30)` milliseconds (stored as 3 hundredths
///   of a second). It prints `Rotation: rendering the 150 GIF frames of <stem>` before the first
///   frame and `GIF: <path> (150 frames, <width>x<height> pixels)` after the file is published. The
///   run-folder `index.html` shows the GIF, which plays by itself. For a figure with region layers
///   (`has_region_layers`) the GIF is the only turn.
///
/// The GIF needs the Cargo feature `gif-export`, a default feature of this crate. A build without
/// it (`--no-default-features`) writes no GIF, so a figure with region layers gets no turn and a
/// figure without them gets the SVG frames only. The function prints nothing about this; the
/// binaries print one note per run that names the feature.
/// The paths keep the separator of the platform: each part of the stem is joined on its own.
///
/// Rotation: the camera turns, not the structure. Frame `k` (zero-based, `k < 150`) views the scene
/// from the azimuth `10 + 360 k / 150` degrees (wrapped into `[0, 360)`) at the static elevation,
/// with one fixed scale for all frames (`azimuth_rotation_frame`), 5 seconds at 30 frames per
/// second without a repeated end frame. The catalogue camera position is never passed to the
/// rotation: it would replace the start azimuth, and an orthographic view has no camera distance.
///
/// Errors: the input and I/O errors of `write_svg`, of the frame writer, and of the GIF writer;
/// an invalid stem (empty, or a part that is empty, `.`, or `..`).
///
/// Limits: the frames come from the public scene renderer, which draws the bounding-box tick axes
/// and draws no support triangles; the static 3D view hides the axes. So the static view and the
/// frames differ in these respects. Every frame holds every region surface, so SVG frames of a
/// figure with large region surfaces take several megabytes each, and 150 of them can take
/// gigabytes. A GIF stores pixels instead, so its size does not grow with the triangle count.
/// Tradeoff: a GIF frame holds at most 256 colors (NeuQuant quantization, see
/// `designopt_plotting::animation`), its raster has half the resolution of the figure, and it
/// cannot be stepped with a slider. In measured frames of a movable-node study figure, 0.15 % to
/// 0.19 % of the pixels of the half-size raster changed by more than 8 of 255 levels against the
/// lossless raster of the same size (0.06 % at the full size). The GIF writer builds, rasterizes,
/// and quantizes the frames on every available thread (`GifOptions::workers` of
/// `designopt_plotting::animation`) and writes them in frame order, so the file does not depend on
/// the thread count. A turn of a figure with large region surfaces took 34 s to 45 s per figure in
/// a measured release run on a computer with 12 hardware threads shared with other work (128 s to
/// 212 s when the frames were built one after the other). The GIF of a figure without region
/// layers, whose frames hold only the truss, took 5 s to 9 s in a measured release run of the
/// optimization lesson on `36-coordinate-spatial`; it comes in addition to the SVG frames. Pass
/// `rotating_views: false` (`--no-rotating-views`) to skip the turns.
pub fn write_movable_node_figure(
    out: &RunOutput,
    stem: &str,
    figure: &MovableNodeTrussFigure,
    rotating_views: bool,
) -> Result<()> {
    let mut parts: Vec<&str> = stem.split('/').collect();
    let name = parts.pop().unwrap_or_default();
    if name.is_empty()
        || parts
            .iter()
            .chain([&name])
            .any(|part| matches!(*part, "" | "." | ".."))
    {
        return Err(DesignOptError::InvalidInput(format!(
            "figure stem {stem:?} needs nonempty folder and file parts"
        )));
    }
    let folders: PathBuf = parts.iter().collect();
    out.write_svg(
        &folders.join(format!("{name}.svg")).to_string_lossy(),
        &figure.plot,
    )?;
    let (Some(scene), Some(camera), true, Some(run_folder)) =
        (&figure.scene, &figure.camera, rotating_views, out.folder())
    else {
        return Ok(());
    };
    let rotation = AzimuthRotationOptions {
        initial_azimuth: Some(ROTATION_INITIAL_AZIMUTH),
        elevation: None,
        camera_position: None,
        duration: ROTATION_DURATION,
        frames_per_second: ROTATION_FRAMES_PER_SECOND,
    };
    let frame_count = rotation.frame_count()?;
    let parent = run_folder.join(&folders);
    std::fs::create_dir_all(&parent)
        .map_err(|error| DesignOptError::Io(format!("create {}: {error}", parent.display())))?;
    if !figure.has_region_layers {
        // Without region surfaces, a frame is small as SVG: all frames, played by the slider of
        // the figure index at the rate of the turn.
        let sequence = format!("{name}-rotation");
        let written = write_frame_sequence(
            &parent,
            &sequence,
            frame_count,
            &AnimationOptions {
                frames_per_second: ROTATION_FRAMES_PER_SECOND,
                initial_frame: Some(0),
                selected_frames: None,
                slider_label: "frame".into(),
                title: format!("{stem}: one camera turn"),
            },
            |frame| {
                Ok(azimuth_rotation_frame(scene, camera, &rotation, &figure.options, frame)?.plot)
            },
        )?;
        out.say(format_args!(
            "Frames: {} ({} frames)",
            parent.join(&sequence).display(),
            written.frames.len()
        ));
    }
    // Every turn is also one GIF at half the figure size. A frame with region layers holds every
    // region surface triangle, so for such a figure the GIF is the only turn: a raster frame does
    // not grow with the triangle count.
    #[cfg(feature = "gif-export")]
    {
        let path = parent.join(format!("{name}.gif"));
        out.say(format_args!(
            "Rotation: rendering the {frame_count} GIF frames of {stem}"
        ));
        let summary = designopt_plotting::azimuth_rotation_gif(
            scene,
            camera,
            &rotation,
            &figure.options,
            Some(&designopt_plotting::animation::GifOptions {
                scale: ROTATION_GIF_SCALE,
                ..Default::default()
            }),
            &path,
        )?;
        out.say(format_args!(
            "GIF: {} ({} frames, {}x{} pixels)",
            summary.path.display(),
            summary.frame_count,
            summary.width,
            summary.height
        ));
    }
    Ok(())
}
