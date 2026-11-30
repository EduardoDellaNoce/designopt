//! Bead-slide study: the numerical minimum-time curve, the cycloid reference, and box, planar-trimming,
//! and corner-removal solution spaces of the curve heights. The port of the DesignOptPy study
//! `bead_slide_solution_spaces`.
//!
//! Behavior: a bead slides without friction along a curve from the start point `(0, V)` to the end
//! point `(H, 0)`. It starts at rest, and gravity alone accelerates it. The design variables are the
//! heights of the curve at `N` equally spaced interior positions `x_i = i*H/(N + 1)`. Piecewise cubic
//! Hermite interpolation (PCHIP) joins the two fixed end points and the free heights into one curve
//! ([`crate::bead::bead_slide_mapping`]). A design is good when its travel time is at most the
//! travel-time limit. The model has no physical feasibility requirement, so every good design is also
//! a valid design. [`run_bead_slide_study_with_progress`] runs the study in seven steps and reports one
//! line for each result, in the order of the DesignOptPy study:
//!
//! 1. It builds the mapping and evaluates the straight line from the start to the end point.
//! 2. A gradient-based solver minimizes the travel time over the heights, from the straight line. The
//!    result is the numerical minimum-time curve.
//! 3. It solves the analytical reference, the cycloid, with its solve evidence.
//! 4. It sets the travel-time limit, by default the straight-line time.
//! 5. It searches a box solution space of the heights, from the numerical minimum-time curve.
//! 6. It groups neighboring heights into components and searches component solution spaces with planar
//!    trimming and with corner removal, from the same curve and the same random state.
//! 7. It reports the measure of each component region, the products, and their ratios to the box.
//!
//! The library function draws no figure and writes no file; the binary
//! `application_bead_slide_solution_spaces` draws and saves the figures.
//!
//! Theory:
//!
//! 1. Curve as design variables. The heights at the interior nodes, with the fixed start and end
//!    heights, define one PCHIP curve. PCHIP adds no extremum between two nodes, so a curve whose
//!    heights stay at most `V` never rises above its start. Each height lies in `[-V, V]`; the bounds
//!    apply to the nodes, not to the interpolant.
//! 2. Numerical minimum-time curve. Its heights are the start design of every solution space. With the
//!    default limit it is a good design, because it is at least as fast as the straight line, where
//!    the solver starts.
//! 3. Analytical reference. The cycloid is the brachistochrone: no curve is faster. So the numerical
//!    minimum time is at least the cycloid time and at most the straight-line time.
//! 4. Requirement. A design is good when its travel time is at most `travel_time_limit`. The default
//!    limit, the straight-line time, makes a good design at least as fast as the straight line.
//! 5. Box solution space. Solution space optimization (SSO) samples designs in a candidate box, grows
//!    and trims it in the exploration phase, and only trims it in the consolidation phase. Each height
//!    then has an interval, and every combination of values is expected to be good.
//! 6. Component solution spaces. Neighboring heights form groups of at most `component_group_size`
//!    heights (the last group can hold fewer). Each group, a component, gets its own candidate region.
//!    Planar trimming cuts with planes; corner removal removes boxes at the corners. A component region
//!    can follow the shape of the good designs, so it can have a larger measure than the box of the
//!    same heights.
//! 7. Comparison. The measure of a component region is its length, area, or volume. The product over
//!    the components is the measure of the whole solution space. Its ratio to the box measure shows the
//!    gain. Each method starts a new generator from the same seed. This pairing is called common random
//!    numbers: the result of one method does not depend on the random numbers that earlier methods
//!    drew, and the comparison of planar trimming and corner removal, which use the same sampler, has
//!    less random noise.
//!
//! Limits. The regions come from finite samples and certify nothing. The iteration counts are fixed,
//! so each run does all consolidation iterations. The termination reason describes only the last
//! batch: `consolidation-complete` when every design of the last batch was good, `iteration-limit`
//! otherwise. A region of purity `p` gives an all-good batch of 100 independent designs with
//! probability `p^100`, so the termination reason of one run depends on the seed. A short run can give
//! a corner-removal product below the box product; the theory states that a component region *can* be
//! larger, not that it is. A given `travel_time_limit` below the numerical minimum time makes the start
//! design bad; the searches then run as the library defines. The polyline time model approximates
//! each smooth curve; its error falls as `interpolation_points` grows. Native seeds do not reproduce
//! the NumPy random numbers of DesignOptPy, so the regions and the printed measures differ between the
//! languages; the minimum-time solver (SQP here, SLSQP in DesignOptPy) also stops at slightly
//! different heights.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    BottomUpMapping, DeficitConversionPolicy, DesignBox, DesignOptError, MappedDesignEvaluator,
    Result, format_general,
};
use designopt_point::EvaluationBudget;
use designopt_point::workflow::{
    MappedOptimizationResult, MappedOptions, PointSolver, QuantityMappers, QuantityOptions,
    SolverSelection, optimize_quantities_of_interest,
};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentIterationRecord, ComponentLayout, ComponentOptimizationResult, ComponentRegionKind,
    ComponentShapeType, ComponentSsoOptions, ComponentTrimmingOptions,
    initialize_component_regions, optimize_components_with,
};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, RandomProvenance,
    TrimOptions, TrimmingOrderMode, TrimmingPasses, optimize_box_with,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::bead::{
    BEAD_GRAVITY, CycloidReference, CycloidSolveEvidence, CycloidSolveOptions, bead_slide_mapping,
    solve_cycloid_with, unqualified_cycloid_error,
};

/// The method labels of every printed line and figure: box, planar trimming, corner removal.
pub const METHOD_LABELS: [&str; 3] = ["Box", "Planar trimming", "Corner removal"];

/// Settings of the bead study. The field names equal the keywords of the DesignOptPy study `run`.
///
/// `Default::default()` is the full study: 200 iterations in each phase and 100 samples per
/// iteration, a long run. [`BeadSlideStudyOptions::fast_first_run`] gives the small budgets of a first
/// look. Tests pass their own small budgets.
#[derive(Debug, Clone)]
pub struct BeadSlideStudyOptions {
    /// Seed of the generator of every search. Each search starts `ChaCha8Rng::seed_from_u64(seed)`.
    /// Default 4, the seed of DesignOptPy `rng=4`; the two generators give different numbers.
    pub seed: u64,
    /// Horizontal distance `H` from the start to the end point, in metres. Positive and finite. Default 4.
    pub horizontal_distance: f64,
    /// Drop `V` from the start to the end point, in metres. Positive and finite. Default 2.
    pub vertical_distance: f64,
    /// Number `N` of free heights, at least one. Default 15.
    pub number_heights: usize,
    /// Points of the quadratic time grid, at least two. Default 5000.
    pub interpolation_points: usize,
    /// Travel-time limit of a good design, in seconds. Positive and finite. `None` (default) uses the
    /// straight-line time. A limit below the numerical minimum time makes the start design bad.
    pub travel_time_limit: Option<f64>,
    /// Fixed iterations of each phase, exploration and consolidation, of each search. Default 200.
    pub iterations_per_phase: usize,
    /// Samples per iteration in both phases, at least one. Default 100.
    pub number_samples: usize,
    /// Initial growth rate of the candidate regions; adaptive growth then adapts it in `[0, 0.2]`.
    /// Finite and nonnegative; positive when `iterations_per_phase` is positive, because the searches
    /// start from a point and a zero rate keeps it flat. Default 0.005.
    pub growth_rate: f64,
    /// Largest number of neighboring heights in one component: 1, 2, or 3 (the figures show at most
    /// three variables). Default 3.
    pub component_group_size: usize,
    /// Fewest padding rows of each component iteration. Default 1000.
    pub minimum_padding: usize,
    /// Most padding rows of each component iteration, at least `minimum_padding`. Default 10000.
    pub maximum_padding: usize,
    /// Cap on the model rows of the minimum-time solve, at least one, or `None` (default) for no cap.
    /// A denied batch gives the status `max_evaluations` and the last iterate.
    pub minimum_time_evaluation_budget: Option<usize>,
    /// Relative endpoint tolerance of the cycloid reference
    /// ([`CycloidSolveOptions::endpoint_tolerance`]). Positive and finite. Default `1e-8`.
    pub reference_endpoint_tolerance: f64,
}

impl Default for BeadSlideStudyOptions {
    /// Return the full study of DesignOptPy: `H = 4`, `V = 2`, 15 heights, 5000 grid points, the
    /// straight-line limit, 200 iterations per phase, 100 samples, growth rate 0.005, groups of three,
    /// 1000 to 10000 padding rows, no minimum-time budget, endpoint tolerance `1e-8`, and seed 4.
    fn default() -> Self {
        Self {
            seed: 4,
            horizontal_distance: 4.0,
            vertical_distance: 2.0,
            number_heights: 15,
            interpolation_points: 5000,
            travel_time_limit: None,
            iterations_per_phase: 200,
            number_samples: 100,
            growth_rate: 0.005,
            component_group_size: 3,
            minimum_padding: 1000,
            maximum_padding: 10_000,
            minimum_time_evaluation_budget: None,
            reference_endpoint_tolerance: 1e-8,
        }
    }
}

impl BeadSlideStudyOptions {
    /// Return the small budgets of a fast first run, DesignOptPy `FAST_FIRST_RUN`: 20 iterations per
    /// phase and 50 samples per iteration. The other settings keep their defaults. The smaller budgets
    /// reduce the work and can give smaller or less pure regions than the default study.
    pub fn fast_first_run() -> Self {
        Self {
            iterations_per_phase: 20,
            number_samples: 50,
            ..Self::default()
        }
    }

    /// Check every setting against its documented domain, with the rules of the DesignOptPy study.
    /// Return an input error for the first violation; the messages name the field and its domain.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(DesignOptError::InvalidInput(message));
        for (name, value) in [
            ("horizontal_distance", self.horizontal_distance),
            ("vertical_distance", self.vertical_distance),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return invalid(format!("{name} must be positive and finite"));
            }
        }
        if self.number_heights == 0 {
            return invalid("number_heights must be positive".into());
        }
        if self.interpolation_points < 2 {
            return invalid("interpolation_points must be at least 2".into());
        }
        if self
            .travel_time_limit
            .is_some_and(|limit| !limit.is_finite() || limit <= 0.0)
        {
            return invalid("travel_time_limit must be positive and finite when given".into());
        }
        if self.number_samples == 0 {
            return invalid("number_samples must be positive".into());
        }
        if !self.growth_rate.is_finite() || self.growth_rate < 0.0 {
            return invalid("growth_rate must be finite and nonnegative".into());
        }
        // The searches start from one design, a box of zero width. Zero growth keeps it flat, so no
        // search could grow; the check rejects that work before it starts, as DesignOptPy does.
        if self.growth_rate == 0.0 && self.iterations_per_phase > 0 {
            return invalid(
                "growth_rate must be positive when iterations_per_phase is positive".into(),
            );
        }
        if !(1..=3).contains(&self.component_group_size) {
            return invalid("component_group_size must be an integer between 1 and 3".into());
        }
        if self.maximum_padding < self.minimum_padding {
            return invalid("maximum_padding must be at least minimum_padding".into());
        }
        if self.minimum_time_evaluation_budget == Some(0) {
            return invalid("minimum_time_evaluation_budget must be positive when given".into());
        }
        if !self.reference_endpoint_tolerance.is_finite()
            || self.reference_endpoint_tolerance <= 0.0
        {
            return invalid("reference_endpoint_tolerance must be positive and finite".into());
        }
        Ok(())
    }
}

/// The bead study: the curves, the times, and the three solution spaces. The field names equal the
/// fields of the DesignOptPy record `BeadSlideStudy`, plus `cycloid_evidence` (DesignOptPy keeps the
/// evidence in `cycloid.evidence`).
#[derive(Debug, Clone)]
pub struct BeadSlideStudy {
    /// The checked settings of the study.
    pub options: BeadSlideStudyOptions,
    /// The `N` increasing horizontal positions of the free heights, in metres.
    pub node_positions: Array1<f64>,
    /// Bounds `[-V, V]` of every height, in metres.
    pub design_space: DesignBox,
    /// Zero-based height indices of each component, in layout order.
    pub component_indices: Vec<Vec<usize>>,
    /// Heights of the straight line from the start to the end point, in metres.
    pub straight_line_design: Array1<f64>,
    /// Travel time of the straight line, in seconds. The quadratic-grid model is exact for it.
    pub straight_line_time: f64,
    /// Travel-time limit of the requirement, in seconds.
    pub travel_time_limit: f64,
    /// Result of the minimum-time solve, with the solver status, the solver history, and the mapping
    /// evaluations.
    pub minimum_time_result: MappedOptimizationResult,
    /// Heights of the numerical minimum-time curve, in metres, inside the design space.
    pub minimum_time_design: Array1<f64>,
    /// Travel time of the numerical minimum-time curve, in seconds.
    pub minimum_time: f64,
    /// The qualified analytical reference.
    pub cycloid: CycloidReference,
    /// The solve evidence of the cycloid.
    pub cycloid_evidence: CycloidSolveEvidence,
    /// Travel time of the cycloid, `theta*sqrt(r/9.80)`, in seconds.
    pub cycloid_time: f64,
    /// Box search, with its box in `candidate_box` and its iteration history.
    pub box_result: BoxOptimizationResult,
    /// Component search with planar trimming.
    pub planar_result: ComponentOptimizationResult,
    /// Component search with corner removal.
    pub corner_result: ComponentOptimizationResult,
    /// Exact measure of the box restricted to the heights of each component: its length, area, or
    /// volume, in metres to the power of the component size.
    pub box_measures: Vec<f64>,
    /// `final_component_measures[i].value` of each planar-trimming component, in layout order; `None`
    /// when one of them is unavailable.
    pub planar_measures: Option<Vec<f64>>,
    /// `final_component_measures[i].value` of each corner-removal component; `None` when one of them is
    /// unavailable.
    pub corner_measures: Option<Vec<f64>>,
    /// Product of the planar-trimming measures divided by the product of `box_measures`. `None` when a
    /// product is unavailable or not finite, or the box product is not positive and finite.
    pub planar_measure_ratio: Option<f64>,
    /// Product of the corner-removal measures divided by the product of `box_measures`, with the rule
    /// of `planar_measure_ratio`.
    pub corner_measure_ratio: Option<f64>,
    /// Wall-clock seconds of the study.
    pub elapsed_seconds: f64,
}

/// Run the bead study without progress output. Inputs, outputs, and errors follow
/// [`run_bead_slide_study_with_progress`].
pub fn run_bead_slide_study(options: &BeadSlideStudyOptions) -> Result<BeadSlideStudy> {
    run_bead_slide_study_with_progress(options, &mut |_| Ok(()))
}

/// Run the bead study and report each result line and each SSO iteration line to `progress`.
///
/// Behavior: the seven steps of the module documentation, with the selected policies of the
/// DesignOptPy study (not calibrated optima). Every search uses `number_samples` samples per
/// iteration, adaptive growth from `growth_rate` with the target accepted fraction 0.7, the minimum
/// purity reset 0.0, fixed iteration counts with `iterations_per_phase` iterations in each phase,
/// reduced trimming passes, and the trimming order score-ascending-then-descending. The box search
/// keeps its box before and after each trim for the `IntervalBounds` metric view. The component
/// searches add the padding limits, the advanced shape construction in both phases, and one region type
/// (planar trimming or corner removal) for every component. Every other option keeps the library
/// default. Every search starts from the numerical minimum-time curve, with a new
/// `ChaCha8Rng::seed_from_u64(seed)` (common random numbers), and records its `random_provenance`.
///
/// The minimum-time solve calls `optimize_quantities_of_interest` with the travel time itself as the
/// objective, the design space as bounds, the straight line as the start, and the default native
/// solver (SQP with numerical derivatives, the closest native analog of SLSQP).
///
/// `progress` receives, in order: the straight-line time, the minimum-time line with the solver status
/// and the model rows, the cycloid line, the cycloid evidence line, the travel-time limit, then one
/// line per SSO iteration and one summary line per search (box, planar trimming, corner removal), one
/// line per component, and the five total lines. An iteration line is
/// `"{label} {phase} {iteration}: purity {p:.4}, measure {m:.6e}, growth rate {g:.4}"`; an unavailable
/// measure prints as `unavailable`, and a phase without a growth rate (consolidation) leaves out the
/// growth-rate part. An error from `progress` stops the study (a search stops after that iteration) and
/// is returned.
///
/// Inputs: the study options. Output: the [`BeadSlideStudy`] record. The function draws no figure and
/// writes no file.
///
/// Errors: the input errors of [`BeadSlideStudyOptions::validate`] before any work;
/// `Numerical("the minimum-time solve evaluated no design; increase minimum_time_evaluation_budget")`
/// when the budget denies the first batch; the `Numerical` error of an unqualified cycloid reference
/// (`"cycloid reference is unqualified: ..."`) and the other errors of the cycloid solve; the errors of
/// the mapping, the solver, and the searches; an error of `progress`.
pub fn run_bead_slide_study_with_progress(
    options: &BeadSlideStudyOptions,
    progress: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<BeadSlideStudy> {
    options.validate()?;
    let started = Instant::now();
    let horizontal = options.horizontal_distance;
    let vertical = options.vertical_distance;
    let count = options.number_heights;

    // Step 1: the mapping from heights to travel time, and the straight line.
    let mut setup = bead_slide_mapping(horizontal, vertical, count, options.interpolation_points)?;
    let node_positions = setup.node_positions.clone();
    let straight_line_design = node_positions.mapv(|x| vertical * (1.0 - x / horizontal));
    let straight_line_time = setup
        .mapping
        .map(straight_line_design.view().insert_axis(Axis(0)))?
        .performance_measure()[(0, 0)];
    // On a straight line of length L, the constant acceleration g*V/L from rest gives
    // L = g*V/L * T^2 / 2, so T = sqrt(2*L^2/(g*V)).
    let analytic_time =
        (2.0 * (horizontal * horizontal + vertical * vertical) / (BEAD_GRAVITY * vertical)).sqrt();
    progress(&format!(
        "Straight-line time: {} s (analytic sqrt(2*(H^2 + V^2)/(g*V)) = {} s)",
        format_general(straight_line_time, 6),
        format_general(analytic_time, 6)
    ))?;

    // Step 2: minimize the travel time over the heights, from the straight line.
    let design_space = setup.design_space.clone();
    // The objective is the performance measure itself: the travel time.
    let mut objective = travel_time_objective;
    let minimum_time_result = optimize_quantities_of_interest(
        &mut setup.mapping,
        straight_line_design.view().insert_axis(Axis(0)),
        design_space.lower().view(),
        design_space.upper().view(),
        &mut QuantityMappers {
            objective: &mut objective,
            inequality: None,
            equality: None,
            combined: None,
        },
        SolverSelection::Native(&PointSolver::default()),
        &QuantityOptions {
            mapped: MappedOptions {
                evaluation_budget: EvaluationBudget {
                    total: options.minimum_time_evaluation_budget,
                },
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let minimum_time = minimum_time_result.objective.ok_or_else(|| {
        DesignOptError::Numerical(
            "the minimum-time solve evaluated no design; increase minimum_time_evaluation_budget"
                .into(),
        )
    })?;
    let minimum_time_design = minimum_time_result.design.clone();
    progress(&format!(
        "Numerical minimum-time curve: {} s (straight line: {} s); solver status {}; {} model rows.",
        format_general(minimum_time, 6),
        format_general(straight_line_time, 6),
        minimum_time_result.optimization.status.as_str(),
        minimum_time_result.number_of_evaluations
    ))?;

    // Step 3: the analytical reference, the cycloid, with its solve evidence.
    let cycloid_options = CycloidSolveOptions {
        endpoint_tolerance: options.reference_endpoint_tolerance,
        ..Default::default()
    };
    let solve = solve_cycloid_with(horizontal, vertical, &cycloid_options, None)?;
    let cycloid = solve
        .reference
        .clone()
        .ok_or_else(|| unqualified_cycloid_error(&solve.evidence, &cycloid_options))?;
    let cycloid_evidence = solve.evidence;
    let cycloid_time = cycloid.travel_time(BEAD_GRAVITY)?;
    progress(&format!(
        "Analytical cycloid: radius {} m, angle {} rad, time {} s.",
        format_general(cycloid.radius, 6),
        format_general(cycloid.angle, 6),
        format_general(cycloid_time, 6)
    ))?;
    // A qualified solve has endpoint errors: the endpoint check needs them.
    let residual = cycloid_evidence.endpoint_residual.unwrap_or([f64::NAN; 2]);
    progress(&format!(
        "Cycloid solve evidence: {} iterations, {} residual evaluations, endpoint residual [{:.3e}, {:.3e}] m (tolerance {} times each distance).",
        cycloid_evidence.iterations,
        cycloid_evidence.function_evaluations,
        residual[0],
        residual[1],
        format_general(cycloid_evidence.endpoint_tolerance, 6)
    ))?;

    // Step 4: the requirement. A good design is at most as slow as the limit.
    let travel_time_limit = options.travel_time_limit.unwrap_or(straight_line_time);
    progress(&format!(
        "Travel-time limit: {} s ({}).",
        format_general(travel_time_limit, 6),
        if options.travel_time_limit.is_none() {
            "straight line"
        } else {
            "given"
        }
    ))?;
    // The minimum-time solve only borrowed the mapping, so the evaluator takes it now. One evaluator
    // serves the three searches. The model has no physical feasibility requirement.
    let mut evaluator = MappedDesignEvaluator::new(
        setup.mapping,
        DeficitConversionPolicy {
            upper_limit: Some(array![travel_time_limit]),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )?;

    // Search settings of every method (selected policies, not calibrated optima): adaptive growth
    // with the target accepted fraction 0.7, no purity reset, fixed iteration counts in both phases,
    // reduced trimming passes, and the score-ascending-then-descending trimming order.
    let iterations = options.iterations_per_phase;
    let box_options = BoxSsoOptions {
        number_samples: options.number_samples,
        adaptive_growth: true,
        growth_rate: options.growth_rate,
        target_accepted_fraction: 0.7,
        minimum_purity_reset: 0.0,
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        trimming_order: TrimmingOrderMode::ScoreAscendingThenDescending,
        trimming: TrimOptions {
            passes: TrimmingPasses::Reduced,
            ..Default::default()
        },
        // The IntervalBounds metric view reads the box before and after each trim.
        save_candidate_box_before_trim: true,
        save_candidate_box_after_trim: true,
        ..Default::default()
    };
    // The component searches add padding rows for the shape construction and trimming, the advanced
    // shape construction in both phases, and one region type for every component (chosen below).
    let component_options = ComponentSsoOptions {
        number_samples: options.number_samples,
        adaptive_growth: true,
        growth_rate: options.growth_rate,
        target_accepted_fraction: 0.7,
        minimum_purity_reset: 0.0,
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        minimum_padding: options.minimum_padding,
        maximum_padding: Some(options.maximum_padding),
        shape_exploration: Some(ComponentShapeType::Advanced),
        shape_consolidation: Some(ComponentShapeType::Advanced),
        trimming: ComponentTrimmingOptions {
            passes: TrimmingPasses::Reduced,
            order: TrimmingOrderMode::ScoreAscendingThenDescending,
            ..Default::default()
        },
        ..Default::default()
    };
    // Common random numbers: every search starts a new generator from the same seed, so no search
    // depends on the draws of an earlier one, and the comparison of the methods has less random noise.
    let provenance = RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed: options.seed,
    };
    let start = DesignBox::new(minimum_time_design.clone(), minimum_time_design.clone())?;
    let mut failure: Option<DesignOptError> = None;

    // Step 5: the box search, from the numerical minimum-time curve.
    let search_started = Instant::now();
    let box_result = {
        let mut observe = |record: &BoxIterationRecord| {
            report_iteration(
                METHOD_LABELS[0],
                &IterationLine {
                    phase: record.phase.as_str(),
                    iteration: record.iteration,
                    purity: record.purity,
                    measure: Some(record.measure_after),
                    growth_rate: record.growth_rate,
                },
                progress,
                &mut failure,
            )
        };
        let mut result = optimize_box_with(
            &mut evaluator,
            &start,
            &design_space,
            &box_options,
            &mut ChaCha8Rng::seed_from_u64(options.seed),
            &mut BoxSsoCallbacks {
                progress: Some(&mut observe),
                ..Default::default()
            },
        )?;
        result.random_provenance = Some(provenance.clone());
        result
    };
    if let Some(error) = failure.take() {
        return Err(error);
    }
    progress(&search_line(
        METHOD_LABELS[0],
        &kebab_case(&format!("{:?}", box_result.termination_reason)),
        Some(box_result.final_measure),
        search_started.elapsed().as_secs_f64(),
    ))?;

    // Step 6: groups of neighboring heights, then the two component searches.
    let size = options.component_group_size;
    let component_indices: Vec<Vec<usize>> = (0..count)
        .step_by(size)
        .map(|first| (first..(first + size).min(count)).collect())
        .collect();
    let layout = ComponentLayout::new(component_indices.clone(), count)?;
    let mut component_results = Vec::with_capacity(2);
    for (label, kind) in [
        (METHOD_LABELS[1], ComponentRegionKind::Planar),
        (METHOD_LABELS[2], ComponentRegionKind::CornerRemoval),
    ] {
        let search_started = Instant::now();
        let initial_regions = initialize_component_regions(
            &start,
            &design_space,
            &layout,
            &vec![kind; layout.n_components()],
            &GeometryWorkPolicy::default(),
        )?;
        let mut observe = |record: &ComponentIterationRecord| {
            report_iteration(
                label,
                &IterationLine {
                    phase: record.phase.as_str(),
                    iteration: record.iteration,
                    purity: record.purity,
                    // The measure of a component product is the product of its component measures.
                    measure: record
                        .measures_after
                        .iter()
                        .map(|estimate| estimate.value)
                        .product(),
                    growth_rate: record.growth_rate,
                },
                progress,
                &mut failure,
            )
        };
        let mut result = optimize_components_with(
            &mut evaluator,
            &initial_regions,
            &design_space,
            &layout,
            &component_options,
            &mut ChaCha8Rng::seed_from_u64(options.seed),
            Some(&mut observe),
        )?;
        result.random_provenance = Some(provenance.clone());
        if let Some(error) = failure.take() {
            return Err(error);
        }
        progress(&search_line(
            label,
            &kebab_case(&format!("{:?}", result.termination_reason)),
            result.final_measure,
            search_started.elapsed().as_secs_f64(),
        ))?;
        component_results.push(result);
    }
    let corner_result = component_results.pop().expect("two component searches ran");
    let planar_result = component_results.pop().expect("two component searches ran");

    // Step 7: the measure of each component and the products of the three methods.
    let candidate = &box_result.candidate_box;
    let box_measures: Vec<f64> = component_indices
        .iter()
        .map(|group| {
            group
                .iter()
                .map(|&height| candidate.upper()[height] - candidate.lower()[height])
                .product()
        })
        .collect();
    let component_measures = |result: &ComponentOptimizationResult| -> Option<Vec<f64>> {
        result
            .final_component_measures
            .iter()
            .map(|estimate| estimate.value)
            .collect()
    };
    let planar_measures = component_measures(&planar_result);
    let corner_measures = component_measures(&corner_result);
    for (index, group) in component_indices.iter().enumerate() {
        let heights: Vec<String> = group
            .iter()
            .map(|height| (height + 1).to_string())
            .collect();
        progress(&format!(
            "Component {} (heights {}): box {}, planar trimming {}, corner removal {}",
            index + 1,
            heights.join(", "),
            format_general(box_measures[index], 6),
            measure_text(planar_measures.as_deref(), index),
            measure_text(corner_measures.as_deref(), index)
        ))?;
    }
    let box_product: f64 = box_measures.iter().product();
    let planar_product = planar_measures
        .as_ref()
        .map(|values| values.iter().product());
    let corner_product = corner_measures
        .as_ref()
        .map(|values| values.iter().product());
    let planar_measure_ratio = measure_ratio(planar_product, box_product);
    let corner_measure_ratio = measure_ratio(corner_product, box_product);
    progress(&format!(
        "Total box measure: {}",
        format_general(box_product, 6)
    ))?;
    progress(&format!(
        "Total component measure (planar trimming): {}",
        number_text(planar_product)
    ))?;
    progress(&format!(
        "Total component measure (corner removal): {}",
        number_text(corner_product)
    ))?;
    progress(&format!(
        "Total increase (planar trimming): {}x",
        number_text(planar_measure_ratio)
    ))?;
    progress(&format!(
        "Total increase (corner removal): {}x",
        number_text(corner_measure_ratio)
    ))?;

    Ok(BeadSlideStudy {
        options: options.clone(),
        node_positions,
        design_space,
        component_indices,
        straight_line_design,
        straight_line_time,
        travel_time_limit,
        minimum_time_result,
        minimum_time_design,
        minimum_time,
        cycloid,
        cycloid_evidence,
        cycloid_time,
        box_result,
        planar_result,
        corner_result,
        box_measures,
        planar_measures,
        corner_measures,
        planar_measure_ratio,
        corner_measure_ratio,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Return the objective of the minimum-time solve: the performance measure itself, the travel time.
///
/// Inputs: the performance measures (one travel-time column, in seconds) and the physical feasibility
/// measures (no column) of the usable rows. Output: the travel-time column, one row per input row.
fn travel_time_objective(
    performance: ArrayView2<'_, f64>,
    _physical_feasibility: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    Ok(performance.to_owned())
}

/// Values of one SSO iteration record that the study prints.
struct IterationLine {
    /// Phase name, `exploration` or `consolidation`.
    phase: &'static str,
    /// One-based iteration number within its phase.
    iteration: usize,
    /// Sampled purity of the iteration.
    purity: f64,
    /// Measure after trimming; `None` when unavailable.
    measure: Option<f64>,
    /// Growth rate of the iteration; `None` in consolidation.
    growth_rate: Option<f64>,
}

/// Send the line of one iteration record to `progress`. Keep the first error in `failure` and return
/// true, which stops the search after this iteration.
fn report_iteration(
    label: &str,
    line: &IterationLine,
    progress: &mut dyn FnMut(&str) -> Result<()>,
    failure: &mut Option<DesignOptError>,
) -> bool {
    let measure = line
        .measure
        .map_or("unavailable".to_string(), |value| format!("{value:.6e}"));
    let mut text = format!(
        "{label} {} {}: purity {:.4}, measure {measure}",
        line.phase, line.iteration, line.purity
    );
    if let Some(rate) = line.growth_rate {
        text.push_str(&format!(", growth rate {rate:.4}"));
    }
    match progress(&text) {
        Ok(()) => false,
        Err(error) => {
            *failure = Some(error);
            true
        }
    }
}

/// Return the summary line of one search: its termination reason, its product measure (or
/// `unavailable`), and its wall-clock seconds.
fn search_line(label: &str, reason: &str, measure: Option<f64>, seconds: f64) -> String {
    format!(
        "{label}: termination {reason}; product measure {}; {seconds:.1} s.",
        number_text(measure)
    )
}

/// Return a component product divided by the box product, or `None` when the product is unavailable
/// or not finite, or the box product is not positive and finite.
fn measure_ratio(product: Option<f64>, box_product: f64) -> Option<f64> {
    match product {
        Some(value) if value.is_finite() && box_product.is_finite() && box_product > 0.0 => {
            Some(value / box_product)
        }
        _ => None,
    }
}

/// Format one component measure with six significant digits, or `unavailable`.
fn measure_text(measures: Option<&[f64]>, index: usize) -> String {
    measures.map_or("unavailable".to_string(), |values| {
        format_general(values[index], 6)
    })
}

/// Format a number with six significant digits (the `%g` of DesignOptPy), or `unavailable` for `None`.
fn number_text(value: Option<f64>) -> String {
    value.map_or("unavailable".to_string(), |value| format_general(value, 6))
}

/// Convert a `CamelCase` variant name to kebab case, such as `IterationLimit` to `iteration-limit`,
/// the text of the termination reasons in the result records.
fn kebab_case(name: &str) -> String {
    let mut text = String::with_capacity(name.len() + 4);
    for (index, character) in name.chars().enumerate() {
        if character.is_uppercase() {
            if index > 0 {
                text.push('-');
            }
            text.extend(character.to_lowercase());
        } else {
            text.push(character);
        }
    }
    text
}
