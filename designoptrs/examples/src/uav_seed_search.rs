//! Qualify unmanned aerial vehicle (UAV) starts and repair failures with a local phase I problem.
//!
//! A seed is a starting design that satisfies every requirement of one product. [`uav_seed_search`]
//! checks each stored start first: finite coordinates, inclusive bounds, and every original deficit at
//! most zero. Only a failed start is repaired, and the repaired design receives the same check.
//! Solver success and a negative solver objective never replace that independent check.
//!
//! Theory. The repair is a phase I problem: it scales the design to `[0,1]` and minimizes a free slack
//! `s` subject to `g_i(x) - s <= 0` for every deficit `g_i`. A design with `s <= 0` meets every
//! requirement, so the smallest `s` measures how far the design is from feasibility (epigraph form).
//! Native sequential quadratic programming (SQP) with Armijo backtracking solves it.
//! Below hover thrust the modeled speed is zero, so its deficit has no gradient. [`bridged_deficits`]
//! adds `1 - thrust/weight` to that positive deficit, which gives the repair a direction toward hover
//! and keeps every sign.
//!
//! Limits. The repair is local, and the start budget bounds the work. A search that finds no seed
//! does not prove that the product has no valid design.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::time::Instant;

use crate::applications::{QuadrotorCatalogues, QuadrotorConfig, QuadrotorModel, QuadrotorOptions};
use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluation, DesignOptError,
    PreparedDeficitConversion, Result,
};
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedOptimizationResult, ConstraintResiduals, ConstraintTolerances,
    DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints, SqpHessian, SqpOptions,
    sequential_quadratic_programming_with_callbacks,
};
use designopt_point::line_search::{BacktrackingOptions, LineSearchOptions, backtracking_search};
use designopt_point::{LineSearchResult, Objective, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice, array};

/// Bounds, requirements, payloads, and unqualified stored starts for five quadrotor products.
#[derive(Debug, Clone)]
pub struct UavProblem {
    /// Finite 13-variable design box in the quadrotor model's documented source units.
    pub design_space: DesignBox,
    /// Five performance lower limits per variant: thrust/weight, hover minutes, speed, clearance, and size.
    pub performance_lower: Array2<f64>,
    /// Five upper limits per variant. Positive infinity disables an upper requirement.
    pub performance_upper: Array2<f64>,
    /// Carried payload in grams for each variant.
    pub payloads: Array1<f64>,
    /// Product names in row order.
    pub variant_names: [&'static str; 5],
    /// Stored start rows. These values are candidates, not qualified seeds.
    pub initial_designs: Array2<f64>,
    /// Production volume of each product, in aircraft, for the family and fleet costs.
    pub number_units: [usize; 5],
    /// Exponent `e` of the demand scaling `n*c(x)*n^e`. A negative value lowers the unit cost as demand grows.
    pub economies_of_scale_factor: f64,
    /// Cost of each distinct component design in a family, in the source monetary units.
    pub complexity_cost: f64,
    battery_voltage: f64,
}

impl UavProblem {
    /// Set the positive finite battery voltage, in volts, and return this problem. Default: 24 V.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a voltage that is not positive and finite.
    pub fn with_battery_voltage(mut self, battery_voltage: f64) -> Result<Self> {
        self.battery_voltage = QuadrotorConfig::new(0.0)?
            .with_battery_voltage(battery_voltage)?
            .battery_voltage();
        Ok(self)
    }

    /// Return the shared positive finite battery voltage in volts.
    pub fn battery_voltage(&self) -> f64 {
        self.battery_voltage
    }
}

/// Return the five product definitions of the UAV examples at 24 V.
///
/// The definition holds no catalogue data and evaluates no model. Design coordinates are in the
/// source units of the quadrotor column order: rpm/V, amperes, grams, inches, and
/// milliampere-hours.
///
/// | Product | Payload (g) | Thrust/weight | Hover (min) | Speed (m/s) | Package size (inch) | Units |
/// | --- | --- | --- | --- | --- | --- | --- |
/// | Indoor | 100 | >= 1.5 | >= 30 | >= 10 | <= 10 | 60000 |
/// | Cinematic | 500 | >= 3 | >= 45 | >= 20 | | 90000 |
/// | Racer | 100 | >= 5 | >= 15 | >= 60 | | 30000 |
/// | Surveyor | 300 | >= 2 | >= 50 | >= 25 | | 20000 |
/// | Spot-sprayer | 3000 | >= 1.5 | >= 15 | >= 10 | | 15000 |
///
/// Every product also needs a nonnegative propeller clearance. The family costs use the
/// economies-of-scale exponent -0.01 and the complexity cost 3.5e6 per distinct component design.
pub fn uav_problem() -> Result<UavProblem> {
    let inf = f64::INFINITY;
    Ok(UavProblem {
        design_space: DesignBox::new(
            array![
                220.0, 7.0, 2.5, 1.0, 25.0, 19.0, 3.5, 440.0, 30.0, 13.0, 1.2, 0.5, 0.7
            ],
            array![
                22000.0, 111.0, 450.0, 11.0, 550.0, 121.0, 321.0, 6100.0, 625.0, 710.0, 17.5, 8.5,
                280.0
            ],
        )?,
        performance_lower: array![
            [1.5, 30.0, 10.0, 0.0, 0.0],
            [3.0, 45.0, 20.0, 0.0, 0.0],
            [5.0, 15.0, 60.0, 0.0, 0.0],
            [2.0, 50.0, 25.0, 0.0, 0.0],
            [1.5, 15.0, 10.0, 0.0, 0.0],
        ],
        performance_upper: array![
            [inf, inf, inf, inf, 10.0],
            [inf, inf, inf, inf, inf],
            [inf, inf, inf, inf, inf],
            [inf, inf, inf, inf, inf],
            [inf, inf, inf, inf, inf],
        ],
        payloads: array![100.0, 500.0, 100.0, 300.0, 3000.0],
        variant_names: ["Indoor", "Cinematic", "Racer", "Surveyor", "Spot-sprayer"],
        initial_designs: array![
            [
                10600.0, 24.0, 14.0, 3.0, 80.0, 30.0, 15.0, 750.0, 70.0, 85.0, 2.0, 1.0, 5.0
            ],
            [
                4000.0, 36.0, 20.0, 5.0, 120.0, 40.0, 20.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0
            ],
            [
                1800.0, 60.0, 50.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0
            ],
            [
                5200.0, 30.0, 20.0, 5.0, 120.0, 40.0, 20.0, 5000.0, 300.0, 400.0, 5.0, 3.0, 20.0
            ],
            [
                500.0, 69.0, 300.0, 9.0, 440.0, 60.0, 27.0, 5500.0, 300.0, 500.0, 9.0, 5.0, 100.0
            ],
        ],
        number_units: [60_000, 90_000, 30_000, 20_000, 15_000],
        economies_of_scale_factor: -0.01,
        complexity_cost: 3.5e6,
        battery_voltage: 24.0,
    })
}

/// Raw deficits and aligned thrust-to-weight values needed only by the UAV repair bridge.
#[derive(Debug, Clone)]
pub struct UavSeedEvaluation {
    /// Original performance and physical deficits. Their signs qualify a design.
    pub evaluation: DesignEvaluation,
    /// Raw thrust-to-weight ratio, one finite value per evaluated row.
    pub thrust_to_weight: Array1<f64>,
}

/// Evaluator of the seed search: original deficits plus the raw thrust-to-weight ratio, one row
/// per finite design. A closure `FnMut(ArrayView2<f64>) -> Result<UavSeedEvaluation>` implements it.
pub trait UavSeedEvaluator {
    /// Return row-aligned deficits and thrust-to-weight values for the supplied designs.
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<UavSeedEvaluation>;
}

impl<F> UavSeedEvaluator for F
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<UavSeedEvaluation>,
{
    /// Forward a mutable row-major evaluation callback.
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<UavSeedEvaluation> {
        self(designs)
    }
}

/// Seed evaluator of one product: the quadrotor model with the product requirements.
///
/// The model reuses the catalogue score of a repeated component block, so the deficits equal
/// those of `quadrotor_uav_model` with less hull classification work. Searches repeat blocks
/// often, for example a fixed A-space part or a probe that changes one coordinate.
pub struct UavVariantEvaluator<'a> {
    model: QuadrotorModel<'a>,
    performance_conversion: PreparedDeficitConversion,
    physical_conversion: PreparedDeficitConversion,
}

/// Build the seed evaluator of the zero-based product `variant` without evaluating anything.
///
/// The model uses the product payload and the shared battery voltage. The catalogues decide
/// physical feasibility: a catalogue hull score is feasible at or below zero.
///
/// # Errors
///
/// `InvalidInput` for `variant >= 5`, a payload array without five entries, requirement arrays
/// that are not five by five, a negative or nonfinite payload, or an invalid requirement row.
pub fn uav_variant_evaluator<'a>(
    problem: &UavProblem,
    variant: usize,
    catalogues: &'a QuadrotorCatalogues,
) -> Result<UavVariantEvaluator<'a>> {
    if variant >= 5
        || problem.payloads.len() != 5
        || problem.performance_lower.dim() != (5, 5)
        || problem.performance_upper.dim() != (5, 5)
    {
        return Err(DesignOptError::InvalidInput(
            "UAV variant and five-by-five requirement arrays must agree".into(),
        ));
    }
    let config = QuadrotorConfig::new(problem.payloads[variant])?
        .with_battery_voltage(problem.battery_voltage)?;
    Ok(UavVariantEvaluator {
        model: QuadrotorModel::new(config, catalogues, QuadrotorOptions::default()),
        performance_conversion: PreparedDeficitConversion::new(&DeficitConversionPolicy {
            lower_limit: Some(problem.performance_lower.row(variant).to_owned()),
            upper_limit: Some(problem.performance_upper.row(variant).to_owned()),
            ..Default::default()
        })?,
        physical_conversion: PreparedDeficitConversion::new(&DeficitConversionPolicy::default())?,
    })
}

impl UavSeedEvaluator for UavVariantEvaluator<'_> {
    /// Evaluate finite positive 13-variable quadrotors and return normalized original deficits and raw thrust/weight.
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<UavSeedEvaluation> {
        let response = self.model.evaluate(designs)?;
        let performance = self
            .performance_conversion
            .convert(response.performance().view())?
            .0;
        let physical = self
            .physical_conversion
            .convert(response.physical_feasibility().view())?
            .0;
        Ok(UavSeedEvaluation {
            evaluation: DesignEvaluation::new(performance, physical)?,
            thrust_to_weight: response.performance().column(0).to_owned(),
        })
    }
}

/// Return the finite repair residuals of each row: performance deficits, then physical
/// feasibility deficits.
///
/// At thrust/weight below one, a positive speed deficit (performance column two) grows by
/// `1 - thrust/weight` (the bridge of the module documentation). Then `-inf` becomes `-1` and
/// `+inf` becomes `+1`. No sign changes, and `evaluation` stays unchanged.
///
/// # Errors
///
/// `InvalidInput` for fewer than three performance columns or thrust values that are not finite
/// and row-aligned; `Evaluation` for a NaN residual.
pub fn bridged_deficits(evaluation: &UavSeedEvaluation) -> Result<Array2<f64>> {
    let raw = &evaluation.evaluation;
    if raw.performance_deficit().ncols() < 3
        || evaluation.thrust_to_weight.len() != raw.n_samples()
        || evaluation
            .thrust_to_weight
            .iter()
            .any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "UAV bridge requires three performance columns and one finite thrust ratio per row"
                .into(),
        ));
    }
    let performance_columns = raw.performance_deficit().ncols();
    let mut residuals = Array2::from_shape_fn(
        (
            raw.n_samples(),
            performance_columns + raw.physical_feasibility_deficit().ncols(),
        ),
        |(row, column)| {
            if column < performance_columns {
                raw.performance_deficit()[[row, column]]
            } else {
                raw.physical_feasibility_deficit()[[row, column - performance_columns]]
            }
        },
    );
    for row in 0..raw.n_samples() {
        if evaluation.thrust_to_weight[row] < 1.0 && residuals[[row, 2]] > 0.0 {
            residuals[[row, 2]] += 1.0 - evaluation.thrust_to_weight[row];
        }
    }
    residuals.mapv_inplace(|value| {
        if value.is_infinite() {
            value.signum()
        } else {
            value
        }
    });
    if residuals.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "UAV repair residuals must not contain NaN".into(),
        ));
    }
    Ok(residuals)
}

/// Outcome of one phase I repair. The search qualifies the returned design independently.
#[derive(Debug, Clone)]
pub struct SeedRepair {
    /// Candidate in physical design coordinates.
    pub design: Array1<f64>,
    /// Returned epigraph objective s. A negative value alone does not qualify the candidate.
    pub largest_deficit: f64,
    /// Complete native result in scaled `[x,s]` coordinates. Custom repairs can omit it.
    pub solver_result: Option<ConstrainedOptimizationResult>,
    /// Actual repair model rows, including the initial cached row. Custom repairs report their own count.
    pub model_evaluations: usize,
}

/// Native sequential quadratic programming (SQP) controls for the scaled phase I repair.
#[derive(Debug, Clone)]
pub struct SeedRepairOptions {
    /// Native solver settings. Default: [`SqpOptions::default`] with 60 outer iterations
    /// and damped BFGS curvature. `line_search_options` must keep its default, because
    /// `line_search` selects the steps.
    pub solver: SqpOptions,
    /// Armijo backtracking controls for the merit search along each SQP direction.
    /// Default: [`BacktrackingOptions::default`] with sufficient-decrease fraction 1e-4.
    pub line_search: BacktrackingOptions,
    /// Reuse the deficits of any earlier design of this repair with bit-equal scaled coordinates.
    /// Default: `false`.
    ///
    /// Enable it only for a deterministic evaluator, whose equal inputs give equal outputs. Then
    /// the repair path and the repaired design stay the same, and `model_evaluations` counts only
    /// the actual model rows. Each SQP iteration repeats many designs: the probes of the
    /// finite-difference merit slope equal the probes of the constraint Jacobian away from the
    /// bounds, and the first slack probe equals the current iterate. On the five stored UAV starts,
    /// reuse lowers the repair from about 60 to about 35 model rows per iteration. Storage: one
    /// deficit row per actual model row of the repair.
    pub reuse_repeated_designs: bool,
    /// Nonnegative solver constraint tolerance. Default: `DEFAULT_CONSTRAINT_TOLERANCE` (1e-6).
    /// Seed qualification always uses zero tolerance.
    pub constraint_tolerance: f64,
}

impl Default for SeedRepairOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        let mut solver = SqpOptions::default();
        solver.common.max_iterations = 60;
        solver.hessian = SqpHessian::DampedBfgs;
        Self {
            solver,
            line_search: BacktrackingOptions {
                sufficient_decrease_fraction: 1e-4,
                ..Default::default()
            },
            reuse_repeated_designs: false,
            constraint_tolerance: DEFAULT_CONSTRAINT_TOLERANCE,
        }
    }
}

/// Repair one finite start with the phase I problem of the module documentation.
///
/// The start is clipped to the design box and scaled to `[0,1]`; the slack `s` is unbounded.
/// Consecutive requests for the same design reuse the last model row, so a change of `s` alone
/// needs no model call. With `reuse_repeated_designs`, every earlier design of the repair is
/// reused. The result holds physical coordinates, the solver slack, the native result, and the
/// actual model-row count. Check the raw deficits and bounds of the result independently, whatever
/// the solver status.
///
/// # Errors
///
/// `InvalidInput` for a design box without positive finite widths, invalid solver options, a
/// changed `solver.line_search_options`, or a start that is not finite or has another length than
/// the box; `Evaluation` when the evaluator returns another row count or a NaN residual; the errors
/// of the evaluator and of the solver.
///
/// # Notes
///
/// The repair uses damped BFGS curvature and Armijo backtracking on the exact-penalty merit. The
/// SQP defaults (finite-difference Hessians and golden-section merit minimization) take about 400
/// model rows per iteration on the stored UAV starts and qualify fewer products. This repair takes
/// about 60 model rows per iteration, or about 35 with `reuse_repeated_designs`. The
/// sufficient-decrease fraction 1e-4 is the value of the native limited-memory BFGS line search;
/// a larger fraction rejects the steps of the Spot-sprayer start, whose merit decreases slowly.
pub fn repair_seed(
    evaluator: &mut dyn UavSeedEvaluator,
    start: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &SeedRepairOptions,
) -> Result<SeedRepair> {
    validate_bounds(bounds)?;
    options.solver.validate()?;
    if options.solver.line_search_options != LineSearchOptions::default() {
        return Err(DesignOptError::InvalidInput(
            "repair solver line_search_options must keep its default; set line_search instead"
                .into(),
        ));
    }
    if start.len() != bounds.dimension() || start.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "repair start must be a finite vector with one value per bound".into(),
        ));
    }
    let dimension = bounds.dimension();
    let widths = bounds.lengths();
    let mut point = Array1::zeros(dimension + 1);
    for column in 0..dimension {
        point[column] = ((start[column] - bounds.lower()[column]) / widths[column]).clamp(0.0, 1.0);
    }
    let mut last_row: Option<Array1<f64>> = None;
    let mut last_deficits = Array1::zeros(0);
    // Optional exact memo of every evaluated design, keyed by the bit patterns of its scaled coordinates.
    let mut known: HashMap<Vec<u64>, Array1<f64>> = HashMap::new();
    let mut model_evaluations = 0;
    let mut deficits = |scaled: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        if let Some(row) = &last_row
            && row.view() == scaled
        {
            return Ok(last_deficits.clone());
        }
        let key = options.reuse_repeated_designs.then(|| {
            scaled
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        });
        if let Some(values) = key.as_ref().and_then(|key| known.get(key)) {
            last_row = Some(scaled.to_owned());
            last_deficits = values.clone();
            return Ok(values.clone());
        }
        let physical = bounds.lower() + &(&scaled * &widths);
        let rows = physical.insert_axis(Axis(0));
        let evaluation = evaluator.evaluate(rows.view())?;
        if evaluation.evaluation.n_samples() != 1 {
            return Err(DesignOptError::Evaluation(
                "UAV repair evaluator must return one row".into(),
            ));
        }
        model_evaluations += 1;
        let values = bridged_deficits(&evaluation)?.row(0).to_owned();
        if let Some(key) = key {
            known.insert(key, values.clone());
        }
        last_row = Some(scaled.to_owned());
        last_deficits = values.clone();
        Ok(values)
    };
    let initial_deficits = deficits(point.slice_axis(Axis(0), Slice::from(..dimension)))?;
    point[dimension] = initial_deficits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut lower = Array1::zeros(dimension + 1);
    let mut upper = Array1::ones(dimension + 1);
    lower[dimension] = f64::NEG_INFINITY;
    upper[dimension] = f64::INFINITY;
    let solver_bounds = PointBounds::new(lower, upper)?;
    let result = {
        let mut objective = |candidate: ArrayView1<'_, f64>| Ok(candidate[dimension]);
        let mut residuals = |candidate: ArrayView1<'_, f64>| {
            let values = deficits(candidate.slice_axis(Axis(0), Slice::from(..dimension)))?;
            ConstraintResiduals::new(values - candidate[dimension], Array1::zeros(0))
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(initial_deficits.len(), 0, options.constraint_tolerance)?,
        )?;
        let mut backtracking = |merit: &mut dyn Objective,
                                origin: ArrayView1<'_, f64>,
                                direction: ArrayView1<'_, f64>,
                                maximum_step: f64|
         -> Result<LineSearchResult> {
            backtracking_search(
                merit,
                origin,
                direction,
                maximum_step,
                Some(&solver_bounds),
                None,
                &options.line_search,
                None,
            )
            .map(Into::into)
        };
        let mut callbacks = ConstrainedCallbacks {
            line_search: Some(&mut backtracking),
            ..Default::default()
        };
        sequential_quadratic_programming_with_callbacks(
            &mut objective,
            point.view(),
            &solver_bounds,
            &mut constraints,
            &options.solver,
            &mut callbacks,
            None,
        )?
    };
    let design =
        bounds.lower() + &(&result.point.slice_axis(Axis(0), Slice::from(..dimension)) * &widths);
    Ok(SeedRepair {
        design,
        largest_deficit: result.point[dimension],
        solver_result: Some(result),
        model_evaluations,
    })
}

/// Repair of one failed start that replaces [`repair_seed`]. The search still qualifies its
/// result independently.
pub trait UavSeedRepair {
    /// Return a candidate, optional solver evidence, and actual model-row count for a supplied start and bounds.
    fn repair(
        &mut self,
        evaluator: &mut dyn UavSeedEvaluator,
        start: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<SeedRepair>;
}

/// Start sampler of a seed search. It can hold mutable state and returns one design per row.
pub trait UavStartSampler {
    /// Return proposed start rows for the declared box and maximum attempt count.
    fn sample(&mut self, bounds: &DesignBox, count: usize) -> Result<Array2<f64>>;
}

/// Exactly one source of start designs: explicit rows or a caller-owned sampler.
pub enum UavSeedStarts<'a> {
    /// Borrow explicit candidates, including nonfinite rows that a custom repair may handle.
    Samples(ArrayView2<'a, f64>),
    /// Request `maximum_attempts` rows once. Each returned start is qualified independently.
    Sampler(&'a mut dyn UavStartSampler),
}

/// Attempt budget, positive seed target, and default repair controls.
#[derive(Debug, Clone)]
pub struct UavSeedSearchOptions {
    /// Maximum starts to inspect. Zero returns an incomplete search with zero attempts.
    pub maximum_attempts: usize,
    /// Positive number of independently qualified seed rows to collect.
    pub number_seeds: usize,
    /// Controls of [`repair_seed`], used when the repair callback is omitted.
    /// Default: [`SeedRepairOptions::default`].
    pub repair: SeedRepairOptions,
}

impl UavSeedSearchOptions {
    /// Return the options with a start budget, a seed target, and the default repair.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for `number_seeds == 0`.
    pub fn new(maximum_attempts: usize, number_seeds: usize) -> Result<Self> {
        if number_seeds == 0 {
            return Err(DesignOptError::InvalidInput(
                "seed budget requires a positive number_seeds".into(),
            ));
        }
        Ok(Self {
            maximum_attempts,
            number_seeds,
            repair: SeedRepairOptions::default(),
        })
    }
}

/// Qualified seeds and complete per-attempt evidence. An exhausted budget does not prove infeasibility.
#[derive(Debug, Clone)]
pub struct UavSeedSearchResult {
    /// Independently qualified rows. An unsuccessful search returns shape `(0,dimension)`.
    pub seeds: Array2<f64>,
    /// Number of starts checked, never greater than `maximum_attempts`.
    pub attempts: usize,
    /// Qualified row count, equal to `seeds.nrows()`.
    pub accepted: usize,
    /// Requested seed count minus accepted count.
    pub remaining: usize,
    /// True only when every requested seed was independently qualified.
    pub complete: bool,
    /// Original deficits per start. None means preliminary bounds/shape/finiteness checks rejected it.
    pub initial_residuals: Vec<Option<Array1<f64>>>,
    /// Original deficits of the final candidate of each attempt: the start when it qualified, else
    /// the repaired design. None means preliminary checks rejected that candidate.
    pub residuals: Vec<Option<Array1<f64>>>,
    /// Repair evidence per attempt. None identifies a start that qualified without repair.
    pub repairs: Vec<Option<SeedRepair>>,
    /// First evaluated in-bound candidate with the smallest violation (largest deficit, clipped at
    /// zero). It can be unqualified. A design with a NaN or `+inf` (model-rejection) deficit never
    /// becomes the best candidate.
    pub best_candidate: Option<Array1<f64>>,
    /// Actual model rows in independent qualification, separate from reported repair counts.
    pub qualification_evaluations: usize,
    /// Complete search wall-clock time in seconds.
    pub elapsed_seconds: f64,
}

/// Find seeds: check each start, repair only failures, and check every repair independently.
///
/// A candidate qualifies only when it is finite, inside the inclusive bounds, and every original
/// deficit is at most zero. A `+inf` deficit rejects it; a `-inf` deficit satisfies an inactive
/// requirement. The solver status never decides qualification. The search stops after
/// `number_seeds` qualified seeds, after `maximum_attempts` starts, or at the last start. A search
/// that ends incomplete proves no infeasibility. `repair` replaces [`repair_seed`] when given.
///
/// # Errors
///
/// `InvalidInput` for bounds without positive finite widths, `number_seeds == 0`, or starts
/// without one column per bound; `Evaluation` when the evaluator returns another row count; the
/// errors of the sampler, the evaluator, and the repair.
pub fn uav_seed_search(
    evaluator: &mut dyn UavSeedEvaluator,
    bounds: &DesignBox,
    starts: UavSeedStarts<'_>,
    options: &UavSeedSearchOptions,
    mut repair: Option<&mut dyn UavSeedRepair>,
) -> Result<UavSeedSearchResult> {
    let started = Instant::now();
    validate_bounds(bounds)?;
    if options.number_seeds == 0 {
        return Err(DesignOptError::InvalidInput(
            "seed budget requires a positive number_seeds".into(),
        ));
    }
    let samples = match starts {
        UavSeedStarts::Samples(rows) => rows.to_owned(),
        UavSeedStarts::Sampler(sampler) => sampler.sample(bounds, options.maximum_attempts)?,
    };
    if samples.ncols() != bounds.dimension() {
        return Err(DesignOptError::InvalidInput(
            "start samples must have one column per bound".into(),
        ));
    }
    let mut seeds: Vec<Array1<f64>> = Vec::new();
    let mut initial_residuals = Vec::new();
    let mut residuals = Vec::new();
    let mut repairs = Vec::new();
    let mut best = None;
    let mut best_violation = f64::INFINITY;
    let mut qualification_evaluations = 0;
    for start in samples.rows().into_iter().take(options.maximum_attempts) {
        // Step 1: qualify the raw start. A qualified start never invokes a repair.
        let mut candidate = start.to_owned();
        let (mut accepted, mut residual) = qualify_design(
            evaluator,
            candidate.view(),
            bounds,
            &mut qualification_evaluations,
        )?;
        initial_residuals.push(residual.clone());
        keep_best(
            &candidate,
            residual.as_ref(),
            &mut best,
            &mut best_violation,
        );
        let record = if accepted {
            None
        } else {
            // Steps 2 and 3: repair locally, then use the same raw independent qualification rule.
            let record = if let Some(callback) = repair.as_deref_mut() {
                callback.repair(evaluator, candidate.view(), bounds)?
            } else {
                repair_seed(evaluator, candidate.view(), bounds, &options.repair)?
            };
            candidate = record.design.clone();
            (accepted, residual) = qualify_design(
                evaluator,
                candidate.view(),
                bounds,
                &mut qualification_evaluations,
            )?;
            Some(record)
        };
        repairs.push(record);
        keep_best(
            &candidate,
            residual.as_ref(),
            &mut best,
            &mut best_violation,
        );
        residuals.push(residual);
        if accepted {
            seeds.push(candidate);
            if seeds.len() == options.number_seeds {
                break;
            }
        }
    }
    let accepted = seeds.len();
    let rows = Array2::from_shape_vec(
        (accepted, bounds.dimension()),
        seeds.into_iter().flatten().collect(),
    )
    .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
    Ok(UavSeedSearchResult {
        seeds: rows,
        attempts: repairs.len(),
        accepted,
        remaining: options.number_seeds - accepted,
        complete: accepted == options.number_seeds,
        initial_residuals,
        residuals,
        repairs,
        best_candidate: best,
        qualification_evaluations,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Reject nonpositive or unrepresentable design widths before scaling a search or repair.
fn validate_bounds(bounds: &DesignBox) -> Result<()> {
    if bounds
        .lengths()
        .iter()
        .any(|width| !width.is_finite() || *width <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "UAV design bounds require positive finite widths".into(),
        ));
    }
    Ok(())
}

/// Check one candidate before evaluating it. Return original concatenated deficits or None for a preliminary rejection.
fn qualify_design(
    evaluator: &mut dyn UavSeedEvaluator,
    design: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    evaluations: &mut usize,
) -> Result<(bool, Option<Array1<f64>>)> {
    if design.len() != bounds.dimension()
        || design.iter().any(|value| !value.is_finite())
        || design.iter().enumerate().any(|(column, value)| {
            *value < bounds.lower()[column] || *value > bounds.upper()[column]
        })
    {
        return Ok((false, None));
    }
    let rows = design.to_owned().insert_axis(Axis(0));
    let result = evaluator.evaluate(rows.view())?;
    *evaluations += 1;
    if result.evaluation.n_samples() != 1 {
        return Err(DesignOptError::Evaluation(
            "seed qualification evaluator must return one row".into(),
        ));
    }
    let residual = Array1::from_iter(
        result
            .evaluation
            .performance_deficit()
            .row(0)
            .iter()
            .chain(
                result
                    .evaluation
                    .physical_feasibility_deficit()
                    .row(0)
                    .iter(),
            )
            .copied(),
    );
    Ok((residual.iter().all(|value| *value <= 0.0), Some(residual)))
}

/// Keep the first in-bound evaluated candidate at the smallest violation. Explicit model rejection never becomes best.
fn keep_best(
    candidate: &Array1<f64>,
    residual: Option<&Array1<f64>>,
    best: &mut Option<Array1<f64>>,
    best_violation: &mut f64,
) {
    let Some(residual) = residual else {
        return;
    };
    if residual
        .iter()
        .any(|value| value.is_nan() || *value == f64::INFINITY)
    {
        return;
    }
    let violation = residual.iter().copied().fold(0.0_f64, f64::max);
    if violation < *best_violation {
        *best = Some(candidate.clone());
        *best_violation = violation;
    }
}
