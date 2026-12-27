//! Search a constrained two-objective problem whose Pareto front and hypervolume are known.
//!
//! [`pareto_search_demo`] runs `designopt_point::population::pareto_search_with_domain`
//! on the demo problem and checks its archive against the analytical front with [`check_front`]:
//! the largest `|x2|` of the archive designs, the largest `|sqrt(f1) + sqrt(f2) - 1|`, and the
//! archive hypervolume. [`front_check_svg`] draws the archive against the analytical front. The
//! binary `pareto_search_demo` runs the default search and two target experiments and prints
//! [`archive_line`] and [`target_line`] for each.
//!
//! Problem: minimize the squared distances to two points, `f1 = x1^2 + x2^2` and
//! `f2 = (x1 - 1)^2 + x2^2`, subject to `0.25 - x1 <= 0` (that is, `x1 >= 0.25`) on the box
//! `-2 <= x1, x2 <= 2`. The search starts without an initial design, so the solver samples its
//! first population.
//!
//! The worked reference:
//!
//! 1. A design dominates another when it is no worse in every objective and better in at least
//!    one. The Pareto front is the set of objective values of the feasible designs that no feasible
//!    design dominates.
//! 2. Without the constraint, a design with `x2 != 0` is dominated by `[x1, 0]`, which is closer to
//!    both points. So the front is `x2 = 0` with `0 <= x1 <= 1`.
//! 3. The inequality keeps `0.25 <= x1 <= 1`. With `t = x1`, the front is `f1 = t^2`,
//!    `f2 = (1 - t)^2`, so `sqrt(f1) + sqrt(f2) = 1`. The tradeoff runs from `[0.0625, 0.5625]` at
//!    `x1 = 0.25` to `[1, 0]` at `x1 = 1`.
//! 4. The hypervolume is the area of objective space that the front dominates up to a reference
//!    point, here `[1, 1]`. With `u = f1`, the front is `f2 = (1 - sqrt(u))^2` for `1/16 <= u <= 1`.
//!    The dominated area is the integral of `1 - (1 - sqrt(u))^2 = 2 sqrt(u) - u` from `1/16` to `1`,
//!    that is, `[4/3 u^(3/2) - u^2/2]` from `1/16` to `1` `= 5/6 - 29/1536 = 1251/1536`, about
//!    `0.8145` ([`EXACT_FRONT_HYPERVOLUME`]). A finite archive covers less, so a target such as `0.8`
//!    can be reached and a target above `1251/1536` cannot.
//!
//! Limits: the archive is a finite sample of a continuous front. Neither the stall test nor the
//! target proves a complete front. The draws of the search decide the archive, so another seed
//! gives another archive; the front checks hold for every seed. "Feasible" in this demo refers to the
//! constraint and the bounds of the optimization problem only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_plotting::style::{
    FigureColumn, FigureShape, NEUTRAL_COLOR, PHASE_COLOR, item_color,
};
use designopt_plotting::{
    AxesOptions, CoordinateOrder, FigureOptions, Series2d, SeriesStyle, SvgPlot, diagnostic_svg,
};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::hypervolume::{HypervolumeTarget, pareto_hypervolume};
use designopt_point::population::{
    FeasibleParetoResult, ParetoProblem, ParetoSearchOptions, PopulationFeasibilityOptions,
    pareto_search_with_domain,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Hypervolume of the constrained front up to `[1, 1]`: `1251/1536 = 0.814453125`.
pub const EXACT_FRONT_HYPERVOLUME: f64 = 1251.0 / 1536.0;

/// Reference point of every hypervolume of this demo, in objective units.
pub const HYPERVOLUME_REFERENCE_POINT: [f64; 2] = [1.0, 1.0];

/// Return the squared distances of one design to `[0, 0]` and to `[1, 0]`:
/// `[x1^2 + x2^2, (x1 - 1)^2 + x2^2]`, both nonnegative.
pub fn distance_objectives(x: ArrayView1<'_, f64>) -> Array1<f64> {
    array![
        x[0] * x[0] + x[1] * x[1],
        (x[0] - 1.0) * (x[0] - 1.0) + x[1] * x[1]
    ]
}

/// Return the inequality residual `0.25 - x1` of one design (feasible at or below zero).
///
/// # Errors
///
/// The `Evaluation` error of [`ConstraintResiduals::new`] for a NaN residual.
pub fn x1_at_least_quarter(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![0.25 - x[0]], Array1::zeros(0))
}

/// The comparison of an archive with the analytical constrained front.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontCheck {
    /// Largest `|x2|` over the archive designs, `>= 0`; zero on the front. `None` for an empty
    /// archive.
    pub front_design_deviation: Option<f64>,
    /// Largest `|sqrt(f1) + sqrt(f2) - 1|` over the archive objectives, `>= 0`; zero on the front.
    /// `None` for an empty archive.
    pub front_residual: Option<f64>,
    /// Hypervolume of the archive objectives up to [`HYPERVOLUME_REFERENCE_POINT`], at most
    /// [`EXACT_FRONT_HYPERVOLUME`] for a feasible archive. `None` for an empty archive or when
    /// `pareto_hypervolume` reports it as unavailable.
    pub archive_hypervolume: Option<f64>,
}

/// Compare an archive with the analytical constrained front of the demo.
///
/// The archive designs and objectives `[f1, f2]` are both `(k, 2)` with the same `k`; `k = 0`
/// is allowed. Entries are finite and the objectives nonnegative (squared distances), so their
/// square roots are real. A design on the front has `x2 = 0`, and its objectives satisfy
/// `sqrt(f1) + sqrt(f2) = 1`, so both deviations of [`FrontCheck`] measure the distance of the archive from the
/// analytical front.
///
/// # Errors
///
/// `InvalidInput` when the arrays are not `(k, 2)` with the same `k`, an entry is not
/// finite, or an objective is negative; the errors of `pareto_hypervolume`.
pub fn check_front(
    designs: ArrayView2<'_, f64>,
    objectives: ArrayView2<'_, f64>,
) -> Result<FrontCheck> {
    if designs.ncols() != 2 || objectives.ncols() != 2 || designs.nrows() != objectives.nrows() {
        return Err(DesignOptError::InvalidInput(
            "pareto_designs and pareto_objectives must be (k, 2) with the same k".into(),
        ));
    }
    if designs
        .iter()
        .chain(objectives.iter())
        .any(|v| !v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "pareto_designs and pareto_objectives must be finite".into(),
        ));
    }
    if objectives.iter().any(|&v| v < 0.0) {
        return Err(DesignOptError::InvalidInput(
            "pareto_objectives must be nonnegative squared distances".into(),
        ));
    }
    if designs.nrows() == 0 {
        return Ok(FrontCheck {
            front_design_deviation: None,
            front_residual: None,
            archive_hypervolume: None,
        });
    }
    let deviation = designs
        .column(1)
        .iter()
        .fold(0.0_f64, |largest, x2| largest.max(x2.abs()));
    let residual = objectives.rows().into_iter().fold(0.0_f64, |largest, row| {
        largest.max((row[0].sqrt() + row[1].sqrt() - 1.0).abs())
    });
    Ok(FrontCheck {
        front_design_deviation: Some(deviation),
        front_residual: Some(residual),
        archive_hypervolume: pareto_hypervolume(
            objectives,
            Array1::from(HYPERVOLUME_REFERENCE_POINT.to_vec()).view(),
        )?,
    })
}

/// Settings of [`pareto_search_demo`].
#[derive(Debug, Clone)]
pub struct ParetoDemoOptions {
    /// Generation limit (`ParetoSearchOptions::max_iterations`); zero is valid. Default 100.
    pub max_iterations: usize,
    /// Population size, at least two, the domain of the Pareto search
    /// (`ParetoSearchOptions::population_size`). The solver default is 100; 40 keeps the demo
    /// short. Default 40.
    pub population_size: usize,
    /// Positive, finite hypervolume target with the reference point `[1, 1]`
    /// (`ParetoSearchOptions::hypervolume_target`); the search stops when its checked archive
    /// reaches it. A target above [`EXACT_FRONT_HYPERVOLUME`] cannot be reached, which is a valid
    /// lesson. `None` (default) sets no target and no reference point.
    pub hypervolume_target: Option<f64>,
}

impl Default for ParetoDemoOptions {
    /// Return the lesson defaults: 100 generations, 40 members, and no target.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            population_size: 40,
            hypervolume_target: None,
        }
    }
}

impl ParetoDemoOptions {
    /// Check the settings before any model call.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a population size below two and for a target that is not
    /// positive and finite.
    pub fn validate(&self) -> Result<()> {
        if self.population_size < 2 {
            return Err(DesignOptError::InvalidInput(
                "population_size must be at least 2".into(),
            ));
        }
        if self
            .hypervolume_target
            .is_some_and(|target| !target.is_finite() || target <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "hypervolume_target must be positive and finite".into(),
            ));
        }
        Ok(())
    }
}

/// One Pareto search of the demo and its front check.
#[derive(Debug, Clone)]
pub struct ParetoDemoResult {
    /// Archive designs, shape `(k, 2)`.
    pub pareto_designs: Array2<f64>,
    /// Archive objectives, shape `(k, 2)`.
    pub pareto_objectives: Array2<f64>,
    /// Comparison of the archive with the analytical front.
    pub front: FrontCheck,
    /// `Some(result.feasible)`: true for a nonempty archive that passed the final check, false for
    /// an empty archive; `None` when the check was unavailable (`result.qualification_available`
    /// false).
    pub feasible: Option<bool>,
    /// `result.success`: the archive stall test or a reached hypervolume target, with a nonempty
    /// checked archive.
    pub solver_success: bool,
    /// True for a nonempty archive. The generation limit is a normal stop for a continuous front,
    /// so it does not prevent a useful completion.
    pub useful_completion: bool,
    /// Public status text (`result.public_status().as_str()`), such as `converged` (archive stall),
    /// `objective_threshold` (reached target), `max_iterations`, or `infeasible` (no feasible archive).
    pub status: String,
    /// Hypervolume of the checked archive that the search computed for its target. `None` without a
    /// target, because the search then gets no reference point.
    pub final_hypervolume: Option<f64>,
    /// The solver result with its generation history.
    pub result: FeasibleParetoResult,
}

/// Run the Pareto search on the demo problem and check the archive against the front.
///
/// `seed` starts a new `ChaCha8Rng` (the lesson default is 1), so equal seeds give equal archives. The
/// function prints nothing and writes no file.
///
/// # Errors
///
/// `InvalidInput` for invalid settings, before any model call; solver errors propagate;
/// `Numerical` when an archive row holds no objective vector.
pub fn pareto_search_demo(options: &ParetoDemoOptions, seed: u64) -> Result<ParetoDemoResult> {
    options.validate()?;
    let search = ParetoSearchOptions {
        max_iterations: options.max_iterations,
        population_size: options.population_size,
        hypervolume_target: options.hypervolume_target.map(|target| HypervolumeTarget {
            reference_point: Array1::from(HYPERVOLUME_REFERENCE_POINT.to_vec()),
            target,
        }),
        ..ParetoSearchOptions::default()
    };
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let mut objectives =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(distance_objectives(x)) };
    let mut residuals = x1_at_least_quarter;
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let mut problem = ParetoProblem::new(&mut objectives, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = pareto_search_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &search,
        &PopulationFeasibilityOptions::default(),
        None,
    )?;
    let rows = result.archive.len();
    let mut pareto_designs = Array2::zeros((rows, 2));
    let mut pareto_objectives = Array2::zeros((rows, 2));
    for (row, candidate) in result.archive.iter().enumerate() {
        let values = candidate.objectives.as_ref().ok_or_else(|| {
            DesignOptError::Numerical("an archive row holds no objective vector".into())
        })?;
        pareto_designs.row_mut(row).assign(&candidate.point);
        pareto_objectives.row_mut(row).assign(values);
    }
    let front = check_front(pareto_designs.view(), pareto_objectives.view())?;
    Ok(ParetoDemoResult {
        pareto_designs,
        pareto_objectives,
        front,
        feasible: result.qualification_available.then_some(result.feasible),
        solver_success: result.success,
        useful_completion: rows > 0,
        status: result.public_status().as_str().to_owned(),
        final_hypervolume: result.final_hypervolume,
        result,
    })
}

/// Return the archive line of one search.
///
/// The line is `"Archive status <status>; archived designs <k>; largest |x2| <d>; largest front residual
/// <r>; archive hypervolume <h> of the exact 1251/1536 = 0.814453"`, with four significant digits
/// for `d`, three for `r`, six decimals for `h`, and `unavailable` for an empty archive.
pub fn archive_line(demo: &ParetoDemoResult) -> String {
    let text = |value: Option<f64>, digits: usize| {
        value.map_or_else(|| "unavailable".to_owned(), |v| format_general(v, digits))
    };
    format!(
        "Archive status {}; archived designs {}; largest |x2| {}; largest front residual {}; archive hypervolume {} of the exact 1251/1536 = 0.814453",
        demo.status,
        demo.pareto_designs.nrows(),
        text(demo.front.front_design_deviation, 4),
        text(demo.front.front_residual, 3),
        demo.front
            .archive_hypervolume
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v:.6}"))
    )
}

/// Return the target line of a search with a hypervolume target, or `None` without a target.
///
/// The line is `"  target <t>: final hypervolume <h>; success <flag>"`, with six significant digits for
/// `t`, six decimals for `h`, and `unavailable` when the final hypervolume is unavailable.
pub fn target_line(demo: &ParetoDemoResult) -> Option<String> {
    demo.result.hypervolume_target.as_ref().map(|target| {
        format!(
            "  target {}: final hypervolume {}; success {}",
            format_general(target.target, 6),
            demo.final_hypervolume
                .map_or_else(|| "unavailable".to_owned(), |v| format!("{v:.6}")),
            demo.solver_success
        )
    })
}

/// Draw the archive objectives of one search against the analytical front of the demo.
///
/// The figure is one panel with `f1` and `f2` at one screen scale, drawn with
/// [`diagnostic_svg`] in this order (later on top): the part `0 <= t < 0.25` of the unconstrained
/// front that the constraint removes, as a `PHASE_COLOR` dashed line (`"removed by x1 >= 0.25"`);
/// the archive as `item_color(0)` markers (`"archive"`); and the analytical front `f1 = t^2`,
/// `f2 = (1 - t)^2` for `0.25 <= t <= 1`, as a `NEUTRAL_COLOR` line on top of the dense archive
/// markers (`"analytical front, sqrt(f1) + sqrt(f2) = 1"`). The legend follows the drawing order.
/// Title `"Archive against the analytical front"`. The front lines use 201 points each and evaluate
/// no callback; `plotted` counts the archive rows and the 402 points of the two lines.
///
/// # Errors
///
/// The errors of [`diagnostic_svg`], for example more archive rows than its item limit.
pub fn front_check_svg(demo: &ParetoDemoResult) -> Result<SvgPlot> {
    let curve = |low: f64, high: f64| -> Vec<[f64; 2]> {
        Array1::linspace(low, high, 201)
            .iter()
            .map(|&t| [t * t, (1.0 - t) * (1.0 - t)])
            .collect()
    };
    let series = [
        Series2d {
            label: "removed by x1 >= 0.25".into(),
            points: curve(0.0, 0.25),
            color: PHASE_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: true,
        },
        Series2d {
            label: "archive".into(),
            points: demo
                .pareto_objectives
                .rows()
                .into_iter()
                .map(|row| [row[0], row[1]])
                .collect(),
            color: item_color(0),
            style: SeriesStyle::Scatter,
            dashed: false,
        },
        // Above the dense archive markers, so the front stays visible.
        Series2d {
            label: "analytical front, sqrt(f1) + sqrt(f2) = 1".into(),
            points: curve(0.25, 1.0),
            color: NEUTRAL_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        },
    ];
    diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: "Archive against the analytical front".into(),
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
        &AxesOptions {
            x_label: "f1".into(),
            y_label: "f2".into(),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        },
    )
}

/// Check the two squared distances against the exact segment and draw the observed front.
///
/// The designs have two coordinates. The first is between zero and one.
/// The complete front encloses area 5/6 up to (1, 1). A finite sample covers less.
///
/// # Errors
///
/// Returns an error for an empty or inconsistent archive, unavailable area, or failed drawing.
pub fn show_distance_archive<I>(
    out: &crate::RunOutput,
    result: &FeasibleParetoResult<I>,
) -> Result<()> {
    use designopt_plotting::{ParetoArchiveData, ParetoArchivePlotOptions, pareto_archive_svg};
    let n = result.archive.len();
    let mut points = Array2::zeros((n, 2));
    let mut costs = Array2::zeros((n, 2));
    for (i, candidate) in result.archive.iter().enumerate() {
        let values = candidate.objectives.as_ref().ok_or_else(|| {
            DesignOptError::Numerical("Archive row without objective values.".into())
        })?;
        if candidate.point.len() != 2 || values != distance_objectives(candidate.point.view()) {
            return Err(DesignOptError::Numerical(
                "The stored values must match the two squared distances.".into(),
            ));
        }
        points.row_mut(i).assign(&candidate.point);
        costs.row_mut(i).assign(values);
    }
    let check = check_front(points.view(), costs.view())?;
    let (Some(residual), Some(area)) = (check.front_residual, check.archive_hypervolume) else {
        return Err(DesignOptError::Numerical(
            "Expected a nonempty front with finite area.".into(),
        ));
    };
    crate::say!(
        out,
        "Full search {:?}   {} objective rows   {n} archived designs",
        result.status,
        result.counts.objective
    );
    crate::say!(
        out,
        "Largest absolute front residual {residual:.5}. Dominated area {area:.6} of 5/6."
    );
    if area > 5. / 6. + 1e-12 || !result.feasible {
        return Err(DesignOptError::Numerical(
            "Expected a feasible archive within the exact front.".into(),
        ));
    }
    if out.folder().is_some() {
        let population = result.final_population.as_ref().map(|rows| {
            Array2::from_shape_fn((rows.len(), 2), |(i, j)| {
                rows[i].objectives.as_ref().map_or(f64::NAN, |f| f[j])
            })
        });
        let front = pareto_archive_svg(
            &ParetoArchiveData {
                pareto_designs: points.view(),
                pareto_objectives: costs.view(),
                final_population_objectives: population.as_ref().map(|p| p.view()),
                lower_bounds: &result.bounds.lower().to_vec(),
                upper_bounds: &result.bounds.upper().to_vec(),
            },
            &ParetoArchivePlotOptions::default(),
            &FigureOptions {
                width: crate::PANEL_SIZE[0] / 2,
                height: crate::PANEL_SIZE[0] / 2,
                ..Default::default()
            },
        )?;
        out.write_svg("front.svg", &front)?;
    }
    Ok(())
}
