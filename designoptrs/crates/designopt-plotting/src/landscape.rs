//! Objective landscapes: a scalar evaluated on a grid of two design coordinates, with a cap on the
//! grid points, row batches, reuse of a prepared grid, and masking of unavailable values.
//!
//! Behavior: [`objective_landscape`] evaluates a caller closure on the slice of a fixed design that
//! varies two coordinates over a grid of `resolution` nodes each, and returns a [`LandscapeGrid`].
//! [`check_landscape_budget`] rejects a view whose grids need more points than
//! `LandscapeOptions::max_evaluations` before the first callback. A prepared grid serves several
//! figures without a second evaluation: [`LandscapeGrid::contours`] gives the background of the
//! progress views, and [`LandscapeGrid::data`] lends the grid to
//! [`crate::point_optimization_results_svg`].
//!
//! Masking: `+inf` marks an unavailable value, for example a design that the model rejects. The
//! contours leave out every grid cell with an unavailable corner and record it in
//! `ContourData::omitted_cells`, and the figures hatch those cells in grey. NaN and `-inf` are
//! errors: NaN is malformed data, and `-inf` has no meaning as an objective value of a design. A
//! landscape without a finite value is an error, because it has nothing to draw.
//!
//! Theory: a landscape is the plotted scalar on a two-dimensional slice of the design space. The
//! other coordinates stay at the fixed design, so the slice is not the landscape that a later
//! design sees in its own neighborhood. Each grid point is one design row, so a grid of `r` nodes
//! per coordinate costs `r²` evaluations outside the counts of the solver run. The cap rejects
//! runaway work, such as a mistyped resolution, before any call. A batch limit bounds the rows of
//! one call, for example for a simulation that takes few designs at a time; it changes no value.
//! DesignOptPy has the same rules (`objective_landscape`, `LandscapeGrid`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::field::{ContourData, FieldLimits, contours_2d};
use crate::point_results::LandscapeData;
use crate::{Result, invalid};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Grid resolution, cap, and batch size of a computed landscape.
#[derive(Clone, Debug)]
pub struct LandscapeOptions {
    /// Grid nodes per coordinate, at least 2. Default 100. DesignOptPy calls it
    /// `contour_resolution` in the plot functions and `resolution` in `objective_landscape`.
    pub resolution: usize,
    /// Largest number of grid points of one view, summed over its grids (`pairs × resolution²`),
    /// checked before the first callback; `None` removes the cap. Default `Some(1_000_000)`, the
    /// default node limit of [`FieldLimits`]. DesignOptPy: `max_landscape_evaluations` of the plot
    /// functions, `max_evaluations` of `objective_landscape`.
    pub max_evaluations: Option<usize>,
    /// Largest number of design rows per callback call, positive; `None` (default) evaluates each
    /// grid in one call. Rows are evaluated in consecutive blocks in row order, so the values do not
    /// depend on the batch size. DesignOptPy: `landscape_batch_size`, `batch_size`.
    pub batch_size: Option<usize>,
}

impl Default for LandscapeOptions {
    /// Return the DesignOptPy defaults: 100 nodes per coordinate, a cap of 1,000,000 grid points,
    /// and one call per grid.
    fn default() -> Self {
        Self {
            resolution: 100,
            max_evaluations: Some(1_000_000),
            batch_size: None,
        }
    }
}

impl LandscapeOptions {
    /// Validate the batch size: `None` or a positive count.
    ///
    /// The resolution is checked when a grid is computed ([`check_landscape_budget`] with at least
    /// one grid), as in DesignOptPy. Errors: "batch_size must be a positive integer or None".
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == Some(0) {
            return Err(invalid("batch_size must be a positive integer or None"));
        }
        Ok(())
    }
}

/// Prepared scalar landscape on a grid of two design coordinates.
///
/// `values[[row, column]]` is the value at `(x[column], y[row])`: the columns follow coordinate
/// `first` (across) and the rows coordinate `second` (up). `+inf` marks an unavailable value; NaN
/// and `-inf` are not allowed, and at least one value is finite. The nodes are finite and
/// nondecreasing: clipping a node to a bound can repeat it. The fields are public, so the methods
/// that draw or lend the grid check it again. DesignOptPy has the same record (`LandscapeGrid`,
/// with the same field names); its `values=None` form, coordinates only, has no Rust use, because
/// the Rust views take constraint grids directly.
#[derive(Clone, Debug)]
pub struct LandscapeGrid {
    /// Zero-based design coordinate along `x` (the grid columns).
    pub first: usize,
    /// Zero-based design coordinate along `y` (the grid rows), not `first`.
    pub second: usize,
    /// Nodes of coordinate `first`: finite, nondecreasing, at least two.
    pub x: Vec<f64>,
    /// Nodes of coordinate `second`: finite, nondecreasing, at least two.
    pub y: Vec<f64>,
    /// Values of shape `(y.len(), x.len())`; `+inf` marks an unavailable value.
    pub values: Array2<f64>,
}

impl LandscapeGrid {
    /// Validate and return a prepared landscape.
    ///
    /// Inputs: the two coordinates, the nodes of each, and the values (rules of [`LandscapeGrid`]).
    /// Output: the grid, unchanged.
    ///
    /// Errors (`InvalidInput`), in this order: "landscape first and second must be distinct";
    /// "landscape coordinates must be finite and nondecreasing with at least two nodes each";
    /// "landscape values must have shape (y.len(), x.len())"; "objective landscape values must not
    /// be NaN or negative infinity; positive infinity marks an unavailable value"; and "objective
    /// landscape has no finite value".
    pub fn from_values(
        first: usize,
        second: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        values: Array2<f64>,
    ) -> Result<Self> {
        let grid = Self {
            first,
            second,
            x,
            y,
            values,
        };
        grid.check()?;
        Ok(grid)
    }

    /// Check the rules of [`LandscapeGrid::from_values`] with the same errors.
    fn check(&self) -> Result<()> {
        if self.first == self.second {
            return Err(invalid("landscape first and second must be distinct"));
        }
        for nodes in [&self.x, &self.y] {
            if nodes.len() < 2
                || nodes.iter().any(|v| !v.is_finite())
                || nodes.windows(2).any(|pair| pair[1] < pair[0])
            {
                return Err(invalid(
                    "landscape coordinates must be finite and nondecreasing with at least two nodes each",
                ));
            }
        }
        if self.values.dim() != (self.y.len(), self.x.len()) {
            return Err(invalid(
                "landscape values must have shape (y.len(), x.len())",
            ));
        }
        check_landscape_values(self.values.iter().copied())
    }

    /// Return the number of unavailable values (`+inf`). The contours omit every cell that has
    /// one of them as a corner.
    pub fn unavailable_points(&self) -> usize {
        self.values.iter().filter(|&&v| v == f64::INFINITY).count()
    }

    /// Return contour levels at value quantiles of the finite values (DesignOptPy `_contour_levels`).
    ///
    /// Input: the requested level count. Output: `count` evenly spaced interior quantiles
    /// `k / (count + 1)`, `k = 1..=count`, of the finite values (the NumPy default linear
    /// interpolation), each rounded to three significant digits (Python `float(f"{v:.3g}")`, ties
    /// to even), sorted, unique, and strictly inside the finite range, when at least two remain.
    /// `None` for `count = 0`, a constant field, or fewer than two remaining levels: DesignOptPy
    /// then lets its plotting library choose the levels, so a key that follows this result names
    /// quantiles only when they set the levels. Unavailable values take no part.
    ///
    /// Theory: quantile levels give each band between two levels about the same area of the slice,
    /// so the shape of the field stays visible where it is flat as well as where it is steep.
    pub fn quantile_levels(&self, count: usize) -> Option<Vec<f64>> {
        crate::point_results::quantile_levels(self.values.iter().copied(), count)
    }

    /// Return the contours of the finite part of the landscape at `levels`.
    ///
    /// Inputs: finite, distinct levels (at most 64) and the work limits of [`contours_2d`]. Output:
    /// the segments of [`contours_2d`] in the coordinates `x` (across) and `y` (up). Every cell with
    /// an unavailable corner is omitted and recorded in `omitted_cells`, which the progress views
    /// hatch as "objective unavailable". Repeated nodes are merged first: clipping a node to a bound
    /// repeats it, and the repeated rows or columns hold the same designs, so the first of them
    /// stays. An axis with fewer than two distinct nodes (a fixed coordinate) has no area and gives
    /// empty data.
    ///
    /// Errors: the rules of [`LandscapeGrid::from_values`] (the fields are public) and the errors of
    /// [`contours_2d`].
    pub fn contours(&self, levels: &[f64], limits: &FieldLimits) -> Result<ContourData> {
        self.check()?;
        let distinct = |nodes: &[f64]| -> Vec<usize> {
            let mut kept = vec![0];
            for index in 1..nodes.len() {
                if nodes[index] > nodes[kept[kept.len() - 1]] {
                    kept.push(index);
                }
            }
            kept
        };
        let (columns, rows) = (distinct(&self.x), distinct(&self.y));
        if columns.len() < 2 || rows.len() < 2 {
            return Ok(ContourData::default());
        }
        let x: Vec<f64> = columns.iter().map(|&i| self.x[i]).collect();
        let y: Vec<f64> = rows.iter().map(|&j| self.y[j]).collect();
        let values = self.values.select(Axis(0), &rows).select(Axis(1), &columns);
        contours_2d(&x, &y, values.view(), levels, limits)
    }

    /// Lend the grid to the point-result dashboard [`crate::point_optimization_results_svg`]
    /// without a copy: `x`, `y`, and `values` as the landscape objective, and no residual matrix.
    ///
    /// The caller pushes residual matrices of the same grid into `inequality` and `equality` when
    /// the dashboard draws constraints. The dashboard draws coordinate 0 across and coordinate 1 up,
    /// so pass a grid with `(first, second) == (0, 1)`, as DesignOptPy requires ("landscape_grid
    /// must describe coordinates (0, 1) of this plot"); build it with
    /// `objective_landscape(.., 0, 1, ..)`. This method cannot know the later use, so it cannot
    /// reject another orientation. The dashboard requires strictly increasing nodes: a grid whose
    /// nodes repeat after clipping to a bound (a fixed coordinate, or a constant history next to a
    /// bound without design-space limits) fails its node check; [`LandscapeGrid::contours`] merges
    /// such nodes instead. The dashboard masks `+inf` values as unavailable.
    pub fn data(&self) -> LandscapeData<'_> {
        LandscapeData {
            x: &self.x,
            y: &self.y,
            objective: Some(self.values.view()),
            inequality: Vec::new(),
            equality: Vec::new(),
        }
    }
}

/// Check the value rules of an objective landscape: no NaN, no `-inf`, and at least one finite
/// value; `+inf` marks an unavailable value.
///
/// Errors (`InvalidInput`): "objective landscape values must not be NaN or negative infinity;
/// positive infinity marks an unavailable value" (checked first), and "objective landscape has no
/// finite value".
pub(crate) fn check_landscape_values(values: impl Iterator<Item = f64>) -> Result<()> {
    let mut finite = false;
    for value in values {
        if value.is_nan() || value == f64::NEG_INFINITY {
            return Err(invalid(
                "objective landscape values must not be NaN or negative infinity; positive infinity marks an unavailable value",
            ));
        }
        finite |= value.is_finite();
    }
    if !finite {
        return Err(invalid("objective landscape has no finite value"));
    }
    Ok(())
}

/// Check the grid points of a view against its cap before the first callback, and return them.
///
/// Inputs: `pair_count`, the number of distinct grids that the view evaluates (one per shown
/// coordinate pair; DesignOptPy counts one for a constrained design panel with a contour or with
/// constraints and for a two-variable population view), and the options. Output: the needed grid
/// points `pair_count × resolution²`; 0 for `pair_count = 0`, without a resolution check.
///
/// Call it once per view, before any objective or constraint grid is evaluated, so a typing
/// mistake such as a resolution of 10000 fails before any work. [`objective_landscape`] calls it
/// with one grid.
///
/// Errors (`InvalidInput`), in this order: "batch_size must be a positive integer or None"; for at
/// least one grid, "resolution must be at least two"; a point count that exceeds `usize`; and
/// "objective landscape needs {needed} grid points, more than max_evaluations ({limit}); lower
/// resolution or raise the limit" (one grid) or "...; lower resolution, show fewer pairs, or raise
/// the limit" (several grids).
pub fn check_landscape_budget(pair_count: usize, options: &LandscapeOptions) -> Result<usize> {
    options.validate()?;
    if pair_count == 0 {
        return Ok(0);
    }
    let resolution = options.resolution;
    if resolution < 2 {
        return Err(invalid("resolution must be at least two"));
    }
    let needed = resolution
        .checked_mul(resolution)
        .and_then(|points| points.checked_mul(pair_count))
        .ok_or_else(|| {
            invalid(&format!(
                "objective landscape of {pair_count} grids at resolution {resolution} needs more grid points than this platform can count"
            ))
        })?;
    if let Some(limit) = options.max_evaluations
        && needed > limit
    {
        let advice = if pair_count > 1 {
            "lower resolution, show fewer pairs, or raise the limit"
        } else {
            "lower resolution or raise the limit"
        };
        return Err(invalid(&format!(
            "objective landscape needs {needed} grid points, more than max_evaluations ({limit}); {advice}"
        )));
    }
    Ok(needed)
}

/// Return the consecutive row ranges `[0, b)`, `[b, 2b)`, ... of one grid of `rows` rows for a
/// batch size `b` (the last range can be shorter); `None`, or a batch size of at least `rows`,
/// gives one range (DesignOptPy `_landscape_batches`).
fn landscape_batches(rows: usize, batch_size: Option<usize>) -> Vec<std::ops::Range<usize>> {
    let size = batch_size.filter(|&size| size > 0).unwrap_or(rows).max(1);
    (0..rows)
        .step_by(size)
        .map(|start| start..(start + size).min(rows))
        .collect()
}

/// Return `count` evenly spaced nodes from `start` to `stop`, with the arithmetic of NumPy
/// `linspace`: `start + i × step` with `step = (stop - start) / (count - 1)`, and the last node set
/// to `stop`. A step that underflows to zero takes `start + (i / (count - 1)) (stop - start)`, the
/// NumPy branch for subnormal spans. `count` is at least two.
fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let divisions = (count - 1) as f64;
    let delta = stop - start;
    let step = delta / divisions;
    let mut nodes: Vec<f64> = (0..count)
        .map(|i| {
            if step == 0.0 {
                i as f64 / divisions * delta + start
            } else {
                i as f64 * step + start
            }
        })
        .collect();
    nodes[count - 1] = stop;
    nodes
}

/// Evaluate a scalar on the slice of `fixed_design` that varies coordinates `first` and `second`.
///
/// Inputs:
/// - `fixed_design`: a finite design; every coordinate other than `first` and `second` keeps its
///   value (DesignOptPy uses the initial design of the result).
/// - `first`, `second`: distinct zero-based coordinates below the dimension, along `x` and `y`.
///   The dashboard needs `(0, 1)`.
/// - `x_limits`, `y_limits`: finite limits `(low, high)` with `low < high`, the output domain of
///   [`crate::design_limits`], and a finite span `high - low` (at most about `1.8e308`). Pass
///   `design_limits(lower[first], upper[first], path column, use_design_space_limits)` and the
///   same for `second` to reproduce the DesignOptPy grid. Limits such as `(-1e308, 1e308)` are
///   finite, but their span overflows, so the node formula has no finite value; DesignOptPy then
///   gets a NaN node, which its `LandscapeGrid` rejects.
/// - `lower`, `upper`: the bounds, one per coordinate, `lower <= upper`, no NaN.
/// - `options`: resolution, cap, and batch size.
/// - `objective`: a closure that returns one value per row of its design matrix (one design per
///   row). A closure error propagates unchanged.
///
/// Output: a [`LandscapeGrid`] with the nodes `clip(linspace(limits, resolution), lower, upper)`
/// of each coordinate (clipping can repeat a node) and the raw values, `+inf` kept. Row
/// `r × resolution + c` of the evaluated designs is `(x[c], y[r])`, the NumPy row order. Rows go
/// to the closure in consecutive batches of at most `options.batch_size` rows, in row order.
///
/// Errors (`InvalidInput`), in this order, all before the first call: "first and second must be
/// distinct zero-based coordinates below the problem dimension"; bounds or a design of another
/// length, bounds with NaN or `lower > upper`, or a nonfinite design coordinate; limits that are
/// not finite and increasing; "the span of x_limits or y_limits exceeds the floating-point range";
/// the errors of [`check_landscape_budget`] with one grid; and a design matrix that exceeds the
/// memory of the platform. After the calls: "objective landscape callback returned {k} values for
/// {n} rows", and the value rules of [`LandscapeGrid::from_values`].
///
/// Cost: `resolution²` evaluations, outside the counts and the budget of the solver run.
#[allow(
    clippy::too_many_arguments,
    reason = "The fixed design, two coordinates, two limit pairs, the bounds, the options, and the closure are distinct inputs of the DesignOptPy design."
)]
pub fn objective_landscape<F>(
    fixed_design: ArrayView1<'_, f64>,
    first: usize,
    second: usize,
    x_limits: (f64, f64),
    y_limits: (f64, f64),
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    options: &LandscapeOptions,
    mut objective: F,
) -> Result<LandscapeGrid>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    let dimension = fixed_design.len();
    if first == second || first >= dimension || second >= dimension {
        return Err(invalid(
            "first and second must be distinct zero-based coordinates below the problem dimension",
        ));
    }
    if lower.len() != dimension
        || upper.len() != dimension
        || lower
            .iter()
            .zip(upper.iter())
            .any(|(l, u)| l.is_nan() || u.is_nan() || l > u)
    {
        return Err(invalid(
            "lower and upper bounds must have one value per design coordinate and satisfy lower <= upper",
        ));
    }
    if fixed_design.iter().any(|v| !v.is_finite()) {
        return Err(invalid("fixed_design coordinates must be finite"));
    }
    for (low, high) in [x_limits, y_limits] {
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err(invalid(
                "x_limits and y_limits must be finite and strictly increasing",
            ));
        }
        // The node formula `low + i (high - low) / (n - 1)` needs a finite span. An overflowed
        // span makes node 0 NaN (`0 × inf`) and the inner nodes infinite; the clip to the bounds
        // would then turn them into repeated bounds without notice. A finite span keeps every node
        // between `low` and `high`.
        if !(high - low).is_finite() {
            return Err(invalid(
                "the span of x_limits or y_limits exceeds the floating-point range",
            ));
        }
    }
    check_landscape_budget(1, options)?;
    let resolution = options.resolution;
    let nodes = |(low, high): (f64, f64), coordinate: usize| -> Vec<f64> {
        linspace(low, high, resolution)
            .into_iter()
            .map(|v| v.max(lower[coordinate]).min(upper[coordinate]))
            .collect()
    };
    let (x, y) = (nodes(x_limits, first), nodes(y_limits, second));
    // The budget check proved that `resolution²` fits `usize`.
    let rows = resolution * resolution;
    if rows > isize::MAX as usize / 8 {
        return Err(invalid(
            "objective landscape values exceed the memory of this platform",
        ));
    }
    let mut values = Vec::with_capacity(rows);
    for batch in landscape_batches(rows, options.batch_size) {
        let count = batch.len();
        if count
            .checked_mul(dimension)
            .is_none_or(|n| n > isize::MAX as usize / 8)
        {
            return Err(invalid(
                "objective landscape design matrix exceeds the memory of this platform",
            ));
        }
        let mut designs =
            Array2::from_shape_fn((count, dimension), |(_, column)| fixed_design[column]);
        for (mut design, index) in designs.rows_mut().into_iter().zip(batch) {
            design[first] = x[index % resolution];
            design[second] = y[index / resolution];
        }
        let returned = objective(designs.view())?;
        if returned.len() != count {
            return Err(invalid(&format!(
                "objective landscape callback returned {} values for {count} rows",
                returned.len()
            )));
        }
        values.extend(returned.iter().copied());
    }
    let values = Array2::from_shape_vec((resolution, resolution), values)
        .expect("one value per grid row was checked");
    LandscapeGrid::from_values(first, second, x, y, values)
}
