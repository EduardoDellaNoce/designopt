//! Objective landscapes: a scalar evaluated on a grid of two design coordinates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::field::{ContourData, FieldLimits, contours_2d};
use crate::point_results::LandscapeData;
use crate::{Result, invalid};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use std::fmt::Write;

/// Grid resolution, cap, and batch size of a computed landscape.
#[derive(Clone, Debug)]
pub struct LandscapeOptions {
    /// Grid nodes per coordinate, at least 2. A grid costs `resolution²` evaluations, so a finer
    /// grid shows more detail at a quadratic cost. Default: `100`.
    pub resolution: usize,
    /// Largest number of grid points of one view, summed over its grids (`pairs × resolution²`),
    /// checked before the first callback; `None` removes the cap. Default: `Some(1_000_000)`, the
    /// default node limit of [`FieldLimits`].
    pub max_evaluations: Option<usize>,
    /// Largest number of design rows per callback call, positive; `None` evaluates each grid in one
    /// call. Use it for a simulation that takes few designs at a time. Rows are evaluated in
    /// consecutive blocks in row order, so the values do not depend on the batch size.
    /// Default: `None`.
    pub batch_size: Option<usize>,
}

impl Default for LandscapeOptions {
    /// Return 100 nodes per coordinate, a cap of 1,000,000 grid points, and one call per grid.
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
    /// one grid).
    ///
    /// # Errors
    ///
    /// `InvalidInput` for `batch_size == Some(0)`.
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
/// `first` (across) and the rows coordinate `second` (up). The nodes are finite and nondecreasing:
/// clipping a node to a bound can repeat it. The fields are public, so the methods that draw or
/// lend the grid check it again.
///
/// Masking: `+inf` marks an unavailable value, for example a design that the model rejects. The
/// contours leave out every grid cell with an unavailable corner and record it in
/// `ContourData::omitted_cells`, and the figures hatch those cells in grey. NaN and `-inf` are not
/// allowed: NaN is malformed data, and `-inf` has no meaning as an objective value. At least one
/// value must be finite, because a landscape without one has nothing to draw.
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
    /// # Errors
    ///
    /// `InvalidInput`, checked in this order, when `first == second`; when a node list has fewer
    /// than two nodes, a nonfinite node, or a decreasing step; when `values` does not have the
    /// shape `(y.len(), x.len())`; when a value is NaN or `-inf`; and when no value is finite.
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

    /// Return contour levels at value quantiles of the finite values.
    ///
    /// Quantile levels give each band between two levels about the same area of the slice, so the
    /// shape of the field stays visible where it is flat as well as where it is steep.
    ///
    /// Input: the requested level count. Output: the quantiles `k / (count + 1)`, `k = 1..=count`,
    /// of the finite values (linear interpolation, the NumPy default), each rounded to three
    /// significant digits (exact decimal ties to even), sorted, unique, and strictly inside the
    /// finite range, when at least two remain. `None` for `count = 0`, a constant field, or fewer
    /// than two remaining levels; the caller then chooses other levels, so a figure key should name
    /// quantiles only for `Some`. Unavailable values take no part.
    pub fn quantile_levels(&self, count: usize) -> Option<Vec<f64>> {
        crate::point_results::quantile_levels(self.values.iter().copied(), count)
    }

    /// Return the contours of the finite part of the landscape at `levels`.
    ///
    /// These are the level lines; [`LandscapeGrid::background`] adds the filled bands of the
    /// progress views. Inputs: finite, distinct levels (at most 64) and the work limits of [`contours_2d`]. Output: the segments of [`contours_2d`] in the
    /// coordinates `x` (across) and `y` (up). Every cell with an unavailable corner is omitted and
    /// recorded in `omitted_cells`. Repeated nodes are merged first: the repeated rows or columns
    /// hold the same designs, so the first of them stays. An axis with fewer than two distinct
    /// nodes (a fixed coordinate) has no area and gives empty data.
    ///
    /// # Errors
    ///
    /// The errors of [`LandscapeGrid::from_values`] (the fields are public) and of [`contours_2d`].
    pub fn contours(&self, levels: &[f64], limits: &FieldLimits) -> Result<ContourData> {
        self.check()?;
        match self.distinct_nodes() {
            Some((x, y, values)) => contours_2d(&x, &y, values.view(), levels, limits),
            // No area: check the levels and limits all the same, on an empty grid.
            None => contours_2d(&[], &[], Array2::zeros((0, 0)).view(), levels, limits),
        }
    }

    /// Return the objective background of the progress views at `levels`: filled bands and the
    /// level lines of [`LandscapeGrid::contours`].
    ///
    /// Inputs: finite, distinct levels (at most 64; for example [`LandscapeGrid::quantile_levels`])
    /// and the work limits of [`contours_2d`]. The bands lie between the finite minimum, the
    /// levels inside the finite range, and the finite maximum; see [`ObjectiveBackground`].
    ///
    /// # Errors
    ///
    /// The errors of [`LandscapeGrid::contours`].
    pub fn background(&self, levels: &[f64], limits: &FieldLimits) -> Result<ObjectiveBackground> {
        let lines = self.contours(levels, limits)?;
        let (x, y, values) = self
            .distinct_nodes()
            .unwrap_or_else(|| (Vec::new(), Vec::new(), Array2::zeros((0, 0))));
        // A grid without area, or without a finite value, has no edges.
        let edges = crate::frame::data_range(values.iter().copied()).map_or_else(
            Vec::new,
            |(low, high)| {
                let mut edges: Vec<f64> = std::iter::once(low)
                    .chain(levels.iter().copied().filter(|&v| low < v && v < high))
                    .chain([high])
                    .collect();
                edges.sort_by(f64::total_cmp);
                edges.dedup();
                edges
            },
        );
        Ok(ObjectiveBackground {
            pair: [self.first, self.second],
            x,
            y,
            values,
            edges,
            lines,
        })
    }

    /// Return the nodes and values with repeated nodes merged (the first of each run stays), or
    /// `None` when an axis has fewer than two distinct nodes and so no area.
    fn distinct_nodes(&self) -> Option<(Vec<f64>, Vec<f64>, Array2<f64>)> {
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
            return None;
        }
        let x: Vec<f64> = columns.iter().map(|&i| self.x[i]).collect();
        let y: Vec<f64> = rows.iter().map(|&j| self.y[j]).collect();
        let values = self.values.select(Axis(0), &rows).select(Axis(1), &columns);
        Some((x, y, values))
    }

    /// Lend the grid to the point-result dashboard [`crate::point_optimization_results_svg`]
    /// without a copy: `x`, `y`, and `values` as the landscape objective, and no residual matrix.
    ///
    /// A prepared grid serves several figures without a second evaluation. Push residual matrices
    /// of the same grid into `inequality` and `equality` when the dashboard draws constraints. The
    /// dashboard draws coordinate 0 across and coordinate 1 up, so pass a grid with
    /// `(first, second) == (0, 1)`; build it with `objective_landscape(.., 0, 1, ..)`. This method
    /// cannot know the later use, so it cannot reject another orientation. The dashboard requires
    /// strictly increasing nodes: a grid whose nodes repeat after clipping to a bound (a fixed
    /// coordinate, or a constant history next to a bound without design-space limits) fails its
    /// node check; [`LandscapeGrid::contours`] merges such nodes instead.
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

/// Objective background of a progress panel: grey filled bands of a sampled objective, under its
/// level lines. Build it with [`LandscapeGrid::background`].
///
/// The bands fill the piecewise-linear interpolant of the level lines ([`contours_2d`]): each
/// grid cell splits along its lower-left/upper-right diagonal, and a band boundary is the level
/// line itself, not a staircase of cell edges. The band edges are the finite minimum, the levels
/// inside the finite range, and the finite maximum, so every cell with finite corners is filled.
/// Band `b` of `B` takes the light-to-slate field color `b / max(B - 1, 1)`: lighter is lower. A
/// cell with an unavailable corner (`+inf`) is left unfilled and hatched, as the lines leave it
/// out. Each band takes the next shade, whatever its value step, so quantile levels give an even
/// shading.
#[derive(Clone, Debug)]
pub struct ObjectiveBackground {
    /// Zero-based `[across, up]` design coordinates: `first` and `second` of the grid.
    pair: [usize; 2],
    /// Distinct nodes across.
    x: Vec<f64>,
    /// Distinct nodes up.
    y: Vec<f64>,
    /// Values at the distinct nodes, shape `(y.len(), x.len())`.
    values: Array2<f64>,
    /// Band edges, increasing: the finite minimum, the inner levels, and the finite maximum.
    edges: Vec<f64>,
    /// Level lines and omitted cells.
    lines: ContourData,
}

impl ObjectiveBackground {
    /// Return the zero-based `[across, up]` design coordinates of the background.
    pub fn pair(&self) -> [usize; 2] {
        self.pair
    }

    /// Return the level lines and the omitted cells (cells with an unavailable corner).
    pub fn lines(&self) -> &ContourData {
        &self.lines
    }

    /// Return the band edges: the finite minimum, the levels inside the finite range, and the
    /// finite maximum, increasing. A constant field has one edge and no band; a grid with a fixed
    /// coordinate (no area) has no edge.
    pub fn band_edges(&self) -> &[f64] {
        &self.edges
    }

    /// Draw the bands, the hatch of the omitted cells, the grid lines of the frame, and the level
    /// lines into `canvas`, in this order: the grid stays visible above opaque bands, as in a
    /// Matplotlib axes. `opacity` scales the band fill: 1 for a panel of one path, 0.5 for a panel
    /// of many small markers. Backgrounds are references, not records, so they add no count.
    pub(crate) fn draw(&self, canvas: &mut crate::frame::Canvas, opacity: f64) {
        let mut svg = std::mem::take(&mut canvas.svg);
        self.draw_into(&mut svg, canvas, opacity);
        canvas.svg = svg;
    }

    /// Return whether a level line meets the window `x` by `y` (inclusive ranges in the
    /// `[across, up]` coordinates), so the window shows two or more bands. A level segment can
    /// cross the window with both ends outside it, so the test clips each segment to the window
    /// (Liang-Barsky clipping), not only its ends.
    pub(crate) fn level_inside(&self, x: (f64, f64), y: (f64, f64)) -> bool {
        self.lines
            .segments
            .iter()
            .any(|segment| segment_meets_window(segment.points, x, y))
    }

    /// Draw as [`ObjectiveBackground::draw`] does, into `svg`, with the coordinates of `canvas`.
    pub(crate) fn draw_into(&self, svg: &mut String, canvas: &crate::frame::Canvas, opacity: f64) {
        let bands = self.edges.len().saturating_sub(1);
        if bands > 0 && self.x.len() > 1 {
            // A cell whose four corners lie in one band is part of a rectangle run; the other
            // cells give the band pieces of their two triangles.
            let values = self.values.view();
            let band_of = |value: f64| {
                self.edges[1..bands]
                    .iter()
                    .take_while(|&&edge| edge <= value)
                    .count()
            };
            let (rows, columns) = values.dim();
            let whole = Array2::from_shape_fn((rows - 1, columns - 1), |(j, i)| {
                let corners = [
                    values[[j, i]],
                    values[[j, i + 1]],
                    values[[j + 1, i + 1]],
                    values[[j + 1, i]],
                ];
                if corners.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                let low = corners.iter().copied().fold(f64::INFINITY, f64::min);
                let high = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // A corner on an inner edge belongs to the band above it, as in `band_of`; a
                // cell from that edge up stays whole.
                (band_of(low) == band_of(high)).then(|| band_of(low))
            });
            for band in 0..bands {
                let mut cells = crate::point_results::cell_runs(
                    canvas,
                    &self.x,
                    &self.y,
                    |i, j| whole[[j, i]] == Some(band),
                    0.0,
                );
                self.band_pieces(&mut cells, canvas, band, &whole);
                if cells.is_empty() {
                    continue;
                }
                let fraction = if bands > 1 {
                    band as f64 / (bands - 1) as f64
                } else {
                    0.0
                };
                write!(
                    svg,
                    "<path class=\"objective-band\" d=\"{cells}\" fill=\"{}\" fill-opacity=\"{opacity}\" stroke=\"none\"/>",
                    crate::style::hex(crate::frame::ColorMap::Field.color(fraction))
                )
                .unwrap();
            }
        }
        canvas.draw_grid_into(svg);
        crate::progress::draw_contour_lines(svg, canvas, &self.lines);
    }

    /// Append to `path` the part of band `band` in each finite cell that `whole` does not assign
    /// to one band. Each such cell is split along its lower-left/upper-right diagonal, and each
    /// triangle is clipped to the band edges by linear interpolation: the rule of
    /// [`contours_2d`], so the band boundaries are the level lines. Each piece winds as the runs
    /// of [`crate::point_results::cell_runs`], so the subpaths of one path abut without a seam.
    fn band_pieces(
        &self,
        path: &mut String,
        canvas: &crate::frame::Canvas,
        band: usize,
        whole: &Array2<Option<usize>>,
    ) {
        let last = self.edges.len() - 2;
        // Keep the side of `level` above it (`above`) or below it, with the crossing points.
        let clip = |polygon: &[([f64; 2], f64)], level: f64, above: bool| {
            let keep = |v: f64| if above { v >= level } else { v <= level };
            let mut kept = Vec::with_capacity(polygon.len() + 2);
            for (k, &(p, v)) in polygon.iter().enumerate() {
                let (q, w) = polygon[(k + 1) % polygon.len()];
                if keep(v) {
                    kept.push((p, v));
                }
                if keep(v) != keep(w) {
                    // Finite corners and a level inside their range give a finite point.
                    if let Ok(point) = crate::field::interpolate(p, q, v, w, level) {
                        kept.push((point, level));
                    }
                }
            }
            kept
        };
        let values = self.values.view();
        for ((j, i), cell) in whole.indexed_iter() {
            if cell.is_some() {
                continue;
            }
            let corners = [
                ([self.x[i], self.y[j]], values[[j, i]]),
                ([self.x[i + 1], self.y[j]], values[[j, i + 1]]),
                ([self.x[i + 1], self.y[j + 1]], values[[j + 1, i + 1]]),
                ([self.x[i], self.y[j + 1]], values[[j + 1, i]]),
            ];
            if corners.iter().any(|(_, v)| !v.is_finite()) {
                continue;
            }
            for triangle in [[0, 1, 2], [0, 2, 3]] {
                let mut piece: Vec<([f64; 2], f64)> = triangle.map(|k| corners[k]).to_vec();
                if band > 0 {
                    piece = clip(&piece, self.edges[band], true);
                }
                if band < last && piece.len() >= 3 {
                    piece = clip(&piece, self.edges[band + 1], false);
                }
                if piece.len() < 3 {
                    continue;
                }
                // Reversed: clockwise in data coordinates, as the rectangle runs.
                for (k, (p, _)) in piece.iter().rev().enumerate() {
                    let (x, y) = canvas.point(p[0], p[1]);
                    write!(path, "{}{x:.2},{y:.2}", if k == 0 { "M" } else { "L" }).unwrap();
                }
                path.push('Z');
            }
        }
    }
}

/// Check the value rules of an objective landscape: no NaN, no `-inf`, and at least one finite
/// value; `+inf` marks an unavailable value.
///
/// Errors (`InvalidInput`): a NaN or `-inf` value (checked first), and no finite value.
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
/// The cap rejects runaway work before any call. Call this function once per view, before any
/// objective or constraint grid is evaluated, so a mistyped resolution such as 10000 fails before
/// any work. [`objective_landscape`] calls it with one grid.
///
/// Inputs: `pair_count`, the number of distinct grids that the view evaluates (one per shown
/// coordinate pair), and the options. Output: the needed grid points `pair_count × resolution²`;
/// 0 for `pair_count = 0`, without a resolution check.
///
/// # Errors
///
/// `InvalidInput`, checked in this order, for the errors of [`LandscapeOptions::validate`]; for at
/// least one grid, a resolution below two; a point count that exceeds `usize`; and more points than
/// `options.max_evaluations`. The last message advises a lower resolution, fewer pairs (for several
/// grids), or a higher limit.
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
/// gives one range.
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
/// A landscape is the plotted scalar on a two-dimensional slice of the design space. The other
/// coordinates stay at the fixed design, so the slice is not the landscape that a later design
/// sees in its own neighborhood. Each grid point is one design row, so a grid costs `resolution²`
/// evaluations, outside the counts and the budget of the solver run. [`check_landscape_budget`]
/// rejects a grid above the cap before the first call. A batch limit bounds the rows of one call;
/// it changes no value. The result serves several figures: see [`LandscapeGrid::contours`] and
/// [`LandscapeGrid::data`].
///
/// Inputs:
/// - `fixed_design`: a finite design; every coordinate other than `first` and `second` keeps its
///   value, for example the initial design of the run.
/// - `first`, `second`: distinct zero-based coordinates below the dimension, along `x` and `y`.
///   The dashboard needs `(0, 1)`.
/// - `x_limits`, `y_limits`: finite limits `(low, high)` with `low < high` and a finite span
///   `high - low` (at most about `1.8e308`), such as the output of [`crate::design_limits`]. Pass
///   `design_limits(lower[first], upper[first], path column, use_design_space_limits)` and the
///   same for `second` to frame the path of a run. Limits such as `(-1e308, 1e308)` are finite,
///   but their span overflows, so the node formula has no finite value.
/// - `lower`, `upper`: the bounds, one per coordinate, `lower <= upper`, no NaN.
/// - `options`: resolution, cap, and batch size.
/// - `objective`: a closure that returns one value per row of its design matrix (one design per
///   row). A closure error propagates unchanged.
///
/// Output: a [`LandscapeGrid`] with the nodes `clip(linspace(limits, resolution), lower, upper)`
/// of each coordinate (clipping can repeat a node) and the raw values, `+inf` kept. Row
/// `r × resolution + c` of the evaluated designs is `(x[c], y[r])`. Rows go to the closure in
/// consecutive batches of at most `options.batch_size` rows, in row order.
///
/// # Errors
///
/// `InvalidInput`, checked in this order, all before the first call:
/// - `first` and `second` equal, or not below the dimension;
/// - bounds of another length, bounds with NaN or `lower > upper`, or a nonfinite design
///   coordinate;
/// - limits that are not finite and increasing, or whose span overflows;
/// - the errors of [`check_landscape_budget`] with one grid;
/// - a design matrix that exceeds the memory of the platform.
///
/// After the calls: a callback that returns another number of values than rows, and the value
/// rules of [`LandscapeGrid::from_values`].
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

/// Return whether the segment from `a` to `b` has a point inside the window `x` by `y`
/// (inclusive ranges), by Liang-Barsky clipping: the segment `a + t (b - a)`, `t` in `[0, 1]`,
/// keeps the parameter interval inside each of the four half-planes of the window.
fn segment_meets_window([a, b]: [[f64; 2]; 2], x: (f64, f64), y: (f64, f64)) -> bool {
    let delta = [b[0] - a[0], b[1] - a[1]];
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    // Each pair is (p, q) of one half-plane `p t <= q`.
    for (p, q) in [
        (-delta[0], a[0] - x.0),
        (delta[0], x.1 - a[0]),
        (-delta[1], a[1] - y.0),
        (delta[1], y.1 - a[1]),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else if p < 0.0 {
            enter = enter.max(q / p);
        } else {
            leave = leave.min(q / p);
        }
    }
    enter <= leave
}

#[cfg(test)]
mod tests {
    use super::segment_meets_window;

    /// A level segment that crosses the window with both ends outside it meets the window.
    #[test]
    fn crossing_segment_meets_the_window() {
        let window = ((0.45, 0.55), (0.6, 0.9));
        assert!(segment_meets_window([[0.5, 0.5], [0.5, 1.0]], window.0, window.1));
        assert!(segment_meets_window([[0.0, 0.0], [1.0, 1.5]], window.0, window.1));
        assert!(!segment_meets_window([[0.0, 0.0], [1.0, 0.5]], window.0, window.1));
        assert!(!segment_meets_window([[0.6, 0.0], [0.6, 1.0]], window.0, window.1));
    }
}
