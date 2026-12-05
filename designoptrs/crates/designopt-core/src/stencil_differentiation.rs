//! Finite-difference derivatives with caller-selected stencils, planned before any model call.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, HashMap};

use ndarray::{Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, Axis, Slice, array};
use serde::{Deserialize, Serialize};

use crate::{
    DerivativeOrder, DesignOptError, FunctionEvaluation, Result, finite_differences_coefficients,
    finite_differences_coefficients_with_diagnostics,
};

/// Base step, before the optional scaling by the coordinate magnitude.
///
/// An inferred step is `eps^(1/m)`, with `eps = f64::EPSILON`. For a stencil of `n` points, `m` is `n`, or
/// `n + 1` when the moment of power `n` of the derivative weights cancels. A Jacobian uses the first-derivative
/// weights and a Hessian the second-derivative weights. For the derivative order `d`, the truncation error is
/// proportional to `h^(m-d)` and the rounding error to `eps/h^d`, so this step balances the two. For the central
/// stencil `[-1, 0, 1]`, it is `eps^(1/3)` for a Jacobian and `eps^(1/4)` for a Hessian.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StencilStepSize {
    /// Infer the step for a Jacobian, and use `1e-4` for a Hessian.
    #[default]
    Default,
    /// Infer the step for both derivative orders.
    Automatic,
    /// One positive finite step that broadcasts, or one per coordinate.
    Fixed(Array1<f64>),
}

/// Options for [`differentiate_stencil`] and [`StencilDifferentiationPlan::new`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StencilDifferentiationOptions {
    /// Distinct finite integer offsets of the requested stencil. Default: `[-1, 0, 1]`.
    pub relative_points: Array1<f64>,
    /// Base step. Default: [`StencilStepSize::Default`].
    pub step_size: StencilStepSize,
    /// Multiply the base step by `max(abs(x), typical_x)`. Default: `true`.
    /// Relative steps stay representable at large coordinates, but can increase the truncation error
    /// when the curvature does not scale with the coordinate.
    pub use_relative_step_size: bool,
    /// Typical coordinate magnitudes: one positive finite value that broadcasts, or one per coordinate.
    /// `None` means one in every coordinate. Default: `None`.
    pub typical_x: Option<Array1<f64>>,
    /// Lower bounds: one value that broadcasts, or one per coordinate. Infinite values are valid; NaN is not.
    /// `None` means negative infinity. Default: `None`.
    pub lower_bound: Option<Array1<f64>>,
    /// Upper bounds: one value that broadcasts, or one per coordinate. Infinite values are valid; NaN is not.
    /// `None` means positive infinity. Equal bounds fix a coordinate. Default: `None`.
    pub upper_bound: Option<Array1<f64>>,
    /// Keep the evaluated rows, the responses, and the call metadata in the result. Default: `true`.
    pub retain_evaluation_trace: bool,
    /// Cap on the rows that one evaluation sends to the model, in all its calls together. Default: `None`.
    ///
    /// `None` means no cap. `Some(0)` is valid and admits only a plan without rows.
    /// The plan compares its rows with the cap before any model call, so an excess returns
    /// [`DesignOptError::InvalidInput`] and no row is evaluated. A base row that `base_value` replaces does not count.
    pub max_evaluations: Option<usize>,
    /// Largest number of rows in one model call. `None` sends all rows in one call. Default: `None`.
    ///
    /// `Some(k)` with `k >= 1` cuts the rows in plan order into consecutive calls of at most `k`
    /// rows. Rows of different samples can share one call. `Some(0)` is invalid. For a model that
    /// treats its rows independently the derivative does not depend on `k`; a model whose batch
    /// arithmetic differs at rounding level gives other last bits. More calls cost more call overhead.
    /// Neither this option nor `base_value` changes the derivative of such a model, because the
    /// derivative is a weighted sum of the responses of the listed rows. They change only the model work.
    pub evaluation_batch_size: Option<usize>,
    /// Known finite model rows at the single design sample, one row per output group, in group order.
    ///
    /// `None` evaluates the base row when a stencil needs it. Default: `None`. The value requires exactly
    /// one design sample. It saves one row only when a fitted stencil has a nonzero weight at offset
    /// zero: the forward stencil `[0, 1]`, a one-sided stencil at a bound, or the default Hessian
    /// stencil `[-1, 0, 1]`, whose second-derivative weight at zero is -2. The central gradient
    /// `[-1, 0, 1]` gives offset zero no weight, so the value is then only checked. Each row must have
    /// the width of its output group, also when the base row is not listed. The value must come from
    /// the same model at the same sample; the plan cannot verify this.
    pub base_value: Option<Vec<Array1<f64>>>,
}

impl Default for StencilDifferentiationOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            relative_points: array![-1.0, 0.0, 1.0],
            step_size: StencilStepSize::Default,
            use_relative_step_size: true,
            typical_x: None,
            lower_bound: None,
            upper_bound: None,
            retain_evaluation_trace: true,
            max_evaluations: None,
            evaluation_batch_size: None,
            base_value: None,
        }
    }
}

/// Applied nodes and weights of one free coordinate of one sample.
#[derive(Debug, Clone, Serialize)]
pub struct FittedCoordinateStencil {
    /// Applied fitted offsets. Offset zero comes first when its first or second weight is nonzero.
    pub relative_points: Array1<f64>,
    /// Finite physical nodes aligned with the offsets.
    pub nodes: Array1<f64>,
    /// Unit-step first-derivative weights aligned with the nodes.
    pub first_coefficients: Array1<f64>,
    /// Unit-step second-derivative weights, or None for a Jacobian plan.
    pub second_coefficients: Option<Array1<f64>>,
    /// Fitted physical step, positive and finite. Bounds can reduce the requested step.
    pub step_size: f64,
    /// Global planned-row indices aligned with the nodes. Shared base rows occur only once.
    pub evaluation_rows: Vec<usize>,
    /// Reciprocal two-norm condition estimate of the raw moment matrix of this fitted stencil.
    pub reciprocal_condition: f64,
    /// Whether `reciprocal_condition` is below `1e-12`.
    pub ill_conditioned: bool,
}

/// Evaluation layout of one design sample, including its fixed coordinates.
///
/// Row indices are planned-row indices. They count a base row that `base_value` replaced, so that
/// row stays planned row 0 here even though `evaluation_points()` does not list it.
#[derive(Debug, Clone, Serialize)]
pub struct StencilSampleLayout {
    /// First planned-row index of the block of this sample.
    pub offset: usize,
    /// Planned number of rows in this block, a replaced base row included. It can be zero.
    pub size: usize,
    /// Planned-row index of the base row, shared by all coordinates, or None when no applied weight needs it.
    pub base_row: Option<usize>,
    /// Fitted stencil of each coordinate. None means equal bounds and exact zero derivatives.
    pub coordinates: Vec<Option<FittedCoordinateStencil>>,
}

/// Derivatives of one output group, with the evaluation trace when it is retained.
#[derive(Debug, Clone, Serialize)]
pub struct StencilDerivativeResult {
    /// First derivatives, shaped samples by outputs by design coordinates.
    pub jacobian: Array3<f64>,
    /// Second derivatives, shaped samples by outputs by two coordinate axes, or None.
    pub hessian: Option<Array4<f64>>,
    /// Rows sent to the model in call order, or shape (0, design_dimension) when trace retention
    /// is disabled. A base row that `base_value` replaced is not listed.
    pub evaluation_points: Array2<f64>,
    /// Row-aligned responses, or shape (0, output_width) when retention is disabled.
    ///
    /// Results of a [`StencilDifferentiationPlan`] hold finite responses only, because the plan rejects
    /// nonfinite ones. A result that another component assembles from its own sweep can keep raw
    /// nonfinite responses.
    pub function_values: Array2<f64>,
    /// Requested integer offsets before bound fitting or removal of exactly zero weights.
    pub relative_points: Array1<f64>,
    /// Requested physical steps, shaped samples by coordinates.
    /// The fitted steps are in [`StencilDifferentiationPlan::sample_layouts`].
    pub step_sizes: Array2<f64>,
    /// Minimum reciprocal condition of applied fitted stencils. One means no stencil was applied.
    pub reciprocal_condition: f64,
    /// `true` when any applied fitted stencil has reciprocal condition below `1e-12`.
    pub ill_conditioned: bool,
    /// Rows sent to the model over all calls of the evaluation, a nonnegative count.
    ///
    /// It excludes a base row that `base_value` replaced. It does not depend on trace retention:
    /// with the trace, it equals `evaluation_points.nrows()`. All groups of one evaluation share
    /// their rows, so they report the same count. `from_function_values` and `from_group_values`
    /// report the rows of their supplied values.
    pub evaluations: usize,
    /// Application metadata of each model or adapter call, in call order, a zero-row call included.
    ///
    /// Each entry is the `metadata` of the [`FunctionEvaluation`] that the call returned. An empty
    /// map is a call without metadata. The vector is empty when trace retention is disabled and for
    /// results assembled by `from_function_values` or `from_group_values`, which make no call.
    pub batch_metadata: Vec<BTreeMap<String, String>>,
}

/// A model that returns one or more response groups, one row per design row.
pub trait StencilFunction {
    /// Return at least one finite response matrix with one row per supplied design.
    /// Different groups can have different widths, including zero columns.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>>;

    /// Return the response groups and the application metadata of one call.
    ///
    /// The groups follow `evaluate`. The plan keeps `metadata` once per call in
    /// [`StencilDerivativeResult::batch_metadata`] when the trace is retained. The default calls
    /// `evaluate` and returns empty metadata.
    /// Override it to attach evidence such as a model version or a timing of the call.
    fn evaluate_with_metadata(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> Result<FunctionEvaluation> {
        Ok(FunctionEvaluation {
            values: self.evaluate(samples)?,
            metadata: BTreeMap::new(),
        })
    }
}

impl<F> StencilFunction for F
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Vec<Array2<f64>>>,
{
    /// Pass the complete matrix to the closure and return its response groups.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>> {
        self(samples)
    }
}

/// A wrapper around each model call of a stencil evaluation.
///
/// The plan calls the adapter once per call: once with all rows by default, or once per
/// consecutive chunk of at most `evaluation_batch_size` rows.
pub trait StencilEvaluationAdapter {
    /// Return the same groups as [`StencilFunction::evaluate`].
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>>;

    /// Return the response groups and the application metadata of one adapter call.
    ///
    /// The groups follow `evaluate`. The plan keeps `metadata` once per call when the trace is
    /// retained. The default calls `evaluate` and returns empty metadata.
    fn evaluate_with_metadata(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<FunctionEvaluation> {
        Ok(FunctionEvaluation {
            values: self.evaluate(model, samples)?,
            metadata: BTreeMap::new(),
        })
    }
}

impl<F> StencilEvaluationAdapter for F
where
    F: for<'a> FnMut(&mut dyn StencilFunction, ArrayView2<'a, f64>) -> Result<Vec<Array2<f64>>>,
{
    /// Pass the model and the point matrix to the closure.
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>> {
        self(model, samples)
    }
}

/// Applied mixed-derivative products and their global response rows for one coordinate pair.
#[derive(Debug, Clone, Serialize)]
struct MixedStencilRows {
    first: usize,
    second: usize,
    weights: Array1<f64>,
    evaluation_rows: Vec<usize>,
}

/// A validated plan with one fitted stencil per sample coordinate and the list of rows to evaluate.
#[derive(Debug, Clone, Serialize)]
pub struct StencilDifferentiationPlan {
    /// Rows to evaluate: the planned rows without planned row 0 when the known base value replaced it.
    points: Array2<f64>,
    /// True when `base_value` replaced planned row 0, the base row of the single sample.
    replaces_base: bool,
    /// Validated known base rows, one per output group, or None.
    base_rows: Option<Vec<Array1<f64>>>,
    /// Largest number of rows in one model call, or None for one call.
    batch_size: Option<usize>,
    steps: Array2<f64>,
    relative: Array1<f64>,
    layouts: Vec<StencilSampleLayout>,
    mixed: Vec<Vec<MixedStencilRows>>,
    order: DerivativeOrder,
    retain_trace: bool,
    reciprocal_condition: f64,
    ill_conditioned: bool,
}

impl StencilDifferentiationPlan {
    /// Fit every stencil and list every row to evaluate, before any model call.
    ///
    /// `samples` holds one design per row. Empty sample or coordinate axes are valid.
    /// Each stencil is fitted inside its bounds: it shifts toward the side with more room (ties choose
    /// the upper side), then its step shrinks until all nodes fit. Nodes must stay finite and distinct,
    /// and the offset `(node - x) / step` of each rounded node may differ from its fitted offset by at most
    /// `1e-6 * abs(offset)` or 32 floating-point spacings of the largest offset, whichever is larger.
    /// The applied weights must reproduce the polynomial moments within a relative residual of `1e-6`.
    /// Fixed coordinates apply no stencil. Each sample lists an optional base row, then the axial rows,
    /// then the mixed rows. Every nonzero first or second weight is kept; mixed products use only
    /// nonzero first weights.
    ///
    /// With `base_value`, the base row of the single sample is planned row 0, and the known value
    /// replaces it when a fitted stencil uses offset zero. [`Self::evaluation_points`] then omits it, and
    /// [`Self::replaces_base_row`] returns `true`. For example, the forward gradient `[0, 1]` of
    /// `f(x) = x0^2 + x1^2 + x2^2 + x0*x1` at `(1, 2, 3)` evaluates 3 rows instead of 4, and the default
    /// Hessian evaluates 18 rows instead of 19. The central gradient lists no base row and saves nothing.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] when `evaluation_batch_size` is `Some(0)`; when `base_value` is given
    ///   without exactly one sample, without a row, or with a value that is not finite; when a sample is not
    ///   finite; when the offsets are empty, not distinct, or not finite integers; when a bound, step, or
    ///   typical magnitude has a wrong length or an invalid value; when the bounds are not ordered or do not
    ///   contain every sample; when a row count overflows; or when the rows exceed `max_evaluations`. The last
    ///   error has the message
    ///   "finite-difference stencil needs {rows} evaluation rows, more than max_evaluations={max}".
    /// - [`DesignOptError::Numerical`] when a step is not positive and finite, or when a stencil
    ///   cannot be fitted within the node and moment tolerances.
    pub fn new(
        samples: ArrayView2<'_, f64>,
        order: DerivativeOrder,
        options: &StencilDifferentiationOptions,
    ) -> Result<Self> {
        if options.evaluation_batch_size == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "evaluation_batch_size must be positive when supplied".into(),
            ));
        }
        if let Some(rows) = &options.base_value {
            if samples.nrows() != 1 {
                return Err(DesignOptError::InvalidInput(
                    "base_value requires exactly one design sample".into(),
                ));
            }
            if rows.is_empty() {
                return Err(DesignOptError::InvalidInput(
                    "base_value must hold one row per output group".into(),
                ));
            }
            if rows.iter().flatten().any(|value| !value.is_finite()) {
                return Err(DesignOptError::InvalidInput(
                    "base_value must be finite".into(),
                ));
            }
        }
        let relative = &options.relative_points;
        if samples.iter().any(|value| !value.is_finite())
            || relative.is_empty()
            || relative
                .iter()
                .any(|value| !value.is_finite() || value.fract() != 0.0)
            || (0..relative.len())
                .any(|i| (i + 1..relative.len()).any(|j| relative[i] == relative[j]))
        {
            return Err(DesignOptError::InvalidInput(
                "stencil differentiation requires finite samples and distinct finite integer relative_points".into(),
            ));
        }
        let dimension = samples.ncols();
        let lower = coordinate_values(
            options.lower_bound.as_ref(),
            dimension,
            f64::NEG_INFINITY,
            "lower_bound",
        )?;
        let upper = coordinate_values(
            options.upper_bound.as_ref(),
            dimension,
            f64::INFINITY,
            "upper_bound",
        )?;
        let steps = physical_steps(
            samples,
            relative.view(),
            order,
            options,
            lower.view(),
            upper.view(),
        )?;
        if (0..dimension).any(|i| lower[i] > upper[i])
            || samples
                .indexed_iter()
                .any(|((_, i), &x)| x < lower[i] || x > upper[i])
        {
            return Err(DesignOptError::InvalidInput(
                "ordered lower_bound and upper_bound must contain every design sample".into(),
            ));
        }

        let mut cache = HashMap::<Vec<u64>, CachedWeights>::new();
        // Reused fitting buffers; a cache hit then allocates only the arrays of the returned stencil.
        let mut scratch = FitScratch::default();
        let mut layouts = Vec::with_capacity(samples.nrows());
        let mut total_rows = 0usize;
        let mut reciprocal_condition = 1.0_f64;
        let mut ill_conditioned = false;
        // Fit and validate every coordinate before creating any model work.
        for (sample_index, sample) in samples.rows().into_iter().enumerate() {
            let mut coordinates = Vec::with_capacity(dimension);
            for coordinate in 0..dimension {
                let fitted = fit_stencil(
                    sample[coordinate],
                    lower[coordinate],
                    upper[coordinate],
                    relative.view(),
                    steps[(sample_index, coordinate)],
                    order,
                    &mut cache,
                    &mut scratch,
                    sample_index,
                    coordinate,
                )?;
                if let Some(stencil) = &fitted {
                    reciprocal_condition = reciprocal_condition.min(stencil.reciprocal_condition);
                    ill_conditioned |= stencil.ill_conditioned;
                }
                coordinates.push(fitted);
            }
            let uses_base = coordinates
                .iter()
                .flatten()
                .any(|stencil| stencil.relative_points[0] == 0.0);
            let mut size = usize::from(uses_base);
            for stencil in coordinates.iter().flatten() {
                size = size
                    .checked_add(
                        stencil.nodes.len() - usize::from(stencil.relative_points[0] == 0.0),
                    )
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput("axial stencil row count overflowed".into())
                    })?;
            }
            if order == DerivativeOrder::Hessian {
                for first in 0..dimension {
                    for second in first + 1..dimension {
                        if let (Some(a), Some(b)) = (&coordinates[first], &coordinates[second]) {
                            let count_a = mixed_perturbations(a);
                            let count_b = mixed_perturbations(b);
                            size = count_a
                                .checked_mul(count_b)
                                .and_then(|n| size.checked_add(n))
                                .ok_or_else(|| {
                                    DesignOptError::InvalidInput(
                                        "mixed stencil row count overflowed".into(),
                                    )
                                })?;
                        }
                    }
                }
            }
            let offset = total_rows;
            total_rows = total_rows.checked_add(size).ok_or_else(|| {
                DesignOptError::InvalidInput("stencil evaluation count overflowed".into())
            })?;
            layouts.push(StencilSampleLayout {
                offset,
                size,
                base_row: uses_base.then_some(offset),
                coordinates,
            });
        }
        checked_shape(&[total_rows, dimension])?;
        let mut points = Array2::zeros((total_rows, dimension));
        let mut mixed = Vec::with_capacity(layouts.len());
        for (sample_index, layout) in layouts.iter_mut().enumerate() {
            let sample = samples.row(sample_index);
            let mut cursor = layout.offset;
            if let Some(base_row) = layout.base_row {
                points.row_mut(base_row).assign(&sample);
                cursor += 1;
            }
            // Store each axial node once and retain its global response-row index.
            for (coordinate, stencil) in layout.coordinates.iter_mut().enumerate() {
                let Some(stencil) = stencil else { continue };
                for node in 0..stencil.nodes.len() {
                    let row = if stencil.relative_points[node] == 0.0 {
                        layout
                            .base_row
                            .expect("a used zero offset has one shared base row")
                    } else {
                        let row = cursor;
                        points.row_mut(row).assign(&sample);
                        points[(row, coordinate)] = stencil.nodes[node];
                        cursor += 1;
                        row
                    };
                    stencil.evaluation_rows.push(row);
                }
            }
            let mut pairs = Vec::new();
            if order == DerivativeOrder::Hessian {
                for first in 0..dimension {
                    for second in first + 1..dimension {
                        let (Some(a), Some(b)) =
                            (&layout.coordinates[first], &layout.coordinates[second])
                        else {
                            continue;
                        };
                        let mut weights = Vec::new();
                        let mut evaluation_rows = Vec::new();
                        // Zero first weights contribute no mixed rows, even if second weights use their axial nodes.
                        for i in 0..a.nodes.len() {
                            if a.first_coefficients[i] == 0.0 {
                                continue;
                            }
                            for j in 0..b.nodes.len() {
                                if b.first_coefficients[j] == 0.0 {
                                    continue;
                                }
                                let row = if a.relative_points[i] == 0.0 {
                                    b.evaluation_rows[j]
                                } else if b.relative_points[j] == 0.0 {
                                    a.evaluation_rows[i]
                                } else {
                                    let row = cursor;
                                    points.row_mut(row).assign(&sample);
                                    points[(row, first)] = a.nodes[i];
                                    points[(row, second)] = b.nodes[j];
                                    cursor += 1;
                                    row
                                };
                                weights.push(a.first_coefficients[i] * b.first_coefficients[j]);
                                evaluation_rows.push(row);
                            }
                        }
                        pairs.push(MixedStencilRows {
                            first,
                            second,
                            weights: Array1::from_vec(weights),
                            evaluation_rows,
                        });
                    }
                }
            }
            debug_assert_eq!(cursor, layout.offset + layout.size);
            mixed.push(pairs);
        }
        // A known base value replaces planned row 0, the base row of the single sample.
        let replaces_base = options.base_value.is_some()
            && layouts
                .first()
                .is_some_and(|layout| layout.base_row == Some(0));
        if replaces_base {
            points = points.slice_axis(Axis(0), Slice::from(1..)).to_owned();
        }
        if let Some(limit) = options.max_evaluations
            && points.nrows() > limit
        {
            return Err(DesignOptError::InvalidInput(format!(
                "finite-difference stencil needs {} evaluation rows, more than max_evaluations={limit}",
                points.nrows()
            )));
        }
        Ok(Self {
            points,
            replaces_base,
            base_rows: options.base_value.clone(),
            batch_size: options.evaluation_batch_size,
            steps,
            relative: relative.clone(),
            layouts,
            mixed,
            order,
            retain_trace: options.retain_evaluation_trace,
            reciprocal_condition,
            ill_conditioned,
        })
    }

    /// Return the finite rows to evaluate, ordered by sample, axial coordinate, and mixed pair.
    ///
    /// When the known base value replaced the base row (`replaces_base_row()`), planned row 0 is
    /// not listed, so row `r` here is planned row `r + 1` of `sample_layouts()`.
    pub fn evaluation_points(&self) -> &Array2<f64> {
        &self.points
    }

    /// Report whether the known `base_value` replaced planned row 0, the base row of the sample.
    pub fn replaces_base_row(&self) -> bool {
        self.replaces_base
    }

    /// Return the requested physical steps, shaped samples by coordinates, before the fit to the bounds.
    pub fn step_sizes(&self) -> &Array2<f64> {
        &self.steps
    }

    /// Return the requested integer offsets, before fitting and before the removal of exactly zero weights.
    pub fn relative_points(&self) -> &Array1<f64> {
        &self.relative
    }

    /// Return the layout of each sample: its planned rows and its fitted coordinate stencils.
    /// Fixed coordinates are `None`. Planned-row indices count a replaced base row, which stays planned row 0.
    pub fn sample_layouts(&self) -> &[StencilSampleLayout] {
        &self.layouts
    }

    /// Return the smallest reciprocal condition of an applied stencil, or one when no stencil is applied.
    pub fn reciprocal_condition(&self) -> f64 {
        self.reciprocal_condition
    }

    /// Return whether any applied fitted stencil has reciprocal condition below `1e-12`.
    pub fn is_ill_conditioned(&self) -> bool {
        self.ill_conditioned
    }

    /// Assemble the derivatives of one response group from stored model rows.
    ///
    /// `values` has one row per row of [`Self::evaluation_points`] and any width, including zero.
    /// Fixed coordinates give exact zeros. The weighted sum subtracts one stencil response first, and
    /// each derivative order divides once by its step; no product such as `h * h` is formed. Mixed
    /// derivatives divide by the smaller step first, so an intermediate value cannot underflow silently.
    /// With `base_value`, its only row is inserted as planned row 0 when the plan replaced that row.
    /// The result reports `evaluations = values.nrows()` and an empty `batch_metadata`.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::Evaluation`] when the row count differs or a response is not finite.
    /// - [`DesignOptError::InvalidInput`] when the plan has two or more base rows (use [`Self::from_group_values`]
    ///   or [`Self::evaluate`]), or when the base row width differs from the response width, also when the
    ///   base row is not listed.
    /// - [`DesignOptError::Numerical`] when a derivative is not finite. The message names the sample,
    ///   the output, and the coordinates.
    pub fn from_function_values(
        &self,
        values: ArrayView2<'_, f64>,
    ) -> Result<StencilDerivativeResult> {
        match &self.base_rows {
            Some(rows) if rows.len() > 1 => Err(DesignOptError::InvalidInput(
                "several base rows need from_group_values or evaluate".into(),
            )),
            Some(_) => self.from_group_values(0, values),
            None => self.assemble(values, None, Vec::new()),
        }
    }

    /// Assemble the derivatives of output group `group` with its known `base_value` row.
    ///
    /// `group` is the zero-based output group that selects the row `base_value[group]`, and `values` has one
    /// row per row of [`Self::evaluation_points`]. The known row is used as [`Self::from_function_values`]
    /// uses the only row. A plan without `base_value` has no row to select; use
    /// [`Self::from_function_values`] for it.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::from_function_values`], except the one for several base rows, and
    /// [`DesignOptError::InvalidInput`] when the plan has no `base_value` or `group` has no known base row.
    pub fn from_group_values(
        &self,
        group: usize,
        values: ArrayView2<'_, f64>,
    ) -> Result<StencilDerivativeResult> {
        let rows = self.base_rows.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput(
                "from_group_values selects a base_value row; without base_value use from_function_values"
                    .into(),
            )
        })?;
        let known = rows.get(group).ok_or_else(|| {
            DesignOptError::InvalidInput(
                "base_value must have one value per column of each output group".into(),
            )
        })?;
        self.assemble(values, Some(known), Vec::new())
    }

    /// Check one group of evaluated responses, insert a replaced base row, and assemble its derivatives.
    ///
    /// Inputs: responses aligned with `evaluation_points()`, the known base row of this group or
    /// None, and the call metadata to keep. Output: the derivative result of this group, whose
    /// trace holds only the evaluated rows. Errors follow `from_function_values`.
    fn assemble(
        &self,
        evaluated: ArrayView2<'_, f64>,
        known: Option<&Array1<f64>>,
        batch_metadata: Vec<BTreeMap<String, String>>,
    ) -> Result<StencilDerivativeResult> {
        if evaluated.nrows() != self.points.nrows()
            || evaluated.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "stencil responses must be finite with one row per evaluation point".into(),
            ));
        }
        if known.is_some_and(|row| row.len() != evaluated.ncols()) {
            return Err(DesignOptError::InvalidInput(
                "base_value must have one value per column of each output group".into(),
            ));
        }
        // Planned rows: the known base row first when it replaced planned row 0.
        let planned = match known {
            Some(row) if self.replaces_base => {
                let mut planned = Array2::zeros((evaluated.nrows() + 1, evaluated.ncols()));
                planned.row_mut(0).assign(row);
                planned
                    .slice_axis_mut(Axis(0), Slice::from(1..))
                    .assign(&evaluated);
                Some(planned)
            }
            _ => None,
        };
        let values = planned.as_ref().map_or(evaluated, |planned| planned.view());
        let samples = self.steps.nrows();
        let dimension = self.steps.ncols();
        let outputs = values.ncols();
        checked_shape(&[samples, outputs, dimension])?;
        if self.order == DerivativeOrder::Hessian {
            checked_shape(&[samples, outputs, dimension, dimension])?;
        }
        let mut jacobian = Array3::zeros((samples, outputs, dimension));
        let mut hessian = (self.order == DerivativeOrder::Hessian)
            .then(|| Array4::zeros((samples, outputs, dimension, dimension)));
        for (sample_index, layout) in self.layouts.iter().enumerate() {
            for (coordinate, stencil) in layout.coordinates.iter().enumerate() {
                let Some(stencil) = stencil else { continue };
                for output in 0..outputs {
                    let reference = values[(stencil.evaluation_rows[0], output)];
                    jacobian[(sample_index, output, coordinate)] = weighted_derivative(
                        stencil.first_coefficients.view(),
                        stencil
                            .evaluation_rows
                            .iter()
                            .map(|&row| values[(row, output)]),
                        &[stencil.step_size],
                        reference,
                    )
                    .map_err(|_| derivative_error(sample_index, output, coordinate, coordinate))?;
                    if let (Some(second), Some(hessian)) =
                        (&stencil.second_coefficients, &mut hessian)
                    {
                        hessian[(sample_index, output, coordinate, coordinate)] =
                            weighted_derivative(
                                second.view(),
                                stencil
                                    .evaluation_rows
                                    .iter()
                                    .map(|&row| values[(row, output)]),
                                &[stencil.step_size, stencil.step_size],
                                reference,
                            )
                            .map_err(|_| {
                                derivative_error(sample_index, output, coordinate, coordinate)
                            })?;
                    }
                }
            }
            if let Some(hessian) = &mut hessian {
                for pair in &self.mixed[sample_index] {
                    let a = layout.coordinates[pair.first]
                        .as_ref()
                        .expect("mixed coordinate is active")
                        .step_size;
                    let b = layout.coordinates[pair.second]
                        .as_ref()
                        .expect("mixed coordinate is active")
                        .step_size;
                    for output in 0..outputs {
                        let reference = values[(pair.evaluation_rows[0], output)];
                        let derivative = weighted_derivative(
                            pair.weights.view(),
                            pair.evaluation_rows
                                .iter()
                                .map(|&row| values[(row, output)]),
                            &[a.min(b), a.max(b)],
                            reference,
                        )
                        .map_err(|_| {
                            derivative_error(sample_index, output, pair.first, pair.second)
                        })?;
                        hessian[(sample_index, output, pair.first, pair.second)] = derivative;
                        hessian[(sample_index, output, pair.second, pair.first)] = derivative;
                    }
                }
            }
        }
        Ok(StencilDerivativeResult {
            jacobian,
            hessian,
            evaluation_points: if self.retain_trace {
                self.points.clone()
            } else {
                Array2::zeros((0, dimension))
            },
            function_values: if self.retain_trace {
                evaluated.to_owned()
            } else {
                Array2::zeros((0, outputs))
            },
            relative_points: self.relative.clone(),
            step_sizes: self.steps.clone(),
            reciprocal_condition: self.reciprocal_condition,
            ill_conditioned: self.ill_conditioned,
            evaluations: evaluated.nrows(),
            batch_metadata: if self.retain_trace {
                batch_metadata
            } else {
                Vec::new()
            },
        })
    }

    /// Evaluate the plan with `model` and return the derivatives of every response group.
    ///
    /// With `evaluation_batch_size == None`, one call receives all rows of [`Self::evaluation_points`].
    /// Otherwise the rows go in plan order to consecutive calls of at most that many rows. A plan without
    /// rows still makes one zero-row call, which declares the output widths. Each call goes to
    /// `adapter.evaluate_with_metadata` when an adapter is given, else to `model.evaluate_with_metadata`.
    /// The result has one entry per output group. All entries share `evaluations` and, when the trace is
    /// retained, `batch_metadata` with one map per call in call order.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::Evaluation`] when a call returns no group, a group without one row per submitted
    ///   row, or a different group count or group width than the first call, or when a response is not finite.
    /// - [`DesignOptError::InvalidInput`] when the group count differs from the number of `base_value` rows,
    ///   or a known row width differs from its group.
    /// - [`DesignOptError::Numerical`] when a derivative is not finite.
    /// - Any error that the model or the adapter returns, unchanged.
    pub fn evaluate(
        &self,
        model: &mut dyn StencilFunction,
        mut adapter: Option<&mut dyn StencilEvaluationAdapter>,
    ) -> Result<Vec<StencilDerivativeResult>> {
        let rows = self.points.nrows();
        let size = self.batch_size.unwrap_or(rows).max(1);
        let mut parts: Vec<Vec<Array2<f64>>> = Vec::new();
        let mut metadata = Vec::new();
        let mut start = 0;
        // One call per consecutive chunk; a plan without rows still makes one zero-row call.
        loop {
            let end = (start + size).min(rows);
            let chunk = self.points.slice_axis(Axis(0), Slice::from(start..end));
            let evaluation = match adapter.as_deref_mut() {
                Some(adapter) => adapter.evaluate_with_metadata(model, chunk)?,
                None => model.evaluate_with_metadata(chunk)?,
            };
            let groups = evaluation.values;
            if groups.is_empty() {
                return Err(DesignOptError::Evaluation(
                    "stencil model must return at least one output group".into(),
                ));
            }
            if groups.iter().any(|group| group.nrows() != chunk.nrows()) {
                return Err(DesignOptError::Evaluation(
                    "stencil responses must be finite with one row per evaluation point".into(),
                ));
            }
            if let Some(first) = parts.first()
                && (first.len() != groups.len()
                    || first
                        .iter()
                        .zip(&groups)
                        .any(|(old, new)| old.ncols() != new.ncols()))
            {
                return Err(DesignOptError::Evaluation(
                    "stencil model output groups and widths must stay fixed across evaluation batches"
                        .into(),
                ));
            }
            metadata.push(evaluation.metadata);
            parts.push(groups);
            start = end;
            if start >= rows {
                break;
            }
        }
        if self
            .base_rows
            .as_ref()
            .is_some_and(|known| known.len() != parts[0].len())
        {
            return Err(DesignOptError::InvalidInput(
                "base_value must have one value per column of each output group".into(),
            ));
        }
        let groups: Vec<Array2<f64>> = if parts.len() == 1 {
            parts.pop().expect("one call was made")
        } else {
            (0..parts[0].len())
                .map(|group| {
                    let views: Vec<ArrayView2<'_, f64>> =
                        parts.iter().map(|call| call[group].view()).collect();
                    ndarray::concatenate(Axis(0), &views).map_err(|_| {
                        DesignOptError::Evaluation(
                            "stencil model output groups and widths must stay fixed across evaluation batches"
                                .into(),
                        )
                    })
                })
                .collect::<Result<_>>()?
        };
        groups
            .iter()
            .enumerate()
            .map(|(group, values)| {
                let known = self.base_rows.as_ref().map(|rows| &rows[group]);
                self.assemble(values.view(), known, metadata.clone())
            })
            .collect()
    }
}

/// Return the Jacobian or Hessian of every response group of `model` at each row of `samples`.
///
/// This is the configurable path; [`differentiate`](crate::differentiate) is the simple path with the
/// three-point central stencil. The derivative is a weighted sum of the responses of the planned rows.
/// Every node and weight is fitted and checked before the first model call
/// ([`StencilDifferentiationPlan::new`]), and the plan is then evaluated ([`StencilDifferentiationPlan::evaluate`]).
/// Empty axes keep their declared dimensions. The model must be smooth at the resolution of the steps;
/// the plan cannot check this.
///
/// # Errors
///
/// The errors of [`StencilDifferentiationPlan::new`] and [`StencilDifferentiationPlan::evaluate`].
pub fn differentiate_stencil(
    samples: ArrayView2<'_, f64>,
    model: &mut dyn StencilFunction,
    order: DerivativeOrder,
    options: &StencilDifferentiationOptions,
    adapter: Option<&mut dyn StencilEvaluationAdapter>,
) -> Result<Vec<StencilDerivativeResult>> {
    StencilDifferentiationPlan::new(samples, order, options)?.evaluate(model, adapter)
}

/// Solved full-stencil weights and conditioning, cached once per fitted offset sequence.
#[derive(Debug, Clone)]
struct CachedWeights {
    first: Array1<f64>,
    second: Option<Array1<f64>>,
    reciprocal_condition: f64,
    ill_conditioned: bool,
}

/// Reused buffers of [`fit_stencil`]. Each call overwrites them, so no state passes between coordinates.
#[derive(Default)]
struct FitScratch {
    /// Fitted offsets: the requested offsets, shifted toward the side with more room when needed.
    offsets: Vec<f64>,
    /// Physical nodes aligned with the fitted offsets.
    nodes: Vec<f64>,
    /// Cache key: the bit patterns of the fitted offsets.
    key: Vec<u64>,
    /// Offset indices with a nonzero weight, the zero offset first.
    indices: Vec<usize>,
}

/// Fit one finite coordinate inside ordered bounds and return its applied nodes, or None for a fixed coordinate.
/// Nodes are validated before cached polynomial weights. Only exactly zero weights can omit a node.
/// `scratch` holds reused buffers for the fitted offsets, the nodes, the cache key, and the used indices.
/// A cache hit looks up the key once and allocates only the arrays of the returned stencil.
#[allow(clippy::too_many_arguments)]
fn fit_stencil(
    point: f64,
    lower: f64,
    upper: f64,
    requested: ArrayView1<'_, f64>,
    mut step: f64,
    order: DerivativeOrder,
    cache: &mut HashMap<Vec<u64>, CachedWeights>,
    scratch: &mut FitScratch,
    sample: usize,
    coordinate: usize,
) -> Result<Option<FittedCoordinateStencil>> {
    if lower == upper {
        return Ok(None);
    }
    let FitScratch {
        offsets,
        nodes,
        key,
        indices,
    } = scratch;
    offsets.clear();
    offsets.extend(requested.iter().copied());
    let lowest = offsets.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = offsets.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if point + step * lowest < lower || point + step * highest > upper {
        let shift = if upper - point >= point - lower {
            lowest
        } else {
            highest
        };
        for offset in offsets.iter_mut() {
            *offset -= shift;
        }
    }
    for &offset in offsets.iter() {
        if offset < 0.0 {
            step = step.min((point - lower) / -offset);
        } else if offset > 0.0 {
            step = step.min((upper - point) / offset);
        }
    }
    nodes.clear();
    nodes.extend(offsets.iter().map(|&offset| point + step * offset));
    let offsets = ArrayView1::from(offsets.as_slice());
    let nodes = ArrayView1::from(nodes.as_slice());
    validate_nodes(nodes, point, offsets, step, sample, coordinate)?;
    if step <= 0.0 || !step.is_finite() || nodes.iter().any(|&node| node < lower || node > upper) {
        return Err(DesignOptError::Numerical(format!(
            "step_size gives no distinct finite stencil inside the bounds at sample {sample}, coordinate {coordinate}"
        )));
    }
    key.clear();
    key.extend(offsets.iter().map(|offset| offset.to_bits()));
    if let Some(weights) = cache.get(key.as_slice()) {
        return Ok(Some(applied_stencil(
            offsets, nodes, weights, step, indices,
        )));
    }
    let diagnostic =
        finite_differences_coefficients_with_diagnostics(offsets, 1, 1e-12).map_err(|error| {
            DesignOptError::Numerical(format!(
                "relative_points fitted weights are invalid: {error}"
            ))
        })?;
    let second = if order == DerivativeOrder::Hessian {
        Some(
            finite_differences_coefficients(offsets, 2).map_err(|error| {
                DesignOptError::Numerical(format!(
                    "relative_points fitted weights are invalid: {error}"
                ))
            })?,
        )
    } else {
        None
    };
    if !reproduces_moments(offsets, diagnostic.coefficients.view(), 1)
        || second
            .as_ref()
            .is_some_and(|weights| !reproduces_moments(offsets, weights.view(), 2))
    {
        return Err(DesignOptError::Numerical(
            "relative_points weights miss their polynomial moment equations".into(),
        ));
    }
    let weights = CachedWeights {
        first: diagnostic.coefficients,
        second,
        reciprocal_condition: diagnostic.reciprocal_condition,
        ill_conditioned: diagnostic.ill_conditioned,
    };
    let stencil = applied_stencil(offsets, nodes, &weights, step, indices);
    cache.insert(key.clone(), weights);
    Ok(Some(stencil))
}

/// Keep the nodes with a nonzero first or second weight, the zero offset first, and copy their offsets and weights.
///
/// Inputs are the fitted offsets and nodes, their solved weights, the fitted step, and a reused index buffer.
/// Output is the applied stencil with an empty row list, which the plan fills when it assigns evaluation rows.
fn applied_stencil(
    offsets: ArrayView1<'_, f64>,
    nodes: ArrayView1<'_, f64>,
    weights: &CachedWeights,
    step: f64,
    indices: &mut Vec<usize>,
) -> FittedCoordinateStencil {
    let used = |i: usize| {
        weights.first[i] != 0.0
            || weights
                .second
                .as_ref()
                .is_some_and(|second| second[i] != 0.0)
    };
    indices.clear();
    indices.extend(
        (0..offsets.len())
            .filter(|&i| used(i) && offsets[i] == 0.0)
            .chain((0..offsets.len()).filter(|&i| used(i) && offsets[i] != 0.0)),
    );
    FittedCoordinateStencil {
        relative_points: Array1::from_iter(indices.iter().map(|&i| offsets[i])),
        nodes: Array1::from_iter(indices.iter().map(|&i| nodes[i])),
        first_coefficients: Array1::from_iter(indices.iter().map(|&i| weights.first[i])),
        second_coefficients: weights
            .second
            .as_ref()
            .map(|second| Array1::from_iter(indices.iter().map(|&i| second[i]))),
        step_size: step,
        evaluation_rows: Vec::with_capacity(indices.len()),
        reciprocal_condition: weights.reciprocal_condition,
        ill_conditioned: weights.ill_conditioned,
    }
}

/// Check raw fitted polynomial moments. Each residual must be at most 1e-6 times its term magnitude plus target magnitude.
fn reproduces_moments(
    offsets: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    order: usize,
) -> bool {
    let mut powers = Array1::<f64>::ones(offsets.len());
    let factorial = (1..=order).fold(1.0, |product, value| product * value as f64);
    for degree in 0..offsets.len() {
        let target = if degree == order { factorial } else { 0.0 };
        let mut sum = 0.0;
        let mut magnitude = 0.0;
        for (&weight, &power) in weights.iter().zip(powers.iter()) {
            let term = weight * power;
            sum += term;
            magnitude += term.abs();
        }
        if !sum.is_finite()
            || !magnitude.is_finite()
            || (sum - target).abs() > 1e-6 * (magnitude + target.abs())
        {
            return false;
        }
        powers *= &offsets;
    }
    true
}

/// Reject coincident, nonfinite, collapsed, or materially rounded nodes before any applied-weight solve or model call.
fn validate_nodes(
    nodes: ArrayView1<'_, f64>,
    point: f64,
    offsets: ArrayView1<'_, f64>,
    step: f64,
    sample: usize,
    coordinate: usize,
) -> Result<()> {
    if nodes.iter().any(|node| !node.is_finite())
        || (0..nodes.len()).any(|i| (i + 1..nodes.len()).any(|j| nodes[i] == nodes[j]))
        || nodes
            .iter()
            .zip(offsets.iter())
            .any(|(&node, &offset)| offset != 0.0 && node == point)
    {
        return Err(DesignOptError::Numerical(format!(
            "step_size gives stencil nodes at sample {sample}, coordinate {coordinate} that are not distinct and finite"
        )));
    }
    let largest = offsets
        .iter()
        .map(|offset| offset.abs())
        .fold(0.0, f64::max);
    let floor = 32.0 * (largest.next_up() - largest);
    for (&node, &offset) in nodes.iter().zip(offsets.iter()) {
        let represented = (node - point) / step;
        if !represented.is_finite()
            || (represented - offset).abs() > (1e-6 * offset.abs()).max(floor)
        {
            return Err(DesignOptError::Numerical(format!(
                "rounding at sample {sample}, coordinate {coordinate} changes step_size stencil offsets by more than 1e-6"
            )));
        }
    }
    Ok(())
}

/// Expand an optional scalar or coordinate-width array. Infinite values are permitted; NaN is always invalid.
fn coordinate_values(
    values: Option<&Array1<f64>>,
    dimension: usize,
    default: f64,
    name: &str,
) -> Result<Array1<f64>> {
    let Some(values) = values else {
        return Ok(Array1::from_elem(dimension, default));
    };
    if (values.len() != 1 && values.len() != dimension) || values.iter().any(|value| value.is_nan())
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be scalar or coordinate-width without NaN"
        )));
    }
    Ok(if values.len() == 1 {
        Array1::from_elem(dimension, values[0])
    } else {
        values.clone()
    })
}

/// Construct requested physical steps from positive finite controls and coordinate bounds.
/// Fixed coordinates may retain an unused finite rounded zero; active steps must remain positive.
/// Automatic selection balances truncation and response rounding errors.
fn physical_steps(
    samples: ArrayView2<'_, f64>,
    relative: ArrayView1<'_, f64>,
    order: DerivativeOrder,
    options: &StencilDifferentiationOptions,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
) -> Result<Array2<f64>> {
    // Validate supplied scalars before expansion, including when the coordinate axis is empty.
    if matches!(&options.step_size, StencilStepSize::Fixed(values)
        if values.iter().any(|value| !value.is_finite() || *value <= 0.0))
        || options.typical_x.as_ref().is_some_and(|values| {
            values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        })
    {
        return Err(DesignOptError::InvalidInput(
            "step_size and typical_x must contain positive finite values".into(),
        ));
    }
    let base = match &options.step_size {
        StencilStepSize::Fixed(values) => {
            coordinate_values(Some(values), samples.ncols(), 1.0, "step_size")?
        }
        StencilStepSize::Default if order == DerivativeOrder::Hessian => {
            Array1::from_elem(samples.ncols(), 1e-4)
        }
        StencilStepSize::Default | StencilStepSize::Automatic => {
            let derivative = match order {
                DerivativeOrder::Jacobian => 1,
                DerivativeOrder::Hessian => 2,
            };
            let weights = finite_differences_coefficients(relative, derivative)?;
            let mut degree = relative.len();
            let mut moment = 0.0;
            let mut magnitude = 0.0;
            for (&offset, &weight) in relative.iter().zip(weights.iter()) {
                let power = (0..degree).fold(1.0, |value, _| value * offset);
                let term = weight * power;
                moment += term;
                magnitude += term.abs();
            }
            if moment.abs() <= 100.0 * f64::EPSILON * magnitude.max(1.0) {
                degree += 1;
            }
            Array1::from_elem(samples.ncols(), f64::EPSILON.powf(1.0 / degree as f64))
        }
    };
    let typical = coordinate_values(
        options.typical_x.as_ref(),
        samples.ncols(),
        1.0,
        "typical_x",
    )?;
    if base.iter().any(|value| !value.is_finite() || *value <= 0.0)
        || typical
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "step_size and typical_x must contain positive finite values".into(),
        ));
    }
    let mut steps = Array2::zeros(samples.raw_dim());
    for ((sample, coordinate), step) in steps.indexed_iter_mut() {
        *step = base[coordinate]
            * if options.use_relative_step_size {
                samples[(sample, coordinate)].abs().max(typical[coordinate])
            } else {
                1.0
            };
        // An equal-bound coordinate applies no stencil. Its unused finite rounded zero is valid metadata.
        if !step.is_finite() || (*step <= 0.0 && lower[coordinate] != upper[coordinate]) {
            return Err(DesignOptError::Numerical(format!(
                "step_size is not positive and finite at sample {sample}, coordinate {coordinate}"
            )));
        }
    }
    Ok(steps)
}

/// Count nonbase axial nodes with nonzero first weights. Only these nodes create new mixed rows.
fn mixed_perturbations(stencil: &FittedCoordinateStencil) -> usize {
    stencil
        .relative_points
        .iter()
        .zip(stencil.first_coefficients.iter())
        .filter(|(offset, weight)| **offset != 0.0 && **weight != 0.0)
        .count()
}

/// Center generated derivative responses and divide the compensated weighted sum by each positive step in order.
/// The caller supplies the reference response: a first stencil row or the signal's derivative sample.
/// Return a finite derivative or a numerical error. Supplied general weights use the separate literal reuse path.
pub(super) fn weighted_derivative(
    weights: ArrayView1<'_, f64>,
    values: impl Iterator<Item = f64>,
    steps: &[f64],
    reference: f64,
) -> Result<f64> {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for (&weight, value) in weights.iter().zip(values) {
        let term = weight * (value - reference);
        let next = sum + term;
        correction += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let mut derivative = sum + correction;
    for &step in steps {
        derivative /= step;
    }
    if !derivative.is_finite() {
        return Err(DesignOptError::Numerical(
            "stencil derivative is not finite".into(),
        ));
    }
    Ok(derivative)
}

/// Identify the sample, output, and coordinate pair whose derivative left the finite numerical range.
fn derivative_error(sample: usize, output: usize, first: usize, second: usize) -> DesignOptError {
    DesignOptError::Numerical(format!(
        "derivative at sample {sample}, output {output}, coordinates ({first}, {second}) is not finite"
    ))
}

/// Reject tensor dimensions whose axes or element storage exceed ndarray's addressable array domain.
fn checked_shape(shape: &[usize]) -> Result<()> {
    if shape.iter().any(|&axis| axis > isize::MAX as usize)
        || shape
            .iter()
            .try_fold(1usize, |size, &axis| size.checked_mul(axis))
            .and_then(|size| size.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "stencil dimensions exceed addressable memory".into(),
        ));
    }
    Ok(())
}
