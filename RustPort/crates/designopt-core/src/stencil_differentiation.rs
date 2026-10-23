//! Caller-selected finite-difference stencils share evaluation points across independent output groups.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, array};
use serde::{Deserialize, Serialize};

use crate::{
    DerivativeOrder, DesignOptError, Result, finite_differences_coefficients,
    finite_differences_coefficients_with_diagnostics,
};

/// Physical step selection for a caller-selected finite-difference stencil.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum StencilStepSize {
    /// Infer the Jacobian step from stencil moments. Use `1e-4` for Hessians, following Python defaults.
    #[default]
    Default,
    /// Infer either order's step from the first uncancelled first-derivative stencil moment.
    Automatic,
    /// Use a positive finite scalar or one positive finite step per coordinate.
    Fixed(Array1<f64>),
}

/// Custom stencil, step scaling, and retained evaluation-trace controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StencilDifferentiationOptions {
    /// Distinct finite integer offsets. Defaults to `[-1, 0, 1]`.
    pub relative_points: Array1<f64>,
    /// Physical step selection. Defaults reproduce Python's order-specific defaults.
    pub step_size: StencilStepSize,
    /// Use `max(abs(x * step), step)` per coordinate. Defaults to false, so steps are absolute.
    pub relative_step: bool,
    /// Retain evaluation points and supplied responses in results. Defaults to true.
    pub retain_evaluation_trace: bool,
}

impl Default for StencilDifferentiationOptions {
    fn default() -> Self {
        Self {
            relative_points: array![-1.0, 0.0, 1.0],
            step_size: StencilStepSize::Default,
            relative_step: false,
            retain_evaluation_trace: true,
        }
    }
}

/// One independently differentiated output group with sample-major derivative and optional evaluation evidence.
#[derive(Debug, Clone, Serialize)]
pub struct StencilDerivativeResult {
    /// First derivatives, shaped base samples by outputs by design coordinates.
    pub jacobian: Array3<f64>,
    /// Optional second derivatives, shaped base samples by outputs by two design-coordinate axes.
    pub hessian: Option<Array4<f64>>,
    /// Requested evaluation rows, or shape `(0, design_dimension)` when trace retention is disabled.
    pub evaluation_points: Array2<f64>,
    /// Row-aligned supplied responses, or shape `(0, output_width)` when trace retention is disabled.
    pub function_values: Array2<f64>,
    /// Original caller-selected integer offsets, including any omitted numerically zero coefficients.
    pub relative_points: Array1<f64>,
    /// Positive absolute spacings, shaped base samples by design coordinates.
    pub step_sizes: Array2<f64>,
    /// Two-norm reciprocal condition estimate of the original stencil's polynomial moment matrix.
    pub reciprocal_condition: f64,
    /// True when the moment-system reciprocal condition is below Python's `1e-12` warning threshold.
    pub ill_conditioned: bool,
}

/// A mutable numerical model returning one or more independently differentiated finite response matrices.
pub trait StencilFunction {
    /// Evaluate finite input rows and return nonempty groups with one finite response row per input row.
    /// Groups can have different widths, including zero output columns.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>>;
}

impl<F> StencilFunction for F
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Vec<Array2<f64>>>,
{
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>> {
        self(samples)
    }
}

/// A mutable evaluation wrapper that can adapt a numerical model's calling convention.
pub trait StencilEvaluationAdapter {
    /// Evaluate the complete validated point matrix through the supplied model, or return a typed failure.
    /// Return the same nonempty finite row-aligned group contract as `StencilFunction::evaluate`.
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>>;
}

impl<F> StencilEvaluationAdapter for F
where
    F: for<'a> FnMut(&mut dyn StencilFunction, ArrayView2<'a, f64>) -> Result<Vec<Array2<f64>>>,
{
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>> {
        self(model, samples)
    }
}

/// A validated evaluation plan for custom-stencil Jacobians and optional Hessians.
/// A shared base row is stored once per sample when its coefficient participates.
#[derive(Debug, Clone, Serialize)]
pub struct StencilDifferentiationPlan {
    points: Array2<f64>,
    steps: Array2<f64>,
    relative: Array1<f64>,
    active_relative: Array1<f64>,
    first: Array1<f64>,
    second: Option<Array1<f64>>,
    has_base: bool,
    block_size: usize,
    retain_trace: bool,
    reciprocal_condition: f64,
    ill_conditioned: bool,
}

impl StencilDifferentiationPlan {
    /// Plan derivative evaluations for finite rows, including empty sample batches and zero design coordinates.
    ///
    /// Integer offsets must be distinct and support the requested derivative order.
    /// Steps must be positive and finite. The divisor `h` or `h*h` must be a normal finite number.
    /// Perturbations must remain finite and agree with requested offsets within relative tolerance `1e-4`.
    /// Validate these conditions before any model or adapter call.
    ///
    /// Evaluation order is sample-first: an optional shared base, axial perturbations by coordinate, then mixed pairs.
    /// Negligible coefficients can omit evaluations. Hessians retain every offset when omission changes a polynomial moment.
    /// This preserves the interpolation polynomial's exact derivatives through the stencil degree.
    /// This plan has no box constraints. Use the existing bounded `differentiate` API for shifted box-face stencils.
    pub fn new(
        samples: ArrayView2<'_, f64>,
        order: DerivativeOrder,
        options: &StencilDifferentiationOptions,
    ) -> Result<Self> {
        let relative = &options.relative_points;
        if samples.iter().any(|value| !value.is_finite())
            || relative.is_empty()
            || relative
                .iter()
                .any(|value| !value.is_finite() || value.fract() != 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "stencil differentiation requires finite samples and distinct finite integer offsets".into(),
            ));
        }
        let coefficient_result =
            finite_differences_coefficients_with_diagnostics(relative.view(), 1, 1e-12)?;
        let first_all = coefficient_result.coefficients;
        let second_all = if order == DerivativeOrder::Hessian {
            Some(finite_differences_coefficients(relative.view(), 2)?)
        } else {
            None
        };
        let steps = physical_steps(
            samples,
            relative.view(),
            first_all.view(),
            order,
            &options.step_size,
            options.relative_step,
        )?;
        let first_threshold = negligible_threshold(first_all.view());
        let second_threshold = second_all
            .as_ref()
            .map(|weights| negligible_threshold(weights.view()));
        let mut keep: Vec<bool> = first_all
            .iter()
            .enumerate()
            .map(|(index, weight)| {
                weight.abs() > first_threshold
                    || second_all.as_ref().is_some_and(|weights| {
                        weights[index].abs() > second_threshold.unwrap_or(0.0)
                    })
            })
            .collect();
        if let Some(second) = &second_all
            && (!omission_preserves_moments(relative.view(), first_all.view(), &keep)
                || !omission_preserves_moments(relative.view(), second.view(), &keep))
        {
            keep.fill(true);
        }
        if !keep
            .iter()
            .enumerate()
            .any(|(index, keep)| *keep && relative[index] != 0.0)
        {
            return Err(DesignOptError::Numerical(
                "stencil pruning removed every derivative-supporting perturbation".into(),
            ));
        }
        let mut indices: Vec<usize> = (0..relative.len()).filter(|index| keep[*index]).collect();
        let has_base = indices.iter().any(|index| relative[*index] == 0.0);
        if has_base {
            let base_index = indices
                .iter()
                .position(|index| relative[*index] == 0.0)
                .expect("base offset exists");
            let base = indices.remove(base_index);
            indices.insert(0, base);
        }
        let active_relative = Array1::from_iter(indices.iter().map(|index| relative[*index]));
        let first = Array1::from_iter(indices.iter().map(|index| first_all[*index]));
        let second = second_all
            .map(|weights| Array1::from_iter(indices.iter().map(|index| weights[*index])));
        let base_count = usize::from(has_base);
        let perturbations = active_relative.len() - base_count;
        let dimension = samples.ncols();
        let pairs = if order == DerivativeOrder::Hessian {
            dimension
                .checked_mul(dimension.saturating_sub(1))
                .map(|value| value / 2)
        } else {
            Some(0)
        }
        .ok_or_else(|| DesignOptError::InvalidInput("mixed stencil size overflowed".into()))?;
        let block_size = perturbations
            .checked_mul(dimension)
            .and_then(|axes| {
                perturbations
                    .checked_mul(perturbations)
                    .and_then(|square| square.checked_mul(pairs))
                    .and_then(|mixed| axes.checked_add(mixed))
            })
            .and_then(|rows| rows.checked_add(base_count))
            .ok_or_else(|| DesignOptError::InvalidInput("stencil block size overflowed".into()))?;
        let rows = block_size.checked_mul(samples.nrows()).ok_or_else(|| {
            DesignOptError::InvalidInput("stencil evaluation count overflowed".into())
        })?;
        checked_shape(&[rows, dimension])?;
        validate_perturbations(samples, steps.view(), active_relative.view())?;
        let mut points = Array2::zeros((rows, dimension));
        let mut cursor = 0;
        for (sample_index, sample) in samples.rows().into_iter().enumerate() {
            if has_base {
                points.row_mut(cursor).assign(&sample);
                cursor += 1;
            }
            for coordinate in 0..dimension {
                for offset in active_relative.iter().skip(base_count) {
                    points.row_mut(cursor).assign(&sample);
                    points[(cursor, coordinate)] += steps[(sample_index, coordinate)] * offset;
                    cursor += 1;
                }
            }
            if second.is_some() {
                for first in 0..dimension {
                    for second in first + 1..dimension {
                        for first_offset in active_relative.iter().skip(base_count) {
                            for second_offset in active_relative.iter().skip(base_count) {
                                points.row_mut(cursor).assign(&sample);
                                points[(cursor, first)] +=
                                    steps[(sample_index, first)] * first_offset;
                                points[(cursor, second)] +=
                                    steps[(sample_index, second)] * second_offset;
                                cursor += 1;
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            points,
            steps,
            relative: relative.clone(),
            active_relative,
            first,
            second,
            has_base,
            block_size,
            retain_trace: options.retain_evaluation_trace,
            reciprocal_condition: coefficient_result.reciprocal_condition,
            ill_conditioned: coefficient_result.ill_conditioned,
        })
    }

    /// Return all finite evaluation rows in sample-first stencil order without copying.
    pub fn evaluation_points(&self) -> &Array2<f64> {
        &self.points
    }

    /// Return positive physical step sizes, shaped base samples by design coordinates.
    pub fn step_sizes(&self) -> &Array2<f64> {
        &self.steps
    }

    /// Return the original integer offsets before pruning or base-first ordering.
    pub fn relative_points(&self) -> &Array1<f64> {
        &self.relative
    }

    /// Return retained offsets in coefficient order, with zero first when its shared base participates.
    pub fn active_relative_points(&self) -> &Array1<f64> {
        &self.active_relative
    }

    /// Return ordered first-derivative weights. These can also reconstruct stored axial gradient blocks.
    pub fn first_coefficients(&self) -> &Array1<f64> {
        &self.first
    }

    /// Return ordered second-derivative weights for Hessian plans, or unavailable for Jacobian-only plans.
    pub fn second_coefficients(&self) -> Option<&Array1<f64>> {
        self.second.as_ref()
    }

    /// Return whether each sample block starts with one shared unperturbed response.
    pub fn has_base_point(&self) -> bool {
        self.has_base
    }

    /// Return the evaluation-row count for each complete base-sample block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Return the original stencil's raw polynomial moment-system two-norm reciprocal condition estimate.
    pub fn reciprocal_condition(&self) -> f64 {
        self.reciprocal_condition
    }

    /// Return whether raw moment-system conditioning is below Python's `1e-12` warning threshold.
    /// This signal is independent of derivative finiteness and supports caller-owned warnings.
    pub fn is_ill_conditioned(&self) -> bool {
        self.ill_conditioned
    }

    /// Assemble derivatives from one finite row-aligned stored output group without evaluating a model.
    ///
    /// Return Jacobians and optional symmetric Hessians with sample-major derivative axes.
    /// A supplied shared base value occurs once in each block and is reused along every coordinate.
    /// Generated zero-sum weights subtract the first response to remove large constant offsets before accumulation.
    /// Physical spacings and original offsets remain present when evaluation-trace retention is disabled.
    /// Nonfinite responses are evaluation errors. Unrepresentable derivative quotients are numerical errors.
    pub fn from_function_values(
        &self,
        values: ArrayView2<'_, f64>,
    ) -> Result<StencilDerivativeResult> {
        if values.nrows() != self.points.nrows() || values.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "stencil responses must be finite with one row per evaluation point".into(),
            ));
        }
        let samples = self.steps.nrows();
        let dimension = self.steps.ncols();
        let outputs = values.ncols();
        checked_shape(&[samples, outputs, dimension])?;
        if self.second.is_some() {
            checked_shape(&[samples, outputs, dimension, dimension])?;
        }
        let mut jacobian = Array3::zeros((samples, outputs, dimension));
        let mut hessian = self
            .second
            .as_ref()
            .map(|_| Array4::zeros((samples, outputs, dimension, dimension)));
        let base_count = usize::from(self.has_base);
        let perturbations = self.first.len() - base_count;
        for sample in 0..samples {
            let block = sample * self.block_size;
            for coordinate in 0..dimension {
                let indices: Vec<usize> = (0..self.first.len())
                    .map(|node| {
                        if self.has_base && node == 0 {
                            block
                        } else {
                            block + base_count + coordinate * perturbations + node - base_count
                        }
                    })
                    .collect();
                for output in 0..outputs {
                    let first = weighted_derivative(
                        self.first.view(),
                        indices.iter().map(|row| values[(*row, output)]),
                        self.steps[(sample, coordinate)],
                    )?;
                    jacobian[(sample, output, coordinate)] = first;
                    if let (Some(second), Some(hessian)) = (&self.second, &mut hessian) {
                        let divisor =
                            self.steps[(sample, coordinate)] * self.steps[(sample, coordinate)];
                        hessian[(sample, output, coordinate, coordinate)] = weighted_derivative(
                            second.view(),
                            indices.iter().map(|row| values[(*row, output)]),
                            divisor,
                        )?;
                    }
                }
            }
            if let Some(hessian) = &mut hessian {
                let mut mixed_start = block + base_count + dimension * perturbations;
                let mut weights = Array1::zeros(self.first.len() * self.first.len());
                for first in 0..self.first.len() {
                    for second in 0..self.first.len() {
                        weights[first * self.first.len() + second] =
                            self.first[first] * self.first[second];
                    }
                }
                for first in 0..dimension {
                    for second in first + 1..dimension {
                        let mut indices = Vec::with_capacity(weights.len());
                        for first_node in 0..self.first.len() {
                            for second_node in 0..self.first.len() {
                                let row = if self.has_base && first_node == 0 && second_node == 0 {
                                    block
                                } else if self.has_base && first_node == 0 {
                                    block + base_count + second * perturbations + second_node
                                        - base_count
                                } else if self.has_base && second_node == 0 {
                                    block + base_count + first * perturbations + first_node
                                        - base_count
                                } else {
                                    mixed_start
                                        + (first_node - base_count) * perturbations
                                        + second_node
                                        - base_count
                                };
                                indices.push(row);
                            }
                        }
                        let divisor = self.steps[(sample, first)] * self.steps[(sample, second)];
                        for output in 0..outputs {
                            let value = weighted_derivative(
                                weights.view(),
                                indices.iter().map(|row| values[(*row, output)]),
                                divisor,
                            )?;
                            hessian[(sample, output, first, second)] = value;
                            hessian[(sample, output, second, first)] = value;
                        }
                        mixed_start += perturbations * perturbations;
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
                values.to_owned()
            } else {
                Array2::zeros((0, outputs))
            },
            relative_points: self.relative.clone(),
            step_sizes: self.steps.clone(),
            reciprocal_condition: self.reciprocal_condition,
            ill_conditioned: self.ill_conditioned,
        })
    }

    /// Evaluate the complete validated plan once, directly or through a mutable adapter, and differentiate every output group.
    /// Call the selected path even for zero evaluation rows, so the model can declare output widths.
    /// Empty output-group vectors are errors. Zero-column groups remain valid and preserve their sample axes.
    pub fn evaluate(
        &self,
        model: &mut dyn StencilFunction,
        adapter: Option<&mut dyn StencilEvaluationAdapter>,
    ) -> Result<Vec<StencilDerivativeResult>> {
        let groups = match adapter {
            Some(adapter) => adapter.evaluate(model, self.points.view())?,
            None => model.evaluate(self.points.view())?,
        };
        if groups.is_empty() {
            return Err(DesignOptError::Evaluation(
                "stencil model must return at least one output group".into(),
            ));
        }
        groups
            .iter()
            .map(|values| self.from_function_values(values.view()))
            .collect()
    }
}

/// Differentiate finite sample-major designs with caller-selected integer stencils and grouped mutable model outputs.
///
/// Return one result per independently differentiated group, including empty output groups.
/// Options control physical steps, absolute or relative scaling, and retained evaluation traces.
/// An optional mutable adapter receives the complete planned matrix and the original model.
/// All input-domain checks finish before that callback path is invoked.
/// Use `StencilDifferentiationPlan` directly to assemble stored responses or reuse a shared base evaluation.
pub fn differentiate_stencil(
    samples: ArrayView2<'_, f64>,
    model: &mut dyn StencilFunction,
    order: DerivativeOrder,
    options: &StencilDifferentiationOptions,
    adapter: Option<&mut dyn StencilEvaluationAdapter>,
) -> Result<Vec<StencilDerivativeResult>> {
    StencilDifferentiationPlan::new(samples, order, options)?.evaluate(model, adapter)
}

/// Validate scalar or coordinate-width settings and construct positive physical step matrices without model calls.
fn physical_steps(
    samples: ArrayView2<'_, f64>,
    relative: ArrayView1<'_, f64>,
    first: ArrayView1<'_, f64>,
    order: DerivativeOrder,
    selection: &StencilStepSize,
    use_relative: bool,
) -> Result<Array2<f64>> {
    let automatic = || -> Result<f64> {
        let mut degree = relative.len();
        let mut moment = 0.0;
        let mut absolute = 0.0;
        for (&offset, &weight) in relative.iter().zip(first.iter()) {
            let power = (0..degree).fold(1.0, |value, _| value * offset);
            let term = weight * power;
            moment += term;
            absolute += term.abs();
        }
        if !moment.is_finite() || !absolute.is_finite() {
            return Err(DesignOptError::Numerical(
                "automatic stencil moment is not finite; supply an explicit physical step".into(),
            ));
        }
        if moment.abs() <= 100.0 * f64::EPSILON * absolute.max(1.0) {
            degree += 1;
        }
        Ok(f64::EPSILON.powf(1.0 / degree as f64))
    };
    let base = match selection {
        StencilStepSize::Fixed(values) => {
            if (values.len() != 1 && values.len() != samples.ncols())
                || values
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0)
            {
                return Err(DesignOptError::InvalidInput(
                    "stencil steps must be positive finite scalar or design-width values".into(),
                ));
            }
            if values.len() == 1 {
                Array1::from_elem(samples.ncols(), values[0])
            } else {
                values.clone()
            }
        }
        StencilStepSize::Default if order == DerivativeOrder::Hessian => {
            Array1::from_elem(samples.ncols(), 1e-4)
        }
        StencilStepSize::Default | StencilStepSize::Automatic => {
            Array1::from_elem(samples.ncols(), automatic()?)
        }
    };
    let mut steps = Array2::zeros(samples.raw_dim());
    for ((sample, coordinate), value) in steps.indexed_iter_mut() {
        let step = if use_relative {
            (samples[(sample, coordinate)] * base[coordinate])
                .abs()
                .max(base[coordinate])
        } else {
            base[coordinate]
        };
        let product = if order == DerivativeOrder::Hessian {
            step * step
        } else {
            step
        };
        if step <= 0.0 || !step.is_finite() || !product.is_normal() {
            return Err(DesignOptError::Numerical(format!(
                "stencil step product is not positive and normal at sample {sample}, coordinate {coordinate}"
            )));
        }
        *value = step;
    }
    Ok(steps)
}

/// Return ten floating-point spacings of the largest coefficient, using each derivative order's own scale.
fn negligible_threshold(weights: ArrayView1<'_, f64>) -> f64 {
    let largest = weights.iter().map(|value| value.abs()).fold(0.0, f64::max);
    10.0 * (largest.next_up() - largest)
}

/// Check whether omitted coefficients change any reproduced polynomial moment beyond its floating-point allowance.
fn omission_preserves_moments(
    relative: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    keep: &[bool],
) -> bool {
    let mut powers = vec![1.0; relative.len()];
    for _ in 0..relative.len() {
        let mut change = 0.0;
        let mut absolute = 0.0;
        for index in 0..relative.len() {
            let term = weights[index] * powers[index];
            if !keep[index] {
                change += term;
            }
            absolute += term.abs();
            powers[index] *= relative[index];
        }
        if !change.is_finite()
            || !absolute.is_finite()
            || change.abs() > 10.0 * relative.len() as f64 * f64::EPSILON * absolute
        {
            return false;
        }
    }
    true
}

/// Reject nonfinite, collapsed, or materially rounded physical perturbations before any callback.
fn validate_perturbations(
    samples: ArrayView2<'_, f64>,
    steps: ArrayView2<'_, f64>,
    offsets: ArrayView1<'_, f64>,
) -> Result<()> {
    for ((sample, coordinate), &value) in samples.indexed_iter() {
        for &offset in offsets {
            let requested = steps[(sample, coordinate)] * offset;
            let point = value + requested;
            let realized = point - value;
            if !requested.is_finite()
                || !point.is_finite()
                || (requested != 0.0
                    && (realized == 0.0 || (realized / requested - 1.0).abs() > 1e-4))
            {
                return Err(DesignOptError::Numerical(format!(
                    "stencil offset is not representable at sample {sample}, coordinate {coordinate}; select a larger or relative step"
                )));
            }
        }
    }
    Ok(())
}

/// Apply generated stencil weights and one normal positive divisor, centering responses for numerically zero-sum weights.
/// Return a finite derivative or a numerical error. Responses and coefficient counts are validated by the plan.
pub(super) fn weighted_derivative(
    weights: ArrayView1<'_, f64>,
    values: impl Iterator<Item = f64>,
    divisor: f64,
) -> Result<f64> {
    let sum: f64 = weights.iter().sum();
    let magnitude: f64 = weights.iter().map(|value| value.abs()).sum();
    let center = sum.abs() <= 32.0 * f64::EPSILON * magnitude;
    let mut reference = None;
    let mut result = 0.0;
    let mut correction = 0.0;
    for (&weight, value) in weights.iter().zip(values) {
        let base = *reference.get_or_insert(value);
        let response = if center { value - base } else { value };
        let term = weight * response;
        let next = result + term;
        correction += if result.abs() >= term.abs() {
            (result - next) + term
        } else {
            (term - next) + result
        };
        result = next;
    }
    let value = (result + correction) / divisor;
    if !value.is_finite() {
        return Err(DesignOptError::Numerical(
            "stencil derivative quotient is outside the finite numerical range".into(),
        ));
    }
    Ok(value)
}

/// Reject tensor shapes whose axes or element storage exceed ndarray's addressable numerical array domain.
fn checked_shape(shape: &[usize]) -> Result<()> {
    if shape.iter().any(|axis| *axis > isize::MAX as usize)
        || shape
            .iter()
            .try_fold(1usize, |size, axis| size.checked_mul(*axis))
            .and_then(|size| size.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "stencil array exceeds addressable memory".into(),
        ));
    }
    Ok(())
}
