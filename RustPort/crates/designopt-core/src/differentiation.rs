//! Finite differences estimate derivatives from nearby finite model evaluations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

use crate::{DesignBox, DesignOptError, Result};

/// Return polynomial finite-difference weights at offset zero for distinct finite `offsets`.
///
/// The derivative order must be smaller than the positive node count.
/// Applying these weights to values at `x + offsets * h` estimates the derivative multiplied by `h.powi(order)`.
/// Divide the weighted sum by the physical step once per derivative order.
/// The weights reproduce polynomial derivatives through degree `offsets.len() - 1`.
///
/// The Fornberg recurrence builds interpolation derivatives without a Vandermonde matrix inversion.
/// Scale nodes before the recurrence to reduce unnecessary overflow. Retain every nonzero coefficient.
/// Reject nonfinite weights, coefficient underflow, or failed polynomial-moment checks.
/// Widely separated nodes can remain poorly conditioned despite these checks.
pub fn finite_differences_coefficients(
    offsets: ArrayView1<'_, f64>,
    order: usize,
) -> Result<Array1<f64>> {
    let count = offsets.len();
    if count == 0 || order >= count || offsets.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "finite differences require finite distinct nodes and order below node count".into(),
        ));
    }
    for first in 0..count {
        if (first + 1..count).any(|second| offsets[first] == offsets[second]) {
            return Err(DesignOptError::InvalidInput(
                "finite-difference nodes must be distinct".into(),
            ));
        }
    }
    let largest_offset = offsets.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let scale = if largest_offset == 0.0 {
        1.0
    } else {
        largest_offset
    };
    let nodes = offsets.mapv(|value| value / scale);
    let mut coefficients = Array2::<f64>::zeros((count, order + 1));
    coefficients[(0, 0)] = 1.0;
    let mut previous_product = 1.0;
    let mut current_node = nodes[0];
    for index in 1..count {
        let maximum_order = index.min(order);
        let mut product = 1.0;
        let previous_node = current_node;
        current_node = nodes[index];
        for earlier in 0..index {
            let separation = nodes[index] - nodes[earlier];
            if separation == 0.0 {
                return Err(DesignOptError::Numerical(
                    "distinct stencil nodes collapsed during normalization".into(),
                ));
            }
            product *= separation;
            if earlier == index - 1 {
                for derivative in (1..=maximum_order).rev() {
                    coefficients[(index, derivative)] = previous_product
                        * (derivative as f64 * coefficients[(index - 1, derivative - 1)]
                            - previous_node * coefficients[(index - 1, derivative)])
                        / product;
                }
                coefficients[(index, 0)] =
                    -previous_product * previous_node * coefficients[(index - 1, 0)] / product;
            }
            for derivative in (1..=maximum_order).rev() {
                coefficients[(earlier, derivative)] = (current_node
                    * coefficients[(earlier, derivative)]
                    - derivative as f64 * coefficients[(earlier, derivative - 1)])
                    / separation;
            }
            coefficients[(earlier, 0)] *= current_node / separation;
        }
        previous_product = product;
    }
    let mut weights = coefficients.column(order).to_owned();
    if weights.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "finite-difference recurrence produced nonfinite coefficients".into(),
        ));
    }
    let factorial = (1..=order).fold(1.0, |product, value| product * value as f64);
    let mut powers = Array1::<f64>::ones(count);
    for degree in 0..count {
        let expected = if degree == order { factorial } else { 0.0 };
        let moment: f64 = weights
            .iter()
            .zip(powers.iter())
            .map(|(weight, power)| weight * power)
            .sum();
        let magnitude: f64 = weights
            .iter()
            .zip(powers.iter())
            .map(|(weight, power)| (weight * power).abs())
            .sum();
        if !moment.is_finite()
            || !magnitude.is_finite()
            || (moment - expected).abs() > 1e-6 * magnitude.max(expected.abs()).max(1.0)
        {
            return Err(DesignOptError::Numerical(
                "finite-difference coefficients failed their polynomial moments".into(),
            ));
        }
        powers *= &nodes;
    }
    for weight in &mut weights {
        let nonzero = *weight != 0.0;
        for _ in 0..order {
            *weight /= scale;
        }
        if !weight.is_finite() || (nonzero && *weight == 0.0) {
            return Err(DesignOptError::Numerical(
                "finite-difference coefficient is outside the representable range".into(),
            ));
        }
    }
    Ok(weights)
}

/// Differentiate finite uniformly spaced signal values with a shifted polynomial stencil.
///
/// The positive finite spacing is `step`. `stencil_width` must exceed `order` and not exceed the signal length.
/// Return one derivative per input value. Shift the full stencil near either endpoint.
/// Subtract each target's base value before applying nonzero-order weights to reduce cancellation.
/// Polynomial reproduction assumes uniform sample spacing and sufficient smoothness across every stencil.
pub fn finite_differences_derivative(
    values: ArrayView1<'_, f64>,
    step: f64,
    order: usize,
    stencil_width: usize,
) -> Result<Array1<f64>> {
    if !step.is_finite()
        || step <= 0.0
        || stencil_width <= order
        || stencil_width > values.len()
        || values.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput("signal differentiation requires finite values, positive finite spacing, and a valid stencil width".into()));
    }
    let mut derivative = Array1::zeros(values.len());
    for target in 0..values.len() {
        let start = target
            .saturating_sub(stencil_width / 2)
            .min(values.len() - stencil_width);
        let offsets = Array1::from_iter(
            (start..start + stencil_width).map(|index| index as f64 - target as f64),
        );
        let weights = finite_differences_coefficients(offsets.view(), order)?;
        let base = if order == 0 { 0.0 } else { values[target] };
        let mut result = 0.0;
        for (index, weight) in weights.iter().enumerate() {
            result += weight * (values[start + index] - base);
        }
        for _ in 0..order {
            result /= step;
        }
        if !result.is_finite() {
            return Err(DesignOptError::Numerical(
                "signal derivative is not representable as a finite value".into(),
            ));
        }
        derivative[target] = result;
    }
    Ok(derivative)
}

/// Derivative information to calculate for every sample and model output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DerivativeOrder {
    /// First partial derivatives, assembled into a Jacobian matrix per sample.
    Jacobian,
    /// First and second partial derivatives, including mixed Hessian entries.
    Hessian,
}

/// Step selection, box bounds, evaluation budgets, and optional derivative evidence.
#[derive(Debug, Clone, Serialize)]
pub struct DifferentiationOptions {
    /// Positive finite scalar or coordinate-width step factors. `None` selects the order-specific default.
    pub step_size: Option<Array1<f64>>,
    /// Positive finite scalar or coordinate-width characteristic sizes. Defaults to one.
    pub typical_x: Option<Array1<f64>>,
    /// Scale each step by `max(abs(x), typical_x)`. Defaults to true.
    pub relative_step: bool,
    /// Optional finite bounds. Shift or reduce stencils near faces. Fixed coordinates have zero allowed-motion derivatives.
    pub bounds: Option<DesignBox>,
    /// Maximum number of evaluated model rows. `None` means no explicit limit.
    pub max_evaluations: Option<usize>,
    /// Positive maximum rows sent to one model call. Batches do not span different base samples.
    pub evaluation_batch_size: usize,
    /// Retain stencil points, model values, and actual physical steps.
    pub retain_diagnostics: bool,
}

impl Default for DifferentiationOptions {
    fn default() -> Self {
        Self {
            step_size: None,
            typical_x: None,
            relative_step: true,
            bounds: None,
            max_evaluations: None,
            evaluation_batch_size: 1024,
            retain_diagnostics: false,
        }
    }
}

/// Ordinary derivative-work termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DifferentiationTermination {
    /// Every supplied sample has complete derivative information.
    AllSamplesCompleted,
    /// The evaluation budget could not complete the next sample's stencil.
    EvaluationBudgetExhausted,
}

/// Optional points and values used to construct completed derivatives.
#[derive(Debug, Clone, Serialize)]
pub struct DerivativeDiagnostics {
    /// Evaluated design rows in callback order.
    pub points: Array2<f64>,
    /// Model values for each evaluated row.
    pub values: Array2<f64>,
    /// Actual per-sample physical stencil scales. Fixed coordinates report zero.
    pub step_size: Array2<f64>,
    /// Number of model callback batches.
    pub batches: usize,
}

/// Complete derivative rows, counts, timing, and an ordinary termination signal.
#[derive(Debug, Clone, Serialize)]
pub struct DifferentiationResult {
    /// Model values at completed base samples, shaped samples by outputs.
    pub values: Array2<f64>,
    /// First derivatives, shaped samples by outputs by design coordinates.
    pub jacobian: Array3<f64>,
    /// Optional second derivatives, shaped samples by outputs by first coordinate by second coordinate.
    pub hessian: Option<Array4<f64>>,
    /// Number of evaluated model rows, including base rows.
    pub evaluations: usize,
    /// Reason derivative evaluation stopped.
    pub termination: DifferentiationTermination,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
    /// Optional evaluated points, values, and physical stencil scales.
    pub diagnostics: Option<DerivativeDiagnostics>,
}

/// Estimate Jacobians, and optionally Hessians, for finite sample-major design rows.
///
/// This is the simple path. It always uses the three-point central stencil with relative points `[-1, 0, 1]`, the default stencil.
/// Use `differentiate_stencil` to choose other relative points. That function fits its stencils with its own code.
///
/// The mutable model receives finite design batches and returns one finite output row per design row.
/// Output width must remain constant. Return only complete sample derivatives when the evaluation budget ends.
/// With no evaluated samples, output width is unavailable and represented by zero output columns.
/// Zero input rows are valid. At least one design coordinate is required.
///
/// Use three-point central stencils when they fit. At a box face, shift to a three-point one-sided stencil.
/// Reduce a shifted stencil to fit the available interval. Recompute coefficients from representable node positions.
/// Fixed coordinates have zero derivatives along allowed box motions, without evaluating outside the box.
/// Defaults use `EPSILON.cbrt()` for Jacobians and `1e-4` for Hessians, before optional relative scaling.
/// Small steps reduce truncation error but amplify rounding error and model noise.
/// Hessians reuse axis points and add tensor-product mixed stencils. No derivative-free optimum or smoothness claim is implied.
pub fn differentiate<F>(
    samples: ArrayView2<'_, f64>,
    model: &mut F,
    order: DerivativeOrder,
    options: &DifferentiationOptions,
) -> Result<DifferentiationResult>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array2<f64>>,
{
    let dimension = samples.ncols();
    if dimension == 0
        || samples.iter().any(|value| !value.is_finite())
        || options.evaluation_batch_size == 0
    {
        return Err(DesignOptError::InvalidInput(
            "differentiation requires finite nonzero-width samples and a positive batch size"
                .into(),
        ));
    }
    if let Some(bounds) = &options.bounds
        && (bounds.dimension() != dimension
            || bounds.contains(samples)?.iter().any(|inside| !inside))
    {
        return Err(DesignOptError::InvalidInput(
            "derivative bounds must match and contain every sample".into(),
        ));
    }
    let default_step = if order == DerivativeOrder::Jacobian {
        f64::EPSILON.cbrt()
    } else {
        1e-4
    };
    let steps = coordinate_option(
        options.step_size.as_ref(),
        dimension,
        default_step,
        "step size",
    )?;
    let typical = coordinate_option(
        options.typical_x.as_ref(),
        dimension,
        1.0,
        "typical coordinate scale",
    )?;
    let started = Instant::now();
    let mut base_values = Vec::new();
    let mut jacobians = Vec::new();
    let mut hessians = Vec::new();
    let mut point_history = Vec::new();
    let mut value_history = Vec::new();
    let mut step_history = Vec::new();
    let mut output_width = None;
    let mut evaluations = 0usize;
    let mut completed = 0usize;
    let mut batches = 0usize;
    let mut termination = DifferentiationTermination::AllSamplesCompleted;
    for sample in samples.rows() {
        let plan = stencil_plan(sample, &steps, &typical, order, options)?;
        if plan.points.nrows()
            > options
                .max_evaluations
                .unwrap_or(usize::MAX)
                .saturating_sub(evaluations)
        {
            termination = DifferentiationTermination::EvaluationBudgetExhausted;
            break;
        }
        let mut sample_values = Vec::new();
        for start in (0..plan.points.nrows()).step_by(options.evaluation_batch_size) {
            let end = start
                .saturating_add(options.evaluation_batch_size)
                .min(plan.points.nrows());
            let batch = plan.points.slice_axis(Axis(0), Slice::from(start..end));
            let values = model(batch)?;
            evaluations += end - start;
            batches += 1;
            if values.nrows() != end - start
                || values.iter().any(|value| !value.is_finite())
                || output_width.is_some_and(|width| width != values.ncols())
            {
                return Err(DesignOptError::Evaluation(
                    "derivative model requires finite, row-aligned outputs with constant width"
                        .into(),
                ));
            }
            output_width = Some(values.ncols());
            sample_values.extend(values.iter().copied());
        }
        let outputs = output_width.unwrap_or(0);
        let values = Array2::from_shape_vec((plan.points.nrows(), outputs), sample_values)
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
        let mut jacobian = Array2::<f64>::zeros((outputs, dimension));
        let mut hessian = (order == DerivativeOrder::Hessian)
            .then(|| Array3::<f64>::zeros((outputs, dimension, dimension)));
        for coordinate in 0..dimension {
            let stencil = &plan.stencils[coordinate];
            for output in 0..outputs {
                let mut first = 0.0;
                let mut second = 0.0;
                for node in 1..stencil.coordinates.len() {
                    let difference =
                        values[(plan.axis_indices[coordinate][node], output)] - values[(0, output)];
                    first += stencil.first[node] * difference;
                    second += stencil.second[node] * difference;
                }
                jacobian[(output, coordinate)] = first / stencil.scale;
                if let Some(hessian) = &mut hessian {
                    hessian[(output, coordinate, coordinate)] =
                        (second / stencil.scale) / stencil.scale;
                }
            }
        }
        if let Some(hessian) = &mut hessian {
            for mixed in &plan.mixed {
                let first_stencil = &plan.stencils[mixed.first];
                let second_stencil = &plan.stencils[mixed.second];
                let weight =
                    first_stencil.first[mixed.first_node] * second_stencil.first[mixed.second_node];
                for output in 0..outputs {
                    let difference = (values[(mixed.row, output)]
                        - values[(plan.axis_indices[mixed.first][mixed.first_node], output)])
                        - (values[(plan.axis_indices[mixed.second][mixed.second_node], output)]
                            - values[(0, output)]);
                    hessian[(output, mixed.first, mixed.second)] += weight * difference;
                }
            }
            for first in 0..dimension {
                for second in first + 1..dimension {
                    for output in 0..outputs {
                        let value = (hessian[(output, first, second)] / plan.stencils[first].scale)
                            / plan.stencils[second].scale;
                        hessian[(output, first, second)] = value;
                        hessian[(output, second, first)] = value;
                    }
                }
            }
        }
        if jacobian.iter().any(|value| !value.is_finite())
            || hessian
                .as_ref()
                .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err(DesignOptError::Numerical(
                "finite-difference derivative is not representable as finite values".into(),
            ));
        }
        base_values.extend(values.row(0).iter().copied());
        jacobians.extend(jacobian.iter().copied());
        if let Some(hessian) = hessian {
            hessians.extend(hessian.iter().copied());
        }
        if options.retain_diagnostics {
            point_history.extend(plan.points.iter().copied());
            value_history.extend(values.iter().copied());
            step_history.extend(plan.stencils.iter().map(|stencil| {
                if stencil.coordinates.len() == 1 {
                    0.0
                } else {
                    stencil.scale
                }
            }));
        }
        completed += 1;
    }
    let outputs = output_width.unwrap_or(0);
    let shape_error = |error: ndarray::ShapeError| DesignOptError::Numerical(error.to_string());
    Ok(DifferentiationResult {
        values: Array2::from_shape_vec((completed, outputs), base_values).map_err(shape_error)?,
        jacobian: Array3::from_shape_vec((completed, outputs, dimension), jacobians)
            .map_err(shape_error)?,
        hessian: if order == DerivativeOrder::Hessian {
            Some(
                Array4::from_shape_vec((completed, outputs, dimension, dimension), hessians)
                    .map_err(shape_error)?,
            )
        } else {
            None
        },
        evaluations,
        termination,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        diagnostics: if options.retain_diagnostics {
            Some(DerivativeDiagnostics {
                points: Array2::from_shape_vec((evaluations, dimension), point_history)
                    .map_err(shape_error)?,
                values: Array2::from_shape_vec((evaluations, outputs), value_history)
                    .map_err(shape_error)?,
                step_size: Array2::from_shape_vec((completed, dimension), step_history)
                    .map_err(shape_error)?,
                batches,
            })
        } else {
            None
        },
    })
}

/// One coordinate stencil, with dimensionless weights and a separate physical scale.
struct Stencil {
    coordinates: Vec<f64>,
    first: Array1<f64>,
    second: Array1<f64>,
    scale: f64,
}

/// A mixed point changes two coordinates from the same base sample.
struct MixedPoint {
    first: usize,
    second: usize,
    first_node: usize,
    second_node: usize,
    row: usize,
}

/// Unique axis and mixed sample rows required to complete one base sample's derivatives.
struct StencilPlan {
    points: Array2<f64>,
    stencils: Vec<Stencil>,
    axis_indices: Vec<Vec<usize>>,
    mixed: Vec<MixedPoint>,
}

/// Expand and validate a positive finite scalar or one setting per design coordinate.
fn coordinate_option(
    values: Option<&Array1<f64>>,
    dimension: usize,
    default: f64,
    name: &str,
) -> Result<Array1<f64>> {
    let result = match values {
        None => Array1::from_elem(dimension, default),
        Some(values) if values.len() == 1 => Array1::from_elem(dimension, values[0]),
        Some(values) if values.len() == dimension => values.clone(),
        Some(_) => {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be scalar or match the design width"
            )));
        }
    };
    if result
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be positive and finite"
        )));
    }
    Ok(result)
}

/// Build one complete stencil plan inside the optional finite box, without calling the model.
fn stencil_plan(
    sample: ArrayView1<'_, f64>,
    steps: &Array1<f64>,
    typical: &Array1<f64>,
    order: DerivativeOrder,
    options: &DifferentiationOptions,
) -> Result<StencilPlan> {
    let dimension = sample.len();
    let mut stencils = Vec::with_capacity(dimension);
    for coordinate in 0..dimension {
        let x = sample[coordinate];
        let low = options
            .bounds
            .as_ref()
            .map_or(f64::NEG_INFINITY, |bounds| bounds.lower()[coordinate]);
        let high = options
            .bounds
            .as_ref()
            .map_or(f64::INFINITY, |bounds| bounds.upper()[coordinate]);
        if low == high {
            stencils.push(Stencil {
                coordinates: vec![x],
                first: Array1::zeros(1),
                second: Array1::zeros(1),
                scale: 1.0,
            });
            continue;
        }
        let requested = steps[coordinate]
            * if options.relative_step {
                x.abs().max(typical[coordinate])
            } else {
                1.0
            };
        if !requested.is_finite() || requested <= 0.0 {
            return Err(DesignOptError::Numerical(
                "physical derivative step is not positive and finite".into(),
            ));
        }
        let coordinates = if x - requested >= low
            && x + requested <= high
            && (x - requested).is_finite()
            && (x + requested).is_finite()
        {
            vec![x, x - requested, x + requested]
        } else {
            let forward = high - x >= x - low;
            let available = if forward { high - x } else { x - low };
            let step = requested.min(available / 2.0);
            let sign = if forward { 1.0 } else { -1.0 };
            vec![
                x,
                (x + sign * step).clamp(low, high),
                (x + sign * (2.0 * step)).clamp(low, high),
            ]
        };
        if coordinates.iter().any(|value| !value.is_finite())
            || coordinates[0] == coordinates[1]
            || coordinates[0] == coordinates[2]
            || coordinates[1] == coordinates[2]
        {
            return Err(DesignOptError::Numerical(
                "three distinct finite stencil coordinates cannot be represented".into(),
            ));
        }
        let scale = coordinates
            .iter()
            .map(|value| (value - x).abs())
            .fold(0.0, f64::max);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(DesignOptError::Numerical(
                "stencil scale is not positive and finite".into(),
            ));
        }
        let offsets = Array1::from_iter(coordinates.iter().map(|value| (value - x) / scale));
        let first = finite_differences_coefficients(offsets.view(), 1)?;
        let second = if order == DerivativeOrder::Hessian {
            finite_differences_coefficients(offsets.view(), 2)?
        } else {
            Array1::zeros(3)
        };
        stencils.push(Stencil {
            coordinates,
            first,
            second,
            scale,
        });
    }
    let mut points = vec![sample.to_owned()];
    let mut axis_indices = Vec::with_capacity(dimension);
    for coordinate in 0..dimension {
        let mut indices = vec![0];
        for &value in stencils[coordinate].coordinates.iter().skip(1) {
            let mut point = sample.to_owned();
            point[coordinate] = value;
            indices.push(points.len());
            points.push(point);
        }
        axis_indices.push(indices);
    }
    let mut mixed = Vec::new();
    if order == DerivativeOrder::Hessian {
        for first in 0..dimension {
            for second in first + 1..dimension {
                for first_node in 1..stencils[first].coordinates.len() {
                    for second_node in 1..stencils[second].coordinates.len() {
                        let mut point = sample.to_owned();
                        point[first] = stencils[first].coordinates[first_node];
                        point[second] = stencils[second].coordinates[second_node];
                        mixed.push(MixedPoint {
                            first,
                            second,
                            first_node,
                            second_node,
                            row: points.len(),
                        });
                        points.push(point);
                    }
                }
            }
        }
    }
    let mut matrix = Array2::zeros((points.len(), dimension));
    for (row, point) in points.into_iter().enumerate() {
        matrix.row_mut(row).assign(&point);
    }
    Ok(StencilPlan {
        points: matrix,
        stencils,
        axis_indices,
        mixed,
    })
}
