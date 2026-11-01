//! Functional design variables reconstruct native interpolation curves from fixed and free nodal values.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{BottomUpMapping, DesignOptError, MappingResponse, Result};

/// Rule for reconstructing a finite function from its support values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InterpolationMethod {
    /// Piecewise cubic Hermite interpolating polynomial, matching the Python functional-mapping default.
    /// Shape-preserving slope rules avoid new extrema on monotone support intervals.
    #[default]
    Pchip,
    /// Piecewise linear interpolation, with each segment using its support-point secant slope.
    Linear,
}

/// A finite scalar interpolation curve with one or more strictly increasing support locations.
#[derive(Debug, Clone, Serialize)]
pub struct InterpolationCurve {
    locations: Array1<f64>,
    values: Array1<f64>,
    slopes: Array1<f64>,
    method: InterpolationMethod,
    extrapolate: bool,
}

impl InterpolationCurve {
    /// Construct a linear or shape-preserving cubic curve from finite equally sized support vectors.
    /// Locations must be nonempty and strictly increasing. Values must be finite.
    /// A single support point defines a constant function everywhere, including when extrapolation is disabled.
    /// More points use the selected method, with optional continuation of the outermost segment beyond support bounds.
    pub fn new(
        locations: Array1<f64>,
        values: Array1<f64>,
        method: InterpolationMethod,
        extrapolate: bool,
    ) -> Result<Self> {
        if locations.is_empty()
            || locations.len() != values.len()
            || locations
                .iter()
                .chain(values.iter())
                .any(|value| !value.is_finite())
            || locations
                .iter()
                .zip(locations.iter().skip(1))
                .any(|(first, second)| first >= second)
        {
            return Err(DesignOptError::InvalidInput("interpolation requires finite aligned values and strictly increasing nonempty locations".into()));
        }
        let mut slopes = Array1::zeros(locations.len());
        if locations.len() > 1 {
            let mut widths = Vec::with_capacity(locations.len() - 1);
            let mut secants = Vec::with_capacity(locations.len() - 1);
            for index in 0..locations.len() - 1 {
                let width = locations[index + 1] - locations[index];
                if !width.is_finite() || width <= 0.0 {
                    return Err(DesignOptError::Numerical(
                        "interpolation interval is not positive and finite".into(),
                    ));
                }
                let difference = values[index + 1] - values[index];
                let secant = if difference.is_finite() {
                    difference / width
                } else {
                    values[index + 1] / width - values[index] / width
                };
                if !secant.is_finite() || (values[index + 1] != values[index] && secant == 0.0) {
                    return Err(DesignOptError::Numerical(
                        "interpolation secant slope is unrepresentable".into(),
                    ));
                }
                widths.push(width);
                secants.push(secant);
            }
            if locations.len() == 2 {
                slopes.fill(secants[0]);
            } else if method == InterpolationMethod::Pchip {
                for index in 1..locations.len() - 1 {
                    let before = secants[index - 1];
                    let after = secants[index];
                    if before == 0.0
                        || after == 0.0
                        || before.is_sign_positive() != after.is_sign_positive()
                    {
                        slopes[index] = 0.0;
                    } else {
                        let width_scale = widths[index - 1].max(widths[index]);
                        let previous_width = widths[index - 1] / width_scale;
                        let next_width = widths[index] / width_scale;
                        let first_weight = 2.0 * next_width + previous_width;
                        let second_weight = next_width + 2.0 * previous_width;
                        let slope_scale = before.abs().min(after.abs());
                        slopes[index] = slope_scale
                            * ((first_weight + second_weight)
                                / (first_weight * (slope_scale / before)
                                    + second_weight * (slope_scale / after)));
                    }
                }
                slopes[0] = endpoint_slope(widths[0], widths[1], secants[0], secants[1]);
                let last = locations.len() - 1;
                slopes[last] = endpoint_slope(
                    widths[last - 1],
                    widths[last - 2],
                    secants[last - 1],
                    secants[last - 2],
                );
            }
        }
        if slopes.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "interpolation support derivative is not finite".into(),
            ));
        }
        Ok(Self {
            locations,
            values,
            slopes,
            method,
            extrapolate,
        })
    }

    /// Return the finite, strictly increasing support locations without copying them.
    pub fn locations(&self) -> &Array1<f64> {
        &self.locations
    }

    /// Return the finite support values without copying them.
    pub fn values(&self) -> &Array1<f64> {
        &self.values
    }

    /// Evaluate one finite query location and return a finite interpolated or extrapolated value.
    /// Disabled extrapolation rejects queries outside the support interval, except for constant one-point curves.
    /// Cubic intervals use Hermite basis functions and monotonicity-preserving support derivatives.
    /// Shape preservation applies inside the support range. Cubic extrapolation can introduce extrema.
    pub fn evaluate_at(&self, query: f64) -> Result<f64> {
        if !query.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "interpolation query must be finite".into(),
            ));
        }
        if self.locations.len() == 1 {
            return Ok(self.values[0]);
        }
        let last = self.locations.len() - 1;
        if !self.extrapolate && (query < self.locations[0] || query > self.locations[last]) {
            return Err(DesignOptError::InvalidInput(
                "interpolation query is outside support and extrapolation is disabled".into(),
            ));
        }
        let insertion = self
            .locations
            .iter()
            .position(|value| *value >= query)
            .unwrap_or(last);
        if self.locations[insertion] == query {
            return Ok(self.values[insertion]);
        }
        let interval = insertion.saturating_sub(1).min(last - 1);
        let width = self.locations[interval + 1] - self.locations[interval];
        let fraction = (query - self.locations[interval]) / width;
        let first = self.values[interval];
        let second = self.values[interval + 1];
        let scale = first.abs().max(second.abs());
        let value = if first == second {
            first
        } else if self.method == InterpolationMethod::Linear {
            (first / scale * (1.0 - fraction) + second / scale * fraction) * scale
        } else {
            let normalized_difference = second / scale - first / scale;
            let difference = second - first;
            let secant = if difference.is_finite() {
                difference / width
            } else {
                second / width - first / width
            };
            let square = fraction * fraction;
            let cube = square * fraction;
            let first_basis = 2.0 * cube - 3.0 * square + 1.0;
            let second_basis = -2.0 * cube + 3.0 * square;
            let first_slope_basis = cube - 2.0 * square + fraction;
            let second_slope_basis = cube - square;
            let normalized = first_basis * (first / scale)
                + second_basis * (second / scale)
                + first_slope_basis * normalized_difference * (self.slopes[interval] / secant)
                + second_slope_basis * normalized_difference * (self.slopes[interval + 1] / secant);
            normalized * scale
        };
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "interpolation result is not representable as a finite value".into(),
            ));
        }
        Ok(if (0.0..=1.0).contains(&fraction) {
            value.clamp(first.min(second), first.max(second))
        } else {
            value
        })
    }

    /// Evaluate finite query locations and return one finite curve value per query.
    pub fn evaluate(&self, queries: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        queries
            .iter()
            .map(|query| self.evaluate_at(*query))
            .collect::<Result<Vec<_>>>()
            .map(Array1::from_vec)
    }
}

/// A functional variable's independent node locations and prescribed fixed support values.
#[derive(Debug, Clone, Serialize)]
pub struct FunctionalVariable {
    free_locations: Array1<f64>,
    fixed_locations: Array1<f64>,
    fixed_values: Array1<f64>,
}

impl FunctionalVariable {
    /// Construct finite support data, removing free nodes replaced by fixed locations.
    /// Free locations must strictly increase. Fixed locations may be unordered and may repeat with identical values.
    /// Contradictory fixed values at the same location fail. At least one free or fixed support point is required.
    /// Each remaining free location consumes one scalar design coordinate.
    pub fn new(
        free_locations: Array1<f64>,
        fixed_locations: Array1<f64>,
        fixed_values: Array1<f64>,
    ) -> Result<Self> {
        if fixed_locations.len() != fixed_values.len()
            || free_locations
                .iter()
                .chain(fixed_locations.iter())
                .chain(fixed_values.iter())
                .any(|value| !value.is_finite())
            || free_locations
                .iter()
                .zip(free_locations.iter().skip(1))
                .any(|(first, second)| first >= second)
        {
            return Err(DesignOptError::InvalidInput("functional nodes require finite values, increasing free locations, and aligned fixed points".into()));
        }
        let mut fixed: Vec<(f64, f64)> = fixed_locations.into_iter().zip(fixed_values).collect();
        fixed.sort_by(|first, second| first.0.total_cmp(&second.0));
        let mut unique: Vec<(f64, f64)> = Vec::new();
        for point in fixed {
            if let Some(previous) = unique.last()
                && previous.0 == point.0
            {
                if previous.1 != point.1 {
                    return Err(DesignOptError::InvalidInput(
                        "fixed interpolation points contradict at the same location".into(),
                    ));
                }
                continue;
            }
            unique.push(point);
        }
        let free = Array1::from_iter(
            free_locations
                .into_iter()
                .filter(|location| !unique.iter().any(|(fixed, _)| fixed == location)),
        );
        if free.is_empty() && unique.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "functional variable requires at least one free or fixed support point".into(),
            ));
        }
        Ok(Self {
            free_locations: free,
            fixed_locations: Array1::from_iter(unique.iter().map(|point| point.0)),
            fixed_values: Array1::from_iter(unique.iter().map(|point| point.1)),
        })
    }

    /// Return the remaining strictly increasing independent node locations.
    pub fn free_locations(&self) -> &Array1<f64> {
        &self.free_locations
    }

    /// Return the sorted unique fixed support locations.
    pub fn fixed_locations(&self) -> &Array1<f64> {
        &self.fixed_locations
    }

    /// Return the fixed values paired with `fixed_locations`.
    pub fn fixed_values(&self) -> &Array1<f64> {
        &self.fixed_values
    }

    /// Merge one finite free-value vector with prescribed supports and return sorted locations and values.
    /// Free values must match the remaining free-node count. Fixed-node replacement already occurred during construction.
    /// Returned support vectors are finite, equally sized, nonempty, and strictly increasing in location.
    pub fn interpolation_support(
        &self,
        free_values: ArrayView1<'_, f64>,
    ) -> Result<(Array1<f64>, Array1<f64>)> {
        if free_values.len() != self.free_locations.len()
            || free_values.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "functional free values must be finite and match the remaining free-node count"
                    .into(),
            ));
        }
        let mut nodes: Vec<(f64, f64)> = self
            .free_locations
            .iter()
            .copied()
            .zip(free_values.iter().copied())
            .collect();
        nodes.extend(
            self.fixed_locations
                .iter()
                .copied()
                .zip(self.fixed_values.iter().copied()),
        );
        nodes.sort_by(|first, second| first.0.total_cmp(&second.0));
        Ok((
            Array1::from_iter(nodes.iter().map(|point| point.0)),
            Array1::from_iter(nodes.iter().map(|point| point.1)),
        ))
    }
}

/// A mutable system model whose design variables are native scalar interpolation curves.
pub trait FunctionalMapping {
    /// Evaluate functional design rows and return one physical response row per functional design.
    /// Each inner vector contains one curve per functional variable.
    fn map_functions(&mut self, samples: &[Vec<InterpolationCurve>]) -> Result<MappingResponse>;
}

impl<F> FunctionalMapping for F
where
    F: FnMut(&[Vec<InterpolationCurve>]) -> Result<MappingResponse>,
{
    fn map_functions(&mut self, samples: &[Vec<InterpolationCurve>]) -> Result<MappingResponse> {
        self(samples)
    }
}

/// Adapt finite nodal design rows into functional-variable curves before evaluating a system model.
pub struct ContinuousVariableMapping<M> {
    mapping: M,
    variables: Vec<FunctionalVariable>,
    method: InterpolationMethod,
    extrapolate: bool,
    dimension: usize,
}

impl<M> ContinuousVariableMapping<M> {
    /// Construct a functional adapter with one or more validated functional variables.
    /// Defaults use shape-preserving cubic interpolation with extrapolation, matching Python.
    /// Input coordinates concatenate each variable's remaining free values, in variable order.
    pub fn new(mapping: M, variables: Vec<FunctionalVariable>) -> Result<Self> {
        if variables.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "continuous mapping requires at least one functional variable".into(),
            ));
        }
        let dimension = variables
            .iter()
            .try_fold(0usize, |sum, variable| {
                sum.checked_add(variable.free_locations.len())
            })
            .ok_or_else(|| {
                DesignOptError::InvalidInput("functional design dimension overflowed".into())
            })?;
        Ok(Self {
            mapping,
            variables,
            method: InterpolationMethod::Pchip,
            extrapolate: true,
            dimension,
        })
    }

    /// Set the interpolation rule used for newly constructed functional samples.
    pub fn set_method(&mut self, method: InterpolationMethod) {
        self.method = method;
    }

    /// Enable or disable queries beyond support locations in newly constructed curves.
    pub fn set_extrapolate(&mut self, extrapolate: bool) {
        self.extrapolate = extrapolate;
    }

    /// Return the total number of independent nodal values required per input design row.
    pub fn n_discrete_values(&self) -> usize {
        self.dimension
    }

    /// Construct one vector of interpolation curves per finite, dimension-matching design row.
    /// Fixed values replace coincident free nodes. All-fixed variables accept zero independent columns.
    pub fn build_functions(
        &self,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Vec<InterpolationCurve>>> {
        if samples.ncols() != self.dimension || samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "functional design samples require finite values and the discretized width".into(),
            ));
        }
        let mut functions = Vec::with_capacity(samples.nrows());
        for row in samples.rows() {
            let mut curves = Vec::with_capacity(self.variables.len());
            let mut start = 0;
            for variable in &self.variables {
                let free_values = row.slice_axis(
                    ndarray::Axis(0),
                    ndarray::Slice::from(start..start + variable.free_locations.len()),
                );
                let (locations, values) = variable.interpolation_support(free_values)?;
                start += variable.free_locations.len();
                curves.push(InterpolationCurve::new(
                    locations,
                    values,
                    self.method,
                    self.extrapolate,
                )?);
            }
            functions.push(curves);
        }
        Ok(functions)
    }

    /// Return the base functional model, consuming this adapter and its interpolation configuration.
    pub fn into_inner(self) -> M {
        self.mapping
    }

    /// Consume the native adapter and return its original model and validated nodal configuration for another interpolation factory.
    pub(super) fn into_functional_parts(self) -> (M, Vec<FunctionalVariable>) {
        (self.mapping, self.variables)
    }
}

impl<M: FunctionalMapping> BottomUpMapping for ContinuousVariableMapping<M> {
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let functions = self.build_functions(samples)?;
        let response = self.mapping.map_functions(&functions)?;
        if response.n_samples() != samples.nrows() {
            return Err(DesignOptError::Evaluation(
                "functional mapping returned a different sample row count".into(),
            ));
        }
        Ok(response)
    }
}

/// Apply the one-sided three-point PCHIP endpoint rule, with slope-sign and overshoot limits.
fn endpoint_slope(
    first_width: f64,
    second_width: f64,
    first_secant: f64,
    second_secant: f64,
) -> f64 {
    if first_secant == 0.0 {
        return 0.0;
    }
    let width_scale = first_width.max(second_width);
    let first = first_width / width_scale;
    let second = second_width / width_scale;
    let slope_scale = first_secant.abs().max(second_secant.abs());
    let first_normalized = first_secant / slope_scale;
    let second_normalized = second_secant / slope_scale;
    let slope =
        ((2.0 * first + second) * first_normalized - first * second_normalized) / (first + second);
    if slope == 0.0 || slope.is_sign_positive() != first_secant.is_sign_positive() {
        0.0
    } else if first_secant.is_sign_positive() != second_secant.is_sign_positive()
        && slope.abs() > 3.0 * first_normalized.abs()
    {
        3.0 * first_secant
    } else {
        slope * slope_scale
    }
}
