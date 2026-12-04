//! Bottom-up mappings: response models, fixed variables, and conversion to deficits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;

use crate::conversion::PreparedDeficitConversion;
use crate::{DeficitConversionPolicy, DesignEvaluation, DesignEvaluator, DesignOptError, Result};

/// Response measures of a model, one design per row, in the performance and physical feasibility groups.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MappingResponse {
    performance_measure: Array2<f64>,
    physical_feasibility_measure: Array2<f64>,
}

impl MappingResponse {
    /// Combine two measure groups with equal row counts.
    ///
    /// Zero-column groups are valid. Positive infinity rejects a design: [`MappedDesignEvaluator`] turns it into
    /// a positive-infinity deficit.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for different row counts or a NaN value.
    pub fn new(
        performance_measure: Array2<f64>,
        physical_feasibility_measure: Array2<f64>,
    ) -> Result<Self> {
        if performance_measure.nrows() != physical_feasibility_measure.nrows()
            || performance_measure
                .iter()
                .chain(physical_feasibility_measure.iter())
                .any(|value| value.is_nan())
        {
            return Err(DesignOptError::InvalidInput(
                "response groups require equal row counts and no NaN values".into(),
            ));
        }
        Ok(Self {
            performance_measure,
            physical_feasibility_measure,
        })
    }

    /// Combine two groups that the caller already checked: equal row counts and no NaN value.
    pub(crate) fn from_checked(
        performance_measure: Array2<f64>,
        physical_feasibility_measure: Array2<f64>,
    ) -> Self {
        debug_assert_eq!(
            performance_measure.nrows(),
            physical_feasibility_measure.nrows()
        );
        Self {
            performance_measure,
            physical_feasibility_measure,
        }
    }

    /// Return sample-major performance measures without copying them.
    pub fn performance_measure(&self) -> &Array2<f64> {
        &self.performance_measure
    }

    /// Return sample-major physical feasibility measures without copying them.
    pub fn physical_feasibility_measure(&self) -> &Array2<f64> {
        &self.physical_feasibility_measure
    }

    /// Return the row count of both groups.
    pub fn n_samples(&self) -> usize {
        self.performance_measure.nrows()
    }
}

/// A model that maps finite design rows to response measures (a bottom-up mapping).
///
/// Every closure `FnMut(ArrayView2<f64>) -> Result<MappingResponse>` implements it.
pub trait BottomUpMapping {
    /// Return one response row per design row, or the failure of the model.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse>;
}

impl<F> BottomUpMapping for F
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<MappingResponse>,
{
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        self(samples)
    }
}

/// A mapping that inserts fixed coordinate values before it calls a base mapping.
///
/// The full design has one entry per coordinate: `Some(value)` fixes the coordinate, and `None` takes the
/// next input column. The adapter takes only the free columns as input.
pub struct FixedVariableMapping<M> {
    mapping: M,
    coordinates: Vec<Option<f64>>,
    free_dimension: usize,
}

/// Design data without the fixed coordinates: the output of [`FixedVariableMapping::transform_design_data`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FixedVariableDesignData {
    /// Free lower bounds, or `None` when the input was absent or empty.
    pub lower_bound: Option<Array1<f64>>,
    /// Free upper bounds, or `None` when the input was absent or empty.
    pub upper_bound: Option<Array1<f64>>,
    /// Free part of the initial design, or `None` when the input was absent or empty.
    pub initial_design: Option<Array1<f64>>,
    /// Component groups as free-coordinate indices. Fixed entries are removed; order, repetitions, and empty
    /// groups stay.
    pub component_indices: Vec<Vec<usize>>,
}

impl<M> FixedVariableMapping<M> {
    /// Wrap `mapping` with one `Option` per full coordinate.
    ///
    /// All coordinates can be fixed; the adapter then takes zero input columns.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for an empty list or a nonfinite fixed value.
    pub fn new(mapping: M, coordinates: Vec<Option<f64>>) -> Result<Self> {
        if coordinates.is_empty() || coordinates.iter().flatten().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "fixed-variable coordinates must be nonempty with finite fixed values".into(),
            ));
        }
        let free_dimension = coordinates.iter().filter(|value| value.is_none()).count();
        Ok(Self {
            mapping,
            coordinates,
            free_dimension,
        })
    }

    /// Return the number of free coordinates: the input width.
    pub fn free_dimension(&self) -> usize {
        self.free_dimension
    }

    /// Wrap `mapping` with a fixed-coordinate mask and the values of its true entries, in order.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for an empty mask, a value count other than the true count, or a nonfinite
    /// value.
    pub fn from_mask(
        mapping: M,
        is_fixed: ArrayView1<'_, bool>,
        fixed_values: ArrayView1<'_, f64>,
    ) -> Result<Self> {
        if is_fixed.is_empty()
            || is_fixed.iter().filter(|fixed| **fixed).count() != fixed_values.len()
        {
            return Err(DesignOptError::InvalidInput(
                "fixed-variable mask must be nonempty with one value for each true entry".into(),
            ));
        }
        let mut values = fixed_values.iter();
        let coordinates = is_fixed
            .iter()
            .map(|fixed| if *fixed { values.next().copied() } else { None })
            .collect();
        Self::new(mapping, coordinates)
    }

    /// Return the zero-based full indices of the free coordinates, in increasing order.
    pub fn free_indices(&self) -> Vec<usize> {
        self.coordinates
            .iter()
            .enumerate()
            .filter_map(|(index, fixed)| fixed.is_none().then_some(index))
            .collect()
    }

    /// Keep the free entries of full lower and upper bounds.
    ///
    /// The function does not check the bound order or whether the fixed values lie inside the bounds. With all
    /// coordinates fixed, it returns two empty vectors.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a nonfinite value or a length other than the full dimension.
    pub fn reduce_bounds(
        &self,
        lower: ArrayView1<'_, f64>,
        upper: ArrayView1<'_, f64>,
    ) -> Result<(Array1<f64>, Array1<f64>)> {
        Ok((
            self.reduce_vector(lower, "lower bounds")?,
            self.reduce_vector(upper, "upper bounds")?,
        ))
    }

    /// Remove the fixed coordinates from optional full design vectors and zero-based component groups.
    ///
    /// An absent or empty vector gives `None`. With all coordinates fixed, a supplied vector gives an empty vector.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a supplied vector that is not finite or not of the full dimension, or a
    /// group index outside the full dimension.
    pub fn transform_design_data(
        &self,
        lower_bound: Option<ArrayView1<'_, f64>>,
        upper_bound: Option<ArrayView1<'_, f64>>,
        initial_design: Option<ArrayView1<'_, f64>>,
        component_indices: &[Vec<usize>],
    ) -> Result<FixedVariableDesignData> {
        let optional = |values: Option<ArrayView1<'_, f64>>,
                        name: &str|
         -> Result<Option<Array1<f64>>> {
            match values {
                Some(values) if !values.is_empty() => self.reduce_vector(values, name).map(Some),
                _ => Ok(None),
            }
        };
        let mut forward = vec![None; self.coordinates.len()];
        for (reduced, full) in self.free_indices().into_iter().enumerate() {
            forward[full] = Some(reduced);
        }
        let mut components = Vec::with_capacity(component_indices.len());
        for group in component_indices {
            if group.iter().any(|index| *index >= self.coordinates.len()) {
                return Err(DesignOptError::InvalidInput(
                    "component index lies outside the full fixed-variable design".into(),
                ));
            }
            components.push(group.iter().filter_map(|index| forward[*index]).collect());
        }
        Ok(FixedVariableDesignData {
            lower_bound: optional(lower_bound, "lower bounds")?,
            upper_bound: optional(upper_bound, "upper bounds")?,
            initial_design: optional(initial_design, "initial design")?,
            component_indices: components,
        })
    }

    /// Check one full design vector and keep its free entries.
    fn reduce_vector(&self, values: ArrayView1<'_, f64>, name: &str) -> Result<Array1<f64>> {
        if values.len() != self.coordinates.len() || values.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be finite and match the full fixed-variable dimension"
            )));
        }
        Ok(Array1::from_iter(
            self.free_indices().into_iter().map(|index| values[index]),
        ))
    }

    /// Insert the fixed values into free-coordinate rows and return the full design rows.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a nonfinite value or a width other than
    /// [`free_dimension`](Self::free_dimension).
    pub fn expand(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if samples.ncols() != self.free_dimension || samples.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "reduced samples require finite values and the free-coordinate width".into(),
            ));
        }
        let mut full = Array2::zeros((samples.nrows(), self.coordinates.len()));
        let mut free_column = 0;
        for (column, coordinate) in self.coordinates.iter().enumerate() {
            if let Some(value) = coordinate {
                full.column_mut(column).fill(*value);
            } else {
                full.column_mut(column).assign(&samples.column(free_column));
                free_column += 1;
            }
        }
        Ok(full)
    }

    /// Return the base mapping. The fixed values are dropped.
    pub fn into_inner(self) -> M {
        self.mapping
    }
}

impl<M: BottomUpMapping> BottomUpMapping for FixedVariableMapping<M> {
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let full = self.expand(samples)?;
        let response = self.mapping.map(full.view())?;
        if response.n_samples() != samples.nrows() {
            return Err(DesignOptError::Evaluation(
                "base mapping returned a different sample row count".into(),
            ));
        }
        Ok(response)
    }
}

/// Diagnostics of a [`MappedDesignEvaluator`], over its successful calls since diagnostics were enabled.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MappingDiagnostics {
    /// Number of successful calls, also calls with zero rows.
    pub evaluations: usize,
    /// Number of converted rows.
    pub samples: usize,
    /// Model and conversion time in seconds.
    pub elapsed_seconds: f64,
    /// Response measures of the most recent successful call.
    pub last_response: Option<MappingResponse>,
}

/// A [`DesignEvaluator`] that calls a [`BottomUpMapping`] and converts each response group to deficits.
///
/// A positive-infinity measure gives a positive-infinity deficit, also for an inactive or lower-only limit, so
/// the model can reject a design.
pub struct MappedDesignEvaluator<M> {
    mapping: M,
    performance_conversion: PreparedDeficitConversion,
    physical_conversion: PreparedDeficitConversion,
    diagnostics: Option<MappingDiagnostics>,
}

impl<M> MappedDesignEvaluator<M> {
    /// Combine a mapping with the conversion policies of the performance and physical feasibility groups.
    ///
    /// The function checks both policies before any model call. A policy cannot normalize with the observed
    /// measures (`normalize_with_measure`), because each batch would then redefine the requirement scales. To keep
    /// scales estimated from fixed training data, give explicit factors. Changed requirements need a new evaluator.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for `normalize_with_measure` or an invalid policy.
    pub fn new(
        mapping: M,
        performance_policy: DeficitConversionPolicy,
        physical_policy: DeficitConversionPolicy,
    ) -> Result<Self> {
        if performance_policy.normalize_with_measure || physical_policy.normalize_with_measure {
            return Err(DesignOptError::InvalidInput(
                "mapped evaluators require batch-independent normalization factors".into(),
            ));
        }
        let performance_conversion = PreparedDeficitConversion::new(&performance_policy)?;
        let physical_conversion = PreparedDeficitConversion::new(&physical_policy)?;
        Ok(Self {
            mapping,
            performance_conversion,
            physical_conversion,
            diagnostics: None,
        })
    }

    /// Enable [`MappingDiagnostics`] with fresh counts, or disable and clear them.
    ///
    /// Tradeoff: diagnostics keep the latest response matrices, which costs memory.
    pub fn set_diagnostics(&mut self, enabled: bool) {
        self.diagnostics = enabled.then(MappingDiagnostics::default);
    }

    /// Return the diagnostics, or `None` when they are disabled.
    pub fn diagnostics(&self) -> Option<&MappingDiagnostics> {
        self.diagnostics.as_ref()
    }

    /// Return the base mapping. The policies and diagnostics are dropped.
    pub fn into_inner(self) -> M {
        self.mapping
    }
}

impl<M: BottomUpMapping> DesignEvaluator for MappedDesignEvaluator<M> {
    /// Map finite design rows and convert both response groups to deficits.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        if samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "mapping samples must be finite".into(),
            ));
        }
        let started = Instant::now();
        let response = self.mapping.map(samples)?;
        if response.n_samples() != samples.nrows() {
            return Err(DesignOptError::Evaluation(
                "mapping returned a different sample row count".into(),
            ));
        }
        let mut performance = self
            .performance_conversion
            .convert(response.performance_measure().view())?
            .0;
        let mut physical = self
            .physical_conversion
            .convert(response.physical_feasibility_measure().view())?
            .0;
        // A mapping uses positive infinity for model rejection, even under inactive or lower-only limits.
        for (deficit, measure) in performance
            .iter_mut()
            .zip(response.performance_measure().iter())
        {
            if *measure == f64::INFINITY {
                *deficit = f64::INFINITY;
            }
        }
        for (deficit, measure) in physical
            .iter_mut()
            .zip(response.physical_feasibility_measure().iter())
        {
            if *measure == f64::INFINITY {
                *deficit = f64::INFINITY;
            }
        }
        let evaluation = DesignEvaluation::new(performance, physical)?;
        if let Some(diagnostics) = &mut self.diagnostics {
            diagnostics.evaluations += 1;
            diagnostics.samples += samples.nrows();
            diagnostics.elapsed_seconds += started.elapsed().as_secs_f64();
            diagnostics.last_response = Some(response);
        }
        Ok(evaluation)
    }
}
