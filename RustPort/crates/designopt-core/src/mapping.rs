//! Compose native response models with fixed variables and requirement conversion.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;

use crate::conversion::PreparedDeficitConversion;
use crate::{DeficitConversionPolicy, DesignEvaluation, DesignEvaluator, DesignOptError, Result};

/// Physical response measures with one sample per row and two requirement groups.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MappingResponse {
    performance_measure: Array2<f64>,
    physical_feasibility_measure: Array2<f64>,
}

impl MappingResponse {
    /// Construct response groups with equal row counts and no NaN values.
    /// Empty groups and signed infinity signals are valid. Return an error for invalid shapes or values.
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

    /// Return sample-major performance measures without copying them.
    pub fn performance_measure(&self) -> &Array2<f64> {
        &self.performance_measure
    }

    /// Return sample-major physical feasibility measures without copying them.
    pub fn physical_feasibility_measure(&self) -> &Array2<f64> {
        &self.physical_feasibility_measure
    }

    /// Return the shared response row count.
    pub fn n_samples(&self) -> usize {
        self.performance_measure.nrows()
    }
}

/// A mutable native model that maps finite design rows to physical response measures.
pub trait BottomUpMapping {
    /// Evaluate one response row per input design row, or return a typed model failure.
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

/// Insert prescribed coordinates before evaluating a base model.
/// Each `Some(value)` is fixed. Each `None` consumes the next input coordinate.
pub struct FixedVariableMapping<M> {
    mapping: M,
    coordinates: Vec<Option<f64>>,
    free_dimension: usize,
}

/// Full-design vectors and component indices after removing prescribed fixed coordinates.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FixedVariableDesignData {
    /// Reduced lower bounds, or unavailable when the supplied input was absent or empty.
    pub lower_bound: Option<Array1<f64>>,
    /// Reduced upper bounds, or unavailable when the supplied input was absent or empty.
    pub upper_bound: Option<Array1<f64>>,
    /// Reduced starting design, or unavailable when the supplied input was absent or empty.
    pub initial_design: Option<Array1<f64>>,
    /// Reduced component groups. Fixed entries are removed; order, repetitions, and empty groups remain present.
    pub component_indices: Vec<Vec<usize>>,
}

impl<M> FixedVariableMapping<M> {
    /// Construct an adapter from a nonempty full-coordinate list and a base mapping.
    /// Fixed values must be finite. All coordinates can be fixed, leaving zero free input columns.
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

    /// Return the number of independent input coordinates after removing fixed variables.
    pub fn free_dimension(&self) -> usize {
        self.free_dimension
    }

    /// Construct a full-coordinate adapter from a nonempty Boolean fixed-coordinate mask and aligned finite fixed values.
    /// True entries consume the next fixed value. False entries remain free, in increasing full-coordinate order.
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

    /// Return original free-coordinate indices in increasing order, starting at zero.
    pub fn free_indices(&self) -> Vec<usize> {
        self.coordinates
            .iter()
            .enumerate()
            .filter_map(|(index, fixed)| fixed.is_none().then_some(index))
            .collect()
    }

    /// Remove fixed columns from two finite full-design vectors and return ordered free-coordinate vectors.
    /// Inputs must match the full dimension. The caller owns bound ordering and fixed-coordinate feasibility checks.
    /// An all-fixed adapter returns two empty vectors, since no free coordinates remain.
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

    /// Remove fixed coordinates from optional full-design vectors and zero-based component groups.
    /// Finite nonempty vectors must have the full dimension. Absent or empty inputs remain unavailable.
    /// A supplied vector on an all-fixed adapter becomes an available empty vector.
    /// Group indices must lie in the full dimension. Remove fixed indices, then retain free-index order and repetitions.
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

    /// Validate one finite full-design vector and retain its free-coordinate entries in increasing order.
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

    /// Reconstruct full design rows from finite reduced-coordinate rows.
    /// Return an error when the input width does not equal `free_dimension`.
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

    /// Return the base mapping, consuming the adapter and its fixed-coordinate configuration.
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

/// Optional evidence retained by a mapped evaluator after successful evaluations.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MappingDiagnostics {
    /// Number of successful calls, including calls with zero sample rows.
    pub evaluations: usize,
    /// Total number of successfully converted sample rows.
    pub samples: usize,
    /// Accumulated successful model and conversion time in seconds.
    pub elapsed_seconds: f64,
    /// Physical responses from the most recent successful call.
    pub last_response: Option<MappingResponse>,
}

/// Evaluate a physical response model and convert each response group to signed deficits.
/// Positive-infinity model responses explicitly reject designs, independently of active limits.
/// Construction checks and owns both conversion policies before any model call.
pub struct MappedDesignEvaluator<M> {
    mapping: M,
    performance_conversion: PreparedDeficitConversion,
    physical_conversion: PreparedDeficitConversion,
    diagnostics: Option<MappingDiagnostics>,
}

impl<M> MappedDesignEvaluator<M> {
    /// Construct an evaluator with separate performance and physical conversion policies.
    /// Reject observed-scale normalization because stochastic batches must not redefine requirement scales.
    /// Use explicit factors to retain scales estimated from a fixed training data set.
    /// Check limits, factors, effective side-weight widths, and all supplied weight values before any model call.
    /// Return an owned evaluator or an input error. Changed requirements need a new evaluator.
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

    /// Enable optional timing, counts, and latest physical-response retention, or clear this information.
    /// Enabling diagnostics starts fresh counts. Retaining response matrices consumes additional memory.
    pub fn set_diagnostics(&mut self, enabled: bool) {
        self.diagnostics = enabled.then(MappingDiagnostics::default);
    }

    /// Return retained diagnostics, or `None` when diagnostics are disabled.
    pub fn diagnostics(&self) -> Option<&MappingDiagnostics> {
        self.diagnostics.as_ref()
    }

    /// Return the base mapping, consuming the evaluator and its policies and diagnostics.
    pub fn into_inner(self) -> M {
        self.mapping
    }
}

impl<M: BottomUpMapping> DesignEvaluator for MappedDesignEvaluator<M> {
    /// Evaluate finite sample-major designs and convert aligned response rows with prepared settings.
    /// Return signed deficits for both response groups, preserving positive-infinity model rejection.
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
