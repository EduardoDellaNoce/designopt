//! Typed mapping adapters: [`MappingResult`], [`CallableMapping`], and [`SurrogateMapping`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{BottomUpMapping, DesignOptError, MappingResponse, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use serde::Serialize;

/// Optional performance and physical feasibility measure groups, with typed metadata, for a declared sample count.
///
/// Each group is a sample-major matrix: one row per design, one column per measure.
/// A group can be absent (`None`). An absent group differs from an available group with zero columns:
/// absent means that no source supplied the group, and zero columns means that the source has no measures.
/// The metadata has any type `M` that the caller chooses. Construction and conversion move the metadata
/// without inspecting or cloning it.
///
/// [`BottomUpMapping`] consumers need a [`MappingResponse`], which has no absent group.
/// [`into_response`](Self::into_response) is the bridge: it converts each absent group to zero columns.
/// [`CallableMapping`] and [`SurrogateMapping`] call it in their `BottomUpMapping::map` implementations
/// and keep the moved metadata for their `last_output` and `take_output` methods.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MappingResult<M = ()> {
    n_samples: usize,
    performance: Option<Array2<f64>>,
    physical_feasibility: Option<Array2<f64>>,
    metadata: Option<M>,
}

impl<M> MappingResult<M> {
    /// Check the groups against `n_samples` and store them with the metadata.
    ///
    /// Each available group must have `n_samples` rows. Zero columns and zero rows are valid.
    /// Values can be any real number or signed infinity, but not NaN.
    /// The count `n_samples` is kept when both groups are absent.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when `n_samples` exceeds `isize::MAX` (the ndarray axis limit),
    /// or when an available group has a different row count or contains NaN.
    pub fn new(
        n_samples: usize,
        performance: Option<Array2<f64>>,
        physical_feasibility: Option<Array2<f64>>,
        metadata: Option<M>,
    ) -> Result<Self> {
        if n_samples > isize::MAX as usize {
            return Err(DesignOptError::InvalidInput(
                "mapping sample count exceeds the signed axis domain".into(),
            ));
        }
        for values in [&performance, &physical_feasibility].into_iter().flatten() {
            if values.nrows() != n_samples || values.iter().any(|value| value.is_nan()) {
                return Err(DesignOptError::InvalidInput(
                    "mapping groups require the declared sample count and no NaN values".into(),
                ));
            }
        }
        Ok(Self {
            n_samples,
            performance,
            physical_feasibility,
            metadata,
        })
    }

    /// Return the declared sample count, also when both groups are absent.
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Return the performance group by reference, or `None` when it is absent.
    pub fn performance(&self) -> Option<&Array2<f64>> {
        self.performance.as_ref()
    }

    /// Return the physical feasibility group by reference, or `None` when it is absent.
    pub fn physical_feasibility(&self) -> Option<&Array2<f64>> {
        self.physical_feasibility.as_ref()
    }

    /// Return the metadata by reference, or `None` when the source supplied none.
    pub fn metadata(&self) -> Option<&M> {
        self.metadata.as_ref()
    }

    /// Convert this record to a [`MappingResponse`] and the moved metadata.
    ///
    /// Each absent group becomes a matrix with `n_samples` rows and zero columns.
    /// The response therefore loses the difference between absent and empty groups.
    /// Use this record directly when that difference matters.
    /// The metadata moves out, so `M` needs no `Clone`, `Send`, `Sync`, or `'static` bound.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MappingResponse::new`]. The checks in [`new`](Self::new) already exclude them.
    pub fn into_response(self) -> Result<(MappingResponse, Option<M>)> {
        Ok((
            MappingResponse::new(
                self.performance
                    .unwrap_or_else(|| Array2::zeros((self.n_samples, 0))),
                self.physical_feasibility
                    .unwrap_or_else(|| Array2::zeros((self.n_samples, 0))),
            )?,
            self.metadata,
        ))
    }
}

/// Output of a separate physical feasibility function: measure values and optional typed metadata.
///
/// [`CallableMapping::response`] checks the values when it uses this output.
#[derive(Debug, Clone, Serialize)]
pub struct MeasureOutput<M = ()> {
    /// Sample-major physical feasibility measures, one row per input design.
    /// NaN is invalid. Signed infinity is valid.
    pub values: Array2<f64>,
    /// Caller-selected metadata. It moves into [`CallableMappingMetadata`].
    pub metadata: Option<M>,
}

/// Metadata of one call that used the separate physical feasibility function.
#[derive(Debug, Clone, Serialize)]
pub struct CallableMappingMetadata<S, F> {
    /// Metadata of the system function, or `None` when it supplied none.
    pub system_function_metadata: Option<S>,
    /// Metadata of the separate physical feasibility function, or `None` when it supplied none.
    pub physical_feasibility_function_metadata: Option<F>,
}

/// Metadata of one [`CallableMapping`] call. The variant tells which source supplied physical feasibility.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CallableMappingResponseMetadata<S, F> {
    /// The system function or the default row supplied physical feasibility, or no source did.
    /// The value is the unchanged system metadata.
    System(S),
    /// The separate physical feasibility function supplied physical feasibility.
    /// The record holds the metadata of both functions, also when one or both are `None`.
    Combined(CallableMappingMetadata<S, F>),
}

// RBT-12 (Rust Basics Teaching): Separate input and stored lifetimes.
// for<'sample> requires a callable that accepts views for any valid input lifetime.
// This requirement is a higher-ranked lifetime bound; RBT-10 uses the same form with 'a.
// References stored inside the callback must remain valid for 'callback.
// The lifetime annotation does not extend their validity.
// CallableMapping owns its stored callback through Box; dyn hides the callback's concrete type.
// The impl block with CallableMapping::new selects 'static for the empty callback slot.
// S has no 'static bound and can still borrow caller state.
// FM = () gives feasibility metadata an empty-tuple default, called the unit type.

/// Separate physical feasibility function: finite sample-major designs in, [`MeasureOutput`] out.
pub type FeasibilityFunction<'callback, M> =
    dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MeasureOutput<M>> + 'callback;

/// A [`BottomUpMapping`] built from a system function, with optional physical feasibility sources.
///
/// The system function maps finite designs to a [`MappingResult`]. It computes the performance
/// measures and can also compute the physical feasibility measures. Some models compute physical
/// feasibility in a separate step, or not at all. This adapter takes physical feasibility from the first
/// available source, in this order of precedence:
///
/// 1. the physical feasibility group of the system function, also when it has zero columns;
/// 2. the separate physical feasibility function ([`with_feasibility_function`](Self::with_feasibility_function));
/// 3. the default row, repeated for each design ([`with_default_feasibility`](Self::with_default_feasibility)).
///
/// When no source applies, the group stays absent. A source with lower precedence is not used.
/// The functions are `FnMut` closures. Model parameters go in the closure captures, which can borrow
/// caller state. Measure values can contain signed infinity, but not NaN.
///
/// # Examples
///
/// ```
/// use designopt_core::ndarray::{ArrayView2, array};
/// use designopt_core::{CallableMapping, CallableMappingResponseMetadata, MappingResult, MeasureOutput};
///
/// // The system computes performance only, so the separate function supplies physical feasibility.
/// let system = |x: ArrayView2<'_, f64>| {
///     MappingResult::new(x.nrows(), Some(x.mapv(|v| v * v)), None, Some("system run"))
/// };
/// let feasibility = |x: ArrayView2<'_, f64>| {
///     Ok(MeasureOutput { values: x.mapv(|v| v - 1.0), metadata: None::<()> })
/// };
/// let mut mapping = CallableMapping::new(system).with_feasibility_function(feasibility);
/// let result = mapping.response(array![[0.5], [2.0]].view())?;
/// assert_eq!(result.performance(), Some(&array![[0.25], [4.0]]));
/// assert_eq!(result.physical_feasibility(), Some(&array![[-0.5], [1.0]]));
/// assert!(matches!(result.metadata(), Some(CallableMappingResponseMetadata::Combined(_))));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub struct CallableMapping<'callback, S, SM, FM = ()> {
    system_function: S,
    feasibility_function: Option<Box<FeasibilityFunction<'callback, FM>>>,
    default_feasibility: Option<Array1<f64>>,
    last_output: Option<CallableMappingResponseMetadata<SM, FM>>,
}

impl<S, SM> CallableMapping<'static, S, SM, ()>
where
    S: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<SM>>,
{
    /// Create a mapping from a system function, with no separate function and no default row.
    ///
    /// The system function can borrow caller state; it needs no `'static` bound.
    pub fn new(system_function: S) -> Self {
        Self {
            system_function,
            feasibility_function: None,
            default_feasibility: None,
            last_output: None,
        }
    }
}

impl<'callback, S, SM, FM> CallableMapping<'callback, S, SM, FM>
where
    S: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<SM>>,
{
    /// Set the default physical feasibility row, which is repeated for each design.
    ///
    /// `None` (the initial value) and an empty row mean no default.
    /// [`response`](Self::response) checks the row only when it uses it: NaN is invalid, signed infinity is valid.
    pub fn with_default_feasibility(mut self, default: Option<Array1<f64>>) -> Self {
        self.default_feasibility = default;
        self
    }

    /// Set the separate physical feasibility function, with metadata type `M`.
    ///
    /// The system function and the default row stay. The `last_output` metadata is cleared.
    /// The function can borrow caller state, independently of the system function.
    pub fn with_feasibility_function<'next, F, M>(
        self,
        function: F,
    ) -> CallableMapping<'next, S, SM, M>
    where
        F: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MeasureOutput<M>> + 'next,
    {
        CallableMapping {
            system_function: self.system_function,
            feasibility_function: Some(Box::new(function)),
            default_feasibility: self.default_feasibility,
            last_output: None,
        }
    }

    /// Evaluate the designs `samples` (one finite design per row) and keep absent groups absent.
    ///
    /// Physical feasibility comes from the source with the highest precedence (see [`CallableMapping`]).
    /// The metadata variant names that source. This call does not change `last_output`.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] when `samples` contains a non-finite value, or when the used
    ///   default row contains NaN or its repeated matrix exceeds addressable memory.
    /// - [`DesignOptError::Evaluation`] when the system result has a different sample count than `samples`,
    ///   or when the separate function returns a different row count or NaN.
    /// - Any error of the system function or the separate function, unchanged.
    pub fn response(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> Result<MappingResult<CallableMappingResponseMetadata<SM, FM>>> {
        validate_samples(samples)?;
        let result = (self.system_function)(samples)?;
        if result.n_samples != samples.nrows() {
            return Err(DesignOptError::Evaluation(
                "system mapping sample count must match input rows".into(),
            ));
        }
        if result.physical_feasibility.is_some() {
            return MappingResult::new(
                result.n_samples,
                result.performance,
                result.physical_feasibility,
                result.metadata.map(CallableMappingResponseMetadata::System),
            );
        }
        if let Some(function) = &mut self.feasibility_function {
            let output = function(samples)?;
            validate_group(&output.values, samples.nrows(), false)?;
            return MappingResult::new(
                result.n_samples,
                result.performance,
                Some(output.values),
                Some(CallableMappingResponseMetadata::Combined(
                    CallableMappingMetadata {
                        system_function_metadata: result.metadata,
                        physical_feasibility_function_metadata: output.metadata,
                    },
                )),
            );
        }
        let feasibility =
            repeat_default(self.default_feasibility.as_ref(), samples.nrows(), false)?;
        MappingResult::new(
            result.n_samples,
            result.performance,
            feasibility,
            result.metadata.map(CallableMappingResponseMetadata::System),
        )
    }

    /// Return the metadata of the last successful [`BottomUpMapping::map`] call, or `None`.
    pub fn last_output(&self) -> Option<&CallableMappingResponseMetadata<SM, FM>> {
        self.last_output.as_ref()
    }

    /// Move out the metadata of the last successful [`BottomUpMapping::map`] call. The metadata needs no `Clone`.
    pub fn take_output(&mut self) -> Option<CallableMappingResponseMetadata<SM, FM>> {
        self.last_output.take()
    }
}

impl<S, SM, FM> BottomUpMapping for CallableMapping<'_, S, SM, FM>
where
    S: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<SM>>,
{
    /// Call [`response`](CallableMapping::response), convert it with [`MappingResult::into_response`],
    /// and keep the metadata for [`last_output`](CallableMapping::last_output).
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let (response, metadata) = self.response(samples)?.into_response()?;
        self.last_output = metadata;
        Ok(response)
    }
}

/// One surrogate model prediction: the predicted mean values and the full model output.
///
/// The predictor chooses which part of its output is the mean. `output` keeps the full output,
/// for example a record with variances, as metadata. [`SurrogateMapping::response`] checks `values` when it uses them.
#[derive(Debug, Clone, Serialize)]
pub struct MappingPrediction<M> {
    /// Predicted sample-major mean values, one row per queried design. Values must be finite.
    pub values: Array2<f64>,
    /// Full model output or a caller-selected diagnostic record. It moves; it needs no `Clone`.
    pub output: M,
}

impl MappingPrediction<Array2<f64>> {
    /// Use a bare prediction matrix both as the mean values and as the model output.
    ///
    /// This copies the matrix once, because the two fields own their data.
    pub fn from_values(values: Array2<f64>) -> Self {
        Self {
            output: values.clone(),
            values,
        }
    }
}

/// Surrogate model predictor: finite sample-major designs in, [`MappingPrediction`] out.
pub type MappingPredictor<'callback, M> =
    dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<M>> + 'callback;

/// Metadata of one [`SurrogateMapping`] call: model outputs and skip masks.
#[derive(Debug, Clone, Serialize)]
pub struct SurrogateMappingMetadata<P, F> {
    /// Output of the performance model for the admitted designs.
    /// `None` when there is no model or when its trusted range skipped every design.
    pub performance_prediction_metadata: Option<P>,
    /// Output of the physical feasibility model for the admitted designs.
    /// `None` when there is no model or when its trusted range skipped every design.
    pub physical_feasibility_prediction_metadata: Option<F>,
    /// Skip mask of the performance model: one entry per design, `true` when its trusted range skipped
    /// the design. All `false` without a range. `None` when there is no model.
    pub performance_prediction_skipped: Option<Array1<bool>>,
    /// Skip mask of the physical feasibility model, with the same meaning.
    pub physical_feasibility_prediction_skipped: Option<Array1<bool>>,
}

/// A [`BottomUpMapping`] built from surrogate models of the performance and physical feasibility groups.
///
/// A surrogate model is a cheap approximation of an expensive system model, for example a regression model
/// fitted on simulation data. Each group has an optional model (a [`MappingPredictor`]) and an optional
/// default row. A model, when present, always supplies its group; the default row is then not used.
/// Without a model, the default row is repeated for each design. Without both, the group stays absent.
/// Predictions and used default rows must be finite.
///
/// A trusted range is a box of designs where a model is believed to be accurate, usually the region of
/// its training data. Designs outside the box are skipped: the model never receives them, and their rows
/// hold `+inf` in every column. The skip masks in [`SurrogateMappingMetadata`] record them.
/// A trusted range is a support heuristic, not a physical feasibility certificate.
///
/// A measure index selects and orders the prediction columns of one model, after the check of the full prediction.
///
/// A trusted range and a measure index act on model predictions only. Each needs the model of its group;
/// [`validate`](Self::validate) states the rule.
///
/// # Examples
///
/// ```
/// use designopt_core::ndarray::{ArrayView2, array};
/// use designopt_core::{MappingPrediction, SurrogateMapping};
///
/// // A model fitted on x in [0, 1] predicts y = 2 x. The design x = 3 is outside that range.
/// let model = |x: ArrayView2<'_, f64>| Ok(MappingPrediction::from_values(x.mapv(|v| 2.0 * v)));
/// let mut mapping = SurrogateMapping::new()
///     .with_performance_model(model)
///     .with_performance_trusted_range(Some(array![[0.0], [1.0]]))?;
/// let result = mapping.response(array![[0.5], [3.0]].view())?;
/// assert_eq!(result.performance(), Some(&array![[1.0], [f64::INFINITY]]));
/// assert!(result.physical_feasibility().is_none());
/// let metadata = result.metadata().unwrap();
/// assert_eq!(metadata.performance_prediction_skipped, Some(array![false, true]));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub struct SurrogateMapping<'callback, P = (), F = ()> {
    performance_model: Option<Box<MappingPredictor<'callback, P>>>,
    feasibility_model: Option<Box<MappingPredictor<'callback, F>>>,
    default_performance: Option<Array1<f64>>,
    default_feasibility: Option<Array1<f64>>,
    performance_trusted_range: Option<Array2<f64>>,
    feasibility_trusted_range: Option<Array2<f64>>,
    performance_measure_index: Option<Vec<usize>>,
    feasibility_measure_index: Option<Vec<usize>>,
    last_output: Option<SurrogateMappingMetadata<P, F>>,
}

impl SurrogateMapping<'static, (), ()> {
    /// Create a mapping with no model, no default row, no trusted range, and no measure index.
    ///
    /// Without further configuration, both groups stay absent.
    pub fn new() -> Self {
        Self {
            performance_model: None,
            feasibility_model: None,
            default_performance: None,
            default_feasibility: None,
            performance_trusted_range: None,
            feasibility_trusted_range: None,
            performance_measure_index: None,
            feasibility_measure_index: None,
            last_output: None,
        }
    }
}

impl Default for SurrogateMapping<'static, (), ()> {
    /// Same as [`SurrogateMapping::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl<'callback, P, F> SurrogateMapping<'callback, P, F> {
    /// Set the performance model, with output type `O`, and clear the `last_output` metadata.
    ///
    /// All other settings stay. The model can borrow caller state.
    pub fn with_performance_model<'next, M, O>(self, model: M) -> SurrogateMapping<'next, O, F>
    where
        'callback: 'next,
        M: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<O>> + 'next,
    {
        SurrogateMapping {
            performance_model: Some(Box::new(model)),
            feasibility_model: self.feasibility_model,
            default_performance: self.default_performance,
            default_feasibility: self.default_feasibility,
            performance_trusted_range: self.performance_trusted_range,
            feasibility_trusted_range: self.feasibility_trusted_range,
            performance_measure_index: self.performance_measure_index,
            feasibility_measure_index: self.feasibility_measure_index,
            last_output: None,
        }
    }

    /// Set the physical feasibility model, with output type `O`, and clear the `last_output` metadata.
    ///
    /// All other settings stay. The model can borrow caller state, independently of the performance model.
    pub fn with_feasibility_model<'next, M, O>(self, model: M) -> SurrogateMapping<'next, P, O>
    where
        'callback: 'next,
        M: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<O>> + 'next,
    {
        SurrogateMapping {
            performance_model: self.performance_model,
            feasibility_model: Some(Box::new(model)),
            default_performance: self.default_performance,
            default_feasibility: self.default_feasibility,
            performance_trusted_range: self.performance_trusted_range,
            feasibility_trusted_range: self.feasibility_trusted_range,
            performance_measure_index: self.performance_measure_index,
            feasibility_measure_index: self.feasibility_measure_index,
            last_output: None,
        }
    }

    /// Set the default performance row, which is repeated for each design when there is no performance model.
    ///
    /// `None` (the initial value) and an empty row mean no default; the group then stays absent.
    /// [`response`](Self::response) checks the row only when it uses it: the values must be finite.
    pub fn with_default_performance(mut self, default: Option<Array1<f64>>) -> Self {
        self.default_performance = default;
        self
    }

    /// Set the default physical feasibility row, with the rules of
    /// [`with_default_performance`](Self::with_default_performance).
    pub fn with_default_feasibility(mut self, default: Option<Array1<f64>>) -> Self {
        self.default_feasibility = default;
        self
    }

    /// Set the trusted range of the performance model and clear the `last_output` metadata.
    ///
    /// `range` has shape `(2, dimensions)`: the lower bounds in row 0, the upper bounds in row 1.
    /// The bounds are inclusive. Infinite bounds are valid. A reversed bound pair admits no design.
    /// `None` (the initial value) admits every design.
    /// [`response`](Self::response) checks that `dimensions` equals the design width.
    /// The range needs the performance model ([`validate`](Self::validate)), set before or after the range.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when `range` does not have two rows or contains NaN.
    pub fn with_performance_trusted_range(mut self, range: Option<Array2<f64>>) -> Result<Self> {
        self.performance_trusted_range =
            validate_trusted_range(range, "performance_trusted_range")?;
        self.last_output = None;
        Ok(self)
    }

    /// Set the trusted range of the physical feasibility model, with the rules of
    /// [`with_performance_trusted_range`](Self::with_performance_trusted_range).
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when `range` does not have two rows or contains NaN.
    pub fn with_feasibility_trusted_range(mut self, range: Option<Array2<f64>>) -> Result<Self> {
        self.feasibility_trusted_range =
            validate_trusted_range(range, "feasibility_trusted_range")?;
        self.last_output = None;
        Ok(self)
    }

    /// Set the measure index of the performance model and clear the `last_output` metadata.
    ///
    /// `None` (the initial value) keeps every prediction column. `Some(index)` keeps the zero-based
    /// columns `index`, in that order; a repeated entry repeats its column.
    /// [`response`](Self::response) checks that each entry is below the prediction width,
    /// also when the trusted range skips every design and only the zero-row query gives the width.
    /// The index needs the performance model ([`validate`](Self::validate)).
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] with `"performance_measure_index must be None or a nonempty index vector"`
    /// for an empty vector, because `None` already means every column.
    pub fn with_performance_measure_index(mut self, index: Option<Vec<usize>>) -> Result<Self> {
        self.performance_measure_index =
            validate_measure_index(index, "performance_measure_index")?;
        self.last_output = None;
        Ok(self)
    }

    /// Set the measure index of the physical feasibility model, with the rules of
    /// [`with_performance_measure_index`](Self::with_performance_measure_index).
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] with `"feasibility_measure_index must be None or a nonempty index vector"`
    /// for an empty vector.
    pub fn with_feasibility_measure_index(mut self, index: Option<Vec<usize>>) -> Result<Self> {
        self.feasibility_measure_index =
            validate_measure_index(index, "feasibility_measure_index")?;
        self.last_output = None;
        Ok(self)
    }

    /// Check that each group with a trusted range or a measure index also has a model.
    ///
    /// A range or an index acts on model predictions only, so without the model it would change nothing.
    /// The builders cannot check this rule, because a model can be set after the range or the index.
    /// [`response`](Self::response) calls this check first, before any model call.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for the first failed requirement, in this order:
    /// `"performance_trusted_range requires a performance model"`,
    /// `"feasibility_trusted_range requires a feasibility model"`,
    /// `"performance_measure_index requires a performance model"`, and
    /// `"feasibility_measure_index requires a feasibility model"`.
    pub fn validate(&self) -> Result<()> {
        let requirements = [
            (
                self.performance_trusted_range.is_some(),
                self.performance_model.is_some(),
                "performance_trusted_range requires a performance model",
            ),
            (
                self.feasibility_trusted_range.is_some(),
                self.feasibility_model.is_some(),
                "feasibility_trusted_range requires a feasibility model",
            ),
            (
                self.performance_measure_index.is_some(),
                self.performance_model.is_some(),
                "performance_measure_index requires a performance model",
            ),
            (
                self.feasibility_measure_index.is_some(),
                self.feasibility_model.is_some(),
                "feasibility_measure_index requires a feasibility model",
            ),
        ];
        for (configured, model, message) in requirements {
            if configured && !model {
                return Err(DesignOptError::InvalidInput(message.into()));
            }
        }
        Ok(())
    }

    /// Evaluate the designs `samples` (one finite design per row) with the models and default rows.
    ///
    /// Each model receives only the designs admitted by its trusted range, in their original order,
    /// and is called once per response. When the range admits no design, the model receives a zero-row
    /// query; its prediction gives the group width, and its output is discarded.
    /// The metadata is always present, also when both models are absent. This call does not change `last_output`.
    ///
    /// # Errors
    ///
    /// - The errors of [`validate`](Self::validate), checked first.
    /// - [`DesignOptError::InvalidInput`] when `samples` contains a non-finite value, when a trusted range
    ///   width differs from the design width, when a measure index entry is at or above the prediction width,
    ///   when a used default row contains a non-finite value, or when a group exceeds addressable memory.
    /// - [`DesignOptError::Evaluation`] when a prediction has a different row count than its query or a non-finite value.
    /// - Any error of a model, unchanged.
    pub fn response(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> Result<MappingResult<SurrogateMappingMetadata<P, F>>> {
        self.validate()?;
        validate_samples(samples)?;
        let performance = prediction_or_default(
            &mut self.performance_model,
            self.default_performance.as_ref(),
            self.performance_trusted_range.as_ref(),
            self.performance_measure_index
                .as_deref()
                .map(|index| (index, "performance_measure_index")),
            samples,
        )?;
        let feasibility = prediction_or_default(
            &mut self.feasibility_model,
            self.default_feasibility.as_ref(),
            self.feasibility_trusted_range.as_ref(),
            self.feasibility_measure_index
                .as_deref()
                .map(|index| (index, "feasibility_measure_index")),
            samples,
        )?;
        MappingResult::new(
            samples.nrows(),
            performance.measure,
            feasibility.measure,
            Some(SurrogateMappingMetadata {
                performance_prediction_metadata: performance.output,
                physical_feasibility_prediction_metadata: feasibility.output,
                performance_prediction_skipped: performance.skipped,
                physical_feasibility_prediction_skipped: feasibility.skipped,
            }),
        )
    }

    /// Return the metadata of the last successful [`BottomUpMapping::map`] call, or `None`.
    pub fn last_output(&self) -> Option<&SurrogateMappingMetadata<P, F>> {
        self.last_output.as_ref()
    }

    /// Move out the metadata of the last successful [`BottomUpMapping::map`] call. The model outputs need no `Clone`.
    pub fn take_output(&mut self) -> Option<SurrogateMappingMetadata<P, F>> {
        self.last_output.take()
    }
}

impl<P, F> BottomUpMapping for SurrogateMapping<'_, P, F> {
    /// Call [`response`](SurrogateMapping::response), convert it with [`MappingResult::into_response`],
    /// and keep the metadata for [`last_output`](SurrogateMapping::last_output).
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let (response, metadata) = self.response(samples)?.into_response()?;
        self.last_output = metadata;
        Ok(response)
    }
}

/// Require finite real design coordinates before invoking any typed model callback.
fn validate_samples(samples: ArrayView2<'_, f64>) -> Result<()> {
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "mapping design samples must be finite".into(),
        ));
    }
    Ok(())
}

/// Validate one already-shaped measure group against its sample count and physical or predictive numerical domain.
/// Return an evaluation error for a row mismatch or NaN. When `finite` is true, also reject signed infinity.
fn validate_group(values: &Array2<f64>, rows: usize, finite: bool) -> Result<()> {
    if values.nrows() != rows
        || values
            .iter()
            .any(|value| value.is_nan() || (finite && !value.is_finite()))
    {
        return Err(DesignOptError::Evaluation(
            if finite {
                "predicted groups must be finite and have one row per input design"
            } else {
                "mapping groups must contain no NaN and have one row per input design"
            }
            .into(),
        ));
    }
    Ok(())
}

/// Repeat an optional configured row, preserving absent or empty defaults and validating only defaults actually used.
/// Return a rows-by-default-width matrix or None. Always reject NaN; require finite values when `finite` is true.
fn repeat_default(
    default: Option<&Array1<f64>>,
    rows: usize,
    finite: bool,
) -> Result<Option<Array2<f64>>> {
    let Some(default) = default.filter(|values| !values.is_empty()) else {
        return Ok(None);
    };
    if default
        .iter()
        .any(|value| value.is_nan() || (finite && !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            if finite {
                "used surrogate defaults must contain only finite values"
            } else {
                "used callable defaults must not contain NaN"
            }
            .into(),
        ));
    }
    if rows > isize::MAX as usize
        || rows
            .checked_mul(default.len())
            .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "repeated mapping default exceeds addressable memory".into(),
        ));
    }
    Ok(Some(Array2::from_shape_fn(
        (rows, default.len()),
        |(_, column)| default[column],
    )))
}

/// Validate an owned two-row trusted range without NaN. Reversed and infinite bounds intentionally admit empty or unbounded ranges.
fn validate_trusted_range(range: Option<Array2<f64>>, name: &str) -> Result<Option<Array2<f64>>> {
    if range
        .as_ref()
        .is_some_and(|range| range.nrows() != 2 || range.iter().any(|value| value.is_nan()))
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be a (2, dimensions) [lower; upper] range without NaN"
        )));
    }
    Ok(range)
}

/// Validate an optional measure index: `None` keeps every column, and an empty vector is an input error.
fn validate_measure_index(index: Option<Vec<usize>>, name: &str) -> Result<Option<Vec<usize>>> {
    if index.as_ref().is_some_and(Vec::is_empty) {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be None or a nonempty index vector"
        )));
    }
    Ok(index)
}

/// Keep the columns `index` of a validated prediction, in order, or return the prediction unchanged.
/// An index at or above the prediction width is an input error that names the index field.
fn select_columns(values: Array2<f64>, index: Option<(&[usize], &str)>) -> Result<Array2<f64>> {
    let Some((index, name)) = index else {
        return Ok(values);
    };
    if index.iter().any(|&column| column >= values.ncols()) {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} selects a column outside the prediction width"
        )));
    }
    Ok(values.select(Axis(1), index))
}

/// One prepared prediction group keeps its mean rows, model evidence, and skipped-design mask together.
struct PredictionGroup<M> {
    measure: Option<Array2<f64>>,
    output: Option<M>,
    skipped: Option<Array1<bool>>,
}

/// Predict only rows admitted by a model's trusted range and restore their original row positions.
/// Return optional sample-major means, original admitted-row metadata, and a per-design skip mask.
/// Missing models use finite defaults and have no mask. All-skipped models receive a zero-row query for their output width.
/// An optional measure index (with its field name) selects the columns of the validated prediction; the
/// zero-row prediction of an all-skipped model also declares the width for this selection. Defaults are
/// never indexed: `SurrogateMapping::validate` requires the model of an index.
fn prediction_or_default<M>(
    model: &mut Option<Box<MappingPredictor<'_, M>>>,
    default: Option<&Array1<f64>>,
    trusted_range: Option<&Array2<f64>>,
    measure_index: Option<(&[usize], &str)>,
    samples: ArrayView2<'_, f64>,
) -> Result<PredictionGroup<M>> {
    let Some(model) = model else {
        return Ok(PredictionGroup {
            measure: repeat_default(default, samples.nrows(), true)?,
            output: None,
            skipped: None,
        });
    };
    let Some(range) = trusted_range else {
        let prediction = model(samples)?;
        validate_group(&prediction.values, samples.nrows(), true)?;
        return Ok(PredictionGroup {
            measure: Some(select_columns(prediction.values, measure_index)?),
            output: Some(prediction.output),
            skipped: Some(Array1::from_elem(samples.nrows(), false)),
        });
    };
    if range.ncols() != samples.ncols() {
        return Err(DesignOptError::InvalidInput(
            "a model's trusted range must have one column per design coordinate".into(),
        ));
    }
    // Applicability depends only on the input coordinates. Never attempt an unsupported prediction.
    let skipped = Array1::from_iter(samples.rows().into_iter().map(|row| {
        row.iter().enumerate().any(|(coordinate, &value)| {
            value < range[(0, coordinate)] || value > range[(1, coordinate)]
        })
    }));
    let admitted: Vec<usize> = (0..samples.nrows()).filter(|&row| !skipped[row]).collect();
    let query = samples.select(Axis(0), &admitted);
    let prediction = model(query.view())?;
    validate_group(&prediction.values, admitted.len(), true)?;
    // The zero-row prediction of an all-skipped query still declares the width for the selection.
    let selected = select_columns(prediction.values, measure_index)?;
    if samples
        .nrows()
        .checked_mul(selected.ncols())
        .and_then(|size| size.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "trusted prediction groups exceed addressable memory".into(),
        ));
    }
    let mut values = Array2::from_elem((samples.nrows(), selected.ncols()), f64::INFINITY);
    for (local, &row) in admitted.iter().enumerate() {
        values.row_mut(row).assign(&selected.row(local));
    }
    let output = if admitted.is_empty() {
        None
    } else {
        Some(prediction.output)
    };
    Ok(PredictionGroup {
        measure: Some(values),
        output,
        skipped: Some(skipped),
    })
}
