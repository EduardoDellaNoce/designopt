//! Caller-owned interpolation factories construct mutable functional variables without changing native interpolation defaults.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::marker::PhantomData;

use ndarray::{ArrayD, ArrayView1, ArrayView2, ArrayViewD, Axis, Slice};

use crate::{
    BottomUpMapping, ContinuousVariableMapping, DesignOptError, FunctionalVariable,
    MappingResponse, Result,
};

/// A boxed mutable real-array interpolation function, with an optional borrowed lifetime and no thread-safety restriction.
/// Query and output shapes, extrapolation, and nonfinite query values follow the caller's interpolation rule.
/// This representation supplies no numerical guarantees beyond the curve's own `Result` contract.
pub type FunctionalCurve<'curve> =
    Box<dyn for<'query> FnMut(ArrayViewD<'query, f64>) -> Result<ArrayD<f64>> + 'curve>;

/// Reconstruct caller-defined mutable curves from free and prescribed support values, then evaluate a mutable system model.
/// Factory parameters can be captured by its closure. Curve types can be concrete closures or boxed `FunctionalCurve` values.
pub struct ContinuousVariableMappingWithFactory<M, F, C> {
    mapping: M,
    factory: F,
    variables: Vec<FunctionalVariable>,
    dimension: usize,
    curve_type: PhantomData<fn() -> C>,
}

impl<M, F, C> ContinuousVariableMappingWithFactory<M, F, C>
where
    F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>) -> Result<C>,
    C: for<'a> FnMut(ArrayViewD<'a, f64>) -> Result<ArrayD<f64>>,
{
    /// Construct a functional adapter from one or more validated variables and a mutable interpolation factory.
    /// Each factory call receives sorted finite support locations and their aligned finite values.
    /// Its returned curve owns any data it needs after that call. The model and factory can borrow caller state.
    /// No callback requires `Send`, `Sync`, or a static lifetime.
    pub fn new(mapping: M, variables: Vec<FunctionalVariable>, factory: F) -> Result<Self> {
        if variables.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "custom functional mapping requires at least one variable".into(),
            ));
        }
        let dimension = variables
            .iter()
            .try_fold(0usize, |count, variable| {
                count.checked_add(variable.free_locations().len())
            })
            .ok_or_else(|| {
                DesignOptError::InvalidInput("custom functional design dimension overflowed".into())
            })?;
        Ok(Self {
            mapping,
            factory,
            variables,
            dimension,
            curve_type: PhantomData,
        })
    }

    /// Return the finite design row width required by the remaining free interpolation nodes.
    pub fn n_discrete_values(&self) -> usize {
        self.dimension
    }

    /// Build one mutable custom curve per variable for each finite dimension-matching input row.
    /// Fixed values replace coincident free values according to the validated variable configuration.
    /// Empty sample batches make no factory calls. All-fixed designs accept zero input columns.
    /// Factory errors propagate unchanged; no native interpolation fallback replaces a failed caller rule.
    pub fn build_functions(&mut self, samples: ArrayView2<'_, f64>) -> Result<Vec<Vec<C>>> {
        if samples.ncols() != self.dimension || samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "custom functional samples must be finite and match the remaining free-node width"
                    .into(),
            ));
        }
        let mut result = Vec::with_capacity(samples.nrows());
        for row in samples.rows() {
            let mut functions = Vec::with_capacity(self.variables.len());
            let mut start = 0;
            for variable in &self.variables {
                let end = start + variable.free_locations().len();
                let (locations, values) = variable
                    .interpolation_support(row.slice_axis(Axis(0), Slice::from(start..end)))?;
                functions.push((self.factory)(locations.view(), values.view())?);
                start = end;
            }
            result.push(functions);
        }
        Ok(result)
    }

    /// Return the original model and mutable interpolation factory, consuming the adapter and its node configuration.
    pub fn into_parts(self) -> (M, F) {
        (self.mapping, self.factory)
    }
}

impl<M, F, C> BottomUpMapping for ContinuousVariableMappingWithFactory<M, F, C>
where
    M: FnMut(&mut [Vec<C>]) -> Result<MappingResponse>,
    F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>) -> Result<C>,
    C: for<'a> FnMut(ArrayViewD<'a, f64>) -> Result<ArrayD<f64>>,
{
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let mut functions = self.build_functions(samples)?;
        let response = (self.mapping)(&mut functions)?;
        if response.n_samples() != samples.nrows() {
            return Err(DesignOptError::Evaluation(
                "custom functional model must return one physical response row per input design"
                    .into(),
            ));
        }
        Ok(response)
    }
}

impl<M> ContinuousVariableMapping<M> {
    /// Select a caller-owned interpolation factory while preserving the original model and validated nodal configuration.
    /// Factory arguments replace the native method and extrapolation settings; capture those choices in the callback when needed.
    /// The resulting mutable model receives mutable vectors of caller-defined real-array curves.
    pub fn with_interpolator_factory<F, C>(
        self,
        factory: F,
    ) -> Result<ContinuousVariableMappingWithFactory<M, F, C>>
    where
        F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>) -> Result<C>,
        C: for<'a> FnMut(ArrayViewD<'a, f64>) -> Result<ArrayD<f64>>,
    {
        let (mapping, variables) = self.into_functional_parts();
        ContinuousVariableMappingWithFactory::new(mapping, variables, factory)
    }
}
