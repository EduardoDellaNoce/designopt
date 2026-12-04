//! Functional mappings with caller-supplied interpolation curves.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::marker::PhantomData;

use ndarray::{ArrayD, ArrayView1, ArrayView2, ArrayViewD, Axis, Slice};

use crate::{
    BottomUpMapping, ContinuousVariableMapping, DesignOptError, FunctionalVariable,
    MappingResponse, Result,
};

/// A boxed, mutable interpolation curve over real arrays, which can borrow data for `'curve`.
///
/// The curve defines its own query and output shapes, extrapolation, and handling of nonfinite queries.
/// It need not be `Send` or `Sync`.
pub type FunctionalCurve<'curve> =
    Box<dyn for<'query> FnMut(ArrayViewD<'query, f64>) -> Result<ArrayD<f64>> + 'curve>;

/// A functional mapping whose curves come from a caller-supplied interpolation factory.
///
/// For each design row, the factory builds one curve per [`FunctionalVariable`] from the free and fixed
/// support values. The model `M` then evaluates the system with these curves. Create it with
/// [`ContinuousVariableMapping::with_interpolator_factory`]. The curve type `C` can be a concrete closure or a
/// boxed [`FunctionalCurve`]. Capture factory parameters in the factory closure.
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
    /// Combine a model, at least one variable, and an interpolation factory.
    ///
    /// Each factory call receives sorted finite support locations and their aligned finite values. The curve
    /// that it returns must own any data that it needs after the call. The model and the factory can borrow
    /// caller state. No callback must be `Send`, `Sync`, or `'static`.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for an empty variable list or a design width that overflows `usize`.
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

    /// Return the design row width: the total count of free interpolation nodes.
    pub fn n_discrete_values(&self) -> usize {
        self.dimension
    }

    /// Build one curve per variable for each design row: `result[row][variable]`.
    ///
    /// Fixed values replace coincident free values, as configured on each variable. An empty batch makes no
    /// factory call. A design with only fixed nodes takes zero input columns.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a nonfinite value or a row width other than
    /// [`n_discrete_values`](Self::n_discrete_values). Factory errors propagate unchanged; no native
    /// interpolation replaces a failed factory.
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

    /// Return the model and the factory. The variables are dropped.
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
    /// Replace the native interpolation with a caller-supplied factory. The model and the variables stay.
    ///
    /// The factory replaces the native interpolation method and extrapolation settings; capture such choices in
    /// the factory closure. The model then receives `&mut [Vec<C>]`: one curve per variable for each design row.
    ///
    /// # Errors
    ///
    /// The errors of [`ContinuousVariableMappingWithFactory::new`].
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
