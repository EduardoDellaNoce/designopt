//! Prediction capabilities and shared training-data checks.

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};

/// What a predicted standard deviation describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum UncertaintyKind {
    /// Uncertainty of the modeled response function itself (latent uncertainty).
    Latent,
    /// Latent uncertainty plus the modeled independent observation noise: the spread of a new observation.
    Response,
}

/// Predicted means and optional standard deviations, one row per query design and one column per output.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Prediction {
    /// Finite predicted means.
    pub mean: Array2<f64>,
    /// Finite, nonnegative standard deviations with the shape of `mean`. `None` means that the model does not
    /// know its uncertainty; zero means a known, exact prediction.
    pub standard_deviation: Option<Array2<f64>>,
    /// What the standard deviations describe. `None` when the model does not state it; then
    /// `standard_deviation` can still be present.
    pub uncertainty_kind: Option<UncertaintyKind>,
}

impl Prediction {
    /// Create a checked prediction.
    ///
    /// # Errors
    ///
    /// The errors of [`Prediction::validate`].
    pub fn new(
        mean: Array2<f64>,
        standard_deviation: Option<Array2<f64>>,
        uncertainty_kind: Option<UncertaintyKind>,
    ) -> Result<Self> {
        let prediction = Self {
            mean,
            standard_deviation,
            uncertainty_kind,
        };
        prediction.validate()?;
        Ok(prediction)
    }

    /// Check the field rules without a copy. The fields are public, so a consumer checks them again before use.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Numerical`] if a mean is not finite, or if the deviations are not finite, negative, or
    /// of another shape. [`DesignOptError::InvalidInput`] if `uncertainty_kind` is set without deviations.
    pub fn validate(&self) -> Result<()> {
        if !self.mean.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "prediction mean is not finite: the fitted response overflowed float64 or the model has nonfinite coefficients; scale the design variables or query closer to the training data".into(),
            ));
        }
        if let Some(sigma) = &self.standard_deviation {
            if sigma.dim() != self.mean.dim() || !sigma.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return Err(DesignOptError::Numerical(
                    "prediction deviations must be finite, nonnegative, and aligned with means"
                        .into(),
                ));
            }
        } else if self.uncertainty_kind.is_some() {
            return Err(DesignOptError::InvalidInput(
                "uncertainty kind requires standard deviations".into(),
            ));
        }
        Ok(())
    }

    /// Return the output columns `indices`, in that order. An index can repeat; an empty slice gives zero columns.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if an index is not below the output count. The errors of
    /// [`Prediction::validate`].
    pub fn select(&self, indices: &[usize]) -> Result<Self> {
        if indices.iter().any(|&i| i >= self.mean.ncols()) {
            return Err(DesignOptError::InvalidInput(
                "prediction output index is out of range".into(),
            ));
        }
        Self::new(
            self.mean.select(Axis(1), indices),
            self.standard_deviation
                .as_ref()
                .map(|s| s.select(Axis(1), indices)),
            self.uncertainty_kind,
        )
    }
}

/// A model that predicts responses at query designs.
///
/// Queries are finite designs, one per row, with the fitted width. An empty query batch is valid. A model can
/// state two uncertainties ([`UncertaintyKind`]): `predict` uses the convention of the model, and
/// `predict_latent` the latent one when the model has it. The `*_selected` methods predict chosen output columns,
/// and the `*_mean*` methods skip the standard deviations. Their defaults call `predict` or `predict_latent` and
/// drop what the caller does not need; a model can override them to skip that work. An override must return the
/// same means, but it raises no deviation error and calls no deviation-only callback.
pub trait PredictionModel {
    /// Predict every output at the query rows.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit or for an invalid query.
    /// [`DesignOptError::Numerical`] if a prediction is not finite. A model can add its own errors.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction>;

    /// Predict with the latent uncertainty when the model has it. The default calls `predict`.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.predict(samples)
    }

    /// Return the means of `predict`, one row per query and one column per output.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Ok(self.predict(samples)?.mean)
    }

    /// Predict the zero-based output columns `indices`, as [`Prediction::select`] orders them.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.predict(samples)?.select(indices)
    }

    /// Predict the output columns `indices` in the convention of `predict_latent`.
    ///
    /// A model with independent outputs can override it and compute only the selected outputs.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.predict_latent(samples)?.select(indices)
    }

    /// Return the means of `predict_selected`, one column per index.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        Ok(self.predict_selected(samples, indices)?.mean)
    }

    /// Return the means of `predict_latent_selected`, one column per index.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        Ok(self.predict_latent_selected(samples, indices)?.mean)
    }

    /// Return true when the latent means equal the ordinary means bit for bit, for every query and output.
    ///
    /// Then `predict_latent_selected(x, i).mean` equals `predict_mean_selected(x, i)`, and a caller can reuse one
    /// for the other. The default is false, so a caller predicts both. Override it only when the equality holds for
    /// every fit of the model.
    fn latent_mean_equals_mean(&self) -> bool {
        false
    }
}

/// A prediction model that can fit paired designs and responses.
///
/// A fit replaces the previous fit. It drops the rows with a nonfinite design or response value, and a failed fit
/// leaves the model unchanged.
pub trait TrainableModel: PredictionModel {
    /// Fit designs and responses with the same row count, one observation per row.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if the row counts differ, a matrix has no column, or no finite row
    /// remains. A model can add its own errors, for example [`DesignOptError::Numerical`] for a failed solve.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()>;

    /// Fit with optional finite, nonnegative observation weights, one per row.
    ///
    /// The default calls `fit` for `None`. A model that uses weights overrides it, so no weight is ignored.
    ///
    /// # Errors
    ///
    /// The default returns [`DesignOptError::InvalidInput`] for `Some` weights. The errors of `fit`.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        if weights.is_some() {
            return Err(DesignOptError::InvalidInput(
                "this model does not support training sample weights".into(),
            ));
        }
        self.fit(samples, measures)
    }

    /// Return true when `fit_weighted` applies supplied weights, false when it rejects them. The default is false.
    ///
    /// The answer describes the model type and checks no weight value. [`TrainingWeightFitter`](crate::TrainingWeightFitter)
    /// reads it before any expensive evaluation.
    fn supports_sample_weights(&self) -> bool {
        false
    }

    /// Fit with a residual weight matrix `W`: minimize `r^T W r` for the residual vector `r` of each output.
    ///
    /// `W` is a finite square matrix with one row and column per row passed in. A supporting model keeps the
    /// rows and columns of the accepted rows; that matrix must be symmetric, positive semidefinite, and nonzero.
    /// An implementation uses `W` directly and does not invert it.
    ///
    /// # Errors
    ///
    /// The default returns [`DesignOptError::InvalidInput`]: the model does not support matrix weights.
    fn fit_generalized(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _measures: ArrayView2<'_, f64>,
        _weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        Err(DesignOptError::InvalidInput(
            "this model does not support generalized training weights".into(),
        ))
    }

    /// Return the fitted predictor count `k` of the adjusted `R^2` ([`RegressionMetrics`](crate::RegressionMetrics)),
    /// or `None` when the model has no such count. The default is `None`.
    fn n_predictors(&self) -> Option<usize> {
        None
    }
}

/// A trainable model that keeps its training data and can append observations (an update).
pub trait SurrogateModel: TrainableModel {
    /// Borrow the accepted training rows of the last successful fit, or `None` before the first fit.
    fn training_data(&self) -> Option<&TrainingData>;

    /// Append new observations, with the widths of the retained data, and refit without weights.
    ///
    /// The default fits `[retained rows; new rows as passed]`, and the fit drops the nonfinite new rows. So
    /// [`TrainingData::accepted_rows`] uses the rows of that combined matrix: the retained rows `0..n_retained`,
    /// then `n_retained + j` for each accepted new row `j`. An unfitted model has no retained rows. A model can
    /// override the method with its own update rule. A failed update leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`], before any refit, if the widths differ or no new row is finite.
    /// The errors of `fit`.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        self.fit(x.view(), y.view())
    }

    /// Append new observations and refit with one weight per combined row: the retained rows first, then every new
    /// row as passed, before the nonfinite rows are dropped.
    ///
    /// # Errors
    ///
    /// The errors of `update` and of `fit_weighted`.
    fn update_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        combined_weights: ArrayView1<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        self.fit_weighted(x.view(), y.view(), Some(combined_weights))
    }

    /// Prepare this new model to continue the refit schedule of `previous`, a fitted model of the same options.
    ///
    /// A learning loop calls it before each replacement fit ([`LearningFitPolicy::FreshFit`](crate::LearningFitPolicy::FreshFit)).
    /// A model with a search interval, such as
    /// [`RegressionFactoryOptions::search_interval`](crate::RegressionFactoryOptions::search_interval), can then refit
    /// the hyperparameters that `previous` selected instead of a new search. The default does nothing. A boxed trait
    /// object keeps the default, so it always searches.
    fn carry_selection_from(&mut self, _previous: &Self)
    where
        Self: Sized,
    {
    }
}

impl<T: PredictionModel + ?Sized> PredictionModel for Box<T> {
    /// Call the boxed model.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        (**self).predict(samples)
    }
    /// Forward latent prediction without changing the uncertainty convention.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        (**self).predict_latent(samples)
    }
    /// Forward mean-only prediction to preserve specialized implementations.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        (**self).predict_mean(samples)
    }
    /// Forward selected output prediction to preserve specialized implementations.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        (**self).predict_selected(samples, indices)
    }
    /// Forward selected latent prediction to preserve specialized implementations.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        (**self).predict_latent_selected(samples, indices)
    }
    /// Forward selected mean prediction to preserve specialized implementations.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        (**self).predict_mean_selected(samples, indices)
    }
    /// Forward selected latent mean prediction to preserve specialized implementations.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        (**self).predict_latent_mean_selected(samples, indices)
    }
    /// Forward the mean-equality capability of the boxed model.
    fn latent_mean_equals_mean(&self) -> bool {
        (**self).latent_mean_equals_mean()
    }
}

impl<T: TrainableModel + ?Sized> TrainableModel for Box<T> {
    /// Forward paired-data fitting to the boxed model.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        (**self).fit(x, y)
    }
    /// Forward explicitly weighted fitting without silently dropping weights.
    fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        (**self).fit_weighted(x, y, w)
    }
    /// Forward the weight capability of the boxed model.
    fn supports_sample_weights(&self) -> bool {
        (**self).supports_sample_weights()
    }
    /// Forward paired observations and their quadratic weight matrix to the boxed model.
    /// Preserve the model's matrix validation, fit result, and unsupported-operation error.
    fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        (**self).fit_generalized(samples, measures, weight_matrix)
    }
    /// Return the boxed model's optional fitted predictor count.
    fn n_predictors(&self) -> Option<usize> {
        (**self).n_predictors()
    }
}

impl<T: SurrogateModel + ?Sized> SurrogateModel for Box<T> {
    /// Borrow accepted training data from the boxed model.
    fn training_data(&self) -> Option<&TrainingData> {
        (**self).training_data()
    }
    /// Forward append-and-refit updates to preserve model-specific update behavior.
    fn update(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        (**self).update(x, y)
    }
    /// Forward explicit combined-data weights to the boxed model.
    fn update_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        w: ArrayView1<'_, f64>,
    ) -> Result<()> {
        (**self).update_weighted(x, y, w)
    }
}

/// The accepted training rows of a fit: the rows whose design and response values are all finite.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TrainingData {
    /// Accepted designs, one per row.
    pub samples: Array2<f64>,
    /// Responses of the accepted designs, one row per design.
    pub measures: Array2<f64>,
    /// Observation weight of each accepted row, or `None` for an unweighted fit.
    pub sample_weights: Option<Array1<f64>>,
    /// Increasing indices of the accepted rows among the rows passed to the fit. After
    /// [`SurrogateModel::update`] of a fitted model, the indices refer to `[retained rows; new rows as passed]`.
    pub accepted_rows: Vec<usize>,
    /// Number of dropped rows. The dropped indices are the rest of `0..accepted_rows.len() + discarded_rows`.
    pub discarded_rows: usize,
}

impl TrainingData {
    /// Keep the finite paired rows and the given weights, for a model that uses only relative weights.
    /// The weights are finite and nonnegative with a positive sum. Unlike [`TrainingData::from_arrays`], the sum
    /// can overflow.
    pub(crate) fn from_relative_weights(
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Self> {
        normalized_observation_weights(weights, samples.nrows())?;
        let mut data = Self::from_arrays(samples, measures, None)?;
        data.sample_weights = weights.map(|w| w.select(Axis(0), &data.accepted_rows));
        normalized_observation_weights(
            data.sample_weights.as_ref().map(|w| w.view()),
            data.samples.nrows(),
        )?;
        Ok(data)
    }

    /// Copy the finite rows of `samples` and `measures`, and the weights of those rows.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if the row counts differ, a matrix has no column, no finite row exists, or
    /// the weights do not have one finite, nonnegative entry per row with a positive, finite sum, before and after
    /// the rows are dropped.
    pub fn from_arrays(
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Self> {
        validate_shapes(samples, measures)?;
        if let Some(w) = weights {
            validate_weights(w, samples.nrows())?;
        }
        let accepted_rows: Vec<usize> = (0..samples.nrows())
            .filter(|&i| {
                samples
                    .row(i)
                    .iter()
                    .chain(measures.row(i).iter())
                    .all(|v| v.is_finite())
            })
            .collect();
        if accepted_rows.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "training requires at least one finite paired row".into(),
            ));
        }
        let sample_weights = weights.map(|w| w.select(Axis(0), &accepted_rows));
        if let Some(w) = &sample_weights {
            validate_weights(w.view(), accepted_rows.len())?;
        }
        Ok(Self {
            samples: samples.select(Axis(0), &accepted_rows),
            measures: measures.select(Axis(0), &accepted_rows),
            sample_weights,
            discarded_rows: samples.nrows() - accepted_rows.len(),
            accepted_rows,
        })
    }
}

/// Reject mismatched rows or empty input/output widths before fitting.
pub(crate) fn validate_shapes(x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
    if x.nrows() != y.nrows() || x.ncols() == 0 || y.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "training arrays require equal row counts and positive input/output widths".into(),
        ));
    }
    Ok(())
}

/// Validate finite queries of the fitted width. Empty query batches are valid.
pub(crate) fn validate_query(x: ArrayView2<'_, f64>, width: usize) -> Result<()> {
    if x.ncols() != width || !x.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "queries must be finite and match the fitted input width".into(),
        ));
    }
    Ok(())
}

/// Check one finite, nonnegative weight per row, positive mass, and a finite sum.
pub(crate) fn validate_weights(w: ArrayView1<'_, f64>, rows: usize) -> Result<()> {
    if w.len() != rows
        || !w.iter().all(|v| v.is_finite() && *v >= 0.0)
        || !w.iter().any(|v| *v > 0.0)
        || !w.sum().is_finite()
    {
        return Err(DesignOptError::InvalidInput(
            "weights require one finite nonnegative value per row, with positive finite sum".into(),
        ));
    }
    Ok(())
}

/// Return normalized nonnegative observation weights using a finite maximum before summation.
/// Require one finite weight per row and positive mass. `None` supplies equal weights.
/// This relative normalization accepts large finite weights even when their raw sum overflows.
pub(crate) fn normalized_observation_weights(
    weights: Option<ArrayView1<'_, f64>>,
    rows: usize,
) -> Result<Array1<f64>> {
    let mut normalized = weights.map_or_else(|| Array1::ones(rows), |w| w.to_owned());
    if normalized.len() != rows
        || rows == 0
        || !normalized.iter().all(|v| v.is_finite() && *v >= 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "sample weights must be aligned, finite, nonnegative, and contain a positive entry"
                .into(),
        ));
    }
    let maximum = normalized.iter().copied().fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return Err(DesignOptError::InvalidInput(
            "sample weights must contain a positive entry".into(),
        ));
    }
    normalized /= maximum;
    let total = normalized.sum();
    normalized /= total;
    Ok(normalized)
}

/// Combine retained rows with raw new rows for an append update, in retained-then-new order.
/// The new batch must have at least one finite paired row, so an all-invalid update cannot refit old data.
/// Widths must match the retained data. Without retained data, the new rows alone are returned.
/// The later fit filters the combined rows, so its row record uses the coordinates of the combined matrix.
pub(crate) fn appended_raw_rows(
    old: Option<&TrainingData>,
    samples: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
) -> Result<(Array2<f64>, Array2<f64>)> {
    validate_shapes(samples, measures)?;
    TrainingData::from_arrays(samples, measures, None)?;
    let Some(old) = old else {
        return Ok((samples.to_owned(), measures.to_owned()));
    };
    if samples.ncols() != old.samples.ncols() || measures.ncols() != old.measures.ncols() {
        return Err(DesignOptError::InvalidInput(
            "new input and output widths must match the fitted data".into(),
        ));
    }
    Ok((
        concatenate(Axis(0), &[old.samples.view(), samples])
            .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?,
        concatenate(Axis(0), &[old.measures.view(), measures])
            .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?,
    ))
}

/// Return a consistent error when prediction precedes fitting.
pub(crate) fn unfitted() -> DesignOptError {
    DesignOptError::InvalidInput("the surrogate has not been fitted".into())
}
