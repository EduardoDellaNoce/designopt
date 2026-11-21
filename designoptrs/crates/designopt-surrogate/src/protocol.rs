//! Prediction capabilities and shared training-data checks.

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};

/// The source of a predictive variance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum UncertaintyKind {
    /// Variation of the underlying modeled response function.
    Latent,
    /// Latent variation plus independent modeled observation noise.
    Response,
}

/// Finite sample-major means and optional, aligned nonnegative standard deviations.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Prediction {
    pub mean: Array2<f64>,
    pub standard_deviation: Option<Array2<f64>>,
    pub uncertainty_kind: Option<UncertaintyKind>,
}

impl Prediction {
    /// Validate means and optional deviations. Return an error for nonfinite or misaligned values.
    /// A supplied uncertainty kind requires supplied standard deviations.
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

    /// Check the rules of `new` on this prediction without copying its arrays.
    /// The public fields can change after construction, so a consumer checks them again before use.
    /// Rules: every mean is finite; deviations, when present, have the mean shape and are finite and nonnegative;
    /// an uncertainty kind requires deviations. Return the error of `new` for the first broken rule.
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

    /// Return selected output columns in the supplied order, including repeated or zero columns.
    /// Every index must be below the prediction width.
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

/// A model that predicts finite response means for finite sample-major query designs.
pub trait PredictionModel {
    /// Return one response row per query, or an input, unfitted-model, or numerical error.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction>;

    /// Return latent uncertainty when available. Other models retain their ordinary prediction convention.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.predict(samples)
    }

    /// Return only the finite means of `predict`, for callers that read no uncertainty.
    /// Input: finite query rows of the fitted width. Output: one row per query and one column per output.
    /// The default calls `predict` and drops the deviations.
    /// A model can override it and skip the deviation work. The returned means must keep the same values.
    /// Such an override does not raise deviation errors and does not call deviation-only callbacks.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Ok(self.predict(samples)?.mean)
    }

    /// Predict selected zero-based outputs. An empty index slice returns zero output columns.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.predict(samples)?.select(indices)
    }

    /// Predict selected zero-based outputs in the convention of `predict_latent`.
    /// Inputs are finite query rows and output indices below the prediction width, repeats allowed.
    /// The output has one column per index. An empty index slice returns zero output columns.
    /// The default predicts every output and keeps the selected columns.
    /// A model with independent outputs can override it and compute only the selected outputs.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.predict_latent(samples)?.select(indices)
    }

    /// Return only the finite means of `predict_selected`, one column per index, for callers that read no uncertainty.
    /// Inputs are finite query rows and output indices below the prediction width, repeats allowed.
    /// The default calls `predict_selected` and drops the deviations.
    /// A model can override it and skip the deviation work. The returned means must keep the same values.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        Ok(self.predict_selected(samples, indices)?.mean)
    }

    /// Return only the finite means of `predict_latent_selected`, one column per index.
    /// Inputs and the override rule are those of `predict_mean_selected`.
    /// The default calls `predict_latent_selected` and drops the deviations.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        Ok(self.predict_latent_selected(samples, indices)?.mean)
    }

    /// Return true when the latent means equal the ordinary means bit for bit, for every query and output.
    /// Then `predict_latent_selected(x, i).mean` equals `predict_mean_selected(x, i)`, and a caller may reuse one for the other.
    /// The default is false: a model may give its latent prediction another mean, so a caller must predict both.
    /// Override it only when the equality holds for every fit of the model.
    fn latent_mean_equals_mean(&self) -> bool {
        false
    }
}

/// A prediction model that can replace its fit using paired observations.
pub trait TrainableModel: PredictionModel {
    /// Fit paired matrices. Discard rows containing nonfinite designs or responses.
    /// Return an error when no finite row remains. Commit model state only after a successful fit.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()>;

    /// Fit with nonnegative observation weights. The default rejects supplied weights explicitly.
    /// Implementations that support weights override this method; no weight is silently ignored.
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

    /// Return true when `fit_weighted` with `Some(weights)` fits with those weights, false when it rejects them.
    ///
    /// Output: the weight capability of the model type, without a fit. The default is false, as the default
    /// `fit_weighted` rejects supplied weights. A model whose `fit_weighted` applies the weights returns true.
    /// The answer does not check particular weight values; `fit_weighted` still validates them.
    /// `TrainingWeightFitter` reads it before any physical evaluation, so an unweighted model costs no evaluation.
    fn supports_sample_weights(&self) -> bool {
        false
    }

    /// Fit paired observations using a quadratic residual weight matrix `W`.
    /// The finite square matrix has one row and column per raw training row.
    /// Supporting models filter both matrix axes with accepted finite paired rows.
    /// Their retained matrix must be symmetric, positive semidefinite, and nonzero.
    /// Use `r^T W r` directly for each response residual vector `r`; do not invert `W`.
    /// Return success only after committing the fit. Errors preserve the previous fit.
    /// The default returns `InvalidInput` without fitting because matrix weights are unsupported.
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

    /// Return the fitted predictor count for adjusted R-squared, or `None` when unavailable.
    fn n_predictors(&self) -> Option<usize> {
        None
    }
}

/// A trainable model with retained data and append-and-refit updates.
pub trait SurrogateModel: TrainableModel {
    /// Return accepted finite designs and responses, or `None` before the first successful fit.
    fn training_data(&self) -> Option<&TrainingData>;

    /// Append observations and refit. Return an error when no new finite row remains.
    /// Unweighted updates refit the combined data without weights. Use `update_weighted` to retain explicit weights.
    ///
    /// Inputs: new designs and responses, one observation per row, with the widths of the retained data.
    /// The default fits `[retained rows; new rows as passed]`, and the fit drops the nonfinite new rows.
    /// So `TrainingData::accepted_rows` and `discarded_rows` of the update use the coordinates of that combined matrix:
    /// the retained rows `0..n_retained` are always accepted, followed by `n_retained + j` for each accepted new row `j`.
    /// An unfitted model has no retained rows, so its record uses the coordinates of the rows passed to `update`.
    /// Errors: mismatched widths, or no finite new row, before any refit. A failed fit keeps the previous state.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        self.fit(x.view(), y.view())
    }

    /// Append observations and fit with weights for every combined row, in retained-then-new order.
    /// Weights correspond to raw new rows before filtering, and all retained old rows.
    fn update_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        combined_weights: ArrayView1<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        self.fit_weighted(x.view(), y.view(), Some(combined_weights))
    }

    /// Prepare this fresh model to continue the refit schedule of `previous`, a fitted model of the same configuration.
    /// A learning loop calls it before each replacement fit (`LearningFitPolicy::FreshFit`). The default does nothing.
    /// A model with a search interval, such as `RegressionFactoryOptions::search_interval`, can then refit the
    /// hyperparameters that `previous` selected in its next fit, instead of a new search. Its options decide when.
    /// The method needs a sized model: a boxed trait object keeps the default and always searches.
    fn carry_selection_from(&mut self, _previous: &Self)
    where
        Self: Sized,
    {
    }
}

impl<T: PredictionModel + ?Sized> PredictionModel for Box<T> {
    /// Forward a sample-major query to the boxed prediction model.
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

/// Accepted finite observations and their optional, aligned observation weights.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TrainingData {
    pub samples: Array2<f64>,
    pub measures: Array2<f64>,
    pub sample_weights: Option<Array1<f64>>,
    /// Ascending original row indices that survived finite-row filtering, in the coordinates of the rows passed to the fit.
    /// After `SurrogateModel::update` of a fitted model, the coordinates are those of `[retained rows; new rows as passed]`.
    pub accepted_rows: Vec<usize>,
    /// Count of rows that finite-row filtering dropped, in the same coordinates as `accepted_rows`.
    /// The dropped indices are the complement of `accepted_rows` in `0..accepted_rows.len() + discarded_rows`.
    pub discarded_rows: usize,
}

impl TrainingData {
    /// Retain finite paired rows and original weights for methods that normalize relative observation weights.
    /// Weights are finite and nonnegative with positive mass; their unscaled sum need not be representable.
    /// This leaves the absolute-weight validation of existing model families unchanged.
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

    /// Copy finite paired rows from nonempty-width arrays. Filter weights with exactly the same row mask.
    /// Weights must be finite and nonnegative before filtering, with positive mass after filtering.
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
