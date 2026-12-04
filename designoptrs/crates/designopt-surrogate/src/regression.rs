//! Linear and total-degree polynomial least squares: [`LinearSurrogate`] and [`PolynomialSurrogate`].

use crate::linalg::{PREDICTION_BLOCK_ROWS, array, dense, least_squares, predict_in_blocks};
use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, SymmetricEigen};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use std::time::Instant;

/// Diagnostics of a [`LinearSurrogate`] or [`PolynomialSurrogate`] fit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegressionFitDiagnostics {
    /// Rows with finite values.
    pub accepted_rows: usize,
    /// Rows dropped because they held a nonfinite value.
    pub discarded_rows: usize,
    /// Number of basis terms (coefficients per output), the intercept or constant included.
    pub basis_terms: usize,
    /// Numerical rank of the least-squares system. Below `basis_terms`, the coefficients are the minimum-norm
    /// solution.
    pub rank: usize,
    /// Wall-clock time of the fit, in seconds.
    pub elapsed_seconds: f64,
}

/// Options of [`LinearSurrogate`].
#[derive(Debug, Clone)]
pub struct LinearOptions {
    /// Fit an intercept. Default: `true`.
    pub include_intercept: bool,
    /// Ridge penalty `ridge * ||beta||^2` on the coefficients, finite and nonnegative. The intercept is not
    /// penalized. Default: `0.0`, ordinary least squares.
    pub ridge: f64,
    /// Relative singular-value cutoff `t`, finite and positive: singular values at or below `t` times the
    /// largest one do not count toward the rank. Default: `None`, which uses machine epsilon times the larger
    /// dimension of the system.
    pub relative_tolerance: Option<f64>,
}

impl Default for LinearOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            include_intercept: true,
            ridge: 0.0,
            relative_tolerance: None,
        }
    }
}

/// Linear least-squares surrogate `y = intercept + x beta`, one coefficient column per output.
///
/// The fit minimizes the weighted squared residual sum plus the ridge penalty by a singular value decomposition
/// (SVD). A rank-deficient system, for example with more variables than rows, gives the minimum-norm
/// coefficients. The model predicts a mean only.
#[derive(Debug, Clone, Default)]
pub struct LinearSurrogate {
    /// Options of the next fit.
    pub options: LinearOptions,
    data: Option<TrainingData>,
    coefficients: Option<Array2<f64>>,
    fitted_intercept: bool,
    /// Diagnostics of the last successful fit. `None` before the first fit.
    pub diagnostics: Option<RegressionFitDiagnostics>,
}

impl LinearSurrogate {
    /// Create an unfitted model. The fit validates the options.
    pub fn new(options: LinearOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return the fitted coefficients, one row per term (the intercept first, when fitted) and one column per
    /// output, or `None` before the first fit.
    pub fn coefficients(&self) -> Option<&Array2<f64>> {
        self.coefficients.as_ref()
    }

    /// Fit by generalized least squares: minimize `r^T W r + ridge ||beta||^2` for the residual vector `r` of each
    /// output.
    ///
    /// `weight_matrix` is `W` itself, a direct residual weight, not an inverse covariance. It has one row and
    /// column per row passed in; the fit keeps the rows and columns of the accepted rows. Off-diagonal entries
    /// weight correlated observations. The fit scales `W` by its largest magnitude (and the ridge by the same
    /// factor), accepts an asymmetry up to `1e-12` relative in the Frobenius norm, and uses the symmetric part
    /// `(W + W^T) / 2`, because an antisymmetric part adds zero to `r^T W r`. An eigenvalue below
    /// `-n eps max|lambda|` is a negative weight direction and an error; a smaller negative eigenvalue is roundoff
    /// and counts as zero. A failed fit leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for invalid options or data, if `weight_matrix` is not finite and square of
    /// the row count, or if its accepted part is zero, asymmetric, or not positive semidefinite.
    /// [`DesignOptError::Numerical`] if the rescaled ridge or the solution is not finite.
    pub fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let start = Instant::now();
        validate_regression(self.options.ridge, self.options.relative_tolerance)?;
        let data = TrainingData::from_arrays(samples, measures, None)?;
        if weight_matrix.dim() != (samples.nrows(), samples.nrows())
            || !weight_matrix.iter().all(|v| v.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "generalized weights must be a finite square matrix matching raw training rows"
                    .into(),
            ));
        }
        let filtered = weight_matrix
            .select(Axis(0), &data.accepted_rows)
            .select(Axis(1), &data.accepted_rows);
        let magnitude = filtered.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if magnitude == 0.0 {
            return Err(DesignOptError::InvalidInput(
                "generalized weights must be nonzero after filtering".into(),
            ));
        }
        let mut w = dense(filtered.view()) / magnitude;
        let mut norm = 0.0_f64;
        let mut asymmetry = 0.0_f64;
        for i in 0..w.nrows() {
            for j in 0..w.ncols() {
                norm = norm.hypot(w[(i, j)]);
                asymmetry = asymmetry.hypot(w[(i, j)] - w[(j, i)]);
            }
        }
        if asymmetry > 1e-12 * norm.max(1.0) {
            return Err(DesignOptError::InvalidInput(
                "generalized weights must be symmetric".into(),
            ));
        }
        // The quadratic residual form depends on the symmetric part of both triangles.
        for i in 0..w.nrows() {
            for j in 0..i {
                let average = 0.5 * (w[(i, j)] + w[(j, i)]);
                w[(i, j)] = average;
                w[(j, i)] = average;
            }
        }
        let eig = SymmetricEigen::new(w);
        let threshold = f64::EPSILON * eig.eigenvalues.len() as f64 * eig.eigenvalues.amax();
        if eig.eigenvalues.iter().any(|&v| v < -threshold)
            || !eig.eigenvalues.iter().any(|&v| v > threshold)
        {
            return Err(DesignOptError::InvalidInput(
                "generalized weights must be positive semidefinite and nonzero".into(),
            ));
        }
        // The weight root is diag(sqrt(lambda)) * V'. Scaling row i of V' by sqrt(lambda_i) gives the same
        // values as the dense diagonal product, without its n^3 multiplications by zero.
        let mut root = eig.eigenvectors.transpose();
        for (i, &eigenvalue) in eig.eigenvalues.iter().enumerate() {
            root.row_mut(i).scale_mut(eigenvalue.max(0.0).sqrt());
        }
        let features = linear_features(data.samples.view(), self.options.include_intercept);
        let a = &root * dense(features.view());
        let b = &root * dense(data.measures.view());
        let (coefficients, rank) = regularized_solve(
            a,
            b,
            scaled_ridge(self.options.ridge, magnitude)?,
            self.options.include_intercept,
            self.options.relative_tolerance,
        )?;
        self.commit(data, coefficients, rank, start);
        Ok(())
    }

    /// Store a completed fit. Every step that can fail runs before, so a failed fit leaves the model unchanged.
    fn commit(
        &mut self,
        data: TrainingData,
        coefficients: DMatrix<f64>,
        rank: usize,
        start: Instant,
    ) {
        self.diagnostics = Some(RegressionFitDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            basis_terms: coefficients.nrows(),
            rank,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        });
        self.coefficients = Some(array(&coefficients));
        self.fitted_intercept = self.options.include_intercept;
        self.data = Some(data);
    }
}

impl PredictionModel for LinearSurrogate {
    /// Predict the mean at finite query rows. The standard deviation is `None`.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit or for an invalid query.
    /// [`DesignOptError::Numerical`] if a prediction is not finite.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let features = linear_features(samples, self.fitted_intercept);
        Prediction::new(
            features.dot(self.coefficients.as_ref().ok_or_else(unfitted)?),
            None,
            None,
        )
    }
}

impl TrainableModel for LinearSurrogate {
    /// Fit without weights. See [`TrainableModel::fit_weighted`].
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Minimize `sum_i w_i r_i^2 + ridge ||beta||^2` for each output, with the weights as given.
    ///
    /// Rows with a nonfinite value are dropped. The solve divides the weights by their largest value and the
    /// ridge by the same factor, so the minimizer is that of the absolute weights. A failed fit leaves the model
    /// unchanged.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if `ridge` is negative or not finite, `relative_tolerance` is not finite and
    /// positive, or the data or weights are invalid. [`DesignOptError::Numerical`] if the rescaled ridge or the
    /// solution is not finite.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let start = Instant::now();
        validate_regression(self.options.ridge, self.options.relative_tolerance)?;
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let features = linear_features(data.samples.view(), self.options.include_intercept);
        let (a, b, weight_scale) = weighted_system(features.view(), &data);
        let (coefficients, rank) = regularized_solve(
            a,
            b,
            scaled_ridge(self.options.ridge, weight_scale)?,
            self.options.include_intercept,
            self.options.relative_tolerance,
        )?;
        self.commit(data, coefficients, rank, start);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }

    /// Call [`LinearSurrogate::fit_generalized`].
    fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        LinearSurrogate::fit_generalized(self, samples, measures, weight_matrix)
    }

    fn n_predictors(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.samples.ncols())
    }
}

impl SurrogateModel for LinearSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Options of [`PolynomialSurrogate`].
#[derive(Debug, Clone)]
pub struct PolynomialOptions {
    /// Largest total degree of a monomial, at most `i32::MAX`. Default: `2`.
    pub degree: usize,
    /// Largest number of monomials, at least 1. Default: `100_000`.
    ///
    /// The basis has `binomial(variables + degree, degree)` terms. The fit checks this count before it enumerates
    /// the monomials, so a large degree fails at once instead of filling memory.
    pub maximum_terms: usize,
    /// Largest estimated memory of the feature arrays of one fit or one prediction block, in bytes. Default:
    /// `536_870_912` (512 MiB).
    ///
    /// The estimate is `8 ((2 rows + 3 variables + 2)(terms - 1) + rows)` bytes, checked before any feature
    /// allocation. It leaves out the solver workspace, the coefficients, and the predictions, so it is not a
    /// process memory limit. A prediction evaluates at most 16 384 rows per block, so the budget bounds the memory
    /// of a prediction for any row count. A fit uses all its rows in one block.
    pub maximum_feature_bytes: usize,
    /// Ridge penalty on the coefficients, finite and nonnegative, as in [`LinearOptions::ridge`]. The constant term
    /// is not penalized. Default: `0.0`.
    pub ridge: f64,
    /// Relative singular-value cutoff, as in [`LinearOptions::relative_tolerance`]. Default: `None`.
    pub relative_tolerance: Option<f64>,
}

impl Default for PolynomialOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            degree: 2,
            maximum_terms: 100_000,
            maximum_feature_bytes: 536_870_912,
            ridge: 0.0,
            relative_tolerance: None,
        }
    }
}

/// Polynomial least-squares surrogate with every monomial of total degree at most `degree`.
///
/// A monomial multiplies the design variables raised to nonnegative integer powers, for example `x_1^2 x_3`. The
/// fit is a linear least-squares fit in the monomials, as in [`LinearSurrogate`], with the constant monomial
/// unpenalized. The basis grows as `binomial(variables + degree, degree)`, so a high degree needs many rows. The
/// model predicts a mean only.
#[derive(Debug, Clone, Default)]
pub struct PolynomialSurrogate {
    /// Options of the next fit.
    pub options: PolynomialOptions,
    data: Option<TrainingData>,
    exponents: Option<Array2<u32>>,
    coefficients: Option<Array2<f64>>,
    /// Diagnostics of the last successful fit. `None` before the first fit.
    pub diagnostics: Option<RegressionFitDiagnostics>,
}

impl PolynomialSurrogate {
    /// Create an unfitted model. The fit validates the options.
    pub fn new(options: PolynomialOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return the fitted monomial powers, one row per monomial and one column per variable, by increasing total
    /// degree, or `None` before the first fit.
    pub fn exponents(&self) -> Option<&Array2<u32>> {
        self.exponents.as_ref()
    }

    /// Return the fitted coefficients, one row per monomial (in the order of `exponents`) and one column per output,
    /// or `None` before the first fit.
    pub fn coefficients(&self) -> Option<&Array2<f64>> {
        self.coefficients.as_ref()
    }
}

impl PredictionModel for PolynomialSurrogate {
    /// Predict the mean at finite query rows. The standard deviation is `None`.
    ///
    /// Large query batches run in row blocks, and `maximum_feature_bytes` applies to each block. A row gets the same
    /// value alone or in a batch.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit, for an invalid query, or when a block exceeds
    /// `maximum_feature_bytes`. [`DesignOptError::Numerical`] if a feature or a prediction is not finite.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let exponents = self.exponents.as_ref().ok_or_else(unfitted)?;
        let coefficients = self.coefficients.as_ref().ok_or_else(unfitted)?;
        let mean = predict_in_blocks(
            samples,
            coefficients.ncols(),
            PREDICTION_BLOCK_ROWS,
            |rows| {
                require_feature_byte_budget(
                    rows.nrows(),
                    exponents.ncols(),
                    exponents.nrows(),
                    self.options.maximum_feature_bytes,
                )?;
                Ok(polynomial_features(rows, exponents.view())?.dot(coefficients))
            },
        )?;
        Prediction::new(mean, None, None)
    }
}

impl TrainableModel for PolynomialSurrogate {
    /// Fit without weights. See [`TrainableModel::fit_weighted`].
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Minimize `sum_i w_i r_i^2 + ridge ||beta||^2` over the monomial coefficients, with the weights as given.
    ///
    /// Rows with a nonfinite value are dropped. A failed fit leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for invalid options, data, or weights, or when the basis exceeds
    /// `maximum_terms` or the features exceed `maximum_feature_bytes`. [`DesignOptError::Numerical`] if a feature,
    /// the rescaled ridge, or the solution is not finite.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let start = Instant::now();
        validate_regression(self.options.ridge, self.options.relative_tolerance)?;
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let terms = polynomial_term_count(
            data.samples.ncols(),
            self.options.degree,
            self.options.maximum_terms,
        )?;
        require_feature_byte_budget(
            data.samples.nrows(),
            data.samples.ncols(),
            terms,
            self.options.maximum_feature_bytes,
        )?;
        let exponents = polynomial_exponents(
            samples.ncols(),
            self.options.degree,
            self.options.maximum_terms,
        )?;
        let features = polynomial_features(data.samples.view(), exponents.view())?;
        let (a, b, weight_scale) = weighted_system(features.view(), &data);
        let (coefficients, rank) = regularized_solve(
            a,
            b,
            scaled_ridge(self.options.ridge, weight_scale)?,
            true,
            self.options.relative_tolerance,
        )?;
        self.diagnostics = Some(RegressionFitDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            basis_terms: coefficients.nrows(),
            rank,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        });
        self.data = Some(data);
        self.exponents = Some(exponents);
        self.coefficients = Some(array(&coefficients));
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }

    fn n_predictors(&self) -> Option<usize> {
        self.coefficients.as_ref().map(|c| c.nrows() - 1)
    }
}

impl SurrogateModel for PolynomialSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Return every monomial power vector of total degree at most `degree`, by increasing total degree.
///
/// The output has one row per monomial and `dimensions` columns. Within one degree, the rows are in decreasing
/// lexicographic order of the powers, for example `[2, 0]`, `[1, 1]`, `[0, 2]`. The basis has
/// `binomial(dimensions + degree, degree)` rows.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`], before enumeration, if `dimensions` or `maximum_terms` is zero, `degree`
/// exceeds `i32::MAX`, or the basis has more than `maximum_terms` rows.
pub fn polynomial_exponents(
    dimensions: usize,
    degree: usize,
    maximum_terms: usize,
) -> Result<Array2<u32>> {
    let count = polynomial_term_count(dimensions, degree, maximum_terms)?;
    count.checked_mul(dimensions).ok_or_else(|| {
        DesignOptError::InvalidInput("polynomial exponent storage overflows".into())
    })?;
    let mut result = Array2::zeros((count, dimensions));
    if degree == 0 {
        return Ok(result);
    }
    if degree == 1 {
        for j in 0..dimensions {
            result[[j + 1, j]] = 1;
        }
        return Ok(result);
    }
    let mut row = vec![0_u32; dimensions];
    let mut cursor = 0;
    for total in 0..=degree as u32 {
        enumerate_compositions(&mut result, &mut cursor, &mut row, 0, total);
    }
    Ok(result)
}

/// Count the total-degree basis before enumeration. Reject invalid domains or an exceeded term budget.
fn polynomial_term_count(dimensions: usize, degree: usize, maximum_terms: usize) -> Result<usize> {
    if dimensions == 0 || maximum_terms == 0 || degree > i32::MAX as usize {
        return Err(DesignOptError::InvalidInput(
            "polynomial dimensions/budget must be positive and degree must fit i32".into(),
        ));
    }
    let n = dimensions
        .checked_add(degree)
        .ok_or_else(|| DesignOptError::InvalidInput("polynomial term count overflows".into()))?;
    let k = dimensions.min(degree);
    let mut terms = 1_u128;
    for i in 1..=k {
        terms = terms
            .checked_mul((n - k + i) as u128)
            .and_then(|v| v.checked_div(i as u128))
            .ok_or_else(|| {
                DesignOptError::InvalidInput("polynomial basis exceeds term budget".into())
            })?;
        if terms > maximum_terms as u128 {
            return Err(DesignOptError::InvalidInput(format!(
                "polynomial basis exceeds maximum_terms={maximum_terms}"
            )));
        }
    }
    Ok(terms as usize)
}

/// Check the conservative feature-array estimate before allocating exponents or features.
/// The estimate is `8 * ((2*rows + 3*dimensions + 2)*(terms - 1) + rows)` bytes.
/// Checked integer arithmetic rejects an unrepresentable estimate instead of wrapping the memory guard.
fn require_feature_byte_budget(
    rows: usize,
    dimensions: usize,
    terms: usize,
    maximum_feature_bytes: usize,
) -> Result<()> {
    let estimate = (rows as u128)
        .checked_mul(2)
        .and_then(|v| v.checked_add(3 * dimensions as u128 + 2))
        .and_then(|v| v.checked_mul((terms - 1) as u128))
        .and_then(|v| v.checked_add(rows as u128))
        .and_then(|v| v.checked_mul(8));
    if maximum_feature_bytes == 0
        || estimate.is_none_or(|bytes| bytes > maximum_feature_bytes as u128)
    {
        return Err(DesignOptError::InvalidInput(format!(
            "estimated polynomial feature arrays exceed maximum_feature_bytes={maximum_feature_bytes}"
        )));
    }
    Ok(())
}

/// Enumerate one fixed-degree composition directly into the output. Earlier coordinates descend first.
fn enumerate_compositions(
    output: &mut Array2<u32>,
    cursor: &mut usize,
    row: &mut [u32],
    column: usize,
    remaining: u32,
) {
    if column + 1 == row.len() {
        row[column] = remaining;
        for (j, &value) in row.iter().enumerate() {
            output[[*cursor, j]] = value;
        }
        *cursor += 1;
    } else {
        for value in (0..=remaining).rev() {
            row[column] = value;
            enumerate_compositions(output, cursor, row, column + 1, remaining - value);
        }
    }
}

/// Evaluate the monomials `exponents` (one power row per monomial) at finite query rows.
///
/// The output has one row per query and one column per monomial.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if a query is not finite, the widths differ, or a power exceeds `i32::MAX`.
/// [`DesignOptError::Numerical`] if a feature is not finite.
///
/// Each feature is the product, in coordinate order and from 1, of `x_j^p_j` over the coordinates with a nonzero
/// power. A zero power gives the factor `x^0 = 1`, and a product times 1 is unchanged, so leaving those factors out
/// gives the same bits as the product over all coordinates. A term of total degree `g` has at most `g` factors.
pub fn polynomial_features(
    samples: ArrayView2<'_, f64>,
    exponents: ArrayView2<'_, u32>,
) -> Result<Array2<f64>> {
    validate_query(samples, exponents.ncols())?;
    if exponents.iter().any(|&p| p > i32::MAX as u32) {
        return Err(DesignOptError::InvalidInput(
            "polynomial exponent must fit i32".into(),
        ));
    }
    // The (coordinate, power) pairs of every term with a nonzero power, in coordinate order.
    let factors: Vec<Vec<(usize, i32)>> = exponents
        .rows()
        .into_iter()
        .map(|powers| {
            powers
                .iter()
                .enumerate()
                .filter(|&(_, &power)| power != 0)
                .map(|(j, &power)| (j, power as i32))
                .collect()
        })
        .collect();
    let result = Array2::from_shape_fn((samples.nrows(), exponents.nrows()), |(i, t)| {
        factors[t]
            .iter()
            .map(|&(j, power)| samples[[i, j]].powi(power))
            .product::<f64>()
    });
    if !result.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "polynomial features overflow float64; scale the design coordinates before polynomial expansion".into(),
        ));
    }
    Ok(result)
}

/// Construct an optional constant column followed by the original input coordinates.
pub(crate) fn linear_features(x: ArrayView2<'_, f64>, intercept: bool) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), x.ncols() + usize::from(intercept)), |(i, j)| {
        if intercept && j == 0 {
            1.0
        } else {
            x[[i, j - usize::from(intercept)]]
        }
    })
}

/// Validate the nonnegative ridge penalty and optional positive singular-value tolerance.
fn validate_regression(ridge: f64, tolerance: Option<f64>) -> Result<()> {
    if !ridge.is_finite() || ridge < 0.0 || tolerance.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err(DesignOptError::InvalidInput(
            "ridge must be finite and nonnegative; relative tolerance must be finite and positive"
                .into(),
        ));
    }
    Ok(())
}

/// Multiply accepted design and response rows by square-root relative weights.
fn weighted_system(
    features: ArrayView2<'_, f64>,
    data: &TrainingData,
) -> (DMatrix<f64>, DMatrix<f64>, f64) {
    let mut a = dense(features);
    let mut b = dense(data.measures.view());
    let maximum = data.sample_weights.as_ref().map_or(1.0, |weights| {
        weights.iter().copied().fold(0.0_f64, f64::max)
    });
    if let Some(weights) = &data.sample_weights {
        for i in 0..a.nrows() {
            let scale = (weights[i] / maximum).sqrt();
            a.row_mut(i).scale_mut(scale);
            b.row_mut(i).scale_mut(scale);
        }
    }
    (a, b, maximum)
}

/// Return square-root ridge divided by square-root weight normalization, preserving the absolute weighted objective.
/// Separate square roots avoid overflowing or underflowing the ridge-to-weight ratio before taking its root.
fn scaled_ridge(ridge: f64, weight_scale: f64) -> Result<f64> {
    let scale = ridge.sqrt() / weight_scale.sqrt();
    if !scale.is_finite() {
        return Err(DesignOptError::Numerical(
            "ridge rescaling exceeds finite numerical range".into(),
        ));
    }
    Ok(scale)
}

/// Append rescaled square-root ridge equations to least squares. Leave a leading intercept unpenalized.
fn regularized_solve(
    a: DMatrix<f64>,
    b: DMatrix<f64>,
    penalty_scale: f64,
    intercept: bool,
    tolerance: Option<f64>,
) -> Result<(DMatrix<f64>, usize)> {
    if penalty_scale == 0.0 {
        return least_squares(&a, &b, tolerance);
    }
    let mut augmented_a = DMatrix::zeros(a.nrows() + a.ncols(), a.ncols());
    let mut augmented_b = DMatrix::zeros(b.nrows() + a.ncols(), b.ncols());
    augmented_a.view_mut((0, 0), a.shape()).copy_from(&a);
    augmented_b.view_mut((0, 0), b.shape()).copy_from(&b);
    for j in usize::from(intercept)..a.ncols() {
        augmented_a[(a.nrows() + j, j)] = penalty_scale;
    }
    least_squares(&augmented_a, &augmented_b, tolerance)
}
