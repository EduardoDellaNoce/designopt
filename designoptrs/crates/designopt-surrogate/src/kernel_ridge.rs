//! Kernel ridge regression: [`KernelRidgeSurrogate`], and the kernels that the support vector models share.

// The tiled Cholesky factorization returns the factor and the failures of `Cholesky::new`, in less time.
use crate::gaussian_process::gaussian_cholesky::cholesky;
use crate::gaussian_process::{location_scale, transform};
use crate::linalg::{PREDICTION_BLOCK_ROWS, array, least_squares, predict_in_blocks, row_blocks};
use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, Dyn, linalg::Cholesky};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Kernel of kernel ridge regression and of the support vector models, for rows `x` and `z`.
///
/// A kernel is an inner product in a feature space, so a linear model in that space is nonlinear in the design
/// variables. The sigmoid kernel and a polynomial kernel with a negative coefficient need not be positive
/// semidefinite; such a kernel is not an inner product. The support vector machine restricts its kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegressionKernel {
    /// `x'z`.
    Linear,
    /// `exp(-gamma ||x - z||^2)`.
    RadialBasis,
    /// `(gamma x'z + coefficient)^degree`.
    Polynomial,
    /// `tanh(gamma x'z + coefficient)`.
    Sigmoid,
}

/// Options of [`KernelRidgeSurrogate`].
#[derive(Debug, Clone)]
pub struct KernelRidgeOptions {
    /// Kernel. Default: [`RegressionKernel::RadialBasis`].
    pub kernel: RegressionKernel,
    /// Ridge penalty on the squared function norm, finite and nonnegative. Default: `1.0`.
    ///
    /// A larger value gives a smoother fit that follows the data less closely. Zero interpolates the data when
    /// the kernel matrix is invertible.
    pub alpha: f64,
    /// Kernel scale `gamma`, finite and positive. Default: `None`, which uses `1 / variables`.
    /// A larger value gives a narrower radial-basis kernel.
    pub gamma: Option<f64>,
    /// Polynomial degree. Default: `3`. It must fit in `i32`.
    pub degree: u32,
    /// Polynomial and sigmoid coefficient, finite. Default: `1.0`.
    pub coefficient: f64,
    /// Scale each design column to zero mean and unit population standard deviation before the fit.
    /// Default: `true`. A constant column keeps unit scale.
    pub standardize: bool,
}

impl Default for KernelRidgeOptions {
    fn default() -> Self {
        Self {
            kernel: RegressionKernel::RadialBasis,
            alpha: 1.0,
            gamma: None,
            degree: 3,
            coefficient: 1.0,
            standardize: true,
        }
    }
}

#[derive(Debug, Clone)]
struct KernelRidgeFit {
    options: KernelRidgeOptions,
    centers: Array2<f64>,
    mean: Array1<f64>,
    scale: Array1<f64>,
    gamma: f64,
    dual: Array2<f64>,
    certified_cholesky: bool,
    response_scale: Array1<f64>,
}

/// Kernel ridge regression surrogate.
///
/// Kernel ridge regression fits a linear model in the feature space of a kernel `k`, with a ridge penalty
/// `alpha` on the squared norm of the function. By the representer theorem, the prediction is
/// `f(x) = sum_i c_i k(x, x_i)` over the training rows, and the coefficients solve `(K + alpha I) c = y`. All
/// response columns share one kernel system. The model has no intercept: responses are not centered, so a
/// radial-basis prediction tends to zero far from the data. The penalty interpretation needs a positive
/// semidefinite kernel; with an indefinite kernel, the fit is only the algebraic regularized solve.
///
/// The model predicts a mean only. It has no predictive uncertainty. Each fit solves one `n`-by-`n` system. The
/// reference solve is a minimum-norm singular value decomposition (SVD). A Cholesky solve replaces it only when a
/// certificate proves that the SVD would report full numerical rank `n`, so the two solves differ only by
/// rounding. Radial-basis, linear, and nonnegative-coefficient polynomial kernels can be certified; the sigmoid
/// kernel can be indefinite and always uses the SVD.
#[derive(Debug, Clone, Default)]
pub struct KernelRidgeSurrogate {
    /// Options of the next fit.
    pub options: KernelRidgeOptions,
    data: Option<TrainingData>,
    fitted: Option<KernelRidgeFit>,
    /// Numerical rank of the system of the last fit; the row count after a certified Cholesky solve.
    /// `None` before the first fit.
    pub numerical_rank: Option<usize>,
}

impl KernelRidgeSurrogate {
    /// Create an unfitted model. The fit validates the options.
    pub fn new(options: KernelRidgeOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for KernelRidgeSurrogate {
    /// Predict the mean `sum_i c_i k(x, x_i)` at finite query rows. The standard deviation is `None`.
    ///
    /// Large query batches run in row blocks, so the query-to-center matrix stays small. The guarded radial path
    /// makes its two decisions for the whole batch: the norm expansion applies only when it applies to every query
    /// row, and its means are used only when every block passes the roundoff bound. All blocks of one prediction
    /// call share these decisions. Changing the query batch can change rounding.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit or for an invalid query.
    /// [`DesignOptError::Numerical`] if a prediction is not finite.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.centers.ncols())?;
        let queries = transform(samples, &fit.mean, &fit.scale)?;
        let outputs = fit.dual.ncols();
        if fit.certified_cholesky && fit.options.kernel == RegressionKernel::RadialBasis {
            let expansion = ridge_norm_expansion_applies(queries.view(), fit.centers.view());
            let mut mean = Array2::zeros((queries.nrows(), outputs));
            let mut admitted = true;
            for rows in row_blocks(queries.nrows(), PREDICTION_BLOCK_ROWS) {
                let rows = ndarray::Slice::from(rows);
                let block = queries.slice_axis(ndarray::Axis(0), rows);
                let fast = ridge_radial_matrix(block, fit.centers.view(), fit.gamma, expansion);
                let block_mean = fast.values.dot(&fit.dual);
                if !ridge_prediction_bound(&fast, &fit.dual, &fit.response_scale, block_mean.view())
                {
                    admitted = false;
                    break;
                }
                mean.slice_axis_mut(ndarray::Axis(0), rows)
                    .assign(&block_mean);
            }
            if admitted {
                return Prediction::new(mean, None, None);
            }
        }
        let mean = predict_in_blocks(queries.view(), outputs, PREDICTION_BLOCK_ROWS, |rows| {
            let kernel = kernel_matrix(
                rows,
                fit.centers.view(),
                fit.options.kernel,
                fit.gamma,
                fit.options.degree,
                fit.options.coefficient,
            )?;
            Ok(kernel.dot(&fit.dual))
        })?;
        Prediction::new(mean, None, None)
    }
}

impl TrainableModel for KernelRidgeSurrogate {
    /// Fit without weights. See [`TrainableModel::fit_weighted`].
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Solve `(sqrt(W) K sqrt(W) + alpha I) c = sqrt(W) Y` and keep the dual coefficients `sqrt(W) c`.
    ///
    /// Rows with a nonfinite value are dropped. The weights keep their absolute scale, so scaling every weight
    /// changes the relative regularization. The standardization ignores the weights. A failed fit leaves the model
    /// unchanged.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if `alpha` is negative or not finite, `gamma` is not finite and positive,
    /// `coefficient` is not finite, `degree` exceeds `i32::MAX`, or the data or weights are invalid.
    /// [`DesignOptError::Numerical`] if the solve fails.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        if !self.options.alpha.is_finite()
            || self.options.alpha < 0.0
            || self
                .options
                .gamma
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
            || !self.options.coefficient.is_finite()
            || self.options.degree > i32::MAX as u32
        {
            return Err(DesignOptError::InvalidInput("kernel ridge requires nonnegative finite alpha, positive finite gamma, finite coefficient, and degree fitting i32".into()));
        }
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let (mean, scale) = location_scale(data.samples.view(), self.options.standardize)?;
        let centers = transform(data.samples.view(), &mean, &scale)?;
        let gamma = self.options.gamma.unwrap_or(1.0 / samples.ncols() as f64);
        let roots = data
            .sample_weights
            .as_ref()
            .map_or_else(|| Array1::ones(centers.nrows()), |w| w.mapv(f64::sqrt));
        let b = DMatrix::from_fn(centers.nrows(), measures.ncols(), |i, j| {
            roots[i] * data.measures[[i, j]]
        });
        let fast = if self.options.kernel == RegressionKernel::RadialBasis {
            ridge_guarded_training(centers.view(), roots.view(), &b, gamma, self.options.alpha)
        } else {
            None
        };
        let (coefficients, rank, certified_cholesky) = if let Some(coefficients) = fast {
            (coefficients, centers.nrows(), true)
        } else {
            let private_training = if self.options.kernel == RegressionKernel::RadialBasis
                && (1.0e-50..=1.0e50).contains(&self.options.alpha)
            {
                ridge_symmetric_training_kernel(centers.view(), gamma)
            } else {
                None
            };
            let kernel = match private_training {
                Some(kernel) => kernel,
                None => self_kernel_matrix(
                    centers.view(),
                    self.options.kernel,
                    gamma,
                    self.options.degree,
                    self.options.coefficient,
                )?,
            };
            let a = DMatrix::from_fn(centers.nrows(), centers.nrows(), |i, j| {
                roots[i] * kernel[[i, j]] * roots[j] + if i == j { self.options.alpha } else { 0.0 }
            });
            // Keep the stable kernel for fitting and for every SVD fallback.
            // A successful factorization alone does not establish the SVD numerical rank.
            let moderate_alpha = (1.0e-50..=1.0e50).contains(&self.options.alpha);
            let admitted = match self.options.kernel {
                RegressionKernel::RadialBasis if moderate_alpha => ridge_radial_cholesky(
                    &a,
                    &b,
                    centers.view(),
                    roots.view(),
                    gamma,
                    self.options.alpha,
                ),
                // Linear kernels and polynomial kernels with a nonnegative coefficient are positive
                // semidefinite, so a well-conditioned system can pass the checked-inverse certificate.
                RegressionKernel::Linear if moderate_alpha => checked_cholesky_solve(&a, &b),
                RegressionKernel::Polynomial
                    if moderate_alpha && self.options.coefficient >= 0.0 =>
                {
                    checked_cholesky_solve(&a, &b)
                }
                // The sigmoid kernel can be indefinite, so it keeps the SVD.
                _ => None,
            };
            let certified_cholesky = admitted.is_some();
            let (coefficients, rank) = match admitted {
                Some(coefficients) => (coefficients, a.nrows()),
                None => least_squares(&a, &b, None)?,
            };
            (coefficients, rank, certified_cholesky)
        };
        let mut dual = array(&coefficients);
        for i in 0..dual.nrows() {
            dual.row_mut(i).mapv_inplace(|v| v * roots[i]);
        }
        self.fitted = Some(KernelRidgeFit {
            options: self.options.clone(),
            centers,
            mean,
            scale,
            gamma,
            dual,
            certified_cholesky,
            response_scale: Array1::from_shape_fn(data.measures.ncols(), |column| {
                data.measures
                    .column(column)
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0, f64::max)
            }),
        });
        self.data = Some(data);
        self.numerical_rank = Some(rank);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for KernelRidgeSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Keep the actual direct-square system and certified bounds against two different reference systems.
/// `old_difference` bounds its difference from the rounded system of the stable `hypot` formula (the "old"
/// system of the names below) in spectral and infinity norm.
/// `ideal_difference` bounds its difference from the exact Gaussian positive-semidefinite system, including diagonal rounding.
struct RidgeGuardedSystem {
    matrix: DMatrix<f64>,
    old_difference: f64,
    ideal_difference: f64,
}

/// Build a finite moderate radial system and bounds against the stable and the exact Gaussian systems.
/// Inputs are stored finite center rows, nonnegative stored square-root weights, weighted responses, gamma, and positive alpha.
/// Return the actual rounded matrix and two norm bounds. Return None for uncertain ranges or arithmetic.
///
/// Stored coordinates, weights, gamma, and alpha are exact real constants in the reference argument.
/// The exact Gaussian matrix has entries exp(-gamma*sum((x_i-x_j)^2)). It is positive semidefinite.
/// Congruence by the diagonal root-weight matrix preserves that property. Adding alpha*I gives minimum eigenvalue at least alpha.
/// Direct-distance arithmetic and weighting give an entrywise envelope for the actual matrix minus this reference.
/// Diagonal multiplication and addition require their own envelope. The old/fast envelope has an exact zero diagonal.
///
/// The comparison assumes round-to-nearest float64 arithmetic, gradual underflow,
/// and at most eight epsilon units of relative error per hypot, sqrt, and exp on the admitted domain.
/// Rust does not guarantee this global library bound. Qualification tests finite cases, not the complete domain.
/// The polynomial witness of the stable fallback does not use this library assumption.
fn ridge_guarded_system(
    centers: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    response: &DMatrix<f64>,
    gamma: f64,
    alpha: f64,
) -> Option<RidgeGuardedSystem> {
    let count = centers.nrows();
    let width = centers.ncols();
    if count < 2
        || width == 0
        || width > 64
        || roots.len() != count
        || response.nrows() != count
        || !(1.0e-4..=1.0e4).contains(&alpha)
        || !(1.0e-8..=1.0e8).contains(&gamma)
        || centers.iter().any(|value| {
            !value.is_finite() || (*value != 0.0 && !(1.0e-100..=1.0e4).contains(&value.abs()))
        })
        || roots.iter().any(|value| {
            !value.is_finite()
                || *value < 0.0
                || (*value != 0.0 && !(1.0e-10..=1.0e10).contains(value))
        })
        || response.iter().any(|value| {
            !value.is_finite() || (*value != 0.0 && !(1.0e-50..=1.0e50).contains(&value.abs()))
        })
    {
        return None;
    }
    let comparison_roundoff = ridge_roundoff(64 * width + 128);
    let direct_roundoff = ridge_roundoff(2 * width + 2);
    let weighted_roundoff = ridge_roundoff(16);
    let diagonal_roundoff = ridge_roundoff(2);
    let mut matrix = DMatrix::zeros(count, count);
    let mut difference_rows = vec![0.0; count];
    let mut ideal_rows = vec![0.0; count];
    for row in 0..count {
        let diagonal = roots[row] * roots[row] + alpha;
        matrix[(row, row)] = diagonal;
        // Two positive operations round r_i^2+alpha. Inflate its computed scale to bound the exact positive sum.
        ideal_rows[row] =
            diagonal_roundoff * diagonal * (1.0 + 64.0 * f64::EPSILON) + f64::MIN_POSITIVE;
        let point = centers.row(row);
        for start in (0..row).step_by(4) {
            let lanes = (row - start).min(4);
            // Repeat the last active point in inactive lanes. Such lanes cannot introduce a new failure condition.
            let points = [
                centers.row(start),
                centers.row(start + 1.min(lanes - 1)),
                centers.row(start + 2.min(lanes - 1)),
                centers.row(start + 3.min(lanes - 1)),
            ];
            let mut squared = [0.0; 4];
            let mut invalid = false;
            for (coordinate, &value) in point.iter().enumerate() {
                let differences = [
                    value - points[0][coordinate],
                    value - points[1][coordinate],
                    value - points[2][coordinate],
                    value - points[3][coordinate],
                ];
                for lane in 0..4 {
                    let term = differences[lane] * differences[lane];
                    invalid |= !term.is_finite() || (differences[lane] != 0.0 && !term.is_normal());
                    // Each active lane accumulates its squared terms in increasing coordinate order.
                    squared[lane] += term;
                }
            }
            if invalid {
                return None;
            }
            // Finish lanes in column order. This keeps every accumulation bit of the old/fast envelope.
            for (lane, &squared_distance) in squared.iter().enumerate().take(lanes) {
                let column = start + lane;
                let exponent = gamma * squared_distance;
                if !exponent.is_finite()
                    || exponent > 64.0
                    || (exponent != 0.0 && !exponent.is_normal())
                {
                    return None;
                }
                let value = (-exponent).exp();
                let kernel_difference =
                    ridge_radial_error(exponent, comparison_roundoff * exponent, value)
                        + 16.0 * f64::EPSILON * value;
                if !kernel_difference.is_finite() {
                    return None;
                }
                let forward = roots[row] * value * roots[column];
                let reverse = roots[column] * value * roots[row];
                matrix[(row, column)] = forward;
                matrix[(column, row)] = reverse;
                let error = (roots[row] * roots[column] * kernel_difference
                    + weighted_roundoff * forward.abs().max(reverse.abs())
                    + f64::MIN_POSITIVE)
                    * (1.0 + 64.0 * f64::EPSILON);
                if !error.is_finite() {
                    return None;
                }
                difference_rows[row] += error;
                difference_rows[column] += error;

                // Bound direct arithmetic against the exact Gaussian exponent of stored coordinates.
                // The enlargement also converts an exact-relative bound into a computed-exponent bound.
                let ideal_exponent_error =
                    direct_roundoff * exponent * (1.0 + 8.0 * direct_roundoff);
                let ideal_kernel_error = ridge_radial_error(exponent, ideal_exponent_error, value);
                let ideal_error = (roots[row] * roots[column] * ideal_kernel_error
                    + weighted_roundoff * forward.abs().max(reverse.abs())
                    + f64::MIN_POSITIVE)
                    * (1.0 + 64.0 * f64::EPSILON);
                if !ideal_error.is_finite() {
                    return None;
                }
                ideal_rows[row] += ideal_error;
                ideal_rows[column] += ideal_error;
            }
        }
    }
    let old_difference = difference_rows.into_iter().fold(0.0_f64, f64::max)
        * (1.0 + 4.0 * ridge_roundoff(count + 8))
        + f64::MIN_POSITIVE;
    let ideal_difference = ideal_rows.into_iter().fold(0.0_f64, f64::max)
        * (1.0 + 4.0 * ridge_roundoff(count + 8))
        + f64::MIN_POSITIVE;
    if !old_difference.is_finite() || !ideal_difference.is_finite() {
        return None;
    }
    Some(RidgeGuardedSystem {
        matrix,
        old_difference,
        ideal_difference,
    })
}

/// Solve a moderate radial system only after certifying its actual matrix and the stable matrix.
/// Return coefficients for finite aligned input rows and responses. Return None for the stable fallback.
/// The Gaussian positive semidefinite (PSD) bound replaces the polynomial witness only in this guarded path.
/// The path keeps the SVD rank cutoff, the 64-fold rank margin, the arithmetic-range guard, and the residual
/// criterion of the stable system.
fn ridge_guarded_training(
    centers: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    response: &DMatrix<f64>,
    gamma: f64,
    alpha: f64,
) -> Option<DMatrix<f64>> {
    let count = centers.nrows();
    let RidgeGuardedSystem {
        matrix,
        old_difference,
        ideal_difference,
    } = ridge_guarded_system(centers, roots, response, gamma, alpha)?;
    let (one, infinity) = ridge_matrix_norms(&matrix)?;
    let old_largest = (one.sqrt() * infinity.sqrt() + old_difference) * (1.0 + 32.0 * f64::EPSILON);
    // The ideal envelope includes diagonal rounding; the old/fast envelope alone does not.
    let old_smallest = (alpha - ideal_difference - old_difference) * (1.0 - 32.0 * f64::EPSILON)
        - f64::MIN_POSITIVE;
    let rank_cutoff = f64::EPSILON * count as f64 * old_largest;
    let arithmetic = ridge_roundoff(2 * count + 8);
    if !old_smallest.is_finite()
        || old_smallest <= 64.0 * rank_cutoff
        || arithmetic * (old_largest / old_smallest) > f64::EPSILON.sqrt()
    {
        return None;
    }
    let inverse_old = (count as f64).sqrt() / old_smallest * (1.0 + 64.0 * f64::EPSILON);
    if !ridge_svd_arithmetic_range(&matrix, response, inverse_old) {
        return None;
    }
    let factor = cholesky(matrix.clone())?;
    let solution = factor.solve(response);
    if !solution.iter().all(|value| value.is_finite()) {
        return None;
    }
    let residual = response - &matrix * &solution;
    if !residual.iter().all(|value| value.is_finite()) {
        return None;
    }
    for column in 0..response.ncols() {
        let x_norm = solution
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let b_norm = response
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let r_norm = residual
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        // This stable-system check adds a nonnegative perturbation term, so it also implies the direct-system check.
        let residual_old = r_norm
            + arithmetic * (infinity * x_norm + b_norm)
            + old_difference * x_norm
            + f64::MIN_POSITIVE;
        let forward_old = inverse_old * residual_old;
        if !forward_old.is_finite() || forward_old > f64::EPSILON.sqrt() * (1.0 + x_norm) {
            return None;
        }
    }
    Some(solution)
}

/// Keep a kernel-ridge-only matrix and an absolute error envelope for each query row.
/// The envelope compares its entries with the stable radial formula.
struct RidgeRadialMatrix {
    values: Array2<f64>,
    row_error: Array1<f64>,
}

/// Bound accumulated float64 roundoff for a stated number of arithmetic operations.
/// Return infinity when the usual finite-precision denominator is not safely positive.
fn ridge_roundoff(operations: usize) -> f64 {
    let amount = operations as f64 * f64::EPSILON;
    if amount < 0.5 {
        amount / (1.0 - amount)
    } else {
        f64::INFINITY
    }
}

/// Evaluate one stable radial value for finite, equal-width coordinate rows.
fn ridge_stable_pair(left: ArrayView1<'_, f64>, right: ArrayView1<'_, f64>, gamma: f64) -> f64 {
    let norm = left
        .iter()
        .zip(right.iter())
        .fold(0.0_f64, |norm, (&a, &b)| norm.hypot(a - b));
    (-(gamma.sqrt() * norm).powi(2)).exp()
}

/// Build a private radial training matrix from finite moderate rows and gamma, or return None for public-kernel fallback.
/// Nonzero coordinates and gamma must lie in `[1e-50,1e50]`. Each pair keeps the coordinate order of the stable formula.
/// The unit diagonal follows hypot of zero differences and exp(0)=1. Opposite entries reuse radial symmetry.
/// Weighting keeps the multiplication order of the stable path. Four independent pairs interleave the same
/// coordinate-order hypot folds.
fn ridge_symmetric_training_kernel(
    centers: ArrayView2<'_, f64>,
    gamma: f64,
) -> Option<Array2<f64>> {
    if centers.ncols() == 0
        || !(1.0e-50..=1.0e50).contains(&gamma)
        || centers.iter().any(|value| {
            !value.is_finite() || (*value != 0.0 && !(1.0e-50..=1.0e50).contains(&value.abs()))
        })
    {
        return None;
    }
    let count = centers.nrows();
    let root_gamma = gamma.sqrt();
    let mut kernel = Array2::zeros((count, count));
    for row in 0..count {
        kernel[[row, row]] = 1.0;
        let point = centers.row(row);
        let mut column = 0;
        while column + 4 <= row {
            let points = [
                centers.row(column),
                centers.row(column + 1),
                centers.row(column + 2),
                centers.row(column + 3),
            ];
            let mut norms = [0.0_f64; 4];
            // Each lane keeps the subtraction and the coordinate-order hypot fold of the stable formula.
            for coordinate in 0..centers.ncols() {
                let value = point[coordinate];
                norms[0] = norms[0].hypot(value - points[0][coordinate]);
                norms[1] = norms[1].hypot(value - points[1][coordinate]);
                norms[2] = norms[2].hypot(value - points[2][coordinate]);
                norms[3] = norms[3].hypot(value - points[3][coordinate]);
            }
            for lane in 0..4 {
                let value = (-(root_gamma * norms[lane]).powi(2)).exp();
                if !value.is_finite() {
                    return None;
                }
                kernel[[row, column + lane]] = value;
                kernel[[column + lane, row]] = value;
            }
            column += 4;
        }
        while column < row {
            let value = ridge_stable_pair(point, centers.row(column), gamma);
            if !value.is_finite() {
                return None;
            }
            kernel[[row, column]] = value;
            kernel[[column, row]] = value;
            column += 1;
        }
    }
    Some(kernel)
}

/// Convert a finite nonnegative exponent error into an absolute radial-value envelope.
/// Return infinity when the small-error exponential bound is not applicable.
fn ridge_radial_error(exponent: f64, error: f64, value: f64) -> f64 {
    if !exponent.is_finite() || !error.is_finite() || error > 0.125 {
        return f64::INFINITY;
    }
    // exp(error)<=1+2*error on [0,0.125], so the bound needs no extra exponential.
    error * (1.0 + error) * (value * (1.0 + 2.0 * error)).min(1.0)
        + 8.0 * f64::EPSILON * value
        + f64::MIN_POSITIVE
}

/// Use direct squared differences when norm expansion cancels or overflows.
/// Keep the stable hypot formula for nonnormal products, overflow, or uncertain exponent error.
fn ridge_direct_pair(
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
    gamma: f64,
) -> (f64, f64) {
    let mut squared = 0.0;
    for (&a, &b) in left.iter().zip(right.iter()) {
        let difference = a - b;
        let term = difference * difference;
        if !term.is_finite() || (difference != 0.0 && term < f64::MIN_POSITIVE) {
            return (ridge_stable_pair(left, right, gamma), 0.0);
        }
        squared += term;
    }
    let exponent = gamma * squared;
    let error = ridge_roundoff(8 * left.len() + 32) * exponent;
    let value = (-exponent).exp();
    let bound = ridge_radial_error(exponent, error, value);
    if !bound.is_finite() {
        (ridge_stable_pair(left, right, gamma), 0.0)
    } else {
        (value, bound)
    }
}

/// Return the squared Euclidean norm of a finite row, or NaN when a coordinate square is not a normal float.
/// Relative dot-product bounds require normal coordinate products. A nonnormal square disables expansion.
fn ridge_squared_norm(row: ArrayView1<'_, f64>) -> f64 {
    let mut norm = 0.0;
    for &value in row {
        let term = value * value;
        if !term.is_finite() || (value != 0.0 && !term.is_normal()) {
            return f64::NAN;
        }
        norm += term;
    }
    norm
}

/// Return true when every row of both finite row sets has a finite squared norm with normal coordinate squares.
/// Then the norm expansion `|a|^2 + |b|^2 - 2 a.b` can evaluate the squared distances of the whole batch.
/// This is one decision for a complete query batch, so a blocked prediction makes it before its first block.
fn ridge_norm_expansion_applies(left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>) -> bool {
    left.rows()
        .into_iter()
        .chain(right.rows())
        .all(|row| ridge_squared_norm(row).is_finite())
}

/// Evaluate private kernel ridge radial values from finite aligned rows and positive gamma.
/// Matrix multiplication expands squared distance. Its error bound detects cancellation near coincident or translated rows.
/// Direct squared differences avoid cancellation. Stable hypot handles remaining extreme-value cases.
/// `expansion` is `ridge_norm_expansion_applies` of the complete query batch and the centers. Without it,
/// every entry uses the direct formula. Each row then depends only on its own coordinates and on `expansion`.
fn ridge_radial_matrix(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    gamma: f64,
    expansion: bool,
) -> RidgeRadialMatrix {
    let width = left.ncols();
    let distance_roundoff = ridge_roundoff(2 * width + 8);
    let reference_roundoff = ridge_roundoff(4 * width + 16);
    let left_norm = Array1::from_shape_fn(left.nrows(), |row| ridge_squared_norm(left.row(row)));
    let right_norm = Array1::from_shape_fn(right.nrows(), |row| ridge_squared_norm(right.row(row)));
    let left_root_norm = left_norm.mapv(f64::sqrt);
    let right_root_norm = right_norm.mapv(f64::sqrt);
    let finite_norms = expansion;
    let mut values = if finite_norms {
        left.dot(&right.t())
    } else {
        Array2::zeros((left.nrows(), right.nrows()))
    };
    let mut row_error = Array1::<f64>::zeros(left.nrows());
    for (row, mut values_row) in values.outer_iter_mut().enumerate() {
        let norm = left_norm[row];
        let root_norm = left_root_norm[row];
        let mut maximum_error = 0.0_f64;
        for (column, slot) in values_row.iter_mut().enumerate() {
            let expanded = if finite_norms {
                let sum = norm + right_norm[column];
                let squared = sum - 2.0 * *slot;
                let magnitude = sum + 2.0 * root_norm * right_root_norm[column];
                let distance_error = distance_roundoff * magnitude;
                if !squared.is_finite()
                    || !distance_error.is_normal()
                    || squared <= 16.0 * distance_error
                {
                    None
                } else {
                    let exponent = gamma * squared;
                    let exponent_error = gamma * distance_error + reference_roundoff * exponent;
                    let value = (-exponent).exp();
                    let bound = ridge_radial_error(exponent, exponent_error, value);
                    bound.is_finite().then_some((value, bound))
                }
            } else {
                None
            };
            let (value, error) = expanded
                .unwrap_or_else(|| ridge_direct_pair(left.row(row), right.row(column), gamma));
            *slot = value;
            maximum_error = maximum_error.max(error);
        }
        row_error[row] = maximum_error;
    }
    RidgeRadialMatrix { values, row_error }
}

/// Admit private fast predictions only when a propagated, response-scaled roundoff budget covers every output.
/// The budget scales with the number of model terms, not a blanket relative comparison of predictions near zero.
fn ridge_prediction_bound(
    fast: &RidgeRadialMatrix,
    dual: &Array2<f64>,
    response_scale: &Array1<f64>,
    mean: ArrayView2<'_, f64>,
) -> bool {
    if !mean.iter().all(|value| value.is_finite()) {
        return false;
    }
    let summation = ridge_roundoff(2 * dual.nrows() + 4);
    for output in 0..dual.ncols() {
        let coefficient_norm: f64 = dual.column(output).iter().map(|value| value.abs()).sum();
        let budget =
            4096.0 * f64::EPSILON * (dual.nrows() + 1) as f64 * (1.0 + response_scale[output]);
        for row in 0..mean.nrows() {
            let bound = (fast.row_error[row] + 2.0 * summation) * coefficient_norm;
            if !bound.is_finite() || bound > budget {
                return false;
            }
        }
    }
    true
}

/// Keep a factor and certified inverse-norm bounds for a finite square kernel ridge system.
struct RidgeCholeskyCertificate {
    factor: Cholesky<f64, Dyn>,
    inverse_infinity: f64,
}

/// Bound an ordinary radial system's inverse infinity norm through a positive-semidefinite comparison.
/// Inputs are the actual rounded weighted system, finite center rows, square-root weights, gamma, and alpha.
/// Return (inverse-norm upper bound, matrix perturbation upper bound), or None when admission is uncertain.
///
/// Scaled float64 coordinates are exact constants in this argument. Their exact Gram matrix is G.
/// Positive float64 coefficients define `P(t)=sum(c[k]*t^k)`, with degree 16.
/// Each entrywise power of G is a Gram matrix of tensor features. Thus P(G) is positive semidefinite.
/// Nonnegative float64 amplitudes define S=diag(amplitude)*P(G)*diag(amplitude), which is also positive semidefinite.
/// No accuracy assumption about hypot, sqrt, or exp enters this positive-semidefinite statement.
/// We compare the actual system with S+alpha*I, including polynomial evaluation and matrix-product rounding.
/// A one/infinity norm bound on this difference gives sigma_min(A)>=alpha-norm(A-S-alpha*I,2).
/// The positive margin must exceed the SVD rank cutoff by a factor of 64.
fn ridge_psd_inverse_bound(
    matrix: &DMatrix<f64>,
    centers: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    gamma: f64,
    alpha: f64,
) -> Option<(f64, f64)> {
    let count = matrix.nrows();
    if count == 0
        || matrix.ncols() != count
        || centers.nrows() != count
        || roots.len() != count
        || centers.ncols() == 0
        || !alpha.is_finite()
        || alpha < 1.0e-200
        || !gamma.is_finite()
        || gamma <= 0.0
    {
        return None;
    }
    let (a_one, a_infinity) = ridge_matrix_norms(matrix)?;
    let largest_bound = a_one.sqrt() * a_infinity.sqrt() * (1.0 + 16.0 * f64::EPSILON);
    let arithmetic = ridge_roundoff(2 * count + 8);
    let rank_threshold = f64::EPSILON * count as f64 * largest_bound;
    // Even a perfect PSD comparison cannot give a lower bound above alpha. Reject impossible admissions early.
    if alpha <= 64.0 * rank_threshold || arithmetic * (largest_bound / alpha) > f64::EPSILON.sqrt()
    {
        return None;
    }
    let coordinate_scale = (2.0 * gamma).sqrt();
    if !coordinate_scale.is_finite() || coordinate_scale == 0.0 {
        return None;
    }
    let scaled = centers.mapv(|value| coordinate_scale * value);
    // Nonnormal coordinate products complicate relative bounds. Other certificates handle those cases.
    if scaled
        .iter()
        .any(|value| !value.is_finite() || (*value != 0.0 && value.abs() < 1.0e-150))
    {
        return None;
    }
    let norm_roundoff = ridge_roundoff(2 * centers.ncols() + 8);
    let norm_enlargement = 1.0 + 4.0 * norm_roundoff;
    let mut amplitude = Vec::with_capacity(count);
    for row in 0..count {
        let norm: f64 = scaled.row(row).iter().map(|value| value * value).sum();
        let upper = norm * norm_enlargement + f64::MIN_POSITIVE;
        if !upper.is_finite() || upper > 8.0 || !roots[row].is_finite() || roots[row] < 0.0 {
            return None;
        }
        // The returned exponential and product are exact constants in S, not approximations in its PSD proof.
        let value = roots[row] * (-0.5 * norm).exp();
        if !value.is_finite() || value > 1.0e100 || (value != 0.0 && value < 1.0e-100) {
            return None;
        }
        amplitude.push(value);
    }
    let products = scaled.dot(&scaled.t());
    let mut coefficient = [1.0; 17];
    for degree in 1..coefficient.len() {
        coefficient[degree] = coefficient[degree - 1] / degree as f64;
    }
    // Evaluate positive envelopes once at |t|=8. Horner's rule gives both P_abs and its derivative.
    let mut absolute_polynomial = coefficient[16];
    let mut derivative = 0.0;
    for degree in (0..16).rev() {
        derivative = derivative * 8.0 + absolute_polynomial;
        absolute_polynomial = absolute_polynomial * 8.0 + coefficient[degree];
    }
    let polynomial_roundoff = ridge_roundoff(2 * coefficient.len() + 8);
    let envelope_enlargement = 1.0 + 4.0 * polynomial_roundoff;
    absolute_polynomial *= envelope_enlargement;
    derivative *= envelope_enlargement;
    // Cauchy-Schwarz bounds every absolute dot-product sum by 8 under the row-norm restriction.
    let dot_error = 8.0 * norm_roundoff * norm_enlargement + f64::MIN_POSITIVE;
    // The final term bounds gradual-underflow errors through all Horner multiplications by |t|<=8.
    let polynomial_error = (polynomial_roundoff * absolute_polynomial
        + derivative * dot_error
        + f64::MIN_POSITIVE * 8.0_f64.powi(20))
        * envelope_enlargement;
    if !polynomial_error.is_finite() {
        return None;
    }
    let mut symmetric_error = vec![0.0; count];
    let weighted_roundoff = ridge_roundoff(4);
    let diagonal_roundoff = ridge_roundoff(2);
    for row in 0..count {
        for column in 0..=row {
            let product = products[[row, column]];
            let reverse_product = products[[column, row]];
            if !product.is_finite()
                || product.abs() + dot_error > 8.0
                || !reverse_product.is_finite()
                || reverse_product.abs() + dot_error > 8.0
            {
                return None;
            }
            let evaluate = |value: f64| {
                let mut polynomial = coefficient[16];
                for degree in (0..16).rev() {
                    polynomial = polynomial * value + coefficient[degree];
                }
                polynomial
            };
            let polynomial = evaluate(product);
            // GEMM may use different reductions for opposite entries. Reuse only identical results.
            let reverse_polynomial = if product.to_bits() == reverse_product.to_bits() {
                polynomial
            } else {
                evaluate(reverse_product)
            };
            let diagonal = if row == column { alpha } else { 0.0 };
            let forward = amplitude[row] * polynomial * amplitude[column] + diagonal;
            let reverse = amplitude[column] * reverse_polynomial * amplitude[row] + diagonal;
            let difference = (matrix[(row, column)] - forward)
                .abs()
                .max((matrix[(column, row)] - reverse).abs());
            let pair_scale = amplitude[row] * amplitude[column];
            let underflow = f64::MIN_POSITIVE * (1.0 + amplitude[row] + amplitude[column]);
            let error = (difference
                + pair_scale
                    * (polynomial_error
                        + weighted_roundoff * polynomial.abs().max(reverse_polynomial.abs()))
                + diagonal_roundoff * diagonal
                + underflow)
                * (1.0 + 64.0 * f64::EPSILON);
            if !error.is_finite() {
                return None;
            }
            symmetric_error[row] += error;
            if row != column {
                symmetric_error[column] += error;
            }
        }
    }
    // This symmetric entrywise envelope bounds both matrix norms, even if weighting rounded A asymmetrically.
    let enlargement = 1.0 + 4.0 * ridge_roundoff(count + 8);
    let perturbation = symmetric_error.into_iter().fold(0.0_f64, f64::max)
        * enlargement
        * (1.0 + 16.0 * f64::EPSILON)
        + 2.0 * f64::MIN_POSITIVE;
    let singular_lower = (alpha - perturbation) * (1.0 - 8.0 * f64::EPSILON) - f64::MIN_POSITIVE;
    let condition_bound = largest_bound / singular_lower * (1.0 + 16.0 * f64::EPSILON);
    if !singular_lower.is_finite()
        || singular_lower <= 64.0 * rank_threshold
        || !condition_bound.is_finite()
        || arithmetic * condition_bound > f64::EPSILON.sqrt()
    {
        return None;
    }
    // ||A^-1||inf <= sqrt(n)*||A^-1||2 <= sqrt(n)/singular_lower.
    let inverse_infinity = (count as f64).sqrt() / singular_lower * (1.0 + 32.0 * f64::EPSILON);
    inverse_infinity
        .is_finite()
        .then_some((inverse_infinity, perturbation))
}

/// Solve an ordinary radial system by Cholesky after one of two full-rank certificates admits it.
///
/// Inputs: the actual rounded weighted system, its weighted responses, finite center rows, square-root weights,
/// gamma, and alpha. Output: the checked solution, or None for the SVD fallback.
///
/// The positive-semidefinite comparison ([`ridge_psd_inverse_bound`]) is tried first. When it admits the system but the
/// checked solve rejects the solution, the checked-inverse certificate ([`ridge_cholesky_certificate`]) tries again with
/// its own inverse bound. Both certificates factor the same matrix, so the second one reuses the first factor.
/// A factorization that fails here fails in the second certificate too, so that case returns None at once.
fn ridge_radial_cholesky(
    matrix: &DMatrix<f64>,
    response: &DMatrix<f64>,
    centers: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    gamma: f64,
    alpha: f64,
) -> Option<DMatrix<f64>> {
    let mut factor = None;
    if let Some((inverse_infinity, _)) =
        ridge_psd_inverse_bound(matrix, centers, roots, gamma, alpha)
    {
        let certificate = RidgeCholeskyCertificate {
            factor: cholesky(matrix.clone())?,
            inverse_infinity,
        };
        if let Some(solution) = ridge_cholesky_solution(matrix, response, &certificate) {
            return Some(solution);
        }
        factor = Some(certificate.factor);
    }
    ridge_cholesky_certificate(matrix, factor)
        .and_then(|certificate| ridge_cholesky_solution(matrix, response, &certificate))
}

/// Solve a symmetric positive-definite system by Cholesky after the checked-inverse certificate admits it.
///
/// Inputs: a finite square system `A` and its response columns. Output: the checked solution, or None, after which
/// the caller runs its singular value decomposition (SVD) solve. Kernel ridge uses it for linear and
/// nonnegative-coefficient polynomial kernels; radial-basis interpolation uses it for positive-definite bases
/// without a tail.
///
/// The certificate ([`ridge_cholesky_certificate`]) bounds the inverse norm from a computed inverse, not from the
/// matrix family. It requires the smallest singular value to exceed the SVD rank cutoff by a factor of 64, so an
/// admitted system also has SVD numerical rank `n`. A positive-semidefinite kernel plus a positive diagonal is
/// positive definite in exact arithmetic, so the factorization can succeed.
///
/// Before the inverse is formed, the factor screens the condition number. For `A = L L^T`, each pivot `L_kk^2`
/// lies between the smallest and the largest eigenvalue of `A`, so `(max L_kk / min L_kk)^2` is a lower bound of
/// the 2-norm condition number. The certificate needs `roundoff(2n+8) * condition <= sqrt(EPSILON)`. When the
/// pivot bound already exceeds that limit, the function returns None without the inverse and its residual product,
/// which cost about three times as much as the factorization. The screen chooses only which correct route runs.
pub(crate) fn checked_cholesky_solve(
    matrix: &DMatrix<f64>,
    response: &DMatrix<f64>,
) -> Option<DMatrix<f64>> {
    let count = matrix.nrows();
    if count == 0 || matrix.ncols() != count {
        return None;
    }
    let factor = cholesky(matrix.clone())?;
    let pivots = factor.l_dirty().diagonal();
    let largest = pivots.iter().copied().fold(0.0_f64, f64::max);
    let smallest = pivots.iter().copied().fold(f64::INFINITY, f64::min);
    let pivot_condition = (largest / smallest).powi(2);
    if !pivot_condition.is_finite()
        || ridge_roundoff(2 * count + 8) * pivot_condition > f64::EPSILON.sqrt()
    {
        return None;
    }
    ridge_cholesky_certificate(matrix, Some(factor))
        .and_then(|certificate| ridge_cholesky_solution(matrix, response, &certificate))
}

/// Return conservatively enlarged matrix one- and infinity-norms, or None for overflow/nonfinite entries.
/// Positive row/column sums use an explicit accumulated-roundoff allowance.
fn ridge_matrix_norms(matrix: &DMatrix<f64>) -> Option<(f64, f64)> {
    let mut rows = vec![0.0; matrix.nrows()];
    if matrix.nrows() == 0 {
        return Some((f64::MIN_POSITIVE, f64::MIN_POSITIVE));
    }
    let mut one = 0.0_f64;
    for column in matrix.as_slice().chunks_exact(matrix.nrows()) {
        let mut sum = 0.0;
        for (row_sum, &value) in rows.iter_mut().zip(column) {
            if !value.is_finite() {
                return None;
            }
            let magnitude = value.abs();
            sum += magnitude;
            *row_sum += magnitude;
        }
        one = one.max(sum);
    }
    let infinity = rows.into_iter().fold(0.0_f64, f64::max);
    let enlargement = 1.0 + 4.0 * ridge_roundoff(matrix.nrows().max(matrix.ncols()) + 4);
    let one = one * enlargement + f64::MIN_POSITIVE;
    let infinity = infinity * enlargement + f64::MIN_POSITIVE;
    (one.is_finite() && infinity.is_finite()).then_some((one, infinity))
}

/// Certify full numerical rank using a checked approximate inverse, not Cholesky success alone.
/// For R=I-A*B with norm(R)<1, norm(A^-1)<=norm(B)/(1-norm(R)).
/// Separate one/infinity bounds control singular values even when weighted rounding makes A slightly asymmetric.
///
/// Inputs: the finite square system and, optionally, its Cholesky factor from an earlier certificate.
/// The function factors the matrix only when no factor is supplied. Output: the factor and the certified
/// inverse infinity-norm bound, or None when the certificate fails.
fn ridge_cholesky_certificate(
    matrix: &DMatrix<f64>,
    factor: Option<Cholesky<f64, Dyn>>,
) -> Option<RidgeCholeskyCertificate> {
    let count = matrix.nrows();
    if count == 0 || matrix.ncols() != count {
        return None;
    }
    let (a_one, a_infinity) = ridge_matrix_norms(matrix)?;
    let factor = match factor {
        Some(factor) => factor,
        None => cholesky(matrix.clone())?,
    };
    let inverse = factor.inverse();
    let (b_one, b_infinity) = ridge_matrix_norms(&inverse)?;
    let residual = DMatrix::identity(count, count) - matrix * inverse;
    let (computed_one, computed_infinity) = ridge_matrix_norms(&residual)?;
    let arithmetic = ridge_roundoff(2 * count + 8);
    // Multiply reciprocal matrix scales before the small roundoff coefficient to avoid underflow.
    let residual_one = computed_one + arithmetic * (a_one * b_one);
    let residual_infinity = computed_infinity + arithmetic * (a_infinity * b_infinity);
    if residual_one >= 0.125 || residual_infinity >= 0.125 {
        return None;
    }
    let inverse_one = b_one / (1.0 - residual_one) * (1.0 + 8.0 * f64::EPSILON);
    let inverse_infinity = b_infinity / (1.0 - residual_infinity) * (1.0 + 8.0 * f64::EPSILON);
    let largest_bound = a_one.sqrt() * a_infinity.sqrt() * (1.0 + 16.0 * f64::EPSILON);
    let inverse_bound = inverse_one.sqrt() * inverse_infinity.sqrt() * (1.0 + 16.0 * f64::EPSILON);
    let condition_bound = largest_bound * inverse_bound;
    let rank_threshold = f64::EPSILON * count as f64 * largest_bound;
    if !condition_bound.is_finite()
        || 1.0 / inverse_bound <= 64.0 * rank_threshold
        || arithmetic * condition_bound > f64::EPSILON.sqrt()
    {
        return None;
    }
    Some(RidgeCholeskyCertificate {
        factor,
        inverse_infinity,
    })
}

/// Solve an admitted full-rank system and reject a nonfinite or inaccurate backward residual.
/// Each output has its own scale-aware forward-error bound through the certified inverse infinity norm.
fn ridge_cholesky_solution(
    matrix: &DMatrix<f64>,
    response: &DMatrix<f64>,
    certificate: &RidgeCholeskyCertificate,
) -> Option<DMatrix<f64>> {
    if response.nrows() != matrix.nrows() || !response.iter().all(|value| value.is_finite()) {
        return None;
    }
    // Keep extreme arithmetic on the SVD path. Its projections can overflow before division.
    if !ridge_svd_arithmetic_range(matrix, response, certificate.inverse_infinity) {
        return None;
    }
    let solution = certificate.factor.solve(response);
    if !solution.iter().all(|value| value.is_finite()) {
        return None;
    }
    let residual = response - matrix * &solution;
    if !residual.iter().all(|value| value.is_finite()) {
        return None;
    }
    let (_, a_infinity) = ridge_matrix_norms(matrix)?;
    let arithmetic = ridge_roundoff(2 * matrix.ncols() + 8);
    for column in 0..response.ncols() {
        let x_norm = solution
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let b_norm = response
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let r_norm = residual
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let residual_bound =
            r_norm + arithmetic * (a_infinity * x_norm + b_norm) + f64::MIN_POSITIVE;
        let forward_bound = certificate.inverse_infinity * residual_bound;
        if !forward_bound.is_finite() || forward_bound > f64::EPSILON.sqrt() * (1.0 + x_norm) {
            return None;
        }
    }
    Some(solution)
}

/// Keep extreme matrix, response-projection, and divided-response ranges on the SVD path.
/// Inputs are a finite square system, its response columns, and a positive inverse infinity-norm bound.
/// Return false conservatively. Do not manufacture an SVD error or broaden the set of successful fits.
///
/// The nalgebra SVD scales A before factorization, rescales its singular values, computes U^T*b,
/// divides by singular values, and computes V times that result. Both orthogonal projections can grow.
/// Nonzero matrix and response values must lie in `[1e-50,1e50]`, as must the inverse bound.
/// Products and squared products of these scales remain normal and finite with wide float64 range margins.
/// This guard selects the SVD for extreme values; it does not predict the exact error of the SVD.
fn ridge_svd_arithmetic_range(
    matrix: &DMatrix<f64>,
    response: &DMatrix<f64>,
    inverse_infinity: f64,
) -> bool {
    let count = matrix.nrows();
    if count == 0 || !(1.0e-50..=1.0e50).contains(&inverse_infinity) {
        return false;
    }
    let moderate = |value: &f64| {
        value.is_finite() && (*value == 0.0 || (1.0e-50..=1.0e50).contains(&value.abs()))
    };
    matrix.iter().all(moderate) && response.iter().all(moderate)
}

/// Smallest nonzero coordinate difference that the radial-basis kernel squares directly: 2^-500.
/// Its square, 2^-1000, is a normal float, so the direct sum keeps full relative accuracy.
const SMALLEST_DIRECT_DIFFERENCE: f64 = 3.054936363499605e-151;
/// Largest coordinate difference that the radial-basis kernel squares directly: 2^500.
/// A sum of fewer than 2^23 such squares stays finite.
const LARGEST_DIRECT_DIFFERENCE: f64 = 3.273390607896142e150;

/// Return the squared Euclidean distance of two equal-width finite rows as a direct sum of squares.
///
/// Input domain: every coordinate difference must be zero or have a magnitude in `[2^-500, 2^500]`.
/// Output: `Some(sum((a - b)^2))`, or None when a difference is outside that domain or the sum overflows.
/// Inside the domain every square is a normal float, so the sum has a relative rounding error of order
/// width times machine epsilon. Outside it, the caller uses [`stable_distance`], which is slower but stays
/// accurate for subnormal and huge differences. The result is the same for `(a, b)` and `(b, a)`, because
/// `a - b` and `b - a` differ only in sign.
pub(crate) fn direct_squared_distance(
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
) -> Option<f64> {
    let mut squared = 0.0;
    for (&a, &b) in left.iter().zip(right.iter()) {
        let difference = (a - b).abs();
        if difference != 0.0
            && !(SMALLEST_DIRECT_DIFFERENCE..=LARGEST_DIRECT_DIFFERENCE).contains(&difference)
        {
            return None;
        }
        squared += difference * difference;
    }
    squared.is_finite().then_some(squared)
}

/// Return the Euclidean distance of two equal-width finite rows as a coordinate-order `hypot` fold.
///
/// Input: two rows of finite coordinates. Output: a nonnegative distance, or infinity when it overflows.
/// The scaled `hypot` norm keeps relative accuracy for subnormal and huge differences.
pub(crate) fn stable_distance(left: ArrayView1<'_, f64>, right: ArrayView1<'_, f64>) -> f64 {
    left.iter()
        .zip(right.iter())
        .fold(0.0_f64, |norm, (&a, &b)| norm.hypot(a - b))
}

/// The part of one kernel entry that does not depend on gamma, the degree, or the coefficient.
///
/// A support-vector search changes only gamma between trials. It computes these values once per fold and
/// finishes each entry with [`kernel_value`]. The values give the same entries as [`kernel_matrix`], bit for bit.
#[derive(Debug, Clone, Copy)]
pub(crate) enum KernelInput {
    /// Radial basis: direct squared Euclidean distance from [`direct_squared_distance`].
    SquaredDistance(f64),
    /// Radial basis: `hypot` distance from [`stable_distance`] for subnormal or huge differences.
    Distance(f64),
    /// Linear, polynomial, and sigmoid kernels: the dot product of the two rows.
    Dot(f64),
}

/// Compute the gamma-independent input of one kernel entry for two equal-width finite rows.
///
/// Inputs: two rows and the kernel family. Output: the distance or the dot product that the family needs.
/// The output is the same for `(left, right)` and `(right, left)`: differences change only their sign, and
/// the dot product multiplies the same coordinate pairs in the same order.
pub(crate) fn kernel_input(
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
    kernel: RegressionKernel,
) -> KernelInput {
    match kernel {
        RegressionKernel::RadialBasis => match direct_squared_distance(left, right) {
            Some(squared) => KernelInput::SquaredDistance(squared),
            None => KernelInput::Distance(stable_distance(left, right)),
        },
        RegressionKernel::Linear | RegressionKernel::Polynomial | RegressionKernel::Sigmoid => {
            KernelInput::Dot(left.dot(&right))
        }
    }
}

/// Finish one kernel entry from its gamma-independent input.
///
/// Inputs: the input of [`kernel_input`] for the same family, positive finite gamma, the degree, and the
/// finite coefficient. Output: `exp(-gamma d^2)` (radial basis), `x'z` (linear), `(gamma x'z + c)^degree`
/// (polynomial), or `tanh(gamma x'z + c)` (sigmoid). The value can overflow; callers check finiteness.
pub(crate) fn kernel_value(
    input: KernelInput,
    kernel: RegressionKernel,
    gamma: f64,
    degree: u32,
    coefficient: f64,
) -> f64 {
    match input {
        KernelInput::SquaredDistance(squared) => (-(gamma * squared)).exp(),
        KernelInput::Distance(distance) => (-(gamma.sqrt() * distance).powi(2)).exp(),
        KernelInput::Dot(dot) => match kernel {
            RegressionKernel::Polynomial => (gamma * dot + coefficient).powi(degree as i32),
            RegressionKernel::Sigmoid => (gamma * dot + coefficient).tanh(),
            // `kernel_input` gives a dot product to the linear, polynomial, and sigmoid families only.
            RegressionKernel::Linear | RegressionKernel::RadialBasis => dot,
        },
    }
}

/// Reject the arguments that [`kernel_matrix`] cannot evaluate, with its input error.
///
/// Inputs: the two coordinate batches and the kernel controls. Output: `Ok` for finite batches of equal positive
/// width, positive finite gamma, finite coefficient, and a degree that fits `i32`.
pub(crate) fn validate_kernel_arguments(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    gamma: f64,
    degree: u32,
    coefficient: f64,
) -> Result<()> {
    if left.ncols() == 0
        || left.ncols() != right.ncols()
        || !left.iter().chain(right.iter()).all(|v| v.is_finite())
        || !gamma.is_finite()
        || gamma <= 0.0
        || !coefficient.is_finite()
        || degree > i32::MAX as u32
    {
        return Err(DesignOptError::InvalidInput("kernel arrays must be finite with equal positive widths, positive gamma, and finite kernel controls".into()));
    }
    Ok(())
}

/// Return the kernel matrix, or the numerical error of [`kernel_matrix`] when an entry is not finite.
pub(crate) fn finite_kernel(result: Array2<f64>) -> Result<Array2<f64>> {
    if !result.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "kernel values are not finite".into(),
        ));
    }
    Ok(result)
}

/// Return the kernel matrix between the rows of `left` and the rows of `right` (`left.nrows()` by
/// `right.nrows()`), with the formulas of [`RegressionKernel`].
///
/// The radial-basis distance is a direct sum of squares when every coordinate difference is zero or in
/// `[2^-500, 2^500]`. Otherwise it is a scaled `hypot` norm, which is slower but stays accurate for subnormal
/// and huge differences. Both sums have a relative rounding error of order width times machine epsilon.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if a batch has no column, the widths differ, a coordinate is not finite,
/// `gamma` is not finite and positive, `coefficient` is not finite, or `degree` exceeds `i32::MAX`.
/// [`DesignOptError::Numerical`] if an entry is not finite.
pub fn kernel_matrix(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    kernel: RegressionKernel,
    gamma: f64,
    degree: u32,
    coefficient: f64,
) -> Result<Array2<f64>> {
    validate_kernel_arguments(left, right, gamma, degree, coefficient)?;
    finite_kernel(Array2::from_shape_fn(
        (left.nrows(), right.nrows()),
        |(i, j)| {
            let input = kernel_input(left.row(i), right.row(j), kernel);
            kernel_value(input, kernel, gamma, degree, coefficient)
        },
    ))
}

/// Evaluate the training kernel of one finite coordinate batch with itself.
///
/// Inputs and errors are those of `kernel_matrix(samples, samples, ...)`, and the output is that matrix bit for bit.
/// Every kernel family here is exactly symmetric in its two rows (see [`kernel_input`]). The function therefore
/// computes the entries with `j <= i` and copies each one to `(j, i)`. This halves the kernel evaluations.
pub(crate) fn self_kernel_matrix(
    samples: ArrayView2<'_, f64>,
    kernel: RegressionKernel,
    gamma: f64,
    degree: u32,
    coefficient: f64,
) -> Result<Array2<f64>> {
    validate_kernel_arguments(samples, samples, gamma, degree, coefficient)?;
    let count = samples.nrows();
    let mut result = Array2::zeros((count, count));
    for i in 0..count {
        for j in 0..=i {
            let input = kernel_input(samples.row(i), samples.row(j), kernel);
            let value = kernel_value(input, kernel, gamma, degree, coefficient);
            result[[i, j]] = value;
            result[[j, i]] = value;
        }
    }
    finite_kernel(result)
}
