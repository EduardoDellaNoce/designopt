//! Compact point Gaussian process with a chosen kernel family and mean basis.
//!
//! Behavior: the model standardizes the designs and the responses, factors one covariance by
//! Cholesky decomposition, profiles the mean-basis coefficients by generalized least squares, and
//! predicts means and standard deviations in response units. `GaussianProcess::fit` chooses the
//! covariance settings by maximum marginal likelihood.
//!
//! Theory: a Gaussian process (GP) is a probabilistic function model given by a mean and a
//! covariance. Standardized inputs make one shared (isotropic) length scale independent of the
//! design units; standardized responses make the signal and noise variances multiples of the
//! response variance. This module is a port of the point Gaussian process of DesignOptPy, so the
//! formulas, the starts, the floors, and the acceptance rule of the fit are the same.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::{LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs};

/// Lower limit of the length scale and of the signal standard deviation, and the floor of the
/// rational-quadratic shape. A zero length scale or signal would make the kernel undefined or
/// singular.
const KERNEL_SCALE_FLOOR: f64 = 1e-6;
/// Floor of the data-based start values, and the offset of a fitted noise start above its bound.
const START_FLOOR: f64 = 1e-3;

/// Choose the correlation of two standardized designs as a function of their scaled distance.
///
/// With the scaled distance `r = ||u - u'|| / length_scale`, the correlations are
/// `exp(-r^2 / 2)`, `exp(-r)`, `(1 + sqrt(3) r) exp(-sqrt(3) r)`,
/// `(1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)`, and `(1 + r^2 / (2 alpha))^(-alpha)`.
/// The squared exponential gives the smoothest surface, the exponential a continuous but rough
/// one, and the Matern kernels lie in between. The rational quadratic mixes length scales.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GaussianKernel {
    /// `exp(-r^2 / 2)`, an infinitely differentiable surface. This is the default.
    #[default]
    SquaredExponential,
    /// `exp(-r)`, a continuous but rough surface.
    Exponential,
    /// Matern 3/2, `(1 + sqrt(3) r) exp(-sqrt(3) r)`, a once differentiable surface.
    Matern32,
    /// Matern 5/2, `(1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)`, a twice differentiable surface.
    Matern52,
    /// `(1 + r^2 / (2 alpha))^(-alpha)` with the shape `alpha` (`rational_quadratic_alpha`).
    RationalQuadratic,
}

impl GaussianKernel {
    /// Return the exact interface name: `squared_exponential`, `exponential`, `matern32`,
    /// `matern52`, or `rational_quadratic`. DesignOptPy uses the same names.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SquaredExponential => "squared_exponential",
            Self::Exponential => "exponential",
            Self::Matern32 => "matern32",
            Self::Matern52 => "matern52",
            Self::RationalQuadratic => "rational_quadratic",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::SquaredExponential,
        Self::Exponential,
        Self::Matern32,
        Self::Matern52,
        Self::RationalQuadratic,
    ];

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None` for another name. No aliases exist.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kernel| designopt_core::choice_names::choice_name_matches(name, kernel.as_str()))
    }
}
designopt_core::assert_choice_names!(GaussianKernel);

/// Choose the trend columns `h(u)` of the prior mean on the standardized designs `u`.
///
/// The fit profiles the coefficients of these columns by generalized least squares (GLS).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GaussianBasis {
    /// No column: the prior mean is zero in response units. The responses are not centered.
    Zero,
    /// `[1]`: one constant prior mean. This is the default.
    #[default]
    Constant,
    /// `[1, u]`: a linear trend in every coordinate.
    Linear,
    /// `[1, u, u^2]`: a pure quadratic trend, the squares of each coordinate without cross products.
    Quadratic,
}

impl GaussianBasis {
    /// Return the exact interface name: `zero`, `constant`, `linear`, or `quadratic`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Constant => "constant",
            Self::Linear => "linear",
            Self::Quadratic => "quadratic",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 4] = [Self::Zero, Self::Constant, Self::Linear, Self::Quadratic];

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None` for another name. No aliases exist.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|basis| designopt_core::choice_names::choice_name_matches(name, basis.as_str()))
    }
}
designopt_core::assert_choice_names!(GaussianBasis);

/// Name the uncertainty that a prediction reports.
///
/// Response uncertainty includes the observation noise. Latent uncertainty describes the
/// noise-free process. The named kind keeps acquisitions and plots from mixing the two variances.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UncertaintyKind {
    /// Latent variance plus observation noise. This is the default of `predict` callers.
    #[default]
    Response,
    /// Variance of the noise-free process. The built-in acquisitions use it.
    Latent,
}

impl UncertaintyKind {
    /// Return the exact interface name: `response` or `latent`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Response => "response",
            Self::Latent => "latent",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Response, Self::Latent];

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| designopt_core::choice_names::choice_name_matches(name, kind.as_str()))
    }
}
designopt_core::assert_choice_names!(UncertaintyKind);

/// Hold aligned predictive means, standard deviations, and the uncertainty kind.
///
/// The fields are private, so every prediction passed the check of `new`: finite means, finite
/// nonnegative deviations, and equal lengths. One entry belongs to each query row.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianProcessPrediction {
    mean: Array1<f64>,
    standard_deviation: Array1<f64>,
    uncertainty_kind: UncertaintyKind,
}

impl GaussianProcessPrediction {
    /// Check and own one prediction.
    ///
    /// Inputs: the predictive means and standard deviations, one per query row, and the
    /// uncertainty kind of the deviations. Output: the prediction.
    /// Errors: `InvalidInput("mean and standard_deviation must be aligned finite vectors")` for
    /// unequal lengths, a nonfinite value, or a negative deviation.
    pub fn new(
        mean: Array1<f64>,
        standard_deviation: Array1<f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<Self> {
        if mean.len() != standard_deviation.len()
            || mean.iter().any(|value| !value.is_finite())
            || standard_deviation
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "mean and standard_deviation must be aligned finite vectors".into(),
            ));
        }
        Ok(Self {
            mean,
            standard_deviation,
            uncertainty_kind,
        })
    }

    /// Return the finite predictive mean of each query row, in response units.
    pub fn mean(&self) -> ArrayView1<'_, f64> {
        self.mean.view()
    }

    /// Return the finite nonnegative predictive standard deviation of each query row.
    pub fn standard_deviation(&self) -> ArrayView1<'_, f64> {
        self.standard_deviation.view()
    }

    /// Return whether the deviations include the observation noise (`Response`) or not (`Latent`).
    pub fn uncertainty_kind(&self) -> UncertaintyKind {
        self.uncertainty_kind
    }
}

/// Predict an objective or a constraint residual at design rows.
///
/// The Bayesian solver, the built-in acquisitions, and the surrogate constraints call only
/// `predict`. Any type with this method can serve as a model, for example a wrapper of a
/// per-coordinate Gaussian process of another crate. The solver stores models as
/// `Rc<dyn SurrogateModel>`. The provided method `gaussian_process` gives the fitted
/// hyperparameters of a native Gaussian process to `fit_bayesian_model`, which needs them for a
/// warm start.
pub trait SurrogateModel {
    /// Return one mean and one standard deviation per row of `points` (one design per row).
    ///
    /// `uncertainty_kind` selects response uncertainty (with observation noise) or latent
    /// uncertainty (without it). The solver returns `Evaluation` when a prediction does not hold
    /// one value per query row.
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction>;

    /// Return the native `GaussianProcess` behind this model, or `None` (the default).
    ///
    /// `GaussianProcess` returns itself. A wrapper whose predictions come from one
    /// `GaussianProcess` can return it too. Another model returns `None`, because it has no fitted
    /// Gaussian-process hyperparameters. `fit_bayesian_model` reads this method to start a warm
    /// fit at the fitted values of a previous model.
    fn gaussian_process(&self) -> Option<&GaussianProcess> {
        None
    }
}

/// Hold the fixed covariance settings and the family of `GaussianProcess::new`.
///
/// The defaults are length scale 1, signal variance 1, noise 1e-8, the squared-exponential kernel,
/// and the constant basis. They apply only to direct construction; `GaussianProcess::fit` and the
/// Bayesian solver start from data-based values instead.
#[derive(Clone, Debug)]
pub struct GaussianProcessSettings {
    /// Finite positive shared length scale in standardized design units.
    pub length_scale: f64,
    /// Finite positive prior signal variance in standardized response units.
    pub signal_variance: f64,
    /// Finite nonnegative observation-noise variance in standardized response units. It is added
    /// to the training covariance diagonal and to the response predictive variance.
    pub noise: f64,
    /// Kernel family.
    pub kernel: GaussianKernel,
    /// Mean basis family.
    pub basis: GaussianBasis,
    /// Finite positive shape of the rational-quadratic kernel. `None` resolves to 1 for
    /// `RationalQuadratic`. It must be `None` for another kernel.
    pub rational_quadratic_alpha: Option<f64>,
}

impl Default for GaussianProcessSettings {
    /// Use length scale 1, signal variance 1, noise 1e-8, and the default family.
    fn default() -> Self {
        Self {
            length_scale: 1.0,
            signal_variance: 1.0,
            noise: 1e-8,
            kernel: GaussianKernel::default(),
            basis: GaussianBasis::default(),
            rational_quadratic_alpha: None,
        }
    }
}

/// Hold the starts, the family, and the search controls of `GaussianProcess::fit`.
///
/// A start left at `None` uses the data-based value of the training data. The defaults fit the
/// default family with 100 search iterations and the data-based noise lower bound.
#[derive(Clone, Debug)]
pub struct GaussianProcessFitOptions {
    /// Finite positive starting (or fixed) length scale in standardized design units, or `None`
    /// for `max(1e-3, mean column standard deviation of the standardized designs)`.
    pub length_scale: Option<f64>,
    /// Finite positive starting (or fixed) signal variance in standardized response units, or
    /// `None` for the signal standard deviation `max(1e-3, std(y) / sqrt(2))`.
    pub signal_variance: Option<f64>,
    /// Finite nonnegative starting (or fixed) noise variance in standardized response units, or
    /// `None` for the noise standard deviation `max(1e-3, std(y) / sqrt(2))`, raised to the noise
    /// lower bound plus `1e-3` for a fitted noise and to the lower bound for a fixed noise.
    pub noise: Option<f64>,
    /// Kernel family. The fit does not search families.
    pub kernel: GaussianKernel,
    /// Mean basis family.
    pub basis: GaussianBasis,
    /// Finite positive starting (or fixed) rational-quadratic shape, or `None` to start at 1.
    /// Only valid with `GaussianKernel::RationalQuadratic`.
    pub rational_quadratic_alpha: Option<f64>,
    /// Fit the settings by maximum marginal likelihood. False returns the model with the starts.
    pub optimize_hyperparameters: bool,
    /// Finite nonnegative lower bound of the fitted noise standard deviation in response units,
    /// or `None` for `max(1e-3, 0.01 * std(y))`.
    pub noise_standard_deviation_lower_bound: Option<f64>,
    /// Positive iteration limit of the likelihood search. Checked only when the fit optimizes.
    pub max_iterations: usize,
}

impl Default for GaussianProcessFitOptions {
    /// Fit the default family from data-based starts with at most 100 search iterations.
    fn default() -> Self {
        Self {
            length_scale: None,
            signal_variance: None,
            noise: None,
            kernel: GaussianKernel::default(),
            basis: GaussianBasis::default(),
            rational_quadratic_alpha: None,
            optimize_hyperparameters: true,
            noise_standard_deviation_lower_bound: None,
            max_iterations: 100,
        }
    }
}

/// Fit a read-only Gaussian process with a chosen kernel family and mean basis.
///
/// # Behavior
///
/// The model stores finite design rows and one finite scalar response per row. It standardizes
/// each design coordinate, `u = (x - center_x) / scale_x`, with the column mean and the sample
/// standard deviation (divisor n - 1). A coordinate whose deviation is below `sqrt(eps)` (about
/// 1.49e-8, for example every coordinate of one training row) keeps center 0 and scale 1. It
/// standardizes the responses, `t = (y - center_y) / std_y`; a zero deviation becomes one. The
/// center is the response mean, except for `GaussianBasis::Zero`, whose center is 0.
///
/// The model treats `t` as a trend `h(u)' beta` plus a zero-mean process with the covariance
/// `k(u, u') = signal_variance * rho(r)` and independent noise of variance `noise`, where `rho`
/// is the correlation of the kernel family (`GaussianKernel`). For `K = k(U, U) + noise * I`,
/// the coefficients `beta` are the generalized least-squares (GLS) solution: for the constant
/// basis `(1' K^-1 t) / (1' K^-1 1)`, and for the linear and quadratic bases the minimum-norm
/// least-squares solution of the whitened system `L^-1 H beta = L^-1 t`, where `K = L L'`.
/// `predict` returns means and standard deviations in response units.
///
/// # Theory
///
/// Cholesky factorization writes the positive definite covariance as a triangular matrix times
/// its transpose, so solves need no explicit inverse. A basis with an intercept absorbs any
/// constant shift of the responses, so centering changes only rounding. The zero basis has no
/// coefficient, so its center stays 0 and its prior mean stays zero in response units.
/// Predictions treat `beta` as known (a plug-in estimate); they omit the variance of the
/// estimated coefficients.
///
/// # Limits
///
/// Training costs about `n^3 / 3` operations and `8 n^2` bytes for `n` rows. Data whose mean or
/// standard deviation leaves the float64 range return `Numerical`. Duplicate designs with too
/// little noise give a covariance that is not positive definite (`Numerical`). A basis with more
/// columns than training rows, or with dependent columns, is not identified: the coefficients are
/// then the minimum-norm solution. The zero basis assumes responses that vary around zero.
#[derive(Clone, Debug)]
pub struct GaussianProcess {
    training_points: Array2<f64>,
    training_values: Array1<f64>,
    length_scale: f64,
    signal_variance: f64,
    noise: f64,
    kernel: GaussianKernel,
    basis: GaussianBasis,
    rational_quadratic_alpha: Option<f64>,
    input_center: Array1<f64>,
    input_scale: Array1<f64>,
    response_center: f64,
    response_scale: f64,
    standardized_points: Array2<f64>,
    /// Lower Cholesky factor `L` of the training covariance `K = L L'`.
    factor: Array2<f64>,
    /// GLS basis coefficients in standardized response units.
    beta: Array1<f64>,
    /// Prediction weights `K^-1 (t - H beta)`.
    alpha: Array1<f64>,
    /// Profile log marginal likelihood in standardized units.
    log_likelihood: f64,
}

impl GaussianProcess {
    /// Construct a Gaussian process with fixed covariance settings.
    ///
    /// Inputs: `points`, finite design rows of shape `(n, d)` with `n, d >= 1`; `values`, one
    /// finite response per row; `settings`, the covariance settings and the family.
    /// Output: the model, with the covariance factored and the basis coefficients profiled.
    /// Errors: `InvalidInput` for incompatible or nonfinite data, an invalid setting, or an
    /// invalid rational-quadratic shape; `Numerical` when the standardization leaves the float64
    /// range, the covariance is not positive definite, or the fitted weights are not finite.
    pub fn new(
        points: ArrayView2<'_, f64>,
        values: ArrayView1<'_, f64>,
        settings: &GaussianProcessSettings,
    ) -> Result<Self> {
        check_training_data(points, values)?;
        let finite = settings.length_scale.is_finite()
            && settings.signal_variance.is_finite()
            && settings.noise.is_finite();
        if !finite
            || settings.length_scale <= 0.0
            || settings.signal_variance <= 0.0
            || settings.noise < 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "length_scale and signal_variance must be positive and noise nonnegative".into(),
            ));
        }
        let shape = resolved_shape(settings.kernel, settings.rational_quadratic_alpha)?;
        let (input_center, input_scale) = input_standardization(points)?;
        let (response_center, response_scale, _) =
            family_response_standardization(values, settings.basis)?;
        let standardized_points = standardize(points, &input_center, &input_scale);
        let standardized_values = values.mapv(|y| (y - response_center) / response_scale);
        let fit = profile_fit(
            standardized_points.view(),
            standardized_values.view(),
            settings.length_scale,
            settings.signal_variance,
            settings.noise,
            settings.kernel,
            settings.basis,
            shape,
        )?;
        Ok(Self {
            training_points: points.to_owned(),
            training_values: values.to_owned(),
            length_scale: settings.length_scale,
            signal_variance: settings.signal_variance,
            noise: settings.noise,
            kernel: settings.kernel,
            basis: settings.basis,
            rational_quadratic_alpha: shape,
            input_center,
            input_scale,
            response_center,
            response_scale,
            standardized_points,
            factor: fit.factor,
            beta: fit.beta,
            alpha: fit.alpha,
            log_likelihood: fit.log_likelihood,
        })
    }

    /// Construct a Gaussian process and optionally fit its covariance settings.
    ///
    /// # Inputs and outputs
    ///
    /// `points` holds finite design rows `(n, d)`, `values` one finite response per row, and
    /// `options` the starts, the family, and the search controls. The output is the fitted model,
    /// or the model with the starting settings when `optimize_hyperparameters` is false.
    ///
    /// # Algorithm
    ///
    /// 1. Check the data, the family (the rational-quadratic shape), the supplied starts, and the
    ///    noise lower bound. These checks also run when the fit does not optimize, so an invalid
    ///    input is never ignored.
    /// 2. Standardize the responses with the center of the basis family, and choose the data-based
    ///    start of each setting left at `None`. Without optimization, return the model now.
    /// 3. Convert the floors to standardized variances: the noise bound becomes
    ///    `(bound / std_y)^2`, the signal standard deviation floor `1e-6` becomes
    ///    `(1e-6 / std_y)^2`; the length-scale and shape floors are `1e-6`. Raise starts below the
    ///    floors and build the starting model.
    /// 4. Minimize the negative profile log marginal likelihood over the logarithms of the three
    ///    settings (four with the rational-quadratic shape) with projected limited-memory BFGS
    ///    (`limited_memory_bfgs`, bounded numerical differences). The lower bounds are the
    ///    logarithms of the floors (negative infinity where a floor is zero or underflows); no
    ///    upper bound exists. A setting whose covariance cannot be factored scores `f64::MAX`.
    /// 5. Keep the fitted model only when its likelihood is not below the starting model, whatever
    ///    the search status. A nonfinite search result or a fitted setting whose model cannot be
    ///    built keeps the starting model.
    ///
    /// # Errors and limits
    ///
    /// `InvalidInput` for invalid data, a start that is not finite and positive (noise: finite and
    /// nonnegative), an invalid shape or noise bound, or a zero `max_iterations` when the fit
    /// optimizes. `Numerical` when the standardization leaves the float64 range or the starting
    /// covariance is not positive definite.
    /// Tradeoff: the native search is not SciPy L-BFGS-B, so fitted settings agree with
    /// DesignOptPy within the optimizer tolerance, not exactly. The acceptance rule is shared. The
    /// likelihood can have several local maxima; the search finds the one near its start.
    pub fn fit(
        points: ArrayView2<'_, f64>,
        values: ArrayView1<'_, f64>,
        options: &GaussianProcessFitOptions,
    ) -> Result<Self> {
        // Step 1: check every input before the early return of a fixed-setting fit.
        check_training_data(points, values)?;
        let shape = resolved_shape(options.kernel, options.rational_quadratic_alpha)?;
        if let Some(value) = options.length_scale
            && !(value.is_finite() && value > 0.0)
        {
            return invalid("length_scale must be finite and positive");
        }
        if let Some(value) = options.signal_variance
            && !(value.is_finite() && value > 0.0)
        {
            return invalid("signal_variance must be finite and positive");
        }
        if let Some(value) = options.noise
            && !(value.is_finite() && value >= 0.0)
        {
            return invalid("noise must be finite and nonnegative");
        }
        // Step 2: standardize the responses and find the noise lower bound in response units.
        let (response_center, response_scale, response_spread) =
            family_response_standardization(values, options.basis)?;
        let noise_floor = match options.noise_standard_deviation_lower_bound {
            None => START_FLOOR.max(0.01 * response_spread),
            Some(bound) if bound.is_finite() && bound >= 0.0 => bound,
            Some(_) => {
                return invalid(
                    "noise_standard_deviation_lower_bound must be finite and nonnegative",
                );
            }
        };
        let (data_length_scale, data_signal_variance, data_noise) = hyperparameter_start_values(
            points,
            response_spread,
            response_scale,
            noise_floor,
            options.optimize_hyperparameters,
        )?;
        let length_scale = options.length_scale.unwrap_or(data_length_scale);
        let signal_variance = options.signal_variance.unwrap_or(data_signal_variance);
        let noise = options.noise.unwrap_or(data_noise);
        let settings = |length_scale, signal_variance, noise, shape| GaussianProcessSettings {
            length_scale,
            signal_variance,
            noise,
            kernel: options.kernel,
            basis: options.basis,
            rational_quadratic_alpha: shape,
        };
        if !options.optimize_hyperparameters {
            return Self::new(
                points,
                values,
                &settings(length_scale, signal_variance, noise, shape),
            );
        }
        if options.max_iterations == 0 {
            return invalid("max_iterations must be positive");
        }
        // Step 3: convert the response-unit floors to standardized variances, raise the starts.
        let noise_variance_floor = (noise_floor / response_scale).powi(2);
        let signal_variance_floor = (KERNEL_SCALE_FLOOR / response_scale).powi(2);
        let start = Self::new(
            points,
            values,
            &settings(
                length_scale.max(KERNEL_SCALE_FLOOR),
                signal_variance.max(signal_variance_floor),
                noise.max(noise_variance_floor),
                shape.map(|value| value.max(KERNEL_SCALE_FLOOR)),
            ),
        )?;
        // Step 4: search in logarithmic coordinates with lower bounds only. A zero noise start has
        // no logarithm, so the search starts just above zero instead.
        let mut floors = vec![
            KERNEL_SCALE_FLOOR,
            signal_variance_floor,
            noise_variance_floor,
        ];
        let mut starts = vec![
            start.length_scale,
            start.signal_variance,
            start.noise.max(1e-300),
        ];
        if let Some(value) = start.rational_quadratic_alpha {
            floors.push(KERNEL_SCALE_FLOOR);
            starts.push(value);
        }
        let lower = Array1::from_iter(floors.iter().map(|&floor| {
            if floor > 0.0 {
                floor.ln()
            } else {
                f64::NEG_INFINITY
            }
        }));
        let upper = Array1::from_elem(lower.len(), f64::INFINITY);
        let bounds = PointBounds::new(lower, upper)?;
        let starting_parameters = Array1::from_iter(starts.iter().map(|value| value.ln()));
        // The likelihood uses the standardized designs and responses of the starting model, so
        // the fit, the construction, and the prediction share one transformation.
        let standardized_values = values.mapv(|y| (y - response_center) / response_scale);
        let (kernel, basis) = (options.kernel, options.basis);
        let mut objective = |log_parameters: ArrayView1<'_, f64>| -> Result<f64> {
            Ok(negative_profile_log_likelihood(
                log_parameters,
                start.standardized_points.view(),
                standardized_values.view(),
                kernel,
                basis,
            ))
        };
        let search = limited_memory_bfgs(
            &mut objective,
            starting_parameters.view(),
            &bounds,
            &LimitedMemoryBfgsOptions {
                max_iterations: options.max_iterations,
                retain_history: false,
                ..LimitedMemoryBfgsOptions::default()
            },
            None,
            None,
        )?;
        // Step 5: the acceptance rule applies to every search status.
        if search.point.len() != starting_parameters.len()
            || search.point.iter().any(|value| !value.is_finite())
        {
            return Ok(start);
        }
        let fitted_settings = search.point.mapv(f64::exp);
        let fitted = match Self::new(
            points,
            values,
            &settings(
                fitted_settings[0],
                fitted_settings[1],
                fitted_settings[2],
                (fitted_settings.len() == 4).then(|| fitted_settings[3]),
            ),
        ) {
            Ok(model) => model,
            Err(_) => return Ok(start),
        };
        Ok(
            if fitted.log_marginal_likelihood() >= start.log_marginal_likelihood() {
                fitted
            } else {
                start
            },
        )
    }

    /// Return posterior means and standard deviations at finite query rows.
    ///
    /// Inputs: `points`, query rows `(m, d)` with the training width (zero rows are valid), and
    /// the uncertainty kind. Output: `m` means and deviations in response units. The standardized
    /// mean is the basis trend plus the kernel term, `h(u)' beta + k' alpha`. The latent variance
    /// is `signal_variance - ||L^-1 k||^2`, clipped at zero; `Response` adds the noise variance.
    /// The whitened form equals `signal_variance - k' K^-1 k` and needs one forward triangular
    /// solve per query instead of two.
    /// Errors: `InvalidInput` for a wrong width or a nonfinite query; `Numerical` when a mean
    /// leaves the float64 range.
    pub fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        if points.ncols() != self.training_points.ncols()
            || points.iter().any(|value| !value.is_finite())
        {
            return invalid("points must be finite with the training_points width");
        }
        let query = standardize(points, &self.input_center, &self.input_scale);
        let cross = correlation(
            self.standardized_points.view(),
            query.view(),
            self.length_scale,
            self.kernel,
            self.rational_quadratic_alpha,
        )
        .mapv(|value| self.signal_variance * value);
        let trend = basis_matrix(query.view(), self.basis).dot(&self.beta);
        let standardized_mean = trend + cross.t().dot(&self.alpha);
        let mut mean = Array1::zeros(points.nrows());
        let mut deviation = Array1::zeros(points.nrows());
        for (column, cross_column) in cross.columns().into_iter().enumerate() {
            let whitened = forward_substitution(&self.factor, cross_column);
            let explained: f64 = whitened.iter().map(|value| value * value).sum();
            let mut variance = (self.signal_variance - explained).max(0.0);
            if uncertainty_kind == UncertaintyKind::Response {
                variance += self.noise;
            }
            mean[column] = self.response_center + self.response_scale * standardized_mean[column];
            deviation[column] = self.response_scale * variance.sqrt();
        }
        GaussianProcessPrediction::new(mean, deviation, uncertainty_kind).map_err(|_| {
            DesignOptError::Numerical(
                "gaussian process prediction leaves the finite numerical range".into(),
            )
        })
    }

    /// Return the profile log marginal likelihood of the training responses in response units.
    ///
    /// The value is `-0.5 r' K^-1 r - sum(log(diag(L))) - 0.5 n log(2 pi) - n log(std_y)`, with
    /// the residual `r = t - H beta` of the GLS coefficients. The last term is the
    /// change-of-variables term of the response scaling. It does not depend on the covariance
    /// settings, so both forms rank models the same way. The output is finite.
    pub fn log_marginal_likelihood(&self) -> f64 {
        self.log_likelihood - self.training_values.len() as f64 * self.response_scale.ln()
    }

    /// Return the stored finite design rows in design units, shape `(n, d)`.
    pub fn training_points(&self) -> ArrayView2<'_, f64> {
        self.training_points.view()
    }

    /// Return the stored finite responses in response units, one per training row.
    pub fn training_values(&self) -> ArrayView1<'_, f64> {
        self.training_values.view()
    }

    /// Return the positive shared length scale in standardized design units.
    pub fn length_scale(&self) -> f64 {
        self.length_scale
    }

    /// Return the positive prior signal variance in standardized response units.
    pub fn signal_variance(&self) -> f64 {
        self.signal_variance
    }

    /// Return the nonnegative observation-noise variance in standardized response units.
    pub fn noise(&self) -> f64 {
        self.noise
    }

    /// Return the kernel family.
    pub fn kernel(&self) -> GaussianKernel {
        self.kernel
    }

    /// Return the mean basis family.
    pub fn basis(&self) -> GaussianBasis {
        self.basis
    }

    /// Return the positive rational-quadratic shape that the model uses, or `None` for another
    /// kernel.
    pub fn rational_quadratic_alpha(&self) -> Option<f64> {
        self.rational_quadratic_alpha
    }

    /// Return the prior signal standard deviation in response units, `std_y * sqrt(signal_variance)`.
    pub fn signal_standard_deviation(&self) -> f64 {
        self.response_scale * self.signal_variance.sqrt()
    }

    /// Return the observation-noise standard deviation in response units, `std_y * sqrt(noise)`.
    pub fn noise_standard_deviation(&self) -> f64 {
        self.response_scale * self.noise.sqrt()
    }

    /// Return the GLS constant mean `center_y + std_y * beta_0` in response units for the
    /// constant basis, or `None` for another basis, whose trend is not one constant.
    /// Predictions far from every training design tend to this value.
    pub fn constant_mean(&self) -> Option<f64> {
        (self.basis == GaussianBasis::Constant)
            .then(|| self.response_center + self.response_scale * self.beta[0])
    }

    /// Return the GLS coefficients `beta` of the mean basis in standardized response units.
    ///
    /// The order is `[1, u_1 .. u_d, u_1^2 .. u_d^2]` as far as the basis has the columns, so the
    /// length is 0 (zero), 1 (constant), `1 + d` (linear), or `1 + 2 d` (quadratic). The trend in
    /// response units is `center_y + std_y * h(u)' beta`.
    pub fn basis_coefficients(&self) -> ArrayView1<'_, f64> {
        self.beta.view()
    }
}

impl SurrogateModel for GaussianProcess {
    /// Delegate to `GaussianProcess::predict`.
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        GaussianProcess::predict(self, points, uncertainty_kind)
    }

    /// Return this model.
    fn gaussian_process(&self) -> Option<&GaussianProcess> {
        Some(self)
    }
}

/// Return an `InvalidInput` error with `message`.
fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Check that the training data are nonempty, finite, and aligned (one response per row).
fn check_training_data(points: ArrayView2<'_, f64>, values: ArrayView1<'_, f64>) -> Result<()> {
    if points.nrows() != values.len() {
        return invalid("training_points and training_values are incompatible");
    }
    if points.is_empty()
        || points.iter().any(|value| !value.is_finite())
        || values.iter().any(|value| !value.is_finite())
    {
        return invalid("training_points and training_values must be nonempty and finite");
    }
    Ok(())
}

/// Check the rational-quadratic shape against the kernel and return the shape that the model uses.
///
/// `RationalQuadratic` resolves `None` to 1 and requires a supplied shape to be finite and
/// positive. Another kernel has no shape, so a supplied shape is an input error instead of an
/// ignored input. Output: the shape, or `None` for another kernel.
fn resolved_shape(kernel: GaussianKernel, shape: Option<f64>) -> Result<Option<f64>> {
    if kernel != GaussianKernel::RationalQuadratic {
        if shape.is_some() {
            return invalid("rational_quadratic_alpha applies only to kernel rational_quadratic");
        }
        return Ok(None);
    }
    match shape {
        None => Ok(Some(1.0)),
        Some(value) if value.is_finite() && value > 0.0 => Ok(Some(value)),
        Some(_) => invalid("rational_quadratic_alpha must be finite and positive"),
    }
}

/// Return the sample mean and the sample standard deviation (divisor n - 1, zero for one value).
///
/// Plain two-pass formulas: the mean first, then the squared deviations from it. An overflow
/// gives a nonfinite value, which the callers reject.
fn mean_and_spread(values: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let count = values.clone().count();
    let mean = values.clone().sum::<f64>() / count as f64;
    if count < 2 {
        return (mean, 0.0);
    }
    let squares: f64 = values.map(|value| (value - mean) * (value - mean)).sum();
    (mean, (squares / (count - 1) as f64).sqrt())
}

/// Return the per-coordinate center and positive scale of the input standardization.
///
/// A column whose sample standard deviation is at least `sqrt(eps)` gets its mean and that
/// deviation. A near-constant column (deviation below `sqrt(eps)`, or exactly constant) gets
/// center 0 and scale 1, so it stays in design units: the rounding noise of a constant column must
/// not become a unit spread. Errors: `Numerical` when a mean or deviation leaves the float64 range.
fn input_standardization(points: ArrayView2<'_, f64>) -> Result<(Array1<f64>, Array1<f64>)> {
    let threshold = f64::EPSILON.sqrt();
    let mut center = Array1::zeros(points.ncols());
    let mut scale = Array1::ones(points.ncols());
    for (index, column) in points.columns().into_iter().enumerate() {
        let (mean, spread) = mean_and_spread(column.iter().copied());
        if !mean.is_finite() || !spread.is_finite() {
            return Err(DesignOptError::Numerical(
                "training_points cannot be standardized within the finite numerical range".into(),
            ));
        }
        let constant = column.iter().all(|&value| value == column[0]);
        if spread >= threshold && !constant {
            center[index] = mean;
            scale[index] = spread;
        }
    }
    Ok((center, scale))
}

/// Return the response center and positive scale of one basis family, and the response spread.
///
/// The scale is the sample standard deviation, or one where it is zero; the spread is the
/// deviation before that replacement. The center is the mean, or 0 for `GaussianBasis::Zero`.
/// Errors: `Numerical` when the mean or the deviation leaves the float64 range.
fn family_response_standardization(
    values: ArrayView1<'_, f64>,
    basis: GaussianBasis,
) -> Result<(f64, f64, f64)> {
    let (mean, spread) = mean_and_spread(values.iter().copied());
    if !mean.is_finite() || !spread.is_finite() {
        return Err(DesignOptError::Numerical(
            "training_values cannot be standardized within the finite numerical range".into(),
        ));
    }
    let scale = if spread > 0.0 { spread } else { 1.0 };
    let center = if basis == GaussianBasis::Zero {
        0.0
    } else {
        mean
    };
    Ok((center, scale, spread))
}

/// Return `(points - center) / scale` row by row.
fn standardize(
    points: ArrayView2<'_, f64>,
    center: &Array1<f64>,
    scale: &Array1<f64>,
) -> Array2<f64> {
    let mut standardized = points.to_owned();
    for mut row in standardized.rows_mut() {
        row.zip_mut_with(center, |value, &shift| *value -= shift);
        row.zip_mut_with(scale, |value, &divisor| *value /= divisor);
    }
    standardized
}

/// Return the data-based start of the length scale, the signal variance, and the noise variance.
///
/// The length scale is `max(1e-3, mean column standard deviation of the standardized designs)`.
/// The signal and noise standard deviations are `max(1e-3, std(y) / sqrt(2))` in response units;
/// a fitted noise starts at least at `noise_floor + 1e-3`, a fixed noise at least at `noise_floor`.
/// The two deviations are returned as standardized variances `(deviation / response_scale)^2`.
/// The start splits the response variance equally between signal and noise, a neutral start
/// between a smooth noisy model and an interpolating one.
fn hyperparameter_start_values(
    points: ArrayView2<'_, f64>,
    response_spread: f64,
    response_scale: f64,
    noise_floor: f64,
    fitted_noise: bool,
) -> Result<(f64, f64, f64)> {
    let (center, scale) = input_standardization(points)?;
    let standardized = standardize(points, &center, &scale);
    let spreads: Vec<f64> = standardized
        .columns()
        .into_iter()
        .map(|column| mean_and_spread(column.iter().copied()).1)
        .collect();
    let mean_spread = spreads.iter().sum::<f64>() / spreads.len() as f64;
    let length_scale = START_FLOOR.max(mean_spread);
    let deviation = START_FLOOR.max(response_spread / 2.0_f64.sqrt());
    let noise_deviation = deviation.max(if fitted_noise {
        noise_floor + START_FLOOR
    } else {
        noise_floor
    });
    Ok((
        length_scale,
        (deviation / response_scale).powi(2),
        (noise_deviation / response_scale).powi(2),
    ))
}

/// Return the unit-amplitude kernel correlation matrix of two standardized row sets.
///
/// Behavior: the squared scaled distance `d2 = sum(((left_i - right_j) / length_scale)^2)` is added
/// one coordinate at a time with plain `f64` arithmetic, so an overflow gives `d2 = +inf`. The
/// output has shape `(left rows, right rows)` with values in `[0, 1]`.
///
/// Theory: see `kernel_correlation` for the overflow-safe form of each family.
fn correlation(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    length_scale: f64,
    kernel: GaussianKernel,
    shape: Option<f64>,
) -> Array2<f64> {
    let mut distance_squared = Array2::<f64>::zeros((left.nrows(), right.nrows()));
    for column in 0..left.ncols() {
        for (i, mut row) in distance_squared.rows_mut().into_iter().enumerate() {
            let left_value = left[[i, column]];
            for (j, value) in row.iter_mut().enumerate() {
                let difference = (left_value - right[[j, column]]) / length_scale;
                *value += difference * difference;
            }
        }
    }
    distance_squared.mapv(|d2| kernel_correlation(d2, kernel, shape))
}

/// Return the correlation of one kernel family at the squared scaled distance `d2 >= 0`.
///
/// Behavior: with `r = sqrt(d2)`: squared exponential `exp(-0.5 d2)`; exponential `exp(-r)`;
/// Matern 3/2 `(1 + s) exp(-s)` with `s = sqrt(3) r`; Matern 5/2 `(1 + s + 5 d2 / 3) exp(-s)` with
/// `s = sqrt(5) r`; rational quadratic `exp(-alpha * log1p(q))` with `q = (d2 / 2) / alpha`,
/// where `log1p(q)` becomes `ln(d2 / 2) - ln(alpha)` when `q` overflows for a finite `d2`.
///
/// Theory: an infinite `d2` (a query far outside the data) has the correct limit zero for every
/// family; the rational quadratic returns it explicitly. Where the exponential factor of a Matern
/// kernel underflows to zero, the correlation is zero, which avoids the undefined `inf * 0` of an
/// overflowed polynomial. The rational quadratic divides `d2 / 2` by `alpha` instead of dividing
/// `d2` by `2 alpha`, so every finite positive shape works: `2 alpha` overflows above about
/// `9e307`. A very small shape can overflow `q` at a finite distance; `1 + q` then equals `q` in
/// float64, so the logarithmic form is exact there. `log1p` keeps a small ratio for a large shape,
/// so the rational quadratic approaches the squared exponential without rounding to one.
fn kernel_correlation(d2: f64, kernel: GaussianKernel, shape: Option<f64>) -> f64 {
    match kernel {
        GaussianKernel::SquaredExponential => (-0.5 * d2).exp(),
        GaussianKernel::Exponential => (-d2.sqrt()).exp(),
        GaussianKernel::Matern32 | GaussianKernel::Matern52 => {
            let distance = d2.sqrt();
            let (scaled, polynomial) = if kernel == GaussianKernel::Matern32 {
                let scaled = 3.0_f64.sqrt() * distance;
                (scaled, 1.0 + scaled)
            } else {
                let scaled = 5.0_f64.sqrt() * distance;
                (scaled, 1.0 + scaled + 5.0 * d2 / 3.0)
            };
            let decay = (-scaled).exp();
            if decay > 0.0 { polynomial * decay } else { 0.0 }
        }
        GaussianKernel::RationalQuadratic => {
            if d2 == f64::INFINITY {
                return 0.0;
            }
            let shape = shape.expect("a rational-quadratic model always resolves its shape");
            let half_distance_squared = 0.5 * d2;
            let ratio = half_distance_squared / shape;
            let log_term = if ratio.is_finite() {
                ratio.ln_1p()
            } else {
                half_distance_squared.ln() - shape.ln()
            };
            (-shape * log_term).exp()
        }
    }
}

/// Return the mean-basis columns `H` of standardized design rows.
///
/// Shapes: `(n, 0)` for zero, `(n, 1)` ones for constant, `[1, u]` for linear, and `[1, u, u^2]`
/// for the pure quadratic (squares of each coordinate, no cross products).
fn basis_matrix(standardized: ArrayView2<'_, f64>, basis: GaussianBasis) -> Array2<f64> {
    let (rows, d) = standardized.dim();
    let columns = match basis {
        GaussianBasis::Zero => 0,
        GaussianBasis::Constant => 1,
        GaussianBasis::Linear => 1 + d,
        GaussianBasis::Quadratic => 1 + 2 * d,
    };
    Array2::from_shape_fn((rows, columns), |(row, column)| {
        if column == 0 {
            1.0
        } else if column <= d {
            standardized[[row, column - 1]]
        } else {
            let value = standardized[[row, column - 1 - d]];
            value * value
        }
    })
}

/// Factors, coefficients, weights, and likelihood of one covariance setting.
struct ProfileFit {
    /// Lower Cholesky factor of the covariance.
    factor: Array2<f64>,
    /// GLS basis coefficients in standardized response units.
    beta: Array1<f64>,
    /// Prediction weights `K^-1 (t - H beta)`.
    alpha: Array1<f64>,
    /// Profile log marginal likelihood in standardized units.
    log_likelihood: f64,
}

/// Factor one covariance and profile its basis coefficients by generalized least squares.
///
/// Steps: build `K = signal_variance * R + noise * I` with the kernel correlation `R`, factor
/// `K = L L'`, compute the GLS coefficients `beta` of the basis and the weights
/// `alpha = K^-1 (t - H beta)`, and evaluate
/// `-0.5 r' alpha - sum(log(diag(L))) - 0.5 n log(2 pi)` with `r = t - H beta`. The middle term is
/// `-0.5 log(det(K))`. The constant basis uses `(1' K^-1 t) / (1' K^-1 1)`. The zero basis has no
/// coefficient. The linear and quadratic bases solve the whitened least-squares problem
/// `min ||L^-1 H beta - L^-1 t||` by singular value decomposition (SVD); singular values at or
/// below `eps * max(n, p) * sigma_max` count as zero, which gives the minimum-norm coefficients of
/// a rank-deficient basis (the NumPy `lstsq(rcond=None)` rule).
/// Errors: `Numerical` when `K` is not positive definite or a result is not finite.
#[allow(clippy::too_many_arguments)]
fn profile_fit(
    standardized_points: ArrayView2<'_, f64>,
    standardized_values: ArrayView1<'_, f64>,
    length_scale: f64,
    signal_variance: f64,
    noise: f64,
    kernel: GaussianKernel,
    basis: GaussianBasis,
    shape: Option<f64>,
) -> Result<ProfileFit> {
    let count = standardized_values.len();
    let mut covariance = correlation(
        standardized_points,
        standardized_points,
        length_scale,
        kernel,
        shape,
    )
    .mapv(|value| signal_variance * value);
    for index in 0..count {
        covariance[[index, index]] += noise;
    }
    let factor = cholesky_lower(covariance)?;
    let (beta, residual, alpha) = if basis == GaussianBasis::Constant {
        let solved_ones = cholesky_solve(&factor, Array1::ones(count).view());
        let solved_values = cholesky_solve(&factor, standardized_values);
        let constant = solved_values.sum() / solved_ones.sum();
        let alpha = &solved_values - &solved_ones.mapv(|value| constant * value);
        let residual = standardized_values.mapv(|value| value - constant);
        (Array1::from_elem(1, constant), residual, alpha)
    } else {
        let basis_columns = basis_matrix(standardized_points, basis);
        let (beta, residual) = if basis_columns.ncols() == 0 {
            (Array1::zeros(0), standardized_values.to_owned())
        } else {
            let beta = whitened_least_squares(&factor, &basis_columns, standardized_values)?;
            let residual = &standardized_values - &basis_columns.dot(&beta);
            (beta, residual)
        };
        let alpha = cholesky_solve(&factor, residual.view());
        (beta, residual, alpha)
    };
    let log_determinant_half: f64 = factor.diag().iter().map(|value| value.ln()).sum();
    let log_likelihood = -0.5 * residual.dot(&alpha)
        - log_determinant_half
        - 0.5 * count as f64 * (2.0 * std::f64::consts::PI).ln();
    if factor.iter().any(|value| !value.is_finite())
        || beta.iter().any(|value| !value.is_finite())
        || alpha.iter().any(|value| !value.is_finite())
        || !log_likelihood.is_finite()
    {
        return Err(DesignOptError::Numerical(
            "gaussian process fitted weights leave the finite numerical range".into(),
        ));
    }
    Ok(ProfileFit {
        factor,
        beta,
        alpha,
        log_likelihood,
    })
}

/// Return the minimum-norm least-squares coefficients of `L^-1 H beta = L^-1 t`.
///
/// The SVD cutoff is `f64::EPSILON * max(n, p) * sigma_max`, the NumPy `lstsq(rcond=None)` rule.
/// Errors: `Numerical` when the solve fails or its result is not finite.
fn whitened_least_squares(
    factor: &Array2<f64>,
    basis_columns: &Array2<f64>,
    values: ArrayView1<'_, f64>,
) -> Result<Array1<f64>> {
    let (rows, columns) = basis_columns.dim();
    let whitened_values = forward_substitution(factor, values);
    let mut whitened_basis = DMatrix::<f64>::zeros(rows, columns);
    for (column, basis_column) in basis_columns.columns().into_iter().enumerate() {
        let whitened = forward_substitution(factor, basis_column);
        for row in 0..rows {
            whitened_basis[(row, column)] = whitened[row];
        }
    }
    if whitened_basis.iter().any(|value| !value.is_finite())
        || whitened_values.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::Numerical(
            "gaussian process fitted weights leave the finite numerical range".into(),
        ));
    }
    let right_side = DVector::from_iterator(rows, whitened_values.iter().copied());
    let svd = whitened_basis.svd(true, true);
    let largest = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = f64::EPSILON * rows.max(columns) as f64 * largest;
    let solution = svd.solve(&right_side, cutoff).map_err(|error| {
        DesignOptError::Numerical(format!("basis least-squares solve failed: {error}"))
    })?;
    Ok(Array1::from_iter(solution.iter().copied()))
}

/// Return the lower Cholesky factor `L` of a symmetric matrix, `matrix = L L'`.
///
/// Errors: `Numerical("gaussian process covariance is not positive definite")` when a pivot is not
/// positive (also a NaN pivot), as the LAPACK `potrf` test does.
fn cholesky_lower(matrix: Array2<f64>) -> Result<Array2<f64>> {
    let size = matrix.nrows();
    let mut factor = Array2::<f64>::zeros((size, size));
    for column in 0..size {
        let mut pivot = matrix[[column, column]];
        for inner in 0..column {
            pivot -= factor[[column, inner]] * factor[[column, inner]];
        }
        if pivot.is_nan() || pivot <= 0.0 {
            return Err(DesignOptError::Numerical(
                "gaussian process covariance is not positive definite".into(),
            ));
        }
        let diagonal = pivot.sqrt();
        factor[[column, column]] = diagonal;
        for row in column + 1..size {
            let mut value = matrix[[row, column]];
            for inner in 0..column {
                value -= factor[[row, inner]] * factor[[column, inner]];
            }
            factor[[row, column]] = value / diagonal;
        }
    }
    Ok(factor)
}

/// Solve `L y = right_side` for the lower triangular `L` by forward substitution.
fn forward_substitution(lower: &Array2<f64>, right_side: ArrayView1<'_, f64>) -> Array1<f64> {
    let mut solution = right_side.to_owned();
    for row in 0..solution.len() {
        let mut value = solution[row];
        for column in 0..row {
            value -= lower[[row, column]] * solution[column];
        }
        solution[row] = value / lower[[row, row]];
    }
    solution
}

/// Solve `L' x = right_side` for the lower triangular `L` by backward substitution.
fn backward_substitution_transposed(lower: &Array2<f64>, right_side: Array1<f64>) -> Array1<f64> {
    let mut solution = right_side;
    for row in (0..solution.len()).rev() {
        let mut value = solution[row];
        for column in row + 1..solution.len() {
            value -= lower[[column, row]] * solution[column];
        }
        solution[row] = value / lower[[row, row]];
    }
    solution
}

/// Solve `L L' x = right_side` with one forward and one backward substitution.
fn cholesky_solve(lower: &Array2<f64>, right_side: ArrayView1<'_, f64>) -> Array1<f64> {
    backward_substitution_transposed(lower, forward_substitution(lower, right_side))
}

/// Return the minimization score of logarithmic covariance settings.
///
/// The inputs are the natural logarithms of the length scale, the signal variance, and the noise
/// variance, followed by the rational-quadratic shape for that kernel. The output is the negative
/// profile log marginal likelihood, or `f64::MAX` for a setting that overflows, whose covariance is
/// not positive definite, or whose result is not finite. The bounded search therefore rejects such
/// a setting without an error.
fn negative_profile_log_likelihood(
    log_parameters: ArrayView1<'_, f64>,
    standardized_points: ArrayView2<'_, f64>,
    standardized_values: ArrayView1<'_, f64>,
    kernel: GaussianKernel,
    basis: GaussianBasis,
) -> f64 {
    let settings = log_parameters.mapv(f64::exp);
    if settings.iter().any(|value| !value.is_finite()) {
        return f64::MAX;
    }
    profile_fit(
        standardized_points,
        standardized_values,
        settings[0],
        settings[1],
        settings[2],
        kernel,
        basis,
        (settings.len() == 4).then(|| settings[3]),
    )
    .map_or(f64::MAX, |fit| -fit.log_likelihood)
}
