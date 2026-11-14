//! Profiled independent-output covariance fitting and family selection.
//!
//! Whiten the trend and response for every covariance. Minimum-norm least squares then profiles the trend.
//! Built-in derivatives use the envelope theorem: optimized trend coefficients need no derivative.
//! Continuous coordinates are unconstrained. Positivity comes from exponentials, including the noise offset.

use super::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Actual continuous-fit work, kept separate from provider reports and family-scoring fit attempts.
pub(super) struct FitWork {
    pub(super) evaluations: usize,
    pub(super) termination: HyperparameterTermination,
    pub(super) history: Option<Vec<f64>>,
    pub(super) optimizer: Option<GaussianCovarianceOptimizerDiagnostics>,
    pub(super) callback_error: bool,
}

impl FitWork {
    /// Start one primary or recovery fit with optional finite objective history.
    pub(super) fn new(retain_history: bool) -> Self {
        Self {
            evaluations: 0,
            termination: HyperparameterTermination::NumericalFailure,
            history: retain_history.then(Vec::new),
            optimizer: None,
            callback_error: false,
        }
    }
}

#[derive(Clone)]
struct Settings {
    lengths: Array1<f64>,
    shape: Option<f64>,
    signal: Option<f64>,
    noise: f64,
    noise_offset: f64,
    lower: f64,
}

struct Profile {
    factor: Cholesky<f64, Dyn>,
    beta: DMatrix<f64>,
    alpha: DMatrix<f64>,
    rank: usize,
    value: f64,
    /// Scaled training-pair distances of a built-in covariance, for the analytic gradient. `None` for a callback.
    distances: Option<DMatrix<f64>>,
}

/// Factor finite covariance and profile the trend by whitened minimum-norm least squares.
/// Return the factor, coefficients, residual weights, rank, and negative log marginal likelihood.
/// No normal equations are formed. The final backward solve reuses the whitened residual.
fn profile(
    x: &Array2<f64>,
    h: &DMatrix<f64>,
    y: &DMatrix<f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    settings: &Settings,
) -> Result<Profile> {
    let mut configured = options.clone();
    configured.rational_quadratic_alpha = settings.shape.unwrap_or(1.0);
    configured.signal_standard_deviation = settings.signal;
    let (mut covariance, distances) = if callbacks.covariance.is_none() {
        let (covariance, distances) =
            gaussian_training::builtin_covariance(x.view(), settings.lengths.view(), &configured);
        (covariance, Some(distances))
    } else {
        let covariance = dense(
            checked_covariance(
                x.view(),
                x.view(),
                settings.lengths.view(),
                &configured,
                callbacks,
                true,
            )?
            .view(),
        );
        (covariance, None)
    };
    for row in 0..covariance.nrows() {
        covariance[(row, row)] += settings.noise * settings.noise;
    }
    let factor = Cholesky::new(covariance).ok_or_else(|| {
        DesignOptError::Numerical("covariance Cholesky factorization failed".into())
    })?;
    let lower = factor.l_dirty();
    let white_y = lower.solve_lower_triangular(y).ok_or_else(|| {
        DesignOptError::Numerical("Gaussian-process response whitening failed".into())
    })?;
    let (beta, rank, white_residual) = if h.ncols() == 0 {
        (DMatrix::zeros(0, 1), 0, white_y)
    } else {
        let white_h = lower.solve_lower_triangular(h).ok_or_else(|| {
            DesignOptError::Numerical("Gaussian-process trend whitening failed".into())
        })?;
        let (beta, rank) = least_squares(&white_h, &white_y, None)?;
        let residual = white_y - white_h * &beta;
        (beta, rank, residual)
    };
    let value = 0.5 * white_residual.dot(&white_residual)
        + lower.diagonal().iter().map(|v| v.ln()).sum::<f64>()
        + 0.5 * x.nrows() as f64 * (2.0 * std::f64::consts::PI).ln();
    // Solve L^T alpha = white_residual in place. Read L by column without copying or transposing its matrix.
    let mut alpha = white_residual;
    for row in (0..x.nrows()).rev() {
        let mut value = alpha[(row, 0)];
        for column in row + 1..x.nrows() {
            value -= lower[(column, row)] * alpha[(column, 0)];
        }
        alpha[(row, 0)] = value / lower[(row, row)];
    }
    if !value.is_finite() || !alpha.iter().chain(beta.iter()).all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Gaussian-process profiled likelihood is not finite; rescale the data".into(),
        ));
    }
    Ok(Profile {
        factor,
        beta,
        alpha,
        rank,
        value,
        distances,
    })
}

/// Decode enabled finite logarithms into positive finite settings. None rejects an unrepresentable numerical trial.
fn decode(
    parameters: ArrayView1<'_, f64>,
    coordinates: &[GaussianLogParameter],
    initial: &Settings,
) -> Option<Settings> {
    let mut result = initial.clone();
    for (&parameter, coordinate) in parameters.iter().zip(coordinates) {
        let value = parameter.exp();
        match *coordinate {
            GaussianLogParameter::LengthScale { coordinate } => result.lengths[coordinate] = value,
            GaussianLogParameter::RationalQuadraticShape => result.shape = Some(value),
            GaussianLogParameter::SignalStandardDeviation => result.signal = Some(value),
            GaussianLogParameter::NoiseStandardDeviationOffset => {
                result.noise_offset = value;
                result.noise = result.lower + value;
            }
        }
    }
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !result.lengths.iter().copied().all(positive)
        || !positive(result.noise)
        || !positive(result.noise * result.noise)
        || result
            .signal
            .is_some_and(|v| !positive(v) || !positive(v * v))
        || result.shape.is_some_and(|v| !positive(v))
    {
        return None;
    }
    Some(result)
}

/// Require one finite unconstrained logarithm per enabled coordinate. No artificial search bounds apply.
fn validate_parameters(parameters: ArrayView1<'_, f64>, count: usize) -> Result<()> {
    if parameters.len() != count || !parameters.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "covariance optimizer parameters must be finite and match enabled coordinates".into(),
        ));
    }
    Ok(())
}

/// Contract analytic covariance derivatives against `W = C^-1 - alpha alpha^T` in coordinate order.
/// Each coordinate derivative is `0.5 * sum_ij W_ij dC_ij`, where `dC` is the covariance derivative.
/// The structured inverse supplies the trace weights. They do not replace the whitened trend fit with normal equations.
/// The pair distances come from the covariance build of `profile`, so no distance is computed twice.
/// Return the derivative vector as computed; its entries can be nonfinite, and the caller rejects such a trial.
/// Return None when the fit has no built-in signal or pair distances, which is the case for a custom covariance.
///
/// `W` is exactly symmetric: the inverse mirrors its lower triangle, and `alpha_i alpha_j = alpha_j alpha_i`.
/// Every derivative term is symmetric in the pair too, so the loop visits each unordered pair once.
/// An off-diagonal pair adds `W_ij dC_ij` for both orders; a diagonal entry adds `0.5 W_ii dC_ii`.
/// This halves the kernel and derivative work. It changes only the summation order of the result.
fn gradient(
    x: &Array2<f64>,
    options: &GaussianProcessOptions,
    settings: &Settings,
    fit: &Profile,
    coordinates: &[GaussianLogParameter],
) -> Option<Array1<f64>> {
    let n = x.nrows();
    let signal = settings.signal?;
    let distances = fit.distances.as_ref()?;
    let mut weights = inverse_from_cholesky(fit.factor.l_dirty());
    weights -= &fit.alpha * fit.alpha.transpose();
    let variance = signal * signal;
    let shape = settings.shape.unwrap_or(1.0);
    let mut result = Array1::<f64>::zeros(coordinates.len());
    // The logarithmic distance terms serve only the rational-quadratic kernel and its shape derivative.
    let rational = options.kernel == GaussianKernel::RationalQuadratic
        || coordinates
            .iter()
            .any(|coordinate| matches!(coordinate, GaussianLogParameter::RationalQuadraticShape));
    for i in 0..n {
        for j in 0..=i {
            // Both matrices are symmetric. Rows `0..=i` of column `i` are contiguous in column-major storage.
            let distance = distances[(j, i)];
            let pair_weight = if i == j {
                0.5 * weights[(i, i)]
            } else {
                weights[(j, i)]
            };
            let correlation = kernel_from_distance(
                options.kernel,
                x.row(i),
                x.row(j),
                settings.lengths.view(),
                shape,
                distance,
            );
            let prior = variance * correlation;
            let (log_u, log_one_plus) = if rational {
                let log_u =
                    2.0 * if distance.is_finite() {
                        distance.ln()
                    } else {
                        log_scaled_distance(x.row(i), x.row(j), settings.lengths.view())
                    } - std::f64::consts::LN_2
                        - shape.ln();
                let log_one_plus = if log_u > 40.0 {
                    log_u
                } else {
                    log_u.exp().ln_1p()
                };
                (log_u, log_one_plus)
            } else {
                (f64::NAN, f64::NAN)
            };
            let length_factor = match options.kernel {
                GaussianKernel::SquaredExponential => prior,
                GaussianKernel::Exponential => {
                    if distance == 0.0 {
                        0.0
                    } else {
                        prior / distance
                    }
                }
                GaussianKernel::Matern32 => 3.0 * variance * (-3.0_f64.sqrt() * distance).exp(),
                GaussianKernel::Matern52 => {
                    let r = 5.0_f64.sqrt() * distance;
                    let decay = (-r).exp();
                    if decay == 0.0 {
                        0.0
                    } else {
                        (5.0 / 3.0) * variance * (1.0 + r) * decay
                    }
                }
                GaussianKernel::RationalQuadratic => prior * (-log_one_plus).exp(),
            };
            for (index, coordinate) in coordinates.iter().enumerate() {
                let derivative = match *coordinate {
                    GaussianLogParameter::LengthScale { coordinate } => {
                        if length_factor == 0.0 {
                            0.0
                        } else {
                            let difference = scaled_difference(
                                x[[i, coordinate]],
                                x[[j, coordinate]],
                                settings.lengths[coordinate],
                            );
                            length_factor * difference * difference
                        }
                    }
                    GaussianLogParameter::RationalQuadraticShape => {
                        if prior == 0.0 {
                            0.0
                        } else {
                            shape * prior * (1.0 / (1.0 + (-log_u).exp()) - log_one_plus)
                        }
                    }
                    GaussianLogParameter::SignalStandardDeviation => 2.0 * prior,
                    GaussianLogParameter::NoiseStandardDeviationOffset => {
                        if i == j {
                            2.0 * settings.noise * settings.noise_offset
                        } else {
                            0.0
                        }
                    }
                };
                result[index] += pair_weight * derivative;
            }
        }
    }
    Some(result)
}

/// Return the symmetric inverse `C^-1 = L^-T L^-1` of a covariance `C = L L^T` from its lower Cholesky factor `L`.
/// Input is a square lower factor with a positive diagonal in column-major storage. Its upper triangle is not read.
/// The trace term of the gradient needs every entry of the inverse, so the inverse itself is formed.
///
/// `Z = L^-1` is lower triangular, so column `j` of `Z` is zero above row `j`. Its column-oriented forward
/// substitution therefore starts at the diagonal row. Entry `(i, j)` of `Z^T Z` with `i >= j` sums
/// `Z[k, i] * Z[k, j]` only over `k >= i`, where both factors can be nonzero. Each lower entry is mirrored,
/// so the result is exactly symmetric. The work is about `n^3 / 3` multiply-adds. Two dense triangular solves
/// of the identity, which do not skip the known zeros, cost about `n^3`.
fn inverse_from_cholesky(lower: &DMatrix<f64>) -> DMatrix<f64> {
    let n = lower.nrows();
    let factor = lower.as_slice();
    let mut inverse_factor = DMatrix::<f64>::zeros(n, n);
    for (j, column) in inverse_factor
        .as_mut_slice()
        .chunks_exact_mut(n)
        .enumerate()
    {
        // Solve L z = e_j. Pivot `p` finishes entry `p`, then removes its multiple of factor column `p`.
        column[j] = 1.0;
        for pivot in j..n {
            let factor_column = &factor[pivot * n..(pivot + 1) * n];
            let solved = column[pivot] / factor_column[pivot];
            column[pivot] = solved;
            for (value, &entry) in column[pivot + 1..]
                .iter_mut()
                .zip(&factor_column[pivot + 1..])
            {
                *value -= entry * solved;
            }
        }
    }
    let z = inverse_factor.as_slice();
    let mut inverse = DMatrix::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let value: f64 = z[i * n + i..(i + 1) * n]
                .iter()
                .zip(&z[j * n + i..(j + 1) * n])
                .map(|(&left, &right)| left * right)
                .sum();
            inverse[(i, j)] = value;
            inverse[(j, i)] = value;
        }
    }
    inverse
}

/// Return true when the built-in analytic gradient of a profiled fit exists and is finite in every coordinate.
fn finite_gradient(
    x: &Array2<f64>,
    options: &GaussianProcessOptions,
    settings: &Settings,
    fit: &Profile,
    coordinates: &[GaussianLogParameter],
) -> bool {
    gradient(x, options, settings, fit, coordinates)
        .is_some_and(|values| values.iter().all(|v| v.is_finite()))
}

/// The last evaluated likelihood point of one optimizer start.
struct Evaluation {
    parameters: Array1<f64>,
    value: f64,
    /// Decoded settings and profiled fit of an accepted numerical evaluation. `None` after a numerical rejection.
    fit: Option<(Settings, Profile)>,
    /// `None` until the first gradient request. Then the analytic gradient, or `None` for a custom covariance.
    gradient: Option<Option<Array1<f64>>>,
}

struct Objective<'a> {
    x: &'a Array2<f64>,
    h: &'a DMatrix<f64>,
    y: &'a DMatrix<f64>,
    options: &'a GaussianProcessOptions,
    callbacks: &'a GaussianCallbacks,
    initial: &'a Settings,
    coordinates: &'a [GaussianLogParameter],
    work: &'a mut FitWork,
    cache: Option<Evaluation>,
    start: Array1<f64>,
    start_value: Option<f64>,
    calls: usize,
    gradient_calls: usize,
}

impl Objective<'_> {
    /// Evaluate and cache one checked profiled likelihood. Numerical rejection returns positive infinity.
    /// Input is a finite logarithmic vector with one entry per enabled coordinate. A repeated point uses the cache.
    /// The analytic gradient is not formed here. It costs an explicit inverse, about three Cholesky factorizations,
    /// so only a gradient request forms it. Line-search trials that need only the value skip that work.
    fn cached_value(&mut self, parameters: ArrayView1<'_, f64>) -> Result<f64> {
        validate_parameters(parameters, self.coordinates.len())?;
        if let Some(cached) = &self.cache
            && cached.parameters.view() == parameters
        {
            return Ok(cached.value);
        }
        self.work.evaluations += 1;
        let evaluated = decode(parameters, self.coordinates, self.initial).map(|settings| {
            profile(
                self.x,
                self.h,
                self.y,
                self.options,
                self.callbacks,
                &settings,
            )
            .map(|fit| (settings, fit))
        });
        let (value, fit) = match evaluated {
            Some(Ok((settings, fit))) => (fit.value, Some((settings, fit))),
            None | Some(Err(DesignOptError::Numerical(_))) => (f64::INFINITY, None),
            Some(Err(error)) => return Err(error),
        };
        if value.is_finite()
            && let Some(history) = &mut self.work.history
        {
            history.push(value);
        }
        self.cache = Some(Evaluation {
            parameters: parameters.to_owned(),
            value,
            fit,
            gradient: None,
        });
        if parameters == self.start.view() {
            self.start_value = Some(value);
        }
        Ok(value)
    }

    /// Return the analytic gradient of one point for a built-in covariance, or None for a custom covariance.
    /// Evaluate the point first when the cache holds another point. Form the gradient at its first request only.
    /// A numerically rejected built-in point has a zero gradient, as before. A gradient with nonfinite entries
    /// is returned as computed; the native solver rejects that trial.
    fn cached_gradient(&mut self, parameters: ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>> {
        self.cached_value(parameters)?;
        let cached = self.cache.as_mut().ok_or_else(|| {
            DesignOptError::Numerical("the likelihood cache lost its evaluated point".into())
        })?;
        if cached.gradient.is_none() {
            cached.gradient = Some(if self.callbacks.covariance.is_some() {
                None
            } else if let Some((settings, fit)) = &cached.fit {
                gradient(self.x, self.options, settings, fit, self.coordinates)
            } else {
                Some(Array1::zeros(parameters.len()))
            });
        }
        Ok(cached.gradient.clone().flatten())
    }

    /// Return the cached settings and profiled fit of `parameters` for the driver validation of a native start.
    /// The native solver returns its last evaluated point, so the driver need not factor that point again.
    /// Apply the driver check of a built-in gradient: a nonfinite gradient is a numerical error.
    /// Return `None` when the cache holds another point or a numerical rejection; the driver then recomputes.
    fn take_validated_fit(
        &mut self,
        parameters: ArrayView1<'_, f64>,
    ) -> Option<Result<(Settings, Profile)>> {
        let reusable = self
            .cache
            .as_ref()
            .is_some_and(|cached| cached.parameters.view() == parameters && cached.fit.is_some());
        if !reusable {
            return None;
        }
        let gradient = match self.cached_gradient(parameters) {
            Ok(gradient) => gradient,
            Err(error) => return Some(Err(error)),
        };
        let (settings, fit) = self.cache.take()?.fit?;
        if self.callbacks.covariance.is_none()
            && !gradient.is_some_and(|values| values.iter().all(|v| v.is_finite()))
        {
            return Some(Err(DesignOptError::Numerical(
                "profiled likelihood gradient is not finite".into(),
            )));
        }
        Some(Ok((settings, fit)))
    }
}

impl GaussianLogLikelihood for Objective<'_> {
    /// Evaluate one finite log vector. Count actual scalar requests independently of cached factorizations.
    fn evaluate(&mut self, parameters: ArrayView1<'_, f64>) -> Result<f64> {
        self.calls += 1;
        self.cached_value(parameters)
    }
    /// Return a copied analytic gradient for built-ins, or None for a custom covariance.
    /// Entries can be nonfinite at a point whose likelihood is finite. A solver must not accept such a point.
    fn gradient(&mut self, parameters: ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>> {
        self.gradient_calls += 1;
        self.cached_gradient(parameters)
    }
}

/// Fit one output from finite fitting coordinates and original-unit response. Return reusable state, rank, and response spread.
pub(super) fn fit_output(
    x: Rc<Array2<f64>>,
    x_mean: &Array1<f64>,
    x_scale: &Array1<f64>,
    response: &Array2<f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    work: &mut FitWork,
) -> Result<(GaussianFit, usize, f64)> {
    let h = dense(checked_basis(x.view(), options, callbacks)?.view());
    let y = dense(response.view());
    let spread = sample_spread(response.view())?[0];
    let lengths = if options.length_scales.is_empty() {
        sample_spread(x.view())?.mapv(|v| v.max(1e-3))
    } else if options.length_scales.len() == 1 {
        Array1::from_elem(x.ncols(), options.length_scales[0])
    } else {
        Array1::from_vec(options.length_scales.clone())
    };
    let lower = options
        .noise_standard_deviation_lower_bound
        .unwrap_or((0.01 * spread).max(1e-3));
    let initial = Settings {
        lengths,
        lower,
        noise_offset: 0.0,
        shape: (callbacks.covariance.is_none()
            && options.kernel == GaussianKernel::RationalQuadratic)
            .then_some(options.rational_quadratic_alpha),
        signal: callbacks.covariance.is_none().then(|| {
            options
                .signal_standard_deviation
                .unwrap_or((spread / 2.0_f64.sqrt()).max(1e-3))
        }),
        noise: options
            .noise_standard_deviation
            .unwrap_or((spread / 2.0_f64.sqrt()).max(1e-3))
            .max(lower),
    };
    let mut coordinates = Vec::new();
    let mut origin = Vec::new();
    if options.optimize_hyperparameters && x.nrows() > 1 {
        if options.optimize_length_scales {
            for (coordinate, &length) in initial.lengths.iter().enumerate() {
                coordinates.push(GaussianLogParameter::LengthScale { coordinate });
                origin.push(length.ln());
            }
        }
        if options.optimize_shape
            && let Some(shape) = initial.shape
        {
            coordinates.push(GaussianLogParameter::RationalQuadraticShape);
            origin.push(shape.ln());
        }
        if options.optimize_signal
            && let Some(signal) = initial.signal
        {
            coordinates.push(GaussianLogParameter::SignalStandardDeviation);
            origin.push(signal.ln());
        }
        if options.optimize_noise {
            coordinates.push(GaussianLogParameter::NoiseStandardDeviationOffset);
            origin.push((initial.noise - lower).max(1e-3).ln());
        }
    }
    let origin = Array1::from_vec(origin);
    let (settings, fit) = if coordinates.is_empty() {
        let checked = decode(origin.view(), &coordinates, &initial).ok_or_else(|| {
            DesignOptError::InvalidInput(
                "initial covariance settings leave the positive finite numerical range".into(),
            )
        })?;
        work.evaluations += 1;
        let fit = profile(&x, &h, &y, options, callbacks, &checked)?;
        work.termination = HyperparameterTermination::Fixed;
        if let Some(history) = &mut work.history {
            history.push(fit.value);
        }
        (checked, fit)
    } else {
        optimize(
            &x,
            &h,
            &y,
            options,
            callbacks,
            &initial,
            &coordinates,
            &origin,
            spread,
            work,
        )?
    };
    let rank = fit.rank;
    let mut configured = options.clone();
    configured.length_scales = settings.lengths.to_vec();
    configured.signal_standard_deviation = settings.signal;
    configured.noise_standard_deviation = Some(settings.noise);
    configured.noise_standard_deviation_lower_bound = Some(settings.lower);
    configured.rational_quadratic_alpha = settings.shape.unwrap_or(1.0);
    let mut provenance = callbacks.provenance(&configured);
    if coordinates.is_empty() {
        provenance.covariance_optimizer = GaussianOptimizerProvenance::Fixed;
    }
    Ok((
        GaussianFit {
            options: configured,
            callbacks: callbacks.clone(),
            provenance,
            scaled_samples: x,
            x_mean: x_mean.clone(),
            x_scale: x_scale.clone(),
            beta: fit.beta,
            alpha: fit.alpha,
            factor: fit.factor,
            length_scales: settings.lengths,
            signal_standard_deviation: settings.signal,
            noise_standard_deviation: settings.noise,
            noise_standard_deviation_lower_bound: settings.lower,
            rational_quadratic_alpha: settings.shape,
            log_marginal_likelihood: -fit.value,
            noise: settings.noise * settings.noise,
        },
        rank,
        spread,
    ))
}

/// Invoke every meaningful seeded start. Only independently validated converged candidates can win.
#[expect(
    clippy::too_many_arguments,
    reason = "keep covariance inputs, coordinate meanings, and work evidence visible"
)]
fn optimize(
    x: &Array2<f64>,
    h: &DMatrix<f64>,
    y: &DMatrix<f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    initial: &Settings,
    coordinates: &[GaussianLogParameter],
    origin: &Array1<f64>,
    spread: f64,
    work: &mut FitWork,
) -> Result<(Settings, Profile)> {
    let varies = coordinates.iter().any(|c| {
        matches!(
            c,
            GaussianLogParameter::LengthScale { .. }
                | GaussianLogParameter::NoiseStandardDeviationOffset
        )
    });
    let starts = if varies { options.optimizer_starts } else { 1 };
    let mut generator = ChaCha8Rng::seed_from_u64(options.seed);
    let name = callbacks
        .optimizer
        .as_ref()
        .map_or("native_bfgs", |c| c.0.as_str())
        .to_owned();
    let mut evidence = GaussianCovarianceOptimizerDiagnostics {
        name,
        coordinates: coordinates.to_vec(),
        trials: Vec::with_capacity(starts),
        accepted_start: None,
        actual_optimizer_calls: 0,
        actual_objective_calls: 0,
        actual_gradient_calls: 0,
        validated_candidates: 0,
    };
    let mut best: Option<(Settings, Profile)> = None;
    let mut numerical_rejection = false;
    for start_index in 0..starts {
        let mut point = origin.clone();
        if start_index > 0 {
            for (index, coordinate) in coordinates.iter().enumerate() {
                point[index] = match coordinate {
                    GaussianLogParameter::LengthScale { .. } => {
                        generator.random_range(1e-3_f64.ln()..1e3_f64.ln())
                    }
                    GaussianLogParameter::NoiseStandardDeviationOffset => {
                        let upper = (10.0 * spread).max(1e-3);
                        if !upper.is_finite() {
                            return Err(DesignOptError::InvalidInput("GP noise-start range exceeds the finite numerical range; rescale the responses".into()));
                        }
                        let sigma = generator.random_range(1e-4_f64.ln()..upper.ln()).exp();
                        (sigma - initial.lower).max(1e-3).ln()
                    }
                    _ => point[index],
                };
            }
        }
        let mut objective = Objective {
            x,
            h,
            y,
            options,
            callbacks,
            initial,
            coordinates,
            work,
            cache: None,
            start: point.clone(),
            start_value: None,
            calls: 0,
            gradient_calls: 0,
        };
        let result = {
            let mut problem = GaussianCovarianceProblem {
                objective: &mut objective,
                initial: point.view(),
                coordinates,
                noise_standard_deviation_lower_bound: initial.lower,
                analytic_gradient: callbacks.covariance.is_none(),
                start_index,
                start_count: starts,
                maximum_iterations: options.maximum_search_iterations,
                step_tolerance: options.search_step_tolerance,
            };
            if let Some((_, provider)) = &callbacks.optimizer {
                provider
                    .try_borrow_mut()
                    .map_err(|_| {
                        DesignOptError::InvalidInput(
                            "covariance optimizer is already borrowed by another fit".into(),
                        )
                    })?
                    .optimize(&mut problem)
            } else {
                native_bfgs(&mut problem)
            }
        };
        evidence.actual_optimizer_calls += 1;
        evidence.actual_objective_calls += objective.calls;
        evidence.actual_gradient_calls += objective.gradient_calls;
        let solution = match result {
            Ok(solution) => solution,
            Err(error) => {
                objective.work.callback_error = callbacks.optimizer.is_some();
                objective.work.optimizer = Some(evidence);
                return Err(error);
            }
        };
        if let Some(parameters) = &solution.log_parameters {
            validate_parameters(parameters.view(), coordinates.len())?;
        }
        let mut recomputed = None;
        let mut rejection = None;
        let mut accepted = false;
        if solution.status != GaussianOptimizerStatus::Nonconverged {
            let parameters = solution.log_parameters.as_ref().ok_or_else(|| {
                DesignOptError::InvalidInput(
                    "a converged covariance optimizer must return logarithmic parameters".into(),
                )
            })?;
            evidence.validated_candidates += 1;
            let decoded = decode(parameters.view(), coordinates, initial);
            let invalid_decode = decoded.is_none();
            let candidate =
                decoded
                    .ok_or_else(|| {
                        DesignOptError::Numerical(
                "covariance optimizer returned settings outside the positive finite range".into())
                    })
                    .and_then(|settings| {
                        // The native solver returns a point that it has just evaluated. Its cached fit is the
                        // same deterministic computation, so the driver reuses it. A custom optimizer's claim
                        // is always recomputed, so its check stays independent of the provider's calls.
                        if callbacks.optimizer.is_none()
                            && let Some(reused) = objective.take_validated_fit(parameters.view())
                        {
                            return reused;
                        }
                        objective.work.evaluations += 1;
                        profile(x, h, y, options, callbacks, &settings).and_then(|fit| {
                            if callbacks.covariance.is_none()
                                && !finite_gradient(x, options, &settings, &fit, coordinates)
                            {
                                Err(DesignOptError::Numerical(
                                    "profiled likelihood gradient is not finite".into(),
                                ))
                            } else {
                                Ok((settings, fit))
                            }
                        })
                    });
            match candidate {
                Ok((settings, fit)) => {
                    recomputed = Some(fit.value);
                    accepted = solution.reported_objective.is_none_or(|v| v.is_finite());
                    if solution.status == GaussianOptimizerStatus::LineSearchStopped {
                        // This driver comparison is independent of the provider's claimed value.
                        let start_value = if let Some(value) = objective.start_value {
                            value
                        } else {
                            // A provider need not query its start. Count this driver comparison without adding a trajectory entry.
                            let history = objective.work.history.take();
                            let evaluated = objective.cached_value(point.view());
                            objective.work.history = history;
                            evaluated?
                        };
                        accepted &= fit.value < start_value;
                    }
                    if accepted {
                        if let Some(history) = &mut objective.work.history {
                            history.push(fit.value);
                        }
                        if best
                            .as_ref()
                            .is_none_or(|(_, previous)| fit.value < previous.value)
                        {
                            best = Some((settings, fit));
                            evidence.accepted_start = Some(start_index);
                        }
                    } else {
                        rejection =
                            Some("nonfinite report or line-search stop without improvement".into());
                    }
                }
                Err(DesignOptError::Numerical(message)) => {
                    // A provider's unrepresentable result is nonconvergence, distinct from a valid setting's numerical fit failure.
                    numerical_rejection |= !invalid_decode;
                    rejection = Some(message);
                }
                Err(error) => return Err(error),
            }
        }
        evidence.trials.push(GaussianCovarianceOptimizerTrial {
            start_index,
            initial_log_parameters: point,
            solution,
            actual_objective_calls: objective.calls,
            actual_gradient_calls: objective.gradient_calls,
            recomputed_objective: recomputed,
            numerical_rejection: rejection,
            accepted,
        });
    }
    work.optimizer = Some(evidence);
    if let Some(best) = best {
        work.termination = HyperparameterTermination::OptimizerConverged;
        Ok(best)
    } else {
        work.termination = if numerical_rejection {
            HyperparameterTermination::NumericalFailure
        } else {
            HyperparameterTermination::OptimizerNonconvergence
        };
        Err(DesignOptError::Numerical(if numerical_rejection {
            "all converged covariance optimizer candidates failed numerical likelihood validation"
                .into()
        } else {
            "covariance optimizer did not converge from any configured start".into()
        }))
    }
}

/// Obtain an analytic derivative or central finite differences for a custom covariance.
/// Numerical perturbations use unconstrained coordinates; nonfinite trials remain optimizer nonconvergence.
fn derivative(
    problem: &mut GaussianCovarianceProblem<'_>,
    point: &Array1<f64>,
) -> Result<Array1<f64>> {
    if let Some(gradient) = problem.objective.gradient(point.view())? {
        return Ok(gradient);
    }
    let mut gradient = Array1::zeros(point.len());
    for coordinate in 0..point.len() {
        let step = f64::EPSILON.cbrt() * (1.0 + point[coordinate].abs());
        let mut plus = point.clone();
        let mut minus = point.clone();
        plus[coordinate] += step;
        minus[coordinate] -= step;
        gradient[coordinate] = (problem.objective.evaluate(plus.view())?
            - problem.objective.evaluate(minus.view())?)
            / (2.0 * step);
    }
    Ok(gradient)
}

/// Minimize one unconstrained profiled likelihood with Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates.
/// Armijo backtracking requires sufficient decrease. A failed search counts only after strict start improvement.
/// The derivative is requested only for a trial that passes the Armijo test. With an analytic gradient, a
/// nonfinite derivative rejects that trial and the backtracking continues, as for a numerical failure.
/// This native solver is not SciPy L-BFGS-B; its truthful status and the target acceptance rule are retained.
fn native_bfgs(
    problem: &mut GaussianCovarianceProblem<'_>,
) -> Result<crate::GaussianCovarianceSolution> {
    let mut point = problem.initial.to_owned();
    let mut value = problem.objective.evaluate(point.view())?;
    let mut gradient = derivative(problem, &point)?;
    let mut inverse = DMatrix::<f64>::identity(point.len(), point.len());
    if !value.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
        return Ok(crate::GaussianCovarianceSolution::nonconverged(
            "nonfinite initial likelihood or derivative",
        ));
    }
    for iteration in 0..problem.maximum_iterations {
        if gradient.iter().fold(0.0_f64, |v, g| v.max(g.abs())) <= problem.step_tolerance {
            let mut result = crate::GaussianCovarianceSolution::converged(point);
            result.iterations = Some(iteration);
            result.reported_objective = Some(value);
            return Ok(result);
        }
        let vector = nalgebra::DVector::from_iterator(point.len(), gradient.iter().copied());
        let mut direction = -(&inverse * &vector);
        if direction.dot(&vector) >= 0.0 || !direction.iter().all(|v| v.is_finite()) {
            inverse = DMatrix::identity(point.len(), point.len());
            direction = -vector.clone();
        }
        let slope = direction.dot(&vector);
        let mut step = 1.0;
        let mut next = None;
        for _ in 0..60 {
            let candidate = Array1::from_iter(
                point
                    .iter()
                    .zip(direction.iter())
                    .map(|(&p, &d)| p + step * d),
            );
            if candidate.iter().all(|v| v.is_finite()) && candidate != point {
                let trial = problem.objective.evaluate(candidate.view())?;
                if trial.is_finite() && trial < value && trial <= value + 1e-4 * step * slope {
                    // Only a trial that passes the Armijo test needs its derivative, so a rejected trial costs
                    // one likelihood value. A nonfinite analytic derivative rejects the trial, as a numerical
                    // likelihood failure does, and the backtracking continues.
                    let trial_gradient = derivative(problem, &candidate)?;
                    let rejected =
                        problem.analytic_gradient && !trial_gradient.iter().all(|v| v.is_finite());
                    if !rejected {
                        next = Some((candidate, trial, trial_gradient));
                        break;
                    }
                }
            }
            step *= 0.5;
        }
        let Some((candidate, trial, next_gradient)) = next else {
            let mut result = crate::GaussianCovarianceSolution::converged(point);
            result.status = GaussianOptimizerStatus::LineSearchStopped;
            result.reported_objective = Some(value);
            result.iterations = Some(iteration);
            result.message = Some("line search found no sufficient decrease".into());
            return Ok(result);
        };
        // Finite-difference derivatives of a custom covariance can still be nonfinite here.
        if !next_gradient.iter().all(|v| v.is_finite()) {
            return Ok(crate::GaussianCovarianceSolution::nonconverged(
                "nonfinite likelihood derivative",
            ));
        }
        let displacement = nalgebra::DVector::from_iterator(
            point.len(),
            candidate.iter().zip(point.iter()).map(|(a, b)| a - b),
        );
        let change = nalgebra::DVector::from_iterator(
            point.len(),
            next_gradient
                .iter()
                .zip(gradient.iter())
                .map(|(a, b)| a - b),
        );
        let curvature = displacement.dot(&change);
        if curvature > f64::EPSILON.sqrt() * displacement.norm() * change.norm() {
            let rho = 1.0 / curvature;
            let identity = DMatrix::identity(point.len(), point.len());
            let update = &identity - rho * &displacement * change.transpose();
            inverse = &update * inverse * update.transpose()
                + rho * &displacement * displacement.transpose();
        } else {
            inverse = DMatrix::identity(point.len(), point.len());
        }
        // Backtracking can make any displacement tiny. Only an accepted full step may establish step convergence.
        let small_full_step = step == 1.0
            && direction.norm()
                <= problem.step_tolerance
                    * (1.0
                        + nalgebra::DVector::from_iterator(point.len(), point.iter().copied())
                            .norm());
        point = candidate;
        value = trial;
        gradient = next_gradient;
        let gradient_small = gradient
            .iter()
            .fold(0.0_f64, |maximum, value| maximum.max(value.abs()))
            <= problem.step_tolerance;
        if gradient_small || small_full_step {
            let mut result = crate::GaussianCovarianceSolution::converged(point);
            result.reported_objective = Some(value);
            result.iterations = Some(iteration + 1);
            return Ok(result);
        }
    }
    let mut solution = crate::GaussianCovarianceSolution::nonconverged("iteration limit");
    solution.log_parameters = Some(point);
    solution.reported_objective = Some(value);
    solution.iterations = Some(problem.maximum_iterations);
    Ok(solution)
}

/// Filter raw scoring weights with the shared paired row mask, then normalize without overflowing their sum.
pub(super) fn selection_weights(
    options: &GaussianProcessOptions,
    data: &TrainingData,
    raw_rows: usize,
) -> Result<Option<Array1<f64>>> {
    let Some(weights) = &options.model_selection_weights else {
        return Ok(None);
    };
    if weights.len() != raw_rows || weights.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(DesignOptError::InvalidInput(
            "GP selection weights must be finite nonnegative values aligned with raw rows".into(),
        ));
    }
    let mut accepted = weights.select(ndarray::Axis(0), &data.accepted_rows);
    let maximum = accepted.iter().copied().fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return Err(DesignOptError::InvalidInput(
            "GP selection weights require positive accepted mass".into(),
        ));
    }
    accepted.mapv_inplace(|v| v / maximum);
    let mass = accepted.sum();
    accepted.mapv_inplace(|v| v / mass);
    Ok(Some(accepted))
}

/// Score complete finite held-out means in original row order. A nonfinite loss is an input error, never a failed candidate score.
fn score(
    callbacks: &GaussianCallbacks,
    truth: &Array2<f64>,
    prediction: &Array2<f64>,
    weights: Option<&Array1<f64>>,
) -> Result<f64> {
    let loss = if let Some((_, loss)) = &callbacks.selection_loss {
        loss.try_borrow_mut().map_err(|_| {
            DesignOptError::InvalidInput("GP selection loss is already borrowed".into())
        })?(truth.view(), prediction.view())?
    } else {
        truth
            .column(0)
            .iter()
            .zip(prediction.column(0))
            .enumerate()
            .map(|(row, (&a, &b))| {
                let residual = a - b;
                let weight = weights.map_or(1.0 / truth.nrows() as f64, |w| w[row]);
                if weight == 0.0 {
                    0.0
                } else {
                    weight * residual * residual
                }
            })
            .sum::<f64>()
    };
    if !loss.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "model_selection loss must be finite; rescale the responses".into(),
        ));
    }
    Ok(loss)
}

/// Choose one output's kernel and basis by complete out-of-fold loss. Reserve the final fit in the per-output budget.
/// Failed scoring fits stop that pair and score infinity. Ties and all-failed searches keep the first pair.
pub(super) fn select_output_family(
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    x: &Array2<f64>,
    response: &Array2<f64>,
    weights: Option<&Array1<f64>>,
) -> Result<(GaussianProcessOptions, Vec<GaussianFamilyScore>, usize)> {
    let kernels = if callbacks.covariance.is_some() {
        vec![options.kernel]
    } else {
        options
            .kernel_candidates
            .clone()
            .unwrap_or_else(|| vec![options.kernel])
    };
    let bases = if callbacks.trend.is_some() {
        vec![options.basis]
    } else {
        options
            .basis_candidates
            .clone()
            .unwrap_or_else(|| vec![options.basis])
    };
    let mut chosen = options.clone();
    chosen.kernel = kernels[0];
    chosen.basis = bases[0];
    chosen.kernel_candidates = None;
    chosen.basis_candidates = None;
    if kernels.len() == 1 && bases.len() == 1 {
        return Ok((chosen, Vec::new(), 0));
    }
    if x.nrows() < 2 {
        let provenance = callbacks.provenance(&chosen);
        return Ok((
            chosen,
            vec![GaussianFamilyScore {
                kernel: provenance.covariance,
                basis: provenance.trend,
                loss: f64::NAN,
                failure: None,
            }],
            0,
        ));
    }
    let plan = if let Some(plan) = &options.model_selection_plan {
        if plan.observation_count() != x.nrows() {
            return Err(DesignOptError::InvalidInput(
                "GP selection plan must address accepted rows".into(),
            ));
        }
        plan.clone()
    } else {
        let folds = options.model_selection_folds.min(x.nrows());
        ValidationPlan::new(
            x.nrows(),
            (0..folds)
                .map(|fold| ValidationSplit {
                    training_indices: (0..x.nrows()).filter(|row| row % folds != fold).collect(),
                    validation_indices: (0..x.nrows()).filter(|row| row % folds == fold).collect(),
                })
                .collect(),
        )?
    };
    let required = kernels
        .len()
        .checked_mul(bases.len())
        .and_then(|v| v.checked_mul(plan.folds().len()))
        .and_then(|v| v.checked_add(1));
    if required.is_none_or(|v| v > options.maximum_model_selection_fits) {
        return Err(DesignOptError::InvalidInput(
            "Gaussian-process search exceeds maximum_model_selection_fits".into(),
        ));
    }
    score(callbacks, response, response, weights)?;
    let mut scores = Vec::new();
    let mut fit_count = 0;
    let mut best = f64::INFINITY;
    for kernel in kernels {
        for &basis in &bases {
            let mut candidate = chosen.clone();
            candidate.kernel = kernel;
            candidate.basis = basis;
            candidate.fit_failure_action = FitFailureAction::Error;
            let mut prediction = Array2::zeros(response.dim());
            let mut failure = None;
            for split in plan.folds() {
                let training = x.select(ndarray::Axis(0), &split.training_indices);
                let y = response.select(ndarray::Axis(0), &split.training_indices);
                let (center, scale) = gp_location_scale(training.view(), candidate.standardize)?;
                let transformed = Rc::new(transform(training.view(), &center, &scale)?);
                let mut work = FitWork::new(false);
                fit_count += 1;
                let fit = match fit_output(
                    transformed,
                    &center,
                    &scale,
                    &y,
                    &candidate,
                    callbacks,
                    &mut work,
                ) {
                    Ok((fit, _, _)) => fit,
                    Err(DesignOptError::Numerical(message)) if !work.callback_error => {
                        failure = Some(message);
                        break;
                    }
                    Err(error) => return Err(error),
                };
                let validation = x.select(ndarray::Axis(0), &split.validation_indices);
                // Prediction errors remain owned errors. They must not be converted into infinite candidate scores.
                let result = predict_output_mean(&fit, validation.view())?;
                for (source, &destination) in split.validation_indices.iter().enumerate() {
                    prediction[[destination, 0]] = result[[source, 0]];
                }
            }
            let loss = if failure.is_some() {
                f64::INFINITY
            } else {
                score(callbacks, response, &prediction, weights)?
            };
            let provenance = callbacks.provenance(&candidate);
            scores.push(GaussianFamilyScore {
                kernel: provenance.covariance,
                basis: provenance.trend,
                loss,
                failure,
            });
            if loss < best {
                best = loss;
                chosen.kernel = kernel;
                chosen.basis = basis;
            }
        }
    }
    Ok((chosen, scores, fit_count))
}

#[cfg(test)]
#[path = "../tests/private/gaussian_solver_repair.rs"]
mod repair_r1_solver_regressions;
