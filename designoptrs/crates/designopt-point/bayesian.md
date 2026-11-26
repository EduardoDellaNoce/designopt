# Native Bayesian optimization

The `designopt_point::bayesian` module minimizes an expensive scalar objective inside a finite box.
It is a port of DesignOptPy `bayesian_optimization`. It keeps the DesignOptPy option, record, and result names.
The numerical code calls no Python or other external runtime.

## Start a solve

The problem is a `population::PopulationProblem`: a mutable objective, a finite `DesignBox`,
optional `NonlinearConstraints`, and no integer coordinates.

```rust
use designopt_core::{DesignBox, Result};
use designopt_point::bayesian::{BayesianOptions, bayesian_optimization};
use designopt_point::population::PopulationProblem;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

let bounds = DesignBox::new(array![-2.0], array![2.0])?;
let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
let mut problem = PopulationProblem::new(&mut objective, &bounds);
let options = BayesianOptions {
    initial_evaluations: 3,
    max_iterations: 2,
    trial_batch_size: 4,
    ..BayesianOptions::default()
};
let mut rng = ChaCha8Rng::seed_from_u64(7);
// `None`: the solver samples all three initial rows.
let result = bayesian_optimization(&mut problem, None, &mut rng, &options)?;
assert_eq!(result.counts.objective, result.evaluated_points.nrows());
assert!(result.objective_value <= result.initial_objective_value);
println!("{} after {} iterations", result.status.as_str(), result.n_iterations);
# Ok::<(), designopt_core::DesignOptError>(())
```

`bayesian_optimization_with_callbacks` takes a `BayesianCallbacks` record with the six collaborators
of DesignOptPy: `sampling_function`, `acquisition_function`, `acquisition_optimizer`,
`exploration_update`, `model_trainer`, and `stop_callback`. A missing collaborator uses its native default.

`workflow::solve` runs the solver as `workflow::PointSolver::Bayesian` (name `"bayesian"`) with the native
collaborators, the solve budget, and a seeded `ChaCha8Rng`. The mapped workflows qualify its result by the selected
observation; see `WORKFLOWS.md`.

## Behavior

The solver has four steps.

1. It samples the missing initial rows (phase `initial`) and, unless `allow_repeated_evaluations` is true,
   sorts the rows lexicographically and removes exact duplicates. It evaluates the objective rows, then the
   constraint rows. The incumbent (the best candidate so far) is the lowest objective among the feasible
   observations, or among all observations when none is feasible. Ties keep the first row.
2. It fits a Gaussian process (GP) to the newest `max_training_samples` observations. It fits only when an
   acquisition needs the model or `retain_surrogates` keeps it.
3. Each iteration samples `trial_batch_size` starts (phase `trial`) and runs one acquisition search per start.
   The solver clips each returned design to the box and scores it again. It sorts the candidates by score
   (descending, stable) and evaluates the first `evaluate_from_batch` candidates that differ exactly from every
   observation and from each other. Then it refits and updates the incumbent.
4. The run stops at a feasible objective threshold, the iteration limit, no new candidate, a stop request, or a
   denied callback batch. With `reevaluate_final_candidate`, the solver evaluates the selected design once more
   and returns that fresh observation.

An iteration whose search returns only known designs did real work. It counts in `n_iterations` and keeps a
record with its trial points, candidates, and scores, and with no evaluated row. The run then stops with
`NoFeasibleStep`. The stop callback receives this record too; a true return gives `Stopped`.

"Feasible" means that the optimization constraints hold: every inequality `c <= tolerance` and every equality
`abs(h) <= tolerance`. The tolerance is `constraint_tolerance` for every column when it is set, else the
tolerance of each column of the problem's `NonlinearConstraints` (`DEFAULT_CONSTRAINT_TOLERANCE`, `1e-6`, when
the tolerances were omitted).

## Options by choice

| Choice | Options | Default |
| --- | --- | --- |
| Work | `max_iterations`, `initial_evaluations`, `trial_batch_size`, `evaluate_from_batch` | 30, 10, 100, 1 |
| Budget | `max_evaluations`, `evaluation_ledger` | unlimited, a ledger of this run |
| Stop and qualification | `objective_threshold`, `constraint_tolerance`, `reevaluate_final_candidate` | `-inf`, the source tolerances, false |
| Acquisition | `AcquisitionFunction` (`ExpectedImprovement`, `ProbabilityOfImprovement`, `Custom`), `initial_exploration`, `acquisition_max_iterations` | expected improvement, 0.2, 100 |
| Constraints in the search | `use_surrogate_constraints` | false (direct queries) |
| Repeats | `allow_repeated_evaluations` | false |
| Model family | `kernel`, `basis`, `rational_quadratic_alpha` | squared exponential, constant, `None` |
| Model fit | `kernel_length_scale`, `signal_variance`, `noise`, `fit_hyperparameters`, `noise_standard_deviation_lower_bound`, `hyperparameter_max_iterations`, `max_training_samples` | data-based starts, true, `max(1e-3, 0.01 std(y))`, 100, all rows |
| Retention | `retain_surrogates`, `retain_trial_points`, `history_stride`, `history_limit` | true, true, 1, `None` |

`BayesianOptions::validate` rejects an invalid control with `InvalidInput` before any callback or random draw.
`history_limit = Some(0)` is valid: it keeps no record, while the counts and the stop callback stay complete.

## Acquisition

The exploration offset subtracts from the improvement target. It is `initial_exploration` in iteration 1 and
halves in each later iteration by default. An `exploration_update(initial, current, iteration)` callback replaces
the halving from iteration 2; it returns `current` for a constant schedule.

With the improvement `I = current_best - mean - exploration` and the latent deviation `s`:

- expected improvement `EI = max(I Phi(I / s) + s phi(I / s), 0)` for `s > 0`, and `max(I, 0)` for `s = 0`;
- probability of improvement `PI = Phi(I / s)` for `s > 0`, and 1 for `I > 0` else 0 for `s = 0`.

`Phi(z) = 0.5 erfc(-z / sqrt(2))` keeps full relative accuracy in both tails, and `phi(z) = exp(-z^2 / 2) / sqrt(2 pi)`.
The exact expected improvement is nonnegative. For `z = I / s` below about -37, its two terms are subnormal numbers
of almost equal size and opposite sign, and their rounded sum can be a tiny negative number (`-1.24e-322` at
`z = -38.4`). The clamp at zero changes only such a result, which is smaller than the rounding error of the two terms.
A tiny deviation gives `z = +-inf` and the deterministic limit without NaN. The built-in acquisitions use latent
uncertainty, which excludes observation noise; the records report `acquisition_uncertainty_kind: Some(Latent)`.
A custom acquisition declares no uncertainty kind (`None`).

The default acquisition search is the native sequential quadratic programming (SQP) method of this crate
(`constrained::sequential_quadratic_programming` with `acquisition_max_iterations` iterations). It is the native
analog of SciPy SLSQP, the default of DesignOptPy: both are gradient-based constrained local solvers.
Tradeoff: the native SQP does not reproduce SLSQP trajectories, and it estimates derivatives by central
differences, so a direct-mode search uses more constraint queries than SLSQP. Seeded runs differ from DesignOptPy
anyway, because ChaCha8 samples are not NumPy samples.

With `retain_trial_points` (default true), each `BayesianIteration` keeps `acquisition_optimizer_outputs`: one
`AcquisitionOptimizerOutput` per trial start, in start order. It holds the design before clipping, the final
negative acquisition, the convergence flag, the termination text, the iterations, and the acquisition calls.
The default SQP reports every field. A custom optimizer that returns `AcquisitionOptimizerOutput::design_only`
reports no evidence, so these fields are `None`, never `false` or zero. The stored score `predicted_improvement`
is the acquisition at the clipped candidate, so it can differ from `-negative_acquisition`.

## Constraints during the search

An `AcquisitionProblem` gives the optimizer the negative acquisition, the start, the box, an optional residual
callback in the DesignOpt signs (`c <= 0`, `h = 0`), and the run tolerances.

- Direct mode (default): each residual call evaluates the problem's constraint callback for one design and reserves
  one constraint row of the run budget first. The Rust callback returns both residual groups in one call, so one
  query is one row. DesignOptPy evaluates one residual group per SciPy request, so its row counts differ when both
  groups exist.
- Surrogate mode (`use_surrogate_constraints`): the solver fits one model per inequality column and one per
  equality column, with the objective's training window. Each residual call returns the predicted means and uses
  no budget row.

In both modes every evaluated candidate gets actual constraint values, and actual residuals decide feasibility.
Predicted means do not establish a feasibility probability.

## Gaussian process

`GaussianProcess` is the compact point GP of DesignOptPy. It standardizes each design coordinate by its mean and
sample standard deviation; a coordinate whose deviation is below `sqrt(eps)` (about `1.49e-8`) keeps center 0 and
scale 1. It standardizes the responses by their mean (0 for the zero basis) and sample standard deviation.

With the scaled distance `r = ||u - u'|| / length_scale` of two standardized designs, the kernel correlations are:

| `GaussianKernel` | Name | Correlation |
| --- | --- | --- |
| `SquaredExponential` (default) | `squared_exponential` | `exp(-r^2 / 2)` |
| `Exponential` | `exponential` | `exp(-r)` |
| `Matern32` | `matern32` | `(1 + sqrt(3) r) exp(-sqrt(3) r)` |
| `Matern52` | `matern52` | `(1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)` |
| `RationalQuadratic` | `rational_quadratic` | `(1 + r^2 / (2 alpha))^(-alpha)` |

The rational quadratic computes `exp(-alpha log1p(q))` with `q = (r^2 / 2) / alpha`. It never forms `2 alpha`, and
it uses `ln(r^2 / 2) - ln(alpha)` where `q` overflows, so every finite positive shape works. An infinite squared
distance gives correlation zero for every family; a Matern kernel is zero where its exponential factor underflows.

The basis sets the prior mean `h(u)' beta`: `Zero` (no column), `Constant` (default, `[1]`), `Linear`
(`[1, u]`), or `Quadratic` (`[1, u, u^2]`, no cross products). The coefficients are the generalized
least-squares (GLS) solution; `basis_coefficients` reports them in standardized response units. For the linear and
quadratic bases they are the minimum-norm least-squares solution of the whitened system, so a basis with more
columns than rows, or with dependent columns, is not identified. The zero basis does not center the responses, so
its prior mean is zero in response units; it assumes responses that vary around zero.

`GaussianProcess::fit` maximizes the profile log marginal likelihood over the logarithms of the length scale, the
signal variance, and the noise variance (and the rational-quadratic shape). The search is the projected
limited-memory BFGS of this crate with bounded numerical differences. The lower bounds are `1e-6` for the length
scale, the signal standard deviation (response units), and the shape, and the noise lower bound for the noise; no
upper bound exists. The data-based starts are the length scale `max(1e-3, mean column standard deviation of the
standardized designs)` and the signal and noise standard deviations `max(1e-3, std(y) / sqrt(2))`, with a fitted
noise at least `1e-3` above its bound. The fitted model replaces the starting model only when its likelihood is not
lower. Tradeoff: the native search is not SciPy L-BFGS-B, so fitted settings agree with DesignOptPy within the
optimizer tolerance, not exactly. A fixed family is cheaper and repeats without random choices, but it can fit a
response worse than a searched family; a `model_trainer` can supply another `SurrogateModel`.

## Results and budget

Every objective row, every constraint row, every direct acquisition query, and the fresh final observation count in
the run ledger (`counts`) and against `max_evaluations`. A denied batch ends the run with `MaxEvaluations`:

- a denied initial batch leaves no observation: `point` is the first planned design, `objective_value`,
  `selected_observation_index`, and `feasible` are `None`;
- a denied acquisition query or a denied batch of selected candidates keeps no record of that iteration and does
  not count it;
- objective rows invoked before a denied constraint batch stay counted;
- a denied fresh final observation keeps the selected observation, sets `final_reevaluated: Some(false)` and
  `feasible: None`, and keeps the loop termination in `solver_status`.

`feasible` is the box membership and the feasibility of the selected observation row; no fresh constraint query runs.
`constraint_violation` is the largest raw excess of the same row (tolerance zero): its largest positive inequality or
absolute equality residual. It is `0.0` without constraints and `None` exactly when `feasible` is `None`. With one
shared tolerance `t`, a feasible design has `constraint_violation <= t`.
`success` and `converged()` require `ObjectiveThreshold` with `feasible == Some(true)`. `useful_completion` also
accepts a finite feasible incumbent at `MaxIterations`, `NoFeasibleStep`, or `FinalObjectiveThresholdFailed`.
A fresh infeasible final observation withdraws a threshold success with `FinalFeasibilityFailed`; a fresh objective
above the threshold withdraws it with `FinalObjectiveThresholdFailed`.

`initial_rng_state` is a copy of the caller's generator before the first draw, when it is a `ChaCha8Rng`. A clone of
it, with the same inputs, options, and deterministic callbacks, repeats the run. The entry points therefore take
`rng: &mut (impl Rng + 'static)`.

`designopt_examples::bayesian_progress` draws the retained records of a run: `bayesian_progress_1d` draws the progress
frames of a one-variable run from the retained models and chronology fields (`evaluation_offset`,
`previous_best_value`), and `bayesian_history` reads the scalar history of a run of any dimension for
`designopt_plotting::bayesian_history_svg`.

## Not ported

DesignOptPy also has the fast options `likelihood_gradient="analytic"` and `acquisition_gradient="analytic"`.
The native port has no analytic gradient option; it always uses numerical differences.
