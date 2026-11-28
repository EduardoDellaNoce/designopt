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
| Constraints in the search | `use_surrogate_constraints`, `modeled_feasibility` | false (direct queries), false |
| Work budgets of the surrogate | `max_model_fits`, `max_acquisition_rows` | unlimited, unlimited |
| Repeats | `allow_repeated_evaluations` | false |
| Model family | `kernel`, `basis`, `rational_quadratic_alpha` | squared exponential, constant, `None` |
| Model fit | `kernel_length_scale`, `signal_variance`, `noise`, `fit_hyperparameters`, `noise_standard_deviation_lower_bound`, `hyperparameter_max_iterations`, `max_training_samples`, `warm_start_hyperparameters` | data-based starts, true, `max(1e-3, 0.01 std(y))`, 100, all rows, false |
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

A custom acquisition (`AcquisitionCallback`) receives a shared handle, `&Rc<dyn SurrogateModel>`, to the model
fitted before the acquisition: the model that the record keeps in `previous_surrogate`. A callback that only scores
designs uses the handle as a borrow (`model.predict`, or `model.as_ref()` for a function that takes
`&dyn SurrogateModel`). A callback that keeps the model after the call clones the handle (`Rc::clone`), which shares
the model without a copy. An interface binding uses this to give the model to a host language, so a custom
acquisition does not need a `model_trainer`: the built-in fit runs, with its warm start when requested.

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

## Modeled feasibility

`modeled_feasibility` (default false) is a third mode. Behavior: at the start of each iteration the solver fits one
model per inequality column, with the policy of the objective model (window, family, warm start), and bundles the
models and the run tolerances in one `FeasibilityModel`. The acquisition search then has no constraint and makes no
constraint query. The search score of a design is `acquisition * PF` when a feasible observation exists
(`BayesianAcquisitionKind::FeasibilityWeighted`) and `PF` alone otherwise (`Feasibility`), where
`PF(x) = product over the inequality columns j of Phi((t_j - mu_j(x)) / sigma_j(x))` with the latent mean and
deviation of column `j` and its tolerance `t_j`; a zero deviation gives the indicator `mu_j <= t_j`. The improvement
reference of the acquisition is the best feasible objective. Each record keeps its kind (`acquisition_kind`), the
probability at its candidates (`predicted_feasibility`, also without retained trial points), and its feasibility
model (`previous_feasibility_model`, with `retain_surrogates`). The solver computes `PF` only through
`FeasibilityModel::probability`, so a record can redraw the exact score that the search optimized.

Theory: the product of the expected improvement and the probability is the expected feasible improvement
(Schonlau, Welch, and Jones 1998; Gardner et al. 2014 call it constrained expected improvement). It rewards designs
that are likely feasible and likely better, and it needs no feasible region in the search and no constraint query.
The product assumes conditionally independent columns; correlated constraints make it too small or too large. The
probability guides the search; it does not certify feasibility, and actual residuals still decide the incumbent.

Inputs: the problem needs inequality constraints only. Without a constraint source or without inequality rows the
solver returns `InvalidInput("modeled_feasibility requires inequality constraints")`, and with equality rows
`InvalidInput("modeled_feasibility supports inequality constraints only")`, before any callback. With omitted
tolerances the widths are known after the initial evaluation, so the same check runs again there, before any fit.
`modeled_feasibility` excludes `use_surrogate_constraints`. DesignOptPy also rejects its analytic acquisition
gradient here; the native solver has no such option.

## Work budgets and warm starts

Two work budgets of the surrogate are independent of the evaluation budget. One model fit is one call of the
built-in fit or of `model_trainer` for one response column (the objective or one constraint column); the result
counts them in `model_fits`. One acquisition row is one design at which the solver evaluates its search score (a
call of the negative acquisition given to the acquisition optimizer, or the scoring of one candidate; the
probability of feasibility at the same design belongs to the same row); the result counts them in
`acquisition_rows`.

- `max_model_fits`: the initial fit is always allowed. An iteration starts only when its fits (one objective fit for
  a stale model and one per constraint model) fit the budget, else the run stops with `MaxModelFits` before it. A
  denied refit after a batch keeps the record with `surrogate: None` and `training_sample_count: None`; the loop
  stops after that record with `MaxModelFits`, or with `Stopped` when the stop callback asks (the stop check runs
  first). The result then holds no `surrogate`, because no model describes all observations; the earlier records keep
  their models. A fresh final observation can still change the status.
- `max_acquisition_rows`: an iteration does not start without a remaining row. A request beyond the remaining rows
  is denied before evaluation; the negative acquisition returns an error to the optimizer, and the solver checks its
  own denial flag after each optimizer call. The iteration keeps no record and does not count, and the run ends with
  `MaxAcquisitionRows`. Tradeoff: the default search does not know its request count in advance, so the budget stops
  a search instead of shortening it, and the work of the last iteration is lost.

Neither status is a success or a useful completion. The messages are "The model-fit budget denied a model fit." and
"The acquisition-row budget denied an acquisition request.".

`warm_start_hyperparameters` (default false) starts each built-in refit of a response at the fitted `length_scale`,
`signal_variance`, `noise`, and, for the rational-quadratic kernel, `rational_quadratic_alpha` of the previous fit of
the same response; the configured start values apply to the first fit of each response only. It needs
`fit_hyperparameters`. With a `model_trainer`, the trainer receives the previous model of the response in
`BayesianFitContext::previous` (see "Custom model trainers" below). A custom acquisition without a `model_trainer` keeps
the built-in fit and its warm start. Theory and tradeoff: the previous values belong to the standardized coordinates
of the previous data, and the refit standardizes with the current rows, so the start is near, not at, the previous
optimum. The likelihood search usually needs fewer evaluations, but it can stay near the previous optimum, so models,
selected designs, and work counts can change.

## Custom model trainers

A `model_trainer` (`ModelTrainer`) replaces the built-in fit. The solver calls it once per model fit with the training
window (the newest `max_training_samples` observations), the options, and a `BayesianFitContext`. It returns a shared
handle, `Rc<dyn SurrogateModel>`, to any model with `predict`.

- `context.response` is a `BayesianResponse`: `Objective`, `Inequality(j)`, or `Equality(j)` with the zero-based
  constraint column `j`. `kind_str()` gives `"objective"`, `"inequality"`, or `"equality"`, and `column()` gives
  `None` or `Some(j)`. The value is a map key, so a trainer can keep its own state, or choose another model family, per
  response.
- `context.previous` is the model that the trainer returned at the previous fit of the same response, when
  `warm_start_hyperparameters` is true. It is `None` at the first fit of each response, and always `None` without the
  option. The solver keeps the last model of each response until the next fit of that response; a denied refit keeps it
  unchanged.
- `fit_bayesian_model(points, values, options, previous)` is the public built-in fit. It reads the start values,
  `fit_hyperparameters`, `noise_standard_deviation_lower_bound`, `hyperparameter_max_iterations`, `kernel`, and `basis`
  from `options`. A `previous` Gaussian process replaces the start values with its fitted values (the shape only when
  both kernels are rational quadratic). It reads `previous` through the provided trait method
  `SurrogateModel::gaussian_process`, which `GaussianProcess` overrides; another model is
  `InvalidInput("previous must be a GaussianProcess or None.")`.
- The trainer `|points, values, options, context| Ok(Rc::new(fit_bayesian_model(points, values, options,
  context.previous.map(|model| model.as_ref()))?))` reproduces the built-in fit exactly, with and without warm starts.
  A trainer that wraps or post-processes the Gaussian process keeps the warm start of the built-in fit in the same way.
- In each iteration, the solver fits the objective first (when its model is stale), then the inequality columns in
  column order, then the equality columns.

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
