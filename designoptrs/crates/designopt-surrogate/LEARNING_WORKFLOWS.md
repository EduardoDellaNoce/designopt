# Native learning collaborators and physical evidence

The workflow APIs expose the target Python learning choices through native algorithms.
Each algorithm keeps scientific work, physical response evidence, and model snapshots separate.

## Bayesian starts and optimizers

`BayesianWorkflowStrategy` generates a full start batch for every response output.
The default uses ten starts per output and the core uniform sampler.
A mutable `BoxSamplingFunction` can supply another bounded sampler.
Capture sampler settings in its typed closure.

`BayesianBatchOptimizer` receives the bounds, complete start matrix, acquisition callback, and native search controls.
It returns one refined design per start.
The default backend runs independent bounded coordinate pattern searches.
It preserves the established native search settings.
It differs from SciPy L-BFGS-B and does not certify a global maximum.

`BayesianOptimizationBatch::coordinates` accepts coordinate-only collaborator results.
Unreported convergence, objective values, and work counts remain unavailable.
Explicit nonconvergence follows `SamplingNonconvergence`.
Callback errors propagate and never become successful optimization reports.
The selector recomputes latent standard deviations at all returned designs.
It selects one eligible maximum per output.
If every refinement is already known, that output returns no proposal.
It does not silently replace a refinement with its sampled start.
All outputs share the pre-round ledger. Joint novelty filtering occurs in the runner.

Per-output evidence is `strategy_diagnostics`, an immutable `Rc<Vec<BayesianOutputSelection>>`.
It contains effective options, starts, optimizer output, final uncertainty values, and actual collaborator call counts.
Disable large diagnostic arrays explicitly with `retain_diagnostics=false`.
`BayesianWorkflowOptions::learning_options()` returns append-update and all-proposals policies.
These policies distinguish optimization starts from the number of expensive physical evaluations.

`grown_initial_sampling_region` grows an optional region by a fraction of domain lengths and clips it to the domain.
Its growth input is finite and nonnegative. Use `0.1` for the source default.
Pass the returned box through the sampled initialization route.

## Complete response channels and metadata

`LearningEvaluation<D>` keeps optional performance, physical-feasibility, and typed metadata values.
Each present response group has one row per evaluated design.
Physical groups accept signed infinity and reject NaN.
An absent group is `None`. A present zero-column group remains present.
`LearningEvaluation::from_core` preserves both core mapping groups, including empty groups.

`train_mapping_workflow` passes selected non-NaN responses to the shared learning runner.
Signed infinity marks a rejected design. The model filters that row from regression training.
The unused channel can also hold signed infinity.
Raw observations stay in physical records and the distinct-coordinate evaluation ledger.
Bayesian and top-down results return accepted rows from the final model.
A batch without any finite new selected row cannot perform an append update and returns an error.
`LearningResponseChoice` selects performance or physical feasibility.
A mutable `LearningMeasureSelector` can apply another explicit transformation.
For example, classifier learning converts infinite rejection responses into finite Boolean labels.

The following complete example runs a point model with distance exploration.
It retains metadata without requiring metadata cloning.

```rust
use designopt_core::DesignBox;
use designopt_surrogate::*;
use ndarray::{array, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
# fn main() -> Result<()> {
let bounds = DesignBox::new(array![0.0], array![1.0])?;
let mut strategy = ExplorationCandidateStrategy {
    mode: ExplorationMode::Distance,
    candidate_count: 16,
    ..Default::default()
};
let options = LearningWorkflowOptions {
    run: LearningRunOptions { iterations: 1, ..Default::default() },
    snapshot: LearningSnapshotPolicy { mode: LearningSnapshotMode::MetricsOnly, ..Default::default() },
    ..Default::default()
};
let result = train_mapping_workflow(
    || Ok(LinearSurrogate::default()),
    |x: ArrayView2<'_, f64>| LearningEvaluation::new(
        Some(x.mapv(|value| 1.0 + 2.0 * value)), None,
        Some(format!("evaluated {} designs", x.nrows())),
    ),
    &bounds,
    MappingLearningInitialization::Designs(array![[0.0], [1.0]]),
    &mut strategy,
    &options,
    MappingLearningCallbacks::<LinearSurrogate, (), (), String>::default(),
    &mut LearningResponseChoice::Performance,
    &mut ChaCha8Rng::seed_from_u64(7),
)?;
assert_eq!(result.learning.evaluated_rows, 3);
assert!(result.performance.is_some());
assert!(result.physical_feasibility.is_none());
# Ok(()) }
```

An enriched trace event carries the original round record and its complete physical evaluation.
It supports streamed metadata when history retention is disabled.
Missing acquisition values remain optional.
Empty requested rounds have no invented physical evaluation.
An empty round holds no snapshot and never becomes the final checkpoint.
`final_checkpoint_evaluation` identifies the physical batch of the final productive update.

Complete channel aggregates require that channel in every historical and newly evaluated batch.
If any batch lacks it, the complete aggregate stays unavailable.
Resuming a fitted model provides selected training responses, not complete historical physical channels.
Those aggregates therefore remain unavailable after resume, even when later evaluations supply them.
Use supplied complete observations when that historical evidence is available.

## Classifier snapshots and one-class initialization

`ClassifierWorkflowModel` wraps an actual `TrainableClassifier` and its retained Boolean labels.
Its numerical training targets are exact zero and one for orchestration.
Its prediction column contains signed classifier decisions, not physical response means.
Predictive standard deviation remains unavailable.
Call its `ClassifierModel` interface or `classifier()` getter for actual classifier predictions and fit diagnostics.

`train_classifier_workflow` classifies the selected physical channel with inclusive response limits.
Raw signed-infinite responses stay in the mapping result.
Only Boolean labels enter numerical classifier fitting.
The native support-vector classifier can start from one label and later fit both classes.
Capture classifier settings in the fallible classifier factory.
Weighted fitting can use an explicit shared-runner fitter and the adapter's `fit_weighted` method.

`ClassifierBoundaryStrategy` predicts and validates the complete candidate pool before novelty filtering.
It selects the smallest absolute signed decision margin.
This margin is not a probability of classification error.
The defaults use a 1000-row pool and retained candidate evidence.
A pool without novel designs triggers exactly one bounded retry.
For count `C` and dimension `d`, its size is `max(C, min(10*C, 2_000_000, 67_108_864/(3*d+8)))`.
The integer division rounds down. The retry never shrinks the first pool.
Records contain actual proposed rows, novel rows, pool calls, predictor calls, and predictor rows.

The following example resumes a fitted one-class classifier without another fit or evaluation.

```rust
use designopt_core::DesignBox;
use designopt_surrogate::*;
use ndarray::{array, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
# fn main() -> Result<()> {
let samples = array![[-0.1], [0.0], [0.1]];
let labels = array![false, false, false];
let mut classifier = SvmClassifier::default();
classifier.fit(samples.view(), labels.view(), None)?;
let model = ClassifierWorkflowModel::from_fitted(
    classifier, samples.view(), labels.view(),
    ClassificationPredicate::new(LearningResponseChoice::Performance, array![f64::NEG_INFINITY], array![0.0])?,
)?;
let options = LearningWorkflowOptions {
    run: LearningRunOptions { iterations: 0, ..Default::default() },
    snapshot: LearningSnapshotPolicy { mode: LearningSnapshotMode::MetricsOnly, ..Default::default() },
    ..Default::default()
};
let result = train_classifier_workflow(
    || Ok(SvmClassifier::default()),
    |_: ArrayView2<'_, f64>| -> Result<LearningEvaluation<()>> {
        panic!("zero-round resumed learning must not evaluate")
    },
    &DesignBox::new(array![-1.0], array![1.0])?,
    &ResponseLimits::broadcast(f64::NEG_INFINITY, 0.0, 1)?,
    MappingLearningInitialization::Model(model),
    &mut ClassifierBoundaryStrategy::default(),
    &options,
    MappingLearningCallbacks::<ClassifierWorkflowModel<SvmClassifier>, (), ClassifierBoundaryDiagnostics>::default(),
    LearningResponseChoice::Performance,
    &mut ChaCha8Rng::seed_from_u64(3),
)?;
assert_eq!(result.learning.model_fits, 0);
assert_eq!(result.learning.evaluated_rows, 0);
# Ok(()) }
```

All shared snapshot modes apply to the classifier adapter.
Parameter providers inspect `classifier()` and retained labels.
Complete-model providers call `snapshot_with` with an independent classifier-copy provider.
The adapter copies its known label arrays and weights separately.
No universal `Clone`, `Send`, or `Sync` requirement is introduced.
Providers must independently copy any shared mutable callback state that later fits could change.
External callback effects, serialized reconstruction, and completed physical work cannot be rolled back automatically.

## Label provenance and SVM search

A resumed classifier requires the `ClassificationPredicate` that produced its labels.
The predicate stores the response channel and inclusive limits.
NaN disables its respective bound. Scalar vectors broadcast when predicates are compared.
A mismatched channel or limit fails before sampling or physical evaluation.
The mapping result and the retained classifier expose this predicate for the next resume.

SVM means support-vector machine. Two-class defaults use a Gaussian kernel and equal class prior weights.
Each class receives half of the total observation weight.
The center and sample variance use these weights, including the denominator `1-sum(w^2)`.
An exactly constant design column gets its actual value as center and unit scale.
Without search, the kernel coefficient is `1/d`, including constant coordinates in `d`.

The default searches 50 independent log-uniform pairs of box constraint and kernel scale in `[1e-3,1e3]`.
The default validation shuffles each class, concatenates the classes, then deals rows continuously into `min(5,n)` folds.
`SvmClassifierOptions::search_validation` changes the partition: `KFold` deals `min(fold_count,n)` folds the same way,
`Holdout` validates `min(max(floor(fraction*n_k+0.5),1),n_k-1)` shuffled rows of each label, and `Partition` takes
the caller's fold of each row. `repartition: true` draws a new partition for every trial.
Fit each fold's preprocessing on its training rows only.
Pool the weighted validation predictions of every validated row and average the two class recalls.
The first pair with the best score wins and is refitted on all rows.
One minority row skips search because every training fold cannot keep both classes.
Set `hyperparameter_trials=None` for a fixed fit. This cheaper choice can classify worse.
A search costs at most `F*trials+1` estimator fits for `F` folds of one partition (one for holdout).
The default costs at most `min(5,n)*50+1` estimator fits when search applies; the early stops can fit fewer.
`train_svm_active` accepts k-fold and holdout validation only, because a supplied partition fits one row count.
Learning `model_fits` counts the trainer once; SVM diagnostics report internal estimator fits separately.

Each fit restarts its own seeded native ChaCha8 search stream.
It does not consume the workflow sampling stream.
NumPy uses another random stream, so seeded random bits and selected pairs can differ across backends.
The search space, folds, objective, budget and tie rule remain the same.

## Progress records

The three native learning loops write progress records through the `log` crate facade.
A record is one call of a `log` macro. It has a level and a target, the module path of the loop that writes it.
Each public entry point writes the records of the loop that it runs:

| Entry point | Loop that writes the records | Target |
| --- | --- | --- |
| `train_active`, `train_from_observations`, `train_with_initial_sampling`, `train_bayesian_uncertainty`, `train_top_down` | shared evaluate-and-refit loop | `designopt_surrogate::learning` |
| `train_learning_workflow`, `train_mapping_workflow`, `train_classifier_workflow` | `train_learning_workflow` | `designopt_surrogate::learning_controls` |
| `train_classifier_active`, `train_svm_active` | `train_classifier_active` | `designopt_surrogate::classifier_learning` |

`K` is the one-based iteration, `N` a count, and `T` a stage time in seconds. A requesting round is a round that asks the strategy for proposals.

| Level | Text | When |
| --- | --- | --- |
| `Info` | `Performing initial sampling...` | Before the run draws its initial designs. Only the sampled routes write it: `train_with_initial_sampling` and its two forwarding functions, the `Sample` initialization of the workflow, and the `Uniform` initialization of the classifier loop. |
| `Info` | `Initial model fitted: new evaluations N; evaluation T s, fitting T s` | After the initial fit. A resumed workflow `Model` writes no such record. Supplied observations report `new evaluations 0` and evaluation 0. |
| `Warn` | `No candidate request scheduled. Skipping iteration K.` | Workflow loop only: the strategy schedules no request in this round (`LearningWorkflowStrategy::is_scheduled`). |
| `Info` | `Starting iteration K...` | At the start of each requesting round, after the budget check. |
| `Info` | `No new unique samples to evaluate in iteration K. Trying a candidate pool of N rows...` | Classifier loop only: the first pool holds no novel candidate, so the round draws the one larger retry pool. |
| `Warn` | `No new points to evaluate found in iteration K. Stopping.` | A requesting round finds no novel design. The text ends with `Continuing.` when the run goes on: in the workflow loop when `stop_without_progress` is false, and in the shared loop when the strategy keeps empty rounds and continues after them (`TopDownCandidateStrategy`). |
| `Info` | `Done with iteration K: new evaluations N; proposal T s, evaluation T s, fitting T s` | At the end of every requesting round, also of an empty one. It follows the warning and the trace sink. The workflow loop writes it also for an empty round that keeps no record (`retain_empty_rounds: false`). |
| `Info` | `Completed N rounds; REASON` | Once at the end. `N` is `completed_rounds`, the productive rounds. `REASON` is `LearningStopReason::as_str`: `iterations-completed`, `evaluation-budget`, or `no-novel-designs`. |

The stage times are wall-clock seconds, measured with `std::time::Instant`:

- The proposal stage runs from `Starting iteration K...` until the designs to evaluate are known.
  It covers the candidate strategy, the classifier retry, the novelty filter, and the budget truncation.
  It does not cover the model snapshots and the copies of the training rows.
- The evaluation stage covers the evaluator call and its output check.
- The fitting stage covers the model creation and fit, or the append update.
  The initial fit of `train_learning_workflow` after an evaluation creates and checks its model before the evaluation
  (see "Training weights"), so its fitting stage covers the fit only.
  The labeling of classifier responses, the ledger updates, and the record construction lie in no stage.
- A skipped stage reports 0. An empty round therefore reports evaluation 0 and fitting 0.

Each time has three significant digits in the general format of `designopt_core::format_general`, the `%.3g` of DesignOptPy.
The times depend on the machine, so no test compares them across languages. The stage boundaries keep the meaning of each stage equal.

The crate installs no logger, so the application selects the records with its backend and the threshold `log::set_max_level`.
Without a backend, a record costs a level comparison. DesignOptPy writes the same texts to the loggers
`designoptpy.surrogate.top_down`, `designoptpy.surrogate.active_learning`, and `designoptpy.surrogate.classification`.
The records change no result, count, or random draw, and no options struct has a logging field.
The result records and the trace sinks stay the interface for programs.

## Training weights

`TrainingWeightFitter` recomputes the observation weights of every training row at every fit.
DesignOptPy offers the same rule as the `training_weight_function` keyword of `train_top_down`.
Install the fitter in the fitter slot of `train_learning_workflow`, with the response limits of the strategy.
Before each fit, the fitter calls `TrainingWeightFunction::weights(measures, limits)`:

- `measures` holds the selected responses of the fit rows, in fit order.
  The initial fit passes the evaluated initial rows in evaluation order.
  An append stage passes the retained training rows of the model in their stored order, then the rows of this round.
  A fresh-fit stage passes the rows that the runner fits.
- `limits` holds the response limits. A missing lower limit is negative infinity, and a missing upper limit is positive infinity.
- The function returns one weight per fit row. Another count is an input error.
  A row with a nonfinite response (a rejected design) gets the weight zero, because the fit leaves that row out.
  The model checks the other weights.

Every append stage is a complete refit through `fit_weighted`, so an update rule of the model, such as a warm start, does not apply.
A resumed model keeps its fit until the first update, so no weight call happens before it.

The model must support weights: `TrainableModel::supports_sample_weights` returns true.
The fitter's `validate_model` checks this before any physical evaluation.
The runner creates a new model after the novelty filter and before the initial evaluation, and checks it there.
It checks a resumed model before any other work.
`LinearSurrogate`, `PolynomialSurrogate`, `KernelRidgeSurrogate`, `NeuralNetworkSurrogate`, `NonlinearSurrogate`,
`RadialBasisSurrogate`, `RandomFeatureKernelSurrogate`, `RegressionFactorySurrogate`, `StepwiseLinearSurrogate`,
`SupportVectorSurrogate`, `RegressionTreeSurrogate`, `EnsembleTreeSurrogate`, and `ClassifierWorkflowModel` support weights.
`GaussianProcessSurrogate` does not.
So the `gaussian` preset model of `TopDownModelType` fails the check, and the `point-prediction` preset model fits with the weights.
DesignOptPy rejects weights for both default models, because its cascade-forward network takes no `sample_weight`.
A point-prediction preset run with training weights therefore works only in DesignOptRs.

Theory: a good or bad label depends only on where the predicted response crosses a limit.
An ordinary least-squares fit gives every row the same weight.
When the model cannot follow the response everywhere, rows far from the limits can move the predicted crossing away from the true one.
Weights that are large near a limit make the rows near the limit dominate the fit.
This is weighted least squares, here a local fit near the limits.
The weights use evaluated responses, not predictions, so they do not depend on the current model.
Weights cannot repair a model that is too simple near the limits.
A narrow weight profile leaves fewer effective rows, which can make the fit rank deficient.

The following example uses a band weight. With one response, a row at the distance `band` from its nearest limit
gets the weight `exp(-1)`. A missing limit gives an infinite distance, so the other limit decides.
`f64::min` ignores the NaN that `inf - inf` gives for a rejected design; the fitter sets that weight to zero anyway.

```rust
use designopt_core::DesignBox;
use designopt_surrogate::*;
use ndarray::{array, Array1, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
# fn main() -> Result<()> {
let limits = ResponseLimits::broadcast(0.2, 0.6, 1)?;
let band = 0.3;
let mut band_weight = |measures: ArrayView2<'_, f64>, limits: &ResponseLimits| -> Result<Array1<f64>> {
    Ok(Array1::from_shape_fn(measures.nrows(), |row| {
        let squared: f64 = (0..measures.ncols())
            .map(|j| {
                let m = measures[[row, j]];
                (m - limits.lower[j]).abs().min((m - limits.upper[j]).abs()).powi(2)
            })
            .sum();
        (-squared / (band * band)).exp()
    }))
};
let mut fitter = TrainingWeightFitter::new(limits.clone(), &mut band_weight);
let mut limit_selector = TopDownSelector::regional_pool(Some(64));
let mut strategy = ScheduledTopDownStrategy::new(limits);
strategy.limit_selector = Some(&mut limit_selector);
let options = LearningWorkflowOptions {
    run: LearningRunOptions { iterations: 2, ..Default::default() },
    snapshot: LearningSnapshotPolicy { mode: LearningSnapshotMode::MetricsOnly, ..Default::default() },
    ..LearningWorkflowOptions::top_down()
};
let mut callbacks = LearningWorkflowCallbacks {
    fitter: Some(&mut fitter),
    ..LearningWorkflowCallbacks::<PolynomialSurrogate>::default()
};
let result = train_learning_workflow(
    || Ok(PolynomialSurrogate::new(PolynomialOptions { degree: 2, ..Default::default() })),
    |x: ArrayView2<'_, f64>| Ok(x.mapv(|v| v * v * v)),
    &DesignBox::new(array![0.0], array![1.0])?,
    LearningWorkflowInitialization::Designs(array![[0.0], [0.25], [0.5], [0.75], [1.0]]),
    &mut strategy,
    &options,
    &mut callbacks,
    &mut ChaCha8Rng::seed_from_u64(1),
)?;
// The final fit stores one weight per retained row.
let model = result.model.as_ref().unwrap();
let weights = model.training_data().unwrap().sample_weights.as_ref().unwrap();
assert_eq!(weights.len(), result.measures.nrows());
# Ok(()) }
```

## Snapshot and stopping decisions

The default retains every independent pre-update model.
Parameter and checkpoint modes keep update one, every cadence-th update, and the final update when requested.
Cadence counts productive model updates. Empty rounds do not advance it.
With final retention, off-cadence pre-update state is held as one pending copy.
If an empty round follows the last update, only `final_checkpoint` receives that pending state.
The previously stored or streamed cadence record stays unchanged.
`retain_final=false` avoids off-cadence copies. Metrics-only mode copies no model.
Generic Rust models supply an independent snapshot provider when an update needs one.
Python bindings install native clones or independent callback deep copies by default.

Only the expensive-evaluation budget limits work. New initialization needs a positive allowance.
Initialization samples once and removes duplicates unless repeats are enabled.
The in-run ledger starts from retained training rows and keeps every newly evaluated coordinate.
No external initial ledger, model-fit budget, or no-progress allowance is accepted.
Basic, Bayesian and classifier routes stop at their first empty requested round.
Top-down continues because a later round can use another sampler.
`completed_rounds` counts updates. `proposal_rounds` counts requested rounds independently.

## Sampling defaults

An omitted random candidate count uses `min(1_000_000, floor(53_687_091/(3*d+8)))` for design width `d`.
A random pool predicts each candidate once, so this count is also its predicted-row budget.
An omitted line-search ray count uses `default_ray_count`: the pool count divided by 85 for limit sampling
and by 84 for exploration, with a minimum of one ray. That is 11,764 and 11,904 rays for `d <= 15`.
One ray predicts at most 85 (limit) or 84 (exploration) rows with the default 20 line-search iterations.
A default ray call therefore predicts about as many rows as a default pool.
Explicit positive counts remain available and can exceed these defaults.
A larger count improves search resolution and increases work and memory. No count guarantees a found crossing.
Each scheduled sampler owns its own count, exploration factor, and callbacks.
The trainer carries no evolving acquisition state or acquisition updater.

`TopDownModelType::default_selector` gives the preset selectors of the top-down schedule.
The `gaussian` selector runs the optimal-acquisition samplers with 10 trial starts and `exploration_factor: None`.
That is 0.5 for limit requests and pure uncertainty for exploration requests.
The `point-prediction` selector runs the random-pool samplers. Without an explicit count, each request draws the pool of the rule above.
An installed preset selector uses its own count and factor. The strategy's `candidate_count` and `exploration_factor` do not apply to it.

Optimized limit sampling defaults to exploration factor `0.5`.
The general Gaussian margin function still defaults to zero.
Optimized exploration keeps closed optimizer constraints, then checks the final region separately.
Intervals include their boundaries. One-sided exteriors exclude their boundary.
A boundary-only result is reported as a regional fallback.
Exploration without either limit fails before sampling or prediction.
