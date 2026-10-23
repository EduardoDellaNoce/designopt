# Native learning collaborators and physical evidence

The additive workflow APIs expose source learning choices without changing the earlier native trainers.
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

Per-output evidence is the workflow's typed round state, `Vec<BayesianOutputSelection>`.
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

`train_mapping_workflow` passes selected finite responses to the shared learning runner.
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
An omitted empty final round can still have a real model checkpoint.
Its `final_checkpoint_evaluation` identifies that round and reports no physical evaluation.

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

`ClassifierBoundaryStrategy` filters known designs before prediction.
It selects the smallest absolute signed decision margin.
This margin is not a probability of classification error.
The source defaults use a 1000-row pool, one tenfold retry, and retained candidate evidence.
The earlier `train_classifier_active` defaults remain unchanged.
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
)?;
let options = LearningWorkflowOptions {
    run: LearningRunOptions { iterations: 0, ..Default::default() },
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
