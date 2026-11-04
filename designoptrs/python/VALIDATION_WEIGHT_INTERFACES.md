# Independent validation weights

`cross_validate` and `select_model` take independent fitting and diagnostic weights in their validation options.
`CrossValidationOptions` holds `training_weights` and `diagnostic_weights`. `ModelSelectionOptions.validation` holds the same record.
An omitted training weight selects unweighted fitting. An omitted diagnostic vector selects unweighted scoring.
Supplying either does not silently supply the other.
Observation training weights are finite nonnegative vectors with positive retained mass.
Quadratic training weights are square real matrices `W` for the objective `rᵀWr`.
The matrix is used directly. It is not inverted, replaced with its diagonal, or reduced to row weights.

Both vectors and matrix axes address raw input observations before paired finite-row filtering.
Native validation applies that row mask once. Every fold selects both matrix axes in its exact training-index order.
The final fit uses all accepted observations and the full accepted vector or principal matrix block.
Explicit validation plans still address accepted rows, including literal non-complement training sets.

Native shape, finiteness, and nonzero/symmetry checks precede factories.
A fold without diagnostic weight reports no fold metrics.
A custom selection loss owns its weighting, so diagnostic or output weights beside it raise an input error.
Inspecting an existing ndarray normally preserves its storage. Converting a Python sequence can allocate during inspection.
Boolean arrays retain the documented numeric-array contract. Boolean/complex scalar controls and complex arrays remain invalid.

The matrix must be symmetric, positive semidefinite, and nonzero after filtering and per-fold selection.
The actual model/provider owns positive-semidefinite and numerical fitting validation.
Native linear generalized least squares performs those checks and preserves its last successful state on failure.
Unsupported native models reject generalized fitting explicitly. No ordinary fit substitutes for unsupported matrix fitting.

`CallbackSurrogate(..., generalized_fit=...)` and `estimator_surrogate(..., generalized_fit=...)` opt into an explicit provider.
The hook is consumed only by native `TrainableModel::fit_generalized` dispatch inside the new validation routes.
No direct raw-row callback generalized-fit Python method is added.
Omitting the hook rejects matrix fitting before invoking the Python model factory.
The hook receives a reserved model and owned finite fold-local designs, responses, and the intact retained matrix.
The provider must validate positive semidefiniteness and nonzero weights, apply `rᵀWr`, and return `None` only after successful fitting.
A native linear backend is one suitable provider. No dummy fitting or duplicate positive-semidefinite algorithm validates callbacks.
Weak identity claims span native clones of one callback template and its shared internal estimator factory.
They reject live accepted or in-flight identities before prediction-attribute inspection or a second fit/provider call.
Identity checks do not invoke Python equality. No claim borrow spans Python execution.
Failure releases the reservation. Released, unretained identities can be reused if providers correctly replace or reset their state.
Independent adapters and external Python references have no global ownership certification.
Claims cannot prevent or roll back arbitrary factory, provider, or external alias side effects.
Original Python exception identity/tracebacks and creating-thread ownership remain intact.
Failure does not commit the new callback model. External callback side effects cannot be rolled back.

Matrix fits retain finite designs and responses but do not retain `W` in `TrainingData`.
Their `training_data.sample_weights` is `None`. Observation-vector fits retain their fitting vector.
Fitted fold/final models expose local `training_data.accepted_rows`, normally `0..N` after native validation prepares their inputs.
The cross-validation result's separate `accepted_rows` maps accepted observations back to raw input rows.
The selection result has no raw-row mapping field. This binding adds none.
No generalized append/update API is added and no matrix is automatically extended or reused during an ordinary update.
The existing direct native linear `Surrogate.fit_generalized` keeps its own raw-row filtering and validation path.

Returned `CrossValidationResult` and `ModelSelectionResult` contracts stay unchanged.
Optional native evidence remains `None`. Native fit counts include the final accepted-data fit and attempted candidate fits.
Custom loss uses complete accepted-order truth and prediction arrays. Truth/truth preflight runs before factories.
Custom loss owns its scoring formula; Boolean/complex/nonscalar/nonfinite scalar results are rejected.

```python
CallbackModelT = TypeVar("CallbackModelT", bound="SurrogateCallback")

GeneralizedSurrogateFit: TypeAlias = Callable[
    [CallbackModelT, FloatArray, FloatArray, FloatArray], None,
]
EstimatorGeneralizedFitAdapter: TypeAlias = Callable[
    [EstimatorT, FloatArray, FloatArray, FloatArray], None,
]

class CallbackSurrogate:
    """Transactional fresh Python model factory with explicit optional generalized fitting for native validation."""
    def __init__(self, factory: Callable[[], CallbackModelT], *, n_predictors: int | None = None,
                 generalized_fit: GeneralizedSurrogateFit[CallbackModelT] | None = None) -> None: ...
    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None = None) -> None: ...
    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None = None) -> None: ...
    def predict(self, samples: ArrayLike, *, latent: bool = False, outputs: list[int] | None = None) -> Prediction: ...
    @property
    def training_data(self) -> TrainingData | None: ...
    @property
    def n_predictors(self) -> int | None: ...

def estimator_surrogate(
    factory: EstimatorFactory[EstimatorT], *, fit: EstimatorFitAdapter[EstimatorT],
    predict: EstimatorPredictionAdapter[EstimatorT], n_predictors: int | None = None,
    generalized_fit: EstimatorGeneralizedFitAdapter[EstimatorT] | None = None,
) -> CallbackSurrogate: ...
```

Other types above are existing contract types. Returned result schemas stay unchanged.

The native API is exported from `designopt-surrogate/src/validation.rs` and `protocol.rs`.
