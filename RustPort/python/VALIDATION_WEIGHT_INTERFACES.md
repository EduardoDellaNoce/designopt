# Independent validation weights

The binding source supports independent fitting and diagnostic weights through native validation workflows.
Package registration, typed facade integration, and runtime qualification are separate coordinator steps.

`cross_validate_with_weights` and `select_model_with_weights` use independent fitting and diagnostic weights.
An omitted training weight selects unweighted fitting. An omitted diagnostic vector selects unweighted scoring.
Supplying either does not silently supply the other.
Observation training weights are finite nonnegative vectors with positive retained mass.
Quadratic training weights are square real matrices `W` for the objective `rᵀWr`.
The matrix is used directly. It is not inverted, replaced with its diagonal, or reduced to row weights.

Both vectors and matrix axes address raw input observations before paired finite-row filtering.
Native validation applies that row mask once. Every fold selects both matrix axes in its exact training-index order.
The final fit uses all accepted observations and the full accepted vector or principal matrix block.
Explicit validation plans still address accepted rows, including literal non-complement training sets.

The additive routes require legacy `sample_weights=None` and `fit_with_sample_weights=False`.
They reject ambiguous settings instead of choosing a precedence.
Native shape, finiteness, nonzero/symmetry, raw matrix-entry budget, fit-budget, and held-out diagnostic-mass checks precede factories.
Every held-out fold needs positive diagnostic mass when a diagnostic vector is supplied.
The binding checks matrix dimensions and the raw entry cap before its owned float64 matrix copy where possible.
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
Identity checks do not invoke Python equality. No ledger borrow spans Python execution.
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
Both the independent weight fit budget and the existing selection fit budget apply.

```python
class ValidationWeightOptions(TypedDict, total=False):
    """Independent raw-row fitting/scoring weights and positive native resource bounds."""
    training_weights: ArrayLike | None
    diagnostic_weights: ArrayLike | None
    maximum_matrix_entries: int
    maximum_model_fits: int

CallbackModelT = TypeVar("CallbackModelT", bound="SurrogateCallback")

GeneralizedSurrogateFit: TypeAlias = Callable[
    [CallbackModelT, FloatArray, FloatArray, FloatArray], None,
]
EstimatorGeneralizedFitAdapter: TypeAlias = Callable[
    [EstimatorT, FloatArray, FloatArray, FloatArray], None,
]

def cross_validate_with_weights(
    model: Surrogate | CallbackSurrogate, samples: ArrayLike, measures: ArrayLike, *,
    options: CrossValidationOptions | None = None,
    weights: ValidationWeightOptions | None = None,
) -> CrossValidationResult: ...

def select_model_with_weights(
    candidates: list[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *,
    options: ModelSelectionOptions | None = None, plan: ValidationPlan | None = None,
    loss: Callable[[FloatArray, FloatArray], float] | None = None,
    weights: ValidationWeightOptions | None = None,
) -> ModelSelectionResult: ...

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

Native defaults: `maximum_matrix_entries=1_000_000`, `maximum_model_fits=256`.
Other types above are existing contract types. Returned result schemas stay unchanged.

Shared release-note fragment: add independent validation training/diagnostic vectors, intact quadratic training matrices,
native preflight resource bounds, and explicit transactional generalized-fit providers for callback models and estimators.
Protect sibling validation clones and reentrant fitting with shared weak identity claims before provider execution.
Keep released models reusable and reject in-flight underlying estimator reuse through distinct callback wrappers.

## Binding integration

- `validation_weights.rs` contains both additive validation entry points and strict independent-weight options.
- `model_selection.rs` shares the existing plan/options helpers and native result converters.
- `surrogate.rs` and `callback_surrogate.rs` forward intact matrices through native generalized fitting.
- `callback_surrogate.rs` and `estimator_adapter.rs` provide optional internal generalized-fit hooks.
- No raw callback generalized-fit method, matrix inversion, positive-semidefinite algorithm, or generalized update is added.
- Coordinator registration, exports, typed contracts, shared release notes, and source checks remain coordinator-owned.

The native API is exported from `designopt-surrogate/src/validation.rs` and `protocol.rs`.
