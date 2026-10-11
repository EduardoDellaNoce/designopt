# Surrogates application programming interface (API)

Read the [`designopt.surrogate` reference](modules/designopt/surrogate.md) for signatures and source docstrings.
Use the [source module index](modules/index.md) to find individual implementation modules.
The sections below explain domain behavior and its mechanisms.

## Surrogates

A surrogate approximates a system response from training data.
The API exposes fitted predictions and training controls through shared method interfaces.
A protocol names methods and attributes a model must provide.
Structural typing accepts models whose interfaces match, without requiring inheritance from a particular model class.
A re-export makes the same definition available from another module.

Importing `designopt.surrogate` alone does not load every model or plotting module.
Requesting a public export loads the module that defines it.
This deferred importing is lazy loading.
Schema and protocol imports therefore avoid unrelated plotting imports.
Required dependencies remain required.
An unavailable dependency can raise an import error when its owning export is first requested.

The polynomial module owns basis construction.
`designopt.surrogate.models` re-exports it for compatibility.

## Model capability protocols

Prediction, training, and incremental updating are separate capabilities.
A caller requests only the capabilities its workflow needs.
This permits model implementations with different training and retention mechanisms.
See the [surrogate guide](../surrogates.md) for model selection and active-learning behavior.

## Learning result records

Each training route returns accepted training data and route-specific work evidence.
Its final model can be unavailable when no model was fitted.
Iteration history follows the requested retention policy.
Disabled history retention does not remove the result's work counters or stopping evidence.

| Training route | Result record | Detailed reference |
| --- | --- | --- |
| `train_active` | `ActiveLearningResult` | [Active learning](modules/designopt/surrogate/active_learning.md) |
| `train_bayesian_uncertainty` | `BayesianUncertaintyResult` | [Bayesian uncertainty learning](modules/designopt/surrogate/active_learning.md) |
| `train_top_down` and its learning wrappers | `TopDownActiveLearningResult` | [Top-down learning](modules/designopt/surrogate/top_down.md) |

Retained iterations describe completed learning rounds.
Result-level counters describe actual work independently of which rounds were saved.
This distinction keeps a short history from appearing to be a short computation.
Use each record's field documentation to interpret unavailable values and route-specific channels.
