# Surrogates application programming interface (API)

## Surrogates

A surrogate approximates a system response from training data.
The API exposes fitted predictions and training controls through shared method interfaces.
A protocol names methods and attributes a model must provide.
Structural typing accepts models whose interfaces match, without requiring inheritance from a particular model class.
A re-export makes the same definition available from another module.

::: designopt.surrogate
    options:
      show_root_heading: true
      members_order: source

The polynomial module owns basis construction.
`designopt.surrogate.models` re-exports it for compatibility:

::: designopt.surrogate.polynomial_models
    options:
      show_root_heading: true
      members_order: source

::: designopt.surrogate.active_learning
    options:
      show_root_heading: true
      members_order: source
      members:
        - AcquisitionFunction
        - ActiveLearningIteration
        - BayesianUncertaintyIteration
        - SamplingFunction
        - UncertaintyOptimizer

::: designopt.surrogate.learning_boundaries.BoxSamplingFunction

::: designopt.surrogate.classification
    options:
      show_root_heading: true
      members_order: source
      members:
        - ClassificationModel
        - ClassificationTrainer
        - SvmActiveLearningIteration

::: designopt.surrogate.classifier_plotting
    options:
      show_root_heading: true
      members_order: source
      members:
        - DecisionClassifier

::: designopt.surrogate.models
    options:
      show_root_heading: true
      members_order: source
      members:
        - NonlinearModelFunction

::: designopt.surrogate.sampling
    options:
      show_root_heading: true
      members_order: source
      members:
        - DirectionSamplingFunction
        - InitialPointSelector
        - InternalAcquisitionOptimizer

::: designopt.surrogate.top_down
    options:
      show_root_heading: true
      members_order: source
      members:
        - CandidateOptimizer
        - CandidateSampler
        - CandidateStrategy
        - DirectionSampler
        - RegionalSamplingFunction
        - TopDownIteration

::: designopt.surrogate.validation
    options:
      show_root_heading: true
      members_order: source
      members:
        - UncertaintyValidationIteration

## Model capability protocols

::: designopt.surrogate.model_protocols.PredictionModel

::: designopt.surrogate.model_protocols.TrainableModel

::: designopt.surrogate.model_protocols.UpdatingModel

::: designopt.surrogate.model_protocols.RetainedPredictionModel
