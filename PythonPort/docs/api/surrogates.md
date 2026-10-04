# Surrogates application programming interface (API)

Read the [generated module reference](../api.md) for signatures and source docstrings.
The sections below explain domain behavior and its mechanisms.

## Surrogates

A surrogate approximates a system response from training data.
The API exposes fitted predictions and training controls through shared method interfaces.
A protocol names methods and attributes a model must provide.
Structural typing accepts models whose interfaces match, without requiring inheritance from a particular model class.
A re-export makes the same definition available from another module.

The polynomial module owns basis construction.
`designopt.surrogate.models` re-exports it for compatibility.

## Model capability protocols

Prediction, training, and incremental updating are separate capabilities.
A caller requests only the capabilities its workflow needs.
This permits model implementations with different training and retention mechanisms.
See the [surrogate guide](../surrogates.md) for model selection and active-learning behavior.
