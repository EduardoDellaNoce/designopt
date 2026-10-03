# Changelog

## Unreleased

- Validate real numeric inputs and prediction row/output alignment across native
  models, estimator wrappers, classifier retries and uncertainty scans; support
  known-width empty wrapper predictions and preserve uncertainty metadata.
- Use a conservative observed-error uncertainty envelope with frozen shared
  conversion/scoring policies, and retain representable Gaussian tail mass.
- Default high-level point-model pools to 1000 candidates; select Bayesian
  candidates after novelty filtering and expose acquisition convergence evidence.
- Add operation-wide learning work/retention controls, effective options,
  streaming trace mode and actual final sparse checkpoints; preflight
  initialization and resumed training sizes.
- Support aligned estimator fitting metadata, independent cross-validation
  training/reporting weights, configurable native GP selection and cascade
  optimizer controls. Extract shared snapshot, boundary and plotting geometry
  contracts into focused modules.

- Restore independent distribution with the current implementation and tests.

- Established `designopt.surrogate` as the independently installable surrogate-model package.
- Narrowed the package root to entry points, options, and results; protocols and iteration records import from their submodules.
