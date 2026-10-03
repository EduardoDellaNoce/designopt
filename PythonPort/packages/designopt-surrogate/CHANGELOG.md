# Changelog

## Unreleased

- Validate real numeric inputs and prediction dimensions across native models, estimator wrappers, classifier retries, and uncertainty scans.
  Support empty wrapper predictions with known output width. Preserve uncertainty metadata.
- Use the largest observed-error score as the uncertainty envelope with frozen conversion and scoring policies.
  Preserve small representable Gaussian tail probabilities.
- Default high-level point-model candidate pools to 1000 designs.
  Filter known Bayesian candidates before selection. Report acquisition optimizer convergence separately from candidate usefulness.
- Add operation-wide learning work and retention limits. Retain effective options and actual final checkpoints.
  Support streamed records and check initial or resumed training sizes before allocation.
- Support aligned estimator fitting metadata and independent cross-validation training and diagnostic weights.
  Add configurable native Gaussian process selection and cascade optimizer controls.
  Move shared snapshot, input-validation, and plotting-geometry behavior into focused modules.
- Restore the independently installable distribution with its current implementation and tests.
- Add `designopt.surrogate` as the independently installable surrogate-model package.
- Limit package-root exports to entry points, options, and results.
  Import protocols and iteration records from their defining submodules.
