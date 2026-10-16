# Changelog

## Unreleased

- Behavior change: Remove `ResourceBudgetPolicy` governance from numerical and plotting functions.
  These functions do not read untrusted input. File readers keep their limits.
  Remove the `resource_policy` parameter and the policy caps that it enforced.
  `compute_design_space_grid_value`, `gradient`, and `hessian` lose the evaluation and memory-estimate caps.
  `integrate_runge_kutta`, `select_max_distance`, `sort_min_distance`, and `grow_positive_label_region`
  lose the sample, evaluation, and memory-estimate caps.
  `random_sample`, `latin_hypercube_sample`, `full_factorial_sample`, and `point_hit_and_run_sample`
  lose the sample, evaluation, and memory-estimate caps.
  `ContinuousVariableMapping.from_design_spaces`, `prepare_distance_metric`, `colormap_viridis`, and `colormap_cmocean`
  lose the sample and memory-estimate caps.
  `plot_circle_2d`, `plot_ellipse_2d`, `plot_ellipsoid_3d`, and `plot_sphere_3d` lose the sample and memory-estimate caps.
  `save_gif_video_3d_azimuth_rotation` loses the memory-estimate cap for GIF frames.
  The default caps were 2,000,000 samples, 2,000,000 evaluations, and a 512 MiB memory estimate.
  These functions no longer raise `OverflowError` for these caps. Callers must not pass `resource_policy`.
  Method budgets stay, such as `max_iterations`, `n_initial_points`, `number_points`, and `maximum_frame_count`.
  Nearest-distance blocks use a fixed size of 1,024 rows. Block size does not change the distances.
  Results for inputs that were accepted before are unchanged.
- Explain local shell proposals, inferred derivative-step error balance, and failed figure-export window behavior.
  Preserve sampling, derivative, and export defaults.
- Supply workbook loaders for controlled lifecycle checks. Keep default loading and archive admission unchanged.
  Explain numerical test expectations and use explicit tolerances for copied floating-point evidence.

- Explain sign-dependent deficit weights, ray-transition assumptions, growth-distance norms, and linear-constraint scores.
  Correct the functional-design factory help. Document packaged palette inputs and remove its unused private file reader.
- Check workbook conversion and failed archive batches with controlled files. Keep lifecycle, ownership, and serialization checks.

- Explain numerical, mapping, sampling, input, and plotting contracts through their implemented behavior and mathematical assumptions.
  Preserve extension hooks and scientific defaults. Test observable values and ownership with failure-safe resource cleanup.

- Preserve declared configuration value types and report unknown instance state as unverifiable.
  Keep saved evidence independent of live model references.
- Stabilize finite differences, singleton grid spacing, and retained integration work on extreme finite values.
  Validate ellipsoid rotations before constructing geometry. Preserve supplied finite-difference coefficients.
- Limit workbook shared strings and inline text before materialization. Preserve positive integer color widths without overflowing powers.
  Export default Motion JPEG 2000 animations with the intended container format and codec.
- Count known extraction storage before surrogate boundary work. Keep bounded plotting choices explicit.
  Replace incidental formatting assertions with observable numerical and ownership checks.

- Add reusable deficit-conversion and scoring policies and public recursive value snapshots.
  Immutable array records prevent ordinary stored-value changes and compare exact values.
  They remain read-only after serialization, which saves objects as bytes, and restoration.
  Opaque metadata is retained without inspection or copying. Equality requires the same metadata object.
- Require one mapping response row per design and preserve the declared shapes of empty channels.
  Add an interface for consumers of functional designs.
  Require declared output dimensions when an empty batch uses per-row callback evaluation.
  Stabilize box and deficit arithmetic for extreme finite bounds.
  Reject entry into an already active `RunArchive` and release its logging resources after exit.
- Expose optional derivative evaluation records and `DerivativePolicy`.
  Preserve declared shapes for empty batches and designs with zero dimensions.
  Diagnose unrepresentable perturbations and non-finite distances.
  Validate hit-and-run settings for empty batches and store independent option snapshots.
  Move grid evaluation to `core.grid` with an explicit supplied-function role and dictionary-like option mapping.
  Keep the public grid imports available through the geometry interface.
- Add file export through temporary files, with restoration after handled failures.
  Correct intermediate colors in Paul Tol's nightfall and iridescent palettes.
- Before workbook loading, check actual Extensible Markup Language (XML) cell extents and cached formula results.
  Enforce archive and worksheet limits. Preserve missing numeric values and reject complex model inputs.
  Expose reusable archive validators.
- Restore the independent distribution with the current implementation and tests.
- Establish `designopt.core` as the shared foundation package that can be installed independently.
- Publish the shared array aliases and conversion validators through `designopt.core.arrays`.
