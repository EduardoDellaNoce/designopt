# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

- `hartman3` uses the published weight 35 in row 4, column 3 (was 36). Its minimum is now -3.86278.
  Registered benchmark results that use Hartman (3D) change.
- `michalewicz` rejects a `steepness` that is not a finite real scalar, or whose double is not finite.
  `perm0db` and `permdb` reject a complex `beta`.
- `backtracking_search` raises TypeError for a bool `maximum_step` or `directional_derivative`,
  as `golden_section_search` does for `maximum_step`.
- `optimization_quadratic_programming` and `solve_quadratic_program` raise TypeError for an
  `options` value that is not `ActiveSetOptions` or None, before any callback runs.
- `mma_subproblem` rejects a NaN or infinite asymptote with ValueError.
- `simplex` returns NUMERICAL_ERROR when an artificial-basis cleanup pivot fails, instead of
  raising FloatingPointError.
- `solver_status` always keeps the termination of the solver loop. A fresh final Bayesian
  observation and the final Pareto archive check no longer copy FINAL_FEASIBILITY_FAILED,
  FINAL_OBJECTIVE_THRESHOLD_FAILED, OBJECTIVE_THRESHOLD, or INFEASIBLE into it.
- `StationarityOptions` has no `verify` field. Set `stationarity=None` in the solver options
  (SLP, SQP, MMA, penalty and barrier, `ScipyMinimizeOptions`, `FeasibleStartOptions`) to skip
  the final stationarity check.
- `SqpOptions` rejects `initial_inequality_multipliers` and `initial_equality_multipliers` with
  `use_bfgs=True` or `use_lagrangian_quadratic_formulation=False`, which never read them.
- `ActiveSetOptions.save_tableau` and `print_tableau` are renamed `retain_history` and
  `print_progress`.
- `BayesianIteration.acquisition_uncertainty_kind` is typed `Literal["latent"] | None`, the
  values that the solver reports.
- `BenchmarkDefinition.compensation_is_a_space` is renamed `a_space_mask`.
- `designoptpy.point` exports the callback types `LineSearch`, `GradientFunction`,
  `HessianFunction`, and `ConjugacyCoefficientFunction`.
- `solve` calls the solver of a `SolverSpec` without an options type as `function(problem)` when
  no options value is supplied, in direct, workflow, and refinement calls. Such a solver needs no
  `options` parameter.
- `ComponentSsoOptions(use_padding=False)` draws no padding supplement up to `minimum_padding`.
- `CompensationEvaluator` raises ValueError when `a_space_distance_metric` returns a NaN,
  infinite, or negative distance.
- An `AnalyticalRegion` without a score function or a box check scores every row `-inf`.
- `ConvexHullRegion.expanded` keeps the subclass and `keep_only_defining_evidence`.
- `corner_cut_candidates` rejects a `slack` outside [0, 1] with ValueError.
- In the cut ranking of component trimming, `"NumberInsideNotExclude"` counts the rows inside the
  product, as in the pass chooser. The new `"NumberNotExclude"` counts them per component. The
  default ranking is unchanged.
- `estimate_solution_space_purity` renames `adaptive_batch_size` to `need_sized_proposals`.
- `StoredProjectionEvaluation` has no `performance_measure`, `physical_feasibility_measure`, or
  `samples_are_projected` properties.
- `restricted_assignment_schemes` returns the empty partition for zero variants.
- Box SSO computes `geometry_change` only for an exploration batch that can converge, unless
  `save_geometry_change` is True. The record field is None more often.
- `find_common_design` checks `known_designs` before it returns for disjoint region bounds.
- `random_compatible_groups` returns the accepted groups with the new stop reason
  `"sampling-exhausted"` when the sampler finds no new group, instead of raising RuntimeError.
- `CommonalityValidationResult.stop_reason` is typed `Literal["completed", "evaluation-budget"]`.

## 0.1.0 - 2026-11-30

First release.
