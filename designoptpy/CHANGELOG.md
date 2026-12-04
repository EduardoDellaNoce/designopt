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
- `designoptpy.point` exports the callback types `LineSearch`, `GradientFunction`,
  `HessianFunction`, and `ConjugacyCoefficientFunction`.

## 0.1.0 - 2026-11-30

First release.
