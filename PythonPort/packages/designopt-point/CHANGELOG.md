# Changelog

## Unreleased

- Organize optimizers into individual `methods` modules with their own options,
  iteration records, mathematical overviews, and runnable examples. Remove old
  forwarding modules and update workspace imports, examples, and API references.
- Use descriptive result fields (`point`, `objective_value`, `initial_point`,
  `initial_objective_value`) and require `starting_point` in gradient records.
  Name conjugate-gradient coefficients and Armijo controls by their roles.
  Numerical defaults are unchanged.
- Record starting coordinates in gradient histories, explicit conjugate-gradient
  restarts, and BFGS update/reset decisions, including sparse histories.
- Clarify history timing, objective semantics, and the implemented Newton,
  differential-evolution, simplex, and active-set variants.

- Restore independent distribution with the current implementation and tests.

- Established `designopt.point` as the independently installable point-optimization package.
- Split `designopt.point.plotting` into per-domain submodules and narrowed the package root to entry points, options, and results.
