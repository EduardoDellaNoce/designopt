# Changelog

## Unreleased

- Default public point GP uncertainty to response, name latent acquisition
  uncertainty, and retain explicit Bayesian DOE/pre-step evidence under sparse
  histories. Validate genetic extension outputs and accepted line multipliers;
  preserve penalty/Pareto stop reasons and structured QP infeasibility.
- Keep scoped numerical derivative providers and final stationarity settings
  consistent. Recover physical-domain coefficients in original coordinates with
  chunked probes and preallocation limits. Own nested plotting configuration,
  preserve missing derivative evidence, and guard plotting/animation resources.
  Renderer fixtures now use literal public traces with selected solver integration.

- Validate empty constraint matrices without losing declared channels; preserve
  each composed source's feasibility tolerance and reject missing objective
  columns. Logging retains the same real-valued callback contract, and mapped
  performance workflows keep inactive physical-deficit evidence while supplying
  finite satisfied solver residuals.
- Keep affine constraints in LP/QP result problems. Recover callback coefficients
  within declared bounds, retain fixed coordinates, and count recovery and
  independent validation work. Separate HiGHS backend options from native simplex.
- Add optional complete-run callback row caps with structured budget termination
  and captured incumbent evidence, scoped seeded feasible-start recovery,
  accurate SciPy derivative counts, and lazy immutable solver specifications.
  Reject unsupported SciPy differential-evolution worker/vectorized modes before
  evaluating models. Array-bearing value records use explicit exact equality.
- Require positive violation-normalization divisors and ordered output targets,
  and document inverse penalty-factor scaling and single-column scalarizer behavior.

- Add native trust-region Newton, projected limited-memory BFGS, Nelder–Mead,
  CMA-ES, augmented Lagrangian, Gauss–Newton, and Levenberg–Marquardt methods.
  Each owns its options and decision history, with executable explanations and
  analytic numerical tests. Least-squares methods use an explicit residual
  problem contract; solver dispatch validates the problem family.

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
