# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

- `numdiff.hessian` accepts `step_size=None`. It infers the step from the second-derivative weights, `epsilon**(1/4)` for the default stencil. The inference previously used first-derivative weights and was undocumented.
- `ContinuousVariableMapping` is frozen. Its normalized node arrays are read-only copies, so a later edit of a caller array or a field assignment cannot change a validated mapping.
- Tightened validation: a wrong option type raises `TypeError` and a wrong value `ValueError`. This changes the error type for non-Boolean switches and non-integer counts of `HitAndRunOptions`, `full_factorial_sample(condensed=...)`, `LatinHypercubeBackendOptions(strength=...)`, the two switches of `integrate_runge_kutta`, `derivative_with_low_pass_filter(startup_polynomial_degree=...)`, and `ConsoleLogging(severity_log_level=...)`. A Boolean is rejected where these expect a number. `ConsoleLogging(True)` and `startup_polynomial_degree=True` were accepted before. NumPy integer scalars are now accepted for these integers.
- `as_integer_array` rejects `timedelta64` data, so `is_valid_component_index` reports a duration group instead of raising `TypeError`.
- Tightened validation: `score_good_options` or `score_bad_options` given with a built-in or default scorer raise `ValueError`. They were silently ignored before.

## 0.1.0 - 2026-11-30

First release.
