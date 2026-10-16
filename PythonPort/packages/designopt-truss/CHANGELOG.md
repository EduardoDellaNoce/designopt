# Changelog

## Unreleased

- Behavior change: `designopt-truss` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  Matplotlib before 3.11 cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`.
- The README now shows how to use an application model as a mapping, with `truss_performance_names` and a checked
  two-bar example. This material was in the removed `docs/api/truss.md`.
- The tube evaluators compute tube area, second moment of area, Euler load, mass, and the thickness deficit
  for all designs in one array operation. Each design keeps one equilibrium solve. Results are bit-identical.
  Run time is unchanged within measurement noise, because the equilibrium solve takes about 93% of it
  (1,000 two-bar designs: 2.11 s before and 2.13 s after, medians of seven paired runs).
- Behavior change: the supported numeric domain is ordinary engineering magnitudes in double precision.
  The formulas use their plain form. The binary-exponent rescue for products outside the double-precision range is removed.
  Such inputs now raise `ValueError` that names the quantity. In-domain results are unchanged (relative difference at most 2e-15).
- Behavior change: remove `TrussWorkPolicy`, every `work_policy` parameter, and the memory estimates.
  `TrussBarEvaluation` no longer has `work_policy` or `owned_memory_estimate_bytes`.
  Material wrappers evaluate the full batch at once instead of in chunks of 256 designs.
- Behavior change: remove `PreparedTrussApplication.evaluate`. Pass the record as `prepared=` to the tube evaluators.
- The three tube evaluators share one evaluation routine instead of forwarding through each other.
- Continuous-bar profiles use `scipy.interpolate.PchipInterpolator` instead of a hand-written interpolator, vectorized over designs.
  Results agree with the previous interpolator within 1e-15 relative.
- Behavior change: truss plots validate inputs and build their collections before drawing, instead of removing
  drawn objects after a failure. Invalid inputs and options still leave the caller's axes unchanged.
  An error raised by Matplotlib during drawing can now leave partly drawn objects. Rendered plots are unchanged.

- Document movable-coordinate ordering and ideal pinned Euler buckling assumptions and units.
  Clarify that the force-scale test keeps stiffness fixed.

- Explain compliance quadrature resolution and its work-accuracy tradeoff. State the large-system condition-estimate lower bound.
  Reuse the existing truss property-validation policy. Preserve mechanics, validation boundaries, and scientific defaults.
- Add a one-bar learning path and clarify physical reference fixtures and stable connectivity diagnostics.

- Explain profile integration, prepared geometry, failure diagnostics, and plotting ownership in practical help sections.
  Correct the profile guide. Test restored contexts through physical results and restore random and figure state after failure.

- Integrate reciprocal material profiles in a scaled coordinate.
  Validate fixed material properties even when the requested design batch is empty.
- Normalize condition estimates while retaining mechanism diagnostics and physical scale.
  Reject nonfinite deformed coordinates before creating plot artists. Preserve caller-owned axes.
- Explain material units, taper integration, and signed engineering outputs with analytic behavior tests.

- Restore the independently installable distribution with its current implementation and tests.

- Add `designopt.truss` and move reusable example truss models into the package.
