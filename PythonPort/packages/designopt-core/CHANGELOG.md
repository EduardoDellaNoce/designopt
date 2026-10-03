# Changelog

## Unreleased

- Add reusable deficit conversion/scoring policies and public recursive value
  snapshots; immutable array records compare exact values and preserve read-only
  snapshots through serialization, with explicit opaque metadata ownership.
- Validate mapping response rows and preserve shaped empty channels, provide a
  functional-design consumer protocol, and require an explicit output schema for
  empty per-row callable evaluation. Harden extreme-bound box/deficit arithmetic
  and reject active RunArchive reentry with complete owned-resource cleanup.
- Budget owned gradient/Hessian allocations, expose optional derivative traces
  and DerivativePolicy, preserve shaped empty and zero-dimensional derivatives,
  and diagnose unrepresentable perturbations and nonfinite distance results.
  Validate empty hit-and-run configuration before returning and snapshot its
  options. Move grid evaluation into core.grid with one callback role/options
  contract while retaining the geometry facade's public grid imports.
- Add staged file export rollback, bounded geometry and palette resolution,
  and corrected Paul Tol nightfall and iridescent intermediate colors.
- Preflight actual workbook XML extents and cached formulas before loading,
  enforce archive and worksheet limits, and retain missing numeric values while
  rejecting complex model inputs. Expose reusable archive validation helpers.

- Restore independent distribution with the current implementation and tests.

- Established `designopt.core` as the shared, independently installable foundation package.
- Published the shared array aliases and coercion helpers as `designopt.core.arrays`.
