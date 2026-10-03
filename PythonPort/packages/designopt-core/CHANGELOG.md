# Changelog

## Unreleased

- Add reusable deficit-conversion and scoring policies and public recursive value snapshots.
  Immutable array records prevent ordinary stored-value changes and compare exact values.
  They remain read-only after serialization, which saves objects as bytes, and restoration.
  Opaque metadata is retained without inspection or copying. Equality requires the same metadata object.
- Require one mapping response row per design and preserve the declared shapes of empty channels.
  Add an interface for consumers of functional designs.
  Require declared output dimensions when an empty batch uses per-row callback evaluation.
  Stabilize box and deficit arithmetic for extreme finite bounds.
  Reject entry into an already active `RunArchive` and release its logging resources after exit.
- Limit known gradient and Hessian allocations through resource policies.
  Expose optional derivative evaluation records and `DerivativePolicy`.
  Preserve declared shapes for empty batches and designs with zero dimensions.
  Diagnose unrepresentable perturbations and non-finite distances.
  Validate hit-and-run settings for empty batches and store independent option snapshots.
  Move grid evaluation to `core.grid` with an explicit supplied-function role and dictionary-like option mapping.
  Keep the public grid imports available through the geometry interface.
- Add file export through temporary files, with restoration after handled failures.
  Bound geometry and color-palette resolution.
  Correct intermediate colors in Paul Tol's nightfall and iridescent palettes.
- Before workbook loading, check actual Extensible Markup Language (XML) cell extents and cached formula results.
  Enforce archive and worksheet limits. Preserve missing numeric values and reject complex model inputs.
  Expose reusable archive validators.
- Restore the independent distribution with the current implementation and tests.
- Establish `designopt.core` as the shared foundation package that can be installed independently.
- Publish the shared array aliases and conversion validators through `designopt.core.arrays`.
