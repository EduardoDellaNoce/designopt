# Changelog

This file covers every DesignOptRs product: the Rust crates, the `designoptrs` Python package, the Julia wrapper, and the C++ interface.

## Unreleased

- `StencilStepSize::Automatic` infers a Hessian step from the second-derivative weights, `eps^(1/4)` for the default stencil, instead of the first-derivative weights. Automatic Hessian steps are larger and more accurate.
- `TrussResult::conditioning_estimate` is renamed `condition_number` (the Python key too), because the default exact method gives the condition number itself. `condition_method` still tells exact values from lower bounds.
- `TrussResult::condition_number` is an `Option<f64>`: `None` when the unscaled condition number leaves the `f64` range, where it was infinite. `conditioning_warning` stays true in that case.
- Tightened validation: `StencilDifferentiationPlan::from_group_values` requires a plan with `base_value`, because its group index selects a known base row. Without `base_value`, it returns `InvalidInput`; use `from_function_values`. Before, it ignored the group.
- `MappingResult::into_response` returns `(MappingResponse, Option<M>)` instead of a `Result`, because construction already excludes every failure.
- `CsvOptions` has no `rectangular` field. `read_csv` and `write_csv` take `rectangular` as an argument (a keyword in Python), because the numerical CSV functions always require a rectangular table. `read_numeric_csv` now reports a ragged table with its rectangular-table error, and the Python `options` of the numerical functions reject a `rectangular` key.
- Tightened validation: `workbook_model_data` and `read_workbook_model_data` return `InvalidInput` for a nonempty `quantity_columns` with a two-sheet workbook. The selection was checked only for duplicates and then ignored before.
- The fixed-coordinate bar-property evaluators report that every node coordinate must be finite for a definition with NaN movable coordinates, instead of a model message that suggested NaN placeholders were allowed.

## 0.1.0 - 2026-11-30

First release.
