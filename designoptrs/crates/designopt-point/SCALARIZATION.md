# Native target-aware objective scalarization

The `designopt_point::scalarization` module reduces vector responses to scalar objective rows.
Its public types and functions are also exported from the crate root.

## API

`src/scalarization.rs` uses `ndarray` 0.17 and `designopt_core::{Result, DesignOptError}`.
All public matrix arguments use `ArrayView2<'_, f64>`, with samples in rows and objectives in columns.
Every input entry must be finite. Every function requires at least one objective column.
Zero-row positive-width batches return aligned empty results after option validation.
The zero-column rule is deliberate. Python's linear/quadratic `(0,0)` special case is not retained.

- `ScalarizationOptions`: public optional owned `Array1<f64>` fields `weights`, `normalization`, `nominal`, `lower`, and `upper`.
- `ScalarizationOptions::validate() -> Result<()>`: validate values and broadcast-compatible paired targets.
- `objective_base_terms(values, Option<&ScalarizationOptions>) -> Result<ObjectiveBaseTerms>`: all four weighted families.
- `select_objective_terms(values, Option<&ScalarizationOptions>) -> Result<Array2<f64>>`: one selected weighted term per entry.
- `scalarize_linear`, `scalarize_quadratic`, `scalarize_worst_case`: each takes values and optional options, then returns `Result<Array1<f64>>`.
- `scalarize(values, options, Aggregation, retain_terms: bool) -> Result<ScalarizationResult>`: scalar rows and optional selected-term diagnostics.
- `Aggregation::{Linear, Quadratic, WorstCase}` selects the formula.
- `ScalarizationResult` contains `values` and `selected_terms: Option<Array2<f64>>`.
- `ObjectiveBaseTerms` contains `raw`, `nominal`, `lower`, and `upper` matrices, and the term-definition masks
  `has_nominal`, `has_lower`, and `has_upper` (`Array1<bool>`, one entry per objective column), as DesignOptPy
  `ObjectiveBaseTerms` does.

## Selection and formulas

An option vector has length one or the objective width. Length one broadcasts across outputs.
Defaults are unit weights and omitted targets. Finite weights can be negative or zero.
Normalization divisors must be positive and finite. They affect only limit violations.
Nominal targets allow finite values and NaN. Lower limits also allow negative infinity.
Upper limits also allow positive infinity. NaN omits that target; infinity retains zero-limit selection.
Every finite paired lower and upper limit must be ordered.

For each response, first inspect configured targets, before performing term arithmetic.
If either limit exists, select its weighted positive violation divided by its normalization.
Add both violations when both limits exist. This replaces nominal deviation and raw output.
Otherwise select weighted absolute nominal deviation, or the weighted raw value when nominal is absent.
Zero weights produce legitimate zero selected terms, even when an unweighted deviation would overflow.
An omitted divisor uses the first positive finite value among width, absolute upper, absolute lower,
absolute nominal, and one, in that order.

A *term-definition mask* marks, per objective column, whether a target is defined (not NaN):
`has_nominal`, `has_lower`, and `has_upper` of `ObjectiveBaseTerms`. The masks are the selection rule above,
stated as data: raw where no mask is set, nominal where only `has_nominal` is set, and the limit terms where
`has_lower` or `has_upper` is set. A mask depends only on the options, so it also exists for a zero-row batch.
A NaN target means "undefined", not an observed value. A returned term of a defined target is finite, because an
overflowing term returns `Numerical` (see below).

Linear aggregation sums signed terms. Quadratic aggregation squares the weighted terms before summation.
Worst-case aggregation takes their signed maximum. It does not use absolute magnitudes.
These pure transformations do not certify feasibility or an optimum. Output targets are not design bounds.

## Numerical domain and errors

Every selected subtraction, multiplication, division, square, and running sum must fit finite `f64` arithmetic.
Unsupported intermediate ranges return `DesignOptError::Numerical`, even if algebraic rescaling could recover a finite result.
This is conservative and explicit. No NaN or infinity becomes a scalar score.
Invalid shape, width, target, weight, or divisor data returns `DesignOptError::InvalidInput`.
Resolved small variations are retained without an arbitrary zero threshold.

`objective_base_terms` requests every family and requires every present calculated family to fit this domain.
Missing family entries contain NaN omission markers. Outward infinite limits produce zero violations.
Scalarizers calculate only the configured selected families. Overflow in an unused raw or nominal family cannot alter selection.
Optional selected-term diagnostics do not change numerical acceptance or scores.

## Local qualification

Use the installed compiler and the toolchain environment from `../../PORTING.md`.
Run `cargo test --offline --manifest-path designoptrs/Cargo.toml -p designopt-point --test scalarization_behavior` from the repository root.
`--offline` prevents network access, so the Cargo cache must already hold every dependency.
Keep behavior, static, and documentation results separate.
Put each kind in a new folder below the ignored `.artifacts` directory, named `YYYY-MM-DD<-HH-MM-SS>_descriptive-name`.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
