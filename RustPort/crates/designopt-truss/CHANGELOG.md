# Changelog

## Unreleased

- Compute exact one-norm stiffness conditions before and after diagonal scaling at every free-system dimension.
  Reuse sparse Cholesky factors in blocks of at most 64 inverse columns.
  Reject scaled conditions above `1/f64::EPSILON`, even when zero loads give zero equilibrium residual.
  Keep geometry checks, sparse solving, refinement, and force-equilibrium gates unchanged.
  Complete condition evidence requires more solves than the former selected probes on large structures.
- Prepare the fixed Euler buckling numerator once per movable-node batch.
  Preserve multiplication order and check each Euler load only after an accepted structural solve.

### Parametric rejection and stable response reduction

- Reject finite nonpositive design geometry/material properties by row with positive-infinite physical and performance signals.
  Keep nonfinite design data and invalid fixed material parameters as call errors.
- Validate positive finite section area/inertia before unrelated row skipping.
  Preserve material callbacks for every row and responses for material-only violations.
- Scale force before stable norm and displacement reductions.
  Preserve zero-load output without requiring a representable raw load norm.

## 0.1.0 — 2026-10-22

- Add native sparse linear truss analysis in any positive spatial dimension.
- Preserve finite prescribed displacements and NaN free-coordinate markers.
- Add support reactions and tension-positive axial force, constitutive strain, and stress.
- Add geometric length-change strain and engineering stress helpers.
- Add sparse material-independent QR rigidity checks with independent-component rank tolerances.
- Add scaled sparse Cholesky, iterative refinement, and two equilibrium backward-error checks.
- Report stiffness conditioning with exact-small-system versus lower-bound estimate signals.
- Reuse immutable geometry while refreshing areas, moduli, loads, and prescribed support values per solve.
- Add tube-property, fixed-material, and movable-node parametric engineering evaluators.
- Preserve independent physical rejection signals for invalid geometry, mechanisms, and invalid tube walls.
- Add optional timing, numerical evidence, complete design responses, and rejection reasons.
- Add native two-bar and braced-bridge engineering examples and analytic qualification tests.
- Document sparse QR boundary differences from Python's pivoted dense rank check. Plotting remains outside this crate.
