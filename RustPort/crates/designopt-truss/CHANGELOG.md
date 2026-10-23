# Changelog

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
