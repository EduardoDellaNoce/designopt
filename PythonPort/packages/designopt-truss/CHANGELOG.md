# Changelog

## Unreleased

First-release summary. No version of `designopt-truss` has been released yet.
This distribution provides truss analysis, plotting, and parametric design models. Import it through `designopt.truss`.

- Linear truss analysis: `analyze_truss` solves small-displacement, linear axial-elastic equilibrium with the direct-stiffness method.
  It returns nodal displacements, support reactions, tension-positive bar axial forces, strain, and stress.
  `truss_stress` and `truss_strain` compute the stress quotient and the geometric strain separately.
- Rigidity and accuracy checks: `prepare_truss_geometry` tests the supports with a pivoted QR rank test of the compatibility matrix.
  The solver uses an equilibrated sparse LU factorization, one step of iterative refinement,
  and two componentwise backward-error checks against `1e-8`.
  A mechanism or unresolved rigidity raises `TrussDesignRejectedError`. A condition estimate above `1e12` gives a warning.
- Prepared geometry: pass a `TrussGeometry` to `analyze_truss` to reuse lengths, directions, and assembly indices when materials or loads change.
- Parametric application models: `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material`,
  and `evaluate_movable_node_truss` return a `designopt.core.mapping.MappingResult`
  with performance and physical feasibility groups.
  `two_bar_definition` and `truss_performance_names` define a two-bar case and the names of its output columns.
- Row-level rejection signals: a design that the model cannot evaluate gets `+inf` performance and a `+inf` structural-rejection deficit.
  The other rows of the batch remain usable.
- Plotting on caller axes: `plot_truss_deformation` and `plot_truss_element_response` in `designopt.truss.plotting`.
- Requirements: Python 3.12 to 3.14, `designopt-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
  The distribution has no optional extras.
- Limits: the supported numeric domain is ordinary engineering magnitudes in double precision.
  A response that is not finite raises `ValueError`. The dense rigidity check of a block with `m` bars and `n` free coordinates costs `O(m n**2)` operations.

The [README](README.md) states the mechanical model, the result signals, and the supported numeric domain.
