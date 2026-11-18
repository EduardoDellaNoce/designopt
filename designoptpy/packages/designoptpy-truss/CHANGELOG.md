# Changelog

## Unreleased

First-release summary. No version of `designoptpy-truss` has been released yet.
This distribution provides truss analysis, plotting, and parametric design models. Import it through `designoptpy.truss`.

- **Breaking:** the distribution is `designoptpy-truss` and the import namespace is `designoptpy.truss`. Before, they were
  `designopt-truss` and `designopt.truss`. No alias keeps the old names.
- Linear truss analysis: `analyze_truss` solves small-displacement, linear axial-elastic equilibrium with the direct-stiffness method.
  It returns nodal displacements, support reactions, tension-positive bar axial forces, strain, and stress.
  `truss_stress` and `truss_strain` compute the stress quotient and the geometric strain separately.
- Rigidity and accuracy checks: `prepare_truss_geometry` tests the supports with a pivoted QR rank test of the compatibility matrix.
  The solver uses equilibrated dense Cholesky or sparse LU factorization, one step of iterative refinement,
  and two componentwise backward-error checks against `1e-8`.
  A mechanism or unresolved rigidity raises `TrussDesignRejectedError`. A condition number above `1e12` gives a warning.
- Exact condition diagnostics: every solve checks the scaled one-norm condition number against `1 / eps`.
  A larger value raises `TrussDesignRejectedError`, even when force balance has a small residual.
  `conditioning_estimate` now holds the exact unscaled one-norm condition number, up to rounding, at every system size.
  Blocked inverse-column solves replace the lower-bound estimate above 32 free coordinates and preserve global random state.
- Small free systems use dense Cholesky factorization: at most 100 free coordinates, or 250 in three dimensions.
  Larger systems retain sparse storage and use symmetric ordering with positive-pivot verification.
  Global assembly remains sparse to bound memory when many coordinates are prescribed.
  Displacements and forces can change at rounding level; all rigidity and equilibrium checks remain active.
- Prepared geometry: pass a `TrussGeometry` to `analyze_truss` to reuse lengths, directions, and assembly indices when materials or loads change.
- Movable-node batches compute the constant Euler-load numerator once and reuse each prepared geometry's bar lengths.
- Parametric application models: `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material`,
  and `evaluate_movable_node_truss` return a `designoptpy.core.mapping.MappingResult`
  with performance and physical feasibility groups.
  `two_bar_definition` and `truss_performance_names` define a two-bar case and the names of its output columns.
- Row-level rejection signals: a design that the model cannot evaluate gets `+inf` performance and a `+inf` structural-rejection deficit.
  The other rows of the batch remain usable.
- Plotting on caller axes: `plot_truss_deformation` and `plot_truss_element_response` in `designoptpy.truss.plotting`.
- Visible change: the truss plots use the color roles of `designoptpy.core.plotting.style`.
  With displacements, `plot_truss_deformation` draws the deformed truss as solid Tol blue lines and the undeformed truss as a
  light grey reference at half the area-scaled width, dashed for at most 60 elements and solid for denser trusses.
  Before, both were Tol blue at full width, solid and dotted. Without displacements, the truss stays solid Tol blue.
  Bar numbers are small grey text with a white outline. On two-dimensional axes with a deformed truss, they are drawn
  above the reference and below the deformed lines, so their outlines never cut the result.
- Visible change: `plot_truss_element_response` colors responses of both signs with the diverging `SIGNED_RESPONSE_CMAP`
  (blue, grey at zero, purple) on limits symmetric about zero. Negative elements with at least 10 % of the largest
  magnitude are dashed (new option `negative_linestyle`, default `"--"`; None turns it off), a second cue for the sign
  that survives grayscale printing. Responses of one sign use the sequential `SINGLE_SIGN_RESPONSE_CMAP`
  (pale to dark blue) on a scale from zero to the extreme response (new option `include_zero`, default True; False uses the
  observed extremes). Before, the default was viridis between the observed extremes, so zero had no fixed color and a pale
  element could still carry a large load. A `cmap`, `norm`, or `linestyles` option still replaces the default.
- Visible change: `plot_truss_element_response` draws its default endpoint markers as neutral dark grey joints; before, each
  marker had the response color of its element, so a shared node had the color of the element drawn last.
  Pass `markerfacecolor=None` for the former coloring. On two-dimensional axes, the default colorbar is a thin bar with the
  height of the axes box; before, it spanned the layout cell and was several times taller than a flat truss.
- New options of `plot_truss_element_response`: `colorbar_options` (keyword arguments for `Figure.colorbar`, such as `label`
  or `location`), and `show_values` with `value_options`, which write each signed response value at its element midpoint,
  on a rounded white box. All values of one plot share one rounding position, which gives the largest magnitude three
  significant digits; a value that rounds to zero has no sign. The text is a second cue for the sign that survives
  grayscale printing. On two-dimensional axes, a placement keyword in `colorbar_options` (such as `location`, `shrink`,
  or `pad`) selects Matplotlib's colorbar placement.
- `plot_truss_deformation` and `plot_truss_element_response` remove everything they added and restore the axes limits
  when a text or colorbar option fails after the elements are drawn, so the caller's axes stay unchanged.
  `plot_truss_element_response` raises `TypeError` for an unknown `colorbar_options` keyword before it draws anything.
  Limitation: a colorbar keyword value that Matplotlib rejects after it placed the colorbar can leave that layout change.
- Visible change: both truss plots draw endpoint markers of 4 points by default only for at most 60 elements
  (`DENSE_ELEMENT_COUNT`); denser trusses have no default markers. Before, every truss had markers of the axes default size.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
  The distribution has no optional extras.
- Limits: the supported numeric domain is ordinary engineering magnitudes in double precision.
  A response that is not finite raises `ValueError`. The dense rigidity check of a block with `m` bars and `n` free coordinates costs `O(m n**2)` operations.

The [README](README.md) states the mechanical model, the result signals, and the supported numeric domain.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- Add the option `condition_method` to `analyze_truss`, `evaluate_truss_bar_properties`,
  `evaluate_truss_bar_properties_fixed_material`, and `evaluate_movable_node_truss`.
  `"exact"` (the default) keeps the former behavior: one solve per free coordinate gives exact one-norm condition numbers.
  `"hager-higham-estimate"` estimates each inverse norm with Hager's method and Higham's refinements from at most 10 solves.
  Reason: with prepared geometry, the exact inverse norms dominate the analysis of a large truss.
  On braced lattices the estimate made one analysis about 9 times faster at 580 free coordinates and about 23 times faster at 1416.
  Tradeoff (solution quality): the estimate is a lower bound. Near the `1 / eps` rank limit it can accept a design that the
  exact method rejects, and it can omit the `1e12` conditioning warning.
  `TrussResult` gains the field `condition_method`, which names the method of its condition numbers.
  An unknown method name raises `ValueError`, also for an empty batch.
- `TrussGeometry` stores the compatibility matrix and its absolute values as derived fields:
  `compatibility`, `compatibility_magnitude`, and, with supports, `free_compatibility_magnitude`.
  Before, `analyze_truss` assembled the compatibility matrix again in every solve and formed its absolute values twice.
  The stored sparse matrices have read-only data and index arrays, and record comparison ignores them.
  A pickled `TrussGeometry` now holds only its source fields, and loading rebuilds and checks the derived fields.
  Results are bit-identical. The two-bar tube evaluator with 200 designs ran about 14 percent faster.
- Add the keyword `material_feasibility_estimator_batch` to `evaluate_truss_bar_properties` and `evaluate_truss_bar_properties_fixed_material`.
  It is called once per batch with the `(n_samples, n_elements)` modulus and density matrices and returns scores of that shape.
  The per-design `material_feasibility_estimator` stays and keeps its contract; supplying both raises `ValueError`.
  Reason: one call replaces one estimator call per design. A batch estimator must score each row as it would score it alone.
- Add the option `stacked_solve` (default `False`) to `evaluate_truss_bar_properties` and
  `evaluate_truss_bar_properties_fixed_material`. Before, the evaluators solved the equilibrium of each kept design
  alone. With `True`, they assemble the free stiffness matrices of all kept designs as one stack and run the four solve
  steps on it, with the same limits, rejection rule, and per-design conditioning warning. The stack applies to free
  systems on the dense path (at most 100 free coordinates, 250 in three dimensions). A design that the stack cannot
  decide is solved alone. The option requires `condition_method="exact"`; a non-Boolean value raises `TypeError`.
  Reason: for a small truss, one solve per design spends most of its time in Python and sparse-matrix overhead.
  200 two-bar designs took 323 ms one design at a time and 7.6 ms stacked; 40 free coordinates ran about 10 times faster.
  Tradeoff: responses change by rounding error amplified by the condition number, and a design within rounding of a
  rejection or warning limit can change its status.
