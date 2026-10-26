# Changelog

## Unreleased

- Documentation: the README limits its finite-response statement to performance values and the physical-feasibility
  values other than the structural-rejection column, which holds `-inf` for an evaluated design. (DTX-R1-08)

- Breaking change: a finite nonpositive radius, thickness, modulus, density, or yield strength rejects only its row
  (`+inf` performance and structural-rejection deficit) instead of raising for the whole batch. NaN or infinity still
  raises. Reason: a box corner on a zero bound must not abort a solution-space run.
  (truss-examples:TE-03)
- Fix: the load-direction displacement divides the forces by their largest magnitude first, so loads near `1e-200` or
  `1e200` no longer report zero displacement. (truss-examples:TE-05)
- Breaking change: the tube evaluators check the area and second moment of every valid section, and both evaluators
  check the Euler load; a value that is not positive and finite raises `ValueError` naming the quantity. Before,
  radius `1e155` could give a false safe row. (truss-examples:TE-06)
- Fix: `analyze_truss` no longer rejects valid rigid trusses whose bars carry almost no force, such as braced
  2x2 to 10x5 lattices with one-norm condition numbers between 26 and 1,600. Two changes give this result:
  - The recovered-force equilibrium check divides each residual by `|C_f|^T (k * (|C| |u|)) + |f_f|`, the
    magnitudes of the terms summed when the bar forces and nodal forces are formed. It used the recovered
    bar forces `|t|`, which cancel to about zero in a zero-force bar, so a correct solve looked inaccurate.
  - The solver applies one step of iterative refinement with the existing sparse LU factors before the
    componentwise backward-error check. LU with partial pivoting is backward stable in norm only; one
    refinement step makes the solve componentwise backward stable (Skeel, 1980). The cost is one extra
    solve per design.
  Displacements of trusses that were already accepted change only at rounding level. The accepted lattices
  agree with a dense solve to about 1e-15, and their `equilibrium_backward_error` is near 1e-16. Mechanisms
  are still rejected.
  A recovered-force scale that is not finite now raises `ValueError` instead of a rejection.
- Behavior change: `TrussResult.axial_forces` (shape `(n_element, 2)`, layout `[-T, T]`) is replaced by
  `TrussResult.axial_force` (shape `(n_element,)`). Positive values are tension; the compressive force is
  `max(-axial_force, 0)`. `truss_stress(axial_force, cross_section_areas)` now takes this tension-positive
  vector and returns `axial_force / cross_section_areas`; it no longer accepts the two-column layout.
- Behavior change: the tube evaluators no longer raise for a wall with `thickness >= 2 * radius`, and they no
  longer return invented finite performance for `radius < thickness < 2 * radius`. A design with
  `thickness > radius` in any bar skips the section formulas and the solve. Its performance row is `+inf`, and
  it keeps its positive `thickness - radius` deficits. A per-design `TrussDesignRejectedError` from the
  equilibrium checks also gives a `+inf` row instead of aborting the batch. The other designs keep their
  responses.
- Behavior change: the physical-feasibility group of the tube evaluators ends with one structural-rejection
  column, after the wall deficits and the optional material scores. It is `+inf` for a design without a
  response (a wall thicker than its radius or a rejected equilibrium solve) and `-inf` (satisfied) for an
  evaluated design. A rejected solve with valid walls can have no other positive deficit, and its `+inf`
  performance row alone counts as satisfied under a lower-only performance limit in
  `designopt.core.measure_to_deficit`. The tube physical-feasibility group therefore has one more column.
- Behavior change: `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material`, and
  `evaluate_movable_node_truss` return `designopt.core.mapping.MappingResult`. Its `metadata` is the tuple of
  performance column names. `TrussBarEvaluation` and its `to_mapping_result` method are removed.
- Behavior change: `evaluate_movable_node_truss` returns a physical-feasibility group with one
  structural-rejection column: `+inf` for a rejected geometry or equilibrium and `-inf` (satisfied) otherwise.
  The `+inf` performance row alone counted as satisfied under a lower-only performance limit in
  `designopt.core.measure_to_deficit`; the physical deficit rejects the design for every limit direction.
  Absent mass and buckling columns are now omitted instead of holding `-inf` markers. The
  `available_measures_only` option and the `include_mass` and `include_buckling` options of
  `truss_performance_names` are removed; read the returned column names from the result metadata.
- Removed: `two_bar_continuous_stiffness`, `two_bar_continuous_area_stiffness`,
  `evaluate_truss_bar_properties_dependent_material`, and `PreparedTrussApplication`, with the `prepared=`
  option of the tube evaluators. No study or caller used them. The tube evaluators prepare their fixed
  geometry once per call.
- Performance: the rigidity check computes only the triangular factor of its pivoted QR factorization
  (`mode="r"`). The rank certificate is unchanged. Preparing an 800-node braced lattice takes about 0.4 s
  instead of 8.2 s. The README now states the dense `O(m n**2)` cost of this check.
- Documentation: the README explains the equilibrium checks and the refinement step, places the plot-marker
  color rule under plotting, and corrects the rigidity-check description: free coordinates share a block when
  bar extensions link them, so a connected truss usually forms one large block, not many small blocks.
- Behavior change: the package requires SciPy 1.12 or later (`scipy>=1.12,<2`) instead of 1.11.4. SciPy 1.12 also passes
  the `intermediate_result` record to `differential_evolution` callbacks, so the point SciPy adapters can record
  backend observations without extra objective calls.
- Packaging: the wheel and sdist builds ignore `.gitignore` (`[tool.hatch.build] ignore-vcs = true`). The explicit
  package list defines the build inputs, so a subpackage named like an ignored folder (for example `lib/`) can no
  longer drop out of the archives silently.
- Behavior change: `designopt-truss` requires Matplotlib 3.11 or later (`matplotlib>=3.11,<4`) instead of 3.8.
  The floor matches `designopt-core`, which this package requires. `designopt-core` needs Matplotlib 3.11
  because earlier versions cannot draw a three-dimensional polygon collection, such as a surface, with
  `facecolor="none"`. The truss plots themselves draw only line collections.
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
