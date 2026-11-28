# Changelog

## Unreleased

First-release summary. No version of `designoptpy-truss` has been released yet.
This distribution provides truss analysis, plotting, and parametric design models. Import it through `designoptpy.truss`.

- **Breaking:** the distribution is `designoptpy-truss` and the import namespace is `designoptpy.truss`. Before, they were
  `designopt-truss` and `designopt.truss`. No alias keeps the old names.
- Truss choice names follow the choice-name rule of `designoptpy.core.choices` (ASCII letter case and `_` against `-` do
  not count; nothing else changes): topology and study names, tuning studies, trimming passes, condition methods,
  nonfinite-material policies, and `value_orientation`. Records store the canonical name, and an unknown name lists the
  canonical names. Results do not change for a spelling that was accepted before.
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
- New function `tube_section_properties(radius, thickness)` and record `TubeSectionProperties`: the area
  `pi*t*(2*r - t)`, the second moment of area `area*(r**2 + (r - t)**2)/4`, and the wall deficit `t - r` of hollow
  circular sections, for real arrays of any equal shape. Before, these formulas existed only inside the tube evaluators.
  A radius or thickness that is not positive and finite gets the deficit `+inf`; a wall thicker than the radius keeps
  its positive deficit. Both cases have NaN (unavailable) properties. A valid section whose area or second moment of
  area leaves the positive finite range raises `ValueError`. The tube evaluators now call this function, and their
  results are bit-identical.
- New option `nonfinite_material_policy` of `evaluate_truss_bar_properties` and
  `evaluate_truss_bar_properties_fixed_material` (`NonfiniteMaterialPolicy`, `NONFINITE_MATERIAL_POLICIES`). The default
  `"raise"` keeps the former behavior and messages: a nonfinite material-estimator score raises `ValueError`. `"reject"`
  stores `+inf` for a NaN or `+inf` score and keeps `-inf`, so an undefined material condition marks only its design
  physically infeasible. The score still does not gate the solve, and the batch continues. An unknown policy name raises
  `ValueError` before any model work. Reason: an estimator can mark an undefined material, such as a lookup outside its
  table, with NaN; the default stays strict because a NaN score more often means a broken estimator.
- New module `designoptpy.truss.topologies` with three catalogues, exported from `designoptpy.truss`.
  `truss_topology(name)` returns one of ten library topologies (`TRUSS_TOPOLOGY_NAMES`, record `TrussTopology`): the
  base geometry with NaN at the movable coordinates, the node-major start `initial_design`, its `design_space`, a
  `figure_size_multiplier`, and an optional `camera_position`, in metres and newtons. The entries range from the
  two-bar truss to a 444-bar crane jib. `bar_property_truss_study(name)` returns eight fixed-node topologies with the
  SSO settings of the bar-property teaching study (`BarPropertyTrussStudy`). `movable_node_truss_study(name)` returns
  seven movable-node topologies in millimetres with bar properties, `TrussUnits`, displacement and mass design spaces,
  and the settings of the displacement, mass, and combined studies (`MovableNodeTrussStudy`). Each name has one
  spelling, without aliases; an unknown name raises `ValueError` that lists the valid names. Every entry is rigid at
  its start. Before, only `two_bar_definition` existed; `truss_topology("2-bar-planar").definition` equals it.
  Limit: `trimming_passes` is text with the SSO `TrimmingPasses` spelling, because the truss package does not import
  the SSO package.
- New research table `truss_topology_tuning(name, *, study)` in `designoptpy.truss.topologies`, exported from
  `designoptpy.truss` with `TrussTopologyTuning`, `TrussTuningStudy`, and `TRUSS_TUNING_STUDIES`. It returns the SSO
  settings of research runs on a library topology: `maximum_iterations_per_phase` (the limit of each SSO phase),
  `growth_rate`, and `trimming_passes`, for 17 pairs of a study (`"bar-properties"` or `"movable-nodes"`) and a topology.
  Before, only the teaching catalogues held per-topology settings, and their values differ (for example 200 instead of
  300 iterations per phase for `18-bar-planar` in the bar-property study). An unknown study or topology name, or a pair
  without values, raises `ValueError` that lists the valid names; no pair falls back to a default. Limit: the values are
  selected constants of research runs and do not guarantee convergence.
- Stability: `truss_topology_tuning`, `TrussTopologyTuning`, `TrussTuningStudy`, and `TRUSS_TUNING_STUDIES` are
  Not yet in DesignOptRs, because DesignOptRs has no counterpart. Their docstrings and the README section
  "Research tuning values" carry the marker, and their contract can change in DesignOptPy alone. The workspace README
  section "Stability labels" defines the labels.
- New evaluator `evaluate_truss_bar_properties_movable_nodes`: each design row holds the radius, wall thickness, and
  Young's modulus of every bar, then the movable node coordinates, so one design chooses both. Before, an evaluator
  took either tube properties on a fixed geometry or fixed bar properties with movable nodes. `density`,
  `yield_strength`, and the optional `poisson_ratio` are fixed values or material relations of the modulus
  (`ModulusFunction`), called once per nonempty batch with the modulus matrix. An empty batch calls no relation and no
  material-feasibility estimator. With `poisson_ratio`, the performance
  gains one local (thin-shell) buckling ratio per bar, `max(-stress, 0) / (E / sqrt(3*(1 - nu**2)) * t / r)`, named
  `local_buckling_ratio[index]`; the new keyword `truss_performance_names(..., local_buckling=True)` names this layout,
  and its default keeps the former names. The evaluator takes `material_feasibility_estimator`,
  `material_feasibility_estimator_batch`, `nonfinite_material_policy`, and `condition_method` as the other tube
  evaluators. A collapsed node or a mechanism rejects only its row, as in `evaluate_movable_node_truss`. A density or
  yield strength from a relation that is not positive and finite rejects its bar; under the default `"raise"`, a NaN or
  infinite relation value raises unless the design values already reject its row. Fixed material values and a fixed
  Poisson ratio outside (-1, 1) raise for the whole call. Without movable coordinates, with fixed density and yield
  strength, and without a Poisson ratio, the result equals `evaluate_truss_bar_properties_fixed_material`. No existing
  evaluator, default, or column layout changes. Limit: the local critical stress uses the outer radius (conservative by
  the factor `(r - t/2)/r`) and no knock-down factor for imperfections, so for imperfect tubes the ratio is optimistic.
- New function `movable_node_positions(designs, definition)`, exported from `designoptpy.truss`: it returns the complete
  node coordinates of each movable-node design, shape `(n_samples, n_nodes, n_dimensions)`, by filling the NaN entries
  of `definition.node_positions` in row-major order (node rows first, then coordinate columns). A wrong column count
  raises the `ValueError` of `evaluate_movable_node_truss`. Before, the fill existed only inside the two movable-node
  evaluators. `evaluate_movable_node_truss` and `evaluate_truss_bar_properties_movable_nodes` now call it, so one rule
  exists; their results do not change.
- Plotting on caller axes: `plot_truss_deformation`, `plot_truss_element_response`, and `plot_truss_supports_and_loads` in
  `designoptpy.truss.plotting`.
- New structure figure of movable-node trusses in `designoptpy.truss.plotting`. `plot_truss_structure(axes, definition,
  ...)` draws an initial truss (light grey), an optimized truss (Tol blue), sampled trusses, their deformed copies over
  dashed references, a support wall, the applied loads, optional supports, and an optional legend, and returns a
  `TrussStructureArtists` record. `plot_truss_samples` draws sampled trusses alone and `plot_truss_wall` draws the wall
  alone. Each truss takes `TrussDeformationOptions`, the keywords of `plot_truss_deformation`, merged over the defaults
  `deformation_scale` 25 and `maximum_linewidth` 3 points (`STRUCTURE_DEFORMATION_SCALE`, `STRUCTURE_MAXIMUM_LINEWIDTH`);
  an unknown key raises `TypeError`. The wall, the supports, and the loads sit at the optimized geometry, else the
  initial geometry, else the first sample. Switches: `show_wall` and `show_loads` (default on), `show_supports`,
  `show_axes`, and `show_legend` (default off). The figure sets an equal aspect ratio, also in 2-D, because hidden axes
  give no cue of a distorted scale. Legend texts are lowercase and name the magnification and the sample count, for
  example `"optimized truss, deformed, displacement × 25"` and `"sampled trusses (3)"`; the scale uses the number text
  of the DesignOptRs figures. Every input is checked before drawing, and a later failure removes every added artist.
  Tradeoffs and limits: the sample colors cycle cyan, yellow, and purple, so they leave out blue (the optimized truss)
  and red and green, which mean bad and good designs. A sample color replaces only the color of the shared
  `truss_options`. The load arrows keep the rules of `plot_truss_supports_and_loads` (dark grey, proportional lengths,
  the largest 8 % of the largest span in 2-D and 16 % in 3-D), instead of a fixed arrow length that suits only trusses
  near unit size. The wall covers the supported nodes plus 10 % (2-D) or 50 % (3-D) of their coordinate range, so it
  fits trusses of any size (`WALL_MARGIN_FRACTION`, `WALL_MARGIN_FRACTION_3D`); it is a dark grey line of 8 points below
  every truss in 2-D (`WALL_LINEWIDTH`, `WALL_ZORDER`) and a light grey rectangle of opacity 0.4 in 3-D
  (`WALL_FACE_ALPHA`), because a white face is invisible on a white figure. Displacements of a truss that is not drawn
  raise `ValueError`, because an input without effect hides a caller error. Sample displacements have the shape
  `(n_samples, n_nodes, n_dimensions)`; a flattened row converts with `row.reshape(n_nodes, n_dimensions)`. On 3-D axes
  the legend is drawn above the depth-sorted 3-D artists, so the translucent wall cannot cover it. The wall is an
  illustration of the support; it models no constraint.
- Visible change: the truss plots use the color roles of `designoptpy.core.plotting.style`.
  With displacements, `plot_truss_deformation` draws the deformed truss as solid Tol blue lines and the undeformed truss as a
  light grey reference at half the area-scaled width, dashed for at most 60 elements and solid for denser trusses.
  Before, both were Tol blue at full width, solid and dotted. Without displacements, the truss stays solid Tol blue.
  Bar numbers are small grey text on a tight, opaque white box. With displacements, they sit at
  the midpoints of the deformed bars, above all lines; before, they sat at the undeformed midpoints, where deformed
  lines crossed them.
- Visible change: `plot_truss_element_response` colors responses of both signs with the diverging
  `designoptpy.core.plotting.style.SIGNED_COLORMAP` (blue, purple, and the mid grey `SIGNED_ZERO_COLOR` `#949494` at
  zero; 257 color entries, so zero maps exactly to that grey) on limits symmetric about zero. The zero grey
  has a 3:1 contrast ratio with white (the WCAG 2.1 minimum for graphical objects), so near-zero bars stay visible in
  dense drawings. The map is built in CIELAB: lightness L* falls linearly from 61 at zero to 26 at both ends, so equal
  magnitudes of opposite sign have equal lightness, and the hue is full (chroma 36) from one tenth of the range on.
  Tradeoff: a small response shows its sign by a clear hue, and only a response near zero is grey; the colorbar has a
  short hue change at zero. Negative elements are dashed, also when every response is
  negative (new option `negative_linestyle`, default `"--"`; None turns it off), a second cue for the sign that survives
  grayscale printing. A response within `1e-6` times the largest magnitude (`ZERO_RESPONSE_TOLERANCE`) counts as zero
  and stays solid, so rounding noise of a zero-force member gets no sign. New option `signed_scale` (default None: diverging
  only for both signs; True: always diverging and symmetric, for a signed quantity such as an axial force whose values
  happen to have one sign; False: always sequential). Responses of one sign use the sequential
  `designoptpy.core.plotting.style.MAGNITUDE_COLORMAP` (pale to dark blue) on a scale from zero to the extreme response (new option `include_zero`, default True; False uses the
  observed extremes). Before, the default was viridis between the observed extremes, so zero had no fixed color and a pale
  element could still carry a large load. A `cmap`, `norm`, or `linestyles` option still replaces the default.
- Visible change: `plot_truss_element_response` draws its default endpoint markers as neutral dark grey joints; before, each
  marker had the response color of its element, so a shared node had the color of the element drawn last.
  Pass `markerfacecolor=None` for the former coloring. On two-dimensional axes, the default colorbar of a flat truss
  (height below 0.35 times the width, `FLAT_TRUSS_RATIO`) is horizontal above the axes (Matplotlib placement `location="top"`,
  60 % of the axes width). Other trusses get a thin vertical bar (0.14 inches wide, 0.12 inches from the box) with the
  height of the axes box, but at least 1.6 inches (`COLORBAR_MINIMUM_LENGTH`), centered on the box. Before, the colorbar
  spanned the layout cell and was several times taller than a flat truss; a colorbar of only the box height crowded its
  tick labels next to a flat truss.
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
- New function `plot_truss_response_ranking`: the element responses sorted from smallest to largest as a bar chart in
  the colors of the response plot, with a zero line, an optional dashed `limit` line, and the element numbers of the
  extreme bars (`label_extremes`): inside the bars, along them, when at most 60 bars are at least 1.5 times as wide as
  the text height; otherwise above the bar ends, with alternating heights and 10 % headroom so they stay inside the
  axes. With more than 60 bars, each end gets one label that lists its numbers in rank order, left to right like the
  bars (for example `108, 109, 110`), because separate numbers over bars narrower than one digit would overlap. Ties
  are named together: a bar within `1e-6` times the largest magnitude of the last labeled response of an end is named
  too, so rounding noise does not choose between equal responses of symmetric bars. A dense label lists at most six
  numbers and counts the rest (`LABEL_LIST_LIMIT`; for example `1, 2, 3, 4, 5, 6, and 94 more`). When the two ends
  overlap (few bars), each element is named once. A number goes inside its bar only when the bar is at least half as
  long as the longest bar; a shorter bar (for example a zero response) gets its number outside in dark grey.
  `bar_options` accepts Matplotlib aliases (for example `lw`) and a width per bar. It shows how many bars are in
  tension, in compression, or above a limit, also for dense trusses whose drawing cannot show that distribution.
- New option `value_orientation` of `plot_truss_element_response` (`"horizontal"`, default, or `"along"`): `"along"` turns
  each value label to the direction of its bar (kept upright), so labels of neighboring inclined bars do not collide in a
  narrow figure. The label boxes are opaque and have a padding of 0.25 times the font size, so dash ends stay clear of
  minus signs and no tinted bar shows through the text.
- Visible change: with displacements, `plot_truss_deformation` draws the joints of the undeformed reference at 0.7 times
  the marker size (`REFERENCE_MARKER_FACTOR`), so they do not dominate thin reference lines.
- New function `plot_truss_supports_and_loads`: it marks supported nodes (filled triangle for a pinned node with every
  coordinate prescribed, open triangle for a roller) and draws the nodal loads as dark grey arrows that end at their nodes,
  with lengths proportional to the load magnitudes (the largest is 8 % of the largest coordinate span by default, 16 % on
  three-dimensional axes, where perspective shortens arrows). It
  takes `prescribed_displacements` and `node_forces` in the convention of `TrussModel`; an infinite prescribed
  displacement raises `ValueError` (NaN marks a free coordinate). Each load arrow has a length proportional to its
  magnitude. Loads are scaled by their largest component and their norms use `hypot`, so a lone load of 1e-200 or
  1e200 draws a full arrow and a load of 1e-200 next to a load of 1 still gets its (vanishing) arrow. Limitation: a
  load whose ratio to the largest load is below the smallest positive double (for example 1e-200 next to 1e200)
  scales to zero and draws no arrow. Supports without loads need no arrow length; an explicit invalid `load_length` raises `ValueError` also without loads. `support_options` accepts Matplotlib aliases (for example `facecolor`),
  and an explicit `color` sets both the fill and the edge. With `connectivity`, an arrow that
  would lie along a bar of its node starts at the node instead, so the bar does not hide it.
  Supports and arrows lie above the light undeformed reference and below the result lines, so they never hide a result
  bar and the reference lines do not cross the arrowheads.
- Visible change: on two-dimensional axes, the truss plots extend the data limits by 3 % of the largest coordinate span on
  every side (`FRAME_MARGIN_FRACTION`), the same length in x and y. Before, only Matplotlib's relative margins applied,
  so thick bars at the outer nodes of a flat truss touched the axes frame.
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
