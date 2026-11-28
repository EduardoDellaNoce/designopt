# Changelog

## Unreleased

### One matching rule for choice names

- `TrussTopologyName`, `BarPropertyTrussStudyName`, `MovableNodeTrussStudyName`, `ConditionMethod`, and
  `NonfiniteMaterialPolicy` read their names under the choice-name rule of `designopt_core::choice_names`: a user-
  supplied name matches a valid name when both are equal after the ASCII letters `A` to `Z` are lowered and `_` is
  read as `-`; nothing else changes, and their `name` functions are `const`. Before, they compared exactly.
  `ConditionMethod` and `NonfiniteMaterialPolicy` gain an `ALL` list. Result signal: none. Every name that was
  accepted before selects the same choice and gives the same result; the rule only accepts more spellings.

### Movable-node geometry

- Add `movable_node_positions(designs, definition)`, which returns the complete node coordinates of each
  movable-node design, shape `(n_samples, n_nodes, n_dimensions)`. Each row fills the NaN coordinates of the
  base geometry in row-major order (node rows first, then coordinate columns) and copies the fixed coordinates.
  A wrong column count or a nonfinite value is an input error ("designs require {n} columns of finite
  values"). DesignOptPy `movable_node_positions` has the same rule and order.
- `evaluate_movable_node_truss` and `evaluate_truss_bar_properties_movable_nodes` fill each row with the same
  private per-row rule, so a figure of `movable_node_positions` shows the evaluated geometry. The evaluators
  still build one geometry per row, so a batch never holds every filled geometry at once. Result signal: none;
  the results are bit-identical for every worker count.

### Topology catalogues, tube sections, and local buckling

- Add `tube_section_properties(radius, thickness)` and its record `TubeSectionProperties` (`area`, `moment_of_inertia`, `geometry_deficit`) for arrays of any dimension. It exposes the hollow circular section formulas of the tube evaluators: `pi*t*(2*r-t)`, `area*(r*r+(r-t)*(r-t))/4`, and the wall deficit `t-r`, which is positive infinity for a radius or thickness that is not positive and finite. Invalid sections get NaN properties. A valid section whose area or second moment of area leaves the positive finite range returns `TrussError::Numerical`. The tube evaluators now call this function; their results are bit-identical.
- Add `TrussEvaluationOptions::nonfinite_material_policy` (default `NonfiniteMaterialPolicy::Raise`, no change). `NonfiniteMaterialPolicy::Reject` turns a NaN or positive-infinite material deficit into a positive-infinite deficit of that design only and keeps negative infinity as a satisfied condition; the batch continues. It applies to the tube evaluators and never to design rows or fixed material values. `NonfiniteMaterialPolicy::name`/`from_name` use the stable names `raise` and `reject`. Struct literals of `TrussEvaluationOptions` need the new field or `..Default::default()`.
- `MaterialFeasibilityEstimator::estimate_batch` (default) now checks only the row length (message "material estimator must return one deficit per element"). The tube evaluators apply the nonfinite material policy to the whole batch result. Under `Raise`, a per-row estimator that returns a nonfinite deficit is now called for every row before the error, and the error text is the batch text "material estimator batch must return one finite deficit per sample and element". The error kind (`InvalidInput`) and every result are unchanged.
- Add `evaluate_truss_bar_properties_movable_nodes` and its `_with_options` variant. A design row holds the radius, thickness, and Young's modulus of every bar, then the movable node coordinates. `TubeMaterial` gives the density, the yield strength, and an optional Poisson ratio as fixed values or as a `ModulusFunction` of Young's modulus (`MaterialProperty::OfModulus`), called once per nonempty batch. A density or yield-strength function value that is not positive and finite rejects its row; under `NonfiniteMaterialPolicy::Raise`, a nonfinite value in a row with valid design values is an input error. A collapsed node or a mechanism rejects only its row. Without movable coordinates, with fixed materials, and without a Poisson ratio, the result equals `evaluate_truss_bar_properties_fixed_material_with_options`. An empty batch calls no callback.
- Add the local (thin-shell) buckling ratio `max(-stress, 0)/(E/sqrt(3*(1-nu*nu))*(t/r))` per bar to the combined evaluator when a Poisson ratio is given, and `truss_performance_names_with_local_buckling`. A Poisson ratio of an evaluated row outside (-1, 1) is an input error. The existing evaluators keep their column layouts.
- `SampleElementValues` now documents only its layout; each evaluator states the value domain, because a Poisson ratio in (-1, 1) also uses this type.
- Add the topology catalogues: `truss_topology` (`TrussTopologyName`, ten library topologies with movable-node starts, design spaces, and figure suggestions, including a 444-bar crane jib), `bar_property_truss_study` (`BarPropertyTrussStudyName`, eight fixed-node topologies with SSO study settings), and `movable_node_truss_study` (`MovableNodeTrussStudyName`, seven movable-node topologies in millimetres with bar properties, `TrussUnits`, two design spaces, and SSO study settings). Each name enum has `ALL`, `name`, and `from_name`, with one spelling per name. The spatial chains come from one generator of triangular sections. `trimming_passes` is the SSO spelling as text, because this crate does not depend on `designopt-sso`.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Add `MaterialFeasibilityEstimator::estimate_batch`, which receives all design rows as sample-by-element modulus and density matrices. Tube evaluators make one batch call per nonempty batch. The default calls `estimate` once per row in row order, so existing estimators see the same calls and errors. A batch result with the wrong shape or a nonfinite deficit returns an input error.
- Cache the free stiffness pattern and its symbolic Cholesky analysis in `TrussGeometry` for its support mask. Analyses with the same mask repeat only the numerical assembly and factorization. Build the diagonally scaled matrix on the stiffness pattern instead of sorting its entries again. Results are bit-identical.
- Share one support and load record across the design rows of tube and movable-node batches, and solve rows from borrowed area and modulus rows. Rows no longer copy and revalidate a full `TrussModel`. Results are bit-identical.
- Movable-node rows share the support and load record and no longer copy a full `TrussModel` per row. Results are bit-identical.

- Compute exact one-norm stiffness conditions before and after diagonal scaling at every free-system dimension.
  Reuse sparse Cholesky factors in blocks of at most 64 inverse columns.
  Reject scaled conditions above `1/f64::EPSILON`, even when zero loads give zero equilibrium residual.
  Keep geometry checks, sparse solving, refinement, and force-equilibrium gates unchanged.
  Complete condition evidence requires more solves than the former selected probes on large structures.
- Prepare the fixed Euler buckling numerator once per movable-node batch.
  Preserve multiplication order and check each Euler load only after an accepted structural solve.
- Add `TrussEvaluationOptions::workers` (default `WorkerCount::ONE`, the serial loop). The tube and movable-node batches solve their design rows on up to `workers` threads. Every measure, rejection, response, and the first error in row order are the same for any worker count. Batches below 1024 element rows (design rows times elements) stay serial. The material estimator runs on the calling thread after the row solves. Struct literals of `TrussEvaluationOptions` need the new field or `..Default::default()`.
- New option `TrussAnalysisOptions::condition_method: ConditionMethod` (default `ConditionMethod::Exact`, unchanged results). `ConditionMethod::HagerHighamEstimate` estimates the scaled and unscaled one-norm condition numbers with Hager's estimator and Higham's refinements (as LAPACK xLACN2): at most 10 factor solves per condition number instead of one solve per free coordinate. The estimate is a lower bound, so the rank rejection at 1/f64::EPSILON and `conditioning_warning` (1e12) can accept or not warn where the exact method rejects or warns. Measured analysis speedup on braced lattices: about 2-3x at 100 free coordinates, 20x at 1000, 40-46x at 2000.
- New option `TrussEvaluationOptions::condition_method` (default `Exact`) applies the method to every row solve of the tube and movable-node batches.
- New result field `TrussResult::condition_method` names the method of `conditioning_estimate` and of the rank test. `ConditionMethod::name`/`from_name` use the stable names `exact` and `hager-higham-estimate`.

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
