# Native truss analysis

`designopt-truss` solves pin-jointed trusses in any positive spatial dimension.
It returns nodal displacements, support reactions, and tension-positive axial force, strain, and stress.
It also evaluates tube properties and movable-node designs with one design per array row.
Its topology catalogues provide named truss geometries for teaching studies.

All numerical arrays use `ndarray` 0.17 and `f64`.
Use consistent engineering units throughout a model.
The mechanical model assumes small displacements, linear axial elasticity, and freely rotating joints.
Bars carry axial force. They have no bending stiffness.

## Start with one bar

```rust
use designopt_truss::{TrussModel, analyze_truss};
use ndarray::array;

let model = TrussModel::new(
    array![[0.0], [2.0]],       // Cartesian node coordinates.
    array![[0, 1]],             // Zero-based bar endpoints.
    2.0,                       // Undeformed area.
    100.0,                     // Young's modulus.
    array![[0.0], [10.0]],     // Applied nodal force.
    array![[0.0], [f64::NAN]], // First coordinate fixed; second coordinate free.
)?;
let result = analyze_truss(&model, None)?;
assert!((result.displacements[[1, 0]] - 0.1).abs() < 1e-12);
assert!((result.axial_force[0] - 10.0).abs() < 1e-12);
# Ok::<(), designopt_truss::TrussError>(())
```

Coordinates and forces must be finite and nonempty in their spatial dimensions.
Areas and Young's moduli must be positive and finite.
Supply properties as scalars or as `Array1<f64>` values in element order.
Finite support entries prescribe a displacement, including nonzero settlement.
NaN support entries mark free coordinates. Infinite support entries are invalid.
`prescribed_displacements_from_mask` converts `true` to zero and `false` to NaN.

## Sparse algorithm and evidence

The default and only implemented solve path is sparse. There is no dense fallback.
The backend is [faer 0.24.4](https://docs.rs/faer/0.24.4/faer/), with `std` and `sparse-linalg` features.
Its [sparse solver API](https://docs.rs/faer/0.24.4/faer/sparse/linalg/solvers/index.html) supplies native Rust factorization.
The crate does not call Python, BLAS, LAPACK, or a C/Fortran solver.

The analysis keeps these steps visible in `src/analysis.rs`:

1. Compute bar lengths and unit directions. Reject lengths unresolved at endpoint precision.
2. Form the free-coordinate compatibility matrix, which maps displacement to first-order bar extension.
3. Normalize its columns and check sparse QR diagonals for unsupported mechanisms.
4. Assemble `K_ff` and the prescribed-motion contribution from each bar's `E*A/L` stiffness.
5. Divide equations by square-root diagonal stiffness scales.
6. Factor the scaled stiffness with sparse Cholesky and check its one-norm condition number (exact by default).
   Reject a scaled condition above `1/f64::EPSILON`. Apply one iterative-refinement correction to accepted systems.
7. Recover bar force, stress, strain, and support reactions.
8. Check equilibrium in both the scaled stiffness equations and the recovered axial forces.

Sparse QR uses a fill-reducing column ordering. It does not use numerical column pivoting.
QR writes compatibility as an orthogonal matrix `Q` times an upper triangular matrix `R`.
An unresolved diagonal of `R` reveals a displacement column dependent on the other columns.
Cholesky writes the positive-definite stiffness as `L*L^T`, with lower triangular factor `L`.
Triangular solves then recover displacement without forming an inverse.
Each independent compatibility component uses its own `epsilon * max(rows, columns)` rank tolerance.
Unrelated supported bars therefore do not inflate another component's rank threshold.
Near the roundoff threshold, rank decisions can differ from Python's pivoted dense QR.
This difference limits numerical boundary parity. Sparse storage does not guarantee small factor fill for every topology.
Neither rank checking nor equilibrium solving adds stiffness regularization.

`TrussResult.equilibrium_backward_error` is at most `1e-8` for accepted results.
The denominator includes magnitudes before bar-force cancellation.
This permits nearly zero-force bars without hiding an unresolved equilibrium equation.
Reactions equal internal force minus applied force at prescribed coordinates. Free-coordinate reactions are exactly zero.
Constitutive strain satisfies `stress = young_modulus * strain` and `stress = axial_force / area`.
`truss_strain` separately computes geometric length-change strain. Large transverse motion can make these strains differ.

The condition number describes stiffness sensitivity, independently of equilibrium error.
It uses the unscaled stiffness one-norm and reuses the solve factors.
The one-norm is the largest absolute column sum. The condition number is `norm(K)*norm(inverse(K))`.
By default, every inverse basis column gives the exact norm up to rounding, at every supported dimension.
Blocks of at most 64 columns bound inverse storage. No random numbers are drawn by either condition method.
The field remains `conditioning_estimate` because arithmetic has finite precision.
`conditioning_warning` is true above `1e12`. An unscaled inverse that overflows gives an infinite estimate and the warning, as in DesignOptPy.
Uniform normalization prevents engineering-unit changes from overflowing an otherwise usable inverse.
The diagonally scaled stiffness has its own condition check.
A condition above `1/f64::EPSILON` rejects that system because rounding can decide its displacement.
A zero applied load does not bypass this check merely because it gives an exact zero residual.
Stiffness contrasts that diagonal scaling removes can still pass, even with a large unscaled condition.

The exact inverse norms cost one factor solve per free coordinate, and the response needs only two.
For large structures these solves dominate each analysis.
`TrussAnalysisOptions::condition_method` (default `ConditionMethod::Exact`) can select `HagerHighamEstimate`.
It estimates each inverse norm from at most 10 factor solves, whatever the size of the structure.
The estimator is Hager's method with Higham's refinements, as in LAPACK `xLACN2`.
It climbs the unit ball of the one-norm from vertex to vertex along the gradient of `norm(inverse(K) x)`.
Each value it keeps is `norm(inverse(K) x)` for a vector `x` of unit norm, so the estimate is a lower bound.
It is often exact; for example, it is exact for the supported chains of the tests.
A low estimate can accept a design that the exact rank test rejects, or omit a warning that the exact value gives.
Use the estimate for large batches, and the exact method where a status near a threshold matters.
`TrussResult::condition_method` names the method that produced the condition values.

`analyze_truss_with_options` accepts `TrussAnalysisOptions { keep_diagnostics: true, ..Default::default() }`.
Its optional evidence includes elapsed time, sparse entry counts, individual backward errors, and the rigidity certificate.
Condition and equilibrium result signals remain available when optional diagnostics are disabled.

## Reuse fixed geometry

Call `prepare_truss_geometry(&model)` once.
Pass the returned geometry to `analyze_truss(&next_model, Some(&geometry))`.
Coordinates and connectivity must match exactly. Mismatches are input errors.
Lengths and projections are reused. A rigidity certificate is reused only for the same fixed/free support pattern.
The same condition applies to the cached free stiffness pattern and its symbolic Cholesky analysis.
The symbolic analysis is the fill-reducing ordering, the elimination tree, and the factor storage plan.
These steps depend only on which free coordinates share a bar, not on areas or moduli.
Changed support values preserve that pattern when their finite/NaN classification stays unchanged.
Changed support patterns trigger a new rigidity check and a new stiffness pattern.

`model.with_properties_and_loads(areas, moduli, forces)` builds a validated next model.
Every solve rebuilds the stiffness values and the numerical factorization from its current areas and moduli.
Pattern reuse gives the same values, sums, and factors as a fresh assembly, bit for bit.
Every solve uses its current loads and prescribed displacement values.
Geometry reuse never freezes these per-design inputs.

## Parametric models

`TrussApplicationDefinition` holds geometry, loads, supports, and connectivity.
It validates these inputs at construction, including workflows with no design rows.
NaN coordinates identify movable coordinates. The first two tube evaluators require finite fixed coordinates.

| Function | Design row | Performance columns |
| --- | --- | --- |
| `evaluate_truss_bar_properties` | Consecutive radius, thickness, modulus, density, yield strength per element | Load-direction displacement, mass, stress/yield ratios, buckling ratios |
| `evaluate_truss_bar_properties_fixed_material` | Consecutive radius, thickness, modulus per element | Same columns, with supplied density and yield strength |
| `evaluate_truss_bar_properties_movable_nodes` | Consecutive radius, thickness, modulus per element, then one value per NaN coordinate | Same columns, then one local buckling ratio per element when a Poisson ratio is given |
| `evaluate_movable_node_truss` | One replacement per NaN coordinate, in node-row order | Load-direction displacement, optional mass, absolute stress, optional buckling ratios |

The fixed-material evaluator accepts `SampleElementValues` as scalars, element vectors, or sample-by-element matrices.
Movable-node properties use `MovableNodeProperties`. Optional density enables mass; optional second moments enable buckling ratios.
Their Euler-load numerator `pi*pi*E*I` is prepared once per batch because the material properties do not change.
Each accepted geometry supplies its lengths. Positive finite Euler-load checks remain after the structural solve.

`movable_node_positions(designs, definition)` returns the complete node coordinates of each design row,
shape `(n_samples, n_nodes, n_dimensions)`. Row `i` is the base geometry with its NaN entries replaced by
`designs[i]` in row-major order: node rows first, then coordinate columns within a row. Fixed coordinates
are copied. Both movable-node evaluators fill their rows with the same rule, so a figure of these
geometries shows the geometry that a model evaluates. A wrong column count or a nonfinite value is an
input error. DesignOptPy `movable_node_positions` has the same rule.

```rust
use designopt_truss::{TrussTopologyName, movable_node_positions, truss_topology};
use ndarray::Axis;

// The 4-bar topology has one movable node (node 1) with two movable coordinates.
let topology = truss_topology(TrussTopologyName::FourBarPlanar);
let designs = topology.initial_design.clone().insert_axis(Axis(0));
let positions = movable_node_positions(designs.view(), &topology.definition)?;
assert_eq!(positions.dim(), (1, 4, 2));
assert_eq!(positions.index_axis(Axis(0), 0).row(1), topology.initial_design);
# Ok::<(), designopt_truss::TrussError>(())
```
Each function has a `_with_options` variant accepting `TrussEvaluationOptions { keep_diagnostics: true }`.
`TrussEvaluationOptions::workers` (default `WorkerCount::ONE`) solves the design rows on several threads.
Rows share only read-only data, so every measure, rejection, and error is the same for any worker count.
The first error in row order aborts the batch. Batches below 1024 element rows (rows times elements) stay serial.
The material estimator always runs on the calling thread, after the row solves.
`TrussEvaluationOptions::condition_method` (default `ConditionMethod::Exact`) selects the condition method of every row solve.
Tube batches prepare one geometry, one stiffness pattern, and one support and load record for all rows.
Movable-node batches share the support and load record. Each row prepares its own geometry.
Optional batch diagnostics retain accepted responses, row rejection reasons, and elapsed time.

Tube formulas use outer radius `r`, wall thickness `t`, and length `L`:

- Area: `A = pi*t*(2*r-t)`.
- Second moment of area: `I = A*(r*r + (r-t)*(r-t))/4`.
- Mass: `sum(density*A*L)`.
- Pinned Euler buckling load: `P = pi*pi*E*I/(L*L)`.
- Buckling ratio: `max(-axial_force, 0)/P`. Tension has zero buckling demand.
- Local (thin-shell) critical stress, with Poisson ratio `nu`: `sigma_local = E/sqrt(3*(1-nu*nu))*(t/r)`.
- Local buckling ratio: `max(-stress, 0)/sigma_local`, with the tension-positive stress `axial_force/A`.

Euler buckling assumes a straight elastic bar with pinned ends. It does not describe post-buckling behavior.
Local buckling describes short wrinkles of a thin tube wall under compression, before the whole bar bends.
The formula is the classical critical stress of a perfect thin cylinder from linear shell theory.
It uses the outer radius `r` instead of the mid-surface radius `r - t/2`, so the ratio is slightly conservative.
It includes no knock-down factor for imperfections, so for real tubes it is optimistic. Real tubes often buckle at 0.2 to 0.6 times this stress.
For a thick wall or a solid bar the formula is an extrapolation, and the Euler ratio governs.
A wall with `t > r` rejects its design row. A wall with `t == r` is a valid solid bar.
Finite nonpositive radius, thickness, modulus, density, or yield strength rejects its design row.
The row receives positive-infinite geometry deficits, performance, and structural-rejection evidence.
NaN or infinite designs remain call errors. Fixed material density and yield strength must be positive and finite.
Every valid section must produce positive finite area and inertia before unrelated row rejection can skip its solve.
The material callback receives modulus and density for every row, including nonpositive values and rejected walls.
`MaterialFeasibilityEstimator::estimate_batch` receives all rows in one sample-by-element call.
Its default calls `estimate` once per row. A vectorized model can override it and evaluate the batch at once.
A material-only deficit does not suppress otherwise valid physical response predictions.
It returns one physical deficit per element. Nonpositive deficits satisfy the material conditions.
`TrussEvaluationOptions::nonfinite_material_policy` (default `NonfiniteMaterialPolicy::Raise`) decides how a nonfinite deficit counts.
`Raise` returns an input error. `Reject` turns NaN and positive infinity into a positive-infinite deficit, so only that design is physically infeasible.
Negative infinity stays a satisfied condition without margin. The other designs of the batch continue either way.
A NaN deficit usually means a broken model, so the default raises to find it.
Use `Reject` when the model marks an undefined material with NaN or positive infinity, for example a lookup outside its table.
The default `estimate_batch` checks only the row length. The evaluator applies the policy to the whole batch result.
The policy never applies to design rows or fixed material values. A nonfinite value there is always an input error.

### Tube bars with movable nodes

`evaluate_truss_bar_properties_movable_nodes` takes the tube properties of every bar and the movable node coordinates in one row.
For two bars and one movable planar node, a row is `[r0, t0, E0, r1, t1, E1, x, y]`.
With no NaN coordinate, a row holds only the bar triples and all rows share one prepared geometry.
`TubeMaterial` holds the density, the yield strength, and an optional Poisson ratio. `TubeMaterial::new(density, yield_strength)` omits the Poisson ratio.
Each property is a `MaterialProperty`: fixed `SampleElementValues`, or `OfModulus` with a `ModulusFunction` of Young's modulus.
A closure `|modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>>` is a `ModulusFunction`.
It receives the sample-by-element modulus matrix once per nonempty batch, in the order density, yield strength, Poisson ratio.
It must be elementwise: each row must get the values that it would get alone.

- Fixed density and yield strength must be positive and finite. A fixed Poisson ratio must be finite with magnitude below one.
  Fixed values are model parameters, so an invalid one is an input error, also for an empty batch.
- A density or yield-strength function value that is not positive and finite rejects its element, like a nonpositive design value.
  Under `NonfiniteMaterialPolicy::Raise`, a nonfinite function value is an input error, unless the design values of its row already reject the row.
  Under `Reject`, the row is rejected and the batch continues. A design space with a modulus bound outside a material table therefore cannot abort its batch.
- A Poisson ratio from a function is checked only in the evaluated rows, before any solve. A value outside (-1, 1) is an input error under both policies.
- With movable coordinates, a collapsed node, a mechanism, or a failed equilibrium check rejects only its own row.
- With a Poisson ratio, the performance ends with `local_buckling_ratio[i]` columns. `truss_performance_names_with_local_buckling` returns these names.
- With `keep_diagnostics`, a row that only a material-function value rejects has the reason "a material function value is not positive and finite".
- An empty batch calls no material function and no estimator. Its arrays keep the widths of the layout.

Without movable coordinates, with fixed density and yield strength, and without a Poisson ratio, the result equals `evaluate_truss_bar_properties_fixed_material`.

`TrussMappingResult` contains `performance`, `physical_feasibility`, and aligned `performance_names`.
The first measure is total work divided by total load magnitude. Zero load gives zero displacement in load direction.
The calculation scales force by its largest absolute entry, then uses a stable hypotenuse norm before the displacement dot product.
This avoids overflow in an intermediate force norm when the final directional displacement is representable.
Tube physical columns contain `thickness-radius`, optional material deficits, and a final structural-rejection column.
Movable-node physical output contains only the structural-rejection column.
Accepted structural entries are negative infinity. Rejected structural entries are positive infinity.
Rejected performance rows contain positive infinity in every column.
The physical rejection signal remains decisive when performance limits have any direction.
Use `into_mapping_response()` to supply the shared core mapping adapters.

## Tube section properties

`tube_section_properties(radius, thickness)` returns the section values that the tube evaluators use.
The inputs are arrays of equal shape and any dimension. The function does not broadcast.
Each entry pair is one tube with outer radius `r` and wall thickness `t`.

```rust
use designopt_truss::tube_section_properties;
use ndarray::array;

let radius = array![0.03, 0.03, 0.03];
let thickness = array![0.003, 0.03, 0.04];
let sections = tube_section_properties(radius.view(), thickness.view())?;
assert!((sections.area[0] - 5.372123437638545e-4).abs() < 1e-18);
assert_eq!(sections.geometry_deficit[1], 0.0); // A solid bar is a valid section.
assert!(sections.area[2].is_nan()); // A wall thicker than the radius has no section.
assert!(sections.geometry_deficit[2] > 0.0);
# Ok::<(), designopt_truss::TrussError>(())
```

- `geometry_deficit` is `t-r`. A value at or below zero is a valid section.
  A radius or thickness that is NaN, infinite, zero, or negative is an invalid primitive dimension. Its deficit is positive infinity.
- `area` is `pi*t*(2*r-t)`, the outer circle minus the inner circle in factored form.
  The factored form avoids the cancellation of two nearly equal squared radii for a thin wall.
- `moment_of_inertia` is the second moment of area about a diameter, `area*(r*r+(r-t)*(r-t))/4`.
- Invalid sections get NaN (unavailable) area and second moment of area.

A valid section whose area or second moment of area is not positive and finite returns `TrussError::Numerical`.
For example, `r = 1e155` and `t = 1e-155` give the finite area `2*pi` and an overflowing second moment of area.
An infinite second moment of area would give a compressed bar zero buckling demand, so it is never returned.

## Topology catalogues

A truss topology is the layout of a truss: node positions, connectivity, supports, and loads.
A movable coordinate is a node coordinate that a design chooses. The base positions hold NaN there.
"Planar" topologies have two coordinates per node and "spatial" topologies three.
The number before `-bar` counts the bars. The number before `-coordinate` counts the movable coordinates.
Three infallible functions return new records of fixed teaching data:

| Function | Names | Record |
| --- | --- | --- |
| `truss_topology` | `TrussTopologyName::ALL`: `2-bar-planar`, `4-bar-planar`, `2-coordinate-planar`, `6-bar-planar`, `18-bar-planar`, `38-bar-planar`, `12-bar-spatial`, `21-bar-spatial`, `39-bar-spatial`, `crane-jib` | `TrussTopology`: base definition, `initial_design`, `design_space`, `figure_size_multiplier`, `camera_position` |
| `bar_property_truss_study` | `BarPropertyTrussStudyName::ALL`: the eight library entries without `2-coordinate-planar` and `crane-jib` | `BarPropertyTrussStudy`: fixed-node definition, `maximum_iterations_per_phase`, `growth_rate`, `trimming_passes` |
| `movable_node_truss_study` | `MovableNodeTrussStudyName::ALL`: `2-coordinate-planar`, `4-coordinate-planar`, `16-coordinate-planar`, `36-coordinate-planar`, `9-coordinate-spatial`, `18-coordinate-spatial`, `36-coordinate-spatial` | `MovableNodeTrussStudy`: definition, bar properties, `TrussUnits`, start, two design spaces, and study settings |

Each name enum has `name()` and `from_name()` with one stable spelling and no aliases.
An unknown name is an input error whose message lists the valid names.
The library and the bar-property studies use metres and newtons with a 60 kN load. The crane jib carries 12 kN at its tip.
The movable-node studies read the library coordinates as millimetres and use `mm`, `N`, `kg`, `MPa`, `kg/mm^3`, `mm^2`, and `mm^4`.
The bar-property `4-bar-planar` entry places node 1 at (1, 0), not at the library start (1, 0.5).
`36-coordinate-spatial` divides every coordinate of `39-bar-spatial` by 5 and carries 50 N.
Supports are zero prescribed displacements from `prescribed_displacements_from_mask`.

The movable coordinates are node-major: every coordinate of the first movable node, then the next node.
`initial_design`, the design spaces, and the columns of `evaluate_movable_node_truss` use this order.
Every entry is rigid at its start, and every start lies inside its design spaces.
The values are teaching benchmarks, not optimized designs.

```rust
use designopt_truss::{
    MovableNodeProperties, TrussTopologyName, evaluate_movable_node_truss, truss_topology,
};
use ndarray::Axis;

let topology = truss_topology(TrussTopologyName::TwelveBarSpatial);
assert_eq!(topology.initial_design.len(), 9);
let designs = topology.initial_design.clone().insert_axis(Axis(0));
let properties = MovableNodeProperties::new(1e-4, 210e9);
let result = evaluate_movable_node_truss(designs.view(), &topology.definition, &properties)?;
assert_eq!(result.physical_feasibility[[0, 0]], f64::NEG_INFINITY);
# Ok::<(), designopt_truss::TrussError>(())
```

The study settings are plain values, because this crate does not depend on `designopt-sso`.
`trimming_passes` holds the SSO spelling (`single` or `reduced`). Convert it with `designopt_sso::TrimmingPasses::from_name`.
Pass `maximum_iterations_per_phase` to both SSO phase limits.
The combined displacement-and-mass study uses the displacement design space and growth rate.
`camera_position` is a viewpoint in data coordinates for spatial figures. `figure_size_multiplier` scales a requested figure size.
With `d = camera_position - target` and `target` the center of the plotted nodes, the azimuth is `atan2(d_y, d_x)`
and the elevation is `atan2(d_z, hypot(d_x, d_y))`. These angles give the viewpoint exactly only with equal axis scaling.

## Failure types and numerical limits

`TrussError::InvalidInput` reports malformed shapes, nonfinite source data, or invalid mechanical property domains.
`TrussError::DesignRejected` reports unresolved lengths, mechanisms, numerical positive-definiteness failure, numerical singularity, or failed equilibrium checks.
`TrussError::Numerical` reports out-of-range derived arithmetic or sparse-backend resource failure.
Batch evaluators catch only `DesignRejected`. They propagate input and numerical failures.
Shared tube geometry failure aborts the call because every row uses that geometry.
Movable geometry failure rejects its own row.

Use ordinary engineering magnitudes in double precision.
Derived area, stiffness, inertia, Euler load, and responses must remain representable in their required domains.
No automatic unit conversion or material nonlinearities are included.
Truss figures are in `designopt-plotting` (`truss_diagnostic_svg`, `truss_structure_svg`). This crate draws nothing.
The Rust API has no compatibility aliases for older interfaces.

## Native examples and local checks

From `designoptrs`, run:

```text
cargo run -p designopt-truss --example two_bar_tubes
cargo run -p designopt-truss --example braced_bridge
cargo test -p designopt-truss --tests
cargo clippy -p designopt-truss --all-targets -- -D warnings
```

Use the repository's compiler and environment paths specified in `../../PORTING.md`.
The tests use analytic bars, explicit rejected structures, geometry updates, tube measures, and movable-node rejection.
A heterogeneous 500-node chain checks serial compliance and sparse storage.
Small braced lattices compare sparse results with an independently assembled native dense reference.
The dense reference exists only in tests. Production analysis stays sparse.
No Python execution is needed for any check.
