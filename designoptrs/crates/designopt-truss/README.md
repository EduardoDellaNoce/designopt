# designopt-truss

`designopt-truss` analyzes pin-jointed trusses in any spatial dimension and turns them into requirement models.
A design row becomes performance measures and physical feasibility deficits, so the solution space crates can
optimize truss designs. A design that has no valid structure, such as a mechanism, is rejected with a typed
signal instead of a misleading number. The solve is sparse, native Rust, with no Python, BLAS, or LAPACK.

## Install

```shell
cargo add designopt-truss
```

## Solve one truss

A support entry is finite for a prescribed displacement and NaN for a free coordinate.

```rust
use designopt_truss::{TrussModel, analyze_truss};
use ndarray::array;

let model = TrussModel::new(
    array![[0.0], [2.0]],       // Node coordinates.
    array![[0, 1]],             // Zero-based bar endpoints.
    2.0,                        // Area.
    100.0,                      // Young's modulus.
    array![[0.0], [10.0]],      // Applied nodal force.
    array![[0.0], [f64::NAN]],  // Node 0 fixed, node 1 free.
)?;
let result = analyze_truss(&model, None)?;
assert!((result.displacements[[1, 0]] - 0.1).abs() < 1e-12);
assert!((result.axial_force[0] - 10.0).abs() < 1e-12); // Tension is positive.
assert!(!result.conditioning_warning);
# Ok::<(), designopt_truss::TrussError>(())
```

Use consistent units throughout a model. The result also holds reactions, strain, stress, the condition number,
and the equilibrium backward error.

## Evaluate a batch of designs

A topology from the catalogue gives a definition, a start, and a design space. A movable-node evaluator then
returns one row of performance and physical feasibility per design.

```rust
use designopt_truss::{
    MovableNodeProperties, TrussTopologyName, evaluate_movable_node_truss, truss_topology,
};
use ndarray::Axis;

let topology = truss_topology(TrussTopologyName::TwelveBarSpatial);
let designs = topology.initial_design.clone().insert_axis(Axis(0)); // One design row.
let properties = MovableNodeProperties::new(1e-4, 210e9); // Area and Young's modulus.
let result = evaluate_movable_node_truss(designs.view(), &topology.definition, &properties)?;
// Negative infinity in the structural-rejection column: the structure is valid.
assert_eq!(result.physical_feasibility[[0, 0]], f64::NEG_INFINITY);
# Ok::<(), designopt_truss::TrussError>(())
```

## Capabilities

| Task | Entry points | When to use it |
| --- | --- | --- |
| Analyze one structure | `analyze_truss`, `analyze_truss_with_options` | One model. The options keep diagnostics and select the condition method. |
| Analyze many load or property cases | `prepare_truss_geometry`, then `analyze_truss(&model, Some(&geometry))` | Fixed geometry with changing areas, moduli, loads, or support values. The geometry, the rigidity check, and the sparse pattern are computed once. |
| Size tube bars | `evaluate_truss_bar_properties`, `evaluate_truss_bar_properties_fixed_material` | Design rows of radius, wall thickness, and modulus (and material) per bar. Gives displacement, mass, stress ratios, and Euler buckling ratios. |
| Move nodes | `evaluate_movable_node_truss`, `movable_node_positions` | Design rows that place the NaN coordinates of a definition. |
| Size bars and move nodes together | `evaluate_truss_bar_properties_movable_nodes` | Tube rows plus node coordinates, with materials that can depend on the modulus and an optional local (thin-shell) buckling ratio. |
| Tube section values | `tube_section_properties` | Area and second moment of area of hollow circular sections. |
| Teaching geometries | `truss_topology`, `bar_property_truss_study`, `movable_node_truss_study` | Named planar and spatial trusses with starts, design spaces, and study settings. |

Each evaluator has a `_with_options` form. `TrussEvaluationOptions` keeps per-row diagnostics, solves rows on
several threads (`workers`), selects the condition method, and decides how a nonfinite material value counts.
More threads never change a result.

## Result signals

- `TrussError::InvalidInput` is a malformed shape or an invalid domain. `TrussError::Numerical` is an arithmetic or
  backend failure. Both abort a batch.
- `TrussError::DesignRejected` is a structure with no accepted response: an unresolved bar length, a mechanism, or
  failed equilibrium. A batch evaluator turns it into a rejected row: positive infinity in every performance column
  and in the structural-rejection column. An accepted row has negative infinity there. A fixed geometry that every
  row shares, such as a mechanism of the base truss, fails the whole call instead.
- `TrussResult::conditioning_warning` is true when the stiffness condition exceeds `1e12`. The result is then
  accepted but sensitive to its inputs.

The crate documentation explains the mechanical model, the solve steps, and the rank and equilibrium tests.
Build it with `cargo doc -p designopt-truss --open`.

## Examples

From `designoptrs`:

```shell
cargo run -p designopt-truss --example two_bar_tubes
cargo run -p designopt-truss --example braced_bridge
```

The [DesignOptRs examples](../../examples/README.md) optimize truss solution spaces.
`designopt-plotting` draws the structures (`truss_structure_svg`, `truss_diagnostic_svg`).
