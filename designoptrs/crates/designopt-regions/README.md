# designopt-regions

`designopt-regions` holds the candidate region geometry of component solution spaces:
boxes, convex hulls, half-space (planar) regions, corner-removal regions, and custom regions.
You can fit a region, classify points, apply cuts, draw samples, and measure the region.
You can use all these operations without adding [`designopt-sso`](../designopt-sso/README.md) to your project.

Every operation reports its evidence and its work, and a geometry failure never becomes an empty result.
The crate is plain Rust: it calls no Python, Qhull, or C or C++ geometry library.

## Install

```shell
cargo add designopt-regions designopt-core ndarray@0.17
```

## Fit, classify, and measure a hull

```rust
use designopt_core::DesignBox;
use designopt_regions::{
    CandidateRegion, ConvexHullRegion, GeometryWorkPolicy, MeasureOptions, RegionResult, estimate_measure,
};
use ndarray::array;

fn main() -> RegionResult<()> {
    let domain = DesignBox::new(array![0.0, 0.0], array![2.0, 2.0])?;
    // The rows labeled inside span a triangle. The last row is outside.
    let samples = array![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [1.5, 1.5]];
    let inside = array![true, true, true, false];
    let policy = GeometryWorkPolicy::default();
    let hull = ConvexHullRegion::fit(domain, samples.view(), inside.view(), &policy)?;
    let labels = hull.classify(array![[0.5, 0.5], [1.5, 1.5]].view())?.is_inside;
    let area = estimate_measure(&hull, &MeasureOptions::default(), &policy)?;
    println!("{labels} area={:.3}", area.value.unwrap_or(f64::NAN)); // [true, false] area=2.000
    Ok(())
}
```

## Choose a region

| Region | Type | When to use it |
| --- | --- | --- |
| Box | `BoundingBoxRegion` | Independent ranges per variable. The cheapest region to fit, sample, and communicate. |
| Convex hull | `ConvexHullRegion` | A convex good set that a box describes poorly, in few dimensions. The facet count grows fast with the dimension. |
| Planar region | `PlanarRegion` | A box cut by half-spaces: convex shapes with few cuts, also in more dimensions. |
| Corner removal | `CornerRemovalRegion` | A box with axis-aligned corners removed. The region can be nonconvex or disconnected. |
| Custom region | `DynamicRegion`, `analytical_region` | Your own membership rule, such as an analytical score. |

`Region` holds any of these, and the `CandidateRegion` trait gives their shared queries.
The point-matrix functions `compute_convex_hull`, `find_convex_hull_facet_normal_inside`,
`is_in_convex_hull_with_facet_normal`, and `is_in_convex_hull_linear_programming` work on a plain point matrix,
without a domain or labels. The linear-programming test also handles point sets of lower dimension, such as a segment.

## Concepts

- Membership labels are authoritative. Scores only rank points, and they need not be physical distances.
- A region fits labeled sample rows (its evidence). Evidence does not certify that designs between samples are good.
- A region has three boxes with different roles. `membership_box` certifies that every member lies inside it.
  `sampling_box` only bounds sampling proposals: options can widen or tighten it, and a custom region's box
  need not contain every member. `plot_envelope` only sets the plot extent.
- Trimming proposals (`planar_trimming_candidates`, `corner_removal_candidates`) return a cut and its actual removal mask.
  Keep labels state preferences: a cut can still remove a preferred row, so a caller checks the mask.

## Capabilities

| Capability | Entry points | Notes |
| --- | --- | --- |
| Sampling | `sample_rejection`, `sample_hit_and_run` | Rejection gives independent uniform rows. Hit-and-run gives a Markov chain for small acceptance rates. |
| Measure | `estimate_measure` | Exact when the geometry allows it, otherwise Monte Carlo with a Wilson interval. |
| Comparison | `geometry_change`, `describe_geometry` | The change between two regions, for convergence tests. |
| Work limits | `GeometryWorkPolicy` | Caps facets, cells, combinations, and linear programs. A cap gives `WorkLimit`, never a cheaper geometry. |

The API documentation (`cargo doc -p designopt-regions --open`, or [docs.rs](https://docs.rs/designopt-regions))
holds the algorithm of each region type, and every option, default, and status.

## Learn more

- [DesignOptRs examples](../../examples/README.md): `convex_hull_membership`, `candidate_region_growth_and_update`,
  `trimming_proposals`, and `tutorial_09_component_solution_space`.
- [CONTRIBUTING.md](../../CONTRIBUTING.md) explains the local tests.
