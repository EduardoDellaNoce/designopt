# Latin hypercubes and bounded modified Lloyd relaxation

`sample_latin_hypercube_with_options` generates finite sample rows inside a `DesignBox`.
Fixed coordinates stay exact. Random generation uses the caller's explicit Rust random-number generator.
Seeded calls replay the native method. They do not promise NumPy trajectories.

The default method uses one randomly jittered sample in each coordinate stratum.
It generates one candidate and applies no optimization.
These defaults remain unchanged when Lloyd relaxation is available.

## Initial stratification and candidate selection

Strength one puts one sample in each equal-width interval of each free coordinate.
Strength two first balances every pair of coarse coordinate symbols.
It requires `count = p * p`, where `p` is prime, and at most `p + 1` free coordinates.
Fixed coordinates do not count toward that dimension limit.

`scramble = false` uses stratum midpoints instead of random positions within strata.
The caller still controls the random permutations.
`iterations` selects the number of independent candidates. It must be positive.

The `None` criterion retains the first candidate.
`Maximin` selects the largest minimum Euclidean distance in free unit coordinates.
`Correlation` selects the smallest largest absolute column correlation.
These comparisons occur after the requested optimization.

An absent optimization selects coordinate descent for maximin and correlation criteria.
An explicit `LatinOptimization::None` disables that automatic choice.
Coordinate descent swaps two entries in one column when centered discrepancy decreases.
Those swaps preserve the coordinate strata.
A swap changes only the terms that contain the two swapped rows.
The search therefore tests each proposed swap by its exact discrepancy change, at cost `O(n d)` for `n` samples and `d` free coordinates.
The full formula, at cost `O(n^2 d)`, gives the start value and the reported final value.

## Modified Lloyd behavior

Select `LatinOptimization::Lloyd(LloydOptions::default())` to relax each candidate before ranking it.
`relax_lloyd_unit` also accepts an existing matrix directly.
Its input and output have one site per row in the inclusive unit cube.
Positive sample matrices need at least two columns. One-dimensional Lloyd requests are invalid.
Empty matrices and boxes without free coordinates return explicit no-work results.

Each complete iteration constructs finite vertices of the unbounded Voronoi cells.
A Voronoi cell contains positions nearest to its generating site.
An independent set of `d + 1` sites defines a possible finite vertex in `d` dimensions.
Its circumcenter is a vertex when no other geometry site lies strictly inside its circumsphere.
In two dimensions, incremental Delaunay triangulation splits containing faces or edges and extends the visible convex hull.
Strictly illegal edges are flipped.
Orientation and empty-circle predicates use rounding-error filters and exact-sign floating-expansion fallbacks.
Unsafe predicate exponent ranges return `NumericalGeometry`.
A mesh certificate checks the triangulated-disk count, all distinct sites, shared-edge sides, and one convex hull cycle.
Triangle circumcenters are verified against all geometry sites.
Complete cocircular incidence merges each shared finite vertex.
Higher dimensions retain exhaustive independent `(d + 1)`-site enumeration.
The method records each cell's incident vertices.
This is deterministic geometric construction. It does not estimate cells through random sampling.

The target for a site is the arithmetic mean of its distinct finite cell vertices.
This is SciPy's modified Lloyd target. It is not the volume centroid of a clipped cell.
Infinite rays have no finite vertex. Cells without finite vertices keep their original site.
Finite vertices can lie outside the unit cube. The method never clips them.

The proposal is `site + relaxation * (vertex_mean - site)`.
It replaces the site only when every proposed coordinate is finite and in `[0, 1]`.
An outside proposal leaves the original site unchanged. It does not project onto a boundary.

The relaxation for zero-based iteration `i` is `0.9 + 10^(-i / maximum_iterations)`.
The first coefficient is therefore `1.9`, following the SciPy implementation.
After a complete update, the method computes the minimum pairwise L1 distance.
L1 distance is the sum of absolute coordinate differences.
It stops when the absolute change in that minimum is strictly less than `tolerance`.
The default tolerance is `1e-5`. The default iteration cap is ten.
A zero tolerance disables this stopping test, including when the distance does not change.

This test measures one distance statistic. It does not certify a centroidal optimum or equal spacing.
Relaxation can reduce discrepancy quality or separation. It can remove Latin strata and strength-two balance.
Candidate ranking does not restore those properties.

## Geometry conventions and source limits

`LloydVoronoiMode::ScipyMeanSite` is the default.
It adds the sample mean as a geometry-only site during each tessellation.
It does not return or move that added site.
This reproduces the unjoggled mean-site limit observed with SciPy's default Qhull `QJ` and `Qz` options.
Those Qhull options perturb degenerate inputs and add a lifted point at infinity.
The native method does not reproduce Qhull's random perturbation or its degenerate topology choices.
Exact agreement with SciPy trajectories is therefore not promised.
Regular source fixtures are compared numerically during qualification.

`LloydVoronoiMode::InputSites` uses only the supplied sites.
It constructs their ordinary, unjoggled Voronoi geometry.
Both modes use actual finite vertices and the same update and boundary rules.

Empty-sphere and coincident-vertex tests use `geometry_tolerance`, which defaults to `1e-12`.
This relative allowance must lie in `[0, 1e-4]`.
Exactly singular bases are skipped.
Nonsingular bases below `minimum_reciprocal_condition` cause a numerical termination.
That threshold defaults to `1e-12` and must lie in `[0, 1]`.
Unreliable vertex incidence also causes a numerical termination.
These checks preserve the last complete sample instead of guessing a topology.

## Explicit resource limits

Above two dimensions, exhaustive geometry grows with the number of `(d + 1)`-site combinations.
It can be expensive even when few finite vertices exist.
The planar route avoids enumerating every three-site combination.
It locates each new site by walking across triangles from the last created triangle, not by scanning all triangles.
Its all-site circumcenter verification still grows with the number of geometry sites and triangles.
No new geometry dependency or external executable is required.
The implementation uses the existing native linear-algebra dependency.

`maximum_geometry_work` defaults to `50_000_000` per candidate.
Five operation classes consume this hard cap:

- A planar orientation or empty-circle topology predicate, including its exact-sign fallback when needed.
- A tested site basis, including its linear-algebra checks.
- An empty-sphere or incidence test against a geometry site.
- A comparison against a stored vertex.
- A pairwise L1 distance for the stopping statistic.

`LloydWork.triangulation_tests` counts the planar topology predicates.
`LloydWork.total` includes this counter and the other four charged operation counters.
One operation has dimension-dependent arithmetic cost. This is not a floating-point-operation or wall-time cap.
Input validation, sample copying, and proposal arithmetic are outside these counters.
Above two dimensions, the method first checks whether one basis test per combination can fit the remaining cap.
It can stop before enumeration when that lower bound already exceeds the cap.
This binomial preflight does not apply to the planar route.

A qualified 1,000-site, two-dimensional, one-step fixture used 3,872,141 charged operations and retained 1,981 finite vertices.
It completed within the unchanged default work cap.
These counts describe that fixture. They do not guarantee work or runtime for other site configurations.

`maximum_vertices` defaults to `100_000` distinct vertices per tessellation.
Zero work, vertex, or iteration caps are valid explicit limits.
They do not imply convergence.

An interrupted tessellation never updates the returned sample.
The method also discards proposals when the subsequent distance calculation cannot finish within the cap.
The result always contains the last complete committed sample.
Work counters include attempted work from discarded iterations.
There is no automatic approximate fallback.

## Results and optional evidence

`LloydResult.termination` distinguishes the tolerance test, iteration cap, work cap, vertex cap, and geometry failures.
`converged` is true only for `ToleranceSatisfied`.
`detail` explains incomplete geometry when an explanation is available.
`iterations` counts complete committed updates.
The initial and final minimum L1 distances are optional when no complete calculation was performed.
`elapsed_seconds` records actual wall time.

`retain_history` keeps completed-iteration records and their actual unit samples.
`history_stride` defaults to one. It retains iteration one, stride multiples, and the latest complete iteration.
`history_limit` optionally limits the number of recent records. A supplied limit must be positive.
These controls change evidence retention, not the numerical trajectory.

`retain_geometry` keeps actual sites, finite vertices, cell incidence, vertex means, and proposed positions.
It defaults to false.
The last attempted geometry can be partial.
Its `complete` field means finite-vertex construction finished.
Its `committed` field means the proposals passed the remaining work checks and became an output iteration.
Rejected outside proposals remain available as evidence.

The enclosing `LatinHypercubeResult` exposes the selected candidate's `lloyd` result in free unit coordinates.
`lloyd_free_coordinates` maps those columns to the original physical box coordinates.
`lloyd_work` sums actual work over every candidate.
`lloyd_terminations` retains every candidate's stop reason even when candidate history is disabled.
Each candidate has its own geometry cap. The aggregate can therefore exceed one candidate's cap.
Physical samples remain in `samples`. Optional candidate history also contains physical samples.

## Native use

```rust
use designopt_core::{
    DesignBox, LatinHypercubeOptions, LatinOptimization,
    sample_latin_hypercube_with_options,
};
use ndarray::array;
use rand::{SeedableRng, rngs::StdRng};

let bounds = DesignBox::new(array![-2.0, 5.0], array![2.0, 9.0])?;
let mut rng = StdRng::seed_from_u64(17);
let options = LatinHypercubeOptions {
    optimization: Some(LatinOptimization::Lloyd(Default::default())),
    ..Default::default()
};
let result = sample_latin_hypercube_with_options(&bounds, 16, &mut rng, &options)?;
assert_eq!(result.samples.dim(), (16, 2));
assert!(result.lloyd.is_some());
# Ok::<(), designopt_core::DesignOptError>(())
```

## Source contract

The behavior follows the DesignOptPy `core/sampling.py` choice of SciPy's `optimization="lloyd"`.
The update, boundary rejection, decay formula, defaults, and strict L1-change test follow
[SciPy's primary implementation](https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_qmc.py).
The source-specific geometry comparison also used installed SciPy 1.16.0.
The product and its Rust behavior tests do not require Python or SciPy.

The [SciPy Latin-hypercube documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html)
states that optimization is post-processing and can lose sample properties.
The native API makes geometry convention, numerical allowances, resource caps, and incomplete results explicit.

## Change notes

- 2026-10-23: Add certified planar Delaunay construction with filtered exact-sign predicates and charged topology work.
- Higher dimensions retain exhaustive independent site-basis enumeration and its binomial work preflight.
- 2026-10-22: Added native modified Lloyd relaxation, bounded finite-vertex construction, and optional actual geometry diagnostics.
- Existing Latin generation, candidate criteria, and coordinate-descent defaults remain unchanged.
