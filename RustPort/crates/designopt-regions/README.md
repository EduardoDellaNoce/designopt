# Native candidate regions

`designopt-regions` defines native geometry, evidence, trimming proposals, and sampling.
It uses `f64` and `ndarray` 0.17. Each matrix row is one sample.
It does not call Python, Qhull, or C/C++ geometry libraries.

## Query contract

`CandidateRegion` provides these operations:

- `bounds()` returns the positive-width outer design domain.
- `membership_box()` returns optional certified containing bounds for accepted points.
- `sampling_box()` returns a uniform-proposal envelope. It need not contain all accepted points of custom regions.
- `classify(samples)` returns aligned `is_inside` and `score` arrays.
- `definition()` returns optional retained sample evidence.
- `exact_measure(policy)` returns an exact geometric measure when available.
- `expanded(rate, policy)` returns grown geometry when that capability is available.

Membership labels are authoritative. Built-in inside scores are nonpositive.
General custom query scores can follow their own boundary convention. NaN scores are invalid.
Scores rank points. They need not be physical distances.
All public numerical methods check coordinate dimensions and finite design values.
Outer domain spans must be finite and positive. Candidate boxes can contain fixed coordinates.
An unfitted box, planar, or corner constructor already defines its declared bounded geometry.

The membership box can contain outside points.
The safe trait default is `None`. Every built-in bounded region explicitly returns `Some`.
An absent certificate cannot be replaced by declared bounds or proposal bounds.
Disjoint membership boxes prove that region intersections are empty.
Overlapping membership boxes do not prove a nonempty region intersection.

`RegionDefinition` stores finite rows, geometric or supplied fit labels, and shape evidence.
Hull shape evidence marks every hull vertex. Other default shape masks mark coordinate extrema.
Planar and corner evidence uses the region's actual membership rule.
Model satisfaction and geometric membership remain separate concepts.
`Region::with_evidence` attaches geometrically classified rows without refitting the region.
Hull evidence also retains actual hull vertices as shape rows.
`BoundingBoxRegion::from_box` retains its lower and upper corners for later shape completion.

## Dynamic and analytical geometry

`Region::Dynamic` preserves a real custom provider through query, growth, trimming, and retained history.
See [DYNAMIC_REGIONS.md](DYNAMIC_REGIONS.md) for provider, snapshot, analytical score, payload, and registry contracts.
The retained provider is frozen. Every mutable operation runs on a fallibly detached working copy.
Clone failures and callback failures remain errors. Shared mutable geometry cannot rewrite old snapshots.

`analytical_region` evaluates an actual detached score provider.
Optional proposal-box intersection controls whether it has a certified membership box.
Without intersection, accepted points can lie outside both declared and proposal bounds.
This query-only constructor does not advertise component initialization, growth, trimming, or proof capabilities.

`sample_region` selects an advertised direct provider, otherwise declared rejection sampling.
Rejection sampling is restricted to its proposal box. This does not establish uniform sampling over a larger total set.
Dynamic hit-and-run needs complete line geometry. An envelope alone cannot supply it.
Generic total measure estimation samples a certified finite membership box.
Without that certificate or a measure provider, total measure remains unavailable.

Provider comparisons use `GeometryMetric::ProviderDefined` and an explicit metric name.
`native_work_applicable=false` states that native solver counters do not describe provider work.
Provider work and numerical tolerances remain optional. Missing evidence does not become zero work.
`geometry_change` extracts a scalar through the same provider dispatch as `geometry_change_evidence`.
Incomplete evidence returns its typed unavailable status. Callback failures keep their original operation and message.
Unknown or dynamic geometry has no reusable cache identity unless it supplies a complete dependency key.

Serialization exports copied metadata, capability declarations, and registry dependencies.
It omits executable callbacks. Restoration uses an explicit registry and can fail when geometry data is insufficient.

## Concrete geometry

### Bounding box

`BoundingBoxRegion::fit` takes coordinate extrema of rows labeled inside.
The fitted box includes every selected row and can include rejected rows between those extrema.
Membership includes every face. Its ambient measure is the product of side lengths.
Growth moves each face by `rate * domain_width` and clips it to the outer domain.

### Convex hull

`ConvexHullRegion::fit` constructs a real full-dimensional convex hull in any positive dimension.
It normalizes coordinates by the outer domain widths before fitting.
The defining steps remain visible in `src/hull.rs`:

1. Select an affine-independent simplex using pivoted orthogonal residuals.
2. Orient its boundary facets away from a fixed interior point.
3. Insert each remaining point.
4. Remove facets visible from that point.
5. Connect the point to the visible boundary's horizon ridges.
6. Check closed boundary topology and containment of all selected evidence.
7. Sum simplex cones from the interior point to calculate volume.

A facet is a flat boundary simplex. A ridge is a shared boundary between facets.
Visibility means that a point lies outside a facet's supporting half-space.
The horizon separates visible facets from retained facets.
An affine-independent simplex spans all design coordinates.

The implementation uses a singular-value decomposition to find each facet normal.
Rank-deficient evidence, unreliable facets, and failed consistency checks return unavailable geometry.
The implementation never substitutes a bounding box for a hull.
Nearly degenerate evidence can be unavailable in double precision.
High dimension can require many boundary facets.

Hull growth moves vertices away from their centroid in unit-domain coordinates.
Each step stops at its first outer-domain face.
Refitting includes original and moved vertices, so growth contains the prior hull.

### Planar region

`PlanarRegion` intersects an explicit containing envelope with retained half-spaces.
A half-space includes a plane and all points on one side.
For each `PlanarCut`, retained points satisfy
`(point - anchor) dot (inward_normal / normalization) >= 0`.
Zero normalization entries become one. Signed normalization changes the retained direction.
Default membership applies a local floating-point allowance for each point/cut pair.
The projection forms the scaled direction before multiplying physical displacement.
This order preserves small representable deficits when normal and scale are both large.
A nonzero product lost to underflow returns unavailable arithmetic instead of false boundary membership.
Optional variant scores use core geometric-mean margins and positive-deficit norms.

Batch classification validates query coordinates once and reuses each cut's scaled direction.
The direction cache stores `cut_count * dimension` floating-point values for that call.
Point and cut order, projection arithmetic, and numerical checks remain unchanged.

`vertices(policy)` enumerates combinations of boundary planes and solves their intersections.
It checks the complete intersection count before enumeration.
It verifies every retained vertex against every half-space.
Exact duplicate or opposite normals identify dependent combinations.
Other poorly conditioned combinations return unavailable geometry.
`convex_hull(policy)` builds a real hull from those vertices.
Empty or lower-dimensional intersections cannot produce a full-dimensional hull.

General planar `exact_measure` returns `None`; `estimate_measure` supplies a Monte Carlo estimate.
Call `convex_hull` explicitly when exact vertex-based volume is needed and the geometry is available.
This avoids treating an empty estimate as an empty-set proof.

Planar growth expands the envelope and moves anchors opposite their scaled inward normals.
Anchors are plane parameters. They can lie outside the design domain.
The implementation does not clip their coordinates, because clipping can tighten a mixed-direction plane.

### Corner removal

`CornerRemovalRegion` removes open axis-aligned orthants from an explicit envelope.
An orthant extends from an anchor in one selected direction on every coordinate axis.
`true` removes above an anchor coordinate. `false` removes below it.
Every directed inequality must be strict before the point is removed.
Equality on any face remains inside.

`prune_corner_cuts` removes duplicate and dominated orthants with equal directions.
`exact_measure` partitions coordinate intervals at every anchor, then tests each resulting cell.
Membership is constant within each cell. Boundary faces have zero ambient measure.
The policy checks the complete cell count before cell enumeration.
Growth moves each removed orthant away from the retained region and expands the envelope.
The removed set can only shrink inside the outer domain.

## Trimming proposals

`planar_trimming_candidates` uses every preferred keep reference and its centroid by default.
Optional reference modes use all rows, keep extrema, or only the centroid.
Restricted modes cost less work and can miss useful cuts.
The nearest allowed retained-side projection limits plane displacement.

`corner_removal_candidates` examines every `2^dimension` orientation by default.
`CornerSearch::Away` explicitly selects one direction away from the keep centroid.
It costs less work and can miss an orientation with lower preferred-row loss.
Each sample's largest signed normalized difference identifies its limiting face.
The nearest allowed evidence on that face limits anchor displacement.

Both methods return the actual removal mask and its defining cut.
Keep labels express preferences. They do not guarantee survival under every proposal.
Slack zero uses all allowed displacement. Slack one leaves the target on the retained boundary.
A proposal can therefore retain its requested target.

`Region::apply_trimming` stores planar/corner cuts directly.
Boxes and hulls refit from retained labels.
A refit can retain rows that a proposal mask removed.
Coordinators must check actual post-fit membership before accepting a cut.
`Region::apply_trimmings` applies several selected cuts together.
Planar and corner regions insert every concrete cut. Boxes and hulls refit once from retained labels.
An empty cut list only refreshes evidence. It does not change the geometry.
The method validates each cut's coordinate dimension before applying it.

## Sampling and measure

`sample_uniform` draws independent uniform box rows, including fixed coordinates.
`sample_rejection` rejects proposal-box rows outside the region.
Its accepted rows are independent uniform region samples when the proposal box contains the region.
An empty or zero-measure region can require unlimited work when callers disable every cap.
Use explicit proposal or batch limits when this is possible.

`sample_hit_and_run` uses a seeded feasible point and repeated random line transitions.
This is a Markov chain: each new point depends on the current point and fresh randomness.
Gaussian directions are isotropic in unit-domain coordinates.
Box, hull, and planar inequalities clip the line chord.
Corner cuts subtract every removed interval, including disconnected intervals.
The next position is uniform over all retained line intervals.
Every returned row passes actual region membership.
Finite burn-in and thinning do not prove mixing, uniform marginal output, or independent samples.
Direction and seed-search limits remain explicit.

Sampler results contain actual work counts, termination, partial rows, and optional history.
A work-limited result never reports `Complete` unless it filled the requested output.

`estimate_measure` prefers exact geometry by default.
Otherwise, it samples the proposal box with a local deterministic generator.
The estimate equals proposal volume times the inside fraction.
The result includes actual sample count, inside count, and binomial standard error.
The standard error is an uncertainty estimate, not a guaranteed bound.
Zero hits give zero estimated measure; they do not prove an empty region.
The default count is 10,000 and the default membership cap is 100,000.
The method checks the full requested count first. It never silently lowers that count.
Caller random state is not used or changed.

## Geometry comparisons

`geometry_change` compares matching-domain regions under an explicit `GeometryWorkPolicy`.
`geometry_change_evidence` also returns availability, metric identity, and actual reconstruction/solver work.
Invalid inputs return errors. An unavailable comparison has `change=None` and `complete=false`.

Two boxes use the qualified core maximum normalized endpoint displacement.
A nonzero displacement lost during normalization produces unavailable arithmetic, never complete zero change.

Other convex candidates use symmetric L-infinity Hausdorff distance of their nominal bounded sets.
L-infinity distance is the largest absolute coordinate difference.
The defining algorithm is:

1. Normalize actual bounds, hull vertices, and plane equations by the common outer domain.
2. Keep planar coefficients, domain spans, and fixed-coordinate elimination as exact rational values.
3. Reconstruct planar vertices from every exactly independent combination. Classify intersections against exact nominal inequalities.
4. Validate the projected solver model when coefficient conversion changes an inequality or coordinate bound.
5. For every source vertex, minimize its largest coordinate difference from a point in the target set.
6. Require a complete native linear-program optimality result under 1e-9 feasibility and optimality tolerances.
7. Take the largest distance in each direction, then the larger directed result.

Distance to a convex set is a convex function. Its maximum over a source polytope occurs at a source vertex.
Planar reconstruction uses exact rational elimination on the finite defining binary values.
Exactly dependent normals do not define isolated vertices. Full-rank poorly conditioned systems remain unavailable.
The exact model includes domain translation, domain spans, plane coefficients, offsets, and fixed-coordinate contributions.
This preserves small residuals between large cancelling terms and avoids amplified error in nearly opposing planes.
An unrepresentable nonzero residual remains unavailable arithmetic.

The distance solver needs binary64 inequalities. Their successful solve alone cannot certify the original planar set.
When conversion changes a defining value, the comparison also reconstructs the complete projected-model vertices exactly.
It sorts both unique vertex arrays lexicographically and checks every paired coordinate with exact arithmetic.
Each pair must differ by at most `1e-9 / 16` in domain coordinates.
The pairing supplies a point within that distance for every vertex in each direction.
Convex combinations preserve this bound. Thus the two bounded convex sets have at most that Hausdorff error.
This is a deterministic geometry certificate. It uses neither sampled equality nor a containing-box approximation.
Different vertex counts, failed pairings, or changed emptiness produce `ArithmeticUnavailable` with no distance value.
Lexicographic pairing is sufficient rather than necessary. It can reject a close geometry with a different vertex representation.
For cut-free planar boxes, the corresponding exact endpoint comparison gives the same conversion-error certificate.

Exact reconstruction costs more than floating-point elimination.
Changed coefficients also require a second reconstruction. Both complete intersection counts share the per-region cell cap.
The method checks their sum before reconstruction and records every intersection actually examined.
If the cap is insufficient, the result is `WorkLimit`; the method does not skip validation.
Well-conditioned inexact slopes can still qualify. Ill-conditioned model loss remains explicitly unavailable.
The model conversion allowance is separate from the reported feasibility and optimality tolerance of each distance solve.
Neither allowance proves exact equality. Every zero solver endpoint is checked against exact nominal target inequalities.
The source vertices remain exact for this check, even when two binary64 vertex projections agree.
A lost positive separation returns `ArithmeticUnavailable`, including changes smaller than the model allowance.
Exact nominal zero remains available. Zero-tolerance component convergence cannot rely on rounded-model equality.
The distance program uses target half-spaces, target coordinate bounds, and one extra distance variable.
It has `dimension + 1` variables. It never substitutes a bounding box for target hull or plane inequalities.
The source finite convention returns zero for two empty convex sets and one when only one is empty.
Evidence names this `EmptySetConvention`, since Hausdorff distance to an empty set is not finite.
Local membership roundoff allowances remain numerical guards. Comparison uses nominal supporting geometry.

Two corner-removal regions use canonical exposed-face arrays.
`corner_boundary_faces` returns these arrays for inspection.
Each row contains an axis, a normalized plane coordinate, and all other-coordinate lower and upper limits.
The algorithm partitions at every relevant anchor and envelope face.
It identifies exposed occupied-cell faces and maximal isolated boundary pieces.
It then rounds normalized rows to twelve decimals and merges touching coplanar rectangles in coordinate order.
The metric returns one when row counts or axis columns differ. Otherwise it compares corresponding coordinates.
This matches the source representation surrogate. It does not explicitly test face connectivity.
Strict interval endpoint tests classify partition pieces without requiring representable midpoint samples.

`geometry_is_subset` returns true only with exact nominal vertex/half-space containment.
Clearly separated proposals remain false. A tolerant distance at most 1e-9 without that proof returns `ArithmeticUnavailable`.
The former tolerance alone no longer certifies containment. This tightens availability for near-boundary proposals.
Corner containment checks every cell and boundary piece in a common exact partition.
Empty convex proposals are contained in every matching-domain convex set.
Mixed corner/convex comparison is invalid and cannot produce an unproved containment result.

All complete paths use actual geometry. They do not infer set distance from sampled volume equality.

## Work and failure signals

`GeometryWorkPolicy` defaults to 100,000 live hull facets and 100,000 exact geometry cells.
Default trimming candidate enumeration has no cap.
`maximum_linear_programs` defaults to `None` and counts the complete requested convex comparison.
`maximum_linear_program_iterations` defaults to 1000 pivots per distance solve.
Each fixed planar point consumes one reconstruction cell before its membership test.
Comparing two such points reports two cells. A zero cell cap stops before reconstruction or linear programming.
Solve counts are checked before solver calls. A pivot-limited or uncertified result cannot claim a complete comparison.
`None` disables an individual cap. A zero cap permits no work of that type.
Limits produce `GeometryStatus::WorkLimit` and no partial geometric proof.
Other statuses distinguish `Degenerate`, `ArithmeticUnavailable`, `HullConsistency`, and `CapabilityUnavailable`.
Invalid dimensions and invalid options use `RegionError::InvalidInput`.
Detached-provider or callback failures use `RegionError::CallbackFailure` and do not become successful empty results.
Unrepresentable positive measures do not become numeric zero.

## Qualification

Run `cargo test -p designopt-regions` from `RustPort` with the repository development environment.
The behavioral fixtures cover real simplex/cube geometry, strict cut boundaries, work caps,
bounded sampling, reproducible measure estimation, and component-ready trimming masks.
This crate does not claim full Python region-option parity.
