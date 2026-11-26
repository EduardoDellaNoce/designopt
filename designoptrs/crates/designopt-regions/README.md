# Native candidate regions

`designopt-regions` defines native geometry, evidence, trimming proposals, and sampling.
It uses `f64` and `ndarray` 0.17. Each matrix row is one sample.
It does not call Python, Qhull, or C/C++ geometry libraries.

## Query contract

`CandidateRegion` provides these operations:

- `bounds()` returns the positive-width outer design domain.
- `membership_box()` returns optional certified containing bounds for accepted points.
- `sampling_box()` returns a uniform-proposal envelope. It need not contain all accepted points of custom regions.
  Box and hull regions can widen it with `sampling_box_slack`.
- `classify(samples)` returns aligned `is_inside` and `score` arrays.
- `inside_labels(samples)` returns the `is_inside` labels of `classify` without scores.
  Native box, hull, planar, and corner regions compare coordinates for the box test and stop the cut or facet tests of a
  row at the first one that removes it. The errors are the input errors and the arithmetic errors of the tested cuts and
  facets only: a box score overflow or underflow, or a failure of a skipped cut, does not occur on this path.
  A region with variant scoring answers through `classify`.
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
Hull shape evidence marks every hull vertex. Box shape evidence marks nearest projected face supports.
`PlanarRegionOptions::shape_definition` defaults to `ShapeDefinition::None`.
`CornerRegionOptions::shape_definition` defaults to `ShapeDefinition::ExtremesAndAnchors`.
`Extremes` marks coordinate extrema without adding cut anchors. These policies do not change membership.
More shape rows guide later trimming toward retaining those rows. This can change work and final search quality.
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

## Evidence, envelopes, and lifecycle

Uninitialized cut regions and hulls begin with domain membership and unavailable observed measure.
`needs_initial_evidence` identifies this state without classification.
Explicit seeded boxes retain their envelope before evidence exists.
The first inferred cut envelope uses retained in-domain rows; later refreshes preserve initialized envelopes.
`generated` replaces cuts/evidence. `updated` adds cuts and prepares extrema/surviving anchors before one classification.
`membership_box` certifies support, `sampling_box` controls proposals, and `plot_envelope` controls display extent.

`BoxRegionOptions::sampling_box_slack` and `HullRegionOptions::sampling_box_slack` (a fraction in `[0, 1]`, default 0)
widen the proposal box of a fitted box or hull toward the relaxed evidence box. Each endpoint becomes
`strict * (1 - s) + relaxed * s`. The strict box is the fitted box (box) or the box of the inside rows (hull).
Each face of the relaxed box reaches the nearest outside row whose other coordinates lie inside the strict box,
or the data extremum without such a row, and the box is clipped to the domain.
Without definition evidence, the relaxed box is the domain. Zero gives the former proposal box bit for bit.
The slack changes proposals only. Membership, `membership_box`, `plot_envelope`, exact measures, trimming, and geometry
comparisons stay those of the fitted geometry. Samplers and purity estimates read the wider box, so they see more
outside proposals and a lower acceptance rate. `estimate_measure` reports its fraction relative to the wider box,
and a Monte Carlo estimate (`prefer_exact = false`) draws in it; the measure value keeps its meaning.
`BoundingBoxRegion::with_options` validates the slack and therefore returns a `RegionResult`.

Pending hull boxes avoid corner enumeration and permit fixed-coordinate seeds.
A real refit preserves positive-width seed corners after a 100,000-corner preflight.
Fitted hulls retain the incremental visible-facet algorithm.
Explicit classification tolerance, including zero, overrides inferred local roundoff.
Adjusted local supporting planes retain fitted inside evidence at zero tolerance.
There is no scalar tolerance getter that can truthfully describe all inferred point/facet allowances.

Planar growth defaults to outward plane direction in domain coordinates.
Corner growth defaults to proportional limiting-coordinate counts.
Growth preserves out-of-domain evidence. Alternative directions remain explicit options.
Cheap planar pruning merges exactly equal unit normals; detailed update proofs use bounded linear programs.
Cheap corner pruning removes duplicates/dominance; detailed proofs cover unions including strict boundary pieces.
Failed or capped proofs retain cuts.

Planar detailed proofs default to every fifth cut-adding update. Corner proofs default to every tenth.
Growth and evidence-only refreshes use no cadence slots. Cadence one gives the earlier planar proof frequency.
Delayed proofs retain redundant anchors longer. Later evidence, growth, and solution quality can therefore change.

`PlanarRegionOptions::redundancy_rule` decides the cuts without a witness in a detailed pass.
A witness is a point on the plane that the domain and every other cut accept. A cut with a witness stays.
`Exact`, the default, removes a cut without a stored witness only when a linear program proves that the others imply it by the margin.
Each program runs by constraint generation: it starts with no cut rows and adds the most violated rows until its minimizer meets every row,
or until a minimum already proves redundancy. A subset minimum is a lower bound of the full minimum, so the decisions equal those of one
program with every row in exact arithmetic. The subset programs have few rows, so pruning many cuts costs far less than full programs.
They also fail less often: where a full program failed numerically, its cut stayed without proof, and the small programs can prove
the removal. Such a removal changes no region at once, but later growth and trimming can then differ.
`Witness` is opt-in: it projects the rows that `witness_source` selects onto each plane to find witnesses, solves no program,
and removes every cut without a witness that existed before the current update. The cuts of the current update stay.
Tradeoff: a failed witness search does not prove redundancy. The rule can remove a cut that still bounds the region,
so the region can grow beyond its cuts, accept bad designs, and change run statuses. No speed ratio was measured.
A removal by this rule also discards the stored coordinate-bound optima of `sampling_box()`, because the region can grow.

`PlanarRegionOptions::witness_source` selects the rows of the witness search. It has an effect only with the `Witness` rule;
the exact rule reads no projected row. `Evidence`, the default, uses every stored evidence row before the update, then the update
samples, then the anchors of the cuts that remain after the equal-normal rule. `Anchors` uses only those anchors, in cut order,
including the anchor of each new cut. Tradeoff: `Anchors` is a subset of the `Evidence` rows, so the search costs less work.
For a cut tested against the same other cuts, a subset finds no witness that the full rows miss, so `Anchors` usually removes
more older cuts without proof and gives a larger region. This is a tendency, not a guarantee for each cut, because a removal
makes the tests of later cuts easier. DesignOptPy has the same option name and values.

Corner `sampling_box()` tightens envelope faces with complete, bounded slice tests.
The hard membership box and plotting envelope remain unchanged.
`sampling_box_maximum_points`, default 100000, caps each slice test. An unproved face stays conservative.
`redundancy_neighbor_count`, default 24, permits local complete proofs when the full corner partition is too large.
Zero disables local proofs. Estimated overlap chooses neighbors but never proves deletion.

Corner updates without cuts keep the sampling box of their source when its face search stopped at no cap.
Such a box is the smallest box of the region, so a new search would return it again.

Planar `sampling_box()` moves one box face per cut when every cut is axis-aligned.
Other cuts use one linear program per bound. The program results retain their optima.
Each bound program runs by constraint generation: it starts with the box rows and adds only the cut rows that its
minimizer violates. A subset minimum is a lower bound of the full minimum, so the box still contains the region.
A narrowing update reuses an old bound exactly when its optimum satisfies every cut added since its solve.
A redundancy removal keeps the optima, except with a positive tolerance, where any removal can enlarge the shifted region,
and under the witness rule, where a removal of the witness pass can enlarge the nominal region.
Those removals solve every bound program again.
Growth moves each stored redundancy witness with its plane. The next detailed pass checks the witness before it trusts it.
Plane-direction growth without a clipped kept anchor sets the box to the grown envelope and needs no program.
Proposal rounding never decides geometric membership.

`Region::trimming_trial_membership` returns box or hull trial labels without a trial region, or `None`.
The result names its rule (`TrialMembershipRule`). Box helpers use coordinate membership and construct no trial region.
A hull gives labels only with `HullRegionOptions::fast_trial_membership`, which is false by default.
Without it, every hull trial runs the exact full update: one fit of the kept rows restricts the earlier inside rows,
and one fit of the merged rows gives the membership. With it, the hull tries two shortcuts, then the full trial:
- The guarded shortcut (`HullGuard`) fits the facets of the rows labeled inside once. It returns the labels when every
  other row lies beyond one facet plane by more than the band `4 * T * D / R`, with `T = 1024 * eps * E`.
  It needs at most three coordinates, an automatic or zero tolerance, and no variant score.
  A variant score or a positive tolerance changes the fit, so the separation proof would not hold.
- The single-fit shortcut (`HullSingleFit`) needs every prior inside row among the trial rows.
  It fits the sorted unique rows once and classifies the original rows. Its coordinates equal those of the full update.
  The preliminary fit of the full update sees the kept rows in trial order, and its rank test can fail where the
  sorted single fit passes. The shortcut therefore runs that rank test first, and a failure leaves the trial to the full update.

Both shortcuts need mixed labels and rows inside the domain. They skip fits of the full update, so other failures of a
skipped fit are not recorded. The guard also assumes a facet bound that hull fitting does not certify.
Component trimming counts the trials of both shortcuts in `shortcut_trials`.

`Region::prepare_trimming_trials` returns a `PreparedTrimmingTrials` value for one region and one sample matrix.
Its methods `trimming_trial_membership`, `apply_trimmings_trial`, and `apply_trimming` take only the labels of a trial,
and they return what the methods of `Region` with the same name return for those rows, bit for bit, also the errors.
For a hull, the value prepares at first use the work that does not depend on the labels: the prior rows, one sort of
the merged rows, the domain test, the guard coordinates, and the search of the prior inside rows. The trials of one target
then share that work. Other variants call the methods of `Region`. Component trimming and leanness build one value per
target and component. Measured per exact hull trial: about 6 to 11 percent less time in two and three coordinates,
and no change in four coordinates, where the fits dominate.

`PreparedTrimmingTrials::shared_hull_trials` returns the hull trials of one step as a `SharedHullTrials` value that
threads may share. A `Region` can cross threads, but threads cannot share one, because planar and corner regions keep
single-thread caches. A hull holds only arrays and options, and its prepared parts are set once behind a `OnceLock`, so
several threads can run the trials of one target at once. `SharedHullTrials::apply_trimmings_trial` and `apply_trimming`
return the hull of the matching `PreparedTrimmingTrials` methods, bit for bit, also their errors. Component trimming
and leanness use it for `ComponentTrimmingOptions::workers`.

A hull trial is rank-deficient when the inside rows of one of its fits cannot span a full-dimensional hull:
at most `dimension` rows, or rows that fail the rank test of a hull fit. The fits are the preliminary fit of the kept
rows and the fit of the merged rows. The trial geometry is then a point, a segment, or another set of zero measure,
and the fit returns `Degenerate`. `Region::trimming_trial_is_rank_deficient` answers this question for a failed trial.
Component trimming and leanness use it to reject such a trial and count it in `rank_deficient_trials`, instead of
recording unavailable geometry. No shortcut gives a membership to a rank-deficient trial.
`Region::has_exact_proposal_masks` states when a proposal mask equals the removal that the applied cut performs.
This holds for planar regions and for corner regions with zero `detach_tolerance`.
`Region::proposal_membership` then returns the trial membership without a trial region.
A selected proposal always receives its ordinary full update, including retained evidence.
Detailed update cadence defaults to five for planar cuts and ten for corner cuts.
Growth performs no detailed proof. Trial updates skip detailed proof.
Scoring choices use positive facet weights and independent core good/bad rules; membership stays sign-based.
See [GEOMETRY_LIFECYCLE.md](GEOMETRY_LIFECYCLE.md) for complete options and limits.

## Concrete geometry

### Bounding box

`BoundingBoxRegion::fit` takes coordinate extrema of rows labeled inside.
The fitted box includes every selected row and can include rejected rows between those extrema.
Membership includes every face. Its ambient measure is the product of side lengths.
Growth moves each face by `rate * domain_width` and clips it to the outer domain.

Box operations distinguish replacement from labeled updates:

- `fit(bounds, samples, inside)` creates a new fit. It retains supplied rows and labels without deduplication.
- `with_evidence(samples)` replaces the evidence with geometric labels. It preserves the current box and does not refit.
- Box `apply_trimming` and `apply_trimmings` merge labeled evidence, even when the cut list is empty.

A mixed update has both inside and outside labels. Its fresh inside box restricts prior inside labels.
An all-inside or outside-only update keeps prior labels except at repeated coordinates.
New labels override old labels. The last supplied label wins at each coordinate.
Coordinate equality treats `-0.0` and `+0.0` as the same point.
The merge retains the last row's coordinate bits and sorts the unique rows numerically.
The resulting inside extrema define the updated box. Missing inside evidence returns unavailable `Degenerate` geometry.
These geometric labels do not certify model feasibility between evidence rows.

A full update keeps every merged row by default, so the box evidence grows by the rows of each update.
`BoxRegionOptions::keep_defining_rows_only` (default false; `BoundingBoxRegion::with_options`) keeps only the rows that
define the box record after each full update: the first inside row at each coordinate extremum and the face-support
shape rows, at most `6 * d` rows. That update keeps its box, membership, and shape rows.
`HullRegionOptions::keep_defining_rows_only` does the same for hull refits: it keeps the vertices, the inside coordinate
extrema, and the inside rows that place the classification planes. Tradeoff (solution quality): later updates see fewer
earlier rows, so a later box or hull can differ in rare cases (see the option documentation), and `definition` holds
fewer rows. In exchange, the cost of an update no longer grows with the iteration count.

For example, start with inside evidence `0, 0.5, 1` in the unit interval.
Update with `0.2` inside, `0.8` inside, then `0.8` outside.
The fresh interval restricts the old inside evidence to `0.5`.
The last label removes `0.8` from the inside evidence. The final interval is `[0.2, 0.5]`.
An outside-only update at `1` instead preserves `0` and `0.5`, giving `[0, 0.5]`.

Box shape rows support individual faces. A row qualifies only when its other coordinates project inside the box.
Each face keeps the nearest row on either side. The first row wins an exact distance tie.
Far unrelated corners therefore cannot replace a projected face support.
Fit, evidence refresh, and `inside_labels` use inclusive comparisons without unused violation scores.
Explicit `classify` still reports unrepresentable scores as unavailable arithmetic.

`BoundingBoxRegion::trial_membership(samples, retained)` returns exact mixed-update membership when proved, otherwise `None`.
`Region::trimming_trial_membership` dispatches that shortcut for boxes and hulls.
Planar, corner, and dynamic regions return `Ok(None)` without provider queries or input validation.
Nonmixed labels and duplicate face conflicts require the ordinary full trial path.
A trial object has the full update's box and measure, but `definition()` returns `None`.
Zero-bound trial objects use the full merge to preserve signed-zero bound bits.
Apply the selected cut with `trial=false` before retaining evidence (all merged rows by default).
See [GEOMETRY_LIFECYCLE.md](GEOMETRY_LIFECYCLE.md#box-trials-and-labeled-evidence) for the update rules.

### Convex hull

`ConvexHullRegion::fit` constructs a real full-dimensional convex hull in any positive dimension.
Hull options expose fit and growth units without replacing the incremental construction.
The defining steps remain visible in `src/hull.rs`:

1. Test the affine rank in the fit coordinates, and select an affine-independent simplex using pivoted orthogonal residuals.
2. Orient its boundary facets away from a fixed interior point.
3. Insert each remaining point.
4. Remove facets visible from that point.
5. Connect the point to the visible boundary's horizon ridges.
6. Check closed boundary topology and containment of all selected evidence.
7. Drop points that are not extreme, such as a point in the middle of a straight edge.
8. Sum simplex cones from the interior point to calculate volume.
   A zero cone is a degenerate facet and makes the fit unavailable. A physical volume outside the floating-point range
   makes only the measure unavailable: membership stays available, and `exact_measure` returns `ArithmeticUnavailable`.

A facet is a flat boundary simplex. A ridge is a shared boundary between facets.
Visibility means that a point lies outside a facet's supporting half-space.
The horizon separates visible facets from retained facets.
An affine-independent simplex spans all design coordinates.

`normalize_variables` selects the fit coordinates. The default uses physical coordinates.
The rank test counts singular values above `max(rows, columns) * eps * largest singular value`.
This is the usual numerical rank rule. Another common cutoff uses the floating-point spacing at the largest singular value instead of `eps * largest`. It differs by less than a factor of two.
The tolerance follows the coordinate scales, so strongly different units can reject evidence that normalized coordinates accept.
Facets are built in the coordinates of the evidence box, because a hull does not change under that scaling.
Construction tolerances are therefore relative to the evidence, and small evidence in a large domain stays available.
The construction tolerance is `128 * eps * d^1.5`. Evidence thinner than this relative width is unavailable, also where the rank test passes.
In two and three coordinates each facet normal has a closed form: the perpendicular of the unit edge, or the cross
product of the two unit edges. Its rank test uses the edge angle and leaves values near the tolerance to a
singular-value decomposition, so the `Degenerate` decision is that of the decomposition.
More coordinates use a singular-value decomposition to find each facet normal.
Rank-deficient evidence, unreliable facets, and failed consistency checks return unavailable geometry.
The implementation never substitutes a bounding box for a hull.
Nearly degenerate evidence can be unavailable in double precision.
High dimension can require many boundary facets.

Hull growth moves vertices away from their centroid, using physical directions by default.
The explicit normalization option selects domain-scaled growth directions.
Each step stops at its first outer-domain face.
Refitting includes original and moved vertices, so growth contains the prior hull.

### Point-matrix hull functions

These functions take a plain point matrix, one point per row. They need no `DesignBox`, no labels, and no region.
DesignOptPy has functions with the same names and contracts. Indices are zero-based.

- `compute_convex_hull(points, policy)` returns `ConvexHullFacets { facet_indices, measure }`.
  `facet_indices` has one facet per row and `d` input-row indices per facet.
  The measure (length, area, volume, or hypervolume) lies in `[0, +inf]`.
  `+inf` means only that the measure exceeds the float64 range; the facets stay valid.
- `find_facet_reference_point_normal(facet_vertices, facet_indices, face_point_preference)` returns
  `FacetReferences { reference_points, normals }` for caller-supplied facets.
  `FacePointPreference::Center` (`"center"`, default) takes `sum(v / d)` over the facet vertices.
  `FacePointPreference::Vertex` (`"vertex"`) takes the first indexed vertex. Normal signs are arbitrary.
- `find_convex_hull_facet_normal_inside(points, face_point_preference, policy)` returns `InwardHullFacets` with
  facet reference points, inward unit normals, facet indices, the measure, and the facet offsets.
  `FacePointPreference::Center` puts the facet centers into `facet_points`; `FacePointPreference::Vertex` puts the
  first indexed vertex of each facet there, the row `points[facet_indices[f, 0]]`.
- `is_in_convex_hull_with_facet_normal(facet_points, inward_normals, query_points, &FacetMembershipOptions)`
  returns a `RegionClassification`. The `_with_callbacks` variant also takes custom good and bad deficit scorers.
- `is_in_convex_hull_linear_programming(hull_points, query_points, &LinearProgrammingMembershipOptions, policy)`
  returns `LinearProgrammingMembership` with labels, categorical scores, and work counts.

`compute_convex_hull` first tests the affine rank of the unique rows, in lexicographic order, with the public
`designopt_core::compute_affine_rank`.
The affine rank counts singular values of the offsets from the first row above `(max(rows, d) * eps) * s_max`.
An unavailable rank (offsets or singular values outside the float64 range) returns `ArithmeticUnavailable`.
A rank below `d` returns `Degenerate`, with a message that states `d` and the rank.
One coordinate gives the facets `[first row of the minimum]` and `[first row of the maximum]`, and the measure `max - min`.
More coordinates use the construction of `ConvexHullRegion` (the simplex selection of step 1, then steps 2 to 8 above)
on all rows, in the coordinates of their bounding box.
Both callers share one crate-private function, so the two hulls agree.
The construction drops boundary points that are not vertices, and it returns no facet of zero volume, also above three coordinates.
`GeometryWorkPolicy::maximum_facets` limits the live facets exactly as in a region fit (`WorkLimit`).
Facet order and the triangulation of a flat face are not part of the contract.

`find_facet_reference_point_normal` divides each edge from the first facet vertex by its largest absolute entry,
then by its Euclidean norm. The unit edges must have rank `d - 1` (singular values above `s_max * d * eps`).
Unit edges make this test depend on edge angles, not on edge lengths.
The normal is the right singular vector of the smallest singular value.
A zero or nonfinite edge, or a lower rank, returns `Degenerate`. A nonfinite reference point or normal returns
`ArithmeticUnavailable`. The error names the first failing facet; reference points are checked first.

`find_convex_hull_facet_normal_inside` reverses each normal `n` of facet reference point `p` with `(p - c) . n > 0`,
where `c = sum(x / n_points)` is the point mean. Every normal then points into the hull.
The offset of a facet is `max(0, max over all input points x of -((x - p) . n))`.
It moves the plane outward to the outermost input point, so every input point classifies inside for any
nonnegative tolerance. For a valid hull the offsets are at the rounding level.

Facet-normal membership forms the deficit `-(q - p) . n - o - t` of query `q` at facet reference `p` with inward
normal `n`, offset `o` (`FacetMembershipOptions::facet_offset`, default none), and tolerance `t`.
A query is inside when every deficit is at most zero. The default score is the largest deficit of a row.
Each projection adds its coordinate products in coordinate order (the fixed-order projection), so a row gets the
same projection in every call and batch, and an offset that places a plane at a point keeps that point inside.
`tolerance: None` selects the automatic tolerance `K * spacing(max(|q - p| . |n|, |n| . w, tiny))`, with
`K = max(10, d + 2)`, `w` the range per coordinate, and `tiny` the smallest positive normal float64.
`FacetMembershipOptions::coordinate_range` supplies `w` (one finite nonnegative value per coordinate); None
(default) uses the range of the facet reference points. A caller that knows the hull points passes their range,
so the allowance does not depend on which reference points the facets happen to use.
The tolerance exceeds the forward error bound of the projection, so a query exactly on a facet plane is
inside. Each facet uses its own scale, and the rule does not depend on a common translation.
An explicit tolerance replaces it and also works where the automatic allowance overflows.
A `coordinate_range` together with an explicit tolerance would be ignored, so it returns `InvalidInput`.
`FacetMembershipOptions::scoring` (a `RegionScoringOptions`, as `HullRegionOptions::scoring`) passes the deficit
matrix to the shared deficit scorer when `enabled`; labels do not change. Without scoring, no rows-by-facets
matrix is formed. A score callback with scoring disabled returns `InvalidInput`.
`FacetMembershipOptions::membership_batch_size` (positive, default None for one batch) bounds the rows of one
deficit matrix. With scoring, consecutive row batches form their own matrices, and each scorer, built-in or
custom, receives each batch separately; a custom scorer must therefore score each row from its own deficits.
Without scoring, no matrix is formed, so every bound holds already. Every deficit uses the fixed-order projection
of its own row and facet, and the built-in scorers score each row on its own, so labels and scores do not depend
on the batch size (batch independence).
Shapes, nonfinite values, zero facets, a zero normal row, an invalid tolerance, an offset vector without one
finite nonnegative value per facet, a coordinate range without one finite nonnegative value per coordinate, and
a batch size of zero return `InvalidInput`. A projection, an allowance, or a deficit that is not
finite returns `ArithmeticUnavailable`, never a label.

Linear-programming membership solves one feasibility program per query over the weights `w` of the hull points:
`w >= 0`, `sum(w) = 1`, and `sum_j w_j * (p_j - p_0) = q - p_0`. A feasible program proves that the query is a
convex combination of the points. No rank test applies, so segments, planes, and single points are supported.
The native two-phase simplex method uses Bland's rule and the tolerance `max(tolerance, 1e-10)` (default
`tolerance` `1e-9`). A qualified feasible program gives label true and score `-1`, a certified infeasible program
gives false and `1`, and every other end (for example the pivot cap `maximum_linear_program_iterations`) gives
false and NaN. NaN is inconclusive; it does not prove that the query is outside.
`hull_vertices_only` first reduces the points to the vertices of `compute_convex_hull`, so each program is smaller;
a query within the tolerance of the boundary can then change its label.
The result reports `linear_programs` (one per query), `pivots`, and `elapsed_seconds`.

### Planar region

`PlanarRegion` intersects an explicit containing envelope with retained half-spaces.
A half-space includes a plane and all points on one side.
For each `PlanarCut`, retained points satisfy
`(point - anchor) dot (inward_normal / normalization) >= 0`.
Every normalization entry must be strictly positive.
Default membership applies the allowance `K * eps * sum(|(anchor - point) * direction|)` for each point/cut pair,
with `K = max(10, d + 2)` for `d` coordinates. A `d`-term projection rounds each term at most `d + 1` times, so its
forward error is at most `gamma_(d+1)` times the term magnitudes (`gamma_n = n*u/(1 - n*u)`, `u = eps/2`).
`K * eps` exceeds this bound in every dimension below `2^50`, so a point exactly on a plane is retained.
Up to 8 coordinates, `K` is 10. Hull membership uses `K` units in the last place of its local scale.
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

`convex_hull_evidence(&PlanarHullOptions)` reconstructs the region, or one slice of it, with the rules of
DesignOptPy `PlanarRegion.convex_hull_evidence`. `fixed_variables` holds one value per coordinate (NaN for a free
coordinate, default all free), `tolerance` (default `1e-9`) is the plane tolerance in unit-envelope coordinates,
and `maximum_candidates` (default one million, `None` for no cap) caps the plane choices before any solve.
`PlanarHullEvidence` holds the vertices in the free physical coordinates, the facets as rows of vertex indices,
the measure in the free coordinates, `complete`, and `status`. An empty slice is complete with measure 0.
A lower-dimensional slice returns its vertices, no facet, and measure 0. A feasible slice with every coordinate
fixed is one point with measure 1, the counting measure of a point. A region without evidence or envelope reports
`PlanarHullStatus::Undefined`; a cap reports `WorkLimit` and unavailable arithmetic `ArithmeticUnavailable`, both
without arrays. The native incremental hull gives the facets and the volume, so facet triangulations can differ
from the Qhull facets of DesignOptPy; the vertex set and the measure agree.

General planar `exact_measure` returns `None`; `estimate_measure` supplies a Monte Carlo estimate.
Call `convex_hull` explicitly when exact vertex-based volume is needed and the geometry is available.
This avoids treating an empty estimate as an empty-set proof.

Planar growth expands the envelope and moves anchors opposite their scaled inward normals.
Growth clips each moved anchor to the domain, and then it deletes a cut whose half-space retains the domain, because such a cut no longer removes any design.
An anchor inside the domain only moves outward under this clip. An anchor outside the domain can tighten its plane.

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
More cells than `maximum_cells`, or cell arithmetic that is not representable, return `None`, which selects the Monte Carlo estimate.
DesignOptPy uses the same rule, with the same default of 100000 cells. The exact value has the same expectation and no sampling error.
Growth moves each removed orthant away from the retained region and expands the envelope.
The removed set can only shrink inside the outer domain.

## Trimming proposals

`planar_trimming_candidates` uses every preferred keep reference and its centroid by default.
Optional reference modes use all rows, keep extrema, or only the centroid.
Restricted modes cost less work and can miss useful cuts.
The nearest allowed retained-side projection limits plane displacement.
`PlanarTrimmingOptions::workers` (default `WorkerCount::ONE`) builds the proposals of one target on scoped threads,
one normal per work item. Each normal reads only the shared scaled displacements, the keep labels, and the options,
and it forms its own cut and mask, so the normals are independent. The proposals keep the normal order, and the error
is the error of the serial loop: the first cut error, or else the first mask error. A target below
`PARALLEL_PLANAR_WORK` (8192 row-normal pairs) stays serial, because starting threads would cost more than it saves.
Boxes, hulls, and planar regions use these proposals in component trimming and leanness.
The `trimming_proposals` lesson of `designopt-examples` prints and draws the planar and corner proposals of one target,
so a reader can see the slack rule and the removal masks.
Measured (release build, 3 coordinates, 240 keep rows, a loaded 12-thread computer, medians of 5 to 21 runs):
10300 rows, 59 to 109 ms with one worker and 17 to 33 ms with four; 1300 rows, 9 to 17 ms and 3 to 6 ms.

`corner_removal_candidates` examines every `2^dimension` orientation by default.
The proposals come in the DesignOptPy order: proposal `k` sets coordinate `j` to bit `d - 1 - j` of `k`,
so the last coordinate changes fastest (`FFF, FFT, FTF, ...` for three coordinates).
The order does not change the set of proposals. It decides exact ties, because component trimming keeps the first tied proposal.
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
An empty cut list is an evidence refresh. Planar and corner regions keep earlier extrema and anchors.
Boxes and hulls merge the labels and refit, so labels that agree with the geometry keep it.
The method validates each cut's coordinate dimension before applying it.

## Sampling and measure

`sample_uniform` draws independent uniform box rows, including fixed coordinates.
`sample_rejection` rejects proposal-box rows outside the region.
Its accepted rows are independent uniform region samples when the proposal box contains the region.
The default limit is 1000 batches, and the default batch holds the requested row count, as in DesignOptPy.
There is no default proposal cap. An empty region therefore ends after at most `1000 * count` proposals.
Each batch is bounded by the requested count, the optional batch size, and the remaining proposal allowance.
`adaptive_batch_size`, default false, sizes each later batch by the rows still missing and the observed acceptance.
The returned rows stay the same, because both rules keep the first accepted rows of one proposal stream.
The generator advances less, so later draws of the caller and the work counts differ.
An exhausted limit returns `RegionError::SamplingLimit` and no partial sample, because a partial sample would not have the requested size.
It holds the limit and the work counts, so a caller can charge that work. It does not prove that the region is empty.
A request with every limit disabled does not end for an empty region.

`sample_hit_and_run` uses a seeded inside point and repeated random line transitions.
This is a Markov chain: each new point depends on the current point and fresh randomness.
Gaussian directions are isotropic in unit-domain coordinates.
Box, hull, and planar inequalities clip the line chord.
Corner cuts subtract every removed interval, including disconnected intervals.
The next position is uniform over all retained line intervals.
Every returned row passes actual region membership.
Finite burn-in and thinning do not prove mixing, uniform marginal output, or independent samples.
Direction, transition, proposal, and seed-search limits remain explicit. These limits return partial rows.
This sampler uses only exact chords. It does not mix in a ball walk or thin rows by distance.

Sampler results contain actual work counts, termination, and optional history.
A work-limited result never reports `Complete` unless it filled the requested output.

`estimate_measure` prefers exact geometry by default.
Otherwise, it samples the proposal box with a local deterministic generator.
The estimate equals proposal volume times the inside fraction.
The result includes actual sample count, inside count, binomial standard error, and optional confidence intervals.
The default confidence level is 0.95. Exact measures return degenerate intervals at their exact values.
Confidence must be finite and strictly between zero and one, including direct dynamic-provider queries.
Invalid confidence is rejected before the measure callback.
Undefined geometry leaves value, standard error, and intervals unavailable.
`refresh=false` can reuse an available cached estimate and reports that cache hit.
The standard error is an uncertainty estimate, not a guaranteed bound.
Wilson intervals remain nonzero at zero/full hits even when estimated standard error is zero.
Counts cache by sample count and seed; a new confidence level can reuse them. Geometry/evidence changes clear that cache.
Zero hits give zero estimated measure; they do not prove an empty region.
An omitted count uses `CandidateRegion::default_measure_samples()`.
The generic default is 10,000. Planar/corner cuts use ten times `max(1, retained_evidence_rows)` without a 100,000 clamp.
An explicit positive count remains authoritative. The default membership cap is disabled (`None`).
The method checks the full requested count first. It never silently lowers that count.
Caller random state is not used or changed.
`MeasureOptions::evaluation_batch_size` (default `None`, one batch) caps the rows drawn and classified per batch.
It bounds temporary memory, not work. The native draw fills rows one after another from one generator stream, so consecutive
batches give the rows of one large draw: every batch size gives the same estimate, counts, and intervals, and the count cache stays valid.
This needs a membership in which the label of a row does not depend on the other rows of its batch, which holds for the native regions.
A dynamic provider with its own measure decides its batching. `MeasureEstimate::evaluation_batch_size` echoes the request on every
return path, also for exact measures, undefined geometry, and cache hits. `Some(0)` is an input error. DesignOptPy has the same name.

## Geometry comparisons

`geometry_change` compares matching-domain regions under an explicit `GeometryWorkPolicy`.
`geometry_change_evidence` also returns availability, metric identity, and actual reconstruction/solver work.
Invalid inputs return errors. An unavailable comparison has `change=None` and `complete=false`.

Comparison precision defaults to twelve decimal places in domain coordinates.
Boxes, pending hull boxes, and uncut planar boxes compare rounded normalized endpoints without corner enumeration.
Thus comparison zero describes the configured resolution; it does not establish unrounded identity.

Other convex regions compare symmetric L-infinity Hausdorff distance between rounded vertex descriptions.
L-infinity distance is the largest coordinate difference.
Native exact model-conversion guards run before rounding.
Planar vertices use exact rational elimination of finite defining values.
Changed binary64 solver equations require a separately qualified reconstructed model.
Unresolved geometry or conversion returns explicit unavailable evidence.

For each source vertex, a barycentric linear program finds the nearest point in the target convex hull.
Its nonnegative target-vertex weights sum to one, with one extra distance variable.
Rational reconstruction preserves a resolved separation after a tolerant solve.
The larger directed maximum gives the symmetric distance.
Distance to a convex set is convex, so its maximum over a source polytope occurs at a vertex.
Complete optimality evidence remains required under the solver tolerances `GeometryWorkPolicy::linear_program_tolerance`
(default `1e-9`, a real in `[1e-10, 1e-3]` in normalized domain units). It sets the feasibility and optimality tolerances of
every convex-distance program and `GeometryComparisonEvidence::numerical_tolerance`.
Both internal geometry distance LP constructions explicitly select Bland pivots.
The public `SimplexOptions` default remains Dantzig. Geometry does not inherit that default.
Bland resolves these degenerate models with the same certificate checks and work limits; pivot counts can differ.
Convex containment accepts directed rounded-description distance within `linear_program_tolerance`.
The allowance follows the tolerance because it absorbs solver error: a solve at tolerance `t` can report a boundary vertex
at a distance of order `t`. Above `1e-3` a containment claim would admit vertices a thousandth of a domain width outside.
The tolerance does not change box-to-box or corner comparisons, the planar redundancy proofs, or the fixed `1e-9 / 16`
allowance of the exact model-conversion check, which bounds conversion error, not solver error.
`is_in_convex_hull_linear_programming` keeps its own `LinearProgrammingMembershipOptions::tolerance`.
Empty convex proposals are contained; the finite empty-set distance convention returns zero for two empty sets and one for one empty set.

Positive explicit hull/planar membership tolerance changes the accepted set beyond nominal vertices.
Such comparisons return `MembershipTolerance` instead of a nominal certificate.
Omitted local roundoff allowance remains a numerical classification guard.

Corner regions retain canonical exposed-face comparison and strict partition-based containment.
Normalized face rows round at configured precision and merge touching coplanar rectangles in coordinate order.
Different row counts/axes return change one; matching layouts compare corresponding coordinates.
This representation surrogate does not prove face connectivity or equal Hausdorff distance.
Corner containment checks every relevant cell and boundary piece.
Mixed corner/convex comparisons remain unsupported.

Reconstruction combinations, partition cells, and requested linear programs have separate admission limits.
Limits return unavailable work evidence; they do not select a cheaper comparison.
No complete path infers geometry from sampled volume equality.

`describe_geometry(region, policy)` returns the description that these comparisons compare, as a `GeometryDescription`
with `kind` (`GeometryDescriptionKind`: `"box"`, `"convex"`, or `"corner"`), `bounds`, `boundary`, `complete`, and `status`.
It runs the steps of `geometry_change` with the same private helpers, so callers can inspect and keep exactly the compared geometry.
`boundary` holds the rounded normalized box endpoints (2 by d), the sorted unique rounded vertices (n by d), or the merged
corner face rows of `corner_boundary_faces` (n by 2d). `bounds` holds the 2-by-d limits of that boundary, or `None` for an
incomplete or empty description. A work limit, a positive membership tolerance, or unavailable arithmetic gives an incomplete
record with its status and no arrays; `status` is `None` when complete. A dynamic region is an input error.
DesignOptPy `describe_geometry` returns the same fields, with the status `"complete"` where Rust has `None`.

## Work and failure signals

`GeometryWorkPolicy` defaults to 100,000 live hull facets, 100,000 exact geometry cells, and one million planar boundary combinations.
Its `linear_program_tolerance` (default `1e-9`) is the solver tolerance and containment allowance of the convex comparisons
(see "Geometry comparisons"); `validate` rejects values outside `[1e-10, 1e-3]`.
`maximum_facets` has no DesignOptPy counterpart. It exists because allocation is the real hazard of a high-dimensional hull.
`maximum_linear_programs` defaults to `None` and counts the complete requested convex comparison.
A source vertex that is also an exact target vertex has distance zero and solves no program, so `linear_programs`
can stay below `planned_linear_programs`.
A source vertex inside a box or planar target also solves no program when it keeps a margin of `rho` inside every
target bound and half-space: `a.s + rho * |a|_1 <= b` for each row `a.x <= b`. Here `rho` is the largest coordinate
change that the decimal rounding made to the target vertices, measured exactly. The rounding moves the hull of the
target vertices by at most `rho` in the maximum norm, so such a vertex lies in the rounded hull and its distance is
exactly zero. A fitted hull target keeps every program, because its facets are rounded planes and not the exact
half-spaces of its vertices. `maximum_linear_programs` still caps the planned count before any solve.
Tradeoff: a skipped vertex reports zero where its program reported a value at solver-noise level, so `change` can be
slightly smaller, and a comparison whose skipped program would have hit its pivot cap or lacked a certificate can now
complete.
A planar region keeps the exact vertices of its last comparison, keyed by its envelope and cuts. A clone with the same
key reuses them, runs the work checks again, and adds the stored cell count to `geometry_cells`.
A corner region keeps the canonical faces of its last comparison in the same way, keyed bit for bit by its domain,
sampling box, cuts, and `precision_digits`. A reuse checks the partition size and the cell cap again and adds the stored
cells and strata to `geometry_cells`. Its exact measure keeps the last cell sum, keyed by its envelope and cuts,
and checks the cell count and `maximum_cells` again before a reuse.
`maximum_linear_program_iterations` defaults to `None`, which uses `10 * (rows + variables)` pivots, so a larger program can use more pivots.
A floor of 1000 pivots applies, because Bland's rule can need more pivots than the dual simplex method.
Rounded box descriptions use no corner reconstruction cells.
Other planar reconstructions charge all planned original and projected-model combinations before their solves.
`planar_vertex_method` selects how a planar region gets its exact vertices. The default `enumeration` solves every
choice of `k` boundary rows for `k` free coordinates, so its work is `C(2k + cuts, k)` choices.
The opt-in `incremental` method (the double description method) starts from the envelope corners and inserts one cut
at a time. It keeps the vertices on the kept side and adds one vertex on each edge that crosses the plane. Its work
follows the vertex count, and `maximum_combinations` then caps its vertex classifications, tested vertex pairs, and
conditioning checks as they occur. Both methods return the same exact vertices when both complete.
Tradeoff: `incremental` applies the near-singularity test only to the row choices that define a returned vertex, so a
comparison that `enumeration` reports as `WorkLimit` or `ArithmeticUnavailable` can complete, and a search can then
converge on geometry.
Solve counts are checked before solver calls. A pivot-limited or uncertified result cannot claim a complete comparison.
`None` disables an individual cap. A zero cap permits no work of that type.
Limits produce `GeometryStatus::WorkLimit` and no partial geometric proof.
Other statuses distinguish `Degenerate`, `ArithmeticUnavailable`, `HullConsistency`, `MembershipTolerance`, and `CapabilityUnavailable`.
Invalid dimensions and invalid options use `RegionError::InvalidInput`.
Detached-provider or callback failures use `RegionError::CallbackFailure` and do not become successful empty results.
Unrepresentable positive measures do not become numeric zero.

## Qualification

Run `cargo test -p designopt-regions` from `designoptrs` with the repository development environment.
The behavioral fixtures cover real simplex/cube geometry, strict cut boundaries, work caps,
bounded sampling, reproducible measure estimation, and component-ready trimming masks.
This crate does not claim full Python region-option parity.
