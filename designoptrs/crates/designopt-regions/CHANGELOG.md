# Changelog

## Unreleased

### One matching rule for choice names

- `ShapeDefinition::parse`, `PlanarRedundancyRule::parse`, `PlanarWitnessSource::parse`, `PlanarVertexMethod::parse`,
  `PlanarHullStatus::from_name`, and `FacePointPreference::from_name` match under the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes. Before, the `parse` functions folded
  ASCII letter case only, so `_` against `-` now also matches, and the `from_name` functions compared exactly.
  Result signal: none. Every name that was accepted before selects the same choice and gives the same result; the
  rule only accepts more spellings.

### Reference-point choice of the inward hull (breaking)

- **Breaking:** `find_convex_hull_facet_normal_inside(points, face_point_preference, policy)` takes a
  `FacePointPreference` before the work policy. `FacePointPreference::Center` keeps the former result bit for bit.
  `FacePointPreference::Vertex` puts the first indexed vertex of each facet, the row `points[facet_indices[f, 0]]`,
  into `InwardHullFacets::facet_points`, and the orientation and the offsets use that point. Normals, facet indices,
  and the measure do not depend on the choice. The offsets and the automatic membership tolerance use the
  reference point, so labels can differ only for queries within the rounding allowance of a facet plane.
  DesignOptPy has the same choice as the keyword `face_point_preference`. Result signal: none with `Center`.

### Rejection sampler option names and batch rule agree with DesignOptPy (breaking; result signal)

- **Breaking:** `RegionSamplingOptions::maximum_proposals` is now `maximum_evaluations`, and
  `RegionSamplingOptions::batch_size` is now `maximum_refill_batch_size`, the DesignOptPy names. Meanings and defaults
  do not change. The error for a zero refill cap names `maximum_refill_batch_size`. `HitAndRunOptions::maximum_proposals`
  keeps its name. No alias.
- **Result signal (opt-in option only):** `adaptive_batch_size = true` follows the new rule of
  `designopt_core::need_sized_batch`: `ceil(missing * proposals / accepted)`, clipped to one and the default batch size,
  without the former factor 1.25. `attempted_count`, `batches`, the history, and the generator state after the call
  change, and `maximum_batches` can stop a request that the old rule completed. The returned samples and padding do not
  change for a membership that labels each row by itself. The default (`false`) does not change.

### Point-matrix convex hulls and linear-programming membership

- Add `compute_convex_hull(points, policy)`, which returns `ConvexHullFacets { facet_indices, measure }` for a plain point matrix without a design domain or labels. It tests the affine rank of the unique rows (`ArithmeticUnavailable` when unavailable, `Degenerate` below the coordinate count), uses the endpoints in one coordinate, and otherwise the native construction of `ConvexHullRegion`. The measure lies in `[0, +inf]`; `+inf` means only that it exceeds the float64 range.
- `ConvexHullRegion::fit` and `compute_convex_hull` share one crate-private construction (incremental facets, consistency checks, removal of non-vertex points, cone volume). No result signal changes: region labels, measures, and statuses are bit-identical.
- Add `find_facet_reference_point_normal` with `FacePointPreference` (`"center"`, default, or `"vertex"`), which returns a reference point and a unit normal for each supplied facet, and names the first degenerate facet.
- Add `find_convex_hull_facet_normal_inside`, which returns facet centers, inward unit normals, facet indices, the measure, and the facet offsets that keep every input point inside for any nonnegative tolerance.
- Add `is_in_convex_hull_with_facet_normal` with `FacetMembershipOptions` (`tolerance`, `facet_offset`, `scoring`) and `is_in_convex_hull_with_facet_normal_with_callbacks` with custom deficit scorers. The automatic tolerance is `max(10, d + 2) * spacing(max(|q - p| . |n|, |n| . w, tiny))` per query and facet. Without scoring, no rows-by-facets matrix is formed.
- Add `is_in_convex_hull_linear_programming` with `LinearProgrammingMembershipOptions` (`tolerance` 1e-9, `hull_vertices_only` false). One feasibility program per query decides membership also for segments, planes, and single points: score `-1` for a feasible program, `1` for certified infeasibility, NaN for an inconclusive end such as the pivot cap. The result reports `linear_programs`, `pivots`, and `elapsed_seconds`. `GeometryWorkPolicy::maximum_linear_program_iterations` also caps these programs.
- The tests read DesignOptPy reference vectors from `tests/data/reference-vectors`. The `serde_json` dev-dependency enables `float_roundtrip`, so these files read back exactly.
- Add `FacetMembershipOptions::coordinate_range` (default None, no change) and `FacetMembershipOptions::membership_batch_size` (default None, no change). `coordinate_range` supplies the per-coordinate width `w` of the automatic tolerance instead of the range of the facet reference points, so a caller that knows the hull points gets an allowance that does not depend on the chosen reference points. With an explicit `tolerance`, or with a nonfinite or negative entry or a wrong length, it returns `InvalidInput`. `membership_batch_size` bounds the rows of one deficit matrix: with scoring, consecutive row batches are scored separately, and custom scorers are called once per batch that holds rows of their group. Without scoring, no matrix is formed. Labels and scores do not depend on the batch size. `Some(0)` returns `InvalidInput`.
- `compute_convex_hull` tests the affine rank with the public `designopt_core::compute_affine_rank` instead of a crate-private copy of the same rule. No result signal changes: statuses, messages, and results stay the same.

### Candidate-space options and samplers (breaking; result signal)

- Add `BoxRegionOptions::sampling_box_slack` and `HullRegionOptions::sampling_box_slack` (a fraction in `[0, 1]`, default `0`, no change). A positive slack `s` moves each endpoint of the proposal box of a fitted box or hull to `strict * (1 - s) + relaxed * s`, toward the relaxed evidence box (each face reaches the nearest outside row whose other coordinates lie inside the strict box), clipped to the domain. It changes `sampling_box` only: membership, `membership_box`, `plot_envelope`, exact measures, trimming, and geometry comparisons do not change. Tradeoff: samplers propose near the box faces, also designs that the evidence labeled outside, so the acceptance rate falls. `estimate_measure` reports its fraction relative to the wider box. Add `BoxRegionOptions::validate`. A slack outside `[0, 1]` or NaN is `InvalidInput("sampling_box_slack must lie in [0, 1]")`.
- `BoundingBoxRegion::with_options` returns `RegionResult<Self>`, because it validates the options (breaking). `BoxRegionOptions` no longer derives `Eq`, because it holds an `f64`; it keeps `PartialEq`.
- Add `PlanarRegion::convex_hull_evidence(&PlanarHullOptions)` with `PlanarHullOptions` (`tolerance`, default `1e-9`; `fixed_variables`, default all free; `maximum_candidates`, default one million), `PlanarHullEvidence` (`vertices`, `simplices`, `measure`, `complete`, `status`), and `PlanarHullStatus` (`complete`, `undefined`, `work-limit`, `arithmetic-unavailable`). It reconstructs the region or one fixed-coordinate slice in the free coordinates, as DesignOptPy does: empty slices are complete with measure 0, lower-dimensional slices have measure 0, and a feasible fully fixed point has measure 1. Limits are statuses without arrays, not errors. The existing `vertices` and `convex_hull` methods do not change.
- Result signal: `corner_removal_candidates` with `CornerSearch::All` returns its proposals in the DesignOptPy order. Proposal `k` (zero-based) sets orientation entry `j` to bit `d - 1 - j` of `k`, so the last coordinate changes fastest (`FFF, FFT, FTF, FTT, TFF, TFT, TTF, TTT` for three coordinates). Formerly the first coordinate changed fastest. The set of proposals, each anchor and mask, the orientation count and its `maximum_candidates` check, and the `CornerSearch::Away` proposal are unchanged. Component trimming keeps the first of exactly tied proposals, so it can now select another corner among tied proposals, and seeded component runs with corner regions can return other regions, measures, and statuses. No existing test changed its expected corner selection.
- Add `PlanarRegionOptions::witness_source` with `PlanarWitnessSource` (`"evidence"`, default, no change; `"anchors"`), exported from the crate root. It selects the rows that the opt-in `PlanarRedundancyRule::Witness` projects onto each plane: `Evidence` uses the stored evidence before the update, the update samples, and the current anchors, as before; `Anchors` uses only the anchors of the cuts that remain after the equal-normal rule. The option has no effect under the default `Exact` rule. Tradeoff: `Anchors` costs less work but usually removes more older cuts without proof, so the region grows more and can accept more bad designs. `PlanarWitnessSource::parse` ignores letter case and rejects other names with `"witness_source must be evidence or anchors"`. The rustdoc of `PlanarRedundancyRule::Witness`, `perform_detailed_redundancy_check`, and `redundancy_margin` now also describes the witness rule. DesignOptPy has the same option name and values.
- Add `describe_geometry(region, policy)`, `GeometryDescription` (`kind`, `bounds`, `boundary`, `complete`, `status`), and `GeometryDescriptionKind` (`"box"`, `"convex"`, `"corner"`). The record is the normalized, rounded description that `geometry_change` and `geometry_is_subset` compare, built with their private steps in their order: box endpoints for boxes, unfitted hulls, and uncut planar regions; rounded vertices for fitted hulls and cut planar regions; merged exposed faces for corner regions. An unavailable-geometry error of these steps gives an incomplete record with its status (`complete` false, no arrays); empty convex geometry gives a complete `0 x d` boundary without bounds. A dynamic region is `InvalidInput("dynamic regions have no native geometry description")`. Comparisons do not change. DesignOptPy `describe_geometry` returns the same fields; its `status` is `"complete"` where Rust has `None`.
- Add `MeasureOptions::evaluation_batch_size` (default `None`, one batch, no change) and `MeasureEstimate::evaluation_batch_size`. `estimate_measure` draws and classifies its Monte Carlo rows in consecutive batches of at most this many rows. The batches continue one generator stream, so every batch size gives the same estimate, counts, and intervals, bit for bit; the option bounds only temporary memory. The estimate echoes the request on every return path, also for exact measures, undefined geometry, cache hits, and dynamic provider measures (`DynamicRegion::measure` sets the field after the provider returns). `Some(0)` is `InvalidInput("evaluation_batch_size must be positive")` before any work. DesignOptPy has the same option and result field. Callers that build a `MeasureEstimate` literal, such as a dynamic provider, add the field.
- Add `GeometryWorkPolicy::linear_program_tolerance` (default `1e-9`, no change; a real in `[1e-10, 1e-3]` in normalized domain units). It sets the feasibility and optimality tolerances of every convex-distance linear program of `geometry_change`, `geometry_change_evidence`, and `geometry_is_subset`, the reported `GeometryComparisonEvidence::numerical_tolerance`, and the containment allowance of `geometry_is_subset` for convex geometry (a proposed vertex within this infinity-norm distance of the container is contained). Tradeoff: a larger tolerance accepts containment of vertices up to that distance outside the container. It does not change box-to-box or corner comparisons, the planar redundancy proofs, `is_in_convex_hull_linear_programming` (which keeps `LinearProgrammingMembershipOptions::tolerance`), or the fixed `1e-9 / 16` allowance of the exact model-conversion check. `GeometryWorkPolicy::validate` rejects another value, also NaN and infinity, with `"linear_program_tolerance must lie in [1e-10, 1e-3]"`. **Breaking:** `GeometryWorkPolicy` no longer derives `Eq`, because it holds an `f64`; it keeps `PartialEq`. DesignOptPy has the same field.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Add `RegionSamplingOptions::adaptive_batch_size`, default false. With it, each rejection batch after the first holds `ceil(1.25 * missing * proposals / accepted)` rows, at least the missing count and at most the default batch size. The returned samples and padding rows are those of the default, because both rules keep the first accepted rows of one proposal stream. Result signal (option only): `attempted_count`, `batches`, the history, and the generator state after the call differ, so a seeded caller that keeps drawing from the same generator changes. Measured at acceptance 0.9 and 1000 rows: 1161 proposals instead of 2000.
- Correction: by default every rejection batch holds `min(count, batch_size, remaining proposals)` rows. An earlier entry said the batches are bounded by the remaining requested rows. That is only the case with `adaptive_batch_size`.
- Planar `sampling_box()` solves each bound program by constraint generation: it starts with the box rows and adds the cut rows that its minimizer violates. Under the witness rule with zero tolerance, the stored coordinate optima are now cleared only when the witness pass removed a cut. A positive tolerance still clears them after any removal. Result signal: proposal bounds can differ at rounding level, so the proposal stream and seeded runs can change. A program with several minimizers can store another optimum point, which changes later reuse decisions. Measured: 60 cuts in 3 coordinates, 8.3 ms to 1.5 ms per box.
- Planar growth moves each stored redundancy witness with its plane instead of discarding it. The next detailed redundancy pass checks every stored witness before it trusts it. Result signal: fewer redundancy programs run after growth. A cut within rounding of redundancy can stay where a program would remove it, so cut counts and later growth and trimming can differ. Measured: growth plus one detailed pass with 40 cuts, 5.4 ms to 2.9 ms.
- Planar trimming proposals compute the eligibility allowance only for rows whose projection lies between zero and a per-row bound, and no longer allocate two row vectors per normal. No result signal changes: proposals, masks and errors are bit-identical. Measured: 4000 rows and 2000 keep rows in 3 coordinates, 0.50 s to 0.39 s per target (with the hashed normal deduplication).
- A full box update merges new rows into evidence that an earlier full update left sorted, instead of sorting all rows again. No result signal changes. Measured: 101,000 evidence rows and 1000 new rows, 32 ms to 25 ms per update.
- Convex comparisons skip the distance program for a source vertex that is also an exact target vertex, because its distance is exactly zero. `planned_linear_programs` is unchanged, and `linear_programs` counts the programs that ran. Result signal: `linear_programs` and `linear_program_iterations` become smaller, `change` can differ at solver-noise level, and a comparison whose skipped program would have failed its certificate or pivot cap can now complete (for example, a 3D hull compared with itself reported ArithmeticUnavailable before and now reports containment).
- Hull classification without variant scoring folds labels and the largest facet deficit per row and allocates no rows-by-facets matrix. The allowance factor and the facet spans are formed once per query. No result signal changes. No speed change was measured; memory per classification drops by rows x facets x 8 bytes.
- A planar region keeps the exact boundary vertices of its last geometry comparison, keyed by its domain, envelope and cuts. A clone with the same key reuses them, runs the work-limit checks again, and adds the stored cell count to `geometry_cells`. No result signal changes. Measured: 24 cuts in 3 coordinates, 6.0 s to 3.1 s per comparison when the prior region was compared before.
- The exact reconstruction of a convex distance uses only the vertices with a positive weight. No result signal changes.
- The single-fit hull shortcut finds the earlier inside rows among the trial rows by a sorted search instead of a pairwise scan. No result signal changes.
- Hull facets in two and three coordinates use closed-form normals (the edge perpendicular, or the cross product of the unit edges) instead of a singular-value decomposition. The rank test uses the edge angle and leaves estimates within 64 eps of the tolerance to the decomposition, so `Degenerate` decisions are those of the decomposition. Volume cones of up to three coordinates use closed-form determinants with the same bits. Result signal: facet normals change by rounding, so labels of points on a facet plane and seeded runs can change. Measured: about 35 percent less time per 2D and 3D hull fit.
- Region updates no longer copy the evidence record or allocate one vector per evidence row. No result signal changes.
- Planar vertex enumeration skips plane sets with duplicate or opposite normals before the matrix build and the SVD. No result signal changes.
- The first program of a planar redundancy proof or bound, which has only the unit box, uses its closed-form minimum instead of the simplex method. Result signal: its vertex and value can differ from the simplex at rounding level, and it cannot fail. A cut that stayed after a failed first program can now be removed.
- The opt-in witness rule reuses one projection buffer and no longer copies the evidence table. No result signal changes.
- Hit-and-run membership checks use the label-only query. No result signal changes.
- The detailed corner redundancy proof counts removals over per-cut index boxes of the partition grid instead of testing every representative point. No result signal changes.
- The exact corner measure marks removed cells by index ranges per cut and sums the cells in the same order. No result signal changes.
- Shape marking of cut anchors uses one hash lookup per evidence row. No result signal changes.
- A corner update without cuts keeps the sampling box of its source when the source's face search stopped at no cap. No result signal changes.
- The preliminary hull fit of a mixed-label update classifies only the earlier rows that are still labeled inside. Result signal: an arithmetic failure that only a skipped outside row would raise no longer occurs, so such a trial can become available.
- Planar equal-normal pruning groups normals with a hash map and runs once per update. No result signal changes.
- Planar trimming deduplicates its normals with a hash set. No result signal changes.
- Corner proposals form row differences once per target and label masks with comparisons. Corner classification skips repeated row validation and, without variant scoring, builds no rows-by-cuts matrix. No result signal changes.
- Planar classification without variant scoring builds no rows-by-cuts matrix. No result signal changes.
- `PlanarCut` keeps its validated scaled direction, so queries no longer allocate and divide it again. No result signal changes.
- The Wilson interval stops its quantile bisection once the interval has no float between its ends. No result signal changes.
- Add `GeometryWorkPolicy::planar_vertex_method` with `PlanarVertexMethod::Enumeration` (default, no change) and the opt-in `PlanarVertexMethod::Incremental`, the double description method. It builds the exact vertices of a planar region one cut at a time, so its work follows the vertex count instead of the `C(2k + cuts, k)` row choices (3 coordinates and 40 cuts: 0.26 s instead of 7.4 s). Both methods give the same vertices when both complete. Result signal with `Incremental`: `maximum_combinations` caps its vertex classifications, tested vertex pairs, and conditioning checks as they occur, and `geometry_cells` counts these work units. Only the row choices that define a returned vertex take the near-singularity test, so a comparison that the enumeration reports as `WorkLimit` or `ArithmeticUnavailable` can complete. designopt-bridge: Geometry options accept `planar_vertex_method` (`enumeration`, default, or `incremental`). Python (designoptrs): `GeometryWorkPolicy` accepts `planar_vertex_method`: `"enumeration"` (default, no change) or the opt-in `"incremental"` double description method, which can complete where the enumeration reports `"work-limit"` or `"arithmetic-unavailable"`.
- Add `Region::prepare_trimming_trials(samples)` and `PreparedTrimmingTrials` with `trimming_trial_membership`, `apply_trimmings_trial` and `apply_trimming`. Each method takes only the trial labels and returns exactly what the `Region` method of the same name returns for the stored rows, errors included. For a convex hull, the value prepares the label-independent work once, at first use, and the trials of one target share it: the prior rows, one sort of the merged rows, the domain test, the guard coordinates, and the search of the prior inside rows. Other variants call the `Region` methods. No result signal changes. Measured per exact hull trial: 6 to 11 percent less time in two and three coordinates, no change in four.
- `RegionSamplingOptions::adaptive_batch_size` uses the shared rule `designopt_core::need_sized_batch`, the same rule as `BoxRegionSamplingOptions::adaptive_batch_size`. No result signal changes.
- Add `PreparedTrimmingTrials::shared_hull_trials` and `SharedHullTrials`, a view of the hull trials of one search step that threads may share. Its `apply_trimmings_trial` and `apply_trimming` return the hull of the matching `PreparedTrimmingTrials` methods, bit for bit, also their errors. The prepared hull trial parts now use `OnceLock`. Results do not change.
- Add `PlanarTrimmingOptions::workers` (default `WorkerCount::ONE`, the serial loop; not serialized) and the constant `PARALLEL_PLANAR_WORK` (8192 row-normal pairs). More than one worker builds the planar proposals of one target on scoped threads, one normal per work item. The proposals, their order, the cuts, the masks and the first error are the same for every worker count. A smaller target stays serial. Boxes, hulls and planar regions use these proposals in component trimming and leanness. designopt-bridge and the Python binding: `planar_options` accepts `workers`.
- Result signal: convex geometry comparisons report `ArithmeticUnavailable` much less often, because their barycentric distance programs now reach certified optima. They also run about 2.5x faster for small vertex counts and up to about 30x faster for 200 vertices.
- Add `BoxRegionOptions` with `keep_defining_rows_only` (default false), set with `BoundingBoxRegion::with_options` and read with `BoundingBoxRegion::options`. `Region::initialize_from_box` keeps the box options. True keeps, after each full box update, only the first inside row at each coordinate extremum and the face-support shape rows (at most 6 rows per coordinate). That update keeps its box, membership, measure and shape rows. Tradeoff (solution quality): the update cost no longer grows with the iteration count (100 updates of 1000 rows in 3 coordinates: last updates 21-41 ms down to 0.29 ms, evidence 100002 rows down to 12). But later updates see fewer earlier rows: a new outside row that repeats a kept face row can give a smaller box or `Degenerate`, and `definition`, `active_design` and the hit-and-run seed rows hold fewer rows.
- Add `HullRegionOptions::keep_defining_rows_only` (default false). True keeps, after each refit, only the hull vertices, the inside coordinate extrema, and the inside rows that place the classification planes. That refit keeps its facets, planes, envelope, measure and membership. Tradeoff (solution quality): later refits see fewer earlier rows, so later hulls, labels, measures, statuses and shortcut counts can differ (30 refits of 300 rows in 2 coordinates: last refits 7-10 ms down to 0.6-0.7 ms, evidence 9004 rows down to 16).
- Result signal: `CandidateRegion::inside_labels` returns the labels of `classify` with the input errors and the errors of the label arithmetic only. Box, hull, and planar regions answer it without scores and stop the cut or facet tests of a row at the first one that removes it. Corner regions no longer form the box score and no longer use the scored path for coordinates above `f64::MAX / 2`. Labels are unchanged. Errors that only the score arithmetic or skipped work raised no longer occur on this path: box projection overflow, outside box score underflow, corner difference overflow, and arithmetic failures of cuts or facets after the first removing one or of rows outside the box. This applies to rejection sampling, Monte Carlo measures, hit-and-run, the prior-row restriction of hull refits, corner `with_evidence`, and the component membership checks. Regions with variant scoring keep the errors of `classify`.
- Add `PlanarRegion::inside_labels_with_options(samples, include_envelope, tolerance)`.
- With 10000 rows: planar (3 coordinates, 20 cuts) 7.1-7.5 ms down to 0.84 ms; hull 3D (92 facets) 31-44 ms down to 7-8 ms; box 0.55-0.60 ms down to 0.25-0.27 ms.
- Rename `MeasureOptions::maximum_evaluations` to `maximum_membership_rows`, without an alias. It caps the Monte Carlo points classified against a region, not model evaluations. The options that custom measure providers receive carry the new key.
- The exact corner measure keeps its last cell sum, keyed bit for bit by the envelope and the cuts. A repeated measure of the same geometry, also on a clone, checks the cell count and `maximum_cells` again and then skips the cell loop. No result signal changes. With 40 cuts in 3 coordinates a repeated measure takes 0.007 ms instead of about 1 ms.
- A corner region keeps the canonical boundary faces of its last geometry comparison, keyed bit for bit by its domain, sampling box, cuts and `precision_digits`. A reuse checks the partition size and the cell cap again and adds the stored partition work to `geometry_cells`. No result signal changes.
- Convex comparisons also skip the distance program of a source vertex that keeps a margin of `rho` inside every bound and half-space of a box, pending-hull or planar target (`a.s + rho * |a|_1 <= b`). Here `rho` is the largest coordinate change of the decimal rounding of the target vertices, measured exactly. Such a vertex lies in the hull of the rounded target vertices, so its distance is exactly zero. Fitted hull targets keep every program, because their facets are rounded planes. `planned_linear_programs` and the `maximum_linear_programs` cap are unchanged. Result signal: `linear_programs` and `linear_program_iterations` become smaller, for example from 28 to 14 programs when a prior planar region lies inside the current one. The component-search counters `geometry_linear_programs` and `geometry_linear_program_iterations` of designopt-sso go down in the same way. `change` and containment can differ at solver-noise level, because a skipped vertex reports exactly zero. A comparison or containment check whose skipped program would have reached its pivot cap or lacked a certificate (`WorkLimit`, `ArithmeticUnavailable`) can now complete.
- Breaking: DynamicRegionProvider, DynamicCutPayload and AnalyticalScoreProvider now require Send + Sync. DynamicRegion and DynamicRegionCut share their frozen snapshot, provider and payload through Arc instead of Rc.
- Region and RegionCut, and the results that hold them (for example ComponentOptimizationResult), are now Send, so a worker thread can return them. Region stays not Sync because planar and corner caches are single-thread.
- Values, statuses and errors are unchanged. A provider whose callbacks must stay on one thread returns CallbackFailure on any other thread.

### Planar redundancy proofs by constraint generation (performance)

- The exact planar redundancy rule (`prune_planar_cuts` with proofs, and the detailed pass of planar updates) solves each
  program by constraint generation. It starts with no cut rows and adds the most violated rows, at most `max(2*d, 8)` per
  round, until the minimizer meets every row or a minimum already proves redundancy. A subset minimum is a lower bound of the
  full minimum, so the decisions equal those of one program with every row in exact arithmetic. Only a stored witness point
  can differ when a program has several minimizers. Result signal: when the full program failed numerically, the old rule kept
  the cut without proof; the small programs can then prove the removal. Of four measured UAV component searches, three kept
  bit-identical cuts. In the fourth (Indoor, 15 + 15 iterations, 100 samples), the full program had failed twice; the later
  regions then differ (measure +0.34 percent, sampled purity unchanged at 0.9802 on 5000 draws). The dense simplex of the full programs computed an SVD of the whole basis and copied the whole
  tableau on each pivot, so the cost grew with the cube of the cut count; these programs took most of the time of a planar
  component search. One planar component search of the UAV study took about 0.36 times as long over 20 + 20 iterations,
  and its cost per iteration no longer grows with the iteration count.

### Linear membership description

- Add `CandidateRegion::membership_half_spaces` and `MembershipHalfSpace`. A box returns no rows and a planar region one row
  per cut, with its stored tolerance. Other classes return `None`. The family linear-program commonality test uses it.

### Label-only membership for corner box removal

- Add `CandidateRegion::inside_labels`, which returns only the inside labels. Its labels and errors are those of `classify`.
  The default calls `classify`. `CornerRemovalRegion` answers it with coordinate comparisons: the box test first, then each
  row that is still inside is compared with the cuts until one removes it. No signed difference or score matrix is formed.
  `CornerRemovalRegion::inside_labels_with_options` does the same with or without the envelope.
- Theory: for finite values, `x - a > 0` exactly when `x > a`, so the labels are bit-identical. With variant scoring, or when
  a coordinate exceeds `f64::MAX / 2` in magnitude, the scored path runs, so its `ArithmeticUnavailable` errors stay.
- Rejection sampling, the Monte Carlo measure, the hit-and-run seed search, and corner evidence labels use it.
  No result signal changes. No speed ratio was measured.

### Opt-in witness rule for planar redundancy

- Add `PlanarRegionOptions::redundancy_rule` with `PlanarRedundancyRule::Exact` (default, no change) and `Witness`.
  `Witness` searches a witness for each cut among the evidence rows projected onto its plane, solves no linear program,
  and removes every cut without a witness that existed before the current update. The cuts of the current update stay.
  Add `prune_planar_cuts_by_witness` for this rule.
- Tradeoff: the rule solves no proof program, but a failed witness search does not prove redundancy. It can remove a cut that still bounds
  the region, so the region can grow beyond its cuts, accept bad designs, and change run statuses. A removal under this rule
  solves the sampling-box programs again, because the nominal region can grow. No speed ratio was measured.

### Rounding allowance grows with the coordinate count (result signal for 9 or more coordinates)

- The automatic allowance of planar membership, of the planar proposal slack, and of the witness check of planar pruning is
  `K * eps` times the sum of the absolute projection terms, with `K = max(10, d + 2)` for `d` coordinates (formerly `K = 10`).
  Hull membership uses `K` units in the last place of its local scale (formerly 10).
- Theory: a `d`-term projection rounds each term at most `d + 1` times, so its forward error is at most `gamma_(d+1)` times
  the term magnitudes, with `gamma_n = n*u/(1 - n*u)` and `u = eps/2`. `K * eps` exceeds `gamma_(d+1)` for every `d` below `2^50`,
  so a point exactly on a plane is retained. The fixed factor 10 bounded this error only up to about 19 coordinates.
- Result signal: labels with at most 8 coordinates do not change. With 9 or more coordinates, a row outside a plane or a facet
  by less than about `(d + 2) * eps` times the local magnitude is now inside, so seeded high-dimensional runs can change.

### Rank-deficient hull trials

- Add `Region::trimming_trial_is_rank_deficient`. It returns whether the inside rows of a hull trial update cannot span a
  full-dimensional hull: at most `dimension` rows, or rows that fail the rank test of a hull fit (`has_full_affine_rank`).
  It follows the update in order. It tests the kept rows of the preliminary fit first, and then the merged rows.
  Other variants return false. Component trimming calls it only after a `Degenerate` trial failure.
- The single-fit shortcut of `fast_trial_membership` runs the rank test of the skipped preliminary fit on the kept rows
  in trial order. A failure returns `None`, so the full trial decides. Before, the shortcut could give a membership to a
  rank-deficient trial, because its own fit sees the rows in sorted order. The guarded shortcut already excluded this case
  with its inradius bound. The extra rank test did not change the five-seed `component_hull_4d` time with the option (time ratio 0.98, median of three, within noise).
- `ConvexHullRegion::refit` keeps its behavior. Its evidence merge is now a separate private step, so the query uses the same rows.

### Hull trial shortcuts become one option

- Add `HullRegionOptions::fast_trial_membership`, default false. Without it, every hull trial runs the exact full update.
  Before, the single-fit shortcut was the default. A seeded search found 6 of 199,975 nearly flat 3D inputs where it
  returned a membership while the full trial raised `degenerate`: the preliminary fit sees the rows in trial order, and its
  rank test failed. Trimming then reported a complete search where the exact rule reports an incomplete one.
- With the option, the hull tries the guarded shortcut of DesignOptPy (`removed_rows_leave_kept_hull`, with the same conditions
  and thresholds), then the single-fit shortcut, then the full trial. The guard assumes a facet bound of `1024 * eps * E`
  that hull fitting does not certify. Both shortcuts skip fits whose failures are then not recorded.
- `Region::trimming_trial_membership` returns `TrialMembership`: the labels and the `TrialMembershipRule` that gave them.
- The single-fit shortcut needs earlier evidence rows (a definition or pending box corners). Without them, the
  full trial is one fit, and there is no preliminary fit to skip. Before, an uninitialized hull on `[0, 1]^4` with the trial
  rows `[0; e1; e2; e3; e4; ones]` reported `HullSingleFit`, so component trimming counted an ordinary trial as a shortcut.
- On `component_hull_4d`, the option gave the same regions on the five benchmark seeds, and the median time of the five
  seeds fell to 0.36 times the time without the option. The exact default took the same time as the former single-fit default,
  because the single fit rarely applies when earlier evidence rows are not among the trial rows.

### Performance with the same results

- The initial simplex of a hull fit reuses two residual buffers instead of allocating vectors for every row and step. The arithmetic is unchanged.
- Planar trimming proposals compute the scaled displacement of each row from the target once per target, instead of once per direction.
  Their masks form the direction of each cut once, instead of once per row. The arithmetic is unchanged.
  Proposal construction took about three quarters of the planar and box component trimming time before this change.

### Agreement with DesignOptPy

- A hull fit whose physical volume underflows or overflows now succeeds. Its membership is available, and `exact_measure`
  returns `ArithmeticUnavailable`. Before, the fit itself returned `ArithmeticUnavailable`, so a component trial lost its
  membership. Example: on the domain `[0, 1e-155]^2`, a triangle with legs `1e-163` has the volume `5e-327`.
  A degenerate facet (a zero volume cone) still makes the fit unavailable.

- Add `DynamicRegion::score_is_unavailable`, so a host wrapper keeps the unavailable score of its inner region.
- `sample_rejection` returns `RegionError::SamplingLimit`, which holds the limit and the work counts, instead of a `WorkLimit` geometry error.
- An exact corner measure selects the Monte Carlo estimate when its cell arithmetic is not representable, and no longer returns an error.
- A planar sampling-box program scales each row by the larger of its largest coefficient and its absolute threshold, as Python `normalized_halfspaces`. This bounds the scaled threshold and can change sampling-box bits.
- A hull facet projection starts at the first facet vertex, and the automatic allowance uses the coordinate range of the hull points, as Python. On random hulls in 2 to 7 dimensions, this usually gave 5 to 40 times less rounding than the facet center. A label can change within rounding of a facet.
- The hull rank cutoff is `max(rows, columns) * eps * largest`, with no spacing helper. Availability can change within a factor of two of the cutoff.
- Comparison rounding sends ties to even, as NumPy does.
- An analytical region without a score function and a box has NaN scores, which mean unavailable, as in DesignOptPy. `DynamicRegionProvider::score_is_unavailable` declares this case.

### Region geometry alignment

- Hull fits follow `normalize_variables`: the rank test uses physical or normalized coordinates and the usual numerical rank rule.
  Facets are built in evidence-box coordinates, so construction tolerances are relative to the evidence.
  A hull can now be unavailable for strongly anisotropic physical evidence, and available for small evidence in a large domain.
- Hull vertices exclude points that are not extreme. Rows that differ only in the sign of a zero merge.
- `trimming_trial_membership` takes the geometry policy, and the hull helper applies to unsorted and duplicate rows with one fit.
- Add `Region::has_exact_proposal_masks` and `Region::proposal_membership`: planar and corner trial membership from a mask without a trial region.
- Remove the classification-row accounting API, `TrimmingTrialWork`, and `GeometryWorkPolicy::maximum_candidates`.
  Remove the unused policy from `updated`, `planar_trimming_candidates`, and `corner_removal_candidates`.
- `sample_rejection` defaults to 1000 batches of the requested row count. An exhausted limit returns `WorkLimit` and no partial sample.
  `batch_size` is optional. A different proposal count can change the random stream and a seeded result.
- `HitAndRunOptions` holds `maximum_proposals`, `maximum_transitions`, and `retain_history`, and no longer holds unused sampling controls.
- Box scores divide by the width of the box, and a fixed coordinate uses its physical distance. This changes scores, not labels.
  An analytical region without a score function reports the box score.
- The automatic planar allowance is `10 * eps`, as in DesignOptPy, and no longer `32 * eps`. This can change a label on a plane by rounding.
- `PlanarCut::new` rejects normalization entries that are not positive.
- Planar pruning merges only exactly equal unit normals, and detailed proofs do the rest. A cut that retains the domain stays until growth or a detailed proof removes it, so later anchors can change.
- Planar growth moves each cut before its deletion test. An axis-aligned sampling box uses exact faces.
  Plane-direction growth uses the grown envelope without linear programs. Corner updates start the face search from the previous sampling box.
- An exact corner measure above `maximum_cells` selects the Monte Carlo estimate and no longer returns `WorkLimit`.
- An empty cut list on a fitted hull refits with the update rule, so it refreshes the evidence.
- One-dimensional planar proposals order the normals -1, then +1. An exact cost tie can therefore select another cut.
- `maximum_linear_program_iterations` is optional and grows with the program.
- Remove `format_version`, `executable_in_export`, and `portable_restore` from region exports and component metadata.
- A dynamic query no longer copies the snapshot. `DynamicRegion::new` still checks that a clone keeps the configuration.

### Candidate search policies and certified trial reuse

- Add `ShapeDefinition::{None, Extremes, ExtremesAndAnchors}` with public names
  `none`, `extremes`, and `extremes-and-anchors` in both foreign adapters.
  Planar regions default to no shape rows. Corner regions retain extrema and anchors by default.
  `CornerRegionOptions::shape_definition` replaces `include_anchors_in_shape_definition` without an alias.
  Shape rows guide later component search; they do not change current geometric membership.
  Fewer shape rows can reduce work and change seeded trajectories and final region quality.
- Change the planar detailed-redundancy cadence from one to five cut-adding updates.
  Corner cadence stays ten. Growth and evidence-only refreshes consume no cadence slots.
  Explicit cadence one retains the earlier, more thorough planar policy.
  Delayed pruning can change later evidence and growth because redundant anchors remain longer.
- Add bounded exact corner sampling-box tightening, separate from the hard membership envelope.
  `sampling_box_maximum_points` defaults to 100000 per slice. A capped face stays conservative.
  Tighter proposals can change random streams and Monte Carlo estimates while membership stays unchanged.
- Add `redundancy_neighbor_count`, default 24, for complete local corner coverage proofs when the full partition is capped.
  Zero disables neighbor proofs. Overlap ranks neighbors; only complete strict-boundary coverage permits deletion.
  If an open partition interval has no representable midpoint, the floating-point proof keeps the cuts.
- Retain planar coordinate-bound optima across certified narrowing updates.
  An old bound is reused only when its physical optimum still satisfies every retained cut.
  Removed old cuts, changed options, changed inferred envelopes, and growth discard this certificate.
  Growth keeps the ordinary complete calculation; no transferred growth shortcut is assumed.
- Add `TrimmingTrialWork` and policy-bearing exact trial helpers.
  Eligible fitted hulls use one fit and one scored classification.
  The native guard requires every old row in the supplied rows and identical fresh/final inside-row order.
  Pending hulls, missing rows, signed-zero ambiguity, and reordered inside rows use the full path.
  Selected proposals still require full evidence updates. Box-only helper APIs retain their prior contract.
- Keep exact-rational native reconstruction and direct native planar masks.
  NumPy determinant batching and shifted-mask shortcuts do not replace native arithmetic and error checks.

### Box evidence updates and exact trials

- Align box labeled trimming updates with Python revision `354f2fc21b2d093a1790a32f3141256271b7e51c`.
  Mixed updates restrict prior inside labels through the fresh inside box before merging evidence.
  Other updates preserve prior labels except where a new coordinate label overrides them.
  The last duplicate label wins, including equality between negative and positive zero.
  An empty box cut list now performs the labeled update rather than an evidence replacement.
  A merge without inside evidence reports unavailable `Degenerate` geometry.
- Keep `fit` as a new fit and `with_evidence` as an evidence replacement without a geometry refit.
  Specialize box shape evidence to nearest projected face supports, preserving first exact distance ties.
  Box fits, refreshes, and evidence restrictions avoid unused violation scores. Explicit scored classification keeps its errors.
- Add inherent `BoundingBoxRegion::trial_membership`, native-box-only `Region::trimming_trial_membership`,
  and pure `Region::trimming_trial_membership_rows` admission.
  Nonmixed labels and conflicting duplicate face labels return `None` for the ordinary trial fallback.
  Box trial objects omit evidence while preserving the full box and measure.
  Zero-bound trial objects run the full merge to preserve bound bits.
  Selected cuts require a full apply to retain merged evidence.
- Include actual prior-row `contains` work in box `trimming_classification_rows`.
  Preparation performs no membership pass. These box membership passes perform zero scored classification calls.
  Keep other native geometry and provider dispatch unchanged.

### Geometry lifecycle and comparison resolution

- Add evidence-defined envelopes, pending hull boxes, adjusted local supporting planes, and explicit/inferred tolerance controls.
- Add target growth/evidence defaults, exact-normal pruning, bounded union proofs, and independent built-in facet scoring.
- Compare rounded descriptions at configured precision while retaining exact model-conversion guards and explicit membership-tolerance unavailability.
- Separate planar combination limits from partition cells and pre-admit actual native classification costs.
- Explicitly select Bland pivots in both internal geometry distance LPs while the public simplex default remains Dantzig.
  Preserve endpoint certificates, solver tolerances, and work limits; report actual pivot work.

### Sampling and measure availability

- Bound rejection batches by remaining requested rows, batch size, and explicit remaining proposal allowance.
  Keep proposal and batch limits disabled by default and retain partial completion signals.
- Add confidence-level Wilson intervals, explicit refresh controls, and reusable inside-count caches.
  Keep undefined measure, standard error, and intervals unavailable.
  Disable the default membership-row cap while retaining explicit caller admission.
- Reject invalid confidence levels before direct dynamic-provider measure callbacks.

- Reuse planar cut directions and validated coordinates within batch classification. Preserve projection arithmetic, errors, and query results.

## 0.1.0 — 2026-10-22

- Require exact nominal evidence for zero convex distance and subset true; tolerant unsupported containment now reports unavailable arithmetic.
- Certify projected planar solver geometry against exact nominal vertices before distance or containment evidence.
- Preserve near-opposing-plane offset separation or return unavailable arithmetic; count and cap all model-validation intersections.
- Route scalar geometry comparison through authoritative native/provider evidence and preserve incomplete statuses and callback failures.
- Add frozen dynamic regions, detached mutable provider operations, opaque cuts, and actual analytical score providers.
- Require optional certified membership bounds and complete dependency keys for custom query consumers.
- Export custom metadata without executable callbacks. Restore only through an explicit checked registry.
- Dispatch custom sampling, measure, comparison, containment, initialization, and trial/final trimming without geometry substitution.
- Require certified finite support for generic total-measure estimates and reject unsupported dynamic hit-and-run geometry.
- Preserve provider-defined metric names, optional work evidence, callback failures, and missing-capability signals.
- Accumulate defining offsets, fixed-coordinate elimination, and projection sums exactly before floating-point conversion.
- Preserve cancelled plane residuals instead of certifying false zero distance or containment.
- Enforce the reconstruction cell cap for fixed planar points and report each examined point.
- Add native convex Hausdorff comparison using qualified simplex distance solves and complete half-space geometry.
- Add canonical corner-boundary metrics, isolated boundary evidence, and exact partition-based containment.
- Preserve empty-set conventions, lower-dimensional planar geometry, actual solver work, and explicit comparison caps.
- Fix planar projection underflow when large equal normal/scale factors cancel to a representable direction.
- Report lost nonzero projection products as unavailable arithmetic rather than false boundary membership.
- Add evidence refresh without refitting, retained hull vertices, and box seed boundary evidence.
- Add combined-cut application for component leanness with concrete planar/corner definitions.
- Add native region queries, certified membership bounds, labeled evidence, and signed ranking scores.
- Add fitted bounding boxes and full-dimensional incremental convex hulls in general dimension.
- Add planar half-space intersections, boundary-vertex enumeration, and exact hull reconstruction.
- Add strict corner-removal geometry, dominated-cut pruning, and bounded exact cell measures.
- Add explicit planar and corner trimming proposals with truthful target-removal masks.
- Add independent uniform/rejection sampling and exact-line-interval hit-and-run sampling.
- Add deterministic bounded Monte Carlo measure estimation with sampling uncertainty and work counts.
- Keep incomplete work, rank loss, unavailable arithmetic, and hull consistency failures distinct.
- Preserve full default reference/orientation searches. Restricted searches remain explicit choices.
