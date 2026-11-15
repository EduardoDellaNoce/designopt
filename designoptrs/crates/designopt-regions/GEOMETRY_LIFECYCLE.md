# Native geometry lifecycle

This guide describes the native geometry changes aligned with Python revision
`fe61e1b8669cb93d2516c9e2b9a7859c1d39e2c2`.
Source alignment does not establish executed parity or performance qualification.
The box evidence and trial sections additionally align with Python revision
`354f2fc21b2d093a1790a32f3141256271b7e51c`.

## Evidence and envelopes

`PlanarRegion::new`, `CornerRemovalRegion::new`, and `ConvexHullRegion::new`
create uninitialized geometry. Membership starts with the domain. Observed measure remains unavailable.
`Region::needs_initial_evidence` identifies this state without classification.

The first cut-region evidence refresh infers an envelope from retained in-domain rows.
An explicit `from_box` seed supplies the envelope before evidence exists.
Later evidence refreshes preserve that explicit or initialized envelope.
`generated` replaces cuts and evidence. Its optional envelope controls inference.
`updated` adds cuts, retains coordinate extrema and surviving anchors, then labels the prepared rows once.
An old anchor survives only when it remains a cut anchor or a required coordinate extremum.

`membership_box` is a certified containing box. `sampling_box` controls proposals.
Planar proposals move one box face per cut when every cut is axis-aligned.
Other cuts tighten the envelope through bounded coordinate linear programs.
Failed tightening retains the envelope. A small outward rounding guard protects proposal limits.
Retained successful coordinate optima can certify an unchanged bound after a narrowing update.
Each reused optimum must satisfy every cut added since its solve, with the explicit program tolerance.
A cut removal discards the optima only with a positive tolerance. Changing options or inferred envelopes also discards them.
Plane-direction growth without a clipped kept anchor moves the optima along their axes.
The grown envelope is then the smallest box of the region, so no linear program runs.
Corner proposals tighten the envelope through bounded strict-orthant slice proofs.
An update starts this search from the previous sampling box, or from the envelope after a growth or an anchor alignment.
`sampling_box_maximum_points` defaults to 100000 per slice. A capped face stays at its unproved position.
Neither tightened proposal box replaces the hard membership envelope.
`plot_envelope` supplies the plotting extent. It does not change the membership certificate.

## Box trials and labeled evidence

`BoundingBoxRegion::fit` creates a new fit from supplied finite rows and aligned labels.
It preserves the supplied evidence, including duplicate rows. At least one label must be inside.
`with_evidence` instead replaces evidence with geometric labels while preserving the current box.
Neither replacement merges older rows. Box face supports use other-coordinate projection and first distance ties.

Box `apply_trimming_trial` and `apply_trimmings_trial` merge labels before fitting the result.
Plane descriptions do not define the box. Empty cut lists still apply the labeled update.
A mixed update first fits its new inside rows, then intersects old inside labels with that fresh box.
All-inside and outside-only updates skip this old-label restriction.
Both forms append new rows and let the last label at each coordinate win.
Numeric row equality includes both signs of zero. The last row supplies the retained coordinate bits.
The unique rows sort in numeric lexicographic order before fitting.
An update without remaining inside evidence returns unavailable `Degenerate` geometry.
Invalid inputs still return `InvalidInput`.

`BoxRegionOptions::keep_defining_rows_only` and `HullRegionOptions::keep_defining_rows_only` default to false.
True keeps, after each full update, only the rows that define the record: for a box the first inside row at each
coordinate extremum and the face-support shape rows; for a hull the vertices, the inside coordinate extrema, and the
inside rows that place the classification planes. The update keeps its geometry and membership, and the rows keep their
sorted order. A later mixed update depends only on its new inside rows in exact arithmetic, but later results can
differ when a new outside row repeats a kept row, or, for hulls, through fit allowances and plane placement.
`Region::initialize_from_box` keeps the box options, as it keeps the hull options.

An evidence-free fitted trial supplies its two box corners when a later full update needs seed evidence.
A newly constructed domain without fitted evidence contributes no prior rows.
Explicit `from_box` seeds already retain their two corners.
These states preserve native domain membership while distinguishing a new fit from an existing fitted box.

`trial_membership(samples, retained)` proves the mixed-update box from the new rows alone.
The proof relies on old retained inside rows lying inside that fresh box.
New inside rows attain its faces unless an outside duplicate removes a face support.
Any conflicting duplicate face row triggers fallback, even when its ordering would leave that support inside.
That conservative choice changes cost only.
Nonmixed labels also return `None`. The caller must then build the ordinary trial.
Other region variants return `None` immediately, without input validation or provider queries.

An available membership shortcut performs one `DesignBox::contains` pass over the supplied rows.
It computes no scores. Its bounds preparation and duplicate proof perform no membership pass.
An evidence-free trial object uses the same shortcut when no bound is zero.
For zero bounds, the trial object runs the full merge and fit to preserve the full result's bound bits.
Its `definition()` remains `None`. A selected full apply retains the merged evidence, or only its defining rows
with `BoxRegionOptions::keep_defining_rows_only`.
The shortcut changes neither the default search policy nor the represented geometry.

## Cut growth and redundancy

Planar growth moves anchors along the outward unit normal in domain coordinates by default.
Centroid-directed motion remains an explicit option.
Corner growth uses proportional limiting-coordinate counts by default.
Isotropic, removed-corner, and diagonal directions are explicit alternatives.
Growth keeps out-of-domain evidence unchanged and moves only in-domain copies.
Pending explicit seeds grow their box faces before evidence defines cut motion.

Growth moves each cut first, and it deletes a cut when the moved half-space retains the domain.
Cheap planar pruning merges exactly equal unit normals and keeps the strongest threshold at its own position.
Detailed pruning solves bounded linear programs. The default keep-side margin is `1e-6`.
Failed solves retain the cut. Stored witnesses can avoid repeated proofs.
Distinct near-parallel normals remain distinct.

Cheap corner pruning removes exact duplicates and dominated orthants.
Detailed pruning proves coverage by the union of other cuts over the bounded domain.
It checks anchor knots and interval interiors. Strict boundaries remain part of the proof.
An insufficient partition cap retains every cut. The default cap is 100000 representatives.
When the full partition is too large, up to `redundancy_neighbor_count` neighbors can provide a smaller complete proof.
The default is 24; zero disables local proofs. Overlap fractions rank neighbors only.
Every deletion still needs coverage of every target boundary stratum by retained neighbors.
A partition whose open interval has no representable midpoint retains its cuts instead of claiming a complete proof.

Update pruning advances its cadence only when it adds cuts and at least two combined cuts precede cheap pruning.
Only updates that add cuts can run a detailed proof. Trial updates skip that proof.
Growth can run cheap pruning but uses no cadence slot. Evidence-only refreshes also use no slot.
The default detailed cadence is five for planar cuts and ten for corner cuts.
Cadence one gives the earlier planar policy. Delayed pruning can change later evidence, growth, and region quality.

`ShapeDefinition` sets which geometric evidence rows component search tries to retain.
Its public names are `none`, `extremes`, and `extremes-and-anchors`.
Planar regions default to `none`; corner regions default to `extremes-and-anchors`.
This replaces the corner-only `include_anchors_in_shape_definition` flag without an alias.
Current geometric labels do not depend on the mask. Later sampled designs and trimming decisions can change.

## Pending and fitted hulls

`ConvexHullRegion::from_box` stores pending box geometry without enumerating corners.
It supports fixed-coordinate seeds and box-only growth.
The first real refit preserves positive-width seed corners.
That operation checks a fixed 100000-corner cap before allocation.
Fitted hulls retain the native incremental visible-facet algorithm.
Facet edge normalization improves rank decisions without replacing that algorithm.
A degenerate facet (a zero volume cone in evidence-box coordinates) makes the fit unavailable.
A physical volume that underflows or overflows makes only the measure unavailable: the fit and its membership stay available,
and `exact_measure` returns `ArithmeticUnavailable`. The facets use evidence-box and unit coordinates, which do not depend on that volume.

A hull trial helper runs only with `HullRegionOptions::fast_trial_membership`, which is false by default.
Without it, every trial takes the full refit path: a fit of the kept rows restricts the prior inside rows, then the merged rows are fitted.
With it, the guarded shortcut first tries a separation proof from one facet fit of the kept rows.
The single-fit shortcut then needs mixed labels, rows inside the domain, earlier evidence rows, and every prior inside row among the trial rows.
Without earlier evidence rows, the full refit is one fit already, so no shortcut applies.
The new labels then replace all prior inside rows, so the final inside rows depend only on the trial rows.
It fits the sorted unique rows once and classifies the original rows. Its coordinates equal those of the full refit.
The preliminary fit sees the kept rows in trial order, and its rank test can fail where the sorted fit passes.
The single-fit shortcut therefore runs that rank test first. A failure takes the full refit path.
Neither shortcut records another failure of a fit that it skips. Other cases take the full refit path.
Selected proposals still use the complete merged update.

A trial update is rank-deficient when the inside rows of one of its fits cannot span a full-dimensional hull:
at most `dimension` rows, or rows that fail the rank test in the fit coordinates.
`Region::trimming_trial_is_rank_deficient` follows the update in order: it tests the kept rows of a preliminary fit first,
and the merged rows only when the kept rows pass. The merged rows depend on the preliminary fit, so the query repeats that fit in this case.
No shortcut gives a membership to a rank-deficient trial. The guard's inradius bound makes both fits pass the rank test,
and the single-fit shortcut tests the preliminary rows itself. Its own fit has the inside rows of the merged fit in the same sorted order.

Fitted classification uses local supporting planes and fixed coordinate summation order.
Outward offsets retain the fitted inside evidence at explicit zero tolerance.
`facet_deficits` returns the adjusted per-facet matrix.
An explicit nonnegative tolerance bypasses automatic allowance construction.
Omitted tolerance infers local floating-point allowances.
The reference point of a facet is its first vertex, and the automatic allowance uses the coordinate range of the hull points.
`normalize_variables` selects the coordinates of the rank test, the projections, and an explicit tolerance.
Physical coordinates are the default. Domain-normalized coordinates remain optional.

`RegionScoringOptions` selects positive scalar or per-facet weights and independent built-in score rules.
Weights and scoring rules change ranking. Deficit signs continue to define membership.
Geometry constructors retain these settings during updates and growth.
The existing core callback scoring interface remains a separate explicit interface.

## Measures and uncertainty

Undefined geometry returns `None` for value, standard error, intervals, and inside count.
It reports zero work. It does not report a false measured zero.
Defined exact measures return values and degenerate intervals without membership work.
Final floating-point measure underflow returns zero. Final overflow remains unavailable.

`MeasureOptions::number_samples = None` resolves the region's default count.
Cut regions use `measure_samples` when configured.
Otherwise they use ten proposals per retained evidence row, with at least one evidence row for sizing.
There is no hidden 100000-row clamp. Other native defaults use 10000 proposals.
`MeasureOptions::maximum_membership_rows` caps the new membership rows of one estimate: the Monte Carlo
points classified against the region. These rows are not model evaluations.
The cap rejects unaffordable new work before classification, with `WorkLimit`. Default `None` sets no cap.
The bridge and the Python measure options accept the same key.

Monte Carlo estimates retain the actual inside count and binomial standard error.
Wilson score intervals remain nonzero at zero or full hits, even when standard error is zero.
Confidence defaults to 0.95. An immutable region caches counts by sample count and seed.
Changing confidence reuses those counts. `refresh = true` performs new classification.
Evidence or geometry changes clear the cache.

## Comparison resolution and work

Comparison precision defaults to twelve decimal places in domain coordinates.
Box descriptions compare rounded endpoints directly and do not enumerate corners.
Pending hull boxes and uncut planar boxes use that path.
Other convex descriptions use rounded vertices and bounded nearest-set linear programs.
Geometry distance programs explicitly use Bland's pivot rule, retaining the preceding internal solver policy.
The public simplex default remains Dantzig. Bland can need more pivots on degenerate models.
The configured pivot budget and all endpoint certification checks remain in force.
Convex containment allows the configured solver feasibility tolerance of `1e-9`.
Exact model-conversion checks still reject unreliable coefficient conversion.
Positive explicit membership tolerance returns `MembershipTolerance` for nominal vertex comparisons.

`maximum_combinations` limits planar intersection reconstruction separately from partition cells.
With the opt-in `planar_vertex_method = incremental`, it limits the work units of the double description method instead.
`maximum_cells` limits corner partitions and box corner enumeration.
An exact corner measure above this limit returns `None`, which selects the Monte Carlo estimate.
Work evidence reports planned and actual solver calls. Limits never select a cheaper geometry rule.
The optimized corner face-merging algorithm and planar classification loop remain in use.
