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
Planar proposals tighten the envelope through bounded coordinate linear programs.
Failed tightening retains the envelope. A small outward rounding guard protects proposal limits.
Retained successful coordinate optima can certify an unchanged bound after a narrowing update.
Each reused optimum must satisfy every current cut with the explicit program tolerance.
Removing an old cut, changing options or inferred envelopes, and growth discard the certificate.
This native implementation keeps the ordinary growth calculation rather than a transferred plane-growth shortcut.
Corner proposals tighten the envelope through bounded strict-orthant slice proofs.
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
Its `definition()` remains `None`. A selected full apply always retains complete merged evidence.
The shortcut changes neither the default search policy nor the represented geometry.

## Cut growth and redundancy

Planar growth moves anchors along the outward unit normal in domain coordinates by default.
Centroid-directed motion remains an explicit option.
Corner growth uses proportional limiting-coordinate counts by default.
Isotropic, removed-corner, and diagonal directions are explicit alternatives.
Growth keeps out-of-domain evidence unchanged and moves only in-domain copies.
Pending explicit seeds grow their box faces before evidence defines cut motion.

Cheap planar pruning merges exactly equal unit normals and keeps the strongest threshold.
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

The policy-bearing exact hull trial helper fits once only after a native order-and-evidence proof.
Every prior row must occur in the supplied trial rows, so required prior-row classification errors remain observable.
The fresh fit's inside-row sequence must equal the final sorted, unique inside-row sequence exactly.
Pending hulls, signed-zero ambiguity, missing rows, and changed inside order take the full refit path.
`TrimmingTrialWork` reports one region construction and one scored classification over the supplied rows.
Selected proposals still use the complete merged update. Box-only helper methods keep their original contract.

Fitted classification uses local supporting planes and fixed coordinate summation order.
Outward offsets retain the fitted inside evidence at explicit zero tolerance.
`facet_deficits` returns the adjusted per-facet matrix.
An explicit nonnegative tolerance bypasses automatic allowance construction.
Omitted tolerance infers local floating-point allowances.
Physical unit-normal projection is the default. Domain-normalized projection remains optional.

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
An explicit native evaluation cap rejects unaffordable new work before classification.
The Python measure options omit that native admission-only key.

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
`maximum_cells` limits corner partitions and box corner enumeration.
Work evidence reports planned and actual solver calls. Limits never select a cheaper geometry rule.
The optimized corner face-merging algorithm and planar classification loop remain in use.

## Admission before classification

The following native accessors perform pure preparation. They invoke no provider callbacks or membership passes.

| Accessor | Membership rows charged by the later operation |
| --- | --- |
| `evidence_classification_rows(samples)` | Supplied rows; fitted hulls also append their stored vertices. Boxes use membership-only `contains`. |
| `trimming_classification_rows(samples, retained, cuts, trial, policy)` | Exact prepared update rows. Mixed box or hull refits charge prior rows against the fresh fit. Cheap box trials charge zero. |
| `trimming_trial_membership_rows(samples, retained)` | `Some(samples.nrows())` for a proved box shortcut; `None` for fallback or other variants. |
| `proposal_classification_rows(samples, target, keep, planar, corner, policy)` | Original row count times actual distinct nonzero proposal directions. |

Cut application uses the same final-evidence preparation as its accessor.
Proposal masks classify the original rows once per actual direction.
An empty keep set returns no proposals and charges zero rows.
Dynamic geometry retains its provider-specific admission path.

Box membership shortcuts and mixed-evidence restrictions call `contains`, without scored `classify` calls.
Admit their actual rows once. Do not add a provider query or an extra classification to measure that cost.
For box updates, the prior row count comes from retained evidence.
An evidence-free fitted trial uses two seed corners; a new domain without fitted evidence uses zero.
A mixed full apply tests those prior rows once. A nonmixed apply tests none.
Signed-zero and duplicate-conflict trial fallbacks use the same prior-row cost as their full merge.
The explicit trial-membership pass has a separate admission from any later trial construction or full apply.
