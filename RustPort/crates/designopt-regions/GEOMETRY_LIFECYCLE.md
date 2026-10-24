# Native geometry lifecycle

This guide describes the native geometry changes aligned with Python revision
`fe61e1b8669cb93d2516c9e2b9a7859c1d39e2c2`.
Source alignment does not establish executed parity or performance qualification.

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
`plot_envelope` supplies the plotting extent. It does not change the membership certificate.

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

Update pruning advances its configured cadence when at least two cuts need a pruning event.
Only updates that add cuts can run a detailed proof. Trial updates skip that proof.
Growth can run cheap pruning and advance cadence, but it runs no detailed proof.
The default detailed cadence is one for planar cuts and ten for corner cuts.

## Pending and fitted hulls

`ConvexHullRegion::from_box` stores pending box geometry without enumerating corners.
It supports fixed-coordinate seeds and box-only growth.
The first real refit preserves positive-width seed corners.
That operation checks a fixed 100000-corner cap before allocation.
Fitted hulls retain the native incremental visible-facet algorithm.
Facet edge normalization improves rank decisions without replacing that algorithm.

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

All three native accessors perform pure preparation. They invoke no provider callbacks.

| Accessor | Membership rows charged by the later operation |
| --- | --- |
| `evidence_classification_rows(samples)` | Supplied rows; fitted hulls also append their stored vertices. |
| `trimming_classification_rows(samples, retained, cuts, trial, policy)` | Exact prepared update rows; mixed hull refits charge prior rows against the fresh hull. |
| `proposal_classification_rows(samples, target, keep, planar, corner, policy)` | Original row count times actual distinct nonzero proposal directions. |

Cut application uses the same final-evidence preparation as its accessor.
Proposal masks classify the original rows once per actual direction.
An empty keep set returns no proposals and charges zero rows.
Dynamic geometry retains its provider-specific admission path.
