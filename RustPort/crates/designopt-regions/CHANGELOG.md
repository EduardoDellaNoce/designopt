# Changelog

## Unreleased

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
