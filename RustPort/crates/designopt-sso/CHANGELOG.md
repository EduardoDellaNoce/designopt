# Changelog

## Unreleased

### Added

- Independent component whole-trimmer and cut/component/pass ranking callbacks with lazy per-trial measure observations.
- Counted mandatory strategy-output validation, separate optional opaque work, and explicit unknown/incomplete completion evidence.
- Component strategy work retained without iteration history, plus reuse of qualified unchanged-output measurements.

- Explicit empty, bounded, and unbounded certified family intersections with optional grouping bounds and proposal-support evidence.
- Frozen component batch metadata exports retain registry dependencies without exporting executable callbacks or claiming portable restoration.
- Explicit weighted volume and minimum-length box measures with positive scalar or per-axis weights.
  Apply volume exponents and interval divisors before aggregation.
- Prepared per-assignment family bounds and starts, controlled caller continuous optimizers, and reusable family search caches.
  Preserve original cached solve evidence and report only new model work on reuse.
- Native CSV/XLSX batch configuration input/output with shared bounded literals, fixed-option inheritance, and typed box/component preparation.
- Supplied, pooled, and mutable callback compensation distances with shared-core covariance policies and retained effective geometry.
- Full-component projection into A coordinates, plus preserved A bounds and full-initial-design A values.
- Mutable shared-core ranking callbacks for compensation and uncertainty decisions without changing deficit-owned satisfaction.
- Native sequential quadratic compensation with original physical constraints, rich callback failure propagation, and optional solver evidence.

- Native box growth, seeded sampling, deficit labels, full greedy trimming, and leanness.
- Stable score orders and deterministic measure/residual/viable tie-breaking.
- Phase schedules, whole-batch budgets, growth adaptation, and explicit stopping evidence.
- Optional retained arrays, timing, custom measures, and live progress callbacks.
- Checked native sampler, trimmer, and growth-adaptation hooks, plus independent ranking policies and weights.
- Contextual box evaluation with nested actual-model work caps, typed work-limit termination, and partial composite evidence.
- Mutable good/bad ranking callbacks for both deficit groups and checked custom exclusion permutations.
- Native multi-fidelity and compensation evaluators with physical verification and explicit actual-model accounting.
- Component-region optimization, product-family search, and streaming batch studies with retained numerical evidence.
- Explicit compensation selection policies with unchanged performance ranking by default and optional physical-violation priority.

### Changed

- Ignore the useful fraction in native minimum-length measures, including NaN and out-of-range values, matching Python.
  The existing unweighted minimum-length function previously validated this unused argument.
- Default compensation now uses native sequential quadratic programming, matching the Python default's constrained algorithm family.
  Coordinate polling remains an explicit strategy. Search paths, model work, and selected compensation can change.

### Fixed

- Skip uncertified region bounds during family intersection pruning. Proposal boxes no longer act as membership certificates.
- Disable dynamic family answer reuse without complete native dependency keys or an explicit complete geometry revision.
- Reject lost positive box measures after zero underflow. Preserve true zero from fixed coordinates.
  Recover weighted minimum lengths from overflowing endpoint differences and retain smaller finite intervals.
- Keep unresolved family searches and cancelled common-design witnesses retryable across persistent cache invocations.
- Validate prediction response widths against training-range evidence, including explicitly empty trusted subsets.
- Reject malformed compensation optimizer observations before trusting their scores, labels, or response dimensions.
  Retain completed compensation rows when a later warm-start distance callback fails.
  Treat signed zero distances as equal during stable warm-start ranking.

- Preserve unavailable final component measures as `None` in batch metrics, including initial measurement work limits.
  Keep original termination, geometry status, measurement evidence, and actual model counts.
- Preserve finite endpoint differences before scaling when the domain width overflows.
  Nonzero growth can no longer produce a false exploration convergence signal.
- Skip the retained final-leanness sample copy when leanness is disabled.
- Keep retained and live trimming geometry, measures, and residual evidence consistent after leanness.
