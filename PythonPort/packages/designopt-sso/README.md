# designopt-sso

Independently installable and versioned `sso` component of DesignOpt.
Use the existing `designopt.sso` Python imports.

After publication, install with `python -m pip install designopt-sso`. From the source
workspace, use `uv sync --package designopt-sso`. To install the complete family,
including X-Ray and optional workbook and palette support, use `designopt`.

See the [workspace documentation](../../README.md) for development and release workflows.

## Family witnesses and bounded work

All grouping paths bind `SearchCache` to region geometry and the configured
finder, score, solver and constraints. Verified witnesses and certified failures
are reusable; bounded search misses remain retryable. Call `cache.reset()` after
changing mutable callback or region state that has no revision signal. Common
search refinement and continuous family optimization preserve an established
feasible incumbent when a solver returns an invalid or worse proposal. Accepted
costs are recomputed from the objective.

Box and component exhaustive optimizers accept `evaluation_budget`,
`result_budget` and `cancellation_function`. These are operation totals across
assignments and components, checked between subproblems; they do not bound calls
inside a continuous solver. Setting a cooperative control enables lazy partial
execution. Each `ExhaustiveFamilyResult` reports `complete` and `stop_reason` and
keeps useful verified candidates; partial output is not durable resume state.
`maximum_schemes` remains the existing fail-closed preflight guard for complete
execution and an additional operation limit in partial execution.

Rejection refills request the remaining needed rows and proposal allowance.
`maximum_evaluations` is a hard operation proposal total for both all-feasible
and individual-feasible sampling, including fresh padding fillers. Independent
sampling additionally accepts `maximum_evaluations_per_component`. Optional
padding retention is reduced when its completion would exceed an allowance.


## Candidate geometry and stochastic optimization

Undefined bounded candidates classify within their declared domain or explicit
seed proposal envelope while retaining an unavailable (`None`) region measure.
`generate_candidate_space` replaces geometry and evidence; `update_candidate_space`
adds evidence incrementally. Expansion grows the proposal envelope inside the
design domain, including point seeds. Component optimization accepts planar,
corner, bounding-box and convex-hull candidates. Analytical regions remain query
fixtures with unsupported expansion/update operations.

Default component cut ranking preserves the full product's jointly acceptable
and useful designs, then removes excluded designs, followed by local removal and
retention counts. Exact ranking ties compare normalized geometry in declared
variable order: interleaved lower/upper endpoints, then canonical convex vertices
or merged exposed rectilinear faces. Redundant descriptions produce the same key;
component boundary descriptors have separators. Box trimming maximizes the
configured finite measure and uses the same endpoint rule on exact measure ties.
Explicit ascending/descending score orders preserve input order for equal scores.

Exploration convergence requires `exploration_purity` (default 0.95) and normalized
geometry change at most `exploration_geometry_tolerance` (default 0.01). Convex
geometry uses symmetric L-infinity Hausdorff distance to the convex set, including
cut changes and translations. Corner geometry compares canonical exposed faces;
a topology change conservatively reports one. Canonical coordinates are rounded
to twelve decimals. Geometry construction is limited to 100000 candidate cells or
vertices by default; unsupported analytical/custom comparisons raise an error.
Consolidation accepts a sufficiently pure candidate before trimming. Useful shape
rows serve intermediate construction, and final/per-iteration leanness protects
only jointly viable evaluated rows. Rollback retains accepted-candidate evidence.

`maximum_function_evaluations` is a hard total of evaluated sample rows across both
phases. `maximum_exploration_evaluations` and `maximum_consolidation_evaluations` are
additional phase caps. Complete iterations must fit the remaining allowance;
padding and shape rows are not evaluated. `maximum_trimming_passes` caps each trim
search, and `maximum_shape_samples` preflights constructed shape rows (default
100000). These controls do not bound every solver operation or total elapsed time.
Zero growth and zero geometry tolerance are supported; purity endpoints that
would divide by zero during adaptation require `adaptive_growth=False`.

`BoxTrimResult` exposes selected box/measure, `passes_completed`, `search_complete`
and `residual_exclusions`; unpacking yields its two geometric outputs.
`ComponentTrimResult` exposes the corresponding component search facts. Iteration
records retain these facts when available. Custom callbacks may omit search
work facts (`None`); residual exclusions are derived from returned geometry.
Termination reasons and sampled purity describe observed stopping/evidence;
they do not certify unsampled feasibility. `final_measure` measures returned
geometry after final leanness, independently of the sampled before/after history.
Unknown final geometry remains unavailable; undefined normalization is `NaN`,
and consolidation growth is `None` in records (`NaN` in numeric metric series).

Planar/corner `estimate_measure` returns value, sample count, evaluations, seed,
cache-hit status and plug-in standard error. An immutable geometry owns its cache;
changing sample count/seed refines independently of the configured scalar
`measure` property. Estimates use a local generator and a default 100000-row cap,
leaving the optimizer/caller generator untouched. Sampling error is not a
feasibility certificate.

Custom evaluated samplers must return the requested finite real rows inside the
active candidate. Custom trimmers must return finite nonnegative measures and
contained supported geometry; convex subset checks use normalized LP tolerance
1e-9, corner subset checks use the bounded exact cell/face partition. Mixed
corner/convex callback containment is unsupported. Contained component subdomains
are supported. Default shape rows come from retained region definitions; an
injected shape sampler may also run on the first enabled iteration and must
respect the active proposal bounds and shape-row limit. Ranking scores must be
finite; negative infinity is not a supported sentinel.
