# Native product-family search

`designopt_sso::family` groups product variants and chooses their shared component designs.
All algorithms run in Rust. They do not call Python or SciPy.
Each input matrix stores one design or response per row.

## Assignments and commonality patterns

An `AssignmentScheme` gives each product variant a nonnegative group label.
Variants with equal labels share one component design.
For example, `[0, 1, 0]` makes variants zero and two share one design.
The second variant uses another design.

Labels follow a restricted-growth string.
The first label is zero.
Each later label is at most the largest earlier label plus one.
This rule gives each set partition one unique representation.
`AssignmentScheme::new` checks this rule.
`AssignmentScheme::canonicalize` relabels arbitrary nonnegative identifiers without changing group membership.

`AssignmentIter` enumerates partitions lazily.
`ByGroups` increases group count first, then increases labels lexicographically.
`RestrictedGrowth` increases labels lexicographically directly.
The empty variant set has one empty partition.
The iterator uses memory proportional to the variant count.
It does not calculate the Bell number before yielding its first result.

The Bell number counts every partition.
`stirling_numbers(n)[k]` counts partitions into exactly `k` groups.
The recurrence is `S(n,k) = k*S(n-1,k) + S(n-1,k-1)`.
The first term inserts the last variant into an existing group.
The second term creates a new group.
`bell_number` sums this row.
These counts use checked `u128` integers.
An unrepresentable count returns a numerical error.
Use the lazy iterator when only a short prefix is needed.

A commonality pattern is a Boolean vector with one entry per variant.
Its true entries select one candidate sharing group.
`CommonalityPatternIter` yields nonempty patterns by decreasing selected-member count.
Within one count, it preserves Boolean-product order with false before true.
`BinaryVectorIter` instead enumerates fixed-cardinality vectors by active-index combinations.
Both iterators avoid machine-word bit-mask limits.

`AssignmentIter::restricted` accepts allowed complete group patterns.
A partial group survives only if an allowed row can extend it.
Already assigned variants cannot change groups during this check.
This pruning can avoid enumerating most of a large unrestricted partition space.
`vectors_for_assignment_scheme` packs pattern-row values into canonical group order.
Every assignment group must match exactly one supplied pattern row.

## Exact interval and box operations

`group_intervals` takes one finite `[lower, upper]` pair per variant.
It selects the largest remaining lower endpoint.
It groups every remaining interval that contains that endpoint.
It repeats until every interval belongs to a group.
This greedy stabbing rule minimizes the number of one-dimensional groups.
Any solution must hit the interval with the largest lower endpoint at or beyond that endpoint.
Moving its hitting point to that endpoint preserves all intervals that it previously hit.
Repeating this exchange proves the minimum group count.

`group_boxes` takes finite `DesignBox` values and optional ordered component coordinate lists.
Omitted or empty coordinate lists make each coordinate a separate component.
Inside a multidimensional component, it applies the interval selection rule in coordinate order.
Later coordinates can remove the box that supplied an earlier chosen endpoint.
The function therefore recomputes the exact intersection after group selection.
It does not report the earlier chosen endpoint as the intersection's lower bound.
Multidimensional grouping is a heuristic.
Coordinate order can change its result and group count.
`minimum_group_count_certified` is true only for a one-dimensional component.

`intersect_boxes` returns the maximum lower and minimum upper endpoint in every coordinate.
An intersection is empty exactly when a lower endpoint exceeds its upper endpoint.
Touching faces and fixed coordinates remain valid.
`box_assignment_bounds` concatenates each group's exact intersection in canonical group-block order.

`box_commonality` tests explicit patterns or lazily generates every nonempty pattern.
Each processed pattern retains its intersection or an explicit empty-intersection result.
Untested patterns are absent.
An optional operation-wide pattern budget counts one pattern per component.
A work stop returns tested entries with a typed partial-traversal signal.

## Common component designs

General geometry uses `designopt_regions::CandidateRegion`.
`membership_box()` optionally supplies a finite box containing every accepted point.
A supplied box can also contain rejected points. `None` declares no such certificate.
Declared bounds and sampling boxes describe domains or proposal policies. They are not substitute membership certificates.
`certified_common_bounds` intersects only the available certificates.
It returns `Empty`, `Bounded`, or `Unbounded` when all certificates are absent.
One genuine finite certificate bounds a common intersection, even when other members accept outside their declared bounds.
A disjoint certified intersection proves that no common design exists.
A nonempty certified intersection does not prove that a shared design exists.
`common_bounds` retains `None` only for certified emptiness and returns an explicit unbounded-search error for all-absent certificates.
The bounded common-design solver never silently substitutes a sampling box or declared domain.

`find_common_design` returns one of three outcomes:

- `Feasible`: a finite design passed all authoritative membership and constraint checks.
- `CertifiedInfeasible`: certified outer membership boxes have an empty intersection.
- `SearchMiss`: a finite search did not establish a verified design.

A search miss cannot justify rejecting a superset.
The returned `design` contains a verified witness only.
The continuous search result separately retains its best diagnostic proposal.

The search checks configured known designs, retained inside evidence, and the common-box midpoint.
It then runs the selected native continuous method.
Known designs outside the common outer box are skipped.
Every evaluated witness is checked against actual region membership.
Scores alone cannot override a false membership label.
A rejected membership with a nonpositive score becomes positive infinity before score aggregation.

`component_cumulative_score` combines region scores.
The default variant transform treats scores as deficits.
Positive deficits contribute a stable Euclidean norm.
Satisfied finite margins produce a negative geometric mean.
Negative infinity deactivates a score.
An all-inactive row scores negative one.
The optional maximum-score mode instead takes the worst region score.

`FamilyConstraints` contains inequality and equality residuals.
Common-design inequalities must be at most zero.
Equality residuals must have absolute value at most `equality_tolerance`, which defaults to `1e-8`.
Negative infinity deactivates an inequality.
Positive infinity rejects an inequality, and either infinite equality rejects the design.
NaN residuals return an evaluation error.

`component_product_family_constraints` exposes the same block layout for external native solvers.
Its columns start with one aggregate score per group.
User residuals follow, grouped by canonical block.
Equalities become `abs(residual) - equality_tolerance`.
Inequalities remain strict in this primitive.
Every callback call must return one consistent residual width.

## Continuous search choices

`search_bounded` operates on finite boxes, including fixed coordinates.
The callback returns an objective, a verified feasibility flag, and a nonnegative violation.
Feasible designs always outrank infeasible designs.
Among infeasible designs, lower violation precedes lower objective.
The search never replaces a verified incumbent with an unverified proposal.

The default method is native differential evolution, `DE/rand/1/bin`.
It uses 100 generations and 15 population members per nonfixed coordinate, with at least four members.
Each mutation uses three distinct donors that differ from the target.
Binomial crossover always replaces at least one free coordinate.
Out-of-box mutant coordinates receive fresh uniform values.
The algorithm defers population replacement until the generation finishes.
It uses normalized coordinates to avoid subtracting extreme finite box endpoints.

`CoordinatePoll` is an explicit alternative.
It tries positive and negative coordinate moves.
An unsuccessful poll shrinks the domain-relative step.
This method can cost fewer evaluations and miss nonlocal improvements or disconnected feasible sets.
Neither method certifies a global optimum.
The Rust methods do not reproduce SciPy's optimizer trajectories.

`maximum_evaluations` counts actual candidate rows, including known starts and the midpoint.
The common-design classification cap counts actual row-region pairs.
A zero cap performs no corresponding model work.
Cancellation is checked before each candidate evaluation.
`stop_when_feasible` explicitly selects first-witness termination instead of further score optimization.
Optional trial histories do not change work counters or search choices.

## Grouping choices

`score_compatible_groups` exposes `ScoreGroupingMethod`.
The default enum value is `Exhaustive`.
It tests largest remaining subsets first until it finds a verified group.
This selection is thorough over subsets, but it does not solve the global minimum-cover problem.
`WorstIncompatibleRemoval` removes the worst-scoring member at the latest proposal and retries.
If disjoint bounds leave no proposal, it removes the last remaining member first.
This cheaper policy can return more groups or leave a singleton unresolved.

`clique_compatible_groups` first searches every pair.
Verified pairs receive witnessed edges.
Unresolved pair searches remain eligible edges.
Only certified infeasible pairs lose their edges.
Pairwise compatibility never replaces full-group verification.

`RepeatSearch` tests every pairwise-eligible remaining subset, largest first.
`DepthLevel` tests subsets of one greedy clique while keeping its seed.
`PureBacktracking` tests that clique and repeatedly removes its last-added member.
`Auto` chooses repeat search through eight variants, depth level through thirty, and backtracking above thirty.
These explicit heuristics can use fewer searches and return more groups.

`random_compatible_groups` samples the envelope of the remaining membership boxes.
It ranks observed patterns by member count, frequency, then their best worst-member score.
The default schedule uses 10,000 samples per attempt and five attempts per remaining set.
A complete sampling batch must fit the classification budget before any classification starts.
A finite sampling miss leaves the remaining variants unresolved.
When a region has no membership certificate, its sampling box supplies proposal support only.
`proposal_support_complete` is `Some(false)` when any region lacks that containing certificate.
A miss under this support cannot certify a global absence of designs.
Verified sampled groups retain actual witnesses even when all their membership certificates are absent.
Their corresponding `GroupingResult.bounds` entry is `None`, rather than a fabricated proposal-box certificate.

`GroupingResult` stores canonical labels only for `variant_indices`.
`unresolved_variants` retains original indices without witnesses.
Every returned group has an actual verified design.
`GroupingResult.bounds` stores one optional certified box per group.
Its `None` entries mean unavailable certificates, not empty accepted groups.
Operation-local caches retain conclusive common-design evidence.
They do not use search misses as infeasibility certificates.
Pattern checks, actual common-design searches, classifications, and elapsed time remain available without histories.

## Shared-design cost optimization

`optimize_product_family` optimizes one component type per call.
Choose `FamilyGeometry::Boxes` for exact projected box intersections.
Choose `FamilyGeometry::Components` for general native candidate regions.
For independent box components, call the function once per requested coordinate list.

For assignment `[0, 1, 0]` with local coordinates `(x, y)`, the cost input is:

```text
[x_group_0, y_group_0, x_group_1, y_group_1]
```

The cost callback receives the complete vector and its assignment.
It returns a finite scalar cost or positive infinity for an unavailable proposal.
NaN and negative-infinite costs return an evaluation error.
The optional constraint callback receives one component block at a time.
Box geometry supplies exact group-intersection bounds and a midpoint start.
General regions require a verified common-design witness for every group first.
The concatenated witnesses form the continuous search start.
Continuous trials still check actual membership and constraints.
Family-cost qualification defaults to `1e-8` inequality and equality tolerances.
Component witness preparation uses these same family tolerances.
Its local callback subtracts the family inequality tolerance before the strict common-design check.
Its equality tolerance comes from the family options, overriding the nested common-design setting during preparation.
This adaptation preserves assignments that satisfy the final family qualification rules.
Standalone `find_common_design` keeps strict nonpositive inequalities and its own configured equality tolerance.
Membership remains authoritative and strict under each region's own numerical rule.

`FamilyAssignmentSearch::Exhaustive` is the default.
It lazily visits every requested assignment, increasing group count first.
An explicit assignment list preserves caller order.
`Genetic` explicitly selects a cheaper heuristic over canonical labels.
It uses tournament selection, uniform parent crossover, per-label mutation, and one elite.
It caches conclusive assignment results to avoid repeating continuous searches for duplicate proposals.
Unresolved search misses remain retryable.
Genetic completion never sets `traversal_complete` to true.

`traversal_complete` means that every requested discrete assignment was processed.
It does not certify continuous global optimality or turn search misses into infeasibility proofs.
Each candidate retains its own continuous stop reason.
The outer result retains its best verified candidate even when an operation-wide work limit stops traversal.
Actual assignments, objective calls, constraint calls, scored rows, classifications, and cache hits are counted separately.

## Prepared assignment inputs

`optimize_product_family_with_execution` adds caller-owned execution settings to the ordinary family entry point.
`FamilyExecution.prepared_assignments` maps canonical assignments to `PreparedFamilyAssignment` records.
Each record contains optional `bounds` and `initial_design` values.
Their width is the component width multiplied by the assignment's group count.
All coordinates must be finite. Each supplied start must lie inside its search bounds.

Without explicit bounds, preparation uses the geometry-derived intersections and component witnesses described above.
An explicit start replaces the generated start.
Explicit bounds bypass component witness preparation and use their midpoint when no start was supplied.
This lets callers reuse earlier preparation or explore a chosen restricted subproblem.
Explicit bounds do not establish actual membership.
Every evaluated block still passes the original component or projected-box membership checks.
Broader caller bounds cannot make an outside design feasible.
Restrictive caller bounds can exclude a better design and therefore change solution quality.
The same preparation map applies to exhaustive and genetic assignment traversal.

## Caller continuous algorithms

`FamilyContinuousOptimizer` receives finite bounds, qualified starts, effective limits, and an explicit random generator.
Its controlled evaluator returns `FamilyTrial` with the raw cost, authoritative feasibility, and aggregate residual violation.
The algorithm can capture typed solver settings and mutable state.
`FamilyExecution.optimizer` selects it for family-cost subproblems.
`common_optimizer` selects an independent algorithm for component witness scores.
`find_common_design_with_optimizer` exposes the same adapter for a standalone strict common-design search.
Omitting an adapter preserves the native method in `ContinuousSearchOptions`.

The workflow evaluates starts and the midpoint before calling the adapter.
Each adapter evaluator call consumes real remaining row and classification work.
The evaluator returns `None` after a work limit, cancellation, or requested first witness.
The adapter must return promptly after that signal.
Its internal solver work remains caller-owned.
It controls its iteration schedule; `request.options` supplies the requested native controls for reference.
`Complete` means the caller algorithm returned normally. It does not assert numerical convergence or global optimality.

`ContinuousOptimizerOutput` contains an optional proposed design and optional diagnostic text.
A returned design must have the correct width, finite coordinates, and in-box values.
The workflow independently evaluates it when work remains.
It retains the best verified observed trial, including a start that outperforms the proposal.
No adapter-reported cost or feasibility flag replaces authoritative qualification.
`reported_iterations` is caller evidence. It does not increase native iteration counts or model evaluation counts.
Trial histories remain optional and do not change admission limits.
Direct common-design constraints remain strict; family witness preparation still applies the reviewed family tolerances.

## Persistent answers and evidence

Set `FamilyExecution.cache` to a caller-owned `FamilySearchCache` to retain answers across invocations.
Supply a nonblank `problem_revision` that identifies the complete opaque problem and callback configuration.
Change this revision after changing captured cost state, constraints, classifier state, adapter settings, or solver implementation.
Rust callbacks do not expose those values for automatic inspection.
Reusing the same revision explicitly asserts that these opaque inputs have unchanged meaning.

Dynamic and unknown custom queries require an additional complete geometry identity before any answer reuse.
`CandidateRegion::cache_dependency_key` can supply an explicit key covering geometry and every external numerical dependency.
Unknown custom queries are dynamic by default. Display descriptors, snapshot IDs, callback addresses, and bounds do not suffice.
Alternatively, set `complete_geometry_revision` only when that revision identifies every supplied region and its complete dependencies.
The ordinary `problem_revision` alone does not assert this stronger geometry guarantee.
Without either complete identity, family and grouping subset caches do not reuse dynamic answers.
This can increase actual searches and consume an existing work budget sooner. It preserves the meaning of retained evidence.
Complete native keys and explicit whole-geometry revisions enter the configuration binding and invalidate old answers when changed.
Grouping has no whole-problem revision parameter, so its subset reuse requires complete native dependency keys.

The cache also compares visible geometry and numerical/search policies automatically.
It snapshots every endpoint and retained sample bit without truncation or a lossy hash.
Changes invalidate the whole cache.
Changes to one assignment's prepared inputs invalidate that assignment's answer independently.
Only verified feasible answers and certified infeasibility are retained.
Search misses and cancelled solves are not persisted, so later searches can retry them.

A hit reuses the earlier heuristic solution under the same problem and search policy.
It does not certify continuous optimality or repeat that solve's model work.
It also skips the original random draws. Reset the cache or change the revision to request an independent stochastic restart.
The returned candidate's `diagnostics` counts only new work and the cache hit.
`cached_solve_diagnostics` preserves the original solve's counts.
Retained continuous histories and adapter output describe that original solve.
Cache `diagnostics()` accumulates work from completed invocations, including earlier revisions.
`len()`, `invalidations()`, and `reset()` expose retained-answer and invalidation evidence.
Reset discards answers while preserving cumulative diagnostic counts.

## Numerical limits

This native module does not claim complete Python interface parity.
Callers choose Rust-native algorithms or implement the checked adapter for their own solver.
The module does not invoke SciPy or reproduce its optimizer trajectories.
Random generators are explicit mutable inputs.
Native seeded runs reproduce native samples, not NumPy sample sequences.
The behavior fixtures are in `tests/family_behavior.rs` and `tests/family_preparation.rs`.
