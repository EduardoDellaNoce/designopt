# Native product-family design

`designopt_sso::family` groups product variants that can share component designs.
It also optimizes the cost of those shared designs. All numerical work runs in Rust.

## Assignments and exact box methods

An assignment is a set partition in original product order.
Equal labels identify variants that share one component design.
`AssignmentScheme` requires canonical restricted-growth labels.
The first label is zero. Each later label introduces at most one new group.
`canonicalize` relabels arbitrary nonnegative labels by first appearance.
`canonicalize_assignment_with_arrays` also moves the column blocks of companion matrices with their groups.
Each companion holds one equal-width block per distinct label, in ascending label order: block `j` belongs to
the label of rank `j`. Gapped labels are valid, so labels `[9, 5, 9]` with `[[50, 51, 90, 91]]` give `[0, 1, 0]`
and `[[90, 91, 50, 51]]`. Labels `0..k` keep the label-indexed layout, because their rank equals their value.
After relabeling, block `g` holds the values of canonical group `g`, and every row is kept.

`vectors_for_assignment_scheme` packs values for one assignment.
For each group in label order, it takes the value row of the pattern row that equals the group membership.
It returns the concatenated rows as one flat vector. Pattern rows must be unique.
An all-false row is valid and matches no group.
`vectors_for_assignment_schemes` packs several value inputs for several component types at once.
A component without supplied assignments gets every assignment whose groups are pattern rows.
That complete restricted enumeration has no work budget.
To bound it, pass the assignments of a budgeted `restricted_assignment_schemes` call.

`AssignmentIter` visits assignments lazily.
`ByGroups` increases group count first. `RestrictedGrowth` uses restricted-growth order.
`all_assignment_schemes` and `all_commonality_patterns` collect complete traversals without item caps.
Use lazy iterators when complete results would be too large.
`enumerate_assignment_schemes(n_variants, order, evaluation_budget)` is the budgeted form of the unrestricted enumeration.
It counts entered search states (`visited_states`, the unit of `restricted_assignment_schemes` below):
one state per partial assignment, counted when the search enters it. By groups, each target group count runs one
traversal, and a child that cannot reach the target is skipped at no cost.
The search stops immediately before it would enter a state beyond the budget, keeps the assignments found, in the
order of `AssignmentIter`, and reports `complete` and `stop_reason`. A complete run for three variants enters
12 states by groups and 8 in restricted-growth order. `AssignmentOrder::as_str` and `from_name` use the names
`by-groups` and `restricted-growth`, as DesignOptPy does.
The number of assignments grows as the Bell numbers.
`compute_bell_number` returns the Bell number, the Stirling row `S(n, 1), ..., S(n, n)`, and the complete Stirling table.
Each table row is one level of the recurrence `S(m, k) = k S(m - 1, k) + S(m - 1, k - 1)`.
The counts are exact `u128` integers. Above `n = 42`, the Bell number is a numerical error.

Commonality patterns come by decreasing selected count by default.
`CommonalityPatternIter::with_order` and `all_commonality_patterns_with_order` take `sort_by_shared_count`.
`false` gives Boolean-product order: the last position changes fastest, and the first row selects only the last variant.
For three variants, that order is `001, 010, 011, 100, 101, 110, 111`. DesignOptPy uses the same orders.

`restricted_assignment_schemes` accepts allowed complete group patterns for each component.
A partial group survives only if an allowed complete pattern can extend it.
An optional `evaluation_budget` counts new depth-first search states across all components.
Returning to a saved continuation does not admit another state.
The result retains completed assignments, `visited_states`, `complete`, and `stop_reason`.
An interrupted enumeration does not claim completeness.

`group_intervals` keeps the exact greedy interval-cover algorithm.
Its minimum group count is certified in one dimension.
`group_boxes` uses exact intersections for accepted groups.
Multidimensional grouping does not receive the one-dimensional minimum-count certificate.
`box_assignment_bounds` constructs exact projected intersections for each assignment group.

## Family domains and score signs

Every region has a finite declared product domain.
Family designs must lie inside it, even when the classifier accepts points outside it.
`certified_common_bounds` intersects all declared domains and available containing membership boxes.
An empty intersection certifies infeasibility.
A nonempty intersection supplies search bounds; it does not prove common membership.

Actual classifier membership determines score sign.
`component_cumulative_score` combines raw member scores, then signs their magnitude from membership.
Accepted rows have nonpositive scores. Rejected rows have strictly positive scores.
Positive infinity rejects a row. Negative infinity remains available as inactive raw evidence.
NaN scores are errors.
Custom common-design scores keep their own sign inside the regions.
They cannot override actual membership.

The variant score treats the region scores `d_i` of a row as requirement deficits.
`variant_score_policy` selects its built-in rules, `variant_score_weights` its positive weights `w_i`,
and `VariantScorers` optional callbacks that replace a rule.
`component_cumulative_score_with_policy` and `component_product_family_constraints_with_policy` take them directly.
The default rules are the geometric mean of a satisfying row, `-prod(|d_i| ^ (w_i / sum(w_i)))` over the
active scores, and the Euclidean norm of a violating row, `norm(w_i * max(d_i, 0))`.
The good score does not change when every weight is multiplied by one factor; the violation norm does.
`WorstCase` takes the largest weighted active score: a positive score times its weight, a nonpositive score divided by it.
A callback receives the rows of its kind and the expanded weights, and it runs once per scored batch.
Membership still fixes the sign, so no rule or callback can make a rejected row a witness.
With unit weights, `[-1, -4]` inside both regions gives -2, and `[3, -4]` outside the first region gives 3, or 6 with weights `[2, 2]`.

`find_common_design` takes one weight for every region or one weight per supplied region.
The grouping functions and the family workflows take one weight per product variant of the call.
Each subset search, finder witness check, and group coverage column then uses the weights of its members, in member order.
The variant score reaches the solver objective, the membership inequality, the `Cumulative` retained-row ranking,
the comparison of the refinement with the retained witness, the finder witness check, and the coverage columns.
A rule other than the default, weights, or a callback needs `use_variant_score` and no custom common-design score.
In a family call, it also needs component geometry, because box geometry builds no coverage column.
Each such unused input is an input error before model work.
`random_compatible_groups` keeps its fixed default ranking.

## One tolerance and separate residual channels

High-level common and family options use `feasibility_tolerance`, with default `1e-6`.
Verification accepts raw inequalities when `c <= feasibility_tolerance`.
It accepts raw equalities when `abs(h) <= feasibility_tolerance`.
The allowance applies once. Bounds and membership remain exact.
The tolerance must be finite and nonnegative.

`VariantConstraint` receives one component design and returns inequality residuals only.
Python group callbacks return a real residual array; an equality tuple is rejected.
`CompleteFamilyConstraint` receives the complete packed design and its `AssignmentScheme`.
It returns separate inequality and equality channels in `FamilyConstraints`.
The Python callback can return an inequality array or an `(inequality, equality)` tuple.

For assignment `[0, 1, 0]` and component coordinates `(x, y)`, the packed vector is:

```text
[x_group_0, y_group_0, x_group_1, y_group_1]
```

`component_product_family_constraints` returns coverage scores first, then raw per-group physical inequalities.
Complete-family inequalities follow those channels during cost optimization.
Complete-family equalities remain separate during the solve and final verification.
Infinite inequalities receive finite placeholders only at the local solver boundary:
`-1` replaces inactive negative infinity; `+1` replaces rejecting positive infinity.
Verification uses raw residuals. Infinite equalities reject a design.

Family witness preparation inherits the family tolerance, physical callback, `use_variant_score`,
`variant_score_policy`, and `variant_score_weights`, and it uses the variant scorers of `execution.common.common`.
Conflicting nondefault nested common tolerances reject before model work.
The default nested tolerance means inheritance. A nested rule other than the default, or nested weights, is an input error.
Configure physical constraints and variant-score selection on the family.
The coverage memo of `reuse_group_evaluations` also stores the values of the variant scorers, so it assumes deterministic scorers.

## Common-design selection

`find_common_design` searches for one design accepted by every selected region.
`find_common_design_with_execution` also accepts typed score, guidance, and optimizer callbacks.
`CommonDesignOptions` first considers `known_designs` and optional retained inside samples.
It checks exact bounds and signed scores, and ranks the qualifying rows.
`existing_sample_ranking` defaults to `WorstCase`; `Cumulative` is explicit.
The physical inequalities are then tested in ascending rank order, and the first passing row is kept.
This is the passing row of lowest rank; the first row wins an exact ranking tie.
The physical callback therefore runs only until the first pass, not once for every qualifying row.
`FamilyDiagnostics::pooled_rows` counts the rows that this step scores, and `pooled_member_rows` the
qualifying rows (inside the exact bounds with a score at most zero), counted before the physical check.
Without a physical constraint, each qualifying row is a verified witness. Both are zero when the step scores
nothing. Unlike `scored_rows`, they count no solver point. Family totals add the counts of each new search.

Each solver point is classified once. The solver asks for the objective, the residuals, and the
membership at the same point, and its derivative sweeps visit the same probes twice. A point with
the same bits reuses its classification and its signed score from a short list of recent points.
`classification_cells` and `scored_rows` count only new work. A custom score runs once per point.
In one grouping or family call, the classification of each block of retained rows (and of the known
designs) in each native region is kept and reused by every subset search that holds both.
Searches with a dynamic region classify their rows again.

`stop_when_existing_feasible` returns a verified retained witness before refinement.
Otherwise `check_score_optimization` controls whether refinement runs.
Disabling refinement does not create a midpoint witness.
An explicit `initial_design` supplies the solver start.
Otherwise the solver uses the retained row, a clipped diagnostic row, or the midpoint.
An early retained return precedes explicit-start validation, as in the target workflow.

The high-level default is native sequential quadratic programming, a local constrained method.
This adopts the target's local SLSQP search policy without calling SciPy.
Box families without user residuals keep empty nonlinear channels.
SQP still solves the bound-constrained quadratic model and independently checks physical bounds.
No synthetic residual or alternate search method is added.
`DifferentialEvolution` and `CoordinatePoll` remain explicit alternatives.
The standalone generic `ContinuousSearchOptions::default` retains differential evolution.
Its `search_bounded` primitive does not supply separate raw channels for local constrained optimization.
Use a high-level common or family operation for `SequentialQuadraticProgramming`.
A local method can miss disconnected feasible sets that a more expensive global search finds.
Native algorithms need not follow SciPy or NumPy trajectories.

Common solver inequalities contain physical residuals, the signed common score, and optional finite membership guidance.
Guidance never replaces hard membership verification.

`CommonDesignOptions::linear_inequalities` (`A x <= b`) and `linear_equalities` (`E x = e`) are hard linear rows
of every witness, one column per design coordinate (default `None`). They hold within `feasibility_tolerance`:
an inequality residual `a x - b` passes at most the tolerance, an absolute equality residual passes at most the
tolerance, and a nonfinite residual rejects the design. Example: the row `[f64::MAX, -f64::MAX]` at `[2, 1.5]`
gives `inf - inf = NaN`, although the exact residual is finite, so the point is not accepted (a conservative rule).
The rows act in every step. A retained row qualifies only when it also passes them, so `pooled_member_rows`
counts the rows that pass them too. The score-search solver receives them as residual columns after the raw ones;
a nonfinite linear column reaches the solver as `+1`, a violated row. The checks of the start and the proposal
apply them after the bounds (see "Independent start and proposal checks"). The linear-program test holds them as
caller rows, and its point must pass them. `validate` rejects nonfinite rows and a right-hand side count other
than the row count (`"linear rows need finite coefficients and one right-hand side per row"`); the search rejects
another column count than the region width (`"linear rows need one column per design coordinate"`) before the
common bounds. A finder witness that fails them is the error `"common_design finder witness violates the linear
rows"`. Theory: unlike the physical rows, which only describe the physical constraint for the linear program,
the linear rows are requirements; one allowance in every step keeps one feasibility claim, and a certificate
covers the same rows with the same allowance. The family searches reject these rows in their common-design
options and take linear rows per assignment instead (see "Cost traversal and result signals").
Results distinguish `Feasible`, `CertifiedInfeasible`, and `SearchMiss`.
A search miss can retain a diagnostic proposal and score. It does not prove emptiness.

### Linear-program intersection test

When no retained sample and no score search gave a witness, `check_with_linear_program` (default true) runs one
linear-program test as the last step, if every region is planar or a box (`CandidateRegion::membership_half_spaces`).
Each planar cut gives one row; boxes are already part of the common bounds. The caller rows of the test are the hard
`linear_inequalities` followed by `physical_linear_inequalities`, an outer linear description of the physical
constraint such as catalogue hull facets, and the hard `linear_equalities` as equality rows. The callback stays
authoritative for the physical constraint. A certificate then proves that no design passes the bounds, the
membership of every region, and the linear rows.
In domain-normalized coordinates, each row is divided by its Euclidean norm, after a scale by its largest coefficient.
The program minimizes `s` subject to every normalized row residual `<= s` and every box-face distance `<= s`.
Its point is the Chebyshev center, the center of the largest inscribed ball, so it lies far from every boundary.
`s < 0` gives `Interior`, and its point is checked like every other witness; a passing point gives `LinearProgram`.
Otherwise the row multipliers are checked as a Farkas certificate in original units with rounding allowances that
cover the planar membership allowance (`K = max(10, d + 2) * eps`), the rounding of the membership test, and the
feasibility tolerance of the caller rows. A passing certificate gives `CertifiedInfeasible` with
`LinearProgramCertificate`. The certificate trusts no solver output: any multipliers that pass prove emptiness.
Grouping caches the certified group and prunes its supersets, as for disjoint bounds.
Without a certificate, the test is `Undecided`, for example for an intersection of zero volume such as two
half-planes that share one line, or for a system that is empty only by a margin below the allowance of its caller
rows. Its minimax-residual point (`minimax_point`, `s >= 0`) is checked like any witness as well, and a passing
point also gives `LinearProgram`: a point on a shared plane that every region accepts, or a design that the
physical check accepts within `feasibility_tolerance`, becomes the witness. The check does not trust the program,
so the point cannot be a false witness. A point that fails the check, an undecided test without a point, and an
inapplicable test (`NotApplicable`) keep the earlier outcome. `CommonDesignResult::linear_program` holds the evidence,
and `FamilyDiagnostics::linear_program_tests` counts the tests. The arithmetic is `f64` only, so the proof needs no precision rule.
Result signal: a group that ended as a search miss can now be feasible or certified infeasible.
The check of an undecided point costs at most one scored row and one physical call per test.
`check_with_linear_program = false` keeps the sampled and numerical search alone.

The program has one variable per free coordinate and one for `t = -s`; a fixed coordinate has no variable.
It minimizes `-t`. Without equality rows, its simplex starts at the lower bounds, a point that meets every row,
so it needs no feasibility phase. With more than `max(2 f, 8)` rows for `f` free coordinates, the program is solved by
constraint generation: the first program holds the box-face rows only, each solve adds the most violated
left-out rows (at most `max(2 f, 8)`), and a solve with `s >= 0` first tries its own multipliers as a
certificate. The loop stops at a passing certificate or when the point meets every row. A row subset has a
larger feasible set, so its minimum is a lower bound; a point that meets every row gives the full minimum;
multipliers of any subset that pass the check prove emptiness. The decision is therefore that of one program
with all rows; only the returned point can differ when several points are optimal. The evidence records
`active_rows` and `program_solves`.

`polyhedral_intersection_with_equalities` also takes caller equality rows `E x = e` (`LinearEqualities`);
`polyhedral_intersection` is the form without them. Every physically feasible design meets an equality row
within the feasibility tolerance, so the certificate gives it the allowance
`delta_e = tol + K (|e_row| · reach + |e|)` with `reach = max(|lower|, |upper|)`, the form of the caller
inequality rows. The normalized equality rows hold exactly in every program, without an `s` term. The simplex
then needs its feasibility phase, and the program can be infeasible, for example `x = 3` in the box `[0, 1]`;
the test is then `Undecided` without a point. The certificate combines the inequality multipliers `y >= 0` and
the equality multipliers `z` of any sign: `g = y'A + z'E` and `R = y'(b + delta) + z'e + |z|'delta_e`.
Equality rows own no region in `core`. An equality row without a free coefficient is dropped at
an offset of exactly zero and makes the test `Undecided` otherwise. An interior point meets the equality rows
only up to the simplex tolerance, so a direct caller checks `|E x - e| <= feasibility_tolerance` before use.
`equality_count` reports the equality rows. The common-design search passes `linear_equalities` as its equality rows.

Every program optimum keeps its point in `minimax_point`, for every decision: the design of smallest largest
normalized residual `s`, mapped and clamped to the bounds as the interior point. It equals `point` for
`Interior`. It is `None` when no program ran, when the last program has no optimum, or when the point is not
finite. With constraint generation it is the minimax point of the active rows of the last program.

`linear_program_placement` selects when the test runs. `AfterScoreSearch` is the default.
`BeforeScoreSearch` runs it after the retained rows and before the score search. A certificate then ends the
search without the score search, its callbacks, and its random draws; a checked program point (interior or
undecided) becomes the witness and the solver start. A subset that the score search alone resolves pays one program more.
`WitnessBeforeScoreSearch` also returns a checked program point without the score search. Its witness is the
program point, not the design with the best aggregate score, so it reduces search thoroughness.
The score search remains the fallback for an inapplicable test, a test without a point, and a point that fails its check.

Inside one grouping or family call, the evidence of a subset that ended as a search miss is kept.
A repeated search of that subset reuses it instead of solving the same program again, and counts it in
`linear_program_reuses`. Its point (interior or undecided) is still checked again, because callbacks can hold state.
A certificate lists the regions whose rows carry it (`core`). When they form a smaller subset,
grouping tests that subset with its own common bounds. A passing certificate stores it as certified
infeasible, so each of its supersets is pruned without a search. Such core subsets appear in `subset_results`.

## Independent start and proposal checks

Every completed bounded solve checks its start and final solver proposal independently, unless the cost
reuse option of a family assignment solve is on (see below):

1. Require a finite vector of the correct width inside exact bounds (`invalid-design`, `bounds`).
2. Check the hard linear rows of the subproblem, when it has any, with the single tolerance: a nonfinite
   residual (`nonfinite-linear-residual`), an inequality above the tolerance (`linear-inequality`), then an
   absolute equality above it (`linear-equality`).
3. Check required region membership (`membership`).
4. Check raw inequalities and equalities with the single tolerance.
5. Recompute the true cost and require a finite value (`invalid-cost`).

The solver itself can be served by point memos: the common-design search keeps the classification and the
custom score of its latest points, and a family assignment solve keeps the coverage and physical residuals of
its latest group blocks (`reuse_group_evaluations`). Each check drops these memos first, so the checks classify
the regions, score the point, and call the physical constraint again. The feasibility test of steps 1 to 4
never reuses a solver observation.

`FamilyOptimizationOptions::reuse_evaluated_costs` (default true) changes step 5 of an assignment solve.
The solve keeps the cost of every design that it evaluated, with the exact bits of the design. A check whose
design is in this memo takes the stored cost instead of calling the cost function again. The solver usually
evaluates the cost at the start and at its final design, so the two checks usually need no cost call.
A check request still counts in `maximum_evaluations`, so the evaluations and the termination do not change.
Result signal: `objective_evaluations` and the cost callback calls drop by up to two per assignment solve.
The reuse assumes a deterministic cost: the same design gives the same cost. Set the option false for a cost
that can change between calls; the checks are then fully independent of the solver observations.
The memo keeps `d + 1` numbers for each cost request of a solve with `d` coordinates and ends with the solve.
For a cost that takes only nanoseconds, this bookkeeping costs about as much time as the two saved calls.
The common-design search keeps its checks fully independent. There, the fresh score of the residual step
also serves the cost, so a stored cost would save no call.

The proposal replaces an accepted start only when its cost is strictly lower.
A cost tie keeps the start. A rejected proposal can leave the start available.
A nonfinite final cost rejects that point; NaN during a solver objective request is an error.
A proposal with the wrong width is an input error.
Intermediate observations remain diagnostic. They do not become implicit final proposals.

`SubproblemEvidence` records `source`, candidate check, incumbent check, and unavailable-solve reason.
`SubproblemCheck` retains available raw residuals and the first rejection reason.
`linear_inequality` and `linear_equality` hold the linear residuals without placeholders, when the subproblem
has such rows and the check reached step 2; the raw `inequality` and `equality` hold no linear column.
Missing residuals mean an earlier decision prevented their evaluation.
Every solver path sees the linear rows: the native sequential quadratic programming and a custom
`FamilyContinuousOptimizer` receive them after the raw residual channels (the `FamilyTrial` channels of an
observation hold them too), and the native global searches count them in the trial violation.
This evidence remains available without retained solver history.

`FamilyContinuousOptimizer` supplies a final proposal and optional reported diagnostics.
Its request contains bounds, one start, options, and the feasibility tolerance.
The Python adapter accepts a report or a generator that yields sample-major query batches.
Feedback contains copied `FamilyTrial` values, including raw inequality and equality channels.
`None` feedback requests an ordinary stop. The adapter must return promptly.
Reported costs and feasibility flags never replace verification.
Reported iterations remain adapter evidence; they do not become native model-call counts.

`maximum_evaluations` counts admitted solver callback requests and final-check requests.
Actual cost, constraint, scored-row, and classification counts remain separate in diagnostics.
The search stops two requests before the budget, and the native searches receive that smaller budget.
The checks of the start and the final proposal then use the two reserved requests, also after a budget stop.
A search that used its share therefore still returns a verified design when it found one.
The termination stays `EvaluationLimit`, because the budget cut the search short.
A budget below two checks the start only, or nothing. A missing check never fabricates a verified incumbent.

## Clique, random grouping, and commonality

Clique grouping records pair compatibility as witnessed, unresolved, or certified impossible.
Unresolved pairs remain eligible. Pairwise feasibility never proves a complete group feasible.
Every accepted clique needs a verified joint witness.
Candidate order prefers witnessed prefix links, remaining witnessed degree, eligible degree, then original index.
Depth-level search saves alternatives at each depth, including vertices outside its first greedy clique.
Repeat search tries eligible subsets by decreasing size.
Pure backtracking removes the last member after a failed joint search.
`Auto` uses repeat search through eight variants, depth level through thirty, then pure backtracking.
`CliqueSelectionMethod::as_str` and `from_name` give and read the DesignOptPy names `auto`, `repeat-search`,
`depth-level`, and `pure-backtracking`, exactly; they equal the serde names.

Each grouping call starts with an empty conclusive subset memo.
Verified witnesses and certified infeasibility can be reused inside that call.
A certified failed subset also rejects its supersets. Search misses remain retryable by default.
`GroupingOptions::reuse_search_misses = true` reuses the answer of a repeated missed subset as a cache hit.
A reused miss counts in `cache_hits`, not in `search_misses`, because no new search runs.
It removes retries that can succeed with random methods, a caller optimizer or finder, or stateful callbacks,
so it reduces search thoroughness. Misses never enter `subset_results` and never prune a superset.
No persistent public cache or revision interface remains.
`evaluation_budget` counts actual finder calls; memo hits and proof prunes are free.
Diagnostics separate calls, search misses, hits, proof prunes, backtracking, singleton fallback, and selected method.
`search_misses` counts the actual searches that ended with neither a verified witness nor a proof, so
`common_design_searches - search_misses` is the number of conclusive searches. No other count gives it, because pruned
supersets and stored certificate cores enter the memo without a search.
`subset_results` preserves conclusive evidence in insertion order.
The lesson `product_family_clique_policies` of `designopt-examples` compares the four methods on five families with a
known minimum group count and reports these counts.

Random grouping samples the remaining proposal envelope.
It filters memberships by the declared domain and physical inequalities before counting coverage.
A physically rejected row loses every membership.
Selection uses maximum coverage, pattern frequency, best ranking score, then original variant order.
The physical filter visits the member counts from the highest down and stops at the first count with a
passing row. A row with fewer members cannot win, because a smaller pattern never ranks first, so the
filter does not see it. The selected group and witness equal those of filtering every row.
`sample_ranking` defaults to `WorstCase`; `Cumulative` is explicit.
A custom sampler must return the requested number of finite in-envelope rows.
Exhausting sampling attempts raises an evaluation error.
Cancellation and native work limits retain explicit partial coverage.

`validate_component_commonality` grows a frontier in increasing cardinality.
Witnessed and unresolved rows can generate larger rows. Certified failures prune supersets.
The growth step is `increase_binary_cardinality`: it turns each `false` entry of each row into `true` and keeps every
new row once, in descending Boolean order. Its rows must have one width and one cardinality (one frontier level);
mixed cardinalities are an input error, as in DesignOptPy. The lesson `product_family_commonality_frontier` of
`designopt-examples` shows the step and the superset pruning on exact intervals.
Proof pruning precedes the row budget.
Results record failed and unresolved rows, completion, counts, and the first pending `next_pattern`.
Empty input is a valid complete result.

## Cost traversal and result signals

`optimize_product_family` handles one component type with box or general-region geometry.
Exhaustive traversal is the default. Explicit lists preserve caller order and duplicates.
A component witness miss continues exhaustive cost optimization from admissible midpoint bounds.
Certified infeasibility skips that solve. Genetic traversal keeps witness misses unresolved and retryable.
The genetic tournament, crossover, canonical-label mutation, and elite policy remain explicit heuristics.
Its defaults are population 10, 100 generations, tournaments of 2, 1 elite, crossover fraction 0.8, and mutation `1 / variants`, as DesignOptPy `AssignmentGeneticOptions`. Each parent pair gives two children.
A mutation rate of `1 / variants` keeps one expected change per assignment at every family size.
An optional stall stop ends a search after `stall_generations` generations whose best cost improves on the best known cost by no more than `function_tolerance`.

`PreparedFamilyAssignment::linear_inequalities` (`A x <= b`) and `linear_equalities` (`E x = e`) give hard linear
rows of one canonical assignment (default `None`). They act on the packed design of the assignment, one block of
component coordinates per group in group-label order, so they need one column per packed coordinate: the
component width times the number of groups. The packed width depends on the assignment, so the rows are given per
assignment, as the prepared bounds and starts are; one map serves the exhaustive and genetic searches, the
repeated runs, the custom outer search, and the parallel box route. The solver of an assignment receives its rows
as residual columns, and its checks apply them after the exact bounds and before membership with the family
`feasibility_tolerance` (see "Independent start and proposal checks"), so a failing point records
`nonfinite-linear-residual`, `linear-inequality`, or `linear-equality` with its residuals in
`SubproblemCheck::linear_inequality` and `linear_equality`. Rows that exclude every checked point give a search
miss (no design, cost `+inf`); they never certify infeasibility, so a genetic or custom `final_status` can become
`search-miss`, never `certified-infeasible`, because of them. An assignment that its bounds already make
unavailable keeps that result. Every prepared entry is checked before any solve: rows with a nonfinite entry, a
right-hand side count other than the row count, or another column count than the packed width are
`InvalidInput("prepared assignment linear rows need finite coefficients, one right-hand side per row, and one
column per packed design coordinate")`; an empty family skips the column check. `FamilyOptimizationOptions::validate`
rejects `common_design.linear_inequalities` and `linear_equalities` for both geometries (`"set linear rows per
assignment in PreparedFamilyAssignment; the common-design search of a family takes none"`), because rows that bind
the group witnesses but not the returned family design would give the family two meanings of "feasible".
Per-group requirements remain available through the physical constraint callback. DesignOptPy takes the same rows
as mappings keyed by assignment (`linear_inequalities`, `linear_equalities`; `linear_inequalities_by_component` and
`linear_equalities_by_component` in the box search).

`FamilyAssignmentSearch::Custom` replaces the outer search with the caller's `FamilyExecution::metaheuristic`.
It implements `AssignmentMetaheuristic` and owns its settings and its randomness. The nested common-design and cost solves stay.
For `n` products, the bounds are `n - 1` zeros and `[1, 2, ..., n - 1]`, because product `p` of a canonical assignment has a label of at most `p`.
The objective accepts reduced labels (`n - 1` entries inside the bounds, with a leading zero added) or full labels (`n` entries).
It relabels them by first appearance, so equivalent labelings share one memo answer.
Each objective call is one requested entry, with the budget, cancellation, memo, and candidate rules of the genetic search.
It returns the verified finite cost, or `+inf` for an assignment without a verified design.
A group without a witness gives `+inf` without a cost solve, as in the genetic search.
After a budget or cancellation stop, the objective returns `+inf` without work.
Invalid labels and model failures are errors. The first one is the result of the call, also when the metaheuristic ignores it.
After the search returns, the call decodes the selected labels and requests that assignment once more.
`selected_assignment` and `metaheuristic_output` report the selection and the output text; both are `None` for the built-in searches.
`best` keeps its meaning: the cheapest verified candidate of all requests.
A metaheuristic with another search, or the custom search without one, is an input error before model work.
Explicit assignment lists and `optimize_product_family_runs` do not take the custom search.

`FamilyOptimizationResult::final_status` (`FamilyFinalStatus`) reports the status of a `Genetic` or `Custom` search:
`feasible`, `certified-infeasible`, `search-miss`, or `empty-family`. It is `None` for the exhaustive search,
which has no final status in DesignOptPy either.
The custom search reports the outcome of its selected assignment, from the last evaluation of that assignment
in the call, or `search-miss` when the call stopped before any evaluation of it. DesignOptPy uses the same rule.
The genetic search reports `feasible` when `best` holds a verified candidate, `certified-infeasible` when at
least one entry was processed and every processed entry was certified infeasible, and `search-miss` otherwise.
DesignOptRs reports the cheapest verified candidate, not a genetic selection, so this rule never claims more than
the record shows. Without a feasible assignment, DesignOptPy reports the outcome of its selected assignment, which
can be `certified-infeasible` where the genetic rule gives `search-miss`.
A `Genetic` or `Custom` search with component geometry and zero regions returns an empty family: no candidate,
no work, a complete traversal, and `empty-family`. It first checks every input that needs no region, as a
nonempty call does, and it runs no model callback and no metaheuristic. `optimize_product_family_runs` returns one
such result per generator and still calls `run_started` for each run. The exhaustive search and box geometry
keep their input error for an empty family.

`FamilyOptimizationOptions::reuse_search_misses` (default false) reuses missed group searches and missed
assignment solves inside one call, with the same thoroughness tradeoff as in grouping.
During one assignment solve, `reuse_group_evaluations` (default true) keeps the coverage score, the
membership, and the physical residuals of each group block for the latest solver points. A derivative probe
changes one block, so every other block reuses its values. Set it false for a physical callback whose
repeated calls at one design can differ. The whole-family constraint runs at every point.
The solver's first residual request at the start reuses the residuals of the width probe at that start.
The start and proposal checks drop the memo and evaluate the membership and residuals again. Their cost
comes from the solve's own cost evaluations while `reuse_evaluated_costs` is on (see "Independent start and
proposal checks").

`evaluation_budget` counts requested assignment entries, including duplicate memo hits.
`processed_assignments` reports those entries; `assignment_evaluations` reports fresh preparation/solve work.
Conclusive assignment and subset summaries preserve insertion order.
`optimize_box_product_family_exhaustive` shares the requested-entry budget across component types.
Native objective and classification caps count actual callback work.

`FamilyOptimizationOptions::assignment_streams` selects the generator of each assignment solve.
`Shared` (the default) passes the caller generator to every solve in traversal order.
A solve that draws then changes the draws of every later solve.
`PerAssignment { seed }` gives requested entry `k` the stream `item_stream(seed, k)` of `designopt_core::parallel`.
The draws of a solve then depend on its position only. The genetic selection and mutation still use the caller generator.
Only differential evolution, a custom optimizer, and component group searches draw.
Sequential quadratic programming and coordinate polling draw nothing, so both choices give the same result for them.
For a drawing method, the per-assignment streams give other seeded results than the shared stream.

## Repeated genetic runs with shared solved assignments

`optimize_product_family_runs` runs one genetic family search per supplied generator, in order, in one call.
Each run has its own generator, budget, subset memo, and result, as an independent call has.
The memo of solved assignments is shared: the call creates it, and every run reuses the conclusive answers of earlier runs.
A reused answer counts one cache hit and no solve work, and it still joins `assignment_results` of the run that requests it.
The memo never leaves the call, so no caller can pass it with other regions, costs, or options.
`run_started` receives each run index before the run starts, so progress can print as it occurs.
A cancelled run ends the call. The search must be genetic, and `workers` must be one.

Every solve must also be repeatable: it draws no random number and gives the same answer in every run.
The assignment solve must use sequential quadratic programming or coordinate polling, or a custom optimizer
whose `FamilyContinuousOptimizer::is_repeatable` returns true (default false).
With component geometry and `check_score_optimization`, the score search of each group follows the same rule
with `common_design.search.method` and the common-design optimizer.
Differential evolution and an undeclared custom optimizer are input errors, with both `assignment_streams` choices.
A repeatable optimizer draws nothing from its generator and keeps no state between calls that changes its output.
The caller's cost, constraints, scores, and finder must be deterministic.

Theory: with repeatable solves and deterministic models, a reused answer has the design and cost of a new solve.
The genetic search reads only these costs and its own generator, and a repeatable solve draws nothing from it.
So the genetic decisions, best designs, and costs equal those of independent runs.
A drawing solve would break this: with `Shared` streams a reused answer skips its draws and shifts every later
draw of the run, and with `PerAssignment` streams the answer depends on its entry position in the earlier run.

Later runs report fewer solves, more cache hits, fewer `subset_results`, and a smaller `elapsed_seconds`.
Their run times therefore do not describe independent runs. Use separate calls to measure the run-time distribution.
A later run also searches fewer subsets, so its subset memo can prune another set of supersets of
certified-infeasible subsets than an independent run. An assignment with an empty group can then end as
`SearchMiss` in one form and `CertifiedInfeasible` in the other, for example with a hull region, which no
linear program can certify. Its cost is unavailable in both forms, so the genetic decisions do not change,
but its entry in `assignment_results` can differ.

## Parallel box-family traversal

`optimize_box_product_family_parallel` runs the exhaustive traversal of one box-family component
on up to `FamilyOptimizationOptions::workers` threads (default one).
It takes thread-safe models: `Fn + Sync` cost and constraints, and a `ParallelFamilyExecution`
with prepared assignments, an optional optimizer factory, and an optional whole-family constraint.
The other family functions take mutable callbacks, which run on the calling thread only.
They reject `workers` above one with an input error.

In box geometry, the bounds of each group come from exact box intersections.
So one assignment solve reads only the boxes, its assignment, the options, its own generator, and the models.
The solves are independent. The function reads the traversal in chunks.
It solves the first request of each admitted assignment of a chunk on the threads.
Then it records the entries of the chunk in traversal order, with the bookkeeping of the serial traversal.
The budget counts requested entries, so it admits a fixed prefix of the traversal and stops at the same entry.
A failed solve is kept as a stored result. Its error applies only when the traversal reaches its entry,
so the call returns the first failure in traversal order, as the serial traversal does, for every worker count.
For example, a new solve of a repeated search miss that fails stops the call before a later failing assignment.
The result equals that of `optimize_product_family_with_execution` with box geometry and the same options and models,
for any worker count, when the models are deterministic. Elapsed times can change.
Each solve receives a new optimizer from the factory. An optimizer that keeps state between solves breaks the equality.

The traversal must be exhaustive. The function has no shared generator and no cancellation.
With `AssignmentStreams::Shared`, the native method must draw nothing (sequential quadratic programming or
coordinate polling) and there must be no optimizer factory. Otherwise select `AssignmentStreams::PerAssignment`.
Component geometry is not supported. Its group searches share a call-local memo and a generator,
and its regions hold single-thread caches.
The Python and bridge family functions take Python or host callbacks, so they keep one worker.

`stop_reason` uses `completed`, `evaluation-budget`, or `cancelled`.
Detailed native termination and adapter output remain available separately.
`traversal_complete` means every requested discrete entry was processed.
It does not prove continuous global optimality or convert unresolved searches into proofs.
Only verified finite-cost candidates can become `best`.
Unavailable designs and costs remain `None`.
Histories are optional. Decisive verification and summaries remain available.

Coordinated native, Python, and performance qualification is required after source integration.
Source review alone does not establish parity.
