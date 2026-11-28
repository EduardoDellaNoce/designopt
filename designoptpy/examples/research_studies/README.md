# Research studies: illustrations and studies of the method

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Simple examples](../simple_examples/README.md) · [Physical applications](../application_examples/README.md)

These scripts serve research and teaching. They study the method itself, or they answer one research question with a complete study.

- Six scripts draw figures of one Solution Space Optimization (SSO) mechanic each: the visit order of a solution-compensation
  evaluator, the growth-rate update, the geometry of candidate regions and their scores, the trimming methods, and the trimming slack.
- Two scripts are scaling studies: how much of a round solution space a product of component regions can keep,
  and how fast the number of assignment schemes of a product family grows.
- One study works with data: the compensation policies on the cinematic quadrotor.
- One study compares the heuristic, exhaustive, and genetic product-family searches on a small constructed problem:
  four products with ellipse solution spaces.

Read tutorials 02, 05, and 09 first.

| Script | Question | Run time |
| --- | --- | --- |
| [compensation_evaluation_order.py](compensation_evaluation_order.py) | In which order does a solution-compensation evaluator visit the A-space designs of a batch, and which evaluated design gives the next design its warm start? | short |
| [component_ball_volume_fraction.py](component_ball_volume_fraction.py) | How much of a round complete solution space can a component solution space keep, and how does that fraction fall with the dimension and the number of components? | short |
| [growth_rate_update_factors.py](growth_rate_update_factors.py) | By which factor does each adaptive growth policy change the growth rate, as a function of the observed purity? | short |
| [candidate_space_geometry.py](candidate_space_geometry.py) | What do the convex-hull, planar-trimming, and corner-removal candidate regions look like when they grow, how do their scores rank designs, and does the trimming order change the region? | short |
| [partial_commonality_score.py](partial_commonality_score.py) | How does the cumulative score rank component designs that one, two, or three product variants share? | short |
| [trimming_method_schematics.py](trimming_method_schematics.py) | What does each trimming method remove from the domain in one, two, and three dimensions? | short |
| [trimming_slack.py](trimming_slack.py) | How far does the trimming slack move a planar or a corner cut boundary from the rejected design toward the accepted designs? | short |
| [product_family_scaling.py](product_family_scaling.py) | How fast does the number of assignment schemes of a product family grow, with and without a feasibility restriction? | short |
| [uav_compensation_benchmark.py](uav_compensation_benchmark.py) | Which start-reuse policy of the compensation search finds valid quadrotor designs with the fewest model evaluations? | long |
| [product_family_ellipses.py](product_family_ellipses.py) | Which products should share a component design, and do the heuristic, exhaustive, and genetic searches agree? | short |

Each script is standalone. From `designoptpy`, after [environment setup](../../README.md#installation-and-availability), run for example:

```shell
uv run python examples/research_studies/compensation_evaluation_order.py
```

Each script follows the [run-folder conventions](../README.md#what-a-run-saves-and-shows) of the other examples.
A run prints its numbers, saves `Console Output.txt`, its Portable Network Graphics (PNG) figures, and `Results.json`
(the settings and the printed values) in a new `RESULTS/<script stem>/<timestamp>` folder, and then shows the figures.
The section of each script lists its saved files.
These scripts are figure-heavy: each one draws all its figures, shows them together, and closes all of them when you close the windows.
`--no-save` writes no file, and `--no-show` opens no window.
From Python, call `run()` with `results_folder=None` and `show_figures=False` and inspect the returned record.
`keep_figures=True` keeps the figures open after `run()` returns.

The input data of the studies reside below [data](data/README.md), one subfolder per topic.

## compensation_evaluation_order.py

[compensation_evaluation_order.py](compensation_evaluation_order.py) answers: in which order does a solution-compensation evaluator visit
the A-space designs of a batch, and which evaluated design gives the next design its warm start?

- Model: 20 uniform designs in the unit square, ordered by `sort_min_distance` with one start, as the evaluator orders them by default.
  The first 11 visited designs are evaluated, with validity labels assigned by hand.
- Prints: one line per visit position (row, segment length, status), the next design, and its nearest eligible evaluated design.
- Saves: `evaluation_order.png` (the path of the evaluated designs, the three design classes, the visit positions, and the warm-start link)
  and `Results.json`.
- Main keywords: `include_invalid_in_closest` (also admit bad or physically infeasible designs as warm starts), `evaluated_validity`, and `rng`.
- Run time: short.

## component_ball_volume_fraction.py

[component_ball_volume_fraction.py](component_ball_volume_fraction.py) answers: how much of a round complete solution space can
a component solution space keep, and how does that fraction fall with the dimension and the number of components?

- Model: the complete solution space is a ball in `d` dimensions; `c` components of equal dimension `d / c` are balls of radius `R / sqrt(c)`,
  whose product lies inside the ball. The fraction `f(d, c) = V_k(1)^c * c^(-d/2) / V_d(1)` does not depend on `R`.
  The box (`c = d`) keeps the least. The functions `unit_ball_log_volume`, `component_volume_fraction`, and `volume_fraction_table`
  evaluate the volumes in log space.
- Prints: one line per dimension with the number of admissible component counts, the two-component fraction, the box fraction,
  and the ratio of the ball to the box.
- Saves: `volume_fraction.png` (the fraction of each component count over the dimension), `volume_ratio_to_box.png`
  (the same volumes divided by the box volume), and `Results.json`.
- Main keyword: `maximum_dimension` (default 36, at most 981, where the box fraction is still a normal float).
- Run time: short.

## growth_rate_update_factors.py

[growth_rate_update_factors.py](growth_rate_update_factors.py) answers: by which factor does each adaptive growth policy
change the growth rate, as a function of the observed purity?

- Model: the library policies `growth_rate_adaptation_linear` (`p / t`), `growth_rate_adaptation_volume`
  (`((1 - t) p / ((1 - p) t))^(1/e)`), and `growth_rate_adaptation_volume_conservative` (`((1 - t) / (1 - p))^(1/e)`),
  evaluated over the purity `p` in `[0, 1)` for the target `t = 0.7` and the growth exponents `e = 1, 3, 9`.
  The figures do not show the clips of the purity, the factor, and the rate that the optimizer applies.
- Prints: the factors of every policy and exponent at the purities 0.1, 0.5, `t`, and 0.9.
- Saves: `growth_factor_volume_versus_linear.png`, `growth_factor_all_policies.png`, and `Results.json`.
- Main keywords: `target_purity`, `growth_exponents`, and `number_points`.
- Run time: short.
- See also [growth_and_measure_alternatives.py](../simple_examples/growth_and_measure_alternatives.py): the policies inside complete
  box searches, where the clips apply.

## candidate_space_geometry.py

[candidate_space_geometry.py](candidate_space_geometry.py) answers: what do the convex-hull, planar-trimming, and corner-removal
candidate regions look like when they grow, how do their scores rank designs, and does the trimming order change the region?

- Model: a hull of the first 8 of 20 uniform designs on the domain `[-1, 2]^2` and its growth (`hull_expansion_vectors` reproduces
  the expansion rule for drawing); a planar region trimmed by the designs outside the hull; a corner-removal region trimmed by five
  rejected designs of [30 fixed designs](data/candidate_space_geometry/README.md) and its growth; and two hull regions of the unit square
  trimmed by the same 13 rejected designs in two orders (`trim_hull_in_order`). The planar and corner regions use `trimming_slack=0.5`.
- Prints: the hull membership, vertices, and expansion lengths; the planar cuts; each corner cut with its anchor and direction and the
  good designs that the cuts remove; the anchor displacements of corner growth; and the good designs that each trimming order keeps.
- Saves: `hull_membership.png`, `hull_growth.png`, `hull_score.png`, `planar_score.png`, `corner_removal.png`, `corner_growth.png`,
  `corner_score.png`, `trimming_order.png`, and `Results.json`.
- Main keywords: `hull_growth_rate`, `corner_growth_rate` (at 0.5, growth drops two of the five corner cuts, and the run says so),
  `trimming_slack`, `grid_points` (score grids of 1000 by 1000 points), and `rng`.
  `FAST_FIRST_RUN` uses 201 by 201 points: `--fast-first-run`.
- Run time: short, the longest of the six scripts that draw one SSO mechanic each; the fast first run takes about half as long.
- See also [candidate_region_growth_and_update.py](../simple_examples/candidate_region_growth_and_update.py): planar and hull regions
  that fit, grow, and update inside a search loop.

## partial_commonality_score.py

[partial_commonality_score.py](partial_commonality_score.py) answers: how does the cumulative score rank component designs
that one, two, or three product variants share?

- Model: three product variants whose component regions are circles of radius 0.3 in the unit square (`circle_score`, `variant_regions`).
  `component_cumulative_score` with `use_variant_score=True` aggregates the region scores of the first `k` variants;
  membership fixes its sign, so the score is at most zero exactly where every variant of the pattern accepts the design.
- Prints: for each `k`, the minimum score with its location and the fraction of grid points with a score of at most zero.
- Saves: `variant_regions.png` (the three circles), `partial_commonality_score_1.png` to `partial_commonality_score_3.png`
  (the score contours of the first `k` variants), and `Results.json`.
  `candidate_space_geometry.py` draws the score fields of single hull, planar, and corner regions.
- Main keyword: `grid_points` (default 500 per axis).
- Run time: short.

## trimming_method_schematics.py

[trimming_method_schematics.py](trimming_method_schematics.py) answers: what does each trimming method remove from the domain
in one, two, and three dimensions?

- Model: the unit domain with the rejected design at `0.3` in every coordinate. Planar trimming keeps the half-space that the normal
  points to (`split_box_by_plane` computes both parts exactly); corner removal removes one of the `2^d` corner boxes from the anchor
  (`corner_box`); bounded hole removal removes a box of half-size 0.1 around the design. Bounded hole removal is shown as a concept
  for comparison; DesignOptPy has no hole-removal trimming method. The preferential-direction diagrams draw the cut that the library
  makes for one rejected design among good designs, at `trimming_slack=0.5` (`draw_planar_cut_diagram`).
- Prints: for each dimension of the preferential diagrams, the target row, the cut anchor, the unit normal, and the removed rows.
- Saves: `planar_1d.png`, `planar_2d.png`, `planar_3d.png`, `planar_preferential_1d.png`, `planar_preferential_2d.png`,
  `planar_preferential_3d.png`, `corner_1d.png`, `corner_2d.png`, `corner_3d_separate.png`, `corner_3d_overlay.png`,
  `hole_1d.png`, `hole_2d.png`, `hole_3d.png`, and `Results.json`.
- Main keywords: `trimming_slack` (in `[0, 1)`: at slack 1 the inclusive plane keeps the target, so no cut exists) and `rng`.
- Run time: short.
- See also [trimming_proposals.py](../simple_examples/trimming_proposals.py): the trimming proposals of one target among padding
  designs at one slack.

## trimming_slack.py

[trimming_slack.py](trimming_slack.py) answers: how far does the trimming slack move a planar or a corner cut boundary
from the rejected design toward the accepted designs?

- Model: one rejected design and five accepted designs in the unit square; `planar_trimming_candidates` (normal toward the centroid
  of the accepted designs) and `corner_removal_candidates` (the corner away from the accepted designs) make one cut per slack.
  The anchor moves by `(1 - s)` times the allowed gap: slack 1 leaves the boundary at the rejected design, which the inclusive plane
  and the open corner keep, and slack 0 moves it until it touches the nearest accepted design.
  100 Latin hypercube padding designs count the removed area of each boundary.
- Prints: for each slack and cut kind, the anchor, whether the cut removes the rejected design, and the removed padding designs.
- Saves: `planar_slack.png`, `corner_slack.png`, and `Results.json`.
- Main keywords: `slack_values` (default 1, 0.5, 0), `n_padding`, and `rng`.
- Run time: short.
- See also [trimming_proposals.py](../simple_examples/trimming_proposals.py): the trimming proposals of one target among padding
  designs at one slack.

## Product-family assignment scaling

`product_family_scaling.py` counts the assignment schemes of a product family with 1 to `maximum_variants` product variants.
An assignment scheme puts each variant into one sharing group; the variants of one group share one component value.
A scheme is a set partition, so the variants have `B(n)` schemes, the Bell number.
A commonality pattern is one group of variants that may share a value.
The study labels every nonempty pattern valid or invalid at random (`random_valid_commonality_patterns`) and counts the restricted schemes, whose groups are all valid patterns.

- Model: one random validity model. Smaller patterns are labeled first, and a pattern that contains a failed pattern fails without a draw,
  because a group that cannot share a value cannot be part of a larger sharing group.
  The accepted fraction is therefore below `validity_probability`.
- Steps: for each `n`, the Bell number, the bytes of a dense matrix of all schemes (`8 * n * B(n)`), and the `2**n - 1` patterns;
  then, unless a limit skips `n`, the labels and the restricted count of each run.
- Prints: one table row per `n` with the counts and the status (`enumerated` or the limit that skipped it).
- Saves: `Console Output.txt`, `assignment_scaling.png` (both counts on a logarithmic axis), and `Results.json`,
  replaced after each enumerated `n`.
- Main keywords: `maximum_variants` (6), `n_runs` (1), `validity_probability` (0.5), `maximum_assignments` (5000), `maximum_patterns` (10000),
  and `rng` (7).
- Limit: the validity model is random, not a physical feasibility check.

## Compensation policies on the cinematic quadrotor

`uav_compensation_benchmark.py` applies the three start-reuse policies of the compensation study
([simple_examples/benchmarking_solution_compensation_spaces.py](../simple_examples/benchmarking_solution_compensation_spaces.py))
to one physical problem: the 13-variable cinematic quadrotor of `application_examples/uav_seed_search.py`.
The A-space holds the motor, frame, electronic speed controller (ESC), and battery variables (columns 0 to 9), which stay fixed.
The B-space holds the propeller variables (columns 10 to 12), which the search changes.
A valid design is good and physically feasible.

- Shared stages: the initialization minimizes the performance score from the stored start over the whole design space;
  the center check evaluates the center of the sampling box; the preparation solves from Latin hypercube starts in the sampling box
  and keeps the valid results. The stage ledger counts their model rows apart from the policy rows.
- Policy start: the center of the sampling box when it is valid, else the optimized initialization design, projected onto the sampling box,
  which bounds every search. With the bundled data the center is not valid, so the default run starts from the projected optimized design.
- Policies: Old (no reuse, prepared B-space starts, stops at the first valid iterate), ModeA (reuses the nearest stored valid design),
  and ModeB (reuses every stored design, at most three refinements). All three use the default score.
- Runs: Latin hypercube A-space designs, an independent witness search of each one, and the three policies on the same designs.
  A witness proves that a valid design exists; a failed search proves nothing.
- Prints: the witness budget, the stage ledger, one line per run, and the summary table of the compensation study.
- Saves: `Console Output.txt`, `Cinematic-ModelEvaluations.png` and `.pdf`, and `Results.json` with the problem (and its catalogue facets),
  the solver budgets, the shared work, and every run; the file is replaced after each finished run.
- Main keywords: `n_runs` (1), `n_points_per_run` (5), `n_witness_samples` (1000), `seed` (13), the solver limits of each stage
  (1000 iterations and 3000 evaluations), `n_preparation_starts` (130), `policy_maximum_optimizations` (`(None, None, 3)`), and
  `feasibility_data_folder` (a folder with the five `<component>_facets.csv` catalogue files).
- Fast first run: `run(**FAST_FIRST_RUN)` or the script option `--fast-first-run` runs one A-space design with small solver limits.

## Product family with ellipse solution spaces

Question: which products should share a component design, and do the heuristic, exhaustive, and genetic searches agree?

Model:

- Four products use one component with two design variables in the design space `[0, 1]^2`.
  The component solution space of each product is the inside of a rotated ellipse.
  Its sampling box is the tight axis-aligned bounding box of the ellipse, clipped to the design space (`ellipse_sampling_box`).
- An assignment gives each product a group label. The products of one group share one component design, a component variant.
- The family cost is `0.1` per component variant plus, for each group, the size `||x_g|| / sqrt(2)` of its design times the number of its products.
  Fewer variants save overhead, but a shared design must lie in every member ellipse, so it can be larger.
- Every cost solve runs SciPy SLSQP with a constraint back-off: the solver satisfies `c(x) + 1e-4 <= 0` instead of `c(x) <= 0`.
  The exact membership check of the family workflows would otherwise reject the boundary optima and keep the start designs.
  The workflow still verifies the original problem. Tradeoff: an accepted design costs slightly more than a boundary design.

What it prints: the ellipses with their sampling boxes, then the result of each method.
The clique heuristic covers the products with few groups and optimizes that one assignment.
When the clique search finds no witnessed group for a product and the witness search of the product alone also misses, no assignment covers every product:
the heuristic names that product as unresolved, runs no cost solve, and the other methods still run.
The exhaustive search validates every sharing pattern (witnessed, certified infeasible, or unresolved) and optimizes every assignment of witnessed groups.
The genetic algorithm runs five independent searches of the assignments.
Each cost line says whether the solver design passed the verification or the start design was kept, with the rejection reason.
A summary and the limits of the results end the run.
With the defaults, the cheapest assignment uses more component variants than the heuristic minimum:
the heuristic finds 2 variants at a cost of about 2.034, and the exhaustive best has 3 variants at about 1.951.
A search miss (an unresolved pattern) proves nothing, and no cost solve certifies a global optimum.

Saved files: `ellipse_regions.png` (the ellipses and their sampling boxes), `family_designs.png` (the group designs that each method selected),
`exhaustive_costs.png` (the cost of each enumerated assignment against its number of component variants, with the heuristic and the genetic runs),
`Results.json`, and `Console Output.txt`.
The study rewrites `Results.json` after each method with `results["complete"]` false and a last time with `results["complete"]` true.

Run time: short (see [Relative run times](../README.md#relative-run-times)).

Main keywords of `run()`: `run_heuristic`, `run_exhaustive`, `run_metaheuristic`, `number_runs`, `solver_iterations`, `constraint_backoff`,
and `maximum_assignments`. The exhaustive search refuses more than `maximum_assignments` assignments or sharing patterns before any work.
