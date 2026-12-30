# Research studies and benchmarks

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Solution spaces](../solution_spaces/README.md) · [Physical applications](../application_examples/README.md)

Choose a [mechanism](#mechanisms), a [complete study](#studies) or a [benchmark](#benchmarks).
[Run a script](../README.md#run-a-script) from `designoptpy`. Each module explains its question, method and limits.

## Mechanisms

| Script | Question |
| --- | --- |
| [compensation_evaluation_order.py](compensation_evaluation_order.py) | In which order does a solution-compensation evaluator visit the A-space designs of a batch, and which evaluated design gives the next one its warm start? |
| [growth_rate_update_factors.py](growth_rate_update_factors.py) | By which factor does each adaptive growth policy change the growth rate, as a function of the observed purity? |
| [candidate_space_geometry.py](candidate_space_geometry.py) | How do convex-hull, planar-trimming, and corner-removal regions grow, how do their scores rank designs, and does the trimming order change the region? |
| [partial_commonality_score.py](partial_commonality_score.py) | How does the cumulative score rank component designs that one, two, or three product variants share? |
| [trimming_method_schematics.py](trimming_method_schematics.py) | What does each trimming method remove from the domain in one, two, and three dimensions? |
| [trimming_slack.py](trimming_slack.py) | How far does the trimming slack move a planar or a corner cut from the rejected design toward the accepted designs? |

Related lessons that run inside complete searches: [growth_and_measure_alternatives.py](../solution_spaces/growth_and_measure_alternatives.py),
[candidate_region_growth_and_update.py](../solution_spaces/candidate_region_growth_and_update.py), and
[trimming_proposals.py](../solution_spaces/trimming_proposals.py).

## Studies

| Script | Question |
| --- | --- |
| [component_ball_volume_fraction.py](component_ball_volume_fraction.py) | How much of a round solution space can a component solution space keep, and how fast does that fraction fall with the dimension? |
| [product_family_scaling.py](product_family_scaling.py) | How fast does the number of assignment schemes of a product family grow, with and without a feasibility restriction? |
| [product_family_ellipses.py](product_family_ellipses.py) | Which products should share a component design, and do the heuristic, exhaustive, and genetic searches agree? |

The [study inputs](data/README.md) include the fixed designs for candidate regions.

## Benchmarks

Start with `--fast-first-run`. Smaller budgets can change solution quality.

| Script | Question |
| --- | --- |
| [visualize_benchmark_functions.py](visualize_benchmark_functions.py) | Which features of the test function can make a search difficult? |
| [benchmarking_solution_compensation_spaces.py](benchmarking_solution_compensation_spaces.py) | How often does each start policy miss a valid design that an independent search finds? See [tutorial 05](../tutorials/tutorial_05_compensation.py). |
| [uav_compensation_benchmark.py](uav_compensation_benchmark.py) | Which policy needs the fewest model evaluations on the [quadrotor problem](../application_examples/uav_seed_search.py)? |
| [benchmarking_surrogate.py](benchmarking_surrogate.py) | How do random sampling and three active learning methods compare at the same evaluation budget? See [tutorial 03](../tutorials/tutorial_03_surrogate_model.py). |

[Random streams](_benchmark_streams.py) separate the draws for each benchmark, run and purpose.
[Surrogate figures](_benchmarking_surrogate_figures.py) redraw saved results without training.
