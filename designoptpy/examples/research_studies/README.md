# Research studies: illustrations and studies of the method

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Simple examples](../simple_examples/README.md) · [Physical applications](../application_examples/README.md)

These scripts serve research and teaching. Some draw one mechanism of a solution space search, so you can see what it does.
Others answer one research question with a complete study that records its numbers in `Results.json`.
Each script states its model, its question, and its limits in its module docstring, and the docstring of `run()` lists its keywords.
How to run a script, and what a run saves, is in the [examples README](../README.md#run-a-script).
Read tutorials 02, 05, and 09 first.

## Mechanisms

| Script | Question |
| --- | --- |
| [compensation_evaluation_order.py](compensation_evaluation_order.py) | In which order does a solution-compensation evaluator visit the A-space designs of a batch, and which evaluated design gives the next one its warm start? |
| [growth_rate_update_factors.py](growth_rate_update_factors.py) | By which factor does each adaptive growth policy change the growth rate, as a function of the observed purity? |
| [candidate_space_geometry.py](candidate_space_geometry.py) | How do convex-hull, planar-trimming, and corner-removal regions grow, how do their scores rank designs, and does the trimming order change the region? |
| [partial_commonality_score.py](partial_commonality_score.py) | How does the cumulative score rank component designs that one, two, or three product variants share? |
| [trimming_method_schematics.py](trimming_method_schematics.py) | What does each trimming method remove from the domain in one, two, and three dimensions? |
| [trimming_slack.py](trimming_slack.py) | How far does the trimming slack move a planar or a corner cut from the rejected design toward the accepted designs? |

Related lessons that run inside complete searches: [growth_and_measure_alternatives.py](../simple_examples/growth_and_measure_alternatives.py),
[candidate_region_growth_and_update.py](../simple_examples/candidate_region_growth_and_update.py), and
[trimming_proposals.py](../simple_examples/trimming_proposals.py).

## Studies

| Script | Question |
| --- | --- |
| [component_ball_volume_fraction.py](component_ball_volume_fraction.py) | How much of a round solution space can a component solution space keep, and how fast does that fraction fall with the dimension? |
| [product_family_scaling.py](product_family_scaling.py) | How fast does the number of assignment schemes of a product family grow, with and without a feasibility restriction? |
| [product_family_ellipses.py](product_family_ellipses.py) | Which products should share a component design, and do the heuristic, exhaustive, and genetic searches agree? |
| [uav_compensation_benchmark.py](uav_compensation_benchmark.py) | Which start-reuse policy of the compensation search finds valid quadrotor designs with the fewest model evaluations? |

`uav_compensation_benchmark.py` applies the policies of
[benchmarking_solution_compensation_spaces.py](../simple_examples/benchmarking_solution_compensation_spaces.py)
to the physical model of [uav_seed_search.py](../application_examples/uav_seed_search.py). It is the only long study here; use `--fast-first-run` first.

The input data of the studies is in [data](data/README.md), one subfolder per topic.
