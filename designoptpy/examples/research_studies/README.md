# Research studies: illustrations and scaling studies of the method

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Simple examples](../simple_examples/README.md) · [Physical applications](../application_examples/README.md)

These scripts study the method itself, not a design problem.
Each script draws figures of one Solution Space Optimization (SSO) mechanic: the visit order of a solution-compensation evaluator,
the growth-rate update, the geometry of candidate regions and their scores, the trimming methods, and the trimming slack.
One script is a scaling study: how much of a round solution space a product of component regions can keep.
They serve research and teaching. Read tutorials 02, 05, and 09 first.

Each script is standalone. From `designoptpy`, after [environment setup](../../README.md#installation-and-availability), run for example:

```shell
uv run python examples/research_studies/compensation_evaluation_order.py
```

Each script follows the [run-folder conventions](../README.md#what-a-run-saves-and-shows) of the other examples.
A run prints its numbers, saves `Console Output.txt`, its Portable Network Graphics (PNG) figures, and `Results.json`
(the settings and the printed values) in a new `RESULTS/<script stem>/<timestamp>` folder, and then shows the figures.
These scripts are figure-heavy: each one draws all its figures, shows them together, and closes all of them when you close the windows.
`--no-save` writes no file, and `--no-show` opens no window.
From Python, call `run()` with `results_folder=None` and `show_figures=False` and inspect the returned record.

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
