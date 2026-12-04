# DesignOptPy tutorials

[All examples](../README.md) · [Mathematical examples](../simple_examples/README.md) ·
[Physical applications](../application_examples/README.md)

Ten short lessons teach the DesignOptPy workflow in order: a model predicts the outputs of a design,
requirements judge those outputs, and a search finds one design or a region of good designs.
Each lesson compares its result with an exact answer where one exists, so you can see whether the method worked.

Each lesson explains its theory in its module docstring. The docstring of its `run()` function states the call contract,
and `run()` returns a typed record for inspection. How to run a lesson, and what a run saves, is in the [examples README](../README.md#run-a-script).

## Learning sequence

Read tutorial 01, then tutorial 02. Then choose a lesson by topic; each one names its prerequisites.

| Lesson | What you learn | Read first |
| --- | --- | --- |
| [01: system mapping](tutorial_01_system_mapping.py) | Map design rows to outputs in one vectorized call, and turn outputs into deficits, good/bad labels, and scores. | none |
| [02: box solution space](tutorial_02_box_solution_space.py) | Grow and trim a box of good designs, and check it against the largest exact box and an independent sampled purity. | 01 |
| [03: surrogate model](tutorial_03_surrogate_model.py) | Learn a surrogate by active learning, refit it near the requirement limits, and measure its label errors. | 01, 02 |
| [04: multi-fidelity evaluation](tutorial_04_multi_fidelity.py) | Send only uncertain surrogate predictions to the true model, and count the true-model evaluations that this saves. | 01–03 |
| [05: compensation](tutorial_05_compensation.py) | Split the variables into an A-space and a B-space, and see why a late B-space choice widens the A-space box. | 02 |
| [06: point optimization](tutorial_06_point_optimization.py) | Minimize a distance and a performance score with a selectable solver, and check each candidate independently. | 01, 02 |
| [07: batch analysis](tutorial_07_batch_analysis.py) | Run a table of search options as one batch with common random numbers, and compare the cases. | 02 |
| [08: requirement spaces](tutorial_08_requirement_spaces.py) | Separate performance from physical feasibility with the four Omega rules, and compare the boxes. | 01 |
| [09: component solution space](tutorial_09_component_solution_space.py) | Give each variable group its own region, so that each team can design its part alone. | 02 |
| [10: independent replicates](tutorial_10_independent_replicates.py) | Repeat a paired comparison over seeds, and judge a difference by its standard error. | 07 |

Tutorials 04, 05, 08, 09, and 10 define `FAST_FIRST_RUN`. Tutorial 04 needs it most: its default training uses
one million candidates per acquisition. A saved default run of tutorial 07 draws 61 figures; `case_figures=False` skips most of them.

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/tutorials/tutorial_02_box_solution_space.py
uv run python examples/tutorials/tutorial_10_independent_replicates.py --fast-first-run
```

Change the lesson settings as keywords. The problem constants stay fixed, so the exact reference of each lesson remains valid:

```python
from designoptpy.sso import BoxSsoOptions
from examples.tutorials.tutorial_02_box_solution_space import run

short = BoxSsoOptions(
    number_samples=40,
    maximum_iterations=4,
    maximum_exploration_iterations=2,
    maximum_consolidation_iterations=2,
)
result = run(
    options=short, sphere_search_options=short, rng=7, results_folder=None, show_figures=False
)
print(result.disk.candidate_box, result.sphere.candidate_box)
```

Smaller search limits reduce work and can change solution quality.

## Starting recipes

[starting_recipes.py](starting_recipes.py) holds three bounded workflows to copy into your own work.
Each one checks its result with independent evidence.

| Recipe | Use it when | What it shows |
| --- | --- | --- |
| `run_point()` | You need one design that minimizes an objective. | A constrained solve with an iteration limit and a callback-row cap, rejected unless it succeeds and is feasible. |
| `run_region()` | You need a region that meets inclusive performance limits. | A box search checked with validation samples from a separate seed. |
| `run_budget_limited_point()` | You want to see a budget stop. | A one-row budget returns a feasible incumbent with the status `MAX_EVALUATIONS`; it is not an optimum. |

A direct run of the script calls `run_point()` and then `run_region()`. Import `run_budget_limited_point()` to call it.

## Tutorial data

The [data](data/README.md) folder holds the case table of tutorial 07 and states its units and provenance.
