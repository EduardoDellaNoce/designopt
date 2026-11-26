# Research studies: examine the methods themselves

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Mathematical examples](../simple_examples/README.md) · [Physical applications](../application_examples/README.md)

These scripts study the methods of DesignOptPy instead of one design problem.
They are research and teaching illustrations of solution space optimization (SSO) mechanics, scaling studies,
and comparisons of search methods on small constructed problems.
Each study states its question, its model, and the limits of what its results prove.

Each module has a callable `run()` entry point with inspectable return values.

- The default call runs the full study as designed.
- A script run and a plain `run()` call record the run in a new `RESULTS/<module>/<timestamp>/` folder below the current folder.
  The run first prints the path of this run folder.
  The run folder holds `Console Output.txt`, the figures as PNG files, and `Results.json`, the settings and numerical results in one strict JSON file
  (see [Run results files](../../packages/designoptpy-core/README.md#run-results-files)).
- The studies show their figures after the run folder closes. The run ends when you close the windows, and the study then closes its figures.
- `results_folder=None`, or the script option `--no-save`, writes no file.
- `show_figures=False`, or the script option `--no-show`, opens no window. The figures are still saved in the run folder.
- `keep_figures=True` keeps the figures open after `run()` returns.
- The [examples README](../README.md#what-a-run-saves-and-shows) describes these options in full.

| Study | Question | What to expect |
| --- | --- | --- |
| [product_family_ellipses.py](product_family_ellipses.py) | Which products should share a component design, and do the heuristic, exhaustive, and genetic searches agree? | The three assignments with verified costs, the sharing-pattern evidence, three figures, and `Results.json`. See [Product family with ellipse solution spaces](#product-family-with-ellipse-solution-spaces). |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/research_studies/product_family_ellipses.py
```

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
