# Research studies

The scripts in this folder are research studies.
Each one asks one research question, runs a complete study, and records its numbers in `Results.json`.
They follow the conventions of the other example folders:
an entry function `run()` with keyword-only inputs, a run folder `RESULTS/<script stem>/<timestamp>` below the current folder,
`--no-save` and `--no-show` script options, and figures shown after the run folder closes.
Read [Learn DesignOptPy through examples](../README.md) first for these conventions.

| Script | Question | Run time |
| --- | --- | --- |
| [product_family_scaling.py](product_family_scaling.py) | How fast does the number of assignment schemes of a product family grow, with and without a feasibility restriction? | short |
| [uav_compensation_benchmark.py](uav_compensation_benchmark.py) | Which start-reuse policy of the compensation search finds valid quadrotor designs with the fewest model evaluations? | long |

Run a study from the `designoptpy` folder, for example:

```bash
uv run python examples/research_studies/product_family_scaling.py
```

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
