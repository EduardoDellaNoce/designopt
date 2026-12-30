# DesignOptRs lessons for Python

[Install designoptrs](../README.md#install). Run the first lesson from the repository root.

```shell
python designoptrs/python/examples/start/box_and_deficits.py
```

Each script imports the installed package. The source checkout supplies the examples.
For interactive work, start Python in `designoptrs/python/examples`.

```python
from start.box_in_disk import run

result = run()
print(result["candidate_box"].lower, result["termination_reason"])
```

Start with the three lessons below. Continue with the bold links for the core course, or choose any question.
Each lesson runs independently. Change one input and check the result again.

## Start here

| Lesson | Question |
| --- | --- |
| **[box_and_deficits.py](start/box_and_deficits.py)** | Which sample rows meet the performance and physical feasibility requirements? |
| **[box_in_disk.py](start/box_in_disk.py)** | Can a sample miss a bad corner of a solution box? |
| **[lbfgs_rosenbrock.py](start/lbfgs_rosenbrock.py)** | How can I distinguish convergence from an early stop? |

## Point optimization

| Lesson | Question |
| --- | --- |
| **[constrained_design.py](point/constrained_design.py)** | How does an active constraint move the minimum? |
| **[integer_population.py](point/integer_population.py)** | How can I search without gradients and keep one variable integer? |
| **[pareto_tradeoffs.py](point/pareto_tradeoffs.py)** | Which designs offer different tradeoffs between two objectives? |
| [robust_fit.py](point/robust_fit.py) | How much can an outlier change a fitted line? |
| [quadratic_program.py](point/quadratic_program.py) | How do I express a quadratic objective as a matrix and check the solution? |
| [bayesian_search.py](point/bayesian_search.py) | How do I spend a small budget of expensive evaluations? |

## Solution spaces and product families

| Lesson | Question |
| --- | --- |
| **[component_regions.py](solution_spaces/component_regions.py)** | How can I give coupled variables a common region? |
| **[compensation.py](solution_spaces/compensation.py)** | Which B-space choice can compensate for an A-space decision? |
| **[product_family.py](solution_spaces/product_family.py)** | When can products share a component design? |
| [requirement_spaces.py](solution_spaces/requirement_spaces.py) | Which designs count toward purity under each requirement-space rule? |
| [paired_batches.py](solution_spaces/paired_batches.py) | How can I compare two settings across independent seeds? |

## Surrogate models

| Lesson | Question |
| --- | --- |
| **[gaussian_process.py](surrogate_models/gaussian_process.py)** | How well does the model predict a response it did not see during training? |
| **[active_classification.py](surrogate_models/active_classification.py)** | Where should I add samples to learn a boundary? |
| [multi_fidelity.py](surrogate_models/multi_fidelity.py) | Which predictions need a more accurate model? |

## Engineering models

| Lesson | Question |
| --- | --- |
| **[two_bar_truss.py](engineering/two_bar_truss.py)** | Do the computed bar forces agree with static equilibrium? |
| [oscillator.py](engineering/oscillator.py) | How close is the numerical response to the exact motion? |

## Files and figures

| Lesson | Question |
| --- | --- |
| [archive_table.py](output/archive_table.py) | Can I recover the same data from a table and an archive? |
| [history_plot.py](output/history_plot.py) | How can I plot the retained results of a run? |
| [xray_projection.py](output/xray_projection.py) | Which designs does a Box X-Ray projection show? |

The [Rust algorithm lessons](../../examples/optimization_algorithms.md) trace individual solver decisions.
