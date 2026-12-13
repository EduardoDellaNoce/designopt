# DesignOpt

DesignOpt is a library for engineering design optimization, in Python and in Rust.
It does two things that general-purpose optimizers do not:

- It shows how each optimization algorithm reaches its answer, step by step.
- It finds **solution spaces**: ranges of good designs instead of one optimum without margin.

## See inside every optimizer

SciPy and NumPy give you an answer. DesignOpt gives you the answer and how the algorithm got there.
Each solver can record its iterations, decisions, evaluation counts, and timings.
Plot functions turn these records into figures and animations of each algorithm stage.
Use DesignOpt to learn an algorithm, to debug a difficult problem, or to explain a result to somebody else.
For raw speed on a well-understood problem, SciPy remains a good choice.
DesignOptPy even includes SciPy adapters, so you can compare both on the same problem.

![Differential evolution: donor selection, donor vectors, recombination, and survivor selection](designoptpy/media/differential_evolution.gif)

The animation above comes from these lines of DesignOptPy:

```python
from designoptpy.point import Bounds, DifferentialEvolutionOptions, OptimizationProblem, solve
from designoptpy.point.plotting import plot_population_progress

def himmelblau(x):
    return (x[:, 0] ** 2 + x[:, 1] - 11) ** 2 + (x[:, 0] + x[:, 1] ** 2 - 7) ** 2

problem = OptimizationProblem(objective=himmelblau, initial_design=[[0.0, 0.0]], bounds=Bounds([-5, -5], [5, 5]))
result = solve(problem, "differential-evolution", options=DifferentialEvolutionOptions(rng=3))
plot_population_progress(result, stage="differential_evolution", animate=True).save("evolution.gif")
```

Gradient methods show their gradients, search directions, and accepted steps in the same way:

![Quasi-Newton search on the Rosenbrock valley](designoptpy/media/quasi_newton.gif)

## Solution spaces instead of one optimum

An optimum often sits on a requirement boundary, so it has no margin.
A small change in any variable, from a tolerance or a late design change, can make it a bad design.
In robust design terms, the point optimum is not robust to variation.
A solution space is a set of designs that all meet the requirements.
A box-shaped solution space gives each variable its own independent range:

![A point optimum on the requirement boundary, without margin, and a solution box inside the good designs](designoptpy/media/point_versus_solution_space.png)

This range has two practical results:

- **Design freedom.** Any value inside the range is good, so later decisions and tolerances have room.
- **Parallel work.** Each team or supplier receives its own ranges and can work without waiting for the others.

Solution-compensation spaces extend this idea.
Early decisions (the A-space) get ranges that later decisions (the B-space) can still compensate.

## Product families without a combinatorial explosion

A product family shares components between its product variants.
Each component can be shared in any partition of the variants.
There are B(n_p) such partitions, where B is the Bell number and n_p is the number of variants.
A point-based method must choose the partitions of all n_c components together: B(n_p)^n_c commonality patterns.
Solution spaces decouple the components, so each component is decided alone: n_c · B(n_p) patterns.
With 4 variants and 5 components, this is 75 patterns instead of 759,375.
When B(n_p) itself is too large, heuristic and metaheuristic searches handle each component.

## Two implementations

| | [DesignOptPy](designoptpy/README.md) | [DesignOptRs](designoptrs/README.md) |
| --- | --- | --- |
| Language | Python 3.12 to 3.14 | Rust, with Python, Julia, and C++17 interfaces |
| Best for | Learning, research, figures, and Box X-Ray, an interactive view of a design box | Native speed and use from other languages |
| Install | `pip install designoptpy` | `pip install designoptrs`, or the Rust crates |

`pip install designopt` installs both Python distributions.
DesignOptPy is the reference implementation. DesignOptRs takes over its confirmed behavior.
Where both support a feature, they use the same option and status names.
They read the same solution space batch tables and Box X-Ray workbooks.
Their random number generators differ, so seeded stochastic runs give different samples.

Start with the [DesignOptPy examples](designoptpy/examples/README.md) or the [DesignOptRs examples](designoptrs/examples/README.md).

## Contributing and license

Read [AGENTS.md](AGENTS.md) for the shared rules, then the CONTRIBUTING guide of
[DesignOptPy](designoptpy/CONTRIBUTING.md) or [DesignOptRs](designoptrs/CONTRIBUTING.md).
Community expectations are in [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Run these optional helpers from the repository root with Python 3.11 or later.

- `python tools/review_changelog.py main` compares tracked work with the common ancestor of `main` and `HEAD`.
  Replace `main` with the review base. The [reminder](tools/review_changelog.py) uses product paths as a signal.
  It prints a message for each affected product without a new bullet under `## Unreleased`.
  Reviewers decide which changes affect users. Only this helper needs Git.
- `python tools/new_report.py solver-review` [reserves a numbered folder](tools/new_report.py) in `.agent-docs`
  and prints its path. Write the HTML report there.

Run `python -m unittest discover -s tools/tests` from the repository root to test both helpers.

DesignOpt is licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
It started as an independent reimplementation of the algorithms of the
[LPL Optimization Toolbox](https://gitlab.lrz.de/lpl-tum-open/lpl-optimization-toolbox/lpl-optimization-toolbox);
[third-party-notices/](third-party-notices/README.md) records this origin.
