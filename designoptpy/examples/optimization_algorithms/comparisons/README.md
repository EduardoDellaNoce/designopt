# Compare optimization methods

[Optimization algorithms](../README.md) · [Run a script](../../README.md#run-a-script)

Start with [tutorial 06](../../tutorials/tutorial_06_point_optimization.py) to call one solver.
Follow [steepest descent](../tier_01_first_steps/steepest_descent.py) to trace a single step.

## Choose a method for a problem

| Script | What it shows |
| --- | --- |
| [point_optimization.py](point_optimization.py) | How to run one solver, combine two solvers and search over integer and continuous variables. |
| [point_gradient_search.py](point_gradient_search.py) | Steepest descent, conjugate gradient, quasi-Newton, and modified Newton in the narrow Rosenbrock valley. |
| [point_constrained_search.py](point_constrained_search.py) | How five methods approach the same active constraint in the Rosenbrock valley. |
| [point_population_search.py](point_population_search.py) | The genetic algorithm, differential evolution, and particle swarm on the four minima of the Himmelblau function. |
| [programming_solver_demos.py](programming_solver_demos.py) | How solver results compare with hand calculations for linear, quadratic and nonlinear programs. |

## Inspect the decisions

| Script | What it shows |
| --- | --- |
| [inspect_optimization_decisions.py](inspect_optimization_decisions.py) | How nine methods choose steps, update models and select designs. |
| [point_progress_views.py](point_progress_views.py) | Replays of a gradient search, its line search, and a constrained search. |
| [population_progress_views.py](population_progress_views.py) | How each population method builds its next population, stage by stage. |

[Shared checks and figures](_point_lessons.py) support the comparison scripts.
For a physical problem, [compare two objectives on crash forces](../../application_examples/crash_point_optimization.py).
