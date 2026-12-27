# Optimization algorithms

Start with one question. If the slope tells you which way to move, why does it take so many steps to reach the bottom?

Run a lesson from `designoptpy`. Each file defines its own problem and runs independently.

```shell
uv run python examples/optimization_algorithms/tier_01_first_steps/steepest_descent.py
```

## Tier 01 · First steps

[Steepest descent](tier_01_first_steps/steepest_descent.py) follows the negative gradient.
Look at the first turn in `progress.png`. Then open `line_search.png` to see why the solver stopped there.
Explore [five line searches](line_searches/README.md) to see how each chooses a step along this same direction.

## Tier 02 · Gradient methods

Each method starts at the same place on the same bowl. Predict the second move before running the script.

| Lesson | Question to investigate |
| --- | --- |
| [Conjugate gradient](tier_02_gradient_methods/conjugate_gradient.py) | How does the previous direction change the second move? |
| [Modified Newton](tier_02_gradient_methods/modified_newton.py) | Why does one step solve the bowl? What changes when the valley bends? |
| [Quasi-Newton](tier_02_gradient_methods/quasi_newton.py) | What can two gradients tell us about the curvature between them? |

The Newton and quasi-Newton figures follow the complete run in the Rosenbrock valley.
In `directions.png`, the upper panel shows the last step. The lower panel shows the path.
In `gradient_norm.png`, compare the gradient at each step start with the accepted step length.

## Tier 03 · Searching without derivatives

| Lesson | Question to investigate |
| --- | --- |
| [Pattern search](tier_03_direct_search/pattern_search.py) | Which neighbor wins the first poll? |
| [Nelder–Mead](tier_03_direct_search/nelder_mead.py) | When is it worth going beyond a reflection? |
| [Powell conjugate directions](tier_03_direct_search/powell_conjugate_directions.py) | How does a sweep give Powell a better direction? Revisit [Brent](line_searches/brent.py) for the step length. |
| [Subplex](tier_03_direct_search/subplex.py) | How does the last displacement reorder the variables? |

## Tier 04 · Controlling the step

| Lesson | Question to investigate |
| --- | --- |
| [Limited-memory BFGS](tier_04_step_control/limited_memory_bfgs.py) | What can one saved step tell us about the next direction? |
| [Truncated Newton](tier_04_step_control/truncated_newton.py) | What does negative curvature do to the inner solve? |
| [Steihaug trust region](tier_04_step_control/trust_region.py) | How does the ratio of actual to predicted decrease change the radius? |
| [Dogleg](tier_04_step_control/trust_region_dogleg.py) | Where does the path to the Newton step meet the boundary? |
| [Symmetric rank-one update](tier_04_step_control/trust_region_sr1.py) | What can a rejected trial teach a symmetric rank-one update? |
| [Lanczos](tier_04_step_control/trust_region_lanczos.py) | What curvature can a reduced model miss? |

## Experiment

Open a Python prompt in `designoptpy`. Check the first two designs without drawing any figures.

```python
from examples.optimization_algorithms.tier_01_first_steps import steepest_descent

result = steepest_descent.solve()
for step in result.history[:2]:
    print(step.point, step.objective_value)
```

[Compare all four methods on Rosenbrock](../simple_examples/point_gradient_search.py) or
[choose how to save and display results](../README.md#run-a-script).
