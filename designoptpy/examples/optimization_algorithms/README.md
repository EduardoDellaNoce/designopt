# Optimization algorithms

Start with one question. If the slope tells you which way to move, why does it take so many steps to reach the bottom?

Run a lesson from `designoptpy`. Each file defines its own problem and runs independently.

```shell
uv run python examples/optimization_algorithms/tier_01_first_steps/steepest_descent.py
```

## Tier 01 · First steps

[Steepest descent](tier_01_first_steps/steepest_descent.py) follows the negative gradient.
Look at the first turn in `progress.png`. Then open `line_search.png` to see why the solver stopped there.
The [line search guide](../../packages/designoptpy-point/src/designoptpy/point/line_search.py) explains how the step length is chosen.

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
