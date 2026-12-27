# Line searches

[Steepest descent](../tier_01_first_steps/steepest_descent.py) picks a direction. How far should it go?
Each lesson traces one search along the same line. Then it runs steepest descent with that search until the solver stops.

| Lesson | Question |
| --- | --- |
| [Golden section](golden_section.py) | Which part of the interval can we discard? |
| [Brent](brent.py) | When can a parabola save evaluations? |
| [Armijo](armijo.py) | Why reject a step that lowers the cost? |
| [Moré and Thuente](more_thuente.py) | What does the slope tell us about the step? |
| [Hager and Zhang](hager_zhang.py) | What if rounding hides a decrease? |

Run a lesson from `designoptpy`.

```shell
uv run python examples/optimization_algorithms/line_searches/armijo.py
```

Compare the trial order in `trial_order.png` with the phases in `line_search.png`.
Find the first accepted design in `progress.png`. How does its position change the next direction?
The Wolfe lessons also show the acceptance limits in `wolfe.png`.

[All optimization lessons](../README.md) · [Run and save options](../../README.md#run-a-script)
