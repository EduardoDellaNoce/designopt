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

## Tier 05 · Fitting and solving equations

| Lesson | Question to investigate |
| --- | --- |
| [Nonnegative least squares](tier_05_fitting_and_equations/nonnegative_least_squares.py) | Which coefficient should enter the fit first? |
| [Bounded least squares](tier_05_fitting_and_equations/bounded_least_squares.py) | Why does limiting one coefficient change another? |
| [Gauss–Newton](tier_05_fitting_and_equations/gauss_newton.py) | Why shorten a step from a linearized fit? |
| [Levenberg–Marquardt](tier_05_fitting_and_equations/levenberg_marquardt.py) | How does damping reduce an overambitious step? |
| [Dogbox](tier_05_fitting_and_equations/dogbox.py) | What can move after a variable reaches its bound? |
| [Reflective trust region](tier_05_fitting_and_equations/trust_region_reflective.py) | When does reflection help the fit? |
| [Powell hybrid](tier_05_fitting_and_equations/powell_hybrid.py) | Does a stationary residual imply a root? |
| [Broyden](tier_05_fitting_and_equations/broyden.py) | Why do two updates predict different roots? |

## Tier 06 · Bounds and feasible directions

| Lesson | Question to investigate |
| --- | --- |
| [Spectral projected gradient](tier_06_feasible_directions/spectral_projected_gradient.py) | Why accept a temporary increase in cost? |
| [Gradient projection](tier_06_feasible_directions/gradient_projection.py) | Which constraint limits the step? |
| [Feasible directions](tier_06_feasible_directions/feasible_directions.py) | How can a constraint with slack influence the direction? |

## Tier 07 · Mathematical programs

| Lesson | Question to investigate |
| --- | --- |
| [Simplex](tier_07_mathematical_programs/simplex.py) | How does the dual simplex reassign hours after a bound changes? |
| [Active set](tier_07_mathematical_programs/active_set.py) | Which variables can still move after a step reaches a bound? |
| [Quadratic interior point](tier_07_mathematical_programs/quadratic_interior_point.py) | What does the corrector add to the first step? |
| [Alternating direction method of multipliers](tier_07_mathematical_programs/admm.py) | Why can polishing improve the answer while raising the cost? |

## Tier 08 · Nonlinear constraints

| Lesson | Question to investigate |
| --- | --- |
| [Penalty](tier_08_nonlinear_constraints/penalty.py) | Why can the cheapest point violate the constraint? |
| [Log barrier](tier_08_nonlinear_constraints/barrier.py) | What keeps the solution away from an active bound? |
| [Augmented Lagrangian](tier_08_nonlinear_constraints/augmented_lagrangian.py) | How can the next solve use the previous constraint violation? |
| [Interior point](tier_08_nonlinear_constraints/interior_point.py) | Why do full steps stop short of the bound? |
| [Sequential linear programming](tier_08_nonlinear_constraints/sequential_linear_programming.py) | How reliable is a linear approximation to a disk? |
| [Method of moving asymptotes](tier_08_nonlinear_constraints/method_of_moving_asymptotes.py) | Why do the asymptotes move closer after a reversal? |
| [Conservative moving asymptotes](tier_08_nonlinear_constraints/conservative_mma.py) | When does the model need a second try? |
| [Generalized reduced gradient](tier_08_nonlinear_constraints/generalized_reduced_gradient.py) | How does a Newton correction restore feasibility? |
| [Sequential quadratic programming (SQP)](tier_08_nonlinear_constraints/sequential_quadratic_programming.py) | Why does the first quadratic step stop short? |
| [Reduced-Hessian SQP](tier_08_nonlinear_constraints/reduced_hessian_sqp.py) | How do two slopes reveal curvature along a feasible line? |
| [Trust-region SQP](tier_08_nonlinear_constraints/trust_region_sqp.py) | Which part of the step reduces the violation? |
| [Filter SQP](tier_08_nonlinear_constraints/filter_sqp.py) | When can the filter reject a cheaper trial? |

## Tier 09 · Derivative-free models and meshes

| Lesson | Question to investigate |
| --- | --- |
| [COBYLA](tier_09_derivative_free_models/cobyla.py) | How do linear approximations guide a trial? |
| [UOBYQA](tier_09_derivative_free_models/uobyqa.py) | Why does mixed curvature require a sixth sample? |
| [NEWUOA](tier_09_derivative_free_models/newuoa.py) | Which curvature survives when a sample leaves the model? |
| [BOBYQA](tier_09_derivative_free_models/bobyqa.py) | How can a step keep moving along a bound? |
| [LINCOA](tier_09_derivative_free_models/lincoa.py) | Why sample outside a linear constraint? |
| [COBYQA](tier_09_derivative_free_models/cobyqa.py) | How does a quadratic model correct a tangent step? |
| [Orthogonal mesh adaptive direct search](tier_09_derivative_free_models/mesh_adaptive_search.py) | How does a finer mesh change the poll directions? |
| [Lower triangular mesh adaptive direct search](tier_09_derivative_free_models/ltmads.py) | Can a random basis find a valley between the axes? |
| [Implicit filtering](tier_09_derivative_free_models/implicit_filtering.py) | When should the sample spacing shrink? |

## Tier 10 · Stochastic updates and proximal steps

| Lesson | Question to investigate |
| --- | --- |
| [Stochastic gradient](tier_10_stochastic_and_proximal/stochastic_gradient.py) | Why does the average training loss differ from the final loss? |
| [Momentum](tier_10_stochastic_and_proximal/momentum.py) | How does a previous step carry the design past its target? |
| [Nesterov momentum](tier_10_stochastic_and_proximal/nesterov.py) | Where does the method sample the next gradient? |
| [AdaGrad](tier_10_stochastic_and_proximal/adagrad.py) | Why does the second update shrink? |
| [RMSProp](tier_10_stochastic_and_proximal/rmsprop.py) | How can a step exceed the learning rate? |
| [Adam](tier_10_stochastic_and_proximal/adam.py) | Why correct both averages for their initial zeros? |
| [AMSGrad](tier_10_stochastic_and_proximal/amsgrad.py) | What happens after a large squared gradient? |
| [Proximal gradient](tier_10_stochastic_and_proximal/proximal_gradient.py) | Why does one coordinate become exactly zero? |
| [Fast iterative shrinkage-thresholding (FISTA)](tier_10_stochastic_and_proximal/fista.py) | How does a restart change the step after an overshoot? |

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
