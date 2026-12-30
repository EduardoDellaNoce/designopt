# DesignOptRs lessons for Julia

[Build the native library and load the package](../README.md#load-the-package).
Run the first lesson from the repository root.

```shell
julia --project=designoptrs/julia/DesignOptRsWrapper designoptrs/julia/DesignOptRsWrapper/examples/start/box_and_deficits.jl
```

To inspect a result interactively, start Julia with the same project and include the lesson.

```julia
include("designoptrs/julia/DesignOptRsWrapper/examples/start/box_in_disk.jl")
result = box_in_disk()
println(result.lower, " ", result.termination_reason)
```

Start with the three lessons below. Continue with the bold links for the core course, or choose any question.
Each lesson runs independently. Change one input and check the result again.

## Start here

| Lesson | Question |
| --- | --- |
| **[box_and_deficits.jl](start/box_and_deficits.jl)** | Which sample rows meet the performance and physical feasibility requirements? |
| **[box_in_disk.jl](start/box_in_disk.jl)** | Can a sample miss a bad corner of a solution box? |
| **[lbfgs_rosenbrock.jl](start/lbfgs_rosenbrock.jl)** | How can I distinguish convergence from an early stop? |

## Point optimization

| Lesson | Question |
| --- | --- |
| **[constrained_design.jl](point/constrained_design.jl)** | How does an active constraint move the minimum? |
| **[integer_population.jl](point/integer_population.jl)** | How can I search without gradients and keep one variable integer? |
| **[pareto_tradeoffs.jl](point/pareto_tradeoffs.jl)** | Which designs offer different tradeoffs between two objectives? |
| [robust_fit.jl](point/robust_fit.jl) | How much can an outlier change a fitted line? |
| [quadratic_program.jl](point/quadratic_program.jl) | How do I express a quadratic objective as a matrix and check the solution? |
| [bayesian_search.jl](point/bayesian_search.jl) | How do I spend a small budget of expensive evaluations? |

## Solution spaces and product families

| Lesson | Question |
| --- | --- |
| **[component_regions.jl](solution_spaces/component_regions.jl)** | How can I give coupled variables a common region? |
| **[compensation.jl](solution_spaces/compensation.jl)** | Which B-space choice can compensate for an A-space decision? |
| **[product_family.jl](solution_spaces/product_family.jl)** | When can products share a component design? |
| [requirement_spaces.jl](solution_spaces/requirement_spaces.jl) | Which designs count toward purity under each requirement-space rule? |
| [paired_batches.jl](solution_spaces/paired_batches.jl) | How can I compare two settings across independent seeds? |

## Surrogate models

| Lesson | Question |
| --- | --- |
| **[gaussian_process.jl](surrogate_models/gaussian_process.jl)** | How well does the model predict a response it did not see during training? |
| **[active_classification.jl](surrogate_models/active_classification.jl)** | Where should I add samples to learn a boundary? |
| [multi_fidelity.jl](surrogate_models/multi_fidelity.jl) | Which predictions need a more accurate model? |

## Engineering models

| Lesson | Question |
| --- | --- |
| **[two_bar_truss.jl](engineering/two_bar_truss.jl)** | Do the computed bar forces agree with static equilibrium? |
| [oscillator.jl](engineering/oscillator.jl) | How close is the numerical response to the exact motion? |

The [Rust algorithm lessons](../../../examples/optimization_algorithms.md) trace individual solver decisions.
