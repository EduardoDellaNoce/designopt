# DesignOptRs lessons for C++

[Build the interface](../README.md#build) with examples enabled (the default).
Each executable has the source file name without `.cpp` and the prefix `designopt_`.
For example, run the first lesson from the repository root on Windows.

```powershell
cmake --build build/designopt-cpp --config Release --target designopt_box_sampling
./build/designopt-cpp/Release/designopt_box_sampling.exe
```

Single-configuration generators such as Ninja put the executable directly in the build directory.
To inspect a result, build with debug information and set a breakpoint after the native call.

Start with the three lessons below. Continue with the bold links for the core course, or choose any question.
Each lesson runs independently. Change one input and check the result again.

## Start here

| Lesson | Question |
| --- | --- |
| **[box_sampling.cpp](start/box_sampling.cpp)** | Which sample rows meet the performance and physical feasibility requirements? |
| **[box_in_disk.cpp](start/box_in_disk.cpp)** | Can a sample miss a bad corner of a solution box? |
| **[lbfgs_callbacks.cpp](start/lbfgs_callbacks.cpp)** | How can I distinguish convergence from an early stop? |

## Point optimization

| Lesson | Question |
| --- | --- |
| **[constrained_design.cpp](point/constrained_design.cpp)** | How does an active constraint move the minimum? |
| **[integer_population.cpp](point/integer_population.cpp)** | How can I search without gradients and keep one variable integer? |
| **[pareto_tradeoffs.cpp](point/pareto_tradeoffs.cpp)** | Which designs offer different tradeoffs between two objectives? |
| [robust_fit.cpp](point/robust_fit.cpp) | How much can an outlier change a fitted line? |
| [quadratic_program.cpp](point/quadratic_program.cpp) | How do I express a quadratic objective as a matrix and check the solution? |
| [bayesian_search.cpp](point/bayesian_search.cpp) | How do I spend a small budget of expensive evaluations? |

## Solution spaces and product families

| Lesson | Question |
| --- | --- |
| **[component_regions.cpp](solution_spaces/component_regions.cpp)** | How can I give coupled variables a common region? |
| **[compensation.cpp](solution_spaces/compensation.cpp)** | Which B-space choice can compensate for an A-space decision? |
| **[product_family.cpp](solution_spaces/product_family.cpp)** | When can products share a component design? |
| [requirement_spaces.cpp](solution_spaces/requirement_spaces.cpp) | Which designs count toward purity under each requirement-space rule? |
| [paired_batches.cpp](solution_spaces/paired_batches.cpp) | How can I compare two settings across independent seeds? |

## Surrogate models

| Lesson | Question |
| --- | --- |
| **[gaussian_process.cpp](surrogate_models/gaussian_process.cpp)** | How well does the model predict a response it did not see during training? |
| **[active_classification.cpp](surrogate_models/active_classification.cpp)** | Where should I add samples to learn a boundary? |
| [multi_fidelity.cpp](surrogate_models/multi_fidelity.cpp) | Which predictions need a more accurate model? |

## Engineering models

| Lesson | Question |
| --- | --- |
| **[two_bar_truss.cpp](engineering/two_bar_truss.cpp)** | Do the computed bar forces agree with static equilibrium? |
| [oscillator.cpp](engineering/oscillator.cpp) | How close is the numerical response to the exact motion? |

The [Rust algorithm lessons](../../examples/optimization_algorithms.md) trace individual solver decisions.
