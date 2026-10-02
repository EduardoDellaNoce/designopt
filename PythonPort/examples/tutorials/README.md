# DesignOpt Python tutorials

[All examples](../README.md) · [Mathematical examples](../simple_examples/README.md) ·
[Physical applications](../application_examples/README.md)

Start here if you are new to DesignOpt. A design is a set of variable values;
a model predicts its outputs, and requirements decide whether those outputs
are acceptable. These lessons show how to express that workflow in Python.

These tutorials use Python composition, typed dataclasses, and explicit
`numpy.random.Generator` instances instead of a global random state.
Every stochastic tutorial constructs its own generator; none modifies NumPy's
global state.

Each tutorial is an ordinary module with a `run()` function returning a typed
result, so it can be imported by tests or executed directly with
`uv run python examples/tutorials/tutorial_NN_name.py`.

## Tutorial flow and learning path

Tutorials 02-09 all build on the mapping/evaluator pattern introduced in
Tutorial 01. Beyond that, follow your need: 03-05 extend one box-optimization
run with surrogates, multi-fidelity correction, and compensation; 06-09 are
independent looks at point optimization, batch analysis, requirement spaces,
and component decomposition.

### Tutorial 01: System mapping
**File:** [tutorial_01_system_mapping.py](tutorial_01_system_mapping.py)

**What you'll learn:**
- How to write a vectorized system function operating on sample-major arrays
- How `CallableMapping` turns a system function into a bottom-up mapping
- The `(n_samples, n_dimensions)` array convention used throughout the library

**Key concepts:**
- Design samples are `(n_samples, n_dimensions)` NumPy arrays; every row is
  one design
- A mapping evaluates every row in one vectorized call, not one design at a
  time
- `CallableMapping` wraps a vectorized system function

**Prerequisites:** None.

---

### Tutorial 02: Box solution-space optimization
**File:** [tutorial_02_box_solution_space.py](tutorial_02_box_solution_space.py)

**What you'll learn:**
- How to set up `MappingEvaluator` and `BoxSsoOptions` and call `optimize_box`
- How the grow/trim iteration finds a box-shaped region of good designs
- How to read a `BoxOptimizationResult`

**Key concepts:**
- Solution spaces find *regions* of good designs, not a single optimum
- Box-shaped solution spaces are easy to interpret and to manufacture against
- `optimize_box` grows a box outward from a feasible seed, then trims samples
  that fail the design evaluator

**Prerequisites:** Tutorial 01.

---

### Tutorial 03: Surrogate models
**File:** [tutorial_03_surrogate_model.py](tutorial_03_surrogate_model.py)

**What you'll learn:**
- How `PolynomialSurrogate` and `GaussianProcessSurrogate` share one `fit`/
  `predict` contract
- How to compare surrogate accuracy with `regression_metrics`

**Key concepts:**
- Surrogate models approximate an expensive system function from a fixed
  training set
- Different surrogate families trade off smoothness, extrapolation behavior,
  and fitting cost
- `regression_metrics` reports the same error measures regardless of which
  surrogate produced the predictions

**Prerequisites:** Tutorial 01.

---

### Tutorial 04: Multi-fidelity evaluation
**File:** [tutorial_04_multi_fidelity.py](tutorial_04_multi_fidelity.py)

**What you'll learn:**
- How `MultiFidelityEvaluator` wraps a fast evaluator and an expensive one
- How `score_threshold_decision` decides when a low-fidelity result needs
  high-fidelity correction

**Key concepts:**
- Multi-fidelity evaluation uses a cheap model for most samples and an
  expensive model only where the cheap model is uncertain
- The decision callable, not the evaluator, owns the fidelity switch policy
- This reduces expensive evaluations while keeping labels accurate near the
  requirement boundary

**Prerequisites:** Tutorials 01-02.

---

### Tutorial 05: Compensation
**File:** [tutorial_05_compensation.py](tutorial_05_compensation.py)

**What you'll learn:**
- How `CompensationEvaluator` splits variables into a fixed A-space and an
  optimized B-space
- How to read a `CompensationEvaluationOutput`

**Key concepts:**
- A-space variables define the reported solution space and stay fixed during
  each compensation evaluation
- B-space variables are optimized, per A-space sample, to compensate and
  restore feasibility
- Compensation can report a larger feasible region than treating every
  variable as fixed

**Prerequisites:** Tutorial 02.

---

### Tutorial 06: Point optimization
**File:** [tutorial_06_point_optimization.py](tutorial_06_point_optimization.py)

**What you'll learn:**
- How to define an `OptimizationProblem` with `Bounds` and call a local
  solver directly (`steepest_descent`)
- How to read the retained iteration trace on an `OptimizationResult`

**Key concepts:**
- Point optimization finds *one* best design, unlike solution-space
  optimization's regions
- Every solver returns the same `OptimizationResult` contract regardless of
  algorithm family
- The retained trace supports the point-optimization progress plots in
  `designopt.point.plotting`

**Prerequisites:** Tutorial 01.

---

### Tutorial 07: Batch analysis
**File:** [tutorial_07_batch_analysis.py](tutorial_07_batch_analysis.py)

**What you'll learn:**
- How to define `BatchCase` variants that inherit and override options
- How `run_batch` resets the random seed per case for a fair comparison

**Key concepts:**
- Batch analysis runs several option configurations and collects their
  results together
- Per-case seed reset isolates the effect of the option under study from
  unrelated sampling variation
- Useful for algorithm tuning and option-sensitivity studies

**Prerequisites:** Tutorial 02.

---

### Tutorial 08: Requirement spaces
**File:** [tutorial_08_requirement_spaces.py](tutorial_08_requirement_spaces.py)

**What you'll learn:**
- How the four `RequirementSpace` values (Omega-0 through Omega-3) change
  which designs count as acceptable and useful
- How `requirement_space_labels` classifies the same designs differently
  under each convention

**Key concepts:**
- Performance requirements and physical-feasibility requirements are
  distinct axes that a requirement space combines
- Omega-0 through Omega-3 trade off strictness between the two axes
- The chosen requirement space changes what a design evaluator reports as
  good, independent of the underlying measures

**Prerequisites:** Tutorial 01.

---

### Tutorial 09: Component solution spaces
**File:** [tutorial_09_component_solution_space.py](tutorial_09_component_solution_space.py)

**What you'll learn:**
- How `ComponentSsoOptions` and `optimize_components` decompose a design
  space into independent component regions
- How a `ComponentLayout` assigns variables to components
- How `candidate_factories` chooses each component's geometry and binds its
  immutable `trimming_options`

**Key concepts:**
- Components group related design variables into independently optimized
  candidate regions
- Component decomposition supports modular design and team ownership of
  subspaces
- `ComponentOptimizationResult` reports one region per component plus the
  system-level outcome

**Prerequisites:** Tutorial 02.

## Getting started

From the repository's `PythonPort` directory, after following
[dependency setup](../../README.md), run any tutorial directly:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/tutorials/tutorial_02_box_solution_space.py
```

1. Read Tutorial 01 first; every later tutorial reuses its mapping pattern.
2. Follow Tutorial 02 to learn box solution-space optimization, the
   prerequisite for tutorials 04, 05, 07, and 09.
3. Choose the rest by need: fast evaluation → 03; expensive simulations → 04;
   variable compensation → 05; a single optimal design → 06; algorithm
   tuning → 07; multiple requirement types → 08; modular decomposition → 09.

## Tips for learning

- Read each tutorial's `run()` docstring before its body; it states the
  problem being solved and what the returned result means.
- Modify the seeded `numpy.random.Generator` or option values and re-run to
  see how results change.
- Continue with [mathematical examples](../simple_examples/README.md) to
  explore algorithms, or [physical applications](../application_examples/README.md)
  to work with trusses, crash models, and drones.
