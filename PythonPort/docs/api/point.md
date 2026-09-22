# Point API

## Public entry points

`designopt.point` provides concise public imports. Implementation modules below
own the algorithms, options, and history records; examples and internal callers
can import those definitions directly.

::: designopt.point
    options:
      show_root_heading: true
      members_order: source

## Shared problem and result contracts

Gradient records describe a transition from `starting_point` to `point`.
`objective_value` belongs to the endpoint; gradients and curvature belong to
`starting_point`. Results use `initial_point` and `initial_objective_value` for
the initial state. Method overviews explain population and acquisition timing.

::: designopt.point.problem
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.program_models
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.options
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.results
    options:
      show_root_heading: true
      members_order: source


::: designopt.point.least_squares
    options:
      show_root_heading: true
      members_order: source

## Methods

Each module starts with its mathematical interpretation and an executable example.

::: designopt.point.methods.trust_region
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.limited_memory_bfgs
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.nelder_mead
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.covariance_matrix_adaptation
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.augmented_lagrangian
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.gauss_newton
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.levenberg_marquardt
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.steepest_descent
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.conjugate_gradient
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.quasi_newton
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.modified_newton
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.genetic_algorithm
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.differential_evolution
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.particle_swarm
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.pattern_search
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.sampling_optimization
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.pareto_search
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.bayesian_optimization
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.sequential_linear_programming
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.sequential_quadratic_programming
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.method_of_moving_asymptotes
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.penalty_barrier
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.simplex
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.active_set
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.methods.linear_program
    options:
      show_root_heading: true
      members_order: source

## Workflow contracts and logging

::: designopt.point.workflow_contracts
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.workflow_logging
    options:
      show_root_heading: true
      members_order: source
