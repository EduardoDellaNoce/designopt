# Point API

## Point optimization

::: designopt.point
    options:
      show_root_heading: true
      members_order: source

::: designopt.point.problem
    options:
      show_root_heading: true
      members_order: source
      members:
        - CombinedConstraintFunction
        - ConstraintFunction
        - ObjectiveFunction

::: designopt.point.results
    options:
      show_root_heading: true
      members_order: source
      members:
        - BayesianIteration
        - ConjugateGradientIteration
        - ConstrainedIteration
        - DifferentialEvolutionIteration
        - EvaluationCounts
        - GeneticIteration
        - GradientIteration
        - IterationRecord
        - LineSearchIteration
        - NewtonIteration
        - ParetoIteration
        - ParetoStopCallback
        - ParticleSwarmIteration
        - PatternSearchIteration
        - PopulationIteration
        - QuasiNewtonIteration
        - SimplexIteration
        - StopCallback

::: designopt.point.workflows
    options:
      show_root_heading: true
      members_order: source
      members:
        - ConstraintLog
        - DeficitEvaluator
        - ObjectiveLog
        - ResponseMapping
        - ResponseRecord

