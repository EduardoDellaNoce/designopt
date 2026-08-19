# API reference

## Core

::: designopt.core
    options:
      show_root_heading: true
      members_order: source

## Core arrays

Shared array aliases and coercion helpers, importable directly from
`designopt.core.arrays` (not re-exported from the `designopt.core` package
root).

::: designopt.core.arrays
    options:
      show_root_heading: true
      members_order: source

## Core protocols

Structural protocols implemented by evaluators and mappings across every
package; kept separate from the concrete `designopt.core` implementations of
the same-named classes.

::: designopt.core.protocols
    options:
      show_root_heading: true
      members_order: source

## Core sampling

Design-of-experiments generators shared by every package that needs sample
designs: full factorial, Latin hypercube, random, and hit-and-run.

::: designopt.core.sampling
    options:
      show_root_heading: true
      members_order: source

## Core validation

Design array and label predicates used by evaluators, mappings, and the
solution-space packages.

::: designopt.core.validation
    options:
      show_root_heading: true
      members_order: source

## Core geometry

Boxes, convex hulls, ellipsoids, and design-space region primitives, used by
`designopt.sso` for candidate spaces and by the README's first example.

::: designopt.core.geometry
    options:
      show_root_heading: true
      members_order: source

`designopt.core.geometry.convex_hull` also defines a `convex_hull()` function,
which shares its name with the submodule that defines it; document it
explicitly by its full module path so mkdocstrings does not resolve the name
to the submodule instead:

::: designopt.core.geometry.convex_hull.convex_hull
    options:
      show_root_heading: true

## Core I/O

Spreadsheet-value parsing, run archiving, console logging, and workbook model
data, used by the solution-space, surrogate, and X-Ray packages.

::: designopt.core.io
    options:
      show_root_heading: true
      members_order: source

## Core metrics

Classification metrics shared by the surrogate and solution-space packages.

::: designopt.core.metrics
    options:
      show_root_heading: true
      members_order: source

## Core plotting

Matplotlib colors, figure export, and geometry-plotting primitives shared
across the DesignOpt family.

::: designopt.core.plotting
    options:
      show_root_heading: true
      members_order: source

## Point optimization

::: designopt.point
    options:
      show_root_heading: true
      members_order: source

## Surrogates

::: designopt.surrogate
    options:
      show_root_heading: true
      members_order: source

## Solution-space optimization

::: designopt.sso
    options:
      show_root_heading: true
      members_order: source
      filters:
        - "!^DesignEvaluation$"

## Product-family design

Commonality and assignment models for grouping boxes and components across a
product family; not re-exported from the `designopt.sso` package root.

::: designopt.sso.family
    options:
      show_root_heading: true
      members_order: source

## Trusses

::: designopt.truss
    options:
      show_root_heading: true
      members_order: source

::: designopt.truss.plotting
    options:
      show_root_heading: true
      members_order: source
      members:
        - plot_truss_deformation
        - plot_truss_element_response

## Box X-Ray application

::: designopt_xray
    options:
      show_root_heading: true
      members_order: source

## Strategy protocols and iteration records

The strategy protocols, callback aliases, and per-iteration record types are
reached through their owning submodules rather than the package roots.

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

::: designopt.sso.batch
    options:
      show_root_heading: true
      members_order: source
      members:
        - BatchEvaluatorFactory
        - CaseEvaluatorFactory
        - ZeroArgumentEvaluatorFactory

::: designopt.sso.component
    options:
      show_root_heading: true
      members_order: source
      members:
        - ComponentChoiceStrategy
        - CutCostStrategy
        - OptimalComponentChoiceStrategy
        - TrimmingMethodStrategy

::: designopt.sso.models
    options:
      show_root_heading: true
      members_order: source
      members:
        - BoxIterationRecord
        - BoxTrimmingStrategy
        - CandidateRegionConstructor
        - ComponentIterationRecord
        - ComponentSamplingStrategy
        - ComponentShapeStrategy
        - ComponentTrimmingStrategy
        - GrowthAdaptationStrategy
        - IterationTimings
        - SsoIterationRecord
        - TrimmingOrderStrategy

::: designopt.sso.regions
    options:
      show_root_heading: true
      members_order: source
      members:
        - SamplingMethod
        - all_corner_directions

::: designopt.surrogate.active_learning
    options:
      show_root_heading: true
      members_order: source
      members:
        - AcquisitionFunction
        - ActiveLearningIteration
        - BayesianUncertaintyIteration
        - BoxSamplingFunction
        - SamplingFunction
        - UncertaintyOptimizer

::: designopt.surrogate.classification
    options:
      show_root_heading: true
      members_order: source
      members:
        - ClassificationModel
        - ClassificationTrainer
        - SvmActiveLearningIteration

::: designopt.surrogate.classifier_plotting
    options:
      show_root_heading: true
      members_order: source
      members:
        - DecisionClassifier

::: designopt.surrogate.models
    options:
      show_root_heading: true
      members_order: source
      members:
        - NonlinearModelFunction

::: designopt.surrogate.sampling
    options:
      show_root_heading: true
      members_order: source
      members:
        - DirectionSamplingFunction
        - InitialPointSelector
        - InternalAcquisitionOptimizer

::: designopt.surrogate.top_down
    options:
      show_root_heading: true
      members_order: source
      members:
        - CandidateOptimizer
        - CandidateSampler
        - CandidateStrategy
        - DirectionSampler
        - RegionalSamplingFunction
        - TopDownIteration

::: designopt.surrogate.validation
    options:
      show_root_heading: true
      members_order: source
      members:
        - UncertaintyValidationIteration
