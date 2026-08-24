# API reference

## Public constants and type aliases

The API contract includes the following bare module attributes. They are
listed explicitly because the current mkdocstrings renderer creates headings
for functions and classes but not for module-level constants or PEP 695 type
aliases. This is an exact reviewed set: adding or removing a public bare
attribute requires updating this table and the API consistency test together.

| Public name | Contract |
| --- | --- |
| `designopt.core.arrays.BoolArray` | Boolean NumPy array type alias. |
| `designopt.core.arrays.FloatArray` | Floating-point NumPy array type alias. |
| `designopt.core.arrays.IntArray` | `numpy.int64` array type alias. |
| `designopt.core.io.SpreadsheetValue` | Safe spreadsheet-literal result type alias. |
| `designopt.core.plotting.SSO_COLORS` | Read-only semantic SSO color mapping. |
| `designopt.point.workflows.SolverCallStyle` | Accepted custom-solver calling-convention literal alias. |
| `designopt.point.workflows.SolverFunction` | Normalized custom-solver callback alias. |
| `designopt.point.workflows.SolverOptions` | Solver-option mapping alias. |
| `designopt.point.workflows.SolverResult` | Accepted custom-solver result union alias. |
| `designopt.sso.component.SelectionCriterion` | Named or callable criterion used to rank component-trimming candidates. |
| `designopt.sso.family.DEFAULT_MAXIMUM_PATTERNS` | Default 100,000-pattern family-search limit. |
| `designopt.sso.family.DEFAULT_MAXIMUM_SCHEMES` | Default 100,000-scheme family-search limit. |
| `designopt.sso.family.GroupingSampler` | Product-family grouping callback type alias. |
| `designopt.sso.family.common.BoolArray` | Compatibility re-export of the Boolean NumPy array alias. |
| `designopt.sso.family.common.DEFAULT_MAXIMUM_PATTERNS` | Compatibility-facade path for the default 100,000-pattern limit. |
| `designopt.sso.family.common.DEFAULT_MAXIMUM_SCHEMES` | Compatibility-facade path for the default 100,000-scheme limit. |
| `designopt.sso.family.common.FloatArray` | Compatibility re-export of the floating-point NumPy array alias. |
| `designopt.sso.family.common.IntArray` | Compatibility re-export of the `numpy.int64` array alias. |
| `designopt.sso.family.common.OrderMode` | Family-assignment enumeration order literal alias. |
| `designopt.sso.family.components.GroupingSampler` | Owning-module path for the grouping callback alias. |
| `designopt.sso.family.components.ScoreFunction` | Product-family score callback type alias. |
| `designopt.sso.family.search.FamilyCostFunction` | Product-family assignment cost callback alias. |
| `designopt.sso.family.search.InequalityConstraint` | Continuous nonpositive-feasible constraint callback alias. |
| `designopt.sso.family.search.PatternKey` | Canonical integer tuple used as a search-cache key. |
| `designopt.sso.family.search.ScalarObjective` | Continuous scalar-objective callback alias. |
| `designopt.sso.family.search.VariantConstraint` | Per-variant constraint callback alias. |
| `designopt.sso.regions.MEASURE_ESTIMATION_SEED` | Fixed seed used for reproducible candidate-region measure estimation. |
| `designopt.surrogate.gaussian_process.GaussianBasisFunction` | Callable Gaussian-process basis type alias. |
| `designopt.surrogate.gaussian_process.GaussianBasisName` | Built-in Gaussian-process basis-name literal alias. |
| `designopt.surrogate.gaussian_process.GaussianKernelFunction` | Callable Gaussian-process kernel type alias. |
| `designopt.surrogate.gaussian_process.GaussianKernelName` | Built-in Gaussian-process kernel-name literal alias. |
| `designopt.surrogate.models.FitFailureKind` | Per-output numerical/convergence failure-kind alias re-exported by the compatibility facade. |
| `designopt.surrogate.models.GaussianBasisFunction` | Compatibility re-export of the Gaussian-process callable basis alias. |
| `designopt.surrogate.models.GaussianBasisName` | Compatibility re-export of the built-in basis-name alias. |
| `designopt.surrogate.models.GaussianKernelFunction` | Compatibility re-export of the callable kernel alias. |
| `designopt.surrogate.models.GaussianKernelName` | Compatibility re-export of the built-in kernel-name alias. |
| `designopt.surrogate.models.NonlinearModelFunction` | Callable nonlinear response-model type alias. |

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

Polynomial basis construction is implemented in its focused owning module and
re-exported through `designopt.surrogate.models` for compatibility:

::: designopt.surrogate.polynomial_models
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

::: designopt.xray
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
        - choose_component_trim_result
        - corner_cut_candidates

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
