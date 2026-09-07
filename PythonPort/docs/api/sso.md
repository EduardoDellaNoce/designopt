# Sso API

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

