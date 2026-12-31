# Ideas for DesignOpt

Stars rate the potential value of each idea. Priority ranks the five suggested starting points, with 1 first.
A dash leaves the order open. These are suggestions without release commitments.
Difficulty estimates the work for a first version in one implementation.
MDO stands for multidisciplinary design optimization.

| Direction | Difficulty | Maintenance effort | Scope | Value | Priority |
| --- | --- | --- | --- | --- | --- |
| [Search for counterexamples inside solution spaces](#counterexample-search) | Easy | Low | Core | ★★★★★ | 1 |
| [Connect MDO and solution spaces](#coupled-models) | Easy | Low | Core | ★★★★★ | 2 |
| [Optimization problem scaling and conditioning diagnostics](#scaling-and-conditioning) | Medium | Low | Core | ★★★★★ | 3 |
| [Optimization failure case studies](#optimization-failures) | Easy | Low | Core | ★★★★ | 4 |
| [Explain which requirements restrict each range](#limiting-requirements) | Medium | Low | Core | ★★★★★ | 5 |
| [Teach compensation with a finite menu of choices](#finite-compensation-choices) | Easy | Low | Core | ★★★★★ | — |
| [Configurable statistical confidence and sample planning](#confidence-and-sample-size) | Easy | Low | Core | ★★★★ | — |
| [Robustness of optimization results across random seeds](#variation-across-random-seeds) | Easy | Low | Core | ★★★★ | — |
| [Repair solution spaces around previous commitments](#repairing-a-solution-space) | Medium | Medium | Core | ★★★★★ | — |
| [Save, reopen and compare solution-space decisions](#saved-decisions) | Medium | Medium | Core | ★★★★ | — |
| [Active learning targeted at solution-space boundaries](#active-learning) | Medium | Medium | Core | ★★★★ | — |
| [Global sensitivity analysis](#global-sensitivity-analysis) | Medium | Low | Core | ★★★ | — |
| [Visualization of higher-dimensional solution spaces](#higher-dimensional-solution-spaces) | Medium | Medium | Core | ★★★★ | — |
| [Joint product family design optimization](#joint-product-family-design) | Hard | Medium | Core | ★★★★★ | — |
| [Cost-based tolerance allocation](#cost-based-tolerance-allocation) | Hard | Low | Core | ★★★★★ | — |
| [Disconnected solution spaces](#disconnected-solution-spaces) | Hard | Medium | Core | ★★★★★ | — |
| [Mathematically certified solution spaces](#certified-solution-spaces) | Hard | Medium | Core | ★★★★★ | — |
| [Reliability and manufacturing uncertainty](#manufacturing-uncertainty) | Hard | Medium | Core | ★★★★ | — |
| [Documentation and animation gallery](#animation-gallery) | Easy | Low | Adjacent | ★★★★ | — |
| [Product families with actual purchasable components](#catalogue-components) | Medium | Medium | Adjacent | ★★★★ | — |
| [Resumable external simulations](#resumable-simulations) | Hard | High | Adjacent | ★★★ | Low |

## Counterexample search

In the [crash example](designoptpy/examples/application_examples/crash_box_solution_space.py), random samples can miss violations near the corners of a box.
A point optimizer could search for the largest violation of each requirement and report the design that caused it.
An unsuccessful search cannot prove that the box is valid.

## Coupled models

A solution-space search could use the coupled analysis from MDO to evaluate each design.
For the [cooled conductor](designoptpy/examples/multidisciplinary_optimization/mixed_units.py), this would give separate ranges for wire area and airflow.
If the analysis fails to converge, the search must flag the temperature as unavailable.

## Scaling and conditioning

Before a solve, a diagnostic could compare variable ranges, constraint scales, and derivative magnitudes at the starting design.
The [cooled conductor](designoptpy/examples/multidisciplinary_optimization/mixed_units.py) illustrates how changing units can affect a search.
Comparing the conditioning of the constraint Jacobian before and after scaling could reveal nearly dependent constraints.

## Optimization failures

Short lessons could show how inaccurate derivatives, premature population collapse, or surrogate extrapolation mislead a search.
Each lesson would replay the first misleading step, change one assumption, and show how the result changes.

## Limiting requirements

Moving one face of a box outward can reveal which requirement limits that range.
In the [hollow bar example](designoptpy/examples/application_examples/truss_bar_restrictions.py), relaxing the mass limit may allow a thicker wall.
Repeating the search would show how much width the change adds.

## Finite compensation choices

The wire team chooses the cross-sectional area first (A-space). The cooling team then sets the airflow (B-space).
A lesson could show how to find the fewest settings that cover the wire range while meeting temperature and cost limits.

## Confidence and sample size

A sample planner would let users choose a confidence level and a minimum fraction of valid designs.
It would calculate how many independent uniform draws must all pass to support that claim.

## Variation across random seeds

The [replicates tutorial](designoptpy/examples/tutorials/tutorial_10_independent_replicates.py) compares solution-space searches across seeds.
A common workflow could extend this comparison to stochastic point solvers.
It would report the spread of solution quality and evaluation counts, along with convergence and feasibility rates.

## Repairing a solution space

When a requirement changes, a supplier may already have committed to a range.
A repair would hold that range fixed and shrink the others as little as possible.
Comparing the result with an unrestricted search would show the cost of keeping the commitment.

## Saved decisions

A saved study would keep the ranges, requirements, model version, and evidence behind a decision.
After a limit changes, users could compare the old and new ranges and see which designs need another model evaluation.

## Active learning

A surrogate model could prioritize expensive simulations where a prediction error might move a face of the box.
A comparison with uniform sampling would measure box volume and purity at the same simulation budget.

## Global sensitivity analysis

A variable that has little effect near one design can dominate elsewhere.
Global sensitivity analysis would rank variables by their influence on each response across a specified distribution of designs.

## Higher-dimensional solution spaces

Two designs can overlap in a [projection](designoptpy/examples/solution_spaces/hollow_sphere_projection.py) and differ in a hidden variable.
Linked plots could highlight the same design across projections and parallel coordinates.
Interactive cross-sections would show how the valid region changes as one variable takes different fixed values.

## Joint product family design

Joint product family design (PFD) optimization uses each product's requirements directly, without computing solution spaces.
The [quadrotor cost model](designoptpy/examples/application_examples/uav_product_family.py) rewards sharing through volume discounts and a fixed cost per distinct design.

1. **Fixed commonality patterns.** For each component, the patterns specify which products share a design.
   One optimization problem minimizes total family cost over all components and products together.
   For example, the solver sizes a shared motor and two different batteries for two quadrotors.
2. **Optimized commonality patterns.** For a small family, an outer search enumerates all allowed combinations of patterns.
   It solves the first problem for each combination and keeps the least costly valid family design found.
   When a group splits, both new groups can start from the previous shared design.
   A genetic algorithm could extend the search to larger families.

A benchmark could compare joint and solution-space optimization using the same requirements, cost model, and allowed patterns.
It would report the difference in family cost and model evaluations when teams design components independently.
Enumerating every pattern cannot certify the minimum family cost if the inner solver can miss a better design.

## Cost-based tolerance allocation

Widening a machining tolerance can save more on one component than on another.
With a cost function for each component, a search could minimize total manufacturing cost while meeting the design requirements.

## Disconnected solution spaces

A search near one starting design can miss a separate region of valid designs.
Searches from several starting points could identify alternative regions and compare their margins and sizes.
A gap between sampled regions alone cannot establish that they are disconnected.

## Certified solution spaces

For suitable formulas, [interval arithmetic](designoptpy/packages/designoptpy-point/src/designoptpy/point/intervals.py) can bound each response over an entire box.
A checker could subdivide the box until it proves every requirement holds, finds a violation, or exhausts its budget.
Any unresolved regions would remain visible.

## Manufacturing uncertainty

A process can produce parts near one end of a tolerance range more often than the other.
The study would estimate the probability of failure from measured variation in dimensions, loads, or material properties.

## Animation gallery

A static gallery could group [existing animations](README.md#see-inside-every-optimizer) by the solver decisions they illustrate.
Each animation would link to the method description and a runnable example.

## Catalogue components

The [quadrotor model](designoptpy/examples/application_examples/data/quadrotor_catalogues/README.md) allows combinations of properties between listed parts.
Restricting the search to individual catalogue entries would show which products can share an available component and what it costs.

## Resumable simulations

A search could export a batch of designs, pause, and resume as an external simulator returns results.
Saving the search state and tracking each request would let users recover from interruptions without repeating completed simulations.
