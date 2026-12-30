# designoptpy-sso

designoptpy-sso finds **solution spaces**: sets of designs that all meet the requirements, instead of one optimum.
A point optimum usually sits on a requirement boundary, so a small deviation makes it bad.
A solution space gives each variable, or each group of variables, a range of good values.
Teams can then decide their variables in parallel, and late changes and tolerances have room.

![A point optimum on the requirement boundary, without margin, and a solution box inside the good designs](https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptpy/media/point_versus_solution_space.png)

The package also designs product families that share components, and it holds the engine of Box X-Ray, an interactive view of a design box.
Import it as `designoptpy.sso`.

## Install

```shell
python -m pip install designoptpy-sso        # solution spaces, product families, plots
python -m pip install "designoptpy-sso[io]"  # also workbook batch tables and X-Ray workbooks
```

`python -m pip install designoptpy` installs every DesignOptPy component and the X-Ray application.

## Find a box of good designs

The model returns one response per design row. The requirement is `x1**2 + x2**2 <= 1`.
The largest centered square inside the unit disk has area 2.

```python
import numpy as np

from designoptpy.core.geometry import Box
from designoptpy.sso import MappingEvaluator, estimate_solution_space_purity, optimize_box

evaluator = MappingEvaluator(lambda x: np.sum(x**2, axis=1, keepdims=True), performance_upper=1.0)
result = optimize_box(evaluator, [0.0, 0.0], Box([-1.5, -1.5], [1.5, 1.5]), rng=7)
print(result.termination_reason.value, round(result.final_measure, 2))
# consolidation-complete 2.09

box = result.candidate_box
check = estimate_solution_space_purity(evaluator, box, box, 10_000, rng=99)
print(round(check.empirical_purity, 3))  # 0.999
```

The box is slightly larger than the analytic optimum, because few samples fall into its thin, bad corners.
`consolidation-complete` states that the last consolidation batch was fully good. It is sampled evidence, not a proof.
Always check a returned region with independent samples, as `estimate_solution_space_purity` does above.

## What you can do

| Task | Entry point | When and why |
| --- | --- | --- |
| Box solution space | `optimize_box` | Each variable gets one independent interval. This is the simplest result to hand to teams, but a box cannot follow a slanted boundary. |
| Component solution space | `optimize_components`, `ComponentLayout` | Groups of variables (components) that one team or part owns each get their own region. Variables inside a component can stay coupled, so the space can be larger than a box. |
| Solution-compensation space | `CompensationEvaluator` | Early decisions (the A-space) get ranges for which late decisions (the B-space) can still compensate. |
| Check a result | `estimate_solution_space_purity` | Fresh samples that the optimizer did not see, with a 95 percent Wilson interval. |
| Expensive models | `FastForwardEvaluator`, `MultiFidelityEvaluator` | Search on fitted surrogate models, or send only selected rows to the expensive model. |
| Product families | `designoptpy.sso.family` | Decide which product variants can share a component design, and optimize the shared designs. |
| Batch studies | `designoptpy.sso.batch`, `descriptive_statistics` | Compare option settings from a table, with common random numbers and replicate statistics. |
| Plots | `designoptpy.sso.plotting`, `designoptpy.sso.batch_plotting` | Draw regions, projections, iteration histories, and batch comparisons. |
| Box X-Ray | `designoptpy.sso.xray` | Configure, compute, and export two-variable views of a design box without a display. |

A component region has one of these shapes (`designoptpy.sso.regions`):

| Region | Shape | When to use it |
| --- | --- | --- |
| `PlanarRegion` | Box with planar cuts: a convex polytope | Default. Follows slanted boundaries of a convex good set. |
| `CornerRemovalRegion` | Box with corner orthants removed | Nonconvex sets. It fits requirements that are monotone in each variable, because their bad set is a union of corner orthants. |
| `ConvexHullRegion` | Convex hull of the inside samples | Convex sets in few dimensions. |
| `BoundingBoxRegion` | One box per component | A box result for each component. |
| `AnalyticalRegion` | Score function that you supply | Tests and demonstrations. It cannot grow or trim, so component SSO cannot use it. |

## Concepts

**Deficits and labels.** Evaluators return deficits under the [core evaluation contract](../designoptpy-core/README.md#evaluator-and-mapping-results), which also defines good, physically feasible, and valid designs.
The requirement space (`designoptpy.core.RequirementSpace`, `Omega0` to `Omega3`) states which rows count as acceptable, which decides trimming, and useful, which weights the box measure.

**Sampled evidence.** Every result comes from finite samples. `SsoTerminationReason` defines each status.
The `save_*` options keep samples, evaluations, and regions in the iteration records for later inspection.

**Solution-compensation spaces.** `CompensationEvaluator` splits the design with `a_space_mask`.
For each A-space design, it searches the B-space for a compensating design.
Box or component SSO over the A-space then finds ranges of early decisions that late decisions can still repair.

**Product families.** The variants of a family can share a component design only when one design lies in the solution space of every member: a witness.
A point-based method must choose the sharing of all `n_c` components together: `B(n_p)**n_c` commonality patterns, where `B` is the Bell number and `n_p` the number of variants.
Solution spaces decouple the components, so each component is decided alone: `n_c * B(n_p)` patterns.
The built-in common-design search ends in one of three outcomes (`SearchOutcome`): a verified witness, a proof of infeasibility, or a search miss, which proves nothing.

```python
from designoptpy.core.geometry import Box
from designoptpy.sso.family import clique_compatible_groups
from designoptpy.sso.regions import BoundingBoxRegion

domain = Box([0.0], [1.0])  # one component of three product variants
regions = [
    BoundingBoxRegion(domain, Box([0.0], [0.2])),
    BoundingBoxRegion(domain, Box([0.6], [1.0])),
    BoundingBoxRegion(domain, Box([0.7], [1.0])),
]
result = clique_compatible_groups(regions)
print(result.assignment.groups)  # (0, 1, 1): variants 1 and 2 share one design
print(result.designs)  # (array([0.1]), array([0.85])): one verified design per group
```

## Box X-Ray engine

`designoptpy.sso.xray` reads an X-Ray workbook (`parse_xray_workbook`) or stored observations (`XRaySampleData`).
It draws two-variable projections of a solution box against the requirement limits.
`XRaySession.optimize` runs box SSO on a model, or trims the box against stored observations.
The [designoptpy-xray application](../../apps/designoptpy-xray/README.md) adds the interactive window.

## Learn more

- The [tutorials](../../examples/tutorials) teach box SSO (02), multi-fidelity evaluation (04), compensation (05), batch studies (07), requirement spaces (08), component SSO (09), and replicates (10).
- Explore [solution spaces](../../examples/solution_spaces/README.md) and [product families](../../examples/product_families/README.md) on small problems.
- The module docstrings hold the theory: `help(designoptpy.sso.box)`, `help(designoptpy.sso.regions)`, and `help(designoptpy.sso.family)`.
- `help(designoptpy.sso.batch)` defines the batch table columns and cells. `help(designoptpy.sso.xray.parse_xray_workbook)` defines the X-Ray workbook sheets.
- Runs write progress records to the `designoptpy.sso` logger. `CommonSsoOptions` explains the `logging_level` option.
