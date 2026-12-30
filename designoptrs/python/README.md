# designoptrs

`designoptrs` is the Python package of DesignOptRs, the Rust implementation of DesignOpt.
DesignOpt optimizes engineering designs, and it finds **solution spaces**: ranges of good designs instead of one optimum.
Every numerical algorithm of this package runs in compiled Rust. You call it with NumPy arrays and Python callables.
Use it when you want native speed from Python. Its results keep the iteration records, counts, and timings of each run.

The [repository README](https://github.com/EduardoDellaNoce/designopt#readme) explains solution spaces with figures.

## Install

```shell
python -m pip install designoptrs
```

Wheels exist for CPython 3.11 to 3.14. The only runtime dependency is NumPy 2.
To build from source, see [CONTRIBUTING.md](https://github.com/EduardoDellaNoce/designopt/blob/main/designoptrs/CONTRIBUTING.md#build-the-python-package).

The [runnable Python lessons](https://github.com/EduardoDellaNoce/designopt/tree/main/designoptrs/python/examples)
show how to prepare a problem, inspect the result and check it independently.

## Minimize a smooth function

```python
import numpy as np
from designoptrs import DesignBox, limited_memory_bfgs

result = limited_memory_bfgs(
    lambda x: float(np.sum((x - 0.25) ** 2)),  # one design in, one finite scalar out
    [0.9, -0.8],
    DesignBox([-1.0, -1.0], [1.0, 1.0]),
    gradient=lambda x: 2.0 * (x - 0.25),  # omit to use finite differences
)
print(result["status"], result["point"], result["counts"]["objective"])
```

A successful call does not mean a successful optimization.
Check `status`, `success`, and `feasible` before you use `point`.
Here only `status == "converged"` reports local stationarity. No nonlinear solver certifies a global optimum.

## Find a solution space

`optimize_box` grows a box, samples it, and trims the box to exclude the samples that violate a requirement.
A requirement is satisfied when its signed deficit is zero or negative.

```python
import numpy as np
from designoptrs import DesignBox, DesignEvaluation, optimize_box


def inside_disk(samples):  # one design per row: x1**2 + x2**2 <= 0.8
    return DesignEvaluation(np.sum(samples**2, axis=1, keepdims=True) - 0.8)


result = optimize_box(
    inside_disk,
    DesignBox([-0.1, -0.1], [0.1, 0.1]),  # initial box
    DesignBox([-1.0, -1.0], [1.0, 1.0]),  # design space
    options={"number_samples": 50},
    seed=7,
)
box = result["candidate_box"]
print(box.lower, box.upper, result["termination_reason"])
```

The box comes from finite samples. It does not certify that every design inside it is good.

## Capabilities

| Task | Entry point | When to use it |
| --- | --- | --- |
| Smooth bounded minimization | `limited_memory_bfgs`, `optimize_gradient` | Smooth objectives. L-BFGS stores no dense matrix, so it suits many variables. `optimize_gradient` supports Powell restarts and a choice of quasi-Newton updates. |
| Extend a sample | `halton_sample`, `sobol_sample` | Add points to a finite box without moving previous points. |
| Step selection | `strong_wolfe_search`, `approximate_wolfe_search`, `wolfe_conditions_svg` | Check decrease and directional derivatives. Plot both tests from the retained trials. |
| Curvature models | `trust_region`, `dfp_inverse_update` | Learn curvature from trial gradients, solve a dense ball model with `more-sorensen`, or inspect an inverse Hessian update. |
| Matrix-free curvature | `hessian_vector_product`, `trust_region` | Apply the Hessian to a direction. Select `gltr` to solve a reduced Lanczos model. |
| Symmetric systems | `bunch_kaufman`, `trust_region_secular_equation` | Count eigenvalue signs or choose a shift for a trust-region step. |
| Check a solver | `more_garbow_hillstrom`, `hock_schittkowski`, `maros_meszaros`, `pareto_reference_front` | Compare a solution with a known minimum or a trade-off front. |
| Scalar workflow | `solve` | One call with best-feasible selection, refinement, and feasible-start recovery around the chosen solver. |
| Projected directions | `truncated_newton`, `spectral_projected_gradient` | Use Hessian products or choose a spectral step from successive gradients. |
| Composite objectives | `proximal_gradient` | Minimize a smooth term plus a penalty with a known proximal operator. |
| Finite sample averages | `stochastic_gradient` | Train on batches and verify stationarity on the full sample. |
| Interpolation without derivatives | `cobyla`, `uobyqa`, `newuoa`, `bobyqa`, `lincoa` | Fit linear or quadratic models. Use `linear_constraints` for explicit affine rows in `lincoa` and `solve`. |
| Derivative-free local search | `pattern_search`, `nelder_mead`, `subplex`, `implicit_filtering` | Compare mesh adaptive polls, simplex subspaces and shrinking stencils. |
| Line minimization | `brent_search`, `powell_conjugate_directions` | Find a minimum along one direction or update a set of directions. |
| Partition a box | `dividing_rectangles` | Select promising boxes. A global gap requires a valid Lipschitz constant. |
| Grid search with local refinement | `simplicial_homology_global_optimization` | Compare neighboring vertices on a low-dimensional grid. A stable number of minima gives a heuristic stop. |
| Model-based search | `radial_basis_optimization`, `tree_parzen_estimator`, `random_forest_optimization` | Rank trials by interpolation, density ratios or predicted improvement. The last two accept integer variables. |
| Increasing resources | `successive_halving` | Compare designs at a low cost before promoting a subset. Hyperband runs several starting budgets. |
| Expensive tradeoffs | `multiobjective_bayesian_optimization` | Use ParEGO or expected hypervolume improvement. Above two objectives, the latter requires a sample count. |
| Subdivide a smooth domain | `stogo` | Rank boxes by sampled slopes and run local searches inside each box. The ranking gives no certificate. |
| Evolve mixed-integer designs | `optimize_population_domain("esch", ...)` | Recombine parents and replace coordinates with bounded Cauchy draws. |
| Explore basins | `simulated_annealing`, `basin_hopping`, `multistart` | Compare uphill moves, local endpoints or filtered starts under one evaluation budget. |
| Global search | `optimize_population`, `covariance_matrix_adaptation` | Try adaptive differential evolution, mixed-integer operators or covariance adaptation with restarts. |
| Nonlinear constraints | `optimize_constrained` | Inequality and equality residuals. Use feasible directions for inequalities, gradient projection for active constraints or conservative quadratic models for moving asymptotes. Penalty, barrier, augmented Lagrangian and sequential programming methods are also available. |
| Smooth nonlinear steps | `optimize_constrained` | Choose `interior-point` for a log barrier, `trust-region-sqp` for split steps, or `filter-sqp` to compare cost with violation. |
| Reduced-space steps | `optimize_constrained` | Use `reduced-hessian-sqp` for dense working sets or `generalized-reduced-gradient` for feasibility restoration. |
| Nonlinear interpolation | `optimize_constrained("cobyqa", ...)` | Build quadratic constraint models without derivatives. |
| Conic programs | `ConicProgram`, `solve_conic_program` | Combine nonnegative, second-order and positive semidefinite blocks. Check the returned gap or infeasibility certificate. |
| Integer linear programs | `branch_and_bound` | Mark integer variables explicitly. Compare branching with optional Gomory cuts. |
| Convex integer problems | `nonlinear_branch_and_bound`, `outer_approximation` | Supply exact derivatives and confirm convexity before using tangent bounds. |
| Nonconvex boxes | `spatial_branch_and_bound`, `Interval` | Use interval Hessian bounds for certification. Sampled curvature gives only an estimate. |
| Linear and quadratic programs | `simplex`, `solve_linear_interior_point`, `solve_quadratic_program` | Quadratic programs accept `method="active-set"`, `method="interior-point"` or `method="admm"`. Check the certificate separately from the splitting residuals. |
| Nonlinear least squares | `optimize_least_squares` | Fit residuals with a robust loss. Compare reflected steps with rectangular trust regions near bounds. |
| Linear least squares | `nonnegative_least_squares`, `bounded_least_squares` | Fit a matrix model with nonnegative or bounded coefficients. |
| Square equations | `powell_hybrid`, `broyden` | Find a root. A stationary residual above tolerance gives no success. |
| Expensive objectives | `bayesian_optimization` | Few evaluations are affordable. A Gaussian-process surrogate selects each next design. |
| Search a finite domain | `optimize_population_domain` | Use controlled random search, stochastic ranking, natural evolution, artificial bee colony or ant colony. |
| Several objectives | `pareto_search`, `pareto_search_domain` | Choose crowding, adaptive geometry, reference directions or aspiration points to guide survival. |
| Select tradeoffs | `strength_pareto_evolution`, `hypervolume_evolution`, `decomposition_evolution` | Compare dominance and density, exclusive volume or neighborhood scores. |
| Scalar subproblems | `scalarized_pareto_front`, `normal_boundary_intersection_problem`, `goal_attainment_problem`, `minimax_problem` | Estimate a front or study target values with a local solver. |
| Pareto analysis | `reference_directions`, `normalize_by_intercepts`, `hypervolume_contributions` | Compare coverage and individual contributions on a trade-off front. |
| Box solution space | `optimize_box`, `run_box_batch` | Independent ranges of good values for each variable. The batch runs and compares many cases. |
| Component solution spaces | `optimize_components` | Coupled variables, where one region per group of variables keeps more good designs than a box. |
| Product families | `optimize_product_family` | Decide which components several product variants share. |
| Requirements | `measure_to_deficit`, `MappedDesignEvaluator`, `score_deficits` | Convert model responses into signed deficits and rank designs. |
| Sampling | `sample_box`, `sample_latin_hypercube`, `sample_full_factorial`, `sample_rejection` | Seeded design samples. |
| Surrogate models | `Surrogate`, `Classifier`, `cross_validate`, `train_active` | Replace an expensive model, and choose where to sample it next. |
| Engineering models | `TrussModel`, `analyze_truss`, `differentiate`, `integrate_ode_runge_kutta` | Truss analysis, derivatives, and time integration inside your requirement model. |
| Box X-Ray | `XRayDomain`, `compute_xray_projections`, `XRaySession` | Two-variable projections of a solution box, without a desktop application. |
| Figures and files | `*_svg` functions, `write_gif`, `RunArchive`, `Workbook`, `read_csv` | SVG figures and GIF animations without Matplotlib, and the run archives and tables of DesignOpt. |

## Relation to DesignOptPy

[DesignOptPy](https://github.com/EduardoDellaNoce/designopt/tree/main/designoptpy) is the Python reference implementation.
The two packages are independent. Install either one, or both with `pip install designopt`.

- Where both support a feature, they use the same option names, choice names, status values, and result field names.
- The call style differs. `designoptrs` functions take callables, NumPy arrays, and option dictionaries,
  and return dictionaries and native objects.
- The random number generators differ. A seeded stochastic run gives different samples in each package.
- DesignOptPy has the larger feature set, the Matplotlib figures, and the Box X-Ray desktop application.

## Conventions

- Design arrays hold one design per row, as float64.
- Arrays are copied at every boundary: inputs, callback arguments, and results. Editing an array never changes native state.
- Real arrays accept Boolean arrays as numbers. Labels and masks require actual Boolean arrays.
  Scalar controls reject Boolean, complex, and string values, and integer controls reject fractions.
- An options dictionary overrides only the keys it names. An unknown key raises `ValueError`.
  Functions such as `box_sso_defaults()` return the complete defaults.
- Choice names, such as method names, ignore ASCII letter case and read `_` as `-`: `"Quasi_Newton"` names `"quasi-newton"`.
- Unrequested or unavailable data is `None`. NaN and infinity keep their numerical meaning.
- An input of the wrong type raises `TypeError`, and an invalid value raises `ValueError`.
  A numerical or evaluation failure raises `RuntimeError`, and a file failure raises `OSError`.
  A solver budget stop is a result with a status, not an exception. A callback exception propagates as the original object.
- An object that holds Python callbacks stays on the Python thread that created it.
  Callback-free calls on copied inputs, such as `sample_box` and `score_deficits`, release the global interpreter lock (GIL).
- Seeds drive a native ChaCha8 generator. They never change the NumPy or Python global random state.
- The package prints nothing and does not forward native log records to the Python `logging` module.
  Use the progress callbacks and the result records to follow a run.

## Documentation

- `help(designoptrs.optimize_box)` shows the contract of each function and class: inputs, domains, errors, and result fields.
- `designoptrs.contracts` describes the options and result dictionaries as `TypedDict` classes.
  The type stubs (`_native.pyi`, `py.typed`) let editors and type checkers read the signatures.
- The [DesignOptRs README](https://github.com/EduardoDellaNoce/designopt/tree/main/designoptrs#readme) lists the Rust crates.
  Their module documentation explains the theory of each algorithm.

MIT or Apache-2.0, at your option.
