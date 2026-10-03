# Application programming interface (API) reference

## Reference by domain

- [Core](api/core.md)
- [Point](api/point.md)
- [Surrogates](api/surrogates.md)
- [Sso](api/sso.md)
- [Truss](api/truss.md)
- [Xray](api/xray.md)

## Public constants and type aliases

The API contract, the public input and result rules, includes the module-level attributes listed below.
A module-level attribute is a name accessed directly through its module.
A type alias is a reusable name for a declared type; a union accepts any listed alternative.
A callable is a function or object that can be called. A callback is a supplied function called by another operation.
The mkdocstrings renderer creates function and class headings but omits constants and Python Enhancement Proposal (PEP) 695 type aliases.
Therefore, list public module-level attributes in this table.
The repository-policy test group discovers exports, the names available to callers, without a manually maintained list of permitted test names.

| Public name | Contract |
| --- | --- |
| `designopt.core.arrays.BoolArray` | Boolean NumPy array type alias. |
| `designopt.core.arrays.FloatArray` | Floating-point NumPy array type alias. |
| `designopt.core.arrays.IntArray` | `numpy.int64` array type alias. |
| `designopt.core.io.SpreadsheetValue` | Safe spreadsheet-literal result type alias. |
| `designopt.core.plotting.SSO_COLORS` | Read-only semantic color mapping for solution-space optimization (SSO). |
| `designopt.point.workflow_contracts.SolverCallStyle` | Accepted custom-solver calling-convention literal alias. |
| `designopt.point.workflow_contracts.SolverFunction` | Normalized custom-solver callback alias. |
| `designopt.point.workflow_contracts.SolverOptions` | Solver-option mapping alias. |
| `designopt.point.workflow_contracts.SolverResult` | Accepted custom-solver result union alias. |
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
| `designopt.sso.family.search.PatternKey` | Standardized integer tuple identifying stored search results for reuse. |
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
