# Change log

## Performance continuation

- Calculate independent Manhattan, Chebyshev, angular, and Mahalanobis pairs together. Refine competitive nearest-distance estimates to preserve scalar winners and tie order.

## Unreleased

- Interleave four independent Euclidean norm reductions within pairwise batches. Preserve each pair's arithmetic order, underflow checks, and first-error behavior.

- Reuse distance workspace in pairwise and nearest-point scans. Cache fixed variance roots and cosine/correlation row preparation within each batch. Keep stable scalar arithmetic, numerical errors, deterministic ties, and actual comparison counts unchanged.
- Fix false radial growth from exact centroid points in asymmetric positive populations. Use exact binary sums and `n * point - positive_sum` numerators before normalization, with no epsilon cutoff. Round the returned centroid to nearest `f64` with ties to even, preserve tiny real directions, and report unrepresentable nonzero direction components as numerical errors.
- Use incremental Delaunay triangulation for two-dimensional Lloyd geometry, with filtered exact-sign predicates, mesh certification, all-site circumcenter verification, and complete cocircular incidence.
- Add `LloydWork.triangulation_tests` to the bounded total work count. Keep exhaustive enumeration and its binomial preflight above two dimensions, with existing Lloyd defaults unchanged.
- Export the separate Lloyd implementation's configuration and evidence types, and document its explicit geometry, boundary, stopping, and work-limit policies.
- Add typed optional mapping results, callable feasibility precedence and defaults, and retained separate callback outputs without opaque Python storage.
- Add mutable surrogate mapping predictors with finite mean validation, absent-group defaults, original typed prediction evidence, and explicit metadata-retaining numeric bridges.
- Add source-backed opposite-label boundary selections, farthest-first selection, and multi-start nearest-neighbor path ordering with fixed supplied or pooled metrics and actual work counts.
- Add vectorized bounded-ray state-change searches with mutable predicates, optional evaluation traces, and explicit tolerance, iteration, and precision stop signals.
- Add unit-box radial positive-label growth with L1-normalized moves, unique sorted sample rows, and separately prepared nearest-positive relabeling geometry.
- Add caller-selected finite-difference stencil plans with grouped mutable model and evaluation-adapter callbacks.
- Add stored Jacobian and Hessian assembly with shared-base response reuse, Python step defaults, and optional evaluation traces.
- Preserve Hessian polynomial moments when pruning negligible stencil coefficients and validate physical offsets before callbacks.
- Add fixed-mask mapping construction and full-design bounds, initial-value, and component-index reduction.
- Add sample-axis classification membership reduction with retained test dimensions and undefined-population NaN ratios.
- Add functional design-space setup with per-variable node grids, fixed-support replacement, and expanded bounds, initial values, and component groups.
- Add source-aligned signal differentiation on validated uniform coordinate vectors, with shifted stencils and normal step-product checks.
- Add singular-value coefficient-conditioning diagnostics and expose ill-conditioning signals on custom-stencil results without global warning side effects.
- Add mutable custom interpolation factories with sorted support data and caller-defined real-array curves, without thread-safety or static-lifetime requirements.
- Add vectorized and per-row callback evaluation with finite sample-major outputs, retained trailing dimensions, and declared empty-batch shapes.
- Permit authoritative positive-semidefinite Mahalanobis inverse covariance under an explicit pseudoinverse policy, preserving its scale and legitimate null-direction distances.
- Add region-filtered uniform and Latin sampling with complete target-sized proposal batches, bounded iterations, explicit partial results, and separate region and candidate-quality evidence.
- Add finite weighted solver residual conversion with signed infinity placeholders, preserved raw deficits, and explicit overflow or nonzero-product underflow errors.

## 0.1.0 - 2026-10-22

- Add validated design boxes, uniform sampling, and mutable evaluator contracts.
- Add stable default deficit scores with inactive and rejecting infinity signals.
- Add signed measure conversion with explicit or automatic normalization and separate side weights.
- Add serialization for validated boxes and evaluations.
- Diagnose unrepresentable finite requirement deficits and scores.
- Add Latin hypercube and full factorial designs and budgeted rejection sampling with optional evidence.
- Add native response mappings, fixed-variable adapters, and mapped evaluators with optional diagnostics.
- Add separate geometric, Euclidean, and weighted worst-case score policies without changing labels.
- Add seven fixed-grid explicit Runge-Kutta methods, validated custom tableaux, held external inputs, and optional stage history.
- Return completed integration prefixes when derivative evaluation budgets end.
- Preserve positive-infinity model rejection under lower-only and fully inactive mapping limits.
- Validate supplied scalar factors and weights before expanding zero-column groups.
- Follow Python worst-case ranking weights and reject restrictive infinite limits as invalid configuration.
- Add polynomial finite-difference weights, shifted signal differentiation, bounded Jacobians, and mixed Hessians.
- Retain optional derivative evidence and complete-sample budget termination.
- Add low-pass, filtered-derivative, and Spencer signal filters with optional validated chunk continuation.
- Add box coordinates and signed classification, rotated ellipsoids, primitive shape constructors, and ellipsoid measures.
- Add stable relative box changes and prepared norm, statistical, cosine, and correlation distances.
- Add functional-variable mapping with fixed-node replacement and native shape-preserving cubic or linear interpolation.
- Add optional ODE auxiliary outputs evaluated at stored points, with separate output-evaluation counts.
- Preserve small finite endpoint differences in relative box changes and diagnose displacement underflow instead of reporting zero.
- Add independent mutable good-design and bad-design scoring callbacks with validated finite row-aligned outputs.
- Reject unaddressable sample matrix sizes and nonfinite custom-tableau weight reductions before numerical work.
- Add structured xy-indexed design grids with scalar output groups and optional typed metadata.
- Add binary confusion masks and classification metrics with explicit undefined-population NaN signals.
- Add strength-two Latin designs, candidate quality ranking, and bounded centered-discrepancy coordinate descent.
- Normalize tiny finite-difference nodes upward to preserve representable derivative coefficients.
- Add hybrid hit-and-run sampling with adaptive shell proposals, bounded initialization, distance thinning, and optional chain evidence.
- Distinguish predicate-budget exhaustion from unsuccessful initialization and retain completed sample prefixes.
- Add Jacobian reconstruction from stored response blocks with literal supplied weights and compensated product accumulation.
- Add strict and projected-face relaxed bounding boxes from finite labeled point clouds.
- Add unbiased pooled statistical distance preparation with explicit singular rejection, Euclidean fallback, or Mahalanobis pseudoinverse.
- Diagnose weighted-product and squared-distance underflow instead of returning false exact zero distances.

- Accelerate ordinary public Euclidean, squared, and standardized pairwise matrices with guarded squared-difference sums.
  Check safe input bounds once for contiguous batches. Preserve stable scalar/selection arithmetic, extreme errors, exact zeros, and counts.
  Ordinary floating-point matrix values can differ by validated rounding amounts.
