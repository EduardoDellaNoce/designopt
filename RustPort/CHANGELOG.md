# Changelog

## Performance continuation

- Reuse exact metric lanes, refine nearest-distance winners, and reduce guarded radial and Gaussian fitting work without changing search defaults.

## Unreleased

### Performance

- Interleave independent pairwise norm reductions while keeping each pair's stable arithmetic and ordered errors.

- Reuse validated distance inputs, temporary storage, and angular row data within batch queries.
- Reuse planar cut directions within batch classification. Preserve arithmetic order, errors, selections, and work counts.

### Added

- Modified Lloyd relaxation with finite Voronoi vertices, a native planar Delaunay route,
  bounded higher-dimensional reconstruction, optional history, and actual geometry work counts.
- A covariance-optimizer callback for Gaussian-process fitting with controlled log-likelihood probes,
  explicit convergence status, and separate observed and reported work.
- Bayesian, mapping, and classifier learning adapters with configurable sampling and optimization,
  optional physical response channels, typed metadata, and independent snapshot providers.
- Grouped custom-stencil differentiation, stored-response reconstruction, condition diagnostics,
  mutable interpolation factories, sample evaluation modes, and richer fixed-variable setup.
- Callback coefficient recovery and independently sampled validation for native linear/quadratic programs.
- Typed constrained derivative, subproblem, line-search, move-limit, convergence, and inner-optimizer providers,
  plus standalone reciprocal moving-asymptote subproblems.
- Full optional line-search traces and scalar-aware counted derivative callbacks.
- Constrained and integer domains, callbacks, operators, and sampling policies across population families.
- Automatic component phase planning and bounded changed-region comparisons.
- Independent cut, component, and pass rankings plus whole-component trimming callbacks,
  with lazy geometry measures, immutable cumulative limits, and explicit reserved work.
- Custom region providers with detached mutable work, frozen history, optional certified membership bounds,
  opaque trimming descriptions, and explicit registry-based restoration.
- Two-ray, random-pool, and optimized regional surrogate candidates with actual predictor work.
- Resumable scheduled learning with custom initialization, fit/update policies, typed acquisition state,
  independent snapshots, and actual evaluator and predictor counts.
- Explicit model-selection fold plans and mutable scalar losses with original-order held-out predictions.
- Independent training and diagnostic validation weights, including direct quadratic residual matrices,
  two-axis observation filtering, and explicit generalized-fitting support for trainable models.
- Direct BFGS Hessian updates and scale-aware negligible-step diagnostics.
- Prepared family assignments, controlled continuous-search adapters, explicit reusable caches,
  and native CSV/XLSX batch configuration.
- Bounded spreadsheet literals, paired training-workbook import, staged export rollback,
  layered scientific graphics, sampled level geometry, and 3D scene/truss views.
- Weighted box measure policies with explicit positive underflow and unavailable-arithmetic signals.
- Selectable X-Ray sampling, declared collaborator-input provenance, and display-only currentness handling.
- Finished X-Ray job records with independent final progress and error evidence, preserving the existing result-only poll.
- Create the standalone Rust workspace and optional Python binding boundary.
- Checked numerical contracts, requirement conversion and scoring, mutable mappings, explicit sampling,
  finite differences, fixed-grid Runge-Kutta integration, filtering, and geometric operations.
- Native point solvers with bounded local search, population methods, Pareto search, linear and quadratic
  programs, least squares, physical feasibility recovery, penalty/barrier, augmented Lagrangian,
  sequential linear/quadratic programs, and moving asymptotes.
- Target-aware objective scalarization with checked signed weights, target precedence, linear/quadratic/worst-case
  aggregation, and optional selected-term diagnostics.
- Box and component solution space workflows, native regions, explicit partial-work evidence,
  product-family design, and batch statistics.
- Mutable requirement ranking callbacks and checked custom exclusion permutations for box workflows.
- Prediction-domain trust, explicit physical-fidelity policy, nested actual-leaf-work caps,
  and controllable-variable compensation with exposed native search policies.
- Native surrogate models, uncertainty-aware prediction, weighted validation, acquisitions, and active learning.
- Native GP covariance/trend callbacks and independent stepwise linear feature selection per output.
- Structured design grids, classification metrics, advanced Latin controls, hybrid hit-and-run sampling,
  stored-value derivative reuse, and explicit pooled statistical distance preparation.
- Explicit integer-domain and constraint handling for differential evolution and direct sampling.
- Sparse truss analysis with rigidity, conditioning, equilibrium, and model rejection evidence.
- Bounded run archives, exact numerical array exchange, native workbook value tables, CSV, and SVG plotting.
- Quadrotor physics and fleet costs with caller-supplied catalogues read from CSV facet files.
- Native X-Ray engine, session/workbook exchange, command-line workflows, and optional desktop rendering.
- NumPy interfaces over selected numerical workflows and native learning/application examples.
- Python support-vector and logistic classifiers with copied predictions and native diagnostic evidence.
- Native Bayesian point optimization, global compensation, crash-workbook, and bead-descent applications.
- A mapped beam optimization recipe with separate physical model and solver callback counts.
- Explicit-coordinate SVG histories that preserve actual iteration spacing and missing-value gaps.
- Component sample and padding schedules, phase row budgets, source phase and growth policies,
  auxiliary shape evidence, consolidation reuse, and configurable leanness.
- Explicit compensation witness ranking, preserving the performance default and exposing physical-violation priority.
- A local Rust qualification command with automatic source/dependency discovery and separate check groups.
- An explicit qualification build directory for short Windows linker paths and reusable sequential builds.

### Fixed

- Reject reused live callback and estimator models across cloned and reentrant fits,
  preserving retained validation models and their recorded training data.
- Keep exact positive-sample centroids stationary during radial region growth.
  Form exact binary offset numerators before normalization, preserving small real directions without tolerance cutoffs.
- Require exact nominal evidence before reporting zero convex distance or complete containment.
  Unsupported planar model conversion returns unavailable arithmetic instead of a false geometric proof.
- Reject finite response-margin overflow before surrogate candidate fallback ranking.
- Preserve historical learning observations outside a narrowed proposal domain.
- Retain the final learning checkpoint independently of empty-round history and trace retention.
- Preserve counted positive-infinity rejection values in original constrained derivative contexts.
- Preserve defining planar offsets through cancellation and charge fixed-point geometry reconstruction against cell limits.
- Recover callback coefficients from represented in-bound probes and preserve both symmetric quadratic cross terms at extreme scales.
- Use the source 100-iteration trust-region default; this reduces the previous native 200-iteration allowance.
- Restrict Levenberg-Marquardt acceptance thresholds to values below 0.25 so rejection increases ordinary damping.
- Preserve unevaluated scalar records, phase labels, and working intervals in custom line-search traces.
- Preserve projected-gradient evidence when subtracting a derivative step would round back to the current coordinate.
- Preserve model rejection through lower-only and inactive mapping requirements.
- Keep overflow-safe box convergence checks and post-leanness trimming evidence truthful.
- Preserve bound-feasibility evidence at extreme scales and reject uncertain QP recession certificates.
- Attempt representable small Newton steps when endpoint optimality checks fail.
- Omit fixed coordinates from moving-asymptotes reciprocal arithmetic and pole checks.
- Preserve small planar projections, family constraint tolerances, and translated batch variance.
- Retain numerical candidate failures during model selection and use stable large-alpha GP covariance.
- Use observed-response normalization for direct uncertainty validation and absolute weighted ridge objectives.
- Verify exact affine direction signs separately from finite-point tolerances before returning recession certificates.
- Require a reliable feasible origin before classifying a linear or quadratic program as unbounded.
- Reject complex and Boolean Python numerical scalars before conversion can discard their original types.
- Distinguish malformed Python prediction input from numerical prediction failures.
- Preserve exact constant-target validation scores and exclude zero-weight rows from constant detection.
- Report unavailable component change arithmetic and initial geometry work limits without false zero measures.
- Preserve missing component measures through batch summaries and maintained tutorial output.

### Further numerical performance

- Use guarded squared-difference reductions for ordinary pairwise norm matrices, retaining stable decision and extreme-value paths.
- Use checked kernel-ridge linear algebra and private radial prediction products with numerical fallbacks.
- Use bounded Gaussian covariance panels and blocked triangular solves while retaining scalar/custom predictor behavior.
  These changes permit validated floating-point rounding differences and preserve the mathematical methods and search policies.
