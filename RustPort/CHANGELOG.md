# Changelog

## dev-del alignment

- Align statistical distance preparation with strict positive-definite and conditioning checks.
  Remove the degenerate-distance policy while retaining the optimized distance kernels.

## Performance continuation

- Reuse exact metric lanes, refine nearest-distance winners, and reduce guarded radial and Gaussian fitting work without changing search defaults.

## Unreleased

### Current dev-del workflow alignment

- Integrate applicable Python changes through `d63fbe1d` while preserving native optimized numerical kernels.
- Rename filter startup degree, Gaussian straddle acquisition, and mapping metadata records without compatibility aliases.
  Preserve numerical defaults, arithmetic order, and opaque callback metadata ownership.
- Add benchmark regime, output-name, and unit metadata without changing benchmark functions.
- Align region shape definitions and cut-redundancy policies with explicit search-quality tradeoffs.
- Align component-trimming order names and removed-row diagnostics. Retain native model-work limits and the full-pass default.
- Compute exact one-norm truss conditions using bounded blocks of inverse columns.
  Reject a numerically singular scaled stiffness. Preserve sparse factorization and response verification.
- Add stored-observation X-Ray workflows that use existing rows without evaluator or sampler calls.
  Keep stored trimming separate from model optimization and retain variable per-panel counts.
- Rename crash performance geometry to good geometry and remove its derived seed field.

### Latest dev-del behavior and folder alignment

- Store local qualification output under `.artifacts` and reports under `.agent-docs`.
  Update qualification tools, generated-source exclusions, tests, and documented commands together.
- Report failed elastic SLP subproblems as `NumericalError`.
  Retain the complete failed LP, its original status, and the last accepted physical observation.
  Keep inner solver limits separate from the outer evaluation budget.
- Include bound-width coordinate scales in simplex final primal-feasibility allowances.
  Preserve pivot decisions, exact recession checks, conservative nonfinite checks, and QP qualification.
  This tolerance agreement permits larger absolute residuals on wider domains; it does not bound native rounding.
  Use the same rule for linear callback qualification and exclude unrelated zero-coefficient coordinates from row normalization.
- Stage SVG output beside its destination before replacing an existing file.
  Preserve rendering and require an existing parent directory.
  On Unix, the published temporary file keeps its owner-only mode; destination permissions are not preserved.

### Shared native workflow contracts

- Own scoring and SSO policy names, constrained callback applicability, and named evaluation counters in native types.
  Use them from both binding paths. Preserve Python-specific behavior and the shared C++/Julia bridge.
  Keep numerical algorithms, search defaults, result fields, archive formats, and the C ABI unchanged.

### Learn Rust through the core crate

- Add separate Rust Basics Teaching (`RBT`) comments at selected core language mechanisms.
- Add an ordered source roadmap covering ownership, borrowing, typed errors, traits, lifetimes, and compile-time choices.
  Preserve existing algorithm tokens and numerical documentation.

### C++ and Julia native interfaces

- Add a safe typed operation bridge and C ABI v1.0 for native numerical workflows.
- Add C++17 ownership wrappers, generated facades, callbacks, and two educational examples.
- Add the Julia package with sample-major array transport and scoped native callbacks.
- Preserve missing observations, native termination fields, first host failures, and copied structured error evidence.
- Add the foreign qualification lane with calculated dependency, unsafe-code, and C-symbol checks.
  Keep C++ compiler and Julia package qualification separate from Rust checks.

### Follow the updated dev-del numerical workflows

- Align box updates with retained-evidence merging and last-label precedence.
  Keep complete selected evidence while ranking proved box trials without full temporary construction.
- Reuse exact anchored box prefixes. Preserve search breadth and the allocation-free compensated measure kernel.
- Add row-wise box volumes, prepared immutable evaluator conversions, and granular trimming timing summaries.
  Report actual membership/construction work and unavailable timing explicitly.

### Final geometry and family integration

- Add evidence-defined envelopes, pending hull lifecycle, local facet tolerance/scoring, cadence-controlled pruning,
  optional cached measures, and rounded comparison resolution with separate reconstruction admission.
- Avoid temporary exponent vectors for unit-weight box measures. Preserve compensated widths, reference division, and final rounding.
- Apply declared family product domains, independently qualify starts/final proposals, retain call-local conclusive summaries,
  requested-entry counts, and executed batch options. Remove persistent-cache and collector-cap interfaces.
- Keep nested merit row/batch limits separate from physical callback accounting and preserve late objective work.

### Numerical behavior and result evidence

- Preserve zero-attempt availability and actual attempt counts for supplied local analytic gradient and Hessian callbacks.
  Keep numerical derivative completion and physical callback work counts unchanged.

- Use relative custom-stencil steps by default. Add coordinate scales, independent bounds, fitted per-sample layouts,
  exact nonzero-weight probe selection, and sequential derivative scaling. Preserve undefined classification metrics as NaN.
- Screen surrogate mapping models with independent trusted ranges and explicit skipped-row masks.
  Correct sign-dependent worst-case weighting without changing deficit labels.
- Add outward-infinite point bounds, total-row budgets, per-channel stencil admission, separate callback batches, and observation witnesses.
  Admit real endpoint objectives before combined constraints; retain objective work after later residual denial.
  Completed physical infeasibility changes nominal Converged/Optimal to Infeasible in both status and solver_status.
  Budget denial preserves the nominal solver stop and prevents success.
- Update local derivative and line-search decisions, Powell-damped BFGS, elastic SLP, shifted-curvature SQP,
  and the artificial-variable moving-asymptotes solver. Preserve method-specific numerical evidence.
- Adopt target population defaults and reuse decisions. Retain planned/evaluated population availability and final archive qualification.
- Retain explicit Bland pivots for internal geometry distance LPs independently of the public Dantzig default.
  Keep endpoint certificates and work limits unchanged. Preserve unavailable capped leanness measures and primary NotRun evidence.
- Separate SSO stopping facts, retained evidence, growth-update reasons, optional geometry changes, and independent purity estimates.
  Add verified family decisions and observable batch case limits.

### Constrained endpoint repairs

- Honor true custom MMA stops at completed infeasible endpoints; retain feasibility in the default objective-change rule.
- Separate finite pole-interior MMA callback probes from returned selections constrained by move and artificial-variable bounds.
- Return NoRepresentableProgress for rounded pole/move-bound collisions before constructing a subproblem.
- Reserve recovery's required final residual row and allow later restarts after inner merit limits when physical capacity remains.
  A recovery-satisfying observed probe stops further restarts, including after a custom inner own-limit error.
- Return NumericalError at the accepted endpoint when internal physical derivative evidence is unavailable. Preserve callback exceptions.
- Keep accepted objective and residual witnesses during fresh final feasibility queries.
  Require accepted-witness and fresh feasibility together; either infeasible verdict prevents success.
  This conservative stateful-callback rule explicitly extends the target's fresh-only feasibility field.

### Predictive models and learning

- Fit Gaussian outputs independently with default kernel/trend selection, profiled trends, original-unit standard deviations,
  unconstrained log-coordinate BFGS, complete reduced-family recovery, and actual per-output fitting evidence.
- Require strict GP likelihood decrease and full-step convergence evidence; check the last accepted gradient.
  Use response-unit variance tolerances, mean-only family scoring, observed-start reuse, and truthful undecodable-candidate counts/failures.
  Document up to 60 trial likelihood calls per stalled iteration. Keep the amplitude-aware prediction extension disabled.
- Replace feature-count stepwise selection with hierarchical partial F-tests.
  Add epsilon-insensitive random-feature regression and explicit automatic regression-factory search.
- Add polynomial feature-byte admission, roundoff-tolerant generalized weights, and scaled regression metrics.
- Use predicate-aware classifier resume, default SVM search, independent pre-update model snapshots,
  productive-update counts, route-specific empty-round policies, and dimension-based omitted regional sample counts.
  Remove obsolete learning caps and mutable acquisition-state interfaces.

### Applications and numerical display

- Apply configurable quadrotor voltage speed bounds and retain compact speed decisions.
  Reject finite invalid truss design properties by row while preserving call-level malformed-input errors.
- Add continuous-area stiffness studies, signed cycloid endpoint errors, analytic crash boxes, and independently qualified UAV seeds.
- Keep raw primary X-Ray deficits, typed numeric channels, schema-3 sessions, exact work plans, and independent input limits.
  Remove obsolete execution/output caps. Keep the two-million-row projection-request admission and cooperative deadline.
- Add candidate-region slices with explicit grid admission, authoritative membership labels, and documented interpolation limits.

Local native, fresh-wheel behavior, static, and package checks qualify this integrated source separately.
Performance evidence distinguishes unchanged work from changed algorithms and unavailable comparisons.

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
- Prepared family assignments, controlled continuous-search adapters, call-local conclusive summaries,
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
- Retire the Python positive-label radial growth helper and its centroid/step result interface.
  Use the supported region evidence and expansion lifecycle in maintained callers.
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
- Qualify a stalled quadratic-program endpoint with the existing original-model KKT checks.
  Require no proposed recession ray, an unchanged full tangent step, and no material multiplier release.
  Keep tolerance values and completed-step counts unchanged. Failed guards retain `NoRepresentableProgress`.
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
- Keep default family SQP refinement available when exact box bounds are the only constraints.
  Use genuine empty nonlinear channels and retain independent raw-cost and physical qualification.

### Further numerical performance

- Use guarded squared-difference reductions for ordinary pairwise norm matrices, retaining stable decision and extreme-value paths.
- Use checked kernel-ridge linear algebra and private radial prediction products with numerical fallbacks.
- Use bounded Gaussian covariance panels and blocked triangular solves while retaining scalar/custom predictor behavior.
  These changes permit validated floating-point rounding differences and preserve the mathematical methods and search policies.
