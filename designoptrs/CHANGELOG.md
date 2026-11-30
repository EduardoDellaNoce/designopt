# Changelog

## Examples crate location

- `designopt-examples` moved from `crates/designopt-examples` to `examples` and has `publish = false`.
  The workspace members are `crates/*` and `examples`. See `examples/CHANGELOG.md`.
- **Breaking:** `designopt-applications` is now the module `designopt_examples::applications` of the examples crate.
  It is example material for the UAV lessons and is not published. See `examples/CHANGELOG.md`.

## Native SVG figures, second pass

- `designopt-plotting`: default figure size 640 by 480 pixels; new `box_history_svg` and
  `surrogate_residual_svg`; one-based interval rows and box keys; chips under labels on lines.
- `designopt-plotting`: new `surrogate_calibration_svg` (coverage calibration curve of Gaussian
  predictions with the sampling band of a calibrated model).

- `designopt-plotting`: `PlotOptions::color_label` and `PlotOptions::equal_aspect`; named scatter
  categories (`ColorCategory`) and box labels; step lines for best-so-far histories
  (`HistoryLine`); diverging colors for signed heatmaps; numerical box axes in 3D scenes;
  histograms on the diagonal of scatter matrices. `heatmap_with_colorbar_svg` is removed (use
  `color_label`). See `crates/designopt-plotting/CHANGELOG.md`.
- `designopt-examples`, `designopt-xray`, `designopt-python`, and the Python package follow the new
  signatures.

## Native SVG figure appearance

- `designopt-plotting`: light theme (white background, dark serif text) instead of the dark theme,
  and the color roles of DesignOptPy in the new public `style` module. Legends sit above the axes,
  ticks are nice numbers without e-notation, equal-scale figures share one tick step and fit their
  content, and count notes name their items. Interface additions: `Series2d::dashed`,
  `Scene3d::legend` (`SceneLegendEntry`, `SceneSymbol`), `CandidateSliceData::envelope` and
  `fixed_variables`. See `crates/designopt-plotting/CHANGELOG.md`.
- `designopt-examples`, `designopt-python`, and the Python package follow these colors and the new
  `dashed` key.

## Performance audit, wave 2D

- 17 changes from the performance audit: `designopt-sso` 3, `designopt-bridge` 9, `designopt-python` 4, `designopt-regions` 4, `designopt-core` 3, `designopt-point` 2, `designopt-xray` 12, Python package 4, `designopt-surrogate` 2, `designopt-examples` 8. Each crate CHANGELOG lists them under "Performance work from the audit of 2026-11-11".
- 6 changes keep every output bit-identical. 5 add an option or interface whose default keeps the present behavior. 6 change a result signal by default:
  - `designopt-sso`: Added `FamilyOptimizationOptions::reuse_evaluated_costs` (default `true`).
  - `designopt-regions`: Convex comparisons also skip the distance program of a source vertex that keeps a margin of `rho` inside every bound and half-space of a box, pending-hull or planar target (`a.s + rho * |a|_1 <= b`).
  - `designopt-point`: Result signal: a guarded-tableau result of solve_linear_program is Optimal only when every caller row also holds within feasibility_tolerance times the row's own scale abs(b) + abs(A)*abs(x).
  - `designopt-xray`: Interface change: `Projection` is now `{ pair, performance_active, rows: PanelRows }`.
  - `designopt-sso`: Add `trim_box_until(samples, viable, orders, candidate, options, stop)`.
  - Python package: `run_box_batch` and `run_component_batch` prepare the case limits once and warn from the native stream's limit diagnostics.

## Performance audit, wave 2C

- 43 changes from the performance audit: `designopt-point` 14, `designopt-bridge` 11, `designopt-regions` 9, `designopt-python` 5, `designopt-sso` 7, `designopt-core` 1, `designopt-examples` 9, `designopt-surrogate` 4, `designopt-xray` 4, `designopt-io` 1, `designopt-truss` 3, Python package 1, workspace and wrappers 2. Each crate CHANGELOG lists them under "Performance work from the audit of 2026-11-11".
- 9 changes keep every output bit-identical. 17 add an option or interface whose default keeps the present behavior. 17 change a result signal by default:
  - `designopt-point`: Result signal: each direct-sampling batch record (`brute_force_sampling`, `brute_force_sampling_with_domain`, `brute_force_sampling_with_callbacks`, and the bindings) keeps in `population` only the rows of its own batch, no earlier rows.
  - `designopt-point`: Result signal: `pareto_search` and `pareto_search_with_domain` compare the hypervolume reference-point length with the first evaluated objective vector and return the input error there.
  - `designopt-point`: Add `PenaltyOptions::reuse_observations` and `AugmentedLagrangianOptions::reuse_observations` (default `true`): answer the one-row inner start request at the accepted design and an exactly known inner endpoint (equal to the accepted design, the latest observation, or the lowest-merit inner row) from stored observations.
  - `designopt-point`: Result signal: after a zero step, or an SQP merit search rejected at step zero, the final stationarity check of SLP and SQP reuses the central derivatives of the last iteration instead of sweeping them again at the same design.
  - `designopt-point`: Result signal: `NonlinearConstraints::bound_only` is checked once at the start of a solve: the first residual request calls the callback, counts one constraint row, and validates the empty widths; later requests, also the fresh final check, use empty residuals without a call or a budget reservation.
  - `designopt-point`: `solve_linear_program` uses a pivot tolerance.
  - `designopt-regions`: Result signal: `CandidateRegion::inside_labels` returns the labels of `classify` with the input errors and the errors of the label arithmetic only.
  - `designopt-bridge`: `CandidateRegion.contains` returns the labels of the score-free `inside_labels` path.
  - `designopt-sso`: With `apply_leanness = Always`, the built-in trimmer, and `retain_trimming = false`, a component iteration no longer measures the trimmed regions before leanness.
  - `designopt-core`: Added `label_deficits`, the sign labels of `score_deficits` without scores, weights, or policies.
  - `designopt-surrogate`: Result signal: an omitted `ray_count` of `sample_limit_line_search`, `sample_exploration_line_search`, and a scheduled `line-search` selector now resolves to the new `default_ray_count(d, mode)` = `max(1, floor(default_candidate_count(d) / r))`, with `r = LIMIT_RAY_PREDICTION_ROWS = 85` for limit sampling and `r = EXPLORATION_RAY_PREDICTION_ROWS = 84` for exploration.
  - `designopt-surrogate`: Result signal: the two-ray samplers predict each distinct ray start once and give its membership to both directions.
  - `designopt-surrogate`: Result signal: kernel ridge with a linear kernel, or a polynomial kernel with `coefficient >= 0`, and `alpha` in `[1e-50, 1e50]`, now first tries a checked Cholesky solve with the checked-inverse certificate.
  - `designopt-surrogate`: Result signal: radial-basis models with a Gaussian or inverse multiquadric basis and no tail now first try a checked Cholesky solve.
  - `designopt-xray`: Configuration stamps identify stored observations by a digest instead of their values.
  - `designopt-examples`: UAV step 6 stream layout (result signal: seeded GA results of the frame, ESC, battery and propeller change against the previous layout; the motor keeps its streams): GA run `r` of component `c` uses ChaCha8 stream 2^33 + c*2^32 + r (`metaheuristic_stream(random_seed, component, run)`, new signature), so a run keeps its stream when `--metaheuristic-runs` changes.
  - workspace and wrappers: C++ wrapper (cpp/CHANGELOG.md): Value::contains reads only the matching record entry through dopt_value_record_get instead of reading every key through keys().
- C++ wrapper (cpp/CHANGELOG.md): Value::contains reads only the matching record entry through dopt_value_record_get instead of reading every key through keys(). Results do not change. Result signal: the live_values diagnostic counts fewer child tokens after contains (1 instead of one per record entry).
- Julia wrapper (julia/DesignOptRsWrapper/CHANGELOG.md): Each C symbol address lives in its own slot, which __init__ fills, so a C call reads its address without a table lookup (about 10 to 15 ns less per call). Statuses, errors and release behavior do not change.

## Performance audit, wave 2B

- 25 changes from the performance audit: `designopt-core` 2, `designopt-bridge` 3, Python package 2, `designopt-truss` 1, `designopt-point` 1, `designopt-regions` 2, `designopt-sso` 4, `designopt-surrogate` 9, `designopt-python` 1, `designopt-examples` 3, `designopt-xray` 3. Each crate CHANGELOG lists them under "Performance work from the audit of 2026-11-11".
- 2 changes keep every output bit-identical. 20 add an option or interface whose default keeps the present behavior. 3 change a result signal by default:
  - `designopt-examples`: UAV product family: one random stream per product in step 2 (result signal, breaking).
  - `designopt-examples`: UAV step 6: one random stream per GA run (result signal, breaking).
  - `designopt-xray`: Changed the plot meshes of the window: good dots, the white disks of opaque outlined dots, and the white disks under an emphasized class are now drawn as egui prerasterized-disc quads (4 vertices) instead of feathered polygons (16 or 32 vertices).

## Performance audit, wave 2A

- 32 changes from the performance audit: `designopt-point` 5, `designopt-bridge` 16, Python package 11, `designopt-regions` 3, `designopt-sso` 6, `designopt-core` 4, `designopt-surrogate` 10, `designopt-python` 9, `designopt-examples` 3, `designopt-xray` 9, `designopt-plotting` 1, `designopt-io` 1, `designopt-applications` 1. Each crate CHANGELOG lists them under "Performance work from the audit of 2026-11-11".
- 9 changes keep every output bit-identical. 18 add an option or interface whose default keeps the present behavior. 5 change a result signal by default:
  - `designopt-surrogate`: Kernel-ridge, radial-basis and polynomial predictions now run in row blocks of at most 16,384 query rows.
  - `designopt-surrogate`: Added `PredictionModel::predict_mean`.
  - `designopt-bridge`: Result signal: `predict(latent=True, outputs=...)` now conditions only the requested outputs.
  - `designopt-io`: Add `read_xlsx_sheet(path, limits, SheetSelection::{First, Named})`, which decodes only one sheet after the same file-level preflight.
  - `designopt-core`: Result signal: `integrate_ode_runge_kutta_with_outputs` reuses the model output that the first stage of each interval returns at the stored interval start (first node zero, matching time bits).

## Performance audit, wave 1

- 244 changes from the performance audit: `designopt-point` 52, `designopt-sso` 38, `designopt-surrogate` 37, `designopt-regions` 27, `designopt-core` 19, `designopt-truss` 4, `designopt-plotting` 3, `designopt-applications` 1, `designopt-io` 4, `designopt-xray` 16, `designopt-examples` 7, `designopt-bridge` 14, `designopt-capi` 4, workspace and wrappers 6, Python package 2, `designopt-python` 10. Each crate CHANGELOG lists them under "Performance work from the audit of 2026-11-11".
- 142 changes keep every output bit-identical. 36 add an option whose default keeps the present behavior. 66 change a result signal by default:
  - `designopt-point`: CMA-ES carries the floored eigensystem of each covariance update to the next generation and applies the inverse square root by two matrix-vector products.
  - `designopt-point`: Result signal: the MMA subproblem Newton step eliminates the smaller diagonal block (Schur complement) and solves a `min(n, m)`-square system with LU instead of the dense `(n+m)`-square system.
  - `designopt-point`: Result signal: `solve_linear_program` removes the equations and weights of rows with a basic slack before the dual SVD; the weight of such a row is exactly zero.
  - `designopt-point`: Result signal: the active-set QP takes the reduced Newton step from a Cholesky factorization when a shifted Cholesky factorization certifies clearly positive reduced curvature; otherwise it keeps the eigenvector path with its per-direction checks.
  - `designopt-point`: Result signal: SLP solves the violation-only elastic LP only in a trial whose weighted step leaves linearized violation above the tolerance.
  - `designopt-point`: Result signal: SQP takes the endpoint of an accepted native merit search from its last sample instead of evaluating it again.
  - `designopt-point`: Result signal: the barrier step adaptation estimates only the inequality Jacobian.
  - `designopt-point`: Result signal: the MMA interior-point loop computes pole distances, weighted coefficients, and approximated rows once per state, keeps only the equality rows as affine rows, and uses a scaled sum of squares for the backtracking residual norm (with the infinity and NaN results of `hypot`).
  - `designopt-point`: Result signal: without multipliers, a start gradient, and an evaluation budget (exterior penalty), the final feasible-direction check runs its LP first and estimates the start gradient only when the measure exceeds the unscaled threshold.
  - `designopt-point`: Levenberg-Marquardt computes the Jacobian rank from singular values only and reuses it for rejected trials.
  - `designopt-point`: Result signal: with equal gradient and Hessian steps and no derivative callbacks, `trust_region` reads the gradient from the axial Hessian samples, so each new design saves 2n objective rows.
  - `designopt-point`: Result signal: a golden-section search whose final interpolated step equals an already sampled step reuses that sample instead of calling the objective again.
  - `designopt-point`: Result signal: native line searches inside the gradient methods, projected L-BFGS and Gauss-Newton snap trial points to reached faces exactly as the solver endpoint, so an accepted trial needs no second evaluation.
  - `designopt-point`: Result signal: `finite_difference_gradient` and `finite_difference_jacobian` without a known center no longer evaluate the center for central stencils, whose center weight is zero.
  - `designopt-point`: Result signal: the quasi-Newton active-set direction applies the Schur complement of the inverse matrix to the free gradient with vectors instead of forming the reduced matrix.
  - `designopt-sso`: Result signal: with `ComponentCutRanking::ViableThenMeasure`, no custom rankers and no dynamic regions, the proposals of one target step share the pass geometry and the peer-component measures.
  - `designopt-sso`: Result signal: component leanness skips a box or hull proposal whose removal mask repeats an earlier mask of the same target and component.
  - `designopt-sso`: Result signal: single-pass component trimming stores no exact-mask proposal lists, also with several orders.
  - `designopt-sso`: Result signal: an accepted hull cut whose membership came from its trial region keeps that region as its final update, because a hull update ignores the trial flag.
  - `designopt-sso`: Grouping, commonality validation, and family optimization store the empty core of a linear-program certificate: when the rows that carry the certificate come from fewer regions, that smaller subset is tested with its own common bounds and, when certified, stored as certified infeasible, so its supersets are pruned without a search.
  - `designopt-sso`: The Chebyshev program of `polyhedral_intersection` is solved by constraint generation above `max(2 f, 8)` rows: it starts from the box-face rows and adds the most violated rows until the point meets every row or a certificate of the solved rows passes.
  - `designopt-sso`: The Chebyshev program uses `t = -s` and minimizes `-t`, so the simplex starts at a feasible point and skips its feasibility phase.
  - `designopt-sso`: `random_compatible_groups` calls the physical filter by member-count level, from the highest down, and stops at the first level with a passing row.
  - `designopt-sso`: Family assignment solves reuse the coverage score, membership, and physical residuals of each group block when the solver asks again for the same block values; `FamilyOptimizationOptions::reuse_group_evaluations` (default true) turns this off for a physical callback whose repeated calls differ.
  - `designopt-sso`: The common-design search tests the physical constraint on pooled witnesses in ascending rank order and stops at the first passing row; the selected witness is unchanged for a deterministic callback.
  - `designopt-sso`: The common-design search classifies each solver point once and reuses the classification and the signed score for the objective, residual, and membership requests at the same point (the latest `2 d + 2` points).
  - `designopt-sso`: Grouping and family calls keep the classification of each block of retained rows and known designs in each native region, and every subset search reuses it; searches with a dynamic region classify again.
  - `designopt-sso`: The native sequential quadratic programming path of family subproblems reuses its width-probe residuals for the solver's first residual request at the start; the request is still counted.
  - `designopt-sso`: A repeated search of a subset that ended as a search miss reuses its stored linear-program evidence inside one grouping or family call; the new `FamilyDiagnostics::linear_program_reuses` counts it.
  - `designopt-sso`: The Chebyshev program has variables only for free coordinates.
  - `designopt-surrogate`: Add `PredictionModel::predict_mean_selected` and `predict_latent_mean_selected`.
  - `designopt-surrogate`: Add `PredictionModel::predict_latent_selected`.
  - `designopt-surrogate`: Skip pattern-search poll rows that the box clamp puts back onto the incumbent, in `optimize_acquisition` and the native sampling optimizer.
  - `designopt-surrogate`: Compute built-in Gaussian-process training distances as a direct sum of squared scaled differences when every square is a normal float.
  - `designopt-surrogate`: Reuse the training-pair distances of the covariance build in the Gaussian-process likelihood gradient, and visit each symmetric pair once.
  - `designopt-surrogate`: Form the Gaussian-process likelihood gradient only when the optimizer requests it.
  - `designopt-surrogate`: Reuse the acquisition prediction of a batch for the predicted-region constraint of the same batch in constrained exploration sampling.
  - `designopt-surrogate`: Stop the nearest-training scan of a maximin candidate once it cannot exceed the best distance.
  - `designopt-surrogate`: Reuse the cached profiled fit when a native BFGS start returns its last evaluated point, instead of factoring it again.
  - `designopt-surrogate`: Form the inverse covariance of the likelihood gradient from the Cholesky factor with triangular structure: forward substitution from each diagonal row and a lower-triangle product.
  - `designopt-surrogate`: Skip the unused pool prediction of distance exploration without a predicted region.
  - `designopt-surrogate`: Keep the Jacobian and the gradient of the current point after a rejected Levenberg-Marquardt step in `NonlinearSurrogate`.
  - `designopt-surrogate`: Compute radial-basis distances as a direct sum of squared differences when every difference is zero or in `[2^-500, 2^500]`, and keep the scaled `hypot` norm otherwise.
  - `designopt-surrogate`: Form the generalized-least-squares weight root by scaling eigenvector rows instead of multiplying by a dense diagonal matrix.
  - `designopt-surrogate`: Stop the SVM hyperparameter search when the best pooled score equals the largest possible score.
  - `designopt-surrogate`: Fit the default quadratic `NonlinearSurrogate` response with its exact constant Jacobian instead of central differences.
  - `designopt-regions`: Planar `sampling_box()` solves each bound program by constraint generation: it starts with the box rows and adds the cut rows that its minimizer violates.
  - `designopt-regions`: Planar growth moves each stored redundancy witness with its plane instead of discarding it.
  - `designopt-regions`: Convex comparisons skip the distance program for a source vertex that is also an exact target vertex, because its distance is exactly zero.
  - `designopt-regions`: Hull facets in two and three coordinates use closed-form normals (the edge perpendicular, or the cross product of the unit edges) instead of a singular-value decomposition.
  - `designopt-regions`: The first program of a planar redundancy proof or bound, which has only the unit box, uses its closed-form minimum instead of the simplex method.
  - `designopt-regions`: The preliminary hull fit of a mixed-label update classifies only the earlier rows that are still labeled inside.
  - `designopt-core`: Test each coordinate-descent swap of a Latin design by its exact change in centered discrepancy.
  - `designopt-core`: Let `differentiate` send the complete stencils of consecutive samples in one model call, up to `evaluation_batch_size` rows.
  - `designopt-core`: Probe the two rays of a hit-and-run directional move in shared predicate calls of one or two rows.
  - `designopt-core`: Locate each new planar Lloyd site by walking across triangles from the last created triangle instead of scanning all triangles.
  - `designopt-plotting`: Merge consecutive fully accepted cells of one grid row into one rectangle of two triangles in 2D candidate slices.
  - `designopt-io`: Write run-archive arrays in chunks of 8,192 values instead of one 8-byte write per value, and reserve the known entry size when decoding.
  - `designopt-xray`: The window builds and moves the marker mesh only for projections that the scrolled view shows.
  - `designopt-xray`: The edited-field marks, the class-table note, the Values from Plot hint, the optimization state in Post-processing, and the enablement of Save figures and data use the last throttled input comparison of the window, not a new comparison in each frame.
  - `designopt-xray`: `compute_stored_trim` takes the `JobControl` of its job.
  - `designopt-examples`: Beam point recipe: with `reuse_last_design`, a request whose height equals a response retained by `minimize_beam_mass` now reuses it after the last-design check (result signal: `BeamPointWork::physical_rows` falls and `cache_hits` rises, 70/46 to 54/54 in `application_beam_point`, where other changes of this release also remove 8 of the 116 solver requests; solver results are unchanged).
  - `designopt-examples`: UAV seed repair: new option `SeedRepairOptions::reuse_repeated_designs` (default false; enable it only for a deterministic evaluator).
  - `designopt-examples`: `AssignmentCostSearch` reuses the observation of any of the last `2n+2` distinct designs, not only the last one (result signal: family objective and constraint evaluations, classification cells and continuous-search histories fall, by 17 to 43 percent of the objective evaluations in a box-family measurement; without an allowance, designs and costs are unchanged; with a finite allowance, as in `fast_first_run`, the search continues further and can return cheaper designs, for example the fast-first-run component costs of the motor and the frame).
  - workspace and wrappers: C++ interface: `Callback::scalar` passes a `RealView` on the borrowed native argument storage instead of a copied vector.
  - `designopt-python`: python/CHANGELOG.md: - Consecutive `cost` and `family_constraint` calls with the same assignment receive the same immutable `AssignmentScheme` object.
- C++ interface: `Callback::scalar` passes a `RealView` on the borrowed native argument storage instead of a copied vector. The view lasts for that invocation only, as before. Result signal: the `live_values` diagnostic read inside a scalar callback is one lower.
- Julia wrapper: Dense `Array{Float64}` inputs pass without a Julia-side copy, and native arrays decode with one copy through a type-stable function barrier.
- Julia wrapper: Object property access uses a class member index built once at initialization.
- Julia wrapper: The callback trampoline reads concretely typed callback state.
- Workspace CHANGELOG.md: - The dev and test profiles compile all dependencies (ndarray, nalgebra, faer, rand, and others) at opt-level 3. Workspace crates stay at opt-level 0 with debug assertions and overflow checks, so a debugger still shows every algorithm step. Results do not change. Tests, plain `cargo run`, and the qualification behavior group run faster. The first dev build takes longer.
- Workspace CHANGELOG.md: same entry as EXA-01.

## dev-del alignment

- Align statistical distance preparation with strict positive-definite and conditioning checks.
  Remove the degenerate-distance policy while retaining the optimized distance kernels.

## Performance continuation

- Reuse exact metric lanes, refine nearest-distance winners, and reduce guarded radial and Gaussian fitting work without changing search defaults.

## Unreleased

### Follow-up round: figures, choice names, and staged renames (breaking)

- `designopt-core`: `rename_staged` and `retry_staged_rename` retry a staged rename that Windows refuses for a short time
  (access denied or sharing violation; waits of 1.91 s in all). `designopt-io`, `designopt-plotting`, `designopt-examples`,
  and `designopt-xray` publish their staged output through them; on other systems the X-Ray bundle export keeps its
  earlier retry. The new `choice_names` module states one rule for choice names: ASCII letter case and `-` against `_` do
  not count, and nothing else changes. Every choice parser of the native crates, the Python binding, and the bridge uses
  it; records keep the canonical names, and errors list them. Results do not change for a spelling that was accepted before.
- `designopt-plotting` (breaking): figure shapes with the golden ratio (`FigureShape`, `figure_size`; the default figure is
  640 by 396 pixels), PNG copies at twice the SVG size, and end-name stacks that stay inside the figure. 3D figures write
  the style of a surface group once, skip the hidden back faces of closed surfaces (`SvgPlot::hidden_back_faces`; the
  triangle counts keep their meaning), and give the axis names beside the box the room of their width. A static region
  figure of the 36-coordinate truss study shrinks from 16.8 MB to 5.4 MB.
- `designopt-examples` (breaking): `gif-export` is a default feature. A spatial rotation writes one GIF of 150 frames at
  half size; figures without region layers also keep their 150 SVG frames. Figure sizes follow the shapes, and
  `PANEL_SIZE` keeps the size of the figures that keep theirs. The smallest UAV figure size is 384 by 320 pixels.
  A figure whose PNG copy at twice the SVG size exceeds the raster limits gets the largest scale that fits
  (`designopt_plotting::png_fitting_scale`), so every UAV figure size also works with PNG copies.
- `designopt-point` (breaking for the callback type): a custom Bayesian acquisition receives the shared model of its
  record (`&Rc<dyn SurrogateModel>`). The Python binding therefore runs the built-in fit, with its warm start, for a
  callable acquisition, and no longer rejects that combination.
- `designopt-xray`: the choice values of an X-Ray configuration follow the choice-name rule when they are read.
- `designopt-python`, the Python package, the bridge, C++, and Julia follow these changes; the Python binding exposes
  `hidden_back_faces` and `closed_surface`. See the crate CHANGELOGs for every entry.

### Truss figure names and the wave-2 Python figures (breaking)

- `designopt-plotting`: the `TrussData` and `TrussPlotOptions` fields take the DesignOptPy names (`node_positions`,
  `connectivity`, `cross_section_areas`, `element_response`, `node_displacements`, `minimum_linewidth`,
  `maximum_linewidth`, `show_bar_numbers`). Results do not change. See `crates/designopt-plotting/CHANGELOG.md`.
  - `designopt-python` and the Python package follow the new names, rename the `history_xy_svg` line values to
    `"line"` and `"stairs"`, and expose the new figure options, the point-optimization figures, the animation writers,
    the hull, palette, azimuth-turn, truss-structure, and component figures, and the new X-Ray and batch-table options.
    See `crates/designopt-python/CHANGELOG.md` and `python/CHANGELOG.md`.
  - `designopt-python` and the Python package also expose the SSO run-history and comparison views, the region-state
    evolution figures, the box scene, the styled projection with its style records and the X-Ray projection style, and
    the batch comparison and sensitivity figures with their folder-name and identifier rules.
  - `designopt-python` and the Python package also expose the population stage views, the Bayesian frame and history
    views, the surrogate section and top-down learning-progress figures (with Python prediction callables), and the
    cross-validation and classifier training figures. Results do not change.

### Shared option, evidence, and reason names with DesignOptPy (breaking; result signal)

- `designopt-core`: `relative_step` is `use_relative_step_size` in the stencil and differentiation
  options, and `need_sized_batch` uses the DesignOptPy rule (opt-in `adaptive_batch_size` only).
- `designopt-regions`: `RegionSamplingOptions::maximum_proposals` is `maximum_evaluations`, and
  `batch_size` is `maximum_refill_batch_size`.
- `designopt-sso`: `CommonDesignOptions::physical_linear_inequalities`, the `PolyhedralEvidence`
  fields `row_count`, `solver_status`, and `core`, and the common-design reasons `DisjointBounds`,
  `CertifiedInfeasibleSubset`, `LinearProgram`, and `LinearProgramCertificate`.
  See the crate CHANGELOGs for the result signals.
  - `designopt-bridge`, `designopt-examples`, `designopt-python`, and the Python package follow the new
    names. The Python package also exposes the wave-1 native options, result keys, and functions
    (see `python/CHANGELOG.md`).

### Portable toolchain instructions (documentation)

- `PORTING.md`, `qualification.md`, and the guides of `designopt-core`, `designopt-examples`, and `designopt-point`
  no longer name a personal Cargo folder or a fixed dated `.artifacts` folder. The setup commands add
  `%USERPROFILE%\.cargo\bin`, where the rustup installer puts `cargo`, to `PATH` for the current process.
- User-facing commands no longer set `CARGO_TARGET_DIR`, so Cargo builds into its default folder `designoptrs/target`.
  The `designopt-surrogate` guide no longer refers to a shared build directory. `CARGO_HOME = .cargo-home` is marked
  as an optional repository-local registry cache. The `xtask` launcher build names `designoptrs/target` with
  `--target-dir`, and the snapshot build uses `.artifacts/<YYYY-MM-DD>_snapshot-build` with the current date.
- Logs and results go to a new `.artifacts` folder named `YYYY-MM-DD<-HH-MM-SS>_descriptive-name`, or to a run folder
  below `RESULTS`. Statements about historical logs in disposable `.artifacts` folders are removed.
- `PORTING.md` states the toolchain requirement (current stable Rust and a platform linker; on Windows,
  `x86_64-pc-windows-msvc` with the Microsoft C++ build tools) and the version that local qualification uses
  (Rust 1.99.1). Code, `xtask`, and results do not change.

### Examples save their results and show their figures (breaking)

- A plain `cargo run --bin NAME` of a `designopt-examples` binary now saves into the new run folder
  `RESULTS/NAME/YYYY-MM-DD_HH-MM-SS` below the current folder and records its console lines in `Console Output.txt`.
  A binary with figures also saves its SVG files there, writes the figure index `index.html`, and opens it once in the
  default viewer without waiting. A viewer that does not start prints a note and does not fail the run.
  The folder time is UTC, because the standard library cannot read the local time zone; DesignOptPy uses the local time.
  Before, a plain run wrote no file. Numerical results, result signals, and default study sizes do not change.
- Every binary accepts `--no-save` (write no file) and `--output DIRECTORY`, which now names the parent of the run folder
  (breaking). Binaries with figures also accept `--no-show` (save, but do not open the viewer). `--diagnostics` is
  unchanged. The X-Ray binaries export their bundle into a new subfolder of the run folder.
  `application_crash_workbook` loses `--headless` (breaking): a plain run computes without a window, and `--gui` opens
  the native window instead of the figure index after the run folder is complete. See the `designopt-examples` changelog.
- `designopt-xray` retries the rename that publishes a bundle export when Windows briefly refuses it ("Access is
  denied"). Plain runs of the X-Ray example binaries now reach this export. See the `designopt-xray` changelog.
- `designopt-examples` replaces `LessonOptions` with `RunOptions`, `RunOutput`, `Capabilities`, and the `say!` macro
  (breaking, no alias).
- `designopt-plotting` gains the standard-library `output` module: `create_run_folder`, `create_run_folder_at`,
  `write_gallery_index`, `open_in_default_viewer`, and `GALLERY_INDEX_FILE`. Plot functions still open no window;
  `open_in_default_viewer` starts another program only when a caller asks for it.
- The `export_gallery` and `scientific_gallery` examples of `designopt-plotting` lose their positional output folder
  (breaking). A plain run saves into `RESULTS/<example>/<timestamp>`, writes `index.html`, and opens it.
  `--output DIRECTORY` sets the parent folder, and `--no-show` keeps the viewer closed. They write no console record.
- Qualification: the new package metadata `binary_default_arguments` lists the opt-out arguments that every executed
  binary receives first, before its `binary_arguments`. The runner records them with the step arguments.
  `designopt-examples` declares `["--no-save"]`. The rule of `qualification.md` changes from "a binary run without
  arguments writes no file" to "a binary run with its declared opt-out arguments writes no file and needs no interaction".
- This entry supersedes the statement "A default run still writes no file" of "Examples: default runs use the study
  configuration".

### Pareto search: archive stall is the convergence test, and a hypervolume target gives success (result signal)

- Result signal, superseding the earlier `Stalled` entry of this release: the Pareto archive stall is the convergence test of the
  search again. It reports `Converged` (public status `converged`), `is_convergence` true, and success for a nonempty feasible archive,
  in `designopt-point`, the bridge, and Python, as before. `solver_status` stays `archive_stall`. Rule: each solver reports its own
  convergence test as converged, also a stall-type test; the documentation states that the stall checks only that the archive
  stopped changing and proves neither a complete front nor Pareto stationarity.
- New `hypervolume::pareto_hypervolume` (staircase sum for two objectives, hypervolume by slicing objectives for more, exact
  power-of-two scaling against underflow, `None` on overflow and when a scaled distance or a slice product falls below the normal
  range, where measure can be lost) and `ParetoSearchOptions::hypervolume_target` (default `None`).
  A reached target stops the search with `ObjectiveThreshold` and success. The constrained form recomputes the hypervolume on the
  checked archive and reports `final_objective_threshold_failed` when removed rows lower it below the target.
  See the `designopt-point` changelog.

### Region geometry (result signal for 9 or more coordinates)

- The automatic rounding allowance of planar membership, the planar proposal slack, the planar witness check, hull membership,
  and catalogue membership uses the factor `max(10, d + 2)` instead of 10, for `d` coordinates. It exceeds the forward
  rounding bound `gamma_(d+1)` of a `d`-term projection in every dimension, so a point exactly on a plane is retained.
  Labels with at most 8 coordinates do not change.
- Add `CandidateRegion::inside_labels`. Corner box removal answers it with coordinate comparisons and no score matrix.
  Labels are bit-identical. Sampling, measures, purity, and component trimming use it.
- Add the opt-in planar `redundancy_rule = witness` (default `exact`, no change): it removes older cuts without a witness with
  no proof. Tradeoff: it can remove a cut that still bounds the region, so the region can accept bad designs.
- Add `CandidateRegion::membership_half_spaces` for planar and box regions. See the `designopt-regions` changelog.

### Solution spaces (result signal)

- `estimate_solution_space_purity` draws every validation row inside the region: a box directly, a component product one
  component at a time with `sample_region`. Every method gets all its draws. The `sampling_box` argument and `in_region_count`
  are removed (breaking), and `proposal_count` and `sampling_termination` are added. Validation records and printed purities change.
- The common-design search runs a linear-program intersection test last, when no witness was found and every region is planar
  or a box (`check_with_linear_program`, default true). A checked Chebyshev center is a witness, and a checked Farkas
  certificate proves emptiness (`CertifiedEmptyLinearProgram`). Search misses can become feasible or certified infeasible.
  `physical_linear_rows` adds an outer linear description of the physical constraint.
- Leanness applies the accepted cuts of planar and zero-detach corner components in one combined update after the last
  exclusion, with a containment check and a counted fallback to one update per exclusion. Regions do not change; new counters
  `combined_updates`, `per_removal_updates`, and `combined_update_fallbacks` reach the iteration records, results, and bindings.
- Component trimming stores exact-mask proposals only during unanchored passes. Every measured reuse came from those entries.
  See the `designopt-sso` changelog.

### Planar redundancy proofs, family allowances, and the UAV compensation step

- Planar redundancy proofs use constraint generation (`designopt-regions`): equal decisions in exact arithmetic, and component
  searches whose cost per iteration no longer grows with the cut count. Result signal: a cut that a failed full program kept
  without proof can now be proved redundant, so later regions can differ (one of four measured searches: measure +0.34 percent,
  sampled purity unchanged).
- Result signal: a family subproblem at its evaluation allowance keeps two evaluations for the checks of its start and its
  proposal, so it returns a checked design when it found one (`designopt-sso`). This reaches the bindings unchanged.
- The UAV product-family example runs the solution-compensation step 4 as an option. See the `designopt-examples` changelog.

### UAV product family: seven-step study and new requirements (result signal)

- The UAV examples require racer speed of at least 60 m/s (formerly 75) and surveyor hover time of at least 50 min
  (formerly 90), as DesignOptPy does. `application_uav_product_family` runs the product-family design study: seeds, box and
  component solution spaces, box and component family cost searches, a clique heuristic, a repeated genetic algorithm
  search, and independent designs from several starts, with a cost summary. The step-4 solution-compensation study is
  available with `--compensation` and is off by default.
- The racer box search had ended with `NoValidSample` because the example used the generic box budget (initial growth
  rate 0.1); the study budget (growth rate 0.01, 300 samples, 300 + 300 iterations) gives a valid racer box.
  See the `designopt-examples` changelog.

### Examples: default runs use the study configuration (result signal)

- A native example command without options runs the configuration of its lesson or study. Tests pass their own small budgets.
  The continuous-area study (a batch over division counts 1 to 4 and sample counts 100 to 500, 50 iterations per phase,
  1000 to 10000 padding rows, 1000 integration points, 1000 validation draws, with measure, tendency, and area figures), the UAV
  product family (the full seven-step study, see the next section), and tutorial 09 (100 samples, five
  and three iterations, library measure settings) change their default runs: counts, measures, and termination reasons change,
  and the runs cost more. Each study prints its budgets and accepts options that replace them; the README gives a fast first run
  and a relative run-time table. A default run still writes no file, because the qualification behavior group runs every
  featureless binary without arguments. The default continuous-area study is very long in the debug build, so the group runs that
  binary with `--fast-first-run`: the xtask runner reads program arguments from the new package metadata
  `binary_arguments` (see `qualification.md`). Superseded by "Examples save their results and show their figures":
  a default run now saves, and the group passes `--no-save --fast-first-run`.
- The UAV product family compares boxes one catalogue component at a time, searches one shared component design per largest
  overlapping group with the catalogue hull as physical constraint and its facets as linear-program rows, and checks each
  witness with every product model. Before, it read the overlap result of the first design coordinate only.
- The crash box starts at the bad tip design `[4.05e5, 4.05e5] N` and reports the exact good share of the box
  (`crash_xray::good_area_fraction`). The crash workbook accepts `--monitor N`. The population search exposes the swarm
  weights and velocity bound and explains order-2 stability. See the `designopt-examples` changelog.

### Documentation states no absolute run times

- Unreleased changelog entries, READMEs, and test documentation give measured run times as ratios against the former code or
  as qualitative words, because an absolute time depends on the computer and its load. Configuration values with time units,
  such as the default X-Ray deadline, stay unchanged.

### Benchmarks and examples

- Add the benchmark `MicroActuator3D-Log10Voltage`: output two is `log10` of the pull-in voltage, with the limit `2`.
  The good designs are those of `MicroActuator3D`. See the `designopt-point` changelog.
- The continuous-area study and the data-to-model binary use the new purity estimator. Their validation output changes.

### DesignOptRs product and interface names (breaking)

- The product is DesignOptRs, and its interfaces carry new names. The Python distribution and its import package are
  `designoptrs`, with the native module `designoptrs._native`. The Julia package is `DesignOptRsWrapper` (same UUID), and its
  library variable is `DESIGNOPTRS_LIBRARY`. The CMake project is `DesignOptRs`, and its exported target is
  `DesignOptRs::DesignOptRs`. Crate names, `designopt.h`, `designopt_c`, the C++ include folder `designopt/`, and the C++
  namespace `designopt` do not change. No alias keeps an earlier name.
  Earlier names, for migration: Python `designopt-rust` and `import designopt_rust`; Julia `DesignOptRust` with
  `DESIGNOPT_RUST_LIBRARY`; CMake project `DesignOptCpp` with target `DesignOpt::Cpp`.
- Documentation, comments, and tests state the reason for each default, rule, and expected value.
  Each default and rule keeps its value. Where agreement matters, the text names DesignOptPy.

### Batch tables and X-Ray workbooks use option names (breaking)

- Batch tables use the headers `id` and `reference_id` and the option names of DesignOptPy as columns, compared exactly.
  One Boolean `save_*` column per array replaces `SaveIterationData`. Direct columns replace the nested trimming, order, and
  sampler cells. Unknown columns fail even when blank. See `crates/designopt-sso/batch.md` and the `designopt-sso` changelog.
- X-Ray `Other Options` names are exact snake_case names, checked before the value. The writer no longer writes `batch_size`
  there. See the `designopt-xray` changelog.

### Batch-table and X-Ray workbook cells mean the same as in DesignOptPy (breaking)

- Batch tables: `number_samples` accepts a schedule vector, `growth_adaptation` `[]` selects `volume`, `maximum_batches`
  inside `candidate_sampler_options` must be a finite positive integer, `maximum_sampler_evaluations` `0` fails before model
  work, padding `[]` means no limit, and a shape type column no longer turns removed shape rows back on. See the
  `designopt-sso` changelog.
- X-Ray workbooks: `physical_feasibility_columns` and `optimization_options` use the shared spreadsheet literal grammar
  instead of JSON, the shared Other Options come only from the `Other Options` sheet, number text uses the shared number
  token, blank solution bounds use `DesignBox::interpolate`, and color letters use the Matplotlib values. See the
  `designopt-xray` changelog.
- Runtime messages of the C++ header, the C++ tests, `designopt-io`, and the Julia wrapper name DesignOptRs instead of DesignOpt.

### Rank-deficient hull trials are rejected, not unavailable

- Component trimming and leanness reject a hull proposal trial whose inside rows cannot span a full-dimensional hull.
  Such a rank-deficient trial has at most `dimension` inside rows, or rows that fail the rank test of a hull fit.
  The search skips the proposal and counts it in `rank_deficient_trials`. It does not record an unavailable trial,
  so it does not make the search incomplete and does not give the geometry-unavailable status.
- Theory: rank-deficient rows describe a point, a segment, or another set of zero measure. That trial geometry is well
  defined, but a hull region needs a positive volume, so it cannot represent it, and it can never be the best proposal.
  Calling it unavailable was a false signal. Real failures on full-rank rows keep the unavailable path.
- Seeded runs that ended with the geometry-unavailable status only because of such trials now continue.
  On the `component_hull_4d` settings (five seeds, ellipsoid deficit), every one of the 22 unavailable trials was rank-deficient.
  Seed 1 now ends with `IterationLimit` instead of `GeometryUnavailable`. Final measures and trimming construction counts are bit-identical.
- The rank test returns `ArithmeticUnavailable` when a difference or a singular value is not finite. Finite rows can still
  give an infinite singular value, for example ten rows at `(8e307, 0)` with `(0, 0)` and `(0, 8e307)`; that value lowered the
  computed rank, so the fit failed as `Degenerate` and the trial counted as rank-deficient instead of unavailable.
- With `fast_trial_membership`, the single-fit shortcut first runs the rank test of the skipped preliminary fit.
  Before, it could give a membership to a trial whose kept rows fail that test in trial order.
- New fields: `rank_deficient_trials` in `ComponentTrimResult` and `ComponentLeannessResult`, and
  `trimming_rank_deficient_trials` and `leanness_rank_deficient_trials` in `ComponentIterationRecord`.
  The bridge and the Python binding report them. See the `designopt-regions` and `designopt-sso` changelogs.

### Hull trial shortcuts become one option

- `HullRegionOptions::fast_trial_membership` (default false) puts the guarded and the single-fit hull trial shortcuts
  behind one option, as in DesignOptPy. The exact full update is the default. Trimming results count shortcut
  trials in `shortcut_trials`. See the `designopt-regions` and `designopt-sso` changelogs.
  The single-fit shortcut needs earlier evidence rows, so an ordinary one-fit trial is not a shortcut.
- A hull whose physical volume underflows or overflows keeps its fit and membership. Only `exact_measure` is unavailable.

### Active learning follows one rule

- Basic Bayesian uncertainty learning evaluates the novel maximum of each output in each round, as DesignOptPy and the Rust workflow do.
  It ranked raw deviations across outputs and kept one row. The extension and the bridge reject `batch_size` for it.
- The Bayesian workflow reports the default `batch_size`, not the start count.
- Exploration line search returns a numerical error for a chord point that is not finite, instead of clipping it to a box face.
- The extension and bridge `train_active` default `exploration_factor` to 0, as Python `train_active` does.
- The cascade-forward network also uses the Glorot uniform start. Its fits improved on every measured response.

### Surrogate speed and network start

- Support-vector regression uses LIBSVM's second-order SMO with a gap tolerance (`tolerance`, default 1e-6), not an exhaustive pair search.
  The release benchmark `svr_fit_500` became about 2000 to 4000 times faster. The option and diagnostic names change. See the `designopt-surrogate` changelog.
- Support-vector regression and both SVM classifier solvers certify convergence soundly: an exact equality residual,
  a compensated gradient with a stated rounding allowance, and a feasibility repair when only a bounded coefficient
  can absorb the residual. Five extreme inputs, one with underflowing kernel products, no longer report false
  convergence. Free coefficients are strictly inside their boxes. When every coefficient ends at a bound, the offset
  is the middle of the allowed interval only for an exactly zero residual, and otherwise the exact optimum's
  interval end. See the `designopt-surrogate` changelog.
- Networks start from the Glorot uniform rule with random biases. `network_fit_base` test RMSE fell from 0.198 to 0.076 (5-seed median).
- Gaussian-process prediction conditions each query alone with one forward substitution, and the guarded blocked predictor is removed.
  Results change by rounding only, and a query gets the same bits alone or in a batch.

### Simplex formulation follows DesignOptPy

- Give `solve_linear_program` the tableau of DesignOptPy: bound-width coordinate scales, lower-bound shifts, a split only for free coordinates, and row scales that exclude the right-hand side.
  The same pivot rule now follows the same pivots unless rounding separates them. See the `designopt-point` changelog for the behavior changes.
- `Optimal` now requires a verified finite dual lower bound. `Infeasible` now requires a certificate that holds on the caller rows. Uncertain evidence returns `NumericalError`.
- `solve_linear_program` reports `Unbounded` with the rule of DesignOptPy: an origin feasible within rounding and an improving recession direction on the caller model, whose row slopes have exact signs.
- `InfeasibilityCertificate::inequality_multipliers` now holds only caller inequality rows. The certificate has no bound multipliers.

### Agreement with DesignOptPy: bindings and X-Ray

The earlier point and SSO changes now reach the bridge, Python, C++, and Julia.

- **Names.** The bridge and the Python binding use these exact names, and the old names no longer parse. Runge-Kutta: `ForwardEuler`, `HeunMethod`, `MidpointRule`, `3rdOrder`, `4thOrder`, `3/8Rule`, `DormandPrince5Fixed`. Distance: `sqeuclidean`, `cityblock`, `seuclidean`. Gaussian selectors: `length_scale`, `signal`, `noise`, `shape`, without `kernel-scale` and `sigma`. Line search kind: `backtracking_search`. Bridge operation: `sampling`. Genetic assignment: `generations` and `crossover_fraction`.
- **Population status.** `status` has the Python names, such as `converged` and `evaluations_completed`. `solver_status` keeps the detail, such as `population_spread`. `PopulationStop::status` returns it.
- **Nonfinite policy.** Each constrained entry point takes `nonfinite_policy`, with `error` by default and `reject` for explicit rejection.
- **Derivative steps.** The bindings accept `jacobian_step` and `hessian_step`.
- **Direct sampling.** `initial_designs` is a brute-force option on the scalar and domain routes, and `direct` no longer takes it.
- **Barrier.** The method is `barrier`, and a callable `barrier_function` selects another barrier. A named inverse-barrier value does not exist, as in DesignOptPy.
- **SSO results.** Box iterations hold `number_good`, `number_physically_feasible`, and the interval sizes, and box results hold `domain_measure`. A custom box measure receives `None` for an unavailable fraction. An analytical region without a score and a box stays unavailable through a host wrapper.
- **X-Ray.** The default violation color is red. `read_xray_workbook` reads a blank color cell from its fill. The GUI and the worker run Optimize for stored rows with the stored defaults. A partial workbook `optimization_options` record keeps the defaults of its source for unset keys. A stored trim with every row valid reports zero passes. The CSV guard also covers leading spaces and line feeds.

### Agreement with DesignOptPy: point solvers and surrogate

These changes are in `designopt-point` and `designopt-surrogate`. The bindings keep compiling, and their full side follows.

- **Active-set stationarity.** Multipliers solve `W' lambda = -(g + H p)`, and acceptance applies the final small correction, as Python. A failed final certificate returns `NumericalError` instead of a further step. The Rust rounding floor and Householder QR stay.
- **Nonfinite model values.** A raw nonfinite objective or residual is an error at each solver callback boundary by default. `NonlinearConstraints::with_rejection` selects explicit rejection through `NonfiniteModelPolicy`. The family SQP adapter, the compensation rejection residual, and the beam point example select it. The genetic default changes from `PositiveInfinity` to `Error`.
- **Barrier selection.** `PenaltyMode::Barrier` and `barrier_function` replace `LogBarrier` and `InverseBarrier`. `PenaltyFunction::inverse_barrier` provides the inverse barrier. The bridge and the Python binding accept the method name `barrier`, and no longer accept `log-barrier` and `inverse-barrier`. Feasible start stays.
- **Barrier start.** The start gate applies only to a gradient inner solver. The default differential evolution can now reach the interior from an infeasible start.
- **Constrained population methods.** The largest tolerance-adjusted excess ranks infeasible designs. `euclidean-excess`, `sum-excess`, `violation_measure`, `violation_scale`, and `scaled_violation` are removed. `PopulationFeasibilityOptions::constraint_selection` selects `scalar-merit`; see the `designopt-point` CHANGELOG. Tradeoff: a run can use more evaluations than a scalar search, because infeasible objective agreement cannot stop it.
- **Scalar sampling.** `BruteForceOptions::initial_designs` runs first, inside the same budget. The option moves from `DirectSamplingOptions`.
- **SQP derivative steps.** `ConstrainedOptions::jacobian_step` and `SequentialOptions::hessian_step` are separate from `gradient_step`. Defaults stay.
- **Stationarity base.** With no residual rows, the base is the default constraint tolerance, so the relative threshold is `1e-3` instead of `1e-6`. Bound-only SQP can now report convergence where it reported `Stalled`.
- **CMA-ES.** Convergence is tested before the numerical range.
- **SQP step.** The subproblem step is clipped to the box before the merit search. A rounding-level outward component at an active bound limited the search to step zero and stopped Hock-Schittkowski 71 at an infeasible design.
- **SQP curvature.** Under the explicit rejection policy, a Hessian difference probe that meets a rejected design keeps the last curvature, initially the identity. The route no longer raises an error, and the merit search and the final check stay independent of this matrix.
- **Line search.** A parabola is not fitted through a rejected or clipped sample. The search takes the best sample. Golden-section ratio is `2-(1+sqrt(5))/2`. Line-search history retention no longer changes an SQP status.
- **Network defaults.** The network base is 10 hidden hyperbolic-tangent units, zero L2, L-BFGS, 1000 iterations, and standardized inputs and outputs, in DesignOptPy and DesignOptRs. A comparison on smooth responses favored it. The cascade network keeps its limit of 500 iterations.

### Agreement with DesignOptPy: SSO and regions

These changes are in `designopt-regions` and `designopt-sso`. The bindings keep compiling, and their full side follows.

- **Sampler stops.** An exhausted region sampler stops the run with `work-limit`, charges the attempted work, keeps the last accepted regions, and runs final leanness. The batch cap counts per component. `sample_rejection` returns `RegionError::SamplingLimit` with the counts.
- **Incomplete searches.** A dropped proposal sets the search incomplete, blocks convergence, and appears in the run status. Iteration leanness still runs. A trimmed or leaner region without an available measure keeps the last accepted regions, and the run continues.
- **Corner measure.** The exact cell measure selects the Monte Carlo estimate when its cell arithmetic is not representable. Tradeoff, as before: reported measures have no sampling error for small cell counts.
- **Rounding-level geometry.** A planar program row is scaled by the larger of its largest coefficient and its threshold. A hull projection starts at the first facet vertex, and the allowance uses the range of the hull points. The hull rank cutoff is `max(rows, columns) * eps * largest`. Comparison rounding sends ties to even. Each can change a result only within rounding.
- **Box measures.** `BoxMeasure` takes `Option<f64>`, and a lean box without rows has `None`. An invalid consolidation batch records its own measure before the trim.
- **Genetic assignment.** Mutation `1 / variants`, `crossover_fraction` 0.8, two children per pair, field `generations`, and the stall rule of Python. Next-level commonality patterns descend.
- **Batch tables.** One schema, compared exactly (see "Batch tables and X-Ray workbooks use option names" above). Requirement spaces are exactly `Omega0` to `Omega3`. `Inf` on a cap means no limit, and the text `none` is gone. Case identifiers compare exactly. A function column has no text form in Rust and is an error, as is `logging_level`.
- **Batch metrics.** Per-iteration series of DesignOptPy, normalized by the configured domain measure. A non-finite summary measure keeps the completed run, and the metric is `None`.
- **Analytical score.** A region without a score function and a box has NaN scores, which mean unavailable. A score-dependent family operation raises an error, and membership is unaffected.

### Rust audit remediation: qualification

- `xtask` passes `CARGO_TARGET_DIR` without the Windows prefix `\\?\`.
  With the prefix, `link.exe` stopped with `LNK1181: cannot open input file '.obj'` for the two example binaries with the longest names, in a deep result folder.
  The report still records the canonical path.

### Rust audit remediation: review round 2

- An omitted constraint tolerance no longer calls the residual callback before the solver starts.
  `NonlinearConstraints::with_optional_tolerances` applies `1e-6` to every row of the first counted residual evaluation, in `designopt-point`, the bridge, and Python.
  Before, this call stayed outside the solver counts and passed a zero budget. A population method no longer evaluates the midpoint of its bounds.
  The callback count now equals the reported count, and a zero budget makes no call. Each solver run sees one less residual call.
- Remove `ConstraintTolerances::default_for`. With an omitted tolerance, `tolerances` stays empty until the first residual evaluation, and `rows_known` reports this.
- SQP checks an initial multiplier seed after the first residual evaluation when the tolerance is omitted, because the row counts are unknown before it.
- `HitAndRunOptions` in `contracts.py` and `SSO_INTERFACES.md` declares `maximum_proposals`, `maximum_transitions`, and `retain_history`, and no longer declares `sampling`, which the parser rejects.
- `FamilyTermination` declares only the tags that the runtime returns. It no longer lists `classification-limit` and `search-miss`, and `SSO_INTERFACES.md` uses the hyphenated tags.
- `ComponentTrimResult` declares `unavailable_trials`. `SSO_INTERFACES.md` no longer promises `applied_box_components` or a construction cap.
- `NearestNeighborPath` declares the key `nearest-neighbor`, which the parser reads and the defaults return. Before, the declared key `nearest_neighbor` raised `ValueError`.
- Each of these values has one hyphenated spelling in `designopt-sso`, Python, C++, Julia, `contracts.py`, and the guides. Before, the contract declared the hyphenated form and the runtime rejected it or returned underscores. The old spellings no longer parse.
  `apply_leanness="end-only"`, `growth_adaptation="volume-conservative"`, `Surrogate("gaussian-process")`, `Surrogate("regression-factory")`, and the lazy measure requests `viable-volume`, `component-measure`, `total-measure`, and `weighted-measure`.
  Gaussian result tags `step-tolerance`, `numerical-failure`, `optimizer-converged`, `optimizer-nonconvergence`, `length-scale`, `rational-quadratic-shape`, `signal-standard-deviation`, and `noise-standard-deviation-offset`.
- Continuous Gaussian parameter selectors accept exactly `length-scale`, `kernel-scale`, `signal`, `noise`, `sigma`, `shape`, `all`, `auto`, `none`, and `off`. Before, the parser folded case and separators.
- Acquisition `terminations` report `step-tolerance` and `fixed-domain`, and uncertainty validation `status` reports `no-errors-observed`, in Python, C++, and Julia. Before, these values kept underscores.
- `contracts.py` types constrained `inner_result` and `inner_results` as `ConstrainedInnerResult`, which covers the differential-evolution and quasi-newton results that the runtime returns. `ComponentSsoOptions` scoring fields name the defined `DeficitScoringOptions`.

### Rust audit remediation: review round 1

- Component leanness decides proposal safety from final-update membership. A proposal without a mask or a helper applies with `trial=false`, and the first safe proposal reuses that update. Before, a proposal could pass on its trial geometry and then remove protected rows in its final update, while the run reported completion.
  A custom region now receives one `trial=false` call per such proposal instead of one `trial=true` call.
- The support-vector default `gamma` uses the population variance of the design entries, as scikit-learn `gamma="scale"` does. Before, it used their mean square, which differs when `standardize=false`.
- Python `optimize_constrained` applies the absolute tolerance `1e-6` to every residual row when both tolerance families are omitted. Before, this failed with "requires at least one residual".
- Corner growth moves the cuts of a region without evidence. Before, only the envelope grew. The grown region now holds its anchors as evidence.

### Rust audit remediation: point method names

- Every point method selector and method-name value uses the hyphenated spelling of DesignOptPy:
  `steepest-descent`, `conjugate-gradient`, `quasi-newton`, `modified-newton`, `gauss-newton`, `levenberg-marquardt`, `differential-evolution`, `particle-swarm`, `genetic-algorithm`, `covariance-matrix-adaptation`, `pareto-search`, `augmented-lagrangian`, and `golden-section` (line search `kind`).
  This covers `GradientMethod::as_str`, `ConstrainedCallbacks::supports_control`, the `method` argument and `method` result field in Python, C++, and Julia, and the population record `kind`.
- The constrained methods follow the DesignOptPy names `slp`, `sqp`, and `mma` instead of `sequential_linear_programming`, `sequential_quadratic_programming`, and `moving_asymptotes`. `penalty` and `augmented-lagrangian` are unchanged.
  DesignOptPy selects the barrier through the method `barrier` plus a barrier function. Rust keeps two selectors for it, `log-barrier` and `inverse-barrier`, and the recovery method is `feasible-start`.
- Direct sampling is selected with `sampling`, the Python solver name, instead of `brute_force_sampling`.
- Function and operation names (`quasi_newton`, `trust_region`, `find_feasible_start`, and others) keep snake case. Status, stop-reason, and phase values (`zero_length`, `outside_contraction`, `max_iterations`) keep the underscores of DesignOptPy.
- The old underscore spellings no longer parse.

### Rust audit remediation: bindings

- Bindings report native result names unchanged, with hyphens: `work-limit`, `iteration-limit`, `not-run`, and the others. Remove both `enum_name` rewrites.
  Native serialized enums use `kebab-case`, so a default record reenters as options. Python keeps `squared_exponential` and `rational_quadratic` for Gaussian kernels, and native kernels follow it.
  Point status and stop-reason names keep the underscores of Python's `OptimizationStatus`. Point method names use hyphens: see "method names" below.
- Hyphenate option values in Python, C++, and Julia: `per-row`, `max-distance`, `forward-euler`, `input-sites`, `standardized-euclidean`, `squared-euclidean`, `third-order`, `latin-hypercube`, `verify-all`, `input-order`, and the others. Component batch tables take the same names.
  The underscore spellings no longer parse.
- Remove the model-work ledger from all bindings: `model_work` keywords and results, `work_limit`, `partial_evaluation`, and the structured limit evidence. `NativeEvaluator` returns a `DesignEvaluation`, and `diagnostics` holds its row counts.
- Remove `maximum_candidates`, the strategy limits, `phase_policy`, `growth_policy`, `stop_on_pure_consolidation`, `search`, `certificate`, the family caps, `final_evaluation_source`, `initial_counts`, the coordinate compensation optimizer, and the removed selection entry points. `cross_validate` and `select_model` take `training_weights`, `diagnostic_weights`, and `plan` in their options.
- Add `optimize_components_from_box`, `leanness_ordering`, component `geometry_change`, component scoring and weight options, `reject_positive_infinity`, and the elite and stall options of the genetic assignment search. `initialize_component_regions` no longer takes `options`.
- The constrained inner solver takes `differential-evolution` and `quasi-newton` with a seed, and `None` selects the method default. Default penalty and barrier runs need finite bounds and give seed-dependent trajectories.
- A caller that omits both tolerance families gets `DEFAULT_CONSTRAINT_TOLERANCE` on every row of the first counted residual evaluation.
- Convert `CommonDesignResult.reason`, `SubproblemEvidence.reason`, the family method names, and compensation `status` and `solver_status` to native enums.
- Add the `svm` regression-factory family to both stacks, and `XRayDomain.from_stored_data` to Python.
- Add truss analysis and parametric truss batches to the shared bridge, so C++ and Julia reach them by the generic call. A rejected design has category `Evaluation` and the detail `truss_rejection`.
- Remove the ignored callback thread-safety flag. The C `flags` field is reserved and must be zero.
- `xtask` runs a behavior binary with its required features. The C header holds no hand-kept symbol count.

### Rust audit remediation: X-Ray and examples

- Positive infinity always rejects a row in X-Ray, also without an upper limit. Add `XRayDomain::from_stored_data`, a stored-data GUI, layered display categories,
  and the sampler ID `latin-hypercube`. `XRayConfig::optimization_options` is now optional. See `crates/designopt-xray/CHANGELOG.md`.
- Add six examples, teach steepest descent in tutorial 06, and reject unused lesson options. See `examples/CHANGELOG.md`.
- Add `designopt_io::workbook::read_xlsx_without_sheets`.

### Rust audit remediation: SSO

- Remove the model-work ledger and all work caps of `designopt-sso`. Budgets of designs are the only caps, and evaluators report row counts as metadata.
- Component trimming defaults to `Reduced`. Planar and corner proposals rank from masks, and accepted cuts apply once per trim, so detailed redundancy proofs run. Results can change.
- An unavailable trial drops only its proposal. A cut can remove the last viable row, and the run then reports `no-valid-sample`.
- Add independent leanness ordering, a custom component geometry comparison, and `optimize_components_from_box`.
- Multi-fidelity defaults to `TrustLowFidelity`. Compensation selects only starts and verified refinements. Remove the coordinate compensation optimizer and its options.
- Genetic assignment search defaults to population 10 and tournaments of 2, with elites and a stall stop. Batch streams return limit diagnostics.
  See `crates/designopt-sso/CHANGELOG.md`.

### Point inner solvers follow DesignOptPy

- Add `ConstrainedInnerSolver::DifferentialEvolution` (seeded `ChaCha8` stream, finite bounds required) and `ConstrainedInnerSolver::QuasiNewton`.
  `ConstrainedOptions::inner_solver` is now `Option<ConstrainedInnerSolver>`. `None` selects differential evolution for penalty and barrier, and quasi-Newton (300 iterations, objective tolerance `1e-12`) for augmented Lagrangian.
  Projected limited-memory BFGS stays available by choice and remains the feasible-start default.
  Default penalty and barrier runs now need finite bounds and give different, seed-dependent trajectories. Augmented Lagrangian trajectories change because the inner method changes.
- Add `DifferentialEvolutionOptions::validate`.
- Add the `Svm` family to the regression factory, with the Python `svm` search space (C, gamma, epsilon).

### Region geometry alignment

- Hull fits follow `normalize_variables`: the rank test uses physical or normalized coordinates and the usual numerical rank rule.
  Facets are built in evidence-box coordinates, so construction tolerances are relative to the evidence.
  A hull can now be unavailable for strongly anisotropic physical evidence, and available for small evidence in a large domain.
- Hull vertices exclude points that are not extreme. Rows that differ only in the sign of a zero merge.
- `trimming_trial_membership` takes the geometry policy, and the hull helper applies to unsorted and duplicate rows with one fit.
- Add `Region::has_exact_proposal_masks` and `Region::proposal_membership`: planar and corner trial membership from a mask without a trial region.
- Remove the classification-row accounting API, `TrimmingTrialWork`, and `GeometryWorkPolicy::maximum_candidates`.
  Remove the unused policy from `updated`, `planar_trimming_candidates`, and `corner_removal_candidates`.
- `sample_rejection` defaults to 1000 batches of the requested row count. An exhausted limit returns `WorkLimit` and no partial sample.
  `batch_size` is optional. A different proposal count can change the random stream and a seeded result.
- `HitAndRunOptions` holds `maximum_proposals`, `maximum_transitions`, and `retain_history`, and no longer holds unused sampling controls.
- Box scores divide by the width of the box, and a fixed coordinate uses its physical distance. This changes scores, not labels.
  An analytical region without a score function reports the box score.
- The automatic planar allowance is `10 * eps`, as in DesignOptPy, and no longer `32 * eps`. This can change a label on a plane by rounding.
- `PlanarCut::new` rejects normalization entries that are not positive.
- Planar pruning merges only exactly equal unit normals, and detailed proofs do the rest. A cut that retains the domain stays until growth or a detailed proof removes it, so later anchors can change.
- Planar growth moves each cut before its deletion test. An axis-aligned sampling box uses exact faces.
  Plane-direction growth uses the grown envelope without linear programs. Corner updates start the face search from the previous sampling box.
- An exact corner measure above `maximum_cells` selects the Monte Carlo estimate and no longer returns `WorkLimit`.
- An empty cut list on a fitted hull refits with the update rule, so it refreshes the evidence.
- One-dimensional planar proposals order the normals -1, then +1. An exact cost tie can therefore select another cut.
- `maximum_linear_program_iterations` is optional and grows with the program.
- Remove `format_version`, `executable_in_export`, and `portable_restore` from region exports and component metadata.
- A dynamic query no longer copies the snapshot. `DynamicRegion::new` still checks that a clone keeps the configuration.

### Rust audit remediation: core, truss, applications, IO, plotting

- Spell score-policy names with hyphens: `geometric-mean`, `euclidean-norm`, `worst-case`. Spell Lloyd termination names with hyphens too.
  The underscore spellings no longer parse. Bindings must send the hyphenated names. No `max` alias is added.
- Raise a numerical error when `sample_box_region` exhausts `max_iterations` or `max_proposals`. Return no partial sample.
  Remove `sample_rejection`, `RejectionSamplingOptions`, `SamplingTermination`, and `SamplingResult::termination`.
  Use `sample_box_region` with `BoxSamplingMethod::Uniform`. The defaults are 1000 batches and no proposal cap.
  Each batch proposes the target row count, shortened only by the remaining proposal budget. The fixed batch size of 1024 and the cap of 1,000,000 proposals are gone.
- Add `DeficitConversionPolicy::reject_positive_infinity`, as Python `DeficitConversionPolicy.reject_positive_infinity`.
  When set, every measure of positive infinity gives a deficit of positive infinity, whatever the limits.
- Remove `max_evaluations` from integration and hit-and-run. Remove `IntegrationTermination`, `IntegrationResult::termination`, and `HitAndRunTermination::EvaluationBudgetExhausted`.
  The grid length and `max_steps` already bound the work, as in DesignOptPy.
- Remove `ConditionEstimateKind`, `TrussResult::condition_estimate_kind`, and `TrussDiagnostics::refinement_steps`.
  Accept an infinite unscaled condition number as the estimate, set `conditioning_warning`, and keep the scaled rank test, as DesignOptPy does.
- Replace panic paths in region growth ordering, the hit-and-run step limit, and truss rigidity reuse.

### Rust audit remediation: point

- Set simplex defaults to 100 pivots and tolerance `1e-10`. Set active-set defaults to 100 iterations and tolerances `1e-10`.
  These are the DesignOptPy values. The sequential linear programming simplex keeps its tolerance of `1e-6`.
  A linear program that needed more than 100 pivots now ends with `MaxIterations`. Raise `max_iterations` to allow more pivots.
- Set the penalty and barrier default to 100 outer iterations. The augmented Lagrangian default stays at 50.
- Make `max_evaluations` an `Option<usize>` with default `None` for differential evolution, particle swarm, genetic algorithm, and Pareto search.
  The 100000-row cap is gone, as in DesignOptPy. Covariance matrix adaptation (100000) and brute-force sampling (1000) keep their caps, as in DesignOptPy.
  Make `PopulationFeasibilityOptions::max_constraint_evaluations` an `Option<usize>` with default `None` too.
- Compute `DEFAULT_GRADIENT_STEP` as `cbrt(EPSILON)`. The old literal differed in the last digits.
- Make least-squares `rank_tolerance` an `Option<f64>`. `None` uses `max(rows, columns) * EPSILON`, the NumPy `lstsq` rule.
  The old default of `1e-12` treated singular values between the new cutoff and `1e-12` as zero.
- Add `DEFAULT_CONSTRAINT_TOLERANCE` (`1e-6`). Hosts that omit tolerances use this one value.
- Replace the mutex inside `EvaluationLedger` with `Rc<RefCell>`. The ledger is single-threaded, like the callbacks.
- Sort with `total_cmp` in population and Nelder-Mead ranking, so a future change cannot panic.
- Rename review and alignment test files after the behavior they protect.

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
- Caller-catalogue quadrotor physics and fleet costs.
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
