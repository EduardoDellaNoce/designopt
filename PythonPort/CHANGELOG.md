# Changelog

## Unreleased

- Local tests, static checks, and package checks now use `.artifacts` instead of `artifacts` for default run folders.
  Source selection, Ruff, and Git exclude `.artifacts`. Earlier output folders remain excluded.

- Performance: cut-region measure estimates reuse the native envelope volume within each request.
  Sampling, estimate values, confidence intervals, and work counts are unchanged.

- Test functions and fixtures follow the source documentation rules. Each test states the regression it prevents.
  Ruff now checks documentation presence in tests and `conftest.py` files.
- Geometry tests compare four region measures with their analytic values. The earlier Boolean expressions accepted any nonzero value.
- Optimization test helpers use immutable starting-point defaults and retain the same starting designs.

- Component changes. Each component changelog states the old behavior, the new behavior, and the reason.
  Changed interfaces have no aliases, so update callers together with the upgrade.
  - Core: see [packages/designopt-core/CHANGELOG.md](packages/designopt-core/CHANGELOG.md). Correctness fixes:
    Hessian stencil weights on scaled steps, configuration copies of container subclasses, run-archive link
    containment, the hit-and-run start over free coordinates, structured-array snapshots, and empty triangulations.
    New: one integer validator, `validate_integer`; samplers accept an integer seed as `rng`; `copy_generator`.
    Mappings are frozen, and `DerivativePolicy` moved to point. A lower limit of `+inf` or an upper limit of `-inf`
    raises `ValueError`, because no measure can satisfy it. Audit consolidation: `numdiff` derivatives default
    to relative steps and accept bounds; hull scores include the facet tolerance, and hulls return facet offsets; the
    degenerate-distance fallback is removed; `SurrogateMapping` screens trusted ranges; the worst-case scorers divide
    satisfying margins by their weights; `classification_evaluation_metrics` returns nine values. New: `box_measure`,
    filter continuation state, and `marching_tetrahedra`. Audit round 2: an explicit hull tolerance skips the unused
    automatic allowance, and `numdiff` checks only the fitted stencils, so a fully fixed call with an unusable
    requested stencil returns zero derivatives. Performance: `box_volumes` measures many boxes at once, and
    `Box.contains` tests membership without scores. `DeficitConversionPolicy` checks and prepares its settings at
    construction, so restrictive infinite limits fail there.
  - Point: see [packages/designopt-point/CHANGELOG.md](packages/designopt-point/CHANGELOG.md). Result signals:
    steepest descent, conjugate gradient, quasi-Newton, and modified Newton report `STALLED`, not success, when the
    objective-change stop fires away from a stationary point; budget stops are never a success; SciPy work limits
    map to budget statuses. Fixes: the conjugate-gradient recurrence with normalized directions, best-feasible
    selection, refinement merit, and SciPy history rows. Options name their generator `rng`; results record
    `initial_rng_state` and `elapsed_seconds`. The package root imports eagerly and no longer exports the plot views.
    Audit consolidation: SLP is the steered l1 exact-penalty method, MMA solves Svanberg's subproblem natively,
    SQP gains curvature policies and Powell damping, and every constrained method reports `STALLED` after a failed
    stationarity check. Every local method, `limited_memory_bfgs` and `trust_region` included, uses the relative
    projected-gradient test, and line searches accept only a strict decrease. Differential evolution, particle swarm,
    and the Bayesian surrogate use their canonical rules and defaults. `EvaluationBudget` has one `total` cap, and
    budget denials end every method with `MAX_EVALUATIONS` instead of an exception. The callback LP wrapper and the QP
    start repair use the native simplex. Audit round 2: least-squares
    solvers gain design bounds and a residual row budget (`LeastSquaresProblem.bounds`, `evaluation_budget`), and the
    numerical Jacobian reuses the known residual row; Gauss-Newton falls back to the projected negative gradient and
    uses the shared Armijo search; Nelder-Mead and CMA-ES accept constraints with a penalty merit, count
    constraint rows in `max_evaluations`, and qualify the returned design with the constraint witness of its
    accepted observation (`final_constraints`); Pareto search raises an owned error for an objective span above the float64
    range; a zero-length golden search reports its start as the rejected zero step; the descent test uses the plain
    dot product. SLP, SQP, and the augmented Lagrangian accept outward infinite bounds, and penalty/barrier passes
    them to its base optimizer; a failed SQP step subproblem gives `NO_FEASIBLE_STEP` or `NUMERICAL_ERROR` with
    `subproblem_failure`; the augmented Lagrangian uses the relative projected-gradient test. The simplex scales by
    bound widths, the simplex and QP report a checked
    `feasible`, and the callback LP and QP wrappers qualify the candidate with the true callback. Mapped workflows
    report `REJECTED_DESIGN` and `FINAL_FEASIBILITY_FAILED`, keep `solver_status`, and return `final_evaluation` in
    deterministic mode; the mapped Pareto workflow gains a noisy mode. Sampling stops at a budget denial, the Bayesian
    Gaussian process starts from data-based values, particle swarm accepts an initial-velocity sampler,
    and stop callbacks decide the status of their completed iteration.
  - SSO: see [packages/designopt-sso/CHANGELOG.md](packages/designopt-sso/CHANGELOG.md). Result signals:
    product-family infeasibility certificates use membership boxes, model-work counts belong to each operation and
    count each model row once, and sampler exhaustion ends a run with `WORK_LIMIT`. Rejected designs: the validity
    columns are removed and rejected rows carry `+inf` deficits; multi-fidelity sends `+inf` low-fidelity rows to
    high fidelity.
    `logging_level` uses the standard `logging` severities. Owner-approved removals: the component selector trio,
    the option aliases, and the X-Ray confirmation phrase and trusted destination.
    Audit consolidation: planar and corner regions are the domain, an envelope box, and their cuts, and a
    region initialized from a box is that box; measure estimates report Wilson intervals. Evaluation caps no longer
    set iteration limits, growth adapts once per batch, and `no-valid-sample` replaces `invalid-consolidation-sample`.
    Product-family searches use one `feasibility_tolerance`, a local score search, and no enumeration caps.
    `CompensationEvaluator` ranks witnesses in unit coordinates, `FastForwardEvaluator` screens trusted ranges, and
    X-Ray admission keeps only the total-sample cap. Audit round 2: one run-status vocabulary
    (`exploration-converged`, `consolidation-complete`, three cap statuses, and `termination_reasons`); explicit phase
    iteration limits take precedence over `maximum_iterations`; `save_geometry_change` keeps the boundary comparison
    as a diagnostic. Planar updates keep the envelope, the corner partition proof runs only at updates that add cuts,
    and `redundancy_batch_size` is removed. The family records share `stop_reason` with `"completed"`, and a
    conflicting common-design tolerance raises. Mapping-evaluator settings fail at construction. Candidate plots
    require `step_size` in `(0, 1]` and gain `maximum_grid_points` and `membership_batch_size`; X-Ray checks the
    total-sample rule at the projection request and drops its heuristic byte estimates. Performance: box-region fits
    test face projections by membership only, which about halves the cost of box component trimming. For the built-in
    `BoundingBoxRegion` only, evidence merges fit only the box and trial copies skip the evidence record; box trimming
    validates measure weights once. Box component trimming runs about 1.8 times faster again. Realistic SSO:
    box trimming measures all moves of a removal sample at once (3.5 to 4 times faster with 15 variables, about 1.6 times
    slower with 2), and box component trimming ranks proposals on `trial_membership` (619 -> 25 s on a 15-variable case).
    Behavior change: `trim_box` converts every `slack` with `float(slack)`, so its type no longer changes the interpolation.
    New: `TrimmingTimings` splits component trimming time into its propose, rank, and apply steps.
    Performance: an anchored box-trimming pass starts where its unanchored pass excluded the anchor (CarCrash2D
    settings 0.57 -> 0.35 s, 15-variable brachistochrone settings 1.55 -> 1.02 s), with identical results.
    Mapping evaluators check their deficit settings once, at construction (one-row evaluation 356 -> 211 microseconds).
    Box SSO times its trimming order, trim, and leanness apart, as component SSO does.
  - Surrogate: see [packages/designopt-surrogate/CHANGELOG.md](packages/designopt-surrogate/CHANGELOG.md).
    Top-down learning skips unscheduled rounds and reports its region fallback truthfully; Gaussian-process searches
    score only folds of the named kernel and count only fits that run. New: `LearningStopReason` and
    `elapsed_seconds`. Removed: the `models` hub module, the cascade forwarder, `save_models`, and kernel aliases.
    Audit consolidation: each Gaussian-process output selects its kernel and basis by cross-validation and is
    fitted by marginal likelihood; the support-vector classifier standardizes and tunes; the learner factories tune
    by default. These defaults cost more fits. Candidate pools use `default_candidate_count(d)` rows (1,000,000 up
    to 15 variables), top-down rounds without a novel
    design continue, and full-model snapshots are the default. Audit round 2: regression learning accepts a signed
    infinite selected response as a rejected design, the SVM search uses `min(5, n_rows)` stratified folds and a
    pooled objective, snapshot cadences count model updates (`retains_update`), and prediction overflow raises owned
    errors.
  - Truss: see [packages/designopt-truss/CHANGELOG.md](packages/designopt-truss/CHANGELOG.md). The equilibrium check
    accepts valid rigid trusses with near-zero bar forces. A tube wall thicker than its radius, a rejected solve, or a
    rejected node position gives that row `+inf` performance and a `+inf` structural-rejection deficit, instead of
    invented finite values or an error for the whole batch. Unused two-bar models, the dependent-material wrapper,
    and `PreparedTrussApplication` are removed. Audit consolidation: a nonpositive tube value rejects only its
    row, and section quantities outside the float64 range raise `ValueError`.
  - X-Ray application: see [apps/designopt-xray/CHANGELOG.md](apps/designopt-xray/CHANGELOG.md). The figure and the
    exported numbers always describe the same samples, a second controller cannot run beside an active worker, and
    the window draws projections with the library rule. `XRayViewState` is removed. Audit consolidation: the
    save path no longer limits export bytes, and selections no longer record raw predicted deficits. Audit round 2:
    the panel and raster caps are removed, and an oversized projection configuration reaches the window and fails at
    the job submission. Performance: a save renders the figure once and crops the projection images from it.
- Examples (the examples project has no changelog of its own):
  - `solution_space_sphere` and `data_to_model_to_solution_space` validate their regions with the new
    `estimate_solution_space_purity`. `solution_space_sphere.run()` returns the box and the estimate, and
    `DataToSolutionSpaceResult.validation_purity` becomes `validation` (breaking). (sso-search:SSO-11)
  - `benchmarking_surrogate.py` fits one fixed Gaussian-process family (squared exponential, constant basis) instead
    of the new default family selection. Tradeoff: about 100 fewer fits per
    output and update, but accuracy and acquisition can differ from the default. Tutorial 03 fixes the same family.
    On its nine samples, the default selection picks the quadratic trend, which treats the oscillation as noise
    (validation RMSE about 0.073); the fixed family follows it (about 0.009). (surrogate-regression:SR04)
  - Breaking: `quadrotor_uav_model` bounds the rotor speed by the motor no-load speed `Kv*battery_voltage/60` (new
    option `battery_voltage=24.0`) and adds `QuadrotorResult.speed_diagnostics`. Before, thrust and speed were
    overpredicted. Default change: designs above the bound lose thrust and speed (one audit design: thrust-to-weight
    7.66 to 1.36 and speed 35.1 to 13.4 m/s). (truss-examples:TE-07,
    R2-071)
  - Breaking: `brachistochrone_endpoint_squared_error` becomes `brachistochrone_endpoint_error` and returns signed
    residuals; squared residuals slowed Newton-type solvers. The cycloid functions (`brachistochrone_endpoint_error`,
    `solve_brachistochrone`, and `BrachistochroneSolution.absolute_height`) evaluate `theta - sin(theta)` with the Taylor
    series through `theta**17/17!` below `abs(theta) = 1`, so it keeps a relative error of about
    `2*eps` at every angle. Before, a three-term series below `1e-3` left only 9 to 10 digits just above that
    threshold. (truss-examples:TE-08)
  - New examples (truss-examples:TE-09, TE-10, TE-12): `continuous_area_stiffness.py` (stiffness of bars with sampled
    area distributions, with a range check), `car_crash_feasible_geometry` (the closed-form crash region and its
    largest box), and `uav_seed_search.py` (check and repair of quadrotor starting designs; a NaN or `+inf` deficit
    never becomes the best candidate). `continuous_area_stiffness.run()` validates
    each returned box, planar, and corner region with `designopt.sso.estimate_solution_space_purity` from
    `validation_samples` independent uniform draws (keyword, default 64; `0` skips the check). Each method starts a new
    validation generator from `(seed + 104729) % 2**32`, so its draws stay apart from the search draws, which start
    from the seed itself; a component search samples the full-design box that joins the sampling box of each component
    region. `ContinuousAreaSearch.validation` (`SolutionSpacePurityEstimate | None`) keeps the
    estimate, and the module run prints the empirical purity with its 95 percent Wilson interval. Reason: a returned
    region is a candidate supported by finite samples, so independent purity is its truthful quality signal.
    Tradeoff: the default run evaluates up to `3 * 64 = 192` more model rows. (R2-065, truss-examples:TE-09,
    sso-search:SSO-11)
  - Tutorials print analytic references beside their results. Tutorials 02 and 09 add `sampled_purity` checks that use
    separate generators. Tutorials 02, 03, and 09 add an optional `figure_path`, and tutorial 06 adds
    `figure_folder`; both are off by default and draw with library views. `inspect_optimization_decisions` adds
    differential evolution and Bayesian optimization (Forrester function); its result has the new keys
    `differential-evolution` and `bayesian-optimization`. Its new optional `figure_folder` saves the population-stage
    and Bayesian-frame figures.
  - Tutorial 03 computes the root-mean-square error (RMSE) directly and returns the new key `constant_prediction`, the
    RMSE of a constant mean prediction, as a reference.
  - `starting_recipes.run_point` no longer asserts the analytic answer; the example tests check it.
  - `visualize_benchmark_functions` evaluates each grid in one call. Removed: the `batch_size` and
    `maximum_projection_points` parameters, the `BenchmarkStatistics` fields `number_evaluations`,
    `number_samples_requested`, `number_good`, and `grid_shape`, and the script `tests/run_benchmark_export_checks.py`.
  - The compensation benchmark renames its fields: `good_feasible_count` to `satisfying_count`,
    `bad_infeasible_count` to `returned_violating_count`, and `feasible_fraction` to `satisfying_fraction`.
  - `refresh_component_catalogues` is removed. The quadrotor catalogue cache keeps the facets of each file that it read,
    keyed by the absolute path, the file identity, the size, and the modification time, so an edited or replaced file
    takes effect at the next evaluation. The default data folder is resolved once at import. Before, each model call
    resolved the folder and each file path and read the five files. Together with the one-time deficit checks of
    `MappingEvaluator`, `uav_seed_search` ran 42.2 -> 29.5 s; most of the rest is the convex-hull facet scoring.
  - `xray_session.run` raises the controller error when a requested optimization fails, instead of returning normally.
  - `truss_analysis` prints hand-derived member forces beside the computed ones and counts the designs that meet the
    limits.
  - Example tests: the raw-real-input file (core covers it) and the duplicate X-Ray export test are removed. The
    standalone lane now runs `starting_recipes.py`.
- Profiling: `run_all_tests.py --sample-profile PATH` samples the Python stack of the test process and writes a JSON
  profile with the DesignOpt functions that take the most time, their library calls, and the time of each test. It also
  works in strict runs. `python -m tooling.sampling_profile SCRIPT OUT.json` profiles one script. The sampler reads
  the stack from a background thread, so it needs no trace hook. While it samples, it sets the interpreter switch
  interval to 0.1 ms; with the default 5 ms, calls that release the GIL, such as file-status calls, absorbed the time
  of the Python code before them. The shorter interval applies to every thread of the process.
- Headless tests: the root `conftest.py` now sets `MPLBACKEND=Agg` before any import, for every pytest run.
  It replaces an ambient value: before, plain `pytest` used the interactive `tkagg` backend of the environment, and
  2 of 4 rerun figure tests failed nondeterministically. The `MPLBACKEND` settings of `run_all_tests.py` and
  `qualification_environment` are removed. Nox sessions still set `MPLBACKEND=Agg`, because they also run Python
  commands outside pytest.
- Figure cleanup in tests: the core, point, SSO, surrogate, X-Ray, and examples test folders each have a
  `tests/conftest.py` with one automatic fixture. It closes the figures that each test opens and leaves earlier figures
  open; it reads Matplotlib only when a test already imported `matplotlib.pyplot`. A component sdist contains this
  file, so a standalone run of its tests also closes figures. The fixture replaces ten per-file copies: five
  `owned_figures` fixtures in the point plot tests and five similar fixtures in the core, SSO, and surrogate plot tests.
- Run folders: each run of `run_all_tests.py`, `run_local_quality_checks.py`, and `run_pre_release_checks.py` now
  writes to a new folder `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/` (lanes `tests`, `local-quality`, `pre-release`),
  created with `exist_ok=False`. Before, the static checks reused `artifacts/local-quality`, so logs of an earlier run
  stayed beside new ones; the test timing went to `artifacts/test-timing.json`; and the strict JUnit report went to a
  temporary folder that was deleted after the run. Strict test runs now keep `junit.xml` beside `test-timing.json`.
  Explicit `--timing-file`, `--junit-file`, quality-folder, and `--artifact-root` arguments still select other paths.
  Stage output of the static and package checks now appears on the console while the stage runs and is also saved in
  its log; the final log lines are no longer printed a second time after a failure. A stage whose log is incomplete is
  `infrastructure_failed` and keeps its exit status: a log write failed, or the output did not end within 10 seconds
  after the stage. A closed console stops only the console copy; the copy into the log continues.
- Package checks (`run_pre_release_checks.py`):
  - The final report and the success message now come after the private execution folder is removed. Before, a
    passing report was written and success printed first, so a cleanup failure exited with status 1 and left
    `passed=true`. Now the report records that failure under `terminal_failure` and does not pass. This also applies
    after a stage was cancelled or its executor raised: the report keeps that stage error and the cleanup failure.
  - An `--artifact-root` that already holds `pre-release-report.json` is refused with exit status 2, and the earlier
    report stays unchanged. Before, a preflight failure in a reused folder left an older passing report there.
  - A command that cannot start now returns 127 on Windows too, with a one-line reason (before: exit status 1 and a
    Python traceback of the start-up helper in the log). A process-cleanup deadline (`TimeoutError`) is now an
    `infrastructure_failed` stage without an exit status; before, it was reported as 127, "cannot start". The
    verdict keeps the `timed_out` and `infrastructure_failed` statuses of a stage.
  - A new required stage, `slow-tests`, runs the new Nox `slow` session (`run_all_tests.py --markers slow
    --fail-on-skips` over every test path). Most tests marked `slow`, including the fresh-process import tests of
    core, ran in no lane before. This adds their run time to every package check.
  - Removed with the publication layer: `distributions/SHA256SUMS`, the digest comparison, the report fields
    `qualification_policy_version`, `artifacts`, and `artifact_error`. The report now lists the file names in
    `distributions/` under `archives`, and `package_checks_passed` requires exactly one wheel and one sdist of each
    distribution with the same version. The archive digests are no longer recorded.
  - The report field `environment.tools` also records the installed SymPy version, or `null` when SymPy is not
    installed. SymPy is the optional extra `designopt-point[symbolic]` of the symbolic coefficient extraction, so the
    record names the version that its tests ran with. (core-numerics:CNUM-15)
- Removed before any release exists: `prepare_release.py`, `publish_qualified_artifacts.py`, and their tests. Set a
  version with `uv version --package <distribution> <version> --no-sync` (see CONTRIBUTING, "Set a version"). The
  citation rendering of candidate packaging moved into `noxfile.py` (`render_citation`) and is unchanged, except that
  it no longer repeats the canonical-version check of the metadata stage.
- Static checks: the calculated dependency-cycle check and its `grimp` dependency are removed. The import-linter
  contracts allow only edges toward core and the X-Ray edges to SSO and core, so a cycle cannot pass them.
  `tooling/architecture.py` keeps only the check that import-linter reads this workspace's source; it now runs as the
  `import-sources` stage before `import-contracts`. The Nox `lint` and `types` sessions, which repeated these checks,
  are removed; `uv run nox` (the `quality` session) calls `run_local_quality_checks.py`. `run_all_tests.py` no longer
  passes `-p tooling.pytest_policy`; the root `conftest.py` loads that plugin.
- Ruff configuration uses `extend-exclude` instead of `exclude`, which had replaced Ruff's built-in exclusions. Without
  Git metadata, Ruff then scanned 336,522 files, including `.venv`, `.nox`, and `artifacts`; now it scans the same
  files as with Git (365 files at this change).
- Markdown heading fragments follow GitLab, the repository host, instead of GitHub: the anchor rule now removes
  symbols and merges repeated hyphens, and digits-only anchors get the prefix `anchor-`. No current heading changes.
  The check that documented `designopt[...]` extras exist is removed together with the umbrella extras.
- Nox sessions:
  - `uv run nox` now works through the Nox console script; before, it failed with `ModuleNotFoundError: tooling`.
  - A missing Python interpreter now fails its session. Before, Nox skipped the session and counted it as a pass.
  - `dependencies-minimum` and `dependencies-latest` now run the calculated behavior test roots of every
    distribution, as `matrix` does, instead of 8 hand-written paths. They take longer.
  - A new `test` dependency group holds only pytest; `dev` includes it. The `isolated` and `examples` sessions and the
    sdist test collection install only this group beside the declared dependencies, instead of the 58-package `dev`
    group, so an undeclared import of a development tool fails there. `matrix` and the dependency-range sessions no
    longer install `packaging`.
- Dependency lock: `uv.lock` now uses certifi 2026.10.19, Pillow 13.0.0, and virtualenv 21.14.12. The earlier
  versions (certifi 2026.7.22, Pillow 12.3.0, virtualenv 21.14.1) had published security advisories, which made the
  security stage of `run_pre_release_checks.py --release-support` fail. designopt-core now allows Pillow 13
  (`pillow>=10.1,<14`).
- Packaging: the umbrella extras `io`, `colors`, and `all` are removed. They selected nothing, because the umbrella
  already requires `designopt-core[all]`. `examples` depends on plain `designopt`. The unused `build` pin is removed
  from the `dev` group. The six component projects set `[tool.hatch.build] ignore-vcs = true`, so a `.gitignore` rule
  cannot drop a source subpackage named, for example, `lib` or `target` from their archives; their target lists name
  every input. `PythonPort/.gitignore` is reduced to anchored workspace outputs (`/.venv/`, `/.nox/`, `/dist/`,
  `/build/`, `/site/`, `/.artifacts/`, `/artifacts/`, `/.env`); the repository-root `.gitignore` still covers caches.
- SciPy: the core, point, SSO, surrogate, and truss distributions now require `scipy>=1.12,<2` (before:
  `>=1.11.4`). SciPy 1.12 added the `intermediate_result` callback form to differential evolution; with this floor, the
  point SciPy adapters can read the backend's recorded observations without a version branch. `uv.lock` records the
  new ranges.
- Runtime selection: `selected_python_versions` filters the minor versions up to the highest declared bound with the
  declared `SpecifierSet`. Compatible-release (`~=`), wildcard, and patch-level bounds, which no project declares, are
  no longer handled; a patch-level lower bound excludes its own minor version.
- Static checks: the repository policy check of lazily loaded package initializers is removed. The package roots
  import eagerly and list their names once in a literal `__all__`, so no `_EXPORT_MODULES` map remains to compare.
- The archive-limit test of the X-Ray workbook policy moved from `tests/integration` to
  `packages/designopt-sso/tests/test_sso_xray_archive_limits.py`, because it imports only core and SSO.

- Behavior change: The example crash models `car_crash_2d` and `car_crash_5d` in
  `examples/application_examples/engineering_applications.py` return the peak acceleration `max(F1, F2) / m`, the largest
  acceleration of the two crash stages, instead of the second-stage acceleration `F2 / m`. Rows with
  `F1 <= F2` are unchanged. A row with `F1 > F2` now reports `F1 / m`; for example, `F1 = 600 kN`, `F2 = 400 kN`, and
  `m = 2000 kg` give 300 m/sÂ² instead of 200 m/sÂ². Both models now reject negative forces, a nonpositive mass, and a
  negative speed with `ValueError` that names the parameter. `car_crash_2d` also rejects a nonpositive critical
  displacement and `car_crash_5d` a negative one. Before, signed values were accepted.
  The deformation-order finiteness error is removed, because finite nonnegative forces cannot overflow `F1 - F2`.
  The X-Ray session example `xray_session.py` evaluates the peak acceleration through `car_crash_5d`. Its workbook
  `data/XRayInputCarCrash.xlsx` describes the acceleration channel as "Maximum acceleration during the crash,
  max(F_1, F_2)/m" and its violation as "Acceleration exceeds the allowed maximum". Before, both texts named the
  second-stage acceleration `F_2/m`. The limits are
  unchanged.
- The workspace README states the supported Matplotlib range, `matplotlib>=3.11,<4`, and CONTRIBUTING states that the
  `dependencies-minimum` session tests its lower edge. `uv.lock` records the new ranges.
- Security checks: `run_security_checks.py` is now the one security entry point, and the Nox `security` session calls it.
  It runs Bandit, a credential-name check, and pip-audit, and it fails when any of them fails.
  The credential-name check rejects a nonempty string literal assigned to `api_key`, `apikey`, or `private_key`.
  Bandit's hard-coded password rules do not match these names.
  Retired custom rules, now covered by Bandit: `eval` (B307), `exec` (B102), `pickle.load`/`pickle.loads` (B301),
  `marshal.load`/`marshal.loads` (B302), `yaml.load` (B506), `subprocess(..., shell=True)` (B602),
  and string literals assigned to `password`, `passwd`, `secret`, `secret_key`, `access_token`, or `auth_token` (B105-B107).
  The Bandit scan now also covers `noxfile.py` and `conftest.py`. With file or folder arguments, the command scans
  only those paths and does not run the dependency audit.
- Test timing: `run_all_tests.py` records the duration of each test file in `--timing-file`
  (default `.artifacts/YYYY-MM-DD-HH-MM-SS_tests/test-timing.json`) and prints the ten slowest files.
  Retired measurements: session and per-file collection time, setup, call, and teardown phase sums, per-test and
  per-file wall spans, per-test timing rows, subtest outcome counts, the runner phase and overhead tables, the child
  process overhead, and the timing files `local-quality-timing.json` and `pre-release-timing.json`.
  `tooling/timing.py` is removed. Each check stage still records its duration, and it now prints its status and
  duration when it ends.
- Process cleanup: each test and check command runs in its own process tree (`tooling/process_tree.py`, which replaces
  `tooling/process_scope.py`). The tree is killed when the command exits, at its deadline (exit code 124), and on
  cancellation, including descendants whose parent already exited. The Windows job keeps its kill-on-close limit.
  Retired: abandoned-work reporting and exit code 125. A run whose descendants outlive its main process now returns the
  main process's status after the cleanup. On POSIX systems, cleanup sends SIGKILL to the process group at once
  instead of SIGTERM and then, after one second, SIGKILL.
- Publication safeguards: the package session writes the SHA-256 digests of the tested archives to
  `distributions/SHA256SUMS`. `package_checks_passed` now requires that file to name one wheel and one sdist of each
  distribution, with digests that match the files. `publish_qualified_artifacts.py` checks the report verdict and
  `SHA256SUMS`, and `--publish` uploads the verified archives with `uv publish`. `--publish` now requires `--publish-url`,
  because no package index is selected, and it still requires the release-support checks.
  Retired: the release attestation (`--attestation`, `--write-attestation-template`, and the independent-review and
  publication-owner records), the ownership locks `.qualification.lock` and `.release-preparation.lock`, and the
  tamper-evidence states. These states are the evidence baseline and freshness checks, the retained-file hash
  inventory, the source inventory and source identity, the `source_unchanged` and `candidate_unchanged` drift flags,
  the provisional `completion_pending` report, the refusal to reuse a completed artifact folder, the private upload
  copies and their second hash check, and the unsigned provenance statement `qualification-provenance.intoto.json`.
  The CycloneDX software bill of materials `qualification-sbom.cdx.json` is also retired;
  `qualification-inputs/uv.lock` still records the tested dependency versions.
  The stage fields `declared_outputs` and `environment` and the report fields `evidence` and `review_attestation` are
  removed, and the report policy version is 7. `tooling/publication.py` and `tooling/paths.py` are removed;
  the publish step lives in `publish_qualified_artifacts.py`.
- Release preparation: `prepare_release.py` is the one release script for all seven distributions. It runs
  `uv version --package <distribution> <version> --no-sync`, which writes the version and refreshes `uv.lock`, and then
  dates the changelog notes. Retired: the hand-written TOML version editor, the candidate lock generated in an isolated
  copy, the release-plan input snapshot, the write preflight, the byte-for-byte rollback, the dry-run evidence digest,
  and `--skip-lock`. A dry run no longer resolves the lock.
- Nox sessions: `matrix`, `dependencies-minimum`, and `dependencies-latest` build a wheel of every distribution, install
  each wheel through a direct file reference, and run the behavior tests against the installed wheels. A package index
  therefore cannot supply another distribution with the same name. The minimum session passes each declared
  third-party requirement directly, so the `lowest-direct` resolution applies to it. The matrix install no longer
  passes `--prerelease allow`, and the dependency-range sessions no longer install pytest-cov.
  The dependency-range sessions no longer name `test_surrogate_resource_limits.py`, which the removal of surrogate
  resource governance deleted; until this fix, both sessions stopped before they ran a test.
  Retired: the archive member re-derivation of the `package` session (`validate_artifact_contents`, with its exact
  wheel and sdist member lists, generated-file and unsafe-path rejection, and byte comparison of package and license
  files with the source) and the hand-written dependency-closure resolver `workspace_installs`.
  `uv export` now lists the workspace projects that a session needs.
- Tooling tests are grouped by behavior: `test_tooling_behavior_test_runner.py`, `test_tooling_process_tree.py`,
  `test_tooling_pre_release_checks.py`, `test_tooling_local_quality_checks.py`, `test_tooling_publication.py`,
  `test_tooling_release_preparation.py`, `test_tooling_security_checks.py`, and `test_tooling_source_selection.py`.
  Tests of retired behavior are deleted.

- Remove `PythonPort/docs/`, `mkdocs.yml`, the MkDocs build hooks `tooling/docs_api.py` and `tooling/docs_examples.py`,
  the nox `docs` session, the `docs` stage of `run_pre_release_checks.py --release-support`, and the `docs` dependency group.
  The method explanations, result contracts, and options moved into the component READMEs.
  The component table, the solve-and-check example, and the task guide moved into the workspace README.
  Component boundaries, engineering rules, local checks, and the release procedure moved into `CONTRIBUTING.md`.
  Trust boundaries and the security gate moved into `SECURITY.md`. First-run help moved into `examples/README.md`.
  Statements about removed machinery, such as `ResourceBudgetPolicy`, `resource_policy`, and `WorkbookReadLimits`, were dropped.
  The workspace README no longer states that `solve` accepts the wrapper names.
  The repository policy stage still checks local links and heading fragments in every authored Markdown file.
  It now uses GitHub heading identifiers everywhere; the MkDocs-specific anchor rules and their tests are removed.
  Python-Markdown, which renders the files for this check, moved from the `docs` group into the `dev` group.
  Use `uv sync --locked --all-packages --group dev`.
- The point example `examples/simple_examples/point_optimization.py` calls `solve` with solver names and workflow
  options instead of the removed `optimization_*_wrapper` functions. Its results are bit-identical.
  The workspace README no longer states that `solve` accepts the wrapper names.
- Example crash models use plain formulas in ordinary engineering magnitudes; the exact-rational and exponent-scaled
  rescue arithmetic is removed. A crash response that is not finite raises ValueError that names the response.
  An acceleration that underflows to zero is no longer an error. Removing the rescue arithmetic left in-domain results
  bit-identical.
- The point, sso, and surrogate READMEs refer to the core README section
  "Evaluator and mapping results" for evaluator and mapping result forms instead of restating them.

- The repository policy stage of `run_local_quality_checks.py` checks lazily loaded package initializers.
  For each initializer with an `_EXPORT_MODULES` map, the `TYPE_CHECKING` imports, the map, and the literal `__all__`
  must list the same names, and the imports and the map must name the same owning module.
  The diagnostic names the package and the mismatched names. The check parses source and imports no package.

- Rename the pre-release report field and verdict `release_qualified` to `package_checks_passed`.
  The required stages contain no behavior test suite, so the old name claimed more than the checks establish.
  Describe the installed-archive check as a short smoke test of public functions.

- Explain compensation acceptance bands, catalogue-hull limits, and family search guarantees in learning examples.
  Check projection classes through plotted data without prescribing a palette.
- Clarify cross-package test destinations.

- Remove duplicate root metadata diagnostics.
  Describe complete example-source displays accurately. Keep static, behavior, and package qualification separate.
- Expand scientific explanations across guides, tutorials, and examples. Preserve selected defaults and independent Python distributions.
  Use focused, controlled behavior fixtures instead of redundant assertions and incidental implementation assumptions.

- Allow caller-supplied benchmark figures for interactive learning. Keep unmanaged, headless figures as the automated default.
  Explain signed crash responses in the example workbook without changing its numerical settings.
- Clarify local execution, archive, and release contracts. Remove unused private forwarding layers.
  Use independent temporary source and archive fixtures in qualification tests. Preserve separate static, behavior, and package lanes.

- Require execution outcomes in strict local behavior qualification. Ignore ambient pytest selection options in strict runs.
  Expose a configurable suite deadline. Keep diagnostic selection available separately.
- Check documentation links in their rendered context. Literal code examples do not create links or heading anchors.
  Add narrowly scoped docstring-presence lint.
- Stabilize the teaching cycloid and fleet formulas on extreme finite inputs. Preserve caller-owned figures and interactive analysis.
  Document physical units and signed arithmetic in both independent Python crash-model entry points.

- Remove the general performance qualification runner and its timing and scaling thresholds.
  Keep numerical correctness and explicit work-limit checks in component tests.

- Separate static quality checks from behavior tests. Run both commands before review.
  Qualify current source without Git, using explicit file selection.
- Preserve engineering infinity signals through evaluation and solver adapters.
  Keep rejected model results separate from finite requirement violations and finite solver placeholders.
- Qualify generated population starts and returned archives independently.
  Keep Bayesian objective and constraints attached to the same observation.
  Normalize small search directions before testing progress and report unrepresentable motion separately.
- Reconstruct planar geometry in normalized coordinates and remove box-redundant cuts before counting work.
  Preserve small domains, fixed slices, and extreme finite endpoints.
  Unavailable geometry cannot certify component convergence or break otherwise equal trimming choices.
- Capture explicit producing-input configuration in X-Ray results.
  Detect changed declared model inputs without inspecting counters or caches.
  Keep unverifiable and missing configuration evidence distinct.
- Honor Boolean output masks, including zero selected columns, without calling prediction backends.
  Preserve recognized Gaussian-process recovery and propagate unrelated callback failures.
- Bound automatic candidate pools and retain independent physical-evaluation ledgers.
  Exhausted initialization returns no model. Repeated observations remain available when explicitly enabled.
- Separate uncertainty calibration coverage from physical batch size.
  Missing error evidence leaves the threshold unavailable and defaults to physical evaluation.
- Report actual surrogate-benchmark training rows separately from requested rows.
- Provide independently installable core, point, surrogate, solution space optimization (SSO), truss, and
  X-Ray distributions, with `designopt` as the complete-family installer.
- Align documented numerical definitions and selected defaults: inactive
  requirements are neutral, distances use
  one pooled scale, Gaussian process (GP) predictions default to response uncertainty, learning
  avoids repeated evaluations by default, singleton grids use their midpoint,
  and singleton palettes use their first color.
- Repair simplex certificates and semidefinite quadratic programming (QP) directions on mixed coordinate
  scales, preserve accepted versus rejected line-search evidence, normalize
  constraint penalties, and report feasibility, convergence, maximum permitted work, actual
  evaluation rows, and useful completion separately from retained history.
- Make Bayesian success require the requested feasible objective threshold.
  Preserve usable budget-limited designs through a separate useful-completion
  flag, including when no iteration history is retained.
- Stabilize weighted scoring, classification, and regression metrics on extreme
  finite values and zero-weight rows.
  Report adjusted R-squared (RÂ²) only when a model or caller supplies the predictor count.
- Repair compensation witness selection and cache evidence. A witness is a feasible design; a cache stores previous results.
  Repair fast-forward trusted
  ranges and validity channels, generated starts, workbook header choice,
  integer validation, and initial-time ordinary differential equation (ODE) queries.
- Align box/component trimming around full-product viable retention,
  deterministic geometry ties, normalized geometry convergence plus purity,
  hard total evaluation budgets with phase caps, and purity acceptance before
  consolidation trimming. Keep useful shape points limited to intermediate
  construction and expose unavailable custom-search evidence explicitly.
- Add bounded family enumeration, work controls, proof-aware infeasibility
  caches, measure estimates that cannot be changed, and accurate streaming and work-count evidence. A bounded search miss does not certify an infeasible intersection.
- Harden X-Ray snapshots, independent saved copies of state, and stale-result rejection, raw response columns and their validity records, projection work limits,
  exports that restore previous files after handled failure, and background-worker start/stop diagnostics.
  Background threads report residual callbacks, supplied functions still running after timeout, honestly.
- Preserve caller-owned figures, axes, random generators, diaries, and files in
  plotting, batch, examples, and archive workflows. Test Windows archive link
  containment using unprivileged Windows junctions and hard links.
  Junctions redirect directory paths. Hard links give a file another name on the same filesystem.
- Correct independent engineering and benchmark models, including truss scalar
  load-direction displacement and mechanism diagnostics, validated bead
  endpoints, Hartman constants, and the negative five-well Shekel band [-8,-5].
- Retain typed application programming interfaces (APIs) with one design per array row, executable examples/tutorials, optional
  dependencies, Python solvers with inspectable calculation steps, surrogate families, and public
  array/geometry helpers in their owning distributions.
- Keep all qualification local: strict tests and coverage, source-style and declared-type checks,
  rules for allowed imports, documentation, security, supported Python/dependency combinations,
  and installed wheel and source-distribution checks.
  A wheel is an installable Python archive. A source distribution (sdist) contains the files needed to build it. Public publication remains a separate action.
- Share workspace discovery and keep comparison tests in explicitly selected test groups.
  Check retained optimizer populations against their numerical objectives and declare Pillow for image exports.
- Provide clear central placeholders for undecided public repository, support,
  and security-reporting destinations, with asset rights tracked separately.
