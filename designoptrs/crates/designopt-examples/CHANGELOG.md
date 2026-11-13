# Changelog

## Unreleased

### Default runs use the study configuration (result signal)

- A command without options now runs the configuration of its lesson or study, so the default run shows the method working.
  Tests pass their own small budgets explicitly. Every changed default changes the counts, measures, and termination
  reasons of the default run, and it costs more. The README gives a relative run-time table and a fast first run.
- A default run still writes no file. The qualification behavior group runs every featureless binary without arguments
  and requires that it writes no file. `--output DIRECTORY` stays the opt-in record of a lesson with plots.
- `ContinuousAreaStudyOptions::default()` becomes the study configuration: two area values per bar (formerly one),
  100 samples per iteration (32), 20 fixed iterations per phase (2), and 1000 validation draws (64).
  With one value per bar every component is an interval, so the three methods returned the same box.
  The default run now gives a planar product about 29 times and a corner product about 64 times the box measure.
  It is long in the debug build: about 130 times `tutorial_02_box_solution_space`, which lengthens the qualification behavior group.
  `application_continuous_area_stiffness` accepts `--divisions`, `--samples`, `--iterations`, `--integration-points`,
  `--validation-samples`, and `--seed`, and prints each method's termination, normalized measure, rows, and search time as it finishes,
  then the measures relative to the box. `--divisions 1 --samples 32 --iterations 2 --validation-samples 64` gives the former run.
- `application_uav_product_family` uses the box SSO defaults (100 samples per iteration, 40 iterations in total; formerly 6),
  every overlap pattern (formerly at most 20), and the shared-design search defaults (formerly at most 200 rows).
  `--samples`, `--iterations`, `--pattern-limit`, and `--shared-evaluations` replace them, and the start line prints the budgets.
- Tutorial 09 uses the lesson budget of the DesignOptPy component tutorial: 100 model rows per iteration (formerly 24),
  five growth and three consolidation iterations (eight and two), and the library measure settings (formerly 256 ranking rows).
  The returned product measure moves closer to the analytic value 2.
- `global_compensation` keeps its configuration: its declared four-member population spans both physical basins, and the
  default run finds a valid design in the second basin, so its budget is the lesson configuration.

### UAV product family: component commonality with catalogue hulls (result signal)

- The commonality step compares the product boxes one catalogue component at a time (motor, frame, controller, battery,
  propeller). Before, it passed no component columns, so `box_commonality` decided each pattern in single coordinates,
  and the example read only the result of the first coordinate.
- For each largest group of products whose boxes overlap in a component, the example searches one shared component design.
  Each candidate is checked against the component catalogue hull, and the linear-program test receives the hull facets as
  rows (`physical_linear_rows`). Before, the search looked for one full design inside all five boxes without a physical check.
- Each witness is checked independently with the model of every product in its group, at the box center with and without the
  shared component. With the DesignOptPy quadrotor catalogue, the default run finds a controller design that Indoor and
  Surveyor share, and every check passes.
- The step-2 description no longer says that the box grows around the seed. The box starts at the seed, and growth and
  trimming can move it away.

### Crash box from a bad start, with the exact good share (result signal)

- `application_crash` starts at `[4.05e5, 4.05e5] N`, the tip of the good triangle rounded down. This start absorbs 360 J too
  little, so it is a bad design, and the box grows from that corner. Before, it started at the good interior design
  `[350e3, 500e3] N`. The default box changes.
- New `crash_xray::good_area_fraction`: the exact share of a two-force box that holds good designs, by convex polygon clipping,
  or `None` for a box without area. The example prints the box area relative to the largest analytic good box (102.7 percent)
  and the exact good share, the purity of the box (99.90 percent). The sampled purity stays as independent evidence.

### Crash workbook monitor option

- `application_crash_workbook` accepts `--monitor N`, which replaces the workbook display monitor for one run, and
  `crash_xray::apply_monitor_override` applies it. No option keeps the workbook value. Zero is an input error.
  When a window opens, an ordinal above the monitor count selects the last monitor. No numerical result changes.

### Population search swarm settings

- `population_search` accepts `--inertia`, `--cognitive`, `--social`, and `--velocity-bound` for the particle swarm, with the
  library defaults. It prints the order-2 (mean-square) stability limit `24*(1 - w^2)/(7 - 5*w)` of `c1 + c2`, and the file
  explains the stability theory and an unstable exercise setting. Default results do not change.
- The lesson keeps the library velocity bound 0.2. Over seeds 1 to 30 at the lesson budget, the bound 0.125 gave a lower
  median objective error (8.9e-5 against 1.2e-4) but a lower error on only 15 of the 30 seeds.

### Validation draws inside each region (result signal)

- The continuous-area study and the data-to-model binary use the purity estimator that draws inside each region.
  Every method gets all its validation draws. Printed purities and the validation records change. The study no longer builds
  a product of component sampling boxes, and its progress line no longer prints an in-region count.

### UAV seed repair

- `repair_seed` now uses damped BFGS curvature and Armijo backtracking with sufficient-decrease fraction 1e-4.
  `SeedRepairOptions` gains `line_search`. SciPy SLSQP uses the same kinds of step.
  With the quadrotor catalogue data, all five stored starts now qualify. Before, none qualified.
  Shared SQP defaults do not change.

### Rust audit remediation: examples

- Add `application_xray_stored_data` (default 50000 rows), `data_to_model_to_solution_space`, `inspect_optimization_decisions`,
  `population_search`, `truss_movable_nodes`, and `application_uav_product_family` (needs `catalogue-io` and a caller-owned catalogue folder).
  Left out as low relevance: the ellipsoid and hollow-sphere geometry examples, the benchmark visualization examples,
  the two-variable car-crash score and point demos, and the truss bar-properties example.
- Tutorial 06 teaches steepest descent with a line search, as the Python lesson does.
- `LessonOptions::from_env_for` admits only the options that a lesson uses. Lessons without a plot reject `--output`.
- Tutorial 09 no longer checks a termination value that rejection sampling cannot return. Exhausted sampling raises an error.
- The UAV seed example takes its default constraint tolerance from `DEFAULT_CONSTRAINT_TOLERANCE`.

- Rename the analytic crash helper and record to `car_crash_good_geometry` and `CrashGoodGeometry`.
  Their region satisfies performance requirements; the model has no physical feasibility requirement.
  Remove the derived center seed. Callers choose their initial design independently.
  Preserve the force polygon and largest-box arithmetic.

### Observations and engineering applications

- Retain exact Bayesian selected-observation identity, optional newest-row fitting windows, productive model evidence,
  and requested fresh final qualification. Preserve historical best-feasible observations separately.
- Default point Bayesian searches to 100 acquisition starts with a fixed squared-exponential/constant GP family.
- Aggregate likelihood work and recovery counts from per-output GP diagnostics; preserve each output's optimizer and failure evidence.
- Add PCHIP continuous-area bar stiffness, explicit trapezoidal compliance, and independent validation studies.
- Add signed stable cycloid endpoint errors and analytic crash-region inscribed boxes.
- Add UAV seed qualification and native SQP repair with caller-owned catalogue data.
  Independently verify original deficits and bounds; do not infer acceptance from solver success.

## 2026-10-22

- Use explicit optional phase counts in the component tutorial after automatic phase planning was added.
- Explain the default sequential quadratic programming search in the compensation tutorial.
- Report unavailable component product measures explicitly when the initial geometry work limit prevents measurement.
- Add a public mapped beam mass recipe with explicit response selection, fixed residual scales, separate physical work, and optional deterministic response reuse.
- Plot the point tutorial's retained objective history against actual iteration coordinates, preserving record gaps.
- The global compensation example explicitly selects physical-violation recovery for initial and final evidence ranking.
- Add a native Bayesian point workflow with observed feasible incumbents and separate physical, fitting, and acquisition budgets.
- Retain optional fitting evidence and always report actual likelihood work and reduced-model fallback counts.
- Add an explicit native differential-evolution compensation adapter with optional local polishing, typed leaf-work limits, and owned witnesses.
- Package the shipped crash workbook and register its actual native evaluator in a headless default launcher. Keep desktop support optional.
- Declare the headless no-argument runtime contract in package metadata, including when optional desktop support is available.
- Add frictionless bead functional design, exact linear-segment time, cycloid endpoint solving, and independent refinement checks.

- Add native Rust tutorials for mapping, requirements, sampling, box and component solution spaces, and point optimization.
- Add native surrogate validation, multi-fidelity correction, compensation, batch sampling, and sequential boundary learning lessons.
- Add truss, constant-force crash, product-family, and X-Ray application examples.
- Add optional diagnostic retention and native SVG exports without a display.
- Document numerical domains, physical units, work limits, result signals, and known analytic references.
