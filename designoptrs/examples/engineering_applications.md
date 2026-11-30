# Engineering application models

These applications use native Rust numerical methods. Each model states its units and numerical limits.
The examples support design exploration. Their simplified physics do not establish real product safety or availability.

## Quadrotor voltage and speed evidence

The `applications` module (`quadrotor_applications.md`) evaluates thirteen component properties per design row.
The source units are revolutions per minute per volt, amperes, grams, inches, and milliampere-hours.
The model converts physical formulas to consistent metre, kilogram, second units.

`QuadrotorConfig::new(payload_grams)` uses a 24 V supply.
Call `with_battery_voltage(volts)` to select another positive finite voltage.
`FleetConfig::with_battery_voltage` forwards that voltage to every aircraft.
Fleet quantities change costs. They do not change an aircraft's physical responses.

The motor current is limited by the motor, controller, and one quarter of battery discharge current.
Torque balance gives the propeller speed at maximum motor torque.
A turning motor also generates voltage, called back electromotive force.
At the no-load speed `Kv*V/60`, that voltage equals the supply voltage.
The model uses the smaller of the torque-balance speed and this voltage bound.
Thrust depends on the square of this accepted speed.
Battery energy is stored charge times the selected voltage.

`speed_diagnostics()` returns both speed bounds, the active-bound flag, and the accepted speed.
The flag uses strict greater-than. Equal bounds leave the flag false.
These compact arrays remain available when full timing and catalogue diagnostics are disabled.
`rotational_frequency_per_s` in full diagnostics now records the accepted speed.

The hover-time measure remains an ideal energy estimate.
Below hover thrust, horizontal speed is zero even when this conditional duration is positive.
Require thrust-to-weight at least one before interpreting the duration as achievable hover.

## Truss design rejection and numerical range

`evaluate_truss_bar_properties` accepts finite five-property blocks per element.
A nonpositive radius, thickness, modulus, density, or yield strength rejects only its row.
The element geometry deficit becomes positive infinity.
Every performance value and the structural-rejection value of that row remains positive infinity.
Other rows continue.

The fixed-material evaluator applies this rule to its three design properties.
Fixed density and yield strength are model parameters. They must remain positive and finite.
Nonfinite design values and malformed layouts fail the whole call.

A valid section has positive radius and thickness, with thickness no greater than radius.
Its area is `pi*t*(2*r-t)`.
Its second moment of area is `A*(r*r+(r-t)*(r-t))/4`.
These plain formulas must return positive finite values.
The evaluator checks every valid section before skipping any rejected row.
Another impossible element or material value cannot hide section overflow or underflow.
Eligible rows also require positive finite Euler loads.
These range failures return numerical errors, rather than physical design-rejection signals.

Material callbacks still run once for every row, including physically rejected rows.
They can now receive nonpositive finite design modulus or density values.
A positive material deficit does not suppress valid structural predictions.
Sparse equilibrium, compression-only Euler demand, and independent structural-rejection columns remain unchanged.

## Cycloid endpoint residuals

`bead::brachistochrone_endpoint_error([r,theta],[x,y])` returns two signed residuals.
The horizontal value is `r*(theta-sin(theta))-x`.
The vertical value is `y-r*2*sin(theta/2)^2`.
Opposite signs retain the side of each endpoint error.
Squaring these values would erase that information and create double roots.

Below an absolute angle of one radian, a Taylor series avoids subtracting nearly equal values.
Its nested evaluation includes terms through `theta^17/17!`.
The same factor serves the bracketed cycloid solve `bead::solve_cycloid_with` and the sampled curve.
The solve qualifies its result with a per-coordinate reconstructed endpoint check.
Each error must lie within `CycloidSolveOptions::endpoint_tolerance` (default `1e-8`) times its distance.
The solve evidence `CycloidSolveEvidence` keeps the signed errors and the failed checks.
`CycloidReference` stores the tolerance that qualified it, and its sampling repeats the check before it writes exact endpoint samples.
An unresolved coordinate fails even if the other coordinate is accurate.

## Analytic crash reference

`crash_xray::car_crash_good_geometry([m,d1,d2,v],maximum_acceleration)` returns a closed force polygon.
It also returns the largest axis-aligned force box. The caller chooses any initial design separately.
Inputs use kilograms, metres, seconds, and metres per second squared.
Mass and both strokes must be positive. Speed can be zero.

The good forces absorb energy `E=m*v*v/2` and satisfy `0<=F1<=F2<=M`.
These conditions are performance requirements. This model has no physical feasibility requirement.
The force limit is `M=m*maximum_acceleration`.
The largest box has corners `(l,u)` and `(u,M)`, where `l=max(0,(E-d2*u)/d1)`.
The helper compares the maximum area on both quadratic intervals.
It rejects `M<=E/(d1+d2)`, including a zero-area region at equality.
The existing sampled crash search uses this geometry as an independent analytic reference.

`crash_xray::good_area_fraction(geometry, box)` returns the exact share of a two-force box that holds good designs.
This share is the purity of the box, and it has no sampling error.
The good region is an intersection of half-planes, so its polygon is convex.
The function clips the polygon with the four half-planes of the box (Sutherland-Hodgman clipping).
The shoelace formula gives the area of the clipped polygon. The result is exact up to rounding.
A box with a zero-width side has no area, so the function returns `None` (unavailable).

`application_crash` starts its box search at `[4.05e5, 4.05e5] N`, the tip `E/(d1+d2) = 405600 N` of the good
triangle rounded down. This start absorbs 360 J too little, so it is a bad design, and the box grows from that corner.
The tip is the good design with the lowest peak acceleration.
The defaults are those of the DesignOptPy lesson `crash_box_solution_space.py`: the acceleration limit
`32*9.81 = 313.92 m/s^2`, 20 exploration and 20 consolidation iterations of 100 samples with the fixed growth rate 0.2,
and seed 5. The example prints the box area relative to the largest analytic good box and the exact good share.
In the default run these are 101.5 percent and 99.91 percent: the box is slightly larger than the largest good box,
and a thin part of it violates a requirement. A box above 100 percent must hold bad designs, because no larger box of
good designs exists. An independent sampled purity with a 95 percent Wilson interval remains as separate evidence: in
the default run, 2000 of 2000 new uniform designs are good (interval `[0.9981, 1]`). The bad corner holds about
0.09 percent of the box area, so a sample of 2000 designs expects only about 1.8 bad designs and can hold none.
The exact share shows the bad part that the sample misses. A saved run draws the polygon, the box, the largest good box, and the start in
`solution_box.svg`, and the SSO convergence views in `metrics/`.

## Continuous-area parallel bars

`continuous_area_stiffness::two_bar_continuous_area_stiffness` returns one stiffness per design row.
Half the positive finite area samples belong to each bar.
One sample gives a constant section. More samples use shape-preserving piecewise cubic Hermite interpolation.
The interpolation points span each bar at equal spacing.

The model integrates axial compliance `1/(E*A(x))` with the trapezoidal rule.
The reciprocal compliance gives one bar's stiffness. Parallel stiffnesses add.
The numerical grid is part of the approximation. Increase its point count to assess convergence.
Unrepresentable compliance or total stiffness raises a named numerical error.

`run_continuous_area_study` compares box, planar, and corner solution spaces over a batch of runs: one run for each
division count (area values per bar), sample count, and seed. `ContinuousAreaStudyOptions::default()` is the full study:
division counts 1 to 4, sample counts 100 to 500 in steps of 100, seed 4, 50 fixed iterations per phase, 1000 to 10000
padding rows, and 1000 integration points. It holds 20 runs and is a long run (very long in the debug build).
`ContinuousAreaStudyOptions::fast_first_run()` gives small budgets for a first look. Tests pass their own budgets.
Two or more values per bar make each component multidimensional, so planar trimming can cut with oblique planes and corner
removal with axis-aligned corners. With one value per bar, every component is an interval and all three methods return boxes.
The growth rate is 0.02. The study disables leanness and uses selected trimming policies: adaptive growth with a target
accepted fraction of 0.8, one trimming pass in ascending score order, the advanced shape construction in both phases,
measure estimates from twice the definition rows, and a corner redundancy proof at every 20th cut-adding update.
Every area lies between 0.001 and 1 square metre.
Both unit-length bars have Young's modulus 45 GPa.
Acceptable stiffness lies within ten percent of the midpoint design.

Each method receives 1000 independent validation draws by default.
The shared SSO purity estimator draws inside each returned region (one component at a time for planar and corner regions).
It records the draws, labels, counts, and a 95 percent Wilson interval. Every method gets all its draws.
Each validation generator starts from `(seed+104729) modulo 2^32`.
Search generators restart from the same seed for method comparisons.
Native random generators do not reproduce NumPy sequences.
Zero validation draws disable validation. A region that the sampler cannot fill leaves purity and interval unavailable.
No sample-based estimate certifies every design in a continuous region.
Use `run_continuous_area_study_with_progress` to observe the iteration records and each completed run as work occurs.
`ContinuousAreaStudyOptions::workers` (`--threads N`, default 1) runs the methods of all runs on up to N threads. Each
method builds its own model and generators, so the complete results do not depend on the thread count. The progress
events keep their order and text; with more threads, the lines of one method arrive when it and every earlier method
have ended, and the printed seconds include the wait for a processor.
`run_summary_lines` gives one line per method of a run: the normalized measure, the termination reason, and the valid
draws with the purity and its 95 percent Wilson interval. `normalized_measure_plots`, `area_distribution_plot`, and
`case_figures` return the SVG figures; `summary_table` returns the comma-separated table of all runs.
`case_figures` gives the figures of one run, named relative to its case folder: the component region of each bar
(`ComponentSolutionSpace1` and `ComponentSolutionSpace2`, for at most three divisions, one panel per component method
over shared axes), the SSO metric views of each method (`ResultsBox/<view>`, `ResultsPlanarTrimming/<view>`,
`ResultsCornerRemoval/<view>`), and the comparison views of the methods (`ResultsComparison/<view>`). The metric and
comparison views need the retained iterations of `keep_diagnostics`.

With fixed iteration counts, every search runs all its iterations, so a termination reason describes only the
last consolidation batch. `ConsolidationComplete` means that every design of that batch was good (the default
consolidation purity target is 1). `IterationLimit` means that at least one was bad; the search still returns its region.
At a sampled purity `p`, a pure batch of `n` designs has probability `p^n`, about 0.37 for `p = 0.99` and `n = 100`.
The reason can therefore change with the seed.

## UAV starting designs and repair

An unmanned aerial vehicle (UAV) seed is a starting design that satisfies one product's requirements.
`uav_problem` returns five products, their design bounds, payloads, requirements, and stored starts.
It reads no files and runs no search.
`uav_variant_evaluator` takes the component catalogues explicitly: the bundled catalogue
(`bundled_quadrotor_catalogues` of the `applications` module) or caller-supplied boundaries.
Stored starts remain unqualified until the search checks them.

`uav_seed_search` checks each start before repair.
A qualified start uses no repair call.
A failed start enters local phase I repair, then receives the same independent check.
The check requires finite coordinates, inclusive bounds, and every original deficit at most zero.
Solver status and solver objective never qualify a seed.
The result retains starts' residuals, final residuals, repairs, counts, best candidate, and elapsed time.
The best candidate can remain unqualified. Model-rejection deficits never become best candidates.

The repair scales physical coordinates to `[0,1]` and minimizes an unbounded slack variable `s`.
Its constraints are `g_i(x)-s<=0` for every bridged deficit.
The native method uses sequential quadratic programming with at most 60 iterations by default.
It uses damped BFGS curvature and Armijo backtracking on the merit, with sufficient-decrease fraction 1e-4.
DesignOptPy uses SciPy SLSQP, which takes the same kinds of step.
Equal iteration limits do not imply equal model counts or repair quality.
On the stored starts, the shared SQP defaults take about 400 model rows per iteration and qualify fewer products.
The repair takes about 60 model rows per iteration.
The native result and actual model-row counts remain available for inspection.
Consecutive identical design rows reuse the last physical evaluation.
With `SeedRepairOptions::reuse_repeated_designs`, every repeated design of one repair reuses its model row.
The option is off by default, because it assumes a deterministic evaluator.
The UAV study and `application_uav_seed_search` enable it, because the quadrotor model is deterministic.
Away from the bounds, the finite-difference gradient of the Armijo line search probes the same designs as the
constraint Jacobian sweep of the same iteration, so these probes need no new model row.
On the five stored starts, the repair then takes about 35 model rows per iteration, with the same repaired designs.

Below hover thrust, modeled speed is zero and its deficit has no useful gradient.
The bridge adds `1-thrust_to_weight` only to an already-positive speed deficit.
This gives repair a direction toward hover while preserving every qualification sign.
Infinite deficits become signed unit values only in solver residuals.
Independent qualification always uses original deficits.
The start budget limits local work. An incomplete search does not prove global infeasibility.

## UAV product family: the product-family design study

`application_uav_product_family` runs the product-family design (PFD) study of the five products. The steps are
functions of the `uav_product_family` module, and the binary calls them in order and prints the evidence of each step.

1. Seeds (`qualify_seeds`). Each stored start is checked and repaired only when it fails. A product without a qualified
   seed stops the study with an error before any search runs.
2. Solution spaces (`solution_spaces`, which calls `box_solution_space` and `component_solution_space`). Box SSO and
   component SSO grow a region around each seed. Both use the Omega2 requirement space, fixed iteration counts, adaptive
   growth, leanness after every trim, and one trimming pass per score order. The component regions are planar, and
   padding rows enter their trimming. Each product draws from its own random stream, first in the box search, then in
   the component search.
3. Product-family design (`box_family_design`, `component_family_design`). Inside the box spaces, interval intersections
   decide each group. Inside the component spaces, `validate_component_commonality` decides each commonality pattern with
   the retained samples, a local score search, and the linear-program test with the hull facet rows (`hull_rows`).
   The feasible patterns give the feasible assignments (`restricted_assignment_schemes`), and the cost of each
   assignment is minimized inside its region, subject to the catalogue hull.
4. Solution-compensation spaces (`compensation_study`, only with `use_compensation`, default false; `--compensation`).
   The A-space holds the shared motor, frame, controller, and battery coordinates (early decisions); the B-space holds
   the propeller coordinates (late decisions). For each product, a seed search from Latin hypercube starts collects
   qualified full designs, and component SSO grows A-space regions in which a native SQP propeller search (allowance
   `compensation_maximum_evaluations`, 3000 objective and constraint callback rows of the native SQP, including numerical
   derivative probes) evaluates each sample. The shared family is searched, the cheapest
   shared design of each product is fixed, and a propeller seed search (or a full-design recovery that keeps the shared
   coordinates, allowance `recovery_maximum_evaluations`, 1000) gives the start of a propeller region. Each propeller
   search starts a new generator `ChaCha8Rng::seed_from_u64(random_seed)`, so every product sees the same random
   numbers. A recovery that only works with changed shared coordinates stops the study with an error, because such a
   change would need a new family search.
5. Commonality heuristic (`commonality_heuristic`). A clique cover estimates the smallest number of designs per component.
6. Metaheuristic (`metaheuristic_study`). A genetic algorithm repeats the family search of each component, and the study
   ranks the runs, counts the best-cost hits, and compares them with the exhaustive cost of step 3. Each run draws from
   its own random stream.
7. Independent designs (`independent_designs`). Constrained pattern search minimizes the production cost of each product
   alone, from the seed, the stored start, and the product designs of the box, component, and metaheuristic families.
   Each search keeps its start unless its result is valid and no more expensive, so the reference never costs more
   than any valid start.

The cost of one component design with demand `n` and unit cost `c(x)` is `n*c(x)*n^e`, with `e = -0.01`. Each distinct
design adds the complexity cost 3.5e6. Motors and propellers have four times the product demand. `cost_summary` compares
the cheapest family of each search with the independent designs. A component without a finite cost leaves the family
total unavailable, because a number would claim a cost that no search found.

`UavStudyOptions::default()` is the full study: 300 exploration and 300 consolidation iterations with 300 samples, initial
growth rate 0.01, target accepted fraction 0.8, 1000 to 10000 padding rows, redundancy cadence 5, no shape rows, cost
searches without an allowance, 3000 evaluations per commonality check, 100000 callback rows per independent search,
constraint tolerance 0, refinement back-off 1e-4, random seed 4, five GA runs with 5 assignments and 20 generations,
and one worker thread.
`UavStudyOptions::fast_first_run()` (`--fast-first-run`) uses 15 iterations per phase with 100 samples and smaller allowances.

Random streams and threads. Every random stream of the study is a ChaCha8 stream of the seed `random_seed` with its own
stream number. Product `p` of step 2 uses stream `p` (`product_stream`). GA run `r` of component `c` in step 6 uses
stream `2^33 + c*2^32 + r` (`metaheuristic_stream`): the component fills the high bits and the run the low 32 bits, so
a run keeps its stream when `--metaheuristic-runs` changes. Steps 3 to 5 and the seed and
A-space searches of step 4 share stream `2^32` (`study_stream`); each propeller search of step 4 starts a new generator
of stream 0. Generators with one seed and different stream numbers
give unrelated sequences. A product or a GA run therefore uses the same random numbers whatever ran before it, and it
depends only on its own inputs. `UavStudyOptions::workers` (`--threads N`, default 1) runs the products of steps 2 and 7
and the GA runs of step 6 on up to N scoped threads with the same results as one thread. With one thread, each progress
line prints as it occurs. With more threads, the lines of one product or GA run print together when it and every earlier
one have ended, so the lines keep their order and text. A printed time then includes the wait for a processor, so it
no longer measures one product or run alone. Steps 1, 3, 4, and 5 run on one thread. With one thread,
`metaheuristic_study` accepts component regions of every kind. With more threads, its regions must be native (box,
convex hull, planar, or corner removal); a dynamic region is then an input error, because its provider can hold
callbacks that run only on their owner thread. The study itself makes planar regions.

Shared GA assignments. `UavStudyOptions::share_metaheuristic_assignments` (`--share-ga-assignments`, default off) runs the
GA runs of one component in order in one call of `optimize_product_family_runs`. A later run then reuses each assignment
that an earlier run solved instead of solving it again. The cost and hull constraints are deterministic and the cost
searches draw no random numbers, so the GA choices, designs, and costs stay those of independent runs. The library call
admits only such solves: `AssignmentCostSearch` declares `FamilyContinuousOptimizer::is_repeatable`, and the study's
commonality searches use SQP, which draws nothing. The later runs do
less work and end sooner, so the step 6 run times no longer describe independent runs; keep the option off to report
that distribution. Sharing needs the runs in order, so it requires one worker (`--threads 1`).

Why the box budget matters. Each box search starts from the zero-volume box at the seed. With the generic box defaults
(initial growth rate 0.1, 100 samples, 40 iterations), the first grown racer box held almost no valid design. Each such
batch rolled back and cut the rate by the smallest growth factor 0.2, so the rate fell by orders of magnitude. The
trimmed box kept a valid fraction of a few percent, and a consolidation batch of 100 samples without a valid design ended
the search with `NoValidSample`. This signal is correct for that run. The racer seed, the model, and the speed cap were
not the cause: with the study settings, the same seed gives a large valid racer box. The study therefore starts with the
growth rate 0.01 and samples 300 designs per iteration.

Each assignment cost search (`AssignmentCostSearch`) runs constrained pattern search, then sequential quadratic programming
(SQP) on a tightened problem: the region scores and hull deficits move inward by the back-off `d`, and each bound moves
inward by `d` times its width. SQP accepts the tightened inequalities up to `d/10`, so its designs meet the original
problem with a margin. The search returns the cheapest design that passed the exact check, of all designs that it
evaluated. The family search then checks that design and the start again and keeps the cheaper one. The box searches
refine without back-off. With a finite allowance, the cost search keeps two evaluations for those two checks.
A repeated request for one of the last `2n+2` distinct designs (`n` packed coordinates) reuses its family observation.
The SQP asks for the objective and the constraints at the same finite-difference probes, and its line search probes
them again. In one box-family measurement (boxes of 2 percent of each width around the seeds), this reuse removed
17 to 43 percent of the family objective evaluations of a component. Without an allowance, designs and costs stay the same.

Solver differences. The native pattern search polls coordinate directions and prefers feasible designs; it uses no
augmented Lagrangian, and its allowance counts objective and constraint callback rows together. The native SQP uses damped
BFGS curvature and Armijo backtracking. The genetic algorithm uses canonical assignment labels, tournament selection,
uniform crossover, and one elite. The commonality checks of step 6 use the study tolerance and the family allowance, and
those of steps 3 and 5 use the library tolerance 1e-6 and the commonality allowance, so the two searches can judge one
pattern differently. In step 4, the propeller searches use the native SQP with the objective tolerance 1e-2, and the
full-design recovery uses constrained pattern search alone, without a refinement phase. Equal settings therefore do not
imply equal regions, costs, or work counts.

Run time. The component searches of step 2 take most of the run time: in one full default run (release build, measured
while all products still shared one random stream), they took about 99 percent of it, and the whole run took about 210
times as long as `--fast-first-run`. Component trimming and leanness take almost all of the component search time, and
the cost of one iteration stays steady over the run. `--threads N` runs the five products of step 2 at the same time,
so the slowest product bounds the step and more than five threads give step 2 no further gain. In the fast first run
(release build, DesignOptPy catalogue, a shared computer with 12 logical processors), the median of three runs was
22.6 s with one thread and 8.1 s with four threads, with equal printed results.
Step 4 (`--compensation`) adds a propeller search for every A-space sample; in the fast first run it took about twice
as long as all other steps together, and its full-budget cost was not measured. `--max-iterations` gives an
intermediate budget; fewer iterations give smaller regions and other costs. Every search is local and bounded, and the
regions come from finite samples, so a result proves no global optimum and no infeasibility.

## Native entry points

From `designoptrs`, run the continuous-area example with:

```text
cargo run --release -p designopt-examples --bin application_continuous_area_stiffness
```

The UAV examples use the bundled quadrotor catalogue of the `applications` module:

```text
cargo run --release -p designopt-examples --bin application_uav_seed_search
cargo run --release -p designopt-examples --bin application_uav_product_family -- --fast-first-run
cargo run --release -p designopt-examples --bin application_uav_product_family -- --preview
```

Omit `--fast-first-run` for the full study. `--preview` evaluates the stored designs and runs no search.
Add `--catalogue-folder DIRECTORY` to read the five component facet files of a caller folder instead.

The commands are interactive learning entry points. Each saves a run folder below `RESULTS` by default;
`--output DIRECTORY` replaces `RESULTS`, and `--no-save` writes no file.
The default continuous-area study is a long run and very long in the debug build, so add `--release`, or pass `--fast-first-run`.
