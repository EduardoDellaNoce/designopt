# Engineering application models

These applications use native Rust numerical methods. Each model states its units and numerical limits.
The examples support design exploration. Their simplified physics do not establish real product safety or availability.

## Quadrotor voltage and speed evidence

`designopt-applications` evaluates thirteen component properties per design row.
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
The same factor serves the existing bracketed cycloid solve and sampled curve.
The solve retains its per-coordinate reconstructed endpoint check before writing exact endpoint samples.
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
The example prints the box area relative to the largest analytic good box and the exact good share.
In the default run these are 102.7 percent and 99.90 percent: the box is slightly larger than the largest good box,
and a thin part of it violates a requirement. An independent sampled purity remains as separate evidence.

## Continuous-area parallel bars

`continuous_area_stiffness::two_bar_continuous_area_stiffness` returns one stiffness per design row.
Half the positive finite area samples belong to each bar.
One sample gives a constant section. More samples use shape-preserving piecewise cubic Hermite interpolation.
The interpolation points span each bar at equal spacing.

The model integrates axial compliance `1/(E*A(x))` with the trapezoidal rule.
The reciprocal compliance gives one bar's stiffness. Parallel stiffnesses add.
The numerical grid is part of the approximation. Increase its point count to assess convergence.
Unrepresentable compliance or total stiffness raises a named numerical error.

`run_continuous_area_study` compares box, planar, and corner solution spaces.
`ContinuousAreaStudyOptions::default()` is the study configuration: two area values per bar, 100 samples per
iteration, 20 fixed iterations per phase, and 50 integration points.
Two values per bar make each component two-dimensional, so planar trimming can cut with oblique planes and corner
removal with axis-aligned corners. With one value per bar, every component is an interval and all three methods return boxes.
The growth rate is 0.02. The study disables leanness and retains complete geometry-search defaults.
Tests and quick runs pass every budget field explicitly.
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
Use `run_continuous_area_study_with_progress` to observe method and validation messages as work occurs.
After each search, a message gives its termination, normalized measure, model rows, and search time.
After each validation, a message gives the valid draws, the purity, and its 95 percent Wilson interval.

With fixed iteration counts, every search runs all its iterations, so a termination reason describes only the
last consolidation batch. `ConsolidationComplete` means that every design of that batch was good (the default
consolidation purity target is 1). `IterationLimit` means that at least one was bad; the search still returns its region.
At a sampled purity `p`, a pure batch of `n` designs has probability `p^n`, about 0.37 for `p = 0.99` and `n = 100`.
The reason can therefore change with the seed.

## UAV starting designs and repair

An unmanned aerial vehicle (UAV) seed is a starting design that satisfies one product's requirements.
`uav_problem` returns five products, their design bounds, payloads, requirements, and stored starts.
It reads no files and runs no search.
`uav_variant_evaluator` requires explicit caller-owned component catalogues.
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

Below hover thrust, modeled speed is zero and its deficit has no useful gradient.
The bridge adds `1-thrust_to_weight` only to an already-positive speed deficit.
This gives repair a direction toward hover while preserving every qualification sign.
Infinite deficits become signed unit values only in solver residuals.
Independent qualification always uses original deficits.
The start budget limits local work. An incomplete search does not prove global infeasibility.

## UAV product family: boxes and shared components

`application_uav_product_family` qualifies one seed per product, searches one box per product, and compares the boxes.
A box starts at the qualified seed, as a box of zero volume. Growth and trimming can move the box away from the seed.

The comparison works one catalogue component at a time: motor, frame, electronic speed controller, battery, and propeller.
`box_commonality` receives the component columns, so each overlap pattern is decided by the exact intersection of the
product boxes in those columns. For each largest group of products whose boxes overlap, `find_common_design` searches one
shared component design inside every box of the group. Each candidate must also lie inside the component catalogue hull.
The search receives the hull facets as linear rows `-n dot x <= -n dot p` (facet point `p`, inward normal `n`).
These rows describe the hull exactly, so the linear-program test sees the physical feasibility constraint.

A box is a product of intervals. A product design that takes the shared component and keeps its other coordinates
inside its box therefore stays inside its box. The boxes are sampled evidence, so the example checks each witness:
it evaluates the center of each product box, and the same center with the shared component, with that product's model.

The default run uses the box SSO defaults (100 samples per iteration, 40 iterations in total), every overlap pattern of
every component, and the shared-design search defaults. With the DesignOptPy quadrotor catalogue, the default run finds
that Indoor and Surveyor can share a controller design, and both product checks pass.
`--samples 100 --iterations 6 --pattern-limit 20 --shared-evaluations 200` gives the former small budget.

## Native entry points

From `designoptrs`, run the continuous-area example with:

```text
cargo run --release -p designopt-examples --bin application_continuous_area_stiffness
```

Supply a folder with the five component facet files to the UAV example explicitly:

```text
cargo run -p designopt-examples --features catalogue-io --bin application_uav_seed_search -- CATALOGUE_FOLDER
```

The commands are interactive learning entry points. They write no file.
The continuous-area study is long in the debug build, so add `--release`, or pass its fast first run options.
