# Native population optimization

The `designopt_point::population` module provides six independent Rust algorithms.
The numerical code calls no Python or other external runtime.
All design matrices store one design per row and use `ndarray` 0.17 with `f64` coordinates.
The `benchmarks` module supplies sample-major mathematical and engineering response functions.
The lesson `point_population_search` of `designopt-examples` compares the genetic algorithm, differential evolution, and
particle swarm on the Himmelblau function and prints the order-2 stability test of the swarm.

## Start a scalar solve

Scalar methods use the existing mutable `Objective` callback.
The callback returns one scalar for one design vector.
A callback can store counters, caches, or other local state.
No `Send` or `Sync` bound is required.
Numerical interpretation assumes repeated calls describe the same objective function.

```rust
use designopt_core::{DesignBox, Result};
use designopt_point::population::{differential_evolution, DifferentialEvolutionOptions};
use ndarray::{array, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0])?;
let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
    Ok((x[0] - 0.3).powi(2) + (x[1] + 0.5).powi(2))
};
let mut rng = ChaCha8Rng::seed_from_u64(7);
let options = DifferentialEvolutionOptions::default();
let result = differential_evolution(
    &mut objective, &bounds, None, &mut rng, &options, None,
)?;
if let (Some(point), Some(value)) = (result.point, result.objective_value) {
    println!("best observed design: {point}; scalar: {value}");
}
println!("status: {}", result.status.status().as_str());
println!("stopped because: {}", result.status.as_str());
# Ok::<(), designopt_core::DesignOptError>(())
```

`None` requests a generated initial population.
`Some(initial.view())` preserves supplied rows and samples only the missing rows.
Initial rows must already be finite and inside the inclusive box.
An empty initial matrix must still have the box's coordinate count.
Initial rows cannot exceed the configured population size.
CMA-ES instead accepts exactly one initial mean through `initial_mean`.

All methods accept a caller-owned mutable random number generator, abbreviated RNG.
Create a new generator with the same seed to replay a solve with the same code and options.
Reusing one mutable generator continues its stream.
The native generator and draw order do not reproduce NumPy trajectories.
When the generator is a `ChaCha8Rng`, every population and Pareto result records `initial_rng_state`: a copy of the generator after input validation and before the first draw.
Pass a clone of it as the generator, with the same inputs, options, and deterministic callbacks, to repeat the run, also after the caller advanced its generator.
DesignOptPy records the NumPy bit-generator state under the same name.
Another generator type gives `None`, because the generic `Rng` interface cannot copy its state; clone such a generator before the solve instead.
Direct sampling of explicit points draws nothing, so it also records `None`.
The record needs a downcast, so the entry points take `rng: &mut (impl Rng + 'static)`.

## Bounds, observations, and budgets

Bounds must be finite and have finite coordinate widths.
Rescale coordinates if subtracting their bounds overflows.
Fixed coordinates are valid and stay fixed.
The original scalar and Pareto entry points use continuous boxes without general residual constraints.
Their feasibility evidence checks the selected observation against the supplied box.
The domain entry points below also support physical constraints and integer coordinates.

`InvalidObjectivePolicy::Error` rejects NaN and either infinity as an evaluation error.
Every scalar method, including genetic search, defaults to `Error`.
`PositiveInfinity` explicitly admits positive-infinite rejection merits.
NaN and negative infinity remain errors under that policy.
`InvalidObjectivePolicy::Reject` counts the call and stores an explicit invalid marker.
The public population observation is then `None`, not zero or an unevaluated sentinel.
Invalid observations rank after every finite observation.
They cannot establish scalar population-spread convergence.
Callback errors always propagate, including under `Reject`.

`max_evaluations` caps objective plus nonlinear-constraint callback rows.
Initialization and invalid observations consume that total budget.
Initialization is atomic: admit the complete planned population before either callback starts.
A denied initialization invokes no callback and returns no evaluated population.
Its first planned row can remain as `point`, with `objective_value = None`.
`planned_initial_population` retains the plan when population retention is enabled.
`qualification_available = false` distinguishes missing observations from evaluated infeasibility.
Python returns `feasible = None` for this unavailable evidence.
An optional clone-shared `EvaluationLedger` joins nested calls. None starts an independent unlimited ledger.
The local `max_evaluations` cap still applies.
Counts distinguish objective rows, constraint rows, and actual callback batches.
Generation-based methods reserve their complete next evaluation batch before invoking the callback.
A callback whose `accepts_row_batches` returns true receives each admitted batch in one `evaluate_rows` call.
The batches are the initialization, each generation, and each sampling batch. Domain methods send one batch per channel.
Acceptance then reads the values in row order, so the designs, the random stream, and the selections stay the same.
`objective_batches` and `constraint_batches` then count one batch per call.
They can leave unused budget when a complete generation does not fit.
Differential evolution reserves only changed trials. Genetic search reserves only novel selected rows.
A shared-ledger denial remains sticky. Public status reports the budget stop and preserves `solver_status`.
Swarm, CMA-ES, and Pareto search reserve every offspring or moved population row.
An incomplete generation never appears as a completed history record.

`PopulationOptions::objective_threshold` (default `None`) stops differential evolution, particle swarm, and the genetic algorithm when the best member reaches the target.
The test runs after the initial population, unless the box is fixed, and after each completed generation, after the progress callback and before the convergence test.
A stop request of the callback keeps priority. `Some(-inf)` disables the test, `Some(+inf)` stops at the first acceptable best member, and NaN is an input error.
The plain routes stop at the best finite objective at or below the target and report `PopulationStop::ObjectiveThreshold`.
The domain routes require a physically feasible incumbent whose ranked scalar (the objective under `FeasibleFirst`, the merit under `ScalarMerit`) is finite and at or below the target, and report `FeasiblePopulationStop::ObjectiveThreshold`.
So an infeasible low-merit incumbent never stops a scalar-merit run. The stop is a qualified success, not a convergence certificate.
Testing the initial population can save one generation of work. CMA-ES has no such option; direct sampling has its own `BruteForceOptions::objective_threshold`.

## Differential evolution

Call `differential_evolution` with `DifferentialEvolutionOptions`.
The default population has 40 members and permits 100 generations.
At least four members are required. Three distinct other rows define each donor as `a + F*(b-c)`.
The donor sources exclude the target.
The default mutation factor is 0.8; finite factors in `(0,2]` are valid.
Use the full factor, then clip each donor coordinate independently.
Domain solvers also project integer donor coordinates before crossover.
The default crossover probability is 0.5.

`DifferentialCrossover::Binomial` is the default. It selects coordinates independently and forces one donor coordinate.
`WholeVector` remains an explicit alternative: one random decision chooses the complete donor or target.
After projection, a trial identical to its target reuses that target observation.
Only changed trials require objective and constraint callbacks.
The alternative crossover changes exploration and can change solution quality.
Strict scalar improvement decides each target replacement.
Each target's finite objective therefore never increases through selection.

Optional records retain source indices, starting population, clipped projected donors, crossover choices,
trials, and accepted-replacement masks.
These choices remain visible even when donor and target coordinates happen to be equal.
The records also keep the random decision draws and the mutation vectors, as DesignOptPy does.
`base_vectors` holds `x_r1` and `difference_vectors` holds the unscaled, unclipped `x_r2 - x_r3` of each target,
so each donor is the clipped (and integer-projected) `base_vectors + F * difference_vectors`.
`recombination_factors` holds the uniform draws in `[0, 1)` that crossover compared with the crossover probability.
Binomial crossover draws one value per coordinate and none at the forced coordinate, which holds NaN.
Whole-vector crossover draws one value per target, and every coordinate of the row holds it.
Both strategies also draw one row value under binomial crossover; it decides nothing there and is not recorded.
The records add no draw, so seeded runs do not change.

## Particle swarm

Call `particle_swarm` with `ParticleSwarmOptions`.
The default swarm has ten members and permits 100 generations.
Default inertia is 0.7298. Cognitive and social weights are each 1.49618.
Default velocity magnitude is 0.2 of each coordinate width.

Each velocity combines its preceding continuous velocity with two memory displacements.
Personal memory contains the particle's best finite observation.
Global memory contains the best finite observation across the complete solve.
Each personal memory changes only after strict improvement.
Invalid memories contribute no cognitive or social pull.

`SwarmCoefficients::PositiveUniform` is the default. Draw attraction weights independently for every coordinate.
`Fixed` and `SignedUniform` remain explicit alternatives.
Negative signed weights repel a particle from its memories.
These named choices change exploration and can change solution quality.

`VelocityBounds` accepts a common magnitude, per-coordinate magnitudes, or explicit ordered vectors.
All limits are fractions of their corresponding design widths.
Fixed coordinates override velocity limits with zero velocity.
Clip velocity components, then clip proposed positions independently to the box.
Zero only a velocity component whose raw proposed position crosses its bound.
Retain other continuous components, including momentum lost from visible displacement by integer rounding.
`particle_swarm_with_velocity_sampling` accepts a sampler of the physical velocity box.
Zero generations perform no initial velocity draws and invoke no velocity sampler.
The reported global incumbent can be absent from the final current swarm.
Optional records retain starting memories, moved positions, displacements, updated memories, and improvements.

## Genetic algorithm

Call `genetic_algorithm` with `GeneticAlgorithmOptions`.
Defaults preserve normalized fitness, roulette-wheel selection, heuristic crossover, and uniform-coordinate mutation.
The default population has 40 members and permits 100 generations.
Default crossover rate is one; mutation selects each individual with probability 0.5.

Fitness converts lower scalar objectives to larger nonnegative parent-selection weights.
Normalized fitness maps the finite best to one and worst to zero.
A finite nonnegative exponent controls selection pressure. Exponent zero gives every finite row equal weight.
Constant finite observations receive equal positive weights.
Invalid observations receive zero weight when any finite observations exist.
A population without a finite objective stops with `NoFiniteCandidate` before parent selection.
An earlier finite incumbent remains available.
Rank fitness is a named alternative and uses stable source order to break ties.

Roulette-wheel selection samples according to fitness and excludes the first parent from the second draw.
If the remaining weights are zero, the second draw is uniform over other members.
Tournament selection is a named alternative with a positive candidate count.
Different pairs can repeat the same members.

Heuristic crossover copies the fitter parent and extrapolates another child away from the worse parent.
Equal fitness selects the second parent as the fitter parent.
Arithmetic crossover uses complementary convex averages.
Variable-exchange crossover selects coordinate sources independently.
Project offspring to the box after crossover.
Form `floor(population_size/2)` pairs; an odd final slot remains available for mutation.

Uniform-coordinate mutation resamples one coordinate of each selected individual.
Gaussian mutation instead perturbs every free coordinate using a width-scaled normal draw.
Project mutated candidates to the box.
These named alternatives change exploration and can change solution quality.

After projection, compare selected proposals with the generation-start population.
Reuse the first equal row's original observation. By default, novel duplicate siblings remain separate evaluations.
`GeneticAlgorithmOptions::reuse_equal_designs` (default false) also keeps every evaluated design by its exact coordinate bits.
A changed proposal equal to a stored design, or to an earlier sibling of its batch, then takes that observation without a call.
Evaluation draws no random numbers, so a deterministic objective gives the same search path with fewer calls.
The reuse assumes a deterministic objective. A budget-limited run continues further, and memory grows with the distinct designs.
The domain form uses `PopulationFeasibilityOptions::reuse_equal_designs` instead and rejects the scalar switch.
`evaluation_is_reused` records each reuse decision.
Invoke a mutation callback only when at least one row was selected.
Increment each member's age, then replace it after strict improvement or excessive age.
The default maximum age is ten; replacement occurs when the incremented age exceeds ten.
Accepted selected proposals have age one. Unselected unchanged rows retain their incremented age.
Under an explicit `PositiveInfinity` policy, age replacement can admit a rejection merit. A later all-rejected generation stops before selection.
Retain the best finite observation separately, so age replacements cannot erase the incumbent.
Optional records retain parents, weights, variation stages, replacement decisions, and ages.
They also keep the uniform draws that decided the variation, as DesignOptPy does: `crossover_factors`, one per parent pair
(pair `p` crosses rows `2p` and `2p + 1` when its draw is below the crossover rate), and `mutation_factors`,
one per member (a member mutates when its draw is below the mutation rate). The records add no draw.

## Covariance matrix adaptation

Call `covariance_matrix_adaptation` with `CovarianceMatrixAdaptationOptions`.
This implements the covariance matrix adaptation evolution strategy, abbreviated CMA-ES.
Defaults permit 300 generations, 100000 objective calls, and normalized initial step size 0.2.
An unspecified offspring count uses `4 + floor(3*ln(free_dimension))`.
An explicit count must be at least four.

Normalize free coordinates to `[0,1]` and remove fixed coordinates from the distribution.
The initial result population contains only the evaluated initial mean.
Sample `mean + sigma*C^(1/2)*z`, where `z` contains independent standard normal values.
`C` is the full covariance matrix; its off-diagonal terms represent coordinate correlations.
The default boundary repair repeatedly mirrors coordinates at both faces.
Clipping is a named alternative and can accumulate observations on a face.
Both repairs change the unrestricted Gaussian sampling distribution near the bounds.

Rank finite offspring and recombine the best half using positive logarithmic weights.
Whitening applies the inverse covariance square root to a mean displacement.
It removes the distribution's current directional scaling from that displacement.
Accumulate whitened displacements in the step-size path.
Compare its norm with the expected normal-vector norm to adapt sigma.
A second accumulated path supplies the rank-one covariance update.
Weighted repaired parent displacements supply the rank-mu update.
Here, mu is the number of selected parents.
Floor covariance eigenvalues relative to the largest eigenvalue to keep whitening defined.

This variant has no active negative parent weights, automatic restarts, or elitist parent selection.
Retain the best observed design separately from the distribution and current offspring.
Under `Reject`, fewer finite offspring than the parent count causes `InsufficientValidOffspring`.
The result can still contain an earlier finite incumbent, with `success = false`.
Internal arithmetic failure returns `NumericalError` with the last evaluated observations.
Stable Euclidean path norms avoid intermediate square overflow.
Convergence is tested before the numerical range, as in Python.
A contracted distribution with flat values meets the stated test, even after its step size underflows.
Without flat values, a step size at or below the smallest positive normal value returns `NumericalError`.
Optional records retain free indices, means, covariances, evolution paths, scales, parents, and weights.

## Pareto search

Call `pareto_search` with `ParetoSearchOptions` and a `MultiObjective` callback.
The callback returns at least two objective values for one design.
Its vector length must remain constant throughout the solve.
All objectives are minimized directly, without scalarization.
The lesson `pareto_search_demo` of `designopt-examples` runs Pareto search on a problem whose constrained front and
hypervolume (`1251/1536` up to `[1, 1]`) are known, with a reachable and an unreachable hypervolume target.

```rust
use designopt_core::{DesignBox, Result};
use designopt_point::population::{pareto_search, ParetoSearchOptions};
use ndarray::{array, Array1, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

let bounds = DesignBox::new(array![0.0], array![1.0])?;
let mut objectives = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
    Ok(array![x[0].powi(2), (1.0 - x[0]).powi(2)])
};
let options = ParetoSearchOptions { max_iterations: 10, ..Default::default() };
let result = pareto_search(
    &mut objectives, &bounds, None, &mut ChaCha8Rng::seed_from_u64(9), &options, None,
)?;
println!("observed tradeoffs: {}", result.pareto_designs.nrows());
# Ok::<(), designopt_core::DesignOptError>(())
```

Default population size is 100, with 100 generations and matching offspring count.
Default crossover rate is 0.8; per-coordinate mutation rate is 0.2.
Default Gaussian mutation scale is 0.1 of each coordinate width.

### Archive stall and hypervolume target

The search stops after the archive changed by at most `front_tolerance` for `max_stall_iterations` generations.
This archive stall is the convergence test of Pareto search. It reports `solver_status` `archive_stall`, the public status `converged`, and `success` true for a nonempty feasible archive.
The stall shows only that random variation found no material archive change. It proves neither a complete front nor Pareto stationarity.
A constrained archive that stalls and loses every row in the final check reports `infeasible`.

`hypervolume_target` adds a second checkable success criterion. Its default `None` changes nothing.
A stall before the target still reports `converged`; a caller that requires the target reads `objective_threshold`.
`HypervolumeTarget` holds a finite `reference_point`, one value per objective, and a positive finite `target`.
The hypervolume of an archive is the measure of the objective region that the archive dominates up to the reference point.
`hypervolume::pareto_hypervolume` computes it without sampling: a staircase sum for two objectives,
and hypervolume by slicing objectives (HSO) for more, with work that grows at most like `n^(m-1)`.
Each objective is scaled by an exact power of two first, so a thin box keeps its measure.
A value beyond the floating-point range is unavailable (`None`) and never reaches a target.
The first evaluated objective vector fixes the objective count. A reference point of another width is then an input error at once.
The check does not wait for an archive row, so a constrained run whose archive stays empty also returns this error.
`ParetoSearchOptions::hypervolume_options` passes `HypervolumeOptions` to the target measure.
Its default keeps the exact slicing on one thread. `workers` changes only the run time.
`remove_dominated_rows`, `remove_contained_section_rows`, and `dimension_sweep` keep the exact measure, but their sums have other terms.
The last bits can then differ, so a value at the target boundary can change the stop generation and the counts.

After each archive update, including the initial archive, a hypervolume at or above the target stops the run with `ObjectiveThreshold` and success.
A reached target takes precedence over a progress-callback stop of the same generation.
Every generation record holds `hypervolume`, and the result holds `final_hypervolume` and the `hypervolume_target`.
The constrained form recomputes the hypervolume on the independently checked archive.
It keeps the success only when the checked archive still reaches the target.
Otherwise the public status is `final_objective_threshold_failed`, or `infeasible` when no row remains.

A design dominates another when every objective is no worse and one improves beyond `front_tolerance`.
Exact weak comparisons preserve an acyclic dominance relation.
The default tolerance is 1e-6 in raw objective units.
Rank observations by nondominance fronts.
Within each front, crowding distance sums normalized neighboring objective gaps.
A raw objective span that exceeds finite `f64` range produces a numerical error. Rescale that objective.
Stable scaled arithmetic remains in use after this admission check.
Boundary observations receive infinite crowding distance.
Larger distance favors less crowded tradeoffs.

Binary tournaments select parents by rank and then crowding.
Convex crossover and Gaussian mutation produce feasible clipped offspring.
Rank combined parents and offspring to choose survivors.
Keep a separate finite nondominated archive of observed design/objective pairs.
Remove exact duplicate pairs.
An optional archive-size limit retains crowding-selected representatives.
The cap reduces memory and comparison work, but it can discard useful tradeoffs.
The default archive has no cap.

Archive stall uses the larger maximum nearest-neighbor distance in both directions.
This is the Hausdorff distance in raw objective coordinates.
Different archive sizes and an empty prior archive count as changed.
The default stall window is ten generations.
Changing an objective's units changes the dominance margin and stall threshold.
Use coherent objective scales when selecting this shared tolerance.
Optional records retain the archive, survivor population, work, front change, and stall count.
With `history.populations`, each record also keeps `offspring`: the children made and evaluated in its generation,
in generation order, with their raw objective vectors, as DesignOptPy does. The domain form keeps them as candidates with residual evidence.
`front_change` and `stall_iterations` are the values of the stall test of that generation.
Each retained record then adds `offspring_size` rows of memory; `history.populations = false` drops them with the survivor snapshots.
Selection diagnostics retain the combined-population ranks and crowding distances used for each surviving row.
Signed zeros compare equally when ordering objective values, consistent with weak dominance.

## Brute-force sampling

Call `brute_force_sampling` with `BruteForceOptions`.
This method compares samples directly and uses no variation or motion model.
The default generated sample count is 1000.
`PopulationSampling` selects uniform or randomized Latin-hypercube generation.
Latin-hypercube generation uses random permutations and jitter, without maximin refinement.
`BruteForceOptions::initial_designs` holds designs that run first, inside the same budget.
A supplied design is known evidence, and it costs one row. The generator fills the remaining rows.
Alternatively, pass explicit finite box-feasible sample rows through `points`. These rows replace the initial designs.
Explicit rows replace generation, but they do not override the hard evaluation budget.

By default, one sampler call generates every planned row before the first batch.
`BruteForceOptions::lazy_sampling` (default false, as DesignOptPy `lazy_sampling`) generates the rows of each batch just before the batch is evaluated.
Each batch first takes the remaining initial designs; one sampler call then supplies its missing rows, and a batch that the initial designs fill makes no call.
A batch that the budget denies is not generated, so a threshold, callback, or budget stop leaves later rows ungenerated, and the generator stops earlier.
The default uniform sampler draws one value per free coordinate in row order, so lazy batches give exactly the rows of one eager call.
A Latin hypercube or a custom sampler builds one design per call, so one call per batch can give another row set.
`planned_initial_population` then holds the supplied initial rows and every generated row, in order.
Lazy sampling applies to generated rows only; with explicit `points` it is an input error.
DesignOptPy learns of a budget denial only at the callback, so it generates the denied batch first. After a denied run the generator states therefore differ,
and a run whose first batch is denied returns the first supplied initial row here, or no point without one, where DesignOptPy returns the first generated row.

Check the optional objective threshold after each completed batch. NaN is invalid.
Negative infinity disables threshold success; positive infinity accepts any finite feasible observation.
An unspecified batch size uses `ceil(sqrt(sample_count))` rows with or without a threshold.
Explicit samples that end exactly at the evaluation cap report `MaxEvaluations`.
A batch can include observations after its first threshold hit.
The final population contains all evaluated rows when retention is requested.
The initial population contains only the first evaluated row.
Optional batch history contains the best finite observation so far.
With `history.populations`, each batch record also keeps the rows of its own batch, and no earlier rows.
The records together therefore hold every evaluated sample exactly once, and history memory grows linearly with the sample count.
The domain form follows the same rule. Its record checks of spread and physical feasibility still read every evaluated row.

## Constrained and integer population methods

Use the additive `_with_domain` entry points for differential evolution, swarm, genetic search, covariance adaptation, and direct sampling.
These are additive entry points. Existing solver signatures, defaults, and result types remain available.

`PopulationProblem` binds the existing `Objective`, box, optional `NonlinearConstraints`, and integer-coordinate indices.
The constraint callback and tolerance vectors come from the existing `constrained` component.
Inequalities satisfy `c_i(x) <= inequality_tolerance_i`.
Equalities satisfy `abs(h_i(x)) <= equality_tolerance_i`.
The solvers evaluate the original scalar and residuals directly. They do not replace them with a penalty objective.
Physical labels qualify the recorded residual observations.
They do not quantify model uncertainty or establish repeatability of a stochastic callback.

```rust
use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{ConstraintResiduals, ConstraintTolerances, NonlinearConstraints};
use designopt_point::population::{
    differential_evolution_with_domain, DifferentialEvolutionOptions,
    PopulationFeasibilityOptions, PopulationOptions, PopulationProblem,
};
use ndarray::{array, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

let bounds = DesignBox::new(array![0.0], array![4.0])?;
let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0].powi(2)) };
let mut residual = |x: ArrayView1<'_, f64>| {
    ConstraintResiduals::new(array![2.0 - x[0]], array![])
};
let mut constraints = NonlinearConstraints::new(
    &mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?,
)?;
let mut problem = PopulationProblem::new(&mut objective, &bounds);
problem.constraints = Some(&mut constraints);
problem.integer_variables = vec![0];
let initial = array![[0.0], [1.0], [2.0], [4.0]];
let options = DifferentialEvolutionOptions {
    population: PopulationOptions { population_size: 4, ..Default::default() },
    ..Default::default()
};
let result = differential_evolution_with_domain(
    &mut problem, Some(initial.view()), &mut ChaCha8Rng::seed_from_u64(7),
    &options, &PopulationFeasibilityOptions::default(), None,
)?;
let incumbent = result.best_feasible.expect("the supplied population includes a feasible design");
assert_eq!(incumbent.point[0], 2.0);
assert_eq!(incumbent.objective_value, Some(4.0));
# Ok::<(), designopt_core::DesignOptError>(())
```

The unconstrained integer optimum of this quadratic is zero.
The physical inequality requires `x >= 2`.
The feasible integer optimum is therefore two, with scalar value four.
The result also retains the lower infeasible objective, so the feasibility decision remains inspectable.

### Integer projection

Integer indices are distinct, zero-based coordinate indices.
Validate `ceil(lower) <= floor(upper)` for every declared integer coordinate.
Reject empty integer intervals before drawing samples or invoking callbacks.
An integer coordinate fixed at a noninteger value is therefore invalid.

Project every initial and trial design before either original callback.
First clip to the original box.
Then round declared integer coordinates and clip them to `ceil(lower)` through `floor(upper)`.
`IntegerProjection::TiesToEven` matches the nearest-integer rule used by NumPy `rint`.
`TiesAwayFromZero` is an explicit alternative for exact half ties.
This choice can change the explored integer designs and solution quality.
Only represented `f64` integers belong to this numerical domain.
Very large integer intervals do not imply exact representation of every mathematical integer.

Default initialization still samples a continuous box, then rounds integer coordinates.
This preserves the existing sampler choice, including optional Latin-hypercube initialization.
Rounded samples are not generally uniform over the integer lattice.
Duplicate projected designs remain separate population rows and, by default, consume actual callback calls.
`PopulationFeasibilityOptions::reuse_equal_designs` (default false) stores every evaluated candidate by the exact bit pattern of its projected design.
A later equal design then reuses the stored candidate without a callback or a reserved row, and `reused_evaluations` counts it.
The genetic algorithm then also reuses equal siblings and designs of earlier generations, and marks them in `evaluation_is_reused`.
The reuse assumes a deterministic model. A budget-limited run can then continue further, so its result can differ.
Memory grows with the number of distinct designs.
Differential evolution does not enumerate the integer lattice or certify its global optimum.

### Feasible-first comparison

A physically feasible trial replaces an infeasible target, regardless of their scalar ordering.
Two physically feasible observations compare finite original objectives.
A finite objective ranks before an invalid objective marker.
Two infeasible observations compare their largest tolerance-adjusted residual excess first.
An exact violation tie then compares finite original objectives.
This rule does not require arbitrary penalty weights or objective/constraint unit conversion.
The violation still uses the supplied residual units after applying tolerances.
Rescaling one residual changes infeasible ranking. Scale its tolerance consistently.
This rule is the default `ConstraintSelection::FeasibleFirst` of `PopulationFeasibilityOptions::constraint_selection`.
It applies to every constrained population method, and DesignOptPy shares it as `constraint_selection="feasible-first"`.
Tradeoff: a run can use more evaluations than a scalar search, because infeasible objective agreement cannot stop it.

`ConstraintSelection::ScalarMerit` ranks two designs by their merit only, as DesignOptPy `constraint_selection="scalar-merit"` does.
The merit is `FeasiblePopulationCandidate::merit`.
Replacements, swarm memories, the incumbent, the spread and singleton tests, the genetic fitness, and the CMA-ES parents then read the merit.
No convergence test waits for a physically feasible population, so `infeasible_spread` is not read.
The constraints still qualify the returned design: `feasible` and `public_status()` read its physical feasibility.
`best_merit` keeps the lowest-merit observation and selects `point` in this mode. `objective_value` stays the original objective.
Tradeoff: scalar-merit can return an infeasible design with a lower objective than every feasible observation, and agreement among infeasible designs can stop it.
Differential evolution, particle swarm, the genetic algorithm, and CMA-ES support both modes.
Direct sampling and Pareto search rank feasible first only, so they reject `ScalarMerit` with an input error.
`ScalarMerit` also rejects `InfeasibleObjectiveEvaluation::Skip`, because it reads every objective.
A problem without constraints gives the same run in both modes.

The merit terms come from `PopulationFeasibilityOptions::evaluation`, the `EvaluationOptions` merit policy of the `merit` module, as DesignOptPy `PopulationOptions.evaluation` does.
With the original objective `f`, the inequality residuals `c`, and the equality residuals `h` of a design, the merit is
`f + sum(lambda_i * c) + sum(w_i * max(c, 0)) + sum(lambda_e * h) + sum(w_e * |h|) + [r > 0] * (r * sum(B(c)) + (sum(P_i(c)) + sum(P_e(h))) / r)`.
The multipliers `lambda`, the nonnegative merit weights `w`, the penalty constant `r`, the penalties `P`, and the barrier `B` are fields of the policy.
Without a term the merit is the original objective. A positive-infinite objective or a rejecting residual gives the merit positive infinity, and no penalty or barrier runs for it.
The terms move the scalar-merit ranking toward the feasible region with weights in objective units. They never decide feasibility; the residual tolerances decide it.
The policy has effect only under `ScalarMerit`. These combinations are input errors before any draw or callback:
a merit term under `FeasibleFirst` (also without constraints, as in DesignOptPy), a scalarizer in any domain population method (the domain objective is already scalar), and a merit term or a scalarizer in direct sampling and Pareto search.
A term is a penalty or barrier callback, or a nonzero penalty constant, multiplier, or merit weight.

For an inequality, the excess is `max(c_i - tolerance_i, 0)`.
For an equality, the excess is `max(abs(h_i) - tolerance_i, 0)`.
The violation of a design is its largest excess.
Each candidate retains the original residuals and the largest untoleranced raw violation.
A tolerated positive residual can therefore be physically feasible while its raw violation remains positive.

Every nonfinite residual is a callback error by default.
Under `NonlinearConstraints::with_rejection`, positive-infinite inequalities and either infinite equality reject a design.
Negative-infinite inequalities are then inactive.
NaN residuals and wrong callback dimensions remain callback errors under both policies.
The objective's `Reject` policy does not hide constraint errors.

### Independent callback budgets

The solver's `max_evaluations` is the hard total objective-plus-constraint row cap.
`PopulationFeasibilityOptions::max_constraint_evaluations` is a separate hard residual-callback cap.
The default constraint cap is `None` (unlimited). It is ignored when no constraint callback is declared.
`counts.objective` and `counts.constraints` count actual callback rows separately.
`objective_batches` and `constraint_batches` count actual callback invocations.
Each native scalar callback is one row and one batch. A vector result still consumes only one row.

Reserve both callback slots before evaluating a design.
Call the original objective first, then physical constraints at that same projected design.
Both callbacks run even for physically infeasible observations.
This preserves original objective evidence for diagnostics and exact violation-tie comparisons.
`PopulationFeasibilityOptions::infeasible_objective` selects this order. Its default `Evaluate` is the order above.
`Skip` calls the constraints first and calls the objective only when every residual meets its tolerance.
A skipped design stores `objective_value = None` and `objective_skipped = true`.
Tradeoff: `Skip` saves the objective calls of infeasible designs, but exact violation ties lose their objective tie-break, and `best_objective` and the objective spread test see fewer values.
Differential evolution, particle swarm, direct sampling, and Pareto search accept `Skip`.
The genetic algorithm and covariance adaptation reject it, because they select among finite objectives.
If either callback fails, propagate its error unchanged.
No partially evaluated design enters the population or the retained best records.
A zero constraint cap with declared constraints returns no fabricated feasibility and invokes neither callback.

Differential evolution and genetic search reserve every changed, uncached trial in their complete generation.
Swarm reserves the complete moved population. Covariance adaptation reserves the complete offspring generation.
It can leave unused objective or constraint budget when that batch cannot fit.
Direct sampling reserves complete batches. A constraint or total cap does not silently shrink a batch.
An explicit batch size preserves complete-batch stopping and can leave unused budget.
Finishing the supplied sample set can shorten the final batch.
Explicit points do not override either callback cap.

When both callbacks use one expensive physical model, the caller can memoize one proposal across the callback pair.
The callbacks remain separate native invocations and are counted separately.
The physical model can maintain its own leaf-work ledger.
Callback errors, including work-exhaustion wrappers, are never converted to invalid scalar observations.
An adapter can preserve a richer typed failure in its own side channel before returning the callback error.

### Physical feasibility and numerical stopping

`population_spread_satisfied` measures only the finite range of the ranked values: the original objectives, or the merits under `ScalarMerit`.
It uses the range tolerance of the default stop test: `convergence_tolerance` when it is set, else `population_tolerance`.
The qualification of a `PopulationSpread` stop reads the same value, so a spread stop qualifies with the tolerance of the test that stopped the run, as in DesignOptPy.
`all_physical_feasible` independently checks the current designs and original residual tolerances.
Under `FeasibleFirst`, one feasibility gate applies to every convergence test: the spread and singleton tests, the CMA-ES sampling-spread test, and a custom convergence callback.
The default `InfeasibleSpreadPolicy::ContinueSearch` lets a passed test stop the run only while every current design is physically feasible.
`StopWithEvidence` lets a passed test stop earlier, with separate physical evidence.
That shortcut can miss feasible regions or better feasible designs.
An infeasible stop under `StopWithEvidence` always has `success = false`, even when an earlier feasible incumbent exists.
Under `ScalarMerit` no gate applies, and `infeasible_spread` is not read.

`FixedDomain` means every coordinate has one admissible represented value and that value was evaluated.
It does not imply that the physical constraints are satisfied.
Differential evolution, particle swarm, the genetic algorithm, and CMA-ES report `NoFiniteCandidate` instead when that only design has no finite ranked value, as DesignOptPy does.
Under `ScalarMerit` the ranked value is the merit, so a merit term can cause this at a physically feasible design: for example, a barrier gives a design on the constraint boundary the merit `+inf`.
Under `FeasibleFirst` it is the original objective, which an `InvalidObjectivePolicy` other than `Error` can leave without a finite value.
A skipped objective keeps `FixedDomain`, because the skip happens only at a physically infeasible design.
A fixed domain reports one of these two stops before any objective-threshold test.
`ObjectiveThreshold` requires a physically feasible incumbent with a finite ranked scalar, in direct sampling and under `PopulationOptions::objective_threshold`.
Budget, callback, and sample-exhaustion stops remain unsuccessful even with a usable feasible observation.
None of these criteria proves continuous stationarity or general global optimality.

### Original-model result evidence

`FeasiblePopulationResult` returns four distinct retained observations:

- `best_feasible` minimizes the original scalar among physically feasible observations.
  Only finite scalars enter this diagnostic incumbent.
- `best_violation` minimizes the largest excess across all observations, including zero-violation feasible ones.
- `best_infeasible` preserves the best physically infeasible observation after feasibility is found.
- `best_objective` minimizes finite original objectives without imposing physical feasibility.
- `best_merit` minimizes the merit across all observations. The first observation starts it, so it exists after any observation.

Under `FeasibleFirst`, `point` selects `best_feasible` when available, otherwise `best_violation`.
Under `ScalarMerit`, `point` selects `best_merit`.
Its `objective_value` is optional because physical feasibility and objective validity are independent.
`feasible` qualifies the selected observation against its original physical constraints and declared domain policy.
Explicit sweeps preserve raw rows, but off-domain rows cannot qualify as physically feasible.
`success` additionally requires a finite scalar and a qualified numerical stopping criterion.
Under `FeasibleFirst` a convergence stop qualifies only when every final member is physically feasible.
Under `ScalarMerit` it qualifies without that member condition, as in DesignOptPy.
A denied initial observation can retain a planned `point`, with no objective or feasibility evidence.
Read `qualification_available`; Python then reports `feasible = None`.

Every candidate retains its projected point, original residual vectors, physical label, original scalar marker,
raw violation, and largest tolerance-adjusted excess.
The result also retains the box, integer indices, tolerances, norm policy, rounding policy, exact counts, and elapsed time.
Optional populations and histories use the existing retention controls.
`FeasiblePopulationProgressCallback` observes every completed generation or batch regardless of retention.
Differential records retain donors after clipping and integer projection, plus final projected trials.
Their acceptance masks describe the selection of `constraint_selection`.

`PopulationFeasibilityOptions::retain_evaluations` (default false, as DesignOptPy `retain_evaluations`) keeps the
decomposition record (`ObjectiveEvaluation` of the `merit` module) of each evaluated design in differential evolution,
particle swarm, the genetic algorithm, and CMA-ES. A record holds the design, the objective, the merit, the residuals,
and the penalty and barrier sums of `evaluation`, computed also at `penalty_constant == 0`; its `objective` equals the merit.
The records sit on the candidates (`FeasiblePopulationCandidate::evaluation`, so on every population, initial, and incumbent row),
on each generation record (`FeasiblePopulationIteration::evaluation`, the record of the incumbent), on the result
(`final_evaluation`, the record of the returned point), and on the domain differential-evolution details (`trial_evaluations`).
Each entry is the record of the observation behind the aligned value. A differential-evolution trial equal to its target takes
the target's record, and a design that the exact-design store serves takes the stored record.
A skipped objective and an invoked nonfinite objective under `Reject` have no record.
The records change no callback count, draw, design, or status. Tradeoff: policy work and memory grow with the evaluated rows,
and a policy error now stops the run also at `penalty_constant == 0`.
Direct sampling and Pareto search keep no records, as in DesignOptPy, so they reject the switch.

### Swarm, genetic search, and covariance adaptation

`particle_swarm_with_domain` compares personal and global memories by physical feasibility first by default.
Under `ScalarMerit` it compares merits, and the global memory is `best_merit`.
It projects moved positions before both callbacks.
Its next velocity retains continuous momentum after integer projection.
Singleton integer coordinates have zero velocity, like fixed continuous coordinates.
Diagnostics still report actual projected displacement separately from internal velocity memory.
Velocity clipping precedes integer projection. Rounding can increase the recorded displacement beyond that clip value.
Small proposed steps can also round away completely.
Small visible steps can accumulate through continuous momentum rather than resetting after rounding.
Select velocity limits that suit the integer step size when movement is required.

`genetic_algorithm_with_domain` projects crossover outputs and mutation outputs before evaluation.
Its default parent fitness preserves original scalar fitness when every member is physically feasible.
Otherwise, stable feasible-first ranks supply positive selection weights without penalty-unit mixing.
Age replacement can accept a worse finite trial within the current physical class.
Under `FeasibleFirst` it cannot replace a feasible member with an infeasible trial.
The global original-model incumbent survives age replacement.
These rules preserve exploration without losing an observed feasible solution.
Under `ScalarMerit` the default fitness reads the merits, a custom fitness callback receives the merits, survival compares merits, and age replacement has no feasibility restriction.

`covariance_matrix_adaptation_with_domain` keeps full covariance, both evolution paths, and positive logarithmic recombination weights.
It ranks finite parents by physical feasibility first by default, and by finite merit under `ScalarMerit`.
It computes adaptation steps from projected, evaluated designs.
It excludes singleton integer intervals from the adaptive coordinates.
Gaussian sampling, boundary repair, and rounding can produce repeated lattice designs.
A contracted distribution can therefore miss other integer designs.
`SamplingSpread` does not prove local discrete optimality or global optimality.
Python currently rejects general constraints in its CMA implementation; this native entry point adds that capability.

### Native initialization and convergence callbacks

`differential_evolution_with_callbacks`, `particle_swarm_with_callbacks`, and `genetic_algorithm_with_callbacks`
accept `PopulationCallbacks` in addition to their domain arguments.
The optional `sampling` callback receives `(bounds, missing_count, rng)` and returns a finite design matrix.
The solver keeps supplied initial rows and requests only missing rows.
It projects returned rows before model callbacks. No sampling call occurs when the initial population is complete.
Closure captures supply callback options and state. The same explicit random generator serves the whole run.

The optional `convergence` callback reads `PopulationConvergenceState` after a completed generation.
This immutable record contains current and preceding candidates, current and preceding incumbents, iteration, and counts.
It cannot mutate the solver's population through those references.
`population_objective_range` and `best_objective_change` provide checked reusable native predicates.
The latter returns false when a preceding finite incumbent is unavailable.
It takes an absolute `tolerance` and a `relative_tolerance` and passes when
`|f - f_prev| <= tolerance + relative_tolerance * max(|f|, |f_prev|)`, the rule of
`gradient_methods::objective_change_within_tolerance`. A zero `relative_tolerance` keeps the absolute rule.
The default convergence rule stays absolute; a closure that calls `best_objective_change` gives the relative
decision, and its stop is `CustomConvergence`.
The callback runs after every completed generation, also while its decision cannot stop the run.
Under `FeasibleFirst`, a true decision produces `CustomConvergence` only while every current member is physically feasible, unless `infeasible_spread` is `StopWithEvidence`.
Otherwise the run continues to another stop: the iteration limit, a budget, or a progress request.
The default tests use the same gate, and DesignOptPy applies it to a supplied `convergence_function` too.
Agreement among infeasible designs, or any other verdict about them, says nothing about the constrained problem, so the gate reserves the stop for a feasible population.
Under `ScalarMerit`, a true decision stops the run without a gate.
Under `InfeasibleObjectiveEvaluation::Skip`, a skipped member is physically infeasible, so the gate stays closed.
The callback still runs then, while DesignOptPy makes no call; the stop verdict agrees, and only the call count differs.
`CustomConvergence` is independent of progress-requested `Stopped`.
Success still requires a finite objective at a physically feasible returned point.
Under `FeasibleFirst` it also requires a physically feasible current population, which the gate already ensures without `StopWithEvidence`.
A callback decision never certifies global optimality.

`covariance_matrix_adaptation_with_callbacks` accepts the same convergence callback.
It rejects initialization sampling callbacks because its defining distribution is Gaussian.
Pareto and direct sampling reject scalar convergence callbacks.
They retain archive-stall and objective-threshold/exhaustion criteria, respectively.
Callback errors propagate unchanged. No callback requires `Send` or `Sync`.

### Native genetic operators

`genetic_algorithm_with_callbacks` also accepts `GeneticOperators`.
Optional `fitness`, `selection`, `crossover`, and `mutation` callbacks replace their corresponding stages.
The fitness callback reads optional original scalars and returns one finite weight per member.
The selection callback returns zero-based parent pairs. It can return a different pair count or no pairs.
The crossover callback receives paired parent matrices, aligned fitness vectors, and the explicit generator.
It returns two finite matrices of the same shape.
Only selected pairs call crossover. Child slots beyond the population size are ignored.
The mutation callback receives the selected matrix, box, and generator.
It must preserve the selected nonempty matrix shape. No callback runs for an empty selection.
The solver validates all operator output before invoking trial models.
Original feasible-first survivor and incumbent comparisons remain active with custom operators.

Standalone `normalized_fitness`, `inverse_fitness`, `roulette_wheel_selection`, `heuristic_crossover`,
`arithmetic_crossover`, `variable_exchange_crossover`, `uniform_mutation`, and `boundary_mutation` support direct native reuse.
Inverse fitness requires finite strictly positive objectives and returns `min(objectives)/objectives`.
This common scaling keeps tiny positive values finite. Empty input returns empty output.
Native roulette selection separately requires finite nonnegative weights with positive mass.
Its second parent is distinct from the first.
If excluding the first removes all positive mass, it draws the second uniformly from remaining members.
This fallback preserves selection capability for a single positive weight.

### Explicit direct-sampling sweeps

`brute_force_sampling_with_callbacks` accepts `DirectSamplingOptions` and optional initialization sampling.
Generated mode retains `BruteForceOptions::initial_designs`, samples missing rows, and projects every row.
The custom sampler runs once for all missing rows, or, with `lazy_sampling`, once per batch that needs generated rows,
with that batch's positive missing count and after the batch reservation.
Under `PopulationFeasibilityOptions::reuse_equal_designs` the reservation counts only rows without a stored observation,
so a lazy batch is generated and projected first, and a denied batch stays in `planned_initial_population`.
Explicit points replace the initial set and bypass the custom sampler.
Both objective and constraint caps remain hard in either mode.

`SamplingOutsidePolicy::Reject` preserves the existing default.
`Sweep` preserves every finite explicit row without clipping or rounding, including integer-domain sweeps.
The candidate's `domain_feasible` reports actual box and integer membership.
Its physical feasibility combines this domain verdict with the original residual tolerances.
Off-domain rows remain visible but cannot establish feasible threshold success.
The result's `outside_points` records the raw-sweep policy.
Generated samples always use bounded projection, regardless of the explicit-point policy.

### Constrained and integer Pareto search

`ParetoProblem` binds `MultiObjective`, the original finite box, optional physical residuals, and integer indices.
`pareto_search_with_domain` returns `FeasibleParetoResult`.
`pareto_search_with_callbacks` additionally accepts missing-row initialization sampling.
Both retain original vector objectives without scalarization.
Every proposal is projected before the original residual and objective callbacks.
The total callback-row cap and additional residual cap apply to complete offspring generations.

Physically feasible members rank before physically infeasible members.
Feasible finite members use nondominated fronts and crowding distance.
Invalid vectors remain explicit and rank after valid vectors within the feasible class.
Infeasible members use the declared tolerance-adjusted violation, with scaled overflow-safe comparisons.
`ParetoProblem::violation_ties` defaults to Python's approximate adjacent-violation grouping.
Its relative tolerance is `1e-5`; its absolute tolerance is `1e-8`.
`ParetoViolationTies::Exact` is an explicit alternative.
Rank grouping changes selection pressure, not the original physical feasibility tolerances.
Scaled comparisons preserve grouping when a finite norm product overflows.
Tournament selection, coordinatewise convex crossover, Gaussian mutation, and combined survival remain distinct Pareto steps.
Only finite physically feasible observations enter the archive.
The optional crowding cap retains its existing quality-versus-storage tradeoff; the default remains uncapped.

After search, the solver independently re-evaluates archive residuals without additional objective probes.
Those actual calls count against the shared total and additional residual caps.
It reserves the complete archive verification batch before those calls.
Insufficient budget leaves `archive_verification_complete = false` and retains observed rows in `archive`.
`qualification_available = false` makes Python feasibility unavailable and prevents success.
`observed_archive` retains the earlier original-model evidence for inspection.
`solver_status` retains the earlier search termination; `status` reports final residual-budget exhaustion when applicable.
Rows failing the final physical check are removed.
`verification_rejections` retains those rows with their final original residuals.
Read `qualification_available` before interpreting the native archive-presence Boolean `feasible`.
`success` additionally requires archive stall or a fixed domain.
An archive miss does not prove infeasibility. An archive stall does not prove a complete Pareto front.

## Interpret result signals

`point` and `objective_value` are optional because no finite observation may exist.
A denied initialization can return a planned point with no objective or feasibility evidence.
Every returned scalar comes from an invoked callback at that exact design.
The population observation vectors distinguish finite observations from rejected nonfinite observations.
No result assigns a successful objective to an unevaluated candidate.
`initial_rng_state` is replay evidence, not a result signal: `None` means only that the generator state could not be copied or was not used.

`PopulationSpread` requires every current observation to be finite and within the configured absolute range.
It describes population agreement, not stationarity or global optimality.
Disable this test with `population_tolerance = None` and `convergence_tolerance = None` when agreement is insufficient evidence.
For a singleton, default convergence instead compares successive finite best objectives at tolerance `1e-6`.
Larger populations use the default range tolerance `1e-5`.
`convergence_tolerance` overrides the active default. Python `convergence_options` accepts only `tolerance` for that criterion.
The domain routes qualify a `PopulationSpread` stop and set `population_spread_satisfied` with the same active range tolerance,
so a feasible spread stop reports `success`.
Custom domain convergence receives its supplied option keywords directly.
`SamplingSpread` requires both CMA-ES scale and finite offspring objective spread to pass their limits.
The default limits are 1e-7 for normalized scale and 1e-10 for objective range.
It describes a contracted search distribution, not a first-order stationarity test.
`FixedBounds` requires a finite observation in a box with no free coordinate.
`BestObjectiveChange` records the singleton criterion. `ObjectiveThreshold` records a finite feasible threshold hit of direct sampling or of `PopulationOptions::objective_threshold`.
`ArchiveStall` means a nonempty finite Pareto archive remained within its requested change tolerance.
It is the convergence test of Pareto search and reports the public status `converged`. It proves neither a complete front nor Pareto stationarity.
The other reasons in this paragraph are the only successful scalar stopping reasons.
Pareto search succeeds with an archive stall, fixed bounds, or a reached hypervolume target (`ObjectiveThreshold`).

`MaxIterations`, `MaxEvaluations`, `SamplesExhausted`, and `Stopped` are unsuccessful termination.
They can still return useful finite designs or tradeoffs through `feasible`.
`NoFiniteCandidate`, `NoValidObjective`, `InsufficientValidOffspring`, and `NumericalError` also remain unsuccessful.
Read the exact status instead of interpreting a nonempty result as convergence.
`status()` returns the public `OptimizationStatus` with the names of DesignOptPy, such as `converged` and `evaluations_completed`. The bridge and the Python binding report it as `status`.
`as_str` keeps the test that stopped the run, such as `population_spread` or `samples_exhausted`. The bindings report it as `solver_status`.

The domain `public_status()` turns a nominal `Converged` with a physically infeasible returned point into `Infeasible`.
Under `ScalarMerit` a convergence stop can end at an infeasible point, because no gate waits for a feasible population.
Such a run reports `Infeasible` and `success = false`, as DesignOptPy does.
A scalar-merit convergence stop with a physically feasible returned point reports `Converged` and `success = true`, also when another current member is infeasible.
Under `FeasibleFirst` with the default `ContinueSearch`, no convergence test, also no custom callback, stops a population with an infeasible member.

## Retain diagnostics without changing the search

Every result includes evaluation counts, completed-iteration count, invalid counts, and elapsed seconds.
Population and history retention are optional.
`retain_populations` controls initial/final population storage in the result.
`history.retain` controls iteration records.
`history.populations` controls population snapshots inside those records, the Pareto `offspring` included.
`history.algorithm_details` controls scalar algorithm-specific evidence (the differential-evolution and genetic
decision draws and mutation vectors included) and Pareto survivor-selection ranks and crowding.
`PopulationFeasibilityOptions::retain_evaluations` adds the decomposition records of the domain population methods
(see "Original-model result evidence").
Progress callbacks observe every completed generation or batch, even when history retention is disabled.
Return `true` from a progress callback to request `Stopped`.
The selected diagnostic fields also apply to callback records.

Positive history stride retains the first, stride-aligned, and latest records.
An optional positive history limit keeps only the newest retained records.
The limit can remove the first record.
Changing these retention controls does not change numerical decisions or RNG draws.
Large populations and unrestricted archives can require substantial diagnostic memory.
`designopt_examples::population_stages` draws the retained details of differential evolution, genetic algorithms, and particle swarms as stage views and animation frames.

## Benchmark domains and reference values

Scalar benchmark functions accept `ArrayView2<f64>` and return one value per row.
Composite functions return one objective per column.
Each function documents its coordinate domain, formula, output, and exact or approximate minimum information.
Known bounded-domain references do not describe unrestricted versions of the formulas.
Approximate minima are reference observations, not certificates from the population solvers.

Hartman-4 retains `(1.1 - exponential_sum)/0.839`.
Hartman-6 retains the unscaled negative exponential sum.
Shekel retains five wells.
Langermann retains the positive damped-cosine sum, including its sign.
Its value near `(2.00299219,1.00609698)` is positive 5.162126159945923.
A native numerical probe found -4.155809291847726 near `(2.79340224,1.59723249)`.
The same probe found normalized Hartman-4 value -3.134494141222394 near
`(0.18739527,0.19415151,0.55791779,0.26477962)`.
These attained values carry no global certificate.
The [SFU Langermann definition](https://www.sfu.ca/~ssurjano/langer.html) describes the positive-sum convention.
The [SFU Hartman-4 definition](https://www.sfu.ca/~ssurjano/hart4.html) describes the normalization.

Benchmark outputs must be finite, or the call returns a numerical error.
The micro-actuator model additionally requires strictly positive physical inputs and outputs.
Its voltage uses logarithms to avoid unnecessary intermediate overflow.
Michalewicz uses an explicit positive integer steepness to keep its powered sine real.
The conventional default corresponds to `michalewicz(points, 10)`.
`michalewicz_with_steepness` also accepts finite real steepness, including zero and negative values.
Non-real powers or unrepresentable outputs return a numerical error.
Perm functions take explicit finite beta values.
Power-sum targets are optional; defaults require four coordinates.
Custom Langermann terms use `langermann_with_terms` with finite aligned coefficient and center arrays.

`BENCHMARK_REGISTRY` retains the exact case-sensitive collection keys of DesignOptPy.
`get_benchmark` returns shared immutable `BenchmarkDefinition` metadata.
It includes the display label, native callback, search bounds, desired response limits, and compensation-coordinate flags.
Desired response limits define the study task. They are not known minimum values.
`BenchmarkFunction::evaluate` returns sample-major matrices for scalar and vector responses.
Metadata does not clip function inputs. Each callback retains its documented mathematical input domain.
Clone a definition to edit a local copy, then call `validate` to check aligned metadata.

## Scope relative to Python

All six requested numerical algorithms are callable directly from Rust.
They are distinct implementations with visible defining steps.
This component does not claim complete Python interface parity.
Physical residual constraints and integer projection are available for every population family through additive domain entry points.
Native callbacks expose initialization, scalar population convergence, and all four genetic operator stages.
Explicit direct-sampling sweep policies and benchmark study metadata are implemented.
Python keyword mappings become captured native closure state, rather than a dynamically typed dictionary.
This provides corresponding native functionality without promising NumPy random trajectories.
Named native strategies expose the implemented operator choices.
The parent integration owns Python bindings and shared release notes.

## Local qualification

Run the owned component suites with the installed compiler from the repository root:

```powershell
$env:PATH = (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:PATH
# Optional: keep downloaded crates in the repository-local registry cache.
$env:CARGO_HOME = Join-Path (Get-Location) '.cargo-home'
cargo test --offline --manifest-path designoptrs/Cargo.toml -p designopt-point --test population_behavior --test population_domain_behavior --test population_mixed_domain_extension_behavior --test benchmark_behavior
```

The first command adds `%USERPROFILE%\.cargo\bin`, where the rustup installer puts `cargo`, to `PATH` for this process only.
If `cargo` is installed in another folder, put that folder on `PATH` instead.
The `CARGO_HOME` line is optional. It selects `.cargo-home`, a repository-local registry cache that Git ignores.
Without it, Cargo uses its default folder `%USERPROFILE%\.cargo`.
`--offline` prevents network access, so the selected cache must already hold every dependency.
Leave out `--offline` for the first build with an empty cache.
Cargo builds into its default folder `designoptrs/target`, which Git also ignores.

These tests check behavior, budgets, replay, boundary handling, diagnostics, and selected mathematical reference values.
They do not establish exhaustive cross-language parity or global convergence.

## Component change notes

### 2026-10-24

- Align donor clipping, forced coordinate crossover, projected reuse, swarm defaults, and continuous integer momentum.
- Admit genetic positive-infinite rejection merits and stop without finite parent candidates.
- Add shared total-row accounting, atomic initialization, and unavailable qualification signals.
- Use threshold-independent square-root sampling batches and preserve raw integer sweep rows.
- Reject overflowing Pareto spans and retain unqualified archives when final work is denied.
- Keep named native alternatives and exact represented integer projection.

### 2026-10-22

- Add native differential evolution, particle swarm, genetic search, full-covariance CMA-ES, Pareto search, and brute-force sampling.
- Preserve Python's defining default population-update policies and expose named native alternatives.
- Add caller-owned RNGs, hard objective budgets, optional diagnostics, and explicit finite/invalid observations.
- Distinguish convergence criteria, budget stops, callback stops, insufficient finite evidence, and internal numerical failure.
- Add mathematical/composite benchmarks and the positive-domain micro-actuator response model.
- Preserve Hartman normalization, five-well Shekel, and the positive-sum Langermann convention.
- Preserve numerical signed-zero equality in Pareto ranking and retain optional survivor-selection evidence.
- Add constrained/integer differential-evolution and direct-sampling entry points without changing existing signatures or defaults.
- Add feasible-first physical comparisons, separate hard callback caps, explicit integer rounding, and infeasible-spread policies.
- Retain best-feasible, best-violation, best-infeasible, and unconstrained-objective evidence with original physical residuals.
- Preserve violation ordering when a reported Euclidean norm overflows by retaining scaled norm evidence.
- Extend original physical constraints and integer projection to swarm, genetic search, full-covariance adaptation, and Pareto search.
- Add native initialization/convergence callbacks and genetic operator replacement with shape validation.
- Add standalone genetic operators, direct-sampling initial rows, and explicit continuous outside-box sweeps.
- Add independently budgeted final Pareto residual verification and separate observed/qualified archives.
- Add benchmark registry metadata and real-valued Michalewicz steepness with explicit non-real-output errors.
