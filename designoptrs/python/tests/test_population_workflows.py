"""Protect native population replay, variation evidence, and incomplete-work signals."""

import unittest

import numpy as np

from designoptrs import (
    DesignBox, brute_force_sampling, covariance_matrix_adaptation,
    ConstraintResiduals, nondominated_mask, optimize_population,
    optimize_population_domain, pareto_search, pareto_search_domain,
)
from designoptrs.contracts import FloatArray, PopulationConvergenceState, PopulationIteration, PopulationMethod


class NativePopulationBehavior(unittest.TestCase):
    """Check bounded searches without treating spread as an optimality certificate."""

    def test_integer_domain_keeps_physical_incumbents_and_independent_callback_counts(self) -> None:
        """Feasible-first comparison does not hide a lower infeasible objective or its residuals."""
        objective_calls = 0
        constraint_calls = 0

        def scalar(point: FloatArray) -> float:
            """Prefer a physically infeasible integer point to distinguish diagnostic incumbents."""
            nonlocal objective_calls
            objective_calls += 1
            self.assertEqual(point[0], np.rint(point[0]))
            return float(point[0])

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Require the integer coordinate to be at least one."""
            nonlocal constraint_calls
            constraint_calls += 1
            return ConstraintResiduals([1.0 - point[0]])

        result = optimize_population_domain("differential-evolution", scalar, DesignBox([0.0], [2.0]),
            initial=[[0.1], [0.9], [1.1], [1.9]], constraints=residuals,
            inequality_tolerances=[0.0], integer_variables=[0],
            options={"population": {"population_size": 4, "max_iterations": 0}})
        np.testing.assert_array_equal(result["point"], [1.0])
        self.assertTrue(result["feasible"])
        self.assertFalse(result["success"])
        self.assertEqual(result["counts"]["objective"], objective_calls)
        self.assertEqual(result["counts"]["constraints"], constraint_calls)
        assert result["best_objective"] is not None
        self.assertFalse(result["best_objective"]["physically_feasible"])
        np.testing.assert_array_equal(result["best_objective"]["point"], [0.0])
        self.assertEqual(result["integer_projection"], "ties-to-even")
        self.assertEqual(result["integer_variables"], [0])

    def test_custom_sampling_and_genetic_operator_failures_keep_ownership_and_identity(self) -> None:
        """Owned bound copies protect native domains; a custom genetic stage keeps its PyErr."""
        def sampler(lower: FloatArray, upper: FloatArray, count: int, seed: int) -> FloatArray:
            """Return deterministic finite rows and mutate only copied bound vectors."""
            self.assertIsInstance(seed, int)
            rows = np.full((count, lower.size), 0.5)
            lower[:] = -999.0
            upper[:] = 999.0
            return rows

        result = optimize_population_domain("particle-swarm", lambda point: float(point[0] ** 2),
            DesignBox([0.0], [1.0]), sampling=sampler,
            options={"population": {"population_size": 4, "max_iterations": 0}})
        np.testing.assert_array_equal(result["bounds"].lower, [0.0])
        np.testing.assert_array_equal(result["bounds"].upper, [1.0])
        sentinel = LookupError("custom genetic fitness failed")

        def failed_fitness(values: list[float | None]) -> list[float]:
            """Raise the same exception from a non-model genetic operator."""
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_population_domain("genetic-algorithm", lambda point: float(point[0] ** 2),
                DesignBox([0.0], [1.0]), operators={"fitness": failed_fitness},
                options={"population": {"population_size": 4, "max_iterations": 1,
                    "population_tolerance": None}})
        self.assertIs(context.exception, sentinel)
        with self.assertRaises(TypeError):
            optimize_population_domain("particle-swarm", lambda point: 0.0,
                DesignBox([0.0], [1.0]), integer_variables=[True])

    def test_domain_pareto_archive_rechecks_physical_residuals_before_return(self) -> None:
        """A changed final residual callback removes previously observed tradeoff rows."""
        constraint_calls = 0

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Accept initialization and reject every independent final archive check."""
            nonlocal constraint_calls
            constraint_calls += 1
            return ConstraintResiduals([-1.0 if constraint_calls <= 3 else 1.0])

        result = pareto_search_domain(lambda point: np.array([point[0], 1.0 - point[0]]),
            DesignBox([0.0], [1.0]), initial=[[0.0], [0.5], [1.0]],
            constraints=residuals, inequality_tolerances=[0.0],
            options={"population_size": 3, "max_iterations": 0})
        self.assertEqual(len(result["observed_archive"]), 3)
        self.assertEqual(result["archive"], [])
        self.assertEqual(len(result["verification_rejections"]), 3)
        self.assertTrue(result["archive_verification_complete"])
        self.assertFalse(result["success"] or result["feasible"])
        self.assertEqual(result["counts"]["objective"], 3)
        self.assertEqual(result["counts"]["constraints"], constraint_calls)

    def test_cma_and_direct_sampling_preserve_counts_and_native_completion_signals(self) -> None:
        """CMA records fixed-coordinate evidence; direct rows remain subject to the hard cap."""
        cma = covariance_matrix_adaptation(lambda point: float((point[0] - 0.25) ** 2),
            [0.5, 2.0], DesignBox([0.0, 2.0], [1.0, 2.0]), seed=17,
            options={"population_size": 4, "max_iterations": 1})
        self.assertEqual(cma["evaluations"], 5)
        self.assertEqual(cma["status"], "max_iterations")
        self.assertFalse(cma["success"])
        details = cma["history"][0]["details"]
        assert details is not None
        self.assertEqual(details["kind"], "covariance-matrix-adaptation")
        assert details["kind"] == "covariance-matrix-adaptation"
        self.assertEqual(details["free_indices"], [0])
        final_population = cma["final_population"]
        assert final_population is not None
        self.assertEqual(final_population["points"].shape, (4, 2))
        supplied = brute_force_sampling(lambda point: float(point[0]), DesignBox([0.0], [1.0]),
            options={"initial_designs": [[0.0]], "max_evaluations": 3, "batch_size": 1})
        # This protects against supplied rows that are ignored or that exceed the budget.
        self.assertEqual(supplied["objective_value"], 0.0)
        self.assertEqual(supplied["evaluations"], 3)
        domain_supplied = optimize_population_domain("sampling", lambda point: float(point[0]), DesignBox([0.0], [1.0]),
            options={"initial_designs": [[0.0]], "max_evaluations": 3, "batch_size": 1})
        self.assertEqual(domain_supplied["objective_value"], 0.0)
        direct = brute_force_sampling(lambda point: float(point[0]), DesignBox([0.0], [1.0]),
            points=[[0.7], [0.2], [0.1]], options={"max_evaluations": 2})
        self.assertEqual(direct["evaluations"], 2)
        self.assertEqual(direct["status"], "max_evaluations")
        self.assertFalse(direct["success"])
        np.testing.assert_array_equal(direct["point"], [0.2])

    def test_pareto_search_keeps_vector_observations_and_unknown_width_at_zero_budget(self) -> None:
        """All finite tradeoffs survive initialization; zero calls preserve absent width evidence."""
        def objectives(point: FloatArray) -> FloatArray:
            """Return conflicting minimized objectives and mutate only the owned point."""
            value = np.array([point[0], 1.0 - point[0]])
            point[:] = 999.0
            return value

        result = pareto_search(objectives, DesignBox([0.0], [1.0]), initial=[[0.0], [0.5], [1.0]],
            options={"population_size": 3, "max_iterations": 0})
        self.assertEqual(result["evaluations"], 3)
        self.assertEqual(result["objective_count"], 2)
        self.assertEqual(result["pareto_designs"].shape, (3, 1))
        np.testing.assert_array_equal(nondominated_mask(result["pareto_objectives"]), [True, True, True])
        empty = pareto_search(objectives, DesignBox([0.0], [1.0]), options={"max_evaluations": 0})
        self.assertIsNone(empty["objective_count"])
        self.assertEqual(empty["evaluations"], 0)
        self.assertFalse(empty["success"] or empty["feasible"])

    def test_population_methods_replay_and_retain_native_variation_evidence(self) -> None:
        """Copied callbacks preserve fixed coordinates and exact counts for three methods."""
        methods: tuple[PopulationMethod, ...] = ("differential-evolution", "particle-swarm", "genetic-algorithm")
        bounds = DesignBox([0.0, 2.0], [1.0, 2.0])
        initial = np.array([[0.1, 2.0], [0.4, 2.0], [0.7, 2.0], [0.9, 2.0]])
        for method in methods:
            calls = 0

            def scalar(point: FloatArray) -> float:
                """Count scalar work and mutate only the owned callback copy."""
                nonlocal calls
                calls += 1
                value = float((point[0] - 0.25) ** 2)
                point[:] = 999.0
                return value

            with self.subTest(method=method):
                result = optimize_population(method, scalar, bounds, initial=initial, seed=91,
                    options={"population": {"population_size": 4, "max_iterations": 2, "population_tolerance": None}})
                self.assertEqual(result["evaluations"], calls)
                self.assertEqual(result["n_iterations"], 2)
                self.assertEqual(result["status"], "max_iterations")
                self.assertFalse(result["success"])
                self.assertTrue(result["feasible"])
                self.assertEqual(result["seed"], 91)
                assert result["point"] is not None
                self.assertEqual(result["point"][1], 2.0)
                population = result["final_population"]
                assert population is not None
                np.testing.assert_array_equal(population["points"][:, 1], 2.0)
                for record in result["history"]:
                    details = record["details"]
                    assert details is not None
                    self.assertEqual(details["kind"], method)
                    assert details["kind"] != "covariance-matrix-adaptation"
                    self.assertLessEqual(float(np.max(details["starting_population"][:, 0])), 1.0)
                replay = optimize_population(method, lambda point: float((point[0] - 0.25) ** 2), bounds,
                    initial=initial, seed=91,
                    options={"population": {"population_size": 4, "max_iterations": 2, "population_tolerance": None}})
                np.testing.assert_array_equal(result["point"], replay["point"])
                self.assertEqual(result["evaluations"], replay["evaluations"])

    def test_zero_budget_and_invalid_observations_remain_explicit(self) -> None:
        """Absent incumbents stay None; rejected nonfinite observations remain counted."""
        bounds = DesignBox([0.0], [1.0])

        def unexpected(point: FloatArray) -> float:
            """Fail if a zero evaluation budget invokes the objective."""
            self.fail("zero population budget must prevent model work")

        empty = optimize_population("differential-evolution", unexpected, bounds,
            options={"population": {"population_size": 4, "max_evaluations": 0}})
        assert empty["point"] is not None
        self.assertEqual(empty["point"].shape, (1,))
        self.assertIsNone(empty["objective_value"])
        self.assertIsNone(empty["feasible"])
        self.assertFalse(empty["qualification_available"])
        assert empty["planned_initial_population"] is not None
        self.assertEqual(empty["planned_initial_population"].shape, (4, 1))
        self.assertEqual(empty["evaluations"], 0)
        self.assertFalse(empty["success"] or empty["feasible"])
        rejected = optimize_population("particle-swarm", lambda point: float("inf"), bounds,
            options={"population": {"population_size": 4, "max_iterations": 0, "invalid_objective": "reject"}})
        self.assertIsNone(rejected["point"])
        self.assertEqual(rejected["invalid_evaluations"], 4)
        population = rejected["final_population"]
        assert population is not None
        self.assertEqual(population["objectives"], [None] * 4)

    def test_convergence_options_and_velocity_sampler_keep_their_own_contracts(self) -> None:
        """Validate default options before callbacks; pass custom options and physical velocity bounds explicitly."""
        bounds = DesignBox([-2.0], [2.0])
        calls = 0

        def scalar(point: FloatArray) -> float:
            """Count actual bounded objective rows."""
            nonlocal calls
            calls += 1
            return float(point[0] ** 2)

        with self.assertRaises(ValueError):
            optimize_population("particle-swarm", scalar, bounds,
                convergence_options={"misspelled_tolerance": 1e-5})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            optimize_population("particle-swarm", scalar, bounds,
                options={"normalize_coefficients": True})  # type: ignore[arg-type]
        self.assertEqual(calls, 0)
        velocity_calls = 0

        def velocity(lower: FloatArray, upper: FloatArray, count: int, seed: int,
                     payload: dict[str, float]) -> FloatArray:
            """Receive width-scaled physical limits and a distinct user payload."""
            nonlocal velocity_calls
            velocity_calls += 1
            np.testing.assert_allclose(lower, [-0.8])
            np.testing.assert_allclose(upper, [0.8])
            self.assertIsInstance(seed, int)
            self.assertEqual(payload, {"scale": 0.5})
            return np.zeros((count, 1))

        for iterations in [0, 1]:
            optimize_population("particle-swarm", scalar, bounds, initial=[[0.0]],
                options={"population": {"population_size": 1, "max_iterations": iterations}},
                velocity_sampling=velocity, velocity_sampling_options={"scale": 0.5})
        self.assertEqual(velocity_calls, 1)
        observed = False

        def converge(state: PopulationConvergenceState, **options: float) -> bool:
            """Read custom keyword arguments separately from the copied population state."""
            nonlocal observed
            self.assertEqual(options, {"user_tolerance": 0.25})
            self.assertEqual(state["iteration"], 1)
            observed = True
            return True

        result = optimize_population_domain("particle-swarm", scalar, bounds, initial=[[0.0]],
            options={"population": {"population_size": 1, "max_iterations": 1}},
            convergence=converge, convergence_options={"user_tolerance": 0.25})
        self.assertTrue(observed)
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["solver_status"], "custom_convergence")

    def test_progress_and_objective_errors_keep_original_exception_identity(self) -> None:
        """Failures cross native generation control without replacement exceptions."""
        sentinel = LookupError("population callback failed")

        def failed_scalar(point: FloatArray) -> float:
            """Raise a specific objective exception."""
            raise sentinel

        def failed_progress(record: PopulationIteration) -> bool:
            """Raise a specific progress exception."""
            raise sentinel

        bounds = DesignBox([0.0], [1.0])
        with self.assertRaises(LookupError) as objective_error:
            optimize_population("particle-swarm", failed_scalar, bounds)
        self.assertIs(objective_error.exception, sentinel)
        with self.assertRaises(LookupError) as progress_error:
            optimize_population("particle-swarm", lambda point: float(point[0] ** 2), bounds,
                options={"population": {"population_tolerance": None}}, progress=failed_progress)
        self.assertIs(progress_error.exception, sentinel)


    def test_vectorized_objective_receives_one_matrix_per_generation(self) -> None:
        """A vectorized objective gives the scalar result with one call per complete generation.

        Protects the vectorized switch: one Python call per initialization or generation, one
        counted objective batch per call, and the same designs and values as the scalar objective.
        """
        received: list[tuple[int, ...]] = []

        def scalar(point: FloatArray) -> float:
            """Return a smooth bowl with its minimum at (0.3, -0.2)."""
            return float((point[0] - 0.3) ** 2 + (point[1] + 0.2) ** 2)

        def rows(points: FloatArray) -> FloatArray:
            """Return the bowl value of each design row and record the array shape."""
            received.append(points.shape)
            return (points[:, 0] - 0.3) ** 2 + (points[:, 1] + 0.2) ** 2

        bounds = DesignBox([-1.0, -1.0], [1.0, 1.0])
        options = {"population": {"population_size": 6, "max_iterations": 4}}
        expected = optimize_population("particle-swarm", scalar, bounds, seed=3, options=options)
        result = optimize_population("particle-swarm", rows, bounds, seed=3, options=options,
            vectorized=True)
        self.assertEqual(received, [(6, 2)] * 5)
        np.testing.assert_array_equal(result["point"], expected["point"])
        self.assertEqual(result["objective_value"], expected["objective_value"])
        self.assertEqual(result["counts"]["objective"], 30)
        self.assertEqual(result["counts"]["objective_batches"], 5)
        self.assertEqual(expected["counts"]["objective_batches"], 30)

    def test_scalar_merit_selection_ranks_the_merit_and_keeps_decomposition_records(self) -> None:
        """The domain feasibility keys constraint_selection, evaluation, and retain_evaluations reach native code.

        Regression: a candidate misses merit or its ObjectiveEvaluation record, the result misses best_merit,
        final_evaluation, constraint_violation, or initial_rng_state, the differential-evolution details miss the
        base and difference vectors, the recombination draws, or the trial records, or feasible-first accepts a
        merit term.
        """
        bounds = DesignBox([-2.0], [2.0])

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return the inequality x - 0.5 <= 0."""
            return ConstraintResiduals([point[0] - 0.5])

        options = {"population": {"population_size": 6, "max_iterations": 3, "population_tolerance": None}}
        result = optimize_population_domain("differential-evolution", lambda point: float((point[0] - 1.0) ** 2),
            bounds, constraints=residuals, inequality_tolerances=[1e-3], seed=5, options=options,
            feasibility={"constraint_selection": "scalar-merit", "evaluation": {"penalty_constant": 0.1},
                "retain_evaluations": True})
        population = result["final_population"]
        assert population is not None
        for candidate in population:
            record = candidate["evaluation"]
            assert record is not None and candidate["merit"] is not None and candidate["objective_value"] is not None
            self.assertEqual(record["objective"], candidate["merit"])
            excess = max(float(candidate["point"][0]) - 0.5, 0.0)
            self.assertAlmostEqual(candidate["merit"], candidate["objective_value"] + excess ** 2 / 0.1, places=12)
        best = result["best_merit"]
        assert best is not None and best["merit"] is not None
        self.assertLessEqual(best["merit"], min(float(item["merit"] or np.inf) for item in population))
        self.assertIsNotNone(result["final_evaluation"])
        self.assertIsInstance(result["constraint_violation"], float)
        state = result["initial_rng_state"]
        assert state is not None
        self.assertEqual(sorted(state), ["seed", "stream", "word_pos"])
        details = result["history"][0]["details"]
        assert details is not None and details["kind"] == "differential-evolution"
        self.assertEqual(details["base_vectors"].shape, details["starting_population"].shape)
        self.assertEqual(details["difference_vectors"].shape, details["starting_population"].shape)
        self.assertEqual(details["recombination_factors"].shape, details["starting_population"].shape)
        trials = details["trial_evaluations"]
        assert trials is not None
        self.assertEqual(len(trials), 6)
        plain = optimize_population_domain("differential-evolution", lambda point: float((point[0] - 1.0) ** 2),
            bounds, constraints=residuals, inequality_tolerances=[1e-3], seed=5, options=options)
        plain_population = plain["final_population"]
        assert plain_population is not None
        self.assertIsNone(plain_population[0]["evaluation"])
        self.assertEqual(plain_population[0]["merit"], plain_population[0]["objective_value"])
        with self.assertRaises(ValueError):
            optimize_population_domain("differential-evolution", lambda point: float(point[0]), bounds,
                constraints=residuals, options=options, feasibility={"evaluation": {"penalty_constant": 0.1}})
        with self.assertRaisesRegex(ValueError, "constraint_selection must be feasible-first or scalar-merit"):
            optimize_population_domain("differential-evolution", lambda point: float(point[0]), bounds,
                options=options, feasibility={"constraint_selection": "merit"})

    def test_population_records_keep_variation_draws_offspring_and_generator_state(self) -> None:
        """Genetic draws, Pareto offspring, and the generator state reach the plain population records.

        Regression: the genetic details miss crossover_factors or mutation_factors, a Pareto record misses
        offspring, or a result misses initial_rng_state, the generator copy that repeats a seeded run.
        """
        bounds = DesignBox([0.0], [1.0])
        options = {"population": {"population_size": 4, "max_iterations": 2, "population_tolerance": None}}
        result = optimize_population("genetic-algorithm", lambda point: float((point[0] - 0.25) ** 2), bounds,
            seed=11, options=options)
        details = result["history"][0]["details"]
        assert details is not None and details["kind"] == "genetic-algorithm"
        self.assertEqual(len(details["mutation_factors"]), len(details["mutated"]))
        self.assertEqual(len(details["crossover_factors"]), len(details["parent_indices"]))
        self.assertTrue(all(0.0 <= draw < 1.0 for draw in details["mutation_factors"] + details["crossover_factors"]))
        replay = optimize_population("genetic-algorithm", lambda point: float((point[0] - 0.25) ** 2), bounds,
            seed=11, options=options)
        self.assertEqual(result["initial_rng_state"], replay["initial_rng_state"])
        pareto = pareto_search(lambda point: np.array([point[0], 1.0 - point[0]]), bounds, seed=2,
            options={"population_size": 6, "max_iterations": 2})
        self.assertIsNotNone(pareto["initial_rng_state"])
        offspring = pareto["history"][0]["offspring"]
        assert offspring is not None
        self.assertEqual(offspring["points"].shape[1], 1)

    def test_domain_evaluation_savings_and_hypervolume_options_reach_the_records(self) -> None:
        """Skipped objectives, reused designs, and hypervolume controls reach the Python records.

        Protects the feasibility keys infeasible_objective and reuse_equal_designs, the result
        fields objective_skipped and reused_evaluations, and the Pareto hypervolume_options record.
        """
        bounds = DesignBox([-2.0], [2.0])
        rows = np.array([[-2.0], [-1.0], [1.0], [-1.0], [2.0]])
        objective_calls: list[float] = []

        def objective(point: FloatArray) -> float:
            """Record each objective call and return the squared design."""
            objective_calls.append(float(point[0]))
            return float(point[0] ** 2)

        result = optimize_population_domain("sampling", objective, bounds, initial=rows,
            constraints=lambda point: ConstraintResiduals([0.5 - point[0]]),
            inequality_tolerances=[0.0], integer_variables=[0], options={"max_evaluations": 10},
            feasibility={"infeasible_objective": "skip", "reuse_equal_designs": True})
        self.assertEqual(objective_calls, [1.0, 2.0])
        self.assertEqual(result["reused_evaluations"], 1)
        population = result["final_population"]
        assert population is not None
        self.assertEqual([item["objective_skipped"] for item in population],
            [True, True, False, True, False])
        self.assertIsNone(population[0]["objective_value"])

        def tradeoff(point: FloatArray) -> FloatArray:
            """Return three conflicting objectives of one coordinate."""
            return np.array([point[0], 1.0 - point[0], (point[0] - 0.5) ** 2])

        reference = {"reference_point": [1.5, 1.5, 1.5], "target": 100.0}
        line = DesignBox([0.0], [1.0])
        options = {"population_size": 8, "max_iterations": 3, "hypervolume_target": reference}
        exact = pareto_search(tradeoff, line, seed=2, options=options)
        swept = pareto_search(tradeoff, line, seed=2, options={**options,
            "hypervolume_options": {"dimension_sweep": True, "workers": 2}})
        assert exact["final_hypervolume"] is not None and swept["final_hypervolume"] is not None
        self.assertAlmostEqual(swept["final_hypervolume"], exact["final_hypervolume"], places=12)
        with self.assertRaises(ValueError):
            pareto_search(tradeoff, line, options={**options, "hypervolume_options": {"workers": 0}})

if __name__ == "__main__":
    unittest.main()
