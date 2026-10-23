"""Protect native family witnesses, canonical assignments, and matched comparison batches."""

from __future__ import annotations

import tempfile
import unittest
from itertools import islice
from pathlib import Path
from typing import cast
from collections.abc import Generator

import numpy as np
from numpy.typing import NDArray

from designopt_rust import (
    AssignmentScheme, CandidateRegion, DesignBox, DesignEvaluation, analytical_region, assignment_schemes,
    descriptive_statistics, find_common_design, group_intervals, iter_assignment_schemes,
    optimize_product_family, paired_difference_statistics, read_box_batch_cases,
    run_box_batch, write_batch_cases,
)

from designopt_rust import FamilySearchCache
from designopt_rust.contracts import BoxBatchCase, BoxSsoOptions, FamilyOptimizationOptions, FamilyOptimizerReport, FamilyOptimizerRequest, FamilyTrial

FloatArray = NDArray[np.float64]


def accepted_batch(samples: FloatArray) -> DesignEvaluation:
    """Return one satisfied performance requirement and no physical requirements per design."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class FamilyBatchBehavior(unittest.TestCase):
    """Check native mathematical result signals and retained scientific evidence."""

    def test_lazy_assignments_and_collection_cap_preserve_canonical_partitions(self) -> None:
        """A lazy prefix does not collect the Bell-sized space; a capped collection raises before allocation."""
        prefix = list(islice(iter_assignment_schemes(30), 2))
        self.assertEqual(prefix[0].number_of_groups, 1)
        self.assertEqual(len(prefix[0].groups), 30)
        self.assertEqual(len(assignment_schemes(3)), 5)
        canonical = AssignmentScheme.canonicalize([8, 8, 3])
        self.assertEqual(canonical.groups, [0, 0, 1])
        with self.assertRaises(ValueError):
            assignment_schemes(3, maximum_schemes=4)
        with self.assertRaises(TypeError):
            assignment_schemes(cast(int, True))

    def test_interval_grouping_certifies_only_native_one_dimensional_minimum(self) -> None:
        """Two disjoint interval families need two shared component values."""
        grouping = group_intervals([[0.0, 1.0], [0.5, 1.5], [2.0, 3.0]])
        self.assertEqual(grouping["assignment"].number_of_groups, 2)
        self.assertTrue(grouping["minimum_group_count_certified"])
        self.assertEqual(len(grouping["shared_boxes"]), 2)
        self.assertTrue(all(isinstance(bounds, DesignBox) for bounds in grouping["shared_boxes"]))

    def test_disjoint_region_bounds_certify_infeasibility_without_fabricating_a_design(self) -> None:
        """Exact empty outer-box intersection differs from a finite heuristic search miss."""
        first = CandidateRegion.box_region(DesignBox([0.0], [1.0]))
        second = CandidateRegion.box_region(DesignBox([2.0], [3.0]))
        result = find_common_design([first, second])
        self.assertEqual(result["outcome"], "certified_infeasible")
        self.assertIsNone(result["design"])
        self.assertIsNone(result["score"])
        self.assertIsNone(result["bounds"])
        self.assertEqual(result["diagnostics"]["scored_rows"], 0)

    def test_family_assignment_limit_retains_verified_incumbent_and_truthful_traversal(self) -> None:
        """One explicit assignment can find a feasible design while the full assignment traversal remains incomplete."""
        calls: list[FloatArray] = []

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Record an owned design and return its finite squared Euclidean norm."""
            self.assertGreaterEqual(assignment.number_of_groups, 1)
            calls.append(design)
            return float(np.dot(design, design))

        result = optimize_product_family(cost, boxes=[DesignBox([0.0], [1.0]), DesignBox([0.5], [1.5])],
            options={"maximum_assignments": 1, "continuous": {"method": "coordinate_poll", "maximum_iterations": 0}})
        self.assertFalse(result["traversal_complete"])
        self.assertEqual(result["termination"], "assignment_limit")
        best = result["best"]
        assert best is not None
        self.assertEqual(best["outcome"], "feasible")
        self.assertIsInstance(best["assignment"], AssignmentScheme)
        self.assertIsInstance(best["bounds"], DesignBox)
        self.assertEqual(result["diagnostics"]["objective_evaluations"], len(calls))
        design = best["design"]
        assert design is not None
        before = design.copy()
        for received in calls:
            received[:] = 99.0
        np.testing.assert_array_equal(design, before)

    def test_box_batch_uses_matched_random_starts_and_metrics_only_retention(self) -> None:
        """Equal cases receive equal first samples; metrics-only output keeps candidate geometry."""
        seen: list[FloatArray] = []

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Record each owned model batch without changing its coordinates."""
            seen.append(samples.copy())
            return accepted_batch(samples)

        controls: BoxSsoOptions = {"number_samples": 3, "maximum_exploration_iterations": 1,
                                   "maximum_consolidation_iterations": 0, "apply_leanness": "never"}
        cases: list[BoxBatchCase] = [{"id": "reference", "options": controls},
                                    {"id": "repeat", "reference_id": "reference", "options": controls}]
        bounds = DesignBox([0.0], [1.0])
        result = run_box_batch(evaluator, bounds, bounds, cases, seed=19, retain_optimization_results=False)
        self.assertEqual(len(result), 2)
        np.testing.assert_array_equal(seen[0], seen[1])
        for run in result:
            self.assertIsInstance(run["result"]["solution_space"], DesignBox)
            self.assertIsNone(run["result"]["optimization_result"])
            self.assertEqual(run["result"]["metrics"]["evaluated_rows"], 3)

    def test_family_callback_failures_keep_original_errors_and_strict_scalar_controls(self) -> None:
        """Objective, constraint, and cancellation failures retain their callback errors and reject Boolean numeric costs."""
        bounds = DesignBox([0.0], [1.0])
        region = CandidateRegion.box_region(bounds)
        failure = RuntimeError("family objective marker")

        def broken_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Raise a retained objective error before any native result conversion."""
            del design, assignment
            raise failure

        with self.assertRaises(RuntimeError) as caught:
            optimize_product_family(broken_cost, boxes=[bounds], options={
                "continuous": {"maximum_iterations": 0},
            })
        self.assertIs(caught.exception, failure)

        constraint_failure = RuntimeError("family constraint marker")

        def broken_constraint(design: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Raise a known exception while native search qualifies one owned design."""
            del design
            raise constraint_failure

        with self.assertRaises(RuntimeError) as caught:
            find_common_design([region], constraint=broken_constraint)
        self.assertIs(caught.exception, constraint_failure)

        cancellation_failure = RuntimeError("family cancellation marker")

        def broken_cancellation() -> bool:
            """Raise a known error from the native stop predicate."""
            raise cancellation_failure

        with self.assertRaises(RuntimeError) as caught:
            find_common_design([region], cancellation=broken_cancellation)
        self.assertIs(caught.exception, cancellation_failure)

        def boolean_cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return an invalid Boolean scalar without weakening the declared numerical callback type."""
            del design, assignment
            return cast(float, True)

        with self.assertRaises(TypeError):
            optimize_product_family(boolean_cost, boxes=[bounds])
        with self.assertRaises(TypeError):
            find_common_design([region], cancellation=lambda: cast(bool, 1))

    def test_batch_preflight_precedes_model_work_and_original_model_errors_survive(self) -> None:
        """Invalid later controls prevent all model calls; valid cases retain the original model exception and traceback."""
        bounds = DesignBox([0.0], [1.0])
        seen: list[FloatArray] = []
        failure = RuntimeError("batch model marker")

        def broken_model(samples: FloatArray) -> DesignEvaluation:
            """Record owned rows and raise an error with a named callback frame."""
            seen.append(samples)
            raise failure

        with self.assertRaises(TypeError):
            run_box_batch(broken_model, bounds, bounds, [
                {"id": "first", "options": {"number_samples": 2}},
                {"id": "invalid", "options": {"number_samples": cast(int, True)}},
            ])
        self.assertEqual(seen, [])
        try:
            run_box_batch(broken_model, bounds, bounds, [{"id": "first", "options": {
                "number_samples": 2, "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 0,
            }}])
        except RuntimeError as caught:
            self.assertIs(caught, failure)
            frames: list[str] = []
            trace = caught.__traceback__
            while trace is not None:
                frames.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("broken_model", frames)
        else:
            self.fail("the original batch model exception was not raised")
        self.assertEqual(len(seen), 1)

    def test_missing_statistics_and_native_table_inheritance_stay_explicit(self) -> None:
        """Missing observations do not become zero, and blank table options inherit fixed controls."""
        summary = descriptive_statistics([None, 4.0])
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["missing"], 1)
        self.assertIsNone(summary["sample_variance"])
        self.assertIsNone(summary["standard_error"])
        paired = paired_difference_statistics([(5.0, 3.0), (None, 2.0)])
        self.assertEqual(paired["mean"], 2.0)
        self.assertEqual(paired["missing"], 1)
        with tempfile.TemporaryDirectory(prefix="designopt-native-batch-") as directory:
            path = Path(directory) / "cases.csv"
            write_batch_cases(path, [{"id": "baseline", "options": {"number_samples": ""}},
                                     {"id": "candidate", "reference_id": "baseline", "options": {"number_samples": "7"}}])
            cases = read_box_batch_cases(path, fixed_options={"number_samples": 3})
            self.assertEqual(cases[0]["options"]["number_samples"], 3)
            self.assertEqual(cases[1]["options"]["number_samples"], 7)


class FamilyExecutionBehavior(unittest.TestCase):
    """Check authoritative custom trials, native work stops, and explicit cache reuse."""

    def test_prepared_generator_keeps_authoritative_trials_and_closes_on_native_work_stop(self) -> None:
        """Broader prepared bounds permit rejected trials; copied feedback cannot replace native membership or objective evidence."""
        region = CandidateRegion.box_region(DesignBox([0.0], [1.0]))
        assignment = AssignmentScheme([0])
        for cap in (None, 3):
            with self.subTest(maximum_evaluations=cap):
                calls: list[FloatArray] = []
                closed: list[bool] = []

                def cost(design: FloatArray, sharing: AssignmentScheme) -> float:
                    """Count real calls and return a convex squared distance objective."""
                    del sharing
                    calls.append(design)
                    return float((design[0] - 0.75) ** 2)

                def optimizer(request: FamilyOptimizerRequest, seed: int) -> Generator[FloatArray, list[FamilyTrial], FamilyOptimizerReport | None]:
                    """Request rejected and accepted rows, then return an independently qualified final proposal."""
                    self.assertIs(type(seed), int)
                    self.assertGreaterEqual(seed, 0)
                    self.assertLess(seed, 2 ** 64)
                    np.testing.assert_array_equal(request["initial_designs"][0], [0.25])
                    request["initial_designs"][0][:] = 99.0
                    first = np.array([[1.5]])
                    try:
                        trials = yield first
                        self.assertFalse(trials[0]["feasible"])
                        self.assertGreater(trials[0]["violation"], 0.0)
                        trials[0]["design"][:] = 99.0
                        trials[0]["objective"] = -99.0
                        trials[0]["feasible"] = True
                        first[:] = 99.0
                        accepted = yield np.array([[0.6]])
                        self.assertTrue(accepted[0]["feasible"])
                        return {"proposal": [0.55], "reported_iterations": 45, "detail": "Prepared Solver V1"}
                    finally:
                        closed.append(True)

                result = optimize_product_family(cost, regions=[region], assignments=[assignment],
                    prepared_assignments=[{"assignment": assignment, "bounds": DesignBox([-1.0], [2.0]), "initial_design": [0.25]}],
                    optimizer=optimizer, options={"continuous": {"maximum_evaluations": cap, "retain_history": True},
                                                   "common_design": {"maximum_classification_cells": 0}})
                best = result["best"]
                assert best is not None and best["design"] is not None
                np.testing.assert_array_equal(best["design"], [0.5 if cap is not None else 0.6])
                self.assertEqual(len(calls), 3 if cap is not None else 5)
                self.assertEqual(result["diagnostics"]["objective_evaluations"], len(calls))
                self.assertEqual(result["diagnostics"]["common_design_searches"], 0)
                self.assertEqual(closed, [True])
                continuous = best["continuous"]
                assert continuous is not None
                self.assertEqual(continuous["iterations"], 0)
                self.assertEqual(continuous["evaluations"], len(calls))
                history = continuous["history"]
                assert history is not None
                np.testing.assert_array_equal(history[0]["design"], [0.25])
                self.assertTrue(any(not trial["feasible"] and trial["design"][0] == 1.5 for trial in history))
                adapter = best["adapter_output"]
                assert adapter is not None
                self.assertEqual(adapter["reported_iterations"], None if cap is not None else 45)
                self.assertEqual(adapter["detail"], None if cap is not None else "Prepared Solver V1")
                self.assertEqual(best["termination"], "evaluation_limit" if cap is not None else "complete")

    def test_persistent_cache_counts_only_new_work_and_invalidates_changed_revisions(self) -> None:
        """Reusing a verified answer skips objective work and preserves original solve counts separately."""
        bounds = DesignBox([0.0], [1.0])
        cache = FamilySearchCache()
        calls: list[FloatArray] = []

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Record admitted native objective calls with owned design storage."""
            del assignment
            calls.append(design)
            return float(design[0] ** 2)

        first = optimize_product_family(cost, boxes=[bounds], cache=cache, problem_revision="cost-v1",
                                        options={"continuous": {"maximum_iterations": 0}})
        initial_calls = len(calls)
        self.assertGreater(initial_calls, 0)
        self.assertGreater(len(cache), 0)
        second = optimize_product_family(cost, boxes=[bounds], cache=cache, problem_revision="cost-v1",
                                         options={"continuous": {"maximum_iterations": 0}})
        self.assertEqual(len(calls), initial_calls)
        self.assertEqual(second["diagnostics"]["objective_evaluations"], 0)
        self.assertEqual(second["diagnostics"]["cache_hits"], 1)
        best = second["best"]
        assert best is not None
        old = best["cached_solve_diagnostics"]
        assert old is not None
        self.assertEqual(old["objective_evaluations"], first["diagnostics"]["objective_evaluations"])
        optimize_product_family(cost, boxes=[bounds], cache=cache, problem_revision="cost-v2",
                                options={"continuous": {"maximum_iterations": 0}})
        self.assertGreater(len(calls), initial_calls)
        self.assertEqual(cache.invalidations, 1)
        cumulative = cache.diagnostics["objective_evaluations"]
        cache.reset()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.invalidations, 1)
        self.assertEqual(cache.diagnostics["objective_evaluations"], cumulative)
        with self.assertRaises(ValueError):
            optimize_product_family(cost, boxes=[bounds], cache=cache)
        with self.assertRaises(ValueError):
            optimize_product_family(cost, boxes=[bounds], complete_geometry_revision=" ")

        dynamic = analytical_region(bounds)
        dynamic_cache = FamilySearchCache()
        options: FamilyOptimizationOptions = {"continuous": {"maximum_iterations": 0},
                                             "common_design": {"search": {"maximum_iterations": 0}}}
        for _ in range(2):
            previous_calls = len(calls)
            uncached = optimize_product_family(cost, regions=[dynamic], cache=dynamic_cache,
                problem_revision="cost-v1", options=options)
            self.assertGreater(len(calls), previous_calls)
            self.assertGreater(uncached["diagnostics"]["objective_evaluations"], 0)
        optimize_product_family(cost, regions=[dynamic], cache=dynamic_cache, problem_revision="cost-v1",
            complete_geometry_revision="complete-analytical-box-v1", options=options)
        previous_calls = len(calls)
        cached = optimize_product_family(cost, regions=[dynamic], cache=dynamic_cache, problem_revision="cost-v1",
            complete_geometry_revision="complete-analytical-box-v1", options=options)
        self.assertEqual(len(calls), previous_calls)
        self.assertEqual(cached["diagnostics"]["objective_evaluations"], 0)

    def test_custom_optimizer_errors_and_boolean_report_counts_remain_explicit(self) -> None:
        """Generator failures retain the original callback exception; reported iteration counts reject Boolean coercion."""
        bounds = DesignBox([0.0], [1.0])
        failure = RuntimeError("family generator marker")

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return a finite native-qualified scalar objective for each admitted row."""
            del assignment
            return float(design[0] ** 2)

        def broken(request: FamilyOptimizerRequest, seed: int) -> Generator[FloatArray, list[FamilyTrial], FamilyOptimizerReport | None]:
            """Raise the retained error after one generator request receives actual native trials."""
            del request, seed
            yield np.array([[0.25]])
            raise failure

        try:
            optimize_product_family(cost, boxes=[bounds], optimizer=broken)
        except RuntimeError as caught:
            self.assertIs(caught, failure)
            frames: list[str] = []
            trace = caught.__traceback__
            while trace is not None:
                frames.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("broken", frames)
        else:
            self.fail("the original optimizer generator error was not raised")

        def invalid_count(request: FamilyOptimizerRequest, seed: int) -> FamilyOptimizerReport:
            """Return an invalid Boolean iteration count without replacing the declared integer report type."""
            del request, seed
            return {"reported_iterations": cast(int, True)}

        with self.assertRaises(TypeError):
            optimize_product_family(cost, boxes=[bounds], optimizer=invalid_count)
