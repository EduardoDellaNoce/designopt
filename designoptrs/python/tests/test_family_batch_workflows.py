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

from designoptrs import (
    AssignmentScheme, BatchCaseLimits, CaseLimitsWarning, CandidateRegion, DesignBox, DesignEvaluation, assignment_schemes,
    descriptive_statistics, find_common_design, group_intervals, iter_assignment_schemes,
    optimize_product_family, optimize_product_family_runs, paired_difference_statistics, read_box_batch_cases,
    read_component_batch_cases, run_box_batch, validate_component_commonality, write_batch_cases,
)

from designoptrs.contracts import (
    BoxBatchCase, BoxSsoOptions, CommonDesignFinderReport, FamilyOptimizationCandidate, FamilyOptimizationOptions, FamilyOptimizerReport,
    FamilyOptimizerRequest, FamilyTrial,
)

FloatArray = NDArray[np.float64]


def accepted_batch(samples: FloatArray) -> DesignEvaluation:
    """Return one satisfied performance requirement and no physical requirements per design."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class FamilyBatchBehavior(unittest.TestCase):
    """Check native mathematical result signals and retained scientific evidence."""

    def test_lazy_and_complete_collectors_preserve_canonical_partitions(self) -> None:
        """A lazy prefix avoids full collection; an unrestricted collector returns all canonical partitions."""
        prefix = list(islice(iter_assignment_schemes(30), 2))
        self.assertEqual(prefix[0].number_of_groups, 1)
        self.assertEqual(len(prefix[0].groups), 30)
        self.assertEqual(len(assignment_schemes(3)), 5)
        canonical = AssignmentScheme.canonicalize([8, 8, 3])
        self.assertEqual(canonical.groups, [0, 0, 1])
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
        self.assertEqual(result["outcome"], "certified-infeasible")
        self.assertIsNone(result["design"])
        self.assertEqual(result["score"], np.inf)
        self.assertIsNone(result["bounds"])
        self.assertEqual(result["diagnostics"]["scored_rows"], 0)

    def test_finder_infeasibility_prunes_supersets_only_when_trusted(self) -> None:
        """A finder claim reads back as finder-infeasible and fails its pattern only when trusted."""
        regions = [CandidateRegion.box_region(DesignBox([0.0], [1.0])) for _ in range(3)]

        def finder(selected: list[CandidateRegion]) -> CommonDesignFinderReport:
            """Claim the pair (0, 1) infeasible; witness every other subset at 0.5."""
            if len(selected) == 2 and selected[0] is regions[0] and selected[1] is regions[1]:
                return {"outcome": "certified-infeasible"}
            return {"outcome": "feasible", "design": [0.5], "score": -1.0}

        for trust, failed, unresolved in ((False, 0, 1), (True, 1, 0)):
            result = validate_component_commonality(
                regions, finder=finder, options={"trust_finder_infeasibility": trust}
            )
            self.assertEqual(len(result["failed_patterns"]), failed)
            self.assertEqual(len(result["unresolved_patterns"]), unresolved)
            pair = [entry for entry in result["subset_results"] if entry["members"] == [0, 1]]
            self.assertEqual(pair[0]["result"]["outcome"], "finder-infeasible")

    def test_family_assignment_limit_retains_verified_incumbent_and_truthful_traversal(self) -> None:
        """One explicit assignment can find a feasible design while the full assignment traversal remains incomplete."""
        calls: list[FloatArray] = []

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Record an owned design and return its finite squared Euclidean norm."""
            self.assertGreaterEqual(assignment.number_of_groups, 1)
            calls.append(design)
            return float(np.dot(design, design))

        result = optimize_product_family(cost, boxes=[DesignBox([0.0], [1.0]), DesignBox([0.5], [1.5])],
            options={"evaluation_budget": 1, "continuous": {"method": "coordinate-poll", "maximum_iterations": 0}})
        self.assertFalse(result["traversal_complete"])
        self.assertEqual(result["termination"], "assignment-limit")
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

    def test_reused_check_costs_keep_the_family_design_and_save_two_cost_calls(self) -> None:
        """reuse_evaluated_costs keeps the checked family design and saves two cost calls."""
        boxes = [DesignBox([0.0], [1.0]), DesignBox([0.0], [1.0])]
        calls: dict[bool, int] = {True: 0, False: 0}

        def solve(reuse: bool) -> FamilyOptimizationCandidate:
            """Solve the one shared-design assignment and count the cost calls of this option value."""
            def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
                """Count one call and return a cost with its minimum at 0.3."""
                del assignment
                calls[reuse] += 1
                return float((design[0] - 0.3) ** 2)

            result = optimize_product_family(cost, boxes=boxes, assignments=[[0, 0]],
                options={"reuse_evaluated_costs": reuse})
            self.assertEqual(result["diagnostics"]["objective_evaluations"], calls[reuse])
            best = result["best"]
            assert best is not None
            return best

        reused = solve(True)
        fresh = solve(False)
        # SQP evaluates the cost at its start and its final design, so both checks reuse stored costs.
        self.assertEqual(calls[False], calls[True] + 2)
        reused_design = reused["design"]
        fresh_design = fresh["design"]
        assert reused_design is not None and fresh_design is not None
        np.testing.assert_array_equal(reused_design, fresh_design)
        self.assertEqual(reused["cost"], fresh["cost"])
        reused_search = reused["continuous"]
        fresh_search = fresh["continuous"]
        assert reused_search is not None and fresh_search is not None
        self.assertEqual(reused_search["evaluations"], fresh_search["evaluations"])

    def test_shared_genetic_runs_keep_independent_results_and_solve_fewer_assignments(self) -> None:
        """Protect optimize_product_family_runs: each run gives the independent result of its seed, with fewer solves."""
        boxes = [DesignBox([0.0], [1.0]), DesignBox([0.5], [1.5]), DesignBox([0.8], [2.0])]

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return the squared design norm plus one per group."""
            return float(np.dot(design, design)) + assignment.number_of_groups

        options: FamilyOptimizationOptions = {
            "assignment_search": {"genetic": {"population_size": 3, "generations": 2, "tournament_size": 2}},
            "continuous": {"method": "coordinate-poll", "maximum_iterations": 20},
        }
        independent = [optimize_product_family(cost, boxes=boxes, options=options, seed=seed) for seed in (3, 4)]
        shared = optimize_product_family_runs(cost, seeds=[3, 4], boxes=boxes, options=options)
        self.assertEqual(len(shared), 2)
        for one, other in zip(independent, shared):
            first, second = one["best"], other["best"]
            assert first is not None and second is not None
            self.assertEqual(first["assignment"].groups, second["assignment"].groups)
            self.assertEqual(first["cost"], second["cost"])
            self.assertEqual(
                [(entry["assignment"].groups, entry["cost"]) for entry in one["assignment_results"]],
                [(entry["assignment"].groups, entry["cost"]) for entry in other["assignment_results"]],
            )
        self.assertLess(shared[1]["diagnostics"]["assignment_evaluations"],
                        independent[1]["diagnostics"]["assignment_evaluations"])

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
            self.assertEqual(run["result"]["executed_options"]["number_samples"], 3)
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

        def broken_constraint(design: FloatArray) -> FloatArray:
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

    def test_whole_family_equalities_keep_raw_values_and_use_one_tolerance(self) -> None:
        """Raw complete-family equalities use an absolute allowance once; group callbacks stay inequality-only."""
        bounds = DesignBox([0.0], [1.0])

        def channels(point: FloatArray, assignment: AssignmentScheme) -> tuple[FloatArray, FloatArray]:
            """Return a satisfied inequality and an equality outside the default absolute allowance."""
            del point, assignment
            return np.array([[-np.inf]]), np.array([[1.5e-6]])

        result = optimize_product_family(lambda point, sharing: float(point[0] ** 2), boxes=[bounds],
            family_constraint=channels, options={"continuous": {"maximum_iterations": 0}})
        self.assertIsNone(result["best"])
        candidates = result["candidates"]
        assert candidates is not None
        check = candidates[0]["evidence"]["candidate"]
        assert check is not None
        self.assertEqual(check["rejection_reason"], "nonlinear-equality")
        self.assertEqual(check["equality"], [1.5e-6])
        self.assertEqual(check["inequality"], [-np.inf])
        with self.assertRaises(TypeError):
            find_common_design([CandidateRegion.box_region(bounds)], constraint=lambda point: ([], []),
                options={"search": {"maximum_iterations": 0}})

    def test_case_limits_keep_declared_controls_and_record_resolved_metrics_only_options(self) -> None:
        """Common limits scale all cases and preserve the controls that actually ran without retained full results."""
        bounds = DesignBox([0.0], [1.0])
        cases: list[BoxBatchCase] = [
            {"id": "large", "options": {"number_samples": 80, "exploration_samples": [40, 80],
                "consolidation_samples": [20], "maximum_exploration_iterations": 4, "maximum_consolidation_iterations": 3}},
            {"id": "small", "options": {"number_samples": 20,
                "maximum_exploration_iterations": 4, "maximum_consolidation_iterations": 3}},
        ]
        with self.assertWarns(CaseLimitsWarning):
            runs = run_box_batch(accepted_batch, bounds, bounds, cases, retain_optimization_results=False,
                case_limits=BatchCaseLimits(sample_count=20, maximum_iterations=0, maximum_function_evaluations=1))
        self.assertEqual(runs[0]["case"]["options"]["number_samples"], 80)
        self.assertEqual(runs[0]["result"]["executed_options"]["exploration_samples"], [10, 20])
        self.assertEqual(runs[1]["result"]["executed_options"]["exploration_samples"], [5])
        for run in runs:
            self.assertIsNone(run["result"]["optimization_result"])
            self.assertEqual(run["result"]["executed_options"]["maximum_function_evaluations"], 1)
        with self.assertRaises(TypeError):
            BatchCaseLimits(sample_count=cast(int, True))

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
            self.assertTrue(path.read_text(encoding="utf-8").startswith("id,reference_id,number_samples"))
            cases = read_box_batch_cases(path, fixed_options={"number_samples": 3})
            self.assertEqual(cases[0]["options"]["number_samples"], 3)
            self.assertEqual(cases[1]["options"]["number_samples"], 7)

    def test_batch_readers_take_an_explicit_delimiter(self) -> None:
        """The box and component case readers take an explicit `delimiter` and reject one they cannot apply."""
        with tempfile.TemporaryDirectory(prefix="designopt-native-batch-") as directory:
            comma = Path(directory) / "comma.csv"
            semicolon = Path(directory) / "semicolon.csv"
            comma.write_text("id,reference_id,number_samples\nbaseline,,5\ncandidate,baseline,7\n", encoding="utf-8")
            semicolon.write_text("id;reference_id;number_samples\nbaseline;;5\ncandidate;baseline;7\n", encoding="utf-8")
            expected = read_box_batch_cases(comma)
            self.assertEqual(read_box_batch_cases(semicolon, delimiter=";"), expected)
            self.assertEqual([case["options"]["number_samples"] for case in expected], [5, 7])
            components = read_component_batch_cases(semicolon, delimiter=";")
            self.assertEqual([case["id"] for case in components], ["baseline", "candidate"])
            with self.assertRaises(ValueError):
                read_box_batch_cases(semicolon)
            with self.assertRaisesRegex(ValueError, "delimiter must be one ASCII character"):
                read_box_batch_cases(semicolon, delimiter=";;")
            with self.assertRaisesRegex(ValueError, "delimiter applies only to delimited text"):
                read_component_batch_cases(Path(directory) / "cases.xlsx", delimiter=";")


class FamilyExecutionBehavior(unittest.TestCase):
    """Check authoritative proposals, native work stops, and call-local memo answers."""

    def test_prepared_generator_selects_only_start_or_final_proposal(self) -> None:
        """A better intermediate query stays diagnostic; a finite final proposal is checked independently."""
        region = CandidateRegion.box_region(DesignBox([0.0], [1.0]))
        assignment = AssignmentScheme([0])
        calls: list[FloatArray] = []
        closed: list[bool] = []

        def cost(design: FloatArray, sharing: AssignmentScheme) -> float:
            """Count actual cost calls and return the squared distance from 0.75."""
            del sharing
            calls.append(design)
            return float((design[0] - 0.75) ** 2)

        def optimizer(request: FamilyOptimizerRequest, seed: int) -> Generator[FloatArray, list[FamilyTrial], FamilyOptimizerReport | None]:
            """Mutate owned request/feedback copies, then return a distinct final proposal."""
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
            optimizer=optimizer, options={"continuous": {"retain_history": True}})
        best = result["best"]
        assert best is not None and best["design"] is not None
        np.testing.assert_array_equal(best["design"], [0.55])
        self.assertEqual(best["evidence"]["source"], "candidate")
        self.assertEqual(result["diagnostics"]["objective_evaluations"], len(calls))
        self.assertEqual(result["diagnostics"]["common_design_searches"], 0)
        self.assertEqual(closed, [True])
        continuous = best["continuous"]
        assert continuous is not None and continuous["history"] is not None
        self.assertTrue(any(not trial["feasible"] and trial["design"][0] == 1.5 for trial in continuous["history"]))
        adapter = best["adapter_output"]
        assert adapter is not None
        self.assertEqual(adapter["reported_iterations"], 45)
        self.assertEqual(adapter["detail"], "Prepared Solver V1")

    def test_generator_closes_when_native_request_budget_stops_work(self) -> None:
        """An exhausted request budget closes the generator, and the result keeps only the checked start."""
        closed: list[bool] = []

        def optimizer(request: FamilyOptimizerRequest, seed: int) -> Generator[FloatArray, list[FamilyTrial], FamilyOptimizerReport | None]:
            """Request another row after one admitted observation."""
            del request, seed
            try:
                yield np.array([[0.25]])
                yield np.array([[0.6]])
                return {"proposal": [0.55]}
            finally:
                closed.append(True)

        # A search stops two evaluations before its allowance, so an allowance of one admits no row.
        result = optimize_product_family(lambda point, sharing: float(point[0] ** 2),
            boxes=[DesignBox([0.0], [1.0])], optimizer=optimizer,
            options={"continuous": {"maximum_evaluations": 1}})
        best = result["best"]
        assert best is not None
        # The checked start (the box midpoint), not the unadmitted row 0.6 or the unchecked proposal 0.55.
        np.testing.assert_array_equal(best["design"], [0.5])
        self.assertEqual(best["evidence"]["source"], "incumbent")
        assert best["evidence"]["candidate"] is not None
        self.assertFalse(best["evidence"]["candidate"]["accepted"])
        assert best["continuous"] is not None
        self.assertEqual(best["continuous"]["evaluations"], 1)
        candidates = result["candidates"]
        assert candidates is not None
        self.assertEqual(candidates[0]["termination"], "evaluation-limit")
        self.assertEqual(closed, [True])

    def test_duplicate_assignment_answers_are_call_local_and_consume_requested_entry_budget(self) -> None:
        """Duplicate entries reuse conclusive answers within one call; later calls perform fresh cost work."""
        bounds = DesignBox([0.0], [1.0])
        shared = AssignmentScheme([0, 0])
        separate = AssignmentScheme([0, 1])
        calls: list[FloatArray] = []

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Record owned designs and return a finite squared norm."""
            del assignment
            calls.append(design)
            return float(np.dot(design, design))

        for _ in range(2):
            previous = len(calls)
            result = optimize_product_family(cost, boxes=[bounds, bounds], assignments=[shared, shared, separate],
                options={"evaluation_budget": 2, "continuous": {"maximum_iterations": 0}})
            self.assertGreater(len(calls), previous)
            self.assertEqual(result["processed_assignments"], 2)
            self.assertEqual(result["diagnostics"]["assignment_evaluations"], 1)
            self.assertEqual(result["diagnostics"]["cache_hits"], 1)
            self.assertEqual(result["stop_reason"], "evaluation-budget")
            self.assertEqual(len(result["assignment_results"]), 1)
            candidates = result["candidates"]
            assert candidates is not None
            self.assertEqual(candidates[1]["diagnostics"]["objective_evaluations"], 0)
            self.assertIsNotNone(candidates[1]["cached_solve_diagnostics"])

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
