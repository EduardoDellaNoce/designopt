"""Protect the family variant-score controls, budgeted enumeration, and the shared names of family evidence."""

from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from collections.abc import Generator, Sequence
from itertools import product

from designoptrs import (
    AssignmentScheme, CandidateRegion, DesignBox, enumerate_assignment_schemes, find_common_design,
    optimize_product_family,
)
from designoptrs.contracts import CommonDesignOptions, FamilyMetaheuristicReport

FloatArray = NDArray[np.float64]


def square() -> DesignBox:
    """Return the unit square."""
    return DesignBox([0.0, 0.0], [1.0, 1.0])


class FamilyScoresAndEvidence(unittest.TestCase):
    """Check that the native family controls reach Python and that evidence keeps the shared names."""

    def test_linear_program_evidence_uses_the_shared_names(self) -> None:
        """The linear-program witness reports the DesignOptPy reason value and the LP status name.

        Regression: an old reason value (`"linear-program-witness"`), an old evidence key (`number_rows`,
        `program_status`, `certificate_regions`), or the old option key `physical_linear_rows` reaches Python.
        """
        right = CandidateRegion.planar(square(), [([0.5, 0.5], [1.0, 0.0], [1.0, 1.0])])
        left = CandidateRegion.planar(square(), [([0.5005, 0.5], [-1.0, 0.0], [1.0, 1.0])])
        options: CommonDesignOptions[float, float] = {
            "check_existing_samples": False, "check_score_optimization": False,
            "physical_linear_inequalities": {"matrix": [[0.0, 1.0]], "rhs": [2.0]},
        }
        result = find_common_design([right, left], options=options)
        self.assertEqual(result["reason"], "linear-program")
        evidence = result["linear_program"]
        assert evidence is not None
        self.assertEqual(evidence["solver_status"], "optimal")
        self.assertEqual(evidence["row_count"], 3)
        self.assertNotIn("number_rows", evidence)
        self.assertIn("core", evidence)
        self.assertIn("minimax_point", evidence)
        with self.assertRaisesRegex(ValueError, "unknown common_options option: physical_linear_rows"):
            find_common_design([right, left], options={"physical_linear_rows": None})

    def test_variant_good_callback_ranks_the_retained_designs(self) -> None:
        """A variant_good callback replaces the built-in rule of the cumulative retained-row ranking.

        Two known designs lie inside the box region. A callback that prefers one row and the opposite callback
        select different witnesses; the built-in policy keys and weights are accepted.
        Regression: the callbacks or the policy keys do not reach the native search, or a callback without
        `use_variant_score` is ignored instead of raising.
        """
        region = CandidateRegion.box_region(square())
        known = [[0.5, 0.5], [0.2, 0.2]]
        options: CommonDesignOptions[float, float] = {
            "known_designs": known, "check_score_optimization": False, "check_with_linear_program": False,
            "existing_sample_ranking": "cumulative",
            "variant_score_policy": {"good": "worst-case", "bad": "worst-case"},
            "variant_score_weights": [2.0],
        }
        calls: list[int] = []

        def prefer(first: bool) -> Callable[[FloatArray, FloatArray], FloatArray]:
            """Return a callback that ranks the rows by the magnitude of their region score, or by its inverse.

            Membership fixes the sign of the variant score, so only the magnitude can rank the rows.
            """
            def score(scores: FloatArray, weights: FloatArray) -> FloatArray:
                """Record the call and return one magnitude per row."""
                calls.append(scores.shape[0])
                np.testing.assert_array_equal(weights, [2.0])
                magnitude = np.abs(scores[:, 0]) + 1e-3
                return magnitude if first else 1.0 / magnitude
            return score

        one = find_common_design([region], options=options, variant_good=prefer(True))
        other = find_common_design([region], options=options, variant_good=prefer(False))
        self.assertTrue(calls)
        self.assertEqual(one["outcome"], "feasible")
        self.assertEqual(other["outcome"], "feasible")
        assert one["design"] is not None and other["design"] is not None
        self.assertFalse(np.array_equal(one["design"], other["design"]))
        with self.assertRaisesRegex(ValueError, "variant scoring requires use_variant_score"):
            find_common_design([region], options={**options, "use_variant_score": False}, variant_good=prefer(True))

    def test_budgeted_enumeration_reports_its_prefix_and_state_count(self) -> None:
        """The budgeted enumeration counts entered search states and stops with a truthful flag.

        Regression: the enumeration is missing from Python, the state count differs from the native unit, or the
        stub order literal accepts the removed spelling `"rgs"`.
        """
        complete = enumerate_assignment_schemes(3)
        self.assertTrue(complete["complete"])
        self.assertEqual(len(complete["schemes"]), 5)
        self.assertEqual(complete["visited_states"], 12)
        self.assertEqual(enumerate_assignment_schemes(3, order="restricted-growth")["visited_states"], 8)
        stopped = enumerate_assignment_schemes(3, evaluation_budget=4)
        self.assertFalse(stopped["complete"])
        self.assertEqual(stopped["stop_reason"], "evaluation-budget")
        self.assertEqual(stopped["visited_states"], 4)
        with self.assertRaisesRegex(ValueError, "order must be by-groups or restricted-growth"):
            enumerate_assignment_schemes(3, order="rgs")  # type: ignore[arg-type]

    def test_exhaustive_family_result_has_no_final_status(self) -> None:
        """The exhaustive family search reports no final status and no custom selection.

        Regression: the typed keys `final_status`, `selected_assignment`, and `metaheuristic_output` are missing.
        """
        boxes = [DesignBox([0.0], [0.6]), DesignBox([0.4], [1.0])]
        result = optimize_product_family(lambda design, assignment: float(np.sum(design)), boxes=boxes)
        self.assertIsNone(result["final_status"])
        self.assertIsNone(result["selected_assignment"])
        self.assertIsNone(result["metaheuristic_output"])
        self.assertEqual(result["diagnostics"]["pooled_rows"] >= 0, True)

    def test_custom_assignment_search_drives_a_generator_with_native_costs(self) -> None:
        """A Python generator searches the assignment labels and receives each native cost through send.

        Regression: the custom search does not reach the native outer-search hook, the bounds or the keyword options
        do not reach the callable, the costs differ from the exhaustive search, the selection or its output text is
        not reported, or a generator exception loses its identity.
        """
        boxes = [DesignBox([0.0], [1.0]), DesignBox([0.5], [1.5]), DesignBox([0.8], [2.0])]

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return the squared design norm plus one per group."""
            return float(np.dot(design, design)) + assignment.number_of_groups

        seen: list[tuple[list[int], list[int]]] = []
        costs: list[float] = []

        def every_label(lower: list[int], upper: list[int], *, label: str) -> Generator[Sequence[int], float, FamilyMetaheuristicReport]:
            """Yield every reduced label vector inside the bounds and select the cheapest one."""
            seen.append((lower, upper))
            best: tuple[float, list[int]] = (float("inf"), [0] * len(lower))
            for labels in product(*(range(low, high + 1) for low, high in zip(lower, upper))):
                value = yield list(labels)
                costs.append(value)
                if value < best[0]:
                    best = (value, list(labels))
            return {"assignment_values": best[1], "output": f"{label}: {len(costs)} proposals"}

        options = {"assignment_search": "custom", "continuous": {"method": "coordinate-poll", "maximum_iterations": 20}}
        result = optimize_product_family(cost, boxes=boxes, options=options,  # type: ignore[arg-type]
            metaheuristic=every_label, metaheuristic_options={"label": "grid"})
        self.assertEqual(seen, [([0, 0], [1, 2])])
        self.assertEqual(len(costs), 6)
        self.assertEqual(result["metaheuristic_output"], "grid: 6 proposals")
        self.assertEqual(result["final_status"], "feasible")
        exhaustive = optimize_product_family(cost, boxes=boxes,
            options={"continuous": {"method": "coordinate-poll", "maximum_iterations": 20}})
        best = exhaustive["best"]
        selected = result["selected_assignment"]
        assert best is not None and selected is not None
        self.assertEqual(selected.groups, best["assignment"].groups)
        self.assertEqual(min(costs), best["cost"])
        sentinel = LookupError("outer search failed")

        def failing(lower: list[int], upper: list[int]) -> Generator[Sequence[int], float, FamilyMetaheuristicReport]:
            """Raise after the first native cost."""
            yield [0] * len(lower)
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_product_family(cost, boxes=boxes, options=options, metaheuristic=failing)  # type: ignore[arg-type]
        self.assertIs(context.exception, sentinel)
        with self.assertRaises(ValueError):
            optimize_product_family(cost, boxes=boxes, options=options)  # type: ignore[arg-type]

    def test_supplied_metaheuristic_selects_the_custom_search(self) -> None:
        """A metaheuristic without an assignment_search key runs the custom search; another explicit search is an error.

        Regression: the binding keeps the exhaustive default and rejects the call, or it silently ignores a
        metaheuristic beside an explicit built-in search.
        """
        boxes = [DesignBox([0.0], [1.0]), DesignBox([0.5], [1.5])]

        def cost(design: FloatArray, assignment: AssignmentScheme) -> float:
            """Return the squared design norm plus one per group."""
            return float(np.dot(design, design)) + assignment.number_of_groups

        def first_label(lower: list[int], upper: list[int]) -> Generator[Sequence[int], float, FamilyMetaheuristicReport]:
            """Request the shared-group assignment once and select it."""
            yield list(lower)
            return {"assignment_values": list(lower), "output": "first"}

        result = optimize_product_family(cost, boxes=boxes, metaheuristic=first_label,
                                         options={"continuous": {"method": "coordinate-poll", "maximum_iterations": 20}})
        self.assertEqual(result["metaheuristic_output"], "first")
        self.assertIsNotNone(result["selected_assignment"])
        with self.assertRaisesRegex(ValueError, "metaheuristic needs assignment_search custom"):
            optimize_product_family(cost, boxes=boxes, metaheuristic=first_label,
                                    options={"assignment_search": "exhaustive"})


if __name__ == "__main__":
    unittest.main()
