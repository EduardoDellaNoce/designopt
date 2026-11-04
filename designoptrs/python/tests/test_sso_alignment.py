"""Protect SSO termination evidence, optional diagnostics, trust bounds, and seed validation."""

from __future__ import annotations

import unittest
from collections.abc import Generator
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designopt_rust import (
    CandidateRegion,
    ComponentLayout,
    DesignBox,
    DesignEvaluation,
    NativeEvaluator,
    PredictionRange,
    box_sso_defaults,
    compensation_defaults,
    component_sso_defaults,
    optimize_components_from_box,
    optimize_box,
    optimize_components,
    trim_components_with_strategies,
)
from designopt_rust.contracts import (
    BoxIteration,
    BoxSsoOptions,
    ComponentCutDiagnostic,
    ComponentMeasureReply,
    ComponentPassDiagnostic,
    ComponentSsoOptions,
    FastForwardDiagnostics,
)

FloatArray = NDArray[np.float64]


def satisfied_rows(samples: FloatArray) -> DesignEvaluation:
    """Return one satisfied performance requirement for each finite sample row."""
    return DesignEvaluation(-np.ones((len(samples), 1)))


class SsoAlignmentBehavior(unittest.TestCase):
    """Check changed native contracts through their public Python boundaries."""

    def test_status_lists_and_useful_evidence_survive_disabled_history(self) -> None:
        """Denied work has no witness; a completed accepted batch retains its witness without history."""
        domain = DesignBox([0.0], [1.0])
        calls: list[int] = []

        def counted(samples: FloatArray) -> DesignEvaluation:
            """Record actual evaluator rows, then return satisfied performance requirements."""
            calls.append(len(samples))
            return satisfied_rows(samples)

        options: BoxSsoOptions = {
            "number_samples": 2,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "fixed_exploration_iterations": True,
            "maximum_function_evaluations": 0,
            "retain_history": False,
            "apply_leanness": "never",
        }
        denied = optimize_box(counted, domain, domain, options=options)
        self.assertEqual(calls, [])
        self.assertEqual(denied["termination_reason"], "not-run")
        self.assertEqual(denied["termination_reasons"][0], denied["termination_reason"])
        self.assertIn("evaluation-limit", denied["termination_reasons"])
        self.assertFalse(denied["has_useful_retained_evidence"])
        options["maximum_function_evaluations"] = 2
        completed = optimize_box(counted, domain, domain, options=options)
        self.assertEqual(calls, [2])
        self.assertEqual(completed["iterations"], [])
        self.assertTrue(completed["has_useful_retained_evidence"])
        self.assertEqual(completed["termination_reason"], completed["termination_reasons"][0])

    def test_optional_geometry_callback_and_growth_evidence_keep_their_domains(self) -> None:
        """Fixed exploration requests no optional comparison unless enabled; callback errors retain identity."""
        domain = DesignBox([0.0], [1.0])
        observed: list[BoxIteration] = []
        changes: list[tuple[DesignBox, DesignBox]] = []

        def progress(record: BoxIteration) -> bool:
            """Retain a copied completed record without stopping the run."""
            observed.append(record)
            return False

        def geometry(previous: DesignBox, current: DesignBox) -> float:
            """Keep the supplied boxes and report a finite nonnegative comparison."""
            changes.append((previous, current))
            return 0.25

        options: BoxSsoOptions = {
            "number_samples": 2,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "fixed_exploration_iterations": True,
            "adaptive_growth": False,
            "retain_history": False,
            "apply_leanness": "never",
        }
        optimize_box(satisfied_rows, domain, domain, options=options, progress=progress,
                     geometry_change=geometry)
        self.assertEqual(changes, [])
        self.assertIsNone(observed[-1]["geometry_change"])
        options["save_geometry_change"] = True
        optimize_box(satisfied_rows, domain, domain, options=options, progress=progress,
                     geometry_change=geometry)
        self.assertEqual(len(changes), 1)
        self.assertEqual(observed[-1]["geometry_change"], 0.25)
        self.assertEqual(observed[-1]["growth_rate_update"], "not-adaptive")
        self.assertIsNone(observed[-1]["growth_rate_after_rollback"])
        marker = LookupError("original geometry callback")

        def broken(previous: DesignBox, current: DesignBox) -> float:
            """Raise the original geometry comparison error for finite input boxes."""
            del previous, current
            raise marker

        with self.assertRaises(LookupError) as caught:
            optimize_box(satisfied_rows, domain, domain, options=options, geometry_change=broken)
        self.assertIs(caught.exception, marker)

    def test_trusted_bounds_preserve_skipped_measures_and_optional_range_masks(self) -> None:
        """Explicit infinite bounds filter prediction rows and retain raw measures without fabricated masks."""
        lower = np.array([-np.inf])
        upper = np.array([0.5])
        trust = PredictionRange.from_bounds(lower, upper)
        upper[:] = 99.0
        self.assertEqual(trust.kind, "trusted-box")
        self.assertEqual(trust.design_dimension, 1)
        self.assertIsNone(trust.bounds)
        np.testing.assert_array_equal(trust.upper, [0.5])
        predicted: list[FloatArray] = []

        def predict(samples: FloatArray) -> FloatArray:
            """Record the trusted design rows and return one finite measure per row."""
            predicted.append(samples.copy())
            return -np.ones((len(samples), 1))

        evaluator = NativeEvaluator.prediction(predict, performance_range=trust, retain_diagnostics=True)
        evaluator([[0.25], [0.75]])
        np.testing.assert_array_equal(predicted[0], [[0.25]])
        diagnostics = cast(FastForwardDiagnostics, evaluator.diagnostics)
        np.testing.assert_array_equal(diagnostics["performance_prediction_range_valid"], [True, False])
        np.testing.assert_array_equal(diagnostics["performance_measure"], [[-1.0], [np.inf]])
        self.assertIsNone(diagnostics["physical_prediction_range_valid"])
        self.assertEqual(diagnostics["physical_feasibility_measure"].shape, (2, 0))
        self.assertNotIn("raw_performance_deficit", diagnostics)
        empty = PredictionRange.from_bounds([1.0], [0.0])
        np.testing.assert_array_equal(empty.lower, [1.0])
        self.assertIsNone(empty.bounds)
        with self.assertRaises(ValueError):
            PredictionRange.from_bounds([np.nan], [1.0])

    def test_numeric_seed_validation_precedes_conversion_and_skips_explicit_regions(self) -> None:
        """A flat numeric seed rejects zero effective growth before hull construction; explicit geometry bypasses that hook."""
        domain = DesignBox([-1.0], [1.0])
        initial = DesignBox([0.0], [0.0])
        layout = ComponentLayout([[0]], 1)
        options: ComponentSsoOptions = {
            "number_samples": 2,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "growth_rate": 0.0,
            "adaptive_growth": False,
            "maximum_function_evaluations": 0,
            "apply_leanness": "never",
        }
        with self.assertRaisesRegex(ValueError, "numeric initial design"):
            optimize_components_from_box(satisfied_rows, initial, domain, layout, kinds=["convex-hull"], options=options)
        explicit = CandidateRegion.box_region(domain, initial)
        result = optimize_components(satisfied_rows, [explicit], domain, layout, options=options)
        self.assertEqual(result["evaluated_rows"], 0)
        self.assertEqual(result["termination_reason"], "not-run")
        self.assertFalse(result["has_useful_retained_evidence"])
        self.assertFalse(box_sso_defaults()["save_geometry_change"])
        self.assertFalse(component_sso_defaults()["save_geometry_change"])
        self.assertTrue(compensation_defaults()["normalize_witness_dimensions"])
        self.assertIsNone(compensation_defaults()["maximum_cached_designs"])

    def test_cut_and_pass_generators_request_cached_viable_volume_without_trial_measures(self) -> None:
        """Both ranker protocols expose native sample-based viable volume through explicit lazy queries."""
        domain = DesignBox([0.0], [1.0])
        replies: list[float] = []

        def cut(diagnostic: ComponentCutDiagnostic) -> Generator[Literal["viable-volume"], ComponentMeasureReply, ArrayLike]:
            """Request one trial's viable volume twice and rank from its cached observation."""
            del diagnostic
            first = yield "viable-volume"
            second = yield "viable-volume"
            self.assertIsNone(first["status"])
            self.assertEqual(first, second)
            value = first["value"]
            assert value is not None
            replies.append(value)
            return [value]

        def pass_rank(diagnostic: ComponentPassDiagnostic) -> Generator[Literal["viable-volume"], ComponentMeasureReply, ArrayLike]:
            """Request the completed pass's viable volume without requesting geometry measurement."""
            del diagnostic
            reply = yield "viable-volume"
            self.assertIsNone(reply["status"])
            value = reply["value"]
            assert value is not None
            replies.append(value)
            return [value]

        result = trim_components_with_strategies(
            [CandidateRegion.box_region(domain)], ComponentLayout([[0]], 1),
            [[0.1], [0.4], [0.9]], [True, True, False], [True, True, True], [-1.0, -1.0, 1.0],
            options={"passes": "single", "order": "score-ascending"}, cut_ranker=cut, pass_ranker=pass_rank,
        )
        self.assertGreaterEqual(len(replies), 2)
        self.assertTrue(all(np.isfinite(value) and value >= 0.0 for value in replies))
        self.assertEqual(result["work"]["trial_measure_requests"], 0)
        trimming = result["trimming"]
        assert trimming is not None
        self.assertIsNotNone(trimming["viable_volume"])


if __name__ == "__main__":
    unittest.main()
