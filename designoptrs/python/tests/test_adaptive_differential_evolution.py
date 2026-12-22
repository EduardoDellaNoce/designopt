"""Check adaptive differential evolution evidence through the native Python interface."""

import unittest

import numpy as np

from designoptrs import DesignBox, optimize_population, optimize_population_domain
from designoptrs.contracts import FloatArray


def sphere(x: FloatArray) -> float:
    """Return a finite scalar objective on the test box."""
    return float(x @ x)


class AdaptiveDifferentialEvolution(unittest.TestCase):
    """Check trial controls and their optional retention."""

    def test_adaptive_trials_require_binomial_crossover(self) -> None:
        """A whole-vector request cannot silently override the chosen adaptive strategy."""
        with self.assertRaisesRegex(ValueError, "binomial"):
            optimize_population(
                "differential-evolution",
                sphere,
                DesignBox([-2.0], [2.0]),
                options={"control": "jde", "crossover": "whole-vector"},
            )

    def test_jde_keeps_only_accepted_trial_controls(self) -> None:
        """Rejected trials leave both parameters at their specified initial values."""
        result = optimize_population(
            "differential-evolution",
            sphere,
            DesignBox([-2.0] * 2, [2.0] * 2),
            seed=17,
            options={
                "population": {"population_size": 16, "max_iterations": 1},
                "control": "jde",
                "mutation_factor": 1.4,
                "crossover_probability": 0.1,
                "retain_adaptation": True,
            },
        )
        details = result["history"][0]["details"]
        assert details is not None and details["kind"] == "differential-evolution"
        controls = details["adaptation"]
        assert controls is not None
        self.assertIsNone(details["strategy_indices"])
        np.testing.assert_array_equal(
            controls["member_mutation_factors"],
            np.where(details["accepted"], controls["mutation_factors"], 1.4),
        )
        np.testing.assert_array_equal(
            controls["member_crossover_probabilities"],
            np.where(details["accepted"], controls["crossover_probabilities"], 0.1),
        )

    def test_sade_keeps_strategy_decisions_without_diagnostics(self) -> None:
        """Optional learning history must leave the mixed-domain trials unchanged."""
        for retain in (True, False):
            result = optimize_population_domain(
                "differential-evolution",
                sphere,
                DesignBox([-2.0] * 2, [2.0] * 2),
                integer_variables=[0],
                seed=31,
                options={
                    "population": {"population_size": 8, "max_iterations": 2},
                    "control": "sade",
                    "learning_period": 1,
                    "retain_adaptation": retain,
                },
            )
            details = result["history"][0]["details"]
            assert details is not None and details["kind"] == "differential-evolution"
            strategies = details["strategy_indices"]
            assert strategies is not None
            self.assertEqual(sorted(strategies), [0, 0, 1, 1, 2, 2, 3, 3])
            self.assertEqual(np.shape(details["donor_indices"]), (8, 5))
            self.assertIsNotNone(details["starting_best_index"])
            controls = details["adaptation"]
            if retain:
                assert controls is not None
                self.assertEqual(controls["strategy_probabilities"], [0.25] * 4)
                np.testing.assert_array_equal(
                    np.isnan(controls["crossover_probabilities"]), np.asarray(strategies) == 3
                )
                point = result["point"]
            else:
                self.assertIsNone(controls)
                np.testing.assert_array_equal(result["point"], point)
