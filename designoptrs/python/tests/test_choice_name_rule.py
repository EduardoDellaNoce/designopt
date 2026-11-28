"""Protect the choice-name rule of the binding: ASCII letter case and `_` against `-` do not count."""

from __future__ import annotations

import json
import unittest

import numpy as np

from designoptrs import DesignBox, Surrogate, XRayDomain, pairwise_distances, score_deficits


class ChoiceNameRuleBehavior(unittest.TestCase):
    """Choice arguments match their canonical names under one rule, as in DesignOptPy."""

    def test_case_and_separator_variants_select_the_canonical_choice(self) -> None:
        """`SqEuclidean` and `Worst_Case` select `sqeuclidean` and `worst-case`; a near miss fails.

        The squared Euclidean distance of `(0, 0)` and `(3, 4)` is 25 for both spellings. The deficit
        row `[0.5, 2.0]` is bad, and its worst-case score is the largest deficit, 2. A name with a space
        keeps the space under the rule, so it names no metric.

        Regression: the binding compared choice names exactly and rejected spellings that DesignOptPy
        accepted.
        """
        first = np.array([[0.0, 0.0]])
        second = np.array([[3.0, 4.0]])
        canonical = pairwise_distances(first, second, metric="sqeuclidean")
        variant = pairwise_distances(first, second, metric="SqEuclidean")  # type: ignore[arg-type]
        np.testing.assert_array_equal(variant, canonical)
        np.testing.assert_array_equal(canonical, np.array([[25.0]]))
        labels, scores = score_deficits(
            np.array([[0.5, 2.0]]), bad_policy="Worst_Case"  # type: ignore[arg-type]
        )
        self.assertEqual(labels.tolist(), [False])
        self.assertEqual(scores.tolist(), [2.0])
        with self.assertRaises(ValueError):
            pairwise_distances(first, second, metric="sq euclidean")  # type: ignore[arg-type]

    def test_gaussian_selector_variants_select_the_canonical_setting(self) -> None:
        """`LENGTH-SCALE` selects `length_scale` for `optimize_hyperparameters`; a near miss lists the names.

        Two Gaussian processes fit the same five points, one with each spelling, so their predictions are
        equal. The name with a space matches no setting, and the error lists every canonical name.

        Regression: the binding compared the hyperparameter selectors exactly and rejected `LENGTH-SCALE`,
        which DesignOptPy accepts.
        """
        designs = np.linspace(0.0, 1.0, 5)[:, None]
        responses = np.sin(3.0 * designs)
        means = []
        for selector in ("length_scale", "LENGTH-SCALE"):
            model = Surrogate("gaussian-process", options={  # type: ignore[arg-type]
                "kernel_candidates": None, "basis_candidates": None, "optimize_hyperparameters": selector})
            model.fit(designs, responses)
            means.append(model.predict([[0.3], [0.7]]).mean)
        np.testing.assert_array_equal(means[1], means[0])
        with self.assertRaisesRegex(
            ValueError, "optimize_hyperparameters must be one of 'all', 'auto', 'none', 'off', 'length_scale', "
            "'signal', 'noise', 'shape'; got 'length scale'"):
            Surrogate("gaussian-process", options={"optimize_hyperparameters": "length scale"})  # type: ignore[arg-type]

    def test_xray_configuration_json_reads_choice_values_under_the_rule(self) -> None:
        """A configuration with `"MATRIX"` and `"omega1"` loads as `matrix` and `Omega1`; writing is canonical.

        The fixture is the configuration of a small domain with its choice values respelled. Field names stay
        exact, and an unknown value fails with the canonical names.

        Regression: the X-Ray configuration reader compared the choice values exactly, so `"MATRIX"` failed.
        """
        domain = XRayDomain(DesignBox([0.0, 0.0], [1.0, 1.0]), DesignBox([0.2, 0.2], [0.4, 0.4]), ["performance"],
                            samples_per_pair=4)
        configuration = json.loads(domain.configuration_json)
        configuration["projection_view"] = "MATRIX"
        configuration["requirement_space"] = "omega1"
        loaded = json.loads(XRayDomain.from_json(json.dumps(configuration)).configuration_json)
        self.assertEqual(loaded["projection_view"], "matrix")
        self.assertEqual(loaded["requirement_space"], "Omega1")
        configuration["projection_view"] = "matrices"
        with self.assertRaisesRegex(ValueError, "expected one of 'normal', 'matrix'"):
            XRayDomain.from_json(json.dumps(configuration))


if __name__ == "__main__":
    unittest.main()
