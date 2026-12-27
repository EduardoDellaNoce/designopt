"""Replay adaptive differential evolution from retained native records."""

import unittest
from typing import Literal
from xml.etree import ElementTree

import numpy as np

from designoptrs import DesignBox, optimize_population, population_stage_data, population_stage_svg
from designoptrs.contracts import (
    DifferentialEvolutionStageRecord,
    FloatArray,
    PopulationStageHistory,
)


def stage_record(control: Literal["jde", "sade"], *, ties: bool = False) -> DifferentialEvolutionStageRecord:
    """Copy the solver's first generation, optionally forcing ties with identical initial designs."""
    def sphere(point: FloatArray) -> float:
        return float(point @ point)

    result = optimize_population(
        "differential-evolution",
        sphere,
        DesignBox([-2.0] * 2, [2.0] * 2),
        initial=np.ones((12, 2)) if ties else None,
        seed=17,
        options={
            "control": control,
            "retain_adaptation": True,
            "population": {"population_size": 12, "max_iterations": 1},
        },
    )
    generation = result["history"][0]
    details = generation["details"]
    assert details is not None and details["kind"] == "differential-evolution"
    return {
        "stage": "differential_evolution",
        "iteration": generation["iteration"],
        "starting_population": details["starting_population"],
        "donor_indices": details["donor_indices"],
        "donor_vectors": details["donors"],
        "trial_vectors": details["trials"],
        "accepted": details["accepted"],
        "strategy_indices": details["strategy_indices"],
        "starting_best_index": details["starting_best_index"],
        "donor_coordinates": details["donor_coordinates"],
        "forced_coordinates": details["forced_coordinates"],
        "adaptation": details["adaptation"],
    }


def history(record: DifferentialEvolutionStageRecord) -> PopulationStageHistory:
    """Supply the retained generation with the design bounds of the run."""
    return {"lower": [-2.0] * 2, "upper": [2.0] * 2, "records": [record]}


class AdaptiveStages(unittest.TestCase):
    """Check trial evidence and incomplete stage inputs."""

    def test_jde_reports_inheritance_only_with_controls(self) -> None:
        """A tied trial cannot pass on its controls, even when it coincides with the target."""
        for ties, outcome in ((False, "kept for the next iteration"), (True, "discarded")):
            record = stage_record("jde", ties=ties)
            title = " ".join(population_stage_data(history(record))["title"])
            self.assertIn("jDE", title)
            self.assertIn(outcome, title)
            self.assertIn("CR =", title)
            record["adaptation"] = None
            self.assertNotIn("jDE", " ".join(population_stage_data(history(record))["title"]))

    def test_sade_needs_only_retained_trial_decisions(self) -> None:
        """Omitting optional controls preserves the rule and removes its numeric parameters."""
        record = stage_record("sade")
        with_controls = population_stage_data(history(record), frame=0)
        self.assertIn("Strategy probability", " ".join(with_controls["title"]))
        del record["adaptation"]
        replay = population_stage_data(history(record))
        title = " ".join(replay["title"])
        self.assertIn("SaDE", title)
        self.assertNotIn("F =", title)
        np.testing.assert_array_equal(
            replay["panels"][1]["highlight"]["step"],
            with_controls["panels"][1]["highlight"]["step"],
        )
        self.assertIn("SaDE", population_stage_svg(history(record)).svg)

    def test_partial_controls_keep_the_frame_geometry(self) -> None:
        """Dropping the controls for one frame must not move any stage panel."""
        first = stage_record("jde")
        second = first.copy()
        second["iteration"] += 1
        del second["adaptation"]
        frames = history(first)
        frames["records"] = [first, second]
        self.assertNotIn("jDE", " ".join(population_stage_data(frames, frame=1)["title"]))

        def geometry(i: int) -> list[tuple[str | None, ...]]:
            """Return the outer frame and each panel rectangle."""
            svg = population_stage_svg(
                frames, frame=i, figure={"column": "single", "width": 320, "height": 320}
            ).svg
            return [tuple(node.get(k) for k in ("x", "y", "width", "height"))
                    for node in ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}svg")]

        self.assertEqual(geometry(0), geometry(1))

    def test_missing_policy_does_not_imply_binomial_crossover(self) -> None:
        """A whole-vector trial can retain every coordinate of the target."""
        record = stage_record("jde")
        del record["adaptation"], record["forced_coordinates"]
        record["donor_coordinates"] = np.zeros_like(record["starting_population"], dtype=bool)
        record["trial_vectors"] = record["starting_population"]
        record["accepted"] = [False] * len(np.asarray(record["starting_population"]))
        self.assertNotIn("at least one", " ".join(population_stage_data(history(record))["notes"]))

    def test_forced_source_survives_an_omitted_mask(self) -> None:
        """Every coordinate needs a recorded source, and the forced one must use the donor."""
        record = stage_record("jde")
        del record["donor_coordinates"]
        population_stage_data(history(record))
        forced = record["forced_coordinates"]
        assert forced is not None and forced[0] is not None
        donors = np.asarray(record["donor_vectors"])
        targets = np.asarray(record["starting_population"])
        original = np.asarray(record["trial_vectors"])
        for j in (forced[0], 1 - forced[0]):
            with self.subTest(coordinate=j):
                trials = original.copy()
                trials[0, j] = targets[0, j] if j == forced[0] else (targets[0, j] + donors[0, j]) / 2
                self.assertNotEqual(trials[0, j], donors[0, j])
                record["trial_vectors"] = trials
                with self.assertRaisesRegex(ValueError, "coordinate sources"):
                    population_stage_data(history(record))

    def test_invalid_replay_evidence_is_rejected(self) -> None:
        """An unknown best row or malformed donor rows cannot support truthful replay."""
        record = stage_record("sade")
        best = record.pop("starting_best_index")
        with self.assertRaisesRegex(ValueError, "starting_best_index"):
            population_stage_data(history(record))
        record["starting_best_index"] = best
        rows = np.asarray(record["donor_indices"]).tolist()
        rows[1].append(rows[2].pop())
        record["donor_indices"] = rows
        with self.assertRaisesRegex(ValueError, "rectangular"):
            population_stage_data(history(record))
