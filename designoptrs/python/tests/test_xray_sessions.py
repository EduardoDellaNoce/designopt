"""Protect captured XRay inputs, native commits, copied evidence, and bounded headless persistence."""

from collections.abc import Mapping
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from designoptrs import (
    DesignBox, DesignEvaluation, XRayDomain, XRayEvaluation, XRayInputSnapshot,
    XRayJobControl, XRaySamplingOutcome, XRaySession, read_xray_diagnostic_archive,
    read_xray_workbook,
)
from designoptrs.contracts import FloatArray, XRayJsonValue, XRaySamplingPolicy


def _domain() -> XRayDomain:
    """Return one small two-variable projection with two-row evaluator batches."""
    return XRayDomain(
        DesignBox([0.0, 0.0], [1.0, 1.0]),
        DesignBox([0.2, 0.2], [0.4, 0.4]), ["p"],
        samples_per_pair=4, batch_size=2,
    )


class _DeclaredEvaluator:
    """Declare one numerical offset while excluding runtime callback counts."""

    def __init__(self, offset: float = 0.0) -> None:
        """Store a finite offset and initialize independent runtime evidence."""
        self.offset = offset
        self.calls = 0
        self.change_during_call = False
        self.input_error: LookupError | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Return the explicit complete offset declaration, or its original observation failure."""
        if self.input_error is not None:
            raise self.input_error
        return {"offset": self.offset}, True

    def __call__(self, samples: FloatArray) -> XRayEvaluation[None]:
        """Return copied raw measures and negative deficits, then mutate only the received sample copy."""
        self.calls += 1
        measures = samples[:, :1].copy() + self.offset
        output: XRayEvaluation[None] = XRayEvaluation(
            DesignEvaluation(-np.ones((samples.shape[0], 1))),
            performance_measure=measures,
        )
        samples[:] = 999.0
        if self.change_during_call:
            self.offset += 1.0
        return output


class _ClonedEvaluator(_DeclaredEvaluator):
    """Provide exact-class configuration clones with independent runtime evidence."""

    def __init__(self, offset: float = 0.0) -> None:
        """Initialize a clone policy and its submission-time mutation switch."""
        super().__init__(offset)
        self.change_after_clone = False
        self.bad_clone = False
        self.clone_error: LookupError | None = None

    def clone_configuration(self) -> "_ClonedEvaluator":
        """Clone the captured offset; optional fixture changes test declaration verification and live commit checks."""
        if self.clone_error is not None:
            raise self.clone_error
        cloned = _ClonedEvaluator(self.offset + (1.0 if self.bad_clone else 0.0))
        if self.change_after_clone:
            self.offset += 1.0
        return cloned


class _WrongCloneEvaluator(_DeclaredEvaluator):
    """Supply a different concrete class to exercise the exact clone-class contract."""

    def clone_configuration(self) -> _DeclaredEvaluator:
        """Return a base-class model, which must fail before numerical evaluation."""
        return _DeclaredEvaluator(self.offset)


class NativeXRaySessionBehavior(unittest.TestCase):
    """Check native session state without claiming unsampled design certification."""

    def test_checked_commit_selection_and_getters_keep_native_owned_evidence(self) -> None:
        """Compute leaves the session empty; commit installs native evidence and selection performs no model work."""
        model = _DeclaredEvaluator(0.25)
        session = XRaySession(_domain(), model)
        candidate = session.compute_projections(seed=17)
        self.assertIsNone(session.projection_result)
        self.assertEqual(model.calls, 2)
        evidence = candidate.evidence
        self.assertEqual(evidence["kind"], "projections")
        assert evidence["kind"] == "projections"
        progress = evidence["progress"]
        assert progress is not None
        self.assertEqual(progress["evaluated_rows"], 4)
        self.assertEqual(evidence["sampling"]["prediction_work"], {"rows": 0, "batches": 0})
        projection = evidence["projections"][0]
        raw = projection["performance_measure"]
        assert raw is not None
        np.testing.assert_allclose(raw, projection["samples"][:, :1] + 0.25)
        session.commit(candidate)
        self.assertTrue(session.projections_current)
        self.assertTrue(session.projections_configuration_status["provenance_verifiable"])
        point = projection["samples"][0].copy()
        selection = session.select_nearest(0, float(point[0]), float(point[1]))
        self.assertIsNone(selection["physical_measure"])
        np.testing.assert_array_equal(selection["values"], point)
        selection["values"][:] = -100.0
        projection["samples"][:] = -200.0
        assert session.selected is not None
        np.testing.assert_array_equal(session.selected["values"], point)
        retained = session.projection_result
        assert retained is not None
        retained_evidence = retained.evidence
        assert retained_evidence["kind"] == "projections"
        np.testing.assert_array_equal(retained_evidence["projections"][0]["samples"][0], point)
        self.assertEqual(model.calls, 2)
        with self.assertRaises(TypeError):
            session.commit(evidence)  # type: ignore[arg-type]

    def test_relabel_after_an_activation_edit_keeps_samples_and_calls_no_model(self) -> None:
        """An activation edit relabels the committed samples without a model call; a bound edit is refused."""
        model = _DeclaredEvaluator(0.25)
        session = XRaySession(_domain(), model)
        first = session.compute_projections(seed=17)
        session.commit(first)
        calls = model.calls
        config = json.loads(session.domain.configuration_json)
        config["quantities"][0]["active"] = False
        session.replace_configuration_json(json.dumps(config))
        self.assertFalse(session.projections_current)
        candidate = session.relabel_projections()
        self.assertEqual(model.calls, calls)
        evidence = candidate.evidence
        first_evidence = first.evidence
        assert evidence["kind"] == "projections" and first_evidence["kind"] == "projections"
        relabel = evidence["relabel"]
        assert relabel is not None
        self.assertEqual(relabel["scope"], "labels")
        self.assertEqual(evidence["evaluation_batches"], first_evidence["evaluation_batches"])
        np.testing.assert_array_equal(
            evidence["projections"][0]["samples"], first_evidence["projections"][0]["samples"])
        np.testing.assert_array_equal(evidence["projections"][0]["performance_active"], [False])
        session.commit(candidate)
        self.assertTrue(session.projections_current)
        config["variables"][0]["box_upper"] = 0.3
        session.replace_configuration_json(json.dumps(config))
        with self.assertRaises(ValueError):
            session.relabel_projections(scope="labels-and-limits")
        self.assertEqual(model.calls, calls)

    def test_shared_mutation_stops_compute_and_original_input_errors_survive(self) -> None:
        """Shared numerical changes invalidate native computation; input observer failures retain their Python identity."""
        model = _DeclaredEvaluator()
        session = XRaySession(_domain(), model)
        model.change_during_call = True
        with self.assertRaises(RuntimeError):
            session.compute_projections()
        self.assertEqual(model.calls, 1)
        self.assertIsNone(session.projection_result)
        sentinel = LookupError("live input observer failed")
        model.input_error = sentinel
        try:
            session.compute_projections()
        except LookupError as error:
            self.assertIs(error, sentinel)
            self.assertIsNotNone(error.__traceback__)
        else:
            self.fail("the live input observer failure did not propagate")

    def test_configuration_clone_uses_captured_inputs_and_live_commit_rejects_changed_source(self) -> None:
        """Submission clones compute the frozen offset while the original session still detects later source changes."""
        model = _ClonedEvaluator(0.25)
        model.change_after_clone = True
        session = XRaySession(_domain(), model)
        candidate = session.compute_projections(seed=3)
        evidence = candidate.evidence
        assert evidence["kind"] == "projections"
        projection = evidence["projections"][0]
        raw = projection["performance_measure"]
        assert raw is not None
        np.testing.assert_allclose(raw, projection["samples"][:, :1] + 0.25)
        self.assertEqual(model.calls, 0)
        self.assertEqual(model.offset, 1.25)
        with self.assertRaises(RuntimeError):
            session.commit(candidate)
        self.assertIsNone(session.projection_result)

    def test_invalid_clone_and_original_clone_failure_do_no_model_work(self) -> None:
        """A mismatched declaration fails before evaluation; a clone exception keeps its original traceback and identity."""
        model = _ClonedEvaluator()
        session = XRaySession(_domain(), model)
        model.bad_clone = True
        with self.assertRaises(ValueError):
            session.compute_projections()
        wrong_class = _WrongCloneEvaluator()
        with self.assertRaises(TypeError):
            XRaySession(_domain(), wrong_class).compute_projections()
        self.assertEqual(wrong_class.calls, 0)
        model.bad_clone = False
        sentinel = LookupError("configuration clone failed")
        model.clone_error = sentinel
        try:
            session.compute_projections()
        except LookupError as error:
            self.assertIs(error, sentinel)
            self.assertIsNotNone(error.__traceback__)
        else:
            self.fail("the configuration clone failure did not propagate")
        self.assertEqual(model.calls, 0)

    def test_custom_sampler_keeps_unknown_work_and_native_bounds_guard_precedes_evaluation(self) -> None:
        """Checked custom samples retain None predictor work; an out-of-box return never reaches the evaluator."""
        model = _DeclaredEvaluator()

        def midpoint(bounds: DesignBox, count: int, seed: int,
                     policy: XRaySamplingPolicy, control: XRayJobControl) -> XRaySamplingOutcome:
            """Return owned midpoint rows with explicitly unobserved predictor work."""
            self.assertIsInstance(seed, int)
            self.assertEqual(policy["id"], "test.midpoint")
            control.check()
            samples = np.tile((bounds.lower + bounds.upper) / 2.0, (count, 1))
            return XRaySamplingOutcome(samples)

        session = XRaySession(_domain(), model, sampler=midpoint)
        session.set_sampling("test.midpoint")
        candidate = session.compute_projections()
        evidence = candidate.evidence
        assert evidence["kind"] == "projections"
        self.assertIsNone(evidence["sampling"]["prediction_work"])
        self.assertEqual(evidence["sampling"]["returned_rows"], 4)
        self.assertEqual(model.calls, 2)

        def outside(bounds: DesignBox, count: int, seed: int,
                    policy: XRaySamplingPolicy, control: XRayJobControl) -> XRaySamplingOutcome:
            """Return the right shape outside the native mixed box to test admission before model calls."""
            return XRaySamplingOutcome(np.tile(bounds.upper + 1.0, (count, 1)))

        session.bind_sampler(outside)
        with self.assertRaises(ValueError):
            session.compute_projections()
        self.assertEqual(model.calls, 2)
        sentinel = LookupError("custom sampler failed")

        def failed(bounds: DesignBox, count: int, seed: int,
                   policy: XRaySamplingPolicy, control: XRayJobControl) -> XRaySamplingOutcome:
            """Raise one original sampler exception instead of returning numerical evidence."""
            raise sentinel

        session.bind_sampler(failed)
        try:
            session.compute_projections()
        except LookupError as error:
            self.assertIs(error, sentinel)
            self.assertIsNotNone(error.__traceback__)
        else:
            self.fail("the custom sampler failure did not propagate")
        self.assertEqual(model.calls, 2)

    def test_native_persistence_export_and_workbook_keep_missing_and_historical_evidence_truthful(self) -> None:
        """Portable sessions contain data only; current exports reject later numerical changes and refuse overwrite."""
        model = _DeclaredEvaluator()
        session = XRaySession(_domain(), model)
        session.commit(session.compute_projections())
        portable = session.session_json()
        restored = XRaySession.from_session_json(portable)
        self.assertTrue(restored.projections_current)
        self.assertFalse(restored.projections_configuration_status["provenance_verifiable"])
        self.assertIn(b"performance_deficit:p", restored.results_csv())
        self.assertIn("<svg", restored.projection_svg(0, width=360, height=240).svg)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            session_path = folder / "session.json"
            session.export_session(session_path)
            before = session_path.read_bytes()
            with self.assertRaises(OSError):
                session.export_session(session_path)
            self.assertEqual(session_path.read_bytes(), before)
            self.assertTrue(XRaySession.read_session(session_path).projections_current)
            files = session.export_bundle(folder / "bundle")
            self.assertEqual(len(files), 3)
            self.assertTrue(all(path.is_file() for path in files))
            workbook = folder / "study.xlsx"
            session.write_workbook(workbook)
            domain = read_xray_workbook(workbook, "python-callback", "1")
            self.assertEqual(domain.work_plan["sample_count"], 4)
        model.offset = 2.0
        self.assertFalse(session.projections_current)
        self.assertTrue(session.projections_configuration_status["results_are_stale"])
        self.assertIsNotNone(session.projection_result)
        with self.assertRaises(RuntimeError):
            session.results_csv()

    def test_optimization_and_diagnostic_archive_retain_only_actual_native_arrays(self) -> None:
        """Native SSO reports observed work; portable restoration omits detailed arrays instead of fabricating them."""
        model = _DeclaredEvaluator()
        session = XRaySession(_domain(), model)
        session.set_optimization_options({
            "number_samples": 6, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 1, "retain_history": True,
            "save_evaluated_samples": True, "save_evaluation": True,
            "save_labels": False,
        })
        candidate = session.compute_optimization(seed=17)
        self.assertEqual(candidate.kind, "optimization")
        evidence = candidate.evidence
        assert evidence["kind"] == "optimization"
        progress = evidence["progress"]
        assert progress is not None
        self.assertEqual(evidence["evaluation_batches"], model.calls)
        self.assertEqual(evidence["evaluated_rows"], progress["evaluated_rows"])
        self.assertIsNotNone(evidence["diagnostics"])
        session.commit(candidate)
        self.assertTrue(session.optimization_current)
        archive = session.diagnostic_archive()
        self.assertIn("candidate_box_lower", archive.arrays)
        self.assertFalse(archive.metadata["executable_model_included"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostics.zip"
            session.export_diagnostics(path)
            restored_archive = read_xray_diagnostic_archive(path)
            np.testing.assert_array_equal(archive.arrays["candidate_box_lower"],
                                          restored_archive.arrays["candidate_box_lower"])
        restored = XRaySession.from_session_json(session.session_json())
        result = restored.optimization_result
        assert result is not None
        restored_evidence = result.evidence
        assert restored_evidence["kind"] == "optimization"
        self.assertIsNone(restored_evidence["diagnostics"])
        with self.assertRaises(ValueError):
            restored.diagnostic_archive()

    def test_strict_controls_cancel_preflight_and_input_copies_do_no_model_work(self) -> None:
        """Strict scalar controls reject coercions and cancelled native controls stop before evaluation."""
        model = _DeclaredEvaluator()
        session = XRaySession(_domain(), model)
        with self.assertRaises(TypeError):
            session.compute_projections(seed=True)
        with self.assertRaises(TypeError):
            XRayJobControl(1.0 + 0.0j)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            XRaySamplingOutcome([[0.5, 0.5]], prediction_work={"rows": True, "batches": 1})
        with self.assertRaises(TypeError):
            XRayInputSnapshot("1", {"offset": 0.0}, complete=1)  # type: ignore[arg-type]
        inputs: dict[str, list[XRayJsonValue]] = {"offset": [0.25]}
        snapshot = XRayInputSnapshot("1", inputs, complete=True)
        inputs["offset"][0] = 99.0
        self.assertEqual(snapshot.inputs, {"offset": [0.25]})
        control = XRayJobControl(1.0)
        control.cancel()
        with self.assertRaises(RuntimeError):
            session.compute_projections(control=control)
        self.assertEqual(model.calls, 0)


if __name__ == "__main__":
    unittest.main()
