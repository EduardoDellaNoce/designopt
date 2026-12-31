# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the surrogate benchmark study, its holdout error records, and its figures."""

from __future__ import annotations

import json
import pickle
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d

from designoptpy.point.benchmarks import BenchmarkDefinition
from designoptpy.surrogate import (
    ClassificationPrediction,
    LearningStopReason,
    Prediction,
    classify_designs,
)
from examples.research_studies._benchmark_streams import RngStreamIdentity, rng_stream_identity
from examples.research_studies._benchmarking_surrogate_figures import (
    plot_benchmarking_surrogate,
    plot_surrogate_snapshot,
)
from examples.research_studies.benchmarking_surrogate import (
    SURROGATE_METHODS,
    SurrogateBenchmarkRecord,
    SurrogateMethodRecord,
    SurrogateStudyOptions,
    SurrogateStudyResult,
    holdout_classification_errors,
    load_surrogate_record,
    run_surrogate_sweep,
)

# Load scikit-learn before the shared study or an individually selected SVM fit runs.
pytestmark = pytest.mark.usefixtures("load_svm")

_SMALL = SurrogateStudyOptions(
    benchmark_keys=("Booth",),
    number_initial_samples=4,
    additional_sample_budget=2,
    checkpoint_stride=1,
    number_holdout_samples=40,
    fast_model_fitting=True,
    svm_search_workers=4,
    candidate_sample_size=10,
    number_acquisition_starts=2,
    acquisition_max_iterations=50,
)


def _booth(designs: np.ndarray) -> np.ndarray:
    """Return the Booth function of each design row."""
    x1, x2 = designs[:, 0], designs[:, 1]
    return (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2


@pytest.fixture(scope="module")
def small_study(tmp_path_factory: pytest.TempPathFactory) -> SurrogateStudyResult:
    """Save the study summaries once. The two-method fixture checks snapshot exports."""
    folder = tmp_path_factory.mktemp("surrogate-study")
    return run_surrogate_sweep(
        replace(_SMALL, case_figures=False),
        results_folder=folder,
        show_figures=False,
        keep_figures=False,
    )


@pytest.mark.parametrize(
    ("random_seed", "key", "run", "purpose", "expected"),
    [
        # The hash updates seed = (31 * seed + ord(c)) % 2**32 per character of
        # f"{len(key)}:{key}:{run}:{len(purpose)}:{purpose}". Rows two and three split the same
        # characters in two ways; the lengths make the seeds differ.
        (0, "a", 1, "b", 1528860142),
        (0, "ab", 1, "c", 1343528512),
        (0, "a", 1, "bc", 150054036),
        (13, "Booth", 1, "holdout", 3924246221),
        (13, "Booth", 1, "initialization", 2502547128),
        (13, "Booth", 2, "holdout", 2127294862),
    ],
)
def test_stream_seed_follows_the_documented_hash(
    random_seed: int, key: str, run: int, purpose: str, expected: int
) -> None:
    """Each resolved seed equals the documented hash of its benchmark, run, and purpose."""
    generator, identity = rng_stream_identity(random_seed, key, run, purpose)
    assert identity.seed == expected
    assert (identity.benchmark_key, identity.run, identity.purpose) == (key, run, purpose)
    assert generator.random() == np.random.default_rng(expected).random()
    with pytest.raises(ValueError, match="random_seed"):
        rng_stream_identity(2**32, key, run, purpose)
    with pytest.raises(ValueError, match="run"):
        rng_stream_identity(random_seed, key, 0, purpose)


def test_methods_count_only_new_reference_designs(small_study: SurrogateStudyResult) -> None:
    """Every method adds two new designs to the four shared ones and keeps three models."""
    (record,) = small_study.records
    assert record.initialization_evaluations == 4
    assert tuple(method.name for method in record.methods) == SURROGATE_METHODS
    for method in record.methods:
        # The budget 2 with stride 1 gives the checkpoints 4 + {0, 1, 2}.
        np.testing.assert_array_equal(method.sample_counts, [4, 5, 6])
        np.testing.assert_array_equal(method.number_evaluations, [0, 1, 2])
        assert method.stop_reason == "evaluation-budget"
        assert method.design_samples.shape == (6, 2)
        for model in method.models:
            # Every retained model must pickle, so a record can travel to another process.
            assert pickle.loads(pickle.dumps(model)) is not None
    random_method = record.methods[0]
    assert np.all(np.abs(random_method.design_samples) <= 10)
    np.testing.assert_allclose(
        random_method.measures[:, 0], _booth(random_method.design_samples), atol=1e-10
    )
    svm = record.methods[-1]
    assert svm.models[0].design_samples.shape[0] == 4
    last = svm.models[-1]
    assert last.design_samples.shape[0] == 6
    np.testing.assert_array_equal(last.labels, _booth(last.design_samples) <= 100)


def test_holdout_labels_follow_the_booth_limit(small_study: SurrogateStudyResult) -> None:
    """The holdout labels are the Booth limit ``f <= 100`` of each holdout design."""
    (record,) = small_study.records
    np.testing.assert_array_equal(record.holdout_labels, _booth(record.holdout_samples) <= 100)


def test_stream_identities_ignore_benchmark_order_and_selection(
    small_study: SurrogateStudyResult,
) -> None:
    """Booth run 1 keeps its streams when another benchmark comes first and two runs are made."""
    options = replace(
        _SMALL,
        benchmark_keys=("Sphere-2", "Booth"),
        number_runs=2,
        methods=("random",),
        create_figures=False,
    )
    result = run_surrogate_sweep(options, results_folder=None, show_figures=False)
    assert [record.benchmark_key for record in result.records] == [
        "Sphere-2",
        "Sphere-2",
        "Booth",
        "Booth",
    ]
    (alone,) = small_study.records
    first, second = result.records[2:]
    # Each seed hashes the key, the run, and the purpose; the selection order does not enter it.
    assert first.initialization_stream == alone.initialization_stream
    assert first.holdout_stream == alone.holdout_stream
    np.testing.assert_array_equal(first.holdout_samples, alone.holdout_samples)
    assert first.methods[0].stream == alone.methods[0].stream
    assert second.holdout_stream.seed != first.holdout_stream.seed
    assert alone.holdout_stream.seed != alone.initialization_stream.seed
    assert len({method.stream.seed for method in alone.methods}) == 4


def test_fast_fitting_trains_the_svm_without_a_search(small_study: SurrogateStudyResult) -> None:
    """Fast fitting runs no SVM search and reports one worker, whatever the option requests."""
    assert small_study.options.svm_search_workers == 4
    svm = small_study.records[0].methods[-1]
    # The policy records what ran, not what was requested.
    assert svm.training_policies["search_workers"] == 1
    assert svm.training_policies["hyperparameter_trials"] is None


def test_checkpoint_stride_keeps_the_first_model_at_each_checkpoint() -> None:
    """A stride of two keeps the models at 4, 6, and 7 training designs."""
    options = replace(
        _SMALL,
        additional_sample_budget=3,
        checkpoint_stride=2,
        methods=("random", "svm"),
        create_figures=False,
    )
    result = run_surrogate_sweep(options, results_folder=None, show_figures=False)
    for method in result.records[0].methods:
        # The budget 3 and the stride 2 give the checkpoints 4 + {0, 2, 3}; the model at 5 is
        # dropped.
        np.testing.assert_array_equal(method.sample_counts, [4, 6, 7])


def test_unknown_key_or_output_index_fails_before_the_run_folder(tmp_path: Path) -> None:
    """An unknown key or an output index past the outputs fails when the options are built."""
    with pytest.raises(KeyError, match="NoSuchCase"):
        SurrogateStudyOptions(benchmark_keys=("NoSuchCase",))
    # Booth has one output, so the zero-based index 1 names no output.
    with pytest.raises(ValueError, match="Booth"):
        SurrogateStudyOptions(benchmark_keys=("Booth",), output_index=1)
    assert not any(tmp_path.iterdir())


def _without_timings(text: str) -> list[str]:
    """Return printed lines with every wall-clock time replaced by ``#``."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"(trained in|validated in|Elapsed time:) [0-9.]+", r"\1 #", line)
        if re.match(r"^  (random|bayesian|top-down|svm)\s+\d+\s+\d+\s", line):
            line = re.sub(r"\s+[0-9.]+$", " #", line)
        lines.append(line)
    return lines


def test_executor_gives_the_serial_records(capsys: pytest.CaptureFixture[str]) -> None:
    """A process pool gives the serial records and prints the same progress lines in order."""
    options = replace(
        _SMALL, benchmark_keys=("Booth", "Branin"), methods=("random", "svm"), create_figures=False
    )
    # Each unit builds its generators from its stream identities and the fast fits are
    # deterministic, so the process cannot change a record. Wall-clock times differ, so they are
    # masked.
    serial = run_surrogate_sweep(options, results_folder=None, show_figures=False)
    serial_lines = _without_timings(capsys.readouterr().out)
    with ProcessPoolExecutor(max_workers=2) as pool:
        pooled = run_surrogate_sweep(
            options, executor=pool, results_folder=None, show_figures=False
        )
    pooled_lines = _without_timings(capsys.readouterr().out)
    assert pooled_lines == serial_lines
    assert len(pooled.records) == len(serial.records) == 2
    for first, second in zip(serial.records, pooled.records, strict=True):
        np.testing.assert_array_equal(first.holdout_samples, second.holdout_samples)
        for one, other in zip(first.methods, second.methods, strict=True):
            np.testing.assert_array_equal(one.sample_counts, other.sample_counts)
            np.testing.assert_array_equal(one.error_rates, other.error_rates)
            np.testing.assert_array_equal(one.false_positives, other.false_positives)
            np.testing.assert_array_equal(one.false_negatives, other.false_negatives)


def test_shape_only_benchmark_trains_no_method() -> None:
    """Levy-2 accepts every design, so the study records it as shape-only and trains nothing."""
    options = replace(_SMALL, benchmark_keys=("Levy-2",), create_figures=False)
    result = run_surrogate_sweep(options, results_folder=None, show_figures=False)
    (record,) = result.records
    assert record.status == "shape-only"
    assert record.methods == ()
    assert record.holdout_samples.shape == (0, 2)
    assert record.holdout_good_count is None


def test_multi_output_labels_use_every_requirement() -> None:
    """The Trid plus Zakharov labels need both outputs within their limits."""
    options = replace(
        _SMALL,
        benchmark_keys=("TridZakharov",),
        methods=("random",),
        output_index=1,
        create_figures=False,
    )
    result = run_surrogate_sweep(options, results_folder=None, show_figures=False)
    (record,) = result.records
    measures = record.holdout_measures
    # The limits are Trid >= 10 and Zakharov <= 100; output_index=1 changes only the figures.
    np.testing.assert_array_equal(
        record.holdout_labels, (measures[:, 0] >= 10) & (measures[:, 1] <= 100)
    )
    assert record.status == "complete"


class _MeanModel:
    """Stub Gaussian-process model that predicts fixed means, one row per holdout design."""

    def __init__(self, mean: list[list[float]]) -> None:
        """Keep the fixed means."""
        self._mean = mean

    def predict(self, _designs: np.ndarray) -> Prediction:
        """Return the fixed means without deviations."""
        return Prediction(mean=np.asarray(self._mean, dtype=float))


class _LabelModel:
    """Stub classifier that predicts fixed labels, one per holdout design."""

    def __init__(self, labels: list[bool]) -> None:
        """Keep the fixed labels."""
        self._labels = labels

    def predict(self, _designs: np.ndarray) -> ClassificationPrediction:
        """Return the fixed labels with zero decision scores."""
        return ClassificationPrediction(
            labels=self._labels, decision_score=np.zeros(len(self._labels))
        )


def test_holdout_errors_count_each_error_type_against_its_class() -> None:
    """Each error rate divides by its own class, and an absent class gives NaN, not zero."""
    errors = holdout_classification_errors(
        # Case 1: means 150 and 50 against the upper limit 100 reject the good design and accept the
        # bad one.
        _MeanModel([[150.0], [50.0]]),
        "gaussian-process",
        np.zeros((2, 1)),
        np.array([True, False]),
        -np.inf,
        100.0,
    )
    np.testing.assert_array_equal(errors.false_positives, [False, True])
    np.testing.assert_array_equal(errors.false_negatives, [True, False])
    assert (errors.error_rate, errors.false_positive_rate, errors.false_negative_rate) == (1, 1, 1)
    errors = holdout_classification_errors(
        # Case 2: one false positive of one bad design and one false negative of three good ones.
        _LabelModel([True, False, True, True]),
        "svm",
        np.zeros((4, 1)),
        np.array([True, True, True, False]),
        -np.inf,
        np.inf,
    )
    np.testing.assert_array_equal(errors.false_positives, [False, False, False, True])
    np.testing.assert_array_equal(errors.false_negatives, [False, True, False, False])
    assert errors.error_rate == pytest.approx(0.5)
    assert errors.false_positive_rate == pytest.approx(1.0)
    assert errors.false_negative_rate == pytest.approx(1 / 3)
    # Case 3: no bad design, so the false-positive rate is NaN; an absent class is no evidence of
    # zero error.
    errors = holdout_classification_errors(
        _LabelModel([True, False]), "svm", np.zeros((2, 1)), np.array([True, True]), -np.inf, np.inf
    )
    assert errors.error_rate == pytest.approx(0.5)
    assert np.isnan(errors.false_positive_rate)
    assert errors.false_negative_rate == pytest.approx(0.5)


def test_holdout_errors_reject_misaligned_labels_and_unknown_model_types() -> None:
    """One label for two holdout rows, or a misspelled model type, raises ``ValueError``."""
    with pytest.raises(ValueError, match="holdout_labels"):
        holdout_classification_errors(
            _LabelModel([True, True]), "svm", np.zeros((2, 1)), np.array([True]), -np.inf, np.inf
        )
    with pytest.raises(ValueError, match="model_type"):
        holdout_classification_errors(
            _LabelModel([True, True]),
            "smv",  # type: ignore[arg-type]
            np.zeros((2, 1)),
            np.array([True, True]),
            -np.inf,
            np.inf,
        )


def test_error_masks_follow_model_predictions_and_holdout_labels(
    small_study: SurrogateStudyResult,
) -> None:
    """Each mask column and error rate follows from the predictions of its retained model."""
    (record,) = small_study.records
    labels = record.holdout_labels
    for method in record.methods:
        assert method.false_positives.shape == (40, len(method.models))
        for index, model in enumerate(method.models):
            if method.model_type == "svm":
                predicted = np.asarray(model.predict(record.holdout_samples).labels)
            else:
                predicted = classify_designs(
                    model.predict(record.holdout_samples).mean, -np.inf, 100
                )
            np.testing.assert_array_equal(method.false_positives[:, index], predicted & ~labels)
            np.testing.assert_array_equal(method.false_negatives[:, index], ~predicted & labels)
            assert method.error_rates[index] == pytest.approx(
                np.mean(predicted != labels), abs=1e-12
            )


def test_results_folder_holds_the_run_record(small_study: SurrogateStudyResult) -> None:
    """The run folder holds the console log, readable records, the study file, and the figures."""
    folder = small_study.run_folder
    assert folder is not None
    assert "Benchmark Booth, run 1/1:" in (folder / "Console Output.txt").read_text(
        encoding="utf-8"
    )
    document = json.loads((folder / "Booth-run-1.json").read_text(encoding="utf-8"))
    assert document["status"] == "complete"
    assert [method["name"] for method in document["methods"]] == list(SURROGATE_METHODS)
    study = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    assert study["records"] == ["Booth-run-1.json"]
    loaded = load_surrogate_record(folder / "Booth-run-1.json")
    (record,) = small_study.records
    np.testing.assert_array_equal(loaded.holdout_labels, record.holdout_labels)
    for saved, kept in zip(loaded.methods, record.methods, strict=True):
        assert saved.models == ()
        np.testing.assert_array_equal(saved.sample_counts, kept.sample_counts)
        np.testing.assert_array_equal(saved.false_positives, kept.false_positives)
        np.testing.assert_array_equal(saved.false_negatives, kept.false_negatives)
        np.testing.assert_array_equal(saved.error_rates, kept.error_rates)
    for name in ("Booth-run-1.png", "Booth-run-1-results.png"):
        assert (folder / name).is_file()
    assert not any(folder.glob("Booth-run-1-*-n*.png"))


# Figure fixtures. The figures never read the models, so the records hold stub objects.


def _line_response(designs: np.ndarray) -> np.ndarray:
    """Return the two outputs ``[x, 10 + x**2]`` of the first design coordinate."""
    x = designs[:, 0]
    return np.column_stack((x, 10 + x**2))


def _plane_response(designs: np.ndarray) -> np.ndarray:
    """Return the sum ``x1 + x2`` of each design."""
    return designs[:, 0] + designs[:, 1]


def _stream(purpose: str) -> RngStreamIdentity:
    """Return a stream identity of the fixture benchmark with the seed 0."""
    return RngStreamIdentity(benchmark_key="fixture", run=1, purpose=purpose, seed=0)


def _method(
    name: str,
    counts: list[int],
    rates: list[float],
    false_positives: list[list[bool]],
    false_negatives: list[list[bool]],
    designs: np.ndarray,
    measures: np.ndarray,
    labels: np.ndarray,
) -> SurrogateMethodRecord:
    """Return a figure-fixture method record with stub models and zero timings."""
    positives = np.array(false_positives, dtype=bool)
    negatives = np.array(false_negatives, dtype=bool)
    bad = max(int(np.count_nonzero(~labels)), 1)
    good = max(int(np.count_nonzero(labels)), 1)
    return SurrogateMethodRecord(
        name=name,  # type: ignore[arg-type]
        model_type="gaussian-process",
        stream=_stream(name),
        models=tuple(object() for _ in counts),  # type: ignore[misc]
        sample_counts=np.array(counts),
        number_evaluations=np.array(counts) - counts[0],
        checkpoint_budgets=np.array(counts),
        training_seconds=0.0,
        validation_seconds=0.0,
        stop_reason=LearningStopReason.EVALUATION_BUDGET,
        design_samples=designs,
        measures=measures,
        error_rates=np.array(rates),
        false_positives=positives,
        false_negatives=negatives,
        false_positive_rates=positives.sum(axis=0) / bad,
        false_negative_rates=negatives.sum(axis=0) / good,
        training_policies={},
    )


def _record(
    benchmark: BenchmarkDefinition, holdout: np.ndarray, methods: tuple[SurrogateMethodRecord, ...]
) -> SurrogateBenchmarkRecord:
    """Return a ``complete`` figure-fixture record with labels from the fixture limits."""
    measures = np.asarray(benchmark.function(holdout), dtype=float).reshape(len(holdout), -1)
    return SurrogateBenchmarkRecord(
        benchmark=benchmark,
        benchmark_key="fixture",
        run=1,
        status="complete",
        initialization_stream=_stream("initialization"),
        holdout_stream=_stream("holdout"),
        initialization_evaluations=2,
        holdout_evaluations=len(holdout),
        holdout_samples=holdout,
        holdout_measures=measures,
        holdout_labels=classify_designs(
            measures, benchmark.desired_output_lower_limit, benchmark.desired_output_upper_limit
        ),
        methods=methods,
    )


def _line_record(width: int = 1, *, second_method: bool = False) -> SurrogateBenchmarkRecord:
    """Return the one-coordinate fixture record, optionally widened or with a second method."""
    benchmark = BenchmarkDefinition(
        display_name="fixture",
        function=_line_response,
        design_space_lower_bound=np.zeros(width),
        design_space_upper_bound=np.ones(width),
        desired_output_lower_limit=np.array([-np.inf, 10.01]),
        desired_output_upper_limit=np.array([0.25, np.inf]),
        a_space_mask=(True,) * width,
        output_names=("position", "voltage"),
        output_units=("m", "V"),
    )
    holdout = np.repeat(np.array([[0.1], [0.3], [0.9]]), width, axis=1)
    designs = np.repeat(np.array([[0.2], [0.5], [1.0]]), width, axis=1)
    measures = _line_response(designs)
    labels = np.array([True, False, False])
    positives = [[False, False], [True, False], [False, False]]
    negatives = [[True, True], [False, False], [False, False]]
    methods = [
        _method("random", [2, 3], [2 / 3, 1 / 3], positives, negatives, designs, measures, labels)
    ]
    if second_method:
        methods.append(
            _method(
                "bayesian", [1, 3], [0.5, 0.125], positives, negatives, designs, measures, labels
            )
        )
    return _record(benchmark, holdout, tuple(methods))


def _plane_record() -> SurrogateBenchmarkRecord:
    """Return the two-coordinate fixture record of the response ``x1 + x2`` with upper limit 1."""
    benchmark = BenchmarkDefinition(
        display_name="fixture",
        function=_plane_response,
        design_space_lower_bound=np.zeros(2),
        design_space_upper_bound=np.ones(2),
        desired_output_lower_limit=np.array([-np.inf]),
        desired_output_upper_limit=np.array([1.0]),
        a_space_mask=(True, True),
        output_names=("sum",),
    )
    designs = np.array([[0.1, 0.1], [0.7, 0.6]])
    method = _method(
        "random",
        [2],
        [0.5],
        [[False], [True]],
        [[False], [False]],
        designs,
        _plane_response(designs)[:, np.newaxis],
        np.array([True, False]),
    )
    return _record(benchmark, np.array([[0.2, 0.3], [0.9, 0.8]]), (method,))


def _figure(label: str) -> Figure:
    """Return the single open pyplot figure with a label."""
    figures = [plt.figure(number) for number in plt.get_fignums()]
    (figure,) = [figure for figure in figures if figure.get_label() == label]
    return figure


def _marker_points(figure: Figure, label: str) -> set[tuple[float, ...]]:
    """Return the finite marker positions of a labelled group, rounded to 10 decimals."""
    points: set[tuple[float, ...]] = set()
    for axes in figure.axes:
        for line in axes.get_lines():
            if line.get_label() != label:
                continue
            data = (
                np.column_stack(line.get_data_3d())
                if axes.name == "3d"
                else np.column_stack((line.get_xdata(), line.get_ydata()))
            )
            points |= {tuple(np.round(row, 10)) for row in data if np.all(np.isfinite(row))}
    return points


def test_comparison_curves_use_observed_counts(request: pytest.FixtureRequest) -> None:
    """Each comparison line uses the observed counts and error rates of its own method."""
    record = _line_record(second_method=True)
    figures = plot_benchmarking_surrogate(record)
    for figure in figures:
        request.addfinalizer(lambda figure=figure: plt.close(figure))
    comparison = _figure("fixture, run 1: comparison")
    lines = {line.get_label(): line for line in comparison.axes[0].get_lines()}
    for method in record.methods:
        np.testing.assert_array_equal(lines[method.name].get_xdata(), method.sample_counts)
        np.testing.assert_allclose(lines[method.name].get_ydata(), method.error_rates)


def test_results_and_snapshots_mark_recorded_rows_and_errors(tmp_path: Path) -> None:
    """Results and snapshot markers sit at the rows and errors of the right model, on output 2."""
    record = _line_record(second_method=True)
    plot_benchmarking_surrogate(record, output_index=1, save_folder=tmp_path, case_figures=True)
    results = _figure("fixture, run 1: results")
    # Output 2 is 10 + x**2 with the lower limit 10.01. The last model has 3 rows: 0.2 is good
    # (position <= 0.25), 0.5 and 1 are bad. Mask column 2 has one false negative, 0.1 (10.01).
    assert _marker_points(results, "good training sample") == {(0.2, 10.04)}
    assert _marker_points(results, "bad training sample") == {(0.5, 10.25), (1.0, 11.0)}
    assert _marker_points(results, "false positive (holdout)") == set()
    assert _marker_points(results, "false negative (holdout)") == {(0.1, 10.01)}
    limit_lines = [
        line
        for axes in results.axes
        for line in axes.get_lines()
        if "limit" in str(line.get_label())
    ]
    assert limit_lines
    assert all(line.get_label() == "lower limit" for line in limit_lines)
    assert all(np.allclose(line.get_ydata(), 10.01) for line in limit_lines)
    for axes in results.axes:
        (curve,) = [line for line in axes.get_lines() if line.get_label() == "reference response"]
        np.testing.assert_allclose(curve.get_ydata(), 10 + np.asarray(curve.get_xdata()) ** 2)
    # Both methods end at three samples. Their snapshots must not overwrite each other.
    assert {path.name for path in tmp_path.glob("fixture-run-1-*-n*.png")} == {
        f"fixture-run-1-{method.name}-n{count}.png"
        for method in record.methods
        for count in method.sample_counts
    }
    # The first snapshot uses 2 rows and mask column 1: a false positive at 0.3 (10.09) and the
    # false negative 0.1.
    first = plot_surrogate_snapshot(record, "random", 0, output_index=1)
    assert _marker_points(first, "good training sample") == {(0.2, 10.04)}
    assert _marker_points(first, "bad training sample") == {(0.5, 10.25)}
    assert _marker_points(first, "false positive (holdout)") == {(0.3, 10.09)}
    assert _marker_points(first, "false negative (holdout)") == {(0.1, 10.01)}
    second = plot_surrogate_snapshot(record, "random", 1, output_index=1)
    assert _marker_points(second, "bad training sample") == {(0.5, 10.25), (1.0, 11.0)}
    assert _marker_points(second, "false positive (holdout)") == set()


def test_figure_windows_hold_every_legend_entry(request: pytest.FixtureRequest) -> None:
    """Both legend rows of the results and the snapshot figure lie inside the figure canvas."""
    record = _line_record()
    # The upper limit 10.5 makes both limits of output 2 finite, so each legend row has five
    # entries. Such a row is wider than the default results and snapshot figures, so both must
    # widen.
    benchmark = replace(record.benchmark, desired_output_upper_limit=np.array([0.25, 10.5]))
    record = replace(record, benchmark=benchmark)
    figures = plot_benchmarking_surrogate(record, output_index=1)
    snapshot = plot_surrogate_snapshot(record, "random", 0, output_index=1)
    for figure in (*figures, snapshot):
        request.addfinalizer(lambda figure=figure: plt.close(figure))
    for figure in (_figure("fixture, run 1: results"), snapshot):
        FigureCanvasAgg(figure).draw()
        legends = [legend for subfigure in figure.subfigs for legend in subfigure.legends]
        assert [len(legend.get_texts()) for legend in legends] == [5, 5]
        for legend in legends:
            extent = legend.get_window_extent()
            assert extent.x0 >= 0
            assert extent.x1 <= figure.bbox.width


def _surface_passes_through(figure: Figure, gid: str, points: np.ndarray) -> bool:
    """Return whether a surface with a ``gid`` has a projected vertex at each 3-D point."""
    for axes in figure.axes:
        if axes.name != "3d":
            continue
        x, y, _ = proj3d.proj_transform(*points.T, axes.get_proj())
        expected = np.column_stack((x, y))
        for collection in axes.collections:
            if collection.get_gid() != gid:
                continue
            vertices = np.vstack([path.vertices for path in collection.get_paths()])
            if all(np.any(np.linalg.norm(vertices - point, axis=1) < 1e-10) for point in expected):
                return True
    return False


def test_two_coordinate_results_place_markers_on_the_recorded_response(
    request: pytest.FixtureRequest,
) -> None:
    """Markers sit at ``(x1, x2, x1 + x2)``, over the reference surface and the upper plane."""
    figures = plot_benchmarking_surrogate(_plane_record())
    for figure in figures:
        request.addfinalizer(lambda figure=figure: plt.close(figure))
    results = _figure("fixture, run 1: results")
    assert _marker_points(results, "good training sample") == {(0.1, 0.1, 0.2)}
    assert _marker_points(results, "bad training sample") == {(0.7, 0.6, 1.3)}
    assert _marker_points(results, "false positive (holdout)") == {(0.9, 0.8, 1.7)}
    FigureCanvasAgg(results).draw()
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert _surface_passes_through(
        results, "reference-response", np.column_stack((corners, corners.sum(axis=1)))
    )
    # The upper plane passes through the corners at 1; the infinite lower limit draws no plane.
    assert _surface_passes_through(results, "upper-limit", np.column_stack((corners, np.ones(4))))
    assert not any(
        collection.get_gid() == "lower-limit"
        for axes in results.axes
        for collection in axes.collections
    )


def test_more_than_three_coordinates_get_the_comparison_only(tmp_path: Path) -> None:
    """A four-coordinate record saves only its comparison figure, also with case figures on."""
    figures = plot_benchmarking_surrogate(
        _line_record(width=4), save_folder=tmp_path, case_figures=True, keep_figures=False
    )
    assert figures == ()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "fixture-run-1.pickle.gz",
        "fixture-run-1.png",
    ]


def test_invalid_output_index_or_missing_save_folder_raises() -> None:
    """A missing output, also without methods, or case figures without a folder raise."""
    record = _plane_record()
    open_figures = set(plt.get_fignums())
    calls: list[Callable[[], object]] = [
        # The plane record has one output; the index check runs before the empty-record check.
        lambda: plot_benchmarking_surrogate(record, output_index=1),
        lambda: plot_benchmarking_surrogate(replace(record, methods=()), output_index=1),
        # Case figures are saved and closed at once, so they need a folder.
        lambda: plot_benchmarking_surrogate(record, case_figures=True),
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call()
    assert set(plt.get_fignums()) == open_figures
