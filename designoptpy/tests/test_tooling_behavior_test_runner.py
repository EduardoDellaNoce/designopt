# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the behavior test runner and its per-file timing hook with small controlled suites.

Each runner call writes its reports below the test's temporary folder, not into ``.artifacts``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_all_tests
from tooling.pytest_timing import FileTiming
from tooling.sampling_profile import SWITCH_INTERVAL_SECONDS, StackSampler


@pytest.fixture(autouse=True)
def _private_failure_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the failure record of each runner call out of the repository ``.artifacts`` folder."""
    monkeypatch.setattr(run_all_tests, "LAST_FAILED_FILE", tmp_path / "last-failed-tests.json")


def _suite(root: Path, files: dict[str, str]) -> Path:
    """Write test files, a ``pytest.ini`` root, and a conftest that loads the strict-skip policy."""
    root.mkdir(parents=True)
    # A local root makes the controlled conftest apply instead of the workspace one.
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "conftest.py").write_text(
        'pytest_plugins = ("tooling.pytest_policy",)\n', encoding="utf-8"
    )
    for name, source in files.items():
        (root / name).write_text(source, encoding="utf-8")
    return root


def _outputs(folder: Path) -> list[str]:
    """Return runner arguments that put the timing and JUnit reports in ``folder``."""
    return [
        "--timing-file",
        str(folder / "timing.json"),
        "--junit-file",
        str(folder / "junit.xml"),
    ]


def test_selected_folder_skips_generated_run_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selected folder collects authored tests and skips generated run output below it."""
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    suite = tmp_path / "selected"
    suite.mkdir()
    (suite / "test_authored.py").write_text("def test_authored():\n    pass\n", encoding="utf-8")
    # Generated files hold invalid Python, so collection fails if it imports any of them.
    for index, name in enumerate(("RESULTS", "results", "Reports", "artifacts", ".artifacts")):
        generated = suite / f"nested-{index}" / name
        generated.mkdir(parents=True)
        (generated / "test_generated.py").write_text(
            "invalid generated source!\n", encoding="utf-8"
        )
    result = subprocess.run(
        (
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-c",
            str(run_all_tests.PYTHON_ROOT / "pyproject.toml"),
            "--rootdir",
            str(tmp_path),
            "--collect-only",
            "-q",
            str(suite),
        ),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_authored.py::test_authored" in result.stdout
    assert "test_generated" not in result.stdout


@pytest.mark.parametrize(("strict", "expected"), [(False, 5), (True, 0)])
def test_strict_run_ignores_ambient_test_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool, expected: int
) -> None:
    """A strict run clears an ambient ``PYTEST_ADDOPTS`` selection; an ordinary run keeps it."""
    monkeypatch.delenv("DESIGNOPTPY_QUALIFICATION", raising=False)
    # pytest status 5 means that the ambient "-k absent" selection deselected every test.
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k absent")
    suite = _suite(tmp_path / "suite", {"test_case.py": "def test_case():\n    pass\n"})
    arguments = [str(suite), *_outputs(tmp_path)]
    assert run_all_tests.main([*arguments, *(["--fail-on-skips"] if strict else [])]) == expected


def test_runner_records_each_test_file(tmp_path: Path) -> None:
    """The timing report has one row with a distinct test count per test file."""
    suite = _suite(
        tmp_path / "suite",
        {
            "test_alpha.py": "def test_one():\n    pass\n\ndef test_two():\n    pass\n",
            "test_beta.py": "def test_three():\n    pass\n",
        },
    )
    reports = tmp_path / "reports"
    assert (
        run_all_tests.main([str(suite), "--workers", "2", "--fail-on-skips", *_outputs(reports)])
        == 0
    )
    rows = json.loads((reports / "timing.json").read_text(encoding="utf-8"))["files"]
    assert {Path(row["file"]).name: row["tests"] for row in rows} == {
        "test_alpha.py": 2,
        "test_beta.py": 1,
    }


def test_strict_workers_detect_a_missing_test_body(tmp_path: Path) -> None:
    """A passing worker cannot mask a selected test that produced no call report."""
    suite = _suite(
        tmp_path / "suite",
        {
            "test_ok.py": "def test_ok(): pass\n",
            "test_missing.py": "def test_missing(): pass\n",
        },
    )
    with (suite / "conftest.py").open("a", encoding="utf-8") as config:
        config.write(
            "def pytest_runtest_protocol(item):\n    if item.name == 'test_missing': return True\n"
        )
    arguments = [str(suite), "--workers", "2", "--fail-on-skips", *_outputs(tmp_path)]
    assert run_all_tests.main(arguments) == 1
    assert (tmp_path / "junit.xml").read_text(encoding="utf-8").count("<testcase ") == 1


def test_strict_run_writes_the_requested_sampling_profile(tmp_path: Path) -> None:
    """A strict run writes the sampling profile and charges samples to the running test."""
    suite = _suite(
        tmp_path / "suite",
        {"test_wait.py": "import time\n\ndef test_wait():\n    time.sleep(0.2)\n"},
    )
    profile = tmp_path / "reports" / "profile.json"
    arguments = [str(suite), "--fail-on-skips", "--sample-profile", str(profile)]
    assert run_all_tests.main([*arguments, *_outputs(tmp_path / "reports")]) == 0
    report = json.loads(profile.read_text(encoding="utf-8"))
    by_label = {Path(row["label"]).name: row["seconds"] for row in report["labels"]}
    # The 0.2 s wait leaves a margin for sampling delay above the 0.1 s bound.
    assert by_label["test_wait.py::test_wait"] >= 0.1


def test_sampler_shortens_the_switch_interval_only_while_it_samples() -> None:
    """The sampler shortens the global switch interval while it runs and restores it on stop."""
    former = sys.getswitchinterval()
    sampler = StackSampler()
    sampler.start()
    try:
        assert sys.getswitchinterval() == pytest.approx(SWITCH_INTERVAL_SECONDS)
    finally:
        sampler.stop()
    assert sys.getswitchinterval() == former


def test_file_timing_sums_the_phase_durations_of_each_file(tmp_path: Path) -> None:
    """File timing sums the test-phase durations and does not count subtest time twice."""
    timing = FileTiming(tmp_path / "timing.json")
    for nodeid, duration in (
        ("a.py::test_one", 0.25),
        ("a.py::test_one", 0.5),
        ("a.py::test_one", 0.25),
        ("a.py::test_two", 1.0),
        ("b.py::test_three", 3.0),
    ):
        timing.pytest_runtest_logreport(SimpleNamespace(nodeid=nodeid, duration=duration))
    subtest = object.__new__(pytest.SubtestReport)
    subtest.nodeid, subtest.duration = "b.py::test_three", 2.0
    timing.pytest_runtest_logreport(subtest)
    timing.pytest_sessionfinish()
    # Manual sums: a.py = 0.25 + 0.5 + 0.25 + 1.0 = 2.0 s over two tests; b.py = 3.0 s,
    # because the 2.0 s subtest lies inside the 3.0 s call of its test.
    assert json.loads((tmp_path / "timing.json").read_text(encoding="utf-8")) == {
        "files": [
            {"file": "b.py", "seconds": pytest.approx(3.0), "tests": 1},
            {"file": "a.py", "seconds": pytest.approx(2.0), "tests": 2},
        ]
    }


def test_rerun_failed_runs_only_the_failed_tests_of_the_last_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--rerun-failed`` runs only the failed tests of the last run, also with shell characters."""
    suite = _suite(
        tmp_path / "suite",
        {
            "test_mixed.py": (
                "import pytest\n\n"
                "def test_passes():\n    pass\n\n"
                "@pytest.mark.parametrize('name', ['a \"b\" $(c)'])\n"
                "def test_fails(name):\n    assert False\n"
            )
        },
    )
    assert run_all_tests.main([str(suite), *_outputs(tmp_path / "first")]) == 1
    assert "run_all_tests.py --rerun-failed" in capsys.readouterr().out
    assert run_all_tests.main(["--rerun-failed", *_outputs(tmp_path / "rerun")]) == 1
    # The JUnit report of the rerun names the failed test only.
    report = (tmp_path / "rerun" / "junit.xml").read_text(encoding="utf-8")
    assert report.count("<testcase ") == 1
    assert "test_fails[a &quot;b&quot; $(c)]" in report


def test_method_examples_rerun_only_the_failed_docstring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry collects the failed example even when a sibling docstring passed."""
    methods = _suite(
        tmp_path / "methods",
        {
            "solver.py": (
                '"""A passing module example.\n\n>>> 1 + 1\n2\n"""\n'
                'def solve():\n    """A failing example.\n\n    >>> 1 + 1\n    3\n    """\n'
            )
        },
    )
    monkeypatch.setattr(run_all_tests, "METHODS_FOLDER", methods)
    first = tmp_path / "first"
    retry = tmp_path / "retry"
    monkeypatch.setenv("DESIGNOPTPY_QUALIFICATION", "1")
    assert run_all_tests.main(["--method-examples", *_outputs(first)]) == 1
    assert (first / "junit.xml").read_text(encoding="utf-8").count("<testcase ") == 2
    # The retry must retain strict mode and ignore the ambient deselection.
    monkeypatch.delenv("DESIGNOPTPY_QUALIFICATION")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k absent")
    assert run_all_tests.main(["--rerun-failed", *_outputs(retry)]) == 1
    report = (retry / "junit.xml").read_text(encoding="utf-8")
    assert report.count("<testcase ") == 1
    assert "solver.solve" in report


def test_rerun_failed_repeats_strict_skips_and_nothing_after_a_passing_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A strict run reruns its skipped test, and a later passing run leaves nothing to rerun."""
    suite = _suite(
        tmp_path / "suite",
        {
            "test_skip.py": (
                "import pytest\n\n"
                "def test_passes():\n    pass\n\n"
                "def test_skips():\n    pytest.skip('unavailable')\n"
            )
        },
    )
    strict = [str(suite), "--fail-on-skips", "--workers", "2"]
    assert run_all_tests.main([*strict, *_outputs(tmp_path / "strict")]) == 1
    assert run_all_tests.main(["--rerun-failed", *_outputs(tmp_path / "rerun")]) == 1
    report = (tmp_path / "rerun" / "junit.xml").read_text(encoding="utf-8")
    assert report.count("<testcase ") == 1
    assert 'name="test_skips"' in report
    passing = [str(suite / "test_skip.py::test_passes"), *_outputs(tmp_path / "passing")]
    assert run_all_tests.main(passing) == 0
    capsys.readouterr()
    assert run_all_tests.main(["--rerun-failed"]) == 0
    assert "The last run passed" in capsys.readouterr().out


def test_rerun_of_a_failed_run_without_failed_tests_fails(tmp_path: Path) -> None:
    """A failed run that names no failed test cannot give a successful ``--rerun-failed``."""
    record = {"status": 2, "node_ids": [], "fail_on_skips": False, "markers": None}
    run_all_tests.LAST_FAILED_FILE.write_text(json.dumps(record), encoding="utf-8")
    assert run_all_tests.main(["--rerun-failed"]) == 1


def test_coverage_data_is_written_beside_the_xml_report(tmp_path: Path) -> None:
    """A coverage run writes its raw data beside the XML report, not into the workspace."""
    suite = _suite(
        tmp_path / "suite",
        {"test_import.py": "def test_import():\n    import designoptpy.core\n"},
    )
    reports = tmp_path / "reports"
    arguments = [str(suite), "--coverage-xml", str(reports / "coverage.xml")]
    assert run_all_tests.main([*arguments, *_outputs(reports)]) == 0
    assert (reports / "coverage.xml").is_file()
    assert (reports / ".coverage").is_file()
