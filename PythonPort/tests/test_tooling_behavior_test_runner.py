"""Check the behavior test runner and its per-file timing hook with small controlled suites.

Each controlled suite has its own root ``conftest.py`` that loads the strict-skip policy, as
``PythonPort/conftest.py`` does. Each runner call names its timing and JUnit files below the
test's temporary folder, so no run writes into the workspace ``artifacts`` folder.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_all_tests
from tooling.pytest_timing import FileTiming
from tooling.sampling_profile import SWITCH_INTERVAL_SECONDS, StackSampler


def _suite(root: Path, files: dict[str, str]) -> Path:
    """Write controlled test files, a pytest configuration, and a policy-loading conftest.

    The configuration makes ``root`` the pytest root folder, so the root conftest of the
    controlled suite applies instead of the workspace one.
    """
    root.mkdir(parents=True)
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


@pytest.mark.parametrize(("source", "expected"), [("assert True", 0), ("assert False", 1)])
def test_runner_returns_the_pytest_status(tmp_path: Path, source: str, expected: int) -> None:
    suite = _suite(tmp_path / "suite", {"test_case.py": f"def test_case():\n    {source}\n"})
    assert run_all_tests.main([str(suite), *_outputs(tmp_path)]) == expected


@pytest.mark.parametrize(("strict", "expected"), [(False, 5), (True, 0)])
def test_strict_run_ignores_ambient_test_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool, expected: int
) -> None:
    # pytest status 5 means that the ambient "-k absent" selection deselected every test.
    monkeypatch.delenv("DESIGNOPT_QUALIFICATION", raising=False)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k absent")
    suite = _suite(tmp_path / "suite", {"test_case.py": "def test_case():\n    pass\n"})
    arguments = [str(suite), *_outputs(tmp_path)]
    assert run_all_tests.main([*arguments, *(["--fail-on-skips"] if strict else [])]) == expected


def test_runner_records_each_test_file(tmp_path: Path) -> None:
    suite = _suite(
        tmp_path / "suite",
        {
            "test_alpha.py": "def test_one():\n    pass\n\ndef test_two():\n    pass\n",
            "test_beta.py": "def test_three():\n    pass\n",
        },
    )
    reports = tmp_path / "reports"
    assert run_all_tests.main([str(suite), *_outputs(reports)]) == 0
    rows = json.loads((reports / "timing.json").read_text(encoding="utf-8"))["files"]
    assert {Path(row["file"]).name: row["tests"] for row in rows} == {
        "test_alpha.py": 2,
        "test_beta.py": 1,
    }


def test_strict_run_writes_the_requested_sampling_profile(tmp_path: Path) -> None:
    """A strict run keeps the profile plugin and charges the samples to the running test."""
    suite = _suite(
        tmp_path / "suite",
        {"test_wait.py": "import time\n\ndef test_wait():\n    time.sleep(0.2)\n"},
    )
    profile = tmp_path / "reports" / "profile.json"
    arguments = [str(suite), "--fail-on-skips", "--sample-profile", str(profile)]
    assert run_all_tests.main([*arguments, *_outputs(tmp_path / "reports")]) == 0
    report = json.loads(profile.read_text(encoding="utf-8"))
    by_label = {Path(row["label"]).name: row["seconds"] for row in report["labels"]}
    assert by_label["test_wait.py::test_wait"] >= 0.1


def test_sampler_shortens_the_switch_interval_only_while_it_samples() -> None:
    """A short interval lets the sampler take each sample on time; stopping restores it."""
    former = sys.getswitchinterval()
    sampler = StackSampler()
    sampler.start()
    try:
        assert sys.getswitchinterval() == pytest.approx(SWITCH_INTERVAL_SECONDS)
    finally:
        sampler.stop()
    assert sys.getswitchinterval() == former


def test_file_timing_sums_the_phase_durations_of_each_file(tmp_path: Path) -> None:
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


def test_runner_returns_124_after_the_suite_deadline(tmp_path: Path) -> None:
    suite = _suite(
        tmp_path / "suite",
        {"test_block.py": "import threading\n\ndef test_block():\n    threading.Event().wait()\n"},
    )
    arguments = [str(suite), "--timeout-seconds", "1", *_outputs(tmp_path)]
    assert run_all_tests.main(arguments) == 124


def test_coverage_data_is_written_beside_the_xml_report(tmp_path: Path) -> None:
    suite = _suite(
        tmp_path / "suite",
        {"test_import.py": "def test_import():\n    import designopt.core\n"},
    )
    reports = tmp_path / "reports"
    arguments = [str(suite), "--coverage-xml", str(reports / "coverage.xml")]
    assert run_all_tests.main([*arguments, *_outputs(reports)]) == 0
    assert (reports / "coverage.xml").is_file()
    assert (reports / ".coverage").is_file()
