"""Check strict execution, process ownership, and authored Markdown contexts.

Use controlled suites, small documents, and bounded native process handshakes.
These tests exercise policy behavior without running maintained qualification pipelines.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path
from typing import Any, cast

import pytest

import run_all_tests
from tooling.documentation_policy import check_python_markdown_local_links_and_anchors_resolve
from tooling.qualification import qualification_environment


def test_relative_reports_resolve_without_rewriting_selected_test_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve report paths from the caller's directory while preserving test selection.

    An injected executor exposes the child inputs without running a maintained suite.
    The fixture restores the caller's working directory after the check.
    """
    monkeypatch.chdir(tmp_path)
    observed: dict[str, object] = {}

    def execute(
        command: Sequence[str], *, cwd: Path, check: bool, env: dict[str, str]
    ) -> subprocess.CompletedProcess[bytes]:
        """Expose resolved output settings and the unchanged test-selection argument."""
        del cwd, check
        observed.update(command=command, coverage=env["COVERAGE_FILE"])
        return subprocess.CompletedProcess(command, 0)

    result = run_all_tests.main(
        [
            "tests/selected.py",
            "--timing-file",
            "reports/timing.json",
            "--coverage-xml",
            "reports/coverage.xml",
        ],
        process_runner=execute,
    )
    assert result == 0
    assert observed["coverage"] == str(tmp_path / "reports" / ".coverage")
    assert "tests/selected.py" in observed["command"]
    report = json.loads((tmp_path / "reports" / "timing.json").read_text(encoding="utf-8"))
    assert report["return_code"] == 0


@pytest.mark.parametrize("strict", [False, True])
def test_strict_environment_discards_ambient_test_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    """Remove ambient selectors for strict runs and retain them for diagnostics.

    Inspect the child environment supplied to a controlled executor.
    The real strict execution policy is exercised by the isolated collection-only test.
    """
    monkeypatch.delenv("DESIGNOPT_QUALIFICATION", raising=False)
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only -k absent")
    monkeypatch.setenv("PYTEST_PLUGINS", "unavailable_plugin")
    observed: dict[str, str] = {}

    def execute(
        command: Sequence[str], *, cwd: Path, check: bool, env: dict[str, str]
    ) -> subprocess.CompletedProcess[bytes]:
        """Supply an executor outcome and expose the effective child settings."""
        del cwd, check
        observed.update(env)
        return subprocess.CompletedProcess(command, 0)

    assert (
        run_all_tests.main(
            [
                "--timing-file",
                str(tmp_path / "timing.json"),
                *(["--fail-on-skips"] if strict else []),
            ],
            process_runner=execute,
        )
        == 0
    )
    if strict:
        assert not {"PYTEST_ADDOPTS", "PYTEST_PLUGINS"} & observed.keys()
    else:
        assert observed["PYTEST_ADDOPTS"] == "--collect-only -k absent"


@pytest.mark.parametrize("strict,expected", [(False, 0), (True, 1)])
def test_collection_without_execution_cannot_qualify(
    tmp_path: Path, strict: bool, expected: int
) -> None:
    """Reject a collection-only strict suite while allowing an explicit diagnostic run."""
    controlled = tmp_path / "test_controlled.py"
    controlled.write_text("def test_case(): assert False\n", encoding="utf-8")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    environment = qualification_environment(tmp_path)
    environment.pop("DESIGNOPT_QUALIFICATION", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tooling.pytest_policy",
            "-p",
            "no:cacheprovider",
            "-c",
            str(config),
            "--confcutdir",
            str(tmp_path),
            "--collect-only",
            *(["--fail-on-skips"] if strict else []),
            str(controlled),
        ],
        cwd=run_all_tests.PYTHON_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == expected, result.stdout + result.stderr


def test_owned_runner_rejects_descendant_and_confirms_native_exit() -> None:
    """Reject a completed worker's blocked child and confirm native Windows exit.

    A bounded socket handshake keeps the parent alive until its child handle is retained.
    The handle identifies the same child across termination and process identifier reuse.
    """
    kernel: Any = None
    handle: Any = None
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        blocked = "import threading; threading.Event().wait()"
        parent = (
            "import socket,subprocess,sys; "
            f"p=subprocess.Popen([sys.executable,'-c',{blocked!r}]); "
            f"s=socket.create_connection({listener.getsockname()!r},timeout=5); "
            "s.sendall((str(p.pid)+'\\n').encode()); s.recv(1); s.close()"
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                run_all_tests._run_owned_tests,
                (sys.executable, "-c", parent),
                dict(os.environ),
                10,
            )
            try:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(5)
                    with connection.makefile("r", encoding="utf-8") as reader:
                        child_id = int(reader.readline())
                    if os.name == "nt":
                        kernel = cast(Any, ctypes).WinDLL("kernel32", use_last_error=True)
                        kernel.OpenProcess.argtypes = [
                            wintypes.DWORD,
                            wintypes.BOOL,
                            wintypes.DWORD,
                        ]
                        kernel.OpenProcess.restype = wintypes.HANDLE
                        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                        kernel.WaitForSingleObject.restype = wintypes.DWORD
                        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
                        kernel.CloseHandle.restype = wintypes.BOOL
                        handle = kernel.OpenProcess(0x00100000, False, child_id)
                        assert handle
                        assert kernel.WaitForSingleObject(handle, 0) == 258
                    connection.sendall(b"1")
                assert future.result(timeout=20).returncode == 125
                if os.name == "nt":
                    assert kernel.WaitForSingleObject(handle, 0) == 0
            finally:
                if handle:
                    kernel.CloseHandle(handle)


def test_owned_runner_terminates_a_blocked_suite() -> None:
    """Return an operational timeout result after cleaning a blocked worker."""
    result = run_all_tests._run_owned_tests(
        (sys.executable, "-c", "import threading; threading.Event().wait()"),
        dict(os.environ),
        1,
    )
    assert result.returncode == 124


@pytest.mark.parametrize(
    "code",
    [
        "```markdown\n[example](absent.md)\n# Example only\n```\n",
        "~~~~markdown\n[example](absent.md)\n# Example only\n~~~~\n",
        "    [example](absent.md)\n    # Example only\n",
        "`[example](absent.md)`\n",
        "``[example](absent.md) and `literal` ``\n",
    ],
)
def test_literal_markdown_examples_create_no_links(tmp_path: Path, code: str) -> None:
    """Accept literal links in code while preserving a real heading destination."""
    (tmp_path / "guide.md").write_text("# Actual\n\n[jump](#actual)\n\n" + code, encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_fenced_heading_cannot_satisfy_an_authored_anchor_link(tmp_path: Path) -> None:
    """Reject a real anchor link whose only matching heading is a fenced example."""
    (tmp_path / "guide.md").write_text(
        "[jump](#example-only)\n\n```markdown\n# Example only\n```\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="example-only"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_inline_code_in_a_heading_contributes_to_its_anchor(tmp_path: Path) -> None:
    """Keep rendered heading text while excluding code spans from link discovery."""
    (tmp_path / "guide.md").write_text("# Using `x`\n\n[jump](#using-x)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_nested_list_links_are_checked(tmp_path: Path) -> None:
    """Reject active links in nested lists instead of treating indentation alone as code."""
    (tmp_path / "guide.md").write_text("- Parent\n    - [child](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_configured_heading_anchor_rules_are_used(tmp_path: Path) -> None:
    """Resolve the renderer's configured anchor separator rather than a fixed slug convention."""
    (tmp_path / "mkdocs.yml").write_text(
        "markdown_extensions:\n  - toc:\n      separator: _\n", encoding="utf-8"
    )
    document = tmp_path / "docs" / "guide.md"
    document.parent.mkdir()
    document.write_text("# Two words\n\n[jump](#two_words)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    document.write_text("# Two words\n\n[jump](#two-words)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="two-words"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_repository_headings_ignore_documentation_attribute_extensions(tmp_path: Path) -> None:
    """Keep repository heading text literal when MkDocs alone enables custom attributes."""
    (tmp_path / "mkdocs.yml").write_text("markdown_extensions:\n  - attr_list\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# Input {#custom}\n\n[jump](#input-custom)\n", encoding="utf-8"
    )
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


@pytest.mark.parametrize(
    "heading,fragment,valid",
    [
        ("Real", "real", True),
        ("Real", "REAL", False),
        ("Input {#MixedCase}", "MixedCase", True),
        ("Input {#MixedCase}", "mixedcase", False),
    ],
)
def test_documentation_fragments_match_the_exact_rendered_id(
    tmp_path: Path, heading: str, fragment: str, valid: bool
) -> None:
    """Preserve custom ID case and reject a fragment whose case differs from the rendered ID."""
    (tmp_path / "mkdocs.yml").write_text("markdown_extensions:\n  - attr_list\n", encoding="utf-8")
    document = tmp_path / "docs" / "guide.md"
    document.parent.mkdir()
    document.write_text(f"# {heading}\n\n[jump](#{fragment})\n", encoding="utf-8")
    if valid:
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    else:
        with pytest.raises(ValueError, match=fragment):
            check_python_markdown_local_links_and_anchors_resolve(tmp_path)
