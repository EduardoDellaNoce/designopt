"""Fail-closed consistency checks for Python-facing repository documentation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import html
import re
import subprocess
import tomllib
import unicodedata
from collections import defaultdict
from inspect import signature
from pathlib import Path
from urllib.parse import unquote, urlsplit

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PYTHON_ROOT.parent
_INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\n]+)\)")
_REFERENCE_LINK = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_EXPLICIT_ANCHOR = re.compile(r"\s*\{#([^}]+)\}\s*$")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _tracked_markdown() -> tuple[Path, ...]:
    """Return every Git-tracked Markdown file without trusting global Git config."""

    completed = subprocess.run(
        (
            "git",
            "-c",
            f"safe.directory={REPOSITORY_ROOT.as_posix()}",
            "ls-files",
            "--",
            "*.md",
        ),
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    files = tuple(REPOSITORY_ROOT / line for line in completed.stdout.splitlines() if line.strip())
    if not files:
        raise AssertionError("documentation scan discovered zero tracked Markdown files")
    return files


def _link_target(raw_target: str) -> str:
    """Remove optional Markdown title syntax from one inline-link target."""

    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        return target[1 : target.index(">")]
    return target.split(maxsplit=1)[0]


def _slug_base(heading: str) -> str:
    """Return the GitHub/MkDocs-compatible base slug for a Markdown heading."""

    value = _EXPLICIT_ANCHOR.sub("", heading)
    value = _MARKDOWN_LINK.sub(r"\1", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = html.unescape(value).strip().casefold()
    value = "".join(
        character
        for character in value
        if not unicodedata.category(character).startswith("P") or character in "-_"
    )
    return re.sub(r"\s+", "-", value)


def _anchors(markdown: Path) -> set[str]:
    """Return explicit and generated anchors for one Markdown document."""

    text = markdown.read_text(encoding="utf-8")
    anchors: set[str] = set()
    occurrences: defaultdict[str, int] = defaultdict(int)
    for match in _HEADING.finditer(text):
        heading = match.group(1)
        explicit = _EXPLICIT_ANCHOR.search(heading)
        if explicit is not None:
            anchors.add(explicit.group(1))
        base = _slug_base(heading)
        suffix = occurrences[base]
        anchors.add(base if suffix == 0 else f"{base}-{suffix}")
        occurrences[base] += 1
    return anchors


def test_all_tracked_markdown_local_links_and_anchors_resolve() -> None:
    """Every local file target and Markdown fragment resolves from its owner."""

    documents = _tracked_markdown()
    errors: list[str] = []
    checked_links = 0
    for document in documents:
        source = document.read_text(encoding="utf-8")
        raw_targets = [*_INLINE_LINK.findall(source), *_REFERENCE_LINK.findall(source)]
        for raw_target in raw_targets:
            target = _link_target(raw_target)
            parsed = urlsplit(target)
            if parsed.scheme.casefold() in {"http", "https", "mailto", "data"} or target.startswith(
                "//"
            ):
                continue
            checked_links += 1
            relative_path = unquote(parsed.path)
            destination = (
                document if not relative_path else (document.parent / relative_path).resolve()
            )
            if not destination.exists():
                errors.append(
                    f"{document.relative_to(REPOSITORY_ROOT).as_posix()}: missing {target!r}"
                )
                continue
            if parsed.fragment and destination.suffix.casefold() == ".md":
                fragment = unquote(parsed.fragment).casefold()
                if fragment not in _anchors(destination):
                    errors.append(
                        f"{document.relative_to(REPOSITORY_ROOT).as_posix()}: "
                        f"missing anchor {parsed.fragment!r} in "
                        f"{destination.relative_to(REPOSITORY_ROOT).as_posix()}"
                    )
    assert checked_links > 0, "documentation link scan discovered zero local links"
    assert not errors, "\n".join(errors)


def test_documented_extras_match_project_metadata() -> None:
    """Every named `designopt[...]` extra exists and stale `excel` is absent."""

    project = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(project["project"]["optional-dependencies"])
    documents = [
        PYTHON_ROOT / "README.md",
        *sorted((PYTHON_ROOT / "docs").glob("*.md")),
        PYTHON_ROOT / "apps" / "designopt-xray" / "README.md",
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in documents)
    referenced = set(re.findall(r"designopt\[([a-z][a-z0-9-]*)\]", text))
    assert referenced
    assert referenced <= extras
    assert "`excel` extra" not in text
    assert "designopt[excel]" not in text


def test_required_sklearn_and_cross_validate_contracts_do_not_drift() -> None:
    """Docs agree with required metadata and the exported validation API."""

    project = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(
        requirement.startswith("scikit-learn") for requirement in project["project"]["dependencies"]
    )
    documents = [
        PYTHON_ROOT / "README.md",
        PYTHON_ROOT / "docs" / "surrogates.md",
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in documents)
    for stale in ("optional scikit-learn", "scikit-learn extra", "cross_validation`"):
        assert stale not in text
    assert "designopt.surrogate.validation.cross_validate" in text


def test_coverage_policy_text_matches_configuration() -> None:
    """Human-readable release policy names every configured coverage floor."""

    project = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    combined = project["tool"]["coverage"]["report"]["fail_under"]
    designopt_coverage = project["tool"]["designopt"]["coverage"]
    branch = designopt_coverage["branch_fail_under"]
    ratchets = designopt_coverage["module_line_fail_under"]
    release_docs = (PYTHON_ROOT / "docs" / "releasing.md").read_text(encoding="utf-8")
    assert f"{combined}% combined" in release_docs
    assert f"{branch:g}% branch-only" in release_docs
    for source_path, floor in ratchets.items():
        assert f"`{source_path}`" in release_docs
        assert f"{floor:g}%" in release_docs


def test_release_tool_coverage_and_attestation_docs_match_implementation() -> None:
    """Release prose keeps the independent coverage and approval boundaries exact."""

    release_docs = (PYTHON_ROOT / "docs" / "releasing.md").read_text(encoding="utf-8")
    nox_source = (PYTHON_ROOT / "noxfile.py").read_text(encoding="utf-8")
    gate_source = (PYTHON_ROOT / "run_pre_release_checks.py").read_text(encoding="utf-8")
    publisher_source = (PYTHON_ROOT / "publish_qualified_artifacts.py").read_text(encoding="utf-8")
    floor_match = re.search(r"RELEASE_TOOL_COVERAGE_FLOOR = (\d+)", nox_source)
    assert floor_match is not None
    assert f"{floor_match.group(1)}% combined floor" in release_docs
    assert "def release_tools(" in nox_source
    assert '"release-tool-coverage"' in gate_source
    assert '"release-tool-coverage": ("release-tools-coverage.xml",),' in gate_source
    assert "--write-attestation-template" in release_docs
    assert "--attestation" in release_docs
    assert "distinct publication owner" in release_docs
    for option in ("--write-attestation-template", "--attestation", "--publish"):
        assert option in publisher_source


def test_python_docs_are_utf8_without_known_mojibake() -> None:
    """Python documentation and bundled attribution text contain no mojibake markers."""

    documents = [
        path
        for path in PYTHON_ROOT.rglob("*.md")
        if not any(part.startswith(".") for part in path.relative_to(PYTHON_ROOT).parts)
    ]
    assert documents
    offenders = [
        path.relative_to(PYTHON_ROOT).as_posix()
        for path in documents
        if any(
            marker in path.read_text(encoding="utf-8")
            for marker in ("CÃ", "Â©", "â€”", "â€“", "â€™", "�")
        )
    ]
    assert not offenders, f"known mojibake found in: {offenders}"


def test_registry_and_version_docs_are_explicit() -> None:
    """Install guidance does not imply unavailable registry releases exist."""

    readme = (PYTHON_ROOT / "README.md").read_text(encoding="utf-8")
    app_readme = (PYTHON_ROOT / "apps" / "designopt-xray" / "README.md").read_text(encoding="utf-8")
    release_docs = (PYTHON_ROOT / "docs" / "releasing.md").read_text(encoding="utf-8")
    for text in (readme, app_readme, release_docs):
        assert "did not resolve" in text or "not available" in text
        assert "2026-08-23" in text
    assert "from importlib.metadata import version" in readme
    assert 'version("designopt")' in readme


def test_claimed_python_range_matches_all_project_metadata() -> None:
    """Library, app, examples, and support prose claim only the executed minors."""

    pyprojects = (
        PYTHON_ROOT / "pyproject.toml",
        PYTHON_ROOT / "apps" / "designopt-xray" / "pyproject.toml",
        PYTHON_ROOT / "examples" / "pyproject.toml",
    )
    for pyproject in pyprojects:
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        assert project["requires-python"] == ">=3.12,<3.15"
    release_docs = (PYTHON_ROOT / "docs" / "releasing.md").read_text(encoding="utf-8")
    nox_source = (PYTHON_ROOT / "noxfile.py").read_text(encoding="utf-8")
    release_source = (PYTHON_ROOT / "run_pre_release_checks.py").read_text(encoding="utf-8")
    lock_text = (PYTHON_ROOT / "uv.lock").read_text(encoding="utf-8")
    assert "CPython `>=3.12,<3.15`" in release_docs
    assert "3.15+ is unsupported" in release_docs
    assert "Linux and macOS are not claimed" in release_docs
    assert '@nox.session(python=["3.12", "3.13", "3.14"])' in nox_source
    assert '"dependencies-minimum"' in release_source
    assert '"dependencies-latest"' in release_source
    assert 'requires-python = ">=3.12, <3.15"' in lock_text


def test_docs_environment_contains_the_signature_formatter() -> None:
    """The isolated strict MkDocs group includes Ruff for signature formatting."""

    project = tomllib.loads((PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(
        requirement.startswith("ruff") for requirement in project["dependency-groups"]["docs"]
    )


def test_security_gate_and_documented_claims_remain_aligned() -> None:
    """Security prose names each required local mechanism without overclaiming it."""

    nox_source = (PYTHON_ROOT / "noxfile.py").read_text(encoding="utf-8")
    release_source = (PYTHON_ROOT / "run_pre_release_checks.py").read_text(encoding="utf-8")
    assert "def security(" in nox_source
    for command in ('"python", "run_security_checks.py"', '"bandit"', '"pip-audit"'):
        assert command in nox_source
    assert '"security"' in release_source

    documents = (
        PYTHON_ROOT / "README.md",
        PYTHON_ROOT / "CONTRIBUTING.md",
        PYTHON_ROOT / "SECURITY.md",
        PYTHON_ROOT / "docs" / "releasing.md",
        PYTHON_ROOT / "docs" / "security.md",
    )
    for document in documents:
        text = document.read_text(encoding="utf-8")
        assert "nox -s security" in text
        assert "Bandit" in text
        assert "pip-audit" in text or "dependency auditing" in text
        assert "time-bounded" in text


def test_documented_resource_defaults_match_runtime_contracts() -> None:
    """Security-relevant numeric defaults in prose agree with the public API."""

    from designopt.core.io import WorkbookReadLimits, parse_spreadsheet_value
    from designopt.sso import XRayResourceLimits
    from designopt.sso.evaluation import CompensationEvaluator
    from designopt.sso.family import DEFAULT_MAXIMUM_PATTERNS, DEFAULT_MAXIMUM_SCHEMES

    sso_docs = re.sub(
        r"\s+",
        " ",
        (PYTHON_ROOT / "docs" / "solution-space-optimization.md").read_text(encoding="utf-8"),
    )
    xray_docs = re.sub(r"\s+", " ", (PYTHON_ROOT / "docs" / "xray.md").read_text(encoding="utf-8"))

    xray = XRayResourceLimits()
    for value, label in (
        (xray.maximum_variables, "variables"),
        (xray.maximum_quantities, "quantities"),
        (xray.maximum_pairs, "projection pairs"),
        (xray.maximum_samples_per_plot, "samples per plot"),
        (xray.maximum_total_projection_samples, "samples across one projection evaluation"),
    ):
        assert f"{value:,} {label}" in xray_docs

    workbook = WorkbookReadLimits()
    for value, label in (
        (workbook.maximum_rows, "rows"),
        (workbook.maximum_columns, "columns"),
        (workbook.maximum_cells, "cells"),
        (workbook.maximum_cell_text_length, "characters per text cell"),
    ):
        assert f"{value:,} {label}" in sso_docs
    assert f"{workbook.maximum_file_bytes // (1024 * 1024):,} MiB" in sso_docs

    parser_parameters = signature(parse_spreadsheet_value).parameters
    for name in ("maximum_text_length", "maximum_nesting_depth", "maximum_elements"):
        assert f"{parser_parameters[name].default:,}" in sso_docs
    compensation_default = (
        signature(CompensationEvaluator).parameters["maximum_a_space_path_starts"].default
    )
    assert f"{compensation_default:,} initial points" in sso_docs
    assert f"{DEFAULT_MAXIMUM_PATTERNS:,}-scheme/pattern" in sso_docs
    assert DEFAULT_MAXIMUM_PATTERNS == DEFAULT_MAXIMUM_SCHEMES


def test_governance_records_release_canary_and_audit_cadence() -> None:
    """Sustained-maintenance policy names executable evidence and a due date."""

    governance = (PYTHON_ROOT / "docs" / "governance.md").read_text(encoding="utf-8")
    canary = PYTHON_ROOT / "examples" / "tests" / "test_xray_session_example.py"
    workbook = PYTHON_ROOT / "examples" / "data" / "XRayInputCarCrash.xlsx"

    assert "examples/tests/test_xray_session_example.py" in governance
    assert "examples/data/XRayInputCarCrash.xlsx" in governance
    assert "once per calendar quarter" in governance
    assert "missed quarterly review blocks a public release" in governance
    assert canary.is_file()
    assert workbook.is_file()
