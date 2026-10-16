"""Verify the archives of a candidate that passed the package checks, and publish them.

The command reads ``pre-release-report.json`` from a ``run_pre_release_checks.py`` artifact
folder. It requires ``package_checks_passed`` under the current report policy, and it
compares every archive in ``distributions/`` with its digest in ``distributions/SHA256SUMS``.
Then it prints the verified archives of the selected distributions. It publishes nothing
unless ``--publish`` is given.

``--publish`` uploads the selected archives with ``uv publish``. It also requires the
release-support checks (``support_qualified``) and an explicit ``--publish-url``, because
the project has not yet selected a package index. Only the publication owner runs
``--publish``; running it is the owner's approval. The checksum file has no signature, so
a match shows that the archives are the tested bytes, not who produced them.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from packaging.utils import canonicalize_name

from tooling.distributions import artifact_identity, matching_artifact_pairs, verified_archives
from tooling.qualification import QUALIFICATION_POLICY_VERSION

PYTHON_ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for archive verification and publication."""

    parser = argparse.ArgumentParser(
        description="Verify or publish exact DesignOpt archives that passed the package checks."
    )
    parser.add_argument("--report", type=Path, required=True, help="pre-release-report.json")
    parser.add_argument(
        "--distribution",
        action="append",
        help="Select a distribution from the candidate; repeat to select several.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Upload the selected archives with 'uv publish'; otherwise only verify them.",
    )
    parser.add_argument("--publish-url", help="Package-index upload URL; required by --publish.")
    return parser


def select_artifacts(artifacts: Sequence[Path], distributions: Sequence[str]) -> tuple[Path, ...]:
    """Return the wheel and source archive of each selected distribution.

    Parameters
    ----------
    artifacts : sequence of pathlib.Path
        Verified candidate archives.
    distributions : sequence of str
        Names to publish. An empty selection selects every distribution in ``artifacts``.

    Returns
    -------
    tuple of pathlib.Path
        Selected archives in their original order.

    Raises
    ------
    ValueError
        If a name is invalid or a selected distribution lacks one matching wheel and source
        archive. A partial release is never selected silently.
    """
    identities = [(path, artifact_identity(path.name)[0]) for path in artifacts]
    requested = {str(canonicalize_name(name, validate=True)) for name in distributions} or {
        name for _path, name in identities
    }
    selected = tuple(path for path, name in identities if name in requested)
    if not requested or not matching_artifact_pairs((path.name for path in selected), requested):
        raise ValueError("Selected distributions require one qualified wheel and sdist each")
    return selected


def main(
    argv: Sequence[str] | None = None,
    *,
    uploader: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> int:
    """Verify the candidate archives and, with ``--publish``, upload the selected ones.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments. None reads the current process arguments.
    uploader : callable or None, optional
        Function with the ``subprocess.run`` interface that runs the upload command.
        None runs ``uv publish``. Tests supply a recorder so they never contact an index.

    Returns
    -------
    int
        Zero after verification, or the uploader's exit status after publication.
        Invalid options, a report that did not pass, or archives that do not match
        ``SHA256SUMS`` return 2. An upload command that cannot start returns 127.
    """

    options = _parser().parse_args(argv)
    if options.publish != bool(options.publish_url):
        print("--publish and --publish-url must be given together.", file=sys.stderr)
        return 2
    try:
        report = json.loads(options.report.read_text(encoding="utf-8"))
        if (
            report.get("qualification_policy_version") != QUALIFICATION_POLICY_VERSION
            or report.get("package_checks_passed") is not True
        ):
            raise ValueError("the report did not pass the package checks under the current policy")
        if options.publish and report.get("support_qualified") is not True:
            raise ValueError("publication requires the release-support checks")
        distribution_root = options.report.resolve().parent / "distributions"
        archives = [distribution_root / name for name in verified_archives(distribution_root)]
        selected = select_artifacts(archives, options.distribution or ())
    except (OSError, ValueError) as error:
        print(f"Artifact verification failed: {error}", file=sys.stderr)
        return 2
    for artifact in selected:
        print(f"Verified {artifact.name}")
    if not options.publish:
        print("Verification complete; no artifacts were published.")
        return 0
    command = ["uv", "publish", "--publish-url", options.publish_url, *map(str, selected)]
    try:
        completed = (subprocess.run if uploader is None else uploader)(
            command, cwd=PYTHON_ROOT, check=False
        )
    except OSError as error:
        print(f"Publication launch failed: {error}", file=sys.stderr)
        return 127
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
