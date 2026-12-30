# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build a wheel offline from the source distribution with the workspace lockfile.

Run this package check in a Git checkout after `cargo fetch --locked`.
It requires Maturin on the search path and uses the running Python interpreter.
"""

import os
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    """Verify the archived lockfile before Cargo can modify it."""
    project = Path(__file__).resolve().parents[2]
    lessons = project / "python" / "examples"
    lock = (project / "Cargo.lock").read_bytes()
    artifacts = project.parent / ".artifacts"
    artifacts.mkdir(exist_ok=True)
    prefix = datetime.now().strftime("%Y-%m-%d-%H-%M-%S_sdist-")
    with TemporaryDirectory(dir=artifacts, prefix=prefix) as folder:
        work = Path(folder)
        env = dict(os.environ, CARGO_NET_OFFLINE="true")
        subprocess.run(
            ["maturin", "sdist", "--out", work], cwd=project, env=env, check=True
        )
        (archive,) = work.glob("*.tar.gz")
        with tarfile.open(archive) as source:
            source.extractall(work / "source", filter="data")
        (root,) = (work / "source").iterdir()
        for lesson in lessons.rglob("*.py"):
            archived = root / lesson.relative_to(project)
            if not archived.is_file():
                raise RuntimeError(f"Missing lesson in the source distribution: {lesson.name}")
        if (root / "Cargo.lock").read_bytes() != lock:
            raise RuntimeError(
                "The archive and workspace contain different Cargo.lock files"
            )
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked", "--offline"],
            cwd=root,
            env=env,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run(
            [
                "maturin",
                "build",
                "--locked",
                "--offline",
                "--interpreter",
                sys.executable,
            ],
            cwd=root,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
