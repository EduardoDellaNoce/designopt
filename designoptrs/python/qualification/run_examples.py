# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the Python lessons against the installed DesignOptRs package."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Run each standalone lesson in a fresh interpreter and stop on failure."""
    root = Path(__file__).resolve().parents[1] / "examples"
    scripts = sorted(p for p in root.rglob("*.py") if not p.name.startswith("_"))
    if not scripts:
        raise FileNotFoundError(f"No DesignOptRs Python lessons in {root}")
    for script in scripts:
        print(script.relative_to(root), flush=True)
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
