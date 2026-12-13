# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Reserve a numbered report folder in .agent-docs and print its absolute path."""

import argparse
import re
from datetime import date
from pathlib import Path


def reserve_report(parent: Path, day: date, name: str) -> Path:
    """Create the next daily folder for a descriptive name. Only folder names are read.

    The name must contain letters, digits and internal hyphens. An invalid name or
    an exhausted three-digit index raises ValueError. File system errors propagate.
    """
    if not re.fullmatch(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", name):
        raise ValueError("Use words or numbers separated by hyphens.")
    parent.mkdir(parents=True, exist_ok=True)
    count = sum(path.is_dir() for path in parent.glob(f"{day}-[0-9][0-9][0-9]_*"))
    for index in range(count + 1, 1000):
        prefix = f"{day}-{index:03d}"
        # Two writers can choose different names for the same index. Reserve the
        # common prefix first, then check for a writer that already finished.
        reservation = parent / f".{prefix}"
        try:
            reservation.mkdir()
        except FileExistsError:
            continue
        try:
            if not any(parent.glob(f"{prefix}_*")):
                folder = parent / f"{prefix}_{name}"
                folder.mkdir()
                return folder
        finally:
            reservation.rmdir()
    raise ValueError(f"No three-digit report index remains for {day}.")


def main() -> None:
    """Reserve a folder for today's local date. Report invalid input on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Descriptive name such as solver-review")
    args = parser.parse_args()
    try:
        parent = Path(__file__).resolve().parents[1] / ".agent-docs"
        print(reserve_report(parent, date.today(), args.name))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
