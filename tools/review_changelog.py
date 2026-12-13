# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Remind reviewers to check the changelog for each implementation with product changes.

The comparison starts at the common ancestor of HEAD and the supplied base.
It includes tracked working changes. Product paths are a proxy for user-visible
changes. A reviewer decides whether each change needs an entry.
"""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*arguments: str) -> str:
    """Return Git output. A failed command raises CalledProcessError."""
    return subprocess.check_output(
        ["git", *arguments], cwd=ROOT, encoding="utf-8", errors="surrogateescape"
    )


def affected_products(paths: list[str]) -> set[str]:
    """Return the implementations with changed product files, given repository paths."""
    products: set[str] = set()
    for path in paths:
        if path.startswith(("designoptpy/packages/", "designoptpy/apps/")):
            if "/src/" in path and path.endswith((".py", ".pyi")):
                products.add("designoptpy")
        elif path.startswith("designoptrs/") and not path.startswith("designoptrs/crates/xtask/"):
            binding = path.startswith(
                ("designoptrs/python/designoptrs/", "designoptrs/cpp/include/")
            )
            source = path.startswith(("designoptrs/crates/", "designoptrs/julia/")) and (
                "/src/" in path or "/include/" in path
            )
            if (binding or source) and path.endswith((".rs", ".py", ".pyi", ".jl", ".h", ".hpp")):
                products.add("designoptrs")
        elif path == "designopt/pyproject.toml":
            products.add("designopt")
    return products


def unreleased_entries(markdown: str) -> set[str]:
    """Return bullet headings under Unreleased, ignoring edits to past releases."""
    entries: set[str] = set()
    unreleased = False
    for line in markdown.splitlines():
        if line.startswith("## "):
            unreleased = line.strip() == "## Unreleased"
        elif unreleased and line.startswith(("- ", "* ")):
            entries.add(line[2:].strip())
    return entries


def main() -> None:
    """Print advisory reminders. Missing Git history or an invalid base fails the review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Target branch or commit, for example main")
    args = parser.parse_args()
    try:
        base = git("merge-base", "HEAD", "--", args.base).strip()
        paths = git("diff", "--no-renames", "--name-only", "-z", base, "--").split("\0")
        for product in sorted(affected_products(paths)):
            changelog = f"{product}/CHANGELOG.md"
            current = ROOT / changelog
            added = False
            if changelog in paths and current.is_file():
                previous = (
                    git("show", f"{base}:{changelog}")
                    if git("ls-tree", base, "--", changelog)
                    else ""
                )
                added = bool(
                    unreleased_entries(current.read_text(encoding="utf-8"))
                    - unreleased_entries(previous)
                )
            if not added:
                print(f"Review {changelog}. Record each user-visible change under Unreleased.")
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(f"Cannot compare against {args.base!r}. Check Git and the revision. {error}")


if __name__ == "__main__":
    main()
