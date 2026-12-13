# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare public function signatures with their NumPy-style Parameters sections.

Run ``python -m tooling.docstring_parameters`` from DesignOptPy. Warnings leave the exit
status unchanged. A missing name can be intentional when another item documents shared
inputs. The check therefore suppresses missing-name warnings for references. It still
reports stale names. Functions with arbitrary keyword arguments can accept extra names,
so the check skips them. It does not import the source or resolve decorators.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from tooling.repository import workspace_source_files

_SECTION = re.compile(r"^(\S[^\n]*)\n-{3,} *$", re.MULTILINE)
_REFERENCE = re.compile(r":(?:func|meth|class):|\b(?:see|those of|as in|as for)\b", re.I)


def _differences(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[str]:
    """Compare explicit inputs when the section has recognizable parameter headings."""
    args = node.args
    if node.name.startswith("_") or args.kwarg:
        return
    doc = ast.get_docstring(node)
    if not doc:
        return
    sections = _SECTION.split(doc)
    if "Parameters" not in sections[1::2]:
        return
    parameters = sections[sections.index("Parameters") + 1]
    documented: set[str] = set()
    for line in parameters.splitlines():
        if not line or line[0].isspace():
            continue
        # A group can refer to shared documentation and omit the type after its names.
        names = [name.strip().lstrip("*") for name in line.partition(":")[0].split(",")]
        if not all(name.isidentifier() for name in names):
            return
        documented.update(names)

    signature = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        signature.add(args.vararg.arg)
    for name in sorted(documented - signature):
        yield f"'{name}' appears in Parameters but is absent from the signature"
    if not _REFERENCE.search(sections[0] + parameters):
        for name in sorted(signature - documented - {"self", "cls"}):
            yield f"'{name}' appears in the signature but is absent from Parameters"


def parameter_warnings(root: Path) -> Iterator[str]:
    """Find parameter mismatches in Python source outside test folders.

    Parameters
    ----------
    root : pathlib.Path
        Existing workspace folder.

    Yields
    ------
    str
        Relative path, definition line, function name and reason for review.

    Raises
    ------
    SyntaxError
        A scanned module cannot be parsed.
    """
    root = root.resolve()
    for path in workspace_source_files(root):
        relative = path.relative_to(root)
        if path.suffix != ".py" or "tests" in relative.parts:
            continue
        source = path.read_text(encoding="utf-8")
        if "Parameters" not in source:
            continue
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                for message in _differences(node):
                    yield f"{relative.as_posix()}:{node.lineno}: warning: {node.name}: {message}"


if __name__ == "__main__":
    for warning in parameter_warnings(Path.cwd()):
        print(warning)
