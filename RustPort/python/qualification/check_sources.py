"""Check owned Python source contracts and calculate a current source inventory without Git metadata."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import TypedDict


class SourceRecord(TypedDict):
    """Describe one currently discovered component source without a tracked total or hash ratchet."""

    path: str
    lines: int
    definitions: list[str]


def check_sources(source_root: Path, output: Path) -> None:
    """Check annotations, docstrings, and tabs; write discovered Python and Rust sources as JSON evidence."""
    source_root = source_root.resolve()
    rust_port = source_root.parent
    records: list[SourceRecord] = []
    failures: list[str] = []
    python_paths = sorted([*source_root.rglob("*.py"), *source_root.rglob("*.pyi")])
    for path in python_paths:
        content = path.read_text(encoding="utf-8")
        relative = path.relative_to(rust_port).as_posix()
        tree = ast.parse(content, filename=str(path))
        if "\t" in content:
            failures.append(f"{relative}: tab indentation is unsupported")
        definitions: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions.append(node.name)
                if ast.get_docstring(node) is None:
                    failures.append(f"{relative}:{node.lineno}: {node.name} needs a docstring")
                if node.returns is None:
                    failures.append(f"{relative}:{node.lineno}: {node.name} needs a return type")
                arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
                if node.args.vararg is not None:
                    arguments.append(node.args.vararg)
                if node.args.kwarg is not None:
                    arguments.append(node.args.kwarg)
                for argument in arguments:
                    if argument.arg not in ("self", "cls") and argument.annotation is None:
                        failures.append(f"{relative}:{node.lineno}: {argument.arg} needs a type")
        records.append({"path": relative, "lines": len(content.splitlines()), "definitions": definitions})
    for path in sorted((rust_port / "crates/designopt-python/src").rglob("*.rs")):
        content = path.read_text(encoding="utf-8")
        records.append({"path": path.relative_to(rust_port).as_posix(), "lines": len(content.splitlines()), "definitions": []})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"sources": records, "failures": failures}, indent=4) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked {len(python_paths)} discovered Python and stub files; recorded {len(records)} component sources.")


def main() -> None:
    """Read optional source root and required evidence path, then run source-only qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    check_sources(arguments.source_root, arguments.output)


if __name__ == "__main__":
    main()
