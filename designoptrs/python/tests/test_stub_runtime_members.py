"""Protect the type stub against members that the native classes do not provide."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import designoptrs._native as native

STUB = Path(native.__file__).with_name("_native.pyi")


class StubRuntimeMembers(unittest.TestCase):
    """Every method and property that the stub declares on a native class exists at runtime."""

    def test_stub_class_members_exist_on_the_native_classes(self) -> None:
        """A stub member without a runtime counterpart would show IDE users a method that fails."""
        tree = ast.parse(STUB.read_text(encoding="utf-8"))
        missing = [
            f"{node.name}.{member.name}"
            for node in tree.body
            if isinstance(node, ast.ClassDef) and isinstance(getattr(native, node.name, None), type)
            for member in node.body
            if isinstance(member, ast.FunctionDef) and not hasattr(getattr(native, node.name), member.name)
        ]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
