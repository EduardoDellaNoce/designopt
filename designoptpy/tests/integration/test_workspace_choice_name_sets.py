# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that no choice set of the DesignOptPy components has two names with one choice key."""

from __future__ import annotations

import ast
import enum
import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from types import ModuleType
from typing import Literal, TypeAliasType, get_args, get_origin

import designoptpy
from designoptpy.core.choices import check_choice_names


def _modules() -> Iterator[ModuleType]:
    """Import and yield each ``designoptpy`` module, except ``__main__`` modules."""
    for info in pkgutil.walk_packages(designoptpy.__path__, "designoptpy."):
        if info.name.rsplit(".", 1)[-1] != "__main__":
            yield importlib.import_module(info.name)


def _literal_sets(annotation: object, seen: set[int]) -> Iterator[tuple[str, ...]]:
    """Yield the string values of every ``Literal`` with two or more strings in one annotation.

    Parameters
    ----------
    annotation : object
        An evaluated annotation, a type alias, or the text of an annotation.
    seen : set of int
        Identities of the aliases already entered; it stops recursive aliases.
    """
    if isinstance(annotation, str):
        # Most modules store annotations as text, so parse the text instead of evaluating it.
        try:
            tree = ast.parse(annotation, mode="eval")
        except SyntaxError:
            return
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            target = node.value
            if (isinstance(target, ast.Name) and target.id == "Literal") or (
                isinstance(target, ast.Attribute) and target.attr == "Literal"
            ):
                elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                names = tuple(
                    item.value
                    for item in elements
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                )
                if len(names) > 1:
                    yield names
        return
    if isinstance(annotation, TypeAliasType):
        if id(annotation) in seen:
            return
        seen.add(id(annotation))
        try:
            value = annotation.__value__
        except NameError:
            return
        yield from _literal_sets(value, seen)
        return
    if get_origin(annotation) is Literal:
        names = tuple(item for item in get_args(annotation) if isinstance(item, str))
        if len(names) > 1:
            yield names
        return
    for argument in get_args(annotation):
        yield from _literal_sets(argument, seen)


def _annotated_objects(module: ModuleType) -> Iterator[object]:
    """Yield the functions and classes that a module defines, and the methods of those classes."""
    for value in vars(module).values():
        if getattr(value, "__module__", None) != module.__name__:
            continue
        if inspect.isfunction(value):
            yield value
        elif inspect.isclass(value):
            yield value
            for member in vars(value).values():
                function = getattr(member, "__func__", member)
                if inspect.isfunction(function):
                    yield function


def _assigned_names(module: ModuleType) -> set[str]:
    """Return the names that the source of a module assigns at its top level, not imported names."""
    tree = ast.parse(inspect.getsource(module))
    names: set[str] = set()
    for statement in tree.body:
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
            if isinstance(statement, ast.AnnAssign)
            else []
        )
        names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def _choice_sets() -> Iterator[tuple[str, tuple[str, ...]]]:
    """Yield ``(label, names)`` for each choice set of the namespace; the label names its source."""
    for module in _modules():
        assigned = _assigned_names(module)
        for name, value in vars(module).items():
            if isinstance(value, enum.EnumType) and issubclass(value, enum.StrEnum):
                if value.__module__ == module.__name__:
                    yield f"{module.__name__}.{name}", tuple(member.value for member in value)
            elif (isinstance(value, TypeAliasType) and value.__module__ == module.__name__) or (
                name in assigned and get_origin(value) is not None
            ):
                # A ``type`` alias, or a plain assignment such as ``X = Literal[...]``.
                for names in _literal_sets(value, set()):
                    yield f"{module.__name__}.{name}", names
        for item in _annotated_objects(module):
            try:
                annotations = inspect.get_annotations(item)
            except NameError:
                # An evaluated annotation names a type imported only for type checking.
                continue
            for annotation in annotations.values():
                for names in _literal_sets(annotation, set()):
                    yield f"{module.__name__}.{getattr(item, '__qualname__', '?')}", names


def test_every_choice_set_has_distinct_choice_keys() -> None:
    """No choice set has two names, such as ``max-distance`` and ``max_distance``, with one key."""
    found: set[str] = set()
    for label, names in _choice_sets():
        found.add(label)
        try:
            check_choice_names(names)
        except ValueError as error:
            raise AssertionError(f"{label}: {error}") from None
    # Without these known sets, an empty walk would pass without checking anything.
    assert "designoptpy.core.evaluation.RequirementSpace" in found
    assert "designoptpy.core.plotting.style.FigureColumn" in found
