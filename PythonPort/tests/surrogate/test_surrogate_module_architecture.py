"""Architecture contracts for decomposed surrogate model capabilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path
from unittest import TestCase

import designopt.surrogate as surrogate_api
import designopt.surrogate.models as model_facade
from designopt.surrogate.cascade_models import CascadeForwardSurrogate
from designopt.surrogate.gaussian_process import (
    GaussianProcessSurrogate,
    gaussian_process_search_surrogate,
)
from designopt.surrogate.linear_models import LinearSurrogate
from designopt.surrogate.model_protocols import (
    Prediction,
    SurrogateModel,
    predict_measures,
    select_prediction,
)
from designopt.surrogate.nonlinear_models import NonlinearSurrogate, quadratic_response
from designopt.surrogate.polynomial_models import PolynomialSurrogate


class SurrogateModuleArchitectureTests(TestCase):
    """Keep the public façade stable and concrete model families independent."""

    def test_legacy_and_package_reexports_retain_symbol_identity(self) -> None:
        """Every established public import resolves to its capability implementation."""

        expected = {
            "CascadeForwardSurrogate": CascadeForwardSurrogate,
            "GaussianProcessSurrogate": GaussianProcessSurrogate,
            "LinearSurrogate": LinearSurrogate,
            "NonlinearSurrogate": NonlinearSurrogate,
            "PolynomialSurrogate": PolynomialSurrogate,
            "Prediction": Prediction,
            "SurrogateModel": SurrogateModel,
            "gaussian_process_search_surrogate": gaussian_process_search_surrogate,
            "predict_measures": predict_measures,
            "quadratic_response": quadratic_response,
            "select_prediction": select_prediction,
        }
        for name, implementation in expected.items():
            self.assertIs(getattr(model_facade, name), implementation)
            self.assertIs(getattr(surrogate_api, name), implementation)

    def test_concrete_families_depend_only_on_shared_model_contracts(self) -> None:
        """No concrete surrogate family imports another concrete family or façade."""

        capability_modules = (
            "designopt.surrogate.cascade_models",
            "designopt.surrogate.gaussian_process",
            "designopt.surrogate.linear_models",
            "designopt.surrogate.nonlinear_models",
            "designopt.surrogate.polynomial_models",
        )
        allowed_surrogate_dependency = "designopt.surrogate.model_protocols"
        for module_name in capability_modules:
            spec = importlib.util.find_spec(module_name)
            assert spec is not None and spec.origin is not None
            tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
            imported_surrogate_modules = {
                node.module
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
                and node.module is not None
                and node.module.startswith("designopt.surrogate")
            }
            self.assertEqual(imported_surrogate_modules, {allowed_surrogate_dependency})

    def test_models_module_remains_a_declaration_free_facade(self) -> None:
        """The compatibility module cannot silently accumulate implementations again."""

        spec = importlib.util.find_spec("designopt.surrogate.models")
        assert spec is not None and spec.origin is not None
        tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
        definitions = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        self.assertEqual(definitions, [])

    def test_each_capability_is_directly_importable(self) -> None:
        """Capability modules initialize independently without the legacy façade."""

        for module_name in (
            "designopt.surrogate.model_protocols",
            "designopt.surrogate.linear_models",
            "designopt.surrogate.polynomial_models",
            "designopt.surrogate.nonlinear_models",
            "designopt.surrogate.cascade_models",
            "designopt.surrogate.gaussian_process",
        ):
            self.assertEqual(importlib.import_module(module_name).__name__, module_name)
