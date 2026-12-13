# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check advice about names in NumPy-style parameter documentation."""

from pathlib import Path

from tooling.docstring_parameters import parameter_warnings


def test_grouped_parameters_reveal_a_renamed_keyword(tmp_path: Path) -> None:
    """A rename flags both names while grouped inputs and return names stay clear."""
    (tmp_path / "example.py").write_text(
        '''def scale(x, y, /, *, factor):
    """Scale both coordinates.

    Parameters
    ----------
    x, y : float
        Coordinates.
    weight : float
        Multiplier.

    Returns
    -------
    result : tuple
        Scaled pair.
    """
''',
        encoding="utf-8",
    )
    warnings = list(parameter_warnings(tmp_path))
    assert len(warnings) == 2
    assert all("example.py:1" in warning and "scale" in warning for warning in warnings)
    assert any("weight" in warning for warning in warnings)
    assert any("factor" in warning for warning in warnings)


def test_shared_parameters_and_forwarded_keywords_do_not_require_duplicates(tmp_path: Path) -> None:
    """A referenced method still reports stale names, while forwarded names are uncertain."""
    (tmp_path / "example.py").write_text(
        '''class Model:
    def fit(self, x, y, tolerance):
        """Fit as in :func:`solve`.

        Parameters
        ----------
        x, y
            As in :func:`solve`.
        removed : bool
            Old switch.
        """

    def forward(self, **options):
        """Forward options.

        Parameters
        ----------
        tolerance : float
            Error limit.
        """
''',
        encoding="utf-8",
    )
    (warning,) = parameter_warnings(tmp_path)
    assert "fit" in warning and "removed" in warning
