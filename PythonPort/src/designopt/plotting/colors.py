"""Original neutral SSO visualization palette.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Final

SSO_COLORS: Final[dict[str, str]] = {
    "feasible": "#168A75",
    "infeasible": "#D6544D",
    "candidate": "#2E6FBB",
    "reference": "#6E7781",
    "warning": "#D99B2B",
    "accent": "#7457A6",
}


def sso_color(name: str) -> str:
    """Return a palette color by semantic name."""
    try:
        return SSO_COLORS[name]
    except KeyError as error:
        raise ValueError(f"unknown SSO color {name!r}") from error
