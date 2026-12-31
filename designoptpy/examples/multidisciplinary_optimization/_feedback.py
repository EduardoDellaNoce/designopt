# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Two coupled disciplines with an exact answer for each design.

The first discipline gives a = x + b/5. The second gives b = x + a/2.
Substitution gives a = 4x/3 and b = 5x/3. All variables are dimensionless.
The requirement b >= 5 reduces to x >= 3. The cost x² + (a/2)² becomes
13x²/9, which increases on the feasible interval [3, 6]. The minimum
is therefore x = 3, a = 4, b = 5, cost = 13.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive


def first(inputs: FloatArray) -> FloatArray:
    """Return one a per row of [x, incoming b]."""
    x, b = inputs[:, 0], inputs[:, 1]
    return x + 0.2 * b


def second(inputs: FloatArray) -> FloatArray:
    """Return one b per row of [x, incoming a]."""
    x, a = inputs[:, 0], inputs[:, 1]
    return x + 0.5 * a


def cost(inputs: FloatArray) -> FloatArray:
    """Return one objective per row of [x, a]."""
    x, a = inputs[:, 0], inputs[:, 1]
    return x**2 + (a / 2.0) ** 2


def limit(inputs: FloatArray) -> FloatArray:
    """Return a positive residual where the response b falls below 5."""
    return 5.0 - inputs[:, 0]


def problem(initial_x: float = 4.0) -> tuple[mdo.Problem, mdo.Output, mdo.Output]:
    """Return the coupled problem and its two output keys for an initial x in [0, 6]."""
    x = mdo.Design("x", initial=initial_x, bounds=(0.0, 6.0))
    a = mdo.Output("a")
    b = mdo.Output("b")
    model = mdo.Problem(
        designs=(x,),
        disciplines=(
            mdo.Discipline("first", first, inputs=(x, b), outputs=(a,)),
            mdo.Discipline("second", second, inputs=(x, a), outputs=(b,)),
        ),
        objectives=(mdo.Term(cost, inputs=(x, a)),),
        inequalities=(mdo.Term(limit, inputs=(b,)),),
    )
    return model, a, b


def check_solution(result: mdo.MdoResult) -> None:
    """Compare the returned design and cost with the exact solution and show all verdicts."""
    print("Status", result.status, "Success", result.success)
    print("Consistent", result.consistent, "Feasible", result.feasible)
    if result.design is None or result.objective_value is None:
        print("No evaluated design and cost available.")
        return
    x = result.design[0]
    print(f"Design {x:.8g}    Cost {result.objective_value:.8g}")
    print(f"Errors from optimum    x {x - 3.0:.3g}    cost {result.objective_value - 13.0:.3g}")
    print(f"At equilibrium    b = {5 * x / 3:.8g}    cost = {13 * x**2 / 9:.8g}")


@contextmanager
def run_folder(name: str, parent: str | Path | None) -> Iterator[Path | None]:
    """Record the lesson console in a new run folder unless parent is None."""
    if parent is None:
        yield None
        return
    with RunArchive(name, results_folder=Path(parent)) as archive:
        print(f"Run folder: {archive.path}", flush=True)
        yield archive.path


def parser(description: str | None, *, replay: bool = True) -> argparse.ArgumentParser:
    """Create the lesson parser with animation switches only for lessons with replays."""
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--no-show", action="store_true", help="open no windows")
    cli.add_argument("--no-save", action="store_true", help="write no files")
    if replay:
        cli.add_argument("--static", action="store_true", help="draw still figures only")
        cli.add_argument("--no-gif", action="store_true", help="keep sliders, skip replay files")
    return cli
