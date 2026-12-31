# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Small coupled systems whose optima follow from eliminating the responses.

Every problem has one positive design and a lower limit on a response.
Each has the same exact design and cost at the optimum, both equal to one.
The models differ in convergence rate, sensitivity to errors and evaluation work.
"""

from __future__ import annotations

import numpy as np

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.core.validation import validate_integer

type Benchmark = tuple[mdo.Problem, dict[mdo.Output, float]]


def feedback(
    coupling: float = 0.2,
    initial_response: float = 0.0,
    response_scale: float = 1.0,
) -> Benchmark:
    """Vary the conditioning of a feedback loop without moving its solution.

    The normalized responses satisfy a = (1-k)x + kb and b = (1-k)x + ka.
    Thus a = b = x. The requirement b >= 1 minimizes x squared at x = 1.
    The equation matrix has condition number (1+k)/(1-k) in these units.

    Parameters
    ----------
    coupling : float
        Feedback coefficient k in [0, 1).
    initial_response : float
        Finite common starting guess in normalized units.
    response_scale : float
        Positive finite unit factor for a. The scaled guess must remain finite.

    Returns
    -------
    Benchmark
        Problem and starting values in the declared response units.

    Raises
    ------
    ValueError
        A parameter is outside its domain.
    """
    if not 0 <= coupling < 1:
        raise ValueError("Use a coupling in [0, 1).")
    if not np.isfinite(response_scale) or response_scale <= 0:
        raise ValueError("Use a positive finite response scale.")
    guess = float(initial_response) * float(response_scale)
    if not np.isfinite(guess):
        raise ValueError("Use a finite starting guess after scaling.")

    def first(u: FloatArray) -> FloatArray:
        """Return the first response in its declared units."""
        return response_scale * ((1 - coupling) * u[:, 0] + coupling * u[:, 1])

    def second(u: FloatArray) -> FloatArray:
        """Convert the incoming response before applying the feedback coefficient."""
        return (1 - coupling) * u[:, 0] + coupling * (u[:, 1] / response_scale)

    x = mdo.Design("x", 2.0, bounds=(0.5, 3.0))
    a = mdo.Output("a", scale=response_scale)
    b = mdo.Output("b")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", first, (x, b), (a,), algebraic=True),
            mdo.Discipline("second", second, (x, a), (b,), algebraic=True),
        ),
        objectives=(mdo.Term(lambda u: u**2, (x,)),),
        inequalities=(mdo.Term(lambda u: 1 - u, (b,)),),
    )
    return problem, {a: guess, b: initial_response}


def branches(initial_response: float = 1.0) -> Benchmark:
    """Select a feedback branch through the starting sign.

    At equilibrium b = 2b/(1 + (b/x)²). The roots are zero and ±x.
    For any nonzero start the iteration preserves the sign. The normalized
    magnitude moves into (0, 1] and then increases to one. Only the positive
    branch can meet b >= 1, giving minimum cost x² = 1.

    Parameters
    ----------
    initial_response : float
        Common initial response in [-3, 3]. Zero selects the unstable root.

    Returns
    -------
    Benchmark
        Two disciplines and starting guesses on the chosen side of zero.

    Raises
    ------
    ValueError
        The starting guess is outside the response bounds.
    """
    if not -3 <= initial_response <= 3:
        raise ValueError("The initial response must lie in [-3, 3].")

    def saturation(u: FloatArray) -> FloatArray:
        """Bound the updated response in magnitude by the positive design."""
        x, b = u[:, 0], u[:, 1]
        return 2 * b / (1 + (b / x) ** 2)

    x = mdo.Design("x", 2.0, bounds=(0.5, 3.0))
    a, b = mdo.Output("a", bounds=(-3, 3)), mdo.Output("b", bounds=(-3, 3))
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("saturation", saturation, (x, b), (a,), algebraic=True),
            mdo.Discipline("return", lambda u: u, (a,), (b,), algebraic=True),
        ),
        objectives=(mdo.Term(lambda u: u**2, (x,)),),
        inequalities=(mdo.Term(lambda u: 1 - u, (b,)),),
    )
    return problem, {a: initial_response, b: initial_response}


def wing(strips: int = 32) -> Benchmark:
    """Minimize the mass of a wing with elastic twist and a required lift.

    The dimensionless spar size s sets both mass and torsional stiffness.
    A lift L produces a mean twist t = L/(2s). Elastic washout reduces the
    section lift to 1.5 - 2rt at span fraction r. Integration gives L = 1.5 - t.
    Thus L = 3s/(2s + 1) reaches one at s = 1. This linear teaching model
    omits stall and stress limits.

    Parameters
    ----------
    strips : int
        Positive count of midpoint samples per span. More strips increase
        aerodynamic work. Every resolution integrates the linear profile exactly
        in real arithmetic.

    Returns
    -------
    Benchmark
        Problem and initial lift and twist estimates.

    Raises
    ------
    TypeError, ValueError
        The strip count is invalid.
    """
    count = validate_integer(strips, "strips", minimum=1)
    span = (np.arange(count, dtype=float) + 0.5) / count

    def aerodynamics(u: FloatArray) -> FloatArray:
        """Integrate the section lift independently for each trial twist."""
        return (1.5 - 2 * u[:, :1] * span).mean(axis=1)

    size = mdo.Design("spar", 2.0, bounds=(0.75, 3.0))
    lift, twist = mdo.Output("lift"), mdo.Output("twist", scale=0.5)
    problem = mdo.Problem(
        (size,),
        (
            mdo.Discipline("aero", aerodynamics, (twist,), (lift,), algebraic=True),
            mdo.Discipline(
                "structure",
                lambda u: u[:, 1] / (2 * u[:, 0]),
                (size, lift),
                (twist,),
                algebraic=True,
            ),
        ),
        objectives=(mdo.Term(lambda u: u, (size,)),),
        inequalities=(mdo.Term(lambda u: 1 - u, (lift,)),),
    )
    return problem, {lift: 1.5, twist: 0.0}


def loops() -> Benchmark:
    """Connect two feedback groups by one feed-forward response.

    The first group copies x at equilibrium. The second copies b. Thus
    d >= 1 implies x >= 1. Reversing the declaration order of the groups
    makes the required analysis order visible.

    Returns
    -------
    Benchmark
        Four disciplines, one shared design and zero starting guesses.
    """

    def blend(u: FloatArray) -> FloatArray:
        """Give the upstream input three times the weight of the feedback."""
        return 0.75 * u[:, 0] + 0.25 * u[:, 1]

    x = mdo.Design("x", 2.0, bounds=(0.5, 3.0))
    a, b, c, d = (mdo.Output(name) for name in "abcd")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("third", blend, (b, d), (c,), algebraic=True),
            mdo.Discipline("fourth", blend, (b, c), (d,), algebraic=True),
            mdo.Discipline("first", blend, (x, b), (a,), algebraic=True),
            mdo.Discipline("second", blend, (x, a), (b,), algebraic=True),
        ),
        objectives=(mdo.Term(lambda u: u**2, (x,)),),
        inequalities=(mdo.Term(lambda u: 1 - u, (d,)),),
    )
    return problem, {a: 0.0, b: 0.0, c: 0.0, d: 0.0}
