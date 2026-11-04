# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compute the axial stiffness of two parallel bars whose cross-sectional area varies along them.

A design row holds sampled cross-sectional areas at equally spaced points of two bars.
:func:`two_bar_continuous_area_stiffness` rebuilds each area distribution, integrates the axial
compliance of each bar, and adds the two bar stiffnesses. The design variables are therefore a
sampled property distribution, not one value per bar. The number of samples per bar sets the
dimension of each component, so the model is a natural many-variable test case for component
solution spaces.

:func:`run` runs the default study
of this example. That study uses one area value per bar, 32 samples per
iteration, two iterations per phase, 50 integration points, and a stiffness within 10 percent of the
initial design. The function searches a box solution space and two component solution spaces, one
with planar trimming and one with corner removal. Then it checks each returned region with 64
independent validation draws (:func:`designoptpy.sso.estimate_solution_space_purity`). Running the
module prints the normalized measure of each returned region and its validation purity with a 95
percent Wilson interval. Importing the module runs no search.

Supported numeric domain: ordinary engineering magnitudes in double precision. The formulas use
their plain form. A bar compliance that leaves the positive finite range raises ValueError.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from designoptpy.core.arrays import ImmutableArrayRecord, as_samples, as_vector
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    LeannessPolicy,
    MappingEvaluator,
    PlanarRegion,
    SolutionSpacePurityEstimate,
    estimate_solution_space_purity,
    optimize_box,
    optimize_components,
)

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousAreaSearch(ImmutableArrayRecord):
    """Store one search of solution spaces of the continuous-area study.

    Attributes
    ----------
    method : str
        ``"box"`` for the box search, ``"planar"`` for planar-trimming components, or
        ``"corner"`` for corner-removal components.
    result : BoxOptimizationResult or ComponentOptimizationResult
        Complete search result, including the returned region and the iteration history.
    normalized_measure : float or None
        Returned measure divided by the volume of the design space, in ``[0, 1]``. ``None``
        means that the search reported no final measure.
    validation : SolutionSpacePurityEstimate or None
        Independent validation evidence of the returned region. It holds the draw counts, the
        in-region designs and their acceptance labels, the empirical purity, and its 95
        percent Wilson interval. ``None`` when :func:`run` received ``validation_samples=0``.
        The purity and its interval are ``None`` when no draw entered the region.
    """

    method: str
    result: BoxOptimizationResult | ComponentOptimizationResult
    normalized_measure: float | None
    validation: SolutionSpacePurityEstimate | None


def two_bar_continuous_area_stiffness(
    designs: ArrayLike, system_parameters: ArrayLike
) -> FloatArray:
    """Return the total axial stiffness of two parallel bars with sampled area distributions.

    Each bar has a cross-sectional area that varies along its length and a constant Young's
    modulus. The function rebuilds each area distribution from its samples, integrates the
    axial compliance ``1/(E*A)`` along each bar, and adds the reciprocal compliances of the
    two bars.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2 * n_divisions)
        Positive finite cross-sectional areas. The first ``n_divisions`` columns are the
        samples of bar one at equally spaced points from its start to its end. The remaining
        columns are the samples of bar two. The column count must be even and at least two.
    system_parameters : array_like of shape (5,)
        Positive finite ``[L1, L2, E1, E2, n]``. These are the two bar lengths, the two
        Young's moduli, and the number ``n`` of integration points per bar. ``n`` must be an
        integer of at least two.

    Returns
    -------
    ndarray of shape (n_samples,)
        Total parallel axial stiffness ``k1 + k2``. With lengths in metres, areas in square
        metres, and moduli in pascals, the stiffness is in newtons per metre. Other
        consistent units are supported.

    Raises
    ------
    ValueError
        If the designs are not a finite real matrix with an even, positive number of
        positive columns. Also if a system parameter is not positive and finite, or if ``n``
        is not an integer of at least two. Also if a bar compliance is not positive and
        finite, or if the total stiffness is not finite.

    Notes
    -----
    The steps for each bar of each design are:

    1. The function places the ``n_divisions`` area samples on
       ``numpy.linspace(0, L, n_divisions)``.
    2. The function rebuilds the area at the ``n`` integration points
       ``numpy.linspace(0, L, n)``. One sample gives a constant area. Two or more samples use
       piecewise cubic Hermite interpolation.
    3. The function integrates the compliance ``c = integral of 1/(E*A(x)) dx`` with the
       trapezoidal rule.
    4. The function returns ``1/c1 + 1/c2``.

    Under an axial force ``F``, a bar section of length ``dx`` and area ``A(x)`` extends by
    ``F*dx/(E*A(x))``. The total extension is therefore ``F*c``. Compliance is the extension
    per unit force, and its reciprocal is the bar stiffness. Parallel bars share one
    extension, so their forces, and therefore their stiffnesses, add.

    Piecewise cubic Hermite interpolation (PCHIP) joins the samples with cubic segments whose
    end slopes preserve the shape of the data. The interpolant creates no new extremum between
    samples, so positive samples give positive areas and ``1/A`` stays finite. A standard
    cubic spline can overshoot below the smallest sample. With two samples, PCHIP is linear.

    The trapezoidal rule has an error of order ``h**2`` for a smooth integrand with the spacing
    ``h = L/(n - 1)``. Increase ``n`` until the stiffness stops changing. For a linear taper
    from ``A0`` to ``A1``, the exact compliance is ``L*ln(A1/A0)/(E*(A1 - A0))``, and the
    computed value converges to it as ``n`` grows.

    The formulas use their plain form. A product ``E*A`` that underflows to zero, a
    compliance that overflows, or a stiffness that overflows is outside the supported domain.
    The function then raises ValueError instead of returning a zero or infinite stiffness.
    """

    samples = as_samples(designs, name="designs")
    if samples.shape[1] < 2 or samples.shape[1] % 2 != 0 or np.any(samples <= 0.0):
        raise ValueError(
            "designs must hold an even, positive number of positive finite area columns"
        )
    parameters = as_vector(system_parameters, name="system_parameters", size=5)
    if np.any(parameters <= 0.0) or parameters[4] < 2.0 or parameters[4] != np.floor(parameters[4]):
        raise ValueError(
            "system_parameters must be positive finite [L1, L2, E1, E2, n] with integer n >= 2"
        )
    length_1, length_2, modulus_1, modulus_2 = (float(value) for value in parameters[:4])
    point_count = int(parameters[4])
    division_count = samples.shape[1] // 2
    if samples.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    stiffness_1 = _bar_stiffness(samples[:, :division_count], length_1, modulus_1, point_count)
    stiffness_2 = _bar_stiffness(samples[:, division_count:], length_2, modulus_2, point_count)
    # Parallel stiffnesses add. The range check below is the signal for an overflowing
    # reciprocal 1/c or sum.
    with np.errstate(over="ignore"):
        total_stiffness = stiffness_1 + stiffness_2
    if not np.all(np.isfinite(total_stiffness)):
        raise ValueError("total stiffness is outside the finite double range")
    return total_stiffness


def run(
    *,
    divisions: int = 1,
    samples: int = 32,
    iterations: int = 2,
    seed: int = 4,
    interpolation_points: int = 50,
    validation_samples: int = 64,
    results_folder: str | Path | None = None,
) -> tuple[ContinuousAreaSearch, ...]:
    """Search box, planar-trimming, and corner-removal solution spaces and validate each region.

    Both bars have length 1 m and Young's modulus 45 GPa. Every area variable lies in
    ``[0.001, 1]`` square metres, and the initial design is the center of this design space.
    A design is acceptable when its stiffness lies within 10 percent of the initial stiffness.
    The component searches treat the area samples of each bar as one component. After each
    search, :func:`designoptpy.sso.estimate_solution_space_purity` checks the returned region
    with ``validation_samples`` independent uniform draws. The three checks evaluate at most
    ``3 * validation_samples`` additional model rows.

    Parameters
    ----------
    divisions : int, default=1
        Positive number of area samples per bar. The design space has ``2 * divisions``
        variables.
    samples : int, default=32
        Positive number of samples per iteration in both phases. The component searches also
        use ``samples`` to ``2 * samples`` padding rows.
    iterations : int, default=2
        Nonnegative number of iterations of each phase, exploration and consolidation.
    seed : int, default=4
        Nonnegative seed of the random generator. Each search starts a new generator from this
        seed.
    interpolation_points : int, default=50
        Integration points per bar, an integer of at least two.
    validation_samples : int, default=64
        Nonnegative number of independent validation draws for each returned region. ``0``
        skips the check, and every ``validation`` is ``None``.

    results_folder : str | pathlib.Path | None, default=None
        Optional run root. A timestamped ``continuous_area_stiffness`` folder records
        console output.
        None creates no files. The console prints the run folder when one is created.

    Returns
    -------
    tuple of ContinuousAreaSearch
        The box, planar, and corner searches, in this order, each with its validation
        evidence.

    Raises
    ------
    ValueError
        If a setting is outside its domain.

    Notes
    -----
    Every search uses the growth rate 0.02, a fixed number of iterations, and no leanness
    step. Each search starts its own generator from the same
    seed, so all methods begin from the same random numbers. This technique is called common
    random numbers. It makes the method comparison less sensitive to the draws.

    With one area value per bar, the stiffness is ``45e9*(A1 + A2)``. The acceptable designs
    therefore form a band ``0.9*1.001 <= A1 + A2 <= 1.1*1.001`` between two parallel lines.
    A box must fit inside this band, so its measure stays small. Each component then holds one
    variable, so every component region is an interval and every method returns a box. Set
    ``divisions`` above one to give the planar and corner geometries room to differ. The
    returned regions are candidates supported by finite samples. They do not prove that every
    design inside them is acceptable.

    The validation is the independent quality signal of each returned region. It draws
    designs uniformly from a sampling box and keeps the draws inside the region. This step is
    called rejection sampling. It evaluates the kept draws once and reports the accepted
    fraction, the empirical purity, with a 95 percent Wilson score interval. For the box
    search, the region and the sampling box are the returned box. For a component search, the
    region is the product of the returned component regions. Its sampling box joins the
    sampling box of each component region in layout order. Each method starts a new
    validation generator from ``(seed + 104729) % 2**32``. All methods are therefore checked
    with common random numbers, and the validation draws stay apart from the search draws.

    Limits: a finite sample estimates the purity; it does not prove it. A small region inside
    a large sampling box receives few draws, so its interval is wide. When no draw enters the
    region, the purity and its interval are ``None``.
    """

    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            folder_name="continuous_area_stiffness", results_folder=Path(results_folder)
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}")
        for name, value, minimum in (
            ("divisions", divisions, 1),
            ("samples", samples, 1),
            ("iterations", iterations, 0),
            ("seed", seed, 0),
            ("interpolation_points", interpolation_points, 2),
            ("validation_samples", validation_samples, 0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        variable_count = 2 * divisions
        lower = np.full(variable_count, 0.001)
        upper = np.ones(variable_count)
        initial = (lower + upper) / 2.0
        parameters = np.array([1.0, 1.0, 45e9, 45e9, float(interpolation_points)])

        def stiffness(designs: FloatArray) -> FloatArray:
            """Return the stiffness of each design as one performance column.

            Parameters
            ----------
            designs : FloatArray
                Positive finite area matrix of shape (n_samples, 2 * divisions), one row per two-bar
                design.

            Returns
            -------
            FloatArray
                Total parallel stiffness as an (n_samples, 1) performance matrix, in newtons per
                metre.
                The captured system parameters set bar lengths, moduli, and integration-point count.
            """
            return two_bar_continuous_area_stiffness(designs, parameters)[:, None]

        initial_stiffness = float(stiffness(initial[None, :])[0, 0])
        evaluator = MappingEvaluator(
            stiffness,
            performance_lower=0.9 * initial_stiffness,
            performance_upper=1.1 * initial_stiffness,
        )
        design_space = Box(lower, upper)
        volume = float(np.prod(upper - lower))
        layout = ComponentLayout(
            (np.arange(divisions), divisions + np.arange(divisions)), dimension=variable_count
        )

        # The estimator requires a Python int; the settings check above also accepts numpy integers.
        validation_count = int(validation_samples)

        def validation_generator() -> np.random.Generator:
            """Return a new validation generator with the same seed for every method.

            No inputs.

            Returns
            -------
            np.random.Generator
                Fresh generator seeded with (seed + 104729) % 2**32.
                Each method receives equal validation draws independently of its search generator.
            """
            return np.random.default_rng((seed + 104729) % 2**32)

        box = optimize_box(
            evaluator,
            initial,
            design_space,
            options=BoxSsoOptions(
                number_samples=samples,
                maximum_exploration_iterations=iterations,
                maximum_consolidation_iterations=iterations,
                fixed_exploration_iterations=True,
                fixed_consolidation_iterations=True,
                growth_rate=0.02,
                apply_leanness=LeannessPolicy.NEVER,
            ),
            rng=np.random.default_rng(seed),
        )
        # Validate the box with fresh draws from the box itself.
        box_validation = estimate_solution_space_purity(
            evaluator,
            box.candidate_box,
            box.candidate_box,
            validation_count,
            rng=validation_generator(),
        )
        searches = [
            ContinuousAreaSearch("box", box, _normalized(box.final_measure, volume), box_validation)
        ]
        for method, factory in (("planar", PlanarRegion), ("corner", CornerRemovalRegion)):
            component = optimize_components(
                evaluator,
                initial,
                design_space,
                layout,
                options=ComponentSsoOptions(
                    candidate_factories=factory,
                    minimum_padding=samples,
                    maximum_padding=2 * samples,
                    number_samples=samples,
                    maximum_exploration_iterations=iterations,
                    maximum_consolidation_iterations=iterations,
                    fixed_exploration_iterations=True,
                    fixed_consolidation_iterations=True,
                    growth_rate=0.02,
                    apply_leanness=LeannessPolicy.NEVER,
                ),
                rng=np.random.default_rng(seed),
            )
            # Validate the product of the component regions. The draws come from the full-design
            # box that joins the sampling box of each component region in layout order.
            regions = cast(tuple[CandidateRegion, ...], component.candidate_regions)
            validation_lower = np.empty(variable_count)
            validation_upper = np.empty(variable_count)
            for region, indices in zip(regions, layout.indices, strict=True):
                validation_lower[indices] = region.sampling_box.lower
                validation_upper[indices] = region.sampling_box.upper
            component_validation = estimate_solution_space_purity(
                evaluator,
                regions,
                Box(validation_lower, validation_upper),
                validation_count,
                component_layout=layout,
                rng=validation_generator(),
            )
            searches.append(
                ContinuousAreaSearch(
                    method,
                    component,
                    _normalized(component.final_measure, volume),
                    component_validation,
                )
            )
        if archive is not None:
            for search in searches:
                print(f"{search.method}: normalized measure {search.normalized_measure}")
                if search.validation is not None:
                    print(
                        f"{search.method}: validation purity {search.validation.empirical_purity}"
                    )
        return tuple(searches)


def _bar_stiffness(
    areas: FloatArray, length: float, modulus: float, point_count: int
) -> FloatArray:
    """Return the axial stiffness of one bar for each row of sampled areas.

    Parameters
    ----------
    areas : ndarray of shape (n_samples, n_divisions)
        Positive area samples at ``numpy.linspace(0, length, n_divisions)``.
    length, modulus : float
        Positive bar length and Young's modulus.
    point_count : int
        Number of integration points, at least two.

    Returns
    -------
    ndarray of shape (n_samples,)
        Reciprocal of the trapezoidal compliance ``integral of 1/(modulus*A(x)) dx``.

    Raises
    ------
    ValueError
        If a compliance is not positive and finite.
    """

    positions = np.linspace(0.0, length, point_count)
    if areas.shape[1] == 1:
        fine_areas = np.repeat(areas, point_count, axis=1)
    else:
        sample_positions = np.linspace(0.0, length, areas.shape[1])
        fine_areas = PchipInterpolator(sample_positions, areas, axis=1)(positions)
    # The range check below is the signal for an underflowing E*A or an overflowing compliance.
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        compliance: FloatArray = trapezoid(1.0 / (modulus * fine_areas), positions, axis=1)
    if not np.all(np.isfinite(compliance) & (compliance > 0.0)):
        raise ValueError("bar compliance is outside the positive finite double range")
    # A subnormal compliance gives an infinite reciprocal; the caller checks the total.
    with np.errstate(over="ignore"):
        return 1.0 / compliance


def _normalized(measure: float | None, volume: float) -> float | None:
    """Divide a returned measure by the design-space volume, keeping ``None`` as unavailable.

    Parameters
    ----------
    measure : float | None
        Nonnegative region measure, or None when the geometry cannot supply a measure.
    volume : float
        Positive finite design-space volume in the same dimensional units.

    Returns
    -------
    float | None
        Dimensionless measure/volume ratio, or None when measure is unavailable.
    """
    return None if measure is None else float(measure) / volume


if __name__ == "__main__":
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the searches run.
    logging.basicConfig(level=logging.INFO)
    for search in run():
        measure = "unavailable" if search.normalized_measure is None else search.normalized_measure
        print(f"{search.method}: normalized measure {measure}")
        validation = search.validation
        if validation is None:
            print(f"{search.method}: no validation")
        elif validation.empirical_purity is None:
            print(f"{search.method}: no validation draw entered the region")
        else:
            print(
                f"{search.method}: validation purity {validation.empirical_purity:.3f} from "
                f"{validation.in_region_count} in-region draws, 95 percent Wilson interval "
                f"{validation.purity_interval}"
            )
