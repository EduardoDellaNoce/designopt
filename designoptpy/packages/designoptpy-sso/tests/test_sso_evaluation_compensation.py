# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the compensation evaluator and its optimizer adapter.

Compensation splits each design into fixed A-space coordinates and adjustable B-space coordinates.
For each A-space row, the evaluator searches B space for a design that satisfies the
requirements. A path order sets the sequence in which the A-space rows are processed.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Never

import numpy as np
import pytest
from numpy.typing import NDArray

from designoptpy.core import DesignEvaluation, DesignEvaluator, deficit_to_label_score
from designoptpy.core.arrays import FloatArray
from designoptpy.sso import (
    CompensationEvaluationMetadata,
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationScoring,
    MultiFidelityEvaluator,
    scipy_compensation_optimizer,
)


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column sum(samples**2, axis=1) - 0.5 and an empty physical matrix,
            with one row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Create aligned constant deficit columns.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and one physical column equal to +1, with one row
            per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _constant(samples: np.ndarray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite real design matrix with one design per row.

    Returns
    -------
    DesignEvaluation
        One performance column equal to -1 and an empty physical matrix, with one row per
        design.

    Notes
    -----
    Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
    physical matrix means no physical requirements. Positive infinity marks model rejection.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _quadratic(samples: np.ndarray) -> DesignEvaluation:
    """Return the literal quadratic deficit with a neutral requirement.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite real design matrix with one design per row.

    Returns
    -------
    DesignEvaluation
        Two performance columns: B**2 + 1 and the inactive deficit -inf. The physical matrix
        has zero columns; B is coordinate one.

    Notes
    -----
    Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
    physical matrix means no physical requirements. Positive infinity marks model rejection.
    """
    performance = np.column_stack((samples[:, 1] ** 2 + 1, np.full(len(samples), -np.inf)))
    return DesignEvaluation(performance, np.empty((len(samples), 0)))


def _compensation(
    base: DesignEvaluator | Callable[[FloatArray], DesignEvaluation], **options: object
) -> CompensationEvaluator:
    """Keep coordinate zero fixed in A space and adjust coordinate one in B space.

    Parameters
    ----------
    base : DesignEvaluator | Callable[[FloatArray], DesignEvaluation]
        Base design evaluator or evaluation callable for full A/B design rows.
    **options : object
        Keyword options forwarded to the selected controlled collaborator.

    Returns
    -------
    CompensationEvaluator
        Evaluator that keeps A coordinate zero fixed and adjusts B coordinate one within [0,
        1].

    Notes
    -----
    The B-space search starts at the literal 0.2. The Boolean role mask selects fixed A
    coordinates.
    """
    return CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=np.array([0.2]),
        use_b_space_center=False,
        use_closest_evaluated=False,
        **options,
    )


def test_constructor_partitions_full_space_inputs() -> None:
    """Full-design bounds, initial design, and components split into A/B space.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents full-design inputs from mixing fixed A and adjustable B coordinates.

    A-space columns zero and two remain fixed by the caller. B-space column one can change
    within its bounds. Its compensation search starts at the supplied value. The Boolean
    mask assigns these coordinate roles before checking their independent inputs.
    """

    class CountingEvaluator:
        """Return one zero performance deficit per row for controlled model-work accounting."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a boundary-satisfying zero performance deficit for every full design row.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One zero performance column and an empty physical matrix, with one row per full
                design.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                np.zeros((samples.shape[0], 1)),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = CompensationEvaluator(
        CountingEvaluator(),
        np.array([True, False, True]),
        np.array([0.0, -1.0, 10.0]),
        np.array([2.0, 1.0, 20.0]),
        b_space_initial_design=np.array([1.0, 0.25, 15.0]),
        component_index=[[0, 1], [2]],
    )
    np.testing.assert_allclose(evaluator.a_space_lower_bound, [0.0, 10.0])
    np.testing.assert_allclose(evaluator.a_space_upper_bound, [2.0, 20.0])
    np.testing.assert_allclose(evaluator.a_space_initial_design, [1.0, 15.0])
    assert evaluator.a_space_component_index == ((0,), (1,))
    np.testing.assert_allclose(evaluator.b_space_lower_bound, [-1.0])
    np.testing.assert_allclose(evaluator.b_space_upper_bound, [1.0])
    np.testing.assert_allclose(evaluator.b_space_initial_design, [0.25])

    b_space_only = CompensationEvaluator(
        CountingEvaluator(),
        np.array([True, False, True]),
        np.array([0.0, -1.0, 10.0]),
        np.array([2.0, 1.0, 20.0]),
        b_space_initial_design=np.array([0.25]),
    )
    assert b_space_only.a_space_initial_design is None
    assert b_space_only.a_space_component_index == ()


def test_component_index_remapping_drops_b_space_and_empty_components() -> None:
    """A-space conversion discards B-space columns and emptied components.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents B columns or empty components from surviving A-space index remapping.
    """

    class CountingEvaluator:
        """Return one zero performance deficit per row for the work-limit regression."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a boundary-satisfying zero performance deficit for every full design row.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One zero performance column and an empty physical matrix, with one row per full
                design.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                np.zeros((samples.shape[0], 1)),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = CompensationEvaluator(
        CountingEvaluator(),
        np.array([True, False, True, False, True]),
        np.zeros(5),
        np.ones(5),
        component_index=[[1, 3], [0, 4], [2]],
    )
    assert evaluator.a_space_component_index == ((0, 2), (1,))

    with pytest.raises(ValueError, match="component indices"):
        CompensationEvaluator(
            CountingEvaluator(),
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            component_index=[[0, 2]],
        )


@pytest.mark.parametrize(
    "option,value",
    [
        ("b_space_initial_design", [np.nan]),
        ("additional_initial_designs", [[np.inf]]),
        ("precomputed_optimal_sample", [[0.0, np.nan]]),
        ("component_index", [[0.5]]),
    ],
)
def test_compensation_rejects_invalid_initial_data(
    option: str, value: list[float] | list[list[float]]
) -> None:
    """Invalid initial numerical state fails before any model computation.

    Parameters
    ----------
    option : str
        Constructor option name whose deliberately invalid value must fail validation.
    value : list
        Nonfinite initial-design coordinates or a noninteger component index.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid initial state from reaching compensation model work.
    """
    options: dict[str, list[float] | list[list[float]]] = {option: value}
    with pytest.raises(ValueError, match=option):
        CompensationEvaluator(_Deficits(), [True, False], [0, 0], [1, 1], **options)


@pytest.mark.parametrize("source", ["given", "additional", "cached", "current"])
def test_compensation_rejects_outside_starts(source: str) -> None:
    """Every start source rejects outside B values instead of silently clipping.

    Parameters
    ----------
    source : str
        B-start source: configured, additional, cached, or current full-space input.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents outside B starts from being silently clipped into the domain.
    """
    options: dict[str, object] = {}
    if source == "given":
        options["b_space_initial_design"] = np.array([2.0])
    elif source == "additional":
        options["additional_initial_designs"] = np.array([[2.0]])
    elif source == "cached":
        options["precomputed_optimal_sample"] = np.array([[0.4, 2.0]])
    else:
        options["accept_full_space_sample"] = True
    with pytest.raises(ValueError, match="B-space bounds"):
        evaluator = CompensationEvaluator(_quadratic, [True, False], [0, 0], [1, 1], **options)
        evaluator.evaluate(np.array([[0.4, 2.0]]) if source == "current" else np.array([[0.4]]))


@pytest.mark.parametrize("full_input", [False, True])
def test_compensation_full_bounds_reject_outside_a_before_base_work(full_input: bool) -> None:
    """Full-design domains constrain caller-fixed A coordinates in either input form.

    Parameters
    ----------
    full_input : bool
        Whether the caller supplies a full A/B row instead of only fixed A coordinates.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents outside fixed A coordinates from reaching the base evaluator.

    A remains fixed by the caller. B can change during compensation, but cannot admit an
    outside A row.
    """

    def unexpected(samples: np.ndarray) -> Never:
        """Fail if an outside A row reaches the expensive model boundary.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("base work for outside A")

    evaluator = _compensation(unexpected, accept_full_space_sample=full_input)
    rows = [[1.01, 0.2]] if full_input else [[1.01]]
    with pytest.raises(ValueError, match="A-space"):
        evaluator.evaluate(np.asarray(rows))


def test_compensation_accepts_exact_a_boundaries_and_b_only_domain() -> None:
    """Inclusive full A boundaries and undeclared A bounds use deliberate policies.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents exact A boundaries or undeclared A domains from being rejected.
    """
    result = _compensation(_constant).evaluate(np.array([[0.0], [1.0]]))
    assert np.all(result.performance_deficit < 0)
    b_only = CompensationEvaluator(_constant, [True, False], [0.2], [0.2])
    assert np.all(b_only.evaluate(np.array([[100.0]])).performance_deficit < 0)


def test_b_only_bounds_keep_a_domain_unavailable_and_support_fixed_b() -> None:
    """An unrelated A domain is optional, and fixed B coordinates are usable.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents fixed B coordinates from requiring an unrelated A domain.
    """
    evaluator = CompensationEvaluator(
        _quadratic,
        [True, False],
        [0.2],
        [0.2],
        maximum_optimizations=1,
        save_b_space_optimal=True,
    )
    assert evaluator.a_space_lower_bound is None
    assert evaluator.a_space_upper_bound is None
    result = evaluator.evaluate(np.array([[100.0]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)


def test_compensation_full_space_requires_opt_in() -> None:
    """Reject full A/B design rows unless full-space input is explicitly enabled.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents full-space input from bypassing its explicit opt-in policy.

    The ordinary evaluator input contains only fixed A coordinates. An explicit option is
    needed to interpret extra B columns.
    """
    evaluator = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
    )
    with pytest.raises(ValueError, match="full-space"):
        evaluator.evaluate(np.zeros((1, 2)))


@pytest.mark.parametrize(
    ("lower", "upper", "center"),
    [(1e308, 1.1e308, 1.05e308), (-1.1e308, -1e308, -1.05e308), (-1e308, 1e308, 0.0)],
)
def test_compensation_midpoint_remains_finite_at_extreme_bounds(
    lower: float,
    upper: float,
    center: float,
) -> None:
    """Use a finite affine midpoint even when naive bound sums or spans overflow.

    Parameters
    ----------
    lower : float
        Finite lower bound or vector of lower coordinate bounds.
    upper : float
        Finite upper bound or vector of upper coordinate bounds.
    center : float
        Analytically expected finite midpoint of the extreme B interval.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents extreme bounds from producing a nonfinite default B midpoint.
    """
    result = CompensationEvaluator(
        _constant,
        [True, False],
        [0, lower],
        [1, upper],
        use_closest_evaluated=False,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert result.metadata.b_space_optimal[0, 0] == pytest.approx(center, rel=1e-14, abs=1e-12)


def test_no_enabled_compensation_start_is_rejected() -> None:
    """Disabling every initial-design source rejects compensation work.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents compensation from inventing starts when every source is disabled.
    """

    class TargetEvaluator:
        """Accept B coordinates within 1e-8 of 0.1 to test compensation start ordering."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |B - 0.1| - 1e-8, with no physical requirements.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column abs(B - 0.1) - 1e-8 and no physical requirements; B is
                coordinate one.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                (np.abs(samples[:, 1] - 0.1) - 1e-8)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    no_starts = CompensationEvaluator(
        TargetEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
    )
    with pytest.raises(ValueError, match="no B-space initial design"):
        no_starts.evaluate(np.array([[0.5]]))


def test_sample_and_given_initial_design_sources_are_independent() -> None:
    """Full-row B values and configured B starts can be enabled separately.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents sample-provided and configured B starts from sharing enable controls.

    A is the caller-fixed coordinate. B is the coordinate adjusted during compensation.
    """

    class TargetEvaluator:
        """Accept B coordinates within 1e-8 of the constructor target to test start reuse."""

        def __init__(self, target: float) -> None:
            """Store the finite target B coordinate used by the absolute-distance requirement.

            Parameters
            ----------
            target : float
                Finite B-coordinate target of the absolute-distance requirement.

            Returns
            -------
            None
                No return value.
            """
            self.target = target

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |B - target| - 1e-8 for each supplied full design row.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column abs(B - self.target) - 1e-8 and no physical requirements; B
                is coordinate one.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                (np.abs(samples[:, 1] - self.target) - 1e-8)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    sample = CompensationEvaluator(
        TargetEvaluator(0.25),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        b_space_initial_design=np.array([0.9]),
        accept_full_space_sample=True,
        use_sample_current=True,
        use_given_initial=False,
        use_b_space_center=False,
        use_closest_evaluated=False,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.4, 0.25]]))
    assert isinstance(sample.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(sample.metadata.b_space_optimal, [[0.25]])
    np.testing.assert_array_equal(sample.metadata.number_initial_evaluations, [1])

    given = CompensationEvaluator(
        TargetEvaluator(0.7),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        b_space_initial_design=np.array([0.7]),
        accept_full_space_sample=True,
        use_sample_current=False,
        use_given_initial=True,
        use_b_space_center=False,
        use_closest_evaluated=False,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.4, 0.25]]))
    assert isinstance(given.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(given.metadata.b_space_optimal, [[0.7]])
    np.testing.assert_array_equal(given.metadata.number_initial_evaluations, [1])


def test_precomputed_nearest_start_retains_target_and_count() -> None:
    """Nearest precomputed B witnesses avoid unnecessary initial work.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nearest precomputed witnesses from losing their B value or work count.
    """

    class TargetEvaluator:
        """Accept B coordinates within 1e-8 of 0.1 to expose duplicate-start handling."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return |B - 0.1| - 1e-8 for each supplied full design row.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column abs(B - 0.1) - 1e-8 and no physical requirements; B is
                coordinate one.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                (np.abs(samples[:, 1] - 0.1) - 1e-8)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    cached = CompensationEvaluator(
        TargetEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        precomputed_optimal_sample=np.array([[0.0, 0.1], [1.0, 0.9]]),
        use_given_initial=False,
        use_b_space_center=False,
        maximum_closest_evaluated=1,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.05]]))
    assert isinstance(cached.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(cached.metadata.b_space_optimal, [[0.1]])
    np.testing.assert_array_equal(cached.metadata.number_initial_evaluations, [1])


def test_additional_start_flag_is_independent_and_accepted_initials_cache_with_bound() -> None:
    """Start disabling and bounded accepted-witness reuse have independent controls.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents disabled starts or cache limits from changing accepted-witness reuse.
    """

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfying literal requirement.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and an empty physical matrix, with one row per
            design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    evaluator = _compensation(
        good,
        additional_initial_designs=np.array([[0.8]]),
        use_additional_initial=False,
        append_new_closest=True,
        maximum_cached_designs=2,
    )
    result = evaluator.evaluate(np.array([[0.1], [0.3], [0.5]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1, 1, 1])
    assert evaluator.precomputed_optimal_sample.shape[0] <= 2
    assert evaluator.precomputed_optimal_sample.shape[0] > 0
    np.testing.assert_allclose(evaluator.precomputed_optimal_sample[:, 1], 0.2, atol=1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] >= 0.1 - 1e-12)
    assert np.all(evaluator.precomputed_optimal_sample[:, 0] <= 0.5 + 1e-12)


def _b_target(target: float) -> Callable[[np.ndarray], DesignEvaluation]:
    """Return a base evaluator accepting B within 1e-8 of the supplied target.

    Parameters
    ----------
    target : float
        Finite B-coordinate target of the absolute-distance requirement.

    Returns
    -------
    callable
        Full-design evaluator accepting the closed B band [target - 1e-8, target + 1e-8],
        where B is the last coordinate.

    Notes
    -----
    The condition |B - target| - 1e-8 <= 0 accepts the closed tolerance band of radius 1e-8,
    not only exact equality.
    """

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return the deficit |B - target| - 1e-8 for each full design row.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column abs(B - target) - 1e-8 and no physical requirements; B is the
            last coordinate.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        deficit = np.abs(samples[:, -1] - target) - 1e-8
        return DesignEvaluation(deficit[:, None], np.empty((len(samples), 0)))

    return evaluate


@pytest.mark.parametrize("normalize, expected", [(True, 0.1), (False, 0.9)])
def test_nearby_witness_distance_uses_normalized_a_coordinates(
    normalize: bool, expected: float
) -> None:
    """In the A box [0, 100] x [0, 1], the witness A = (10, 0) is nearest to the query (0, 0).

    Parameters
    ----------
    normalize : bool
        Whether nearest-witness distances use normalized A coordinates.
    expected : float
        Analytically expected scalar, coordinate values, or score for this parameterized
        case.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents physical units from changing normalized nearest-witness selection.

    Unit coordinates give the distances 0.1 to (10, 0) and 0.9 to (0, 0.9). Physical
    coordinates give 10 and 0.9, so the witness (0, 0.9) would win. One witness start and no
    solver run make the first start the returned design.
    """
    result = CompensationEvaluator(
        _b_target(0.1),
        [True, True, False],
        [0, 0, 0],
        [100, 1, 1],
        precomputed_optimal_sample=np.array([[10.0, 0.0, 0.1], [0.0, 0.9, 0.9]]),
        maximum_closest_evaluated=1,
        maximum_optimizations=0,
        use_given_initial=False,
        use_b_space_center=False,
        a_space_normalize_dimensions=normalize,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.0, 0.0]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[expected]], atol=0)


@pytest.mark.parametrize(
    ("metric", "expected"), [("euclidean", 0.1), ("seuclidean", 0.9), ("mahalanobis", 0.9)]
)
def test_scaled_witness_metrics_use_the_spread_of_the_stored_witnesses(
    metric: str, expected: float
) -> None:
    """The ``seuclidean`` and ``mahalanobis`` statistics come from the stored witnesses.

    Parameters
    ----------
    metric : str
        Distance metric name, or custom geometry-change callback, for the selected
        controlled case.
    expected : float
        Analytically expected scalar, coordinate values, or score for this parameterized
        case.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents query batches from changing stored-witness scaling statistics.

    This is an anisotropic case: the spread differs between the A-space axes. The four
    witnesses spread 0.41 along the first A axis and 0.057 along the second. From the
    query A = (0.5, 0.5), the witness (0.5, 0.58) is 0.08 away, and the witness (0.6, 0.5)
    is 0.1 away. Euclidean distance therefore selects the late value 0.1.

    Scaled by the witness spread, these distances are 1.40 and 0.24 standard deviations
    (Mahalanobis: 1.91 and 0.33), so both scaled metrics select 0.9. The other batch rows
    (0.4, 0) and (0.7, 1) widen the second-axis spread. Suppose the statistics came from
    the batch and the witnesses together. The scaled distances would then be about 0.27
    and 0.33 (Mahalanobis: 0.30 and 0.35), and the scaled metrics would also select 0.1.
    """
    witnesses = np.array([[0.5, 0.58, 0.1], [0.6, 0.5, 0.9], [1.0, 0.55, 0.5], [0.0, 0.45, 0.3]])
    result = CompensationEvaluator(
        _constant,
        [True, True, False],
        [0, 0, 0],
        [1, 1, 1],
        precomputed_optimal_sample=witnesses,
        maximum_closest_evaluated=1,
        maximum_optimizations=0,
        use_given_initial=False,
        use_b_space_center=False,
        a_space_distance_metric=metric,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5, 0.5], [0.4, 0.0], [0.7, 1.0]]))
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(result.metadata.b_space_optimal[0], [expected], atol=0)


def test_additional_start_precedes_the_b_space_center() -> None:
    """With the deficit -B on B in [0, 1], both the additional start 0.75 and the center 0.5
    satisfy the requirement. The first satisfying start stops the search, and the additional
    start comes before the generic center.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the generic B center from taking priority over an additional start.
    """

    def negative_b(samples: np.ndarray) -> DesignEvaluation:
        """Return the satisfied deficit -B for each full design row.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column -B and no physical requirements; B is coordinate one.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(-samples[:, 1:2], np.empty((len(samples), 0)))

    result = CompensationEvaluator(
        negative_b,
        [True, False],
        [0, 0],
        [1, 1],
        additional_initial_designs=np.array([[0.75]]),
        use_closest_evaluated=False,
        save_b_space_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.5]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.75]], atol=0)
    np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [1])


def test_default_store_keeps_every_supplied_witness_and_a_cap_acts_after_the_call() -> None:
    """The default keeps all 1025 supplied rows, one more than the former 1024-row cap.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents default truncation or premature caps from discarding supplied witnesses.

    With ``maximum_cached_designs=0``, the supplied witness still supplies the satisfying
    start B = 0.1 during the call. The cap empties only the store persisted after the call.
    """
    witnesses = np.column_stack((np.linspace(0.0, 1.0, 1025), np.full(1025, 0.1)))
    kept = CompensationEvaluator(
        _constant, [True, False], [0, 0], [1, 1], precomputed_optimal_sample=witnesses
    ).precomputed_optimal_sample
    assert kept is not None
    np.testing.assert_array_equal(kept, witnesses)
    evaluator = CompensationEvaluator(
        _b_target(0.1),
        [True, False],
        [0, 0],
        [1, 1],
        precomputed_optimal_sample=np.array([[0.0, 0.1]]),
        use_given_initial=False,
        use_b_space_center=False,
        append_new_closest=True,
        maximum_cached_designs=0,
        save_b_space_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.05]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.1]], atol=0)
    assert evaluator.precomputed_optimal_sample is None


@pytest.mark.parametrize("noisy, expected", [(False, 1), (True, 3)])
def test_compensation_repeat_policy_counts_actual_initial_work(noisy: bool, expected: int) -> None:
    """Repeatable starts deduplicate while explicit noisy repeats remain work.

    Parameters
    ----------
    noisy : bool
        Whether repeated identical starts must count as independent noisy model evaluations.
    expected : int
        Analytically expected scalar, coordinate values, or score for this parameterized
        case.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents deduplication from suppressing explicitly requested noisy repeat work.
    """
    result = _compensation(
        _quadratic,
        additional_initial_designs=np.array([[0.2], [0.2]]),
        noisy_repeats=noisy,
        maximum_optimizations=0,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [expected])


def test_batched_starts_keep_the_selection_counts_and_row_metadata() -> None:
    """One batch per A row gives the per-start results with one base-evaluator call.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The model is row-independent: each row's deficit depends only on that row, and its
    metadata is the row's own B coordinate. With the initial shortcut off, every start is
    evaluated, so the batch evaluates the same designs. The selected designs, scores,
    counts, and selected metadata must equal the per-start path, and each A row then makes
    one base-evaluator call.

    Regression: Batched starts change the selection, the counts, or the retained metadata.
    """

    class Model:
        """Count calls and return a row-independent quadratic deficit with row metadata."""

        def __init__(self) -> None:
            """Start the call counter at zero.

            Returns
            -------
            None
                No return value.
            """
            self.calls = 0

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return (B - A / 2)**2 - 0.01 per row and the B coordinate as metadata.

            Parameters
            ----------
            samples : numpy.ndarray, shape (n, 2)
                Full designs: one A coordinate, then one B coordinate.

            Returns
            -------
            DesignEvaluation
                One performance column, no physical columns, and the B column as metadata.
            """
            self.calls += 1
            deficit = (samples[:, 1] - samples[:, 0] / 2) ** 2 - 0.01
            return DesignEvaluation(
                deficit[:, None], np.empty((samples.shape[0], 0)), samples[:, 1].copy()
            )

    def run(adapter: Callable[[object, int], object] | None) -> tuple[DesignEvaluation, int]:
        """Evaluate three A rows with four additional starts and no solver.

        Parameters
        ----------
        adapter : callable or None
            Per-row metadata adapter, or ``None`` for one call per start.

        Returns
        -------
        tuple[DesignEvaluation, int]
            The compensation result and the number of base-evaluator calls.
        """
        model = Model()
        evaluator = CompensationEvaluator(
            model,
            np.array([True, False]),
            np.zeros(2),
            np.ones(2),
            additional_initial_designs=np.array([[0.1], [0.3], [0.5], [0.7]]),
            do_not_optimize_if_initial_is_valid=False,
            maximum_optimizations=0,
            save_b_space_optimal=True,
            save_base_evaluation_metadata_optimal=True,
            start_batch_row_metadata=adapter,
        )
        return evaluator.evaluate(np.array([[0.2], [0.6], [1.0]])), model.calls

    single, single_calls = run(None)
    batched, batched_calls = run(lambda metadata, row: np.asarray(metadata)[row])
    single_meta = single.metadata
    batched_meta = batched.metadata
    assert isinstance(single_meta, CompensationEvaluationMetadata)
    assert isinstance(batched_meta, CompensationEvaluationMetadata)
    np.testing.assert_array_equal(batched.performance_deficit, single.performance_deficit)
    np.testing.assert_array_equal(batched_meta.b_space_optimal, single_meta.b_space_optimal)
    np.testing.assert_array_equal(
        batched_meta.number_of_evaluations, single_meta.number_of_evaluations
    )
    np.testing.assert_array_equal(
        np.ravel(batched_meta.base_evaluation_metadata_optimal),
        np.ravel(single_meta.base_evaluation_metadata_optimal),
    )
    assert single_calls == int(np.sum(single_meta.number_of_evaluations))
    assert batched_calls == 3


def test_zero_optimization_budget_returns_best_initial_design() -> None:
    """A zero optimizer budget still evaluates and selects all initial starts.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a zero solver budget from skipping initial-design evaluation and selection.
    """

    class ScoreEvaluator:
        """Return the always-positive score 1 + B**2 to exercise unsuccessful compensation."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the strictly positive quadratic performance deficit 1 + B**2.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One strictly positive performance column 1 + B**2 and no physical requirements; B is
                coordinate one.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                (1.0 + samples[:, 1] ** 2)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    result = CompensationEvaluator(
        ScoreEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        additional_initial_designs=np.array([[0.8], [0.2]]),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
        maximum_optimizations=0,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        save_number_initial_evaluations=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(result.performance_deficit, [[1.04]])
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04])
    np.testing.assert_array_equal(result.metadata.number_initial_evaluations, [2])


def test_physical_feasibility_precedes_performance_score() -> None:
    """A feasible candidate wins over an infeasible lower-score candidate.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a better performance rank from overriding physical infeasibility.
    """

    class FeasibilityEvaluator:
        """Prefer B above 0.5 by performance while marking those coordinates physically
        infeasible.
        """

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Favor B > 0.5 in performance while marking those same designs physically infeasible.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                Performance 0.1 for B > 0.5, one otherwise, and physical B - 0.5, each as one column
                per design.

            Notes
            -----
            The physical deficit is B - 0.5. Performance is 0.1 above that boundary and one
            elsewhere.

            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            b_space = samples[:, 1]
            performance = np.where(b_space > 0.5, 0.1, 1.0)[:, None]
            physical = (b_space - 0.5)[:, None]
            return DesignEvaluation(performance, physical)

    result = CompensationEvaluator(
        FeasibilityEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        additional_initial_designs=np.array([[0.8], [0.2]]),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
        maximum_optimizations=0,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]])
    np.testing.assert_allclose(result.performance_deficit, [[1.0]])
    np.testing.assert_allclose(result.physical_feasibility_deficit, [[-0.3]])


def test_best_unsuccessful_optimization_is_retained() -> None:
    """The best unsuccessful optimization retains the smaller literal deficit.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unsuccessful solves from discarding their best evaluated design.
    """

    class ScoreEvaluator:
        """Return the always-positive score 1 + B**2 to test infeasible-result selection."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the strictly positive quadratic performance deficit 1 + B**2.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One strictly positive performance column 1 + B**2 and no physical requirements; B is
                coordinate one.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                (1.0 + samples[:, 1] ** 2)[:, None],
                np.empty((samples.shape[0], 0)),
            )

    def unchanged_optimizer(
        evaluate_b_space: Callable[[np.ndarray], DesignEvaluation],
        initial_design: np.ndarray,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Evaluate the initial B design once and return it without an improvement claim.

        Parameters
        ----------
        evaluate_b_space : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed.
        initial_design : numpy.ndarray
            Finite initial design vector inside the supplied coordinate bounds.
        lower_bound : numpy.ndarray
            Finite vector of lower B-coordinate bounds supplied to the optimizer. Unused by this
            callback.
        upper_bound : numpy.ndarray
            Finite vector of upper B-coordinate bounds supplied to the optimizer. Unused by this
            callback.
        **_ : object
            Additional optimizer keywords, including scoring and repeat policy, deliberately
            ignored by this stub. Unused by this callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        del lower_bound, upper_bound
        evaluated = evaluate_b_space(initial_design)
        score = float(evaluated.performance_deficit[0, 0])
        return CompensationOptimizationStep(initial_design.copy(), evaluated, score)

    optimized = CompensationEvaluator(
        ScoreEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        optimizer=unchanged_optimizer,
        additional_initial_designs=np.array([[0.8], [0.2]]),
        use_closest_evaluated=False,
        use_given_initial=False,
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        maximum_optimizations=2,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert isinstance(optimized.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(optimized.metadata.b_space_optimal, [[0.2]])


def test_compensation_preserves_better_initial_design_after_failed_solver() -> None:
    """A worse unsuccessful solver proposal cannot replace a feasible best result so far.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a worse failed proposal from replacing a feasible initial incumbent.
    """

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Make zero B feasible and unit B violating.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column B - 0.5 and no physical requirements; B is coordinate one.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def worse(
        evaluate_b: Callable[[np.ndarray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **options: object,
    ) -> CompensationOptimizationStep:
        """Return a bounded but inferior candidate with failure diagnostics.

        Parameters
        ----------
        evaluate_b : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        **options : object
            Keyword options forwarded to the selected controlled collaborator. Unused by this
            callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        candidate = np.array([1.0])
        return CompensationOptimizationStep(
            candidate, evaluate_b(candidate), 0.5, {"success": False}
        )

    evaluator = CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=np.array([0.0]),
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        optimizer=worse,
        save_b_space_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    np.testing.assert_allclose(result.performance_deficit, [[-0.5]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.0]], atol=1e-12)


def test_compensation_verifies_stale_solver_evidence_and_counts_every_row() -> None:
    """A false solver witness cannot replace the better analytically known start.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents stale solver evidence from qualifying an unevaluated design or hiding work.
    """
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record actual base rows and return the quadratic controlled test example.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Two performance columns B**2 + 1 and -inf, with no physical requirements. A copy of
            every evaluated design is appended to observed.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        observed.extend(samples.copy())
        return _quadratic(samples)

    def dishonest(
        evaluate_b: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Supply stale good evidence without evaluating the claimed candidate.

        Parameters
        ----------
        evaluate_b : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed. Unused by this callback.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        **_ : object
            Additional optimizer keywords, including scoring and repeat policy, deliberately
            ignored by this stub. Unused by this callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        del evaluate_b, initial, lower, upper
        stale = DesignEvaluation([[-1, -np.inf]], np.empty((1, 0)))
        return CompensationOptimizationStep(np.array([0.9]), stale, -100)

    evaluator = _compensation(
        base,
        optimizer=dishonest,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        append_new_closest=True,
    )
    result = evaluator.evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.04], atol=1e-12)
    assert np.isneginf(result.performance_deficit[0, 1])
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [1.04], atol=1e-12)
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [len(observed)])
    np.testing.assert_allclose(np.asarray(observed)[:, 0], 0.4, atol=1e-12)
    assert np.all((np.asarray(observed)[:, 1] >= 0) & (np.asarray(observed)[:, 1] <= 1))
    assert evaluator.precomputed_optimal_sample is None


def test_compensation_counts_callback_work_and_reuses_final_verification_without_retention() -> (
    None
):
    """Actual row accounting includes solver work while owned verification reuses evidence.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents callback accounting or verification reuse from losing actual model work.
    """
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Count each supplied design row.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Two performance columns B**2 + 1 and -inf, with no physical requirements. A copy of
            every evaluated design is appended to observed.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        observed.extend(samples.copy())
        return _quadratic(samples)

    def solver(
        evaluate_b: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Perform several model queries independently of built-in Python solver counts.

        Parameters
        ----------
        evaluate_b : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        **_ : object
            Additional optimizer keywords, including scoring and repeat policy, deliberately
            ignored by this stub. Unused by this callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        del initial, lower, upper
        evaluate_b(np.array([0.7]))
        result = evaluate_b(np.array([0.1]))
        return CompensationOptimizationStep(np.array([0.1]), result, 999)

    result = _compensation(base, optimizer=solver).evaluate(np.array([[0.4], [0.5]]))
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [3, 3])
    assert sum(result.metadata.number_of_evaluations) == len(observed)
    assert result.metadata.optimization_method_output is None
    assert result.metadata.final_evaluation_source == ("verified", "verified")
    np.testing.assert_allclose(result.performance_deficit[:, 0], [1.01, 1.01], atol=1e-12)


def test_compensation_reuses_known_successful_solver_design_without_new_model_work() -> None:
    """Owned successful evaluation evidence is reused for final result verification.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents final qualification from reevaluating an already-owned successful design.
    """
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record actual rows and satisfy the known compensated design.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and no physical requirements. A copy of every
            evaluated design is appended to observed.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        observed.extend(samples.copy())
        return _constant(samples)

    def solver(
        callback: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Return already evaluated successful evidence for the identical design.

        Parameters
        ----------
        callback : callable
            Callback evaluating a bounded B-space design for captured fixed A coordinates.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        scoring : CompensationScoring
            Compensation scoring policy forwarded by the evaluator. Unused by this callback.
        noisy_repeats : bool
            Whether repeated identical queries must perform fresh model work. Unused by this
            callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        result = callback(initial)
        return CompensationOptimizationStep(initial, result, -1)

    result = _compensation(
        base, optimizer=solver, do_not_optimize_if_initial_is_valid=False
    ).evaluate(np.array([[0.5]]))
    assert len(observed) == 1
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1])
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1])


@pytest.mark.parametrize("nested", [False, True])
def test_compensation_counts_direct_base_rows_for_nested_evaluators(nested: bool) -> None:
    """Compensation counts direct base queries while nested models retain their own work evidence.

    Parameters
    ----------
    nested : bool
        Whether to include an extra compensation layer around the multi-fidelity evaluator.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Keeps direct base-evaluation counts distinct from internal
    low- and high-fidelity calls.
    """
    leaf_rows = [0, 0]

    def low(samples: FloatArray) -> DesignEvaluation:
        """Record independent low-fidelity work at the leaf boundary.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and no physical requirements. The low-fidelity
            leaf-row counter increases by len(samples).

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        leaf_rows[0] += len(samples)
        return _constant(samples)

    def high(samples: FloatArray) -> DesignEvaluation:
        """Record independent high-fidelity work at the leaf boundary.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and no physical requirements. The high-fidelity
            leaf-row counter increases by len(samples).

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        leaf_rows[1] += len(samples)
        return _constant(samples)

    base = MultiFidelityEvaluator(
        low,
        high,
        lambda samples, evaluation: np.ones(len(samples), dtype=bool),
    )
    if nested:
        base = CompensationEvaluator(
            base,
            [True, False],
            [0, 0],
            [1, 1],
            accept_full_space_sample=True,
            use_b_space_center=False,
            use_closest_evaluated=False,
        )
    output = (
        CompensationEvaluator(
            base,
            [True, False],
            [0, 0],
            [1, 1],
            use_closest_evaluated=False,
        )
        .evaluate(np.array([[0.2], [0.8]]))
        .metadata
    )
    np.testing.assert_array_equal(output.number_of_evaluations, [1, 1])
    assert leaf_rows == [2, 2]


def test_custom_score_sign_does_not_turn_violation_into_accepted_witness() -> None:
    """Custom ranking scores never serve as performance satisfaction labels.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents negative custom ranks from caching violating designs as accepted witnesses.
    """

    def negative_bad(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return negative scores for violating candidates on purpose.

        Parameters
        ----------
        deficits : numpy.ndarray
            Signed requirement-deficit matrix with one design per row; nonpositive entries
            satisfy requirements.
        weights : numpy.ndarray
            Per-requirement scoring weights accepted by the callback; None selects policy
            defaults. Unused by this callback.

        Returns
        -------
        numpy.ndarray
            Real vector with one controlled score per deficit or design row, computed by the
            stated formula.
        """
        del weights
        return -np.sum(deficits, axis=1)

    evaluator = _compensation(
        _quadratic,
        maximum_optimizations=0,
        scoring=CompensationScoring(score_bad=negative_bad),
        append_new_closest=True,
        save_performance_score_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-1.04], atol=1e-12)
    assert evaluator.precomputed_optimal_sample is None


def test_satisfying_incumbent_precedes_custom_score_of_violating_solver_candidate() -> None:
    """A full satisfying witness survives a numerically preferred violating result.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a preferred violating rank from replacing a satisfying incumbent.
    """

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Give the initial B=.2 margin-.3 and the solver B=.9 violation.4.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column B - 0.5 and no physical requirements; B is coordinate one.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def good_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Assign an arbitrary positive score to satisfying rows.

        Parameters
        ----------
        deficits : numpy.ndarray
            Signed requirement-deficit matrix with one design per row; nonpositive entries
            satisfy requirements.
        weights : numpy.ndarray
            Per-requirement scoring weights accepted by the callback; None selects policy
            defaults. Unused by this callback.

        Returns
        -------
        numpy.ndarray
            Real vector with one controlled score per deficit or design row, computed by the
            stated formula.
        """
        del weights
        return np.full(len(deficits), 10.0)

    def bad_score(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Assign a smaller arbitrary score to violating rows.

        Parameters
        ----------
        deficits : numpy.ndarray
            Signed requirement-deficit matrix with one design per row; nonpositive entries
            satisfy requirements.
        weights : numpy.ndarray
            Per-requirement scoring weights accepted by the callback; None selects policy
            defaults. Unused by this callback.

        Returns
        -------
        numpy.ndarray
            Real vector with one controlled score per deficit or design row, computed by the
            stated formula.
        """
        del weights
        return np.full(len(deficits), -10.0)

    def solver(
        evaluate_b: Callable[[FloatArray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **_: object,
    ) -> CompensationOptimizationStep:
        """Force a bounded violating candidate despite the good initial witness.

        Parameters
        ----------
        evaluate_b : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed.
        initial : numpy.ndarray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        lower : numpy.ndarray
            Finite lower bound or vector of lower coordinate bounds. Unused by this callback.
        upper : numpy.ndarray
            Finite upper bound or vector of upper coordinate bounds. Unused by this callback.
        **_ : object
            Additional optimizer keywords, including scoring and repeat policy, deliberately
            ignored by this stub. Unused by this callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        del initial, lower, upper
        design = np.array([0.9])
        return CompensationOptimizationStep(design, evaluate_b(design), -10.0)

    result = _compensation(
        base,
        optimizer=solver,
        do_not_optimize_if_initial_is_valid=False,
        scoring=CompensationScoring(score_good=good_score, score_bad=bad_score),
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.2]], atol=1e-12)
    np.testing.assert_allclose(result.performance_deficit, [[-0.3]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [10], atol=1e-12)


def test_compensation_scoring_keeps_inactive_requirement_neutral() -> None:
    """Weighting an inactive requirement does not alter the finite good margin.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inactive requirements from changing finite compensation margins.
    """

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return one literal good margin and one inactive requirement.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Performance columns [-4, -inf] and one physical column equal to -inf, repeated for
            each design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(
            np.tile([-4, -np.inf], (len(samples), 1)), np.full((len(samples), 1), -np.inf)
        )

    result = _compensation(
        good,
        scoring=CompensationScoring(performance_deficit_weight=np.array([1, 3])),
        save_performance_score_optimal=True,
    ).evaluate(np.array([[0.4]]))
    np.testing.assert_allclose(result.metadata.performance_score_optimal, [-4], atol=1e-12)
    assert np.all(np.isneginf(result.physical_feasibility_deficit))


def test_compensation_cannot_accept_rejected_performance_without_physical_columns() -> None:
    """Explicit performance rejection never becomes a compensation witness.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents explicit performance rejection from becoming an accepted witness.
    """
    evaluator = CompensationEvaluator(
        lambda rows: DesignEvaluation(np.full((len(rows), 1), np.inf), np.empty((len(rows), 0))),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        maximum_optimizations=0,
        save_performance_score_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    assert result.model_rejected[0]
    assert np.isposinf(result.metadata.performance_score_optimal[0])


def test_compensation_orders_and_optimizes_b_space() -> None:
    """Keep caller-fixed A rows paired with their adjusted B-space result.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents path ordering from mismatching fixed A rows and optimized B results.
    Each retained refinement record must describe its checked design, deficits, and metadata.

    The controlled optimizer returns B = 1. A = 0 then satisfies A + B = 1; A = 0.5 retains
    a deficit near 0.5. One attempt per row bounds the work, so returned compensation need
    not satisfy every row.
    """

    class FullEvaluator:
        """Require A + B near one and B <= one while retaining copied designs as metadata."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Evaluate the target A + B = 1 and the physical bound B <= 1.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                Performance abs(A + B - 1) - 1e-8 and physical B - 1, each as one column per design.
                Metadata retains a copy of the full design rows.

            Notes
            -----
            The performance deficit |A + B - 1| - 1e-8 accepts a narrow band around the target.

            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            target = samples[:, 0] + samples[:, 1] - 1.0
            performance = np.abs(target)[:, None] - 1e-8
            physical = (samples[:, 1] - 1.0)[:, None]
            return DesignEvaluation(performance, physical, samples.copy())

    calls: list[np.ndarray] = []

    def optimizer(
        evaluate_b_space: Callable[[NDArray[np.float64]], DesignEvaluation],
        initial_design: NDArray[np.float64],
        lower_bound: NDArray[np.float64],
        upper_bound: NDArray[np.float64],
        **_: object,
    ) -> CompensationOptimizationStep:
        """Evaluate the fixed proposal B = 1 and return its deficit score with the marker 'ok'.

        Parameters
        ----------
        evaluate_b_space : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed.
        initial_design : numpy.ndarray
            Finite initial design vector inside the supplied coordinate bounds. Unused by this
            callback.
        lower_bound : numpy.ndarray
            Finite vector of lower B-coordinate bounds supplied to the optimizer. Unused by this
            callback.
        upper_bound : numpy.ndarray
            Finite vector of upper B-coordinate bounds supplied to the optimizer. Unused by this
            callback.
        **_ : object
            Additional optimizer keywords, including scoring and repeat policy, deliberately
            ignored by this stub. Unused by this callback.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        del initial_design, lower_bound, upper_bound
        calls.append(np.array([1.0]))
        evaluation = evaluate_b_space(np.array([1.0]))
        _, score = deficit_to_label_score(evaluation.performance_deficit)
        return CompensationOptimizationStep(np.array([1.0]), evaluation, float(score[0]), "ok")

    evaluator = CompensationEvaluator(
        FullEvaluator(),
        np.array([True, False]),
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        b_space_initial_design=np.array([0.0]),
        optimizer=optimizer,
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        maximum_optimizations=1,
        append_new_closest=True,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
        save_b_space_optimal=True,
        save_performance_score_optimal=True,
        save_optimization_method_output=True,
        save_base_evaluation_records_optimization=True,
        save_base_evaluation_metadata_optimal=True,
        save_number_initial_evaluations=True,
    )
    result = evaluator.evaluate(np.array([[0.0], [0.5]]))
    assert result.performance_deficit.shape == (2, 1)
    np.testing.assert_allclose(
        result.performance_deficit[:, 0], [-1e-8, 0.5 - 1e-8], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.physical_feasibility_deficit[:, 0], [0.0, 0.0], rtol=0, atol=1e-12
    )
    assert len(calls) == 2
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    assert result.metadata.samples[0].optimizer_outputs == ("ok",)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1])
    assert result.metadata.b_space_optimal.shape == (2, 1)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[1.0], [1.0]], rtol=0, atol=1e-12)
    assert result.metadata.performance_score_optimal.shape == (2,)
    assert result.metadata.number_initial_evaluations.shape == (2,)
    assert len(result.metadata.base_evaluation_metadata_optimal) == 2
    records = result.metadata.base_evaluation_records_optimization
    assert records is not None
    for sample_index, refinements in enumerate(records):
        assert len(refinements) == 1
        evidence = refinements[0]
        np.testing.assert_allclose(evidence.design, [0.5 * sample_index, 1.0])
        np.testing.assert_allclose(
            evidence.performance_deficit,
            result.performance_deficit[sample_index : sample_index + 1],
        )
        np.testing.assert_allclose(
            evidence.physical_feasibility_deficit,
            result.physical_feasibility_deficit[sample_index : sample_index + 1],
        )
        np.testing.assert_array_equal(
            evidence.evaluation_metadata,
            result.metadata.base_evaluation_metadata_optimal[sample_index],
        )
    assert evaluator.precomputed_optimal_sample is not None
    assert evaluator.precomputed_optimal_sample.shape == (1, 2)


def test_compensation_passes_scoring_repeats_and_optimizer_options() -> None:
    """Every optimizer receives the evaluator's scoring and repeat policy and its options.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents optimizer options from losing scoring policy or noisy-repeat controls.

    Bound options are preserved in the rich trace. Options cannot also set the two values
    that the evaluator passes.
    """

    class FullEvaluator:
        """Require B <= 0.25 and retain copied designs to test optimal-result metadata."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return B - 0.25 as the performance deficit and preserve full designs in metadata.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column B - 0.25, no physical requirements, and a copy of full design
                rows in metadata.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                (samples[:, 1] - 0.25)[:, None],
                np.empty((samples.shape[0], 0)),
                samples.copy(),
            )

    calls: list[tuple[int, CompensationScoring, bool]] = []
    scoring = CompensationScoring(performance_deficit_weight=np.array([2.0]))

    def optimizer(
        evaluate_b_space: Callable[[NDArray[np.float64]], DesignEvaluation],
        initial_design: NDArray[np.float64],
        lower_bound: NDArray[np.float64],
        upper_bound: NDArray[np.float64],
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
        marker: int,
    ) -> CompensationOptimizationStep:
        """Record scoring, repeat policy, and marker, then evaluate the B = 0.25 boundary.

        Parameters
        ----------
        evaluate_b_space : callable
            Callback evaluating one adjustable B-space design while captured A coordinates stay
            fixed.
        initial_design : numpy.ndarray
            Finite initial design vector inside the supplied coordinate bounds. Unused by this
            callback.
        lower_bound : numpy.ndarray
            Finite vector of lower B-coordinate bounds supplied to the optimizer. Unused by this
            callback.
        upper_bound : numpy.ndarray
            Finite vector of upper B-coordinate bounds supplied to the optimizer. Unused by this
            callback.
        scoring : CompensationScoring
            Compensation scoring policy forwarded by the evaluator.
        noisy_repeats : bool
            Whether repeated identical queries must perform fresh model work.
        marker : int
            Factory identity or option marker retained by the controlled collaborator.

        Returns
        -------
        CompensationOptimizationStep
            Proposed B design, its evaluation and score, and any stated optimizer diagnostics;
            this is not a satisfaction certificate.

        Notes
        -----
        The supplied score ranks the proposal. Requirement signs and physical feasibility
        remain separate checks owned by the compensation evaluator.
        """
        del initial_design, lower_bound, upper_bound
        calls.append((marker, scoring, noisy_repeats))
        design = np.array([0.25])
        evaluated = evaluate_b_space(design)
        return CompensationOptimizationStep(design, evaluated, -0.0, marker)

    evaluator = CompensationEvaluator(
        FullEvaluator(),
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        b_space_initial_design=np.array([0.8]),
        optimizer=optimizer,
        optimizer_options={"marker": 31},
        scoring=scoring,
        noisy_repeats=True,
        use_b_space_center=False,
        do_not_optimize_if_initial_is_valid=False,
        maximum_optimizations=1,
        save_optimization_method_output=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    assert calls == [(31, scoring, True)]
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    assert result.metadata.samples[0].optimizer_outputs == (31,)
    for name in ("scoring", "noisy_repeats"):
        with pytest.raises(ValueError, match=name):
            CompensationEvaluator(
                FullEvaluator(),
                np.array([True, False]),
                np.zeros(2),
                np.ones(2),
                optimizer=optimizer,
                optimizer_options={"marker": 31, name: None},
            )


@pytest.mark.parametrize("wrapping", ["plain", "partial", "lambda"])
def test_compensation_optimizer_wrappers_use_evaluator_scoring(wrapping: str) -> None:
    """The selected quadratic objective has its analytic minimum at B=0.8.

    Parameters
    ----------
    wrapping : str
        Optimizer wrapper configuration selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents optimizer wrappers from ignoring the selected scoring objective.
    """

    def model(samples: FloatArray) -> DesignEvaluation:
        """Return two positive quadratic performance deficits.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Two positive performance columns 1 + (B - 0.2)**2 and 1 + (B - 0.8)**2, with no
            physical requirements.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        b = samples[:, 1]
        return DesignEvaluation(
            np.column_stack((1 + (b - 0.2) ** 2, 1 + (b - 0.8) ** 2)),
            np.empty((len(samples), 0)),
        )

    def second_column(deficits: FloatArray, weights: FloatArray | None) -> FloatArray:
        """Select the second performance deficit without changing requirement labels.

        Parameters
        ----------
        deficits : numpy.ndarray
            Signed requirement-deficit matrix with one design per row; nonpositive entries
            satisfy requirements.
        weights : FloatArray | None
            Per-requirement scoring weights accepted by the callback; None selects policy
            defaults. Unused by this callback.

        Returns
        -------
        numpy.ndarray
            Real vector with one controlled score per deficit or design row, computed by the
            stated formula.
        """
        del weights
        return deficits[:, 1]

    optimizer = {
        "plain": scipy_compensation_optimizer,
        "partial": partial(
            partial(scipy_compensation_optimizer, method="SLSQP"),
            scoring=CompensationScoring(),
            noisy_repeats=True,
        ),
        "lambda": lambda *args, **kwargs: scipy_compensation_optimizer(*args, **kwargs),
    }[wrapping]
    evaluated = CompensationEvaluator(
        model,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=[0.1],
        use_b_space_center=False,
        use_closest_evaluated=False,
        maximum_optimizations=1,
        do_not_optimize_if_initial_is_valid=False,
        optimizer=optimizer,
        scoring=CompensationScoring(score_bad=second_column),
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert evaluated.metadata.b_space_optimal[0, 0] == pytest.approx(0.8, abs=1e-6)
    assert evaluated.performance_deficit[0, 1] == pytest.approx(1.0, abs=1e-10)


def test_builtin_compensation_optimizer_uses_configured_score_and_neutral_constraints() -> None:
    """Configured custom scoring finds the known bounded B optimum.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents compensation from ignoring custom scores or neutral constraints.
    """

    def evaluation(b_design: np.ndarray) -> DesignEvaluation:
        """Return a convex performance requirement and inactive physical requirement.

        Parameters
        ----------
        b_design : numpy.ndarray
            Finite one-coordinate B-space design evaluated by the controlled quadratic.

        Returns
        -------
        DesignEvaluation
            One performance deficit (B - 0.3)**2 + 1 and one inactive physical deficit -inf,
            each as a (1, 1) matrix.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation([[(b_design[0] - 0.3) ** 2 + 1]], [[-np.inf]])

    def score_bad(deficits: np.ndarray, weights: np.ndarray, scale: float) -> np.ndarray:
        """Scale the model's literal one-requirement score.

        Parameters
        ----------
        deficits : numpy.ndarray
            Signed requirement-deficit matrix with one design per row; nonpositive entries
            satisfy requirements.
        weights : numpy.ndarray
            Per-requirement scoring weights accepted by the callback; None selects policy
            defaults. Unused by this callback.
        scale : float
            Finite coordinate or objective scale used by the controlled numerical fixture.

        Returns
        -------
        numpy.ndarray
            Real vector with one controlled score per deficit or design row, computed by the
            stated formula.
        """
        del weights
        return deficits[:, 0] * scale

    result = scipy_compensation_optimizer(
        evaluation,
        np.array([0.8]),
        np.array([0]),
        np.array([1]),
        scoring=CompensationScoring(score_bad=score_bad, score_bad_options={"scale": 7.0}),
    )
    np.testing.assert_allclose(result.design, [0.3], atol=1e-6)
    assert result.score == pytest.approx(7, abs=1e-8)


@pytest.mark.parametrize("noisy", [False, True])
def test_builtin_compensation_optimizer_evaluates_each_point_of_a_solve_once(noisy: bool) -> None:
    """Repeatable solves evaluate every distinct point once; noisy solves evaluate it again.

    Parameters
    ----------
    noisy : bool
        Value of ``noisy_repeats``.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    SLSQP forms the objective gradient and the physical-constraint Jacobian in separate
    finite-difference loops over the same points. A repeatable solve reuses each stored
    evaluation, so no point reaches the model twice. A noisy solve evaluates the repeated
    points again, so some point reaches the model more than once.

    Regression: The repeatable solve evaluates finite-difference points again for each
    constraint.
    """
    points: list[bytes] = []

    def evaluation(b_design: np.ndarray) -> DesignEvaluation:
        """Record the queried point and return a quadratic and one linear physical deficit.

        Parameters
        ----------
        b_design : numpy.ndarray
            Finite two-coordinate B-space design.

        Returns
        -------
        DesignEvaluation
            Performance deficit sum((B - 0.4)**2) - 0.001 and physical deficit B[0] - 0.9,
            each as a (1, 1) matrix.
        """
        points.append(np.asarray(b_design, dtype=float).tobytes())
        performance = float(np.sum((b_design - 0.4) ** 2)) - 0.001
        return DesignEvaluation([[performance]], [[float(b_design[0]) - 0.9]])

    result = scipy_compensation_optimizer(
        evaluation, np.array([0.95, 0.95]), np.zeros(2), np.ones(2), noisy_repeats=noisy
    )
    np.testing.assert_allclose(result.design, [0.4, 0.4], atol=1e-3)
    assert (len(set(points)) < len(points)) is noisy


def test_scipy_compensation_returns_raw_rejection_evidence() -> None:
    """Finite solver callbacks cannot hide a rejected selected design in returned evidence.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents finite solver callbacks from hiding raw rejection in returned evidence.
    """

    def rejected(point: np.ndarray) -> DesignEvaluation:
        """Return physically rejected model output at every bounded point.

        Parameters
        ----------
        point : numpy.ndarray
            Finite bounded B-design vector; the controlled model rejects every design. Unused by
            this callback.

        Returns
        -------
        DesignEvaluation
            One performance deficit -1 and one physical rejection deficit +inf, each as a (1, 1)
            matrix.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation([[-1.0]], [[np.inf]])

    result = scipy_compensation_optimizer(
        rejected,
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        minimize_options={"maxiter": 1},
    )
    assert result.evaluation.model_rejected[0]
    assert np.isposinf(result.score)


def test_compensation_empty_schema_is_known_or_explicitly_unavailable() -> None:
    """Empty work preserves declared or previously observed deficit widths.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty compensation batches from inventing unknown requirement widths.
    """
    declared = _compensation(_constant, requirement_widths=(2, 1))
    result = declared.evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 2)
    assert result.physical_feasibility_deficit.shape == (0, 1)
    assert result.metadata.number_of_evaluations.shape == (0,)
    observed = _compensation(_constant)
    observed.evaluate(np.array([[0.5]]))
    assert observed.evaluate(np.empty((0, 1))).performance_deficit.shape == (0, 1)
    with pytest.raises(ValueError, match="requirement_widths"):
        _compensation(_constant).evaluate(np.empty((0, 1)))


def test_empty_compensation_batch_retains_unconditional_empty_counts() -> None:
    """No base work occurs for a processed empty input batch.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty compensation work from evaluating the base model.
    """

    def unexpected(samples: np.ndarray) -> Never:
        """Reject any unintended model evaluation.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError(f"unexpected rows {len(samples)}")

    result = _compensation(unexpected, requirement_widths=(1, 0)).evaluate(np.empty((0, 1)))
    assert result.metadata.number_of_evaluations.shape == (0,)
    assert result.metadata.final_evaluation_source == ()


def test_compensation_retention_controls_absent_and_empty_metadata() -> None:
    """Declared empty schemas retain axes while disabled metadata remains ``None``.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents disabled metadata from being confused with retained empty result arrays.
    """

    evaluator = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        requirement_widths=(1, 0),
    )
    result = evaluator.evaluate(np.zeros((0, 1)))
    assert result.performance_deficit.shape == (0, 1)
    assert result.physical_feasibility_deficit.shape == (0, 0)
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    assert result.metadata.a_space_path_order is None
    assert result.metadata.b_space_optimal is None
    assert result.metadata.number_initial_evaluations is None
    assert result.metadata.samples == ()

    retained = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        save_a_space_path_order=True,
        save_b_space_optimal=True,
        save_optimization_method_output=True,
        save_number_initial_evaluations=True,
        requirement_widths=(1, 0),
    ).evaluate(np.zeros((0, 1)))
    assert retained.performance_deficit.shape == (0, 1)
    assert retained.physical_feasibility_deficit.shape == (0, 0)
    assert isinstance(retained.metadata, CompensationEvaluationMetadata)
    assert retained.metadata.a_space_path_order.shape == (0,)
    assert retained.metadata.b_space_optimal.shape == (0, 1)
    assert retained.metadata.optimization_method_output == ()
    assert retained.metadata.number_initial_evaluations.shape == (0,)

    one_field = CompensationEvaluator(
        CircleEvaluator(),
        np.array([True, False]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.0]]))
    assert isinstance(one_field.metadata, CompensationEvaluationMetadata)
    np.testing.assert_allclose(one_field.metadata.b_space_optimal, [[0.0]])
    assert one_field.metadata.performance_score_optimal is None
    assert one_field.metadata.optimization_method_output is None
    assert one_field.metadata.base_evaluation_metadata_optimal is None
    assert one_field.metadata.number_initial_evaluations is None


def test_path_ordering_rejects_all_starts_above_the_configured_cap() -> None:
    """Three possible starting rows exceed the explicit two-start limit.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents all-start path search from ignoring its configured work cap.

    ``a_space_order_starts=None`` requests a path search from every row. The cap bounds that
    repeated quadratic path work before any model evaluation.
    """
    with pytest.raises(ValueError, match="limit"):
        CompensationEvaluator(
            _constant,
            [True, True, False],
            [0, 0, 0],
            [4, 1, 1],
            use_closest_evaluated=False,
            a_space_order_starts=None,
            maximum_a_space_path_starts=2,
        ).evaluate(np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]))


def test_path_distances_match_calculated_collinear_segments() -> None:
    """Visit each point with normalized segment lengths zero, one quarter, and three quarters.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents normalized path segments from using inconsistent coordinate scales.

    Unit-range scaling turns the collinear coordinates 0, 1, and 4 into 0, 0.25, and 1. The
    constant second coordinate stays zero.
    """
    result = CompensationEvaluator(
        _constant,
        [True, True, False],
        [0, 0, 0],
        [4, 1, 1],
        use_closest_evaluated=False,
        a_space_order_starts=3,
        maximum_a_space_path_starts=3,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
    ).evaluate(np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]))
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
    np.testing.assert_allclose(
        np.sort(result.metadata.a_space_path_distance), [0.0, 0.25, 0.75], rtol=1e-12, atol=1e-12
    )


def test_compensation_path_search_honors_starts_and_distance_options() -> None:
    """Trying every start reduces the worst path segment to the analytic value sqrt(37).

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents path search passes or distance options from being ignored.

    Each retained distance is the Euclidean length of the segment that enters its row in
    visit order. The Minkowski metric with p = 2 is the Euclidean metric.
    """
    samples = np.array([[8.0, 7.0], [9.0, 1.0], [8.0, 0.0], [5.0, 2.0], [2.0, 6.0]])
    paths = []
    for passes, metric in (
        (1, {}),
        (None, {"a_space_distance_metric": "minkowski", "a_space_distance_options": {"p": 2.0}}),
    ):
        output = (
            CompensationEvaluator(
                _constant,
                [True, True, False],
                [0, 0, 0],
                [10, 10, 1],
                use_closest_evaluated=False,
                a_space_order_starts=passes,
                a_space_normalize_dimensions=False,
                save_a_space_path_order=True,
                save_a_space_path_distance=True,
                **metric,
            )
            .evaluate(samples)
            .metadata
        )
        order, distance = output.a_space_path_order, output.a_space_path_distance
        assert set(order) == set(range(len(samples)))
        assert distance[0] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            distance[1:],
            np.linalg.norm(np.diff(samples[order], axis=0), axis=1),
            rtol=0,
            atol=1e-12,
        )
        paths.append(distance)
    one_start, all_starts = paths
    assert np.max(all_starts) == pytest.approx(np.sqrt(37.0), abs=1e-12)
    assert np.max(all_starts) < np.max(one_start)


def test_compensation_path_accepts_a_one_row_distance_output_buffer() -> None:
    """A caller ``out`` buffer of one distance row gives the nearest-neighbor visit order.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the A-space path from passing a one-row ``out`` buffer to a
    full distance-matrix call, which raises ``ValueError``.

    The A rows 0, 0.4, and 1 lie on a line. The path from row 0 visits them in order, with
    the segment lengths 0.4 and 0.6.
    """
    output = (
        CompensationEvaluator(
            _constant,
            [True, False],
            [0, 0],
            [1, 1],
            use_closest_evaluated=False,
            a_space_normalize_dimensions=False,
            a_space_distance_options={"out": np.empty((1, 3))},
            save_a_space_path_order=True,
            save_a_space_path_distance=True,
        )
        .evaluate(np.array([[0.0], [0.4], [1.0]]))
        .metadata
    )
    np.testing.assert_array_equal(output.a_space_path_order, [0, 1, 2])
    np.testing.assert_allclose(output.a_space_path_distance, [0.0, 0.4, 0.6], rtol=0, atol=1e-12)


def test_full_space_rows_keep_paired_starts_during_path_ordering() -> None:
    """Path traversal changes evaluation order without mismatching adjusted B-space values.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents reordered full-space rows from losing their paired B starts.

    A-space values stay caller-fixed. Each B-space starting value stays paired with its A
    row.
    """

    class PairedEvaluator:
        """Encode both coordinates in a satisfying response to detect mismatched starts."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the satisfying deficit -(1 + A + B) for each paired full design row.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column -(1 + A + B) and no physical requirements, preserving the
                input row order.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                -(1 + samples[:, :1] + samples[:, 1:2]),
                np.empty((samples.shape[0], 0)),
            )

    base = PairedEvaluator()
    full_samples = np.array([[0.9, 0.2], [0.1, 0.4], [0.5, 0.6]])
    result = CompensationEvaluator(
        base,
        np.array([True, False]),
        np.zeros(2),
        np.ones(2),
        accept_full_space_sample=True,
        use_sample_current=True,
        use_given_initial=False,
        use_b_space_center=False,
        use_closest_evaluated=False,
        save_a_space_path_order=True,
        save_b_space_optimal=True,
    ).evaluate(full_samples)
    assert isinstance(result.metadata, CompensationEvaluationMetadata)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2])
    np.testing.assert_allclose(result.metadata.b_space_optimal[:, 0], full_samples[:, 1])
    np.testing.assert_allclose(result.performance_deficit, [[-2.1], [-1.5], [-2.1]], atol=1e-12)


def test_compensation_path_uses_one_pooled_scale_for_all_segments() -> None:
    """A real compensation operation retains analytic fixed-scale path distances.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents segment-dependent metric scales from changing retained path distances.
    """

    def good(samples: np.ndarray) -> DesignEvaluation:
        """Return a satisfying model result for any configured start.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and no physical requirements, with one row per
            design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    samples = np.array([[0, 0], [1, 100], [2, 100], [3, 0]], dtype=float)
    evaluator = CompensationEvaluator(
        good,
        [True, True, False],
        [0, 0, 0],
        [3, 100, 1],
        use_closest_evaluated=False,
        a_space_distance_metric="seuclidean",
        a_space_normalize_dimensions=False,
        save_a_space_path_order=True,
        save_a_space_path_distance=True,
    )
    result = evaluator.evaluate(samples)
    np.testing.assert_array_equal(np.sort(result.metadata.a_space_path_order), [0, 1, 2, 3])
    # The pooled sample variances are 5/3 and 10000/3; the segment squared
    # distances are respectively 3.6, .6, and 3.6.
    np.testing.assert_allclose(
        np.sort(result.metadata.a_space_path_distance),
        [0, 0.7745966692414834, 1.8973665961010275, 1.8973665961010275],
        atol=1e-12,
    )


def test_compensation_scaled_metric_singularity_requires_an_explicit_metric() -> None:
    """A degenerate pooled metric raises; the explicit Euclidean metric then orders the rows.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents singular pooled metrics from silently substituting another distance rule.
    """
    samples = np.array([[0.4], [0.4]])
    with pytest.raises(ValueError, match="singular pooled variance"):
        _compensation(
            _quadratic, maximum_optimizations=0, a_space_distance_metric="seuclidean"
        ).evaluate(samples)
    result = _compensation(
        _quadratic,
        maximum_optimizations=0,
        a_space_distance_metric="euclidean",
        save_a_space_path_distance=True,
    ).evaluate(samples)
    np.testing.assert_allclose(result.metadata.a_space_path_distance, [0, 0], atol=1e-12)


@pytest.mark.parametrize(
    ("valid", "limit", "reason", "refinements", "skipped_refinements"),
    [
        (True, None, "valid_start", 0, 2),
        (False, 1, "refinement_limit", 1, 1),
        (False, None, "starts_exhausted", 2, 0),
    ],
)
def test_compensation_rows_report_termination_and_work_counts(
    valid: bool, limit: int | None, reason: str, refinements: int, skipped_refinements: int
) -> None:
    """Each A-space row reports why its search ended, with attempted and skipped counts.

    Parameters
    ----------
    valid : bool
        Whether every evaluated design is valid.
    limit : int or None
        ``maximum_optimizations`` of the case.
    reason : str
        Expected termination.
    refinements, skipped_refinements : int
        Expected attempted and skipped refinements.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a bounded miss from looking like an exhausted search in the diagnostics.
    """

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Return one constant deficit per row.

        Parameters
        ----------
        samples : numpy.ndarray
            Full design rows.

        Returns
        -------
        DesignEvaluation
            Satisfied deficits when ``valid`` is true, otherwise violated deficits.
        """
        value = -1.0 if valid else 1.0
        return DesignEvaluation(np.full((len(samples), 1), value), np.empty((len(samples), 0)))

    def optimizer(
        evaluate: Callable[[FloatArray], DesignEvaluation],
        design: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Return the start, as a refinement that finds nothing better.

        Parameters
        ----------
        evaluate : callable
            B-space evaluation of the row.
        design : FloatArray
            Start design.
        lower, upper : FloatArray
            B-space bounds; unused.
        scoring : CompensationScoring
            Scoring rule.
        noisy_repeats : bool
            Repeat policy; unused.

        Returns
        -------
        CompensationOptimizationStep
            Step at the start design.
        """
        del lower, upper, noisy_repeats
        evaluation = evaluate(design)
        return CompensationOptimizationStep(design, evaluation, scoring.score(evaluation))

    evaluator = _compensation(
        base,
        additional_initial_designs=np.array([[0.7]]),
        use_additional_initial=True,
        optimizer=optimizer,
        maximum_optimizations=limit,
    )
    metadata = evaluator.evaluate(np.array([[0.5]])).metadata
    assert isinstance(metadata, CompensationEvaluationMetadata)
    assert metadata.termination == (reason,)
    assert metadata.attempted_starts.tolist() == [1 if valid else 2]
    assert metadata.skipped_starts.tolist() == [1 if valid else 0]
    assert metadata.attempted_refinements.tolist() == [refinements]
    assert metadata.skipped_refinements.tolist() == [skipped_refinements]
