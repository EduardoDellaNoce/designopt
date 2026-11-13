# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark functions and registry entries against analytic and published values.

Vectorized evaluation processes several design rows in one call.
Shifted minima distinguish an optimum from an arbitrary zero design.
Configurable benchmarks reject missing parameters when their reference defaults do not apply.
The registry supplies each function with design bounds and requirement limits.
"""

from __future__ import annotations

import numpy as np
import pytest

import designoptpy.point.benchmarks as functions
from designoptpy.point.benchmarks import (
    BENCHMARK_REGISTRY,
    BenchmarkDefinition,
    colville_dixon_price,
    electrostatic_parallel_plate_micro_actuator_model,
    get_benchmark,
    goldstein_price_three_hump_camel,
    trid_zakharov,
)


def test_benchmarks_distinguish_zero_minima_from_a_nonzero_design() -> None:
    """Benchmarks distinguish their zero minimum from a nonzero design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The origin is a shared zero minimum, while the selected nonzero designs have
    distinct analytic costs. Extra fractional coordinates distinguish the three
    Bohachevsky cosine formulas.

    Regression: Prevent zero-minimum formulas from returning zero at nonoptimal designs.
    """

    for benchmark, expected in (
        (functions.sphere, 1.0),
        (functions.ackley, 2.6375310921080466),
        (functions.rastrigin, 1.0),
        (functions.griewank, 0.4599476941318603),
        (functions.matyas, 0.26),
        (functions.three_hump_camel, 1.1166666666666667),
        (functions.bohachevsky_1, 1.6),
        (functions.bohachevsky_2, 1.6),
        (functions.bohachevsky_3, 1.6),
    ):
        assert float(benchmark(np.zeros((1, 2)))[0]) == pytest.approx(0.0, abs=5e-8)
        np.testing.assert_allclose(benchmark([[1.0, 0.0]]), [expected], atol=1e-10)
    for benchmark, expected in (
        (functions.bohachevsky_1, 0.7590277777777777),
        (functions.bohachevsky_2, 0.3590277777777778),
        (functions.bohachevsky_3, 0.6590277777777778),
    ):
        np.testing.assert_allclose(benchmark([[1.0 / 6.0, 1.0 / 8.0]]), [expected], atol=1e-10)


def test_benchmarks_reach_reference_values_at_shifted_minima() -> None:
    """Check shifted Rosenbrock, Beale, Booth, and Easom reference minima.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Rosenbrock, Beale, and Booth vanish at their stated designs. Easom instead
    reaches -1 at (pi, pi).

    Regression: Prevent misplaced shifted minima or incorrect minimum values.
    """
    assert float(functions.rosenbrock(np.ones((1, 4)))[0]) == pytest.approx(0.0, abs=5e-8)
    assert float(functions.beale(np.array([[3.0, 0.5]]))[0]) == pytest.approx(0.0, abs=5e-8)
    assert float(functions.booth(np.array([[1.0, 3.0]]))[0]) == pytest.approx(0.0, abs=5e-8)
    assert float(functions.easom(np.array([[np.pi, np.pi]]))[0]) == pytest.approx(-1.0, abs=5e-8)


def test_zakharov_evaluates_batch_rows_independently() -> None:
    """Zakharov evaluates distinct rows independently in a batch.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Zakharov sums coordinates within each design before squaring and taking the
    fourth power. Reducing across rows would mix independent objective evaluations.

    Regression: Prevent Zakharov's coordinate sum from mixing independent batch rows.
    """

    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.0]]
    )
    np.testing.assert_allclose(functions.zakharov(points), [0.0, 1.3125, 3.0, 8.3125, 2.3125])


def test_multimodal_benchmarks_have_analytic_reference_values() -> None:
    """Check analytic minima and manually reduced reciprocal and exponential sums.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The assertions combine vanishing polynomial residuals, bounded reciprocal sums,
    and manually reduced exponential/cosine terms. Independent values detect more
    than registry consistency alone.

    Regression: Prevent multimodal reciprocal/exponential sums from losing analytic values.
    """

    np.testing.assert_allclose(functions.colville(np.ones((2, 4))), 0.0)
    # At the first De Jong grid center, the first reciprocal term is one.
    # Every other center is at least 16 units away. Their combined contribution is
    # less than 24/16**6. These bounds give the interval below without summing all terms.
    dejong_center = float(functions.dejong5(np.array([[-32.0, -32.0]]))[0])
    assert dejong_center > 0.99800
    assert dejong_center < 0.99801
    assert float(functions.peaks(np.zeros((1, 2)))[0]) == pytest.approx(8 / (3 * np.e), abs=5e-8)
    np.testing.assert_allclose(
        functions.perm0db(np.array([[1.0, 0.5, 1.0 / 3.0]])),
        0.0,
        atol=1e-24,
    )
    np.testing.assert_allclose(functions.permdb(np.array([[1.0, 2.0, 3.0]])), 0.0)
    np.testing.assert_allclose(functions.power_sum(np.array([[1.0, 2.0, 2.0, 3.0]])), 0.0)

    shekel_point = np.array([[4.0, 4.0, 4.0, 4.0]])
    # The five squared-distance-plus-offset denominators are 0.1, 36.2, 64.2,
    # 16.4 and 20.4. Their negative reciprocal sum gives this manual result.
    expected_shekel = -10.153195850979
    np.testing.assert_allclose(functions.shekel(shekel_point), expected_shekel, atol=1e-10)

    # At (3,5), squared distances are 0, 13, 17, 5 and 32.
    # Cosines are respectively +1, -1, -1, -1 and +1. Coefficients are 1, 2, 5, 2 and 3.
    np.testing.assert_allclose(
        functions.langermann(np.array([[3.0, 5.0]])),
        0.53865490159455,
        rtol=1e-12,
        atol=1e-12,
    )


def test_hartmann_wells_are_bounded_and_deeper_than_domain_corners() -> None:
    """Positive exponential weights bound well depths independently of stored output
    goldens.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each negative exponential term lies between minus its positive weight and zero.
    The weights sum to 8.4, and the selected well must be deeper than both domain
    corners.

    Regression: Prevent Hartmann formulas from changing well depths or batch row order.
    """

    # Every unnormalized term lies between zero and its positive coefficient.
    # The coefficients total 8.4, so the negative sum lies in [-8.4, 0].
    for benchmark, center in (
        (functions.hartman3, [0.114614, 0.555649, 0.852547]),
        (functions.hartman6, [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]),
    ):
        points = np.vstack((center, np.zeros(len(center)), np.ones(len(center))))
        actual = benchmark(points)
        assert np.all(actual >= -8.4 - 1e-12)
        assert np.all(actual < 0.0)
        assert actual[0] < min(actual[1], actual[2])
        np.testing.assert_allclose(benchmark(points[::-1]), actual[::-1], atol=1e-12)


def test_normalized_hartmann_four_converges_to_its_shift_far_from_all_wells() -> None:
    """Exponential terms decay to zero, leaving the analytic normalization shift.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Far from every well, each exponential tends to zero. Normalization then tends to
    the constant 1.1/0.839, while a near-well point remains negative.

    Regression: Prevent normalized Hartmann-four from losing its far-field shift.
    """

    # The published normalized form is (1.1 - sum of well terms)/0.839:
    # https://www.sfu.ca/~ssurjano/hart4.html.
    np.testing.assert_allclose(
        functions.hartman4(np.full((1, 4), 100.0)), [1.1 / 0.839], atol=1e-12
    )
    near = functions.hartman4([[0.1873, 0.1906, 0.5566, 0.2647]])
    assert near[0] < 0.0


def test_ackley_and_branin_coefficients_change_the_landscape() -> None:
    """Nondefault Ackley and Branin coefficients change the values; defaults do not
    change them.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At (1, 1) the Ackley radius term is one and every cosine is one, so a = 10 gives
    10 - 10*exp(-0.2). At the origin the Branin residual is -r = -6, so a = 2 gives
    2*36 + 10*(1 - 1/(8*pi)) + 10.

    Regression: Prevent ignored Ackley/Branin coefficients or accepted nonfinite coefficients.
    """
    np.testing.assert_allclose(
        functions.ackley([[1.0, 1.0]], a=10.0), [1.8126924692201816], rtol=1e-14
    )
    np.testing.assert_allclose(
        functions.branin([[0.0, 0.0]], a=2.0), [91.602112642270257], rtol=1e-14
    )
    np.testing.assert_allclose(
        functions.branin([[np.pi, 2.275]]), [5.0 / (4.0 * np.pi)], rtol=1e-12
    )
    with pytest.raises(ValueError, match="c must be a finite real scalar"):
        functions.ackley([[1.0, 1.0]], c=np.inf)


def test_configurable_benchmarks_require_parameters_and_valid_dimensions() -> None:
    """If dimensions or peak count need custom parameters, require explicit data.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Stored reference coefficients apply only to specific dimensions and peak counts.
    Other cases need explicit matching coefficient, center, or target arrays.

    Regression: Prevent invented benchmark parameters or accepted unsupported dimensions.
    """

    with pytest.raises(ValueError, match="coefficients"):
        functions.langermann(np.zeros((1, 2)), number_peaks=3)
    with pytest.raises(ValueError, match="centers"):
        functions.langermann(
            np.zeros((1, 3)),
            coefficients=np.ones(5),
        )
    with pytest.raises(ValueError, match="targets"):
        functions.power_sum(np.ones((1, 3)))
    for benchmark, dimension in (
        (functions.colville, 4),
        (functions.hartman3, 3),
        (functions.hartman4, 4),
        (functions.hartman6, 6),
        (functions.shekel, 4),
    ):
        with pytest.raises(ValueError, match=str(dimension)):
            benchmark(np.zeros((1, dimension + 1)))


def test_benchmark_boundaries_reject_complex_and_accept_real_object_values() -> None:
    """Raw coordinate validation never discards imaginary components.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The scalar formula is real-valued. Validation must inspect the original complex
    representation, while a real object coordinate two still gives sphere value
    four.

    Regression: Prevent discarded imaginary inputs or rejected valid real object arrays.
    """
    from designoptpy.point.benchmarks import sphere

    for value in (np.array([[1 + 0j]]), np.array([[1 + 0j]], dtype=object)):
        with pytest.raises(ValueError, match="points"):
            sphere(value)
    np.testing.assert_allclose(sphere(np.array([[2]], dtype=object)), [4.0], atol=1e-12)


@pytest.mark.parametrize("name", sorted(BENCHMARK_REGISTRY))
def test_every_registry_entry_has_consistent_domains_and_limits(name: str) -> None:
    """Each entry has ordered design bounds and ordered finite requirement limits.

    Parameters
    ----------
    name : str
        Selected registry name or option field; the parameter table defines the
        exercised cases.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each coordinate needs ordered bounds and a boolean compensation flag. Paired
    finite output limits must be ordered even when other columns use unavailable or
    infinite sentinels.

    Regression: Prevent inconsistent registry bounds, response limits, or coordinate flags.
    """
    entry = BENCHMARK_REGISTRY[name]
    assert isinstance(entry, BenchmarkDefinition)
    assert entry.display_name
    assert callable(entry.function)

    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    assert lower.shape == upper.shape
    assert np.all(lower <= upper)
    assert len(entry.compensation_is_a_space) == lower.shape[0]
    assert all(isinstance(flag, (bool, np.bool_)) for flag in entry.compensation_is_a_space)

    # Where both limits are finite, require lower <= upper.
    lower_limit = entry.desired_output_lower_limit
    upper_limit = entry.desired_output_upper_limit
    assert lower_limit.shape == upper_limit.shape
    finite_both = np.isfinite(lower_limit) & np.isfinite(upper_limit)
    assert np.all(lower_limit[finite_both] <= upper_limit[finite_both])


def test_benchmark_metadata_states_exceptional_regimes_and_physical_units() -> None:
    """Keep classification meaning and output units with their benchmark entries.

    No inputs. The test returns None after checking the registered Levy and micro-actuator cases.
    Regression: A finite all-good limit must not imply a useful classification case.
    Physical response labels must not fall back to dimensionless output numbers.
    """
    assert get_benchmark("Levy-2").regime == "all-good-shape-only"
    ordinary = get_benchmark("Booth")
    assert ordinary.regime == "requirement-classification"
    assert ordinary.output_names == ("Output 1",)
    assert ordinary.output_units == ("dimensionless",)
    for name in ("MicroActuator3D", "MicroActuator4D"):
        entry = get_benchmark(name)
        assert entry.output_names == ("Pull-in displacement", "Pull-in voltage")
        assert entry.output_units == ("micrometer", "V")


def test_log10_voltage_actuator_keeps_the_good_designs() -> None:
    """The log10-voltage actuator entry gives the labels of the volt entry.

    No inputs. The test draws 2000 designs uniformly in the shared domain from a private seeded
    stream and returns None after comparing both registered entries.

    Notes
    -----
    The base-10 logarithm is strictly increasing, so ``v <= 100`` and ``log10(v) <= 2`` select the
    same designs except within a few rounding units of the limit. Random draws in this domain do not
    land in that band. Column 0 is the same displacement formula in both entries.

    Regression: Prevent a log-scaled benchmark from changing the good designs or the displacement.
    """
    volts = get_benchmark("MicroActuator3D")
    log_volts = get_benchmark("MicroActuator3D-Log10Voltage")
    np.testing.assert_array_equal(
        log_volts.design_space_lower_bound, volts.design_space_lower_bound
    )
    np.testing.assert_array_equal(
        log_volts.design_space_upper_bound, volts.design_space_upper_bound
    )
    assert log_volts.compensation_is_a_space == volts.compensation_is_a_space
    rng = np.random.default_rng(20261112)
    designs = rng.uniform(
        volts.design_space_lower_bound, volts.design_space_upper_bound, size=(2000, 3)
    )
    volt_responses = volts.function(designs)
    log_responses = log_volts.function(designs)
    np.testing.assert_array_equal(log_responses[:, 0], volt_responses[:, 0])
    np.testing.assert_array_equal(log_responses[:, 1], np.log10(volt_responses[:, 1]))

    def good(entry: BenchmarkDefinition, responses: np.ndarray) -> np.ndarray:
        """Return the rows whose responses meet every inclusive output limit of an entry.

        Parameters
        ----------
        entry : BenchmarkDefinition
            Registered benchmark with one lower and one upper limit per output.
        responses : ndarray of shape (n_samples, n_outputs)
            Evaluated responses of that entry.

        Returns
        -------
        ndarray of shape (n_samples,)
            True where every response lies inside its limits.
        """
        lower = entry.desired_output_lower_limit
        upper = entry.desired_output_upper_limit
        return np.all((responses >= lower) & (responses <= upper), axis=1)

    volt_good = good(volts, volt_responses)
    np.testing.assert_array_equal(good(log_volts, log_responses), volt_good)
    assert 0 < np.count_nonzero(volt_good) < volt_good.size


def test_unlimited_benchmark_derives_shape_only_metadata() -> None:
    """Derive an all-good regime when every response limit is absent.

    No inputs. The test returns None after constructing a one-output sphere definition.
    Regression: A caller-defined unlimited benchmark must receive usable default metadata.
    """
    entry = BenchmarkDefinition(
        display_name="Unlimited sphere",
        function=functions.sphere,
        design_space_lower_bound=np.array([-1.0]),
        design_space_upper_bound=np.array([1.0]),
        desired_output_lower_limit=np.array([-np.inf]),
        desired_output_upper_limit=np.array([np.inf]),
        compensation_is_a_space=(True,),
    )
    assert entry.regime == "all-good-shape-only"
    assert entry.output_names == ("Output 1",)
    assert entry.output_units == ("dimensionless",)


@pytest.mark.parametrize("name", sorted(BENCHMARK_REGISTRY))
def test_every_function_evaluates_at_the_design_space_midpoint(name: str) -> None:
    """Every registered function is callable with its own bounds.

    Parameters
    ----------
    name : str
        Selected registry name or option field; the parameter table defines the
        exercised cases.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The midpoint lies within each registered design box. A registered callable must
    accept that dimension and return one response column per declared output limit.

    Regression: Prevent registry dimensions or response widths from disagreeing with functions.
    """
    entry = BENCHMARK_REGISTRY[name]
    midpoint = (entry.design_space_lower_bound + entry.design_space_upper_bound) / 2.0
    value = np.asarray(entry.function(midpoint[None, :]))
    assert np.all(np.isfinite(value))
    # Each declared output limit corresponds to one response column.
    n_outputs = entry.desired_output_lower_limit.shape[0]
    if n_outputs == 1:
        assert value.shape in ((1,), (1, 1))
    else:
        assert value.shape == (1, n_outputs)


def test_get_benchmark_raises_for_unknown_name() -> None:
    """Reject a benchmark lookup whose name is absent from the registry.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The registry is a name-to-definition mapping. An absent key must raise KeyError.

    Regression: Prevent unknown benchmark names from returning an unrelated registry entry.
    """
    with pytest.raises(KeyError):
        get_benchmark("NotARealBenchmark")


def test_get_benchmark_evaluates_the_known_booth_minimum() -> None:
    """A named public benchmark lookup yields its analytic zero minimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At Booth's minimizer (1, 3), both squared affine residuals vanish. Named lookup
    must bind that same function.

    Regression: Prevent named Booth lookup from binding the wrong benchmark formula.
    """
    entry = get_benchmark("Booth")
    np.testing.assert_allclose(entry.function(np.array([[1.0, 3.0]])), [0.0], atol=1e-12)


def test_gramacy_lee_evaluates_at_its_registered_lower_bound() -> None:
    """The benchmark collection's zero endpoint uses the function's continuous limit.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Prevent division by zero at the Gramacy-Lee continuous zero endpoint.
    """

    entry = get_benchmark("GramacyLee2012")
    value = entry.function(entry.design_space_lower_bound[None, :])
    assert float(value[0]) == pytest.approx(5 * np.pi + 1, abs=5e-8)


def test_ackley_registry_entry_has_zero_value_at_the_origin() -> None:
    """Check the registered two-variable Ackley value at the origin.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At the origin, the exponential and cosine terms cancel to zero, within floating-
    point rounding.

    Regression: Prevent the Ackley registry entry from losing its zero origin value.
    """
    entry = get_benchmark("Ackley-2")
    assert float(entry.function(np.zeros((1, 2)))[0]) == pytest.approx(0.0, abs=5e-8)


def test_rosenbrock_registry_entry_has_zero_value_at_its_optimum() -> None:
    """Check the registered two-variable Rosenbrock value at (1, 1).

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At (1, 1), both squared Rosenbrock residuals vanish.

    Regression: Prevent the Rosenbrock registry entry from losing its shifted zero minimum.
    """
    entry = get_benchmark("Rosenbrock-2")
    assert float(entry.function(np.ones((1, 2)))[0]) == pytest.approx(0.0, abs=5e-8)


def test_hartman6_registry_entry_reaches_the_published_minimum() -> None:
    """Check the registered Hartmann-six value at its rounded published minimizer.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The six published coordinates are rounded. The absolute tolerance 1e-5 allows
    that coordinate error.

    Regression: Prevent the Hartmann-six registry entry from losing its rounded published minimum.
    """
    entry = get_benchmark("Hartman6")
    # Use the rounded published optimum: https://www.sfu.ca/~ssurjano/hart6.html.
    # Allow an absolute value difference of 1e-5 for the rounded coordinates.
    optimum = np.array([[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]])
    np.testing.assert_allclose(entry.function(optimum), [-3.322368], rtol=0.0, atol=1e-5)


def test_trid_zakharov_stacks_trid_and_zakharov() -> None:
    """Check Trid and Zakharov response columns on two distinct design rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each output column must equal its independent scalar benchmark on the same rows.
    This checks column order and row alignment.

    Regression: Prevent the Trid/Zakharov composite from swapping or mixing response columns.
    """
    from designoptpy.point.benchmarks import trid, zakharov

    points = np.array([[1.0, 2.0], [-1.0, 3.0]])
    result = trid_zakharov(points)
    np.testing.assert_allclose(result[:, 0], trid(points))
    np.testing.assert_allclose(result[:, 1], zakharov(points))


def test_goldstein_price_three_hump_camel_stacks_its_two_functions() -> None:
    """Check Goldstein-Price and three-hump camel response columns independently.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The two scalar functions have different landscapes. Independent comparisons
    detect swapped columns and mixed batch rows.

    Regression: Prevent swapped or mixed Goldstein-Price/camel composite response columns.
    """
    from designoptpy.point.benchmarks import goldstein_price, three_hump_camel

    points = np.array([[0.0, -1.0], [0.5, 0.5]])
    result = goldstein_price_three_hump_camel(points)
    np.testing.assert_allclose(result[:, 0], goldstein_price(points))
    np.testing.assert_allclose(result[:, 1], three_hump_camel(points))


def test_colville_dixon_price_stacks_its_two_functions() -> None:
    """Distinct rows give the Colville and Dixon-Price values computed by hand.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At the origin, Colville is 1 + 1 + 10.1 * 2 + 19.8 = 42 and Dixon-Price is 1. At
    (2, 1, 1, 1), Colville is 100 * 3**2 + 1 = 901 and Dixon-Price is 1 + 0 + 3 + 4
    = 8.

    Regression: Prevent wrong Colville/Dixon-Price composite row values or column ordering.
    """
    from designoptpy.point.benchmarks import colville, dixon_price

    points = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 1.0, 1.0]])
    result = colville_dixon_price(points)
    np.testing.assert_allclose(result, [[42.0, 1.0], [901.0, 8.0]])
    np.testing.assert_allclose(result[:, 0], colville(points))
    np.testing.assert_allclose(result[:, 1], dixon_price(points))


def test_pull_in_gap_is_exactly_one_third_of_the_rest_gap() -> None:
    """Check that actuator pull-in displacement equals one third of the rest gap.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The parallel-plate force balance loses stability at one-third rest-gap
    displacement. The test checks the displacement column.

    Regression: Prevent the actuator pull-in gap from losing the one-third rest-gap relation.
    """
    design = np.array([[6.0, 500.0, 2.0]])
    result = electrostatic_parallel_plate_micro_actuator_model(design)
    assert float(result[0, 0]) == pytest.approx(6.0 / 3.0, abs=5e-13)


def test_fourth_column_overrides_vacuum_permittivity() -> None:
    """Default and explicit permittivity retain the analytic pull-in gap and voltage.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Voltage scales with the inverse square root of permittivity. Four times vacuum
    permittivity halves the default voltage.

    Regression: Prevent ignored permittivity or incorrect inverse-root voltage scaling.
    """
    result_default = electrostatic_parallel_plate_micro_actuator_model(
        np.array([[3.0, 1000.0, 1.0]])
    )
    assert result_default.shape == (1, 2)
    np.testing.assert_allclose(result_default, [[1.0, 30.05873007793934]], rtol=1e-9, atol=1e-9)
    for permittivity, expected_voltage in (
        (35.4167512512, 15.02936503896967),
        (100.0, 8.944271909999157),
    ):
        result = electrostatic_parallel_plate_micro_actuator_model(
            np.array([[3.0, 1000.0, 1.0, permittivity]])
        )
        assert result.shape == (1, 2)
        np.testing.assert_allclose(result, [[1.0, expected_voltage]], rtol=1e-9, atol=1e-9)
        assert result[0, 1] < result_default[0, 1]


def test_actuator_model_rejects_malformed_input() -> None:
    """Reject actuator designs with the wrong column count or a nonfinite value.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The physical formula needs three or four finite columns: rest gap, stiffness,
    area, and optional permittivity.

    Regression: Prevent malformed actuator row widths or nonfinite physical inputs.
    """
    with pytest.raises(ValueError):
        electrostatic_parallel_plate_micro_actuator_model(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        electrostatic_parallel_plate_micro_actuator_model(np.array([[1.0, 2.0, np.nan]]))
