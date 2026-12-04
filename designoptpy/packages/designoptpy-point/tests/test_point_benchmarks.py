# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check benchmark functions and registry entries against analytic and published values."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

import designoptpy.point.benchmarks as functions
from designoptpy.core.arrays import FloatArray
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
    """Zero-minimum benchmarks are zero at the origin and give analytic values elsewhere."""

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
    # Fractional coordinates distinguish the three Bohachevsky cosine formulas.
    for benchmark, expected in (
        (functions.bohachevsky_1, 0.7590277777777777),
        (functions.bohachevsky_2, 0.3590277777777778),
        (functions.bohachevsky_3, 0.6590277777777778),
    ):
        np.testing.assert_allclose(benchmark([[1.0 / 6.0, 1.0 / 8.0]]), [expected], atol=1e-10)


def test_benchmarks_reach_reference_values_at_shifted_minima() -> None:
    """Rosenbrock, Beale, and Booth vanish at their shifted minima; Easom is -1 at (pi, pi)."""
    assert float(functions.rosenbrock(np.ones((1, 4)))[0]) == pytest.approx(0.0, abs=5e-8)
    assert float(functions.beale(np.array([[3.0, 0.5]]))[0]) == pytest.approx(0.0, abs=5e-8)
    assert float(functions.booth(np.array([[1.0, 3.0]]))[0]) == pytest.approx(0.0, abs=5e-8)
    assert float(functions.easom(np.array([[np.pi, np.pi]]))[0]) == pytest.approx(-1.0, abs=5e-8)


def test_zakharov_evaluates_batch_rows_independently() -> None:
    """Zakharov evaluates each batch row independently, without mixing rows in its sums."""

    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.0]]
    )
    np.testing.assert_allclose(functions.zakharov(points), [0.0, 1.3125, 3.0, 8.3125, 2.3125])


def test_multimodal_benchmarks_have_analytic_reference_values() -> None:
    """Multimodal benchmarks reach their analytic and hand-reduced reference values."""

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
    """Hartmann wells lie in the weight bound, are deeper than the corners, and keep row order."""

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


def test_hartmann_three_matches_the_published_minimum() -> None:
    """Hartmann-three reaches the published minimum -3.86278 at its published minimizer."""

    # Reference: https://www.sfu.ca/~ssurjano/hart3.html gives f* = -3.86278.
    actual = functions.hartman3([[0.114614, 0.555649, 0.852547]])
    np.testing.assert_allclose(actual, [-3.86278], atol=5e-6)


def test_normalized_hartmann_four_converges_to_its_shift_far_from_all_wells() -> None:
    """Normalized Hartmann-four tends to its normalization shift far from all wells."""

    # The published normalized form is (1.1 - sum of well terms)/0.839:
    # https://www.sfu.ca/~ssurjano/hart4.html. Far from every well, each well term tends to zero.
    np.testing.assert_allclose(
        functions.hartman4(np.full((1, 4), 100.0)), [1.1 / 0.839], atol=1e-12
    )
    near = functions.hartman4([[0.1873, 0.1906, 0.5566, 0.2647]])
    assert near[0] < 0.0


def test_ackley_and_branin_coefficients_change_the_landscape() -> None:
    """Nondefault Ackley and Branin coefficients change the values; nonfinite ones are rejected."""
    # At (1, 1) the Ackley radius term and every cosine are one, so a = 10 gives 10 - 10*exp(-0.2).
    np.testing.assert_allclose(
        functions.ackley([[1.0, 1.0]], a=10.0), [1.8126924692201816], rtol=1e-14
    )
    # At the origin the Branin residual is -r = -6, so a = 2 gives 2*36 + 10*(1 - 1/(8*pi)) + 10.
    np.testing.assert_allclose(
        functions.branin([[0.0, 0.0]], a=2.0), [91.602112642270257], rtol=1e-14
    )
    # The default coefficients keep the published Branin minimum 5/(4*pi).
    np.testing.assert_allclose(
        functions.branin([[np.pi, 2.275]]), [5.0 / (4.0 * np.pi)], rtol=1e-12
    )
    with pytest.raises(ValueError, match="c must be a finite real scalar"):
        functions.ackley([[1.0, 1.0]], c=np.inf)


@pytest.mark.parametrize("steepness", [np.nan, 1j, 1e308])
def test_michalewicz_rejects_a_nonfinite_or_complex_steepness(steepness: complex) -> None:
    """Michalewicz rejects a steepness that is not finite and real, or whose double overflows."""
    with pytest.raises(ValueError, match="steepness"):
        functions.michalewicz([[1.0, 1.0]], steepness=steepness)  # type: ignore[arg-type]


@pytest.mark.parametrize("benchmark", [functions.perm0db, functions.permdb])
def test_perm_benchmarks_reject_a_complex_beta(benchmark: Callable[..., FloatArray]) -> None:
    """Both Perm benchmarks reject a complex beta, which passes a plain finiteness test."""
    with pytest.raises(ValueError, match="beta"):
        benchmark([[1.0, 1.0]], beta=1j)


def test_configurable_benchmarks_require_parameters_and_valid_dimensions() -> None:
    """Configurable benchmarks require explicit data where no reference parameters apply."""

    # Stored reference parameters apply only to specific dimensions and peak counts.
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
    """Benchmark validation rejects complex coordinates and accepts real object-dtype values."""
    from designoptpy.point.benchmarks import sphere

    for value in (np.array([[1 + 0j]]), np.array([[1 + 0j]], dtype=object)):
        with pytest.raises(ValueError, match="points"):
            sphere(value)
    np.testing.assert_allclose(sphere(np.array([[2]], dtype=object)), [4.0], atol=1e-12)


@pytest.mark.parametrize("name", sorted(BENCHMARK_REGISTRY))
def test_every_registry_entry_has_consistent_domains_and_limits(name: str) -> None:
    """Each registry entry has ordered bounds, one flag per variable, and ordered finite limits."""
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
    """Registry entries state the all-good regime and physical output units where they apply."""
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
    """The log10-voltage actuator keeps the good designs and displacement of the volt entry."""
    volts = get_benchmark("MicroActuator3D")
    log_volts = get_benchmark("MicroActuator3D-Log10Voltage")
    np.testing.assert_array_equal(
        log_volts.design_space_lower_bound, volts.design_space_lower_bound
    )
    np.testing.assert_array_equal(
        log_volts.design_space_upper_bound, volts.design_space_upper_bound
    )
    assert log_volts.compensation_is_a_space == volts.compensation_is_a_space
    # log10 is strictly increasing, so v <= 100 and log10(v) <= 2 select the same designs.
    # Uniform draws in this domain do not land within a few rounding units of the limit.
    rng = np.random.default_rng(20261112)
    designs = rng.uniform(
        volts.design_space_lower_bound, volts.design_space_upper_bound, size=(2000, 3)
    )
    volt_responses = volts.function(designs)
    log_responses = log_volts.function(designs)
    np.testing.assert_array_equal(log_responses[:, 0], volt_responses[:, 0])
    np.testing.assert_array_equal(log_responses[:, 1], np.log10(volt_responses[:, 1]))

    def good(entry: BenchmarkDefinition, responses: np.ndarray) -> np.ndarray:
        """Return the rows whose responses meet every inclusive output limit of an entry."""
        lower = entry.desired_output_lower_limit
        upper = entry.desired_output_upper_limit
        return np.all((responses >= lower) & (responses <= upper), axis=1)

    volt_good = good(volts, volt_responses)
    np.testing.assert_array_equal(good(log_volts, log_responses), volt_good)
    assert 0 < np.count_nonzero(volt_good) < volt_good.size


def test_unlimited_benchmark_derives_shape_only_metadata() -> None:
    """A benchmark without response limits derives the all-good regime and default labels."""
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
    """Each registered function evaluates at its design midpoint with one column per output."""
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
    """Looking up an unknown benchmark name raises KeyError."""
    with pytest.raises(KeyError):
        get_benchmark("NotARealBenchmark")


def test_get_benchmark_evaluates_the_known_booth_minimum() -> None:
    """The Booth lookup evaluates to its analytic zero minimum at (1, 3)."""
    entry = get_benchmark("Booth")
    np.testing.assert_allclose(entry.function(np.array([[1.0, 3.0]])), [0.0], atol=1e-12)


def test_gramacy_lee_evaluates_at_its_registered_lower_bound() -> None:
    """Gramacy-Lee evaluates its continuous limit at the zero lower bound."""

    # sin(10*pi*x)/(2*x) tends to 5*pi at x = 0, and (x - 1)**4 adds 1.
    entry = get_benchmark("GramacyLee2012")
    value = entry.function(entry.design_space_lower_bound[None, :])
    assert float(value[0]) == pytest.approx(5 * np.pi + 1, abs=5e-8)


def test_ackley_registry_entry_has_zero_value_at_the_origin() -> None:
    """The Ackley-2 registry entry is zero at the origin."""
    entry = get_benchmark("Ackley-2")
    assert float(entry.function(np.zeros((1, 2)))[0]) == pytest.approx(0.0, abs=5e-8)


def test_rosenbrock_registry_entry_has_zero_value_at_its_optimum() -> None:
    """The Rosenbrock-2 registry entry is zero at (1, 1)."""
    entry = get_benchmark("Rosenbrock-2")
    assert float(entry.function(np.ones((1, 2)))[0]) == pytest.approx(0.0, abs=5e-8)


def test_hartman6_registry_entry_reaches_the_published_minimum() -> None:
    """The Hartman6 registry entry reaches the published minimum at the rounded minimizer."""
    entry = get_benchmark("Hartman6")
    # Use the rounded published optimum: https://www.sfu.ca/~ssurjano/hart6.html.
    # Allow an absolute value difference of 1e-5 for the rounded coordinates.
    optimum = np.array([[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]])
    np.testing.assert_allclose(entry.function(optimum), [-3.322368], rtol=0.0, atol=1e-5)


def test_trid_zakharov_stacks_trid_and_zakharov() -> None:
    """Trid-Zakharov columns equal Trid and Zakharov on the same rows, in that order."""
    from designoptpy.point.benchmarks import trid, zakharov

    points = np.array([[1.0, 2.0], [-1.0, 3.0]])
    result = trid_zakharov(points)
    np.testing.assert_allclose(result[:, 0], trid(points))
    np.testing.assert_allclose(result[:, 1], zakharov(points))


def test_goldstein_price_three_hump_camel_stacks_its_two_functions() -> None:
    """The composite columns equal Goldstein-Price and three-hump camel on the same rows."""
    from designoptpy.point.benchmarks import goldstein_price, three_hump_camel

    points = np.array([[0.0, -1.0], [0.5, 0.5]])
    result = goldstein_price_three_hump_camel(points)
    np.testing.assert_allclose(result[:, 0], goldstein_price(points))
    np.testing.assert_allclose(result[:, 1], three_hump_camel(points))


def test_colville_dixon_price_stacks_its_two_functions() -> None:
    """Colville-Dixon-Price gives the hand-computed values in the correct rows and columns."""
    from designoptpy.point.benchmarks import colville, dixon_price

    points = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 1.0, 1.0]])
    result = colville_dixon_price(points)
    # Origin: Colville 1 + 1 + 10.1*2 + 19.8 = 42 and Dixon-Price 1.
    # At (2, 1, 1, 1): Colville 100*3**2 + 1 = 901 and Dixon-Price 1 + 0 + 3 + 4 = 8.
    np.testing.assert_allclose(result, [[42.0, 1.0], [901.0, 8.0]])
    np.testing.assert_allclose(result[:, 0], colville(points))
    np.testing.assert_allclose(result[:, 1], dixon_price(points))


def test_pull_in_gap_is_exactly_one_third_of_the_rest_gap() -> None:
    """The actuator pull-in displacement equals one third of the rest gap."""
    design = np.array([[6.0, 500.0, 2.0]])
    result = electrostatic_parallel_plate_micro_actuator_model(design)
    assert float(result[0, 0]) == pytest.approx(6.0 / 3.0, abs=5e-13)


def test_fourth_column_overrides_vacuum_permittivity() -> None:
    """An explicit fourth-column permittivity replaces the vacuum default in the pull-in voltage."""
    result_default = electrostatic_parallel_plate_micro_actuator_model(
        np.array([[3.0, 1000.0, 1.0]])
    )
    assert result_default.shape == (1, 2)
    np.testing.assert_allclose(result_default, [[1.0, 30.05873007793934]], rtol=1e-9, atol=1e-9)
    # Voltage scales with 1/sqrt(permittivity). 35.4167512512 pF/m is four times the vacuum
    # permittivity, so it halves the default voltage.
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
    """The actuator model rejects a wrong column count or a nonfinite value."""
    with pytest.raises(ValueError, match="requires 3 or 4 dimensions"):
        electrostatic_parallel_plate_micro_actuator_model(np.ones((2, 2)))
    with pytest.raises(ValueError):
        electrostatic_parallel_plate_micro_actuator_model(np.array([[1.0, 2.0, np.nan]]))
