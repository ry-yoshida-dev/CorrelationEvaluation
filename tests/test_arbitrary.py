import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from correlation_evaluation import (
    AdjustedMutualInformation,
    ChatterjeeXi,
    ContingencyCoefficient,
    CorrelationRatio,
    CramersV,
    DistanceCorrelation,
    EntropyAverage,
    GoodmanKruskalLambda,
    GoodmanKruskalTau,
    HilbertSchmidt,
    HoeffdingD,
    MultiscaleGraph,
    MutualInformation,
    NearestNeighborMutualInformation,
    NormalizedMutualInformation,
    Pearson,
    TheilsU,
    TschuprowT,
)

from .two_by_two_table import CHI_SQUARE, X, Y


def parabola() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x: NDArray[np.float64] = np.linspace(-1.0, 1.0, 201)
    return x, x**2


def independent() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng: np.random.Generator = np.random.default_rng(0)
    return rng.standard_normal(200), rng.standard_normal(200)


def assert_detects_nonlinear_dependence(
    metric: ChatterjeeXi
    | DistanceCorrelation
    | HilbertSchmidt
    | HoeffdingD
    | NearestNeighborMutualInformation,
    threshold: float,
) -> None:
    dependent_x: NDArray[np.float64]
    dependent_y: NDArray[np.float64]
    dependent_x, dependent_y = parabola()
    assert abs(Pearson().evaluate(dependent_x, dependent_y).statistic or 0.0) < 1e-9
    dependent: float | None = metric.evaluate(dependent_x, dependent_y).statistic
    noise_x: NDArray[np.float64]
    noise_y: NDArray[np.float64]
    noise_x, noise_y = independent()
    null: float | None = metric.evaluate(noise_x, noise_y).statistic
    assert dependent is not None
    assert null is not None
    assert dependent > threshold
    assert abs(null) < threshold


def test_chatterjee_xi_detects_nonlinear_dependence() -> None:
    assert_detects_nonlinear_dependence(ChatterjeeXi(), 0.3)


def test_chatterjee_xi_is_asymmetric() -> None:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    x, y = parabola()
    forward: float | None = ChatterjeeXi().evaluate(x, y).statistic
    backward: float | None = ChatterjeeXi().evaluate(y, x).statistic
    assert forward is not None
    assert backward is not None
    assert forward > backward + 0.5


def test_chatterjee_xi_hand_computed_value() -> None:
    # 1 - 3 * sum(|r[i+1] - r[i]|) / (n^2 - 1) with ranks 1, 3, 2, 4.
    result = ChatterjeeXi(is_y_continuous=True).evaluate([1, 2, 3, 4], [1, 3, 2, 4])
    assert result.statistic == pytest.approx(1 - 3 * 5 / 15)


def test_hoeffding_d_detects_nonlinear_dependence() -> None:
    assert_detects_nonlinear_dependence(HoeffdingD(), 0.1)


def test_hoeffding_d_perfect_monotonic_relationship_is_one() -> None:
    x: NDArray[np.float64] = np.arange(10.0)
    assert HoeffdingD().evaluate(x, x**3).statistic == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([1, 2, 3, 4, 5, 6], [2, 1, 4, 3, 6, 5]),
        ([1, 2, 3, 4, 5, 6, 7], [3, 1, 7, 2, 6, 4, 5]),
    ],
)
def test_hoeffding_d_matches_the_u_statistic_definition(
    x: list[int], y: list[int]
) -> None:
    assert HoeffdingD().evaluate(x, y).statistic == pytest.approx(
        brute_force_hoeffding(x, y)
    )


def brute_force_hoeffding(x: list[int], y: list[int]) -> float:
    # Hoeffding's symmetric kernel over all 5-subsets of untied samples.
    def psi(a: int, b: int, c: int) -> int:
        return int(a >= b) - int(a >= c)

    kernels: list[float] = []
    for subset in itertools.combinations(range(len(x)), 5):
        for i, j, k, p, q in itertools.permutations(subset):
            kernels.append(
                0.25
                * psi(x[i], x[j], x[k])
                * psi(x[i], x[p], x[q])
                * psi(y[i], y[j], y[k])
                * psi(y[i], y[p], y[q])
            )
    return 30 * float(np.mean(kernels))


def test_distance_correlation_detects_nonlinear_dependence() -> None:
    assert_detects_nonlinear_dependence(DistanceCorrelation(), 0.3)


def test_distance_correlation_linear_relationship_is_perfect() -> None:
    x: NDArray[np.float64] = np.arange(10.0)
    assert DistanceCorrelation().evaluate(x, 3 * x + 1).statistic == pytest.approx(1.0)


def test_distance_correlation_bias_correction_shrinks_the_null() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.float64] = rng.standard_normal(30)
    y: NDArray[np.float64] = rng.standard_normal(30)
    corrected = (
        DistanceCorrelation(is_squared=True, is_bias_corrected=True)
        .evaluate(x, y)
        .statistic
    )
    plain = DistanceCorrelation().evaluate(x, y).statistic
    assert corrected is not None
    assert plain is not None
    assert abs(corrected) < plain**2


def test_distance_correlation_accepts_multivariate_input() -> None:
    x: NDArray[np.float64] = np.random.default_rng(0).standard_normal((30, 3))
    assert DistanceCorrelation().evaluate(x, x[:, :2]).statistic is not None


def test_hilbert_schmidt_detects_nonlinear_dependence() -> None:
    assert_detects_nonlinear_dependence(HilbertSchmidt(), 0.2)


def test_hilbert_schmidt_identical_variables_are_perfect() -> None:
    x: NDArray[np.float64] = np.arange(10.0)
    assert HilbertSchmidt(bandwidth=2.0).evaluate(x, x).statistic == pytest.approx(1.0)


def test_hilbert_schmidt_invalid_bandwidth_is_rejected() -> None:
    with pytest.raises(ValueError, match="bandwidth"):
        _ = HilbertSchmidt(bandwidth=0.0)


def test_multiscale_graph_detects_dependence_and_is_reproducible() -> None:
    x: NDArray[np.float64] = np.linspace(-1.0, 1.0, 20)
    metric: MultiscaleGraph = MultiscaleGraph()
    first = metric.evaluate(x, x**2)
    assert first.p_value is not None
    assert first.p_value < 0.05
    assert first == metric.evaluate(x, x**2)


def test_multiscale_graph_too_few_samples_is_undefined() -> None:
    assert (
        MultiscaleGraph().evaluate([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]).statistic is None
    )


def test_nearest_neighbor_mutual_information_detects_nonlinear_dependence() -> None:
    assert_detects_nonlinear_dependence(NearestNeighborMutualInformation(), 0.3)


def test_nearest_neighbor_mutual_information_scaled_value_approximates_pearson_for_normal_data() -> (
    None
):
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.float64] = rng.standard_normal(5000)
    y: NDArray[np.float64] = 0.8 * x + 0.6 * rng.standard_normal(5000)
    metric: NearestNeighborMutualInformation = NearestNeighborMutualInformation(
        is_correlation_scaled=True
    )
    assert metric.evaluate(x, y).statistic == pytest.approx(0.8, abs=0.03)


def test_nearest_neighbor_mutual_information_fewer_samples_than_neighbors_is_undefined() -> (
    None
):
    metric: NearestNeighborMutualInformation = NearestNeighborMutualInformation(
        num_neighbors=5
    )
    assert metric.evaluate([1, 2, 3, 4], [1, 3, 2, 4]).statistic is None


def test_chatterjee_xi_tied_x_ignores_the_order_of_the_samples() -> None:
    x: NDArray[np.float64] = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    first: float | None = ChatterjeeXi().evaluate(x, [1, 2, 3, 4, 5, 6]).statistic
    second: float | None = ChatterjeeXi().evaluate(x, [3, 1, 2, 6, 4, 5]).statistic
    assert first == pytest.approx(second)


def test_chatterjee_xi_without_ties_does_not_depend_on_the_seed() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.float64] = rng.standard_normal(40)
    y: NDArray[np.float64] = x + rng.standard_normal(40)
    assert ChatterjeeXi(random_state=1).evaluate(x, y).statistic == pytest.approx(
        ChatterjeeXi(random_state=2).evaluate(x, y).statistic
    )


def test_chatterjee_xi_tied_x_breaks_ties_by_the_seed() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.float64] = rng.integers(0, 3, 40).astype(np.float64)
    y: NDArray[np.float64] = rng.standard_normal(40)
    values: set[float | None] = {
        ChatterjeeXi(random_state=seed).evaluate(x, y).statistic for seed in range(5)
    }
    assert len(values) > 1


def test_chatterjee_xi_negative_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="random_state"):
        _ = ChatterjeeXi(random_state=-1)


def test_correlation_ratio_hand_computed_value() -> None:
    # Group means 2 and 4 around 3: between 2 * 1 + 2 * 1 = 4, total 4 + 2 = 6.
    result = CorrelationRatio().evaluate(["a", "a", "b", "b"], [1, 3, 3, 5])
    assert result.statistic == pytest.approx(math.sqrt(4 / 8))


def test_correlation_ratio_matches_one_way_analysis_of_variance() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    y: NDArray[np.float64] = rng.standard_normal(30)
    x: NDArray[np.int64] = np.repeat(np.arange(3), 10)
    result = CorrelationRatio().evaluate(x, y)
    assert result.p_value == pytest.approx(
        stats.f_oneway(y[:10], y[10:20], y[20:]).pvalue
    )


def test_correlation_ratio_with_one_degree_of_freedom() -> None:
    # Between 6 and within 2 give F = 3; F(1, 1) is a squared Cauchy variable, so that
    # p = 1 - 2 * atan(sqrt(3)) / pi = 1 / 3.
    result = CorrelationRatio().evaluate([0, 0, 1], [1, 3, 5])
    assert result.statistic == pytest.approx(math.sqrt(6 / 8))
    assert result.p_value == pytest.approx(1 / 3)


def test_bias_corrected_cramers_v_of_a_table_with_fewer_columns() -> None:
    # Counts [[10, 0], [0, 10], [5, 5]]: chi-square 20, so the corrected squared phi is
    # 20 / 30 - 2 / 29 = 52 / 87, over the corrected column count less one, 28 / 29.
    x = [0] * 10 + [1] * 10 + [2] * 10
    y = [0] * 10 + [1] * 10 + [0, 1] * 5
    metric = CramersV(is_bias_corrected=True)
    assert metric.evaluate(x, y).statistic == pytest.approx(math.sqrt(13 / 21))
    assert metric.evaluate(y, x).statistic == pytest.approx(math.sqrt(13 / 21))


def test_correlation_ratio_one_sample_per_group_has_no_test() -> None:
    result = CorrelationRatio().evaluate([0, 1, 2], [1, 2, 4])
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value is None


def test_correlation_ratio_tiny_values_keep_their_value() -> None:
    values: NDArray[np.float64] = np.array([1.0, 2.0, 3.0])
    assert CorrelationRatio().evaluate(
        [0, 0, 1], values * 1e-200
    ).statistic == pytest.approx(
        CorrelationRatio().evaluate([0, 0, 1], values).statistic
    )


@pytest.mark.parametrize("value", [0.1, 0.3, 0.7, 1e6 + 0.1])
def test_correlation_ratio_perfect_separation_has_zero_p_value(value: float) -> None:
    result = CorrelationRatio().evaluate(
        [0, 0, 0, 1, 1, 1], [value, value, value, 2 * value, 2 * value, 2 * value]
    )
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value == 0.0


def test_chi_square_associations_cramers_v() -> None:
    result = CramersV().evaluate(X, Y)
    assert result.statistic == pytest.approx(math.sqrt(CHI_SQUARE / 20))
    assert result.p_value == pytest.approx(float(stats.chi2.sf(CHI_SQUARE, 1)))


def test_chi_square_associations_tschuprow_t_equals_cramers_v_for_square_tables() -> (
    None
):
    assert TschuprowT().evaluate(X, Y).statistic == pytest.approx(
        CramersV().evaluate(X, Y).statistic
    )


def test_chi_square_associations_tschuprow_t_stays_below_one_for_rectangular_tables() -> (
    None
):
    x: list[int] = [0, 0, 1, 1, 2, 2]
    y: list[int] = [0, 0, 1, 1, 1, 1]
    statistic: float | None = TschuprowT().evaluate(x, y).statistic
    assert statistic is not None
    assert statistic < 1
    assert CramersV().evaluate(x, y).statistic == pytest.approx(1.0)


def test_chi_square_associations_contingency_coefficient() -> None:
    assert ContingencyCoefficient().evaluate(X, Y).statistic == pytest.approx(
        math.sqrt(CHI_SQUARE / (CHI_SQUARE + 20))
    )


def test_chi_square_associations_bias_correction_shrinks_the_null() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.int64] = rng.integers(0, 4, 100)
    y: NDArray[np.int64] = rng.integers(0, 4, 100)
    corrected = CramersV(is_bias_corrected=True).evaluate(x, y).statistic
    plain = CramersV().evaluate(x, y).statistic
    assert corrected is not None
    assert plain is not None
    assert corrected < plain


def test_chi_square_associations_bias_correction_keeps_perfect_association() -> None:
    x: NDArray[np.int64] = np.repeat(np.arange(3), 30)
    assert CramersV(is_bias_corrected=True).evaluate(x, x).statistic == pytest.approx(
        1.0
    )


def test_information_metrics_theils_u_is_directional() -> None:
    # y is a function of x, so x removes all of the entropy of y, but not vice versa.
    x: list[int] = [0, 1, 2, 3, 0, 1, 2, 3]
    y: list[int] = [0, 0, 1, 1, 0, 0, 1, 1]
    assert TheilsU().evaluate(x, y).statistic == pytest.approx(1.0)
    assert TheilsU().evaluate(y, x).statistic == pytest.approx(0.5)


def test_information_metrics_mutual_information_in_nats() -> None:
    x: list[int] = [0, 0, 1, 1]
    assert MutualInformation().evaluate(x, x).statistic == pytest.approx(math.log(2))


def test_information_metrics_mutual_information_of_a_constant_is_zero() -> None:
    assert MutualInformation().evaluate([0, 1], [1, 1]).statistic == pytest.approx(0.0)


def test_information_metrics_normalized_mutual_information_uses_the_chosen_average() -> (
    None
):
    x: list[int] = [0, 1, 2, 3, 0, 1, 2, 3]
    y: list[int] = [0, 0, 1, 1, 0, 0, 1, 1]
    minimum = NormalizedMutualInformation(average=EntropyAverage.MIN)
    maximum = NormalizedMutualInformation(average=EntropyAverage.MAX)
    assert minimum.evaluate(x, y).statistic == pytest.approx(1.0)
    assert maximum.evaluate(x, y).statistic == pytest.approx(0.5)


def test_information_metrics_adjusted_mutual_information_is_near_zero_under_independence() -> (
    None
):
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.int64] = rng.integers(0, 4, 200)
    y: NDArray[np.int64] = rng.integers(0, 4, 200)
    assert AdjustedMutualInformation().evaluate(x, y).statistic == pytest.approx(
        0.0, abs=0.02
    )


def test_goodman_kruskal_lambda_hand_computed_value() -> None:
    # Without x, 5 errors; with x, 0 errors from x = 0 and 5 from x = 1.
    assert GoodmanKruskalLambda().evaluate(X, Y).statistic == pytest.approx(0.0)
    assert GoodmanKruskalLambda().evaluate(Y, X).statistic == pytest.approx(
        (15 - 10 + 5 - 5) / 10
    )


def test_goodman_kruskal_tau_hand_computed_value() -> None:
    marginal_error: float = 1 - (0.75**2 + 0.25**2)
    conditional_error: float = 0.5 * 0.0 + 0.5 * 0.5
    assert GoodmanKruskalTau().evaluate(X, Y).statistic == pytest.approx(
        (marginal_error - conditional_error) / marginal_error
    )


def test_goodman_kruskal_perfect_prediction_is_one() -> None:
    x: list[int] = [0, 0, 1, 1, 2, 2]
    y: list[int] = [0, 0, 1, 1, 1, 1]
    assert GoodmanKruskalLambda().evaluate(x, y).statistic == pytest.approx(1.0)
    assert GoodmanKruskalTau().evaluate(x, y).statistic == pytest.approx(1.0)


def test_chi_square_associations_bias_correction_hand_computed_value() -> None:
    # phi^2 = 1/3 - 1/19, and both dimensions shrink from 2 to 2 - 1/19.
    result = CramersV(is_bias_corrected=True).evaluate(X, Y)
    assert result.statistic == pytest.approx(math.sqrt((1 / 3 - 1 / 19) / (1 - 1 / 19)))
    assert result.p_value == pytest.approx(float(stats.chi2.sf(CHI_SQUARE, 1)))


def test_information_metrics_mutual_information_exceeds_one_for_many_labels() -> None:
    x: list[int] = [0, 1, 2, 3]
    assert MutualInformation().evaluate(x, x).statistic == pytest.approx(math.log(4))


@pytest.mark.parametrize(
    ("average", "expected"),
    [
        # x has an entropy of ln 4, y of ln 2, and they share ln 2.
        (EntropyAverage.ARITHMETIC, 2 / 3),
        (EntropyAverage.GEOMETRIC, 1 / math.sqrt(2)),
        (EntropyAverage.MIN, 1.0),
        (EntropyAverage.MAX, 0.5),
    ],
)
def test_information_metrics_every_average_normalizes_mutual_information(
    average: EntropyAverage, expected: float
) -> None:
    x: list[int] = [0, 1, 2, 3, 0, 1, 2, 3]
    y: list[int] = [0, 0, 1, 1, 0, 0, 1, 1]
    metric = NormalizedMutualInformation(average=average)
    assert metric.evaluate(x, y).statistic == pytest.approx(expected)


def test_counts_of_neighbors_and_permutations_must_be_positive() -> None:
    with pytest.raises(ValueError, match="num_neighbors"):
        _ = NearestNeighborMutualInformation(num_neighbors=0)
    with pytest.raises(ValueError, match="num_permutations"):
        _ = MultiscaleGraph(num_permutations=0)
    assert NearestNeighborMutualInformation(num_neighbors=1).num_neighbors == 1
    assert MultiscaleGraph(num_permutations=1).num_permutations == 1


def test_labels_must_be_one_dimensional() -> None:
    with pytest.raises(ValueError, match="x must be 1-D"):
        _ = CramersV().evaluate([[0, 1], [1, 0]], [0, 1])
