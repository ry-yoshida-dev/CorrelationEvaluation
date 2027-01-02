import math

import numpy as np
import pytest
from data_scaler import FeatureScaling
from numpy.typing import NDArray
from scipy import stats

from correlation_evaluation import (
    Alternative,
    Biserial,
    BiweightMidcorrelation,
    Canonical,
    ConfidenceInterval,
    CorrelationResult,
    Cosine,
    LaggedPearson,
    Matthews,
    Partial,
    Pearson,
    PercentageBend,
    Phi,
    PointBiserial,
    Polychoric,
    Polyserial,
    RVCoefficient,
    Semipartial,
    Spearman,
    Tetrachoric,
    Winsorized,
)
from correlation_evaluation.computation import BivariateNormal

from .two_by_two_table import CHI_SQUARE, X, Y


def test_pearson_hand_computed_value() -> None:
    result: CorrelationResult = Pearson().evaluate([1, 2, 3, 4], [1, 3, 2, 4])
    assert result.statistic == pytest.approx(0.8)
    assert result.p_value == pytest.approx(0.2)


def test_pearson_confidence_interval_contains_the_statistic() -> None:
    result: CorrelationResult = Pearson(confidence_level=0.9).evaluate(
        [1, 2, 3, 4, 5, 6], [2, 1, 4, 3, 6, 5]
    )
    interval: ConfidenceInterval | None = result.confidence_interval
    assert interval is not None
    assert result.statistic is not None
    assert interval.low < result.statistic < interval.high
    assert interval.level == 0.9


def test_pearson_one_sided_alternative_halves_the_p_value() -> None:
    x: list[int] = [1, 2, 3, 4, 5]
    y: list[int] = [1, 3, 2, 5, 4]
    two_sided: float | None = Pearson().evaluate(x, y).p_value
    greater: float | None = (
        Pearson(alternative=Alternative.GREATER).evaluate(x, y).p_value
    )
    assert two_sided is not None
    assert greater == pytest.approx(two_sided / 2)


def test_cosine_hand_computed_value() -> None:
    result: CorrelationResult = Cosine().evaluate([1, 0], [1, 1])
    assert result.statistic == pytest.approx(1 / math.sqrt(2))


def test_cosine_constant_input_is_defined() -> None:
    assert Cosine().evaluate([1, 1], [2, 2]).statistic == pytest.approx(1.0)


def test_cosine_zero_vector_is_undefined() -> None:
    assert Cosine().evaluate([0, 0], [1, 2]).statistic is None


def test_lagged_pearson_recovers_a_known_delay() -> None:
    x: NDArray[np.float64] = np.random.default_rng(0).standard_normal(50)
    y: NDArray[np.float64] = np.roll(x, 2)
    assert LaggedPearson(lag=2).evaluate(x, y).statistic == pytest.approx(1.0)
    assert LaggedPearson(lag=-2).evaluate(y, x).statistic == pytest.approx(1.0)


def test_lagged_pearson_zero_lag_equals_pearson() -> None:
    x: list[int] = [1, 2, 3, 4, 5]
    y: list[int] = [1, 3, 2, 5, 4]
    assert LaggedPearson(lag=0).evaluate(x, y).statistic == pytest.approx(
        Pearson().evaluate(x, y).statistic
    )


def test_lagged_pearson_lag_beyond_the_data_is_undefined() -> None:
    assert LaggedPearson(lag=3).evaluate([1, 2, 3, 4], [1, 2, 4, 3]).statistic is None


def test_lagged_pearson_constant_overlap_is_undefined() -> None:
    x: list[int] = [1, 1, 1, 1, 9]
    y: list[int] = [1, 2, 3, 4, 5]
    assert LaggedPearson(lag=1).evaluate(x, y).statistic is None


def covariate_sample() -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    rng: np.random.Generator = np.random.default_rng(0)
    z: NDArray[np.float64] = rng.standard_normal(200)
    return (
        z + 0.1 * rng.standard_normal(200),
        z + 0.1 * rng.standard_normal(200),
        z,
    )


def test_partial_without_covariates_works_from_three_samples() -> None:
    # r = 1 / 2 gives t = 1 / sqrt(3) with one degree of freedom, where t is Cauchy.
    result = Partial().evaluate([0, 1, 2], [0, 2, 1])
    assert result.statistic == pytest.approx(0.5)
    assert result.p_value == pytest.approx(2 / 3)
    assert Partial().evaluate([0, 1], [0, 2]).statistic is None


def test_covariate_adjusted_partial_removes_a_confounder() -> None:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    x, y, z = covariate_sample()
    statistic: float | None = Partial(covariates=z).evaluate(x, y).statistic
    raw: float | None = Pearson().evaluate(x, y).statistic
    assert statistic is not None
    assert raw is not None
    assert raw > 0.9
    assert abs(statistic) < 0.2


def test_covariate_adjusted_partial_matches_the_recursive_formula() -> None:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    x, y, z = covariate_sample()
    r_xy: float = float(stats.pearsonr(x, y).statistic)
    r_xz: float = float(stats.pearsonr(x, z).statistic)
    r_yz: float = float(stats.pearsonr(y, z).statistic)
    expected: float = (r_xy - r_xz * r_yz) / math.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    assert Partial(covariates=z).evaluate(x, y).statistic == pytest.approx(expected)
    assert Semipartial(covariates=z).evaluate(x, y).statistic == pytest.approx(
        (r_xy - r_xz * r_yz) / math.sqrt(1 - r_yz**2)
    )


def test_covariate_adjusted_rank_based_partial_ignores_monotonic_transforms() -> None:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    x, y, z = covariate_sample()
    ranked: Partial = Partial(covariates=z, is_rank_based=True)
    assert ranked.evaluate(np.exp(x), y).statistic == pytest.approx(
        ranked.evaluate(x, y).statistic
    )


def test_covariate_adjusted_fully_explained_variable_is_undefined() -> None:
    z: NDArray[np.float64] = np.arange(10.0)
    y: list[int] = [1, 3, 2, 5, 4, 7, 6, 9, 8, 10]
    assert Partial(covariates=z).evaluate(2 * z + 1, y).statistic is None


@pytest.mark.parametrize("is_rank_based", [False, True])
def test_covariate_adjusted_without_covariates_is_the_plain_correlation(
    is_rank_based: bool,
) -> None:
    rng: np.random.Generator = np.random.default_rng(3)
    x: NDArray[np.float64] = rng.standard_normal(25)
    y: NDArray[np.float64] = x + rng.standard_normal(25)
    plain: CorrelationResult = (
        Spearman().evaluate(x, y) if is_rank_based else Pearson().evaluate(x, y)
    )
    for metric in (
        Partial(is_rank_based=is_rank_based),
        Semipartial(is_rank_based=is_rank_based),
    ):
        result: CorrelationResult = metric.evaluate(x, y)
        assert result.statistic == pytest.approx(plain.statistic)
        assert result.p_value == pytest.approx(plain.p_value)


def test_covariate_adjusted_with_covariates_attaches_them() -> None:
    z: NDArray[np.float64] = np.arange(10.0) ** 2
    metric: Partial = Partial(is_rank_based=True).with_covariates(z)
    assert metric == Partial(is_rank_based=True, covariates=z)
    with pytest.raises(ValueError, match="finite"):
        _ = Partial().with_covariates([1.0, np.nan])


def test_covariate_adjusted_misaligned_covariates_are_rejected() -> None:
    with pytest.raises(ValueError, match="one row per sample"):
        _ = Partial(covariates=np.arange(3.0)).evaluate([1, 2, 3, 4], [1, 3, 2, 4])


def test_covariate_adjusted_invalid_covariates_are_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        _ = Partial(covariates=np.array([1.0, np.nan]))


def test_covariate_adjusted_semipartial_p_value_tests_the_partial_correlation() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    z: NDArray[np.float64] = rng.standard_normal(50)
    x: NDArray[np.float64] = 0.9 * z + 0.4 * rng.standard_normal(50)
    y: NDArray[np.float64] = z + x + rng.standard_normal(50)
    semipartial = Semipartial(covariates=z).evaluate(x, y)
    partial = Partial(covariates=z).evaluate(x, y)
    assert semipartial.statistic != pytest.approx(partial.statistic)
    assert semipartial.p_value == pytest.approx(partial.p_value)


def test_covariate_adjusted_semipartial_p_value_is_calibrated_under_the_null() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    num_rejected: int = 0
    num_repetitions: int = 1000
    for _ in range(num_repetitions):
        z: NDArray[np.float64] = rng.standard_normal(50)
        x: NDArray[np.float64] = 0.95 * z + 0.3 * rng.standard_normal(50)
        y: NDArray[np.float64] = z + rng.standard_normal(50)
        p_value: float | None = Semipartial(covariates=z).evaluate(x, y).p_value
        assert p_value is not None
        num_rejected += p_value < 0.05
    assert 0.03 < num_rejected / num_repetitions < 0.07


def test_covariate_adjusted_semipartial_of_explained_x_has_no_p_value() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    z: NDArray[np.float64] = rng.standard_normal(20)
    result = Semipartial(covariates=z).evaluate(2 * z + 1, rng.standard_normal(20))
    assert result.statistic == pytest.approx(0.0, abs=1e-9)
    assert result.p_value is None


def test_pearson_p_value_stays_at_most_one() -> None:
    # An exact zero correlation, whose p-value rounds to just above 1 in SciPy.
    assert Pearson().evaluate([1, 0, 2], [1, 2, 2]).p_value == 1.0


def test_covariate_adjusted_collinear_covariates_count_once() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    z: NDArray[np.float64] = rng.standard_normal(30)
    x: NDArray[np.float64] = z + rng.standard_normal(30)
    y: NDArray[np.float64] = z + rng.standard_normal(30)
    expected: CorrelationResult = Partial(covariates=z).evaluate(x, y)
    for covariates in (np.column_stack([z, z]), np.column_stack([z, np.ones(30)])):
        result: CorrelationResult = Partial(covariates=covariates).evaluate(x, y)
        assert result.statistic == pytest.approx(expected.statistic)
        assert result.p_value == pytest.approx(expected.p_value)


@pytest.mark.parametrize("metric_type", [Partial, Semipartial])
def test_covariate_adjusted_is_undefined_without_degrees_of_freedom(
    metric_type: type[Partial] | type[Semipartial],
) -> None:
    metric: Partial | Semipartial = metric_type(covariates=np.array([1.0, 3.0, 2.0]))
    assert metric.evaluate([1, 2, 4], [3, 1, 5]).statistic is None


@pytest.mark.parametrize(
    ("x", "y"), [([1, 1, 1], [1, 2, 3]), ([1, 2], [1, 2])], ids=["constant", "few"]
)
def test_covariate_adjusted_misaligned_covariates_are_rejected_for_undefined_input(
    x: list[int], y: list[int]
) -> None:
    with pytest.raises(ValueError, match="one row per sample"):
        _ = Partial(covariates=np.arange(4.0)).evaluate(x, y)


def test_pearson_perfect_correlation_of_three_samples_has_a_quiet_interval() -> None:
    interval: ConfidenceInterval | None = (
        Pearson().evaluate([0, 0, 1], [0, 0, 1]).confidence_interval
    )
    assert interval is not None
    assert (interval.low, interval.high) == (-1.0, 1.0)


def sample_with_outlier() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.float64] = rng.standard_normal(100)
    y: NDArray[np.float64] = x + 0.5 * rng.standard_normal(100)
    x[0], y[0] = 100.0, -100.0
    return x, y


@pytest.mark.parametrize(
    "metric", [BiweightMidcorrelation(), PercentageBend(), Winsorized()]
)
def test_resists_an_outlier_that_flips_pearson(
    metric: BiweightMidcorrelation | PercentageBend | Winsorized,
) -> None:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    x, y = sample_with_outlier()
    pearson: float | None = Pearson().evaluate(x, y).statistic
    robust: float | None = metric.evaluate(x, y).statistic
    assert pearson is not None
    assert robust is not None
    assert pearson < 0
    assert robust > 0.6


def test_biweight_midcorrelation_equals_pearson_when_the_constant_is_large() -> None:
    x: list[float] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.5]
    y: list[float] = [2.0, 1.0, 4.0, 3.5, 6.0, 5.0]
    # The weights flatten, but the deviations stay centered on the medians.
    huge: float | None = (
        BiweightMidcorrelation(tuning_constant=1e6).evaluate(x, y).statistic
    )
    assert huge == pytest.approx(Pearson().evaluate(x, y).statistic, abs=0.01)


def test_biweight_midcorrelation_zero_median_absolute_deviation_is_undefined() -> None:
    metric: BiweightMidcorrelation = BiweightMidcorrelation()
    assert metric.evaluate([1, 1, 1, 1, 9], [1, 2, 3, 4, 5]).statistic is None


def test_biweight_midcorrelation_invalid_constant_is_rejected() -> None:
    with pytest.raises(ValueError, match="tuning_constant"):
        _ = BiweightMidcorrelation(tuning_constant=0.0)


def test_percentage_bend_monotone_linear_data_is_perfect() -> None:
    result = PercentageBend().evaluate(np.arange(20.0), 2 * np.arange(20.0))
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value == 0.0


def test_percentage_bend_invalid_bend_is_rejected() -> None:
    with pytest.raises(ValueError, match="bend"):
        _ = PercentageBend(bend=0.6)


def test_winsorized_zero_limit_equals_pearson() -> None:
    x: list[int] = [1, 2, 3, 4, 5]
    y: list[int] = [1, 3, 2, 5, 4]
    result = Winsorized(limit=0.0).evaluate(x, y)
    reference = Pearson().evaluate(x, y)
    assert result.statistic == pytest.approx(reference.statistic)
    assert result.p_value == pytest.approx(reference.p_value)


def test_winsorized_hand_computed_value() -> None:
    # One value per tail becomes its neighbor, so x becomes 2, 2, 3, 4, 4.
    result = Winsorized(limit=0.2).evaluate([1, 2, 3, 4, 5], [5, 2, 3, 4, 1])
    # Likewise, y becomes 4, 2, 3, 4, 2.
    assert result.statistic == pytest.approx(
        stats.pearsonr([2, 2, 3, 4, 4], [4, 2, 3, 4, 2]).statistic
    )


def test_winsorized_invalid_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="limit"):
        _ = Winsorized(limit=0.5)


def test_biweight_midcorrelation_without_weights_off_the_median_is_undefined() -> None:
    metric: BiweightMidcorrelation = BiweightMidcorrelation(tuning_constant=0.5)
    assert metric.evaluate([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]).statistic is None


def test_r_v_coefficient_equals_squared_pearson_for_vectors() -> None:
    x: list[int] = [1, 2, 3, 4, 5]
    y: list[int] = [1, 3, 2, 5, 4]
    pearson: float | None = Pearson().evaluate(x, y).statistic
    assert pearson is not None
    assert RVCoefficient().evaluate(x, y).statistic == pytest.approx(pearson**2)


def test_r_v_coefficient_ignores_rotation() -> None:
    x: NDArray[np.float64] = np.random.default_rng(0).standard_normal((30, 2))
    rotation: NDArray[np.float64] = np.array([[0.6, -0.8], [0.8, 0.6]])
    assert RVCoefficient().evaluate(x, x @ rotation).statistic == pytest.approx(1.0)


def test_canonical_equals_absolute_pearson_for_vectors() -> None:
    x: list[int] = [1, 2, 3, 4, 5]
    y: list[int] = [5, 3, 4, 1, 2]
    pearson: float | None = Pearson().evaluate(x, y).statistic
    assert pearson is not None
    assert Canonical().evaluate(x, y).statistic == pytest.approx(abs(pearson))


def test_canonical_finds_the_shared_direction() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    shared: NDArray[np.float64] = rng.standard_normal(500)
    x: NDArray[np.float64] = np.column_stack([shared, rng.standard_normal(500)])
    y: NDArray[np.float64] = np.column_stack([rng.standard_normal(500), shared])
    assert Canonical().evaluate(x, y).statistic == pytest.approx(1.0)


def test_canonical_handles_duplicate_columns() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    x: NDArray[np.float64] = rng.standard_normal(50)
    y: NDArray[np.float64] = x + rng.standard_normal(50)
    expected: float | None = Canonical().evaluate(x, y).statistic
    assert Canonical().evaluate(np.column_stack([x, x]), y).statistic == pytest.approx(
        expected
    )


def test_canonical_too_many_features_is_undefined() -> None:
    x: NDArray[np.float64] = np.random.default_rng(0).standard_normal((4, 2))
    assert Canonical().evaluate(x, x[:, ::-1]).statistic is None


def test_r_v_coefficient_tiny_values_keep_their_value() -> None:
    values: NDArray[np.float64] = np.array([1.0, 2.0, 3.0]) * 1e-200
    assert RVCoefficient().evaluate(values, values).statistic == pytest.approx(1.0)


def test_point_biserial_equals_pearson_on_codes() -> None:
    x: list[int] = [0, 0, 0, 1, 1, 1]
    y: list[float] = [1.0, 2.0, 3.0, 2.5, 4.0, 5.0]
    assert PointBiserial().evaluate(x, y).statistic == pytest.approx(
        Pearson().evaluate(x, y).statistic
    )


def test_point_biserial_accepts_string_labels() -> None:
    result = PointBiserial().evaluate(["a", "a", "b", "b"], [1.0, 2.0, 3.0, 5.0])
    assert result.statistic is not None
    assert result.statistic > 0


def expand_table(counts: list[list[int]]) -> tuple[list[int], list[int]]:
    x: list[int] = []
    y: list[int] = []
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            x.extend([i] * count)
            y.extend([j] * count)
    return x, y


@pytest.mark.parametrize("correlation", [-0.9, -0.3, 0.0, 0.5, 0.95])
def test_bivariate_normal_matches_scipy(correlation: float) -> None:
    limits: NDArray[np.float64] = np.array([-2.0, -0.5, 0.0, 0.7, 3.0])
    h: NDArray[np.float64]
    k: NDArray[np.float64]
    h, k = np.meshgrid(limits, limits, indexing="ij")
    distribution = stats.multivariate_normal(
        cov=[[1.0, correlation], [correlation, 1.0]]
    )
    expected: NDArray[np.float64] = np.asarray(distribution.cdf(np.dstack([h, k])))
    assert BivariateNormal.cdf(h, k, correlation) == pytest.approx(expected, abs=1e-4)


def test_tetrachoric_balanced_table_has_a_closed_form() -> None:
    # With median splits, P(both low) = 1/4 + arcsin(r) / (2 pi).
    x, y = expand_table([[40, 10], [10, 40]])
    assert Tetrachoric().evaluate(x, y).statistic == pytest.approx(
        math.sin(math.pi / 2 * 0.6), abs=1e-4
    )


def test_tetrachoric_independent_table_is_zero() -> None:
    x, y = expand_table([[30, 10], [60, 20]])
    assert Tetrachoric().evaluate(x, y).statistic == pytest.approx(0.0, abs=1e-4)


def test_tetrachoric_empty_cell_reaches_the_boundary() -> None:
    x, y = expand_table([[30, 0], [10, 30]])
    statistic: float | None = Tetrachoric().evaluate(x, y).statistic
    assert statistic is not None
    assert statistic > 0.99


def test_polychoric_recovers_the_latent_correlation() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    first: NDArray[np.float64] = rng.standard_normal(20000)
    second: NDArray[np.float64] = 0.6 * first + math.sqrt(
        1 - 0.6**2
    ) * rng.standard_normal(20000)
    x: NDArray[np.int64] = np.digitize(first, [-1.0, 0.0, 1.0])
    y: NDArray[np.int64] = np.digitize(second, [-0.5, 0.5])
    assert Polychoric().evaluate(x, y).statistic == pytest.approx(0.6, abs=0.02)


def test_polychoric_reversing_levels_flips_the_sign() -> None:
    x, y = expand_table([[20, 5, 1], [5, 20, 5], [1, 5, 20]])
    forward: float | None = Polychoric().evaluate(x, y).statistic
    backward: float | None = Polychoric().evaluate(x, [2 - v for v in y]).statistic
    assert forward is not None
    assert backward == pytest.approx(-forward, abs=1e-4)


def test_biserial_matches_the_textbook_formula() -> None:
    x: NDArray[np.int64] = np.array([0, 0, 0, 0, 1, 1, 1])
    y: NDArray[np.float64] = np.array([1.0, 2.0, 2.5, 3.0, 2.8, 4.0, 5.0])
    proportion: float = 3 / 7
    expected: float = (
        (y[x == 1].mean() - y[x == 0].mean())
        / y.std()
        * proportion
        * (1 - proportion)
        / float(stats.norm.pdf(stats.norm.ppf(proportion)))
    )
    assert Biserial().evaluate(x, y).statistic == pytest.approx(expected)


def test_polyserial_recovers_the_latent_correlation() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    first: NDArray[np.float64] = rng.standard_normal(20000)
    second: NDArray[np.float64] = 0.7 * first + math.sqrt(
        1 - 0.7**2
    ) * rng.standard_normal(20000)
    x: NDArray[np.int64] = np.digitize(first, [-1.0, 0.0, 1.0])
    assert Polyserial().evaluate(x, second).statistic == pytest.approx(0.7, abs=0.02)


def test_phi_is_signed_and_matches_chi_square() -> None:
    assert Phi().evaluate(X, Y).statistic == pytest.approx(math.sqrt(CHI_SQUARE / 20))
    assert Phi().evaluate(X, [1 - v for v in Y]).statistic == pytest.approx(
        -math.sqrt(CHI_SQUARE / 20)
    )
    assert Phi().evaluate(X, Y).p_value == pytest.approx(
        float(stats.chi2.sf(CHI_SQUARE, 1))
    )


def test_matthews_equals_phi_for_two_classes() -> None:
    assert Matthews().evaluate(X, Y).statistic == pytest.approx(
        Phi().evaluate(X, Y).statistic
    )


def test_matthews_labels_are_matched_across_variables() -> None:
    # y never uses "a", so separate encoding would misalign the labels.
    result = Matthews().evaluate(["b", "c", "b", "c"], ["b", "c", "b", "c"])
    assert result.statistic == pytest.approx(1.0)
    partial = Matthews().evaluate(["a", "b", "c", "c"], ["b", "b", "c", "c"])
    assert partial.statistic is not None
    assert partial.statistic < 1


def test_percentage_bend_hand_computed_value() -> None:
    # Medians 3 and bend widths 2 leave nothing beyond the bend, so the deviations stay whole.
    result = PercentageBend(bend=0.2).evaluate([1, 2, 3, 4, 5], [1, 3, 2, 5, 4])
    assert result.statistic == pytest.approx(0.8)


def test_percentage_bend_of_mostly_equal_values_is_undefined() -> None:
    metric: PercentageBend = PercentageBend()
    assert metric.evaluate([1, 1, 1, 1, 9], [1, 2, 3, 4, 5]).statistic is None
    assert metric.evaluate([1, 2, 3, 4, 5], [1, 1, 1, 1, 9]).statistic is None


def test_percentage_bend_width_of_one_is_defined() -> None:
    values: list[int] = [0, 0, 1, 2, 2]
    assert PercentageBend().evaluate(values, values).statistic == pytest.approx(1.0)


def test_winsorized_of_values_equal_after_replacement_is_undefined() -> None:
    metric: Winsorized = Winsorized(limit=0.2)
    assert metric.evaluate([1, 2, 2, 2, 9], [1, 2, 3, 4, 5]).statistic is None
    assert metric.evaluate([1, 2, 3, 4, 5], [1, 2, 2, 2, 9]).statistic is None


@pytest.mark.parametrize("lag", [0, 1, -1])
def test_lagged_pearson_one_sided_p_values_are_complementary(lag: int) -> None:
    x: list[int] = [1, 2, 3, 4, 5, 7]
    y: list[int] = [1, 3, 2, 5, 4, 1]
    less: float | None = (
        LaggedPearson(lag=lag, alternative=Alternative.LESS).evaluate(x, y).p_value
    )
    greater: float | None = (
        LaggedPearson(lag=lag, alternative=Alternative.GREATER).evaluate(x, y).p_value
    )
    assert less is not None
    assert greater is not None
    assert less + greater == pytest.approx(1.0)


def test_pearson_matrix_one_sided_p_values_match_pairwise_evaluation() -> None:
    X: NDArray[np.float64] = np.random.default_rng(0).standard_normal((12, 2))
    for alternative in Alternative:
        metric: Pearson = Pearson(alternative=alternative)
        assert metric.evaluate_matrix(X).p_values[0, 1] == pytest.approx(
            metric.evaluate(X[:, 0], X[:, 1]).p_value
        )


def test_covariate_adjusted_without_covariates_can_be_scaled() -> None:
    x: list[int] = [1, 2, 3, 4, 5]
    y: list[int] = [1, 3, 2, 5, 4]
    result = Partial().evaluate_with_scaling(x, y, FeatureScaling.STANDARD)
    assert result.statistic == pytest.approx(0.8)
