"""Polychoric correlation between two ordinal variables."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array, Int64Array
from scipy import optimize, stats

from ....computation import BivariateNormal, ContingencyTable
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class Polychoric(CorrelationMetric, method=CorrelationMethod.POLYCHORIC):
    """
    Polychoric correlation between two ordinal variables.

    Estimates the correlation of latent bivariate normal variables that were cut
    at thresholds, by the two-step maximum likelihood method: the thresholds come
    from the margins, then the correlation maximizes the likelihood. Labels are
    ordered by their sort order.
    """

    x_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    y_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL

    # Beyond these, normal tail probabilities are indistinguishable from 0 and 1.
    _THRESHOLD_LIMIT: ClassVar[float] = 8.3
    _CORRELATION_LIMIT: ClassVar[float] = 0.9999
    _MIN_PROBABILITY: ClassVar[float] = 1e-300

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        counts: Int64Array = ContingencyTable.from_codes(x, y).counts
        thresholds_x: Float64Array = self._thresholds(counts.sum(axis=1))
        thresholds_y: Float64Array = self._thresholds(counts.sum(axis=0))
        grid_x: Float64Array
        grid_y: Float64Array
        grid_x, grid_y = np.meshgrid(thresholds_x, thresholds_y, indexing="ij")

        def negative_log_likelihood(correlation: float) -> float:
            cumulative: Float64Array = BivariateNormal.cdf(grid_x, grid_y, correlation)
            cells: Float64Array = np.diff(np.diff(cumulative, axis=0), axis=1)
            return -float(
                (counts * np.log(np.clip(cells, self._MIN_PROBABILITY, None))).sum()
            )

        return CorrelationResult(
            statistic=float(
                optimize.minimize_scalar(
                    negative_log_likelihood,
                    bounds=(-self._CORRELATION_LIMIT, self._CORRELATION_LIMIT),
                    method="bounded",
                    options={"xatol": 1e-6},
                ).x
            )
        )

    def _thresholds(self, marginal_counts: Int64Array) -> Float64Array:
        cumulative: Float64Array = np.cumsum(marginal_counts) / marginal_counts.sum()
        inner: Float64Array = stats.norm.ppf(cumulative[:-1])
        return np.concatenate(
            [[-self._THRESHOLD_LIMIT], inner, [self._THRESHOLD_LIMIT]]
        )
