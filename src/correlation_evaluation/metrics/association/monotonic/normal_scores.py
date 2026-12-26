"""Van der Waerden correlation, Pearson's correlation of normal quantiles of ranks."""

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from scipy import stats

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class NormalScores(CorrelationMetric, method=CorrelationMethod.NORMAL_SCORES):
    """Van der Waerden correlation, Pearson's correlation of normal quantiles of ranks."""

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        scores_x: Float64Array = stats.norm.ppf(stats.rankdata(x) / (x.size + 1))
        scores_y: Float64Array = stats.norm.ppf(stats.rankdata(y) / (y.size + 1))
        return CorrelationResult(
            statistic=float(stats.pearsonr(scores_x, scores_y).statistic)
        )
