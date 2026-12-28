"""Spearman's rank correlation, the strength of a monotonic relationship."""

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from numpy.typing import NDArray
from parameter_validator import ParameterValidator
from scipy import stats

from ....alternative import Alternative
from ....computation import ColumnCorrelationCalculator
from ....matrix import CorrelationMatrix
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class Spearman(CorrelationMetric, method=CorrelationMethod.SPEARMAN):
    """
    Spearman's rank correlation, the strength of a monotonic relationship.

    Attributes
    ----------
    alternative : Alternative
        Alternative hypothesis of the test.
    """

    alternative: Alternative = Alternative.TWO_SIDED

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_instances(Alternative, alternative=self.alternative)

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult.from_test_outcome(
            stats.spearmanr(x, y, alternative=self.alternative.option_name)
        )

    @override
    def _evaluate_columns(
        self, columns: NDArray[np.generic], encoded: list[Float64Array]
    ) -> CorrelationMatrix:
        num_samples: int = np.size(columns, axis=0)
        if num_samples < self.min_samples:
            return super()._evaluate_columns(columns, encoded)
        statistics: Float64Array = ColumnCorrelationCalculator.statistics(
            stats.rankdata(np.column_stack(encoded), axis=0)
        )
        return CorrelationMatrix(
            statistics=statistics,
            p_values=ColumnCorrelationCalculator.p_values(
                statistics, num_samples, self.alternative
            ),
        )
