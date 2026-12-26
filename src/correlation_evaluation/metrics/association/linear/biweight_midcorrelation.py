"""Median-based correlation that smoothly down-weights outliers."""

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class BiweightMidcorrelation(
    CorrelationMetric, method=CorrelationMethod.BIWEIGHT_MIDCORRELATION
):
    """
    Median-based correlation that smoothly down-weights outliers.

    Undefined when more than half of a variable's values are identical, because
    its median absolute deviation is then zero, and when the tuning constant leaves
    no weight on any value off the median.

    Attributes
    ----------
    tuning_constant : float
        Number of median absolute deviations at which the weight reaches zero.
    """

    tuning_constant: float = 9.0

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_real_numbers(tuning_constant=self.tuning_constant)
        if not 0 < self.tuning_constant < math.inf:
            raise ValueError("tuning_constant must be positive and finite")

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        weighted_x: Float64Array | None = self._weigh(x)
        weighted_y: Float64Array | None = self._weigh(y)
        if weighted_x is None or weighted_y is None:
            return CorrelationResult(statistic=None)
        return CorrelationResult(statistic=float(weighted_x @ weighted_y))

    def _weigh(self, values: Float64Array) -> Float64Array | None:
        deviations: Float64Array = values - np.median(values)
        absolute_deviations: Float64Array = np.abs(deviations)
        median_absolute_deviation: float = float(np.median(absolute_deviations))
        if median_absolute_deviation == 0:
            return None
        scaled: Float64Array = deviations / (
            self.tuning_constant * median_absolute_deviation
        )
        weighted: Float64Array = (
            deviations * (1 - scaled**2) ** 2 * (np.abs(scaled) < 1)
        )
        norm: float = float(np.linalg.norm(weighted))
        if norm == 0:
            return None
        return weighted / norm
