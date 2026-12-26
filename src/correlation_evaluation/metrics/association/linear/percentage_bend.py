"""Wilcox's percentage bend correlation, which bounds the influence of outliers."""

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from parameter_validator import ParameterValidator

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class PercentageBend(CorrelationMetric, method=CorrelationMethod.PERCENTAGE_BEND):
    """
    Wilcox's percentage bend correlation, which bounds the influence of outliers.

    Attributes
    ----------
    bend : float
        Fraction of samples allowed to be bent, in (0, 0.5].
    """

    bend: float = 0.2

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_real_numbers(bend=self.bend)
        if not 0 < self.bend <= 0.5:
            raise ValueError("bend must be in (0, 0.5]")

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        bent_x: Float64Array | None = self._bend(x)
        bent_y: Float64Array | None = self._bend(y)
        if bent_x is None or bent_y is None:
            return CorrelationResult(statistic=None)
        denominator: float = math.sqrt(float(bent_x @ bent_x) * float(bent_y @ bent_y))
        if denominator == 0:
            return CorrelationResult(statistic=None)
        statistic: float = float(bent_x @ bent_y) / denominator
        return CorrelationResult.from_t_test(
            statistic, num_samples=x.size, degrees_of_freedom=x.size - 2
        )

    def _bend(self, values: Float64Array) -> Float64Array | None:
        median: float = float(np.median(values))
        absolute_deviations: Float64Array = np.sort(np.abs(values - median))
        bend_index: int = math.floor((1 - self.bend) * values.size + 0.5) - 1
        scale: float = float(np.take(absolute_deviations, bend_index))
        if scale == 0:
            return None
        standardized: Float64Array = (values - median) / scale
        is_low: BoolArray = standardized < -1
        is_high: BoolArray = standardized > 1
        num_low: int = int(is_low.sum())
        num_high: int = int(is_high.sum())
        location: float = (
            float(values[~is_low & ~is_high].sum()) + scale * (num_high - num_low)
        ) / (values.size - num_low - num_high)
        return np.clip((values - location) / scale, -1, 1)
