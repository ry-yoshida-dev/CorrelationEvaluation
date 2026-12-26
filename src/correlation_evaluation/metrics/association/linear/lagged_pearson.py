"""Pearson correlation between x at time t and y at time t + lag."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ....alternative import Alternative
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class LaggedPearson(CorrelationMetric, method=CorrelationMethod.LAGGED_PEARSON):
    """
    Pearson correlation between x at time t and y at time t + lag.

    Attributes
    ----------
    lag : int
        Time steps by which y follows x; negative when y leads.
    alternative : Alternative
        Alternative hypothesis of the test.
    """

    lag: int = 1
    alternative: Alternative = Alternative.TWO_SIDED

    is_symmetric: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_instances(Alternative, alternative=self.alternative)
        ParameterValidator.require_integers(lag=self.lag)

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        overlap: int = x.size - abs(self.lag)
        if overlap < self.min_samples:
            return CorrelationResult(statistic=None)
        leading: Float64Array = x[:overlap] if self.lag >= 0 else x[-overlap:]
        following: Float64Array = y[-overlap:] if self.lag >= 0 else y[:overlap]
        if np.ptp(leading) == 0 or np.ptp(following) == 0:
            return CorrelationResult(statistic=None)
        return CorrelationResult.from_test_outcome(
            stats.pearsonr(leading, following, alternative=self.alternative.option_name)
        )
