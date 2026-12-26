"""Kendall's tau with hyperbolic weights that emphasize top-ranked items."""

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class WeightedTau(CorrelationMetric, method=CorrelationMethod.WEIGHTED_TAU):
    """
    Kendall's tau with hyperbolic weights that emphasize top-ranked items.

    Averages over ranking by decreasing x and by decreasing y, so it is symmetric.

    Attributes
    ----------
    is_additive : bool
        Whether a pair's weight adds the weights of its elements rather than
        multiplies them.
    """

    is_additive: bool = True

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_booleans(is_additive=self.is_additive)

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult(
            statistic=float(
                stats.weightedtau(x, y, additive=self.is_additive).statistic
            )
        )
