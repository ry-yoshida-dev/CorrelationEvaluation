"""Kendall's rank correlation, based on concordant and discordant pairs."""

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from scipy import stats

from .....alternative import Alternative
from .....method import CorrelationMethod
from .....metric import CorrelationMetric
from .....result import CorrelationResult
from .....validation import ParameterValidator
from .variant import KendallVariant


@dataclass(frozen=True)
class KendallTau(CorrelationMetric, method=CorrelationMethod.KENDALL_TAU):
    """
    Kendall's rank correlation, based on concordant and discordant pairs.

    Attributes
    ----------
    variant : KendallVariant
        Tie handling.
    alternative : Alternative
        Alternative hypothesis of the test.
    """

    variant: KendallVariant = KendallVariant.B
    alternative: Alternative = Alternative.TWO_SIDED

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_members(KendallVariant, variant=self.variant)
        ParameterValidator.require_members(Alternative, alternative=self.alternative)

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult.from_test_outcome(
            stats.kendalltau(
                x,
                y,
                variant=self.variant.option_name,
                alternative=self.alternative.option_name,
            )
        )
