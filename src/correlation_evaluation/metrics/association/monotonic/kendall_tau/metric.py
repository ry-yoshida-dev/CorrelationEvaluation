"""Kendall's rank correlation, based on concordant and discordant pairs."""

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy import stats

from .....alternative import Alternative
from .....method import CorrelationMethod
from .....metric import CorrelationMetric
from .....result import CorrelationResult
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
        ParameterValidator.require_instances(KendallVariant, variant=self.variant)
        ParameterValidator.require_instances(Alternative, alternative=self.alternative)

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
