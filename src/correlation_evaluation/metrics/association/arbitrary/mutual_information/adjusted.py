"""Normalized mutual information corrected for chance, near 0 under independence."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from sklearn.metrics import adjusted_mutual_info_score

from .....method import CorrelationMethod
from .....metric import CorrelationMetric
from .....result import CorrelationResult
from .....variable_kind import VariableKind
from .entropy_average import EntropyAverage


@dataclass(frozen=True)
class AdjustedMutualInformation(
    CorrelationMetric, method=CorrelationMethod.ADJUSTED_MUTUAL_INFORMATION
):
    """
    Normalized mutual information corrected for chance, near 0 under independence.

    Attributes
    ----------
    average : EntropyAverage
        The average of the two entropies.
    """

    average: EntropyAverage = EntropyAverage.ARITHMETIC

    x_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    y_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    is_unit_bounded: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_instances(EntropyAverage, average=self.average)

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult(
            statistic=float(
                adjusted_mutual_info_score(
                    x.astype(np.int64),
                    y.astype(np.int64),
                    average_method=self.average.option_name,
                )
            )
        )
