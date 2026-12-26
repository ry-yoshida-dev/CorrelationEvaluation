"""Mutual information divided by an average entropy, ranging from 0 to 1."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from sklearn.metrics import normalized_mutual_info_score

from .....method import CorrelationMethod
from .....metric import CorrelationMetric
from .....result import CorrelationResult
from .....variable_kind import VariableKind
from .entropy_average import EntropyAverage


@dataclass(frozen=True)
class NormalizedMutualInformation(
    CorrelationMetric, method=CorrelationMethod.NORMALIZED_MUTUAL_INFORMATION
):
    """
    Mutual information divided by an average entropy, ranging from 0 to 1.

    Attributes
    ----------
    average : EntropyAverage
        The average of the two entropies.
    """

    average: EntropyAverage = EntropyAverage.ARITHMETIC

    x_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    y_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_instances(EntropyAverage, average=self.average)

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult(
            statistic=float(
                normalized_mutual_info_score(
                    x.astype(np.int64),
                    y.astype(np.int64),
                    average_method=self.average.option_name,
                )
            )
        )
