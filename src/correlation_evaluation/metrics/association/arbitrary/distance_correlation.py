"""Distance correlation, zero only under independence for finite-moment variables."""

import math
from dataclasses import dataclass
from typing import ClassVar, override

from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....computation import PairwiseMatrixOperations
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class DistanceCorrelation(
    CorrelationMetric, method=CorrelationMethod.DISTANCE_CORRELATION
):
    """
    Distance correlation, zero only under independence for finite-moment variables.

    Takes O(n^2) time and memory.

    Attributes
    ----------
    is_squared : bool
        Whether to return the squared distance correlation, which is the same scale
        for both estimators.
    is_bias_corrected : bool
        Whether to use the unbiased estimator of the squared distance correlation,
        which is near 0 under independence even for few samples. It can be negative,
        so it has no root and requires `is_squared`.
    """

    is_squared: bool = False
    is_bias_corrected: bool = False

    x_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE
    y_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE
    min_samples: ClassVar[int] = 4

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_booleans(
            is_squared=self.is_squared, is_bias_corrected=self.is_bias_corrected
        )
        if self.is_bias_corrected and not self.is_squared:
            raise ValueError("is_bias_corrected requires is_squared")

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        distances_x: Float64Array = PairwiseMatrixOperations.euclidean(x)
        distances_y: Float64Array = PairwiseMatrixOperations.euclidean(y)
        if self.is_bias_corrected:
            centered_x: Float64Array = PairwiseMatrixOperations.u_center(distances_x)
            centered_y: Float64Array = PairwiseMatrixOperations.u_center(distances_y)
        else:
            centered_x = PairwiseMatrixOperations.double_center(distances_x)
            centered_y = PairwiseMatrixOperations.double_center(distances_y)
        denominator: float = math.sqrt(
            float((centered_x**2).sum()) * float((centered_y**2).sum())
        )
        if denominator == 0:
            return CorrelationResult(statistic=None)
        squared: float = float((centered_x * centered_y).sum()) / denominator
        return CorrelationResult(
            statistic=squared if self.is_squared else math.sqrt(max(squared, 0))
        )
