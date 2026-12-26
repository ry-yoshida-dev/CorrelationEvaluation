"""RV coefficient, a multivariate generalization of the squared Pearson correlation."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class RVCoefficient(CorrelationMetric, method=CorrelationMethod.RV_COEFFICIENT):
    """RV coefficient, a multivariate generalization of the squared Pearson correlation."""

    x_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE
    y_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        centered_x: Float64Array = x - x.mean(axis=0)
        centered_y: Float64Array = y - y.mean(axis=0)
        cross_norm: float = float(np.linalg.norm(centered_x.T @ centered_y))
        cross: float = cross_norm * cross_norm
        denominator: float = float(
            np.linalg.norm(centered_x.T @ centered_x)
            * np.linalg.norm(centered_y.T @ centered_y)
        )
        if not 0 < denominator < np.inf:
            return CorrelationResult(statistic=None)
        return CorrelationResult(statistic=cross / denominator)
