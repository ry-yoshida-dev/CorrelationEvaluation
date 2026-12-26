"""First canonical correlation between linear combinations of x and y."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array

from ....computation import ColumnSpace
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class Canonical(CorrelationMetric, method=CorrelationMethod.CANONICAL):
    """
    First canonical correlation between linear combinations of x and y.

    It is the largest correlation between linear combinations of the features of
    x and of y.

    Undefined unless there are more samples than features in x and y combined,
    because any data then fits perfectly.
    """

    x_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE
    y_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        if x.shape[0] <= x.shape[1] + y.shape[1]:
            return CorrelationResult(statistic=None)
        basis_x: Float64Array = ColumnSpace.orthonormal_basis(x)
        basis_y: Float64Array = ColumnSpace.orthonormal_basis(y)
        if basis_x.size == 0 or basis_y.size == 0:
            return CorrelationResult(statistic=None)
        singular_values: Float64Array = np.linalg.svd(
            basis_x.T @ basis_y, compute_uv=False
        )
        return CorrelationResult(statistic=float(np.max(singular_values)))
