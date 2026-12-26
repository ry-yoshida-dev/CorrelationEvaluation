"""Goodman and Kruskal's tau of y given x."""

from dataclasses import dataclass
from typing import ClassVar, override

from array_type import Float64Array, Int64Array

from ....computation import ContingencyTable
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class GoodmanKruskalTau(
    CorrelationMetric, method=CorrelationMethod.GOODMAN_KRUSKAL_TAU
):
    """
    Goodman and Kruskal's tau of y given x.

    The share of errors in predicting y at random by its class frequencies that
    knowing x removes.
    """

    x_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    y_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    is_symmetric: ClassVar[bool] = False

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        counts: Int64Array = ContingencyTable.from_codes(x, y).counts
        n: int = int(counts.sum())
        marginal_error: float = 1 - float(((counts.sum(axis=0) / n) ** 2).sum())
        conditional_error: float = (
            1 - float((counts**2 / counts.sum(axis=1, keepdims=True)).sum()) / n
        )
        return CorrelationResult(
            statistic=(marginal_error - conditional_error) / marginal_error
        )
