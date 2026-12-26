"""Goodman and Kruskal's lambda of y given x."""

from dataclasses import dataclass
from typing import ClassVar, override

from array_type import Float64Array, Int64Array

from ....computation import ContingencyTable
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class GoodmanKruskalLambda(
    CorrelationMetric, method=CorrelationMethod.GOODMAN_KRUSKAL_LAMBDA
):
    """
    Goodman and Kruskal's lambda of y given x.

    The share of errors in predicting the most frequent class of y that knowing x
    removes. It is 0 whenever x never changes the most frequent class, even if the
    variables are dependent.
    """

    x_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    y_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    is_symmetric: ClassVar[bool] = False

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        counts: Int64Array = ContingencyTable.from_codes(x, y).counts
        most_frequent: int = int(counts.sum(axis=0).max())
        return CorrelationResult(
            statistic=(int(counts.max(axis=1).sum()) - most_frequent)
            / (int(counts.sum()) - most_frequent)
        )
