"""Tschuprow's T, a chi-square association that reaches 1 only for square tables."""

from dataclasses import dataclass
from typing import ClassVar, override

from array_type import Float64Array
from scipy import stats

from ....computation import ContingencyTable
from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class TschuprowT(CorrelationMetric, method=CorrelationMethod.TSCHUPROW_T):
    """Tschuprow's T, a chi-square association that reaches 1 only for square tables."""

    x_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL
    y_kind: ClassVar[VariableKind] = VariableKind.CATEGORICAL

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        table: ContingencyTable = ContingencyTable.from_codes(x, y)
        return CorrelationResult(
            statistic=float(
                stats.contingency.association(table.counts, method="tschuprow")
            ),
            p_value=table.chi_square_p_value(),
        )
