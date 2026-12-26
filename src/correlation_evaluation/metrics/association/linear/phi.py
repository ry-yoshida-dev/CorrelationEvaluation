"""Phi coefficient of two binary variables, signed by their label order."""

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
class Phi(CorrelationMetric, method=CorrelationMethod.PHI):
    """
    Phi coefficient of two binary variables, signed by their label order.

    The p-value comes from the chi-square test of independence.
    """

    x_kind: ClassVar[VariableKind] = VariableKind.BINARY
    y_kind: ClassVar[VariableKind] = VariableKind.BINARY

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult(
            statistic=float(stats.pearsonr(x, y).statistic),
            p_value=ContingencyTable.from_codes(x, y).chi_square_p_value(),
        )
