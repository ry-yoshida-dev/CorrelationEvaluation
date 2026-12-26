"""Point-biserial correlation of a binary x with a numeric y."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class PointBiserial(CorrelationMetric, method=CorrelationMethod.POINT_BISERIAL):
    """
    Point-biserial correlation of a binary x with a numeric y.

    Positive when the larger label of x goes with larger y.
    """

    x_kind: ClassVar[VariableKind] = VariableKind.BINARY

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult.from_test_outcome(
            stats.pointbiserialr(x.astype(np.int64), y)
        )
