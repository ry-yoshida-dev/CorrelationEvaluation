"""Blomqvist's beta (quadrant correlation), the agreement of signs around medians."""

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult


@dataclass(frozen=True)
class BlomqvistBeta(CorrelationMetric, method=CorrelationMethod.BLOMQVIST_BETA):
    """
    Blomqvist's beta (quadrant correlation), the agreement of signs around medians.

    Samples on a median are excluded.
    """

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        signs: Float64Array = np.sign(x - np.median(x)) * np.sign(y - np.median(y))
        num_counted: int = int(np.count_nonzero(signs))
        if num_counted == 0:
            return CorrelationResult(statistic=None)
        return CorrelationResult(statistic=float(signs.sum()) / num_counted)
