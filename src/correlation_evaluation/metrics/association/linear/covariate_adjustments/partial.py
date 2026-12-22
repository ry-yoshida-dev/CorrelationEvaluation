from dataclasses import dataclass
from typing import override

from array_type import Float64Array

from ..covariate_adjusted import CovariateAdjusted


@dataclass(frozen=True, eq=False)
class Partial(CovariateAdjusted):
    """
    Partial correlation, with the covariates removed from both x and y.
    """

    @override
    def _adjust_x(self, x: Float64Array, residual_x: Float64Array) -> Float64Array:
        return residual_x
