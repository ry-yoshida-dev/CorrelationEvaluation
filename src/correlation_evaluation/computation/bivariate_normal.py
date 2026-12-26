"""Standard bivariate normal distribution."""

import math
from typing import ClassVar

import numpy as np
from array_type import Float64Array
from scipy import special, stats


class BivariateNormal:
    """Standard bivariate normal distribution."""

    # Owen's T arguments divide by the limits, and its identity holds in the limit.
    _ZERO_REPLACEMENT: ClassVar[float] = 1e-12

    @classmethod
    def cdf(cls, h: Float64Array, k: Float64Array, correlation: float) -> Float64Array:
        """
        Evaluate the distribution function with Owen's T.

        Unlike SciPy's multivariate normal distribution function, this is
        deterministic and vectorized, which keeps likelihood maximization smooth
        and fast.

        Parameters
        ----------
        h : Float64Array
            The upper limits of the first variable.
        k : Float64Array
            The upper limits of the second variable, broadcastable with h.
        correlation : float
            The correlation, in (-1, 1).

        Returns
        -------
        Float64Array
            The probabilities.
        """
        safe_h: Float64Array = np.where((h > 0) | (h < 0), h, cls._ZERO_REPLACEMENT)
        safe_k: Float64Array = np.where((k > 0) | (k < 0), k, cls._ZERO_REPLACEMENT)
        root: float = math.sqrt(1 - correlation**2)
        probabilities: Float64Array = (
            0.5 * (stats.norm.cdf(safe_h) + stats.norm.cdf(safe_k))
            - special.owens_t(safe_h, (safe_k - correlation * safe_h) / (safe_h * root))
            - special.owens_t(safe_k, (safe_h - correlation * safe_k) / (safe_k * root))
            - 0.5 * (safe_h * safe_k < 0)
        )
        return probabilities
