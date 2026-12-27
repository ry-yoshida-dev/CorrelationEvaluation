"""Pearson correlation of every pair of columns at once."""

import numpy as np
from array_type import BoolArray, Float64Array
from scipy import stats

from ..alternative import Alternative


class ColumnCorrelationCalculator:
    """Pearson correlation of every pair of columns at once."""

    @staticmethod
    def statistics(columns: Float64Array) -> Float64Array:
        """
        Compute the correlation of every pair of columns.

        Parameters
        ----------
        columns : Float64Array
            The variables with shape (n_samples, n_columns).

        Returns
        -------
        Float64Array
            The correlations with shape (n_columns, n_columns); NaN for constant
            columns.
        """
        # Scaling by powers of two is exact, and keeps extreme values from overflowing.
        exponents = np.frexp(np.max(np.abs(columns), axis=0))[1]
        scaled: Float64Array = np.ldexp(columns, -exponents)
        centered: Float64Array = scaled - scaled.mean(axis=0)
        norms: Float64Array = np.linalg.norm(centered, axis=0)
        is_varying: BoolArray = np.ptp(scaled, axis=0) > 0
        normalized: Float64Array = centered / np.where(is_varying, norms, 1.0)
        correlations: Float64Array = np.clip(normalized.T @ normalized, -1.0, 1.0)
        correlations[~is_varying, :] = np.nan
        correlations[:, ~is_varying] = np.nan
        return correlations

    @staticmethod
    def p_values(
        correlations: Float64Array, num_samples: int, alternative: Alternative
    ) -> Float64Array:
        """
        Test correlations against the exact null distribution for normal data.

        Parameters
        ----------
        correlations : Float64Array
            The correlations.
        num_samples : int
            The number of samples behind them, at least 3.
        alternative : Alternative
            The alternative hypothesis.

        Returns
        -------
        Float64Array
            The p-values; NaN where the correlation is NaN.
        """
        shape: float = num_samples / 2 - 1
        match alternative:
            case Alternative.TWO_SIDED:
                return np.minimum(
                    2 * stats.beta.sf(np.abs(correlations), shape, shape, -1, 2), 1.0
                )
            case Alternative.GREATER:
                return stats.beta.sf(correlations, shape, shape, -1, 2)
            case Alternative.LESS:
                return stats.beta.cdf(correlations, shape, shape, -1, 2)
