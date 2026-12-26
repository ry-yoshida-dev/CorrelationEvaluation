"""Span of the columns of a data matrix, independent of their units."""

import sys

import numpy as np
from array_type import BoolArray, Float64Array


class ColumnSpace:
    """Span of the columns of a data matrix, independent of their units."""

    @staticmethod
    def orthonormal_basis(values: Float64Array) -> Float64Array:
        """
        Compute an orthonormal basis of the centered columns.

        Columns are standardized first. A rank decision compares singular values,
        so a column with a small spread relative to its offset or to another column
        would otherwise count as collinear and silently vanish from the span.

        Parameters
        ----------
        values : Float64Array
            The samples with shape (n_samples, n_features).

        Returns
        -------
        Float64Array
            The basis with shape (n_samples, rank); constant columns add nothing,
            so the rank is 0 when all columns are constant.
        """
        magnitudes: Float64Array = np.max(np.abs(values), axis=0)
        bounded: Float64Array = values / np.where(magnitudes > 0, magnitudes, 1.0)
        spreads: Float64Array = np.ptp(bounded, axis=0)
        # Differences of a few units in the last place are rounding, not variation.
        is_varying: BoolArray = spreads > 4 * sys.float_info.epsilon
        standardized: Float64Array = np.where(
            is_varying,
            (bounded - bounded.mean(axis=0)) / np.where(is_varying, spreads, 1.0),
            0.0,
        )
        left: Float64Array
        singular_values: Float64Array
        left, singular_values, _ = np.linalg.svd(standardized, full_matrices=False)
        tolerance: float = (
            float(np.max(singular_values))
            * max(np.size(values, axis=0), np.size(values, axis=1))
            * sys.float_info.epsilon
        )
        return left[:, singular_values > tolerance]
