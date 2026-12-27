"""Pairwise distance operations shared by distance and kernel metrics."""

import numpy as np
from array_type import Float64Array
from scipy.spatial.distance import pdist, squareform


class PairwiseMatrixOperations:
    """Pairwise distance operations shared by distance and kernel metrics."""

    @staticmethod
    def euclidean(values: Float64Array) -> Float64Array:
        """
        Compute the Euclidean distance between all pairs of samples.

        Parameters
        ----------
        values : Float64Array
            The samples with shape (n_samples, n_features).

        Returns
        -------
        Float64Array
            The distances with shape (n_samples, n_samples).
        """
        return squareform(pdist(values, metric="euclidean"))

    @staticmethod
    def double_center(matrix: Float64Array) -> Float64Array:
        """
        Subtract row and column means, and add back the grand mean.

        Parameters
        ----------
        matrix : Float64Array
            The square matrix.

        Returns
        -------
        Float64Array
            The centered matrix.
        """
        return (
            matrix
            - matrix.mean(axis=0, keepdims=True)
            - matrix.mean(axis=1, keepdims=True)
            + matrix.mean()
        )

    @staticmethod
    def u_center(matrix: Float64Array) -> Float64Array:
        """
        Center a matrix for unbiased estimation, with a zero diagonal.

        Parameters
        ----------
        matrix : Float64Array
            The square matrix with shape (n, n), where n is at least 4.

        Returns
        -------
        Float64Array
            The U-centered matrix.
        """
        n: int = np.size(matrix, axis=0)
        centered: Float64Array = (
            matrix
            - matrix.sum(axis=0, keepdims=True) / (n - 2)
            - matrix.sum(axis=1, keepdims=True) / (n - 2)
            + matrix.sum() / ((n - 1) * (n - 2))
        )
        np.fill_diagonal(centered, 0.0)
        return centered
