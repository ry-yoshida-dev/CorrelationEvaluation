"""Mutual information between continuous variables, by nearest neighbor estimation."""

import math
from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import Float64Array, Int64Array
from parameter_validator import ParameterValidator
from sklearn.feature_selection import mutual_info_regression

from .....method import CorrelationMethod
from .....metric import CorrelationMetric
from .....result import CorrelationResult


@dataclass(frozen=True)
class NearestNeighborMutualInformation(
    CorrelationMetric, method=CorrelationMethod.NEAREST_NEIGHBOR_MUTUAL_INFORMATION
):
    """
    Mutual information between continuous variables, by nearest neighbor estimation.

    The estimator assumes no ties and breaks them with small random noise, so with
    ties the value depends on the seed; use `MutualInformation` for discrete data. It
    depends on neither the order of the samples nor that of the variables.

    Attributes
    ----------
    num_neighbors : int
        Neighbors of the estimator; more neighbors reduce variance but add bias.
    is_correlation_scaled : bool
        Whether to return Linfoot's sqrt(1 - exp(-2 I)), which ranges from 0 to 1
        and equals |Pearson| for bivariate normal data, instead of nats.
    random_state : int | None
        Seed of the small noise that the estimator adds to break ties.
    """

    num_neighbors: int = 3
    is_correlation_scaled: bool = False
    random_state: int | None = 0

    is_unit_bounded: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_booleans(
            is_correlation_scaled=self.is_correlation_scaled
        )
        ParameterValidator.require_integers(num_neighbors=self.num_neighbors)
        ParameterValidator.require_seeds(random_state=self.random_state)
        if self.num_neighbors <= 0:
            raise ValueError("num_neighbors must be greater than 0")

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        if x.size <= self.num_neighbors:
            return CorrelationResult(statistic=None)
        first: Float64Array
        second: Float64Array
        first, second = self._canonical_pair(x, y)
        per_feature: Float64Array = mutual_info_regression(
            first.reshape(-1, 1),
            second,
            n_neighbors=self.num_neighbors,
            random_state=self.random_state,
        )
        nats: float = float(np.max(per_feature))
        return CorrelationResult(
            statistic=math.sqrt(1 - math.exp(-2 * nats))
            if self.is_correlation_scaled
            else nats
        )

    @staticmethod
    def _canonical_pair(
        x: Float64Array, y: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        # The noise follows the position of a value, so a fixed arrangement of the
        # samples and variables keeps the noise from depending on the given order.
        forward: Float64Array = np.column_stack([x, y])[np.lexsort((y, x))]
        backward: Float64Array = np.column_stack([y, x])[np.lexsort((x, y))]
        differences: Int64Array = np.flatnonzero(np.not_equal(forward, backward))
        chosen: Float64Array = forward
        if differences.size > 0:
            index: int = int(np.take(differences, 0))
            if float(np.take(backward, index)) < float(np.take(forward, index)):
                chosen = backward
        return chosen[:, 0], chosen[:, 1]
