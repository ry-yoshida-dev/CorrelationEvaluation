"""Multiscale graph correlation, a distance correlation over local neighborhoods."""

from dataclasses import dataclass
from typing import ClassVar, override

from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ....method import CorrelationMethod
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....variable_kind import VariableKind


@dataclass(frozen=True)
class MultiscaleGraph(CorrelationMetric, method=CorrelationMethod.MULTISCALE_GRAPH):
    """
    Multiscale graph correlation, a distance correlation over local neighborhoods.

    The p-value comes from a permutation test, so this is far slower than other
    metrics.

    Attributes
    ----------
    num_permutations : int
        Permutations of the test; the backing library warns below 1000.
    random_state : int | None
        Seed of the permutations.
    """

    num_permutations: int = 1000
    random_state: int | None = 0

    x_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE
    y_kind: ClassVar[VariableKind] = VariableKind.MULTIVARIATE
    min_samples: ClassVar[int] = 6

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_integers(num_permutations=self.num_permutations)
        ParameterValidator.require_seeds(random_state=self.random_state)
        if self.num_permutations <= 0:
            raise ValueError("num_permutations must be greater than 0")

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        return CorrelationResult.from_test_outcome(
            stats.multiscale_graphcorr(
                x, y, reps=self.num_permutations, random_state=self.random_state
            )
        )
