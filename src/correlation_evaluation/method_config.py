"""A correlation metric and its options, as written in a config section."""

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .method import CorrelationMethod
from .metric import CorrelationMetric


@dataclass(frozen=True, eq=False)
class CorrelationMethodConfig:
    """
    A correlation metric and its options, as written in a config section.

    Builds from a section such as ``{method: Pearson, parameters: {confidence_level: 0.9}}``
    through DataclassInitializer or DictConfigHandler. The metric is validated on
    construction, and two configs are equal when they build equal metrics.
    Covariate-adjusted metrics build without covariates; attach them with
    ``with_covariates``.

    Attributes
    ----------
    method : CorrelationMethod
        The metric, written by value.
    parameters : dict[str, object | None]
        Fields of the metric's dataclass; missing fields take their defaults.
    """

    method: CorrelationMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the parameters by building the metric."""
        _ = self.build_metric()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CorrelationMethodConfig):
            return NotImplemented
        return self.build_metric() == other.build_metric()

    @override
    def __hash__(self) -> int:
        return hash(self.build_metric())

    def build_metric(self) -> CorrelationMetric:
        """
        Build the metric of the method.

        Returns
        -------
        CorrelationMetric
            The metric.

        Raises
        ------
        TypeError
            If a parameter has the wrong type.
        ValueError
            If a parameter is unknown or out of range.
        """
        return DataclassInitializer.build(
            CorrelationMetric.type_of(self.method), self.parameters
        )
