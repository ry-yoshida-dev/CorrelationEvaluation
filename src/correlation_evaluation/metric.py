"""Measure of the association between two variables."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import replace
from itertools import combinations
from typing import ClassVar, Self

import numpy as np
from array_type import Float64Array
from data_scaler import ScalingKind
from numpy.typing import ArrayLike, NDArray

from .matrix import CorrelationMatrix
from .method import CorrelationMethod
from .result import CorrelationResult
from .scaling import ScalingMethod, ScalingRestriction
from .variable_kind import VariableKind


class CorrelationMetric(ABC):
    """
    Measure of the association between two variables.

    Concrete metrics are frozen dataclasses of their options. They describe the
    data they accept with class variables and implement only the computation on
    validated data; this class handles validation and undefined cases.

    Each concrete metric names its method in the class statement, such as
    ``class Pearson(CorrelationMetric, method=CorrelationMethod.PEARSON)``, which
    registers it so that `CorrelationMethodConfig` can build it from a config
    section. Abstract intermediate classes name none.

    Attributes
    ----------
    method : CorrelationMethod
        The method this metric implements.
    x_kind : VariableKind
        Measurement scale of x.
    y_kind : VariableKind
        Measurement scale of y.
    min_samples : int
        Fewest samples for which the metric is defined.
    is_symmetric : bool
        Whether swapping x and y leaves the value unchanged.
    is_defined_for_constant : bool
        Whether the metric has a meaningful value when a variable is constant.
    is_label_set_shared : bool
        Whether x and y draw from one label set, such as two raters or true and
        predicted classes, so equal labels must receive equal codes.
    is_unit_bounded : bool
        Whether the magnitude of the metric is at most 1 by definition, so that
        rounding beyond it is corrected.
    scaling_restriction : ScalingRestriction | None
        The limit that this metric itself sets on scaling, before the limits of its
        variables; None when it sets none. See `supported_scaling_kinds`.
    """

    method: ClassVar[CorrelationMethod]
    x_kind: ClassVar[VariableKind] = VariableKind.NUMERIC
    y_kind: ClassVar[VariableKind] = VariableKind.NUMERIC
    min_samples: ClassVar[int] = 3
    is_symmetric: ClassVar[bool] = True
    is_defined_for_constant: ClassVar[bool] = False
    is_label_set_shared: ClassVar[bool] = False
    is_unit_bounded: ClassVar[bool] = True
    scaling_restriction: ClassVar[ScalingRestriction | None] = None

    # Squares and products of four such values stay far from overflow and underflow.
    _MIN_SAFE_MAGNITUDE: ClassVar[float] = 1e-50
    _MAX_SAFE_MAGNITUDE: ClassVar[float] = 1e50

    _types: ClassVar[dict[CorrelationMethod, type[CorrelationMetric]]] = {}

    def __init_subclass__(cls, *, method: CorrelationMethod | None = None) -> None:
        """Register a concrete metric under its method."""
        super().__init_subclass__()
        if method is None:
            return
        if method in CorrelationMetric._types:
            raise TypeError(f"{method.value} already has a metric")
        cls.method = method
        CorrelationMetric._types[method] = cls

    @staticmethod
    def type_of(method: CorrelationMethod) -> type[CorrelationMetric]:
        """
        Get the metric class of a method.

        Parameters
        ----------
        method : CorrelationMethod
            The method.

        Returns
        -------
        type[CorrelationMetric]
            The registered metric class.
        """
        return CorrelationMetric._types[method]

    @classmethod
    def supported_scaling_kinds(cls) -> frozenset[ScalingKind]:
        """
        Get the kinds of scaling that `evaluate_with_scaling` accepts.

        Returns
        -------
        frozenset[ScalingKind]
            The kinds; empty when this metric takes no numeric variable. Whether
            SAMPLE_WISE applies to a multivariate variable also depends on its data:
            `evaluate_with_scaling` rejects it for a variable with one feature.
        """
        if not cls.x_kind.is_numeric and not cls.y_kind.is_numeric:
            return frozenset()
        allowed: frozenset[ScalingKind] = (
            frozenset(ScalingKind)
            if cls.scaling_restriction is None
            else cls.scaling_restriction.allowed_kinds
        )
        return (
            allowed
            & cls.x_kind.supported_scaling_kinds
            & cls.y_kind.supported_scaling_kinds
        )

    def evaluate(self, x: ArrayLike, y: ArrayLike) -> CorrelationResult:
        """
        Evaluate the metric on one pair of variables.

        Parameters
        ----------
        x : ArrayLike
            The first variable.
        y : ArrayLike
            The second variable, aligned with x.

        Returns
        -------
        CorrelationResult
            The outcome; its statistic is None when the metric is undefined for
            this data.

        Raises
        ------
        TypeError
            If a variable has the wrong data type for this metric.
        ValueError
            If a variable is empty, misaligned, not finite, or has an
            unsupported shape or number of levels.
        """
        encoded_x: Float64Array
        encoded_y: Float64Array
        encoded_x, encoded_y = self._encode_pair(x, y)
        return self._evaluate_encoded(encoded_x, encoded_y)

    def _evaluate_encoded(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"x and y must have the same length, got {x.shape[0]} and {y.shape[0]}"
            )
        self._validate_num_samples(np.size(x, axis=0))
        if x.shape[0] < self.min_samples:
            return CorrelationResult(statistic=None)
        x, y = self._with_safe_magnitude(x, y)
        if not self.is_defined_for_constant and (
            self._is_constant(x) or self._is_constant(y)
        ):
            return CorrelationResult(statistic=None)
        result: CorrelationResult = self._compute(x, y)
        if (
            self.is_unit_bounded
            and result.statistic is not None
            and abs(result.statistic) > 1
        ):
            return replace(result, statistic=math.copysign(1.0, result.statistic))
        return result

    def evaluate_with_scaling(
        self, x: ArrayLike, y: ArrayLike, scaling: ScalingMethod
    ) -> CorrelationResult:
        """
        Evaluate the metric after scaling each numeric variable separately.

        Labels stay as they are, and data held by the metric, such as covariates, is
        scaled along. A kind of scaling that would change what the metric measures
        is rejected before any computation; see `supported_scaling_kinds`.

        Parameters
        ----------
        x : ArrayLike
            The first variable.
        y : ArrayLike
            The second variable, aligned with x.
        scaling : ScalingMethod
            The scaling method, from which x and y each get their own scaler.

        Returns
        -------
        CorrelationResult
            The outcome on the scaled variables, as from `evaluate`.

        Raises
        ------
        TypeError
            If this metric takes no numeric variable, or if a variable has the
            wrong data type for this metric.
        ValueError
            If this metric does not support the kind of scaling, sample-wise
            scaling is applied to a variable with one feature, a variable is invalid
            as for `evaluate`, or the scaler rejects it.
        """
        if not self.x_kind.is_numeric and not self.y_kind.is_numeric:
            raise TypeError(
                f"{type(self).__name__} takes no numeric variable, so it cannot be scaled"
            )
        supported: frozenset[ScalingKind] = self.supported_scaling_kinds()
        if scaling.kind not in supported:
            allowed: str = "\n  - ".join(
                kind.name for kind in ScalingKind if kind in supported
            )
            raise ValueError(
                f"{type(self).__name__} does not support {scaling.kind.name} scaling, because {self._scaling_rejection_reason(scaling.kind)}.\nUse one of:\n  - {allowed}"
            )
        return self._with_scaled_data(scaling).evaluate(
            self._scale(x, self.x_kind, "x", scaling),
            self._scale(y, self.y_kind, "y", scaling),
        )

    def evaluate_matrix(self, X: ArrayLike) -> CorrelationMatrix:
        """
        Evaluate the metric on every pair of columns.

        Parameters
        ----------
        X : ArrayLike
            The variables with shape (n_samples, n_columns).

        Returns
        -------
        CorrelationMatrix
            The pairwise outcomes.

        Raises
        ------
        TypeError
            If this metric takes variables of different kinds, or if a column
            has the wrong data type.
        ValueError
            If X is not two-dimensional, or a column is invalid; the message names
            the column.
        """
        if self.x_kind is not self.y_kind:
            raise TypeError(
                f"{type(self).__name__} relates variables of different kinds, so it has no matrix form"
            )
        columns: NDArray[np.generic] = np.asarray(X)
        if columns.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {columns.shape}")
        encoded: list[Float64Array] = [
            self.x_kind.encode(columns[:, index], f"column {index}")
            for index in range(np.size(columns, axis=1))
        ]
        if not encoded:
            return CorrelationMatrix(
                statistics=np.empty((0, 0)), p_values=np.empty((0, 0))
            )
        return self._evaluate_columns(columns, encoded)

    def _evaluate_columns(
        self, columns: NDArray[np.generic], encoded: list[Float64Array]
    ) -> CorrelationMatrix:
        # Metrics with a batch computation override this.
        num_columns: int = len(encoded)
        statistics: Float64Array = np.full((num_columns, num_columns), np.nan)
        p_values: Float64Array = np.full((num_columns, num_columns), np.nan)
        pairs: list[tuple[int, int]] = (
            [(i, i) for i in range(num_columns)]
            + list(combinations(range(num_columns), 2))
            if self.is_symmetric
            else [(i, j) for i in range(num_columns) for j in range(num_columns)]
        )
        for i, j in pairs:
            # Shared label sets need the labels of a pair encoded together.
            result: CorrelationResult = (
                self.evaluate(columns[:, i], columns[:, j])
                if self.is_label_set_shared
                else self._evaluate_encoded(encoded[i], encoded[j])
            )
            statistic: float = np.nan if result.statistic is None else result.statistic
            p_value: float = np.nan if result.p_value is None else result.p_value
            statistics[i, j] = statistic
            p_values[i, j] = p_value
            if self.is_symmetric:
                statistics[j, i] = statistic
                p_values[j, i] = p_value
        return CorrelationMatrix(statistics=statistics, p_values=p_values)

    @abstractmethod
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        """
        Compute the metric on validated data.

        Parameters
        ----------
        x : Float64Array
            The encoded first variable.
        y : Float64Array
            The encoded second variable, aligned with x.

        Returns
        -------
        CorrelationResult
            The outcome.
        """

    def _encode_pair(
        self, x: ArrayLike, y: ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        if not self.is_label_set_shared:
            return self.x_kind.encode(x, "x"), self.y_kind.encode(y, "y")
        x_labels: NDArray[np.generic] = np.asarray(x)
        y_labels: NDArray[np.generic] = np.asarray(y)
        if x_labels.shape != y_labels.shape:
            raise ValueError(
                f"x and y must have the same length, got shapes {x_labels.shape} and {y_labels.shape}"
            )
        # Concatenation would stringify the numbers, so that 1.0 never equals "1".
        kinds: set[str] = {x_labels.dtype.kind, y_labels.dtype.kind}
        if kinds & set("UST") and kinds & set("biuf"):
            raise TypeError(
                f"x and y must contain labels of one type, got {x_labels.dtype} and {y_labels.dtype}"
            )
        codes: Float64Array = self.x_kind.encode(
            np.concatenate([x_labels, y_labels]), "x and y"
        )
        return codes[: x_labels.shape[0]], codes[x_labels.shape[0] :]

    def _with_safe_magnitude(
        self, x: Float64Array, y: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        # Scaling by powers of two is exact. Metrics that compare x and y on one scale
        # need one factor, and the others are free to use separate ones.
        largest_x: float = self._largest_magnitude(x)
        largest_y: float = self._largest_magnitude(y)
        exponent_x: int
        exponent_y: int
        if ScalingKind.PROPORTIONAL in self.supported_scaling_kinds():
            exponent_x = self._rescaling_exponent(largest_x)
            exponent_y = self._rescaling_exponent(largest_y)
        else:
            exponent_x = exponent_y = self._rescaling_exponent(
                max(largest_x, largest_y)
            )
        if exponent_x == 0 and exponent_y == 0:
            return x, y
        return np.ldexp(x, -exponent_x), np.ldexp(y, -exponent_y)

    @staticmethod
    def _largest_magnitude(values: Float64Array) -> float:
        magnitudes: Float64Array = np.abs(values)
        return float(np.max(magnitudes))

    @classmethod
    def _rescaling_exponent(cls, magnitude: float) -> int:
        if magnitude == 0 or (
            cls._MIN_SAFE_MAGNITUDE <= magnitude <= cls._MAX_SAFE_MAGNITUDE
        ):
            return 0
        return math.frexp(magnitude)[1]

    def _scaling_rejection_reason(self, kind: ScalingKind) -> str:
        restriction: ScalingRestriction | None = self.scaling_restriction
        if restriction is not None and kind not in restriction.allowed_kinds:
            return restriction.reason
        return (
            "it would leave only the sign of each value of a one-dimensional variable"
        )

    def _validate_num_samples(self, num_samples: int) -> None:
        # Metrics that hold data aligned with x and y override this to check it.
        _ = num_samples

    def _with_scaled_data(self, scaling: ScalingMethod) -> Self:
        # Metrics that hold data aligned with x and y override this to scale it too.
        _ = scaling
        return self

    @staticmethod
    def _scale(
        values: ArrayLike, kind: VariableKind, name: str, scaling: ScalingMethod
    ) -> ArrayLike:
        if not kind.is_numeric:
            return values
        encoded: Float64Array = kind.encode(values, name)
        samples: Float64Array = encoded.reshape(len(encoded), -1)
        if scaling.kind is ScalingKind.SAMPLE_WISE and np.size(samples, axis=1) == 1:
            raise ValueError(
                f"{name} has one feature, so {scaling.kind.name} scaling would leave only the sign of each value"
            )
        scaled: NDArray[np.floating] = scaling.build_scaler().fit_transform(samples)
        return scaled.reshape(encoded.shape)

    @staticmethod
    def _is_constant(values: Float64Array) -> bool:
        spreads: Float64Array = np.ptp(values, axis=0)
        return float(np.max(spreads)) == 0
