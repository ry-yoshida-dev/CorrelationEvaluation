"""Correlation after linearly removing covariates."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Self, override

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy import stats

from ....computation import ColumnSpace
from ....metric import CorrelationMetric
from ....result import CorrelationResult
from ....scaling import ScalingMethod
from ....variable_kind import VariableKind


@dataclass(frozen=True, eq=False)
class CovariateAdjusted(CorrelationMetric, ABC):
    """
    Correlation after linearly removing covariates.

    The p-value tests whether x and y are related given the covariates, through
    the partial correlation. Undefined when no degrees of freedom remain, where a
    partial correlation is always 1 in magnitude. Collinear covariates count once,
    and the units and offsets of covariates do not affect the value. Without
    covariates, the value is the Pearson correlation, or the Spearman correlation
    when rank-based. A config section sets only `is_rank_based`; attach the
    covariates of the data with `with_covariates`. Metrics compare equal when
    their options and covariates are equal.

    Attributes
    ----------
    is_rank_based : bool
        Whether to rank all variables first, for a Spearman-type correlation.
    covariates : Float64Array | None
        The covariates with shape (n_samples,) or (n_samples, n_covariates);
        None for no covariates.
    """

    is_rank_based: bool = False
    covariates: Float64Array | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate the options."""
        ParameterValidator.require_booleans(is_rank_based=self.is_rank_based)
        if self.covariates is not None:
            object.__setattr__(
                self,
                "covariates",
                VariableKind.MULTIVARIATE.encode(self.covariates, "covariates"),
            )

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CovariateAdjusted) or type(other) is not type(self):
            return NotImplemented
        if self.is_rank_based != other.is_rank_based:
            return False
        if self.covariates is None or other.covariates is None:
            return self.covariates is None and other.covariates is None
        return bool(np.array_equal(self.covariates, other.covariates))

    @override
    def __hash__(self) -> int:
        if self.covariates is None:
            return hash((type(self), self.is_rank_based))
        return hash(
            (
                type(self),
                self.is_rank_based,
                self.covariates.shape,
                self.covariates.tobytes(),
            )
        )

    def with_covariates(self, covariates: ArrayLike) -> Self:
        """
        Get this metric with the covariates of the data attached.

        Parameters
        ----------
        covariates : ArrayLike
            The covariates with shape (n_samples,) or (n_samples, n_covariates).

        Returns
        -------
        Self
            A copy with the covariates, which replace any attached before.

        Raises
        ------
        TypeError
            If the covariates are not numbers.
        ValueError
            If the covariates are empty, not finite, or have an unsupported shape.
        """
        return replace(
            self, covariates=VariableKind.MULTIVARIATE.encode(covariates, "covariates")
        )

    @override
    def _validate_num_samples(self, num_samples: int) -> None:
        if self.covariates is None:
            return
        num_rows: int = np.size(self.covariates, axis=0)
        if num_rows != num_samples:
            raise ValueError(
                f"covariates must have one row per sample, got {num_rows} for {num_samples} samples"
            )

    @override
    def _with_scaled_data(self, scaling: ScalingMethod) -> Self:
        # A nonlinear method would otherwise change how x and y relate to the
        # covariates, so that removing them no longer removes their effect.
        if self.covariates is None:
            return self
        return replace(
            self,
            covariates=scaling.build_scaler()
            .fit_transform(self.covariates)
            .astype(np.float64),
        )

    @override
    def _compute(self, x: Float64Array, y: Float64Array) -> CorrelationResult:
        if self.is_rank_based:
            x = stats.rankdata(x)
            y = stats.rankdata(y)
        basis: Float64Array = (
            np.empty((x.size, 0))
            if self._covariate_basis is None
            else self._covariate_basis
        )
        num_covariates: int = np.size(basis, axis=1)
        degrees_of_freedom: int = x.size - num_covariates - 2
        if degrees_of_freedom <= 0:
            return CorrelationResult(statistic=None)
        residual_x: Float64Array = self._residualize(x, basis)
        residual_y: Float64Array = self._residualize(y, basis)
        adjusted_x: Float64Array = self._adjust_x(x, residual_x)
        if self._is_negligible(adjusted_x, x) or self._is_negligible(residual_y, y):
            return CorrelationResult(statistic=None)
        statistic: float = float(stats.pearsonr(adjusted_x, residual_y).statistic)
        if self._is_negligible(residual_x, x):
            return CorrelationResult(statistic=statistic)
        return CorrelationResult.from_t_test(
            statistic,
            num_samples=x.size - num_covariates,
            degrees_of_freedom=degrees_of_freedom,
            tested_correlation=float(stats.pearsonr(residual_x, residual_y).statistic),
        )

    @cached_property
    def _covariate_basis(self) -> Float64Array | None:
        # Decomposed once, because a matrix evaluates many pairs with these covariates.
        if self.covariates is None:
            return None
        return ColumnSpace.orthonormal_basis(
            stats.rankdata(self.covariates, axis=0)
            if self.is_rank_based
            else self.covariates
        )

    @abstractmethod
    def _adjust_x(self, x: Float64Array, residual_x: Float64Array) -> Float64Array:
        """
        Choose the x that this metric correlates with the adjusted y.

        Parameters
        ----------
        x : Float64Array
            The first variable.
        residual_x : Float64Array
            The first variable with the covariates removed.

        Returns
        -------
        Float64Array
            The x to correlate.
        """

    @staticmethod
    def _residualize(values: Float64Array, basis: Float64Array) -> Float64Array:
        centered: Float64Array = values - values.mean()
        return centered - basis @ (basis.T @ centered)

    @staticmethod
    def _is_negligible(residuals: Float64Array, values: Float64Array) -> bool:
        # Residuals of a fully explained variable are rounding noise, not signal.
        return bool(
            np.linalg.norm(residuals) <= 1e-10 * np.linalg.norm(values - values.mean())
        )
