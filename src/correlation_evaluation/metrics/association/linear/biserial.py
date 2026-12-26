"""Biserial correlation, the polyserial correlation of a binary x with a numeric y."""

from dataclasses import dataclass
from typing import ClassVar

from ....method import CorrelationMethod
from ....variable_kind import VariableKind
from .polyserial import Polyserial


@dataclass(frozen=True)
class Biserial(Polyserial, method=CorrelationMethod.BISERIAL):
    """Biserial correlation, the polyserial correlation of a binary x with a numeric y."""

    x_kind: ClassVar[VariableKind] = VariableKind.BINARY
