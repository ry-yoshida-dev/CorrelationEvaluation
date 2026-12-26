"""Public API of kendall_tau."""

from .metric import KendallTau
from .variant import KendallVariant

__all__ = [
    "KendallTau",
    "KendallVariant",
]
