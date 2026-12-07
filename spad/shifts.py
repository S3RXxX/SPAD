"""Shift functions c(n) for the SPAD model.

The shift c is the "initial attractiveness" added to every vertex degree in the attachment kernel.
In SPAD it depends on the *final* size n of the run but is constant during the run.

Shift objects are small frozen dataclasses (not lambdas) so that they are picklable, which is
needed for multiprocessing sweeps in :mod:`spad.experiments`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Union

ShiftLike = Union[float, int, Callable[[int], float]]


@dataclass(frozen=True)
class ConstantShift:
    """c(n) = value."""

    value: float = 0.0

    def __call__(self, n: int) -> float:
        return float(self.value)

    def label(self) -> str:
        return f"{self.value:g}"


@dataclass(frozen=True)
class LogShift:
    """c(n) = scale * log(n)."""

    scale: float = 1.0

    def __call__(self, n: int) -> float:
        return self.scale * math.log(n)

    def label(self) -> str:
        return f"{self.scale:g}*log(n)"


@dataclass(frozen=True)
class PowerShift:
    """c(n) = scale * n**alpha."""

    alpha: float
    scale: float = 1.0

    def __call__(self, n: int) -> float:
        return self.scale * n**self.alpha

    def label(self) -> str:
        return f"{self.scale:g}*n^{self.alpha:g}"


@dataclass(frozen=True)
class PowerLogShift:
    """c(n) = scale * n**alpha * log(n)**beta."""

    alpha: float = 1.0
    beta: float = 1.0
    scale: float = 1.0

    def __call__(self, n: int) -> float:
        return self.scale * n**self.alpha * math.log(n)**self.beta

    def label(self) -> str:
        return f"{self.scale:g}*n^{self.alpha:g}*log(n)^{self.beta:g}"


def resolve_shift(c: ShiftLike, n: int) -> float:
    """Return the numeric value of the shift for target size n."""
    value = float(c(n)) if callable(c) else float(c)
    if value < 0 or math.isnan(value) or math.isinf(value):
        raise ValueError(f"shift c(n) must be a finite number >= 0, got {value}")
    return value


def shift_label(c: ShiftLike) -> str:
    """Human-readable label used in result tables."""
    if hasattr(c, "label"):
        return c.label()  # type: ignore[union-attr]
    if callable(c):
        return getattr(c, "__name__", repr(c))
    return f"{float(c):g}"
