"""Parameters of the SPAD (Shifted Preferential Attachment with Deletion) model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .shifts import ShiftLike, resolve_shift, shift_label


@dataclass(frozen=True)
class SPADParams:
    """Parameters of one SPAD run.

    Attributes
    ----------
    n : final number of vertices (target size).
    m : number of distinct edges each newcomer creates (fixed).
    c : shift (initial attractiveness). A number, or a callable ``c(n)`` such as
        :class:`spad.shifts.LogShift`. It is evaluated once at the final size ``n`` and kept
        constant during the run.
    q : probability for each of the ``r`` deletion chances per step, in [0, 1].
    r : maximum number of deletions per step. The number of deletions in a step is Bin(r, q).
    a : deletion exponent. A removed edge uv is chosen with probability proportional to
        (d_u + d_v)**a. a = 0 uniform, a > 0 hub-targeted, a < 0 anti-preferential.
    seed : seed for reproducibility (None = random).

    The expected number of deletions per step is ``lam = r * q`` and must be < m so that the
    graph keeps growing (net growth m - lam edges per step).
    """

    n: int
    m: int
    c: ShiftLike = 0.0
    q: float = 0.0
    r: int = 1
    a: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.m, int) or self.m < 1:
            raise ValueError("m must be an integer >= 1")
        if not isinstance(self.n, int) or self.n < self.m + 1:
            raise ValueError("n must be an integer >= m + 1 (the initial clique)")
        if not (0.0 <= self.q <= 1.0):
            raise ValueError("q must be in [0, 1]")
        if not isinstance(self.r, int) or self.r < 1:
            raise ValueError("r must be an integer >= 1")
        if self.r * self.q >= self.m:
            raise ValueError(f"lambda = r*q = {self.r * self.q} must be < m = {self.m}")
        if math.isnan(self.a) or math.isinf(self.a):
            raise ValueError("a must be finite")
        resolve_shift(self.c, self.n)  # validates c(n) >= 0

    @property
    def shift(self) -> float:
        """Numeric shift c(n) for this run."""
        return resolve_shift(self.c, self.n)

    @property
    def shift_label(self) -> str:
        return shift_label(self.c)

    @property
    def lam(self) -> float:
        """Expected number of deletions per step."""
        return self.r * self.q

    @classmethod
    def from_lambda(cls, n: int, m: int, lam: float, r: Optional[int] = None, **kwargs) -> "SPADParams":
        """Build parameters from the expected deletions per step ``lam`` (q = lam / r).

        If ``r`` is not given, the smallest r >= 1 with r >= lam is used, so that q <= 1.
        """
        if lam < 0:
            raise ValueError("lam must be >= 0")
        if r is None:
            r = max(1, math.ceil(lam))
        return cls(n=n, m=m, q=lam / r, r=r, **kwargs)
