"""Local (tree) limit of SPAD with uniform deletion (a = 0): giant component and matchings.

No simulation here: everything is computed from the branching description derived in
``report/appendix/local_limit.tex`` (same notation).  In logarithmic time every half-edge of a
vertex produces a new one at rate ``alpha = m/A`` and is removed at rate ``beta = lam/(m-lam)``, and
new ones immigrate at rate ``alpha*c``.  The *age* of a vertex (or edge) born at step t is
``log(n/t)``; the age of a uniform vertex is Exp(1).

An edge of age y is explored either towards its older endpoint (type O) or its younger one (type Y).

* ``mean_kernel`` / ``spectral_radius`` / ``critical_fraction``: mean offspring operator; a giant
  component is predicted iff the spectral radius is > 1.
* ``critical_beta_uniform``: the same threshold for c -> infinity from the closed (Kummer) form.
* ``LocalLimit.product``: Phi[phi], the expected product of marks phi over the offspring.
  Extinction solves phi = Phi[phi] (giant fraction); matching messages solve a = Phi[1 - a].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import eigs


def rates(m: int, lam: float, c: float) -> tuple[float, float]:
    """(alpha, beta) of the birth-death-immigration process of the degree."""
    return m / (2 * (m - lam) + c), lam / (m - lam)


def _expint(r: float, u):
    """(exp(r u) - 1)/r, continuous at r = 0."""
    return u if abs(r) < 1e-12 else np.expm1(r * u) / r


def second_moment(m: int, lam: float, c: float) -> float:
    """Stationary <k^2> (finite iff alpha - beta < 1/2, i.e. unless lam = 0 and c = 0)."""
    al, be = rates(m, lam, c)
    k1 = 2 * (m - lam)
    if 2 * (al - be) >= 1 - 1e-14:
        return math.inf
    return (al * (k1 * (1 + 2 * c) + c) + be * k1 + m * m) / (1 - 2 * (al - be))


# ------------------------------------------------------------------ isolated vertices
def p0_critical(m: int, lam: float, c: float) -> float:
    """p_0 on the critical line alpha = beta (Tricomi U)."""
    al, be = rates(m, lam, c)
    if abs(al - be) > 1e-9:
        raise ValueError("p0_critical needs alpha == beta")
    return float(mp.factorial(m) / al * mp.hyperu(m + 1, 2 - c, 1 / mp.mpf(al)))


def p0_integral(m: int, lam: float, c: float) -> float:
    """p_0 as the Exp(1) average of P(degree 0 at age tau); valid for all alpha, beta."""
    al, be = rates(m, lam, c)
    r = al - be

    def f(t):
        e = t if abs(r) < 1e-12 else mp.expm1(r * t) / r  # integral of exp(r s)
        den = 1 + al * e
        return mp.exp(-t) * (be * e / den) ** m * den ** (-c)

    return float(mp.quad(f, [0, 0.5, 1, 2, 5, 10, 30, 80]))


# ------------------------------------------------------------------ giant component threshold
def mean_kernel(m: int, lam: float, c: float, y_max: float, size: int):
    """Mean offspring matrix on a midpoint grid of ages; block order (O, Y)."""
    al, be = rates(m, lam, c)
    r = al - be
    h = y_max / size
    y = (np.arange(size) + 0.5) * h
    u = np.abs(y[:, None] - y[None, :])
    older = y[None, :] > y[:, None]  # column age > row age
    half = np.where(np.eye(size, dtype=bool), 0.5, 1.0)  # diagonal cell belongs half to each side
    up, dn = older * 1.0 + np.eye(size) * 0.5, (~older) * half
    ex, ei = np.exp(r * u), _expint(r, u)
    surv = np.exp(-be * y)[None, :]
    k1, k2 = 2 * (m - lam), second_moment(m, lam, c)
    b1, b2 = k1 + c, k2 + c * k1
    spine = 1 + al * ei  # edge known to survive, plus its descendants
    imm = c * (1 + al * ei)  # shift, plus immigrated descendants
    tagged = spine + (m - 1) * ex + imm
    oo = al * np.exp(-u) * tagged * surv * up * h
    oy = (al * al / m * np.exp(-u) * (ex * b2 + (spine + imm) * b1) * up
          + al * (spine + al / m * b2 * ex + imm) * dn) * surv * h
    yo = np.diag((m - 1) * np.exp(-be * y))
    yy = al * tagged * surv * dn * h
    return y, np.block([[oo, oy], [yo, yy]])


def _radius(y: np.ndarray, mat: np.ndarray) -> float:
    """Perron root of the mean offspring matrix (Krylov method; plain power iteration is slow).

    The similarity transform by exp(-y/2) balances the matrix. Without it the matrix is so
    non-normal for large y_max that rounding errors create spurious large eigenvalues.
    """
    yy = np.concatenate([y, y])
    mat = mat * np.exp((yy[None, :] - yy[:, None]) / 2)
    v0 = np.ones(mat.shape[0])
    return float(eigs(mat, k=1, which="LR", v0=v0, tol=1e-10, return_eigenvectors=False)[0].real)


def spectral_radius(m: int, lam: float, c: float, y_max: float | None = None, size: int = 300) -> float:
    """Spectral radius, Richardson-extrapolated in the grid step."""
    if lam <= 0:
        raise ValueError("needs lam > 0 (without deletion the graph is connected)")
    if y_max is None:
        be = rates(m, lam, c)[1]
        y_max = min(60.0, 12 / be**0.5 + 4) if be < 1 else 32 / (be + 1)
    r1 = _radius(*mean_kernel(m, lam, c, y_max, size))
    r2 = _radius(*mean_kernel(m, lam, c, y_max, 2 * size))
    return (4 * r2 - r1) / 3


def critical_fraction(m: int, c: float, size: int = 250) -> float:
    """Critical f = lam/m of the giant component (m >= 2)."""
    if m < 2:
        raise ValueError("m = 1 has no giant component for any lam > 0")
    return brentq(lambda f: spectral_radius(m, f * m, c, size=size) - 1, 0.3, 0.99999, xtol=1e-6)


def critical_beta_uniform(m: int) -> float:
    """beta_c for c -> infinity: largest root of the Kummer function condition."""
    if m < 2:
        raise ValueError("m = 1 has no giant component for any lam > 0")
    sq = mp.sqrt(m)

    def g(be):
        d = 1 / mp.mpf(be) - 1
        # 1F1(-(sq-1)d/2; d; z) with d -> 0 removable: sum the series directly
        z, a = 2 * sq / be, -(sq - 1) * d / 2
        term, tot, k = -(sq - 1) / 2 * z, mp.mpf(1), 1
        while True:
            tot += term
            if abs(term) < mp.mpf(10) ** -25 and k > z:
                return tot
            term *= (a + k) / (d + k) * z / (k + 1)
            k += 1

    hi = mp.mpf(60 * m)
    lo = hi
    while g(lo) > 0:
        hi, lo = lo, lo * mp.mpf("0.97")
    return float(mp.findroot(g, (lo, hi), solver="anderson"))


# ------------------------------------------------------------------ generating functional
@dataclass
class LocalLimit:
    """Generating functional of the local limit on a uniform grid of ages [0, y_max]."""

    m: int
    lam: float
    c: float
    y_max: float = 10.0
    size: int = 601

    def __post_init__(self) -> None:
        self.al, self.be = rates(self.m, self.lam, self.c)
        self.y = np.linspace(0, self.y_max, self.size)
        self.h = self.y[1]
        self.w = np.full(self.size, self.h)
        self.w[0] = self.w[-1] = self.h / 2
        dens = np.exp(-self.y) * self.w
        self.age_weights = dens / dens.sum()
        self._mass = np.ones(self.size)
        one = np.ones(self.size)
        self._mass = self.product(one, one)[0]  # normalises type O, so that Phi[1] = 1 on the grid

    def product(self, phi_o: np.ndarray, phi_y: np.ndarray):
        """(Phi_O, Phi_Y, Phi_root) for marks phi_o, phi_y in [0, 1]."""
        m, c, al, be, h, N = self.m, self.c, self.al, self.be, self.h, self.size
        # Q(y; w) = w E(y) + U(y): a half-edge of age y with mark w, together with its descendants;
        # q(y) = Q(y; phi_y(y)); L(y) = int_0^y (1 - q). Exponential integrator: exact for phi = 1.
        E, U, q, L, dec = np.ones(N), np.zeros(N), np.empty(N), np.zeros(N), np.ones(N)
        q[0] = phi_y[0]
        for i in range(1, N):
            qi = q[i - 1]
            for _ in range(4):
                rho = al + be - al * 0.5 * (q[i - 1] + qi)
                dec[i] = math.exp(-h * rho)
                E[i] = E[i - 1] * dec[i]
                U[i] = U[i - 1] * dec[i] + be * (h if rho * h < 1e-12 else (1 - dec[i]) / rho)
                qi = E[i] * phi_y[i] + U[i]
            q[i] = qi
            L[i] = L[i - 1] + 0.5 * h * ((1 - q[i - 1]) + (1 - qi))
        I = np.exp(-al * L)
        Ic = np.exp(-al * c * L)
        Q = E * phi_o + U
        root = Q**m * Ic
        out_y = Q ** (m - 1) * Ic * I
        # Type O: older endpoint, size-biased by (degree + c) when the edge arrived (age y). This is
        # the theta-derivative at 1 when every half-edge alive at age y is weighted by theta:
        # dQ/dtheta (s; w) = w P(s) + R(s), dq/dtheta = qd, Z = int_y^s qd (vectorised over y <= s).
        num, P, R, Z, qd = (np.zeros(N) for _ in range(5))
        for s in range(N):
            if s > 0:
                p = slice(0, s)
                a, b = 0.5 * h * al * dec[s], 0.5 * h * al
                P[p] = dec[s] * P[p] + a * E[s - 1] * qd[p]
                R[p] = dec[s] * R[p] + a * U[s - 1] * qd[p]
                new = (phi_y[s] * P[p] + R[p]) / (1 - b * q[s])
                P[p] += b * E[s] * new
                R[p] += b * U[s] * new
                Z[p] += 0.5 * h * (qd[p] + new)
                qd[p] = new
            P[s], R[s], qd[s] = E[s], U[s], q[s]
            j = slice(0, s + 1)  # ages y <= s
            val = Ic[s] * (c * Q[s] ** m * (1 + al * Z[j]) + m * Q[s] ** (m - 1) * (phi_o[s] * P[j] + R[j]))
            ww = np.full(s + 1, h if s < N - 1 else h / 2)
            ww[s] = h / 2
            num[j] += al / m * np.exp(self.y[j] - self.y[s]) * ww * val
        if not np.isfinite(num).all():
            raise FloatingPointError("non-finite generating functional; refine the grid")
        return I * num / self._mass, out_y, root

    # -------------------------------------------------------------- giant component
    def giant_fraction(self, tol: float = 1e-7, max_iter: int = 3000) -> float:
        """Survival probability of the local limit."""
        o = y = np.zeros(self.size)
        prev = 2.0
        for _ in range(max_iter):
            o, y, root = self.product(o, y)
            val = 1 - float(self.age_weights @ root)
            if abs(prev - val) < tol:
                break
            prev = val
        return val

    # -------------------------------------------------------------- matchings
    def _mutual(self, a_o, a_y) -> float:
        mass = self.m * np.exp(-(1 + self.be) * self.y) * self.w
        return float((mass * a_o * a_y).sum())

    def leaf_removal_bound(self, tol: float = 1e-7, max_iter: int = 3000) -> tuple[float, float]:
        """(lower bound on deficiency/n from leaf removal, gap between the two extremal solutions)."""
        lo = (np.zeros(self.size),) * 2
        prev = 2.0
        for _ in range(max_iter):
            ho, hy, root_hi = self.product(1 - lo[0], 1 - lo[1])
            no, ny, root_lo = self.product(1 - ho, 1 - hy)
            lo = (no, ny)
            val = float(self.age_weights @ (root_hi + root_lo))
            if abs(prev - val) < tol:
                break
            prev = val
        d = val - 1 + self._mutual(no, hy) + self._mutual(ho, ny)
        return d, float(self.age_weights @ (root_hi - root_lo))

    def symmetric_bound(self, tol: float = 1e-8, max_iter: int = 4000, damping: float = 0.5) -> tuple[float, float]:
        """(2 P(0) + P(1) - 1 at the solution of a = Phi[1 - a], residual)."""
        o = y = np.full(self.size, 0.4)
        for _ in range(max_iter):
            no, ny, root = self.product(1 - o, 1 - y)
            res = max(np.abs(no - o).max(), np.abs(ny - y).max())
            o, y = (1 - damping) * o + damping * no, (1 - damping) * y + damping * ny
            if res < tol:
                break
        no, ny, root = self.product(1 - o, 1 - y)
        return 2 * float(self.age_weights @ root) + 2 * self._mutual(o, y) - 1, res


def critical_shift(m: int, size: int = 401, bracket: tuple[float, float] = (0.0, 40.0)) -> float:
    """Shift c* at which the symmetric matching bound changes sign for lam = 0 (m = 2, 3).

    Below c* a positive fraction of the vertices is unmatched although no vertex is isolated.
    """
    def bound(s, c):
        return LocalLimit(m, 0.0, c, size=s).symmetric_bound()[0]

    def f(c):
        return (4 * bound(size, c) - bound((size + 1) // 2, c)) / 3

    if f(bracket[0]) <= 0:
        raise ValueError(f"no sign change: the bound is not positive at c = {bracket[0]}")
    return brentq(f, *bracket, xtol=1e-4)
