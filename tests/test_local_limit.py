"""Fast tests of spad.local_limit (analytic predictions; no simulation)."""
import math

import numpy as np
import pytest

from spad.local_limit import (LocalLimit, critical_beta_uniform, p0_critical, p0_integral,
                              second_moment, spectral_radius)


def _rate_equation(m, lam, c, K=20_000):
    solve_banded = pytest.importorskip("scipy.linalg").solve_banded
    al, be = m / (2 * (m - lam) + c), lam / (m - lam)
    k = np.arange(K + 1.0)
    ab = np.zeros((3, K + 1))
    ab[1] = 1 + al * (k + c) + be * k
    ab[0, 1:] = -be * k[1:]
    ab[2, :-1] = -al * (k[:-1] + c)
    rhs = np.zeros(K + 1)
    rhs[m] = 1
    return k, solve_banded((1, 1), ab, rhs)


@pytest.mark.parametrize("m,lam,c", [(2, 0.6, 1.0), (3, 2.1, 5.0), (2, 1.0, 0.0)])
def test_p0_and_second_moment_match_rate_equation(m, lam, c):
    k, p = _rate_equation(m, lam, c)
    assert p0_integral(m, lam, c) == pytest.approx(p[0], rel=1e-9)
    assert second_moment(m, lam, c) == pytest.approx((k**2 * p).sum(), rel=1e-3)
    if (m, lam, c) == (2, 1.0, 0.0):
        assert p0_critical(m, lam, c) == pytest.approx(p[0], rel=1e-9)


@pytest.mark.parametrize("m", [2, 3])
def test_closed_threshold_matches_mean_operator(m):
    be = critical_beta_uniform(m)
    assert spectral_radius(m, m * be / (1 + be), 1e8, size=150) == pytest.approx(1, abs=1e-5)


def test_functional_is_normalised_and_gives_p0():
    lim = LocalLimit(2, 1.0, 1.0, size=201)
    one, zero = np.ones(201), np.zeros(201)
    assert max(np.abs(1 - x).max() for x in lim.product(one, one)) < 1e-10
    # marks 0: only vertices without any edge survive
    assert lim.age_weights @ lim.product(zero, zero)[2] == pytest.approx(p0_integral(2, 1.0, 1.0), abs=1e-3)


def test_functional_linearises_to_mean_operator():
    """(1 - Phi[1 - eps h])/eps must equal the mean operator applied to h."""
    from spad.local_limit import mean_kernel
    m, lam, c, eps = 2, 1.0, 1.0, 1e-6
    lim = LocalLimit(m, lam, c, size=401)
    h = np.exp(-lim.y)
    o, y, _ = lim.product(1 - eps * h, 1 - eps * h)
    grid, mat = mean_kernel(m, lam, c, 10.0, 800)
    ref = mat @ np.exp(-np.concatenate([grid, grid]))
    for got, want in ((o, ref[:800]), (y, ref[800:])):
        at = np.interp([0.5, 1.0, 2.0, 4.0], lim.y, (1 - got) / eps)
        assert at == pytest.approx(np.interp([0.5, 1.0, 2.0, 4.0], grid, want), rel=2e-3)


def test_giant_fraction_vanishes_below_threshold():
    assert spectral_radius(2, 1.6, 5.0, size=100) < 1
    assert LocalLimit(2, 1.6, 5.0, size=61).giant_fraction() < 1e-3
    assert LocalLimit(2, 1.0, 0.0, size=61).giant_fraction() == pytest.approx(0.760, abs=5e-3)


def test_matching_bounds():
    # lam = 0: linear deficiency for m = 2, c = 0 although there are no isolated vertices
    assert LocalLimit(2, 0.0, 0.0, size=101).symmetric_bound()[0] == pytest.approx(0.1615, abs=2e-3)
    assert LocalLimit(4, 0.0, 0.0, size=101).symmetric_bound()[0] < 0
    lim = LocalLimit(2, 1.0, 1.0, size=101)
    leaf, gap = lim.leaf_removal_bound()
    assert gap < 1e-3 and leaf == pytest.approx(lim.symmetric_bound()[0], abs=1e-3)
    assert leaf >= p0_integral(2, 1.0, 1.0) - 1e-3
    assert math.isfinite(leaf)


@pytest.mark.parametrize("beta", [0.003, 0.01, 0.1, 0.7, 5.0])
def test_radius_matches_smallest_kummer_zero(beta):
    """c -> infinity: rho = 1/(beta w1), w1 the smallest zero of 1F1(-(sqrt(m)-1)d/2; d; 2 sqrt(m) w)."""
    import mpmath as mp
    m, d = 2, 1 / beta - 1
    sq = math.sqrt(m)

    def g(w):
        return mp.hyp1f1(-(sq - 1) * d / 2, d, 2 * sq * w)

    step = 0.0005 / beta if beta < 1 else 0.01  # zeros get close to each other as beta -> 0
    w = step
    while g(w) > 0:
        w += step
    exact = 1 / (beta * float(mp.findroot(g, (w - step, w), solver="anderson")))
    y_max = {0.003: 600, 0.01: 300, 0.1: 60}.get(beta)
    size = 800 if beta < 0.1 else 300
    got = spectral_radius(m, m * beta / (1 + beta), 1e9, y_max=y_max, size=size)
    assert got == pytest.approx(exact, rel=2e-3)
    assert got < 2 * (m + math.sqrt(m * (m - 1)))  # limit beta -> 0
