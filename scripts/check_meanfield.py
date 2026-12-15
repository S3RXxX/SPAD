"""Numerical checks of the mean-field results in the report appendix (uniform deletion, a = 0).

Usage (fast, a few seconds; reads existing results, runs no simulation):
    python scripts/check_meanfield.py [--results results/night04_12 results/night_06_12]

Checks
1. Closed forms for p_0 (both regimes and the c -> infinity limit) against the truncated
   stationary rate equation solved as a banded linear system.
2. Normalisation sum p_k = 1 and mean degree sum k p_k = 2(m - lambda).
3. Tail: power-law exponent gamma = 1 + 1/(alpha - beta) and gamma > 3 + c/m, or ratio
   p_{k+1}/p_k -> (alpha/beta)(1 + sigma/k) with sigma = c - 1 - 1/(beta - alpha).
4. Small-lambda asymptotics p_0 ~ K_{m,c} lambda^m.
5. Mean-field p_0 versus the simulated isolated fraction (a = 0 runs).
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import solve_banded

mp.mp.dps = 30


def coefficients(m: int, lam: float, c: float) -> tuple[float, float, float]:
    A = 2 * (m - lam) + c
    return A, m / A, lam / (m - lam)


def solve_rate(m: int, lam: float, c: float, K: int) -> np.ndarray:
    """Stationary rate equation truncated at K (p_{K+1} = 0)."""
    _, al, be = coefficients(m, lam, c)
    k = np.arange(K + 1, dtype=float)
    ab = np.zeros((3, K + 1))
    ab[1] = 1 + al * (k + c) + be * k
    ab[0, 1:] = -be * k[1:]
    ab[2, :-1] = -al * (k[:-1] + c)
    rhs = np.zeros(K + 1)
    rhs[m] = 1.0
    return solve_banded((1, 1), ab, rhs)


def tail_ratios(m: int, lam: float, c: float, K: int) -> np.ndarray:
    """r[k] = p_{k+1}/p_k of the minimal solution (stable backward recursion)."""
    _, al, be = coefficients(m, lam, c)
    r = np.zeros(K + 1)
    for k in range(K, m, -1):
        r[k - 1] = al * (k - 1 + c) / (1 + al * (k + c) + be * k - be * (k + 1) * r[k])
    return r


def p0_closed(m: int, lam: float, c: float) -> mp.mpf:
    if lam == 0:
        return mp.mpf(0)
    _, al, be = coefficients(m, lam, c)
    al, be, c = mp.mpf(al), mp.mpf(be), mp.mpf(c)
    if al > be:
        nu = 1 / (al - be)
        return be**m / al ** (m + 1) * mp.beta(m + 1, c + nu) * mp.hyp2f1(nu + 1, m + 1, m + 1 + c + nu, be / al)
    if al < be:
        nu = 1 / (be - al)
        return mp.beta(m + 1, nu) / be * mp.hyp2f1(nu + 1 - c, m + 1, m + 1 + nu, al / be)
    raise ValueError("critical case alpha = beta has no closed form here")


def p0_limit(m: int, lam: float) -> mp.mpf:
    """c -> infinity."""
    be = mp.mpf(lam) / (m - lam)
    return mp.beta(m + 1, 1 / be) / be * mp.hyp1f1(m + 1, m + 1 + 1 / be, -m / be)


def K_small_lambda(m: int, c: float) -> float:
    th = 2 + c / m
    return th ** (m + 1) * float(mp.beta(m + 1, c + th)) / m**m


def check_formulas() -> None:
    worst = worst_mass = worst_mean = 0.0
    for m in (1, 2, 3, 6):
        for c in (0.0, 1.0, 5.0, 9.21, 100.0):
            for f in (0.05, 0.1, 0.25, 0.4, 0.5, 0.75, 0.9):
                lam = f * m
                _, al, be = coefficients(m, lam, c)
                if abs(al - be) < 1e-12:
                    continue
                p = solve_rate(m, lam, c, 400_000)
                k = np.arange(p.size)
                worst = max(worst, abs(p[0] - float(p0_closed(m, lam, c))) / p[0])
                worst_mass = max(worst_mass, abs(p.sum() - 1))
                worst_mean = max(worst_mean, abs((k * p).sum() - 2 * (m - lam)))
                if al > be:
                    assert 1 + 1 / (al - be) > 3 + c / m
    print(f"[1] max rel. error of closed-form p0: {worst:.1e}")
    from scipy.special import gammaln
    worst0 = 0.0
    for m in (1, 2, 3, 6):
        for c in (0.0, 1.0, 5.0, 9.21, 100.0):
            p = solve_rate(m, 0.0, c, 400_000)
            th = 2 + c / m
            k = np.arange(m, 2000)
            exact = np.exp(np.log(th) + gammaln(k + c) + gammaln(m + c + th) - gammaln(m + c) - gammaln(k + c + 1 + th))
            worst0 = max(worst0, np.abs(exact - p[m:2000]).max(), np.abs(p[:m]).max() if m else 0.0)
    print(f"    lambda = 0 closed form: max abs. error {worst0:.1e}")
    print(f"[2] max |sum p - 1| = {worst_mass:.1e}, max |<k> - 2(m-lam)| = {worst_mean:.1e} (truncation K=4e5)")

    print("[3] tails at k = 1e6 (backward recursion)")
    for m, f, c in [(1, 0.4, 0.0), (2, 0.1, 1.0), (2, 0.05, 100.0), (3, 0.25, 5.0), (6, 0.25, 9.21)]:
        lam = f * m
        _, al, be = coefficients(m, lam, c)
        r = tail_ratios(m, lam, c, 4_000_000)
        k = 1_000_000
        if al > be:
            print(f"    m={m} f={f} c={c}: power law, -k log(p_k+1/p_k) = {-k*math.log(r[k]):.4f}, gamma = {1+1/(al-be):.4f}")
        else:
            sig = c - 1 - 1 / (be - al)
            print(f"    m={m} f={f} c={c}: exponential, ratio = {r[k]:.8f}, predicted = {(al/be)*(1+sig/k):.8f}")

    worst_lim = 0.0
    for m in (1, 2, 3, 6):
        for f in (0.05, 0.25, 0.5, 0.9):
            p = solve_rate(m, f * m, 1e9, 5000)
            worst_lim = max(worst_lim, abs(p[0] - float(p0_limit(m, f * m))) / p[0])
    print(f"    c -> inf limit formula vs c = 1e9: max rel. diff {worst_lim:.1e}")

    print("[4] p0 / (K lam^m) as lam -> 0")
    for m in (1, 2, 3):
        for c in (0.0, 5.0):
            vals = [float(p0_closed(m, lam, c)) / (K_small_lambda(m, c) * lam**m) for lam in (1e-2, 1e-3, 1e-4)]
            print(f"    m={m} c={c}: " + ", ".join(f"{v:.6f}" for v in vals))


def compare_simulations(dirs: list[Path]) -> None:
    print("[5] simulated isolated fraction vs mean-field p0 (a = 0, lambda > 0)")
    for d in dirs:
        groups = collections.defaultdict(list)
        with open(d / "runs.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                if float(row["a"]) == 0 and float(row["lam_frac"]) > 0:
                    key = (int(row["n"]), int(row["m"]), row["c_spec"], float(row["lam_frac"]))
                    groups[key].append((float(row["c"]), float(row["frac_isolated"])))
        by_n = collections.defaultdict(list)
        for (n, m, _, f), v in groups.items():
            x = np.array([t[1] for t in v])
            pred = solve_rate(m, f * m, v[0][0], 20_000)[0]
            sem = x.std(ddof=1) / math.sqrt(x.size)
            by_n[n].append((abs(x.mean() - pred), abs(x.mean() - pred) / sem if sem > 0 else 0.0))
        for n in sorted(by_n):
            diffs = np.array(by_n[n])
            print(f"    {d.name} n={n:>6}: configs={len(diffs):3d}  max|diff|={diffs[:,0].max():.4f}  "
                  f"median|diff|/sem={np.median(diffs[:,1]):.2f}  max|diff|/sem={diffs[:,1].max():.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="*", type=Path,
                    default=[Path("results/night04_12"), Path("results/night_06_12")])
    args = ap.parse_args()
    check_formulas()
    compare_simulations([d for d in args.results if (d / "runs.csv").exists()])


if __name__ == "__main__":
    main()
