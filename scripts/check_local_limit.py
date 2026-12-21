"""Numerical checks of the local-limit appendix (uniform deletion, a = 0). Runs NO simulation.

    python scripts/check_local_limit.py [--workers 4] [--size 101]
                                        [--out experiment_interpretations/local_limit_2026-12-21.csv]

1. Isolated vertices: integral form of p_0 and the critical-line formula against check_meanfield.
2. Giant component: closed c -> infinity threshold against the discretised mean operator; f_c table.
3. Giant fraction and matching deficiency of the local limit against the stored runs (a = 0),
   at the largest n.  Predictions are Richardson-extrapolated from two grids.
4. First-moment constants of the lam ~ n^(-1/2) window for m = 2.
5. Run-by-run comparison of "no isolated vertex" with "perfect matching" in the stored runs.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from check_meanfield import p0_closed, solve_rate  # noqa: E402
from spad.local_limit import (LocalLimit, critical_beta_uniform, critical_fraction,  # noqa: E402
                              critical_shift, p0_critical, p0_integral, spectral_radius)


def predict(task):
    m, f, c, size = task
    out = []
    for s in (size, 2 * size - 1):
        lim = LocalLimit(m, f * m, c, size=s)
        ks, gap = lim.leaf_removal_bound()
        sym, res = lim.symmetric_bound()
        giant = lim.giant_fraction() if f > 0 else 1.0
        out.append((giant, ks, gap, sym, res))
    a, b = map(np.array, out)
    ext = (4 * b - a) / 3
    return dict(m=m, lam_frac=f, c=c, rho=spectral_radius(m, f * m, c) if f > 0 else float("inf"),
                giant=ext[0], def_leaf=ext[1], leaf_gap=b[2], def_sym=ext[3], residual=b[4],
                grid_change=float(np.abs((b - ext)[[0, 1, 3]]).max()))


def simulated():
    """Mean over replicates at the largest n, a = 0."""
    rows = []
    for run in ("night04_12", "night_06_12"):
        with open(ROOT / "results" / run / "runs.csv", newline="") as fh:
            data = [r for r in csv.DictReader(fh) if float(r["a"]) == 0]
        nmax = max(int(r["n"]) for r in data)
        groups: dict = {}
        for r in data:
            if int(r["n"]) == nmax:
                groups.setdefault((int(r["m"]), float(r["lam_frac"]), float(r["c"]), r["c_spec"]), []).append(r)
        for (m, f, c, spec), rs in groups.items():
            g = np.array([float(r["giant_fraction"]) for r in rs])
            d = np.array([float(r["matching_deficiency"]) / nmax for r in rs])
            rows.append(dict(run=run, m=m, lam_frac=f, c=c, c_spec=spec, n=nmax, sim_giant=g.mean(),
                             sim_giant_sem=g.std(ddof=1) / len(g) ** 0.5, sim_def=d.mean(),
                             sim_def_sem=d.std(ddof=1) / len(d) ** 0.5))
    return rows


def small_lambda_constants() -> None:
    """Uniform attachment, m = 2, lam = Lam/sqrt(n): isolated vertices and pairs of leaves with a
    common neighbour, by quadrature of the first-moment integrals."""
    from scipy.integrate import dblquad, quad
    iso = quad(lambda x: x**2 * np.log(1 / x) ** 2 / 4, 0, 1)[0]
    pair = dblquad(lambda x, y: x**2 * y * np.log(1 / x) * np.log(1 / y), 0, 1, 0, lambda y: y)[0]
    print(f"[4] m=2 window: isolated {iso:.8f} (1/54 = {1/54:.8f}), leaf pairs {pair:.8f} (11/1125 = {11/1125:.8f})")


def isolated_vs_matching() -> None:
    """Stored runs, a = 0, lam > 0: is a perfect matching present whenever there is no isolated vertex?"""
    table: dict = {}
    for run in ("night04_12", "night_06_12"):
        with open(ROOT / "results" / run / "runs.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                if float(r["a"]) == 0 and float(r["lam_frac"]) > 0 and float(r["n_isolated"]) == 0:
                    t = table.setdefault((int(r["m"]), float(r["c"]) >= 1), [0, 0])
                    t[0] += 1
                    t[1] += float(r["matching_deficiency"]) == 0
    print("[5] stored runs without isolated vertices (a = 0, lam > 0): (m, c >= 1): runs, with perfect matching")
    for k in sorted(table):
        print(f"    {k}: {table[k][0]}, {table[k][1]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--size", type=int, default=101, help="coarse grid; doubled for lam/m >= 0.9")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    err = max(abs(p0_integral(m, f * m, c) / float(p0_closed(m, f * m, c)) - 1)
              for m in (1, 2, 3, 6) for c in (0.0, 1.0, 9.21) for f in (0.1, 0.3, 0.75))
    crit = max(abs(p0_critical(m, m / 2, 0.0) / solve_rate(m, m / 2, 0.0, 200_000)[0] - 1) for m in (1, 2, 3, 6))
    print(f"[1] p0: integral vs closed form {err:.1e}; critical line (Tricomi) vs rate equation {crit:.1e}")

    print("[2] threshold for c -> infinity (closed form) and rho of the discretised operator there")
    for m in (2, 3, 4, 6):
        b = critical_beta_uniform(m)
        f = b / (1 + b)
        print(f"    m={m}: beta_c={b:.6f} f_c={f:.6f} <k>_c={2*m*(1-f):.4f} rho={spectral_radius(m, f*m, 1e8):.7f}")
    shifts = (0.1, 0.3, 1.0, 3.0, 5.0, 10.31, 100.0)
    small_lambda_constants()
    isolated_vs_matching()
    with ProcessPoolExecutor(args.workers) as ex:
        print("    f_c(m, c), c = " + ", ".join(map(str, shifts)))
        for m in (2, 3, 4, 6):
            print(f"    m={m}: " + ", ".join(f"{v:.4f}" for v in ex.map(critical_fraction, [m] * 7, shifts)))
        print("    c = 0, f = 0.99, 0.999, 0.9999: " + "; ".join(
            f"m={m} rho=" + ", ".join(f"{spectral_radius(m, f*m, 0.0):.4f}" for f in (.99, .999, .9999)) for m in (2, 3)))

        print("    critical shift of the matching bound at lam = 0: " + ", ".join(
            f"m={m} c*={v:.3f}" for m, v in zip((2, 3), ex.map(critical_shift, (2, 3)))))

        rows = simulated()
        pred = ex.map(predict, [(r["m"], r["lam_frac"], r["c"], args.size if r["lam_frac"] < 0.9 else 2 * args.size - 1) for r in rows])
        rows = [{**r, **p} for r, p in zip(rows, pred)]
    print("[3]  m  f    c_spec      rho    giant  sim      def>=(leaf) (sym)   sim      gap   grid")
    for r in rows:
        print(f"    {r['m']:2d} {r['lam_frac']:.2f} {r['c_spec']:>9} {r['rho']:7.3f} {r['giant']:7.4f} {r['sim_giant']:.4f}"
              f"   {r['def_leaf']:8.4f} {r['def_sym']:8.4f} {r['sim_def']:.4f}  {r['leaf_gap']:.3f} {r['grid_change']:.0e}")
    base = [r for r in rows if r["rho"] > 1.2]  # away from the threshold
    print(f"    rho > 1.2: max |giant - sim| = {max(abs(r['giant'] - r['sim_giant']) for r in base):.4f}")
    print("    max |max(bounds) - sim deficiency| = "
          f"{max(abs(max(r['def_leaf'], r['def_sym'], 0) - r['sim_def']) for r in rows):.4f}")
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
