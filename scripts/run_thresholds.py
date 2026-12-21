#!/usr/bin/env python3
"""The three threshold sweeps suggested by the local-limit analysis (uniform deletion, a = 0).

Theory: report/appendix/local_limit.tex. Each sweep has its own folder ``<out>_<sweep>``.

window   Isolated vertices vs perfect matchings (H3). c = n^2 (uniform attachment), m = 2, 3 and
         lam = Lam * n^(-1/m), where Lam is chosen so that the limiting mean number of isolated
         vertices is ``mu`` (Lam = (mu/K_m)^(1/m)). Theory, n -> infinity: P(N0 = 0) = exp(-mu);
         m = 2: P(perfect matching) <= exp(-(1 + 66/125) mu), strictly smaller;
         m = 3: both probabilities coincide (conjecture). At finite n compare P(N0 = 0) with the
         column theory_no_isolated = exp(-n p_0(lam)); the limits are approached slowly.
cstar    Critical shift without deletion: m = 2, lam = 0, c from 10 to 14. Theory: a positive fraction
         is unmatched iff c < c* = 12.04 ("only if" is a conjecture).
giant    Giant component around the predicted f_c(m, c), m = 2, 3, c = 1, 5, n^2. No matchings.

Usage (from the project root)
-----------------------------
  python scripts/run_thresholds.py all --dry-run              # count tasks, write nothing
  python scripts/run_thresholds.py all --smoke                # tiny check -> results/thresholds_smoke_*
  nohup python scripts/run_thresholds.py all --workers 12 --max-hours 9 > thresholds.out 2>&1 &
  python scripts/run_thresholds.py window --n 100000 --reps 100   # add a size to the same folder
  python scripts/run_thresholds.py all --report               # tables vs theory; runs nothing

Runs are resumable exactly as in run_overnight.py: repeat the command with the same --seed. Rows,
runs.csv and summary.csv have the same format, plus ``sweep`` and ``x``, the control parameter
(mu, c or lam/m). ``--max-hours`` is the total for all selected sweeps. Matchings use the exact
augmenting-path code (--matching-method networkx for the old one, which took ~400 s at n = 30,000).
The report is printed and saved as ``report.csv`` in each folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from run_overnight import _csv, finalize, load_rows, run_jobs, setup_logging  # noqa: E402

LARGE = "pow2"  # c = n^2: uniform attachment up to O(1/n), Lemma "Large shifts"
C_STAR = 12.038
# predicted lam/m at the giant-component threshold (spad.local_limit.critical_fraction; tested)
F_CRIT = {(2, "1"): 0.8113, (2, "5"): 0.7356, (2, LARGE): 0.7021,
          (3, "1"): 0.9224, (3, "5"): 0.8733, (3, LARGE): 0.8484}
OFFSETS = [-0.06, -0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.06]

SWEEPS = {
    "window": dict(n=[1000, 3000, 10_000, 30_000], reps=400),
    "cstar": dict(n=[3000, 10_000, 30_000, 100_000], reps=50),
    "giant": dict(n=[3000, 10_000, 30_000, 100_000], reps=100),
}
SMOKE = dict(n=[200, 400], reps=2)


def window_constant(m: int) -> float:
    """K_{m,inf} = m! / (m^m (m+1)^(m+1)): E[N0] ~ K n lam^m."""
    return math.factorial(m) / (m**m * (m + 1) ** (m + 1))


def window_lambda(n: int, m: int, mu: float) -> float:
    return (mu / (window_constant(m) * n)) ** (1 / m)


def configurations(sweep: str, n: int):
    """Yield (m, c_spec, lam/m, x) for one size."""
    if sweep == "window":
        for m in (2, 3):
            for mu in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                f = window_lambda(n, m, mu) / m
                if f < 1:  # only tiny n violate this
                    yield m, LARGE, f, mu
    elif sweep == "cstar":
        for c in np.arange(10, 14.01, 0.5):
            yield 2, f"{c:g}", 0.0, float(c)
    else:
        for (m, c), fc in F_CRIT.items():
            for off in OFFSETS:
                f = round(fc + off, 4)
                yield m, c, f, f


def build_jobs(sweep: str, args, done: set) -> list:
    """Replicate by replicate, small n first, so that a stopped run is balanced."""
    sizes = args.n or SWEEPS[sweep]["n"]
    reps = args.reps or SWEEPS[sweep]["reps"]
    jobs = []
    for rep in range(reps):
        for n in sorted(sizes):
            for m, c, f, x in configurations(sweep, n):
                task_id = f"{sweep}|n={n}|m={m}|c={c}|x={x:g}|rep={rep}"
                if task_id in done:
                    continue
                seed = int(np.random.SeedSequence([args.seed, zlib.crc32(task_id.encode())]).generate_state(1)[0])
                jobs.append(dict(
                    task_id=task_id, rep=rep, n=n, m=m, c_spec=c, lam_frac=f, lam=f * m, a=0.0, r=0, seed=seed,
                    compute_matching=sweep != "giant", matching_max_n=10**9, matching_timeout=args.matching_timeout,
                    reduce_leaves=True, matching_method=args.matching_method, save_hist=False,
                    extra=dict(sweep=sweep, x=x),
                ))
    return jobs


# ====================================================================== report
def _se(p: float, k: int) -> float:
    """Standard error of a proportion with Laplace smoothing (never 0 for k > 0)."""
    q = (p * k + 1) / (k + 2)
    return math.sqrt(q * (1 - q) / k)


@lru_cache(maxsize=None)
def _unmatched_theory(m: int, c: float) -> float:
    from spad.local_limit import LocalLimit
    a, b = (LocalLimit(m, 0.0, c, size=s).symmetric_bound()[0] for s in (201, 401))
    return max((4 * b - a) / 3, 0.0)


@lru_cache(maxsize=None)
def _rho(m: int, lam: float, c: float) -> float:
    from spad.local_limit import spectral_radius
    return spectral_radius(m, lam, c)


def report_window(groups):
    from spad.local_limit import p0_integral
    for (n, m, c, x), rs in groups:
        lam = rs[0]["lam"]
        ok = [r for r in rs if r["matching_status"] == "ok"]
        no_iso = [r for r in ok if r["n_isolated"] == 0]
        k = len(ok)
        p_iso = sum(r["n_isolated"] == 0 for r in rs) / len(rs)
        p_pm = sum(bool(r["has_perfect_matching"]) for r in ok) / k if k else math.nan
        mean = n * p0_integral(m, lam, rs[0]["c"])  # tends to mu, but slowly (corrections of order lam)
        yield dict(
            m=m, n=n, mu=x, lam=lam, runs=len(rs), unsolved=len(rs) - k,
            mean_N0=np.mean([r["n_isolated"] for r in rs]), theory_N0=mean,
            P_no_isolated=p_iso, se_no_isolated=_se(p_iso, len(rs)), theory_no_isolated=math.exp(-mean),
            limit_no_isolated=math.exp(-x),
            P_perfect=p_pm, se_perfect=_se(p_pm, k) if k else math.nan,
            # m = 2: upper bound of the limit; m = 3: conjectured limit
            limit_perfect=math.exp(-x * (1 + 66 / 125 if m == 2 else 1)),
            P_perfect_given_no_isolated=(sum(bool(r["has_perfect_matching"]) for r in no_iso) / len(no_iso)
                                         if no_iso else math.nan),
        )


def report_cstar(groups):
    for (n, m, c, x), rs in groups:
        ok = [r for r in rs if r["matching_status"] == "ok"]
        d = np.array([r["matching_deficiency"] / n for r in ok])
        k = len(ok)
        p = sum(bool(r["has_perfect_matching"]) for r in ok) / k if k else math.nan
        yield dict(c=x, n=n, runs=len(rs), unsolved=len(rs) - k, deficiency=d.mean() if k else math.nan,
                   se=d.std(ddof=1) / k**0.5 if k > 1 else math.nan, theory=_unmatched_theory(m, x),
                   P_perfect=p, se_perfect=_se(p, k) if k else math.nan, below_c_star=x < C_STAR)


def report_giant(groups):
    for (n, m, c, x), rs in groups:
        g = np.array([r["giant_fraction"] for r in rs])
        yield dict(m=m, c=c, f=x, f_minus_fc=round(x - F_CRIT[m, c], 4), rho=_rho(m, x * m, 1e9 if c == LARGE else rs[0]["c"]), n=n, runs=len(rs),
                   giant=g.mean(), se=g.std(ddof=1) / len(g) ** 0.5 if len(g) > 1 else math.nan,
                   scaled=g.mean() * n ** (1 / 3),
                   second=np.mean([r["second_largest_component"] for r in rs]) / n ** (2 / 3))


def crossings(table):
    """Estimates of f_c: where |C1|/n^(2/3) takes the same value for two consecutive sizes.

    At a mean-field-type critical point |C1| ~ n^(2/3), so the curves for different n cross there;
    above f_c the larger size lies below. This exponent is assumed, not proved for SPAD.
    """
    out = []
    for m, c in sorted({(r["m"], r["c"]) for r in table}):
        curves = {}
        for r in table:
            if (r["m"], r["c"]) == (m, c):
                curves.setdefault(r["n"], {})[r["f"]] = r["scaled"]
        sizes = sorted(curves)
        for n1, n2 in zip(sizes, sizes[1:]):
            f = sorted(set(curves[n1]) & set(curves[n2]))
            y = [math.log(curves[n2][v] / curves[n1][v]) for v in f]
            hits = [f[i] + (f[i + 1] - f[i]) * y[i] / (y[i] - y[i + 1])
                    for i in range(len(f) - 1) if y[i] > 0 >= y[i + 1]]
            out.append((m, c, n1, n2, hits, F_CRIT[m, c]))
    return out


REPORTS = {"window": report_window, "cstar": report_cstar, "giant": report_giant}


def report(sweep: str, out: Path) -> None:
    rows = list(load_rows(out / "runs.jsonl").values())
    if not rows:
        print(f"{sweep}: no finished runs in {out}")
        return
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["n"], r["m"], r["c_spec"], r["x"]), []).append(r)
    ordered = sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], kv[0][0]))
    table = list(REPORTS[sweep](ordered))
    print(f"\n=== {sweep}: {len(rows)} runs ({out})")

    def show(v):
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)

    keys = list(table[0])
    width = [max(len(k), *(len(show(r[k])) for r in table)) for k in keys]
    print("  ".join(k.rjust(w) for k, w in zip(keys, width)))
    for r in table:
        print("  ".join(show(r[k]).rjust(w) for k, w in zip(keys, width)))
    if sweep == "giant":
        print("\nestimated threshold from the crossing of |C1|/n^(2/3) (several values = noise, none = outside the grid)")
        for m, c, n1, n2, hits, fc in crossings(table):
            print(f"  m={m} c={c:>4} n={n1}->{n2}: {', '.join(f'{h:.4f}' for h in hits) or 'none'}   predicted {fc:.4f}")
    with open(out / "report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(table)


# ====================================================================== main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", choices=[*SWEEPS, "all"])
    p.add_argument("--out", help="folder prefix (default results/thresholds, or results/thresholds_smoke)")
    p.add_argument("--n", type=_csv(int), help="comma-separated even sizes (default: per sweep)")
    p.add_argument("--reps", type=int, help="replicates per configuration (default: per sweep)")
    p.add_argument("--seed", type=int, default=2028, help="base seed (keep it when resuming)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--max-hours", type=float, default=0.0, help="total time budget (0 = no limit)")
    p.add_argument("--matching-method", choices=["augment", "networkx"], default="augment")
    p.add_argument("--matching-timeout", type=float, default=1800.0, help="seconds per matching (0 = no limit)")
    p.add_argument("--smoke", action="store_true", help="tiny sizes, 2 replicates, separate folder")
    p.add_argument("--dry-run", action="store_true", help="only count the tasks; writes nothing")
    p.add_argument("--report", action="store_true", help="only compare the finished runs with the theory")
    args = p.parse_args(argv)
    if args.smoke:
        args.n, args.reps = args.n or SMOKE["n"], args.reps or SMOKE["reps"]
    args.out = args.out or ("results/thresholds_smoke" if args.smoke else "results/thresholds")
    if any(n % 2 or n < 20 for n in args.n or []):
        p.error("--n must be even (perfect matchings) and at least 20")
    return args


def run_sweep(sweep: str, out: Path, args, hours: float) -> bool:
    """Run one sweep; returns False if the user interrupted it."""
    meta_path = out / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text())["seed"] != args.seed:
        raise SystemExit(f"{out} was started with another --seed; use the same one to resume")
    done = set(load_rows(out / "runs.jsonl"))
    jobs = build_jobs(sweep, args, done)
    by_n: dict = {}
    for j in jobs:
        by_n[j["n"]] = by_n.get(j["n"], 0) + 1
    message = f"{sweep}: {len(done)} runs done, {len(jobs)} to run, by n: {by_n}"
    if args.dry_run:
        print(message)
        return True
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out)
    log.info(message)
    if not meta_path.exists():
        import networkx
        meta_path.write_text(json.dumps(dict(
            sweep=sweep, seed=args.seed, args=vars(args), python=platform.python_version(),
            numpy=np.__version__, networkx=networkx.__version__, cpus=os.cpu_count(),
            started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))
    interrupted = False
    if jobs:
        errors, interrupted = run_jobs(jobs, len(done), out, log, args.workers, hours)
        if errors:
            log.info("%d tasks failed, see %s; they are retried on resume", errors, out / "errors.log")
    finalize(out, log)
    return not interrupted


def main(argv=None) -> int:
    args = parse_args(argv)
    sweeps = list(SWEEPS) if args.sweep == "all" else [args.sweep]
    start = time.time()
    for i, sweep in enumerate(sweeps):
        out = Path(f"{args.out}_{sweep}")
        if not args.report:
            hours = 0.0
            if args.max_hours > 0:  # split what is left evenly among the remaining sweeps
                hours = max(args.max_hours - (time.time() - start) / 3600, 1e-6) / (len(sweeps) - i)
            if not run_sweep(sweep, out, args, hours):
                return 130
        if not args.dry_run:
            report(sweep, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
