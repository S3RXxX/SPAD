#!/usr/bin/env python3
"""Large, resumable SPAD experiment (meant to run unattended, e.g. overnight).

What it does
------------
For every configuration (n, m, shift c, deletion intensity lambda/m, deletion exponent a) and every
replicate it simulates SPAD, computes all graph metrics (degrees, isolated vertices, components,
Molloy-Reed ratio, ...) and the maximum matching / perfect-matching test, and appends ONE JSON line
per finished run to ``<out>/runs.jsonl`` (so nothing is lost if the machine stops).

Safety features
---------------
* Resume: re-run the same command and finished tasks are skipped (task ids encode the configuration;
  seeds are derived from --seed and the task id, so keep the same --seed).
* Time budget: --max-hours stops submitting new tasks and drains the running ones.
* Matching limits: --matching-max-n skips the matching for huge graphs; --matching-timeout aborts a
  single matching after that many seconds (Linux/macOS, uses SIGALRM) and marks it "timeout".
* Errors in one task never stop the run; they go to ``errors.log`` and the task is retried on resume.
* Ctrl-C stops cleanly (running tasks finish; everything finished is already on disk).
* At the end (or with --summarize-only) it writes ``runs.csv`` and ``summary.csv`` (mean/std per
  configuration over replicates).

Examples (from the project root)
--------------------------------
  python scripts/run_overnight.py --preset smoke --out results/smoke          # quick check
  python scripts/run_overnight.py --preset night --out results/night --dry-run  # only count tasks
  nohup python scripts/run_overnight.py --preset night --out results/night \\
        --workers 8 --max-hours 9 > night.out 2>&1 &
  python scripts/run_overnight.py --out results/night --summarize-only        # rebuild CSVs

Shift specs for --c: a number ("0", "1.5"), "log" / "log2" (= 1*log n / 2*log n),
"pow0.5" (= n^0.5) or "pow0.5x2" (= 2*n^0.5). Also: "nlog" (= n log n),
"n2log" (= n^2 log n), and "n/log" (= n/log n).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import signal
import sys
import time
import traceback
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spad import (  # noqa: E402
    ConstantShift,
    LogShift,
    PowerLogShift,
    PowerShift,
    SPADModel,
    SPADParams,
    compute_metrics,
    maximum_matching,
    write_csv,
)

# ====================================================================== presets
PRESETS = {
    # a few minutes: check that everything works before the long run
    "smoke": dict(n=[500, 1000], m=[2], c=["0", "1", "log"], lam_fracs=[0.0, 0.5], a=[0.0, 1.0], reps=2),
    # the big one. Total runs = |n| * |m| * |c| * |lam_fracs| * |a| * reps
    "night": dict(
        n=[1000, 3000, 10000, 30000],
        m=[2, 3],
        c=["0", "1", "5", "log", "log2"],
        lam_fracs=[0.0, 0.1, 0.25, 0.5, 0.75, 0.9],
        a=[-1.0, 0.0, 1.0],
        reps=10,
    ),
}

NUMERIC_SUMMARY_FIELDS = [
    "n_edges", "mean_degree", "max_degree", "min_degree", "second_moment", "molloy_reed_ratio",
    "n_isolated", "frac_isolated", "n_leaves", "n_components", "largest_component",
    "second_largest_component", "smallest_component", "smallest_nontrivial_component", "giant_fraction",
    "matching_size", "matching_deficiency", "matching_kernel_vertices", "matching_leaf_matched",
    "run_edges_deleted", "run_attachment_fallbacks", "run_deletion_fallbacks",
    "t_sim", "t_metrics", "t_matching",
]
GROUP_KEYS = ["n", "m", "c_spec", "lam_frac", "a", "r"]


# ====================================================================== parsing helpers
def parse_shift(spec: str):
    s = spec.strip().lower()
    if s == "nlog":
        return PowerLogShift(1.0, 1.0)
    if s == "n2log":
        return PowerLogShift(2.0, 1.0)
    if s == "n/log":
        return PowerLogShift(1.0, -1.0)
    if s.startswith("log"):
        return LogShift(float(s[3:]) if len(s) > 3 else 1.0)
    if s.startswith("pow"):
        body = s[3:]
        if "x" in body:
            alpha, scale = body.split("x")
            return PowerShift(float(alpha), float(scale))
        return PowerShift(float(body))
    return ConstantShift(float(s))


def _csv(cast):
    return lambda text: [cast(x) for x in text.split(",") if x.strip() != ""]


# ====================================================================== worker (runs in a subprocess)
class _Timeout(BaseException):  # BaseException so that library code cannot swallow it
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def _init_worker():
    """Workers ignore Ctrl-C: the main process handles it and lets running tasks finish."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_task(job: dict) -> dict:
    """Simulate one SPAD graph, compute metrics + matching. Never raises: errors are returned."""
    try:
        t0 = time.perf_counter()
        c = parse_shift(job["c_spec"])
        if job["r"] > 0:
            params = SPADParams(
                n=job["n"], m=job["m"], c=c, q=job["lam"] / job["r"], r=job["r"], a=job["a"], seed=job["seed"]
            )
        else:
            params = SPADParams.from_lambda(
                n=job["n"], m=job["m"], lam=job["lam"], c=c, a=job["a"], seed=job["seed"]
            )
        result = SPADModel(params).run()
        t_sim = time.perf_counter() - t0

        t1 = time.perf_counter()
        met = compute_metrics(result.graph, compute_matching=False)
        t_metrics = time.perf_counter() - t1

        row = {
            "task_id": job["task_id"], "rep": job["rep"], "n": params.n, "m": params.m,
            "c_spec": job["c_spec"], "c": params.shift, "lam_frac": job["lam_frac"], "lam": params.lam,
            "q": params.q, "r": params.r, "a": params.a, "seed": params.seed,
        }
        row.update(job.get("extra", {}))  # e.g. labels of scripts/run_thresholds.py
        row.update(met.to_dict())
        row.update({f"run_{k}": v for k, v in result.stats.to_dict().items()})
        row.update(
            matching_size=None, matching_deficiency=None, has_perfect_matching=None,
            matching_kernel_vertices=None, matching_leaf_matched=None, matching_status="skipped",
            t_sim=t_sim, t_metrics=t_metrics, t_matching=None,
        )

        if job["compute_matching"] and params.n <= job["matching_max_n"]:
            t2 = time.perf_counter()
            use_alarm = job["matching_timeout"] > 0 and hasattr(signal, "SIGALRM")
            try:
                if use_alarm:
                    signal.signal(signal.SIGALRM, _on_alarm)
                    signal.setitimer(signal.ITIMER_REAL, job["matching_timeout"])
                res = maximum_matching(result.graph, reduce_leaves=job["reduce_leaves"],
                                       method=job.get("matching_method", "networkx"))
                row.update(
                    matching_size=res.size,
                    matching_deficiency=params.n - 2 * res.size,
                    has_perfect_matching=(params.n - 2 * res.size) == 0,
                    matching_kernel_vertices=res.kernel_vertices,
                    matching_leaf_matched=res.n_leaf_matched,
                    matching_status="ok",
                )
            except _Timeout:
                row["matching_status"] = "timeout"
            finally:
                if use_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            row["t_matching"] = time.perf_counter() - t2

        if job["save_hist"]:
            row["degree_hist"] = result.graph.degree_histogram().tolist()
        return row
    except Exception:  # noqa: BLE001
        return {"task_id": job["task_id"], "error": traceback.format_exc()}


# ====================================================================== task generation / io
def build_jobs(args, done_ids: set):
    """Yield jobs ordered rep-by-rep (so every configuration gets replicates early), small n first."""
    cfgs = [
        (n, m, c_spec, lf, a)
        for n in args.n for m in args.m for c_spec in args.c for lf in args.lam_fracs for a in args.a
    ]
    cfgs.sort(key=lambda t: (t[0], t[1], t[2], t[4], t[3]))
    jobs = []
    for rep in range(args.reps):
        for n, m, c_spec, lf, a in cfgs:
            lam = lf * m
            task_id = f"n={n}|m={m}|c={c_spec}|lf={lf:g}|a={a:g}|r={args.r}|rep={rep}"
            if task_id in done_ids:
                continue
            seed = int(np.random.SeedSequence([args.seed, zlib.crc32(task_id.encode())]).generate_state(1)[0])
            jobs.append(dict(
                task_id=task_id, rep=rep, n=n, m=m, c_spec=c_spec, lam_frac=lf, lam=lam, a=a, r=args.r,
                seed=seed, compute_matching=not args.no_matching, matching_max_n=args.matching_max_n,
                matching_timeout=args.matching_timeout, reduce_leaves=not args.no_leaf_reduction,
                save_hist=not args.no_hist,
            ))
    return jobs, len(cfgs)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def load_rows(path: Path) -> dict:
    """Return {task_id: row}; tolerates a truncated last line."""
    rows = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[r["task_id"]] = r
    return rows


def _num(x) -> float:
    return float("nan") if x is None else float(x)


def summarize(rows: list) -> list:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in GROUP_KEYS), []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[4], k[3])):
        rs = groups[key]
        d = dict(zip(GROUP_KEYS, key))
        d.update(reps=len(rs), lam=rs[0]["lam"], q=rs[0]["q"], r_eff=rs[0]["r"])
        for f in NUMERIC_SUMMARY_FIELDS:
            v = np.array([_num(r.get(f)) for r in rs])
            ok = ~np.isnan(v)
            d[f + "_mean"] = float(v[ok].mean()) if ok.any() else float("nan")
            d[f + "_std"] = float(v[ok].std(ddof=1)) if ok.sum() > 1 else float("nan")
        pm = [r["has_perfect_matching"] for r in rs if r.get("has_perfect_matching") is not None]
        d["frac_perfect_matching"] = (sum(bool(x) for x in pm) / len(pm)) if pm else float("nan")
        d["n_with_matching"] = len(pm)
        d["n_matching_timeouts"] = sum(1 for r in rs if r.get("matching_status") == "timeout")
        out.append(d)
    return out


def finalize(out: Path, log: logging.Logger) -> None:
    rows = list(load_rows(out / "runs.jsonl").values())
    if not rows:
        log.warning("no finished runs yet; nothing to summarise")
        return
    flat = [{k: v for k, v in r.items() if k != "degree_hist"} for r in rows]
    write_csv(flat, str(out / "runs.csv"))
    write_csv(summarize(rows), str(out / "summary.csv"))
    log.info("wrote %s (%d runs) and %s", out / "runs.csv", len(rows), out / "summary.csv")


# ====================================================================== execution
def run_jobs(jobs: list, n_done: int, out: Path, log: logging.Logger, workers: int, max_hours: float = 0.0):
    """Run ``jobs`` in parallel, appending rows to ``out/runs.jsonl``. Returns (errors, interrupted)."""
    start = time.time()
    completed = errors = 0
    interrupted = False
    last_report = start
    in_flight: dict = {}
    pending = iter(jobs)
    stop_submitting = False
    max_in_flight = max(2, 2 * workers)
    err_file = open(out / "errors.log", "a")
    runs_file = open(out / "runs.jsonl", "a")

    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
    try:
        while True:
            while len(in_flight) < max_in_flight and not stop_submitting:
                if max_hours > 0 and (time.time() - start) > max_hours * 3600:
                    log.info("time budget (%.2f h) reached: no new tasks, waiting for %d running",
                             max_hours, len(in_flight))
                    stop_submitting = True
                    break
                job = next(pending, None)
                if job is None:
                    stop_submitting = True
                    break
                in_flight[ex.submit(run_task, job)] = job
            if not in_flight:
                break
            finished, _ = wait(list(in_flight), timeout=30, return_when=FIRST_COMPLETED)
            for fut in finished:
                job = in_flight.pop(fut)
                try:
                    row = fut.result()
                except Exception:  # noqa: BLE001 (e.g. a worker process died)
                    row = {"task_id": job["task_id"], "error": traceback.format_exc()}
                if "error" in row:
                    errors += 1
                    err_file.write(f"=== {row['task_id']}\n{row['error']}\n")
                    err_file.flush()
                else:
                    runs_file.write(json.dumps(row, default=_json_default) + "\n")
                    runs_file.flush()
                    completed += 1
            if time.time() - last_report >= 60:
                last_report = time.time()
                elapsed = last_report - start
                left = len(jobs) - completed - errors
                eta = (elapsed / completed * left / 3600) if completed else float("nan")
                log.info("done %d/%d (+%d previously) | errors %d | elapsed %.2f h | ETA %.2f h",
                         completed, len(jobs), n_done, errors, elapsed / 3600, eta)
    except KeyboardInterrupt:
        interrupted = True
        log.info("interrupted: cancelling queued tasks, waiting for running ones (Ctrl-C again to force)")
        ex.shutdown(wait=True, cancel_futures=True)
    else:
        ex.shutdown(wait=True)
    finally:
        runs_file.close()
        err_file.close()

    log.info("finished: %d runs written, %d errors, %.2f h", completed, errors, (time.time() - start) / 3600)
    return errors, interrupted


# ====================================================================== main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/night", help="output directory (re-use it to resume)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="night")
    p.add_argument("--n", type=_csv(int), help="comma-separated final sizes (overrides preset)")
    p.add_argument("--m", type=_csv(int), help="comma-separated values of m")
    p.add_argument("--c", type=_csv(str), help="comma-separated shifts: numbers, log*, pow*, nlog, n2log, n/log")
    p.add_argument("--lam-fracs", type=_csv(float), help="comma-separated lambda/m values in [0,1)")
    p.add_argument("--a", type=_csv(float), help="comma-separated deletion exponents")
    p.add_argument("--reps", type=int, help="replicates per configuration")
    p.add_argument("--r", type=int, default=0, help="max deletions per step (0 = smallest valid r for each lambda)")
    p.add_argument("--seed", type=int, default=2026, help="base seed (keep it when resuming)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--max-hours", type=float, default=0.0, help="stop submitting new tasks after this time (0 = no limit)")
    p.add_argument("--no-matching", action="store_true", help="skip matchings entirely")
    p.add_argument("--matching-max-n", type=int, default=100_000, help="skip the matching when n is larger")
    p.add_argument("--matching-timeout", type=float, default=900.0, help="seconds per matching (0 = no limit)")
    p.add_argument("--no-leaf-reduction", action="store_true", help="disable the exact leaf reduction (slower)")
    p.add_argument("--no-hist", action="store_true", help="do not store the degree histogram of each run")
    p.add_argument("--dry-run", action="store_true", help="only print how many tasks would run")
    p.add_argument("--summarize-only", action="store_true", help="only rebuild runs.csv and summary.csv")
    args = p.parse_args()
    preset = PRESETS[args.preset]
    for key in ("n", "m", "c", "lam_fracs", "a", "reps"):
        if getattr(args, key) is None:
            setattr(args, key, preset[key])
    return args


def setup_logging(out: Path) -> logging.Logger:
    log = logging.getLogger("overnight")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out / "progress.log")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out)

    bad = [lf for lf in args.lam_fracs if not (0.0 <= lf < 1.0)]
    if bad:
        log.error("--lam-fracs must be in [0, 1) (lambda = frac * m must be < m); got %s", bad)
        return 2
    if args.r > 0 and any(lf * mm > args.r for lf in args.lam_fracs for mm in args.m):
        log.error("--r %d is too small: need r >= lambda = frac * m for every configuration", args.r)
        return 2
    for spec in args.c:
        parse_shift(spec)  # fail early on a malformed shift spec

    if args.summarize_only:
        finalize(out, log)
        return 0

    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("seed") != args.seed:
            log.error("this directory was started with --seed %s but you passed %s; use the same seed to resume",
                      old.get("seed"), args.seed)
            return 2
    else:
        import networkx
        meta_path.write_text(json.dumps(dict(
            seed=args.seed, args={k: v for k, v in vars(args).items()},
            python=platform.python_version(), numpy=np.__version__, networkx=networkx.__version__,
            cpus=os.cpu_count(), started=time.strftime("%Y-%m-%d %H:%M:%S"),
        ), indent=2, default=str))

    runs_path = out / "runs.jsonl"
    done = set(load_rows(runs_path))
    jobs, n_cfg = build_jobs(args, done)
    total = len(jobs) + len(done)
    log.info("configurations: %d | replicates: %d | total tasks: %d | already done: %d | to run: %d",
             n_cfg, args.reps, total, len(done), len(jobs))
    if args.dry_run or not jobs:
        by_n: dict = {}
        for j in jobs:
            by_n[j["n"]] = by_n.get(j["n"], 0) + 1
        log.info("tasks left by n: %s", dict(sorted(by_n.items())))
        if not jobs:
            finalize(out, log)
        return 0

    errors, _ = run_jobs(jobs, len(done), out, log, args.workers, args.max_hours)
    finalize(out, log)
    if errors:
        log.info("some tasks failed; see %s (they are retried if you re-run the same command)", out / "errors.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
