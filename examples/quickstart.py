"""Minimal examples of how to use the SPAD package.

Run from the project root:   python -m examples.quickstart
(or `pip install -e .` once and run `python examples/quickstart.py`).
"""
from spad import (
    LogShift,
    SPADModel,
    SPADParams,
    compute_metrics,
    degree_distribution,
    run_replicates,
    sweep,
    write_csv,
)


def single_run() -> None:
    # n = 5000 vertices, m = 2 edges per newcomer, shift c = 1, on average 0.5 deletions per step,
    # uniform edge deletion (a = 0).
    params = SPADParams.from_lambda(n=5000, m=2, lam=0.5, c=1.0, a=0.0, seed=42)
    result = SPADModel(params).run()
    metrics = compute_metrics(result.graph)  # includes the maximum matching
    for key, value in metrics.to_dict().items():
        print(f"{key:32s} {value}")
    k, pk = degree_distribution(result.graph)
    print("first degrees and P(k):", list(zip(k[:6].tolist(), pk[:6].round(4).tolist())))
    print("run counters:", result.stats.to_dict())


def size_dependent_shift() -> None:
    # c(n) = log n, the shift depends on the final size n (constant during the run).
    params = SPADParams.from_lambda(n=5000, m=2, lam=0.5, c=LogShift(1.0), a=1.0, seed=1)
    print(compute_metrics(SPADModel(params).run().graph, compute_matching=False).to_dict())


def small_sweep(path: str = "spad_sweep.csv") -> None:
    # Sweep the expected number of deletions per step and save everything to CSV.
    grid = [SPADParams.from_lambda(n=2000, m=2, lam=lam, c=1.0) for lam in (0.0, 0.25, 0.5, 1.0)]
    rows = sweep(grid, n_reps=5, base_seed=123, workers=1)
    write_csv(rows, path)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    single_run()
    size_dependent_shift()
    small_sweep()
