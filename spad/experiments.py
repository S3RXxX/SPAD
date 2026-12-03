"""Helpers to run many SPAD simulations and export the results.

* :func:`run_once`       one simulation -> one flat dict (parameters + metrics + run counters)
* :func:`run_replicates` several independent replicates of the same parameters
* :func:`sweep`          replicates over a list of parameter sets (optionally in parallel)
* :func:`write_csv`      save the rows

Seeds are derived from ``base_seed`` with ``numpy.random.SeedSequence`` so that every replicate is
independent and the whole sweep is reproducible. For parallel runs (``workers > 1``) use shift
objects from :mod:`spad.shifts` (not lambdas) so that parameters can be pickled.
"""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Dict, Iterable, List, Sequence

import numpy as np

from .metrics import compute_metrics
from .model import SPADModel
from .params import SPADParams

Row = Dict[str, object]


def run_once(params: SPADParams, compute_matching: bool = True, reduce_leaves: bool = True) -> Row:
    """Run one simulation and return a flat dict of parameters, metrics and run counters."""
    result = SPADModel(params).run()
    metrics = compute_metrics(result.graph, compute_matching=compute_matching, reduce_leaves=reduce_leaves)
    row: Row = {
        "n": params.n,
        "m": params.m,
        "c": params.shift,
        "c_label": params.shift_label,
        "q": params.q,
        "r": params.r,
        "lam": params.lam,
        "a": params.a,
        "seed": params.seed,
    }
    row.update(metrics.to_dict())
    row.update({f"run_{k}": v for k, v in result.stats.to_dict().items()})
    return row


def _task(args) -> Row:
    params, compute_matching, reduce_leaves, rep = args
    row = run_once(params, compute_matching, reduce_leaves)
    row["rep"] = rep
    return row


def _seeds(base_seed: int, count: int) -> List[int]:
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(base_seed).spawn(count)]


def sweep(
    param_list: Sequence[SPADParams],
    n_reps: int = 1,
    base_seed: int = 0,
    compute_matching: bool = True,
    reduce_leaves: bool = True,
    workers: int = 1,
) -> List[Row]:
    """Run ``n_reps`` independent replicates for each parameter set in ``param_list``.

    The ``seed`` stored in each ``SPADParams`` is ignored and replaced by a derived seed.
    Each returned row also has ``param_index`` (position in ``param_list``) and ``rep``.
    """
    seeds = _seeds(base_seed, len(param_list) * n_reps)
    tasks, index = [], []
    for i, p in enumerate(param_list):
        for rep in range(n_reps):
            tasks.append((replace(p, seed=seeds[i * n_reps + rep]), compute_matching, reduce_leaves, rep))
            index.append(i)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_task, tasks))
    else:
        rows = [_task(t) for t in tasks]
    for row, i in zip(rows, index):
        row["param_index"] = i
    return rows


def run_replicates(params: SPADParams, n_reps: int, base_seed: int = 0, **kwargs) -> List[Row]:
    """Independent replicates of one parameter set (see :func:`sweep` for the keyword arguments)."""
    return sweep([params], n_reps=n_reps, base_seed=base_seed, **kwargs)


def write_csv(rows: Iterable[Row], path: str) -> None:
    """Write rows (dicts) to a CSV file; the header is the union of all keys."""
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to write")
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
