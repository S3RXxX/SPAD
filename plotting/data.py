"""Loading and aggregation of experiment results (no pandas needed).

Input: the output directory of ``scripts/run_overnight.py`` (``runs.jsonl`` preferred, because it
contains the degree histograms; ``runs.csv`` also works but then degree plots are skipped).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np

NAN = float("nan")
STRING_KEYS = {"task_id", "c_spec", "c_label", "matching_status"}
Row = Dict[str, object]


# ====================================================================== labels / ordering
def shift_sort_key(spec: str):
    """Order shift specs: constants ascending, then log*, then pow*."""
    s = str(spec).strip().lower()
    try:
        return (0, float(s), s)
    except ValueError:
        pass
    if s.startswith("log"):
        return (1, float(s[3:]) if len(s) > 3 else 1.0, s)
    if s.startswith("pow"):
        try:
            return (2, float(s[3:].split("x")[0]), s)
        except ValueError:
            return (2, 0.0, s)
    return (3, 0.0, s)


def shift_pretty(spec: str) -> str:
    s = str(spec).strip().lower()
    if s.startswith("log"):
        scale = s[3:]
        return "c = log n" if scale in ("", "1") else f"c = {scale} log n"
    if s.startswith("pow"):
        body = s[3:]
        if "x" in body:
            alpha, scale = body.split("x")
            return f"c = {scale} n^{alpha}"
        return f"c = n^{body}"
    return f"c = {s}"


def sort_values(values, key_name: str):
    return sorted(values, key=shift_sort_key) if key_name == "c_spec" else sorted(values)


def pretty(key_name: str, value) -> str:
    if key_name == "c_spec":
        return shift_pretty(value)
    if key_name == "n":
        return f"n = {int(value)}"
    if key_name == "lam_frac":
        return f"λ/m = {float(value):g}"
    if key_name == "a":
        return f"a = {float(value):g}"
    if key_name == "m":
        return f"m = {int(value)}"
    return f"{key_name} = {value}"


# ====================================================================== loading
def _convert(key: str, v: str):
    if key in STRING_KEYS:
        return v
    if v in ("", "None"):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def num(x) -> float:
    """Convert a value (possibly None / bool) to float, None -> NaN."""
    if x is None:
        return NAN
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def enrich(rows: List[Row]) -> List[Row]:
    """Add derived quantities used by the figures."""
    for r in rows:
        n = num(r.get("n"))
        r["nontrivial_components"] = num(r.get("n_components")) - num(r.get("n_isolated"))
        r["second_frac"] = num(r.get("second_largest_component")) / n
        d = r.get("matching_deficiency")
        if d is None or (isinstance(d, float) and math.isnan(d)):
            r["deficiency_frac"] = None
            r["excess_deficiency_frac"] = None  # (deficiency - isolated) / n: unmatched non-isolated vertices
        else:
            r["deficiency_frac"] = float(d) / n
            r["excess_deficiency_frac"] = (float(d) - num(r.get("n_isolated"))) / n
        pm = r.get("has_perfect_matching")
        r["perfect_matching_flag"] = None if pm is None else (1.0 if pm else 0.0)
    return rows


def load_runs(results_dir: Union[str, Path]) -> List[Row]:
    d = Path(results_dir)
    rows: Dict[str, Row] = {}
    jl, cs = d / "runs.jsonl", d / "runs.csv"
    if jl.exists():
        with open(jl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[r["task_id"]] = r
    elif cs.exists():
        with open(cs, newline="") as f:
            for rec in csv.DictReader(f):
                r = {k: _convert(k, v) for k, v in rec.items()}
                rows[r["task_id"]] = r
    else:
        raise FileNotFoundError(f"no runs.jsonl or runs.csv in {d}")
    if not rows:
        raise ValueError(f"no finished runs found in {d}")
    return enrich(list(rows.values()))


# ====================================================================== aggregation
YSpec = Union[str, Callable[[Row], Optional[float]]]


def get_y(row: Row, y: YSpec) -> float:
    return num(y(row)) if callable(y) else num(row.get(y))


def aggregate(rows: List[Row], panel_key: str, line_key: str, x_key: str, y: YSpec):
    """Group rows and average y over replicates.

    Returns {panel_value: {line_value: (xs, mean, sem, counts)}}; NaN values are ignored.
    sem is the standard error of the mean (0 when there is a single replicate).
    """
    cells: Dict[tuple, List[float]] = {}
    for r in rows:
        v = get_y(r, y)
        if math.isnan(v):
            continue
        cells.setdefault((r[panel_key], r[line_key], r[x_key]), []).append(v)
    out: Dict[object, Dict[object, tuple]] = {}
    for (p, l, x), vals in cells.items():
        out.setdefault(p, {}).setdefault(l, []).append((x, vals))
    result: Dict[object, Dict[object, tuple]] = {}
    for p, lines in out.items():
        result[p] = {}
        for l, pts in lines.items():
            pts.sort(key=lambda t: t[0])
            xs = np.array([t[0] for t in pts], dtype=float)
            mean = np.array([np.mean(t[1]) for t in pts])
            sem = np.array([np.std(t[1], ddof=1) / math.sqrt(len(t[1])) if len(t[1]) > 1 else 0.0 for t in pts])
            cnt = np.array([len(t[1]) for t in pts])
            result[p][l] = (xs, mean, sem, cnt)
    return result


def mean_degree_pk(rows: List[Row]) -> Optional[np.ndarray]:
    """Average over rows of the normalised degree histogram P(k) (rows need ``degree_hist``)."""
    hists = [(np.asarray(r["degree_hist"], dtype=float), float(r["n"])) for r in rows if r.get("degree_hist")]
    if not hists:
        return None
    width = max(len(h) for h, _ in hists)
    acc = np.zeros(width)
    for h, n in hists:
        acc[: len(h)] += h / n
    return acc / len(hists)