#!/usr/bin/env python3
"""Make all figures from an experiment directory produced by scripts/run_overnight.py.

Examples (from the project root)
--------------------------------
  python plotting/plot_results.py --results results/night            # -> figures/night/*.png
  python plotting/plot_results.py --results results/night --formats png,pdf --dpi 200
  python plotting/plot_results.py --results results/night --only isolated,matching
  python plotting/plot_results.py --results results/night --degree-n 10000

Figure groups (--only): isolated, giant, matching, degree, diagnostics.
One failing figure never stops the others (the error is printed and the next figure is made).
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotting.data import load_runs  # noqa: E402
from plotting.figures import GROUPS, Context  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="experiment directory (contains runs.jsonl or runs.csv)")
    p.add_argument("--out", default=None, help="output folder (default: figures/<name of the results folder>)")
    p.add_argument("--formats", default="png", help="comma-separated: png,pdf,svg")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--only", default=None, help="comma-separated figure groups: " + ",".join(GROUPS))
    p.add_argument("--degree-n", type=int, default=None, help="n used in the degree CCDF figure (default: largest)")
    args = p.parse_args()

    results = Path(args.results)
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "figures" / results.resolve().name
    out.mkdir(parents=True, exist_ok=True)

    rows = load_runs(results)
    print(f"loaded {len(rows)} runs from {results}")
    groups = args.only.split(",") if args.only else list(GROUPS)
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        print(f"unknown group(s) {unknown}; valid: {list(GROUPS)}")
        return 2

    ctx = Context(out=out, formats=tuple(f.strip() for f in args.formats.split(",")), dpi=args.dpi,
                  degree_n=args.degree_n)
    written, failed = [], []
    for g in groups:
        for fn in GROUPS[g]:
            try:
                files = fn(rows, ctx)
                written += files
                print(f"[{g}] {fn.__name__}: {len(files)} file(s)")
            except Exception:  # noqa: BLE001
                failed.append(fn.__name__)
                print(f"[{g}] {fn.__name__} FAILED:\n{traceback.format_exc()}")

    index = out / "index.md"
    with open(index, "w") as f:
        f.write(f"# Figures from `{results}` ({len(rows)} runs)\n\n")
        for path in written:
            if path.suffix == ".png":
                f.write(f"- `{path.name}`\n")
    print(f"wrote {len(written)} files to {out} (index: {index})")
    if failed:
        print("failed figures:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())