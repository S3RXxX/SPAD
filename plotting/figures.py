"""Figure functions. Each takes ``(rows, ctx)`` and returns the list of files it wrote.

``ctx`` is a :class:`Context` (output folder, file formats, dpi, options).
Figures are grouped by what they test:

  isolated    H1  isolated vertices vs deletion intensity and vs n
  giant       giant component, other components, Molloy-Reed heuristic
  matching    H3  perfect matching, deficiency, deficiency beyond isolated vertices
  degree      H2  degree tails (CCDF) and hub size
  diagnostics run times, matching status, sampler fallbacks
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

from .data import (  # noqa: E402
    Row,
    aggregate,
    mean_degree_pk,
    num,
    pretty,
    shift_pretty,
    shift_sort_key,
    sort_values,
)


@dataclass
class Context:
    out: Path
    formats: Sequence[str] = ("png",)
    dpi: int = 150
    degree_n: Optional[int] = None  # n used in the degree CCDF figure (default: largest available)


def _save(fig, ctx: Context, name: str) -> List[Path]:
    paths = []
    for fmt in ctx.formats:
        p = ctx.out / f"{name}.{fmt}"
        fig.savefig(p, dpi=ctx.dpi, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _colors(count: int):
    return plt.cm.viridis(np.linspace(0.0, 0.9, max(count, 1)))


def _ma_combos(rows: List[Row]):
    """Yield (m, a, rows_with_that_m_and_a)."""
    for m in sorted({r["m"] for r in rows}):
        for a in sorted({r["a"] for r in rows if r["m"] == m}):
            yield m, a, [r for r in rows if r["m"] == m and r["a"] == a]


# ====================================================================== generic grid of line plots
def line_grid(
    rows: List[Row],
    ctx: Context,
    *,
    name: str,
    title: str,
    panel_key: str,
    line_key: str,
    x_key: str,
    y,
    xlabel: str,
    ylabel: str,
    xscale: str = "linear",
    yscale: str = "linear",
    linthresh: Optional[float] = None,
    sharey: bool = False,
    ylim=None,
    hline: Optional[float] = None,
    ncols: int = 3,
) -> List[Path]:
    """One panel per value of ``panel_key``, one line per value of ``line_key``, x = ``x_key``.
    Points are means over replicates with standard-error bars."""
    agg = aggregate(rows, panel_key, line_key, x_key, y)
    if not agg:
        return []
    panels = sort_values(agg.keys(), panel_key)
    lines = sort_values({l for p in agg.values() for l in p}, line_key)
    ncols = min(ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.3 * nrows), squeeze=False, sharey=sharey)
    colors = {l: c for l, c in zip(lines, _colors(len(lines)))}
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, p in zip(axes.flat, panels):
        for l in lines:
            if l not in agg[p]:
                continue
            xs, mean, sem, _ = agg[p][l]
            ax.errorbar(xs, mean, yerr=sem, marker="o", ms=3, lw=1.2, capsize=2, color=colors[l],
                        label=pretty(line_key, l))
        if hline is not None:
            ax.axhline(hline, ls="--", lw=0.8, color="gray")
        ax.set_title(pretty(panel_key, p), fontsize=10)
        ax.set_xscale(xscale)
        if yscale == "symlog":
            ax.set_yscale("symlog", linthresh=linthresh or 1.0)
        else:
            ax.set_yscale(yscale)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.25)
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return _save(fig, ctx, name)


def _per_ma(rows, ctx, base, title_fmt, **kw) -> List[Path]:
    written: List[Path] = []
    for m, a, sub in _ma_combos(rows):
        written += line_grid(sub, ctx, name=f"{base}_m{m}_a{a:g}", title=title_fmt.format(m=m, a=a), **kw)
    return written


LAMBDA_X = dict(x_key="lam_frac", xlabel="λ / m  (expected deletions per step / m)")


# ====================================================================== isolated vertices (H1)
def fig_isolated_vs_lambda(rows, ctx):
    return _per_ma(rows, ctx, "isolated_vs_lambda", "Fraction of isolated vertices (m={m}, a={a:g})",
                   panel_key="c_spec", line_key="n", y="frac_isolated", ylabel="fraction isolated",
                   sharey=True, **LAMBDA_X)


def fig_isolated_count_vs_n(rows, ctx):
    return _per_ma(rows, ctx, "isolated_count_vs_n", "Expected number of isolated vertices (m={m}, a={a:g})",
                   panel_key="lam_frac", line_key="c_spec", x_key="n", y="n_isolated", xlabel="n",
                   ylabel="mean number of isolated vertices", xscale="log", yscale="symlog", linthresh=1.0)


# ====================================================================== giant component and components
def fig_giant_vs_lambda(rows, ctx):
    return _per_ma(rows, ctx, "giant_vs_lambda", "Largest component / n (m={m}, a={a:g})",
                   panel_key="c_spec", line_key="n", y="giant_fraction", ylabel="largest component / n",
                   sharey=True, ylim=(-0.02, 1.02), **LAMBDA_X)


def fig_second_component_vs_lambda(rows, ctx):
    return _per_ma(rows, ctx, "second_component_vs_lambda", "Second largest component / n (m={m}, a={a:g})",
                   panel_key="c_spec", line_key="n", y="second_frac", ylabel="second largest / n",
                   yscale="symlog", linthresh=1e-4, **LAMBDA_X)


def fig_nontrivial_components_vs_lambda(rows, ctx):
    return _per_ma(rows, ctx, "nontrivial_components_vs_lambda",
                   "Number of components with >= 2 vertices (m={m}, a={a:g})",
                   panel_key="c_spec", line_key="n", y="nontrivial_components",
                   ylabel="components of size >= 2", yscale="symlog", linthresh=1.0, **LAMBDA_X)


def fig_molloy_reed_vs_giant(rows, ctx):
    """Is the Molloy-Reed heuristic (<k^2>/<k> > 2) a good predictor of a giant component in SPAD?"""
    pts = [(num(r.get("molloy_reed_ratio")), num(r.get("giant_fraction")), r["c_spec"], r["a"]) for r in rows]
    pts = [p for p in pts if not (math.isnan(p[0]) or math.isnan(p[1]))]
    if not pts:
        return []
    specs = sorted({p[2] for p in pts}, key=shift_sort_key)
    avals = sorted({p[3] for p in pts})
    colors = dict(zip(specs, _colors(len(specs))))
    markers = dict(zip(avals, ["o", "s", "^", "D", "v", "P"] * 3))
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for s in specs:
        for a in avals:
            sel = [p for p in pts if p[2] == s and p[3] == a]
            if sel:
                ax.scatter([p[0] for p in sel], [p[1] for p in sel], s=14, alpha=0.5, color=colors[s],
                           marker=markers[a], label=f"{shift_pretty(s)}, a={a:g}")
    ax.axvline(2.0, ls="--", color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("<k²> / <k>   (Molloy–Reed ratio, giant component predicted above 2)")
    ax.set_ylabel("largest component / n")
    ax.set_title("Molloy–Reed heuristic vs simulated giant component")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    written = _save(fig, ctx, "molloy_reed_vs_giant")
    written += _fig_molloy_reed_by_m(rows, ctx)
    written += _fig_molloy_reed_by_deletion(rows, ctx)
    return written


def _molloy_points(rows):
    pts = [(num(r.get("molloy_reed_ratio")), num(r.get("giant_fraction")), int(r["m"]),
            float(r["a"]), float(r["lam_frac"])) for r in rows]
    return [p for p in pts if not (math.isnan(p[0]) or math.isnan(p[1]))]


def _fig_molloy_reed_by_m(rows, ctx):
    """Color by m and facet on deletion exponent; marker shape encodes deletion intensity."""
    pts = _molloy_points(rows)
    if not pts:
        return []
    m_vals = sorted({p[2] for p in pts})
    a_vals = sorted({p[3] for p in pts})
    lf_vals = sorted({p[4] for p in pts})
    colors = dict(zip(m_vals, plt.cm.tab10(np.linspace(0, 0.8, len(m_vals)))))
    marker_seq = ["o", "s", "^", "D", "v", "P", "X"]
    markers = dict(zip(lf_vals, marker_seq))
    fig, axes = plt.subplots(1, len(a_vals), figsize=(4.5 * len(a_vals), 4.3), squeeze=False,
                             sharex=True, sharey=True)
    for ax, a in zip(axes[0], a_vals):
        for m in m_vals:
            for lf in lf_vals:
                sel = [p for p in pts if p[2] == m and p[3] == a and p[4] == lf]
                if sel:
                    ax.scatter([p[0] for p in sel], [p[1] for p in sel], s=17, alpha=0.38,
                               color=colors[m], marker=markers[lf])
        ax.axvline(2.0, ls="--", color="gray", lw=0.8)
        ax.set_title(f"a = {a:g}")
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
        ax.set_xlabel("<k²> / <k> (Molloy–Reed ratio)")
    axes[0][0].set_ylabel("largest component / n")
    m_handles = [Line2D([], [], marker="o", ls="", color=colors[m], label=f"m = {m}") for m in m_vals]
    lf_handles = [Line2D([], [], marker=markers[lf], ls="", color="0.35", label=f"λ/m = {lf:g}")
                  for lf in lf_vals]
    fig.legend(handles=m_handles + lf_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=min(5, len(m_handles) + len(lf_handles)), fontsize=8)
    fig.suptitle("Molloy–Reed ratio vs giant component (color = m; marker = deletion intensity)")
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    return _save(fig, ctx, "molloy_reed_vs_giant_by_m")


def _fig_molloy_reed_by_deletion(rows, ctx):
    """Color by deletion intensity and facet on deletion exponent; marker shape encodes m."""
    pts = _molloy_points(rows)
    if not pts:
        return []
    m_vals = sorted({p[2] for p in pts})
    a_vals = sorted({p[3] for p in pts})
    lf_vals = sorted({p[4] for p in pts})
    markers = dict(zip(m_vals, ["o", "s", "^", "D", "v", "P", "X"]))
    cmap = plt.cm.viridis
    norm = plt.Normalize(min(lf_vals), max(lf_vals) if max(lf_vals) > min(lf_vals) else min(lf_vals) + 1)
    fig, axes = plt.subplots(1, len(a_vals), figsize=(4.5 * len(a_vals), 4.3), squeeze=False,
                             sharex=True, sharey=True)
    for ax, a in zip(axes[0], a_vals):
        for m in m_vals:
            sel = [p for p in pts if p[2] == m and p[3] == a]
            if sel:
                ax.scatter([p[0] for p in sel], [p[1] for p in sel],
                           c=[p[4] for p in sel], cmap=cmap, norm=norm,
                           s=19, alpha=0.48, marker=markers[m], edgecolors="none")
        ax.axvline(2.0, ls="--", color="gray", lw=0.8)
        ax.set_title(f"a = {a:g}")
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
        ax.set_xlabel("<k²> / <k> (Molloy–Reed ratio)")
    axes[0][0].set_ylabel("largest component / n")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.subplots_adjust(left=0.07, right=0.9, bottom=0.18, top=0.84, wspace=0.16)
    cbar = fig.colorbar(sm, cax=fig.add_axes([0.92, 0.22, 0.018, 0.56]))
    cbar.set_label("deletion intensity λ/m")
    m_handles = [Line2D([], [], marker=markers[m], ls="", color="0.35", label=f"m = {m}") for m in m_vals]
    fig.legend(handles=m_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=len(m_handles), fontsize=8)
    fig.suptitle("Molloy–Reed ratio vs giant component (color = deletion intensity)", y=0.96)
    return _save(fig, ctx, "molloy_reed_vs_giant_by_deletion")


# ====================================================================== matching (H3)
def fig_perfect_matching_vs_lambda(rows, ctx):
    return _per_ma(rows, ctx, "perfect_matching_vs_lambda",
                   "Fraction of runs with a perfect matching (m={m}, a={a:g}; needs even n)",
                   panel_key="c_spec", line_key="n", y="perfect_matching_flag", ylabel="P(perfect matching)",
                   sharey=True, ylim=(-0.03, 1.03), **LAMBDA_X)


def fig_deficiency_vs_lambda(rows, ctx):
    return _per_ma(rows, ctx, "deficiency_vs_lambda", "Matching deficiency / n (m={m}, a={a:g})",
                   panel_key="c_spec", line_key="n", y="deficiency_frac",
                   ylabel="(n − 2·|M|) / n  (unmatched fraction)", sharey=True, **LAMBDA_X)


def fig_excess_deficiency_vs_lambda(rows, ctx):
    """Unmatched vertices that are NOT isolated: a structural obstruction beyond isolated vertices."""
    return _per_ma(rows, ctx, "excess_deficiency_vs_lambda",
                   "Unmatched non-isolated vertices / n (m={m}, a={a:g})",
                   panel_key="c_spec", line_key="n", y="excess_deficiency_frac",
                   ylabel="(deficiency − #isolated) / n", sharey=True, **LAMBDA_X)


def fig_deficiency_vs_isolated(rows, ctx):
    """Deficiency is always >= #isolated; distance from the diagonal = obstruction beyond isolated vertices."""
    pts = [(num(r.get("frac_isolated")), num(r.get("deficiency_frac")), r["c_spec"]) for r in rows]
    pts = [p for p in pts if not (math.isnan(p[0]) or math.isnan(p[1]))]
    if not pts:
        return []
    specs = sorted({p[2] for p in pts}, key=shift_sort_key)
    colors = dict(zip(specs, _colors(len(specs))))
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for s in specs:
        sel = [p for p in pts if p[2] == s]
        ax.scatter([p[0] for p in sel], [p[1] for p in sel], s=14, alpha=0.5, color=colors[s], label=shift_pretty(s))
    top = max(max(p[0] for p in pts), max(p[1] for p in pts)) * 1.05
    ax.plot([0, top], [0, top], ls="--", color="gray", lw=0.8, label="deficiency = isolated")
    ax.set_xlabel("fraction of isolated vertices")
    ax.set_ylabel("matching deficiency / n")
    ax.set_title("Is the matching bottlenecked by isolated vertices?")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, ctx, "deficiency_vs_isolated")


# ====================================================================== degree distribution (H2)
def fig_degree_ccdf(rows, ctx):
    """CCDF P(K >= k) of the degree (k >= 1), averaged over replicates, for the chosen n."""
    rows_h = [r for r in rows if r.get("degree_hist")]
    if not rows_h:
        print("  [degree_ccdf] skipped: no degree histograms (use runs.jsonl, not runs.csv)")
        return []
    ns = sorted({r["n"] for r in rows_h})
    n_sel = ctx.degree_n if ctx.degree_n in ns else ns[-1]
    written: List[Path] = []
    for m in sorted({r["m"] for r in rows_h}):
        sub = [r for r in rows_h if r["m"] == m and r["n"] == n_sel]
        a_vals = sorted({r["a"] for r in sub})
        c_vals = sort_values({r["c_spec"] for r in sub}, "c_spec")
        lam_vals = sorted({r["lam_frac"] for r in sub})
        if not sub:
            continue
        fig, axes = plt.subplots(len(a_vals), len(c_vals), figsize=(3.3 * len(c_vals), 2.9 * len(a_vals)),
                                 squeeze=False, sharex=True, sharey=True)
        colors = dict(zip(lam_vals, _colors(len(lam_vals))))
        for i, a in enumerate(a_vals):
            for j, c in enumerate(c_vals):
                ax = axes[i][j]
                for lf in lam_vals:
                    pk = mean_degree_pk([r for r in sub if r["a"] == a and r["c_spec"] == c and r["lam_frac"] == lf])
                    if pk is None:
                        continue
                    ccdf = np.cumsum(pk[::-1])[::-1]
                    k = np.arange(len(pk))
                    keep = (k >= 1) & (ccdf > 0)
                    ax.plot(k[keep], ccdf[keep], lw=1.2, color=colors[lf], label=f"λ/m = {lf:g}")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.xaxis.set_minor_formatter(NullFormatter())  # avoid crowded minor tick labels
                ax.grid(alpha=0.25)
                if i == 0:
                    ax.set_title(shift_pretty(c), fontsize=10)
                if j == 0:
                    ax.set_ylabel(f"a = {a:g}\nP(K ≥ k)")
                if i == len(a_vals) - 1:
                    ax.set_xlabel("degree k")
        axes[0][0].legend(fontsize=6)
        fig.suptitle(f"Degree CCDF (m={m}, n={n_sel}); rows = deletion exponent a, curves = deletion intensity",
                     fontsize=11)
        fig.tight_layout()
        written += _save(fig, ctx, f"degree_ccdf_m{m}_n{n_sel}")
    return written


def fig_max_degree_vs_n(rows, ctx):
    return _per_ma(rows, ctx, "max_degree_vs_n", "Maximum degree (m={m}, a={a:g})",
                   panel_key="lam_frac", line_key="c_spec", x_key="n", y="max_degree", xlabel="n",
                   ylabel="mean maximum degree", xscale="log", yscale="log")


# ====================================================================== diagnostics
def fig_diagnostics(rows, ctx):
    ns = sorted({r["n"] for r in rows})

    def by_n(field, cond=lambda r: True):
        return [[num(r.get(field)) for r in rows if r["n"] == n and cond(r)] for n in ns]

    def stat(vals, fn):
        vals = [v for v in vals if not math.isnan(v)]
        return fn(vals) if vals else float("nan")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    ax = axes[0][0]
    ts = by_n("t_sim")
    ax.plot(ns, [stat(v, np.median) for v in ts], "o-", label="median")
    ax.plot(ns, [stat(v, np.max) for v in ts], "s--", label="max")
    ax.set(xscale="log", yscale="log", xlabel="n", ylabel="seconds", title="Simulation time per run")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0][1]
    tm = by_n("t_matching", lambda r: r.get("matching_status") == "ok")
    ax.plot(ns, [stat(v, np.median) for v in tm], "o-", label="median")
    ax.plot(ns, [stat(v, np.max) for v in tm], "s--", label="max")
    ax.set(xscale="log", yscale="log", xlabel="n", ylabel="seconds", title="Matching time (completed matchings)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1][0]
    statuses = ["ok", "timeout", "skipped"]
    bottoms = np.zeros(len(ns))
    for s, col in zip(statuses, ["tab:green", "tab:red", "tab:gray"]):
        counts = np.array([sum(1 for r in rows if r["n"] == n and r.get("matching_status") == s) for n in ns])
        ax.bar(range(len(ns)), counts, bottom=bottoms, color=col, label=s)
        bottoms += counts
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns])
    ax.set(xlabel="n", ylabel="runs", title="Matching status")
    ax.legend(fontsize=8)

    ax = axes[1][1]
    ax.plot(ns, [stat(v, np.mean) for v in by_n("run_attachment_fallbacks")], "o-", label="attachment fallbacks")
    ax.plot(ns, [stat(v, np.mean) for v in by_n("run_deletion_fallbacks")], "s--", label="deletion fallbacks")
    ax.set(xscale="log", xlabel="n", ylabel="mean count per run",
           title="Exact-sampler fallbacks (should be small)")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(f"Run diagnostics ({len(rows)} runs)", fontsize=12)
    fig.tight_layout()
    return _save(fig, ctx, "diagnostics")


# ====================================================================== registry
GROUPS: Dict[str, List[Callable]] = {
    "isolated": [fig_isolated_vs_lambda, fig_isolated_count_vs_n],
    "giant": [fig_giant_vs_lambda, fig_second_component_vs_lambda, fig_nontrivial_components_vs_lambda,
              fig_molloy_reed_vs_giant],
    "matching": [fig_perfect_matching_vs_lambda, fig_deficiency_vs_lambda, fig_excess_deficiency_vs_lambda,
                 fig_deficiency_vs_isolated],
    "degree": [fig_degree_ccdf, fig_max_degree_vs_n],
    "diagnostics": [fig_diagnostics],
}
