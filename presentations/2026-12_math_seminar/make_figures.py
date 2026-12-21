"""Figures for the 5-10 minute presentation (reads results/, runs no simulation).

Usage (from the repository root):
    python presentations/2026-12_math_seminar/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from check_meanfield import solve_rate  # noqa: E402  (mean-field p_k, a = 0)

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
A = pd.read_csv(ROOT / "results/night04_12/runs.csv")   # c in {0,1,5,log n,2 log n}, m in {2,3}
B = pd.read_csv(ROOT / "results/night_06_12/runs.csv")  # huge shifts, m in {2,3,4,6}

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # categorical slots, fixed order
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def sem(x):
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def agg(df, by, col):
    return df.groupby(by)[col].agg(["mean", sem]).reset_index()


# 1. Isolated fraction: simulation vs mean-field p_0 ---------------------------------
def fig_isolated():
    """Log scale: p_0 > 0 for every lambda > 0, but it can be far below 1/n."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    f_grid = np.linspace(0.02, 0.95, 60)
    panels = [(axes[0], A, "0", 0.0, [2, 3], "shift $c=0$ (pure PA)"),
              (axes[1], B, "pow1", 3e4, [2, 3, 4, 6], "shift $c=n$ (much larger than any degree)")]
    for ax, D, spec, c, ms, title in panels:
        d = D.query("a == 0 and n == 30000 and c_spec == @spec and lam_frac > 0")
        for i, m in enumerate(ms):
            g = agg(d[d.m == m], "lam_frac", "frac_isolated")
            g = g[g["mean"] > 0]
            ax.plot(g.lam_frac, g["mean"], "o", ms=8, color=S[i], mec="white", mew=1.5, zorder=3)
            p0 = [solve_rate(m, f * m, c, 20_000)[0] for f in f_grid]
            ax.plot(f_grid, p0, color=S[i], lw=2, label=f"$m={m}$")
        ax.axhline(1 / 30000, color=TXT2, lw=1.2, ls=(0, (4, 3)))
        ax.text(0.97, 1.6 / 30000, "one vertex out of $n=30\\,000$", color=TXT2, fontsize=10, ha="right")
        ax.set_yscale("log")
        ax.set_ylim(1e-8, 1.5)
        ax.legend(fontsize=11, loc="lower right")
        ax.set_title(title, color=TXT, fontsize=13)
        ax.set_xlabel(r"deletion intensity $\lambda/m$")
        ax.set_xlim(0, 1.0)
    axes[0].set_ylabel("fraction of isolated vertices")
    axes[0].text(0.03, 0.06, "dots: simulation ($n=30\\,000$)\nlines: mean-field $p_0$",
                 transform=axes[0].transAxes, va="bottom", color=TXT2, fontsize=11)
    fig.savefig(OUT / "isolated_meanfield.png")
    plt.close(fig)


# 2. Degree distribution: power law -> exponential ------------------------------------
def fig_degree():
    rows = [json.loads(l) for l in open(ROOT / "results/night04_12/runs.jsonl")]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    m = 2
    for i, f in enumerate([0.0, 0.25, 0.5, 0.75]):
        hs = [r["degree_hist"] for r in rows if r["n"] == 30000 and r["m"] == m and r["c_spec"] == "0"
              and r["a"] == 0 and r["lam_frac"] == f]
        L = max(map(len, hs))
        h = np.sum([np.pad(x, (0, L - len(x))) for x in hs], axis=0).astype(float)
        ccdf = h[::-1].cumsum()[::-1] / h.sum()
        k = np.arange(L)
        sel = (k >= 1) & (ccdf > 0)
        ax.loglog(k[sel], ccdf[sel], "o", ms=4, color=S[i], alpha=0.85)
        p = solve_rate(m, f * m, 0.0, 200_000)
        P = p[::-1].cumsum()[::-1]
        kk = np.arange(1, 3000)
        ax.loglog(kk, P[kk], color=S[i], lw=2)
        lab = r"$\lambda/m=%.2g$" % f
        if f < 0.5:
            alpha, beta = m / (2 * (m - f * m)), f * m / (m - f * m)
            lab += r"  ($\gamma=%.2f$)" % (1 + 1 / (alpha - beta))
        elif f == 0.5:
            lab += "  (critical)"
        else:
            lab += "  (exponential)"
        ax.plot([], [], "o-", color=S[i], label=lab)
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlim(0.9, 1500)
    ax.set_xlabel("degree $k$")
    ax.set_ylabel(r"$P(\deg \geq k)$")
    ax.legend(fontsize=10.5, loc="lower left")
    ax.set_title("$m=2$, $c=0$, $a=0$", color=TXT, fontsize=12)
    fig.savefig(OUT / "degree_ccdf.png")
    plt.close(fig)


# 3. Mean-field phase diagram of the tail --------------------------------------------
def fig_phase():
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    c = np.linspace(0, 20, 400)
    for i, m in enumerate([2, 3, 6]):
        # boundary m(1-f)(1-2f) = f c, solve for f in (0, 1/2)
        f = np.array([min(np.roots([2 * m, -(3 * m + ci), m]).real) for ci in c])
        ax.plot(c, f, color=S[i], lw=2)
        ax.annotate(f"$m={m}$", (c[-1], f[-1]), xytext=(5, {2: -6, 3: 6}.get(m, 0)), textcoords="offset points",
                    va="center", color=TXT, fontsize=12)
    ax.fill_between(c, 0, np.array([min(np.roots([4, -(6 + ci), 2]).real) for ci in c]),
                    color=S[0], alpha=0.10, lw=0)
    ax.text(1.0, 0.08, "power-law tail\n$\\gamma = 1 + 1/(\\alpha-\\beta) > 3 + c/m$", color=TXT, fontsize=11)
    ax.text(9, 0.62, "exponential tail\n(for every fixed $\\lambda>0$ once $c$ is large)", color=TXT, fontsize=11)
    ax.set_xlabel("shift $c$")
    ax.set_ylabel(r"deletion intensity $f=\lambda/m$")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 22.5)
    ax.set_title(r"boundary: $m(1-f)(1-2f) = f\,c$", color=TXT, fontsize=12)
    fig.savefig(OUT / "tail_phase_diagram.png")
    plt.close(fig)


# 4. Giant component at mean degree 1 --------------------------------------------------
def fig_giant():
    d = A.query("m == 2 and lam_frac == 0.75 and a == 0")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    labels = {"0": "$c=0$", "1": "$c=1$", "5": "$c=5$", "log": r"$c=\log n$"}
    for i, (spec, lab) in enumerate(labels.items()):
        g = agg(d[d.c_spec == spec], "n", "giant_fraction")
        mr = d[(d.c_spec == spec) & (d.n == 30000)].molloy_reed_ratio.mean()
        ax.errorbar(g.n, g["mean"], yerr=g["sem"], fmt="o-", ms=8, color=S[i], mec="white", mew=1.5)
        ax.annotate(f"{lab}   " + r"$\langle k^2\rangle/\langle k\rangle$" + f"$={mr:.2f}$",
                    (g.n.iloc[-1], g["mean"].iloc[-1]), xytext=(8, {"5": 9, "log": -7}.get(spec, 0)),
                    textcoords="offset points", va="center", color=TXT, fontsize=11)
    ax.set_xscale("log")
    ax.set_xlim(800, 4e5)
    ax.set_xlabel("$n$")
    ax.set_ylabel("largest component / $n$")
    ax.set_title(r"$m=2$, $\lambda/m=0.75$ (so $\langle k\rangle = 1$), uniform deletion", color=TXT, fontsize=12)
    fig.savefig(OUT / "giant_mean_degree_one.png")
    plt.close(fig)


# 5. Perfect matching without deletion -------------------------------------------------
def fig_matching():
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    series = [(A, "0", "$c=0$"), (A, "1", "$c=1$"), (A, "5", "$c=5$"), (A, "log", r"$c=\log n$"),
              (A, "log2", r"$c=2\log n$"), (B, "pow0.5", r"$c=\sqrt{n}$"), (B, "pow1", "$c=n$")]
    for i, (D, spec, lab) in enumerate(series):
        d = D.query("lam_frac == 0 and m == 2 and c_spec == @spec")
        g = agg(d, "n", "has_perfect_matching")
        ax.plot(g.n, g["mean"], "o-", ms=8, color=S[i], mec="white", mew=1.5, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("$n$")
    ax.set_ylabel("P(perfect matching)")
    ax.set_ylim(-0.05, 1.05)
    ax.text(1300, 0.17, "$c=0,1,5$: never", color=TXT2, fontsize=11)
    ax.legend(fontsize=10.5, loc="center right")
    ax.set_title("$m=2$, no deletion (15–30 runs per point)", color=TXT, fontsize=12)
    fig.savefig(OUT / "matching_no_deletion.png")
    plt.close(fig)


# 5b. Where does the matching fail? unmatched vs isolated (two build steps) ------------
def fig_regions():
    D = pd.concat([A, B])
    D = D[(D.n == 30000) & (D.matching_status == "ok")]
    D = D.assign(u=D.matching_deficiency / D.n)
    small = ["1", "5", "log", "log2"]
    groups = [("c_spec not in @small and c_spec != '0'", r"large shift ($c \geq \sqrt{n}$), sweep 2"),
              ("c_spec in @small", r"small shift ($1 \leq c \leq 2 \log n$), sweep 1"),
              ("c_spec == '0'", "$c=0$ (pure PA), sweep 1")]
    colors = [S[2], S[1], S[0]]
    for step in (1, 2):
        fig, ax = plt.subplots(figsize=(7.2, 5.0))
        ax.plot([0, 1], [0, 1], color=TXT2, lw=1.2, ls=(0, (4, 3)), label="unmatched = isolated")
        for i, (q, lab) in enumerate(groups[: 1 if step == 1 else 3]):
            x = D.query(q)
            ax.plot(x.frac_isolated, x.u, "o", ms=4.5, color=colors[i], alpha=0.55, mec="none", label=lab)
        ax.annotate("close to the diagonal:\nisolated vertices + a few more", (0.45, 0.48), xytext=(0.6, 0.31),
                    fontsize=11, color=TXT, arrowprops=dict(arrowstyle="-", color=TXT2, lw=1))
        ax.annotate("perfect matchings: (0, 0)", (0.0, 0.0),
                    xytext=(0.15, 0.035), fontsize=10.5, color=TXT,
                    arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.2, shrinkB=2))
        if step == 2:
            ax.annotate("hubs block the matching\n(little deletion, small $c$)", (0.005, 0.17),
                        xytext=(0.02, 0.63), fontsize=11, color=TXT,
                        arrowprops=dict(arrowstyle="-", color=TXT2, lw=1))
            ax.annotate("one giant star ($a=-1$, $c=0$)", (0.37, 0.995), xytext=(0.02, 0.86),
                        fontsize=11, color=TXT, arrowprops=dict(arrowstyle="-", color=TXT2, lw=1))
        ax.set_xlim(-0.02, 1.0)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("fraction of isolated vertices")
        ax.set_ylabel("fraction of unmatched vertices")
        ax.legend(fontsize=9.5, loc="lower right", markerscale=2)
        ax.set_title("every run at $n=30\\,000$", color=TXT, fontsize=12)
        fig.savefig(OUT / f"unmatched_vs_isolated_{step}.png")
        plt.close(fig)


# 6. Condensation under anti-preferential deletion --------------------------------------
def fig_condensation():
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    sets = [("a == -1 and c_spec == '0'", "$a=-1$, $c=0$"), ("a == -1 and c_spec == '1'", "$a=-1$, $c=1$"),
            ("a == 0 and c_spec == '0'", "$a=0$, $c=0$"), ("a == 1 and c_spec == '0'", "$a=+1$, $c=0$")]
    d = A.query("m == 2 and lam_frac == 0.75")
    for i, (q, lab) in enumerate(sets):
        x = d.query(q)
        x = x.assign(h=x.max_degree / x.n_edges)
        g = agg(x, "n", "h")
        ax.errorbar(g.n, g["mean"], yerr=g["sem"], fmt="o-", ms=8, color=S[i], mec="white", mew=1.5)
        ax.annotate(lab, (g.n.iloc[-1], g["mean"].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TXT, fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(800, 1.5e5)
    ax.set_xlabel("$n$")
    ax.set_ylabel("max degree / number of edges")
    ax.set_title(r"$m=2$, $\lambda/m=0.75$: one hub holds most edges", color=TXT, fontsize=12)
    fig.savefig(OUT / "condensation.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_isolated, fig_degree, fig_phase, fig_giant, fig_matching, fig_regions, fig_condensation):
        f()
        print("ok", f.__name__)
