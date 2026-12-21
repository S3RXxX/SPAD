"""Tests of the exact augmenting-path matching and of scripts/run_thresholds.py (tiny sizes only)."""
import csv
import math
import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_thresholds as rt  # noqa: E402

from spad import SPADModel, SPADParams, maximum_matching  # noqa: E402
from spad.matching import augmenting_matching  # noqa: E402


def _check(G):
    """Valid matching + Tutte-Berge certificate + same size as networkx."""
    adj = {v: set(G[v]) for v in G}
    mate, barrier = augmenting_matching(adj)
    assert all(mate[u] == v and G.has_edge(u, v) for v, u in mate.items())
    unmatched = len(adj) - len(mate)
    odd = sum(len(c) % 2 for c in nx.connected_components(G.subgraph(set(G) - barrier)))
    assert odd - len(barrier) == unmatched
    return len(mate) // 2


def test_augmenting_matching_on_random_graphs():
    for seed in range(400):
        n = 4 + seed % 22
        G = nx.gnp_random_graph(n, (1.0 + seed % 4) / n, seed=seed)
        assert _check(G) == len(nx.max_weight_matching(G, maxcardinality=True))
    for seed in range(40):  # odd cycles and nested blossoms
        G = nx.random_regular_graph(3, 30, seed=seed)
        G.remove_nodes_from(range(seed % 7))
        assert _check(G) == len(nx.max_weight_matching(G, maxcardinality=True))


@pytest.mark.parametrize("m,lam,c", [(2, 0.0, 0.0), (2, 0.0, 12.0), (3, 0.0, 0.0), (3, 0.6, 1e6), (2, 0.1, 1e6)])
def test_augmenting_matching_on_spad(m, lam, c):
    for seed in range(3):
        g = SPADModel(SPADParams.from_lambda(n=300, m=m, lam=lam, c=c, seed=seed)).run().graph
        size = _check(nx.Graph([(u, v) for u, nb in enumerate(g.adj) for v in nb]))
        for leaves in (True, False):
            assert maximum_matching(g, reduce_leaves=leaves, method="augment").size == size
        assert maximum_matching(g).size == size


def test_augmenting_matching_certificate_on_larger_graphs():
    for c in (0.0, 12.0):  # near c* many searches are long
        g = SPADModel(SPADParams(n=4000, m=2, c=c, seed=5)).run().graph
        _check(nx.Graph([(u, v) for u, nb in enumerate(g.adj) for v in nb]))


def test_long_path_and_unknown_method():
    assert _check(nx.path_graph(5001)) == 2500
    g = SPADModel(SPADParams(n=20, m=2, seed=1)).run().graph
    with pytest.raises(ValueError):
        maximum_matching(g, method="other")


def test_predicted_thresholds_are_up_to_date():
    from spad.local_limit import critical_beta_uniform, critical_fraction
    for (m, c), f in rt.F_CRIT.items():
        be = critical_beta_uniform(m) if c == rt.LARGE else None
        want = be / (1 + be) if be else critical_fraction(m, float(c))
        assert f == pytest.approx(want, abs=6e-5)


def test_window_scaling_gives_requested_mean():
    from spad.local_limit import p0_integral
    for m in (2, 3):
        n = 10**12
        assert n * p0_integral(m, rt.window_lambda(n, m, 1.5), 1e9) == pytest.approx(1.5, rel=1e-2)


def test_configurations_are_valid_and_unique():
    for sweep, spec in rt.SWEEPS.items():
        args = rt.parse_args([sweep, "--reps", "1"])
        jobs = rt.build_jobs(sweep, args, set())
        assert len({j["task_id"] for j in jobs}) == len(jobs)
        assert len({j["seed"] for j in jobs}) == len(jobs)
        assert all(0 <= j["lam_frac"] < 1 and j["n"] % 2 == 0 for j in jobs)
        assert {j["n"] for j in jobs} == set(spec["n"])


def test_crossing_estimate():
    table = [dict(m=2, c="1", n=n, f=f, scaled=math.exp(-(f - 0.80) * n ** (1 / 3)))
             for n in (1000, 8000) for f in (0.76, 0.79, 0.82, 0.85)]
    (_, _, _, _, hits, _), = rt.crossings(table)
    assert hits == [pytest.approx(0.80)]


def test_end_to_end_resume_and_report(tmp_path, capsys):
    base = ["all", "--n", "60,80", "--workers", "2", "--out", str(tmp_path / "t")]
    assert rt.main(base + ["--reps", "1", "--dry-run"]) == 0
    assert not list(tmp_path.iterdir())  # a dry run writes nothing
    assert rt.main(base + ["--reps", "1"]) == 0
    count = {s: len(rt.load_rows(tmp_path / f"t_{s}" / "runs.jsonl")) for s in rt.SWEEPS}
    assert count["cstar"] == 18 and count["giant"] == 108 and count["window"] > 0
    assert rt.main(base + ["--reps", "2"]) == 0  # only the second replicate is new
    for s in rt.SWEEPS:
        rows = list(rt.load_rows(tmp_path / f"t_{s}" / "runs.jsonl").values())
        assert len(rows) == 2 * count[s] and (tmp_path / f"t_{s}" / "errors.log").read_text() == ""
        assert all(r["matching_status"] == ("skipped" if s == "giant" else "ok") for r in rows)
        with open(tmp_path / f"t_{s}" / "report.csv", newline="") as fh:
            assert sum(int(r["runs"]) for r in csv.DictReader(fh)) == len(rows)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        rt.main(base + ["--seed", "1"])
