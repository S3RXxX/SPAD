"""Tests for the SPAD implementation. Run with:  pytest -q"""
import math
import random

import networkx as nx
import numpy as np
import pytest

from spad import (
    DegreeSumDeletion,
    DynamicGraph,
    LogShift,
    ShiftedPreferentialAttachment,
    SPADModel,
    SPADParams,
    compute_metrics,
    has_perfect_matching,
    maximum_matching,
    run_replicates,
    sweep,
)
from spad.metrics import component_sizes, degree_distribution


# ---------------------------------------------------------------- DynamicGraph
def test_graph_random_operations_stay_consistent():
    rng = random.Random(0)
    g = DynamicGraph.from_edges(30, [])
    for _ in range(3000):
        u, v = rng.randrange(30), rng.randrange(30)
        if rng.random() < 0.6:
            g.add_edge(u, v)
        else:
            g.remove_edge(u, v)
    g.check_consistency()


def test_graph_rejects_loops_and_duplicates():
    g = DynamicGraph.from_edges(3, [(0, 1)])
    assert not g.add_edge(0, 0)
    assert not g.add_edge(1, 0)
    assert not g.remove_edge(1, 2)
    assert g.n_edges == 1


def test_graph_max_degree_and_isolated_tracking():
    g = DynamicGraph.from_edges(5, [(0, 1), (0, 2), (0, 3)])
    assert g.max_degree == 3 and g.n_isolated == 1
    g.remove_edge(0, 1)
    assert g.max_degree == 2 and g.n_isolated == 2
    g.remove_edge(0, 2)
    g.remove_edge(0, 3)
    assert g.max_degree == 0 and g.n_isolated == 5


# ---------------------------------------------------------------- params
def test_params_validation():
    with pytest.raises(ValueError):
        SPADParams(n=10, m=0)
    with pytest.raises(ValueError):
        SPADParams(n=10, m=2, q=0.9, r=3)  # lambda = 2.7 >= m
    with pytest.raises(ValueError):
        SPADParams(n=10, m=2, c=-1.0)
    p = SPADParams.from_lambda(n=100, m=3, lam=1.5)
    assert math.isclose(p.lam, 1.5) and p.q <= 1


def test_shift_function_is_evaluated_at_final_size():
    p = SPADParams(n=1000, m=2, c=LogShift(2.0))
    assert math.isclose(p.shift, 2.0 * math.log(1000))


# ---------------------------------------------------------------- kernels (statistical, exact)
def _chi_ok(counts, probs, n_samples, z=4.5):
    for k, p in probs.items():
        sigma = math.sqrt(p * (1 - p) / n_samples)
        assert abs(counts.get(k, 0) / n_samples - p) < z * sigma + 1e-9, (k, counts.get(k, 0) / n_samples, p)


def test_attachment_kernel_matches_shifted_preferential_probabilities_for_m1():
    # degrees: 0:3, 1:2, 2:1, 3:1, 4:1, 5:0 (isolated)
    g = DynamicGraph.from_edges(6, [(0, 1), (0, 2), (0, 3), (1, 4)])
    c = 0.7
    deg = g.degrees()
    probs = {u: (deg[u] + c) / (deg.sum() + c * 6) for u in range(6)}
    kernel = ShiftedPreferentialAttachment(c)
    rng, np_rng = random.Random(1), np.random.default_rng(1)
    N = 40000
    counts = {}
    for _ in range(N):
        (u,) = kernel.sample_targets(g, 1, rng, np_rng)
        counts[u] = counts.get(u, 0) + 1
    _chi_ok(counts, probs, N)
    assert kernel.n_fallbacks == 0


def test_attachment_returns_distinct_targets_and_exact_fallback_works():
    g = DynamicGraph.from_edges(6, [(0, 1), (0, 2), (0, 3), (1, 4)])
    rng, np_rng = random.Random(2), np.random.default_rng(2)
    for c in (0.0, 0.5, 100.0):
        kernel = ShiftedPreferentialAttachment(c)
        for _ in range(500):
            t = kernel.sample_targets(g, 3, rng, np_rng)
            assert len(set(t)) == 3 and all(0 <= x < 6 for x in t)
    # c = 0 and only 3 vertices with positive degree... ask for 5 targets -> must fill with others
    k0 = ShiftedPreferentialAttachment(0.0)
    t = k0.sample_targets(g, 5, rng, np_rng)
    assert len(set(t)) == 5
    # c = 0 and no edges at all
    empty = DynamicGraph.from_edges(4, [])
    assert len(set(k0.sample_targets(empty, 2, rng, np_rng))) == 2


@pytest.mark.parametrize("a", [1.0, -1.0, 2.0])
def test_deletion_kernel_matches_degree_sum_weights(a):
    g = DynamicGraph.from_edges(7, [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (5, 6), (4, 5)])
    deg = g.degrees()
    w = {e: (deg[e[0]] + deg[e[1]]) ** a for e in g.edges}
    tot = sum(w.values())
    probs = {e: x / tot for e, x in w.items()}
    kernel = DegreeSumDeletion(a)
    rng, np_rng = random.Random(3), np.random.default_rng(3)
    N = 40000
    counts = {}
    for _ in range(N):
        e = kernel.sample_edge(g, rng, np_rng)
        counts[e] = counts.get(e, 0) + 1
    _chi_ok(counts, probs, N)


def test_deletion_exact_fallback_matches_weights():
    g = DynamicGraph.from_edges(5, [(0, 1), (0, 2), (0, 3), (3, 4)])
    kernel = DegreeSumDeletion(1.0)
    np_rng = np.random.default_rng(4)
    deg = g.degrees()
    w = {e: float(deg[e[0]] + deg[e[1]]) for e in g.edges}
    tot = sum(w.values())
    N = 20000
    counts = {}
    for _ in range(N):
        e = kernel._exact(g, np_rng)
        counts[e] = counts.get(e, 0) + 1
    _chi_ok(counts, {e: x / tot for e, x in w.items()}, N)


# ---------------------------------------------------------------- model
def test_no_deletion_has_exact_edge_count_and_no_isolated_vertices():
    n, m = 2000, 3
    res = SPADModel(SPADParams(n=n, m=m, c=1.0, seed=5)).run()
    g = res.graph
    g.check_consistency()
    assert g.n_vertices == n
    assert g.n_edges == m * (m + 1) // 2 + m * (n - m - 1)
    assert g.n_isolated == 0


@pytest.mark.parametrize("a", [0.0, 1.0, -1.0])
def test_model_with_deletion_is_consistent_and_net_growth_matches(a):
    n, m, lam = 3000, 3, 1.2
    p = SPADParams.from_lambda(n=n, m=m, lam=lam, c=2.0, a=a, seed=6)
    res = SPADModel(p).run()
    res.graph.check_consistency()
    expected = m * (m + 1) / 2 + (m - lam) * (n - m - 1)
    assert abs(res.graph.n_edges - expected) < 0.03 * expected
    assert res.stats.edges_added - res.stats.edges_deleted == res.graph.n_edges - m * (m + 1) // 2


def test_aggressive_deletion_with_zero_shift_terminates():
    p = SPADParams(n=400, m=2, c=0.0, q=0.9, r=2, a=0.0, seed=7)  # lambda = 1.8 < 2
    res = SPADModel(p).run()
    res.graph.check_consistency()
    assert res.graph.n_vertices == 400


def test_reproducibility_by_seed():
    p = SPADParams(n=500, m=2, c=1.0, q=0.3, r=2, a=1.0, seed=11)
    e1 = sorted(SPADModel(p).run().graph.edges)
    e2 = sorted(SPADModel(p).run().graph.edges)
    assert e1 == e2


def test_larger_shift_gives_smaller_hubs():
    base = dict(n=5000, m=3, seed=8)
    hub_pa = SPADModel(SPADParams(c=0.0, **base)).run().graph.max_degree
    hub_shift = SPADModel(SPADParams(c=500.0, **base)).run().graph.max_degree
    assert hub_pa > 3 * hub_shift


def test_deletion_creates_isolated_vertices_and_more_for_anti_preferential():
    n = 4000
    iso = {}
    for a in (-2.0, 0.0):
        p = SPADParams.from_lambda(n=n, m=2, lam=1.0, c=0.5, a=a, seed=9)
        iso[a] = SPADModel(p).run().graph.n_isolated
    assert iso[0.0] > 0
    assert iso[-2.0] > iso[0.0]


# ---------------------------------------------------------------- metrics and matching
def test_components_and_degree_metrics_on_small_graph():
    g = DynamicGraph.from_edges(8, [(0, 1), (1, 2), (3, 4), (4, 5), (5, 3)])  # 6, 7 isolated
    assert sorted(component_sizes(g)) == [1, 1, 3, 3]
    m = compute_metrics(g)
    assert (m.n_isolated, m.n_leaves, m.largest_component, m.second_largest_component) == (2, 2, 3, 3)
    assert (m.smallest_component, m.smallest_nontrivial_component, m.n_components) == (1, 3.0, 4)
    k, pk = degree_distribution(g)
    assert math.isclose(pk.sum(), 1.0)


def test_perfect_matching_small_cases():
    path4 = DynamicGraph.from_edges(4, [(0, 1), (1, 2), (2, 3)])
    assert has_perfect_matching(path4)
    star = DynamicGraph.from_edges(4, [(0, 1), (0, 2), (0, 3)])  # two leaves share a neighbour
    assert not has_perfect_matching(star)
    assert compute_metrics(star).matching_deficiency == 2
    odd = DynamicGraph.from_edges(3, [(0, 1), (1, 2)])
    assert not has_perfect_matching(odd) and compute_metrics(odd).matching_size == 1
    iso = DynamicGraph.from_edges(4, [(0, 1)])
    assert not has_perfect_matching(iso)


def test_matching_is_valid_and_equals_networkx_on_random_graphs():
    for seed in range(60):
        rng = random.Random(seed)
        n = rng.randrange(4, 60)
        p = rng.choice([0.03, 0.06, 0.1, 0.2])
        edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
        g = DynamicGraph.from_edges(n, edges)
        ref = len(nx.max_weight_matching(g.to_networkx(), maxcardinality=True))
        for reduce in (True, False):
            res = maximum_matching(g, reduce_leaves=reduce)
            assert res.size == ref, (seed, reduce)
            verts = [x for e in res.edges for x in e]
            assert len(verts) == len(set(verts)), "matching reuses a vertex"
            assert all(g.has_edge(u, v) for u, v in res.edges), "matching uses a non-edge"


def test_matching_equals_networkx_on_spad_graphs():
    for seed, (a, c) in enumerate([(0.0, 0.0), (1.0, 1.0), (-1.0, 3.0)]):
        p = SPADParams.from_lambda(n=400, m=2, lam=0.8, c=c, a=a, seed=seed)
        g = SPADModel(p).run().graph
        ref = len(nx.max_weight_matching(g.to_networkx(), maxcardinality=True))
        assert maximum_matching(g).size == ref


def test_m1_pa_tree_is_not_perfectly_matchable_in_general_and_metrics_run():
    g = SPADModel(SPADParams(n=1000, m=1, c=0.0, seed=1)).run().graph
    met = compute_metrics(g)
    assert met.n_components == 1 and met.n_isolated == 0
    assert met.matching_size <= 500


# ---------------------------------------------------------------- experiments
def test_replicates_and_sweep_are_reproducible():
    p = SPADParams(n=300, m=2, c=1.0, q=0.2, seed=0)
    r1 = run_replicates(p, n_reps=3, base_seed=5)
    r2 = run_replicates(p, n_reps=3, base_seed=5)
    assert [r["n_edges"] for r in r1] == [r["n_edges"] for r in r2]
    assert len({r["seed"] for r in r1}) == 3
    rows = sweep([p, SPADParams(n=300, m=2, c=2.0)], n_reps=2, compute_matching=False)
    assert len(rows) == 4 and {r["param_index"] for r in rows} == {0, 1}
    assert rows[0]["matching_size"] is None
