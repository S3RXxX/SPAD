"""Maximum cardinality matching (and perfect-matching test) for SPAD graphs.

The matching itself is computed by networkx (Edmonds' blossom algorithm, ``max_weight_matching``
with ``maxcardinality=True`` on an unweighted graph). Since that implementation is slow on large
graphs (roughly quadratic in practice), two *exact* speed-ups are applied first:

1. isolated vertices are ignored (they can never be matched);
2. leaf rule: if a vertex v has degree 1, some maximum matching contains the edge of v, so that
   edge is matched and both endpoints are removed. This is repeated until no leaf is left.
   (The degree-1 rule of Karp-Sipser is exact; the degree-2 rule is NOT used.)

The remaining "kernel" is split into connected components, and the blossom algorithm is run on
each component separately. ``method="augment"`` replaces networkx by :func:`augmenting_matching`
(also exact), which starts from a greedy matching and only searches from the vertices left over.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from .graph import DynamicGraph, Edge


@dataclass
class MatchingResult:
    edges: List[Edge]  # the matching
    n_leaf_matched: int  # edges obtained with the leaf rule
    kernel_vertices: int  # vertices left for the blossom algorithm
    kernel_edges: int

    @property
    def size(self) -> int:
        return len(self.edges)


def augmenting_matching(adj: Dict[int, Set[int]]) -> Tuple[Dict[int, int], Set[int]]:
    """Exact maximum matching: greedy start, then Edmonds' algorithm from each unmatched vertex.

    Returns ``(mate, barrier)``. ``barrier`` is a Tutte-Berge set S: the matching leaves exactly
    odd(G - S) - |S| vertices unmatched, which proves that it is maximum (used in the tests).
    ``adj`` is not modified; vertices must be >= 0.
    """
    mate = _greedy(adj)
    done: Set[int] = set()  # vertices of failed (Hungarian) trees: never useful again
    barrier: Set[int] = set()
    for root in adj:
        if root not in mate and root not in done:
            _search(adj, mate, root, done, barrier)
    return mate, barrier


def _greedy(adj: Dict[int, Set[int]]) -> Dict[int, int]:
    """Karp-Sipser heuristic: match leaves first, otherwise a vertex with its lowest-degree neighbour."""
    deg = {v: len(nb) for v, nb in adj.items()}
    mate: Dict[int, int] = {}
    leaves = [v for v, d in deg.items() if d == 1]

    def match(u, v):
        mate[u], mate[v] = v, u
        for x in (u, v):
            for w in adj[x]:
                if w not in mate:
                    deg[w] -= 1
                    if deg[w] == 1:
                        leaves.append(w)

    for start in adj:
        while True:
            if leaves:
                v = leaves.pop()
            elif start not in mate:
                v = start
            else:
                break
            free = [w for w in adj[v] if w not in mate] if v not in mate else []
            if free:
                match(v, min(free, key=deg.__getitem__))
            elif v == start:
                break
    return mate


def _search(adj, mate, root, done, barrier) -> bool:
    """Breadth-first search for an augmenting path from ``root``, contracting blossoms."""
    outer = {root}
    link: Dict[int, int] = {}  # inner vertex -> outer vertex it was reached from (+ blossom links)
    parent: Dict[int, int] = {}  # union-find: vertex -> base of its blossom

    def base(v):
        top = v
        while top in parent:
            top = parent[top]
        while v != top:
            parent[v], v = top, parent[v]
        return top

    def common_base(a, b):
        a, end = base(a), base(root)
        seen = {a}
        while a != end:
            a = base(link[mate[a]])
            seen.add(a)
        b = base(b)
        while b not in seen:
            b = base(link[mate[b]])
        return b

    queue = deque([root])
    while queue:
        v = queue.popleft()
        for w in adj[v]:
            if w in done:
                continue
            if w in outer:
                if base(v) == base(w):
                    continue
                top = common_base(v, w)
                merged = []
                for x, child in ((v, w), (w, v)):
                    while base(x) != top:
                        y = mate[x]
                        merged += (base(x), base(y))
                        link[x] = child
                        child = y
                        x = link[y]
                for x in merged:
                    if x not in outer:  # an inner vertex becomes outer inside the blossom
                        outer.add(x)
                        queue.append(x)
                    if x != top and x not in parent:
                        parent[x] = top
            elif w not in link:
                link[w] = v
                if w not in mate:  # augmenting path found: flip it
                    while w is not None:
                        x = link[w]
                        nxt = mate.get(x)
                        mate[w], mate[x] = x, w
                        w = nxt
                    return True
                outer.add(mate[w])
                queue.append(mate[w])
    inner = set(link) - outer
    done |= outer | inner
    barrier |= inner
    return False


def maximum_matching(
    graph: DynamicGraph, reduce_leaves: bool = True, method: str = "networkx"
) -> MatchingResult:
    """Return a maximum cardinality matching of ``graph``.

    ``method``: "networkx" (blossom of networkx on each component) or "augment"
    (:func:`augmenting_matching`). Both are exact; "augment" is meant for large graphs, where
    networkx grows roughly quadratically.
    """
    if method not in ("networkx", "augment"):
        raise ValueError(f"unknown matching method {method!r}")
    import networkx as nx

    adj = {u: set(nb) for u, nb in enumerate(graph.adj) if nb}  # drop isolated vertices
    matched: List[Edge] = []
    n_leaf = 0

    if reduce_leaves:
        queue = [u for u, nb in adj.items() if len(nb) == 1]
        while queue:
            v = queue.pop()
            nb = adj.get(v)
            if nb is None or len(nb) != 1:
                continue  # already removed or no longer a leaf
            (u,) = tuple(nb)
            matched.append((v, u))
            n_leaf += 1
            for w in adj[u]:  # remove u: its other neighbours lose a degree
                if w == v:
                    continue
                adj[w].discard(u)
                d = len(adj[w])
                if d == 0:
                    del adj[w]
                elif d == 1:
                    queue.append(w)
            del adj[u]
            del adj[v]

    kernel_vertices = len(adj)
    kernel_edges = sum(len(nb) for nb in adj.values()) // 2
    if adj and method == "augment":
        mate, _ = augmenting_matching(adj)
        matched.extend((u, w) for u, w in mate.items() if u < w)
    elif adj:
        G = nx.Graph()
        for u, nb in adj.items():
            for w in nb:
                if u < w:
                    G.add_edge(u, w)
        for comp in nx.connected_components(G):
            M = nx.max_weight_matching(G.subgraph(comp), maxcardinality=True)
            matched.extend((int(a), int(b)) for a, b in M)

    return MatchingResult(
        edges=matched,
        n_leaf_matched=n_leaf,
        kernel_vertices=kernel_vertices,
        kernel_edges=kernel_edges,
    )


def maximum_matching_size(graph: DynamicGraph, reduce_leaves: bool = True) -> int:
    return maximum_matching(graph, reduce_leaves).size


def has_perfect_matching(graph: DynamicGraph, reduce_leaves: bool = True) -> bool:
    """True iff the graph has an even number of vertices and a matching covering all of them."""
    n = graph.n_vertices
    if n % 2 == 1 or graph.n_isolated > 0:
        return False
    return 2 * maximum_matching_size(graph, reduce_leaves) == n
