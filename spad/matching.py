"""Maximum cardinality matching (and perfect-matching test) for SPAD graphs.

The matching itself is computed by networkx (Edmonds' blossom algorithm, ``max_weight_matching``
with ``maxcardinality=True`` on an unweighted graph). Since that implementation is slow on large
graphs (roughly quadratic in practice), two *exact* speed-ups are applied first:

1. isolated vertices are ignored (they can never be matched);
2. leaf rule: if a vertex v has degree 1, some maximum matching contains the edge of v, so that
   edge is matched and both endpoints are removed. This is repeated until no leaf is left.
   (The degree-1 rule of Karp-Sipser is exact; the degree-2 rule is NOT used.)

The remaining "kernel" is split into connected components, and the blossom algorithm is run on
each component separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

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


def maximum_matching(graph: DynamicGraph, reduce_leaves: bool = True) -> MatchingResult:
    """Return a maximum cardinality matching of ``graph``."""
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
    if adj:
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
