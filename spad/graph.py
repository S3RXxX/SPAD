"""Dynamic simple undirected graph optimised for the SPAD process.

Supports, all in O(1) (amortised):
  * adding a vertex / adding an edge / removing an edge,
  * sampling a uniformly random edge (needed by the preferential kernel and by uniform deletion),
  * querying the degree histogram, the maximum degree and the number of isolated vertices.

Vertices are the integers 0..n-1 and are never removed (isolated vertices stay in the graph).
"""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np

Edge = Tuple[int, int]


class DynamicGraph:
    def __init__(self) -> None:
        self.adj: List[set] = []  # adjacency sets
        self.edges: List[Edge] = []  # edge list, each edge stored as (u, v) with u < v
        self._edge_pos: dict = {}  # edge -> position in self.edges (for swap-removal)
        self._hist: List[int] = [0]  # _hist[k] = number of vertices with degree k
        self._max_deg: int = 0

    # ------------------------------------------------------------------ basic info
    @property
    def n_vertices(self) -> int:
        return len(self.adj)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def max_degree(self) -> int:
        return self._max_deg

    @property
    def n_isolated(self) -> int:
        return self._hist[0]

    def degree(self, u: int) -> int:
        return len(self.adj[u])

    def has_edge(self, u: int, v: int) -> bool:
        return v in self.adj[u]

    # ------------------------------------------------------------------ mutation
    def add_vertex(self) -> int:
        """Add an isolated vertex and return its label."""
        self.adj.append(set())
        self._hist[0] += 1
        return len(self.adj) - 1

    def _move(self, old: int, new: int) -> None:
        """Update the degree histogram when a vertex goes from degree old to new (|old-new| = 1)."""
        h = self._hist
        h[old] -= 1
        if new >= len(h):
            h.extend([0] * (new + 1 - len(h)))
        h[new] += 1
        if new > self._max_deg:
            self._max_deg = new
        elif old == self._max_deg and h[old] == 0:
            k = old
            while k > 0 and h[k] == 0:
                k -= 1
            self._max_deg = k

    def add_edge(self, u: int, v: int) -> bool:
        """Add edge uv. Returns False (and does nothing) for loops and existing edges."""
        if u == v:
            return False
        au, av = self.adj[u], self.adj[v]
        if v in au:
            return False
        du, dv = len(au), len(av)
        au.add(v)
        av.add(u)
        self._move(du, du + 1)
        self._move(dv, dv + 1)
        key = (u, v) if u < v else (v, u)
        self._edge_pos[key] = len(self.edges)
        self.edges.append(key)
        return True

    def remove_edge(self, u: int, v: int) -> bool:
        """Remove edge uv. Returns False if it does not exist."""
        au, av = self.adj[u], self.adj[v]
        if v not in au:
            return False
        du, dv = len(au), len(av)
        au.discard(v)
        av.discard(u)
        self._move(du, du - 1)
        self._move(dv, dv - 1)
        key = (u, v) if u < v else (v, u)
        pos = self._edge_pos.pop(key)
        last = self.edges.pop()
        if pos < len(self.edges):  # the removed edge was not the last one: move `last` into its slot
            self.edges[pos] = last
            self._edge_pos[last] = pos
        return True

    # ------------------------------------------------------------------ sampling
    def random_edge(self, rng: random.Random) -> Optional[Edge]:
        """Uniformly random edge, or None if the graph has no edges."""
        if not self.edges:
            return None
        return self.edges[rng.randrange(len(self.edges))]

    # ------------------------------------------------------------------ views
    def degrees(self) -> np.ndarray:
        """Degree of every vertex as an int64 array of length n."""
        return np.fromiter((len(s) for s in self.adj), dtype=np.int64, count=len(self.adj))

    def degree_histogram(self) -> np.ndarray:
        """counts[k] = number of vertices with degree k, for k = 0..max_degree."""
        return np.asarray(self._hist[: self._max_deg + 1], dtype=np.int64)

    def to_networkx(self):
        """Return an equivalent ``networkx.Graph`` (imported lazily)."""
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(self.n_vertices))
        G.add_edges_from(self.edges)
        return G

    @classmethod
    def from_edges(cls, n: int, edges) -> "DynamicGraph":
        """Build a graph with n vertices from an iterable of edges (useful in tests)."""
        g = cls()
        for _ in range(n):
            g.add_vertex()
        for u, v in edges:
            g.add_edge(u, v)
        return g

    def check_consistency(self) -> None:
        """Raise AssertionError if the internal structures disagree (debug/test helper)."""
        n = len(self.adj)
        seen = set()
        for u, nb in enumerate(self.adj):
            assert u not in nb, "self-loop"
            for v in nb:
                assert u in self.adj[v], "adjacency not symmetric"
                seen.add((u, v) if u < v else (v, u))
        assert seen == set(self.edges), "edge list differs from adjacency"
        assert len(self.edges) == len(set(self.edges)), "duplicate edge in edge list"
        assert all(self._edge_pos[e] == i for i, e in enumerate(self.edges)), "bad edge positions"
        deg = [len(s) for s in self.adj]
        hist = [0] * (max(deg) + 1 if deg else 1)
        for d in deg:
            hist[d] += 1
        assert self._max_deg == (max(deg) if deg else 0), "bad max degree"
        assert self._hist[: len(hist)] == hist, "bad degree histogram"
        assert all(x == 0 for x in self._hist[len(hist):]), "histogram has stale entries"
        assert n == len(deg)
