"""Attachment and deletion kernels of the SPAD model.

Both kernels are exact samplers (no approximation):

* ``ShiftedPreferentialAttachment``: picks m distinct targets by *successive sampling without
  replacement*, each draw with probability proportional to (d_u + c). A single draw is made as a
  mixture: with probability cV/(cV + 2E) a uniformly random vertex, otherwise an endpoint of a
  uniformly random edge (which is chosen proportionally to d_u). Duplicates are rejected, which
  keeps the successive-sampling distribution exact.
* ``DegreeSumDeletion``: picks an edge uv with probability proportional to (d_u + d_v)**a by
  rejection sampling from a uniform edge. ``UniformDeletion`` is the special case a = 0.

If rejection sampling takes too long (rare situations, counted in ``n_fallbacks``), an exact O(V)
or O(E) numpy computation is used instead.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from .graph import DynamicGraph, Edge


# ====================================================================== attachment
class AttachmentKernel(ABC):
    """Chooses the m targets of a newcomer among the existing vertices."""

    n_fallbacks: int = 0

    @abstractmethod
    def sample_targets(
        self, graph: DynamicGraph, m: int, rng: random.Random, np_rng: np.random.Generator
    ) -> List[int]:
        """Return m distinct existing vertices (graph must have at least m vertices)."""


class ShiftedPreferentialAttachment(AttachmentKernel):
    """P(u) proportional to d_u + c, m distinct targets (successive sampling)."""

    def __init__(self, c: float, max_tries_factor: int = 50) -> None:
        if c < 0:
            raise ValueError("c must be >= 0")
        self.c = float(c)
        self.max_tries_factor = int(max_tries_factor)
        self.n_fallbacks = 0

    def sample_targets(self, graph, m, rng, np_rng):
        V, E = graph.n_vertices, graph.n_edges
        if m > V:
            raise ValueError("not enough vertices to choose m distinct targets")
        denom = self.c * V + 2 * E
        if denom <= 0:  # c == 0 and no edges at all: all weights are zero
            self.n_fallbacks += 1
            return self._exact(graph, m, np_rng)
        p_uniform = self.c * V / denom
        edges = graph.edges
        chosen = set()
        out: List[int] = []
        tries = 0
        max_tries = self.max_tries_factor * m + 100
        while len(out) < m:
            if tries >= max_tries:
                self.n_fallbacks += 1
                return self._exact(graph, m, np_rng)
            tries += 1
            if rng.random() < p_uniform:
                u = rng.randrange(V)
            else:
                a, b = edges[rng.randrange(E)]
                u = a if rng.random() < 0.5 else b
            if u not in chosen:
                chosen.add(u)
                out.append(u)
        return out

    def _exact(self, graph, m, np_rng) -> List[int]:
        """Exact O(V) successive sampling. If fewer than m vertices have positive weight
        (only possible when c == 0), all of them are taken and the rest is filled uniformly."""
        w = graph.degrees().astype(float) + self.c
        pos = np.flatnonzero(w > 0)
        if len(pos) >= m:
            p = w[pos] / w[pos].sum()
            return [int(x) for x in np_rng.choice(pos, size=m, replace=False, p=p)]
        picked = [int(x) for x in pos]
        rest = np.flatnonzero(w <= 0)
        extra = np_rng.choice(rest, size=m - len(picked), replace=False)
        return picked + [int(x) for x in extra]


# ====================================================================== deletion
class DeletionKernel(ABC):
    """Chooses the edge to remove."""

    n_fallbacks: int = 0

    @abstractmethod
    def sample_edge(
        self, graph: DynamicGraph, rng: random.Random, np_rng: np.random.Generator
    ) -> Optional[Edge]:
        """Return an existing edge (u, v), or None if the graph has no edges."""


class UniformDeletion(DeletionKernel):
    """Uniformly random edge (a = 0). Note: a vertex then loses edges at a rate proportional
    to its degree."""

    def __init__(self) -> None:
        self.a = 0.0
        self.n_fallbacks = 0

    def sample_edge(self, graph, rng, np_rng):
        return graph.random_edge(rng)


class DegreeSumDeletion(DeletionKernel):
    """P(edge uv) proportional to (d_u + d_v)**a. a > 0 hub-targeted, a < 0 anti-preferential."""

    def __init__(self, a: float, max_tries: int = 10_000) -> None:
        self.a = float(a)
        self.max_tries = int(max_tries)
        self.n_fallbacks = 0

    def sample_edge(self, graph, rng, np_rng):
        E = graph.n_edges
        if E == 0:
            return None
        a = self.a
        adj = graph.adj
        # Rejection sampling from a uniform edge. For an existing edge 2 <= d_u + d_v <= 2*maxdeg.
        s_ref = 2 * graph.max_degree if a > 0 else 2
        for _ in range(self.max_tries):
            u, v = graph.edges[rng.randrange(E)]
            s = len(adj[u]) + len(adj[v])
            if rng.random() < (s / s_ref) ** a:  # acceptance probability <= 1 in both cases
                return (u, v)
        self.n_fallbacks += 1
        return self._exact(graph, np_rng)

    def _exact(self, graph, np_rng) -> Edge:
        arr = np.asarray(graph.edges, dtype=np.int64)
        deg = graph.degrees()
        s = deg[arr[:, 0]] + deg[arr[:, 1]]
        logw = self.a * np.log(s.astype(float))
        w = np.exp(logw - logw.max())
        idx = int(np_rng.choice(len(arr), p=w / w.sum()))
        return (int(arr[idx, 0]), int(arr[idx, 1]))


def make_deletion_kernel(a: float) -> DeletionKernel:
    """Uniform deletion for a == 0, degree-sum deletion otherwise."""
    return UniformDeletion() if a == 0 else DegreeSumDeletion(a)
