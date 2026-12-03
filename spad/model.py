"""The SPAD model: shifted preferential attachment with edge deletion.

Process (see ``followup.md`` for the formal definition)
-------------------------------------------------------
Start from a clique on m+1 vertices. At every step t = m+2, ..., n:
  (i)  Growth:   vertex t joins m distinct existing vertices, drawn with probability proportional
                 to d_u + c (successive sampling without replacement).
  (ii) Deletion: draw D ~ Bin(r, q) and remove D edges one after another; each edge uv is chosen
                 with probability proportional to (d_u + d_v)**a using the current degrees. If fewer
                 than D edges exist, all are removed.
Vertices that lose all their edges stay in the graph as isolated vertices.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np

from .graph import DynamicGraph
from .kernels import AttachmentKernel, DeletionKernel, ShiftedPreferentialAttachment, make_deletion_kernel
from .params import SPADParams


@dataclass
class RunStats:
    """Counters collected during a run (useful to diagnose a run)."""

    steps: int = 0
    edges_added: int = 0
    edges_deleted: int = 0
    attachment_fallbacks: int = 0  # times the exact O(V) attachment sampler was needed
    deletion_fallbacks: int = 0  # times the exact O(E) deletion sampler was needed

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SPADResult:
    graph: DynamicGraph
    params: SPADParams
    stats: RunStats


class SPADModel:
    """Simulator of one SPAD run.

    Parameters
    ----------
    params : :class:`SPADParams`.
    attachment, deletion : optional custom kernels (strategy pattern). By default the kernels
        defined by ``params`` (shifted PA with c = params.shift; degree-sum deletion with a = params.a).

    Usage
    -----
    >>> model = SPADModel(SPADParams(n=1000, m=2, c=1.0, q=0.3, a=0.0, seed=1))
    >>> result = model.run()
    >>> result.graph.n_edges
    """

    def __init__(
        self,
        params: SPADParams,
        attachment: Optional[AttachmentKernel] = None,
        deletion: Optional[DeletionKernel] = None,
    ) -> None:
        self.params = params
        # Independent, reproducible streams for the python RNG and the numpy RNG.
        seq = np.random.SeedSequence(params.seed)
        child_py, child_np = seq.spawn(2)
        self.rng = random.Random(int(child_py.generate_state(1)[0]))
        self.np_rng = np.random.default_rng(child_np)
        self.attachment = attachment or ShiftedPreferentialAttachment(params.shift)
        self.deletion = deletion or make_deletion_kernel(params.a)
        self.graph = DynamicGraph()
        self.stats = RunStats()
        self._deletions: np.ndarray = np.zeros(0, dtype=np.int64)
        self._initialised = False

    # ------------------------------------------------------------------ setup
    def initialise(self) -> None:
        """Create the initial clique on m+1 vertices and pre-draw the deletion counts."""
        p = self.params
        g = DynamicGraph()
        for _ in range(p.m + 1):
            g.add_vertex()
        for u in range(p.m + 1):
            for v in range(u + 1, p.m + 1):
                g.add_edge(u, v)
        self.graph = g
        self.stats = RunStats()
        self._deletions = self.np_rng.binomial(p.r, p.q, size=max(p.n - (p.m + 1), 0))
        self._initialised = True

    # ------------------------------------------------------------------ dynamics
    @property
    def finished(self) -> bool:
        return self._initialised and self.graph.n_vertices >= self.params.n

    def step(self) -> None:
        """Perform one growth + deletion step."""
        if not self._initialised:
            self.initialise()
        if self.finished:
            raise RuntimeError("the run has already reached the target size n")
        p, g = self.params, self.graph
        step_index = g.n_vertices - (p.m + 1)

        # (i) growth: targets are sampled BEFORE the newcomer is inserted
        targets = self.attachment.sample_targets(g, p.m, self.rng, self.np_rng)
        v = g.add_vertex()
        for u in targets:
            g.add_edge(v, u)
        self.stats.edges_added += p.m

        # (ii) deletion
        d = min(int(self._deletions[step_index]), g.n_edges)
        for _ in range(d):
            e = self.deletion.sample_edge(g, self.rng, self.np_rng)
            if e is None:
                break
            g.remove_edge(*e)
            self.stats.edges_deleted += 1
        self.stats.steps += 1

    def run(
        self,
        callback: Optional[Callable[["SPADModel"], None]] = None,
        every: int = 1000,
    ) -> SPADResult:
        """Run until the graph has n vertices.

        ``callback(model)`` (if given) is called every ``every`` steps and at the end, e.g. to
        record time series of metrics.
        """
        self.initialise()
        while not self.finished:
            self.step()
            if callback is not None and self.stats.steps % every == 0:
                callback(self)
        if callback is not None and self.stats.steps % every != 0:
            callback(self)
        self.stats.attachment_fallbacks = self.attachment.n_fallbacks
        self.stats.deletion_fallbacks = self.deletion.n_fallbacks
        return SPADResult(graph=self.graph, params=self.params, stats=self.stats)
