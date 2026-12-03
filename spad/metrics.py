"""Structural metrics of a (SPAD) graph.

Main entry point: :func:`compute_metrics`, which returns a :class:`GraphMetrics`.

Conventions
-----------
* Isolated vertices are connected components of size 1, so ``smallest_component`` is 1 whenever
  an isolated vertex exists. ``smallest_nontrivial_component`` is the smallest component with at
  least 2 vertices (NaN if there is none).
* ``matching_deficiency`` = n - 2 * (maximum matching size) = number of vertices left unmatched by a
  maximum matching. A perfect matching exists iff the deficiency is 0 (this needs n even).
* ``molloy_reed_ratio`` = <k^2>/<k>. For a configuration model a giant component exists iff it is
  > 2. For SPAD graphs (which have growth correlations) it is only a heuristic.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np

from .graph import DynamicGraph
from .matching import maximum_matching

NAN = float("nan")


# ====================================================================== individual metrics
def degree_distribution(graph: DynamicGraph) -> Tuple[np.ndarray, np.ndarray]:
    """Return (k, P(k)) for the degrees k that occur, with P(k) = fraction of vertices."""
    counts = graph.degree_histogram()
    k = np.flatnonzero(counts)
    return k, counts[k] / graph.n_vertices


def component_sizes(graph: DynamicGraph) -> List[int]:
    """Sizes of all connected components (isolated vertices count as components of size 1)."""
    n = graph.n_vertices
    adj = graph.adj
    seen = bytearray(n)
    sizes: List[int] = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = 1
        stack = [s]
        size = 0
        while stack:
            x = stack.pop()
            size += 1
            for y in adj[x]:
                if not seen[y]:
                    seen[y] = 1
                    stack.append(y)
        sizes.append(size)
    return sizes


# ====================================================================== bundle
@dataclass
class GraphMetrics:
    n_vertices: int
    n_edges: int
    mean_degree: float
    max_degree: int
    min_degree: int
    second_moment: float  # <k^2>
    molloy_reed_ratio: float  # <k^2>/<k>
    n_isolated: int
    frac_isolated: float
    n_leaves: int  # vertices of degree 1
    n_components: int
    largest_component: int
    second_largest_component: int  # 0 if there is a single component
    smallest_component: int
    smallest_nontrivial_component: float  # NaN if every component has size 1
    giant_fraction: float  # largest_component / n
    matching_size: Optional[int] = None
    matching_deficiency: Optional[int] = None
    has_perfect_matching: Optional[bool] = None
    matching_kernel_vertices: Optional[int] = None  # size of the part solved by blossom

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    graph: DynamicGraph, compute_matching: bool = True, reduce_leaves: bool = True
) -> GraphMetrics:
    """Compute all structural metrics of ``graph``.

    The matching is the expensive part (networkx blossom); pass ``compute_matching=False`` to skip it.
    """
    n = graph.n_vertices
    deg = graph.degrees()
    mean = float(deg.mean()) if n else NAN
    m2 = float((deg.astype(float) ** 2).mean()) if n else NAN
    sizes = sorted(component_sizes(graph), reverse=True)
    nontrivial = [s for s in sizes if s >= 2]

    metrics = GraphMetrics(
        n_vertices=n,
        n_edges=graph.n_edges,
        mean_degree=mean,
        max_degree=int(deg.max()) if n else 0,
        min_degree=int(deg.min()) if n else 0,
        second_moment=m2,
        molloy_reed_ratio=(m2 / mean) if mean and mean > 0 else NAN,
        n_isolated=int((deg == 0).sum()),
        frac_isolated=float((deg == 0).mean()) if n else NAN,
        n_leaves=int((deg == 1).sum()),
        n_components=len(sizes),
        largest_component=sizes[0] if sizes else 0,
        second_largest_component=sizes[1] if len(sizes) > 1 else 0,
        smallest_component=sizes[-1] if sizes else 0,
        smallest_nontrivial_component=float(nontrivial[-1]) if nontrivial else NAN,
        giant_fraction=(sizes[0] / n) if sizes else NAN,
    )

    if compute_matching:
        res = maximum_matching(graph, reduce_leaves=reduce_leaves)
        metrics.matching_size = res.size
        metrics.matching_deficiency = n - 2 * res.size
        metrics.has_perfect_matching = (n - 2 * res.size) == 0
        metrics.matching_kernel_vertices = res.kernel_vertices
    return metrics
