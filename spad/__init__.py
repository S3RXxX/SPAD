"""SPAD: Shifted Preferential Attachment with Deletion."""
from .experiments import run_once, run_replicates, sweep, write_csv
from .graph import DynamicGraph
from .kernels import (
    AttachmentKernel,
    DegreeSumDeletion,
    DeletionKernel,
    ShiftedPreferentialAttachment,
    UniformDeletion,
    make_deletion_kernel,
)
from .matching import MatchingResult, has_perfect_matching, maximum_matching, maximum_matching_size
from .metrics import GraphMetrics, component_sizes, compute_metrics, degree_distribution
from .model import RunStats, SPADModel, SPADResult
from .params import SPADParams
from .shifts import ConstantShift, LogShift, PowerLogShift, PowerShift

__all__ = [
    "SPADParams", "SPADModel", "SPADResult", "RunStats", "DynamicGraph",
    "AttachmentKernel", "ShiftedPreferentialAttachment",
    "DeletionKernel", "UniformDeletion", "DegreeSumDeletion", "make_deletion_kernel",
    "ConstantShift", "LogShift", "PowerShift", "PowerLogShift",
    "GraphMetrics", "compute_metrics", "component_sizes", "degree_distribution",
    "MatchingResult", "maximum_matching", "maximum_matching_size", "has_perfect_matching",
    "run_once", "run_replicates", "sweep", "write_csv",
]
