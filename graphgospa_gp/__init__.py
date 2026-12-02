"""Gaussian process regression on molecules with the graph GOSPA similarity.

The GP models live in graphgospa_gp.gpflow_gp and graphgospa_gp.gpytorch_gp,
so that only the backend you use has to be installed.
"""

from .base import NotPositiveDefiniteError
from .distance import (cached_pairwise_distances, graph_gospa, negative_type_violation,
                       pairwise_distances)
from .molecules import DATASETS, load_dataset, mol_to_graph, molecules_to_graphs

__version__ = "0.1.0"

__all__ = ["DATASETS", "NotPositiveDefiniteError", "cached_pairwise_distances", "graph_gospa",
           "load_dataset", "mol_to_graph", "molecules_to_graphs", "negative_type_violation",
           "pairwise_distances"]
