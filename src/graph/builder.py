"""Build transaction graphs for GNN-based fraud ring detection."""

from typing import Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def build_transaction_graph(
    df: pd.DataFrame,
    similarity_threshold: float = 0.95,
    max_edges: int = 500_000,
) -> nx.Graph:
    """
    Build a graph where nodes are transactions and edges connect
    transactions that are suspiciously similar (same amount bucket,
    close in time, correlated PCA vectors).
    """
    G = nx.Graph()
    for idx, row in df.iterrows():
        G.add_node(idx, **row.to_dict())

    features = [c for c in df.columns if c.startswith("V")]
    X = df[features].values
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    X_norm = X / norms

    n = len(df)
    edge_count = 0
    batch = 1000
    for start in range(0, n, batch):
        end = min(start + batch, n)
        sims = X_norm[start:end] @ X_norm.T
        rows, cols = np.where(sims > similarity_threshold)
        for r, c in zip(rows, cols):
            real_r = start + r
            if real_r < c:
                G.add_edge(real_r, c, weight=float(sims[r, c]))
                edge_count += 1
                if edge_count >= max_edges:
                    break
        if edge_count >= max_edges:
            break

    log.info(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def graph_to_pyg(
    G: nx.Graph,
    feature_cols: list,
    label_col: str = "Class",
) -> Data:
    """Convert a NetworkX graph into a PyTorch Geometric Data object."""
    nodes = sorted(G.nodes())
    node_map = {n: i for i, n in enumerate(nodes)}

    x_list = []
    y_list = []
    for n in nodes:
        attrs = G.nodes[n]
        x_list.append([float(attrs.get(c, 0.0)) for c in feature_cols])
        y_list.append(int(attrs.get(label_col, 0)))

    x = torch.tensor(x_list, dtype=torch.float)
    y = torch.tensor(y_list, dtype=torch.long)

    edge_index = []
    for u, v in G.edges():
        i, j = node_map[u], node_map[v]
        edge_index.append([i, j])
        edge_index.append([j, i])

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    data = Data(x=x, edge_index=edge_index, y=y)
    log.info(f"PyG Data: {data}")
    return data


def detect_communities(G: nx.Graph, min_size: int = 3) -> list:
    """Find potential fraud rings via community detection."""
    from networkx.algorithms.community import greedy_modularity_communities

    communities = list(greedy_modularity_communities(G))
    rings = [list(c) for c in communities if len(c) >= min_size]
    log.info(f"Detected {len(rings)} communities with ≥{min_size} members")
    return rings
