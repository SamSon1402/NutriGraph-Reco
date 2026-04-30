"""
Edge-level train / validation / test split with strong leakage protection.

We split the (consumer, purchases, product) edges chronologically per
consumer: oldest edges go to train, then val, then test. This mirrors a
realistic deployment scenario where the model is trained on past behaviour
and evaluated on future behaviour.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData


def chronological_edge_split(
    purchases: pd.DataFrame,
    consumer_idx: Dict[str, int],
    product_idx: Dict[str, int],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    min_train_per_consumer: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return train/val/test edge_index tensors of shape [2, E_split]."""
    pur = purchases[purchases.consumer_id.isin(consumer_idx)
                     & purchases.product_id.isin(product_idx)].copy()
    pur = pur.sort_values(["consumer_id", "timestamp"])

    train_pairs, val_pairs, test_pairs = [], [], []
    for cid, group in pur.groupby("consumer_id"):
        edges = list(zip(group.product_id.values, group.timestamp.values))
        n = len(edges)
        if n <= min_train_per_consumer:
            train_pairs.extend([(cid, p) for p, _ in edges])
            continue
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_test - n_val
        if n_train < min_train_per_consumer:
            n_train = min_train_per_consumer
            n_val = max(0, n - n_train - n_test)
        for p, _ in edges[:n_train]:
            train_pairs.append((cid, p))
        for p, _ in edges[n_train:n_train + n_val]:
            val_pairs.append((cid, p))
        for p, _ in edges[n_train + n_val:]:
            test_pairs.append((cid, p))

    def to_tensor(pairs):
        if not pairs:
            return torch.empty(2, 0, dtype=torch.long)
        src = np.array([consumer_idx[c] for c, _ in pairs])
        dst = np.array([product_idx[p] for _, p in pairs])
        return torch.tensor(np.stack([src, dst]), dtype=torch.long)

    return to_tensor(train_pairs), to_tensor(val_pairs), to_tensor(test_pairs)


def apply_train_only_edges_to_graph(
    data: HeteroData,
    train_edge_index: torch.Tensor,
) -> HeteroData:
    """Return a copy of data where the (consumer, purchases, product) edge
    set is restricted to the training edges (so val/test data doesn't leak
    into message passing).
    """
    new_data = data.clone()
    new_data["consumer", "purchases", "product"].edge_index = train_edge_index
    new_data["product", "rev_purchases", "consumer"].edge_index = train_edge_index.flip(0)
    # We drop the now-stale edge_attr; downstream consumers don't need it
    # for the link-prediction task itself.
    if "edge_attr" in new_data["consumer", "purchases", "product"]:
        del new_data["consumer", "purchases", "product"].edge_attr
    return new_data


def build_excluded_set(edge_index: torch.Tensor) -> Dict[int, set]:
    excluded: Dict[int, set] = defaultdict(set)
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    for s, d in zip(src, dst):
        excluded[s].add(d)
    return excluded
