"""
Recommendation metrics: AUC for link prediction + Recall/NDCG/Precision@K
for top-K ranking.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.data import HeteroData

from ..training.losses import sample_negatives


@torch.no_grad()
def evaluate_link_prediction(
    model,
    data: HeteroData,
    pos_edge_index: torch.Tensor,
    num_products: int,
    excluded_per_src: dict,
    num_neg: int = 1,
) -> Dict[str, float]:
    model.eval()
    if pos_edge_index.shape[1] == 0:
        return {"val_auc": 0.5, "val_loss": 0.0}
    z_dict = model.encode(data)
    pos_src = pos_edge_index[0]
    pos_dst = pos_edge_index[1]
    pos_logits = model.predict_consumer_product(z_dict, pos_src, pos_dst)

    neg_src, neg_dst = sample_negatives(
        pos_src, pos_dst, num_products, num_neg, excluded_per_src=excluded_per_src,
    )
    neg_logits = model.predict_consumer_product(z_dict, neg_src, neg_dst)

    y = np.concatenate([np.ones(pos_logits.size(0)),
                         np.zeros(neg_logits.size(0))])
    s = np.concatenate([pos_logits.cpu().numpy(), neg_logits.cpu().numpy()])
    return {"val_auc": float(roc_auc_score(y, s))}


@torch.no_grad()
def evaluate_topk(
    model,
    data: HeteroData,
    pos_edge_index: torch.Tensor,
    k_values: List[int],
    num_eval_consumers: int = 1000,
    excluded_per_src: dict | None = None,
) -> Dict[str, float]:
    """For each evaluated consumer, score every product and check whether
    the held-out positives appear in the top-K."""
    model.eval()
    if pos_edge_index.shape[1] == 0:
        return {f"recall@{k}": 0.0 for k in k_values} | \
               {f"precision@{k}": 0.0 for k in k_values} | \
               {f"ndcg@{k}": 0.0 for k in k_values}

    z_dict = model.encode(data)
    z_c = z_dict["consumer"]
    z_p = z_dict["product"]
    num_products = z_p.shape[0]

    # Group held-out positives per consumer
    by_consumer: Dict[int, set] = {}
    for c, p in zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist()):
        by_consumer.setdefault(c, set()).add(p)

    consumers = list(by_consumer.keys())
    if len(consumers) > num_eval_consumers:
        idx = np.random.default_rng(0).choice(len(consumers),
                                                size=num_eval_consumers,
                                                replace=False)
        consumers = [consumers[i] for i in idx]

    max_k = max(k_values)
    metrics_acc = {f"recall@{k}": [] for k in k_values}
    metrics_acc.update({f"precision@{k}": [] for k in k_values})
    metrics_acc.update({f"ndcg@{k}": [] for k in k_values})

    for c in consumers:
        c_emb = z_c[c].unsqueeze(0)            # [1, D]
        # Score against every product via the link predictor
        c_emb_rep = c_emb.expand(num_products, -1)
        scores = model.link_predictor(c_emb_rep, z_p)
        # Mask out training positives so we recommend novel items only
        if excluded_per_src is not None:
            mask = list(excluded_per_src.get(c, set()))
            if mask:
                scores[mask] = -float("inf")
        topk_idx = torch.topk(scores, k=max_k).indices.cpu().tolist()
        truth = by_consumer[c]
        n_hits_at_k = 0
        dcg = 0.0
        for rank, pid in enumerate(topk_idx, start=1):
            hit = pid in truth
            n_hits_at_k += int(hit)
            if hit:
                dcg += 1.0 / np.log2(rank + 1)
            for k in k_values:
                if rank == k:
                    rec = n_hits_at_k / max(1, len(truth))
                    prec = n_hits_at_k / k
                    ideal_dcg = sum(1.0 / np.log2(i + 2)
                                    for i in range(min(len(truth), k)))
                    ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0.0
                    metrics_acc[f"recall@{k}"].append(rec)
                    metrics_acc[f"precision@{k}"].append(prec)
                    metrics_acc[f"ndcg@{k}"].append(ndcg)

    return {k: float(np.mean(v)) if v else 0.0 for k, v in metrics_acc.items()}


def diversity_at_k(
    rec_lists: List[List[int]],
    product_features: np.ndarray,
) -> float:
    """Mean intra-list cosine *distance* averaged over consumers."""
    from sklearn.metrics.pairwise import cosine_similarity

    if not rec_lists:
        return 0.0
    diversities = []
    for items in rec_lists:
        if len(items) < 2:
            continue
        feat = product_features[items]
        sim = cosine_similarity(feat)
        n = sim.shape[0]
        # Mean off-diagonal similarity
        mean_sim = (sim.sum() - np.trace(sim)) / (n * (n - 1))
        diversities.append(1.0 - mean_sim)
    return float(np.mean(diversities)) if diversities else 0.0


def coverage(rec_lists: List[List[int]], num_products: int) -> float:
    """Catalog coverage: fraction of unique products surfaced."""
    seen = set()
    for items in rec_lists:
        seen.update(items)
    return len(seen) / max(1, num_products)
