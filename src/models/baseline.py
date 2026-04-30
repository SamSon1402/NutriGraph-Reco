"""
Implicit-feedback matrix factorisation baseline (BPR-style).

Used as a fairness check for the GNN: if the GNN can't beat a well-tuned
MF on the same train/val/test split, the heterogeneous structure isn't
adding much.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MFBaseline(nn.Module):
    def __init__(self, num_consumers: int, num_products: int, dim: int = 64):
        super().__init__()
        self.consumer_emb = nn.Embedding(num_consumers, dim)
        self.product_emb  = nn.Embedding(num_products, dim)
        nn.init.normal_(self.consumer_emb.weight, std=0.01)
        nn.init.normal_(self.product_emb.weight, std=0.01)
        self.product_bias = nn.Embedding(num_products, 1)
        nn.init.zeros_(self.product_bias.weight)

    def score(self, c_idx: torch.Tensor, p_idx: torch.Tensor) -> torch.Tensor:
        c = self.consumer_emb(c_idx)
        p = self.product_emb(p_idx)
        return (c * p).sum(-1) + self.product_bias(p_idx).squeeze(-1)

    def bpr_loss(
        self,
        c_idx: torch.Tensor,
        pos_p_idx: torch.Tensor,
        neg_p_idx: torch.Tensor,
    ) -> torch.Tensor:
        pos = self.score(c_idx, pos_p_idx)
        neg = self.score(c_idx, neg_p_idx)
        return -F.logsigmoid(pos - neg).mean()
