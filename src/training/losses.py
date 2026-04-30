"""Loss functions for link prediction with negative sampling."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bce_link_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy over (positive, negative) logits."""
    pos_loss = F.binary_cross_entropy_with_logits(
        pos_logits, torch.ones_like(pos_logits)
    )
    neg_loss = F.binary_cross_entropy_with_logits(
        neg_logits, torch.zeros_like(neg_logits)
    )
    return 0.5 * (pos_loss + neg_loss)


def bpr_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking — pairwise margin loss."""
    return -F.logsigmoid(pos_logits - neg_logits).mean()


def sample_negatives(
    pos_src: torch.Tensor,
    pos_dst: torch.Tensor,
    num_dst_nodes: int,
    num_neg: int,
    excluded_per_src: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random negative-sampling for link prediction.

    For each positive (src, dst) we draw `num_neg` candidates from the
    full destination pool and keep those that are not in
    `excluded_per_src[src]`.
    """
    device = pos_src.device
    src_rep = pos_src.repeat_interleave(num_neg)
    rand_dst = torch.randint(0, num_dst_nodes, (src_rep.size(0),), device=device)

    if excluded_per_src is not None:
        # Replace any drawn negative that is actually a known positive
        for retry in range(5):
            collisions = torch.zeros_like(rand_dst, dtype=torch.bool)
            for i, src_id in enumerate(src_rep.tolist()):
                if rand_dst[i].item() in excluded_per_src.get(src_id, set()):
                    collisions[i] = True
            if not collisions.any():
                break
            rand_dst[collisions] = torch.randint(
                0, num_dst_nodes, (collisions.sum(),), device=device
            )

    return src_rep, rand_dst
