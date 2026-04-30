"""
Heterogeneous GraphSAGE model for the NutriGraph knowledge graph.

Architecture
    1.  Per-node-type linear projection from raw features → hidden_dim.
    2.  N stacked HeteroConv layers (SAGE on every edge type).
    3.  Two output heads:
            - Link predictor (consumer ↔ product) — primary objective.
            - Co-recommendation head (product ↔ product similarity) — auxiliary.

The model is trained with binary cross-entropy on observed vs. negative
edges, sampled per epoch.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv


# Edge types we expect on the graph.  Defined here so the model owns its
# own assumptions and can be sanity-checked at construction time.
EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("consumer",  "purchases",        "product"),
    ("product",   "rev_purchases",     "consumer"),
    ("consumer",  "rated",             "recipe"),
    ("recipe",    "rev_rated",         "consumer"),
    ("product",   "contains",          "ingredient"),
    ("ingredient","rev_contains",      "product"),
    ("ingredient","has_nutrient",      "nutrient"),
    ("nutrient",  "rev_has_nutrient",  "ingredient"),
    ("recipe",    "uses_product",      "product"),
    ("product",   "rev_uses_product",  "recipe"),
    ("product",   "similar_to",        "product"),
]

NODE_TYPES = ["consumer", "product", "ingredient", "nutrient", "recipe"]


class NutriGraphGNN(nn.Module):
    def __init__(
        self,
        feat_dims: Dict[str, int],
        hidden_dim: int = 96,
        num_layers: int = 3,
        dropout: float = 0.25,
        aggr: str = "sum",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # Per-type input projection
        self.input_proj = nn.ModuleDict({
            ntype: nn.Linear(feat_dims[ntype], hidden_dim)
            for ntype in NODE_TYPES
        })

        # Stacked HeteroConv layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                etype: SAGEConv((-1, -1), hidden_dim, aggr="mean")
                for etype in EDGE_TYPES
            }, aggr=aggr)
            self.convs.append(conv)

        # Layer norms per node type
        self.layer_norms = nn.ModuleList([
            nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in NODE_TYPES})
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        # Initial projection
        h_dict = {nt: self.input_proj[nt](x) for nt, x in x_dict.items()}

        # Message passing
        for conv, lns in zip(self.convs, self.layer_norms):
            h_new = conv(h_dict, edge_index_dict)
            # Residual + LN + activation per type
            out = {}
            for nt, h in h_new.items():
                if nt in h_dict and h_dict[nt].shape == h.shape:
                    h = h + h_dict[nt]
                h = lns[nt](h)
                h = F.gelu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                out[nt] = h
            # Pass through any node types that didn't receive messages
            for nt in h_dict:
                if nt not in out:
                    out[nt] = h_dict[nt]
            h_dict = out

        return h_dict


class LinkPredictor(nn.Module):
    """Small MLP that scores (src, dst) embedding pairs."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, 1)

    def forward(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_src, z_dst], dim=-1)
        z = F.gelu(self.lin1(z))
        return self.lin2(z).squeeze(-1)


class NutriGraphRecoModel(nn.Module):
    """End-to-end module: encoder + link predictor."""
    def __init__(
        self,
        feat_dims: Dict[str, int],
        hidden_dim: int = 96,
        num_layers: int = 3,
        dropout: float = 0.25,
        aggr: str = "sum",
    ):
        super().__init__()
        self.encoder = NutriGraphGNN(feat_dims, hidden_dim, num_layers, dropout, aggr)
        self.link_predictor = LinkPredictor(hidden_dim)
        self.feat_dims = feat_dims
        self.hidden_dim = hidden_dim

    def encode(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        return self.encoder(data.x_dict, data.edge_index_dict)

    def predict_consumer_product(
        self,
        z_dict: Dict[str, torch.Tensor],
        consumer_idx: torch.Tensor,
        product_idx: torch.Tensor,
    ) -> torch.Tensor:
        z_c = z_dict["consumer"][consumer_idx]
        z_p = z_dict["product"][product_idx]
        return self.link_predictor(z_c, z_p)
