"""
Recommendation engine.

Given a trained model + the underlying tables, produce:

    1. recommend_for_consumer(consumer_id, k)
            personalised top-K product list, with constraint filtering.
    2. find_substitutes(product_id, k, constraint_overrides=...)
            content + nutrient-similar alternatives — for "find a healthier
            KitKat" type queries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import torch

from ..data.loader import TableBundle
from ..graph.builder import GraphArtifacts
from ..models.hetero_gnn import NutriGraphRecoModel
from .filters import (
    ConsumerConstraints,
    filter_by_health_objectives,
    parse_constraints,
    violates_constraints,
)


@dataclass
class Recommendation:
    product_id: str
    name: str
    brand: str
    category: str
    score: float
    nutri_score: str
    rationale: str


class NutriGraphRecommender:
    def __init__(
        self,
        model: NutriGraphRecoModel,
        artifacts: GraphArtifacts,
        tables: TableBundle,
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.artifacts = artifacts
        self.tables = tables
        self.device = device
        # Pre-compute embeddings once
        with torch.no_grad():
            self._z_dict = self.model.encode(artifacts.data.to(device))
        self._z_consumer = self._z_dict["consumer"].cpu().numpy()
        self._z_product = self._z_dict["product"].cpu().numpy()
        # FAISS index over product embeddings for substitution search
        d = self._z_product.shape[1]
        self._faiss = faiss.IndexFlatIP(d)
        z_norm = self._z_product / (np.linalg.norm(self._z_product, axis=1, keepdims=True) + 1e-9)
        self._faiss.add(z_norm.astype(np.float32))

        self._consumer_idx = artifacts.features.consumer_idx
        self._product_idx = artifacts.features.product_idx
        self._product_id_by_int = {v: k for k, v in self._product_idx.items()}
        self._purchases_by_consumer = (
            tables.purchases.groupby("consumer_id")["product_id"].agg(set).to_dict()
        )

    # ------------------------------------------------------------------
    def recommend_for_consumer(
        self,
        consumer_id: str,
        k: int = 12,
        enforce_constraints: bool = True,
        already_purchased_strategy: str = "exclude",  # exclude | demote | include
    ) -> List[Recommendation]:
        if consumer_id not in self._consumer_idx:
            raise KeyError(f"unknown consumer_id {consumer_id}")
        c_int = self._consumer_idx[consumer_id]
        c_emb = self._z_consumer[c_int]
        # Score = link predictor over all products
        c_t = torch.from_numpy(c_emb).unsqueeze(0).expand(self._z_product.shape[0], -1).to(self.device)
        p_t = torch.from_numpy(self._z_product).to(self.device)
        with torch.no_grad():
            scores = self.model.link_predictor(c_t, p_t).cpu().numpy()

        # Already-purchased handling
        bought = self._purchases_by_consumer.get(consumer_id, set())
        bought_ints = {self._product_idx[p] for p in bought if p in self._product_idx}
        if already_purchased_strategy == "exclude":
            for b in bought_ints:
                scores[b] = -np.inf
        elif already_purchased_strategy == "demote":
            for b in bought_ints:
                scores[b] -= 1.0

        # Pull consumer constraints
        c_row = self.tables.consumers[self.tables.consumers.consumer_id == consumer_id].iloc[0]
        constraints = parse_constraints(c_row)

        # Sort, then apply constraint filter while greedily taking top items
        order = np.argsort(-scores)
        out: List[Recommendation] = []
        for idx in order:
            if len(out) >= k:
                break
            if scores[idx] == -np.inf:
                continue
            pid = self._product_id_by_int[idx]
            prod = self.tables.products[self.tables.products.product_id == pid].iloc[0]
            if enforce_constraints and violates_constraints(
                prod, constraints, self.tables.product_ingredients, self.tables.ingredients
            ):
                continue
            out.append(Recommendation(
                product_id=pid,
                name=prod.get("name", ""),
                brand=prod.get("brand", ""),
                category=prod.get("category", ""),
                nutri_score=str(prod.get("nutri_score", "")),
                score=float(scores[idx]),
                rationale=self._build_rationale(c_row, prod, constraints),
            ))
        return out

    # ------------------------------------------------------------------
    def find_substitutes(
        self,
        product_id: str,
        k: int = 8,
        max_sugars_g_100g: Optional[float] = None,
        max_salt_g_100g: Optional[float] = None,
        max_sat_fat_g_100g: Optional[float] = None,
        require_nutri_score: Optional[List[str]] = None,
        same_category: bool = True,
    ) -> List[Recommendation]:
        if product_id not in self._product_idx:
            raise KeyError(f"unknown product_id {product_id}")
        p_int = self._product_idx[product_id]
        z = self._z_product[p_int].reshape(1, -1).astype(np.float32)
        z = z / (np.linalg.norm(z) + 1e-9)
        # Search a wider pool than k since we'll filter
        D, I = self._faiss.search(z, k * 8 + 1)
        I = I[0].tolist(); D = D[0].tolist()

        target = self.tables.products[self.tables.products.product_id == product_id].iloc[0]
        candidates = self.tables.products[
            self.tables.products.product_id.isin(
                [self._product_id_by_int[i] for i in I if i != p_int]
            )
        ]
        if same_category:
            candidates = candidates[candidates.category == target.category]
        candidates = filter_by_health_objectives(
            candidates,
            ConsumerConstraints("omnivore", set(), set()),
            max_sugars_g_100g=max_sugars_g_100g,
            max_salt_g_100g=max_salt_g_100g,
            max_sat_fat_g_100g=max_sat_fat_g_100g,
            require_nutri_score=require_nutri_score,
        )

        # Re-score by similarity (D)
        sim_lookup = {self._product_id_by_int[i]: d for i, d in zip(I, D)}
        candidates = candidates.assign(_sim=candidates.product_id.map(sim_lookup))
        candidates = candidates.sort_values("_sim", ascending=False).head(k)

        out: List[Recommendation] = []
        for _, row in candidates.iterrows():
            out.append(Recommendation(
                product_id=row.product_id,
                name=row.get("name", ""),
                brand=row.get("brand", ""),
                category=row.get("category", ""),
                nutri_score=str(row.get("nutri_score", "")),
                score=float(row._sim),
                rationale=self._diff_rationale(target, row),
            ))
        return out

    # ------------------------------------------------------------------
    def _build_rationale(self, c_row: pd.Series, prod: pd.Series,
                          constraints: ConsumerConstraints) -> str:
        bits = []
        segs = (c_row.get("latent_segments") or "").split(";")
        if "coffee_loyalist" in segs and prod.category == "Coffee":
            bits.append("matches coffee preference")
        if "health_conscious" in segs and prod.nutri_score in ("A", "B"):
            bits.append(f"nutri-score {prod.nutri_score}")
        if "parent_with_young_children" in segs and prod.category == "Infant Nutrition":
            bits.append("infant-nutrition relevance")
        if "pet_owner_dog" in segs and prod.category == "Pet Care":
            bits.append("dog food")
        if "pet_owner_cat" in segs and prod.category == "Pet Care":
            bits.append("cat food")
        if "diabetes_type2" in constraints.health_conditions \
                and float(prod.get("sugars_g_100g") or 0) < 8:
            bits.append("low sugar")
        if "hypertension" in constraints.health_conditions \
                and float(prod.get("salt_g_100g") or 0) < 0.6:
            bits.append("low salt")
        if not bits:
            bits.append(f"category {prod.category}")
        return " · ".join(bits)

    def _diff_rationale(self, target: pd.Series, candidate: pd.Series) -> str:
        bits = []
        for col, label in [
            ("sugars_g_100g", "sugar"),
            ("salt_g_100g",   "salt"),
            ("sat_fat_g_100g","sat. fat"),
        ]:
            t_val = float(target.get(col) or 0)
            c_val = float(candidate.get(col) or 0)
            if t_val > 0 and c_val < t_val * 0.85:
                bits.append(f"{(1 - c_val / t_val) * 100:.0f}% less {label}")
        if str(candidate.get("nutri_score")) < str(target.get("nutri_score")):
            bits.append(f"better nutri-score ({candidate.nutri_score} vs {target.nutri_score})")
        if not bits:
            bits.append("nutritionally comparable")
        return " · ".join(bits)


def load_recommender(
    ckpt_path: str,
    artifacts: GraphArtifacts,
    tables: TableBundle,
    device: str = "cpu",
) -> NutriGraphRecommender:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = NutriGraphRecoModel(
        feat_dims=state["feat_dims"],
        hidden_dim=state["cfg"]["model"]["hidden_dim"],
        num_layers=state["cfg"]["model"]["num_layers"],
        dropout=state["cfg"]["model"]["dropout"],
        aggr=state["cfg"]["model"]["aggr"],
    )
    model.load_state_dict(state["model_state"])
    return NutriGraphRecommender(model, artifacts, tables, device=device)
