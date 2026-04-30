"""
Build a PyTorch Geometric HeteroData object from the synthetic tables.

Node types
    consumer, product, ingredient, nutrient, recipe

Edge types
    (consumer,   purchases,    product)         + reverse
    (consumer,   rated,        recipe)          + reverse
    (product,    contains,     ingredient)      + reverse
    (ingredient, has_nutrient, nutrient)        + reverse
    (recipe,    uses_product,  product)         + reverse
    (product,    similar_to,   product)         (k-NN on nutrition feats)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch_geometric.data import HeteroData

from ..data.features import FeatureBundle, build_features
from ..data.loader import TableBundle


@dataclass
class GraphArtifacts:
    data: HeteroData
    features: FeatureBundle


def build_hetero_graph(
    tables: TableBundle,
    product_similarity_top_k: int = 8,
    add_product_product_similarity: bool = True,
) -> GraphArtifacts:
    feats = build_features(tables)
    data = HeteroData()

    # ------- node feature tensors -----------------------------------
    data["consumer"].x   = torch.from_numpy(feats.consumer)
    data["product"].x    = torch.from_numpy(feats.product)
    data["ingredient"].x = torch.from_numpy(feats.ingredient)
    data["nutrient"].x   = torch.from_numpy(feats.nutrient)
    data["recipe"].x     = torch.from_numpy(feats.recipe)

    # Node count attributes
    data["consumer"].num_nodes   = feats.consumer.shape[0]
    data["product"].num_nodes    = feats.product.shape[0]
    data["ingredient"].num_nodes = feats.ingredient.shape[0]
    data["nutrient"].num_nodes   = feats.nutrient.shape[0]
    data["recipe"].num_nodes     = feats.recipe.shape[0]

    # ------- consumer → product (purchases) -------------------------
    pur_src, pur_dst, pur_attr = _purchases_edges(tables.purchases,
                                                    feats.consumer_idx,
                                                    feats.product_idx)
    data["consumer", "purchases", "product"].edge_index = pur_src
    data["consumer", "purchases", "product"].edge_attr  = pur_attr
    data["product", "rev_purchases", "consumer"].edge_index = pur_dst

    # ------- consumer → recipe (rated) ------------------------------
    rat_src, rat_dst, rat_attr = _ratings_edges(tables.ratings,
                                                  feats.consumer_idx,
                                                  feats.recipe_idx)
    data["consumer", "rated", "recipe"].edge_index = rat_src
    data["consumer", "rated", "recipe"].edge_attr  = rat_attr
    data["recipe", "rev_rated", "consumer"].edge_index = rat_dst

    # ------- product → ingredient (contains) ------------------------
    pi_src, pi_dst, pi_attr = _product_ingredient_edges(tables.product_ingredients,
                                                         feats.product_idx,
                                                         feats.ingredient_idx)
    data["product", "contains", "ingredient"].edge_index = pi_src
    data["product", "contains", "ingredient"].edge_attr  = pi_attr
    data["ingredient", "rev_contains", "product"].edge_index = pi_dst

    # ------- ingredient → nutrient (has_nutrient) -------------------
    in_src, in_dst, in_attr = _ingredient_nutrient_edges(tables.ingredients,
                                                          tables.nutrients,
                                                          feats.ingredient_idx,
                                                          feats.nutrient_idx)
    data["ingredient", "has_nutrient", "nutrient"].edge_index = in_src
    data["ingredient", "has_nutrient", "nutrient"].edge_attr  = in_attr
    data["nutrient", "rev_has_nutrient", "ingredient"].edge_index = in_dst

    # ------- recipe → product (uses_product) -----------------------
    rp_src, rp_dst = _recipe_product_edges(tables.recipes, feats.recipe_idx, feats.product_idx)
    data["recipe", "uses_product", "product"].edge_index = rp_src
    data["product", "rev_uses_product", "recipe"].edge_index = rp_dst

    # ------- product → product (k-NN similarity) -------------------
    if add_product_product_similarity:
        pp_src = _product_similarity_edges(feats.product, k=product_similarity_top_k)
        data["product", "similar_to", "product"].edge_index = pp_src

    return GraphArtifacts(data=data, features=feats)


# ----------------------------------------------------------------------
#  Edge constructors
# ----------------------------------------------------------------------
def _purchases_edges(
    purchases: pd.DataFrame,
    c_idx: Dict[str, int],
    p_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = purchases[purchases.consumer_id.isin(c_idx)
                     & purchases.product_id.isin(p_idx)].copy()
    src = rows.consumer_id.map(c_idx).values
    dst = rows.product_id.map(p_idx).values
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)

    # Edge features: aggregate by (consumer, product) — purchases are weighted
    # multi-edges; instead we deduplicate and store frequency + recency.
    agg = rows.groupby(["consumer_id", "product_id"]).agg(
        freq=("timestamp", "count"),
        last_ts=("timestamp", "max"),
        avg_qty=("quantity", "mean"),
        promo_rate=("promotion_applied", "mean"),
    ).reset_index()

    # Recency in days (relative to max ts in the table)
    max_ts = pd.to_datetime(rows.timestamp).max()
    agg["recency_days"] = (max_ts - pd.to_datetime(agg.last_ts)).dt.days
    edge_attr = torch.tensor(agg[["freq", "avg_qty", "promo_rate", "recency_days"]].values,
                              dtype=torch.float32)

    # Now align indices to the deduplicated (consumer, product) edges
    src_d = agg.consumer_id.map(c_idx).values
    dst_d = agg.product_id.map(p_idx).values
    edge_index = torch.tensor(np.stack([src_d, dst_d]), dtype=torch.long)
    rev_edge_index = torch.tensor(np.stack([dst_d, src_d]), dtype=torch.long)
    return edge_index, rev_edge_index, edge_attr


def _ratings_edges(
    ratings: pd.DataFrame,
    c_idx: Dict[str, int],
    r_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = ratings[ratings.consumer_id.isin(c_idx)
                   & ratings.recipe_id.isin(r_idx)].copy()
    src = rows.consumer_id.map(c_idx).values
    dst = rows.recipe_id.map(r_idx).values
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    rev_edge_index = torch.tensor(np.stack([dst, src]), dtype=torch.long)
    edge_attr = torch.tensor(
        rows[["rating", "cooked", "product_overlap"]].values, dtype=torch.float32
    )
    return edge_index, rev_edge_index, edge_attr


def _product_ingredient_edges(
    pi: pd.DataFrame,
    p_idx: Dict[str, int],
    i_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = pi[pi.product_id.isin(p_idx) & pi.ingredient_id.isin(i_idx)]
    src = rows.product_id.map(p_idx).values
    dst = rows.ingredient_id.map(i_idx).values
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    rev_edge_index = torch.tensor(np.stack([dst, src]), dtype=torch.long)
    edge_attr = torch.tensor(
        rows[["quantity_per_100g", "order_position"]].values, dtype=torch.float32
    )
    return edge_index, rev_edge_index, edge_attr


# Per-100g nutrient amount for each (ingredient, nutrient).  Built from the
# ingredients reference table — only the nutrients we have columns for.
_INGREDIENT_NUTRIENT_COLS = [
    ("energy_kcal",      "Energy"),
    ("protein_g",        "Protein"),
    ("fat_g",            "Total Fat"),
    ("sat_fat_g",        "Saturated Fat"),
    ("carbs_g",          "Carbohydrates"),
    ("sugars_g",         "Sugars"),
    ("fiber_g",          "Fiber"),
    ("salt_g",           "Salt"),
    ("calcium_mg",       "Calcium"),
    ("iron_mg",          "Iron"),
    ("sodium_mg",        "Sodium"),
]


def _ingredient_nutrient_edges(
    ingredients: pd.DataFrame,
    nutrients: pd.DataFrame,
    i_idx: Dict[str, int],
    n_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    name_to_id = dict(zip(nutrients["name"], nutrients["nutrient_id"]))
    rows = []
    for _, ing in ingredients.iterrows():
        for col, nutri_name in _INGREDIENT_NUTRIENT_COLS:
            amount = ing.get(col, 0)
            if pd.isna(amount) or amount == 0:
                continue
            nid = name_to_id.get(nutri_name)
            if nid is None:
                continue
            rows.append({
                "ingredient_id": ing.ingredient_id,
                "nutrient_id":   nid,
                "amount":        float(amount),
            })
    df = pd.DataFrame(rows)
    src = df.ingredient_id.map(i_idx).values
    dst = df.nutrient_id.map(n_idx).values
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    rev_edge_index = torch.tensor(np.stack([dst, src]), dtype=torch.long)
    edge_attr = torch.tensor(df[["amount"]].values, dtype=torch.float32)
    return edge_index, rev_edge_index, edge_attr


def _recipe_product_edges(
    recipes: pd.DataFrame,
    r_idx: Dict[str, int],
    p_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    pairs = []
    for _, r in recipes.iterrows():
        for pid in str(r.product_ids or "").split(";"):
            if pid and pid in p_idx and r.recipe_id in r_idx:
                pairs.append((r_idx[r.recipe_id], p_idx[pid]))
    if not pairs:
        return (torch.empty(2, 0, dtype=torch.long),
                torch.empty(2, 0, dtype=torch.long))
    arr = np.array(pairs).T
    edge_index = torch.tensor(arr, dtype=torch.long)
    rev_edge_index = torch.tensor(arr[[1, 0]], dtype=torch.long)
    return edge_index, rev_edge_index


def _product_similarity_edges(features: np.ndarray, k: int = 8) -> torch.Tensor:
    """Sparse k-NN graph on product features (cosine similarity)."""
    sims = cosine_similarity(features)
    np.fill_diagonal(sims, -np.inf)
    top_k = np.argpartition(-sims, kth=k, axis=1)[:, :k]
    src_list = np.repeat(np.arange(features.shape[0]), k)
    dst_list = top_k.flatten()
    return torch.tensor(np.stack([src_list, dst_list]), dtype=torch.long)
