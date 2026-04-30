"""
Feature engineering: turn the raw CSV columns into numeric tensors that the
HeteroGNN consumes.

Outputs deterministic, fixed-width feature matrices keyed by the integer
node IDs assigned in `graph/builder.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class FeatureBundle:
    consumer: np.ndarray            # [num_consumers, F_c]
    product: np.ndarray             # [num_products,  F_p]
    ingredient: np.ndarray          # [num_ingredients, F_i]
    nutrient: np.ndarray            # [num_nutrients, F_n]
    recipe: np.ndarray              # [num_recipes,  F_r]
    consumer_idx: Dict[str, int]
    product_idx: Dict[str, int]
    ingredient_idx: Dict[str, int]
    nutrient_idx: Dict[str, int]
    recipe_idx: Dict[str, int]


# ----------------------------------------------------------------------
def encode_consumers(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
    df = df.reset_index(drop=True).copy()
    idx = {cid: i for i, cid in enumerate(df["consumer_id"])}

    # Numeric features
    age = df["age"].values.reshape(-1, 1).astype(np.float32)
    household = df["household_size"].values.reshape(-1, 1).astype(np.float32)

    # Age bucket one-hot (5 buckets)
    bucket = np.digitize(df["age"].values, [25, 35, 50, 65]).astype(int)
    age_oh = np.eye(5, dtype=np.float32)[bucket]

    # Categorical one-hots
    income_oh = pd.get_dummies(df["income_bracket"], prefix="inc").reindex(
        columns=["inc_low", "inc_medium", "inc_high", "inc_premium"], fill_value=0
    ).values.astype(np.float32)

    diet_cats = ["omnivore", "flexitarian", "pescatarian", "vegetarian", "vegan", "halal"]
    diet_oh = pd.get_dummies(df["dietary_pattern"], prefix="diet").reindex(
        columns=[f"diet_{d}" for d in diet_cats], fill_value=0
    ).values.astype(np.float32)

    # Boolean flags
    flags = df[["has_children", "has_dog", "has_cat", "marketing_consent"]].astype(np.float32).values

    # Health-condition multi-hot
    cond_cols = ["diabetes_type2", "hypertension", "lactose_intolerant",
                  "gluten_sensitive", "high_cholesterol", "obesity"]
    conds = np.zeros((len(df), len(cond_cols)), dtype=np.float32)
    for i, row in df.iterrows():
        c_set = set((row.get("health_conditions") or "").split(";")) - {""}
        for j, c in enumerate(cond_cols):
            if c in c_set:
                conds[i, j] = 1.0

    activity_oh = pd.get_dummies(df["activity_level"], prefix="act").reindex(
        columns=["act_sedentary", "act_moderate", "act_active"], fill_value=0
    ).values.astype(np.float32)

    feats = np.hstack([
        StandardScaler().fit_transform(np.hstack([age, household])),
        age_oh, income_oh, diet_oh, flags, conds, activity_oh,
    ]).astype(np.float32)
    return feats, idx


# ----------------------------------------------------------------------
def encode_products(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
    df = df.reset_index(drop=True).copy()
    idx = {pid: i for i, pid in enumerate(df["product_id"])}

    # Per-100g nutritional features
    nutri_cols = ["energy_kcal_100g", "protein_g_100g", "fat_g_100g",
                   "sat_fat_g_100g", "carbs_g_100g", "sugars_g_100g",
                   "fiber_g_100g", "salt_g_100g"]
    nutri = df[nutri_cols].fillna(0).values.astype(np.float32)
    nutri_scaled = StandardScaler().fit_transform(nutri)

    # Price & size
    price = df[["unit_price_eur", "size_grams"]].fillna(0).values.astype(np.float32)
    price_scaled = StandardScaler().fit_transform(price)

    # Category one-hot
    cat_cols = ["Coffee", "Confectionery", "Culinary",
                  "Infant Nutrition", "Pet Care", "Health Science"]
    cat_oh = pd.get_dummies(df["category"]).reindex(columns=cat_cols, fill_value=0)
    cat_oh = cat_oh.values.astype(np.float32)

    # Nutri-score one-hot (A-E + N/A)
    ns_cols = ["A", "B", "C", "D", "E", "N/A"]
    ns_oh = pd.get_dummies(df["nutri_score"]).reindex(columns=ns_cols, fill_value=0)
    ns_oh = ns_oh.values.astype(np.float32)

    # Boolean flags
    flags = df[["is_organic", "is_vegan", "is_gluten_free", "is_lactose_free"]].astype(np.float32).values

    feats = np.hstack([nutri_scaled, price_scaled, cat_oh, ns_oh, flags]).astype(np.float32)
    return feats, idx


# ----------------------------------------------------------------------
def encode_ingredients(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
    df = df.reset_index(drop=True).copy()
    idx = {iid: i for i, iid in enumerate(df["ingredient_id"])}
    nutri_cols = ["energy_kcal", "protein_g", "fat_g", "carbs_g",
                   "sugars_g", "fiber_g", "salt_g"]
    nutri = StandardScaler().fit_transform(
        df[nutri_cols].fillna(0).values.astype(np.float32)
    )
    is_allergen = df["is_allergen"].astype(np.float32).values.reshape(-1, 1)
    feats = np.hstack([nutri, is_allergen]).astype(np.float32)
    return feats, idx


# ----------------------------------------------------------------------
def encode_nutrients(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
    df = df.reset_index(drop=True).copy()
    idx = {nid: i for i, nid in enumerate(df["nutrient_id"])}
    rdi = df[["rdi"]].values.astype(np.float32)
    rdi_scaled = StandardScaler().fit_transform(rdi)
    classes = ["macro", "micro", "energy", "fibre", "salt"]
    cls_oh = pd.get_dummies(df["nutrient_class"]).reindex(
        columns=classes, fill_value=0
    ).values.astype(np.float32)
    feats = np.hstack([rdi_scaled, cls_oh]).astype(np.float32)
    return feats, idx


# ----------------------------------------------------------------------
def encode_recipes(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
    df = df.reset_index(drop=True).copy()
    idx = {rid: i for i, rid in enumerate(df["recipe_id"])}

    times = df[["prep_time_min", "cook_time_min", "kcal_per_serving",
                  "servings", "num_products"]].fillna(0).values.astype(np.float32)
    times_scaled = StandardScaler().fit_transform(times)

    meal_cats = ["breakfast", "lunch", "dinner", "snack", "dessert"]
    meal_oh = pd.get_dummies(df["meal_type"]).reindex(
        columns=meal_cats, fill_value=0
    ).values.astype(np.float32)

    diff_cats = ["easy", "medium", "hard"]
    diff_oh = pd.get_dummies(df["difficulty"]).reindex(
        columns=diff_cats, fill_value=0
    ).values.astype(np.float32)

    flags = df[["is_vegan", "is_gluten_free", "is_lactose_free"]].astype(np.float32).values
    feats = np.hstack([times_scaled, meal_oh, diff_oh, flags]).astype(np.float32)
    return feats, idx


# ----------------------------------------------------------------------
def build_features(bundle) -> FeatureBundle:
    c_feat, c_idx = encode_consumers(bundle.consumers)
    p_feat, p_idx = encode_products(bundle.products)
    i_feat, i_idx = encode_ingredients(bundle.ingredients)
    n_feat, n_idx = encode_nutrients(bundle.nutrients)
    r_feat, r_idx = encode_recipes(bundle.recipes)
    return FeatureBundle(
        consumer=c_feat,
        product=p_feat,
        ingredient=i_feat,
        nutrient=n_feat,
        recipe=r_feat,
        consumer_idx=c_idx,
        product_idx=p_idx,
        ingredient_idx=i_idx,
        nutrient_idx=n_idx,
        recipe_idx=r_idx,
    )
