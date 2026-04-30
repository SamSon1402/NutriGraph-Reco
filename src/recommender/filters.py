"""
Hard filters applied on top of GNN scores to enforce dietary, allergen,
and health constraints before serving recommendations.

The model is allowed to learn soft preferences from data, but anything
the consumer has *declared* should never be violated — that's a business
guarantee, not an ML output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Set

import numpy as np
import pandas as pd


@dataclass
class ConsumerConstraints:
    dietary_pattern: str
    health_conditions: Set[str]
    avoid_allergens: Set[str]


def parse_constraints(consumer_row: pd.Series) -> ConsumerConstraints:
    diet = str(consumer_row.get("dietary_pattern", "omnivore"))
    raw = consumer_row.get("health_conditions") or ""
    conds = set(str(raw).split(";")) - {""}
    allergens = set()
    if "lactose_intolerant" in conds:
        allergens.add("milk")
    if "gluten_sensitive" in conds:
        allergens.add("gluten")
    return ConsumerConstraints(
        dietary_pattern=diet,
        health_conditions=conds,
        avoid_allergens=allergens,
    )


def violates_constraints(
    product: pd.Series,
    constraints: ConsumerConstraints,
    product_ingredients: pd.DataFrame,
    ingredients: pd.DataFrame,
) -> bool:
    """Return True if the product breaks a hard rule for this consumer."""
    diet = constraints.dietary_pattern
    if diet == "vegan" and not bool(product.get("is_vegan", False)):
        return True
    if diet == "vegetarian":
        # Any animal-origin ingredient (other than dairy/egg) disqualifies
        ings = product_ingredients[product_ingredients.product_id == product.product_id]
        if len(ings):
            origins = ingredients.set_index("ingredient_id").loc[
                ings.ingredient_id, "origin"
            ]
            cats = ingredients.set_index("ingredient_id").loc[
                ings.ingredient_id, "category"
            ]
            if any((origins == "animal") & (~cats.isin(["dairy", "egg"]))):
                return True

    if "lactose_intolerant" in constraints.health_conditions \
            and not bool(product.get("is_lactose_free", False)):
        # Soft-block only if the ingredient list includes a dairy item
        ings = product_ingredients[product_ingredients.product_id == product.product_id]
        if len(ings):
            cats = ingredients.set_index("ingredient_id").loc[
                ings.ingredient_id, "category"
            ]
            if (cats == "dairy").any():
                return True

    if "gluten_sensitive" in constraints.health_conditions \
            and not bool(product.get("is_gluten_free", False)):
        ings = product_ingredients[product_ingredients.product_id == product.product_id]
        if len(ings):
            allergen_types = ingredients.set_index("ingredient_id").loc[
                ings.ingredient_id, "allergen_type"
            ]
            if (allergen_types == "gluten").any():
                return True

    return False


def filter_by_health_objectives(
    products: pd.DataFrame,
    constraints: ConsumerConstraints,
    max_sugars_g_100g: float | None = None,
    max_salt_g_100g: float | None = None,
    max_sat_fat_g_100g: float | None = None,
    min_protein_g_100g: float | None = None,
    require_nutri_score: Iterable[str] | None = None,
) -> pd.DataFrame:
    out = products.copy()
    # Auto-tighten thresholds based on declared health conditions
    if "diabetes_type2" in constraints.health_conditions and max_sugars_g_100g is None:
        max_sugars_g_100g = 15.0
    if "hypertension" in constraints.health_conditions and max_salt_g_100g is None:
        max_salt_g_100g = 1.2
    if "high_cholesterol" in constraints.health_conditions and max_sat_fat_g_100g is None:
        max_sat_fat_g_100g = 6.0

    if max_sugars_g_100g is not None:
        out = out[out.sugars_g_100g.fillna(0) <= max_sugars_g_100g]
    if max_salt_g_100g is not None:
        out = out[out.salt_g_100g.fillna(0) <= max_salt_g_100g]
    if max_sat_fat_g_100g is not None:
        out = out[out.sat_fat_g_100g.fillna(0) <= max_sat_fat_g_100g]
    if min_protein_g_100g is not None:
        out = out[out.protein_g_100g.fillna(0) >= min_protein_g_100g]
    if require_nutri_score is not None:
        out = out[out.nutri_score.isin(set(require_nutri_score))]
    return out
