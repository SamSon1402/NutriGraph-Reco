"""Tabular data loader. Returns typed pandas DataFrames."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class TableBundle:
    consumers: pd.DataFrame
    products: pd.DataFrame
    ingredients: pd.DataFrame
    nutrients: pd.DataFrame
    recipes: pd.DataFrame
    product_ingredients: pd.DataFrame
    purchases: pd.DataFrame
    ratings: pd.DataFrame


def load_tables(data_dir: str | Path = "data/raw") -> TableBundle:
    p = Path(data_dir)
    consumers = pd.read_csv(p / "consumers.csv")
    products = pd.read_csv(p / "products.csv")
    ingredients = pd.read_csv(p / "ingredients.csv")
    nutrients = pd.read_csv(p / "nutrients.csv")
    recipes = pd.read_csv(p / "recipes.csv")
    product_ingredients = pd.read_csv(p / "product_ingredients.csv")
    purchases = pd.read_csv(p / "consumer_purchases.csv",
                             parse_dates=["timestamp"])
    ratings = pd.read_csv(p / "consumer_recipe_ratings.csv",
                            parse_dates=["viewed_at"])

    # Type cleanup
    for col in ("has_children", "has_dog", "has_cat", "marketing_consent"):
        if col in consumers.columns:
            consumers[col] = consumers[col].astype(bool)
    consumers["registration_date"] = pd.to_datetime(consumers["registration_date"])

    for col in ("is_organic", "is_vegan", "is_gluten_free", "is_lactose_free"):
        if col in products.columns:
            products[col] = products[col].astype(bool)
    products["launch_date"] = pd.to_datetime(products["launch_date"])

    for col in ("is_vegan", "is_gluten_free", "is_lactose_free"):
        if col in recipes.columns:
            recipes[col] = recipes[col].astype(bool)

    purchases["promotion_applied"] = purchases["promotion_applied"].astype(bool)

    return TableBundle(
        consumers=consumers,
        products=products,
        ingredients=ingredients,
        nutrients=nutrients,
        recipes=recipes,
        product_ingredients=product_ingredients,
        purchases=purchases,
        ratings=ratings,
    )
