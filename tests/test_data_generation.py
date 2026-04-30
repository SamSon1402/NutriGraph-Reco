"""Smoke tests for the synthetic data generator."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.generate import generate_dataset
from src.data.loader import load_tables


@pytest.fixture(scope="module")
def small_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        paths = generate_dataset(
            out_dir=tmp,
            num_consumers=200,
            num_recipes=80,
            avg_purchases_per_consumer=10,
            recipe_view_rate=0.3,
            seed=7,
        )
        bundle = load_tables(tmp)
        yield bundle, paths


def test_all_tables_non_empty(small_dataset):
    b, _ = small_dataset
    assert len(b.consumers) == 200
    assert len(b.products) > 100
    assert len(b.purchases) > 500
    assert len(b.recipes) == 80
    assert len(b.product_ingredients) > 0
    assert len(b.ingredients) > 0
    assert len(b.nutrients) >= 15


def test_referential_integrity(small_dataset):
    b, _ = small_dataset
    pids = set(b.products.product_id)
    cids = set(b.consumers.consumer_id)
    iids = set(b.ingredients.ingredient_id)
    rids = set(b.recipes.recipe_id)

    assert b.purchases.product_id.isin(pids).all()
    assert b.purchases.consumer_id.isin(cids).all()
    assert b.product_ingredients.product_id.isin(pids).all()
    assert b.product_ingredients.ingredient_id.isin(iids).all()
    assert b.ratings.consumer_id.isin(cids).all()
    assert b.ratings.recipe_id.isin(rids).all()


def test_product_nutrition_recomputed(small_dataset):
    b, _ = small_dataset
    # Every product should have non-null energy after the recompute step
    assert b.products.energy_kcal_100g.notna().all()
    # No negative values, max within plausible food range
    assert (b.products.energy_kcal_100g >= 0).all()
    assert (b.products.energy_kcal_100g <= 950).all()


def test_segment_signal_present(small_dataset):
    """Pet owners should buy disproportionately more pet care."""
    b, _ = small_dataset
    pet_owners = b.consumers[
        b.consumers.latent_segments.str.contains("pet_owner", na=False)
    ].consumer_id
    non_owners = b.consumers[
        ~b.consumers.latent_segments.str.contains("pet_owner", na=False)
    ].consumer_id
    pet_share_owners = (
        b.purchases.merge(b.products[["product_id", "category"]], on="product_id")
        .pipe(lambda d: d[d.consumer_id.isin(pet_owners)])
        .pipe(lambda d: (d.category == "Pet Care").mean())
    )
    pet_share_non = (
        b.purchases.merge(b.products[["product_id", "category"]], on="product_id")
        .pipe(lambda d: d[d.consumer_id.isin(non_owners)])
        .pipe(lambda d: (d.category == "Pet Care").mean())
    )
    assert pet_share_owners > pet_share_non * 4, \
        f"signal too weak: owners={pet_share_owners:.3f} vs non={pet_share_non:.3f}"
