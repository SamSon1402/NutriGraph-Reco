"""Smoke tests for the heterogeneous graph builder."""
from __future__ import annotations

import tempfile

import pytest
import torch

from src.data.generate import generate_dataset
from src.data.loader import load_tables
from src.graph.builder import build_hetero_graph


@pytest.fixture(scope="module")
def small_graph():
    with tempfile.TemporaryDirectory() as tmp:
        generate_dataset(out_dir=tmp, num_consumers=200, num_recipes=60,
                          avg_purchases_per_consumer=8, recipe_view_rate=0.3, seed=11)
        bundle = load_tables(tmp)
        artifacts = build_hetero_graph(bundle, product_similarity_top_k=4)
        yield artifacts


def test_node_types_present(small_graph):
    data = small_graph.data
    for nt in ("consumer", "product", "ingredient", "nutrient", "recipe"):
        assert nt in data.node_types
        assert data[nt].num_nodes > 0
        assert data[nt].x.shape[0] == data[nt].num_nodes


def test_edge_types_present(small_graph):
    data = small_graph.data
    expected = [
        ("consumer", "purchases", "product"),
        ("consumer", "rated", "recipe"),
        ("product", "contains", "ingredient"),
        ("ingredient", "has_nutrient", "nutrient"),
        ("recipe", "uses_product", "product"),
    ]
    for et in expected:
        assert et in data.edge_types
        assert data[et].edge_index.shape[0] == 2
        assert data[et].edge_index.shape[1] > 0


def test_no_invalid_indices(small_graph):
    data = small_graph.data
    for et in data.edge_types:
        ei = data[et].edge_index
        src_max = data[et[0]].num_nodes - 1
        dst_max = data[et[2]].num_nodes - 1
        assert ei[0].max().item() <= src_max
        assert ei[1].max().item() <= dst_max
        assert ei[0].min().item() >= 0
        assert ei[1].min().item() >= 0


def test_features_finite(small_graph):
    for nt in small_graph.data.node_types:
        x = small_graph.data[nt].x
        assert torch.isfinite(x).all(), f"{nt} has non-finite features"
