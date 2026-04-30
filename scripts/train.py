"""CLI: train the heterogeneous GNN recommender."""
from __future__ import annotations

import argparse

import torch

from src.data.loader import load_tables
from src.graph.builder import build_hetero_graph
from src.training.trainer import train
from src.utils.config import load_config
from src.utils.logging import get_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    log = get_logger("train_cli")
    cfg = load_config(args.config)
    torch.manual_seed(cfg.seed)

    log.info("loading tables ...")
    tables = load_tables(cfg.data.raw_dir)
    log.info(f"  consumers={len(tables.consumers)}  products={len(tables.products)}  "
             f"purchases={len(tables.purchases)}  ratings={len(tables.ratings)}")

    log.info("building hetero graph ...")
    artifacts = build_hetero_graph(
        tables,
        product_similarity_top_k=cfg.graph.product_similarity_top_k,
        add_product_product_similarity=cfg.graph.add_product_product_similarity,
    )
    log.info(f"  graph: {artifacts.data}")

    log.info("training ...")
    out = train(cfg, artifacts, tables)
    log.info(f"done. ckpt={out['ckpt_path']}")


if __name__ == "__main__":
    main()
