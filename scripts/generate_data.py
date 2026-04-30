"""CLI: generate synthetic data into data/raw/."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.generate import generate_dataset
from src.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out_dir", default=None,
                    help="overrides config[data][raw_dir]")
    ap.add_argument("--num_consumers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = args.out_dir or cfg.data.raw_dir
    num_consumers = args.num_consumers or cfg.data.num_consumers
    seed = args.seed if args.seed is not None else cfg.seed

    generate_dataset(
        out_dir=out_dir,
        num_consumers=num_consumers,
        num_recipes=cfg.data.num_recipes,
        avg_purchases_per_consumer=cfg.data.avg_purchases_per_consumer,
        recipe_view_rate=cfg.data.recipe_view_rate,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        seed=seed,
    )


if __name__ == "__main__":
    main()
