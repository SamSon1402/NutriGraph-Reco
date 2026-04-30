"""
Training loop for the NutriGraphRecoModel.

Trains link prediction on (consumer, purchases, product) edges with
chronological train/val/test split. Logs to MLflow, supports early
stopping, saves best checkpoint by val NDCG@10.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import mlflow
import numpy as np
import torch
import torch.optim as optim
from torch_geometric.data import HeteroData
from tqdm import tqdm

from ..evaluation.metrics import evaluate_link_prediction, evaluate_topk
from ..graph.builder import GraphArtifacts
from ..models.hetero_gnn import NutriGraphRecoModel
from ..utils.logging import get_logger
from .losses import bce_link_loss, sample_negatives
from .split import (
    apply_train_only_edges_to_graph,
    build_excluded_set,
    chronological_edge_split,
)

logger = get_logger("trainer")


def train(cfg, artifacts: GraphArtifacts, tables) -> Dict:
    device = torch.device(cfg.training.device if torch.cuda.is_available()
                           or cfg.training.device == "cpu" else "cpu")

    # ------- 1. split edges chronologically ------------------------
    train_eidx, val_eidx, test_eidx = chronological_edge_split(
        tables.purchases,
        artifacts.features.consumer_idx,
        artifacts.features.product_idx,
        val_ratio=cfg.training.val_ratio,
        test_ratio=cfg.training.test_ratio,
    )
    logger.info(f"edges  train={train_eidx.shape[1]}  val={val_eidx.shape[1]}  "
                f"test={test_eidx.shape[1]}")

    # Restrict the message-passing graph to train edges only
    data = apply_train_only_edges_to_graph(artifacts.data, train_eidx).to(device)
    train_eidx = train_eidx.to(device)
    val_eidx = val_eidx.to(device)
    test_eidx = test_eidx.to(device)

    # Set of known positives per consumer for clean negative sampling
    excluded_train = build_excluded_set(train_eidx.cpu())

    # ------- 2. model -------------------------------------------------
    feat_dims = {nt: data[nt].x.shape[1] for nt in data.node_types}
    model = NutriGraphRecoModel(
        feat_dims=feat_dims,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        aggr=cfg.model.aggr,
    ).to(device)
    opt = optim.AdamW(model.parameters(),
                      lr=cfg.training.learning_rate,
                      weight_decay=cfg.training.weight_decay)

    # ------- 3. mlflow ------------------------------------------------
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    mlflow.start_run()
    mlflow.log_params({
        "hidden_dim":   cfg.model.hidden_dim,
        "num_layers":   cfg.model.num_layers,
        "dropout":      cfg.model.dropout,
        "lr":           cfg.training.learning_rate,
        "weight_decay": cfg.training.weight_decay,
        "num_neg":      cfg.training.num_neg_samples,
        "epochs":       cfg.training.epochs,
        "num_consumers":   data["consumer"].num_nodes,
        "num_products":    data["product"].num_nodes,
        "num_train_edges": int(train_eidx.shape[1]),
    })

    # ------- 4. training loop ---------------------------------------
    ckpt_dir = Path(cfg.training.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = -float("inf")
    epochs_since_best = 0
    history = []

    num_products = data["product"].num_nodes

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        # Mini-batch over the positive edges
        perm = torch.randperm(train_eidx.shape[1], device=device)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, perm.size(0), cfg.training.batch_size):
            batch_idx = perm[start:start + cfg.training.batch_size]
            pos_src = train_eidx[0, batch_idx]
            pos_dst = train_eidx[1, batch_idx]

            opt.zero_grad()
            z_dict = model.encode(data)
            pos_logits = model.predict_consumer_product(z_dict, pos_src, pos_dst)

            neg_src, neg_dst = sample_negatives(
                pos_src, pos_dst, num_products, cfg.training.num_neg_samples,
                excluded_per_src=excluded_train,
            )
            neg_logits = model.predict_consumer_product(z_dict, neg_src, neg_dst)

            loss = bce_link_loss(pos_logits, neg_logits)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            total_loss += loss.item()
            n_batches += 1

        train_loss = total_loss / max(1, n_batches)

        # Validation
        val_metrics = evaluate_link_prediction(
            model, data, val_eidx, num_products,
            excluded_per_src=excluded_train,
        )
        topk = evaluate_topk(
            model, data, val_eidx,
            k_values=cfg.evaluation.k_values,
            num_eval_consumers=cfg.evaluation.num_eval_consumers,
            excluded_per_src=excluded_train,
        )
        val_score = topk.get("ndcg@10", 0.0)

        history.append({
            "epoch": epoch, "train_loss": train_loss, **val_metrics, **topk,
        })
        mlflow.log_metrics({"train_loss": train_loss, **val_metrics, **topk}, step=epoch)
        logger.info(
            f"ep {epoch:03d}  loss={train_loss:.4f}  val_auc={val_metrics['val_auc']:.4f}  "
            f"recall@10={topk['recall@10']:.4f}  ndcg@10={topk['ndcg@10']:.4f}"
        )

        if val_score > best_val:
            best_val = val_score
            epochs_since_best = 0
            torch.save({
                "model_state": model.state_dict(),
                "feat_dims":   feat_dims,
                "cfg": dict(cfg),
            }, ckpt_dir / "best.pt")
        else:
            epochs_since_best += 1
            if epochs_since_best >= cfg.training.patience:
                logger.info(f"early stopping at epoch {epoch}")
                break

    # ------- 5. test ------------------------------------------------
    state = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(state["model_state"])

    test_metrics = evaluate_link_prediction(
        model, data, test_eidx, num_products,
        excluded_per_src=excluded_train,
    )
    test_topk = evaluate_topk(
        model, data, test_eidx,
        k_values=cfg.evaluation.k_values,
        num_eval_consumers=cfg.evaluation.num_eval_consumers,
        excluded_per_src=excluded_train,
    )
    final = {**{f"test_{k}": v for k, v in test_metrics.items()},
             **{f"test_{k}": v for k, v in test_topk.items()}}
    mlflow.log_metrics(final)
    logger.info(f"FINAL TEST  {final}")

    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
    (ckpt_dir / "test_metrics.json").write_text(json.dumps(final, indent=2))
    mlflow.end_run()
    return {"history": history, "test_metrics": final, "ckpt_path": str(ckpt_dir / "best.pt")}
