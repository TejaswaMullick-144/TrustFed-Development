"""
Baseline comparison & privacy-utility benchmarking for TrustFed.

Evaluates and compares side-by-side on the held-out global test set:
  1. Centralised Training (pooled data upper bound, no federation, no DP).
  2. Standard Federated Learning (FedAvg, no DP).
  3. TrustFed (FedAvg + Local DP) across multiple noise multipliers (σ)
     at fixed δ = 1e-5:
       - Low noise / higher ε   (σ = 0.6)
       - Moderate privacy       (σ = 1.1)
       - Strong privacy / low ε (σ = 2.0)

DP training uses the corrected DP-SGD path from
``trustfed.privacy.dp_engine.DPEngine``: per-sample gradients, per-example
L2 clipping, calibrated Gaussian noise, Poisson-sampled batches, and an
Opacus RDP accountant.

Because fraud is a small minority (~2%), accuracy is reported alongside
AUPRC (average precision), ROC-AUC, precision, recall, F1, and confusion
matrix counts (TP/FP/TN/FN).  Every method is repeated across multiple seeds
(default 3) and mean/std are reported.

Artifacts written to ``artifacts/benchmarks/``:
  - baseline_comparison.json
  - baseline_comparison.csv
  - round_metrics.csv
  - accuracy_f1_rounds.png
  - privacy_utility_tradeoff.png

Usage
-----
    python -m trustfed.benchmarks.compare_baselines
    python -m trustfed.benchmarks.compare_baselines --rounds 10 --num-clients 3
    python -m trustfed.benchmarks.compare_baselines --num-seeds 5
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from opacus.data_loader import DPDataLoader
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import Adam
from torch.utils.data import ConcatDataset, DataLoader

from trustfed.config import DATA_CONFIG, DP_CONFIG, FL_CONFIG, DPConfig
from trustfed.data.partitioner import FederatedDataPartitioner, TransactionDataset
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.dp_engine import DPEngine
from trustfed.server.aggregator import FedAvgAggregator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ARTIFACTS_DIR = Path("artifacts/benchmarks")

# Metrics reported for the final (last-round) evaluation of each method.
FINAL_METRIC_KEYS = [
    "loss", "accuracy", "precision", "recall", "f1",
    "auc_roc", "auprc",
    "tp", "fp", "tn", "fn",
    "cumulative_epsilon", "training_time_s",
]

# Metrics reported per round.
ROUND_METRIC_KEYS = [
    "loss", "accuracy", "precision", "recall", "f1",
    "auc_roc", "auprc",
    "tp", "fp", "tn", "fn",
    "cumulative_epsilon", "round_time_s",
]

CONFUSION_KEYS = {"tp", "fp", "tn", "fn"}


# ---------------------------------------------------------------------------
# Reproducibility & evaluation
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model: FraudNet, dataset: TransactionDataset) -> dict[str, float | int]:
    """
    Compute loss, accuracy, precision, recall, F1, ROC-AUC, AUPRC, and
    confusion-matrix counts on ``dataset``.

    AUPRC (average precision) is the primary ranking metric for the heavily
    imbalanced fraud class, where a high accuracy can be achieved by predicting
    "legitimate" for every transaction.
    """
    model.eval()
    all_logits: list[float] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for start in range(0, len(dataset), 512):
            X = dataset.X[start : start + 512]
            y = dataset.y[start : start + 512]
            logits = model(X)
            all_logits.extend(logits.tolist())
            all_labels.extend(y.int().tolist())

    logits_t = torch.tensor(all_logits)
    labels_np = np.array(all_labels)
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits_t, torch.tensor(labels_np, dtype=torch.float32)
    ).item()
    probs = torch.sigmoid(logits_t).numpy()
    preds = (probs >= 0.5).astype(int)

    metrics: dict[str, float | int] = {
        "loss": round(loss, 6),
        "accuracy": round(accuracy_score(labels_np, preds), 6),
        "precision": round(precision_score(labels_np, preds, zero_division=0), 6),
        "recall": round(recall_score(labels_np, preds, zero_division=0), 6),
        "f1": round(f1_score(labels_np, preds, zero_division=0), 6),
    }

    # Ranking metrics.
    try:
        metrics["auc_roc"] = round(roc_auc_score(labels_np, probs), 6)
    except Exception:
        metrics["auc_roc"] = 0.0
    try:
        metrics["auprc"] = round(average_precision_score(labels_np, probs), 6)
    except Exception:
        metrics["auprc"] = 0.0

    # Confusion-matrix counts (labels=[0, 1] keeps a 2x2 shape for degenerate
    # batches containing only one class).
    tn, fp, fn, tp = confusion_matrix(labels_np, preds, labels=[0, 1]).ravel()
    metrics["tp"] = int(tp)
    metrics["fp"] = int(fp)
    metrics["tn"] = int(tn)
    metrics["fn"] = int(fn)
    return metrics


# ---------------------------------------------------------------------------
# 1. Centralised baseline
# ---------------------------------------------------------------------------

def run_centralised(
    partitioner: FederatedDataPartitioner,
    num_epochs: int = 10,
    num_clients: Optional[int] = None,
    seed: int = DATA_CONFIG.seed,
) -> dict:
    """Train on all clients' training data pooled together (no federation, no DP)."""
    _set_seed(seed)
    n_clients = num_clients or partitioner.num_clients
    logger.info("=== Centralised Baseline (pooled %d shards) ===", n_clients)

    all_train_datasets: list[TransactionDataset] = []
    total_neg = 0
    total_pos = 0
    for cid in range(n_clients):
        train_ds, _ = partitioner.get_client_datasets(cid)
        all_train_datasets.append(train_ds)
        counts = train_ds.class_counts()
        total_neg += counts.get(0, 0)
        total_pos += counts.get(1, 0)

    combined = ConcatDataset(all_train_datasets)
    drop_last = len(combined) > FL_CONFIG.batch_size and (len(combined) % FL_CONFIG.batch_size == 1)
    loader = DataLoader(combined, batch_size=FL_CONFIG.batch_size, shuffle=True, drop_last=drop_last)

    model = build_model()
    pos_weight = torch.tensor(
        min(12.0, max(1.0, (max(total_neg, 1) / max(total_pos, 1)) ** 0.5)),
        dtype=torch.float32,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(model.parameters(), lr=FL_CONFIG.learning_rate)
    test_ds = partitioner.get_global_test_dataset()

    epoch_history: list[dict] = []
    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        ep_start = time.time()
        model.train()
        for X_batch, y_batch in loader:
            if X_batch.size(0) < 2:
                continue
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        metrics = evaluate(model, test_ds)
        metrics["round"] = epoch
        metrics["cumulative_epsilon"] = 0.0
        metrics["round_time_s"] = round(time.time() - ep_start, 3)
        epoch_history.append(metrics)
        logger.info(
            "  Epoch %2d/%d — loss=%.4f acc=%.4f f1=%.4f auc=%.4f",
            epoch, num_epochs, metrics["loss"], metrics["accuracy"],
            metrics["f1"], metrics["auc_roc"],
        )

    duration = time.time() - t0
    final = epoch_history[-1].copy()
    final["label"] = "Centralised (Pooled)"
    final["training_time_s"] = round(duration, 2)
    final["privacy"] = "none"
    final["noise_multiplier"] = 0.0
    final["delta"] = 0.0
    final["all_rounds"] = epoch_history
    return final


# ---------------------------------------------------------------------------
# 2. Federated Learning (with optional Local DP)
# ---------------------------------------------------------------------------

def run_federated(
    partitioner: FederatedDataPartitioner,
    num_rounds: int = FL_CONFIG.num_rounds,
    local_epochs: int = FL_CONFIG.local_epochs,
    num_clients: Optional[int] = None,
    with_dp: bool = False,
    noise_multiplier: float = DP_CONFIG.noise_multiplier,
    label: Optional[str] = None,
    seed: int = DATA_CONFIG.seed,
) -> dict:
    """
    Simulate federated training locally across non-IID client shards.

    When ``with_dp=True``, each bank node uses the corrected DP-SGD path:
    Poisson-sampled batches, per-example L2 clipping, calibrated Gaussian
    noise, and Opacus RDP accounting (``DPEngine.record_steps``).
    """
    _set_seed(seed)
    n_clients = num_clients or partitioner.num_clients
    run_label = label or (f"TrustFed (FL+DP, sigma={noise_multiplier})" if with_dp else "FL (FedAvg, no DP)")
    logger.info("=== %s ===", run_label)

    dp_cfg = DPConfig(
        max_grad_norm=DP_CONFIG.max_grad_norm,
        noise_multiplier=noise_multiplier,
        delta=DP_CONFIG.delta,
        max_epsilon=1e6,  # Never abort benchmark early so full curve is measured
        mechanism=DP_CONFIG.mechanism,
    )

    aggregator = FedAvgAggregator()
    dp_engines = [DPEngine(dp_cfg) for _ in range(n_clients)] if with_dp else None
    test_ds = partitioner.get_global_test_dataset()

    client_data = []
    for cid in range(n_clients):
        train_ds, _ = partitioner.get_client_datasets(cid)
        loader = partitioner.get_dataloader(
            train_ds,
            batch_size=FL_CONFIG.batch_size,
            use_weighted_sampler=False,
            shuffle=True,
        )
        client_data.append((train_ds, loader))

    round_metrics: list[dict] = []
    total_eps = 0.0
    t0 = time.time()

    for rnd in range(1, num_rounds + 1):
        rnd_start = time.time()
        global_weights_bytes = aggregator.get_global_weights_bytes()

        client_updates = []

        for cid in range(n_clients):
            train_ds, loader = client_data[cid]
            buf = io.BytesIO(global_weights_bytes)
            sd = torch.load(buf, map_location="cpu", weights_only=True)
            local_model = build_model()
            local_model.load_state_dict(sd)

            pos_weight = train_ds.pos_weight()
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = Adam(local_model.parameters(), lr=FL_CONFIG.learning_rate)
            local_model.train()

            if with_dp and dp_engines:
                dp_engine = dp_engines[cid]
                dp_engine.prepare_model(local_model)

                # Poisson sampling rate must match the RDP accountant's
                # assumption q = batch_size / dataset_size.
                sample_rate = min(
                    1.0, FL_CONFIG.batch_size / max(len(train_ds), 1)
                )
                dp_loader = DPDataLoader(
                    dataset=loader.dataset,
                    sample_rate=sample_rate,
                    collate_fn=loader.collate_fn,
                    num_workers=0,
                )

                num_steps = 0
                for _ in range(local_epochs):
                    for X_batch, y_batch in dp_loader:
                        num_steps += 1  # every Poisson draw consumes budget
                        batch_size = int(X_batch.size(0))
                        if batch_size == 0:
                            continue

                        optimizer.zero_grad(set_to_none=True)
                        per_sample = dp_engine.compute_per_sample_gradients(
                            local_model, X_batch, y_batch, criterion
                        )
                        dp_engine.privatize_gradients(
                            local_model, per_sample, batch_size=batch_size
                        )
                        optimizer.step()

                dp_engine.record_steps(
                    noise_multiplier=dp_cfg.noise_multiplier,
                    sample_rate=sample_rate,
                    num_steps=num_steps,
                )
            else:
                for _ in range(local_epochs):
                    for X_batch, y_batch in loader:
                        if X_batch.size(0) < 2:
                            continue
                        optimizer.zero_grad()
                        loss = criterion(local_model(X_batch), y_batch)
                        loss.backward()
                        optimizer.step()

            client_updates.append({
                "state_dict": local_model.state_dict(),
                "n_samples": len(train_ds),
                "client_id": f"bank_{chr(65 + cid)}",
            })

        aggregator.aggregate(client_updates)
        if with_dp and dp_engines:
            # Worst-case (max) client spend mirrors server-side enforcement.
            total_eps = max(engine.cumulative_epsilon for engine in dp_engines)

        metrics = evaluate(aggregator.global_model, test_ds)
        metrics["round"] = rnd
        metrics["cumulative_epsilon"] = round(total_eps, 6)
        metrics["round_time_s"] = round(time.time() - rnd_start, 3)
        round_metrics.append(metrics)
        logger.info(
            "  Round %2d/%d — loss=%.4f acc=%.4f f1=%.4f auc=%.4f auprc=%.4f ε=%.4f (%.2fs)",
            rnd, num_rounds, metrics["loss"], metrics["accuracy"],
            metrics["f1"], metrics["auc_roc"], metrics["auprc"],
            total_eps, metrics["round_time_s"],
        )

    duration = time.time() - t0
    final = round_metrics[-1].copy()
    final["label"] = run_label
    final["training_time_s"] = round(duration, 2)
    final["privacy"] = f"Local DP ({DP_CONFIG.mechanism}, σ={noise_multiplier})" if with_dp else "none"
    final["noise_multiplier"] = noise_multiplier if with_dp else 0.0
    final["delta"] = DP_CONFIG.delta if with_dp else 0.0
    final["all_rounds"] = round_metrics
    return final


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------

def resolve_seeds(
    seed: int,
    num_seeds: int = 3,
    seeds: Optional[list[int]] = None,
) -> list[int]:
    """Return the explicit seed list, or ``seed, seed+1, ...`` for ``num_seeds``."""
    if seeds:
        # Preserve order but drop duplicates.
        return list(dict.fromkeys(int(s) for s in seeds))
    if num_seeds < 1:
        raise ValueError("num_seeds must be >= 1")
    return [int(seed) + i for i in range(int(num_seeds))]


def _aggregate_rounds(round_lists: list[list[dict]]) -> list[dict]:
    """Average per-round metrics across seeds and attach per-metric std."""
    round_lists = [rl for rl in round_lists if rl]
    if not round_lists:
        return []
    n_rounds = min(len(rl) for rl in round_lists)
    aggregated: list[dict] = []
    for i in range(n_rounds):
        rows = [rl[i] for rl in round_lists]
        out: dict = {"round": rows[0].get("round", i + 1)}
        for metric in ROUND_METRIC_KEYS:
            values = [float(row.get(metric, 0.0)) for row in rows]
            mean = float(np.mean(values))
            std = float(np.std(values))
            out[metric] = int(round(mean)) if metric in CONFUSION_KEYS else round(mean, 6)
            out[f"{metric}_std"] = round(std, 6)
        aggregated.append(out)
    return aggregated


def _aggregate_seed_results(
    per_seed: dict[int, dict[str, dict]],
) -> dict[str, dict]:
    """
    Collapse ``{seed: {method_key: result}}`` into mean/std summaries.

    Each output entry keeps the legacy scalar keys (so existing consumers keep
    working) and adds ``<metric>_std`` plus ``seeds``/``num_seeds``/``per_seed``.
    """
    seeds = sorted(per_seed)
    if not seeds:
        return {}

    method_keys = list(per_seed[seeds[0]].keys())
    aggregated: dict[str, dict] = {}
    for key in method_keys:
        runs = [per_seed[s][key] for s in seeds]
        first = runs[0]
        out: dict = {
            "label": first["label"],
            "privacy": first["privacy"],
            "noise_multiplier": first["noise_multiplier"],
            "delta": first["delta"],
            "seeds": seeds,
            "num_seeds": len(seeds),
            "per_seed": {
                str(seed): {
                    metric: per_seed[seed][key].get(metric)
                    for metric in FINAL_METRIC_KEYS
                }
                for seed in seeds
            },
        }

        for metric in FINAL_METRIC_KEYS:
            values = [float(run.get(metric, 0.0)) for run in runs]
            mean = float(np.mean(values))
            std = float(np.std(values))
            out[metric] = int(round(mean)) if metric in CONFUSION_KEYS else round(mean, 6)
            out[f"{metric}_std"] = round(std, 6)

        out["all_rounds"] = _aggregate_rounds([run.get("all_rounds", []) for run in runs])
        aggregated[key] = out
    return aggregated


# ---------------------------------------------------------------------------
# Artifact export (CSV + Matplotlib plots)
# ---------------------------------------------------------------------------

def export_csv_reports(results: dict, out_dir: Path) -> None:
    """Export baseline_comparison.csv and round_metrics.csv to ``out_dir``.

    Every metric is written as a mean followed by its across-seed std.
    """
    summary_path = out_dir / "baseline_comparison.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["key", "method", "privacy", "noise_multiplier", "delta", "num_seeds"]
        for metric in FINAL_METRIC_KEYS:
            header.extend([metric, f"{metric}_std"])
        writer.writerow(header)

        for key, r in results.items():
            if key == "metadata":
                continue
            row = [
                key, r["label"], r["privacy"], r["noise_multiplier"],
                r["delta"], r.get("num_seeds", 1),
            ]
            for metric in FINAL_METRIC_KEYS:
                row.extend([r.get(metric, 0.0), r.get(f"{metric}_std", 0.0)])
            writer.writerow(row)

    rounds_path = out_dir / "round_metrics.csv"
    with rounds_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["key", "method", "round"]
        for metric in ROUND_METRIC_KEYS:
            header.extend([metric, f"{metric}_std"])
        writer.writerow(header)

        for key, r in results.items():
            if key == "metadata":
                continue
            for rm in r.get("all_rounds", []):
                row = [key, r["label"], rm["round"]]
                for metric in ROUND_METRIC_KEYS:
                    row.extend([rm.get(metric, 0.0), rm.get(f"{metric}_std", 0.0)])
                writer.writerow(row)


def generate_plots(results: dict, out_dir: Path) -> list[str]:
    """Generate publication-ready Matplotlib comparison figures."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot generation.")
        return []

    saved_plots: list[str] = []
    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "ggplot")

    # 1. Accuracy / F1 / Loss vs Rounds
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    plot_keys = [k for k in results if k != "metadata"]
    colors = ["#2b8a3e", "#1971c2", "#f08c00", "#e03131", "#6741d9"]

    for idx, key in enumerate(plot_keys):
        r = results[key]
        rounds_list = r.get("all_rounds", [])
        if not rounds_list:
            continue
        xs = [m["round"] for m in rounds_list]
        color = colors[idx % len(colors)]
        ls = "--" if key == "centralised" else "-"

        axes[0].plot(xs, [m["loss"] for m in rounds_list], label=r["label"], color=color, linestyle=ls, marker="o", markersize=3)
        axes[1].plot(xs, [m["accuracy"] for m in rounds_list], label=r["label"], color=color, linestyle=ls, marker="o", markersize=3)
        axes[2].plot(xs, [m["f1"] for m in rounds_list], label=r["label"], color=color, linestyle=ls, marker="o", markersize=3)

    axes[0].set_title("Global Test Loss vs. Rounds")
    axes[0].set_xlabel("Round / Epoch")
    axes[0].set_ylabel("BCE Loss")

    axes[1].set_title("Global Accuracy vs. Rounds")
    axes[1].set_xlabel("Round / Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)

    axes[2].set_title("Fraud F1-Score vs. Rounds")
    axes[2].set_xlabel("Round / Epoch")
    axes[2].set_ylabel("F1-Score")
    axes[2].set_ylim(0, 1.05)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 3), bbox_to_anchor=(0.5, 1.08), frameon=True)
    fig.suptitle("TrustFed Benchmark: Centralised vs. FedAvg vs. TrustFed (FL + Local DP)", y=1.14, fontsize=13, fontweight="bold")
    plt.tight_layout()

    p1 = out_dir / "accuracy_f1_rounds.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(str(p1))

    # 2. Privacy-Utility Trade-off Curve (DP regimes + FL no-DP reference)
    dp_entries = [
        results[k] for k in plot_keys
        if results[k].get("noise_multiplier", 0.0) > 0
    ]
    if dp_entries:
        dp_entries.sort(key=lambda x: x["cumulative_epsilon"])
        eps_vals = [e["cumulative_epsilon"] for e in dp_entries]
        acc_vals = [e["accuracy"] for e in dp_entries]
        f1_vals = [e["f1"] for e in dp_entries]
        auc_vals = [e["auc_roc"] for e in dp_entries]
        auprc_vals = [e["auprc"] for e in dp_entries]

        fig2, ax = plt.subplots(figsize=(8.5, 5.2))
        ax.plot(eps_vals, acc_vals, marker="o", linewidth=2, label="Accuracy", color="#1971c2")
        ax.plot(eps_vals, f1_vals, marker="s", linewidth=2, label="F1-Score", color="#e03131")
        ax.plot(eps_vals, auc_vals, marker="^", linewidth=2, label="ROC-AUC", color="#2b8a3e")
        ax.plot(eps_vals, auprc_vals, marker="D", linewidth=2, label="AUPRC (Average Precision)", color="#6741d9")

        for e in dp_entries:
            ax.annotate(
                f"σ={e['noise_multiplier']}\n(ε={e['cumulative_epsilon']:.2f})",
                (e["cumulative_epsilon"], e["f1"]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8.5,
            )

        if "fl_no_dp" in results:
            ax.axhline(results["fl_no_dp"]["f1"], linestyle="--", color="#e03131", alpha=0.45, label="FL No-DP F1")
            ax.axhline(results["fl_no_dp"]["auc_roc"], linestyle=":", color="#2b8a3e", alpha=0.45, label="FL No-DP AUC")
            ax.axhline(results["fl_no_dp"]["auprc"], linestyle="-.", color="#6741d9", alpha=0.45, label="FL No-DP AUPRC")

        ax.set_title(f"Privacy–Utility Trade-off (Fixed δ={DP_CONFIG.delta:.0e})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Cumulative Privacy Budget (ε) — Lower is Stronger Privacy")
        ax.set_ylabel("Evaluation Score")
        ax.set_ylim(0, 1.08)
        ax.legend(loc="lower right")
        plt.tight_layout()

        p2 = out_dir / "privacy_utility_tradeoff.png"
        fig2.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig2)
        saved_plots.append(str(p2))

    return saved_plots


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run_all_benchmarks(
    num_rounds: int = FL_CONFIG.num_rounds,
    local_epochs: int = FL_CONFIG.local_epochs,
    num_clients: int = FL_CONFIG.num_clients,
    seed: int = DATA_CONFIG.seed,
    num_seeds: int = 3,
    seeds: Optional[list[int]] = None,
    out_dir: Path = ARTIFACTS_DIR,
    data_cfg: Optional[DataConfig] = None,
) -> dict:
    """
    Execute the full benchmark suite and write JSON, CSV, and PNG artifacts.

    Every method is run once per seed (default 3 consecutive seeds) and the
    final artifacts report the mean and standard deviation across seeds.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = resolve_seeds(seed, num_seeds=num_seeds, seeds=seeds)

    per_seed_results: dict[int, dict[str, dict]] = {}
    first_partitioner: Optional[FederatedDataPartitioner] = None

    for run_seed in seed_list:
        logger.info("########## Seed %d/%d ##########", run_seed, len(seed_list))
        run_cfg = data_cfg
        if data_cfg is not None:
            run_cfg = replace(data_cfg, seed=run_seed)
        elif run_seed != DATA_CONFIG.seed:
            run_cfg = replace(DATA_CONFIG, seed=run_seed)

        partitioner = FederatedDataPartitioner(cfg=run_cfg, num_clients=num_clients)
        if first_partitioner is None:
            first_partitioner = partitioner

        seed_results: dict[str, dict] = {}

        # 1. Centralised upper bound
        seed_results["centralised"] = run_centralised(
            partitioner, num_epochs=num_rounds, num_clients=num_clients,
            seed=run_seed,
        )

        # 2. Standard FL without DP
        seed_results["fl_no_dp"] = run_federated(
            partitioner, num_rounds=num_rounds, local_epochs=local_epochs,
            num_clients=num_clients, with_dp=False, seed=run_seed,
        )

        # 3. TrustFed (FL + Local DP) across 3 privacy regimes
        dp_regimes = [
            ("fl_dp_low_noise", 0.6, "TrustFed DP (Low Noise, sigma=0.6)"),
            ("fl_dp_moderate", 1.1, "TrustFed DP (Moderate, sigma=1.1)"),
            ("fl_dp_strong", 2.0, "TrustFed DP (Strong Privacy, sigma=2.0)"),
        ]
        for key, sigma, lbl in dp_regimes:
            seed_results[key] = run_federated(
                partitioner, num_rounds=num_rounds, local_epochs=local_epochs,
                num_clients=num_clients, with_dp=True, noise_multiplier=sigma,
                label=lbl, seed=run_seed,
            )

        per_seed_results[run_seed] = seed_results

    include_meta = first_partitioner is not None
    results: dict = {
        "metadata": {
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "base_seed": seed,
            "seeds": seed_list,
            "num_seeds": len(seed_list),
            "dirichlet_alpha": (data_cfg or DATA_CONFIG).dirichlet_alpha,
            "delta": DP_CONFIG.delta,
            "max_grad_norm": DP_CONFIG.max_grad_norm,
            "evaluation_metrics": [
                "loss", "accuracy", "precision", "recall", "f1",
                "auc_roc", "auprc", "tp", "fp", "tn", "fn",
            ],
            "aggregation": "mean and population std across seeds",
            "dp_accounting": "Opacus RDP accountant over per-sample-clipped DP-SGD steps",
            "non_iid_partitions": (
                first_partitioner.client_data_summary() if include_meta else {}
            ),
        }
    }
    results.update(_aggregate_seed_results(per_seed_results))

    # Save structured artifacts
    json_path = out_dir / "baseline_comparison.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    export_csv_reports(results, out_dir)
    plots = generate_plots(results, out_dir)

    logger.info("Benchmark JSON saved to %s", json_path)
    logger.info("Benchmark CSVs saved to %s", out_dir)
    for p in plots:
        logger.info("Plot generated: %s", p)

    # Print formatted comparison table (mean ± std across seeds)
    print("\n" + "=" * 112)
    print(
        f"{'Method':<36} {'Loss':>7} {'Acc':>7} {'Prec':>7} "
        f"{'Rec':>7} {'F1':>7} {'AUC':>7} {'AUPRC':>7} "
        f"{'TP':>6} {'FP':>6} {'TN':>6} {'FN':>6} {'Eps':>8}"
    )
    print("=" * 112)
    for key, r in results.items():
        if key == "metadata":
            continue
        print(
            f"{r['label']:<36} {r['loss']:>7.4f} {r['accuracy']:>7.4f} "
            f"{r['precision']:>7.4f} {r['recall']:>7.4f} {r['f1']:>7.4f} "
            f"{r['auc_roc']:>7.4f} {r['auprc']:>7.4f} "
            f"{r['tp']:>6d} {r['fp']:>6d} {r['tn']:>6d} {r['fn']:>6d} "
            f"{r.get('cumulative_epsilon', 0.0):>8.4f}"
        )
    print("=" * 112)
    print(f"Seeds: {seed_list} (mean/std reported in artifacts)")
    print(f"Artifacts directory: {out_dir.resolve()}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustFed Baseline & Privacy-Utility Benchmark")
    parser.add_argument("--rounds", type=int, default=FL_CONFIG.num_rounds, help="Number of FL rounds / centralised epochs")
    parser.add_argument("--local-epochs", type=int, default=FL_CONFIG.local_epochs, help="Local epochs per round")
    parser.add_argument("--num-clients", type=int, default=FL_CONFIG.num_clients, help="Number of non-IID bank shards")
    parser.add_argument("--seed", type=int, default=DATA_CONFIG.seed, help="Base random seed")
    parser.add_argument(
        "--num-seeds", type=int, default=3,
        help="Number of consecutive seeds to run (default: 3)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Explicit seed list; overrides --seed/--num-seeds",
    )
    parser.add_argument("--out-dir", type=str, default=str(ARTIFACTS_DIR), help="Output directory for JSON/CSV/PNG artifacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_all_benchmarks(
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        num_clients=args.num_clients,
        seed=args.seed,
        num_seeds=args.num_seeds,
        seeds=args.seeds,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
