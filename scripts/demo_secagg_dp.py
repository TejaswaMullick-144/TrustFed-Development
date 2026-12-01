"""
End-to-end TrustFed demo: client-side DP-SGD + pairwise-masking Secure
Aggregation, including two-phase dropout recovery.

The demo runs fully in-process (no HTTP server or separate client processes)
while exercising the real TrustFed components:

  1. ``FederatedDataPartitioner`` builds a small non-IID 3-bank consortium.
  2. Each bank trains with the real ``DPEngine``: Poisson-sampled DP-SGD,
     per-example L2 clipping, calibrated Gaussian noise, and Opacus RDP
     accounting.
  3. Each bank masks its sample-weighted update with
     ``trustfed.privacy.secagg.mask_state_dict`` and submits it through the
     real orchestrator update handler.
  4. In normal rounds the pairwise masks cancel and the server recovers the
     weighted FedAvg aggregate.
  5. On a later round one bank withholds its update, which triggers the
     server's two-phase SecAgg recovery: the two survivors publish
     mask-cancellation shares for the dropped bank only, and the round
     completes with the surviving aggregate.
  6. The aggregate is evaluated on the held-out test set and a round-by-round
     summary table is printed (active/dropped clients, recovery status,
     cumulative worst-case epsilon, AUPRC, ROC-AUC).

Usage
-----
    python scripts/demo_secagg_dp.py
    python scripts/demo_secagg_dp.py --rounds 4 --samples 2400
    python scripts/demo_secagg_dp.py --clients 3 --steps-per-round 6 --quiet

The script forces ``SECAGG_CONFIG.enabled = True`` for its lifetime and
restores every configuration value and global ``APP_STATE`` field afterwards.
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

# Allow both ``python scripts/demo_secagg_dp.py`` and ``python -m scripts...``.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from fastapi import BackgroundTasks
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import Adam

from trustfed.config import DP_CONFIG, FL_CONFIG, SECAGG_CONFIG, SERVER_CONFIG, DataConfig
from trustfed.data.partitioner import FederatedDataPartitioner, TransactionDataset
from trustfed.models.fraud_net import build_model
from trustfed.privacy.dp_engine import DPEngine
from trustfed.privacy.secagg import build_recovery_correction, mask_state_dict
from trustfed.server import database as db_module
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.server.database import create_all_tables, get_engine, get_session_factory
from trustfed.server.orchestrator import (
    APP_STATE,
    RegisterRequest,
    SecAggRecoveryRequest,
    SessionStartRequest,
    UpdateRequest,
    _try_aggregate,
    get_global_weights,
    get_summary,
    receive_secagg_recovery,
    receive_update,
    register_client,
    session_status,
    start_session,
)

DEFAULT_CLIENT_IDS = ["bank_A", "bank_B", "bank_C", "bank_D", "bank_E"]


# ---------------------------------------------------------------------------
# Small data holders
# ---------------------------------------------------------------------------

@dataclass
class DemoClient:
    """A simulated bank node holding one non-IID shard and a DP engine."""

    client_id: str
    model: nn.Module
    train_ds: TransactionDataset
    dp_engine: DPEngine
    cumulative_epsilon: float = 0.0


@dataclass
class RoundRecord:
    """Serialisable result for one federated round."""

    round: int
    status: str
    active: list[str]
    dropped: list[str]
    recovery: str
    cumulative_epsilon: float
    loss: float
    accuracy: float
    auprc: float
    auc_roc: float
    aggregation_error: Optional[float] = None
    mask_cancellation_error: Optional[float] = None
    local_epsilon: float = 0.0


# ---------------------------------------------------------------------------
# DP-SGD local training
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _poisson_indices(
    dataset_size: int, sample_rate: float, generator: torch.Generator
) -> torch.Tensor:
    """Draw one Poisson-sampled mini-batch, matching ``DPDataLoader``."""
    keep = torch.rand(dataset_size, generator=generator) < float(sample_rate)
    return torch.nonzero(keep, as_tuple=False).flatten()


def _train_client_dp(
    client: DemoClient,
    *,
    steps: int,
    batch_size: int,
    seed: int,
) -> tuple[float, float, float, float, int]:
    """
    Run ``steps`` DP-SGD updates on a client's shard.

    Uses the same primitives as ``trustfed.client.node.ClientNode``:
    per-example gradients, clipping, calibrated noise, Adam, and the Opacus
    RDP accountant.  Returns ``(loss, accuracy, round_epsilon, q, steps)``.
    """
    model = client.model
    dataset = client.train_ds
    dp = client.dp_engine

    model.train()
    # BatchNorm must stay in eval mode for per-example gradients to be valid.
    DPEngine.prepare_model(model)

    criterion = nn.BCEWithLogitsLoss(pos_weight=dataset.pos_weight())
    optimizer = Adam(model.parameters(), lr=FL_CONFIG.learning_rate)
    generator = torch.Generator().manual_seed(int(seed))

    n = len(dataset)
    if n == 0:
        raise RuntimeError(f"{client.client_id} has an empty training shard")

    sample_rate = min(1.0, float(batch_size) / n)
    steps = max(1, int(steps))

    total_loss = 0.0
    correct = 0
    total = 0

    for _ in range(steps):
        idx = _poisson_indices(n, sample_rate, generator)
        # Empty Poisson draws still consume a DP-SGD step in the accountant.
        if idx.numel() == 0:
            continue

        x = dataset.X[idx]
        y = dataset.y[idx]

        optimizer.zero_grad(set_to_none=True)
        per_sample = dp.compute_per_sample_gradients(model, x, y, criterion)
        dp.privatize_gradients(model, per_sample, batch_size=int(idx.numel()))
        optimizer.step()

        with torch.no_grad():
            logits = model(x)
            loss = criterion(logits, y)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += int((preds == y).sum().item())
            total_loss += float(loss.item()) * int(idx.numel())
            total += int(idx.numel())

    eps_round = dp.compute_round_epsilon(
        dataset_size=n,
        batch_size=batch_size,
        num_steps=steps,
    )
    dp.record_steps(
        noise_multiplier=DP_CONFIG.noise_multiplier,
        sample_rate=sample_rate,
        num_steps=steps,
    )
    client.cumulative_epsilon = float(dp.cumulative_epsilon)

    return (
        total_loss / max(total, 1),
        correct / max(total, 1),
        float(eps_round),
        sample_rate,
        steps,
    )


# ---------------------------------------------------------------------------
# Evaluation & verification helpers
# ---------------------------------------------------------------------------

def _evaluate_model(model: nn.Module, dataset: TransactionDataset) -> dict[str, float]:
    """Evaluate a model on a held-out dataset, including AUPRC and ROC-AUC."""
    model.eval()
    logits_parts: list[torch.Tensor] = []
    labels_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(dataset), 512):
            x = dataset.X[start : start + 512]
            y = dataset.y[start : start + 512]
            logits_parts.append(model(x))
            labels_parts.append(y)

    if not logits_parts:
        return {
            "loss": 0.0, "accuracy": 0.0, "f1": 0.0,
            "precision": 0.0, "recall": 0.0, "auprc": 0.0, "auc_roc": 0.0,
        }

    logits = torch.cat(logits_parts)
    labels = torch.cat(labels_parts)
    labels_np = labels.int().numpy()
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, labels.float()
    ).item()
    probs = torch.sigmoid(logits).numpy()
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "loss": round(float(loss), 6),
        "accuracy": round(float(accuracy_score(labels_np, preds)), 6),
        "precision": round(float(precision_score(labels_np, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(labels_np, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(labels_np, preds, zero_division=0)), 6),
    }
    try:
        metrics["auc_roc"] = round(float(roc_auc_score(labels_np, probs)), 6)
    except Exception:
        metrics["auc_roc"] = 0.0
    try:
        metrics["auprc"] = round(float(average_precision_score(labels_np, probs)), 6)
    except Exception:
        metrics["auprc"] = 0.0
    return metrics


def _mask_cancellation_error(
    masked_updates: dict[str, dict[str, torch.Tensor]],
    models: dict[str, nn.Module],
    counts: dict[str, int],
    participants: list[str],
) -> float:
    """
    ``max |sum_i masked_i - sum_i n_i * x_i|`` over floating tensors.

    A value near zero demonstrates that the pairwise masks and zero-sum
    self-masks cancelled exactly across all participants.
    """
    reference = models[participants[0]].state_dict()
    worst = 0.0
    for key, value in reference.items():
        if not value.is_floating_point():
            continue
        masked_sum = sum(
            masked_updates[cid][key].to(torch.float32) for cid in participants
        )
        expected = sum(
            models[cid].state_dict()[key].to(torch.float32) * counts[cid]
            for cid in participants
        )
        worst = max(worst, float((masked_sum - expected).abs().max().item()))
    return worst


def _aggregation_error(
    global_state: dict[str, torch.Tensor],
    models: dict[str, nn.Module],
    counts: dict[str, int],
) -> Optional[float]:
    """
    ``max |global - weighted-average(local models)|`` over floating tensors.

    Verifies that aggregation (including dropout recovery) produced exactly
    the sample-weighted average of the clients that actually uploaded.
    """
    total = sum(counts.values())
    if total <= 0 or not models:
        return None

    worst = 0.0
    reference = next(iter(models.values())).state_dict()
    for key, value in reference.items():
        if not value.is_floating_point():
            continue
        expected = sum(
            models[cid].state_dict()[key].to(torch.float32) * (counts[cid] / total)
            for cid in models
        )
        actual = global_state[key].to(torch.float32)
        worst = max(worst, float((actual - expected).abs().max().item()))
    return worst


# ---------------------------------------------------------------------------
# SecAgg payload helpers
# ---------------------------------------------------------------------------

def _build_masked_update(
    client: DemoClient,
    *,
    round_number: int,
    participants: list[str],
    session_id: int,
    masked: dict[str, torch.Tensor],
    local_loss: float,
    local_accuracy: float,
    epsilon_round: float,
) -> UpdateRequest:
    """Serialise a masked state dict and its SecAgg context for upload."""
    metadata = {
        "participants": participants,
        "session_id": session_id,
        "round": round_number,
    }

    weights_buf = io.BytesIO()
    torch.save(masked, weights_buf)
    meta_buf = io.BytesIO()
    torch.save(metadata, meta_buf)

    return UpdateRequest(
        client_id=client.client_id,
        round_number=round_number,
        state_dict_b64=base64.b64encode(weights_buf.getvalue()).decode("utf-8"),
        n_samples=len(client.train_ds),
        local_loss=round(float(local_loss), 6),
        local_accuracy=round(float(local_accuracy), 6),
        epsilon_spent=round(float(epsilon_round), 6),
        secagg_masked=True,
        secagg_b64=base64.b64encode(meta_buf.getvalue()).decode("utf-8"),
    )


def _submit_recovery(
    client: DemoClient,
    *,
    round_number: int,
    participants: list[str],
    dropped: list[str],
    session_id: int,
    db: Any,
) -> None:
    """Publish mask-cancellation shares for the dropped peers only."""
    correction = build_recovery_correction(
        client.model.state_dict(),
        client_id=client.client_id,
        dropped_client_ids=dropped,
        participants=participants,
        session_id=session_id,
        round_number=round_number,
        secret=SECAGG_CONFIG.shared_secret,
        use_self_mask=SECAGG_CONFIG.use_self_mask,
    )
    correction.update(
        {
            "participants": participants,
            "session_id": session_id,
            "round": round_number,
        }
    )

    buf = io.BytesIO()
    torch.save(correction, buf)
    request = SecAggRecoveryRequest(
        client_id=client.client_id,
        round_number=round_number,
        secagg_b64=base64.b64encode(buf.getvalue()).decode("utf-8"),
    )
    receive_secagg_recovery(request, BackgroundTasks(), db)


# ---------------------------------------------------------------------------
# Terminal rendering
# ---------------------------------------------------------------------------

def _print_header(
    *,
    rounds: int,
    num_clients: int,
    samples: int,
    batch_size: int,
    steps_per_round: int,
    session_id: int,
) -> None:
    print("=" * 78, flush=True)
    print(" TrustFed demo: DP-SGD + pairwise-masking Secure Aggregation", flush=True)
    print("=" * 78, flush=True)
    print(
        f" clients={num_clients}  rounds={rounds}  samples={samples}  "
        f"batch={batch_size}  steps/round={steps_per_round}",
        flush=True,
    )
    print(
        f" DP: gaussian sigma={DP_CONFIG.noise_multiplier:.2f}  "
        f"delta={DP_CONFIG.delta:g}  max_eps={DP_CONFIG.max_epsilon:g}",
        flush=True,
    )
    print(
        f" SecAgg: enabled={SECAGG_CONFIG.enabled}  "
        f"self_mask={SECAGG_CONFIG.use_self_mask}  "
        f"min_clients={SECAGG_CONFIG.min_clients}  session={session_id}",
        flush=True,
    )
    print("=" * 78, flush=True)


def _print_table(records: list[RoundRecord]) -> None:
    headers = [
        "Round", "Status", "Active", "Dropped", "SecAgg recovery",
        "eps_cum", "Loss", "Acc", "AUPRC", "ROC-AUC",
    ]
    rows: list[list[str]] = []
    for record in records:
        rows.append(
            [
                str(record.round),
                record.status,
                ", ".join(record.active) or "-",
                ", ".join(record.dropped) or "-",
                record.recovery,
                f"{record.cumulative_epsilon:.4f}",
                f"{record.loss:.4f}",
                f"{record.accuracy:.4f}",
                f"{record.auprc:.4f}",
                f"{record.auc_roc:.4f}",
            ]
        )

    widths = []
    for index, header in enumerate(headers):
        cell_width = max((len(row[index]) for row in rows), default=0)
        widths.append(max(len(header), cell_width))

    separator = "-+-".join("-" * width for width in widths)

    def render(row: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[index]) for index, cell in enumerate(row)
        )

    print(flush=True)
    print("TrustFed round summary", flush=True)
    print(separator, flush=True)
    print(render(headers), flush=True)
    print(separator, flush=True)
    for row in rows:
        print(render(row), flush=True)
    print(separator, flush=True)


def _print_footer(result: dict[str, Any]) -> None:
    final = result["final"]
    recovery = result["recovery"]

    cancel_errors = [
        record["mask_cancellation_error"]
        for record in result["rounds"]
        if record.get("mask_cancellation_error") is not None
    ]
    agg_errors = [
        record["aggregation_error"]
        for record in result["rounds"]
        if record.get("aggregation_error") is not None
    ]

    print(flush=True)
    print(
        f"Final AUPRC: {final['auprc']:.4f}    ROC-AUC: {final['auc_roc']:.4f}",
        flush=True,
    )
    print(
        f"Cumulative worst-case epsilon: {result['cumulative_epsilon']:.4f} "
        f"(delta={DP_CONFIG.delta:g}, mechanism={DP_CONFIG.mechanism})",
        flush=True,
    )
    if cancel_errors:
        print(
            "Pairwise-mask cancellation (normal rounds): "
            f"max |sum(masked) - sum(n_i*x_i)| = {max(cancel_errors):.3e}",
            flush=True,
        )
    if agg_errors:
        print(
            "Aggregate accuracy (all rounds): "
            f"max |global - weighted average| = {max(agg_errors):.3e}",
            flush=True,
        )
    if recovery.get("recovered"):
        print(
            "SecAgg dropout recovery: "
            f"round {recovery['round']} dropped {', '.join(recovery['dropped'])}; "
            f"{recovery['shares']}/{len(recovery['survivors'])} survivor shares "
            "reconstructed the round.",
            flush=True,
        )
    print(f"Session status: {result['status']}", flush=True)


# ---------------------------------------------------------------------------
# End-to-end demo
# ---------------------------------------------------------------------------

def run_demo(
    *,
    rounds: int = 3,
    num_clients: int = 3,
    samples: int = 1800,
    batch_size: int = 32,
    steps_per_round: int = 4,
    seed: int = 42,
    noise_multiplier: float = 1.1,
    dropout_round: Optional[int] = None,
    data_dir: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Run the full in-process DP + SecAgg demo and return a serialisable summary.

    Parameters
    ----------
    rounds : Total federated rounds (>= 2 so at least one normal round runs).
    num_clients : Number of simulated banks (>= 3, one drops).
    samples : Total synthetic transactions before train/test splitting.
    batch_size : Target Poisson mini-batch size.
    steps_per_round : DP-SGD steps per client per round.
    seed : Seed for data generation, model init, and local batch sampling.
    noise_multiplier : DP-SGD Gaussian noise multiplier sigma.
    dropout_round : Which round to simulate the dropout (default: last round).
    data_dir / checkpoint_dir : Optional explicit directories; temp dirs are
        used otherwise.
    verbose : Print the header/table/footer (disable in tests).
    """
    if rounds < 2:
        raise ValueError("The demo needs at least 2 rounds (normal + dropout).")
    if num_clients < 3:
        raise ValueError("SecAgg dropout recovery needs at least 3 clients.")
    if dropout_round is None:
        dropout_round = rounds
    if not 1 <= dropout_round <= rounds:
        raise ValueError(
            f"dropout_round must be between 1 and {rounds}, got {dropout_round}"
        )

    # Preserve the caller's RNG state so importing/using the demo as a library
    # does not perturb later experiments or tests.
    saved_torch_rng = torch.get_rng_state()
    saved_numpy_rng = np.random.get_state()
    _set_seed(seed)

    # Snapshot mutable global configuration so the demo is side-effect free.
    orig = {
        "db_url": SERVER_CONFIG.database_url,
        "ckpt_dir": SERVER_CONFIG.checkpoint_dir,
        "num_clients": FL_CONFIG.num_clients,
        "min_fraction": FL_CONFIG.min_client_fraction,
        "batch_size": FL_CONFIG.batch_size,
        "local_epochs": FL_CONFIG.local_epochs,
        "round_timeout": FL_CONFIG.round_timeout_seconds,
        "mechanism": DP_CONFIG.mechanism,
        "noise": DP_CONFIG.noise_multiplier,
        "max_epsilon": DP_CONFIG.max_epsilon,
        "secagg_enabled": SECAGG_CONFIG.enabled,
        "secagg_secret": SECAGG_CONFIG.shared_secret,
        "secagg_self_mask": SECAGG_CONFIG.use_self_mask,
        "secagg_min_clients": SECAGG_CONFIG.min_clients,
    }
    orig_engine = db_module._engine
    orig_session_local = db_module._SessionLocal
    orig_partitioner = APP_STATE.partitioner
    orig_test_ds = APP_STATE.global_test_ds
    orig_aggregator = APP_STATE.aggregator

    tmp_ctx: Optional[tempfile.TemporaryDirectory] = None
    db = None
    demo_engine = None

    try:
        if data_dir is None or checkpoint_dir is None:
            tmp_ctx = tempfile.TemporaryDirectory(
                prefix="trustfed_secagg_demo_",
                ignore_cleanup_errors=True,
            )
            base = Path(tmp_ctx.name)
        else:
            base = None

        data_root = Path(data_dir) if data_dir is not None else base / "data"
        ckpt_root = (
            Path(checkpoint_dir) if checkpoint_dir is not None else base / "checkpoints"
        )
        data_root.mkdir(parents=True, exist_ok=True)
        ckpt_root.mkdir(parents=True, exist_ok=True)

        # -- Force DP + SecAgg on for the duration of the demo. --------------
        SERVER_CONFIG.database_url = f"sqlite:///{(data_root / 'demo.db').as_posix()}"
        SERVER_CONFIG.checkpoint_dir = str(ckpt_root)
        FL_CONFIG.num_clients = num_clients
        FL_CONFIG.min_client_fraction = 0.5
        FL_CONFIG.batch_size = batch_size
        FL_CONFIG.local_epochs = 1
        FL_CONFIG.round_timeout_seconds = 3600
        DP_CONFIG.mechanism = "gaussian"
        DP_CONFIG.noise_multiplier = max(float(noise_multiplier), 1e-6)
        DP_CONFIG.max_epsilon = max(DP_CONFIG.max_epsilon, float(rounds) * 5.0)
        SECAGG_CONFIG.enabled = True
        SECAGG_CONFIG.use_self_mask = True
        SECAGG_CONFIG.min_clients = 2
        SECAGG_CONFIG.shared_secret = f"trustfed-demo-secagg-{seed}"

        # -- Isolated database ----------------------------------------------
        demo_engine = get_engine(SERVER_CONFIG.database_url)
        create_all_tables(demo_engine)
        demo_session_factory = get_session_factory(demo_engine)
        db_module._engine = demo_engine
        db_module._SessionLocal = demo_session_factory
        db = demo_session_factory()

        # -- Small non-IID consortium ---------------------------------------
        data_cfg = DataConfig(
            num_samples=samples,
            fraud_ratio=0.06,
            dirichlet_alpha=0.5,
            dataset_path=str(data_root / "demo_transactions.parquet"),
            seed=seed,
            test_fraction=0.25,
        )
        partitioner = FederatedDataPartitioner(
            cfg=data_cfg, num_clients=num_clients
        )
        APP_STATE.partitioner = partitioner
        APP_STATE.global_test_ds = partitioner.get_global_test_dataset()
        APP_STATE.aggregator = FedAvgAggregator()
        APP_STATE.session_id = None
        APP_STATE.total_rounds = rounds
        APP_STATE.reset_for_new_session()

        client_ids = DEFAULT_CLIENT_IDS[:num_clients]
        dropped_id = client_ids[-1]

        start = start_session(
            SessionStartRequest(name="secagg_dp_demo", num_rounds=rounds), db
        )
        session_id = int(start["session_id"])
        for client_id in client_ids:
            register_client(
                RegisterRequest(client_id=client_id, name=client_id), db
            )

        clients: dict[str, DemoClient] = {}
        for index, client_id in enumerate(client_ids):
            train_ds, _ = partitioner.get_client_datasets(index)
            clients[client_id] = DemoClient(
                client_id=client_id,
                model=build_model(),
                train_ds=train_ds,
                dp_engine=DPEngine(),
            )

        if verbose:
            _print_header(
                rounds=rounds,
                num_clients=num_clients,
                samples=samples,
                batch_size=batch_size,
                steps_per_round=steps_per_round,
                session_id=session_id,
            )

        records: list[RoundRecord] = []
        recovery_info: dict[str, Any] = {
            "round": None,
            "dropped": [],
            "survivors": [],
            "shares": 0,
            "recovered": False,
        }

        for round_number in range(1, rounds + 1):
            weights_payload = get_global_weights()
            global_state = torch.load(
                io.BytesIO(base64.b64decode(weights_payload["state_dict_b64"])),
                map_location="cpu",
                weights_only=True,
            )
            participants = sorted(weights_payload["secagg"].get("participants") or [])
            if not participants:
                participants = sorted(client_ids)

            is_dropout_round = round_number == dropout_round
            if is_dropout_round:
                dropped = (
                    [dropped_id] if dropped_id in participants else [participants[-1]]
                )
                active = [cid for cid in participants if cid not in dropped]
            else:
                dropped = []
                active = list(participants)

            masked_updates: dict[str, dict[str, torch.Tensor]] = {}
            round_models: dict[str, nn.Module] = {}
            round_counts: dict[str, int] = {}
            mask_cancel_error: Optional[float] = None
            recovery_note = "not needed (masks cancel)"

            for client_id in active:
                client = clients[client_id]
                client.model.load_state_dict(global_state)

                local_loss, local_acc, eps_round, _, _ = _train_client_dp(
                    client,
                    steps=steps_per_round,
                    batch_size=batch_size,
                    seed=seed + round_number * 1000 + client_ids.index(client_id),
                )

                masked = mask_state_dict(
                    client.model.state_dict(),
                    client_id=client_id,
                    n_samples=len(client.train_ds),
                    participants=participants,
                    session_id=session_id,
                    round_number=round_number,
                    secret=SECAGG_CONFIG.shared_secret,
                    use_self_mask=SECAGG_CONFIG.use_self_mask,
                )
                masked_updates[client_id] = masked
                round_models[client_id] = client.model
                round_counts[client_id] = len(client.train_ds)

                receive_update(
                    _build_masked_update(
                        client,
                        round_number=round_number,
                        participants=participants,
                        session_id=session_id,
                        masked=masked,
                        local_loss=local_loss,
                        local_accuracy=local_acc,
                        epsilon_round=eps_round,
                    ),
                    BackgroundTasks(),
                    db,
                )

            if not is_dropout_round:
                # When every registered client has uploaded, receive_update()
                # triggers aggregation automatically.  The fallback handles a
                # quorum-only round without changing normal behaviour.
                if int(session_status(db)["current_round"]) < round_number:
                    _try_aggregate(db, time.time(), timed_out=True)
                mask_cancel_error = _mask_cancellation_error(
                    masked_updates, round_models, round_counts, active
                )
            else:
                # The server has only 2 of 3 expected updates: tell it the
                # round timed out so it advertises a SecAgg recovery request.
                _try_aggregate(db, time.time(), timed_out=True)
                pending = session_status(db)["secagg_recovery"]
                if pending is None:
                    raise RuntimeError(
                        "SecAgg recovery was not advertised after the simulated dropout"
                    )
                if int(pending["round"]) != round_number:
                    raise RuntimeError(
                        f"Recovery advertised for round {pending['round']}, "
                        f"expected {round_number}"
                    )
                if list(pending["dropped"]) != dropped:
                    raise RuntimeError(
                        f"Recovery dropped set {pending['dropped']} != {dropped}"
                    )

                for client_id in active:
                    _submit_recovery(
                        clients[client_id],
                        round_number=round_number,
                        participants=participants,
                        dropped=dropped,
                        session_id=session_id,
                        db=db,
                    )

                recovery_info = {
                    "round": round_number,
                    "dropped": list(dropped),
                    "survivors": list(active),
                    "shares": len(active),
                    "recovered": session_status(db)["secagg_recovery"] is None,
                }
                recovery_note = (
                    f"{len(active)}/{len(active)} shares ({', '.join(dropped)})"
                )

            summary = get_summary(db)
            if int(summary["current_round"]) < round_number:
                raise RuntimeError(
                    f"Round {round_number} did not complete"
                    + (
                        f": {summary.get('stop_reason')}"
                        if summary.get("stop_reason")
                        else ""
                    )
                )

            metrics = _evaluate_model(
                APP_STATE.aggregator.global_model, APP_STATE.global_test_ds
            )
            agg_error = _aggregation_error(
                APP_STATE.aggregator.global_model.state_dict(),
                round_models,
                round_counts,
            )

            record = RoundRecord(
                round=round_number,
                status="recovered" if is_dropout_round else "completed",
                active=sorted(summary["active_client_ids"]),
                dropped=sorted(summary["dropped_client_ids"]),
                recovery=recovery_note,
                cumulative_epsilon=round(
                    float(summary["cumulative_epsilon"]), 6
                ),
                loss=metrics["loss"],
                accuracy=metrics["accuracy"],
                auprc=metrics["auprc"],
                auc_roc=metrics["auc_roc"],
                aggregation_error=agg_error,
                mask_cancellation_error=mask_cancel_error,
                local_epsilon=round(
                    max(clients[cid].cumulative_epsilon for cid in active), 6
                ),
            )
            records.append(record)

            if verbose:
                print(
                    f"[round {round_number}/{rounds}] {record.status:<9} "
                    f"active={len(record.active)} dropped={len(record.dropped)} "
                    f"eps_cum={record.cumulative_epsilon:.4f} "
                    f"auprc={record.auprc:.4f}",
                    flush=True,
                )

        summary = get_summary(db)
        final = records[-1]
        result: dict[str, Any] = {
            "success": summary["status"] == "completed",
            "session_id": session_id,
            "rounds": [asdict(record) for record in records],
            "dropout_round": dropout_round,
            "recovery": recovery_info,
            "final": asdict(final),
            "cumulative_epsilon": final.cumulative_epsilon,
            "status": summary["status"],
            "stop_reason": summary["stop_reason"],
            "num_clients": num_clients,
            "samples": samples,
        }

        if verbose:
            _print_table(records)
            _print_footer(result)
        return result

    finally:
        # -- Restore global state -------------------------------------------
        try:
            if db is not None:
                db.close()
        finally:
            try:
                if demo_engine is not None:
                    demo_engine.dispose()
            finally:
                db_module._engine = orig_engine
                db_module._SessionLocal = orig_session_local
                APP_STATE.reset_for_new_session()
                APP_STATE.session_id = None
                APP_STATE.partitioner = orig_partitioner
                APP_STATE.global_test_ds = orig_test_ds
                APP_STATE.aggregator = orig_aggregator

                SERVER_CONFIG.database_url = orig["db_url"]
                SERVER_CONFIG.checkpoint_dir = orig["ckpt_dir"]
                FL_CONFIG.num_clients = orig["num_clients"]
                FL_CONFIG.min_client_fraction = orig["min_fraction"]
                FL_CONFIG.batch_size = orig["batch_size"]
                FL_CONFIG.local_epochs = orig["local_epochs"]
                FL_CONFIG.round_timeout_seconds = orig["round_timeout"]
                DP_CONFIG.mechanism = orig["mechanism"]
                DP_CONFIG.noise_multiplier = orig["noise"]
                DP_CONFIG.max_epsilon = orig["max_epsilon"]
                SECAGG_CONFIG.enabled = orig["secagg_enabled"]
                SECAGG_CONFIG.shared_secret = orig["secagg_secret"]
                SECAGG_CONFIG.use_self_mask = orig["secagg_self_mask"]
                SECAGG_CONFIG.min_clients = orig["secagg_min_clients"]

                torch.set_rng_state(saved_torch_rng)
                np.random.set_state(saved_numpy_rng)

                if tmp_ctx is not None:
                    tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "In-process TrustFed demo with client-side DP-SGD and "
            "pairwise-masking Secure Aggregation plus dropout recovery."
        )
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--samples", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps-per-round", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-multiplier", type=float, default=1.1)
    parser.add_argument(
        "--dropout-round",
        type=int,
        default=None,
        help="Round in which one client drops (default: the final round)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the summary table (still returns success/failure)",
    )
    args = parser.parse_args(argv)

    result = run_demo(
        rounds=args.rounds,
        num_clients=args.clients,
        samples=args.samples,
        batch_size=args.batch_size,
        steps_per_round=args.steps_per_round,
        seed=args.seed,
        noise_multiplier=args.noise_multiplier,
        dropout_round=args.dropout_round,
        verbose=not args.quiet,
    )
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
