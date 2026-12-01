"""
FastAPI orchestrator — the central TrustFed server.

Responsibilities
----------------
- Client registration & authentication (shared API secret in header).
- Global model broadcast (GET /model/weights).
- Client update reception (POST /model/update).
- Round synchronisation & FedAvg aggregation on deadline.
- Global evaluation after each round.
- Metrics persistence in SQLite via SQLAlchemy.
- REST endpoints for dashboard / monitoring.
"""
from __future__ import annotations

import base64
import datetime
import hmac
import io
import json
import logging
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import torch
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sqlalchemy.orm import Session

from trustfed.config import FL_CONFIG, DP_CONFIG, SECAGG_CONFIG, SERVER_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.models.fraud_net import FraudNet
from trustfed.privacy.secagg import SecAggError, combine_recovery_corrections
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.server.database import (
    ClientNode,
    ClientUpdate,
    Checkpoint,
    FLSession,
    RoundLog,
    get_db,
    init_db,
    utcnow,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Application-level state (shared across request handlers)
# ---------------------------------------------------------------------------

class AppState:
    """Mutable server-side state shared across rounds."""

    def __init__(self) -> None:
        self.aggregator = FedAvgAggregator()
        self.partitioner = FederatedDataPartitioner()
        self.global_test_ds = self.partitioner.get_global_test_dataset()

        self.session_id: Optional[int] = None
        self.session_name: str = "default"
        self.current_round: int = 0
        self.total_rounds: int = FL_CONFIG.num_rounds
        self.round_start_time: Optional[float] = None
        self.latest_checkpoint: Optional[str] = None

        # Pending updates for the current round: {client_id: update_dict}
        self._updates: dict[str, dict] = {}
        self._registered_clients: set[str] = set()
        self._dropped_clients: set[str] = set()
        self._lock = threading.Lock()
        self._agg_lock = threading.Lock()

        # SecAgg dropout recovery state for the current round.
        self.secagg_pending: Optional[dict] = None
        self._secagg_recoveries: dict[str, dict] = {}

        # Cumulative epsilon tracked server-side across a session.  This is the
        # worst-case (max) per-round client spend, not an average, so a single
        # high-spend client cannot be hidden by low-spend peers.
        self.cumulative_epsilon: float = 0.0
        self.round_epsilon: float = 0.0

        # Metrics from the most recently aggregated round (loss, accuracy,
        # F1, AUC-ROC, AUPRC).  Cached in memory so dashboards can show an
        # AUPRC KPI without a database schema change.
        self.latest_metrics: dict[str, float] = {}

        # How many clients the session expects (set at session start).  Quorum
        # is computed against this value, not the number currently registered.
        self.expected_clients: int = 0

        # Set when the session is terminated early (quorum failure, budget cap).
        self.session_stopped: bool = False
        self.stop_reason: Optional[str] = None

    def register_client(self, client_id: str) -> None:
        with self._lock:
            self._registered_clients.add(client_id)
            # Explicit (re-)registration is the only way out of the dropped set.
            self._dropped_clients.discard(client_id)

    def is_registered(self, client_id: str) -> bool:
        with self._lock:
            return client_id in self._registered_clients

    def is_dropped(self, client_id: str) -> bool:
        with self._lock:
            return client_id in self._dropped_clients

    def add_update(self, client_id: str, update: dict) -> None:
        with self._lock:
            self._updates[client_id] = update

    def get_updates(self) -> list[dict]:
        with self._lock:
            return list(self._updates.values())

    def clear_updates(self) -> None:
        with self._lock:
            self._updates.clear()

    def set_secagg_pending(self, pending: Optional[dict]) -> None:
        with self._lock:
            self.secagg_pending = pending
            if pending is None:
                self._secagg_recoveries.clear()

    def add_secagg_recovery(self, client_id: str, meta: dict) -> None:
        with self._lock:
            self._secagg_recoveries[client_id] = meta

    def get_secagg_recoveries(self) -> dict[str, dict]:
        with self._lock:
            return dict(self._secagg_recoveries)

    def clear_secagg_state(self) -> None:
        with self._lock:
            self.secagg_pending = None
            self._secagg_recoveries.clear()

    def num_registered(self) -> int:
        with self._lock:
            return len(self._registered_clients)

    def num_dropped(self) -> int:
        with self._lock:
            return len(self._dropped_clients)

    def active_client_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._registered_clients)

    def dropped_client_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._dropped_clients)

    def reset_for_new_session(self) -> None:
        """
        Clear per-session membership and round state.

        Registered clients belong to a single session: old registrations must
        not leak into a new one.  Clients are expected to re-register when they
        observe a new session id (the client node does this automatically).
        """
        with self._lock:
            self._registered_clients.clear()
            self._dropped_clients.clear()
            self._updates.clear()
            self.secagg_pending = None
            self._secagg_recoveries.clear()
        self.expected_clients = 0
        self.current_round = 0
        self.cumulative_epsilon = 0.0
        self.round_epsilon = 0.0
        self.latest_metrics = {}
        self.session_stopped = False
        self.stop_reason = None
        self.round_start_time = None
        self.latest_checkpoint = None

    def mark_stragglers_dropped(self, responded_ids: set[str]) -> list[str]:
        """Move active clients that missed the round deadline to dropped set."""
        with self._lock:
            missing = sorted(self._registered_clients - responded_ids)
            for cid in missing:
                self._registered_clients.discard(cid)
                self._dropped_clients.add(cid)
            return missing

    def num_responded(self) -> int:
        with self._lock:
            return len(self._updates)

    def quorum_size(self) -> int:
        """
        Number of client updates required to advance a round.

        Quorum is ``ceil(min_client_fraction * expected_clients)`` with a hard
        floor of 2: a single client must never be able to satisfy quorum.
        """
        expected = self.expected_clients
        if expected <= 0:
            expected = len(self._registered_clients) + len(self._dropped_clients)
        if expected <= 0:
            return 2
        required = math.ceil(self.aggregator.fl_cfg.min_client_fraction * expected)
        return max(2, required)

    def has_quorum(self) -> bool:
        """True when enough distinct clients responded and at least 2 did."""
        with self._lock:
            responded = len(self._updates)
        return responded >= self.quorum_size()

    def all_clients_responded(self) -> bool:
        """
        True when at least 2 clients are registered and every active registered
        client has submitted an update this round.
        """
        with self._lock:
            if len(self._registered_clients) < 2:
                return False
            if len(self._updates) < 2:
                return False
            return len(self._updates) >= len(self._registered_clients)

    def is_training_active(self) -> bool:
        return (
            self.session_id is not None
            and not self.session_stopped
            and self.current_round < self.total_rounds
        )


APP_STATE = AppState()


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB and global state on startup."""
    init_db()
    logger.info("TrustFed orchestrator started — DB initialised.")
    yield
    logger.info("TrustFed orchestrator shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TrustFed Orchestrator",
    description="Privacy-preserving Federated Learning for financial fraud detection.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def verify_auth(x_api_key: str = Header(...)) -> None:
    """
    Validate the shared API secret in constant time.

    Empty or whitespace-only supplied keys are rejected.  A missing or
    whitespace-only configured ``FL_API_SECRET`` also fails closed rather than
    accepting an empty key.
    """
    supplied = x_api_key or ""
    configured = SERVER_CONFIG.api_secret or ""

    if not configured.strip():
        logger.error(
            "Authentication is enabled but FL_API_SECRET is empty/whitespace; "
            "rejecting all requests."
        )
        raise HTTPException(status_code=401, detail="Invalid API key")

    if not supplied.strip():
        raise HTTPException(status_code=401, detail="Invalid API key")

    # ``compare_digest`` avoids leaking how many leading bytes matched.
    if not hmac.compare_digest(
        supplied.encode("utf-8"), configured.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid API key")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    client_id: str
    name: Optional[str] = None


class UpdateRequest(BaseModel):
    client_id: str
    round_number: int
    state_dict_b64: str          # base64-encoded torch state dict bytes
    n_samples: int
    local_loss: Optional[float] = None
    local_accuracy: Optional[float] = None
    epsilon_spent: Optional[float] = 0.0

    # Secure Aggregation metadata.  ``state_dict_b64`` contains the masked,
    # sample-weighted state dict; ``secagg_b64`` contains the participant and
    # session identifiers serialised with torch.save.  Mask-cancellation shares
    # for dropped peers are sent separately to /model/secagg/recovery.
    secagg_masked: bool = False
    secagg_b64: Optional[str] = None


class SessionStartRequest(BaseModel):
    name: str = "default"
    num_rounds: Optional[int] = None


class SecAggRecoveryRequest(BaseModel):
    """Mask-cancellation shares from a surviving client for a dropped peer."""

    client_id: str
    round_number: int
    secagg_b64: str


# ---------------------------------------------------------------------------
# Helper: global evaluation
# ---------------------------------------------------------------------------

def _evaluate_global_model(model: FraudNet) -> dict[str, float]:
    """Evaluate the global model on the held-out test set."""
    model.eval()
    test_ds = APP_STATE.global_test_ds
    all_logits: list[float] = []
    all_labels: list[int] = []

    with torch.no_grad():
        # Process in mini-batches
        batch_size = 512
        for start in range(0, len(test_ds), batch_size):
            X_batch = test_ds.X[start : start + batch_size]
            y_batch = test_ds.y[start : start + batch_size]
            logits = model(X_batch)
            all_logits.extend(logits.tolist())
            all_labels.extend(y_batch.int().tolist())

    logits_t = torch.tensor(all_logits)
    labels_t = torch.tensor(all_labels)

    # BCE loss
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits_t, labels_t.float()
    ).item()

    probs = torch.sigmoid(logits_t).numpy()
    preds = (probs >= 0.5).astype(int)
    labels_np = np.array(all_labels)

    metrics = {
        "loss": round(loss, 6),
        "accuracy": round(accuracy_score(labels_np, preds), 6),
        "f1": round(f1_score(labels_np, preds, zero_division=0), 6),
        "precision": round(precision_score(labels_np, preds, zero_division=0), 6),
        "recall": round(recall_score(labels_np, preds, zero_division=0), 6),
    }
    try:
        metrics["auc_roc"] = round(roc_auc_score(labels_np, probs), 6)
    except Exception:
        metrics["auc_roc"] = 0.0
    try:
        metrics["auprc"] = round(average_precision_score(labels_np, probs), 6)
    except Exception:
        metrics["auprc"] = 0.0
    return metrics


# ---------------------------------------------------------------------------
# Session termination helper
# ---------------------------------------------------------------------------

def _stop_session(db: Session, reason: str, status: str = "failed") -> None:
    """
    Terminate the active session early and stop any further training.

    Persists the terminal status (``failed`` by default) and clears pending
    round state so the straggler watchdog does not keep retrying forever.
    """
    APP_STATE.session_stopped = True
    APP_STATE.stop_reason = reason
    APP_STATE.clear_updates()
    APP_STATE.clear_secagg_state()

    session_id = APP_STATE.session_id
    if session_id is not None:
        session_obj = db.query(FLSession).filter_by(id=session_id).first()
        if session_obj is not None and session_obj.status == "running":
            session_obj.status = status
            session_obj.current_round = APP_STATE.current_round
            db.commit()

    logger.error("Session %s stopped (%s): %s", session_id, status, reason)


# ---------------------------------------------------------------------------
# Background task: attempt aggregation
# ---------------------------------------------------------------------------

def _try_aggregate(db: Session, round_start: float, timed_out: bool = False) -> None:
    """
    Attempt FedAvg aggregation.  Called after each client update and
    also by the straggler-timeout background task.

    On timeout, the round either proceeds with the responding quorum (marking
    stragglers dropped) or — if quorum cannot be met — the session is marked
    failed instead of waiting forever.
    """
    with APP_STATE._agg_lock:
        if not APP_STATE.is_training_active():
            return

        updates = APP_STATE.get_updates()
        target_round = APP_STATE.current_round + 1

        if timed_out:
            if not APP_STATE.has_quorum():
                _stop_session(
                    db,
                    f"round {target_round} timed out with "
                    f"{len(updates)}/{APP_STATE.num_registered()} responses; "
                    f"quorum of {APP_STATE.quorum_size()} not met",
                    status="failed",
                )
                return

            responded_ids = {u["client_id"] for u in updates}
            dropped = APP_STATE.mark_stragglers_dropped(responded_ids)
            if dropped:
                logger.warning(
                    "Client(s) %s missed round %d deadline — marked dropped; "
                    "continuing with %d active client(s).",
                    dropped, target_round, APP_STATE.num_registered(),
                )
                for cid in dropped:
                    node = db.query(ClientNode).filter_by(client_id=cid).first()
                    if node:
                        node.is_active = False

        if not updates or not APP_STATE.has_quorum():
            return  # wait for more clients

        # Build state-dict list from base64 payloads
        client_updates_for_agg: list[dict] = []
        secagg_enabled = bool(SECAGG_CONFIG.enabled)
        try:
            for u in updates:
                raw = base64.b64decode(u["state_dict_b64"])
                buf = io.BytesIO(raw)
                sd = torch.load(buf, map_location="cpu", weights_only=True)
                entry = {
                    "state_dict": sd,
                    "n_samples": u["n_samples"],
                    "client_id": u["client_id"],
                }
                if secagg_enabled:
                    if not u.get("secagg_masked") or not u.get("secagg_b64"):
                        raise SecAggError(
                            f"Client '{u['client_id']}' did not provide SecAgg "
                            "masked update metadata"
                        )
                    meta_buf = io.BytesIO(base64.b64decode(u["secagg_b64"]))
                    entry["secagg"] = torch.load(
                        meta_buf, map_location="cpu", weights_only=True
                    )
                client_updates_for_agg.append(entry)
        except Exception as exc:
            _stop_session(
                db,
                f"round {target_round} update decoding failed: {exc}",
                status="failed",
            )
            return

        # Aggregate (plain FedAvg, or pairwise-masked SecAgg).
        round_wall_start = APP_STATE.round_start_time or round_start
        try:
            if secagg_enabled:
                participants = set(
                    client_updates_for_agg[0]["secagg"].get("participants", [])
                )
                responded_ids = {
                    entry["client_id"] for entry in client_updates_for_agg
                }
                for entry in client_updates_for_agg:
                    declared = set(entry["secagg"].get("participants", []))
                    if declared != participants:
                        raise SecAggError(
                            "Clients disagree on the SecAgg participant list"
                        )
                if not responded_ids.issubset(participants):
                    raise SecAggError(
                        "A responding client is absent from the declared "
                        "SecAgg participant list"
                    )

                dropped_secagg = sorted(participants - responded_ids)
                if dropped_secagg:
                    pending = APP_STATE.secagg_pending
                    active_ids = sorted(responded_ids)
                    if pending is None or pending.get("round") != target_round:
                        APP_STATE.set_secagg_pending(
                            {
                                "round": target_round,
                                "session_id": APP_STATE.session_id,
                                "participants": sorted(participants),
                                "active": active_ids,
                                "dropped": dropped_secagg,
                                "deadline": time.time()
                                + FL_CONFIG.round_timeout_seconds,
                            }
                        )
                        logger.warning(
                            "SecAgg round %d has dropped client(s) %s; waiting "
                            "for mask-cancellation shares from %s.",
                            target_round, dropped_secagg, active_ids,
                        )
                        return

                    if time.time() > float(pending.get("deadline", 0.0)):
                        _stop_session(
                            db,
                            f"round {target_round} SecAgg dropout recovery "
                            f"timed out for {dropped_secagg}",
                            status="failed",
                        )
                        return

                    recoveries = APP_STATE.get_secagg_recoveries()
                    missing = set(active_ids) - set(recoveries)
                    if missing:
                        logger.info(
                            "SecAgg round %d still waiting for recovery "
                            "shares from %s.",
                            target_round, sorted(missing),
                        )
                        return

                    recovery_entries = [
                        {"client_id": cid, "secagg": meta}
                        for cid, meta in recoveries.items()
                    ]
                    corrections = combine_recovery_corrections(
                        recovery_entries, dropped_secagg
                    )
                    APP_STATE.aggregator.aggregate_secagg(
                        client_updates_for_agg,
                        dropped_client_ids=dropped_secagg,
                        recovery_corrections=corrections,
                    )
                    APP_STATE.clear_secagg_state()
                    logger.warning(
                        "SecAgg recovered dropped client(s) %s for round %d.",
                        dropped_secagg, target_round,
                    )
                else:
                    APP_STATE.aggregator.aggregate_secagg(
                        client_updates_for_agg,
                        dropped_client_ids=[],
                        recovery_corrections={},
                    )
                    APP_STATE.clear_secagg_state()
            else:
                APP_STATE.aggregator.aggregate(client_updates_for_agg)
        except SecAggError as exc:
            _stop_session(
                db,
                f"round {target_round} SecAgg aggregation failed: {exc}",
                status="failed",
            )
            return
        duration = time.time() - round_wall_start

        # Evaluate
        metrics = _evaluate_global_model(APP_STATE.aggregator.global_model)
        APP_STATE.latest_metrics = dict(metrics)

        # Server-side privacy budget: worst-case (max) client spend this round.
        epsilons = [float(u.get("epsilon_spent", 0.0) or 0.0) for u in updates]
        round_epsilon = max(epsilons) if epsilons else 0.0
        APP_STATE.round_epsilon = round_epsilon
        APP_STATE.cumulative_epsilon += round_epsilon
        budget_exceeded = APP_STATE.cumulative_epsilon > DP_CONFIG.max_epsilon

        # Checkpoint
        ckpt_path = APP_STATE.aggregator.save_checkpoint(
            metadata=metrics, session_id=APP_STATE.session_id
        )
        APP_STATE.latest_checkpoint = ckpt_path

        # Persist to DB
        round_log = RoundLog(
            session_id=APP_STATE.session_id,
            round_number=target_round,
            global_loss=metrics["loss"],
            global_accuracy=metrics["accuracy"],
            global_f1=metrics["f1"],
            global_precision=metrics["precision"],
            global_recall=metrics["recall"],
            auc_roc=metrics.get("auc_roc"),
            num_clients_participated=len(updates),
            cumulative_epsilon=APP_STATE.cumulative_epsilon,
            duration_seconds=round(duration, 3),
            checkpoint_path=ckpt_path,
        )
        db.add(round_log)
        db.flush()

        for u in updates:
            db.add(ClientUpdate(
                round_log_id=round_log.id,
                client_id_fk=u["client_id"],
                n_samples=u["n_samples"],
                local_loss=u.get("local_loss"),
                local_accuracy=u.get("local_accuracy"),
                epsilon_spent=u.get("epsilon_spent"),
            ))

        # Update session
        session_obj = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
        if session_obj:
            session_obj.current_round = target_round
            if budget_exceeded:
                session_obj.status = "failed"
            elif target_round >= APP_STATE.total_rounds:
                session_obj.status = "completed"

        db.add(Checkpoint(
            session_id=APP_STATE.session_id,
            round_number=target_round,
            file_path=ckpt_path,
        ))

        db.commit()

        # Advance state
        APP_STATE.current_round = target_round
        APP_STATE.clear_updates()
        APP_STATE.round_start_time = time.time()

        logger.info(
            "Round %d complete | loss=%.4f acc=%.4f f1=%.4f ε_round=%.4f ε_cum=%.4f",
            target_round, metrics["loss"], metrics["accuracy"],
            metrics["f1"], round_epsilon, APP_STATE.cumulative_epsilon,
        )

        if budget_exceeded:
            _stop_session(
                db,
                f"privacy budget exceeded: cumulative ε "
                f"{APP_STATE.cumulative_epsilon:.4f} > "
                f"max {DP_CONFIG.max_epsilon:.4f}",
                status="failed",
            )


# ---------------------------------------------------------------------------
# Background straggler watchdog
# ---------------------------------------------------------------------------

def _check_round_timeout(db: Session, now: Optional[float] = None) -> bool:
    """
    Single watchdog tick.  Returns True if the timeout was handled.

    Aggregates when a quorum of clients has responded; otherwise marks the
    session failed so it cannot stay ``running`` forever.
    """
    if not APP_STATE.is_training_active():
        return False
    if APP_STATE.round_start_time is None:
        return False

    now = time.time() if now is None else now
    elapsed = now - APP_STATE.round_start_time
    if elapsed < FL_CONFIG.round_timeout_seconds:
        return False

    if APP_STATE.has_quorum():
        logger.warning(
            "Round timeout (%.1fs elapsed) — aggregating %d/%d clients.",
            elapsed, APP_STATE.num_responded(), APP_STATE.num_registered(),
        )
        _try_aggregate(db, APP_STATE.round_start_time, timed_out=True)
    else:
        _stop_session(
            db,
            f"round {APP_STATE.current_round + 1} timed out after "
            f"{elapsed:.1f}s with {APP_STATE.num_responded()} response(s); "
            f"quorum of {APP_STATE.quorum_size()} not met",
            status="failed",
        )
    return True


def _straggler_watchdog() -> None:
    """
    Background thread: checks every 2 s and forces aggregation, or fails the
    session when quorum cannot be met, once the round timeout elapses.
    """
    from trustfed.server.database import get_session_factory, get_engine
    Session = get_session_factory(get_engine())

    while True:
        time.sleep(2)
        db = Session()
        try:
            _check_round_timeout(db)
        except Exception:  # pragma: no cover - defensive for daemon thread
            logger.exception("Straggler watchdog tick failed")
        finally:
            db.close()


threading.Thread(target=_straggler_watchdog, daemon=True).start()


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """
    Send root probes to the companion web dashboard.

    The HTML dashboard is served by ``dashboard/monitor.py`` (GET /) on a
    separate port; the orchestrator only exposes the REST API.  Redirecting
    keeps ``GET /`` useful instead of returning a 404.
    """
    return RedirectResponse(url=SERVER_CONFIG.dashboard_url, status_code=307)


@app.get("/v1/models", dependencies=[Depends(verify_auth)])
def list_models() -> dict:
    """
    OpenAI-compatible model listing for external reachability probes.

    Read-only and auth-protected like the rest of the API.  Returning a valid
    listing keeps clients that probe ``/v1/models`` from logging 404s.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": "trustfed-fraud-detector",
                "object": "model",
                "owned_by": "trustfed",
            }
        ],
    }


@app.get("/health")
def health_check() -> dict:
    """Liveness probe."""
    return {"status": "ok", "timestamp": utcnow().isoformat()}


# -- Session management -----------------------------------------------------

@app.post("/session/start", dependencies=[Depends(verify_auth)])
def start_session(req: SessionStartRequest, db: Session = Depends(get_db)) -> dict:
    """Start a new federated learning session."""
    num_rounds = req.num_rounds or FL_CONFIG.num_rounds
    session = FLSession(name=req.name, status="running", total_rounds=num_rounds)
    db.add(session)
    db.commit()
    db.refresh(session)

    APP_STATE.session_id = session.id
    APP_STATE.session_name = req.name
    APP_STATE.total_rounds = num_rounds

    # Clear ALL per-session membership and round state.  Registrations from a
    # previous session must not count towards this session's quorum; clients
    # re-register when they detect the new session id.
    APP_STATE.reset_for_new_session()

    # Reset global model for this new session.
    APP_STATE.aggregator = FedAvgAggregator()

    # Quorum denominator for this session (can be overridden per-session).
    APP_STATE.expected_clients = FL_CONFIG.num_clients
    APP_STATE.round_start_time = time.time()

    logger.info("Session %d started: %s (%d rounds)", session.id, req.name, num_rounds)
    return {"session_id": session.id, "name": req.name, "num_rounds": num_rounds}


@app.get("/session/status", dependencies=[Depends(verify_auth)])
def session_status(db: Session = Depends(get_db)) -> dict:
    """Return current session status."""
    if APP_STATE.session_id is None:
        return {
            "status": "no_active_session",
            "num_registered_clients": APP_STATE.num_registered(),
        }
    session = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
    pending = APP_STATE.secagg_pending
    recovery = None
    if pending is not None:
        recovery = {
            "round": pending.get("round"),
            "session_id": pending.get("session_id"),
            "participants": list(pending.get("participants", [])),
            "active": list(pending.get("active", [])),
            "dropped": list(pending.get("dropped", [])),
            "deadline": pending.get("deadline"),
        }
    return {
        "session_id": APP_STATE.session_id,
        "status": session.status if session else "unknown",
        "current_round": APP_STATE.current_round,
        "total_rounds": APP_STATE.total_rounds,
        "num_registered_clients": APP_STATE.num_registered(),
        "num_responded_this_round": APP_STATE.num_responded(),
        "cumulative_epsilon": APP_STATE.cumulative_epsilon,
        "quorum_size": APP_STATE.quorum_size(),
        "stop_reason": APP_STATE.stop_reason,
        "secagg_recovery": recovery,
    }


# -- Client registration ----------------------------------------------------

@app.post("/client/register", dependencies=[Depends(verify_auth)])
def register_client(req: RegisterRequest, db: Session = Depends(get_db)) -> dict:
    """Register a bank node with the orchestrator."""
    existing = db.query(ClientNode).filter_by(client_id=req.client_id).first()
    if existing:
        existing.last_seen = utcnow()
        existing.is_active = True
        db.commit()
    else:
        node = ClientNode(
            client_id=req.client_id,
            name=req.name or req.client_id,
            last_seen=utcnow(),
        )
        db.add(node)
        db.commit()

    APP_STATE.register_client(req.client_id)
    # Start the round clock the moment the first client registers
    if APP_STATE.round_start_time is None:
        APP_STATE.round_start_time = time.time()
    logger.info("Client registered: %s (total registered: %d)", req.client_id, APP_STATE.num_registered())
    return {"message": "registered", "client_id": req.client_id}


@app.get("/clients", dependencies=[Depends(verify_auth)])
def list_clients(db: Session = Depends(get_db)) -> dict:
    """List all registered clients."""
    nodes = db.query(ClientNode).filter_by(is_active=True).all()
    return {
        "clients": [
            {
                "client_id": n.client_id,
                "name": n.name,
                "last_seen": n.last_seen.isoformat() if n.last_seen else None,
            }
            for n in nodes
        ]
    }


# -- Model distribution -----------------------------------------------------

@app.get("/model/weights", dependencies=[Depends(verify_auth)])
def get_global_weights() -> dict:
    """
    Broadcast current global model weights to clients.
    Returns base64-encoded PyTorch state dict bytes.
    """
    weights_bytes = APP_STATE.aggregator.get_global_weights_bytes()
    return {
        "round": APP_STATE.current_round,
        "state_dict_b64": base64.b64encode(weights_bytes).decode("utf-8"),
        "is_training_active": APP_STATE.is_training_active(),
        "secagg": {
            "enabled": bool(SECAGG_CONFIG.enabled),
            "session_id": APP_STATE.session_id,
            "round": APP_STATE.current_round + 1,
            "participants": APP_STATE.active_client_ids(),
        },
    }


# -- Client update reception ------------------------------------------------

@app.post("/model/update", dependencies=[Depends(verify_auth)])
def receive_update(
    req: UpdateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict:
    """
    Accept a privacy-protected parameter update from a client node.

    After storing the update, attempt FedAvg aggregation if quorum is met.
    """
    if not APP_STATE.is_training_active():
        raise HTTPException(status_code=400, detail="No active training session.")

    if req.round_number != APP_STATE.current_round + 1:
        raise HTTPException(
            status_code=400,
            detail=f"Stale update: expected round {APP_STATE.current_round + 1}, got {req.round_number}",
        )

    # A dropped client must not silently rejoin just by submitting an update.
    # Only an explicit /client/register call can clear its dropped status.
    if APP_STATE.is_dropped(req.client_id):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Client '{req.client_id}' was dropped for missing a round "
                "deadline; re-register before sending updates."
            ),
        )

    # Ensure sender is counted in registered clients
    if not APP_STATE.is_registered(req.client_id):
        APP_STATE.register_client(req.client_id)
    if APP_STATE.round_start_time is None:
        APP_STATE.round_start_time = time.time()

    if SECAGG_CONFIG.enabled and not (req.secagg_masked and req.secagg_b64):
        raise HTTPException(
            status_code=400,
            detail=(
                "Secure Aggregation is enabled on the server; clients must "
                "submit masked updates with SecAgg recovery metadata."
            ),
        )

    # Store update
    APP_STATE.add_update(
        req.client_id,
        {
            "client_id": req.client_id,
            "state_dict_b64": req.state_dict_b64,
            "n_samples": req.n_samples,
            "local_loss": req.local_loss,
            "local_accuracy": req.local_accuracy,
            "epsilon_spent": req.epsilon_spent,
            "secagg_masked": req.secagg_masked,
            "secagg_b64": req.secagg_b64,
        },
    )

    # Update client last_seen
    node = db.query(ClientNode).filter_by(client_id=req.client_id).first()
    if node:
        node.last_seen = utcnow()
        db.commit()

    logger.info(
        "Update received from %s (round %d, %d samples, ε=%.4f)",
        req.client_id, req.round_number, req.n_samples,
        req.epsilon_spent or 0.0,
    )

    # Aggregate only when ALL registered clients have responded.
    # This prevents early aggregation that would lock out slower clients.
    if APP_STATE.all_clients_responded():
        logger.info(
            "All %d clients responded — triggering aggregation for round %d.",
            APP_STATE.num_registered(), req.round_number,
        )
        _try_aggregate(db, APP_STATE.round_start_time or time.time())

    return {
        "message": "update received",
        "responded": APP_STATE.num_responded(),
        "registered": APP_STATE.num_registered(),
        "quorum_met": APP_STATE.has_quorum(),
    }


@app.post("/model/secagg/recovery", dependencies=[Depends(verify_auth)])
def receive_secagg_recovery(
    req: SecAggRecoveryRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict:
    """
    Accept mask-cancellation shares for clients that dropped this round.

    Only surviving clients may submit, and only for the dropped peers
    advertised in ``/session/status``.  Once every survivor has submitted,
    the round is aggregated without revealing masks shared among survivors.
    """
    if not APP_STATE.is_training_active():
        raise HTTPException(status_code=400, detail="No active training session.")

    pending = APP_STATE.secagg_pending
    if pending is None:
        raise HTTPException(
            status_code=400, detail="No SecAgg recovery is pending."
        )
    if req.round_number != pending.get("round"):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Recovery is for round {pending.get('round')}, "
                f"got {req.round_number}"
            ),
        )
    if req.client_id not in pending.get("active", []):
        raise HTTPException(
            status_code=409,
            detail=f"Client '{req.client_id}' is not an active survivor.",
        )

    meta_buf = io.BytesIO(base64.b64decode(req.secagg_b64))
    meta = torch.load(meta_buf, map_location="cpu", weights_only=True)
    if set(meta.get("participants", [])) != set(pending.get("participants", [])):
        raise HTTPException(
            status_code=400,
            detail="Recovery shares declare a different participant list.",
        )
    for drop_id in pending.get("dropped", []):
        if drop_id not in meta.get("pair_corrections", {}):
            raise HTTPException(
                status_code=400,
                detail=f"Recovery shares missing dropped client '{drop_id}'.",
            )

    APP_STATE.add_secagg_recovery(req.client_id, meta)
    logger.info(
        "SecAgg recovery shares received from %s for round %d (dropped=%s).",
        req.client_id, req.round_number, pending.get("dropped", []),
    )

    _try_aggregate(
        db,
        APP_STATE.round_start_time or time.time(),
        timed_out=True,
    )

    return {
        "message": "recovery received",
        "round": req.round_number,
        "received": len(APP_STATE.get_secagg_recoveries()),
        "required": len(pending.get("active", [])),
        "current_round": APP_STATE.current_round,
    }


# -- Metrics / monitoring ---------------------------------------------------

@app.get("/metrics/rounds", dependencies=[Depends(verify_auth)])
def get_round_metrics(db: Session = Depends(get_db)) -> dict:
    """Return per-round metrics for the current session."""
    if APP_STATE.session_id is None:
        return {"rounds": []}
    logs = (
        db.query(RoundLog)
        .filter_by(session_id=APP_STATE.session_id)
        .order_by(RoundLog.round_number)
        .all()
    )
    return {
        "session_id": APP_STATE.session_id,
        "rounds": [
            {
                "round": r.round_number,
                "loss": r.global_loss,
                "accuracy": r.global_accuracy,
                "f1": r.global_f1,
                "precision": r.global_precision,
                "recall": r.global_recall,
                "auc_roc": r.auc_roc,
                "clients": r.num_clients_participated,
                "cumulative_epsilon": r.cumulative_epsilon,
                "duration_s": r.duration_seconds,
                "checkpoint_path": r.checkpoint_path,
            }
            for r in logs
        ],
    }


@app.get("/metrics/summary", dependencies=[Depends(verify_auth)])
def get_summary(db: Session = Depends(get_db)) -> dict:
    """High-level dashboard summary."""
    status = "idle"
    if APP_STATE.session_id is not None:
        session = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
        if session and session.status in ("running", "completed", "failed", "idle"):
            status = session.status
        else:
            status = "running" if APP_STATE.is_training_active() else "completed"
    return {
        "session_id": APP_STATE.session_id,
        "session_name": APP_STATE.session_name,
        "status": status,
        "current_round": APP_STATE.current_round,
        "total_rounds": APP_STATE.total_rounds,
        "cumulative_epsilon": APP_STATE.cumulative_epsilon,
        "round_epsilon": APP_STATE.round_epsilon,
        "latest_metrics": dict(APP_STATE.latest_metrics),
        "latest_auprc": APP_STATE.latest_metrics.get("auprc"),
        "latest_auc_roc": APP_STATE.latest_metrics.get("auc_roc"),
        "delta": DP_CONFIG.delta,
        "max_epsilon": DP_CONFIG.max_epsilon,
        "mechanism": DP_CONFIG.mechanism,
        "registered_clients": APP_STATE.num_registered(),
        "expected_clients": APP_STATE.expected_clients,
        "quorum_size": APP_STATE.quorum_size(),
        "dropped_clients": APP_STATE.num_dropped(),
        "active_client_ids": APP_STATE.active_client_ids(),
        "dropped_client_ids": APP_STATE.dropped_client_ids(),
        "responded_this_round": APP_STATE.num_responded(),
        "is_training_active": APP_STATE.is_training_active(),
        "stop_reason": APP_STATE.stop_reason,
        "latest_checkpoint": APP_STATE.latest_checkpoint,
        "non_iid_partitions": APP_STATE.partitioner.client_data_summary(),
    }


@app.get("/metrics/clients", dependencies=[Depends(verify_auth)])
def get_client_metrics(db: Session = Depends(get_db)) -> dict:
    """Return per-client update history."""
    if APP_STATE.session_id is None:
        return {"clients": []}
    updates = (
        db.query(ClientUpdate)
        .join(RoundLog)
        .filter(RoundLog.session_id == APP_STATE.session_id)
        .all()
    )
    return {
        "clients": [
            {
                "client_id": u.client_id_fk,
                "round": u.round_log.round_number,
                "n_samples": u.n_samples,
                "local_loss": u.local_loss,
                "local_accuracy": u.local_accuracy,
                "epsilon_spent": u.epsilon_spent,
            }
            for u in updates
        ]
    }


@app.get("/metrics/export", dependencies=[Depends(verify_auth)])
def export_session_report(
    format: str = Query("json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
) -> Response:
    """
    Export complete session report (metadata, round metrics, per-client logs,
    checkpoints, and non-IID partition stats) as downloadable JSON or CSV.
    """
    import csv
    import json as json_lib

    summary = get_summary(db)
    rounds = get_round_metrics(db).get("rounds", [])
    client_logs = get_client_metrics(db).get("clients", [])

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "session_id", "session_name", "status", "round",
            "global_loss", "global_accuracy", "global_f1",
            "global_precision", "global_recall", "auc_roc",
            "clients_participated", "cumulative_epsilon", "duration_s",
            "checkpoint_path",
        ])
        for r in rounds:
            writer.writerow([
                summary.get("session_id"),
                summary.get("session_name"),
                summary.get("status"),
                r.get("round"),
                r.get("loss"),
                r.get("accuracy"),
                r.get("f1"),
                r.get("precision"),
                r.get("recall"),
                r.get("auc_roc"),
                r.get("clients"),
                r.get("cumulative_epsilon"),
                r.get("duration_s"),
                r.get("checkpoint_path"),
            ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=trustfed_session_{summary.get('session_id') or 'latest'}.csv"
            },
        )

    report = {
        "generated_at": utcnow().isoformat(),
        "summary": summary,
        "rounds": rounds,
        "client_updates": client_logs,
    }
    return Response(
        content=json_lib.dumps(report, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f"attachment; filename=trustfed_session_{summary.get('session_id') or 'latest'}.json"
        },
    )


# ---------------------------------------------------------------------------
# Benchmark comparison (read-only artifacts)
# ---------------------------------------------------------------------------

# Final metrics reported by trustfed.benchmarks.compare_baselines.
BENCHMARK_METRIC_KEYS = [
    "loss", "accuracy", "precision", "recall", "f1",
    "auc_roc", "auprc", "tp", "fp", "tn", "fn",
    "cumulative_epsilon", "training_time_s",
]

# Only these files may be served; this also prevents path traversal.
BENCHMARK_PLOTS = {
    "privacy_utility_tradeoff.png",
    "accuracy_f1_rounds.png",
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _benchmark_candidates() -> list[Path]:
    """
    Directories searched for ``baseline_comparison.json``, in order.

    ``SERVER_CONFIG.benchmark_dir`` may be absolute or relative to the project
    root.  Its parent directory is used as a fallback, which is ``outputs/``
    for the default ``outputs/benchmark_3seed`` location.
    """
    configured = Path(SERVER_CONFIG.benchmark_dir).expanduser()
    if not configured.is_absolute():
        configured = _PROJECT_ROOT / configured

    candidates: list[Path] = []
    for path in (configured, configured.parent):
        if path not in candidates:
            candidates.append(path)
    return candidates


def _find_latest_benchmark() -> Optional[Path]:
    """Return the newest discoverable ``baseline_comparison.json`` path."""
    for directory in _benchmark_candidates():
        candidate = directory / "baseline_comparison.json"
        if candidate.is_file():
            return candidate
    return None


@app.get("/benchmarks/latest", dependencies=[Depends(verify_auth)])
def get_latest_benchmark() -> dict:
    """
    Read the latest benchmark summary written by ``compare_baselines``.

    Returns a structured empty state (``available: false``) when no artifacts
    exist instead of failing, so dashboards can render a friendly message.
    """
    searched = [str(path) for path in _benchmark_candidates()]
    json_path = _find_latest_benchmark()

    if json_path is None:
        return {
            "available": False,
            "message": (
                "No benchmark artifacts found. Run "
                "`python -m trustfed.benchmarks.compare_baselines` first."
            ),
            "searched_dirs": searched,
            "metadata": {},
            "methods": [],
            "plots": {},
        }

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not parse benchmark summary at {json_path}: {exc}",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected benchmark summary format at {json_path}",
        )

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    methods: list[dict[str, Any]] = []
    for key, entry in payload.items():
        if key == "metadata" or not isinstance(entry, dict):
            continue
        summary: dict[str, Any] = {
            "key": key,
            "label": entry.get("label", key),
            "privacy": entry.get("privacy"),
            "noise_multiplier": entry.get("noise_multiplier", 0.0),
            "delta": entry.get("delta", 0.0),
            "seeds": entry.get("seeds", []),
            "num_seeds": entry.get(
                "num_seeds", len(entry.get("seeds", [])) or 1
            ),
        }
        for metric in BENCHMARK_METRIC_KEYS:
            summary[metric] = entry.get(metric)
            std_key = f"{metric}_std"
            if std_key in entry:
                summary[std_key] = entry[std_key]
        methods.append(summary)

    artifact_dir = json_path.parent
    plots = {
        name: f"/benchmarks/plot/{name}"
        for name in sorted(BENCHMARK_PLOTS)
        if (artifact_dir / name).is_file()
    }

    return {
        "available": True,
        "message": "ok",
        "benchmark_dir": str(artifact_dir),
        "json_path": str(json_path),
        "generated_at": datetime.datetime.fromtimestamp(
            json_path.stat().st_mtime, tz=datetime.timezone.utc
        ).isoformat(),
        "searched_dirs": searched,
        "metadata": metadata,
        "methods": methods,
        "plots": plots,
    }


@app.get("/benchmarks/plot/{name}", dependencies=[Depends(verify_auth)])
def get_benchmark_plot(name: str) -> Response:
    """Serve an allow-listed benchmark plot from the latest artifact directory."""
    if name not in BENCHMARK_PLOTS:
        raise HTTPException(status_code=404, detail="Unknown benchmark plot")

    json_path = _find_latest_benchmark()
    if json_path is None:
        raise HTTPException(status_code=404, detail="No benchmark artifacts found")

    plot_path = json_path.parent / name
    if not plot_path.is_file():
        raise HTTPException(status_code=404, detail=f"Plot {name} not found")

    return Response(content=plot_path.read_bytes(), media_type="image/png")
