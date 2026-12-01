"""
Integration tests for TrustFed:
  - Orchestrator full 3-client session lifecycle & auth validation.
  - 3+ non-IID bank nodes with unequal shards & disjointness (no data leakage).
  - Mid-session client dropout / straggler timeout & recovery.
  - JSON/CSV session report export endpoints.
  - Benchmark pipeline smoke run (JSON, CSV, Matplotlib plots).
"""
from __future__ import annotations

import base64
import csv
import io
import json
import time

import pytest
import torch
from fastapi import BackgroundTasks, HTTPException

from trustfed.config import FL_CONFIG, SERVER_CONFIG, SECAGG_CONFIG, DataConfig, DP_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.models.fraud_net import build_model
from trustfed.privacy.secagg import build_recovery_correction, mask_state_dict
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.server.database import create_all_tables, get_engine, get_session_factory
from trustfed.server.orchestrator import (
    APP_STATE,
    RegisterRequest,
    SecAggRecoveryRequest,
    SessionStartRequest,
    UpdateRequest,
    _check_round_timeout,
    _try_aggregate,
    export_session_report,
    get_client_metrics,
    get_global_weights,
    get_round_metrics,
    get_summary,
    health_check,
    list_clients,
    receive_secagg_recovery,
    receive_update,
    register_client,
    session_status,
    start_session,
    verify_auth,
)


@pytest.fixture()
def isolated_orchestrator(tmp_path):
    """Configure an isolated SQLite DB and checkpoint dir for orchestrator tests."""
    db_file = tmp_path / "test_orchestrator.db"
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orig_db = SERVER_CONFIG.database_url
    orig_ckpt = SERVER_CONFIG.checkpoint_dir
    orig_num_clients = FL_CONFIG.num_clients
    orig_min_frac = FL_CONFIG.min_client_fraction

    SERVER_CONFIG.database_url = f"sqlite:///{db_file}"
    SERVER_CONFIG.checkpoint_dir = str(ckpt_dir)
    FL_CONFIG.num_clients = 3
    FL_CONFIG.min_client_fraction = 0.5

    import trustfed.server.database as db_mod
    db_mod._engine = get_engine(SERVER_CONFIG.database_url)
    create_all_tables(db_mod._engine)
    db_mod._SessionLocal = get_session_factory(db_mod._engine)

    # Reset APP_STATE cleanly
    APP_STATE.session_id = None
    APP_STATE.session_name = "default"
    APP_STATE.total_rounds = FL_CONFIG.num_rounds
    APP_STATE.reset_for_new_session()
    APP_STATE.aggregator = FedAvgAggregator()

    yield db_mod._SessionLocal

    SERVER_CONFIG.database_url = orig_db
    SERVER_CONFIG.checkpoint_dir = orig_ckpt
    FL_CONFIG.num_clients = orig_num_clients
    FL_CONFIG.min_client_fraction = orig_min_frac


# ===========================================================================
# Non-IID Leakage & 3+ Client Scaling Tests
# ===========================================================================

class TestNonIIDIsolation:

    def test_no_data_overlap_across_three_banks(self, tmp_path):
        """Ensure client shards are strictly disjoint (no raw transaction overlap)."""
        cfg = DataConfig(
            num_samples=3000,
            fraud_ratio=0.04,
            dirichlet_alpha=0.4,
            dataset_path=str(tmp_path / "tx_3banks.parquet"),
            seed=123,
        )
        partitioner = FederatedDataPartitioner(cfg=cfg, num_clients=3)
        seen_indices: set[int] = set()
        total_assigned = 0

        assert partitioner._client_indices is not None
        for cid, idxs in enumerate(partitioner._client_indices):
            idx_set = set(idxs.tolist())
            assert len(idx_set) == len(idxs), f"Duplicate indices inside client {cid}"
            overlap = seen_indices.intersection(idx_set)
            assert not overlap, f"Data overlap detected for client {cid}: {len(overlap)} rows"
            seen_indices.update(idx_set)
            total_assigned += len(idx_set)

        assert total_assigned == len(partitioner._train_df)

        # Verify global test set is completely disjoint from training DataFrame
        global_test = partitioner.get_global_test_dataset()
        assert len(global_test) + len(partitioner._train_df) == len(partitioner._df)
        test_hashes = {tuple(row.tolist()) for row in global_test.X}

        for cid in range(3):
            train_ds, val_ds = partitioner.get_client_datasets(cid)
            assert len(train_ds) > 0 and len(val_ds) > 0
            assert train_ds.X.shape[1] == val_ds.X.shape[1]
            # Confirm zero feature-row leakage from global test into client train/val
            train_hashes = {tuple(row.tolist()) for row in train_ds.X}
            val_hashes = {tuple(row.tolist()) for row in val_ds.X}
            assert test_hashes.isdisjoint(train_hashes)
            assert test_hashes.isdisjoint(val_hashes)

    def test_three_client_weighted_fedavg_math(self):
        """Verify weighted FedAvg across 3 unequal client shards and partial subsets."""
        agg = FedAvgAggregator()
        vals_and_counts = [(1.0, 500, "bank_A"), (2.0, 300, "bank_B"), (5.0, 200, "bank_C")]
        updates = []
        for offset, n, cid in vals_and_counts:
            m = build_model()
            for p in m.parameters():
                p.data = torch.full_like(p.data, offset)
            updates.append({"state_dict": m.state_dict(), "n_samples": n, "client_id": cid})

        new_sd = agg.aggregate(updates)
        expected = 1.0 * 0.5 + 2.0 * 0.3 + 5.0 * 0.2  # 2.1
        for name, tensor in new_sd.items():
            if "weight" in name or "bias" in name:
                assert torch.allclose(tensor, torch.full_like(tensor, expected), atol=1e-4)

        # Partial subset (straggler bank_C dropped: 500 and 300 -> 0.625 and 0.375)
        partial_sd = agg.aggregate(updates[:2])
        expected_partial = 1.0 * (500 / 800) + 2.0 * (300 / 800)  # 1.375
        for name, tensor in partial_sd.items():
            if "weight" in name or "bias" in name:
                assert torch.allclose(tensor, torch.full_like(tensor, expected_partial), atol=1e-4)


# ===========================================================================
# Orchestrator Lifecycle & Dropout Integration Tests
# ===========================================================================

class TestOrchestratorLifecycle:

    def test_auth_enforcement(self, monkeypatch):
        verify_auth(SERVER_CONFIG.api_secret)
        with pytest.raises(HTTPException) as exc_info:
            verify_auth("wrong-key")
        assert exc_info.value.status_code == 401

        # Empty / whitespace-only supplied keys are rejected.
        for bad_key in ("", " ", "\t\n  "):
            with pytest.raises(HTTPException) as exc:
                verify_auth(bad_key)
            assert exc.value.status_code == 401

        # A blank configured secret fails closed for every supplied key.
        monkeypatch.setattr(SERVER_CONFIG, "api_secret", "   ")
        for supplied in (SERVER_CONFIG.api_secret, "anything"):
            with pytest.raises(HTTPException) as exc:
                verify_auth(supplied)
            assert exc.value.status_code == 401

    def test_auth_uses_constant_time_compare(self, monkeypatch):
        import trustfed.server.orchestrator as orchestrator

        calls: list[tuple[bytes, bytes]] = []
        real_compare = orchestrator.hmac.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return real_compare(a, b)

        monkeypatch.setattr(orchestrator.hmac, "compare_digest", spy)
        verify_auth(SERVER_CONFIG.api_secret)
        assert calls == [
            (
                SERVER_CONFIG.api_secret.encode("utf-8"),
                SERVER_CONFIG.api_secret.encode("utf-8"),
            )
        ]

    def test_three_clients_and_mid_session_dropout(self, isolated_orchestrator):
        SessionLocal = isolated_orchestrator
        db = SessionLocal()
        try:
            assert health_check()["status"] == "ok"
            assert session_status(db)["status"] == "no_active_session"

            # Start 3-round session first: registrations are per-session now.
            start_res = start_session(SessionStartRequest(name="integration_3banks", num_rounds=3), db)
            assert start_res["num_rounds"] == 3

            # Register 3 independent bank nodes inside the session
            for cid, name in [("bank_A", "Alpha Bank"), ("bank_B", "Beta Bank"), ("bank_C", "Gamma Bank")]:
                res = register_client(RegisterRequest(client_id=cid, name=name), db)
                assert res["client_id"] == cid

            assert len(list_clients(db)["clients"]) == 3

            summary = get_summary(db)
            assert summary["status"] == "running"
            assert summary["registered_clients"] == 3
            assert summary["dropped_clients"] == 0
            assert summary["expected_clients"] == 3
            assert summary["quorum_size"] == 2

            # Verify global weights broadcast
            gw = get_global_weights()
            assert gw["round"] == 0
            assert gw["is_training_active"] is True

            weights_b64 = base64.b64encode(build_model().get_state_bytes()).decode("utf-8")

            # Round 1: All 3 banks participate
            for cid, samples, eps in [("bank_A", 1200, 0.30), ("bank_B", 800, 0.40), ("bank_C", 500, 0.50)]:
                r = receive_update(
                    UpdateRequest(
                        client_id=cid,
                        round_number=1,
                        state_dict_b64=weights_b64,
                        n_samples=samples,
                        local_loss=0.42,
                        local_accuracy=0.91,
                        epsilon_spent=eps,
                    ),
                    BackgroundTasks(),
                    db,
                )
                assert r["message"] == "update received"

            s1 = get_summary(db)
            assert s1["current_round"] == 1
            # Server tracks worst-case (max) client spend, not the mean.
            assert abs(s1["cumulative_epsilon"] - 0.50) < 1e-5
            assert abs(s1["round_epsilon"] - 0.50) < 1e-5

            # Round 2: bank_C drops out; only bank_A and bank_B respond
            round2_resps = []
            for cid, samples, eps in [("bank_A", 1200, 0.30), ("bank_B", 800, 0.40)]:
                r = receive_update(
                    UpdateRequest(
                        client_id=cid,
                        round_number=2,
                        state_dict_b64=weights_b64,
                        n_samples=samples,
                        local_loss=0.35,
                        local_accuracy=0.93,
                        epsilon_spent=eps,
                    ),
                    BackgroundTasks(),
                    db,
                )
                round2_resps.append(r)
            assert round2_resps[0]["quorum_met"] is False  # 1/3 < 0.5
            assert round2_resps[1]["quorum_met"] is True   # 2/3 >= 0.5

            # Round 2 still awaits bank_C until straggler timeout fires
            assert get_summary(db)["current_round"] == 1
            _try_aggregate(db, time.time() - 999, timed_out=True)

            s2 = get_summary(db)
            assert s2["current_round"] == 2
            assert s2["registered_clients"] == 2
            assert s2["dropped_clients"] == 1
            assert s2["dropped_client_ids"] == ["bank_C"]

            # Round 3: Remaining 2 active clients complete immediately without stalling
            for cid, samples, eps in [("bank_A", 1200, 0.30), ("bank_B", 800, 0.40)]:
                receive_update(
                    UpdateRequest(
                        client_id=cid,
                        round_number=3,
                        state_dict_b64=weights_b64,
                        n_samples=samples,
                        local_loss=0.31,
                        local_accuracy=0.94,
                        epsilon_spent=eps,
                    ),
                    BackgroundTasks(),
                    db,
                )

            s3 = get_summary(db)
            assert s3["current_round"] == 3
            assert s3["status"] == "completed"
            assert s3["latest_checkpoint"] is not None
            assert 0.0 <= s3["latest_auprc"] <= 1.0
            assert 0.0 <= s3["latest_auc_roc"] <= 1.0
            assert "auprc" in s3["latest_metrics"]

            rounds = get_round_metrics(db)["rounds"]
            assert [r["clients"] for r in rounds] == [3, 2, 2]
            assert len(get_client_metrics(db)["clients"]) == 7

            # Verify JSON & CSV report export
            exp_json = export_session_report(format="json", db=db)
            payload = json.loads(exp_json.body.decode("utf-8"))
            assert len(payload["rounds"]) == 3
            assert len(payload["client_updates"]) == 7

            exp_csv = export_session_report(format="csv", db=db)
            rows = list(csv.reader(io.StringIO(exp_csv.body.decode("utf-8"))))
            assert len(rows) == 4  # header + 3 rounds
        finally:
            db.close()


# ===========================================================================
# Orchestration Guardrail Tests (quorum, dropout, reset, timeout, budget)
# ===========================================================================

class TestOrchestratorGuardrails:

    @staticmethod
    def _weights_b64() -> str:
        return base64.b64encode(build_model().get_state_bytes()).decode("utf-8")

    @staticmethod
    def _update(cid: str, round_number: int, eps: float = 0.1) -> UpdateRequest:
        return UpdateRequest(
            client_id=cid,
            round_number=round_number,
            state_dict_b64=TestOrchestratorGuardrails._weights_b64(),
            n_samples=100,
            local_loss=0.4,
            local_accuracy=0.9,
            epsilon_spent=eps,
        )

    def _start_and_register(self, db, clients, num_rounds=3):
        start_session(SessionStartRequest(name="guardrails", num_rounds=num_rounds), db)
        for cid in clients:
            register_client(RegisterRequest(client_id=cid, name=cid), db)

    def test_quorum_requires_two_clients_and_uses_expected_clients(
        self, isolated_orchestrator
    ):
        db = isolated_orchestrator()
        try:
            self._start_and_register(db, ["bank_A", "bank_B", "bank_C"])

            # One response is never enough, even if only one client is registered.
            receive_update(self._update("bank_A", 1), BackgroundTasks(), db)
            assert APP_STATE.has_quorum() is False
            assert get_summary(db)["quorum_size"] == 2

            # Second response reaches quorum (2 of 3 expected, min_fraction=0.5).
            r = receive_update(self._update("bank_B", 1), BackgroundTasks(), db)
            assert r["quorum_met"] is True
        finally:
            db.close()

    def test_single_registered_client_cannot_satisfy_quorum(
        self, isolated_orchestrator
    ):
        db = isolated_orchestrator()
        try:
            self._start_and_register(db, ["bank_A"])
            r = receive_update(self._update("bank_A", 1), BackgroundTasks(), db)
            assert r["responded"] == 1
            assert r["quorum_met"] is False
            assert get_summary(db)["current_round"] == 0
        finally:
            db.close()

    def test_dropped_client_cannot_rejoin_via_update(self, isolated_orchestrator):
        db = isolated_orchestrator()
        try:
            self._start_and_register(db, ["bank_A", "bank_B", "bank_C"])

            # Simulate bank_C missing a deadline: A and B are the responders.
            for cid in ("bank_A", "bank_B"):
                receive_update(self._update(cid, 1), BackgroundTasks(), db)
            _try_aggregate(db, time.time(), timed_out=True)

            assert APP_STATE.is_dropped("bank_C") is True

            # A dropped client cannot silently clear its status by posting.
            with pytest.raises(HTTPException) as exc:
                receive_update(self._update("bank_C", 2), BackgroundTasks(), db)
            assert exc.value.status_code == 409
            assert APP_STATE.is_dropped("bank_C") is True
            assert "bank_C" not in APP_STATE.active_client_ids()
        finally:
            db.close()

    def test_starting_new_session_clears_registrations(self, isolated_orchestrator):
        db = isolated_orchestrator()
        try:
            self._start_and_register(db, ["bank_A", "bank_B", "bank_C"])
            assert APP_STATE.num_registered() == 3

            start_session(SessionStartRequest(name="next_session", num_rounds=2), db)

            assert APP_STATE.num_registered() == 0
            assert APP_STATE.num_dropped() == 0
            assert APP_STATE.current_round == 0
            assert APP_STATE.cumulative_epsilon == 0.0
            summary = get_summary(db)
            assert summary["registered_clients"] == 0
            assert summary["current_round"] == 0
        finally:
            db.close()

    def test_timeout_without_quorum_fails_session(self, isolated_orchestrator):
        db = isolated_orchestrator()
        try:
            self._start_and_register(db, ["bank_A", "bank_B", "bank_C"])

            # Only one client responds, so quorum (2) can never be met.
            receive_update(self._update("bank_A", 1), BackgroundTasks(), db)
            assert APP_STATE.has_quorum() is False

            APP_STATE.round_start_time = time.time() - (
                FL_CONFIG.round_timeout_seconds + 5
            )
            handled = _check_round_timeout(db, now=time.time())

            assert handled is True
            summary = get_summary(db)
            assert summary["status"] == "failed"
            assert summary["is_training_active"] is False
            assert summary["stop_reason"]
            assert APP_STATE.is_training_active() is False
        finally:
            db.close()

    def test_privacy_budget_uses_worst_case_and_stops_session(
        self, isolated_orchestrator, monkeypatch
    ):
        db = isolated_orchestrator()
        try:
            monkeypatch.setattr(DP_CONFIG, "max_epsilon", 0.75)
            self._start_and_register(db, ["bank_A", "bank_B", "bank_C"])

            # Round 1: worst-case spend = 0.50, still within budget.
            for cid, eps in [("bank_A", 0.10), ("bank_B", 0.50), ("bank_C", 0.20)]:
                receive_update(self._update(cid, 1, eps), BackgroundTasks(), db)

            s1 = get_summary(db)
            assert s1["current_round"] == 1
            assert abs(s1["cumulative_epsilon"] - 0.50) < 1e-5
            assert s1["status"] == "running"

            # Round 2: worst-case spend = 0.40 -> cumulative 0.90 > cap.
            for cid, eps in [("bank_A", 0.10), ("bank_B", 0.40), ("bank_C", 0.20)]:
                receive_update(self._update(cid, 2, eps), BackgroundTasks(), db)

            s2 = get_summary(db)
            assert abs(s2["cumulative_epsilon"] - 0.90) < 1e-5
            assert s2["status"] == "failed"
            assert s2["is_training_active"] is False
            assert "privacy budget" in (s2["stop_reason"] or "").lower()
        finally:
            db.close()


# ===========================================================================
# Reachability / probe routes
# ===========================================================================

class TestProbeRoutes:
    """Root redirect and OpenAI-compatible model listing for external probes."""

    def test_root_redirects_to_dashboard(self):
        from fastapi.testclient import TestClient

        from trustfed.server.orchestrator import app

        client = TestClient(app)
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == SERVER_CONFIG.dashboard_url

    def test_models_endpoint_requires_api_key_and_lists_model(self):
        from fastapi.testclient import TestClient

        from trustfed.server.orchestrator import app

        client = TestClient(app)

        # Missing credentials must never return the model list.
        assert client.get("/v1/models").status_code in (401, 422)

        response = client.get(
            "/v1/models", headers={"X-API-Key": SERVER_CONFIG.api_secret}
        )
        assert response.status_code == 200
        assert response.json() == {
            "object": "list",
            "data": [
                {
                    "id": "trustfed-fraud-detector",
                    "object": "model",
                    "owned_by": "trustfed",
                }
            ],
        }


# ===========================================================================
# Secure Aggregation End-to-End Tests
# ===========================================================================

class TestSecureAggregation:

    @staticmethod
    def _secagg_update(
        cid: str,
        round_number: int,
        value: float,
        n_samples: int,
        participants: list[str],
        session_id: int,
    ) -> UpdateRequest:
        model = build_model()
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(value)
        state_dict = model.state_dict()

        masked = mask_state_dict(
            state_dict,
            client_id=cid,
            n_samples=n_samples,
            participants=participants,
            session_id=session_id,
            round_number=round_number,
            secret=SECAGG_CONFIG.shared_secret,
            use_self_mask=SECAGG_CONFIG.use_self_mask,
        )
        meta = {
            "participants": participants,
            "session_id": session_id,
            "round": round_number,
        }

        weights_buf = io.BytesIO()
        torch.save(masked, weights_buf)
        meta_buf = io.BytesIO()
        torch.save(meta, meta_buf)

        return UpdateRequest(
            client_id=cid,
            round_number=round_number,
            state_dict_b64=base64.b64encode(weights_buf.getvalue()).decode("utf-8"),
            n_samples=n_samples,
            local_loss=0.4,
            local_accuracy=0.9,
            epsilon_spent=0.1,
            secagg_masked=True,
            secagg_b64=base64.b64encode(meta_buf.getvalue()).decode("utf-8"),
        )

    @staticmethod
    def _secagg_recovery(
        cid: str,
        round_number: int,
        dropped: list[str],
        participants: list[str],
        session_id: int,
        value: float,
    ) -> SecAggRecoveryRequest:
        model = build_model()
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(value)
        correction = build_recovery_correction(
            model.state_dict(),
            client_id=cid,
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
        return SecAggRecoveryRequest(
            client_id=cid,
            round_number=round_number,
            secagg_b64=base64.b64encode(buf.getvalue()).decode("utf-8"),
        )

    @staticmethod
    def _assert_global_value(expected: float, atol: float = 1e-4):
        sd = APP_STATE.aggregator.global_model.state_dict()
        for name, tensor in sd.items():
            if "weight" in name or "bias" in name:
                assert torch.allclose(
                    tensor, torch.full_like(tensor, expected), atol=atol
                ), f"{name}: expected {expected}, got {tensor.mean().item()}"

    def test_secagg_full_round_and_dropout_recovery(
        self, isolated_orchestrator
    ):
        db = isolated_orchestrator()
        original_enabled = SECAGG_CONFIG.enabled
        SECAGG_CONFIG.enabled = True
        try:
            start = start_session(
                SessionStartRequest(name="secagg_session", num_rounds=2), db
            )
            session_id = start["session_id"]

            for cid in ("bank_A", "bank_B", "bank_C"):
                register_client(RegisterRequest(client_id=cid, name=cid), db)

            participants = get_global_weights()["secagg"]["participants"]
            assert participants == ["bank_A", "bank_B", "bank_C"]

            # Round 1: all three masked updates -> exact weighted average.
            for cid, value, samples in [
                ("bank_A", 1.0, 300),
                ("bank_B", 2.0, 200),
                ("bank_C", 5.0, 100),
            ]:
                receive_update(
                    self._secagg_update(
                        cid, 1, value, samples, participants, session_id
                    ),
                    BackgroundTasks(),
                    db,
                )

            assert get_summary(db)["current_round"] == 1
            self._assert_global_value((300 + 400 + 500) / 600)

            # Round 2: bank_C drops before submitting; A + B recover the sum.
            for cid, value, samples in [
                ("bank_A", 2.0, 300),
                ("bank_B", 4.0, 200),
            ]:
                receive_update(
                    self._secagg_update(
                        cid, 2, value, samples, participants, session_id
                    ),
                    BackgroundTasks(),
                    db,
                )

            assert get_summary(db)["current_round"] == 1
            _try_aggregate(db, time.time(), timed_out=True)

            # The server cannot aggregate until survivors publish recovery
            # shares for bank_C; it advertises the pending request in status.
            summary = get_summary(db)
            assert summary["current_round"] == 1
            pending = session_status(db)["secagg_recovery"]
            assert pending is not None
            assert pending["round"] == 2
            assert pending["dropped"] == ["bank_C"]
            assert pending["active"] == ["bank_A", "bank_B"]

            for cid, value in [("bank_A", 2.0), ("bank_B", 4.0)]:
                receive_secagg_recovery(
                    self._secagg_recovery(
                        cid, 2, ["bank_C"], participants, session_id, value
                    ),
                    BackgroundTasks(),
                    db,
                )

            summary = get_summary(db)
            assert summary["current_round"] == 2
            assert summary["dropped_client_ids"] == ["bank_C"]
            expected = (2.0 * 300 + 4.0 * 200) / 500
            self._assert_global_value(expected)
            assert APP_STATE.secagg_pending is None
        finally:
            SECAGG_CONFIG.enabled = original_enabled
            db.close()

    def test_secagg_rejects_unmasked_update_when_enabled(
        self, isolated_orchestrator
    ):
        db = isolated_orchestrator()
        original_enabled = SECAGG_CONFIG.enabled
        SECAGG_CONFIG.enabled = True
        try:
            start_session(SessionStartRequest(name="secagg_strict", num_rounds=2), db)
            for cid in ("bank_A", "bank_B"):
                register_client(RegisterRequest(client_id=cid, name=cid), db)

            plain = UpdateRequest(
                client_id="bank_A",
                round_number=1,
                state_dict_b64=base64.b64encode(
                    build_model().get_state_bytes()
                ).decode("utf-8"),
                n_samples=100,
                local_loss=0.4,
                local_accuracy=0.9,
                epsilon_spent=0.1,
            )
            with pytest.raises(HTTPException) as exc:
                receive_update(plain, BackgroundTasks(), db)
            assert exc.value.status_code == 400
            assert "SecAgg" in exc.value.detail
        finally:
            SECAGG_CONFIG.enabled = original_enabled
            db.close()


# ===========================================================================
# DP + SecAgg Demo Smoke Test
# ===========================================================================

class TestSecAggDemo:

    def test_demo_runs_dp_secagg_and_dropout_recovery(self, tmp_path):
        """The demo script completes a full DP+SecAgg session with recovery."""
        from scripts.demo_secagg_dp import run_demo

        original_secagg_enabled = SECAGG_CONFIG.enabled
        result = run_demo(
            rounds=3,
            num_clients=3,
            samples=900,
            batch_size=32,
            steps_per_round=1,
            seed=7,
            data_dir=tmp_path / "demo_data",
            checkpoint_dir=tmp_path / "demo_checkpoints",
            verbose=False,
        )

        # The demo must restore the global SecAgg switch after it runs.
        assert SECAGG_CONFIG.enabled == original_secagg_enabled

        assert result["success"] is True
        assert result["status"] == "completed"
        assert result["dropout_round"] == 3
        assert len(result["rounds"]) == 3

        # Normal rounds exercised mask cancellation; the final round recovered.
        assert result["rounds"][0]["status"] == "completed"
        assert result["rounds"][0]["mask_cancellation_error"] is not None
        assert result["rounds"][0]["mask_cancellation_error"] < 1e-2
        assert result["rounds"][1]["mask_cancellation_error"] is not None

        recovery = result["recovery"]
        assert recovery["round"] == 3
        assert recovery["dropped"] == ["bank_C"]
        assert recovery["survivors"] == ["bank_A", "bank_B"]
        assert recovery["shares"] == 2
        assert recovery["recovered"] is True

        final = result["final"]
        assert final["status"] == "recovered"
        assert final["active"] == ["bank_A", "bank_B"]
        assert final["dropped"] == ["bank_C"]
        assert final["cumulative_epsilon"] > 0.0
        assert 0.0 <= final["auprc"] <= 1.0
        assert 0.0 <= final["auc_roc"] <= 1.0

        # Aggregation (including dropout recovery) must match the weighted
        # average of the clients that actually uploaded.
        for record in result["rounds"]:
            assert record["aggregation_error"] is not None
            assert record["aggregation_error"] < 1e-2


# ===========================================================================
# Benchmark Pipeline Smoke Test
# ===========================================================================

class TestBenchmarkPipeline:

    def test_evaluate_reports_auprc_and_confusion_counts(self, tmp_path):
        """AUPRC and TP/FP/TN/FN are reported so imbalance is visible."""
        from trustfed.benchmarks.compare_baselines import evaluate

        cfg = DataConfig(
            num_samples=600,
            fraud_ratio=0.05,
            dataset_path=str(tmp_path / "eval_tx.parquet"),
            seed=3,
        )
        partitioner = FederatedDataPartitioner(cfg=cfg, num_clients=2)
        test_ds = partitioner.get_global_test_dataset()

        metrics = evaluate(build_model(), test_ds)

        for key in ("auc_roc", "auprc", "precision", "recall", "f1",
                    "tp", "fp", "tn", "fn"):
            assert key in metrics, f"Missing metric: {key}"

        assert 0.0 <= metrics["auprc"] <= 1.0
        assert 0.0 <= metrics["auc_roc"] <= 1.0
        # Confusion counts must partition the whole test set.
        assert (
            metrics["tp"] + metrics["fp"] + metrics["tn"] + metrics["fn"]
            == len(test_ds)
        )

    def test_multi_seed_aggregation_reports_mean_and_std(self):
        """_aggregate_seed_results produces mean, std, and per-seed detail."""
        from trustfed.benchmarks.compare_baselines import (
            _aggregate_seed_results,
            resolve_seeds,
        )

        seeds = resolve_seeds(10)  # default 3 consecutive seeds
        assert seeds == [10, 11, 12]

        per_seed: dict[int, dict[str, dict]] = {}
        for offset, seed in enumerate(seeds):
            per_seed[seed] = {
                "fl_no_dp": {
                    "label": "FL (FedAvg, no DP)",
                    "privacy": "none",
                    "noise_multiplier": 0.0,
                    "delta": 0.0,
                    "loss": 1.0 + offset,
                    "accuracy": 0.80,
                    "precision": 0.50,
                    "recall": 0.40,
                    "f1": 0.44,
                    "auc_roc": 0.70,
                    "auprc": 0.30 + 0.01 * offset,
                    "tp": 10,
                    "fp": 5,
                    "tn": 80,
                    "fn": 5,
                    "cumulative_epsilon": 0.0,
                    "training_time_s": 1.0,
                    "all_rounds": [{
                        "round": 1, "loss": 1.0 + offset, "accuracy": 0.80,
                        "precision": 0.50, "recall": 0.40, "f1": 0.44,
                        "auc_roc": 0.70, "auprc": 0.30, "tp": 10, "fp": 5,
                        "tn": 80, "fn": 5, "cumulative_epsilon": 0.0,
                        "round_time_s": 0.1,
                    }],
                }
            }

        agg = _aggregate_seed_results(per_seed)["fl_no_dp"]

        assert agg["num_seeds"] == 3
        assert agg["seeds"] == seeds
        assert agg["loss"] == pytest.approx(2.0)
        assert agg["loss_std"] == pytest.approx(0.816497, rel=1e-5)
        assert agg["auprc"] == pytest.approx(0.31)
        assert "auprc_std" in agg
        assert agg["tp"] == 10
        assert len(agg["all_rounds"]) == 1
        assert "auprc_std" in agg["all_rounds"][0]
        assert set(agg["per_seed"]) == {str(s) for s in seeds}

    def test_compare_baselines_exports_artifacts(self, tmp_path):
        """Verify compare_baselines produces JSON, CSVs, and PNG charts."""
        from trustfed.benchmarks.compare_baselines import run_all_benchmarks

        out_dir = tmp_path / "bench_out"
        small_cfg = DataConfig(
            num_samples=1500,
            fraud_ratio=0.05,
            dirichlet_alpha=0.5,
            dataset_path=str(tmp_path / "bench_tx.parquet"),
            seed=42,
        )
        results = run_all_benchmarks(
            num_rounds=2,
            local_epochs=1,
            num_clients=3,
            num_seeds=1,
            out_dir=out_dir,
            data_cfg=small_cfg,
        )

        assert "centralised" in results
        assert "fl_no_dp" in results
        assert "fl_dp_moderate" in results
        assert results["fl_dp_moderate"]["cumulative_epsilon"] > 0.0
        assert results["fl_dp_strong"]["cumulative_epsilon"] < results["fl_dp_low_noise"]["cumulative_epsilon"]

        # Every method reports ranking metrics, confusion counts, and seed std.
        for key in ("centralised", "fl_no_dp", "fl_dp_moderate"):
            r = results[key]
            for metric in ("auprc", "tp", "fp", "tn", "fn"):
                assert metric in r, f"{key} missing {metric}"
                assert f"{metric}_std" in r
            assert 0.0 <= r["auprc"] <= 1.0
            assert r["tp"] + r["fp"] + r["tn"] + r["fn"] > 0

        assert results["metadata"]["num_seeds"] == 1
        assert results["metadata"]["seeds"] == [42]

        assert (out_dir / "baseline_comparison.json").exists()
        assert (out_dir / "baseline_comparison.csv").exists()
        assert (out_dir / "round_metrics.csv").exists()
        assert (out_dir / "accuracy_f1_rounds.png").exists()
        assert (out_dir / "privacy_utility_tradeoff.png").exists()

        with (out_dir / "baseline_comparison.csv").open(encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        for column in ("auprc", "auprc_std", "tp", "fp", "tn", "fn",
                       "accuracy_std", "f1_std"):
            assert column in header, f"Missing CSV column: {column}"

        payload = json.loads(
            (out_dir / "baseline_comparison.json").read_text(encoding="utf-8")
        )
        assert "per_seed" in payload["fl_no_dp"]

    def test_benchmark_latest_endpoint(self, tmp_path, monkeypatch):
        """GET /benchmarks/latest parses artifacts and degrades cleanly."""
        from trustfed.server.orchestrator import (
            get_benchmark_plot,
            get_latest_benchmark,
        )

        bench_dir = tmp_path / "benchmark_3seed"
        bench_dir.mkdir()
        png_bytes = b"\x89PNG\r\n\x1a\nbenchmark-plot"
        (bench_dir / "privacy_utility_tradeoff.png").write_bytes(png_bytes)

        def entry(label, privacy, epsilon, epsilon_std=0.0):
            return {
                "label": label,
                "privacy": privacy,
                "noise_multiplier": 1.1 if epsilon > 0 else 0.0,
                "delta": 1e-5 if epsilon > 0 else 0.0,
                "seeds": [42, 43, 44],
                "num_seeds": 3,
                "loss": 0.25,
                "loss_std": 0.01,
                "accuracy": 0.9,
                "accuracy_std": 0.02,
                "precision": 0.5,
                "precision_std": 0.03,
                "recall": 0.4,
                "recall_std": 0.04,
                "f1": 0.44,
                "f1_std": 0.05,
                "auc_roc": 0.8,
                "auc_roc_std": 0.006,
                "auprc": 0.35,
                "auprc_std": 0.007,
                "tp": 100,
                "tp_std": 2.0,
                "fp": 20,
                "fp_std": 1.0,
                "tn": 880,
                "tn_std": 5.0,
                "fn": 15,
                "fn_std": 0.5,
                "cumulative_epsilon": epsilon,
                "cumulative_epsilon_std": epsilon_std,
                "training_time_s": 1.5,
                "training_time_s_std": 0.1,
                "per_seed": {},
                "all_rounds": [],
            }

        summary = {
            "metadata": {
                "num_clients": 3,
                "num_rounds": 10,
                "seeds": [42, 43, 44],
                "num_seeds": 3,
                "delta": 1e-5,
            },
            "centralised": entry("Centralised (Pooled)", "none", 0.0),
            "fl_dp_moderate": entry(
                "TrustFed DP (Moderate, sigma=1.1)",
                "Local DP (gaussian, sigma=1.1)",
                7.25,
                epsilon_std=0.1,
            ),
        }
        (bench_dir / "baseline_comparison.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )

        monkeypatch.setattr(SERVER_CONFIG, "benchmark_dir", str(bench_dir))
        latest = get_latest_benchmark()

        assert latest["available"] is True
        assert latest["metadata"]["num_seeds"] == 3
        assert latest["metadata"]["seeds"] == [42, 43, 44]

        methods = {method["key"]: method for method in latest["methods"]}
        assert set(methods) == {"centralised", "fl_dp_moderate"}
        assert methods["centralised"]["label"] == "Centralised (Pooled)"
        assert methods["centralised"]["accuracy"] == pytest.approx(0.9)
        assert methods["centralised"]["accuracy_std"] == pytest.approx(0.02)
        assert methods["fl_dp_moderate"]["cumulative_epsilon"] == pytest.approx(7.25)
        assert methods["fl_dp_moderate"]["cumulative_epsilon_std"] == pytest.approx(0.1)
        assert methods["fl_dp_moderate"]["tp"] == 100

        assert latest["plots"]["privacy_utility_tradeoff.png"] == (
            "/benchmarks/plot/privacy_utility_tradeoff.png"
        )
        assert "accuracy_f1_rounds.png" not in latest["plots"]

        plot = get_benchmark_plot("privacy_utility_tradeoff.png")
        assert plot.media_type == "image/png"
        assert plot.body == png_bytes

        with pytest.raises(HTTPException) as excinfo:
            get_benchmark_plot("../baseline_comparison.json")
        assert excinfo.value.status_code == 404

        # A directory with no artifacts yields a friendly empty state rather
        # than an exception, and does not leak a partial payload.
        monkeypatch.setattr(
            SERVER_CONFIG, "benchmark_dir", str(tmp_path / "missing_benchmarks")
        )
        empty = get_latest_benchmark()
        assert empty["available"] is False
        assert empty["methods"] == []
        assert empty["plots"] == {}
        assert "compare_baselines" in empty["message"]
        assert empty["searched_dirs"]
