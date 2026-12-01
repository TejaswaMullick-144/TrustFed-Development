"""
Unit tests for TrustFed core modules.

Coverage:
- FedAvg aggregation correctness.
- DP gradient clipping.
- DP noise injection and budget accounting.
- Non-IID Dirichlet partitioning.
- FraudNet forward pass and serialisation.
"""
from __future__ import annotations

import io
import math
import numpy as np
import pytest
import torch
import torch.nn as nn
from opacus.accountants import RDPAccountant

from trustfed.config import DPConfig, FLConfig, ModelConfig, DataConfig, FL_CONFIG
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.dp_engine import (
    DPEngine,
    PrivacyBudget,
    _compute_epsilon_gaussian,
    compute_parameter_delta,
    apply_parameter_delta,
)
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.data.partitioner import (
    dirichlet_partition,
    generate_synthetic_transactions,
    FederatedDataPartitioner,
    TransactionDataset,
)


# ===========================================================================
# FraudNet Tests
# ===========================================================================

class TestFraudNet:

    def test_forward_shape(self):
        cfg = ModelConfig(input_dim=10, hidden_dims=[16, 8], num_classes=2)
        model = FraudNet(cfg)
        x = torch.randn(32, 10)
        out = model(x)
        assert out.shape == (32,), f"Expected (32,), got {out.shape}"

    def test_parameter_count_positive(self):
        model = build_model()
        assert model.count_parameters() > 0

    def test_serialisation_roundtrip(self):
        model = build_model()
        # Inject known weights
        for p in model.parameters():
            nn.init.ones_(p)

        raw = model.get_state_bytes()
        model2 = FraudNet.from_state_bytes(raw)

        for p_orig, p_new in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p_orig, p_new), "Serialisation mismatch"

    def test_output_range_with_sigmoid(self):
        model = build_model()
        x = torch.randn(16, 30)
        logits = model(x)
        probs = torch.sigmoid(logits)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0


# ===========================================================================
# DP Engine Tests
# ===========================================================================

class TestDPEngine:

    def _make_model_with_grads(self):
        model = build_model()
        x = torch.randn(8, 30)
        y = torch.randint(0, 2, (8,)).float()
        loss = nn.BCEWithLogitsLoss()(model(x), y)
        loss.backward()
        return model

    def test_gradient_clipping_reduces_norm(self):
        cfg = DPConfig(max_grad_norm=0.1)
        engine = DPEngine(cfg)
        model = self._make_model_with_grads()
        engine.clip_gradients(model)
        # After clipping, global norm should be ≤ max_grad_norm + small fp tolerance
        total_norm = sum(
            p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None
        ) ** 0.5
        assert float(total_norm) <= cfg.max_grad_norm + 1e-4, \
            f"Norm {total_norm:.4f} > clip bound {cfg.max_grad_norm}"

    def test_noise_injection_changes_gradients(self):
        engine = DPEngine()
        model = self._make_model_with_grads()
        grads_before = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        engine.add_noise(model, dataset_size=1000, batch_size=64, num_steps=1)
        grads_after = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        # At least one gradient should have changed
        changed = any(
            not torch.allclose(g1, g2) for g1, g2 in zip(grads_before, grads_after)
        )
        assert changed, "Noise injection did not change any gradient"

    def test_privacy_budget_accumulates(self):
        budget = PrivacyBudget(delta=1e-5)
        budget.update(0.5)
        budget.update(0.3)
        assert abs(budget.cumulative_epsilon - 0.8) < 1e-9
        assert budget.rounds_completed == 2

    def test_budget_exhaustion(self):
        cfg = DPConfig(max_epsilon=1.0)
        engine = DPEngine(cfg)
        engine.budget.update(1.5)
        assert engine.is_budget_exhausted()

    def test_epsilon_gaussian_monotone_in_steps(self):
        eps1 = _compute_epsilon_gaussian(10, 0.01, 1.1, 1e-5)
        eps2 = _compute_epsilon_gaussian(100, 0.01, 1.1, 1e-5)
        assert eps2 > eps1, "More steps should use more ε"

    def test_laplace_noise_mechanism(self):
        cfg = DPConfig(mechanism="laplace", noise_multiplier=1.0, max_grad_norm=1.0)
        engine = DPEngine(cfg)
        model = self._make_model_with_grads()
        eps = engine.add_noise(model, dataset_size=500, batch_size=32, num_steps=5)
        assert eps > 0.0

    def test_parameter_delta_and_apply(self):
        import copy
        model1 = build_model()
        model2 = copy.deepcopy(model1)

        # Offset every parameter (not buffers like running_mean) by exactly 0.5
        for p in model2.parameters():
            p.data += 0.5

        global_sd = model1.state_dict()
        local_sd = model2.state_dict()
        delta = compute_parameter_delta(global_sd, local_sd)

        # Trainable parameter keys have no "running_" or "num_batches"
        param_keys = {name for name, _ in model1.named_parameters()}

        for name, d in delta.items():
            if name in param_keys:
                # Delta for trainable params must be exactly 0.5
                assert torch.allclose(d, torch.full_like(d, 0.5), atol=1e-4), \
                    f"Delta mismatch for trainable param {name}: mean={d.mean().item():.4f}"
            else:
                # Buffers (running stats) were not offset, delta is 0
                assert torch.allclose(d, torch.zeros_like(d), atol=1e-4), \
                    f"Buffer delta unexpectedly non-zero for {name}"

        # Applying delta back fully reconstructs local_sd
        updated = apply_parameter_delta(global_sd, delta, weight=1.0)
        for name in global_sd:
            assert torch.allclose(updated[name].float(), local_sd[name].float(), atol=1e-4), \
                f"Apply delta mismatch for {name}"

    # ------------------------------------------------------------------
    # DP-SGD (per-sample clipping + RDP accounting)
    # ------------------------------------------------------------------

    def _make_batch(self, batch_size: int = 6):
        x = torch.randn(batch_size, 30)
        y = torch.randint(0, 2, (batch_size,)).float()
        return x, y

    def test_per_sample_gradients_have_batch_dimension(self):
        engine = DPEngine(DPConfig(max_grad_norm=0.5))
        model = build_model()
        x, y = self._make_batch(6)

        per_sample = engine.compute_per_sample_gradients(model, x, y)

        assert per_sample, "No per-sample gradients were produced"
        for name, grad in per_sample.items():
            assert grad.shape[0] == 6, f"{name} missing per-sample dimension"
            assert torch.isfinite(grad).all(), f"{name} contains non-finite values"

    def test_per_sample_clipping_bounds_each_example(self):
        bound = 0.05
        engine = DPEngine(DPConfig(max_grad_norm=bound))
        model = build_model()
        x, y = self._make_batch(6)

        per_sample = engine.compute_per_sample_gradients(model, x, y)
        clipped, factors, pre_clip_norms = engine.clip_per_sample_gradients(per_sample)

        # Recompute each example's global gradient norm after clipping.
        for sample_idx in range(6):
            squared_norm = sum(
                grad[sample_idx].double().pow(2).sum().item()
                for grad in clipped.values()
            )
            norm = math.sqrt(squared_norm)
            assert norm <= bound + 1e-4, (
                f"Sample {sample_idx} norm {norm:.6f} exceeds clip bound {bound}"
            )

        assert factors.shape == (6,)
        assert pre_clip_norms.shape == (6,)
        assert torch.all((factors >= 0.0) & (factors <= 1.0))

    def test_privatize_gradients_matches_clipped_mean_without_noise(self):
        cfg = DPConfig(max_grad_norm=0.5, noise_multiplier=0.0)
        engine = DPEngine(cfg)
        model = build_model()
        x, y = self._make_batch(6)

        per_sample = engine.compute_per_sample_gradients(model, x, y)
        clipped, _, _ = engine.clip_per_sample_gradients(per_sample)
        engine.privatize_gradients(model, per_sample, batch_size=6)

        for name, param in model.named_parameters():
            if name not in clipped:
                continue
            expected = clipped[name].sum(dim=0) / 6.0
            assert torch.allclose(param.grad, expected, atol=1e-5), (
                f"Gradient for {name} is not the mean of clipped per-sample grads"
            )

    def test_gaussian_epsilon_uses_opacus_rdp_accountant(self):
        accountant = RDPAccountant()
        for _ in range(10):
            accountant.step(noise_multiplier=1.1, sample_rate=0.01)
        expected = accountant.get_epsilon(delta=1e-5)

        actual = _compute_epsilon_gaussian(10, 0.01, 1.1, 1e-5)
        assert actual == pytest.approx(expected, rel=1e-9)

    def test_record_steps_uses_rdp_accountant(self):
        engine = DPEngine(DPConfig(delta=1e-5, noise_multiplier=1.1))
        engine.record_steps(noise_multiplier=1.1, sample_rate=0.01, num_steps=10)

        accountant = RDPAccountant()
        for _ in range(10):
            accountant.step(noise_multiplier=1.1, sample_rate=0.01)
        expected = accountant.get_epsilon(delta=1e-5)

        assert engine.budget.rdp_steps == 10
        assert engine.cumulative_epsilon == pytest.approx(expected, rel=1e-9)
        summary = engine.budget_summary()
        assert summary["accountant"] == "RDP (Opacus)"
        assert summary["rdp_steps"] == 10

    def test_prepare_model_freezes_batchnorm(self):
        engine = DPEngine()
        model = build_model()
        model.train()

        engine.prepare_model(model)

        batch_norms = [
            module for module in model.modules()
            if isinstance(module, nn.BatchNorm1d)
        ]
        assert batch_norms, "Test model should contain BatchNorm layers"
        assert all(not module.training for module in batch_norms)


# ===========================================================================
# Client DP-SGD training smoke test (no server required)
# ===========================================================================

class TestClientDPSGD:

    def test_local_train_uses_dp_sgd(self, monkeypatch, tmp_path):
        from trustfed.client.node import ClientNode

        data_cfg = DataConfig(
            num_samples=300,
            fraud_ratio=0.05,
            dataset_path=str(tmp_path / "client_dp.parquet"),
            seed=7,
        )

        monkeypatch.setattr(FL_CONFIG, "local_epochs", 1)
        monkeypatch.setattr(FL_CONFIG, "batch_size", 16)
        monkeypatch.setattr(
            "trustfed.client.node.FederatedDataPartitioner",
            lambda: FederatedDataPartitioner(cfg=data_cfg, num_clients=3),
        )

        node = ClientNode(client_id="bank_A", client_idx=0, name="Alpha Bank")
        loss, accuracy, steps = node._local_train()

        assert steps > 0, "DP-SGD should process at least one Poisson batch"
        assert math.isfinite(loss), f"Non-finite loss: {loss}"
        assert 0.0 <= accuracy <= 1.0
        assert node._last_sample_rate > 0.0
        assert 0.0 < node._last_sample_rate <= 1.0
        assert node.dp_engine.budget.rdp_steps == 0, (
            "Accounting should be recorded once per round, not per batch"
        )


# ===========================================================================
# Packaging, checkpoint, and dashboard hygiene
# ===========================================================================

class TestHygieneAndSafety:

    def test_pyproject_uses_valid_setuptools_backend(self):
        import tomllib
        from pathlib import Path

        data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
        assert data["build-system"]["build-backend"] == "setuptools.build_meta"

    def test_checkpoint_is_session_scoped_and_weights_only(self, tmp_path):
        import json
        from pathlib import Path

        from trustfed.config import ServerConfig
        from trustfed.server.aggregator import FedAvgAggregator

        cfg = ServerConfig(checkpoint_dir=str(tmp_path))
        aggregator = FedAvgAggregator(srv_cfg=cfg)
        aggregator._round = 1

        path_s1 = aggregator.save_checkpoint(
            {"loss": 0.5, "session": "first"}, session_id=1
        )
        path_s2 = aggregator.save_checkpoint({"loss": 0.7}, session_id=2)

        name_s1 = Path(path_s1).name
        name_s2 = Path(path_s2).name
        assert name_s1 == "session_1_round_0001.pt"
        assert name_s2 == "session_2_round_0001.pt"
        assert path_s1 != path_s2

        # Weights payload contains tensors/round only — never metadata.
        payload = torch.load(path_s1, map_location="cpu", weights_only=True)
        assert "state_dict" in payload
        assert "metadata" not in payload
        assert payload["round"] == 1
        assert payload["session_id"] == 1

        # Metadata lives in a JSON sidecar and round-trips through load.
        sidecar = Path(path_s1).with_suffix(".json")
        assert sidecar.exists()
        assert json.loads(sidecar.read_text(encoding="utf-8"))["loss"] == 0.5

        restored = FedAvgAggregator(srv_cfg=cfg)
        metadata = restored.load_checkpoint(path_s1)
        assert metadata["loss"] == 0.5
        assert restored.current_round == 1
        assert Path(restored.latest_checkpoint_path()).suffix == ".pt"

    def test_dashboard_escapes_untrusted_strings(self):
        from dashboard.monitor import WEB_HTML

        assert "function escapeHtml" in WEB_HTML
        assert "escapeHtml(c.client_id)" in WEB_HTML
        assert "escapeHtml(sh.client_id)" in WEB_HTML
        assert "escapeHtml(r.clients)" in WEB_HTML
        assert "escapeHtml(r.checkpoint_path)" in WEB_HTML
        assert "escapeHtml(m.label || m.key)" in WEB_HTML
        # Raw interpolation of untrusted client ids must be gone.
        assert "${c.client_id}" not in WEB_HTML
        assert "${sh.client_id}" not in WEB_HTML
        assert "${r.checkpoint_path}" not in WEB_HTML
        assert "${m.label" not in WEB_HTML
        # Session/checkpoint strings are rendered with textContent.
        assert "document.getElementById('session-meta').textContent" in WEB_HTML
        assert "latest_checkpoint" in WEB_HTML
        # SVG node labels and event log entries use textContent, not HTML.
        assert "label.textContent = client.id" in WEB_HTML
        assert "item.textContent =" in WEB_HTML

    def test_dashboard_has_3d_views_and_light_beam_topology(self):
        """The command-center UI exposes 3D cards, view tabs, and beam hooks."""
        from dashboard.monitor import WEB_HTML

        # Four switchable views.
        for view in ("overview", "consortium", "benchmarks", "logs"):
            assert f'data-view="{view}"' in WEB_HTML
            assert f'data-view-panel="{view}"' in WEB_HTML

        # Four plain-English KPI cards.
        for kpi in ("kpi-clients", "kpi-eps", "kpi-auprc", "kpi-auc"):
            assert f'id="{kpi}"' in WEB_HTML

        # 3D hover-enlarge cards with reduced-motion accessibility.
        assert "perspective: 1000px" in WEB_HTML
        assert "transform-style: preserve-3d" in WEB_HTML
        assert "translateY(-4px) scale(1.045)" in WEB_HTML
        assert "prefers-reduced-motion: reduce" in WEB_HTML

        # Multi-client topology + manual/automatic light-beam hooks.
        assert 'id="topology"' in WEB_HTML
        assert 'id="topology-particles"' in WEB_HTML
        assert 'id="beam-simulate"' in WEB_HTML
        assert "function spawnBeamParticle" in WEB_HTML
        assert "function pulseDirection" in WEB_HTML
        assert "function simulateBeams" in WEB_HTML
        assert "function autoBeamFromTelemetry" in WEB_HTML
        assert "requestAnimationFrame" in WEB_HTML

        # Send (upload) and receive (broadcast) directions plus recovery state.
        assert "Client → server" in WEB_HTML
        assert "Server → client" in WEB_HTML
        assert "light pulse" in WEB_HTML
        assert "secagg_recovery" in WEB_HTML
        assert "beam-upload" in WEB_HTML
        assert "beam-download" in WEB_HTML
        assert "beam-alert" in WEB_HTML

    def test_dashboard_web_route_serves_html(self):
        """GET / on the dashboard app returns 200 with the TrustFed UI markup."""
        from fastapi.testclient import TestClient

        from dashboard.monitor import create_dashboard_app
        from dashboard.web_ui import WEB_HTML

        client = TestClient(create_dashboard_app())
        response = client.get("/")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.text == WEB_HTML
        for marker in (
            "TrustFed Control Center",
            'data-view="overview"',
            'id="topology"',
            'id="kpi-auprc"',
        ):
            assert marker in response.text

    def test_monitor_cli_defaults_to_web_on_8080(self):
        """`python -m dashboard.monitor` starts the web UI, with --cli opt-in."""
        from dashboard.monitor import build_parser

        default = build_parser().parse_args([])
        assert default.mode == "web"
        assert default.host == "127.0.0.1"
        assert default.web_port == 8080

        cli = build_parser().parse_args(["--cli", "--interval", "5"])
        assert cli.mode == "cli"
        assert cli.interval == 5

        custom = build_parser().parse_args(
            ["--web", "--host", "0.0.0.0", "--web-port", "8091"]
        )
        assert custom.mode == "web"
        assert custom.host == "0.0.0.0"
        assert custom.web_port == 8091


class TestFedAvgAggregator:

    def _make_update(self, offset: float, n_samples: int, cid: str) -> dict:
        model = build_model()
        for p in model.parameters():
            p.data = torch.full_like(p.data, offset)
        return {
            "state_dict": model.state_dict(),
            "n_samples": n_samples,
            "client_id": cid,
        }

    def test_equal_weight_average(self):
        """With equal sample counts, FedAvg should average the weights equally."""
        agg = FedAvgAggregator()
        updates = [
            self._make_update(1.0, 100, "c1"),
            self._make_update(3.0, 100, "c2"),
        ]
        new_sd = agg.aggregate(updates)
        for name, val in new_sd.items():
            if "weight" in name or "bias" in name:
                expected = 2.0  # (1.0 * 0.5 + 3.0 * 0.5)
                assert torch.allclose(val, torch.full_like(val, expected), atol=1e-5), \
                    f"Expected {expected} for {name}, got {val.mean().item()}"

    def test_weighted_average(self):
        """Clients with more samples should dominate."""
        agg = FedAvgAggregator()
        updates = [
            self._make_update(0.0, 900, "c1"),  # 90% weight
            self._make_update(10.0, 100, "c2"), # 10% weight
        ]
        new_sd = agg.aggregate(updates)
        for name, val in new_sd.items():
            if "weight" in name:
                expected = 1.0  # 0.0*0.9 + 10.0*0.1
                assert torch.allclose(val, torch.full_like(val, expected), atol=1e-4)

    def test_round_counter_increments(self):
        agg = FedAvgAggregator()
        updates = [self._make_update(1.0, 100, "c1")]
        agg.aggregate(updates)
        assert agg.current_round == 1
        agg.aggregate(updates)
        assert agg.current_round == 2

    def test_quorum_check(self):
        fl_cfg = FLConfig(min_client_fraction=0.5)
        agg = FedAvgAggregator(fl_cfg=fl_cfg)
        assert agg.has_quorum(3, 4)   # 75% >= 50%
        assert not agg.has_quorum(1, 4)  # 25% < 50%
        assert not agg.has_quorum(0, 4)
        assert not agg.has_quorum(0, 0)

    def test_empty_updates_returns_unchanged_model(self):
        agg = FedAvgAggregator()
        sd_before = {k: v.clone() for k, v in agg.global_model.state_dict().items()}
        agg.aggregate([])
        sd_after = agg.global_model.state_dict()
        for k in sd_before:
            assert torch.allclose(sd_before[k], sd_after[k])

    def test_weights_serialisation(self):
        agg = FedAvgAggregator()
        raw = agg.get_global_weights_bytes()
        assert len(raw) > 0
        agg2 = FedAvgAggregator()
        agg2.load_weights_from_bytes(raw)
        for k in agg.global_model.state_dict():
            assert torch.allclose(
                agg.global_model.state_dict()[k],
                agg2.global_model.state_dict()[k],
            )


# ===========================================================================
# Secure Aggregation (pairwise masking + dropout recovery)
# ===========================================================================

class TestSecAgg:

    SECRET = "unit-test-secagg-secret"
    SESSION_ID = 99
    ROUND = 1

    def _update(
        self,
        value: float,
        n_samples: int,
        cid: str,
        participants: list[str],
    ) -> dict:
        from trustfed.privacy.secagg import (
            build_recovery_shares,
            mask_state_dict,
        )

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
            session_id=self.SESSION_ID,
            round_number=self.ROUND,
            secret=self.SECRET,
        )
        meta = build_recovery_shares(
            state_dict,
            client_id=cid,
            participants=participants,
            session_id=self.SESSION_ID,
            round_number=self.ROUND,
            secret=self.SECRET,
        )
        meta.update(
            {
                "participants": participants,
                "session_id": self.SESSION_ID,
                "round": self.ROUND,
            }
        )
        return {
            "state_dict": masked,
            "n_samples": n_samples,
            "client_id": cid,
            "secagg": meta,
        }

    @staticmethod
    def _assert_model_value(state_dict: dict, expected: float, atol: float = 1e-4):
        for name, tensor in state_dict.items():
            if "weight" in name or "bias" in name:
                assert torch.allclose(
                    tensor, torch.full_like(tensor, expected), atol=atol
                ), f"{name}: expected {expected}, got {tensor.mean().item()}"

    def test_pairwise_masks_cancel_and_exact_sum_recovered(self):
        participants = ["bank_A", "bank_B", "bank_C"]
        updates = [
            self._update(1.0, 300, "bank_A", participants),
            self._update(2.0, 200, "bank_B", participants),
            self._update(5.0, 100, "bank_C", participants),
        ]

        # Individual masked updates must not equal the raw update.
        raw_a = updates[0]["state_dict"]["network.0.weight"]
        assert raw_a.mean().item() != 1.0 * 300

        agg = FedAvgAggregator()
        out = agg.aggregate_secagg(updates)

        expected = (1.0 * 300 + 2.0 * 200 + 5.0 * 100) / 600
        self._assert_model_value(out, expected)

    def test_dropout_recovery_matches_active_weighted_average(self):
        from trustfed.privacy.secagg import combine_recovery_corrections

        participants = ["bank_A", "bank_B", "bank_C"]
        updates = [
            self._update(1.0, 300, "bank_A", participants),
            self._update(2.0, 200, "bank_B", participants),
            self._update(9.0, 100, "bank_C", participants),
        ]

        active = updates[:2]
        dropped = ["bank_C"]
        corrections = combine_recovery_corrections(active, dropped)

        agg = FedAvgAggregator()
        out = agg.aggregate_secagg(
            active,
            dropped_client_ids=dropped,
            recovery_corrections=corrections,
        )

        expected = (1.0 * 300 + 2.0 * 200) / 500
        self._assert_model_value(out, expected)

    def test_recovery_shares_are_limited_to_dropped_peers(self):
        from trustfed.privacy.secagg import build_recovery_correction

        participants = ["bank_A", "bank_B", "bank_C"]
        model = build_model()
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(1.0)

        shares = build_recovery_correction(
            model.state_dict(),
            client_id="bank_A",
            dropped_client_ids=["bank_C"],
            participants=participants,
            session_id=self.SESSION_ID,
            round_number=self.ROUND,
            secret=self.SECRET,
        )

        # Only the dropped peer's masks are revealed; the surviving peer's
        # masks stay secret.
        assert set(shares["pair_corrections"]) == {"bank_C"}
        assert set(shares["self_masks"]) == {"bank_C"}
        assert "bank_B" not in shares["pair_corrections"]

    def test_recovery_requires_two_survivors(self):
        from trustfed.privacy.secagg import SecAggError, combine_recovery_corrections

        participants = ["bank_A", "bank_B", "bank_C"]
        updates = [
            self._update(1.0, 100, cid, participants) for cid in participants
        ]
        with pytest.raises(SecAggError):
            combine_recovery_corrections(updates[:1], ["bank_B", "bank_C"])

    def test_insufficient_active_clients_rejected(self):
        from trustfed.privacy.secagg import SecAggError

        participants = ["bank_A", "bank_B"]
        update = self._update(1.0, 100, "bank_A", participants)
        agg = FedAvgAggregator()
        with pytest.raises(SecAggError):
            agg.aggregate_secagg([update])

    def test_mismatched_shapes_rejected(self):
        from trustfed.privacy.secagg import SecAggError

        participants = ["bank_A", "bank_B"]
        good = self._update(1.0, 100, "bank_A", participants)
        bad = self._update(2.0, 100, "bank_B", participants)
        bad["state_dict"] = dict(bad["state_dict"])
        bad["state_dict"]["network.0.weight"] = torch.zeros(
            1, dtype=bad["state_dict"]["network.0.weight"].dtype
        )

        agg = FedAvgAggregator()
        with pytest.raises(SecAggError):
            agg.aggregate_secagg([good, bad])

    def test_missing_keys_rejected(self):
        from trustfed.privacy.secagg import SecAggError

        participants = ["bank_A", "bank_B"]
        good = self._update(1.0, 100, "bank_A", participants)
        bad = self._update(2.0, 100, "bank_B", participants)
        bad["state_dict"] = dict(bad["state_dict"])
        bad["state_dict"].pop("network.0.weight")

        agg = FedAvgAggregator()
        with pytest.raises(SecAggError):
            agg.aggregate_secagg([good, bad])


# ===========================================================================
# Non-IID Data Partitioner Tests
# ===========================================================================

class TestDataPartitioner:

    def test_synthetic_generation_shape(self):
        df = generate_synthetic_transactions(num_samples=500, fraud_ratio=0.05, seed=0, input_dim=10)
        assert len(df) == 500
        assert "Class" in df.columns
        assert df["Class"].isin([0, 1]).all()

    def test_synthetic_fraud_ratio_approximate(self):
        df = generate_synthetic_transactions(num_samples=10_000, fraud_ratio=0.02, seed=0)
        actual_ratio = df["Class"].mean()
        assert abs(actual_ratio - 0.02) < 0.005, f"Fraud ratio {actual_ratio} deviates too much"

    def test_dirichlet_partition_covers_all(self):
        labels = np.array([0] * 800 + [1] * 200)
        partitions = dirichlet_partition(labels, num_clients=3, alpha=0.5, seed=42)
        all_indices = set()
        for p in partitions:
            all_indices.update(p.tolist())
        assert all_indices == set(range(len(labels))), "Some samples not assigned"

    def test_dirichlet_partition_non_iid(self):
        """Low alpha should create highly skewed class distributions."""
        labels = np.array([0] * 500 + [1] * 500)
        parts = dirichlet_partition(labels, num_clients=5, alpha=0.01, seed=0)
        fraud_ratios = [labels[p].mean() for p in parts if len(p) > 0]
        # At very low alpha, some clients should have ratio near 0 or near 1
        assert max(fraud_ratios) > 0.5 or min(fraud_ratios) < 0.5

    def test_transaction_dataset_len(self):
        df = generate_synthetic_transactions(1000, 0.05, 42)
        ds = TransactionDataset(df, fit_scaler=True)
        assert len(ds) == 1000

    def test_transaction_dataset_item_shapes(self):
        # input_dim=10 → 9 feature cols (V1..V9) + Amount = 10 cols minus Class = 10 features
        df = generate_synthetic_transactions(100, 0.05, 42, input_dim=10)
        ds = TransactionDataset(df, fit_scaler=True)
        X, y = ds[0]
        # Feature cols = (input_dim - 1) V-cols + 1 Amount col = input_dim columns
        expected_features = 10  # 9 Vx + Amount
        assert X.shape == (expected_features,), f"Expected ({expected_features},), got {X.shape}"
        assert y.shape == ()

    def test_pos_weight_imbalanced(self):
        """pos_weight should be > 1 for imbalanced datasets."""
        df = generate_synthetic_transactions(1000, 0.05, 42)
        ds = TransactionDataset(df, fit_scaler=True)
        pw = ds.pos_weight()
        assert float(pw) > 1.0, "pos_weight should be >1 for class-imbalanced data"

    def test_federated_partitioner_client_count(self, tmp_path):
        import os
        cfg = DataConfig(
            num_samples=2000,
            dataset_path=str(tmp_path / "tx.parquet"),
            dirichlet_alpha=0.5,
            seed=0,
        )
        # Monkey-patch FL_CONFIG num_clients
        from trustfed.config import FL_CONFIG
        orig = FL_CONFIG.num_clients
        FL_CONFIG.num_clients = 3
        try:
            partitioner = FederatedDataPartitioner(cfg)
            for cid in range(3):
                train_ds, val_ds = partitioner.get_client_datasets(cid)
                assert len(train_ds) > 0
                assert len(val_ds) > 0
        finally:
            FL_CONFIG.num_clients = orig


# ===========================================================================
# Integration smoke test (no server needed)
# ===========================================================================

class TestEndToEndLocal:
    """Quick integration test: simulates one FL round locally."""

    def test_one_round_aggregation(self):
        """Train one local epoch per client and aggregate — should not crash."""
        from trustfed.config import DataConfig, FLConfig
        cfg_data = DataConfig(num_samples=1000, dataset_path="test_data.parquet", seed=99)
        cfg_fl = FLConfig(local_epochs=1, batch_size=32, num_clients=2)

        from trustfed.config import FL_CONFIG, DATA_CONFIG
        FL_CONFIG.num_clients = 2
        FL_CONFIG.local_epochs = 1
        FL_CONFIG.batch_size = 32

        partitioner = FederatedDataPartitioner(cfg_data)
        agg = FedAvgAggregator()
        updates = []

        for cid in range(2):
            train_ds, _ = partitioner.get_client_datasets(cid)
            loader = partitioner.get_dataloader(train_ds, batch_size=32, use_weighted_sampler=False)
            model = build_model()
            model.load_state_dict(agg.global_model.state_dict())
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.BCEWithLogitsLoss()
            for X, y in loader:
                optimizer.zero_grad()
                criterion(model(X), y).backward()
                optimizer.step()
                break  # one batch is enough for the smoke test
            updates.append({"state_dict": model.state_dict(), "n_samples": len(train_ds), "client_id": f"c{cid}"})

        new_sd = agg.aggregate(updates)
        assert new_sd is not None
        assert agg.current_round == 1

        # Cleanup
        import os
        if os.path.exists("test_data.parquet"):
            os.remove("test_data.parquet")
        FL_CONFIG.num_clients = 3
        FL_CONFIG.local_epochs = 3
        FL_CONFIG.batch_size = 64
