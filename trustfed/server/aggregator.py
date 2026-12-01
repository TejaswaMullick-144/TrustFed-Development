"""
FedAvg aggregator with weighted averaging, robust straggler handling,
and optional model checkpointing.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Optional

import torch

from trustfed.config import (
    FL_CONFIG,
    SECAGG_CONFIG,
    SERVER_CONFIG,
    FLConfig,
    SecAggConfig,
    ServerConfig,
)
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.secagg import SecAggError, validate_state_dicts

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FedAvg
# ---------------------------------------------------------------------------

class FedAvgAggregator:
    """
    Federated Averaging (McMahan et al., 2017) with weighted aggregation.

    Each participating client contributes weights proportional to its local
    dataset size (``n_samples``).  Stragglers (clients that miss the deadline)
    are excluded automatically — the round proceeds as long as at least
    ``min_client_fraction`` of registered clients have responded.

    Parameters
    ----------
    fl_cfg   : FLConfig — round / fraction settings.
    srv_cfg  : ServerConfig — checkpoint directory.
    """

    def __init__(
        self,
        fl_cfg: Optional[FLConfig] = None,
        srv_cfg: Optional[ServerConfig] = None,
        secagg_cfg: Optional[SecAggConfig] = None,
    ) -> None:
        self.fl_cfg = fl_cfg or FL_CONFIG
        self.srv_cfg = srv_cfg or SERVER_CONFIG
        self.secagg_cfg = secagg_cfg or SECAGG_CONFIG
        self._global_model: FraudNet = build_model()
        self._round: int = 0

        # Ensure checkpoint directory exists
        Path(self.srv_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def global_model(self) -> FraudNet:
        """Current global model."""
        return self._global_model

    @property
    def current_round(self) -> int:
        return self._round

    # ------------------------------------------------------------------
    # Core FedAvg
    # ------------------------------------------------------------------

    def aggregate(
        self,
        client_updates: list[dict],
    ) -> dict[str, torch.Tensor]:
        """
        Perform weighted FedAvg aggregation.

        Parameters
        ----------
        client_updates : list of dicts, each with:
            - ``state_dict``  : dict[str, Tensor] — local model state dict.
            - ``n_samples``   : int — number of training samples used.
            - ``client_id``   : str — identifier for logging.

        Returns
        -------
        New global state dict (also applied to ``self._global_model`` in-place).
        """
        if not client_updates:
            logger.warning("No client updates to aggregate in round %d", self._round + 1)
            return self._global_model.state_dict()

        total_samples = sum(u["n_samples"] for u in client_updates)
        if total_samples == 0:
            logger.warning("Total sample count is 0; skipping aggregation.")
            return self._global_model.state_dict()

        # Initialise accumulator with zeros (matching global model keys)
        global_sd = self._global_model.state_dict()
        new_sd: dict[str, torch.Tensor] = {}
        for key, val in global_sd.items():
            if val.is_floating_point():
                new_sd[key] = torch.zeros_like(val, dtype=torch.float32)
            else:
                new_sd[key] = torch.zeros_like(val)

        # Weighted sum (float tensors averaged by n_k / N_t; int buffers take max)
        weight_summary: list[str] = []
        for update in client_updates:
            weight = update["n_samples"] / total_samples
            weight_summary.append(f"{update['client_id']}:{weight:.3f}")
            client_sd = update["state_dict"]
            for key, acc in new_sd.items():
                param = client_sd[key].to(acc.device)
                if acc.is_floating_point():
                    acc.add_(param.float() * weight)
                else:
                    # Non-floating buffers such as BatchNorm num_batches_tracked
                    new_sd[key] = torch.maximum(acc, param.to(acc.dtype))

        # Cast floating tensors back to original dtypes
        for key, val in global_sd.items():
            if val.is_floating_point():
                new_sd[key] = new_sd[key].to(val.dtype)

        # Apply to global model
        self._global_model.load_state_dict(new_sd)
        self._round += 1

        logger.info(
            "Round %d aggregated: %d clients (%s), %d total samples",
            self._round,
            len(client_updates),
            ", ".join(weight_summary),
            total_samples,
        )
        return new_sd

    # ------------------------------------------------------------------
    # Secure Aggregation (pairwise-masked updates)
    # ------------------------------------------------------------------

    def aggregate_secagg(
        self,
        client_updates: list[dict],
        dropped_client_ids: Optional[list[str]] = None,
        recovery_corrections: Optional[dict[str, torch.Tensor]] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Aggregate client updates that were masked with pairwise SecAgg masks.

        Each ``state_dict`` is expected to contain ``n_samples * x_i`` plus
        pairwise/self masks.  Active-client masks cancel; ``recovery_corrections``
        cancels the residual mask terms for clients listed in
        ``dropped_client_ids``.  The result is the sample-weighted FedAvg model.

        Raises
        ------
        SecAggError
            If updates are shape/dtype incompatible, fewer than
            ``secagg_cfg.min_clients`` clients survive, or sample counts are
            invalid.
        """
        if not client_updates:
            raise SecAggError("No client updates to aggregate")
        if len(client_updates) < max(1, int(self.secagg_cfg.min_clients)):
            raise SecAggError(
                f"SecAgg requires at least {self.secagg_cfg.min_clients} "
                f"surviving clients, got {len(client_updates)}"
            )

        state_dicts = [u["state_dict"] for u in client_updates]
        validate_state_dicts(state_dicts)

        total_samples = sum(int(u["n_samples"]) for u in client_updates)
        if total_samples <= 0:
            raise SecAggError("Total sample count must be positive")

        # Validate against the global model so a malformed update cannot
        # corrupt the checkpoint / crash load_state_dict.
        global_sd = self._global_model.state_dict()
        for index, sd in enumerate(state_dicts):
            if set(sd) != set(global_sd):
                raise SecAggError(
                    f"Client update {index} has keys that do not match the "
                    "global model state dict"
                )
            for key, val in sd.items():
                if val.shape != global_sd[key].shape:
                    raise SecAggError(
                        f"Client update {index} key '{key}' shape mismatch: "
                        f"{tuple(val.shape)} != {tuple(global_sd[key].shape)}"
                    )

        new_sd: dict[str, torch.Tensor] = {}
        for key, val in global_sd.items():
            if val.is_floating_point():
                new_sd[key] = torch.zeros_like(val, dtype=torch.float32)
            else:
                new_sd[key] = torch.zeros_like(val)

        # Sum masked, sample-weighted updates.
        for update in client_updates:
            for key, acc in new_sd.items():
                param = update["state_dict"][key].to(acc.device)
                if acc.is_floating_point():
                    acc.add_(param.to(torch.float32))
                else:
                    new_sd[key] = torch.maximum(acc, param.to(acc.dtype))

        # Cancel residual masks for clients that dropped before upload.
        if recovery_corrections:
            for key, acc in new_sd.items():
                correction = recovery_corrections.get(key)
                if correction is not None and acc.is_floating_point():
                    acc.add_(correction.to(acc.device).to(torch.float32))

        # Unweight by the surviving sample count and restore original dtypes.
        for key, val in global_sd.items():
            if val.is_floating_point():
                new_sd[key] = (new_sd[key] / float(total_samples)).to(val.dtype)
            else:
                new_sd[key] = new_sd[key].to(val.dtype)

        self._global_model.load_state_dict(new_sd)
        self._round += 1

        logger.info(
            "SecAgg round %d aggregated: %d active client(s), dropped=%s, "
            "%d total samples",
            self._round,
            len(client_updates),
            sorted(dropped_client_ids or []),
            total_samples,
        )
        return new_sd

    # ------------------------------------------------------------------
    # Straggler / participation check
    # ------------------------------------------------------------------

    def has_quorum(self, responded: int, registered: int) -> bool:
        """
        Return True if enough clients responded to proceed with aggregation.
        """
        if registered == 0:
            return False
        return (responded / registered) >= self.fl_cfg.min_client_fraction

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def get_global_weights_bytes(self) -> bytes:
        """Serialise global model state dict as bytes for broadcast."""
        return self._global_model.get_state_bytes()

    def load_weights_from_bytes(self, data: bytes) -> None:
        """Load global model state dict from raw bytes."""
        import io
        buf = io.BytesIO(data)
        sd = torch.load(buf, map_location="cpu", weights_only=True)
        self._global_model.load_state_dict(sd)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        metadata: Optional[dict] = None,
        session_id: Optional[int] = None,
    ) -> str:
        """
        Save the global model checkpoint to disk.

        Weights and metadata are stored separately:
          * ``<session>_round_XXXX.pt`` — tensors only, loaded with
            ``torch.load(..., weights_only=True)``.
          * ``<session>_round_XXXX.json`` — human-readable metadata sidecar.

        The session id is part of the filename so two sessions cannot
        overwrite each other's checkpoints.

        Returns the checkpoint file path.
        """
        ckpt_dir = Path(self.srv_cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        session_tag = (
            f"session_{int(session_id)}" if session_id is not None else "session_unknown"
        )
        ckpt_path = ckpt_dir / f"{session_tag}_round_{self._round:04d}.pt"

        # Never put metadata into the pickle payload: it is written as JSON.
        payload = {
            "round": int(self._round),
            "session_id": session_id,
            "state_dict": self._global_model.state_dict(),
        }
        torch.save(payload, ckpt_path)

        meta_path = ckpt_path.with_suffix(".json")
        try:
            meta_path.write_text(
                json.dumps(metadata or {}, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception:
            logger.exception("Failed to write checkpoint metadata sidecar: %s", meta_path)

        logger.info("Checkpoint saved: %s", ckpt_path)
        return str(ckpt_path)

    def load_checkpoint(self, path: str) -> dict:
        """
        Load a checkpoint and restore the global model.

        Uses ``weights_only=True`` so loading a checkpoint can never execute
        arbitrary pickle code.  Metadata is read from the JSON sidecar; legacy
        checkpoints that embedded a plain metadata dict are also supported.
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self._global_model.load_state_dict(payload["state_dict"])
        self._round = int(payload.get("round", 0))

        metadata = payload.get("metadata") or {}
        sidecar = Path(path).with_suffix(".json")
        if sidecar.exists():
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Could not read checkpoint metadata sidecar: %s", sidecar)

        logger.info("Checkpoint loaded from %s (round %d)", path, self._round)
        return metadata

    def latest_checkpoint_path(self) -> Optional[str]:
        """Return path to the most recent checkpoint, or None."""
        ckpt_dir = Path(self.srv_cfg.checkpoint_dir)
        # Supports both new session-scoped names and legacy round_*.pt files.
        checkpoints = sorted(
            ckpt_dir.glob("*.pt"),
            key=lambda p: p.stat().st_mtime,
        )
        return str(checkpoints[-1]) if checkpoints else None
