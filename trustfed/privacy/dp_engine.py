"""
Differential Privacy Engine — per-sample gradient clipping, calibrated noise,
and cumulative privacy budget (ε, δ) accounting.

The default path implements DP-SGD (Abadi et al., 2016):

    1. Compute a gradient for every example in the mini-batch.
    2. Clip each per-example gradient to L2 norm ``C``.
    3. Sum the clipped gradients.
    4. Add Gaussian noise ``N(0, σ² C² I)`` to the sum.
    5. Divide by the batch size before the optimizer step.

Privacy accounting is delegated to Opacus' RDP accountant
(``opacus.accountants.RDPAccountant``), which is a real moments/RDP
accountant rather than a hand-rolled analytic formula.

The legacy ``clip_gradients`` / ``add_noise`` helpers are retained for
backwards compatibility with existing callers and tests, but they operate on
the batch-mean gradient and MUST NOT be used for new DP-SGD training loops.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from opacus.accountants import RDPAccountant

from trustfed.config import DP_CONFIG, DPConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Privacy budget tracker
# ---------------------------------------------------------------------------

@dataclass
class PrivacyBudget:
    """
    Tracks cumulative (ε, δ) spent across FL rounds.

    Two accounting modes are supported:

    * ``update(epsilon)`` — legacy simple sequential composition.
    * ``record_steps(...)`` — Opacus RDP accountant over DP-SGD steps.

    New code should use ``record_steps``.  ``cumulative_epsilon`` reflects the
    RDP accountant once any steps have been recorded.
    """
    delta: float
    rounds_completed: int = 0
    cumulative_epsilon: float = 0.0
    per_round_epsilons: list[float] = field(default_factory=list)
    rdp_steps: int = 0
    _accountant: RDPAccountant = field(
        default_factory=RDPAccountant, repr=False, compare=False
    )

    def update(self, epsilon_round: float) -> None:
        """Add ε from one round using simple sequential composition (legacy)."""
        self.cumulative_epsilon += epsilon_round
        self.per_round_epsilons.append(epsilon_round)
        self.rounds_completed += 1

    def record_steps(
        self,
        noise_multiplier: float,
        sample_rate: float,
        num_steps: int = 1,
    ) -> float:
        """
        Record ``num_steps`` DP-SGD steps with the Opacus RDP accountant.

        Returns the cumulative ε after accounting for the new steps.
        """
        steps = int(num_steps)
        if steps <= 0:
            return self.cumulative_epsilon

        q = float(sample_rate)
        if q <= 0.0:
            logger.warning("Non-positive sample rate %.6f; skipping DP accounting.", q)
            return self.cumulative_epsilon
        q = min(q, 1.0)

        previous = self.cumulative_epsilon
        for _ in range(steps):
            self._accountant.step(
                noise_multiplier=float(noise_multiplier),
                sample_rate=q,
            )

        self.rdp_steps += steps
        self.cumulative_epsilon = float(self._accountant.get_epsilon(delta=self.delta))
        self.per_round_epsilons.append(max(0.0, self.cumulative_epsilon - previous))
        self.rounds_completed += 1
        return self.cumulative_epsilon

    def is_exhausted(self, max_epsilon: float) -> bool:
        """Return True when cumulative ε exceeds the allowed cap."""
        return self.cumulative_epsilon >= max_epsilon

    def summary(self) -> dict:
        return {
            "rounds_completed": self.rounds_completed,
            "cumulative_epsilon": round(self.cumulative_epsilon, 6),
            "delta": self.delta,
            "per_round_epsilons": [round(e, 6) for e in self.per_round_epsilons],
            "rdp_steps": self.rdp_steps,
            "accountant": "RDP (Opacus)" if self.rdp_steps else "sequential",
        }


# ---------------------------------------------------------------------------
# Analytic ε computation (Gaussian mechanism, RDP accountant)
# ---------------------------------------------------------------------------

def _compute_epsilon_gaussian(
    num_steps: int,
    sample_rate: float,
    noise_multiplier: float,
    delta: float,
) -> float:
    """
    Compute ε for the Gaussian mechanism using Opacus' RDP accountant.

    This replaces the previous hand-rolled ``q/σ · sqrt(2T log(1/δ)) + ...``
    formula with a real RDP → (ε, δ) conversion.

    Parameters
    ----------
    num_steps       : Number of DP-SGD steps to account for.
    sample_rate     : q = batch_size / dataset_size (Poisson sampling rate).
    noise_multiplier: σ (DP noise multiplier, applied to clipped gradients).
    delta           : Target δ.
    """
    if num_steps <= 0:
        return 0.0
    if noise_multiplier <= 0 or sample_rate <= 0:
        return float("inf")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta!r}")

    accountant = RDPAccountant()
    q = min(float(sample_rate), 1.0)
    for _ in range(int(num_steps)):
        accountant.step(
            noise_multiplier=float(noise_multiplier),
            sample_rate=q,
        )
    return float(accountant.get_epsilon(delta=delta))


def _compute_epsilon_laplace(
    sensitivity: float,
    noise_scale: float,
    num_steps: int,
) -> float:
    """
    Compute ε for the Laplace mechanism (legacy sequential composition).

    ε = num_steps * sensitivity / b   where b is the noise scale.

    Opacus does not provide an RDP accountant for Laplace noise, so this path
    remains a conservative classical-composition bound and is intended only
    for the legacy Laplace option.
    """
    if noise_scale <= 0:
        return float("inf")
    if num_steps <= 0:
        return 0.0
    return num_steps * sensitivity / noise_scale


# ---------------------------------------------------------------------------
# Core DP Engine
# ---------------------------------------------------------------------------

class DPEngine:
    """
    Applies DP-SGD to local training before model updates leave a client.

    Workflow per mini-batch:
        1. ``compute_per_sample_gradients(model, X, y, criterion)``.
        2. ``clip_per_sample_gradients(per_sample_grads)``.
        3. ``privatize_gradients(model, per_sample_grads, batch_size)``.
        4. ``optimizer.step()``.

    After a round:
        ``record_steps(σ, sample_rate, num_steps)`` updates the RDP accountant.

    Parameters
    ----------
    cfg : DPConfig
        DP configuration (clipping bound, noise multiplier, δ, mechanism).
    """

    def __init__(self, cfg: Optional[DPConfig] = None) -> None:
        self.cfg = cfg or DP_CONFIG
        self.budget = PrivacyBudget(delta=self.cfg.delta)

    # ------------------------------------------------------------------
    # Model preparation
    # ------------------------------------------------------------------

    @staticmethod
    def prepare_model(model: nn.Module) -> None:
        """
        Put the model into a DP-SGD-compatible state.

        BatchNorm updates couple examples inside a batch, so per-sample
        gradients are not well-defined while it is in training mode.  We freeze
        BatchNorm in evaluation mode (using its running statistics) and leave
        the rest of the network in training mode (e.g. Dropout).  The running
        statistics themselves are never updated during DP training and are
        therefore not a per-client leakage channel.
        """
        batch_norm_types = (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.SyncBatchNorm,
        )
        for module in model.modules():
            if isinstance(module, batch_norm_types):
                module.eval()

    # ------------------------------------------------------------------
    # Per-sample gradients
    # ------------------------------------------------------------------

    def compute_per_sample_gradients(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        criterion: Optional[nn.Module] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Return a mapping ``parameter_name -> per-sample gradient``.

        Each returned tensor has shape ``(batch_size, *parameter.shape)``.
        Uses ``torch.func.vmap`` over ``torch.func.grad`` so every example's
        gradient is computed independently.
        """
        if x.size(0) == 0:
            return {}
        if criterion is None:
            criterion = nn.BCEWithLogitsLoss()

        # Ensure BatchNorm does not couple samples during per-sample grads.
        self.prepare_model(model)

        params = {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        buffers = dict(model.named_buffers())

        def loss_for_one_sample(
            params_: dict[str, torch.Tensor],
            buffers_: dict[str, torch.Tensor],
            x_: torch.Tensor,
            y_: torch.Tensor,
        ) -> torch.Tensor:
            logits = torch.func.functional_call(
                model, (params_, buffers_), (x_.unsqueeze(0),)
            )
            return criterion(logits, y_.unsqueeze(0))

        grad_fn = torch.func.grad(loss_for_one_sample)
        per_sample = torch.func.vmap(
            grad_fn,
            in_dims=(None, None, 0, 0),
            randomness="different",
        )(params, buffers, x, y)

        return {name: grad.detach() for name, grad in per_sample.items()}

    def clip_per_sample_gradients(
        self,
        per_sample_grads: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Clip each example's gradient to global L2 norm ``max_grad_norm``.

        Returns
        -------
        clipped : dict[str, Tensor]
            Per-sample gradients after clipping.
        factors : Tensor
            Per-sample scaling factors in ``[0, 1]``.
        norms : Tensor
            Pre-clip per-sample gradient norms.
        """
        if not per_sample_grads:
            empty = torch.empty(0)
            return {}, empty, empty

        first = next(iter(per_sample_grads.values()))
        batch_size = first.shape[0]
        device = first.device

        squared_norms = torch.zeros(batch_size, device=device, dtype=torch.float64)
        for grad in per_sample_grads.values():
            squared_norms += grad.reshape(batch_size, -1).double().pow(2).sum(dim=1)
        norms = squared_norms.sqrt().to(first.dtype)

        bound = float(self.cfg.max_grad_norm)
        factors = torch.clamp(bound / (norms + 1e-12), max=1.0)

        clipped: dict[str, torch.Tensor] = {}
        for name, grad in per_sample_grads.items():
            view_shape = (batch_size,) + (1,) * (grad.dim() - 1)
            clipped[name] = grad * factors.reshape(view_shape)

        return clipped, factors, norms

    def privatize_gradients(
        self,
        model: nn.Module,
        per_sample_grads: dict[str, torch.Tensor],
        batch_size: Optional[int] = None,
    ) -> None:
        """
        Clip per-sample gradients, sum them, add calibrated noise, and assign
        the resulting batch-mean gradient to ``model.parameters()``.

        This is the DP-SGD release: the noise scale is ``σ * C`` on the *sum*
        of clipped per-example gradients, then divided by the batch size.
        """
        if not per_sample_grads:
            return

        if batch_size is None:
            batch_size = next(iter(per_sample_grads.values())).shape[0]
        batch_size = max(int(batch_size), 1)

        clipped, _, _ = self.clip_per_sample_gradients(per_sample_grads)
        bound = float(self.cfg.max_grad_norm)
        sigma = float(self.cfg.noise_multiplier)

        for name, param in model.named_parameters():
            if name not in clipped:
                continue

            summed = clipped[name].sum(dim=0)
            if self.cfg.mechanism == "gaussian":
                noise_std = sigma * bound
                noise = torch.randn(
                    summed.shape, device=summed.device, dtype=summed.dtype
                ) * noise_std
            else:  # laplace (legacy / conservative)
                # Per-coordinate L1 sensitivity for L2-clipped gradients is 2C.
                # Keep the same "larger sigma => more noise" convention as the
                # Gaussian mechanism.
                scale = (2.0 * bound) * max(sigma, 1e-12)
                noise = torch.distributions.Laplace(
                    loc=torch.zeros_like(summed),
                    scale=torch.full_like(summed, scale),
                ).sample()

            param.grad = (summed + noise) / batch_size

    # ------------------------------------------------------------------
    # Legacy batch-mean helpers (do not use for new DP-SGD code)
    # ------------------------------------------------------------------

    def clip_gradients(self, model: nn.Module) -> float:
        """
        DEPRECATED: clip the already-computed batch-mean gradient.

        This does *not* provide a valid per-example sensitivity bound.  It is
        kept only so older callers/tests continue to work; new training loops
        should use ``compute_per_sample_gradients`` + ``privatize_gradients``.
        """
        total_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=self.cfg.max_grad_norm
        )
        return float(total_norm)

    def compute_round_epsilon(
        self,
        dataset_size: int,
        batch_size: int,
        num_steps: int,
    ) -> float:
        """
        Compute ε for a single round using the Opacus RDP accountant.

        ``sample_rate`` is ``batch_size / dataset_size``.  For rigorous DP-SGD,
        use Poisson sampling (``opacus.data_loader.DPDataLoader``) so this rate
        matches the actual sampling mechanism.
        """
        sigma = float(self.cfg.noise_multiplier)
        sample_rate = batch_size / max(dataset_size, 1)

        if self.cfg.mechanism == "gaussian":
            return _compute_epsilon_gaussian(
                num_steps=num_steps,
                sample_rate=sample_rate,
                noise_multiplier=sigma,
                delta=self.cfg.delta,
            )
        return _compute_epsilon_laplace(
            sensitivity=self.cfg.max_grad_norm,
            noise_scale=sigma * self.cfg.max_grad_norm,
            num_steps=num_steps,
        )

    def add_noise(
        self,
        model: nn.Module,
        dataset_size: Optional[int] = None,
        batch_size: Optional[int] = None,
        num_steps: int = 1,
    ) -> float:
        """
        DEPRECATED: add noise to the batch-mean gradient in-place.

        Kept for backwards compatibility.  New code should call
        ``privatize_gradients`` after per-sample clipping.
        """
        bound = float(self.cfg.max_grad_norm)
        sigma = float(self.cfg.noise_multiplier)
        effective_batch = max(batch_size or 1, 1)
        sensitivity = bound / effective_batch

        with torch.no_grad():
            for param in model.parameters():
                if param.grad is None:
                    continue
                if self.cfg.mechanism == "gaussian":
                    noise = torch.normal(
                        mean=0.0,
                        std=sigma * sensitivity,
                        size=param.grad.shape,
                        device=param.grad.device,
                    )
                else:  # laplace
                    scale = sensitivity * max(sigma, 1e-12)
                    noise = torch.distributions.Laplace(
                        loc=torch.zeros_like(param.grad),
                        scale=torch.full_like(param.grad, scale),
                    ).sample()
                param.grad.add_(noise)

        if dataset_size is not None and batch_size is not None:
            return self.compute_round_epsilon(dataset_size, batch_size, num_steps)
        return 0.0

    # ------------------------------------------------------------------
    # Round accounting
    # ------------------------------------------------------------------

    def record_steps(
        self,
        noise_multiplier: float,
        sample_rate: float,
        num_steps: int = 1,
    ) -> float:
        """Record DP-SGD steps with the Opacus RDP accountant."""
        eps = self.budget.record_steps(
            noise_multiplier=noise_multiplier,
            sample_rate=sample_rate,
            num_steps=num_steps,
        )
        logger.info(
            "DP round %d: ε_total=%.4f after %d RDP steps (δ=%.1e)",
            self.budget.rounds_completed,
            eps,
            self.budget.rdp_steps,
            self.budget.delta,
        )
        return eps

    def record_round(self, epsilon_round: float) -> None:
        """Legacy sequential-composition update (kept for compatibility)."""
        self.budget.update(epsilon_round)
        logger.info(
            "DP round %d: ε_round=%.4f, ε_total=%.4f (δ=%.1e, sequential)",
            self.budget.rounds_completed,
            epsilon_round,
            self.budget.cumulative_epsilon,
            self.budget.delta,
        )

    @property
    def cumulative_epsilon(self) -> float:
        """Cumulative ε from the active accountant."""
        return float(self.budget.cumulative_epsilon)

    def is_budget_exhausted(self) -> bool:
        """Return True if cumulative ε has exceeded the configured cap."""
        return self.budget.is_exhausted(self.cfg.max_epsilon)

    def budget_summary(self) -> dict:
        """Return a JSON-serialisable privacy budget summary."""
        return self.budget.summary()


# ---------------------------------------------------------------------------
# Utility: extract & apply parameter deltas (for upload)
# ---------------------------------------------------------------------------

def compute_parameter_delta(
    global_params: dict[str, torch.Tensor],
    local_params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Compute the difference (delta) between local and global parameters.

    This is what clients upload to the server instead of raw weights,
    limiting information leakage even further.
    """
    return {
        name: (local_params[name] - global_params[name]).detach().cpu()
        for name in global_params
    }


def apply_parameter_delta(
    global_params: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
    weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Apply a weighted parameter delta to global parameters.

    Returns updated params (does NOT modify inputs in-place).
    """
    return {
        name: global_params[name] + weight * delta[name].to(global_params[name].device)
        for name in global_params
    }
