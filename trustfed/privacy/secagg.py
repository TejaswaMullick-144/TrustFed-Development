"""
Pairwise-masking Secure Aggregation (SecAgg) primitives.

This module implements the masking half of a Bonawitz-style secure
aggregation protocol, specialised for the TrustFed model-update workflow:

* Every client masks its **sample-weighted** state dict with:

  ``y_i = n_i * x_i + sum_{j>i} m_ij - sum_{j<i} m_ij + r_i``

  where ``m_ij`` is a deterministic pairwise mask shared by clients ``i``
  and ``j`` (``+m_ij`` for the lower id, ``-m_ij`` for the higher id) and
  ``r_i`` is an optional zero-sum self-mask (``r_i = t_i - t_{i-1}`` in the
  cyclic sorted participant order).

* When all participants survive, pairwise masks cancel exactly and the
  zero-sum self masks cancel exactly, so the server recovers
  ``sum_i n_i * x_i`` and only needs ``sum_i n_i`` to form a weighted average.

* When a client drops, the surviving pairwise terms and the missing self-mask
  do **not** cancel.  TrustFed uses **two-phase dropout recovery**: the server
  advertises the dropped set, survivors submit mask-cancellation shares for
  those dropped peers only (``build_recovery_correction``), and aggregation
  resumes.  Masks shared among surviving peers stay secret.

The masks are derived from a shared secret that is known to clients but not to
the server.  For a production system this should be replaced by authenticated
key agreement / proper secret sharing, but a seeded PRG keeps this prototype
dependency-free and deterministic.

``build_recovery_shares`` is a convenience helper that precomputes shares for
every peer (used by unit tests); the live client/server path uses the
dropped-peers-only ``build_recovery_correction`` instead.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Optional

import torch


class SecAggError(RuntimeError):
    """Raised when a SecAgg update is malformed or cannot be recovered."""


# ---------------------------------------------------------------------------
# Deterministic PRG helpers
# ---------------------------------------------------------------------------

def _seed(*parts: object) -> int:
    """Derive a stable 64-bit seed from arbitrary stringifiable parts."""
    msg = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:8], "big")


def _randn_like(template: torch.Tensor, seed: int) -> torch.Tensor:
    """Generate a deterministic standard-normal tensor with ``template`` shape."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) % (2**63 - 1))
    mask = torch.randn(
        template.shape,
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return mask


def _pair_seed(
    secret: str,
    session_id: Optional[int],
    round_number: int,
    client_a: str,
    client_b: str,
) -> int:
    lo, hi = sorted((client_a, client_b))
    return _seed("pair", secret, session_id, round_number, lo, hi)


def _self_seed(
    secret: str,
    session_id: Optional[int],
    round_number: int,
    client_id: str,
) -> int:
    return _seed("self", secret, session_id, round_number, client_id)


# ---------------------------------------------------------------------------
# Mask construction
# ---------------------------------------------------------------------------

def pairwise_mask(
    template: torch.Tensor,
    secret: str,
    session_id: Optional[int],
    round_number: int,
    client_id: str,
    peer_id: str,
) -> torch.Tensor:
    """
    Return this client's signed pairwise mask with ``peer_id``.

    Both clients derive the same base mask; the lexicographically smaller id
    adds it and the larger id subtracts it.  Summing over both therefore
    cancels to zero.
    """
    if client_id == peer_id:
        raise SecAggError("A client cannot have a pairwise mask with itself")
    base = _randn_like(
        template,
        _pair_seed(secret, session_id, round_number, client_id, peer_id),
    )
    return base if client_id < peer_id else -base


def self_mask(
    template: torch.Tensor,
    secret: str,
    session_id: Optional[int],
    round_number: int,
    client_id: str,
    previous_client_id: str,
) -> torch.Tensor:
    """
    Return the zero-sum self-mask for ``client_id``.

    ``t_i`` is deterministic per participant; using ``r_i = t_i - t_prev`` in
    sorted cyclic order makes ``sum_i r_i = 0`` while each individual ``r_i``
    still hides that client's own contribution.
    """
    current = _randn_like(
        template,
        _self_seed(secret, session_id, round_number, client_id),
    )
    previous = _randn_like(
        template,
        _self_seed(secret, session_id, round_number, previous_client_id),
    )
    return current - previous


def _ordered_participants(participants: Iterable[str], client_id: str) -> list[str]:
    ordered = sorted(dict.fromkeys(str(p) for p in participants))
    if client_id not in ordered:
        raise SecAggError(
            f"Client '{client_id}' is not in the participant list {ordered}"
        )
    return ordered


def mask_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    client_id: str,
    n_samples: int,
    participants: Iterable[str],
    session_id: Optional[int],
    round_number: int,
    secret: str,
    use_self_mask: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Mask a client's sample-weighted state dict for SecAgg upload.

    Floating-point tensors are scaled by ``n_samples`` and masked.  Integer
    buffers (e.g. BatchNorm ``num_batches_tracked``) are passed through and are
    aggregated with ``max`` server-side, matching plain FedAvg behaviour.
    """
    if n_samples <= 0:
        raise SecAggError(f"n_samples must be positive, got {n_samples}")

    ordered = _ordered_participants(participants, client_id)
    index = ordered.index(client_id)
    previous = ordered[index - 1]

    masked: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        tensor = value.detach().to("cpu")
        if not tensor.is_floating_point():
            masked[key] = tensor.clone()
            continue

        acc = tensor.to(torch.float32) * float(n_samples)
        for peer in ordered:
            if peer == client_id:
                continue
            acc = acc + pairwise_mask(
                tensor, secret, session_id, round_number, client_id, peer
            )
        if use_self_mask:
            acc = acc + self_mask(
                tensor, secret, session_id, round_number, client_id, previous
            )
        masked[key] = acc
    return masked


def build_recovery_shares(
    state_dict: Mapping[str, torch.Tensor],
    client_id: str,
    participants: Iterable[str],
    session_id: Optional[int],
    round_number: int,
    secret: str,
    use_self_mask: bool = True,
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """
    Build mask-cancellation shares for every expected peer.

    Returns ``{"pair_corrections": {peer: sd}, "self_masks": {peer: sd}}``.
    A peer's pair correction removes the mask term that this client added for
    that peer.  ``self_masks[peer]`` is the peer's zero-sum self-mask, which
    must be restored if the peer drops.  The server applies these shares only
    for clients that actually missed the round.
    """
    ordered = _ordered_participants(participants, client_id)
    pair_corrections: dict[str, dict[str, torch.Tensor]] = {}
    peer_self_masks: dict[str, dict[str, torch.Tensor]] = {}

    for peer in ordered:
        if peer == client_id:
            continue
        peer_index = ordered.index(peer)
        peer_previous = ordered[peer_index - 1]
        corrections: dict[str, torch.Tensor] = {}
        self_shares: dict[str, torch.Tensor] = {}

        for key, value in state_dict.items():
            tensor = value.detach().to("cpu")
            if not tensor.is_floating_point():
                corrections[key] = torch.zeros_like(tensor)
                self_shares[key] = torch.zeros_like(tensor)
                continue

            # Remove this client's signed mask with the peer.
            corrections[key] = -pairwise_mask(
                tensor, secret, session_id, round_number, client_id, peer
            )
            if use_self_mask:
                self_shares[key] = self_mask(
                    tensor, secret, session_id, round_number, peer, peer_previous
                )
            else:
                self_shares[key] = torch.zeros_like(tensor, dtype=torch.float32)

        pair_corrections[peer] = corrections
        peer_self_masks[peer] = self_shares

    return {
        "pair_corrections": pair_corrections,
        "self_masks": peer_self_masks,
    }


def build_recovery_correction(
    state_dict: Mapping[str, torch.Tensor],
    client_id: str,
    dropped_client_ids: Iterable[str],
    participants: Iterable[str],
    session_id: Optional[int],
    round_number: int,
    secret: str,
    use_self_mask: bool = True,
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """
    Build correction shares for **dropped peers only**.

    This is the privacy-preserving variant used by the two-phase protocol:
    a survivor reveals only its mask terms with clients that actually missed
    the round, never its masks with other survivors.
    """
    ordered = _ordered_participants(participants, client_id)
    dropped = sorted(dict.fromkeys(str(c) for c in dropped_client_ids))
    unknown = set(dropped) - set(ordered)
    if unknown:
        raise SecAggError(f"Dropped client(s) not in participant list: {unknown}")

    pair_corrections: dict[str, dict[str, torch.Tensor]] = {}
    peer_self_masks: dict[str, dict[str, torch.Tensor]] = {}

    for peer in dropped:
        if peer == client_id:
            # A survivor should never be asked to recover its own share.
            continue
        peer_index = ordered.index(peer)
        peer_previous = ordered[peer_index - 1]
        corrections: dict[str, torch.Tensor] = {}
        self_shares: dict[str, torch.Tensor] = {}

        for key, value in state_dict.items():
            tensor = value.detach().to("cpu")
            if not tensor.is_floating_point():
                corrections[key] = torch.zeros_like(tensor)
                self_shares[key] = torch.zeros_like(tensor)
                continue

            corrections[key] = -pairwise_mask(
                tensor, secret, session_id, round_number, client_id, peer
            )
            if use_self_mask:
                self_shares[key] = self_mask(
                    tensor, secret, session_id, round_number, peer, peer_previous
                )
            else:
                self_shares[key] = torch.zeros_like(tensor, dtype=torch.float32)

        pair_corrections[peer] = corrections
        peer_self_masks[peer] = self_shares

    return {
        "pair_corrections": pair_corrections,
        "self_masks": peer_self_masks,
    }


# ---------------------------------------------------------------------------
# Validation and recovery
# ---------------------------------------------------------------------------

def validate_state_dicts(
    state_dicts: list[Mapping[str, torch.Tensor]],
) -> None:
    """Raise ``SecAggError`` if the state dicts are shape/dtype incompatible."""
    if not state_dicts:
        raise SecAggError("No state dicts supplied")

    reference = state_dicts[0]
    ref_keys = set(reference)
    for index, candidate in enumerate(state_dicts[1:], start=1):
        keys = set(candidate)
        if keys != ref_keys:
            missing = sorted(ref_keys - keys)
            extra = sorted(keys - ref_keys)
            raise SecAggError(
                f"State dict {index} has mismatched keys "
                f"(missing={missing}, extra={extra})"
            )
        for key in reference:
            ref_val = reference[key]
            val = candidate[key]
            if ref_val.shape != val.shape:
                raise SecAggError(
                    f"State dict {index} key '{key}' shape mismatch: "
                    f"{tuple(val.shape)} != {tuple(ref_val.shape)}"
                )
            if ref_val.dtype != val.dtype:
                raise SecAggError(
                    f"State dict {index} key '{key}' dtype mismatch: "
                    f"{val.dtype} != {ref_val.dtype}"
                )


def combine_recovery_corrections(
    active_updates: list[dict],
    dropped_client_ids: Iterable[str],
) -> dict[str, torch.Tensor]:
    """
    Combine recovery shares for dropped clients from the surviving updates.

    ``active_updates`` are dicts containing ``state_dict`` (masked) and
    ``secagg`` metadata produced by :func:`build_recovery_shares`.
    """
    dropped = sorted(dict.fromkeys(str(c) for c in dropped_client_ids))
    if not dropped:
        return {}
    if len(active_updates) < 2:
        raise SecAggError(
            "Dropout recovery requires at least two surviving clients"
        )

    combined: dict[str, torch.Tensor] = {}
    for drop_id in dropped:
        for update in active_updates:
            meta = update.get("secagg")
            if not meta:
                raise SecAggError(
                    f"Client '{update.get('client_id')}' is missing SecAgg "
                    "recovery metadata"
                )
            pair = meta.get("pair_corrections", {}).get(drop_id)
            if pair is None:
                raise SecAggError(
                    f"Missing pair correction for dropped client '{drop_id}'"
                )
            for key, tensor in pair.items():
                if key not in combined:
                    combined[key] = tensor.to(torch.float32).clone()
                else:
                    combined[key] = combined[key] + tensor.to(torch.float32)

        # Every survivor can derive the dropped client's self-mask; add it once
        # from the first surviving update to avoid duplicating the correction.
        first_meta = active_updates[0].get("secagg") or {}
        self_share = first_meta.get("self_masks", {}).get(drop_id)
        if self_share is not None:
            for key, tensor in self_share.items():
                if key not in combined:
                    combined[key] = tensor.to(torch.float32).clone()
                else:
                    combined[key] = combined[key] + tensor.to(torch.float32)

    return combined
