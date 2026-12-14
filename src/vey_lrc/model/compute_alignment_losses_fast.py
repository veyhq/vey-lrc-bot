"""Optimized, loss-equivalent helpers for the alignment losses.

Fast path behind ``ModelConfig.fast_loss``: the core loss in ``network_v7``
routes soft targets and KL+EMD here when ``fast_loss=True`` (the v7 preset
default); the reference formulation runs unchanged when False. Equivalence
is pinned by ``tests/test_loss_equivalence_arch_refine.py``.

Optimizations (all semantics-preserving):

1. Single-softmax KL+EMD.  The reference loss computed, per affinity head,
   ``log_softmax`` for KL and then a *second* ``softmax`` inside
   ``_cdf_emd_loss`` for the CDF-EMD term.  :func:`kl_emd_loss` /
   :func:`weighted_kl_emd_loss` compute ``log_softmax`` once and reuse
   ``exp(log_softmax)`` (mathematically ``softmax``; identical Jacobian) as
   the predicted probabilities for the CDF, eliminating one exp evaluation,
   its reduction/division kernels and one ``[B, *, T']`` intermediate per
   head (6 heads: line/word x occ/start/end).
2. Target construction.  :func:`soft_interval_targets_fast` replaces the two
   full ``[B, W, T']`` Gaussian onset/offset maps (exp then max over units)
   with a min-distance computation: ``max_w exp(-0.5*(d_w/sigma)^2)`` equals
   ``exp(-0.5*(min_w d_w/sigma)^2)`` for ``d_w >= 0``, so the expensive exp
   runs on ``[B, T']`` only.  The outside-interval distance is computed as
   ``relu(|ft - centre| - half_span)`` instead of nested ``torch.where``
   chains that allocate a ``zeros_like`` full tensor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "FAST_LOSS_ENABLED",
    "cdf_emd_loss_fast",
    "kl_emd_loss",
    "masked_kl_loss",
    "soft_interval_targets_fast",
    "weighted_kl_emd_loss",
]

# Module-level gate, defaulting to current behaviour (see module docstring).
# Config coders: mirror as ``fast_loss: bool = False`` following the
# ``use_flow_head`` pattern; do not flip the default without equivalence tests.
FAST_LOSS_ENABLED: bool = False


def _zeros(device: torch.device) -> torch.Tensor:
    return torch.zeros((), device=device, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# KL + CDF-EMD (single softmax)
# --------------------------------------------------------------------------- #


def masked_kl_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked soft-target KL (cross-entropy), identical formula to the v5 inline code.

    ``network_v5.py`` computes ``-(target * log_softmax(logits)).sum(-1)``
    per head; this only caches ``valid_mask.float()`` / the denominator.
    """

    vf = valid_mask.float()
    denom = vf.sum().clamp(min=1.0)
    kl = -(target_probs * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
    return (kl * vf).sum() / denom


def _emd_from_probs(
    pred_probs: torch.Tensor,
    target_probs: torch.Tensor,
    vf: torch.Tensor,
    denom: torch.Tensor,
    frame_mask: torch.Tensor,
    frame_seconds: float,
) -> torch.Tensor:
    pred_cdf = torch.cumsum(pred_probs, dim=-1)
    targ_cdf = torch.cumsum(target_probs.float(), dim=-1)
    diff = (pred_cdf - targ_cdf).abs() * frame_mask.unsqueeze(1).to(torch.float32)
    emd_sec = diff.sum(dim=-1) * float(frame_seconds)
    return (emd_sec * vf).sum() / denom


def cdf_emd_loss_fast(
    pred_logits: torch.Tensor,
    target_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    frame_seconds: float,
) -> torch.Tensor:
    """Drop-in replacement for ``network._cdf_emd_loss`` (same signature/semantics).

    Standalone EMD still uses a single ``softmax`` (no log_softmax+exp pair);
    the saving vs the original is caching ``valid_mask.float()`` instead of
    recomputing it three times.  Prefer :func:`kl_emd_loss` when KL is also
    needed, which is where the dense single-softmax saving comes from.
    """

    vf = valid_mask.float()
    denom = vf.sum().clamp(min=1.0)
    pred_probs = F.softmax(pred_logits.float(), dim=-1)
    return _emd_from_probs(pred_probs, target_probs, vf, denom, frame_mask, frame_seconds)


def _kl_emd_from_log_probs(
    log_probs: torch.Tensor,
    target_probs: torch.Tensor,
    vf: torch.Tensor,
    denom: torch.Tensor,
    frame_mask: torch.Tensor,
    frame_seconds: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    kl_rows = -(target_probs * log_probs).sum(dim=-1)
    kl = (kl_rows * vf).sum() / denom
    # exp(log_softmax(x)) == softmax(x); its autograd Jacobian is the softmax
    # Jacobian, so gradients match the two-op original analytically.
    emd = _emd_from_probs(log_probs.exp(), target_probs, vf, denom, frame_mask, frame_seconds)
    return kl, emd


def kl_emd_loss(
    pred_logits: torch.Tensor,
    target_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    frame_seconds: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(masked KL, CDF-EMD)`` sharing ONE ``log_softmax`` evaluation.

    Replaces the v3/v5 pattern of KL via ``log_softmax`` plus EMD via a
    separate ``softmax`` inside ``_cdf_emd_loss`` — one exp pass and one
    ``[B, *, T']`` intermediate saved per affinity head.
    """

    vf = valid_mask.float()
    denom = vf.sum().clamp(min=1.0)
    log_probs = F.log_softmax(pred_logits.float(), dim=-1)
    return _kl_emd_from_log_probs(log_probs, target_probs, vf, denom, frame_mask, frame_seconds)


def weighted_kl_emd_loss(
    logits_seq: Sequence[torch.Tensor],
    targets_seq: Sequence[torch.Tensor],
    weights: Sequence[float],
    valid_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    frame_seconds: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted sum of per-head KL and EMD, e.g. the v5 line/word blocks.

    v5 wiring example (line stage)::

        line_kl_loss, line_emd_loss = weighted_kl_emd_loss(
            [out["line_frame_logits"], out["line_start_logits"], out["line_end_logits"]],
            [l_target, l_s_target, l_e_target],
            (0.4, 0.3, 0.3), line_valid, frame_mask, frame_sec,
        )

    Word stage weights are ``(0.3, 0.35, 0.35)``.  Accumulation order matches
    the original left-to-right weighted sums.
    """

    if len(logits_seq) != len(targets_seq) or len(logits_seq) != len(weights):
        raise ValueError("logits_seq, targets_seq and weights must have equal length")
    if len(logits_seq) == 0:
        raise ValueError("weighted_kl_emd_loss needs at least one head")

    vf = valid_mask.float()
    denom = vf.sum().clamp(min=1.0)
    kl_total: torch.Tensor | None = None
    emd_total: torch.Tensor | None = None
    for logits, target, weight in zip(logits_seq, targets_seq, weights, strict=True):
        log_probs = F.log_softmax(logits.float(), dim=-1)
        kl, emd = _kl_emd_from_log_probs(
            log_probs, target, vf, denom, frame_mask, frame_seconds
        )
        w = float(weight)
        kl_total = w * kl if kl_total is None else kl_total + w * kl
        emd_total = w * emd if emd_total is None else emd_total + w * emd
    assert kl_total is not None and emd_total is not None  # len >= 1 checked above
    return kl_total, emd_total


# --------------------------------------------------------------------------- #
# Soft interval targets (min-distance onset/offset)
# --------------------------------------------------------------------------- #


def soft_interval_targets_fast(
    starts: torch.Tensor,
    ends: torch.Tensor,
    has_timing: torch.Tensor,
    frame_times: torch.Tensor,
    frame_mask: torch.Tensor,
    *,
    sigma_sec: float | torch.Tensor = 0.04,
    label_smoothing: float = 0.015,
    use_min_dist_onset: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in replacement for ``network._soft_interval_targets``.

    Body target math is unchanged (Gaussian outside, raised-cosine taper
    inside, same normalization/label smoothing).  Two provably-equivalent
    restructuring choices, both gated by ``use_min_dist_onset`` together so
    ``use_min_dist_onset=False`` reproduces the original formulation
    (up to the distance rewrite, which is exact in real arithmetic):

    * outside distance ``relu(|ft - centre| - half_span)`` instead of nested
      ``where`` + ``zeros_like`` temporaries;
    * onset/offset maps via ``amin`` of per-unit distances instead of
      exp-then-max over the full ``[B, *, T']`` cube (exp evaluated on
      ``[B, T']`` only).  Falls back to the original exp-then-max when
      ``has_timing`` is not bool (fractional weights would change meaning).

    ``sigma_sec`` may be a scalar (legacy fixed width; this path is
    bit-identical to the pre-adaptive-sigma implementation) or a per-unit
    tensor shaped like ``starts`` (adaptive sigma, tiny5m-v2).  With a
    tensor sigma the min-distance identity still holds on the
    *sigma-normalised* distance: ``max_w exp(-0.5*(d_w/sigma_w)^2) ==
    exp(-0.5*(min_w d_w/sigma_w)^2)`` for ``d_w >= 0``, so the onset/offset
    ``amin`` runs over ``d_w / sigma_w`` rather than raw ``d_w``.  Callers
    that need the literal exp-then-max form can pass
    ``use_min_dist_onset=False``; the two agree to float tolerance.
    """

    t_len = frame_times.shape[0]
    ft = frame_times.view(1, 1, t_len)
    s = starts.unsqueeze(-1)
    e = ends.unsqueeze(-1).clamp(min=s + 0.02)

    if torch.is_tensor(sigma_sec):
        if sigma_sec.shape != starts.shape:
            raise ValueError(
                "soft_interval_targets_fast: tensor sigma_sec must match starts shape, "
                f"got {tuple(sigma_sec.shape)} vs {tuple(starts.shape)}"
            )
        sig: float | torch.Tensor = (
            sigma_sec.to(device=starts.device, dtype=ft.dtype).clamp(min=1e-3).unsqueeze(-1)
        )
    else:
        sig = float(sigma_sec)

    centre = (s + e) * 0.5
    half_span = (e - s) * 0.5
    dist = (torch.abs(ft - centre) - half_span).clamp(min=0.0)
    soft = torch.exp(-0.5 * (dist / sig) ** 2)

    span = (e - s).clamp(min=0.04)
    rel = ((ft - s) / span).clamp(0.0, 1.0)
    interior_taper = 0.75 + 0.25 * torch.sin(math.pi * rel)
    inside = (ft >= s) & (ft <= e)
    soft = torch.where(inside, interior_taper, soft)

    f_valid = frame_mask.unsqueeze(1).to(soft.dtype)
    soft = soft * f_valid * has_timing.unsqueeze(-1).to(soft.dtype)
    targets = soft / soft.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    if label_smoothing > 0.0:
        n_valid_frames = (
            frame_mask.sum(dim=-1, keepdim=True).unsqueeze(1).clamp(min=1.0).to(targets.dtype)
        )
        uni = f_valid / n_valid_frames
        targets = (1.0 - label_smoothing) * targets + label_smoothing * uni * has_timing.unsqueeze(
            -1
        ).to(targets.dtype)

    if use_min_dist_onset and has_timing.dtype == torch.bool:
        # max_w exp(-0.5*(d_w/sigma)^2) == exp(-0.5*(min_w d_w/sigma)^2) for
        # d_w = |ft - point_w| >= 0.  Untimed units get d = +inf, whose exp is
        # exactly 0, matching the original multiply-by-has_timing result.
        # Tensor sigma: the identity applies to d_w/sigma_w (see docstring);
        # ``sig`` is then [B, U, 1] and broadcasts over frames.  The scalar
        # branch below is the original expression, unchanged.
        timed = has_timing.unsqueeze(-1)
        if torch.is_tensor(sig):
            d_on = (torch.abs(ft - s) / sig).masked_fill(~timed, float("inf"))
            onset_target = torch.exp(-0.5 * d_on.amin(dim=1) ** 2)
            d_off = (torch.abs(ft - e) / sig).masked_fill(~timed, float("inf"))
            offset_target = torch.exp(-0.5 * d_off.amin(dim=1) ** 2)
        else:
            d_on = torch.abs(ft - s).masked_fill(~timed, float("inf"))
            onset_target = torch.exp(-0.5 * (d_on.amin(dim=1) / sig) ** 2)
            d_off = torch.abs(ft - e).masked_fill(~timed, float("inf"))
            offset_target = torch.exp(-0.5 * (d_off.amin(dim=1) / sig) ** 2)
        onset_target = onset_target * frame_mask.to(ft.dtype)
        offset_target = offset_target * frame_mask.to(ft.dtype)
    else:
        onset_map = torch.exp(-0.5 * ((ft - s) / sig) ** 2) * has_timing.unsqueeze(-1).to(
            ft.dtype
        )
        offset_map = torch.exp(-0.5 * ((ft - e) / sig) ** 2) * has_timing.unsqueeze(-1).to(
            ft.dtype
        )
        onset_target = onset_map.max(dim=1).values * frame_mask.to(ft.dtype)
        offset_target = offset_map.max(dim=1).values * frame_mask.to(ft.dtype)
    return targets, onset_target.clamp(0.0, 1.0), offset_target.clamp(0.0, 1.0)
