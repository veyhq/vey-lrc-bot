"""Shared primitives for the v7 aligner: config, norms, attention, loss helpers.

The model itself lives in ``network_v7``; this module only holds the pieces it
imports (``ModelConfig``, ``RMSNorm``, ``MultiHeadAttention``, ``SwiGLUFFN``,
``grad_checkpoint`` and the interval/EMD/monotonic/focal loss helpers).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .tokenizer import NUM_LANGUAGES, NUM_SCRIPTS, VOCAB_SIZE

__all__ = [
    "FRAME_SECONDS",
    "ModelConfig",
    "MultiHeadAttention",
    "RMSNorm",
    "SwiGLUFFN",
    "VeyLrcAligner",
    "compute_alignment_losses",
    "grad_checkpoint",
]

FRAME_SECONDS = 0.01  # 16 kHz / hop 160 = 100 Hz; the encoder runs at 100 Hz end to end


def _group_norm_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


@dataclass
class ModelConfig:
    """Hyperparameters for :class:`VeyLrcAligner` (the v7 architecture)."""

    n_mels: int = 80
    d_model: int = 256
    n_heads: int = 4
    conformer_layers: int = 6
    conformer_kernel: int = 15
    byte_layers: int = 2
    text_layers: int = 2
    line_layers: int = 2
    word_cross_layers: int = 2
    dropout: float = 0.1
    max_word_bytes: int = 32
    vocab_size: int = VOCAB_SIZE
    num_scripts: int = NUM_SCRIPTS
    num_languages: int = NUM_LANGUAGES
    frame_seconds: float = FRAME_SECONDS
    # Frame-center convention (Phase-2 gate): frame i covers samples
    # [i*hop, i*hop+n_fft); its Hann center is at (i + frame_center_offset)
    # frame units. 0.5 = legacy assumption; 1.25 = true center for
    # n_fft=400/hop=160 (impulse-verified). Serialized into checkpoints.
    frame_center_offset: float = 0.5

    use_qk_norm: bool = True
    # Reduced audio self-attention: subsample conformer keys/values by this
    # stride (queries stay at full 100 Hz resolution). 1 = full attention.
    audio_kv_stride: int = 1
    gradient_checkpointing: bool = False
    use_spec_augment: bool = True

    # Weight-shared audio loop chunk: 0 = distinct blocks; >0 must divide
    # conformer_layers and be smaller than it (chunk repeated layers/chunk
    # times with a zero-initialized per-repeat embedding).
    loop_chunk_layers: int = 0
    use_loop_repeat_embedding: bool = True

    # Compute-saving refinements.
    affinity_shared_proj: bool = False
    pack_sequences_by_length: bool = False
    # Single-softmax KL+EMD fast loss path (verified loss-equivalent by tests).
    fast_loss: bool = False

    # 100 Hz local boundary decoder (stage 3).
    v7_boundary_hidden: int = 96
    v7_patch_radius_ms: float = 160.0
    v7_boundary_frame_weight: float = 0.35
    v7_boundary_patch_weight: float = 0.5
    v7_coarse_span_weight: float = 0.25
    v7_patch_sigma_frames: float = 1.5
    # Retrain bundle (parliament Phase-1), all opt-in per-field:
    # per-track normalization stats supplied by caller (mel_mean/mel_std
    # tensors) instead of per-sequence z-norm; RMS channel stays absolute.
    use_track_norm: bool = False
    # Boundary signal = concat[contextual, full-stem] instead of 0.5*average.
    concat_full_stem: bool = False
    # Text features: syllable-count embedding in ctx_hint; [first,mean,last]
    # line pooling; minimal segment (first/last-in-line) embeddings.
    use_syllable_feature: bool = False
    use_line_concat_pool: bool = False
    use_segment_features: bool = False
    # Loss bundle.
    v7_scale_with_stage1: bool = False
    v7_frame_bce_positive_norm: bool = False
    v7_final_span_weight: float = 0.0
    v7_syllable_aux_weight: float = 0.0
    # Patch fixes.
    v7_patch_floor_index: bool = False
    v7_patch_p2_expectation: bool = False
    v7_patch_separate_heads: bool = False
    v7_patch_conf_features: bool = False
    v7_patch_center_jitter_ms: float = 0.0
    v7_line_delta_max_s: float = 0.25
    v7_word_delta_max_s: float = 0.20

    # Inference-only options.
    ensemble_inference: bool = True
    inference_refine_iters: int = 0
    monotonic_decode: bool = False
    span_competition_mode: str = "off"
    # Decode-package opt-ins (decoder flags; presets enable them).
    decode_use_v7_frame_onset: bool = False
    decode_soft_blend: bool = False
    decode_adaptive_dp_pad: bool = False
    ensemble_tempo_tta: bool = False
    # Per-boundary Gaussian point-target widths in the loss.
    # Modes: "fixed", "duration".
    adaptive_sigma: bool = False
    adaptive_sigma_mode: str = "fixed"

    def __post_init__(self) -> None:
        if int(self.audio_kv_stride) < 1:
            raise ValueError("audio_kv_stride must be >= 1")
        _chunk = int(self.loop_chunk_layers)
        if _chunk != 0 and not (0 < _chunk < int(self.conformer_layers) and int(self.conformer_layers) % _chunk == 0):
            raise ValueError(
                "loop_chunk_layers must be 0 (off) or a proper divisor smaller "
                f"than conformer_layers, got {_chunk} for "
                f"conformer_layers={self.conformer_layers!r}"
            )
        if str(self.adaptive_sigma_mode) not in ("fixed", "duration"):
            raise ValueError(
                f"adaptive_sigma_mode must be 'fixed' or 'duration', got {self.adaptive_sigma_mode!r}"
            )
        if str(self.span_competition_mode) not in ("off", "midpoint", "confidence_duration"):
            raise ValueError(
                "span_competition_mode must be 'off', 'midpoint' or "
                f"'confidence_duration', got {self.span_competition_mode!r}"
            )
        if int(self.v7_boundary_hidden) <= 0:
            raise ValueError("v7_boundary_hidden must be > 0")
        if float(self.v7_patch_radius_ms) <= 0.0:
            raise ValueError("v7_patch_radius_ms must be > 0")
        if float(self.v7_patch_sigma_frames) <= 0.0:
            raise ValueError("v7_patch_sigma_frames must be > 0")
        if not (0.0 <= float(getattr(self, "frame_center_offset", 0.5)) <= 2.0):
            raise ValueError("frame_center_offset must be in [0, 2]")
        if float(getattr(self, "v7_patch_center_jitter_ms", 0.0)) < 0.0:
            raise ValueError("v7_patch_center_jitter_ms must be >= 0")
        if float(getattr(self, "v7_final_span_weight", 0.0)) < 0.0:
            raise ValueError("v7_final_span_weight must be >= 0")
        if float(getattr(self, "v7_syllable_aux_weight", 0.0)) < 0.0:
            raise ValueError("v7_syllable_aux_weight must be >= 0")
        for _w in (
            "v7_boundary_frame_weight",
            "v7_boundary_patch_weight",
            "v7_coarse_span_weight",
        ):
            if float(getattr(self, _w)) < 0.0:
                raise ValueError(f"{_w} must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, legacy_default: bool = False) -> ModelConfig:
        d = dict(data or {})
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)


# Normalization, Positional encoding (RoPE), Attention, SwiGLU & Sparse MoE
# --------------------------------------------------------------------------- #


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (lightweight, fp16/bf16 safe)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused RMSNorm: same math/weights as the manual fp32 upcast path,
        # without materializing full-tensor .float() copies on every block.
        rms_norm = getattr(F, "rms_norm", None)
        if rms_norm is not None:
            out = rms_norm(x, (x.shape[-1],), weight=self.weight, eps=self.eps)
            return out.to(x.dtype) if out.dtype != x.dtype else out
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


_ROPE_CACHE: dict[tuple[int, int, str, int, torch.dtype, float], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_rope_cos_sin(
    t_len: int,
    d_head: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = d_head // 2
    dev_idx = -1 if device.index is None else int(device.index)
    key = (t_len, d_head, device.type, dev_idx, dtype, base)
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    pos = torch.arange(t_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().to(dtype).unsqueeze(0).unsqueeze(0)
    sin = angles.sin().to(dtype).unsqueeze(0).unsqueeze(0)
    if len(_ROPE_CACHE) >= 256:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply Rotary Positional Embedding to ``x`` of shape ``[B, H, T, Dh]``."""

    _b, _h, t_len, d_head = x.shape
    half = d_head // 2
    if half == 0:
        return x
    cos, sin = _get_rope_cos_sin(t_len, d_head, x.device, x.dtype, base=base)

    x1 = x[..., :half]
    x2 = x[..., half : half * 2]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if d_head > half * 2:
        rot = torch.cat([rot, x[..., half * 2 :]], dim=-1)
    return rot


class MultiHeadAttention(nn.Module):
    """Memory-efficient SDPA/FlashAttention with optional RoPE, QK-Norm & logit bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        *,
        use_rope: bool = True,
        qk_norm: bool = False,
        kv_stride: int = 1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_rope = use_rope
        self.qk_norm = qk_norm
        self.dropout_p = float(dropout)
        # Reduced attention: attend over every kv_stride-th key/value (queries
        # keep full resolution; RoPE positions are applied before subsampling,
        # so kept keys retain their true positions).
        self.kv_stride = max(1, int(kv_stride))

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Compute SDPA output without materializing large O(T^2) attention matrices."""

        bsz, tq, _ = q_in.shape
        tk = k_in.shape[1]

        q = self.q_proj(q_in).view(bsz, tq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(k_in).view(bsz, tk, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(v_in).view(bsz, tk, self.n_heads, self.d_head).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope:
            q = _apply_rope(q)
            k = _apply_rope(k)

        if self.kv_stride > 1 and tk > self.kv_stride:
            k = k[:, :, :: self.kv_stride]
            v = v[:, :, :: self.kv_stride]
            if key_padding_mask is not None:
                key_padding_mask = key_padding_mask[:, :: self.kv_stride]
            tk = k.shape[2]

        sdpa_mask: torch.Tensor | None = None
        if attn_bias is not None:
            bias = (attn_bias.unsqueeze(1) if attn_bias.dim() == 3 else attn_bias).contiguous()
            sdpa_mask = bias.to(q.dtype)
            if key_padding_mask is not None:
                valid = key_padding_mask.contiguous().unsqueeze(1).unsqueeze(2)
                sdpa_mask = sdpa_mask.masked_fill(~valid, torch.finfo(sdpa_mask.dtype).min / 2)
        elif key_padding_mask is not None:
            # Bool mask: True = keep, False = masked out (must be contiguous for mem_efficient SDPA).
            sdpa_mask = key_padding_mask.contiguous().unsqueeze(1).unsqueeze(2)

        drop_p = self.dropout_p if self.training else 0.0
        if q.is_cuda:
            # Flash-first backend priority (falls back to mem-efficient/math
            # per-op when masks/dropout make flash ineligible).
            _attn = torch.nn.attention
            with _attn.sdpa_kernel(
                [_attn.SDPBackend.FLASH_ATTENTION, _attn.SDPBackend.EFFICIENT_ATTENTION, _attn.SDPBackend.MATH]
            ):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(bsz, tq, self.d_model)
        return self.out_proj(out), None


class SwiGLUFFN(nn.Module):
    """Gated Linear Unit feed-forward block with SiLU activation (SwiGLU)."""

    def __init__(self, d_model: int, hidden_dim: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim is None:
            raw = int(d_model * 8 / 3)
            hidden_dim = max(d_model * 2, ((raw + 31) // 32) * 32)
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.drop(self.w_down(self.drop(h)))




def _soft_interval_targets(
    starts: torch.Tensor,
    ends: torch.Tensor,
    has_timing: torch.Tensor,
    frame_times: torch.Tensor,
    frame_mask: torch.Tensor,
    *,
    sigma_sec: float = 0.04,
    label_smoothing: float = 0.015,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Gaussian-smoothed frame probability targets & onset/offset heatmaps."""

    t_len = frame_times.shape[0]
    ft = frame_times.view(1, 1, t_len)
    s = starts.unsqueeze(-1)
    e = ends.unsqueeze(-1).clamp(min=s + 0.02)

    inside = (ft >= s) & (ft <= e)
    dist = torch.where(ft < s, s - ft, torch.where(ft > e, ft - e, torch.zeros_like(ft)))
    soft = torch.exp(-0.5 * (dist / sigma_sec) ** 2)

    # Smooth raised-cosine interior weighting so vowel peak center carries steady mass
    # while transitions at boundaries stay smooth and differentiable.
    span = (e - s).clamp(min=0.04)
    rel = ((ft - s) / span).clamp(0.0, 1.0)
    interior_taper = 0.75 + 0.25 * torch.sin(math.pi * rel)
    soft = torch.where(inside, interior_taper, soft)

    f_valid = frame_mask.unsqueeze(1).to(soft.dtype)
    soft = soft * f_valid * has_timing.unsqueeze(-1).to(soft.dtype)
    targets = soft / soft.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    if label_smoothing > 0.0:
        n_valid_frames = frame_mask.sum(dim=-1, keepdim=True).unsqueeze(1).clamp(min=1.0).to(targets.dtype)
        uni = f_valid / n_valid_frames
        targets = (1.0 - label_smoothing) * targets + label_smoothing * uni * has_timing.unsqueeze(-1).to(targets.dtype)

    # Onset & offset Gaussian heatmaps [B, T]
    onset_map = torch.exp(-0.5 * ((ft - s) / sigma_sec) ** 2) * has_timing.unsqueeze(-1).to(ft.dtype)
    offset_map = torch.exp(-0.5 * ((ft - e) / sigma_sec) ** 2) * has_timing.unsqueeze(-1).to(ft.dtype)
    onset_target = onset_map.max(dim=1).values * frame_mask.to(ft.dtype)
    offset_target = offset_map.max(dim=1).values * frame_mask.to(ft.dtype)
    return targets, onset_target.clamp(0.0, 1.0), offset_target.clamp(0.0, 1.0)


def _cdf_emd_loss(
    pred_logits: torch.Tensor,
    target_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    frame_seconds: float,
) -> torch.Tensor:
    """1D Wasserstein-1 (Earth Mover's Distance) loss over cumulative temporal distributions.

    Unlike pointwise KL divergence, EMD provides smooth constant-slope gradients
    proportional to temporal distance in seconds even when predicted and gold
    distributions have zero overlap.
    """

    pred_probs = F.softmax(pred_logits.float(), dim=-1)
    pred_cdf = torch.cumsum(pred_probs, dim=-1)
    targ_cdf = torch.cumsum(target_probs.float(), dim=-1)
    diff = (pred_cdf - targ_cdf).abs() * frame_mask.unsqueeze(1).to(torch.float32)
    emd_sec = diff.sum(dim=-1) * float(frame_seconds)
    return (emd_sec * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1.0)


def _monotonic_order_loss(
    pred_start: torch.Tensor,
    pred_end: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    overlap_tol: float = 0.04,
    min_dur: float = 0.02,
) -> torch.Tensor:
    """Enforce chronological non-crossing & non-collapse constraints across units."""

    collapse = F.relu(pred_start - pred_end + min_dur)
    collapse_loss = (collapse * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1.0)

    if pred_start.shape[1] < 2:
        return collapse_loss

    pair_valid = valid_mask[:, :-1] & valid_mask[:, 1:]
    if not pair_valid.any():
        return collapse_loss

    start_order = F.relu(pred_start[:, :-1] - pred_start[:, 1:] + 0.01)
    end_overlap = F.relu(pred_end[:, :-1] - pred_start[:, 1:] - overlap_tol)
    order_loss = ((start_order + end_overlap) * pair_valid.float()).sum() / pair_valid.float().sum().clamp(min=1.0)
    return collapse_loss + order_loss


def _focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 2.0,
    pos_weight: float = 3.0,
) -> torch.Tensor:
    """Focal binary cross-entropy boosting sparse vocal onset/offset peaks."""

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = (1.0 - (targets - probs).abs()).clamp(min=1e-4, max=1.0)
    focal_weight = (1.0 - pt) ** gamma
    alpha = 1.0 + (pos_weight - 1.0) * targets.clamp(0.0, 1.0)
    return (alpha * focal_weight * bce).mean()


def compute_alignment_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Dispatch to the (only) alignment loss implementation."""

    from .network_v7 import compute_alignment_losses_v7

    return compute_alignment_losses_v7(out, batch, **kwargs)


class VeyLrcAligner(nn.Module):
    """Factory shim: the v7 aligner is the only architecture."""

    def __new__(cls, cfg: ModelConfig | None = None) -> VeyLrcAligner:
        from .network_v7 import VeyLrcAlignerV7

        return VeyLrcAlignerV7(cfg)  # type: ignore[return-value]
