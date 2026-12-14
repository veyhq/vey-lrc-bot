"""v7 architecture: independent windows + 100 Hz local boundary decoding.

The only model architecture in the tree (legacy v3/v4/v5/v6 removed). It keeps
the line/word/presence alignment core (Stage 1 line sync, Stage 2 word sync)
and decodes word boundaries on the 100 Hz stem grid with a shared dilated
Conv1d trunk plus a per-word patch decoder over +/-patch_radius around the
Stage-2 coarse estimate. Windows are independent: no carried window state, no
step conditioning, no flow/denoise/syllable/SNR/bg/duration heads, and no
iterative 5-point refiner loop.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compute_alignment_losses_fast import (
    soft_interval_targets_fast,
    weighted_kl_emd_loss,
)
from .network import (
    FRAME_SECONDS,
    ModelConfig,
    MultiHeadAttention,
    RMSNorm,
    SwiGLUFFN,
    _cdf_emd_loss,
    _focal_bce_with_logits,
    _monotonic_order_loss,
    _soft_interval_targets,
    grad_checkpoint,
)
from .tokenizer import NUM_AGENTS


class ChannelRMSNorm(nn.Module):
    """Channel-only RMSNorm for ``[B, C, T]`` tensors (padding-length invariant)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def _sharpened_expectation(probs: torch.Tensor, frame_times: torch.Tensor) -> torch.Tensor:
    """Temperature-0.5 expectation: ``probs^2`` renormalized, then ``sum(p * t)``.

    Squaring concentrates mass near the distribution peak (differentiable
    soft-argmax) instead of averaging over competing modes, which is what
    biases coarse span centers in plain softmax expectation.
    """

    p = probs * probs
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.matmul(p, frame_times)


def _sample_1d_linear(feats: torch.Tensor, time_sec: torch.Tensor, frame_seconds: float,
                      center_offset: float = 0.5) -> torch.Tensor:
    """Differentiable 1D linear interpolation of ``feats [B, T, C]`` at ``time_sec [B, U]``."""

    bsz, t_frames, c_dim = feats.shape
    if t_frames <= 1:
        return feats[:, :1, :].expand(bsz, time_sec.shape[1], c_dim)
    pos = (time_sec.float() / float(frame_seconds) - float(center_offset)).clamp(0.0, float(t_frames - 1))
    idx0 = pos.floor().long().clamp(0, t_frames - 1)
    idx1 = (idx0 + 1).clamp(0, t_frames - 1)
    frac = (pos - idx0.float()).unsqueeze(-1).to(feats.dtype)
    v0 = feats.gather(1, idx0.unsqueeze(-1).expand(-1, -1, c_dim))
    v1 = feats.gather(1, idx1.unsqueeze(-1).expand(-1, -1, c_dim))
    return v0 * (1.0 - frac) + v1 * frac


def _gaussian_point_targets(
    times: torch.Tensor,
    has_timing: torch.Tensor,
    frame_times: torch.Tensor,
    frame_mask: torch.Tensor,
    *,
    sigma_sec: float | torch.Tensor,
) -> torch.Tensor:
    """Sharp unimodal Gaussian target distribution over valid frames (no uniform floor).

    ``sigma_sec`` may be a scalar (legacy fixed width, unchanged behaviour) or
    a per-unit tensor shaped like ``times`` (adaptive sigma, tiny5m-v2).
    """

    ft = frame_times.view(1, 1, -1)
    t_clamped = times.clamp(min=0.0).unsqueeze(-1)
    dist = ft - t_clamped
    if torch.is_tensor(sigma_sec):
        sig = sigma_sec.to(device=dist.device, dtype=dist.dtype).unsqueeze(-1).clamp(min=1e-3)
    else:
        sig = float(sigma_sec)
    probs = torch.exp(-0.5 * (dist / sig) ** 2)
    valid = frame_mask.unsqueeze(1).to(probs.dtype) * has_timing.unsqueeze(-1).to(probs.dtype)
    probs = probs * valid
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)


def adaptive_word_point_sigmas(
    batch: dict[str, torch.Tensor],
    *,
    mode: str = "duration",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-word Gaussian point-target sigmas (seconds) for start/end boundaries.

    Base width scales with gold word duration (``clamp(0.10*dur, 0.015, 0.05)``,
    which equals the legacy 0.025 s at a 0.25 s word). Returns
    ``(start_sigma, end_sigma)`` shaped ``[B, W]``. Detached (target
    construction only, no gradient path). ``mode`` is accepted for call
    compatibility; only duration scaling remains.
    """

    start = batch["word_start"].detach().float()
    end = batch["word_end"].detach().float()
    dur = (end - start).clamp(min=0.02, max=8.0)
    base = (0.10 * dur).clamp(min=0.015, max=0.05)
    s_sig = base.clone()
    e_sig = base.clone()
    return s_sig, e_sig


def enforce_monotonic_word_spans(
    start: torch.Tensor,
    end: torch.Tensor,
    valid: torch.Tensor,
    is_bg: torch.Tensor,
    *,
    max_dur: float | torch.Tensor,
    min_dur: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inference-only per-stream (lead/backing) non-crossing span clamp.

    ``start``/``end``/``valid``/``is_bg`` are ``[B, W]``. Words are visited in
    order; each valid word is shifted right (preserving duration where the
    window allows) so its start is >= the previous end *of its own stream*
    (lead and backing cursors are independent, so simultaneous lead/backing
    activity is preserved). Guarantees ``start_i >= prev_end`` within each
    stream and ``0 <= start <= end <= max_dur`` for valid words. Invalid
    words are returned zeroed. Non-differentiable by design (decode-time).
    """

    if start.ndim != 2 or end.shape != start.shape or valid.shape != start.shape or is_bg.shape != start.shape:
        raise ValueError("enforce_monotonic_word_spans expects matching [B, W] tensors")
    bsz, n_words = start.shape
    if torch.is_tensor(max_dur):
        md = max_dur.reshape(-1).to(device=start.device, dtype=torch.float32)
        if md.shape[0] != bsz:
            raise ValueError("enforce_monotonic_word_spans max_dur must be scalar or shape [B]")
    else:
        md = torch.full((bsz,), float(max_dur), device=start.device, dtype=torch.float32)
    max_s = (md - float(min_dur)).clamp(min=0.0)
    out_s = start.new_zeros(start.shape)
    out_e = end.new_zeros(end.shape)
    cursor_lead = start.new_zeros(bsz)
    cursor_bg = start.new_zeros(bsz)
    for i in range(n_words):
        v = valid[:, i].bool()
        s = torch.minimum(start[:, i].float().clamp(min=0.0), max_s)
        e = end[:, i].float().clamp(min=0.0)
        e = torch.minimum(e, md)
        e = torch.maximum(e, torch.minimum(s + float(min_dur), md))
        cursor = torch.where(is_bg[:, i].bool(), cursor_bg, cursor_lead)
        shift_right = (cursor - s).clamp(min=0.0)
        s2 = s + shift_right
        e2 = e + shift_right
        overflow = (e2 - md).clamp(min=0.0)
        room_left = (e2 - float(min_dur) - cursor).clamp(min=0.0)
        shift_left = torch.minimum(overflow, room_left)
        s2 = s2 - shift_left
        e2 = e2 - shift_left
        s2 = torch.minimum(torch.maximum(s2, cursor), md)
        e2 = torch.maximum(torch.minimum(e2, md), torch.minimum(s2 + float(min_dur), md))
        e2 = torch.maximum(e2, s2)
        s2 = torch.where(v, s2, torch.zeros_like(s2))
        e2 = torch.where(v, e2, torch.zeros_like(e2))
        out_s[:, i] = s2
        out_e[:, i] = e2
        cursor_lead = torch.where(v & ~is_bg[:, i].bool(), e2, cursor_lead)
        cursor_bg = torch.where(v & is_bg[:, i].bool(), e2, cursor_bg)
    return out_s, out_e


class ConformerConvModule(nn.Module):
    """Depthwise separable Conformer conv with channel-only RMSNorm & SE."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.ch_norm = ChannelRMSNorm(d_model)
        se_dim = max(8, d_model // 4)
        self.se_fc1 = nn.Linear(d_model, se_dim)
        self.se_fc2 = nn.Linear(se_dim, d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        z = self.norm(x).transpose(1, 2)
        z = F.glu(self.pw1(z), dim=1)
        if mask is not None:
            z = z * mask.unsqueeze(1).to(z.dtype)
        z = self.dw(z)
        z = F.silu(self.ch_norm(z))
        if mask is not None:
            m = mask.unsqueeze(1).to(z.dtype)
            pooled = (z * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        else:
            pooled = z.mean(dim=-1)
        scale = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(pooled)))).unsqueeze(-1)
        z = z * scale.to(z.dtype)
        z = self.drop(self.pw2(z)).transpose(1, 2)
        if mask is not None:
            z = z * mask.unsqueeze(-1).to(z.dtype)
        return x + z


class TextLayer(nn.Module):
    """Dense RMSNorm + SwiGLU Transformer layer for text/subword encoders."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        *,
        use_rope: bool = True,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(
            d_model, n_heads, dropout=dropout, use_rope=use_rope, qk_norm=use_qk_norm
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ff = SwiGLUFFN(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=mask)
        x = x + self.drop1(a)
        x = x + self.ff(self.norm2(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class GatedCrossBlock(nn.Module):
    """Dense RMSNorm + QK-Norm Cross-Attention with gated residual & SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        *,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(
            d_model, n_heads, dropout=dropout, use_rope=False, qk_norm=use_qk_norm
        )
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        nn.init.constant_(self.gate_proj.bias, -0.5)
        self.attn_scale = nn.Parameter(torch.full((d_model,), 0.25))
        self.drop = nn.Dropout(dropout)
        self.ff_norm = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout)
        self.ff_scale = nn.Parameter(torch.full((d_model,), 0.25))

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        *,
        q_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out, _ = self.cross_attn(
            self.q_norm(x),
            self.kv_norm(kv),
            kv,
            key_padding_mask=kv_mask,
            attn_bias=attn_bias,
        )
        gate = torch.sigmoid(self.gate_proj(torch.cat([x, attn_out], dim=-1)))
        h = x + self.attn_scale.to(x.dtype) * self.drop(gate * attn_out)
        y = h + self.ff_scale.to(h.dtype) * self.ffn(self.ff_norm(h))
        if q_mask is not None:
            y = y * q_mask.unsqueeze(-1).to(y.dtype)
        return y


class MultilingualTextEncoder(nn.Module):
    """Packed active-word UTF-8 + Agent hierarchical text encoder."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.byte_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.byte_pos_emb = nn.Embedding(cfg.max_word_bytes, d)
        self.script_emb = nn.Embedding(cfg.num_scripts, d)
        self.lang_emb = nn.Embedding(cfg.num_languages, d)
        self.agent_emb = nn.Embedding(NUM_AGENTS, d)
        # Parliament Phase-1 text features (opt-in, constructed only when the
        # owning flag is on so checkpoint configs drive topology):
        # syllable-count embedding (0..16; row 0 = unknown), segment flags.
        self.use_syllable_feature = bool(getattr(cfg, "use_syllable_feature", False))
        self.use_segment_features = bool(getattr(cfg, "use_segment_features", False))
        self.use_line_concat_pool = bool(getattr(cfg, "use_line_concat_pool", False))
        self.syllable_emb = nn.Embedding(17, d) if self.use_syllable_feature else None
        self.segment_emb = nn.Embedding(4, d) if self.use_segment_features else None
        self.line_concat_proj = nn.Linear(d * 3 + 1, d) if self.use_line_concat_pool else None

        self.byte_layers = nn.ModuleList(
            [
                TextLayer(
                    d, cfg.n_heads, cfg.dropout, use_rope=False, use_qk_norm=cfg.use_qk_norm
                )
                for _ in range(cfg.byte_layers)
            ]
        )
        self.byte_pool_attn = nn.Linear(d, 1)

        self.word_in_proj = nn.Linear(d * 2, d)


        self.word_layers = nn.ModuleList(
            [
                TextLayer(
                    d, cfg.n_heads, cfg.dropout, use_rope=True, use_qk_norm=cfg.use_qk_norm
                )
                for _ in range(cfg.text_layers)
            ]
        )
        self.line_layers = nn.ModuleList(
            [
                TextLayer(
                    d, cfg.n_heads, cfg.dropout, use_rope=True, use_qk_norm=cfg.use_qk_norm
                )
                for _ in range(cfg.line_layers)
            ]
        )

    def _encode_packed_seq(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        active_idx: torch.Tensor,
        tok_emb: nn.Embedding,
        pos_emb: nn.Embedding,
        layers: nn.ModuleList,
        pool_attn: nn.Linear,
    ) -> torch.Tensor:
        bsz, max_w, seq_len = tokens.shape
        d = tok_emb.embedding_dim
        out_flat = torch.zeros(bsz * max_w, d, device=tokens.device, dtype=tok_emb.weight.dtype)
        if active_idx.numel() == 0:
            return out_flat.view(bsz, max_w, d)

        act_tok = tokens.reshape(bsz * max_w, seq_len)[active_idx]
        act_mask = mask.reshape(bsz * max_w, seq_len)[active_idx]

        if bool(getattr(self.cfg, "pack_sequences_by_length", False)):
            # Opt-in: run each length bucket at its bucket width instead of
            # the padded max width. Padded positions are key-masked in every
            # layer and excluded from pooling, so (eval) results match the
            # full-width path; training dropout draws differ per bucket.
            lens = act_mask.to(torch.int32).sum(dim=-1)
            edges = [w for w in (1, 3, 5, 8, 12, 16, 24) if w < seq_len] + [seq_len]
            prev = -1  # include empty (len 0) rows in the first bucket
            for width in edges:
                rows = torch.nonzero((lens > prev) & (lens <= width), as_tuple=True)[0]
                prev = width
                if rows.numel() == 0:
                    continue
                sub_mask = act_mask[rows, :width].clone()
                empty_b = ~sub_mask.any(dim=-1)
                if empty_b.any():
                    sub_mask[empty_b, 0] = True
                pos_b = torch.arange(width, device=tokens.device).unsqueeze(0)
                repr_b = tok_emb(act_tok[rows, :width]) + pos_emb(pos_b)
                for blk in layers:
                    repr_b = blk(repr_b, sub_mask)
                logits_b = pool_attn(repr_b).squeeze(-1)
                logits_b = logits_b.masked_fill(~sub_mask, torch.finfo(logits_b.dtype).min / 2)
                weights_b = F.softmax(logits_b.float(), dim=-1).to(repr_b.dtype).unsqueeze(-1)
                out_flat[active_idx[rows]] = (repr_b * weights_b).sum(dim=1).to(out_flat.dtype)
            return out_flat.view(bsz, max_w, d)

        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        repr_t = tok_emb(act_tok) + pos_emb(pos)

        safe_mask = act_mask.clone()
        empty = ~safe_mask.any(dim=-1)
        if empty.any():
            safe_mask[empty, 0] = True

        for blk in layers:
            repr_t = blk(repr_t, safe_mask)

        logits = pool_attn(repr_t).squeeze(-1)
        logits = logits.masked_fill(~safe_mask, torch.finfo(logits.dtype).min / 2)
        weights = F.softmax(logits.float(), dim=-1).to(repr_t.dtype).unsqueeze(-1)
        pooled = (repr_t * weights).sum(dim=1)
        out_flat = out_flat.to(pooled.dtype)
        out_flat[active_idx] = pooled
        return out_flat.view(bsz, max_w, d)

    def forward(
        self,
        *,
        word_bytes: torch.Tensor,
        word_byte_mask: torch.Tensor,
        word_mask: torch.Tensor,
        word_script: torch.Tensor,
        word_line_idx: torch.Tensor,
        line_mask: torch.Tensor,
        language_ids: torch.Tensor,
        word_syllables: torch.Tensor | None = None,
        word_agent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, max_w, _ = word_bytes.shape
        d = self.byte_emb.embedding_dim
        active_idx = torch.nonzero(word_mask.reshape(-1), as_tuple=True)[0]

        byte_word_vec = self._encode_packed_seq(
            word_bytes,
            word_byte_mask,
            active_idx,
            self.byte_emb,
            self.byte_pos_emb,
            self.byte_layers,
            self.byte_pool_attn,
        )

        ctx_hint = self.script_emb(word_script) + self.lang_emb(language_ids).unsqueeze(1)
        if word_agent is not None:
            ctx_hint = ctx_hint + self.agent_emb(word_agent.clamp(0, NUM_AGENTS - 1))
        if bool(getattr(self.cfg, "use_syllable_feature", False)) and word_syllables is not None and self.syllable_emb is not None:
            _syl = word_syllables.long().clamp(min=0, max=16)
            ctx_hint = ctx_hint + self.syllable_emb(_syl) + torch.log1p(_syl.float()).unsqueeze(-1).to(ctx_hint.dtype)
        if bool(getattr(self.cfg, "use_segment_features", False)) and self.segment_emb is not None:
            # Minimal segment flags from word_line_idx + stored order: first /
            # last word of each line (single-word lines get their own bucket).
            _seg = torch.zeros_like(word_line_idx, dtype=torch.long)
            _li = torch.where(word_mask, word_line_idx.long(), torch.full_like(word_line_idx.long(), -1))
            _prev_li = torch.full_like(_li, -1)
            _prev_li[:, 1:] = _li[:, :-1]
            _next_li = torch.full_like(_li, -1)
            _next_li[:, :-1] = _li[:, 1:]
            _is_first = (_li != _prev_li) & word_mask
            _is_last = (_li != _next_li) & word_mask
            _seg = torch.where(_is_first & _is_last, torch.full_like(_seg, 3), _seg)
            _seg = torch.where(_is_first & ~_is_last, torch.full_like(_seg, 1), _seg)
            _seg = torch.where(_is_last & ~_is_first, torch.full_like(_seg, 2), _seg)
            ctx_hint = ctx_hint + self.segment_emb(_seg.clamp(min=0, max=3))

        word_vec = F.gelu(self.word_in_proj(torch.cat([byte_word_vec, ctx_hint], dim=-1)))

        word_vec = word_vec * word_mask.unsqueeze(-1).to(word_vec.dtype)

        safe_wmask = word_mask.clone()
        empty_w = ~safe_wmask.any(dim=-1)
        if empty_w.any():
            safe_wmask[empty_w, 0] = True
        for blk in self.word_layers:
            word_vec = blk(word_vec, safe_wmask)
        word_vec = word_vec * word_mask.unsqueeze(-1).to(word_vec.dtype)

        max_l = line_mask.shape[1]
        line_sum = torch.zeros(bsz, max_l, d, device=word_vec.device, dtype=word_vec.dtype)
        line_cnt = torch.zeros(bsz, max_l, 1, device=word_vec.device, dtype=word_vec.dtype)
        clamped_lidx = word_line_idx.long().clamp(min=0, max=max(0, max_l - 1))
        w_valid = word_mask.unsqueeze(-1).to(word_vec.dtype)
        line_sum.scatter_add_(1, clamped_lidx.unsqueeze(-1).expand(-1, -1, d), word_vec * w_valid)
        line_cnt.scatter_add_(1, clamped_lidx.unsqueeze(-1), w_valid)
        line_mean = line_sum / line_cnt.clamp(min=1.0)
        if bool(getattr(self.cfg, "use_line_concat_pool", False)) and self.line_concat_proj is not None:
            # [first, mean, last] per line (+ log word-count) instead of mean
            # only; masked fallback to mean for empty lines.
            # Vectorized first/last word vectors per line without loop or host sync.
            _w_rng = torch.arange(max_w, device=word_vec.device).view(1, 1, max_w)
            _is_match = (clamped_lidx.unsqueeze(1) == torch.arange(max_l, device=word_vec.device).view(1, max_l, 1)) & word_mask.unsqueeze(1)
            _first_idx = torch.where(_is_match, _w_rng, torch.full_like(_w_rng, 10000)).argmin(dim=-1)
            _last_idx = torch.where(_is_match, _w_rng, torch.full_like(_w_rng, -1)).argmax(dim=-1)
            _first = torch.gather(word_vec, 1, _first_idx.clamp(0, max_w - 1).unsqueeze(-1).expand(-1, -1, d))
            _last = torch.gather(word_vec, 1, _last_idx.clamp(0, max_w - 1).unsqueeze(-1).expand(-1, -1, d))
            _has = line_cnt.squeeze(-1) > 0
            _first = torch.where(_has.unsqueeze(-1), _first, line_mean)
            _last = torch.where(_has.unsqueeze(-1), _last, line_mean)
            _cnt_feat = torch.log1p(line_cnt).to(word_vec.dtype)
            line_vec = F.gelu(self.line_concat_proj(torch.cat([_first, line_mean, _last, _cnt_feat], dim=-1)))
        else:
            line_vec = line_mean

        line_vec = line_vec * line_mask.unsqueeze(-1).to(line_vec.dtype)

        safe_lmask = line_mask.clone()
        empty_l = ~safe_lmask.any(dim=-1)
        if empty_l.any():
            safe_lmask[empty_l, 0] = True
        for blk in self.line_layers:
            line_vec = blk(line_vec, safe_lmask)
        line_vec = line_vec * line_mask.unsqueeze(-1).to(line_vec.dtype)
        return word_vec, line_vec


class _AlignerCore(nn.Module):
    """v5 high-speed progress-conditioned aligner with sharp start/end heads."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        d = self.cfg.d_model

        self.audio_encoder = AudioEncoder(self.cfg)
        self.text_encoder = MultilingualTextEncoder(self.cfg)

        # Frame-level acoustic predictors. No bg head: the bg channel fed to
        # the boundary stage is a constant (see forward_from_audio_feats).
        self.vocal_head = nn.Linear(d, 1)
        self.frame_bg_head = None
        self.frame_blank_head = nn.Linear(d, 1)
        self.line_boundary_head = nn.Linear(d, 2)
        self.word_boundary_head = nn.Linear(d, 2)

        # Stage 1: Line cross-attention + 3 affinity heads (frame occupancy, start, end)
        self.line_cross_blocks = nn.ModuleList(
            [
                GatedCrossBlock(d, self.cfg.n_heads, dropout=self.cfg.dropout, use_qk_norm=self.cfg.use_qk_norm)
                for _ in range(1)
            ]
        )
        self.line_proj = nn.Linear(d, d)
        # Default (affinity_shared_proj=False) keeps the six per-head audio
        # projections and their checkpoint keys exactly. Opt-in True builds a
        # single shared audio projection instead (new shape, new preset only).
        self.affinity_shared_proj = bool(getattr(self.cfg, "affinity_shared_proj", False))
        if self.affinity_shared_proj:
            self.audio_affinity_proj = nn.Linear(d, d)
            self.audio_line_proj = None
            self.audio_line_start_proj = None
            self.audio_line_end_proj = None
        else:
            self.audio_line_proj = nn.Linear(d, d)
            self.audio_line_start_proj = nn.Linear(d, d)
            self.audio_line_end_proj = nn.Linear(d, d)
        self.line_logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.line_span_head = nn.Sequential(
            nn.Linear(d * 3 + 5, d),
            nn.SiLU(),
            nn.Linear(d, 3),  # [delta_start_s, delta_end_s, line_conf_logit]
        )

        # Stage 2: Line-conditioned Word cross-attention + 3 affinity heads
        self.word_line_fuse = nn.Linear(d * 2, d)
        self.word_cross_blocks = nn.ModuleList(
            [
                GatedCrossBlock(d, self.cfg.n_heads, dropout=self.cfg.dropout, use_qk_norm=self.cfg.use_qk_norm)
                for _ in range(max(1, self.cfg.word_cross_layers))
            ]
        )
        self.word_proj = nn.Linear(d, d)
        if self.affinity_shared_proj:
            self.audio_word_proj = None
            self.audio_word_start_proj = None
            self.audio_word_end_proj = None
        else:
            self.audio_word_proj = nn.Linear(d, d)
            self.audio_word_start_proj = nn.Linear(d, d)
            self.audio_word_end_proj = nn.Linear(d, d)
        self.word_logit_scale = nn.Parameter(torch.tensor(math.log(18.0)))
        self.window_penalty = nn.Parameter(torch.tensor(2.0))
        _concat = bool(getattr(self.cfg, "concat_full_stem", False))
        self.word_refine_head_in = (d * 5 + 9) if _concat else (d * 3 + 9)
        self.word_refine_head = nn.Sequential(
            nn.Linear(self.word_refine_head_in, d),
            nn.SiLU(),
            nn.Linear(d, 3),  # [delta_start_s, delta_end_s, word_conf_logit]
        )
        # Zero-init final projection layers of both coarse heads so early training
        # starts exactly from expectation (removes random early delta perturbation).
        nn.init.zeros_(self.line_span_head[2].weight)
        nn.init.zeros_(self.line_span_head[2].bias)
        nn.init.zeros_(self.word_refine_head[2].weight)
        nn.init.zeros_(self.word_refine_head[2].bias)

        # No auxiliary heads (duration / backing-vocal): v7 is word
        # start/end timing only. Attributes stay None so shared forward
        # code paths keep their constant-channel semantics.
        self.word_bg_head = None

    def encode_audio_only(
        self,
        mel: torch.Tensor,
        rms: torch.Tensor,
        mel_mask: torch.Tensor,
        *,
        return_boundary_features: bool = False,
        track_mean: torch.Tensor | None = None,
        track_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode audio up to raw Conformer features (before global progress injection)."""
        return self.audio_encoder(
            mel, rms, mel_mask,
            return_boundary_features=return_boundary_features,
            track_mean=track_mean, track_std=track_std,
        )

    def forward_from_audio_feats(
        self,
        *,
        audio_feats: torch.Tensor,
        frame_mask: torch.Tensor,
        language_ids: torch.Tensor,
        word_bytes: torch.Tensor,
        word_byte_mask: torch.Tensor,
        word_mask: torch.Tensor,
        word_script: torch.Tensor,
        word_line_idx: torch.Tensor,
        line_mask: torch.Tensor,
        word_syllables: torch.Tensor | None = None,
        word_agent: torch.Tensor | None = None,
        gold_line_start: torch.Tensor | None = None,
        gold_line_end: torch.Tensor | None = None,
        gold_line_has_timing: torch.Tensor | None = None,
        use_gold_line_windows: bool = False,
        boundary_feats: torch.Tensor | None = None,
        return_intermediates: bool = False,
        track_mean: torch.Tensor | None = None,
        track_std: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if track_mean is not None or track_std is not None:
            raise ValueError(
                "track_mean/track_std are consumed by encode_audio_only/forward, "
                "not by forward_from_audio_feats (audio already encoded)."
            )
        t_frames = audio_feats.shape[1]
        d = audio_feats.shape[-1]
        frame_sec = float(self.cfg.frame_seconds)
        _fco = float(getattr(self.cfg, "frame_center_offset", 0.5))
        frame_times = (torch.arange(t_frames, device=audio_feats.device, dtype=torch.float32) + _fco) * frame_sec
        track_durations = frame_mask.sum(dim=-1).to(torch.float32) * frame_sec

        word_vec, line_vec = self.text_encoder(
            word_bytes=word_bytes,
            word_byte_mask=word_byte_mask,
            word_mask=word_mask,
            word_script=word_script,
            word_line_idx=word_line_idx,
            line_mask=line_mask,
            language_ids=language_ids,
            word_syllables=word_syllables,
            word_agent=word_agent,
        )

        vocal_logits = self.vocal_head(audio_feats).squeeze(-1)
        if self.frame_bg_head is not None:
            frame_bg_logit = self.frame_bg_head(audio_feats).squeeze(-1)
        else:
            # No bg head: constant ~0 bg channel (no untrained noise in refiner input).
            frame_bg_logit = vocal_logits.new_full(vocal_logits.shape, -10.0)
        frame_blank_logit = self.frame_blank_head(audio_feats).squeeze(-1)
        line_boundary_logits = self.line_boundary_head(audio_feats)
        word_boundary_logits = self.word_boundary_head(audio_feats)

        invalid_mask_val = torch.finfo(audio_feats.dtype).min / 2
        f_mask_exp = ~frame_mask.unsqueeze(1)

        # ---------------- Stage 1: Plain -> Line Sync ---------------- #
        line_ctx = line_vec
        for blk in self.line_cross_blocks:
            line_ctx = blk(line_ctx, audio_feats, q_mask=line_mask, kv_mask=frame_mask)

        l_scale = self.line_logit_scale.clamp(max=math.log(64.0)).exp()
        # Opt-in shared audio projection: computed once, reused for all six
        # affinity matmuls (audio_feats is unchanged between stages). Default
        # path (None) evaluates each per-head projection exactly as before.
        shared_audio_repr = (
            F.normalize(self.audio_affinity_proj(audio_feats), dim=-1)
            if self.affinity_shared_proj
            else None
        )
        line_frame_logits_raw = (
            torch.matmul(
                F.normalize(self.line_proj(line_ctx), dim=-1),
                (shared_audio_repr if shared_audio_repr is not None else F.normalize(self.audio_line_proj(audio_feats), dim=-1)).transpose(1, 2),
            )
            * l_scale
        )
        line_start_logits = (
            torch.matmul(
                F.normalize(self.line_proj(line_ctx), dim=-1),
                (shared_audio_repr if shared_audio_repr is not None else F.normalize(self.audio_line_start_proj(audio_feats), dim=-1)).transpose(1, 2),
            )
            * l_scale
        )
        line_end_logits = (
            torch.matmul(
                F.normalize(self.line_proj(line_ctx), dim=-1),
                (shared_audio_repr if shared_audio_repr is not None else F.normalize(self.audio_line_end_proj(audio_feats), dim=-1)).transpose(1, 2),
            )
            * l_scale
        )

        line_frame_logits = line_frame_logits_raw.masked_fill(f_mask_exp, invalid_mask_val)
        line_start_logits = line_start_logits.masked_fill(f_mask_exp, invalid_mask_val)
        line_end_logits = line_end_logits.masked_fill(f_mask_exp, invalid_mask_val)

        line_start_probs = F.softmax(line_start_logits.float(), dim=-1)
        line_end_probs = F.softmax(line_end_logits.float(), dim=-1)
        # Sharpened (temperature 0.5) expectations: plain softmax expectation
        # blurs multi-modal affinity distributions and biases the coarse
        # center; squaring the probs concentrates mass near the peak while
        # staying differentiable. Loss terms still use the raw probs.
        line_exp_s = _sharpened_expectation(line_start_probs, frame_times)
        line_exp_e = _sharpened_expectation(line_end_probs, frame_times)

        line_probs = F.softmax(line_frame_logits.float(), dim=-1)
        line_exp_center = torch.matmul(line_probs, frame_times)
        line_exp_var = torch.matmul(line_probs, frame_times**2) - line_exp_center**2
        line_exp_std = torch.sqrt(line_exp_var.clamp(min=1e-4))

        # Differentiable local sampling at expected line start & end (zero raw-second inputs)
        l_bnd_sig = torch.sigmoid(line_boundary_logits.float()).to(audio_feats.dtype)
        l_s_ctx = _sample_1d_linear(audio_feats, line_exp_s, frame_sec, _fco)
        l_e_ctx = _sample_1d_linear(audio_feats, line_exp_e, frame_sec, _fco)
        l_s_bnd = _sample_1d_linear(l_bnd_sig, line_exp_s, frame_sec, _fco)
        l_e_bnd = _sample_1d_linear(l_bnd_sig, line_exp_e, frame_sec, _fco)
        l_in = torch.cat(
            [
                line_ctx,
                l_s_ctx,
                l_e_ctx,
                l_s_bnd,
                l_e_bnd,
                torch.log1p((line_exp_e - line_exp_s).clamp(min=0.02)).unsqueeze(-1).to(line_ctx.dtype),
            ],
            dim=-1,
        )
        l_delta = self.line_span_head(l_in).float()
        max_dur_b = track_durations.unsqueeze(-1).clamp(min=0.05)
        _l_max_s = float(getattr(self.cfg, "v7_line_delta_max_s", 0.25))
        pred_line_start = torch.minimum((line_exp_s + _l_max_s * torch.tanh(l_delta[..., 0])).clamp(min=0.0), max_dur_b - 0.04)
        pred_line_end = torch.minimum(
            torch.maximum(line_exp_e + _l_max_s * torch.tanh(l_delta[..., 1]), pred_line_start + 0.04),
            max_dur_b,
        )
        pred_line_conf_logit = l_delta[..., 2]

        # ---------------- Stage 2: Line-Conditioned Word Sync ---------------- #
        max_l = line_mask.shape[1]
        clamped_lidx = word_line_idx.long().clamp(min=0, max=max(0, max_l - 1))

        if use_gold_line_windows and gold_line_start is not None and gold_line_end is not None:
            gold_valid = (
                gold_line_has_timing.bool()
                if gold_line_has_timing is not None
                else line_mask.bool()
            )
            cond_start = torch.where(gold_valid, gold_line_start, pred_line_start)
            cond_end = torch.where(gold_valid, gold_line_end, pred_line_end)
            w_l_start = torch.gather(cond_start, 1, clamped_lidx)
            w_l_end = torch.gather(cond_end, 1, clamped_lidx)
            w_l_valid = torch.gather(gold_valid, 1, clamped_lidx) & word_mask
        else:
            w_l_start = torch.gather(pred_line_start, 1, clamped_lidx)
            w_l_end = torch.gather(pred_line_end, 1, clamped_lidx)
            w_l_valid = torch.gather(line_mask, 1, clamped_lidx) & word_mask

        # Fuse word embedding with its parent Stage-1 line context BEFORE cross-attention.
        word_line_ctx = torch.gather(line_ctx, 1, clamped_lidx.unsqueeze(-1).expand(-1, -1, d))
        w_state = F.gelu(self.word_line_fuse(torch.cat([word_vec, word_line_ctx], dim=-1)))

        ft = frame_times.view(1, 1, -1)
        pad_s = 0.75
        outside = (
            (w_l_start.unsqueeze(-1) - pad_s - ft).clamp(min=0.0)
            + (ft - (w_l_end.unsqueeze(-1) + pad_s)).clamp(min=0.0)
        )
        win_pen = F.softplus(self.window_penalty).clamp(max=4.0)
        word_win_bias = (-win_pen * outside) * w_l_valid.unsqueeze(-1).to(audio_feats.dtype)

        for blk in self.word_cross_blocks:
            w_state = blk(
                w_state,
                audio_feats,
                q_mask=word_mask,
                kv_mask=frame_mask,
                attn_bias=word_win_bias.to(w_state.dtype),
            )
        w_state = w_state * word_mask.unsqueeze(-1).to(w_state.dtype)

        w_scale = self.word_logit_scale.clamp(max=math.log(64.0)).exp()
        word_frame_logits_raw = (
            torch.matmul(
                F.normalize(self.word_proj(w_state), dim=-1),
                (shared_audio_repr if shared_audio_repr is not None else F.normalize(self.audio_word_proj(audio_feats), dim=-1)).transpose(1, 2),
            )
            * w_scale
        )
        word_start_logits_raw = (
            torch.matmul(
                F.normalize(self.word_proj(w_state), dim=-1),
                (shared_audio_repr if shared_audio_repr is not None else F.normalize(self.audio_word_start_proj(audio_feats), dim=-1)).transpose(1, 2),
            )
            * w_scale
        )
        word_end_logits_raw = (
            torch.matmul(
                F.normalize(self.word_proj(w_state), dim=-1),
                (shared_audio_repr if shared_audio_repr is not None else F.normalize(self.audio_word_end_proj(audio_feats), dim=-1)).transpose(1, 2),
            )
            * w_scale
        )

        bias_d = word_win_bias.to(word_frame_logits_raw.dtype)
        word_frame_logits = (word_frame_logits_raw + bias_d).masked_fill(f_mask_exp, invalid_mask_val)
        word_start_logits = (word_start_logits_raw + bias_d).masked_fill(f_mask_exp, invalid_mask_val)
        word_end_logits = (word_end_logits_raw + bias_d).masked_fill(f_mask_exp, invalid_mask_val)

        word_start_probs = F.softmax(word_start_logits.float(), dim=-1)
        word_end_probs = F.softmax(word_end_logits.float(), dim=-1)
        word_exp_s = _sharpened_expectation(word_start_probs, frame_times)
        word_exp_e = _sharpened_expectation(word_end_probs, frame_times)

        word_probs = F.softmax(word_frame_logits.float(), dim=-1)
        word_exp_center = torch.matmul(word_probs, frame_times)
        word_exp_var = torch.matmul(word_probs, frame_times**2) - word_exp_center**2
        word_exp_std = torch.sqrt(word_exp_var.clamp(min=1e-4))
        word_acoustic = torch.matmul(word_probs.to(audio_feats.dtype), audio_feats)

        # Differentiable local boundary context at expected word start & end
        w_sig = torch.cat(
            [
                torch.sigmoid(word_boundary_logits.float()),
                torch.sigmoid(vocal_logits.float()).unsqueeze(-1),
                torch.sigmoid(frame_bg_logit.float()).unsqueeze(-1),
            ],
            dim=-1,
        ).to(audio_feats.dtype)
        audio_signal = torch.cat([audio_feats, w_sig], dim=-1)
        refine_frame_sec = frame_sec
        _concat_stem = bool(getattr(self.cfg, "concat_full_stem", False))
        if boundary_feats is not None:
            # Encoder and boundary stem both run at 100 Hz.
            if _concat_stem:
                # Concat[contextual, full-stem]: Stage 3 learns where to trust
                # stem transients vs conformer context. When boundary feats
                # are absent the contextual half is duplicated (never zeros).
                if boundary_feats.shape[1] != audio_feats.shape[1]:
                    contextual_hi = F.interpolate(
                        audio_feats.transpose(1, 2), size=boundary_feats.shape[1],
                        mode="linear", align_corners=False,
                    ).transpose(1, 2)
                    signals_hi = F.interpolate(
                        w_sig.transpose(1, 2), size=boundary_feats.shape[1],
                        mode="linear", align_corners=False,
                    ).transpose(1, 2)
                    audio_signal = torch.cat(
                        [contextual_hi, boundary_feats, signals_hi], dim=-1
                    )
                else:
                    audio_signal = torch.cat(
                        [audio_feats, boundary_feats, w_sig], dim=-1
                    )
            elif boundary_feats.shape[1] != audio_feats.shape[1]:
                contextual_hi = F.interpolate(
                    audio_feats.transpose(1, 2), size=boundary_feats.shape[1],
                    mode="linear", align_corners=False,
                ).transpose(1, 2)
                signals_hi = F.interpolate(
                    w_sig.transpose(1, 2), size=boundary_feats.shape[1],
                    mode="linear", align_corners=False,
                ).transpose(1, 2)
                audio_signal = torch.cat(
                    [0.5 * (contextual_hi + boundary_feats), signals_hi], dim=-1
                )
            else:
                audio_signal = torch.cat(
                    [0.5 * (audio_feats + boundary_feats), w_sig], dim=-1
                )
        elif _concat_stem:
            audio_signal = torch.cat([audio_feats, audio_feats, w_sig], dim=-1)
        w_s_sig = _sample_1d_linear(audio_signal, word_exp_s, refine_frame_sec, _fco)
        w_e_sig = _sample_1d_linear(audio_signal, word_exp_e, refine_frame_sec, _fco)

        if bool(getattr(self.cfg, "concat_full_stem", False)):
            # sampled tail = [ctx(d), stem(d), sig(4)]; feed ctx+stem+sigs.
            w_ref_in = torch.cat(
                [
                    w_state,
                    w_s_sig[..., : 2 * d],
                    w_e_sig[..., : 2 * d],
                    w_s_sig[..., 2 * d:],
                    w_e_sig[..., 2 * d:],
                    torch.log1p((word_exp_e - word_exp_s).clamp(min=0.02)).unsqueeze(-1).to(w_state.dtype),
                ],
                dim=-1,
            )
        else:
            w_ref_in = torch.cat(
                [
                    w_state,
                    w_s_sig[..., :d],
                    w_e_sig[..., :d],
                    w_s_sig[..., d:],
                    w_e_sig[..., d:],
                    torch.log1p((word_exp_e - word_exp_s).clamp(min=0.02)).unsqueeze(-1).to(w_state.dtype),
                ],
                dim=-1,
            )
        w_ref = self.word_refine_head(w_ref_in).float()
        _w_max_s = float(getattr(self.cfg, "v7_word_delta_max_s", 0.20))
        pred_word_start = torch.minimum((word_exp_s + _w_max_s * torch.tanh(w_ref[..., 0])).clamp(min=0.0), max_dur_b - 0.02)
        pred_word_end = torch.minimum(
            torch.maximum(word_exp_e + _w_max_s * torch.tanh(w_ref[..., 1]), pred_word_start + 0.02),
            max_dur_b,
        )
        pred_word_conf_logit = w_ref[..., 2]

        # Pre-refinement spans (Stage-2 output) kept for Stage2-vs-Stage3
        # validation delta metrics; the loop below rebinds pred_word_*.
        pre_refine_word_start = pred_word_start
        pre_refine_word_end = pred_word_end

        # No Stage-3 iterative refiner: VeyLrcAlignerV7 applies its 100 Hz
        # patch decoder on top of these Stage-2 coarse spans.
        total_delta = pred_word_start.new_zeros(())

        # Opt-in monotonic decode (inference only; training forward unchanged):
        # per-stream non-crossing clamp of the refined word spans. Lead and
        # backing cursors are independent, mirroring decoder.py semantics.
        if bool(getattr(self.cfg, "monotonic_decode", False)) and not self.training:
            if self.word_bg_head is not None:
                bg_logit_pre = self.word_bg_head(torch.cat([w_state, word_acoustic], dim=-1)).squeeze(-1)
                is_bg_stream = torch.sigmoid(bg_logit_pre.float()) >= 0.5
            else:
                is_bg_stream = torch.zeros_like(pred_word_start, dtype=torch.bool)
            mono_s, mono_e = enforce_monotonic_word_spans(
                pred_word_start, pred_word_end, word_mask, is_bg_stream, max_dur=max_dur_b.squeeze(-1)
            )
            pred_word_start = mono_s
            pred_word_end = mono_e

        out: dict[str, torch.Tensor] = {
            "arch_version": torch.tensor(7, device=audio_feats.device),
            "frame_center_offset": torch.tensor(float(getattr(self.cfg, "frame_center_offset", 0.5)), device=audio_feats.device),
            "frame_mask": frame_mask,
            "frame_times": frame_times,
            "vocal_logits": vocal_logits,
            "frame_bg_logit": frame_bg_logit,
            "frame_blank_logit": frame_blank_logit,
            "line_boundary_logits": line_boundary_logits,
            "word_boundary_logits": word_boundary_logits,
            "line_frame_logits": line_frame_logits,
            "line_frame_logits_raw": line_frame_logits_raw,
            "line_start_logits": line_start_logits,
            "line_end_logits": line_end_logits,
            "pred_line_start": pred_line_start,
            "pred_line_end": pred_line_end,
            "pred_line_conf_logit": pred_line_conf_logit,
            "word_frame_logits": word_frame_logits,
            "word_frame_logits_raw": word_frame_logits_raw,
            "word_start_logits": word_start_logits,
            "word_end_logits": word_end_logits,
            "pred_word_start": pred_word_start,
            "pred_word_end": pred_word_end,
            "pred_word_conf_logit": pred_word_conf_logit,
            "pre_refine_word_start": pre_refine_word_start,
            "pre_refine_word_end": pre_refine_word_end,
            "line_exp_std": line_exp_std,
            "word_exp_std": word_exp_std,
            "moe_aux_loss": audio_feats.new_zeros((), dtype=torch.float32),
            "refine_delta": total_delta,
        }
        if return_intermediates:
            out["word_state"] = w_state
            out["audio_signal"] = audio_signal
            out["refine_frame_seconds"] = torch.tensor(
                refine_frame_sec, device=audio_feats.device, dtype=torch.float32
            )
        return out

    def forward(
        self,
        *,
        mel: torch.Tensor,
        rms: torch.Tensor,
        mel_mask: torch.Tensor,
        language_ids: torch.Tensor,
        word_bytes: torch.Tensor,
        word_byte_mask: torch.Tensor,
        word_mask: torch.Tensor,
        word_script: torch.Tensor,
        word_line_idx: torch.Tensor,
        line_mask: torch.Tensor,
        word_syllables: torch.Tensor | None = None,
        word_agent: torch.Tensor | None = None,
        gold_line_start: torch.Tensor | None = None,
        gold_line_end: torch.Tensor | None = None,
        gold_line_has_timing: torch.Tensor | None = None,
        use_gold_line_windows: bool = False,
        track_mean: torch.Tensor | None = None,
        track_std: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        encoded = self.audio_encoder(
            mel,
            rms,
            mel_mask,
            return_boundary_features=True,
            track_mean=track_mean,
            track_std=track_std,
        )
        audio_feats, frame_mask, boundary_feats = encoded
        return self.forward_from_audio_feats(
            audio_feats=audio_feats,
            frame_mask=frame_mask,
            language_ids=language_ids,
            word_bytes=word_bytes,
            word_byte_mask=word_byte_mask,
            word_mask=word_mask,
            word_script=word_script,
            word_line_idx=word_line_idx,
            line_mask=line_mask,
            word_syllables=word_syllables,
            word_agent=word_agent,
            gold_line_start=gold_line_start,
            gold_line_end=gold_line_end,
            gold_line_has_timing=gold_line_has_timing,
            use_gold_line_windows=use_gold_line_windows,
            boundary_feats=boundary_feats,
            return_intermediates=return_intermediates,
        )


def _core_alignment_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    fast_loss: bool = False,
    adaptive_sigma: bool = False,
    adaptive_sigma_mode: str = "fixed",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Line+word alignment loss: sharp start/end KL+EMD, interior KL+EMD, vocal presence, blank calibration.

    ``fast_loss=True`` routes soft targets and the six-head KL+EMD through
    ``compute_alignment_losses_fast`` (loss-equivalent, see that module).
    ``adaptive_sigma=True`` replaces the fixed 0.025 s word point-target
    width with per-boundary widths from
    :func:`adaptive_word_point_sigmas`.
    """

    _soft_targets = soft_interval_targets_fast if fast_loss else _soft_interval_targets
    frame_mask = out["frame_mask"]
    frame_times = out["frame_times"]
    device = frame_mask.device
    frame_sec = float(frame_times[1] - frame_times[0]) if frame_times.shape[0] > 1 else FRAME_SECONDS

    line_valid = batch["line_has_timing"] & batch["line_mask"]
    word_valid = batch["word_has_timing"] & batch["word_mask"]

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    metric_tensors: dict[str, torch.Tensor] = {}

    # ---------------- Stage 1: Line Start/End + Occupancy + Blank Calibration ---------------- #
    if line_valid.any():
        l_target, l_onset, l_offset = _soft_targets(
            batch["line_start"],
            batch["line_end"],
            line_valid,
            frame_times,
            frame_mask,
            sigma_sec=0.06,
            label_smoothing=0.0,
        )
        l_s_target = _gaussian_point_targets(
            batch["line_start"], line_valid, frame_times, frame_mask, sigma_sec=0.05
        )
        l_e_target = _gaussian_point_targets(
            batch["line_end"], line_valid, frame_times, frame_mask, sigma_sec=0.05
        )
        lv_f = line_valid.float()
        lv_denom = lv_f.sum().clamp(min=1.0)

        if fast_loss:
            line_kl_loss, line_emd_loss = weighted_kl_emd_loss(
                [out["line_frame_logits"], out["line_start_logits"], out["line_end_logits"]],
                [l_target, l_s_target, l_e_target],
                (0.4, 0.3, 0.3),
                line_valid,
                frame_mask,
                frame_sec,
            )
        else:
            l_occ_kl = (-(l_target * F.log_softmax(out["line_frame_logits"].float(), dim=-1)).sum(dim=-1) * lv_f).sum() / lv_denom
            l_s_kl = (-(l_s_target * F.log_softmax(out["line_start_logits"].float(), dim=-1)).sum(dim=-1) * lv_f).sum() / lv_denom
            l_e_kl = (-(l_e_target * F.log_softmax(out["line_end_logits"].float(), dim=-1)).sum(dim=-1) * lv_f).sum() / lv_denom
            line_kl_loss = 0.4 * l_occ_kl + 0.3 * l_s_kl + 0.3 * l_e_kl

            line_emd_loss = (
                0.4 * _cdf_emd_loss(out["line_frame_logits"], l_target, line_valid, frame_mask, frame_sec)
                + 0.3 * _cdf_emd_loss(out["line_start_logits"], l_s_target, line_valid, frame_mask, frame_sec)
                + 0.3 * _cdf_emd_loss(out["line_end_logits"], l_e_target, line_valid, frame_mask, frame_sec)
            )

        span_l1 = (
            F.smooth_l1_loss(out["pred_line_start"], batch["line_start"], reduction="none", beta=0.06)
            + F.smooth_l1_loss(out["pred_line_end"], batch["line_end"], reduction="none", beta=0.06)
        )
        line_span_loss = (span_l1 * lv_f).sum() / lv_denom

        line_mono_loss = _monotonic_order_loss(
            out["pred_line_start"], out["pred_line_end"], line_valid, overlap_tol=0.05, min_dur=0.04
        )

        track_has_line = line_valid.any(dim=-1).unsqueeze(-1) & frame_mask
        if track_has_line.any():
            lb_targets = torch.stack([l_onset, l_offset], dim=-1)
            lb_loss = _focal_bce_with_logits(
                out["line_boundary_logits"].float()[track_has_line],
                lb_targets[track_has_line],
            )
            ft = frame_times.view(1, 1, -1)
            cov = (
                (ft >= batch["line_start"].unsqueeze(-1))
                & (ft <= batch["line_end"].unsqueeze(-1))
                & line_valid.unsqueeze(-1)
            ).any(dim=1).float()
            vocal_loss = F.binary_cross_entropy_with_logits(
                out["vocal_logits"].float()[track_has_line],
                cov[track_has_line],
            )
            # Calibrate frame_blank_logit against line activity
            l_raw = out["line_frame_logits_raw"].float().masked_fill(~batch["line_mask"].unsqueeze(-1), -1e4)
            l_vs_blank = torch.logsumexp(l_raw, dim=1) - out["frame_blank_logit"].float()
            blank_line_loss = F.binary_cross_entropy_with_logits(
                l_vs_blank[track_has_line],
                cov[track_has_line],
            )
        else:
            lb_loss = torch.zeros((), device=device)
            vocal_loss = torch.zeros((), device=device)
            blank_line_loss = torch.zeros((), device=device)

        inter = (torch.minimum(out["pred_line_end"], batch["line_end"]) - torch.maximum(out["pred_line_start"], batch["line_start"])).clamp(min=0.0)
        union = (torch.maximum(out["pred_line_end"], batch["line_end"]) - torch.minimum(out["pred_line_start"], batch["line_start"])).clamp(min=1e-4)
        l_conf_target = ((inter / union) >= 0.5).float().detach()
        l_conf_loss = F.binary_cross_entropy_with_logits(
            out["pred_line_conf_logit"][line_valid],
            l_conf_target[line_valid],
        )

        total_loss = (
            total_loss
            + line_kl_loss
            + 0.45 * line_emd_loss
            + 0.8 * line_span_loss
            + 0.35 * line_mono_loss
            + 0.25 * lb_loss
            + 0.25 * vocal_loss
            + 0.15 * blank_line_loss
            + 0.1 * l_conf_loss
        )
        with torch.no_grad():
            mid_err = 0.5 * ((out["pred_line_start"] - batch["line_start"]).abs() + (out["pred_line_end"] - batch["line_end"]).abs())
            metric_tensors["line_mae_ms"] = mid_err[line_valid].mean() * 1000.0
        metric_tensors.update(
            {
                "line_kl": line_kl_loss.detach(),
                "line_emd": line_emd_loss.detach(),
                "line_span_l1": line_span_loss.detach(),
                "line_mono": line_mono_loss.detach(),
                "line_boundary": lb_loss.detach(),
                "line_vocal": vocal_loss.detach(),
                "line_conf": l_conf_loss.detach(),
            }
        )

    # ---------------- Stage 2 & 3: Word Start/End + Occupancy + Monotonicity ---------------- #
    if word_valid.any():
        w_target, w_onset, w_offset = _soft_targets(
            batch["word_start"],
            batch["word_end"],
            word_valid,
            frame_times,
            frame_mask,
            sigma_sec=0.03,
            label_smoothing=0.0,
        )
        if adaptive_sigma and str(adaptive_sigma_mode) == "duration":
            _sig_s, _sig_e = adaptive_word_point_sigmas(batch, mode=str(adaptive_sigma_mode))
            w_s_target = _gaussian_point_targets(
                batch["word_start"], word_valid, frame_times, frame_mask, sigma_sec=_sig_s
            )
            w_e_target = _gaussian_point_targets(
                batch["word_end"], word_valid, frame_times, frame_mask, sigma_sec=_sig_e
            )
        else:
            w_s_target = _gaussian_point_targets(
                batch["word_start"], word_valid, frame_times, frame_mask, sigma_sec=0.025
            )
            w_e_target = _gaussian_point_targets(
                batch["word_end"], word_valid, frame_times, frame_mask, sigma_sec=0.025
            )
        wv_f = word_valid.float()
        wv_denom = wv_f.sum().clamp(min=1.0)

        if fast_loss:
            word_kl_loss, word_emd_loss = weighted_kl_emd_loss(
                [out["word_frame_logits"], out["word_start_logits"], out["word_end_logits"]],
                [w_target, w_s_target, w_e_target],
                (0.3, 0.35, 0.35),
                word_valid,
                frame_mask,
                frame_sec,
            )
        else:
            w_occ_kl = (-(w_target * F.log_softmax(out["word_frame_logits"].float(), dim=-1)).sum(dim=-1) * wv_f).sum() / wv_denom
            w_s_kl = (-(w_s_target * F.log_softmax(out["word_start_logits"].float(), dim=-1)).sum(dim=-1) * wv_f).sum() / wv_denom
            w_e_kl = (-(w_e_target * F.log_softmax(out["word_end_logits"].float(), dim=-1)).sum(dim=-1) * wv_f).sum() / wv_denom
            word_kl_loss = 0.3 * w_occ_kl + 0.35 * w_s_kl + 0.35 * w_e_kl

            word_emd_loss = (
                0.3 * _cdf_emd_loss(out["word_frame_logits"], w_target, word_valid, frame_mask, frame_sec)
                + 0.35 * _cdf_emd_loss(out["word_start_logits"], w_s_target, word_valid, frame_mask, frame_sec)
                + 0.35 * _cdf_emd_loss(out["word_end_logits"], w_e_target, word_valid, frame_mask, frame_sec)
            )

        w_span_l1 = (
            F.smooth_l1_loss(out["pred_word_start"], batch["word_start"], reduction="none", beta=0.04)
            + F.smooth_l1_loss(out["pred_word_end"], batch["word_end"], reduction="none", beta=0.04)
        )
        word_span_loss = (w_span_l1 * wv_f).sum() / wv_denom

        if "word_is_bg" in batch and bool(batch["word_is_bg"].any()):
            lead_wv = word_valid & (~batch["word_is_bg"])
            bg_wv = word_valid & batch["word_is_bg"]
            word_mono_loss = _monotonic_order_loss(
                out["pred_word_start"], out["pred_word_end"], lead_wv if lead_wv.any() else word_valid, overlap_tol=0.02, min_dur=0.02
            )
            if bg_wv.any():
                word_mono_loss = word_mono_loss + 0.5 * _monotonic_order_loss(
                    out["pred_word_start"], out["pred_word_end"], bg_wv, overlap_tol=0.02, min_dur=0.02
                )
        else:
            word_mono_loss = _monotonic_order_loss(
                out["pred_word_start"], out["pred_word_end"], word_valid, overlap_tol=0.02, min_dur=0.02
            )

        track_has_word = word_valid.any(dim=-1).unsqueeze(-1) & frame_mask
        if track_has_word.any():
            wb_targets = torch.stack([w_onset, w_offset], dim=-1)
            wb_loss = _focal_bce_with_logits(
                out["word_boundary_logits"].float()[track_has_word],
                wb_targets[track_has_word],
            )
            ft = frame_times.view(1, 1, -1)
            w_cov = (
                (ft >= batch["word_start"].unsqueeze(-1))
                & (ft <= batch["word_end"].unsqueeze(-1))
                & word_valid.unsqueeze(-1)
            ).any(dim=1).float()
            w_raw = out["word_frame_logits_raw"].float().masked_fill(~batch["word_mask"].unsqueeze(-1), -1e4)
            w_vs_blank = torch.logsumexp(w_raw, dim=1) - out["frame_blank_logit"].float()
            blank_word_loss = F.binary_cross_entropy_with_logits(
                w_vs_blank[track_has_word],
                w_cov[track_has_word],
            )
        else:
            wb_loss = torch.zeros((), device=device)
            blank_word_loss = torch.zeros((), device=device)

        w_inter = (torch.minimum(out["pred_word_end"], batch["word_end"]) - torch.maximum(out["pred_word_start"], batch["word_start"])).clamp(min=0.0)
        w_union = (torch.maximum(out["pred_word_end"], batch["word_end"]) - torch.minimum(out["pred_word_start"], batch["word_start"])).clamp(min=1e-4)
        w_conf_target = ((w_inter / w_union) >= 0.4).float().detach()
        w_conf_loss = F.binary_cross_entropy_with_logits(
            out["pred_word_conf_logit"][word_valid],
            w_conf_target[word_valid],
        )

        total_loss = (
            total_loss
            + 1.2 * word_kl_loss
            + 0.6 * word_emd_loss
            + 1.2 * word_span_loss
            + 0.4 * word_mono_loss
            + 0.35 * wb_loss
            + 0.25 * blank_word_loss
            + 0.15 * w_conf_loss
        )
        with torch.no_grad():
            w_err = 0.5 * ((out["pred_word_start"] - batch["word_start"]).abs() + (out["pred_word_end"] - batch["word_end"]).abs())
            metric_tensors["word_mae_ms"] = w_err[word_valid].mean() * 1000.0
            if "pre_refine_word_start" in out and "pre_refine_word_end" in out:
                pre_err = 0.5 * (
                    (out["pre_refine_word_start"] - batch["word_start"]).abs()
                    + (out["pre_refine_word_end"] - batch["word_end"]).abs()
                )
                metric_tensors["pre_refine_word_mae_ms"] = pre_err[word_valid].mean() * 1000.0
        metric_tensors.update(
            {
                "word_kl": word_kl_loss.detach(),
                "word_emd": word_emd_loss.detach(),
                "word_span_l1": word_span_loss.detach(),
                "word_mono": word_mono_loss.detach(),
                "word_boundary": wb_loss.detach(),
                "word_conf": w_conf_loss.detach(),
                "blank_bce": blank_word_loss.detach(),
            }
        )

    # ---------------- Differentiable Refine Regularizer ---------------- #
    if "refine_delta" in out:
        r_delta = out["refine_delta"].float()
        total_loss = total_loss + 0.05 * r_delta
        metric_tensors["refine_delta"] = r_delta.detach()

    metric_tensors["loss"] = total_loss.detach()
    # Single batched GPU->CPU transfer for all scalar metrics.
    keys = list(metric_tensors.keys())
    vals = torch.stack([metric_tensors[k].float() for k in keys]).cpu().tolist()
    metrics = {k: round(float(v), 4) for k, v in zip(keys, vals, strict=True)}
    return total_loss, metrics


class ConformerBlock(nn.Module):
    """Dense Conformer block: SwiGLU FFN -> attention -> conv -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kernel_size: int = 15,
        dropout: float = 0.1,
        *,
        use_qk_norm: bool = True,
        kv_stride: int = 1,
    ) -> None:
        super().__init__()
        self.ff1_norm = RMSNorm(d_model)
        self.ff2_norm = RMSNorm(d_model)
        self.ff1 = SwiGLUFFN(d_model, dropout=dropout)
        self.ff2 = SwiGLUFFN(d_model, dropout=dropout)
        self.attn_norm = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(
            d_model, n_heads, dropout=dropout, use_rope=True, qk_norm=use_qk_norm,
            kv_stride=kv_stride,
        )
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.final_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        *,
        attn_key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        h = self.attn_norm(x)
        attn_out, _ = self.self_attn(h, h, h, key_padding_mask=attn_key_mask)
        x = x + self.attn_drop(attn_out)
        x = self.conv(x, mask=mask)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        x = self.final_norm(x) * mask.unsqueeze(-1).to(x.dtype)
        return x


class AudioEncoder(nn.Module):
    """100 Hz audio encoder: stem + dense Conformer blocks (optional weight-shared chunk repeats)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.proj = nn.Linear(d, d)
        in_ch = cfg.n_mels + 1
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, d, kernel_size=5, stride=1, padding=2),
            ChannelRMSNorm(d),
            nn.GELU(),
            nn.Conv1d(d, d, kernel_size=5, stride=1, padding=2),
            ChannelRMSNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        # Hard-loop opt-in: weight-shared chunk repeated to full depth.
        # loop_chunk_layers=0 (default) constructs conformer_layers distinct
        # blocks (legacy layout). >0 constructs only that many blocks and
        # repeats them conformer_layers/chunk times with a per-repeat
        # embedding; effective depth is unchanged.
        _chunk = int(getattr(cfg, "loop_chunk_layers", 0) or 0)
        _layers = int(cfg.conformer_layers)
        if _chunk and not (0 < _chunk < _layers and _layers % _chunk == 0):
            raise ValueError(
                f"loop_chunk_layers must be 0 or a proper divisor of conformer_layers, got {_chunk} for {_layers}"
            )
        self.loop_chunk_layers = _chunk
        self.loop_repeats = (_layers // _chunk) if _chunk else 1
        _n_blocks = _chunk if _chunk else _layers
        # Per-repeat embedding is zero-initialized (a fresh N(0,1) table would
        # inject large noise at every repeat).
        _use_rep_embed = bool(getattr(cfg, "use_loop_repeat_embedding", True))
        self.loop_embed: nn.Embedding | None = None
        if _chunk and self.loop_repeats > 1 and _use_rep_embed:
            self.loop_embed = nn.Embedding(self.loop_repeats, d)
            nn.init.zeros_(self.loop_embed.weight)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    d,
                    cfg.n_heads,
                    kernel_size=cfg.conformer_kernel,
                    dropout=cfg.dropout,
                    use_qk_norm=cfg.use_qk_norm,
                    kv_stride=int(getattr(cfg, "audio_kv_stride", 1) or 1),
                )
                for _ in range(_n_blocks)
            ]
        )

    def _apply_spec_augment(self, mel: torch.Tensor, mel_mask: torch.Tensor) -> torch.Tensor:
        # Frequency masking only: time masks attack boundary cues directly.
        bsz, _t_len, n_mels = mel.shape
        out = mel.clone()
        if n_mels > 12:
            f_idx = torch.arange(n_mels, device=mel.device).view(1, 1, n_mels)
            for _ in range(2):
                fw = torch.randint(0, min(11, n_mels // 4 + 1), (bsz, 1, 1), device=mel.device)
                f0 = torch.randint(0, max(1, n_mels - 10), (bsz, 1, 1), device=mel.device)
                out = out.masked_fill((f_idx >= f0) & (f_idx < f0 + fw), 0.0)
        return out * mel_mask.unsqueeze(-1).to(out.dtype)

    def forward(
        self,
        mel: torch.Tensor,
        rms: torch.Tensor,
        mel_mask: torch.Tensor,
        *,
        return_boundary_features: bool = False,
        track_mean: torch.Tensor | None = None,
        track_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_valid = mel_mask.unsqueeze(-1).to(mel.dtype)
        _use_stats = bool(getattr(self.cfg, "use_track_norm", False)) and track_mean is not None and track_std is not None
        if bool(getattr(self.cfg, "use_track_norm", False)) and not _use_stats:
            # Fail-fast gate (parliament session-2 blocker): a hybrid
            # mel-z-norm + absolute-RMS input must never happen silently.
            raise ValueError(
                "use_track_norm=True but track_mean/track_std were not supplied; "
                "supply whole-track stats (collate_training_examples / "
                "_encode_audio_chunked compute them) or disable the flag."
            )
        if _use_stats:
            # Per-track stats (computed once over the whole track by the caller):
            # encode is invariant to chunk/window length, so chunked serving
            # has no normalization seams. Stats are per-batch-row constants.
            _tm = track_mean.to(device=mel.device, dtype=mel.dtype)
            _ts = track_std.to(device=mel.device, dtype=mel.dtype).clamp(min=1e-5)
            # Accept [B, M], [B, 1, M] or scalar-per-row [B]; normalize to [B, 1, M].
            if _tm.ndim == 1:
                _tm = _tm.view(-1, 1, 1) if _tm.shape[0] == mel.shape[0] else _tm.view(1, 1, -1)
            elif _tm.ndim == 2:
                _tm = _tm.unsqueeze(1)
            if _ts.ndim == 1:
                _ts = _ts.view(-1, 1, 1) if _ts.shape[0] == mel.shape[0] else _ts.view(1, 1, -1)
            elif _ts.ndim == 2:
                _ts = _ts.unsqueeze(1)
            mel_norm = ((mel - _tm) / _ts) * m_valid
        else:
            denom = m_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            mel_mean = (mel * m_valid).sum(dim=1, keepdim=True) / denom
            mel_var = (((mel - mel_mean) * m_valid) ** 2).sum(dim=1, keepdim=True) / denom
            mel_norm = ((mel - mel_mean) / torch.sqrt(mel_var + 1e-5)) * m_valid

        log_rms = torch.log1p(rms.clamp(min=0.0) * 100.0).unsqueeze(-1)
        if _use_stats:
            # Absolute log-RMS (no mean subtraction): keeps the energy-drop cue
            # that offset-into-pause boundaries rely on.
            rms_norm = log_rms * m_valid
        else:
            denom = m_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            r_mean = (log_rms * m_valid).sum(dim=1, keepdim=True) / denom
            r_var = (((log_rms - r_mean) * m_valid) ** 2).sum(dim=1, keepdim=True) / denom
            rms_norm = ((log_rms - r_mean) / torch.sqrt(r_var + 1e-5)) * m_valid

        mel_aug = (
            self._apply_spec_augment(mel_norm, mel_mask)
            if (self.training and self.cfg.use_spec_augment)
            else mel_norm
        )

        feats = [mel_aug, rms_norm]

        stem_in = torch.cat(feats, dim=-1).transpose(1, 2)
        if return_boundary_features:
            if bool(getattr(self.cfg, "concat_full_stem", False)):
                # Boundary features = FULL stem output (RF 9 frames ~90 ms)
                # instead of the first convolution only.
                x_full = self.stem(stem_in)
                hi_mask = mel_mask[:, : x_full.shape[-1]].unsqueeze(1).to(x_full.dtype)
                boundary_feats = (x_full * hi_mask).transpose(1, 2)
                x = x_full.transpose(1, 2)
                x = self.proj(x)
                # proj already applied below would double-apply; return path
                # sets x here and skips the shared proj via flag.
                _proj_done = True
            else:
                x_hi = self.stem[2](self.stem[1](self.stem[0](stem_in)))
                hi_mask = mel_mask[:, : x_hi.shape[-1]].unsqueeze(1).to(x_hi.dtype)
                boundary_feats = (x_hi * hi_mask).transpose(1, 2)
                x = self.stem[3:](x_hi).transpose(1, 2)
                _proj_done = False
        else:
            _proj_done = False
            x = self.stem(stem_in).transpose(1, 2)
            boundary_feats = None
        if not _proj_done:
            x = self.proj(x)

        t_out = x.shape[1]
        out_mask = mel_mask[:, :t_out].contiguous()
        if out_mask.shape[1] < t_out:
            out_mask = F.pad(out_mask, (0, t_out - out_mask.shape[1]), value=False)
        x = x * out_mask.unsqueeze(-1).to(x.dtype)

        use_ckpt = self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for _rep in range(self.loop_repeats):
            if self.loop_embed is not None:
                x = x + self.loop_embed.weight[_rep].view(1, 1, -1).to(x.dtype) * out_mask.unsqueeze(-1).to(x.dtype)
            for blk in self.blocks:
                if use_ckpt:
                    x = grad_checkpoint(
                        lambda inp, m=out_mask, b=blk: b(inp, m, attn_key_mask=m),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = blk(x, out_mask, attn_key_mask=out_mask)
        if return_boundary_features:
            return x, out_mask, boundary_feats
        return x, out_mask


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class _DepthwiseSepConvV7(nn.Module):
    """Residual depthwise-separable Conv1d block (padding-length invariant)."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        h = F.gelu(h)
        h = self.pw(h)
        return x + self.drop(h)


class BoundaryPatchDecoderV7(nn.Module):
    """Frame onset/offset heads plus a per-word local Conv1d boundary decoder."""

    def __init__(
        self,
        in_channels: int,
        *,
        hidden: int = 96,
        patch_radius_ms: float = 160.0,
        dropout: float = 0.1,
        patch_floor_index: bool = False,
        patch_p2_expectation: bool = False,
        patch_separate_heads: bool = False,
        patch_conf_features: bool = False,
    ) -> None:
        super().__init__()
        self._patch_floor_index = bool(patch_floor_index)
        self._patch_p2 = bool(patch_p2_expectation)
        self._patch_separate = bool(patch_separate_heads)
        self._patch_conf_feats = bool(patch_conf_features)
        if self._patch_conf_feats:
            self.conf_mlp = nn.Sequential(nn.Linear(6, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.hidden = int(hidden)
        self.patch_radius_ms = float(patch_radius_ms)
        self.in_proj = nn.Conv1d(in_channels, self.hidden, kernel_size=1)
        # Small 100 Hz frontend: sharpen local boundary evidence beyond the
        # two stem convolutions before the dilated trunk.
        self.frontend = nn.Sequential(
            _DepthwiseSepConvV7(self.hidden, dilation=1, dropout=dropout),
            _DepthwiseSepConvV7(self.hidden, dilation=2, dropout=dropout),
        )
        self.trunk = nn.Sequential(
            _DepthwiseSepConvV7(self.hidden, dilation=1, dropout=dropout),
            _DepthwiseSepConvV7(self.hidden, dilation=2, dropout=dropout),
            _DepthwiseSepConvV7(self.hidden, dilation=4, dropout=dropout),
        )
        self.onset_head = nn.Conv1d(self.hidden, 1, kernel_size=1)
        self.offset_head = nn.Conv1d(self.hidden, 1, kernel_size=1)
        self.type_emb = nn.Embedding(2, self.hidden)
        self.patch_in = nn.Conv1d(self.hidden, self.hidden, kernel_size=1)
        self.patch_blocks = nn.Sequential(
            _DepthwiseSepConvV7(self.hidden, dilation=1, dropout=dropout),
            _DepthwiseSepConvV7(self.hidden, dilation=2, dropout=dropout),
        )
        if bool(getattr(self, "_patch_separate", False)):
            self.patch_head = None
            self.patch_head_start = nn.Conv1d(self.hidden, 1, kernel_size=1)
            self.patch_head_end = nn.Conv1d(self.hidden, 1, kernel_size=1)
        else:
            self.patch_head = nn.Conv1d(self.hidden, 1, kernel_size=1)
            self.patch_head_start = nn.Conv1d(self.hidden, 1, kernel_size=1)
            self.patch_head_end = nn.Conv1d(self.hidden, 1, kernel_size=1)
        # Confidence MLP over patch-probability features (opt-in; built in
        # __init__ header when patch_conf_features=True — never overwritten).
        if not hasattr(self, "conf_mlp"):
            self.conf_mlp = None
        self.conf_gain = nn.Parameter(torch.ones(()))
        self.conf_bias = nn.Parameter(torch.zeros(()))
        for head in (self.onset_head, self.offset_head, self.patch_head,
                     self.patch_head_start, self.patch_head_end):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        nn.init.zeros_(self.type_emb.weight)

    def _gather_patch(
        self,
        feats: torch.Tensor,
        signal_mask: torch.Tensor,
        center: torch.Tensor,
        word_mask: torch.Tensor,
        frame_seconds: float,
        type_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather one masked patch per word; returns (patch [B,W,L,H], valid, offsets)."""

        bsz, t_frames, hidden = feats.shape
        n_words = center.shape[1]
        radius = max(1, int(round(self.patch_radius_ms / 1000.0 / frame_seconds)))
        offsets = torch.arange(
            -radius, radius + 1, device=feats.device, dtype=torch.float32
        )
        _fco_p = float(getattr(self, "_frame_center_offset", 0.5))
        _ctr = center.clamp(min=0.0) / frame_seconds
        if bool(getattr(self, "_patch_floor_index", False)):
            _base = torch.floor(_ctr - _fco_p + 0.5).long()
        else:
            _base = torch.round(_ctr - (_fco_p - 0.5)).long()
        idx = _base.unsqueeze(-1) + offsets.long().view(1, 1, -1)
        idx_clamped = idx.clamp(0, max(0, t_frames - 1))
        flat = idx_clamped.reshape(bsz, -1)
        frame_valid = torch.gather(signal_mask.long(), 1, flat).reshape(
            bsz, n_words, offsets.numel()
        )
        valid = (
            (idx >= 0)
            & (idx < t_frames)
            & frame_valid.bool()
            & word_mask.unsqueeze(-1).bool()
        )
        patch = torch.gather(
            feats, 1, flat.unsqueeze(-1).expand(-1, -1, hidden)
        ).reshape(bsz, n_words, offsets.numel(), hidden)
        patch = patch + self.type_emb.weight[type_id].view(1, 1, 1, hidden)
        patch = patch * valid.unsqueeze(-1).to(patch.dtype)
        return patch, valid, offsets

    def _patch_logits(
        self, patch: torch.Tensor
    ) -> torch.Tensor:
        """Shared patch encoder/head over patches stacked on the batch dim."""

        bsz, n_words, n_bins, hidden = patch.shape
        h = patch.permute(0, 1, 3, 2).reshape(bsz * n_words, hidden, n_bins)
        h = self.patch_in(h)
        h = self.patch_blocks(h)
        return self.patch_head(h).squeeze(1).reshape(bsz, n_words, n_bins)

    def _patch_logits_split(
        self, patch_s: torch.Tensor, patch_e: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Start/end patches through the shared trunk, separate final heads."""

        def _run(patch: torch.Tensor, head: torch.nn.Module) -> torch.Tensor:
            bsz, n_words, n_bins, hidden = patch.shape
            h = patch.permute(0, 1, 3, 2).reshape(bsz * n_words, hidden, n_bins)
            h = self.patch_in(h)
            h = self.patch_blocks(h)
            return head(h).squeeze(1).reshape(bsz, n_words, n_bins)

        return _run(patch_s, self.patch_head_start), _run(patch_e, self.patch_head_end)

    def _finish_patch(
        self,
        logits: torch.Tensor,
        valid: torch.Tensor,
        center: torch.Tensor,
        offsets: torch.Tensor,
        frame_seconds: float,
    ) -> dict[str, torch.Tensor]:
        masked = logits.float().masked_fill(~valid, -1e4)
        probs = F.softmax(masked, dim=-1)
        if bool(getattr(self, "_patch_p2", False)):
            _p2 = probs * probs
            _p2 = _p2 / _p2.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            rel_sec = (_p2 * offsets).sum(dim=-1) * frame_seconds
        else:
            rel_sec = (probs * offsets).sum(dim=-1) * frame_seconds
        pred = (center.clamp(min=0.0) + rel_sec).clamp(min=0.0)
        return {
            "logits": logits,
            "valid": valid,
            "probs": probs,
            "pred": pred,
            "offsets": offsets,
        }

    def encode_trunk(
        self,
        signal: torch.Tensor,
        signal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared 100 Hz frontend + trunk pass; returns (feats, onset_logits, offset_logits)."""
        x = self.in_proj(signal.transpose(1, 2))
        x = self.frontend(x)
        x = self.trunk(x)
        x = x * signal_mask.unsqueeze(1).to(x.dtype)
        onset_logits = self.onset_head(x).squeeze(1)
        offset_logits = self.offset_head(x).squeeze(1)
        feats = x.transpose(1, 2)
        return feats, onset_logits, offset_logits

    def forward(
        self,
        *,
        signal: torch.Tensor,
        signal_mask: torch.Tensor,
        start_center: torch.Tensor,
        end_center: torch.Tensor,
        word_mask: torch.Tensor,
        frame_seconds: float,
        track_durations: torch.Tensor,
        cached_trunk: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, t_frames, _ = signal.shape
        if cached_trunk is not None:
            feats, onset_logits, offset_logits = cached_trunk
        else:
            feats, onset_logits, offset_logits = self.encode_trunk(signal, signal_mask)

        # Start and end patches share one batched encoder pass (2x words on
        # the batch dim) instead of two sequential conv stacks.
        patch_s, valid_s, offsets = self._gather_patch(
            feats, signal_mask, start_center, word_mask, frame_seconds, 0
        )
        patch_e, valid_e, _ = self._gather_patch(
            feats, signal_mask, end_center, word_mask, frame_seconds, 1
        )
        if bool(getattr(self, "_patch_separate", False)):
            _ls, _le = self._patch_logits_split(patch_s, patch_e)
            start = self._finish_patch(_ls, valid_s, start_center, offsets, frame_seconds)
            end = self._finish_patch(_le, valid_e, end_center, offsets, frame_seconds)
        else:
            both = torch.cat([patch_s, patch_e], dim=0)
            logits_both = self._patch_logits(both)
            n_half = start_center.shape[0]
            start = self._finish_patch(
                logits_both[:n_half], valid_s, start_center, offsets, frame_seconds
            )
            end = self._finish_patch(
                logits_both[n_half:], valid_e, end_center, offsets, frame_seconds
            )
        max_dur = track_durations.unsqueeze(-1).clamp(min=0.05)
        pred_start = torch.minimum(start["pred"], max_dur - 0.02)
        pred_end = torch.minimum(
            torch.maximum(end["pred"], pred_start + 0.02), max_dur
        )

        p_start = start["probs"].max(dim=-1).values.clamp(1e-4, 1.0 - 1e-4)
        p_end = end["probs"].max(dim=-1).values.clamp(1e-4, 1.0 - 1e-4)
        peak_logit = torch.log(p_start) - torch.log1p(-p_start)
        peak_logit = peak_logit + torch.log(p_end) - torch.log1p(-p_end)
        conf_logit = self.conf_gain * peak_logit + self.conf_bias
        if bool(getattr(self, "_patch_conf_feats", False)) and self.conf_mlp is not None:
            _off = offsets.to(start["probs"].dtype)
            def _feats(pr: torch.Tensor, ctr: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
                _maxp = pr.max(dim=-1).values
                _ent = -(pr.clamp(min=1e-9) * pr.clamp(min=1e-9).log()).sum(dim=-1)
                _edge = pr[..., 0] + pr[..., -1]
                _std = torch.sqrt((pr * (_off - (pr * _off).sum(dim=-1, keepdim=True)) ** 2).sum(dim=-1))
                _peak_off = (pred - ctr).abs() / max(frame_seconds, 1e-6)
                return torch.stack([_maxp, _ent, _edge, _std, _peak_off.clamp(max=64.0) / 16.0, torch.ones_like(_maxp)], dim=-1)
            _fs = _feats(start["probs"], start_center, start["pred"])
            _fe = _feats(end["probs"], end_center, end["pred"])
            conf_logit = conf_logit + self.conf_mlp(0.5 * (_fs + _fe).to(self.conf_mlp[0].weight.dtype)).squeeze(-1)

        return {
            "pred_word_start": pred_start,
            "pred_word_end": pred_end,
            "pred_word_conf_logit": conf_logit,
            "v7_frame_onset_logits": onset_logits,
            "v7_frame_offset_logits": offset_logits,
            "v7_patch_start_logits": start["logits"],
            "v7_patch_end_logits": end["logits"],
            "v7_patch_start_valid": start["valid"],
            "v7_patch_end_valid": end["valid"],
            "v7_patch_center_start": start_center,
            "v7_patch_center_end": end_center,
            "v7_patch_offsets_frames": start["offsets"],
            "v7_patch_frame_seconds": start_center.new_tensor(frame_seconds),
            "trunk_cache": (feats, onset_logits, offset_logits),
        }


class VeyLrcAlignerV7(_AlignerCore):
    """Alignment core + independent windows + 100 Hz local boundary decoder."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__(cfg)
        cfg = self.cfg
        d = int(cfg.d_model)
        # V5 builds ``audio_signal`` as d encoder features plus 4 sigmoid
        # channels (word-boundary x2, vocal, bg) in both 100 Hz modes.
        # concat_full_stem appends a second d-wide stem block.
        signal_channels = (2 * d + 4) if bool(getattr(cfg, "concat_full_stem", False)) else d + 4
        self.boundary_decoder = BoundaryPatchDecoderV7(
            signal_channels,
            hidden=int(getattr(cfg, "v7_boundary_hidden", 96) or 96),
            patch_radius_ms=float(getattr(cfg, "v7_patch_radius_ms", 160.0)),
            dropout=float(cfg.dropout),
            patch_floor_index=bool(getattr(cfg, "v7_patch_floor_index", False)),
            patch_p2_expectation=bool(getattr(cfg, "v7_patch_p2_expectation", False)),
            patch_separate_heads=bool(getattr(cfg, "v7_patch_separate_heads", False)),
            patch_conf_features=bool(getattr(cfg, "v7_patch_conf_features", False)),
        )
        self.boundary_decoder._frame_center_offset = float(getattr(cfg, "frame_center_offset", 0.5))

    def forward_from_encoded(
        self,
        *,
        audio_feats: torch.Tensor,
        frame_mask: torch.Tensor,
        boundary_feats: torch.Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        """Decode pre-encoded audio (long-audio chunk stitching path)."""

        for key in (
            "state",
            "step",
            "clean_mel",
            "mel",
            "mel_mask",
            "gold_word_start",
            "gold_word_end",
            "word_has_timing",
            "syl_mask",
        ):
            kwargs.pop(key, None)
        return_intermediates = bool(kwargs.pop("return_intermediates", False))
        return self.forward_from_audio_feats(
            audio_feats=audio_feats,
            frame_mask=frame_mask,
            boundary_feats=boundary_feats,
            return_intermediates=return_intermediates,
            **kwargs,
        )

    def forward_from_audio_feats(
        self,
        *,
        audio_feats: torch.Tensor,
        frame_mask: torch.Tensor,
        language_ids: torch.Tensor,
        word_bytes: torch.Tensor,
        word_byte_mask: torch.Tensor,
        word_mask: torch.Tensor,
        word_script: torch.Tensor,
        word_line_idx: torch.Tensor,
        line_mask: torch.Tensor,
        word_syllables: torch.Tensor | None = None,
        word_agent: torch.Tensor | None = None,
        gold_line_start: torch.Tensor | None = None,
        gold_line_end: torch.Tensor | None = None,
        gold_line_has_timing: torch.Tensor | None = None,
        use_gold_line_windows: bool = False,
        boundary_feats: torch.Tensor | None = None,
        return_intermediates: bool = False,
        track_mean: torch.Tensor | None = None,
        track_std: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = super().forward_from_audio_feats(
            audio_feats=audio_feats,
            frame_mask=frame_mask,
            language_ids=language_ids,
            word_bytes=word_bytes,
            word_byte_mask=word_byte_mask,
            word_mask=word_mask,
            word_script=word_script,
            word_line_idx=word_line_idx,
            line_mask=line_mask,
            word_syllables=word_syllables,
            word_agent=word_agent,
            gold_line_start=gold_line_start,
            gold_line_end=gold_line_end,
            gold_line_has_timing=gold_line_has_timing,
            use_gold_line_windows=use_gold_line_windows,
            boundary_feats=boundary_feats,
            return_intermediates=True,
        )
        # Stage-2 coarse spans (the v5 5-point refiner is not constructed).
        coarse_start = out["pred_word_start"]
        coarse_end = out["pred_word_end"]
        _jit_ms = float(getattr(self.cfg, "v7_patch_center_jitter_ms", 0.0) or 0.0)
        _clean_s, _clean_e = coarse_start, coarse_end
        if self.training and _jit_ms > 0.0:
            _jit = (_jit_ms / 1000.0) * (2.0 * torch.rand_like(coarse_start) - 1.0)
            _jit_e = (_jit_ms / 1000.0) * (2.0 * torch.rand_like(coarse_end) - 1.0)
            coarse_start = (coarse_start + _jit * word_mask.to(coarse_start.dtype)).clamp(min=0.0)
            coarse_end = (coarse_end + _jit_e * word_mask.to(coarse_end.dtype)).clamp(min=0.0)
            # pre_refine_* metrics/loss targets stay on the CLEAN coarse spans;
            # only the patch decoder sees jittered centers.
            out["pre_refine_word_start"] = _clean_s
            out["pre_refine_word_end"] = _clean_e
        else:
            out["pre_refine_word_start"] = coarse_start
            out["pre_refine_word_end"] = coarse_end

        signal = out["audio_signal"]
        # Encoder runs at 100 Hz: the signal is already on the decoder grid.
        hi_len = int(frame_mask.shape[1])
        expected_channels = self.boundary_decoder.in_proj.in_channels
        if signal.shape[-1] < expected_channels:
            # Pad a narrower stitched signal so the decoder input width holds.
            signal = torch.cat(
                [
                    signal,
                    signal.new_zeros(
                        signal.shape[0],
                        signal.shape[1],
                        expected_channels - signal.shape[-1],
                    ),
                ],
                dim=-1,
            )
        if signal.shape[1] != hi_len:
            signal = F.interpolate(
                signal.transpose(1, 2),
                size=hi_len,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        hi_mask = frame_mask
        if hi_mask.shape[1] > hi_len:
            hi_mask = hi_mask[:, :hi_len]
        elif hi_mask.shape[1] < hi_len:
            hi_mask = F.pad(hi_mask, (0, hi_len - hi_mask.shape[1]), value=False)
        signal = signal * hi_mask.unsqueeze(-1).to(signal.dtype)
        frame_seconds_hi = float(self.cfg.frame_seconds)
        track_durations = (
            frame_mask.sum(dim=-1).to(torch.float32) * float(self.cfg.frame_seconds)
        )
        decoded = self.boundary_decoder(
            signal=signal,
            signal_mask=hi_mask,
            start_center=coarse_start,
            end_center=coarse_end,
            word_mask=word_mask,
            frame_seconds=frame_seconds_hi,
            track_durations=track_durations,
        )
        # Inference-only refinement loop (test-time compute): re-center the
        # patches on the decoded spans with 0.5 damping and decode again.
        # Training always runs a single pass, so train/inference graphs differ
        # only by this extra centering, never by learned behavior.
        _refine_iters = int(getattr(self.cfg, "inference_refine_iters", 0) or 0)
        if not self.training and _refine_iters > 0:
            _trunk_cache = decoded.get("trunk_cache")
            _cur_s, _cur_e = coarse_start, coarse_end
            for _ in range(_refine_iters):
                _mx = track_durations.unsqueeze(-1).clamp(min=0.05)
                _ps = torch.minimum(decoded["pred_word_start"], _mx - 0.02)
                _pe = torch.minimum(
                    torch.maximum(decoded["pred_word_end"], _ps + 0.02), _mx
                )
                _cur_s = 0.5 * (_cur_s + _ps)
                _cur_e = 0.5 * (_cur_e + _pe)
                decoded = self.boundary_decoder(
                    signal=signal,
                    signal_mask=hi_mask,
                    start_center=_cur_s,
                    end_center=_cur_e,
                    word_mask=word_mask,
                    frame_seconds=frame_seconds_hi,
                    track_durations=track_durations,
                    cached_trunk=_trunk_cache,
                )
        decoded.pop("trunk_cache", None)
        max_dur = track_durations.unsqueeze(-1).clamp(min=0.05)
        pred_start = torch.minimum(decoded["pred_word_start"], max_dur - 0.02)
        pred_end = torch.minimum(
            torch.maximum(decoded["pred_word_end"], pred_start + 0.02), max_dur
        )
        out.update(decoded)
        out["pred_word_start"] = pred_start
        out["pred_word_end"] = pred_end
        out["pred_word_conf_logit"] = decoded["pred_word_conf_logit"]
        out["v7_hi_mask"] = hi_mask

        out.pop("refine_delta", None)
        out.pop("frame_bg_logit", None)
        out.pop("trunk_cache", None)
        if not return_intermediates:
            for key in ("word_state", "audio_signal", "refine_frame_seconds"):
                out.pop(key, None)
        return out

    def forward(
        self,
        *,
        mel: torch.Tensor,
        rms: torch.Tensor,
        mel_mask: torch.Tensor,
        language_ids: torch.Tensor,
        word_bytes: torch.Tensor,
        word_byte_mask: torch.Tensor,
        word_mask: torch.Tensor,
        word_script: torch.Tensor,
        word_line_idx: torch.Tensor,
        line_mask: torch.Tensor,
        word_syllables: torch.Tensor | None = None,
        word_agent: torch.Tensor | None = None,
        gold_line_start: torch.Tensor | None = None,
        gold_line_end: torch.Tensor | None = None,
        gold_line_has_timing: torch.Tensor | None = None,
        use_gold_line_windows: bool = False,
        track_mean: torch.Tensor | None = None,
        track_std: torch.Tensor | None = None,
        return_intermediates: bool = False,
        **v6_ignored: object,
    ) -> dict[str, torch.Tensor]:
        # Accept and ignore v6-only call kwargs (state/step/clean_mel/...);
        # v7 has no sequential state, flow, denoise or syllable path.
        return super().forward(
            mel=mel,
            rms=rms,
            mel_mask=mel_mask,
            language_ids=language_ids,
            word_bytes=word_bytes,
            word_byte_mask=word_byte_mask,
            word_mask=word_mask,
            word_script=word_script,
            word_line_idx=word_line_idx,
            line_mask=line_mask,
            word_syllables=word_syllables,
            word_agent=word_agent,
            gold_line_start=gold_line_start,
            gold_line_end=gold_line_end,
            gold_line_has_timing=gold_line_has_timing,
            use_gold_line_windows=use_gold_line_windows,
            track_mean=track_mean,
            track_std=track_std,
            return_intermediates=return_intermediates,
        )


def _patch_targets(
    centers: torch.Tensor,
    gold: torch.Tensor,
    offsets_frames: torch.Tensor,
    frame_seconds: torch.Tensor,
    valid: torch.Tensor,
    *,
    sigma_frames: float,
) -> torch.Tensor:
    """Discrete Gaussian target over a patch's frame offsets."""

    rel = (gold.float() - centers.float().detach()) / frame_seconds.float().clamp(min=1e-6)
    # The local patch cannot represent a boundary outside its +/- radius. Clamp
    # the Gaussian centre to the nearest patch edge so an early, badly-centred
    # coarse estimate still produces a useful edge-ward gradient instead of an
    # all-zero target.
    rel = rel.clamp(
        min=offsets_frames[0] if offsets_frames.numel() else 0.0,
        max=offsets_frames[-1] if offsets_frames.numel() else 0.0,
    )
    dist = offsets_frames.view(1, 1, -1) - rel.unsqueeze(-1)
    target = torch.exp(-0.5 * (dist / float(sigma_frames)) ** 2)
    target = target * valid.float()
    return target / target.sum(dim=-1, keepdim=True).clamp(min=1e-6)


def compute_alignment_losses_v7(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    alignment_scale: float = 1.0,
    adaptive_sigma: bool = False,
    adaptive_sigma_mode: str = "fixed",
    fast_loss: bool = False,
    v7_boundary_frame_weight: float = 0.35,
    v7_boundary_patch_weight: float = 0.5,
    v7_coarse_span_weight: float = 0.25,
    v7_patch_sigma_frames: float = 1.5,
    v7_scale_with_stage1: bool = False,
    v7_frame_bce_positive_norm: bool = False,
    v7_final_span_weight: float = 0.0,
    v7_syllable_aux_weight: float = 0.0,
    **kwargs: object,
) -> tuple[torch.Tensor, dict[str, float]]:
    """v5 line/word/presence objective + v7 100 Hz boundary terms.

    ``alignment_scale`` scales the v7 Stage-3 boundary terms during stage-1
    warmup when ``v7_scale_with_stage1=True``; the core line/word alignment
    objective stays at unit scale so loss is directly comparable across epochs.
    """

    _fco_kw = kwargs.get("frame_center_offset", 0.5)
    del kwargs  # unknown loss kwargs are ignored (trainer compatibility).
    _v7_scale = float(alignment_scale) if v7_scale_with_stage1 else 1.0
    base_loss, metrics = _core_alignment_losses(
        out,
        batch,
        fast_loss=fast_loss,
        adaptive_sigma=adaptive_sigma,
        adaptive_sigma_mode=adaptive_sigma_mode,
    )
    total = base_loss
    metric_tensors: dict[str, torch.Tensor] = {}
    device = total.device
    word_valid = batch["word_has_timing"] & batch["word_mask"]
    word_f = word_valid.float()
    word_denom = word_f.sum().clamp(min=1.0)

    # Pause-adjacent boundaries (word->pause junctions measured worst) have
    # weak acoustic evidence; upweight their start/end terms x3.
    gold_s = batch["word_start"].float()
    gold_e = batch["word_end"].float()
    next_start = torch.full_like(gold_s, 1e4)
    if gold_s.shape[1] > 1:
        next_start[:, :-1] = gold_s[:, 1:]
    prev_end = torch.zeros_like(gold_e)
    if gold_e.shape[1] > 1:
        prev_end[:, 1:] = gold_e[:, :-1]
    pause_start_w = 1.0 + 2.0 * (((gold_s - prev_end) > 0.4) & word_valid).float()
    pause_end_w = 1.0 + 2.0 * (((next_start - gold_e) > 0.4) & word_valid).float()
    # Short/fast words drown in the mean loss; upweight by inverse duration.
    dur_w = (0.30 / (gold_e - gold_s).clamp(min=0.05)).clamp(0.7, 2.0)
    pause_start_w = (pause_start_w * dur_w).clamp(max=4.0)
    pause_end_w = (pause_end_w * dur_w).clamp(max=4.0)
    word_w = word_f * 0.5 * (pause_start_w + pause_end_w)
    word_denom_w = word_w.sum().clamp(min=1.0)

    start_l1 = F.smooth_l1_loss(
        out["pre_refine_word_start"], batch["word_start"], reduction="none", beta=0.04
    )
    end_l1 = F.smooth_l1_loss(
        out["pre_refine_word_end"], batch["word_end"], reduction="none", beta=0.04
    )
    coarse_span = ((start_l1 * pause_start_w + end_l1 * pause_end_w) * word_f).sum() / word_denom_w
    total = total + _v7_scale * float(v7_coarse_span_weight) * coarse_span
    metric_tensors["v7_coarse_span_l1"] = coarse_span.detach()

    hi_mask = out["v7_hi_mask"].bool()
    frame_seconds_hi = out["v7_patch_frame_seconds"].float()
    t_hi = out["v7_frame_onset_logits"].shape[1]
    _fco_loss = float(_fco_kw) if isinstance(_fco_kw, (int, float)) else 0.5
    hi_times = (
        torch.arange(t_hi, device=device, dtype=torch.float32) + _fco_loss
    ) * frame_seconds_hi.clamp(min=1e-6)
    sigma = 0.02
    dist_s = hi_times.view(1, 1, -1) - batch["word_start"].float().unsqueeze(-1)
    dist_e = hi_times.view(1, 1, -1) - batch["word_end"].float().unsqueeze(-1)
    target_s = torch.exp(-0.5 * (dist_s / sigma) ** 2) * word_f.unsqueeze(-1)
    target_e = torch.exp(-0.5 * (dist_e / sigma) ** 2) * word_f.unsqueeze(-1)
    target_s = target_s.max(dim=1).values * hi_mask.float()
    target_e = target_e.max(dim=1).values * hi_mask.float()
    weight = 1.0 + 8.0 * target_s
    bce_s = F.binary_cross_entropy_with_logits(
        out["v7_frame_onset_logits"].float(), target_s, reduction="none"
    )
    if v7_frame_bce_positive_norm:
        onset_loss = (bce_s * weight * hi_mask).sum() / (weight * hi_mask).sum().clamp(min=1.0)
    else:
        onset_loss = (bce_s * weight * hi_mask).sum() / hi_mask.float().sum().clamp(min=1.0)
    weight_e = 1.0 + 8.0 * target_e
    # Offset evidence into a following pause: upweight frames just after
    # pause-adjacent word ends so the offset head learns the energy drop.
    ht = hi_times.view(1, 1, -1)
    after_end = (ht > gold_e.unsqueeze(-1)) & (ht <= gold_e.unsqueeze(-1) + 0.3)
    pause_frames = (after_end & (pause_end_w.unsqueeze(-1) > 1.0)).any(dim=1)
    weight_e = weight_e * torch.where(pause_frames, 3.0, 1.0)
    bce_e = F.binary_cross_entropy_with_logits(
        out["v7_frame_offset_logits"].float(), target_e, reduction="none"
    )
    if v7_frame_bce_positive_norm:
        offset_loss = (bce_e * weight_e * hi_mask).sum() / (weight_e * hi_mask).sum().clamp(min=1.0)
    else:
        offset_loss = (bce_e * weight_e * hi_mask).sum() / hi_mask.float().sum().clamp(min=1.0)
    total = total + _v7_scale * float(v7_boundary_frame_weight) * (onset_loss + offset_loss)
    metric_tensors["v7_onset_bce"] = onset_loss.detach()
    metric_tensors["v7_offset_bce"] = offset_loss.detach()

    patch_offsets = out["v7_patch_offsets_frames"].float()
    sigma_frames = float(v7_patch_sigma_frames)
    start_valid = out["v7_patch_start_valid"].bool()
    end_valid = out["v7_patch_end_valid"].bool()
    start_target = _patch_targets(
        out["v7_patch_center_start"],
        batch["word_start"],
        patch_offsets,
        frame_seconds_hi,
        start_valid,
        sigma_frames=sigma_frames,
    )
    end_target = _patch_targets(
        out["v7_patch_center_end"],
        batch["word_end"],
        patch_offsets,
        frame_seconds_hi,
        end_valid,
        sigma_frames=sigma_frames,
    )
    start_logp = F.log_softmax(
        out["v7_patch_start_logits"].float().masked_fill(~start_valid, -1e4), dim=-1
    )
    end_logp = F.log_softmax(
        out["v7_patch_end_logits"].float().masked_fill(~end_valid, -1e4), dim=-1
    )
    start_ce = -(start_target * start_logp).sum(dim=-1)
    end_ce = -(end_target * end_logp).sum(dim=-1)
    patch_ce = ((start_ce * pause_start_w + end_ce * pause_end_w) * word_f).sum() / word_denom_w
    total = total + _v7_scale * float(v7_boundary_patch_weight) * patch_ce
    metric_tensors["v7_patch_ce"] = patch_ce.detach()
    with torch.no_grad():
        # Metric follows the ACTUAL decoded spans (p2/floor-aware), not a
        # re-derived plain expectation.
        pred_s = out["pred_word_start"].float()
        pred_e = out["pred_word_end"].float()
        bnd_mae = 0.5 * (
            (pred_s - batch["word_start"].float()).abs()
            + (pred_e - batch["word_end"].float()).abs()
        )
        metric_tensors["v7_boundary_mae_ms"] = (
            (bnd_mae * word_f).sum() / word_denom * 1000.0
        ).detach()

    if float(v7_final_span_weight) > 0.0 and "pred_word_start" in out:
        _fs_l1 = F.smooth_l1_loss(out["pred_word_start"], batch["word_start"], reduction="none", beta=0.04)
        _fe_l1 = F.smooth_l1_loss(out["pred_word_end"], batch["word_end"], reduction="none", beta=0.04)
        _fspan = ((_fs_l1 * pause_start_w + _fe_l1 * pause_end_w) * word_f).sum() / word_denom_w
        total = total + _v7_scale * float(v7_final_span_weight) * _fspan
        metric_tensors["v7_final_span_l1"] = _fspan.detach()

    if float(v7_syllable_aux_weight) > 0.0 and "syl_start" in batch and "word_has_syllable_timing" in batch:
        _syl_valid = batch["word_has_syllable_timing"].bool() & batch["word_mask"]
        if bool(_syl_valid.any()):
            _st = batch["syl_start"].float()  # [B, W, S]
            _sv = _syl_valid.unsqueeze(-1) & batch["syl_mask"].bool() & (_st >= 0)
            _d = hi_times.view(1, 1, 1, -1) - _st.unsqueeze(-1)
            _tgt = torch.exp(-0.5 * (_d / 0.02) ** 2) * _sv.unsqueeze(-1).float()
            _tgt = _tgt.amax(dim=(1, 2)) * hi_mask.float()
            _wb = _tgt > 0.05
            _w = 1.0 + 8.0 * _tgt
            _bce = F.binary_cross_entropy_with_logits(out["v7_frame_onset_logits"].float(), _tgt, reduction="none")
            if v7_frame_bce_positive_norm:
                _aux = (_bce * _w * hi_mask).sum() / (_w * hi_mask).sum().clamp(min=1.0)
            else:
                _aux = (_bce * _w * hi_mask).sum() / hi_mask.float().sum().clamp(min=1.0)
            total = total + _v7_scale * float(v7_syllable_aux_weight) * _aux
            metric_tensors["v7_syl_aux_bce"] = _aux.detach()

    metric_tensors["loss"] = total.detach()
    keys = list(metric_tensors.keys())
    vals = torch.stack([metric_tensors[k].float() for k in keys]).cpu().tolist()
    metrics.update({k: round(float(v), 4) for k, v in zip(keys, vals, strict=True)})
    return total, metrics


# Single public names: this module is the whole model now.
VeyLrcAligner = VeyLrcAlignerV7
compute_alignment_losses = compute_alignment_losses_v7

__all__ = [
    "BoundaryPatchDecoderV7",
    "VeyLrcAligner",
    "VeyLrcAlignerV7",
    "compute_alignment_losses",
    "compute_alignment_losses_v7",
]
