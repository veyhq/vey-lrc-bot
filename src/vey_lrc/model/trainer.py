"""CLI-only PyTorch trainer & evaluator for vey-lrc using per-batch streaming audio."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import random
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..config import Layout, safe_name
from ..lifecycle import release_memory
from ..local_loader import BatchAudioSample, LocalManifestLoader
from .network import ModelConfig, VeyLrcAligner, compute_alignment_losses
from .tokenizer import MultilingualLyricTokenizer, TokenizedLyrics

# Suppress torch._dynamo / inductor / CUDA graphs verbose logs & compilation failures (fallback to eager)
logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
logging.getLogger("torch._inductor").setLevel(logging.ERROR)
logging.getLogger("torch.cuda.graphs").setLevel(logging.ERROR)
if hasattr(torch, "_dynamo"):
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.verbose = False

# Suppress CUDA Graph warnings
warnings.filterwarnings("ignore", message=".*CUDA Graph is empty.*")
warnings.filterwarnings("ignore", message=".*attempted to be captured on wrong.*")

try:
    from safetensors.torch import load_file as safetensors_load
    from safetensors.torch import save_file as safetensors_save

    _HAS_SAFETENSORS = True
except Exception:
    _HAS_SAFETENSORS = False


@dataclass
class TrainConfig:
    """Training hyperparameters tuned for RTX 4060 8 GB VRAM."""

    epochs: int = 10
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    lr_linear_decay_to: float = 0.0
    max_window_seconds: float = 30.0
    max_windows_per_track: int = 2
    # Validation-only window cap. 0 means "score every window" so the val
    # protocol does not silently switch to the first N windows of each track.
    eval_windows_per_track: int = 0
    stride_ratio: float = 0.9
    hop_seconds: float = 160.0 / 16000.0
    allow_ytdlp_audio: bool = False
    loader_workers: int = 12
    prefetch_batches: int = 4
    teacher_force_line_prob: float = 0.5
    max_batches_per_epoch: int | None = None
    max_val_batches: int | None = None
    amp: bool = True
    seed: int = 42
    device: str = "auto"
    run_name: str = "vey-lrc-base"
    checkpoint_every_steps: int = 200
    keep_checkpoints: int = 5
    auto_resume: bool = True
    audio_pack: str | None = None
    window_pack: str | None = None

    stage1_epochs: int = 0
    stage1_alignment_scale: float = 0.25
    ema_decay: float = 0.999
    early_stop_patience: int = 0
    window_block_shuffle: bool = True
    compile: bool = False
    compile_mode: str = "reduce-overhead"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _crop_sample_windows(
    sample: BatchAudioSample,
    tokenizer: MultilingualLyricTokenizer,
    *,
    max_window_seconds: float,
    stride_ratio: float = 0.9,
    max_windows: int = 0,
    mel_fps: float = 100.0,
    rng: np.random.Generator | None = None,
    fixed_windows: bool = False,
) -> list[tuple]:
    """Slice long songs into windows fitting 8 GB VRAM cleanly.

    When ``fixed_windows`` is True (v6 fallback without a precomputed
    WindowPack), cuts fixed ``max_window_seconds`` (12.8 s) chunks at
    ``stride_ratio * max_window_seconds`` hop (50% overlap) and pads/masks
    every window to identical frame length.
    """

    mel = np.asarray(sample.features["log_mel"], dtype=np.float32)
    rms = np.asarray(sample.features["rms"], dtype=np.float32)
    total_frames = mel.shape[0]
    total_sec = total_frames / mel_fps

    tok = tokenizer.encode_lyrics_dict(sample.lyrics)
    if tok.num_lines == 0 or total_frames == 0:
        return []

    if fixed_windows:
        from ..window_pack import slice_track_to_fixed_windows

        win_frames = max(16, int(round(max_window_seconds * mel_fps)))
        hop_frames = max(8, int(round(win_frames * max(0.2, min(1.0, stride_ratio)))))
        raw_wins = slice_track_to_fixed_windows(
            sample_id=sample.sample_id,
            split=sample.split,
            track_index=0,
            features=sample.features,
            lyrics=sample.lyrics,
            tokenizer=tokenizer,
            window_frames=win_frames,
            hop_frames=hop_frames,
        )
        out_fixed: list[tuple] = []
        for _meta, arrs in raw_wins:
            if max_windows > 0 and len(out_fixed) >= max_windows:
                break
            mel_w = np.asarray(arrs["log_mel"], dtype=np.float32)
            rms_w = np.asarray(arrs["rms"], dtype=np.float32)
            mask_w = np.asarray(arrs["mel_mask"], dtype=np.bool_)
            out_fixed.append((mel_w, rms_w, arrs, mask_w))
        return out_fixed

    def _make(f0: int, f1: int, tok: TokenizedLyrics) -> tuple:
        return (mel[f0:f1], rms[f0:f1], tok)

    if total_sec <= max_window_seconds or not any(ln.start is not None for ln in tok.lines):
        cap_frames = min(total_frames, int(max_window_seconds * mel_fps))
        return [_make(0, cap_frames, tok)]

    lines_payload = sample.lyrics.get("lines") or []
    lang = sample.lyrics.get("language")
    fmt = str(sample.lyrics.get("format") or "").lower()
    has_bg = bool(sample.lyrics.get("has_background_vocals")) or fmt == "ttml"

    timed_lines: list[tuple[float, float, dict[str, Any]]] = []
    for raw_ln in lines_payload:
        ls = raw_ln.get("start")
        if ls is None:
            continue
        ls_f = max(0.0, float(ls))
        le = raw_ln.get("end")
        le_f = float(le) if le is not None else ls_f + 2.0
        le_f = min(total_sec, max(ls_f + 0.04, le_f))
        if ls_f >= total_sec - 0.1:
            continue
        timed_lines.append((ls_f, le_f, raw_ln))

    if not timed_lines:
        cap_frames = min(total_frames, int(max_window_seconds * mel_fps))
        return [_make(0, cap_frames, tok)]

    windows: list[tuple[np.ndarray, np.ndarray, TokenizedLyrics]] = []
    n_timed = len(timed_lines)
    idx = 0
    step_overlap = max(0.0, 1.0 - max(0.2, min(1.0, stride_ratio)))

    while idx < n_timed:
        ls0, le0, _ = timed_lines[idx]
        win_start = max(0.0, ls0 - 0.30)
        max_win_end = min(total_sec, win_start + max_window_seconds)

        # Greedily pack complete consecutive lines inside [win_start, max_win_end].
        end_idx = idx
        cur_end = min(max_win_end, le0)
        while end_idx + 1 < n_timed:
            nls, nle, _ = timed_lines[end_idx + 1]
            if nle <= max_win_end - 0.20:
                end_idx += 1
                cur_end = max(cur_end, nle)
            else:
                break

        win_end = min(total_sec, max(cur_end + 0.35, win_start + 1.0), max_win_end)
        f0 = max(0, int(round(win_start * mel_fps)))
        f1 = min(total_frames, int(round(win_end * mel_fps)))
        actual_start = f0 / mel_fps
        actual_dur = (f1 - f0) / mel_fps

        if f1 - f0 >= 10:
            sub_lines: list[dict[str, Any]] = []
            for j in range(idx, end_idx + 1):
                ls_f, le_f, raw_ln = timed_lines[j]
                if ls_f >= actual_start + actual_dur - 0.05:
                    continue
                cloned: dict[str, Any] = {
                    "text": raw_ln.get("text", ""),
                    "start": round(max(0.0, ls_f - actual_start), 4),
                    "end": round(max(0.02, min(actual_dur, le_f - actual_start)), 4),
                }
                for opt_k in ("role", "agent", "song_part"):
                    if raw_ln.get(opt_k):
                        cloned[opt_k] = raw_ln[opt_k]
                if raw_ln.get("is_background"):
                    cloned["is_background"] = True
                raw_children = raw_ln.get("children") or []
                if raw_children:
                    shifted_children = []
                    for ch in raw_children:
                        cs = ch.get("start")
                        ce = ch.get("end")
                        cs_s = round(max(0.0, min(actual_dur - 0.01, float(cs) - actual_start)), 4) if cs is not None else None
                        ce_s = round(max((cs_s or 0.0) + 0.01, min(actual_dur, float(ce) - actual_start)), 4) if ce is not None else None
                        ch_dict: dict[str, Any] = {
                            "text": ch.get("text", ""),
                            "start": cs_s,
                            "end": ce_s,
                        }
                        for opt_k in ("role", "agent", "song_part"):
                            if ch.get(opt_k):
                                ch_dict[opt_k] = ch[opt_k]
                        if ch.get("is_background"):
                            ch_dict["is_background"] = True
                        raw_syls = ch.get("children") or []
                        if raw_syls:
                            shifted_syls = []
                            for sy in raw_syls:
                                ss = sy.get("start")
                                se = sy.get("end")
                                ss_s = round(max(0.0, min(actual_dur - 0.005, float(ss) - actual_start)), 4) if ss is not None else None
                                se_s = round(max((ss_s or 0.0) + 0.005, min(actual_dur, float(se) - actual_start)), 4) if se is not None else None
                                shifted_syls.append(
                                    {
                                        "text": sy.get("text", ""),
                                        "start": ss_s,
                                        "end": se_s,
                                    }
                                )
                            ch_dict["children"] = shifted_syls
                        shifted_children.append(ch_dict)
                    cloned["children"] = shifted_children
                sub_lines.append(cloned)

            if sub_lines:
                sub_tok = tokenizer.encode_lines_payload(
                    sub_lines,
                    language=lang,
                    has_bg_annotations=has_bg,
                )
                if sub_tok.num_words > 0:
                    windows.append(_make(f0, f1, sub_tok))

        if end_idx >= n_timed - 1:
            break
        # Optionally step back slightly for overlap when stride_ratio < 1.0, always advancing >= 1 line.
        back_lines = 1 if (step_overlap > 0.05 and end_idx > idx) else 0
        idx = max(idx + 1, end_idx + 1 - back_lines)

    if max_windows > 0 and len(windows) > max_windows:
        if rng is not None:
            chosen_indices = sorted(rng.choice(len(windows), size=max_windows, replace=False))
            windows = [windows[idx_w] for idx_w in chosen_indices]
        else:
            spacing = len(windows) / float(max_windows)
            windows = [windows[int(i * spacing)] for i in range(max_windows)]

    return windows


def collate_training_examples(
    examples: list[tuple],
    tokenizer: MultilingualLyricTokenizer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collate variable-length mel, rms, and tokenized lyrics into tensors."""

    bsz = len(examples)
    use_pin = device.type == "cuda"

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory().to(device, non_blocking=True) if use_pin else t.to(device)

    # Fast path for pre-tokenized fixed-window tuples produced by fixed_windows=True.
    if isinstance(examples[0][2], dict):
        from ..window_pack import WindowPack

        np_batch = WindowPack._collate_windows([ex[2] for ex in examples])
        return {k: _to_dev(arr) for k, arr in np_batch.items()}

    max_t = max(ex[0].shape[0] for ex in examples)
    n_mels = examples[0][0].shape[1]

    mel_arr = np.zeros((bsz, max_t, n_mels), dtype=np.float32)
    rms_arr = np.zeros((bsz, max_t), dtype=np.float32)
    mel_mask = np.zeros((bsz, max_t), dtype=np.bool_)

    toks: list[TokenizedLyrics] = []
    for i, ex in enumerate(examples):
        mel, rms, tok = ex[0], ex[1], ex[2]
        t_len = mel.shape[0]
        mel_arr[i, :t_len] = mel
        rms_arr[i, :t_len] = rms[:t_len]
        if len(ex) >= 4 and ex[3] is not None:
            mel_mask[i, :t_len] = np.asarray(ex[3], dtype=np.bool_)[:t_len]
        else:
            mel_mask[i, :t_len] = True
        toks.append(tok)

    text_batch = tokenizer.collate_batch(toks)

    tensors: dict[str, torch.Tensor] = {
        "mel": _to_dev(mel_arr),
        "rms": _to_dev(rms_arr),
        "mel_mask": _to_dev(mel_mask),
    }
    # Per-track normalization stats (Phase-1 bundle): computed per example over
    # its valid frames; window-pack batches may override with pack-stored
    # whole-track stats when present in the window dicts.
    _tm = np.zeros((bsz, n_mels), dtype=np.float32)
    _ts = np.ones((bsz, n_mels), dtype=np.float32)
    for i, _ex in enumerate(examples):
        _m = mel_mask[i].astype(bool)
        if _m.any():
            _sub = mel_arr[i][_m]
            _tm[i] = _sub.mean(axis=0)
            _ts[i] = _sub.std(axis=0) + 1e-5
    tensors["track_mean"] = _to_dev(_tm)
    tensors["track_std"] = _to_dev(_ts)
    for k, arr in text_batch.items():
        tensors[k] = _to_dev(arr)
    return tensors


def _batch_to_device(
    raw_batch: dict[str, np.ndarray | torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    use_pin = device.type == "cuda"
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            t = torch.from_numpy(v)
            out[k] = t.pin_memory().to(device, non_blocking=True) if use_pin else t.to(device)
    return out


def _window_pack_prefetch(train_cfg: TrainConfig) -> int:
    """Prefetch depth for WindowPack step iteration.

    ``prefetch_batches`` was previously ignored on this path (hard-coded
    default of 4 inside the pack). A prefetched window batch is only a few
    MB of host RAM, so floor the depth at 8 to absorb disk jitter once the
    GPU step gets cheap; an explicit 0 still disables prefetch (serial).
    """

    raw = int(getattr(train_cfg, "prefetch_batches", 4))
    return 0 if raw <= 0 else max(8, raw)


def _teacher_force_prob(tcfg: TrainConfig, epoch: int) -> float:
    """Gold-line conditioning probability, annealed linearly to 0 by the last epoch.

    Constant teacher forcing creates exposure bias: the word stage learns to
    trust gold line windows that inference never sees. Annealing removes the
    crutch over training while keeping early epochs stable.
    """

    base = float(getattr(tcfg, "teacher_force_line_prob", 0.2))
    denom = max(1, int(getattr(tcfg, "epochs", 1)) - 1)
    frac = min(1.0, max(0.0, float(epoch) / float(denom)))
    return base * (1.0 - frac)


def _shift_time_axis(x: torch.Tensor, delta: int, fill: float = 0.0) -> torch.Tensor:
    """Shift ``x`` along dim 1 (frames) by ``delta``; zero-fill the exposed side."""

    if delta == 0:
        return x
    t_len = x.shape[1]
    pad_shape = list(x.shape)
    pad_shape[1] = abs(delta)
    pad = torch.full(pad_shape, fill, device=x.device, dtype=x.dtype)
    if delta > 0:
        return torch.cat([pad, x], dim=1)[:, :t_len]
    return torch.cat([x, pad], dim=1)[:, -delta:]


def _apply_time_shift(batch: dict[str, torch.Tensor], delta_frames: int, frame_seconds: float) -> None:
    """Random-crop time-shift augmentation (in place).

    Shifting audio+labels by a random offset decorrelates absolute window
    position from content, removing the middle-of-window bias the model
    otherwise learns from fixed 12.8 s crop geometry. Words/lines pushed
    (mostly) outside the window lose their timing flag.
    """

    if delta_frames == 0:
        return
    batch["mel"] = _shift_time_axis(batch["mel"], delta_frames)
    batch["rms"] = _shift_time_axis(batch["rms"], delta_frames)
    batch["mel_mask"] = _shift_time_axis(batch["mel_mask"], delta_frames)
    shift_s = float(delta_frames) * float(frame_seconds)
    dur = float(batch["mel"].shape[1]) * float(frame_seconds)
    for start_k, end_k, has_k in (
        ("word_start", "word_end", "word_has_timing"),
        ("line_start", "line_end", "line_has_timing"),
    ):
        if start_k in batch and end_k in batch:
            s_raw = batch[start_k].float() + shift_s
            e_raw = batch[end_k].float() + shift_s
            s = s_raw.clamp(min=0.0, max=dur)
            e = e_raw.clamp(min=0.0, max=dur)
            batch[start_k] = s.to(batch[start_k].dtype)
            batch[end_k] = e.to(batch[end_k].dtype)
            if has_k in batch:
                # Words crossing a window edge get clamped (fake) boundaries:
                # invalidate instead of teaching the clamp as ground truth.
                bad = ((e - s) < 0.02) | (s_raw < 0.0) | (e_raw > dur)
                batch[has_k] = batch[has_k] & ~bad
    for syl_k in ("syl_start", "syl_end"):
        if syl_k in batch:
            batch[syl_k] = (batch[syl_k].float() + shift_s).clamp(min=0.0, max=dur).to(batch[syl_k].dtype)


def _apply_tempo_factor(
    batch: dict[str, torch.Tensor], factor: float, frame_seconds: float
) -> None:
    """Tempo-stretch augmentation (in place): resample frames, scale times.

    ``factor>1`` slows the audio (boundaries move later). Words/lines pushed
    outside the window lose their timing flag, mirroring _apply_time_shift.
    """

    if factor == 1.0:
        return
    import torch.nn.functional as F

    t_len = int(batch["mel"].shape[1])
    new_t = max(2, int(round(t_len * factor)))

    def _stretch(x: torch.Tensor, channels_last: bool) -> torch.Tensor:
        xf = x.float()
        if channels_last:
            y = F.interpolate(xf.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)
        else:
            y = F.interpolate(xf.unsqueeze(1), size=new_t, mode="linear", align_corners=False).squeeze(1)
        if new_t >= t_len:
            return y[:, :t_len]
        pad = t_len - new_t
        if channels_last:
            return F.pad(y, (0, 0, 0, pad))
        return F.pad(y, (0, pad))

    batch["mel"] = _stretch(batch["mel"], True).to(batch["mel"].dtype)
    batch["rms"] = _stretch(batch["rms"], False).to(batch["rms"].dtype)
    batch["mel_mask"] = (_stretch(batch["mel_mask"], False) > 0.5).to(batch["mel_mask"].dtype)
    dur = t_len * float(frame_seconds)
    for start_k, end_k, has_k in (
        ("word_start", "word_end", "word_has_timing"),
        ("line_start", "line_end", "line_has_timing"),
    ):
        if start_k in batch and end_k in batch:
            s_raw = batch[start_k].float() * float(factor)
            e_raw = batch[end_k].float() * float(factor)
            s = s_raw.clamp(min=0.0, max=dur)
            e = e_raw.clamp(min=0.0, max=dur)
            batch[start_k] = s.to(batch[start_k].dtype)
            batch[end_k] = e.to(batch[end_k].dtype)
            if has_k in batch:
                bad = ((e - s) < 0.02) | (e_raw > dur)
                batch[has_k] = batch[has_k] & ~bad
    for syl_k in ("syl_start", "syl_end"):
        if syl_k in batch:
            batch[syl_k] = (batch[syl_k].float() * float(factor)).clamp(min=0.0, max=dur).to(batch[syl_k].dtype)


def _step_from_collated(
    model: VeyLrcAligner,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    use_gold_windows: bool,
    use_amp: bool,
    alignment_scale: float = 1.0,
    return_out: bool = False,
) -> tuple:
    """Run one forward/loss step on collated tensors."""

    if model.training:
        _gentle = bool(getattr(model.cfg, "use_track_norm", False))
        _tp = 0.25 if _gentle else 0.5
        _tlo, _thi = (0.95, 1.05) if _gentle else (0.9, 1.1)
        if random.random() < _tp:
            _apply_tempo_factor(
                batch, random.uniform(_tlo, _thi), float(getattr(model.cfg, "frame_seconds", 0.01))
            )
        # ±2 s crop jitter: decorrelates absolute position from content.
        _delta = random.randint(-200, 200)
        if _delta:
            _apply_time_shift(batch, _delta, float(getattr(model.cfg, "frame_seconds", 0.01)))

    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
        call_kw: dict[str, Any] = {
            "mel": batch["mel"],
            "rms": batch["rms"],
            "mel_mask": batch["mel_mask"],
            "language_ids": batch["language_ids"],
            "word_bytes": batch["word_bytes"],
            "word_byte_mask": batch["word_byte_mask"],
            "word_mask": batch["word_mask"],
            "word_script": batch["word_script"],
            "word_line_idx": batch["word_line_idx"],
            "line_mask": batch["line_mask"],
            "word_syllables": batch.get("word_syllables"),
            "gold_line_start": batch["line_start"],
            "gold_line_end": batch["line_end"],
            "gold_line_has_timing": batch["line_has_timing"],
            "use_gold_line_windows": use_gold_windows,
        }
        call_kw["word_agent"] = batch.get("word_agent")
        if "track_mean" in batch and "track_std" in batch:
            call_kw["track_mean"] = batch["track_mean"]
            call_kw["track_std"] = batch["track_std"]
        loss_kw: dict[str, Any] = {
            "fast_loss": bool(getattr(model.cfg, "fast_loss", False)),
            "adaptive_sigma": bool(getattr(model.cfg, "adaptive_sigma", False)),
            "adaptive_sigma_mode": str(
                getattr(model.cfg, "adaptive_sigma_mode", "fixed")
            ),
            "alignment_scale": float(alignment_scale),
            "v7_boundary_frame_weight": float(
                getattr(model.cfg, "v7_boundary_frame_weight", 0.35)
            ),
            "v7_boundary_patch_weight": float(
                getattr(model.cfg, "v7_boundary_patch_weight", 0.5)
            ),
            "v7_coarse_span_weight": float(
                getattr(model.cfg, "v7_coarse_span_weight", 0.25)
            ),
            "v7_patch_sigma_frames": float(
                getattr(model.cfg, "v7_patch_sigma_frames", 1.5)
            ),
            "v7_scale_with_stage1": bool(getattr(model.cfg, "v7_scale_with_stage1", False)),
            "v7_frame_bce_positive_norm": bool(getattr(model.cfg, "v7_frame_bce_positive_norm", False)),
            "v7_final_span_weight": float(getattr(model.cfg, "v7_final_span_weight", 0.0)),
            "v7_syllable_aux_weight": float(getattr(model.cfg, "v7_syllable_aux_weight", 0.0)),
            "frame_center_offset": float(getattr(model.cfg, "frame_center_offset", 0.5)),
        }
        out = model(**call_kw)
        loss, metrics = compute_alignment_losses(out, batch, **loss_kw)
    if return_out:
        return loss, metrics, out, batch
    return loss, metrics


def _step_from_batch(
    model: VeyLrcAligner,
    examples: list[tuple],
    tokenizer: MultilingualLyricTokenizer,
    device: torch.device,
    *,
    use_gold_windows: bool,
    use_amp: bool,
    alignment_scale: float = 1.0,
    return_out: bool = False,
) -> tuple:
    """Collate examples and execute one forward/loss step."""

    batch = collate_training_examples(examples, tokenizer, device)
    return _step_from_collated(
        model,
        batch,
        device,
        use_gold_windows=use_gold_windows,
        use_amp=use_amp,
        alignment_scale=alignment_scale,
        return_out=return_out,
    )


class _EmaShadow:
    """Exponential-moving-average copy of model weights.

    Updated in place after every optimizer step; evaluated alongside the
    live weights at epoch end and saved as ``best.pt`` when it wins.
    ``decay=0`` shadows the live weights exactly.
    """

    def __init__(self, model: VeyLrcAligner, decay: float) -> None:
        self.decay = float(decay)
        self.model = copy.deepcopy(_unwrap_compiled(model))
        self.model.eval()
        for p_ in self.model.parameters():
            p_.requires_grad_(False)

    @torch.no_grad()
    def update(self, src: VeyLrcAligner) -> None:
        d = self.decay
        for ep, tp in zip(self.model.parameters(), _unwrap_compiled(src).parameters(), strict=True):
            if d <= 0.0:
                ep.copy_(tp)
            else:
                ep.mul_(d).add_(tp.detach(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, Any]:
        return _plain_model_state(self.model.state_dict())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(_plain_model_state(dict(state)), strict=True)


def _plain_model_state(state: dict[str, Any]) -> dict[str, Any]:
    """Strip ``torch.compile``'s ``_orig_mod.`` prefix from state-dict keys.

    Training wraps the model with ``torch.compile`` when configured (the 5M
    preset sets ``compile=true``), and an ``OptimizedModule``'s state_dict
    keys are all prefixed. Saved literally, such a checkpoint fails strict
    ``load_state_dict`` into a plain model, breaking resume/inference.
    """

    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def save_checkpoint(
    path: Path,
    *,
    model: VeyLrcAligner,
    model_cfg: ModelConfig,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    best_val_loss: float,
    scaler: torch.amp.GradScaler | None = None,
    batch_in_epoch: int = 0,
    ema_state: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state = _plain_model_state(model.state_dict())
    meta: dict[str, Any] = {
        "model_config": model_cfg.to_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "best_val_loss": best_val_loss,
        "batch_in_epoch": batch_in_epoch,
    }
    if scaler is not None:
        meta["scaler_state"] = scaler.state_dict()
    if ema_state is not None:
        meta["ema_state"] = ema_state
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if _HAS_SAFETENSORS and path.suffix == ".pt":
        # Save model weights as safetensors, meta as companion .pt (torch.save for tensors)
        st_path = tmp_path.with_suffix(".safetensors")
        meta_path = tmp_path.with_suffix(".meta.pt")
        safetensors_save(model_state, str(st_path))
        torch.save(meta, meta_path)
        # Atomic rename both
        os.replace(st_path, path.with_suffix(".safetensors"))
        os.replace(meta_path, path.with_suffix(".meta.pt"))
    else:
        payload = {"model_state": model_state, **meta}
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    *,
    device: torch.device,
) -> tuple[VeyLrcAligner, ModelConfig, dict[str, Any]]:
    # Prefer safetensors + meta.pt if present
    st_path = path.with_suffix(".safetensors")
    meta_path = path.with_suffix(".meta.pt")
    if _HAS_SAFETENSORS and st_path.is_file() and meta_path.is_file():
        model_state = safetensors_load(str(st_path), device=str(device))
        meta = torch.load(meta_path, map_location=device, weights_only=False)
        ckpt = {"model_state": model_state, **meta}
    else:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt.get("model_config"), legacy_default=True)
    model = VeyLrcAligner(mcfg).to(device)
    # Repair checkpoints saved from a compiled model before the save-side
    # strip existed (keys carry ``_orig_mod.``); plain keys pass through.
    ckpt["model_state"] = _plain_model_state(ckpt["model_state"])
    _missing, _unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if _missing or _unexpected:
        # Pre-bundle checkpoints lack bundle modules (or vice versa). Loud log:
        # silently-defaulted modules change behavior; the caller decides.
        print(
            "[warn] checkpoint load non-strict: "
            f"missing={list(_missing)} unexpected={list(_unexpected)} "
            f"(cfg use_track_norm={getattr(mcfg, 'use_track_norm', None)} "
            f"concat_full_stem={getattr(mcfg, 'concat_full_stem', None)} "
            f"frame_center_offset={getattr(mcfg, 'frame_center_offset', None)})",
            flush=True,
        )
    # Frame-convention version gate: checkpoints saved before the offset
    # field existed (legacy_default) would silently mix conventions.
    if "frame_center_offset" not in (ckpt.get("model_config") or {}):
        print("[warn] checkpoint predates frame_center_offset; assuming legacy 0.5", flush=True)
    return model, mcfg, ckpt


def average_checkpoints(paths: list[Path], output: Path) -> dict[str, Any]:
    """Average the ``model_state`` of several checkpoints from the same run.

    Weight averaging (SWA / model soups) reliably improves generalisation without
    retraining. Optimizer state is intentionally dropped: the averaged model is an
    inference artifact, not a resumable training checkpoint.
    """

    if len(paths) < 2:
        raise ValueError("At least two checkpoints are required for averaging")
    states: list[dict[str, torch.Tensor]] = []
    config: dict[str, Any] | None = None
    for path in paths:
        st_path = path.with_suffix(".safetensors")
        meta_path = path.with_suffix(".meta.pt")
        if _HAS_SAFETENSORS and st_path.is_file() and meta_path.is_file():
            state = safetensors_load(str(st_path), device="cpu")
            meta = torch.load(meta_path, map_location="cpu", weights_only=False)
            if config is None and meta.get("model_config"):
                config = meta["model_config"]
        else:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state")
            if config is None and ckpt.get("model_config"):
                config = ckpt["model_config"]
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint has no model_state: {path}")
        states.append(_plain_model_state(state))
    keys = list(states[0].keys())
    averaged: dict[str, torch.Tensor] = {}
    for key in keys:
        tensors = [state[key].float() for state in states]
        averaged[key] = torch.stack(tensors).mean(dim=0).to(dtype=states[0][key].dtype)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    if _HAS_SAFETENSORS and output.suffix == ".pt":
        st_out = tmp.with_suffix(".safetensors")
        meta_out = tmp.with_suffix(".meta.pt")
        safetensors_save(averaged, str(st_out))
        torch.save({"model_config": config, "averaged_from": [str(p) for p in paths]}, meta_out)
        os.replace(st_out, output.with_suffix(".safetensors"))
        os.replace(meta_out, output.with_suffix(".meta.pt"))
    else:
        torch.save(
            {
                "model_state": averaged,
                "model_config": config,
                "averaged_from": [str(p) for p in paths],
            },
            tmp,
        )
        os.replace(tmp, output)
    return {
        "output": str(output),
        "checkpoints": [str(p) for p in paths],
        "tensors_averaged": len(keys),
    }


def _latest_step_checkpoint(ckpt_dir: Path) -> Path | None:
    """Return the newest periodic ``step_<n>.pt`` or ``step_<n>.safetensors`` checkpoint, if any."""

    candidates = list(ckpt_dir.glob("step_*.pt")) + list(ckpt_dir.glob("step_*.safetensors"))
    if not candidates:
        return None

    def _step_of(p: Path) -> int:
        try:
            stem = p.stem
            if stem.endswith(".safetensors"):
                stem = stem[:-len(".safetensors")]
            return int(stem.split("_", 1)[1])
        except (ValueError, IndexError):
            return -1

    return max(candidates, key=_step_of)


def _auto_resume_candidate(ckpt_dir: Path) -> Path | None:
    """Newest auto-resume checkpoint by modification time.

    Periodic ``step_<n>`` saves and the epoch-end ``latest`` save are
    written chronologically, so mtime order matches training order:
    mid-epoch the newest step file wins; right after an epoch boundary
    ``latest`` (step = epoch end) is newer than the last step file and
    must win, otherwise resume replays the tail of the finished epoch.
    """

    candidates: list[Path] = []
    step_ckpt = _latest_step_checkpoint(ckpt_dir)
    if step_ckpt is not None:
        candidates.append(step_ckpt)
    for name in ("latest.safetensors", "latest.pt"):
        p = ckpt_dir / name
        if p.is_file():
            candidates.append(p)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _prune_step_checkpoints(ckpt_dir: Path, *, keep_last: int = 5) -> list[str]:
    """Keep only the newest ``keep_last`` periodic checkpoints to bound disk usage."""

    keep = max(1, int(keep_last))
    # Group by step number to avoid duplicate entries for .pt/.safetensors pairs
    step_to_files: dict[int, list[Path]] = {}
    for p in ckpt_dir.glob("step_*.pt"):
        step = _step_of(p)
        if step >= 0:
            step_to_files.setdefault(step, []).append(p)
    for p in ckpt_dir.glob("step_*.safetensors"):
        step = _step_of(p)
        if step >= 0:
            step_to_files.setdefault(step, []).append(p)
    for p in ckpt_dir.glob("step_*.meta.pt"):
        step = _step_of(p)
        if step >= 0:
            step_to_files.setdefault(step, []).append(p)

    sorted_steps = sorted(step_to_files.keys(), reverse=True)
    removed: list[str] = []
    for step in sorted_steps[keep:]:
        for f in step_to_files[step]:
            try:
                f.unlink()
                removed.append(f.name)
            except OSError:
                continue
    return removed


def _step_of(p: Path) -> int:
    try:
        stem = p.stem
        if stem.endswith(".safetensors"):
            stem = stem[:-len(".safetensors")]
        elif stem.endswith(".meta"):
            stem = stem[:-len(".meta")]
        return int(stem.split("_", 1)[1])
    except (ValueError, IndexError):
        return -1


def resume_payload_from(
    ckpt: dict[str, Any],
    *,
    model: VeyLrcAligner,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
) -> tuple[int, int, float, int]:
    """Restore optimizer/scaler state and return ``(epoch, step, best_val_loss, batch_in_epoch)``."""

    if "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and "scaler_state" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state"])
    return (
        int(ckpt.get("epoch", 0)),
        int(ckpt.get("step", 0)),
        float(ckpt.get("best_val_loss", float("inf"))),
        int(ckpt.get("batch_in_epoch", 0) or 0),
    )




def _resolve_window_pack(layout: Layout, spec: str | None) -> Any | None:
    """Resolve a pre-tokenized fixed-window pack when present."""

    from ..window_pack import WindowPack

    if spec:
        raw = Path(spec)
        if raw.is_dir():
            return WindowPack.open(raw)
        cand = layout.data / "window_pack" / safe_name(spec)
        if cand.is_dir():
            return WindowPack.open(cand)
        return None
    wp_root = layout.data / "window_pack"
    if not wp_root.is_dir():
        return None
    candidates = sorted(
        (p for p in wp_root.glob("*") if (p / "manifest.json").is_file()),
        key=lambda p: (p / "manifest.json").stat().st_mtime,
        reverse=True,
    )
    for cand in candidates:
        opened = WindowPack.open(cand)
        if opened is not None:
            return opened
    return None


def _epoch_curriculum(epoch: int, tcfg: TrainConfig, *, ramp: bool = False) -> float:
    """Stage-1 alignment scale for ``epoch`` (1.0 after stage 1).

    ``ramp=True`` (Phase-1 bundle): linear 0.25->1.0 over epochs 1-2
    instead of the abrupt step, so Stage-3 targets are not learned on
    deliberately broken centers for a full epoch at scale 0.25.
    """

    stage1 = max(0, int(getattr(tcfg, "stage1_epochs", 0)))
    base = float(getattr(tcfg, "stage1_alignment_scale", 0.25))
    if ramp and stage1 > 0:
        if epoch < stage1:
            return base
        if epoch == stage1:
            return base + 0.5 * (1.0 - base)
        return 1.0
    return base if epoch < stage1 else 1.0


def _iter_sequential_sample_windows(
    samples: list[BatchAudioSample],
    tokenizer: MultilingualLyricTokenizer,
    tcfg: TrainConfig,
    *,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[list[tuple], list[int] | None]]:
    """Slice ``samples`` into ordered fixed windows and step them in lockstep."""

    per_track: list[list[tuple]] = []
    for sample in samples:
        wins = _crop_sample_windows(
            sample,
            tokenizer,
            max_window_seconds=tcfg.max_window_seconds,
            stride_ratio=getattr(tcfg, "stride_ratio", 0.5),
            max_windows=getattr(tcfg, "max_windows_per_track", 0),
            fixed_windows=True,
        )
        if wins:
            per_track.append(wins)
    if not per_track:
        return
    max_w = max(len(w) for w in per_track)
    active = list(range(len(per_track)))
    for w_idx in range(max_w):
        next_active = [slot for slot in active if w_idx < len(per_track[slot])]
        if not next_active:
            break
        surviving = None if w_idx == 0 else [active.index(slot) for slot in next_active]
        active = next_active
        yield [per_track[slot][w_idx] for slot in active], surviving


def _unwrap_compiled(model: Any) -> Any:
    """Return the eager module behind a torch.compile wrapper.

    Validation batches have highly variable word counts vs the
    length-sorted training batches; running the compiled wrapper there
    triggers a dynamo recompilation (tens of seconds of CPU) per new
    shape bucket — observed stalling epoch-end validation for 25+
    minutes on the large model. Eager forwards are numerically
    identical here and far cheaper for one-off eval passes.
    (`torch._dynamo.disable()` as a context manager conflicts with
    `torch.compile` wrappers in this PyTorch build, hence unwrapping.)
    """

    return getattr(model, "_orig_mod", model)


def evaluate_window_pack(
    model: VeyLrcAligner,
    window_pack: Any,
    split: str,
    *,
    train_cfg: TrainConfig,
) -> dict[str, float]:
    """Evaluate the model over pre-tokenized fixed windows (independent)."""

    device = next(model.parameters()).device
    model.eval()
    totals: dict[str, list[float]] = {}
    max_tracks = (
        int(train_cfg.max_val_batches) * max(1, int(train_cfg.batch_size))
        if train_cfg.max_val_batches
        else None
    )
    model = _unwrap_compiled(model)
    with torch.no_grad():
        for np_batch, _surviving in window_pack.iter_sequential_batches(
            split,
            batch_size=train_cfg.batch_size,
            max_tracks=max_tracks,
            max_windows_per_track=getattr(train_cfg, "eval_windows_per_track", 0),
            shuffle=False,
            prefetch=_window_pack_prefetch(train_cfg),
        ):
            t_batch = _batch_to_device(np_batch, device)
            _, metrics, out, _ = _step_from_collated(
                model,
                t_batch,
                device,
                use_gold_windows=False,
                use_amp=train_cfg.amp,
                return_out=True,
            )
            for k, v in metrics.items():
                totals.setdefault(k, []).append(v)
            _, l2w_metrics = _step_from_collated(
                model,
                t_batch,
                device,
                use_gold_windows=True,
                use_amp=train_cfg.amp,
            )
            if "word_mae_ms" in l2w_metrics:
                totals.setdefault("l2w_word_mae_ms", []).append(l2w_metrics["word_mae_ms"])
            if "loss" in l2w_metrics:
                totals.setdefault("l2w_loss", []).append(l2w_metrics["loss"])
    return {k: round(float(np.mean(vs)), 4) for k, vs in totals.items() if vs}


def evaluate_streaming(
    model: VeyLrcAligner,
    val_jsonl: Path,
    layout: Layout,
    *,
    train_cfg: TrainConfig,
    local_audio_map: dict[str, Path] | None = None,
    authorized_url_map: dict[str, str] | None = None,
    audio_pack: object | None = None,
) -> dict[str, float]:
    """Evaluate alignment loss & timing MAE over streaming per-batch validation data."""

    device = next(model.parameters()).device
    tokenizer = MultilingualLyricTokenizer(
        max_word_bytes=model.cfg.max_word_bytes,
    )
    loader = LocalManifestLoader(
        val_jsonl,
        batch_size=train_cfg.batch_size,
    )

    model.eval()
    totals: dict[str, list[float]] = {}
    model = _unwrap_compiled(model)
    with torch.no_grad():
        for batch in loader.iter_batches(max_batches=train_cfg.max_val_batches):
            for sub, _surviving in _iter_sequential_sample_windows(
                batch.samples, tokenizer, train_cfg
            ):
                _, metrics, out, _t_batch = _step_from_batch(
                    model,
                    sub,
                    tokenizer,
                    device,
                    use_gold_windows=False,
                    use_amp=train_cfg.amp,
                    return_out=True,
                )
                del out
                for k, v in metrics.items():
                    totals.setdefault(k, []).append(v)
                _, l2w_metrics = _step_from_batch(
                    model,
                    sub,
                    tokenizer,
                    device,
                    use_gold_windows=True,
                    use_amp=train_cfg.amp,
                )
                if "word_mae_ms" in l2w_metrics:
                    totals.setdefault("l2w_word_mae_ms", []).append(l2w_metrics["word_mae_ms"])
                if "loss" in l2w_metrics:
                    totals.setdefault("l2w_loss", []).append(l2w_metrics["loss"])

    return {k: round(float(np.mean(vs)), 4) for k, vs in totals.items() if vs}


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


_VRAM_TOTAL_MB_CACHE: dict[int, float] = {}


def _vram_stats_mb(device: torch.device) -> tuple[float, float, float]:
    if device.type != "cuda":
        return 0.0, 0.0, 0.0
    cur = torch.cuda.memory_allocated(device) / (1024 * 1024)
    peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _VRAM_TOTAL_MB_CACHE.get(dev_idx)
    if total is None:
        try:
            total = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 * 1024)
        except Exception:
            return round(cur, 1), round(peak, 1), round(peak, 1)
        _VRAM_TOTAL_MB_CACHE[dev_idx] = total
    return round(cur, 1), round(peak, 1), round(total, 1)


def _make_optimizer(
    model: VeyLrcAligner, lr: float, weight_decay: float, device: torch.device
) -> torch.optim.Optimizer:
    # fused and foreach cannot be used together. Prefer fused on CUDA: one
    # kernel for the whole step instead of a multi-tensor launch sequence,
    # which matters most for models with many small tensors. AdamW's update
    # is per-element, so fused/foreach/plain are numerically equivalent here;
    # each is attempted in turn as older torch builds may lack a given path.
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
        try:
            return torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=weight_decay, foreach=True
            )
        except Exception:
            pass
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_model_cli(
    *,
    layout: Layout,
    train_jsonl: Path,
    val_jsonl: Path | None = None,
    model_cfg: ModelConfig | None = None,
    train_cfg: TrainConfig | None = None,
    resume_checkpoint: Path | None = None,
    local_audio_map: dict[str, Path] | None = None,
    authorized_url_map: dict[str, str] | None = None,
    progress_cb: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run CLI training streaming audio per batch from ``train_jsonl``."""

    tcfg = train_cfg or TrainConfig()
    mcfg = model_cfg or ModelConfig()
    device = select_device(tcfg.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        total_mb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 * 1024)
        if total_mb > 7168.0:
            torch.cuda.set_per_process_memory_fraction(min(1.0, 7168.0 / total_mb), dev_idx)
        torch.cuda.reset_peak_memory_stats(dev_idx)

    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    ckpt_dir = layout.data / "checkpoints" / safe_name(tcfg.run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"

    resumed_from: Path | None = None
    if resume_checkpoint is not None and resume_checkpoint.is_file():
        resumed_from = Path(resume_checkpoint)
    elif tcfg.auto_resume:
        candidate = _auto_resume_candidate(ckpt_dir)
        if candidate is not None and candidate.is_file():
            resumed_from = candidate

    use_bf16 = tcfg.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16_scaler = tcfg.amp and device.type == "cuda" and not use_bf16

    ckpt: dict[str, Any] | None = None
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    resume_batch = 0

    model: VeyLrcAligner | None = None
    optimizer: torch.optim.Optimizer | None = None
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16_scaler)

    if resumed_from is not None:
        try:
            loaded_model, loaded_mcfg, loaded_ckpt = load_checkpoint(resumed_from, device=device)
            loaded_model.cfg = loaded_mcfg
            model = loaded_model
            if tcfg.compile and device.type == "cuda" and hasattr(torch, "compile"):
                try:
                    model = torch.compile(model, mode=tcfg.compile_mode, fullgraph=False)
                except Exception as exc:
                    print(f"[warn] torch.compile failed: {exc}", flush=True)
            mcfg = loaded_mcfg
            ckpt = loaded_ckpt
            optimizer = _make_optimizer(
                model,
                lr=tcfg.lr,
                weight_decay=tcfg.weight_decay,
                device=device,
            )
            start_epoch, global_step, best_val_loss, resume_batch = resume_payload_from(
                ckpt,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
            )

        except Exception as exc:
            print(f"[warn] could not resume from {resumed_from}: {str(exc)[:160]}", flush=True)
            resumed_from = None
            model = None
            optimizer = None
            scaler = torch.amp.GradScaler(device.type, enabled=use_fp16_scaler)
            start_epoch, global_step, best_val_loss, resume_batch = 0, 0, float("inf"), 0

    if model is None:
        model = VeyLrcAligner(mcfg).to(device)
        if tcfg.compile and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode=tcfg.compile_mode, fullgraph=False)
            except Exception as exc:
                print(f"[warn] torch.compile failed: {exc}", flush=True)
    if optimizer is None:
        optimizer = _make_optimizer(
            model,
            lr=tcfg.lr,
            weight_decay=tcfg.weight_decay,
            device=device,
        )
    tokenizer = MultilingualLyricTokenizer(
        max_word_bytes=mcfg.max_word_bytes,

    )
    audio_pack = None
    window_pack = _resolve_window_pack(layout, getattr(tcfg, "window_pack", None))
    if window_pack is not None:
        auth_label = f"window_pack:{window_pack.root.name} ({len(window_pack.tracks('train'))} tracks)"
    else:
        auth_label = "local-manifest"
    rng = np.random.default_rng(tcfg.seed)

    param_count = sum(p.numel() for p in model.parameters())
    total_rows = len(window_pack.tracks("train")) if window_pack is not None else count_jsonl_rows(train_jsonl)
    raw_batches = max(1, math.ceil(total_rows / max(1, tcfg.batch_size)))
    total_batches = min(raw_batches, tcfg.max_batches_per_epoch) if tcfg.max_batches_per_epoch else raw_batches
    est_win_per_track = max(1, int(getattr(tcfg, "max_windows_per_track", 2) or 16))
    est_steps_per_epoch = max(1, (total_batches * est_win_per_track) // max(1, tcfg.grad_accum))
    total_est_steps = max(tcfg.warmup_steps + 1, est_steps_per_epoch * max(1, tcfg.epochs))

    def _lr_multiplier(step_idx: int) -> float:
        warmup = max(1, int(tcfg.warmup_steps))
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = min(1.0, float(step_idx - warmup) / float(max(1, total_est_steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None

    if progress_cb:
        v_cur, v_peak, v_total = _vram_stats_mb(device)
        progress_cb(
            "train_start",
            {
                "run_name": tcfg.run_name,
                "device": str(device),
                "gpu_name": gpu_name,
                "params": param_count,
                "start_epoch": start_epoch,
                "step": global_step,
                "resume_batch": resume_batch,
                "epochs": tcfg.epochs,
                "total_batches": total_batches,
                "loader_workers": tcfg.loader_workers,
                "prefetch_batches": tcfg.prefetch_batches,
                "auth_status": auth_label,
                "resumed_from": str(resumed_from) if resumed_from else None,
                "checkpoint_every_steps": tcfg.checkpoint_every_steps,
                "vram_mb": v_cur,
                "vram_peak_mb": v_peak,
                "vram_total_mb": v_total,
            },
        )

    history: list[dict[str, Any]] = []
    no_improve_epochs = 0
    stage1_epochs = max(0, int(getattr(tcfg, "stage1_epochs", 0)))

    def _backward_and_maybe_step(
        loss: torch.Tensor,
        metrics: dict[str, float],
        batch_num_cur: int,
        epoch_idx: int,
        ep_metrics: dict[str, list[float]],
        ep_state: dict[str, Any],
        *,
        metric_prefix: str = "",
    ) -> None:
        nonlocal global_step
        # No per-microbatch torch.isfinite(loss) sync here: it drains the CUDA
        # queue every microbatch. A non-finite loss poisons the accumulated
        # grads instead, which the single grad-norm check at optimizer-step
        # time detects (one sync per step, not per microbatch).
        scaled = loss / max(1, tcfg.grad_accum)
        scaler.scale(scaled).backward()
        del loss, scaled
        ep_state["accum"] += 1
        ep_state["last_metrics"] = metrics
        for k, v in metrics.items():
            # Timing metrics from teacher-forced (gold line window) batches are
            # not comparable to validation, which never sees gold boundaries.
            # Keep them under a ``gold_`` prefix instead of polluting the main
            # train MAE. Loss stays unprefixed so the optimizer's objective is
            # still visible in the epoch summary.
            key = k if k == "loss" else f"{metric_prefix}{k}"
            ep_metrics.setdefault(key, []).append(v)
        if ep_state["accum"] >= max(1, tcfg.grad_accum):
            scaler.unscale_(optimizer)
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if not math.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                ep_state["accum"] = 0
                return
            ep_state["last_metrics"]["grad_norm"] = grad_norm
            ep_metrics.setdefault("grad_norm", []).append(grad_norm)
            lr_scale = _lr_multiplier(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = tcfg.lr * lr_scale
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ep_state["accum"] = 0
            global_step += 1
            if ema is not None:
                ema.update(model)
            # 0 (or negative) disables periodic checkpoints; previously
            # max(1, 0) turned 0 into "save every step".
            every = int(tcfg.checkpoint_every_steps)
            if every > 0 and global_step % every == 0:
                save_checkpoint(
                    ckpt_dir / f"step_{global_step:06d}.pt",
                    model=model,
                    model_cfg=mcfg,
                    optimizer=optimizer,
                    epoch=epoch_idx,
                    step=global_step,
                    best_val_loss=best_val_loss,
                    scaler=scaler,
            ema_state=(ema.state_dict() if ema is not None else None),
                    batch_in_epoch=batch_num_cur,
                )
                _prune_step_checkpoints(ckpt_dir, keep_last=max(2, tcfg.keep_checkpoints))

    def _emit_batch_progress(batch_num_cur: int, ep_state: dict[str, Any]) -> None:
        if not progress_cb:
            return
        v_cur, v_peak, v_total = _vram_stats_mb(device)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        failed_n = int(ep_state["failed"])
        progress_cb(
            "batch_end",
            {
                "batch": batch_num_cur,
                "total_batches": total_batches,
                "step": global_step,
                "processed_samples": int(ep_state["processed"]),
                "failed_audio": failed_n,
                "elapsed_sec": time.monotonic() - float(ep_state["t0"]),
                "metrics": ep_state["last_metrics"],
                "lr": cur_lr,
                "vram_mb": v_cur,
                "vram_peak_mb": v_peak,
                "vram_total_mb": v_total,
                "temp_lifecycle": {},
                "last_audio_error": ep_state["last_error"] if failed_n else None,
            },
        )

    _ema_decay = float(getattr(tcfg, "ema_decay", 0.999))
    ema = _EmaShadow(model, _ema_decay) if _ema_decay > 0 else None
    if ema is not None and isinstance(ckpt, dict) and isinstance(ckpt.get("ema_state"), dict):
        try:
            ema.load_state_dict(ckpt["ema_state"])  # type: ignore[arg-type]
        except Exception as _exc:
            print(f"[warn] could not restore EMA shadow: {_exc}", flush=True)

    for epoch in range(start_epoch, tcfg.epochs):
        # Only the epoch we resumed inside should skip already-consumed batches.
        resume_batch = 0 if epoch != start_epoch else resume_batch
        if stage1_epochs > 0 and epoch == stage1_epochs and float(getattr(tcfg, "stage1_alignment_scale", 0.25)) < 1.0:
            # Stage 1 -> Stage 2 transition: grant fresh early-stop patience.
            no_improve_epochs = 0
        align_scale = _epoch_curriculum(epoch, tcfg, ramp=bool(getattr(model.cfg, "v7_scale_with_stage1", False)))
        t0 = time.monotonic()
        model.train()
        if progress_cb:
            progress_cb(
                "epoch_start",
                {
                    "epoch": epoch + 1,
                    "epochs": tcfg.epochs,
                    "total_batches": total_batches,
                    "resume_batch": resume_batch,
                    "step": global_step,
                    "alignment_scale": align_scale,
                },
            )

        epoch_metrics: dict[str, list[float]] = {}
        ep_state: dict[str, Any] = {
            "accum": 0,
            "processed": resume_batch * max(1, int(tcfg.batch_size)),
            "failed": 0,
            "last_error": None,
            "last_metrics": {},
            "t0": t0,
        }
        optimizer.zero_grad(set_to_none=True)

        if window_pack is not None:
            max_tracks = (
                int(tcfg.max_batches_per_epoch) * max(1, int(tcfg.batch_size))
                if tcfg.max_batches_per_epoch
                else None
            )
            group_num = resume_batch
            for np_batch, surviving in window_pack.iter_sequential_batches(
                "train",
                batch_size=tcfg.batch_size,
                max_tracks=max_tracks,
                max_windows_per_track=getattr(tcfg, "max_windows_per_track", 0),
                shuffle=True,
                seed=int(tcfg.seed) + epoch,
                window_block_shuffle=bool(getattr(tcfg, "window_block_shuffle", True)),
                skip_groups=resume_batch,
                prefetch=_window_pack_prefetch(tcfg),
            ):
                if surviving is None:  # track boundary: advance progress group
                    if group_num > resume_batch:
                        _emit_batch_progress(group_num, ep_state)
                    group_num += 1
                    ep_state["processed"] += int(np_batch["mel"].shape[0])

                t_batch = _batch_to_device(np_batch, device)
                use_gold = bool(rng.random() < _teacher_force_prob(tcfg, epoch))
                loss, metrics, out, _ = _step_from_collated(
                    model,
                    t_batch,
                    device,
                    use_gold_windows=use_gold,
                    use_amp=tcfg.amp,
                    alignment_scale=align_scale,
                    return_out=True,
                )
                del out
                _backward_and_maybe_step(
                    loss,
                    metrics,
                    group_num,
                    epoch,
                    epoch_metrics,
                    ep_state,
                    metric_prefix="gold_" if use_gold else "",
                )
            if group_num > resume_batch:
                _emit_batch_progress(group_num, ep_state)
        else:
            loader = LocalManifestLoader(
                train_jsonl,
                batch_size=tcfg.batch_size,
                shuffle=(resume_batch == 0),
                seed=int(tcfg.seed) + epoch,
            )

            for batch_num, batch in enumerate(loader.iter_batches(max_batches=tcfg.max_batches_per_epoch), start=1):
                if batch_num <= resume_batch:
                    continue
                ep_state["failed"] += len(batch.failures)
                if batch.failures:
                    ep_state["last_error"] = str(batch.failures[-1].get("error") or "")[:240] or None
                ep_state["processed"] += len(batch.samples)

                for sub, _surviving in _iter_sequential_sample_windows(
                    batch.samples, tokenizer, tcfg, rng=rng
                ):
                    use_gold = bool(rng.random() < _teacher_force_prob(tcfg, epoch))
                    loss, metrics, out, _ = _step_from_batch(
                        model,
                        sub,
                        tokenizer,
                        device,
                        use_gold_windows=use_gold,
                        use_amp=tcfg.amp,
                        alignment_scale=align_scale,
                        return_out=True,
                    )
                    del out
                    _backward_and_maybe_step(
                        loss,
                        metrics,
                        batch_num,
                        epoch,
                        epoch_metrics,
                        ep_state,
                        metric_prefix="gold_" if use_gold else "",
                    )

                _emit_batch_progress(batch_num, ep_state)

        accum_count = int(ep_state["accum"])
        processed_samples = int(ep_state["processed"])
        failed_audio = int(ep_state["failed"])
        if accum_count > 0:
            scaler.unscale_(optimizer)
            if accum_count < max(1, tcfg.grad_accum):
                scale_fix = float(max(1, tcfg.grad_accum)) / float(accum_count)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale_fix)
            grad_norm_t = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if math.isfinite(float(grad_norm_t)):
                lr_scale = _lr_multiplier(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = tcfg.lr * lr_scale
                scaler.step(optimizer)
                scaler.update()
                global_step += 1
                if ema is not None:
                    ema.update(model)
            else:
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
        release_memory()

        summary_train = {k: round(float(np.mean(v)), 4) for k, v in epoch_metrics.items() if v}
        summary_val: dict[str, float] | None = {}
        val_error: str | None = None
        if window_pack is not None and window_pack.tracks("val"):
            # Persist the finished epoch before validation so a loader failure
            # (or a hard kill) during eval cannot lose it; the post-eval
            # latest.pt save below refreshes best_val_loss/flow-steps metadata.
            save_checkpoint(
                ckpt_dir / "latest.pt",
                model=model,
                model_cfg=mcfg,
                optimizer=optimizer,
                epoch=epoch + 1,
                step=global_step,
                best_val_loss=best_val_loss,
                scaler=scaler,
            ema_state=(ema.state_dict() if ema is not None else None),
            )
            try:
                summary_val = evaluate_window_pack(model, window_pack, "val", train_cfg=tcfg)
            except Exception as exc:  # KeyboardInterrupt is a BaseException: not caught
                # Validation is non-fatal: a data-loader failure (e.g.
                # SystemError/OSError from the window-pack reader) must not
                # abort the run. Treat val as missing (None), log it, and
                # continue; latest.pt is still saved below and the next
                # epoch re-runs validation.
                val_error = f"{type(exc).__name__}: {exc}"
                summary_val = None
                logging.getLogger(__name__).warning(
                    "validation failed at epoch %d (%s); continuing without val metrics",
                    epoch + 1,
                    val_error,
                )
                print(
                    f"[warn] validation failed at epoch {epoch + 1}: {val_error}; "
                    "continuing without val metrics",
                    flush=True,
                )
        elif val_jsonl is not None and val_jsonl.is_file():
            try:
                summary_val = evaluate_streaming(
                    model,
                    val_jsonl,
                    layout,
                    train_cfg=tcfg,
                    local_audio_map=local_audio_map,
                    authorized_url_map=authorized_url_map,
                )
            except Exception as exc:  # KeyboardInterrupt is a BaseException: not caught
                # Same non-fatal validation policy as the window-pack branch
                # above: a loader failure must not abort the run.
                val_error = f"{type(exc).__name__}: {exc}"
                summary_val = None
                logging.getLogger(__name__).warning(
                    "validation failed at epoch %d (%s); continuing without val metrics",
                    epoch + 1,
                    val_error,
                )
                print(
                    f"[warn] validation failed at epoch {epoch + 1}: {val_error}; "
                    "continuing without val metrics",
                    flush=True,
                )

        val_loss = (summary_val or {}).get("loss", summary_train.get("loss", math.inf))
        ema_summary: dict[str, float] | None = None
        ema_val_loss = math.inf
        if ema is not None and summary_val is not None:
            try:
                if window_pack is not None and window_pack.tracks("val"):
                    ema_summary = evaluate_window_pack(ema.model, window_pack, "val", train_cfg=tcfg)
                elif val_jsonl is not None and val_jsonl.is_file():
                    ema_summary = evaluate_streaming(
                        ema.model,
                        val_jsonl,
                        layout,
                        train_cfg=tcfg,
                        local_audio_map=local_audio_map,
                        authorized_url_map=authorized_url_map,
                    )
                if ema_summary:
                    ema_val_loss = float(ema_summary.get("loss", math.inf))
            except Exception as _exc:
                logging.getLogger(__name__).warning(
                    "EMA validation failed at epoch %d: %s", epoch + 1, _exc
                )
        use_ema_best = ema is not None and ema_val_loss < val_loss
        if use_ema_best:
            val_loss = ema_val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_epochs = 0
            save_checkpoint(
                ckpt_dir / "best.pt",
                model=(ema.model if use_ema_best else model),
                model_cfg=mcfg,
                optimizer=optimizer,
                epoch=epoch + 1,
                step=global_step,
                best_val_loss=best_val_loss,
                scaler=scaler,
            ema_state=(ema.state_dict() if ema is not None else None),
            )
        elif epoch >= stage1_epochs:
            no_improve_epochs += 1

        save_checkpoint(
            ckpt_dir / "latest.pt",
            model=model,
            model_cfg=mcfg,
            optimizer=optimizer,
            epoch=epoch + 1,
            step=global_step,
            best_val_loss=best_val_loss,
            scaler=scaler,
            ema_state=(ema.state_dict() if ema is not None else None),
        )

        tl_stats = {}
        record = {
            "epoch": epoch + 1,
            "step": global_step,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "device": str(device),
            "processed_samples": processed_samples,
            "failed_audio": failed_audio,
            "auth_status": auth_label,
            "temp_lifecycle": tl_stats,
            "train": summary_train,
            "val": summary_val,
            "val_error": val_error,
            "ema_val": ema_summary,
        }
        history.append(record)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        if progress_cb:
            v_cur, v_peak, v_total = _vram_stats_mb(device)
            progress_cb(
                "epoch_end",
                {
                    "epoch": epoch + 1,
                    "epochs": tcfg.epochs,
                    "step": global_step,
                    "train": summary_train,
                    "val": summary_val,
                    "val_error": val_error,
            "ema_val": ema_summary,
                    "best_val_loss": best_val_loss,
                    "vram_mb": v_cur,
                    "vram_peak_mb": v_peak,
                    "vram_total_mb": v_total,
                    "temp_lifecycle": tl_stats,
                },
            )

        patience = max(0, int(getattr(tcfg, "early_stop_patience", 0)))
        if patience > 0 and epoch >= stage1_epochs and no_improve_epochs >= patience:
            record["early_stopped"] = True
            break

    best_safetensors = ckpt_dir / "best.safetensors"
    latest_safetensors = ckpt_dir / "latest.safetensors"
    # Prefer whichever artifact actually exists: without the optional
    # safetensors dependency only the plain .pt files are written.
    if best_safetensors.is_file():
        best_ckpt = str(best_safetensors)
    elif (ckpt_dir / "best.pt").is_file():
        best_ckpt = str(ckpt_dir / "best.pt")
    elif latest_safetensors.is_file():
        best_ckpt = str(latest_safetensors)
    else:
        best_ckpt = str(ckpt_dir / "latest.pt")
    if progress_cb:
        progress_cb("train_end", {"best_checkpoint": best_ckpt})

    latest_safetensors = ckpt_dir / "latest.safetensors"
    return {
        "run_name": tcfg.run_name,
        "checkpoint_dir": str(ckpt_dir),
        "latest_checkpoint": str(latest_safetensors) if latest_safetensors.is_file() else str(ckpt_dir / "latest.pt"),
        "best_checkpoint": best_ckpt,
        "parameters": param_count,
        "device": str(device),
        "vram_peak_mb": _vram_stats_mb(device)[1],
        "history": history,
        "temp_lifecycle": {},
    }
