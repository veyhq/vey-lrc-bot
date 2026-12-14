"""Inference, format conversion & alignment pipeline for vey-lrc (plain2line / line2word / full)."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..features import extract_log_mel_features
from ..config import Layout
from ..render import render_lrc, render_ttml
from ..lifecycle import release_memory
from ..models import (
    AnnotationLevel,
    AudioInfo,
    LyricDocument,
    LyricUnit,
    Provenance,
    SyncType,
    TimestampSource,
    TrackReference,
    TrainingSample,
)
from ..parsers import parse_any
from .decoder import AlignmentMode, apply_span_competition, decode_alignments
from .network import ModelConfig, VeyLrcAligner
from .tokenizer import MultilingualLyricTokenizer
from .trainer import (
    collate_training_examples,
    load_checkpoint,
    select_device,
)


def _pad_window_arrays(
    mel: np.ndarray,
    rms: np.ndarray,
    *,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_len = mel.shape[0]
    if t_len >= target_frames:
        mask = np.ones((target_frames,), dtype=np.bool_)
        return mel[:target_frames], rms[:target_frames], mask
    pad_n = target_frames - t_len
    m_pad = np.pad(mel, ((0, pad_n), (0, 0)))
    r_pad = np.pad(rms[:t_len], (0, pad_n))
    mask = np.zeros((target_frames,), dtype=np.bool_)
    mask[:t_len] = True
    return m_pad, r_pad, mask


def apply_paren_bg_heuristic(doc: LyricDocument) -> LyricDocument:
    """Mark parenthesized phrases like ``(Ooh yeah)`` as ``role='x-bg'`` backing vocals."""

    for line in doc.lines:
        if line.children:
            in_paren = False
            for ch in line.children:
                t = ch.text.strip()
                if t.startswith("("):
                    in_paren = True
                if in_paren or (t.startswith("(") and t.endswith(")")):
                    ch.is_background = True
                    ch.role = "x-bg"
                if t.endswith(")"):
                    in_paren = False
            if all(c.is_background for c in line.children):
                line.is_background = True
                line.role = "x-bg"
        else:
            t = line.text.strip()
            if t.startswith("(") and t.endswith(")"):
                line.is_background = True
                line.role = "x-bg"
    return doc


def convert_lyrics_payload(
    lyrics_text: str,
    *,
    language: str | None = None,
    title: str | None = None,
    artist: str | None = None,
    album: str | None = None,
    isrc: str | None = None,
    duration: float | None = None,
    bg_parens: bool = False,
) -> tuple[LyricDocument, dict[str, Any]]:
    """Convert any LRC, Enhanced LRC, TTML or plain text to TTML, LRC & All-Data JSON."""

    doc = parse_any(lyrics_text)
    if language and not doc.language:
        doc.language = language
    if bg_parens:
        apply_paren_bg_heuristic(doc)

    meta_d = doc.metadata or {}
    ref = TrackReference(
        provider="vey-lrc-convert",
        isrc=isrc or (str(meta_d.get("isrc")) if meta_d.get("isrc") else None),
        title=title or (str(meta_d.get("title")) if meta_d.get("title") else None),
        artist=artist or (str(meta_d.get("artist")) if meta_d.get("artist") else None),
        album=album or (str(meta_d.get("album")) if meta_d.get("album") else None),
        duration=duration,
    )
    dur_val = float(duration or 0.0)
    if dur_val <= 0.0:
        ends = [ln.end for ln in doc.lines if ln.end is not None]
        starts = [ln.start for ln in doc.lines if ln.start is not None]
        dur_val = float(max(ends or starts or [0.0]))
    audio_stub = AudioInfo(
        path="",
        duration=dur_val,
        sample_rate=16000,
        channels=1,
        codec="unknown",
        sha256="",
        bytes=0,
    )
    prov = Provenance(
        provider="vey-lrc-convert",
        attribution_text=str(meta_d.get("by") or meta_d.get("author") or "") or None,
    )
    sample = TrainingSample(
        sample_id="convert",
        track=ref,
        audio=audio_stub,
        lyrics=doc,
        provenance=prov,
        split="convert",
    )
    full_json = doc.to_dict()
    full_json["track"] = ref.to_dict()
    full_json["audio"] = audio_stub.to_dict()
    full_json["provenance"] = prov.to_dict()
    return doc, {
        "ttml": render_ttml(sample),
        "lrc": render_lrc(sample, include_bg_tags=False),
        "lrc_bg": render_lrc(sample, include_bg_tags=True),
        "json": json.loads(json.dumps(full_json, ensure_ascii=False)),
    }


def _forward_model(
    model: VeyLrcAligner,
    batch: dict[str, torch.Tensor],
    *,
    use_gold_line_windows: bool,
) -> dict[str, torch.Tensor]:
    kw: dict[str, Any] = {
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
        "use_gold_line_windows": use_gold_line_windows,
    }
    kw["word_agent"] = batch.get("word_agent")
    if "track_mean" in batch and "track_std" in batch:
        kw["track_mean"] = batch["track_mean"]
        kw["track_std"] = batch["track_std"]
    return model(**kw)


def _encode_audio_chunked(
    model: Any,
    mel: np.ndarray,
    rms: np.ndarray,
    device: torch.device,
    *,
    chunk_sec: float = 30.0,
    hop_sec: float = 20.0,
    mel_fps: float = 100.0,
    pad_to_chunk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode overlapping chunks; stitch encoder and boundary features (all 100 Hz)."""

    total_mel = mel.shape[0]
    # Whole-track normalization stats (Phase-1 bundle): every chunk encodes
    # with identical constants, so stitched features have no norm seams.
    _tm = torch.from_numpy(np.asarray(mel, dtype=np.float32).mean(axis=0)).unsqueeze(0).to(device)
    _ts = torch.from_numpy(np.asarray(mel, dtype=np.float32).std(axis=0) + 1e-5).unsqueeze(0).to(device)
    chunk_frames = int(round(chunk_sec * mel_fps))
    hop_frames = int(round(hop_sec * mel_fps))
    margin = (chunk_frames - hop_frames) // 2
    keep_center = hop_frames

    feat_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    boundary_parts: list[torch.Tensor] = []
    mel_start = 0
    while mel_start < total_mel:
        mel_end = min(total_mel, mel_start + chunk_frames)
        valid_len = mel_end - mel_start
        m_np = mel[mel_start:mel_end]
        r_np = rms[mel_start:mel_end]
        if pad_to_chunk and valid_len < chunk_frames:
            m_np, r_np, mask_np = _pad_window_arrays(m_np, r_np, target_frames=chunk_frames)
        else:
            mask_np = np.ones((valid_len,), dtype=np.bool_)

        m_chunk = torch.from_numpy(m_np).unsqueeze(0).to(device)
        r_chunk = torch.from_numpy(r_np).unsqueeze(0).to(device)
        mask_chunk = torch.from_numpy(mask_np).unsqueeze(0).to(device)

        encoded = model.encode_audio_only(
            m_chunk, r_chunk, mask_chunk, return_boundary_features=True,
            track_mean=_tm, track_std=_ts,
        )
        feats_c, fmask_c, boundary_c = encoded

        feats_c = feats_c[:, :valid_len]
        fmask_c = fmask_c[:, :valid_len]
        boundary_c = boundary_c[:, :valid_len]

        is_first = mel_start == 0
        is_last = (mel_end >= total_mel) or (
            total_mel - (mel_start + hop_frames) <= (chunk_frames - hop_frames) // 2
        )

        lo = 0 if is_first else margin
        hi = feats_c.shape[1] if is_last else (margin + keep_center)
        if not is_first and lo >= feats_c.shape[1]:
            break
        feat_parts.append(feats_c[:, lo:hi])
        mask_parts.append(fmask_c[:, lo:hi])
        boundary_parts.append(
            boundary_c[:, min(boundary_c.shape[1], lo) : min(boundary_c.shape[1], hi)]
        )
        if is_last:
            break
        mel_start += hop_frames

    result = (torch.cat(feat_parts, dim=1), torch.cat(mask_parts, dim=1))
    return (*result, torch.cat(boundary_parts, dim=1))


def _group_lines_into_windows(
    lines: list[dict[str, Any]],
    total_sec: float,
    *,
    max_window_sec: float = 28.0,
) -> list[tuple[float, float, list[dict[str, Any]]]]:
    """Group consecutive timed lines into <= 28s windows matching training horizon."""

    windows: list[tuple[float, float, list[dict[str, Any]]]] = []
    cur: list[dict[str, Any]] = []
    cur_start = 0.0
    cur_end = 0.0

    for idx, ln in enumerate(lines):
        ls = float(ln["start"]) if ln.get("start") is not None else cur_end
        next_s = (
            float(lines[idx + 1]["start"])
            if idx + 1 < len(lines) and lines[idx + 1].get("start") is not None
            else None
        )
        raw_le = float(ln["end"]) if ln.get("end") is not None else (next_s if next_s is not None else min(total_sec, ls + 8.0))
        le = min(total_sec, max(ls + 0.05, min(raw_le, ls + max_window_sec - 1.0)))

        if not cur:
            cur = [dict(ln, start=ls, end=le)]
            cur_start = ls
            cur_end = le
            continue

        cand_span = max(cur_end, le) - cur_start
        if cand_span <= max_window_sec - 1.0:
            cur.append(dict(ln, start=ls, end=le))
            cur_end = max(cur_end, le)
        else:
            win_lo = max(0.0, cur_start - 0.4)
            win_hi = min(total_sec, max(cur_end + 0.4, win_lo + 1.0))
            windows.append((win_lo, win_hi, cur))
            cur = [dict(ln, start=ls, end=le)]
            cur_start = ls
            cur_end = le

    if cur:
        win_lo = max(0.0, cur_start - 0.4)
        win_hi = min(total_sec, max(cur_end + 0.4, win_lo + 1.0))
        windows.append((win_lo, win_hi, cur))
    return windows


def _align_windowed_line2word(
    model: VeyLrcAligner,
    mcfg: ModelConfig,
    tokenizer: MultilingualLyricTokenizer,
    mel: np.ndarray,
    rms: np.ndarray,
    parsed_doc: LyricDocument,
    device: torch.device,
    *,
    audio_duration: float,
    detect_bg: bool,
    bg_threshold: float,
    line_source: str,
    window_offset_sec: float = 0.0,
) -> tuple[LyricDocument, dict[str, Any]]:
    """Run line2word alignment in bounded windows and stitch back into one LyricDocument."""

    mel_fps = 100.0
    total_frames = mel.shape[0]
    max_win_sec = 12.8
    fixed_frames = int(round(max_win_sec * mel_fps))
    raw_lines = parsed_doc.to_dict().get("lines") or []
    windows = _group_lines_into_windows(raw_lines, audio_duration, max_window_sec=max_win_sec)
    if window_offset_sec:
        # Shift every window boundary by the offset (partition preserved);
        # words land at different in-window positions for ensembling.
        windows = [
            (
                max(0.0, lo - window_offset_sec),
                max(max(0.0, lo - window_offset_sec) + 0.1, hi - window_offset_sec),
                w_lines,
            )
            for lo, hi, w_lines in windows
        ]

    stitched_lines: list[LyricUnit] = []
    all_words_tel: list[dict[str, Any]] = []
    all_confs: list[float] = []
    uncertain_total = 0
    lead_total = 0
    bg_total = 0
    last_frame_summary: dict[str, Any] = {}
    word_counter = 0
    line_counter = 0
    any_syllables = False

    for win_lo, win_hi, w_lines in windows:
        f0 = max(0, int(round(win_lo * mel_fps)))
        f1 = min(total_frames, max(f0 + 10, int(round(win_hi * mel_fps))))
        actual_lo = f0 / mel_fps
        actual_dur = (f1 - f0) / mel_fps

        shifted_lines: list[dict[str, Any]] = []
        for ln in w_lines:
            c_ln = dict(ln)
            c_ln["start"] = round(max(0.0, float(ln["start"]) - actual_lo), 4)
            c_ln["end"] = round(min(actual_dur, max(c_ln["start"] + 0.04, float(ln["end"]) - actual_lo)), 4)
            c_ln.pop("children", None)
            shifted_lines.append(c_ln)

        sub_tok = tokenizer.encode_lines_payload(
            shifted_lines,
            language=parsed_doc.language,
            has_bg_annotations=parsed_doc.has_background_vocals(),
            metadata=dict(parsed_doc.metadata),
        )
        m_w, r_w, mask_w = _pad_window_arrays(
            mel[f0:f1],
            rms[f0:f1],
            target_frames=fixed_frames,
        )
        batch = collate_training_examples([(m_w, r_w, sub_tok, mask_w)], tokenizer, device)
        with torch.no_grad():
            out_t = _forward_model(
                model,
                batch,
                use_gold_line_windows=True,
            )
        out_np = {k: v.detach().cpu().numpy() for k, v in out_t.items()}

        sub_doc, sub_stats = decode_alignments(
            out_np,
            sub_tok,
            batch_index=0,
            mode="line2word",
            frame_seconds=mcfg.frame_seconds,
            audio_duration=actual_dur,
            detect_bg=detect_bg,
            bg_threshold=bg_threshold,
            monotonic_decode=bool(getattr(mcfg, "monotonic_decode", False)),
            span_competition_mode=str(getattr(mcfg, "span_competition_mode", "off")),
            use_v7_frame_onset=bool(getattr(mcfg, "decode_use_v7_frame_onset", False)),
            soft_blend=bool(getattr(mcfg, "decode_soft_blend", False)),
            adaptive_dp_pad=bool(getattr(mcfg, "decode_adaptive_dp_pad", False)),
        )
        last_frame_summary = dict(sub_stats.get("frame_summary") or {})
        uncertain_total += int(sub_stats.get("uncertain_units", 0))
        lead_total += int(sub_stats.get("lead_words", 0))
        bg_total += int(sub_stats.get("bg_words", 0))

        for ln in sub_doc.lines:
            ln.start = round(min(audio_duration, (ln.start or 0.0) + actual_lo), 3)
            ln.end = round(min(audio_duration, max(ln.start + 0.04, (ln.end or 0.0) + actual_lo)), 3)
            ln.source = line_source
            for ch in ln.children:
                ch.start = round(min(audio_duration, (ch.start or 0.0) + actual_lo), 3)
                ch.end = round(min(audio_duration, max(ch.start + mcfg.frame_seconds, (ch.end or 0.0) + actual_lo)), 3)
                for syl in ch.children:
                    syl.start = round(min(ch.end, max(ch.start, (syl.start or 0.0) + actual_lo)), 3)
                    syl.end = round(min(ch.end, max(syl.start, (syl.end or 0.0) + actual_lo)), 3)
                    any_syllables = True
                if ch.confidence is not None:
                    all_confs.append(ch.confidence)
            stitched_lines.append(ln)

        for wt in sub_stats.get("words_telemetry") or []:
            wt_copy = dict(wt)
            wt_copy["word_index"] = word_counter
            wt_copy["line_index"] = line_counter + int(wt_copy.get("line_index", 0))
            wt_copy["start"] = round(min(audio_duration, float(wt_copy["start"]) + actual_lo), 3)
            wt_copy["end"] = round(min(audio_duration, float(wt_copy["end"]) + actual_lo), 3)
            if isinstance(wt_copy.get("syllable_spans"), list):
                wt_copy["syllable_spans"] = [
                    {
                        "text": sp["text"],
                        "start": round(min(wt_copy["end"], max(wt_copy["start"], float(sp["start"]) + actual_lo)), 3),
                        "end": round(min(wt_copy["end"], max(wt_copy["start"], float(sp["end"]) + actual_lo)), 3),
                    }
                    for sp in wt_copy["syllable_spans"]
                ]
            all_words_tel.append(wt_copy)
            word_counter += 1
        line_counter += len(sub_doc.lines)

    doc = LyricDocument(
        plain_text="\n".join(u.text for u in stitched_lines),
        lines=stitched_lines,
        format="ttml",
        sync_type=SyncType.RICHSYNC.value,
        max_level=AnnotationLevel.SYLLABLE.value if any_syllables else AnnotationLevel.WORD.value,
        language=parsed_doc.language,
        metadata=dict(parsed_doc.metadata),
    )
    last_frame_summary["duration_sec"] = round(audio_duration, 3)
    return doc, {
        "mode": "line2word" if line_source == TimestampSource.ANNOTATION.value else "full",
        "uncertain_units": uncertain_total,
        "mean_confidence": round(float(np.mean(all_confs)) if all_confs else 0.0, 3),
        "lead_words": lead_total,
        "bg_words": bg_total,
        "frame_summary": last_frame_summary,
        "words_telemetry": all_words_tel,
    }


def _average_docs(docs: list[LyricDocument]) -> LyricDocument:
    """Median-aggregate word/syllable spans across ensemble passes, then span competition.

    Independent per-boundary medians can cross neighbouring words, so the
    decoder's per-stream span competition runs mandatorily after aggregation
    (even when the per-pass decode used the legacy push clamp).
    """

    base = docs[0]

    def _avg(vals: list[float | None]) -> float | None:
        present = sorted(v for v in vals if v is not None)
        if not present:
            return None
        mid = len(present) // 2
        med = present[mid] if len(present) % 2 else 0.5 * (present[mid - 1] + present[mid])
        return round(float(med), 3)

    def _spread(vals: list[float | None]) -> float:
        present = [v for v in vals if v is not None]
        if len(present) < 2:
            return 0.0
        arr = np.asarray(present, dtype=np.float64)
        return float(np.std(arr))

    def _structure_ok() -> bool:
        for other in docs[1:]:
            if len(other.lines) != len(base.lines):
                return False
            for ln_a, ln_b in zip(base.lines, other.lines, strict=True):
                if len(ln_a.children) != len(ln_b.children):
                    return False
                for wa, wb in zip(ln_a.children, ln_b.children, strict=True):
                    if len(wa.children) != len(wb.children):
                        return False
        return True

    if not _structure_ok():
        return base
    for li, ln_a in enumerate(base.lines):
        for wi, wa in enumerate(ln_a.children):
            peers = [d.lines[li].children[wi] for d in docs]
            wa.start = _avg([w.start for w in peers])
            wa.end = _avg([w.end for w in peers])
            confs = [w.confidence for w in peers if w.confidence is not None]
            if confs:
                base_conf = sum(confs) / len(confs)
                _sp = max(_spread([w.start for w in peers]), _spread([w.end for w in peers]))
                wa.confidence = round(base_conf * float(np.exp(-_sp / 0.04)), 4)
            for si, sa in enumerate(wa.children):
                syl_peers = [w.children[si] for w in peers]
                sa.start = _avg([s.start for s in syl_peers])
                sa.end = _avg([s.end for s in syl_peers])
            if wa.start is not None and wa.end is not None:
                for syl in wa.children:
                    if syl.start is not None:
                        syl.start = round(min(wa.end, max(wa.start, syl.start)), 3)
                    if syl.end is not None:
                        syl.end = round(min(wa.end, max(wa.start, syl.end)), 3)
    _enforce_stream_disjoint(base)
    return base


def _enforce_stream_disjoint(doc: LyricDocument) -> None:
    """Mandatory per-stream span competition over median-aggregated spans.

    Median aggregation is per-boundary independent, so neighbouring words
    can cross. The decoder's midpoint competition (shrink-only, lead/backing
    independent) resolves overlaps without inventing time.
    """
    for ln in doc.lines:
        words = ln.children
        if len(words) < 2:
            continue
        starts = np.array([w.start if w.start is not None else np.nan for w in words], dtype=np.float64)
        ends = np.array([w.end if w.end is not None else np.nan for w in words], dtype=np.float64)
        is_bg = np.array([bool(w.is_background) for w in words], dtype=bool)
        confs = np.array([(w.confidence or 0.0) for w in words], dtype=np.float64)
        cs, ce = apply_span_competition(
            starts, ends, is_bg=is_bg, confidences=confs, mode="midpoint", min_duration=0.02
        )
        for w, sv, ev in zip(words, cs, ce, strict=True):
            if w.start is not None and np.isfinite(sv):
                w.start = round(float(sv), 3)
            if w.end is not None and np.isfinite(ev):
                w.end = round(float(ev), 3)
            if w.start is not None and w.end is not None and w.end <= w.start:
                w.end = round(w.start + 0.02, 3)
            for syl in w.children:
                if syl.start is not None and w.start is not None:
                    syl.start = round(min(w.end, max(w.start, syl.start)), 3) if w.end is not None else syl.start
                if syl.end is not None and w.end is not None:
                    syl.end = round(min(w.end, max(w.start or 0.0, syl.end)), 3)


def _scale_doc_times(doc: LyricDocument, factor: float) -> None:
    def _scale(units: list[LyricUnit]) -> None:
        for u in units:
            if u.start is not None:
                u.start = round(u.start * factor, 3)
            if u.end is not None:
                u.end = round(u.end * factor, 3)
            _scale(u.children)

    _scale(doc.lines)


def _tempo_variant_doc(
    model: Any,
    mcfg: Any,
    tokenizer: Any,
    mel: np.ndarray,
    rms: np.ndarray,
    parsed_doc: LyricDocument,
    device: torch.device,
    *,
    factor: float,
    audio_duration: float,
    **kwargs: Any,
) -> LyricDocument:
    """Align tempo-stretched audio and map spans back to original time."""

    import copy as _copy

    import torch.nn.functional as F

    new_t = max(2, int(round(float(mel.shape[0]) * factor)))
    mel_t = (
        F.interpolate(torch.from_numpy(np.asarray(mel, dtype=np.float32)).T.unsqueeze(0),
                      size=new_t, mode="linear", align_corners=False)
        .squeeze(0).T.numpy()
    )
    rms_t = (
        F.interpolate(torch.from_numpy(np.asarray(rms, dtype=np.float32)).view(1, 1, -1),
                      size=new_t, mode="linear", align_corners=False)
        .view(-1).numpy()
    )
    doc_in = _copy.deepcopy(parsed_doc)
    _scale_doc_times(doc_in, 1.0 / factor)
    doc_out, _ = _align_windowed_line2word(
        model, mcfg, tokenizer, mel_t, rms_t, doc_in, device,
        audio_duration=audio_duration / factor, window_offset_sec=0.0, **kwargs,
    )
    _scale_doc_times(doc_out, factor)
    return doc_out


def _align_windowed_line2word_ensemble(*args: Any, **kwargs: Any) -> tuple[LyricDocument, dict[str, Any]]:
    """Multi-pass line2word: base + 3.2 s-shifted windows (tempo TTA opt-in).

    Different in-window positions across passes cancel position-dependent
    bias; spans are aggregated by median (robust to a bad pass) and the
    inter-pass spread damps confidence. Each extra pass is best-effort
    (logged fallback to the passes that succeeded). Disable with
    ``ensemble_inference=False`` in the model config.
    """

    doc, stats = _align_windowed_line2word(*args, **kwargs)
    mcfg = args[1] if len(args) > 1 else kwargs.get("mcfg")
    if mcfg is not None and not bool(getattr(mcfg, "ensemble_inference", True)):
        return doc, stats
    docs = [doc]
    try:
        doc2, _ = _align_windowed_line2word(*args, window_offset_sec=3.2, **kwargs)
        docs.append(doc2)
    except Exception as exc:
        logging.getLogger(__name__).warning("ensemble offset pass failed (%s)", exc)
    # Tempo-TTA passes are opt-in (ensemble_tempo_tta): linear mel interpolation
    # blurs the very onset transients Stage 3 localizes, so they are off by default.
    _tempo_on = bool(getattr(mcfg, "ensemble_tempo_tta", False)) if mcfg is not None else False
    # Tempo-TTA passes need positional args (model, mcfg, tokenizer, mel, rms, doc, device).
    if _tempo_on and len(args) >= 7:
        model, mcfg2, tokenizer, mel, rms, parsed_doc, device = args[:7]
        audio_duration = float(kwargs.get("audio_duration", 0.0) or 0.0)
        rest = {k: v for k, v in kwargs.items() if k != "audio_duration"}
        for factor in (0.95, 1.05):
            try:
                docs.append(
                    _tempo_variant_doc(
                        model, mcfg2, tokenizer, mel, rms, parsed_doc, device,
                        factor=factor, audio_duration=audio_duration, **rest,
                    )
                )
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "ensemble tempo pass %.2f failed (%s)", factor, exc
                )
    return _average_docs(docs), stats


def align_track(
    *,
    layout: Layout,
    lyrics_text: str,
    mode: AlignmentMode = "full",
    language: str | None = None,
    checkpoint: Path | None = None,
    local_audio_path: Path | None = None,
    source_url: str | None = None,
    device_spec: str = "auto",
    title: str | None = None,
    artist: str | None = None,
    album: str | None = None,
    isrc: str | None = None,
    detect_bg: bool = True,
    bg_threshold: float = 0.55,
    bg_parens: bool = False,
) -> tuple[LyricDocument, dict[str, Any]]:
    """Align lyrics with audio in one of the 3 modes using a trained checkpoint."""

    device = select_device(device_spec)
    ckpt_meta: dict[str, Any] = {}
    if checkpoint is not None and checkpoint.is_file():
        model, mcfg, ckpt_meta = load_checkpoint(checkpoint, device=device)
    else:
        mcfg = ModelConfig()
        model = VeyLrcAligner(mcfg).to(device)

    model.eval()
    tokenizer = MultilingualLyricTokenizer(
        max_word_bytes=mcfg.max_word_bytes,
    )

    parsed_in = parse_any(lyrics_text)
    if language and not parsed_in.language:
        parsed_in.language = language
    if bg_parens:
        apply_paren_bg_heuristic(parsed_in)
    tok = tokenizer.encode_lyrics_dict(parsed_in.to_dict())

    in_meta = parsed_in.metadata or {}
    ref = TrackReference(
        provider="align_cli",
        isrc=isrc or (str(in_meta.get("isrc")) if in_meta.get("isrc") else None),
        title=title or (str(in_meta.get("title")) if in_meta.get("title") else None) or (local_audio_path.stem if local_audio_path else None),
        artist=artist or (str(in_meta.get("artist")) if in_meta.get("artist") else None),
        album=album or (str(in_meta.get("album")) if in_meta.get("album") else None),
        source_url=source_url,
    )

    # Local-audio only (public model): the caller supplies a decoded 16 kHz
    # WAV they already hold. No downloading, no network access, no cookies.
    if local_audio_path is None:
        raise ValueError("align_track requires local_audio_path (a local 16 kHz WAV)")
    feats = extract_log_mel_features(Path(local_audio_path))
    _dur = float(np.asarray(feats["log_mel"]).shape[0]) * float(mcfg.frame_seconds)
    audio_info = AudioInfo(path=str(local_audio_path), duration=_dur, sample_rate=16000, channels=1, codec="wav", sha256="", bytes=0)

    mel = np.asarray(feats["log_mel"], dtype=np.float32)
    rms = np.asarray(feats["rms"], dtype=np.float32)

    long_thresh = 12.8
    if audio_info.duration > long_thresh and mode == "line2word" and any(ln.start is not None for ln in parsed_in.lines):
        doc, stats = _align_windowed_line2word_ensemble(
            model,
            mcfg,
            tokenizer,
            mel,
            rms,
            parsed_in,
            device,
            audio_duration=audio_info.duration,
            detect_bg=detect_bg,
            bg_threshold=bg_threshold,
            line_source=TimestampSource.ANNOTATION.value,
        )
    elif audio_info.duration > long_thresh and hasattr(model, "encode_audio_only"):
        batch = collate_training_examples([(mel, rms, tok)], tokenizer, device)
        with torch.no_grad():
            encoded = _encode_audio_chunked(
                model,
                mel,
                rms,
                device,
                chunk_sec=12.8,
                hop_sec=6.4,
                pad_to_chunk=True,
            )
            audio_feats, f_mask, boundary_feats = encoded
            out_t = model.forward_from_encoded(  # type: ignore[attr-defined]
                audio_feats=audio_feats,
                frame_mask=f_mask,
                boundary_feats=boundary_feats,
                language_ids=batch["language_ids"],
                word_bytes=batch["word_bytes"],
                word_byte_mask=batch["word_byte_mask"],
                word_mask=batch["word_mask"],
                word_script=batch["word_script"],
                word_line_idx=batch["word_line_idx"],
                line_mask=batch["line_mask"],
                word_syllables=batch.get("word_syllables"),
                word_agent=batch.get("word_agent"),
                syl_mask=batch.get("syl_mask"),
            )
        out_np = {k: v.detach().cpu().numpy() for k, v in out_t.items()}
        stage1_doc, stats = decode_alignments(
            out_np,
            tok,
            batch_index=0,
            mode="plain2line",
            frame_seconds=mcfg.frame_seconds,
            audio_duration=audio_info.duration,
            detect_bg=detect_bg,
            bg_threshold=bg_threshold,
            monotonic_decode=bool(getattr(mcfg, "monotonic_decode", False)),
            span_competition_mode=str(getattr(mcfg, "span_competition_mode", "off")),
            use_v7_frame_onset=bool(getattr(mcfg, "decode_use_v7_frame_onset", False)),
            soft_blend=bool(getattr(mcfg, "decode_soft_blend", False)),
            adaptive_dp_pad=bool(getattr(mcfg, "decode_adaptive_dp_pad", False)),
        )
        if mode == "plain2line":
            doc = stage1_doc
        else:
            doc, stats = _align_windowed_line2word_ensemble(
                model,
                mcfg,
                tokenizer,
                mel,
                rms,
                stage1_doc,
                device,
                audio_duration=audio_info.duration,
                detect_bg=detect_bg,
                bg_threshold=bg_threshold,
                line_source=TimestampSource.MODEL_WORD.value,
                )
    else:
        m_w, r_w, mask_w = _pad_window_arrays(mel, rms, target_frames=1280)
        batch = collate_training_examples([(m_w, r_w, tok, mask_w)], tokenizer, device)
        with torch.no_grad():
            out_t = _forward_model(
                model,
                batch,
                use_gold_line_windows=(mode == "line2word"),
                )
        out_np = {k: v.detach().cpu().numpy() for k, v in out_t.items()}
        if audio_info.duration > long_thresh and mode == "full":
            stage1_doc, _ = decode_alignments(
                out_np,
                tok,
                batch_index=0,
                mode="plain2line",
                frame_seconds=mcfg.frame_seconds,
                audio_duration=audio_info.duration,
                detect_bg=detect_bg,
                bg_threshold=bg_threshold,
                monotonic_decode=bool(getattr(mcfg, "monotonic_decode", False)),
                span_competition_mode=str(getattr(mcfg, "span_competition_mode", "off")),
                use_v7_frame_onset=bool(getattr(mcfg, "decode_use_v7_frame_onset", False)),
                soft_blend=bool(getattr(mcfg, "decode_soft_blend", False)),
                adaptive_dp_pad=bool(getattr(mcfg, "decode_adaptive_dp_pad", False)),
            )
            doc, stats = _align_windowed_line2word_ensemble(
                model,
                mcfg,
                tokenizer,
                mel,
                rms,
                stage1_doc,
                device,
                audio_duration=audio_info.duration,
                detect_bg=detect_bg,
                bg_threshold=bg_threshold,
                line_source=TimestampSource.MODEL_WORD.value,
                )
        else:
            doc, stats = decode_alignments(
                out_np,
                tok,
                batch_index=0,
                mode=mode,
                frame_seconds=mcfg.frame_seconds,
                audio_duration=audio_info.duration,
                detect_bg=detect_bg,
                bg_threshold=bg_threshold,
                monotonic_decode=bool(getattr(mcfg, "monotonic_decode", False)),
                span_competition_mode=str(getattr(mcfg, "span_competition_mode", "off")),
                use_v7_frame_onset=bool(getattr(mcfg, "decode_use_v7_frame_onset", False)),
                soft_blend=bool(getattr(mcfg, "decode_soft_blend", False)),
                adaptive_dp_pad=bool(getattr(mcfg, "decode_adaptive_dp_pad", False)),
            )

    release_memory()
    doc.language = parsed_in.language or language
    if ref.artist and not doc.metadata.get("artist"):
        doc.metadata["artist"] = ref.artist
    if ref.title and not doc.metadata.get("title"):
        doc.metadata["title"] = ref.title
    ref.duration = audio_info.duration

    prov = Provenance(provider="vey-lrc-model")
    sample_stub = TrainingSample(
        sample_id="infer",
        track=ref,
        audio=audio_info,
        lyrics=doc,
        provenance=prov,
        split="infer",
    )
    full_json = doc.to_dict()
    full_json["track"] = ref.to_dict()
    full_json["audio"] = audio_info.to_dict()
    full_json["provenance"] = prov.to_dict()
    full_json["decoder_stats"] = {k: v for k, v in stats.items() if k != "words_telemetry"}
    if "frame_summary" in stats:
        full_json["frame_summary"] = stats["frame_summary"]
    if "words_telemetry" in stats:
        full_json["words_telemetry"] = stats["words_telemetry"]

    meta = {
        "mode": mode,
        "duration": audio_info.duration,
        "decoder_stats": stats,
        "ttml": render_ttml(sample_stub),
        "lrc": render_lrc(sample_stub, include_bg_tags=False),
        "lrc_bg": render_lrc(sample_stub, include_bg_tags=True),
        "json": json.loads(json.dumps(full_json, ensure_ascii=False)),
    }
    return doc, meta
