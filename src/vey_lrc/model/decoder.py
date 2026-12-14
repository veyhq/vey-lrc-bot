"""Monotonic forced-alignment DP decoder & 3-stage inference post-processor."""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..models import (
    AnnotationLevel,
    LyricDocument,
    LyricUnit,
    SyncType,
    TimestampSource,
)
from .network import FRAME_SECONDS
from .syllables import split_word_into_syllables
from .tokenizer import TokenizedLyrics

AlignmentMode = Literal["plain2line", "line2word", "full"]

#: Anything shorter is physically implausible for a sung word and usually means the
#: monotonic DP path collapsed the unit into its 2-frame minimum.
MIN_WORD_SECONDS = 0.08

#: Cap for growing a collapsed span from the continuous regression. The v6 model
#: has no duration head, so its start/end regression is the only span estimate;
#: refuse to trust it for implausibly long "words" that a 2-frame DP span cannot
#: have been.
MAX_REPAIR_SECONDS = 1.0


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True) + 1e-12)


def monotonic_dp_spans(
    unit_frame_logprobs: np.ndarray,
    *,
    frame_seconds: float = FRAME_SECONDS,
    min_frame: int = 0,
    max_frame: int | None = None,
    min_dur_frames: int = 2,
    blank_penalty: float = 0.05,
    blank_frame_scores: np.ndarray | None = None,
    onset_probs: np.ndarray | None = None,
    offset_probs: np.ndarray | None = None,
    start_frame_bonuses: np.ndarray | None = None,
    end_frame_bonuses: np.ndarray | None = None,
    unit_stay_bonuses: np.ndarray | None = None,
) -> list[tuple[float, float, float]]:
    """Find monotonic start/end timestamps (seconds) + confidence score per unit.

    Vectorized O(N * T_win) Viterbi path forcing every unit ``0..N-1`` to
    occur monotonically separated by optional silence states, augmented by
    boundary onset/offset rewards, v5 start/end affinity bonuses, and syllable-count
    stay priors.
    """

    n_units, t_total = unit_frame_logprobs.shape
    if n_units == 0 or t_total == 0:
        return []

    lo = max(0, int(min_frame))
    hi = min(t_total, int(max_frame) if max_frame is not None else t_total)
    if hi <= lo:
        hi = min(t_total, lo + 1)

    sub = unit_frame_logprobs[:, lo:hi].astype(np.float64, copy=False)
    t_win = sub.shape[1]

    # Fallback when window is too short for strict spacing.
    if t_win < n_units:
        t0 = lo * frame_seconds
        t1 = hi * frame_seconds
        step = max(0.02, (t1 - t0) / max(1, n_units))
        return [
            (round(t0 + i * step, 3), round(t0 + (i + 1) * step, 3), 0.25)
            for i in range(n_units)
        ]

    on_sub = onset_probs[lo:hi] if onset_probs is not None else None
    off_sub = offset_probs[lo:hi] if offset_probs is not None else None
    blk_sub = blank_frame_scores[lo:hi] if blank_frame_scores is not None else None
    start_sub = start_frame_bonuses[:, lo:hi] if start_frame_bonuses is not None else None
    end_sub = end_frame_bonuses[:, lo:hi] if end_frame_bonuses is not None else None

    # 2*N + 1 states: even indices = gap/silence, odd indices = unit i.
    n_states = 2 * n_units + 1
    neg_inf = -1e9
    dp = np.full(n_states, neg_inf, dtype=np.float64)
    dp[0] = float(blk_sub[0]) if blk_sub is not None else 0.0
    if n_states > 1:
        s0_bonus = float(start_sub[0, 0]) if start_sub is not None else 0.0
        dp[1] = float(sub[0, 0]) + (0.30 * float(on_sub[0]) if on_sub is not None else 0.0) + s0_bonus

    bp = np.zeros((t_win, n_states), dtype=np.int32)
    even_idx = np.arange(0, n_states, 2)
    odd_idx = np.arange(1, n_states, 2)
    stay_vec = (
        np.asarray(unit_stay_bonuses, dtype=np.float64)
        if unit_stay_bonuses is not None
        else np.full(n_units, 0.02, dtype=np.float64)
    )

    state_indices = np.arange(n_states, dtype=np.int32)
    cand_buf = np.empty((3, n_states), dtype=np.float64)
    emit_vec = np.zeros(n_states, dtype=np.float64)

    for t in range(1, t_win):
        on_bonus = 0.35 * float(on_sub[t]) if on_sub is not None else 0.0
        off_bonus = 0.35 * float(off_sub[t - 1]) if off_sub is not None else 0.0
        blk_emit = float(blk_sub[t]) if blk_sub is not None else 0.0

        # 0: stay in same state
        cand_buf[0] = dp
        cand_buf[0, even_idx] -= blank_penalty
        cand_buf[0, odd_idx] += stay_vec

        # 1: transition from s - 1
        cand_buf[1].fill(neg_inf)
        cand_buf[1, 1:] = dp[:-1]
        cand_buf[1, odd_idx] += on_bonus
        cand_buf[1, even_idx[1:]] += off_bonus
        if start_sub is not None:
            cand_buf[1, odd_idx] += start_sub[:, t]
        if end_sub is not None:
            cand_buf[1, even_idx[1:]] += end_sub[:, t - 1]

        # 2: skip silence (s - 2 -> odd s >= 3)
        cand_buf[2].fill(neg_inf)
        if n_units >= 2:
            cand_buf[2, 3::2] = dp[1:-2:2] + on_bonus + off_bonus
            if start_sub is not None:
                cand_buf[2, 3::2] += start_sub[1:, t]
            if end_sub is not None:
                cand_buf[2, 3::2] += end_sub[:-1, t - 1]

        choice = np.argmax(cand_buf, axis=0)
        best_val = cand_buf[choice, state_indices]
        bp[t] = state_indices - choice

        emit_vec[even_idx] = blk_emit
        emit_vec[odd_idx] = sub[:, t]
        dp = best_val + emit_vec

    # End in last unit or trailing silence.
    last_unit_state = n_states - 2
    last_sil_state = n_states - 1
    cur = last_sil_state if dp[last_sil_state] >= dp[last_unit_state] else last_unit_state
    if dp[cur] <= neg_inf / 2:
        cur = int(np.argmax(dp))

    path = np.zeros(t_win, dtype=np.int32)
    for t in range(t_win - 1, -1, -1):
        path[t] = cur
        if t > 0:
            cur = int(bp[t, cur])

    results: list[tuple[float, float, float]] = []
    for i in range(n_units):
        active = np.where(path == (2 * i + 1))[0]
        if active.size == 0:
            prev_end = results[-1][1] if results else lo * frame_seconds
            rem = max(1, n_units - i)
            budget = max(min_dur_frames * frame_seconds, (hi * frame_seconds - prev_end) / rem)
            s_t = round(prev_end, 3)
            e_t = round(min(hi * frame_seconds, prev_end + budget), 3)
            results.append((s_t, max(s_t + 0.02, e_t), 0.25))
            continue

        f_start = lo + int(active[0])
        f_end = lo + int(active[-1]) + 1
        if f_end - f_start < min_dur_frames:
            f_end = min(hi, f_start + min_dur_frames)
        mean_lp = float(np.mean(sub[i, f_start - lo : f_end - lo]))
        conf = float(1.0 / (1.0 + np.exp(-np.clip(mean_lp + 0.5, -15.0, 15.0))))
        results.append(
            (
                round(f_start * frame_seconds, 3),
                round(max((f_start + 1) * frame_seconds, f_end * frame_seconds), 3),
                round(conf, 3),
            )
        )

    # Guarantee monotonic non-overlapping times across units.
    for i in range(1, len(results)):
        prev_e = results[i - 1][1]
        s_t, e_t, conf = results[i]
        if s_t < prev_e:
            s_t = prev_e
        if e_t <= s_t:
            e_t = round(s_t + frame_seconds, 3)
        results[i] = (round(s_t, 3), round(e_t, 3), conf)
    return results


#: Span-competition modes for :func:`decode_alignments` (opt-in, default off).
#: ``"off"`` is byte-identical legacy decode; ``"midpoint"`` splits an overlap
#: interval at its midpoint; ``"confidence_duration"`` splits it in proportion
#: to confidence*duration claim weights (duration fallback, see below).
SpanCompetitionMode = Literal["off", "midpoint", "confidence_duration"]
SPAN_COMPETITION_MODES: tuple[str, ...] = ("off", "midpoint", "confidence_duration")


def _span_competition_weight(duration: float, confidence: float | None) -> float:
    """Positive claim weight for one side of an overlap split.

    ``confidence_duration`` mode multiplies the clipped confidence by the
    current span duration. Missing/invalid confidence falls back to duration
    alone; missing/invalid duration falls back to confidence alone; if both
    are unavailable the weight is 1.0 (equal split). Weights are always > 0.
    """
    dur = float(duration) if np.isfinite(duration) and duration > 0 else None
    conf: float | None = None
    if confidence is not None and np.isfinite(confidence):
        conf = min(1.0, max(float(confidence), 1e-6))
    if conf is not None and dur is not None:
        return conf * dur
    if conf is not None:
        return conf
    if dur is not None:
        return dur
    return 1.0


def _validate_span_arrays(
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    is_bg: np.ndarray | None,
    confidences: np.ndarray | None,
    min_duration: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    s = np.asarray(starts, dtype=np.float64)
    e = np.asarray(ends, dtype=np.float64)
    if s.ndim != 1 or e.ndim != 1 or s.shape != e.shape:
        raise ValueError(f"starts/ends must be 1-D arrays of equal shape, got {s.shape} / {e.shape}")
    if is_bg is None:
        bg = np.zeros(s.shape, dtype=bool)
    else:
        bg = np.asarray(is_bg, dtype=bool)
        if bg.shape != s.shape:
            raise ValueError(f"is_bg shape {bg.shape} does not match spans shape {s.shape}")
    conf: np.ndarray | None = None
    if confidences is not None:
        conf = np.asarray(confidences, dtype=np.float64)
        if conf.shape != s.shape:
            raise ValueError(f"confidences shape {conf.shape} does not match spans shape {s.shape}")
    if not np.isfinite(min_duration) or float(min_duration) < 0.0:
        raise ValueError(f"min_duration must be finite and >= 0, got {min_duration!r}")
    return s, e, bg, conf


def _cut_is_feasible(x: float, *, start_a: float, end_b: float, min_duration: float) -> bool:
    """True when cut ``x`` leaves both spans with duration >= ``min_duration``
    (and strictly positive, so an inversion/zero span is never created)."""
    return x - start_a >= min_duration and end_b - x >= min_duration and x > start_a and x < end_b


def _correct_overlapping_spans(
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    is_bg: np.ndarray,
    confidences: np.ndarray | None,
    mode: str,
    min_duration: float,
    eligible_as_next: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shrink-only same-stream overlap correction (shared private core).

    Adjacent pairs are consecutive words inside each stream subsequence
    (lead/backing interleaving preserved; streams never interact). Pairs are
    processed left-to-right and later pairs see already-corrected spans, so
    a corrected pair stays corrected. Every move only shrinks a span
    (``end_i`` moves down and/or ``start_{i+1}`` moves up to a common cut).

    ``eligible_as_next[b]`` (when given) gates the pair ending at word ``b``;
    the prediction-only wrapper passes ``None`` (all pairs eligible) and the
    oracle wrapper passes a gold-disjoint mask. This core never sees gold.
    """
    s = np.array(starts, dtype=np.float64, copy=True)
    e = np.array(ends, dtype=np.float64, copy=True)
    for stream_flag in (False, True):
        idxs = [i for i, bg in enumerate(is_bg) if bool(bg) == stream_flag]
        for pos in range(1, len(idxs)):
            a, b = idxs[pos - 1], idxs[pos]
            if eligible_as_next is not None and not bool(eligible_as_next[b]):
                continue
            sa, ea, sb, eb = float(s[a]), float(e[a]), float(s[b]), float(e[b])
            if not (np.isfinite(sa) and np.isfinite(ea) and np.isfinite(sb) and np.isfinite(eb)):
                continue
            if ea <= sb:
                continue  # disjoint or touching: no-op
            if ea <= sa or eb <= sb:
                continue  # invalid input span: never invent a repair here
            lo, hi = sb, ea  # overlap interval [start_b, end_a]; lo < hi here

            if mode == "midpoint":
                cut = 0.5 * (lo + hi)
            else:  # confidence_duration
                ca = float(confidences[a]) if confidences is not None else None
                cb = float(confidences[b]) if confidences is not None else None
                wa = _span_competition_weight(ea - sa, ca)
                wb = _span_competition_weight(eb - sb, cb)
                cut = lo + (hi - lo) * (wa / (wa + wb))
            if lo <= cut <= hi and _cut_is_feasible(cut, start_a=sa, end_b=eb, min_duration=min_duration):
                e[a] = cut
                s[b] = cut
            elif _cut_is_feasible(sb, start_a=sa, end_b=eb, min_duration=min_duration):
                e[a] = sb  # truncate end_a only (e.g. contained spans)
            elif _cut_is_feasible(ea, start_a=sa, end_b=eb, min_duration=min_duration):
                s[b] = ea  # push start_b only (e.g. start inversions)
            # else: no shrink-only cut keeps both durations valid; leave the
            # pair untouched rather than create an inversion/negative span.
    return s, e


def apply_span_competition(
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    is_bg: np.ndarray | None = None,
    confidences: np.ndarray | None = None,
    mode: SpanCompetitionMode = "off",
    min_duration: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Prediction-only overlap correction for adjacent same-stream spans.

    For each adjacent same-stream pair with ``end_i > start_{i+1}`` the
    overlap interval ``[start_{i+1}, end_i]`` is split at a cut point:
    ``end_i`` and ``start_{i+1}`` both move to the cut (midpoint, or a
    confidence*duration-weighted point when ``mode="confidence_duration"``
    and ``confidences`` are given; duration-only fallback when they are not).
    Disjoint/touching pairs are untouched, lead and backing streams are
    corrected independently, and moves are shrink-only with fallbacks
    (truncate ``end_i`` to ``start_{i+1}``, else push ``start_{i+1}`` to
    ``end_i``) so a correction never creates an inversion or a
    negative/zero duration. Pairs with no valid shrink-only cut (e.g.
    equal-start containment) are left as-is. Input arrays are not mutated.

    This deployable path deliberately accepts no gold spans. Inputs that are
    non-finite or already invalid (``end <= start``) are left untouched.
    """
    if mode not in SPAN_COMPETITION_MODES:
        raise ValueError(f"mode must be one of {SPAN_COMPETITION_MODES}, got {mode!r}")
    s, e, bg, conf = _validate_span_arrays(
        starts, ends, is_bg=is_bg, confidences=confidences, min_duration=min_duration
    )
    if mode == "off":
        return np.array(s, dtype=np.float64, copy=True), np.array(e, dtype=np.float64, copy=True)
    return _correct_overlapping_spans(
        s,
        e,
        is_bg=bg,
        confidences=conf,
        mode=mode,
        min_duration=float(min_duration),
        eligible_as_next=None,
    )


def apply_oracle_gold_disjoint_span_competition(
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    gold_starts: np.ndarray,
    gold_ends: np.ndarray,
    is_bg: np.ndarray | None = None,
    confidences: np.ndarray | None = None,
    mode: SpanCompetitionMode = "midpoint",
    min_duration: float = 0.0,
    oracle_gold_disjoint_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """ORACLE DIAGNOSTIC ONLY -- GOLD LEAKAGE, NON-DEPLOYABLE.

    Applies the same correction as :func:`apply_span_competition` but only to
    adjacent same-stream pairs whose GOLD spans are disjoint
    (``gold_end_i <= gold_start_{i+1}``), giving an upper-bound estimate of
    overlap correction. Never wire this into inference: gold spans are
    unavailable at decode time and using them leaks label information.

    Requires the explicit ``oracle_gold_disjoint_only=True`` opt-in (default
    ``False`` raises) so oracle numbers cannot be produced accidentally by
    prediction-path defaults. Kept strictly separate from the deployable
    helper, which accepts no gold arguments at all.
    """
    if not oracle_gold_disjoint_only:
        raise ValueError(
            "apply_oracle_gold_disjoint_span_competition is an oracle diagnostic "
            "(gold leakage, non-deployable) and requires "
            "oracle_gold_disjoint_only=True; use apply_span_competition for the "
            "prediction-only path"
        )
    if mode not in SPAN_COMPETITION_MODES:
        raise ValueError(f"mode must be one of {SPAN_COMPETITION_MODES}, got {mode!r}")
    s, e, bg, conf = _validate_span_arrays(
        starts, ends, is_bg=is_bg, confidences=confidences, min_duration=min_duration
    )
    gs = np.asarray(gold_starts, dtype=np.float64)
    ge = np.asarray(gold_ends, dtype=np.float64)
    if gs.ndim != 1 or ge.ndim != 1 or gs.shape != s.shape or ge.shape != s.shape:
        raise ValueError(f"gold_starts/gold_ends shapes {gs.shape} / {ge.shape} must match spans {s.shape}")
    if mode == "off":
        return np.array(s, dtype=np.float64, copy=True), np.array(e, dtype=np.float64, copy=True)
    eligible = np.zeros(s.shape, dtype=bool)
    for stream_flag in (False, True):
        idxs = [i for i, flag in enumerate(bg) if bool(flag) == stream_flag]
        for pos in range(1, len(idxs)):
            a, b = idxs[pos - 1], idxs[pos]
            eligible[b] = bool(np.isfinite(ge[a]) and np.isfinite(gs[b]) and ge[a] <= gs[b])
    return _correct_overlapping_spans(
        s,
        e,
        is_bg=bg,
        confidences=conf,
        mode=mode,
        min_duration=float(min_duration),
        eligible_as_next=eligible,
    )


def decode_alignments(
    outputs: dict[str, np.ndarray],
    tokenized: TokenizedLyrics,
    *,
    batch_index: int = 0,
    mode: AlignmentMode = "full",
    frame_seconds: float = FRAME_SECONDS,
    audio_duration: float | None = None,
    uncertain_threshold: float = 0.35,
    detect_bg: bool = True,
    bg_threshold: float = 0.55,
    emit_syllables: bool = True,
    monotonic_decode: bool = False,
    span_competition_mode: SpanCompetitionMode = "off",
    use_v7_frame_onset: bool = False,
    soft_blend: bool = False,
    adaptive_dp_pad: bool = False,
) -> tuple[LyricDocument, dict[str, object]]:
    """Decode model forward outputs for one sample into a :class:`LyricDocument`.

    Modes:
    - ``plain2line``: Stage 1 only -> produces ``linesync`` document.
    - ``line2word``: Stage 2 + Stage 3 inside provided line windows -> ``richsync``.
    - ``full``: End-to-end Stage 1 -> Stage 2 -> Stage 3 refinement -> ``richsync``.

    ``monotonic_decode=True`` (tiny5m-v2 opt-in) uses the pure monotonic-DP
    spans unblended instead of the default 0.65*DP + 0.35*regression blend;
    per-stream non-crossing clamps below apply in both modes.

    Decode-package opt-ins (all default off = legacy decode):
    - ``use_v7_frame_onset``: blend Stage-3 frame onset/offset probs 50/50
      with the Stage-2 word-boundary probs for DP bonuses and peak snapping.
    - ``soft_blend``: confidence-weighted soft blend of DP spans with the
      regression spans instead of the hard 0.35 s gate.
    - ``adaptive_dp_pad``: per-line DP window pad grows with ``line_exp_std``
      (clamped 0.15..0.75 s) instead of the fixed 0.15 s.

    ``span_competition_mode`` (opt-in, default ``"off"`` = legacy decode
    byte-identical) instead splits each same-stream overlap interval inside
    a line (see :func:`apply_span_competition`): the legacy push of
    ``start_{i+1}`` to ``end_i`` is deferred, the overlap is split at the
    midpoint / confidence-duration-weighted cut, and the legacy push remains
    only as a safety clamp for pairs no shrink-only cut can resolve.
    Lead/backing are corrected independently, exactly like the legacy clamp.
    Prediction-only: this function accepts no gold spans (the oracle
    diagnostic is the separate ``apply_oracle_gold_disjoint_span_competition``
    helper, never called here).
    """
    if span_competition_mode not in SPAN_COMPETITION_MODES:
        raise ValueError(
            f"span_competition_mode must be one of {SPAN_COMPETITION_MODES}, got {span_competition_mode!r}"
        )

    f_mask = outputs["frame_mask"][batch_index].astype(bool)
    n_valid_frames = max(1, int(np.sum(f_mask)))
    max_dur = float(audio_duration) if audio_duration else n_valid_frames * frame_seconds

    vocal_logits = outputs["vocal_logits"][batch_index, :n_valid_frames]
    vocal_probs = 1.0 / (1.0 + np.exp(-np.clip(vocal_logits, -20.0, 20.0)))

    frame_bg_probs: np.ndarray | None = None
    if "frame_bg_logit" in outputs:
        fb_logits = outputs["frame_bg_logit"][batch_index, :n_valid_frames]
        frame_bg_probs = 1.0 / (1.0 + np.exp(-np.clip(fb_logits, -20.0, 20.0)))

    line_bnd_logits = outputs["line_boundary_logits"][batch_index, :n_valid_frames]
    line_bnd_probs = 1.0 / (1.0 + np.exp(-np.clip(line_bnd_logits, -20.0, 20.0)))
    line_onset_probs = line_bnd_probs[:, 0]
    line_offset_probs = line_bnd_probs[:, 1]

    word_bnd_logits = outputs["word_boundary_logits"][batch_index, :n_valid_frames]
    word_bnd_probs = 1.0 / (1.0 + np.exp(-np.clip(word_bnd_logits, -20.0, 20.0)))
    word_onset_probs = word_bnd_probs[:, 0]
    word_offset_probs = word_bnd_probs[:, 1]
    if use_v7_frame_onset and "v7_frame_onset_logits" in outputs and "v7_frame_offset_logits" in outputs:
        _on3 = 1.0 / (1.0 + np.exp(-np.clip(outputs["v7_frame_onset_logits"][batch_index, :n_valid_frames], -20.0, 20.0)))
        _off3 = 1.0 / (1.0 + np.exp(-np.clip(outputs["v7_frame_offset_logits"][batch_index, :n_valid_frames], -20.0, 20.0)))
        word_onset_probs = 0.5 * word_onset_probs + 0.5 * _on3
        word_offset_probs = 0.5 * word_offset_probs + 0.5 * _off3

    n_lines = tokenized.num_lines
    n_words = tokenized.num_words

    # --- Stage 1: Line alignment ---
    line_logits = outputs["line_frame_logits"][batch_index, :n_lines, :n_valid_frames]
    has_blank = "frame_blank_logit" in outputs
    frame_blank = outputs["frame_blank_logit"][batch_index, :n_valid_frames] if has_blank else None

    if has_blank and frame_blank is not None:
        line_lp = 0.6 * (line_logits - frame_blank[None, :]) + 0.4 * (
            _log_softmax(line_logits, axis=-1) + np.log(max(2.0, float(n_valid_frames)))
        )
        line_blank_scores: np.ndarray | None = np.zeros(n_valid_frames, dtype=np.float64)
    else:
        line_lp = (
            _log_softmax(line_logits, axis=-1)
            + np.log(max(2.0, float(n_valid_frames)))
            + 0.35 * np.log(np.clip(vocal_probs, 1e-3, 1.0))[None, :]
        )
        line_blank_scores = 0.45 * np.log(np.clip(1.0 - vocal_probs, 1e-3, 1.0))

    line_start_bonuses: np.ndarray | None = None
    line_end_bonuses: np.ndarray | None = None
    if "line_start_logits" in outputs:
        ls_raw = outputs["line_start_logits"][batch_index, :n_lines, :n_valid_frames]
        line_start_bonuses = 0.35 * (_log_softmax(ls_raw, axis=-1) + np.log(max(2.0, float(n_valid_frames))))
    if "line_end_logits" in outputs:
        le_raw = outputs["line_end_logits"][batch_index, :n_lines, :n_valid_frames]
        line_end_bonuses = 0.35 * (_log_softmax(le_raw, axis=-1) + np.log(max(2.0, float(n_valid_frames))))

    dp_lines = monotonic_dp_spans(
        line_lp,
        frame_seconds=frame_seconds,
        min_frame=0,
        max_frame=n_valid_frames,
        min_dur_frames=4,
        blank_frame_scores=line_blank_scores,
        onset_probs=line_onset_probs,
        offset_probs=line_offset_probs,
        start_frame_bonuses=line_start_bonuses,
        end_frame_bonuses=line_end_bonuses,
    )

    pred_l_s = outputs["pred_line_start"][batch_index, :n_lines]
    pred_l_e = outputs["pred_line_end"][batch_index, :n_lines]
    pred_l_conf = 1.0 / (1.0 + np.exp(-np.clip(outputs["pred_line_conf_logit"][batch_index, :n_lines], -20.0, 20.0)))

    _line_exp_std = (
        outputs["line_exp_std"][batch_index, :n_lines].astype(np.float64)
        if "line_exp_std" in outputs else np.zeros(n_lines, dtype=np.float64)
    )
    resolved_lines: list[tuple[float, float, float, float]] = []
    for li, line_tok in enumerate(tokenized.lines):
        if mode == "line2word" and line_tok.start is not None:
            l_s = float(line_tok.start)
            if line_tok.end is not None:
                l_e = float(line_tok.end)
            else:
                n_lw = max(1, line_tok.word_end_idx - line_tok.word_start_idx)
                est_end = l_s + min(10.0, max(1.5, 0.45 * n_lw))
                dp_end = dp_lines[li][1] if dp_lines[li][1] > l_s + 0.15 else est_end
                l_e = min(max_dur, max(l_s + 0.2, dp_end))
            resolved_lines.append((round(l_s, 3), round(max(l_s + 0.04, l_e), 3), 1.0, float(_line_exp_std[li]) if li < _line_exp_std.shape[0] else 0.0))
        else:
            dp_s, dp_e, dp_c = dp_lines[li]
            ps_val = float(pred_l_s[li])
            pe_val = float(pred_l_e[li])
            s_t = 0.70 * dp_s + 0.30 * ps_val if abs(ps_val - dp_s) <= 0.6 else dp_s
            e_t = 0.70 * dp_e + 0.30 * pe_val if abs(pe_val - dp_e) <= 0.6 else dp_e
            if resolved_lines and s_t < resolved_lines[-1][1]:
                s_t = resolved_lines[-1][1]
            e_t = min(max_dur, max(s_t + 0.05, e_t))
            conf = float(0.5 * dp_c + 0.5 * pred_l_conf[li])
            resolved_lines.append((round(s_t, 3), round(e_t, 3), round(conf, 3), float(_line_exp_std[li]) if li < _line_exp_std.shape[0] else 0.0))

    frame_summary = {
        "valid_frames": n_valid_frames,
        "duration_sec": round(n_valid_frames * frame_seconds, 3),
        "mean_vocal_prob": round(float(np.mean(vocal_probs)), 4),
        "mean_bg_prob": round(float(np.mean(frame_bg_probs)), 4) if frame_bg_probs is not None else 0.0,
        "bg_active_seconds": round(float(np.sum(frame_bg_probs >= bg_threshold) * frame_seconds), 3) if frame_bg_probs is not None else 0.0,
        "word_onset_peaks": int(np.sum(word_onset_probs >= 0.55)),
        "word_offset_peaks": int(np.sum(word_offset_probs >= 0.55)),
    }

    # If plain2line only, return line-synced LyricDocument directly.
    if mode == "plain2line":
        units: list[LyricUnit] = []
        uncertain_lines = 0
        for li, line_tok in enumerate(tokenized.lines):
            l_s, l_e, conf, _lstd = resolved_lines[li]
            if conf < uncertain_threshold:
                uncertain_lines += 1
            units.append(
                LyricUnit(
                    level=AnnotationLevel.LINE.value,
                    text=line_tok.text,
                    start=l_s,
                    end=l_e,
                    source=TimestampSource.MODEL_LINE.value,
                    confidence=conf,
                    role="x-bg" if line_tok.is_background else None,
                    agent=line_tok.agent_name,
                    song_part=line_tok.song_part,
                    is_background=line_tok.is_background,
                )
            )
        doc = LyricDocument(
            plain_text="\n".join(u.text for u in units),
            lines=units,
            format="lrc",
            sync_type=SyncType.LINESYNC.value,
            max_level=AnnotationLevel.LINE.value,
            metadata=dict(tokenized.metadata),
        )
        return doc, {
            "mode": mode,
            "uncertain_units": uncertain_lines,
            "mean_confidence": round(float(np.mean([u.confidence or 0.0 for u in units])) if units else 0.0, 3),
            "frame_summary": frame_summary,
        }

    # --- Stage 2 & Stage 3: Line-constrained Word Alignment + Backing Vocal Detection ---
    word_logits = outputs["word_frame_logits"][batch_index, :n_words, :n_valid_frames]
    def _build_word_lp(wis: list[int], w_lo: int, w_hi: int, *, is_bg_stream: bool = False) -> tuple[np.ndarray, np.ndarray]:
        sub_logits = word_logits[wis, w_lo:w_hi]
        t_local = max(2.0, float(w_hi - w_lo))
        local_lp = _log_softmax(sub_logits, axis=-1) + np.log(t_local)
        if has_blank and frame_blank is not None:
            emit = 0.6 * (sub_logits - frame_blank[None, w_lo:w_hi]) + 0.4 * local_lp
            blk = np.zeros(w_hi - w_lo, dtype=np.float64)
        else:
            emit = local_lp + 0.35 * np.log(np.clip(vocal_probs[w_lo:w_hi], 1e-3, 1.0))[None, :]
            blk = 0.45 * np.log(np.clip(1.0 - vocal_probs[w_lo:w_hi], 1e-3, 1.0))
        if is_bg_stream and frame_bg_probs is not None:
            emit = emit + 0.25 * np.log(np.clip(frame_bg_probs[w_lo:w_hi], 1e-3, 1.0))[None, :]
        # Pad back into full-length canvas so min_frame/max_frame indices stay unified.
        full_emit = np.zeros((len(wis), n_valid_frames), dtype=np.float64)
        full_emit[:, w_lo:w_hi] = emit
        full_blk = np.zeros(n_valid_frames, dtype=np.float64)
        full_blk[w_lo:w_hi] = blk
        return full_emit, full_blk

    word_start_bonuses: np.ndarray | None = None
    word_end_bonuses: np.ndarray | None = None
    if "word_start_logits" in outputs and n_words > 0:
        ws_raw = outputs["word_start_logits"][batch_index, :n_words, :n_valid_frames]
        word_start_bonuses = 0.35 * (_log_softmax(ws_raw, axis=-1) + np.log(max(2.0, float(n_valid_frames))))
    if "word_end_logits" in outputs and n_words > 0:
        we_raw = outputs["word_end_logits"][batch_index, :n_words, :n_valid_frames]
        word_end_bonuses = 0.35 * (_log_softmax(we_raw, axis=-1) + np.log(max(2.0, float(n_valid_frames))))

    pred_w_s = outputs["pred_word_start"][batch_index, :n_words]
    pred_w_e = outputs["pred_word_end"][batch_index, :n_words]
    pred_w_dur = outputs["pred_word_dur"][batch_index, :n_words] if "pred_word_dur" in outputs else None
    pred_w_conf = 1.0 / (1.0 + np.exp(-np.clip(outputs["pred_word_conf_logit"][batch_index, :n_words], -20.0, 20.0)))
    word_bg_probs: np.ndarray | None = None
    if "pred_word_bg_logit" in outputs:
        word_bg_probs = 1.0 / (1.0 + np.exp(-np.clip(outputs["pred_word_bg_logit"][batch_index, :n_words], -20.0, 20.0)))
    pred_syl_shares = outputs.get("pred_syl_shares")
    any_syllables_emitted = False

    line_units: list[LyricUnit] = []
    uncertain_words = 0
    all_confs: list[float] = []
    words_telemetry: list[dict[str, object]] = []
    bg_word_count = 0
    lead_word_count = 0

    _fco = float(outputs.get("frame_center_offset", 0.5)) if isinstance(outputs.get("frame_center_offset", 0.5), (int, float, np.floating)) else 0.5
    def _snap_to_peak(t_sec: float, probs: np.ndarray, lo_sec: float, hi_sec: float) -> float:
        f_center = int(round(t_sec / frame_seconds - _fco))
        f_a = max(0, f_center - 2)
        f_b = min(n_valid_frames, f_center + 3)
        if f_b <= f_a:
            return t_sec
        seg = probs[f_a:f_b]
        best_rel = int(np.argmax(seg))
        if float(seg[best_rel]) >= 0.55:
            cand = (f_a + best_rel + _fco) * frame_seconds
            if lo_sec <= cand <= hi_sec:
                return 0.5 * t_sec + 0.5 * cand
        return t_sec

    for li, line_tok in enumerate(tokenized.lines):
        l_s, l_e, l_conf, l_std = resolved_lines[li]
        w0, w1 = line_tok.word_start_idx, line_tok.word_end_idx
        _pad = float(np.clip(0.15 + 2.0 * l_std, 0.15, 0.75)) if adaptive_dp_pad else 0.15
        # Clamp the pad by neighbouring resolved-line midpoints so a very
        # uncertain line cannot swallow its neighbours' territory.
        _pad_lo = min(_pad, max(0.15, 0.5 * (l_s - resolved_lines[li - 1][1])) if li > 0 else _pad)
        _pad_hi = min(_pad, max(0.15, 0.5 * (resolved_lines[li + 1][0] - l_e)) if li + 1 < len(resolved_lines) else _pad)
        win_lo = max(0, int(np.floor(max(0.0, l_s - _pad_lo) / frame_seconds)))
        win_hi = min(n_valid_frames, int(np.ceil(min(max_dur, l_e + _pad_hi) / frame_seconds)))
        min_bound = max(max(0.0, l_s - _pad_lo), win_lo * frame_seconds)
        max_bound = min(min(max_dur, l_e + _pad_hi), win_hi * frame_seconds)

        # Classify words in this line into lead vs backing vocals
        line_word_indices = list(range(w0, w1))
        is_bg_flags: list[bool] = []
        for wi in line_word_indices:
            w_tok = tokenized.words[wi]
            model_bg = float(word_bg_probs[wi]) >= bg_threshold if (detect_bg and word_bg_probs is not None) else False
            is_bg_flags.append(bool(w_tok.is_background or model_bg))

        lead_rel = [k for k, bg in enumerate(is_bg_flags) if not bg]
        bg_rel = [k for k, bg in enumerate(is_bg_flags) if bg]

        dp_results: dict[int, tuple[float, float, float]] = {}
        if lead_rel and bg_rel:
            lead_wis = [line_word_indices[k] for k in lead_rel]
            lead_lp, lead_blk = _build_word_lp(lead_wis, win_lo, win_hi, is_bg_stream=False)
            lead_stay = np.array(
                [0.015 + 0.015 * np.log1p(max(1, tokenized.words[wi].syllable_count)) for wi in lead_wis],
                dtype=np.float64,
            )
            dp_lead = monotonic_dp_spans(
                lead_lp,
                frame_seconds=frame_seconds,
                min_frame=win_lo,
                max_frame=win_hi,
                min_dur_frames=2,
                blank_frame_scores=lead_blk,
                onset_probs=word_onset_probs,
                offset_probs=word_offset_probs,
                start_frame_bonuses=word_start_bonuses[lead_wis] if word_start_bonuses is not None else None,
                end_frame_bonuses=word_end_bonuses[lead_wis] if word_end_bonuses is not None else None,
                unit_stay_bonuses=lead_stay,
            )
            for k, res in zip(lead_rel, dp_lead, strict=True):
                dp_results[k] = res

            bg_wis = [line_word_indices[k] for k in bg_rel]
            bg_lp, bg_blk = _build_word_lp(bg_wis, win_lo, win_hi, is_bg_stream=True)
            bg_stay = np.array(
                [0.015 + 0.015 * np.log1p(max(1, tokenized.words[wi].syllable_count)) for wi in bg_wis],
                dtype=np.float64,
            )
            dp_bg = monotonic_dp_spans(
                bg_lp,
                frame_seconds=frame_seconds,
                min_frame=win_lo,
                max_frame=win_hi,
                min_dur_frames=2,
                blank_frame_scores=bg_blk,
                onset_probs=word_onset_probs,
                offset_probs=word_offset_probs,
                start_frame_bonuses=word_start_bonuses[bg_wis] if word_start_bonuses is not None else None,
                end_frame_bonuses=word_end_bonuses[bg_wis] if word_end_bonuses is not None else None,
                unit_stay_bonuses=bg_stay,
            )
            for k, res in zip(bg_rel, dp_bg, strict=True):
                dp_results[k] = res
        else:
            stay_priors = np.array(
                [0.015 + 0.015 * np.log1p(max(1, tokenized.words[wi].syllable_count)) for wi in line_word_indices],
                dtype=np.float64,
            )
            sub_lp, sub_blk = _build_word_lp(
                line_word_indices, win_lo, win_hi, is_bg_stream=bool(bg_rel)
            )
            dp_all = monotonic_dp_spans(
                sub_lp,
                frame_seconds=frame_seconds,
                min_frame=win_lo,
                max_frame=win_hi,
                min_dur_frames=2,
                blank_frame_scores=sub_blk,
                onset_probs=word_onset_probs,
                offset_probs=word_offset_probs,
                start_frame_bonuses=word_start_bonuses[w0:w1] if word_start_bonuses is not None else None,
                end_frame_bonuses=word_end_bonuses[w0:w1] if word_end_bonuses is not None else None,
                unit_stay_bonuses=stay_priors,
            )
            for k, res in enumerate(dp_all):
                dp_results[k] = res

        word_children: list[LyricUnit] = []
        last_lead_end: float | None = None
        last_bg_end: float | None = None
        pending_words: list[dict[str, object]] = []

        for offset, wi in enumerate(line_word_indices):
            w_tok = tokenized.words[wi]
            is_bg = is_bg_flags[offset]
            dp_s, dp_e, dp_c = dp_results[offset]
            pws = float(pred_w_s[wi])
            pwe = float(pred_w_e[wi])
            # Gate continuous regression blend so large outlier errors cannot collapse DP spans.
            # monotonic_decode=True: trust the DP assignment alone (no regression blend).
            # soft_blend: confidence-weighted smooth falloff instead of the hard 0.35 s gate
            # (the hard gate rejects the patch regression exactly on the hard boundaries).
            if monotonic_decode:
                rs, re = dp_s, dp_e
            elif soft_blend:
                _conf = float(pred_w_conf[wi])
                _ws = 0.5 * _conf * (1.0 / (1.0 + np.exp(-(0.6 - abs(pws - dp_s)) / 0.15)))
                _we = 0.5 * _conf * (1.0 / (1.0 + np.exp(-(0.6 - abs(pwe - dp_e)) / 0.15)))
                rs = dp_s if abs(pws - dp_s) > 1.0 else dp_s + _ws * (pws - dp_s)
                re = dp_e if abs(pwe - dp_e) > 1.0 else dp_e + _we * (pwe - dp_e)
            else:
                rs = 0.65 * dp_s + 0.35 * pws if abs(pws - dp_s) <= 0.35 else dp_s
                re = 0.65 * dp_e + 0.35 * pwe if abs(pwe - dp_e) <= 0.35 else dp_e
            if re <= rs + frame_seconds:
                rs, re = dp_s, dp_e
            if pred_w_dur is not None and not monotonic_decode:
                mid = 0.5 * (rs + re)
                cur_dur = max(frame_seconds, re - rs)
                if abs(float(pred_w_dur[wi]) - cur_dur) <= 0.45:
                    blend_dur = 0.85 * cur_dur + 0.15 * float(pred_w_dur[wi])
                    rs = mid - 0.5 * blend_dur
                    re = mid + 0.5 * blend_dur
            rs = _snap_to_peak(rs, word_onset_probs, min_bound, max_bound)
            re = _snap_to_peak(re, word_offset_probs, min_bound, max_bound)
            rs = max(min_bound, rs)

            # Repair degenerate DP spans. The Viterbi path can legally place a unit
            # in the minimum 2 frames (40 ms) even for a 500 ms syllable, which shows
            # up as crushed words in the TTML. When that happens and the acoustic
            # estimate disagrees by a plausible amount, grow the span around its
            # midpoint instead of trusting the 2-frame path.
            if (re - rs) < MIN_WORD_SECONDS:
                if pred_w_dur is not None:
                    growth = float(pred_w_dur[wi])
                    grow_cap = max_bound - min_bound
                else:
                    # v6 has no duration head; the continuous start/end regression
                    # still encodes the expected span. Use it, but bounded.
                    growth = float(pwe) - float(pws)
                    grow_cap = min(max_bound - min_bound, MAX_REPAIR_SECONDS)
                if MIN_WORD_SECONDS < growth <= grow_cap:
                    mid = 0.5 * (rs + re)
                    rs = max(min_bound, mid - 0.5 * growth)
                    re = min(max_bound, max(rs + MIN_WORD_SECONDS, mid + 0.5 * growth))

            conf = round(float(0.5 * dp_c + 0.5 * pred_w_conf[wi]), 3)
            bg_prob_val = round(float(word_bg_probs[wi]), 4) if word_bg_probs is not None else (1.0 if is_bg else 0.0)

            if span_competition_mode == "off":
                # Legacy monotonicity: push start right to previous same-stream
                # end, independently for lead/backing (unchanged default).
                prev_stream_end = last_bg_end if is_bg else last_lead_end
                if prev_stream_end is not None and rs < prev_stream_end:
                    rs = prev_stream_end
                re = min(max_bound, max(rs + frame_seconds, re))
                if is_bg:
                    last_bg_end = re
                else:
                    last_lead_end = re
            else:
                # Span competition (below) resolves overlaps itself; pushing
                # rs right here would destroy the overlap interval it splits.
                re = min(max_bound, max(rs + frame_seconds, re))
            pending_words.append(
                {
                    "rs": rs,
                    "re": re,
                    "is_bg": is_bg,
                    "conf": conf,
                    "bg_prob_val": bg_prob_val,
                    "wi": wi,
                    "w_tok": w_tok,
                }
            )

        if span_competition_mode != "off" and pending_words:
            corr_s, corr_e = apply_span_competition(
                np.array([float(p["rs"]) for p in pending_words], dtype=np.float64),
                np.array([float(p["re"]) for p in pending_words], dtype=np.float64),
                is_bg=np.array([bool(p["is_bg"]) for p in pending_words], dtype=bool),
                confidences=np.array([float(p["conf"]) for p in pending_words], dtype=np.float64),
                mode=span_competition_mode,
                min_duration=frame_seconds,
            )
            for pending_word, corr_start, corr_end in zip(pending_words, corr_s, corr_e, strict=True):
                pending_word["rs"] = float(corr_start)
                pending_word["re"] = float(corr_end)
            # Safety clamp: legacy push-right for any pair the competition
            # could not resolve with a shrink-only cut (degenerate spans).
            last_lead_end = None
            last_bg_end = None
            for pending_word in pending_words:
                prev_stream_end = last_bg_end if pending_word["is_bg"] else last_lead_end
                p_rs = float(pending_word["rs"])
                if prev_stream_end is not None and p_rs < prev_stream_end:
                    p_rs = prev_stream_end
                p_re = min(max_bound, max(p_rs + frame_seconds, float(pending_word["re"])))
                pending_word["rs"] = p_rs
                pending_word["re"] = p_re
                if pending_word["is_bg"]:
                    last_bg_end = p_re
                else:
                    last_lead_end = p_re

        for pending_word in pending_words:
            rs = float(pending_word["rs"])  # type: ignore[arg-type]
            re = float(pending_word["re"])  # type: ignore[arg-type]
            is_bg = bool(pending_word["is_bg"])
            conf = float(pending_word["conf"])  # type: ignore[arg-type]
            bg_prob_val = float(pending_word["bg_prob_val"])  # type: ignore[arg-type]
            wi = int(pending_word["wi"])  # type: ignore[arg-type]
            w_tok = pending_word["w_tok"]  # type: ignore[assignment]
            if is_bg:
                bg_word_count += 1
            else:
                lead_word_count += 1
            all_confs.append(conf)
            if conf < uncertain_threshold:
                uncertain_words += 1

            syl_units: list[LyricUnit] = []
            if emit_syllables:
                syl_texts = list(w_tok.syllable_texts) if w_tok.syllable_texts else split_word_into_syllables(w_tok.text)
                if not syl_texts:
                    syl_texts = [w_tok.text]
                n_syl = len(syl_texts)
                if (
                    pred_syl_shares is not None
                    and batch_index < pred_syl_shares.shape[0]
                    and wi < pred_syl_shares.shape[1]
                ):
                    raw_sh = np.asarray(pred_syl_shares[batch_index, wi, :n_syl], dtype=np.float64)
                    if raw_sh.shape[0] < n_syl:
                        raw_sh = np.pad(raw_sh, (0, n_syl - raw_sh.shape[0]), constant_values=1.0 / max(1, n_syl))
                    raw_sh = np.maximum(raw_sh, 1e-4)
                    shares = raw_sh / float(np.sum(raw_sh))
                else:
                    shares = np.full(n_syl, 1.0 / float(n_syl), dtype=np.float64)
                w_s_r = round(rs, 3)
                w_e_r = round(re, 3)
                w_span = max(0.01, w_e_r - w_s_r)
                cum = np.cumsum(shares)
                cur_s = w_s_r
                for k_s, stxt in enumerate(syl_texts):
                    nxt_e = w_e_r if (k_s == n_syl - 1) else round(min(w_e_r, w_s_r + float(cum[k_s]) * w_span), 3)
                    nxt_e = max(cur_s, nxt_e)
                    syl_units.append(
                        LyricUnit(
                            level=AnnotationLevel.SYLLABLE.value,
                            text=stxt,
                            start=cur_s,
                            end=nxt_e,
                            source=TimestampSource.MODEL_REFINED.value,
                            confidence=conf,
                            role="x-bg" if is_bg else None,
                            agent=w_tok.agent_name,
                            song_part=w_tok.song_part,
                            is_background=is_bg,
                        )
                    )
                    cur_s = nxt_e
                if syl_units:
                    any_syllables_emitted = True

            unit = LyricUnit(
                level=AnnotationLevel.WORD.value,
                text=w_tok.text,
                start=round(rs, 3),
                end=round(re, 3),
                source=TimestampSource.MODEL_REFINED.value,
                confidence=conf,
                role="x-bg" if is_bg else None,
                agent=w_tok.agent_name,
                song_part=w_tok.song_part,
                is_background=is_bg,
                children=syl_units,
            )
            word_children.append(unit)
            words_telemetry.append(
                {
                    "word_index": wi,
                    "line_index": li,
                    "text": w_tok.text,
                    "start": unit.start,
                    "end": unit.end,
                    "duration": round(max(0.0, (unit.end or 0.0) - (unit.start or 0.0)), 3),
                    "confidence": conf,
                    "is_background": is_bg,
                    "role": unit.role,
                    "bg_prob": bg_prob_val,
                    "agent": w_tok.agent_name,
                    "song_part": w_tok.song_part,
                    "syllables": w_tok.syllable_count,
                    "syllable_spans": [
                        {"text": su.text, "start": su.start, "end": su.end} for su in syl_units
                    ],
                }
            )

        line_start_out = min((w.start for w in word_children if w.start is not None), default=l_s)
        line_end_out = max((w.end for w in word_children if w.end is not None), default=l_e)
        line_all_bg = bool(word_children) and all(w.is_background for w in word_children)
        line_units.append(
            LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=line_tok.text,
                start=line_start_out,
                end=line_end_out,
                source=TimestampSource.MODEL_WORD.value if mode == "full" else TimestampSource.ANNOTATION.value,
                confidence=round(float(np.mean([c.confidence or l_conf for c in word_children])) if word_children else l_conf, 3),
                role="x-bg" if (line_tok.is_background or line_all_bg) else None,
                agent=line_tok.agent_name,
                song_part=line_tok.song_part,
                is_background=bool(line_tok.is_background or line_all_bg),
                children=word_children,
            )
        )

    doc = LyricDocument(
        plain_text="\n".join(u.text for u in line_units),
        lines=line_units,
        format="ttml",
        sync_type=SyncType.RICHSYNC.value,
        max_level=AnnotationLevel.SYLLABLE.value if any_syllables_emitted else AnnotationLevel.WORD.value,
        metadata=dict(tokenized.metadata),
    )
    return doc, {
        "mode": mode,
        "uncertain_units": uncertain_words,
        "mean_confidence": round(float(np.mean(all_confs)) if all_confs else 0.0, 3),
        "lead_words": lead_word_count,
        "bg_words": bg_word_count,
        "frame_summary": frame_summary,
        "words_telemetry": words_telemetry,
    }
