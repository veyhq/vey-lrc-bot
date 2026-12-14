"""Real evaluation harness: per-boundary / per-word alignment metrics on a WindowPack.

Loads a checkpoint with the checkpoint's own stored ``ModelConfig`` (legacy
checkpoints need no v2 flags), runs the model over val windows through the
exact trainer step (``_step_from_collated``, ``use_gold_windows=False`` —
same call as ``evaluate_window_pack`` in ``trainer.py``), carries the v6
window state across sequential windows, and pools every timed gold word.

Reported (see ``src/vey_lrc/eval_metrics.py`` for exact definitions):
boundary & word MAE / P50 / P90 / %-within 30/50/100 ms, word IoU, signed
bias, word-order/crossing errors, duration slices (short/fast words),
legato-adjacent boundaries, repeated-word slice, lead/backing slices, and a
confidence-calibration table binning ``sigmoid(pred_word_conf_logit)``.

Subset semantics: ``--limit`` caps evaluated windows. Windows are taken in
whole sequential batches, so the actual count may overshoot by <1 batch and
is always reported as ``n_windows_evaluated``. With ``--windows-per-track W``
the pack iterator selects W (optionally random-block) windows per track
across ``ceil(limit / W)`` shuffled tracks; ``--limit 0`` evaluates everything
the given caps allow.

Experiment A monotonic-decode A/B (``--ab``, opt-in; default unchanged)::

    python scripts/eval_alignment.py --ab --limit 0 --windows-per-track 8 \
        --no-window-block-shuffle --no-shuffle-tracks --seed 42 --batch-size 4 --no-amp \
        --output reports/eval_alignment_ab.json

    A0_raw is the original trainer raw predictions and is the GATE anchor: on
    the full baseline protocol it must reproduce
    ``reports/eval_alignment_baseline.json`` (word MAE 449.9 ms, 20.1%
    overlaps) before any delta is trusted.  A1/A2 go through the REAL
    inference decode path ``decoder.decode_alignments`` (its emit/bonus
    construction, ``mode="line2word"``, ``detect_bg=False``,
    ``emit_syllables=False``) -- never a naive whole-window DP over frame
    logits.  Within-decode deltas (A1 vs A0_decode, A2 vs A1) isolate the
    flags; raw-vs-decode deltas conflate the DP blend/snap/repair and are
    reported only as context.  ORACLE rows apply gold-dependent correction
    (gold leakage, NON-DEPLOYABLE) and are kept strictly separate.

Examples::

    python scripts/eval_alignment.py --limit 512 --windows-per-track 4
    python scripts/eval_alignment.py --checkpoint data/checkpoints/vey-lrc-5m/best.safetensors \
        --limit 0 --windows-per-track 8 --no-window-block-shuffle --output reports/eval_alignment_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vey_lrc.eval_metrics import compute_position_binned_metrics, summarize_windows  # noqa: E402
from vey_lrc.model.decoder import (  # noqa: E402
    apply_oracle_gold_disjoint_span_competition,
    apply_span_competition,
    decode_alignments,
)
from vey_lrc.model.tokenizer import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SCRIPT_PAD,
    TokenizedLine,
    TokenizedLyrics,
    TokenizedWord,
)
from vey_lrc.model.trainer import (  # noqa: E402
    _batch_to_device,
    _step_from_collated,
    load_checkpoint,
    select_device,
)
from vey_lrc.window_pack import WindowPack  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "data/checkpoints/vey-lrc-5m/best.safetensors"
DEFAULT_WINDOW_PACK = ROOT / "data/window_pack/vey-lrc-clean-v1-12s8"
DEFAULT_OUTPUT = ROOT / "reports/eval_alignment_baseline.json"
DEFAULT_AB_OUTPUT = ROOT / "reports/eval_alignment_ab.json"

#: Fixed baseline anchor (reports/eval_alignment_baseline.json, epoch 3,
#: 1480 windows, fp32). A0_raw on the full protocol must match within these
#: tolerances or deltas are not trusted (gate in ``_gate_check``).
BASELINE_EXPECTED: dict[str, Any] = {
    "n_words": 23879,
    "n_boundaries": 47758,
    "word_mae_ms": 449.9341,
    "word_median_ms": 271.7094,
    "word_p90_ms": 961.3364,
    "word_within_50ms": 0.0724,
    "word_within_100ms": 0.1884,
    "boundary_mae_ms": 449.9341,
    "boundary_median_ms": 271.3239,
    "boundary_p90_ms": 981.7791,
    "mean_iou": 0.2669,
    "signed_bias_start_ms": 48.3175,
    "signed_bias_end_ms": -10.7609,
    "start_inversions": 75,
    "end_inversions": 67,
    "pred_overlap_where_gold_disjoint": 4513,
    "pred_overlap_where_gold_disjoint_rate": 0.2007,
    "adjacent_pairs_same_stream": 22482,
}
#: Absolute tolerances for the A0 gate (fp32 protocol is deterministic;
#: these are generous vs the reported rounding but far below effect sizes).
BASELINE_TOLERANCES: dict[str, float] = {
    "word_mae_ms": 1.5,
    "word_median_ms": 2.0,
    "word_p90_ms": 3.0,
    "word_within_50ms": 0.003,
    "word_within_100ms": 0.003,
    "boundary_mae_ms": 1.5,
    "boundary_median_ms": 2.0,
    "boundary_p90_ms": 3.0,
    "mean_iou": 0.003,
    "signed_bias_start_ms": 2.0,
    "signed_bias_end_ms": 2.0,
    "pred_overlap_where_gold_disjoint_rate": 0.003,
}

#: Output tensors decode_alignments reads (converted once per batch in AB mode).
DECODE_OUTPUT_KEYS = (
    "frame_mask",
    "vocal_logits",
    "frame_bg_logit",
    "frame_blank_logit",
    "line_boundary_logits",
    "word_boundary_logits",
    "line_frame_logits",
    "line_start_logits",
    "line_end_logits",
    "pred_line_start",
    "pred_line_end",
    "pred_line_conf_logit",
    "word_frame_logits",
    "word_start_logits",
    "word_end_logits",
    "pred_word_start",
    "pred_word_end",
    "pred_word_dur",
    "pred_word_conf_logit",
    "pred_word_bg_logit",
    "pred_syl_shares",
)


def _decode_word_bytes(row: np.ndarray, mask_row: np.ndarray) -> str:
    """Decode one ``word_bytes`` row ([BOS] utf8+4 [EOS]) back to text."""
    vals = [int(v) - 4 for v, m in zip(row.tolist(), mask_row.tolist(), strict=True) if m and 4 <= int(v) < 260]
    return bytes(vals).decode("utf-8", errors="ignore").strip().lower()


# --------------------------------------------------------------------------- #
# Experiment A (AB) helpers: pure functions over windows / pack rows, unit-
# tested in tests/test_eval_alignment_ab.py without a checkpoint.
# --------------------------------------------------------------------------- #


def ab_variant_specs() -> list[dict[str, Any]]:
    """Variant table for Experiment A. Deployable rows never see gold spans;
    oracle rows (``oracle=True``, ``deployable=False``) are kept separate in
    flags, keys and reporting and must never be ranked as deployable wins.
    """
    return [
        {
            "name": "A0_raw",
            "label": "A0 original raw trainer predictions (monotonic off, correction off) [GATE]",
            "kind": "raw",
            "monotonic_decode": False,
            "span_competition_mode": "off",
            "oracle": False,
            "deployable": True,
            "gate_anchor": True,
        },
        {
            "name": "A0_decode_legacy",
            "label": "A0-decode legacy decode_alignments (monotonic_decode=False, span=off)",
            "kind": "decode",
            "monotonic_decode": False,
            "span_competition_mode": "off",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "A1_decode_monotonic",
            "label": "A1 decode_alignments monotonic_decode=True, span=off",
            "kind": "decode",
            "monotonic_decode": True,
            "span_competition_mode": "off",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "A2_decode_monotonic_midpoint",
            "label": "A2 monotonic_decode=True + span competition midpoint (decode-internal)",
            "kind": "decode",
            "monotonic_decode": True,
            "span_competition_mode": "midpoint",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "A2_decode_monotonic_confidence_duration",
            "label": "A2 monotonic_decode=True + span competition confidence_duration (decode-internal)",
            "kind": "decode",
            "monotonic_decode": True,
            "span_competition_mode": "confidence_duration",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "A2_decode_postspan_midpoint",
            "label": "A2 monotonic decode + prediction-only sequence-global span competition midpoint on extracted A1 spans (post-decode, incl cross-line pairs)",
            "kind": "decode_post_span",
            "monotonic_decode": True,
            "span_competition_mode": "midpoint",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "A2_decode_postspan_confidence_duration",
            "label": "A2 monotonic decode + prediction-only sequence-global span competition confidence_duration on extracted A1 spans (post-decode, incl cross-line pairs)",
            "kind": "decode_post_span",
            "monotonic_decode": True,
            "span_competition_mode": "confidence_duration",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "S_raw_span_midpoint",
            "label": "Supplementary: raw spans + prediction-only span competition midpoint (no DP)",
            "kind": "raw_span",
            "monotonic_decode": False,
            "span_competition_mode": "midpoint",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "S_raw_span_confidence_duration",
            "label": "Supplementary: raw spans + prediction-only span competition confidence_duration (no DP)",
            "kind": "raw_span",
            "monotonic_decode": False,
            "span_competition_mode": "confidence_duration",
            "oracle": False,
            "deployable": True,
            "gate_anchor": False,
        },
        {
            "name": "ORACLE_raw_midpoint",
            "label": "ORACLE raw + gold-disjoint-only midpoint (GOLD LEAKAGE, NON-DEPLOYABLE)",
            "kind": "raw_oracle",
            "monotonic_decode": False,
            "span_competition_mode": "midpoint",
            "oracle": True,
            "deployable": False,
            "gate_anchor": False,
        },
        {
            "name": "ORACLE_decode_monotonic_midpoint",
            "label": "ORACLE A1-decode spans + gold-disjoint-only midpoint post-correction (GOLD LEAKAGE, NON-DEPLOYABLE)",
            "kind": "decode_oracle",
            "monotonic_decode": True,
            "span_competition_mode": "midpoint",
            "oracle": True,
            "deployable": False,
            "gate_anchor": False,
        },
    ]


class LaneTrackTracker:
    """Infer per-row track-segment ids from pack-iterator lane survival.

    ``iter_sequential_batches`` yields no entry/sample ids. Within one track
    group, row lanes persist across steps; ``surviving`` lists previous-batch
    lane indices continuing into this batch (``None`` = new group). A segment
    id assigned per lane at group start therefore identifies one real track
    run for this iteration (tracks are not repeated within an iteration), and
    is forwarded as ``track_id`` so split-half calibration splits by track
    segment, not by window.
    """

    def __init__(self) -> None:
        self._next_segment = 0
        self._lane_ids: list[int] = []

    def advance(self, surviving: list[int] | None, bsz: int) -> list[int]:
        if surviving is None:
            self._lane_ids = list(range(self._next_segment, self._next_segment + bsz))
            self._next_segment += bsz
        else:
            try:
                self._lane_ids = [self._lane_ids[int(s)] for s in surviving]
            except IndexError as exc:
                raise ValueError(f"surviving lane index out of range: {surviving}") from exc
        if len(self._lane_ids) != bsz:
            raise ValueError(f"lane track ids {len(self._lane_ids)} != batch size {bsz}")
        return list(self._lane_ids)


def _tokenized_from_pack_row(
    np_batch: dict[str, Any], row: int
) -> tuple[TokenizedLyrics, np.ndarray, dict[str, int]]:
    """Rebuild TokenizedLyrics for one pack row for decode_alignments.

    Words are all ``word_mask`` words in stored order (tokenized index ==
    position in that list == model word index, since collation packs each
    row's words at the prefix). Syllables/is_bg/script come from the
    pack arrays (the authoritative inputs the model forward saw). Word
    TokenizedWord.start/end are left None: gold word timings are never handed
    to the decoder. Line start/end use pack line timing only where
    ``line_has_timing`` (the line2word deployment input, mirroring
    ``infer.py`` windowed line2word); untimed lines fall back to the
    decoder's internal line DP. Returns (tokenized, mask_positions, diag).
    """
    mask_positions = np.flatnonzero(np_batch["word_mask"][row].astype(bool))
    word_line_idx = np_batch["word_line_idx"][row]
    line_mask = np_batch["line_mask"][row].astype(bool) if "line_mask" in np_batch else np.zeros(0, bool)
    line_positions = np.flatnonzero(line_mask)
    leftover: dict[int, list[int]] = {}
    grouped: list[tuple[int | None, list[int]]] = []
    for li in line_positions.tolist():
        grouped.append((int(li), [int(p) for p in mask_positions.tolist() if int(word_line_idx[p]) == int(li)]))
    known = {int(li) for li in line_positions.tolist()}
    for pos in mask_positions.tolist():
        li = int(word_line_idx[pos])
        if li not in known:
            leftover.setdefault(li, []).append(int(pos))
    for li in sorted(leftover):
        grouped.append((li, leftover[li]))
    if not grouped and mask_positions.size:
        grouped = [(None, [int(p) for p in mask_positions.tolist()])]

    words: list[TokenizedWord] = []
    lines: list[TokenizedLine] = []
    has_bg = False
    for ordinal, (li, positions) in enumerate(grouped):
        w_start = len(words)
        texts: list[str] = []
        for k, pos in enumerate(positions):
            text = _decode_word_bytes(np_batch["word_bytes"][row, pos], np_batch["word_byte_mask"][row, pos])
            texts.append(text)
            is_bg = bool(np_batch["word_is_bg"][row, pos]) if "word_is_bg" in np_batch else False
            has_bg = has_bg or is_bg
            syl_cnt = int(np_batch["word_syllables"][row, pos]) if "word_syllables" in np_batch else 1
            byte_ids = [
                int(v)
                for v, m in zip(np_batch["word_bytes"][row, pos].tolist(), np_batch["word_byte_mask"][row, pos].tolist(), strict=True)
                if m
            ]
            script_id = int(np_batch["word_script"][row, pos]) if "word_script" in np_batch else 0
            words.append(
                TokenizedWord(
                    text=text,
                    line_index=ordinal,
                    word_index_in_line=k,
                    byte_ids=byte_ids,
                    script_id=script_id,
                    syllable_count=max(1, syl_cnt),
                    is_background=is_bg,
                    start=None,
                    end=None,
                )
            )
        l_s: float | None = None
        l_e: float | None = None
        if (
            li is not None
            and "line_has_timing" in np_batch
            and li < len(np_batch["line_has_timing"][row])
            and bool(np_batch["line_has_timing"][row, li])
        ):
            cand_s = float(np_batch["line_start"][row, li])
            cand_e = float(np_batch["line_end"][row, li])
            if np.isfinite(cand_s) and np.isfinite(cand_e) and cand_e > cand_s:
                l_s, l_e = cand_s, cand_e
        lines.append(
            TokenizedLine(
                text=" ".join(t for t in texts if t),
                line_index=ordinal,
                word_start_idx=w_start,
                word_end_idx=len(words),
                is_background=any(bool(np_batch["word_is_bg"][row, p]) for p in positions)
                if positions and "word_is_bg" in np_batch
                else False,
                start=l_s,
                end=l_e,
            )
        )
    lang_id = int(np_batch["language_ids"][row]) if "language_ids" in np_batch else 0
    tok = TokenizedLyrics(language_id=lang_id, lines=lines, words=words, has_bg_annotations=has_bg)
    diag = {
        "n_mask_words": int(mask_positions.size),
        "n_tokenized_words": int(tok.num_words),
        "n_pack_lines": int(line_positions.size),
        "n_tokenized_lines": int(tok.num_lines),
        "n_leftover_words": int(sum(len(v) for v in leftover.values())),
        "n_empty_lines": int(sum(1 for ln in lines if ln.word_end_idx == ln.word_start_idx)),
    }
    return tok, mask_positions, diag


def _extract_decode_spans(
    telemetry: list[dict[str, Any]], n_tokenized_words: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map decode_alignments words_telemetry to arrays over tokenized words.

    Telemetry ``word_index`` is the tokenized word index. Returns
    (starts, ends, confs) in tokenized order; raises on count/index mismatch
    so a misaligned decode can never silently enter the metrics.
    """
    starts = np.full(n_tokenized_words, np.nan, dtype=np.float64)
    ends = np.full(n_tokenized_words, np.nan, dtype=np.float64)
    confs = np.full(n_tokenized_words, np.nan, dtype=np.float64)
    seen: set[int] = set()
    for entry in telemetry:
        wi = int(entry["word_index"])
        if wi < 0 or wi >= n_tokenized_words or wi in seen:
            raise ValueError(f"decode telemetry word_index {wi} out of range/duplicate")
        seen.add(wi)
        starts[wi] = float(entry["start"])
        ends[wi] = float(entry["end"])
        confs[wi] = float(entry.get("confidence") or 0.0)
    if len(seen) != n_tokenized_words:
        raise ValueError(f"decode telemetry covers {len(seen)}/{n_tokenized_words} words")
    return starts, ends, confs


def _copy_windows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for win in windows:
        out.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in win.items()})
    return out


def _transform_windows(
    windows: list[dict[str, Any]],
    *,
    mode: str,
    oracle: bool,
    frame_seconds: float,
) -> list[dict[str, Any]]:
    """Apply span competition (deployable or oracle) to timed-subset windows.

    Operates per window on the surviving timed words in stored order, which
    is exactly the adjacency eval_metrics scores. Deployable path calls
    ``apply_span_competition`` (no gold reads); oracle path calls
    ``apply_oracle_gold_disjoint_span_competition`` with explicit
    ``oracle_gold_disjoint_only=True`` and gold spans, kept separate here.
    """
    out = _copy_windows(windows)
    for win in out:
        ps = np.asarray(win["pred_start"], dtype=np.float64)
        pe = np.asarray(win["pred_end"], dtype=np.float64)
        is_bg = np.asarray(win.get("is_bg", np.zeros(ps.shape, dtype=bool)), dtype=bool)
        conf = np.asarray(win.get("conf", np.full(ps.shape, np.nan)), dtype=np.float64)
        if oracle:
            new_s, new_e = apply_oracle_gold_disjoint_span_competition(
                ps,
                pe,
                gold_starts=np.asarray(win["gold_start"], dtype=np.float64),
                gold_ends=np.asarray(win["gold_end"], dtype=np.float64),
                is_bg=is_bg,
                confidences=conf,
                mode=mode,  # type: ignore[arg-type]
                min_duration=float(frame_seconds),
                oracle_gold_disjoint_only=True,
            )
        else:
            new_s, new_e = apply_span_competition(
                ps,
                pe,
                is_bg=is_bg,
                confidences=conf,
                mode=mode,  # type: ignore[arg-type]
                min_duration=float(frame_seconds),
            )
        win["pred_start"] = new_s
        win["pred_end"] = new_e
    return out


def _headline_row(summary: dict[str, Any]) -> dict[str, Any]:
    """Flatten one summarize_windows result to the headline A/B row fields."""
    all_slice = summary["slices"]["all"]
    order = summary["order"]
    pairs = int(order.get("adjacent_pairs_same_stream") or 0)
    overlap_n = int(order.get("pred_overlap_where_gold_disjoint") or 0)
    slices_out: dict[str, Any] = {}
    for name in (
        "short_words_lt_300ms",
        "repeated_words_in_window",
        "legato_boundaries_lt_50ms_gap",
        "lead_words",
        "backing_words",
    ):
        sl = summary["slices"][name]
        slices_out[name] = {
            "n_words": sl["n_words"],
            "word_mae_ms": sl["word"]["mae_ms"],
            "word_median_ms": sl["word"]["median_ms"],
            "word_p90_ms": sl["word"]["p90_ms"],
            "mean_iou": sl["mean_iou"],
        }
    return {
        "n_words": summary["n_words"],
        "n_boundaries": summary["n_boundaries"],
        "word": all_slice["word"],
        "boundary": all_slice["boundary"],
        "mean_iou": all_slice["mean_iou"],
        "signed_bias_ms": summary["signed_bias_ms"],
        "overlap": {
            "adjacent_pairs_same_stream": pairs,
            "pred_overlap_where_gold_disjoint": overlap_n,
            "pred_overlap_where_gold_disjoint_rate": (
                round(overlap_n / pairs, 4) if pairs else None
            ),
            "pred_span_overlaps": int(order.get("pred_span_overlaps") or 0),
            "gold_span_overlaps": int(order.get("gold_span_overlaps") or 0),
        },
        "inversions": {
            "start_inversions": int(order.get("start_inversions") or 0),
            "end_inversions": int(order.get("end_inversions") or 0),
            "start_inversion_rate": order.get("start_inversion_rate"),
            "end_inversion_rate": order.get("end_inversion_rate"),
        },
        "slices": slices_out,
        "boundary_decomposition": summary.get("boundary_decomposition"),
        "transitions": summary.get("transitions"),
    }


# --------------------------------------------------------------------------- #
# Diagnostics (opt-in): position-binned metrics (H-A), audio/text
# counterfactuals (H-B information use), lead/backing flip (H-C). All gated
# behind --diagnose-position / --diagnose-counterfactuals (default off); the
# default report path is unchanged. No model code is touched: counterfactual
# forwards reuse the trainer step on harness-side manipulated numpy batches,
# each starting from the same pre-batch window state as the intact forward.
# --------------------------------------------------------------------------- #

#: Counterfactual variants, in fixed run order (raw predictions only; legacy
#: decode is the intact comparator anchor, not applied to ablated inputs).
CF_VARIANT_NAMES = (
    "audio_silence",
    "audio_noise",
    "text_blank",
    "text_swap",
    "audio_shuffle",
    "bg_flip",
)
CF_AUDIO_KEYS = ("mel", "rms", "mel_mask")
CF_TEXT_KEYS = (
    "word_bytes",
    "word_byte_mask",
    "word_syllables",
    "word_script",
    "word_line_idx",
    "word_is_bg",
    "word_has_bg_label",
    "word_mask",
)
#: Pack hop (window_pack.py: fixed 6.4 s hop, 50% overlap of 12.8 s windows).
CF_HOP_S = 6.4
#: Verdict thresholds for the position tests (documented in the reports).
POSITION_EDGE_MIN_MS = 30.0
POSITION_EDGE_MIN_FRAC = 0.10
POSITION_DRIFT_MIN_MS = 30.0


def counterfactual_variant_names() -> list[str]:
    """Fixed counterfactual variant list (see CF_VARIANT_NAMES)."""
    return list(CF_VARIANT_NAMES)


def _cf_copy_batch(batch: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in batch.items()}


def _cf_derangement(bsz: int, rng: np.random.Generator) -> np.ndarray:
    """Seeded derangement permutation of range(bsz); identity when bsz <= 1."""
    if bsz <= 1:
        return np.arange(max(bsz, 0))
    identity = np.arange(bsz)
    for _ in range(100):
        perm = rng.permutation(bsz)
        if bool(np.all(perm != identity)):
            return perm
    return np.roll(identity, 1)


def _gather_rows_adapted(src: dict[str, Any], key: str, row_idx: Any, target_shape: tuple[int, ...]) -> np.ndarray:
    """Rows ``src[key][row_idx[i]]`` adapted (zero-pad / crop) to target_shape."""
    arr = np.asarray(src[key])
    out = np.zeros(target_shape, dtype=arr.dtype)
    for i, r in enumerate(np.asarray(row_idx).tolist()):
        r = int(r)
        if r < 0 or r >= arr.shape[0]:
            continue
        dst = tuple(slice(0, min(t, s)) for t, s in zip(target_shape[1:], arr.shape[1:], strict=True))
        out[i][dst] = arr[r][dst]
    return out


def _donor_rows(
    batch: dict[str, Any], keys: tuple[str, ...], donor_perm: Any, donor_batch: dict[str, Any] | None
) -> dict[str, np.ndarray]:
    """Gather donor rows for ``keys``: previous batch if given, else in-batch perm."""
    out: dict[str, np.ndarray] = {}
    bsz = int(np.asarray(batch[keys[0]]).shape[0])
    for key in keys:
        if key not in batch:
            continue
        target = tuple(np.asarray(batch[key]).shape)
        if donor_batch is not None and key in donor_batch:
            out[key] = _gather_rows_adapted(donor_batch, key, [0] * bsz, target)
        else:
            out[key] = _gather_rows_adapted(batch, key, donor_perm, target)
    return out


def apply_audio_silence(batch: dict[str, Any]) -> dict[str, Any]:
    """Audio-ablated: mel and rms zeroed (pack padding representation), text intact."""
    out = _cf_copy_batch(batch)
    if "mel" in out:
        out["mel"] = np.zeros_like(np.asarray(out["mel"]))
    if "rms" in out:
        out["rms"] = np.zeros_like(np.asarray(out["rms"]))
    return out


def apply_audio_noise(batch: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Audio-ablated (matched noise): Gaussian noise matched per-array to the
    batch mel/rms mean and std, drawn from the caller's seeded generator."""
    out = _cf_copy_batch(batch)
    for key in ("mel", "rms"):
        if key in out:
            arr = np.asarray(out[key], dtype=np.float64)
            out[key] = rng.normal(float(arr.mean()), float(arr.std()), size=arr.shape).astype(out[key].dtype)
    return out


def apply_text_blank(batch: dict[str, Any]) -> dict[str, Any]:
    """Text-ablated: masked words keep structure (count, line grouping, is_bg)
    but bytes become [BOS, EOS], syllables 1, script PAD."""
    out = _cf_copy_batch(batch)
    mask = np.asarray(out["word_mask"]).astype(bool) if "word_mask" in out else None
    if "word_bytes" in out and mask is not None:
        wb = np.full(np.asarray(out["word_bytes"]).shape, PAD_ID, dtype=np.asarray(out["word_bytes"]).dtype)
        wm = np.zeros(np.asarray(out["word_byte_mask"]).shape, dtype=bool)
        wb[:, :, 0] = BOS_ID
        wb[:, :, 1] = EOS_ID
        wm[:, :, :2] = True
        wb = np.where(mask[:, :, None], wb, np.asarray(out["word_bytes"]))
        wm = np.where(mask[:, :, None], wm, np.asarray(out["word_byte_mask"]).astype(bool))
        out["word_bytes"], out["word_byte_mask"] = wb, wm
    if "word_syllables" in out and mask is not None:
        ws = np.asarray(out["word_syllables"]).copy()
        ws[mask] = 1
        out["word_syllables"] = ws
    if "word_script" in out and mask is not None:
        wt = np.asarray(out["word_script"]).copy()
        wt[mask] = SCRIPT_PAD
        out["word_script"] = wt
    return out


def apply_text_swap(
    batch: dict[str, Any], donor_perm: Any = None, donor_batch: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Text-swapped: all text-side arrays (incl. word_mask / word_is_bg) taken
    from seeded donor rows; audio arrays and gold timing untouched."""
    out = _cf_copy_batch(batch)
    out.update(_donor_rows(batch, CF_TEXT_KEYS, donor_perm, donor_batch))
    return out


def apply_audio_shuffle(
    batch: dict[str, Any], donor_perm: Any = None, donor_batch: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Audio-shuffled: mel/rms/mel_mask taken from seeded donor rows; text intact."""
    out = _cf_copy_batch(batch)
    out.update(_donor_rows(batch, CF_AUDIO_KEYS, donor_perm, donor_batch))
    return out


def apply_bg_flip(batch: dict[str, Any]) -> dict[str, Any]:
    """Flip word_is_bg on masked words only (lead<->backing input assignment)."""
    out = _cf_copy_batch(batch)
    if "word_is_bg" in out:
        bg = np.asarray(out["word_is_bg"]).astype(bool).copy()
        if "word_mask" in out:
            m = np.asarray(out["word_mask"]).astype(bool)
            bg[m] = ~bg[m]
        else:
            bg = ~bg
        out["word_is_bg"] = bg
    return out


def _pooled_arrays(windows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = ("gold_start", "gold_end", "pred_start", "pred_end", "conf", "is_bg", "pred_bg_prob")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for win in windows:
        for k in keys:
            if k in win and win[k] is not None:
                parts[k].append(np.asarray(win[k]).ravel())
    out: dict[str, np.ndarray] = {}
    for k, lst in parts.items():
        out[k] = np.concatenate(lst) if lst else np.empty(0)
    return out


def _paired_movement(intact: list[dict[str, Any]], variant: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-word prediction movement variant-vs-intact over aligned windows."""
    ds: list[np.ndarray] = []
    de: list[np.ndarray] = []
    dc: list[np.ndarray] = []
    n_compared = 0
    for a, b in zip(intact, variant, strict=False):
        n = min(len(np.asarray(a["pred_start"])), len(np.asarray(b["pred_start"])))
        if not n:
            continue
        n_compared += n
        ds.append((np.asarray(b["pred_start"])[:n] - np.asarray(a["pred_start"])[:n]) * 1000.0)
        de.append((np.asarray(b["pred_end"])[:n] - np.asarray(a["pred_end"])[:n]) * 1000.0)
        if "conf" in a and "conf" in b:
            dc.append(np.asarray(b["conf"])[:n] - np.asarray(a["conf"])[:n])
    def stats(vals: list[np.ndarray]) -> dict[str, Any]:
        if not vals:
            return {"mean_abs_ms": None, "median_abs_ms": None, "frac_abs_gt_100ms": None}
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if not v.size:
            return {"mean_abs_ms": None, "median_abs_ms": None, "frac_abs_gt_100ms": None}
        return {
            "mean_abs_ms": round(float(np.mean(np.abs(v))), 4),
            "median_abs_ms": round(float(np.median(np.abs(v))), 4),
            "frac_abs_gt_100ms": round(float(np.mean(np.abs(v) > 100.0)), 4),
        }
    dconf = np.concatenate(dc) if dc else np.empty(0)
    dconf = dconf[np.isfinite(dconf)] if dconf.size else dconf
    return {
        "n_words_compared": int(n_compared),
        "n_windows_intact": len(intact),
        "n_windows_variant": len(variant),
        "start": stats(ds),
        "end": stats(de),
        "conf_delta_mean": round(float(np.mean(dconf)), 4) if dconf.size else None,
    }


def _slice_bias(windows: list[dict[str, Any]], bg_value: bool | None) -> dict[str, Any]:
    a = _pooled_arrays(windows)
    if not a["gold_start"].size:
        return {"n": 0, "start_bias_ms": None, "end_bias_ms": None}
    sel = np.ones(a["gold_start"].shape, dtype=bool)
    if bg_value is not None and a["is_bg"].size == a["gold_start"].size:
        sel = a["is_bg"].astype(bool) == bg_value
    if not int(sel.sum()):
        return {"n": 0, "start_bias_ms": None, "end_bias_ms": None}
    return {
        "n": int(sel.sum()),
        "start_bias_ms": round(float(np.mean((a["pred_start"][sel] - a["gold_start"][sel]) * 1000.0)), 4),
        "end_bias_ms": round(float(np.mean((a["pred_end"][sel] - a["gold_end"][sel]) * 1000.0)), 4),
    }


def _bg_flip_analysis(intact: list[dict[str, Any]], flipped: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify how much flipping input word_is_bg changes timing/conf/stream."""
    move = _paired_movement(intact, flipped)
    a, b = _pooled_arrays(intact), _pooled_arrays(flipped)
    out: dict[str, Any] = {"movement": move}
    pa, pb = a.get("pred_bg_prob", np.empty(0)), b.get("pred_bg_prob", np.empty(0))
    if pa.size and pb.size and pa.shape == pb.shape and bool(np.all(np.isfinite(pa))) and bool(np.all(np.isfinite(pb))):
        stream_changed = (pa > 0.5) != (pb > 0.5)
        gold = a["is_bg"].astype(bool) if a["is_bg"].size == pa.size else np.zeros(pa.shape, dtype=bool)
        out["pred_bg_prob"] = {
            "n": int(pa.size),
            "mean_abs_delta": round(float(np.mean(np.abs(pb - pa))), 4),
            "frac_stream_changed_at_0p5": round(float(np.mean(stream_changed)), 4),
            "intact_pred_bg_rate": round(float(np.mean(pa > 0.5)), 4),
            "flipped_pred_bg_rate": round(float(np.mean(pb > 0.5)), 4),
            "intact_agree_gold_is_bg": round(float(np.mean((pa > 0.5) == gold)), 4),
            "flipped_agree_gold_is_bg": round(float(np.mean((pb > 0.5) == gold)), 4),
            "mean_prob_gold_lead_intact": round(float(np.mean(pa[~gold])), 4) if int((~gold).sum()) else None,
            "mean_prob_gold_backing_intact": round(float(np.mean(pa[gold])), 4) if int(gold.sum()) else None,
        }
    else:
        out["pred_bg_prob"] = {"available": False, "reason": "pred_word_bg_logit absent/non-finite in outputs"}
    for label, bgv in (("gold_lead", False), ("gold_backing", True)):
        sel_i = (a["is_bg"].astype(bool) == bgv) if a["is_bg"].size else np.empty(0, dtype=bool)
        sub_move = {"start": [], "end": [], "n": 0}
        for wa, wb in zip(intact, flipped, strict=False):
            ia = np.asarray(wa.get("is_bg", np.zeros(0))).astype(bool)
            n = min(ia.size, len(np.asarray(wb["pred_start"])))
            s = ia[:n] == bgv
            if int(s.sum()):
                sub_move["n"] += int(s.sum())
                sub_move["start"].append((np.asarray(wb["pred_start"])[:n][s] - np.asarray(wa["pred_start"])[:n][s]) * 1000.0)
                sub_move["end"].append((np.asarray(wb["pred_end"])[:n][s] - np.asarray(wa["pred_end"])[:n][s]) * 1000.0)
        def _abs(v: list[np.ndarray]) -> dict[str, Any]:
            if not v:
                return {"mean_abs_ms": None, "median_abs_ms": None}
            x = np.concatenate(v)
            return {"mean_abs_ms": round(float(np.mean(np.abs(x))), 4), "median_abs_ms": round(float(np.median(np.abs(x))), 4)}
        _ = sel_i
        out[label] = {"n": sub_move["n"], "start": _abs(sub_move["start"]), "end": _abs(sub_move["end"])}
    return out


def _weighted_slope(xs: Any, ys: Any, ws: Any) -> float | None:
    x, y, w = (np.asarray(v, dtype=np.float64) for v in (xs, ys, ws))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if int(ok.sum()) < 2:
        return None
    x, y, w = x[ok], y[ok], w[ok]
    xm = float(np.average(x, weights=w))
    ym = float(np.average(y, weights=w))
    den = float(np.sum(w * (x - xm) ** 2))
    return round(float(np.sum(w * (x - xm) * (y - ym)) / den), 4) if den > 0 else None


def _weighted_bin_mean(bins: list[dict[str, Any]], key: str) -> tuple[float | None, int]:
    num, den = 0.0, 0
    for b in bins:
        v = b.get(key)
        if v is not None and b.get("n"):
            num += float(v) * int(b["n"])
            den += int(b["n"])
    return (round(num / den, 4) if den else None), den


def _position_tests(table: dict[str, Any]) -> dict[str, Any]:
    """Edge / center-vs-edge / drift tests from one compute_position_binned_metrics table."""
    st = table["start_time"]["bins"]
    ed = table["edge_distance"]["bins"]
    centers = [0.5 * (float(b["bin_lo_s"]) + float(b["bin_hi_s"])) for b in st]
    ns = [int(b["n"]) for b in st]
    start_bias = [b["start_bias_ms"] for b in st]
    start_mae = [b["start_mae_ms"] for b in st]
    bias_slope = _weighted_slope(centers, start_bias, ns)
    mae_slope = _weighted_slope(centers, start_mae, ns)
    edge_first = ed[0] if ed else {}
    edge_far = ed[-1] if len(ed) > 1 else {}
    edge_delta = None
    if edge_first.get("start_mae_ms") is not None and edge_far.get("start_mae_ms") is not None:
        edge_delta = round(float(edge_first["start_mae_ms"]) - float(edge_far["start_mae_ms"]), 4)
    edge_frac = None
    if edge_delta is not None and edge_far.get("start_mae_ms") is not None and float(edge_far["start_mae_ms"]) > 0:
        edge_frac = round(edge_delta / float(edge_far["start_mae_ms"]), 4)
    first_last = [b for i, b in enumerate(st) if i == 0 or i == len(st) - 1]
    middle = [b for b in st if float(b["bin_lo_s"]) >= 5.0 and float(b["bin_hi_s"]) <= 8.0]
    fl_mae, fl_n = _weighted_bin_mean(first_last, "start_mae_ms")
    mid_mae, mid_n = _weighted_bin_mean(middle, "start_mae_ms")
    cv_delta = round(fl_mae - mid_mae, 4) if fl_mae is not None and mid_mae is not None else None
    span_s = float(st[-1]["bin_hi_s"]) if st else 0.0
    drift_total = round(bias_slope * span_s, 4) if bias_slope is not None else None
    edge_degraded = bool(
        edge_delta is not None and edge_delta > POSITION_EDGE_MIN_MS
        and (edge_frac is None or edge_frac > POSITION_EDGE_MIN_FRAC)
    )
    center_degraded = bool(cv_delta is not None and abs(cv_delta) > POSITION_EDGE_MIN_MS)
    drift_systematic = bool(drift_total is not None and abs(drift_total) > POSITION_DRIFT_MIN_MS)
    mae_spread = None
    vals = [float(b["start_mae_ms"]) for b in st if b["start_mae_ms"] is not None]
    if vals:
        mae_spread = round(max(vals) - min(vals), 4)
    bias_spread = None
    bvals = [float(v) for v in start_bias if v is not None]
    if bvals:
        bias_spread = round(max(bvals) - min(bvals), 4)
    return {
        "edge_distance": {
            "nearest_bin": edge_first,
            "farthest_bin": edge_far,
            "start_mae_delta_ms": edge_delta,
            "start_mae_delta_frac": edge_frac,
            "edge_degradation_detected": edge_degraded,
            "threshold": f"delta > {POSITION_EDGE_MIN_MS} ms and > {POSITION_EDGE_MIN_FRAC:.0%} of farthest bin",
        },
        "center_vs_edge_start_time": {
            "first_plus_last_bin_start_mae_ms": fl_mae,
            "first_plus_last_n": fl_n,
            "middle_5_to_8s_start_mae_ms": mid_mae,
            "middle_n": mid_n,
            "delta_ms": cv_delta,
            "center_vs_edge_difference_detected": center_degraded,
            "threshold": f"|delta| > {POSITION_EDGE_MIN_MS} ms",
        },
        "drift": {
            "start_bias_slope_ms_per_s": bias_slope,
            "start_mae_slope_ms_per_s": mae_slope,
            "implied_bias_drift_over_window_ms": drift_total,
            "window_span_s": span_s,
            "systematic_drift_detected": drift_systematic,
            "threshold": f"|implied drift| > {POSITION_DRIFT_MIN_MS} ms over the window",
            "start_time_bin_start_mae_spread_ms": mae_spread,
            "start_time_bin_start_bias_spread_ms": bias_spread,
        },
    }


def _build_position_diagnostic(
    raw_windows: list[dict[str, Any]], legacy_windows: list[dict[str, Any]] | None
) -> dict[str, Any]:
    raw_table = compute_position_binned_metrics(raw_windows)
    out: dict[str, Any] = {
        "raw": raw_table,
        "legacy_decode": (compute_position_binned_metrics(legacy_windows) if legacy_windows else None),
        "tests": {},
        "verdict": [],
    }
    out["tests"]["raw"] = _position_tests(raw_table)
    verdict: list[str] = []
    def add_tests(name: str, tests: dict[str, Any]) -> None:
        e, c, d = tests["edge_distance"], tests["center_vs_edge_start_time"], tests["drift"]
        verdict.append(
            f"{name} edge: nearest-edge (0-0.25s) start MAE {e['nearest_bin'].get('start_mae_ms')} ms vs farthest "
            f"{e['farthest_bin'].get('start_mae_ms')} ms (delta {e['start_mae_delta_ms']} ms, "
            f"frac {e['start_mae_delta_frac']}): edge degradation "
            f"{'DETECTED' if e['edge_degradation_detected'] else 'not detected'} "
            f"(threshold >{POSITION_EDGE_MIN_MS} ms and >{POSITION_EDGE_MIN_FRAC:.0%})."
        )
        verdict.append(
            f"{name} center-vs-edge (start_time): first+last bins {c['first_plus_last_bin_start_mae_ms']} ms "
            f"(n={c['first_plus_last_n']}) vs middle 5-8s {c['middle_5_to_8s_start_mae_ms']} ms "
            f"(n={c['middle_n']}), delta {c['delta_ms']} ms: difference "
            f"{'DETECTED' if c['center_vs_edge_difference_detected'] else 'not detected'}."
        )
        verdict.append(
            f"{name} drift: weighted start-bias slope {d['start_bias_slope_ms_per_s']} ms/s, "
            f"implied drift {d['implied_bias_drift_over_window_ms']} ms over {d['window_span_s']} s; "
            f"start-MAE slope {d['start_mae_slope_ms_per_s']} ms/s; bin spreads MAE "
            f"{d['start_time_bin_start_mae_spread_ms']} ms / bias {d['start_time_bin_start_bias_spread_ms']} ms: "
            f"systematic drift {'DETECTED' if d['systematic_drift_detected'] else 'not detected'}."
        )
    add_tests("raw", out["tests"]["raw"])
    if out["legacy_decode"] is not None:
        out["tests"]["legacy_decode"] = _position_tests(out["legacy_decode"])
        add_tests("legacy_decode", out["tests"]["legacy_decode"])
    out["verdict"] = verdict
    return out


def _headline_for(windows: list[dict[str, Any]]) -> dict[str, Any]:
    return _headline_row(summarize_windows(windows))


def _build_counterfactual_diagnostic(
    intact_windows: list[dict[str, Any]], cf_windows: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    intact = _headline_for(intact_windows)
    variants: dict[str, Any] = {}
    for name in CF_VARIANT_NAMES:
        wins = cf_windows.get(name) or []
        if not wins:
            variants[name] = {"available": False, "reason": "no windows collected"}
            continue
        h = _headline_for(wins)
        move = _paired_movement(intact_windows, wins)
        variants[name] = {
            "available": True,
            "headline": h,
            "movement_vs_intact": move,
            "delta_vs_intact_raw": {
                "word_mae_ms": (round(float(h["word"]["mae_ms"]) - float(intact["word"]["mae_ms"]), 4)
                                if h["word"]["mae_ms"] is not None and intact["word"]["mae_ms"] is not None else None),
                "mean_iou": (round(float(h["mean_iou"]) - float(intact["mean_iou"]), 4)
                             if h["mean_iou"] is not None and intact["mean_iou"] is not None else None),
            },
        }
    verdict: list[str] = []
    for name, v in variants.items():
        if not v.get("available"):
            continue
        mv = v["movement_vs_intact"]["start"]
        verdict.append(
            f"{name}: word MAE {v['headline']['word']['mae_ms']} ms (delta vs intact raw "
            f"{v['delta_vs_intact_raw']['word_mae_ms']} ms), median |start movement| "
            f"{mv['median_abs_ms']} ms, frac words moved >100 ms {mv['frac_abs_gt_100ms']}. "
            "Small movement + small MAE change => this checkpoint barely uses that input stream; "
            "large movement/MAE change => it does (within this checkpoint only)."
        )
    return {
        "intact_raw": intact,
        "variants": variants,
        "guardrail": (
            "These counterfactuals measure information USE by this checkpoint (epoch 3), "
            "not information presence in principle: a stream the model ignores here could "
            "still carry localizing signal another checkpoint/architecture could use, and "
            "ablated inputs (zeros/noise/blank/shuffled) are off-distribution by construction."
        ),
        "variant_definitions": {
            "audio_silence": "mel+rms replaced by zeros (pack padding representation); text identical",
            "audio_noise": "mel/rms replaced by seeded Gaussian noise matched to batch mean/std; text identical",
            "text_blank": "masked words: bytes [BOS,EOS], syllables 1, script PAD; word count/line grouping/is_bg kept; audio identical",
            "text_swap": "all text-side arrays (incl. word_mask, word_is_bg) from a seeded different row (in-batch derangement; previous-batch donor when batch size 1); audio identical",
            "audio_shuffle": "mel/rms/mel_mask from a seeded different row (same donor scheme); text identical",
            "bg_flip": "word_is_bg flipped on masked words; audio and text otherwise identical",
        },
        "verdict": verdict,
    }


def _build_lead_backing_diagnostic(
    raw_windows: list[dict[str, Any]],
    legacy_windows: list[dict[str, Any]] | None,
    flip_windows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    def pack(windows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        s = summarize_windows(windows)
        return {
            "label": label,
            "n_words": s["n_words"],
            "lead_slice": {**s["slices"]["lead_words"], "bias": _slice_bias(windows, False)},
            "backing_slice": {**s["slices"]["backing_words"], "bias": _slice_bias(windows, True)},
            "lead_backing_overlap_transition": s["transitions"]["lead_backing_overlap"],
            "word_to_pause_transition_context": s["transitions"]["word_to_pause"],
            "boundary_decomposition": s["boundary_decomposition"],
        }
    out: dict[str, Any] = {
        "raw": pack(raw_windows, "raw trainer predictions"),
        "legacy_decode": pack(legacy_windows, "legacy decode_alignments") if legacy_windows else None,
        "small_n_warning": (
            "Backing words n=392 and lead<->backing overlap junctions n=200 pairs (400 boundaries) "
            "on the full baseline protocol: small slices. Treat subgroup differences as "
            "high-uncertainty; no strong subgroup claims are made from these counts."
        ),
        "word_to_pause_context": (
            "Word->pause junctions (n=1732 pairs) are reported as acoustic-offset context only "
            "(H-B); they are not lead/backing evidence."
        ),
        "cannot_test_without_separated_audio": [
            "True acoustic lead-vs-backing counterfactuals (remove/attenuate only the backing vocal, swap lead/backing stems) are impossible from the mixed mel: the pack stores one mixed log-mel per window, with no source-separated stems.",
            "Whether the mel representation itself separates two simultaneous vocal sources cannot be answered by input-flag flips; that needs stem-level inputs or probes on separated audio.",
            "Needed to test it: per-window separated lead/backing stems (or stem mixes with known gains), re-rendered log-mel for lead-only / backing-only / mixed / gain-scaled mixes, and gold timings per stem.",
        ],
    }
    if flip_windows:
        out["bg_flip"] = _bg_flip_analysis(raw_windows, flip_windows)
        out["bg_flip_verdict"] = (
            "If timing movement, confidence change and predicted-stream change under the flip are all "
            "near zero, the model barely uses the word_is_bg input stream identity in this checkpoint."
        )
        out["input_flag_use_note"] = (
            "Measured flip movement is the evidence. Code context: gold word_is_bg is consumed as a "
            "training target / metric split (e.g. src/vey_lrc/model/network_v5.py:1551,1658 ff.); the "
            "eval forward's stream assignment comes from the model's own pred_word_bg_logit head "
            "(present in trainer outputs), not from the gold input flag."
        )
    return out


def _fmt_ms(v: Any) -> str:
    return "n/a" if v is None else f"{float(v):.1f}"


def _fmt_s(v: Any) -> str:
    # Seconds (bin edges): %g keeps 0.25 as "0.25" (%.1f would round it to 0.2).
    return "n/a" if v is None else f"{float(v):g}"


def _position_table_md(title: str, table: dict[str, Any]) -> list[str]:
    lines = [f"### {title}", "", "| section | bin (s) | n | start MAE | end MAE | center MAE | duration MAE | start bias | end bias |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for section in ("start_time", "center_position", "edge_distance", "hop_phase"):
        sec = table[section]
        extra = ""
        if section == "hop_phase":
            extra = f" (basis: {sec.get('basis')}; available={sec.get('available')})"
        lines.append(f"| **{section}**{extra} | | | | | | | | |")
        for b in sec.get("bins", []):
            lines.append(
                f"| {section} | [{_fmt_s(b['bin_lo_s'])}, {_fmt_s(b['bin_hi_s'])}] | {b['n']} | "
                f"{_fmt_ms(b['start_mae_ms'])} | {_fmt_ms(b['end_mae_ms'])} | {_fmt_ms(b['center_mae_ms'])} | "
                f"{_fmt_ms(b['duration_mae_ms'])} | {_fmt_ms(b['start_bias_ms'])} | {_fmt_ms(b['end_bias_ms'])} |"
            )
        if sec.get("n_out_of_range"):
            lines.append(f"| {section} | out_of_range | {sec['n_out_of_range']} | | | | | | |")
    return lines


def _render_position_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    pos = report["position_diagnostic"]
    lines = [
        "# Position-binned diagnostic (H-A, epoch-3 checkpoint)",
        "",
        f"Checkpoint: `{meta.get('checkpoint')}` epoch {meta.get('checkpoint_epoch')} | "
        f"windows: {meta.get('n_windows_evaluated')} | pack: `{meta.get('window_pack')}` | seed {meta.get('seed')}, "
        f"batch {meta.get('batch_size')}, amp={meta.get('amp')} (fp32 protocol when amp off).",
        "",
        "Binning keys on GOLD word position only (identical bins for raw and legacy decode). "
        "Bias = mean(pred-gold) ms (positive = prediction late). Hop phase basis is stated in the "
        "hop_phase section: pack windows start on the 6.4 s hop grid (start_sec = f0/FPS, f0 stepping "
        "by hop_frames), so window-local phase equals absolute phase modulo the hop; when the harness "
        "records window_start_s (no window-block shuffle) the basis is labelled absolute.",
        "",
        "## Raw predictions (raw-only tables below are labelled raw)",
        "",
    ]
    lines += _position_table_md("raw", pos["raw"])
    lines += ["", "## Legacy decode (A0_decode_legacy, the 353.2 ms comparator)", ""]
    if pos.get("legacy_decode"):
        lines += _position_table_md("legacy_decode", pos["legacy_decode"])
    else:
        lines.append("Legacy decode not computed in this run (raw-only run).")
    lines += ["", "## Hypothesis tests (edge degradation / center-vs-edge / monotonic drift)", ""]
    for v in pos.get("verdict", []):
        lines.append(f"- {v}")
    lines += [
        "",
        "Thresholds (fixed in harness): edge degradation = nearest-edge bin start MAE exceeds farthest "
        f"bin by >{POSITION_EDGE_MIN_MS} ms and >{POSITION_EDGE_MIN_FRAC:.0%}; center-vs-edge = |delta| "
        f">{POSITION_EDGE_MIN_MS} ms; systematic drift = |implied bias drift over the window| "
        f">{POSITION_DRIFT_MIN_MS} ms. See companion JSON for full per-bin tables and test payloads.",
        "",
        "Confound note: gold words are not randomly assigned to window positions. Edge-proximate "
        "words are disproportionately phrase-boundary / pause-adjacent words and middle bins are "
        "denser legato runs, so bin differences mix any true positional-representation effect with "
        "word-composition differences. The tests above are descriptive of this checkpoint on this "
        "protocol, not a causal isolation of position.",
        "",
    ]
    return "\n".join(lines)


def _render_counterfactual_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    cf = report["counterfactual_diagnostic"]
    lines = [
        "# Audio/text counterfactual diagnostic (information use, epoch-3 checkpoint)",
        "",
        f"Checkpoint: `{meta.get('checkpoint')}` epoch {meta.get('checkpoint_epoch')} | "
        f"windows: {meta.get('n_windows_evaluated')} | amp={meta.get('amp')}.",
        "",
        f"Guardrail: {cf.get('guardrail', '')}",
        "",
        "Counterfactuals are raw-prediction forwards on harness-side manipulated batches (same "
        "pre-batch window state as intact); legacy decode is reported only as the intact comparator "
        "anchor (353.2 ms on the full protocol), not applied to ablated inputs.",
        "",
        "| variant | n_words | word MAE | P50 | mean IoU | center MAE | start bias | end bias | median \\|Δstart\\| vs intact | frac moved >100ms | Δword MAE vs intact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    intact = cf["intact_raw"]
    def fmt4(v: Any) -> str:
        return "n/a" if v is None else f"{float(v):.4f}"
    def row(name: str, h: dict[str, Any], move_start: dict[str, Any] | None, dmae: Any) -> str:
        return (
            f"| {name} | {h['n_words']} | {_fmt_ms(h['word']['mae_ms'])} | {_fmt_ms(h['word']['median_ms'])} | "
            f"{fmt4(h['mean_iou'])} | {_fmt_ms((h.get('boundary_decomposition') or {}).get('center', {}).get('mae_ms'))} | "
            f"{_fmt_ms((h.get('signed_bias_ms') or {}).get('start_mean'))} | {_fmt_ms((h.get('signed_bias_ms') or {}).get('end_mean'))} | "
            f"{_fmt_ms((move_start or {}).get('median_abs_ms'))} | {fmt4((move_start or {}).get('frac_abs_gt_100ms'))} | {_fmt_ms(dmae)} |"
        )
    lines.append(row("intact_raw", intact, None, 0.0))
    for name, v in cf["variants"].items():
        if v.get("available"):
            lines.append(row(name, v["headline"], v["movement_vs_intact"]["start"], v["delta_vs_intact_raw"]["word_mae_ms"]))
        else:
            lines.append(f"| {name} | unavailable ({v.get('reason')}) | | | | | | | | | |")
    lines += ["", "## Variant definitions", ""]
    for k, v in cf.get("variant_definitions", {}).items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", "## Reading (measured movement, this checkpoint only)", ""]
    for v in cf.get("verdict", []):
        lines.append(f"- {v}")
    lines.append("")
    return "\n".join(lines)


def _render_lead_backing_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lb = report["lead_backing_diagnostic"]
    lines = [
        "# Lead/backing diagnostic (H-C, epoch-3 checkpoint)",
        "",
        f"Checkpoint: `{meta.get('checkpoint')}` epoch {meta.get('checkpoint_epoch')} | windows: {meta.get('n_windows_evaluated')}.",
        "",
        f"Small-n warning: {lb.get('small_n_warning', '')}",
        "",
        f"{lb.get('word_to_pause_context', '')}",
        "",
        "| source | slice | n | word MAE | start MAE | end MAE | duration MAE | center MAE | mean IoU | start bias | end bias |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src_name in ("raw", "legacy_decode"):
        src = lb.get(src_name)
        if not src:
            lines.append(f"| {src_name} | not computed (raw-only run) | | | | | | | | | |")
            continue
        for slice_label, sl in (("lead", src["lead_slice"]), ("backing", src["backing_slice"])):
            bias = sl.get("bias") or {}
            iou_s = "n/a" if sl.get("mean_iou") is None else f"{float(sl['mean_iou']):.4f}"
            lines.append(
                f"| {src_name} | {slice_label} | {sl['n_words']} | {_fmt_ms(sl['word']['mae_ms'])} | "
                f"{_fmt_ms(sl['start']['mae_ms'])} | {_fmt_ms(sl['end']['mae_ms'])} | {_fmt_ms(sl['duration']['mae_ms'])} | "
                f"{_fmt_ms(sl['center']['mae_ms'])} | {iou_s} | {_fmt_ms(bias.get('start_bias_ms'))} | {_fmt_ms(bias.get('end_bias_ms'))} |"
            )
        for tr_name in ("lead_backing_overlap_transition", "word_to_pause_transition_context"):
            tr = src[tr_name]
            lines.append(
                f"| {src_name} | transition:{tr_name} | {tr.get('n_pairs')} pairs | {_fmt_ms((tr.get('boundary') or {}).get('mae_ms'))} | "
                f"prev_end {_fmt_ms(tr.get('prev_end_mae_ms'))} | next_start {_fmt_ms(tr.get('next_start_mae_ms'))} | | | | | |"
            )
    if lb.get("bg_flip"):
        fb = lb["bg_flip"]
        lines += ["", "## bg_flip (word_is_bg input flip, raw predictions)", "",
                  f"- movement vs intact: {fb['movement']}",
                  f"- predicted-stream (pred_word_bg_logit): {fb.get('pred_bg_prob')}",
                  f"- gold lead movement: {fb.get('gold_lead')}",
                  f"- gold backing movement: {fb.get('gold_backing')}",
                  f"- {lb.get('bg_flip_verdict', '')}",
                  f"- {lb.get('input_flag_use_note', '')}", ""]
    lines += ["## Cannot be tested without source-separated audio", ""]
    for item in lb.get("cannot_test_without_separated_audio", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _gate_check(summary: dict[str, Any] | None, *, full_protocol: bool) -> dict[str, Any]:
    """Verify A0_raw reproduces the fixed baseline (full protocol only)."""
    if summary is None:
        return {"applicable": False, "passed": None, "reason": "no A0_raw summary"}
    if not full_protocol:
        return {
            "applicable": False,
            "passed": None,
            "reason": "subset/non-baseline protocol: gate not applicable, deltas are smoke-only",
            "a0_word_mae_ms": summary["slices"]["all"]["word"]["mae_ms"],
            "a0_n_words": summary["n_words"],
        }
    row = _headline_row(summary)
    actual: dict[str, Any] = {
        "n_words": row["n_words"],
        "n_boundaries": row["n_boundaries"],
        "word_mae_ms": row["word"]["mae_ms"],
        "word_median_ms": row["word"]["median_ms"],
        "word_p90_ms": row["word"]["p90_ms"],
        "word_within_50ms": row["word"]["within_50ms"],
        "word_within_100ms": row["word"]["within_100ms"],
        "boundary_mae_ms": row["boundary"]["mae_ms"],
        "boundary_median_ms": row["boundary"]["median_ms"],
        "boundary_p90_ms": row["boundary"]["p90_ms"],
        "mean_iou": row["mean_iou"],
        "signed_bias_start_ms": row["signed_bias_ms"]["start_mean"],
        "signed_bias_end_ms": row["signed_bias_ms"]["end_mean"],
        "start_inversions": row["inversions"]["start_inversions"],
        "end_inversions": row["inversions"]["end_inversions"],
        "pred_overlap_where_gold_disjoint": row["overlap"]["pred_overlap_where_gold_disjoint"],
        "pred_overlap_where_gold_disjoint_rate": row["overlap"]["pred_overlap_where_gold_disjoint_rate"],
        "adjacent_pairs_same_stream": row["overlap"]["adjacent_pairs_same_stream"],
    }
    checks: dict[str, Any] = {}
    passed = True
    for key, expected in BASELINE_EXPECTED.items():
        got = actual.get(key)
        tol = BASELINE_TOLERANCES.get(key)
        if tol is None:
            ok = got == expected
            diff = 0.0 if ok else None
        else:
            diff = None if got is None else round(abs(float(got) - float(expected)), 4)
            ok = got is not None and diff <= tol
        checks[key] = {"expected": expected, "actual": got, "abs_diff": diff, "tolerance": tol, "ok": bool(ok)}
        passed = passed and bool(ok)
    return {
        "applicable": True,
        "passed": bool(passed),
        "expected_source": "reports/eval_alignment_baseline.json (epoch 3, 1480 windows, fp32)",
        "checks": checks,
        "actual": actual,
    }


def _fmt_delta(base: Any, other: Any, *, invert: bool = False) -> str:
    if base is None or other is None:
        return "n/a"
    d = float(other) - float(base)
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.1f}"


def _verdict_lines(
    headline: dict[str, dict[str, Any]], gate: dict[str, Any]
) -> list[str]:
    """Honest trade-off verdict from measured headline rows (strings only)."""
    lines: list[str] = []
    if gate.get("applicable") and not gate.get("passed"):
        lines.append(
            "GATE FAILED: A0_raw does not reproduce the fixed baseline on the full "
            "protocol -- DO NOT TRUST DELTAS from this run."
        )
        return lines
    if not gate.get("applicable"):
        lines.append("Note: subset run -- A0 gate not applicable; treat deltas as smoke-only.")

    def cmp_pair(base_name: str, other_name: str, what: str) -> None:
        if base_name not in headline or other_name not in headline:
            return
        b, o = headline[base_name], headline[other_name]
        b_mae, o_mae = b["word"]["mae_ms"], o["word"]["mae_ms"]
        b_iou, o_iou = b["mean_iou"], o["mean_iou"]
        b_ov = b["overlap"]["pred_overlap_where_gold_disjoint_rate"]
        o_ov = o["overlap"]["pred_overlap_where_gold_disjoint_rate"]
        if None in (b_mae, o_mae, b_iou, o_iou, b_ov, o_ov):
            lines.append(f"{other_name} vs {base_name} ({what}): missing metrics.")
            return
        mae_d = float(o_mae) - float(b_mae)
        iou_d = float(o_iou) - float(b_iou)
        ov_d = float(o_ov) - float(b_ov)
        msg = (
            f"{other_name} vs {base_name} ({what}): word MAE {mae_d:+.1f}ms, "
            f"mean IoU {iou_d:+.4f}, gold-disjoint overlap rate {ov_d:+.4f} "
            f"({b_ov:.4f} -> {o_ov:.4f})."
        )
        if ov_d < -0.001 and (mae_d > 1.0 or iou_d < -0.002):
            msg += (
                " Overlap improves but MAE/IoU degrade: this is cosmetic span "
                "fixing, NOT a win."
            )
        elif mae_d < -1.0 and iou_d >= -0.002:
            msg += " MAE improves on this checkpoint/protocol (decode-only measurement)."
        elif mae_d > 1.0 or iou_d < -0.002:
            msg += " MAE/IoU degrade."
        lines.append(msg)

    cmp_pair("A0_decode_legacy", "A1_decode_monotonic", "monotonic_decode on, inside decode_alignments")
    cmp_pair("A1_decode_monotonic", "A2_decode_monotonic_midpoint", "span competition midpoint on monotonic decode")
    cmp_pair(
        "A1_decode_monotonic",
        "A2_decode_monotonic_confidence_duration",
        "span competition confidence_duration on monotonic decode",
    )
    cmp_pair(
        "A1_decode_monotonic",
        "A2_decode_postspan_midpoint",
        "prediction-only sequence-global span fix on extracted A1 spans (incl cross-line)",
    )
    cmp_pair(
        "A1_decode_monotonic",
        "A2_decode_postspan_confidence_duration",
        "prediction-only sequence-global span fix on extracted A1 spans (incl cross-line)",
    )
    cmp_pair("A0_raw", "S_raw_span_midpoint", "prediction-only span fix on raw spans (supplementary)")
    cmp_pair(
        "A0_raw",
        "S_raw_span_confidence_duration",
        "prediction-only span fix on raw spans (supplementary)",
    )
    lines.append(
        "ORACLE rows use gold spans (leakage, non-deployable) and are an upper-bound "
        "diagnostic only; they are never evidence for a deployable win."
    )
    lines.append(
        "Scope: decode-only measurements on the epoch-3 checkpoint under the fixed "
        "baseline protocol. Raw-vs-decode differences conflate the DP blend/snap/repair."
    )
    return lines


def _render_ab_markdown(report: dict[str, Any]) -> str:
    headline: dict[str, dict[str, Any]] = report.get("headline", {})
    variants_meta = {v["name"]: v for v in report["meta"].get("ab_variants", [])}
    gate = report.get("gate", {})

    def fmt(v: Any, nd: int = 1) -> str:
        return "n/a" if v is None else f"{float(v):.{nd}f}"

    def table_rows(names: list[str]) -> list[str]:
        rows: list[str] = []
        for name in names:
            if name not in headline:
                continue
            h = headline[name]
            w = h["word"]
            b = h["boundary"]
            ov = h["overlap"]
            inv = h["inversions"]
            rows.append(
                f"| {name} | {w['n']} | {fmt(w['mae_ms'])} | {fmt(w['median_ms'])} | {fmt(w['p90_ms'])} "
                f"| {fmt(b['mae_ms'])} | {fmt(b['median_ms'])} | {fmt(b['p90_ms'])} "
                f"| {fmt(w['within_30ms'], 4)} | {fmt(w['within_50ms'], 4)} | {fmt(w['within_100ms'], 4)} "
                f"| {fmt(h['mean_iou'], 4)} | {fmt(ov['pred_overlap_where_gold_disjoint_rate'], 4)} "
                f"({ov['pred_overlap_where_gold_disjoint']}/{ov['adjacent_pairs_same_stream']}) "
                f"| {inv['start_inversions']} | {inv['end_inversions']} |"
            )
        return rows

    header = (
        "| variant | n_words | word MAE | P50 | P90 | bnd MAE | P50 | P90 "
        "| <=30ms | <=50ms | <=100ms | mean IoU | overlap@disjoint | start inv | end inv |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    deployable = [
        n
        for n, v in variants_meta.items()
        if v.get("deployable") and n in headline
    ]
    # Keep a stable, spec-ordered deployable table.
    order_names = [v["name"] for v in report["meta"].get("ab_variants", []) if v.get("deployable")]
    deployable = [n for n in order_names if n in headline]
    oracle_names = [v["name"] for v in report["meta"].get("ab_variants", []) if v.get("oracle")]

    bd_lines: list[str] = []
    for name in deployable:
        h = headline[name]
        bd = h.get("boundary_decomposition") or {}
        bd_lines.append(
            f"| {name} | {fmt((bd.get('start') or {}).get('mae_ms'))} | {fmt((bd.get('end') or {}).get('mae_ms'))} "
            f"| {fmt((bd.get('duration') or {}).get('mae_ms'))} | {fmt((bd.get('center') or {}).get('mae_ms'))} |"
        )

    slice_lines: list[str] = []
    for name in deployable:
        h = headline[name]
        for slice_name, sl in h.get("slices", {}).items():
            slice_lines.append(
                f"| {name} | {slice_name} | {sl['n_words']} | {fmt(sl['word_mae_ms'])} | {fmt(sl['mean_iou'], 4)} |"
            )

    trans_lines: list[str] = []
    for name in deployable:
        tr = headline[name].get("transitions") or {}
        for cat, tv in tr.items():
            bnd = tv.get("boundary") or {}
            trans_lines.append(
                f"| {name} | {cat} | {tv.get('n_pairs')} | {fmt(bnd.get('mae_ms'))} "
                f"| {fmt(tv.get('prev_end_mae_ms'))} | {fmt(tv.get('next_start_mae_ms'))} |"
            )

    calib_lines: list[str] = []
    for name in deployable:
        sh = report.get("variants", {}).get(name, {}).get("mae_calibration_split_half")
        if sh:
            calib_lines.append(
                f"| {name} | {sh.get('split_unit')} | {sh.get('fit_n_words')} | {sh.get('eval_n_words')} "
                f"| {fmt(sh.get('mean_abs_binned_calibration_error_ms'))} "
                f"| {fmt(sh.get('per_word_mean_abs_calibration_error_ms'))} "
                f"| {fmt(sh.get('eval_overall_signed_error_ms'))} |"
            )

    verdict = "\n".join(f"- {ln}" for ln in report.get("verdict", []))
    meta = report["meta"]
    gate_text = (
        f"applicable={gate.get('applicable')} passed={gate.get('passed')} "
        f"-- {gate.get('reason', 'full-protocol check against reports/eval_alignment_baseline.json')}"
    )
    return (
        "# Experiment A -- monotonic decode A/B (epoch-3 checkpoint, decode-only)\n\n"
        f"Checkpoint: `{meta.get('checkpoint')}` epoch {meta.get('checkpoint_epoch')} | "
        f"windows evaluated: {meta.get('n_windows_evaluated')} | pack: `{meta.get('window_pack')}`\n\n"
        "Fixed baseline: 1480 windows, 23,879 timed words / 47,758 boundaries, fp32, "
        "trainer `_step_from_collated(use_gold_windows=False)`, amp off. "
        "A1/A2 use the real `decode_alignments` path (`mode=line2word`, gold line "
        "timings from the pack as deployment inputs, `detect_bg=False`, "
        "word gold timings never passed to the decoder). No naive DP shortcut.\n\n"
        f"## Gate (A0_raw vs fixed baseline)\n\n{gate_text}\n\n"
        "## Deployable A/B headline\n\n"
        f"{header}\n" + "\n".join(table_rows(deployable)) + "\n\n"
        "## ORACLE diagnostics (GOLD LEAKAGE -- NON-DEPLOYABLE, never ranked as wins)\n\n"
        f"{header}\n" + "\n".join(table_rows(oracle_names)) + "\n\n"
        "Oracle correction applies only where GOLD spans are disjoint "
        "(`gold_end_i <= gold_start_{i+1}`) via "
        "`apply_oracle_gold_disjoint_span_competition(..., oracle_gold_disjoint_only=True)`; "
        "deployable rows use prediction-only `apply_span_competition` / decode-internal "
        "span competition and read no gold spans.\n\n"
        "## Boundary decomposition (pooled MAE ms: start / end / duration / center)\n\n"
        "| variant | start | end | duration | center |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(bd_lines) + "\n\n"
        "## Slices (word MAE ms / mean IoU)\n\n"
        "| variant | slice | n_words | word MAE | mean IoU |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(slice_lines) + "\n\n"
        "Slice definitions: short = gold duration <300ms; repeated = token repeats in "
        "window; legato-adjacent boundaries = gold gap <50ms; lead/backing = gold stream.\n\n"
        "## Transition-conditional junction MAE ms (prev-end / next-start pooled)\n\n"
        "| variant | transition | n_pairs | boundary MAE | prev_end MAE | next_start MAE |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(trans_lines) + "\n\n"
        "Transitions (from eval_metrics definitions): vowel->consonant / consonant->vowel "
        "by first/last alphabetic letter of word text; word->pause gold gap >300ms; legato gap <50ms; "
        "lead<->backing gold overlap >0. Categories are not mutually exclusive.\n\n"
        "## Split-half MAE calibration (fit parity-0 tracks, eval parity-1)\n\n"
        "| variant | split_unit | fit n | eval n | binned err | per-word err | signed err |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(calib_lines) + "\n\n"
        "Split-half is eval-side tooling only (no learned calibration head). Track ids are "
        "pack-lane segment ids inferred in the harness (iterator exposes no sample id).\n\n"
        "## Honest verdict\n\n"
        f"{verdict}\n\n"
        "No accuracy claims beyond these decode-only measurements on the epoch-3 checkpoint. "
        "Full per-variant `summarize_windows` tables (slices, boundary decomposition, "
        "transitions, confidence + split-half calibration) are in the companion JSON.\n"
    )


def _fmt_stats(label: str, stats: dict[str, Any]) -> str:
    if stats.get("mae_ms") is None:
        return f"  {label:<28} n=0"
    return (
        f"  {label:<28} n={stats['n']:<7} MAE={stats['mae_ms']:>9.1f}ms "
        f"P50={stats['median_ms']:>8.1f} P90={stats['p90_ms']:>8.1f} "
        f"<=30ms={stats['within_30ms']:.3f} <=50ms={stats['within_50ms']:.3f} <=100ms={stats['within_100ms']:.3f}"
    )


def _print_summary(report: dict[str, Any]) -> None:
    for section in ("raw",):
        data = report[section]
        print(f"\n== {section} (n_words={data['n_words']}) ==")
        for name in (
            "all",
            "short_words_lt_300ms",
            "duration_lt_200ms",
            "legato_boundaries_lt_50ms_gap",
            "repeated_words_in_window",
            "lead_words",
            "backing_words",
        ):
            sl = data["slices"][name]
            print(_fmt_stats(f"{name} [word]", sl["word"]))
            print(_fmt_stats(f"{name} [boundary]", sl["boundary"]))
        print(f"  mean IoU (all)          = {data['slices']['all']['mean_iou']}")
        print(f"  signed bias ms          = {data['signed_bias_ms']}")
        print(f"  order                   = {data['order']}")
        print("  confidence calibration (bin: n mean_conf wordMAE within50 meanIoU IoU>=0.4):")
        for b in data["confidence_calibration"]:
            if b["n"]:
                print(
                    f"    [{b['bin_lo']:.1f},{b['bin_hi']:.1f}) n={b['n']:<7} conf={b['mean_conf']:.3f} "
                    f"mae={b['word_mae_ms']:.1f}ms <=50ms={b['within_50ms']:.3f} "
                    f"IoU={b['mean_iou']:.3f} IoU>=0.4={b['iou_ge_0p4_frac']:.3f}"
                )


def _print_ab_summary(report: dict[str, Any]) -> None:
    gate = report.get("gate", {})
    print(f"\n== Experiment A AB (gate applicable={gate.get('applicable')} passed={gate.get('passed')}) ==")
    for name, h in report.get("headline", {}).items():
        w = h["word"]
        print(
            f"  {name:<42} n={h['n_words']:<7} wordMAE={w['mae_ms']} P50={w['median_ms']} "
            f"P90={w['p90_ms']} IoU={h['mean_iou']} "
            f"overlap={h['overlap']['pred_overlap_where_gold_disjoint_rate']} "
            f"inv={h['inversions']['start_inversions']}/{h['inversions']['end_inversions']}"
        )
    for line in report.get("verdict", []):
        print(f"  verdict: {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--window-pack", type=Path, default=DEFAULT_WINDOW_PACK)
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=512, help="max windows to evaluate (0 = all under caps)")
    parser.add_argument(
        "--windows-per-track",
        type=int,
        default=4,
        help="per-track window cap passed to the pack iterator (0 = all)",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-block-shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shuffle-tracks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-tracks", type=int, default=0, help="override track count (0 = derived from --limit)")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="autocast (default off: bf16 CUDA forwards are nondeterministic, fp32 repeats to <1e-6 s)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--ab",
        action="store_true",
        help=(
            "Experiment A monotonic-decode A/B: A0_raw gate anchor + decode_alignments "
            "variants (legacy/monotonic/span) + supplementary raw-span and separated "
            "ORACLE diagnostics; writes JSON + Markdown (default output "
            "reports/eval_alignment_ab.json when --output is not given)"
        ),
    )
    parser.add_argument(
        "--ab-md-output",
        type=Path,
        default=None,
        help="Markdown path for --ab mode (default: --output with .md suffix)",
    )
    parser.add_argument(
        "--ab-gate-strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="on full-protocol runs, exit nonzero after writing reports if the A0 gate fails",
    )
    parser.add_argument(
        "--diagnose-position",
        action="store_true",
        help=(
            "position-binned diagnostic (H-A): GOLD-position bins for raw + legacy decode; "
            "writes Markdown next to --output (or --position-md-output)"
        ),
    )
    parser.add_argument("--position-md-output", type=Path, default=None)
    parser.add_argument(
        "--diagnose-counterfactuals",
        action="store_true",
        help=(
            "audio/text counterfactuals + bg flip (H-B/H-C): extra raw forwards on "
            "harness-side manipulated batches; writes counterfactual + lead/backing reports"
        ),
    )
    parser.add_argument(
        "--counterfactual-output",
        type=Path,
        default=ROOT / "reports/counterfactual_diagnostic.json",
    )
    parser.add_argument("--counterfactual-md-output", type=Path, default=None)
    parser.add_argument(
        "--lead-backing-output",
        type=Path,
        default=None,
        help="also write lead/backing report here (default: reports/lead_backing_diagnostic.json when counterfactuals on)",
    )
    args = parser.parse_args()
    if args.ab and args.output == DEFAULT_OUTPUT:
        args.output = DEFAULT_AB_OUTPUT

    torch.manual_seed(args.seed)
    device = select_device(args.device)
    pack = WindowPack.open(args.window_pack)
    if pack is None:
        raise SystemExit(f"cannot open window pack: {args.window_pack}")
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    t_load0 = time.time()
    model, mcfg, ckpt = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    load_s = time.time() - t_load0
    n_params = int(sum(p.numel() for p in model.parameters()))

    if args.max_tracks > 0:
        max_tracks: int | None = args.max_tracks
    elif args.limit > 0 and args.windows_per_track > 0:
        max_tracks = math.ceil(args.limit / args.windows_per_track)
    else:
        max_tracks = None

    windows: list[dict[str, Any]] = []
    ab_specs = ab_variant_specs() if args.ab else []
    decode_specs = [s for s in ab_specs if s["kind"] == "decode"]
    want_lead_backing = bool(args.diagnose_counterfactuals or args.lead_backing_output is not None)
    if not decode_specs and (args.diagnose_position or want_lead_backing):
        # Legacy-decode comparator only (position / lead-backing diagnostics).
        decode_specs = [s for s in ab_variant_specs() if s["name"] == "A0_decode_legacy"]
    decode_windows: dict[str, list[dict[str, Any]]] = {s["name"]: [] for s in decode_specs}
    decode_diag: dict[str, Any] = {
        "errors": {s["name"]: 0 for s in decode_specs},
        "error_examples": [],
        "tokenized": {"n_mask_words": 0, "n_tokenized_words": 0, "n_pack_lines": 0, "n_tokenized_lines": 0,
                      "n_leftover_words": 0, "n_empty_lines": 0, "rows": 0},
    }
    lane_tracker = LaneTrackTracker()
    lane_steps: list[int] = []  # per-lane step index within track (position mode)
    cf_windows: dict[str, list[dict[str, Any]]] = (
        {name: [] for name in CF_VARIANT_NAMES} if args.diagnose_counterfactuals else {}
    )
    cf_rng = np.random.default_rng(args.seed + 7919) if args.diagnose_counterfactuals else None
    cf_donor_prev: dict[str, Any] | None = None
    cf_self_donor_batches = 0
    n_windows = 0
    n_batches = 0
    tracks_started = 0
    shapes: dict[str, Any] = {}
    state: torch.Tensor | None = None

    t0 = time.time()
    with torch.no_grad():
        for np_batch, surviving in pack.iter_sequential_batches(
            args.split,
            batch_size=args.batch_size,
            max_tracks=max_tracks,
            max_windows_per_track=args.windows_per_track,
            shuffle=args.shuffle_tracks,
            seed=args.seed,
            prefetch=0,
            window_block_shuffle=args.window_block_shuffle,
        ):
            bsz_now = int(np_batch["mel"].shape[0])
            lane_track_ids = lane_tracker.advance(surviving, bsz_now)
            if args.diagnose_position:
                if surviving is None:
                    lane_steps = [0] * bsz_now
                else:
                    lane_steps = [lane_steps[int(s)] + 1 for s in surviving]
            if surviving is None:
                state = None
                tracks_started += bsz_now
            elif state is not None:
                state = state[surviving].detach()
            t_batch = _batch_to_device(np_batch, device)
            _loss, _metrics, out, _batch = _step_from_collated(
                model,
                t_batch,
                device,
                use_gold_windows=False,
                use_amp=args.amp,
                return_out=True,
            )
            state = out["window_state"].detach() if "window_state" in out else None
            n_batches += 1
            bsz = int(np_batch["mel"].shape[0])
            n_windows += bsz
            if not shapes:
                shapes = {
                    "mel": [int(x) for x in np_batch["mel"].shape],
                    "word_mask": [int(x) for x in np_batch["word_mask"].shape],
                    "pred_word_start": [int(x) for x in out["pred_word_start"].shape],
                    "word_frame_logits": [int(x) for x in out["word_frame_logits"].shape]
                    if "word_frame_logits" in out
                    else None,
                }

            pred_s_all = out["pred_word_start"].float().cpu().numpy()
            pred_e_all = out["pred_word_end"].float().cpu().numpy()
            conf_all = torch.sigmoid(out["pred_word_conf_logit"].float()).cpu().numpy()
            bg_all = (
                torch.sigmoid(out["pred_word_bg_logit"].float()).cpu().numpy()
                if "pred_word_bg_logit" in out
                else np.full(pred_s_all.shape, np.nan, dtype=np.float64)
            )
            # Counterfactual forwards (diagnostics only): same pre-batch state,
            # discarded successor state; intact chain above is never polluted.
            cf_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            if args.diagnose_counterfactuals and cf_rng is not None:
                perm_text = _cf_derangement(bsz_now, cf_rng)
                perm_audio = _cf_derangement(bsz_now, cf_rng)
                donor_prev = cf_donor_prev if bsz_now <= 1 else None
                if bsz_now <= 1 and donor_prev is None:
                    cf_self_donor_batches += 1
                cf_np: dict[str, dict[str, Any]] = {
                    "audio_silence": apply_audio_silence(np_batch),
                    "audio_noise": apply_audio_noise(np_batch, cf_rng),
                    "text_blank": apply_text_blank(np_batch),
                    "text_swap": apply_text_swap(np_batch, perm_text, donor_prev),
                    "audio_shuffle": apply_audio_shuffle(np_batch, perm_audio, donor_prev),
                    "bg_flip": apply_bg_flip(np_batch),
                }
                for cf_name in CF_VARIANT_NAMES:
                    _l, _m, out_cf, _b = _step_from_collated(
                        model,
                        _batch_to_device(cf_np[cf_name], device),
                        device,
                        use_gold_windows=False,
                        use_amp=args.amp,
                        return_out=True,
                    )
                    cf_preds[cf_name] = (
                        out_cf["pred_word_start"].float().cpu().numpy(),
                        out_cf["pred_word_end"].float().cpu().numpy(),
                        torch.sigmoid(out_cf["pred_word_conf_logit"].float()).cpu().numpy(),
                        (
                            torch.sigmoid(out_cf["pred_word_bg_logit"].float()).cpu().numpy()
                            if "pred_word_bg_logit" in out_cf
                            else np.full(pred_s_all.shape, np.nan, dtype=np.float64)
                        ),
                    )
            outputs_np: dict[str, Any] | None = None
            if decode_specs:
                outputs_np = {
                    k: out[k].detach().cpu().numpy()
                    for k in DECODE_OUTPUT_KEYS
                    if k in out and torch.is_tensor(out[k])
                }
            frame_seconds = float(getattr(mcfg, "frame_seconds", 0.01))

            for row in range(bsz):
                valid = (
                    np_batch["word_mask"][row].astype(bool)
                    & np_batch["word_has_timing"][row].astype(bool)
                    & (np_batch["word_end"][row] > np_batch["word_start"][row])
                    & np.isfinite(np_batch["word_start"][row])
                    & np.isfinite(np_batch["word_end"][row])
                    & np.isfinite(pred_s_all[row])
                    & np.isfinite(pred_e_all[row])
                )
                idx = np.flatnonzero(valid)
                if idx.size == 0:
                    continue
                tokens = [
                    _decode_word_bytes(np_batch["word_bytes"][row, j], np_batch["word_byte_mask"][row, j])
                    for j in idx
                ]
                token_counts = Counter(t for t in tokens if t)
                repeated = np.array([bool(t) and token_counts[t] >= 2 for t in tokens], dtype=bool)
                is_bg = np_batch["word_is_bg"][row][idx].astype(bool)
                base: dict[str, Any] = {
                    "gold_start": np_batch["word_start"][row][idx].astype(np.float64),
                    "gold_end": np_batch["word_end"][row][idx].astype(np.float64),
                    "conf": conf_all[row][idx].astype(np.float64),
                    "is_bg": is_bg,
                    "repeated": repeated,
                    "track_id": int(lane_track_ids[row]),
                }
                base["word_texts"] = np.asarray(
                    [tok.words[int(i)].text for i in idx], dtype=object
                )
                if args.diagnose_position and not args.window_block_shuffle:
                    # No block shuffle: lane step k is track window k, whose
                    # pack start_sec is k * hop (windows start on the hop grid).
                    base["window_start_s"] = float(lane_steps[row] * CF_HOP_S)
                win = {**base, "pred_start": pred_s_all[row][idx].astype(np.float64), "pred_end": pred_e_all[row][idx].astype(np.float64)}
                if args.diagnose_counterfactuals:
                    win["pred_bg_prob"] = bg_all[row][idx].astype(np.float64)
                windows.append(win)
                if args.diagnose_counterfactuals:
                    for cf_name in CF_VARIANT_NAMES:
                        if cf_name not in cf_preds:
                            continue
                        cps, cpe, cconf, cbg = cf_preds[cf_name]
                        cf_windows[cf_name].append(
                            {
                                **{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()},
                                "pred_start": cps[row][idx].astype(np.float64),
                                "pred_end": cpe[row][idx].astype(np.float64),
                                "conf": cconf[row][idx].astype(np.float64),
                                "pred_bg_prob": cbg[row][idx].astype(np.float64),
                            }
                        )
                if decode_specs and outputs_np is not None:
                    try:
                        tok_row, mask_positions, tdiag = _tokenized_from_pack_row(np_batch, row)
                        decode_diag["tokenized"]["rows"] += 1
                        for dk in decode_diag["tokenized"]:
                            if dk in tdiag:
                                decode_diag["tokenized"][dk] += int(tdiag[dk])
                        pos_to_mask_order = {int(p): k for k, p in enumerate(mask_positions.tolist())}
                        timed_order = [pos_to_mask_order[int(j)] for j in idx.tolist()]
                        for spec in decode_specs:
                            try:
                                _doc, dstats = decode_alignments(
                                    outputs_np,
                                    tok_row,
                                    batch_index=row,
                                    mode="line2word",
                                    frame_seconds=frame_seconds,
                                    audio_duration=None,
                                    detect_bg=False,
                                    emit_syllables=False,
                                    monotonic_decode=bool(spec["monotonic_decode"]),
                                    span_competition_mode=spec["span_competition_mode"],
                                )
                                d_s, d_e, d_c = _extract_decode_spans(
                                    list(dstats.get("words_telemetry") or []), tok_row.num_words
                                )
                                dwin = {
                                    **{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()},
                                    "pred_start": d_s[timed_order].astype(np.float64),
                                    "pred_end": d_e[timed_order].astype(np.float64),
                                    "conf": d_c[timed_order].astype(np.float64),
                                }
                                decode_windows[spec["name"]].append(dwin)
                            except Exception as exc:  # noqa: BLE001 - record, never silently substitute raw
                                decode_diag["errors"][spec["name"]] += 1
                                if len(decode_diag["error_examples"]) < 5:
                                    decode_diag["error_examples"].append(
                                        {"variant": spec["name"], "row": int(row), "error": repr(exc)}
                                    )
                    except Exception as exc:  # noqa: BLE001
                        for spec in decode_specs:
                            decode_diag["errors"][spec["name"]] += 1
                        if len(decode_diag["error_examples"]) < 5:
                            decode_diag["error_examples"].append(
                                {"variant": "tokenized", "row": int(row), "error": repr(exc)}
                            )
            if args.diagnose_counterfactuals:
                cf_donor_prev = {
                    k: np.asarray(np_batch[k]).copy()
                    for k in (*CF_AUDIO_KEYS, *CF_TEXT_KEYS)
                    if k in np_batch
                }
            if args.limit > 0 and n_windows >= args.limit:
                break
    runtime_s = time.time() - t0
    pack.close()

    cfg_dict: dict[str, Any] = asdict(mcfg) if is_dataclass(mcfg) else vars(mcfg)
    cfg_dict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg_dict.items()}

    report: dict[str, Any] = {
        "meta": {
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "checkpoint_step": ckpt.get("step") if isinstance(ckpt, dict) else None,
            "checkpoint_best_val_loss": ckpt.get("best_val_loss") if isinstance(ckpt, dict) else None,
            "model_config": cfg_dict,
            "params_total": n_params,
            "window_pack": str(args.window_pack),
            "split": args.split,
            "limit_requested": args.limit,
            "limit_semantics": (
                "whole sequential batches taken until cumulative windows >= limit; "
                "with windows_per_track>0 the track count is ceil(limit/windows_per_track) "
                "over shuffled tracks and windows are the first (or random-block) windows per track"
            ),
            "windows_per_track": args.windows_per_track,
            "window_block_shuffle": args.window_block_shuffle,
            "shuffle_tracks": args.shuffle_tracks,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_tracks": max_tracks,
            "device": str(device),
            "amp": args.amp,
            "n_windows_evaluated": n_windows,
            "n_batches": n_batches,
            "tracks_started_approx": tracks_started,
            "shapes_first_batch": shapes,
            "load_s": round(load_s, 3),
            "runtime_s": round(runtime_s, 3),
            "seconds_per_window": round(runtime_s / max(1, n_windows), 4),
            "protocol": (
                "trainer._step_from_collated use_gold_windows=False, model.eval(), "
                "v6 window_state carried across sequential windows; pooled over all timed words"
            ),
            "notes": [
                "Subset is stated by n_windows_evaluated/n_batches/tracks_started_approx above; not the full val split unless limit=0.",
                "Columns are window-local seconds from the pack; no cross-window stitching.",
                "No accuracy claim for any untrained variant; this harness only measures the loaded checkpoint.",
                "amp defaults off: bf16 CUDA forwards were measured nondeterministic (repeat-forward boundary diffs up to ~8 ms), fp32 repeats to <1e-6 s, so the baseline JSON is exactly reproducible.",
                "No monotonic-DP decode section in the default (non-AB) report: a naive whole-window DP over log_softmax(word_frame_logits) was smoke-tested and collapses to min-duration spans (mean IoU 0.040 vs raw 0.279 on a 16-window smoke) because decoder.monotonic_dp_spans is only fed correctly by decode_alignments' emit/bonus construction (decoder.py _build_word_lp and bonuses); replicating that pipeline was out of scope, so order/crossing errors are reported on raw predictions instead.",
            ],
        },
        "raw": summarize_windows(windows),
    }

    legacy_windows = decode_windows.get("A0_decode_legacy") if decode_specs else None
    lead_backing_path: Path | None = None
    if args.diagnose_position or args.diagnose_counterfactuals or args.lead_backing_output is not None:
        report["meta"]["diagnostics"] = {
            "diagnose_position": bool(args.diagnose_position),
            "diagnose_counterfactuals": bool(args.diagnose_counterfactuals),
            "counterfactual_variants": list(CF_VARIANT_NAMES) if args.diagnose_counterfactuals else [],
            "cf_seed_offset": 7919,
            "cf_self_donor_batches": int(cf_self_donor_batches),
            "cf_donor_scheme": (
                "seeded in-batch derangement per batch; previous-batch row-0 donor when batch size 1 "
                "(shape-adapted zero-pad/crop); self-donor counted in cf_self_donor_batches"
            ),
            "legacy_decode_computed": bool(legacy_windows),
            "legacy_decode_errors": decode_diag["errors"].get("A0_decode_legacy"),
            "hop_basis_note": (
                "window_start_s recorded only with --diagnose-position and no window-block-shuffle "
                "(lane step * 6.4s = pack start_sec); otherwise hop phase falls back to the "
                "labelled window_local basis in compute_position_binned_metrics"
            ),
        }
    if args.diagnose_position:
        report["position_diagnostic"] = _build_position_diagnostic(windows, legacy_windows)
    if args.diagnose_counterfactuals:
        report["counterfactual_diagnostic"] = _build_counterfactual_diagnostic(windows, cf_windows)
    if want_lead_backing:
        report["lead_backing_diagnostic"] = _build_lead_backing_diagnostic(
            windows, legacy_windows, cf_windows.get("bg_flip") if args.diagnose_counterfactuals else None
        )
        lead_backing_path = args.lead_backing_output or (ROOT / "reports/lead_backing_diagnostic.json")

    gate_failed = False
    if args.ab:
        frame_seconds = float(getattr(mcfg, "frame_seconds", 0.01))
        variant_windows: dict[str, list[dict[str, Any]]] = {"A0_raw": windows}
        for spec in decode_specs:
            variant_windows[spec["name"]] = decode_windows[spec["name"]]
        for spec in ab_specs:
            if spec["kind"] == "raw_span":
                variant_windows[spec["name"]] = _transform_windows(
                    windows, mode=str(spec["span_competition_mode"]), oracle=False, frame_seconds=frame_seconds
                )
            elif spec["kind"] == "raw_oracle":
                variant_windows[spec["name"]] = _transform_windows(
                    windows, mode=str(spec["span_competition_mode"]), oracle=True, frame_seconds=frame_seconds
                )
            elif spec["kind"] == "decode_post_span":
                variant_windows[spec["name"]] = _transform_windows(
                    decode_windows.get("A1_decode_monotonic", []),
                    mode=str(spec["span_competition_mode"]),
                    oracle=False,
                    frame_seconds=frame_seconds,
                )
            elif spec["kind"] == "decode_oracle":
                variant_windows[spec["name"]] = _transform_windows(
                    decode_windows.get("A1_decode_monotonic", []),
                    mode=str(spec["span_competition_mode"]),
                    oracle=True,
                    frame_seconds=frame_seconds,
                )
        full_protocol = (
            args.limit == 0
            and args.windows_per_track == 8
            and not args.window_block_shuffle
            and not args.shuffle_tracks
            and not args.amp
            and args.batch_size == 4
            and args.seed == 42
            and args.split == "val"
        )
        variants_summary = {name: summarize_windows(wins) for name, wins in variant_windows.items()}
        gate = _gate_check(variants_summary.get("A0_raw"), full_protocol=full_protocol)
        gate_failed = bool(gate.get("applicable") and not gate.get("passed"))
        headline = {name: _headline_row(summ) for name, summ in variants_summary.items()}
        report["meta"].update(
            {
                "ab_mode": True,
                "ab_variants": ab_specs,
                "ab_decode_path": (
                    "decoder.decode_alignments(mode='line2word', detect_bg=False, "
                    "emit_syllables=False, audio_duration=None); TokenizedLyrics rebuilt "
                    "per pack row (pack syllables/is_bg/script, word start/end "
                    "None, gold line timing only where line_has_timing); monotonic_decode "
                    "and span_competition_mode per variant spec. No naive whole-window DP."
                ),
                "ab_track_id_source": (
                    "pack-lane segment id inferred from iterator surviving lanes "
                    "(WindowPack iterator exposes no sample/track id); split-half "
                    "calibration therefore splits by track segment in iteration order"
                ),
                "ab_decode_diagnostics": decode_diag,
                "ab_full_baseline_protocol": full_protocol,
                "ab_notes": [
                    "A0_raw (trainer raw predictions) is the gate anchor; A1/A2 deltas are judged within the decode family (A0_decode_legacy -> A1 -> A2). Raw-vs-decode deltas conflate DP blend/snap/repair and line-window constraints.",
                    "Decode span competition is decode-internal (within-line, per stream, blended conf, min_duration=frame_seconds, legacy push safety clamp). Supplementary raw-span rows apply the same prediction-only helper to extracted timed raw spans per window.",
                    "ORACLE rows require gold spans by construction (apply_oracle_gold_disjoint_span_competition with oracle_gold_disjoint_only=True): gold leakage upper-bound diagnostics, NON-DEPLOYABLE, strictly separated from deployable rows.",
                    "All variants score the identical timed-word set defined by the A0_raw validity filter; decode errors are counted in ab_decode_diagnostics and surface as n_words mismatches, never silently replaced with raw spans.",
                    "Split-half MAE calibration and transition tables come from eval_metrics.summarize_windows with tokenized word texts and lane-segment track_id forwarded per window.",
                ],
            }
        )
        report["gate"] = gate
        report["variants"] = variants_summary
        report["headline"] = headline
        report["verdict"] = _verdict_lines(headline, gate)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    if args.ab:
        md_path = args.ab_md_output
        if md_path is None:
            md_path = args.output.with_suffix(".md")
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(_render_ab_markdown(report), encoding="utf-8")
        print(f"wrote {md_path}")
    if args.diagnose_position:
        pos_md = args.position_md_output or args.output.with_suffix(".md")
        pos_md.parent.mkdir(parents=True, exist_ok=True)
        pos_md.write_text(_render_position_markdown(report), encoding="utf-8")
        print(f"wrote {pos_md}")
        for line in report["position_diagnostic"].get("verdict", []):
            print(f"  position: {line}")
    if args.diagnose_counterfactuals:
        cf_out = args.counterfactual_output
        cf_out.parent.mkdir(parents=True, exist_ok=True)
        cf_payload = {"meta": report["meta"], "counterfactual_diagnostic": report["counterfactual_diagnostic"]}
        cf_out.write_text(json.dumps(cf_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {cf_out}")
        cf_md = args.counterfactual_md_output or cf_out.with_suffix(".md")
        cf_md.parent.mkdir(parents=True, exist_ok=True)
        cf_md.write_text(_render_counterfactual_markdown(report), encoding="utf-8")
        print(f"wrote {cf_md}")
        for line in report["counterfactual_diagnostic"].get("verdict", []):
            print(f"  counterfactual: {line}")
    if lead_backing_path is not None and "lead_backing_diagnostic" in report:
        lead_backing_path.parent.mkdir(parents=True, exist_ok=True)
        lb_payload = {"meta": report["meta"], "lead_backing_diagnostic": report["lead_backing_diagnostic"]}
        lead_backing_path.write_text(json.dumps(lb_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {lead_backing_path}")
        lb_md = lead_backing_path.with_suffix(".md")
        lb_md.write_text(_render_lead_backing_markdown(report), encoding="utf-8")
        print(f"wrote {lb_md}")
    print(
        f"checkpoint={args.checkpoint} epoch={report['meta']['checkpoint_epoch']} "
        f"step={report['meta']['checkpoint_step']} params={n_params} device={device} "
        f"windows={n_windows} batches={n_batches} tracks~{tracks_started} runtime={runtime_s:.1f}s"
    )
    if args.ab:
        _print_ab_summary(report)
    else:
        _print_summary(report)
    if gate_failed and args.ab_gate_strict:
        raise SystemExit(
            "AB GATE FAILED: A0_raw does not reproduce the fixed baseline; "
            "reports written but deltas must not be trusted (see gate/verdict)."
        )


if __name__ == "__main__":
    main()
