"""Pure-numpy alignment metrics for the eval harness (no torch, no I/O).

Input contract: a list of per-window dicts of equal-length 1-D arrays

    gold_start, gold_end, pred_start, pred_end   seconds, window-local times
    conf                                          predicted word confidence in [0, 1]
    is_bg                                       gold backing-vocal flag (stream split)
    repeated                                    gold token repeats inside this window

Optional per-window inputs (extensions; existing callers need not supply them):

    word_texts                                    [n_words] word strings (orthographic
                                                  boundary-class typing for transitions)
    track_id / track_key / track                  scalar track identifier for the window,
                                                  or ``track_ids`` per-word identifiers

Words with non-finite times or ``gold_end <= gold_start`` are dropped.
All error statistics are reported in milliseconds. Percentiles use the
NumPy default (linear interpolation).

Definitions (kept identical across raw and monotonic-DP predictions):

* word error per word = 0.5 * (|pred_start-gold_start| + |pred_end-gold_end|),
  matching the trainer's ``word_mae_ms`` (core loss metric code).
* start / end error = |pred_start-gold_start| / |pred_end-gold_end| per word.
* duration error = |(pred_end-pred_start) - (gold_end-gold_start)| per word.
* center error = |0.5*(pred_start+pred_end) - 0.5*(gold_start+gold_end)|.
* word IoU = intersection / union of the gold and predicted spans.
* legato boundary: a start (end) boundary whose gold gap to the previous
  (next) same-stream word is < 50 ms.
* order errors: adjacent same-stream word pairs (in stored order) whose
  predicted spans start/end out of order, or overlap where gold is disjoint.
* transition-conditional MAE: for an adjacent gold pair, the pooled errors
  of the two junction boundaries (previous word end, next word start).
  Categories are defined with named thresholds in ``summarize_windows``
  (pause gap, legato gap, orthographic boundary classes, lead/backing overlap).
* split-half MAE calibration: a monotone (non-increasing in confidence)
  binned MAE-by-confidence map fit on track-parity-0 tracks and evaluated
  on track-parity-1 tracks; see ``split_half_mae_calibration``.
* position-binned MAE/bias: per-bin start/end/center/duration MAE and
  signed start/end bias keyed on GOLD word position inside the window
  (start time, center, distance to nearest window edge, hop phase);
  see ``compute_position_binned_metrics``. Purely additive: it does not
  change ``summarize_windows`` output.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

LEGATO_GAP_S = 0.05
PAUSE_GAP_S = 0.30
SHORT_WORD_S = 0.30
CALIBRATION_BINS = 10

# Position-binned diagnostics (compute_position_binned_metrics). Defaults
# match the eval harness protocol: 12.8 s windows with a 50% hop (6.4 s).
DEFAULT_WINDOW_DURATION_S = 12.8
DEFAULT_HOP_DURATION_S = 6.4
POSITION_BIN_WIDTH_S = 1.0
EDGE_BIN_EDGES_S = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0)

# Transition category keys (also used as top-level report keys).
TRANSITION_VOWEL_TO_CONSONANT = "vowel_to_consonant"
TRANSITION_CONSONANT_TO_VOWEL = "consonant_to_vowel"
TRANSITION_WORD_TO_PAUSE = "word_to_pause"
TRANSITION_LEGATO = "legato"
TRANSITION_LEAD_BACKING_OVERLAP = "lead_backing_overlap"
TRANSITION_CATEGORIES = (
    TRANSITION_VOWEL_TO_CONSONANT,
    TRANSITION_CONSONANT_TO_VOWEL,
    TRANSITION_WORD_TO_PAUSE,
    TRANSITION_LEGATO,
    TRANSITION_LEAD_BACKING_OVERLAP,
)

# Orthographic boundary classes for transition typing: a word's first/last
# alphabetic character classified as vowel / consonant / unknown from the
# word text itself. Vowel letters cover Latin + Cyrillic inventories.
_VOWEL_LETTERS: frozenset[str] = frozenset(
    "aeiouyáàâãäåąéèêëęěíìîïıóòôõöøúùûüů"
    "аеєиіїоуюяэыёАЕЄИІЇОУЮЯЭЫЁAEIOUYÁÀÂÃÄÅĄÉÈÊËĘĚÍÌÎÏIÓÒÔÕÖØÚÙÛÜŮ"
)


def classify_letter(ch: str) -> str:
    """Class of one character: ``"vowel"`` / ``"consonant"`` / ``"unknown"``.

    Vowel = letter in ``_VOWEL_LETTERS``. Consonant = any other alphabetic
    character. Unknown = non-alphabetic (digits, punctuation, symbols,
    whitespace) or empty input.
    """
    if not ch:
        return "unknown"
    c = str(ch)[0]
    if c in _VOWEL_LETTERS:
        return "vowel"
    return "consonant" if c.isalpha() else "unknown"


def word_boundary_letter_classes(text: Any) -> tuple[str, str]:
    """(first, last) alphabetic character classes for one word's text.

    Scans inward from both ends, skipping non-alphabetic characters
    (leading/trailing punctuation, digits). Returns
    ``("unknown", "unknown")`` when the text has no alphabetic character.
    """
    t = "" if text is None else str(text)
    first = "unknown"
    last = "unknown"
    for ch in t:
        if ch.isalpha():
            first = classify_letter(ch)
            break
    for ch in reversed(t):
        if ch.isalpha():
            last = classify_letter(ch)
            break
    return (first, last)


def track_split_parity(track_id: Any) -> int:
    """Deterministic split-half parity (0 or 1) for a track identifier.

    Integer ids (and integer strings) split by ``id % 2``. Any other id
    splits by ``int.from_bytes(sha256(str(id).encode())[:8], "little") % 2``
    -- stable across runs/platforms (never Python's salted ``hash()``).
    """
    if isinstance(track_id, bool):
        text = str(track_id)
    elif isinstance(track_id, (int, np.integer)):
        return int(track_id) % 2
    else:
        text = str(track_id).strip()
        if text.lstrip("-").isdigit():
            return int(text) % 2
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % 2


def per_word_boundary_errors_ms(
    gold_start: Any,
    gold_end: Any,
    pred_start: Any,
    pred_end: Any,
) -> dict[str, np.ndarray]:
    """Per-word error arrays (ms), sliceable by any per-word mask.

    Keys: ``start_ms``, ``end_ms``, ``duration_ms``, ``center_ms``,
    ``word_ms`` (= 0.5*(start+end), the trainer word error). Inputs are
    ravelled and must have equal length; no validity filtering is done
    here (``summarize_windows`` drops invalid words before pooling).
    """
    gs = np.asarray(gold_start, dtype=np.float64).ravel()
    ge = np.asarray(gold_end, dtype=np.float64).ravel()
    ps = np.asarray(pred_start, dtype=np.float64).ravel()
    pe = np.asarray(pred_end, dtype=np.float64).ravel()
    if not (gs.shape == ge.shape == ps.shape == pe.shape):
        raise ValueError("gold/pred start/end arrays must have equal length")
    start_ms = np.abs(ps - gs) * 1000.0
    end_ms = np.abs(pe - ge) * 1000.0
    return {
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": np.abs((pe - ps) - (ge - gs)) * 1000.0,
        "center_ms": np.abs(0.5 * (pe + ps) - 0.5 * (ge + gs)) * 1000.0,
        "word_ms": 0.5 * (start_ms + end_ms),
    }


def _r(value: float) -> float:
    return round(float(value), 4)


def _stats(errors_ms: np.ndarray) -> dict[str, Any]:
    """MAE / median (P50) / P90 / %-within for an array of absolute errors (ms)."""
    n = int(errors_ms.size)
    if n == 0:
        return {
            "n": 0,
            "mae_ms": None,
            "median_ms": None,
            "p90_ms": None,
            "within_30ms": None,
            "within_50ms": None,
            "within_100ms": None,
        }
    return {
        "n": n,
        "mae_ms": _r(np.mean(errors_ms)),
        "median_ms": _r(np.percentile(errors_ms, 50)),
        "p90_ms": _r(np.percentile(errors_ms, 90)),
        "within_30ms": _r(float(np.mean(errors_ms <= 30.0))),
        "within_50ms": _r(float(np.mean(errors_ms <= 50.0))),
        "within_100ms": _r(float(np.mean(errors_ms <= 100.0))),
    }


def _mean_or_none(values: np.ndarray) -> float | None:
    return _r(np.mean(values)) if values.size else None


def _conf_bin_idx(conf: np.ndarray, calibration_bins: int) -> np.ndarray:
    clipped = np.clip(conf, 0.0, 1.0)
    return np.minimum((clipped * calibration_bins).astype(np.int64), calibration_bins - 1)


def binned_mae_calibration(
    conf: Any,
    word_err_ms: Any,
    *,
    calibration_bins: int = CALIBRATION_BINS,
) -> list[dict[str, Any]]:
    """Empirical MAE by equal-width confidence bin (MAE calibration table).

    Separate from IoU calibration: each bin reports the empirical word
    MAE (ms) of the words whose predicted confidence falls in the bin.
    Non-finite conf/error pairs are excluded.
    """
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be >= 1")
    conf_arr = np.asarray(conf, dtype=np.float64).ravel()
    err_arr = np.asarray(word_err_ms, dtype=np.float64).ravel()
    if conf_arr.shape != err_arr.shape:
        raise ValueError("conf and word_err_ms must have equal length")
    ok = np.isfinite(conf_arr) & np.isfinite(err_arr)
    bin_idx = _conf_bin_idx(conf_arr, calibration_bins)
    edges = np.linspace(0.0, 1.0, calibration_bins + 1)
    table: list[dict[str, Any]] = []
    for b in range(calibration_bins):
        sel = ok & (bin_idx == b)
        nb = int(sel.sum())
        table.append(
            {
                "bin_lo": _r(edges[b]),
                "bin_hi": _r(edges[b + 1]),
                "n": nb,
                "mean_conf": _r(np.mean(conf_arr[sel])) if nb else None,
                "empirical_mae_ms": _r(np.mean(err_arr[sel])) if nb else None,
                "median_ms": _r(np.percentile(err_arr[sel], 50)) if nb else None,
            }
        )
    return table


def _isotonic_nonincreasing(values: list[float], weights: list[float]) -> list[float]:
    """Weighted pool-adjacent-violators fit of a non-increasing sequence."""
    blocks: list[list[float]] = []  # [weighted_value, total_weight, count]
    for value, weight in zip(values, weights, strict=True):
        blocks.append([float(value), float(weight), 1.0])
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            last = blocks.pop()
            prev = blocks.pop()
            total_w = prev[1] + last[1]
            pooled = (prev[0] * prev[1] + last[0] * last[1]) / total_w
            blocks.append([pooled, total_w, prev[2] + last[2]])
    out: list[float] = []
    for value, _weight, count in blocks:
        out.extend([value] * int(count))
    return out


def split_half_mae_calibration(
    conf: Any,
    word_err_ms: Any,
    track_ids: Any,
    *,
    calibration_bins: int = CALIBRATION_BINS,
) -> dict[str, Any]:
    """Split-half validated MAE-by-confidence calibration (eval-side only).

    Tracks split by :func:`track_split_parity`: parity 0 = fit half,
    parity 1 = eval half. On the fit half, equal-width confidence bins
    give an empirical MAE per bin; a weighted isotonic (PAVA) fit then
    enforces MAE non-increasing in confidence. Bins empty on the fit
    half are filled by linear interpolation in bin index between the
    nearest fitted bins (edge bins take the nearest fitted value).
    The eval half is scored without refitting: per bin,
    ``predicted_mae_ms`` (from the fit map) vs the eval-half empirical
    bin MAE. ``mean_abs_binned_calibration_error_ms`` is the
    eval-count-weighted mean of |predicted - empirical| over bins with
    eval words; ``per_word_mean_abs_calibration_error_ms`` is the mean
    |predicted(word) - actual(word)| over eval words. Both are reported
    honestly alongside signed/overall means -- a flat plateau will show
    up as a large per-word error even when binned means agree.
    """
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be >= 1")
    conf_arr = np.asarray(conf, dtype=np.float64).ravel()
    err_arr = np.asarray(word_err_ms, dtype=np.float64).ravel()
    ids_arr = np.asarray(track_ids, dtype=object).ravel()
    if not (conf_arr.shape == err_arr.shape == ids_arr.shape):
        raise ValueError("conf, word_err_ms and track_ids must have equal length")
    ok = np.isfinite(conf_arr) & np.isfinite(err_arr)
    conf_arr, err_arr, ids_arr = conf_arr[ok], err_arr[ok], ids_arr[ok]
    parity = np.array([track_split_parity(t) for t in ids_arr.tolist()], dtype=np.int64)
    fit_mask = parity == 0
    eval_mask = parity == 1
    bin_idx = _conf_bin_idx(conf_arr, calibration_bins)
    edges = np.linspace(0.0, 1.0, calibration_bins + 1)

    fit_raw: list[float | None] = []
    fit_weights: list[float] = []
    for b in range(calibration_bins):
        sel = fit_mask & (bin_idx == b)
        fit_raw.append(float(np.mean(err_arr[sel])) if sel.any() else None)
        fit_weights.append(float(sel.sum()))
    nonempty = [b for b in range(calibration_bins) if fit_raw[b] is not None]
    fit_iso_nonempty = (
        _isotonic_nonincreasing(
            [float(fit_raw[b]) for b in nonempty],  # type: ignore[arg-type]
            [fit_weights[b] for b in nonempty],
        )
        if nonempty
        else []
    )
    fit_iso: list[float | None] = [None] * calibration_bins
    for b, value in zip(nonempty, fit_iso_nonempty, strict=True):
        fit_iso[b] = value
    # Prediction map per bin: isotonic value, interpolated if the fit bin
    # was empty, None only when the fit half has no words at all.
    predicted_by_bin: list[float | None] = []
    for b in range(calibration_bins):
        if fit_iso[b] is not None:
            predicted_by_bin.append(fit_iso[b])
            continue
        left = max((j for j in nonempty if j < b), default=None)
        right = min((j for j in nonempty if j > b), default=None)
        if left is not None and right is not None:
            frac = (b - left) / (right - left)
            predicted_by_bin.append(float(fit_iso[left]) + frac * (float(fit_iso[right]) - float(fit_iso[left])))  # type: ignore[arg-type]
        elif left is not None:
            predicted_by_bin.append(fit_iso[left])
        elif right is not None:
            predicted_by_bin.append(fit_iso[right])
        else:
            predicted_by_bin.append(None)

    def _n_tracks(mask: np.ndarray) -> int:
        try:
            return len({t for t in ids_arr[mask].tolist()})
        except TypeError:
            return int(mask.sum())

    bins_table: list[dict[str, Any]] = []
    eval_pred_words: list[float] = []
    eval_act_words: list[float] = []
    weighted_abs_sum = 0.0
    weighted_n = 0
    for b in range(calibration_bins):
        fit_sel = fit_mask & (bin_idx == b)
        eval_sel = eval_mask & (bin_idx == b)
        n_eval = int(eval_sel.sum())
        eval_emp = float(np.mean(err_arr[eval_sel])) if n_eval else None
        pred_b = predicted_by_bin[b]
        abs_err = (
            abs(float(pred_b) - eval_emp)
            if (pred_b is not None and eval_emp is not None)
            else None
        )
        if abs_err is not None:
            weighted_abs_sum += abs_err * n_eval
            weighted_n += n_eval
        if pred_b is not None and n_eval:
            eval_pred_words.extend([float(pred_b)] * n_eval)
            eval_act_words.extend(err_arr[eval_sel].tolist())
        bins_table.append(
            {
                "bin_lo": _r(edges[b]),
                "bin_hi": _r(edges[b + 1]),
                "n_fit": int(fit_sel.sum()),
                "fit_empirical_mae_ms": _r(fit_raw[b]) if fit_raw[b] is not None else None,
                "fit_isotonic_mae_ms": _r(fit_iso[b]) if fit_iso[b] is not None else None,
                "n_eval": n_eval,
                "eval_empirical_mae_ms": _r(eval_emp) if eval_emp is not None else None,
                "predicted_mae_ms": _r(pred_b) if pred_b is not None else None,
                "abs_binned_error_ms": _r(abs_err) if abs_err is not None else None,
            }
        )

    eval_pred_arr = np.asarray(eval_pred_words, dtype=np.float64)
    eval_act_arr = np.asarray(eval_act_words, dtype=np.float64)
    overall_pred = float(np.mean(eval_pred_arr)) if eval_pred_arr.size else None
    overall_act = float(np.mean(err_arr[eval_mask])) if eval_mask.any() else None
    return {
        "split_rule": (
            "fit=track parity 0, eval=track parity 1; parity = int id % 2 "
            "(integer strings likewise), else sha256(str(id))[:8] little-endian % 2"
        ),
        "monotonicity": "fit bin MAEs forced non-increasing in confidence (weighted PAVA isotonic)",
        "calibration_bins": int(calibration_bins),
        "fit_n_words": int(fit_mask.sum()),
        "eval_n_words": int(eval_mask.sum()),
        "fit_n_tracks": _n_tracks(fit_mask),
        "eval_n_tracks": _n_tracks(eval_mask),
        "bins": bins_table,
        "eval_overall_empirical_mae_ms": _r(overall_act) if overall_act is not None else None,
        "eval_overall_predicted_mae_ms": _r(overall_pred) if overall_pred is not None else None,
        "eval_overall_signed_error_ms": (
            _r(overall_pred - overall_act)
            if (overall_pred is not None and overall_act is not None)
            else None
        ),
        "mean_abs_binned_calibration_error_ms": (
            _r(weighted_abs_sum / weighted_n) if weighted_n else None
        ),
        "per_word_mean_abs_calibration_error_ms": (
            _r(float(np.mean(np.abs(eval_pred_arr - eval_act_arr))))
            if eval_pred_arr.size
            else None
        ),
    }


def _validate_position_edges(edges: Any, name: str) -> np.ndarray:
    arr = np.asarray(edges, dtype=np.float64).ravel()
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be >= 2 finite edges")
    if not np.all(np.diff(arr) > 0):
        raise ValueError(f"{name} must be strictly increasing")
    return arr


def _default_position_edges(
    duration_s: float, width_s: float = POSITION_BIN_WIDTH_S
) -> np.ndarray:
    """[0, width, 2*width, ..., duration] edges.

    A trailing partial bin narrower than ``width_s`` is merged into the
    previous bin: at 12.8 s with 1 s width the last bin is 11-12.8 s
    (not 12-12.8 s), matching the specified binning.
    """
    inner = np.arange(0.0, duration_s, width_s)
    if inner.size >= 2 and inner[-1] > duration_s - width_s:
        inner = inner[:-1]
    return np.concatenate([inner, [duration_s]])


def _default_edge_edges(duration_s: float) -> np.ndarray:
    """Edge-distance edges: fine near the window edge, capped at duration/2."""
    half = duration_s / 2.0
    inner = [e for e in EDGE_BIN_EDGES_S if e < half]
    return np.asarray(inner + [half], dtype=np.float64)


def _position_bin_table(
    values_s: np.ndarray,
    edges_s: np.ndarray,
    *,
    start_ms: np.ndarray,
    end_ms: np.ndarray,
    duration_ms: np.ndarray,
    center_ms: np.ndarray,
    start_bias_ms: np.ndarray,
    end_bias_ms: np.ndarray,
) -> dict[str, Any]:
    """Per-bin MAE/bias table for one position variable (seconds).

    Bins are [lo, hi) except the last bin, which also includes its hi
    edge. Values outside [edges[0], edges[-1]] fall in no bin and are
    counted in ``n_out_of_range``.
    """
    n_bins = int(edges_s.size - 1)
    raw_idx = np.searchsorted(edges_s, values_s, side="right") - 1
    in_range = (
        np.isfinite(values_s)
        & (values_s >= edges_s[0])
        & (values_s <= edges_s[-1])
    )
    bin_idx = np.clip(raw_idx, 0, n_bins - 1)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        sel = in_range & (bin_idx == b)
        nb = int(sel.sum())
        bins.append(
            {
                "bin_lo_s": _r(edges_s[b]),
                "bin_hi_s": _r(edges_s[b + 1]),
                "n": nb,
                "start_mae_ms": _mean_or_none(start_ms[sel]),
                "end_mae_ms": _mean_or_none(end_ms[sel]),
                "center_mae_ms": _mean_or_none(center_ms[sel]),
                "duration_mae_ms": _mean_or_none(duration_ms[sel]),
                "start_bias_ms": _mean_or_none(start_bias_ms[sel]),
                "end_bias_ms": _mean_or_none(end_bias_ms[sel]),
            }
        )
    return {
        "bin_edges_s": [_r(e) for e in edges_s.tolist()],
        "bins": bins,
        "n_out_of_range": int((~in_range).sum()),
    }


def compute_position_binned_metrics(
    windows: Any = None,
    *,
    gold_start: Any = None,
    gold_end: Any = None,
    pred_start: Any = None,
    pred_end: Any = None,
    window_start_s: Any = None,
    window_duration_s: Any = DEFAULT_WINDOW_DURATION_S,
    hop_duration_s: float | None = DEFAULT_HOP_DURATION_S,
    start_bin_edges_s: Any = None,
    center_bin_edges_s: Any = None,
    edge_bin_edges_s: Any = None,
    hop_bin_edges_s: Any = None,
) -> dict[str, Any]:
    """Position-binned MAE/bias keyed on GOLD position inside the window.

    Diagnostic for window-position dependence (edge degradation,
    center-vs-edge effects, drift across the window). The same function
    applies unchanged to raw predictions or to any decode variant
    (e.g. legacy decode): binning uses GOLD times only, so the bins are
    identical across prediction sets and only the per-bin errors move.

    Input (choose exactly one form):

    * ``windows``: list of per-window dicts in the ``summarize_windows``
      contract (``gold_start/gold_end/pred_start/pred_end`` equal-length
      1-D arrays, window-local seconds). Optional per-window keys:
      ``window_start_s`` (aliases ``window_offset_s``, ``window_start``;
      scalar or per-word array) and ``window_duration_s`` (scalar or
      per-word array) override the defaults for that window's words.
    * pooled arrays: ``gold_start``, ``gold_end``, ``pred_start``,
      ``pred_end`` (equal length) plus optional ``window_start_s``
      (scalar or per-word) and ``window_duration_s`` (scalar or
      per-word).

    Words with non-finite times or ``gold_end <= gold_start`` are
    dropped (counted in ``n_invalid_dropped``), exactly as in
    ``summarize_windows``.

    Sections (all per-bin: ``n``, start/end/center/duration MAE in ms,
    signed start/end bias = mean(pred-gold) in ms; empty bins report
    ``n=0`` and ``None`` metrics):

    * ``start_time``: gold_start in ``start_bin_edges_s``; default
      1 s bins over [0, window_duration_s] (12 bins at 12.8 s: the last
      bin is 11-12.8 s, the trailing partial second merged).
    * ``center_position``: gold center 0.5*(start+end), same default
      binning.
    * ``edge_distance``: distance from the gold span to the nearest
      window edge, ``min(gold_start, window_duration - gold_end)``
      clipped at 0; default edges 0, 0.25, 0.5, 1, 2, 3, 4, W/2 s.
    * ``hop_phase``: position within the hop cycle. Derivability: the
      per-window records in the existing harness carry NO window-start
      offset, so an absolute-time phase is NOT derivable from them.
      When a window start is supplied for every word, phase is
      ``(window_start_s + gold_start) % hop_duration_s`` (basis
      ``"absolute"``). When no window start is supplied, phase is
      ``gold_start % hop_duration_s`` (basis ``"window_local"``) --
      this equals the absolute phase only under the assumption that
      windows start on the hop grid (window starts are multiples of
      the hop), which the caller must verify; it is labelled, never
      silently substituted. If only some words have a supplied start,
      supplied offsets are used where present and 0 elsewhere (basis
      ``"partial_window_start"``). ``hop_duration_s=None`` disables
      the section (``available=False``, empty bins).

    Bins are [lo, hi) except the last bin, which includes its hi edge.
    Positions outside the edge range fall in no bin
    (``n_out_of_range`` per section).
    """
    arrays_given = any(
        a is not None for a in (gold_start, gold_end, pred_start, pred_end)
    )
    if windows is not None and arrays_given:
        raise ValueError("pass either windows or pooled arrays, not both")

    gs_parts: list[np.ndarray] = []
    ge_parts: list[np.ndarray] = []
    ps_parts: list[np.ndarray] = []
    pe_parts: list[np.ndarray] = []
    dur_parts: list[np.ndarray] = []
    offset_parts: list[np.ndarray] = []
    offset_known_parts: list[np.ndarray] = []
    n_invalid_dropped = 0

    def _append_window(
        w_gs: Any,
        w_ge: Any,
        w_ps: Any,
        w_pe: Any,
        w_offset: Any,
        w_duration: Any,
    ) -> None:
        nonlocal n_invalid_dropped
        gs_w = np.asarray(w_gs, dtype=np.float64).ravel()
        ge_w = np.asarray(w_ge, dtype=np.float64).ravel()
        ps_w = np.asarray(w_ps, dtype=np.float64).ravel()
        pe_w = np.asarray(w_pe, dtype=np.float64).ravel()
        if not (gs_w.shape == ge_w.shape == ps_w.shape == pe_w.shape):
            raise ValueError("gold/pred start/end arrays must have equal length")
        ok = (
            np.isfinite(gs_w)
            & np.isfinite(ge_w)
            & np.isfinite(ps_w)
            & np.isfinite(pe_w)
            & (ge_w > gs_w)
        )
        n_invalid_dropped += int((~ok).sum())

        def _per_word(value: Any, default: float) -> tuple[np.ndarray, bool]:
            if value is None:
                return np.full(gs_w.shape, float(default)), False
            arr = np.asarray(value, dtype=np.float64).ravel()
            if arr.size == 1:
                return np.full(gs_w.shape, float(arr[0])), True
            if arr.shape == gs_w.shape:
                return arr.astype(np.float64), True
            raise ValueError("per-window scalar/array length mismatch")

        offset_w, offset_given = _per_word(w_offset, 0.0)
        duration_w, _dur_given = _per_word(w_duration, np.nan)
        if not np.all(np.isfinite(duration_w[ok]) & (duration_w[ok] > 0)):
            # NaN here means "use the global default" (no per-window value).
            if np.isnan(duration_w).any():
                duration_w = np.where(
                    np.isnan(duration_w),
                    float(np.asarray(window_duration_s, dtype=np.float64).ravel()[0])
                    if np.asarray(window_duration_s).size == 1
                    else np.nan,
                    duration_w,
                )
            if not np.all(np.isfinite(duration_w[ok]) & (duration_w[ok] > 0)):
                raise ValueError("window durations must be finite and > 0")
        gs_parts.append(gs_w[ok])
        ge_parts.append(ge_w[ok])
        ps_parts.append(ps_w[ok])
        pe_parts.append(pe_w[ok])
        dur_parts.append(duration_w[ok])
        offset_parts.append(offset_w[ok])
        offset_known_parts.append(
            np.full(int(ok.sum()), offset_given, dtype=bool)
        )

    if windows is not None:
        for win in windows:
            w_offset = None
            for key in ("window_start_s", "window_offset_s", "window_start"):
                if win.get(key) is not None:
                    w_offset = win[key]
                    break
            _append_window(
                win["gold_start"],
                win["gold_end"],
                win["pred_start"],
                win["pred_end"],
                w_offset,
                win.get("window_duration_s"),
            )
    else:
        if not all(a is not None for a in (gold_start, gold_end, pred_start, pred_end)):
            raise ValueError(
                "pass windows, or all of gold_start/gold_end/pred_start/pred_end"
            )
        _append_window(
            gold_start, gold_end, pred_start, pred_end,
            window_start_s, window_duration_s,
        )

    if gs_parts:
        gs = np.concatenate(gs_parts)
        ge = np.concatenate(ge_parts)
        ps = np.concatenate(ps_parts)
        pe = np.concatenate(pe_parts)
        durations = np.concatenate(dur_parts)
        offsets = np.concatenate(offset_parts)
        offset_known = np.concatenate(offset_known_parts)
    else:
        gs = ge = ps = pe = durations = offsets = np.empty(0)
        offset_known = np.empty(0, dtype=bool)

    dur_default_arr = np.asarray(window_duration_s, dtype=np.float64).ravel()
    if dur_default_arr.size == 1:
        window_duration_default = float(dur_default_arr[0])
    elif dur_default_arr.size == gs.size:
        window_duration_default = (
            float(np.max(dur_default_arr)) if dur_default_arr.size else 0.0
        )
    else:
        raise ValueError("window_duration_s must be scalar or per-word")
    if not (np.isfinite(window_duration_default) and window_duration_default > 0):
        # Empty-input edge case: fall back to the documented default shape.
        window_duration_default = float(DEFAULT_WINDOW_DURATION_S)

    if hop_duration_s is not None and not (
        np.isfinite(hop_duration_s) and hop_duration_s > 0
    ):
        raise ValueError("hop_duration_s must be > 0 or None")

    start_edges = (
        _validate_position_edges(start_bin_edges_s, "start_bin_edges_s")
        if start_bin_edges_s is not None
        else _default_position_edges(window_duration_default)
    )
    center_edges = (
        _validate_position_edges(center_bin_edges_s, "center_bin_edges_s")
        if center_bin_edges_s is not None
        else _default_position_edges(window_duration_default)
    )
    edge_edges = (
        _validate_position_edges(edge_bin_edges_s, "edge_bin_edges_s")
        if edge_bin_edges_s is not None
        else _default_edge_edges(window_duration_default)
    )

    errs = per_word_boundary_errors_ms(gs, ge, ps, pe)
    err_kwargs = dict(
        start_ms=errs["start_ms"],
        end_ms=errs["end_ms"],
        duration_ms=errs["duration_ms"],
        center_ms=errs["center_ms"],
        start_bias_ms=(ps - gs) * 1000.0,
        end_bias_ms=(pe - ge) * 1000.0,
    )
    gold_center = 0.5 * (gs + ge)
    edge_dist = np.clip(np.minimum(gs, durations - ge), 0.0, None)

    sections: dict[str, Any] = {
        "start_time": _position_bin_table(gs, start_edges, **err_kwargs),
        "center_position": _position_bin_table(
            gold_center, center_edges, **err_kwargs
        ),
        "edge_distance": _position_bin_table(edge_dist, edge_edges, **err_kwargs),
    }

    if hop_duration_s is None:
        sections["hop_phase"] = {
            "available": False,
            "reason": "hop_duration_s=None: hop phase not computed",
            "basis": None,
            "bin_edges_s": [],
            "bins": [],
            "n_out_of_range": 0,
        }
    else:
        hop_edges = (
            _validate_position_edges(hop_bin_edges_s, "hop_bin_edges_s")
            if hop_bin_edges_s is not None
            else _default_position_edges(float(hop_duration_s))
        )
        if gs.size and bool(np.all(offset_known)):
            phase = (offsets + gs) % float(hop_duration_s)
            basis = "absolute: (window_start_s + gold_start) % hop_duration_s"
        elif gs.size and bool(np.any(offset_known)):
            phase = (offsets + gs) % float(hop_duration_s)
            basis = (
                "partial_window_start: supplied window starts used where "
                "present, 0 offset elsewhere"
            )
        else:
            phase = gs % float(hop_duration_s)
            basis = (
                "window_local: gold_start % hop_duration_s (no window-start "
                "metadata supplied; equals the absolute phase only if "
                "windows start on the hop grid)"
            )
        hop_table = _position_bin_table(phase, hop_edges, **err_kwargs)
        hop_table["available"] = True
        hop_table["basis"] = basis
        hop_table["n_from_window_start"] = int(offset_known.sum())
        sections["hop_phase"] = hop_table

    return {
        "n_words": int(gs.size),
        "n_invalid_dropped": int(n_invalid_dropped),
        "window_duration_s": _r(window_duration_default),
        "hop_duration_s": (
            _r(float(hop_duration_s)) if hop_duration_s is not None else None
        ),
        **sections,
        "definitions": {
            "binning_key": "GOLD word position only (identical bins for raw and any decode variant)",
            "bins": "[lo, hi) except the last bin, which includes its hi edge; outside positions counted in n_out_of_range",
            "start_time": "gold_start, window-local seconds",
            "center_position": "0.5*(gold_start+gold_end), window-local seconds",
            "edge_distance": "min(gold_start, window_duration-gold_end) clipped at 0, seconds",
            "hop_phase": "see hop_phase.basis; absolute phase requires per-window window-start metadata, which existing harness records do not carry",
            "mae": "mean absolute error per bin, ms",
            "bias": "signed bias = mean(pred-gold) per bin, ms (positive = prediction late)",
        },
    }


def _slice_summary(
    word_mask: np.ndarray,
    start_mask: np.ndarray,
    end_mask: np.ndarray,
    err_s_ms: np.ndarray,
    err_e_ms: np.ndarray,
    word_err_ms: np.ndarray,
    dur_err_ms: np.ndarray,
    center_err_ms: np.ndarray,
    iou: np.ndarray,
) -> dict[str, Any]:
    boundary_err = np.concatenate([err_s_ms[start_mask], err_e_ms[end_mask]])
    return {
        "n_words": int(word_mask.sum()),
        "n_boundaries": int(boundary_err.size),
        "word": _stats(word_err_ms[word_mask]),
        "boundary": _stats(boundary_err),
        "start": _stats(err_s_ms[start_mask]),
        "end": _stats(err_e_ms[end_mask]),
        "duration": _stats(dur_err_ms[word_mask]),
        "center": _stats(center_err_ms[word_mask]),
        "mean_iou": _mean_or_none(iou[word_mask]),
    }


def _order_counts_for_window(
    gold_s: np.ndarray,
    gold_e: np.ndarray,
    pred_s: np.ndarray,
    pred_e: np.ndarray,
    is_bg: np.ndarray,
    counts: dict[str, int],
) -> None:
    for stream_bg in (False, True):
        idx = np.flatnonzero(is_bg == stream_bg)
        for a, b in zip(idx[:-1], idx[1:], strict=False):
            counts["adjacent_pairs_same_stream"] += 1
            if pred_s[b] < pred_s[a]:
                counts["start_inversions"] += 1
            if pred_e[b] < pred_e[a]:
                counts["end_inversions"] += 1
            pred_overlaps = pred_s[b] < pred_e[a]
            gold_overlaps = gold_s[b] < gold_e[a]
            if pred_overlaps:
                counts["pred_span_overlaps"] += 1
                if not gold_overlaps:
                    counts["pred_overlap_where_gold_disjoint"] += 1
            if gold_overlaps:
                counts["gold_span_overlaps"] += 1


def _transition_summary(
    accum: dict[str, dict[str, list[float]]],
) -> dict[str, Any]:
    """Per-category junction-boundary MAE from accumulated pair errors."""
    out: dict[str, Any] = {}
    for cat in TRANSITION_CATEGORIES:
        prev_end = np.asarray(accum[cat]["prev_end"], dtype=np.float64)
        next_start = np.asarray(accum[cat]["next_start"], dtype=np.float64)
        boundary = np.concatenate([prev_end, next_start])
        out[cat] = {
            "n_pairs": int(prev_end.size),
            "n_boundaries": int(boundary.size),
            "boundary": _stats(boundary),
            "prev_end_mae_ms": _mean_or_none(prev_end),
            "next_start_mae_ms": _mean_or_none(next_start),
        }
    return out


def summarize_windows(
    windows: list[dict[str, Any]],
    *,
    legato_gap_s: float = LEGATO_GAP_S,
    pause_gap_s: float = PAUSE_GAP_S,
    short_word_s: float = SHORT_WORD_S,
    calibration_bins: int = CALIBRATION_BINS,
) -> dict[str, Any]:
    """Pool per-window word records and compute headline + slice metrics.

    Additive extension keys: ``boundary_decomposition`` (pooled
    start/end/duration/center stats; every slice also carries
    ``duration``/``center``), ``transitions`` (conditional junction
    MAE by gold transition type, exact thresholds in ``definitions``),
    and ``mae_calibration_split_half``. Existing keys/values are
    unchanged when the new optional inputs are absent.
    """
    gs_l: list[np.ndarray] = []
    ge_l: list[np.ndarray] = []
    ps_l: list[np.ndarray] = []
    pe_l: list[np.ndarray] = []
    conf_l: list[np.ndarray] = []
    bg_l: list[np.ndarray] = []
    rep_l: list[np.ndarray] = []
    legato_s_l: list[np.ndarray] = []
    legato_e_l: list[np.ndarray] = []
    track_l: list[np.ndarray] = []
    has_track_ids = False
    track_missing_any = False
    transition_accum: dict[str, dict[str, list[float]]] = {
        cat: {"prev_end": [], "next_start": []} for cat in TRANSITION_CATEGORIES
    }
    counts = {
        "adjacent_pairs_same_stream": 0,
        "start_inversions": 0,
        "end_inversions": 0,
        "pred_span_overlaps": 0,
        "pred_overlap_where_gold_disjoint": 0,
        "gold_span_overlaps": 0,
    }

    for win_idx, win in enumerate(windows):
        gs = np.asarray(win["gold_start"], dtype=np.float64).ravel()
        ge = np.asarray(win["gold_end"], dtype=np.float64).ravel()
        ps = np.asarray(win["pred_start"], dtype=np.float64).ravel()
        pe = np.asarray(win["pred_end"], dtype=np.float64).ravel()
        conf = np.asarray(win.get("conf", np.full(gs.shape, np.nan)), dtype=np.float64).ravel()
        is_bg = np.asarray(win.get("is_bg", np.zeros(gs.shape, dtype=bool)), dtype=bool).ravel()
        repeated = np.asarray(
            win.get("repeated", np.zeros(gs.shape, dtype=bool)), dtype=bool
        ).ravel()
        # Optional per-word texts (orthographic boundary classes for the
        # vowel/consonant transition categories) and optional track
        # identity (scalar per window or per-word array).
        word_texts: list[Any] | None = None
        if win.get("word_texts") is not None:
            cand_texts = np.asarray(win["word_texts"], dtype=object).ravel()
            if cand_texts.shape[0] == gs.shape[0]:
                word_texts = cand_texts.tolist()
        track_scalar: Any = None
        for key in ("track_id", "track_key", "track"):
            if win.get(key) is not None:
                track_scalar = win[key]
                has_track_ids = True
                break
        track_arr: np.ndarray | None = None
        if win.get("track_ids") is not None:
            cand = np.asarray(win["track_ids"], dtype=object).ravel()
            if cand.shape == gs.shape:
                track_arr = cand
                has_track_ids = True
        if track_arr is None:
            if track_scalar is None:
                track_missing_any = True
            fill = track_scalar if track_scalar is not None else win_idx
            track_arr = np.full(gs.shape, fill, dtype=object)
        ok = (
            np.isfinite(gs)
            & np.isfinite(ge)
            & np.isfinite(ps)
            & np.isfinite(pe)
            & (ge > gs)
        )
        gs, ge, ps, pe, conf, is_bg, repeated = (
            gs[ok],
            ge[ok],
            ps[ok],
            pe[ok],
            conf[ok],
            is_bg[ok],
            repeated[ok],
        )
        if word_texts is not None:
            word_texts = [t for t, keep in zip(word_texts, ok.tolist(), strict=True) if keep]
        track_arr = track_arr[ok]
        # First/last orthographic letter class per surviving word.
        first_class: list[str] = []
        last_class: list[str] = []
        for wi in range(gs.size):
            if word_texts is None:
                first_class.append("unknown")
                last_class.append("unknown")
            else:
                fc, lc = word_boundary_letter_classes(word_texts[wi])
                first_class.append(fc)
                last_class.append(lc)
        # Transition junction errors (gold-defined categories; errors are
        # prev word end + next word start). Same-stream pairs follow the
        # stored within-stream order, as in _order_counts_for_window.
        err_s_win = np.abs(ps - gs) * 1000.0
        err_e_win = np.abs(pe - ge) * 1000.0

        def _accum(
            cat: str,
            a: int,
            b: int,
            _err_e: np.ndarray = err_e_win,
            _err_s: np.ndarray = err_s_win,
        ) -> None:
            transition_accum[cat]["prev_end"].append(float(_err_e[a]))
            transition_accum[cat]["next_start"].append(float(_err_s[b]))

        for stream_bg in (False, True):
            idx = np.flatnonzero(is_bg == stream_bg)
            for a, b in zip(idx[:-1], idx[1:], strict=False):
                gap = float(gs[b] - ge[a])
                if last_class[int(a)] == "vowel" and first_class[int(b)] == "consonant":
                    _accum(TRANSITION_VOWEL_TO_CONSONANT, int(a), int(b))
                elif last_class[int(a)] == "consonant" and first_class[int(b)] == "vowel":
                    _accum(TRANSITION_CONSONANT_TO_VOWEL, int(a), int(b))
                if gap > pause_gap_s:
                    _accum(TRANSITION_WORD_TO_PAUSE, int(a), int(b))
                if gap < legato_gap_s:
                    _accum(TRANSITION_LEGATO, int(a), int(b))
        # Lead<->backing adjacency: consecutive in gold-start order across
        # streams with strictly positive gold overlap duration.
        gold_order = sorted(range(gs.size), key=lambda i: (gs[i], ge[i], i))
        for a, b in zip(gold_order[:-1], gold_order[1:], strict=False):
            if is_bg[a] == is_bg[b]:
                continue
            overlap = min(ge[a], ge[b]) - max(gs[a], gs[b])
            if overlap > 0:
                _accum(TRANSITION_LEAD_BACKING_OVERLAP, a, b)
        # Legato flags from gold gaps to the adjacent same-stream neighbour.
        legato_s = np.zeros(gs.shape, dtype=bool)
        legato_e = np.zeros(gs.shape, dtype=bool)
        for stream_bg in (False, True):
            idx = np.flatnonzero(is_bg == stream_bg)
            for pos, wi in enumerate(idx):
                if pos > 0 and gs[wi] - ge[idx[pos - 1]] < legato_gap_s:
                    legato_s[wi] = True
                if pos + 1 < idx.size and gs[idx[pos + 1]] - ge[wi] < legato_gap_s:
                    legato_e[wi] = True
        _order_counts_for_window(gs, ge, ps, pe, is_bg, counts)
        gs_l.append(gs)
        ge_l.append(ge)
        ps_l.append(ps)
        pe_l.append(pe)
        conf_l.append(conf)
        bg_l.append(is_bg)
        rep_l.append(repeated)
        legato_s_l.append(legato_s)
        legato_e_l.append(legato_e)
        track_l.append(track_arr)

    track_ids_pooled = np.empty(0, dtype=object)
    if not gs_l:
        gs = ge = ps = pe = conf = np.empty(0)
        is_bg = repeated = legato_s = legato_e = np.empty(0, dtype=bool)
    else:
        gs, ge, ps, pe, conf = (np.concatenate(v) for v in (gs_l, ge_l, ps_l, pe_l, conf_l))
        is_bg, repeated, legato_s, legato_e = (
            np.concatenate(v) for v in (bg_l, rep_l, legato_s_l, legato_e_l)
        )
        track_ids_pooled = np.concatenate(track_l) if track_l else np.empty(0, dtype=object)

    n = int(gs.size)
    if n:
        pooled_err = per_word_boundary_errors_ms(gs, ge, ps, pe)
        err_s_ms = pooled_err["start_ms"]
        err_e_ms = pooled_err["end_ms"]
        dur_err_ms = pooled_err["duration_ms"]
        center_err_ms = pooled_err["center_ms"]
        word_err_ms = pooled_err["word_ms"]
        inter = (np.minimum(pe, ge) - np.maximum(ps, gs)).clip(min=0.0)
        union = (np.maximum(pe, ge) - np.minimum(ps, gs)).clip(min=1e-9)
        iou = inter / union
        dur_s = ge - gs
    else:
        err_s_ms = err_e_ms = dur_err_ms = center_err_ms = word_err_ms = iou = dur_s = (
            np.empty(0)
        )

    all_mask = np.ones(n, dtype=bool)

    def slice_by(word_mask: np.ndarray) -> dict[str, Any]:
        return _slice_summary(
            word_mask,
            word_mask,
            word_mask,
            err_s_ms,
            err_e_ms,
            word_err_ms,
            dur_err_ms,
            center_err_ms,
            iou,
        )

    slices: dict[str, Any] = {
        "all": slice_by(all_mask),
        "short_words_lt_300ms": slice_by(dur_s < short_word_s),
        "duration_lt_200ms": slice_by(dur_s < 0.20),
        "duration_200_to_350ms": slice_by((dur_s >= 0.20) & (dur_s < 0.35)),
        "duration_350_to_600ms": slice_by((dur_s >= 0.35) & (dur_s < 0.60)),
        "duration_ge_600ms": slice_by(dur_s >= 0.60),
        "repeated_words_in_window": slice_by(repeated),
        "lead_words": slice_by(~is_bg),
        "backing_words": slice_by(is_bg),
        "legato_boundaries_lt_50ms_gap": _slice_summary(
            legato_s | legato_e,
            legato_s,
            legato_e,
            err_s_ms,
            err_e_ms,
            word_err_ms,
            dur_err_ms,
            center_err_ms,
            iou,
        ),
    }

    pairs = counts["adjacent_pairs_same_stream"]

    def rate(key: str) -> float | None:
        return _r(counts[key] / pairs) if pairs else None

    order: dict[str, Any] = {
        **counts,
        "start_inversion_rate": rate("start_inversions"),
        "end_inversion_rate": rate("end_inversions"),
        "pred_overlap_where_gold_disjoint_rate": rate("pred_overlap_where_gold_disjoint"),
    }

    # Confidence calibration: fixed equal-width bins over predicted conf.
    calibration: list[dict[str, Any]] = []
    conf_ok = np.isfinite(conf)
    edges = np.linspace(0.0, 1.0, calibration_bins + 1)
    clipped = np.clip(conf, 0.0, 1.0)
    bin_idx = np.minimum((clipped * calibration_bins).astype(np.int64), calibration_bins - 1)
    for b in range(calibration_bins):
        sel = conf_ok & (bin_idx == b)
        nb = int(sel.sum())
        if nb == 0:
            calibration.append(
                {
                    "bin_lo": _r(edges[b]),
                    "bin_hi": _r(edges[b + 1]),
                    "n": 0,
                    "mean_conf": None,
                    "word_mae_ms": None,
                    "empirical_mae_ms": None,
                    "word_median_ms": None,
                    "word_p90_ms": None,
                    "within_50ms": None,
                    "mean_iou": None,
                    "iou_ge_0p4_frac": None,
                }
            )
            continue
        wb = word_err_ms[sel]
        calibration.append(
            {
                "bin_lo": _r(edges[b]),
                "bin_hi": _r(edges[b + 1]),
                "n": nb,
                "mean_conf": _r(np.mean(conf[sel])),
                "word_mae_ms": _r(np.mean(wb)),
                "empirical_mae_ms": _r(np.mean(wb)),
                "word_median_ms": _r(np.percentile(wb, 50)),
                "word_p90_ms": _r(np.percentile(wb, 90)),
                "within_50ms": _r(float(np.mean(wb <= 50.0))),
                "mean_iou": _r(np.mean(iou[sel])),
                "iou_ge_0p4_frac": _r(float(np.mean(iou[sel] >= 0.4))),
            }
        )
    corr: float | None = None
    if int(conf_ok.sum()) > 2 and float(np.std(conf[conf_ok])) > 0 and float(np.std(word_err_ms[conf_ok])) > 0:
        corr = _r(np.corrcoef(conf[conf_ok], word_err_ms[conf_ok])[0, 1])

    transitions = _transition_summary(transition_accum)
    split_half = split_half_mae_calibration(
        conf, word_err_ms, track_ids_pooled, calibration_bins=calibration_bins
    )
    split_half["split_unit"] = (
        "track" if (has_track_ids and not track_missing_any) else "window_index_fallback"
    )
    if split_half["split_unit"] == "window_index_fallback":
        split_half["split_unit_note"] = (
            "track_id missing on at least one window: window index used as "
            "pseudo-track id there, so windows of one real track may straddle "
            "the halves (leaky)"
        )

    return {
        "n_words": n,
        "n_boundaries": 2 * n,
        "signed_bias_ms": {
            "start_mean": _mean_or_none((ps - gs) * 1000.0) if n else None,
            "end_mean": _mean_or_none((pe - ge) * 1000.0) if n else None,
        },
        "slices": slices,
        "boundary_decomposition": {
            "start": _stats(err_s_ms),
            "end": _stats(err_e_ms),
            "duration": _stats(dur_err_ms),
            "center": _stats(center_err_ms),
        },
        "transitions": transitions,
        "order": order,
        "confidence_calibration": calibration,
        "confidence_error_pearson": corr,
        "mae_calibration_split_half": split_half,
        "definitions": {
            "word_error": "0.5*(|start_err|+|end_err|), ms (trainer word_mae definition)",
            "start_error": "|pred_start-gold_start|, ms",
            "end_error": "|pred_end-gold_end|, ms",
            "duration_error": "|(pred_end-pred_start)-(gold_end-gold_start)|, ms",
            "center_error": "|0.5*(pred_start+pred_end)-0.5*(gold_start+gold_end)|, ms",
            "short_word": f"gold duration < {short_word_s} s",
            "legato_boundary": f"gold gap to adjacent same-stream word < {legato_gap_s} s",
            "repeated_word": "decoded word_bytes token occurs >=2 times among timed words in the window",
            "order_pairs": "adjacent words within the same window and same gold stream (lead/backing)",
            "transition_errors": (
                "per adjacent gold pair: pooled junction boundary errors "
                "[prev word end err, next word start err], ms"
            ),
            "vowel_to_consonant": (
                "adjacent same-stream pair (stored order, same window): last "
                "alphabetic letter of prev word text is a vowel and first "
                "alphabetic letter of next word text is a consonant "
                "(orthographic; no word_texts -> unknown, excluded)"
            ),
            "consonant_to_vowel": "adjacent same-stream pair: prev last alphabetic letter consonant -> next first alphabetic letter vowel (orthographic)",
            "word_to_pause": f"adjacent same-stream pair with gold gap (next_start-prev_end) > pause_gap_s ({pause_gap_s} s, strict)",
            "legato_transition": f"adjacent same-stream pair with gold gap < legato_gap_s ({legato_gap_s} s, strict; negative gold overlap also qualifies)",
            "lead_backing_overlap": (
                "consecutive words sorted by (gold_start, gold_end, stored "
                "index) within a window, opposite is_bg streams, gold "
                "overlap duration > 0 s (strict)"
            ),
            "mae_calibration_split_half": (
                "fit on track-parity-0 half (see mae_calibration_split_half.split_rule), "
                "isotonic non-increasing binned MAE-by-confidence map, evaluated on parity-1 half"
            ),
            "percentiles": "numpy linear interpolation",
        },
    }
