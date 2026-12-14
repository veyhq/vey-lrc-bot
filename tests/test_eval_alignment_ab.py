"""Hand-fixture tests for the Experiment A AB harness in scripts/eval_alignment.py.

No checkpoint / window pack access: pure helpers (variant specs, gate,
tokenized-row rebuild, lane track inference, span transforms, decode-span
mapping, headline/markdown rendering) on synthetic arrays with hand-computed
expectations.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

from vey_lrc.eval_metrics import summarize_windows
from vey_lrc.model.decoder import decode_alignments

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "eval_alignment_script", ROOT / "scripts" / "eval_alignment.py"
)
assert _spec is not None and _spec.loader is not None
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)

def _byte_row(text: str, width: int = 8) -> tuple[np.ndarray, np.ndarray]:
    raw = [0] + [ord(c) + 4 for c in text] + [1]
    row = np.zeros(width, dtype=np.int64)
    mask = np.zeros(width, dtype=bool)
    row[: len(raw)] = raw
    mask[: len(raw)] = True
    return row, mask


def _pack_row() -> dict:
    """One pack batch row: 6 mask words (one leftover line idx), 2 pack lines."""
    n_w, _n_l, n_c = 7, 2, 8
    texts = ["aa", "bb", "cc", "dd", "ee", "ff"]
    word_bytes = np.zeros((1, n_w, n_c), dtype=np.int64)
    word_byte_mask = np.zeros((1, n_w, n_c), dtype=bool)
    for j, t in enumerate(texts):
        r, m = _byte_row(t)
        word_bytes[0, j], word_byte_mask[0, j] = r, m
    return {
        "word_mask": np.array([[True] * 6 + [False]]),
        "word_bytes": word_bytes,
        "word_byte_mask": word_byte_mask,
        "word_line_idx": np.array([[0, 0, 0, 1, 1, 9, 0]]),
        "word_is_bg": np.array([[False, False, True, False, False, True, False]]),
        "word_syllables": np.array([[2, 1, 1, 3, 1, 1, 0]]),
        "word_script": np.array([[1, 1, 1, 1, 1, 1, 0]]),
        "line_mask": np.array([[True, True]]),
        "line_start": np.array([[0.0, -1.0]], dtype=np.float32),
        "line_end": np.array([[2.0, -1.0]], dtype=np.float32),
        "line_has_timing": np.array([[True, False]]),
        "language_ids": np.array([7]),
    }


def _win(gold_s, gold_e, pred_s, pred_e, *, conf=None, is_bg=None, track_id=0, texts=None):
    n = len(gold_s)
    win = {
        "gold_start": np.asarray(gold_s, dtype=np.float64),
        "gold_end": np.asarray(gold_e, dtype=np.float64),
        "pred_start": np.asarray(pred_s, dtype=np.float64),
        "pred_end": np.asarray(pred_e, dtype=np.float64),
        "conf": np.asarray(conf if conf is not None else [0.9] * n, dtype=np.float64),
        "is_bg": np.asarray(is_bg if is_bg is not None else [False] * n, dtype=bool),
        "repeated": np.zeros(n, dtype=bool),
        "track_id": track_id,
    }
    if texts is not None:
        win["word_texts"] = np.asarray(texts, dtype=object)
    return win


# --------------------------------------------------------------------------- #
# Variant specs: A0/A1/A2 plumbing + oracle separation
# --------------------------------------------------------------------------- #


def test_variant_specs_names_and_oracle_separation() -> None:
    specs = ab.ab_variant_specs()
    names = [s["name"] for s in specs]
    assert names == [
        "A0_raw",
        "A0_decode_legacy",
        "A1_decode_monotonic",
        "A2_decode_monotonic_midpoint",
        "A2_decode_monotonic_confidence_duration",
        "A2_decode_postspan_midpoint",
        "A2_decode_postspan_confidence_duration",
        "S_raw_span_midpoint",
        "S_raw_span_confidence_duration",
        "ORACLE_raw_midpoint",
        "ORACLE_decode_monotonic_midpoint",
    ]
    assert len(set(names)) == len(names)
    by_name = {s["name"]: s for s in specs}
    assert by_name["A0_raw"]["gate_anchor"] is True
    assert by_name["A0_decode_legacy"]["monotonic_decode"] is False
    assert by_name["A0_decode_legacy"]["span_competition_mode"] == "off"
    assert by_name["A1_decode_monotonic"]["monotonic_decode"] is True
    assert by_name["A1_decode_monotonic"]["span_competition_mode"] == "off"
    for nm in ("A2_decode_monotonic_midpoint", "A2_decode_monotonic_confidence_duration"):
        assert by_name[nm]["monotonic_decode"] is True
        assert by_name[nm]["span_competition_mode"] in ("midpoint", "confidence_duration")
    for nm, s in by_name.items():
        if s["oracle"]:
            assert s["deployable"] is False, nm
            assert nm.startswith("ORACLE"), nm
        else:
            assert s["deployable"] is True, nm


def test_decode_defaults_match_legacy_a0_decode() -> None:
    sig = inspect.signature(decode_alignments)
    assert sig.parameters["monotonic_decode"].default is False
    assert sig.parameters["span_competition_mode"].default == "off"
    a0 = {s["name"]: s for s in ab.ab_variant_specs()}["A0_decode_legacy"]
    assert a0["monotonic_decode"] == sig.parameters["monotonic_decode"].default
    assert a0["span_competition_mode"] == sig.parameters["span_competition_mode"].default


# --------------------------------------------------------------------------- #
# Gate against the fixed baseline constants
# --------------------------------------------------------------------------- #


def _fake_summary(*, mae=449.9341, overlap_n=4513):
    word = {
        "n": 23879, "mae_ms": mae, "median_ms": 271.7094, "p90_ms": 961.3364,
        "within_30ms": 0.0326, "within_50ms": 0.0724, "within_100ms": 0.1884,
    }
    boundary = {
        "n": 47758, "mae_ms": 449.9341, "median_ms": 271.3239, "p90_ms": 981.7791,
        "within_30ms": 0.0714, "within_50ms": 0.1129, "within_100ms": 0.218,
    }
    def slice_stats():
        return {"n_words": 0, "word": dict(word), "boundary": dict(boundary), "mean_iou": 0.2669}

    return {
        "n_words": 23879,
        "n_boundaries": 47758,
        "signed_bias_ms": {"start_mean": 48.3175, "end_mean": -10.7609},
        "slices": {
            "all": {"n_words": 23879, "word": word, "boundary": boundary, "mean_iou": 0.2669},
            **{k: slice_stats() for k in (
                "short_words_lt_300ms", "repeated_words_in_window",
                "legato_boundaries_lt_50ms_gap", "lead_words", "backing_words",
            )},
        },
        "order": {
            "adjacent_pairs_same_stream": 22482,
            "start_inversions": 75,
            "end_inversions": 67,
            "pred_span_overlaps": 4537,
            "pred_overlap_where_gold_disjoint": overlap_n,
            "gold_span_overlaps": 143,
            "start_inversion_rate": 0.0033,
            "end_inversion_rate": 0.003,
            "pred_overlap_where_gold_disjoint_rate": round(overlap_n / 22482, 4),
        },
        "boundary_decomposition": {},
        "transitions": {},
    }


def test_gate_passes_at_baseline_and_fails_on_mae_shift() -> None:
    ok = ab._gate_check(_fake_summary(), full_protocol=True)
    assert ok["applicable"] is True and ok["passed"] is True
    assert ok["checks"]["word_mae_ms"]["abs_diff"] == 0.0
    assert ok["checks"]["pred_overlap_where_gold_disjoint"]["actual"] == 4513
    bad = ab._gate_check(_fake_summary(mae=449.9341 + 25.0), full_protocol=True)
    assert bad["passed"] is False
    assert bad["checks"]["word_mae_ms"]["ok"] is False
    assert bad["checks"]["word_mae_ms"]["abs_diff"] == pytest.approx(25.0)
    subset = ab._gate_check(_fake_summary(mae=1.0), full_protocol=False)
    assert subset["applicable"] is False and subset["passed"] is None


# --------------------------------------------------------------------------- #
# Tokenized row rebuild + lane track inference
# --------------------------------------------------------------------------- #


def test_tokenized_from_pack_row_hand_fixture() -> None:
    tok, mask_positions, diag = ab._tokenized_from_pack_row(_pack_row(), 0)
    assert mask_positions.tolist() == [0, 1, 2, 3, 4, 5]
    assert tok.num_words == 6
    assert [w.text for w in tok.words] == ["aa", "bb", "cc", "dd", "ee", "ff"]
    assert [(ln.word_start_idx, ln.word_end_idx) for ln in tok.lines] == [(0, 3), (3, 5), (5, 6)]
    # Gold word timings never handed to decoder; line timing only where flagged.
    assert all(w.start is None and w.end is None for w in tok.words)
    assert tok.lines[0].start == 0.0 and tok.lines[0].end == 2.0
    assert tok.lines[1].start is None and tok.lines[1].end is None
    assert tok.lines[2].start is None  # leftover line_idx 9: no pack line timing
    assert tok.words[2].is_background is True and tok.words[3].syllable_count == 3
    assert diag["n_leftover_words"] == 1 and diag["n_pack_lines"] == 2
    assert diag["n_tokenized_lines"] == 3 and diag["n_empty_lines"] == 0


def test_lane_track_tracker_survival() -> None:
    tr = ab.LaneTrackTracker()
    assert tr.advance(None, 3) == [0, 1, 2]
    assert tr.advance([0, 2], 2) == [0, 2]
    assert tr.advance(None, 2) == [3, 4]
    assert tr.advance([1], 1) == [4]
    with pytest.raises(ValueError):
        tr.advance([0, 1], 1)


# --------------------------------------------------------------------------- #
# Span transforms: midpoint / weighted / oracle-only / stream independence
# --------------------------------------------------------------------------- #


def test_raw_span_midpoint_hand_cut() -> None:
    win = _win([0.0, 1.2], [1.0, 2.0], [0.0, 0.8], [1.0, 1.8])
    out = ab._transform_windows([win], mode="midpoint", oracle=False, frame_seconds=0.02)
    # Overlap [0.8, 1.0] midpoint cut = 0.9 on both sides.
    assert out[0]["pred_start"].tolist() == pytest.approx([0.0, 0.9])
    assert out[0]["pred_end"].tolist() == pytest.approx([0.9, 1.8])
    # Input untouched (copy semantics).
    assert win["pred_end"].tolist() == [1.0, 1.8]


def test_raw_span_weighted_hand_cut() -> None:
    win = _win([0.0, 1.2], [1.0, 2.0], [0.0, 0.8], [1.0, 1.8], conf=[1.0, 0.5])
    out = ab._transform_windows(
        [win], mode="confidence_duration", oracle=False, frame_seconds=0.02
    )
    # w0=1.0*1.0, w1=0.5*1.0 -> cut = 0.8 + 0.2*(1/1.5) = 0.9333...
    cut = 0.8 + 0.2 * (1.0 / 1.5)
    assert out[0]["pred_end"][0] == pytest.approx(cut)
    assert out[0]["pred_start"][1] == pytest.approx(cut)


def test_oracle_corrects_only_gold_disjoint_pair() -> None:
    # Gold pair0 disjoint (1.0 <= 1.2); gold pair1 overlaps (2.2 > 2.0).
    win = _win(
        [0.0, 1.2, 2.0], [1.0, 2.2, 3.0],
        [0.0, 0.8, 1.6], [1.0, 1.8, 2.6],
    )
    oracle = ab._transform_windows([win], mode="midpoint", oracle=True, frame_seconds=0.02)
    # Pair0 corrected at 0.9; pair1 (gold-overlapping) left exactly as predicted.
    assert oracle[0]["pred_start"].tolist() == pytest.approx([0.0, 0.9, 1.6])
    assert oracle[0]["pred_end"].tolist() == pytest.approx([0.9, 1.8, 2.6])
    deployable = ab._transform_windows([win], mode="midpoint", oracle=False, frame_seconds=0.02)
    # Deployable also fixes pair1: cut = (1.6+1.8)/2 = 1.7 (after pair0 moves).
    assert deployable[0]["pred_end"][1] == pytest.approx(1.7)
    assert deployable[0]["pred_start"][2] == pytest.approx(1.7)


def test_span_transform_lead_backing_independent_and_disjoint_noop() -> None:
    # Overlap only across streams (lead [0,1], backing [0.5,1.5]) -> untouched.
    win = _win([0.0, 0.5], [1.0, 1.5], [0.0, 0.5], [1.0, 1.5], is_bg=[False, True])
    out = ab._transform_windows([win], mode="midpoint", oracle=False, frame_seconds=0.02)
    assert out[0]["pred_start"].tolist() == [0.0, 0.5]
    assert out[0]["pred_end"].tolist() == [1.0, 1.5]
    # Disjoint same-stream -> untouched.
    win2 = _win([0.0, 1.2], [1.0, 2.0], [0.0, 1.2], [1.0, 2.0])
    out2 = ab._transform_windows([win2], mode="midpoint", oracle=False, frame_seconds=0.02)
    assert out2[0]["pred_start"].tolist() == [0.0, 1.2]


# --------------------------------------------------------------------------- #
# Decode span extraction mapping
# --------------------------------------------------------------------------- #


def test_extract_decode_spans_reorders_and_validates() -> None:
    telemetry = [
        {"word_index": 1, "start": 1.0, "end": 2.0, "confidence": 0.7},
        {"word_index": 0, "start": 0.0, "end": 0.9, "confidence": 0.5},
    ]
    s, e, c = ab._extract_decode_spans(telemetry, 2)
    assert s.tolist() == [0.0, 1.0] and e.tolist() == [0.9, 2.0] and c.tolist() == [0.5, 0.7]
    with pytest.raises(ValueError):
        ab._extract_decode_spans(telemetry[:1], 2)
    with pytest.raises(ValueError):
        ab._extract_decode_spans(telemetry + [telemetry[0]], 2)


# --------------------------------------------------------------------------- #
# Summarize integration: transitions, split-half, headline
# --------------------------------------------------------------------------- #


def test_transformed_windows_feed_transitions_and_splithalf() -> None:
    # Vowel-ending word -> consonant-starting word, gold gap 0.2s (legato <0.05? no;
    # gap = 1.2-1.0 = 0.2 -> neither legato nor pause (>0.3 false)).
    w0 = _win(
        [0.0, 1.2], [1.0, 2.0], [0.0, 0.8], [1.0, 1.8],
        texts=["aa", "bb"], track_id=0,
    )
    w1 = _win([0.0], [1.0], [0.1], [1.1], track_id=1)  # word err 100ms, conf 0.9
    out = ab._transform_windows([w0], mode="midpoint", oracle=False, frame_seconds=0.02)
    summ = summarize_windows(out + [w1])
    tr = summ["transitions"]
    assert tr["vowel_to_consonant"]["n_pairs"] == 1
    assert tr["consonant_to_vowel"]["n_pairs"] == 0
    assert summ["mae_calibration_split_half"]["split_unit"] == "track"
    row = ab._headline_row(summ)
    assert row["n_words"] == 3
    # w1 alone is perfect-offset: check all-words IoU < 1 (shifted word).
    assert row["mean_iou"] < 1.0


def test_splithalf_hand_values_through_harness_windows() -> None:
    # Track0: perfect (err 0). Track1: both boundaries +0.1s (word err 100ms).
    # Same conf bin [0.9,1.0): fit predicts 0ms, eval empirical 100ms -> binned err 100.
    w0 = _win([0.0], [1.0], [0.0], [1.0], conf=[0.95], track_id=0)
    w1 = _win([0.0], [1.0], [0.1], [1.1], conf=[0.95], track_id=1)
    summ = summarize_windows([w0, w1])
    sh = summ["mae_calibration_split_half"]
    assert sh["split_unit"] == "track"
    assert sh["mean_abs_binned_calibration_error_ms"] == pytest.approx(100.0)
    assert sh["eval_overall_empirical_mae_ms"] == pytest.approx(100.0)
    assert sh["eval_overall_predicted_mae_ms"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Verdict honesty + markdown separation
# --------------------------------------------------------------------------- #


def _fake_headline(*, mae, iou, overlap_rate):
    return {
        "n_words": 100, "n_boundaries": 200,
        "word": {"n": 100, "mae_ms": mae, "median_ms": mae, "p90_ms": mae,
                 "within_30ms": 0.0, "within_50ms": 0.0, "within_100ms": 0.0},
        "boundary": {"n": 200, "mae_ms": mae, "median_ms": mae, "p90_ms": mae,
                     "within_30ms": 0.0, "within_50ms": 0.0, "within_100ms": 0.0},
        "mean_iou": iou,
        "signed_bias_ms": {"start_mean": 0.0, "end_mean": 0.0},
        "overlap": {"adjacent_pairs_same_stream": 100,
                    "pred_overlap_where_gold_disjoint": int(overlap_rate * 100),
                    "pred_overlap_where_gold_disjoint_rate": overlap_rate,
                    "pred_span_overlaps": 0, "gold_span_overlaps": 0},
        "inversions": {"start_inversions": 0, "end_inversions": 0,
                       "start_inversion_rate": 0.0, "end_inversion_rate": 0.0},
        "slices": {}, "boundary_decomposition": {}, "transitions": {},
    }


def test_verdict_calls_mae_degrading_overlap_fix_cosmetic() -> None:
    headline = {
        "A0_decode_legacy": _fake_headline(mae=400.0, iou=0.30, overlap_rate=0.20),
        "A1_decode_monotonic": _fake_headline(mae=410.0, iou=0.28, overlap_rate=0.05),
        "A2_decode_monotonic_midpoint": _fake_headline(mae=430.0, iou=0.27, overlap_rate=0.01),
    }
    gate = {"applicable": True, "passed": True}
    lines = ab._verdict_lines(headline, gate)
    joined = "\n".join(lines)
    assert "cosmetic span fixing, NOT a win" in joined
    gate_fail = ab._verdict_lines(headline, {"applicable": True, "passed": False})
    assert "DO NOT TRUST DELTAS" in gate_fail[0]


def test_markdown_separates_oracle_and_shows_gate() -> None:
    wins = [_win([0.0, 1.2], [1.0, 2.0], [0.0, 1.2], [1.0, 2.0])]
    summ = summarize_windows(wins)
    headline = {
        "A0_raw": ab._headline_row(summ),
        "A1_decode_monotonic": ab._headline_row(summ),
        "ORACLE_raw_midpoint": ab._headline_row(summ),
    }
    report = {
        "meta": {
            "checkpoint": "ckpt.safetensors", "checkpoint_epoch": 3,
            "n_windows_evaluated": 1, "window_pack": "pack",
            "ab_variants": ab.ab_variant_specs(),
        },
        "gate": {"applicable": False, "passed": None, "reason": "subset smoke"},
        "headline": headline,
        "variants": {k: summ for k in headline},
        "verdict": ["test verdict"],
    }
    md = ab._render_ab_markdown(report)
    assert "ORACLE diagnostics (GOLD LEAKAGE -- NON-DEPLOYABLE" in md
    assert "Gate (A0_raw vs fixed baseline)" in md
    assert "| A1_decode_monotonic |" in md
    assert "ORACLE_raw_midpoint" in md
    # Oracle section must not be inside the deployable headline section.
    deployable_section = md.split("## Deployable A/B headline")[1].split("## ORACLE")[0]
    assert "ORACLE_raw_midpoint" not in deployable_section
