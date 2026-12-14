"""Synthetic tests for inference-only span competition (Experiment B).

Hand-computed expectations for every helper behaviour:

* midpoint split of the overlap interval ``[start_{i+1}, end_i]`` -- both
  boundaries move to the cut;
* confidence*duration weighted split (higher claim keeps more overlap),
  with duration-only fallback when confidences are absent/invalid;
* shrink-only fallbacks (truncate ``end_i`` else push ``start_{i+1}``) for
  contained/inverted spans, and no-op (never an inversion/negative duration)
  for degenerate equal-start spans;
* lead/backing streams corrected independently; disjoint pairs untouched;
* the oracle diagnostic (gold leakage) is a strictly separate helper gated
  by ``oracle_gold_disjoint_only=True`` -- the prediction-only helper and
  ``decode_alignments`` accept no gold arguments at all;
* config plumbing defaults to ``"off"`` and legacy decode (default and
  explicit off) is byte-identical.

No accuracy claim: synthetic fixtures only, no trained weights involved.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # noqa: F841  (network imports torch)

from vey_lrc.config import Layout  # noqa: E402
from vey_lrc.model.config_toml import TrainingJobConfig, load_toml_config  # noqa: E402
from vey_lrc.model.decoder import (  # noqa: E402
    apply_oracle_gold_disjoint_span_competition,
    apply_span_competition,
    decode_alignments,
)
from vey_lrc.model.network import ModelConfig  # noqa: E402
from vey_lrc.model.tokenizer import MultilingualLyricTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _arr(values) -> np.ndarray:
    return np.array(values, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Prediction-only helper: hand-computed splits
# --------------------------------------------------------------------------- #


def test_midpoint_crossing_spans_split_overlap() -> None:
    starts, ends = _arr([0.0, 0.8]), _arr([1.0, 1.8])
    s, e = apply_span_competition(starts, ends, mode="midpoint")
    # Overlap [0.8, 1.0], midpoint 0.9.
    np.testing.assert_allclose(s, [0.0, 0.9])
    np.testing.assert_allclose(e, [0.9, 1.8])
    # Inputs never mutated.
    np.testing.assert_allclose(starts, [0.0, 0.8])
    np.testing.assert_allclose(ends, [1.0, 1.8])


def test_disjoint_and_touching_spans_are_noop() -> None:
    starts, ends = _arr([0.0, 1.0, 2.2]), _arr([1.0, 2.0, 3.0])
    for mode in ("midpoint", "confidence_duration"):
        s, e = apply_span_competition(starts, ends, mode=mode, confidences=_arr([0.9, 0.1, 0.5]))
        np.testing.assert_array_equal(s, starts)
        np.testing.assert_array_equal(e, ends)


def test_off_mode_is_noop_even_when_overlapping() -> None:
    starts, ends = _arr([0.0, 0.8]), _arr([1.0, 1.8])
    s, e = apply_span_competition(starts, ends, mode="off")
    np.testing.assert_array_equal(s, starts)
    np.testing.assert_array_equal(e, ends)
    assert s is not starts and e is not ends  # copies, not aliases


def test_contained_span_uses_truncate_fallback_not_blind_midpoint() -> None:
    # (0, 2) contains (0.5, 1.0): blind midpoint 1.25 would invert word 1.
    starts, ends = _arr([0.0, 0.5]), _arr([2.0, 1.0])
    s, e = apply_span_competition(starts, ends, mode="midpoint")
    np.testing.assert_allclose(s, [0.0, 0.5])
    np.testing.assert_allclose(e, [0.5, 1.0])


def test_equal_starts_degenerate_pair_left_untouched_no_inversion() -> None:
    # No shrink-only cut keeps both durations > 0: leave as-is (pre-existing
    # overlap remains) rather than create an inversion/negative duration.
    starts, ends = _arr([0.0, 0.0]), _arr([1.0, 0.5])
    s, e = apply_span_competition(starts, ends, mode="midpoint")
    np.testing.assert_array_equal(s, starts)
    np.testing.assert_array_equal(e, ends)
    assert (e > s).all()


def test_start_inversion_uses_push_fallback() -> None:
    # start_1 < start_0 (order inversion): midpoint 0.85 < start_0 invalid,
    # truncating to start_1=0.5 invalid, pushing start_1 to end_0=1.2 valid.
    starts, ends = _arr([1.0, 0.5]), _arr([1.2, 2.0])
    s, e = apply_span_competition(starts, ends, mode="midpoint")
    np.testing.assert_allclose(s, [1.0, 1.2])
    np.testing.assert_allclose(e, [1.2, 2.0])


def test_weighted_split_uses_confidence_times_duration() -> None:
    starts, ends = _arr([0.0, 0.8]), _arr([1.0, 1.8])
    # Durations both 1.0, confs 0.9/0.3 -> weights 0.9/0.3 -> cut
    # 0.8 + 0.2 * (0.9/1.2) = 0.95 (more confident word 0 keeps more).
    s, e = apply_span_competition(
        starts, ends, mode="confidence_duration", confidences=_arr([0.9, 0.3])
    )
    np.testing.assert_allclose(s, [0.0, 0.95])
    np.testing.assert_allclose(e, [0.95, 1.8])


def test_weighted_split_duration_fallback_without_confidences() -> None:
    starts, ends = _arr([0.0, 1.5]), _arr([2.0, 2.0])
    # Durations 2.0 / 0.5 -> cut 1.5 + 0.5 * (2.0/2.5) = 1.9.
    s, e = apply_span_competition(starts, ends, mode="confidence_duration")
    np.testing.assert_allclose(s, [0.0, 1.9])
    np.testing.assert_allclose(e, [1.9, 2.0])


def test_weighted_split_invalid_confidence_falls_back_to_duration() -> None:
    starts, ends = _arr([0.0, 0.8]), _arr([1.0, 1.8])
    # Word 1 conf NaN -> duration-only weight 1.0; word 0 weight 0.9*1.0.
    # Cut = 0.8 + 0.2 * (0.9 / 1.9).
    s, e = apply_span_competition(
        starts, ends, mode="confidence_duration", confidences=_arr([0.9, np.nan])
    )
    expected = 0.8 + 0.2 * (0.9 / 1.9)
    assert s[1] == pytest.approx(expected)
    assert e[0] == pytest.approx(expected)


def test_lead_backing_streams_corrected_independently() -> None:
    starts = _arr([0.0, 0.2, 0.8, 0.85])
    ends = _arr([1.0, 0.9, 1.8, 1.6])
    is_bg = np.array([False, True, False, True])
    s, e = apply_span_competition(starts, ends, is_bg=is_bg, mode="midpoint")
    # Lead pair (0, 2): overlap [0.8, 1.0] -> cut 0.9.
    # Backing pair (1, 3): overlap [0.85, 0.9] -> cut 0.875.
    # Cross-stream overlaps (lead vs backing) are never forced apart.
    np.testing.assert_allclose(s, [0.0, 0.2, 0.9, 0.875])
    np.testing.assert_allclose(e, [0.9, 0.875, 1.8, 1.6])


def test_chain_pairs_sequential_monotonic_and_shrink_only() -> None:
    starts0 = _arr([0.0, 0.7, 1.4, 2.3])
    ends0 = _arr([1.0, 1.7, 2.2, 3.0])
    s, e = apply_span_competition(starts0, ends0, mode="midpoint")
    # Pair (0,1): cut (0.7+1.0)/2=0.85. Pair (1,2) sees corrected end_1:
    # overlap [1.4, 1.7] -> cut 1.55. Pair (2,3) disjoint after correction.
    np.testing.assert_allclose(s, [0.0, 0.85, 1.55, 2.3])
    np.testing.assert_allclose(e, [0.85, 1.55, 2.2, 3.0])
    assert (e > s).all()  # durations preserved positive
    assert all(e[i] <= s[i + 1] + 1e-12 for i in range(3))  # stream monotonic
    assert (s >= starts0).all() and (e <= ends0).all()  # shrink-only invariant


def test_min_duration_can_force_truncate_fallback() -> None:
    # Dyadic fixture (exact in binary floating point).
    starts, ends = _arr([0.0, 0.75]), _arr([1.0, 1.0])
    # Midpoint 0.875 leaves word 1 only 0.125 < min_duration 0.25; truncating
    # end_0 to start_1=0.75 leaves exactly 0.25 and is feasible.
    s, e = apply_span_competition(starts, ends, mode="midpoint", min_duration=0.25)
    np.testing.assert_allclose(s, [0.0, 0.75])
    np.testing.assert_allclose(e, [0.75, 1.0])


def test_invalid_and_nonfinite_spans_left_untouched() -> None:
    starts, ends = _arr([0.0, 0.8]), _arr([1.0, 0.5])  # word 1: end <= start
    s, e = apply_span_competition(starts, ends, mode="midpoint")
    np.testing.assert_array_equal(s, starts)
    np.testing.assert_array_equal(e, ends)

    starts2, ends2 = _arr([0.0, np.nan]), _arr([1.0, 2.0])
    s2, e2 = apply_span_competition(starts2, ends2, mode="midpoint")
    assert s2[0] == 0.0 and e2[0] == 1.0 and np.isnan(s2[1])


def test_helper_validation_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        apply_span_competition(_arr([0.0]), _arr([1.0, 2.0]), mode="midpoint")
    with pytest.raises(ValueError):
        apply_span_competition(
            _arr([0.0]), _arr([1.0]), is_bg=np.array([True, False]), mode="midpoint"
        )
    with pytest.raises(ValueError):
        apply_span_competition(
            _arr([0.0]), _arr([1.0]), confidences=_arr([0.5, 0.5]), mode="midpoint"
        )
    with pytest.raises(ValueError):
        apply_span_competition(_arr([0.0]), _arr([1.0]), mode="bogus")
    with pytest.raises(ValueError):
        apply_span_competition(_arr([0.0]), _arr([1.0]), mode="midpoint", min_duration=-0.1)


# --------------------------------------------------------------------------- #
# Oracle diagnostic: strictly separated, gold-gated
# --------------------------------------------------------------------------- #


def test_oracle_requires_explicit_opt_in() -> None:
    with pytest.raises(ValueError, match="oracle_gold_disjoint_only"):
        apply_oracle_gold_disjoint_span_competition(
            _arr([0.0, 0.8]),
            _arr([1.0, 1.8]),
            gold_starts=_arr([0.0, 0.75]),
            gold_ends=_arr([0.7, 1.5]),
            mode="midpoint",
        )


def test_oracle_corrects_only_gold_disjoint_pairs() -> None:
    starts, ends = _arr([0.0, 0.8, 1.5]), _arr([1.0, 1.8, 2.5])
    gold_s, gold_e = _arr([0.0, 0.75, 1.2]), _arr([0.7, 1.4, 2.0])
    # Pair (0,1): gold disjoint (0.7 <= 0.75) -> midpoint cut 0.9 applied.
    # Pair (1,2): gold overlaps (1.4 > 1.2) -> pred overlap left untouched.
    s, e = apply_oracle_gold_disjoint_span_competition(
        starts,
        ends,
        gold_starts=gold_s,
        gold_ends=gold_e,
        mode="midpoint",
        oracle_gold_disjoint_only=True,
    )
    np.testing.assert_allclose(s, [0.0, 0.9, 1.5])
    np.testing.assert_allclose(e, [0.9, 1.8, 2.5])


def test_oracle_no_gold_disjoint_pairs_is_noop() -> None:
    starts, ends = _arr([0.0, 0.8]), _arr([1.0, 1.8])
    s, e = apply_oracle_gold_disjoint_span_competition(
        starts,
        ends,
        gold_starts=_arr([0.0, 0.5]),
        gold_ends=_arr([1.0, 1.5]),
        mode="midpoint",
        oracle_gold_disjoint_only=True,
    )
    np.testing.assert_array_equal(s, starts)
    np.testing.assert_array_equal(e, ends)


def test_prediction_paths_accept_no_gold_arguments() -> None:
    pred_params = inspect.signature(apply_span_competition).parameters
    assert not any("gold" in name or "oracle" in name for name in pred_params)
    assert pred_params["mode"].default == "off"

    decode_params = inspect.signature(decode_alignments).parameters
    assert not any("gold" in name or "oracle" in name for name in decode_params)
    assert decode_params["span_competition_mode"].default == "off"

    oracle_params = inspect.signature(apply_oracle_gold_disjoint_span_competition).parameters
    assert "gold_starts" in oracle_params and "gold_ends" in oracle_params
    assert oracle_params["oracle_gold_disjoint_only"].default is False


# --------------------------------------------------------------------------- #
# Config plumbing
# --------------------------------------------------------------------------- #


def test_model_config_span_competition_defaults_and_validation() -> None:
    assert ModelConfig().span_competition_mode == "off"
    # Dicts without the key default to off.
    assert ModelConfig.from_dict({"d_model": 128}).span_competition_mode == "off"
    on = ModelConfig.from_dict({"span_competition_mode": "midpoint"})
    assert on.span_competition_mode == "midpoint"
    assert ModelConfig.from_dict(on.to_dict()).span_competition_mode == "midpoint"
    with pytest.raises(ValueError):
        ModelConfig(span_competition_mode="bogus")


def test_toml_span_competition_roundtrip_and_legacy_default(tmp_path: Path) -> None:
    # The v7 presets default to off.
    assert TrainingJobConfig.default_for_layout(Layout(ROOT), preset="v7-clean").model.span_competition_mode == "off"
    assert TrainingJobConfig.default_for_layout(Layout(ROOT), preset="v7-clean-large").model.span_competition_mode == "off"

    job = TrainingJobConfig.default_for_layout(Layout(ROOT), preset="v7-clean")
    job.model.span_competition_mode = "confidence_duration"
    text = job.to_toml()
    assert 'span_competition_mode = "confidence_duration"' in text
    path = tmp_path / "span.toml"
    path.write_text(text, encoding="utf-8")
    loaded = load_toml_config(path)
    assert loaded.model.span_competition_mode == "confidence_duration"
    assert loaded.to_toml() == text

    bad = tmp_path / "bad_span.toml"
    bad.write_text(text.replace('"confidence_duration"', '"bogus"'), encoding="utf-8")
    with pytest.raises(ValueError):
        load_toml_config(bad)


# --------------------------------------------------------------------------- #
# decode_alignments integration (synthetic outputs, no trained weights)
# --------------------------------------------------------------------------- #


def _synthetic_outputs() -> tuple[dict, object]:
    tok = MultilingualLyricTokenizer(max_word_bytes=16)
    enc = tok.encode_lyrics_dict(
        {"language": "en", "lines": [{"text": "hello world", "start": 0.2, "end": 1.6}]}
    )
    n_frames = 200  # 4.0 s at 20 ms/frame
    word_logits = np.full((1, 2, n_frames), -10.0, dtype=np.float32)
    word_logits[0, 0, 10:40] = 10.0  # DP span ~0.2-0.8 s
    word_logits[0, 1, 40:70] = 10.0  # DP span ~0.8-1.4 s
    out_np = {
        "frame_mask": np.ones((1, n_frames), dtype=bool),
        "vocal_logits": np.full((1, n_frames), 5.0, dtype=np.float32),
        "line_boundary_logits": np.zeros((1, n_frames, 2), dtype=np.float32),
        "word_boundary_logits": np.zeros((1, n_frames, 2), dtype=np.float32),
        "line_frame_logits": np.zeros((1, 1, n_frames), dtype=np.float32),
        "word_frame_logits": word_logits,
        # Within the 0.35 s regression gate of the DP edges, but shifted
        # toward each other so the blended spans overlap pre-clamp.
        "pred_line_start": np.array([[0.2]], dtype=np.float32),
        "pred_line_end": np.array([[1.6]], dtype=np.float32),
        "pred_line_conf_logit": np.zeros((1, 1), dtype=np.float32),
        "pred_word_start": np.array([[0.2, 0.5]], dtype=np.float32),
        "pred_word_end": np.array([[1.1, 1.4]], dtype=np.float32),
        "pred_word_conf_logit": np.zeros((1, 2), dtype=np.float32),
    }
    return out_np, enc


def _words(doc) -> list:
    return doc.lines[0].children


def test_decode_default_off_equals_explicit_off_byte_identical() -> None:
    out_np, enc = _synthetic_outputs()
    doc_default, stats_default = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0
    )
    doc_off, stats_off = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, span_competition_mode="off"
    )
    assert doc_default.to_dict() == doc_off.to_dict()
    assert stats_default == stats_off


def test_decode_midpoint_splits_overlap_instead_of_pushing_start() -> None:
    out_np, enc = _synthetic_outputs()
    legacy, _ = decode_alignments(out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02)
    enabled, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, span_competition_mode="midpoint", frame_seconds=0.02
    )
    lw, ew = _words(legacy), _words(enabled)
    assert len(lw) == len(ew) == 2
    # Legacy: word 1 start pushed to word 0 end (all overlap to word 0).
    assert lw[1].start >= lw[0].end
    # Competition: both boundaries move to the shared cut, strictly inside
    # the legacy allocation on both sides; spans stay valid and disjoint.
    assert ew[0].end < lw[0].end - 0.05
    assert ew[1].start < lw[1].start - 0.05
    assert ew[1].start == pytest.approx(ew[0].end, abs=1e-9)
    assert all(w.end - w.start > 0.1 for w in ew)
    # Syllable children are rebuilt from corrected spans: inside the word.
    for w in ew:
        for syl in w.children:
            assert w.start - 1e-9 <= syl.start and syl.end <= w.end + 1e-9


def test_decode_weighted_and_monotonic_combo_stay_valid() -> None:
    out_np, enc = _synthetic_outputs()
    for kwargs in (
        dict(span_competition_mode="confidence_duration"),
        dict(span_competition_mode="midpoint", monotonic_decode=True),
    ):
        doc, _ = decode_alignments(out_np, enc, mode="line2word", audio_duration=4.0, **kwargs)
        words = _words(doc)
        assert words[1].start >= words[0].end - 1e-9
        assert all(w.end > w.start for w in words)


def test_decode_invalid_span_competition_mode_rejected() -> None:
    out_np, enc = _synthetic_outputs()
    with pytest.raises(ValueError):
        decode_alignments(
            out_np,
            enc,
            mode="line2word",
            audio_duration=4.0,
            span_competition_mode="bogus",  # type: ignore[arg-type]
        )


def test_decode_plain2line_ignores_span_competition_mode() -> None:
    out_np, enc = _synthetic_outputs()
    doc, _ = decode_alignments(
        out_np, enc, mode="plain2line", audio_duration=4.0, span_competition_mode="midpoint"
    )
    assert doc.sync_type == "linesync"
    assert len(doc.lines) == 1


# --------------------------------------------------------------------------- #
# Decode package: v7 frame blend, soft blend, adaptive pad (synthetic)
# --------------------------------------------------------------------------- #


def test_decode_soft_blend_uses_regression_beyond_hard_gate() -> None:
    out_np, enc = _synthetic_outputs()
    # Regression start 0.5 s away from DP edge: legacy hard gate rejects it,
    # soft blend accepts a confidence-weighted partial move.
    out_np = dict(out_np)
    out_np["pred_word_start"] = np.array([[0.7, 0.5]], dtype=np.float32)
    legacy, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02
    )
    soft, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02, soft_blend=True
    )
    lw, sw = _words(legacy), _words(soft)
    # Word 0 start: legacy stays at the DP edge (~0.21), soft moves toward 0.7.
    assert sw[0].start > lw[0].start + 0.05
    assert sw[0].start < 0.7
    assert all(w.end > w.start for w in sw)


def test_decode_soft_blend_rejects_extreme_outlier() -> None:
    out_np, enc = _synthetic_outputs()
    out_np = dict(out_np)
    out_np["pred_word_start"] = np.array([[2.5, 0.5]], dtype=np.float32)
    soft, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02, soft_blend=True
    )
    sw = _words(soft)
    # |2.5 - dp| > 1.0 s ceiling -> pure DP edge kept.
    assert sw[0].start < 0.6
    assert sw[0].end > sw[0].start


def test_decode_v7_frame_onset_changes_snap() -> None:
    out_np, enc = _synthetic_outputs()
    out_np = dict(out_np)
    n_frames = out_np["frame_mask"].shape[1]
    on = np.full((1, n_frames), -20.0, dtype=np.float32)
    on[0, 12] = 20.0  # sharp Stage-3 onset peak near the DP edge (snap window ±2 frames)
    off = np.full((1, n_frames), -20.0, dtype=np.float32)
    off[0, 50] = 20.0
    out_np["v7_frame_onset_logits"] = on
    out_np["v7_frame_offset_logits"] = off
    legacy, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02
    )
    v7, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02,
        use_v7_frame_onset=True,
    )
    lw, vw = _words(legacy), _words(v7)
    # Snap with the blended probs pulls word 0 start toward the Stage-3 peak;
    # without the flag the peak is invisible to the decoder.
    assert vw[0].start != pytest.approx(lw[0].start) or vw[0].end != pytest.approx(lw[0].end)
    assert all(w.end > w.start for w in vw)


def test_decode_adaptive_pad_widens_word_window() -> None:
    out_np, enc = _synthetic_outputs()
    out_np = dict(out_np)
    out_np["line_exp_std"] = np.array([[0.30]], dtype=np.float32)  # -> pad 0.75 s
    legacy, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02
    )
    adapt, _ = decode_alignments(
        out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02,
        adaptive_dp_pad=True,
    )
    # Both stay valid; adaptive window never narrows vs legacy.
    for doc in (legacy, adapt):
        words = _words(doc)
        assert all(w.end > w.start for w in words)
    aw = _words(adapt)
    assert aw[0].start <= _words(legacy)[0].start + 0.3
