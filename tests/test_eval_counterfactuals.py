"""Hand-fixture tests for diagnostics in scripts/eval_alignment.py.

No checkpoint / window pack access: synthetic numpy batches for the
counterfactual transforms, paired-movement / bg-flip / position-verdict
helpers on hand-computed windows, and default-off flag checks.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "eval_alignment_script_cf", ROOT / "scripts" / "eval_alignment.py"
)
assert _spec is not None and _spec.loader is not None
ea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ea)


def _batch(bsz: int = 2, max_w: int = 3) -> dict:
    """Tiny collated batch: distinct mel/text per row, word 2 unmasked in row 0."""
    b = {
        "mel": (np.arange(bsz * 4 * 3, dtype=np.float32).reshape(bsz, 4, 3) + 10.0),
        "rms": (np.arange(bsz * 4, dtype=np.float32).reshape(bsz, 4) + 1.0),
        "mel_mask": np.ones((bsz, 4), dtype=bool),
        "language_ids": np.zeros(bsz, dtype=np.int64),
        "word_bytes": np.full((bsz, max_w, 4), 99, dtype=np.int64),
        "word_byte_mask": np.ones((bsz, max_w, 4), dtype=bool),
        "word_syllables": np.full((bsz, max_w), 2, dtype=np.int64),
        "word_script": np.full((bsz, max_w), 1, dtype=np.int64),
        "word_line_idx": np.zeros((bsz, max_w), dtype=np.int64),
        "word_is_bg": np.array([[False, True, False]] * bsz),
        "word_has_bg_label": np.ones((bsz, max_w), dtype=bool),
        "word_mask": np.array([[True, True, False]] * bsz),
        "word_start": np.zeros((bsz, max_w), dtype=np.float32),
        "word_end": np.ones((bsz, max_w), dtype=np.float32),
        "word_has_timing": np.ones((bsz, max_w), dtype=bool),
    }
    return b


def _win(gold_s, gold_e, pred_s, pred_e, *, conf=None, is_bg=None, bg_prob=None):
    n = len(gold_s)
    win = {
        "gold_start": np.asarray(gold_s, dtype=np.float64),
        "gold_end": np.asarray(gold_e, dtype=np.float64),
        "pred_start": np.asarray(pred_s, dtype=np.float64),
        "pred_end": np.asarray(pred_e, dtype=np.float64),
        "conf": np.asarray(conf if conf is not None else [0.9] * n, dtype=np.float64),
        "is_bg": np.asarray(is_bg if is_bg is not None else [False] * n, dtype=bool),
        "repeated": np.zeros(n, dtype=bool),
        "track_id": 0,
    }
    if bg_prob is not None:
        win["pred_bg_prob"] = np.asarray(bg_prob, dtype=np.float64)
    return win


# --------------------------------------------------------------------------- #
# Variant list + derangement
# --------------------------------------------------------------------------- #


def test_variant_names_fixed_order() -> None:
    assert ea.counterfactual_variant_names() == [
        "audio_silence",
        "audio_noise",
        "text_blank",
        "text_swap",
        "audio_shuffle",
        "bg_flip",
    ]


def test_derangement_no_fixed_points_and_seeded() -> None:
    for bsz in (2, 3, 5, 9):
        rng = np.random.default_rng(1234)
        perm = ea._cf_derangement(bsz, rng)
        assert sorted(perm.tolist()) == list(range(bsz))
        assert bool(np.all(perm != np.arange(bsz)))
    rng1 = np.random.default_rng(7)
    seq1 = [ea._cf_derangement(4, rng1).tolist() for _ in range(3)]
    rng2 = np.random.default_rng(7)
    seq2 = [ea._cf_derangement(4, rng2).tolist() for _ in range(3)]
    assert seq1 == seq2
    assert ea._cf_derangement(1, np.random.default_rng(0)).tolist() == [0]


# --------------------------------------------------------------------------- #
# Batch transforms
# --------------------------------------------------------------------------- #


def test_audio_silence_zeros_audio_only_and_no_mutation() -> None:
    b = _batch()
    orig_mel = b["mel"].copy()
    out = ea.apply_audio_silence(b)
    assert np.all(out["mel"] == 0) and np.all(out["rms"] == 0)
    assert np.array_equal(out["word_bytes"], b["word_bytes"])
    assert np.array_equal(out["mel_mask"], b["mel_mask"])
    assert np.array_equal(b["mel"], orig_mel)


def test_audio_noise_seeded_deterministic_and_matched_shape() -> None:
    b = _batch()
    o1 = ea.apply_audio_noise(b, np.random.default_rng(42))
    o2 = ea.apply_audio_noise(b, np.random.default_rng(42))
    o3 = ea.apply_audio_noise(b, np.random.default_rng(43))
    assert np.array_equal(o1["mel"], o2["mel"])
    assert not np.array_equal(o1["mel"], o3["mel"])
    assert o1["mel"].shape == b["mel"].shape
    assert np.array_equal(o1["word_bytes"], b["word_bytes"])
    assert np.array_equal(b["mel"], _batch()["mel"])  # input unmutated


def test_text_blank_bos_eos_on_masked_only() -> None:
    b = _batch()
    out = ea.apply_text_blank(b)
    # masked words (slots 0,1): bytes [BOS=1, EOS=2, PAD, PAD], mask [T,T,F,F]
    assert out["word_bytes"][0, 0].tolist() == [1, 2, 0, 0]
    assert out["word_byte_mask"][0, 0].tolist() == [True, True, False, False]
    assert out["word_syllables"][0, 0] == 1 and out["word_script"][0, 0] == 0
    # unmasked slot 2 untouched; structure kept
    assert out["word_bytes"][0, 2].tolist() == [99, 99, 99, 99]
    assert out["word_is_bg"].tolist() == b["word_is_bg"].tolist()
    assert np.array_equal(out["mel"], b["mel"])
    assert b["word_bytes"][0, 0].tolist() == [99, 99, 99, 99]  # unmutated


def test_text_swap_copies_donor_text_not_audio() -> None:
    b = _batch(bsz=2)
    out = ea.apply_text_swap(b, donor_perm=np.array([1, 0]))
    assert np.array_equal(out["word_bytes"][0], b["word_bytes"][1])
    assert np.array_equal(out["mel"], b["mel"])
    assert np.array_equal(out["word_start"], b["word_start"])


def test_audio_shuffle_copies_donor_audio_not_text() -> None:
    b = _batch(bsz=2)
    out = ea.apply_audio_shuffle(b, donor_perm=np.array([1, 0]))
    assert np.array_equal(out["mel"][0], b["mel"][1])
    assert np.array_equal(out["rms"][1], b["rms"][0])
    assert np.array_equal(out["word_bytes"], b["word_bytes"])


def test_text_swap_previous_batch_donor_shape_adapted() -> None:
    b = _batch(bsz=1, max_w=3)
    donor = _batch(bsz=1, max_w=2)
    donor["word_bytes"][:] = 55
    out = ea.apply_text_swap(b, donor_batch=donor)
    assert out["word_bytes"].shape == (1, 3, 4)
    assert out["word_bytes"][0, 0].tolist() == [55, 55, 55, 55]
    assert out["word_bytes"][0, 2].tolist() == [0, 0, 0, 0]  # zero-padded tail
    assert np.array_equal(out["mel"], b["mel"])


def test_bg_flip_masked_only() -> None:
    b = _batch()
    out = ea.apply_bg_flip(b)
    # masked slots flip; unmasked slot 2 (False) stays False
    assert out["word_is_bg"].tolist() == [[True, False, False]] * 2
    assert b["word_is_bg"].tolist() == [[False, True, False]] * 2
    assert np.array_equal(out["mel"], b["mel"])


# --------------------------------------------------------------------------- #
# Movement / slice bias / bg-flip analysis (hand-computed)
# --------------------------------------------------------------------------- #


def test_paired_movement_hand_computed() -> None:
    intact = [_win([0.0, 1.0], [0.4, 1.4], [0.0, 1.0], [0.4, 1.4], conf=[0.9, 0.8])]
    variant = [_win([0.0, 1.0], [0.4, 1.4], [0.05, 1.30], [0.45, 1.4], conf=[0.9, 0.6])]
    mv = ea._paired_movement(intact, variant)
    assert mv["n_words_compared"] == 2
    # start deltas ms: +50, +300 -> mean 175, median 175, frac>100 = 0.5
    assert mv["start"] == {"mean_abs_ms": 175.0, "median_abs_ms": 175.0, "frac_abs_gt_100ms": 0.5}
    # end deltas: +50, 0
    assert mv["end"]["mean_abs_ms"] == 25.0
    assert mv["conf_delta_mean"] == pytest.approx(-0.1)


def test_slice_bias_hand_computed() -> None:
    wins = [_win([0.0, 1.0], [0.5, 1.5], [0.1, 0.9], [0.6, 1.4], is_bg=[False, True])]
    assert ea._slice_bias(wins, False) == {"n": 1, "start_bias_ms": 100.0, "end_bias_ms": 100.0}
    assert ea._slice_bias(wins, True) == {"n": 1, "start_bias_ms": -100.0, "end_bias_ms": -100.0}
    assert ea._slice_bias(wins, None)["n"] == 2


def test_bg_flip_analysis_hand_computed() -> None:
    intact = [_win([0.0, 1.0, 2.0], [0.4, 1.4, 2.4], [0.0, 1.0, 2.0], [0.4, 1.4, 2.4],
                   conf=[0.9, 0.9, 0.9], is_bg=[False, True, True], bg_prob=[0.1, 0.9, 0.4])]
    flipped = [_win([0.0, 1.0, 2.0], [0.4, 1.4, 2.4], [0.1, 1.0, 2.2], [0.5, 1.4, 2.4],
                    conf=[0.9, 0.9, 0.9], is_bg=[False, True, True], bg_prob=[0.9, 0.85, 0.45])]
    a = ea._bg_flip_analysis(intact, flipped)
    p = a["pred_bg_prob"]
    # |dp| = 0.8, 0.05, 0.05 -> mean 0.3 ; stream changes only word0 -> 1/3
    assert p["mean_abs_delta"] == pytest.approx(0.3)
    assert p["frac_stream_changed_at_0p5"] == pytest.approx(1 / 3, abs=1e-3)
    assert p["intact_agree_gold_is_bg"] == pytest.approx(2 / 3, abs=1e-3)
    assert p["flipped_agree_gold_is_bg"] == pytest.approx(1 / 3, abs=1e-3)
    # gold lead movement: start +100ms ; gold backing: (0 + 200)/2 mean 100
    assert a["gold_lead"] == {"n": 1, "start": {"mean_abs_ms": 100.0, "median_abs_ms": 100.0},
                              "end": {"mean_abs_ms": 100.0, "median_abs_ms": 100.0}}
    assert a["gold_backing"]["n"] == 2
    assert a["gold_backing"]["start"]["mean_abs_ms"] == 100.0


# --------------------------------------------------------------------------- #
# Position verdict helpers (hand fixtures)
# --------------------------------------------------------------------------- #


def _edge_degraded_windows() -> list[dict]:
    """Words near edges err +400ms late; middle words err 0. Start bias flat 0
    except edge-start words: use signed errors symmetric by position via
    gold-position-dependent absolute error with zero bias (pred shifted ±)."""
    wins = []
    for gs in (0.05, 0.6, 1.5, 3.0, 5.0, 6.4, 8.0, 10.0, 11.5, 12.3):
        ge = gs + 0.3
        if gs < 1.0 or gs > 11.0:
            ps, pe = gs + 0.4, ge + 0.4  # 400 ms late
        else:
            ps, pe = gs, ge
        wins.append(_win([gs], [ge], [ps], [pe]))
    return wins


def test_position_edge_degradation_detected_and_bins_shared() -> None:
    wins = _edge_degraded_windows()
    legacy = [_win(w["gold_start"], w["gold_end"], w["gold_start"], w["gold_end"]) for w in wins]
    diag = ea._build_position_diagnostic(wins, legacy)
    raw_t = diag["tests"]["raw"]
    assert raw_t["edge_distance"]["edge_degradation_detected"] is True
    assert raw_t["edge_distance"]["nearest_bin"]["n"] >= 1
    # bins identical across prediction sets (gold-keyed)
    for section in ("start_time", "center_position", "edge_distance"):
        assert [b["n"] for b in diag["raw"][section]["bins"]] == [
            b["n"] for b in diag["legacy_decode"][section]["bins"]
        ]
    # legacy perfect predictions: no edge degradation, no drift
    leg_t = diag["tests"]["legacy_decode"]
    assert leg_t["edge_distance"]["edge_degradation_detected"] is False
    assert leg_t["drift"]["systematic_drift_detected"] is False
    assert any("edge degradation DETECTED" in v for v in diag["verdict"])


def test_position_flat_no_degradation() -> None:
    wins = []
    for gs in (0.05, 1.5, 3.0, 5.0, 6.4, 8.0, 10.0, 12.3):
        wins.append(_win([gs], [gs + 0.3], [gs + 0.05], [gs + 0.35]))
    diag = ea._build_position_diagnostic(wins, None)
    t = diag["tests"]["raw"]
    assert t["edge_distance"]["edge_degradation_detected"] is False
    assert t["drift"]["systematic_drift_detected"] is False
    assert diag["legacy_decode"] is None


def test_position_drift_detected() -> None:
    wins = []
    for i, gs in enumerate((0.5, 2.5, 4.5, 6.5, 8.5, 10.5)):
        late = 0.05 * i  # bias grows 0 -> 250 ms across window
        wins.append(_win([gs], [gs + 0.3], [gs + late], [gs + 0.3 + late]))
    diag = ea._build_position_diagnostic(wins, None)
    d = diag["tests"]["raw"]["drift"]
    assert d["systematic_drift_detected"] is True
    assert d["start_bias_slope_ms_per_s"] > 0


# --------------------------------------------------------------------------- #
# Counterfactual / lead-backing builders on synthetic windows
# --------------------------------------------------------------------------- #


def test_cf_builder_intact_vs_silence_movement() -> None:
    intact = [_win([0.0, 1.0], [0.4, 1.4], [0.0, 1.0], [0.4, 1.4])]
    silenced = [_win([0.0, 1.0], [0.4, 1.4], [0.5, 1.5], [0.9, 1.9])]
    cf = {name: [] for name in ea.CF_VARIANT_NAMES}
    cf["audio_silence"] = silenced
    out = ea._build_counterfactual_diagnostic(intact, cf)
    assert out["intact_raw"]["word"]["mae_ms"] == 0.0
    v = out["variants"]["audio_silence"]
    assert v["available"] is True
    assert v["headline"]["word"]["mae_ms"] == 500.0
    assert v["delta_vs_intact_raw"]["word_mae_ms"] == 500.0
    assert v["movement_vs_intact"]["start"]["median_abs_ms"] == 500.0
    assert out["variants"]["text_blank"]["available"] is False
    assert "information USE" in out["guardrail"]


def test_lead_backing_builder_small_n_and_slices() -> None:
    wins = [_win([0.0, 1.0], [1.2, 1.6], [0.0, 1.0], [1.2, 1.6], is_bg=[False, True])]
    lb = ea._build_lead_backing_diagnostic(wins, None, None)
    assert lb["raw"]["backing_slice"]["n_words"] == 1
    assert lb["raw"]["lead_slice"]["n_words"] == 1
    assert lb["legacy_decode"] is None
    assert "n=392" in lb["small_n_warning"] and "n=200" in lb["small_n_warning"]
    assert any("source-separated" in s for s in lb["cannot_test_without_separated_audio"])


def test_position_table_bin_edges_keep_quarter_second_label() -> None:
    # Regression: bin edges are seconds; %.1f would render 0.25s as "0.2".
    assert ea._fmt_s(0.25) == "0.25"
    assert ea._fmt_s(12.8) == "12.8"
    assert ea._fmt_ms(0.25) == "0.2"  # ms formatter unchanged (1-decimal)
    report = {
        "meta": {"checkpoint": "x", "checkpoint_epoch": 3, "n_windows_evaluated": 1,
                 "window_pack": "p", "seed": 42, "batch_size": 4, "amp": False},
        "position_diagnostic": ea._build_position_diagnostic([_win([0.1], [0.4], [0.1], [0.4])], None),
    }
    md = ea._render_position_markdown(report)
    assert "[0, 0.25]" in md
    assert "[0.0, 0.2]" not in md


def test_default_path_no_diagnostic_sections_without_flags() -> None:
    """Defaults stay off: flags are opt-in store_true/default None (parser)."""
    import inspect

    src = inspect.getsource(ea.main)
    assert '"--diagnose-position"' in src and '"--diagnose-counterfactuals"' in src
    assert "action=\"store_true\"" in src
    # renderers must not crash on a minimal synthetic report shape
    report = {
        "meta": {"checkpoint": "x", "checkpoint_epoch": 3, "n_windows_evaluated": 1,
                 "window_pack": "p", "seed": 42, "batch_size": 4, "amp": False},
        "position_diagnostic": ea._build_position_diagnostic([_win([0.1], [0.4], [0.1], [0.4])], None),
    }
    md = ea._render_position_markdown(report)
    assert "raw-only" in md.lower() or "Raw predictions" in md
    assert "legacy decode" in md.lower()
