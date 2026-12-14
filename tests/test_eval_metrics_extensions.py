"""Hand-verified tests for eval_metrics extensions (tiny5m boundary wave).

Every expected value below is computed by hand from the fixture numbers
in comments -- no expectation is derived by running the implementation.

Coverage:
* start/end/duration/center MAE, pooled and per slice, plus the
  sliceable per-word helper ``per_word_boundary_errors_ms``;
* orthographic letter classification (vowel/consonant/unknown) and
  first/last alphabetic letter extraction from word text;
* transition-conditional junction MAE: vowel->consonant,
  consonant->vowel, word->pause (gap > 300 ms), legato (gap < 50 ms),
  lead<->backing gold-overlap adjacencies -- incl. non-exclusivity of
  categories and strictness of both gap thresholds;
* MAE-by-confidence binned calibration and split-half validated
  calibration (track parity 0 fit / parity 1 eval, isotonic PAVA).

Word texts in fixtures are chosen so first/last alphabetic letters give the
intended vowel/consonant classes (e.g. "ta": first consonant, last vowel).
"""

from __future__ import annotations

import numpy as np
import pytest

from vey_lrc.eval_metrics import (
    CALIBRATION_BINS,
    LEGATO_GAP_S,
    PAUSE_GAP_S,
    binned_mae_calibration,
    classify_letter,
    per_word_boundary_errors_ms,
    split_half_mae_calibration,
    summarize_windows,
    track_split_parity,
    word_boundary_letter_classes,
)

# --------------------------------------------------------------------------- #
# (1) start / end / duration / center MAE
# --------------------------------------------------------------------------- #


def _split_fixture() -> dict:
    return dict(
        gold_start=np.array([0.0, 2.0, 4.0]),
        gold_end=np.array([1.0, 3.0, 4.25]),
        pred_start=np.array([0.125, 1.75, 4.5]),
        pred_end=np.array([1.125, 2.5, 4.75]),
        conf=np.array([0.9, 0.9, 0.9]),
        is_bg=np.array([False, False, False]),
        repeated=np.array([False, False, False]),
    )


def test_per_word_boundary_errors_hand_computed() -> None:
    win = _split_fixture()
    errs = per_word_boundary_errors_ms(
        win["gold_start"], win["gold_end"], win["pred_start"], win["pred_end"]
    )
    # W1: start 125, end 125, dur |1.000-1.000|=0, center |0.625-0.500|=125
    # W2: start 250, end 500, dur |0.750-1.000|=250, center |2.125-2.500|=375
    # W3: start 500, end 500, dur |0.250-0.250|=0,   center |4.625-4.125|=500
    assert errs["start_ms"].tolist() == pytest.approx([125.0, 250.0, 500.0])
    assert errs["end_ms"].tolist() == pytest.approx([125.0, 500.0, 500.0])
    assert errs["duration_ms"].tolist() == pytest.approx([0.0, 250.0, 0.0])
    assert errs["center_ms"].tolist() == pytest.approx([125.0, 375.0, 500.0])
    assert errs["word_ms"].tolist() == pytest.approx([125.0, 375.0, 500.0])
    # Sliceable per example: mask for W3 alone.
    mask = np.array([False, False, True])
    assert errs["duration_ms"][mask].tolist() == pytest.approx([0.0])
    assert errs["center_ms"][mask].tolist() == pytest.approx([500.0])


def test_per_word_errors_inverted_prediction() -> None:
    # gold [0,1], pred [0.5,0.25] (negative pred duration):
    # start 500, end 750, dur |-0.25-1.0|=1250, center |0.375-0.5|=125.
    errs = per_word_boundary_errors_ms([0.0], [1.0], [0.5], [0.25])
    assert errs["start_ms"].tolist() == pytest.approx([500.0])
    assert errs["end_ms"].tolist() == pytest.approx([750.0])
    assert errs["duration_ms"].tolist() == pytest.approx([1250.0])
    assert errs["center_ms"].tolist() == pytest.approx([125.0])
    assert errs["word_ms"].tolist() == pytest.approx([625.0])


def test_pooled_and_slice_duration_center_mae() -> None:
    result = summarize_windows([_split_fixture()])
    decomp = result["boundary_decomposition"]
    # start (125+250+500)/3, end (125+500+500)/3,
    # duration (0+250+0)/3, center (125+375+500)/3
    assert decomp["start"]["mae_ms"] == pytest.approx(875.0 / 3, abs=1e-3)
    assert decomp["end"]["mae_ms"] == pytest.approx(1125.0 / 3, abs=1e-3)
    assert decomp["duration"]["mae_ms"] == pytest.approx(250.0 / 3, abs=1e-3)
    assert decomp["duration"]["median_ms"] == 0.0
    assert decomp["duration"]["p90_ms"] == pytest.approx(200.0)
    assert decomp["center"]["mae_ms"] == pytest.approx(1000.0 / 3, abs=1e-3)

    all_slice = result["slices"]["all"]
    assert all_slice["duration"]["mae_ms"] == pytest.approx(250.0 / 3, abs=1e-3)
    assert all_slice["center"]["mae_ms"] == pytest.approx(1000.0 / 3, abs=1e-3)
    assert all_slice["start"]["mae_ms"] == pytest.approx(875.0 / 3, abs=1e-3)
    assert all_slice["end"]["mae_ms"] == pytest.approx(1125.0 / 3, abs=1e-3)

    # Short slice (gold dur < 300 ms): only W3 (0.25 s).
    short = result["slices"]["short_words_lt_300ms"]
    assert short["n_words"] == 1
    assert short["duration"]["mae_ms"] == 0.0
    assert short["center"]["mae_ms"] == pytest.approx(500.0)
    assert short["start"]["mae_ms"] == pytest.approx(500.0)
    assert short["word"]["mae_ms"] == pytest.approx(500.0)


# --------------------------------------------------------------------------- #
# (2a) orthographic boundary-letter classification helpers
# --------------------------------------------------------------------------- #


def test_classify_letter_hand_values() -> None:
    assert classify_letter("a") == "vowel"
    assert classify_letter("E") == "vowel"
    assert classify_letter("у") == "vowel"  # Cyrillic vowel letter
    assert classify_letter("t") == "consonant"
    assert classify_letter("b") == "consonant"
    assert classify_letter("7") == "unknown"
    assert classify_letter("!") == "unknown"
    assert classify_letter("") == "unknown"
    assert classify_letter(" ") == "unknown"


def test_word_boundary_letter_classes_hand_values() -> None:
    # "ta": first t (consonant), last a (vowel)
    assert word_boundary_letter_classes("ta") == ("consonant", "vowel")
    # leading/trailing punctuation skipped: only alphabetic content counts
    assert word_boundary_letter_classes("!!a!!") == ("vowel", "vowel")
    assert word_boundary_letter_classes("...") == ("unknown", "unknown")
    assert word_boundary_letter_classes("") == ("unknown", "unknown")
    assert word_boundary_letter_classes(None) == ("unknown", "unknown")
    assert word_boundary_letter_classes("123") == ("unknown", "unknown")
    # digits around letters are skipped inward
    assert word_boundary_letter_classes("7tat7") == ("consonant", "consonant")


# --------------------------------------------------------------------------- #
# (2b) transition-conditional MAE
# --------------------------------------------------------------------------- #


def _transition_fixture() -> dict:
    # Stored order: L0 L1 L2 L3 B0 B1. Boundary errors (ms):
    #   L0 start125 end125 | L1 start125 end250 | L2 start250 end0
    #   L3 start0 end125   | B0 start125 end0   | B1 start0 end0
    # Lead gaps: L0->L1 = 0.0 (legato, last=V first=C => vowel->consonant)
    #            L1->L2 = 0.5 (pause,  last=C first=V => consonant->vowel)
    #            L2->L3 = 0.0 (legato, last=V first=V => neither VC nor CV)
    # Backing gap: B0->B1 = 1.75 (pause; last=V first=V => neither)
    # Cross-stream gold order: L0,L1,B0,L2,L3,B1 -- L1/B0 overlap 0.25 s
    # (lead_backing_overlap); B0/L2 and L3/B1 are cross-stream disjoint.
    return dict(
        gold_start=np.array([0.0, 0.5, 1.5, 2.0, 0.75, 3.0]),
        gold_end=np.array([0.5, 1.0, 2.0, 2.5, 1.25, 3.5]),
        pred_start=np.array([0.125, 0.625, 1.25, 2.0, 0.875, 3.0]),
        pred_end=np.array([0.375, 1.25, 2.0, 2.375, 1.25, 3.5]),
        conf=np.array([0.9] * 6),
        is_bg=np.array([False, False, False, False, True, True]),
        repeated=np.array([False] * 6),
        word_texts=np.array(
            [
                "ta",  # L0: first C, last V
                "tat",  # L1: first C, last C
                "aa",  # L2: first V, last V
                "at",  # L3: first V, last C
                "aa",  # B0: first V, last V
                "aa",  # B1: first V, last V
            ],
            dtype=object,
        ),
    )


def test_transition_categories_hand_computed() -> None:
    assert PAUSE_GAP_S == 0.30
    assert LEGATO_GAP_S == 0.05
    result = summarize_windows([_transition_fixture()])
    tr = result["transitions"]

    vc = tr["vowel_to_consonant"]  # L0->L1 only: errors [end125, start125]
    assert vc["n_pairs"] == 1 and vc["n_boundaries"] == 2
    assert vc["boundary"]["mae_ms"] == pytest.approx(125.0)
    assert vc["prev_end_mae_ms"] == pytest.approx(125.0)
    assert vc["next_start_mae_ms"] == pytest.approx(125.0)

    cv = tr["consonant_to_vowel"]  # L1->L2 only: [end250, start250]
    assert cv["n_pairs"] == 1
    assert cv["boundary"]["mae_ms"] == pytest.approx(250.0)

    pause = tr["word_to_pause"]  # L1->L2 [250,250] + B0->B1 [0,0]
    assert pause["n_pairs"] == 2 and pause["n_boundaries"] == 4
    assert pause["boundary"]["mae_ms"] == pytest.approx(125.0)
    assert pause["prev_end_mae_ms"] == pytest.approx(125.0)
    assert pause["next_start_mae_ms"] == pytest.approx(125.0)

    legato = tr["legato"]  # L0->L1 [125,125] + L2->L3 [0,0]
    assert legato["n_pairs"] == 2
    assert legato["boundary"]["mae_ms"] == pytest.approx(62.5)

    lb = tr["lead_backing_overlap"]  # L1->B0: [end250, start125]
    assert lb["n_pairs"] == 1
    assert lb["boundary"]["mae_ms"] == pytest.approx(187.5)
    assert lb["prev_end_mae_ms"] == pytest.approx(250.0)
    assert lb["next_start_mae_ms"] == pytest.approx(125.0)

    # Definitions state the thresholds (default pause 0.3 s, legato 0.05 s).
    assert "0.3" in result["definitions"]["word_to_pause"]
    assert "0.05" in result["definitions"]["legato_transition"]


def test_transitions_without_word_texts_pause_only() -> None:
    # No word_texts: vowel/consonant categories empty, pause computed.
    win = dict(
        gold_start=np.array([0.0, 1.0]),
        gold_end=np.array([0.5, 1.5]),
        pred_start=np.array([0.125, 1.125]),
        pred_end=np.array([0.625, 1.625]),
        conf=np.array([0.5, 0.5]),
        is_bg=np.array([False, False]),
        repeated=np.array([False, False]),
    )
    tr = summarize_windows([win])["transitions"]
    assert tr["vowel_to_consonant"]["n_pairs"] == 0
    assert tr["vowel_to_consonant"]["boundary"]["mae_ms"] is None
    assert tr["consonant_to_vowel"]["n_pairs"] == 0
    # gap = 1.0-0.5 = 0.5 > 0.30 -> pause; errors [125, 125]
    assert tr["word_to_pause"]["n_pairs"] == 1
    assert tr["word_to_pause"]["boundary"]["mae_ms"] == pytest.approx(125.0)
    assert tr["legato"]["n_pairs"] == 0


def test_transition_gap_thresholds_are_strict() -> None:
    # Dyadic thresholds so "exactly at threshold" is exact in binary:
    # legato_gap=1/16=0.0625, pause_gap=5/16=0.3125.
    win = dict(
        gold_start=np.array([0.0, 1.0625, 2.3125, 3.03125, 4.5]),
        gold_end=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        pred_start=np.array([0.0, 1.0625, 2.3125, 3.03125, 4.5]),
        pred_end=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        conf=np.array([0.5] * 5),
        is_bg=np.array([False] * 5),
        repeated=np.array([False] * 5),
    )
    # gaps: 0.0625 (==legato thr, NOT legato), 0.3125 (==pause thr, NOT pause),
    #       0.03125 (<legato, legato), 0.5 (>pause, pause)
    tr = summarize_windows(
        [win], legato_gap_s=0.0625, pause_gap_s=0.3125
    )["transitions"]
    assert tr["legato"]["n_pairs"] == 1
    assert tr["word_to_pause"]["n_pairs"] == 1


def test_transition_word_texts_boundary_letters() -> None:
    # prev "ta": last letter a (vowel); next "tt": first letter t (consonant)
    # => vowel->consonant counts once.
    win = dict(
        gold_start=np.array([0.0, 1.0]),
        gold_end=np.array([1.0, 2.0]),
        pred_start=np.array([0.0, 1.0]),
        pred_end=np.array([1.0, 2.0]),
        conf=np.array([0.5, 0.5]),
        is_bg=np.array([False, False]),
        repeated=np.array([False, False]),
        word_texts=np.array(["ta", "tt"], dtype=object),
    )
    tr = summarize_windows([win])["transitions"]
    assert tr["vowel_to_consonant"]["n_pairs"] == 1
    assert tr["consonant_to_vowel"]["n_pairs"] == 0


# --------------------------------------------------------------------------- #
# (3) MAE calibration: binned empirical + split-half validation
# --------------------------------------------------------------------------- #


def test_track_split_parity_hand_values() -> None:
    assert track_split_parity(0) == 0
    assert track_split_parity(1) == 1
    assert track_split_parity(2) == 0
    assert track_split_parity(3) == 1
    assert track_split_parity(np.int64(4)) == 0
    assert track_split_parity("4") == 0
    assert track_split_parity("5") == 1
    # Non-numeric ids: deterministic, in {0,1}, stable across calls.
    p1 = track_split_parity("track-alpha")
    assert p1 in (0, 1)
    assert track_split_parity("track-alpha") == p1


def test_binned_mae_calibration_hand_values() -> None:
    table = binned_mae_calibration([0.25, 0.75], [100.0, 300.0], calibration_bins=2)
    assert table[0]["n"] == 1
    assert table[0]["mean_conf"] == pytest.approx(0.25)
    assert table[0]["empirical_mae_ms"] == pytest.approx(100.0)
    assert table[1]["n"] == 1
    assert table[1]["empirical_mae_ms"] == pytest.approx(300.0)
    empty = binned_mae_calibration([0.1], [50.0], calibration_bins=3)
    assert empty[1]["n"] == 0
    assert empty[1]["empirical_mae_ms"] is None


def test_split_half_calibration_hand_computed() -> None:
    # bins=2. Fit (parity0 tracks 0,2): bin0 errs [100,300] -> 200;
    # bin1 errs [0,100] -> 50. Already non-increasing, isotonic no-op.
    # Eval (parity1 tracks 1,3): bin0 [100,300] -> 200 (pred 200, err 0);
    # bin1 [50,150] -> 100 (pred 50, abs err 50).
    res = split_half_mae_calibration(
        conf=[0.25, 0.25, 0.75, 0.75, 0.25, 0.25, 0.75, 0.75],
        word_err_ms=[100.0, 300.0, 0.0, 100.0, 100.0, 300.0, 50.0, 150.0],
        track_ids=[0, 0, 2, 2, 1, 1, 3, 3],
        calibration_bins=2,
    )
    assert res["fit_n_words"] == 4 and res["eval_n_words"] == 4
    assert res["fit_n_tracks"] == 2 and res["eval_n_tracks"] == 2
    b0, b1 = res["bins"]
    assert b0["fit_empirical_mae_ms"] == pytest.approx(200.0)
    assert b0["fit_isotonic_mae_ms"] == pytest.approx(200.0)
    assert b0["eval_empirical_mae_ms"] == pytest.approx(200.0)
    assert b0["predicted_mae_ms"] == pytest.approx(200.0)
    assert b0["abs_binned_error_ms"] == pytest.approx(0.0)
    assert b1["fit_empirical_mae_ms"] == pytest.approx(50.0)
    assert b1["eval_empirical_mae_ms"] == pytest.approx(100.0)
    assert b1["predicted_mae_ms"] == pytest.approx(50.0)
    assert b1["abs_binned_error_ms"] == pytest.approx(50.0)
    # weighted binned: (2*0 + 2*50)/4 = 25
    assert res["mean_abs_binned_calibration_error_ms"] == pytest.approx(25.0)
    # per-word: |200-100|,|200-300|,|50-50|,|50-150| -> (100+100+0+100)/4 = 75
    assert res["per_word_mean_abs_calibration_error_ms"] == pytest.approx(75.0)
    # overall eval empirical (100+300+50+150)/4=150, predicted (200+200+50+50)/4=125
    assert res["eval_overall_empirical_mae_ms"] == pytest.approx(150.0)
    assert res["eval_overall_predicted_mae_ms"] == pytest.approx(125.0)
    assert res["eval_overall_signed_error_ms"] == pytest.approx(-25.0)


def test_split_half_isotonic_pools_nonmonotone_fit() -> None:
    # Fit raw bin MAEs [50, 200] increase with confidence (violation of
    # non-increasing) -> PAVA pools both to weighted mean 125.
    res = split_half_mae_calibration(
        conf=[0.25, 0.75, 0.25, 0.75],
        word_err_ms=[50.0, 200.0, 125.0, 125.0],
        track_ids=[0, 2, 1, 3],
        calibration_bins=2,
    )
    assert res["bins"][0]["fit_empirical_mae_ms"] == pytest.approx(50.0)
    assert res["bins"][1]["fit_empirical_mae_ms"] == pytest.approx(200.0)
    assert res["bins"][0]["fit_isotonic_mae_ms"] == pytest.approx(125.0)
    assert res["bins"][1]["fit_isotonic_mae_ms"] == pytest.approx(125.0)
    assert res["mean_abs_binned_calibration_error_ms"] == pytest.approx(0.0)
    assert res["per_word_mean_abs_calibration_error_ms"] == pytest.approx(0.0)


def test_split_half_empty_fit_bin_interpolated() -> None:
    # bins=3: fit has only bin0 (err100) and bin2 (err0); eval word in bin1
    # (err150) -> predicted = midpoint interpolation (100+0)/2 = 50.
    res = split_half_mae_calibration(
        conf=[0.1, 0.9, 0.5],
        word_err_ms=[100.0, 0.0, 150.0],
        track_ids=[0, 2, 1],
        calibration_bins=3,
    )
    mid = res["bins"][1]
    assert mid["n_fit"] == 0
    assert mid["fit_empirical_mae_ms"] is None
    assert mid["fit_isotonic_mae_ms"] is None
    assert mid["predicted_mae_ms"] == pytest.approx(50.0)
    assert mid["eval_empirical_mae_ms"] == pytest.approx(150.0)
    assert mid["abs_binned_error_ms"] == pytest.approx(100.0)
    assert res["mean_abs_binned_calibration_error_ms"] == pytest.approx(100.0)
    assert res["eval_overall_signed_error_ms"] == pytest.approx(-100.0)


def test_split_half_via_summarize_windows_track_ids() -> None:
    # bins=2. Fit window (track 0): conf .25 err100, conf .75 err0
    #   -> fit bins [100, 0] (non-increasing, no pooling).
    # Eval window (track 1): conf .25 err300, conf .75 err50
    #   -> bin0 emp300 pred100 (abs200); bin1 emp50 pred0 (abs50).
    fit_win = dict(
        gold_start=np.array([0.0, 2.0]),
        gold_end=np.array([1.0, 3.0]),
        pred_start=np.array([0.1, 2.0]),
        pred_end=np.array([1.1, 3.0]),
        conf=np.array([0.25, 0.75]),
        is_bg=np.array([False, False]),
        repeated=np.array([False, False]),
        track_id=0,
    )
    eval_win = dict(
        gold_start=np.array([0.0, 2.0]),
        gold_end=np.array([1.0, 3.0]),
        pred_start=np.array([0.3, 2.05]),
        pred_end=np.array([1.3, 3.05]),
        conf=np.array([0.25, 0.75]),
        is_bg=np.array([False, False]),
        repeated=np.array([False, False]),
        track_id=1,
    )
    result = summarize_windows([fit_win, eval_win], calibration_bins=2)
    sh = result["mae_calibration_split_half"]
    assert sh["split_unit"] == "track"
    assert sh["fit_n_words"] == 2 and sh["eval_n_words"] == 2
    assert sh["bins"][0]["abs_binned_error_ms"] == pytest.approx(200.0)
    assert sh["bins"][1]["abs_binned_error_ms"] == pytest.approx(50.0)
    assert sh["mean_abs_binned_calibration_error_ms"] == pytest.approx(125.0)
    assert sh["per_word_mean_abs_calibration_error_ms"] == pytest.approx(125.0)
    assert sh["eval_overall_empirical_mae_ms"] == pytest.approx(175.0)
    assert sh["eval_overall_predicted_mae_ms"] == pytest.approx(50.0)
    # Existing calibration table gained the MAE alias, values unchanged.
    assert result["confidence_calibration"][0]["empirical_mae_ms"] == pytest.approx(
        (100.0 + 300.0) / 2
    )
    assert len(result["confidence_calibration"]) == 2


def test_split_half_window_fallback_labelled() -> None:
    result = summarize_windows([_split_fixture()])
    sh = result["mae_calibration_split_half"]
    assert sh["split_unit"] == "window_index_fallback"
    assert "leaky" in sh["split_unit_note"]
    # Mixed presence (one window with track_id, one without) also falls back.
    mixed = summarize_windows([_split_fixture(), {**_split_fixture(), "track_id": 0}])
    assert mixed["mae_calibration_split_half"]["split_unit"] == "window_index_fallback"


def test_empty_windows_extensions() -> None:
    result = summarize_windows([])
    assert result["boundary_decomposition"]["duration"]["mae_ms"] is None
    assert result["boundary_decomposition"]["center"]["mae_ms"] is None
    assert result["slices"]["all"]["duration"]["mae_ms"] is None
    for cat in (
        "vowel_to_consonant",
        "consonant_to_vowel",
        "word_to_pause",
        "legato",
        "lead_backing_overlap",
    ):
        entry = result["transitions"][cat]
        assert entry["n_pairs"] == 0
        assert entry["boundary"]["mae_ms"] is None
    sh = result["mae_calibration_split_half"]
    assert sh["fit_n_words"] == 0 and sh["eval_n_words"] == 0
    assert sh["mean_abs_binned_calibration_error_ms"] is None
    assert len(sh["bins"]) == CALIBRATION_BINS
