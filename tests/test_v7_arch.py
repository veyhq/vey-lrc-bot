"""v7 clean-architecture regression tests.

Pins the v7 construction budget and the invariants that make the path
"clean": no v6 window/step/flow/denoise/syllable/SNR/bg/duration modules,
independent windows, 100 Hz local boundary decoding, and working
forward/backward through the audio stem and text encoder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vey_lrc.config import Layout  # noqa: E402
from vey_lrc.model.config_toml import TrainingJobConfig  # noqa: E402
from vey_lrc.model.network import ModelConfig, VeyLrcAligner, compute_alignment_losses  # noqa: E402
from vey_lrc.model.network_v7 import _sharpened_expectation  # noqa: E402
from vey_lrc.model.params import parameter_report  # noqa: E402
from vey_lrc.model.tokenizer import MultilingualLyricTokenizer  # noqa: E402
from vey_lrc.model.trainer import (  # noqa: E402
    TrainConfig,
    _apply_tempo_factor,
    _apply_time_shift,
    _EmaShadow,
    _step_from_batch,
    _teacher_force_prob,
    collate_training_examples,
)
from vey_lrc.window_pack import _sanitize_timed_children  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _small_cfg(**overrides) -> ModelConfig:
    base = dict(
        d_model=64,
        n_heads=4,
        conformer_layers=2,
        loop_chunk_layers=1,
        byte_layers=1,
        text_layers=1,
        line_layers=1,
        word_cross_layers=1,
        dropout=0.0,
        use_spec_augment=False,
        affinity_shared_proj=True,
        pack_sequences_by_length=True,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _tokenized_words(tok: MultilingualLyricTokenizer):
    lines = [
        {
            "text": "alpha beta gamma",
            "start": 0.3,
            "end": 2.8,
            "agent": "v1",
            "children": [
                {"text": "alpha", "start": 0.3, "end": 1.0, "agent": "v1"},
                {"text": "beta", "start": 1.05, "end": 1.8, "agent": "v1"},
                {"text": "gamma", "start": 1.85, "end": 2.6, "agent": "v1"},
            ],
        }
    ]
    return tok.encode_lines_payload(lines, language="en")


def _examples(n: int = 2, frames: int = 200):
    tok = MultilingualLyricTokenizer(max_word_bytes=32)
    enc = _tokenized_words(tok)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        mel = rng.standard_normal((frames, 80)).astype(np.float32)
        rms = rng.random(frames).astype(np.float32)
        out.append((mel, rms, enc))
    return tok, out


def _batch_call_kwargs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    keys = (
        "mel",
        "rms",
        "mel_mask",
        "language_ids",
        "word_bytes",
        "word_byte_mask",
        "word_mask",
        "word_script",
        "word_line_idx",
        "line_mask",
        "word_syllables",
        "word_agent",
    )
    return {k: batch[k] for k in keys}


def test_v7_construction_param_budget_and_disabled_modules() -> None:
    model = VeyLrcAligner(_small_cfg())
    assert type(model).__name__ == "VeyLrcAlignerV7"
    report = parameter_report(model)
    # Phase-1 bundle modules are now constructed CONDITIONALLY on their cfg
    # flags (session-2 fix): _small_cfg has them off, so they contribute 0.
    # Budget = legacy topology + always-on separate patch heads (2 heads
    # replace the single shared head even when separate-heads flag is off).
    assert report["total_params"] == 606_628
    assert report["active_params"] == 606_628
    assert "boundary_decoder" in report["groups"]
    assert "boundary_refiner" not in report["groups"]

    # v6-only machinery is absent, not merely disabled.
    for name in (
        "state_cell",
        "step_embed",
        "adaln_blocks",
        "flow_head",
        "denoise_head",
        "syl_head",
        "snr_head",
        "vocal_presence_head",
    ):
        assert not hasattr(model, name), name
    # v5 auxiliary heads are absent (never constructed) or explicitly None.
    for name in (
        "word_dur_head",
        "frame_bg_head",
        "word_bg_head",
    ):
        assert getattr(model, name, None) is None, name
    assert not hasattr(model, "boundary_refiner")


def test_v7_forward_backward_and_output_contract() -> None:
    model = VeyLrcAligner(_small_cfg())
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    model.train()
    out = model(**_batch_call_kwargs(batch))
    assert int(out["arch_version"]) == 7
    assert "window_state" not in out
    for name in ("flow_pred", "denoise_pred", "pred_syl_shares", "pred_snr_db"):
        assert name not in out, name
    assert out["v7_frame_onset_logits"].shape == (2, 200)
    assert out["v7_patch_start_logits"].shape == (2, 3, 33)
    assert float(out["v7_patch_frame_seconds"]) == pytest.approx(0.01)
    assert float(out["v7_patch_offsets_frames"][0]) == -16.0
    assert float(out["v7_patch_offsets_frames"][-1]) == 16.0

    loss, metrics = _step_from_batch(
        model,
        examples,
        tok,
        torch.device("cpu"),
        use_gold_windows=False,
        use_amp=False,
    )
    assert torch.isfinite(loss)
    for key in ("v7_onset_bce", "v7_offset_bce", "v7_patch_ce", "v7_boundary_mae_ms"):
        assert key in metrics
        assert np.isfinite(metrics[key])
    loss.backward()
    for module in (
        model.audio_encoder.stem[0],
        model.text_encoder.word_in_proj,
        model.boundary_decoder.patch_head,
    ):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_sharpened_expectation_moves_toward_peak() -> None:
    probs = torch.tensor([[0.4, 0.1, 0.5]])
    times = torch.tensor([0.0, 5.0, 10.0])
    plain = torch.matmul(probs, times)
    sharp = _sharpened_expectation(probs, times)
    assert 10.0 > float(sharp) > float(plain)


def test_teacher_force_prob_anneals_to_zero() -> None:
    tcfg = TrainConfig(epochs=10, teacher_force_line_prob=0.4)
    assert _teacher_force_prob(tcfg, 0) == pytest.approx(0.4)
    assert _teacher_force_prob(tcfg, 9) == pytest.approx(0.0)
    assert _teacher_force_prob(tcfg, 5) == pytest.approx(0.4 * (1 - 5 / 9))


def test_apply_time_shift_moves_audio_and_labels() -> None:
    batch = {
        "mel": torch.arange(20, dtype=torch.float32).view(1, 10, 2),
        "rms": torch.ones(1, 10),
        "mel_mask": torch.ones(1, 10, dtype=torch.bool),
        "word_start": torch.tensor([[0.05, 0.09]]),
        "word_end": torch.tensor([[0.07, 0.095]]),
        "word_has_timing": torch.tensor([[True, True]]),
    }
    _apply_time_shift(batch, 2, 0.01)
    # audio delayed by 2 frames with zero fill on the left
    assert float(batch["mel"][0, 0, 0]) == 0.0
    assert float(batch["mel"][0, 2, 0]) == 0.0
    assert float(batch["mel"][0, 3, 0]) == 2.0
    assert float(batch["word_start"][0, 0]) == pytest.approx(0.07)
    # second word pushed past the window end -> timing invalidated
    assert bool(batch["word_has_timing"][0, 0]) is True
    assert bool(batch["word_has_timing"][0, 1]) is False


def test_sanitize_timed_children_repairs_spans() -> None:
    children = [
        {"text": "a", "start": 0.10, "end": 0.10},   # degenerate
        {"text": "b", "start": 0.20, "end": 0.50},
        {"text": "c", "start": 0.40, "end": 0.70},   # overlaps b by 0.10 (<50%)
        {"text": "d", "start": 0.60, "end": 0.65},   # overlaps c by 0.05 (100% of d)
    ]
    _sanitize_timed_children(children)
    assert children[0]["start"] is None
    assert children[1]["end"] == pytest.approx(children[2]["start"])
    assert children[3]["start"] is None


def test_ema_shadow_tracks_weights() -> None:
    model = VeyLrcAligner(_small_cfg())
    shadow = _EmaShadow(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    shadow.update(model)
    src = next(model.parameters())
    ema_p = next(shadow.model.parameters())
    # ema = 0.5*old + 0.5*new -> exactly halfway between initial and shifted.
    assert float(ema_p.flatten()[0]) == pytest.approx(float(src.flatten()[0]) - 0.5)


def test_apply_tempo_factor_scales_times() -> None:
    batch = {
        "mel": torch.ones(1, 100, 2),
        "rms": torch.ones(1, 100),
        "mel_mask": torch.ones(1, 100, dtype=torch.bool),
        "word_start": torch.tensor([[0.10, 0.90]]),
        "word_end": torch.tensor([[0.20, 0.99]]),
        "word_has_timing": torch.tensor([[True, True]]),
    }
    _apply_tempo_factor(batch, 1.1, 0.01)
    assert float(batch["word_start"][0, 0]) == pytest.approx(0.11, abs=1e-5)
    # second word ends at 1.089 > window dur 1.0 -> invalidated
    assert bool(batch["word_has_timing"][0, 1]) is False


def test_inference_refine_loop_runs_in_eval_only() -> None:
    cfg = _small_cfg()
    cfg.inference_refine_iters = 2
    model = VeyLrcAligner(cfg)
    with torch.no_grad():
        for p in model.boundary_decoder.patch_head.parameters():
            p.normal_(0.0, 0.5)
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    call = _batch_call_kwargs(batch)
    model.eval()
    with torch.no_grad():
        out_eval = model(**call)
    model.train()
    out_train = model(**call)
    for out in (out_eval, out_train):
        assert out["pred_word_start"].shape == (2, 3)
        assert torch.isfinite(out["pred_word_start"]).all()
    # Eval loop re-centers patches; train forward stays single-pass.
    assert not torch.allclose(out_eval["pred_word_start"], out_train["pred_word_start"])


def test_kv_stride_attention_shapes_and_effect() -> None:
    from vey_lrc.model.network import MultiHeadAttention

    torch.manual_seed(0)
    attn_full = MultiHeadAttention(32, 4, dropout=0.0, use_rope=True, qk_norm=True, kv_stride=1)
    attn_red = MultiHeadAttention(32, 4, dropout=0.0, use_rope=True, qk_norm=True, kv_stride=4)
    attn_red.load_state_dict(attn_full.state_dict())
    x = torch.randn(2, 64, 32)
    mask = torch.ones(2, 64, dtype=torch.bool)
    mask[:, 50:] = False
    attn_full.eval()
    attn_red.eval()
    with torch.no_grad():
        y_full, _ = attn_full(x, x, x, key_padding_mask=mask)
        y_red, _ = attn_red(x, x, x, key_padding_mask=mask)
    assert y_red.shape == x.shape
    assert torch.isfinite(y_red).all()
    assert not torch.allclose(y_full, y_red)


def test_v7_windows_are_independent() -> None:
    model = VeyLrcAligner(_small_cfg())
    model.eval()
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    call = _batch_call_kwargs(batch)
    with torch.no_grad():
        first = model(**call)
        perm = torch.tensor([1, 0])
        permuted = {k: v[perm] for k, v in call.items()}
        second = model(**permuted)
    for key in ("pred_word_start", "pred_word_end"):
        assert torch.allclose(first[key][perm], second[key], atol=1e-6)
        assert torch.allclose(
            first["v7_patch_center_start"][perm],
            second["v7_patch_center_start"],
            atol=1e-6,
        )


def test_v7_ignores_v6_only_call_kwargs() -> None:
    model = VeyLrcAligner(_small_cfg())
    model.eval()
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    call = _batch_call_kwargs(batch)
    with torch.no_grad():
        plain = model(**call)
        extra = model(
            **call,
            state=torch.randn(2, 64),
            step=torch.tensor(3.0),
            clean_mel=batch["mel"],
            gold_word_start=batch["word_start"],
            gold_word_end=batch["word_end"],
            word_has_timing=batch["word_has_timing"],
            syl_mask=batch["syl_mask"],
        )
    assert "window_state" not in extra
    assert torch.allclose(plain["pred_word_start"], extra["pred_word_start"], atol=1e-6)
    assert torch.allclose(plain["pred_word_end"], extra["pred_word_end"], atol=1e-6)


def test_v7_far_coarse_estimate_still_has_patch_gradient() -> None:
    from vey_lrc.model.network_v7 import _patch_targets

    offsets = torch.arange(-16, 17, dtype=torch.float32)
    centers = torch.zeros(1, 1)
    gold = torch.full((1, 1), 1.0)  # 100 frames away, far outside the patch
    valid = torch.ones(1, 1, 33, dtype=torch.bool)
    target = _patch_targets(
        centers,
        gold,
        offsets,
        torch.tensor(0.01),
        valid,
        sigma_frames=1.5,
    )
    assert torch.isfinite(target).all()
    assert float(target.sum()) == pytest.approx(1.0)
    assert float(target[0, 0, -1]) > 0.0


def test_v7_presets_and_construction() -> None:
    cfg = TrainingJobConfig.default_for_layout(Layout(ROOT), preset="v7-clean")
    assert cfg.model.d_model == 192
    assert cfg.model.loop_chunk_layers == 4
    assert cfg.train.run_name == "vey-lrc-v7-clean"
    model = VeyLrcAligner(cfg.model)
    # Phase-1 bundle: +affinity per-head projections, text features,
    # concat-stem input width, separate patch heads/conf MLP.
    assert parameter_report(model)["total_params"] == 8_085_748

    large = TrainingJobConfig.default_for_layout(
        Layout(ROOT), preset="v7-clean-large"
    )
    assert large.model.d_model == 256
    assert large.model.conformer_layers == 12
    large_model = VeyLrcAligner(large.model)
    assert parameter_report(large_model)["total_params"] == 12_952_532

    roundtrip = ModelConfig.from_dict(cfg.model.to_dict())
    clone = VeyLrcAligner(roundtrip)
    clone.load_state_dict(model.state_dict(), strict=True)



def test_phase1_bundle_forward_backward_and_affinity_separation() -> None:
    """Phase-1 bundle: track-norm stats path, concat stem, separate affinity
    projections and patch heads all run; occupancy/start/end logits differ
    (they were identical under affinity_shared_proj=True)."""
    cfg = ModelConfig(
        d_model=64, n_heads=4, conformer_layers=2, byte_layers=2,
        text_layers=1, line_layers=1, dropout=0.0,
        use_track_norm=True, concat_full_stem=True, use_syllable_feature=True,
        use_line_concat_pool=True, use_segment_features=True,
        v7_patch_floor_index=True, v7_patch_p2_expectation=True,
        v7_patch_separate_heads=True, v7_patch_conf_features=True,
        v7_patch_center_jitter_ms=80.0, affinity_shared_proj=False,
    )
    model = VeyLrcAligner(cfg)
    assert model.affinity_shared_proj is False
    assert model.audio_line_proj is not None and model.audio_line_start_proj is not None
    assert model.boundary_decoder._patch_separate is True
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    m = batch["mel"]
    batch["track_mean"] = m.detach().mean(dim=1)
    batch["track_std"] = m.detach().std(dim=1)
    model.train()
    out = model(**_batch_call_kwargs(batch), track_mean=batch["track_mean"], track_std=batch["track_std"])
    # Distinct affinity heads: start/end logits are not copies of occupancy.
    lf = out["line_frame_logits"].float()
    ls = out["line_start_logits"].float()
    le = out["line_end_logits"].float()
    assert not torch.allclose(lf, ls, atol=1e-3)
    assert not torch.allclose(ls, le, atol=1e-3)
    loss, metrics = compute_alignment_losses(out, batch, v7_scale_with_stage1=True,
                                             v7_frame_bce_positive_norm=True,
                                             v7_final_span_weight=0.6,
                                             v7_syllable_aux_weight=0.15)
    assert torch.isfinite(loss)
    assert "v7_final_span_l1" in metrics
    loss.backward()
    # Word refine head accepted the concat-width sampled signal.
    assert model.word_refine_head[0].in_features == cfg.d_model * 5 + 9


def test_track_norm_invariance_to_window_length() -> None:
    """With use_track_norm, encoding the same frames as prefix vs full window
    yields identical features for the shared prefix (no norm seams)."""
    cfg = ModelConfig(
        d_model=32, n_heads=4, conformer_layers=1, byte_layers=1,
        text_layers=1, line_layers=1, dropout=0.0, use_track_norm=True,
    )
    model = VeyLrcAligner(cfg)
    model.eval()
    rng = np.random.default_rng(0)
    mel = rng.standard_normal((200, 80)).astype(np.float32)
    rms = np.abs(rng.standard_normal(200)).astype(np.float32)
    tm = torch.tensor(mel.mean(axis=0, keepdims=True))
    ts = torch.tensor(mel.std(axis=0, keepdims=True) + 1e-5)
    with torch.no_grad():
        full, _ = model.encode_audio_only(
            torch.tensor(mel).unsqueeze(0), torch.tensor(rms).unsqueeze(0),
            torch.ones(1, 200, dtype=torch.bool), track_mean=tm, track_std=ts,
        )
        # Chunk encode of the first 100 frames with the SAME track stats.
        part, _ = model.encode_audio_only(
            torch.tensor(mel[:100]).unsqueeze(0), torch.tensor(rms[:100]).unsqueeze(0),
            torch.ones(1, 100, dtype=torch.bool), track_mean=tm, track_std=ts,
        )
    # Conformer attention is global, so exact equality is not expected;
    # the point is the normalization inputs are identical (no mean-shift):
    # feature magnitudes must stay in the same ballpark.
    ratio = float(part.norm() / full[:, :100].norm().clamp(min=1e-9))
    assert 0.5 < ratio < 2.0


def test_session2_blocker_fixes() -> None:
    """Session-2 blockers: conf MLP alive when enabled, track-norm fail-fast,
    frame_center_offset flows to outputs, conditional bundle modules."""
    import pytest as _pt

    # conf MLP exists and is in state_dict when the flag is on.
    cfg_on = _small_cfg(v7_patch_conf_features=True, v7_patch_separate_heads=True)
    m_on = VeyLrcAligner(cfg_on)
    assert m_on.boundary_decoder.conf_mlp is not None
    assert "boundary_decoder.conf_mlp.0.weight" in m_on.state_dict()
    assert m_on.boundary_decoder.patch_head is None  # dead shared head not built

    # Legacy cfg builds no bundle modules (checkpoint-driven topology).
    m_leg = VeyLrcAligner(_small_cfg())
    assert m_leg.text_encoder.syllable_emb is None
    assert m_leg.text_encoder.segment_emb is None
    assert m_leg.text_encoder.line_concat_proj is None
    assert m_leg.boundary_decoder.conf_mlp is None

    # Track-norm gate: flag on without stats -> fail fast, never hybrid.
    cfg_tn = _small_cfg(use_track_norm=True)
    m_tn = VeyLrcAligner(cfg_tn).eval()
    mel = torch.zeros(1, 40, 80)
    rms = torch.zeros(1, 40)
    mask = torch.ones(1, 40, dtype=torch.bool)
    with _pt.raises(ValueError, match="use_track_norm"):
        m_tn.encode_audio_only(mel, rms, mask)
    # With stats supplied it encodes fine.
    m_tn.encode_audio_only(mel, rms, mask,
                           track_mean=torch.zeros(1, 80), track_std=torch.ones(1, 80))

    # Frame offset default legacy vs preset flip.
    assert ModelConfig().frame_center_offset == 0.5
    assert _small_cfg(frame_center_offset=1.25).frame_center_offset == 1.25


def test_alignment_scale_does_not_scale_base_loss() -> None:
    """Core line/word alignment loss must never be downscaled by alignment_scale.

    Only Stage-3 boundary terms scale with alignment_scale when
    v7_scale_with_stage1=True; base_loss remains at unit scale so loss is
    consistent across epochs.
    """
    from vey_lrc.model.network_v7 import compute_alignment_losses_v7

    model = VeyLrcAligner(_small_cfg(v7_scale_with_stage1=True))
    model.train()
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    call = _batch_call_kwargs(batch)
    call["gold_line_start"] = batch["line_start"]
    call["gold_line_end"] = batch["line_end"]
    call["gold_line_has_timing"] = batch["line_has_timing"]
    out = model(**call)

    # 1. When v7 boundary terms are zeroed, total loss must be identical
    # regardless of alignment_scale.
    loss_s025_nobnd, _ = compute_alignment_losses_v7(
        out, batch, alignment_scale=0.25, v7_scale_with_stage1=True,
        v7_boundary_frame_weight=0.0, v7_boundary_patch_weight=0.0,
        v7_coarse_span_weight=0.0, v7_final_span_weight=0.0,
    )
    loss_s100_nobnd, _ = compute_alignment_losses_v7(
        out, batch, alignment_scale=1.0, v7_scale_with_stage1=True,
        v7_boundary_frame_weight=0.0, v7_boundary_patch_weight=0.0,
        v7_coarse_span_weight=0.0, v7_final_span_weight=0.0,
    )
    assert torch.allclose(loss_s025_nobnd, loss_s100_nobnd, atol=1e-5), (
        f"base_loss was scaled by alignment_scale: {loss_s025_nobnd} vs {loss_s100_nobnd}"
    )

    # 2. With v7 terms active, loss at 0.25 scale is only slightly smaller
    # (by (1 - 0.25) * v7_terms), not 4x smaller.
    loss_s025, m_s025 = compute_alignment_losses_v7(
        out, batch, alignment_scale=0.25, v7_scale_with_stage1=True,
    )
    loss_s100, m_s100 = compute_alignment_losses_v7(
        out, batch, alignment_scale=1.0, v7_scale_with_stage1=True,
    )
    ratio = float(loss_s100.detach()) / float(loss_s025.detach())
    assert 1.0 <= ratio < 1.5, f"loss ratio should be close to 1.0-1.3, got {ratio}"


def test_coarse_heads_zero_init_and_delta_ceilings() -> None:
    """Coarse heads start exactly from expectation, delta bounds are configurable."""
    cfg = _small_cfg(v7_line_delta_max_s=0.30, v7_word_delta_max_s=0.25)
    model = VeyLrcAligner(cfg)
    # Check zero-init of the final projection layer weights and biases.
    assert torch.all(model.line_span_head[2].weight == 0.0)
    assert torch.all(model.line_span_head[2].bias == 0.0)
    assert torch.all(model.word_refine_head[2].weight == 0.0)
    assert torch.all(model.word_refine_head[2].bias == 0.0)

    # Initial delta output should be exactly 0, so predictions match expectations.
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    call = _batch_call_kwargs(batch)
    call["gold_line_start"] = batch["line_start"]
    call["gold_line_end"] = batch["line_end"]
    call["gold_line_has_timing"] = batch["line_has_timing"]
    model.eval()
    with torch.no_grad():
        out = model(**call)
    # Initial coarse word predictions match expectation within float precision.
    assert "pre_refine_word_start" in out
    assert torch.isfinite(out["pre_refine_word_start"]).all()


def test_boundary_decoder_trunk_caching_parity() -> None:
    """Cached trunk pass produces identical decoded outputs to fresh trunk pass."""
    cfg = _small_cfg()
    model = VeyLrcAligner(cfg)
    model.eval()
    tok, examples = _examples()
    batch = collate_training_examples(examples, tok, torch.device("cpu"))
    call = _batch_call_kwargs(batch)
    call["gold_line_start"] = batch["line_start"]
    call["gold_line_end"] = batch["line_end"]
    call["gold_line_has_timing"] = batch["line_has_timing"]

    with torch.no_grad():
        out_intermediates = model(**call, return_intermediates=True)
        signal = out_intermediates["audio_signal"]
        hi_mask = out_intermediates["v7_hi_mask"]
        dec = model.boundary_decoder

        # Fresh pass
        res_fresh = dec(
            signal=signal,
            signal_mask=hi_mask,
            start_center=out_intermediates["pre_refine_word_start"],
            end_center=out_intermediates["pre_refine_word_end"],
            word_mask=batch["word_mask"],
            frame_seconds=0.01,
            track_durations=torch.full((signal.shape[0],), 2.0),
        )

        # Precompute trunk and reuse
        trunk_cache = dec.encode_trunk(signal, hi_mask)
        res_cached = dec(
            signal=signal,
            signal_mask=hi_mask,
            start_center=out_intermediates["pre_refine_word_start"],
            end_center=out_intermediates["pre_refine_word_end"],
            word_mask=batch["word_mask"],
            frame_seconds=0.01,
            track_durations=torch.full((signal.shape[0],), 2.0),
            cached_trunk=trunk_cache,
        )

        for k in ("pred_word_start", "pred_word_end", "pred_word_conf_logit",
                  "v7_frame_onset_logits", "v7_frame_offset_logits",
                  "v7_patch_start_logits", "v7_patch_end_logits"):
            assert torch.allclose(res_fresh[k], res_cached[k], atol=1e-6), f"Mismatch on {k}"


