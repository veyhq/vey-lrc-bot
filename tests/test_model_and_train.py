from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vey_lrc.config import Layout  # noqa: E402
from vey_lrc.model.decoder import decode_alignments  # noqa: E402
from vey_lrc.model.infer import align_track  # noqa: E402
from vey_lrc.model.network import ModelConfig, VeyLrcAligner, compute_alignment_losses  # noqa: E402
from vey_lrc.model.tokenizer import (  # noqa: E402
    SCRIPT_CJK,
    SCRIPT_CYRILLIC,
    SCRIPT_KANA,
    MultilingualLyricTokenizer,
)
from vey_lrc.model.trainer import TrainConfig, train_model_cli  # noqa: E402


def _make_wav(path: Path, freq: float, duration_s: float = 4.0) -> Path:
    sr = 16000
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    # Envelope pulses mimicking vocal bursts across the 4-second track.
    env = 0.25 + 0.25 * np.maximum(0.0, np.sin(2 * np.pi * 0.8 * t))
    pcm = (env * np.sin(2 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def test_multilingual_tokenizer_scripts_and_cjk() -> None:
    tok = MultilingualLyricTokenizer(max_word_bytes=24)
    text = "Привіт world\nこんにちは世界\nHello again"
    encoded = tok.encode_plain_text(text, language="uk")
    assert encoded.num_lines == 3
    # Line 1: Привіт (Cyrillic), world (Latin)
    assert encoded.words[0].text == "Привіт"
    assert encoded.words[0].script_id == SCRIPT_CYRILLIC
    # Line 2: Japanese Kana/CJK splits into individual alignable chars cleanly.
    line2_words = [w for w in encoded.words if w.line_index == 1]
    assert [w.text for w in line2_words] == list("こんにちは世界")
    assert line2_words[0].script_id == SCRIPT_KANA
    assert line2_words[-1].script_id == SCRIPT_CJK

    batch = tok.collate_batch([encoded])
    assert batch["word_bytes"].shape[0] == 1
    assert bool(batch["word_mask"][0].all())
    assert int(batch["language_ids"][0]) > 0


def test_model_forward_and_three_mode_decoder() -> None:
    cfg = ModelConfig(d_model=64, n_heads=4, conformer_layers=2, byte_layers=1, text_layers=1, line_layers=1)
    model = VeyLrcAligner(cfg)
    tok = MultilingualLyricTokenizer(max_word_bytes=cfg.max_word_bytes)

    lyrics = {
        "language": "uk",
        "lines": [
            {"text": "Перший рядок", "start": 0.3, "end": 1.4},
            {"text": "Другий рядок", "start": 1.6, "end": 2.9},
        ],
    }
    enc = tok.encode_lyrics_dict(lyrics)
    tb = tok.collate_batch([enc])
    mel = torch.randn(1, 320, cfg.n_mels)  # 3.2 s @ 100 Hz
    rms = torch.rand(1, 320) * 0.2
    mel_mask = torch.ones(1, 320, dtype=torch.bool)

    with torch.no_grad():
        out = model(
            mel=mel,
            rms=rms,
            mel_mask=mel_mask,
            language_ids=torch.from_numpy(tb["language_ids"]),
            word_bytes=torch.from_numpy(tb["word_bytes"]),
            word_byte_mask=torch.from_numpy(tb["word_byte_mask"]),
            word_mask=torch.from_numpy(tb["word_mask"]),
            word_script=torch.from_numpy(tb["word_script"]),
            word_line_idx=torch.from_numpy(tb["word_line_idx"]),
            line_mask=torch.from_numpy(tb["line_mask"]),
            gold_line_start=torch.from_numpy(tb["line_start"]),
            gold_line_end=torch.from_numpy(tb["line_end"]),
            gold_line_has_timing=torch.from_numpy(tb["line_has_timing"]),
            use_gold_line_windows=True,
        )
    out_np = {k: v.numpy() for k, v in out.items()}

    doc_l, _ = decode_alignments(out_np, enc, mode="plain2line", audio_duration=3.2)
    assert doc_l.sync_type == "linesync"
    assert len(doc_l.lines) == 2
    assert doc_l.lines[0].end <= doc_l.lines[1].start

    doc_w, _ = decode_alignments(out_np, enc, mode="line2word", audio_duration=3.2)
    assert doc_w.sync_type == "richsync"
    assert doc_w.lines[0].start >= 0.15 and doc_w.lines[0].end <= 1.6
    assert len(doc_w.lines[0].children) == 2

    doc_f, _ = decode_alignments(out_np, enc, mode="full", audio_duration=3.2)
    assert doc_f.sync_type == "richsync"
    assert all(w.confidence is not None for ln in doc_f.lines for w in ln.children)


def test_decoder_repairs_collapsed_word_from_regression_span() -> None:
    """v6 has no duration head; a 2-frame DP span must still be grown."""

    tok = MultilingualLyricTokenizer(max_word_bytes=16)
    enc = tok.encode_lyrics_dict(
        {
            "language": "en",
            "lines": [{"text": "hello world", "start": 0.2, "end": 1.6}],
        }
    )
    n_frames = 200  # 4.0 s at 20 ms/frame
    word_logits = np.full((1, 2, n_frames), -10.0, dtype=np.float32)
    word_logits[0, 0, 10:30] = 10.0
    # Second word collapses into the DP's 2-frame minimum at 1.00-1.04 s.
    word_logits[0, 1, 50:52] = 10.0
    out_np = {
        "frame_mask": np.ones((1, n_frames), dtype=bool),
        "vocal_logits": np.full((1, n_frames), 5.0, dtype=np.float32),
        "line_boundary_logits": np.zeros((1, n_frames, 2), dtype=np.float32),
        "word_boundary_logits": np.zeros((1, n_frames, 2), dtype=np.float32),
        "line_frame_logits": np.zeros((1, 1, n_frames), dtype=np.float32),
        "word_frame_logits": word_logits,
        "pred_line_start": np.array([[0.2]], dtype=np.float32),
        "pred_line_end": np.array([[1.6]], dtype=np.float32),
        "pred_line_conf_logit": np.zeros((1, 1), dtype=np.float32),
        "pred_word_start": np.array([[0.2, 1.0]], dtype=np.float32),
        "pred_word_end": np.array([[0.55, 1.5]], dtype=np.float32),
        "pred_word_conf_logit": np.zeros((1, 2), dtype=np.float32),
    }

    doc, _ = decode_alignments(out_np, enc, mode="line2word", audio_duration=4.0, frame_seconds=0.02)
    words = doc.lines[0].children
    assert len(words) == 2
    assert 0.4 <= words[1].end - words[1].start <= 0.6


def test_cli_train_streaming_temp_cleanup_and_align(tmp_path: Path) -> None:
    layout = Layout(tmp_path)
    layout.ensure()
    src_audio = tmp_path / "local_src"
    src_audio.mkdir()
    w1 = _make_wav(src_audio / "s1.wav", 260.0, 4.0)
    w2 = _make_wav(src_audio / "s2.wav", 390.0, 4.0)

    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"

    rows = [
        {
            "sample_id": "s1",
            "split": "train",
            "track": {"title": "Пісня 1", "artist": "Art", "video_id": "v1"},
            "audio_path": "__W1__",
            "lyrics": {
                "language": "uk",
                "lines": [
                    {
                        "text": "Слово один",
                        "start": 0.4,
                        "end": 1.6,
                        "children": [
                            {"text": "Слово", "start": 0.4, "end": 0.9},
                            {"text": "один", "start": 1.0, "end": 1.6},
                        ],
                    },
                    {
                        "text": "Слово два",
                        "start": 2.0,
                        "end": 3.4,
                        "children": [
                            {"text": "Слово", "start": 2.0, "end": 2.6},
                            {"text": "два", "start": 2.7, "end": 3.4},
                        ],
                    },
                ],
            },
        },
        {
            "sample_id": "s2",
            "split": "train",
            "track": {"title": "Song Two", "artist": "Art", "video_id": "v2"},
            "audio_path": "__W2__",
            "lyrics": {
                "language": "en",
                "lines": [
                    {"text": "Hello world", "start": 0.5, "end": 2.0},
                    {"text": "Goodbye moon", "start": 2.2, "end": 3.5},
                ],
            },
        },
    ]
    rows[0]["audio_path"] = str(w1)
    rows[1]["audio_path"] = str(w2)
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    val_jsonl.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")

    mcfg = ModelConfig(d_model=64, n_heads=4, conformer_layers=2, byte_layers=1, text_layers=1, line_layers=1)
    tcfg = TrainConfig(
        epochs=2,
        batch_size=1,
        grad_accum=1,
        lr=1e-3,
        warmup_steps=1,
        amp=False,
        device="cpu",
        run_name="unit-train",
    )
    res = train_model_cli(
        layout=layout,
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        model_cfg=mcfg,
        train_cfg=tcfg,
        local_audio_map={"s1": w1, "s2": w2},
    )

    ckpt = Path(res["best_checkpoint"])
    assert ckpt.is_file()
    # Public edition trains from local WAVs directly: no temp audio lifecycle.
    assert res["temp_lifecycle"] == {}
    assert len(res["history"]) == 2
    assert "loss" in res["history"][-1]["train"]

    # Run all 3 inference modes against the trained checkpoint.
    plain_lyrics = "Слово один\nСлово два"
    for mode in ("plain2line", "full"):
        doc, meta = align_track(
            layout=layout,
            lyrics_text=plain_lyrics,
            mode=mode,
            language="uk",
            checkpoint=ckpt,
            local_audio_path=w1,
            device_spec="cpu",
        )
        assert len(doc.lines) == 2
        assert "ttml" in meta

    lrc_lines = "[00:00.40]Слово один\n[00:02.00]Слово два\n"
    doc_l2w, meta_l2w = align_track(
        layout=layout,
        lyrics_text=lrc_lines,
        mode="line2word",
        language="uk",
        checkpoint=ckpt,
        local_audio_path=w1,
        device_spec="cpu",
    )
    assert doc_l2w.sync_type == "richsync"
    assert len(doc_l2w.lines[0].children) == 2
    assert "ttml" in meta_l2w
    # Original audio untouched.
    assert w1.is_file() and w2.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_bf16_full_model_memory_budget() -> None:
    device = torch.device("cuda")
    cfg = ModelConfig()  # Default ~16M param multilingual model
    model = VeyLrcAligner(cfg).to(device)
    tok = MultilingualLyricTokenizer(max_word_bytes=cfg.max_word_bytes)

    lyrics = {
        "language": "uk",
        "lines": [
            {
                "text": f"Рядок номер {i} тест вирівнювання",
                "start": i * 3.0 + 0.2,
                "end": i * 3.0 + 2.6,
                "children": [
                    {"text": "Рядок", "start": i * 3.0 + 0.2, "end": i * 3.0 + 0.8},
                    {"text": "номер", "start": i * 3.0 + 0.8, "end": i * 3.0 + 1.3},
                    {"text": str(i), "start": i * 3.0 + 1.3, "end": i * 3.0 + 1.6},
                    {"text": "тест", "start": i * 3.0 + 1.6, "end": i * 3.0 + 2.0},
                    {"text": "вирівнювання", "start": i * 3.0 + 2.0, "end": i * 3.0 + 2.6},
                ],
            }
            for i in range(12)
        ],
    }
    enc = tok.encode_lyrics_dict(lyrics)
    tb = tok.collate_batch([enc, enc, enc, enc])
    bsz = 4
    frames = 4500  # 45 seconds @ 100 Hz

    torch.cuda.reset_peak_memory_stats(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out = model(
            mel=torch.randn(bsz, frames, cfg.n_mels, device=device),
            rms=torch.rand(bsz, frames, device=device) * 0.2,
            mel_mask=torch.ones(bsz, frames, dtype=torch.bool, device=device),
            language_ids=torch.from_numpy(tb["language_ids"]).to(device),
            word_bytes=torch.from_numpy(tb["word_bytes"]).to(device),
            word_byte_mask=torch.from_numpy(tb["word_byte_mask"]).to(device),
            word_mask=torch.from_numpy(tb["word_mask"]).to(device),
            word_script=torch.from_numpy(tb["word_script"]).to(device),
            word_line_idx=torch.from_numpy(tb["word_line_idx"]).to(device),
            line_mask=torch.from_numpy(tb["line_mask"]).to(device),
        )
        loss, _ = compute_alignment_losses(
            out,
            {k: torch.from_numpy(v).to(device) for k, v in tb.items()},
        )
    loss.backward()
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    torch.cuda.empty_cache()
    # Full-100 Hz encoder over 45 s: ~4.7 GB peak, still inside 8 GB budget.
    assert peak_mb < 6000.0


def test_legacy_config_keys_ignored_and_model_trains() -> None:
    # Pre-v7 checkpoint dicts carry deleted fields; from_dict must ignore them.
    legacy_cfg = ModelConfig.from_dict(
        {
            "d_model": 128,
            "n_heads": 4,
            "conformer_layers": 2,
            "arch_version": 6,
            "num_experts": 4,
            "moe_top_k": 2,
            "use_gated_residual": False,
            "use_flow_head": True,
        },
        legacy_default=True,
    )
    assert legacy_cfg.d_model == 128
    assert not hasattr(legacy_cfg, "arch_version")

    v2_cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        conformer_layers=2,
        byte_layers=1,
        text_layers=1,
        line_layers=1,
        gradient_checkpointing=True,
    )
    model = VeyLrcAligner(v2_cfg)

    tok = MultilingualLyricTokenizer(max_word_bytes=v2_cfg.max_word_bytes)
    lyrics = {
        "language": "uk",
        "lines": [
            {
                "text": "Тест один",
                "start": 0.2,
                "end": 1.2,
                "children": [
                    {"text": "Тест", "start": 0.2, "end": 0.7},
                    {"text": "один", "start": 0.7, "end": 1.2},
                ],
            },
            {
                "text": "Тест два",
                "start": 1.4,
                "end": 2.4,
                "children": [
                    {"text": "Тест", "start": 1.4, "end": 1.9},
                    {"text": "два", "start": 1.9, "end": 2.4},
                ],
            },
        ],
    }
    enc = tok.encode_lyrics_dict(lyrics)
    tb = tok.collate_batch([enc])
    model.train()
    out = model(
        mel=torch.randn(1, 260, v2_cfg.n_mels),
        rms=torch.rand(1, 260) * 0.2,
        mel_mask=torch.ones(1, 260, dtype=torch.bool),
        language_ids=torch.from_numpy(tb["language_ids"]),
        word_bytes=torch.from_numpy(tb["word_bytes"]),
        word_byte_mask=torch.from_numpy(tb["word_byte_mask"]),
        word_mask=torch.from_numpy(tb["word_mask"]),
        word_script=torch.from_numpy(tb["word_script"]),
        word_line_idx=torch.from_numpy(tb["word_line_idx"]),
        line_mask=torch.from_numpy(tb["line_mask"]),
        word_syllables=torch.from_numpy(tb["word_syllables"]),
    )
    loss, metrics = compute_alignment_losses(
        out,
        {k: torch.from_numpy(v) for k, v in tb.items()},
    )
    loss.backward()
    assert "line_emd" in metrics and "word_emd" in metrics
    assert "word_mae_ms" in metrics


def test_syllable_splitter_multilingual() -> None:
    from vey_lrc.model.syllables import split_word_into_syllables

    # Concatenation of parts always equals the input word.
    uk = split_word_into_syllables("вирівнювання", "uk")
    assert len(uk) == 5 and "".join(uk) == "вирівнювання"

    en = split_word_into_syllables("knight", "en")
    assert en == ["knight"]  # single vowel nucleus (igh cluster)

    ko = split_word_into_syllables("사랑해", "ko")
    assert len(ko) == 3 and "".join(ko) == "사랑해"  # one Hangul rune per unit

    ja = split_word_into_syllables("こんにちは", "ja")
    assert len(ja) == 5 and "".join(ja) == "こんにちは"  # one Kana per unit

    assert split_word_into_syllables("hello", "en") == ["hel", "lo"]
    assert split_word_into_syllables("make", "en") == ["make"]  # silent trailing -e
    assert split_word_into_syllables("", "en") == []
    assert split_word_into_syllables("a", "en") == ["a"]

def test_backing_vocal_recognition_and_lrc_to_ttml_convert() -> None:
    from vey_lrc.model.infer import convert_lyrics_payload

    elrc = (
        "[ti:Дует]\n[ar:Артист]\n[la:uk]\n"
        "[00:00.40]<00:00.40>Головне <00:00.90>слово <00:01.20>(бек <00:01.50>вокал)\n"
        "[00:02.20]<00:02.20>Далі\n"
    )
    doc_conv, meta_conv = convert_lyrics_payload(elrc, bg_parens=True)
    assert doc_conv.has_background_vocals() is True
    assert 'ttm:role="x-bg"' in meta_conv["ttml"]
    assert meta_conv["json"]["track"]["title"] == "Дует"
    assert meta_conv["json"]["track"]["artist"] == "Артист"

    cfg = ModelConfig(d_model=64, n_heads=4, conformer_layers=2, byte_layers=1, text_layers=1, line_layers=1)
    model = VeyLrcAligner(cfg)
    tok = MultilingualLyricTokenizer(max_word_bytes=cfg.max_word_bytes)
    enc = tok.encode_lyrics_dict(doc_conv.to_dict())
    assert enc.has_bg_annotations is True
    tb = tok.collate_batch([enc])
    assert bool(tb["word_is_bg"][0, 2]) is True

    model.train()
    out = model(
        mel=torch.randn(1, 300, cfg.n_mels),
        rms=torch.rand(1, 300) * 0.2,
        mel_mask=torch.ones(1, 300, dtype=torch.bool),
        language_ids=torch.from_numpy(tb["language_ids"]),
        word_bytes=torch.from_numpy(tb["word_bytes"]),
        word_byte_mask=torch.from_numpy(tb["word_byte_mask"]),
        word_mask=torch.from_numpy(tb["word_mask"]),
        word_script=torch.from_numpy(tb["word_script"]),
        word_line_idx=torch.from_numpy(tb["word_line_idx"]),
        line_mask=torch.from_numpy(tb["line_mask"]),
        word_syllables=torch.from_numpy(tb["word_syllables"]),
    )
    loss, metrics = compute_alignment_losses(
        out,
        {k: torch.from_numpy(v) for k, v in tb.items()},
    )
    loss.backward()
    assert "word_mae_ms" in metrics

    # Force high backing-vocal logit on word 0 to verify decoder picks it up
    out_np = {k: v.detach().cpu().numpy() for k, v in out.items()}
    out_np["pred_word_bg_logit"] = np.zeros_like(out_np["pred_word_start"])
    out_np["pred_word_bg_logit"][0, 0] = 8.0
    doc_dec, dec_stats = decode_alignments(out_np, enc, mode="full", audio_duration=3.0)
    assert doc_dec.lines[0].children[0].is_background is True
    assert dec_stats["bg_words"] >= 3
    assert "words_telemetry" in dec_stats and "frame_summary" in dec_stats



