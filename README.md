# vey-lrc (model)

Multilingual lyrics forced-alignment model (v7) and its training/inference
pipeline. Given decoded audio and lyric text with known word/line structure,
the model predicts word start/end times on a 100 Hz grid.

This repository publishes **the model and training code only**. The training
corpus itself is not included: no audio, mel features, lyric texts,
manifests, or checkpoints are tracked. See [DATASET.md](DATASET.md) for
aggregate counts and how the local pack was assembled. Audio/lyrics
acquisition (downloading, corpus sync, curation) is intentionally absent:
inference and training consume local decoded audio the user already holds.

## Model

- Audio: log-mel (80 bins) + RMS @ 100 Hz → stem → Conformer encoder
  (RoPE attention with QK-norm and KV subsampling, depthwise conv module,
  optional weight-shared loop chunking), optional per-track normalization.
- Text: byte-level UTF-8 word encoder (+ script/language/agent embeddings,
  syllable-count features) → word transformer → line pooling → line
  transformer.
- Alignment core: Stage 1 line cross-attention with occupancy/start/end
  affinity heads; Stage 2 line-conditioned word cross-attention with a
  window bias around the predicted line span.
- Stage 3: 100 Hz boundary patch decoder — dilated depthwise-conv trunk,
  frame onset/offset heads, and per-word local patches (±160 ms, ±240 ms in
  the large preset) around the coarse Stage-2 boundaries.
- Decoding: monotonic DP over frame log-probs with boundary bonuses,
  confidence-weighted blending with the regression spans, syllable emission.
- Presets (`vey-lrc-v7-clean.toml`, `vey-lrc-v7-clean-large.toml`):
  8.09M / 12.95M parameters. Generate fresh configs with
  `vey-lrc init-config` (presets `v7-clean`, `v7-clean-large`).

## Quick start

```powershell
uv sync --extra train --extra dev
# train on a local manifest whose rows carry local WAV paths
uv run vey-lrc train --config vey-lrc-v7-clean.toml
# align a local 16 kHz WAV against lyric text
uv run vey-lrc align --checkpoint <path> --audio <local.wav> --lyrics <file>
```

Manifests for training are local JSONL where each row provides `lyrics`
(payload for the tokenizer) and `audio_path` (local decoded WAV). Features
(log-mel/RMS) are extracted locally with `vey_lrc.features`.

## Layout

- `src/vey_lrc/model/` — network (v7), tokenizer, syllable splitter,
  decoder, inference, trainer, fast alignment losses, TOML config.
- `src/vey_lrc/{features,render,local_loader}.py` — local feature
  extraction, LRC/TTML rendering, local-manifest training loader.
- `src/vey_lrc/{models,parsers,config,lifecycle,window_pack,eval_metrics}.py`
  — data types, lyric parsers, layout/temp lifecycle, window packing, eval.
- `scripts/` — parameter reporting, eval harness, Phase-2 measurements.
- `tests/` — model/TOML/decoder/eval test suites (459 tests).

No accuracy claims are made without a training run and eval against the
legacy anchor (see `CLAUDE.md`).
