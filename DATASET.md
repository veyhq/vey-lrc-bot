# Dataset description (counts only)

The training corpus itself is **not** published in this repository: no audio,
mel features, lyric texts, manifests, or checkpoints are tracked. This file
records only aggregate counts of the local training pack
(`vey-lrc-v1-12s8`, schema `vey-lrc.window_pack.v1`, built 2026-12-13).

## Pack totals

| split | tracks | windows (12.8 s, hop 6.4 s) | hours |
|---|---|---|---|
| train | 5,557 | 186,275 | 657.41 |
| val | 185 | 6,380 | 22.51 |
| test | 273 | 9,645 | 34.04 |
| **total** | **6,015** | **202,300** | **713.96** |

Window: 12.8 s = 1,280 frames @ 100 Hz log-mel (80 bins, 16 kHz, hop 160),
50% overlap. Splits are by track.

## Sources (manifest rows, per split)

| split | rows (tracks) | lrc_red | unison_dump |
|---|---|---|---|
| train | 13,012 | 5,911 | 7,101 |
| val | 615 | 247 | 368 |
| test | 828 | 423 | 405 |

Audio is referenced, never bundled: non-DRM YouTube / YouTube Music
references only. Lyric annotations are accepted only when re-parsed with
timed word coverage; no timestamps are fabricated in plain-text parsers.

## Consumption

Training/inference consume local data only: a JSONL manifest whose rows
carry `lyrics` plus a local decoded WAV path (`audio_path`), or a
precomputed window pack under `data/` (git-ignored, never published).
Acquisition/curation code is not part of this repository.
