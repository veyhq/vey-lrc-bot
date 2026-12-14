"""Local-only training loader: manifest rows point at local WAV files.

Public model edition: reads a JSONL manifest where each row carries
``sample_id``, ``lyrics`` (payload for the tokenizer) and ``audio_path``
(a local decoded 16 kHz WAV the user already holds). No downloading, no
network, no cookies, no yt-dlp. Features are extracted with
``extract_log_mel_features`` and cropped by the trainer as before.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .features import extract_log_mel_features


@dataclass
class BatchAudioSample:
    """One track loaded into memory for a single training/processing batch."""

    sample_id: str
    split: str
    track: dict[str, Any]
    lyrics: dict[str, Any]
    provenance: dict[str, Any]
    audio_info: dict[str, Any]
    chunks: list[dict[str, Any]]
    features: dict[str, Any]


@dataclass
class StreamBatch:
    batch_id: str
    batch_index: int
    samples: list[BatchAudioSample] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)


class LocalManifestLoader:
    """Stream local-WAV manifest batches (sequential; shuffle optional)."""

    def __init__(
        self,
        jsonl_path: Path,
        *,
        batch_size: int = 4,
        shuffle: bool = False,
        seed: int = 42,
        max_batches: int | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.max_batches = max_batches
        self._lock = threading.Lock()

    def _rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if self.shuffle:
            import random

            random.Random(self.seed).shuffle(rows)
        return rows

    def iter_batches(self, max_batches: int | None = None) -> Iterator[StreamBatch]:
        limit = max_batches if max_batches is not None else self.max_batches
        rows = self._rows()
        made = 0
        for bi in range(0, len(rows), self.batch_size):
            if limit is not None and made >= int(limit):
                break
            chunk = rows[bi : bi + self.batch_size]
            batch = StreamBatch(batch_id=f"local-{made}", batch_index=made)
            for row in chunk:
                sid = str(row.get("sample_id") or row.get("id") or f"row-{made}")
                wav = row.get("audio_path") or row.get("wav_path")
                if not wav:
                    batch.failures.append({"sample_id": sid, "error": "manifest row missing audio_path"})
                    continue
                feats = extract_log_mel_features(Path(str(wav)))
                batch.samples.append(
                    BatchAudioSample(
                        sample_id=sid,
                        split=str(row.get("split") or "train"),
                        track=dict(row.get("track") or {}),
                        lyrics=dict(row.get("lyrics") or {}),
                        provenance=dict(row.get("provenance") or {}),
                        audio_info={"path": str(wav)},
                        chunks=[],
                        features={"log_mel": feats["log_mel"], "rms": feats["rms"]},
                    )
                )
            made += 1
            yield batch
