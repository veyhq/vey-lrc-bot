"""Ready-to-train fixed-window dataset pack for v6.

Converts variable-length track features from an :class:`AudioPack` (v2) plus
the strict word+syllable JSONL manifests into fixed-size, overlapped,
pre-tokenized windows:

* Fixed window size: ``12.8 s`` (``1280`` frames @ 100 Hz)
* Fixed backward hop: ``6.4 s`` (``640`` frames, 50% overlap)
* Every audio tensor is padded and masked to ``[1280, 80]`` on disk
* Every lyric, byte, syllable, and agent array is pre-tokenized once
  with zero runtime text/STFT transforms
* Windows carry ``prev_window_id`` / ``next_window_id`` and ``window_index`` so
  training steps ``0..W-1`` in order per track with carried ``WindowStateCellV6``
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import random
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ._npy_lock import NPY_READ_LOCK as _NPY_READ_LOCK
from .model.tokenizer import MAX_WORD_SYLLABLES, MultilingualLyricTokenizer

WINDOW_SCHEMA = "vey-lrc.window_pack.v1"
FRAMES_PER_SECOND = 100.0
WINDOW_SECONDS = 12.8
HOP_SECONDS = 6.4
WINDOW_FRAMES = 1280
HOP_FRAMES = 640
N_MELS = 80

_ARRAY_FIELDS = (
    "log_mel",
    "rms",
    "mel_mask",
    "language_id",
    "word_bytes",
    "word_byte_mask",
    "word_syllables",
    "word_script",
    "word_line_idx",
    "word_is_bg",
    "word_has_bg_label",
    "word_agent",
    "word_mask",
    "word_start",
    "word_end",
    "word_has_timing",
    "syl_mask",
    "syl_start",
    "syl_end",
    "word_has_syllable_timing",
    "line_mask",
    "line_start",
    "line_end",
    "line_has_timing",
)

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@dataclass
class WindowEntry:
    """Index record for one fixed 12.8 s pre-tokenized training window."""

    window_id: str
    sample_id: str
    split: str
    track_index: int
    window_index: int
    total_windows: int
    prev_window_id: str | None
    next_window_id: str | None
    shard: str
    key: str
    valid_frames: int
    start_sec: float
    end_sec: float
    num_words: int
    num_lines: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitize_timed_children(children: list[dict[str, Any]]) -> None:
    """Repair degenerate/overlapping timed word spans in place (relative times).

    Provider TTML timings contain collapsed spans (end <= start, sub-20 ms
    words) and overlaps between neighbours; both inject label noise the loss
    cannot distinguish from real boundaries. Degenerate spans become untimed
    (text kept, timing mask off downstream); overlaps split at the midpoint
    unless one side is mostly covered, in which case the shorter word loses
    its timing.
    """

    def _untime(ch: dict[str, Any]) -> None:
        ch["start"] = None
        ch["end"] = None
        for sy in ch.get("children") or []:
            sy["start"] = None
            sy["end"] = None

    timed = [c for c in children if c.get("start") is not None and c.get("end") is not None]
    for ch in timed:
        if float(ch["end"]) - float(ch["start"]) < 0.02:
            _untime(ch)
    timed = [c for c in children if c.get("start") is not None and c.get("end") is not None]
    for prev, nxt in zip(timed, timed[1:], strict=False):
        if prev.get("start") is None or prev.get("end") is None:
            continue
        if nxt.get("start") is None or nxt.get("end") is None:
            continue
        ps, pe = float(prev["start"]), float(prev["end"])
        ns, ne = float(nxt["start"]), float(nxt["end"])
        if ns >= pe:
            continue
        overlap = pe - ns
        d_prev, d_nxt = pe - ps, ne - ns
        if overlap > 0.5 * min(d_prev, d_nxt):
            _untime(prev if d_prev <= d_nxt else nxt)
            continue
        mid = round(0.5 * (pe + ns), 4)
        prev["end"] = mid
        nxt["start"] = mid


def _slice_lyrics_for_window(
    lyrics: dict[str, Any],
    *,
    start_sec: float,
    valid_dur: float,
    tokenizer: MultilingualLyricTokenizer,
) -> tuple[dict[str, np.ndarray], int, int]:
    """Slice lines/words/syllables inside ``[start_sec, start_sec + valid_dur]``."""

    end_sec = start_sec + valid_dur
    lines_payload = lyrics.get("lines") or []
    lang = lyrics.get("language")
    fmt = str(lyrics.get("format") or "").lower()
    has_bg = bool(lyrics.get("has_background_vocals")) or fmt == "ttml"

    sub_lines: list[dict[str, Any]] = []
    for raw_ln in lines_payload:
        ls = raw_ln.get("start")
        le = raw_ln.get("end")
        if ls is not None:
            ls_f = float(ls)
            le_f = float(le) if le is not None else ls_f + 2.0
            if le_f <= start_sec + 0.05 or ls_f >= end_sec - 0.05:
                continue
            line_unclipped = (ls_f >= start_sec - 0.05) and (le_f <= end_sec + 0.05)
            cloned: dict[str, Any] = {
                "text": raw_ln.get("text", ""),
                "start": round(max(0.0, ls_f - start_sec), 4) if line_unclipped else None,
                "end": round(min(valid_dur, max(0.02, le_f - start_sec)), 4) if line_unclipped else None,
            }
        else:
            # Untimed lines cannot be localized accurately to a fixed sub-window.
            continue

        for opt_k in ("role", "agent", "song_part"):
            if raw_ln.get(opt_k):
                cloned[opt_k] = raw_ln[opt_k]
        if raw_ln.get("is_background"):
            cloned["is_background"] = True

        raw_children = raw_ln.get("children") or []
        kept_children: list[dict[str, Any]] = []
        for ch in raw_children:
            cs = ch.get("start")
            ce = ch.get("end")
            if cs is not None and ce is not None:
                cs_f, ce_f = float(cs), float(ce)
                if ce_f <= start_sec + 0.02 or cs_f >= end_sec - 0.02:
                    continue
                word_unclipped = (cs_f >= start_sec - 0.05) and (ce_f <= end_sec + 0.05)
                ch_dict: dict[str, Any] = {
                    "text": ch.get("text", ""),
                    "start": round(max(0.0, cs_f - start_sec), 4) if word_unclipped else None,
                    "end": round(min(valid_dur, max(0.02, ce_f - start_sec)), 4) if word_unclipped else None,
                }
                raw_syls = ch.get("children") or []
                if raw_syls and word_unclipped:
                    shifted_syls = []
                    for sy in raw_syls:
                        ss = sy.get("start")
                        se = sy.get("end")
                        if ss is not None and se is not None:
                            ss_s = round(max(0.0, min(valid_dur - 0.005, float(ss) - start_sec)), 4)
                            se_s = round(max(ss_s + 0.005, min(valid_dur, float(se) - start_sec)), 4)
                        else:
                            ss_s = None
                            se_s = None
                        shifted_syls.append({"text": sy.get("text", ""), "start": ss_s, "end": se_s})
                    ch_dict["children"] = shifted_syls
            else:
                ch_dict = {"text": ch.get("text", ""), "start": None, "end": None}
            for opt_k in ("role", "agent", "song_part"):
                if ch.get(opt_k):
                    ch_dict[opt_k] = ch[opt_k]
            if ch.get("is_background"):
                ch_dict["is_background"] = True
            if str(ch_dict.get("text") or "").strip():
                kept_children.append(ch_dict)

        _sanitize_timed_children(kept_children)
        if (
            cloned.get("start") is not None
            and cloned.get("end") is not None
            and float(cloned["end"]) - float(cloned["start"]) < 0.02
        ):
            cloned["start"] = None
            cloned["end"] = None
        if raw_children and not kept_children:
            continue
        if kept_children:
            cloned["children"] = kept_children
        sub_lines.append(cloned)

    if not sub_lines:
        # Instrumental / non-vocal window: emit W=1, L=1 all-False masks so WindowStateCellV6
        # still transitions smoothly across intros and instrumental breaks.
        max_c = tokenizer.max_word_bytes
        from .model.tokenizer import language_to_id

        arrays = {
            "language_id": np.asarray(language_to_id(lang), dtype=np.int64),
            "word_bytes": np.zeros((1, max_c), dtype=np.uint16),
            "word_byte_mask": np.zeros((1, max_c), dtype=np.bool_),
            "word_syllables": np.ones((1,), dtype=np.uint8),
            "word_script": np.zeros((1,), dtype=np.uint8),
            "word_line_idx": np.zeros((1,), dtype=np.uint16),
            "word_is_bg": np.zeros((1,), dtype=np.bool_),
            "word_has_bg_label": np.zeros((1,), dtype=np.bool_),
            "word_agent": np.zeros((1,), dtype=np.uint8),
            "word_mask": np.zeros((1,), dtype=np.bool_),
            "word_start": np.full((1,), -1.0, dtype=np.float32),
            "word_end": np.full((1,), -1.0, dtype=np.float32),
            "word_has_timing": np.zeros((1,), dtype=np.bool_),
            "syl_mask": np.zeros((1, MAX_WORD_SYLLABLES), dtype=np.bool_),
            "syl_start": np.full((1, MAX_WORD_SYLLABLES), -1.0, dtype=np.float32),
            "syl_end": np.full((1, MAX_WORD_SYLLABLES), -1.0, dtype=np.float32),
            "word_has_syllable_timing": np.zeros((1,), dtype=np.bool_),
            "line_mask": np.zeros((1,), dtype=np.bool_),
            "line_start": np.full((1,), -1.0, dtype=np.float32),
            "line_end": np.full((1,), -1.0, dtype=np.float32),
            "line_has_timing": np.zeros((1,), dtype=np.bool_),
        }
        return arrays, 0, 0

    tok = tokenizer.encode_lines_payload(
        sub_lines,
        language=lang,
        has_bg_annotations=has_bg,
    )
    collated = tokenizer.collate_batch([tok])
    arrays = {
        "language_id": np.asarray(collated["language_ids"][0], dtype=np.int64),
        "word_bytes": collated["word_bytes"][0].astype(np.uint16),
        "word_byte_mask": collated["word_byte_mask"][0].astype(np.bool_),
        "word_syllables": collated["word_syllables"][0].astype(np.uint8),
        "word_script": collated["word_script"][0].astype(np.uint8),
        "word_line_idx": collated["word_line_idx"][0].astype(np.uint16),
        "word_is_bg": collated["word_is_bg"][0].astype(np.bool_),
        "word_has_bg_label": collated["word_has_bg_label"][0].astype(np.bool_),
        "word_agent": collated["word_agent"][0].astype(np.uint8),
        "word_mask": collated["word_mask"][0].astype(np.bool_),
        "word_start": collated["word_start"][0].astype(np.float32),
        "word_end": collated["word_end"][0].astype(np.float32),
        "word_has_timing": collated["word_has_timing"][0].astype(np.bool_),
        "syl_mask": collated["syl_mask"][0].astype(np.bool_),
        "syl_start": collated["syl_start"][0].astype(np.float32),
        "syl_end": collated["syl_end"][0].astype(np.float32),
        "word_has_syllable_timing": collated["word_has_syllable_timing"][0].astype(np.bool_),
        "line_mask": collated["line_mask"][0].astype(np.bool_),
        "line_start": collated["line_start"][0].astype(np.float32),
        "line_end": collated["line_end"][0].astype(np.float32),
        "line_has_timing": collated["line_has_timing"][0].astype(np.bool_),
    }
    return arrays, tok.num_words, tok.num_lines


def slice_track_to_fixed_windows(
    *,
    sample_id: str,
    split: str,
    track_index: int,
    features: dict[str, np.ndarray],
    lyrics: dict[str, Any],
    tokenizer: MultilingualLyricTokenizer,
    window_frames: int = WINDOW_FRAMES,
    hop_frames: int = HOP_FRAMES,
) -> list[tuple[dict[str, Any], dict[str, np.ndarray]]]:
    """Slice one full track into fixed padded/masked pre-tokenized windows."""

    mel = np.asarray(features["log_mel"], dtype=np.float16)
    rms = np.asarray(features["rms"], dtype=np.float16)
    total_frames = mel.shape[0]
    if total_frames == 0:
        return []
    n_mels = mel.shape[1]

    spans: list[tuple[int, int]] = []
    f0 = 0
    while f0 < total_frames:
        f1 = min(total_frames, f0 + window_frames)
        spans.append((f0, f1))
        if f1 >= total_frames:
            break
        f0 += hop_frames

    total_w = len(spans)
    results: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
    for w_idx, (f0, f1) in enumerate(spans):
        valid_frames = f1 - f0
        start_sec = round(f0 / FRAMES_PER_SECOND, 4)
        end_sec = round(f1 / FRAMES_PER_SECOND, 4)
        valid_dur = valid_frames / FRAMES_PER_SECOND

        mel_pad = np.zeros((window_frames, n_mels), dtype=np.float16)
        rms_pad = np.zeros((window_frames,), dtype=np.float16)
        mask_pad = np.zeros((window_frames,), dtype=np.bool_)
        mel_pad[:valid_frames] = mel[f0:f1]
        rms_pad[:valid_frames] = rms[f0:f1]
        mask_pad[:valid_frames] = True

        text_arrays, n_words, n_lines = _slice_lyrics_for_window(
            lyrics,
            start_sec=start_sec,
            valid_dur=valid_dur,
            tokenizer=tokenizer,
        )

        win_id = f"{sample_id}__w{w_idx:04d}"
        prev_id = f"{sample_id}__w{w_idx - 1:04d}" if w_idx > 0 else None
        next_id = f"{sample_id}__w{w_idx + 1:04d}" if (w_idx + 1) < total_w else None
        meta = {
            "window_id": win_id,
            "sample_id": sample_id,
            "split": split,
            "track_index": track_index,
            "window_index": w_idx,
            "total_windows": total_w,
            "prev_window_id": prev_id,
            "next_window_id": next_id,
            "valid_frames": valid_frames,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "num_words": n_words,
            "num_lines": n_lines,
        }
        arrays = {
            "log_mel": mel_pad,
            "rms": rms_pad,
            "mel_mask": mask_pad,
            **text_arrays,
        }
        results.append((meta, arrays))
    return results


class WindowPackWriter:
    """Buffer pre-tokenized windows and write compressed shards per split."""

    def __init__(
        self,
        root: Path,
        *,
        pack_name: str | None = None,
        shard_size: int = 256,
        window_frames: int = WINDOW_FRAMES,
        hop_frames: int = HOP_FRAMES,
        n_mels: int = N_MELS,
    ) -> None:
        self.root = Path(root)
        self.pack_name = pack_name or self.root.name
        self.shard_size = max(1, int(shard_size))
        self.window_frames = int(window_frames)
        self.hop_frames = int(hop_frames)
        self.n_mels = int(n_mels)
        self.shards_dir = self.root / "shards"
        self.index_path = self.root / "index.jsonl"
        self.manifest_path = self.root / "manifest.json"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self._buffer: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
        self._shard_index = 0
        self._lock = threading.Lock()
        # Shard compression runs on background threads so add_window() never
        # blocks on zip compression in the calling (writer) loop.
        self._flush_pool = ThreadPoolExecutor(max_workers=4)
        self._flush_futures: list[Any] = []

    def load_existing_samples(self) -> set[str]:
        if not self.index_path.is_file():
            return set()
        samples: set[str] = set()
        highest = -1
        with self.index_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(row.get("sample_id") or "")
                if sid:
                    samples.add(sid)
                shard = str(row.get("shard") or "")
                if shard.startswith("shard_") and shard.endswith(".npz"):
                    with contextlib.suppress(ValueError):
                        highest = max(highest, int(shard[6:-4]))
        self._shard_index = highest + 1
        return samples

    def add_window(self, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._buffer.append((meta, arrays))
            should_flush = len(self._buffer) >= self.shard_size
        if should_flush:
            self._flush_async()

    def _take_buffer(self) -> tuple[str | None, list[tuple[dict[str, Any], dict[str, np.ndarray]]] | None]:
        with self._lock:
            if not self._buffer:
                return None, None
            batch = self._buffer
            self._buffer = []
            shard_name = f"shard_{self._shard_index:04d}.npz"
            self._shard_index += 1
        return shard_name, batch

    def _flush_async(self) -> None:
        shard_name, batch = self._take_buffer()
        if batch is None or shard_name is None:
            return
        # Backpressure: at most a few shards in flight so queued batches
        # cannot grow RAM without bound when slicing outruns compression.
        while len(self._flush_futures) >= 8:
            self._flush_futures.pop(0).result()
        self._flush_futures.append(self._flush_pool.submit(self._write_shard, shard_name, batch))

    def flush(self) -> int:
        """Synchronous flush (kept for callers/tests that read shards immediately)."""

        shard_name, batch = self._take_buffer()
        if batch is None or shard_name is None:
            return 0
        return self._write_shard(shard_name, batch)

    def _write_shard(self, shard_name: str, batch: list[tuple[dict[str, Any], dict[str, np.ndarray]]]) -> int:
        npz_arrays: dict[str, np.ndarray] = {}
        entries: list[WindowEntry] = []
        for idx, (meta, arrays) in enumerate(batch):
            key = f"w{idx:04d}"
            for field_name in _ARRAY_FIELDS:
                npz_arrays[f"{key}__{field_name}"] = arrays[field_name]
            entries.append(
                WindowEntry(
                    window_id=meta["window_id"],
                    sample_id=meta["sample_id"],
                    split=meta["split"],
                    track_index=int(meta["track_index"]),
                    window_index=int(meta["window_index"]),
                    total_windows=int(meta["total_windows"]),
                    prev_window_id=meta["prev_window_id"],
                    next_window_id=meta["next_window_id"],
                    shard=shard_name,
                    key=key,
                    valid_frames=int(meta["valid_frames"]),
                    start_sec=float(meta["start_sec"]),
                    end_sec=float(meta["end_sec"]),
                    num_words=int(meta["num_words"]),
                    num_lines=int(meta["num_lines"]),
                )
            )

        final = self.shards_dir / shard_name
        tmp = final.with_suffix(final.suffix + ".tmp")
        # Level-1 deflate: float16 mel is near-incompressible, so default
        # level-6 zlib wastes minutes of CPU for a few percent of size.
        with tmp.open("wb") as fh:
            with zipfile.ZipFile(fh, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
                for entry_name, arr in npz_arrays.items():
                    bio = io.BytesIO()
                    np.lib.format.write_array(bio, np.asarray(arr), allow_pickle=False)
                    zf.writestr(f"{entry_name}.npy", bio.getvalue())
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)

        with self._lock, self.index_path.open("a", encoding="utf-8", newline="\n") as fh:
            for entry in entries:
                fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return len(entries)

    def close(self) -> dict[str, Any]:
        self._flush_async()
        for fut in self._flush_futures:
            fut.result()
        self._flush_futures.clear()
        self._flush_pool.shutdown(wait=True)
        splits: dict[str, dict[str, Any]] = {}
        seen_tracks: dict[str, set[str]] = {}
        total_windows = 0
        total_valid_frames = 0
        if self.index_path.is_file():
            with self.index_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sp = str(row["split"])
                    seen_tracks.setdefault(sp, set()).add(str(row["sample_id"]))
                    info = splits.setdefault(sp, {"windows": 0, "tracks": 0, "valid_frames": 0, "hours": 0.0})
                    info["windows"] += 1
                    info["valid_frames"] += int(row["valid_frames"])
                    total_windows += 1
                    total_valid_frames += int(row["valid_frames"])
        for sp, info in splits.items():
            info["tracks"] = len(seen_tracks.get(sp, set()))
            info["hours"] = round(info["valid_frames"] / FRAMES_PER_SECOND / 3600.0, 2)

        manifest = {
            "schema": WINDOW_SCHEMA,
            "pack_name": self.pack_name,
            "created_at": _now_iso(),
            "window_seconds": round(self.window_frames / FRAMES_PER_SECOND, 3),
            "hop_seconds": round(self.hop_frames / FRAMES_PER_SECOND, 3),
            "window_frames": self.window_frames,
            "hop_frames": self.hop_frames,
            "n_mels": self.n_mels,
            "max_word_syllables": MAX_WORD_SYLLABLES,
            "total_windows": total_windows,
            "window_hours": round(total_valid_frames / FRAMES_PER_SECOND / 3600.0, 2),
            "splits": splits,
            "shards": sorted(p.name for p in self.shards_dir.glob("shard_*.npz")),
        }
        _atomic_write_text(self.manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))
        return manifest


class WindowPack:
    """Fast selective reader for fixed-window pre-tokenized v6 packs."""

    def __init__(self, root: Path, *, cache_zips: int = 24) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.index_path = self.root / "index.jsonl"
        self.shards_dir = self.root / "shards"
        self._entries_by_split: dict[str, dict[str, list[WindowEntry]]] = {}
        self._zip_local = threading.local()
        self._all_zips: set[zipfile.ZipFile] = set()
        self._cache_zips = max(2, int(cache_zips))
        self._lock = threading.Lock()
        self.manifest: dict[str, Any] = {}

    @classmethod
    def open(cls, root: Path) -> WindowPack | None:
        pack = cls(root)
        try:
            pack.reload()
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        return pack if pack.manifest else None

    def reload(self) -> None:
        if not self.manifest_path.is_file() or not self.index_path.is_file():
            self.manifest = {}
            self._entries_by_split = {}
            return
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        by_split: dict[str, dict[str, list[WindowEntry]]] = {}
        with self.index_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                entry = WindowEntry(
                    window_id=str(row["window_id"]),
                    sample_id=str(row["sample_id"]),
                    split=str(row["split"]),
                    track_index=int(row["track_index"]),
                    window_index=int(row["window_index"]),
                    total_windows=int(row["total_windows"]),
                    prev_window_id=row.get("prev_window_id"),
                    next_window_id=row.get("next_window_id"),
                    shard=str(row["shard"]),
                    key=str(row["key"]),
                    valid_frames=int(row["valid_frames"]),
                    start_sec=float(row["start_sec"]),
                    end_sec=float(row["end_sec"]),
                    num_words=int(row["num_words"]),
                    num_lines=int(row["num_lines"]),
                )
                by_split.setdefault(entry.split, {}).setdefault(entry.sample_id, []).append(entry)
        for tracks in by_split.values():
            for wins in tracks.values():
                wins.sort(key=lambda e: e.window_index)
        with self._lock:
            self.manifest = manifest
            self._entries_by_split = by_split

    def tracks(self, split: str) -> list[list[WindowEntry]]:
        tracks = list((self._entries_by_split.get(split) or {}).values())
        tracks.sort(key=lambda wins: (wins[0].track_index, wins[0].sample_id))
        return tracks

    def _read_window(self, entry: WindowEntry) -> dict[str, np.ndarray]:
        path = self.shards_dir / entry.shard
        t_cache: OrderedDict[str, zipfile.ZipFile] | None = getattr(self._zip_local, "cache", None)
        if t_cache is None:
            t_cache = OrderedDict()
            self._zip_local.cache = t_cache
        zf = t_cache.get(entry.shard)
        if zf is not None:
            t_cache.move_to_end(entry.shard)
        else:
            zf = zipfile.ZipFile(path, mode="r")
            t_cache[entry.shard] = zf
            t_cache.move_to_end(entry.shard)
            with self._lock:
                self._all_zips.add(zf)
            while len(t_cache) > self._cache_zips:
                _, old_zf = t_cache.popitem(last=False)
                with self._lock:
                    self._all_zips.discard(old_zf)
                with contextlib.suppress(Exception):
                    old_zf.close()

        out: dict[str, np.ndarray] = {}
        for field_name in _ARRAY_FIELDS:
            member = f"{entry.key}__{field_name}.npy"
            try:
                with zf.open(member, "r") as fh, _NPY_READ_LOCK:
                    out[field_name] = np.lib.format.read_array(fh, allow_pickle=False)
            except SystemError:
                # Narrow retry-once for the concurrent ast.literal_eval race
                # above: re-open the member (the failed fh is consumed/closed)
                # and re-read this one field sequentially under the lock. A
                # second SystemError propagates, as do genuine IO/corruption
                # errors, preserving the caller's exception contract.
                with zf.open(member, "r") as fh, _NPY_READ_LOCK:
                    out[field_name] = np.lib.format.read_array(fh, allow_pickle=False)
        return out

    @staticmethod
    def _collate_windows(raw_list: list[dict[str, np.ndarray]], entries: list[WindowEntry] | None = None) -> dict[str, np.ndarray]:
        del entries
        bsz = len(raw_list)
        max_w = max((r["word_mask"].shape[0] for r in raw_list), default=1)
        max_l = max((r["line_mask"].shape[0] for r in raw_list), default=1)
        max_c = raw_list[0]["word_bytes"].shape[1]
        max_s = raw_list[0]["syl_mask"].shape[1]

        # np.asarray avoids a redundant pre-copy when the stored dtype already
        # matches (the common case); np.stack performs the one needed copy.
        mel = np.stack([np.asarray(r["log_mel"], dtype=np.float32) for r in raw_list], axis=0)
        rms = np.stack([np.asarray(r["rms"], dtype=np.float32) for r in raw_list], axis=0)
        mel_mask = np.stack([np.asarray(r["mel_mask"], dtype=np.bool_) for r in raw_list], axis=0)

        language_ids = np.asarray([int(r["language_id"]) for r in raw_list], dtype=np.int64)
        # Track-norm stats (Phase-1 bundle): prefer pack-stored whole-track
        # stats when the window carries them; otherwise compute over the
        # window's valid frames here (documented window-local fallback for
        # packs built before stats were stored). AudioEncoder fail-fast
        # gate still guards the model side.
        _tm_rows, _ts_rows = [], []
        for _i, _r in enumerate(raw_list):
            if "track_mean" in _r and "track_std" in _r:
                _tm_rows.append(np.asarray(_r["track_mean"], dtype=np.float32).ravel())
                _ts_rows.append(np.asarray(_r["track_std"], dtype=np.float32).ravel())
            else:
                _m = np.asarray(_r["mel_mask"], dtype=bool)
                _sub = np.asarray(_r["log_mel"], dtype=np.float32)[_m] if _m.any() else np.asarray(_r["log_mel"], dtype=np.float32)
                _tm_rows.append(_sub.mean(axis=0).astype(np.float32))
                _ts_rows.append((_sub.std(axis=0) + 1e-5).astype(np.float32))
        track_mean = np.stack(_tm_rows, axis=0)
        track_std = np.stack(_ts_rows, axis=0)
        word_bytes = np.zeros((bsz, max_w, max_c), dtype=np.int64)
        word_byte_mask = np.zeros((bsz, max_w, max_c), dtype=np.bool_)
        word_syllables = np.zeros((bsz, max_w), dtype=np.int64)
        word_script = np.zeros((bsz, max_w), dtype=np.int64)
        word_line_idx = np.zeros((bsz, max_w), dtype=np.int64)
        word_is_bg = np.zeros((bsz, max_w), dtype=np.bool_)
        word_has_bg_label = np.zeros((bsz, max_w), dtype=np.bool_)
        word_agent = np.zeros((bsz, max_w), dtype=np.int64)
        word_mask = np.zeros((bsz, max_w), dtype=np.bool_)
        word_start = np.full((bsz, max_w), -1.0, dtype=np.float32)
        word_end = np.full((bsz, max_w), -1.0, dtype=np.float32)
        word_has_timing = np.zeros((bsz, max_w), dtype=np.bool_)
        syl_mask = np.zeros((bsz, max_w, max_s), dtype=np.bool_)
        syl_start = np.full((bsz, max_w, max_s), -1.0, dtype=np.float32)
        syl_end = np.full((bsz, max_w, max_s), -1.0, dtype=np.float32)
        word_has_syllable_timing = np.zeros((bsz, max_w), dtype=np.bool_)

        line_mask = np.zeros((bsz, max_l), dtype=np.bool_)
        line_start = np.full((bsz, max_l), -1.0, dtype=np.float32)
        line_end = np.full((bsz, max_l), -1.0, dtype=np.float32)
        line_has_timing = np.zeros((bsz, max_l), dtype=np.bool_)

        for i, r in enumerate(raw_list):
            nw = r["word_mask"].shape[0]
            nl = r["line_mask"].shape[0]
            word_bytes[i, :nw] = r["word_bytes"]
            word_byte_mask[i, :nw] = r["word_byte_mask"]
            word_syllables[i, :nw] = r["word_syllables"]
            word_script[i, :nw] = r["word_script"]
            word_line_idx[i, :nw] = r["word_line_idx"]
            word_is_bg[i, :nw] = r["word_is_bg"]
            word_has_bg_label[i, :nw] = r["word_has_bg_label"]
            word_agent[i, :nw] = r["word_agent"]
            word_mask[i, :nw] = r["word_mask"]
            word_start[i, :nw] = r["word_start"]
            word_end[i, :nw] = r["word_end"]
            word_has_timing[i, :nw] = r["word_has_timing"]
            syl_mask[i, :nw] = r["syl_mask"]
            syl_start[i, :nw] = r["syl_start"]
            syl_end[i, :nw] = r["syl_end"]
            word_has_syllable_timing[i, :nw] = r["word_has_syllable_timing"]
            line_mask[i, :nl] = r["line_mask"]
            line_start[i, :nl] = r["line_start"]
            line_end[i, :nl] = r["line_end"]
            line_has_timing[i, :nl] = r["line_has_timing"]

        return {
            "track_mean": track_mean,
            "track_std": track_std,
            "mel": mel,
            "rms": rms,
            "mel_mask": mel_mask,
            "language_ids": language_ids,
            "word_bytes": word_bytes,
            "word_byte_mask": word_byte_mask,
            "word_syllables": word_syllables,
            "word_is_bg": word_is_bg,
            "word_has_bg_label": word_has_bg_label,
            "word_agent": word_agent,
            "word_mask": word_mask,
            "word_script": word_script,
            "word_line_idx": word_line_idx,
            "word_start": word_start,
            "word_end": word_end,
            "word_has_timing": word_has_timing,
            "syl_mask": syl_mask,
            "syl_start": syl_start,
            "syl_end": syl_end,
            "word_has_syllable_timing": word_has_syllable_timing,
            "line_mask": line_mask,
            "line_start": line_start,
            "line_end": line_end,
            "line_has_timing": line_has_timing,
        }

    def iter_sequential_batches(
        self,
        split: str,
        *,
        batch_size: int = 2,
        max_tracks: int | None = None,
        max_windows_per_track: int = 0,
        shuffle: bool = True,
        seed: int = 42,
        prefetch: int = 4,
        window_block_shuffle: bool = False,
        skip_groups: int = 0,
    ) -> Iterator[tuple[dict[str, np.ndarray], list[int] | None]]:
        """Yield ordered window steps ``0..W-1`` for groups of ``batch_size`` tracks.

        Yields ``(collated_numpy_batch, surviving_indices_from_prev_step)``.
        ``surviving_indices_from_prev_step`` is ``None`` at window 0 of each new
        track group (signaling state reset), otherwise the indices in the
        previous step's batch whose tracks continue into this step.

        When ``max_windows_per_track`` caps a track, ``window_block_shuffle``
        picks a random *contiguous* block of that length instead of always the
        first N windows. Sequential state carry needs contiguous order, but
        always taking the head of the track leaves the rest of the song unseen
        for every epoch; sampling a block per epoch covers the whole catalogue
        at the same step cost.
        """

        tracks = self.tracks(split)
        if not tracks:
            return
        rng = random.Random(seed)
        if shuffle:
            rng.shuffle(tracks)
            # Lightly bucket adjacent tracks by length to minimize tail shrinking.
            bucket = max(batch_size * 4, batch_size)
            bucketed: list[list[WindowEntry]] = []
            for pos in range(0, len(tracks), bucket):
                chunk = tracks[pos : pos + bucket]
                chunk.sort(key=len, reverse=True)
                bucketed.extend(chunk)
            tracks = bucketed
        if max_tracks is not None and max_tracks > 0:
            tracks = tracks[:max_tracks]

        if max_windows_per_track > 0:
            cap = int(max_windows_per_track)
            if window_block_shuffle:
                sampled: list[list[WindowEntry]] = []
                for wins in tracks:
                    if len(wins) <= cap:
                        sampled.append(wins)
                        continue
                    start = rng.randrange(0, len(wins) - cap + 1)
                    sampled.append(wins[start : start + cap])
                tracks = sampled
            else:
                tracks = [wins[:cap] for wins in tracks]

        bsz = max(1, int(batch_size))
        start_pos = max(0, int(skip_groups)) * bsz

        def _generate() -> Iterator[tuple[dict[str, np.ndarray], list[int] | None]]:
            # Read the windows of one step concurrently: each window is ~27 zip
            # members, and decompression/IO releases the GIL. pool.map keeps
            # result order (and exception propagation) identical to the serial
            # list comprehension; _read_window's zip cache is thread-local, so
            # each worker owns its ZipFile handles. Collation stays serial.
            pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wp-read") if bsz > 1 else None
            try:
                for pos in range(start_pos, len(tracks), bsz):
                    group = tracks[pos : pos + bsz]
                    max_steps = max(len(wins) for wins in group)
                    active_slots = list(range(len(group)))
                    for w_idx in range(max_steps):
                        next_slots = [slot for slot in active_slots if w_idx < len(group[slot])]
                        if not next_slots:
                            break
                        surviving = (
                            None
                            if w_idx == 0
                            else [active_slots.index(slot) for slot in next_slots]
                        )
                        active_slots = next_slots
                        step_entries = [group[slot][w_idx] for slot in active_slots]
                        if pool is not None and len(step_entries) > 1:
                            raw_list = list(pool.map(self._read_window, step_entries))
                        else:
                            raw_list = [self._read_window(e) for e in step_entries]
                        yield self._collate_windows(raw_list, step_entries), surviving
            finally:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)

        if prefetch <= 0:
            yield from _generate()
            return

        out_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=int(prefetch))
        stop = threading.Event()

        def _put_safe(item: tuple[str, Any]) -> bool:
            while not stop.is_set():
                try:
                    out_q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _worker() -> None:
            try:
                for batch_item in _generate():
                    if stop.is_set() or not _put_safe(("item", batch_item)):
                        return
            except Exception as exc:  # noqa: BLE001
                _put_safe(("error", exc))
            finally:
                _put_safe(("done", None))

        thread = threading.Thread(target=_worker, name="wp-prefetch", daemon=True)
        thread.start()
        try:
            while True:
                kind, payload = out_q.get()
                if kind == "done":
                    break
                if kind == "error":
                    raise payload
                yield payload
        finally:
            stop.set()
            while not out_q.empty():
                with contextlib.suppress(queue.Empty):
                    out_q.get_nowait()
            thread.join(timeout=2.0)

    def close(self) -> None:
        with self._lock:
            for zf in self._all_zips:
                with contextlib.suppress(Exception):
                    zf.close()
            self._all_zips.clear()
            if hasattr(self._zip_local, "cache"):
                self._zip_local.cache.clear()


__all__ = [
    "FRAMES_PER_SECOND",
    "HOP_FRAMES",
    "HOP_SECONDS",
    "N_MELS",
    "WINDOW_FRAMES",
    "WINDOW_SCHEMA",
    "WINDOW_SECONDS",
    "WindowEntry",
    "WindowPack",
    "WindowPackWriter",
    "slice_track_to_fixed_windows",
]
