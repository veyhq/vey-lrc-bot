"""Canonical data model for vey-lrc training samples.

The model here is deliberately annotation-driven: every timestamp that leaves
this package came from an annotation we were given, or it is marked as an
estimate. Nothing is invented on the way in.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .timeparse import format_seconds


class TimestampSource(str, Enum):
    """Where a timestamp came from."""

    ANNOTATION = "annotation"      # present in the source lyric file
    INFERRED = "inferred"          # derived from other annotation (e.g. line span)
    ESTIMATE = "estimate"          # modelled guess, must never enter training as truth
    MODEL_LINE = "model_line"      # vey-lrc Stage-1 prediction
    MODEL_WORD = "model_word"      # vey-lrc Stage-2 prediction
    MODEL_REFINED = "model_refined"  # vey-lrc Stage-3 refined prediction


class AnnotationLevel(str, Enum):
    """Fine-grained resolution of a lyric unit."""

    LINE = "line"
    WORD = "word"
    SYLLABLE = "syllable"
    CHARACTER = "character"


class SyncType(str, Enum):
    """Unison ``syncType`` vocabulary."""

    RICHSYNC = "richsync"
    LINESYNC = "linesync"
    PLAIN = "plain"
    UNKNOWN = "unknown"


# --------------------------------------------------------------------------- #
# Lyric units
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class LyricUnit:
    """A single timed lyric unit with provenance attached."""

    level: str                      # one of AnnotationLevel values
    text: str
    start: float | None = None
    end: float | None = None
    source: str = TimestampSource.ANNOTATION.value
    confidence: float | None = None
    role: str | None = None         # e.g. "x-bg" for backing vocals
    agent: str | None = None        # e.g. "v1", "v2"
    song_part: str | None = None    # e.g. "Verse", "Chorus", "Bridge"
    is_background: bool = False
    children: list[LyricUnit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "level": self.level,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "confidence": self.confidence,
        }
        if self.role:
            payload["role"] = self.role
        if self.agent:
            payload["agent"] = self.agent
        if self.song_part:
            payload["song_part"] = self.song_part
        if self.is_background:
            payload["is_background"] = True
        if self.children:
            payload["children"] = [child.to_dict() for child in self.children]
        return payload

    @property
    def has_timing(self) -> bool:
        return self.start is not None and self.end is not None

    @property
    def span(self) -> tuple[float, float] | None:
        if not self.has_timing:
            return None
        return (float(self.start), float(self.end))


# --------------------------------------------------------------------------- #
# Lyrics document
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class LyricDocument:
    """Parsed lyrics with line/word/syllable/character granularity."""

    plain_text: str
    lines: list[LyricUnit] = field(default_factory=list)
    format: str = "ttml"            # ttml | lrc | plain
    sync_type: str = SyncType.UNKNOWN.value
    language: str | None = None
    max_level: str = AnnotationLevel.LINE.value
    metadata: dict[str, Any] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        counts = {level.value: 0 for level in AnnotationLevel}
        stack = list(self.lines)
        while stack:
            unit = stack.pop()
            counts[unit.level] = counts.get(unit.level, 0) + 1
            stack.extend(unit.children)
        return counts

    def timed_counts(self) -> dict[str, int]:
        counts = {level.value: 0 for level in AnnotationLevel}
        stack = list(self.lines)
        while stack:
            unit = stack.pop()
            if unit.has_timing:
                counts[unit.level] = counts.get(unit.level, 0) + 1
            stack.extend(unit.children)
        return counts

    def inferred_levels(self) -> list[str]:
        levels: set[str] = set()
        stack = list(self.lines)
        while stack:
            unit = stack.pop()
            if unit.source != TimestampSource.ANNOTATION.value:
                levels.add(unit.level)
            stack.extend(unit.children)
        return sorted(levels)

    def has_background_vocals(self) -> bool:
        return any(u.is_background or u.role == "x-bg" for u in self._iter_units())

    def agents_present(self) -> list[str]:
        return sorted({u.agent for u in self._iter_units() if u.agent})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": self.format,
            "sync_type": self.sync_type,
            "language": self.language,
            "max_level": self.max_level,
            "plain_text": self.plain_text,
            "counts": self.counts(),
            "timed_counts": self.timed_counts(),
            "levels_present": sorted({u.level for u in self._iter_units()}),
            "levels_inferred": self.inferred_levels(),
            "has_background_vocals": self.has_background_vocals(),
            "agents": self.agents_present(),
            "lines": [line.to_dict() for line in self.lines],
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    def _iter_units(self):
        stack = list(self.lines)
        while stack:
            unit = stack.pop()
            yield unit
            stack.extend(unit.children)


# --------------------------------------------------------------------------- #
# Track reference / metadata
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class TrackReference:
    """A track identity resolved from a URL, catalog search, or user entry."""

    provider: str                   # youtube | youtube_music | apple_music | qq_music | ...
    video_id: str | None = None
    isrc: str | None = None
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    duration: float | None = None
    source_url: str | None = None
    # Multi-source catalog identifiers & rich metadata (all optional, backward-compatible)
    spotify_id: str | None = None
    apple_music_id: str | None = None
    tidal_id: str | None = None
    qq_songmid: str | None = None
    qq_songid: str | None = None
    netease_id: str | None = None
    kugou_hash: str | None = None
    kugou_album_id: str | None = None
    deezer_id: str | None = None
    musicbrainz_id: str | None = None
    genre: str | None = None
    release_date: str | None = None
    language: str | None = None
    duration_ms: int | None = None
    duration_sec: float | None = None
    discovery_source: str | None = None
    # Non-DRM resolved audio metadata (populated when catalog track resolves to playable media)
    resolved_audio_url: str | None = None
    resolved_video_id: str | None = None
    audio_resolution_source: str | None = None
    audio_duration_delta: float | None = None
    resolved_audio_duration: float | None = None
    resolved_audio_title: str | None = None

    def __post_init__(self) -> None:
        if self.duration is None and self.duration_sec is not None:
            self.duration = float(self.duration_sec)
        elif self.duration is None and self.duration_ms is not None and self.duration_ms > 0:
            self.duration = round(float(self.duration_ms) / 1000.0, 3)

        if self.duration_sec is None and self.duration is not None:
            self.duration_sec = float(self.duration)
        if self.duration_ms is None and self.duration is not None and self.duration > 0:
            self.duration_ms = int(round(float(self.duration) * 1000.0))

    def stable_key(self) -> str:
        if self.video_id or self.isrc:
            parts = [self.provider, self.video_id or "", self.isrc or ""]
            raw = "|".join(parts).strip("|")
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        extra_id = (
            self.apple_music_id
            or self.qq_songmid
            or self.qq_songid
            or self.netease_id
            or self.kugou_hash
            or self.deezer_id
            or self.musicbrainz_id
            or self.spotify_id
            or self.tidal_id
            or self.source_url
            or (f"{self.artist or ''}::{self.title or ''}".strip(":") or "")
        )
        parts = [self.provider]
        if extra_id:
            parts.append(str(extra_id))
        raw = "|".join(parts).strip("|")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        eff_dur = self.duration if self.duration is not None else self.duration_sec
        eff_sec = self.duration_sec if self.duration is None else self.duration
        eff_ms = (
            self.duration_ms
            if self.duration_ms is not None
            else (int(round(float(eff_dur) * 1000.0)) if (eff_dur is not None and eff_dur > 0) else None)
        )
        payload: dict[str, Any] = {
            "provider": self.provider,
            "video_id": self.video_id,
            "isrc": self.isrc,
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "duration": eff_dur,
            "source_url": self.source_url,
            "key": self.stable_key(),
        }
        optional_fields: tuple[tuple[str, Any], ...] = (
            ("spotify_id", self.spotify_id),
            ("apple_music_id", self.apple_music_id),
            ("tidal_id", self.tidal_id),
            ("qq_songmid", self.qq_songmid),
            ("qq_songid", self.qq_songid),
            ("netease_id", self.netease_id),
            ("kugou_hash", self.kugou_hash),
            ("kugou_album_id", self.kugou_album_id),
            ("deezer_id", self.deezer_id),
            ("musicbrainz_id", self.musicbrainz_id),
            ("genre", self.genre),
            ("release_date", self.release_date),
            ("language", self.language),
            ("duration_ms", eff_ms),
            ("duration_sec", eff_sec),
            ("discovery_source", self.discovery_source),
            ("resolved_audio_url", self.resolved_audio_url),
            ("resolved_video_id", self.resolved_video_id),
            ("audio_resolution_source", self.audio_resolution_source),
            ("audio_duration_delta", self.audio_duration_delta),
            ("resolved_audio_duration", self.resolved_audio_duration),
            ("resolved_audio_title", self.resolved_audio_title),
        )
        for key, value in optional_fields:
            if value is not None:
                payload[key] = value
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TrackReference:
        dur: float | None = None
        for raw in (payload.get("duration"), payload.get("duration_sec")):
            if raw is not None and raw != "":
                try:
                    dur = float(raw)
                    break
                except (TypeError, ValueError):
                    pass
        dur_ms: int | None = None
        if payload.get("duration_ms") not in (None, ""):
            try:
                dur_ms = int(round(float(payload["duration_ms"])))
            except (TypeError, ValueError):
                dur_ms = None
        delta: float | None = None
        if payload.get("audio_duration_delta") not in (None, ""):
            try:
                delta = float(payload["audio_duration_delta"])
            except (TypeError, ValueError):
                delta = None
        res_dur: float | None = None
        if payload.get("resolved_audio_duration") not in (None, ""):
            try:
                res_dur = float(payload["resolved_audio_duration"])
            except (TypeError, ValueError):
                res_dur = None
        return cls(
            provider=str(payload.get("provider") or "unknown"),
            video_id=str(payload["video_id"]).strip() or None if payload.get("video_id") else None,
            isrc=str(payload["isrc"]).strip() or None if payload.get("isrc") else None,
            title=str(payload["title"]).strip() or None if payload.get("title") else None,
            artist=str(payload["artist"]).strip() or None if payload.get("artist") else None,
            album=str(payload["album"]).strip() or None if payload.get("album") else None,
            duration=dur,
            source_url=str(payload["source_url"]).strip() or None if payload.get("source_url") else None,
            spotify_id=str(payload["spotify_id"]).strip() or None if payload.get("spotify_id") else None,
            apple_music_id=str(payload["apple_music_id"]).strip() or None if payload.get("apple_music_id") else None,
            tidal_id=str(payload["tidal_id"]).strip() or None if payload.get("tidal_id") else None,
            qq_songmid=str(payload["qq_songmid"]).strip() or None if payload.get("qq_songmid") else None,
            qq_songid=str(payload["qq_songid"]).strip() or None if payload.get("qq_songid") else None,
            netease_id=str(payload["netease_id"]).strip() or None if payload.get("netease_id") else None,
            kugou_hash=str(payload["kugou_hash"]).strip() or None if payload.get("kugou_hash") else None,
            kugou_album_id=str(payload["kugou_album_id"]).strip() or None if payload.get("kugou_album_id") else None,
            deezer_id=str(payload["deezer_id"]).strip() or None if payload.get("deezer_id") else None,
            musicbrainz_id=str(payload["musicbrainz_id"]).strip() or None if payload.get("musicbrainz_id") else None,
            genre=str(payload["genre"]).strip() or None if payload.get("genre") else None,
            release_date=str(payload["release_date"]).strip() or None if payload.get("release_date") else None,
            language=str(payload["language"]).strip() or None if payload.get("language") else None,
            duration_ms=dur_ms,
            duration_sec=dur,
            discovery_source=str(payload["discovery_source"]).strip() or None if payload.get("discovery_source") else None,
            resolved_audio_url=str(payload["resolved_audio_url"]).strip() or None if payload.get("resolved_audio_url") else None,
            resolved_video_id=str(payload["resolved_video_id"]).strip() or None if payload.get("resolved_video_id") else None,
            audio_resolution_source=str(payload["audio_resolution_source"]).strip() or None if payload.get("audio_resolution_source") else None,
            audio_duration_delta=delta,
            resolved_audio_duration=res_dur,
            resolved_audio_title=str(payload["resolved_audio_title"]).strip() or None if payload.get("resolved_audio_title") else None,
        )


@dataclass(slots=True)
class AudioInfo:
    """Validated audio description plus its fingerprint."""

    path: str
    duration: float
    sample_rate: int
    channels: int
    codec: str
    sha256: str
    bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "duration": round(self.duration, 3),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "codec": self.codec,
            "sha256": self.sha256,
            "bytes": self.bytes,
        }


@dataclass(slots=True)
class Provenance:
    """License and attribution trail for one lyric record."""

    provider: str
    source_url: str | None = None
    license: str | None = None
    license_version: str | None = None
    attribution_text: str | None = None
    submitter_name: str | None = None
    submitter_url: str | None = None
    record_id: str | None = None
    etag: str | None = None
    fetched_at: str | None = None
    dataset_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LyricRecord:
    """One retrieved lyric with its provenance."""

    track: TrackReference
    document: LyricDocument
    provenance: Provenance
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "track": self.track.to_dict(),
            "document": self.document.to_dict(),
            "provenance": self.provenance.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Normalisation helpers used by matching
# --------------------------------------------------------------------------- #

_PARENTHETICAL = re.compile(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}")
_NON_ALNUM = re.compile(r"[^\w]+", re.UNICODE)


def normalise_text(value: str | None) -> str:
    """Aggressive comparison key: case, accents, punctuation and brackets gone."""

    if not value:
        return ""
    text = unicodedata.normalize("NFKD", value)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower()
    text = _PARENTHETICAL.sub(" ", text)
    text = _NON_ALNUM.sub(" ", text)
    return " ".join(text.split())


def normalise_title_for_match(value: str | None) -> str:
    """Keep digits but drop edition markers such as '2011 remaster'."""

    text = normalise_text(value)
    text = re.sub(
        r"\b(?:remaster(?:ed)?|mono|stereo|deluxe|explicit|clean|version|edit)\b",
        " ",
        text,
    )
    return " ".join(text.split())


def title_distance(left: str, right: str) -> int:
    """Levenshtein distance between two already-normalised titles."""

    if left == right:
        return 0
    if not left or not right:
        return max(len(left), len(right))
    previous = list(range(len(right) + 1))
    for i, lchar in enumerate(left, start=1):
        current = [i]
        for j, rchar in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (lchar != rchar),
                )
            )
        previous = current
    return previous[-1]


# --------------------------------------------------------------------------- #
# Training sample
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class TrainingSample:
    """One prepared row ready to be consumed by the alignment trainer."""

    sample_id: str
    track: TrackReference
    audio: AudioInfo
    lyrics: LyricDocument
    provenance: Provenance
    split: str = "unassigned"
    feature_path: str | None = None
    feature_format: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "split": self.split,
            "track": self.track.to_dict(),
            "audio": self.audio.to_dict(),
            "lyrics": self.lyrics.to_dict(),
            "provenance": self.provenance.to_dict(),
            "features": {
                "path": self.feature_path,
                "format": self.feature_format,
            },
            "notes": self.notes,
        }

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=False)


def human_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    return format_seconds(seconds, decimals=0)