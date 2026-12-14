"""Repository layout, defaults and filesystem-safe naming."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "vey-lrc"
APP_VERSION = "0.1.0"


def default_root() -> Path:
    """Project data root.

    Order: ``VEY_LRC_ROOT`` env var, then the workspace directory. Never uses
    a temporary or user-home location for persistent dataset output.
    """

    override = os.environ.get("VEY_LRC_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (Path(__file__).resolve().parents[2]).resolve()


@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def cache(self) -> Path:
        return self.data / "cache"

    @property
    def unison(self) -> Path:
        return self.cache / "unison"

    @property
    def audio_temp(self) -> Path:
        return self.data / ".audio_tmp"

    @property
    def audio_pack(self) -> Path:
        """Offline audio archive + packed float16 feature shards."""
        return self.data / "audio_pack"

    @property
    def dataset(self) -> Path:
        return self.data / "dataset"

    @property
    def exports(self) -> Path:
        return self.data / "exports"

    @property
    def state(self) -> Path:
        return self.data / "state"

    @property
    def database(self) -> Path:
        return self.state / "vey_lrc.sqlite3"

    @property
    def logs(self) -> Path:
        return self.data / "logs"

    def ensure(self) -> None:
        for path in (
            self.data,
            self.cache,
            self.unison,
            self.audio_temp,
            self.audio_pack,
            self.dataset,
            self.exports,
            self.state,
            self.logs,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def batch_dir(self, batch_id: str) -> Path:
        safe = safe_name(batch_id, fallback="batch", max_len=64)
        return self.audio_temp / f"batch-{safe}"


_UNSAFE = re.compile(r"[^\w.-]+")

_RESERVED_STEMS = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _clean_component(text: str) -> str:
    return _UNSAFE.sub("_", text.strip()).strip("._ ")


def safe_name(value: str, *, fallback: str = "item", max_len: int = 80) -> str:
    """Filesystem-safe short name that survives Windows reserved words."""

    try:
        limit = max(1, int(max_len))
    except (TypeError, ValueError, OverflowError):
        limit = 80
    cleaned = _clean_component(value or "") or _clean_component(fallback or "item") or "item"
    # Truncate before the reserved-word check so a sliced name cannot end in a
    # trailing dot/space (which Windows strips) or be missed by the check.
    cleaned = cleaned[:limit].rstrip("._ ")
    if not cleaned:
        cleaned = (_clean_component(fallback or "item") or "item")[:limit].rstrip("._ ")
    if cleaned.split(".", 1)[0].lower() in _RESERVED_STEMS:
        cleaned = f"_{cleaned}"[:limit].rstrip("._ ")
    return cleaned or "item"[:limit]


def relative_to_root(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(default_root()))
    except ValueError:
        return str(path)
