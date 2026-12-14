"""Strict temporary audio lifecycle and memory management.

Rules enforced by this module:

1. Audio files are placed ONLY inside an isolated batch directory
   ``data/.audio_tmp/batch-<id>/``.
2. User-supplied source files outside ``audio_temp`` are NEVER modified or
   deleted.
3. Active batches are registered so another batch or startup sweep never
   deletes in-use files.
4. Every created temporary file and deletion outcome is counted and exposed
   for verification and UI telemetry.
5. On startup, abandoned ``batch-*`` directories left behind by an earlier
   crash are removed.
"""

from __future__ import annotations

import gc
import os
import shutil
import stat
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Layout


def _clear_readonly_and_retry(func: Any, path_str: str, _exc_info: Any) -> None:
    with suppress(OSError):
        os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
    func(path_str)


def _unlink_with_retry(path: Path, *, retries: int = 3, delay: float = 0.02) -> None:
    last_exc: OSError | None = None
    for attempt in range(max(1, retries)):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError as exc:
            last_exc = exc
            with suppress(OSError):
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def _rmtree_with_retry(path: Path, *, retries: int = 3, delay: float = 0.02) -> None:
    last_exc: OSError | None = None
    for attempt in range(max(1, retries)):
        if not path.exists():
            return
        try:
            shutil.rmtree(path, onerror=_clear_readonly_and_retry)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
    if last_exc is not None and path.exists():
        raise last_exc


@dataclass
class BatchTempContext:
    """Isolated working folder for one active batch."""

    batch_id: str
    directory: Path
    manager: TempAudioManager
    tracked_files: set[Path] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def register_file(self, path: Path) -> Path:
        resolved = path.resolve()
        if not _is_within(resolved, self.directory.resolve()):
            raise ValueError(
                f"Refusing to track file outside batch temp dir: {resolved}"
            )
        with self._lock:
            self.tracked_files.add(resolved)
        self.manager._record_created(resolved)
        return resolved

    def delete_file(self, path: Path) -> bool:
        """Delete a single temp file inside this batch dir and update deletion telemetry."""

        resolved = path.resolve()
        if not _is_within(resolved, self.directory.resolve()):
            raise ValueError(
                f"Refusing to delete file outside batch temp dir: {resolved}"
            )
        existed = resolved.exists()
        if existed:
            self.manager._record_created(resolved)
        try:
            if existed:
                _unlink_with_retry(resolved)
        except OSError as exc:
            self.manager._record_cleanup_failure(resolved, str(exc))
            return False
        if existed:
            self.manager._record_deleted(resolved)
        with self._lock:
            self.tracked_files.discard(resolved)
        return existed

    def delete_matching(self, pattern: str) -> int:
        """Delete any temp files inside this batch dir matching ``pattern``."""

        if not self.directory.exists():
            return 0
        removed = 0
        for candidate in list(self.directory.glob(pattern)):
            if candidate.is_file() and self.delete_file(candidate):
                removed += 1
        return removed

    def allocate_path(self, filename: str) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        candidate = (self.directory / filename).resolve()
        if not _is_within(candidate, self.directory.resolve()):
            raise ValueError(f"Path traversal in temp filename: {filename!r}")
        return candidate


def _safe_iter_files(directory: Path) -> Iterator[Path]:
    """Iterate files safely even if concurrent worker threads create or delete directories."""
    try:
        if not directory.exists():
            return
        for root, _, files in os.walk(directory):
            for f in files:
                yield Path(root) / f
    except OSError:
        return


class TempAudioManager:
    """Tracks, isolates and guarantees removal of temporary batch audio."""

    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        self.layout.ensure()
        self._lock = threading.RLock()
        self._active_batches: dict[str, Path] = {}
        self._created_files: set[str] = set()
        self._deleted_files: set[str] = set()
        self._cleanup_failures: list[dict[str, str]] = []
        self._abandoned_cleaned: int = 0
        self._last_cleanup_at: float | None = None

    def sweep_abandoned(self) -> int:
        """Delete leftover ``batch-*`` directories from an earlier crash."""

        removed = 0
        root = self.layout.audio_temp
        if not root.exists():
            return 0
        with self._lock:
            active_dirs = {p.resolve() for p in self._active_batches.values()}
            for entry in list(root.iterdir()):
                resolved = entry.resolve()
                if resolved in active_dirs:
                    continue
                if entry.is_dir() and entry.name.startswith("batch-"):
                    count = _count_files(entry)
                    try:
                        _rmtree_with_retry(entry)
                        removed += count
                    except OSError as exc:
                        self._cleanup_failures.append(
                            {"path": str(entry), "error": str(exc)}
                        )
                elif entry.is_file():
                    try:
                        _unlink_with_retry(entry)
                        removed += 1
                    except OSError as exc:
                        self._cleanup_failures.append(
                            {"path": str(entry), "error": str(exc)}
                        )
            self._abandoned_cleaned += removed
            if removed:
                self._last_cleanup_at = time.time()
        return removed

    def open_batch(self, batch_id: str) -> BatchTempContext:
        """Open an isolated temp directory for ``batch_id`` (caller must close via ``cleanup_batch``)."""

        batch_dir = self.layout.batch_dir(batch_id).resolve()
        batch_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._active_batches[batch_id] = batch_dir
        return BatchTempContext(batch_id=batch_id, directory=batch_dir, manager=self)

    @contextmanager
    def batch_scope(self, batch_id: str) -> Iterator[BatchTempContext]:
        """Allocate an isolated temp directory for ``batch_id`` and clean it on exit."""

        ctx = self.open_batch(batch_id)
        try:
            yield ctx
        finally:
            self.cleanup_batch(batch_id, ctx.directory)
            release_memory()

    @asynccontextmanager
    async def async_batch_scope(self, batch_id: str) -> AsyncIterator[BatchTempContext]:
        """Async context manager that always cleans ``batch_id`` on normal exit, error, timeout or cancel."""

        ctx = self.open_batch(batch_id)
        try:
            yield ctx
        finally:
            self.cleanup_batch(batch_id, ctx.directory)
            release_memory()

    def cleanup_all_active(self) -> list[dict[str, Any]]:
        """Force-clean every currently active batch directory (e.g., on abort/cancel)."""

        with self._lock:
            items = list(self._active_batches.items())
        results: list[dict[str, Any]] = []
        for batch_id, batch_dir in items:
            with suppress(Exception):
                results.append(self.cleanup_batch(batch_id, batch_dir))
        return results

    def cleanup_batch(self, batch_id: str, batch_dir: Path | None = None) -> dict[str, Any]:
        """Remove every temporary file inside ``batch_dir`` and unregister the batch."""

        target = (batch_dir or self.layout.batch_dir(batch_id)).resolve()
        temp_root = self.layout.audio_temp.resolve()
        if not _is_within(target, temp_root) or target == temp_root:
            raise ValueError(f"Unsafe cleanup target refused: {target}")

        deleted_now = 0
        failures_now: list[dict[str, str]] = []

        if target.exists():
            self.register_created_in_dir(target)
            for root_dir, _dirs, files in os.walk(target, topdown=False):
                for fname in files:
                    fpath = (Path(root_dir) / fname).resolve()
                    try:
                        _unlink_with_retry(fpath)
                        deleted_now += 1
                        with self._lock:
                            self._deleted_files.add(str(fpath))
                    except OSError as exc:
                        err = {"path": str(fpath), "error": str(exc)}
                        failures_now.append(err)
                        with self._lock:
                            self._cleanup_failures.append(err)
            try:
                _rmtree_with_retry(target)
            except OSError as exc:
                if target.exists():
                    err = {"path": str(target), "error": str(exc)}
                    failures_now.append(err)
                    with self._lock:
                        self._cleanup_failures.append(err)

        with self._lock:
            self._active_batches.pop(batch_id, None)
            self._last_cleanup_at = time.time()

        return {
            "batch_id": batch_id,
            "deleted": deleted_now,
            "failures": failures_now,
            "remaining_exists": target.exists(),
        }

    def _record_created(self, path: Path) -> None:
        with self._lock:
            self._created_files.add(str(path))

    def _record_deleted(self, path: Path) -> None:
        with self._lock:
            self._deleted_files.add(str(path))
            self._last_cleanup_at = time.time()

    def _record_cleanup_failure(self, path: Path, error: str) -> None:
        with self._lock:
            self._cleanup_failures.append({"path": str(path), "error": error})

    def register_created_in_dir(self, batch_dir: Path) -> int:
        """Scan ``batch_dir`` so files produced by external tools (ffmpeg/yt-dlp) are counted."""

        count = 0
        if not batch_dir.exists():
            return 0
        for p in _safe_iter_files(batch_dir):
            if p.is_file():
                self._record_created(p.resolve())
                count += 1
        return count

    def current_usage_bytes(self) -> int:
        root = self.layout.audio_temp
        if not root.exists():
            return 0
        total = 0
        for p in _safe_iter_files(root):
            if p.is_file():
                with suppress(OSError):
                    total += p.stat().st_size
        return total

    def active_batch_storage(self) -> dict[str, int]:
        with self._lock:
            items = list(self._active_batches.items())
        out: dict[str, int] = {}
        for bid, bdir in items:
            size = 0
            if bdir.exists():
                for p in _safe_iter_files(bdir):
                    if p.is_file():
                        with suppress(OSError):
                            size += p.stat().st_size
            out[bid] = size
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "temp_root": str(self.layout.audio_temp),
                "temp_files_created": len(self._created_files),
                "temp_files_deleted": len(self._deleted_files),
                "abandoned_cleaned": self._abandoned_cleaned,
                "cleanup_failures_count": len(self._cleanup_failures),
                "cleanup_failures": list(self._cleanup_failures[-20:]),
                "current_temp_bytes": self.current_usage_bytes(),
                "active_batches": list(self._active_batches.keys()),
                "active_batch_storage": self.active_batch_storage(),
                "last_cleanup_at": self._last_cleanup_at,
            }


def release_memory() -> None:
    """Force garbage collection and drop GPU cache if PyTorch happens to be loaded."""

    gc.collect()
    try:
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _count_files(directory: Path) -> int:
    return sum(1 for p in _safe_iter_files(directory) if p.is_file())
