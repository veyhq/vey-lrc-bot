"""Typed errors raised across the vey-lrc pipeline."""

from __future__ import annotations


class VeyLrcError(Exception):
    """Base class for all vey-lrc errors."""


class UrlParseError(VeyLrcError):
    """A supplied music URL could not be parsed into a track reference."""


class LyricsParseError(VeyLrcError):
    """A TTML/LRC payload could not be parsed."""


class UnisonError(VeyLrcError):
    """The Unison service returned an error or was unreachable."""


class AudioError(VeyLrcError):
    """Audio could not be resolved, validated or converted."""


class BatchError(VeyLrcError):
    """A batch could not be processed."""


class ExportError(VeyLrcError):
    """Dataset export failed."""
