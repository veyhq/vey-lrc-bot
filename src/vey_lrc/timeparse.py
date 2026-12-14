"""Time-expression parsing shared by TTML and LRC readers.

TTML allows clock-time (``h:mm:ss.mmm``), offset-time (``1h 2m 3.4s``),
bare seconds (``59.000``) and tick/frame forms. LRC uses ``[mm:ss.xx]``.
Everything is normalised to seconds as a float.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .errors import LyricsParseError

_CLOCK_RE = re.compile(
    r"""^\s*
        (?:(?P<h>\d{1,2}):)?
        (?P<m>\d{1,2}):
        (?P<s>\d{1,2}(?:\.\d+)?)
        \s*$""",
    re.VERBOSE,
)

_OFFSET_RE = re.compile(
    r"""^\s*
        (?:(?P<h>\d+(?:\.\d+)?)\s*h(?:ours?|ours?|r)?)?
        \s*
        (?:(?P<m>\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?)?
        \s*
        (?:(?P<s>\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?)?
        \s*$""",
    re.VERBOSE | re.IGNORECASE,
)

_SECONDS_RE = re.compile(r"^\s*(?P<s>-?\d+(?:\.\d+)?)\s*$")

# LRC timestamp: [mm:ss.xx] or [mm:ss.xxx]; some writers omit leading zeros.
_LRC_TS = re.compile(r"(?P<m>\d{1,3}):(?P<s>\d{1,2}(?:[.:]\d{1,3})?)")


@dataclass(frozen=True)
class TimeBase:
    """Optional TTML timing parameters that affect unit interpretation."""

    tick_rate: float = 0.0
    frame_rate: float = 0.0

    @classmethod
    def neutral(cls) -> TimeBase:
        return cls()


def parse_ttml_time(value: str, base: TimeBase | None = None) -> float | None:
    """Parse a single TTML time expression into seconds.

    Returns ``None`` for empty or absent values. Raises :class:`LyricsParseError`
    for malformed non-empty input so callers never silently drop bad timing.
    """

    if value is None:
        return None
    text = value.strip()
    if not text:
        return None

    match = _CLOCK_RE.match(text)
    if match:
        hours = int(match.group("h") or 0)
        minutes = int(match.group("m"))
        seconds = float(match.group("s"))
        if minutes > 59 or seconds >= 60:
            raise LyricsParseError(f"clock time out of range: {value!r}")
        return hours * 3600 + minutes * 60 + seconds

    match = _SECONDS_RE.match(text)
    if match:
        return float(match.group("s"))

    match = _OFFSET_RE.match(text)
    if match and any(match.group(name) for name in ("h", "m", "s")):
        hours = float(match.group("h") or 0)
        minutes = float(match.group("m") or 0)
        seconds = float(match.group("s") or 0)
        return hours * 3600 + minutes * 60 + seconds

    # Malformed community offset like "1.8.304s" (meant "1:08.304").
    dotted_min = re.fullmatch(r"\s*(\d{1,2})\.(\d{1,2})\.(\d{1,3})\s*s?\s*", text, re.IGNORECASE)
    if dotted_min:
        minutes = int(dotted_min.group(1))
        seconds = float(f"{int(dotted_min.group(2))}.{dotted_min.group(3)}")
        if seconds < 60:
            return minutes * 60 + seconds

    # Tick/frame notation such as "12f" or "45t".
    tick = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*t\s*", text, re.IGNORECASE)
    if tick and base and base.tick_rate > 0:
        return float(tick.group(1)) / base.tick_rate
    frame = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*f\s*", text, re.IGNORECASE)
    if frame and base and base.frame_rate > 0:
        return float(frame.group(1)) / base.frame_rate

    raise LyricsParseError(f"unrecognised time expression: {value!r}")


def parse_lrc_timestamp(value: str) -> float:
    """Parse an LRC ``[mm:ss.xx]`` timestamp into seconds."""

    match = _LRC_TS.search(value)
    if not match:
        raise LyricsParseError(f"missing LRC timestamp: {value!r}")
    minutes = int(match.group("m"))
    seconds_text = match.group("s").replace(".", ":").replace(",", ":")
    parts = seconds_text.split(":")
    seconds = float(parts[0])
    fraction = parts[1] if len(parts) > 1 else ""
    if fraction:
        seconds += float(f"0.{fraction}")
    if seconds >= 60:
        raise LyricsParseError(f"LRC seconds out of range: {value!r}")
    return minutes * 60 + seconds


def format_seconds(value: float, *, decimals: int = 3) -> str:
    """Format seconds for human display (``mm:ss.xxx``)."""

    if value is None:
        return "--:--"
    if value < 0:
        value = 0.0
    minutes = int(value // 60)
    seconds = value - minutes * 60
    return f"{minutes:02d}:{seconds:0{decimals + 3}.{decimals}f}"


def format_ttml_time(value: float) -> str:
    """Format seconds as a TTML clock-time string (``hh:mm:ss.mmm``)."""

    if value is None or value < 0:
        value = 0.0
    hours = int(value // 3600)
    remainder = value - hours * 3600
    minutes = int(remainder // 60)
    seconds = remainder - minutes * 60
    return f"{hours}:{minutes:02d}:{seconds:06.3f}"


def safe_decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except (InvalidOperation, ValueError):
        return None
