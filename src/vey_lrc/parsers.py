"""Parsers that turn annotation files into :class:`LyricDocument`.

Supported inputs:

* TTML (Apple Music / Better Lyrics word, syllable and line timing)
* LRC, including enhanced LRC word tags ``<mm:ss.xx>``
* plain text (no timing; every line becomes an untimed unit)

Strict truthfulness rule:

* Never invent missing timestamps. If a file only has line timestamps,
  word/syllable/character levels remain empty rather than interpolated.
* Only a missing line ``end`` when the line has timed children is inferred from
  ``max(child.end)`` and explicitly tagged ``source="inferred"``.
"""

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup

from .errors import LyricsParseError
from .models import (
    AnnotationLevel,
    LyricDocument,
    LyricUnit,
    SyncType,
    TimestampSource,
)
from .timeparse import TimeBase, parse_ttml_time


def _clean_text(value: str) -> str:
    """Collapse whitespace while preserving punctuation and diacritics."""

    return " ".join(value.split())


def _ensure_line_bounds(line: LyricUnit) -> None:
    """Fill in missing line bounds from timed children, marking as inferred."""

    if not line.children:
        return
    starts = [c.start for c in line.children if c.start is not None]
    ends = [c.end for c in line.children if c.end is not None]
    if not starts or not ends:
        return
    child_start = min(starts)
    child_end = max(ends)
    if line.start is None:
        line.start = child_start
        line.source = TimestampSource.INFERRED.value
    if line.end is None:
        line.end = child_end
        line.source = TimestampSource.INFERRED.value


def _document(
    lines: list[LyricUnit],
    *,
    fmt: str,
    sync_type: str,
    language: str | None,
    metadata: dict[str, Any] | None = None,
) -> LyricDocument:
    """Assemble a document and compute the finest genuinely annotated level."""

    levels: set[str] = set()
    stack = list(lines)
    while stack:
        unit = stack.pop()
        if unit.has_timing or unit.level == AnnotationLevel.LINE.value:
            levels.add(unit.level)
        stack.extend(unit.children)

    order = [lvl.value for lvl in AnnotationLevel]
    max_level = AnnotationLevel.LINE.value
    for candidate in reversed(order):
        if candidate in levels:
            max_level = candidate
            break

    plain = "\n".join(line.text for line in lines)
    return LyricDocument(
        plain_text=plain,
        lines=lines,
        format=fmt,
        sync_type=sync_type,
        language=language,
        max_level=max_level,
        metadata=dict(metadata or {}),
    )


# --------------------------------------------------------------------------- #
# TTML
# --------------------------------------------------------------------------- #


def _span_role(node: Any) -> str | None:
    if node is None:
        return None
    raw = node.get("ttm:role") or node.get("role") or ""
    val = str(raw).strip().lower()
    return val or None


def _song_part(node: Any) -> str | None:
    """Read the song-section label from Apple Music or lrc.red TTML."""

    if node is None:
        return None
    raw = (
        node.get("itunes:songPart")
        or node.get("lrc:songPart")
        or node.get("songPart")
        or ""
    )
    val = str(raw).strip()
    return val or None


def _span_agent(node: Any) -> str | None:
    if node is None:
        return None
    raw = node.get("ttm:agent") or node.get("agent") or ""
    val = str(raw).strip()
    return val or None


def _extract_ttml_spans(
    paragraph: Any,
    base: TimeBase,
    *,
    inherited_role: str | None = None,
    inherited_agent: str | None = None,
    inherited_part: str | None = None,
) -> tuple[list[LyricUnit], bool]:
    """Extract word and syllable units from a TTML ``<p>`` or ``x-bg`` ``<span>``.

    Adjacent ``<span>`` elements with no intervening whitespace belong to the
    same word as syllables (e.g. ``<span>No</span><span>thing</span>``).
    Nested ``<span ttm:role="x-bg">`` containers are recursively unpacked as
    backing-vocal words without merging into preceding lead-vocal words.
    """

    top_spans = [
        child for child in paragraph.find_all("span", recursive=False)
        if child.get_text(strip=True)
    ]
    if not top_spans:
        return [], False

    # Sequence of either ("group", [...]) or ("units", [LyricUnit, ...]) so ordering is preserved.
    items: list[tuple[str, Any]] = []
    current_group: list[tuple[Any, str]] = []
    saw_syllable_split = False

    def _flush_group() -> None:
        if current_group:
            items.append(("group", list(current_group)))
            current_group.clear()

    for child in paragraph.children:
        tag_name = getattr(child, "name", None)
        if tag_name is None:
            text_node = str(child)
            if current_group and any(ch.isspace() for ch in text_node):
                _flush_group()
        elif tag_name == "span":
            c_role = _span_role(child) or inherited_role
            c_agent = _span_agent(child) or inherited_agent
            has_nested_spans = bool(
                [sub for sub in child.find_all("span", recursive=False) if sub.get_text(strip=True)]
            )
            # Container span (especially ttm:role="x-bg") wrapping multiple backing-vocal spans
            if c_role == "x-bg" and has_nested_spans:
                _flush_group()
                bg_words, bg_syl = _extract_ttml_spans(
                    child,
                    base,
                    inherited_role="x-bg",
                    inherited_agent=c_agent,
                    inherited_part=inherited_part,
                )
                if bg_syl:
                    saw_syllable_split = True
                if bg_words:
                    items.append(("units", bg_words))
                continue

            span_text = _clean_text(child.get_text("", strip=False))
            if not span_text:
                continue
            raw_inner = child.get_text("", strip=False)
            if c_role == "x-bg" and inherited_role != "x-bg":
                # Keep leaf x-bg spans separate from adjacent lead spans
                _flush_group()
                s_start = _safe_ttml_time(child.get("begin"), base)
                s_end = _safe_ttml_time(child.get("end"), base)
                items.append(
                    (
                        "units",
                        [
                            LyricUnit(
                                level=AnnotationLevel.WORD.value,
                                text=span_text,
                                start=s_start,
                                end=s_end,
                                role="x-bg",
                                agent=c_agent,
                                song_part=inherited_part,
                                is_background=True,
                            )
                        ],
                    )
                )
                continue

            if current_group and raw_inner[:1].isspace():
                _flush_group()
            current_group.append((child, span_text))
            if raw_inner[-1:].isspace():
                _flush_group()
        elif tag_name == "br" and current_group:
            _flush_group()

    _flush_group()

    words: list[LyricUnit] = []
    for kind, payload in items:
        if kind == "units":
            words.extend(payload)
            continue
        group = payload
        if len(group) == 1:
            span, piece = group[0]
            u_role = _span_role(span) or inherited_role
            u_agent = _span_agent(span) or inherited_agent
            u_bg = u_role == "x-bg"
            sub_spans = [
                sub for sub in span.find_all("span", recursive=False)
                if sub.get_text(strip=True)
            ]
            s_start = _safe_ttml_time(span.get("begin"), base)
            s_end = _safe_ttml_time(span.get("end"), base)
            if sub_spans:
                sub_units: list[LyricUnit] = []
                for sub in sub_spans:
                    sub_text = _clean_text(sub.get_text("", strip=False))
                    if not sub_text:
                        continue
                    sub_level = (
                        AnnotationLevel.CHARACTER.value
                        if len(sub_text) == 1 and len(sub_spans) >= max(2, len(piece) - 1)
                        else AnnotationLevel.SYLLABLE.value
                    )
                    sub_units.append(
                        LyricUnit(
                            level=sub_level,
                            text=sub_text,
                            start=_safe_ttml_time(sub.get("begin"), base),
                            end=_safe_ttml_time(sub.get("end"), base),
                            role=u_role,
                            agent=u_agent,
                            song_part=inherited_part,
                            is_background=u_bg,
                        )
                    )
                if sub_units:
                    saw_syllable_split = True
                w_start = s_start if s_start is not None else min((u.start for u in sub_units if u.start is not None), default=None)
                w_end = s_end if s_end is not None else max((u.end for u in sub_units if u.end is not None), default=None)
                words.append(
                    LyricUnit(
                        level=AnnotationLevel.WORD.value,
                        text=piece,
                        start=w_start,
                        end=w_end,
                        role=u_role,
                        agent=u_agent,
                        song_part=inherited_part,
                        is_background=u_bg,
                        children=sub_units,
                    )
                )
            else:
                words.append(
                    LyricUnit(
                        level=AnnotationLevel.WORD.value,
                        text=piece,
                        start=s_start,
                        end=s_end,
                        role=u_role,
                        agent=u_agent,
                        song_part=inherited_part,
                        is_background=u_bg,
                    )
                )
        else:
            saw_syllable_split = True
            syllables: list[LyricUnit] = []
            combined_parts: list[str] = []
            grp_role = inherited_role
            grp_agent = inherited_agent
            for span, piece in group:
                combined_parts.append(piece)
                s_role = _span_role(span) or inherited_role
                s_agent = _span_agent(span) or inherited_agent
                if s_role == "x-bg":
                    grp_role = "x-bg"
                if s_agent and not grp_agent:
                    grp_agent = s_agent
                s_start = _safe_ttml_time(span.get("begin"), base)
                s_end = _safe_ttml_time(span.get("end"), base)
                syllables.append(
                    LyricUnit(
                        level=AnnotationLevel.SYLLABLE.value,
                        text=piece,
                        start=s_start,
                        end=s_end,
                        role=s_role,
                        agent=s_agent,
                        song_part=inherited_part,
                        is_background=(s_role == "x-bg"),
                    )
                )
            starts = [u.start for u in syllables if u.start is not None]
            ends = [u.end for u in syllables if u.end is not None]
            words.append(
                LyricUnit(
                    level=AnnotationLevel.WORD.value,
                    text="".join(combined_parts),
                    start=min(starts) if starts else None,
                    end=max(ends) if ends else None,
                    source=TimestampSource.INFERRED.value if (starts and ends) else TimestampSource.ANNOTATION.value,
                    role=grp_role,
                    agent=grp_agent,
                    song_part=inherited_part,
                    is_background=(grp_role == "x-bg"),
                    children=syllables,
                )
            )

    return words, saw_syllable_split


def _safe_ttml_time(raw: Any, base: TimeBase) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return parse_ttml_time(text, base)


def parse_ttml(payload: str) -> LyricDocument:
    """Parse Apple Music / Better Lyrics TTML with line, word and syllable spans."""

    try:
        soup = BeautifulSoup(payload, "xml")
    except Exception as exc:  # pragma: no cover
        raise LyricsParseError(f"Could not parse TTML: {exc}") from exc

    root = soup.find("tt")
    if root is None:
        raise LyricsParseError("TTML payload has no <tt> root element.")

    tick_rate = _float_attr(root, "ttp:tickRate", 0.0) or 0.0
    frame_rate = _float_attr(root, "ttp:frameRate", 0.0) or 0.0
    base = TimeBase(tick_rate=tick_rate, frame_rate=frame_rate)

    language = (root.get("xml:lang") or root.get("lang") or "").strip() or None
    head = soup.find("head")
    metadata = _read_ttml_metadata(head)

    timing_modes = {
        (root.get("itunes:timing") or "").lower(),
        (root.get("composer:timing") or "").lower(),
        (root.get("lrc:timing") or "").lower(),
    }

    lines: list[LyricUnit] = []
    body = soup.find("body")
    if body is not None and body.get("dur"):
        try:
            body_dur = _safe_ttml_time(body.get("dur"), base)
        except LyricsParseError:
            body_dur = None
        if body_dur is not None and body_dur > 0:
            metadata.setdefault("duration_seconds", round(float(body_dur), 3))
    divs = body.find_all("div", recursive=False) if body else []
    containers = divs if divs else ([body] if body else [soup])

    any_word_spans = False
    any_syllables = False

    for container in containers:
        part_name = _song_part(container)
        paragraphs = container.find_all("p", recursive=False)
        if not paragraphs and container is not soup:
            paragraphs = container.find_all("p")
        for paragraph in paragraphs:
            text_content = _paragraph_text(paragraph)
            if not text_content.strip():
                continue
            p_role = _span_role(paragraph)
            p_agent = _span_agent(paragraph)
            p_part = _song_part(paragraph) or part_name
            line_start = _safe_ttml_time(paragraph.get("begin"), base)
            line_end = _safe_ttml_time(paragraph.get("end"), base)
            line = LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=_clean_text(text_content),
                start=line_start,
                end=line_end,
                role=p_role,
                agent=p_agent,
                song_part=p_part,
                is_background=(p_role == "x-bg"),
            )
            words, saw_syl = _extract_ttml_spans(
                paragraph,
                base,
                inherited_role=p_role,
                inherited_agent=p_agent,
                inherited_part=p_part,
            )
            if words:
                any_word_spans = True
                if saw_syl:
                    any_syllables = True
                line.children = words
                _ensure_line_bounds(line)
            lines.append(line)

    if not lines:
        raise LyricsParseError("TTML payload contains no lyric paragraphs.")

    if "syllable" in timing_modes or "word" in timing_modes or any_word_spans or any_syllables:
        sync_type = SyncType.RICHSYNC.value
    elif "line" in timing_modes or any(line.has_timing for line in lines):
        sync_type = SyncType.LINESYNC.value
    else:
        sync_type = SyncType.PLAIN.value

    doc = _document(lines, fmt="ttml", sync_type=sync_type, language=language, metadata=metadata)
    if not doc.language and metadata.get("language"):
        doc.language = str(metadata["language"])
    return doc


def _float_attr(node: Any, name: str, default: float) -> float | None:
    value = node.get(name) if node is not None else None
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_ttml_metadata(head: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if head is None:
        return metadata
    title = head.find("ttm:title")
    if title and title.get_text(strip=True):
        metadata["title"] = _clean_text(title.get_text(" ", strip=True))
    desc = head.find("ttm:desc")
    if desc and desc.get_text(strip=True):
        metadata["description"] = _clean_text(desc.get_text(" ", strip=True))

    artists: list[str] = []
    songwriters: list[str] = []
    for meta in head.find_all("composer:meta"):
        key = meta.get("key")
        value = meta.get("value")
        if key and value:
            cleaned = _clean_text(value)
            if key == "artists":
                artists.append(cleaned)
            elif key == "songwriter":
                songwriters.append(cleaned)
            else:
                metadata[key] = cleaned
    if artists:
        metadata["artists"] = artists
        metadata.setdefault("artist", ", ".join(artists))
    if songwriters:
        metadata["songwriters"] = songwriters

    agents: dict[str, str] = {}
    for agent in head.find_all("ttm:agent"):
        aid = agent.get("xml:id")
        if aid:
            name_node = agent.find("ttm:name")
            name = _clean_text(name_node.get_text(" ", strip=True)) if name_node else _clean_text(agent.get_text(" ", strip=True))
            agents[str(aid)] = name
            metadata[f"agent:{aid}"] = name
    if agents:
        metadata["agents"] = agents

    # lrc.red nests credits in its own <sourceMetadata> namespace.
    lrc_songwriters = [
        _clean_text(node.get_text(" ", strip=True))
        for node in head.find_all("songwriter")
        if node.get_text(strip=True)
    ]
    if lrc_songwriters and "songwriters" not in metadata:
        metadata["songwriters"] = lrc_songwriters
    for tag_name, meta_key in (
        ("isrc", "isrc"),
        ("album", "album"),
        ("artist", "artist"),
        ("title", "title"),
    ):
        if meta_key not in metadata:
            node = head.find(tag_name)
            if node and node.get_text(strip=True):
                metadata[meta_key] = _clean_text(node.get_text(" ", strip=True))
    # ``lyricOffset`` records the offset of the audio used when syncing; it is a
    # provenance hint only, because the served timestamps are already absolute.
    for audio_node in head.find_all("audio"):
        offset = audio_node.get("lyricOffset")
        if offset not in (None, ""):
            metadata["lyric_offset"] = str(offset)
    return metadata


def _paragraph_text(paragraph: Any) -> str:
    """Flatten a paragraph's visible text, respecting contiguous syllable & x-bg spans."""

    parts: list[str] = []

    def walk(node: Any) -> None:
        for child in getattr(node, "children", []):
            if getattr(child, "name", None) is None:
                parts.append(str(child))
            else:
                if child.name == "br":
                    parts.append(" ")
                elif child.name == "span" and _span_role(child) == "x-bg":
                    if parts and not parts[-1].endswith((" ", "\t", "\n")):
                        parts.append(" ")
                    walk(child)
                    parts.append(" ")
                else:
                    walk(child)

    walk(paragraph)
    text = "".join(parts)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# LRC
# --------------------------------------------------------------------------- #

_LRC_LINE_RE = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_LRC_WORD_RE = re.compile(r"<\s*(\d{1,3})\s*:\s*(\d{1,2}(?:[.:]\d{1,3})?)\s*>\s*([^<]*)")
_ID_TAG_RE = re.compile(
    r"\[\s*(ar|ti|al|au|length|offset|by|re|ve|la|lang)\s*:\s*([^\]]*?)\s*\]",
    re.IGNORECASE,
)


def _lrc_seconds(minutes: str, seconds_text: str) -> float:
    cleaned = seconds_text.replace(":", ".").replace(",", ".")
    return int(minutes) * 60 + float(cleaned)


def _parse_lrc_length_seconds(raw: str | None) -> float | None:
    text = (raw or "").strip()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            if len(parts) == 2:
                return round(int(parts[0]) * 60 + float(parts[1]), 3)
            if len(parts) == 3:
                return round(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]), 3)
        except ValueError:
            return None
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return round(val, 3) if math.isfinite(val) and val > 0 else None


def _parse_lrc_offset_ms(raw: str | None) -> float | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def parse_lrc(payload: str, *, apply_offset: bool = False) -> LyricDocument:
    """Parse LRC with optional enhanced per-word ``<mm:ss.xx>`` tags.

    Does NOT invent word timestamps when only line tags exist.
    Stores ``[offset:...]`` as ``metadata["offset_ms"]`` and only shifts
    timestamps when *apply_offset* is explicitly ``True``.
    """

    id_tags: dict[str, str] = {}
    for match in _ID_TAG_RE.finditer(payload):
        id_tags.setdefault(match.group(1).lower(), match.group(2).strip())

    offset_ms = _parse_lrc_offset_ms(id_tags.get("offset"))
    offset_shift_s = (-offset_ms / 1000.0) if (apply_offset and offset_ms is not None) else 0.0

    raw_lines: list[tuple[float, str, bool]] = []
    for row in payload.splitlines():
        text_row = row.strip()
        if not text_row:
            continue
        timestamps = _LRC_LINE_RE.findall(row)
        if not timestamps:
            continue
        remainder = _LRC_LINE_RE.sub("", row).strip()
        is_bg = remainder.lower().startswith("[bg]")
        if is_bg:
            remainder = remainder[4:].lstrip()
        for minutes, seconds_text in timestamps:
            total = _lrc_seconds(minutes, seconds_text)
            if offset_shift_s:
                total = max(0.0, total + offset_shift_s)
            raw_lines.append((total, remainder, is_bg))

    if not raw_lines:
        raise LyricsParseError("LRC payload contains no timed lines.")

    raw_lines.sort(key=lambda item: item[0])

    lines: list[LyricUnit] = []
    any_word_tags = False

    for index, (start, text, is_bg) in enumerate(raw_lines):
        stripped_text = _clean_text(re.sub(r"<[^>]*>", "", text))
        if not stripped_text:
            continue
        next_start = raw_lines[index + 1][0] if index + 1 < len(raw_lines) else None
        has_word_tags = bool(_LRC_WORD_RE.search(text))

        if has_word_tags:
            any_word_tags = True
            children = _parse_enhanced_lrc_words(
                text, line_end_hint=next_start, offset_shift_s=offset_shift_s
            )
            if is_bg:
                for child in children:
                    child.is_background = True
                    child.role = "x-bg"
            end = (
                children[-1].end
                if children and children[-1].end is not None
                else (float(next_start) if next_start is not None else None)
            )
            line = LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=stripped_text,
                start=round(float(start), 4),
                end=round(float(end), 4) if end is not None else None,
                role="x-bg" if is_bg else None,
                is_background=is_bg,
                children=children,
            )
            _ensure_line_bounds(line)
        else:
            end = round(float(next_start), 4) if next_start is not None and next_start >= start else None
            line = LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=stripped_text,
                start=round(float(start), 4),
                end=end,
                source=TimestampSource.ANNOTATION.value,
                role="x-bg" if is_bg else None,
                is_background=is_bg,
            )
        lines.append(line)

    if not lines:
        raise LyricsParseError("LRC payload contains no lyric lines with text.")

    sync_type = SyncType.RICHSYNC.value if any_word_tags else SyncType.LINESYNC.value
    language = (id_tags.get("la") or id_tags.get("lang") or "").strip() or None
    lrc_meta: dict[str, Any] = {}
    if id_tags.get("ti"):
        lrc_meta["title"] = id_tags["ti"]
    if id_tags.get("ar"):
        lrc_meta["artist"] = id_tags["ar"]
    if id_tags.get("al"):
        lrc_meta["album"] = id_tags["al"]
    if id_tags.get("au"):
        lrc_meta["author"] = id_tags["au"]
    if id_tags.get("by"):
        lrc_meta["by"] = id_tags["by"]
    if id_tags.get("re"):
        lrc_meta["re"] = id_tags["re"]
    if id_tags.get("ve"):
        lrc_meta["ve"] = id_tags["ve"]
    if id_tags.get("length"):
        lrc_meta["length"] = id_tags["length"]
        parsed_len = _parse_lrc_length_seconds(id_tags["length"])
        if parsed_len is not None:
            lrc_meta["length_seconds"] = parsed_len
            lrc_meta["duration_seconds"] = parsed_len
    if id_tags.get("offset") is not None and id_tags.get("offset") != "":
        lrc_meta["offset"] = id_tags["offset"]
        if offset_ms is not None:
            lrc_meta["offset_ms"] = int(round(offset_ms)) if float(offset_ms).is_integer() else offset_ms
    return _document(lines, fmt="lrc", sync_type=sync_type, language=language, metadata=lrc_meta)


def _parse_enhanced_lrc_words(
    text: str, *, line_end_hint: float | None = None, offset_shift_s: float = 0.0
) -> list[LyricUnit]:
    """Extract ``<mm:ss.xx>word`` pairs from an enhanced LRC line."""

    children: list[LyricUnit] = []
    for match in _LRC_WORD_RE.finditer(text):
        start = _lrc_seconds(match.group(1), match.group(2))
        if offset_shift_s:
            start = max(0.0, start + offset_shift_s)
        word = _clean_text(match.group(3))
        if not word:
            if children and children[-1].end is None and children[-1].start is not None:
                children[-1].end = round(max(children[-1].start, start), 4)
            continue
        children.append(
            LyricUnit(
                level=AnnotationLevel.WORD.value,
                text=word,
                start=round(start, 4),
                end=None,
            )
        )
    for index, child in enumerate(children):
        if child.end is not None:
            continue
        following = children[index + 1].start if index + 1 < len(children) else None
        if following is not None and child.start is not None:
            child.end = round(max(child.start, following), 4)
        elif line_end_hint is not None and child.start is not None and line_end_hint >= child.start:
            child.end = round(line_end_hint, 4)
    return children


# --------------------------------------------------------------------------- #
# Timestamp sanity validation
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class TimestampSanityReport:
    """Validation findings for timestamps on a parsed :class:`LyricDocument`."""

    valid: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    negative_count: int = 0
    inverted_count: int = 0
    non_monotonic_lines: int = 0
    non_monotonic_children: int = 0
    out_of_duration_count: int = 0
    degenerate_zero_count: int = 0
    min_timestamp: float | None = None
    max_timestamp: float | None = None
    timed_line_count: int = 0
    timed_word_count: int = 0
    timed_subword_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "negative_count": self.negative_count,
            "inverted_count": self.inverted_count,
            "non_monotonic_lines": self.non_monotonic_lines,
            "non_monotonic_children": self.non_monotonic_children,
            "out_of_duration_count": self.out_of_duration_count,
            "degenerate_zero_count": self.degenerate_zero_count,
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
            "timed_line_count": self.timed_line_count,
            "timed_word_count": self.timed_word_count,
            "timed_subword_count": self.timed_subword_count,
        }


def _is_finite_num(value: float | None) -> bool:
    return value is not None and math.isfinite(float(value))


def validate_document_timestamps(
    doc: LyricDocument,
    *,
    duration_s: float | None = None,
    duration_tolerance_s: float = 15.0,
) -> TimestampSanityReport:
    """Validate monotonicity, non-negativity, interval ordering, and duration bounds."""

    issues: list[str] = []
    warnings: list[str] = []
    if not doc.lines:
        return TimestampSanityReport(valid=False, issues=["empty_lyrics"])

    negative_count = 0
    inverted_count = 0
    non_monotonic_lines = 0
    non_monotonic_children = 0
    out_of_duration_count = 0
    degenerate_zero_count = 0
    timed_line_count = 0
    timed_word_count = 0
    timed_subword_count = 0
    min_ts: float | None = None
    max_ts: float | None = None

    upper_bound: float | None = None
    if duration_s is not None and math.isfinite(duration_s) and duration_s > 0:
        upper_bound = float(duration_s) + max(float(duration_tolerance_s), float(duration_s) * 0.15)

    def _record_ts(val: float | None, *, is_end: bool = False) -> None:
        nonlocal negative_count, out_of_duration_count, min_ts, max_ts
        if val is None:
            return
        if not math.isfinite(val) or val < -1e-4:
            negative_count += 1
            return
        v = max(0.0, float(val))
        min_ts = v if min_ts is None else min(min_ts, v)
        max_ts = v if max_ts is None else max(max_ts, v)
        if upper_bound is not None:
            limit = upper_bound + (5.0 if is_end else 0.0)
            if v > limit:
                out_of_duration_count += 1

    prev_line_start_by_agent: dict[str, float] = {}

    for line in doc.lines:
        if line.start is not None or line.end is not None:
            if line.start is not None:
                timed_line_count += 1
            _record_ts(line.start, is_end=False)
            _record_ts(line.end, is_end=True)
            if _is_finite_num(line.start) and _is_finite_num(line.end) and float(line.end) < float(line.start) - 0.05:
                inverted_count += 1
            if not line.is_background and _is_finite_num(line.start):
                agent_key = line.agent or "_default"
                prev = prev_line_start_by_agent.get(agent_key)
                if prev is not None and float(line.start) < prev - 0.5:
                    non_monotonic_lines += 1
                prev_line_start_by_agent[agent_key] = max(prev, float(line.start)) if prev is not None else float(line.start)

        prev_word_start_by_stream: dict[bool, float] = {}
        for word in line.children:
            if word.start is not None or word.end is not None:
                if word.start is not None:
                    timed_word_count += 1
                _record_ts(word.start, is_end=False)
                _record_ts(word.end, is_end=True)
                if _is_finite_num(word.start) and _is_finite_num(word.end) and float(word.end) < float(word.start) - 0.05:
                    inverted_count += 1
                if _is_finite_num(word.start):
                    stream = bool(word.is_background)
                    prev_w = prev_word_start_by_stream.get(stream)
                    if prev_w is not None and float(word.start) < prev_w - 0.1:
                        non_monotonic_children += 1
                    prev_word_start_by_stream[stream] = max(prev_w, float(word.start)) if prev_w is not None else float(word.start)

            prev_syl_start: float | None = None
            for syl in word.children:
                if syl.start is not None or syl.end is not None:
                    if syl.start is not None:
                        timed_subword_count += 1
                    _record_ts(syl.start, is_end=False)
                    _record_ts(syl.end, is_end=True)
                    if _is_finite_num(syl.start) and _is_finite_num(syl.end) and float(syl.end) < float(syl.start) - 0.05:
                        inverted_count += 1
                    if _is_finite_num(syl.start):
                        if prev_syl_start is not None and float(syl.start) < prev_syl_start - 0.05:
                            non_monotonic_children += 1
                        prev_syl_start = max(prev_syl_start, float(syl.start)) if prev_syl_start is not None else float(syl.start)

    if timed_line_count == 0 and timed_word_count == 0 and timed_subword_count == 0:
        warnings.append("untimed_plain")
        return TimestampSanityReport(
            valid=True,
            issues=issues,
            warnings=warnings,
        )

    if timed_line_count >= 3 and max_ts is not None and max_ts <= 0.01:
        degenerate_zero_count = timed_line_count
        issues.append("degenerate_zero_timestamps")

    if negative_count > 0:
        issues.append("negative_timestamps")
    if inverted_count > 0:
        issues.append("inverted_intervals")
    if non_monotonic_lines > 0:
        issues.append("non_monotonic_lines")
    if non_monotonic_children > 2 or (
        timed_word_count > 0 and non_monotonic_children / float(max(1, timed_word_count)) > 0.15
    ):
        issues.append("non_monotonic_children")
    elif non_monotonic_children > 0:
        warnings.append("minor_non_monotonic_children")
    if out_of_duration_count > 0:
        issues.append("timestamps_exceed_duration")
    elif duration_s is None:
        doc_dur = doc.metadata.get("duration_seconds")
        if isinstance(doc_dur, (int, float)) and doc_dur > 0 and max_ts is not None and max_ts > float(doc_dur) + 30.0:
            warnings.append("timestamps_exceed_document_duration")

    return TimestampSanityReport(
        valid=len(issues) == 0,
        issues=issues,
        warnings=warnings,
        negative_count=negative_count,
        inverted_count=inverted_count,
        non_monotonic_lines=non_monotonic_lines,
        non_monotonic_children=non_monotonic_children,
        out_of_duration_count=out_of_duration_count,
        degenerate_zero_count=degenerate_zero_count,
        min_timestamp=round(min_ts, 4) if min_ts is not None else None,
        max_timestamp=round(max_ts, 4) if max_ts is not None else None,
        timed_line_count=timed_line_count,
        timed_word_count=timed_word_count,
        timed_subword_count=timed_subword_count,
    )


# --------------------------------------------------------------------------- #
# NetEase YRC / QQ QRC / KuGou KRC word-level parsers
# --------------------------------------------------------------------------- #

_MS_LINE_RE = re.compile(r"^\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\](.*)$")
_YRC_WORD_RE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)(?:\s*,\s*-?\d+)?\s*\)")
_QRC_WORD_RE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)(?:\s*,\s*-?\d+)?\s*\)")
_KRC_WORD_RE = re.compile(r"<\s*(-?\d+)\s*,\s*(-?\d+)(?:\s*,\s*-?\d+)?\s*>")

_YRC_LINE_DETECT_RE = re.compile(
    r"(?:^|\n)\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*\(\s*-?\d+\s*,\s*-?\d+(?:\s*,\s*-?\d+)?\s*\)",
)
_KRC_LINE_DETECT_RE = re.compile(
    r"(?:^|\n)\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*<\s*-?\d+\s*,\s*-?\d+(?:\s*,\s*-?\d+)?\s*>",
)
_QRC_LINE_DETECT_RE = re.compile(
    r"(?:^|\n)\s*\[\s*-?\d+\s*,\s*-?\d+\s*\][^\r\n]*?\(\s*-?\d+\s*,\s*-?\d+(?:\s*,\s*-?\d+)?\s*\)",
)
_QRC_ATTR_DOUBLE_RE = re.compile(
    r'LyricContent\s*=\s*"(.*?)"(?=\s*(?:/?>|[A-Za-z_][A-Za-z0-9_:-]*\s*=))',
    re.IGNORECASE | re.DOTALL,
)
_QRC_ATTR_SINGLE_RE = re.compile(
    r"LyricContent\s*=\s*'(.*?)'(?=\s*(?:/?>|[A-Za-z_][A-Za-z0-9_:-]*\s*=))",
    re.IGNORECASE | re.DOTALL,
)


def _extract_id_tag_metadata(
    payload: str, *, apply_offset: bool = False
) -> tuple[dict[str, Any], str | None, float]:
    id_tags: dict[str, str] = {}
    for match in _ID_TAG_RE.finditer(payload):
        id_tags.setdefault(match.group(1).lower(), match.group(2).strip())

    offset_ms = _parse_lrc_offset_ms(id_tags.get("offset"))
    offset_shift_s = (-offset_ms / 1000.0) if (apply_offset and offset_ms is not None) else 0.0
    language = (id_tags.get("la") or id_tags.get("lang") or "").strip() or None
    meta: dict[str, Any] = {}
    if id_tags.get("ti"):
        meta["title"] = id_tags["ti"]
    if id_tags.get("ar"):
        meta["artist"] = id_tags["ar"]
    if id_tags.get("al"):
        meta["album"] = id_tags["al"]
    if id_tags.get("au"):
        meta["author"] = id_tags["au"]
    if id_tags.get("by"):
        meta["by"] = id_tags["by"]
    if id_tags.get("re"):
        meta["re"] = id_tags["re"]
    if id_tags.get("ve"):
        meta["ve"] = id_tags["ve"]
    if id_tags.get("length"):
        meta["length"] = id_tags["length"]
        parsed_len = _parse_lrc_length_seconds(id_tags["length"])
        if parsed_len is not None:
            meta["length_seconds"] = parsed_len
            meta["duration_seconds"] = parsed_len
    if id_tags.get("offset") not in (None, ""):
        meta["offset"] = id_tags["offset"]
        if offset_ms is not None:
            meta["offset_ms"] = int(round(offset_ms)) if float(offset_ms).is_integer() else offset_ms
    return meta, language, offset_shift_s


def _shift_ts(value_s: float, offset_shift_s: float) -> float:
    if not offset_shift_s:
        return value_s
    if value_s < 0:
        return value_s
    return max(0.0, value_s + offset_shift_s)


def parse_yrc(payload: str, *, apply_offset: bool = False) -> LyricDocument:
    """Parse NetEase Cloud Music ``yrc`` word-level lyrics.

    Format per line: ``[start_ms,dur_ms](word_start_ms,word_dur_ms,0)word...``
    Falls back safely to :func:`parse_lrc` when standard LRC timestamps are present.
    """

    text = (payload or "").lstrip("\ufeff")
    if not text.strip():
        raise LyricsParseError("YRC payload is empty.")

    meta, language, offset_shift_s = _extract_id_tag_metadata(text, apply_offset=apply_offset)
    credits: list[str] = []
    lines: list[LyricUnit] = []
    any_word_tags = False

    for raw_row in text.splitlines():
        row = raw_row.strip()
        if not row:
            continue
        if row.startswith("{") and row.endswith("}"):
            try:
                obj = json.loads(row)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict) and isinstance(obj.get("c"), list):
                credit_line = "".join(
                    str(part.get("tx") or "") for part in obj["c"] if isinstance(part, dict)
                ).strip()
                if credit_line:
                    credits.append(credit_line)
                continue

        m_line = _MS_LINE_RE.match(row)
        if not m_line:
            continue
        line_start_ms = int(m_line.group(1))
        line_dur_ms = int(m_line.group(2))
        remainder = m_line.group(3)

        line_start = _shift_ts(line_start_ms / 1000.0, offset_shift_s)
        line_end = (
            _shift_ts((line_start_ms + line_dur_ms) / 1000.0, offset_shift_s)
            if line_dur_ms != 0
            else None
        )

        word_matches = list(_YRC_WORD_RE.finditer(remainder))
        if word_matches:
            raw_tokens: list[str] = []
            children: list[LyricUnit] = []
            for idx, wm in enumerate(word_matches):
                tok_start = wm.end()
                tok_end = word_matches[idx + 1].start() if idx + 1 < len(word_matches) else len(remainder)
                raw_tok = remainder[tok_start:tok_end]
                raw_tokens.append(raw_tok)
                cleaned_tok = _clean_text(raw_tok)
                if not cleaned_tok:
                    continue
                w_start_ms = int(wm.group(1))
                w_dur_ms = int(wm.group(2))
                w_start = _shift_ts(w_start_ms / 1000.0, offset_shift_s)
                w_end = _shift_ts((w_start_ms + w_dur_ms) / 1000.0, offset_shift_s)
                children.append(
                    LyricUnit(
                        level=AnnotationLevel.WORD.value,
                        text=cleaned_tok,
                        start=round(w_start, 4),
                        end=round(w_end, 4),
                    )
                )
            line_text = _clean_text("".join(raw_tokens))
            if not line_text:
                continue
            if children:
                any_word_tags = True
            unit = LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=line_text,
                start=round(line_start, 4),
                end=round(line_end, 4) if line_end is not None else None,
                children=children,
            )
            if unit.end is None:
                _ensure_line_bounds(unit)
            lines.append(unit)
        else:
            line_text = _clean_text(remainder)
            if not line_text:
                continue
            eff_end = round(line_end, 4) if line_end is not None else round(line_start, 4)
            lines.append(
                LyricUnit(
                    level=AnnotationLevel.LINE.value,
                    text=line_text,
                    start=round(line_start, 4),
                    end=eff_end,
                )
            )

    if not lines:
        if _LRC_LINE_RE.search(text) or _LRC_WORD_RE.search(text):
            return parse_lrc(text, apply_offset=apply_offset)
        raise LyricsParseError("YRC payload contains no timed lines.")

    if credits:
        meta["credits"] = credits
    sync_type = SyncType.RICHSYNC.value if any_word_tags else SyncType.LINESYNC.value
    return _document(lines, fmt="yrc", sync_type=sync_type, language=language, metadata=meta)


def _extract_qrc_xml_content(payload: str) -> tuple[str, dict[str, Any]]:
    meta: dict[str, Any] = {}
    content: str | None = None
    try:
        soup = BeautifulSoup(payload, "xml")
        head = soup.find(re.compile(r"QrcHeadInfo", re.IGNORECASE))
        if head is not None:
            for k, v in head.attrs.items():
                if v not in (None, ""):
                    meta[f"qrc_{str(k).lower()}"] = str(v)
        for node in soup.find_all(True):
            for attr_key, attr_val in list(node.attrs.items()):
                if str(attr_key).lower() == "lyriccontent" and attr_val is not None:
                    content = html.unescape(str(attr_val))
                    if node.get("LyricType") or node.get("lyrictype"):
                        meta["qrc_lyric_type"] = str(node.get("LyricType") or node.get("lyrictype"))
                    break
            if content is not None:
                break
    except Exception:
        content = None

    if not content:
        for pat in (_QRC_ATTR_DOUBLE_RE, _QRC_ATTR_SINGLE_RE):
            m = pat.search(payload)
            if m:
                content = html.unescape(m.group(1))
                break

    if content is None:
        raise LyricsParseError("QRC XML payload contains no LyricContent.")
    return content, meta


def parse_qrc(payload: str, *, apply_offset: bool = False) -> LyricDocument:
    """Parse QQ Music ``QRC`` XML or plain QRC word-level lyrics with safe LRC fallback."""

    raw = (payload or "").lstrip("\ufeff")
    if not raw.strip():
        raise LyricsParseError("QRC payload is empty.")

    xml_meta: dict[str, Any] = {}
    content = raw
    lowered_head = raw.lstrip()[:512].lower()
    if "<qrcinfos" in lowered_head or "lyriccontent=" in lowered_head or "<lyric_" in lowered_head:
        content, xml_meta = _extract_qrc_xml_content(raw)

    if not content.strip():
        raise LyricsParseError("QRC LyricContent is empty.")

    # Safe fallback when LyricContent carries standard LRC rather than [start,dur] QRC.
    if not _MS_LINE_RE.search(content) and (_LRC_LINE_RE.search(content) or _LRC_WORD_RE.search(content)):
        doc = parse_lrc(content, apply_offset=apply_offset)
        if xml_meta:
            doc.metadata.update(xml_meta)
        return doc

    # If LyricContent unexpectedly uses YRC prefix-parens syntax, delegate cleanly.
    if _YRC_LINE_DETECT_RE.search(content) and not _QRC_LINE_DETECT_RE.search(content):
        doc = parse_yrc(content, apply_offset=apply_offset)
        if xml_meta:
            doc.metadata.update(xml_meta)
        return doc

    meta, language, offset_shift_s = _extract_id_tag_metadata(content, apply_offset=apply_offset)
    if xml_meta:
        meta.update(xml_meta)

    lines: list[LyricUnit] = []
    any_word_tags = False

    for raw_row in content.splitlines():
        row = raw_row.strip()
        if not row:
            continue
        m_line = _MS_LINE_RE.match(row)
        if not m_line:
            continue
        line_start_ms = int(m_line.group(1))
        line_dur_ms = int(m_line.group(2))
        remainder = m_line.group(3)

        line_start = _shift_ts(line_start_ms / 1000.0, offset_shift_s)
        line_end = (
            _shift_ts((line_start_ms + line_dur_ms) / 1000.0, offset_shift_s)
            if line_dur_ms != 0
            else None
        )

        word_matches = list(_QRC_WORD_RE.finditer(remainder))
        if word_matches:
            parsed_tokens: list[tuple[int, int, str, str]] = []
            raw_parts: list[str] = []
            cursor = 0
            for wm in word_matches:
                seg_raw = remainder[cursor : wm.start()]
                cursor = wm.end()
                raw_parts.append(seg_raw)
                seg_clean = _clean_text(seg_raw)
                w_start_ms = int(wm.group(1))
                w_dur_ms = int(wm.group(2))
                if seg_clean:
                    parsed_tokens.append((w_start_ms, w_dur_ms, seg_clean, seg_raw))
            trailing = remainder[cursor:]
            if trailing:
                raw_parts.append(trailing)

            # QRC implementations emit either absolute ms from track start or line-relative ms from 0.
            is_relative = (
                line_start_ms > 0
                and bool(parsed_tokens)
                and all(0 <= ws < line_start_ms for ws, _, _, _ in parsed_tokens)
                and max(ws + wd for ws, wd, _, _ in parsed_tokens) <= max(line_dur_ms, 0) + 1000
            )
            children: list[LyricUnit] = []
            for w_start_ms, w_dur_ms, seg_clean, _ in parsed_tokens:
                abs_start_ms = (line_start_ms + w_start_ms) if is_relative else w_start_ms
                w_start = _shift_ts(abs_start_ms / 1000.0, offset_shift_s)
                w_end = _shift_ts((abs_start_ms + w_dur_ms) / 1000.0, offset_shift_s)
                children.append(
                    LyricUnit(
                        level=AnnotationLevel.WORD.value,
                        text=seg_clean,
                        start=round(w_start, 4),
                        end=round(w_end, 4),
                    )
                )

            line_text = _clean_text("".join(raw_parts))
            if not line_text:
                continue
            if children:
                any_word_tags = True
            unit = LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=line_text,
                start=round(line_start, 4),
                end=round(line_end, 4) if line_end is not None else None,
                children=children,
            )
            if unit.end is None:
                _ensure_line_bounds(unit)
            lines.append(unit)
        else:
            line_text = _clean_text(remainder)
            if not line_text:
                continue
            eff_end = round(line_end, 4) if line_end is not None else round(line_start, 4)
            lines.append(
                LyricUnit(
                    level=AnnotationLevel.LINE.value,
                    text=line_text,
                    start=round(line_start, 4),
                    end=eff_end,
                )
            )

    if not lines:
        if _LRC_LINE_RE.search(content) or _LRC_WORD_RE.search(content):
            doc = parse_lrc(content, apply_offset=apply_offset)
            if xml_meta:
                doc.metadata.update(xml_meta)
            return doc
        raise LyricsParseError("QRC payload contains no timed lines.")

    sync_type = SyncType.RICHSYNC.value if any_word_tags else SyncType.LINESYNC.value
    return _document(lines, fmt="qrc", sync_type=sync_type, language=language, metadata=meta)


def parse_krc(payload: str, *, apply_offset: bool = False) -> LyricDocument:
    """Parse KuGou ``KRC`` word-level lyrics ``[start_ms,dur_ms]<offset_ms,dur_ms,0>word``."""

    text = (payload or "").lstrip("\ufeff")
    if not text.strip():
        raise LyricsParseError("KRC payload is empty.")

    meta, language, offset_shift_s = _extract_id_tag_metadata(text, apply_offset=apply_offset)
    lines: list[LyricUnit] = []
    any_word_tags = False

    for raw_row in text.splitlines():
        row = raw_row.strip()
        if not row:
            continue
        m_line = _MS_LINE_RE.match(row)
        if not m_line:
            continue
        line_start_ms = int(m_line.group(1))
        line_dur_ms = int(m_line.group(2))
        remainder = m_line.group(3)

        line_start = _shift_ts(line_start_ms / 1000.0, offset_shift_s)
        line_end = (
            _shift_ts((line_start_ms + line_dur_ms) / 1000.0, offset_shift_s)
            if line_dur_ms != 0
            else None
        )

        word_matches = list(_KRC_WORD_RE.finditer(remainder))
        if word_matches:
            raw_tokens: list[str] = []
            children: list[LyricUnit] = []
            for idx, wm in enumerate(word_matches):
                tok_start = wm.end()
                tok_end = word_matches[idx + 1].start() if idx + 1 < len(word_matches) else len(remainder)
                raw_tok = remainder[tok_start:tok_end]
                raw_tokens.append(raw_tok)
                cleaned_tok = _clean_text(raw_tok)
                if not cleaned_tok:
                    continue
                rel_ms = int(wm.group(1))
                w_dur_ms = int(wm.group(2))
                w_start_ms = (line_start_ms + rel_ms) if rel_ms >= 0 else rel_ms
                w_start = _shift_ts(w_start_ms / 1000.0, offset_shift_s)
                w_end = _shift_ts((w_start_ms + w_dur_ms) / 1000.0, offset_shift_s)
                children.append(
                    LyricUnit(
                        level=AnnotationLevel.WORD.value,
                        text=cleaned_tok,
                        start=round(w_start, 4),
                        end=round(w_end, 4),
                    )
                )
            line_text = _clean_text("".join(raw_tokens))
            if not line_text:
                continue
            if children:
                any_word_tags = True
            unit = LyricUnit(
                level=AnnotationLevel.LINE.value,
                text=line_text,
                start=round(line_start, 4),
                end=round(line_end, 4) if line_end is not None else None,
                children=children,
            )
            if unit.end is None:
                _ensure_line_bounds(unit)
            lines.append(unit)
        else:
            line_text = _clean_text(remainder)
            if not line_text:
                continue
            eff_end = round(line_end, 4) if line_end is not None else round(line_start, 4)
            lines.append(
                LyricUnit(
                    level=AnnotationLevel.LINE.value,
                    text=line_text,
                    start=round(line_start, 4),
                    end=eff_end,
                )
            )

    if not lines:
        if _LRC_LINE_RE.search(text) or _LRC_WORD_RE.search(text):
            return parse_lrc(text, apply_offset=apply_offset)
        raise LyricsParseError("KRC payload contains no timed lines.")

    sync_type = SyncType.RICHSYNC.value if any_word_tags else SyncType.LINESYNC.value
    return _document(lines, fmt="krc", sync_type=sync_type, language=language, metadata=meta)


# --------------------------------------------------------------------------- #
# Plain text
# --------------------------------------------------------------------------- #


def parse_plain(payload: str) -> LyricDocument:
    """Parse untimed lyrics. No timing is invented."""

    rows = [row.strip() for row in payload.splitlines()]
    rows = [row for row in rows if row]
    if not rows:
        raise LyricsParseError("Plain lyrics are empty.")
    lines = [
        LyricUnit(level=AnnotationLevel.LINE.value, text=_clean_text(row))
        for row in rows
    ]
    return _document(lines, fmt="plain", sync_type=SyncType.PLAIN.value, language=None)


def parse_any(payload: str) -> LyricDocument:
    """Dispatch on the payload's shape."""

    stripped = payload.lstrip()
    lowered_head = stripped[:2048].lower()
    if "<qrcinfos" in lowered_head or "lyriccontent=" in lowered_head:
        return parse_qrc(payload)
    if stripped.startswith("<tt") or stripped.startswith("<?xml"):
        return parse_ttml(payload)
    if _YRC_LINE_DETECT_RE.search(payload):
        return parse_yrc(payload)
    if _KRC_LINE_DETECT_RE.search(payload):
        return parse_krc(payload)
    if _QRC_LINE_DETECT_RE.search(payload) or _MS_LINE_RE.search(payload):
        return parse_qrc(payload)
    if _LRC_LINE_RE.search(payload) or _LRC_WORD_RE.search(payload):
        return parse_lrc(payload)
    return parse_plain(payload)
