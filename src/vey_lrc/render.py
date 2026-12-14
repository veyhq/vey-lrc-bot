"""Serialize aligned samples to LRC / TTML text."""

from __future__ import annotations

import re

from .models import LyricUnit, TrainingSample
from .timeparse import format_ttml_time


def _lrc_tag(seconds: float) -> str:
    total_cs = int(round(max(0.0, seconds) * 100.0))
    mm, rem_cs = divmod(total_cs, 6000)
    ss, cs = divmod(rem_cs, 100)
    return f"[{mm:02d}:{ss:02d}.{cs:02d}]"


def _lrc_tag_bare(seconds: float) -> str:
    return _lrc_tag(seconds)[1:-1]


def _xml_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_lrc(sample: TrainingSample, *, include_bg_tags: bool = False) -> str:
    """Serialize timed lines (and word tags when genuinely present) to LRC."""

    out: list[str] = []
    meta = sample.lyrics.metadata or {}
    title = sample.track.title or meta.get("title")
    artist = sample.track.artist or meta.get("artist")
    album = sample.track.album or meta.get("album")
    if title:
        out.append(f"[ti:{title}]")
    if artist:
        out.append(f"[ar:{artist}]")
    if album:
        out.append(f"[al:{album}]")
    if sample.lyrics.language:
        out.append(f"[la:{sample.lyrics.language}]")
    if sample.audio.duration > 0:
        mins = int(sample.audio.duration // 60)
        secs = int(round(sample.audio.duration % 60))
        out.append(f"[length:{mins:02d}:{secs:02d}]")
    if sample.provenance.attribution_text:
        out.append(f"[by:{sample.provenance.attribution_text}]")

    for line in sample.lyrics.lines:
        if line.start is None:
            continue
        tag = _lrc_tag(line.start)
        prefix = "[bg]" if (include_bg_tags and (line.is_background or line.role == "x-bg")) else ""
        word_children = [
            c
            for c in line.children
            if c.start is not None and c.source in {"annotation", "model_word", "model_refined", "inferred"}
        ]
        if word_children:
            parts: list[str] = []
            bg_run_open = False
            for idx, c in enumerate(word_children):
                w_txt = c.text
                is_bg_word = include_bg_tags and (c.is_background or c.role == "x-bg")
                if is_bg_word and not bg_run_open:
                    prev_bg = idx > 0 and (
                        word_children[idx - 1].is_background or word_children[idx - 1].role == "x-bg"
                    )
                    if not prev_bg and not w_txt.lstrip().startswith("("):
                        w_txt = f"({w_txt}"
                    bg_run_open = True
                if is_bg_word:
                    next_bg = idx + 1 < len(word_children) and (
                        word_children[idx + 1].is_background or word_children[idx + 1].role == "x-bg"
                    )
                    if not next_bg:
                        bg_run_open = False
                        if not w_txt.rstrip().endswith(")"):
                            w_txt = f"{w_txt})"
                parts.append(f"<{_lrc_tag_bare(c.start)}>{w_txt}")
            out.append(f"{tag}{prefix}{' '.join(parts)}")
        else:
            out.append(f"{tag}{prefix}{line.text}")
    return "\n".join(out) + "\n"


def _render_ttml_word_span(word: LyricUnit) -> str:
    if word.children and any(s.start is not None for s in word.children):
        syl_parts: list[str] = []
        for syl in word.children:
            w_attrs = []
            if syl.start is not None:
                w_attrs.append(f'begin="{format_ttml_time(syl.start)}"')
            if syl.end is not None:
                w_attrs.append(f'end="{format_ttml_time(syl.end)}"')
            attr_s = (" " + " ".join(w_attrs)) if w_attrs else ""
            syl_parts.append(f"<span{attr_s}>{_xml_escape(syl.text)}</span>")
        # Keep the word boundary explicit: word span wrapping its syllable spans.
        starts = [s.start for s in word.children if s.start is not None]
        ends = [s.end for s in word.children if s.end is not None]
        begin = word.start if word.start is not None else (min(starts) if starts else None)
        end = word.end if word.end is not None else (max(ends) if ends else None)
        w_attrs = []
        if begin is not None:
            w_attrs.append(f'begin="{format_ttml_time(begin)}"')
        if end is not None:
            w_attrs.append(f'end="{format_ttml_time(end)}"')
        attr_s = (" " + " ".join(w_attrs)) if w_attrs else ""
        return f"<span{attr_s}>{''.join(syl_parts)}</span>"
    w_attrs = []
    if word.start is not None:
        w_attrs.append(f'begin="{format_ttml_time(word.start)}"')
    if word.end is not None:
        w_attrs.append(f'end="{format_ttml_time(word.end)}"')
    attr_s = (" " + " ".join(w_attrs)) if w_attrs else ""
    return f"<span{attr_s}>{_xml_escape(word.text)}</span>"


_GENERIC_LEAD_AGENTS = frozenset({"", "v1", "lead", "main", "voice 1", "voice1", "vocal 1"})
_AGENT_DEFAULTS: dict[str, str] = {
    "v2": "Voice 2",
    "voice 2": "Voice 2",
    "voice2": "Voice 2",
    "lead 2": "Voice 2",
    "v3": "Voice 3",
    "v1000": "Harmony",
    "v2000": "Chorus",
    "group": "Chorus",
    "all": "Chorus",
    "x-bg": "Background",
    "bg": "Background",
    "back": "Background",
}


def normalize_agent_name(
    agent_id: str,
    raw_name: str | None,
    fallback_artist: str | None = None,
) -> tuple[str, bool]:
    """Normalize noisy TTML agent names; infer primary singer from ``fallback_artist``."""

    raw = str(raw_name or "").strip()
    lower = raw.lower()
    aid_lower = str(agent_id or "").strip().lower()
    artist = str(fallback_artist or "").strip()
    if (aid_lower in {"v1", "voice1", ""} and lower in _GENERIC_LEAD_AGENTS) or (
        not raw and aid_lower in {"v1", "voice1"}
    ):
        if artist:
            return artist, True
        return "Lead", False
    if lower in _AGENT_DEFAULTS:
        return _AGENT_DEFAULTS[lower], False
    if not raw:
        return _AGENT_DEFAULTS.get(aid_lower, agent_id or "Lead"), False
    return raw, False


def render_ttml(sample: TrainingSample) -> str:
    """Serialize a sample to Unison/Apple-Music TTML preserving agents, x-bg, songParts & spans."""

    doc_meta = sample.lyrics.metadata or {}
    lang = sample.lyrics.language or "und"
    raw_artist = str(sample.track.artist or doc_meta.get("artist") or "").strip()
    title = _xml_escape(sample.track.title or str(doc_meta.get("title") or ""))
    artist = _xml_escape(raw_artist)
    album = str(sample.track.album or doc_meta.get("album") or "").strip()
    isrc = str(sample.track.isrc or doc_meta.get("isrc") or "").strip()
    attrib = _xml_escape(sample.provenance.attribution_text or "")
    dur_attr = f' dur="{format_ttml_time(sample.audio.duration)}"' if sample.audio.duration > 0 else ""

    # Collect & normalize agent definitions from metadata or line attributes
    agents_map: dict[str, str] = {}
    singer_inferred = False
    if isinstance(doc_meta.get("agents"), dict):
        for aid, aname in doc_meta["agents"].items():
            norm_name, inferred = normalize_agent_name(str(aid), str(aname), raw_artist)
            agents_map[str(aid)] = norm_name
            singer_inferred = singer_inferred or inferred
    for ln in sample.lyrics.lines:
        if ln.agent and ln.agent not in agents_map:
            norm_name, inferred = normalize_agent_name(ln.agent, ln.agent, raw_artist)
            agents_map[ln.agent] = norm_name
            singer_inferred = singer_inferred or inferred
    assign_default_v1 = False
    if not agents_map and raw_artist:
        agents_map["v1"] = raw_artist
        singer_inferred = True
        assign_default_v1 = True

    primary_singer = (
        agents_map.get("v1")
        or next(iter(agents_map.values()), "")
        or raw_artist
    )

    meta_lines: list[str] = [
        f"      <ttm:title>{title}</ttm:title>",
    ]
    desc_parts = [p for p in (artist, attrib) if p]
    if desc_parts:
        meta_lines.append(f"      <ttm:desc>{' | '.join(desc_parts)}</ttm:desc>")
    if raw_artist:
        meta_lines.append(f'      <composer:meta key="artists" value="{artist}"/>')
    if primary_singer:
        meta_lines.append(f'      <composer:meta key="singer" value="{_xml_escape(primary_singer)}"/>')
    if singer_inferred:
        meta_lines.append('      <composer:meta key="singer_source" value="inferred"/>')
    if album:
        meta_lines.append(f'      <composer:meta key="album" value="{_xml_escape(album)}"/>')
    if isrc:
        meta_lines.append(f'      <composer:meta key="isrc" value="{_xml_escape(isrc)}"/>')
    for aid, aname in agents_map.items():
        meta_lines.append(f'      <ttm:agent xml:id="{_xml_escape(aid)}" type="person">')
        meta_lines.append(f"        <ttm:name>{_xml_escape(aname)}</ttm:name>")
        meta_lines.append("      </ttm:agent>")

    # Group lines into <div> sections by song_part when present
    sections: list[tuple[str | None, list[tuple[int, LyricUnit]]]] = []
    for idx, line in enumerate(sample.lyrics.lines, start=1):
        part = line.song_part
        if not sections or sections[-1][0] != part:
            sections.append((part, [(idx, line)]))
        else:
            sections[-1][1].append((idx, line))

    body_xml: list[str] = []
    for part, part_lines in sections:
        div_attrs: list[str] = []
        p_starts = [ln.start for _, ln in part_lines if ln.start is not None]
        p_ends = [ln.end for _, ln in part_lines if ln.end is not None]
        if p_starts:
            div_attrs.append(f'begin="{format_ttml_time(min(p_starts))}"')
        if p_ends:
            div_attrs.append(f'end="{format_ttml_time(max(p_ends))}"')
        if part:
            div_attrs.append(f'itunes:songPart="{_xml_escape(part)}"')
        div_attr_s = (" " + " ".join(div_attrs)) if div_attrs else ""
        body_xml.append(f"    <div{div_attr_s}>")

        for idx, line in part_lines:
            attrs = [f'itunes:key="L{idx}"']
            eff_agent = line.agent or ("v1" if (assign_default_v1 and not line.is_background) else None)
            if eff_agent:
                attrs.append(f'ttm:agent="{_xml_escape(eff_agent)}"')
            if line.is_background or line.role == "x-bg":
                attrs.append('ttm:role="x-bg"')
            if line.start is not None:
                attrs.append(f'begin="{format_ttml_time(line.start)}"')
            if line.end is not None:
                attrs.append(f'end="{format_ttml_time(line.end)}"')
            attr_str = " ".join(attrs)

            if line.children and any(c.start is not None for c in line.children):
                spans: list[str] = []
                i = 0
                n_ch = len(line.children)
                while i < n_ch:
                    word = line.children[i]
                    if (word.is_background or word.role == "x-bg") and not (line.is_background or line.role == "x-bg"):
                        # Group contiguous backing-vocal words into a single <span ttm:role="x-bg">
                        bg_group: list[LyricUnit] = []
                        while i < n_ch and (line.children[i].is_background or line.children[i].role == "x-bg"):
                            bg_group.append(line.children[i])
                            i += 1
                        bg_starts = [u.start for u in bg_group if u.start is not None]
                        bg_ends = [u.end for u in bg_group if u.end is not None]
                        bg_attrs = ['ttm:role="x-bg"']
                        if bg_starts:
                            bg_attrs.append(f'begin="{format_ttml_time(min(bg_starts))}"')
                        if bg_ends:
                            bg_attrs.append(f'end="{format_ttml_time(max(bg_ends))}"')
                        inner_bg = " ".join(_render_ttml_word_span(u) for u in bg_group)
                        spans.append(f'<span {" ".join(bg_attrs)}>{inner_bg}</span> ')
                    else:
                        spans.append(_render_ttml_word_span(word) + " ")
                        i += 1
                inner = "".join(spans).strip()
                body_xml.append(f"      <p {attr_str}>{inner}</p>")
            else:
                body_xml.append(f"      <p {attr_str}>{_xml_escape(line.text)}</p>")

        body_xml.append("    </div>")

    timing_attr = (
        ' itunes:timing="Word"'
        if sample.lyrics.max_level in {"word", "syllable", "character"}
        else ' itunes:timing="Line"'
    )
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" xmlns:ttp="http://www.w3.org/ns/ttml#parameter" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" xmlns:composer="https://composer.betterlyrics.org/ttml" ttp:timeBase="media" xml:lang="{_xml_escape(lang)}"{timing_attr}>',
            "  <head>",
            "    <metadata>",
            *meta_lines,
            "    </metadata>",
            "  </head>",
            f"  <body{dur_attr}>",
            *body_xml,
            "  </body>",
            "</tt>",
            "",
        ]
    )

