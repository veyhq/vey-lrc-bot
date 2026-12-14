"""Multilingual byte + Unicode-script hierarchical tokenizer for lyrics alignment.

Works across all scripts (Latin, Cyrillic/Ukrainian, CJK, Japanese Kana, Korean
Hangul, Arabic, Thai, Indic, etc.) with zero OOV tokens, while preserving word
and line structure from plain text, LRC, Enhanced LRC, and TTML inputs.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from .syllables import split_word_into_syllables as _split_word_into_syllables_uncached


@lru_cache(maxsize=1 << 18)
def _encode_word_bytes_cached(text: str, limit: int) -> tuple[int, ...]:
    raw_bytes = (text or "").encode("utf-8")
    if len(raw_bytes) <= limit:
        return (BOS_ID, *(b + BYTE_OFFSET for b in raw_bytes), EOS_ID)
    # Truncate at UTF-8 codepoint boundaries so multi-byte chars are never split.
    acc: list[int] = []
    for ch in text or "":
        encoded = ch.encode("utf-8")
        if len(acc) + len(encoded) > limit:
            break
        acc.extend(encoded)
    if not acc:
        acc = list(raw_bytes[:limit])
    return (BOS_ID, *(b + BYTE_OFFSET for b in acc), EOS_ID)


@lru_cache(maxsize=1 << 18)
def _split_syllables_cached(text: str, language: str | None) -> tuple[str, ...]:
    return tuple(
        _split_word_into_syllables_uncached(text, language, max_syllables=MAX_WORD_SYLLABLES)
    )

MAX_WORD_SYLLABLES = 16

# Reserved token IDs in the 0..259 byte vocabulary.
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 4  # Raw UTF-8 bytes b in [0..255] map to [4..259]
VOCAB_SIZE = 260

# Unicode general-category / script family IDs (0..11) for multilingual awareness.
SCRIPT_PAD = 0
SCRIPT_LATIN = 1
SCRIPT_CYRILLIC = 2
SCRIPT_CJK = 3
SCRIPT_HANGUL = 4
SCRIPT_KANA = 5
SCRIPT_ARABIC = 6
SCRIPT_SE_ASIAN = 7  # Thai, Lao, Khmer, Myanmar
SCRIPT_INDIC = 8
SCRIPT_DIGIT = 9
SCRIPT_PUNCT = 10
SCRIPT_OTHER = 11
NUM_SCRIPTS = 12

# Frequent languages observed across the Unison corpus + fallback bucket 0.
COMMON_LANGUAGES: tuple[str, ...] = (
    "unknown",
    "en",
    "uk",
    "ru",
    "pl",
    "ja",
    "ko",
    "zh",
    "es",
    "pt",
    "fr",
    "de",
    "it",
    "id",
    "ms",
    "th",
    "vi",
    "hi",
    "fil",
    "ta",
    "ar",
    "tr",
)
LANG_TO_ID: dict[str, int] = {code: idx for idx, code in enumerate(COMMON_LANGUAGES)}
NUM_LANGUAGES = len(COMMON_LANGUAGES) + 1  # +1 for "other"
OTHER_LANG_ID = len(COMMON_LANGUAGES)


def language_to_id(lang: str | None) -> int:
    if not lang:
        return 0
    norm = lang.strip().lower().replace("_", "-")
    if norm in LANG_TO_ID:
        return LANG_TO_ID[norm]
    base = norm.split("-", 1)[0]
    if base in LANG_TO_ID:
        return LANG_TO_ID[base]
    return OTHER_LANG_ID


def _char_script_id(ch: str) -> int:
    cat = unicodedata.category(ch)
    if cat.startswith("N"):
        return SCRIPT_DIGIT
    if cat.startswith(("P", "S")):
        return SCRIPT_PUNCT
    cp = ord(ch)
    if 0x0400 <= cp <= 0x052F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return SCRIPT_CYRILLIC
    if 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
        return SCRIPT_KANA
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
        return SCRIPT_HANGUL
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF:
        return SCRIPT_CJK
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
        return SCRIPT_ARABIC
    if 0x0E00 <= cp <= 0x0EFF or 0x1000 <= cp <= 0x109F or 0x1780 <= cp <= 0x17FF:
        return SCRIPT_SE_ASIAN
    if 0x0900 <= cp <= 0x0DFF:
        return SCRIPT_INDIC
    if (0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return SCRIPT_LATIN
    return SCRIPT_OTHER


def _is_cjk_or_kana_or_thai(ch: str) -> bool:
    sid = _char_script_id(ch)
    return sid in {SCRIPT_CJK, SCRIPT_KANA, SCRIPT_SE_ASIAN}


def split_line_into_units(text: str) -> list[str]:
    """Tokenize a plain lyric line into alignable word/character-group units.

    Space-separated scripts split on whitespace; non-spaced scripts (CJK, Kana,
    Thai) split into individual characters so Japanese/Chinese/Thai lines align
    cleanly even when no space exists.
    """

    tokens: list[str] = []
    for raw_piece in (text or "").strip().split():
        buf: list[str] = []
        for ch in raw_piece:
            if _is_cjk_or_kana_or_thai(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf.clear()
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    return tokens


def _dominant_script(text: str) -> int:
    counts: dict[int, int] = {}
    for ch in text:
        if ch.isspace():
            continue
        sid = _char_script_id(ch)
        if sid == SCRIPT_PUNCT:
            continue
        counts[sid] = counts.get(sid, 0) + 1
    if not counts:
        return SCRIPT_PUNCT
    return max(counts.items(), key=lambda kv: kv[1])[0]


NUM_AGENTS = 8


def agent_to_id(agent: str | None) -> int:
    if not agent:
        return 0
    s = agent.strip().lower()
    if s in {"v1", "lead", "main"}:
        return 1
    if s in {"v2", "feat", "duet"}:
        return 2
    if s in {"v3"}:
        return 3
    if s in {"v4"}:
        return 4
    if s in {"v1000", "group", "chorus", "all"}:
        return 5
    if s in {"x-bg", "bg", "back"}:
        return 6
    return 7


@dataclass
class TokenizedWord:
    """Single word/unit prepared for model input & optional supervision."""

    text: str
    line_index: int
    word_index_in_line: int
    byte_ids: list[int]
    script_id: int
    syllable_count: int = 1
    is_background: bool = False
    agent_id: int = 0
    agent_name: str | None = None
    song_part: str | None = None
    start: float | None = None
    end: float | None = None
    syllable_texts: list[str] = field(default_factory=list)
    syllable_starts: list[float] = field(default_factory=list)
    syllable_ends: list[float] = field(default_factory=list)
    has_syllable_timing: bool = False


def _extract_word_syllables(
    raw_children: list[dict[str, Any]],
    word_text: str,
    language: str | None,
    word_start: float | None,
    word_end: float | None,
) -> tuple[list[str], list[float], list[float], bool]:
    """Extract gold syllable spans when present, otherwise orthographic splits."""

    syls = [c for c in raw_children if str(c.get("text") or "")]
    if not syls:
        texts = list(_split_syllables_cached(word_text, language))
        return texts or [word_text], [], [], False

    texts: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    timed = True
    for c in syls:
        texts.append(str(c.get("text") or ""))
        cs = c.get("start")
        ce = c.get("end")
        if cs is not None and ce is not None and float(ce) >= float(cs):
            starts.append(float(cs))
            ends.append(float(ce))
        else:
            timed = False
    if len(texts) > MAX_WORD_SYLLABLES:
        texts = [*texts[: MAX_WORD_SYLLABLES - 1], "".join(texts[MAX_WORD_SYLLABLES - 1 :])]
        if timed and len(starts) >= MAX_WORD_SYLLABLES:
            starts = starts[:MAX_WORD_SYLLABLES]
            ends = [*ends[: MAX_WORD_SYLLABLES - 1], ends[-1]]
    if not timed:
        return texts, [], [], False
    if word_start is not None and starts:
        starts[0] = min(starts[0], float(word_start)) if word_start <= ends[0] else starts[0]
    if word_end is not None and ends:
        ends[-1] = max(ends[-1], float(word_end)) if word_end >= starts[-1] else ends[-1]
    return texts, starts, ends, bool(starts)


@dataclass
class TokenizedLine:
    """Line metadata & optional gold line timing."""

    text: str
    line_index: int
    word_start_idx: int
    word_end_idx: int  # exclusive
    is_background: bool = False
    agent_name: str | None = None
    song_part: str | None = None
    start: float | None = None
    end: float | None = None


@dataclass
class TokenizedLyrics:
    """Encoded multilingual lyrics hierarchy ready to batch into tensors."""

    language_id: int
    lines: list[TokenizedLine] = field(default_factory=list)
    words: list[TokenizedWord] = field(default_factory=list)
    has_bg_annotations: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    @property
    def num_words(self) -> int:
        return len(self.words)


class MultilingualLyricTokenizer:
    """Encodes plain text, ``LyricDocument`` dicts, or ``LyricUnit`` hierarchies."""

    def __init__(self, *, max_word_bytes: int = 32) -> None:
        self.max_word_bytes = max(8, int(max_word_bytes))

    def encode_plain_text(self, text: str, *, language: str | None = None) -> TokenizedLyrics:
        """Encode plain multi-line lyrics (Stage 1 / full alignment input)."""

        raw_lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        return self.encode_lines_payload(
            [{"text": ln, "start": None, "end": None} for ln in raw_lines],
            language=language,
        )

    def encode_lyrics_dict(self, lyrics_dict: dict[str, Any]) -> TokenizedLyrics:
        """Encode parsed Unison/manifest ``lyrics`` payload preserving any timings & roles."""

        lines_payload = lyrics_dict.get("lines") or []
        lang = lyrics_dict.get("language")
        if not lines_payload and lyrics_dict.get("plain_text"):
            return self.encode_plain_text(str(lyrics_dict["plain_text"]), language=lang)
        fmt = str(lyrics_dict.get("format") or "").lower()
        has_bg = bool(lyrics_dict.get("has_background_vocals")) or fmt == "ttml"
        tok = self.encode_lines_payload(
            lines_payload,
            language=lang,
            has_bg_annotations=has_bg,
            metadata=dict(lyrics_dict.get("metadata") or {}),
        )
        return tok

    def encode_lines_payload(
        self,
        lines_payload: list[dict[str, Any]],
        *,
        language: str | None = None,
        has_bg_annotations: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> TokenizedLyrics:
        out = TokenizedLyrics(
            language_id=language_to_id(language),
            has_bg_annotations=has_bg_annotations,
            metadata=dict(metadata or {}),
        )

        for raw_line in lines_payload:
            line_text = str(raw_line.get("text") or "").strip()
            children = raw_line.get("children") or []
            if not line_text and not children:
                continue

            line_idx = len(out.lines)
            w_start_idx = len(out.words)
            line_bg = bool(raw_line.get("is_background") or raw_line.get("role") == "x-bg")
            line_agent = str(raw_line.get("agent") or "").strip() or None
            line_part = str(raw_line.get("song_part") or "").strip() or None
            if line_bg:
                out.has_bg_annotations = True

            if children:
                word_items = [
                    (
                        str(ch.get("text") or "").strip(),
                        ch.get("start"),
                        ch.get("end"),
                        bool(ch.get("is_background") or ch.get("role") == "x-bg" or line_bg),
                        str(ch.get("agent") or line_agent or "").strip() or None,
                        str(ch.get("song_part") or line_part or "").strip() or None,
                        list(ch.get("children") or []),
                    )
                    for ch in children
                    if str(ch.get("text") or "").strip()
                ]
            else:
                word_items = [
                    (tok, None, None, line_bg, line_agent, line_part, [])
                    for tok in split_line_into_units(line_text)
                ]

            if not word_items and line_text:
                word_items = [(line_text, raw_line.get("start"), raw_line.get("end"), line_bg, line_agent, line_part, [])]

            for w_in_line, (w_txt, w_s, w_e, w_bg, w_agent, w_part, w_children) in enumerate(word_items):
                if w_bg:
                    out.has_bg_annotations = True
                byte_ids = self._encode_word_bytes(w_txt)
                ws_f = float(w_s) if w_s is not None else None
                we_f = float(w_e) if w_e is not None else None
                syl_texts, syl_starts, syl_ends, has_syl_timing = _extract_word_syllables(
                    w_children, w_txt, language, ws_f, we_f
                )
                eff_syl_cnt = len(syl_texts)
                out.words.append(
                    TokenizedWord(
                        text=w_txt,
                        line_index=line_idx,
                        word_index_in_line=w_in_line,
                        byte_ids=byte_ids,
                        script_id=_dominant_script(w_txt),
                        syllable_count=max(1, min(MAX_WORD_SYLLABLES, eff_syl_cnt)),
                        is_background=w_bg,
                        agent_id=agent_to_id("x-bg" if w_bg and not w_agent else w_agent),
                        agent_name=w_agent,
                        song_part=w_part,
                        start=ws_f,
                        end=we_f,
                        syllable_texts=syl_texts,
                        syllable_starts=syl_starts,
                        syllable_ends=syl_ends,
                        has_syllable_timing=has_syl_timing,
                    )
                )

            w_end_idx = len(out.words)
            if w_end_idx > w_start_idx:
                l_s = raw_line.get("start")
                l_e = raw_line.get("end")
                if l_s is None and word_items[0][1] is not None:
                    timed_starts = [float(item[1]) for item in word_items if item[1] is not None]
                    l_s = min(timed_starts) if timed_starts else None
                if l_e is None and any(item[2] is not None for item in word_items):
                    timed_ends = [float(item[2]) for item in word_items if item[2] is not None]
                    l_e = max(timed_ends) if timed_ends else None

                out.lines.append(
                    TokenizedLine(
                        text=line_text or " ".join(w[0] for w in word_items),
                        line_index=line_idx,
                        word_start_idx=w_start_idx,
                        word_end_idx=w_end_idx,
                        is_background=line_bg,
                        agent_name=line_agent,
                        song_part=line_part,
                        start=float(l_s) if l_s is not None else None,
                        end=float(l_e) if l_e is not None else None,
                    )
                )

        return out

    def _encode_word_bytes(self, text: str) -> list[int]:
        # Memoized: pack building re-encodes the same words across overlapping
        # windows and repeated choruses.
        return list(_encode_word_bytes_cached(text, max(1, self.max_word_bytes - 2)))

    def collate_batch(
        self,
        samples: list[TokenizedLyrics],
        *,
        max_bytes_len: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Pad a batch of :class:`TokenizedLyrics` into numpy arrays ready for PyTorch."""

        b = len(samples)
        max_w = max((max(1, s.num_words) for s in samples), default=1)
        max_l = max((max(1, s.num_lines) for s in samples), default=1)
        max_c = max_bytes_len or self.max_word_bytes

        word_bytes = np.zeros((b, max_w, max_c), dtype=np.int64)
        word_byte_mask = np.zeros((b, max_w, max_c), dtype=np.bool_)
        word_syllables = np.zeros((b, max_w), dtype=np.int64)
        word_is_bg = np.zeros((b, max_w), dtype=np.bool_)
        word_has_bg_label = np.zeros((b, max_w), dtype=np.bool_)
        word_agent = np.zeros((b, max_w), dtype=np.int64)
        word_mask = np.zeros((b, max_w), dtype=np.bool_)
        word_script = np.zeros((b, max_w), dtype=np.int64)
        word_line_idx = np.zeros((b, max_w), dtype=np.int64)
        word_start = np.full((b, max_w), -1.0, dtype=np.float32)
        word_end = np.full((b, max_w), -1.0, dtype=np.float32)
        word_has_timing = np.zeros((b, max_w), dtype=np.bool_)
        syl_mask = np.zeros((b, max_w, MAX_WORD_SYLLABLES), dtype=np.bool_)
        syl_start = np.full((b, max_w, MAX_WORD_SYLLABLES), -1.0, dtype=np.float32)
        syl_end = np.full((b, max_w, MAX_WORD_SYLLABLES), -1.0, dtype=np.float32)
        word_has_syllable_timing = np.zeros((b, max_w), dtype=np.bool_)

        line_mask = np.zeros((b, max_l), dtype=np.bool_)
        line_start = np.full((b, max_l), -1.0, dtype=np.float32)
        line_end = np.full((b, max_l), -1.0, dtype=np.float32)
        line_has_timing = np.zeros((b, max_l), dtype=np.bool_)
        language_ids = np.zeros((b,), dtype=np.int64)

        for bi, tok in enumerate(samples):
            language_ids[bi] = tok.language_id
            for li, line in enumerate(tok.lines):
                line_mask[bi, li] = True
                if line.start is not None and line.end is not None and line.end >= line.start:
                    line_start[bi, li] = float(line.start)
                    line_end[bi, li] = float(line.end)
                    line_has_timing[bi, li] = True

            for wi, word in enumerate(tok.words):
                word_mask[bi, wi] = True
                word_script[bi, wi] = word.script_id
                word_line_idx[bi, wi] = word.line_index
                word_syllables[bi, wi] = max(1, min(16, int(word.syllable_count)))
                word_is_bg[bi, wi] = bool(word.is_background)
                word_has_bg_label[bi, wi] = bool(tok.has_bg_annotations)
                word_agent[bi, wi] = max(0, min(NUM_AGENTS - 1, int(word.agent_id)))
                seq = word.byte_ids[:max_c]
                word_bytes[bi, wi, : len(seq)] = seq
                word_byte_mask[bi, wi, : len(seq)] = True
                if word.start is not None and word.end is not None and word.end >= word.start:
                    word_start[bi, wi] = float(word.start)
                    word_end[bi, wi] = float(word.end)
                    word_has_timing[bi, wi] = True
                n_syl_slots = max(1, min(MAX_WORD_SYLLABLES, len(word.syllable_texts) or int(word.syllable_count)))
                syl_mask[bi, wi, :n_syl_slots] = True
                if word.has_syllable_timing and word.syllable_starts and word.syllable_ends:
                    k_syl = min(MAX_WORD_SYLLABLES, len(word.syllable_starts), len(word.syllable_ends))
                    syl_start[bi, wi, :k_syl] = word.syllable_starts[:k_syl]
                    syl_end[bi, wi, :k_syl] = word.syllable_ends[:k_syl]
                    word_has_syllable_timing[bi, wi] = k_syl > 0

        return {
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
