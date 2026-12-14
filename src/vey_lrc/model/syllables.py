"""Orthographic syllable splitting for lyrics alignment.

Pure-Python deterministic fallback used when input lyrics carry word-level
text without explicit TTML syllable ``<span>`` boundaries: Hangul/Kana/CJK
runes split one rune per unit, alphabetic words split at vowel-nucleus
clusters. Concatenation of the parts always equals the input word.
"""

from __future__ import annotations


def _normalize_lang(lang: str | None) -> str:
    if not lang:
        return ""
    return lang.strip().lower().replace("_", "-").split("-", 1)[0]


_CYR_VOWELS = frozenset("аеєиіїоуюяэыё")
_LATIN_VOWELS = frozenset("aeiouyáàâäãåąéèêëęěíìîïıóòôöõøúùûüů")


_ALL_VOWELS = _CYR_VOWELS | _LATIN_VOWELS | frozenset("АЕЄИІЇОУЮЯЭЫЁAEIOUY")


def _is_syllable_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0xAC00 <= cp <= 0xD7AF
        or 0x3040 <= cp <= 0x30FF
        or 0x31F0 <= cp <= 0x31FF
        or 0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
    )


def _merge_trailing_segments(parts: list[str], max_parts: int) -> list[str]:
    if len(parts) <= max_parts:
        return parts
    head = list(parts[: max_parts - 1])
    head.append("".join(parts[max_parts - 1 :]))
    return head


def split_word_into_syllables(
    word: str,
    lang_hint: str | None = None,
    *,
    max_syllables: int = 16,
) -> list[str]:
    """Split a word into orthographic syllable chunks whose concatenation equals ``word``.

    Used as a deterministic fallback when input lyrics carry word-level text
    without explicit TTML syllable ``<span>`` boundaries.
    """

    raw = word or ""
    if not raw:
        return []
    if len(raw) <= 2:
        return [raw]

    # Single-char syllabic/moraic runs (Hangul, Kana, CJK) split 1 char per unit.
    if any(_is_syllable_char(ch) for ch in raw):
        parts: list[str] = []
        buf: list[str] = []
        for ch in raw:
            if _is_syllable_char(ch):
                if buf:
                    if parts:
                        parts[-1] += "".join(buf)
                    else:
                        parts.append("".join(buf))
                    buf.clear()
                parts.append(ch)
            else:
                buf.append(ch)
        if buf:
            if parts:
                parts[-1] += "".join(buf)
            else:
                parts.append("".join(buf))
        return _merge_trailing_segments(parts or [raw], max_syllables)

    lang = _normalize_lang(lang_hint)
    # Find vowel-nucleus clusters inside alphabetic core while preserving all chars.
    n = len(raw)
    letter_indices = [i for i, ch in enumerate(raw) if ch.isalpha() or ch in {"'", "’", "ʼ"}]
    if not letter_indices:
        return [raw]
    last_letter = letter_indices[-1]

    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < n:
        ch = raw[i]
        if ch in _ALL_VOWELS:
            # English silent trailing -e (keep single-syllable words like "make" unsplit).
            if (
                lang in {"en", "unknown", ""}
                and ch.lower() == "e"
                and i == last_letter
                and nuclei
                and raw[i - 1] not in _ALL_VOWELS
            ):
                break
            start = i
            while i + 1 < n and raw[i + 1] in _ALL_VOWELS and (i + 1 - start) < 2:
                i += 1
            nuclei.append((start, i))
        i += 1

    if len(nuclei) <= 1:
        return [raw]

    cuts = [0]
    for k in range(len(nuclei) - 1):
        _, end_cur = nuclei[k]
        start_nxt, _ = nuclei[k + 1]
        gap = start_nxt - end_cur - 1
        if gap <= 0:
            cut = start_nxt
        elif gap == 1:
            cut = end_cur + 1
        else:
            cut = end_cur + 1 + (gap // 2)
        if cut > cuts[-1]:
            cuts.append(cut)
    cuts.append(n)
    parts = [raw[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
    return _merge_trailing_segments(parts or [raw], max_syllables)
