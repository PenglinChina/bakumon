"""Text utilities: sentence splitting, tokenisation, overlap, entity picking.

Deliberately dependency-free. Chinese is handled with character unigrams and
bigrams, which is crude but works well enough for lexical grounding checks and
keeps the framework runnable on a stock Python install.
"""

from __future__ import annotations

import re
import unicodedata

from bakumon.core.glossary import canonical_terms

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ASCII_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")
_NUM = re.compile(r"\d+(?:[.,]\d+)*%?")
_SPLIT = re.compile(r"[。！？!?；;\n]+")

STOPWORDS_ZH = {
    "的", "了", "是", "在", "和", "与", "及", "或", "也", "就", "都", "而", "被", "把",
    "对", "从", "到", "为", "以", "于", "这", "那", "其", "之", "个", "们", "会", "能",
    "要", "有", "没", "很", "更", "最", "还", "又", "再", "并", "但", "如果", "因为",
    "所以", "我们", "你们", "他们", "它", "你", "我", "他", "她", "这个", "那个",
}

STOPWORDS_EN = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "with", "and", "or",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "as", "by", "from", "we", "you", "they", "i", "he", "she",
    "will", "would", "can", "could", "should", "may", "might", "has", "have", "had",
    "not", "no", "but", "if", "then", "than", "so", "there", "here", "which", "who",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Return ``(sentence, start, end)`` triples preserving offsets."""
    text = text or ""
    out: list[tuple[str, int, int]] = []
    pos = 0
    for m in _SPLIT.finditer(text):
        seg = text[pos : m.start()]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            out.append((seg.strip(), pos + lead, pos + lead + len(seg.strip())))
        pos = m.end()
    seg = text[pos:]
    if seg.strip():
        lead = len(seg) - len(seg.lstrip())
        out.append((seg.strip(), pos + lead, pos + lead + len(seg.strip())))
    return out


def _cjk_runs(text: str) -> list[str]:
    runs: list[str] = []
    cur: list[str] = []
    for ch in text:
        if _CJK.match(ch):
            cur.append(ch)
        else:
            if cur:
                runs.append("".join(cur))
                cur = []
    if cur:
        runs.append("".join(cur))
    return runs


def tokenize(text: str) -> list[str]:
    """ASCII words + CJK unigrams + CJK bigrams."""
    text = normalize(text).lower()
    toks: list[str] = [m.group(0) for m in _ASCII_WORD.finditer(text)]
    for run in _cjk_runs(text):
        toks.extend(run)
        toks.extend(run[i : i + 2] for i in range(len(run) - 1))
    toks.extend(sorted(canonical_terms(text)))
    return toks


def content_tokens(text: str) -> list[str]:
    toks = tokenize(text)
    return [
        t
        for t in toks
        if t not in STOPWORDS_ZH and t not in STOPWORDS_EN and len(t) > 0
    ]


def numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in _NUM.finditer(text or "")}


def key_terms(text: str) -> set[str]:
    """Discriminative terms: ASCII words + CJK bigrams + canonical glossary terms.

    Bigrams matter: unigram overlap between two unrelated Chinese sentences is
    high enough to make containment useless for grounding checks. The glossary
    matters because claims are usually monolingual while evidence is not.
    """
    from bakumon.core.glossary import canonical_terms

    toks = tokenize(text)
    bigrams = {t for t in toks if len(t) == 2 and _CJK.match(t[0])}
    words = {t for t in toks if len(t) > 2 or (t.isascii() and len(t) >= 2)}
    out = (bigrams | words) - STOPWORDS_ZH - STOPWORDS_EN
    out |= canonical_terms(text)
    if out:
        return out
    return {t for t in toks if t not in STOPWORDS_ZH and t not in STOPWORDS_EN}


def terms_for_match(text: str) -> set[str]:
    """Terms used for grounding/entailment coverage.

    Prefer canonical glossary terms plus ASCII words: they are discriminative
    and cross-lingual. Only fall back to CJK bigrams when the text carries no
    such anchors, because bigram sets inflate the denominator with junk pairings
    ("即当", "前被") and depress coverage for perfectly grounded claims.
    """
    canon = canonical_terms(text)
    words = {
        t
        for t in tokenize(text)
        if t.isascii() and len(t) >= 3 and t not in STOPWORDS_EN
    }
    base = canon | words
    if base:
        return base
    return key_terms(text)


def key_containment(needle: str, haystack: str) -> float:
    n = key_terms(needle)
    if not n:
        return 0.0
    h = key_terms(haystack)
    return len(n & h) / len(n)


def jaccard(a: str | set[str], b: str | set[str]) -> float:
    sa = set(content_tokens(a)) if isinstance(a, str) else set(a)
    sb = set(content_tokens(b)) if isinstance(b, str) else set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def containment(needle: str, haystack: str) -> float:
    """Fraction of ``needle``'s content tokens present in ``haystack``."""
    sn = set(content_tokens(needle))
    if not sn:
        return 0.0
    sh = set(content_tokens(haystack))
    return len(sn & sh) / len(sn)


def overlap_count(a: str, b: str) -> int:
    return len(set(content_tokens(a)) & set(content_tokens(b)))


_ENTITY_QUOTED = re.compile(r"[「『“\"《]([^」』”\"》]{2,20})[」』”\"》]")
_ENTITY_CAP = re.compile(r"\b([A-Z][A-Za-z0-9_\-]{1,30})\b")
_ENTITY_ID = re.compile(r"\b([A-Za-z][A-Za-z0-9]*[_\-][A-Za-z0-9_\-]+)\b")


_LOWER_NAME = re.compile(r"(?<![A-Za-z0-9_])([a-z][a-z0-9_]{3,20})(?![A-Za-z0-9_])")


def entities(text: str) -> list[str]:
    """Crude entity picker: quoted spans, capitalised latin words, id-like tokens."""
    text = text or ""
    found: list[str] = []
    from bakumon.core.glossary import GLOSSARY

    common = set(GLOSSARY.values())
    for rx in (_ENTITY_QUOTED, _ENTITY_ID, _ENTITY_CAP):
        for m in rx.finditer(text):
            v = m.group(1).strip()
            if len(v) >= 2 and v.lower() not in STOPWORDS_EN:
                found.append(v)
    # Lower-case latin words can be names inside Chinese sentences ("用户 alice").
    # Exclude common domain nouns so this does not fire on every English word.
    for m in _LOWER_NAME.finditer(text or ""):
        v = m.group(1)
        if v not in STOPWORDS_EN and v not in common:
            found.append(v)
    # de-dup, keep order
    seen: set[str] = set()
    out: list[str] = []
    for v in found:
        k = v.lower()
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def has_cjk(text: str) -> bool:
    return bool(_CJK.search(text or ""))
