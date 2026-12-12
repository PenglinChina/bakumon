"""Turn free text into minimal, checkable claims.

The rule-based extractor is the backbone: it is deterministic, debuggable and
runs everywhere. An optional LLM extractor can be layered on top later; it must
produce the same ``Claim`` shape so nothing downstream changes.
"""

from __future__ import annotations

import re
from typing import Protocol

from bakumon.claims import patterns
from bakumon.core import text as T
from bakumon.core.types import Claim, ClaimKind, Modality, new_id

# Cue -> canonical relation. Order matters: first match wins.
_CAUSAL_CANON = [
    (("因为", "由于", "because", "due to", "stems from", "root cause", "归因于", "归咎于"), "caused_by"),
    (("所以", "因此", "therefore", "thus", "hence", "导致", "造成", "引起", "引发", "使得", "促使",
      "cause", "causes", "caused", "lead to", "leads to", "result in", "results in", "drive", "drives",
      "trigger", "induce", "produce", "从而", "进而"), "causes"),
    (("影响", "influence", "affect", "决定"), "influences"),
]

_ASSUMPTION_ZH = ["假设", "假定", "暂且", "假如", "如果是", "推测", "我猜", "应该是"]
_ASSUMPTION_EN = ["assume", "assuming", "suppose", "presumably", "i guess", "probably it is"]
_COMMITMENT_ZH = ["我会", "我将", "我承诺", "接下来我", "下一步我"]
_COMMITMENT_EN = ["i will", "i'll", "i promise", "next i"]

#: Cues that make a *short* sentence worth warranting.
#:
#: Without this exemption the length floor swallows terse overgeneralisations --
#: "全部通过" is four characters, and it is exactly the claim the guard exists to
#: catch. A short sentence with a risk cue is kept; a short sentence with none is
#: a fragment, not a claim.
_RISK_SIGNAL = (
    patterns.CAUSAL_ZH
    + patterns.CAUSAL_EN
    + patterns.GENERALIZATION_ZH
    + patterns.GENERALIZATION_EN
    + _ASSUMPTION_ZH
    + _ASSUMPTION_EN
    + _COMMITMENT_ZH
    + _COMMITMENT_EN
    + patterns.RECOMMEND_ZH
    + patterns.RECOMMEND_EN
)

_LEAD_TRIM = re.compile(r"^[\s，,、:：\-—。.；;而并且同时另外那么]+")


def _split_at_cue(sentence: str, cue: str) -> tuple[str, str]:
    low = sentence.lower()
    i = low.find(cue.lower())
    if i < 0:
        return sentence, ""
    left = sentence[:i].strip(" ，,、：:—-")
    right = sentence[i + len(cue) :].strip(" ，,、：:—-")
    return left, right


def _trim(s: str, n: int = 60) -> str:
    s = _LEAD_TRIM.sub("", s or "").strip()
    return s[:n]


def _canonical_relation(cue: str) -> str:
    for cues, rel in _CAUSAL_CANON:
        if any(c.lower() == cue.lower() for c in cues):
            return rel
    return "related_to"


class BaseExtractor(Protocol):
    def extract(self, text: str, step_index: int | None = None) -> list[Claim]: ...


class RuleExtractor:
    """Sentence-level, cue-driven claim extraction."""

    def __init__(self, min_chars: int = 6) -> None:
        self.min_chars = min_chars

    def extract(self, text: str, step_index: int | None = None) -> list[Claim]:
        claims: list[Claim] = []
        for sentence, start, end in T.split_sentences(text):
            if len(sentence) < self.min_chars and not patterns.find_cues(sentence, _RISK_SIGNAL):
                continue
            claim = self._one(sentence, (start, end), step_index)
            if claim is not None:
                claims.append(claim)
        return claims

    # -- internals ---------------------------------------------------------- #

    def _one(
        self, sentence: str, span: tuple[int, int], step_index: int | None
    ) -> Claim | None:
        causal = patterns.find_cues(sentence, patterns.CAUSAL_ZH + patterns.CAUSAL_EN)
        inference = patterns.find_cues(sentence, patterns.INFERENCE_ZH + patterns.INFERENCE_EN)
        correl = patterns.find_cues(sentence, patterns.CORRELATIONAL_ZH + patterns.CORRELATIONAL_EN)
        general = patterns.find_cues(sentence, patterns.GENERALIZATION_ZH + patterns.GENERALIZATION_EN)
        hedge = patterns.find_cues(sentence, patterns.HEDGE_ZH + patterns.HEDGE_EN)
        assume = patterns.find_cues(sentence, _ASSUMPTION_ZH + _ASSUMPTION_EN)
        commit = patterns.find_cues(sentence, _COMMITMENT_ZH + _COMMITMENT_EN)
        recommend = patterns.find_cues(sentence, patterns.RECOMMEND_ZH + patterns.RECOMMEND_EN)

        negated = patterns.find_negation(sentence)

        # Kind priority:
        #   assumption > strong causal > generalisation > commitment >
        #   inference > plain fact.
        #
        # Generalisation sits above commitment on purpose: "全部失效，需要立刻回滚"
        # is primarily a universal claim with a recommendation bolted on. Ranking
        # the recommendation first hides the universal, and the statistical probe
        # is what catches it.
        # A bare conclusion connector ("所以...") is not causation: "所以需要回滚"
        # is a recommendation, and treating it as causal is exactly the kind of
        # over-reading this project exists to prevent.
        if assume:
            kind = ClaimKind.ASSUMPTION
        elif causal:
            # A sentence can recommend *and* assert causation; the causal part
            # is the risky one, so it keeps the stricter kind.
            kind = ClaimKind.CAUSAL
        elif general:
            kind = ClaimKind.STATISTICAL
        elif commit or recommend:
            kind = ClaimKind.COMMITMENT
        elif inference:
            kind = ClaimKind.CAUSAL  # inference needs the same licence as causation
        else:
            kind = ClaimKind.FACT

        modality = Modality.HEDGE if hedge else Modality.ASSERT
        if sentence.rstrip().endswith(("?", "？")):
            modality = Modality.QUESTION

        cue = (causal or inference or correl or general or [""])[0]

        subject = relation = obj = None
        if cue and kind in (ClaimKind.CAUSAL,):
            left, right = _split_at_cue(sentence, cue)
            relation = _canonical_relation(cue)
            if relation == "caused_by":
                subject, obj = _trim(right), _trim(left)
            else:
                subject, obj = _trim(left), _trim(right)
        elif cue and kind is ClaimKind.STATISTICAL:
            left, right = _split_at_cue(sentence, cue)
            relation = "generalizes"
            subject, obj = _trim(left), _trim(right)
        elif correl:
            subject, obj = _split_at_cue(sentence, correl[0])
            relation = "correlates_with"
            subject, obj = _trim(subject), _trim(obj)

        return Claim(
            id=new_id("clm"),
            text=sentence,
            kind=kind,
            modality=modality,
            subject=subject,
            relation=relation,
            object=obj,
            polarity=-1 if negated else 1,
            specificity=patterns.specificity(sentence),
            cues=[c for c in (causal + inference + general + hedge) if c],
            span=span,
            step_index=step_index,
        )


class LLMClaimExtractor:
    """Optional adapter. Falls back to rules when the provider cannot comply.

    The contract: return JSON ``[{"text","kind","relation","subject","object"}]``.
    Any parse failure degrades silently to the rule extractor -- warranting must
    never depend on the extractor being clever.
    """

    def __init__(self, provider, fallback: BaseExtractor | None = None) -> None:
        self.provider = provider
        self.fallback = fallback or RuleExtractor()

    def extract(self, text: str, step_index: int | None = None) -> list[Claim]:
        try:
            raw = self.provider.extract_claims(text)
        except Exception:
            raw = None
        if not raw:
            return self.fallback.extract(text, step_index)

        out: list[Claim] = []
        for item in raw:
            if not isinstance(item, dict) or not item.get("text"):
                continue
            try:
                kind = ClaimKind(item.get("kind", "fact"))
            except ValueError:
                kind = ClaimKind.FACT
            out.append(
                Claim(
                    id=new_id("clm"),
                    text=item["text"],
                    kind=kind,
                    modality=Modality(item.get("modality", "assert")),
                    subject=item.get("subject"),
                    relation=item.get("relation"),
                    object=item.get("object"),
                    polarity=int(item.get("polarity", 1)),
                    specificity=patterns.specificity(item["text"]),
                    span=None,
                    step_index=step_index,
                )
            )
        return out or self.fallback.extract(text, step_index)


def dedupe(claims: list[Claim]) -> list[Claim]:
    seen: set[str] = set()
    out: list[Claim] = []
    for c in claims:
        key = re.sub(r"\s+", "", c.text.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out
