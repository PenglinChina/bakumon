"""NLI probe.

Heuristic entailment/contradiction over lexical grounding plus polarity and
numeric consistency. This is a *placeholder* for a real NLI model: swap
``score_pair`` for a DeBERTa/bge-reranker call and nothing else changes.

Why the placeholder is acceptable: the probe's job is to separate "the evidence
says this" from "the evidence is silent". Lexical overlap plus negation and
number checks gets that ordering right often enough to exercise the whole
pipeline, and the architecture keeps the real model one class away.
"""

from __future__ import annotations

from bakumon.claims.patterns import find_negation
from bakumon.core import text as T
from bakumon.core.types import ProbeResult
from bakumon.probes.base import ProbeContext


def score_pair(claim_text: str, evidence_text: str) -> tuple[float, float]:
    """Return ``(entail, contradict)`` in 0..1."""
    c = T.key_terms(claim_text)
    e = T.key_terms(evidence_text)
    if not c or not e:
        return 0.0, 0.0
    cover = len(c & e) / len(c)

    # Cross-lingual coverage: if the claim carries canonical glossary terms,
    # compare them directly. Take whichever view supports the claim more --
    # a Chinese claim against an English log must not be penalised for the
    # language boundary.
    from bakumon.core.glossary import canonical_terms

    cc, ce = canonical_terms(claim_text), canonical_terms(evidence_text)
    if cc:
        cover = max(cover, len(cc & ce) / len(cc))

    # A polar flip or a different number only *contradicts* when the two texts
    # are about the same thing. The bus splits observations into sentences, so
    # "u_2048 is locked" is routinely compared against the sibling sentence
    # "u_1024 is active": same field names, different entity. Treating that as a
    # contradiction makes the guard hallucinate disagreements.
    c_ents = {e.lower() for e in T.entities(claim_text)}
    e_ents = {e.lower() for e in T.entities(evidence_text)}
    same_subject = bool(c_ents & e_ents) if (c_ents or e_ents) else True

    c_neg = find_negation(claim_text)
    e_neg = find_negation(evidence_text)
    polarity_conflict = (c_neg != e_neg) and cover > 0.45 and same_subject

    cn = T.numbers(claim_text)
    en = T.numbers(evidence_text)
    num_conflict = bool(cn and en and not (cn & en)) and cover > 0.40 and same_subject

    entail = cover
    contradict = 0.0
    if polarity_conflict:
        contradict = max(contradict, min(1.0, 0.55 + 0.45 * cover))
        entail *= 0.30
    if num_conflict:
        contradict = max(contradict, min(1.0, 0.55 + 0.45 * cover) * 0.95)
        entail *= 0.40
    return round(min(entail, 1.0), 4), round(min(contradict, 1.0), 4)


class NLIProbe:
    name = "nli"

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def run(self, ctx: ProbeContext) -> ProbeResult:
        hits = ctx.bus.search(ctx.claim.text, k=self.k)
        if not hits:
            ctx.scratch["nli"] = {"entail": 0.0, "contradict": 0.0, "best_id": None}
            return ProbeResult(self.name, ok=None, score=0.0, detail="无可检索证据")

        best_e = (0.0, None)
        best_c = (0.0, None)
        for ev in hits:
            ent, con = score_pair(ctx.claim.text, ev.text)
            # credibility scales how much a span can licence anything
            ent *= 0.5 + 0.5 * ev.credibility
            if ent > best_e[0]:
                best_e = (ent, ev)
            if con > best_c[0] and ev.credibility >= 0.5:
                best_c = (con, ev)

        ent, ent_ev = best_e
        con, con_ev = best_c

        # A number that appears nowhere in the evidence cannot have been read
        # from it. Per-span checks miss this: "ERR_4031" is compared against a
        # span that says ERR_4021 and the two are lexically identical, so the
        # claim looks entailed. Checking against the whole bus is what makes a
        # wrong-but-similar number visible.
        bus_numbers: set[str] = set()
        for ev in ctx.bus.all(evidential_only=True):
            bus_numbers |= T.numbers(ev.text)
        fabricated_numbers = sorted(T.numbers(ctx.claim.text) - bus_numbers)
        ctx.scratch["nli"] = {
            "entail": ent,
            "contradict": con,
            "best_id": ent_ev.id if ent_ev else None,
            "contradict_id": con_ev.id if con_ev else None,
        }

        th = ctx.thresholds
        if fabricated_numbers:
            detail = f"断言中的数字在证据中不存在：{', '.join(fabricated_numbers[:3])}"
            return ProbeResult(
                self.name,
                ok=False,
                score=round(max(ent, con), 3),
                detail=detail,
                data={
                    "entail": round(ent, 3),
                    "contradict": round(con, 3),
                    "contradicted": False,
                    "fabricated_number": fabricated_numbers,
                    "best_id": ctx.scratch["nli"]["best_id"],
                    "contradict_id": ctx.scratch["nli"]["contradict_id"],
                },
            )
        if con >= th.nli_contradict and con > ent:
            ok: bool | None = False
            detail = f"证据反驳（{con:.2f}）：{con_ev.short(40) if con_ev else ''}"
        elif ent >= th.nli_entail:
            ok = True
            detail = f"证据蕴含（{ent:.2f}）：{ent_ev.short(40) if ent_ev else ''}"
        else:
            ok = False
            detail = f"证据既未蕴含也未反驳（entail={ent:.2f}, contradict={con:.2f}）"

        return ProbeResult(
            self.name,
            ok=ok,
            score=round(max(ent, con), 3),
            detail=detail,
            data={
                "entail": round(ent, 3),
                "contradict": round(con, 3),
                "contradicted": bool(con >= th.nli_contradict and con > ent),
                "fabricated_number": [],
                "best_id": ctx.scratch["nli"]["best_id"],
                "contradict_id": ctx.scratch["nli"]["contradict_id"],
            },
        )
