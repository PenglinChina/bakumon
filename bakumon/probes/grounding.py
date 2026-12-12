"""Grounding probe: do the claim's entities even exist in the evidence bus?

Cheapest possible hallucination filter, and the one that catches fabricated
entities ("alice's account is locked" when no alice was ever observed).
"""

from __future__ import annotations

from bakumon.core import text as T
from bakumon.core.types import ProbeResult
from bakumon.probes.base import ProbeContext


class GroundingProbe:
    name = "grounding"

    def run(self, ctx: ProbeContext) -> ProbeResult:
        claim = ctx.claim
        ents = T.entities(claim.text)
        hay = " ".join(e.text for e in ctx.bus.all()).lower()

        if ents:
            found = [e for e in ents if e.lower() in hay]
            score = len(found) / len(ents)
            missing = [e for e in ents if e.lower() not in hay]
            detail = (
                f"{len(found)}/{len(ents)} 实体在证据中出现"
                + (f"；缺失：{', '.join(missing[:3])}" if missing else "")
            )
            ok: bool | None = score >= ctx.thresholds.grounding_min
        else:
            # No entities to ground. Report the term overlap for diagnostics but
            # do not fail the claim: entity-level grounding is simply N/A here,
            # and the NLI probe is responsible for whether anything supports it.
            score = T.key_containment(claim.text, hay)
            detail = f"无显式实体（跳过实体级核查），术语覆盖 {score:.2f}"
            ok = None

        return ProbeResult(
            name=self.name,
            ok=ok,
            score=round(score, 3),
            detail=detail,
            data={"entities": ents},
        )
