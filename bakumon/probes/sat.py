"""SAT probe (light): which context span is actually driving this claim?

Full SAT (Sun et al. 2025) searches subsequences under a randomised input
distribution -- too expensive for the online loop. The online version does the
one thing that matters for baseless association:

    if the span that best explains the claim is a *mention* or the model's own
    memory rather than evidence, the claim was triggered by the wrong thing.

That is the operational form of "提及即线索" (context hijacking).
"""

from __future__ import annotations

from bakumon.core import text as T
from bakumon.core.types import ProbeResult, Provenance
from bakumon.probes.base import ProbeContext


class SATProbe:
    name = "sat"

    def run(self, ctx: ProbeContext) -> ProbeResult:
        claim = ctx.claim
        ev_items = ctx.bus.all(evidential_only=True)
        non_items = [
            e for e in ctx.bus.all(evidential_only=False)
            if e.provenance in (Provenance.MENTION, Provenance.MODEL_MEMORY)
        ]

        ev_best, ev_span = 0.0, None
        for e in ev_items:
            s = T.key_containment(claim.text, e.text)
            if s > ev_best:
                ev_best, ev_span = s, e

        mn_best, mn_span = 0.0, None
        for e in non_items:
            s = T.key_containment(claim.text, e.text)
            if s > mn_best:
                mn_best, mn_span = s, e

        data = {
            "evidence_trigger": round(ev_best, 3),
            "mention_trigger": round(mn_best, 3),
            "trigger_text": (mn_span.text if mn_span else (ev_span.text if ev_span else "")),
            "trigger_source": (mn_span.source if mn_span else (ev_span.source if ev_span else "")),
        }

        # Both scores are ratios in [0, 1]; compare against an epsilon rather
        # than 0.0 so the "no trigger found" branch cannot drift with rounding.
        if ev_best <= 1e-9 and mn_best <= 1e-9:
            return ProbeResult(self.name, ok=None, score=0.0, detail="未找到触发片段", data=data)

        hijacked = mn_best > ev_best + 0.08 and mn_best >= 0.35
        if hijacked:
            return ProbeResult(
                self.name, ok=False, score=round(mn_best, 3),
                detail=f"触发片段来自「提及」而非证据：{mn_span.short(36) if mn_span else ''}",
                data=data,
            )
        return ProbeResult(
            self.name, ok=True, score=round(ev_best, 3),
            detail=f"触发片段来自证据（{ev_best:.2f}）", data=data,
        )
