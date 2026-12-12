"""Ledger probe: does this claim contradict something we already established?

This is the F1 failure mode -- the agent invents a premise in step 2 and then
builds on it in step 7. Without a ledger, step 7 looks locally fine.
"""

from __future__ import annotations

from bakumon.core.types import ProbeResult, Verdict
from bakumon.probes.base import ProbeContext
from bakumon.probes.nli import score_pair


class LedgerProbe:
    name = "ledger"

    def run(self, ctx: ProbeContext) -> ProbeResult:
        ledger = ctx.ledger
        if ledger is None:
            return ProbeResult(self.name, ok=None, score=0.0, detail="无台账")

        conflicts = ledger.conflicts(ctx.claim)
        if conflicts:
            entry = conflicts[0]
            return ProbeResult(
                self.name,
                ok=False,
                score=1.0,
                detail=f"与既有主张冲突（第 {entry.turn} 轮）：{entry.claim.short(40)}",
                data={
                    "ledger_claim_id": entry.claim.id,
                    "turn": entry.turn,
                    "evidence_ids": list(entry.warrant.evidence_ids),
                },
            )

        related = ledger.related(ctx.claim)
        if related:
            return ProbeResult(
                self.name, ok=True, score=0.5,
                detail=f"与 {len(related)} 条既有主张一致",
                data={"related": [e.claim.id for e in related[:3]]},
            )
        return ProbeResult(self.name, ok=None, score=0.0, detail="台账中无相关主张")


def resolve_with_ledger(verdict: Verdict, ledger_result: ProbeResult) -> Verdict:
    """A ledger contradiction overrides everything except an explicit retraction."""
    if ledger_result.ok is False:
        return Verdict.CONTRADICTED
    return verdict
