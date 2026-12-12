"""Statistical validity probe.

Catches the "one observation -> a universal law" move: the agent saw a single
failure and concluded that everything is broken. Also catches pseudocontingency
style generalisation where the evidence carries no sample at all.
"""

from __future__ import annotations

from bakumon.claims.patterns import GENERALIZATION_EN, GENERALIZATION_ZH
from bakumon.core.types import ClaimKind, ProbeResult
from bakumon.probes.base import ProbeContext

UNIVERSAL = {"所有", "全部", "一律", "必然", "无一例外", "从来", "从不", "always", "never", "all", "every", "none"}


class StatProbe:
    name = "stat"

    def run(self, ctx: ProbeContext) -> ProbeResult:
        claim = ctx.claim
        if claim.kind is not ClaimKind.STATISTICAL:
            return ProbeResult(self.name, ok=None, score=0.0, detail="非统计断言，跳过")

        n = ctx.observations
        need = ctx.thresholds.stat_min_observations
        universal = any(
            u in claim.text.lower() for u in UNIVERSAL
        ) or bool(
            [c for c in claim.cues if c in GENERALIZATION_ZH + GENERALIZATION_EN]
        )

        # A universal claim needs more support than a weak "usually".
        required = max(need, 5) if universal else need
        score = min(1.0, n / required)

        data = {"observations": n, "required": required, "universal": universal}
        if n < required:
            return ProbeResult(
                self.name, ok=False, score=round(score, 3),
                detail=f"仅 {n} 次观察，不足以支持{'全称' if universal else '统计'}断言（需 ≥{required}）",
                data=data,
            )
        return ProbeResult(
            self.name, ok=True, score=round(score, 3),
            detail=f"{n} 次观察，满足 {required} 的门槛", data=data,
        )
