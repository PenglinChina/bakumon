"""Causal licence probe.

A causal claim is only allowed if either a specific rule licenses it, or the
evidence actually carries a study design strong enough for the claim. This is
the probe that makes OCR-type over-extrapolation visible.
"""

from __future__ import annotations

from bakumon.core.types import ClaimKind, ProbeResult
from bakumon.probes.base import ProbeContext
from bakumon.rules.rlb import RelationLicenseBase, RuleStatus, detect_evidence_grade


class CausalProbe:
    name = "causal"

    def __init__(self, rlb: RelationLicenseBase) -> None:
        self.rlb = rlb

    def run(self, ctx: ProbeContext) -> ProbeResult:
        claim = ctx.claim
        if claim.kind is not ClaimKind.CAUSAL:
            return ProbeResult(self.name, ok=None, score=0.0, detail="非因果断言，跳过")

        rule = self.rlb.lookup(claim)
        if rule is None:
            return ProbeResult(self.name, ok=False, score=0.0, detail="无匹配规则")

        # Best study design visible in the retrieved evidence.
        grade_name, grade = ("none", 0)
        for ev in ctx.bus.search(claim.text, k=5):
            g_name, g = detect_evidence_grade(ev.text)
            if g > grade:
                grade, grade_name = g, g_name

        base = {
            "rule_id": rule.id,
            "status": rule.status.value,
            "required": rule.evidence_grade_required,
            "found": grade_name,
        }

        if rule.status is RuleStatus.FORBIDDEN:
            return ProbeResult(
                self.name, ok=False, score=0.0,
                detail=f"规则禁止：{rule.note or rule.id}", data=base,
            )

        if rule.status is RuleStatus.DEFINITIONAL:
            return ProbeResult(
                self.name, ok=True, score=1.0,
                detail="定义性关系", data=base,
            )

        if rule.status is RuleStatus.CORRELATIONAL_ONLY:
            return ProbeResult(
                self.name, ok=False, score=0.2,
                detail="只允许表述为相关，不允许因果", data=base,
            )

        # LICENSED_CAUSAL or REQUIRES_EVIDENCE: check the grade ladder.
        need = rule.required_rank
        # `need == 0` ("none") means the relation needs no study design, not
        # that it can never be evidenced. The old `and need > 0` made "none"
        # permanently unsatisfiable.
        if grade >= need:
            return ProbeResult(
                self.name, ok=True, score=min(1.0, 0.5 + 0.1 * grade),
                detail=f"证据设计达标（{grade_name} ≥ {rule.evidence_grade_required}）",
                data=base,
            )
        return ProbeResult(
            self.name, ok=False, score=round(grade / max(need, 1) * 0.5, 3),
            detail=f"证据设计不足（{grade_name} < {rule.evidence_grade_required}）",
            data=base,
        )
