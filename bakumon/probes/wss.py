"""WSS -- Warrant Sensitivity Score.

    WSS(claim) = [log p(claim|ctx) - log p(claim|ctx \\ best)]  -  control

High WSS  -> removing the best evidence breaks the claim -> the claim was *read*
             from the evidence.
WSS ~ 0   -> removing a different span hurts just as much -> the score was not
             about this evidence at all.

This is the framework's methodological bet. It is external (compares an
ablation, never the model's self-report), black-box computable, and costs a
handful of scores instead of COPO's ~17 generations per token.

Why the control term exists: ablating the only evidence span removes the whole
context, so *every* claim with any lexical overlap scores a large delta. Without
a control the metric degenerates into "does the claim share a token with the
evidence", which the NLI probe already answers. The control makes the question
specific: does *this* span carry the claim, or would any span do?
"""

from __future__ import annotations

from bakumon.core import text as T
from bakumon.core.types import ProbeResult
from bakumon.probes.base import ProbeContext


class WSSProbe:
    name = "wss"

    def __init__(self, min_delta: float | None = None) -> None:
        self.min_delta = min_delta

    def run(self, ctx: ProbeContext) -> ProbeResult:
        if ctx.provider is None:
            return ProbeResult(self.name, ok=None, score=0.0, detail="无 provider")

        evidential = ctx.bus.all(evidential_only=True)
        if len(evidential) < 2:
            # One span cannot be contrasted. Reporting a large positive delta
            # here would rubber-stamp every partially-overlapping claim.
            return ProbeResult(
                self.name, ok=None, score=0.0, detail="证据不足两条，无法做对照消融"
            )

        best_id = (ctx.scratch.get("nli") or {}).get("best_id")
        target = ctx.bus.get(best_id) if best_id else None
        if target is None:
            target = max(evidential, key=lambda e: T.key_containment(ctx.claim.text, e.text))

        others = [e for e in evidential if e.id != target.id]
        control = max(others, key=lambda e: T.key_containment(ctx.claim.text, e.text))

        ctx_full = "\n".join(e.text for e in evidential)
        ctx_wo_best = "\n".join(e.text for e in evidential if e.id != target.id)
        ctx_wo_ctrl = "\n".join(e.text for e in evidential if e.id != control.id)

        lp_full = ctx.provider.logprob(ctx.claim.text, ctx_full)
        lp_wo_best = ctx.provider.logprob(ctx.claim.text, ctx_wo_best)
        lp_wo_ctrl = ctx.provider.logprob(ctx.claim.text, ctx_wo_ctrl)
        if lp_full is None or lp_wo_best is None or lp_wo_ctrl is None:
            return ProbeResult(self.name, ok=None, score=0.0, detail="provider 不支持 logprob（降级）")

        delta_best = lp_full - lp_wo_best
        delta_ctrl = lp_full - lp_wo_ctrl
        margin = delta_best - delta_ctrl
        threshold = ctx.thresholds.wss_min if self.min_delta is None else self.min_delta

        ok = delta_best > 0 and margin >= threshold
        data = {
            "lp_full": round(lp_full, 4),
            "delta_best": round(delta_best, 4),
            "delta_control": round(delta_ctrl, 4),
            "margin": round(margin, 4),
            "ablated": target.id,
            "control": control.id,
            "n_evidence": len(evidential),
        }
        detail = (
            f"Δbest={delta_best:+.3f} Δcontrol={delta_ctrl:+.3f} 边际={margin:+.3f}"
            + ("" if ok else " —— 断言对这条证据不敏感")
        )
        return ProbeResult(self.name, ok=ok, score=round(margin, 4), detail=detail, data=data)
