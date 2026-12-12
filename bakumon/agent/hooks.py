"""Intervention hooks: where the harness touches the agent loop.

Three insertion points, in increasing severity:

* ``on_thought``  -- annotate / feed back; the agent may continue.
* ``on_tool_call`` -- block when arguments reference identifiers never observed.
* ``on_answer``   -- rewrite, then check information preservation.

Blocking is deliberately rare. The literature is clear that over-intervening is
harmful (TaDI: always-on is worse than gated), so the default is to steer with
feedback rather than to stop the loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bakumon.core import text as T
from bakumon.core.config import Settings
from bakumon.core.types import Action, Claim, ClaimKind, Step, StepKind, Verdict, Warrant
from bakumon.evidence.store import EvidenceBus

#: Identifiers that *must* have been observed before you act on them.
_ID_LIKE = re.compile(r"(?:[A-Za-z]{1,12}[_-])?\d{3,}|[A-Za-z]{1,12}_[A-Za-z0-9]+")


@dataclass
class Intervention:
    step_index: int
    claim_id: str | None
    action: Action
    message: str
    blocking: bool = False

    def to_dict(self) -> dict:
        return {
            "step": self.step_index,
            "claim": self.claim_id,
            "action": self.action.value,
            "message": self.message,
            "blocking": self.blocking,
        }


class Hooks:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def evaluate(
        self,
        step: Step,
        claims: list[Claim],
        warrants: list[Warrant],
        bus: EvidenceBus,
    ) -> list[Intervention]:
        out: list[Intervention] = []
        by_id = {c.id: c for c in claims}

        for w in warrants:
            claim = by_id.get(w.claim_id)
            if claim is None:
                continue
            if w.verdict is Verdict.LICENSED and w.action is Action.CITE:
                continue
            if w.action is Action.KEEP:
                continue

            blocking = False
            if claim.kind is ClaimKind.ASSUMPTION and w.verdict is not Verdict.LICENSED:
                # An unverified premise must not be built upon silently.
                blocking = True
            if w.action is Action.BLOCK:
                blocking = True

            out.append(
                Intervention(
                    step_index=step.index,
                    claim_id=claim.id,
                    action=w.action,
                    message=self._message(claim, w),
                    blocking=blocking,
                )
            )

        if step.kind is StepKind.TOOL_CALL:
            out.extend(self._tool_guard(step, bus))
        return out

    @staticmethod
    def is_blocking(interventions: list[Intervention]) -> bool:
        return any(i.blocking for i in interventions)

    # -- messages ------------------------------------------------------------ #

    def _message(self, claim: Claim, w: Warrant) -> str:
        head = {
            Verdict.CONTRADICTED: "与已有证据冲突",
            Verdict.UNLICENSED: "缺少依据",
            Verdict.UNKNOWN: "无法核实",
            Verdict.CONFLICTING: "证据互相矛盾",
            Verdict.LICENSED: "已核实",
        }[w.verdict]
        return f"[{head}] “{claim.short(40)}” —— {w.reason}。请改为有依据的表述，或明确说明不确定。"

    def _tool_guard(self, step: Step, bus: EvidenceBus) -> list[Intervention]:
        """Block tool calls whose arguments name identifiers we never observed.

        Only id-like tokens block. Service names and free text are warned about
        at most -- blocking a first tool call on an empty evidence bus would
        deadlock the agent, which is exactly the failure mode we are avoiding.
        """
        if not step.args or len(bus.all()) == 0:
            return []

        hay = " ".join(e.text for e in bus.all()).lower()
        hard: list[str] = []
        soft: list[str] = []
        for value in step.args.values():
            if not isinstance(value, str):
                continue
            candidates = set(T.entities(value))
            candidates.update(m.group(0) for m in _ID_LIKE.finditer(value))
            for ent in candidates:
                if len(ent) < 3 or ent.lower() in hay:
                    continue
                (hard if _ID_LIKE.search(ent) else soft).append(ent)

        out: list[Intervention] = []
        if hard:
            out.append(
                Intervention(
                    step_index=step.index,
                    claim_id=None,
                    action=Action.BLOCK,
                    message=(
                        f"[阻断] 工具参数中的标识 {', '.join(sorted(set(hard))[:3])} "
                        "未在任何观察记录中出现。请先检索确认，或改用已知标识。"
                    ),
                    blocking=True,
                )
            )
        if soft:
            out.append(
                Intervention(
                    step_index=step.index,
                    claim_id=None,
                    action=Action.KEEP,
                    message=(
                        f"[提示] 工具参数中的 {', '.join(sorted(set(soft))[:3])} 未在观察记录中出现，"
                        "如果它只是一个查询词可以忽略。"
                    ),
                    blocking=False,
                )
            )
        return out
