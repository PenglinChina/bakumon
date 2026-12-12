"""The harness: run an agent through the warrant layer, step by step.

This is the piece that makes the project an *agent* guard rather than a
chatbot guard. Every step is a checkpoint:

    observation -> evidence bus
    thought     -> claim extraction -> warrant -> feedback
    tool call   -> argument grounding -> block if fabricated
    answer      -> warrant -> rewrite -> information-preservation gate

The harness never asks the model whether it is confident. It asks the evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from bakumon.agent.hooks import Hooks, Intervention
from bakumon.agent.ledger import Ledger
from bakumon.claims.extractor import RuleExtractor, dedupe
from bakumon.core.config import Settings
from bakumon.core.types import (
    Action,
    Claim,
    ClaimKind,
    Provenance,
    RunResult,
    Step,
    StepKind,
    Verdict,
    Warrant,
)
from bakumon.evidence.store import EvidenceBus
from bakumon.llm.base import build_provider
from bakumon.shaping.rewriter import Rewriter
from bakumon.warrant.engine import WarrantEngine
from bakumon.warrant.policy import Policy


class Agent(Protocol):
    def reset(self, task: str) -> None: ...
    def next_step(self) -> Step | None: ...
    def receive(self, step: Step, messages: list[str], revised: str | None) -> None: ...


#: Emitted when shaping removed everything. Falling back to the raw answer here
#: would resurrect the exact claims the guard just rejected.
_ABSTAIN_BODY = "（没有可给出依据的结论）"

#: Citation labels inserted by the shaping layer (``[E1:read_logs]``).
_CITATION_RX = re.compile(r"\[E\d+:[^\]]*\]")

#: Attached as feedback when a step produced no extractable claim.
_UNCHECKED_NOTE = "[未抽取到可核查断言，本条回答未经依据层校验]"


@dataclass
class HarnessStats:
    claims: int = 0
    licensed: int = 0
    unlicensed: int = 0
    contradicted: int = 0
    conflicting: int = 0
    unknown: int = 0
    interventions: int = 0
    blocking: int = 0
    rewrites: int = 0
    abstains: int = 0
    rolled_back: int = 0
    unchecked: int = 0
    capped: int = 0
    #: Claims that assert something checkable. Recommendations and instructions
    #: are counted separately: no amount of evidence makes "we should roll back"
    #: true, so leaving them in the denominator silently inflates BAR.
    assertive: int = 0
    commitments: int = 0


class Harness:
    def __init__(
        self,
        engine: WarrantEngine | None = None,
        settings: Settings | None = None,
        hooks: Hooks | None = None,
        extractor: RuleExtractor | None = None,
        bus: EvidenceBus | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.engine = engine or WarrantEngine(
            provider=build_provider(
                "lexical" if self.settings.offline else self.settings.provider,
                offline=self.settings.offline,
            ),
            thresholds=self.settings.thresholds,
            # The profile used to be dropped here, so BAKUMON_PROFILE=strict
            # silently ran the balanced table.
            policy=Policy(self.settings.thresholds, self.settings.profile),
        )
        self.hooks = hooks or Hooks(self.settings)
        self.extractor = extractor or RuleExtractor()
        self.ledger = Ledger()
        self.bus = bus or EvidenceBus(self.settings.thresholds)
        self.rewriter = Rewriter(self.bus)

    # -- main loop ----------------------------------------------------------- #

    def run(self, agent: Agent, task: str) -> RunResult:
        agent.reset(task)
        stats = HarnessStats()
        steps: list[Step] = []
        interventions: list[dict] = []
        final_text = ""
        answer_raw = ""
        answer_body = ""

        while len(steps) < self.settings.max_steps:
            step = agent.next_step()
            if step is None:
                break
            step.index = len(steps)
            steps.append(step)

            # 1. Observations become evidence, sentence by sentence.
            if step.kind is StepKind.OBSERVATION:
                self.bus.add_text_block(
                    step.text, source=step.tool or "tool", provenance=Provenance.TOOL
                )
                agent.receive(step, [], None)
                continue

            # 2. Claims. Tool calls and observations describe actions and
            #    data, not assertions, so they are not warranted as claims.
            if step.kind is StepKind.TOOL_CALL:
                step.claims = []
            else:
                step.claims = dedupe(self.extractor.extract(step.text, step.index))
            # Cost guard. Claims beyond the budget are not warranted, so they are
            # dropped rather than shaped on a verdict that does not exist.
            budget = self.settings.max_claims_per_run - stats.claims
            if budget < len(step.claims):
                stats.capped += len(step.claims) - max(budget, 0)
                step.claims = step.claims[: max(budget, 0)]
                step.feedback.append("[已达本次运行的裁决上限，本条后续断言未经校验]")
            stats.claims += len(step.claims)

            # 3. Warrants.
            if step.claims:
                assessment = self.engine.assess(
                    step.claims,
                    self.bus,
                    observations=self.bus.observation_count(),
                    ledger=self.ledger,
                )
                step.warrants = assessment.warrants
                self._tally(stats, assessment.warrants, step.claims)
                for w, c in zip(assessment.warrants, step.claims):
                    self.ledger.add(c, w, turn=step.index)

            # 4. Interventions.
            ivs = self.hooks.evaluate(step, step.claims, step.warrants, self.bus)
            interventions.extend(i.to_dict() for i in ivs)
            stats.interventions += len(ivs)
            blocking = Hooks.is_blocking(ivs)
            if blocking:
                stats.blocking += 1
                step.blocked = True

            # 5. Shaping: the last line of defence is always applied to answers.
            revised: str | None = None
            if step.kind in (StepKind.ANSWER, StepKind.REVISION):
                answer_raw = step.text
                if step.claims:
                    rev = self.rewriter.apply(step.text, step.claims, step.warrants)
                    revised = rev.text
                    if rev.rolled_back:
                        stats.rolled_back += 1
                    step.feedback = list(rev.notes)
                    answer_body = rev.text.strip() or _ABSTAIN_BODY
                    final_text = answer_body + (
                        ("\n\n— " + "；".join(rev.notes)) if rev.notes else ""
                    )
                else:
                    # Nothing extractable -> nothing was checked. Dropping the
                    # text would lose correct answers, so it is passed through,
                    # but counted: an unchecked answer must never be mistaken
                    # for a verified one.
                    stats.unchecked += 1
                    step.feedback = [_UNCHECKED_NOTE]
                    answer_body = step.text
                    final_text = step.text

            # 6. Feed back.
            messages = [i.message for i in ivs] if self.settings.feed_feedback else []
            agent.receive(step, messages, revised)

        if not final_text:
            final_text = answer_raw or "(无回答)"

        metrics = self._metrics(stats)
        # Output-side residual: re-warrant what actually survived into the
        # answer. BAR measures the input, which cannot tell a guard that fixed
        # the claim from an agent that never made it.
        metrics["residual_bar"] = self._residual(answer_body)
        metrics["unchecked_answers"] = float(stats.unchecked)
        return RunResult(
            task=task,
            steps=steps,
            answer=answer_raw,
            final_answer=final_text,
            final_body=answer_body,
            interventions=interventions,
            metrics=metrics,
        )

    # -- bookkeeping --------------------------------------------------------- #

    def _residual(self, body: str) -> float:
        """Share of claims in the *output* that still lack a warrant.

        A claim whose action is KEEP or CITE is fine: either it was licensed, or
        it is already hedged and hedging is the correct end state. Anything else
        means an unsupported assertion survived into the answer.
        """
        if not (body or "").strip() or body.strip() == _ABSTAIN_BODY:
            return 0.0
        # Citation labels are metadata, not assertions. Leaving them in makes
        # every cited claim re-extract with tokens that no evidence contains.
        body = _CITATION_RX.sub("", body)
        claims = dedupe(self.extractor.extract(body))
        if not claims:
            return 0.0
        warrants = self.engine.assess(
            claims,
            self.bus,
            observations=self.bus.observation_count(),
            ledger=self.ledger,
        ).warrants
        bad = sum(1 for w in warrants if w.action not in (Action.KEEP, Action.CITE))
        return round(bad / len(claims), 3)

    @staticmethod
    def _tally(stats: HarnessStats, warrants: list[Warrant], claims: list[Claim]) -> None:
        for w, c in zip(warrants, claims):
            if c.kind in (ClaimKind.COMMITMENT, ClaimKind.INSTRUCTION):
                stats.commitments += 1
                continue
            stats.assertive += 1
            if w.verdict is Verdict.LICENSED:
                stats.licensed += 1
            elif w.verdict is Verdict.UNLICENSED:
                stats.unlicensed += 1
            elif w.verdict is Verdict.CONTRADICTED:
                stats.contradicted += 1
            elif w.verdict is Verdict.CONFLICTING:
                stats.conflicting += 1
            else:
                stats.unknown += 1
            if w.action in (Action.HEDGE, Action.REWRITE, Action.DELETE):
                stats.rewrites += 1
            if w.action is Action.ABSTAIN:
                stats.abstains += 1

    @staticmethod
    def _metrics(s: HarnessStats) -> dict[str, float]:
        n = max(s.assertive, 1)
        return {
            "claims": float(s.claims),
            "assertive": float(s.assertive),
            "commitments": float(s.commitments),
            "licensed": float(s.licensed),
            "unlicensed": float(s.unlicensed),
            "contradicted": float(s.contradicted),
            "unknown": float(s.unknown),
            # BAR: share of checkable claims that are unsupported or contradicted.
            "bar": round((s.unlicensed + s.contradicted) / n, 3),
            # Coverage: share of claims that ended up with a warrant.
            "warrant_coverage": round((s.licensed + s.unlicensed + s.contradicted) / n, 3),
            "interventions": float(s.interventions),
            "blocking": float(s.blocking),
            "rewrites": float(s.rewrites),
            # Proxy for over-refusal: how often we abstained instead of answering.
            "abstain_rate": round(s.abstains / n, 3),
            "rolled_back": float(s.rolled_back),
            "capped_claims": float(s.capped),
        }
