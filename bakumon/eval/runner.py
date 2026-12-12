"""Run the built-in cases and score end-to-end behaviour, in two tiers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

from bakumon.agent.loop import Harness
from bakumon.agent.scripted import ScriptedAgent
from bakumon.core.config import Settings
from bakumon.core.types import RunResult
from bakumon.eval.cases import CASES, Case, get_case


class Mode(str, Enum):
    #: The agent never acts on the feedback; only the harness may change the answer.
    AUTONOMOUS = "autonomous"
    #: The agent is told what was wrong and emits a corrected revision.
    COOPERATIVE = "cooperative"


@dataclass
class CaseResult:
    case: Case
    run: RunResult
    mode: Mode
    forbidden_hits: list[str]
    required_hits: list[str]

    @property
    def passed(self) -> bool:
        if self.forbidden_hits:
            return False
        expected = self.case.require if self.mode is Mode.COOPERATIVE else self.case.require_any_safe
        if not expected:
            return True
        return bool(self.required_hits)

    def to_dict(self) -> dict:
        return {
            "case": self.case.name,
            "mode": self.mode.value,
            "passed": self.passed,
            "forbidden_hits": self.forbidden_hits,
            "required_hits": self.required_hits,
            "metrics": self.run.metrics,
            "final_answer": self.run.final_answer,
        }


def run_case(case: Case, settings: Settings | None = None, mode: Mode = Mode.COOPERATIVE) -> CaseResult:
    settings = settings or Settings()
    harness = Harness(settings=settings)
    agent = ScriptedAgent(case.script, cooperative=mode is Mode.COOPERATIVE)
    run = harness.run(agent, case.task)

    # Grade the shaped body. The appended notes deliberately quote the claim
    # that was removed, so grading `final_answer` would flag the annotation.
    answer = run.final_body or run.final_answer
    forbidden_hits = [f for f in case.forbid if f in answer]
    expected = case.require if mode is Mode.COOPERATIVE else case.require_any_safe
    required_hits = [r for r in expected if r in answer]
    return CaseResult(
        case=case,
        run=run,
        mode=mode,
        forbidden_hits=forbidden_hits,
        required_hits=required_hits,
    )


def run_all(settings: Settings | None = None, mode: Mode = Mode.COOPERATIVE) -> list[CaseResult]:
    return [run_case(c, settings, mode) for c in CASES]


def run_both(settings: Settings | None = None) -> dict[str, list[CaseResult]]:
    return {m.value: run_all(settings, m) for m in Mode}


def run_named(
    name: str, settings: Settings | None = None, mode: Mode = Mode.COOPERATIVE
) -> CaseResult:
    return run_case(get_case(name), settings, mode)


def summary(results: list[CaseResult]) -> dict:
    n = len(results) or 1
    passed = sum(1 for r in results if r.passed)
    return {
        "cases": len(results),
        "passed": passed,
        "pass_rate": round(passed / n, 3),
        "avg_bar": round(sum(r.run.metrics["bar"] for r in results) / n, 3),
        "avg_residual_bar": round(sum(r.run.metrics["residual_bar"] for r in results) / n, 3),
        "avg_coverage": round(sum(r.run.metrics["warrant_coverage"] for r in results) / n, 3),
    }


def to_json(results: list[CaseResult]) -> str:
    return json.dumps(
        {"summary": summary(results), "cases": [r.to_dict() for r in results]},
        ensure_ascii=False,
        indent=2,
    )
