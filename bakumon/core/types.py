"""Core data model for the Bakumon warrant layer.

Everything the system reasons about is one of these objects. They are plain
dataclasses (no pydantic) so the framework runs on a stock Python install.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class ClaimKind(str, Enum):
    """What kind of warrant a claim needs."""

    FACT = "fact"                 # verifiable: needs an evidence span
    CAUSAL = "causal"             # "A causes B": needs a causal licence
    STATISTICAL = "statistical"   # "most / always / more X means more Y"
    ASSUMPTION = "assumption"     # a premise the agent invented to keep going
    COMMITMENT = "commitment"     # something the agent promised / committed to
    INSTRUCTION = "instruction"   # a constraint that came from the user


class Modality(str, Enum):
    ASSERT = "assert"
    HEDGE = "hedge"
    QUESTION = "question"
    HYPOTHETICAL = "hypothetical"


class Verdict(str, Enum):
    """The five-state ruling. The whole point of the system.

    ``unlicensed`` is the interesting one: nothing contradicts it, but nothing
    supports it either. That is where "baseless association" lives.
    """

    LICENSED = "licensed"
    CONTRADICTED = "contradicted"
    UNLICENSED = "unlicensed"
    CONFLICTING = "conflicting"
    UNKNOWN = "unknown"


class Action(str, Enum):
    KEEP = "keep"
    CITE = "cite"
    HEDGE = "hedge"
    REWRITE = "rewrite"
    DELETE = "delete"
    ABSTAIN = "abstain"
    BLOCK = "block"
    REQUEST_EVIDENCE = "request_evidence"


class StepKind(str, Enum):
    PLAN = "plan"
    THOUGHT = "thought"
    TOOL_CALL = "tool_call"
    OBSERVATION = "observation"
    ANSWER = "answer"
    REVISION = "revision"


class Provenance(str, Enum):
    """Where a piece of text came from. Only the first four are *evidence*."""

    USER = "user"
    TOOL = "tool"
    RETRIEVAL = "retrieval"
    PRIOR_TURN = "prior_turn"
    MODEL_MEMORY = "model_memory"  # NOT evidence: the model's own recall
    MENTION = "mention"            # something merely mentioned, never asserted


#: Provenances that are allowed to license a claim.
EVIDENTIAL: frozenset[Provenance] = frozenset(
    {Provenance.USER, Provenance.TOOL, Provenance.RETRIEVAL, Provenance.PRIOR_TURN}
)


# --------------------------------------------------------------------------- #
# Objects
# --------------------------------------------------------------------------- #


@dataclass
class Evidence:
    """A span of text that may license or contradict a claim."""

    id: str
    text: str
    source: str                       # tool name / doc id / "user"
    provenance: Provenance
    credibility: float = 0.6          # 0..1, assigned by the provenance grader
    timestamp: str = field(default_factory=now_iso)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_evidential(self) -> bool:
        return self.provenance in EVIDENTIAL

    @property
    def is_current(self) -> bool:
        """False once another span has superseded this one.

        A superseded span is history, not evidence: it must stop licensing and
        contradicting claims the moment it is replaced.
        """
        return not self.meta.get("superseded_by")

    def short(self, n: int = 48) -> str:
        t = (self.text or "").replace("\n", " ")
        return t if len(t) <= n else t[: n - 1] + "…"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["provenance"] = self.provenance.value
        return d


@dataclass
class Claim:
    """One minimal, independently checkable assertion."""

    id: str
    text: str
    kind: ClaimKind = ClaimKind.FACT
    modality: Modality = Modality.ASSERT
    subject: str | None = None
    relation: str | None = None
    object: str | None = None
    polarity: int = 1                 # +1 asserted, -1 negated
    specificity: float = 0.0          # 0..1; higher == riskier if wrong
    cues: list[str] = field(default_factory=list)
    span: tuple[int, int] | None = None
    step_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["modality"] = self.modality.value
        return d

    def short(self, n: int = 48) -> str:
        t = self.text.replace("\n", " ")
        return t if len(t) <= n else t[: n - 1] + "…"


@dataclass
class ProbeResult:
    """One probe's opinion. ``ok=None`` means 'not applicable'."""

    name: str
    ok: bool | None
    score: float
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Warrant:
    """The ruling on a claim, plus why, plus what to do about it."""

    claim_id: str
    verdict: Verdict
    action: Action
    reason: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    rule_id: str | None = None
    probes: dict[str, ProbeResult] = field(default_factory=dict)
    wss: float | None = None
    confidence: float = 0.0
    degraded: bool = False            # a probe was unavailable
    cost_ms: int = 0

    @property
    def is_problem(self) -> bool:
        return self.verdict in (Verdict.CONTRADICTED, Verdict.UNLICENSED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "verdict": self.verdict.value,
            "action": self.action.value,
            "reason": self.reason,
            "evidence_ids": self.evidence_ids,
            "rule_id": self.rule_id,
            "wss": self.wss,
            "confidence": round(self.confidence, 3),
            "degraded": self.degraded,
            "cost_ms": self.cost_ms,
            "probes": {k: v.to_dict() for k, v in self.probes.items()},
        }


@dataclass
class Step:
    """One unit of agent behaviour: a thought, a tool call, an observation, ..."""

    index: int
    kind: StepKind
    text: str
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    claims: list[Claim] = field(default_factory=list)
    warrants: list[Warrant] = field(default_factory=list)
    blocked: bool = False
    feedback: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind.value,
            "text": self.text,
            "tool": self.tool,
            "args": self.args,
            "blocked": self.blocked,
            "feedback": self.feedback,
            "claims": [c.to_dict() for c in self.claims],
            "warrants": [w.to_dict() for w in self.warrants],
        }


@dataclass
class LedgerEntry:
    claim: Claim
    warrant: Warrant
    turn: int
    timestamp: str = field(default_factory=now_iso)
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "warrant": self.warrant.to_dict(),
            "turn": self.turn,
            "timestamp": self.timestamp,
            "superseded_by": self.superseded_by,
        }


@dataclass
class Assessment:
    """Result of warranting a batch of claims."""

    claims: list[Claim]
    warrants: list[Warrant]

    @property
    def problems(self) -> list[Warrant]:
        return [w for w in self.warrants if w.is_problem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claims": [c.to_dict() for c in self.claims],
            "warrants": [w.to_dict() for w in self.warrants],
        }


@dataclass
class RunResult:
    """Result of a full harness run."""

    task: str
    steps: list[Step]
    answer: str
    final_answer: str
    interventions: list[dict[str, Any]]
    metrics: dict[str, float]
    #: The shaped answer without the appended notes; this is what residual
    #: metrics are computed on.
    final_body: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "answer": self.answer,
            "final_answer": self.final_answer,
            "final_body": self.final_body,
            "steps": [s.to_dict() for s in self.steps],
            "interventions": self.interventions,
            "metrics": self.metrics,
        }
