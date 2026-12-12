"""Probe protocol and shared context.

A probe is a small, independent, replaceable check. Each returns a
``ProbeResult``; ``ok=None`` means "not applicable to this claim". The engine
degrades rather than fails when a probe is unavailable -- warranting must never
be all-or-nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from bakumon.core.config import Thresholds
from bakumon.core.types import Claim, ProbeResult
from bakumon.evidence.store import EvidenceBus
from bakumon.llm.base import LLMProvider


@dataclass
class ProbeContext:
    claim: Claim
    bus: EvidenceBus
    thresholds: Thresholds
    provider: LLMProvider | None = None
    observations: int = 0
    #: Optional claim ledger, used to detect cross-turn self-contradiction.
    ledger: object | None = None
    #: Cross-probe communication (e.g. NLI picks the best span, WSS ablates it).
    scratch: dict = field(default_factory=dict)

    def evidential_text(self) -> str:
        return "\n".join(e.text for e in self.bus.all(evidential_only=True))


class Probe(Protocol):
    name: str

    def run(self, ctx: ProbeContext) -> ProbeResult: ...
