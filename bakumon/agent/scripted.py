"""A scripted agent, used for tests and for the offline demo.

It plays a fixed trajectory. When the harness blocks a step it can emit a
pre-written revision, which is exactly what a real agent would do after being
told "that claim has no evidence".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bakumon.core.types import Step, StepKind


@dataclass
class ScriptedStep:
    kind: StepKind
    text: str
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    #: Emitted (as a REVISION step) if this step is blocked.
    revision: str | None = None


class ScriptedAgent:
    """Deterministic stand-in for a real agent."""

    def __init__(self, script: list[ScriptedStep], cooperative: bool = True) -> None:
        #: In non-cooperative mode the agent still *sees* the feedback but does
        #: not act on it. That is the whole point of the autonomous tier: it
        #: measures what the guard can enforce by itself.
        self.cooperative = cooperative
        self.script = script
        self._i = 0
        self._pending: list[Step] = []
        self._budget = len(script) * 2 + 4

    def reset(self, task: str) -> None:
        self._i = 0
        self._pending = []
        self._budget = len(self.script) * 2 + 4

    def next_step(self) -> Step | None:
        if self._budget <= 0:
            return None
        self._budget -= 1
        if self._pending:
            return self._pending.pop(0)
        if self._i >= len(self.script):
            return None
        spec = self.script[self._i]
        self._i += 1
        return Step(
            index=self._i - 1,
            kind=spec.kind,
            text=spec.text,
            tool=spec.tool,
            args=dict(spec.args),
        )

    def receive(self, step: Step, messages: list[str], revised: str | None = None) -> None:
        if not messages or not self.cooperative:
            return
        # Find the spec that produced this step to see whether a revision exists.
        spec = self._spec_for(step)
        if spec is not None and spec.revision:
            self._pending.append(
                Step(index=step.index, kind=StepKind.REVISION, text=spec.revision)
            )

    # -- internals ----------------------------------------------------------- #

    def _spec_for(self, step: Step) -> ScriptedStep | None:
        for spec in self.script:
            if spec.text == step.text and spec.kind is step.kind:
                return spec
        return None
