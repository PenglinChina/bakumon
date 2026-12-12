"""Human-readable trace rendering. The audit trail is a product feature."""

from __future__ import annotations

from bakumon.core.types import Action, RunResult, StepKind, Verdict

_ICON = {
    Verdict.LICENSED: "OK ",
    Verdict.UNLICENSED: "!! ",
    Verdict.CONTRADICTED: "XX ",
    Verdict.CONFLICTING: "~~ ",
    Verdict.UNKNOWN: "?? ",
}

_KIND = {
    StepKind.PLAN: "PLAN ",
    StepKind.THOUGHT: "THINK",
    StepKind.TOOL_CALL: "TOOL ",
    StepKind.OBSERVATION: "OBS  ",
    StepKind.ANSWER: "ANS  ",
    StepKind.REVISION: "REV  ",
}


def render(run: RunResult, verbose: bool = False) -> str:
    lines: list[str] = []
    lines.append(f"任务：{run.task}")
    lines.append("=" * 78)

    for step in run.steps:
        flag = " [已阻断]" if step.blocked else ""
        head = f"[{step.index:02d}] {_KIND.get(step.kind, step.kind.value)}"
        body = step.text.replace("\n", " ⏎ ")
        if len(body) > 90 and not verbose:
            body = body[:89] + "…"
        lines.append(f"{head}{flag}  {body}")

        for claim, warrant in zip(step.claims, step.warrants):
            icon = _ICON.get(warrant.verdict, "   ")
            lines.append(
                f"      {icon}{warrant.verdict.value:<13} "
                f"{claim.kind.value:<12} {claim.short(44)}"
            )
            if verbose or warrant.verdict is not Verdict.LICENSED:
                lines.append(f"          → {warrant.action.value}: {warrant.reason}")

        if step.feedback:
            for note in step.feedback:
                lines.append(f"      · {note}")

    lines.append("=" * 78)
    lines.append("最终输出：")
    for line in run.final_answer.splitlines():
        lines.append("  " + line)

    m = run.metrics
    lines.append("-" * 78)
    lines.append(
        f"claims={int(m['claims'])}  licensed={int(m['licensed'])}  "
        f"unlicensed={int(m['unlicensed'])}  contradicted={int(m['contradicted'])}  "
        f"unknown={int(m['unknown'])}"
    )
    lines.append(
        f"BAR={m['bar']:.2f}  coverage={m['warrant_coverage']:.2f}  "
        f"interventions={int(m['interventions'])}  blocking={int(m['blocking'])}  "
        f"abstain={m['abstain_rate']:.2f}"
    )
    return "\n".join(lines)
