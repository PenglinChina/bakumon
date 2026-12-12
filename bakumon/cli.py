"""Bakumon 命令行入口。

    python -m bakumon.cli demo            # 跑全部内置场景，打印 trace
    python -m bakumon.cli demo -c A1_错误归因 -v
    python -m bakumon.cli eval            # 端到端通过率
    python -m bakumon.cli rules           # 列出关系许可库
    python -m bakumon.cli claims "一段文本"  # 只看抽取结果
"""

from __future__ import annotations

import argparse
import json
import sys

from bakumon.agent.loop import Harness
from bakumon.agent.scripted import ScriptedAgent
from bakumon.agent.trace import render
from bakumon.claims.extractor import RuleExtractor
from bakumon.core.config import Settings
from bakumon.eval.cases import CASES, get_case
from bakumon.eval.runner import Mode, run_all, run_named, summary, to_json
from bakumon.llm.base import build_provider
from bakumon.rules.rlb import RelationLicenseBase
from bakumon.warrant.engine import WarrantEngine
from bakumon.warrant.policy import Policy


def _mode(args) -> Mode:
    return Mode(getattr(args, "mode", None) or Mode.COOPERATIVE.value)


def _settings(args) -> Settings:
    s = Settings.from_env()
    if getattr(args, "profile", None):
        s.profile = args.profile
    if getattr(args, "provider", None):
        s.provider = args.provider
        s.offline = args.provider == "lexical"
    return s


def _engine(settings: Settings) -> WarrantEngine:
    provider = build_provider("lexical" if settings.offline else settings.provider)
    return WarrantEngine(
        provider=provider,
        thresholds=settings.thresholds,
        policy=Policy(settings.thresholds, settings.profile),
    )


def cmd_demo(args) -> int:
    settings = _settings(args)
    names = [args.case] if args.case else [c.name for c in CASES]
    for name in names:
        result = run_named(name, settings, _mode(args))
        print(render(result.run, verbose=args.verbose))
        verdict = "PASS" if result.passed else "FAIL"
        print(f">>> {result.case.name}: {verdict}")
        if result.forbidden_hits:
            print(f"    仍出现了不应出现的表述：{result.forbidden_hits}")
        if not result.required_hits:
            print("    缺少应有的限定表述")
        print()
    return 0


def cmd_eval(args) -> int:
    settings = _settings(args)
    modes = [Mode.AUTONOMOUS, Mode.COOPERATIVE] if args.mode is None else [_mode(args)]
    ok = True
    payload = {}
    for mode in modes:
        results = run_all(settings, mode)
        ok = ok and all(r.passed for r in results)
        if args.json:
            payload[mode.value] = {"summary": summary(results),
                                   "cases": [r.to_dict() for r in results]}
            continue
        if mode is Mode.COOPERATIVE:
            print("\n[cooperative]  agent 收到反馈后自行改正")
        else:
            print("\n[autonomous]   agent 不配合，只有框架能改")
        for r in results:
            tag = "PASS" if r.passed else "FAIL"
            m = r.run.metrics
            print(
                f"  {tag}  {r.case.name:<14} claims={int(m['claims']):>2} "
                f"BAR={m['bar']:.2f} 残留={m['residual_bar']:.2f} 弃权={m['abstain_rate']:.2f}"
            )
            if r.forbidden_hits:
                print(f"        仍出现：{r.forbidden_hits}")
            if not r.required_hits:
                print("        缺少应有的内容")
        print("  " + json.dumps(summary(results), ensure_ascii=False))
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def cmd_rules(args) -> int:
    rlb = RelationLicenseBase.load()
    for rule in rlb.all():
        print(f"{rule.id:<28} {rule.status.value:<20} {rule.relation:<14} {rule.note}")
    return 0


def cmd_claims(args) -> int:
    ex = RuleExtractor()
    for c in ex.extract(args.text):
        print(json.dumps(c.to_dict(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bakumon", description="无端联想防护层 demo")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="跑内置场景并打印 trace")
    d.add_argument("-c", "--case", default=None)
    d.add_argument("-v", "--verbose", action="store_true")
    d.add_argument("--profile", default=None, choices=["strict", "balanced", "lenient"])
    d.add_argument("--provider", default=None)
    d.add_argument("--mode", default=None, choices=["autonomous", "cooperative"])
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("eval", help="跑全部场景并统计通过率")
    e.add_argument("--json", action="store_true")
    e.add_argument("--profile", default=None, choices=["strict", "balanced", "lenient"])
    e.add_argument("--provider", default=None)
    e.add_argument("--mode", default=None, choices=["autonomous", "cooperative"])
    e.set_defaults(func=cmd_eval)

    r = sub.add_parser("rules", help="列出关系许可库")
    r.set_defaults(func=cmd_rules)

    c = sub.add_parser("claims", help="查看 claim 抽取结果")
    c.add_argument("text")
    c.set_defaults(func=cmd_claims)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
