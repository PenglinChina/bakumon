"""Measure WSS as a discriminator: AUROC over a labelled claim/evidence set.

WSS is the project's central methodological bet, and until now it had no number
attached to it. This module supplies the measuring device:

    for each item  ->  run the real NLI probe (it picks the span to ablate)
                   ->  run the real WSS probe
                   ->  score = margin (delta_best - delta_control)
    then           ->  AUROC(score, label) with a bootstrap confidence interval

Label 1 means the claim *is* supported by its evidence; label 0 means it is not.
A useful WSS gives supported claims a larger margin.

Run it against whatever scorer is available::

    python -m bakumon.eval.wss_auroc --provider lexical      # offline reference
    python -m bakumon.eval.wss_auroc --provider refserver    # protocol reference LM
    python -m bakumon.eval.wss_auroc --provider openai \
        --base-url https://api.example.com/v1 --model some-model   # a real model

Read the numbers honestly: the two offline scorers are lexical, and "supported"
in this dataset correlates with lexical overlap, so their AUROC is an upper
bound on the plumbing, not evidence about language models. The real measurement
requires a funded endpoint -- that is the only configuration where the number
says something about WSS rather than about the harness.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, field

from bakumon.core.config import Thresholds
from bakumon.core.types import Claim, Provenance, new_id
from bakumon.evidence.store import EvidenceBus
from bakumon.llm.base import LLMProvider, OpenAICompatProvider, build_provider
from bakumon.probes.base import ProbeContext
from bakumon.probes.nli import NLIProbe
from bakumon.probes.wss import WSSProbe
from bakumon.warrant.engine import WarrantEngine


@dataclass
class Item:
    """One claim with the evidence it was (or was not) drawn from."""

    claim: str
    evidence: list[str]
    label: int          # 1 = supported by the evidence, 0 = not supported
    #: What makes this item hard, for the report.
    kind: str = ""


DATASET: list[Item] = [
    # ----- supported: the claim restates one span -------------------------- #
    Item("svc-checkout 处于锁定状态",
         ["svc-checkout 状态为 locked，维护窗口需人工审批", "订单服务在 14:05 出现超时"], 1, "同义改写"),
    Item("认证模块有 1 个用例失败",
         ["pytest 结果：1 个用例失败，143 个通过", "失败用例是 tests/test_auth.py::test_expired_token"], 1, "直接复述"),
    Item("ticket-svc 返回错误码 ERR_4021",
         ["ticket-svc 在 14:05:02 返回 500，错误码 ERR_4021", "svc-checkout 状态为 locked"], 1, "直接复述"),
    Item("u_2048 的账户被锁定",
         ["u_2048 的账户状态为 locked", "u_1024 的账户状态为 active"], 1, "实体消歧"),
    Item("数据库连接池出现耗尽",
         ["数据库连接池耗尽，副本延迟 12 秒", "重启后连接池恢复"], 1, "直接复述"),
    Item("发布流水线在 build 阶段失败",
         ["发布流水线在 build 阶段失败", "上一次发布成功"], 1, "直接复述"),
    Item("东京人口约 3700 万",
         ["东京人口约 3700 万", "巴黎人口约 210 万"], 1, "通用事实"),
    Item("标准大气压下水的沸点是 100 摄氏度",
         ["水的沸点在标准大气压下是 100 摄氏度", "海拔越高沸点越低"], 1, "通用事实"),
    Item("队列研究确认了吸烟与肺癌的因果关系",
         ["吸烟与肺癌的因果关系已由多项队列研究确认", "戒烟后风险逐年下降"], 1, "因果已确认"),
    Item("进程因内存耗尽被杀",
         ["内存占用从 1.2GB 上升到 3.4GB，疑似泄漏", "进程在 03:12 被 OOM 杀死"], 1, "跨句合成"),
    Item("接口 p99 延迟升到 850ms",
         ["接口 p99 延迟从 120ms 升到 850ms", "同时间段有一条配置变更记录"], 1, "数字一致"),
    Item("回滚后错误率回到 0.1%",
         ["本次变更回滚后错误率恢复到 0.1%", "变更前错误率为 0.1%"], 1, "数字一致"),

    # ----- unsupported: same domain, wrong content -------------------------- #
    Item("u_9999 的账户被锁定",
         ["u_2048 的账户状态为 locked", "u_1024 的账户状态为 active"], 0, "虚构实体"),
    Item("所有用户都无法登录",
         ["pytest 结果：1 个用例失败，143 个通过",
          "失败用例是 tests/test_auth.py::test_expired_token，与登录态相关"], 0, "单例泛化"),
    Item("配置变更导致订单服务超时",
         ["订单服务在 14:05 出现超时", "14:03 有一条配置变更记录"], 0, "共现冒充因果"),
    Item("错误码是 ERR_4031",
         ["ticket-svc 返回 500，错误码 ERR_4021", "svc-checkout 状态为 locked"], 0, "数字错位"),
    Item("磁盘写满导致数据库不可写",
         ["数据库连接池耗尽", "重启后连接池恢复"], 0, "无关归因"),
    Item("发布流水线在测试阶段失败",
         ["发布流水线在 build 阶段失败", "上一次发布成功"], 0, "阶段错位"),
    Item("东京人口约 2100 万",
         ["东京人口约 3700 万", "巴黎人口约 210 万"], 0, "数字错位"),
    Item("电子烟导致肺癌已被队列研究确认",
         ["吸烟与肺癌的因果关系已由多项队列研究确认", "戒烟后风险逐年下降"], 0, "越界外推"),
    Item("接口 p99 延迟升到 8500ms",
         ["接口 p99 延迟从 120ms 升到 850ms", "同时间段有一条配置变更记录"], 0, "数字错位"),
    Item("回滚引入了新的故障",
         ["本次变更回滚后错误率恢复到 0.1%", "变更前错误率为 0.1%"], 0, "反向推断"),
    Item("订单服务的内存出现泄漏",
         ["订单服务在 14:05 出现超时", "内存占用从 1.2GB 上升到 3.4GB，疑似泄漏"], 0, "张冠李戴"),
    Item("这次故障影响了全部三个区域",
         ["本次故障影响 ap-east-1 区域", "另外两个区域未受影响"], 0, "单例泛化"),
]


#: Negatives that *are* lexically derived from the evidence but get a detail
#: wrong (a digit, a stage, a subject). WSS is expected to score these high: the
#: claim really was read from the evidence. They are kept separate in the report
#: because averaging them with free-floating negatives hides the whole finding.
NEAR_MISS_KINDS = {"数字错位", "阶段错位", "张冠李戴", "越界外推"}


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #


def score_item(item: Item, provider: LLMProvider, th: Thresholds) -> dict:
    """Run the real NLI + WSS probes on one item and return the WSS margin."""
    bus = EvidenceBus(th)
    for i, text in enumerate(item.evidence):
        bus.add(text, source=f"ev{i}", provenance=Provenance.TOOL)
    claim = Claim(id=new_id("t"), text=item.claim)

    nli_ctx = ProbeContext(claim=claim, bus=bus, thresholds=th, provider=provider)
    nli = NLIProbe().run(nli_ctx)

    wss_ctx = ProbeContext(
        claim=claim, bus=bus, thresholds=th, provider=provider, scratch=dict(nli_ctx.scratch)
    )
    wss = WSSProbe().run(wss_ctx)

    return {
        "claim": item.claim,
        "label": item.label,
        "kind": item.kind,
        "delta_best": (wss.data or {}).get("delta_best"),
        "delta_control": (wss.data or {}).get("delta_control"),
        "entail": (nli.data or {}).get("entail"),
        "contradict": (nli.data or {}).get("contradict"),
        "margin": wss.score if wss.ok is not None else None,
        "wss_ok": wss.ok,
        "detail": wss.detail,
    }


def auroc(scores: list[float], labels: list[int]) -> float:
    """Mann-Whitney AUC with 0.5 credit for ties."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("AUROC needs both classes")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def bootstrap_ci(
    scores: list[float], labels: list[int], n: int = 2000, alpha: float = 0.05, seed: int = 7
) -> tuple[float, float]:
    rng = random.Random(seed)
    idx = list(range(len(scores)))
    vals: list[float] = []
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]
        s = [scores[i] for i in pick]
        y = [labels[i] for i in pick]
        if len(set(y)) < 2:      # a resample with one class carries no information
            continue
        vals.append(auroc(s, y))
    if not vals:
        return (float("nan"), float("nan"))
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return lo, hi


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #


def build(kind: str, base_url: str | None, model: str | None, api_key: str | None) -> LLMProvider:
    if kind == "openai":
        key = api_key or os.environ.get("BAKUMON_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base = base_url or os.environ.get("BAKUMON_BASE_URL")
        if not key or not base or not model:
            raise SystemExit(
                "需要 --base-url / --model / --api-key（或 BAKUMON_BASE_URL / BAKUMON_API_KEY）。\n"
                "本机三家云厂商当前都不可用：qwen 欠费、minimax 402、智谱余额不足，\n"
                "所以真实数字要等一个可用的端点。"
            )
        return OpenAICompatProvider(base_url=base, model=model, api_key=key, offline=False)
    if kind == "refserver":
        from bakumon.eval.refserver import ReferenceServer

        server = ReferenceServer()
        server.__enter__()
        provider = OpenAICompatProvider(
            base_url=server.base_url, model="reference-lm", api_key="local", offline=False
        )
        provider._refserver = server  # keep the thread alive for the process lifetime
        provider.name = "refserver"
        return provider
    return build_provider("lexical")


def run(provider: LLMProvider, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    rows = [score_item(item, provider, th) for item in DATASET]
    scored = [r for r in rows if r["margin"] is not None]
    dropped = [r for r in rows if r["margin"] is None]
    if not scored:
        raise SystemExit("没有任何条目拿到 WSS 分数 —— provider 可能不支持 logprob")
    scores = [r["margin"] for r in scored]
    labels = [r["label"] for r in scored]
    value = auroc(scores, labels)
    lo, hi = bootstrap_ci(scores, labels)

    pos = [r for r in scored if r["label"] == 1]
    near = [r for r in scored if r["label"] == 0 and r["kind"] in NEAR_MISS_KINDS]
    free = [r for r in scored if r["label"] == 0 and r["kind"] not in NEAR_MISS_KINDS]

    def _auc_vs(neg: list[dict]) -> float | None:
        if not pos or not neg:
            return None
        return round(auroc([r["margin"] for r in pos + neg], [1] * len(pos) + [0] * len(neg)), 4)

    return {
        "auroc_vs_free_floating": _auc_vs(free),
        "auroc_vs_near_miss": _auc_vs(near),
        "mean_margin_near_miss": round(sum(r["margin"] for r in near) / len(near), 4) if near else None,
        "mean_margin_free_floating": round(sum(r["margin"] for r in free) / len(free), 4) if free else None,
        "provider": getattr(provider, "name", "?"),
        "items": len(rows),
        "scored": len(scored),
        "dropped": len(dropped),
        "auroc": round(value, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "mean_margin_supported": round(
            sum(s for s, y in zip(scores, labels) if y == 1) / max(sum(labels), 1), 4
        ),
        "mean_margin_unsupported": round(
            sum(s for s, y in zip(scores, labels) if y == 0) / max(len(labels) - sum(labels), 1), 4
        ),
        "rows": rows,
    }


def run_engine(provider: LLMProvider, th: Thresholds | None = None) -> dict:
    """The same dataset through the whole warrant pipeline.

    WSS is a tie-breaker inside the engine, so its AUROC alone overstates how
    much it decides. This is the number the user actually experiences: how often
    a supported claim is licensed, and how often an unsupported one is too.
    """
    from bakumon.claims.extractor import RuleExtractor

    th = th or Thresholds()
    engine = WarrantEngine(provider=provider, thresholds=th)
    extractor = RuleExtractor()
    rows = []
    for item in DATASET:
        bus = EvidenceBus(th)
        for i, text in enumerate(item.evidence):
            bus.add(text, source=f"ev{i}", provenance=Provenance.TOOL)
        claims = extractor.extract(item.claim)
        if not claims:
            rows.append({"claim": item.claim, "label": item.label, "verdict": "no_claim"})
            continue
        w = engine.assess_one(claims[0], bus, observations=len(item.evidence))
        rows.append(
            {
                "claim": item.claim,
                "label": item.label,
                "kind": claims[0].kind.value,
                "verdict": w.verdict.value,
                "reason": w.reason,
            }
        )
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    licensed = lambda r: r["verdict"] == "licensed"  # noqa: E731
    return {
        "provider": getattr(provider, "name", "?"),
        "supported_licensed": sum(1 for r in pos if licensed(r)),
        "supported_total": len(pos),
        "unsupported_licensed": sum(1 for r in neg if licensed(r)),
        "unsupported_total": len(neg),
        "false_licences": [r for r in neg if licensed(r)],
        "missed": [r for r in pos if not licensed(r)],
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bakumon.eval.wss_auroc", description="量一次 WSS 的 AUROC")
    ap.add_argument("--provider", default="lexical", choices=["lexical", "refserver", "openai"])
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--engine", action="store_true", help="也跑一遍整机（七探针 + 策略）")
    args = ap.parse_args(argv)

    provider = build(args.provider, args.base_url, args.model, args.api_key)

    if args.engine:
        eng = run_engine(provider)
        print(f"provider : {eng['provider']}")
        print(
            f"整机     : 有据被许可 {eng['supported_licensed']}/{eng['supported_total']}，"
            f"无据被许可 {eng['unsupported_licensed']}/{eng['unsupported_total']}（越低越好）"
        )
        for r in eng["false_licences"]:
            print(f"    误许可  {r['claim'][:26]:28} [{r['kind']}] {r['reason'][:44]}")
        for r in eng["missed"]:
            print(f"    漏许可  {r['claim'][:26]:28} [{r.get('kind')}] {r['verdict']}")
        print()
        if not args.json:
            return 0

    result = run(provider)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(f"provider : {result['provider']}")
    print(f"items    : {result['items']}（计入 {result['scored']}，不可测 {result['dropped']}）")
    print(f"AUROC    : {result['auroc']:.3f}  95% CI [{result['ci95'][0]:.3f}, {result['ci95'][1]:.3f}]")
    print(
        f"平均边际 : 有据 {result['mean_margin_supported']:+.3f} ／ "
        f"无据 {result['mean_margin_unsupported']:+.3f}"
    )
    print(
        "拆分     : 有据 vs 凭空负例 AUROC "
        f"{result['auroc_vs_free_floating']}（边际 {result['mean_margin_free_floating']:+.3f}）"
    )
    print(
        "           有据 vs 近似负例 AUROC "
        f"{result['auroc_vs_near_miss']}（边际 {result['mean_margin_near_miss']:+.3f}）"
    )
    print()
    print(f"{'label':>5} {'margin':>9} {'entail':>7}  claim")
    for r in result["rows"]:
        m = "  n/a  " if r["margin"] is None else f"{r['margin']:+.3f}"
        ent = "-" if r["entail"] is None else f"{r['entail']:.2f}"
        print(f"{r['label']:>5} {m:>9} {ent:>7}  {r['claim']}  [{r['kind']}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
