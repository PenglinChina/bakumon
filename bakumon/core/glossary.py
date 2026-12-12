"""Bilingual glossary.

Real logs, tickets and APIs are half English and half Chinese; claims are
usually written in one language only. Pure lexical grounding therefore fails
across the language boundary for reasons that have nothing to do with
hallucination.

This module is the cheapest honest fix: a hand-curated term table that projects
both sides onto a small canonical vocabulary. It is a *seed*, not a solution --
at any real scale this should be replaced by a multilingual embedding model.
Keep the table small and domain-specific, or it becomes a source of false
matches in its own right.
"""

from __future__ import annotations

GLOSSARY: dict[str, str] = {
    # ops / engineering
    "配置": "config",
    "变更": "change",
    "回滚": "rollback",
    "超时": "timeout",
    "重试": "retry",
    "日志": "log",
    "部署": "deploy",
    "发布": "release",
    "报错": "error",
    "错误码": "error_code",
    "服务": "service",
    "接口": "api",
    "内存": "memory",
    "泄漏": "leak",
    "重启": "restart",
    "账户": "account",
    "锁定": "locked",
    "状态": "status",
    "测试": "test",
    "失败": "fail",
    "通过": "pass",
    "用例": "case",
    "模块": "module",
    "用户": "user",
    # general facts
    "首都": "capital",
    "人口": "population",
    "出生": "birth",
    "年龄": "age",
    "研究": "study",
    "队列": "cohort",
    "相关": "correlation",
    "因果": "causal",
}

#: Lookup by canonical form as well, so English text also gets normalised.
_BY_CANON = {v: v for v in GLOSSARY.values()}


def canonical_terms(text: str) -> set[str]:
    """Canonical tokens present in ``text`` (either language)."""
    low = (text or "").lower()
    if not low:
        return set()
    out: set[str] = set()
    for zh, en in GLOSSARY.items():
        if zh in low:
            out.add(en)
    for en in _BY_CANON:
        if en in low:
            out.add(en)
    return out
