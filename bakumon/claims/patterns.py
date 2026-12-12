"""Cue lexicons for Chinese and English.

These are the surface signals the extractor uses to decide what *kind* of
warrant a sentence needs. They are intentionally explicit and editable: adding a
cue is the cheapest way to extend coverage.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Causal language  -> ClaimKind.CAUSAL
# --------------------------------------------------------------------------- #

#: 只收高精度因果线索。像「影响 / 产生 / 带来 / 推动 / 驱动 / 决定」这类词
#: 在中文里太容易命中非因果用法（"影响面"、"产生疑问"、"决定是否回滚"），
#: 会造成大量假阳性，因此只保留带宾语的复合形式。
CAUSAL_ZH = [
    "导致", "造成", "引起", "引发", "使得", "促使", "因为", "由于",
    "影响到", "影响了", "产生影响", "造成影响", "归因于",
    "归咎于", "根源在于", "原因在于", "之所以", "罪魁祸首",
]

#: Conclusion connectors. On their own they do NOT assert causation -- "所以需要
#: 回滚" is a recommendation, not "A caused B".
CONCLUSION_ZH = ["所以", "因此", "从而", "进而", "可见", "由此可见"]
CONCLUSION_EN = ["therefore", "thus", "hence"]

#: Recommendation markers. A sentence that recommends an action is a commitment,
#: not a factual or causal claim.
RECOMMEND_ZH = ["需要", "应该", "建议", "必须", "应当", "应立即", "务必", "最好先", "应先", "需先", "先对比"]
RECOMMEND_EN = ["should", "must", "need to", "recommend", "ought to"]

CAUSAL_EN = [
    "cause", "causes", "caused", "causing", "lead to", "leads to", "led to",
    "result in", "results in", "resulted in", "drive", "drives", "drove",
    "because", "due to", "attributable",
    "triggers", "induces", "produces", "stems from", "root cause", "explains",
]

# Inference language: "X proves Y", "this means Y". Needs a rule/OCR style
# licence, not just a fact lookup.
INFERENCE_ZH = ["说明", "证明", "表明", "意味着", "可见", "由此可见", "这说明", "印证", "推断"]
INFERENCE_EN = ["proves", "prove", "shows that", "demonstrates", "indicates", "implies", "means that", "suggests that"]

# --------------------------------------------------------------------------- #
# Correlation language  -> downgrade causal claims, not a licence by itself
# --------------------------------------------------------------------------- #

CORRELATIONAL_ZH = ["相关", "有关", "关联", "正相关", "负相关", "伴随", "同步", "对应", "挂钩"]
CORRELATIONAL_EN = ["correlated", "correlation", "associated", "association", "linked", "related", "co-occur"]

# --------------------------------------------------------------------------- #
# Generalisation  -> ClaimKind.STATISTICAL
# --------------------------------------------------------------------------- #

GENERALIZATION_ZH = [
    "总是", "往往", "通常", "普遍", "大多数", "绝大多数", "所有", "全部", "必然",
    "从来", "从不", "总是会", "一律", "无一例外", "越多", "越来", "更容",
]
GENERALIZATION_EN = [
    "always", "never", "usually", "typically", "generally", "most", "all",
    "every", "none", "tend to", "tends to", "invariably",
]

# --------------------------------------------------------------------------- #
# Hedges  -> Modality.HEDGE, lowers risk
# --------------------------------------------------------------------------- #

HEDGE_ZH = [
    "可能", "也许", "或许", "大概", "似乎", "好像", "据说", "据称", "有人认为",
    "估计", "未必", "不一定", "有待", "疑似", "推测", "初步",
    "尚未证实", "未证实", "无法确认", "不能确认", "不确定", "待确认", "无法核实",
    "未发现", "没有发现", "未观察到", "进一步确认", "需进一步",
]
HEDGE_EN = [
    "may", "might", "could", "possibly", "probably", "perhaps", "seems",
    "appears", "reportedly", "allegedly", "likely", "unlikely", "suggest",
    "preliminary",
]

# --------------------------------------------------------------------------- #
# Negation
# --------------------------------------------------------------------------- #

# Listed explicitly to avoid false hits from 不同 / 不仅 / 不但 / 不断 / 不少.
#: 注意：不要收录「不能 / 无法」这类情态词——它们否定的是「做某事的能力」，
#: 而不是命题的真假（"不能继续发布" 并不否定 "状态是 locked"）。把它们算作
#: 否定会造成大量假阳性的极性冲突。
NEGATION_ZH = [
    "不是", "并非", "并没有", "没有", "从未", "并不", "不会",
    "不存在", "不具", "未曾", "绝不", "未出现", "未曾出现",
]
NEGATION_EN = ["not", "no", "never", "none", "cannot", "without", "neither", "nor"]

_NEG_ZH_RX = re.compile("|".join(re.escape(x) for x in NEGATION_ZH))


def find_cues(text: str, cues: list[str]) -> list[str]:
    """Case-insensitive cue lookup, returns the cues actually present."""
    low = (text or "").lower()
    return [c for c in cues if c.lower() in low]


def find_negation(text: str) -> bool:
    low = (text or "").lower()
    if _NEG_ZH_RX.search(low):
        return True
    return any(re.search(rf"\b{re.escape(w)}\b", low) for w in NEGATION_EN)


# --------------------------------------------------------------------------- #
# Specificity: how damaging would it be if this claim were wrong?
# --------------------------------------------------------------------------- #

_NUM_RX = re.compile(r"\d+(?:[.,]\d+)*\s*%?")
_DATE_RX = re.compile(r"\d{2,4}\s*[-/年]\s*\d{1,2}|\d{1,2}\s*月|\d{1,2}\s*日")
_UNIT_RX = re.compile(r"\d+\s*(?:%|％|万|亿|千|百|倍|ms|s|min|h|GB|MB|KB|ms|个|次|人|元|美元|件|条)")
_QUOTED_RX = re.compile(r"[「『“\"《][^」』”\"》]{2,30}[」』”\"》]")
_ID_RX = re.compile(r"\b[A-Za-z][A-Za-z0-9]*[_\-/][A-Za-z0-9_\-/]+\b")


def specificity(text: str) -> float:
    """0..1 heuristic. Numbers, dates, units, quoted names and ids all raise it."""
    t = text or ""
    score = 0.0
    if _NUM_RX.search(t):
        score += 0.30
    if _DATE_RX.search(t):
        score += 0.20
    if _UNIT_RX.search(t):
        score += 0.15
    if _QUOTED_RX.search(t):
        score += 0.15
    if _ID_RX.search(t):
        score += 0.20
    return round(min(score, 1.0), 3)
