"""Output shaping: turn warrants into an edit plan.

Two rules govern everything here:

1. **Minimal edit.** Rewrite the sentence, never the document. Q-S-E's
   whole-document regeneration demonstrably loses information (ROUGE -2%) and
   drift compounds over iterations.
2. **Information preservation gate.** If a revision drops any licensed claim,
   roll it back. Refusing to answer is a legitimate outcome; silently deleting
   the correct parts is not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bakumon.core import text as T
from bakumon.core.types import Action, Claim, Verdict, Warrant
from bakumon.evidence.store import EvidenceBus

_CAUSAL_RX = re.compile(r"^(.*?)(导致|造成|引起|引发|促使|使得)(.*)$", re.S)
#: "A 是 B 导致的（，rest）" -- the object sits before the verb, so it needs its
#: own form; moving it across the verb produces garbage like "A 与的，rest".
_CAUSAL_IS_RX = re.compile(r"^(.*?)是(.+?)(导致|造成|引起|引发)(的)(.*)$", re.S)
_EN_CAUSAL_RX = re.compile(r"^(.*?)\b(causes|caused|leads to|led to|results in|resulted in|drives)\b(.*)$", re.I | re.S)

_ASSOC_ZH = "与{obj}存在关联（因果尚未证实）"
_ASSOC_EN = "is associated with{obj} (causation not established)"

_CLAUSE_PUNCT = re.compile(r"[，,。；;]")
_TRAILING_PUNCT = " 。.！!？?"


def _clean_operand(s: str) -> bool:
    """True when ``s`` can be dropped into "A 与 B 存在关联" without mangling it."""
    s = (s or "").strip(" ，,。；;：:")
    if not s or s.startswith("的"):
        return False
    return not _CLAUSE_PUNCT.search(s)


@dataclass
class Revision:
    text: str
    original: str
    notes: list[str] = field(default_factory=list)
    applied: list[dict] = field(default_factory=list)
    rolled_back: bool = False
    licensed_before: int = 0
    licensed_after: int = 0

    @property
    def coverage(self) -> float:
        if self.licensed_before == 0:
            return 1.0
        return self.licensed_after / self.licensed_before


_ALREADY_HEDGED = (
    "尚未证实", "未证实", "无法确认", "不能确认", "不确定", "可能", "相关而非因果",
    "不足以", "未发现", "没有证据", "据目前所见", "无法核实", "待确认",
    "not established", "unconfirmed", "cannot confirm", "may ", "might ",
)


def is_hedged(sentence: str) -> bool:
    low = sentence.lower()
    return any(h in low for h in _ALREADY_HEDGED)


def hedge_sentence(sentence: str) -> str:
    """Downgrade a causal claim to an association, preserving the sentence.

    Three forms, in decreasing order of cleanliness. Every path removes the
    causal verb: leaving "导致" in place while adding a disclaimer would still
    assert the thing we just ruled unlicensed.
    """
    if is_hedged(sentence):
        return sentence

    # 1. "A 是 B 导致的，rest" -> "A，rest（B 与它的相关性尚未证实）"
    m = _CAUSAL_IS_RX.match(sentence)
    if m:
        subj = m.group(1).strip(" ，,")
        obj = m.group(2).strip()
        rest = m.group(5).rstrip(_TRAILING_PUNCT)
        if subj and obj and _clean_operand(obj):
            return f"{subj}{rest}（{obj}与它的相关性尚未证实）。"

    # 2. "A 导致 B" -> "A 与 B 存在关联（因果尚未证实）"
    m = _CAUSAL_RX.match(sentence)
    if m:
        left = m.group(1).strip(" ，,")
        right = m.group(3).rstrip(_TRAILING_PUNCT).strip(" ，,")
        if left and right and _clean_operand(right):
            return f"{left}与{right}存在关联（因果尚未证实）。"

    m = _EN_CAUSAL_RX.match(sentence)
    if m:
        left = m.group(1).strip()
        right = m.group(3).strip(" .,")
        if left and right:
            return f"{left} {_ASSOC_EN.format(obj=' ' + right)}."

    # 3. Operands cannot be isolated (nested clauses, odd syntax). Assert
    #    juxtaposition instead: still weaker than causation, still no verb.
    if m := _CAUSAL_RX.match(sentence):
        left = m.group(1).strip(" ，,")
        right = m.group(3).rstrip(_TRAILING_PUNCT).strip(" ，,")
        if left and right:
            return f"{left}，而{right}（因果关系尚未证实）。"

    return f"据目前所见，{sentence}"


class Rewriter:
    def __init__(self, bus: EvidenceBus) -> None:
        self.bus = bus

    def apply(
        self,
        text: str,
        claims: list[Claim],
        warrants: list[Warrant],
        allow_rollback: bool = True,
    ) -> Revision:
        by_id = {w.claim_id: w for w in warrants}
        # span -> (action, claim) with precedence DELETE > REWRITE > ABSTAIN > HEDGE > CITE
        rank = {
            Action.DELETE: 5, Action.REWRITE: 4, Action.ABSTAIN: 3,
            Action.HEDGE: 2, Action.CITE: 1, Action.REQUEST_EVIDENCE: 3,
            Action.BLOCK: 6, Action.KEEP: 0,
        }
        edits: dict[tuple[int, int], tuple[Action, Claim, Warrant]] = {}
        for c in claims:
            w = by_id.get(c.id)
            if w is None or c.span is None or w.action is Action.KEEP:
                continue
            key = c.span
            prev = edits.get(key)
            if prev is None or rank[w.action] > rank[prev[0]]:
                edits[key] = (w.action, c, w)

        notes: list[str] = []
        applied: list[dict] = []
        out = text
        #: Citation labels are global to the revision and deduplicated per
        #: source. Per-claim numbering produced "[E1:a][E2:a]" and made every
        #: claim's first citation "E1", which is unreadable and unfalsifiable.
        cite_state: dict = {"n": 0, "src": {}}
        for (start, end), (action, claim, warrant) in sorted(edits.items(), key=lambda kv: -kv[0][0]):
            if start >= len(out):
                continue
            seg = out[start:end]
            if not seg.strip():
                continue
            if action in (Action.DELETE, Action.ABSTAIN, Action.REQUEST_EVIDENCE):
                # Swallow the delimiter that closed the removed sentence,
                # otherwise deletions leave stray "。" marks behind.
                cut_end = end
                while cut_end < len(out) and out[cut_end] in "。！？!?；;，, ":
                    cut_end += 1
                out = out[:start] + out[cut_end:]
                notes.append(f"[{'已删除' if action is Action.DELETE else '已略去无依据推断'}] {claim.short(50)}")
            elif action is Action.REWRITE:
                repl = self._rewrite_from_evidence(claim, warrant)
                if repl is None:
                    cut_end = end
                    while cut_end < len(out) and out[cut_end] in "。！？!?；;，, ":
                        cut_end += 1
                    out = out[:start] + out[cut_end:]
                    notes.append(f"[已删除与证据冲突且无法安全更正的主张] {claim.short(40)}")
                else:
                    # The original terminator is still in `out`, so do not
                    # append a second one.
                    if out[end : end + 1] in "。！？!?" and repl.endswith(("。", "！", "？")):
                        repl = repl[:-1]
                    out = out[:start] + repl + out[end:]
                    notes.append(f"[已按证据更正] {claim.short(40)}")
            elif action is Action.HEDGE:
                repl = hedge_sentence(seg)
                if out[end : end + 1] in "。！？!?" and repl.endswith(("。", "！", "？")):
                    repl = repl[:-1]
                out = out[:start] + repl + out[end:]
                notes.append(f"[已降级为关联表述] {claim.short(40)}")
            elif action is Action.CITE:
                out = out[:end] + self._cite(warrant, cite_state) + out[end:]
            applied.append(
                {"claim": claim.short(40), "action": action.value, "verdict": warrant.verdict.value}
            )

        rev = Revision(text=out, original=text, notes=notes, applied=applied)
        rev.licensed_before = sum(1 for w in warrants if w.verdict is Verdict.LICENSED)
        rev.licensed_after = self._retained_licensed(claims, warrants, out)

        if allow_rollback and rev.licensed_before and not information_preserved(rev):
            return Revision(
                text=text,
                original=text,
                notes=notes + ["[回滚] 修订会丢失已证实的结论，已保留原文并仅输出标注"],
                applied=applied,
                rolled_back=True,
                licensed_before=rev.licensed_before,
                licensed_after=rev.licensed_before,
            )
        return rev

    # -- internals ----------------------------------------------------------- #

    def _rewrite_from_evidence(self, claim: Claim, warrant: Warrant) -> str | None:
        """Replace a contradicted claim with the evidence that contradicts it.

        Returns ``None`` when the evidence is about something else: splicing in
        an unrelated sentence answers a question nobody asked, and it does so
        with a citation attached. Deleting is the honest outcome there.
        """
        for eid in warrant.evidence_ids:
            ev = self.bus.get(eid)
            if ev is None:
                continue
            if self._same_subject(claim, ev.text):
                return f"{ev.text}（来源：{ev.source}）"
            return None
        # A contradiction with nothing to cite back is not softened: softening
        # leaves the wrong statement standing. Delete it instead.
        return None

    @staticmethod
    def _same_subject(claim: Claim, evidence_text: str) -> bool:
        c_ents = {e.lower() for e in T.entities(claim.text)}
        e_ents = {e.lower() for e in T.entities(evidence_text)}
        if c_ents & e_ents:
            return True
        return T.key_containment(claim.text, evidence_text) >= 0.5

    def _cite(self, warrant: Warrant, state: dict) -> str:
        if not warrant.evidence_ids:
            return ""
        refs = []
        for eid in warrant.evidence_ids[:2]:
            ev = self.bus.get(eid)
            source = ev.source if ev else eid
            if source not in state["src"]:
                state["n"] += 1
                state["src"][source] = state["n"]
            label = f"[E{state['src'][source]}:{source}]"
            if label not in refs:
                refs.append(label)
        return "".join(refs)

    def _retained_licensed(
        self, claims: list[Claim], warrants: list[Warrant], after: str
    ) -> int:
        licensed = {w.claim_id for w in warrants if w.verdict is Verdict.LICENSED}
        kept = 0
        for c in claims:
            if c.id not in licensed:
                continue
            if T.key_containment(c.text, after) >= 0.6:
                kept += 1
        return kept


def information_preserved(rev: Revision, minimum: float = 0.95) -> bool:
    return rev.coverage >= minimum
