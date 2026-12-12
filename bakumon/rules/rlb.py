"""Relation Licence Base (RLB).

The RLB answers one question: *is this kind of relation allowed to be asserted,
and under what evidence grade?*

It exists because OCR-type hallucination is mechanistic (Huang et al. 2025): a
low-rank shared structure will happily extrapolate `r1 -> r2` to relations that
have no causal warrant, and no amount of data cleaning removes the mechanism.
The only operational test is an explicit licence per relation type.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from bakumon.core.types import Claim

DATA = Path(__file__).parent / "data" / "seed_rules.json"


class RuleStatus(str, Enum):
    DEFINITIONAL = "definitional"          # true by definition; fact lookup is enough
    LICENSED_CAUSAL = "licensed_causal"    # causal claim allowed, at required grade
    CORRELATIONAL_ONLY = "correlational_only"  # may say "associated", may not say "causes"
    FORBIDDEN = "forbidden"                # known baseless association; block
    REQUIRES_EVIDENCE = "requires_evidence"  # no generic licence; look at the evidence


#: Evidence grade ladder, lowest first.
GRADES = ["none", "anecdote", "observational", "cohort", "experimental", "definitional"]


def grade_rank(name: str) -> int:
    try:
        return GRADES.index(name)
    except ValueError:
        return 0


@dataclass
class Rule:
    id: str
    relation: str
    status: RuleStatus
    terms: list[str] = field(default_factory=list)
    evidence_grade_required: str = "observational"
    note: str = ""
    source: str = "seed"

    def matches(self, claim: Claim) -> bool:
        if not self.terms:
            return False
        hay = " ".join(
            x for x in (claim.text, claim.subject or "", claim.object or "") if x
        ).lower()
        return all(t.lower() in hay for t in self.terms)

    @property
    def required_rank(self) -> int:
        return grade_rank(self.evidence_grade_required)


#: Surface markers that reveal the study design behind a piece of evidence.
DESIGN_MARKERS: list[tuple[str, int]] = [
    ("随机对照", 4), ("双盲", 4), ("randomized", 4), ("rct", 4), ("controlled trial", 4),
    ("对照试验", 3), ("队列", 3), ("纵向", 3), ("cohort", 3), ("longitudinal", 3),
    ("机制", 3), ("mechanism", 3),
    ("观察性", 2), ("横断面", 2), ("相关性研究", 2), ("observational", 2),
    ("cross-sectional", 2), ("survey", 2), ("调查", 2),
    ("个案", 1), ("anecdote", 1), ("case report", 1), ("我遇到", 1), ("据报道", 1),
]


def detect_evidence_grade(text: str) -> tuple[str, int]:
    """Best-effort study-design detection. Returns ``(grade_name, rank)``."""
    low = (text or "").lower()
    best = 1  # default: anecdote unless proven otherwise
    for marker, rank in DESIGN_MARKERS:
        if marker in low and rank > best:
            best = rank
    name = GRADES[best] if best < len(GRADES) else "observational"
    return name, best


class RelationLicenseBase:
    def __init__(self, rules: list[Rule], generic: list[Rule]) -> None:
        self._rules = rules
        self._generic = {r.relation: r for r in generic}

    @classmethod
    def load(cls, path: Path | None = None) -> "RelationLicenseBase":
        path = path or DATA
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        rules = [
            Rule(
                id=r["id"],
                relation=r.get("relation", "related_to"),
                status=RuleStatus(r["status"]),
                terms=list(r.get("terms", [])),
                evidence_grade_required=r.get("evidence_grade_required", "observational"),
                note=r.get("note", ""),
                source=r.get("source", "seed"),
            )
            for r in raw.get("rules", [])
        ]
        generic = [
            Rule(
                id=r["id"],
                relation=r["relation"],
                status=RuleStatus(r["status"]),
                evidence_grade_required=r.get("evidence_grade_required", "observational"),
                note=r.get("note", ""),
            )
            for r in raw.get("generic", [])
        ]
        return cls(rules, generic)

    # -- lookup -------------------------------------------------------------- #

    def lookup(self, claim: Claim) -> Rule | None:
        """Most specific matching rule, else the generic rule for the relation."""
        best: Rule | None = None
        best_key: tuple[int, int] = (0, 0)
        for rule in self._rules:
            if not rule.matches(claim):
                continue
            # Ranking is (relation matches, number of terms). Returning the
            # first relation match made the result depend on the order of the
            # JSON file rather than on specificity.
            key = (1 if claim.relation and rule.relation == claim.relation else 0, len(rule.terms))
            if key > best_key:
                best, best_key = rule, key
        if best is not None:
            return best
        rel = claim.relation or "related_to"
        return self._generic.get(rel) or self._generic.get("related_to")

    def all(self) -> list[Rule]:
        return list(self._rules)

    def by_id(self, rule_id: str) -> Rule | None:
        for r in self._rules:
            if r.id == rule_id:
                return r
        return self._generic.get(rule_id)
