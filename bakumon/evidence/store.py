"""Evidence bus: everything the agent is allowed to treat as a reason.

One rule matters more than any other here: **model memory is not evidence**.
The bus only returns spans whose provenance is evidential, and each span carries
a credibility score that downstream probes can use.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

from bakumon.core import text as T
from bakumon.core.config import Thresholds
from bakumon.core.types import Evidence, Provenance, new_id


class BM25Index:
    """Small BM25 over an in-memory corpus. Good enough for tens of thousands of spans."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, list[str]] = {}
        self._df: Counter[str] = Counter()
        self._len: dict[str, int] = {}
        self._avg = 0.0

    def add(self, doc_id: str, text: str) -> None:
        toks = T.tokenize(text)
        self._docs[doc_id] = toks
        self._len[doc_id] = len(toks)
        for term in set(toks):
            self._df[term] += 1
        self._avg = sum(self._len.values()) / max(len(self._len), 1)

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self._docs:
            return []
        q = set(T.tokenize(query))
        n = len(self._docs)
        scored: list[tuple[str, float]] = []
        for doc_id, toks in self._docs.items():
            tf = Counter(toks)
            dl = self._len[doc_id] or 1
            s = 0.0
            for term in q:
                f = tf.get(term, 0)
                if not f:
                    continue
                df = self._df[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avg or 1))
                s += idf * (f * (self.k1 + 1)) / denom
            if s > 0:
                scored.append((doc_id, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class EvidenceBus:
    """Append-only evidence store with hybrid lexical retrieval."""

    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.th = thresholds or Thresholds()
        self._items: dict[str, Evidence] = {}
        self._order: list[str] = []
        self._index = BM25Index()
        self._calls = 0

    # -- write --------------------------------------------------------------- #

    def add(
        self,
        text: str,
        source: str,
        provenance: Provenance,
        credibility: float | None = None,
        meta: dict | None = None,
    ) -> Evidence:
        ev = Evidence(
            id=new_id("ev"),
            text=T.normalize(text),
            source=source,
            provenance=provenance,
            credibility=self._default_credibility(provenance) if credibility is None else credibility,
            meta=meta or {},
        )
        self._items[ev.id] = ev
        self._order.append(ev.id)
        if ev.is_evidential:
            self._index.add(ev.id, ev.text)
        return ev

    def add_text_block(
        self, text: str, source: str, provenance: Provenance, credibility: float | None = None
    ) -> list[Evidence]:
        """Split a block into sentences so each can be cited individually."""
        out: list[Evidence] = []
        self._calls += 1
        call = self._calls
        for sentence, _, _ in T.split_sentences(text):
            if len(sentence) < 2:
                continue
            out.append(
                self.add(sentence, source, provenance, credibility, meta={"call": call})
            )
        return out

    def supersede(self, evidence_id: str, new_text: str, reason: str = "") -> Evidence:
        old = self._items[evidence_id]
        new = self.add(
            new_text,
            source=old.source,
            provenance=old.provenance,
            credibility=old.credibility,
            meta={**old.meta, "supersedes": evidence_id, "reason": reason},
        )
        self._items[evidence_id] = replace(old, meta={**old.meta, "superseded_by": new.id})
        return new

    # -- read ---------------------------------------------------------------- #

    def get(self, evidence_id: str) -> Evidence | None:
        return self._items.get(evidence_id)

    def all(self, evidential_only: bool = True) -> list[Evidence]:
        items = [self._items[i] for i in self._order if self._items[i].is_current]
        return [e for e in items if e.is_evidential] if evidential_only else items

    def search(self, query: str, k: int = 5, min_credibility: float = 0.0) -> list[Evidence]:
        hits = self._index.search(query, k=max(k * 3, 9))
        out = [
            self._items[i]
            for i, _ in hits
            if self._items[i].credibility >= min_credibility and self._items[i].is_current
        ]
        return out[:k]

    def observation_count(self) -> int:
        """Number of independent tool observations.

        Counting sentences would let one tool call with five log lines satisfy a
        "five observations" threshold. A call is one observation regardless of
        how many lines it returned.
        """
        calls = {
            e.meta.get("call")
            for e in self.all()
            if e.provenance is Provenance.TOOL
        }
        return len(calls)

    def __len__(self) -> int:
        return len(self._items)

    # -- helpers ------------------------------------------------------------- #

    def _default_credibility(self, p: Provenance) -> float:
        return {
            Provenance.TOOL: self.th.credibility_tool,
            Provenance.USER: self.th.credibility_user,
            Provenance.RETRIEVAL: self.th.credibility_retrieval,
            Provenance.PRIOR_TURN: 0.75,
            Provenance.MENTION: 0.20,
            Provenance.MODEL_MEMORY: 0.10,
        }.get(p, 0.3)
