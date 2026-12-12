"""Claim ledger: append-only memory of what the agent has already established.

Only *licensed* claims are written. That keeps the ledger free of hallucinated
premises, so a later contradiction against it is a real signal rather than
noise feeding on noise.
"""

from __future__ import annotations

from dataclasses import replace

from bakumon.core import text as T
from bakumon.core.types import Claim, LedgerEntry, Verdict, Warrant
from bakumon.probes.nli import score_pair


class Ledger:
    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    # -- write --------------------------------------------------------------- #

    def add(self, claim: Claim, warrant: Warrant, turn: int = 0) -> LedgerEntry | None:
        if warrant.verdict is not Verdict.LICENSED:
            return None
        entry = LedgerEntry(claim=claim, warrant=warrant, turn=turn)
        self._entries.append(entry)
        return entry

    def supersede(self, claim_id: str, by: str) -> None:
        for i, e in enumerate(self._entries):
            if e.claim.id == claim_id:
                self._entries[i] = replace(e, superseded_by=by)

    # -- read ---------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self._entries)

    def all(self, include_superseded: bool = False) -> list[LedgerEntry]:
        if include_superseded:
            return list(self._entries)
        return [e for e in self._entries if e.superseded_by is None]

    def conflicts(self, claim: Claim, threshold: float = 0.55) -> list[LedgerEntry]:
        out: list[LedgerEntry] = []
        for e in self.all():
            _, con = score_pair(claim.text, e.claim.text)
            if con >= threshold:
                out.append(e)
        return out

    def related(self, claim: Claim, threshold: float = 0.5) -> list[LedgerEntry]:
        out: list[LedgerEntry] = []
        for e in self.all():
            if T.key_containment(claim.text, e.claim.text) >= threshold:
                out.append(e)
        return out

    def as_dicts(self) -> list[dict]:
        return [e.to_dict() for e in self.all()]
