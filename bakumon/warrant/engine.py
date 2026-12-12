"""Warrant engine: run the probes, combine them, produce a ruling.

Combination logic is intentionally explicit and readable. It encodes the one
distinction the whole project rests on:

* ``unknown``    -- the evidence base is empty; we simply do not know.
* ``unlicensed`` -- the evidence base exists and is *silent* about this relation.
                    That silence is the diagnosis of a baseless association.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from bakumon.core.config import Thresholds
from bakumon.core.types import (
    Action,
    Assessment,
    Claim,
    ClaimKind,
    ProbeResult,
    Verdict,
    Warrant,
)
from bakumon.evidence.store import EvidenceBus
from bakumon.llm.base import LLMProvider
from bakumon.probes.base import Probe, ProbeContext
from bakumon.probes.causal import CausalProbe
from bakumon.probes.grounding import GroundingProbe
from bakumon.probes.ledger import LedgerProbe
from bakumon.probes.nli import NLIProbe
from bakumon.probes.sat import SATProbe
from bakumon.probes.stat import StatProbe
from bakumon.probes.wss import WSSProbe
from bakumon.rules.rlb import RelationLicenseBase
from bakumon.warrant.policy import Policy

PROBE_ORDER = ("grounding", "ledger", "nli", "causal", "stat", "sat", "wss")


@dataclass
class _Signals:
    grounding: ProbeResult
    ledger: ProbeResult
    nli: ProbeResult
    causal: ProbeResult
    stat: ProbeResult
    sat: ProbeResult
    wss: ProbeResult

    def failed(self, name: str) -> bool:
        return getattr(self, name).ok is False

    def passed(self, name: str) -> bool:
        return getattr(self, name).ok is True


class WarrantEngine:
    def __init__(
        self,
        rlb: RelationLicenseBase | None = None,
        provider: LLMProvider | None = None,
        thresholds: Thresholds | None = None,
        policy: Policy | None = None,
        probes: list[Probe] | None = None,
    ) -> None:
        self.th = thresholds or Thresholds()
        self.rlb = rlb or RelationLicenseBase.load()
        self.provider = provider
        self.policy = policy or Policy(self.th)
        self.probes: list[Probe] = probes or [
            GroundingProbe(),
            LedgerProbe(),
            NLIProbe(),
            CausalProbe(self.rlb),
            StatProbe(),
            SATProbe(),
            WSSProbe(),
        ]

    # -- public -------------------------------------------------------------- #

    def assess(
        self,
        claims: list[Claim],
        bus: EvidenceBus,
        observations: int = 0,
        ledger: object | None = None,
    ) -> Assessment:
        warrants = [self.assess_one(c, bus, observations, ledger) for c in claims]
        return Assessment(claims=claims, warrants=warrants)

    def assess_one(
        self,
        claim: Claim,
        bus: EvidenceBus,
        observations: int = 0,
        ledger: object | None = None,
    ) -> Warrant:
        t0 = time.perf_counter()
        ctx = ProbeContext(
            claim=claim,
            bus=bus,
            thresholds=self.th,
            provider=self.provider,
            observations=observations,
            ledger=ledger,
        )
        results: dict[str, ProbeResult] = {}
        for probe in self.probes:
            try:
                results[probe.name] = probe.run(ctx)
            except Exception as exc:  # a probe must never take the system down
                results[probe.name] = ProbeResult(
                    probe.name, None, 0.0, f"probe error: {type(exc).__name__}: {exc}"
                )

        def get(name: str) -> ProbeResult:
            return results.get(name) or ProbeResult(name, None, 0.0, "missing")

        sig = _Signals(
            grounding=get("grounding"),
            ledger=get("ledger"),
            nli=get("nli"),
            causal=get("causal"),
            stat=get("stat"),
            sat=get("sat"),
            wss=get("wss"),
        )
        verdict, reason = self._combine(claim, sig, bus)
        confidence = self._confidence(sig, verdict)
        degraded = any(r.ok is None for r in results.values())

        warrant = Warrant(
            claim_id=claim.id,
            verdict=verdict,
            action=Action.KEEP,
            reason=reason,
            probes=results,
            wss=sig.wss.score if sig.wss.ok is not None else None,
            confidence=confidence,
            degraded=degraded,
        )
        warrant.action = self.policy.decide(claim, warrant)
        warrant.evidence_ids = self._evidence_ids(sig)
        warrant.rule_id = sig.causal.data.get("rule_id")
        warrant.cost_ms = int((time.perf_counter() - t0) * 1000)
        return warrant

    # -- combination --------------------------------------------------------- #

    def _combine(self, claim: Claim, sig: _Signals, bus: EvidenceBus) -> tuple[Verdict, str]:
        n_ev = len(bus.all(evidential_only=True))

        # 1. Contradicts something already established -> self-inconsistency.
        if sig.ledger.ok is False:
            return Verdict.CONTRADICTED, sig.ledger.detail

        # 2. Fabricated entity: the claim names something that never appeared.
        if sig.grounding.ok is False and sig.grounding.score < self.th.grounding_fabricated:
            return Verdict.UNLICENSED, f"实体未在证据中出现（grounding={sig.grounding.score:.2f}）"

        # 3. A number that exists nowhere in the evidence is fabricated, the
        #    same way a missing entity is. It cannot be softened into a hedge:
        #    "据目前所见，错误码是 ERR_4031" still names a code that never existed.
        if sig.nli.data.get("fabricated_number"):
            nums = ", ".join(sig.nli.data["fabricated_number"][:3])
            return Verdict.UNLICENSED, f"数字未在证据中出现（{nums}）"

        # 4. Explicit contradiction wins.
        if sig.nli.data.get("contradicted"):
            return Verdict.CONTRADICTED, sig.nli.detail

        # 5. A known-baseless relation is denied regardless of retrieval.
        if sig.failed("causal") and sig.causal.data.get("status") == "forbidden":
            return Verdict.UNLICENSED, f"因果许可不成立：{sig.causal.detail}"

        # 6. Statistical validity is about how much was observed, not about
        #    whether retrieval found prose, so it runs before the empty-bus exit.
        if sig.failed("stat"):
            return Verdict.UNLICENSED, f"统计依据不足：{sig.stat.detail}"

        # 7. Nothing to check against. Two different situations, two different
        #    messages: an empty bus, versus a bus that has nothing to do with
        #    this claim. Calling the second one "empty" sends the debugging
        #    effort to the wrong place.
        if n_ev == 0:
            return Verdict.UNKNOWN, "证据库为空，无法裁定"
        if sig.nli.ok is None:
            return Verdict.UNKNOWN, "证据库中没有与这条断言相关的内容"

        # 8. Causal licence denied -> baseless causal association.
        if sig.failed("causal"):
            return Verdict.UNLICENSED, f"因果许可不成立：{sig.causal.detail}"

        # 9. Trigger came from a mention rather than from evidence.
        if sig.failed("sat"):
            return Verdict.UNLICENSED, f"触发片段错位：{sig.sat.detail}"

        # 10. Evidence entails it -> licensed (subject to causal/stat above).
        if sig.passed("nli"):
            note = ""
            if sig.wss.ok is False:
                note = "；注意：该断言对证据不敏感（可能来自记忆）"
            return Verdict.LICENSED, sig.nli.detail + note

        # 11. Grey zone: partially matches and demonstrably depends on the
        #     evidence -> promote. This is where WSS earns its keep.
        ent = float(sig.nli.data.get("entail", 0.0))
        # Only assertions can be entailed. A recommendation or an assumption is
        # not made true by evidence that overlaps it; licensing one on 50%
        # lexical overlap is a category error.
        assertable = claim.kind in (ClaimKind.FACT, ClaimKind.STATISTICAL, ClaimKind.CAUSAL)
        if assertable and ent >= 0.35 and sig.passed("wss"):
            return Verdict.LICENSED, f"部分蕴含（{ent:.2f}）且对证据敏感（{sig.wss.detail}）"

        # 12. Contradiction and entailment both present -> sources disagree.
        if (
            float(sig.nli.data.get("contradict", 0.0)) >= self.th.nli_contradict * 0.8
            and ent >= 0.30
        ):
            return Verdict.CONFLICTING, "证据之间互相矛盾"

        # 13. Evidence exists, is silent -> the baseless-association case.
        return Verdict.UNLICENSED, f"证据未支持该关系（entail={ent:.2f}）"

    # -- helpers ------------------------------------------------------------- #

    def _confidence(self, sig: _Signals, verdict: Verdict) -> float:
        ent = float(sig.nli.data.get("entail", 0.0))
        ground = float(sig.grounding.score)
        causal = 0.2 if sig.causal.ok is False else 1.0
        wss = 0.5 if sig.wss.ok is None else (1.0 if sig.wss.ok else 0.0)
        raw = 0.45 * ent + 0.20 * ground + 0.20 * causal + 0.15 * wss
        if verdict is Verdict.LICENSED:
            raw = max(raw, 0.60)
        elif verdict in (Verdict.UNLICENSED, Verdict.CONTRADICTED):
            raw = min(raw, 0.40)
        return round(min(max(raw, 0.0), 1.0), 3)

    def _evidence_ids(self, sig: _Signals) -> list[str]:
        ids: list[str] = []
        for key in ("best_id", "contradict_id"):
            v = sig.nli.data.get(key)
            if v and v not in ids:
                ids.append(v)
        # A ledger contradiction knows which evidence established the earlier
        # claim; cite that, otherwise the correction has nothing to stand on.
        for v in sig.ledger.data.get("evidence_ids", []) or []:
            if v and v not in ids:
                ids.append(v)
        return ids
