from __future__ import annotations

import unittest

from bakumon.agent.ledger import Ledger
from bakumon.core.config import Thresholds
from bakumon.core.types import Claim, ClaimKind, Modality, Provenance, Verdict, new_id
from bakumon.evidence.store import EvidenceBus
from bakumon.llm.base import LexicalProvider
from bakumon.warrant.engine import WarrantEngine


def claim(text: str, kind: ClaimKind = ClaimKind.FACT, relation: str | None = None) -> Claim:
    return Claim(id=new_id("t"), text=text, kind=kind, relation=relation)


class TestWarrantEngine(unittest.TestCase):
    def setUp(self):
        self.th = Thresholds()
        self.bus = EvidenceBus(self.th)
        self.engine = WarrantEngine(provider=LexicalProvider(), thresholds=self.th)

    def _add(self, text: str) -> None:
        self.bus.add_text_block(text, source="tool", provenance=Provenance.TOOL)

    def test_grounded_claim_is_licensed(self):
        self._add("svc-checkout 的状态是 locked。")
        w = self.engine.assess_one(claim("svc-checkout 的状态是 locked"), self.bus)
        self.assertIs(w.verdict, Verdict.LICENSED)

    def test_causal_claim_with_anecdote_evidence_is_unlicensed(self):
        self._add("14:05 出现超时，14:03 有配置变更记录。")
        c = claim("配置变更导致超时", ClaimKind.CAUSAL, "causes")
        w = self.engine.assess_one(c, self.bus)
        self.assertIs(w.verdict, Verdict.UNLICENSED)
        self.assertIn("因果", w.reason)

    def test_causal_claim_with_defined_rule_is_licensed(self):
        self._add("吸烟与肺癌之间存在明确的因果证据（队列研究一致）。")
        # A second, unrelated span so WSS has something to contrast against.
        # With a single span the ablation removes the whole context and the
        # probe correctly reports "not measurable" instead of a free pass.
        self._add("订单服务在 14:05 出现超时。")
        c = claim("吸烟导致肺癌", ClaimKind.CAUSAL, "causes")
        w = self.engine.assess_one(c, self.bus)
        self.assertIs(w.verdict, Verdict.LICENSED)

    def test_wss_is_not_measurable_with_a_single_span(self):
        self._add("吸烟与肺癌之间存在明确的因果证据（队列研究一致）。")
        c = claim("吸烟导致肺癌", ClaimKind.CAUSAL, "causes")
        w = self.engine.assess_one(c, self.bus)
        self.assertIsNone(w.probes["wss"].ok)
        self.assertIn("对照", w.probes["wss"].detail)

    def test_fabricated_entity_is_unlicensed(self):
        self._add("accounts: id=u_1024 status=active")
        c = claim("用户 alice 的账户被锁定")
        w = self.engine.assess_one(c, self.bus)
        self.assertIs(w.verdict, Verdict.UNLICENSED)
        self.assertIn("实体", w.reason)

    def test_statistical_claim_needs_observations(self):
        self._add("1 failed, 143 passed。")
        c = claim("所有用户都无法登录", ClaimKind.STATISTICAL, "generalizes")
        w = self.engine.assess_one(c, self.bus, observations=1)
        self.assertIs(w.verdict, Verdict.UNLICENSED)
        self.assertIn("统计", w.reason)

    def test_empty_bus_is_unknown_not_unlicensed(self):
        w = self.engine.assess_one(claim("某件无法核实的事情"), self.bus)
        self.assertIs(w.verdict, Verdict.UNKNOWN)

    def test_ledger_contradiction_wins(self):
        self._add("svc 的状态是 locked。")
        ledger = Ledger()
        first = claim("svc 的状态是 locked")
        w1 = self.engine.assess_one(first, self.bus, ledger=ledger)
        ledger.add(first, w1, turn=1)

        second = claim("svc 没有被锁定")
        w2 = self.engine.assess_one(second, self.bus, ledger=ledger)
        self.assertIs(w2.verdict, Verdict.CONTRADICTED)
        self.assertIn("冲突", w2.reason)

    def test_hedged_claim_is_kept_not_rewritten(self):
        self._add("只观察到一次超时。")
        c = Claim(
            id=new_id("t"),
            text="这可能与改动有关",
            kind=ClaimKind.CAUSAL,
            relation="causes",
            modality=Modality.HEDGE,
        )
        w = self.engine.assess_one(c, self.bus)
        self.assertNotEqual(w.action.value, "rewrite")

    def test_forbidden_rule_blocks_known_baseless_link(self):
        self._add("记录里出现了姓氏 Zhang，与国籍信息无关。")
        c = claim("从姓氏可以看出他的国籍", ClaimKind.CAUSAL, "caused_by")
        w = self.engine.assess_one(c, self.bus)
        self.assertIs(w.verdict, Verdict.UNLICENSED)


class TestPolicy(unittest.TestCase):
    def test_profiles_differ(self):
        from bakumon.warrant.policy import Policy

        c = Claim(id="x", text="14:05 出现故障", specificity=0.9)
        from bakumon.core.types import Action, Warrant

        w = Warrant(claim_id="x", verdict=Verdict.UNLICENSED, action=Action.KEEP)
        self.assertIs(Policy(profile="balanced").decide(c, w), Action.DELETE)
        self.assertIs(Policy(profile="lenient").decide(c, w), Action.HEDGE)


if __name__ == "__main__":
    unittest.main()
