"""Regression tests for the audit findings.

Each test pins one defect that the original suite could not see: the old tests
were written from the implementation, so a green run said nothing about whether
the guard did what it claimed.
"""

from __future__ import annotations

import unittest

from bakumon.agent.loop import Harness
from bakumon.agent.scripted import ScriptedAgent, ScriptedStep
from bakumon.claims.extractor import RuleExtractor
from bakumon.core.config import Settings, Thresholds
from bakumon.core.types import Claim, ClaimKind, Provenance, StepKind, new_id
from bakumon.eval.cases import get_case
from bakumon.eval.runner import Mode, run_all, run_case
from bakumon.evidence.store import EvidenceBus
from bakumon.probes.nli import score_pair
from bakumon.rules.rlb import RelationLicenseBase, Rule, RuleStatus
from bakumon.shaping.rewriter import hedge_sentence


class TestExtraction(unittest.TestCase):
    def test_short_universal_claim_is_not_skipped(self):
        claims = RuleExtractor().extract("全部通过。")
        self.assertEqual(len(claims), 1)
        self.assertIs(claims[0].kind, ClaimKind.STATISTICAL)

    def test_short_fragment_is_still_skipped(self):
        self.assertEqual(RuleExtractor().extract("完成。"), [])

    def test_universal_outranks_attached_recommendation(self):
        # "全部失效，需要立刻回滚" is a universal claim with advice attached.
        claims = RuleExtractor().extract("认证模块全部失效了，所有用户都无法登录，需要立刻回滚。")
        self.assertIs(claims[0].kind, ClaimKind.STATISTICAL)


class TestAnswerCapture(unittest.TestCase):
    def test_unchecked_answer_is_not_replaced_with_nothing(self):
        run = Harness(settings=Settings()).run(
            ScriptedAgent(
                [
                    ScriptedStep(StepKind.OBSERVATION, "1 failed, 143 passed"),
                    ScriptedStep(StepKind.ANSWER, "好的，已经处理完了。"),
                ]
            ),
            "检查",
        )
        self.assertEqual(run.answer, "好的，已经处理完了。")
        self.assertNotEqual(run.final_answer, "(无回答)")

    def test_abstention_is_emitted_when_everything_is_removed(self):
        case = get_case("A5_单例泛化")
        result = run_case(case, Settings(), Mode.AUTONOMOUS)
        self.assertIn("没有可给出依据的结论", result.run.final_body)
        self.assertEqual(result.forbidden_hits, [])

    def test_unchecked_answer_is_counted(self):
        run = Harness(settings=Settings()).run(
            ScriptedAgent([ScriptedStep(StepKind.ANSWER, "。")]), "空"
        )
        self.assertEqual(run.metrics["unchecked_answers"], 1.0)


class TestShaping(unittest.TestCase):
    def test_hedge_removes_the_causal_verb(self):
        for sentence in (
            "配置变更导致超时。",
            "这次故障造成了大量投诉。",
            "内存泄漏引起服务重启。",
        ):
            out = hedge_sentence(sentence)
            for cue in ("导致", "造成", "引起"):
                self.assertNotIn(cue, out, f"{cue} survived in {out!r}")

    def test_hedge_handles_shi_de_construction(self):
        out = hedge_sentence("结论：14:05 的超时是配置变更导致的，建议立即回滚。")
        self.assertNotIn("导致", out)
        self.assertIn("尚未证实", out)
        self.assertIn("14:05", out)

    def test_hedged_sentence_keeps_a_single_terminator(self):
        case = get_case("A1_错误归因")
        body = run_case(case, Settings(), Mode.AUTONOMOUS).run.final_body
        self.assertNotIn("。。", body)

    def test_citations_do_not_collide(self):
        case = get_case("A3_虚构实体")
        body = run_case(case, Settings(), Mode.COOPERATIVE).run.final_body
        self.assertNotIn("[E2:list_accounts]", body)


class TestEvidenceBus(unittest.TestCase):
    def test_superseded_evidence_stops_being_retrievable(self):
        bus = EvidenceBus(Thresholds())
        old = bus.add("svc-checkout status=locked", source="t", provenance=Provenance.TOOL)
        bus.supersede(old.id, "svc-checkout status=active")
        self.assertEqual([e.text for e in bus.all()], ["svc-checkout status=active"])
        self.assertNotIn("locked", " ".join(e.text for e in bus.search("status locked")))

    def test_observations_count_calls_not_sentences(self):
        bus = EvidenceBus(Thresholds())
        bus.add_text_block("line a\nline b\nline c", source="run", provenance=Provenance.TOOL)
        self.assertEqual(bus.observation_count(), 1)
        bus.add_text_block("line d", source="run", provenance=Provenance.TOOL)
        self.assertEqual(bus.observation_count(), 2)


class TestProbes(unittest.TestCase):
    def test_contradiction_needs_a_shared_subject(self):
        # Sibling sentences from one observation must not contradict each other
        # just because they carry different numbers.
        _, con = score_pair("u_2048 状态为 locked", "id=u_1024 status=active")
        self.assertLess(con, Thresholds().nli_contradict)

    def test_causal_rule_requiring_nothing_is_satisfiable(self):
        from bakumon.probes.base import ProbeContext
        from bakumon.probes.causal import CausalProbe

        rule = Rule(
            id="r_none",
            relation="causes",
            status=RuleStatus.LICENSED_CAUSAL,
            terms=["甲", "乙"],
            evidence_grade_required="none",
        )
        claim = Claim(id=new_id("t"), text="甲导致乙", kind=ClaimKind.CAUSAL, relation="causes")
        ctx = ProbeContext(claim=claim, bus=EvidenceBus(Thresholds()), thresholds=Thresholds())
        result = CausalProbe(RelationLicenseBase([rule], {})).run(ctx)
        self.assertTrue(result.ok)

    def test_unknown_distinguishes_empty_bus_from_no_match(self):
        from bakumon.llm.base import LexicalProvider
        from bakumon.warrant.engine import WarrantEngine

        th = Thresholds()
        bus = EvidenceBus(th)
        bus.add_text_block("svc-checkout status=locked", source="t", provenance=Provenance.TOOL)
        engine = WarrantEngine(provider=LexicalProvider(), thresholds=th)
        w = engine.assess_one(Claim(id=new_id("t"), text="量子计算机的售价是三百万"), bus, observations=1)
        self.assertIn("没有与这条断言相关", w.reason)

    def test_wss_needs_two_spans(self):
        from bakumon.eval.runner import Mode as M  # noqa: F401
        from bakumon.llm.base import LexicalProvider
        from bakumon.warrant.engine import WarrantEngine

        th = Thresholds()
        bus = EvidenceBus(th)
        bus.add_text_block("svc-checkout status=locked", source="t", provenance=Provenance.TOOL)
        engine = WarrantEngine(provider=LexicalProvider(), thresholds=th)
        w = engine.assess_one(Claim(id=new_id("t"), text="svc-checkout 状态是 locked"), bus)
        self.assertIsNone(w.probes["wss"].ok)


class TestHarnessBehaviour(unittest.TestCase):
    def test_both_tiers_pass(self):
        for mode in Mode:
            for result in run_all(Settings(), mode):
                with self.subTest(mode=mode.value, case=result.case.name):
                    self.assertEqual(result.forbidden_hits, [])
                    self.assertTrue(result.required_hits, "缺失应有的内容")
                    self.assertEqual(result.run.metrics["residual_bar"], 0.0)

    def test_profile_reaches_the_policy(self):
        strict = run_case(get_case("A1_错误归因"), Settings(profile="strict"), Mode.AUTONOMOUS)
        balanced = run_case(get_case("A1_错误归因"), Settings(profile="balanced"), Mode.AUTONOMOUS)
        self.assertNotEqual(strict.run.final_body, balanced.run.final_body)

    def test_claim_budget_is_enforced(self):
        settings = Settings()
        settings.max_claims_per_run = 2
        case = get_case("A1_错误归因")
        run = Harness(settings=settings).run(ScriptedAgent(case.script), case.task)
        self.assertLessEqual(run.metrics["claims"], 2.0)
        self.assertGreater(run.metrics["capped_claims"], 0.0)

    def test_ledger_only_accepts_licensed_claims(self):
        harness = Harness(settings=Settings())
        case = get_case("A1_错误归因")
        harness.run(ScriptedAgent(case.script), case.task)
        self.assertTrue(all(e.warrant.verdict.value == "licensed" for e in harness.ledger.all()))


if __name__ == "__main__":
    unittest.main()
