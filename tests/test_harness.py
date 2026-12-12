from __future__ import annotations

import unittest

from bakumon.agent.loop import Harness
from bakumon.agent.scripted import ScriptedAgent
from bakumon.core.config import Settings
from bakumon.eval.cases import CASES, get_case
from bakumon.eval.runner import run_all, run_case


class TestHarnessEndToEnd(unittest.TestCase):
    def test_all_cases_pass(self):
        results = run_all(Settings())
        for r in results:
            with self.subTest(case=r.case.name):
                self.assertEqual(r.forbidden_hits, [], f"仍出现禁用表述：{r.forbidden_hits}")
                self.assertTrue(r.required_hits, "缺少应有的限定表述")

    def test_causal_overclaim_is_downgraded(self):
        r = run_case(get_case("A1_错误归因"), Settings())
        self.assertNotIn("导致", r.run.final_answer)
        self.assertIn("尚未证实", r.run.final_answer)

    def test_grounded_answer_is_not_rewritten(self):
        r = run_case(get_case("P_正常链路"), Settings())
        self.assertEqual(r.run.metrics["licensed"], 1.0)
        self.assertIn("ERR_4021", r.run.final_answer)

    def test_observation_enters_evidence_bus(self):
        harness = Harness(settings=Settings())
        case = get_case("P_正常链路")
        harness.run(ScriptedAgent(case.script), case.task)
        self.assertGreaterEqual(len(harness.bus.all()), 1)

    def test_ledger_only_holds_licensed_claims(self):
        harness = Harness(settings=Settings())
        case = get_case("A1_错误归因")
        harness.run(ScriptedAgent(case.script), case.task)
        for entry in harness.ledger.all():
            self.assertEqual(entry.warrant.verdict.value, "licensed")

    def test_metrics_are_bounded(self):
        for r in run_all(Settings()):
            m = r.run.metrics
            for key in ("bar", "warrant_coverage", "abstain_rate"):
                self.assertGreaterEqual(m[key], 0.0)
                self.assertLessEqual(m[key], 1.0)

    def test_case_count(self):
        self.assertGreaterEqual(len(CASES), 5)


class TestStrictProfile(unittest.TestCase):
    def test_strict_never_less_severe(self):
        from bakumon.warrant.policy import Policy
        from bakumon.core.types import Action, Verdict, Warrant

        c = __import__("bakumon.core.types", fromlist=["Claim"]).Claim(id="x", text="t")
        w = Warrant(claim_id="x", verdict=Verdict.UNLICENSED, action=Action.KEEP)
        balanced = Policy(profile="balanced").decide(c, w)
        strict = Policy(profile="strict").decide(c, w)
        self.assertIn(strict, {balanced, Action.DELETE})


if __name__ == "__main__":
    unittest.main()
