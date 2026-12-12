"""Tests for the WSS measurement harness itself.

The AUROC number is only worth reporting if the measuring device is correct, so
the metric and the dataset get their own tests. These check properties that hold
by definition (perfect separation -> 1.0, all ties -> 0.5, reversal -> 0.0)
rather than re-deriving whatever the current implementation happens to return.
"""

from __future__ import annotations

import unittest

from bakumon.eval.wss_auroc import DATASET, auroc, bootstrap_ci, build, run, run_engine


class TestAUROC(unittest.TestCase):
    def test_perfect_separation(self):
        self.assertEqual(auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)

    def test_perfect_reversal(self):
        self.assertEqual(auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)

    def test_all_ties_are_chance(self):
        self.assertEqual(auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]), 0.5)

    def test_partial_tie_gets_half_credit(self):
        self.assertEqual(auroc([0.5, 0.5], [0, 1]), 0.5)
        # One positive beats one negative and ties the other: (1 + 0.5) / 2.
        self.assertEqual(auroc([0.2, 0.5, 0.5], [0, 0, 1]), 0.75)

    def test_single_class_is_rejected(self):
        with self.assertRaises(ValueError):
            auroc([0.1, 0.2], [1, 1])

    def test_bootstrap_interval_brackets_the_estimate(self):
        scores = [0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9, 1.0]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        point = auroc(scores, labels)
        lo, hi = bootstrap_ci(scores, labels, n=300)
        self.assertLessEqual(lo, point + 1e-9)
        self.assertGreaterEqual(hi, point - 1e-9)


class TestDataset(unittest.TestCase):
    def test_both_classes_are_present_and_balanced(self):
        labels = [item.label for item in DATASET]
        self.assertEqual(sum(1 for x in labels if x == 1), sum(1 for x in labels if x == 0))

    def test_every_item_has_at_least_two_spans(self):
        # WSS needs a control span; a one-span item is unmeasurable by design.
        for item in DATASET:
            with self.subTest(claim=item.claim):
                self.assertGreaterEqual(len(item.evidence), 2)

    #: Items whose label claims a near-verbatim relationship with the evidence.
    #: Everything else is deliberately hard (paraphrase, multi-span synthesis),
    #: so a shared-term floor is all that can be asserted about them.
    #: frozenset, not set: it is class-level and shared, so it must be immutable.
    EASY = frozenset({"直接复述", "数字一致", "实体消歧"})

    def test_no_negative_is_a_verbatim_evidence_span(self):
        """Catches the copy-paste mistake that would silently flip a label."""
        for item in DATASET:
            if item.label != 0:
                continue
            with self.subTest(claim=item.claim):
                for span in item.evidence:
                    self.assertNotEqual(item.claim.strip(), span.strip())

    def test_no_claim_is_duplicated_across_labels(self):
        claims = [item.claim for item in DATASET]
        self.assertEqual(len(claims), len(set(claims)), "同一主张出现了两次，标签会互相矛盾")

    def test_verbatim_positives_really_are_verbatim(self):
        from bakumon.core import text as T

        for item in DATASET:
            if item.label != 1 or item.kind not in self.EASY:
                continue
            with self.subTest(claim=item.claim):
                best = max(T.key_containment(item.claim, e) for e in item.evidence)
                self.assertGreater(best, 0.5, "标为直接复述，但证据与主张重叠不足")


class TestHarness(unittest.TestCase):
    def test_lexical_run_produces_a_bounded_auroc(self):
        result = run(build("lexical", None, None, None))
        self.assertEqual(result["items"], len(DATASET))
        self.assertEqual(result["scored"], len(DATASET))
        self.assertGreaterEqual(result["auroc"], 0.0)
        self.assertLessEqual(result["auroc"], 1.0)

    def test_near_miss_split_is_reported(self):
        result = run(build("refserver", None, None, None))
        self.assertIsNotNone(result["auroc_vs_free_floating"])
        self.assertIsNotNone(result["auroc_vs_near_miss"])
        for key in ("auroc_vs_free_floating", "auroc_vs_near_miss"):
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)

    def test_engine_measurement_is_consistent_with_the_verdicts(self):
        eng = run_engine(build("lexical", None, None, None))
        self.assertEqual(eng["supported_total"] + eng["unsupported_total"], len(DATASET))
        self.assertEqual(
            eng["supported_licensed"] + len(eng["missed"]), eng["supported_total"]
        )


if __name__ == "__main__":
    unittest.main()
