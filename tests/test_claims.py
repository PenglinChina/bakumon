from __future__ import annotations

import unittest

from bakumon.claims.extractor import RuleExtractor
from bakumon.core.types import ClaimKind, Modality


class TestExtractor(unittest.TestCase):
    def setUp(self):
        self.ex = RuleExtractor()

    def one(self, text):
        claims = self.ex.extract(text)
        self.assertTrue(claims, f"no claim extracted from {text!r}")
        return claims[0]

    def test_strong_causal(self):
        c = self.one("配置变更导致超时。")
        self.assertIs(c.kind, ClaimKind.CAUSAL)
        self.assertEqual(c.relation, "causes")

    def test_conclusion_connector_is_not_causal(self):
        # "所以需要回滚" is a recommendation, not "A caused B".
        c = self.one("所以需要立刻回滚配置。")
        self.assertIs(c.kind, ClaimKind.COMMITMENT)

    def test_recommendation_is_commitment(self):
        c = self.one("建议先对比变更前后的错误率。")
        self.assertIs(c.kind, ClaimKind.COMMITMENT)

    def test_generalisation_is_statistical(self):
        c = self.one("所有用户都无法登录。")
        self.assertIs(c.kind, ClaimKind.STATISTICAL)

    def test_hedge_modality(self):
        c = self.one("这可能与配置有关。")
        self.assertIs(c.modality, Modality.HEDGE)

    def test_negation_polarity(self):
        c = self.one("服务没有被锁定。")
        self.assertEqual(c.polarity, -1)

    def test_modal_inability_is_not_negation(self):
        # "不能继续发布" must not flip the polarity of the factual claim.
        c = self.one("状态是 locked，不能继续发布。")
        self.assertEqual(c.polarity, 1)

    def test_specificity(self):
        low = self.one("服务出现了问题。")
        high = self.one("14:05:02 返回错误码 ERR_4021。")
        self.assertGreater(high.specificity, low.specificity)


if __name__ == "__main__":
    unittest.main()
