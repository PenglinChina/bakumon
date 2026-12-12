from __future__ import annotations

import unittest

from bakumon.core import text as T


class TestText(unittest.TestCase):
    def test_split_sentences_preserves_offsets(self):
        text = "第一句。第二句！第三句"
        spans = T.split_sentences(text)
        self.assertEqual(len(spans), 3)
        for seg, start, end in spans:
            self.assertEqual(text[start:end], seg)

    def test_glossary_bridges_languages(self):
        zh = T.terms_for_match("配置变更导致超时")
        en = T.terms_for_match("config reload caused a timeout")
        self.assertTrue(zh & en, f"no overlap: {zh} vs {en}")
        self.assertIn("timeout", zh)

    def test_key_terms_prefers_bigrams(self):
        terms = T.key_terms("配置变更")
        self.assertIn("配置", terms)
        self.assertIn("置变", terms)

    def test_containment_detects_partial_support(self):
        self.assertGreater(T.key_containment("状态是 locked", "status=locked"), 0.4)
        self.assertLess(T.key_containment("状态是 locked", "完全无关的一句话"), 0.2)

    def test_entities(self):
        ents = T.entities("用户 alice 的账户 u_2048 状态为 locked")
        self.assertIn("u_2048", ents)


if __name__ == "__main__":
    unittest.main()
