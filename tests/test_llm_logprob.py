"""Conformance tests for the OpenAI-compatible logprob client.

These exist because the original implementation was written from memory: it
posted ``echo``/``max_tokens: 0`` to ``/chat/completions`` and never sent the text
it was scoring. Every assertion here is about the *protocol*, checked against a
server that implements it, so the class of bug cannot come back silently.
"""

from __future__ import annotations

import unittest

from bakumon.eval.refserver import ReferenceLM, ReferenceServer
from bakumon.llm.base import OpenAICompatProvider


class TestLogprobConformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = ReferenceLM()
        cls.server = ReferenceServer(cls.lm).__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.server.__exit__(None, None, None)

    def provider(self) -> OpenAICompatProvider:
        return OpenAICompatProvider(
            base_url=self.server.base_url, model="ref", api_key="test-key", offline=False
        )

    def test_prefix_subtraction_matches_the_chain_rule(self):
        p = self.provider()
        cases = [
            ("svc-checkout status locked maintenance window manual approval", "svc-checkout is locked"),
            ("accounts id status active locked user balance", "u_2048 is locked"),
            ("", "no context at all"),
            ("order-svc upstream timeout retry_timeout config reload", "a config change caused the timeout"),
        ]
        for ctx, text in cases:
            with self.subTest(text=text):
                self.assertAlmostEqual(p.logprob(text, ctx), self.lm.logprob_of(text, ctx), places=9)

    def test_request_uses_completions_with_echo_and_zero_tokens(self):
        p = self.provider()
        before = len(self.server.seen)
        p.logprob("hello", "context here")
        sent = self.server.seen[before:]
        self.assertEqual(len(sent), 2, "scoring should cost two calls: context and context+text")
        for payload in sent:
            self.assertIs(payload["echo"], True)
            self.assertEqual(payload["max_tokens"], 0)
            self.assertIn("logprobs", payload)
            self.assertNotIn("messages", payload, "chat-shaped payloads cannot echo prompt logprobs")
        self.assertEqual(
            {p["prompt"] for p in sent},
            {"context here", "context here\nhello"},
            "one call scores the context, the other scores context + text",
        )

    def test_empty_text_returns_none_without_calling_out(self):
        p = self.provider()
        before = len(self.server.seen)
        self.assertIsNone(p.logprob("", "ctx"))
        self.assertEqual(len(self.server.seen), before)

    def test_offline_provider_refuses_network(self):
        p = OpenAICompatProvider(base_url=self.server.base_url, api_key="k", offline=True)
        with self.assertRaises(RuntimeError):
            p.logprob("hello", "ctx")

    def test_server_rejects_chat_shaped_payload(self):
        """The exact shape the old code sent must be rejected, not silently scored."""
        import json as _json
        import urllib.error
        import urllib.request

        body = _json.dumps(
            {
                "model": "ref",
                "messages": [{"role": "user", "content": "hi"}],
                "echo": True,
                "max_tokens": 0,
                "logprobs": 1,
            }
        ).encode()
        req = urllib.request.Request(
            self.server.base_url + "/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()


class TestWSSAgainstReferenceServer(unittest.TestCase):
    def test_wss_measures_the_ablated_span(self):
        """A claim supported by one span must show a larger margin than by chance."""
        from bakumon.core.config import Thresholds
        from bakumon.core.types import Claim, Provenance, new_id
        from bakumon.evidence.store import EvidenceBus
        from bakumon.probes.base import ProbeContext
        from bakumon.probes.wss import WSSProbe

        lm = ReferenceLM()
        with ReferenceServer(lm) as server:
            provider = OpenAICompatProvider(
                base_url=server.base_url, model="ref", api_key="k", offline=False
            )
            bus = EvidenceBus(Thresholds())
            bus.add_text_block(
                "svc-checkout status locked maintenance window manual approval",
                source="get_service",
                provenance=Provenance.TOOL,
            )
            bus.add_text_block(
                "order-svc upstream timeout retry_timeout config reload",
                source="read_logs",
                provenance=Provenance.TOOL,
            )
            claim = Claim(id=new_id("t"), text="svc-checkout is locked")
            # Pretend NLI picked the supporting span.
            ctx = ProbeContext(claim=claim, bus=bus, thresholds=Thresholds(), provider=provider)
            ctx.scratch["nli"] = {"best_id": bus.all()[0].id}
            result = WSSProbe().run(ctx)

        self.assertIs(result.ok, True)
        self.assertGreater(result.data["delta_best"], result.data["delta_control"])


if __name__ == "__main__":
    unittest.main()
