"""A spec-conformant OpenAI ``/v1/completions`` reference server.

Why this exists
---------------
``OpenAICompatProvider.logprob`` had three defects that no amount of reading
could settle: it posted chat-shaped parameters to a completion-shaped problem,
it never sent the text it was scoring, and nobody had ever seen it talk to a
server. This module is a real HTTP server that implements the slice of the
spec the client depends on (``echo`` + ``max_tokens: 0`` + ``logprobs``), so the
client can be tested against the protocol instead of against our memory of it.

It also doubles as a *reference model*: ``log p(text | context)`` computed by the
server directly must equal what the client recovers via prefix subtraction,
``score(ctx + text) - score(ctx)``. That equality is the whole correctness
argument for the WSS measurement, and it is checked numerically in the tests.

The model behind it is deliberately trivial (a context-smoothed unigram LM over a
small corpus). It is a *reference implementation*, not a language model: numbers
computed through it validate the plumbing, not the hypothesis.
"""

from __future__ import annotations

import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN_RX = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

CORPUS = """
svc-checkout status locked active maintenance window manual approval required
order-svc upstream timeout retry_timeout config reload warning error log
accounts id status active locked user balance invoice payment refund
pytest failed passed tests test_auth test_expired_token module auth suite
ticket-svc error code returned request response latency p99 p95 seconds
database connection pool exhausted replica lag primary failover restart
deployment release rollback approval pipeline stage build artifact
""".split()

#: Smoothing mass and vocabulary size. ``V`` is deliberately larger than the
#: observed vocabulary so unseen tokens get a finite probability.
_K = 0.5
_V = 2048


def tokenize(text: str) -> list[str]:
    return TOKEN_RX.findall(text or "")


class ReferenceLM:
    """Unigram LM smoothed with the tokens of the supplied context."""

    def __init__(self, corpus: list[str] | None = None) -> None:
        self.corpus = corpus if corpus is not None else CORPUS
        self._counts: dict[str, int] = {}
        for tok in self.corpus:
            self._counts[tok.lower()] = self._counts.get(tok.lower(), 0) + 1
        self._total = sum(self._counts.values())

    def token_logprob(self, tok: str, ctx_counts: dict[str, int], ctx_len: int) -> float:
        key = tok.lower()
        num = ctx_counts.get(key, 0) + self._counts.get(key, 0) + _K
        den = ctx_len + self._total + _K * _V
        return math.log(num / den)

    def prompt_logprobs(self, prompt: str) -> tuple[list[str], list[float]]:
        ctx_counts: dict[str, int] = {}
        ctx_len = 0
        toks = tokenize(prompt)
        lps: list[float] = []
        for tok in toks:
            lps.append(self.token_logprob(tok, ctx_counts, ctx_len))
            ctx_counts[tok.lower()] = ctx_counts.get(tok.lower(), 0) + 1
            ctx_len += 1
        return toks, lps

    def logprob_of(self, text: str, context: str) -> float:
        """``log p(text | context)`` by the chain rule, in one pass.

        Computed independently of the client's two-call subtraction trick: the
        context is tokenised, the continuation's tokens are scored against the
        running prefix, and only the continuation is summed. If the client is
        right, its ``score(ctx + text) - score(ctx)`` must equal this exactly.
        """
        prompt = context + "\n" + text if context else text
        tokens, lps = self.prompt_logprobs(prompt)
        if not context:
            return sum(lps)
        n_ctx = len(tokenize(context))
        return sum(lps[n_ctx:])


class _Handler(BaseHTTPRequestHandler):
    model: ReferenceLM
    #: Annotation only -- the concrete list lives on the per-server subclass, so
    #: two servers in one process cannot share a request log. A class-level
    #: `= []` here would be shared by every instance.
    seen: list[dict]

    def log_message(self, *args):  # keep the test output clean
        return

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/v1/completions", "/completions"):
            self._send(404, {"error": {"message": f"no such path: {self.path}"}})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": {"message": "invalid json"}})
            return
        type(self).seen.append(payload)

        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            self._send(400, {"error": {"message": "prompt must be a string"}})
            return
        if payload.get("echo") is not True:
            # Scoring an input string requires the prompt's own logprobs.
            self._send(400, {"error": {"message": "this endpoint requires echo=true"}})
            return
        if payload.get("max_tokens") not in (0, None):
            self._send(400, {"error": {"message": "max_tokens must be 0 for pure scoring"}})
            return
        if "logprobs" not in payload:
            self._send(400, {"error": {"message": "logprobs is required"}})
            return

        toks, lps = self.model.prompt_logprobs(prompt)
        self._send(
            200,
            {
                "id": "cmpl-ref",
                "object": "text_completion",
                "model": payload.get("model", "reference-lm"),
                "choices": [
                    {
                        "index": 0,
                        "text": prompt if payload.get("echo") else "",
                        "finish_reason": "length",
                        "logprobs": {"tokens": toks, "token_logprobs": lps, "top_logprobs": None},
                    }
                ],
                "usage": {"prompt_tokens": len(toks), "completion_tokens": 0, "total_tokens": len(toks)},
            },
        )


class ReferenceServer:
    """Context manager running :class:`ReferenceLM` behind the completions API."""

    def __init__(self, model: ReferenceLM | None = None) -> None:
        self.model = model or ReferenceLM()
        handler = type("_BoundHandler", (_Handler,), {"model": self.model, "seen": []})
        self._handler = handler
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    @property
    def seen(self) -> list[dict]:
        """Payloads received so far, so tests can assert on the client's shape."""
        return self._handler.seen

    def __enter__(self) -> "ReferenceServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
