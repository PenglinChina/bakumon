"""LLM provider abstraction.

Two things the warrant layer needs from a model:

* ``logprob(text, context)`` -- for the Warrant Sensitivity Score. When a
  provider cannot supply it the WSS probe degrades instead of failing.
* ``extract_claims(text)`` -- optional structured claim extraction.

Everything else (chat, tool use) belongs to the agent, not to this layer.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def complete(self, prompt: str, **kwargs: Any) -> str: ...

    def logprob(self, text: str, context: str) -> float | None: ...

    def extract_claims(self, text: str) -> list[dict[str, Any]] | None: ...


class LexicalProvider:
    """Offline, deterministic stand-in.

    It scores ``p(text | context)`` with lexical grounding. That is not a
    language model -- but it has the one property the WSS probe needs: the score
    drops when the evidence that grounds the text is removed. It lets the whole
    framework run and be tested with no network, no weights, no GPU.
    """

    name = "lexical"

    def complete(self, prompt: str, **kwargs: Any) -> str:
        # The scripted agent supplies its own text; this is only a fallback.
        return ""

    def logprob(self, text: str, context: str) -> float | None:
        from bakumon.core import text as T

        if not text:
            return None
        cover = T.key_containment(text, context)
        jac = len(T.key_terms(text) & T.key_terms(context)) / max(
            len(T.key_terms(text) | T.key_terms(context)), 1
        )
        s = 0.7 * cover + 0.3 * jac
        return math.log(1e-3 + s)

    def extract_claims(self, text: str) -> list[dict[str, Any]] | None:
        return None  # force the rule extractor


class OpenAICompatProvider:
    """Minimal OpenAI-compatible client. Disabled unless ``offline=False``."""

    name = "openai"

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        offline: bool = True,
    ) -> None:
        import os

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.offline = offline

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        import json
        import urllib.request

        if self.offline:
            raise RuntimeError("provider is offline; set BAKUMON_OFFLINE=0 to enable network")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))

    def complete(self, prompt: str, **kwargs: Any) -> str:
        data = self._post(
            "/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": kwargs.get("temperature", 0.0),
            },
        )
        return data["choices"][0]["message"]["content"]

    def _score_prompt(self, prompt: str) -> float | None:
        """Total logprob of ``prompt`` under the model.

        Uses the legacy ``/v1/completions`` endpoint, which is the only one that
        echoes prompt token logprobs (``echo`` + ``max_tokens: 0``). The chat
        endpoint cannot return logprobs for text the caller supplies, which is
        what scoring a claim requires.
        """
        data = self._post(
            "/completions",
            {
                "model": self.model,
                "prompt": prompt,
                "echo": True,
                "max_tokens": 0,
                "logprobs": 0,
                "temperature": 0.0,
            },
        )
        try:
            vals = data["choices"][0]["logprobs"]["token_logprobs"]
        except (KeyError, IndexError, TypeError):
            return None
        nums = [v for v in vals if isinstance(v, (int, float))]
        return float(sum(nums)) if nums else None

    def logprob(self, text: str, context: str) -> float | None:
        """``log p(text | context)``, obtained by differencing two prompt scores.

        ``log p(ctx + text) - log p(ctx)`` is exact while ``ctx`` tokenises to
        the same prefix in both calls, which it does because it is literally the
        same string. Costs two requests per score, so a full WSS measurement is
        four or six; that is still far below a generation-based baseline.

        Not exercised against a live endpoint in this repo -- the offline
        provider is what the tests and the demo use.
        """
        if not text:
            return None
        prompt = context + "\n" + text if context else text
        full = self._score_prompt(prompt)
        if full is None:
            return None
        base = self._score_prompt(context) if context else 0.0
        if base is None:
            return None
        return full - base

    def extract_claims(self, text: str) -> list[dict[str, Any]] | None:
        prompt = (
            "把下面这段文本拆成最小可核查的断言，只输出 JSON 数组，"
            '每项 {"text","kind","subject","relation","object","polarity"}。'
            "kind 取 fact/causal/statistical/assumption/commitment 之一。\n\n" + text
        )
        import json

        try:
            raw = self.complete(prompt).strip()
            start, end = raw.find("["), raw.rfind("]")
            if start < 0 or end < 0:
                return None
            data = json.loads(raw[start : end + 1])
            return _validate_claims(data)
        except Exception:
            return None


_CLAIM_KINDS = {"fact", "causal", "statistical", "assumption", "commitment", "instruction"}


def _validate_claims(data: Any) -> list[dict[str, Any]] | None:
    """Drop malformed entries instead of letting them KeyError downstream."""
    if not isinstance(data, list):
        return None
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in _CLAIM_KINDS:
            kind = "fact"
        out.append(
            {
                "text": text.strip(),
                "kind": kind,
                "relation": item.get("relation") if isinstance(item.get("relation"), str) else None,
                "subject": item.get("subject") if isinstance(item.get("subject"), str) else None,
                "object": item.get("object") if isinstance(item.get("object"), str) else None,
                "polarity": item.get("polarity") if item.get("polarity") in (-1, 1) else 1,
            }
        )
    return out or None


def build_provider(kind: str = "lexical", offline: bool = True, **kwargs: Any) -> LLMProvider:
    if kind == "openai":
        return OpenAICompatProvider(offline=offline, **kwargs)
    return LexicalProvider()
