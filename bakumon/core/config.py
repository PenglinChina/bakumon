"""Runtime configuration: thresholds, policy profile, provider wiring."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Thresholds:
    """Knobs that trade recall against over-refusal.

    Defaults are deliberately *cautious*. Tighten ``nli_entail`` if the guard is
    blocking too much; loosen ``grounding_min`` if it is letting too much through.
    """

    #: NLI score above which a claim counts as entailed by an evidence span.
    nli_entail: float = 0.55
    #: NLI score above which a span counts as contradicting the claim.
    nli_contradict: float = 0.55
    #: Minimum lexical grounding of a claim's entities in the evidence bus.
    grounding_min: float = 0.60
    #: Below this the claim is treated as naming something that never existed
    #: (fabricated entity) rather than merely being unsupported. Deliberately
    #: lower than ``grounding_min``: partial grounding is suspicious, total
    #: absence is decisive.
    grounding_fabricated: float = 0.34
    #: Below this WSS the claim is treated as evidence-insensitive.
    wss_min: float = 0.02
    #: A statistical/general claim needs at least this many observations.
    stat_min_observations: int = 3
    #: Above this specificity a wrong claim is treated as high-risk.
    specificity_high: float = 0.55
    #: Credibility of a tool observation used as evidence.
    credibility_tool: float = 0.90
    #: Credibility of user-supplied text.
    credibility_user: float = 0.70
    #: Credibility of retrieved documents (docs are not automatically true).
    credibility_retrieval: float = 0.60


@dataclass
class Settings:
    thresholds: Thresholds = field(default_factory=Thresholds)

    #: "strict" | "balanced" | "lenient" -- see warrant/policy.py
    profile: str = "balanced"

    #: Stop the loop (and abstain) after this many steps.
    max_steps: int = 24

    #: Hard cap on warranting calls per run; keeps cost predictable.
    max_claims_per_run: int = 200

    #: Provider id: "lexical" (offline, deterministic) or "openai".
    provider: str = "lexical"

    #: When True, put the intervention feedback into the agent's next prompt.
    feed_feedback: bool = True

    #: Offline mode forbids network calls entirely.
    offline: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.provider = os.environ.get("BAKUMON_PROVIDER", s.provider)
        s.profile = os.environ.get("BAKUMON_PROFILE", s.profile)
        s.offline = os.environ.get("BAKUMON_OFFLINE", "1") not in ("0", "false", "False")
        if v := os.environ.get("BAKUMON_NLI_ENTAIL"):
            s.thresholds.nli_entail = float(v)
        if v := os.environ.get("BAKUMON_WSS_MIN"):
            s.thresholds.wss_min = float(v)
        return s
