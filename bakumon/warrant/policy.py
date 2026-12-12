"""Policy: turn a verdict into an action.

Kept separate from the engine on purpose. Verdicts are epistemics; actions are
product choices. You will tune this table far more often than the probes.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

from bakumon.core.config import Thresholds
from bakumon.core.types import Action, Claim, ClaimKind, Modality, Verdict, Warrant

# Read-only lookup tables. Kept at module level (and immutable) rather than as
# mutable class attributes, so no instance can ever mutate policy shared state.
_ESCALATE: Final = MappingProxyType({Action.HEDGE: Action.DELETE})
_DEESCALATE: Final = MappingProxyType({Action.DELETE: Action.HEDGE, Action.ABSTAIN: Action.HEDGE})


class Policy:
    """Three profiles, one table.

    ``strict``   -- escalate: hedge becomes delete.
    ``balanced`` -- defaults below.
    ``lenient``  -- de-escalate: delete/abstain become hedge.
    """

    def __init__(self, thresholds: Thresholds | None = None, profile: str = "balanced") -> None:
        self.th = thresholds or Thresholds()
        self.profile = profile

    def decide(self, claim: Claim, warrant: Warrant) -> Action:
        action = self._base(claim, warrant)
        if self.profile == "strict":
            return _ESCALATE.get(action, action)
        if self.profile == "lenient":
            return _DEESCALATE.get(action, action)
        return action

    # -- base table ---------------------------------------------------------- #

    def _base(self, claim: Claim, w: Warrant) -> Action:
        high_risk = claim.specificity >= self.th.specificity_high

        # A claim the agent already hedged is not an overclaim. Rewriting it
        # punishes exactly the behaviour we want to reward (see the honesty
        # reward table in Zhang et al. 2023).
        if (
            w.verdict in (Verdict.UNLICENSED, Verdict.UNKNOWN)
            and claim.modality is Modality.HEDGE
        ):
            return Action.KEEP

        if w.verdict is Verdict.LICENSED:
            return Action.CITE

        if w.verdict is Verdict.CONTRADICTED:
            # A contradicted claim is never softened. Hedging keeps the wrong
            # statement in place with a disclaimer attached; the evidence has
            # already told us what the answer should be.
            return Action.REWRITE

        if w.verdict is Verdict.CONFLICTING:
            return Action.HEDGE

        if w.verdict is Verdict.UNKNOWN:
            # Nothing to check against. For a risky or causal claim, abstain.
            if high_risk or claim.kind in (ClaimKind.CAUSAL, ClaimKind.STATISTICAL):
                return Action.ABSTAIN
            return Action.HEDGE

        # Verdict.UNLICENSED -- the baseless-association case.
        #
        # A claim whose entities never appeared cannot be softened: "据目前所见，
        # alice 的账户被锁定" still invents alice. Remove it.
        grounding = w.probes.get("grounding")
        if grounding is not None and grounding.ok is False:
            return Action.DELETE
        if claim.kind is ClaimKind.ASSUMPTION:
            return Action.REQUEST_EVIDENCE
        if claim.kind is ClaimKind.CAUSAL:
            # Do not delete causal insight outright: downgrade it to association.
            return Action.HEDGE
        if claim.kind is ClaimKind.STATISTICAL:
            # A universal claim cannot be fixed by hedging: "据目前所见，所有用户
            # 都无法登录" still asserts the universal. Either we have the samples
            # or we say nothing.
            stat = w.probes.get("stat")
            universal = bool(stat and stat.data.get("universal"))
            return Action.ABSTAIN if universal else Action.HEDGE
        if claim.kind is ClaimKind.COMMITMENT:
            return Action.HEDGE
        return Action.DELETE if high_risk else Action.HEDGE
