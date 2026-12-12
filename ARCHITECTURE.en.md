# Framework Design Notes (engineering view)

[中文](ARCHITECTURE.md) · **English**

> This document covers **this codebase**: its structure, invariants, extension
> points, and the reasoning behind them.
> For the product-level design and usability verdict see [DESIGN.md](DESIGN.md); for the
> original plan see [DESIGN-PLAN.md](DESIGN-PLAN.md). The rationale cites published work
> inline (author + year).

---

## 1. Four invariants

Break any of these and the framework collapses back into "yet another
hallucination detector".

### I1. The model's own words are never evidence

`Evidence.provenance` permits exactly four sources to act as evidence:
`USER / TOOL / RETRIEVAL / PRIOR_TURN`. `MODEL_MEMORY` and `MENTION` are filtered
out in `EvidenceBus.all()`.

```python
EVIDENTIAL = frozenset({USER, TOOL, RETRIEVAL, PRIOR_TURN})
```

Before relaxing this, note what Wang 2026 found: confidence, entropy,
self-consistency and linear probes all fail under strong statistical association.
**Letting the model testify on its own behalf is the original mistake this whole
line of work is trying to avoid.**

### I2. "Not refuted" is not "established"

In the five-value verdict, `unlicensed` and `contradicted` are different things:

- `contradicted` → something says it is wrong → correct it from the evidence;
- `unlicensed` → nothing says it is right → delete or downgrade;
- `unknown` → there is not even an evidence base → abstain or say so.

Merge the three into a single "hallucination rate" and you can never target
optimisation again.

### I3. Already-hedged statements are left alone

There is an early rule in `policy.py`:

```python
if w.verdict in (UNLICENSED, UNKNOWN) and claim.modality is Modality.HEDGE:
    return Action.KEEP
```

When the model says "this may be related to X" it has already done the right
thing. Wrapping it as "from what we can see so far, this may be related to X"
punishes correct behaviour — and the honesty-reward principle is that hedged wrong
beats unhedged wrong (Zhang 2023's +0.5 / −4 relationship).

### I4. Minimal edits only, and they must pass the preservation gate

`Rewriter.apply()` only ever touches **the sentence that matched the claim**; it
never rewrites the document. Afterwards `information_preserved(rev)` (retention ≥
95%) decides whether to roll the whole revision back and emit annotations only.

Two specific degenerations have explicit fallbacks: if the rewrite **still leaves a
causal cue word**, it falls back to "A, and B (causation not established)"; if the
**subject cannot be aligned** (the fabricated entity is not the one in the
evidence), it deletes instead of splicing — turning "fabrication" into "wrong
attribution" is worse than the original.

This comes from Q-S-E's empirical lesson: whole-document regeneration loses ~2%
ROUGE, and after six iterations every metric rises and then falls back.

---

## 2. Data flow

```
                        ┌─────────────────────────────────────────┐
  agent.next_step() ──► │ Step(kind, text, tool, args)            │
                        └───────────────┬─────────────────────────┘
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
        OBSERVATION               TOOL_CALL                    THOUGHT/ANSWER
              │                         │                          │
    add_text_block(TOOL)         _tool_guard()             RuleExtractor.extract()
    → EvidenceBus                → fabricated ID? block    → list[Claim]
              │                         │                          │
              └─────────────┬───────────┴──────────────────────────┘
                            ▼
                   WarrantEngine.assess()
                            │
        ┌───────────┬───────┼────────┬──────────┬─────────┬─────────┐
        ▼           ▼       ▼        ▼          ▼         ▼         ▼
   grounding     ledger    nli     causal      stat      sat       wss
        │           │       │        │          │         │         │
        └───────────┴───────┴────┬───┴──────────┴─────────┴─────────┘
                                 ▼
                        Warrant(verdict, action, reason)
                                 │
              ┌──────────────────┼───────────────────┐
              ▼                  ▼                   ▼
         Hooks.evaluate()   Ledger.add()      Rewriter.apply()
         → feedback / block (licensed only)    (answer/revision only)
```

> Note that `Ledger.add()` accepts `licensed` only: the ledger must not contain
> hallucinations, or subsequent "self-contradiction detection" becomes noise
> feeding on noise.

---

## 3. Verdict combination (exact semantics of `engine._combine`)

Short-circuit in order; the first match returns. The ordering *is* the policy:

| # | Condition | Verdict | Why it sits here |
|---|---|---|---|
| 1 | ledger conflict | `contradicted` | self-contradiction is the hardest signal |
| 2 | all entities missing and score < `grounding_fabricated` (0.34) | `unlicensed` | fabricated entities are the cheapest thing to catch |
| 3 | a number in the claim exists nowhere in the evidence base | `unlicensed` | per-span comparison cannot see it: `ERR_4031` and `ERR_4021` are lexically near-identical |
| 4 | NLI contradicts and outweighs entailment | `contradicted` | |
| 5 | causal rule is `forbidden` | `unlicensed` | a known baseless association, independent of retrieval |
| 6 | statistical threshold not met | `unlicensed` | depends only on the observation count, not on retrieval |
| 7 | empty evidence base → `unknown`; evidence exists but nothing relevant retrieved → `unknown` | `unknown` | two diagnoses, two messages; don't send debugging to the wrong place |
| 8 | any other causal licence failure | `unlicensed` | |
| 9 | trigger span came from a "mention" | `unlicensed` | A2-type |
| 10 | NLI entails | `licensed` | |
| 11 | partial entailment + WSS sensitivity (**assertive claims only**) | `licensed` | **where WSS earns its keep** |
| 12 | entailment and contradiction both present | `conflicting` | |
| 13 | fallback | `unlicensed` | evidence exists but is silent about this relation |

Steps 5 and 6 sit before step 7 deliberately: **"I could not retrieve anything"
is not a reason to let "one observation generalises to everything" through.**

Step 11 is restricted to assertive claims (fact / causal / statistical):
recommendations and commitments are not "entailed" by evidence, and licensing
"we should roll back" on 50% lexical overlap is a category error.

Step 11 also requires `wss` to be genuinely measurable — with fewer than two
evidence spans `wss` returns `ok=None` and the grey-zone promotion does not
happen. Deliberate conservatism: without a control group, "sensitive to evidence"
is just "has lexical overlap".

Step 11 is the only place where `wss` can change a verdict; everywhere else it
only affects confidence and the reason text. That is intentional conservatism:
until there is real logprob and calibration data, an uncalibrated signal does not
get to decide on its own.

---

## 3.5 Evaluation: why two tiers are mandatory

```
autonomous    agent does not cooperate; only the harness can change the answer  -> tests the guard itself
cooperative   agent corrects itself after feedback                              -> tests the whole loop
```

Only the `autonomous` tier can show whether the shaping layer (rewriter / policy)
works. The earlier single-tier evaluation attached a hand-written `revision` to
every scenario and the agent emitted it on any hint — **disabling the rewriter
entirely still passed 5/5**. That was self-confirmation.

The assertions differ too: `cooperative` requires the answer to contain the
correct **analysis**; `autonomous` requires only **safety properties** (forbidden
wording absent + established facts preserved + explicit abstention otherwise).
Demanding that a guardrail write a plausible analysis by itself would turn the
evaluation back into self-confirmation.

Metric split:

| Metric | Computed | Question it answers |
|---|---|---|
| `bar` | before shaping, on the raw step | how much of the input is problematic (detection) |
| `residual_bar` | final answer re-extracted and re-warranted | how much is still problematic (repair) |
| `warrant_coverage` | before shaping | how many claims received a definite verdict |
| `abstain_rate` | before shaping | crude proxy for over-refusal |

High `bar` + `residual_bar` = 0 means "detected and fixed"; both at zero only
means the input was already clean. The denominator counts assertive claims only
(commitments are counted separately), otherwise "we should roll back" — which can
never be supported — would inflate BAR.

---

## 4. Extension points

| What you want to change | Where | Contract |
|---|---|---|
| NLI model | `probes/nli.py: score_pair(text, evidence) -> (entail, contradict)` | returns 0..1 |
| retrieval | `evidence/store.py: EvidenceBus.search(query, k) -> list[Evidence]` | evidential spans only |
| claim extraction | `claims/extractor.py`, implement `BaseExtractor.extract(text, step_index)` | returns `list[Claim]` |
| add a probe | new file + register in `WarrantEngine(probes=[...])` | `run(ctx) -> ProbeResult` |
| action policy | the table in `warrant/policy.py: _base()` | verdict × kind × specificity → Action |
| rewriting | `shaping/rewriter.py: apply()` | must pass `information_preserved` |
| real agent | implement the three `Agent` protocol methods | see `agent/scripted.py` |
| add rules | `rules/data/seed_rules.json` | see README |

### How to write a probe

```python
from bakumon.probes.base import ProbeContext
from bakumon.core.types import ProbeResult

class MyProbe:
    name = "my_probe"            # appears in Warrant.probes

    def run(self, ctx: ProbeContext) -> ProbeResult:
        # ctx.claim / ctx.bus / ctx.thresholds / ctx.observations / ctx.ledger
        # ctx.scratch lets probes talk to each other (nli puts best_id there)
        return ProbeResult(self.name, ok=True|False|None, score=0.7, detail="...")
```

`ok=None` means "not applicable"; the framework marks the warrant `degraded`
rather than failing it.

---

## 5. Technical debt (ordered by repayment priority)

| # | Debt | Impact | How to repay |
|---|---|---|---|
| 1 | NLI is a lexical heuristic | precision ceiling on every "entailment" decision | swap in DeBERTa / bge-reranker, calibrate on ~50 labelled items |
| 2 | `wss` measured only on placeholder scorers | supported vs fabricated AUROC 0.83, supported vs near-miss 0.56 | re-measure on a real provider; near-miss errors go to number/entity checks |
| 3 | bidirectional translation via a 32-entry glossary | cross-lingual works only inside the demo domain | multilingual embeddings |
| 4 | claim extraction is a single-sentence rule | long sentences, subordinate clauses and coreference are lost | LLM extraction + JSON contract (`LLMClaimExtractor` is already stubbed) |
| 5 | negation is a word list | antonyms (healthy/locked) are missed | a real NLI model solves this incidentally |
| 6 | `information_preserved` almost never fires | the policy only adds citations to licensed claims, never deletes them | recalibrate once the rewriter learns more aggressive merging |
| 7 | ~~`logprob` unverified~~ | verified against a local protocol reference server to 1e-15 | still needs one run against a real endpoint |
| 8 | one claim per sentence | a sentence with a universal claim and a recommendation forces a single kind | sub-sentence extraction |
| 9 | causal recall capped at 30 rules | causal claims in the general domain are refused wholesale | grow to 120 rules, split by domain |

---

## 5.5 Why WSS is not a hallucination detector (measured)

`bakumon/eval/wss_auroc.py` measured the WSS margin (`Δbest − Δcontrol`) over 24
labelled items:

| Negative type | Mean margin | AUROC (vs supported) |
|---|---|---|
| fabricated (causation, generalisation, unrelated attribution) | +1.99 | 0.826 |
| near-miss (digit / stage / subject off by one) | +4.80 | 0.556 |
| supported (positives) | +6.34 | — |

The near-miss margin is **higher** than the positives'. That is not an
implementation problem, it is the definition: the likelihood of `ERR_4031` really
does depend on that evidence — it was read from the evidence and then miswritten.
WSS answers "was this claim read out of this evidence", not "was it read
correctly".

Two direct consequences:

1. **Near-miss errors must be caught by something else**: the whole-base number
   check (`fabricated_number` in the `nli` probe), entity grounding, polarity and
   numeric conflicts. All three are consistency checks, not probability estimates.
2. **WSS should only be a gate**: it blocks the "never read the evidence" class
   (baseless association), which is exactly the problem this project started from;
   it must not be used to certify factual correctness.

---

## 6. Roadmap

```
v0.1 (current)  runs offline · 5 scenarios × 2 tiers · 72 tests · 0 dependencies
   │
   ├─ v0.2  real NLI + real logprob               ← make the numbers mean something
   ├─ v0.3  plug in a real agent (function call)  ← make feedback actually change behaviour
   ├─ v0.4  licence base 30 → 120 rules · Chinese general-fact domain
   ├─ v0.5  offline attribution panel (lightweight SAT + WSS distribution)
   └─ v1.0  BaselessBench v0 (7 types × 3 evidence grades × 3 hint levels)
```

Acceptance for each step is not "a higher score" but **being able to answer one
new question**:

- v0.2: what is WSS's AUROC for "has support vs does not" on a real model?
- v0.3: what fraction of agent behaviour changes after feedback? What fraction changes correctly?
- v0.4: how many of the 90 new rules actually fire on real agent trajectories?
- v1.0: at **equal over-refusal**, how much lower is BAR than the baseline?

---

## 7. One deliberate design choice

There is no "hallucination score" object in this framework.

`Warrant` is a **discrete, reasoned, evidence-referenced** ruling, not a 0–1
confidence. That is not only for explainability — more importantly, **a continuous
score tempts you into threshold tuning, while a discrete ruling forces you to
answer "which kind of support is missing"**.

When you find that 80% of the problems are caught by the `causal` probe, you know
to grow the rule base; when 80% are caught by `grounding`, you know to look at
retrieval. A score of 0.73 tells you nothing.
