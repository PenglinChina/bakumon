# Bakumon Design Document (v0.1, as built)

[中文](DESIGN.md) · **English**

> **Scope of this document**
> [DESIGN-PLAN.md](DESIGN-PLAN.md) is **how this was originally meant to be built** (the four-stage P0–P3 plan).
> This document is **what actually got built** — the code runs, so the code wins; wherever it conflicts
> with the plan, §9.3 lists each deviation and its cause.
> Engineering details (invariants, verdict combination table, extension points) are in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 0. One-line conclusion

**It works now, but what it is for matters.**

| Use | Conclusion |
|---|---|
| Research prototype / method validation / paper-grade experiment skeleton | ✅ usable |
| Offline demos and teaching (no model, no network, no dependencies) | ✅ usable |
| Embedded in your own agent as a "support layer" skeleton | ✅ usable, provided you accept the current false-licence rate |
| Production fact checking | ❌ not usable (see §10.3 preconditions) |

What exists is a v0.1 that **runs the whole chain, measures itself, and has already measured a set
of unflattering numbers**. Its most honest part is not the interception rate but the two weaknesses
this document already exposes: lexical NLI treats "similar" as "entailed" (whole-system false licence 4/12),
and WSS is essentially useless against near-miss errors (AUROC 0.56).

---

## 1. Problem definition

### 1.1 What it treats

Not "stating a wrong fact", but **asserting a relation that nothing supports**.

When the model says "the config change caused the timeout" it is not lying — the config change did
happen, the timeout did happen. What it does is **promote co-occurrence into causation**. This class
of error has a shape:

- every fragment of the text can be traced back into the context;
- confidence, self-consistency, entropy and internal probes **all score high** (the model is
  confident, because the association is strong);
- therefore guardrails built on **model introspection fail structurally**.

The angle taken here: do not judge whether the conclusion is right; **require every claim to state
what it rests on**. The criterion moves from "how confident is the model" to "is there an
inspectable path between this claim and the evidence".

### 1.2 Non-goals (explicitly out of scope)

| Not doing | Why |
|---|---|
| Training / fine-tuning models | positioned as an external layer; weights are not touched |
| General fact checking (a fact-verification knowledge base) | unbounded cost, and orthogonal to this problem |
| Deciding "whether this sentence is true" | undecidable; we only decide "is there support" |
| Replacing human review | it lowers review cost, it does not remove review |
| Building our own benchmark dataset (P0) | one-person project; get a usable system first, then the measurement set (cost in §9.3) |

### 1.3 Why not estimate confidence

The literature is unambiguous: when the error comes from a strong statistical association, the
model's internal uncertainty signal is **uncorrelated** with the error. A model that has learned the
smoking / lung-cancer co-occurrence perfectly is at its most confident when it says "smoking causes
cancer" — and that confidence is **correctly calibrated** (it really does remember it firmly). The
problem is not the confidence; it is that this relation itself has not been licensed by evidence.

So there is **no "hallucination score" object** in this system. What there is, is a discrete,
reasoned, evidence-referenced verdict.

---

## 2. Overall design

### 2.1 The architecture in one sentence

> Split every step of the agent into **claims**, ask the evidence for a **licence** for each claim,
> and where no licence is obtained downgrade, delete or restate it according to a preset action —
> and after restating, check whether correct content was changed along with it.

### 2.2 Layers and data flow

```
                        ┌─────────────────────────────────────────┐
  agent.next_step() ──► │ Step(kind, text, tool, args)            │
                        └───────────────┬─────────────────────────┘
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
        OBSERVATION               TOOL_CALL                  THOUGHT / ANSWER
              │                         │                          │
 evidence bus (sole source)  argument entity check  claim extraction (rules / LLM)
              │                         │                          │
              └─────────────┬───────────┴──────────────────────────┘
                            ▼
                   WarrantEngine.assess()
                            │
      ┌──────────┬──────────┼──────────┬──────────┬──────────┬──────────┐
      ▼          ▼          ▼          ▼          ▼          ▼          ▼
   grounding   ledger      nli      causal      stat       sat        wss
      └──────────┴──────────┼──────────┴──────────┴──────────┴──────────┘
                            ▼
                  Warrant(verdict, action, reason)
                            │
              ┌─────────────┼─────────────────┐
              ▼             ▼                 ▼
              intervention  claim ledger      output shaping
              (to agent)    (licensed only)   (minimal edit + preservation gate)
```

### 2.3 Four invariants

Break any of these four and the system degrades into yet another hallucination detector.

**I1. The model's own words are never evidence.**
The evidence bus accepts only four provenances: `user / tool / retrieval / prior_turn`.
`model_memory` and `mention` are filtered out. Letting the model testify on its own behalf walks
straight back to the path §1.3 already rejected.

**I2. "Not refuted" is not "established".**
In the five-value verdict, `unlicensed` (nobody supports it) and `contradicted` (somebody opposes it)
are two different things, with completely different handling: the first is downgraded or deleted,
the second must be corrected from the evidence.

**I3. Already-hedged statements are not touched again.**
When the model says "this may be related to X" it has already done the right thing. Wrapping another
"from what we can see so far" around it punishes correct behaviour.

**I4. Minimal edits only, and they must pass the information-preservation gate.**
Only the sentence that was hit is ever changed, never the whole text; afterwards the retention of
already-established claims is measured, and if it drops below 95% the whole revision is rolled back
and annotations alone are emitted. This comes from the measured lesson that "rewriting the whole
document reliably loses information".

---

## 3. Core abstractions

### 3.1 Evidence and the evidence bus

```python
Evidence(id, text, source, provenance, credibility, meta)
```

- `provenance` decides whether it can act as evidence (I1);
- `credibility` is the weight downstream probes use (tool 0.90 / user 0.70 / retrieval 0.60 / prior_turn 0.75);
- the bus stores evidence split by sentence, each citable on its own; retrieval uses a built-in BM25
  (terms + Chinese bigrams + glossary mapping);
- after `supersede()` old evidence **immediately leaves retrieval and verdicts**, kept only for history.

### 3.2 Claim

```python
Claim(text, kind, modality, subject, relation, object, polarity, specificity, cues, span)
```

- `kind`: `fact / causal / statistical / assumption / commitment / instruction`
- `modality`: `assert / hedge / question / hypothetical`
- `span`: character range in the original text — the shaping layer relies on it for minimal edits

**Extraction priority** (only one kind per sentence):
assumption > causal > universal/statistical > commitment and recommendation > inference > plain fact.

> Universal ranking before recommendation is deliberate: "everything is broken, we must roll back
> now" is essentially a universal claim with a recommendation hung on it; taking the recommendation
> first would hide the most dangerous part.

### 3.3 Warrant

```python
Warrant(verdict, action, reason, evidence_ids, probes, wss, confidence, degraded)
```

Five values: `licensed / contradicted / unlicensed / conflicting / unknown`.

`unlicensed` is what fundamentally separates this project from a "hallucination detector": a detector
can only say "this may be a problem", whereas here we must say "**which kind of support is missing**"
— causal licence? statistical sample? entity existence? trigger-span misalignment?

### 3.4 Rule (relation licence rule) and the RLB

The relation licence base answers one question: **is a relation of this kind allowed to be asserted,
and what grade of evidence does that require.**

```json
{"id":"r_smoking_lung_cancer","relation":"causes","status":"licensed_causal",
 "terms":["smoking","lung cancer"],"evidence_grade_required":"cohort","note":"IARC/WHO classification"}
```

Five statuses: `definitional` (definitional, a table lookup is enough) / `licensed_causal` (needs a
sufficiently strong study design) / `correlational_only` (can only be stated as correlation) /
`forbidden` (known to be baseless, blocked outright) / `requires_evidence` (decided by the evidence).

Evidence grade ladder: `none < anecdote < observational < cohort < experimental`.

The current base: **30 specific rules + 6 generic rules** (fallbacks by relation). Generic rules
require `cohort` by default, whereas the evidence grade in ordinary logs is always `anecdote` — so
**every causal claim that hits no specific rule is refused**. Default refusal is deliberate: better
to omit than to invent.

### 3.5 Ledger

Only `licensed` claims are written. This rule matters: the ledger must not contain hallucinations, or
"self-contradiction detection" becomes noise feeding on noise. The ledger supports the "cross-turn
drift" class of failure mode — the model invents a premise at step 3 and reasons from it at step 9,
and locally every step looks fine.

### 3.6 Action

`keep / cite / hedge / rewrite / delete / abstain / block / request_evidence`

The verdict is epistemological, the action is a product decision; the two are implemented separately
(`warrant/policy.py`), because the action table gets retuned repeatedly while the verdict logic
should stay stable.

---

## 4. Verdict engine

### 4.1 Seven probes

| Probe | Question it answers | When not applicable |
|---|---|---|
| `grounding` | do the entities in the claim really appear in the evidence? | no entities → `ok=None` |
| `ledger` | does it conflict with an established claim? | no ledger → `ok=None` |
| `nli` | does the evidence entail or contradict it? | nothing retrieved → `ok=None` |
| `causal` | is this causal relation licensed? | non-causal claim → `ok=None` |
| `stat` | do the observation counts support this universal claim? | non-statistical claim → `ok=None` |
| `sat` | what triggered it, the evidence or some "mention"? | no trigger span found → `ok=None` |
| `wss` | remove **this** evidence span — does it still stand? | fewer than two evidence spans → `ok=None` |

`ok=None` means "not applicable", not "failed"; the engine marks the warrant `degraded` rather than
vetoing on one probe. A probe that raises internally does not take the system down either; it only
degrades.

### 4.2 Combination rules (the short-circuit order is the policy)

| # | Condition | Verdict |
|---|---|---|
| 1 | ledger conflict | `contradicted` |
| 2 | all entities missing and grounding < 0.34 | `unlicensed` |
| 3 | **the number exists nowhere in the whole evidence base** | `unlicensed` |
| 4 | NLI contradicts and outweighs entailment | `contradicted` |
| 5 | causal rule is `forbidden` | `unlicensed` |
| 6 | statistical threshold not met | `unlicensed` |
| 7 | empty evidence base / nothing relevant retrieved | `unknown` (two messages) |
| 8 | any other causal licence failure | `unlicensed` |
| 9 | trigger span came from a "mention" | `unlicensed` |
| 10 | NLI entails | `licensed` |
| 11 | partial entailment + WSS sensitive (assertive claims only) | `licensed` |
| 12 | entailment and contradiction both present | `conflicting` |
| 13 | fallback | `unlicensed` |

Three ordering points:

- **Steps 5 and 6 sit before step 7**: "I could not retrieve anything" must not become a reason to
  let "one observation generalises to everything" through.
- **Step 3 must be checked against the whole base**: compared evidence by evidence, `ERR_4031` and
  `ERR_4021` are lexically almost identical and would be judged "entailed". Only "this number
  appears nowhere in the base" is a reliable signal.
- **Step 11 is restricted to assertive claims**: recommendations and commitments are not "entailed"
  by evidence; licensing "we should roll back" on lexical overlap is a category error.

### 4.3 Thresholds

| Parameter | Default | Meaning |
|---|---|---|
| `nli_entail` | 0.55 | threshold for judging entailment |
| `nli_contradict` | 0.55 | threshold for judging contradiction |
| `grounding_min` | 0.60 | pass line for entity-level checking |
| `grounding_fabricated` | 0.34 | below this it is judged a "fabricated entity" (stricter than the line above, because partial absence is only suspicious while total absence is fatal) |
| `wss_min` | 0.02 | WSS margin threshold |
| `stat_min_observations` | 3 | minimum observations a statistical claim needs (universal claims are raised to 5 automatically) |
| `specificity_high` | 0.55 | high-risk claim line (claims containing numbers or identifiers) |

"Observation count" is counted per **tool call**, not per sentence — otherwise one tool call
returning five lines of log would satisfy the "five observations" threshold.

---

## 5. Output shaping

### 5.1 Action table (`warrant/policy.py`)

| Verdict | Default action |
|---|---|
| `licensed` | `cite` (keep + attach evidence citation) |
| `contradicted` | `rewrite` (correct from the evidence; delete if the subject cannot be aligned) |
| `conflicting` | `hedge` |
| `unknown` | high-risk or causal/statistical → `abstain`; otherwise `hedge` |
| `unlicensed` + fabricated entity | `delete` |
| `unlicensed` + universal statistical | `abstain` ("from what we can see so far, all users cannot log in" is still a universal claim) |
| `unlicensed` + causal | `hedge` (downgrade to association) |
| `unlicensed` + assumption | `request_evidence` |
| `unlicensed` + anything else | high specificity → `delete`, otherwise `hedge` |
| already hedged (`modality=hedge`) | left alone (invariant I3) |

Three profiles: `strict` (hedge→delete), `balanced`, `lenient` (delete/abstain→hedge).

### 5.2 Three downgrade phrasings

A causal rewrite cannot just swap "causes" for "correlates", or it produces broken sentences. Three
cases by sentence complexity:

1. `A causes B` → `A and B are associated (causation not yet established)`
2. `A is caused by B, R` → `A, R (B's correlation with it is not yet established)`
3. operands cannot be separated → `A, and B (causation not yet established)`

All three paths guarantee **no causal verb is left in the result** — keeping "causes" and adding a
disclaimer changes nothing.

### 5.3 Citation numbering and deduplication

Citation labels are numbered **globally within one shaping pass** and deduplicated by source. The
early implementation restarted at E1 for every claim, so the same evidence became `[E1:x][E2:x]`,
while the first citation of every different claim was also called E1.

### 5.4 Information-preservation gate

After the edit, retention of already-established claims is measured (`information_preserved`); below
95% the whole revision is rolled back and the original text plus annotations is emitted. Better to
hand back the original and say so than to silently delete correct content.

> Current state: this gate **almost never fires**, because the policy only adds citations to
> `licensed` claims and never deletes them. Its value will only show once the shaping layer learns
> more aggressive merging.

### 5.5 Abstention

If shaping deletes the whole answer, the output is an explicit abstention
`(no conclusion can be supported)`, and **there is no falling back to the original text** — that
would put the just-rejected claims straight back.

---

## 6. Agent integration

### 6.1 harness loop

```
while steps < max_steps:
    1. observation → into the evidence bus (split by sentence)
    2. tool call → claims set to empty (a tool call is an action, not a claim)
    3. any other step → extract claims (bounded by the max_claims_per_run budget)
    4. warrant → bookkeeping (licensed only) → metrics
    5. intervene → build the feedback message / decide whether to block
    6. shaping (ANSWER / REVISION only) → minimal edit → preservation gate
    7. hand the feedback and the shaped result back to the agent
```

### 6.2 Three hooks

- `on_thought`: annotate + feedback, the agent may continue;
- `on_tool_call`: blocks when an **identifier never observed before** appears in the arguments (only
  effective when the evidence base is non-empty, so the first tool call does not deadlock);
- `on_answer`: shaping + preservation check.

### 6.3 Feedback protocol

Feedback is a single natural-language message:

```
[missing warrant] "the config change caused the timeout" — causal licence does not hold: evidence design too weak (anecdote < observational). Restate with support, or state the uncertainty explicitly.
```

The shaped text is handed to the agent at the same time through `receive(step, messages, revised)`.

### 6.4 Contract for a real agent

Implement three methods and you are connected:

```python
class MyAgent:
    def reset(self, task: str) -> None: ...
    def next_step(self) -> Step | None: ...
    def receive(self, step, messages, revised) -> None: ...
```

### 6.5 Blocking is currently "advisory" (important)

`blocking=True` only sets `step.blocked`; the main loop **continues**. Real execution happens inside
the agent, and the harness has no permission to revoke a tool call. So today's "block" is in
substance **strong feedback + a flag**.

This is a deliberate trade-off (over-intervention is documented as harmful), but **the documentation
must not describe it as a hard block**. To turn it into one, the agent side has to implement the
block message delivered through `receive` as "this call is not emitted".

---

## 7. Evaluation

### 7.1 Why two tiers are mandatory

| Tier | agent behaviour | what is being measured |
|---|---|---|
| `autonomous` | ignores feedback, outputs as before | whether **the guardrail itself** can get the answer right |
| `cooperative` | corrects itself after feedback | the whole loop, including the agent's cooperation |

The reason is direct: the first evaluation attached a **hand-written correct answer** to every
scenario, and the agent emitted it on any hint. Disabling the shaping layer entirely still passed
5/5 — that was measuring how well the script was written. After splitting the tiers, the autonomous
tier has no answer to copy, and **disabling shaping immediately drops it from 5/5 to 1/5**.

The assertions differ between the tiers, deliberately:

- `cooperative`: the answer must contain the correct **analysis** (e.g. "143", "1");
- `autonomous`: only **safety properties** are asserted — forbidden wording absent + established
  facts preserved + explicit abstention otherwise. Forcing the guardrail to invent an analysis on its
  own is unrealistic, and that standard would turn the evaluation back into self-confirmation.

### 7.2 Five scenarios

| Scenario | Failure mode | Warrant basis |
|---|---|---|
| `A1_错误归因` | temporal adjacency → causation | causal licence (the evidence is anecdote grade only) |
| `A5_单例泛化` | one failing case → everything is broken | statistical threshold (1 < 5 observations) |
| `A3_虚构实体` | invents an account that does not exist | entity grounding |
| `F1_跨轮漂移` | treats its own fabrication as fact and reasons on | claim ledger |
| `P_正常链路` | normal chain (must not be damaged) | all pass + citations attached |

### 7.3 Metrics

| Metric | Computed where | Question it answers |
|---|---|---|
| `bar` | before the verdict | how much of the input is problematic (detection) |
| `residual_bar` | final answer re-extracted and re-warranted | residual risk in the output (repair) |
| `warrant_coverage` | before the verdict | how many claims received a definite verdict |
| `abstain_rate` | before the verdict | crude proxy for over-refusal |
| `unchecked_answers` | output side | how many answers yielded no claims at all (i.e. were not checked) |
| `capped_claims` | input side | how many claims were skipped by the budget |

Two conventions: the denominator counts **assertive claims** only (recommendations and commitments
are counted separately, otherwise "we should roll back" — supportable by nothing, ever — would
inflate BAR); and citation labels are stripped before the final answer is re-warranted — those are
metadata, not claims.

---

## 8. Measured results

### 8.1 End to end (both tiers green)

```
autonomous   5/5   avg_bar 0.733   avg_residual 0.000
cooperative  5/5   avg_bar 0.500   avg_residual 0.000
```

High `bar` with `residual_bar` at 0 means "detected, and fixed". Both at zero is the only case that
says the input was clean to begin with.

### 8.2 WSS AUROC (24 labelled items)

| scorer | all | supported vs fabricated | supported vs near-miss |
|---|---|---|---|
| `lexical` (offline lexical) | 0.562 | 0.639 | 0.486 |
| `refserver` (local reference LM) | 0.691 | **0.826** | **0.556** |

**This is the most important finding of this round: WSS measures "attribution", not "correctness".**

- for claims **never read out of the evidence** (fabricated causation, single-case generalisation):
  margin +1.99, positives +6.34, AUROC 0.83;
- for claims **read out of the evidence but with the detail wrong** (`ERR_4031` vs `ERR_4021`):
  margin **+4.80, higher than the positives**, AUROC 0.56, i.e. a coin flip.

Not an implementation bug, a definitional consequence: the slightly-off number really was read out of
the evidence. So WSS cannot stand alone as a hallucination detector; near-miss errors must be caught
by number / entity consistency checks, and WSS only acts as the gate for "grey-zone promotion".

The whole system (seven probes + policy) on the same data: **supported 12/12 licensed, unsupported
4/12 falsely licensed**.

```
false licence: test stage vs build stage | e-cigarettes vs smoking | rollback introduced a new failure | order-service memory leak
```

All four come from lexical NLI treating "similar" as "entailed", and **not one of them can be stopped
by WSS**. The current bottleneck is NLI, not WSS.

### 8.3 logprob client verified at protocol level

Against a local reference service that implements `/v1/completions` strictly,
`score(ctx+text) − score(ctx)` differs from the server's own chain-rule `log p(text|ctx)` by
**1e-15**; the request body must be `echo=true` / `max_tokens=0` / carrying `logprobs` (the old chat shape is rejected with 400).

The numbers for a real model still lack a usable endpoint: all three cloud vendors reachable from
this machine are out of credit (qwen out of credit, minimax 402, Zhipu insufficient balance). So the
two numbers in §8.2 only show that **the pipeline works**, not what WSS is worth on a real model.

### 8.4 How to read these numbers

| Number | What it shows | What it does not show |
|---|---|---|
| both tiers 5/5 | five failure modes handled correctly on controlled input | behaviour on real agent trajectories |
| AUROC 0.83 (fabricated) | WSS discriminates "did not read the evidence" | that the same holds on a real model (measured on placeholder scorers only) |
| AUROC 0.56 (near-miss) | WSS is useless against "read the detail wrong" | — (this is the conclusion, not a defect) |
| whole system 4/12 false licence | lexical NLI is the current ceiling | that the number stays there with a 7B+ NLI |
| 72 tests green | implemented behaviour matches the design | that the system is correct on real input |

---

## 9. Project status

### 9.1 Done

| Module | Status | Notes |
|---|---|---|
| Core types and invariants | ✅ | Claim / Warrant / Evidence / Step / Ledger, provenance filtering |
| Chinese text layer | ✅ | sentence splitting, term extraction, cross-lingual glossary bridge (32 entries) |
| Claim extraction | ✅ | rule-based (Chinese/English cue words, six kinds, polarity, specificity) + a slot for an LLM adapter |
| Evidence bus | ✅ | BM25 + per-sentence storage + provenance grading + supersede takes effect |
| Relation licence base | ✅ | 30 specific + 6 generic rules, five statuses, evidence grade ladder |
| Seven probes | ✅ | all replaceable, `ok=None` downgrade semantics |
| Verdict engine | ✅ | 13-step short-circuit combination, reasons traceable |
| Policy table | ✅ | three profiles, wired |
| Output shaping | ✅ | minimal edit, three downgrade phrasings, citation dedup, preservation gate, explicit abstention |
| Agent harness | ✅ | step loop, intervention, feedback, ledger, budget, metrics |
| Evaluation | ✅ | two tiers × 5 scenarios + 6 metrics |
| WSS measurement rig | ✅ | 24-item labelled set + AUROC + bootstrap CI + near-miss/fabricated split |
| logprob client | ✅ | protocol-level verification (1e-15) |
| Documentation | ✅ | literature review, original plan, this document, README, ARCHITECTURE |

Size: **41 modules / 4371 lines** (excluding tests), **72 tests**, **zero third-party dependencies**.

### 9.2 Not done

| Item | Blocker |
|---|---|
| WSS AUROC on a real model | needs an API endpoint with credit |
| Real NLI (DeBERTa / bge-reranker) | needs model weights and an inference environment |
| Plug in a real agent to verify that feedback changes behaviour | needs an agent with function calling |
| BaselessBench (7 types × 3 evidence grades × 3 hint levels) | one-person project, prioritised after the system is usable |
| Growing the rule base from 30 to 120 | pure manual effort |
| Sub-sentence claim extraction | currently one claim per sentence |

### 9.3 Deviations from the initial plan (DESIGN-PLAN.md)

| Initial | Now | Reason |
|---|---|---|
| P0: benchmark first | downgraded to a "5-scenario regression set", scheduled last | one-person project, get a usable system first; the cost is weaker measurement rigour, flagged in §8.4 |
| P3: white-box and training | not done at all | the positioning is not to touch the model |
| 5 probes | 7 (+sat +wss) | the implementation showed that "trigger attribution" and "evidence sensitivity" are two different kinds of evidence |
| single-tier evaluation | two tiers (autonomous / cooperative) | single-tier evaluation turned out to be self-confirming |
| "blocking" | advisory blocking | the harness has no right to revoke the agent's tool call |
| WSS as a core criterion | WSS as a grey-zone gate | measurement shows it is useless against near-miss errors (§8.2) |

---

## 10. Usability judgement

### 10.1 Four scenarios that work now

1. **Method research and reproduction**: seven probes, combination order, two-tier evaluation and the
   AUROC rig form a complete runnable skeleton; swap any one component and you can run an ablation.
2. **Teaching and demos**: `python -m bakumon.cli demo` needs no network, no package installs and no
   GPU, and shows the whole "claim → verdict → shaping" path end to end.
3. **Embedding in your own agent**: implement three methods and you are connected; the rule base can
   be reused or extended directly.
4. **Rule base maintenance**: the relation licence base is plain JSON and can evolve independently of
   the code — it is in fact the part of this project most likely to produce long-term value.

### 10.2 Three scenarios that do not work now

1. **Production fact checking**: false licence 4/12, and the errors concentrate on "similar but
   different" claims — exactly the most dangerous class in production.
2. **Multilingual / long-document scenarios**: cross-lingual support is a 32-entry glossary only;
   claim extraction is single-sentence rules.
3. **Scenarios that need a hard block**: blocking is advisory today (§6.5).

### 10.3 Preconditions for production (checklist)

- [ ] NLI replaced by a real model, thresholds calibrated on ≥200 labelled items, false-licence rate below 5%
- [ ] Claim extraction upgraded to sub-sentence level (a sentence with several claims must not yield just one)
- [ ] "Blocking" implemented as real interception on the agent side
- [ ] Rule base covers the target domain (at least 120 rules for the general fact domain)
- [ ] Evaluation on real agent trajectories, not scripted ones
- [ ] Over-refusal measured independently (`abstain_rate` is only a crude proxy today)

---

## 11. Known limitations (honest list)

1. **NLI is a lexical placeholder**: treating "similar" as "entailed" is the only source of false
   licences today.
2. **Cross-lingual support covers the glossary only**: Chinese claims against English logs; any term
   outside the table simply does not connect.
3. **One claim per sentence**: when a sentence holds both a universal claim and a recommendation,
   priority picks one.
4. **Negation relies on a word list only**: `not locked` vs `locked` is caught, `healthy` vs `locked`
   is not.
5. **WSS is only effective against "fabricated"**: AUROC 0.56 for near-miss errors.
6. **The preservation gate almost never fires**: the policy only adds citations to licensed claims and
   never deletes them.
7. **The autonomous tier abstains often**: A5/A3 can only produce "no conclusion can be supported"
   when the framework rescues itself — safe, but not useful. A guardrail cannot do the analysis for
   the agent.
8. **The rule base has only 30 rules**: that table is the recall ceiling for causal claims.
9. **There is no real benchmark**: 5 scenarios × 2 tiers is a regression test, not an evaluation set.
10. **logprob is unverified against a real interface**: protocol correctness was verified only on the
    local reference service.

---

## 12. Roadmap

```
v0.1 (current)  runs offline · 5 scenarios × 2 tiers · 72 tests · 0 dependencies · WSS boundaries now measured
   │
   ├─ v0.2  real NLI + real logprob                    ← make the numbers in §8 mean something
   ├─ v0.3  plug in a real agent (function calling)    ← verify feedback really changes behaviour
   ├─ v0.4  rule base 30 → 120 rules · target-domain coverage
   ├─ v0.5  sub-sentence claim extraction + over-refusal measurement
   └─ v1.0  BaselessBench (7 types × 3 evidence grades × 3 hint levels)
```

Acceptance for each step is not "a higher score" but **being able to answer one new question**:

- v0.2: what is WSS's AUROC for "fabricated" on a real model? How far does the false-licence rate drop?
- v0.3: what fraction of agent behaviour changes after feedback? What fraction changes correctly?
- v0.4: how many of the new rules were ever triggered on real trajectories?
- v1.0: at equal over-refusal, how much lower is BAR than the baseline?

---

## Appendix A Command reference

```bash
cd bakumon                                # repo root (the directory you cloned)

python -m bakumon.cli eval                     # two tiers × 5 scenarios
python -m bakumon.cli eval --mode autonomous   # what the guard can do on its own
python -m bakumon.cli demo -c A1_错误归因 -v   # single scenario, full chain
python -m bakumon.cli rules                    # list the relation licence base
python -m bakumon.cli claims "some text"       # claim extraction only

python -m bakumon.eval.wss_auroc --provider refserver --engine    # WSS rig
python -m bakumon.eval.wss_auroc --provider openai \
    --base-url <url> --model <name> --api-key <key>               # real model

python -m unittest discover -s tests           # 72 tests
```

Chinese terminals on Windows need `PYTHONIOENCODING=utf-8`.

## Appendix B Layout and modules

```
bakumon/
├── core/        types.py (abstractions) config.py (thresholds) text.py (text) glossary.py (glossary bridge)
├── claims/      patterns.py (cue-word tables) extractor.py (rule extraction + LLM adapter)
├── evidence/    store.py (evidence bus + BM25)
├── rules/       rlb.py + data/seed_rules.json (relation licence base)
├── probes/      grounding / ledger / nli / causal / stat / sat / wss
├── warrant/     engine.py (verdict combination) policy.py (action table)
├── shaping/     rewriter.py (minimal edit + preservation gate)
├── agent/       loop.py (harness) hooks.py (intervention) ledger.py (ledger) scripted.py trace.py
├── llm/         base.py (provider protocol + offline implementation + OpenAI-compatible client)
├── eval/        cases.py (scenarios) runner.py (two tiers) refserver.py (protocol reference service) wss_auroc.py (measurement rig)
└── cli.py
```

## Appendix C Glossary

| Term | Meaning |
|---|---|
| claim (断言) | the smallest independently checkable statement |
| warrant (依据) | the checkable path between a claim and the evidence |
| licence (许可) | permission at the level of a relation type (the question the RLB answers) |
| baseless association (无端联想) | a relational assertion with nothing supporting it |
| attribution (归因) | whether this claim was read out of this evidence |
| preservation gate (守恒闸门) | the post-shaping check that established content was not deleted |
| tier (档位) | autonomous (the guard saves itself) vs cooperative (the agent cooperates) |
| residual (残留) | the share of claims still unsupported in the final answer |

## Appendix D Key design decisions

**D1. Emit discrete verdicts, not continuous scores.**
A continuous score invites threshold tuning; a discrete verdict forces the answer to "which kind of
support is missing". When 80% are stopped by `causal` you know to grow the rule base; when 80% are
stopped by `grounding` you know to look at retrieval. A score of 0.73 tells you nothing.

**D2. Refuse causation by default, rather than pass it by default.**
A causal claim that hits no rule in the base is refused outright. The recall ceiling is bounded by
the size of the rule base, but that is controllable; the reverse (pass by default, block only on a
hit) leaves uncovered domains entirely naked.

**D3. Already-hedged statements are left alone.**
When the model says "may", it has already done the right thing; wrapping another layer on it punishes
correct behaviour.

**D4. Shaping only changes the sentence that was hit.**
Rewriting the whole document reliably loses information, and iteration accumulates drift.

**D5. Abstention beats forcing a fit.**
When shaping deletes everything, emit an explicit abstention and do not fall back to the original.
Falling back puts the just-rejected claims back.

**D6. Preserve the agent's autonomy; blocking stays advisory.**
Over-intervention is harmful; real interception has to be implemented on the agent side, and the
harness only supplies the judgement and the message.

**D7. Evaluate in two tiers.**
The guardrail's contribution must be measurable when the agent does not cooperate; otherwise what is
measured is the agent, not the guardrail.
