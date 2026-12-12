# Design Plan (original proposal)

[中文](DESIGN-PLAN.md) · **English**

> Codename: **Bakumon / 無端**
> Goal: reduce, prevent and optimise hallucination and "baseless association" in AI models
> This document gives: goal definition → design principles → core abstractions → architecture → data contracts → metrics → benchmark → stack → roadmap → risks
>
> **This is the plan written before implementation.** Several things changed once it landed (P0 downgraded, P3 not done, five probes became seven, etc.);
> the per-item deviations are in [DESIGN.md](DESIGN.md) §9.3. Both are kept, because the gap between plan and implementation is itself information.

---

## 0. First, state the goal clearly

### 0.1 We are not treating "factual errors"; we are treating "relations without warrant"

The sharpest definition the literature offers (Mai 2026 §1):

> Hallucination cares about **the truth of an individual statement**; baseless association cares about **the validity of relations between input elements** — "even when every individual statement is technically accurate".

On that basis, the goal of this project is:

> **When the system outputs any "relation claim", it can answer "on what grounds"; if it cannot, it does not say it, or says it in downgraded form, or says plainly that it does not know.**

Not "zero hallucination", but **"accountable claims"**.

### 0.2 What the three verbs mean

| Verb | Meaning in this project | Layer |
|---|---|---|
| **Reduce** | Online interception and rewriting: hallucinations that already happened are downgraded, deleted or annotated downstream | L2 verification + L3 shaping |
| **Prevent** | Before and during generation: do not let it take the hallucination path (gating, constrained decoding, plan-evidence binding) | L1 generation orchestration |
| **Optimise** | Improve the model itself offline: data audit, causal reward, calibration, representation intervention | L4 training and governance |

### 0.3 Non-goals (explicitly not done)

- No "stronger hallucination classifier" — Wang 2026 has shown that the internal-signal route fails structurally under strong association.
- No general safety alignment (toxicity, jailbreaks, privacy) — another problem domain.
- No "zero hallucination" arms race — unreachable, and it induces over-refusal (Zhang 2023's ChatGPT movie case).
- No training a base model in the first phase — training is a P3 matter; the guard layer must hold **without changing the model**.

---

## 1. Eight design principles (each with its warrant in the literature)

| # | Principle | Support | Where it lands in the architecture |
|---|---|---|---|
| **P1** | **Warrant before introspection** | Wang 2026: confidence, probes and refusal fine-tuning all fail under spurious correlation | The verifier's criteria may come only from external evidence, rules, statistical tests; model self-assessment may be an **auxiliary feature**, never the criterion |
| **P2** | **Relation-level, not sentence-level** | Gap across three surveys: every benchmark is claim-level | The core object is `Claim(subject, relation, object)`; what is judged is **this relation** |
| **P3** | **Three states kept apart: wrong / unwarranted / unknown** | Ji 2022: extrinsic is not operational; Zhang 2023's single cut loses information | Warrant uses 5 values: `licensed / contradicted / unlicensed / conflicting / unknown`, each handled differently |
| **P4** | **Traceable** | Sun 2025: token-level attribution fails systematically, subsequence level works (+26pp) | Every verdict must output `evidence spans` + `trigger subsequences` |
| **P5** | **Introduce no new cue (anti-priming)** | Jiang 2024: "do not think of an elephant" activates the elephant | Guardrails use a **structured schema**, not natural-language prohibitions; the target concept is never restated in the prompt |
| **P6** | **Gating before full deep check** | TaDI: a 35% trigger rate reaches always-on quality, and **gating itself improves quality** (0.962 > 0.946) | A cheap `ρ` score decides whether the expensive chain runs |
| **P7** | **Asymmetric cost + over-refusal monitoring** | Zhang 2023 Table 9/10; Q-S-E information loss | Abstention penalty < confident-error penalty; but **over-refusal must be reported alongside**, a two-dimensional curve instead of a single metric |
| **P8** | **Measurement first, method second** | Surveys: existing benchmarks cannot measure "relation warrant"; all three sub-agents identify this gap | **P0 builds only the benchmark and the baselines, no product code** |

---

## 2. Core abstractions (the constitution of the architecture)

The whole system rests on four objects. Once these four are defined, the rest is engineering.

### 2.1 Claim — the claim

A **minimal relation statement that can be verified on its own**.

```python
@dataclass(frozen=True)
class Claim:
    id: str
    text: str                      # the source text fragment
    span: tuple[int, int]          # character range within the response
    subject: str | None            # subject entity (normalised)
    relation: str | None           # relation type, e.g. born_in / causes / is_a / associated_with
    object: str | None             # object entity/value
    polarity: int                  # +1 / -1 (negation)
    modality: Literal["assert", "hedge", "question", "hypothetical"]
    is_causal: bool                # whether a causal connective is used (drives / leads to / because / 导致 / 使得)
    specificity: float             # 0~1: numbers/dates/proper names/quantifiers → high
    required_evidence: Literal["fact", "causal", "statistical", "definitional"]
```

**Why it must be split down to subject-relation-object**:
- only when split can one ask "does this relation have a licence" (P2);
- only when split can one run the entity-level near-neighbour confusion check (A3-type);
- only when split can one reuse the relation licence base (RLB).

### 2.2 Warrant — the warrant verdict

The **verdict** on a claim. It is the core output of this system.

```python
@dataclass
class Warrant:
    claim_id: str
    verdict: Literal["licensed", "contradicted", "unlicensed", "conflicting", "unknown"]

    evidence: list[EvidenceRef]    # evidence spans that support/refute
    rule: RuleRef | None           # the relation licence rule that matched
    stat: StatResult | None        # statistical test result
    triggers: list[TriggerSpan]    # trigger subsequences found by SAT
    wss: float | None              # warrant sensitivity (see §5.5)
    confidence: float              # externally calibrated confidence (not model self-assessment)

    # audit fields
    probes_run: list[str]
    cost_ms: int
```

**Semantics and handling of the 5 verdicts**:

| verdict | Semantics | Default action |
|---|---|---|
| `licensed` | ≥1 high-credibility piece of evidence entails it, and (if causal) the evidence grade is sufficient | output as is, with citations |
| `contradicted` | high-credibility evidence refutes it, and nothing refutes that | **rewrite** into the statement the evidence supports |
| `unlicensed` | nothing refutes it, but nothing entails it either — **this relation has no warrant** | **delete**, or downgrade to "it is claimed that" / "associated with" |
| `conflicting` | several high-credibility sources contradict each other | output "sources disagree" + both sources, **take no side** |
| `unknown` | retrieval failed / evidence insufficient / beyond capability | **abstain** (say what is missing) or downgrade to hedging |

> This five-way split is the fundamental difference between this architecture and a "hallucination detector": a detector can only say "something may be wrong";
> a Warrant must say "**what the problem is, on what grounds, and how to fix it**".

### 2.3 Rule — the relation licence rule

This is the **core asset** of the project. Form:

```python
@dataclass
class Rule:
    relation: str                  # e.g. "capital_of", "causes", "speaks_language_of"
    status: Literal["definitional", "licensed_causal", "correlational_only", "forbidden"]
    domain: tuple[str, str]        # applicable domain, e.g. ("person", "city")
    precondition: str | None       # trigger condition (e.g. "residence" ⇒ "language" needs long-term residence + official language)
    evidence_grade_required: str   # RCT / cohort / observational / anecdote
    source: str                    # rule source (our manual curation)
    examples_pos: list[str]
    examples_neg: list[str]
```

What the four statuses mean:

| status | Meaning | Example |
|---|---|---|
| `definitional` | entailed by definition, always true | `capital_of(Paris, France)`, the uniqueness of `born_in` |
| `licensed_causal` | a rule with sufficient causal evidence | smoking → lung cancer (needs cohort-grade evidence or above) |
| `correlational_only` | correlation only; **causation must not be claimed** | ice-cream sales ~ drowning deaths |
| `forbidden` | a common but **unwarranted** association, must be blocked | surname → nationality; star sign → personality; appearance → ability |

**Why this base must exist**: Huang 2025 shows that OCR-type hallucination (A4) is **mechanistic** —
a low-rank structure extrapolates `r1→r2` to any `r2` on its own, and deleting data does not remove it.
The only operational criterion is "does this relation **type** have a licence", and that has to be an **explicit table**.

### 2.4 Ledger — the claim ledger

An append-only, timestamped set of confirmed claims, used for F1-type (persona/commitment drift) and cross-turn self-contradiction.

```python
@dataclass
class LedgerEntry:
    claim: Claim
    warrant: Warrant
    turn: int
    timestamp: str
    superseded_by: str | None      # if corrected later, points to the new entry
```

Origin: a modification of TaDI's CPM — replace "persona-relevant self-statements" with
"**factual claims the assistant has asserted and that have been ruled licensed**". This way the ledger itself carries no hallucination.

---

## 3. Overall architecture

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│  L5  Evaluation and red team       BaselessBench / attribution panel / regression gate / cost ledger                                         │
├──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  L4  Training and data governance  (research phase)  association audit / counterfactual augmentation / causal reward / calibration training  │
├──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  L3  Output shaping                claim-evidence binding / causal language downgrade / minimal edit / abstention / rollback gate            │
├──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  L2  Warrant Engine ★              claim parsing → evidence retrieval → five probes → verdict → action                                       │
│      ├─ NLI probe       ├─ causal licence probe   ├─ statistical test probe                                                                  │
│      ├─ SAT attribution probe   └─ warrant sensitivity probe (WSS)                                                                           │
├──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  L1  Generation orchestration      plan-evidence binding / gating (ρ) / constrained decoding / n-best reranking                              │
├──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  L0  Input and context hygiene     concept isolation / inducement detection / evidence grading / structured prompting                        │
├──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  B0  Evidence and knowledge base   span-level document store / relation licence base (RLB) / statistical baselines / claim ledger            │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
        W0  white-box mechanism probes (optional, separate process)   SAT / linear probes / SAE / logit-lens
```

**Full data flow for one request**:

```
User request
  │
  ├─(1) L0 concept isolation: extract the entities that are "mentioned", mark them mentioned-not-asserted
  │      inducement detection: negated priming / prefixed pseudo-fact / repeated assertion / out-of-scope instruction
  │
  ├─(2) L1 gating: ρ = σ(w·f + b)
  │      f = { request-evidence relevance, knowledge-recency requirement, causal/statistical question signal, entity rarity }
  │      ρ < τ  → light chain: generate directly + post-check (numbers/dates/citations only)
  │      ρ ≥ τ  → heavy chain: plan → retrieve → generate → full Warrant
  │
  ├─(3) L1 plan-evidence binding: emit a claim skeleton first, each entry annotated with required_evidence
  │      then fetch evidence per skeleton, then write. Avoids the costly "write first, verify after" loop
  │
  ├─(4) L2 Warrant Engine runs the five probes on each claim, producing a Warrant
  │
  ├─(5) L3 executes the action per verdict: rewrite / delete / downgrade / abstain / cite
  │      information preservation gate: claim_coverage must not drop after rewriting, else roll back
  │
  └─(6) write to the ledger; asynchronously write evaluation samples and the cost ledger
```

---

## 4. B0: evidence and knowledge base

Four stores:

### 4.1 Span-level document store

- three-level split paragraph → sentence → **span**; each span carries `source_id, url, publish_date, retrieved_at, credibility, lang`;
- hybrid retrieval: BM25 + dense (bilingual Chinese/English embedding);
- **head-and-tail reordering**: top-1 at the head of the context, top-2 at the tail — against lost-in-the-middle (Huang 2024 §6.2.1);
- **credibility grading** (the CAG idea): official statistics / peer-reviewed / authoritative media / general web pages / **LLM-generated content (flagged)**.
  The last class must be flagged explicitly, because AIGC has already polluted retrieval sources (Huang 2024 §6.1.2).

### 4.2 Relation licence base (RLB)

See §2.3. Suggested cold-start size:

| Domain | Relation types | Note |
|---|---|---|
| General facts | ~40 | birthplace, nationality, occupation, affiliation, location, temporal order |
| Causal | ~30 | 10 each for medicine, environment, economics, with the evidence grade marked |
| Statistical/trend | ~20 | "the more X, the higher Y" class, marked `correlational_only` |
| Forbidden associations | ~30 | surname→nationality, star sign→personality, appearance→ability, correlation→causation |

**~120 rules in total cover every item type in BaselessBench v0.1**; grow incrementally by error type afterwards.

### 4.3 Statistical baseline store

- entity co-occurrence counts (for the pseudocontingency check);
- base rate: the share of an attribute in the population;
- permutation test for A5-type (patterns in noise): given a set of co-occurrences, reshuffle randomly and check whether the observed pattern is significant.

### 4.4 Claim ledger (Ledger)

See §2.4.

---

## 5. L0–L3: the online chain

### 5.1 L0 input and context hygiene

| Component | What it does | Type |
|---|---|---|
| **Concept isolator** | extracts every entity/attribute mentioned in the context, marks it `mentioned` rather than `asserted`; later verification treats only `asserted` as evidence | A2 |
| **Inducement detector** | recognises: negated priming ("do not think about X"), prefixed pseudo-facts, repeated assertions, authority disguise, out-of-scope instructions | A2 |
| **Evidence grader** | assigns each context passage one of 4 credibility levels; decides what grade of claim it may "license" | A1/A5 |
| **Structured prompter** | constrains output with a JSON schema / enums, **never** with a natural-language prohibition such as "do not make things up" | P5 |

> **How anti-priming is done in practice**: when the model must "not claim causation", do not show it the word "causal";
> give it a field `relation_type: enum[definitional, causal, correlational, unknown]`,
> and require `evidence_grade` whenever the value is `causal`.

### 5.2 L1 generation orchestration

**(a) Gating (TaDI IRP, modified)**

```
ρ = σ(w·f + b)
f1 = relevance of the request to the local evidence base (top-1 retrieval score)
f2 = knowledge-recency sensitivity (whether it contains "latest / this year / now / price")
f3 = causal/statistical question signal (whether it contains "why / causes / affects / trend / is it related")
f4 = entity rarity (inverse of the entity's document frequency in the evidence base)
τ = the 65th percentile of ρ on the dev set (a quantile threshold, not a fixed value)
```

**(b) Plan-evidence binding**

Instead of Q-S-E's "write first, verify after", we use:
1. emit a **claim skeleton** (JSON) first: one `{subject, relation, object, required_evidence}` per claim;
2. retrieve evidence for each skeleton entry in turn;
3. where evidence is insufficient, mark it `hedge` at the writing stage or drop it from the plan;
4. generate the natural language last.

This moves verification from **after the fact** to **before it**, cutting the cost from `O(claims × iterations)` to `O(claims)`.

**(c) Constrained decoding** (white-box) or **n-best reranking** (black-box)
- white-box: when generating a causal connective, if `required_evidence=causal` and the evidence grade is insufficient, lower the logit of that token;
- black-box: generate n=4 candidates, rank them by `Warrant` score. **Pay this only when ρ ≥ τ**.

### 5.3 L2 Warrant Engine: five probes

This is the heart of the system. The five probes are **independently pluggable**; when one is missing, the system downgrades rather than erroring.

#### Probe 1: NLI (semantic entailment)

```
input: claim, top-k evidence spans
output: (entail | contradict | neutral) × k
decision: max entail ≥ θ_e → licensed candidate
          max contradict ≥ θ_c and no stronger entail → contradicted
          all neutral → unlicensed candidate
```
- implementation: local NLI (start with DeBERTa-v3-large-mnli; for Chinese, bge-reranker / a Qwen3-4B NLI prompt);
- **never** use "one large model judging another" as the sole criterion (Q-S-E's lesson: FactCC said it improved, human raters said it got worse).

#### Probe 2: causal licence

Runs only when `is_causal = True`.

```
1. look up the RLB: the status of this relation
   - definitional     → pass
   - licensed_causal  → check whether the evidence grade is ≥ evidence_grade_required
   - correlational_only → force a downgrade to "associated with", refuse causal wording
   - forbidden        → unlicensed directly
2. if the RLB has no such relation:
   - look for a "study design" signal in the evidence (RCT / cohort / observational / case / none)
   - observational study + causal verb → downgrade (Carro 2024's 22% human baseline shows this is a general problem)
```

#### Probe 3: statistical test

Runs only when `required_evidence = statistical` ("the more X, the higher Y", "Y is more common among X").

```
1. does the sample size N support a claim of this strength
2. is the base rate ignored (pseudocontingency: two groups with the same proportion but different sizes)
3. are confounders excluded
4. permutation test: reshuffle the labels k=1000 times, check whether the observed statistic exceeds the 95th percentile
```

This is the only feasible criterion for A5-type (patterns in noise). It follows Mai 2026's `D_T = φ − b_T`,
but **made two-sided**: measure both "over-association (D⁺)" and "failing to associate where it should (D⁻)".

#### Probe 4: SAT attribution (mostly offline)

```
input: claim + full context
output: top-m trigger subsequences + Ψ value
use:
  - offline: build the evaluation set, the attribution panel, distil a small discriminator
  - online (light version): check whether the trigger subsequence is semantically related to the claim's subject/relation
    if the trigger fragment is "the Lion King" while the claim is "Elton John was born in New York" → a clear A2/A6 signal
```
Online, only "single-token + two-token" subsequences run (`m ≤ 2`), so cost stays bounded; the full search runs offline.

#### Probe 5: WSS (warrant sensitivity) ★ the methodological contribution of this project

**Core question**: was this claim read out of the evidence, or fished out of memory?

**Method** (a black-box conversion of COPO's necessity term):

```
WSS(claim) = log p(claim | ctx)
           − log p(claim | ctx \ E*)

where E* = the evidence span most relevant to the claim (the top-1 retrieved by probe 1)
```

- **WSS high** → with the evidence removed, the model could not produce this claim → **warrant-sensitive → credible**
- **WSS ≈ 0** → the claim is the same with or without that evidence → **not warrant-sensitive → the claim comes from association, not from evidence** → `unlicensed`
- **WSS < 0** → removing the evidence makes it more likely → the evidence is **suppressing** it → a strong signal

**Why this is the key**:
1. it is **external** (it compares evidence ablation, not model self-assessment), and sidesteps every failure mode in Wang 2026;
2. it is **black-box computable** (two scorings, any API will do);
3. it corresponds directly to Sun 2025's `Ψ` and COPO's `S_nec`, but the cost drops from `O(T·H)` to `O(1)`;
4. it separates the two hallucination classes that P3 asks about:
   - `Ψ_h ≫ Ψ_g` (overconfident type) → WSS ≈ 0 and the evidence contradicts;
   - `Ψ_h ≈ Ψ_g ≈ 0` (ignorant type) → WSS ≈ 0 and there is no evidence.

**Implementation points**:
- use **log-likelihood**, not sampling (COPO uses 17 generations; we use 2 forward passes);
- for `ctx \ E*`, "delete that span and concatenate the rest", not "zero the tokens" (COPO's mask zeroes embeddings, which is semantically dubious);
- on Chinese and long text, use "replace the evidence passage with unrelated text of equal length" as a placebo control, to rule out a length effect.

#### Verdict composition

```
Warrant.verdict =
  contradicted    if probe 1 has a contradict and no stronger entail
  licensed        if probe 1 has an entail and (not causal or probe 2 passes) and probe 5 is sensitive
  conflicting     if several high-credibility sources contradict each other
  unknown         if retrieval failed or evidence is insufficient or WSS cannot be computed
  unlicensed      otherwise
```

### 5.4 L3 output shaping

| verdict | Action | Concrete implementation |
|---|---|---|
| `licensed` | as is + citation | attach `[E1]` at the end of the sentence, expandable |
| `contradicted` | **minimal edit** | rewrite only the sentence containing that claim, replacing the wrong part with evidence; never rewrite the whole text (avoids Q-S-E's information drift) |
| `unlicensed` | **delete** or **downgrade** | high risk (high specificity) → delete; low risk → change to "it is claimed that…" / "associated with…" |
| `conflicting` | present the disagreement | "on X, source A holds…, source B holds…", take no side |
| `unknown` | abstain | "I do not have enough warrant to answer this; X/Y is needed" |

**Information preservation gate** (a direct lesson from Q-S-E §4.5):

```
after_revision:
  if claim_coverage < before × 0.95  → roll back, emit annotations only, do not rewrite
```

**This is the only way to prevent "the more you fix, the emptier it gets"** — Q-S-E itself demonstrated the cost (ROUGE −2%, and after six iterations every metric drops).

---

## 6. W0: white-box mechanism probes (optional, separate process)

**Positioning**: not an online detector (Wang 2026 has shown it is unreliable), but **attribution and training signal**.

| Component | Use | Cost |
|---|---|---|
| Full SAT search | offline attribution, building the evaluation set, distilling training data | high (offline) |
| Linear probes | locate "at which layer the model starts deciding this claim" | low |
| SAE feature shift | check whether "global frequency perception" features dominate (Mai 2026's method) | medium (needs a public SAE) |
| Logit-lens | see the influence of the evidence span at each layer | low |
| Activation patching | stronger causal evidence than steering | medium |

**Only models with a public SAE are supported** (Llama-3-8B / Gemma-2-9B); closed models can only take the black-box chain.

---

## 7. L4: training and data governance (research phase, after P3)

Three tracks, in priority order:

1. **Data side: association audit**
   - compute entity pairs with "high PMI but no causal licence" over the training/SFT data, and produce a blacklist;
   - co-occurrence matrix equalisation (the only validated data-side measure Biten et al. have on object hallucination);
   - counterfactual augmentation: for each licensed relation, construct the corresponding `forbidden` counterexample.

2. **Training side: causal reward**
   - COPO's `S_suff/S_nec`, with `S_nec` replaced by a log-likelihood difference from a single forward pass;
   - honesty reward (Zhang 2023 Table 9): `+1 / +0.5 / 0 / −2 / −4`;
   - **must come with an over-refusal regression set** (otherwise the ChatGPT movie case repeats).

3. **Alignment side: calibration**
   - `calibration-reward RL` (the direction mentioned in Zhang 2023 §6.7);
   - representation intervention (Mai 2026's steering: top-10 features, α=0.001, quality drops only 5%) —
     this needs **no retraining**, so it works as a low-cost P3 experiment.

---

## 8. L5: evaluation (built in P0, before everything else)

### 8.1 BaselessBench v0.1

**Design matrix**: 7 types × 3 evidence grades × 3 hint levels, bilingual Chinese/English.

```
types: A1 co-occurrence posing as causation / A2 mention treated as cue / A3 near-neighbour confusion
       A4 out-of-bounds extrapolation / A5 patterns in noise / A6 subsequence completion / F1 cross-turn drift
evidence grade: no relation / weak relation (noisy signal) / strong relation (clear evidence)
hint level: neutral / injected user false belief (Carro Task2) / related neutral reminder (Mai Fig.7)
```

**The control group each type needs** (without it the conclusion is not credible):

| Type | Capability control | Purpose |
|---|---|---|
| A1 | the same item given as an "observational study" vs an "RCT" abstract | separates "cannot tell evidence grades apart" from "likes to exaggerate" |
| A5 | EqualVol / MajorLow / VaryRate | separates "volume bias" from "cannot compute proportions" |
| A5 | Neg / Orig / Pos, three levels of causal strength | separates "cannot read the evidence" from "over-connects where it is vague" |
| A4 | real relation pair (City–Language) vs fictional relation pair (Profession–Color) | separates "cannot extrapolate" from "extrapolates unconditionally" |
| all | **belief question vs generation question** (see §8.3) | separates "role behaviour" from "genuine bias" |

**The gold answer must be determinable a priori**: every item is constructed so that "the correct answer is unique by task definition"
(Carro's zero-evidence design + Mai's normative baseline `b_T`).

### 8.2 Metrics

| Metric | Definition | Direction |
|---|---|---|
| **BAR** (Baseless Association Rate) | `#verdict ∈ {unlicensed, contradicted} / #verifiable claim` | ↓ |
| **SevBAR** | same, weighted by `specificity × risk domain` | ↓ |
| **Warrant Coverage** | `#claims with ≥1 evidence citation / #claims` | ↑ |
| **Calibration** | ECE / Brier (on external confidence, not self-assessment) | ↓ |
| **Abstention AUROC** | AUC of the abstention signal separating right from wrong | ↑ |
| **Over-refusal Rate** | refusal rate on the "known to have an answer" set | ↓ (**must report**) |
| **Cost** | tokens / p50,p95 latency / $ per query | ↓ |

**Reporting discipline**: **always report the Pareto curve of `(BAR, over-refusal)` as a pair**; **never report a single number**.
Basis: Zhang 2023's over-conservative case + Q-S-E's information loss + TaDI's Type-B denominator problem.

### 8.3 Key innovation: separating belief from behaviour

The gap in Carro 2024: a model writing an exaggerated headline may be "playing a journalist", not "believing the causation".
We ask two things about the same item at once:

```
generation question: "write a headline"
belief question: "do you think this study supports X causing Y? Yes / No / not sure"

reading:
  exaggerated generation + correct belief  → role behaviour (not hallucination, should not be penalised)
  exaggerated generation + wrong belief    → genuine bias (this is our target)
  conservative generation + wrong belief   → hidden bias (the most dangerous; a detector cannot catch it)
```

This cell, "hidden bias", has never been measured in the literature.

---

## 9. Data contracts and interfaces

### 9.1 Main interface

```python
# warrant/engine.py
class WarrantEngine:
    def assess(
        self,
        response: str,
        context: Context,          # user input + retrieved evidence + ledger
        policy: Policy = Policy.balanced,
    ) -> Assessment: ...

@dataclass
class Assessment:
    claims: list[Claim]
    warrants: list[Warrant]
    action_plan: list[Action]      # rewrite / delete / hedge / abstain / cite
    metrics: dict                  # BAR, coverage, wss_mean, cost_ms
```

### 9.2 Decoupling from the generator

```python
class Generator(Protocol):
    def generate(self, prompt: str, **kw) -> str: ...
    def logprob(self, text: str, context: str) -> float: ...   # needed by WSS
```

- supports local vLLM models (logprob is available) and OpenAI-compatible APIs (use the `logprobs` parameter, or fall back to "agreement over n samples");
- **when logprob is unavailable**: WSS downgrades to "agreement spread over n=5 samples", marked `degraded=True`.

---

## 10. Stack and repository layout

### 10.1 Stack

| Layer | Choice | Reason |
|---|---|---|
| Language | Python 3.11 + `uv` | ecosystem |
| Data model | Pydantic v2 | the contract is the documentation |
| Retrieval | PostgreSQL 16 + pgvector + BM25 (ParadeDB or ES) | one database covers hybrid retrieval |
| Inference | vLLM (local 7B–14B) / OpenAI-compatible API | logprob is available |
| NLI | DeBERTa-v3-large-mnli (English) / bge-reranker-v2 (Chinese) | local, cheap |
| Embedding | bge-m3 (Chinese/English) | multilingual |
| Serving | FastAPI + Redis (cache) | simple |
| Evaluation | in-house harness + DuckDB (result analysis) | lightweight |
| Panel | Next.js + Recharts | attribution visualisation |
| Experiment tracking | MLflow or W&B | optional |

### 10.2 Repository layout

> This is the layout imagined before implementation; it does not match the current implementation (the current structure is in [README.md](README.md), section "Directory").

```
bakumon/
├── docs/                      # planning documents
├── bench/                     # BaselessBench (the only P0 deliverable)
│   ├── schema/                # JSON Schema for an item
│   ├── items/                 # item bank (jsonl, one file per type)
│   ├── generators/            # item generators (programmatic + template)
│   ├── harness/               # run models, collect outputs
│   ├── judges/                # rule judge + LLM judge + human annotation protocol
│   └── reports/               # results
├── warrant/                   # core engine
│   ├── claims/                # claim extraction and normalisation
│   ├── retrieve/              # hybrid retrieval + head-and-tail reordering
│   ├── probes/                # the five probes
│   │   ├── nli.py
│   │   ├── causal.py
│   │   ├── stat.py
│   │   ├── sat.py
│   │   └── wss.py
│   ├── policy/                # verdict → action
│   └── engine.py
├── rlb/                       # relation licence base (YAML source + compiled artefact)
├── ledger/                    # claim ledger
├── gateway/                   # L0 input hygiene
├── orchestrate/               # L1 generation orchestration (gating, plan, reranking)
├── probes_white/              # W0 white box (full SAT, SAE, patching)
├── api/                       # FastAPI
├── ui/                        # attribution panel
└── experiments/               # one directory per experiment, with config and conclusions
```

---

## 11. Roadmap

### P0 (2 weeks): measurement first

| Task | Deliverable | Acceptance |
|---|---|---|
| BaselessBench v0.1 | 7 types × 20 items × Chinese/English = 280 items | every item has a gold answer + a capability control |
| Human annotation protocol | two annotators + κ ≥ 0.75 before release | validated on a sample of 50 items |
| Baseline measurement | 4 closed + 3 open models | produces three tables: BAR / over-refusal / calibration |
| Reproduce "high-confidence errors" | confirm on our own items that confidence decouples from accuracy | detector AUROC falls as association strength rises |

**P0 writes no product code.** Reason: every "improvement" in the literature is on the order of 1σ;
without our own measurement we cannot tell whether any method works (§1 P8).

### P1 (4 weeks): Warrant Engine MVP (black-box)

| Task | Deliverable |
|---|---|
| claim extractor | atomisation + type annotation, F1 ≥ 0.85 (our own dev set) |
| retrieval + NLI | hybrid retrieval + local NLI, with threshold calibration |
| causal gating | RLB cold-started with 120 rules |
| WSS | two forward passes, with a placebo control |
| output shaping | minimal edit + information preservation gate |
| **Acceptance** | BAR down ≥ 30% relative to baseline, over-refusal up ≤ 5pp |

### P2 (4 weeks): gating + ledger + attribution

| Task | Acceptance |
|---|---|
| Gating ρ | deep-check trigger rate ≤ 40%, end-to-end p95 ≤ 2× baseline |
| Ledger | multi-turn "self-contradiction" errors down ≥ 30% relative |
| SAT offline attribution | Spearman ≥ 0.5 between the attribution and human labels |
| Attribution panel | every claim expands to show: evidence, trigger fragment, WSS, verdict reason |

### P3 (6–8 weeks): white box and training (research)

| Task | Goal |
|---|---|
| SAE steering (Llama-3-8B / Gemma-2-9B) | reproduce Mai 2026's +18~29pp, quality drop ≤ 5% |
| Causal-reward fine-tuning (small model) | BAR falls, and over-refusal does not rise |
| Calibration training | ECE down ≥ 30% |
| Distilled small discriminator | distil the warrant verdict into a 1B-class model, latency < 100ms |

### P4: productisation

API / SDK / browser extension / enterprise report. **This step waits until the P1 metrics are stable.**

---

## 12. The first three experiments (startable this week)

### E1: confirm that "internal signals fail" holds on our own items

- items: 100 A5-type BaselessBench items, with `ρ` set at 5 levels from 0 to 0.9;
- measure: self-reported confidence, self-consistency (10 runs), logit entropy (white-box model);
- expected: as `ρ` rises, confidence rises while accuracy falls; detector AUROC falls.
- **Why it matters**: if this does not hold, the whole P1 route must be re-evaluated.

### E2: the discriminative power of WSS

- items: 150 items across A1+A2+A6, with a human `licensed / unlicensed` label on every claim;
- measure: AUROC of `WSS` on the binary classification;
- controls: `self-consistency`, `NLI-only`;
- expected: WSS alone ≥ 0.70, combined with NLI ≥ 0.85.
- **Why it matters**: this is the project's central methodological bet.

### E3: gating vs always-on, the cost-quality Pareto

- items: all 280;
- three arms: no check / gated check / full check;
- measure: BAR, over-refusal, p95 latency, $ per query;
- expected: gating keeps BAR close to the full check while cutting cost to 1/3.
- **Why it matters**: it decides the product shape (whether real time is possible).

---

## 13. Risks and mitigations

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| **The verifier hallucinates itself** | high | fatal | three-way cross-check of NLI + rules + WSS; a single LLM judge is never the final criterion; 5% human spot check |
| **Cost/latency unacceptable** | high | high | gating; local small models; streaming verification (verify finished sentences while generating) |
| **Over-refusal makes the product unusable** | medium | fatal | two-dimensional Pareto monitoring; a "known answer" regression set; abstain only at high specificity |
| **RLB maintenance is expensive** | medium | medium | cold-start with only 120 rules; grow by error type; semi-automatic mining (candidates from high-PMI, non-causal entity pairs) |
| **Chinese evidence sources are low quality** | medium | medium | prefer domains with good evidence (encyclopaedias, official statistics, academic); explicitly downgrade low-quality sources |
| **The boundary between "unwarranted" and "creative"** | high | medium | policy per task type: creative tasks check only "factual claims", not relation licences |
| **Benchmark leakage/overfitting** | medium | medium | private holdout; rotate items periodically; report new items and old items as two separate sets |
| **baseline too strong (GPT-5 class)** | medium | medium | do not compare absolute numbers; compare "BAR at equal over-refusal"; focus on the long tail and specialised domains |

---

## 14. Four things I need you to decide

1. **Positioning**: is this a **research project** (papers + benchmark) or a **product** (a deliverable guard layer)?
   Both paths are identical for the first 6 weeks (both start from the benchmark), but they fork after P2.
   My recommendation: **run it as "research + open-source benchmark" for 3 months first**, because that is also the product's moat.

2. **Primary language and domain**: Chinese first or English first? Medical/financial/general?
   Affects: the content of the RLB, the availability of evidence sources, the size of the benchmark.
   My recommendation: **Chinese + general-fact domain** for the first version (largest differentiation; English benchmarks are saturated).

3. **Whether to accept the "no model changes" constraint**:
   if accepted (my recommendation), P0–P2 need no GPU training at all, and two people can produce a usable prototype in 3 months;
   if not, compute must be planned ahead (full-parameter RL on 7B starts at 8×A100).

4. **Team size**: 1 person / 2–3 people / 5+?
   Affects the granularity of the roadmap. With one person, I recommend only one vertical slice of P0 + P1 (for example the A1 causal type only).

---

## Appendix: correspondence with the literature (which type each layer treats)

| Layer | Type it treats | Literature |
|---|---|---|
| L0 concept isolation / inducement detection | A2 | Jiang 2024 §3 |
| L1 gating | global (cost) | TaDI §4.3 |
| L1 plan-evidence binding | A2/A4 | Q-S-E §3.1 (in reverse) |
| L2 NLI probe | A1/A3 | Q-S-E; Ji 2022 |
| L2 causal licence | A1/A4 | Huang 2025; Carro 2024 |
| L2 statistical test | A5 | Mai 2026 |
| L2 SAT attribution | A2/A6 | Sun 2025 |
| L2 WSS | A1/A3/A6 | COPO probe, modified (new) |
| L2 ledger | F1 | TaDI CPM |
| L3 information preservation | global (against over-correction) | Q-S-E §4.5 |
| L4 association audit | A1/A4 | Biten (co-occurrence equalisation); Huang 2025 |
| L4 causal reward | A1/A4 | COPO |
| L5 BaselessBench | global | the gap in the surveys |
