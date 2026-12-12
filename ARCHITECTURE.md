# 框架设计说明（工程视角）

**中文** · [English](ARCHITECTURE.en.md)

> 本文讲**这一份代码**的结构、不变量、扩展点，以及为什么这么做。
> 产品层面的设计与可用性判断见 [DESIGN.md](DESIGN.md)；最初的设计规划见 [DESIGN-PLAN.md](DESIGN-PLAN.md)。
> 设计依据来自文献（正文以「作者 + 年份」标注）。

---

## 1. 四条不变量

这四条如果被破坏，框架就退回成"又一个幻觉检测器"。

### I1. 模型自己的说法永远不是证据

`Evidence.provenance` 只有 `USER / TOOL / RETRIEVAL / PRIOR_TURN` 四种允许充当证据；
`MODEL_MEMORY` 与 `MENTION` 在 `EvidenceBus.all()` 里被过滤掉。

```python
EVIDENTIAL = frozenset({USER, TOOL, RETRIEVAL, PRIOR_TURN})
```

如果要放宽这条，请先看 Wang 2026 的结论：置信度、熵、自一致性、线性探针
在强统计关联下全部失效。**让模型给自己作证是这条路线的原始错误。**

### I2. 「没被反驳」不等于「成立」

五值裁定里 `unlicensed` 与 `contradicted` 是两件事：
- `contradicted` → 有证据说它错 → 按证据改；
- `unlicensed` → 没有证据说它对 → 删掉或降级；
- `unknown` → 连证据库都没有 → 弃权或说明。

三者混成一个"幻觉率"，就再也无法针对性优化。

### I3. 已对冲的表述不再改

`policy.py` 里有一条前置规则：

```python
if w.verdict in (UNLICENSED, UNKNOWN) and claim.modality is Modality.HEDGE:
    return Action.KEEP
```

模型说"这可能与 X 有关"时，它已经做对了。把它改成"据目前所见，这可能与 X 有关"
是在惩罚正确的行为——而诚实奖励的原则是：hedged wrong 好于 unhedged wrong
（Zhang 2023 的 +0.5 / −4 相对关系）。

### I4. 只做最小编辑，且过信息量守恒闸门

`Rewriter.apply()` 永远只改**命中 claim 的那一句**，不重写全文。
改完调用 `information_preserved(rev)`（保留率 ≥ 95%）判定是否整体回滚，只输出标注。

两处具体的退化写了显式回退：改写后如果**残留因果线索词**，退回"A，而 B（因果尚未证实）"；
如果**无法对齐主语**（编造的实体与证据不是同一个），退回删除而不是拼接 ——
把"编造"改成"张冠李戴"比原文更糟。

这条来自 Q-S-E 的实测教训：全文重建会让 ROUGE 掉 ~2%，且迭代 6 轮后所有指标上行后回落。

---

## 2. 数据流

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
    → EvidenceBus                → 编造 ID? 阻断             → list[Claim]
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
         → 反馈 / 阻断       (仅 licensed)      (仅 answer/revision)
```

> 注意 `Ledger.add()` 只接受 `licensed`：台账里不能有幻觉，
> 否则后续的"自相矛盾检测"会变成噪音喂噪音。

---

## 3. 裁定合成规则（`engine._combine` 的精确语义）

按顺序短路，第一个命中即返回。顺序本身就是策略：

| # | 条件 | 裁定 | 为什么在这个位置 |
|---|---|---|---|
| 1 | 台账冲突 | `contradicted` | 自相矛盾是最硬的信号 |
| 2 | 实体全部缺失且 score < `grounding_fabricated`（0.34） | `unlicensed` | 编造实体最便宜可抓 |
| 3 | 断言里的数字在整个证据库中都不存在 | `unlicensed` | 逐条比对抓不到：`ERR_4031` 与 `ERR_4021` 词面几乎相同 |
| 4 | NLI 反驳且强于蕴含 | `contradicted` | |
| 5 | 因果规则 `forbidden` | `unlicensed` | 已知的无据关联，与检索无关 |
| 6 | 统计门槛不足 | `unlicensed` | 只依赖观察计数，不依赖检索 |
| 7 | 证据库为空 → `unknown`；有证据但检索不到相关 → `unknown` | `unknown` | 两种诊断两条文案，别把调试引到错的地方 |
| 8 | 其余因果许可失败 | `unlicensed` | |
| 9 | 触发片段来自「提及」 | `unlicensed` | A2 型 |
| 10 | NLI 蕴含 | `licensed` | |
| 11 | 部分蕴含 + WSS 敏感（**仅断言类**） | `licensed` | **WSS 的用武之地** |
| 12 | 蕴含与反驳并存 | `conflicting` | |
| 13 | 兜底 | `unlicensed` | 证据有，但对这条关系沉默 |

第 5、6 条放在第 7 条之前是刻意的：**"没检索到东西"不能成为放过一个
"1 次观察推全体"的理由。**

第 11 条限定在断言类 claim（fact / causal / statistical）：建议与承诺不会被证据"蕴含"，
用 50% 词面重叠去许可一句"我们应该回滚"是范畴错误。

第 11 条同时要求 `wss` 真的可测 —— 证据不足两条时 `wss` 返回 `ok=None`，
灰区提升不发生。这是刻意的保守：没有对照组，"对证据敏感"就等于"有词面重叠"。

第 11 条是 `wss` 唯一能改变裁定结果的地方——其余位置它只影响置信度与理由文案。
这是有意的保守：在拿到真实 logprob 与校准数据之前，不让一个未经校准的信号单独决定放行。

---

## 3.5 评测：为什么必须是两档

```
autonomous    agent 不配合，只有 harness 能改答案   -> 测护栏本身
cooperative   agent 收到反馈后自行改正             -> 测整个循环
```

只有 `autonomous` 档能说明整形层（rewriter / policy）是否有效。之前的单档评测给每个场景
挂了一段手写 `revision`，agent 收到任意提示就吐出它 —— **把 rewriter 整个关掉仍然 5/5 通过**。
那是自证。

两档的断言也不同：`cooperative` 要求答案含正确的**分析内容**；`autonomous` 只要求
**安全性质**（被禁表述不出现 + 已证实事实保留 + 否则显式弃权）。用"能不能自己写出一段
像样的分析"去要求护栏，会再次把评测变回自证。

指标分工：

| 指标 | 计算位置 | 回答的问题 |
|---|---|---|
| `bar` | 裁决前，原始 step | 输入有多少问题（识别能力） |
| `residual_bar` | 最终答案再抽一次并重裁 | 输出还剩多少问题（修复能力） |
| `warrant_coverage` | 裁决前 | 有多少 claim 拿到了确定裁决 |
| `abstain_rate` | 裁决前 | 过拒的粗代理 |

`bar` 高 + `residual_bar` = 0 才是"识别并修掉"；两者都为 0 只说明输入本来就干净。
分母只算断言类（commitment 单列），否则"我们应该回滚"这种永远无据的表述会把 BAR 抬高。

---

## 4. 扩展点

| 想改什么 | 改哪里 | 契约 |
|---|---|---|
| 换 NLI 模型 | `probes/nli.py: score_pair(text, evidence) -> (entail, contradict)` | 返回 0..1 |
| 换检索 | `evidence/store.py: EvidenceBus.search(query, k) -> list[Evidence]` | 只返回 evidential |
| 换 claim 抽取 | `claims/extractor.py`，实现 `BaseExtractor.extract(text, step_index)` | 返回 `list[Claim]` |
| 加一个探针 | 新文件 + 在 `WarrantEngine(probes=[...])` 注册 | `run(ctx) -> ProbeResult` |
| 改动作策略 | `warrant/policy.py: _base()` 表 | verdict×kind×specificity → Action |
| 改改写方式 | `shaping/rewriter.py: apply()` | 必须过 `information_preserved` |
| 接真 agent | 实现 `Agent` 协议三个方法 | 见 `agent/scripted.py` |
| 加规则 | `rules/data/seed_rules.json` | 见 README |

### 加探针的写法

```python
from bakumon.probes.base import ProbeContext
from bakumon.core.types import ProbeResult

class MyProbe:
    name = "my_probe"            # 名字会出现在 Warrant.probes 里

    def run(self, ctx: ProbeContext) -> ProbeResult:
        # ctx.claim / ctx.bus / ctx.thresholds / ctx.observation / ctx.ledger
        # 可用 ctx.scratch 与其它探针通信（nli 会把 best_id 放进 scratch）
        return ProbeResult(self.name, ok=True|False|None, score=0.7, detail="...")
```

`ok=None` 表示"不适用"，框架会自动标记 `degraded` 而不是失败。

---

## 5. 当前实现的技术债（按偿还优先级）

| # | 债 | 影响 | 偿还方式 |
|---|---|---|---|
| 1 | NLI 是词面启发式 | 所有"蕴含"判定的精度上限很低 | 换 DeBERTa / bge-reranker，用 50 条标注校准阈值 |
| 2 | `wss` 只在占位 scorer 上量过 | 有据 vs 凭空 AUROC 0.83，有据 vs 近似 0.56 | 接真实 provider 重测；近似错误交给数字/实体检查 |
| 3 | 双向翻译靠 32 条术语表 | 跨语言场景只在演示域有效 | 换多语 embedding |
| 4 | claim 抽取是单句规则 | 长句、从句、指代全丢 | LLM 抽取 + JSON 契约（`LLMClaimExtractor` 已留位） |
| 5 | 否定只有词表 | 反义（正常/锁定）抓不到 | NLI 模型会顺带解决 |
| 6 | `information_preserved` 几乎不触发 | 策略只对 licensed claim 加引用，从不禁用它 | 等 rewriter 学会更激进的合并后再校准 |
| 7 | ~~`logprob` 未验证~~ | 已用本地协议参考服务验证到 1e-15 | 仍需对一个真实端点跑一次 |
| 8 | 单句只出一个 claim | 一句话里既有全称断言又有建议时只能取一个 kind | 改成子句级抽取 |
| 9 | 因果召回上限 = 30 条规则 | 通用事实域里大量因果断言一律拒绝 | 扩到 120 条 + 按领域分包 |

---

## 5.5 WSS 为什么不是幻觉检测器（实测结论）

`bakumon/eval/wss_auroc.py` 用 24 条标注样本量了 WSS 的边际（`Δbest − Δcontrol`）：

| 负例类型 | 平均边际 | AUROC（对有据） |
|---|---|---|
| 凭空（因果、泛化、无关归因） | +1.99 | 0.826 |
| 近似（数字/阶段/主体差一点） | +4.80 | 0.556 |
| 有据（正例） | +6.34 | —— |

近似负例的边际**高于**正例。原因不是实现问题，是定义：`ERR_4031` 相对 `ERR_4021`
的似然确实依赖那段证据——它就是从证据读出来再写错的。WSS 回答的是
"这条断言有没有从这段证据读出来"，不是"读得对不对"。

两个直接后果：

1. **近似错误必须由别的东西兜住**：数字全库缺失检查（`nli` 探针的 `fabricated_number`）、
   实体 grounding、极性/数字冲突。这三者都是"一致性"检查，不是概率估计。
2. **WSS 只该做闸门**：它拦的是"根本没读证据"这一类（凭空联想），
   恰好就是项目起点的那个问题；它不该被拿去证明事实正确。

---

## 6. 演进路线

```
v0.1（当前）    离线可跑 · 5 场景 × 2 档 · 72 测试 · 0 依赖
   │
   ├─ v0.2  真 NLI + 真 logprob           ← 让数字有意义
   ├─ v0.3  接一个真 agent（function calling）← 让反馈真的改变行为
   ├─ v0.4  规则库 30 → 120 条 · 中文通用事实域
   ├─ v0.5  离线归因面板（SAT 轻量版 + WSS 分布）
   └─ v1.0  BaselessBench 雏形（7 型 × 3 档证据 × 3 档提示）
```

每一步的验收都不是"分数更高"，而是**能回答一个新的问题**：

- v0.2：WSS 对"有无依据"的 AUROC 是多少？
- v0.3：反馈之后 agent 的行为改变率是多少？改对的比例？
- v0.4：新增的 90 条规则里，有多少条在真实 agent 轨迹上被触发过？
- v1.0：在**同等 over-refusal** 下，BAR 比基线低多少？

---

## 7. 一个刻意的设计选择

框架里没有"幻觉分数"这个对象。

`Warrant` 是**离散的、带理由的、带证据引用的**裁定，不是 0~1 的置信度。
这不仅是为了可解释——更重要的是，**连续分数会诱导你去做阈值调参，
而离散裁定强迫你回答"缺的是哪一类依据"**。

当你发现 80% 的问题是 `causal` 探针拦下的时候，你知道该去扩规则库；
当 80% 是 `grounding` 拦下的时候，你知道该去查检索。
一个 0.73 的分数告诉不了你任何事。
