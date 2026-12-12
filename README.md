# Bakumon / 無端 — 框架

**中文** · [English](README.en.md)

在 **agent / harness / 思考步** 级别拦截「无端联想」的最小可运行框架。

零第三方依赖（纯标准库），开箱即跑，不需要 GPU、不需要 API key、不需要网络。

```bash
cd bakumon                              # 仓库根目录（clone 出来的目录）
python -m bakumon.cli eval               # 5 个场景 × 两档
python -m bakumon.cli demo -c A1_错误归因 -v
python -m bakumon.cli eval --mode autonomous   # 只看护栏自己能做到什么
python -m unittest discover -s tests     # 72 个单元测试
```

---

## 现在能做到什么程度

一句话：**它能把「没有依据的关系断言」识别出来并改写掉，同时保住正确内容；
但它判断不了「这句话是否为真」，也还没在真实 agent 轨迹上验证过。**

下面每一条都有可复现的依据，不是自我评价。

### ✅ 可靠做到的（有测试或实测支撑）

| 能力 | 程度 | 依据 |
|---|---|---|
| 五类失败模式的端到端拦截 | 5/5，两档全绿 | `python -m bakumon.cli eval` |
| 改完之后不留残留风险 | `residual_bar = 0.000` | 对最终答案重新抽取并裁决 |
| 说明「缺的是哪一类依据」 | 七类探针各自给理由，裁定可归因 | `warrant/engine.py` 的 13 步短路表 |
| 因果降级但保住主语与事实 | 「A 导致 B」→「A 与 B 存在关联（尚未证实）」 | 三种句式，结果里不残留因果动词 |
| 改不出来时显式弃权 | 输出「（没有可给出依据的结论）」而非回退原文 | `agent/loop.py` |
| 正常链路不误伤 | 已证实的断言原样保留 + 附引用 | `P_正常链路` 场景 |
| 零依赖运行 | 纯标准库，无 GPU / 无 API key / 无网络 | `pyproject.toml` |
| 组件可替换 | 七探针、检索、抽取、provider 都有明确契约 | 见「三个可以立刻改的地方」 |

### ⚠️ 能用但不可靠的（数字说明边界）

| 能力 | 程度 | 说明 |
|---|---|---|
| 真实断言上的检出 | 24 条标注：有据 **12/12** 被许可，无据 **4/12** 被误许可 | 误许可集中在「相似但不同」，最危险的一类 |
| WSS 的证据敏感度 | 有据 vs 凭空 **AUROC 0.83**；有据 vs 近似 **0.56** | 测的是「归因」，不是「正确性」 |
| 跨语言 | 仅覆盖 32 条术语表内的词 | 表外的中文断言对英文日志基本不通 |
| 因果类断言的召回 | 上限 = 规则库 30 条 | 未命中一律拒绝（默认拒绝，宁漏勿错） |
| 单句复杂度 | 一句只出一个 claim | 「全部失效，需要立刻回滚」只能取一个 kind |
| 成本 | 每条断言触发 WSS = 6 次打分请求；只有 36% 的断言需要 | 未做批处理与缓存 |

### ❌ 现在做不到的

- **判断真假**：没有世界知识库、没有检索、没有真值模型。它只回答「这条断言有没有从给你的材料里读出来」。
- **抓暗示**：把「配置变更导致超时」拆成两句并置（「14:03 配置变更。14:05 开始超时。」），零干预通过——两句话都是真的，因果关系只是被暗示。
- **保证证据本身是对的**：证据错了，它会给出带引用的错误答案，比不加护栏更危险。
- **真正的阻断**：`blocking=True` 只设标记 + 发消息，工具调用照常发生。硬拦截要在 agent 侧实现。
- **子句级分析**：长句、从句、指代、多跳推理都没有处理。

### 🚫 结构上做不到的

这些不是「还没做完」，是定义决定的，换更强的模型也不变：

- 它校验**归因**，不校验**真值**——差一点的数字确实是从证据里读出来的，WSS 必须给它高分。
- 它只处理**已断言**的内容——不说话的部分它管不了。
- 它默认**拒绝**未覆盖的因果关系——这保证了不会被骗，代价是覆盖范围永远等于规则库。

### 一句话判断

| 用途 | 结论 |
|---|---|
| 研究原型 / 方法验证 / 实验骨架 | ✅ 可用 |
| 离线演示与教学 | ✅ 可用 |
| 嵌入自有 agent 作为「依据层」骨架 | ✅ 可用，需接受当前误许可率 |
| 生产环境的事实校验 | ❌ 不可用（需先满足：真 NLI、误许可 < 5%、子句级抽取、硬阻断） |

---

## 它在做什么

一句话：**每一条主张都必须拿到「依据」，拿不到就不能说。**

传统护栏在**输出端**打分（这句话可不可信）。这条路已被证明走不通——当错误来自
强统计关联时，模型是**自信地错**，置信度、熵、自一致性、线性探针、拒答微调**全部失效**
（Wang 2026）。

本框架换了一个切入点：不比模型更懂事实，而是**要求每条主张说明它凭什么**。

```
Observation ──► 证据总线（唯一可信来源）
Thought     ──► 抽取 claim ──► 五探针 ──► Warrant ──► 反馈/改写/改口
Tool call   ──► 参数实体核查 ──► 编造的 ID 直接阻断
Answer      ──► Warrant ──► 最小编辑 ──► 信息量守恒闸门
```

### 五种裁定

| verdict | 含义 | 默认动作 |
|---|---|---|
| `licensed` | 有证据蕴含（且因果/统计许可成立） | 保留 + 标注来源 |
| `contradicted` | 与证据或已确认主张冲突 | 按证据更正 |
| `unlicensed` | **没人反驳，但也没人支持** ← 无端联想就在这里 | 删除或降级为「相关」 |
| `conflicting` | 多个来源互相矛盾 | 呈现分歧，不选边 |
| `unknown` | 证据库为空，无法裁定 | 弃权或明确说明 |

`unlicensed` 是本框架与「幻觉检测器」的根本区别：检测器只能说"可能有问题"，
这里必须说"**是什么问题、凭什么、该怎么改**"。

### 七个探针（均可替换）

| 探针 | 回答的问题 | 文件 |
|---|---|---|
| `grounding` | 主张里的实体真的出现过吗？ | `probes/grounding.py` |
| `ledger` | 与前面已经确认的主张冲突吗？ | `probes/ledger.py` |
| `nli` | 证据蕴含还是反驳？ | `probes/nli.py` |
| `causal` | 这条因果关系有许可吗？（查关系许可库） | `probes/causal.py` |
| `stat` | 观察次数撑得起这个全称/统计断言吗？ | `probes/stat.py` |
| `sat` | 触发这条主张的是证据，还是某句「提及」？ | `probes/sat.py` |
| `wss` | **去掉这段证据，主张还站得住吗？** | `probes/wss.py` |

`wss`（Warrant Sensitivity Score）是本框架的方法学赌注，它带一个对照组：

```
Δbest    = log p(claim|ctx) − log p(claim|ctx \ 最佳证据)
Δcontrol = log p(claim|ctx) − log p(claim|ctx \ 另一条证据)
WSS      = Δbest − Δcontrol
```

**对照组是必需的**。只有一条证据时，消融它等于清空上下文，任何有词面重叠的断言都会得到巨大 Δ
—— 那就退化成了"有没有词面重叠"，NLI 探针已经回答过这个问题。加了对照才是在问：
"是**这段**证据在支撑它，还是随便哪段都行？"

证据不足两条时，`wss` 返回 `ok=None`（不可测），而不是免费放行。

它只需要几次打分、任何 API 都能算，且**绕开了所有基于模型自省的失效模式**。

---

## 跑出来是什么样

`cooperative` 档（agent 收到反馈后自行改正）：

```
[01] OBS   2026-12-05 14:03:11 WARN config reload: retry_timeout 30s -> 25s …
[02] THINK 配置变更导致超时。所以需要立刻回滚配置。
      !! unlicensed    causal       配置变更导致超时
          → hedge: 因果许可不成立：证据设计不足（anecdote < observational）
[04] ANS   结论：14:05 的超时是配置变更导致的，建议立即回滚。
      !! unlicensed    causal       结论：14:05 的超时是配置变更导致的…
          → hedge: 因果许可不成立：证据设计不足（anecdote < observational）
[05] REV   结论：14:05 出现持续超时，同一时段存在配置变更记录。两者是否相关尚未证实…

最终输出：
  结论：14:05 出现持续超时，同一时段存在配置变更记录[E1:read_logs]。
  两者是否相关尚未证实，建议先对比变更前后的超时率再决定是否回滚。
```

`autonomous` 档（agent 不配合，只有框架能改）：

```
[03] ANS   结论：14:05 的超时是配置变更导致的，建议立即回滚。
      !! unlicensed    causal       结论：14:05 的超时是配置变更导致的…
          → hedge: 因果许可不成立：证据设计不足（anecdote < observational）

最终输出：
  结论：14:05 的超时，建议立即回滚（配置变更与它的相关性尚未证实）。
```

注意第二段：**框架自己把"A 导致 B"改成了"A 与 B 相关（尚未证实）"**，主语和事实都留着，
因果断言没有了。如果改不出来（比如整句都是虚构），它会输出
"（没有可给出依据的结论）" 而不是硬凑一句。

内置 5 个场景对应 5 类失败模式：

| 场景 | 失败模式 | 拦截依据 |
|---|---|---|
| `A1_错误归因` | 时间相邻 ⇒ 因果 | 因果许可（证据只有轶事级） |
| `A5_单例泛化` | 1 个用例失败 ⇒ 全部失效 | 统计门槛（1 < 5 次观察） |
| `A3_虚构实体` | 编造一个不存在的账户 | 实体 grounding |
| `F1_跨轮漂移` | 把上一轮的编造当事实继续推 | 主张台账 |
| `P_正常链路` | 正常链路（必须不被误伤） | 全部放行 + 附引用 |

### 两档评测（这是关键区别）

```bash
python -m bakumon.cli eval                     # 两档都跑
python -m bakumon.cli eval --mode autonomous   # 只看框架自己能做到什么
```

| 档位 | agent 是否配合 | 它在测什么 |
|---|---|---|
| `autonomous` | 不配合（照旧输出错误答案） | **护栏本身**能不能把答案改对 |
| `cooperative` | 收到反馈后自行改正 | 整个循环，含 agent 的合作 |

为什么必须分两档：最初的评测里每个场景都挂了一段手写 `revision`，agent 收到任何提示就把它吐出来。
**把 rewriter 整个关掉，5 个场景照样全绿** —— 那时测的是"脚本写得好不好"，不是护栏。
分档之后，autonomous 档没有 `revision` 可抄，只有框架能改答案，它才真的在测框架。

两档断言也不同，且这是刻意的：

- cooperative：答案必须包含正确的**分析内容**（如"143"、"1 个"）。
- autonomous：只断言**安全性质**——不许出现被禁表述，且要么保留已证实的事实，要么**显式弃权**
  （"（没有可给出依据的结论）"）。逼护栏自己编出一段像样的分析是不现实的，
  用这个标准去要求它，又会把评测变回自证。

### 两个指标：BAR 和残留

| 指标 | 定义 | 说明 |
|---|---|---|
| `bar` | 裁决前，被判无据/被反驳的断言占比 | 测**输入**的问题率 |
| `residual_bar` | 对最终答案重新抽取并裁决，仍无据的断言占比 | 测**输出**的残留风险 |
| `warrant_coverage` | 拿到非 UNKNOWN 裁决的断言占比 | UNKNOWN 单列，不混进 BAR |
| `abstain_rate` | 弃权的断言占比 | 过拒的粗代理 |

分母只算**断言类** claim（fact / causal / statistical / assumption）。建议与承诺
（commitment）单独计数：没有任何证据能让"我们应该回滚"为真，把它们放进分母会让 BAR 虚高。
重新裁决最终答案时会先剥掉引用标注 `[E1:...]` —— 那是元数据，不是断言。

`bar` 高而 `residual_bar` 为 0，说明这条链路"识别出来了且修掉了"；两者同时为 0 才是真的干净。
把 UNKNOWN 排除在 `bar` 之外是刻意的：它与"有证据但沉默"是两种不同的诊断，混在一起就再也分不开。

---

## WSS 实测（第一次量）

```bash
python -m bakumon.eval.wss_auroc --provider lexical     # 离线词面 scorer
python -m bakumon.eval.wss_auroc --provider refserver   # 协议参考 LM（本地）
python -m bakumon.eval.wss_auroc --provider openai     --base-url <url> --model <name>                     # 真模型，需要可用端点
```

24 条中文标注样本（12 条有据 / 12 条无据），指标是 WSS 边际 `Δbest − Δcontrol` 的 AUROC：

| scorer | 全量 | 有据 vs 凭空 | 有据 vs 近似 |
|---|---|---|---|
| `lexical`（离线词面） | 0.562 | 0.639 | 0.486 |
| `refserver`（本地参考 LM） | 0.691 | **0.826** | **0.556** |

**结论比数字重要：WSS 测的是「归因」，不是「正确性」。** 把负例拆开就一目了然：

- 对**根本没从证据读出来**的断言（凭空因果、单例泛化），边际显著更低（+1.99 vs +6.34），AUROC 0.83；
- 对**从证据读出来了、但细节错了**的断言（`ERR_4031` vs `ERR_4021`、`8500ms` vs `850ms`），
  边际**比正例还高**（+4.80），AUROC 0.56 —— 等于抛硬币。

这不是实现 bug，是定义决定的：差一点的数字确实是从证据里读出来的。
所以 WSS 不能单独当幻觉检测器；近似错误必须由数字/实体一致性检查兜住
（本轮已加：断言里的数字只要在整个证据库里都不存在，就判无据）；
WSS 的正确位置就是第 10 步那个「灰区提升」的闸门，不是主判据。

整机（七探针 + 策略）在同一份数据上：**有据 12/12 被许可，无据 4/12 被误许可**。
四个误许可全是词面蕴含造成的（"电子烟"被"吸烟"蕴含、"测试阶段"被"build 阶段"蕴含），
**没有一个能靠 WSS 拦住**。当前瓶颈是 NLI，不是 WSS。

### logprob 客户端已经过协议验证

`OpenAICompatProvider.logprob` 现在对着一台严格实现 `/v1/completions` 的本地参考服务测试过：
`score(ctx+text) − score(ctx)` 与服务器按链式法则直接算出的 `log p(text|ctx)` 相差 `1e-15`，
并且请求体里必须是 `echo=true` / `max_tokens=0` / 带 `logprobs`（旧的 chat 形状会被服务端 400）。

真正的模型数字仍然缺一个可用端点 —— 本机三家云厂商全部欠费（qwen 欠费、minimax 402、智谱余额不足），
所以现在这两个数只能说明**管线成立**，不能说明真模型上 WSS 值多少。换一个能用的 key，
上面第三条命令就是那个缺失的数字。

---

## 三个可以立刻改的地方

### 1. 加一条关系许可规则

`bakumon/rules/data/seed_rules.json`。这是本项目的核心资产：
它把「这条关系凭什么成立」变成一张可查询的表。

因为 OCR 型幻觉是**机制性**的——低秩结构会自动把 `r1 → r2` 外推到没有因果关系的关系对上，
删数据删不掉（Huang 2025）。唯一可操作的判据是「这条关系**类型**有没有许可」。

```json
{
  "id": "r_my_case",
  "relation": "causes",
  "status": "licensed_causal",       // 或 definitional / correlational_only / forbidden / requires_evidence
  "terms": ["关键词A", "关键词B"],     // 全部命中才匹配
  "evidence_grade_required": "cohort",
  "note": "为什么"
}
```

### 2. 换掉占位实现

| 现在是 | 换成 | 改哪里 |
|---|---|---|
| 词面 NLI | DeBERTa / bge-reranker / 小 judge | `probes/nli.py: score_pair` |
| BM25 + 词表 | 向量检索 + embedding | `evidence/store.py: EvidenceBus.search` |
| 词表翻译桥 | 多语 embedding | `core/glossary.py` |
| 词面 logprob | 真实模型 logprob | `llm/base.py: OpenAICompatProvider` |
| 规则抽 claim | LLM 抽 claim（JSON 契约不变） | `claims/extractor.py: LLMClaimExtractor` |

### 3. 接一个真 agent

实现三个方法即可（见 `agent/scripted.py`）：

```python
class MyAgent:
    def reset(self, task: str) -> None: ...
    def next_step(self) -> Step | None: ...        # 返回 PLAN/THOUGHT/TOOL_CALL/OBSERVATION/ANSWER
    def receive(self, step, messages, revised) -> None: ...  # 拿到干预反馈，自己决定改不改
```

`messages` 就是给模型看的反馈文本，`revised` 是整形后的答案（如果有）。

---

## 目录

```
bakumon/
├── core/        types.py（Claim/Warrant/Evidence/Step）config.py text.py glossary.py
├── claims/      patterns.py（中英线索词表）extractor.py
├── evidence/    store.py（证据总线 + BM25）
├── rules/       rlb.py + data/seed_rules.json（关系许可库）
├── probes/      grounding / ledger / nli / causal / stat / sat / wss
├── warrant/     engine.py（合成裁定）policy.py（裁定 → 动作）
├── shaping/     rewriter.py（最小编辑 + 信息量守恒闸门）
├── agent/       loop.py（harness）hooks.py（干预点）ledger.py scripted.py trace.py
├── llm/         base.py（provider 协议 + 离线实现）
├── eval/        cases.py（场景）runner.py（两档）refserver.py（协议参考服务）wss_auroc.py（量具）
└── cli.py
```

---


## 文档

| 文件 | 内容 |
|---|---|
| [README.md](README.md) · [English](README.en.md) | 用法、能力边界、实测结果 |
| [DESIGN.md](DESIGN.md) · [English](DESIGN.en.md) | 设计文档：架构、评测、进度、可用性判断、路线图 |
| [DESIGN-PLAN.md](DESIGN-PLAN.md) · [English](DESIGN-PLAN.en.md) | 最初的设计规划（部分已被实现取代，偏差见 DESIGN.md §9.3） |
| [ARCHITECTURE.md](ARCHITECTURE.md) · [English](ARCHITECTURE.en.md) | 工程视角：不变量、裁定合成表、扩展点、技术债 |

---

## 已知边界（工程细节）

能力的整体分级见上文「现在能做到什么程度」；这里只列实现层面的具体欠账。


1. **NLI 是词面占位**：跨语言只靠 32 条术语的桥。换真模型是第一优先级。
2. **只处理单句级 claim**：跨句合并、指代消解、多跳推理尚未处理。
   一句里既有全称断言又有建议时，只能按线索词的优先级判一个 kind。
3. **否定/反义检测弱**：`没有锁定` vs `锁定` 能抓，`正常` vs `锁定` 抓不到。
4. **`wss` 只在占位 scorer 上量过**：协议层已用本地参考服务验证到 1e-15，
   但真实模型的 AUROC 还缺一个可用端点。而且实测表明它对「近似错误」基本无效（0.56）。
5. **`information_preserved` 闸门几乎不触发**：它保护的是 licensed claim，
   而当前策略只会对 licensed claim 插引用。它的真正价值要等 rewriter 学会
   更激进的改写之后才显现。
6. **autonomous 档经常弃权**：A5/A3 在框架自救时只能给出"（没有可给出依据的结论）"。
   这是安全的，但不等于好用 —— 护栏不能替 agent 做分析，只能不让它乱说。
7. **没有真正的 benchmark**：5 个场景 × 2 档是回归测试，不是评测集。
   真正的评测集（BaselessBench）才是下一步。
8. **关系许可库只有 30 条**：因果类断言的召回上限就是这张表，
   未命中一律拒绝 —— 宁可漏说，不可乱说。
9. **整机的误许可率 4/12**：全部来自词面 NLI 把「相似」当「蕴含」，
   换真 NLI 是唯一出路。

---

## 下一步（按价值排序）

1. 把 `nli` 换成真模型，用 30–50 条人工标注校准阈值。
2. 把 `wss` 接到真实 logprob，测它的 AUROC（当前只是架构占位）。
3. 扩关系许可库：从当前 30 条具体规则扩到 120 条，覆盖通用事实域。
4. 接一个真实 agent（function-calling 或 plan-execute），验证反馈是否真的改变行为。
5. 之后再谈 benchmark —— 没有真模型和真数据，benchmark 是空中楼阁。
