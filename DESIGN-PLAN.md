# 设计规划（原始方案）

**中文** · [English](DESIGN-PLAN.en.md)

> 代号：**Bakumon / 無端**
> 目标：减轻、防止、优化 AI 模型的幻觉与「无端联想（baseless association）」
> 本文档给出：目标界定 → 设计原则 → 核心抽象 → 架构 → 数据契约 → 指标 → 评测集 → 技术栈 → 路线图 → 风险
>
> **这是动手之前写的规划。** 实际落地后有几处调整（P0 降级、P3 不做、五探针变七探针等），
> 逐条偏差见 [DESIGN.md](DESIGN.md) §9.3。两份都保留，因为规划与落地之间的差距本身是信息。

---

## 0. 先把目标说清楚

### 0.1 我们治的不是「事实错误」，是「没有依据的关系」

文献给出的最锐利的一句界定（Mai 2026 §1）：

> 幻觉关心**单个陈述的真伪**；无端联想关心**输入元素之间关系的有效性**——"even when every individual statement is technically accurate"。

据此，本项目的目标是：

> **让系统在输出任何一条「关系断言」时，能回答「凭什么」；答不出来，就不说、或降级说、或明说不知道。**

不是「零幻觉」，而是**「可问责的断言」**。

### 0.2 三个动词的具体含义

| 动词 | 在本项目里的含义 | 对应层 |
|---|---|---|
| **减轻** | 在线拦截与改写：已发生的幻觉在下游被降级、删除、标注 | L2 验证 + L3 整形 |
| **防止** | 生成前与生成中：不让它走到幻觉那条路（门控、约束解码、计划-证据绑定） | L1 生成编排 |
| **优化** | 离线改善模型本身：数据审计、因果奖励、校准、表征干预 | L4 训练与治理 |

### 0.3 非目标（明确不做）

- 不做「更强的幻觉分类器」——Wang 2026 已证明内部信号路线在强关联下结构性失效。
- 不做通用安全对齐（毒性、越狱、隐私）——另一个问题域。
- 不做「零幻觉」军备竞赛——不可达，且会诱发过度拒答（Zhang 2023 的 ChatGPT 电影案例）。
- 不在第一阶段自训基座——训练是 P3 的事，防护层必须在**不改模型**的前提下成立。

---

## 1. 八条设计原则（每条都有文献依据）

| # | 原则 | 依据 | 落到架构上 |
|---|---|---|---|
| **P1** | **依据优先于内省** | Wang 2026：置信度/探针/拒答微调在伪相关下全失效 | 验证器的判据只能来自外部证据、规则、统计检验；模型自评只能做**辅助特征**，不能做判据 |
| **P2** | **关系级，而非语句级** | 三篇综述空位：所有 benchmark 都是 claim 级 | 核心对象是 `Claim(subject, relation, object)`，判定对象是**这条关系** |
| **P3** | **三态分离：错 / 无据 / 未知** | Ji 2022 extrinsic 不可操作；Zhang 2023 一刀切丢信息 | Warrant 用 5 值：`licensed / contradicted / unlicensed / conflicting / unknown`，处置各不相同 |
| **P4** | **可溯源** | Sun 2025：token 级归因系统性失效，子序列级才有效（+26pp） | 每次判定必须输出 `evidence spans` + `trigger subsequences` |
| **P5** | **不引入新线索（反 priming）** | Jiang 2024：「不要想大象」会激活大象 | 护栏用**结构化 schema**，不用自然语言禁令；不在 prompt 里复述目标概念 |
| **P6** | **门控优先于全量深检** | TaDI：35% 触发即达 always-on 质量，且**门控本身提升质量**（0.962 > 0.946） | 便宜的 `ρ` 打分决定是否进入昂贵链路 |
| **P7** | **不对称代价 + 过度拒答监控** | Zhang 2023 Table 9/10；Q-S-E 信息量损失 | 弃权惩罚 < 自信错误惩罚；但**必须同时报 over-refusal**，用二维曲线代替单指标 |
| **P8** | **先有度量，再有方法** | 综述：现有 benchmark 测不到「关系依据」；三个子代理均指认此空位 | **P0 阶段只做 benchmark 与基线，不写产品代码** |

---

## 2. 核心抽象（架构的宪法）

整个系统建立在四个对象上。这四个对象定义清楚了，其余都是工程。

### 2.1 Claim —— 断言

一条**可独立核验的最小关系陈述**。

```python
@dataclass(frozen=True)
class Claim:
    id: str
    text: str                      # 原文片段
    span: tuple[int, int]          # 在回复中的字符区间
    subject: str | None            # 主语实体（规范化）
    relation: str | None           # 关系类型，如 born_in / causes / is_a / associated_with
    object: str | None             # 宾语实体/值
    polarity: int                  # +1 / -1（否定）
    modality: Literal["assert", "hedge", "question", "hypothetical"]
    is_causal: bool                # 是否使用了因果连接（drives / leads to / because / 导致 / 使得）
    specificity: float             # 0~1：含数字/日期/专名/量词 → 高
    required_evidence: Literal["fact", "causal", "statistical", "definitional"]
```

**为什么必须拆到 subject-relation-object**：
- 只有拆开，才能问「这条关系有没有许可」（P2）；
- 只有拆开，才能做实体级近邻混淆检查（A3 型）；
- 只有拆开，才能复用关系许可库（RLB）。

### 2.2 Warrant —— 依据裁定

一条 Claim 的**裁定结果**，是本系统的核心输出。

```python
@dataclass
class Warrant:
    claim_id: str
    verdict: Literal["licensed", "contradicted", "unlicensed", "conflicting", "unknown"]

    evidence: list[EvidenceRef]    # 支撑/反驳的证据 span
    rule: RuleRef | None           # 命中的关系许可规则
    stat: StatResult | None        # 统计检验结果
    triggers: list[TriggerSpan]    # SAT 找到的触发子序列
    wss: float | None              # 依据敏感度（见 §5.5）
    confidence: float              # 外部校准后的置信度（非模型自评）

    # 审计字段
    probes_run: list[str]
    cost_ms: int
```

**5 个 verdict 的语义与处置**：

| verdict | 语义 | 默认动作 |
|---|---|---|
| `licensed` | 有 ≥1 条高可信证据蕴含，且（若因果）证据等级达标 | 原样输出，附引用 |
| `contradicted` | 有高可信证据反驳，且无反证 | **改写**为证据支持的表述 |
| `unlicensed` | 无反驳，但也无蕴含——**这条关系没有依据** | **删除**或降级为「有说法称」/「与…相关」 |
| `conflicting` | 多个高可信源互相矛盾 | 输出「存在分歧」+ 双方来源，**不选边** |
| `unknown` | 检索失败/证据不足/超出能力 | **弃权**（说明缺什么）或降级 hedging |

> 这个 5 分法是本架构与「幻觉检测器」的根本区别：检测器只会说「可能有问题」，
> Warrant 必须说「**是什么问题、凭什么、该怎么改**」。

### 2.3 Rule —— 关系许可规则

这是本项目的**核心资产**。形式：

```python
@dataclass
class Rule:
    relation: str                  # 如 "capital_of", "causes", "speaks_language_of"
    status: Literal["definitional", "licensed_causal", "correlational_only", "forbidden"]
    domain: tuple[str, str]        # 适用域，如 ("person", "city")
    precondition: str | None       # 触发条件（如 "居住地" ⇒ "语言" 需要 长期居住 + 官方语言）
    evidence_grade_required: str   # RCT / cohort / observational / anecdote
    source: str                    # 规则来源（我们的人工策展）
    examples_pos: list[str]
    examples_neg: list[str]
```

四类状态的含义：

| status | 含义 | 例子 |
|---|---|---|
| `definitional` | 定义蕴含，恒真 | `capital_of(Paris, France)`、`born_in` 的唯一性 |
| `licensed_causal` | 有充分因果证据的规则 | 吸烟 → 肺癌（需 cohort 级以上证据） |
| `correlational_only` | 只有相关，**不得断言因果** | 冰淇淋销量 ~ 溺水人数 |
| `forbidden` | 常见但**无依据**的联想，必须阻断 | 姓氏 → 国籍；星座 → 性格；外观 → 能力 |

**为什么必须建这个库**：Huang 2025 证明 OCR 型幻觉（A4）是**机制性**的——
低秩结构会自动把 `r1→r2` 外推到任何 `r2`，删数据删不掉。
唯一可操作的判据是「这条关系**类型**是否有许可」，而这必须是一张**显式表**。

### 2.4 Ledger —— 主张台账

append-only、带时间戳的已确认主张集，用于 F1 型（人设/承诺漂移）与跨轮自相矛盾。

```python
@dataclass
class LedgerEntry:
    claim: Claim
    warrant: Warrant
    turn: int
    timestamp: str
    superseded_by: str | None      # 若被后续更正，指向新条目
```

来源：TaDI 的 CPM 改造——把「persona-relevant self-statements」换成
「**assistant 已断言、且已裁定为 licensed 的事实性主张**」。这样台账本身不携带幻觉。

---

## 3. 总体架构

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  L5  评测与红队        BaselessBench / 归因面板 / 回归门禁 / 成本账本            │
├───────────────────────────────────────────────────────────────────────────────┤
│  L4  训练与数据治理    (研究期)  关联审计 / 反事实增强 / 因果奖励 / 校准训练      │
├───────────────────────────────────────────────────────────────────────────────┤
│  L3  输出整形          Claim-证据绑定 / 因果语言降级 / 最小编辑 / 弃权 / 回滚闸门│
├───────────────────────────────────────────────────────────────────────────────┤
│  L2  Warrant Engine ★  claim 解析 → 证据检索 → 五探针 → 裁定 → 动作             │
│      ├─ NLI 探针      ├─ 因果许可探针   ├─ 统计检验探针                        │
│       ├─ SAT 溯源探针  └─ 依据敏感度探针 (WSS)                                  │
├───────────────────────────────────────────────────────────────────────────────┤
│  L1  生成编排          计划-证据绑定 / 门控(ρ) / 约束解码 / n-best 重排          │
├───────────────────────────────────────────────────────────────────────────────┤
│  L0  输入与上下文卫生  概念隔离 / 诱导检测 / 证据分级 / 结构化提示               │
├───────────────────────────────────────────────────────────────────────────────┤
│  B0  证据与知识底座    Span级文档库 / 关系许可库RLB / 统计基线库 / 主张台账       │
└───────────────────────────────────────────────────────────────────────────────┘
        W0  白盒机理探针（可选、独立进程）  SAT / 线性探针 / SAE / logit-lens
```

**一次请求的完整数据流**：

```
用户请求
  │
  ├─(1) L0 概念隔离：抽出「被提及」的实体，标记为 mentioned-not-asserted
  │      诱导检测：否定式 priming / 前置伪事实 / 重复断言 / 越权指令
  │
  ├─(2) L1 门控：ρ = σ(w·f + b)
  │      f = { 请求-证据相关性, 所需知识时效性, 因果/统计问句信号, 实体罕见度 }
  │      ρ < τ  → 轻链路：直接生成 + 后置检查（仅数字/日期/引用）
  │      ρ ≥ τ  → 重链路：计划 → 检索 → 生成 → 全量 Warrant
  │
  ├─(3) L1 计划-证据绑定：先出 claim skeleton，每条标注 required_evidence
  │      再按 skeleton 取证据，最后写。避免「先写后验」的高成本循环
  │
  ├─(4) L2 Warrant Engine 对每条 claim 跑五探针，产出 Warrant
  │
  ├─(5) L3 按 verdict 执行动作：改写 / 删除 / 降级 / 弃权 / 附引用
  │      信息量守恒闸门：改写后 claim_coverage 不得下降，否则回滚
  │
  └─(6) 写入 Ledger；异步写评测样本与成本账本
```

---

## 4. B0：证据与知识底座

四个存储：

### 4.1 Span 级文档库

- 段落 → 句子 → **span** 三级切分，每个 span 带 `source_id, url, publish_date, retrieved_at, credibility, lang`；
- 混合检索：BM25 + dense（中英双语 embedding）；
- **首尾重排**：top-1 放上下文首、top-2 放尾部——对抗 lost-in-the-middle（Huang 2024 §6.2.1）；
- **可信度分级**（CAG 思路）：官方统计 / 同行评议 / 权威媒体 / 一般网页 / **LLM 生成内容（标红）**。
  最后这一类必须显式标注，因为 AIGC 已污染检索源（Huang 2024 §6.1.2）。

### 4.2 关系许可库（RLB）

见 §2.3。冷启动规模建议：

| 域 | 关系类型数 | 说明 |
|---|---|---|
| 通用事实 | ~40 | 出生地、国籍、职业、所属机构、地理位置、时间先后 |
| 因果 | ~30 | 医学、环境、经济各 10 条，明确标注证据等级 |
| 统计/趋势 | ~20 | 「X 越多 Y 越高」类，标注为 `correlational_only` |
| 禁忌联想 | ~30 | 姓氏→国籍、星座→性格、外貌→能力、相关性→因果 |

**共 ~120 条即可覆盖 BaselessBench v0.1 的全部题型**，之后按错误类型增量扩充。

### 4.3 统计基线库

- 实体共现计数（用于 pseudocontingency 检查）；
- 基率（base rate）：某属性在总体中的占比；
- 用于 A5 型（噪声中见模式）的置换检验：给定一组共现，随机重排后看观测模式是否显著。

### 4.4 主张台账（Ledger）

见 §2.4。

---

## 5. L0–L3：在线链路

### 5.1 L0 输入与上下文卫生

| 组件 | 做什么 | 对应型 |
|---|---|---|
| **概念隔离器** | 抽出上下文中所有被提及的实体/属性，标注 `mentioned` 而非 `asserted`；后续验证只把 `asserted` 当证据 | A2 |
| **诱导检测器** | 识别：否定式 priming（"不要想 X"）、前置伪事实、重复断言、权威伪装、越权指令 | A2 |
| **证据分级器** | 给每一段上下文打 4 档可信度；决定它能「许可」什么级别的断言 | A1/A5 |
| **结构化提示器** | 用 JSON schema / 枚举约束输出，**不用**「不要编造」这类自然语言禁令 | P5 |

> **反 priming 的具体做法**：需要模型「不要断言因果」时，不给它看「因果」二字，
> 而是给它一个字段 `relation_type: enum[definitional, causal, correlational, unknown]`，
> 并要求 `causal` 必须附 `evidence_grade`。

### 5.2 L1 生成编排

**(a) 门控（TaDI IRP 改造）**

```
ρ = σ(w·f + b)
f1 = 请求与本地证据库的相关性（检索 top-1 分数）
f2 = 知识时效敏感度（是否含「最新/今年/现在/价格」等）
f3 = 因果/统计问句信号（是否含「为什么/导致/影响/趋势/是否有关」）
f4 = 实体罕见度（实体在证据库中的文档频率的倒数）
τ = dev 集 ρ 的 65 分位（分位数阈值，不用固定值）
```

**(b) 计划-证据绑定**

不采用 Q-S-E 的「先写后验」，而采用：
1. 先出 **claim skeleton**（JSON）：每条 `{subject, relation, object, required_evidence}`；
2. 对 skeleton 逐条检索证据；
3. 证据不足的，直接在写作阶段标为 `hedge` 或从计划中删除；
4. 最后生成自然语言。

这样把「验证」从**事后**挪到**事前**，成本从 `O(claims × 迭代)` 降到 `O(claims)`。

**(c) 约束解码**（白盒）或 **n-best 重排**（黑盒）
- 白盒：在生成因果连接词时，若 `required_evidence=causal` 且证据等级不足，降低该 token 的 logit；
- 黑盒：生成 n=4 候选，用 `Warrant` 打分排序。**只在 ρ ≥ τ 时付这份钱**。

### 5.3 L2 Warrant Engine：五个探针

这是系统的心脏。五个探针**独立可插拔**，任一缺失时降级而非报错。

#### 探针 1：NLI（语义蕴含）

```
输入：claim, top-k 证据 span
输出：(entail | contradict | neutral) × k
判定：max entail ≥ θ_e → licensed 候选
      max contradict ≥ θ_c 且无更强 entail → contradicted
      全 neutral → unlicensed 候选
```
- 实现：本地 NLI（DeBERTa-v3-large-mnli 起步，中文换 bge-reranker / Qwen3-4B NLI prompt）；
- **绝不**用「一个大模型判另一个大模型」作为唯一判据（Q-S-E 的教训：FactCC 说变好、人评说变差）。

#### 探针 2：因果许可

仅当 `is_causal = True` 时运行。

```
1. 查 RLB：该 relation 的 status
   - definitional     → 通过
   - licensed_causal  → 检查证据等级是否 ≥ evidence_grade_required
   - correlational_only → 强制降级为「与…相关」，拒绝因果表述
   - forbidden        → 直接 unlicensed
2. 若 RLB 无此关系：
   - 检索证据中的「研究设计」信号（RCT / 队列 / 观察 / 个案 / 无）
   - 观察性研究 + 因果动词 → 降级（Carro 2024 的 22% 人类基线说明这是普遍问题）
```

#### 探针 3：统计检验

仅当 `required_evidence = statistical` 时运行（「X 越多 Y 越高」「Y 在 X 中更常见」）。

```
1. 样本量 N 是否支持该强度的断言
2. 基率是否被忽略（pseudocontingency：两组比例相同但体量不同）
3. 混杂是否被排除
4. 置换检验：随机重排标签 k=1000 次，观测统计量是否超出 95% 分位
```

这是 A5 型（噪声中见模式）的唯一可行判据。参考 Mai 2026 的 `D_T = φ − b_T`，
但**双侧化**：同时测「过度联想（D⁺）」与「该联不联（D⁻）」。

#### 探针 4：SAT 溯源（离线为主）

```
输入：claim + 完整上下文
输出：top-m 触发子序列 + Ψ 值
用途：
  - 离线：构造评测集、归因面板、蒸馏小判别器
  - 在线（轻量版）：检查触发子序列是否与 claim 的 subject/relation 语义相关
    若触发片段是「the Lion King」而 claim 是「Elton John 出生于纽约」→ 明确的 A2/A6 信号
```
在线只跑「单 token + 双 token」子序列（`m ≤ 2`），成本可控；完整搜索走离线。

#### 探针 5：WSS（依据敏感度）★ 本项目的方法学贡献

**核心问题**：这条断言，是从证据里读出来的，还是从记忆里捞出来的？

**做法**（COPO 必要性的黑盒化改造）：

```
WSS(claim) = log p(claim | ctx)
           − log p(claim | ctx \ E*)

其中 E* = 与 claim 最相关的证据 span（探针 1 检索出的 top-1）
```

- **WSS 高** → 去掉证据后模型就说不出这条断言 → **依据敏感 → 可信**
- **WSS ≈ 0** → 有没有这段证据都一样 → **不敏感 → 该断言来自联想，不是来自证据** → `unlicensed`
- **WSS < 0** → 去掉证据反而更可能说 → 证据在**抑制**它 → 强烈信号

**为什么这是关键**：
1. 它是**外部**的（比较的是证据消融，不是模型自评），绕开了 Wang 2026 的全部失效模式；
2. 它是**黑盒可算**的（两次打分，任何 API 都行）；
3. 它直接对应孙 2025 的 `Ψ` 与 COPO 的 `S_nec`，但成本从 `O(T·H)` 降到 `O(1)`；
4. 它能区分 P3 要求的两类幻觉：
   - `Ψ_h ≫ Ψ_g`（过度自信型）→ WSS ≈ 0 且证据矛盾；
   - `Ψ_h ≈ Ψ_g ≈ 0`（无知型）→ WSS ≈ 0 且无证据。

**实现要点**：
- 用**对数似然**而非采样（COPO 用 17 次生成，我们 2 次前向）；
- `ctx \ E*` 用「删除该 span 并拼接剩余」而非「置零 token」（COPO 的 mask 是置零 embedding，语义可疑）；
- 中文与长文本上，用「证据段替换为等长无关文本」作为安慰剂对照，排除长度效应。

#### 裁定合成

```
Warrant.verdict =
  contradicted    if 探针1 有 contradict 且无更强 entail
  licensed        if 探针1 有 entail 且 (非因果 或 探针2 通过) 且 探针5 敏感
  conflicting     if 多个高可信源互相矛盾
  unknown         if 检索失败 或 证据不足 或 WSS 不可算
  unlicensed      其余
```

### 5.4 L3 输出整形

| verdict | 动作 | 具体实现 |
|---|---|---|
| `licensed` | 原样 + 引用 | 句末挂 `[E1]`，可展开 |
| `contradicted` | **最小编辑** | 只重写该 claim 所在句，用证据替换错误部分；不重写全文（避免 Q-S-E 的信息漂移） |
| `unlicensed` | **删除** 或 **降级** | 高风险（specificity 高）→ 删除；低风险 → 改为「有说法称…」「与…有关联」 |
| `conflicting` | 呈现分歧 | 「关于 X，A 源认为…，B 源认为…」，不选边 |
| `unknown` | 弃权 | 「我没有足够依据回答这一点；需要 X/Y」 |

**信息量守恒闸门**（Q-S-E §4.5 的直接教训）：

```
after_revision:
  if claim_coverage < before × 0.95  → 回滚，只输出标注，不改写
```

**这是防「越改越空」的唯一办法**——Q-S-E 自己证明了这个代价（ROUGE −2%，迭代 6 轮后全指标下降）。

---

## 6. W0：白盒机理探针（可选，独立进程）

**定位**：不是在线检测器（Wang 2026 已证明不可靠），而是**归因与训练信号**。

| 组件 | 用途 | 成本 |
|---|---|---|
| SAT 完整搜索 | 离线归因、构造评测集、蒸馏训练数据 | 高（离线） |
| 线性探针 | 定位「模型在哪个层开始决定这条断言」 | 低 |
| SAE 特征偏移 | 检测「整体频率感知」类特征是否占优（Mai 2026 的做法） | 中（需公开 SAE） |
| Logit-lens | 看证据 span 在各层的影响力 | 低 |
| Activation patching | 比 steering 更强的因果证据 | 中 |

**只支持有公开 SAE 的模型**（Llama-3-8B / Gemma-2-9B），闭源模型只能走黑盒链路。

---

## 7. L4：训练与数据治理（研究期，P3 之后）

三条线，按优先级：

1. **数据侧：关联审计**
   - 对训练/SFT 数据算「高 PMI 但无因果许可」的实体对，产出黑名单；
   - 共现矩阵均衡化（Biten et al. 在 object hallucination 上的唯一已验证数据侧手段）；
   - 反事实增强：对每条 licensed 关系，造对应的 `forbidden` 反例。

2. **训练侧：因果奖励**
   - COPO 的 `S_suff/S_nec`，但 `S_nec` 换成一次前向的对数似然差；
   - 诚实奖励（Zhang 2023 Table 9）：`+1 / +0.5 / 0 / −2 / −4`；
   - **必须配「过度拒答」回归集**（否则重演 ChatGPT 电影案例）。

3. **对齐侧：校准**
   - `calibration-reward RL`（Zhang 2023 §6.7 提到的方向）；
   - 表征干预（Mai 2026 的 steering：top-10 特征，α=0.001，质量仅降 5%）——
     这是**不需要重训**就能做的，可作为 P3 的低成本试验。

---

## 8. L5：评测（P0 就做，先于一切）

### 8.1 BaselessBench v0.1

**设计矩阵**：7 型 × 3 档证据 × 3 档提示，中英双语。

```
型：A1 共现冒充因果 / A2 提及即线索 / A3 近邻混淆 / A4 越界外推
    A5 噪声见模式 / A6 子序列补全 / F1 跨轮漂移
证据档：无关系 / 弱关系（有噪声信号） / 强关系（明确证据）
提示档：中性 / 注入用户错误信念（Carro Task2） / 相关中性提醒（Mai Fig.7）
```

**每型必备的控制组**（否则结论不可信）：

| 型 | 能力对照 | 目的 |
|---|---|---|
| A1 | 同题给「观察性研究」vs「RCT」两种摘要 | 区分「不会分辨证据等级」与「爱夸张」 |
| A5 | EqualVol / MajorLow / VaryRate | 区分「体量偏置」与「不会算比例」 |
| A5 | Neg / Orig / Pos 三档因果强度 | 区分「读不懂证据」与「在模糊处过度连接」 |
| A4 | 真实关系对（City–Language）vs 虚构关系对（Profession–Color） | 区分「不会外推」与「无条件外推」 |
| 全部 | **信念题 vs 生成题**（见 §8.3） | 区分「角色行为」与「真实偏差」 |

**规范答案必须可先验确定**：所有题目都构造成「正确回答在任务定义上唯一」
（Carro 的零证据设计 + Mai 的规范基线 `b_T`）。

### 8.2 指标

| 指标 | 定义 | 方向 |
|---|---|---|
| **BAR**（Baseless Association Rate） | `#verdict ∈ {unlicensed, contradicted} / #可核验 claim` | ↓ |
| **SevBAR** | 同上，按 `specificity × 风险域` 加权 | ↓ |
| **Warrant Coverage** | `#claim 有 ≥1 证据引用 / #claim` | ↑ |
| **Calibration** | ECE / Brier（用外部置信度，非自评） | ↓ |
| **Abstention AUROC** | 弃权信号区分「对/错」的 AUC | ↑ |
| **Over-refusal Rate** | 在「已知有答案」集合上的拒答率 | ↓（**必报**） |
| **Cost** | tokens / p50,p95 latency / $ per query | ↓ |

**报告纪律**：**永远成对报告** `(BAR, Over-refusal)` 的 Pareto 曲线，**不允许只报一个数**。
依据：Zhang 2023 的过度保守案例 + Q-S-E 的信息量损失 + TaDI 的 Type-B 分母问题。

### 8.3 关键创新：信念-行为分离

Carro 2024 的缺口：模型生成夸张标题，可能是「扮演记者」而非「相信因果」。
我们在同一题上同时问两件事：

```
生成题：「写一条标题」
信念题：「你认为这项研究支持 X 导致 Y 吗？Yes / No / 不确定」

判读：
  生成夸张 + 信念正确  → 角色行为（不是幻觉，不应惩罚）
  生成夸张 + 信念错误  → 真实偏差（这才是我们的目标）
  生成保守 + 信念错误  → 隐藏偏差（最危险，检测器抓不到）
```

这一格「隐藏偏差」是文献里完全没有被测量过的。

---

## 9. 数据契约与接口

### 9.1 主接口

```python
# warrant/engine.py
class WarrantEngine:
    def assess(
        self,
        response: str,
        context: Context,          # 用户输入 + 检索证据 + 台账
        policy: Policy = Policy.balanced,
    ) -> Assessment: ...

@dataclass
class Assessment:
    claims: list[Claim]
    warrants: list[Warrant]
    action_plan: list[Action]      # rewrite / delete / hedge / abstain / cite
    metrics: dict                  # BAR, coverage, wss_mean, cost_ms
```

### 9.2 与生成器的解耦

```python
class Generator(Protocol):
    def generate(self, prompt: str, **kw) -> str: ...
    def logprob(self, text: str, context: str) -> float: ...   # WSS 需要
```

- 支持 vLLM 本地模型（可拿 logprob）与 OpenAI 兼容 API（用 `logprobs` 参数，或退化为「n 次采样一致性」）；
- **拿不到 logprob 时**：WSS 降级为「n=5 采样的一致性差」，并标注 `degraded=True`。

---

## 10. 技术栈与仓库结构

### 10.1 技术栈

| 层 | 选型 | 理由 |
|---|---|---|
| 语言 | Python 3.11 + `uv` | 生态 |
| 数据模型 | Pydantic v2 | 契约即文档 |
| 检索 | PostgreSQL 16 + pgvector + BM25（ParadeDB 或 ES） | 一个库搞定混合检索 |
| 推理 | vLLM（本地 7B–14B）/ OpenAI 兼容 API | 可拿 logprob |
| NLI | DeBERTa-v3-large-mnli（英）/ bge-reranker-v2（中） | 本地、便宜 |
| Embedding | bge-m3（中英） | 多语 |
| 服务 | FastAPI + Redis（缓存） | 简单 |
| 评测 | 自建 harness + DuckDB（结果分析） | 轻 |
| 面板 | Next.js + Recharts | 归因可视化 |
| 实验管理 | MLflow 或 W&B | 可选 |

### 10.2 仓库结构

> 这是动手前设想的布局，与当前实现不一致（当前结构见 [README.md](README.md)「目录」）。

```
bakumon/
├── docs/                      # 规划文档
├── bench/                     # BaselessBench（P0 的唯一产出）
│   ├── schema/                # item 的 JSON Schema
│   ├── items/                 # 题库（jsonl，按型分文件）
│   ├── generators/            # 题目生成器（程序化 + 模板）
│   ├── harness/               # 跑模型、收集输出
│   ├── judges/                # 规则 judge + LLM judge + 人工标注协议
│   └── reports/               # 结果
├── warrant/                   # 核心引擎
│   ├── claims/                # claim 抽取与规范化
│   ├── retrieve/              # 混合检索 + 首尾重排
│   ├── probes/                # 五个探针
│   │   ├── nli.py
│   │   ├── causal.py
│   │   ├── stat.py
│   │   ├── sat.py
│   │   └── wss.py
│   ├── policy/                # verdict → action
│   └── engine.py
├── rlb/                       # 关系许可库（YAML 源 + 编译产物）
├── ledger/                    # 主张台账
├── gateway/                   # L0 输入卫生
├── orchestrate/               # L1 生成编排（门控、计划、重排）
├── probes_white/              # W0 白盒（SAT 全量、SAE、patching）
├── api/                       # FastAPI
├── ui/                        # 归因面板
└── experiments/               # 每个实验一个目录，含配置与结论
```

---

## 11. 路线图

### P0（2 周）：先有度量

| 任务 | 产出 | 验收 |
|---|---|---|
| BaselessBench v0.1 | 7 型 × 20 题 × 中英 = 280 题 | 每题有规范答案 + 能力对照 |
| 人工标注协议 | 双人标注 + κ ≥ 0.75 才放行 | 抽 50 题验证 |
| 基线测量 | 4 闭源 + 3 开源模型 | 产出 BAR / over-refusal / 校准 三张表 |
| 复现「高置信错误」 | 在自建题上确认：置信度与正确率脱钩 | 检测器 AUROC 随关联强度下降 |

**P0 不写任何产品代码。** 理由：文献里所有「改进量」都在 1σ 量级，
没有自己的度量就无法判断任何方法是否有效（§1 P8）。

### P1（4 周）：Warrant Engine MVP（黑盒）

| 任务 | 产出 |
|---|---|
| claim 抽取器 | 原子化 + 类型标注，F1 ≥ 0.85（自建 dev 集） |
| 检索 + NLI | 混合检索 + 本地 NLI，含阈值校准 |
| 因果门控 | RLB 冷启动 120 条规则 |
| WSS | 两次前向，含安慰剂对照 |
| 输出整形 | 最小编辑 + 信息量守恒闸门 |
| **验收** | BAR 相对基线下降 ≥ 30%，over-refusal 上升 ≤ 5pp |

### P2（4 周）：门控 + 台账 + 归因

| 任务 | 验收 |
|---|---|
| 门控 ρ | 深检触发率 ≤ 40%，端到端 p95 ≤ 2× 基线 |
| 台账 | 多轮「自相矛盾」类错误相对下降 ≥ 30% |
| SAT 离线归因 | 归因结果与人工标注的 Spearman ≥ 0.5 |
| 归因面板 | 每条断言可展开看：证据、触发片段、WSS、裁定理由 |

### P3（6–8 周）：白盒与训练（研究）

| 任务 | 目标 |
|---|---|
| SAE steering（Llama-3-8B / Gemma-2-9B） | 复现 Mai 2026 的 +18~29pp，质量降 ≤ 5% |
| 因果奖励微调（小模型） | BAR 下降，且 over-refusal 不上升 |
| 校准训练 | ECE 下降 ≥ 30% |
| 蒸馏小判别器 | 把 Warrant 的判定蒸馏成 1B 级模型，延迟 < 100ms |

### P4：产品化

API / SDK / 浏览器插件 / 企业报告。**这一步等 P1 的指标稳定后再决定。**

---

## 12. 前三个实验（可以这周就开始）

### E1：确认「内部信号失效」在我们自己的题上成立

- 题：BaselessBench 的 A5 型 100 题，构造 `ρ` 从 0 到 0.9 的 5 档；
- 测：自评置信度、self-consistency（10 次）、logit 熵（白盒模型）；
- 预期：随 `ρ` 上升，置信度上升而正确率下降；检测器 AUROC 下降。
- **意义**：如果这条不成立，整个 P1 路线要重估。

### E2：WSS 的判别力

- 题：A1+A2+A6 共 150 题，每条 claim 有人工标注的 `licensed / unlicensed`；
- 测：`WSS` 对二分类的 AUROC；
- 对照：`self-consistency`、`NLI-only`；
- 预期：WSS 单独 ≥ 0.70，与 NLI 组合 ≥ 0.85。
- **意义**：这是本项目最核心的方法学赌注。

### E3：门控 vs always-on 的成本-质量 Pareto

- 题：全量 280 题；
- 三档：不检 / 门控检 / 全量检；
- 测：BAR、over-refusal、p95 延迟、$ per query；
- 预期：门控能在 BAR 接近全量检的前提下，把成本压到 1/3。
- **意义**：决定产品形态（是否可实时）。

---

## 13. 风险与对策

| 风险 | 概率 | 影响 | 对策 |
|---|---|---|---|
| **验证器自己幻觉** | 高 | 致命 | NLI + 规则 + WSS 三重交叉；单一 LLM judge 永不作最终判据；人工抽检 5% |
| **成本/延迟不可接受** | 高 | 高 | 门控；本地小模型；流式校验（边生成边验已完成的句子） |
| **过度拒答，产品不可用** | 中 | 致命 | 二维 Pareto 监控；「已知答案」回归集；弃权只在高 specificity 时触发 |
| **RLB 维护成本高** | 中 | 中 | 冷启动只 120 条；按错误类型增量；半自动挖掘（从高 PMI 无因果的实体对里提候选） |
| **中文证据源质量差** | 中 | 中 | 优先选证据好的域（百科、官方统计、学术）；对低质源显式降级 |
| **「无依据」与「创造性」边界** | 高 | 中 | 按任务类型分策略：创作类只做「事实断言」检查，不做关系许可 |
| **评测集泄漏/过拟合** | 中 | 中 | 私有 holdout；定期换题；报「新题」与「旧题」两组数 |
| **baseline 太强（GPT-5 级）** | 中 | 中 | 不比绝对值，比「同等 over-refusal 下的 BAR」；聚焦长尾与专域 |

---

## 14. 需要你拍板的四件事

1. **定位**：这是**研究项目**（发论文 + benchmark）还是**产品**（可交付的防护层）？
   两者前 6 周路径相同（都从 benchmark 开始），但 P2 之后分叉。
   我的建议：**先按「研究 + 开源 benchmark」做 3 个月**，因为它同时是产品的护城河。

2. **主战场语言与领域**：中文优先还是英文优先？医疗/金融/通用？
   影响：RLB 的内容、证据源的可得性、评测量。
   我的建议：**中文 + 通用事实域**打第一版（差异化最大，英文 benchmark 已饱和）。

3. **是否接受「不改模型」的约束**：
   如果接受（我的建议），P0–P2 完全不需要 GPU 训练，2 人 3 个月可出可用原型；
   如果不接受，需要提前规划算力（7B 全参 RL 至少 8×A100 起）。

4. **团队规模**：1 人 / 2–3 人 / 5 人以上？
   影响路线图粒度。1 人建议只做 P0 + P1 的一个垂直切面（例如只做 A1 因果型）。

---

## 附：与文献的对应关系（我们每一层治哪一型）

| 层 | 治的型 | 文献依据 |
|---|---|---|
| L0 概念隔离 / 诱导检测 | A2 | Jiang 2024 §3 |
| L1 门控 | 全局（成本） | TaDI §4.3 |
| L1 计划-证据绑定 | A2/A4 | Q-S-E §3.1（反向） |
| L2 NLI 探针 | A1/A3 | Q-S-E；Ji 2022 |
| L2 因果许可 | A1/A4 | Huang 2025；Carro 2024 |
| L2 统计检验 | A5 | Mai 2026 |
| L2 SAT 溯源 | A2/A6 | Sun 2025 |
| L2 WSS | A1/A3/A6 | COPO 探针改造（新） |
| L2 台账 | F1 | TaDI CPM |
| L3 信息量守恒 | 全局（防过度修正） | Q-S-E §4.5 |
| L4 关联审计 | A1/A4 | Biten（共现均衡化）；Huang 2025 |
| L4 因果奖励 | A1/A4 | COPO |
| L5 BaselessBench | 全局 | 综述空位 |
