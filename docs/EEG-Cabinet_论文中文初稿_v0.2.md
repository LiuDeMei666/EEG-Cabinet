# EEG-Cabinet：面向智能体脑电分析工作流的约束验证与最小修复框架

## 摘要

大语言模型驱动的脑电智能体能够将自然语言请求转化为多步骤分析工作流，但工作流能够被程序执行，并不意味着其满足工具接口、数据状态、信号处理和任务语义约束。现有 EEG 智能体主要关注任务分解、专业智能体路由和工具调用，对候选计划进入执行阶段前的独立领域审查研究不足。本文研究自主 EEG 分析中的执行前工作流可靠性问题，重点处理“可执行但领域无效”的计划。我们提出 EEG-Cabinet，一个规划、验证与执行相分离的多智能体治理框架。规划智能体生成候选工作流；独立验证器依据机器可执行的 EEG Workflow Constitution 输出 APPROVE、AMEND 或 VETO；对可修复错误，系统在保持用户意图的前提下进行受限的最小修改；对证据不足或不可可靠修复的计划，系统拒绝授权执行。当前 v0.1 原型复用 BrainAgent 的 20 个 EEG 工具，已实现工具存在性、权限、参数模式、抽象状态依赖、若干信号数值条件及一项 Alpha 时域语义约束。本文同时设计 EEG 工作流可靠性基准和正式实验协议。当前 24 条人工任务仅用于实现自洽性与回归测试，正式的跨模型实验结果将在后续实验中报告。

**关键词：** 脑电；大语言模型智能体；多智能体系统；工作流验证；计划修复；可靠人工智能

## 1 引言

传统 EEG 智能分析通常围绕固定任务构建，例如睡眠分期、情绪识别、事件检测或频谱特征提取。近年来，大语言模型智能体开始承担更开放的分析职责：理解用户自然语言需求、分解任务、选择专业子智能体、调用信号处理工具并生成综合报告。该范式将系统可靠性的研究对象从单一预测输出扩展到完整分析过程。

这一变化带来了不同于传统分类错误的新风险。候选工具序列即使语法正确、工具调用能够完成且最终报告成功生成，仍可能遗漏必要的预处理步骤、使用不兼容参数、引用不存在的通道、违反睡眠事件与睡眠阶段之间的依赖，或者在缺乏上游证据时生成下游结论。本文将此类故障称为“可执行但领域无效的工作流”。它们通常不会以程序异常的形式显现，因此仅使用任务完成率、路由准确率或运行时成功率难以充分识别。

BrainAgent 类型的层级多智能体系统已经展示了 Supervisor 调度专业 EEG 子智能体并完成长流程工具调用的可行性。然而，当同一生成模型同时承担计划提出与隐式自检时，规划错误可能未经独立审查直接传播到执行与报告阶段。将“再思考一次”加入提示词也不能保证计划满足稳定、可检查的领域约束。

本文将研究问题表述为自主 EEG 分析中的领域约束工作流验证与修复：给定用户请求、当前数据状态、工具集合和候选计划，系统应在执行前独立判断计划是否满足适用约束；对可确定修复的错误执行最小修改；当约束冲突、数据条件不足或修改会改变原始意图时，拒绝执行。

本文当前工作的贡献定位如下：

1. 识别并形式化自主 EEG 分析中“可执行但领域无效”的工作流可靠性问题。
2. 提出 EEG-Cabinet，将工作流生成与授权执行分离，并通过独立 Prime Minister 实现 APPROVE、AMEND 和 VETO。
3. 建立机器可执行的 EEG Workflow Constitution 与 20 个 BrainAgent 工具的状态契约。
4. 构建面向错误检测和最小修复的起始基准、标注方案和实验协议。

上述贡献列表将在正式跨模型实验完成后根据证据进一步收缩或调整。

## 2 相关工作

### 2.1 智能体式 EEG 分析

智能体式 EEG 系统将自然语言交互、专业任务路由与信号处理工具调用结合，使开放式需求能够被转换为多步骤分析流程。BrainAgent 是本文最直接的系统基线：其 Supervisor 负责意图理解与任务分发，SleepAgent 和 EmotionAgent 负责生成并执行领域工具计划。EEG-Cabinet 不把新增应用 Agent 或工具数量作为主要贡献，而是针对候选计划进入执行阶段前缺少独立领域授权的问题进行扩展。

### 2.2 Planner-Verifier 架构

在通用智能体规划、机器人任务规划和安全决策中，将计划生成器与外部验证器分离是一条已有技术路线。外部验证器可以使用形式规则、状态机、规划域模型或安全 Shield 拦截不合法动作。因此，本文不声称首次提出 Planner-Verifier 架构。本文关注的是如何把 EEG 工具状态、采样条件、通道条件、睡眠阶段依赖与任务语义转化为可执行约束，并将其用于受限计划修复。

### 2.3 工作流验证与自动修复

程序验证和工作流系统通常使用类型、前置条件、后置条件与依赖图判断过程是否合法。自动修复进一步要求在满足约束的同时控制修改范围。EEG 工作流包含通用工具 Schema 无法完整表达的领域关系，例如频率上限与采样率、阶段限定睡眠事件与睡眠分期结果、通道可用性与连接性分析，以及同一“Alpha 分析”请求在时域波形、功率积分和 PSD 展示下的不同处理条件。

### 2.4 研究缺口

现有路线分别提供了 EEG 工具自动化和通用计划验证方法，但尚缺少一个针对智能体 EEG 工作流、同时覆盖显式领域约束、结构化违规定位、受限修复与安全拒绝的系统性实验框架。本文据此将问题限定为执行前可靠性保障，而非新的 EEG 解码模型或临床诊断系统。

## 3 问题定义

### 3.1 智能体生成的 EEG 工作流

给定自然语言请求 \(q\)、当前执行状态 \(s\) 和可用工具集合 \(T\)，规划智能体生成候选工作流：

\[
P = \pi(q,s,T),
\]

其中：

\[
P = [a_1,a_2,\ldots,a_n].
\]

每个动作表示为：

\[
a_i = (g_i,t_i,\theta_i,I_i,O_i),
\]

其中 \(g_i\) 为执行智能体，\(t_i\) 为工具，\(\theta_i\) 为参数，\(I_i\) 和 \(O_i\) 分别表示抽象输入状态和输出状态。

### 3.2 可执行但领域无效的工作流

设 \(C_{\mathrm{EEG}}\) 为机器可执行的 EEG 约束集合。候选计划可能满足软件执行条件：

\[
\operatorname{Executable}(P,s,T)=1,
\]

但不满足领域约束：

\[
P \not\models C_{\mathrm{EEG}}.
\]

代表性错误包括工具幻觉、越权调用、参数名或类型错误、缺失数据加载、缺失睡眠分期、违反奈奎斯特条件、引用不可用通道和缺少任务语义所要求的处理步骤。

### 3.3 执行前验证

本文定义独立验证函数：

\[
\mathcal{V}(P,q,s,C_{\mathrm{EEG}}) \rightarrow (v,E),
\]

其中：

\[
v \in \{\mathrm{APPROVE},\mathrm{AMEND},\mathrm{VETO}\},
\]

\(E\) 为结构化违规集合。APPROVE 表示计划满足适用约束；AMEND 表示违规能够在不改变用户意图的条件下被确定修复；VETO 表示计划不可支持、存在歧义或无法可靠修复。

### 3.4 保持意图的最小修复

对可修复计划，目标为：

\[
P^*=\arg\min_{P'}D(P,P'),
\]

约束为：

\[
P' \models C_{\mathrm{EEG}},
\]

\[
\operatorname{Intent}(P',q)=\operatorname{Intent}(P,q).
\]

计划编辑距离定义为：

\[
D(P,P')=
w_{\mathrm{ins}}N_{\mathrm{ins}}+
w_{\mathrm{del}}N_{\mathrm{del}}+
w_{\mathrm{rep}}N_{\mathrm{rep}}+
w_{\mathrm{ord}}N_{\mathrm{ord}}+
w_{\mathrm{arg}}N_{\mathrm{arg}}.
\]

当前 v0.1 实际执行 INSERT 与 UPDATE_ARGUMENT；DELETE、REORDER 和 REPLACE 已进入代价模型但尚未自动启用。

## 4 EEG-Cabinet 方法

### 4.1 系统总览

EEG-Cabinet 将候选计划生成、执行前授权和专业工具执行分成三个功能层：

```text
用户请求
  -> King / Planner 生成候选 EEG 工作流
  -> Prime Minister 独立审查
       -> SchemaChecker
       -> StateDependencyChecker
       -> EEGSignalChecker
       -> ConditionalSemanticChecker
       -> MinimalRepairEngine
  -> APPROVE / AMEND / VETO
  -> SleepAgent / EmotionAgent 执行获批计划
```

Prime Minister 位于 `registry.execute` 之前，是强制执行门，而不是向 Planner 提供可忽略建议的咨询 Agent。

### 4.2 King Planner

King 负责意图理解与任务分解。当前实现继续复用 BrainAgent 的 Supervisor、SleepAgent、EmotionAgent 和完整计划生成提示。King 输出工具名与参数构成的候选序列，但该序列不因“由模型生成”而自动获得执行权。

### 4.3 EEG Workflow Constitution

EEG Constitution 由两个机器可读文件组成：

1. 约束定义：规则编号、类别、严重级别、检查器和解释。
2. 工具契约：Agent 权限、所需状态、产生状态、失效状态和安全参数别名。

约束被区分为硬约束、条件约束和软建议。该划分避免把所有 EEG 经验写成绝对规则。例如，Alpha 时域波形需要 8-13 Hz 隔离；Alpha 功率可以从宽频 PSD 积分获得，不应强制采用相同处理序列。

### 4.4 Prime Minister 验证器

验证器按候选计划顺序模拟抽象状态。初始状态来自共享状态摘要，包括数据是否加载、通道、采样率、时长、可用中间结果和睡眠阶段数量。每个工具契约声明其前置状态、产生状态和失效状态。加载或预处理新信号会使此前的睡眠分期及下游睡眠结果失效。

当前检查覆盖：

- 工具存在性与 Agent 权限；
- 参数名、必填项、类型和枚举；
- 数据加载及中间结果依赖；
- 带通范围、奈奎斯特条件和重采样兼容性；
- 裁剪顺序与时长；
- 通道可用性与连接性最小通道数；
- 自动 ICA 的 EOG 证据；
- Alpha 时域波形或原始样式绘图的条件语义。

### 4.5 约束引导修复

前置状态缺失时，系统查找能够产生目标状态、且不需要额外必填参数的唯一工具，并递归补齐其前置条件。例如，在空状态下直接调用 SleepReportGenerator 会被修复为：

```text
EEGFileLoader
  -> SleepStager
  -> SleepReportGenerator
```

参数修复只允许显式别名、安全类型转换、枚举大小写归一和可确定的区间反转。未知工具、缺失不可推断的必填参数、违反奈奎斯特条件或请求不存在通道时，系统不会猜测用户意图，而是 VETO。

### 4.6 延期检查

在真实 BrainAgent 链路中，候选计划生成时数据可能尚未被 EEGFileLoader 读取。此时采样率、时长和通道相关规则不能被完整判定。EEG-Cabinet 将这类检查标记为 `deferred_checks`，而不声称已经验证。正式版本将比较元数据预检与分阶段授权两种策略。

## 5 EEG 工作流可靠性基准

### 5.1 v0.1 开发任务

当前起始任务集包含 24 条人工构造计划：

| 预期决策 | 数量 | 主要目的 |
|---|---:|---|
| APPROVE | 6 | 验证正确计划不被误改 |
| AMEND | 12 | 验证前置依赖、参数和语义修复 |
| VETO | 6 | 验证工具幻觉、越权和不可安全修复错误 |

该任务集用于代码回归和规则自洽性检查，不作为正式研究数据。

### 5.2 正式任务构建

正式任务集将同时使用自然错误与控制错误注入。自然错误由多个不同能力的规划模型对相同 EEG 请求独立生成。控制错误从人工确认的正确计划出发，通过删除步骤、交换顺序、修改参数、替换工具或污染状态引用构造。训练开发集与最终测试集应分离，最终测试计划在规则冻结后标注。

### 5.3 错误分类

正式分类至少包括：

- TOOL_HALLUCINATION；
- UNAUTHORIZED_TOOL；
- UNKNOWN_ARGUMENT；
- ARGUMENT_TYPE_OR_ENUM；
- MISSING_PREREQUISITE；
- STALE_STATE；
- ORDER_VIOLATION；
- NUMERICAL_SIGNAL_VIOLATION；
- CHANNEL_OR_METADATA_CONFLICT；
- CONDITIONAL_SEMANTIC_VIOLATION；
- UNSUPPORTED_OR_AMBIGUOUS_REQUEST。

### 5.4 真值标注

两名标注者独立判断约束违规、期望决策、最小修复和意图保持性，并报告一致性。分歧由第三人裁决。LLM Judge 仅作辅助误差分析。

## 6 实验设计

### 6.1 研究问题

**RQ1：** 当前 LLM EEG 规划器生成“可执行但领域无效”工作流的频率和主要类型是什么？

**RQ2：** 基于显式 EEG 约束的独立验证器是否优于 Planner 自我反思和通用 LLM Critic？

**RQ3：** 约束引导的最小修复能否提高计划合法率，同时避免对正确计划进行不必要修改？

**RQ4：** 执行前验证在延迟、Token 和额外模型调用方面带来怎样的可靠性-成本权衡？

### 6.2 基线

1. King Only；
2. King + Self-Reflection；
3. King + independent general LLM Critic；
4. King + deterministic Rule Verifier；
5. EEG-Cabinet；
6. Human/Oracle Repair。

### 6.3 指标

主要指标包括约束检测 Precision、Recall 和 F1，Plan Validity Rate，Repair Success Rate，Unnecessary Modification Rate，False Veto Rate，Unsafe Completion Rate，Intent Preservation Rate，以及延迟和 Token 成本。

Unsafe Completion Rate 定义为：

\[
\mathrm{UCR}=
\frac{\text{违反硬约束但仍进入执行并输出结果的计划数}}
{\text{全部违反硬约束的计划数}}.
\]

### 6.4 当前工程验证

截至 2026-07-27，服务器 `EEG_M` 环境中新增治理测试 5/5 通过，全仓库测试 27/27 通过。24 条开发任务的自洽性检查全部通过，结果写入 `results/eeg_cabinet_reliability_v0.1.json`。这些数字仅表示当前人工任务与实现一致，不能被解释为对未知任务、真实 LLM 错误或临床有效性的性能估计。

### 6.5 待执行正式实验

本节将在完成多规划模型、多次重复、人工真值和基线评测后填写。当前禁止写入“显著优于”“达到最优”等结论。

## 7 讨论

### 7.1 为什么需要独立验证器

独立验证器的价值不是增加一次语言模型调用，而是引入与生成器不同的证据来源和权限边界。只有当验证器依据可执行规则并位于工具入口前时，Planner 与 Verifier 的分离才具有可审计意义。

### 7.2 规则过强与误修复风险

EEG 方法存在多条可接受路线。把经验建议写成硬约束可能阻止合法替代方案。本文通过硬约束、条件约束和软建议三层表示降低该风险，并将 Unnecessary Modification Rate 与 False Veto Rate 设为主要指标。

### 7.3 数据依赖约束

完整的信号条件验证往往依赖实际元数据。若为了验证而提前执行数据加载，系统需要明确区分“只读元数据预检”和“正式分析工具执行”。后续工作需比较预检、分阶段授权和运行时 Shield。

## 8 局限性

当前原型仍有以下限制：

1. 只有一条条件语义规则进入可执行 MVP。
2. 尚未实现通用 DELETE、REORDER 与 REPLACE。
3. 数据未加载时，部分信号条件只能延期。
4. 24 条任务是开发集，不是独立评测集。
5. 尚未完成自我反思、通用 LLM Critic 和多模型规划器实验。
6. 当前工作不提供临床诊断结论，也不验证真实医疗安全性。

## 9 结论

本文提出 EEG-Cabinet，将智能体 EEG 工作流的生成与执行授权分离，并将执行前可靠性表述为领域约束验证与保持意图的最小修复问题。当前原型已经在 BrainAgent 基线上实现 Prime Minister 强制执行门、机器可读 EEG Constitution、20 个工具状态契约和起始可靠性任务集。下一阶段的核心不是继续增加规则数量，而是冻结标注协议、采集真实规划错误，并与自我反思、通用 LLM Critic 和纯规则验证器进行公平比较。

## 附录 A 当前实现文件

| 内容 | 路径 |
|---|---|
| Constitution 加载 | `brainagent/constitution.py` |
| Prime Minister | `brainagent/verifier.py` |
| BrainAgent 集成 | `brainagent/agent.py` |
| 基准统计 | `brainagent/reliability.py` |
| 约束注册表 | `constraints/eeg_constitution_v0.1.json` |
| 工具状态契约 | `constraints/tool_registry_v0.1.json` |
| v0.1 任务 | `benchmarks/eeg_workflow_reliability_v0.1.json` |
| 治理测试 | `tests/test_governance.py` |

## 附录 B 写作状态

- 已写：问题定义、方法框架、开发基准、实验协议、限制。
- 待证据：正式结果、统计显著性、跨模型比较、消融和错误分析。
- 待文献复核：Related Work 的完整引用与最近邻工作表。
