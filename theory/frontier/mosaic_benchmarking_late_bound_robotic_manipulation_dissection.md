# MOSAIC：后置绑定机器人操作评测与稀疏历史检索 (MOSAIC: Benchmarking Late-Bound Robotic Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-17
>
> **论文**: MOSAIC: Benchmarking Late-Bound Robotic Manipulation
> **链接**: https://arxiv.org/abs/2612.27226
> **核心定位**: 提出 late-bound manipulation 评测范式：机器人先积累共享历史，之后才收到决定“哪段历史相关”的指令；配套给出 MOSAIC benchmark 与 ReWAM 稀疏检索框架/基线族，重点不是再卷一个端到端策略，而是把“历史保真保存”和“指令到达后的按需读取”拆开评测。
>
> 来源核对：本文依据提供的 arXiv:2612.27226v1 正文（HTML，对应 PDF v1）。候选摘要为截断片段，在 “Irrelevant past ev” 处中断；未发现其与正文摘要存在实质冲突，故所有主张与数字以正文摘要、表格和附录为准，不用候选摘要补写。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 同一段历史可支持多个后置指令；全历史条件在简单关联任务可用，但时间/关系任务需要选择性回读。ReWAM 用 register 全局上下文 + Top-K 历史细节，实现近常数模型侧延迟。 |
| 适合精读 | 做长历史 VLA 记忆、world-action model、memory benchmark 的研究者；重点看 §3–§5 与附录 A.2/B/C.4。 |
| 可以跳过 | 只关心端到端预训练 scaling、或需要完整开源工程实现细节的读者，这篇距离中等。 |
| 落地可行性 | 中偏低：机制清晰、可借鉴，但论文未说明代码/数据开放范围；外部 agentic 检索依赖 gpt-6-astra；推理约 7 秒/次；真实实验样本小。 |
| 主要风险 | 把“证据检索命中”误当成“操作成功”；把特定 K、recent window 或 agentic 结果外推为通用记忆窗口；忽略真实机器人 16 rollouts/任务的小样本限制。 |

💡 **X-Ray 开场**

这篇论文问的是：如果机器人在不知道未来任务的情况下先经历一段历史，之后才收到指令，它应该如何保存和回读记忆？作者发现，当前观测不够，但“历史越多越好”也不成立——无关历史会干扰执行并抬高成本。对 VLA 研究者而言，关键不是简单加长上下文，而是把记忆系统拆成“记忆形成时的保真保存”和“指令到达后的任务相关稀疏读取”，并用共享历史、不同指令的对照评测来验证。

📍 **研究全景时间线**

```text
2026：RMBench（任务目标在 episode 开始时给出）与 RoboMME 等 memory-dependent benchmark 被本文引用
        ↓
2026-12-16：MOSAIC + ReWAM（arXiv:2612.27226v1）← 本文：把最终指令后置到历史之后
        ↓
局限：仿真 7 任务 + Unitree R1 两个桌面任务；代码/数据开放未说明；真实实验样本小
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

先区分两个时间对象：MOSAIC 中的历史 H 是机器人执行前已经观测到的 interaction history；后置指令 q 到达后才开始预测动作。ReWAM 中检索的是已观测历史 chunks，而 video-action prediction 输出的是未来视频/动作 chunk，二者不能混为一谈。论文没有给出统一帧间 Δt 或动作 chunk 长度，因此不能把某个设置的 chunk 数直接换算成秒，也不能把未来预测区间当作历史记忆窗口。

| 模块 | 输入 → 输出 | 时序/频率 | 训练/推理差异 |
|------|-------------|-----------|----------------|
| 历史采集与编码 | 历史 chunks → detailed KV D_i + compact register KV R_i | 在指令 q 到达前持续写入 | 训练时由 backbone 共同学习；推理时保留缓存 |
| 指令条件检索 | q + 当前 video queries + 历史 registers → chunk 分数 s_i 与 Top-K 索引 | 指令到达后的预测阶段；MOSAIC 检索指标在第一次 action-prediction call 统计 | Native 靠 video/action loss 学；Sup 加 keyframe 监督；Agentic 用外部 agent |
| 证据条件预测 | 当前观测 + q + 选中历史细节 + 全量 registers + recent context → 未来 video/action chunk | 每个预测 pass 可更新选择；action prediction 复用 video prediction 的最终选择 | 训练与推理均受限访问；不把未来 chunk 回填为历史 |
| 证据干预评测 | 固定模型参数，替换 default / ground-truth / random 历史 chunks → success | 独立于主评测的冻结模型干预 | 用于区分“找到证据”与“会用证据” |

**逐模型归属（避免把一组模型的属性合并）**

| 模型/基线 | 架构/初始化 | 记忆机制 | 训练数据/监督 | 数据开放范围 |
|-----------|-------------|----------|----------------|--------------|
| FastWAM | world-action baseline；推理省略 future-video generation | 仅当前观测，无历史条件 | 每任务 50 episodes、7,000 optimization steps、effective batch 8 | 论文未报告 |
| Mem0 | memory baseline；内部结构正文未展开 | 论文仅称其为 memory baseline | 采用 RMBench 官方训练配方，非统一 7,000-step 配方 | 论文未报告 |
| LingBot-VA | 视频-动作 backbone；dense history conditioning | 缓存视觉历史并做全历史条件 | 每任务 50 episodes、7,000 steps、batch 8 | 论文未报告 |
| ReWAM-Native | LingBot-VA backbone + 稀疏检索 | 保存 D_i 与 R_i；按 q 选最多 K 个历史 chunk（仿真 K=3，真实 K=1） | 仅 video/action prediction，不用证据标注 | 论文未报告 |
| ReWAM-Sup | 同 Native + keyframe supervision | 同样检索，但用 query-specific 证据标注监督 chunk 分数 | 辅助检索 loss，权重 0.1；真实训练时把 agent-selected evidence 当 ground truth | 论文未报告 |
| ReWAM-Agent | 同架构 + 外部 gpt-6-astra 选证据 | agent 选中的历史 chunks 替代学习检索器的选择 | 仿真：模型用 ground-truth evidence 训练，推理用 agent-selected；真实：训练时也用 agent-selected 当 GT | 论文未报告 |
| Oracle | ground-truth evidence 参考模型 | 训练与评测都用 GT evidence | 用 GT 证据训练和评测 | 论文未报告 |

> 数据开放范围：论文正文未给出代码仓库、数据下载方式或许可；候选记录中的 repo_url 为空。因此本文不列代码仓库，也不把任何模型说成已开源。

### 1.2 关键机制 (Key Mechanism)

- **Late-bound 设定**：同一段历史 H 配多个后续指令 q；所有分支共享历史与相同 execution-start simulator state，只改变指令。于是“同一经验支持不同目标”被显式构造出来，单条 history–instruction 配对无法证明策略会随指令改变回读内容。
- **保留与访问分离**：ReWAM 在指令未知时保留 detailed visual features 与 compact register representations；指令到达后只让最多 K 个历史 chunk 的细节进入预测注意力，避免重复处理全历史。
- **register-guided retrieval**：用 instruction-informed video token 的 query 对历史 register 的 mean key 打分；但预测注意力会访问各个 register KV，而不是只看均值。后续层复用 Top-K 索引，action prediction 复用 video prediction 的最终选择。
- **监督信号补强**：Native 只靠 video/action prediction 间接学习选择；Sup 增加 event-coverage hinge loss，直接监督 chunk 分数；Agentic 则让外部 agent 解释指令与历史并选 chunks。
- **检索不等于会用**：论文用冻结模型替换 default / GT / random chunks，专门区分“找错证据”和“找到证据但不会用”。

⚡ **Eureka Moment**：后置指令决定历史相关性，所以记忆系统不应在不知道任务时先把整个历史压成一个有损摘要；更合理的分工是“保真存、按指令稀疏读”。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
执行前：历史 H = chunks 1..N（已观测）
          ↓ 编码并缓存
      D_i（detailed KV） + R_i（compact register KV，每 chunk 4 tokens）

后置指令 q 到达
          ↓
当前 video queries + 历史 registers → 打分 s_i
          ↓
Top-K_{i ∉ L}(s_i; K) → 选中历史细节 D_i
          ↓
历史上下文 C = 全部 R_i + 选中 D_i + recent D_i
          ↓
当前观测 + q + C → video-action prediction（未来 chunk）
          ↓
action prediction 复用最终 video 选择

注意：H 与 D_i/R_i 是已观测历史；未来 video/action chunk 是预测目标，不是历史记忆窗口。
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**（一行抓住本质）：

```text
先保真保存全部历史寄存器，再按后置指令 q 只读取 K 个历史 chunk 的细节：
C = 全部 R_i + 选中的 D_i + recent D_i
```

**目标**：在指令未知时保留多目标可用的历史信息；指令到达后，以有界的历史细节访问量完成 video–action prediction。

```text
S = TopK_{i∈{1,…,N}∖L}(s_i; K)

C = {R_i}_{i=1..N} ∪ {D_i : i∈S∪L}
```

变量说明：

| 符号 | 含义 |
|------|------|
| N | 可用历史 chunk 数 |
| L | recent chunks 索引集合；附录 B 中 recent historical context 为 1 个 video chunk |
| K | 最多选择的历史 chunk 数；仿真主检索 K=3，真实实验 K=1 |
| D_i / R_i | 第 i 个 chunk 的 detailed / register KV 特征 |
| S | 在 recent 之外选中的历史 chunk 集合 |
| q | 后置任务指令 |

**打分公式**：

```text
ℓ̄_mi = (1/n_h) Σ_h ⟨q_mh^(r), k_ih^reg,(r)⟩ / √d_h

s_i = τ [ log Σ_{m=1..M} exp(ℓ̄_mi / τ) − log M ]
```

其中 q_mh^(r) 是第 r 层、第 h 个 head 中当前 video token m 的 instruction-informed query；k_ih^reg,(r) 是该 head 下历史 chunk i 的 register mean key；d_h 是 head 维度；τ 是 pooling temperature；减去 log M 做 query 数归一化。τ=1.0、r=8、n_reg=4 是论文默认配置。

**证据检索指标**：

```text
Hit@K     = E[ 1(Ê_q ∩ E_q ≠ ∅) ]
Recall@K  = E[ |Ê_q ∩ E_q| / |E_q| ]
FullCov@K = E[ 1(E_q ⊆ Ê_q) ]
```

E_q 是任务生成器标注的、与指令 q 相关的历史事件集合；Ê_q 是选中 chunks 覆盖到的标注事件。事件可以跨多帧；冗余观测可能提供替代证据。

**Sup 的辅助检索损失**：

```text
loss_e = max(0, 0.1 + s_{e,K}^− − s_e^+)
```

s_e^+ 是覆盖事件 e 的 eligible chunks 中最高分；s_{e,K}^− 是不覆盖 e 的 eligible chunks 中第 K 高分。若 outside candidates 少于 K，则损失为 0；对事件与 post-instruction query chunks 平均，排除为 CFG 丢弃文本条件的样本，并以权重 0.1 加到 video 与 action prediction loss 之和上。

**直觉**：检索器不是把历史压成一个向量，而是用 compact registers 做全局索引，再让少量 detailed KV 进入预测注意力。因此“全局寄存器仍随 N 增长，但详细历史注意力预算被 K 与 recent window 限制”；论文实测的延迟近常数也只针对所测历史长度与 ReWAM-Native，不代表 Agentic 或所有设置。

## 3. 带数字走一遍：玩具例子 (Worked Example)

以下均为**假设验算**，不是论文实测；论文未报告统一 Δt，也不把 K chunks 等同于 K 个采样帧。

**假设 1：Top-K 选择**。设 N=6 个历史 chunks，recent 集合 L={6}，K=3；指令 q 给出的 register 分数为：

```text
s = [0.9, 0.2, 0.8, 0.4, 0.1, 0.7]
```

先排除 recent chunk 6，在 1..5 中取 Top-3：分数 0.9、0.8、0.4，故选 S={1,3,4}。历史上下文为：

```text
C = {R1,R2,R3,R4,R5,R6} ∪ {D1,D3,D4} ∪ {D6}
```

即全部寄存器保留，详细细节只来自选中 1、3、4 与 recent 6。验算：没有把 chunk 6 的 0.7 当作历史细节候选，因为它已在 recent 集合中。

**假设 2：覆盖指标**。设 E_q={A,B,C}，选中 chunks 覆盖 A、B 但未覆盖 C。则：

```text
Hit@K = 1
Recall@K = 2/3 ≈ 0.667
FullCov@K = 0
```

验算：Hit 只看“是否碰到至少一个事件”；Recall 看覆盖比例；FullCov 要求全部覆盖。因此高 Hit 可以掩盖缺事件，这正是论文在 CRR、SRP 上强调的现象。

**假设 3：历史跨度 vs 未来预测跨度**。设每 0.1 秒一个采样帧，取 K=3 个均匀采样帧，则首末时间跨度为：

```text
(K−1)×Δt = (3−1)×0.1 = 0.2 秒
```

不是 3×0.1=0.3 秒。若从当前参考 t 预测 t+1 至 t+4、H=4，则终点距当前参考为：

```text
H×Δt = 4×0.1 = 0.4 秒
```

因此：历史采样帧的首末跨度、未来预测 horizon、以及论文的 K selected historical chunks 是三个不同概念，不能互相替代为“记忆窗口”。

## 4. 工程视角 (Engineering View)

**论文实测的延迟**：单张 NVIDIA RTX 6000 Ada GPU，计时包含 VAE encoding、K/V-memory write 和一次完整 video–action inference；表 A4 报告的是每次 inference 的 median elapsed time，单位秒。来源：论文 Table A4。

| 方法 | 8 chunks | 27 chunks | 54 chunks | 145 chunks |
|------|----------|-----------|-----------|------------|
| LingBot-VA | 6.75 | 7.49 | 8.35 | 11.25 |
| ReWAM-Native | 6.84 | 7.02 | 7.01 | 7.04 |
| Recent-only | 6.75 | 6.87 | 6.83 | 6.76 |
| No-history | 6.72 | 6.94 | 6.76 | 6.78 |

论文报告：LingBot-VA 在所测范围内延迟上升 66.7%，ReWAM-Native 近常数；145 chunks 时 ReWAM-Native 相对 LingBot-VA 有 1.60× speedup，且详细历史 K/V token 数约少 30×（Figure A3）。按表 A4 计算，ReWAM-Native 从 8 到 145 chunks 仅从 6.84 秒到 7.04 秒，约 +2.9%。

**工程含义（条件性分析）**：

- 约 7 秒/次 inference 不是实时控制频率，适合 chunk-level 规划/低频决策的讨论，不能直接宣称为高频闭环控制方案；论文未报告控制频率或动作 chunk 长度，不能补算。
- 近常数延迟来自“限制详细历史注意力”，不是“完全不存历史”：全部 registers 仍随 N 保留，只是每 chunk 仅 4 个 register tokens，详细 D_i 只读 K 个加 recent。
- 延迟表只测 ReWAM-Native；Agentic 的外部 gpt-6-astra 调用成本未计入，不能把 7.04 秒归给 Agentic。
- 检索指标在第一次 action-prediction call 统计；若部署时选择会随后续预测 pass 更新，需把检索稳定性、缓存一致性和 K/V 写入成本一起看。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与骨干

论文以 LingBot-VA 作为 video–action backbone，FastWAM、LingBot-VA 与 ReWAM 在每任务上使用独立 checkpoint，训练 7,000 optimization steps、effective batch size 8、学习率 1×10^-5，每任务 50 training episodes。论文正文没有报告骨干的预训练语料、预训练步数或冻结策略，因此不能把 MOSAIC 的任务训练说成预训练。Mem0 使用 RMBench 官方训练配方，和统一 7,000-step 配方不完全可比。

### 5.2 仿真评测

MOSAIC 建立在 RoboTwin 2.0 的 SAPIEN 仿真、机器人控制接口与数据采集流程上，用脚本化 expert demonstration 生成历史；任务脚本随机化事件顺序与关联。七个任务分别覆盖：SRB/SRB6 物体–位置关联（3/6 个候选）、RBT 演示轨迹复现、KTH 第 k 次灯光事件的序数与位置、ATH 历史合取、CRR 关系组合、SRP 瞬态身份匹配。主评测每任务 100 rollout episodes；MOSAIC 检索在第一次 action-prediction call 用 K=3 统计 Hit/Recall/FullCov；recent historical context 为 1 个 video chunk；默认 r=8、4 registers/chunk。

**主结果（论文 Table 1，单位 %）**：

| 设置/任务 | FastWAM | Mem0 | LingBot-VA | Native | Sup | Agentic | Oracle |
|-----------|---------|------|------------|--------|-----|---------|--------|
| 平均 | 19.9 | 17.6 | 44.1 | 43.3 | 64.9 | 90.3 | 97.4 |
| RBT | 0 | 0 | 0 | 0 | 74 | 83 | 94 |
| KTH | 12 | 11 | 45 | 37 | 81 | 96 | 99 |
| CRR | 14 | 16 | 12 | 10 | 14 | 97 | 100 |
| SRP | 32 | 23 | 28 | 42 | 38 | 73 | 98 |

SRB/SRB6 上 LingBot-VA 为 98/98；ReWAM-Native 为 98/87，Sup 为 100/82，Agentic 为 98/100，Oracle 为 100/100。论文据此认为：简单物体–位置关联可用 dense history；RBT、KTH、ATH 等时间/合取任务更受益于选择性回读；CRR 的学习检索仍困难，Agentic 才达到 97%。这些是论文实测，不代表所有 late-bound 任务都如此。

**检索与干预**：Table 2 中，CRR 上 Sup 的 Hit/FullCov 为 .64/.12，Agentic 为 1.00/.98；SRP 上 Sup 为 .87/.00，Agentic 为 1.00/.00，说明“碰到相关证据”不等于“覆盖完整证据链”。Table 3 用冻结的 ReWAM-Sup、同一批 50 scenario seeds 做替换：KTH default/GT/random 为 84/84/58；CRR 为 16/52/8；SRP 为 42/26/44。SRP 的 GT 替换反而低于 default，作者解释为模型训练时一直见到不完整证据，推理时突然给 GT 会产生分布不匹配；这是作者解释，不是单独因果证明。

**长历史鲁棒性**：KTH 插入无关 chunks，历史从 28 到 108 chunks，每长度 20 evaluation scenarios（Table A3）。最长 108 chunks 时 Oracle 100%、Sup 60%、Native 40%；LingBot-VA 从 70% 降到 0%，固定 63-chunk window 为 10%。该实验只针对 KTH 的干扰设置，不能直接外推到所有任务。

**RMBench**：九个记忆任务上平均成功率 FastWAM 8.0%、Mem0 42.0%、LingBot-VA 75.8%、ReWAM 76.7%（Table 4）；论文在 RMBench 只评估 ReWAM-Native。RMBench 的任务目标在 episode 开始时给出，和 MOSAIC 的后置指令设置不同。

### 5.3 真实机器人设置

真实实验在 Unitree R1 humanoid 的两个桌面任务上进行：Order Retrieval 按演示抓取顺序识别被请求方块；Hidden Color 按演示揭示的颜色关联掀开对应杯子。每任务收集 50 teleoperated training episodes，共享 13 条人类演示历史；人类演示提供历史观测，teleoperation 提供以历史和指令为条件的机器人动作轨迹。训练改为 K=1、10,000 optimization steps；Sup 与 Agentic 训练时把 agent-selected evidence 当 ground truth，推理时 Agentic 继续用 agent-selected evidence。每任务每方法 16 rollouts（Table 5）。

| 任务 | LingBot-VA | Native | Sup | Agentic |
|------|------------|--------|-----|---------|
| Order Retrieval | 31.3% (50.0%) | 6.3% (31.3%) | 56.3% (68.8%) | 68.8% (81.3%) |
| Hidden Color | 25.0% (25.0%) | 6.3% (18.8%) | 50.0% (87.5%) | 75.0% (87.5%) |
| 平均 | 28.1% (37.5%) | 6.3% (25.0%) | 53.1% (78.1%) | 71.9% (84.4%) |

括号内是 target selection accuracy，即是否伸向正确物体，即使抓取失败。16 rollouts/任务意味着百分比粒度约 6.25%，样本小，不能据此断言跨机器人泛化。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**：

- 在共享历史、不同后置指令的设置下，把“指令依赖的证据选择”与“操作成功”分开测量。
- 用 register 全局上下文 + Top-K 详细细节，在论文所测历史长度内保持近常数模型侧延迟。
- 通过 GT/random 替换，诊断“检索失败”与“利用失败”两类问题；CRR 的 GT 替换把冻结 Sup 从 16% 提到 52%，说明更好的证据可改善执行。
- 在 KTH 加干扰实验中，选择性访问明显优于 dense history；Oracle 在最长历史仍 100%。

**不能做什么/失败模式**：

- **全历史不是万能**：LingBot-VA 在 SRB/SRB6 很强，但 RBT 为 0、KTH 45、CRR 12；长 KTH 干扰下从 70% 掉到 0%。
- **学习检索仍会漏事件**：Sup 在 CRR 的 FullCov 只有 .12，SRP 为 .00；高 Hit 会掩盖缺关键关系。
- **找到证据不等于会用**：SRP 的 GT 替换在推理时反而降到 26%，作者归因于训练分布不匹配；这提醒我们，仅给 oracle evidence 不能替代“在 imperfect retrieval 下学会使用历史”的训练。
- **Agentic 有外部依赖**：高成功率伴随 gpt-6-astra 的外部视觉/指令推理与 GT 训练设置；论文未把它当作完全端到端可部署方案，也未报告其推理成本。
- **真实场景覆盖有限**：仅 Unitree R1、两个桌面任务、16 rollouts/任务；不能外推到移动操作、双臂、开放世界或不同机器人。
- **工程实时性未解**：约 7 秒/次 inference 是单 GPU 实测，不是控制频率；论文未给动作 chunk 长度、控制周期或抖动数据。

### 6.1 隐含假设 (Hidden Assumptions)

- 任务生成器的 query-specific 事件标注 E_q 足以作为“相关证据”参考；但论文也承认冗余观测可能提供替代证据，标注覆盖不等于唯一正确路径。
- 第一次 action-prediction call 的检索质量对任务最关键；后续 pass 可更新选择，但主检索指标只在第一次统计。
- 固定 K=3（仿真）/K=1（真实）、recent=1 video chunk、r=8、4 registers 的配置可代表方法行为；论文未证明这些设置对所有历史长度/任务最优。
- compact registers 能承载足够全局上下文；但 registers 仍随 N 增长，且“全局上下文 + 少量细节”的组合并非对所有任务都足够（ATH 上 8 registers 也未带来提升）。
- Agentic 结果可被解释为“外部 agent 的视觉与关系推理”带来的收益；但这同时引入外部模型、训练时 GT 证据与推理时 agent 选择的耦合，不能直接归因于 ReWAM 自身检索模块。
- 真实实验中“共享 13 条人类演示历史 + 50 teleoperated episodes”的构造能代表 late-bound 日常经验；样本规模和外推边界仍需外部复现。

## 7. 与相关工作对比 (Comparison)

| 方法/基准 | 关注点 | 记忆机制 | 训练/监督 | 适用场景 | 关键限制 |
|-----------|--------|----------|-----------|----------|----------|
| FastWAM | 当前观测条件 | 无历史条件；推理省略未来视频生成 | 每任务 7,000 steps | 作为无历史基线 | 在 MOSAIC 平均 19.9%，不能处理历史依赖 |
| Mem0 | memory baseline | 正文未展开内部记忆结构 | RMBench 官方配方 | 记忆任务基线 | 训练配方不同；MOSAIC 平均 17.6% |
| LingBot-VA | dense history video-action | 全历史条件 | 每任务 7,000 steps | 简单关联任务强 | 长历史干扰下退化，延迟随历史上升 |
| ReWAM-Native | 稀疏历史检索 | 全部 registers + Top-K 细节 | video/action prediction，无证据标注 | 仿真与真实 | 学习检索弱，真实平均 6.3% |
| ReWAM-Sup | 加 keyframe 监督 | 同 Native，分数受事件覆盖监督 | MOSAIC 标注 / 真实 agent-selected GT | 时间、合取任务改善 | 关系组合仍弱；SRP 覆盖不足 |
| ReWAM-Agent | 外部 agent 选证据 | agent-selected chunks 替代学习检索 | 模型用 GT evidence 训练 | CRR 等关系任务高 | 依赖 gpt-6-astra；成本和泛化未验证 |
| RMBench | 早期 memory benchmark | 任务目标在 episode 开始时给出 | 九任务 | 记忆依赖操作 | 不是 late-bound：指令未后置到历史之后 |

**面试 Tip**：被问“MOSAIC 和 ReWAM 是什么关系”时，答：MOSAIC 是评测范式和 benchmark，核心是共享历史 + 相同执行起始状态 + 不同后置指令 + query-specific 证据标注；ReWAM 是配套的稀疏检索 world–action 框架与 Native/Sup/Agentic 基线族，用来暴露“保存—检索—使用”三段的不同失败模式。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做长历史 VLA 记忆/检索的研究者；设计 world-action model 的工程师；需要构造“同一经验、多后置目标”评测的 benchmark 作者。
- **建议章节路径**：先读 §3 理解 late-bound 与七个任务，再读 §4 的检索公式与 §5.2–5.4 的检索/干预结果；工程读者加 §5.6 与附录 C.3；要做复现或消融的读者看附录 A.2、B、C.4。
- **不值得精读的理由**：如果你只关心端到端预训练 scaling、或需要完整开源代码与数据许可来落地，本文正文未提供这些信息，读摘要和主表即可。

---

[← Back to Theory](./README.md) | 关键引用：[MOSAIC: Benchmarking Late-Bound Robotic Manipulation](https://arxiv.org/abs/2612.27226)